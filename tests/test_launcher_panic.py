"""Tray Panic races and installation custody, with all process/HTTP effects replaced."""
from __future__ import annotations

import threading
from types import ModuleType, SimpleNamespace

import pytest

from ouroboros import launcher_background as background
from tests.test_launcher_background import settings as settings  # explicit shared pytest fixture


@pytest.fixture(autouse=True)
def no_native_process_effects(monkeypatch):
    """Fake PIDs must never reach signals, a Windows handle or a subprocess."""
    import os
    import signal
    import subprocess
    import sys
    from ouroboros import platform_layer, launcher_server_reaper

    # These tests spy on the captured walk. The Linux walk has its own descriptor tests.
    monkeypatch.setattr(launcher_server_reaper, "stop_linux_server",
                        lambda proc, spared, notes: platform_layer.kill_process_tree(proc))
    calls = []

    def refused(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("native process operation in a fake-PID test")

    def kill(pid, sig, *rest):
        # A signal-0 liveness probe of this very process (a lock's stale check) sends nothing.
        if pid == os.getpid() and sig == 0 and not rest:
            return None
        return refused(pid, sig, *rest)

    for name, stub in (("kill", kill), ("killpg", refused), ("_exit", refused)):
        if hasattr(os, name):
            monkeypatch.setattr(os, name, stub)
    if hasattr(signal, "pidfd_send_signal"):
        monkeypatch.setattr(signal, "pidfd_send_signal", refused)
    monkeypatch.setattr(subprocess.Popen, "__init__", refused)
    monkeypatch.setattr(platform_layer, "terminate_job", refused)
    monkeypatch.setattr(platform_layer, "kill_process_tree", refused)
    winapi = ModuleType("_winapi")
    winapi.TerminateProcess = refused
    monkeypatch.setitem(sys.modules, "_winapi", winapi)
    # No bootstrap owner exists in this fixture, independently of prior tests.
    monkeypatch.setattr("ouroboros.launcher_bootstrap.stop_bootstrap_commands", lambda **kwargs: [])
    yield
    assert calls == [], f"unexpected process operations (all stubbed): {calls}"


def disarm_emergency_owners(monkeypatch, events):
    """Keep the real emergency coordinator and persistence; replace native stop effects."""
    from ouroboros import server_control

    monkeypatch.setattr(server_control, "_restart_stop_requested", False)
    for path in ("ouroboros.startup_historical_audit.audit.stop", "ouroboros.maintenance.child.stop",
                 "ouroboros.storage.count.stop", "ouroboros.storage_free.free.stop"):
        monkeypatch.setattr(path, lambda: None)
    for path in ("ouroboros.tools.shell_process.kill_all_tracked_subprocesses", "ouroboros.workspace_executor.kill_all_foreground",
                 "ouroboros.tools.services.kill_all_services", "ouroboros.extension_companion.panic_kill_all"):
        monkeypatch.setattr(path, lambda *a, **kw: [])
    monkeypatch.setattr("ouroboros.local_model.get_manager", lambda **kw: None)
    monkeypatch.setattr("ouroboros.claudexor_daemon.get_owned_daemon", lambda **kw: None if kw.get("create") is False
                        else SimpleNamespace(stop_outcome=lambda: "nothing_to_stop"))
    monkeypatch.setattr("ouroboros.process_custody.stop_ledgered_processes", lambda *a, **kw: [])
    monkeypatch.setattr("multiprocessing.active_children", lambda: [])
    monkeypatch.setattr("ouroboros.process_scope.panic_scope_census", lambda root: events.append("census"))
    monkeypatch.setattr(server_control, "stop_restart_successor", lambda: [])
    monkeypatch.setattr(server_control, "_persist_panic_controls", lambda root: None)


@pytest.fixture
def stopped_world(monkeypatch, tmp_path):
    from ouroboros import config, server_control

    events, exited = [], threading.Event()
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(background, "indicator_class", lambda: None)
    monkeypatch.setattr(background, "_active", None)
    disarm_emergency_owners(monkeypatch, events)
    monkeypatch.setattr(server_control.os, "_exit", lambda code: (events.append(("exit", code)), exited.set()))
    bg = background.Background(lambda: (events.append("ordinary exit"), exited.set()), lambda: 1, threading.Event())
    yield bg, events, exited
    for thread in threading.enumerate():
        if thread.name.startswith(("panic-", "ouroboros-indicator-panic")):
            thread.join(timeout=5)
            assert not thread.is_alive()


def test_panic_latches_before_starting_any_post_thread(stopped_world, monkeypatch):
    bg, _, _ = stopped_world
    threads = []
    monkeypatch.setattr(background.threading, "Thread", lambda **kw: SimpleNamespace(start=lambda: threads.append(kw)))
    bg.request_panic()
    assert bg.shutdown.is_set() and bg.quit.is_set(), "click must stop admission before the persistence thread runs"
    # The stop's owner starts at the latch, ahead of every log or disk step, and stays non-daemon; the saved input
    # starts right after it, the source evidence and the press's bounded log lines last (#5015).
    assert [kw["name"] for kw in threads] == ["ouroboros-indicator-panic", "panic-input", "panic-source",
                                             "panic-bounded-write"]
    assert threads[0]["daemon"] is False


def test_early_panic_never_posts_to_the_stale_or_default_port(stopped_world, monkeypatch):
    bg, events, exited = stopped_world
    posts = []

    class AcceptingForeignServer:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(background, "open_url",
                        lambda request, **kw: posts.append(request.full_url) or AcceptingForeignServer())
    bg.request_panic()
    assert exited.wait(5), "a foreign server accepting /panic cannot keep this bootstrap alive"
    assert posts == [], "a port file/default is not this generation's endpoint authority"
    assert "census" in events and "ordinary exit" not in events


def test_early_panic_stops_retained_daemon_custody_and_its_work(stopped_world, monkeypatch, tmp_path):
    from ouroboros import claudexor_daemon as daemon, process_custody as custody, platform_layer

    bg, events, exited = stopped_world
    manager = daemon.OwnedClaudexorDaemon()
    retained = {"daemon": True, "work": True}
    written, settlement = [], threading.Event()
    row = {"pid": 444, "purpose": daemon.CUSTODY_PURPOSE}
    monkeypatch.setattr(daemon, "get_owned_daemon", lambda **kw: None if kw.get("create") is False else manager)
    monkeypatch.setattr(daemon, "verify_owned_home", lambda **kw: "")
    def classify(**kwargs):
        settlement.wait(3)  # asynchronous settlement must not be the first physical stop
        return None, daemon._TRANSPORT_UNREACHABLE, ""

    monkeypatch.setattr(manager, "_classify_liveness", classify)
    monkeypatch.setattr(manager, "_settle_exited_child", lambda: None)
    monkeypatch.setattr(manager, "_terminate_child", lambda: False)
    monkeypatch.setattr(custody, "process_stop_snapshot", lambda root, purposes: [row])
    monkeypatch.setattr(custody, "pending_process_stops", lambda root, purposes: [] if not any(retained.values()) else [row])
    monkeypatch.setattr(platform_layer, "collect_descendant_pids", lambda pid: {445})

    def stop(root, purposes, *, unconfirmed=None, expected_entries=None, timeout_sec=None):
        assert root == tmp_path and purposes == {daemon.CUSTODY_PURPOSE}
        assert expected_entries == [row] or timeout_sec == 0
        retained.update(daemon=False, work=False)
        events.append("retained custody stopped")
        return [444]

    monkeypatch.setattr(custody, "stop_ledgered_processes", stop)
    # The stop's last persistence (its controls; the Panic input is saved at acceptance, #5015) is fast:
    # a stop cannot rely on disk writes incidentally giving the asynchronously started daemon settlement
    # time to reach its kill.
    from ouroboros import server_control

    def persist(root):
        written.append(dict(retained))
        settlement.set()

    monkeypatch.setattr(server_control, "_persist_panic_controls", persist)
    bg.request_panic()
    assert exited.wait(5)
    assert retained == {"daemon": False, "work": False}, "ordinary launcher teardown deliberately retains these"
    assert written == [{"daemon": False, "work": False}], "request retained roots before persistence, not during async settlement"
    assert "retained custody stopped" in events and "census" in events and "ordinary exit" not in events
    assert (tmp_path / "state/panic_stop.flag").read_text() == "panic"


@pytest.mark.parametrize("windows,has_job", [(False, False), (True, False), (True, True)])
def test_local_early_panic_requests_the_captured_child_stop_before_persistence(
        stopped_world, monkeypatch, windows, has_job):
    from ouroboros import platform_layer, server_control

    bg, events, exited = stopped_world
    proc, job = SimpleNamespace(pid=41, poll=lambda: None), object() if has_job else None
    bg.panic_child = lambda: (proc, job)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", windows)
    monkeypatch.setattr(platform_layer, "kill_process_tree",
                        lambda value: events.append(("captured tree", value, None)))
    monkeypatch.setattr(platform_layer, "request_process_tree_kill",
                        lambda value, **kw: events.append(("native request", value, kw["job_handle"])))
    expected = ("native request" if windows else "captured tree", proc, job)
    published = server_control.publish_panic_input

    def publish(root, **kw):
        events.append("input")
        return published(root, **kw)

    def persist(root):  # the coordinator's persistence follows the captured stop request
        assert events[:2] == ["input", expected]

    monkeypatch.setattr(server_control, "publish_panic_input", publish)
    monkeypatch.setattr(server_control, "_persist_panic_controls", persist)
    bg.request_panic()
    assert exited.wait(5)
    # The saved input starts at the latch, before the captured walk (#5015); the coordinator, started at the latch,
    # waits for the walk: its census could otherwise end the server before its descendants are captured.
    assert events[:2] == ["input", expected]


@pytest.mark.parametrize("coordinator", ["thread", "inline"])
def test_a_stalled_log_holds_neither_the_accepted_stop_nor_the_press(stopped_world, monkeypatch, coordinator):
    """#5015 R5-2: nothing logs between the latch and the coordinator (or its inline run); the press's own lines come
    last and wait at most their bound, so a stalled ``launcher.log`` parks neither the exit 99 nor the press."""
    import logging

    bg, _events, exited = stopped_world
    stalled, release = threading.Event(), threading.Event()

    class Stalled(logging.Handler):
        def emit(self, record):
            stalled.set()
            release.wait(10)

    def refused(**_kw):
        raise RuntimeError("fixture: no thread for the stop's owner")

    if coordinator == "inline":
        thread = background.threading.Thread
        monkeypatch.setattr(background.threading, "Thread",
                            lambda **kw: refused() if kw.get("name") == "ouroboros-indicator-panic" else thread(**kw))
    handler, logger = Stalled(), logging.getLogger("launcher.background")
    logger.addHandler(handler)
    press = threading.Thread(target=bg.request_panic, name="fixture-press", daemon=True)
    try:
        press.start()
        assert exited.wait(5), "a stalled launcher.log parked the accepted Panic before its coordinator"
        press.join(3)
        assert not press.is_alive() and stalled.is_set(), "the press's lines were written last, bounded"
    finally:
        release.set()
        logger.removeHandler(handler)
        press.join(5)


def test_a_hung_captured_walk_holds_the_coordinator_only_for_its_bound(stopped_world, monkeypatch):
    """#5015 R5-2: the coordinator starts at the latch and waits for the captured walk at most its bound."""
    from ouroboros import platform_layer

    bg, events, exited = stopped_world
    walking, release = threading.Event(), threading.Event()

    def walk(proc, **_kw):
        walking.set()
        release.wait(10)

    bg.panic_child = lambda: (SimpleNamespace(pid=41, poll=lambda: None), None)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    monkeypatch.setattr(platform_layer, "kill_process_tree", walk)
    monkeypatch.setattr(background, "CAPTURED_STOP_WAIT_SEC", 0.2, raising=False)
    press = threading.Thread(target=bg.request_panic, name="fixture-press", daemon=True)
    try:
        press.start()
        assert walking.wait(5)
        assert exited.wait(5), "a hung process walk parked the accepted Panic before its coordinator"
        assert not release.is_set() and "census" in events
    finally:
        release.set()
        press.join(5)
    assert not press.is_alive()


@pytest.mark.parametrize("run", ["thread", "inline"])
def test_the_coordinator_is_released_only_after_the_bootstrap_stop_requests(stopped_world, monkeypatch, run):
    """#5015 r6 A: the coordinator's census and exit 99 follow the bootstrap stop requests as they follow the captured
    walk: a frozen POSIX launcher's bootstrap child has no guardian once the launcher is gone. With no thread for the
    coordinator, its inline run follows both (guard)."""
    from ouroboros import server_control

    bg, events, exited = stopped_world
    released, coordinator = threading.Event(), server_control.execute_panic_stop

    def execute_panic_stop(*args, **kwargs):
        released.set()
        return coordinator(*args, **kwargs)

    def bootstrap_requests(**_kw):  # a coordinator released before them starts while this waits
        events.append(("bootstrap requests", "after the coordinator" if released.wait(2) else "first"))
        return []

    def refused(**_kw):
        raise RuntimeError("fixture: no thread for the stop's owner")

    if run == "inline":
        thread = background.threading.Thread
        monkeypatch.setattr(background.threading, "Thread",
                            lambda **kw: refused() if kw.get("name") == "ouroboros-indicator-panic" else thread(**kw))
    monkeypatch.setattr(server_control, "execute_panic_stop", execute_panic_stop)
    monkeypatch.setattr("ouroboros.launcher_bootstrap.stop_bootstrap_commands", bootstrap_requests)
    monkeypatch.setattr(background, "CAPTURED_STOP_WAIT_SEC", 30, raising=False)  # its bound decides nothing here
    # The press's source sidecar would race the released coordinator for a lock whose stale check probes this PID.
    monkeypatch.setattr("ouroboros.panic_source.record_source", lambda *a, **kw: None)
    bg.request_panic()
    assert exited.wait(10) and "census" in events
    assert ("bootstrap requests", "first") in events, "the coordinator was released before the bootstrap stop requests"


def test_a_hung_bootstrap_stop_request_holds_the_coordinator_only_for_its_bound(stopped_world, monkeypatch):
    """#5015 r6 A: a bootstrap stop request issues a native stop and never waits; were one to hang, the coordinator
    still starts once its bound has passed, as after a hung walk (guard)."""
    bg, events, exited = stopped_world
    hanging, release = threading.Event(), threading.Event()

    def bootstrap_requests(**_kw):
        hanging.set()
        release.wait(10)
        return []

    monkeypatch.setattr("ouroboros.launcher_bootstrap.stop_bootstrap_commands", bootstrap_requests)
    monkeypatch.setattr(background, "CAPTURED_STOP_WAIT_SEC", 0.2, raising=False)
    press = threading.Thread(target=bg.request_panic, name="fixture-press", daemon=True)
    try:
        press.start()
        assert hanging.wait(5)
        assert exited.wait(5), "a hung bootstrap stop request parked the accepted Panic before its coordinator"
        assert not release.is_set() and "census" in events
    finally:
        release.set()
        press.join(5)
    assert not press.is_alive()


def test_windows_job_error_still_requests_the_captured_process(stopped_world, monkeypatch):
    import sys
    from ouroboros import platform_layer

    bg, events, exited = stopped_world
    proc = SimpleNamespace(pid=41, poll=lambda: None, _handle=object())
    job = object()
    bg.panic_child = lambda: (proc, job)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(platform_layer, "terminate_job",
                        lambda handle, code: events.append(("job", handle, code)) or "fixture Job failure")
    monkeypatch.setattr(sys.modules["_winapi"], "TerminateProcess",
                        lambda handle, code: events.append(("process", handle, code)))
    bg.request_panic()
    assert exited.wait(5)
    assert events[:2] == [("job", job, 1), ("process", proc._handle, 1)]


def test_window_close_after_panic_keeps_the_local_owner_until_flag(settings, monkeypatch):
    """The actual main() close callback cannot replace the pending emergency owner."""
    import atexit
    import launcher
    import sys, types
    from ouroboros import server_control, platform_layer

    class Booted(Exception):
        pass

    owners, events = [], []
    waiting, finish = threading.Event(), threading.Event()
    flag = settings.parent / "state" / "panic_stop.flag"
    monkeypatch.setattr(launcher, "DATA_DIR", settings.parent)
    for name in ("_external_host_update", "_external_host_result", "_external_seed_bundle", "_launch_argv", "_launch_intent"):
        monkeypatch.setattr(launcher, name, getattr(launcher, name))
    original_background = background.Background

    def owner(*args, **kwargs):
        bg = original_background(*args, **kwargs)
        owners.append(bg)
        return bg

    proc = SimpleNamespace(pid=41, poll=lambda: None)
    monkeypatch.setattr(background, "indicator_class", lambda: None)
    monkeypatch.setattr(background.Background, "listen", lambda *args: None)
    monkeypatch.setattr(atexit, "register", lambda *args: None)
    monkeypatch.setattr(atexit, "unregister", lambda *args: None)
    monkeypatch.setitem(sys.modules, "webview", types.ModuleType("webview"))
    for name, value in (("IS_WINDOWS", False), ("_headless", False), ("_external_ui", False),
                        ("_detect_headless", lambda: None), ("_shutdown_event", threading.Event()),
                        ("_agent_proc", proc), ("_agent_job", object()), ("_webview_window", None),
                        ("acquire_pid_lock", lambda: True), ("automatic_launch_allowed", lambda *a: True),
                        ("Background", owner), ("check_git", lambda: (_ for _ in ()).throw(Booted())),
                        ("stop_agent", lambda: events.append("ordinary stop")),
                        ("_kill_orphaned_children", lambda: events.append("ordinary reap"))):
        monkeypatch.setattr(launcher, name, value)
    with pytest.raises(Booted):
        launcher.main([])
    bg = owners[0]
    def execute(*args, **kwargs):
        waiting.set()
        assert finish.wait(3), "test did not release the emergency owner"
        server_control._write_panic_flag(kwargs['data_dir'])
        events.append("local Panic persisted")

    monkeypatch.setattr(platform_layer, "request_process_tree_kill", lambda *a, **kw: {"requested": True})
    monkeypatch.setattr(platform_layer, "kill_process_tree", lambda *a, **kw: None)
    monkeypatch.setattr(server_control, "execute_panic_stop", execute)
    monkeypatch.setattr(background, "open_url", lambda *a, **kw: pytest.fail("no HTTP Panic"))
    api = background.DesktopApi()
    api._background = bg
    assert api.panic_stop() == {"status": "stopping", "persisted": True}
    try:
        assert waiting.wait(2)
        assert flag.read_text() == "panic", "saved when the bridge accepted Panic, before its owner finishes (#5015)"
        assert bg.closing() is False  # the window stays; the quit's closer yields to the accepted Panic
        closer = next((t for t in threading.enumerate() if t.name == "ouroboros-quit"), None)
        if closer is not None:
            closer.join(timeout=3)
        thread = next(t for t in threading.enumerate() if t.name == "ouroboros-indicator-panic")
        assert thread.is_alive() and thread.daemon is False
        assert events == []
    finally:
        finish.set()
        thread = next((t for t in threading.enumerate() if t.name == "ouroboros-indicator-panic"), None)
        if thread is not None:
            thread.join(timeout=3)
    assert events == ["local Panic persisted"]
    assert flag.read_text() == "panic"


@pytest.mark.parametrize("surface", ["tray", "desktop_bridge"])
def test_delayed_owner_never_reads_a_successor_binding_or_stops_its_child(stopped_world, monkeypatch, surface):
    import launcher
    from ouroboros import platform_layer
    bg, events, exited = stopped_world
    first, successor = SimpleNamespace(pid=41, poll=lambda: None), SimpleNamespace(pid=42, poll=lambda: None)
    stops, pending = [], []
    bg.panic_child = lambda: (first, None)
    bg.read_port = lambda: pytest.fail("Panic cannot read a mutable port")
    monkeypatch.setattr(platform_layer, "request_process_tree_kill", lambda proc, **kw: stops.append(proc))
    monkeypatch.setattr(platform_layer, "kill_process_tree", lambda proc: stops.append(proc))
    monkeypatch.setattr(background, "open_url", lambda *a, **kw: pytest.fail("no successor HTTP"))
    thread = background.threading.Thread
    with monkeypatch.context() as held:  # only the stop's owner is delayed; its saved input runs (#5015)
        held.setattr(background.threading, "Thread", lambda **kw: SimpleNamespace(start=lambda: pending.append(kw))
                     if kw.get("name") == "ouroboros-indicator-panic" else thread(**kw))
        if surface == "tray":
            bg.request_panic()
        else:
            api = background.DesktopApi()
            api._background = bg
            assert api.panic_stop() == {"status": "stopping", "persisted": True}
    assert bg.shutdown.is_set() and bg.panic.is_set() and bg.quit.is_set()
    assert stops == [first] and len(pending) == 1  # native stop precedes worker admission
    bg.panic_child = lambda: (successor, None)
    monkeypatch.setattr(launcher, "_shutdown_event", bg.shutdown)
    monkeypatch.setattr(launcher, "start_agent", lambda *a: pytest.fail("successor admission after Panic"))
    launcher.agent_lifecycle_loop()
    pending[0]["target"]()  # arbitrary scheduling delay, with the caller's mutable child replaced
    assert exited.wait(2) and stops == [first]
    assert "ordinary exit" not in events


def test_a_second_press_waits_for_the_first_presses_saved_stop(stopped_world, monkeypatch, tmp_path):
    """#5015 R3: the saved input starts at the latch, ahead of the captured stop's process walk. A second press of the
    bridge while the first is still walking waits for that same publication and reports it saved."""
    from ouroboros import platform_layer
    bg, _events, exited = stopped_world
    walking, release, answers = threading.Event(), threading.Event(), []

    def walk(proc, **_kw):
        walking.set()
        assert release.wait(5)  # a slow process walk (``ps`` takes up to 3 s on a loaded machine)

    bg.panic_child = lambda: (SimpleNamespace(pid=41, poll=lambda: None), None)
    monkeypatch.setattr(platform_layer, "kill_process_tree", walk)
    monkeypatch.setattr(platform_layer, "request_process_tree_kill", walk)
    first, second = background.DesktopApi(), background.DesktopApi()
    first._background = second._background = bg
    presser = threading.Thread(target=lambda: answers.append(first.panic_stop()), name="fixture-first-press")
    presser.start()
    try:
        assert walking.wait(5)
        assert second.panic_stop() == {"status": "stopping", "persisted": True}
        assert (tmp_path / "state/panic_stop.flag").read_bytes() == b"panic"
    finally:
        release.set()
        presser.join(5)
    assert answers == [{"status": "stopping", "persisted": True}] and exited.wait(3)


@pytest.mark.parametrize("fault", ["thread", "source", "child", "bootstrap"])
def test_caller_faults_cannot_veto_panic(stopped_world, monkeypatch, fault):
    from ouroboros import panic_source, launcher_bootstrap
    bg, _, exited = stopped_world
    def refused(*a, **kw):
        raise RuntimeError("fixture refusal")
    if fault == "thread":
        thread = background.threading.Thread
        monkeypatch.setattr(background.threading, "Thread",
                            lambda **kw: refused() if kw.get("name") == "ouroboros-indicator-panic" else thread(**kw))
    elif fault == "source":
        monkeypatch.setattr(panic_source, "record_source", refused)
    elif fault == "child":
        bg.panic_child = refused
    else:
        monkeypatch.setattr(launcher_bootstrap, "stop_bootstrap_commands", refused)
    bg.request_panic()
    assert bg.shutdown.is_set() and exited.wait(3)


def test_stalled_source_writer_cannot_delay_actual_launcher_stop(stopped_world, monkeypatch):
    from ouroboros import utils

    bg, _, exited = stopped_world
    entered, release = threading.Event(), threading.Event()
    append = utils.append_jsonl

    def stalled(path, row, **kwargs):
        if threading.current_thread().name == "panic-source":
            entered.set()
            assert release.wait(5)
        return append(path, row, **kwargs)

    monkeypatch.setattr(utils, "append_jsonl", stalled)
    try:
        bg.request_panic()
        assert entered.wait(3)
        assert exited.wait(3), "diagnostic storage must not gate Panic persistence/exit"
    finally:
        release.set()


def test_tray_quit_closes_the_active_git_setup_loop(settings, monkeypatch):
    import atexit
    import sys
    import types
    import launcher
    from tests.test_launcher_startup_quit import _WindowEvent
    owners, events = [], []
    original = background.Background

    def owner(*args, **kwargs):
        bg = original(*args, **kwargs)
        owners.append(bg)
        return bg

    webview = types.ModuleType('webview')
    webview.windows = []

    def destroy():
        events.append('setup destroyed')
        webview.windows.remove(window)

    window = SimpleNamespace(destroy=destroy, events=SimpleNamespace(before_show=_WindowEvent(), shown=_WindowEvent()))

    def create_window(*args, **kwargs):
        webview.windows.append(window)
        return window

    webview.create_window = create_window

    def run_setup(**kwargs):
        window.events.shown.set()
        owners[0].request_quit()
        closer = next((t for t in threading.enumerate() if t.name == 'ouroboros-quit'), None)
        if closer is not None:
            closer.join(timeout=3)  # its body runs off this UI thread
        assert events == ['setup destroyed'], 'Quit must end the setup window, not just its icon'
        assert webview.windows == [], 'the real window registry must be emptied'

    webview.start = run_setup
    monkeypatch.setitem(sys.modules, 'webview', webview)
    monkeypatch.setattr(background, 'indicator_class', lambda: None)
    monkeypatch.setattr(background.Background, 'listen', lambda *args: None)
    monkeypatch.setattr(atexit, 'register', lambda *args: None)
    monkeypatch.setattr(atexit, 'unregister', lambda *args: None)
    for name in ('_external_host_update', '_external_host_result', '_external_seed_bundle', '_launch_argv', '_launch_intent'):
        monkeypatch.setattr(launcher, name, getattr(launcher, name))
    for name, value in (('IS_WINDOWS', False), ('_headless', False), ('_external_ui', False),
                        ('_detect_headless', lambda: None), ('_shutdown_event', threading.Event()),
                        ('_agent_proc', None), ('_agent_job', None), ('_webview_window', None),
                        ('DATA_DIR', settings.parent), ('acquire_pid_lock', lambda: True),
                        ('automatic_launch_allowed', lambda *a: True), ('Background', owner),
                        ('paint_room', lambda window: None),  # no native paint in this fixture
                        ('check_git', lambda: False), ('stop_agent', lambda: events.append('ordinary stop'))):
        monkeypatch.setattr(launcher, name, value)
    launcher.main([])
    assert events == ['setup destroyed'] and owners[0].shutdown.is_set()
