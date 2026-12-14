"""Run main's early Quit/abort consumer with stale rows and no native effects."""
import atexit
import json
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

from tests.test_launcher_handoff_stop import native_guard as native_guard


class _WindowEvent(threading.Event):
    """A pywebview readiness bit and its registered window handlers."""

    def __init__(self):
        super().__init__()
        self.handlers = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self

    def set(self):
        super().set()
        for handler in self.handlers:
            handler()


def _finish_quit():
    """The quit's close body runs on its own non-daemon thread; this test orders it before main continues."""
    for thread in threading.enumerate():
        if thread.name == "ouroboros-quit":
            thread.join(timeout=5)
            assert not thread.is_alive(), "the startup close body must return"


@pytest.mark.parametrize(("identity", "door"), [
    ("ours", "tray"), ("foreign", "abort"), ("unknown", "setup_tray"),
    ("ours", "setup_options"), ("ours", "setup_head"),
])
def test_startup_quit_only_cleans_owned_or_identity_proven_server(native_guard, monkeypatch, tmp_path, door, identity):
    import launcher
    from ouroboros import claudexor_daemon, launcher_background as background, launcher_bootstrap as boot
    from ouroboros import launcher_onboarding, launcher_server_reaper

    state_dir = tmp_path / "state"
    state_dir.mkdir()
    stale = {"old": {"pid": 41, "ports": [8123]}}
    (state_dir / "extension_companions.json").write_text(json.dumps(stale))
    record = state_dir / "server_process.json"
    record.write_text(json.dumps({"pid": 42, "pgid": 0}))
    events, owners = [], []
    shutdown = threading.Event()
    monkeypatch.setattr(background, "indicator_class", lambda: None)
    monkeypatch.setattr(background.Background, "listen", lambda *a: None)
    monkeypatch.setattr(boot, "stop_bootstrap_commands", lambda **kw: events.append("bootstrap stop") or [])
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "stop_outcome",
                        lambda self: events.append("engine stop") or "stopped")

    def owner(*args, **kwargs):
        instance = background.Background(*args, **kwargs)
        owners.append(instance)
        return instance

    def awaited(*args):
        if door.startswith("setup_"):
            return True, 8124
        if door == "tray":
            owners[0].request_quit()  # returns at once; its body stops the owned server off this thread
            _finish_quit()
        else:
            shutdown.set()
        return False, 0

    monkeypatch.setattr(atexit, "register", lambda *a: None)
    monkeypatch.setattr(atexit, "unregister", lambda *a: None)
    monkeypatch.setattr("multiprocessing.active_children", lambda: [])
    webview = ModuleType("webview")
    webview.windows = []

    def create_window(title, **kwargs):
        assert door == "setup_tray", "a Quit accepted during a setup probe must not open a window"
        assert title == "Ouroboros — Setup" and kwargs['url'] == 'http://127.0.0.1:8124/onboarding'
        assert launcher._webview_window is None  # setup owns this window, not the main shell
        def destroy():
            events.append("setup window destroyed")
            webview.windows.remove(window)
        window = SimpleNamespace(destroy=destroy, events=SimpleNamespace(
            before_show=_WindowEvent(), shown=_WindowEvent(), closing=_WindowEvent(), closed=_WindowEvent()))
        webview.windows.append(window)
        events.append("setup window open")
        return window

    def start(**kwargs):
        assert door == "setup_tray" and len(webview.windows) == 1
        assert kwargs == {'private_mode': False, 'menu': []}
        webview.windows[0].events.shown.set()
        owners[0].request_quit()  # actual tray callback: it latches, and main's _on_closing runs off this thread
        assert shutdown.is_set() and owners[0].quit.is_set()
        _finish_quit()
        assert webview.windows == [], 'Quit must release setup webview.start without an owner close'
        assert shutdown.is_set() and owners[0].quit.is_set() and not owners[0].panic.is_set()
        events.append("setup loop returned")

    webview.create_window, webview.start = create_window, start
    monkeypatch.setitem(sys.modules, "webview", webview)
    monkeypatch.setattr(launcher_onboarding, 'NativeAppearance', lambda: SimpleNamespace(attach=lambda window: None))
    monkeypatch.setattr(launcher_onboarding, 'paint_room', lambda window: None)  # the macOS leaf; no events here
    monkeypatch.setattr(launcher_onboarding, 'fit_to_work_area', lambda window: None)  # the same leaf, on Windows
    monkeypatch.setattr(launcher_onboarding, 'setup_recovery_menu', lambda *a: [])
    def answer(_port, method, path):
        events.append((method, path))
        if (method, door) in {("OPTIONS", "setup_options"), ("HEAD", "setup_head")}:
            assert webview.windows == []
            owners[0].request_quit()
            _finish_quit()  # the close body has already seen no windows while the probe was in flight
            assert shutdown.is_set() and owners[0].quit.is_set()
        if method == "OPTIONS":
            return 405 if door == "setup_tray" else 404
        return 404

    monkeypatch.setattr(launcher_onboarding, '_answer', answer)
    real_thread = threading.Thread  # only the lifecycle thread is held back; the quit's closer really runs
    monkeypatch.setattr(launcher.threading, "Thread", lambda **kw: real_thread(**kw) if kw.get("name") == "ouroboros-quit"
                        else SimpleNamespace(start=lambda: None, join=lambda **kw: None, is_alive=lambda: False))
    for name in ("_external_ui", "_external_host_update", "_external_seed_bundle", "_launch_argv", "_launch_intent",
                 "_runtime_venv", "EMBEDDED_PYTHON"):
        monkeypatch.setattr(launcher, name, getattr(launcher, name))
    for name, value in {
        "IS_WINDOWS": True, "IS_MACOS": False, "_headless": False, "_runtime_venv": None,
        "_quit": launcher_server_reaper.QuitEngineStop(),
        "_agent_proc": SimpleNamespace(pid=42), "_webview_window": None, "_shutdown_event": shutdown,
        "DATA_DIR": tmp_path, "Background": owner, "_detect_headless": lambda: None,
        "_prepare_windows_webview_runtime": lambda: (True, ""), "acquire_pid_lock": lambda: True,
        "release_pid_lock": lambda: None, "automatic_launch_allowed": lambda *a: True,
        "stop_tray_before_exit": lambda release: release(),
        "remember_loaded_checkout": lambda *a, **kw: "", "check_git": lambda: True, "bootstrap_repo": lambda: True,
        "launcher_sources_changed": lambda *a, **kw: False,
        "_prepare_first_run_settings": lambda: ({}, door.startswith("setup_")),
        "_requested_server_port": lambda: 0, "_await_server_ready": awaited,
        "stop_agent": lambda: events.append("owned server stop"), "_server_process_record_path": lambda: record,
        "_recorded_server_identity": lambda row: identity, "_retained_shared_daemon_pids": lambda bounded=False: set(),
        "kill_pid_tree": lambda pid, **kw: events.append(("proven server", pid)), "_confirm_gone": lambda pid: True,
    }.items():
        monkeypatch.setattr(launcher, name, value)
    with pytest.raises(SystemExit) as exited:
        launcher.main([])
    assert exited.value.code == 0
    assert "owned server stop" in events
    # An owner's Quit during Git, setup or boot ends the owned engine once, after the server; an abort keeps it.
    # The close body's own stop, not main's later startup teardown, which then finds it decided.
    assert events.count("engine stop") == (door != "abort")
    servers = [index for index, event in enumerate(events) if event == "owned server stop"]
    assert door == "abort" or servers[0] < events.index("engine stop") < servers[1]
    assert [e for e in events if isinstance(e, tuple) and e[0] == "proven server"] == (
        [("proven server", 42)] if identity == "ours" else [])
    assert record.exists() == (identity == "unknown")
    assert json.loads((state_dir / "extension_companions.json").read_text()) == stale
    if door != "abort":
        assert "bootstrap stop" in events
    if door == "setup_tray":
        assert [e for e in events if isinstance(e, str) and e.startswith('setup')] == [
            "setup window open", "setup window destroyed", "setup loop returned"]
    if door in {"setup_options", "setup_head"}:
        assert webview.windows == []
        assert [e for e in events if isinstance(e, tuple) and e[0] in {"OPTIONS", "HEAD"}] == (
            [("OPTIONS", "/onboarding")] + ([("HEAD", "/")] if door == "setup_head" else []))
    assert not (state_dir / 'panic_stop.flag').exists()


def test_true_panic_keeps_runtime_finalizer(native_guard, monkeypatch, tmp_path):
    import logging
    from ouroboros import launcher_server_reaper, platform_layer

    (tmp_path / "state").mkdir()
    (tmp_path / "state/extension_companions.json").write_text(json.dumps({"companion": {"pid": 41, "ports": [8123]}}))
    events = []
    monkeypatch.setattr(platform_layer, "force_kill_pid", lambda pid: events.append(("pid", pid)))
    monkeypatch.setattr(platform_layer, "kill_process_on_port", lambda port: events.append(("port", port)))
    monkeypatch.setattr("multiprocessing.active_children", lambda: [])
    launcher_server_reaper.kill_runtime_orphans(tmp_path, lambda reason: events.append(reason),
                                               reason="panic_stop", log=logging.getLogger(__name__))
    assert events == ["panic_stop", ("pid", 41), ("port", 8123)]


@pytest.mark.parametrize(("window", "gesture", "kept", "stops"), [
    ("failed", "close", "", 1), ("failed", "close", "true", 0), ("failed", "panic", "", 0),
    ("failed", "tray_then_close", "true", 1), ("git", "close", "", 1), ("git", "close", "true", 0),
    ("headless", "none", "", 0)])
def test_closing_a_window_that_ends_startup_is_the_owners_quit(native_guard, monkeypatch, tmp_path, capsys, window,
                                                              gesture, kept, stops):
    """Closing the Startup Failed or Git-setup window ends the app: a Quit unless keep-running is saved, one engine
    stop after the server stop and before the PID lock's release; an accepted Panic decides nothing and waits for
    nothing; a startup failure with no owner gesture (headless, no signal) keeps the engine. The failed start's
    window, or a headless launcher's stderr, names its exit code, both log paths and its own masked last output."""
    import launcher
    from ouroboros import claudexor_daemon, launcher_background as background, launcher_bootstrap as boot
    from ouroboros import launcher_server_reaper
    from ouroboros.launcher_startup_failure import StartOutput

    secret = "sk-ant-api03-" + "B" * 90
    exited = threading.Event()
    exited.set()  # the server ended by itself before it served: its exit code is its own
    own_output = StartOutput(SimpleNamespace(returncode=3), SimpleNamespace(join=lambda timeout: None),
                             bytearray(f"ModuleNotFoundError: No module named 'x' ({secret})\n".encode()))

    events, owners, finalizers, decisions = [], [], [], []
    shutdown = threading.Event()
    quit_ = launcher_server_reaper.QuitEngineStop()
    real_stop_engine = quit_.stop_engine
    quit_.stop_engine = lambda **kw: decisions.append(kw) or real_stop_engine(**kw)
    monkeypatch.setattr(background, "indicator_class", lambda: None)
    monkeypatch.setattr(background.Background, "listen", lambda *a: None)
    monkeypatch.setattr(background, "keep_running_choice", lambda: kept)
    monkeypatch.setattr(boot, "stop_bootstrap_commands", lambda **kw: [])
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "stop_outcome",
                        lambda self: events.append("engine stop") or "stopped")

    def owner(*args, **kwargs):
        owners.append(background.Background(*args, **kwargs))
        return owners[-1]

    monkeypatch.setattr(atexit, "register", finalizers.append)
    monkeypatch.setattr(atexit, "unregister", lambda *a: None)
    monkeypatch.setattr("multiprocessing.active_children", lambda: [])
    webview = ModuleType("webview")
    webview.windows = []

    def create_window(title, **kwargs):
        assert title == {"failed": "Ouroboros — Startup Failed", "git": "Ouroboros — Setup Required"}[window]
        if window == "git":
            assert "js_api" not in kwargs and "install-btn" not in kwargs["html"], "the Git page installs nothing"
        else:  # its bridge opens the logs folder and nothing else; Copy details runs in the page itself
            assert [name for name in dir(kwargs["js_api"]) if not name.startswith("_")] == ["open_logs_folder"]
            for text in ("exited with code 3", "No module named", str(launcher._log_dir / "launcher.log"),
                         str(launcher._log_dir / "agent_stdout.log"), "Open logs folder", "Copy details"):
                assert text in kwargs["html"], text
            assert secret not in kwargs["html"]
        closed = SimpleNamespace(destroy=lambda: webview.windows.remove(closed), events=SimpleNamespace(
            before_show=_WindowEvent(), shown=_WindowEvent()))
        webview.windows.append(closed)
        return closed

    def start(**kwargs):  # the owner's gesture; the loop returns once the window is gone
        webview.windows[0].events.shown.set()
        if gesture == "panic":
            owners[0].panic.set()  # accepted: its non-daemon owner persists and exits
        if gesture == "tray_then_close":
            owners[0].request_quit()
            _finish_quit()
        events.append("window closed")

    webview.create_window, webview.start = create_window, start
    monkeypatch.setitem(sys.modules, "webview", webview)
    real_thread = threading.Thread
    monkeypatch.setattr(launcher.threading, "Thread", lambda **kw: real_thread(**kw) if kw.get("name") == "ouroboros-quit"
                        else SimpleNamespace(start=lambda: None, join=lambda **kw: None, is_alive=lambda: False))
    for name in ("_external_ui", "_external_host_update", "_external_seed_bundle", "_launch_argv", "_launch_intent",
                 "_runtime_venv", "EMBEDDED_PYTHON"):
        monkeypatch.setattr(launcher, name, getattr(launcher, name))
    for name, value in {
        "IS_WINDOWS": True, "IS_MACOS": False, "_headless": window == "headless", "_quit": quit_,
        "_agent_proc": None, "_agent_start": None, "_webview_window": None, "_shutdown_event": shutdown,
        "DATA_DIR": tmp_path, "Background": owner, "_detect_headless": lambda: None,
        "install_shutdown_signal_handlers": lambda handler: None,
        "_prepare_windows_webview_runtime": lambda: (True, ""), "acquire_pid_lock": lambda: True,
        "release_pid_lock": lambda: events.append("lock released"), "automatic_launch_allowed": lambda *a: True,
        "stop_tray_before_exit": lambda release: release(), "paint_room": lambda window: None,
        "remember_loaded_checkout": lambda *a, **kw: "", "check_git": lambda: window != "git",
        "bootstrap_repo": lambda: True, "launcher_sources_changed": lambda *a, **kw: False,
        "_prepare_first_run_settings": lambda: ({}, False), "_requested_server_port": lambda: 0,
        "_await_server_ready": lambda *a: (False, 0), "_cleanup_recorded_server_process": lambda reason: False,
        "stop_agent": lambda: events.append("owned server stop") or True,
        "_start_output": own_output, "_agent_exit_before_ready": exited,
    }.items():
        monkeypatch.setattr(launcher, name, value)
    try:
        launcher.main([])
    except SystemExit as ended:
        assert ended.code == 1
    for finalizer in finalizers:  # atexit, after main
        finalizer()
    if window == "headless":  # the same details on stderr: exit code, both paths, the masked last output
        printed = capsys.readouterr().err
        for text in ("exited with code 3", f"Launcher log: {launcher._log_dir / 'launcher.log'}",
                     f"Server output log: {launcher._log_dir / 'agent_stdout.log'}", "Last output from this start:",
                     "No module named 'x'"):
            assert text in printed, text
        assert secret not in printed
    assert events.count("engine stop") == stops
    if stops:
        assert events.index("engine stop") < events.index("lock released")
        assert window == "git" or events.index("owned server stop") < events.index("engine stop")
    if gesture == "panic":
        assert decisions == [] and quit_.disclosed is None, "an accepted Panic owns the exit: no new decision or wait"
    assert "lock released" in events


class _Halt(Exception):
    """The flow reached the main window's boot: the setup window ended without any Quit."""


@pytest.mark.parametrize(("window", "gesture", "stops"), [
    ("git", "cmd_q", 1), ("setup", "cmd_q", 1), ("failed", "cmd_q", 1), ("notice", "cmd_q", 1),
    ("git", "panic_then_cmd_q", 0), ("setup", "panic_then_cmd_q", 0), ("failed", "panic_then_cmd_q", 0),
    ("notice", "panic_then_cmd_q", 0), ("setup", "completed", 0), ("setup", "close", 0),
    ("notice", "close", 1), ("notice", "close_keep_running", 0),
    ("notice", "fused", 0), ("notice", "close_before_handoff", 1),
    ("notice", "fused_quit_gap", 1), ("notice", "fused_quit_published", 1), ("setup", "browser_restart", 0)])
def test_a_macos_app_quit_over_a_window_before_the_main_one_is_the_owners_quit(native_guard, monkeypatch, tmp_path,
                                                                                window, gesture, stops):
    """Cmd+Q, Dock Quit or logout over a pre-main window reaches AppKit's delegate,
    installed at that window's ``before_show``. It answers ``NSTerminateLater`` (a logout is never cancelled), and
    the closer's exit answers AppKit: server stop, one engine stop, PID lock, exit, with no window destroyed first.
    An accepted Panic decides nothing and waits for nothing. Completing/closing a working Setup continues startup;
    closing the two-404 notice instead ends startup using the ordinary pre-main close policy."""
    import launcher
    from ouroboros import claudexor_daemon, launcher_background as background, launcher_bootstrap as boot
    from ouroboros import launcher_onboarding, launcher_server_reaper, launcher_startup_failure
    from tests.test_launcher_background import NSApp, Window, appkit_doubles

    app = NSApp()
    mac = appkit_doubles(monkeypatch, app)
    events, owners, finalizers, decisions, created = [], [], [], [], {}
    ui_queue = []  # Cocoa's GUI loop, separate from the crash presenter
    tools = ModuleType("PyObjCTools")
    tools.AppHelper = SimpleNamespace(callAfter=ui_queue.append)
    monkeypatch.setitem(sys.modules, "PyObjCTools", tools)
    shutdown = threading.Event()
    fuse = launcher_startup_failure.CrashFuse(launcher.APP_VERSION, tmp_path, launcher.CRASH_WINDOW_SEC)
    native_origins = []
    quit_ = launcher_server_reaper.QuitEngineStop()
    real_stop_engine = quit_.stop_engine
    quit_.stop_engine = lambda **kw: decisions.append(kw) or real_stop_engine(**kw)
    monkeypatch.setattr(background, "indicator_class", lambda: mac.MacStatusItem)
    monkeypatch.setattr(background.Background, "listen", lambda *a: None)
    # An explicit Quit still ends the engine with keep-running on.
    monkeypatch.setattr(background, "keep_running_choice", lambda: "" if gesture in {"close", "close_before_handoff"}
                        else "true")
    monkeypatch.setattr(background.os, "_exit", lambda code: events.append(("process exit", code)))
    monkeypatch.setattr(boot, "stop_bootstrap_commands", lambda **kw: [])
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "stop_outcome",
                        lambda self: events.append("engine stop") or "stopped")

    def owner(*args, **kwargs):
        owners.append(background.Background(*args, **kwargs))
        return owners[-1]

    monkeypatch.setattr(atexit, "register", finalizers.append)
    monkeypatch.setattr(atexit, "unregister", lambda *a: None)
    monkeypatch.setattr("multiprocessing.active_children", lambda: [])
    webview = ModuleType("webview")
    webview.windows = []

    def create_window(title, **kwargs):
        if title == f"Ouroboros v{launcher.APP_VERSION}":
            assert gesture != "fused_quit_gap", "an accepted Quit must prevent Main publication"
            if gesture in {"fused", "fused_quit_published"}:
                assert "url" not in kwargs and "Ouroboros stopped" in kwargs["html"]
                assert callable(kwargs["js_api"].open_logs_folder) and callable(kwargs["js_api"].panic_stop)
            elif gesture == "browser_restart":
                assert kwargs["url"] == "http://127.0.0.1:8125/?_ouro_desktop=1"
                # Examine the real bridge resolver; don't start a download or write a file.
                resolver, = (cell.cell_contents for cell in kwargs["js_api"].download_file_to_downloads.__closure__
                             if getattr(cell.cell_contents, "__name__", None) == "_resolve_bridge_file_url")
                assert resolver("/api/files/download") == "http://127.0.0.1:8125/api/files/download"
                with pytest.raises(ValueError, match="port must match"):
                    resolver("http://127.0.0.1:8124/api/files/download")
            else:
                assert (window, gesture) == ("setup", "close"), "no bare main page after dismissing the notice"
                assert kwargs["url"] == "http://127.0.0.1:8124/?_ouro_desktop=1"
            if "url" in kwargs:
                api = kwargs["js_api"]
                assert callable(api.open_peer_ui) and callable(api.panic_stop)
                assert api._background is owners[0] and owners[0].open_external is launcher._open_browser_detached
            if gesture in {"browser_restart", "fused_quit_published"}:
                return SimpleNamespace(**kwargs, events=SimpleNamespace(**{
                    name: _WindowEvent() for name in ("before_show", "shown", "closed")
                }))  # publication does not start the native loop
            raise _Halt()
        assert title == {"git": "Ouroboros — Setup Required", "setup": "Ouroboros — Setup",
                         "notice": "Ouroboros — Setup", "failed": "Ouroboros — Startup Failed"}[window]
        if window == "notice":
            assert "url" not in kwargs and "js_api" not in kwargs
            for text in ("Setup cannot open", "local Ouroboros server answered", "web/index.html", "logs/launcher.log"):
                assert text in kwargs["html"]
            assert "older than" not in kwargs["html"] and "stay as they are" not in kwargs["html"]
        made = Window()
        made.events = SimpleNamespace(**{name: _WindowEvent() for name in ("before_show", "shown", "closing", "closed")})

        def destroy():
            events.append("window destroyed")
            webview.windows.remove(made)
            made.events.closed.set()

        def dismiss():
            made.events.closing.set()  # the red button, unlike NSWindow.close(), asks the delegate first
            destroy()

        made.gui = SimpleNamespace(__name__="webview.platforms.cocoa")
        made.native = SimpleNamespace(close=destroy)
        made.destroy, made.dismiss = destroy, dismiss
        created.update(kwargs, window=made)
        webview.windows.append(made)
        return made

    def start(**kwargs):
        if "func" in kwargs:
            assert gesture == "browser_restart", "Quit after publication must not enter a new native loop"
            assert kwargs["menu"] == [(8125, launcher._agent_proc)]
            raise _Halt()
        for shown in list(webview.windows):
            shown.events.before_show.set()  # on the main thread, pywebview's own delegate already set
            shown.events.shown.set()
        if gesture == "completed":
            assert created["js_api"].onboarding_finished({"ok": True, "restart_required": True}) == "ok"
            (finish,) = ui_queue
            finish()
            return
        if gesture in {"fused", "fused_quit_gap", "fused_quit_published", "close_before_handoff"}:
            fuse.trip(None, 5, True)
            for thread in threading.enumerate():
                if thread.name == "ouroboros-crash-fuse-page":
                    thread.join(timeout=5)
            (handoff,) = ui_queue
            if gesture == "close_before_handoff":
                created["window"].dismiss()
            handoff()
            return
        if gesture == "browser_restart":
            created["window"].dismiss()  # web setup never called the native bridge
            launcher._agent_proc = SimpleNamespace(pid=43, poll=lambda: None)
            launcher._generation_port = 8125
            return
        if gesture.startswith("close"):
            created["window"].dismiss()
            return
        if gesture.startswith("panic"):
            owners[0].panic.set()  # accepted: its non-daemon owner persists and exits
        answer = app.delegate().applicationShouldTerminate_(app)
        if answer == 1:
            raise SystemExit("AppKit's YES ended the process: no teardown, no engine stop")
        assert answer == 2, "NSTerminateLater: AppKit (and a logout) waits for this process's exit, never cancelled"
        _finish_quit()  # the closer, on its own thread, while AppKit's main thread waits
        if not gesture.startswith("panic"):
            assert ("process exit", 0) in events, "the pending terminate is answered by the exit"
            raise SystemExit("process exited")  # natively nothing of main runs after the exit

    webview.create_window, webview.start = create_window, start
    monkeypatch.setitem(sys.modules, "webview", webview)
    monkeypatch.setattr(launcher_onboarding, 'NativeAppearance', lambda: SimpleNamespace(attach=lambda window: None))
    monkeypatch.setattr(launcher_onboarding, 'paint_room', lambda window: None)
    monkeypatch.setattr(launcher_onboarding, 'setup_recovery_menu', lambda *a: [])
    monkeypatch.setattr(launcher_onboarding, '_setup_page_status', lambda _port: 404 if window == "notice" else 405)
    monkeypatch.setattr(launcher_onboarding, '_main_page_status', lambda _port: 404 if window == "notice" else 200)
    monkeypatch.setattr(launcher.tempfile, "gettempdir", lambda: str(tmp_path))
    awaited = []

    def await_ready(*args, **kwargs):
        awaited.append(kwargs)
        if kwargs.get("after_setup"):
            if gesture == "completed":
                raise _Halt()  # the recycle's wait after a completed setup: startup goes on
            if gesture == "browser_restart":
                return real_await_ready(*args, **kwargs)
            assert gesture == "close"
        return (window != "failed", 8124)

    def shell_facts():
        if gesture == "fused_quit_gap":
            assert webview.windows == [] and launcher._webview_window is None
            owners[0].request_quit()
            _finish_quit()  # the startup close really completed before Main publication
            assert events[-1] == "engine stop"
        return {}

    def quote_origin(native, url):
        if gesture == "fused_quit_published":
            assert native is launcher._webview_window and url == ""
            owners[0].request_quit()
            _finish_quit()  # finish via leave (Main was published), not end_setup
        else:
            native_origins.append(("quote", url))

    real_await_ready = launcher._await_server_ready
    real_thread = threading.Thread
    monkeypatch.setattr(launcher.threading, "Thread", lambda **kw: real_thread(**kw)
                        if kw.get("name") in {"ouroboros-quit", "ouroboros-crash-fuse-page"}
                        else SimpleNamespace(start=lambda: None, join=lambda **kw: None, is_alive=lambda: False))
    for name in ("_external_ui", "_external_host_update", "_external_seed_bundle", "_launch_argv", "_launch_intent",
                 "_runtime_venv", "EMBEDDED_PYTHON"):
        monkeypatch.setattr(launcher, name, getattr(launcher, name))
    for name, value in {
        "IS_WINDOWS": False, "IS_MACOS": True, "_headless": False, "_quit": quit_,
        "_crash_fuse": fuse,
        "_agent_proc": SimpleNamespace(pid=42) if window in {"setup", "notice"} else None, "_agent_start": None,
        "_webview_window": None, "_shutdown_event": shutdown, "DATA_DIR": tmp_path, "Background": owner,
        "_generation_port": None, "_generation_binding": None,
        "_detect_headless": lambda: None, "acquire_pid_lock": lambda: True,
        "release_pid_lock": lambda: events.append("lock released"), "automatic_launch_allowed": lambda *a: True,
        "stop_tray_before_exit": lambda release: release(), "paint_room": lambda window: None,
        "remember_loaded_checkout": lambda *a, **kw: "", "check_git": lambda: window != "git",
        "bootstrap_repo": lambda: True, "launcher_sources_changed": lambda *a, **kw: False,
        "_prepare_first_run_settings": lambda: ({}, window in {"setup", "notice"}), "_requested_server_port": lambda: 0,
        "_await_server_ready": await_ready, "_cleanup_recorded_server_process": lambda reason: False,
        "_request_agent_restart": lambda: events.append("recycle"), "_shell_facts": shell_facts,
        "enable_quote_menu": quote_origin,
        "stop_agent": lambda: events.append("owned server stop") or True, "_start_output": None,
    }.items():
        monkeypatch.setattr(launcher, name, value)
    if gesture == "fused_quit_published":
        monkeypatch.setattr(launcher, "_kill_orphaned_children",
                            lambda *, reason, ports: events.append((reason, ports)))
        monkeypatch.setattr(background, "stop_tray_before_exit", lambda release: release())
    if gesture in {"browser_restart", "fused_quit_published"}:
        monkeypatch.setattr(launcher, "attach_media_permissions",
                            lambda native, url: native_origins.append(("media", url)) or native)
        monkeypatch.setattr(background.Background, "attach", lambda self, native: native)
    if gesture == "browser_restart":
        monkeypatch.setattr(launcher, "setup_recovery_menu", lambda native, read: [read()])
    try:
        launcher.main([])
    except SystemExit as exited:
        assert not gesture.startswith("close"), "ordinary Close must not look like a startup failure or AppKit Quit"
        assert exited.code in (0, 1, "process exited"), exited.code
    except _Halt:
        assert events == (["window destroyed", "recycle"] if gesture == "completed" else ["window destroyed"])
        assert (window, gesture) in {("setup", "completed"), ("setup", "close"), ("notice", "fused"),
                                     ("setup", "browser_restart")}
    else:
        assert gesture not in {"completed", "fused"}, "the programmatic close must reach the next startup step"
        if gesture.startswith("close"):
            assert window == "notice", "closing ordinary Setup must reach Main"
            assert shutdown.is_set() and not owners[0].quit.is_set()
            assert events[:2] == ["window destroyed", "owned server stop"] and events.count("owned server stop") == 1
        if gesture == "fused_quit_published":
            assert ("stopped_window_close", False) in events and ("process exit", 0) in events
        if gesture == "fused_quit_gap":
            assert not webview.windows and ("process exit", 0) not in events
    for finalizer in finalizers:  # atexit, after main
        finalizer()
    assert type(app.delegate()).__name__ == "OuroborosAppDelegate", "installed at the setup window's before_show"
    assert events.count("engine stop") == stops
    if stops:
        assert events.index("engine stop") < events.index("lock released")
        assert window == "git" or events.index("owned server stop") < events.index("engine stop")
        if gesture == "cmd_q":
            assert events.index("lock released") < events.index(("process exit", 0))
            assert "window destroyed" not in events[:events.index(("process exit", 0))], "none closes inside AppKit's wait"
    if gesture.startswith("panic"):
        assert not any(isinstance(event, tuple) for event in events), "Panic owns the exit: none from Quit"
        assert decisions == [] and quit_.disclosed is None, "an accepted Panic owns the exit: no new decision or wait"
    if gesture == "completed":
        assert not quit_.requested.is_set() and not owners[0].quit.is_set(), "a programmatic destroy is no Quit"
    if gesture == "browser_restart":
        assert awaited == [{}, {"after_setup": True}]
        assert native_origins == [("quote", "http://127.0.0.1:8125"), ("media", "http://127.0.0.1:8125")]


def test_the_windows_box_before_pywebview_names_the_real_launcher_log(native_guard, monkeypatch, caplog):
    """When WebView2/pythonnet cannot start, the native box is the only window: it names launcher.log's own path."""
    import launcher
    from ouroboros import delegate_recovery, launcher_windows_runtime

    shown = []
    monkeypatch.setattr(delegate_recovery, "observe_restart_parent", lambda: {})
    for name in ("_external_ui", "_external_host_update", "_external_seed_bundle", "_launch_argv", "_launch_intent"):
        monkeypatch.setattr(launcher, name, getattr(launcher, name))
    monkeypatch.setattr(launcher, "IS_WINDOWS", True)
    monkeypatch.setattr(launcher, "_prepare_windows_webview_runtime", lambda: (False, "WebView2 is missing"))
    monkeypatch.setattr(launcher_windows_runtime, "_show_windows_message", lambda title, message: shown.append((title, message)))
    monkeypatch.setattr(launcher, "acquire_pid_lock", lambda: pytest.fail("no lock before the runtime exists"))
    launcher.main([])
    assert shown == [("Ouroboros — Startup Failed", "Ouroboros couldn't open its window.\n\n"
                      "Try launching from a fresh Windows download.\n\n"
                      f"Check {launcher._log_dir / 'launcher.log'} for details.")]
    assert "WebView2 is missing" in caplog.text


@pytest.mark.parametrize(("panic", "legacy_input"), [(False, False), (False, True), (True, False), (True, True)])
def test_windows_source_webview_preflight_stays_between_panic_and_server(native_guard, monkeypatch, tmp_path,
                                                                      panic, legacy_input):
    import launcher
    from ouroboros import delegate_recovery, launcher_windows_runtime, platform_layer, server_control
    from ouroboros.launcher_bootstrap import BUNDLE_MANIFEST_NAME

    shown = []
    for name in ("_external_ui", "_external_host_update", "_external_seed_bundle", "_launch_argv", "_launch_intent"):
        monkeypatch.setattr(launcher, name, getattr(launcher, name))
    monkeypatch.setattr(launcher, "IS_WINDOWS", True)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(launcher, "IS_MACOS", False)
    monkeypatch.setattr(launcher, "_headless", False)
    # body_switch can preserve --seed-bundle without preserving the one-shot handoff environment marker.
    monkeypatch.setattr(launcher, "_reset_legacy_input", legacy_input)
    monkeypatch.setattr(delegate_recovery, "observe_restart_parent", lambda: {})
    monkeypatch.setattr(launcher, "prepare_windows_desktop_identity", lambda seed: None)
    monkeypatch.setattr(launcher, "_prepare_windows_webview_runtime", lambda: (True, ""))
    monkeypatch.setattr(launcher, "_detect_headless", lambda: None)
    monkeypatch.setattr(launcher, "attach_every_window", lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "webview", ModuleType("webview"))
    monkeypatch.setattr(launcher, "acquire_pid_lock", lambda: True)
    monkeypatch.setattr(atexit, "register", lambda *_: None)
    monkeypatch.setattr(server_control, "pin_panic_root", lambda *_: None)
    monkeypatch.setattr(launcher, "handed_panic_input", lambda *args: None)
    monkeypatch.setattr(launcher, "automatic_launch_allowed", lambda *args: not panic)
    monkeypatch.setattr(launcher_windows_runtime, "_show_windows_message", lambda title, message: shown.append((title, message)))
    monkeypatch.setattr(launcher, "Background", lambda *_a, **_kw: pytest.fail("preflight did not stop startup"))

    def preflight(manifest, interpreters, hint):
        assert manifest == tmp_path / BUNDLE_MANIFEST_NAME
        assert interpreters == platform_layer.embedded_python_candidates(tmp_path)
        assert hint == f"Check {launcher._log_dir / 'launcher.log'} for details."
        assert not panic, "Panic must prevent managed WebView2 preflight"
        return False, "CLR refused the assembly"

    monkeypatch.setattr(launcher, "prepare_windows_source_webview", preflight)
    launcher.main(["--seed-bundle", str(tmp_path), "--launch-intent", "automatic"])
    assert shown == ([] if panic else [(
        "Ouroboros — Startup Failed", "Ouroboros couldn't open its window.\n\n"
        "Try launching from a fresh Windows download.\n\n"
        f"Check {launcher._log_dir / 'launcher.log'} for details.",
    )])


@pytest.mark.parametrize("case", ["other_copy", "activated", "no_activation", "automatic"])
def test_windows_handoff_losing_the_lock_can_show_a_notice_without_pywebview(native_guard, monkeypatch, tmp_path, case):
    import launcher
    from ouroboros import delegate_recovery

    shown, activated = [], []
    for name in ("_external_ui", "_external_host_update", "_external_seed_bundle", "_launch_argv", "_launch_intent"):
        monkeypatch.setattr(launcher, name, getattr(launcher, name))
    monkeypatch.setattr(launcher, "IS_WINDOWS", True)
    monkeypatch.setattr(launcher, "IS_MACOS", False)
    monkeypatch.setattr(launcher, "_headless", False)
    monkeypatch.setattr(launcher, "_reset_legacy_input", False)
    monkeypatch.setattr(delegate_recovery, "observe_restart_parent", lambda: {})
    monkeypatch.setattr(launcher, "prepare_windows_desktop_identity", lambda seed: None)
    monkeypatch.setattr(launcher, "_prepare_windows_webview_runtime", lambda: (True, ""))
    monkeypatch.setattr(launcher, "_detect_headless", lambda: None)
    monkeypatch.setattr(launcher, "attach_every_window", lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "webview", ModuleType("webview"))  # importing the module is OK; no renderer exists
    monkeypatch.setattr(launcher, "acquire_pid_lock", lambda: False)
    monkeypatch.setattr(launcher, "other_copy_line", lambda *_: "Quit the other copy." if case == "other_copy" else "")
    monkeypatch.setattr(launcher, "activate_running_instance", lambda *_: activated.append(True) or case == "activated")
    monkeypatch.setattr(launcher, "_show_windows_message", lambda *args: shown.append(args))

    launcher.main(["--seed-bundle", str(tmp_path), "--launch-intent", "automatic" if case == "automatic" else "owner"])
    assert activated == ([] if case == "automatic" else [True])
    assert shown == {
        "other_copy": [("Ouroboros is already running", "Quit the other copy.")],
        "no_activation": [("Ouroboros is already running", "Only one instance can run at a time.")],
        "activated": [], "automatic": [],
    }[case]
