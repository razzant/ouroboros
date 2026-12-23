"""Regression checks for restart/reconnect client behavior."""

import errno
import inspect
import json
import os
import pathlib
import socket
from types import SimpleNamespace

import pytest

from tests._work_stop_helpers import owner_restart_generation  # noqa: F401 - fixture reuse

REPO = pathlib.Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def test_server_enables_ws_ping_and_heartbeat():
    server_source = _read("server.py")
    helper_source = _read("ouroboros/server_runtime.py")
    assert "ws_heartbeat_loop" in server_source or "ws_heartbeat_loop" in helper_source
    assert '"type": "heartbeat"' in server_source or '"type": "heartbeat"' in helper_source
    assert "ws_ping_interval=20" in server_source
    assert "ws_ping_timeout=20" in server_source


def test_index_page_disables_cache():
    server_source = _read("server.py")
    helper_source = _read("ouroboros/server_web.py")
    assert "cache-control" in server_source.lower() or "cache-control" in helper_source.lower()


def test_find_free_port_waits_for_preferred_port():
    """find_free_port should retry the preferred port before falling back."""
    import threading
    from ouroboros.server_entrypoint import find_free_port

    # Grab any available port for isolation
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        preferred = s.getsockname()[1]

    # Block the preferred port with a listener that releases after a short delay
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    blocker.bind(("127.0.0.1", preferred))
    blocker.listen(1)

    def _release():
        import time
        time.sleep(1.0)
        blocker.close()

    threading.Thread(target=_release, daemon=True).start()

    # With wait_retries=6 × 0.5s = 3s budget, it should get the preferred port
    result = find_free_port("127.0.0.1", preferred, wait_retries=6, wait_interval=0.5)
    assert result == preferred, f"Expected preferred port {preferred}, got {result}"


_HELD = OSError(errno.EADDRINUSE, "Address already in use")


def test_find_free_port_falls_back_when_stuck(monkeypatch):
    """find_free_port should fall back to a nearby port if preferred stays busy.

    On Windows, SO_REUSEADDR allows binding to a port already in LISTEN state,
    so the real-socket blocking approach does not reliably prevent rebind.
    We use monkeypatching to guarantee the preferred port stays unavailable.
    """
    from ouroboros import server_entrypoint

    preferred = 51234  # arbitrary high port unlikely to collide
    monkeypatch.setattr(server_entrypoint, "_bind_refusal", lambda _host, port: _HELD if port == preferred else None)
    result = server_entrypoint.find_free_port("127.0.0.1", preferred, max_tries=10, wait_retries=2, wait_interval=0.05)
    assert result != preferred, f"Should have fallen back, but got preferred {preferred}"


def test_find_free_port_retries_fallback_range_until_port_frees(monkeypatch):
    """Fallback scanning should keep retrying instead of returning the busy preferred port."""
    from ouroboros import server_entrypoint

    preferred = 41000
    attempts = {preferred: 0, preferred + 1: 0, preferred + 2: 0, preferred + 3: 0}

    def refusal(_host: str, port: int):
        attempts[port] += 1
        return None if port == preferred + 1 and attempts[port] >= 3 else _HELD

    monkeypatch.setattr(server_entrypoint, "_bind_refusal", refusal)

    result = server_entrypoint.find_free_port(
        "127.0.0.1",
        preferred,
        max_tries=4,
        wait_retries=3,
        wait_interval=0,
    )

    assert result == preferred + 1
    assert attempts[preferred] == 3
    assert attempts[preferred + 1] == 3


def test_find_free_port_raises_when_range_stays_busy(monkeypatch):
    """find_free_port should fail clearly instead of returning a known-busy port."""
    from ouroboros import server_entrypoint

    monkeypatch.setattr(server_entrypoint, "_bind_refusal", lambda _host, _port: _HELD)
    with pytest.raises(OSError, match=r"42000-42002 on 127\.0\.0\.1 \(Address already in use\)"):
        server_entrypoint.find_free_port("127.0.0.1", 42000, max_tries=3, wait_retries=2, wait_interval=0)


@pytest.mark.parametrize("refusal, waits, neighbours, windows", [
    (OSError(errno.EADDRNOTAVAIL, "Can't assign requested address"), True, False, False),  # may come up after a boot
    (socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution"), True, False, False),
    (socket.gaierror(socket.EAI_NONAME, "nodename nor servname provided"), False, False, False),  # a typo never will
    (OSError(errno.EACCES, "Permission denied"), False, True, False),  # a port below 1024: another one, no waiting
    (OSError(errno.EACCES, "Access forbidden"), True, True, True),  # Windows says so of an exclusive holder that may leave
])
def test_only_an_answer_about_the_port_leads_to_another_one(monkeypatch, caplog, refusal, waits, neighbours, windows):
    """The start names the system's own answer: one about the address stays on its port and is raised as it was given,
    after a wait only while it may pass; one about the port goes on to the neighbours."""
    from ouroboros import platform_layer, server_entrypoint

    asked, slept, said = [], [], f"192.0.2.8 port 43000 does not open: {refusal}"

    def sleep(seconds):
        assert neighbours or said in caplog.text, "said before the first wait"
        slept.append(seconds)

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", windows)
    monkeypatch.setattr(server_entrypoint, "_bind_refusal", lambda _host, port: asked.append(port) or refusal)
    monkeypatch.setattr(server_entrypoint, "time", SimpleNamespace(sleep=sleep))
    with pytest.raises(OSError) as raised:
        server_entrypoint.find_free_port("192.0.2.8", 43000, max_tries=3, wait_retries=4, wait_interval=0.5)

    assert set(asked) == ({43000, 43001, 43002} if neighbours else {43000})
    assert len(slept) == (0 if not waits else 6 if neighbours else 3), slept
    assert refusal.strerror in str(raised.value) and (raised.value is refusal) is not neighbours
    assert (said in caplog.text) is not neighbours


def test_an_address_that_comes_up_during_the_wait_opens_on_its_own_port(monkeypatch):
    """A service on a LAN address whose network starts after it: the port asked for, never a neighbour."""
    from ouroboros import server_entrypoint

    answers = [OSError(errno.EADDRNOTAVAIL, "Can't assign requested address")] * 2 + [None]
    monkeypatch.setattr(server_entrypoint, "_bind_refusal", lambda _host, _port: answers.pop(0))
    assert server_entrypoint.find_free_port("192.0.2.8", 43000, wait_retries=4, wait_interval=0) == 43000


_ENVIRONMENT = "OUROBOROS_SERVER_HOST in this process's environment"


@pytest.mark.parametrize("explicit, env_host, saved_host, managed, source", [
    (True, "", "127.0.0.1", "", "--host"), (False, "192.0.2.8", "127.0.0.1", "", _ENVIRONMENT),
    (False, "192.0.2.8", "192.0.2.8", "", _ENVIRONMENT),  # it wins over the same value in the file
    (False, "192.0.2.8", "192.0.2.8", "1", "settings.json"),  # a launcher hands the saved address on as environment
    (False, "", "192.0.2.8", "", "settings.json"), (False, "", None, "", "The address is the default."),
])
def test_a_start_whose_address_does_not_open_says_why_and_where_it_is_written(monkeypatch, tmp_path, caplog, explicit,
                                                                            env_host, saved_host, managed, source):
    import server

    def refuse(*_args, **_kwargs):
        raise OSError(errno.EADDRNOTAVAIL, "Can't assign requested address")

    from ouroboros import config

    document = tmp_path / "settings.json"
    if saved_host is not None:
        document.write_text(json.dumps({"OUROBOROS_SERVER_HOST": saved_host}), encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", document)
    monkeypatch.setenv("OUROBOROS_SERVER_HOST", env_host)
    monkeypatch.setenv("OUROBOROS_MANAGED_BY_LAUNCHER", managed)
    # The merged view answers the environment for the document's key, so it cannot tell where the address is written.
    monkeypatch.setattr(server, "load_settings", lambda: {"OUROBOROS_SERVER_HOST": env_host or saved_host or "127.0.0.1"})
    monkeypatch.setattr(server, "parse_server_args",
                        lambda *_a, **_k: SimpleNamespace(host="192.0.2.8", port=8765, host_explicit=explicit))
    monkeypatch.setattr(server, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server, "get_network_auth_startup_warning", lambda _host: "")
    monkeypatch.setattr(server, "validate_network_auth_configuration", lambda _host: "")
    monkeypatch.setattr(server, "find_free_port", refuse)
    monkeypatch.setattr(server, "_SignalStopServer", lambda _config: SimpleNamespace(watch_launcher_stop=lambda: None))

    assert server.main() == 2
    said = caplog.messages[-1]
    assert said.startswith("Server not started: 192.0.2.8 port 8765 did not open: Can't assign requested address.")
    assert source in said and "127.0.0.1" in said and "No free port" not in said


@pytest.mark.parametrize("host, refusal, step, windows", [
    ("http://127.0.0.1", socket.gaierror(socket.EAI_NONAME, "not known"), "without http:// and without a port", False),
    ("a-name", socket.gaierror(socket.EAI_AGAIN, "Temporary failure"), "start again when the network is up", False),
    ("127.0.0.1", OSError(errno.EADDRINUSE, "No free port available in range 8765-8774"), "Stop what holds them, or give", False),
    ("127.0.0.1", OSError(errno.EACCES, "No free port available in range 80-89"), ". Give another port in OUROBOROS_SERVER_PORT", False),
    ("127.0.0.1", OSError(errno.EACCES, "No free port available in range 8765-8774"), "Stop what holds them, or give", True),
    ("127.0.0.1", OSError(errno.ERANGE, "No free port available in range 70000-70009"), ". Give another port in OUROBOROS_SERVER_PORT", False),
])
def test_the_refusal_names_the_step_that_helps_its_own_cause(monkeypatch, tmp_path, host, refusal, step, windows):
    from ouroboros import config, platform_layer
    from ouroboros.server_entrypoint import bind_refusal_words

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", windows)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    said = bind_refusal_words(SimpleNamespace(host=host, port=8765, host_explicit=True), refusal)
    assert refusal.strerror in said and step in said


def test_task_done_live_summary_distinguishes_typed_failure():
    source = _read("web/modules/log_events.js")
    assert "export function taskOutcomeSeverity" in source
    assert "export function taskPresentation" in source
    assert "outcome_axes?.execution?.status" in source
    assert "['degraded', 'best_effort'].includes(execution)" in source
    assert "['degraded', 'best_effort'].includes(objective)" in source
    assert "const severity = taskOutcomeSeverity(evt);" in source
    # v6.82 (P5): the severity -> card-phase mapping is ONE shared reducer, so
    # live task_done, history task_summary rows and the terminal replay
    # fallback cannot drift (a cancelled root must never render as done).
    assert "export function taskTerminalPhase" in source
    assert "if (severity === 'cancelled') return 'cancelled';" in source
    assert "if (severity === 'error') return 'error';" in source
    assert "if (severity === 'warn') return 'warn';" in source
    assert source.count("taskTerminalPhase(evt)") >= 2
    assert "const terminal = taskDoneIsTerminal(evt)" in source
    # A Logs row says how work ended even before its record is terminal, whether its result was rejected or it was cut off.
    assert "const presentation = taskPresentation(terminal || failed ? taskTerminalPhase(evt) : 'working'," in source
    assert "headline: presentation.headline" in source


def test_no_severity_keyed_visibility_writer_survives_restart_paths():
    """A warn/error/cancelled task keeps its block WITHOUT any writer forcing it.

    Card presence used to be a sticky flag written from two places for exactly
    this case: the live terminal frame (`summary.terminal && summary.phase ===
    'warn'`) and the history replay's `needsVisibleTerminal` branch. Two
    writers for one fact is how a cancelled root could come back from a reload
    as Done, so both are gone and the ONE predicate decides from the record's
    own facts. The predicate's clauses are pinned in the static contract
    fixture, and the BEHAVIOUR (a zero-tool failed turn keeps its block live
    and after a reload, a done one does not) in
    `web/tests/chat_activity_block.test.js`; this guards only that no
    severity-keyed visibility writer comes back on either restart path.
    """
    source = _read("web/modules/chat.js")
    assert "needsVisibleTerminal" not in source
    assert "summary.phase === 'warn'" not in source


def test_restart_watchdog_waits_for_uvicorn_exit():
    source = _read("server.py")
    assert "_uvicorn_exited = threading.Event()" in source
    assert "_uvicorn_exited.wait(timeout=force_exit_timeout_sec)" in source
    assert "_uvicorn_exited.set()" in source


def test_owner_restart_copy_is_explicit_about_stopped_task(tmp_path, monkeypatch, owner_restart_generation):  # noqa: F811 - pytest fixture
    from types import SimpleNamespace
    import server

    from ouroboros import server_restart

    source = _read("ouroboros/server_restart.py")
    assert "Stopping active task. New settings apply to the next message." in source
    assert "prepare_owner_restart" in source
    assert "owner_restart_no_resume" not in source
    # Checkout gate first (a refusal leaves the server intact), then the durable
    # no-resume intent, then the owned-work stop, then the owner's stop notice.
    owner_restart = _read("server.py").split('lowered.startswith("/restart"):', 1)[1].split(
        'elif lowered == "/review"', 1
    )[0]
    assert "_perform_owner_restart(ctx, reply)" in owner_restart
    flags = tmp_path / "state"
    calls = []
    ctx = SimpleNamespace(safe_restart=object())

    def checked(function, **kwargs):
        assert function is ctx.safe_restart and not flags.exists()
        assert kwargs == {"reason": "owner_restart", "unsynced_policy": "rescue_and_reset"}
        calls.append("checked")
        return True, "ok"

    def stopped(actual):
        assert actual is ctx
        from ouroboros.delegate_recovery import active_restart_transaction
        transaction = active_restart_transaction(tmp_path)
        assert transaction["door"] == "owner_restart"
        assert server_restart._LAST_RETURN_TX["id"] == transaction["transaction_id"]
        assert server_restart._OWNER_STOP_BEGAN.is_set()
        assert not (flags / "panic_stop.flag").exists()
        calls.append("stopped")
        return ["active-task"]

    def notice(text, _suffix, meta):
        assert calls == ["checked", "stopped"]
        assert text == "Stopping active task. New settings apply to the next message."
        assert meta["notice"] == {"code": "restart_work", "parts": [{"template": text, "values": {}}]}
        calls.append("notice")

    monkeypatch.setattr(server_restart, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server_restart, "_safe_restart_serialized", checked)
    monkeypatch.setattr(server_restart, "_stop_owned_work", stopped)
    monkeypatch.setattr(server_restart, "_request_restart_exit", lambda owner: calls.append(("exit", owner)))
    assert server._perform_owner_restart(ctx, notice) == (True, "")
    assert calls == ["checked", "stopped", "notice", ("exit", True)]
    stop = _read("ouroboros/server_restart.py").split("def _stop_owned_work", 1)[1]
    assert (stop.index("request_cancel(") < stop.index("ctx.kill_workers(")
            < stop.index("reconcile_orphaned_runs(") < stop.index("stop_outcome()"))


def test_owner_restart_cleanup_disables_second_custody_reconcile(monkeypatch):
    import server
    import threading

    owner, restart = threading.Event(), threading.Event()
    monkeypatch.setattr(server, "_owner_restart_requested", owner)
    monkeypatch.setattr(server, "_restart_requested", restart)
    monkeypatch.setattr(server, "_managed_update_pending_kwargs", lambda: {})
    monkeypatch.setattr(server, "_stop_owned_daemon_for_new_pin", lambda: None)
    monkeypatch.setattr(server, "stop_owned_work", lambda *a, **k: None)
    monkeypatch.setattr("multiprocessing.active_children", lambda: [])
    monkeypatch.setattr("ouroboros.extension_companion.panic_kill_all", lambda: None)
    calls = []
    monkeypatch.setattr("supervisor.workers.kill_workers", lambda **kwargs: calls.append(kwargs))
    for owner_requested in (False, True):
        owner.set() if owner_requested else owner.clear()
        for restarting in (False, True):
            restart.set() if restarting else restart.clear()
            calls.clear()
            server._emergency_process_cleanup()
            expected = {"force": True, "archive_service_logs": False, "retain_saved_work": True}  # #1563
            if owner_requested:
                expected["reconcile_delegate_custody"] = False
            if restarting:
                status, reason = server._shutdown_task_cleanup_args(True)
                expected.update(terminal_status=status, result_reason=reason, stop_source="server_shutdown")
            assert calls == [expected]
    lifespan = inspect.getsource(server.lifespan)
    assert "**_restart_cleanup_kwargs()" in lifespan


def test_auto_resume_skips_owner_restart_no_resume_flag(tmp_path, monkeypatch):
    import supervisor.queue as queue
    import supervisor.workers as workers

    # The marker is consumed only after the queue holding its Restart holds is published (#1982),
    # so the queue snapshot belongs to this test's root too: the worker-shared root may hold an
    # earlier test's snapshot naming work this process never restored, which (correctly) keeps it.
    snapshot = tmp_path / "state" / "queue_snapshot.json"
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(queue, "QUEUE_SNAPSHOT_PATH", snapshot)
    monkeypatch.setattr(queue, "QUEUE_PUBLICATION", None)
    flag = tmp_path / "state" / "owner_restart_no_resume.flag"
    flag.parent.mkdir(parents=True)
    flag.write_text("owner_restart", encoding="utf-8")
    compat_flag = tmp_path / "state" / "panic_stop.flag"
    compat_flag.write_text("owner_restart_no_resume", encoding="utf-8")

    def fail_load_state():
        raise AssertionError("owner restart flag should be checked before load_state")

    monkeypatch.setattr(workers, "load_state", fail_load_state)
    workers.auto_resume_after_restart()

    assert not flag.exists()
    assert compat_flag.read_bytes() == b""  # the old byte's file, emptied in place
    from ouroboros import delegate_recovery

    door = delegate_recovery.pending_owner_restart(tmp_path)
    assert door and not snapshot.exists(), "no restore here held the door it translated: it stays (#5136)"
    delegate_recovery.owner_restart_held(tmp_path, door)  # the next start's restore holds its work by it
    workers.auto_resume_after_restart()
    assert snapshot.is_file(), "the Restart holds were not published"
    assert not delegate_recovery.pending_owner_restart(tmp_path)


def test_owner_restart_proceeds_when_worker_shutdown_fails(tmp_path, monkeypatch, owner_restart_generation):  # noqa: F811 - pytest fixture
    """A worker shutdown that raises is a diagnostic, not a veto: the no-resume
    intent stays, the owner is told what the restart changes, and the process
    exits. Nothing is owned here, so the notice claims no stopped task: the
    owned-work branch is pinned in tests/test_manual_restart_execution.py."""
    import server
    import supervisor.message_bus as message_bus
    from ouroboros import config, server_restart
    from tests._workspace_git import restart_checkout

    restart_checkout(tmp_path, monkeypatch)
    messages = []
    exits, shutdowns = [], []

    class Bridge:
        def get_updates(self, offset=0, timeout=1):
            return [{
                "update_id": offset,
                "message": {
                    "chat": {"id": 1},
                    "from": {"id": 1},
                    "text": "/restart",
                },
            }]

    class Ctx:
        consciousness = None
        RUNNING = {}

        def load_state(self):
            return {}

        def save_state(self, _state):
            return None

        def update_state(self, mutator):
            live = {}
            mutator(live)
            return live

        def send_with_budget(self, _chat_id, text, **kwargs):
            messages.append(text)

        def safe_restart(self, **_kwargs):
            return True, "OK"

        def kill_workers(self, force=True, **kwargs):
            shutdowns.append(kwargs)
            raise RuntimeError("shutdown failed")

    monkeypatch.setattr(server, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server_restart, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "log_chat", lambda *args, **kwargs: None)
    monkeypatch.setattr(server_restart, "_request_restart_exit", lambda owner=False: exits.append(owner))

    server._process_bridge_updates(Bridge(), 0, Ctx())

    from ouroboros.delegate_recovery import active_restart_transaction
    assert active_restart_transaction(tmp_path)["door"] == "owner_restart"
    assert not (tmp_path / "state" / "panic_stop.flag").exists()
    assert "New settings apply to the next message." in messages
    assert not any("Stopping active task" in text for text in messages)
    assert not any("cancelled" in text or "deferred" in text for text in messages)
    [shutdown] = shutdowns
    assert shutdown["terminal_status"] == "cancelled"
    assert shutdown["result_reason"] == "Owner restart stopped this task before process restart."
    assert exits == [True]


def test_only_an_owner_restart_asks_for_the_runtime_mode_to_be_re_read(tmp_path, monkeypatch, owner_restart_generation):  # noqa: F811 - pytest fixture
    """The owner raises the mode in Settings, presses Restart, and the mode never changes.

    ``restart_current_process`` re-execs with ``os.environ.copy()``, so the ratchet
    pin ``OUROBOROS_BOOT_RUNTIME_MODE`` rode into the replacement and the child
    re-pinned the OLD baseline from it — verified live: the process held
    ``OUROBOROS_RUNTIME_MODE=advanced`` under ``OUROBOROS_BOOT_RUNTIME_MODE=light``
    and ``/api/state`` kept reporting light, on that restart and every later one.

    One fact decides it, and the two directions are pinned here: the owner's
    ``/restart`` marks the restart owner-initiated, the agent's restart request
    (via the supervisor) does not.
    """
    import server
    import supervisor.message_bus as message_bus
    from tests._workspace_git import restart_checkout

    restart_checkout(tmp_path, monkeypatch)

    class Bridge:
        def get_updates(self, offset=0, timeout=1):
            return [{
                "update_id": offset,
                "message": {"chat": {"id": 1}, "from": {"id": 1}, "text": "/restart"},
            }]

    class Ctx:
        consciousness = None

        def load_state(self):
            return {}

        def save_state(self, _state):
            return None

        def update_state(self, mutator):
            live = {}
            mutator(live)
            return live

        def send_with_budget(self, _chat_id, _text, **kwargs):
            return None

        def safe_restart(self, **_kwargs):
            return True, "OK"

        def kill_workers(self, force=True, **_kwargs):
            return None

    monkeypatch.setattr(server, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "log_chat", lambda *args, **kwargs: None)
    from ouroboros import server_restart
    monkeypatch.setattr(server_restart, "DATA_DIR", tmp_path)
    # The owned-work stop has its own suite; this pin is about the owner flag alone.
    monkeypatch.setattr(server_restart, "_stop_owned_work", lambda ctx: None)

    server._owner_restart_requested.clear()
    server._restart_requested.clear()
    try:
        server._process_bridge_updates(Bridge(), 0, Ctx())
        assert server._owner_restart_requested.is_set(), \
            "the owner's Restart button must mark the restart owner-initiated"

        # The agent's own restart request goes through the same exit signal and
        # must NOT claim owner intent: its baseline stays pinned.
        server._owner_restart_requested.clear()
        server._restart_requested.clear()
        server._request_restart_exit()
        assert server._restart_requested.is_set()
        assert not server._owner_restart_requested.is_set()
    finally:
        server._owner_restart_requested.clear()
        server._restart_requested.clear()


def _owner_restart_world(tmp_path, monkeypatch, stop):
    from types import SimpleNamespace

    import ouroboros.server_restart as server_restart
    from supervisor import queue

    exits, notices = [], []
    monkeypatch.setattr(queue, "RETURNS_NAMED", {})
    monkeypatch.setattr(server_restart, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server_restart, "_safe_restart_serialized", lambda *a, **k: (True, ""))
    monkeypatch.setattr(server_restart, "_stop_owned_work", stop)
    monkeypatch.setattr(server_restart, "_request_restart_exit", lambda owner=False: exits.append(owner))
    def run():
        return server_restart._perform_owner_restart(SimpleNamespace(safe_restart=None),
                                                     lambda text, _suffix, _meta: notices.append(text))

    return SimpleNamespace(run=run, exits=exits, notices=notices, queue=queue,
                           flag=tmp_path / "state" / "delegate_recovery_transactions" / "active.json")


def test_a_raised_owner_stop_still_restarts_so_its_durable_flags_stay_true(tmp_path, monkeypatch, owner_restart_generation):  # noqa: F811 - pytest fixture
    """W05-2 (PROV_W05_POOL): a stop that raised left this generation running with automatic
    admission closed. Reopening it instead would keep the generation running under the durable
    no-resume flags just written, which review operations and budget pauses read as a stop and
    follow-ups as a restart in progress. The stop may not veto: the restart follows."""
    from supervisor import queue

    def broken(_ctx):
        queue.name_queue_returns([], "owner_restart")  # what the real stop names first
        raise OSError("owned-work stop raised")

    world = _owner_restart_world(tmp_path, monkeypatch, broken)
    assert world.run() == (True, "")
    assert world.exits == [True], "the owner's restart follows"
    from ouroboros.delegate_recovery import active_restart_transaction
    assert active_restart_transaction(world.flag.parents[2])["door"] == "owner_restart"
    assert world.notices == ["New settings apply to the next message."], "no stopped task is claimed"


def test_an_interrupted_owner_stop_reopens_admission_without_an_exit(tmp_path, monkeypatch, owner_restart_generation):  # noqa: F811 - pytest fixture
    """A BaseException (an interrupt) propagates; if this generation survives it, it keeps admitting."""
    import pytest

    from ouroboros import server_restart, store_switch
    from ouroboros.gateway import history_reader
    from supervisor import queue
    from tests.test_store import publish

    def interrupted(_ctx):
        queue.name_queue_returns([], "owner_restart")
        raise KeyboardInterrupt

    world = _owner_restart_world(tmp_path, monkeypatch, interrupted)
    publish(tmp_path)
    reader = history_reader.HistoryReader()
    reader.bind(tmp_path)
    monkeypatch.setattr(history_reader, "reader", reader)

    def checkout(*args, **kwargs):
        handoff = store_switch.current_history_handoff()
        assert handoff.prepare(tmp_path) == ""
        handoff.checkout_confirmed = True
        return True, "recovered"

    monkeypatch.setattr(server_restart, "_safe_restart_serialized", checkout)
    with pytest.raises(KeyboardInterrupt):
        world.run()
    assert world.queue.RETURNS_NAMED == {} and world.exits == []
    assert reader._server_read(tmp_path.resolve(), lambda: "reads") == "reads"


def test_a_planned_restart_interrupted_before_naming_returns_reopens_inline_history(tmp_path, monkeypatch):
    import pathlib
    from types import SimpleNamespace

    import pytest

    from ouroboros import server_restart, store_switch
    from ouroboros.gateway import history_reader
    from supervisor import queue
    from tests.test_store import publish

    publish(tmp_path)
    reader = history_reader.HistoryReader()
    reader.bind(tmp_path)
    monkeypatch.setattr(history_reader, "reader", reader)
    reopened = []
    monkeypatch.setattr(queue, "reopen_queue_returns", reopened.append)

    def interrupted(**_kw):
        raise KeyboardInterrupt

    def checkout(*args, **kwargs):
        handoff = store_switch.current_history_handoff()
        assert handoff.prepare(tmp_path) == ""
        handoff.checkout_confirmed = True
        return True, "recovered"

    server = SimpleNamespace(read_json_dict=lambda _path: None, pathlib=pathlib,
                             _safe_restart_serialized=checkout,
                             body_adoption=SimpleNamespace(bind_restart=lambda fn, *_: fn),
                             _begin_task_teardown=interrupted,
                             _request_restart_exit=lambda: pytest.fail("no restart"))
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, load_state=dict, safe_restart=None)
    with pytest.raises(KeyboardInterrupt):
        server_restart._perform_supervisor_restart(server, ctx)
    assert reopened == ["planned_restart"]
    assert reader._server_read(tmp_path.resolve(), lambda: "reads") == "reads"
