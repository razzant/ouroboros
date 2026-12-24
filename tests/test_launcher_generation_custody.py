"""The launcher's custody of one server generation: identity, stop, readiness and intent.

Real sentinel processes stand in for a previous server: only a re-proved birth/command
identity is ever signalled, a wrong birth leaves the sentinel alive, an unmeasurable or
unconfirmed one keeps its record and blocks the next generation, a reaped root's former
group is reported but never signalled, and an unconfirmed ordinary stop keeps the captured handle. Readiness is the endpoint the CHILD published:
a stale binding holding the same PID is refused, the plain port file counts only after
its confirmed removal, and a dead child ends the wait. The parsed launch intent governs
the child over an inherited one; the relaunch argv drops ``--runtime-venv`` and the real
historical v7.6.0 parser accepts it.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros.launcher_server_reaper import PANIC_EXIT_WAIT_SEC as WAIT
from tests.test_launcher_handoff_stop import native_guard as native_guard

REPO = pathlib.Path(__file__).resolve().parents[1]
_ANOTHER_BIRTH = "darwin-start:1.000000" if sys.platform == "darwin" else "1." + "0" * 32
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups and birth tokens")


@pytest.fixture
def sentinel():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
    time.sleep(0.3)  # ps reports a stable command line once the interpreter started
    yield proc
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=10)


@pytest.fixture
def launcher_root(monkeypatch, tmp_path):
    import launcher

    data = tmp_path / "data"
    (data / "state").mkdir(parents=True)
    monkeypatch.setattr(launcher, "DATA_DIR", data)
    monkeypatch.setattr(launcher, "PORT_FILE", data / "state" / "server_port")
    monkeypatch.setattr(launcher, "_retained_shared_daemon_pids", lambda bounded=False: set())
    return launcher, data


def _record(launcher, data, proc, **fingerprint_changes):
    from ouroboros.process_custody import process_fingerprint

    fingerprint = {**process_fingerprint(proc.pid, proc.args), **fingerprint_changes}
    record = {"pid": proc.pid, "pgid": proc.pid, "server_path": "/elsewhere/server.py", "fingerprint": fingerprint}
    path = data / "state" / "server_process.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_a_wrong_birth_is_another_process_and_is_never_signalled(launcher_root, sentinel):
    launcher, data = launcher_root
    path = _record(launcher, data, sentinel, start_time_boot=_ANOTHER_BIRTH)
    assert launcher._recorded_server_identity(json.loads(path.read_text())) == "foreign"
    assert launcher._cleanup_recorded_server_process("test") == []
    time.sleep(0.3)
    assert sentinel.poll() is None, "a reused PID must never be signalled"
    assert not path.exists(), "a refuted record retires"


def test_an_unmeasurable_identity_keeps_the_record_and_blocks(launcher_root, sentinel, monkeypatch):
    """A launcher that recorded no birth at all left its path, group and command: unread, they settle nothing."""
    launcher, data = launcher_root
    path = _record(launcher, data, sentinel)
    path.write_text(json.dumps({**json.loads(path.read_text()), "fingerprint": None,
                                "server_path": str(launcher.REPO_DIR / "server.py")}))
    monkeypatch.setattr(launcher, "process_command", lambda _pid: "")
    assert launcher._recorded_server_identity(json.loads(path.read_text())) == "unknown"
    assert launcher._cleanup_recorded_server_process("test") == [sentinel.pid]
    assert sentinel.poll() is None and path.exists()


@pytest.mark.parametrize("lock", ["held by it", "held by another", "free", "absent"])
def test_a_record_whose_date_cannot_be_compared_is_judged_by_the_data_folders_lock(launcher_root, sentinel, lock):
    """An older launcher in a Russian terminal wrote the birth as a date; opened from the Dock, this one cannot compare
    it. The start neither waits forever nor signals on the number. The one server of this folder holds its lock and
    stamps it. After a reboot the stamp is still there and the lock is free: whoever got that PID, by the same path and
    command even, is a server of another folder or no server at all."""
    from ouroboros.platform_layer import file_lock_exclusive_nb
    from ouroboros.server_entrypoint import SERVER_LOCK_NAME

    launcher, data = launcher_root
    path = _record(launcher, data, sentinel, start_time="четверг, 24 декабря 2026 г. 07:41:59", start_time_boot="")
    stamped = os.getpid() if lock == "held by another" else sentinel.pid
    if lock != "absent":
        (data / "state" / SERVER_LOCK_NAME).write_bytes(b"pid=%d\n" % stamped)
    with contextlib.ExitStack() as held:
        if lock.startswith("held"):
            file = held.enter_context(open(data / "state" / SERVER_LOCK_NAME, "rb+"))
            file_lock_exclusive_nb(file.fileno())
        assert launcher._recorded_server_identity(json.loads(path.read_text())) == (
            "ours" if lock == "held by it" else "foreign")


def test_a_proven_predecessor_is_stopped_and_its_record_retired(launcher_root, sentinel):
    launcher, data = launcher_root
    path = _record(launcher, data, sentinel)
    assert launcher._recorded_server_identity(json.loads(path.read_text())) == "ours"
    assert launcher._cleanup_recorded_server_process("test") == []
    sentinel.wait(timeout=10)
    assert not path.exists()


def test_an_unconfirmed_stop_keeps_the_record_and_the_next_generation_waits(launcher_root, sentinel, monkeypatch):
    launcher, data = launcher_root
    path = _record(launcher, data, sentinel)
    for name in ("terminate_process_group_id", "kill_process_group_id", "kill_pid_tree", "force_kill_pid"):
        monkeypatch.setattr(launcher, name, lambda *a, **k: None)  # a server that does not die
    confirm = launcher._confirm_gone
    monkeypatch.setattr(launcher, "_confirm_gone", lambda pid, timeout=5.0: confirm(pid, 0.3))
    monkeypatch.setattr(launcher, "_reap_same_install_strays", lambda reason: [])
    assert launcher._pre_generation_cleanup() == [sentinel.pid]
    assert path.exists() and sentinel.poll() is None


def test_a_reaped_roots_former_group_is_reported_and_never_signalled(launcher_root):
    """Both callers reap the child first; after that its PID and group id are names a later
    process may hold, so a group that still has members proves nothing and is not signalled."""
    from ouroboros.platform_layer import force_kill_pid, pid_is_alive, process_group_id

    launcher, data = launcher_root
    root = subprocess.Popen([sys.executable, "-c", "import subprocess, sys; print(subprocess.Popen([sys.executable, "
                             "'-c', 'import time; time.sleep(120)']).pid, flush=True)"],
                            start_new_session=True, stdout=subprocess.PIPE, text=True)
    member = int(root.stdout.readline())
    try:
        root.wait(timeout=10)  # reaped, as stop_agent and the lifecycle loop do before the call
        assert process_group_id(member) == root.pid, "the member still names the reaped root's group"
        path = data / "state" / "server_process.json"
        path.write_text(json.dumps({"pid": root.pid, "pgid": root.pid}), encoding="utf-8")
        assert launcher._cleanup_recorded_server_group_for_pid(root.pid, "test") is True
        time.sleep(0.5)
        assert pid_is_alive(member), "a reaped root's group id is no authority to signal"
        assert not path.exists(), "the reaped root's record retires"
    finally:
        force_kill_pid(member)


def test_an_unconfirmed_ordinary_stop_keeps_the_captured_handle(launcher_root, monkeypatch):
    launcher, data = launcher_root

    class Hung:
        pid = 987654
        stdin = None

        def terminate(self):
            pass

        def kill(self):
            pass

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("server", timeout)

        def poll(self):
            return None

    proc = Hung()
    monkeypatch.setattr(launcher, "IS_WINDOWS", False)
    monkeypatch.setattr(launcher, "_agent_proc", proc)
    monkeypatch.setattr(launcher, "_agent_job", None)
    monkeypatch.setattr(launcher, "kill_process_tree", lambda *a, **k: None)
    monkeypatch.setattr(launcher, "_cleanup_recorded_server_group_for_pid",
                        lambda *a: pytest.fail("an unconfirmed stop retires nothing"))
    assert launcher.stop_agent() is False
    assert launcher._agent_proc is proc


def _child(seconds="120"):
    return subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})"], start_new_session=True)


def test_readiness_is_the_endpoint_the_child_published(launcher_root):
    from ouroboros.server_process import record_service_binding

    launcher, data = launcher_root
    child = _child()
    try:
        time.sleep(0.3)
        bindings = data / "state" / "server_port.bindings.json"
        stale = {"pid": child.pid, "host": "127.0.0.1", "port": 41001,
                 "fingerprint": {"source": "process_start_time", "start_time": "Thu Jan  1 00:00:00 1970",
                                 "cmd_sha256": "0" * 64}}
        bindings.write_text(json.dumps({"main": stale}), encoding="utf-8")
        def still_waiting(**kwargs):
            # The wait has no clock of its own: a live child that published nothing keeps it
            # waiting; the test's own abort (a timer) ends it, never the launcher.
            abort = threading.Event()
            threading.Timer(1.0, abort.set).start()
            return launcher._await_generation_endpoint(child, abort_event=abort, **kwargs) is None

        assert still_waiting(port_file_cleared=False), "a stale binding holding the same PID is no readiness"
        (data / "state" / "server_port").write_text("41002", encoding="utf-8")
        assert still_waiting(port_file_cleared=False), \
            "a port file whose removal was not confirmed may predate this generation"
        assert launcher._await_generation_endpoint(child, port_file_cleared=True) == 41002
        bindings.unlink()
        record_service_binding(data, "main", "127.0.0.1", 41003, pid=child.pid)
        assert launcher._await_generation_endpoint(child, port_file_cleared=False) == 41003
    finally:
        child.kill()
        child.wait(timeout=10)
    started = time.monotonic()
    assert launcher._await_generation_endpoint(child, port_file_cleared=True) is None
    assert time.monotonic() - started < 2.0, "a dead child ends the wait at once"
    assert launcher._wait_for_server(41003, proc=child) is False


def test_the_clear_reports_only_a_confirmed_removal(launcher_root, monkeypatch, tmp_path):
    launcher, data = launcher_root
    (data / "state" / "server_port").write_text("1", encoding="utf-8")
    assert launcher._clear_port_file() is True and not (data / "state" / "server_port").exists()
    stuck = tmp_path / "stuck"
    stuck.mkdir()
    (stuck / "server_port").mkdir()  # unlink of a directory fails: removal is not confirmed
    monkeypatch.setattr(launcher, "PORT_FILE", stuck / "server_port")
    assert launcher._clear_port_file() is False


@pytest.mark.parametrize("parsed,inherited", [("owner", "automatic"), ("automatic", "owner")])
def test_the_parsed_intent_governs_the_child_over_an_inherited_one(launcher_root, monkeypatch, tmp_path,
                                                                   parsed, inherited):
    launcher, data = launcher_root
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "server.py").write_text("", encoding="utf-8")
    captured = {}

    class FakeProcess:
        pid = 4244
        stdout = type("Out", (), {"readline": lambda self, _limit=-1: b""})()

    monkeypatch.setenv("OUROBOROS_LAUNCH_INTENT", inherited)
    monkeypatch.setattr(launcher, "_launch_intent", parsed)
    monkeypatch.setattr(launcher, "IS_WINDOWS", False)
    monkeypatch.setattr(launcher, "REPO_DIR", repo)
    monkeypatch.setattr(launcher, "_load_settings", lambda: {})
    monkeypatch.setattr(launcher, "_apply_settings_to_env", lambda _s: None)
    monkeypatch.setattr(launcher, "_hidden_popen", lambda cmd, **kw: captured.update(kw) or FakeProcess())
    launcher.start_agent(port=1)
    assert captured["env"]["OUROBOROS_LAUNCH_INTENT"] == parsed


def test_an_automatic_launcher_does_not_spawn_a_generation_after_panic(launcher_root, monkeypatch):
    launcher, data = launcher_root
    (data / "state" / "panic_stop.flag").write_text("panic", encoding="utf-8")
    shutdown = threading.Event()
    monkeypatch.setattr(launcher, "_shutdown_event", shutdown)
    monkeypatch.setattr(launcher, "_launch_intent", "automatic")
    monkeypatch.setattr(launcher, "_pre_generation_cleanup", lambda: [])
    monkeypatch.setattr(launcher, "start_agent", lambda port: pytest.fail("Panic must hold the automatic start"))
    launcher.agent_lifecycle_loop(1)
    assert shutdown.is_set()
    assert (data / "state" / "panic_stop.flag").read_text(encoding="utf-8") == "panic"


def test_a_retry_after_a_generation_killed_with_panic_takes_the_whole_panic_exit(launcher_root, monkeypatch):
    """An owner's start took no Panic; its generation then saved one and was killed before its exit code 99 (#5015).
    The automatic retry stops at that input with the launcher's whole Panic exit, as for that code: never a bare
    break that leaves the window's loop running with no server."""
    from ouroboros.installation_stop import write_panic_input

    launcher, data = launcher_root
    calls, starts = [], []

    class Killed:  # the generation: Panic's input saved, then killed before its own exit code 99
        pid, returncode = 4242, None

        def wait(self, timeout=None):
            write_panic_input(data)
            self.returncode = -9
            return self.returncode

    monkeypatch.setattr(launcher, "_shutdown_event", threading.Event())
    monkeypatch.setattr(launcher, "_agent_exit_before_ready", threading.Event())
    monkeypatch.setattr(launcher, "_launch_intent", "owner")
    monkeypatch.setattr(launcher, "_pre_generation_cleanup", lambda: [])
    monkeypatch.setattr(launcher, "_clear_port_file", lambda: True)
    monkeypatch.setattr(launcher, "update_external_host", lambda *a: None)
    monkeypatch.setattr(launcher, "start_agent", lambda port: starts.append(port) or Killed())
    monkeypatch.setattr(launcher, "_await_generation_endpoint", lambda *a, **kw: None)
    monkeypatch.setattr(launcher, "_retire_agent", lambda *a: None)
    monkeypatch.setattr(launcher.time, "sleep", lambda seconds: None)
    monkeypatch.setattr("ouroboros.process_scope.complete_pending_panic_sweep", lambda *a, **kw: calls.append("scope"))
    monkeypatch.setattr(launcher, "request_tray_cleanup", lambda: calls.append("tray"))
    monkeypatch.setattr(launcher, "_kill_orphaned_children", lambda **kw: calls.append(("orphans", kw["reason"])))
    monkeypatch.setattr(launcher, "stop_tray_before_exit", lambda release, **kw: calls.append(("lock", kw)))
    monkeypatch.setattr(launcher.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))
    with pytest.raises(SystemExit) as exited:
        launcher.agent_lifecycle_loop(1)
    assert exited.value.code == 0 and starts == [1]
    assert calls == ["tray", "scope", ("orphans", "panic_stop"), ("lock", {"wait": 0})]
    assert launcher._shutdown_event.is_set() and (data / "state/panic_stop.flag").read_bytes() == b"panic"


class _Generation:
    """A server generation that ends with ``code``; ``before_exit`` runs as it dies (it saves Panic's input, say)."""
    pid = 4242

    def __init__(self, code, before_exit=lambda: None):
        self.returncode, self._code, self._before_exit = None, code, before_exit

    def wait(self, timeout=None):
        self._before_exit()
        self.returncode = self._code
        return self._code

    def poll(self):
        return self.returncode


class Latch(threading.Event):
    """The launcher's stop latch: the pause before a restart waits on it, here as the ``launcher.time.sleep`` a test
    put in place."""

    def wait(self, timeout=None):
        import launcher

        if timeout is not None and not self.is_set():
            launcher.time.sleep(timeout)
        return self.is_set()


def _lifecycle(launcher, monkeypatch, generations, events, *, intent="owner"):
    """``agent_lifecycle_loop`` with every effect it takes recorded in ``events``; ``os._exit`` raises SystemExit."""
    monkeypatch.setattr(launcher, "_shutdown_event", Latch())
    monkeypatch.setattr(launcher, "hold_computer_awake", lambda: None)
    monkeypatch.setattr(launcher, "_agent_exit_before_ready", threading.Event())
    monkeypatch.setattr(launcher, "_agent_restart_requested", threading.Event())
    monkeypatch.setattr(launcher, "_launch_intent", intent)
    monkeypatch.setattr(launcher, "_pre_generation_cleanup", lambda: events.append("cleanup") or [])
    monkeypatch.setattr(launcher, "_clear_port_file", lambda: True)
    monkeypatch.setattr(launcher, "update_external_host", lambda *a: None)
    monkeypatch.setattr(launcher, "start_agent", lambda port: events.append("start") or generations.pop(0))
    monkeypatch.setattr(launcher, "_await_generation_endpoint", lambda *a, **kw: None)
    monkeypatch.setattr(launcher, "_retire_agent", lambda proc, reason, *panic: events.append(("retire", *panic)))
    monkeypatch.setattr(launcher.time, "sleep", lambda seconds: events.append(("sleep", seconds)))
    monkeypatch.setattr("ouroboros.process_scope.complete_pending_panic_sweep", lambda *a, **kw: events.append("scope"))
    monkeypatch.setattr(launcher, "request_tray_cleanup", lambda: events.append("tray"))
    monkeypatch.setattr(launcher, "_kill_orphaned_children", lambda **kw: events.append(
        ("orphans", kw["reason"], *(() if kw.get("ports", True) else ("no ports",)))))
    monkeypatch.setattr(launcher, "_cleanup_recorded_server_process", lambda reason: events.append(("own", reason)))
    monkeypatch.setattr(launcher, "stop_tray_before_exit", lambda release, **kw: events.append("lock"))
    monkeypatch.setattr(launcher.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))


_PANIC_EXIT = ["tray", "scope", ("orphans", "panic_stop"), "lock"]


def test_panic_saved_by_a_generation_that_died_before_99_is_classified_before_any_restart(launcher_root, monkeypatch):
    """#5015 R1(b): right after the wait, before a crash count, sleep, retirement or the next start's cleanup, the
    input of a Panic the server accepted takes the whole Panic exit, as its exit code 99 would."""
    from ouroboros.installation_stop import write_panic_input

    launcher, data = launcher_root
    events = []
    _lifecycle(launcher, monkeypatch, [_Generation(-9, lambda: write_panic_input(data))], events)
    with pytest.raises(SystemExit) as exited:
        launcher.agent_lifecycle_loop(1)
    assert exited.value.code == 0
    assert events == ["cleanup", "start", ("retire", True), *_PANIC_EXIT]


_UNKNOWN_CLOSE = ["tray", ("orphans", "panic_input_unreadable", "no ports"), "lock"]


@pytest.mark.parametrize("unreadable", ["input", "receipt"])
def test_an_unreadable_input_closes_the_launcher_without_an_installation_sweep(launcher_root, monkeypatch, unreadable):
    """#5015 R1(c), O5, R1/A3, R3: an input, or the receipt that would name it, that no re-read can read is fail
    closed (no restart), but it is no evidence of a Panic: the launcher closes with a window close's finalizer for
    its own recorded processes, no installation census and no listener on a recorded port. An unreadable receipt is
    unknown, never "not received" (that took the installation sweep)."""
    from ouroboros.installation_stop import write_panic_input

    launcher, data = launcher_root
    events = []
    flag, receipt = data / "state/panic_stop.flag", data / "state/state.json"

    def dies():  # present, and no read gives its bytes
        if unreadable == "input":
            flag.mkdir()
        else:
            write_panic_input(data)
            receipt.mkdir()

    _lifecycle(launcher, monkeypatch, [_Generation(1, dies)], events)
    with pytest.raises(SystemExit) as exited:
        launcher.agent_lifecycle_loop(1)
    assert exited.value.code == 0 and (flag if unreadable == "input" else receipt).is_dir()
    assert events == ["cleanup", "start", ("sleep", 0.25), ("retire", False), *_UNKNOWN_CLOSE]


def test_the_unknown_close_signals_no_unproven_companion_and_sweeps_no_port(launcher_root, monkeypatch):
    """#5015 R3, r4 F1(a): the close over an input or receipt it cannot read runs a window close's finalizer for this
    installation's own processes (its server record, its own children, a companion its custody row proves), not
    only the record ``_retire_agent`` already unlinked; no census, no listener on a recorded port, and a recorded
    companion PID no custody row proves (424242 here) is never signalled."""
    import multiprocessing

    from ouroboros import platform_layer

    launcher, data = launcher_root
    companions = {"bridge": {"pid": 424242, "ports": [45678]}}
    (data / "state/extension_companions.json").write_text(json.dumps(companions), encoding="utf-8")
    events = []
    monkeypatch.setattr(launcher, "_shutdown_event", threading.Event())
    monkeypatch.setattr(launcher, "request_tray_cleanup", lambda: events.append("tray"))
    monkeypatch.setattr("ouroboros.process_scope.complete_pending_panic_sweep", lambda *a, **kw: events.append("scope"))
    monkeypatch.setattr(launcher, "_cleanup_recorded_server_process",
                        lambda reason, bounded=False: events.append(("own", reason)))
    monkeypatch.setattr(platform_layer, "force_kill_pid", lambda pid: events.append(("pid", pid)))  # nothing signalled
    monkeypatch.setattr(platform_layer, "kill_process_on_port", lambda port: events.append(("port", port)))
    monkeypatch.setattr(multiprocessing, "active_children", lambda: [])
    monkeypatch.setattr(launcher, "stop_tray_before_exit", lambda release, **kw: events.append("lock"))
    monkeypatch.setattr(launcher.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))
    with pytest.raises(SystemExit) as exited:
        launcher._panic_exit(False)
    assert exited.value.code == 0 and launcher._shutdown_event.is_set()
    assert events == ["tray", ("own", "panic_input_unreadable"), "lock"]


class _Interrupted(BaseException):
    """Not an ``Exception`` (KeyboardInterrupt's kind), and not one pytest would end its session on."""


@pytest.mark.parametrize("fault", ["record", "tray", "orphans", "lock"])
def test_the_panic_exit_ends_the_process_whatever_its_cleanup_raises(launcher_root, monkeypatch, fault):
    """#5015 X1/O1, r4 Opus R4-4: the Panic exit owns the process from its first line. A server record it cannot read
    (its cleanup raises exactly when reads under state/ fail) or an indicator that fails still lets the proven
    companions and its children stop, a cleanup that raises still reaches the lock release and ``os._exit``, and so
    does a lock release that raises what no ``except Exception`` catches."""
    import multiprocessing

    from ouroboros import platform_layer

    launcher, data = launcher_root
    companions = {"bridge": {"pid": 424242, "ports": [45678]}}
    (data / "state/extension_companions.json").write_text(json.dumps(companions), encoding="utf-8")
    events = []

    def record(reason, bounded=False):
        events.append(("own", reason))
        if fault == "record":
            raise OSError(5, "state unreadable")

    def tray():
        events.append("tray")
        if fault == "tray":
            raise RuntimeError("indicator gone")

    monkeypatch.setattr(launcher, "_shutdown_event", threading.Event())
    monkeypatch.setattr(launcher, "request_tray_cleanup", tray)
    monkeypatch.setattr(launcher, "_cleanup_recorded_server_process", record)
    monkeypatch.setattr(platform_layer, "force_kill_pid", lambda pid: events.append(("pid", pid)))  # nothing signalled
    monkeypatch.setattr(platform_layer, "kill_process_on_port", lambda port: events.append(("port", port)))
    monkeypatch.setattr(multiprocessing, "active_children", lambda: [])
    def release_lock(release, **kwargs):
        events.append("lock")
        if fault == "lock":
            raise _Interrupted

    monkeypatch.setattr(launcher, "stop_tray_before_exit", release_lock)
    monkeypatch.setattr(launcher.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))
    if fault == "orphans":
        monkeypatch.setattr(launcher, "_kill_orphaned_children",
                            lambda **kw: events.append("orphans") or (_ for _ in ()).throw(OSError(5, "unreadable")))
    with pytest.raises(SystemExit) as exited:
        launcher._panic_exit(False)
    assert exited.value.code == 0 and launcher._panic_exiting.is_set() and launcher._shutdown_event.is_set()
    assert events == (["tray", "orphans", "lock"] if fault == "orphans"
                      else ["tray", ("own", "panic_input_unreadable"), "lock"])


def _sentinels(*names):
    """Processes this test starts and alone may signal, as ``sentinel`` starts one."""
    procs = {name: subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
             for name in names}
    time.sleep(0.3)  # ps reports a stable command line once the interpreter started
    return procs


def _end(procs):
    for proc in procs.values():
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


def _companion_close(launcher, monkeypatch, procs, ports, pinned=True):
    """``_kill_orphaned_children`` as the limited (``ports=False``) or the ordinary close runs it; only this test's
    processes are ever signalled. Returns the PIDs and ports it asked to end: a PID (``force_kill_pid``) or
    ``("pinned", pid)``, a target pinned before the stop (r5 A-R5-1). ``pinned=False`` leaves that request as it is."""
    import multiprocessing

    from ouroboros import platform_layer

    signalled, swept, real = [], [], platform_layer.force_kill_pid
    ours = {proc.pid for proc in procs.values()}

    def kill(pid):
        signalled.append(pid)
        if pid in ours:
            real(pid)

    def request(target, **_kwargs):  # this test's own child, not yet reaped: its PID is still its own
        assert isinstance(target, dict) and "handle" in target, "only a pinned target"
        signalled.append(("pinned", target["pid"]))
        if target["pid"] in ours:
            real(target["pid"])
        return {"pid": target["pid"], "requested": True, "scope": "process"}

    monkeypatch.setattr(platform_layer, "force_kill_pid", kill)
    if pinned:
        monkeypatch.setattr(platform_layer, "request_process_tree_kill", request)
    monkeypatch.setattr(platform_layer, "kill_process_on_port", swept.append)
    monkeypatch.setattr(launcher, "_cleanup_recorded_server_process", lambda reason, bounded=False: [])
    monkeypatch.setattr(multiprocessing, "active_children", lambda: [])
    launcher._kill_orphaned_children(reason="panic_input_unreadable", ports=ports)
    return signalled, swept


def _settled(procs, gone):
    for name, proc in procs.items():
        if name in gone:
            proc.wait(timeout=10)
    time.sleep(0.3)
    return sorted(name for name, proc in procs.items() if proc.poll() is None)


_LEFT = "left running, not stopped as this installation's own"  # the limited close's one line (r5 A-R5-1)


@pytest.mark.parametrize("ports", [False, True])
def test_the_limited_close_signals_only_companions_their_custody_row_proves(launcher_root, monkeypatch, caplog, ports):
    """#5015 r4 F1(a), r5 A-R5-1: ``extension_companions.json`` names a PID and no birth (as at 07c90605). The limited
    close (``ports=False``: an input or receipt it cannot read) signals a companion only while the custody ledger's row
    of its start, the same PID and purpose, still matches its measured birth and command, and only through the target
    it pinned between two such proofs, never by its PID. One with no row, another birth or another companion's row is
    named in one log line and left running. The ordinary close is unchanged: every recorded PID and port (control)."""
    import logging

    from ouroboros.process_custody import ledger_path, process_fingerprint

    launcher, data = launcher_root
    procs = _sentinels("proven", "no_row", "wrong_birth", "other_row")
    try:
        companions = {name: {"skill_name": "skill", "name": name, "pid": proc.pid, "ports": [45000 + index]}
                      for index, (name, proc) in enumerate(procs.items())}
        (data / "state/extension_companions.json").write_text(json.dumps(companions), encoding="utf-8")
        born = {name: process_fingerprint(proc.pid, proc.args) for name, proc in procs.items()}
        rows = [{"pid": procs["proven"].pid, "purpose": "companion:skill:proven", "fingerprint": born["proven"]},
                {"pid": procs["wrong_birth"].pid, "purpose": "companion:skill:wrong_birth", "fingerprint": {
                    **born["wrong_birth"], "start_time_boot": _ANOTHER_BIRTH}},
                {"pid": procs["other_row"].pid, "purpose": "companion:skill:proven", "fingerprint": born["other_row"]}]
        ledger_path(data).write_text("".join(json.dumps({**row, "scope": "daemon"}) + "\n" for row in rows),
                                     encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            signalled, swept = _companion_close(launcher, monkeypatch, procs, ports)
        if ports:
            assert signalled == [proc.pid for proc in procs.values()] and swept == [45000, 45001, 45002, 45003]
            assert _settled(procs, gone=procs) == []
            return
        assert signalled == [("pinned", procs["proven"].pid)], "no unproven companion, and no PID, is signalled"
        assert swept == [] and _settled(procs, gone={"proven"}) == ["no_row", "other_row", "wrong_birth"]
        named = [record.getMessage() for record in caplog.records if _LEFT in record.getMessage()]
        assert len(named) == 1 and all(f"companion:skill:{name} pid={procs[name].pid} (no matching custody row)"
                                       in named[0] for name in ("no_row", "wrong_birth", "other_row")), named
    finally:
        _end(procs)


@pytest.mark.parametrize("unreadable", ["ledger", "record"])
def test_the_limited_close_signals_no_companion_whose_proof_it_cannot_read(launcher_root, monkeypatch, caplog,
                                                                         sentinel, unreadable):
    """#5015 r4 F1(a): a custody ledger it cannot read proves no companion; a companions record it cannot read names
    none. Either way the limited close signals none and says so in one line; it never guesses."""
    import logging

    from ouroboros.process_custody import ledger_path

    launcher, data = launcher_root
    record = data / "state/extension_companions.json"
    record.write_text(json.dumps({"bridge": {"skill_name": "skill", "name": "bridge", "pid": sentinel.pid}}),
                      encoding="utf-8")
    if unreadable == "ledger":
        ledger_path(data).mkdir()
    else:
        record.unlink()
        record.mkdir()
    with caplog.at_level(logging.WARNING):
        signalled, _ = _companion_close(launcher, monkeypatch, {"bridge": sentinel}, False)
    time.sleep(0.3)
    assert signalled == [] and sentinel.poll() is None
    said = f"{_LEFT}: companion:skill:bridge pid={sentinel.pid} (process ledger not read: " if unreadable == "ledger" \
        else "cannot be read"
    assert len([record for record in caplog.records if said in record.getMessage()]) == 1, caplog.text


def _companion_rows(launcher_root, procs, proving=("proven",)):
    """The companions record names each of this test's processes; the custody ledger proves those in ``proving``."""
    from ouroboros.process_custody import ledger_path, process_fingerprint

    _, data = launcher_root
    companions = {name: {"skill_name": "skill", "name": name, "pid": proc.pid} for name, proc in procs.items()}
    (data / "state/extension_companions.json").write_text(json.dumps(companions), encoding="utf-8")
    ledger_path(data).write_text("".join(json.dumps({
        "pid": procs[name].pid, "purpose": f"companion:skill:{name}", "scope": "daemon",
        "fingerprint": process_fingerprint(procs[name].pid, procs[name].args)}) + "\n" for name in proving),
        encoding="utf-8")


def test_the_limited_close_stops_a_proven_companion_through_its_pin_never_its_pid(launcher_root, monkeypatch, caplog,
                                                                                sentinel):
    """#5015 r5 A-R5-1, real native targets: a companion its custody row proves is pinned
    (``capture_process_stop_target``) and only that pin is signalled, never its PID: its pidfd on Linux; on macOS, where
    no handle signals, the birth captured with it and read again."""
    import logging

    launcher, _ = launcher_root
    _companion_rows(launcher_root, {"proven": sentinel})
    with caplog.at_level(logging.WARNING):
        signalled, _ = _companion_close(launcher, monkeypatch, {"proven": sentinel}, False, pinned=False)
    assert signalled == [], "no companion PID is ever signalled"
    sentinel.wait(timeout=10)
    assert [record.getMessage() for record in caplog.records if _LEFT in record.getMessage()] == [], caplog.text


@pytest.mark.parametrize("fault", ["identity", "pin", "unsignalable"])
def test_the_limited_close_leaves_a_companion_whose_pin_is_not_proven_and_signalled(launcher_root, monkeypatch,
                                                                                  caplog, sentinel, fault):
    """#5015 r5 A-R5-1: proof, then the pin, then the same proof again, and only then a stop through the pin. Another
    identity once pinned, a pin that fails or one that cannot be signalled: nothing is signalled, by pin or by PID;
    the companion is named in the one line with its reason and left running."""
    import logging

    from ouroboros import platform_layer, process_custody

    launcher, _ = launcher_root
    _companion_rows(launcher_root, {"proven": sentinel})
    requested, answers = [], iter([True, False])
    if fault == "identity":  # the same row proves the process before its pin, not after
        monkeypatch.setattr(process_custody, "process_fingerprint_matches", lambda row, **kw: next(answers))
    if fault == "pin":
        monkeypatch.setattr(platform_layer, "capture_process_stop_target",
                            lambda pid: (_ for _ in ()).throw(OSError(5, "no pin")))
    monkeypatch.setattr(platform_layer, "request_process_tree_kill", lambda target, **kw: requested.append(
        target["pid"]) or {"pid": target["pid"], "requested": False, "error": "RuntimeError: no signal"})
    with caplog.at_level(logging.WARNING):
        signalled, _ = _companion_close(launcher, monkeypatch, {"proven": sentinel}, False, pinned=False)
    time.sleep(0.3)
    assert signalled == [] and sentinel.poll() is None
    assert requested == ([sentinel.pid] if fault == "unsignalable" else [])
    why = {"identity": "another identity once pinned", "pin": "its pin failed: OSError",
           "unsignalable": "its pin cannot be signalled: RuntimeError: no signal"}[fault]
    named = [record.getMessage() for record in caplog.records if _LEFT in record.getMessage()]
    assert len(named) == 1 and f"companion:skill:proven pid={sentinel.pid} ({why})" in named[0], caplog.text


def test_the_limited_close_without_companions_never_opens_the_ledger(launcher_root, monkeypatch, caplog):
    """#5015 r5 A-R5-3: no recorded companion, nothing to prove: the custody ledger is not even looked up."""
    import logging

    from ouroboros import process_custody

    launcher, data = launcher_root
    (data / "state/extension_companions.json").write_text("{}", encoding="utf-8")
    looked = []
    monkeypatch.setattr(process_custody, "ledger_path", lambda root: looked.append(root) or root / "nowhere")
    with caplog.at_level(logging.WARNING):
        signalled, _ = _companion_close(launcher, monkeypatch, {}, False)
    assert signalled == [] and looked == [] and _LEFT not in caplog.text


@pytest.mark.parametrize("ledger", ["fifo", "oversize"])
def test_the_limited_close_reads_the_ledger_without_waiting_and_within_its_cap(launcher_root, monkeypatch, caplog,
                                                                              sentinel, ledger):
    """#5015 r5 A-R5-3: a handed launcher can enter the limited close before its lifecycle thread (and its bounded
    fallback) exists. A FIFO at the ledger's name with no writer is refused at once, not waited on; a ledger larger
    than its stated cap is not read, even one whose row would prove the companion. Either way the companion is
    unconfirmed: named in the one line, nothing signalled, and the close finishes."""
    import logging

    from ouroboros import process_custody

    launcher, data = launcher_root
    _companion_rows(launcher_root, {"proven": sentinel})
    path = process_custody.ledger_path(data)
    if ledger == "fifo":
        path.unlink()
        os.mkfifo(path)
    else:
        monkeypatch.setattr(process_custody, "LIMITED_LEDGER_CAP", 64, raising=False)
    done, result = threading.Event(), []

    def close():
        try:
            result.append(_companion_close(launcher, monkeypatch, {"proven": sentinel}, False))
        finally:
            done.set()

    with caplog.at_level(logging.WARNING):
        threading.Thread(target=close, name="limited-close", daemon=True).start()
        finished = done.wait(10)
        if not finished:  # a reader waiting for a writer: give it one, so this test leaves no thread behind
            try:
                os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))
            except OSError:
                pass
            done.wait(10)
    assert finished, "the limited close waited on the ledger"
    time.sleep(0.3)
    assert result and result[0][0] == [] and sentinel.poll() is None
    named = [record.getMessage() for record in caplog.records if _LEFT in record.getMessage()]
    assert len(named) == 1 and f"companion:skill:proven pid={sentinel.pid} (process ledger not read: OSError" \
        in named[0], caplog.text


def test_the_limited_close_stops_the_recorded_server_over_a_ledger_it_cannot_wait_on(monkeypatch, tmp_path, caplog,
                                                                                    sentinel):
    """#5015 r5b R5-3: the limited close first cleans the recorded server, whose stop looks up the shared daemon in the
    custody ledger to spare it. A FIFO at the ledger's name with no writer is refused at once, not waited on, with no
    companion recorded at all: the daemon lookup is unconfirmed, so only the recorded server (this test's own process,
    its identity proven) is stopped, and the close finishes. The real cleanup and lookup run, neither stubbed."""
    import logging
    import multiprocessing

    import launcher
    from ouroboros import process_custody

    data = tmp_path / "data"
    (data / "state").mkdir(parents=True)
    monkeypatch.setattr(launcher, "DATA_DIR", data)
    monkeypatch.setattr(launcher, "PORT_FILE", data / "state" / "server_port")
    monkeypatch.setattr(multiprocessing, "active_children", lambda: [])
    record = _record(launcher, data, sentinel)
    (data / "state/extension_companions.json").write_text("{}", encoding="utf-8")
    ledger = process_custody.ledger_path(data)
    os.mkfifo(ledger)
    done = threading.Event()

    def close():
        try:
            launcher._kill_orphaned_children(reason="panic_input_unreadable", ports=False)
        finally:
            done.set()

    with caplog.at_level(logging.WARNING):
        threading.Thread(target=close, name="limited-close", daemon=True).start()
        finished = done.wait(15)
        if not finished:  # a reader waiting for a writer: give it one, so this test leaves no thread behind
            try:
                os.close(os.open(ledger, os.O_WRONLY | os.O_NONBLOCK))
            except OSError:
                pass
            done.wait(15)
    assert finished, "the recorded server's cleanup waited on the ledger"
    assert sentinel.wait(timeout=10) is not None and not record.exists()
    assert "Shared daemon custody unavailable; stopping only the recorded server" in caplog.text


def test_the_limited_closes_daemon_lookup_reads_the_ledger_within_its_cap(monkeypatch, tmp_path):
    """#5015 r5b R5-3, r6 B: the limited close's lookup reads at most ``LIMITED_LEDGER_CAP``; a larger ledger is
    unreadable (unconfirmed), while every other caller keeps reading the whole of it."""
    import launcher
    from ouroboros import process_custody

    data = tmp_path / "data"
    (data / "state").mkdir(parents=True)
    monkeypatch.setattr(launcher, "DATA_DIR", data)
    process_custody.ledger_path(data).write_text(json.dumps({"pid": 1, "purpose": "other"}) + "\n" * 64,
                                                 encoding="utf-8")
    monkeypatch.setattr(process_custody, "LIMITED_LEDGER_CAP", 64)
    with pytest.raises(OSError, match="unreadable"):
        launcher._retained_shared_daemon_pids(bounded=True)
    assert launcher._retained_shared_daemon_pids() == set()


@pytest.fixture
def server_with_child():
    """A recorded server stand-in in its own session and its child in that group: a descendant the server's ordinary
    stop (group and tree) ends with it, and a stop of the root alone leaves. Teardown ends the group before the
    server is reaped: until then its PID, so the group's id, stays this test's own."""
    import signal

    script = ("import subprocess, sys, time; child = subprocess.Popen([sys.executable, '-c', 'import time; "
              "time.sleep(120)']); print(child.pid, flush=True); time.sleep(120)")
    proc = subprocess.Popen([sys.executable, "-c", script], start_new_session=True, stdout=subprocess.PIPE, text=True)
    try:
        child = int(proc.stdout.readline() or 0)
        time.sleep(0.3)  # ps reports a stable command line once the interpreter started
        yield proc, child
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=10)
        proc.stdout.close()


def _gone(pid, within):
    """True once ``pid`` names no process (a killed orphan is reaped by init) within ``within`` seconds."""
    deadline = time.monotonic() + within
    while True:
        try:
            os.kill(pid, 0)  # an existence probe: no signal is sent
        except (ProcessLookupError, PermissionError):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


@pytest.mark.parametrize("close", ["startup", "close", "limited"])
def test_only_the_limited_close_caps_the_recorded_servers_ledger_read(monkeypatch, tmp_path, caplog, server_with_child,
                                                                      close):
    """#5015 r6 B: the ledger cap is the limited close's (``ports=False``: an input or receipt it cannot read). The
    ordinary start (``_pre_generation_cleanup``'s first step) and close read a valid ledger of any size, as before r5b,
    so the recorded server's stop ends its group and tree. Over the cap only the limited close stops the recorded
    server alone and says so; its child is left running (guard). The real cleanup and lookup run, neither stubbed."""
    import logging
    import multiprocessing

    import launcher
    from ouroboros import process_custody

    server, child = server_with_child
    data = tmp_path / "data"
    (data / "state").mkdir(parents=True)
    monkeypatch.setattr(launcher, "DATA_DIR", data)
    monkeypatch.setattr(launcher, "PORT_FILE", data / "state" / "server_port")
    monkeypatch.setattr(multiprocessing, "active_children", lambda: [])
    record = _record(launcher, data, server)
    process_custody.ledger_path(data).write_text(json.dumps({"pid": 1, "purpose": "other"}) + "\n" * 64,
                                                 encoding="utf-8")
    monkeypatch.setattr(process_custody, "LIMITED_LEDGER_CAP", 64)  # a valid ledger larger than the cap
    with caplog.at_level(logging.WARNING):
        if close == "startup":
            assert launcher._cleanup_recorded_server_process("startup") == []
        else:
            launcher._kill_orphaned_children(**({"reason": "panic_input_unreadable", "ports": False}
                                                if close == "limited" else {}))
    assert child > 0 and not record.exists(), "the recorded server's stop is confirmed and its record retired"
    root_only = "Shared daemon custody unavailable; stopping only the recorded server" in caplog.text
    if close == "limited":
        assert (root_only, _gone(child, 0.5)) == (True, False)
    else:
        assert (root_only, _gone(child, 5)) == (False, True), \
            f"the ordinary {close} stopped only the recorded server over a valid ledger above the cap: its child lives"


class _Parked(BaseException):
    pass


def _bounded_wait(monkeypatch, launcher, order):
    """``yield_to_panic_exit``'s wait and its own exit, recorded; a second wait (a park that never ends) stops."""
    def sleep(seconds):
        order.append(("sleep", seconds))
        if sum(1 for step in order if step[0] == "sleep") > 1:
            raise _Parked("parked again")

    def leave(code):
        order.append(("exit", code))
        raise _Parked(code)

    monkeypatch.setattr(launcher.time, "sleep", sleep)
    monkeypatch.setattr(launcher.os, "_exit", leave)


def test_the_headless_main_parks_while_the_panic_exit_owns_the_process(monkeypatch):
    """#5015 X1, r4 Opus R4-3: the latch a Panic exit sets wakes the headless keep-alive loop; it waits for the
    lifecycle thread's ``_panic_exit`` and stops, sweeps and exits nothing beside it. The wait is bounded: should
    that exit hang (a disk), this thread ends the process itself, so a Quit or a signal never hangs with it."""
    import launcher

    order = []
    shutdown, exiting = threading.Event(), threading.Event()
    shutdown.set()
    exiting.set()
    monkeypatch.setattr(launcher, "_shutdown_event", shutdown)
    monkeypatch.setattr(launcher, "_panic_exiting", exiting)
    monkeypatch.setattr(launcher, "stop_agent", lambda: order.append("stop_agent"))
    monkeypatch.setattr(launcher, "_kill_orphaned_children", lambda **kw: order.append("orphans"))
    _bounded_wait(monkeypatch, launcher, order)
    with pytest.raises(_Parked):
        launcher._run_headless_main("http://127.0.0.1:1", 1, threading.current_thread())
    assert [step[0] for step in order] == ["sleep", "exit"] and order[0][1] <= 60 and order[1] == ("exit", 0)


def test_the_headless_main_yields_to_a_panic_exit_that_began_during_its_stop(monkeypatch):
    """#5015 r4 F1(b) (Opus R4-2, Neon 1): a Quit's ``stop_agent`` met a server a door's Panic ended (exit 99), so the
    lifecycle's Panic exit owns the process from inside that stop on. The keep-alive loop starts no orphan cleanup,
    engine stop or ``sys.exit`` beside it: it waits, bounded, then ends the process itself."""
    import launcher

    order = []

    def stop_agent():
        order.append("stop_agent")
        launcher._panic_exiting.set()  # what ``_retire_agent`` sets for a generation that exited 99
        return True

    shutdown = threading.Event()
    shutdown.set()  # a signal's Quit
    for name, value in (("_shutdown_event", shutdown), ("_external_ui", True), ("_external_host_update", None),
                        ("stop_agent", stop_agent), ("_kill_orphaned_children", lambda **kw: order.append("orphans"))):
        monkeypatch.setattr(launcher, name, value)
    monkeypatch.setattr(launcher._quit, "stop_engine", lambda **kw: order.append("engine stop"))
    _bounded_wait(monkeypatch, launcher, order)
    with pytest.raises(_Parked):
        launcher._run_headless_main("http://127.0.0.1:1", 1, threading.current_thread())
    assert [step if isinstance(step, str) else step[0] for step in order] == ["stop_agent", "sleep", "exit"]
    assert order[-1] == ("exit", 0)


@pytest.mark.parametrize("code", [99, 0, 1])
def test_a_stop_that_meets_a_panic_exit_code_latches_the_panic_exit_before_it_returns(launcher_root, monkeypatch,
                                                                                      code):
    """#5015 r4 F1(b): the server a close's ``stop_agent`` waits for may have exited 99 (a door's Panic): the closer
    and the lifecycle thread then wake together. The generation's retirement latches ``_panic_exiting`` before that
    stop returns, so the closer's next look already sees who owns the exit. Any other code latches nothing."""
    launcher, _data = launcher_root

    class Generation:
        pid, stdin, returncode = 4242, None, None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            self.returncode = code
            return code

        def poll(self):
            return self.returncode

    for name, value in (("_agent_proc", Generation()), ("_agent_job", None), ("_agent_start", None),
                        ("_agent_stopping", None), ("_cleanup_recorded_server_group_for_pid", lambda *a: True)):
        monkeypatch.setattr(launcher, name, value)
    assert launcher.stop_agent() is True and launcher._agent_proc is None
    assert launcher._panic_exiting.is_set() is (code == launcher.PANIC_EXIT_CODE)


def test_a_panic_its_own_start_stop_met_takes_the_whole_panic_exit(launcher_root, monkeypatch):
    """#5015 r4 F1(b): a Quit latched while the lifecycle started a generation; its own ``stop_agent`` met that server
    ended by a door's Panic (exit 99), and that retirement latched the Panic exit. The loop takes that exit itself
    (census, proven orphans, lock, ``os._exit``) instead of a bare break that would leave the latch with no owner."""
    launcher, data = launcher_root
    events, generation = [], _Generation(launcher.PANIC_EXIT_CODE)
    _lifecycle(launcher, monkeypatch, [generation], events)

    def start(port):
        events.append("start")
        launcher._shutdown_event.set()  # a Quit accepted during the start
        return generation

    def stop():
        events.append("stop agent")
        generation.returncode = launcher.PANIC_EXIT_CODE
        return True

    monkeypatch.setattr(launcher, "start_agent", start)
    monkeypatch.setattr(launcher, "stop_agent", stop)
    with pytest.raises(SystemExit) as exited:
        launcher.agent_lifecycle_loop(1)
    assert exited.value.code == 0
    assert events == ["cleanup", "start", "stop agent", ("retire", True), *_PANIC_EXIT]


class _Reaped99:
    """The published server a door's Panic ended first: the stop that waits for it reaps 99."""
    pid, stdin, returncode = 4242, None, None

    def __init__(self, events):
        self.events = events

    def terminate(self):
        self.events.append("terminate")

    def wait(self, timeout=None):
        self.returncode = 99
        return self.returncode

    def poll(self):
        return self.returncode


def _stops(launcher, monkeypatch, child, events):
    """The real ``stop_agent`` and ``_panic_exit`` over the published ``child``; each step of that exit is recorded."""
    for name, value in (("_agent_proc", child), ("_agent_job", None), ("_agent_start", None),
                        ("_agent_stopping", None), ("_shutdown_event", threading.Event()),
                        ("_cleanup_recorded_server_group_for_pid", lambda *a: True),
                        ("request_tray_cleanup", lambda: events.append("tray")),
                        ("_kill_orphaned_children", lambda **kw: events.append(("orphans", kw["reason"]))),
                        ("stop_tray_before_exit", lambda release, **kw: events.append("lock"))):
        monkeypatch.setattr(launcher, name, value)
    monkeypatch.setattr("ouroboros.process_scope.complete_pending_panic_sweep", lambda *a, **kw: events.append("scope"))
    monkeypatch.setattr(launcher.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))


def _lifecycle_thread(launcher, monkeypatch, data):
    """The lifecycle thread exactly as ``main()`` builds it, not started; every other step of that run is inert."""
    built = []
    with monkeypatch.context() as patch:
        _main_until_bootstrap(launcher, patch, data, lambda: True)
        for name, value in (("remember_loaded_checkout", lambda *a, **kw: ""), ("bootstrap_repo", lambda: True),
                            ("launcher_sources_changed", lambda *a, **kw: False), ("_reset_legacy_input", True),
                            ("_prepare_first_run_settings", lambda: ({}, False)), ("_requested_server_port", lambda: 0),
                            ("install_shutdown_signal_handlers", lambda handler: None),
                            ("_await_server_ready", lambda *a: (_ for _ in ()).throw(_Booted()))):
            patch.setattr(launcher, name, value)
        patch.setattr(launcher.threading, "Thread",
                      lambda **kw: built.append(kw) or SimpleNamespace(start=lambda: None))
        with pytest.raises(_Booted):
            launcher.main(["--no-ui"])
    launcher._quit.lifecycle = threading.Thread(**built[0], name="lifecycle")
    return launcher._quit.lifecycle


@pytest.mark.parametrize("lifecycle", ["finished", "leaving"])
def test_a_stop_that_reaps_an_exit_99_takes_the_panic_exit_no_lifecycle_thread_will(launcher_root, monkeypatch,
                                                                                    lifecycle):
    """#5015 r5 Opus N1, r5b X1: a stop's retirement of a generation that exited 99 latches ``_panic_exiting``, which
    hands the exit to the lifecycle thread's ``_panic_exit`` and parks every other end. With that thread already gone
    (its loop ended at a Quit's latch before this server's Panic), no one would take it and the launcher would hang:
    the stop's caller takes the whole Panic exit itself. With the thread alive the stop leaves it the exit, and the
    thread takes it, at the latest as its own last step: alive is no promise that its loop will look again."""
    launcher, data = launcher_root
    events, release = [], threading.Event()
    monkeypatch.setattr(launcher, "agent_lifecycle_loop", lambda port, handed: release.wait(10))
    loop = _lifecycle_thread(launcher, monkeypatch, data)
    loop.start()
    if lifecycle == "finished":
        release.set()
        loop.join(5)
    _stops(launcher, monkeypatch, _Reaped99(events), events)
    try:
        if lifecycle == "finished":
            with pytest.raises(SystemExit) as exited:
                launcher.stop_agent()
            assert exited.value.code == 0
        else:
            assert launcher.stop_agent() is True and events == ["terminate"], "left to the living thread"
    finally:
        release.set()
        loop.join(5)
    assert events == ["terminate", *_PANIC_EXIT] and launcher._panic_exiting.is_set()


def test_two_stops_that_reap_one_exit_99_run_one_panic_exit(launcher_root, monkeypatch):
    """#5015 r5b X1: the window closer and the startup teardown captured the same server, the lifecycle thread is gone
    and that server exited 99. Both retire it, one of them finding its publication already cleared. One claims the
    Panic exit; the other only waits for its exit. The two cleanups never run beside each other."""
    launcher, data = launcher_root
    events, both, waited = [], threading.Barrier(2, timeout=10), threading.Event()
    monkeypatch.setattr(launcher, "agent_lifecycle_loop", lambda port, handed: None)
    loop = _lifecycle_thread(launcher, monkeypatch, data)
    loop.start()
    loop.join(5)

    class Child(_Reaped99):
        def wait(self, timeout=None):
            both.wait()  # each stop captured this child before either reaps it
            return super().wait(timeout)

    real_sleep = time.sleep

    def sleep(seconds):
        if seconds != WAIT:
            return real_sleep(seconds)
        waited.set()  # the one that did not claim the exit: it would wait here for the owner's
        events.append("wait")
        raise SystemExit

    def orphans(**kw):
        events.append(("orphans", kw["reason"]))
        waited.wait(5)  # the owner is still in its cleanup when the other stop gets there

    _stops(launcher, monkeypatch, Child(events), events)
    monkeypatch.setattr(launcher, "_kill_orphaned_children", orphans)
    monkeypatch.setattr(launcher.time, "sleep", sleep)
    stops = [threading.Thread(target=launcher.stop_agent, name=name) for name in ("closer", "startup teardown")]
    for thread in stops:
        thread.start()
    for thread in stops:
        thread.join(30)
    assert [event for event in events if event != "wait"] == ["terminate", *_PANIC_EXIT], "one cleanup, one exit"
    assert events.count("wait") == 1


def test_an_exit_99_reaped_while_the_loop_leaves_is_taken_by_the_leaving_thread(launcher_root, monkeypatch):
    """#5015 r5b X1, the other order, through the real loop and two real stops: a Quit latched during the start, the
    loop's own stop gave up on that server and the loop read no exit code, so it leaves. The closer's stop reaps 99
    just then, while the lifecycle thread is still alive. The stop leaves it the exit and the thread takes it as its
    last step: the cleanup runs once. (Before, the stop saw a living thread, that thread saw nothing: no one ran it.)"""
    launcher, data = launcher_root
    events, owners, leaving, reaped = [], [], threading.Event(), threading.Event()
    loop = _lifecycle_thread(launcher, monkeypatch, data)

    class Child(_Reaped99):
        code = None

        def wait(self, timeout=None):
            if threading.current_thread() is loop:
                raise subprocess.TimeoutExpired("server", timeout)  # still running for the loop's own stop
            self.code = launcher.PANIC_EXIT_CODE
            return self.code

        def poll(self):
            return self.code

        @property
        def returncode(self):
            if threading.current_thread() is loop and self.code is None:
                leaving.set()  # the loop's last look at this server: it read None and leaves
                reaped.wait(10)
                return None
            return self.code

    child = Child(events)

    def start(port):
        launcher._agent_proc = child
        launcher._shutdown_event.set()  # a Quit accepted during the start
        return child

    _stops(launcher, monkeypatch, None, events)
    for name, value in (("IS_WINDOWS", False), ("_launch_intent", "owner"), ("_pre_generation_cleanup", lambda: []),
                        ("_clear_port_file", lambda: True), ("update_external_host", lambda *a: None),
                        ("start_agent", start), ("kill_process_tree", lambda *a, **kw: None),
                        ("_kill_orphaned_children", lambda **kw: owners.append(threading.current_thread()) or
                         events.append(("orphans", kw["reason"])))):
        monkeypatch.setattr(launcher, name, value)
    loop.start()
    try:
        assert leaving.wait(10), "the loop never reached its leaving look"
        assert launcher.stop_agent() is True, "the closer's stop reaped the server"
        assert loop.is_alive() and events == ["terminate"]
    finally:
        reaped.set()
        loop.join(10)
    assert events == ["terminate", *_PANIC_EXIT] and owners == [loop]


def _desktop_panic(launcher, monkeypatch, events, coordinator):
    """main()'s desktop ``Background`` with its real tray/window Panic acceptance; ``coordinator`` stands in for the
    coordinator it starts (``execute_panic_stop``), and the press's other steps are recorded or inert."""
    from ouroboros import launcher_background, server_control

    monkeypatch.setattr(launcher_background, "indicator_class", lambda: None)
    monkeypatch.setattr(launcher_background, "request_tray_cleanup", lambda: None)
    monkeypatch.setattr(server_control, "pin_panic_root", lambda *a, **kw: None)
    monkeypatch.setattr(server_control, "publish_panic_input", lambda *a, **kw: events.append("input saving"))
    monkeypatch.setattr(server_control, "execute_panic_stop", coordinator)
    monkeypatch.setattr("ouroboros.panic_source.record_source", lambda *a, **kw: None)
    monkeypatch.setattr("ouroboros.launcher_bootstrap.stop_bootstrap_commands", lambda **kw: [])
    monkeypatch.setattr(launcher, "_shutdown_event", threading.Event())
    background = launcher_background.Background(lambda: events.append("ordinary close"), lambda: 1,
                                                launcher._shutdown_event, panic_exiting=launcher._panic_exiting)
    monkeypatch.setattr(launcher, "_background", background, raising=False)  # what main() publishes (none on 3efc708e)
    monkeypatch.setattr(launcher, "request_tray_cleanup", lambda: events.append("tray"))
    monkeypatch.setattr(launcher, "stop_tray_before_exit", lambda release, **kw: events.append("lock"))
    monkeypatch.setattr("ouroboros.process_scope.complete_pending_panic_sweep", lambda *a, **kw: events.append("scope"))
    return background


def _join_panic_owners():
    """The press's non-daemon coordinator threads: none outlives its test."""
    for thread in threading.enumerate():
        if thread.name == "ouroboros-indicator-panic":
            thread.join(10)
            assert not thread.is_alive()


@pytest.mark.parametrize("sweep", [False, True])
def test_a_press_during_the_launchers_panic_exit_owns_the_exit_and_is_never_cut(native_guard, launcher_root,
                                                                                monkeypatch, sweep):
    """#5015 r5 A-R5-2: a tray or window Panic accepted while the launcher's own Panic exit runs (the limited close for
    an input it cannot read, or the whole exit) starts the full coordinator. That exit's terminal decision is one with
    the acceptance: it hands the process over and waits, so the coordinator requests every owned stop and ends the
    process itself (99). It never exits 0 first, and holds no lock while it waits."""
    launcher, _data = launcher_root
    events, parked = [], threading.Event()

    def coordinator(*_args, **kwargs):  # held until the exit made its decision: it must not be cut before its stops
        parked.wait(5)
        events.append("owned stops requested")
        events.append(("exit", kwargs["panic_exit_code"]))  # the real coordinator ends the process here

    background = _desktop_panic(launcher, monkeypatch, events, coordinator)

    def sleep(seconds):  # the wait for the Panic owner's exit; here it ends this thread
        events.append(("wait", seconds))
        assert not background._terminal.locked(), "a later press or close is never held behind this wait"
        parked.set()
        raise _Parked("waiting for the Panic owner")

    def exit_(code):
        events.append(("exit", code))
        raise _Parked(code)

    monkeypatch.setattr(launcher, "_kill_orphaned_children",
                        lambda **kw: events.append("orphans") or background.request_panic())  # the press, mid-close
    monkeypatch.setattr(launcher.time, "sleep", sleep)
    monkeypatch.setattr(launcher.os, "_exit", exit_)
    try:
        with pytest.raises(_Parked):
            launcher._panic_exit(sweep)
    finally:
        _join_panic_owners()
    assert background.panic.is_set()
    assert events == ["tray", *(["scope"] if sweep else []), "orphans", "input saving", "lock",
                      ("wait", WAIT), "owned stops requested", ("exit", 99)]


def test_a_press_after_the_panic_exits_decision_is_never_accepted(native_guard, launcher_root, monkeypatch):
    """#5015 r5 A-R5-2, the other order: the limited close decided its exit first (no Panic accepted). A press that
    arrives while that exit is under way takes the same decision lock, so it is not accepted before the process ends:
    no coordinator starts that the exit would cut, and the press is never reported accepted."""
    launcher, _data = launcher_root
    events, presses = [], []
    background = _desktop_panic(launcher, monkeypatch, events, lambda *a, **kw: events.append("coordinator"))

    def exit_(code):  # the real exit never returns, so the press below would wait for ever
        presses.append(threading.Thread(target=background.request_panic, name="press during the exit"))
        presses[0].start()
        presses[0].join(0.5)
        events.append(("exit", code, "accepted" if background.panic.is_set() else "not accepted"))
        raise _Parked(code)

    monkeypatch.setattr(launcher, "_kill_orphaned_children", lambda **kw: events.append("orphans"))
    monkeypatch.setattr(launcher.os, "_exit", exit_)
    try:
        with pytest.raises(_Parked):
            launcher._panic_exit(False)
    finally:  # here the exit returned: the press goes on
        for thread in presses:
            thread.join(10)
        _join_panic_owners()
    assert events[:4] == ["tray", "orphans", "lock", ("exit", 0, "not accepted")]


def test_a_panic_exit_wait_never_ends_the_process_before_an_accepted_presss_stops(native_guard, launcher_root,
                                                                                  monkeypatch):
    """#5015 r5 A-R5-2: the lifecycle's Panic exit owns the process and hangs (a disk); this launcher's own Panic was
    accepted too, and its coordinator stalls before requesting its stops. Every other end waits for the first exit,
    bounded, then ends the process only by the same decision: with that press accepted it keeps waiting, so the
    fallback never exits 0 before the press's owned stops are requested and its own exit ends the process."""
    launcher, _data = launcher_root
    events, release = [], threading.Event()

    def coordinator(*_args, **_kwargs):  # stalled before its first stop request
        release.wait(10)
        events.append("owned stops requested")

    background = _desktop_panic(launcher, monkeypatch, events, coordinator)
    background.request_panic()
    launcher._panic_exiting.set()  # the lifecycle's Panic exit, hung in its cleanup
    _bounded_wait(monkeypatch, launcher, events)
    try:
        with pytest.raises(_Parked):
            background.panic_owns_exit()  # what every close, startup end and finalizer asks first
    finally:
        release.set()
        _join_panic_owners()
    assert events == ["input saving", ("sleep", WAIT), ("sleep", WAIT),
                      "owned stops requested"], "waits on: no exit 0 over the stalled coordinator"


def test_an_owners_quit_reads_no_panic_input(launcher_root, monkeypatch):
    """#5015 N-4a: a Quit (or this launcher's own Panic) owns the exit once the latch is set: the generation's exit
    reads no Panic input, so no re-read delays it and an input it could not read takes no Panic close over it."""
    launcher, data = launcher_root
    events = []

    def quit_():
        (data / "state/panic_stop.flag").mkdir()  # a read would fail, and wait for its re-read
        launcher._shutdown_event.set()

    _lifecycle(launcher, monkeypatch, [_Generation(0, quit_)], events)
    launcher.agent_lifecycle_loop(1)
    assert events == ["cleanup", "start", ("retire",)]


@pytest.mark.parametrize("cleanup", ["resolved", "unresolved", "raising"])
def test_a_later_start_checks_panic_before_its_cleanup(launcher_root, monkeypatch, cleanup):
    """#5015 W3: every later start reads Panic before its cleanup, and again before each retry of a cleanup that
    stays unresolved or fails: a Panic saved meanwhile takes the whole Panic exit, never one more cleanup, start or
    retry. A failing cleanup is unresolved, never a dead lifecycle thread."""
    from ouroboros.installation_stop import write_panic_input

    launcher, data = launcher_root
    real_cleanup = launcher._pre_generation_cleanup
    events, calls = [], []
    _lifecycle(launcher, monkeypatch, [_Generation(1)], events)
    pauses = 1 if cleanup == "resolved" else 2  # the crash pause, then the unresolved cleanup's retry pause

    def sleep(seconds):
        events.append(("sleep", seconds))
        if seconds == 3 and events.count(("sleep", 3)) == pauses:
            write_panic_input(data)  # a Panic saved while this launcher waits

    def recorded(reason):
        calls.append(reason)
        events.append(("own", reason))
        if len(calls) > pauses:
            pytest.fail("a cleanup after the Panic input")
        if len(calls) == 1 or cleanup == "resolved":
            return []
        if cleanup == "raising":
            raise OSError("server record unreadable")
        return [4242]

    monkeypatch.setattr(launcher, "_pre_generation_cleanup", real_cleanup)
    monkeypatch.setattr(launcher, "_cleanup_recorded_server_process", recorded)
    monkeypatch.setattr(launcher, "_reap_same_install_strays", lambda reason: [])
    monkeypatch.setattr(launcher.time, "sleep", sleep)
    with pytest.raises(SystemExit) as exited:
        launcher.agent_lifecycle_loop(1)
    retry = [] if cleanup == "resolved" else [("own", "startup"), ("sleep", 3)]
    assert exited.value.code == 0
    assert events == [("own", "startup"), "start", ("retire",), ("sleep", 2), ("sleep", 3), *retry, *_PANIC_EXIT]


def test_a_received_input_that_still_stands_lets_a_crash_restart_without_a_sweep(launcher_root, monkeypatch):
    """#5015 R2: an input the receipt names that could not be emptied (here a second link) is no Panic: an
    automatic start goes ahead, an ordinary crash restarts, and nothing sweeps the installation."""
    from ouroboros.installation_stop import PANIC_RECEIPT, panic_input, write_panic_input

    launcher, data = launcher_root
    flag = data / "state/panic_stop.flag"
    write_panic_input(data)
    os.link(flag, data / "state/second-link")  # emptying refuses a file with another link
    (data / "state/state.json").write_text(json.dumps({PANIC_RECEIPT: panic_input(data)}), encoding="utf-8")
    events = []
    _lifecycle(launcher, monkeypatch, [_Generation(1), _Generation(0, lambda: launcher._shutdown_event.set())],
               events, intent="automatic")
    launcher.agent_lifecycle_loop(1)
    assert events == ["cleanup", "start", ("retire",), ("sleep", 2), ("sleep", 3), "cleanup", "start", ("retire",)]
    assert flag.read_bytes() == b"panic"


def test_the_owners_mark_survives_a_passing_read_error(launcher_root, monkeypatch):
    """#5015 Carbon 2b: the owner's start takes its own input as its mark through one short re-read, so a passing
    read error does not turn that input into a Panic after the first crash. An error that persists carries no mark
    (fail closed: a later start then stops at the input once it reads)."""
    from ouroboros import installation_stop
    from ouroboros.installation_stop import write_panic_input

    launcher, data = launcher_root
    write_panic_input(data)  # the owner starts over a Panic
    real, failing = installation_stop.panic_input, [1]

    def flaky(root):
        if failing:
            failing.pop()
            raise PermissionError("held by a scan")
        return real(root)

    monkeypatch.setattr(installation_stop, "panic_input", flaky)
    events = []
    _lifecycle(launcher, monkeypatch, [_Generation(1), _Generation(0, lambda: launcher._shutdown_event.set())],
               events)
    launcher.agent_lifecycle_loop(1)
    assert events == ["cleanup", ("sleep", 0.25), "start", ("retire",), ("sleep", 2), ("sleep", 3),
                      "cleanup", "start", ("retire",)]


def test_a_handed_mark_lets_its_owners_input_start_and_stops_at_another(launcher_root, monkeypatch):
    """#5015 N-2: the lifecycle takes the mark ``main()`` read off the environment as an argument (it touches no
    environment): its owner's input starts, any other input takes the Panic exit before the first cleanup."""
    from ouroboros.installation_stop import panic_input, write_panic_input

    launcher, data = launcher_root
    write_panic_input(data)
    owners = panic_input(data)
    events = []
    _lifecycle(launcher, monkeypatch, [_Generation(0, lambda: launcher._shutdown_event.set())], events)
    launcher.agent_lifecycle_loop(1, owners)
    assert events == ["cleanup", "start", ("retire",)]
    write_panic_input(data)  # a new input: a new file at the name
    events.clear()
    _lifecycle(launcher, monkeypatch, [], events)
    with pytest.raises(SystemExit) as exited:
        launcher.agent_lifecycle_loop(1, owners)
    assert exited.value.code == 0 and events == _PANIC_EXIT


def test_a_passing_read_error_is_read_again_and_the_crash_restart_proceeds(launcher_root, monkeypatch):
    """#5015 O5: one short re-read before an error counts; one that passes (a scan, a share) is no Panic."""
    from ouroboros import installation_stop

    launcher, _data = launcher_root
    events, failing = [], []
    real = installation_stop.panic_input

    def flaky(root):
        if failing:
            failing.pop()
            raise PermissionError("held by a scan")
        return real(root)

    monkeypatch.setattr(installation_stop, "panic_input", flaky)
    _lifecycle(launcher, monkeypatch, [_Generation(1, lambda: failing.append(1)),
                                       _Generation(0, lambda: launcher._shutdown_event.set())], events)
    launcher.agent_lifecycle_loop(1)
    assert events == ["cleanup", "start", ("sleep", 0.25), ("retire",), ("sleep", 2), ("sleep", 3),
                      "cleanup", "start", ("retire",)]


@pytest.mark.parametrize("panic_during_install", [False, True])
def test_a_source_handoff_rechecks_panic_and_hands_on_the_owners_mark(launcher_root, monkeypatch,
                                                                      panic_during_install):
    """#5015 R1: the exit-42 source handoff rereads the input just before its exec (a Panic accepted meanwhile takes
    the Panic exit, never a successor) and hands the successor the owner's carried mark, so neither the owner's own
    input stops it nor a newer one passes it."""
    from ouroboros.installation_stop import panic_input, write_panic_input

    launcher, data = launcher_root
    write_panic_input(data)  # the owner started over a Panic: its first generation carries that input
    owners = panic_input(data)
    events = []
    _lifecycle(launcher, monkeypatch, [_Generation(42)], events)

    def install(_context):
        events.append("install")
        if panic_during_install:
            write_panic_input(data)  # a new input: a new file at the name
        return True

    def handed(windowed=None, carried=None):
        events.append(("exec", carried))
        raise SystemExit("replaced")

    monkeypatch.delenv("OUROBOROS_DEPLOYMENT_POLICY", raising=False)
    monkeypatch.setattr(launcher, "_bootstrap_context", lambda: None)
    monkeypatch.setattr(launcher, "sync_existing_repo_from_bundle", lambda _context: None)
    monkeypatch.setattr(launcher, "install_deps", install)
    monkeypatch.setattr(launcher, "launcher_sources_changed", lambda *a, **kw: True)
    monkeypatch.setattr(launcher, "_exec_source_launcher", handed)
    monkeypatch.setattr("ouroboros.delegate_recovery.acknowledge_observed_restart_exit", lambda *a, **kw: False)
    with pytest.raises(SystemExit) as exited:
        launcher.agent_lifecycle_loop(1)
    done = _PANIC_EXIT if panic_during_install else [("exec", owners)]
    assert events == ["cleanup", "start", ("retire",), ("sleep", 2), "install", *done]
    assert exited.value.code == (0 if panic_during_install else "replaced")


@pytest.mark.parametrize("verdict", ["", "panic", "unreadable"])
def test_the_handoff_takes_the_panic_exit_its_post_probe_recheck_returns(launcher_root, monkeypatch, verdict):
    """#5015 W3: the source handoff reads the handed mark again after its import probe (``exec_source_launcher``)
    and returns its verdict with the shell untouched; the launcher then takes the matching Panic exit, never a
    successor and never a silent return into a next generation."""
    launcher, _data = launcher_root
    exits, handed = [], []
    monkeypatch.setattr(launcher, "_bootstrap_context", lambda: None)
    monkeypatch.setattr(launcher, "exec_source_launcher",
                        lambda context, argv, **kw: handed.append(kw["carried"]) or verdict)
    monkeypatch.setattr(launcher, "_panic_exit", lambda sweep=True: exits.append(sweep))
    launcher._exec_source_launcher(carried={"inode": 1})
    assert handed == [{"inode": 1}] and exits == {"": [], "panic": [True], "unreadable": [False]}[verdict]


class _Booted(Exception):
    """``check_git``: ``main()`` reached its bootstrap."""


def _main_until_bootstrap(launcher, monkeypatch, data, check_git):
    """``launcher.main`` for an external UI up to its bootstrap (``check_git``): no lock, atexit hook or window."""
    import atexit

    monkeypatch.setattr(atexit, "register", lambda *a, **kw: None)
    monkeypatch.setattr(atexit, "unregister", lambda *a, **kw: None)
    for name in ("_headless", "_external_ui", "_external_host_update", "_external_seed_bundle", "_launch_argv",
                 "_launch_intent", "_runtime_venv", "EMBEDDED_PYTHON"):
        monkeypatch.setattr(launcher, name, getattr(launcher, name))
    for name, value in (("IS_WINDOWS", False), ("DATA_DIR", data), ("_shutdown_event", threading.Event()),
                        ("acquire_pid_lock", lambda: True), ("release_pid_lock", lambda: None),
                        ("check_git", check_git)):
        monkeypatch.setattr(launcher, name, value)


def test_main_takes_the_handed_mark_off_the_environment_before_any_child(launcher_root, monkeypatch):
    """#5015 N-2: ``main()`` reads the handed mark off the environment first, so no child it spawns (Git, the venv,
    bootstrap, pip, the import probe, a browser) inherits it; the lifecycle thread receives it as an argument."""
    import inspect

    from ouroboros.launcher_bootstrap import PANIC_CARRIED_ENV

    launcher, data = launcher_root
    seen = []

    def check_git():  # main()'s first child, a real one, reading the environment it inherited
        probe = f"import os; print(os.environ.get({PANIC_CARRIED_ENV!r}, '<none>'))"
        seen.append(subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                                   timeout=60).stdout.strip())
        raise _Booted

    monkeypatch.setenv(PANIC_CARRIED_ENV, json.dumps({}))
    _main_until_bootstrap(launcher, monkeypatch, data, check_git)
    with pytest.raises(_Booted):
        launcher.main(["--no-ui", "--launch-intent", "owner"])
    assert seen == ["<none>"] and PANIC_CARRIED_ENV not in os.environ
    assert "target=_panic_exiting.around(agent_lifecycle_loop, _panic_exit), args=(port, handed)" in inspect.getsource(
        launcher.main)


@pytest.mark.parametrize("unreadable", [False, True])
def test_a_handed_successor_over_a_standing_panic_exits_before_bootstrap(launcher_root, monkeypatch, unreadable):
    """#5015 W3: a successor's argv keeps its owner's intent, so its early check alone lets it start; the handed
    mark gates it with ``standing_panic``: a Panic standing, or an input it cannot read, takes the Panic exit before
    bootstrap, Git, settings or the lifecycle's stray-reap discovery."""
    from ouroboros.installation_stop import write_panic_input
    from ouroboros.launcher_bootstrap import PANIC_CARRIED_ENV

    launcher, data = launcher_root
    if unreadable:
        (data / "state/panic_stop.flag").mkdir()
    else:
        write_panic_input(data)
    exits = []
    monkeypatch.setattr(launcher, "_panic_exit",
                        lambda sweep=True: exits.append(sweep) or (_ for _ in ()).throw(SystemExit(0)))
    monkeypatch.setattr(launcher.time, "sleep", lambda seconds: None)  # the re-read's pause
    monkeypatch.setenv(PANIC_CARRIED_ENV, json.dumps({}))
    monkeypatch.setattr(launcher, "_reset_legacy_input", True)  # its predecessor's handoff marker beside the mark
    _main_until_bootstrap(launcher, monkeypatch, data, lambda: pytest.fail("bootstrap after a standing Panic"))
    with pytest.raises(SystemExit) as exited:
        launcher.main(["--no-ui", "--launch-intent", "owner"])
    assert exited.value.code == 0 and exits == [not unreadable]


def test_the_panic_exit_stops_nothing_a_repointed_data_folder_link_now_names(launcher_root, monkeypatch, tmp_path):
    """R5-4 (b) (Astra, round 5b): main() pins its data folder at admission, after its lock and before any Panic exit.
    The link it was started with, repointed afterwards (here between the handed gate's read and the exit), moves none
    of the exit's cleanup: its sweep, its server record and its companions are read in the pinned folder. The server
    record and the companion record of the folder the link names now are never read, retired or acted on, and the
    processes they name (this test's own children) are never signalled."""
    from ouroboros.installation_stop import write_panic_input
    from ouroboros.launcher_bootstrap import PANIC_CARRIED_ENV

    launcher, _data = launcher_root
    pinned, other, link, sweeps = tmp_path / "pinned", tmp_path / "other", tmp_path / "link", []
    for folder in (pinned, other):
        (folder / "state").mkdir(parents=True)
    try:
        link.symlink_to(pinned, target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot create a symbolic link")
    write_panic_input(pinned)
    server, companion = (subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                                          start_new_session=True) for _ in range(2))
    try:
        _record(launcher, other, server)
        (other / "state/extension_companions.json").write_text(json.dumps({"bridge": {"pid": companion.pid}}),
                                                                encoding="utf-8")
        untouched = {path: path.read_bytes() for path in other.rglob("*") if path.is_file()}
        gate = launcher.standing_panic

        def gate_then_repointed(*args, **kwargs):
            standing = gate(*args, **kwargs)
            link.unlink()
            link.symlink_to(other, target_is_directory=True)
            return standing

        monkeypatch.setattr(launcher, "standing_panic", gate_then_repointed)
        monkeypatch.setattr("ouroboros.process_scope.complete_pending_panic_sweep",
                            lambda folder, **kw: sweeps.append(pathlib.Path(folder)))
        monkeypatch.setattr(launcher, "request_tray_cleanup", lambda: None)
        monkeypatch.setattr(launcher, "stop_tray_before_exit", lambda release, **kw: None)
        monkeypatch.setattr("multiprocessing.active_children", lambda: [])
        monkeypatch.setattr(launcher.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))
        monkeypatch.setattr(launcher.time, "sleep", lambda seconds: None)
        monkeypatch.setenv(PANIC_CARRIED_ENV, json.dumps({}))
        monkeypatch.setattr(launcher, "_reset_legacy_input", True)
        _main_until_bootstrap(launcher, monkeypatch, link, lambda: pytest.fail("bootstrap after a standing Panic"))
        with pytest.raises(SystemExit) as exited:
            launcher.main(["--no-ui", "--launch-intent", "owner"])
        assert exited.value.code == 0
        assert server.poll() is None and companion.poll() is None, "the Panic exit signalled another folder's process"
        assert {path: path.read_bytes() for path in other.rglob("*") if path.is_file()} == untouched
        assert sweeps == [pathlib.Path(os.path.realpath(pinned))]
    finally:
        for proc in (server, companion):
            proc.kill()
            proc.wait(timeout=10)


def test_an_inherited_mark_without_its_handoff_neither_stops_an_owners_start_nor_passes_on(launcher_root,
                                                                                          monkeypatch):
    """#5015 X5: a mark without its predecessor's handoff marker was inherited, not handed: an owner's start over a
    Panic goes on to its bootstrap (its first generation carries its own input), and no child sees the mark."""
    from ouroboros.installation_stop import write_panic_input
    from ouroboros.launcher_bootstrap import PANIC_CARRIED_ENV

    launcher, data = launcher_root
    write_panic_input(data)
    monkeypatch.setattr(launcher, "_panic_exit", lambda sweep=True: pytest.fail("an inherited mark took a Panic exit"))
    monkeypatch.setenv(PANIC_CARRIED_ENV, json.dumps({}))
    monkeypatch.setattr(launcher, "_reset_legacy_input", False)
    _main_until_bootstrap(launcher, monkeypatch, data, lambda: (_ for _ in ()).throw(_Booted()))
    with pytest.raises(_Booted):
        launcher.main(["--no-ui", "--launch-intent", "owner"])
    assert PANIC_CARRIED_ENV not in os.environ


def _historical_parser():
    show = subprocess.run(["git", "show", "v7.6.0:ouroboros/launcher_bootstrap.py"], cwd=str(REPO),
                          capture_output=True, text=True)
    if show.returncode != 0:
        pytest.skip("the v7.6.0 release tag is not available in this clone")
    import types

    module = types.ModuleType("launcher_bootstrap_v760")
    sys.modules[module.__name__] = module  # its dataclasses resolve their module by name
    try:
        exec(compile(show.stdout, "v7.6.0:ouroboros/launcher_bootstrap.py", "exec"), module.__dict__)  # noqa: S102
    finally:
        sys.modules.pop(module.__name__, None)
    return module.parse_launch_options


@pytest.mark.parametrize("venv_args", [["--runtime-venv", "/ouroboros/body/venv"], ["--runtime-venv=/v"]])
def test_the_relaunch_argv_drops_the_runtime_venv_for_a_historical_launcher(venv_args):
    from ouroboros.launcher_bootstrap import parse_launch_options, source_handoff_argv

    argv = ["--no-ui", "--seed-bundle", "/opt/ouroboros/seed", *venv_args, "--launch-intent", "automatic"]
    assert parse_launch_options(argv).runtime_venv is not None
    handoff = source_handoff_argv(argv)
    assert handoff == ["--no-ui", "--seed-bundle", "/opt/ouroboros/seed", "--launch-intent", "automatic"]
    historical = _historical_parser()(handoff)
    assert historical.no_ui and historical.launch_intent == "automatic"
    assert str(historical.seed_bundle) == "/opt/ouroboros/seed"
