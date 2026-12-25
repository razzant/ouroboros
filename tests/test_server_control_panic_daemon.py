"""Panic requests captured daemon termination before independent settlement.

A worker tree kill preserves installation daemons during ordinary close; Panic
therefore sends its own daemon request. Request/settlement failure is disclosed,
never a reason to prevent the other requests or hard exit.
"""
from __future__ import annotations

import copy
import logging
import os
import threading
from types import SimpleNamespace

import pytest



class _ExitCalled(RuntimeError):
    pass


def _run_panic(monkeypatch, tmp_path, *, daemon_stop, panic_request=None, diagnostics=None,
               children=(), configure=None, ingress=False):
    """Neutralize destructive owners; keep request and settlement separate.

    Legacy diagnostics pass the actual isolated manager.stop as daemon_stop.
    Supplying it never turns that potentially blocking call into a request.
    Test-owned settlement threads are joined AFTER the mocked hard exit so
    their writes cannot escape into another fixture; production does not join.
    """
    from ouroboros import server_control
    from ouroboros.maintenance import child as packer
    from ouroboros.startup_historical_audit import audit
    from ouroboros.storage_free import free as storage_free

    monkeypatch.setattr(audit, "stop", lambda: None)
    monkeypatch.setattr(packer, "stop", lambda: None)
    monkeypatch.setattr(storage_free, "stop", lambda: None)
    monkeypatch.setattr("ouroboros.tools.shell_process.kill_all_tracked_subprocesses", lambda **kw: [])
    monkeypatch.setattr("ouroboros.workspace_executor.kill_all_foreground", lambda *a, **kw: [])
    monkeypatch.setattr("ouroboros.tools.services.kill_all_services", lambda *a, **kw: [])
    monkeypatch.setattr("ouroboros.extension_companion.panic_kill_all", lambda **kw: [])
    monkeypatch.setattr("ouroboros.local_model.get_manager", lambda **kw: SimpleNamespace(
        panic_stop=lambda **kw: [], stop_server=lambda: None))
    monkeypatch.setattr(server_control, "_persist_panic_controls", lambda _root: None)
    monkeypatch.setattr("multiprocessing.active_children", lambda: list(children))
    monkeypatch.setattr("ouroboros.platform_layer.kill_process_on_port", lambda _port: None)
    monkeypatch.setattr("ouroboros.gateway.host_service.host_service_port", lambda: 8767)
    monkeypatch.setattr("ouroboros.claudexor_daemon.get_owned_daemon", lambda **kw: SimpleNamespace(
        panic_stop=lambda *, request_only: panic_request(request_only=request_only) if panic_request else [],
        stop_outcome=daemon_stop))
    monkeypatch.setattr(server_control.os, "_exit", lambda code: (_ for _ in ()).throw(_ExitCalled(code)))

    if configure is not None:
        configure()
    before = set(threading.enumerate())

    def report(message, *args):
        if diagnostics is not None:
            diagnostics.append({"requests": copy.deepcopy(args[0]), "settlements": copy.deepcopy(args[1]),
                                "flag_written": args[2], "controls_written": args[3], "final": args[:2]})
        logging.getLogger(__name__).critical(message, *args)

    try:
        with pytest.raises(_ExitCalled) as exit_info:
            def stop():
                server_control.execute_panic_stop(
                    consciousness=SimpleNamespace(stop=lambda: None), data_dir=tmp_path,
                    panic_exit_code=99, log=SimpleNamespace(critical=report),
                )
            if ingress:
                server_control.PanicIngress(stop).request("/panic")
            else:
                stop()
        assert exit_info.value.args == (99,)
    finally:
        for thread in set(threading.enumerate()) - before:
            if thread.name.startswith("panic-"):
                thread.join(timeout=5)
                assert not thread.is_alive(), "test-owned Panic settlement did not finish"


def test_panic_stop_requests_and_settles_owned_claudexor_daemon(monkeypatch, tmp_path):
    calls = []
    diagnostics = []
    _run_panic(
        monkeypatch, tmp_path,
        panic_request=lambda **kw: calls.append(("request", kw)) or [{"requested": True, "scope": "group", "pid": 123}],
        daemon_stop=lambda: calls.append(("settle", {})) or True,
        diagnostics=diagnostics,
    )
    assert calls == [("request", {"request_only": True}), ("settle", {})]
    assert diagnostics[0]["requests"]["daemon"] == [{"requested": True, "scope": "group", "pid": 123}]


@pytest.mark.parametrize("phase", ["request", "settlement"])
def test_panic_discloses_daemon_failure_and_continues(monkeypatch, tmp_path, phase):
    diagnostics = []

    def fail(**_kwargs):
        raise RuntimeError(f"daemon {phase} failed")

    _run_panic(
        monkeypatch, tmp_path,
        panic_request=fail if phase == "request" else lambda **kw: [],
        daemon_stop=fail if phase == "settlement" else lambda: True,
        diagnostics=diagnostics,
    )
    observed = diagnostics[0]["requests" if phase == "request" else "settlements"]["daemon"]
    assert observed == {"requested": False, "error": f"RuntimeError: daemon {phase} failed"}


def test_an_engine_whose_manager_could_not_be_looked_up_is_asked_by_its_record(monkeypatch, tmp_path):
    asked, diagnostics = [], []

    def loading(**_kw):
        raise AttributeError("fixture: its module is still loading")

    def configure():
        monkeypatch.setattr("ouroboros.claudexor_daemon.get_owned_daemon", loading)
        monkeypatch.setattr("ouroboros.process_custody.stop_ledgered_processes",
                            lambda root, purposes, **_kw: asked.append((root, purposes)) or [])

    _run_panic(monkeypatch, tmp_path, daemon_stop=lambda: True, diagnostics=diagnostics, configure=configure)
    assert (tmp_path, {"claudexor_daemon"}) in asked
    assert "still loading" in diagnostics[0]["requests"]["daemon"]["error"]


def test_panic_requests_daemon_before_worker_owned_requests(monkeypatch, tmp_path):
    """The worker's private request precedes independent daemon settlement."""
    order = []
    child = SimpleNamespace(pid=123)
    monkeypatch.setattr("ouroboros.platform_layer.request_process_tree_kill",
                        lambda _held: order.append("worker_request") or {"requested": True})
    _run_panic(monkeypatch, tmp_path,
               panic_request=lambda **kw: order.append("daemon_request") or [],
               daemon_stop=lambda: order.append("daemon_settlement") or True,
               children=(child,))
    assert order == ["daemon_request", "worker_request", "daemon_settlement"]


def test_panic_requests_the_held_restart_successor_in_its_request_phase(monkeypatch, tmp_path):
    """A successor this generation spawned is stopped by Panic, never waited for or left serving."""
    from ouroboros import platform_layer, server_control

    successor = SimpleNamespace(pid=4242)
    monkeypatch.setattr(server_control, "_restart_successors", [successor])
    monkeypatch.setattr(server_control, "_restart_stop_requested", False)
    monkeypatch.setattr(platform_layer, "request_process_tree_kill",
                        lambda proc: {"pid": proc.pid, "requested": True, "scope": "process"})
    diagnostics = []
    _run_panic(monkeypatch, tmp_path, daemon_stop=lambda: True, diagnostics=diagnostics)
    assert diagnostics[0]["requests"]["restart-successor"] == [{"pid": 4242, "requested": True, "scope": "process"}]
    assert server_control._restart_stop_requested is True  # a spawn still publishing meets this intent


@pytest.mark.parametrize("module,requests,settlements", [
    ("supervisor.workers", set(), set()),  # the server's own door loaded it before the stop, and lived on
    ("ouroboros.storage", set(), set()),
    ("ouroboros.claudexor_daemon", set(), {"daemon"}),  # the ledger still names the engine, and it is asked
    ("ouroboros.launch_custody", {"kept-services"}, set()),
    ("ouroboros.process_scope", {"scope-census"}, set()),
    ("ouroboros.remote_stops", {"remote-engines"}, {"remote-engines"}),
    ("ouroboros.workspace_executor", set(), {"executors"}),
    ("ouroboros.peer_ssh", set(), {"peer-ssh"}),
])
def test_a_broken_module_costs_only_its_own_stop(monkeypatch, tmp_path, module, requests, settlements):
    """A self-edit can leave a module that no longer imports: Panic still asks every other owner and exits."""
    import sys

    asked, diagnostics = [], []
    child = SimpleNamespace(pid=123)

    def configure():
        monkeypatch.setattr("ouroboros.server_control.stop_restart_successor", lambda: asked.append("successor") or [])
        monkeypatch.setattr("ouroboros.platform_layer.request_process_tree_kill",
                            lambda held: asked.append(held.pid) or {"requested": True})
        monkeypatch.setitem(sys.modules, module, None)

    _run_panic(monkeypatch, tmp_path, daemon_stop=lambda: True, diagnostics=diagnostics, children=(child,),
               configure=configure)
    broken = [{name for name, value in phase.items()  # what each attempt came to, once its thread ended
               if isinstance(value, dict) and "halted; None in sys.modules" in str(value.get("error"))}
              for phase in diagnostics[0]["final"]]
    assert broken == [requests, settlements]
    assert asked.count(123) == 1 and "successor" in asked
    assert "executor" not in diagnostics[0]["requests"], "the stop itself went to its end"
    assert (tmp_path / "state/panic_stop.flag").exists()


def test_a_reader_of_records_that_never_loads_holds_the_exit_for_its_bound_alone(monkeypatch, tmp_path):
    import sys
    import time

    from ouroboros import server_control

    release, said = threading.Event(), []

    def configure():
        monkeypatch.setattr(server_control, "_PANIC_LOAD_SEC", 0.5)
        monkeypatch.delitem(sys.modules, "ouroboros.launch_custody", raising=False)
        monkeypatch.setattr(server_control, "_kept_services_panic_step", lambda _root: release.wait(60) and [])

    def record(row):  # just before the exit: the reader is still out, and only the test lets it go
        said.append((time.monotonic(), row["requests"]))
        release.set()

    began = time.monotonic()
    _run_panic(monkeypatch, tmp_path, daemon_stop=lambda: True, diagnostics=SimpleNamespace(append=record), configure=configure)
    (reached, requests), = said
    assert 0.5 <= reached - began < 30, "the bound holds the exit, and nothing longer does"
    assert requests["kept-services"] == "unfinished"


@pytest.mark.parametrize("started", [True, False], ids=["thread", "inline"])
def test_an_accepted_panic_exits_even_where_its_stop_cannot_start(monkeypatch, tmp_path, started):
    """Whatever stands between the acceptance and the stop, the process ends: every other exit already yields to it."""
    from ouroboros import config, server_control

    exits, left = [], threading.Event()
    start = threading.Thread.start

    def refuse(thread):
        if thread.name == "panic-ingress":
            raise RuntimeError("fixture: no thread")
        return start(thread)

    def broken():
        raise ImportError("fixture: a module this body edited")

    monkeypatch.setattr(server_control, "_restart_stop_requested", False)
    monkeypatch.setattr(server_control.os, "_exit", lambda code: (exits.append(code), left.set()))
    monkeypatch.setattr("ouroboros.panic_source.record_source", lambda *_a, **_kw: exits.append("evidence"))
    if not started:
        monkeypatch.setattr(threading.Thread, "start", refuse)
    assert server_control.PanicIngress(broken, tmp_path).request("/panic") is True
    assert left.wait(10) and exits.count(config.PANIC_EXIT_CODE) == 1
    assert started or exits == [config.PANIC_EXIT_CODE], "where no thread starts, nothing stands before the stop"
    assert (tmp_path / "state/panic_stop.flag").read_bytes() == b"panic", "the next start must not resume the work"


def test_a_start_still_on_its_way_meets_a_panic_that_found_no_owner(monkeypatch, tmp_path):
    """Panic in the first seconds of a boot: no manager exists yet to ask, and its start is still being prepared."""
    from ouroboros import claudexor_daemon, local_model, platform_layer, server_control
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    asked = []
    monkeypatch.setattr(platform_layer, "request_process_tree_kill", lambda proc: asked.append(proc.pid) or {"requested": True})
    engine, model = claudexor_daemon.OwnedClaudexorDaemon(), local_model.LocalModelManager()
    engine._check_start_generation(engine._generation)
    monkeypatch.setattr(server_control, "_restart_stop_requested", True)
    with pytest.raises(ClaudexorUnavailable, match="cancelled"):
        engine._check_start_generation(engine._generation)
    engine._publish_child(SimpleNamespace(pid=71), None)  # its spawn was already past that check
    assert not model.claim_launch(), "neither its probe nor its download starts"
    for late in (lambda: model.start_server(str(tmp_path / "model.gguf")), model.install_runtime):
        with pytest.raises(RuntimeError, match="cancelled by Panic"):
            late()
    assert asked == [71] and server_control._DAEMON_PURPOSE == claudexor_daemon.CUSTODY_PURPOSE


def test_a_command_behind_a_panic_that_found_no_table_to_ask_starts_nothing(monkeypatch):
    """The boot goes on beside the stop for its last seconds and loads the table then: its next git or pip would outlive
    this process. One started as Panic came is ended by its own starter."""
    from ouroboros import server_control
    from ouroboros.tools import shell_process

    child, ended = object(), []
    monkeypatch.setattr(shell_process, "_kill_process_group", lambda proc, **_kw: ended.append(proc) or True)
    with shell_process.tracked_start() as publish:
        monkeypatch.setattr(server_control, "_restart_stop_requested", True)
        publish(child)
    shell_process._active_subprocesses.discard(child)
    assert ended == [child]
    with pytest.raises(shell_process.CommandAdmissionClosed, match="Emergency Stop"):
        with shell_process.tracked_start():
            pass


def _panic_in_a_fresh_process(tmp_path, before=""):
    """The real executor in a process that loaded only what ``before`` does: ``(what before printed, modules, requests,
    settlements)`` as its exit log was given them."""
    import json
    import pathlib
    import subprocess
    import sys

    script = f"""
import json, pathlib, subprocess, sys
from ouroboros import server_control
server_control._PANIC_LOAD_SEC = 60  # whatever this machine's load
{before}
class Log:
    def critical(self, _message, requests, settlements, *_rest):
        pathlib.Path(sys.argv[2]).write_text(json.dumps([sorted(sys.modules), requests, settlements], default=str), encoding="utf-8")
server_control.execute_panic_stop(None, data_dir=pathlib.Path(sys.argv[1]), panic_exit_code=99, log=Log())
"""
    data, said = tmp_path / "data", tmp_path / "said.json"
    (data / "state").mkdir(parents=True)
    done = subprocess.run([sys.executable, "-c", script, str(data), str(said)], timeout=120, capture_output=True, text=True,
                          cwd=pathlib.Path(__file__).resolve().parents[1], env={**os.environ, "OUROBOROS_DATA_DIR": str(data)})
    assert done.returncode == 99, done.stderr
    return (done.stdout, *json.loads(said.read_text(encoding="utf-8")))


def test_a_command_this_process_started_ends_with_it_though_no_tool_was_loaded(tmp_path):
    """The server's own git, pip and remote checks load the command table alone, never the tool module that shares it."""
    from ouroboros import platform_layer

    pid = 0
    try:
        started, modules, requests, _settlements = _panic_in_a_fresh_process(tmp_path, """
from ouroboros.tools import shell_process
with shell_process.tracked_start() as publish:
    child = publish(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], stdout=subprocess.DEVNULL,
                                     start_new_session=True))
print(child.pid, flush=True)
""")
        pid = int(started)
        assert "ouroboros.tools.shell" not in modules, "this process loads what the case is about not loading"
        assert [row["requested"] for row in requests["commands"]] == [True]
        ends = threading.Event()
        assert any(not platform_layer.pid_is_alive(pid) or ends.wait(0.1) for _ in range(100))
    finally:
        if pid and platform_layer.pid_is_alive(pid):
            platform_layer.force_kill_pid(pid)


def test_a_cold_launcher_loads_only_what_its_records_need(tmp_path):
    """The tray's Panic runs this executor in the launcher. Loading the server's modules there took longer than the
    stop: an owner this process never loaded holds nothing, so only the readers of the installation's records load."""
    _printed, modules, requests, settlements = _panic_in_a_fresh_process(tmp_path)
    # Two owners read their records through one module: the second waits for it too.
    assert "unfinished" not in [settlements[name] for name in ("executors", "services", "peer-ssh")]
    assert {"retained-daemon", "kept-services", "scope-census"} <= set(requests)
    assert not {"supervisor.workers", "ouroboros.storage", "ouroboros.storage_free", "ouroboros.maintenance",
                "ouroboros.startup_historical_audit", "ouroboros.gateway.history_reader", "ouroboros.tools.shell_process",
                "ouroboros.tools.services", "ouroboros.local_model"} & set(modules)


@pytest.mark.parametrize("fault", ["request-thread", "bounded-all", "history-reader", "input-thread"])
def test_accepted_panic_completes_despite_early_failure(monkeypatch, tmp_path, fault):
    """An accepted Panic keeps termination, independent requests and bounded writes.

    The failed ingress races Quit and the restart watcher before the real executor;
    OS stops are test-owned doubles, while the flag write and completion path are real.
    """
    from ouroboros import server_control
    from ouroboros.gateway import history_reader
    from ouroboros.maintenance import child as packer
    from ouroboros.startup_historical_audit import audit
    from ouroboros.storage import count as storage_count
    from ouroboros.storage_free import free as storage_free

    calls, diagnostics = [], []
    child = SimpleNamespace(pid=123)
    real_start, real_thread = threading.Thread.start, threading.Thread
    failed_writes, created_threads = [], []

    def fail(*_args, **_kwargs):
        raise RuntimeError("injected " + fault)

    def racing_exits():
        assert server_control._restart_stop_requested
        with monkeypatch.context() as patch:
            for exit_fn, code, name in ((server_control.exit_after_restart, 42, "watcher-parked"),
                                        (server_control.exit_after_shutdown, 0, "quit-parked")):
                patch.setattr(threading, "Event", lambda: SimpleNamespace(wait=lambda: calls.append(name)))
                exit_fn(code)
        fail()

    def start(thread):
        if thread.name == "panic-ingress" and fault == "ingress-start":
            racing_exits()
        if thread.name == "panic-bounded-write" and (fault == "bounded-all" or
                                                     fault == "bounded-first" and not failed_writes):
            failed_writes.append(thread.name)
            fail()
        if thread.name == "panic-input" and fault == "input-thread":  # every attempt, the exit's again included
            failed_writes.append(thread.name)
            fail()
        return real_start(thread)

    def thread(*args, **kwargs):
        created_threads.append(kwargs.get("name"))
        if kwargs.get("name") == "panic-ingress" and fault == "ingress-construction":
            racing_exits()
        if kwargs.get("name") == "panic-commands" and fault == "request-thread":
            fail()
        return real_thread(*args, **kwargs)

    def configure():
        monkeypatch.setattr(server_control, "_restart_stop_requested", False)
        monkeypatch.setattr(server_control, "stop_restart_successor", lambda: calls.append("successor") or [])
        monkeypatch.setattr("ouroboros.platform_layer.request_process_tree_kill",
                            lambda _held: calls.append("child") or {"requested": True})
        monkeypatch.setattr(server_control, "_persist_panic_controls", lambda _: calls.append("controls"))
        monkeypatch.setattr(threading.Thread, "start", start)
        monkeypatch.setattr(threading, "Thread", thread)
        monkeypatch.setattr(history_reader, "reader", SimpleNamespace(
            stop=fail if fault == "history-reader" else lambda: calls.append("history-stop")))
        if fault == "audit":
            monkeypatch.setattr(audit, "stop", fail)
        else:
            monkeypatch.setattr(audit, "stop", lambda: calls.append("audit-stop"))
        monkeypatch.setattr(packer, "stop", fail if fault == "packer" else lambda: calls.append("packer-stop"))
        monkeypatch.setattr(storage_count, "stop", fail if fault == "storage" else lambda: calls.append("storage-stop"))
        monkeypatch.setattr(storage_free, "stop", fail if fault == "free" else lambda: calls.append("free-stop"))
        if fault == "model":
            monkeypatch.setattr("ouroboros.local_model.get_manager", fail)
        elif fault == "daemon":
            monkeypatch.setattr("ouroboros.claudexor_daemon.get_owned_daemon", fail)
        elif fault == "diagnostic":
            monkeypatch.setattr(logging.Logger, "critical", fail)

    _run_panic(monkeypatch, tmp_path, daemon_stop=lambda: True, diagnostics=diagnostics,
               children=(child,), configure=configure, ingress=fault.startswith("ingress-"))
    assert server_control._restart_stop_requested is True
    assert not {"panic-startup-audit", "panic-maintenance", "panic-storage-count", "panic-storage-free"} & set(created_threads)
    # The native stops run synchronously first; one failing never skips the others.
    first = 2 if fault.startswith("ingress-") else 0
    head = [name for name, broken in (("history-stop", fault == "history-reader"),
                                      ("audit-stop", fault == "audit"), ("packer-stop", fault == "packer"),
                                      ("storage-stop", fault == "storage"), ("free-stop", fault == "free"))
            if not broken]
    assert calls[first:first + len(head)] == head
    assert "successor" in calls and "child" in calls
    if fault != "bounded-all":
        assert calls.index("child") < calls.index("controls")
    # The input is saved on its own "panic-input" thread, never a bounded write (#5015); without that thread
    # there is no input, and the stop still completes.
    assert (tmp_path / "state/panic_stop.flag").exists() == (fault != "input-thread")
    assert ("controls" in calls) == (fault != "bounded-all")
    if fault.startswith("ingress-"):
        assert calls[:2] == ["watcher-parked", "quit-parked"]
    if fault != "bounded-all":
        assert diagnostics[0]["flag_written"] is (fault != "input-thread")
        assert diagnostics[0]["controls_written"] is (fault != "bounded-first")
        assert set(diagnostics[0]["requests"]) == {
            "local-model", "daemon", "commands", "executors", "services", "companions",
            "restart-successor", "scope-census", "child-123", "startup-audit", "maintenance", "storage-count",
            "storage-free", "kept-services", "room-history-reader", "remote-engines", "peer-ssh",
        }
        # The installation-scope census is one more independent request; this root planted no marker.
        assert diagnostics[0]["requests"]["scope-census"] == {"requested": False, "reason": "no installation marker planted"}
    if fault in {"audit", "packer", "storage", "free", "model", "daemon", "request-thread", "history-reader"}:
        owner = {"audit": "startup-audit", "packer": "maintenance", "storage": "storage-count", "free": "storage-free",
                 "model": "local-model", "daemon": "daemon", "request-thread": "commands",
                 "history-reader": "room-history-reader"}[fault]
        assert diagnostics[0]["requests"][owner]["requested"] is False
        assert "injected " + fault in diagnostics[0]["requests"][owner]["error"]


@pytest.mark.parametrize("failure", ["stalled", "raises"])
def test_indexed_stop_never_holds_panic_exit(monkeypatch, tmp_path, failure):
    """An indexed stop is independent of the hard exit, just like other owners."""
    release = threading.Event()
    expired = threading.Event()
    diagnostics = []

    def indexed(_root):
        if failure == "raises":
            raise OSError("index unreadable")
        if not release.wait(10):
            expired.set()
        return {"state": "completed"}

    def report_exit(code):
        # Release only at the hard exit, after its diagnostic captured the unfinished request.
        release.set()
        raise _ExitCalled(code)

    def configure():
        monkeypatch.setattr("ouroboros.launch_custody.panic_stop_kept", indexed)
        monkeypatch.setattr("ouroboros.server_control.os._exit", report_exit)

    try:
        _run_panic(monkeypatch, tmp_path, daemon_stop=lambda: True,
                   diagnostics=diagnostics, configure=configure)
        request = diagnostics[0]["requests"]["kept-services"]
        if failure == "raises":
            assert request["requested"] is False and "index unreadable" in request["error"]
        else:
            assert release.is_set() and not expired.is_set()
            assert request == "unfinished", "Panic must report the blocked request before releasing it"
    finally:
        release.set()
