"""The installation daemon survives worker teardown and generation sweeps; Panic ends it.

A task worker may be the process that first needs the shared Claudexor daemon, so the
daemon is a PID-tree descendant of that worker while its process group, custody row and
paid runs belong to the installation. Every worker tree-kill therefore spares the
ledger's live ``daemon``-scope roots, both server sweeps keep the purpose's legacy
session rows, and the explicit stop signals only a root whose recorded identity was
measured live — never a name, a port, or a row the reaper merely could not measure.
"""

import json
import os
import pathlib
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from ouroboros import claudexor_daemon, process_custody
from ouroboros.platform_layer import pid_is_alive

_POSIX = pytest.mark.skipif(os.name == "nt", reason="POSIX process groups; Windows Job Objects")

_DAEMON = """
import http.server, json, socketserver
class LoopbackHTTPServer(http.server.HTTPServer):
    def server_bind(self):
        # Numeric loopback fixture: no hostname semantics, skip HTTPServer's reverse DNS.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_args): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'work-survives')
    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length', '0')))
        if self.headers.get('Authorization') != 'Bearer fixture-token':
            self.send_response(401); self.end_headers(); return
        self.send_response(200); self.end_headers()
        self.wfile.write(json.dumps({'compatible': True, 'protocolMajor': 3,
            'engine': {'version': '3.9.8', 'sha': 'a' * 40}}).encode())
server = LoopbackHTTPServer(('127.0.0.1', 0), Handler)
print(server.server_port, flush=True)
server.serve_forever()
"""
_WORKER = """
import json, pathlib, subprocess, sys, time
from ouroboros.process_custody import spawn_supervised
proc = spawn_supervised([sys.executable, '-u', '-c', sys.argv[2]],
    drive_root=pathlib.Path(sys.argv[1]), purpose=sys.argv[3], scope='daemon',
    stdout=subprocess.PIPE, text=True)
print(json.dumps({'pid': proc.pid, 'port': int(proc.stdout.readline())}), flush=True)
time.sleep(60)
"""


def _echoes(port: int) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/alive", timeout=1) as response:
            return response.read() == b"work-survives"
    except OSError:
        return False


def _wait_gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not pid_is_alive(pid) or process_custody.pid_is_zombie(pid):
            return True
        time.sleep(0.05)
    return False


def _supervisor_rows(root: pathlib.Path, kind: str) -> list:
    path = root / "logs" / "supervisor.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [row for row in rows if row.get("type") == kind]


def test_daemon_fixture_serves_without_reverse_dns():
    """The fixture daemon binds a numeric loopback address, so it must start and answer
    while ``socket.getfqdn`` raises: that lookup costs about 35 s per bind on macOS CI."""
    refuse = ("import socket\n"
              "def _refuse(*_a): raise RuntimeError('fixture performed reverse DNS')\n"
              "socket.getfqdn = _refuse\n")
    proc = subprocess.Popen([sys.executable, "-u", "-c", refuse + _DAEMON],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        line = proc.stdout.readline()
        assert line.strip().isdigit(), proc.communicate(timeout=5)
        assert _echoes(int(line))
    finally:
        proc.kill()
        proc.wait(timeout=5)
        proc.stdout.close()
        proc.stderr.close()


@pytest.fixture
def worker_with_daemon(tmp_path, monkeypatch):
    """A real dummy worker that spawned a real echo daemon into ``tmp_path``'s ledger.

    Never Claudexor itself: the contract under test is process lifetime, and a socket
    echo AFTER each teardown is the proof that work continued, not merely that a pid
    existed. Both processes are torn down by exact handle in teardown.
    """
    import ouroboros.config as config_mod
    from ouroboros.platform_layer import kill_pid_tree, subprocess_new_group_kwargs
    from supervisor import queue as q

    monkeypatch.setattr(config_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(q, "DRIVE_ROOT", tmp_path)
    worker = subprocess.Popen(
        [sys.executable, "-u", "-c", _WORKER, str(tmp_path), _DAEMON, claudexor_daemon.CUSTODY_PURPOSE],
        stdout=subprocess.PIPE, text=True, **subprocess_new_group_kwargs(),
    )
    daemon = json.loads(worker.stdout.readline())
    assert _echoes(daemon["port"])
    claudexor_daemon._write_ownership_marker()
    descriptor = claudexor_daemon.owned_descriptor_path()
    descriptor.parent.mkdir(parents=True, exist_ok=True)
    token = descriptor.parent / "token"
    token.write_text("fixture-token")
    descriptor.write_text(json.dumps({"host": "127.0.0.1", "port": daemon["port"], "tokenPath": str(token)}))
    try:
        yield worker, daemon
    finally:
        if worker.poll() is None:
            kill_pid_tree(worker.pid)
        worker.wait(timeout=5)
        worker.stdout.close()
        if pid_is_alive(daemon["pid"]):
            kill_pid_tree(daemon["pid"])


def _as_pool_process(worker):
    """The one question a POSIX worker kill asks of a pool's own Process, answered by this test's Popen."""
    return SimpleNamespace(is_alive=lambda: worker.poll() is None)


@_POSIX
def test_worker_tree_kill_spares_the_daemon_and_a_new_manager_stops_it(tmp_path, monkeypatch, worker_with_daemon):
    from supervisor.worker_pool_lifecycle import kill_worker_tree

    worker, daemon = worker_with_daemon
    assert process_custody.live_daemon_root_pids(tmp_path) == {daemon["pid"]}
    # A generation change: the sweep keeps it, then the REAL shared worker tree-kill.
    monkeypatch.setattr(process_custody, "_SESSION_ID", "next-server-generation")
    assert process_custody.reap_orphaned_processes(
        tmp_path, retained_purposes={claudexor_daemon.CUSTODY_PURPOSE}) == []
    kill_worker_tree(worker.pid, proc=_as_pool_process(worker))
    worker.wait(timeout=5)
    assert _echoes(daemon["port"]), "the daemon's work must survive its spawning worker"
    assert [entry["pid"] for entry in process_custody._read_ledger(tmp_path)] == [daemon["pid"]]

    # Panic's stop from a NEW manager that never spawned anything: identity is the ledger.
    manager = claudexor_daemon.OwnedClaudexorDaemon()
    assert manager._proc is None
    assert manager.stop() is True
    assert _wait_gone(daemon["pid"]), "a confirmed own daemon root dies on the explicit stop"
    assert not _echoes(daemon["port"])
    assert process_custody._read_ledger(tmp_path) == []
    rows = _supervisor_rows(tmp_path, "process_stopped")
    assert [(r["pid"], r["purpose"], r["scope"], r["reason"]) for r in rows] == [
        (daemon["pid"], claudexor_daemon.CUSTODY_PURPOSE, "daemon", "owner_stop"),
    ]
    assert manager.stop() is False, "nothing left to stop"


@_POSIX
def test_cancel_and_timeout_kill_spares_the_daemon_beside_kept_services(tmp_path, monkeypatch, worker_with_daemon):
    from supervisor.worker_pool_lifecycle import kill_worker_tree

    worker, daemon = worker_with_daemon
    kill_worker_tree(worker.pid, proc=_as_pool_process(worker), keep_services=True)
    worker.wait(timeout=5)
    assert _echoes(daemon["port"])


@_POSIX
def test_stop_and_sparing_refuse_a_row_whose_live_identity_does_not_match(tmp_path, monkeypatch):
    """A live pid under a daemon row is not a daemon: the recorded birth must be this process's."""
    import ouroboros.config as config_mod
    from ouroboros.platform_layer import subprocess_new_group_kwargs

    monkeypatch.setattr(config_mod, "DATA_DIR", tmp_path)
    stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                **subprocess_new_group_kwargs())
    try:
        entry = process_custody.record_process(
            tmp_path, pid=stranger.pid, cmd=["sleep"], purpose=claudexor_daemon.CUSTODY_PURPOSE,
            scope="daemon",
        )
        entry["fingerprint"] = {**process_custody.process_fingerprint(os.getpid()), "cmd_sha256": "0" * 64}
        process_custody._rewrite_ledger(tmp_path, [entry])
        assert process_custody.live_daemon_root_pids(tmp_path) == set()
        assert process_custody.stop_ledgered_processes(
            tmp_path, {claudexor_daemon.CUSTODY_PURPOSE}) == []
        assert claudexor_daemon.OwnedClaudexorDaemon().stop() is False
        assert stranger.poll() is None, "a mismatching row never authorizes a signal"
        assert len(process_custody._read_ledger(tmp_path)) == 1, "left for the reaper to judge"
        assert _supervisor_rows(tmp_path, "process_stopped") == []
    finally:
        stranger.kill()
        stranger.wait(timeout=5)


@_POSIX
def test_stop_needs_measured_identity_and_an_owned_home(tmp_path, monkeypatch):
    """The reaper's permissive keep is never stop authority, and a foreign home stops nothing."""
    import ouroboros.config as config_mod
    from ouroboros.platform_layer import subprocess_new_group_kwargs

    monkeypatch.setattr(config_mod, "DATA_DIR", tmp_path)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            **subprocess_new_group_kwargs())
    try:
        process_custody.record_process(
            tmp_path, pid=proc.pid, cmd=["sleep"], purpose=claudexor_daemon.CUSTODY_PURPOSE,
            scope="session",  # a legacy row is ours too
        )
        # Unmeasurable start time: `_fingerprint_matches` keeps the row (the sweep's safe
        # direction), the teardown still spares it, but the explicit stop refuses.
        monkeypatch.setattr(process_custody, "process_start_time", lambda _pid: "")
        assert process_custody._fingerprint_matches(process_custody._read_ledger(tmp_path)[0])
        assert process_custody.stop_ledgered_processes(
            tmp_path, {claudexor_daemon.CUSTODY_PURPOSE}) == []
        assert proc.poll() is None
        monkeypatch.undo()
        monkeypatch.setattr(config_mod, "DATA_DIR", tmp_path)

        # Measured identity under a FOREIGN home: refused before the ledger is read.
        marker = claudexor_daemon.ownership_marker_path()
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"owner": "ouroboros", "data_dir": str(tmp_path / "elsewhere")}))
        assert claudexor_daemon.verify_owned_home()
        assert claudexor_daemon.OwnedClaudexorDaemon().stop() is False
        assert proc.poll() is None
        marker.unlink()

        # Missing marker is not stop authority, although first provisioning remains allowed.
        assert claudexor_daemon.verify_owned_home() == ""
        assert claudexor_daemon.OwnedClaudexorDaemon().stop() is False
        claudexor_daemon._write_ownership_marker()
        monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "_classify_liveness", lambda *_a, **_kw: (object(), "running", ""))
        # This unit case supplies authenticated endpoint evidence; the HTTP fixture above
        # exercises the actual descriptor/token/handshake path before a real process stop.
        assert claudexor_daemon.OwnedClaudexorDaemon().stop() is True
        assert _wait_gone(proc.pid)
        assert [r["scope"] for r in _supervisor_rows(tmp_path, "process_stopped")] == ["session"]
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)


def test_retained_daemon_pids_is_best_effort(monkeypatch):
    from supervisor import queue as q

    monkeypatch.setattr(process_custody, "live_daemon_root_pids", lambda _root, **_kw: (_ for _ in ()).throw(OSError("x")))
    assert q._retained_daemon_pids() == set()


def _function_source(module_path: pathlib.Path, name: str) -> str:
    """The exact source of one module-level function by AST (decorators such as the
    lifecycle serializer hide the body from ``inspect.getsource``)."""
    import ast

    text = module_path.read_text(encoding="utf-8")
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node) or ""
    raise AssertionError(f"{name} not found in {module_path.name}")


@pytest.mark.parametrize("windows", [False, True])
def test_a_pool_teardown_signals_no_number_of_a_dead_worker(monkeypatch, windows):
    """A slot parked after failed starts keeps the number of a worker long dead: on macOS and Linux a stranger may bear
    it by the time of a restart. On Windows the number stays that worker's, and leads to the processes it left."""
    from supervisor import worker_process, workers

    ended = []
    monkeypatch.setattr(workers, "IS_WINDOWS", windows)
    monkeypatch.setattr(workers, "kill_worker_tree", lambda pid, **_kw: ended.append(pid))
    monkeypatch.setattr(workers, "_kill_survivors", lambda _doomed: None)
    monkeypatch.setattr(worker_process, "close_worker_stop_channel", lambda _proc: None)
    workers._tear_down_slots([
        SimpleNamespace(proc=SimpleNamespace(pid=pid, is_alive=lambda alive=alive: alive, join=lambda timeout: None))
        for pid, alive in ((4001, False), (4002, True))])
    assert ended == ([4001, 4002] if windows else [4002])


@pytest.mark.parametrize("windows", [False, True])
@pytest.mark.parametrize("state", ["alive", "ended", "unknown", "no process"])
def test_the_worker_kill_itself_signals_no_number_of_an_ended_worker(monkeypatch, state, windows):
    """For every caller, also one that did not ask first. Windows ends through the handle, which keeps the number."""
    from ouroboros import platform_layer
    from supervisor import queue, worker_pool_lifecycle

    def is_alive():
        if state == "unknown":
            raise ValueError("process object is closed")
        return state == "alive"

    proc = None if state == "no process" else SimpleNamespace(pid=4001, is_alive=is_alive)
    asked = []
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", windows)
    monkeypatch.setattr(queue, "_retained_daemon_pids", lambda: {4002})
    monkeypatch.setattr(platform_layer, "process_start_time", lambda _pid: "its birth")
    monkeypatch.setattr(platform_layer, "kill_pid_tree",
                        lambda pid, *, exclude_pids, birth, **_how: asked.append((pid, exclude_pids, birth)))
    monkeypatch.setattr(platform_layer, "windows_end_tree",
                        lambda pid, _born, spared, *, force, own: asked.append((pid, spared, own)) or True)

    def kill():
        return worker_pool_lifecycle.kill_worker_tree(4001, proc=proc, force=True)

    if windows:
        assert kill() is True and asked == [(4001, {4002}, proc)]
    elif state == "unknown":
        with pytest.raises(ValueError, match="closed"):
            kill()
        assert asked == []
    else:
        assert kill() is None and asked == ([(4001, {4002}, "its birth")] if state == "alive" else [])


@pytest.mark.parametrize("force", [True, False])
@pytest.mark.parametrize("runs", [True, False, None])
def test_the_worker_kill_asks_a_held_child_itself_and_never_an_unproven_number(monkeypatch, caplog, runs, force):
    """``is_alive`` says yes each time: no forkserver has told of an end. ``runs`` None: nothing proves whose the number
    is. A stop that forces then leaves the asking to the worker's own ``kill``, which says what it could not do; an
    update, which must not lose the proof, asks nobody. Either way that worker stays on record. The birth that the tree
    is asked by comes from the launch: nobody looks at the number for it."""
    from ouroboros import platform_layer
    from ouroboros.platform_process_target import HeldChild
    from supervisor import queue, worker_pool_lifecycle

    asked, refused = [], []

    def kill():
        refused.append(4001)
        raise OSError("it was only asked, on its channel, to end")

    popen = type("Popen", (HeldChild,), {"runs": lambda _self: runs, "began": 0 if runs is None else 4242})()
    proc = SimpleNamespace(pid=4001, exitcode=None, is_alive=lambda: True, _popen=popen, kill=kill)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    monkeypatch.setattr(queue, "_retained_daemon_pids", lambda: {4002})
    monkeypatch.setattr(platform_layer, "process_start_time", lambda pid: pytest.fail(f"{pid} was looked at"))
    monkeypatch.setattr(platform_layer, "_proc_boot_id", lambda: "the-boot")
    monkeypatch.setattr(platform_layer, "kill_pid_tree", lambda pid, *, exclude_pids, birth, left, force, child: (
        asked.append((pid, exclude_pids, birth, force, child)) or True))

    answer = worker_pool_lifecycle.kill_worker_tree(4001, proc=proc, force=force)

    assert asked == ([(4001, {4002}, "4242.the-boot", force, popen)] if runs else [])
    assert answer is (False if runs is None else None) and refused == ([4001] if runs is None and force else [])
    assert worker_pool_lifecycle._LEFT_RUNNING == ({4001: {4001: ""}} if runs is None else {})
    warnings = [record for record in caplog.records if record.args == (4001,) and record.levelname == "WARNING"]
    assert len(warnings) == int(runs is None)
    if warnings:
        assert bool(warnings[0].exc_info) is bool(refused)


def test_every_supervisor_worker_tree_kill_is_the_shared_one():
    """The chokepoint: no supervisor path reaches ``kill_pid_tree`` except the one owner."""
    root = pathlib.Path(__file__).resolve().parent.parent
    direct = {
        path.name for path in (root / "supervisor").glob("*.py")
        if re.search(r"\bkill_pid_tree\(", path.read_text(encoding="utf-8"))
    }
    assert direct == {"worker_pool_lifecycle.py"}
    for module, name, keep in (
        ("workers", "_tear_down_slots", False),  # kill_workers' teardown of the doomed slots
        ("worker_pool_lifecycle", "_kill_survivors", False),
        ("worker_pool_lifecycle", "kill_workers_for_update", False),
        ("worker_pool_lifecycle", "_replace_unready_slot", False),
        ("worker_pool_lifecycle", "_spawn_worker_slot", False),
        ("worker_pool_lifecycle", "reap_idle_worker", True),  # quiescent idle retirement
        ("task_reaper", "_kill_and_confirm_worker_dead", True),
        ("task_lifecycle", "_finish_captured_running", True),
    ):
        source = _function_source(root / "supervisor" / f"{module}.py", name)
        assert "kill_worker_tree(" in source, name
        assert ("keep_services=True" in source) is keep, name
    respawn = _function_source(root / "supervisor" / "worker_pool_lifecycle.py", "respawn_worker")
    assert 'return _spawn_worker_slot(wid, old, ready_attempt=ready_attempt, lane=getattr(old, "lane", LANE_PROJECT))' in respawn


def test_retained_purpose_never_rescues_a_stale_identity(tmp_path, monkeypatch):
    row = {"pid": 123, "purpose": claudexor_daemon.CUSTODY_PURPOSE, "scope": "session",
           "session_id": "old-generation"}
    assert process_custody.append_jsonl(process_custody.ledger_path(tmp_path), row)
    monkeypatch.setattr(process_custody, "_fingerprint_matches", lambda _: False)
    kept = []
    monkeypatch.setattr(process_custody, "_rewrite_ledger", lambda _, entries, **_kw: kept.extend(entries))
    assert process_custody.reap_orphaned_processes(
        tmp_path, retained_purposes={claudexor_daemon.CUSTODY_PURPOSE}) == []
    assert kept == []


@pytest.mark.parametrize("surface", ["startup", "periodic"])
def test_both_server_sweeps_preserve_legacy_daemon_records(tmp_path, monkeypatch, surface):
    from ouroboros import server_maintenance

    import threading
    from types import SimpleNamespace

    calls, threads = [], []
    monkeypatch.setattr(server_maintenance, "DATA_DIR", tmp_path)
    # Not this fixture's duty: the real child's own thread would outlive the test (it has its own tests).
    monkeypatch.setattr(server_maintenance, "_tick_maintenance_child", lambda: None)
    monkeypatch.setattr(server_maintenance, "_reconcile_delegated_runs", lambda *a, **kw: None)
    monkeypatch.setattr(server_maintenance, "_cursor_refresh_settled_terminals", lambda *a, **kw: None)
    monkeypatch.setattr(server_maintenance, "_LAST_CANCEL_INTENT_SWEEP", [time.time()])
    monkeypatch.setattr(server_maintenance, "_LAST_COPY_RETIREMENT", dict.fromkeys(server_maintenance._LAST_COPY_RETIREMENT, float("inf")))
    monkeypatch.setattr(process_custody, "reap_orphaned_processes", lambda root, **kw: calls.append((root, kw)) or [])
    monkeypatch.setattr("ouroboros.delegate_terminal.backfill_terminal_reconciliations", lambda _: [])
    monkeypatch.setattr("supervisor.terminal_delivery.replay_pending_deliveries", lambda _: None)
    monkeypatch.setattr("ouroboros.delegate_state_sweep.sweep_settled_delegate_state", lambda _: {})
    monkeypatch.setattr("ouroboros.model_send_seal.reconcile_model_send_seals", lambda _: {})
    if surface == "startup":
        server_maintenance._startup_custody_sweep()
    else:
        # The 600 s block rides its own daemon thread now (INV-B); join it.
        def tracked(**kwargs):
            thread = threading.Thread(**kwargs)
            threads.append(thread)
            return thread

        monkeypatch.setattr(server_maintenance, "threading", SimpleNamespace(Thread=tracked))
        server_maintenance._periodic_supervisor_maintenance([0], [time.time()])
        for thread in threads:
            thread.join(5)
    assert len(calls) == 1
    assert calls[0][0] == tmp_path
    assert calls[0][1]["retained_purposes"] == {claudexor_daemon.CUSTODY_PURPOSE}


@_POSIX
@pytest.mark.parametrize("evidence", ["missing_marker", "malformed_marker", "foreign_token"])
def test_attached_stop_requires_marker_and_authenticated_endpoint(worker_with_daemon, evidence):
    worker, child = worker_with_daemon
    marker = claudexor_daemon.ownership_marker_path()
    if evidence == "missing_marker":
        marker.unlink()
    elif evidence == "malformed_marker":
        marker.write_text("{broken")
    else:
        token = claudexor_daemon.owned_descriptor_path().parent / "token"
        token.write_text("wrong-fixture-token")
    manager = claudexor_daemon.OwnedClaudexorDaemon()
    assert manager.stop() is False
    assert _echoes(child["port"])
    assert worker.poll() is None


@_POSIX
def test_worker_teardown_retains_a_legacy_session_daemon(tmp_path, worker_with_daemon):
    from supervisor.worker_pool_lifecycle import kill_worker_tree
    worker, child = worker_with_daemon
    # Replay the historical daemon producer's scope on the same exact process.
    entries = process_custody._read_ledger(tmp_path)
    entries[0]["scope"] = "session"
    process_custody._rewrite_ledger(tmp_path, entries)
    kill_worker_tree(worker.pid, proc=_as_pool_process(worker))
    worker.wait(timeout=5)
    assert _echoes(child["port"])
    assert claudexor_daemon.OwnedClaudexorDaemon().stop() is True
    assert _wait_gone(child["pid"])


# Publish the echo fixture's port under the home the manager actually passed to the child.
_PUBLISH = '''
import os, pathlib, threading
threading.Timer(60, lambda: os._exit(88)).start()
folder = pathlib.Path(os.environ['CLAUDEXOR_CONFIG_DIR']) / 'daemon'
folder.mkdir(parents=True, exist_ok=True)
token = folder / 'token'
token.write_text('fixture-token')
(folder / 'control-api.json').write_text(json.dumps({
    'host': '127.0.0.1', 'port': server.server_port, 'tokenPath': str(token)}))
'''


@pytest.fixture
def windows_manager(tmp_path, monkeypatch):
    from tests._shared import base_interpreter
    from ouroboros import claudexor_runtime, config, install_identity

    if sys.platform != "win32":
        pytest.skip("Windows stop handles")
    root = tmp_path.resolve()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setattr(config, "DATA_DIR", root)
    assert config.resolve_data_dir().resolve() == install_identity.canonical_root() == root
    install_identity.initialize_install()
    engine = _DAEMON.replace('print(server.server_port, flush=True)', _PUBLISH)
    # The base executable, not the Windows venv redirector: the recorded process must itself own the socket.
    runtime = SimpleNamespace(ensure=lambda: [base_interpreter(), "-I", "-c", engine],
                              pin=SimpleNamespace(version="3.9.8", build_sha="a" * 40))
    monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", lambda: runtime)
    first = claudexor_daemon.OwnedClaudexorDaemon()
    try:
        yield first
    finally:
        child = first._proc
        if child is not None:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)


def _lose_ledger():
    from ouroboros.custody_recovery import recover_at_start

    from ouroboros import config
    root = config.DATA_DIR
    ledger = process_custody.ledger_path(root)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_bytes(b"\0" * 312)
    with pytest.raises(OSError):
        process_custody.process_stop_snapshot(root, {claudexor_daemon.CUSTODY_PURPOSE})
    recover_at_start(root)


@pytest.mark.parametrize('listener', ['ready', 'absent', 'foreign', 'timeout-after-attach'])
def test_panic_reaches_a_surviving_engine_after_its_ledger_row_is_lost(windows_manager, monkeypatch, listener):
    from ouroboros import claudexor_runtime, config, owned_shutdown
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    manager = windows_manager
    endpoint = manager.ensure_running(startup_wait_sec=10)
    child = manager._proc
    record, = owned_shutdown.owned_records(config.DATA_DIR, strict=True)
    assert record["host_pid"] == child.pid and record["birth"]
    monkeypatch.setattr(process_custody, "_SESSION_ID", "next-server")
    _lose_ledger()
    row, = process_custody.process_stop_snapshot(config.DATA_DIR, {claudexor_daemon.CUSTODY_PURPOSE})
    assert row["pid"] == child.pid and process_custody.process_fingerprint_matches(row, require_measured=True)

    monkeypatch.setattr(claudexor_runtime.get_runtime_manager(), "ensure", lambda: pytest.fail("second launch"))
    replacement = claudexor_daemon.OwnedClaudexorDaemon()
    if listener in ('ready', 'timeout-after-attach'):
        assert replacement.ensure_running(startup_wait_sec=10) == endpoint
        if listener == 'timeout-after-attach':
            monkeypatch.setattr(replacement, '_classify_liveness', lambda **kw: (
                None, claudexor_daemon._TRANSPORT_TIMED_OUT, 'no reply'))
            monkeypatch.setattr(process_custody, '_fingerprint_matches', lambda entry, *, require_measured=False: not require_measured)
            with pytest.raises(ClaudexorUnavailable):
                replacement.ensure_running(startup_wait_sec=0)
            assert replacement._panic_endpoint == endpoint
    else:
        descriptor = claudexor_daemon.owned_descriptor_path()
        if listener == 'absent':
            descriptor.unlink()
            from ouroboros import claudexor_restart
            preview = claudexor_restart.restart_preview()
            assert preview['engine']['state'] == 'not_answering' and preview['runs']['total'] is None
        else:
            (descriptor.parent / 'token').write_text('different-fixture-token')
        with pytest.raises(ClaudexorUnavailable) as waiting:
            replacement.ensure_running(startup_wait_sec=0)
        assert waiting.value.code == 'daemon_starting'
    assert replacement._proc is None and child.poll() is None
    request, = replacement.panic_stop(request_only=True)
    if listener == 'foreign':
        assert not request['requested'] and child.poll() is None
        return
    assert request["pid"] == child.pid and request["requested"], request
    assert child.wait(timeout=5) == 1  # TerminateProcess, before any settlement or fixture cleanup


def test_no_survivor_allows_a_cold_start(windows_manager):
    from ouroboros import config
    manager = windows_manager
    _lose_ledger()
    endpoint = manager.ensure_running(startup_wait_sec=10)
    assert endpoint.port and manager._proc.poll() is None
    assert process_custody.live_daemon_root_pids(config.DATA_DIR, strict=True, known_only=True) == {manager._proc.pid}


def test_panic_during_join_of_peer_that_started_during_preparation(windows_manager, monkeypatch):
    joiner = claudexor_daemon.OwnedClaudexorDaemon()
    select = claudexor_daemon.served_runtime.select_daemon_runtime
    _lose_ledger()

    def prepare(*args, **kwargs):
        with monkeypatch.context() as m:
            m.setattr(claudexor_daemon.served_runtime, 'select_daemon_runtime', select)
            windows_manager.ensure_running(startup_wait_sec=10)
        claudexor_daemon.owned_descriptor_path().unlink()
        return object()  # peer already owns startup, so the joiner must never spawn

    def while_waiting(*args, **kwargs):
        child = windows_manager._proc
        assert child.poll() is None and joiner._proc is None
        request, = joiner.panic_stop(request_only=True)
        assert request['pid'] == child.pid and request['requested']
        assert child.wait(timeout=5) == 1
        return 'stopped'

    monkeypatch.setattr(claudexor_daemon.served_runtime, 'select_daemon_runtime', prepare)
    monkeypatch.setattr(joiner, '_alive_endpoint', while_waiting)
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    with pytest.raises(ClaudexorUnavailable) as interrupted:
        joiner.ensure_running(startup_wait_sec=10)
    assert interrupted.value.code == 'daemon_start_cancelled'


@pytest.mark.parametrize('retry', [False, True])
def test_exit_of_election_loser_does_not_hide_unready_peer_from_panic(windows_manager, monkeypatch, retry):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    windows_manager.ensure_running(startup_wait_sec=10)
    peer = windows_manager._proc
    _lose_ledger()
    claudexor_daemon.owned_descriptor_path().unlink()
    loser = claudexor_daemon.OwnedClaudexorDaemon()
    loser._proc = SimpleNamespace(pid=0, poll=lambda: 1)  # exited, no handle or signal authority
    assert loser._startup_pids() == {peer.pid}

    def interrupt(_delay):
        requests = loser.panic_stop(request_only=True)
        assert any(row['pid'] == peer.pid and row['requested'] for row in requests)
        assert peer.wait(timeout=5) == 1

    monkeypatch.setattr(claudexor_daemon, 'time', SimpleNamespace(monotonic=time.monotonic, sleep=interrupt))
    with pytest.raises(ClaudexorUnavailable) as stopped:
        if retry:
            loser.ensure_running(startup_wait_sec=10)
        else:
            loser._wait_for_start(loser._generation, 10)
    assert stopped.value.code == 'daemon_start_cancelled'


@pytest.mark.parametrize('uncertain_loser', [False, True])
def test_winner_discovered_only_at_expiry_still_has_a_stop_handle(windows_manager, monkeypatch, uncertain_loser):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    windows_manager.ensure_running(startup_wait_sec=10)
    peer = windows_manager._proc
    _lose_ledger()
    claudexor_daemon.owned_descriptor_path().unlink()
    loser = claudexor_daemon.OwnedClaudexorDaemon()
    clock = SimpleNamespace(now=0.0)
    loser._proc = SimpleNamespace(pid=0, poll=lambda: 1 if clock.now else None)
    if uncertain_loser:
        # A conservative ledger probe can return the dead launcher's number too.
        monkeypatch.setattr(loser, '_startup_pids', lambda: {0, peer.pid})
    monkeypatch.setattr(claudexor_daemon, 'time', SimpleNamespace(
        monotonic=lambda: clock.now, sleep=lambda _: setattr(clock, 'now', 2.0)))
    with pytest.raises(ClaudexorUnavailable) as waiting:
        loser._wait_for_start(loser._generation, 1)
    assert waiting.value.code == 'daemon_starting'
    requests = loser.panic_stop(request_only=True)
    assert any(row['pid'] == peer.pid and row['requested'] for row in requests)
    assert peer.wait(timeout=5) == 1


def test_zero_wait_cannot_reuse_a_probe_and_one_missed_handle_does_not_hide_another(windows_manager, monkeypatch):
    from ouroboros import platform_layer as platform
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    windows_manager.ensure_running(startup_wait_sec=10)
    peer = windows_manager._proc
    _lose_ledger()
    claudexor_daemon.owned_descriptor_path().unlink()
    manager = claudexor_daemon.OwnedClaudexorDaemon()
    manager._attach.probe_state = 'not_provisioned'
    with pytest.raises(ClaudexorUnavailable):
        manager._wait_for_start(manager._generation, 0)
    assert not manager._panic_targets
    snapshot = process_custody.process_stop_snapshot
    capture = platform.capture_process_stop_target

    def competing(*args):
        winner, = snapshot(*args)
        return [{'pid': 0}, winner, {'pid': 0}]

    def pin(pid):
        if pid == 0:
            raise ProcessLookupError('contender exited')
        return capture(pid)

    monkeypatch.setattr(process_custody, 'process_stop_snapshot', competing)
    match = process_custody._fingerprint_matches
    monkeypatch.setattr(process_custody, '_fingerprint_matches', lambda row, **kw: not row['pid'] or match(row, **kw))
    monkeypatch.setattr(platform, 'capture_process_stop_target', pin)
    assert manager._join_startup('not_provisioned') == {peer.pid}
    assert 'ProcessLookupError' in manager._panic_capture_error
    request, = manager.panic_stop(request_only=True)
    assert request['pid'] == peer.pid and request['requested']
    assert peer.wait(timeout=5) == 1


def test_same_endpoint_retries_incomplete_winner_capture(windows_manager, monkeypatch):
    from ouroboros import platform_layer as platform

    endpoint = windows_manager.ensure_running(startup_wait_sec=10)
    peer = windows_manager._proc
    manager = claudexor_daemon.OwnedClaudexorDaemon()
    snapshot = process_custody.process_stop_snapshot
    match = process_custody._fingerprint_matches
    with monkeypatch.context() as first:
        def contenders(*args):
            return [{'pid': 0}, *snapshot(*args)]

        def miss_winner(pid):
            if pid == peer.pid:
                raise PermissionError('temporary measurement failure')
            return {'pid': 0}  # synthetic loser, never signalled

        first.setattr(process_custody, 'process_stop_snapshot', contenders)
        first.setattr(process_custody, '_fingerprint_matches', lambda row, **kw: not row['pid'] or match(row, **kw))
        first.setattr(platform, 'capture_process_stop_target', miss_winner)
        assert manager.ensure_running(startup_wait_sec=10) == endpoint
        assert [row['pid'] for row in manager._panic_targets] == [0]
        assert 'PermissionError' in manager._panic_capture_error
        # An earlier, successful provisional census can publish after the partial authenticated one.
        # Its snapshot knew only the loser; a cleared error cannot prove a complete attachment.
        first.setattr(process_custody, 'process_stop_snapshot', lambda *args: [{'pid': 0}])
        manager._remember_stop_targets(None)
        assert not manager._panic_capture_error and manager._panic_endpoint == endpoint
    gone = platform.pid_provably_gone
    monkeypatch.setattr(platform, 'pid_provably_gone', lambda pid: pid == 0 or gone(pid))
    assert manager.ensure_running(startup_wait_sec=10) == endpoint
    assert [row['pid'] for row in manager._panic_targets] == [peer.pid]
    assert not manager._panic_capture_error
    request, = manager.panic_stop(request_only=True)
    assert request['pid'] == peer.pid and request['requested']
    assert peer.wait(timeout=5) == 1
