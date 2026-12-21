"""Every executable stop must end before recovered capture, after owned teardown."""
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from ouroboros import delegate_collection as body, delegate_custody as custody, delegate_custody_current as current
from ouroboros import review_checking as rc
from ouroboros.gateway.history_reader import HistoryReader, PURPOSE as HISTORY_READER_PURPOSE
from ouroboros.process_containment import ProcessContainer
from ouroboros.test_environment import isolated_environment, retain_tree
from tests._shared import suite_python
from tests._usage_store_testing import ledger_rows
from tests.test_recovered_capture import ANSWER, EVIDENCE, Engine, prepared

REPO = Path(__file__).resolve().parents[1]
SIGNAL_INGRESS = [pytest.param(name, marks=pytest.mark.skipif(
    sys.platform == "win32", reason="Popen.send_signal requires POSIX signal delivery"))
    for name in ("sigint", "sigterm")]
# Each executable surface keeps one real stop witness.  ``eof`` follows the same
# stdin path as ``pipe``; the signal rows cover the two distinct POSIX exits.
CAPTURE_CASES = [
    pytest.param("script", "pipe", id="script-pipe"),
    pytest.param("console", "sigint", marks=pytest.mark.skipif(
        sys.platform == "win32", reason="Popen.send_signal requires POSIX signal delivery"), id="console-sigint"),
    pytest.param("cli", "sigterm", marks=pytest.mark.skipif(
        sys.platform == "win32", reason="Popen.send_signal requires POSIX signal delivery"), id="cli-sigterm"),
]


@pytest.mark.parametrize("existing", [False, True])
def test_capture_gate_publishes_only_complete_json(tmp_path, monkeypatch, existing):
    from tests._server_capture_exit import record

    target = tmp_path / "entered.json"
    if existing:
        target.write_text('{"generation": "old"}', encoding="utf-8")
    writes = []
    write_bytes = Path.write_bytes

    def interrupted_write(path, data):
        write_bytes(path, data[:1])
        writes.append(path)
        if target.exists():
            assert json.loads(target.read_text(encoding="utf-8")) == {"generation": "old"}
        assert target.exists() is existing
        return write_bytes(path, data)

    monkeypatch.setattr(Path, "write_bytes", interrupted_write)
    monkeypatch.setattr(Path, "write_text", lambda path, text, **kw: interrupted_write(path, text.encode("utf-8")))
    record(tmp_path, "entered", announce=False, generation="new")
    assert writes and json.loads(target.read_text(encoding="utf-8"))["generation"] == "new"


def wait_for(predicate, proc, timeout=20):
    deadline = time.monotonic() + timeout
    while not predicate():
        if (code := proc.poll()) is not None:
            # The final atomic marker may have appeared before the exit we just observed.
            assert predicate(), f"server exited early: {code}"
            return
        assert time.monotonic() < deadline, "subprocess observation timed out"
        time.sleep(0.02)


@contextmanager
def running(scratch, generation, entrypoint="script", ingress="pipe", broken_stream=""):
    gates = scratch / generation
    gates.mkdir()
    env = isolated_environment(scratch, REPO)
    env["OUROBOROS_HOST_SERVICE_PORT"] = "0"
    if broken_stream:
        env["OUROBOROS_TEST_BROKEN_STREAM"] = broken_stream
    if ingress in ("pipe", "eof"):
        env["OUROBOROS_LAUNCHER_STOP_STDIN"] = "1"
    elif ingress.startswith("early-"):
        env["OUROBOROS_TEST_EARLY_SIGNAL"] = ingress[6:].upper()
    container = ProcessContainer(lifeline=True, overload=True)
    proc = None
    try:
        with (gates / "console.log").open("wb") as log:
            proc = container.spawn(
                [suite_python(), "-u", str(REPO / "tests" / "_server_capture_exit.py"),
                 str(scratch), generation, entrypoint], cwd=REPO, env=env,
                stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
            )
            yield proc, gates
    finally:
        # Failure cleanup cannot satisfy the exit assertion inside the context.
        (gates / "release").touch()
        if proc is not None:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass  # The container owns the bounded fallback, including descendants.
        error = container.reap()
        container.close()
        if proc is not None:
            proc.wait(timeout=5)
        (gates / "reaped.json").write_text(json.dumps({
            "entrypoint": entrypoint, "ingress": ingress,
            "error": error, "returncode": proc.returncode if proc else None,
        }))
        if error:
            retain_tree(scratch, error)
        assert not error, error


def request_stop(proc, ingress):
    if ingress in ("pipe", "eof"):
        if ingress == "pipe":
            proc.stdin.write(b"quit\n")
            proc.stdin.flush()
        proc.stdin.close()
    else:
        proc.send_signal(signal.SIGINT if ingress == "sigint" else signal.SIGTERM)


def assert_update_check_wired(gates):
    """Without a provider the serving lifespan still starts the 6 h check: its own stop and the three
    restart events, none set, reach the background-services step of the real executable."""
    wired = json.loads((gates / "update-check-wired.json").read_text(encoding="utf-8"))
    assert wired["checks"] == 4 and wired["kinds"] == ["Event"] * 4
    assert wired["set"] == [False] * 4 and wired["warm_daemon"] is True
    return wired


def assert_update_check_stopped(gates, wired):
    """The lifespan's own exit set the very body stop it had been handed (the first event), read again
    after the fact: the same objects as at wiring, by identity, not events rebuilt for the report."""
    at_exit = json.loads((gates / "update-check-at-exit.json").read_text(encoding="utf-8"))
    assert at_exit["ids"] == wired["ids"] and len(at_exit["set"]) == 4
    assert at_exit["set"][0] is True


def reader_exit_witness(ready, began, stopped):
    pid = ready["reader_pid"]
    same_server = ready["pid"] == began["pid"] == stopped["pid"]
    readers = stopped["readers"]
    reader = readers[0] if len(readers) == 1 and readers[0]["pid"] == pid else {}
    code, ledger = reader.get("code"), reader.get("ledger_entry")
    reader_remains, unexpected = False, []
    capture_pids = {row["pid"] for row in stopped["maintenance"] if row["code"] is not None}
    for row in stopped["records"]:
        if (row["purpose"] == HISTORY_READER_PURPOSE and row.get("kind") == "supervised" and row["host_pid"] == pid
                and row["scope"] == "session" and not row["owner_task"]
                and ledger is not None and row.get("ledger_entry") == ledger
                and row["record_id"] == reader["record_id"] and not reader_remains):
            reader_remains = True
        elif not (row["purpose"] == "maintenance" and not row["owner_task"]
                  and row["host_pid"] in capture_pids):
            unexpected.append(row["record_id"])
    return {
        "pid": pid,
        "started": same_server and type(pid) is int and pid > 0 and pid != ready["pid"] and ready["code"] is None,
        "live_before_stop": began["readers"] == [{"pid": pid, "code": None, "ready": True}],
        "exited": type(code) is int,
        "returncode": code,
        "ledger_remains": reader_remains,
    }, unexpected


def assert_reader_exit(facts, unexpected):
    assert facts["started"], "no live READY from the captured history reader"
    assert facts["live_before_stop"], "the captured history reader must be alive when shutdown begins"
    assert facts["exited"], "no exit status from the exact captured history reader"
    assert not unexpected, f"unproved or unrelated owned records: {unexpected}"


def test_history_reader_exit_witness_rejects_unproved_processes(tmp_path):
    from tests._server_capture_exit import observed_exit_code, reader_at_stop

    def still_running(timeout):
        assert timeout == 2
        raise subprocess.TimeoutExpired("inert-reader", timeout)

    ready = {"pid": 1, "reader_pid": 2, "code": None}
    process = SimpleNamespace(pid=2, poll=lambda: None)
    owner = HistoryReader()
    owner._process = process
    owner.ready.set()
    began = {"pid": 1, "readers": [reader_at_stop(process, owner)]}
    ledger = {"pid": 2, "purpose": HISTORY_READER_PURPOSE, "scope": "session", "owner_task": "",
              "session_id": "generation-a", "fingerprint": {"start_time": "exact-birth"}}
    reader = {"pid": 2, "code": observed_exit_code(SimpleNamespace(wait=lambda timeout: 0)),
              "record_id": "pid-2", "ledger_entry": ledger}
    row = {"kind": "supervised", "host_pid": 2, "purpose": HISTORY_READER_PURPOSE, "scope": "session", "owner_task": "",
           "record_id": "pid-2", "ledger_entry": ledger}
    capture = {"host_pid": 3, "purpose": "maintenance", "owner_task": "", "record_id": "pid-3"}
    stopped = {"pid": 1, "readers": [reader], "maintenance": [{"pid": 3, "code": -9}],
               "records": [row, capture]}
    facts, unexpected = reader_exit_witness(ready, began, stopped)
    assert_reader_exit(facts, unexpected)
    assert facts["ledger_remains"] and facts["returncode"] == 0
    facts, unexpected = reader_exit_witness(ready, began, {**stopped, "records": [capture]})
    assert_reader_exit(facts, unexpected)
    assert not facts["ledger_remains"]

    with pytest.raises(AssertionError, match="no live READY"):
        assert_reader_exit(*reader_exit_witness({**ready, "pid": 9}, began, stopped))
    unknown = observed_exit_code(SimpleNamespace(wait=still_running))
    for wrong in ([], [{**reader, "code": unknown}], [{**reader, "pid": 5}], [reader, reader]):
        with pytest.raises(AssertionError, match="no exit status"):
            assert_reader_exit(*reader_exit_witness(ready, began, {**stopped, "readers": wrong}))
    with pytest.raises(AssertionError, match="alive when shutdown begins"):
        assert_reader_exit(*reader_exit_witness(
            ready, {**began, "readers": [{**began["readers"][0], "code": 1}]}, stopped))

    def poll_during_reap():
        owner.ready.clear()
        return None

    process.poll = poll_during_reap
    with pytest.raises(AssertionError, match="alive when shutdown begins"):
        assert_reader_exit(*reader_exit_witness(
            ready, {**began, "readers": [reader_at_stop(process, owner)]}, stopped))
    owner._process = SimpleNamespace(pid=process.pid)
    owner.ready.set()
    process.poll = lambda: None
    with pytest.raises(AssertionError, match="alive when shutdown begins"):
        assert_reader_exit(*reader_exit_witness(
            ready, {**began, "readers": [reader_at_stop(process, owner)]}, stopped))

    marker = tmp_path / "lifespan-finished.json"

    def exit_after_marker():
        marker.touch()
        return 0

    wait_for(marker.exists, SimpleNamespace(poll=exit_after_marker))
    with pytest.raises(AssertionError, match="server exited early: 0"):
        wait_for((tmp_path / "missing.json").exists, SimpleNamespace(poll=lambda: 0))

    for wrong in ([{**row, "host_pid": 5}], [{**row, "owner_task": "foreign"}], [{**row, "kind": "companion"}],
                  [{**row, "ledger_entry": {**ledger, "session_id": "generation-b"}}],
                  [{**row, "purpose": "unrelated"}], [row, row], [{**capture, "host_pid": 5}]):
        with pytest.raises(AssertionError, match="unproved or unrelated owned records"):
            assert_reader_exit(*reader_exit_witness(ready, began, {**stopped, "records": wrong}))
    with pytest.raises(AssertionError, match="unproved or unrelated owned records"):
        assert_reader_exit(*reader_exit_witness(
            ready, began, {**stopped, "maintenance": [{"pid": 3, "code": unknown}]}))


CAPTURE_ENTERED = ("ready.json", "ordinary-entered.json", "review-entered.json")


def stop_before_release(proc, gates, ingress, *, imported=False, expected_code=None):
    assert not (gates / "release").exists()
    started = time.monotonic()
    request_stop(proc, ingress)
    wait_for(lambda: (gates / "lifespan-finished.json").exists(), proc)
    try:
        code = proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        code = None
    began = json.loads((gates / "stop-began.json").read_text())
    stopped = json.loads((gates / "owned-stop.json").read_text())
    assert_update_check_stopped(gates, json.loads((gates / "update-check-wired.json").read_text(encoding="utf-8")))
    ready = json.loads((gates / "reader-ready.json").read_text())
    reader, unexpected = reader_exit_witness(ready, began, stopped)
    observation = {"ingress": ingress, "imported": imported,
                   "exited_before_release": code is not None, "returncode": code,
                   "elapsed_seconds": time.monotonic() - started, "reader": reader}
    (gates / "exit.json").write_text(json.dumps(observation))
    print("EXECUTABLE_STOP", json.dumps(observation), flush=True)
    assert not (gates / "release").exists()
    assert (gates / "lifespan-finished.json").is_file()
    assert (gates / "server-finished.json").is_file()
    assert json.loads((gates / "main-socket-closed.json").read_text())["closed"]
    assert any(row.get("stop_requested_at") for row in began["records"])
    assert stopped["outcome"]["state"] == "completed"
    assert stopped["outcome"]["confirmed"] >= 1
    assert stopped["children"] and all(row["code"] is not None for row in stopped["children"])
    assert stopped["maintenance"] and all(row["code"] is not None for row in stopped["maintenance"])
    expected = expected_code if expected_code is not None else (
        130 if ingress == "sigint" else 143 if ingress == "sigterm" else 0)
    if imported:
        assert code is None, "imported main must leave process exit to its caller"
    else:
        assert code == expected, "executable did not exit while capture remained blocked"
    # Server machinery has its own lifecycle, outside the task-owned stop set.
    # Ledger retirement is independent of the measured exits; no unrelated record is allowed.
    assert_reader_exit(reader, unexpected)


def prepare_capture(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "settings.json").write_text(json.dumps({"OUROBOROS_STARTER_SKILLS": "[]",
        "OUROBOROS_SUBAGENTS": "[]", "OUROBOROS_MAX_WORKERS": 1}))
    entries, areas, sources = {}, {}, {}
    for kind in ("ordinary", "review"):
        entry, areas[kind], sources[kind] = prepared(tmp_path, root, kind)
        detail = Engine().get_run(entry.run_id)
        assert body.observe_run(root, entry, detail)
        assert body.record_terminal_money(root, entry, detail)["settled"]
        entries[kind] = current.run(root, entry.run_id)
    before_money = [r for r in ledger_rows(root) if r.get("kind") == "subscription_session"]
    assert len(before_money) == 2 and len({row["attempt_id"] for row in before_money}) == 2
    return root, entries, areas, sources, before_money


def save_evidence(tmp_path, label):
    out = os.environ.get("OUROBOROS_TEST_EVIDENCE_ROOT")
    if out:
        destination = Path(out) / (f"server-capture-exit-{label}-" + str(time.time_ns()))
        for name in ("held", "recovery"):
            if (tmp_path / name).exists():
                shutil.copytree(tmp_path / name, destination / name)
        if (tmp_path / "data" / "logs").exists():
            shutil.copytree(tmp_path / "data" / "logs", destination / "runtime-logs")
        print("EXECUTABLE_STOP_EVIDENCE", destination, flush=True)


@pytest.mark.parametrize("entrypoint,ingress", CAPTURE_CASES)
@pytest.mark.timeout(150)
def test_executable_quit_preserves_owed_capture_for_next_generation(tmp_path, entrypoint, ingress):
    root, entries, areas, sources, before_money = prepare_capture(tmp_path)

    def pending():
        for kind, entry in entries.items():
            row = current.run(root, entry.run_id)
            assert row.terminal_source == entry.terminal_source
            assert body._read_source(root, row, row.terminal_source)["primaryOutput"]["text"] == ANSWER
            assert not row.patch_captured
            assert (areas[kind] / "check.py").read_bytes() == b"# reviewer or delegate output\n"
            assert (areas[kind] / rc.EVIDENCE_DIRNAME / "result.bin").read_bytes() == EVIDENCE
        assert not rc._receipt(root, "review", "op-one")

    try:
        with running(tmp_path, "held", entrypoint, ingress) as (proc, gates):
            # The ordinary capture enters in the maintenance child: allow its cold start, as recovery does.
            wait_for(lambda: all((gates / name).exists() for name in (*CAPTURE_ENTERED, "reader-ready.json")),
                     proc, timeout=45)
            # The server names its own process: on Windows proc.pid can be a venv launcher in front of it.
            server_pid = json.loads((gates / "ready.json").read_text(encoding="utf-8"))["pid"]
            assert_update_check_wired(gates)
            assert json.loads((gates / "ordinary-entered.json").read_text(encoding="utf-8"))["pid"] != server_pid
            assert json.loads((gates / "review-entered.json").read_text(encoding="utf-8"))["pid"] == server_pid
            pending()
            stop_before_release(proc, gates, ingress)
            pending()  # Before any cleanup or capture release: the process really ended.
            assert not (gates / "ordinary-returned.json").exists()
            assert not (gates / "review-returned.json").exists()

        with running(tmp_path, "recovery", entrypoint) as (proc, gates):
            # The new body/child generations reclaim the dead owner's lock and finish owed capture.
            wait_for(lambda: all((gates / name).exists() for name in CAPTURE_ENTERED), proc, timeout=45)
            pending()
            (gates / "release").touch()
            wait_for(lambda: current.run(root, entries["ordinary"].run_id).patch_captured
                     and rc._receipt(root, "review", "op-one").get("status") == "retained", proc)
            ordinary = current.run(root, entries["ordinary"].run_id)
            cap = custody.delegated_capture_dir(root, "ordinary", custody.capture_key(ordinary))
            wait_for(lambda: (cap / "evidence" / "summary.json").exists(), proc)
            receipt = rc._receipt(root, "review", "op-one")
            for evidence in (cap / "evidence", Path(receipt["evidence_dir"])):
                assert (evidence / "files" / rc.EVIDENCE_DIRNAME / "result.bin").read_bytes() == EVIDENCE
            assert receipt["source"]["tree"] == sources["review"]["tree"]
            for patch in (cap / "workspace.patch", Path(receipt["evidence_dir"]) / "delta.patch"):
                content = patch.read_text(encoding="utf-8")
                assert "check.py" in content and "tracked.txt" not in content
            payload = body.retained_payload(root, ordinary)
            assert payload["primary_output"]["text"] == ANSWER
            rows = [r for r in ledger_rows(root) if r.get("kind") == "subscription_session"]
            assert rows == before_money
            (gates / "capture.json").write_text(json.dumps({
                "ordinary": asdict(ordinary), "review": receipt, "accounting": rows,
                "terminal_output": payload,
            }))
            # The live server may release (remove) the disposition lock mid-copy; it is not evidence.
            shutil.copytree(cap, gates / "ordinary-capture", ignore=shutil.ignore_patterns("disposition.lock"))
            shutil.copytree(Path(receipt["evidence_dir"]), gates / "review-capture")
            proc.stdin.write(b"quit\n")
            proc.stdin.flush()
            proc.stdin.close()
            assert proc.wait(timeout=10) == 0
    finally:
        save_evidence(tmp_path, f"{entrypoint}-{ingress}")


@pytest.mark.parametrize("stream", ["stdout"])
def test_closed_output_stream_cannot_hold_executable_capture(tmp_path, stream):
    _, _, areas, _, _ = prepare_capture(tmp_path)
    try:
        with running(tmp_path, "held", "console", broken_stream=stream) as (proc, gates):
            wait_for(lambda: all((gates / name).exists() for name in (*CAPTURE_ENTERED, "reader-ready.json")),
                     proc, timeout=60)
            stop_before_release(proc, gates, "pipe", expected_code=120)
            assert not (gates / "ordinary-returned.json").exists()
            for area in areas.values():
                assert (area / rc.EVIDENCE_DIRNAME / "result.bin").read_bytes() == EVIDENCE
    finally:
        save_evidence(tmp_path, "closed-" + stream)


@pytest.mark.parametrize("ingress", ["pipe", pytest.param("sigint", marks=pytest.mark.skipif(
    sys.platform == "win32", reason="Popen.send_signal requires POSIX signal delivery"))])
@pytest.mark.timeout(90)
def test_imported_main_leaves_exit_and_exceptions_to_caller(tmp_path, ingress):
    """Negative control: imported main returns/raises into a caller that controls its own exit."""
    prepare_capture(tmp_path)
    try:
        with running(tmp_path, "held", "imported", ingress) as (proc, gates):
            wait_for(lambda: all((gates / name).exists() for name in (*CAPTURE_ENTERED, "reader-ready.json")),
                     proc, timeout=60)
            assert_update_check_wired(gates)
            stop_before_release(proc, gates, ingress, imported=True)
            if ingress == "pipe":
                assert json.loads((gates / "main-returned.json").read_text())["result"] == 0
            else:
                assert "KeyboardInterrupt" in (gates / "console.log").read_text()
                assert (gates / "main-interrupted.json").is_file()
            (gates / "release").touch()
            assert proc.wait(timeout=10) == (0 if ingress == "pipe" else -signal.SIGINT)
            assert not (gates / "ordinary-returned.json").exists(), "Stop killed the owned capture child"
    finally:
        save_evidence(tmp_path, f"imported-{ingress}")


@pytest.mark.parametrize("entrypoint,ingress", [
    pytest.param("script", "sigint", marks=pytest.mark.skipif(
        sys.platform == "win32", reason="Popen.send_signal requires POSIX signal delivery"), id="script-sigint"),
    pytest.param("cli", "sigterm", marks=pytest.mark.skipif(
        sys.platform == "win32", reason="Popen.send_signal requires POSIX signal delivery"), id="cli-sigterm"),
])
def test_signal_before_uvicorn_capture_stops_server(tmp_path, entrypoint, ingress):
    root, entries, areas, sources, before_money = prepare_capture(tmp_path)
    try:
        with running(tmp_path, "held", entrypoint, "early-" + ingress) as (proc, gates):
            wait_for(lambda: (gates / "early-signal.json").exists(), proc)
            assert proc.wait(timeout=12) == (130 if ingress == "sigint" else 143)
            assert not (gates / "release").exists()
            assert (gates / "lifespan-finished.json").exists()
            assert json.loads((gates / "main-socket-closed.json").read_text())["closed"]
            for area in areas.values():
                assert (area / rc.EVIDENCE_DIRNAME / "result.bin").read_bytes() == EVIDENCE
    finally:
        save_evidence(tmp_path, f"early-{entrypoint}-{ingress}")


@pytest.mark.parametrize("entrypoint,failure,code", [
    ("script", "arguments", 2),
    ("cli", "startup", 1),
])
def test_executable_does_not_turn_early_failures_into_success(tmp_path, entrypoint, failure, code):
    env = isolated_environment(tmp_path, REPO)
    env["OUROBOROS_SERVER_PORT"] = "0"
    injection = ""
    args = ["--unknown-option"] if failure == "arguments" else ["--port", "0"]
    if failure == "startup":
        injection = ("from ouroboros import server_entrypoint\n"
                     "def fail(*a, **kw): raise RuntimeError('startup probe failed')\n"
                     "server_entrypoint.find_free_port = fail\n")
    script = ("import sys\nfrom tests._server_capture_exit import invoke\n" + injection +
              "raise SystemExit(invoke(sys.argv[1], sys.argv[2:]))\n")
    container = ProcessContainer(lifeline=True, overload=True)
    proc = None
    try:
        proc = container.spawn([suite_python(), "-c", script, entrypoint, *args], cwd=REPO, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        output, _ = proc.communicate(timeout=20)
        assert proc.returncode == code, output.decode(errors="replace")
        assert (b"unrecognized arguments" if failure == "arguments" else b"startup probe failed") in output
    finally:
        error = container.reap()
        container.close()
        if proc is not None:
            proc.wait(timeout=5)
        if error:
            retain_tree(tmp_path, error)
        assert not error, error


def test_command_boundary_unwinds_before_exit_and_defers_to_panic(subtests, monkeypatch):
    for signum in ([None, signal.SIGINT, signal.SIGTERM] +
        ([signal.SIGBREAK] if hasattr(signal, "SIGBREAK") else [])):
        for panic in [False, True]:
            for flush_error in [None, BrokenPipeError(), ValueError("closed stream")]:
                with subtests.test(signum=signum, panic=panic, flush_error=flush_error), monkeypatch.context() as monkeypatch:
                    import server
                    from ouroboros import server_control

                    calls = []
                    signals = [signal.SIGINT, signal.SIGTERM] + ([signal.SIGBREAK] if hasattr(signal, "SIGBREAK") else [])
                    before = {sig: signal.getsignal(sig) for sig in signals}
                    import threading
                    monkeypatch.setattr(server, "_exit_signalled", threading.Event())
                    monkeypatch.setattr(server, "_supervisor_stop", threading.Event())

                    def main():
                        try:
                            if signum is not None:
                                signal.getsignal(signum)(signum, None)  # Invoke only this boundary's handler.
                                assert server._exit_signalled.is_set() and server._supervisor_stop.is_set()
                                calls.append("signal-returned")
                            return 2  # A refusal must retain its nonzero status.
                        finally:
                            calls.append("unwound")

                    if flush_error is not None:
                        def flush():
                            raise flush_error
                        monkeypatch.setattr(server.sys, "stdout", SimpleNamespace(flush=flush))
                    monkeypatch.setattr(server, "main", main)
                    monkeypatch.setattr(server_control, "_restart_stop_requested", panic)
                    monkeypatch.setattr(server_control.os, "_exit", lambda code: calls.append(("exit", code)))
                    monkeypatch.setattr(server.threading, "Event", lambda: SimpleNamespace(wait=lambda: calls.append("panic-parked")))
                    server.executable_main()
                    assert calls == (["signal-returned"] if signum is not None else []) + [
                        "unwound", "panic-parked" if panic else ("exit", 128 + signum if signum else 2)]
                    assert {sig: signal.getsignal(sig) for sig in signals} == before


@pytest.mark.parametrize("error", [RuntimeError("startup probe"), SystemExit(7), KeyboardInterrupt()])
def test_command_boundary_preserves_unrelated_exception_and_restores_handlers(monkeypatch, error):
    import server

    before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

    def fail():
        raise error

    monkeypatch.setattr(server, "main", fail)
    monkeypatch.setattr(server, "exit_after_shutdown", lambda code: pytest.fail(f"unexpected hard exit {code}"))
    with pytest.raises(type(error)) as caught:
        server.executable_main()
    assert caught.value is error
    assert {sig: signal.getsignal(sig) for sig in before} == before
