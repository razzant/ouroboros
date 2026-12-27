"""Completion contract checked before and after sharing the two maintenance tails."""
from __future__ import annotations

import io
import json

import pytest

from ouroboros import maintenance
from ouroboros import startup_historical_audit as audit


@pytest.mark.parametrize("kind", ["maintenance", "audit"])
@pytest.mark.parametrize("case", [
    "completed", "unknown", "failed", "nonzero", "malformed", "bool_count", "negative",
    "overflow", "stop_during_spawn", "stop_after_publication", "read_error", "record_error", "already_stopped",
    # The update door's hold, a maintenance lane's alone. The gate is open again by the time the lane reads on:
    # what the door did to a pass is the pass's own fact, never the gate read a second time.
    "held_before_spawn", "held_after_publication", "held_child_fails_alone",
])
def test_maintenance_completion_contract(tmp_path, monkeypatch, kind, case):
    if kind == "audit" and case.startswith("held_"):
        pytest.skip("the historical audit has no update hold: Stop is its only ending")
    module = maintenance if kind == "maintenance" else audit
    job = maintenance.MaintenanceChild() if kind == "maintenance" else audit.HistoricalAudit()
    at_launch, holding = iter([True] if case == "held_before_spawn" else []), [False]  # closed for the launch decision only
    job._held, job._owed = (lambda: next(at_launch, holding[0])), False  # the look as ``tick`` hands it over: not owed
    counters = ({"jobs": {"evidence_index": {"state": "done", "items": 1}}}
                if kind == "maintenance" else
                {"facts_written": 1, "manifests_checked": 2, "wall_seconds": 0, "cpu_seconds": 0})
    status = case if case in {"unknown", "failed"} else "completed"
    payload = {"status": status, **counters, "extra": "discarded"}
    first = next(iter(counters))
    if case in {"bool_count", "negative"}:
        payload[first] = True if case == "bool_count" else -1
    raw = json.dumps(payload).encode("utf-8")
    if case == "malformed":
        raw = b"{"
    if case == "overflow":
        raw = b" " * (audit._REPORT_BYTES + 1)
    signals, records, spawned = [], [], []

    class Pipe(io.BytesIO):
        def read(self, size=-1):
            assert job._process is child, "publish custody before reading the child"
            assert size == audit._REPORT_BYTES + 1
            if case == "stop_after_publication":
                job.stop()
            if case == "held_after_publication":  # the door closes its gate, ends the published child and reopens
                holding[0] = True
                job.end_for_update()
                holding[0] = False
            if case == "held_child_fails_alone":  # the gate closes (somebody's drain); nobody asked this child to end
                holding[0] = True
            if case == "read_error":
                raise OSError("synthetic pipe failure")
            return super().read(size)

    class Child:
        pid = 4242
        stdout = Pipe(raw)
        waited = False

        def kill(self):
            assert job._process is self
            signals.append(self.pid)

        def wait(self):
            self.waited = True
            return -9 if signals else 1 if case in {"nonzero", "held_child_fails_alone"} else 0

        def poll(self):  # like Popen: no exit code before somebody waited for it, or it was killed
            return self.wait() if self.waited or signals else None

    child = Child()

    def spawn(root, repo, purpose, **_kw):
        assert root == repo == tmp_path and job._process is None
        spawned.append(purpose)
        if case == "stop_during_spawn":
            job.stop()
            assert signals == [], "Stop cannot signal an unpublished handle"
        return child

    def record(root, phase, **facts):
        assert root == tmp_path
        if "duration_seconds" in facts:
            assert facts.pop("duration_seconds") >= 0
        records.append({"phase": phase, **facts})
        if phase == "started":
            assert job._process is child
            if case == "record_error":
                raise OSError("synthetic record failure")

    monkeypatch.setattr(module, "spawn_maintenance_job", spawn)
    monkeypatch.setattr("ouroboros.platform_layer.kill_process_tree", lambda process: process.kill())  # the door's request
    monkeypatch.setattr("ouroboros.platform_layer.windows_end_held", lambda process, **_kw: process.kill())
    if kind == "maintenance":
        monkeypatch.setattr(maintenance, "due", lambda _root: ["evidence_index"])
        monkeypatch.setattr(maintenance, "_record", record)
    else:
        monkeypatch.setattr(job, "_record", record)
    if case == "already_stopped":
        job.stop()
    job._run(tmp_path, tmp_path)

    if case in {"already_stopped", "held_before_spawn"}:
        assert spawned == signals == []
        assert records == ([] if kind == "maintenance" else [{"phase": "stopped"}])
        assert job._process is None
        assert kind != "maintenance" or job._owed is (case == "held_before_spawn")  # a refused look stays owed; Stop owes nothing
        return
    assert spawned == ["maintenance" if kind == "maintenance" else "startup_historical_audit"]
    assert records[0] == {"phase": "started", "pid": 4242}
    errors = case in {"read_error", "record_error"}
    stopped = case in {"stop_during_spawn", "stop_after_publication"}
    invalid = case in {"malformed", "bool_count", "negative", "overflow"}
    yielded = case == "held_after_publication"
    # A child that lost its reader (a failed record or read) is ended and waited before its handle is dropped.
    assert signals == ([4242] if stopped or yielded or case == "overflow" or errors else [])
    if errors:
        assert records[1:] == [{"phase": "failed", "exception_class": "OSError"}]
        assert child.waited is True or kind == "audit"
    else:
        phase = ("stopped" if stopped else "yielded" if yielded else "unknown" if invalid
                 else "failed" if case in {"nonzero", "held_child_fails_alone"} else status)
        assert records[1:] == [{"phase": phase, "exit_code": child.wait(), **({} if invalid else counters)}]
        assert kind != "maintenance" or job._owed is yielded  # the look the door interrupted is owed again
    assert child.stdout.closed is (case != "record_error" or kind == "maintenance")
    assert job._process is (None if kind == "maintenance" else child)
    assert job._stopped.is_set() is (stopped or (errors and kind == "audit"))


@pytest.mark.parametrize("read", [
    audit.read_job_report,
    lambda child, end: audit.read_job_lines(child, lambda _line: None, end, line_bytes=audit._REPORT_BYTES)],
    ids=["report", "lines"])
def test_a_child_past_its_bound_is_ended_by_its_owner_alone_and_waited_for_with_no_pipe_open(read):
    """The owner's interrupt may have to leave it running: a closed pipe is then what ends it at its next line."""
    order = []

    class Child:
        stdin, stdout = io.BytesIO(), io.BytesIO(b" " * (audit._REPORT_BYTES + 1))

        def kill(self):
            order.append("killed")

        def wait(self):
            order.append(("waited", self.stdin.closed, self.stdout.closed))
            return 0

    child = Child()
    read(child, lambda process: order.append(("interrupted", process is child)))
    assert order == [("interrupted", True), ("waited", True, True)]
