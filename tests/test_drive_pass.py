"""The removal pass of finished works' drives in a child of its own (``ouroboros/drive_pass.py``).

The child runs the pass; this process stands for the server: it holds the live queue, answers the child's questions and
keeps the queue lock for it. One test runs a real child (the lane's own spawn), the others the same two halves over two
pipes of this process, where a server or a child can be made to vanish at any line.
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import (drive_pass, headless, maintenance, maintenance_jobs, store, store_connections, store_import,
                       task_custody, task_results)
from ouroboros.store import StoreBusy
from supervisor import queue, queue_transitions, workers
from tests._store_shared import seed_result

OLD = "2000-01-01T00:00:00+00:00"
PROBE = queue_transitions.task_settlement_liveness


@pytest.fixture
def root(tmp_path, monkeypatch):
    """This process serves the queue of ``root``, and nothing is live or queued yet."""
    data = tmp_path / "data"
    data.mkdir()
    store_import.ensure_current_store(data)
    (data / "logs").mkdir(exist_ok=True)
    for name, value in (("DRIVE_ROOT", data), ("RUNNING", {}), ("PENDING", []), ("INITIALIZED", True),
                        ("OWNER_PID", os.getpid())):
        monkeypatch.setattr(queue, name, value)
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "1")
    return data


def _finished(root, task, **row):
    """A helper that ended long ago; its result was carried home and only its drive still stands."""
    drive = headless.prepare_task_drive(root, task, "empty")
    seed_result(root, task, {"status": "completed", "ts": OLD, "child_drive_root": str(drive), **row})
    return drive


class _Child:
    """A child's handle as its lane holds it, over two pipes of this process."""

    def __init__(self):
        (answers, stdin), (stdout, questions) = os.pipe(), os.pipe()
        self.stdin, self.stdout = os.fdopen(stdin, "wb"), os.fdopen(stdout, "rb")
        self.answers, self.questions = os.fdopen(answers, "rb"), os.fdopen(questions, "wb")
        self.signalled, self.killed, self.gone = threading.Event(), threading.Event(), threading.Event()
        self.let_go = []  # as each wait for its exit began: whether this side of its pipes was closed

    def poll(self):
        return 0 if self.gone.is_set() else None

    def kill(self):
        self.killed.set()  # a request: the test says when it is gone

    def wait(self):
        self.let_go.append(self.stdin.closed and self.stdout.closed)
        assert self.gone.wait(30), "the test never let its child exit"
        return 0


@contextlib.contextmanager
def _lane(root, *, closing=lambda: False, **started):
    """The lane's thread answering one child; the child's own end of the channel is the test's thread."""
    child, ended = _Child(), []
    lane = threading.Thread(target=lambda: ended.append(drive_pass.serve(
        child, lambda process: process.signalled.set(), root=root, closing=closing, **started)), daemon=True)
    lane.start()
    child.lane, child.ended = lane, ended
    try:
        yield child, drive_pass.QueueServer(child.answers, child.questions)
    finally:
        child.gone.set()
        with contextlib.suppress(OSError, ValueError):
            child.questions.close()
        lane.join(30)
        child.answers.close()
        assert not lane.is_alive()


def _settle(root, task, drive, server):
    return task_custody.settle_child_drive(root, task, drive, live=server, guard=server.guard)


def test_a_real_child_moves_what_ended_and_keeps_what_this_process_knows_to_live(root):
    from tests.test_evidence_packs import REPO

    done, read = _finished(root, "done"), _finished(root, "read")
    task_results.write_task_result(read, "read", "completed", ts=OLD)  # a store of its own, which this process reads ...
    store_connections.close_connections_under(read)  # ... with nothing left in its log: only this process can say it does
    assert not store._has_wal_frames(store.store_path(read))
    works = _finished(root, "works")
    helper = _finished(root, "helper", root_task_id="lead", parent_task_id="lead")
    seed_result(root, "lead", {"status": "completed", "ts": OLD})
    queue.RUNNING["works"] = {"task": {"id": "works"}}  # only this process knows either
    queue.PENDING.append({"id": "next", "root_task_id": "lead", "parent_task_id": "lead"})
    lanes = maintenance.MaintenanceChildren()
    assert not lanes.drives.owed(), "a process's first look is the other lanes'"
    lanes.request()
    lanes.trash._owed = False
    assert not lanes.drives.owed(), "only the reconcile sweep asks for a pass"
    lanes.request(lane=drive_pass.LANE)
    with store.open_store(read, write=False):  # a lease of this process, unseen by the child's own pool
        assert lanes.drives.tick(root, REPO, owed_only=True)
        lanes.drives._thread.join(240)
    assert not lanes.drives._thread.is_alive() and lanes.live_children() == []
    assert not done.exists() and works.is_dir() and helper.is_dir() and read.is_dir()
    row = maintenance_jobs.job(root, "drive_settlement")
    assert row["released"] == 1 and [(hold["class"], hold["count"]) for hold in row["holds"]] == [
        ("related_work_active", 2), ("store_busy", 1)], row
    events = [json.loads(line) for line in (root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    [event] = [entry for entry in events if entry["type"] == "headless_task_drive_prune"]
    assert [entry["task_id"] for entry in event["report"]["headless"]["pruned"]] == ["done"]
    journal = [json.loads(line) for line in (root / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [entry for entry in journal if entry["type"] == "maintenance"] == [], "a clean pass is its event, not a row of the lane"
    assert lanes.trash.owed(), "a moved drive owes the trash lane a look"
    queue.RUNNING.clear()
    queue.PENDING.clear()
    lanes.request(lane=drive_pass.LANE)
    assert lanes.drives.tick(root, REPO, owed_only=True)
    lanes.drives._thread.join(240)
    assert not any(drive.exists() for drive in (works, helper, read)), "nothing kept them once this process let go"


def _nothing(_root):
    pass


def _lead_returns(_root):
    queue.PENDING.append({"id": "lead"})


def _it_runs(_root):
    queue.RUNNING["helper"] = {"task": {"id": "helper"}}


def _a_relative_is_written(root):
    task_results.write_task_result(root, "sibling", "completed", note="a late write")


@pytest.mark.parametrize("meanwhile", [_nothing, _lead_returns, _it_runs, _a_relative_is_written],
                         ids=lambda meanwhile: meanwhile.__name__.strip("_"))
def test_the_last_checks_refuse_over_the_channel_what_they_refuse_in_the_server(root, monkeypatch, meanwhile):
    """What comes between a move's proof and its lock is told apart the same whichever process moves the drive."""
    real, said = queue.task_settlement_interlock, []

    @contextlib.contextmanager
    def interlock(stop=None):
        with real(stop) as allowed:
            meanwhile(root)
            yield allowed

    monkeypatch.setattr(queue, "task_settlement_interlock", interlock)
    for apart in (False, True):
        drive = _finished(root, "helper", root_task_id="lead", parent_task_id="lead")
        for relative in ("lead", "sibling"):
            seed_result(root, relative, {"status": "completed", "ts": OLD, **(
                {} if relative == "lead" else {"root_task_id": "lead", "parent_task_id": "lead"})})
        if apart:
            with _lane(root) as (_child, server):
                outcome = _settle(root, "helper", drive, server)
        else:
            outcome = task_custody.settle_child_drive(root, "helper", drive, live=PROBE,
                                                      guard=lambda: queue.task_settlement_interlock())
        assert drive.exists() is (outcome["status"] == "retained")
        said.append((outcome["status"], outcome["reason"]))
        queue.PENDING.clear()
        queue.RUNNING.clear()
    assert said[0] == said[1] and (said[0][0] == "removed") is (meanwhile is _nothing), said


def test_the_lock_is_the_lanes_between_enter_and_leave(root):
    with _lane(root) as (_child, server):
        assert server("helper") is False
        with server.guard() as allowed:
            assert allowed and not queue._queue_lock.acquire(blocking=False), "held, and not by this thread"
            assert server("helper") is False, "the lane goes on answering, by the read it prepared off the lock"
            assert server("another") is None, "nothing is read from the store under it"
        assert queue._queue_lock.acquire(timeout=10)
        queue._queue_lock.release()


@pytest.mark.parametrize("vanishes", [False, True])
def test_the_server_opens_no_store_of_a_drive_about_to_move(root, vanishes):
    drive = _finished(root, "helper")
    task_results.write_task_result(drive, "helper", "completed", ts=OLD)
    with _lane(root) as (child, server):
        server._ask("drain", base=str(drive.parent))
        with pytest.raises(StoreBusy):
            task_results.load_task_result(drive, "helper", strict=True)
        if vanishes:
            child.questions.close()
            child.gone.set()
            child.lane.join(30)
        else:
            server._ask("undrain")
        assert task_results.load_task_result(drive, "helper", strict=True)["status"] == "completed"


@pytest.mark.parametrize("end", ["it vanishes", "it keeps the lock"])
def test_the_lock_comes_back_only_once_the_child_is_gone(root, monkeypatch, end):
    """A child that still runs could yet move the drive its last checks were for."""
    if end == "it keeps the lock":
        monkeypatch.setattr(drive_pass, "HOLD_SEC", 0.05)
    with _lane(root) as (child, server):
        server._ask("enter")
        if end == "it keeps the lock":
            assert child.signalled.wait(30), "a child past its bound is ended"
            assert child.killed.wait(30), "by its handle too, where its lane had to leave it running: everybody waits for the lock"
        child.questions.close()  # its pipes close before its exit is seen
        assert not queue._queue_lock.acquire(timeout=0.3), "given back while the child may still be running"
        child.gone.set()
        assert queue._queue_lock.acquire(timeout=30)
        queue._queue_lock.release()
        child.lane.join(30)
        assert child.ended == [(b"", 0)], "no report came"
        assert child.killed.is_set() is (end == "it keeps the lock") and child.let_go == [True]
    assert maintenance_jobs.job(root, "drive_settlement")["last_error"]["class"] == "DrivePassInterrupted"


def test_a_lock_that_could_not_be_given_is_nobodys(root, monkeypatch):
    """The store is busy as the lock is taken: the drive waits for the next pass, and nothing is held or timed meanwhile."""
    monkeypatch.setattr(drive_pass, "HOLD_SEC", 0.05)
    drive, real = _finished(root, "helper"), queue_transitions.task_settlement_liveness

    def busy_under_the_lock(task, *, ownership=None):
        if queue._queue_lock._is_owned():
            raise StoreBusy("ownership re-check found the store busy", reason="contention")
        return real(task, ownership=ownership)

    monkeypatch.setattr(queue, "task_settlement_liveness", busy_under_the_lock)
    with _lane(root) as (child, server):
        assert _settle(root, "helper", drive, server)["reason"] == "store_busy" and drive.is_dir()
        assert queue._queue_lock.acquire(timeout=10)
        queue._queue_lock.release()
        assert not child.signalled.wait(0.5) and server("helper") is False


@pytest.mark.parametrize("line", [b"a stray print\n", b'{"ask": "live", "task"\n', b'["live"]\n', b'{"ask": "stop"}\n',
                                  b"x" * 64 + b"\n"], ids=["stray", "torn", "list", "unknown", "oversized"])
def test_a_line_that_is_no_question_ends_the_child(root, monkeypatch, line):
    """... and Storage shows that the removal of finished drives did not finish, as it does a pass that threw."""
    monkeypatch.setattr(drive_pass, "LINE_BYTES", 48)
    with _lane(root) as (child, _server):
        child.questions.write(line)
        child.questions.flush()
        assert child.signalled.wait(30)
        child.gone.set()
        child.lane.join(30)
        assert child.ended == [(b"", 0)]
        assert child.let_go == [True] and not child.killed.is_set(), "left running, it ends at its next line: nobody reads it"
    assert maintenance_jobs.job(root, "drive_settlement")["last_error"]["class"] == "DrivePassInterrupted"
    drive_pass.run_pass(root)
    assert "last_error" not in maintenance_jobs.job(root, "drive_settlement"), "until a pass is over again"


def test_a_child_that_was_asked_to_end_is_no_failure(root):
    with _lane(root, closing=lambda: True) as (child, _server):
        child.questions.close()
        child.gone.set()
        child.lane.join(30)
    assert "last_error" not in (maintenance_jobs.job(root, "drive_settlement") or {})


def test_a_generation_that_closes_between_two_answers_ends_its_child(root):
    stopping = []
    with _lane(root, closing=lambda: bool(stopping)) as (child, server):
        assert server("helper") is False and not child.signalled.wait(1.5)
        stopping.append(True)  # the child copies, or checks under the lock: it asks nothing now
        assert child.signalled.wait(30) and not child.killed.is_set(), "nobody waits for a lock of it: its lane's end alone"


def test_a_pass_ends_when_the_owner_changes_how_long_works_are_kept(root, monkeypatch):
    """The child has the days it was started with: a longer wait chosen meanwhile must reach the drives it has not moved."""
    from ouroboros.retention import get_gc_retention_days

    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "1")
    drive = _finished(root, "helper")
    with _lane(root, days=get_gc_retention_days()) as (child, server):
        assert server("helper") is False and not server.over() and not child.signalled.is_set()
        monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "7")
        assert _settle(root, "helper", drive, server)["reason"] == "generation_closed" and drive.is_dir() and server.over()
        assert child.signalled.wait(30), "nor may it go on where it asks nothing"
        monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "1")  # changed back: this child is told to end all the same
        child.gone.set()
        child.lane.join(30)
    assert "last_error" not in (maintenance_jobs.job(root, "drive_settlement") or {}), "asked to end: no failure"


def test_the_child_is_given_the_days_its_server_watches(root, monkeypatch):
    """One reading: a setting that moves between two of them could leave the child with days nobody compares."""
    from ouroboros import retention

    _finished(root, "done")
    given, days, ended = {}, iter((7, 1, 7)), SimpleNamespace(pid=1, poll=lambda: 0)
    monkeypatch.setattr(retention, "get_gc_retention_days", lambda: next(days, 7))
    monkeypatch.setattr(maintenance, "due", lambda *_a, **_k: ["drive_settlement"])
    monkeypatch.setattr(maintenance, "spawn_maintenance_job", lambda *_a, **facts: given.update(facts) or ended)
    monkeypatch.setattr(drive_pass, "serve", lambda *_a, **facts: given.update(facts) or (b"", 0))
    lane = maintenance.MaintenanceChild(drive_pass.LANE)
    lane.request()
    assert lane.tick(root, Path.cwd(), owed_only=True)
    lane._thread.join(60)
    assert given["extra_env"] == {"OUROBOROS_GC_RETENTION_DAYS": str(given["days"])} == {"OUROBOROS_GC_RETENTION_DAYS": "7"}
    lane._yield = True  # the update door ends this child itself, by a pass over what still runs
    assert not given["closing"]() and given["interrupted"](), "told to close, it would leave before that pass"
    lane.stop()
    assert given["closing"]()


def test_a_child_the_update_door_interrupts_is_answered_to_its_end_and_is_no_failed_pass(root):
    drive = _finished(root, "helper")
    with _lane(root, interrupted=lambda: True) as (child, server):
        assert _settle(root, "helper", drive, server)["status"] == "removed" and not server.over()
        child.gone.set()  # ended by the door's pass: no report
    assert "last_error" not in (maintenance_jobs.job(root, "drive_settlement") or {})


def test_a_question_too_long_for_the_channel_holds_its_own_drive_alone(root, monkeypatch):
    held, done = (_finished(root, name, root_task_id=tree, parent_task_id=tree) for name, tree in (("a", "wide"), ("b", "lead")))
    seed_result(root, "lead", {"status": "completed", "ts": OLD})
    seed_result(root, "wide", {"status": "completed", "ts": OLD, "superseded_by": "x" * 3000})
    monkeypatch.setattr(drive_pass, "LINE_BYTES", 2500)
    with _lane(root) as (_child, server):
        drive_pass.run_pass(root, live=server, guard=server.guard, stop=server.over)
    assert held.is_dir() and not done.exists()


def test_a_pass_that_failed_is_owed_until_one_ends(root):
    (root / "task_drives" / "worked").mkdir(parents=True)
    task_results.write_task_result(root, "worked", "running")
    task_results.write_task_result(root, "first", "completed", result="the terminal-write counter begins")
    drive_pass.run_pass(root)
    drive_pass.run_pass(root)
    assert maintenance.due(root, lane=drive_pass.LANE) == [], "both layouts rest"
    task_results.write_task_result(root, "answered", "completed", result="a message of the owner's, answered")
    assert maintenance.due(root, lane=drive_pass.LANE) == [], "a work without a drive starts no process"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("ouroboros.task_store.DRIVE_RETENTION_BATCH", 0)
        assert maintenance.due(root, lane=drive_pass.LANE) == ["drive_settlement"], "many of them do: a pass records its place"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(store, "TERMINAL_WRITES", "a counter that is gone")
        assert maintenance.due(root, lane=drive_pass.LANE) == ["drive_settlement"], "no count says what was written since"
    task_results.write_task_result(root, "worked", "completed", result="done")
    assert maintenance.due(root, lane=drive_pass.LANE) == ["drive_settlement"]
    drive_pass.run_pass(root)
    drive_pass.run_pass(root)
    assert maintenance.due(root, lane=drive_pass.LANE) == [], "it is young: its day is recorded"
    maintenance_jobs.record_threw(root, "drive_settlement", drive_pass.DrivePassInterrupted("its report was lost"))
    assert maintenance.due(root, lane=drive_pass.LANE) == ["drive_settlement"]
    assert maintenance.run_job(root, "drive_settlement") == {"state": "done", "items": 0}
    assert "last_error" not in maintenance_jobs.job(root, "drive_settlement")
    assert maintenance.due(root, lane=drive_pass.LANE) == []


def test_a_look_reads_each_row_written_since_once(root, monkeypatch):
    """Every answered message is such a row: looks that read them all again would cost more with each one."""
    from ouroboros import task_store

    (root / "task_drives").mkdir()
    task_results.write_task_result(root, "first", "completed", result="the terminal-write counter begins")
    drive_pass.run_pass(root)
    drive_pass.run_pass(root)
    read, real = [], task_store.terminal_writes_since
    monkeypatch.setattr(task_store, "terminal_writes_since", lambda parent, since: read.append(real(parent, since)) or read[-1])
    for answered in (["one", "two"], [], ["three"], []):
        for name in answered:
            task_results.write_task_result(root, name, "completed", result="answered")
        assert maintenance.due(root, lane=drive_pass.LANE) == []
    assert read == [["one", "two"], ["three"]]
    (root / "task_drives" / "one").mkdir()
    assert maintenance.due(root, lane=drive_pass.LANE) == ["drive_settlement"], "a folder of a work already looked at"
    (root / "task_drives" / "worked").mkdir()
    task_results.write_task_result(root, "worked", "running")
    drive_pass.run_pass(root)
    drive_pass.run_pass(root)
    task_results.write_task_result(root, "four", "completed", result="answered")
    assert maintenance.due(root, lane=drive_pass.LANE) == [], "one is young, the other works"
    task_results.write_task_result(root, "worked", "completed", result="done")
    for _look in range(2):
        assert maintenance.due(root, lane=drive_pass.LANE) == ["drive_settlement"], "found again until a pass has been there"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("ouroboros.task_store.DRIVE_RETENTION_BATCH", 1)
        assert maintenance.due(root, lane=drive_pass.LANE) == ["drive_settlement"], "counted from the pass on record"


def test_every_job_run_by_hand_leaves_the_pass_to_the_process_that_can_prove_a_work_dead(root, monkeypatch):
    drive = _finished(root, "done")
    monkeypatch.setattr(queue, "INITIALIZED", False)
    maintenance_jobs.record(root, "drive_settlement", state="done", holds=[], cursor={"headless": "lead/one"})
    before = maintenance_jobs.job(root, "drive_settlement")
    assert "drive_settlement" not in maintenance.run(root)["jobs"]
    assert maintenance_jobs.job(root, "drive_settlement") == before and drive.is_dir()


def test_a_wait_that_breaks_off_is_no_exit(root, monkeypatch):
    broken = [OSError("lost wait"), OSError("lost again")]
    with _lane(root) as (child, server):
        real = child.wait
        monkeypatch.setattr(child, "wait", lambda: (_ for _ in ()).throw(broken.pop()) if broken else real(), raising=False)
        server._ask("enter")
        child.questions.close()
        assert not queue._queue_lock.acquire(timeout=1.5) and not broken, "given back though the child may still be running"
        child.gone.set()
        assert queue._queue_lock.acquire(timeout=30)
        queue._queue_lock.release()


def test_a_family_of_any_size_is_asked_in_parts(root, monkeypatch):
    """Each part is one line within the bound; a row beyond the family that two parts read keeps its first reading."""
    monkeypatch.setattr(drive_pass, "FAMILY_ROWS", 2)
    names = ["lead", *(f"helper-{index}" for index in range(4))]
    for name in names:
        seed_result(root, name, {"status": "completed", "ts": OLD, **({} if name == "lead" else {"root_task_id": "lead", "parent_task_id": "lead"})})
    queue.RUNNING["helper-3"] = {"task": {"id": "helper-3"}}
    probe = queue_transitions.task_settlement_liveness

    def reads_beyond(task, *, ownership=None):
        ownership.load("beyond")
        return probe(task, ownership=ownership)

    monkeypatch.setattr(queue, "task_settlement_liveness", reads_beyond)
    with _lane(root) as (_child, server):
        asked, real = [], server._ask

        def counted(what, **facts):
            asked.append(what)
            if len(asked) == 2:  # absent for the first part, written before the second
                seed_result(root, "beyond", {"status": "completed", "ts": OLD})
            return real(what, **facts)

        monkeypatch.setattr(server, "_ask", counted)
        rows = {name: task_results.load_task_result(root, name, strict=True, signed=True) for name in names}
        alive, outside = server.family(rows)
    assert asked == ["family"] * 3 and outside == {"beyond": None}
    assert alive == {**dict.fromkeys(names, False), "helper-3": True}


def test_a_second_grant_is_refused(root):
    """The queue lock is reentrant for the lane's thread: a second ``enter`` would need two ends, and gets one."""
    with _lane(root) as (_child, server):
        with server.guard():
            with pytest.raises(RuntimeError, match="already"):
                server._ask("enter")
        assert queue._queue_lock.acquire(timeout=10)
        queue._queue_lock.release()


def test_a_look_that_fails_is_seen_and_a_damaged_rest_is_walked_again(root, monkeypatch):
    from ouroboros import drive_pruning

    _finished(root, "done")
    for torn in ({"headless": "torn", "direct": {}}, "torn"):
        maintenance_jobs.record(root, "drive_settlement", rest=torn)
        assert maintenance.due(root, lane=drive_pass.LANE) == ["drive_settlement"]

    def fails(*_args):
        raise ValueError("no basis")

    monkeypatch.setattr(drive_pruning, "layout_basis", fails)
    lane = maintenance.MaintenanceChild(drive_pass.LANE)
    lane.request()
    assert lane.tick(root, Path.cwd(), owed_only=True)
    lane._thread.join(60)
    assert maintenance_jobs.job(root, "drive_settlement")["last_error"]["class"] == "ValueError"


def test_a_child_that_cannot_start_is_seen_where_a_pass_that_threw_is(root, monkeypatch):
    def refused(*_args, **_kwargs):
        raise OSError("no more processes")

    monkeypatch.setattr(maintenance, "spawn_maintenance_job", refused)
    _finished(root, "done")
    lane = maintenance.MaintenanceChild(drive_pass.LANE)
    lane.request()
    assert lane.tick(root, Path.cwd(), owed_only=True)
    lane._thread.join(60)
    assert maintenance_jobs.job(root, "drive_settlement")["last_error"]["class"] == "OSError"


def test_what_a_child_or_its_own_children_print_never_reaches_the_channel(root):
    import subprocess
    import sys

    code = ("import os, subprocess, sys\nfrom ouroboros import drive_pass\nserver = drive_pass.attach()\n"
            "print('noise', flush=True)\nos.write(1, b'noise\\n')\nsubprocess.run([sys.executable, '-c', 'print(input())'])\n"
            "assert server('done') is False\nserver.report('{\"status\":\"completed\",\"jobs\":{}}')\n")
    process = subprocess.Popen([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    report, exit_code = drive_pass.serve(process, lambda child: child.kill(), root=root, closing=lambda: False)
    assert (json.loads(report), exit_code) == ({"status": "completed", "jobs": {}}, 0)


def test_a_server_that_is_gone_ends_the_pass_wherever_it_stands(root):
    """The server dies after each of the answers a move asks for, one run each: the pass ends there, and the drive stands
    whole unless the lock had been given for its move."""
    asked, limit = [], None

    class Dying(drive_pass.QueueServer):
        def _ask(self, what, **facts):
            if limit is not None and len(asked) >= limit:
                self._answers.close()
                self._answers = open(os.devnull, "rb")  # noqa: SIM115 - an end without a line, as a dead server's pipe reads
            asked.append(what)
            return super()._ask(what, **facts)

    drive = _finished(root, "helper", root_task_id="lead", parent_task_id="lead")
    seed_result(root, "lead", {"status": "completed", "ts": OLD})
    with _lane(root) as (child, _server):
        assert _settle(root, "helper", drive, Dying(child.answers, child.questions))["status"] == "removed"
    whole = list(asked)
    assert whole.count("enter") == 1 and whole[whole.index("enter"):] == ["enter", "goes_on", "leave", "undrain"], "the lock's answer says the rest"
    for limit in range(len(whole)):
        asked.clear()
        drive = _finished(root, "helper", root_task_id="lead", parent_task_id="lead")
        with _lane(root) as (child, _server):
            with pytest.raises(SystemExit):
                _settle(root, "helper", drive, Dying(child.answers, child.questions))
        assert drive.exists() is (limit <= whole.index("goes_on")), f"moved without {whole[limit]}"
        task_custody.shutil.rmtree(drive.parent, ignore_errors=True)


def test_a_generation_that_closes_while_the_child_has_the_lock_moves_nothing(root, monkeypatch):
    """The lock's answer is older than the last checks: the child asks once more, right before the move."""
    from ouroboros.tools import services

    drive, stopping, real = _finished(root, "helper"), [], services.drive_service_logs_current
    monkeypatch.setattr(services, "drive_service_logs_current", lambda *args: stopping.append(True) or real(*args))
    with _lane(root, closing=lambda: bool(stopping)) as (_child, server):
        outcome = task_custody.settle_child_drive(root, "helper", drive, live=server, guard=server.guard, stop=server.over)
    assert stopping and outcome["reason"] == "generation_closed" and drive.is_dir()


def test_words_only_the_server_may_settle_are_asked_of_it(root, monkeypatch):
    """The child's own call leaves such a receipt owed; the drive goes once the server closed it, and stays while it cannot."""
    from ouroboros import unanswered_owner_mail

    monkeypatch.setattr(unanswered_owner_mail, "settle_unanswered_owner_words",
                        lambda *_a, **_k: said if threading.current_thread() in lanes else None)
    for said, status in ((None, "retained"), (1, "removed")):
        drive = _finished(root, "helper")
        with _lane(root) as (child, server):
            lanes = [child.lane]
            outcome = _settle(root, "helper", drive, server)
        assert (outcome["status"], drive.exists()) == (status, status == "retained"), outcome
        assert outcome["reason"] == ("owner_receipt_owed" if said is None else "")


def test_the_update_door_waits_for_an_answer_under_way(root, monkeypatch):
    """The door ends the child; its lane may be writing a receipt for it, or hold the queue lock for it, a moment longer."""
    from ouroboros import unanswered_owner_mail

    asked, answer, child = threading.Event(), threading.Event(), _Child()
    child.pid = 1
    monkeypatch.setattr(unanswered_owner_mail, "settle_unanswered_owner_words",
                        lambda *_a, **_k: asked.set() or answer.wait(60) and 0)
    monkeypatch.setattr(maintenance, "due", lambda *_a, **_k: ["drive_settlement"])
    monkeypatch.setattr(maintenance, "spawn_maintenance_job", lambda *_a, **_k: child)
    lanes = maintenance.MaintenanceChildren()
    lanes.request(lane=drive_pass.LANE)
    assert lanes.drives.tick(root, Path.cwd(), owed_only=True)
    child.questions.write(b'{"ask":"words","task":"done"}\n')
    child.questions.close()
    assert asked.wait(30)
    child.gone.set()
    assert lanes.settle(0) == [drive_pass.LANE]
    answer.set()
    lanes.drives._thread.join(30)
    assert lanes.settle(0) == []
    child.answers.close()


def test_a_closing_server_lets_nothing_more_move(root):
    drives = [_finished(root, task) for task in ("first", "second")]
    with _lane(root, closing=lambda: True) as (_child, server):
        outcome = _settle(root, "first", drives[0], server)
        assert outcome["reason"] == "generation_closed" and server.closing
        assert drive_pass.run_pass(root, live=server, guard=server.guard, stop=server.over) == 0
    assert all(drive.is_dir() for drive in drives)


def test_a_row_beyond_the_family_that_the_probe_read_is_compared_at_the_barrier(root, monkeypatch):
    """The server's probe can read a row the child did not send (a retry's next attempt); one that moves before the
    drive does holds it, as it did when one process read them all."""
    drive = _finished(root, "helper")
    seed_result(root, "beyond", {"status": "completed", "ts": OLD})
    real, late = queue_transitions.task_settlement_liveness, []

    def probe(task, *, ownership=None):
        if ownership is not None:
            ownership.load("beyond")
        return real(task, ownership=ownership)

    monkeypatch.setattr(queue, "task_settlement_liveness", probe)
    interlock = queue.task_settlement_interlock

    @contextlib.contextmanager
    def written(stop=None):
        with interlock(stop) as allowed:
            if late:
                task_results.write_task_result(root, "beyond", "completed", note="moved")
            yield allowed

    monkeypatch.setattr(queue, "task_settlement_interlock", written)
    late.append(True)
    with _lane(root) as (_child, server):
        assert _settle(root, "helper", drive, server)["reason"] == "canonical_changed" and drive.is_dir()
    late.clear()
    with _lane(root) as (_child, server):
        assert _settle(root, "helper", drive, server)["status"] == "removed"


def test_a_relative_the_probe_read_before_the_family_named_it_is_compared_too(root, monkeypatch):
    """The server's probe reads the sibling for the helper; a write comes; the family then reads the sibling as it is now.
    The helper's verdict rests on the older row."""
    drive = _finished(root, "helper", root_task_id="lead", parent_task_id="lead")
    for relative, links in (("lead", {}), ("sibling", {"root_task_id": "lead", "parent_task_id": "lead"})):
        seed_result(root, relative, {"status": "completed", "ts": OLD, **links})
    real, writes = queue_transitions.task_settlement_liveness, [None]

    def probe(task, *, ownership=None):
        if ownership is not None and task == "helper" and "sibling" not in ownership.stamps:
            ownership.load("sibling")
            if writes:
                writes.pop()
                task_results.write_task_result(root, "sibling", "completed", note="late")
        return real(task, ownership=ownership)

    monkeypatch.setattr(queue, "task_settlement_liveness", probe)
    with _lane(root) as (_child, server):
        assert _settle(root, "helper", drive, server)["reason"] == "canonical_changed" and drive.is_dir()
        assert _settle(root, "helper", drive, server)["status"] == "removed", "the next attempt reads them all anew"


@pytest.mark.parametrize("ending", [b'{"status":"completed","jobs":{}}', b'{"status":"over","jobs":{}}\n'], ids=["cut", "unknown"])
def test_a_report_that_is_none_is_a_failure(root, ending):
    with _lane(root) as (child, _server):
        child.questions.write(ending)
        child.questions.close()
        child.gone.set()
        child.lane.join(30)
    assert maintenance_jobs.job(root, "drive_settlement")["last_error"]["class"] == "DrivePassInterrupted"


def test_what_the_pass_logs_reaches_the_servers_log(root, caplog):
    with _lane(root) as (_child, server):
        handler = drive_pass._Logged(server)
        import logging

        handler.emit(logging.LogRecord("ouroboros.task_custody", logging.WARNING, __file__, 1, "kept: %s", ("why",), None))
        assert server("anything") is False  # the line before this question was read, and not taken for one
    assert any("kept: why" in record.getMessage() for record in caplog.records)


def test_the_sweep_asks_for_a_pass_that_ends_with_its_generation(monkeypatch):
    lanes, stopped = maintenance.MaintenanceChildren(), []
    monkeypatch.setattr(maintenance, "child", lanes)
    monkeypatch.setattr(drive_pass, "_CLOSING", lambda: False)
    drive_pass.request(lambda: bool(stopped))
    assert lanes.drives.owed() and not drive_pass._CLOSING()
    stopped.append(time.time())
    assert drive_pass._CLOSING()


def test_a_child_without_its_server_moves_nothing(root, tmp_path):
    """``python -m ouroboros.maintenance --lane drives`` started by hand: nobody answers it."""
    import subprocess
    import sys

    drive = _finished(root, "done")
    run = subprocess.run([sys.executable, "-m", "ouroboros.maintenance", "--data-root", str(root), "--lane", "drives"],
                         cwd=Path(__file__).resolve().parents[1], stdin=subprocess.DEVNULL, capture_output=True, timeout=240)
    assert run.returncode != 0 and drive.is_dir(), run.stderr[-2000:]
