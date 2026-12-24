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

import pytest

from ouroboros import drive_pass, headless, maintenance, maintenance_jobs, store_import, task_custody, task_results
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
        self.signalled, self.gone = threading.Event(), threading.Event()

    def poll(self):
        return 0 if self.gone.is_set() else None

    def wait(self):
        assert self.gone.wait(30), "the test never let its child exit"
        return 0


@contextlib.contextmanager
def _lane(root, *, closing=lambda: False):
    """The lane's thread answering one child; the child's own end of the channel is the test's thread."""
    child, ended = _Child(), []
    lane = threading.Thread(target=lambda: ended.append(drive_pass.serve(
        child, lambda process: process.signalled.set(), root=root, closing=closing)), daemon=True)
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

    done = _finished(root, "done")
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
    assert lanes.drives.tick(root, REPO, owed_only=True)
    lanes.drives._thread.join(240)
    assert not lanes.drives._thread.is_alive() and lanes.live_children() == []
    assert not done.exists() and works.is_dir() and helper.is_dir()
    row = maintenance_jobs.job(root, "drive_settlement")
    assert row["released"] == 1 and [(hold["class"], hold["count"]) for hold in row["holds"]] == [("related_work_active", 2)], row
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
    assert not works.exists() and not helper.exists(), "nothing kept them once this process said so"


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


@pytest.mark.parametrize("end", ["it vanishes", "it keeps the lock"])
def test_the_lock_comes_back_only_once_the_child_is_gone(root, monkeypatch, end):
    """A child that still runs could yet move the drive its last checks were for."""
    if end == "it keeps the lock":
        monkeypatch.setattr(drive_pass, "HOLD_SEC", 0.05)
    with _lane(root) as (child, server):
        server._ask("enter")
        if end == "it keeps the lock":
            assert child.signalled.wait(30), "a child past its bound is ended"
        child.questions.close()  # its pipes close before its exit is seen
        assert not queue._queue_lock.acquire(timeout=0.3), "given back while the child may still be running"
        child.gone.set()
        assert queue._queue_lock.acquire(timeout=30)
        queue._queue_lock.release()
        child.lane.join(30)
        assert child.ended == [(b"", 0)], "no report came"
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
    assert maintenance_jobs.job(root, "drive_settlement")["last_error"]["class"] == "DrivePassInterrupted"
    drive_pass.run_pass(root)
    assert "last_error" not in maintenance_jobs.job(root, "drive_settlement"), "until a pass is over again"


def test_a_child_that_was_asked_to_end_is_no_failure(root):
    with _lane(root, closing=lambda: True) as (child, _server):
        child.questions.close()
        child.gone.set()
        child.lane.join(30)
    assert "last_error" not in (maintenance_jobs.job(root, "drive_settlement") or {})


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
    assert whole.count("enter") == 1 and whole[whole.index("enter"):] == ["enter", "leave"], "the lock's one answer says it all"
    for limit in range(len(whole)):
        asked.clear()
        drive = _finished(root, "helper", root_task_id="lead", parent_task_id="lead")
        with _lane(root) as (child, _server):
            with pytest.raises(SystemExit):
                _settle(root, "helper", drive, Dying(child.answers, child.questions))
        assert drive.exists() or limit == len(whole) - 1, f"moved without {whole[limit]}"
        task_custody.shutil.rmtree(drive.parent, ignore_errors=True)


def test_an_orphan_does_not_move_what_its_server_gave_the_lock_for(root, monkeypatch):
    """The server dies between its last answer and the move: nothing tells the child, and the next server's lock is another."""
    drive = _finished(root, "helper")
    with _lane(root) as (_child, server):
        from ouroboros.tools import services

        real, proven = services.drive_service_logs_current, []

        def dies(*args):
            proven.append(monkeypatch.setattr(os, "getppid", lambda: 1))
            return real(*args)

        monkeypatch.setattr(services, "drive_service_logs_current", dies)
        outcome = task_custody.settle_child_drive(root, "helper", drive, live=server, guard=server.guard, stop=server.over)
    assert proven and outcome["reason"] == "generation_closed" and drive.is_dir()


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
