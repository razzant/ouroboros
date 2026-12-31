"""#6846: an inline carrier that exits with an error must leave its own admitted row recoverable.

The carrier's finalizer used to release the pseudo-slot unconditionally: a body that raised before
its completion frame left the RUNNING row naming a slot no longer in WORKERS, and the health pass --
which iterates the slots -- saw nothing to reap, so the turn waited forever with no recovery. The
fix retains the MATCHED dead slot only while its own admitted row still matches it, so the health
pass confirms this worker's death and enqueues exactly ONE confirmed_dead_worker for the exact
attempt. The queue then settles that attempt once: the saved terminal when the result store already
holds it, a fail-closed hold when the pause evidence is unreadable -- never a second executor,
never over a row the task_done drain, Stop, a park or a Presence settlement frame already settled
(each of those released the row and the slot together, so the match fails once any has).

The issue's shapes are covered here: normal completion (the slot ends with its thread, no dead job),
a delayed completion frame (the frame's drain release settles the row; the reaper's job publishes
nothing over it), the unreadable-pause fail-closed hold, and Presence's own settlement path (normal
settlement undisturbed; a settlement that already landed is never re-settled by a retained slot).
"""

import queue as stdqueue

import pytest

from ouroboros.task_carrier import EXECUTOR_INLINE_DEGRADED
from ouroboros.task_results import STATUS_FAILED, load_task_result, write_task_result
from supervisor import conversation_lane, inline_carrier, worker_health
from supervisor import queue as queue_module
from supervisor import workers
from tests.test_conversation_lane_degraded import degraded  # noqa: F401 -- fixture
from tests.test_owner_wait_pool import pool as pool  # noqa: F401 -- fixture


class _CaptureBus:
    """The server bus this process's inline frames land on: a list that keeps every frame."""

    def __init__(self):
        self.events = []

    def put(self, event, *args, **kwargs):
        self.events.append(event)

    def empty(self):
        return not self.events

    def get_nowait(self):
        return self.events.pop(0)

    def close(self):
        pass

    def cancel_join_thread(self):
        pass


def _task_done_frames(bus, task_id):
    return [e for e in bus.events if e.get("type") == "task_done" and e.get("task_id") == task_id]


def _admit_reserved(task_id, *, presence=False):
    """A synthetic admitted chat turn, reserved for the inline executor (the lane's dispatch shape)."""
    task = {"id": task_id, "chat_id": 1, "text": "hello", "metadata": {}}
    if presence:
        task["_presence_turn"] = True
    with workers._queue_lock:
        meta = conversation_lane.admit_turn(task, chat_id=1, client_message_id=f"cm-{task_id}", reserved=True)
    assert meta["_unpublished"] and meta["_inline_bind"]
    assert conversation_lane.publish_awaiting_rows() and "_unpublished" not in meta
    return meta


def _start_inline(meta):
    with workers._queue_lock:
        return inline_carrier.start_inline_turn(meta, executor=EXECUTOR_INLINE_DEGRADED, reason="test-6846")


def _await_inline(slot):
    slot.proc.join(10)
    assert not slot.proc.is_alive()


def _health_pass_jobs():
    """One health tick under Q; every confirmed_dead_worker job it handed the reaper."""
    with workers._queue_lock:
        worker_health._ensure_workers_healthy_locked(queue_module)
    jobs = []
    while True:
        try:
            jobs.append(queue_module._reap_queue.get_nowait())
        except stdqueue.Empty:
            return jobs


def _drain_releases_row(task_id, wid):
    """The task_done drain's row release, verbatim (events_task_done._finish_task_done_dispatch):
    the terminal's dispatch pops the row, and frees a slot only when it is not reaping (a reaping
    slot is owned by the reaper or an in-flight custody; its owner releases it)."""
    with workers._queue_lock:
        workers.RUNNING.pop(task_id, None)
        slot = workers.WORKERS.get(wid)
        if slot is not None and slot.busy_task_id == task_id and not getattr(slot, "reaping", False):
            slot.busy_task_id = None


def test_an_inline_error_exit_leaves_the_health_pass_its_matched_dead_slot(degraded, monkeypatch):
    """#6846's repro, verbatim: an admitted turn's body raises before its completion frame; the thread
    ends; the health pass runs. The store can only say running (the pause read succeeded and nothing
    recorded a terminal), and the pass must enqueue exactly ONE confirmed_dead_worker for that exact
    attempt: the retained pseudo-slot is what the pass iterates. On the base the finalizer removed the
    slot unconditionally, the pass saw no dead worker, and the turn waited forever."""

    def handle(task):
        raise RuntimeError("the body died before any completion frame")

    monkeypatch.setattr(degraded.actor, "handle_task", handle)
    meta = _admit_reserved("t-6846-repro")
    write_task_result(degraded.root, "t-6846-repro", "running", result="")
    slot = _start_inline(meta)
    _await_inline(slot)
    assert slot.proc.exitcode == 1
    assert workers.RUNNING["t-6846-repro"] is meta  # the row never settled: the orphan this issue names
    [job] = _health_pass_jobs()
    assert job["kind"] == "confirmed_dead_worker"
    assert job["task_id"] == "t-6846-repro" and job["worker_id"] == slot.wid and job["meta"] is meta
    assert job["attempt"] == 1 and job["worker"] is slot
    assert workers.WORKERS.get(slot.wid) is slot and slot.reaping  # the pass claimed it for the reaper
    assert _health_pass_jobs() == []  # one death, one job: the second tick sees a reaping slot


def test_the_error_exit_attempt_settles_once_from_its_saved_terminal(degraded, monkeypatch):
    """The issue's first shape: the attempt's own exception handling already recorded its terminal (the
    store says failed), and the body still exited with an error. The health pass enqueues the exact
    attempt once; the reaper settles it from the saved bytes -- the saved status and reason ride the one
    task_done, the store is never overwritten, nothing is re-admitted, and the dead slot retires. The
    terminal's drain release is idempotent over the row."""

    def handle(task):
        write_task_result(degraded.root, task["id"], STATUS_FAILED,
                          reason_code="task_exception", result="the attempt's own exception terminal")
        raise RuntimeError("the body exited after recording its terminal")

    monkeypatch.setattr(degraded.actor, "handle_task", handle)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda *_a: None)
    bus = _CaptureBus()
    monkeypatch.setattr(workers, "get_event_q", lambda *a, **k: bus)
    meta = _admit_reserved("t-6846-saved")
    write_task_result(degraded.root, "t-6846-saved", "running", result="")
    slot = _start_inline(meta)
    _await_inline(slot)
    assert slot.proc.exitcode == 1
    [job] = _health_pass_jobs()
    assert job["task_id"] == "t-6846-saved" and job["worker_id"] == slot.wid and job["meta"] is meta

    worker_health.recover_confirmed_dead_worker(job)

    done = _task_done_frames(bus, "t-6846-saved")
    assert [(e["status"], e["reason_code"]) for e in done] == [("failed", "task_exception")]
    stored = load_task_result(degraded.root, "t-6846-saved")
    assert (stored["status"], stored["reason_code"]) == ("failed", "task_exception")  # never overwritten
    assert not [p for p in workers.PENDING if p.get("id") == "t-6846-saved"]  # no retry of the attempt
    assert slot.wid not in workers.WORKERS  # the dead pseudo-slot retired; no second executor awaits
    _drain_releases_row("t-6846-saved", slot.wid)
    assert "t-6846-saved" not in workers.RUNNING  # the one terminal released the row
    assert _health_pass_jobs() == []


def test_an_error_exit_with_unreadable_pause_evidence_holds_fail_closed(degraded, monkeypatch):
    """The issue's second shape: the pause read also failed, so nothing recorded a terminal and the
    store still says running. The health pass enqueues the exact attempt once; the reaper cannot prove
    the absence of saved work, so it raises TerminalFileRecoveryPending -- the fail-closed hold the
    reaper loop defers: the row stays, the attempt is never re-admitted, and no second job is enqueued
    while the hold stands."""
    from ouroboros import budget_pause
    from supervisor.task_reaper import TerminalFileRecoveryPending

    def unreadable(*_a, **_k):
        raise OSError("the pause evidence cannot be read")

    monkeypatch.setattr(budget_pause, "budget_pause_row", unreadable)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda *_a: None)

    def handle(task):
        raise RuntimeError("the body died before any completion frame")

    monkeypatch.setattr(degraded.actor, "handle_task", handle)
    meta = _admit_reserved("t-6846-pause-unknown")
    write_task_result(degraded.root, "t-6846-pause-unknown", "running", result="")
    slot = _start_inline(meta)
    _await_inline(slot)
    assert slot.proc.exitcode == 1
    assert load_task_result(degraded.root, "t-6846-pause-unknown")["status"] == "running"
    [job] = _health_pass_jobs()
    assert job["task_id"] == "t-6846-pause-unknown" and job["worker_id"] == slot.wid and job["meta"] is meta
    with pytest.raises(TerminalFileRecoveryPending):
        worker_health.recover_confirmed_dead_worker(job)
    assert workers.RUNNING["t-6846-pause-unknown"] is meta  # held, never re-admitted
    assert not [p for p in workers.PENDING if p.get("id") == "t-6846-pause-unknown"]
    assert slot.wid in workers.WORKERS  # the hold keeps the slot for the deferred job
    assert _health_pass_jobs() == []  # one death, one job: the reaping slot is not re-enqueued


def test_a_normal_inline_completion_ends_its_slot_and_enqueues_no_recovery(degraded, monkeypatch):
    """The guard: a carrier that completes without an error ends its pseudo-slot with its thread exactly
    as before the fix, the completion frame is published, and the health pass enqueues no recovery for
    the settled turn."""
    bus = _CaptureBus()
    monkeypatch.setattr(workers, "get_event_q", lambda *a, **k: bus)
    meta = _admit_reserved("t-6846-normal")
    write_task_result(degraded.root, "t-6846-normal", "running", result="")
    slot = _start_inline(meta)
    _await_inline(slot)
    assert slot.proc.exitcode == 0
    assert slot.wid not in workers.WORKERS  # the pseudo-slot ends with its thread
    assert _health_pass_jobs() == []
    assert [e["status"] for e in _task_done_frames(bus, "t-6846-normal")] == ["completed"]


def test_a_delayed_completion_frame_settles_the_attempt_once(degraded, monkeypatch):
    """The delayed frame: the attempt recorded its terminal and published the completion frame, then the
    body still exited with an error before its finalizer could confirm the row's end. The health pass
    enqueues the exact attempt; the frame's drain release lands first and pops the row; the reaper's job
    then finds the row gone: it publishes nothing (the delivery is not duplicated), releases its slot
    and retires it."""
    from supervisor import worker_process

    def fake_run(agent, task, *, wid, out_q, repo_dir, drive_root, on_failure=None):
        write_task_result(degraded.root, task["id"], "completed", result="the attempt's own answer")
        out_q.put({"type": "task_done", "task_id": task["id"], "chat_id": task["chat_id"], "status": "completed"})
        raise RuntimeError("the body exited after its completion frame was in flight")

    monkeypatch.setattr(worker_process, "run_worker_task", fake_run)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda *_a: None)
    bus = _CaptureBus()
    monkeypatch.setattr(workers, "get_event_q", lambda *a, **k: bus)
    meta = _admit_reserved("t-6846-delayed")
    write_task_result(degraded.root, "t-6846-delayed", "running", result="")
    slot = _start_inline(meta)
    _await_inline(slot)
    assert slot.proc.exitcode == 1
    assert workers.RUNNING["t-6846-delayed"] is meta  # the drain has not run yet: the frame is in flight
    [job] = _health_pass_jobs()
    assert job["task_id"] == "t-6846-delayed" and job["worker_id"] == slot.wid and job["meta"] is meta

    _drain_releases_row("t-6846-delayed", slot.wid)  # the delayed frame's dispatch pops the row first
    assert "t-6846-delayed" not in workers.RUNNING
    worker_health.recover_confirmed_dead_worker(job)

    assert len(_task_done_frames(bus, "t-6846-delayed")) == 1  # only the frame the attempt itself published
    assert load_task_result(degraded.root, "t-6846-delayed")["status"] == "completed"  # never overwritten
    assert slot.wid not in workers.WORKERS and slot.busy_task_id is None  # the job released its slot, said nothing
    assert _health_pass_jobs() == []


def test_a_presence_turns_own_settlement_is_undisturbed(degraded, monkeypatch):
    """Presence's own settlement path: a normal Presence completion publishes its one
    presence_turn_settled frame -- the frame the Host resolves its waiter and the row from -- and the
    negative pseudo-slot ends with its thread exactly as before the fix. The fix retains nothing over a
    carrier that ended without an error, and the health pass enqueues no recovery."""
    from supervisor import worker_process

    def fake_run(agent, task, *, wid, out_q, repo_dir, drive_root, on_failure=None):
        out_q.put({"type": "presence_turn_settled", "task_id": task["id"], "chat_id": task["chat_id"],
                   "status": "completed"})
        return []

    monkeypatch.setattr(worker_process, "run_worker_task", fake_run)
    bus = _CaptureBus()
    monkeypatch.setattr(workers, "get_event_q", lambda *a, **k: bus)
    meta = _admit_reserved("t-6846-presence-ok", presence=True)
    write_task_result(degraded.root, "t-6846-presence-ok", "running", result="")
    slot = _start_inline(meta)
    _await_inline(slot)
    assert slot.proc.exitcode == 0 and slot.wid < 0  # the Host's negative pseudo-slot
    assert slot.wid not in workers.WORKERS
    assert [e["type"] for e in bus.events if e.get("task_id") == "t-6846-presence-ok"] == ["presence_turn_settled"]
    assert _health_pass_jobs() == []


def test_an_error_exited_presence_carrier_keeps_its_negative_slot_for_one_job(degraded, monkeypatch):
    """The same fix reaches Presence: a Presence carrier that exits with an error before its settlement
    frame keeps its negative pseudo-slot while its row still matches, and the health pass enqueues
    exactly one confirmed_dead_worker for that exact attempt -- the queue's one settlement for it. (The
    full crash policy for a dead Presence carrier is the reaper's existing behavior; this test is the
    fix's own boundary: the pass sees the death and hands it over exactly once.)"""
    from supervisor import worker_process

    def fake_run(agent, task, *, wid, out_q, repo_dir, drive_root, on_failure=None):
        raise RuntimeError("the Presence carrier exited before its settlement frame")

    monkeypatch.setattr(worker_process, "run_worker_task", fake_run)
    meta = _admit_reserved("t-6846-presence-dead", presence=True)
    write_task_result(degraded.root, "t-6846-presence-dead", "running", result="")
    slot = _start_inline(meta)
    _await_inline(slot)
    assert slot.proc.exitcode == 1 and slot.wid < 0
    assert workers.WORKERS.get(slot.wid) is slot  # retained: the health pass must see it
    [job] = _health_pass_jobs()
    assert (job["kind"], job["task_id"], job["worker_id"], job["meta"], job["attempt"]) == (
        "confirmed_dead_worker", "t-6846-presence-dead", slot.wid, meta, 1)
    assert slot.reaping
    assert _health_pass_jobs() == []


def test_a_settled_presence_row_is_never_re_settled_by_a_retained_slot(degraded, monkeypatch):
    """The intersection: the Presence settlement frame lands -- its handler releases the row and the slot
    together -- and the body still exits with an error. The carrier's match fails over the gone row, so
    it leaves its slot as before: no retained slot, no dead job, no second settlement over a turn
    Presence already settled."""
    from supervisor import worker_process

    def fake_run(agent, task, *, wid, out_q, repo_dir, drive_root, on_failure=None):
        with workers._queue_lock:  # what handle_presence_turn_settled does with the row and slot together
            workers.RUNNING.pop(task["id"], None)
            held = workers.WORKERS.get(wid)
            if held is not None and held.busy_task_id == task["id"]:
                held.busy_task_id = None
        raise RuntimeError("the body exited after its settlement frame was published")

    monkeypatch.setattr(worker_process, "run_worker_task", fake_run)
    meta = _admit_reserved("t-6846-presence-settled", presence=True)
    write_task_result(degraded.root, "t-6846-presence-settled", "running", result="")
    slot = _start_inline(meta)
    _await_inline(slot)
    assert slot.proc.exitcode == 1
    assert slot.wid not in workers.WORKERS  # left as before: the row was already settled
    assert "t-6846-presence-settled" not in workers.RUNNING
    assert _health_pass_jobs() == []
