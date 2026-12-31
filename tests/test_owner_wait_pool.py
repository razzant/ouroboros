"""A required wait keeps its process and task; its return continues there, without a grant of capacity."""

import datetime as dt
import json
import queue as stdqueue
import time
from types import SimpleNamespace

import pytest

from ouroboros.artifacts import store_actor_source_bytes
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.host_memory import MemorySnapshot
from supervisor import pool_admission, queue, worker_owner_wait, worker_pool_lifecycle, workers
from tests._owner_wait_helpers import park
from tests.worker_pool_support import affirm_ready

GIB = 2 ** 30


class Process:
    def __init__(self, pid):
        self.pid, self.alive, self.exitcode = pid, True, None

    def is_alive(self):
        return self.alive

    def start(self):
        assert not queue._queue_lock._is_owned(), "process.start inherited the queue lock"

    def join(self, timeout=None):
        pass


class InputQueue(stdqueue.Queue):
    def close(self):
        self.closed = True

    def cancel_join_thread(self):
        pass


@pytest.fixture
def pool(tmp_path, monkeypatch):
    running, pending, slots = {}, [], {}
    for module in (workers, queue):
        monkeypatch.setattr(module, "DRIVE_ROOT", tmp_path)
        monkeypatch.setattr(module, "RUNNING", running)
        monkeypatch.setattr(module, "PENDING", pending)
    monkeypatch.setattr(queue, "QUEUE_SNAPSHOT_PATH", tmp_path / "state/queue_snapshot.json")
    monkeypatch.setattr(queue, "ACCEPTANCE_FENCES", {})
    monkeypatch.setattr(queue, "BUDGET_ROOT_FENCES", {})
    monkeypatch.setattr(queue, "_reap_queue", stdqueue.Queue())
    monkeypatch.setattr(workers, "WORKERS", slots)
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "1")  # the owner's cap on acting tasks
    # A roomy machine (64 GiB, 48 available) and workers of half a GiB: memory admits; the cap decides.
    monkeypatch.setattr(pool_admission, "physical_memory", lambda: MemorySnapshot(64 * GIB, 48 * GIB))
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "")
    monkeypatch.setattr(workers, "repo_writer_task_allowed", lambda task: True)
    monkeypatch.setattr(workers, "load_state", lambda: {})
    monkeypatch.setattr(worker_pool_lifecycle, "_measure_worker_births", lambda _slots: None)
    monkeypatch.setattr(worker_pool_lifecycle, "threading", SimpleNamespace(
        Thread=lambda **kw: SimpleNamespace(start=lambda: None)))
    monkeypatch.setattr(workers, "get_event_q", InputQueue)
    created = []

    def make_process(**kwargs):
        process = Process(1000 + len(created))
        created.append(process)
        return process

    monkeypatch.setattr(workers, "_get_ctx", lambda: SimpleNamespace(Queue=InputQueue, Process=make_process))

    def kill(pid, **kwargs):
        for worker in slots.values():
            if worker.proc.pid == pid:
                worker.proc.alive = False
                worker.proc.exitcode = 0

    for module in (workers, worker_pool_lifecycle):  # both call it by a name of their own
        monkeypatch.setattr(module, "kill_worker_tree", kill)
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(workers, "repo_writer_admission_closed", lambda: "")
    root_task = {"id": "owner", "type": "task", "chat_id": 1, "_attempt": 3, "text": "work"}
    original = workers.Worker(0, Process(42), InputQueue(), busy_task_id="owner")
    affirm_ready(original)
    original.rss = {"rss_bytes": GIB // 2, "rss_measure": "current"}  # its own size, from its task's heartbeat
    slots[0] = original
    # The project pool's own growth and retirement are read here; the conversation lane's
    # spare and its replenishment are ``tests/test_conversation_lane_pool.py``'s (4A).
    from supervisor import conversation_lane
    monkeypatch.setattr(conversation_lane, "reconcile_conversation_lane", lambda: None)
    started = time.time() - 4000
    running["owner"] = {"task": root_task, "worker_id": 0, "attempt": 3,
                        "started_at": started, "last_heartbeat_at": time.time()}
    write_task_result(tmp_path, "owner", "running", result="prepared", total_rounds=7)
    source = store_actor_source_bytes(tmp_path, "owner", category="context_checkpoints",
                                     source_id="wait", data=b'{"effects":"done"}', extension="json")
    wait = {"wait_id": "wait", "task_attempt": 3, "reason": "owner", "quiz_id": "quiz", "source_ref": source,
            "execution_drive_root": str(tmp_path), "started_at": started}
    event = {"type": "owner_wait", "task_id": "owner", "worker_id": 0, "pid": 42,
             "task_attempt": 3, "wait_id": "wait", "phase": "park", "checkpoint": wait}
    return SimpleNamespace(root=tmp_path, original=original, meta=running["owner"],
                           event=event, wait=wait, created=created)


def maintain_capacity(demand: int = 0):
    """``demand``: queued work the pass chose and no idle worker took; growth buys only that (4A), never a spare,
    as the pass's reading of the (stubbed) machine admits it."""
    worker_owner_wait.grant_warm_returns()
    worker_pool_lifecycle.reconcile_worker_capacity(lambda: demand, pool_admission.read())


def test_park_is_durable_before_ack_and_preserves_running_ownership(pool):
    park(pool)
    saved = load_task_result(pool.root, "owner")
    snap = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text())
    assert saved["status"] == "running" and saved["total_rounds"] == 7
    assert saved["owner_wait"] == {**pool.wait, "state": "waiting"}
    assert workers.RUNNING["owner"] is pool.meta
    assert workers.WORKERS[0] is pool.original and pool.original.busy_task_id == "owner"
    assert snap["running"][0]["owner_wait"] == saved["owner_wait"]
    assert snap["acting_worker_count"] == 0 and snap["parked_worker_count"] == 1  # it waits, it does not act
    assert snap["running_count"] == 1 and not workers.PENDING


def test_a_park_stands_on_its_store_commit_and_marks_the_queue_outside_q(pool, monkeypatch):
    """The park's authority is the task result (every restore reader takes the wait from it); the queue is
    marked, never published as a barrier, so a publication that fails or is late neither refuses the park nor
    withholds the lent capacity: the tick publishes the row (a crash before it restores from the store, the
    kill-after-each-step proof in tests/test_queue_publication_revision.py). The store write itself runs
    outside Q; only memory changes under it."""
    marks, writes = [], []
    real_write = worker_owner_wait.set_owner_wait

    def write(*args, **kwargs):
        writes.append(queue._queue_lock._is_owned())
        return real_write(*args, **kwargs)

    monkeypatch.setattr(worker_owner_wait, "set_owner_wait", write)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **kw: marks.append(kw["reason"]) or False)
    monkeypatch.setattr(queue, "publish_queue_snapshot", lambda **kw: pytest.fail("a park publishes no barrier"))
    worker_owner_wait.handle_owner_wait(pool.event, workers)
    assert pool.original.in_q.get_nowait()["phase"] == "parked"
    assert not pool.original.active_capacity and not pool.created
    assert writes == [False], "the durable park is written outside Q"
    assert marks == ["owner_wait_parked"]
    assert load_task_result(pool.root, "owner")["owner_wait"] == {**pool.wait, "state": "waiting"}
    assert workers.RUNNING["owner"]["owner_wait"]["state"] == "waiting"


def test_a_store_write_failure_refuses_the_park(pool, monkeypatch):
    def fail(*_a, **_k):
        raise OSError("state unavailable")

    monkeypatch.setattr(worker_owner_wait, "set_owner_wait", fail)
    worker_owner_wait.handle_owner_wait(pool.event, workers)
    assert pool.original.in_q.get_nowait()["phase"] == "refused"
    assert pool.original.active_capacity and not pool.created
    assert not load_task_result(pool.root, "owner").get("owner_wait")


def test_a_park_whose_stack_moved_on_during_the_write_acknowledges_nothing(pool, monkeypatch):
    """Between the two holds the row may leave RUNNING (a Stop's custody took it): the written park stands in
    the store as saved work, nothing lends capacity, no acknowledgement reaches a stack that is gone."""
    real_write = worker_owner_wait.set_owner_wait

    def write_then_stop(*args, **kwargs):
        written = real_write(*args, **kwargs)
        workers.RUNNING.pop("owner")
        return written

    monkeypatch.setattr(worker_owner_wait, "set_owner_wait", write_then_stop)
    worker_owner_wait.handle_owner_wait(pool.event, workers)
    assert pool.original.in_q.empty() and pool.original.active_capacity
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "waiting"


def test_a_warm_return_continues_on_its_own_process_past_the_cap_and_stops_nobody(pool, monkeypatch):
    """The one return rule (D8): with the owner's cap (1) taken by another acting task, the parked author's wake is
    granted on its own worker at once: no idle process is held, silenced or retired for it, and the overshoot is
    visible in the counts. Its row, attempt and clock are the same stack's; nothing is requeued."""
    from supervisor.queue_publication import _pool_counts

    park(pool)
    maintain_capacity(demand=1)  # the parked author acts no more: the cap lets one process start for other work
    replacement = workers.WORKERS[1]
    assert replacement.reaping and replacement.active_capacity
    assert pool.original is workers.WORKERS[0] and len(pool.created) == 1
    replacement.reaping = False
    affirm_ready(replacement)
    replacement.busy_task_id = "independent"
    workers.RUNNING["independent"] = {"task": {"id": "independent", "type": "task"}, "worker_id": 1, "attempt": 1}
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume"}, workers)
    maintain_capacity()
    grant = pool.original.in_q.get_nowait()
    assert grant == {"type": "owner_wait", "task_id": "owner", "task_attempt": 3,
                     "wait_id": "wait", "phase": "resume_granted"}
    assert pool.original.active_capacity and workers.RUNNING["owner"] is pool.meta
    assert pool.meta["started_at"] == pool.wait["started_at"] and pool.meta["attempt"] == 3
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "resumed"
    assert replacement.in_q.empty() and not replacement.retiring and replacement.proc.is_alive()
    counts = _pool_counts()
    assert (counts["max_workers"], counts["acting_worker_count"]) == (1, 2), "the overshoot is visible"
    assert not workers.PENDING and len(pool.created) == 1
    # Late duplicate transport cannot re-park an already consumed wait.
    worker_owner_wait.handle_owner_wait(pool.event, workers)
    assert pool.original.active_capacity and pool.original.in_q.empty()
    # The other direction: the same wake without its authority (a hard Stop's intent) is not granted.
    pool.meta["owner_wait"] = {**pool.meta["owner_wait"], "state": "waiting"}
    pool.original.active_capacity, pool.meta["owner_wait_resume_requested"] = False, True
    monkeypatch.setattr(worker_owner_wait, "_resume_authority_allowed", lambda *a: False)
    maintain_capacity()
    assert pool.original.in_q.empty() and not pool.original.active_capacity


def test_answered_inline_turn_releases_the_writer_after_project_exhaustion(tmp_path, monkeypatch):
    """The actual server thread must finish, even if Apply first meets it waiting for its grant."""
    from ouroboros.agent import OuroborosAgent
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.owner_mailbox import KIND_QUIZ_ANSWER, write_owner_message
    from ouroboros.owner_wait import wait_after_tools
    from ouroboros.task_carrier import EXECUTOR_INLINE_DEGRADED, LANE_CONVERSATION, LANE_PROJECT
    from supervisor import active_activity, conversation_lane, workspace_preparation
    from supervisor.worker_process import WORKER_CUSTODY_FAILED
    from tests.conversation_carrier_support import isolate_lane_pool

    events, finished = InputQueue(), []
    isolate_lane_pool(monkeypatch, tmp_path, spares=0, event_q=events)
    generation = workspace_preparation.PreparationGeneration()
    monkeypatch.setattr(workspace_preparation, "_CURRENT", [generation])
    monkeypatch.setattr(active_activity, "_DIRECT_ACTIVITY_REGISTRY", active_activity.DirectActivityRegistry())
    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", id(workers.WORKERS))
    monkeypatch.setattr(workers, "load_state", lambda: {})
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **kw: None)
    monkeypatch.setattr(workers, "remember_launch_groups", lambda *a, **kw: "")
    monkeypatch.setattr(workers, "_reconcile_review_owners", lambda *_: None)
    monkeypatch.setattr(workers, "_LAST_WORKER_EXIT_CENSUS", None)
    for module in (workers, worker_pool_lifecycle):
        monkeypatch.setattr(module, "kill_worker_tree", lambda *a, **kw: True)
    monkeypatch.setattr(worker_pool_lifecycle, "_spawn_worker_slot", lambda *a, **kw: pytest.fail("unexpected spawn"))
    ctx = SimpleNamespace(task_id="turn", task_attempt=1, drive_root=tmp_path, budget_drive_root=tmp_path,
                          pending_events=[], _owner_wait_requested="q1")

    def run(task):
        assert OuroborosAgent._persist_running_record(actor, task)
        ctx.owner_wait_callback = actor.owner_wait_callback
        wait_after_tools(ctx, [], {}, {}, 1, [], set())
        finished.append(task["id"])
        return []

    actor = SimpleNamespace(handle_task=run, env=SimpleNamespace(drive_root=tmp_path, drive_path=tmp_path.joinpath))
    monkeypatch.setattr(workers, "_get_chat_agent", lambda: actor)

    def exhaust(wid, lane):
        proc = Process(2147483200 + wid)
        proc.alive, proc.exitcode = False, WORKER_CUSTODY_FAILED
        slot = workers.Worker(wid, proc, InputQueue(), lane=lane, booting=True, reaping=True, process_birth="fake")
        workers.WORKERS[wid] = slot
        worker_pool_lifecycle._verify_worker_sha_after_spawn(
            {wid: slot}, worker_pool_lifecycle.events_log_cursor(), worker_pool_lifecycle.WORKER_READY_MAX_ATTEMPTS)
        assert slot.readiness_exhausted

    def next_wait():
        while (frame := events.get(timeout=30))["type"] != "owner_wait":
            pass
        return frame

    exhaust(1, LANE_CONVERSATION)
    task = {"id": ctx.task_id, "type": "task", "chat_id": 1, "text": "Ask me", "_is_direct_chat": True}
    with queue._queue_lock, workers._repo_writer_gate_lock:
        meta = conversation_lane.admit_turn(task, chat_id=1, reply_expected=True)
    conversation_lane.dispatch_admitted_turn(meta)
    slot = workers.WORKERS[meta["worker_id"]]
    parked = None
    try:
        parked = next_wait()
        assert slot.executor == EXECUTOR_INLINE_DEGRADED and parked["phase"] == "park"
        worker_owner_wait.handle_owner_wait(parked, workers)
        exhaust(0, LANE_PROJECT)
        assert workers._WORKER_POOL_DISABLED_REASON == "worker_readiness_exhausted" and 0 not in workers.WORKERS
        assert write_owner_message(tmp_path, "Yes", ctx.task_id,
                                   msg_id=f"quiz_answer:{ctx.task_id}:q1", kind=KIND_QUIZ_ANSWER)
        wake = next_wait()
        assert wake["phase"] == "resume" and wake["resume_reason"] == "answer"
        worker_owner_wait.handle_owner_wait(wake, workers)
        undo = workers.begin_repo_writer_drain("managed_update:smart", "apply")
        try:
            workers.assign_tasks()
            assert generation.wait_idle(5) and meta["owner_wait_resume_requested"]
            assert workers.drain_repo_writers(0) == [ctx.task_id]
        finally:
            undo()
        workers.assign_tasks()
        assert generation.wait_idle(10) and meta["owner_wait"]["state"] == "resumed"
        slot.proc.join(10)
        assert finished == [ctx.task_id] and slot.wid not in workers.WORKERS
        assert load_task_result(tmp_path, ctx.task_id)["owner_wait"]["resume_reason"] == "answer"
        assert workers.drain_repo_writers(0) == [] and not workers.PENDING
    finally:
        if slot.proc.is_alive():
            if parked is None:
                request_cancel(tmp_path, ctx.task_id)  # before the park ACK the worker polls Stop
            else:
                slot.in_q.put({**parked, "phase": "refused"})
            slot.proc.join(10)


@pytest.mark.parametrize("stopped", [False, True])
def test_conversation_worker_can_park_and_resume_under_the_project_fence(pool, monkeypatch, stopped):
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.task_carrier import LANE_CONVERSATION

    pool.original.lane = pool.meta["lane"] = LANE_CONVERSATION
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "worker_readiness_exhausted")
    park(pool)
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume", "resume_reason": "answer"}, workers)
    if stopped:
        request_cancel(pool.root, "owner", source="owner")
    worker_owner_wait.grant_warm_returns()
    assert pool.original.active_capacity is not stopped
    assert pool.original.in_q.empty() is stopped
    if not stopped:
        assert pool.original.in_q.get_nowait()["phase"] == "resume_granted"


@pytest.mark.parametrize("fence", ["project", "managed_update", "panic", "returns", "reaping"])
def test_stop_between_warm_grant_and_delivery_keeps_the_wait(pool, monkeypatch, fence):
    from ouroboros import server_control
    from ouroboros.task_carrier import LANE_CONVERSATION

    if fence != "project":
        pool.original.lane = pool.meta["lane"] = LANE_CONVERSATION
        monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "worker_readiness_exhausted")
    park(pool)
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume"}, workers)
    write = worker_owner_wait.set_owner_wait
    states = []

    def stop_after_write(root, task_id, wait, **kw):
        result = write(root, task_id, wait, **kw)
        states.append(result["state"])
        if fence == "panic":
            monkeypatch.setattr(server_control, "_restart_stop_requested", True)
        elif fence == "returns":
            queue.RETURNS_NAMED["door"] = "owner_restart"
        elif fence == "reaping":
            pool.original.reaping = True
        else:
            workers._WORKER_POOL_DISABLED_REASON = "worker_readiness_exhausted" if fence == "project" else fence
        return result

    monkeypatch.setattr(worker_owner_wait, "set_owner_wait", stop_after_write)
    worker_owner_wait.grant_warm_returns()
    assert states == ["resumed", "waiting"]
    assert pool.original.in_q.empty() and not pool.original.active_capacity
    assert pool.meta["owner_wait_resume_requested"] and not pool.meta.get("_resume_claim")
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "waiting"


@pytest.mark.parametrize("field,value", [("pid", 43), ("task_attempt", 2), ("worker_id", 9)])
def test_foreign_or_stale_event_does_not_park(pool, field, value):
    worker_owner_wait.handle_owner_wait({**pool.event, field: value}, workers)
    assert pool.original.active_capacity and pool.original.in_q.empty()
    assert not load_task_result(pool.root, "owner").get("owner_wait")


def test_dead_parked_worker_is_removed_without_respawn(pool):
    park(pool)
    maintain_capacity(demand=1)
    replacement = workers.WORKERS[1]
    pool.original.proc.alive = False
    assert workers.respawn_worker(0)
    assert workers.WORKERS == {1: replacement} and len(pool.created) == 1


@pytest.mark.parametrize("hard_axis", [None, "deadline", "absolute_ceiling"])
def test_owner_wait_spares_only_idle_timeout(pool, monkeypatch, hard_axis):
    park(pool)
    monkeypatch.setattr(queue, "get_task_idle_timeout_sec", lambda: 10)
    monkeypatch.setattr(queue, "get_task_abs_ceiling_sec", lambda: 1000 if hard_axis == "absolute_ceiling" else 10000)
    monkeypatch.setattr(queue, "FINALIZATION_GRACE_SEC", 0)
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    reaps = stdqueue.Queue()
    monkeypatch.setattr(queue, "_reap_queue", reaps)
    if hard_axis == "deadline":
        pool.meta["task"]["deadline_at"] = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=1)).isoformat()
    queue._enforce_task_timeouts_locked(workers, time.time(), 0, {})
    if hard_axis:
        job = reaps.get_nowait()
        assert job["terminal_reason"] == hard_axis and not {"will_retry", "retry_task_id"} & set(job)
    else:
        assert reaps.empty() and "owner" in workers.RUNNING


@pytest.mark.parametrize("prior_stamp_ahead", [False, True])
def test_a_grant_stands_on_its_store_commit_and_marks_the_queue(pool, monkeypatch, prior_stamp_ahead):
    """The grant's authority is the store's ``resumed`` row: a failed or late publication withholds nothing;
    the second hold is memory only, and the mark lets the tick publish the row."""
    park(pool)
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume"}, workers)
    marks = []
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **kw: marks.append(kw["reason"]) or False)
    monkeypatch.setattr(queue, "publish_queue_snapshot", lambda **kw: pytest.fail("a grant publishes no barrier"))
    before = time.time()
    if prior_stamp_ahead:  # a progress frame was handled before the wall clock stepped back
        pool.meta["last_progress_at"] = before + 3600.0
    maintain_capacity()
    assert pool.original.active_capacity and pool.original.in_q.get_nowait()["phase"] == "resume_granted"
    assert marks == ["owner_wait_resumed"]
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "resumed"
    assert before <= pool.meta["last_progress_at"] <= time.time()  # a future watermark cannot hide the grant


def test_ordinary_pool_does_not_grow_to_configured_max(pool, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "10")
    maintain_capacity()
    assert set(workers.WORKERS) == {0} and not pool.created


@pytest.mark.parametrize("failure", ["state", "command"])
def test_a_failed_grant_rolls_the_return_back_whatever_the_pool_holds(pool, monkeypatch, failure):
    """Beside an exhausted replacement (nothing is reclaimed from it any more), a grant whose store write or command
    fails leaves the stack parked with its wait ``waiting``, in memory and in the store; the next tick asks again."""
    park(pool)
    maintain_capacity(demand=1)
    replacement = workers.WORKERS[1]
    replacement.proc.alive, replacement.readiness_exhausted = False, True
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume"}, workers)
    if failure == "state":
        original = worker_owner_wait.set_owner_wait
        calls = []

        def fail_first(*a, **k):
            calls.append(True)
            if len(calls) == 1:
                raise OSError("state unavailable")
            return original(*a, **k)

        monkeypatch.setattr(worker_owner_wait, "set_owner_wait", fail_first)
    else:
        def fail_command(*a, **k):
            raise OSError("command unavailable")
        monkeypatch.setattr(worker_owner_wait, "_command", fail_command)
    maintain_capacity()
    assert not pool.original.active_capacity and replacement.active_capacity
    assert len(pool.created) == 1 and workers.WORKERS[1] is replacement
    assert pool.original.in_q.empty() and pool.meta["owner_wait"]["state"] == "waiting"
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "waiting"
    if failure == "state":  # the other direction: the next tick's grant lands on the same worker
        maintain_capacity()
        assert pool.original.active_capacity and pool.original.in_q.get_nowait()["phase"] == "resume_granted"
        assert workers.WORKERS[1] is replacement and len(pool.created) == 1


def test_wait_lends_capacity_to_real_assignment(pool, monkeypatch):
    from supervisor import evolution_lifecycle, state

    monkeypatch.setattr(state, "budget_remaining", lambda *args, **kwargs: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    workers.PENDING.append({"id": "independent", "type": "task", "chat_id": 1, "text": "other work"})
    park(pool)
    workers.assign_tasks()
    assert "independent" not in workers.RUNNING  # New slot still awaits readiness.
    replacement = workers.WORKERS[1]
    replacement.reaping = False
    affirm_ready(replacement)
    workers.assign_tasks()
    assert replacement.in_q.get_nowait()["id"] == "independent"
    assert workers.RUNNING["independent"]["worker_id"] == 1
    assert workers.RUNNING["owner"] is pool.meta
    assert pool.original.in_q.empty() and not workers.PENDING


@pytest.mark.parametrize("policy,granted", [("immediate", False), ("finalize_then_cancel", True)])
def test_stop_policy_keeps_its_authority_at_resume(pool, monkeypatch, policy, granted):
    from ouroboros import cancel_intents

    park(pool)
    maintain_capacity(demand=1)
    replacement = workers.WORKERS[1]
    replacement.reaping = False
    affirm_ready(replacement)
    monkeypatch.setattr(cancel_intents, "active_intents",
                        lambda *a, **k: {"owner": {"stop_policy": policy}})
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume"}, workers)
    maintain_capacity()
    assert pool.original.active_capacity is granted
    assert pool.original.in_q.empty() is not granted
    assert replacement.proc.is_alive() and not replacement.retiring  # no return retires an idle process


@pytest.mark.parametrize("queued", [False, True])
def test_parked_crash_terminalizes_without_replaying_completed_effects(pool, monkeypatch, queued):
    from ouroboros import delegate_recovery, owner_quiz

    owner_quiz.record_asked(pool.root, "owner", quiz_id="quiz", question="Proceed?", options=[],
                            wait_for_answer=True, assumption="Keep the draft")
    park(pool)
    if queued:
        worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume", "resume_reason": "timeout"}, workers)
        worker_owner_wait.grant_warm_returns()
        assert not pool.original.in_q.empty()
    pool.original.proc.alive, pool.original.proc.exitcode = False, 1
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda pid: None)
    monkeypatch.setattr(delegate_recovery, "reconcile_unrecoverable_task", lambda *a: None)
    monkeypatch.setattr(workers, "reconstruct_task_cost", lambda *a, **k: {
        "cost_accounting_status": "available", "cost_final": True, "total_rounds": 7,
        "accounted_upper_bound_usd": 2.0,
    })
    respawn_ids, disabled = workers._ensure_workers_healthy_locked(queue)
    assert not disabled and respawn_ids == []
    from supervisor.worker_health import recover_confirmed_dead_worker

    recover_confirmed_dead_worker(queue._reap_queue.get_nowait())
    saved = load_task_result(pool.root, "owner")
    assert saved["status"] == "failed" and saved["reason_code"] == "worker_crash_owner_wait"
    assert saved["owner_wait"]["source_ref"] == pool.wait["source_ref"]
    assert saved["total_rounds"] == 7 and not workers.PENDING
    assert len(workers.WORKERS) == 1 and workers.WORKERS[0].active_capacity
    assert workers.WORKERS[0] is not pool.original
    owner_quiz.reconcile_terminal(pool.root, "owner")
    block = owner_quiz.record_answered(pool.root, "owner", quiz_id="quiz", option_index=None,
                                       comment="Yes", request_id="r", allow_expired=True)["block"]
    assert block["wait_ended_at"] == block["reconciled_at"]
    assert "Keep the draft" not in owner_quiz.recorded_answer_frame(block)


def test_stale_snapshot_keeps_only_verified_planned_owner_handoff(pool, monkeypatch):
    from ouroboros import owner_wait

    workers.RUNNING.clear()
    selected = {"id": "resume", "type": "task", "chat_id": 1, "text": "resume",
                "_attempt": 3, "_owner_wait_resume": {**pool.wait, "restart_transaction_id": "tx"}}
    workers.PENDING.extend([selected, {"id": "old", "chat_id": 1, "type": "task", "text": "old"}])
    assert queue.persist_queue_snapshot()
    snap = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    assert snap["pending"][0]["task"]["_owner_wait_resume"] == selected["_owner_wait_resume"]
    stamp_path = queue.QUEUE_SNAPSHOT_PATH.with_name("queue.alive")
    stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    stamp["ts"] = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=1)).isoformat()
    stamp_path.write_text(json.dumps(stamp), encoding="utf-8")
    workers.PENDING.clear()

    def verified(root, task, *, strict, boot_look):
        assert boot_look.root == root and not strict
        return task["id"] == "resume"

    monkeypatch.setattr(owner_wait, "restore_owner_wait_allowed", verified)
    monkeypatch.setattr(queue, "enqueue_task", lambda task, **kwargs: workers.PENDING.append(task))
    assert queue.restore_pending_from_snapshot(max_age_sec=900) == 1
    assert [task["id"] for task in workers.PENDING] == ["resume"]
    assert workers.PENDING[0]["_attempt"] == 3 and "refusal" not in workers.PENDING[0]["_owner_wait_resume"]


def test_cold_assignment_restores_old_clock_without_budget_replay_classification(pool, monkeypatch):
    from supervisor import evolution_lifecycle, state

    monkeypatch.setattr(state, "budget_remaining", lambda *args, **kwargs: 0)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    task = {**pool.meta["task"], "_owner_wait_resume": {**pool.wait, "restart_transaction_id": "tx"}}
    workers.RUNNING.clear()
    pool.original.busy_task_id = None
    workers.PENDING.append(task)
    workers.assign_tasks()
    sent = pool.original.in_q.get_nowait()
    assert sent["_attempt"] == 3 and sent["_owner_wait_resume"] == task["_owner_wait_resume"]
    assert workers.RUNNING["owner"]["started_at"] == pool.wait["started_at"]
    assert load_task_result(pool.root, "owner")["status"] == "running"
    assert load_task_result(pool.root, "owner")["total_rounds"] == 7


@pytest.mark.parametrize("replacement_exists", [False, True])
@pytest.mark.parametrize("disabled", [False, True])
def test_stopped_last_sleeper_preserves_enabled_capacity_only(pool, monkeypatch, replacement_exists, disabled):
    park(pool)
    if replacement_exists:
        maintain_capacity(demand=1)
    if disabled:
        monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "worker_readiness_exhausted")
    workers.RUNNING.pop("owner")
    pool.original.busy_task_id = None
    pool.original.proc.alive = False  # The Stop/reaper owner already proved death.
    assert workers.respawn_worker(0) is not disabled
    active = [w for w in workers.WORKERS.values() if w.active_capacity]
    assert len(active) == int(replacement_exists or not disabled)
    # A fence's stop owner tears down the membership it captured, this dead slot included.
    assert (pool.original in workers.WORKERS.values()) is disabled
    assert all(w.reaping for w in active)  # A replacement still owes readiness.


def test_live_sleeper_never_loses_physical_ownership_to_respawn(pool):
    park(pool)
    assert not workers.respawn_worker(0)
    assert workers.WORKERS == {0: pool.original} and not pool.created
    assert workers.RUNNING["owner"] is pool.meta


def test_vacancy_spawn_failure_keeps_the_dead_slot_for_existing_recovery(pool, monkeypatch):
    park(pool)
    pool.original.proc.alive = False
    original_start = Process.start

    def fail_start(self):
        raise OSError("spawn unavailable")

    monkeypatch.setattr(Process, "start", fail_start)
    with pytest.raises(OSError, match="spawn unavailable"):
        workers.respawn_worker(0)
    assert workers.WORKERS[0] is pool.original
    monkeypatch.setattr(Process, "start", original_start)
    assert workers.respawn_worker(0)
    assert workers.WORKERS[0] is not pool.original and workers.WORKERS[0].reaping


@pytest.mark.parametrize("hard_axis", [None, "deadline", "absolute_ceiling"])
def test_cold_loading_gets_new_idle_observation_without_resetting_hard_clock(pool, monkeypatch, hard_axis):
    from supervisor import evolution_lifecycle, state

    monkeypatch.setattr(state, "budget_remaining", lambda *args, **kwargs: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    task = {**pool.meta["task"], "_owner_wait_resume": {**pool.wait, "restart_transaction_id": "tx"}}
    workers.RUNNING.clear()
    pool.original.busy_task_id = None
    workers.PENDING.append(task)
    workers.assign_tasks()
    monkeypatch.setattr(queue, "get_task_idle_timeout_sec", lambda: 10)
    monkeypatch.setattr(queue, "get_task_abs_ceiling_sec", lambda: 1000 if hard_axis == "absolute_ceiling" else 10000)
    monkeypatch.setattr(queue, "FINALIZATION_GRACE_SEC", 0)
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    reaps = stdqueue.Queue()
    monkeypatch.setattr(queue, "_reap_queue", reaps)
    if hard_axis == "deadline":
        workers.RUNNING["owner"]["task"]["deadline_at"] = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=1)).isoformat()
    assert workers.RUNNING["owner"]["started_at"] == pool.wait["started_at"]
    queue._enforce_task_timeouts_locked(workers, time.time(), 0, {})
    if hard_axis:
        assert reaps.get_nowait()["terminal_reason"] == hard_axis
    else:
        assert reaps.empty(), "Cold source loading inherited the task's old idle clock"
        assert "owner" in workers.RUNNING


@pytest.mark.parametrize("stage", ["grant_pending", "grant_consumed", "cold_loading"])
def test_native_continuation_crash_never_replays_original_work(pool, monkeypatch, stage):
    from ouroboros import delegate_recovery
    from supervisor import evolution_lifecycle, state

    pool.meta["attempt"] = pool.meta["task"]["_attempt"] = 1
    pool.event["task_attempt"] = pool.wait["task_attempt"] = 1
    monkeypatch.setattr(workers, "QUEUE_MAX_RETRIES", 1)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda pid: None)
    monkeypatch.setattr(delegate_recovery, "reconcile_unrecoverable_task", lambda *a: None)
    monkeypatch.setattr(workers, "reconstruct_task_cost", lambda *a, **k: {
        "cost_accounting_status": "available", "cost_final": True, "total_rounds": 7,
        "accounted_upper_bound_usd": 2.0,
    })
    if stage == "cold_loading":
        monkeypatch.setattr(state, "budget_remaining", lambda *args, **kwargs: 100)
        monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
        task = {**pool.meta["task"], "_owner_wait_resume": {**pool.wait, "restart_transaction_id": "tx"}}
        workers.RUNNING.clear()
        pool.original.busy_task_id = None
        workers.PENDING.append(task)
        workers.assign_tasks()
        assert pool.original.in_q.get_nowait()["id"] == "owner"
    else:
        park(pool)
        worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume"}, workers)
        maintain_capacity()
        assert pool.original.active_capacity
        if stage == "grant_consumed":
            assert pool.original.in_q.get_nowait()["phase"] == "resume_granted"
    pool.original.proc.alive, pool.original.proc.exitcode = False, 1
    respawn_ids, disabled = workers._ensure_workers_healthy_locked(queue)
    assert not disabled and respawn_ids == []
    from supervisor.worker_health import recover_confirmed_dead_worker

    recover_confirmed_dead_worker(queue._reap_queue.get_nowait())
    assert not workers.PENDING, "Original input was requeued after completed effects were checkpointed"
    saved = load_task_result(pool.root, "owner")
    assert saved["status"] == "failed" and saved["reason_code"] == "worker_crash_owner_wait"
    assert saved["total_rounds"] == 7


def test_grant_consumes_old_cold_marker_before_publishing_snapshot(pool):
    pool.meta["task"]["_owner_wait_resume"] = {**pool.wait, "restart_transaction_id": "tx"}
    park(pool)
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume"}, workers)
    maintain_capacity()
    assert pool.original.in_q.get_nowait()["phase"] == "resume_granted"
    assert "_owner_wait_resume" not in pool.meta["task"]
    row = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text())["running"][0]
    assert "_owner_wait_resume" not in row["task"]
    assert row["owner_wait"]["state"] == "resumed"


def test_failed_grant_rolls_back_marker_and_wait_together(pool, monkeypatch):
    """A grant whose command never reached the stack rolls the marker and the wait back together (the mark
    on the queue is no failure case: the store's row is the grant's authority, ``test_a_grant_stands_on_its_store_commit_and_marks_the_queue``)."""
    marker = {**pool.wait, "restart_transaction_id": "tx"}
    pool.meta["task"]["_owner_wait_resume"] = marker
    park(pool)
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume"}, workers)

    def fail_command(*args, **kwargs):
        raise OSError("input queue unavailable")

    monkeypatch.setattr(worker_owner_wait, "_command", fail_command)
    maintain_capacity()
    assert not pool.original.active_capacity and pool.original.in_q.empty()
    assert pool.meta["task"]["_owner_wait_resume"] == marker
    assert pool.meta["owner_wait"]["state"] == "waiting"
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "waiting"


@pytest.mark.parametrize("stage", ["resumed", "cold_loading", "other_attempt"])
def test_idle_timeout_never_clones_a_checkpointed_attempt(pool, monkeypatch, stage):
    from supervisor import evolution_lifecycle, state

    if stage == "cold_loading":
        monkeypatch.setattr(state, "budget_remaining", lambda *args, **kwargs: 100)
        monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
        task = {**pool.meta["task"], "_owner_wait_resume": {**pool.wait, "restart_transaction_id": "tx"}}
        workers.RUNNING.clear()
        pool.original.busy_task_id = None
        workers.PENDING.append(task)
        workers.assign_tasks()
        assert pool.original.in_q.get_nowait()["id"] == "owner"
    elif stage != "ordinary":
        park(pool)
        worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume"}, workers)
        maintain_capacity()
        assert pool.original.in_q.get_nowait()["phase"] == "resume_granted"
        if stage == "other_attempt":
            pool.meta["owner_wait"]["task_attempt"] = 2
    monkeypatch.setattr(queue, "QUEUE_MAX_RETRIES", 3)
    monkeypatch.setattr(queue, "get_task_idle_timeout_sec", lambda: 10)
    monkeypatch.setattr(queue, "get_task_abs_ceiling_sec", lambda: 10000)
    monkeypatch.setattr(queue, "FINALIZATION_GRACE_SEC", 0)
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    reaps = stdqueue.Queue()
    monkeypatch.setattr(queue, "_reap_queue", reaps)
    queue._enforce_task_timeouts_locked(workers, time.time() + 1000, 0, {})
    assert reaps.empty() and not workers.PENDING
    assert workers.RUNNING["owner"]["silence_attention"]["state"] == "pending_attention"
    assert not workers.RUNNING["owner"].get("finalization_requested_at")


def test_the_wait_stamp_rides_park_grant_and_restart_handoff_beside_the_task_start(pool):
    """``parked_at`` dates THIS wait; the supervisor still owns ``started_at``
    (the lifetime clock) and every later write carries the stamp unchanged."""
    from ouroboros.owner_wait import prepare_owner_wait_handoffs

    stamped = {**pool.wait, "parked_at": "2026-09-26T11:30:00+00:00"}
    worker_owner_wait.handle_owner_wait({**pool.event, "checkpoint": stamped}, workers)
    assert pool.original.in_q.get_nowait()["phase"] == "parked"
    saved = load_task_result(pool.root, "owner")["owner_wait"]
    assert saved["parked_at"] == "2026-09-26T11:30:00+00:00"
    assert saved["started_at"] == pool.meta["started_at"] != saved["parked_at"]
    selected = prepare_owner_wait_handoffs(pool.root, workers.RUNNING, "tx1")
    assert selected == {"owner"}
    assert pool.meta["task"]["_owner_wait_resume"]["parked_at"] == "2026-09-26T11:30:00+00:00"
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume"}, workers)
    maintain_capacity()
    resumed = load_task_result(pool.root, "owner")["owner_wait"]
    assert resumed["state"] == "resumed" and resumed["parked_at"] == "2026-09-26T11:30:00+00:00"
