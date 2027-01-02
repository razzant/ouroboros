"""A current worker's saved clock survives cold Resume and a contended warm park."""
import contextlib
import copy
import hashlib
import os
import queue as stdqueue
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros import budget_pause, model_sleep, owner_wait, owner_wait_store, peer_letters, store
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.model_wait import (
    ModelWaitInterrupted, TaskModelWait, execution_elapsed_seconds, operation_wait_scope,
)
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.core_artifacts import _escalate
from supervisor import events_budget, worker_owner_wait
from supervisor.restart_retention import retain_sleep_checkpoint
from tests._budget_pause_exact_helpers import _install_queue, _loop_ctx, _quiet_external, _supervisor_ctx
from tests._owner_wait_helpers import _spent_bound, context, native_context, park, take_grant
from tests._owner_wait_helpers import isolated_wait_writes as isolated_wait_writes
from tests._published_results import published_result
from tests._store_journal_shared import write_hold
from tests.test_admission_contention import database_reader
from tests.test_execution_clock_resume_handover import clock  # noqa: F401
from tests.test_owner_wait_pool import pool as pool



def _context(root, task, started):
    ctx, limit = _loop_ctx(root, task["id"])
    ctx.root_task_id, ctx.task_started_at = task["root_task_id"], started
    ctx.pending_events = []
    ctx.task_metadata = {"execution_timeout_sec": task["execution_timeout_sec"]}
    ctx.model_wait_context = TaskModelWait(task=task, drive_root=root, event_queue=None, worker_slot_held=True)
    ctx.model_wait_context.tool_context = ctx
    ctx.model_wait_context.restore_continuation({}, started_at=started)
    return ctx, limit


def _checkpoint(ctx, limit):
    assert model_sleep.request_sleep(ctx, model_sleep.selectors(ctx), "warm")["reason"] == "sleep_armed"
    model_sleep.begin(ctx)
    return owner_wait.checkpoint_owner_wait(ctx, limit.messages, limit.llm_trace, {}, 4, [], set())


def _resumed_sleep(root, monkeypatch, now, *, descendant=False):
    queue, state, workers = _install_queue(root, monkeypatch)
    task_id, root_id = "sleeper", "tree-root" if descendant else "sleeper"
    if descendant:
        write_task_result(root, root_id, "running", root_task_id=root_id)
    write_task_result(root, task_id, "running", root_task_id=root_id)
    task = {"id": task_id, "type": "task", "root_task_id": root_id, "chat_id": 0,
            "drive_root": str(root), "budget_drive_root": str(root), "_attempt": 1,
            "execution_timeout_sec": 600}
    started = now[0] - 100
    ctx, limit = _context(root, task, started)
    original = _checkpoint(ctx, limit)
    owner_wait.set_owner_wait(root, task_id, {**original, "state": "waiting"})
    retained = retain_sleep_checkpoint(root, task_id, 1)
    assert "root_task_id" not in retained  # Exercise the real retained-warm producer.
    sources = {key: (row["source_ref"], read_actor_source_bytes(root, task_id, row["source_ref"]))
               for key, row in (("warm", original), ("cold", retained))}
    task["_budget_pause"] = budget_pause.exact_pause_marker(retained, default_root=root_id)
    workers.PENDING.append(task)
    now[0] += 30
    monkeypatch.setattr(state, "budget_remaining", lambda _state, **_kw: 5.0)
    granted = queue.resume_budget_paused_task(task_id)
    assert granted["ok"], granted
    handoff = copy.deepcopy(task["_budget_pause_resume"])
    assert handoff["authority"] == "explicit_resume"
    meta = {"task": copy.deepcopy(task), "worker_id": 0, "attempt": 1, "started_at": started,
            "budget_paused_sec": handoff["paused_duration_sec"],
            "sleep_parked_at": handoff["sleep_exclusion_since"]}
    ctx, limit = _context(root, task, started)
    ctx.budget_pause_resume = handoff
    saved = budget_pause.load_budget_pause(ctx)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_kw: (None, "max"))
    now[0] += 20  # Granted but not yet consumed: still paused.
    budget_pause.resume_paused_loop(SimpleNamespace(_ctx=ctx), saved, limit.messages,
                                   limit.llm_trace, {}, set(), budget_remaining_usd=5.0)
    consumed = budget_pause.budget_pause_row(root, task_id)
    assert consumed["state"] == budget_pause.STATE_RESUMED and consumed["grant"]["consumed_at"]
    assert ctx.model_wait_context.budget_paused_sec == consumed["paused_duration_sec"] == 50
    now[0] += 10  # Actual work after Resume; its consumption event is deliberately lost.
    checkpoint = _checkpoint(ctx, limit)
    commands = stdqueue.Queue()
    worker = SimpleNamespace(wid=0, proc=SimpleNamespace(pid=os.getpid()), busy_task_id=task_id,
                             reaping=False, active_capacity=True, in_q=commands)
    workers.WORKERS[0], workers.RUNNING[task_id] = worker, meta
    workers.PENDING.remove(task)
    event = {"type": "owner_wait", "task_id": task_id, "worker_id": 0, "pid": os.getpid(),
             "task_attempt": 1, "wait_id": checkpoint["wait_id"], "phase": "park", "checkpoint": checkpoint}
    consumed_event = {"type": "budget_pause", "phase": "consumed", "task_id": task_id, "task_attempt": 1,
                      "pause_id": consumed["pause_id"], "grant_id": consumed["grant"]["grant_id"]}
    return SimpleNamespace(root=root, queue=queue, workers=workers, task=task, meta=meta, ctx=ctx, limit=limit,
                           event=event, consumed_event=consumed_event, consumed=consumed, sources=sources,
                           worker=worker, commands=commands, handoff=handoff, checkpoint=checkpoint)


@pytest.mark.parametrize(("nested_root", "descendant"), [
    pytest.param("missing", False, id='missing-root'),
    pytest.param("member", True, id='member-descendant'),
    pytest.param("foreign", False, id='foreign-root'),
])
def test_retained_warm_resume_and_next_park_use_the_current_worker_clock(
        tmp_path, monkeypatch, clock, descendant, nested_root):  # noqa: F811
    env = _resumed_sleep(tmp_path, monkeypatch, clock, descendant=descendant)
    row = copy.deepcopy(env.consumed)
    if nested_root != "missing":
        row["root_task_id"] = env.task["id"] if nested_root == "member" else "unrelated-metadata"
        budget_pause.set_budget_pause(tmp_path, env.task["id"], row)
    captured = copy.deepcopy(env.meta)
    assert events_budget.fold_consumed_resume(captured, tmp_path)
    assert execution_elapsed_seconds(captured, clock[0]) == 110
    assert not events_budget.fold_consumed_resume(captured, tmp_path)
    assert env.checkpoint["budget_paused_sec"] == 50
    worker_owner_wait.handle_owner_wait(env.event, env.workers)
    assert env.commands.get_nowait()["phase"] == "parked" and env.commands.empty()
    assert env.worker.active_capacity is False
    assert env.meta["budget_paused_sec"] == 50
    assert execution_elapsed_seconds(env.meta, clock[0]) == 110
    assert env.meta["task"]["_budget_pause_resume"] == {
        key: value for key, value in env.handoff.items() if key != "sleep_exclusion_since"}
    before_late_event = copy.deepcopy(env.meta)
    events_budget._handle_budget_pause(env.consumed_event, env.workers)
    assert env.meta == before_late_event  # The old notification cannot consume the new sleep.
    clock[0] += 70
    assert execution_elapsed_seconds(env.meta, clock[0]) == 110
    durable = load_task_result(tmp_path, env.task["id"], strict=True)
    assert durable["root_task_id"] == env.task["root_task_id"]
    assert durable["owner_wait"]["wait_id"] == env.checkpoint["wait_id"]
    assert durable["budget_pause"]["grant"] == env.consumed["grant"]
    for source, exact in env.sources.values():
        assert read_actor_source_bytes(tmp_path, env.task["id"], source) == exact


def test_contended_park_returns_without_ack_then_retries_the_same_checkpoint(tmp_path, monkeypatch, clock):  # noqa: F811
    env = _resumed_sleep(tmp_path, monkeypatch, clock)
    calls, original = [], worker_owner_wait.set_owner_wait

    def record(*args, **kwargs):
        assert store._WAIT_BUDGET.get() == 0
        calls.append(copy.deepcopy(args[2]))
        return original(*args, **kwargs)

    monkeypatch.setattr(worker_owner_wait, "set_owner_wait", record)
    before = copy.deepcopy(env.meta)
    with database_reader(tmp_path, exclusive=True):
        worker_owner_wait.handle_owner_wait(env.event, env.workers)
        assert env.worker.active_capacity and env.commands.empty()
        assert env.meta["task"] == before["task"]  # No selection/grant is spent by the live clock projection.
        assert env.meta["sleep_parked_at"] == env.checkpoint["sleep_started_at"]
        assert env.meta["budget_paused_sec"] == 50
        assert worker_owner_wait.has_owner_wait_checkpoint(env.meta, 1)
        with pytest.raises(store.StoreBusy):
            with store.open_store(tmp_path, write=False, wait_sec=0):
                pytest.fail("park returned only after the fixture lock ended")
        worker_owner_wait.retry_pending_owner_waits(env.workers)
        assert env.worker.active_capacity and env.commands.empty()
    worker_owner_wait.retry_pending_owner_waits(env.workers)
    assert env.commands.get_nowait()["phase"] == "parked"
    worker_owner_wait.retry_pending_owner_waits(env.workers)
    assert env.commands.empty() and len(calls) == 3
    assert all(row == calls[0] for row in calls)
    assert env.meta["owner_wait"]["wait_id"] == env.checkpoint["wait_id"]
    assert env.meta["budget_paused_sec"] == 50 and not env.worker.active_capacity
    assert budget_pause.budget_pause_row(tmp_path, env.task["id"])["grant"] == env.consumed["grant"]


@pytest.mark.parametrize("stale", ["worker", "attempt"])
def test_pending_park_cannot_write_for_a_replaced_physical_owner(tmp_path, monkeypatch, clock, stale):  # noqa: F811
    env = _resumed_sleep(tmp_path, monkeypatch, clock)
    with database_reader(tmp_path, exclusive=True):
        worker_owner_wait.handle_owner_wait(env.event, env.workers)
    if stale == "worker":
        env.worker.proc = SimpleNamespace(pid=os.getpid() + 100000)
    else:
        env.meta["attempt"] += 1
    monkeypatch.setattr(worker_owner_wait, "set_owner_wait", lambda *_a, **_kw: pytest.fail("stale park wrote"))
    worker_owner_wait.retry_pending_owner_waits(env.workers)
    assert env.commands.empty() and env.worker.active_capacity
    assert "owner_wait" not in env.meta


@pytest.mark.parametrize("clock_gap", ["absent", "lower"])
def test_missing_or_regressing_checkpoint_clock_stays_pending(tmp_path, monkeypatch, clock, clock_gap, caplog):  # noqa: F811
    env = _resumed_sleep(tmp_path, monkeypatch, clock)
    if clock_gap == "absent":
        env.ctx.model_wait_context = None
        env.event["checkpoint"] = owner_wait.checkpoint_owner_wait(
            env.ctx, env.limit.messages, {}, {}, 4, [], set())
        env.event["wait_id"] = env.event["checkpoint"]["wait_id"]
        assert "budget_paused_sec" not in env.event["checkpoint"]
    else:
        env.event["checkpoint"]["budget_paused_sec"] = env.meta["budget_paused_sec"] - 1
    worker_owner_wait.handle_owner_wait(env.event, env.workers)
    worker_owner_wait.retry_pending_owner_waits(env.workers)
    assert env.worker.active_capacity and env.commands.empty()
    assert "owner_wait" not in env.meta and worker_owner_wait.has_owner_wait_checkpoint(env.meta, 1)
    assert [r.args for r in caplog.records if r.name == worker_owner_wait.__name__ and r.levelname == "WARNING"] == [
        (env.task["id"],)]


def test_consumed_observation_is_nonblocking_outside_queue_lock_and_revalidates_meta(tmp_path, monkeypatch, clock):  # noqa: F811
    env = _resumed_sleep(tmp_path, monkeypatch, clock)
    original = events_budget._resume_observation
    replace = [False]

    def observed(meta, root):
        assert not env.queue._queue_lock._is_owned()
        assert store._WAIT_BUDGET.get() == 0
        result = original(meta, root)
        if replace[0]:
            env.workers.RUNNING[env.task["id"]] = copy.deepcopy(env.meta)
        return result

    monkeypatch.setattr(events_budget, "_resume_observation", observed)
    before = copy.deepcopy(env.meta)
    with database_reader(tmp_path, exclusive=True):
        events_budget._handle_budget_pause(env.consumed_event, env.workers)
        assert env.meta == before
    replace[0] = True
    events_budget._handle_budget_pause(env.consumed_event, env.workers)
    assert env.meta == before and env.workers.RUNNING[env.task["id"]] == before
    replace[0] = False
    events_budget._handle_budget_pause(env.consumed_event, env.workers)
    assert execution_elapsed_seconds(env.workers.RUNNING[env.task["id"]], clock[0]) == 110
    assert "sleep_parked_at" not in env.workers.RUNNING[env.task["id"]]


@pytest.mark.parametrize("control", ["cancelled", "panic", "deadline"])
def test_worker_obeys_existing_controls_before_park_ack(tmp_path, monkeypatch, clock, control):  # noqa: F811
    from ouroboros.cancel_intents import request_cancel

    env = _resumed_sleep(tmp_path, monkeypatch, clock)
    if control == "cancelled":
        request_cancel(tmp_path, env.task["id"], source="pre-ack-test")
    elif control == "panic":
        from ouroboros import model_wait
        monkeypatch.setattr(model_wait, "current_model_wait", lambda: SimpleNamespace(control_reason=lambda: "panic"))
    else:
        env.ctx.model_wait_context.task["deadline_at"] = "2000-01-01T00:00:00+00:00"
    polls = []

    def no_ack(**_kwargs):
        polls.append(True)
        assert len(polls) == 1, "the existing control must end the first pre-ACK poll"
        raise stdqueue.Empty

    events = []

    def deliver(event):
        events.append(event)
        worker_owner_wait.handle_owner_wait(event, env.workers)

    with database_reader(tmp_path, exclusive=True):
        with operation_wait_scope(env.ctx.model_wait_context):
            with pytest.raises(ModelWaitInterrupted) as stopped:
                owner_wait.worker_owner_wait(0, SimpleNamespace(get=no_ack), SimpleNamespace(put=deliver),
                                             env.ctx, env.checkpoint)
        assert stopped.value.control_reason == control
        assert env.worker.active_capacity and env.commands.empty()
        assert len(events) == 1 and events[0]["phase"] == "park"


@pytest.mark.parametrize("consumption_delivered", [False, True], ids=["lost-consumption", "consumption-folded"])
def test_repeated_warm_sleep_excludes_pending_ack_and_keeps_current_closed_total(
        tmp_path, monkeypatch, clock, consumption_delivered):  # noqa: F811
    env = _resumed_sleep(tmp_path, monkeypatch, clock)
    model_sleep.end(env.ctx)  # The helper's prepared checkpoint has not yet parked; no time passed.
    if consumption_delivered:
        events_budget._handle_budget_pause(env.consumed_event, env.workers)
    for task in (env.task, env.meta["task"]):
        task["execution_timeout_sec"] = 130
    env.ctx.task_metadata["execution_timeout_sec"] = 130
    env.worker.proc.is_alive = lambda: True
    monkeypatch.setattr(env.workers, "repo_writer_task_allowed", lambda _task: True)
    original = owner_wait.checkpoint_owner_wait

    def serialize(*args, **kwargs):
        checkpoint = original(*args, **kwargs)
        clock[0] += 5  # Saving the checkpoint is work; sleep starts AFTER it.
        return checkpoint

    monkeypatch.setattr(owner_wait, "checkpoint_owner_wait", serialize)
    parks = []

    def park(_ctx, checkpoint):
        expected = 115 if not parks else 125
        parks.append(checkpoint)
        assert checkpoint["sleep_started_at"] == clock[0]
        event = {**env.event, "wait_id": checkpoint["wait_id"], "checkpoint": checkpoint}
        with database_reader(tmp_path, exclusive=True):
            worker_owner_wait.handle_owner_wait(event, env.workers)
            assert env.worker.active_capacity and env.commands.empty()
            assert execution_elapsed_seconds(env.meta, clock[0]) == expected
            clock[0] += 20  # Real SQLite lock stays held; fake time measures this interval's meaning.
            worker_owner_wait.retry_pending_owner_waits(env.workers)
            assert execution_elapsed_seconds(env.meta, clock[0]) == expected
            assert env.ctx.model_wait_context.executed_seconds() == expected
            assert env.worker.active_capacity and env.commands.empty()
        worker_owner_wait.retry_pending_owner_waits(env.workers)
        assert env.commands.get_nowait()["phase"] == "parked"
        assert not env.worker.active_capacity and env.meta["owner_wait"]["wait_id"] == checkpoint["wait_id"]
        assert execution_elapsed_seconds(env.meta, clock[0]) == expected
        clock[0] += 30
        worker_owner_wait.handle_owner_wait({**event, "phase": "resume"}, env.workers)
        assert worker_owner_wait._grant_resume(env.task["id"], env.meta, env.worker)
        clock[0] += 7  # The original worker has not received the grant/returned from its wait yet.
        assert env.commands.get_nowait()["phase"] == "resume_granted"
        return "mail:peer"

    env.ctx.owner_wait_callback = park
    for expected, paused in ((115, 107), (125, 164)):
        assert model_sleep.request_sleep(env.ctx, model_sleep.selectors(env.ctx), "warm")["reason"] == "sleep_armed"
        owner_wait.wait_after_tools(env.ctx, env.limit.messages, env.limit.llm_trace, {}, 8, [], set())
        assert env.ctx.model_wait_context.executed_seconds() == expected
        assert env.ctx.model_wait_context.budget_paused_sec == paused
        clock[0] += 5
    assert len(parks) == 2 and parks[0]["wait_id"] != parks[1]["wait_id"]
    assert parks[1]["budget_paused_sec"] == 107  # Includes the first worker's 7-second grant handover.
    assert budget_pause.budget_pause_row(tmp_path, env.task["id"])["grant"] == env.consumed["grant"]


@pytest.mark.parametrize("hard_axis", [None, "deadline", "absolute_ceiling"])
def test_pending_park_spares_only_idle_timeout(pool, monkeypatch, hard_axis):
    from supervisor import queue, workers

    # An independent real SQLite connection blocks the park. Release the physical
    # lock before enforcement, but leave the same unacknowledged park pending.
    with contextlib.closing(store.connect(pool.root / "state/current.sqlite", store.TIER_ENFORCED)) as conn:
        conn.execute("BEGIN EXCLUSIVE")
        try:
            worker_owner_wait.handle_owner_wait(pool.event, workers)
            assert pool.original.active_capacity and pool.original.in_q.empty()
            assert "owner_wait" not in pool.meta
        finally:
            conn.execute("ROLLBACK")
    monkeypatch.setattr(queue, "get_task_idle_timeout_sec", lambda: 10)
    monkeypatch.setattr(queue, "get_task_abs_ceiling_sec", lambda: 1000 if hard_axis == "absolute_ceiling" else 10000)
    monkeypatch.setattr(queue, "FINALIZATION_GRACE_SEC", 0)
    reaps = stdqueue.Queue()
    monkeypatch.setattr(queue, "_reap_queue", reaps)
    if hard_axis == "deadline":
        pool.meta["task"]["deadline_at"] = "2000-01-01T00:00:00+00:00"
    queue._enforce_task_timeouts_locked(workers, time.time(), 0, {})
    if hard_axis:
        job = reaps.get_nowait()
        assert job["terminal_reason"] == hard_axis and not {"will_retry", "retry_task_id"} & set(job)
    else:
        assert reaps.empty() and workers.RUNNING["owner"] is pool.meta
        assert pool.original.active_capacity and pool.original.in_q.empty()


def _busy(*, uncertain=False):
    error = store.StoreBusy("current.sqlite occupied", reason="contention")
    error.rollback_confirmed = not uncertain
    return error


@pytest.mark.parametrize("late", [False, True, "write_succeeds"])
def test_return_under_a_real_sqlite_writer_does_not_repeat_the_grant(pool, monkeypatch, late):
    """The command itself closes the wait. A later answer changes only its explanation."""
    from ouroboros import owner_mailbox, owner_wait_store
    from supervisor import workers

    ctx = SimpleNamespace(task_id="owner", task_attempt=3, drive_root=pool.root, budget_drive_root=pool.root,
                          pending_events=[], _loop_mailbox_seen_ids=set())
    pool.original.proc.pid = os.getpid()
    events = []
    checkpoint = {**pool.wait, "quiz_id": "", "wait_deadline_at": "2000-01-01T00:00:00+00:00"}

    def deliver(event):
        events.append(event["phase"])
        worker_owner_wait.handle_owner_wait(event, workers)
        if event["phase"] == "resume":
            worker_owner_wait.grant_warm_returns()

    def receive(**_kwargs):
        command = pool.original.in_q.get_nowait()
        if command["phase"] == "resume_granted":
            assert command["resume_reason"] == "timeout"
            if late:
                assert owner_mailbox.write_owner_message(pool.root, "Use the other route", "owner", msg_id="late")
            if late == "write_succeeds":
                return command
            held.enter_context(contextlib.closing(write_hold(pool.root / "state/current.sqlite")))
            # A full re-read is possible under this lock, but serves no purpose.
            def unexpected(*_a, **_k):
                pytest.fail("worker reread or rewrote a confirmed cause")
            monkeypatch.setattr(owner_wait, "load_task_result", unexpected)
            if not late:
                monkeypatch.setattr(owner_wait_store, "patch_document", unexpected)
        return command

    with contextlib.ExitStack() as held:
        outcome = owner_wait.worker_owner_wait(0, SimpleNamespace(get=receive), SimpleNamespace(put=deliver),
                                               ctx, checkpoint)
        assert outcome == ("owner_text" if late else "timeout")
        assert events == ["park", "resume"] + (["refresh"] if late else [])
        assert pool.meta["owner_wait"]["resume_reason"] == outcome
        correction = ("reason", pool.root, ctx.task_id, checkpoint["wait_id"])
        assert set(owner_wait_store._pending) == ({correction} if late is True else set())
        if late != "write_succeeds":
            assert load_task_result(pool.root, "owner")["owner_wait"]["resume_reason"] == "timeout"
        worker_owner_wait.retry_pending_owner_waits(workers)
    worker_owner_wait.retry_pending_owner_waits(workers)
    worker_owner_wait.retry_pending_owner_waits(workers)
    assert load_task_result(pool.root, "owner")["owner_wait"]["resume_reason"] == outcome
    assert not ctx._loop_mailbox_seen_ids and pool.original.in_q.empty()


@pytest.mark.parametrize("wake", ["timeout", "answer", "question_closed", "withdraw_last"])
def test_one_grant_ends_only_the_open_questions_of_its_batch(pool, monkeypatch, wake):
    from ouroboros import owner_mailbox, owner_quiz, project_dialogue
    from supervisor import message_bus, workers

    ctx, _ = _loop_ctx(pool.root, "owner", attempt=3)
    ctx.pending_events, ctx.current_chat_id, ctx.event_queue = [], 1, stdqueue.Queue()
    pool.original.proc.pid = os.getpid()
    frames = []
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(
        send_quiz_state=lambda qid, *args, **kwargs: frames.append(qid)))
    owner_quiz.record_asked(pool.root, "owner", quiz_id="older", question="Older?", options=[], wait_for_answer=True)
    assert owner_quiz.mark_wait_ended(pool.root, "owner", "older", ended_at="earlier")
    for label in ("First", "Second"):
        assert _escalate(ctx, question=label + "?", options=["Yes", "No"], wait_for_answer=True).startswith("OK:")
    first, last = [event["quiz_id"] for event in ctx.event_queue.queue]
    if wake == "withdraw_last":
        assert _escalate(ctx, action="close", quiz_id=last, reason="withdrawn").startswith("OK:")
    _spent_bound(ctx)

    def deliver(event):
        worker_owner_wait.handle_owner_wait(event, workers)
        if event["phase"] == "park":
            row = load_task_result(pool.root, "owner")
            assert row["owner_wait"]["quiz_id"] == (first if wake == "withdraw_last" else last)
            facts = project_dialogue.owner_wait_projection(first, row["owner_wait"], row["owner_quiz"][first])
            assert facts["owner_wait_state"] == "waiting"
            assert project_dialogue.question_status("open", facts, True) == "Waiting for your answer"
            if wake == "answer":
                assert owner_quiz.record_answered(pool.root, "owner", quiz_id=last, option_index=0, request_id="r")["ok"]
                assert owner_mailbox.write_owner_message(pool.root, "Yes", "owner", msg_id=f"quiz_answer:owner:{last}",
                                                         kind=owner_mailbox.KIND_QUIZ_ANSWER)
            if wake == "question_closed":
                assert owner_quiz.record_closed(pool.root, "owner", quiz_id=last, reason="withdrawn", actor_task_id="owner")["ok"]
        elif event["phase"] == "resume":
            worker_owner_wait.grant_warm_returns()

    ctx.owner_wait_callback = lambda c, w: owner_wait.worker_owner_wait(
        0, pool.original.in_q, SimpleNamespace(put=deliver), c, w)
    owner_wait.wait_after_tools(ctx, [], {}, {}, 1, [], set())
    if wake in ("answer", "question_closed"):
        from ouroboros.gateway.state import _task_activity_facts

        before = _task_activity_facts(pool.root, "owner")
        assert before["owner_wait"]["state"] == "waiting" and before["quiz"]["quiz_id"] == first
    worker_owner_wait.retry_pending_owner_waits(workers)
    row = load_task_result(pool.root, "owner")
    blocks, wait = row["owner_quiz"], row["owner_wait"]
    assert wait["resume_reason"] == ("timeout" if wake == "withdraw_last" else wake)
    assert blocks["older"]["wait_ended_at"] == "earlier"
    assert frames == ([first, last] if wake == "timeout" else [first])
    assert all(blocks[qid]["wait_ended_at"] == wait["wait_ended_at"] for qid in frames)
    if wake != "timeout":
        assert "wait_ended_at" not in blocks[last] and blocks[last]["state"] != "open"
    if wake in ("answer", "question_closed"):
        after = _task_activity_facts(pool.root, "owner")
        assert after["owner_wait"]["state"] == "resumed" and after["quiz"]["quiz_id"] == first
        assert after["quiz"]["wait_ended_at"] == wait["wait_ended_at"]
        assert not owner_quiz.wait_for_display(wait, blocks, quiz_id=last).get("state")


@pytest.mark.parametrize("peer_first", [True, False])
def test_sender_and_owner_cannot_replace_each_others_wait(tmp_path, monkeypatch, peer_first):
    from ouroboros.tools.peer_letter import _ask_sender

    task = peer_letters.letter_task_id("other", "letter")
    write_task_result(tmp_path, task, "running")
    ctx, _ = _loop_ctx(tmp_path, task)
    ctx.task_metadata = {"peer_letter": {"place_id": "other", "letter_id": "letter"}}
    ctx.current_chat_id, ctx.pending_events = 1, []
    monkeypatch.setattr(peer_letters, "admit_words", lambda ctx, place, text, **kw: (
        {**kw, "place_id": place, "sha256": peer_letters._sha256(text)}, ""))
    asks = [lambda: _ask_sender(ctx, "Which folder?"),
            lambda: _escalate(ctx, question="Which size?", options=["A", "B"], wait_for_answer=True)]
    first, second = asks if peer_first else reversed(asks)
    assert first().startswith("OK:")
    prior = ctx._owner_wait_requested
    if peer_first:
        assert "already armed" in second()
    else:
        result = published_result(ctx, "ask_sender", second, owner_delta="ASK_SENDER_NOT_SENT")
        assert (result.status, result.code) == ("blocked", "OWNER_OPERATION_REFUSED")
        assert result.text.startswith("⚠️ ASK_SENDER_NOT_SENT:") and "already armed" in result.text
    assert ctx._owner_wait_requested == prior
    row = load_task_result(tmp_path, task)
    assert bool(row.get("peer_questions")) == peer_first and bool(row.get("owner_quiz")) != peer_first


@pytest.mark.parametrize("stale", ["reason", "state", "attempt", "task", "id", "terminal", "none"])
def test_deferred_cause_only_amends_its_own_unchanged_grant(pool, stale):
    from supervisor import workers

    park(pool)
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume", "resume_reason": "timeout"}, workers)
    worker_owner_wait.grant_warm_returns()
    assert pool.original.in_q.get_nowait()["resume_reason"] == "timeout"
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "refresh", "previous": "timeout",
                                         "resume_reason": "answer"}, workers)
    change = {"reason": {"resume_reason": "owner_text"}, "state": {"state": "retained"},
              "attempt": {"task_attempt": 4}, "id": {"wait_id": "next"}}.get(stale, {})
    before = owner_wait.set_owner_wait(pool.root, "owner", lambda current: {**current, **change, "settled": True})
    if stale == "terminal":
        write_task_result(pool.root, "owner", "failed")
    if stale == "task":
        write_task_result(pool.root, "owner", "running", task_attempt=4)
    worker_owner_wait.retry_pending_owner_waits(workers)
    assert load_task_result(pool.root, "owner")["owner_wait"] == (
        {**before, "resume_reason": "answer"} if stale == "none" else before)


def _cold_return_between_waits(pool, ctx, limit, patch, *, sleep):
    from ouroboros.loop import _reset_turn_state

    q, state, workers = _install_queue(pool.root, patch)
    workers.RUNNING["owner"] = pool.meta
    patch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    _quiet_external(patch, budget_pause)
    if sleep:
        assert model_sleep.request_sleep(ctx, model_sleep.selectors(ctx), "cold")["reason"] == "sleep_armed"
    try:
        with pytest.raises(budget_pause.BudgetPauseRequested) as stopped:
            if sleep:
                budget_pause.enter_cold_sleep(limit)
            else:
                budget_pause.request_pause(limit, rail=budget_pause.RAIL_GLOBAL_EXHAUSTED, scope="global", reason_text="budget")
    finally:
        budget_pause.end_dispatch_fence("owner")
    events_budget.install_exact_budget_pause(_supervisor_ctx(pool.root, workers, q, [], []), "owner", stopped.value.pause)
    assert q.resume_budget_paused_task("owner")["ok"]
    ctx, limit = _loop_ctx(pool.root, "owner", attempt=3)
    _reset_turn_state(ctx)
    ctx.budget_pause_resume = q.PENDING[0]["_budget_pause_resume"]
    saved = budget_pause.load_budget_pause(ctx)
    patch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_kw: (None, "max"))
    budget_pause.resume_paused_loop(limit.tools, saved, limit.messages, {}, {}, set(), budget_remaining_usd=5.0)
    assert not ctx._received_owner_grant
    return ctx, limit


@pytest.mark.parametrize("race", [
    "none", "answer", "prior", "prior_cold", "prior_budget", "older_attempt", "park", "attempt",
    "pause", "pause_answered", "pause_newer", "pause_warm", "pause_retained", "stop", "other_task",
    "wrong_batch", "redirect_previous", "inject_previous",
])
def test_crash_during_first_park_ends_the_saved_batch_only_on_entry(pool, monkeypatch, race):
    from ouroboros import cancel_intents, owner_pause, owner_quiz, working_checkpoint as wc
    from supervisor import restart_retention, workers

    root = pool.root
    ctx, limit = _loop_ctx(root, "owner", attempt=3)
    prior_wait = race in ("prior", "prior_cold", "prior_budget", "redirect_previous")
    if prior_wait:
        ctx.pending_events, ctx.event_queue = [], stdqueue.Queue()
        ctx.model_wait_context = TaskModelWait(task=pool.meta["task"], drive_root=root, event_queue=None, worker_slot_held=False)
        prior = {**pool.wait, "quiz_id": "", "wait_deadline_at": "2000-01-01T00:00:00Z"}
        assert owner_wait.direct_owner_wait(ctx, prior) == "timeout"
        if race in ("prior_cold", "prior_budget"):
            with monkeypatch.context() as patch:
                ctx, limit = _cold_return_between_waits(pool, ctx, limit, patch, sleep=race == "prior_cold")
    elif race in ("older_attempt", "pause_answered"):
        owner_wait.set_owner_wait(root, "owner", {**pool.wait, "state": "resumed", "task_attempt": 2})
    for qid in ("unrelated", "first", "last"):
        owner_quiz.record_asked(root, "owner", quiz_id=qid, question="Proceed?", options=[],
                                wait_for_answer=True, assumption="Keep draft")
        if qid != "unrelated":
            owner_quiz.request_quiz_wait(ctx, qid)
    assert wc.save_round(limit, "post_batch")
    wait = owner_wait.checkpoint_owner_wait(ctx, limit.messages, {}, {}, 4, [], set())
    with database_reader(root, write=True):
        worker_owner_wait.handle_owner_wait({**pool.event, "checkpoint": wait, "wait_id": wait["wait_id"]}, workers)
        assert pool.original.in_q.empty() and pool.meta["owner_wait_park_pending"]
    previous = load_task_result(root, "owner").get("owner_wait") or {}
    assert previous.get("wait_id") == ("wait" if prior_wait or race in ("older_attempt", "pause_answered") else None)
    queue, state, _ = _install_queue(root, monkeypatch)
    [task] = restart_retention.recover_saved_running([pool.meta], root, transaction={}, cause="app_stop")
    queue.PENDING.append(task)
    assert task["_budget_pause_hold"] and task["_attempt"] == 4
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    assert queue.resume_budget_paused_task("owner")["ok"]
    handoff = task["_working_recovery"]
    if race == "wrong_batch":
        handoff["interrupted_question"]["quiz_ids"] = ["unrelated"]
    if race in ("redirect_previous", "inject_previous"):
        previous = owner_wait.set_owner_wait(root, "owner", {**pool.wait, "wait_id": "replacement", "state": "resumed"})
        handoff["interrupted_question"]["previous_wait_id"] = previous["wait_id"]
    consumer, next_limit = _loop_ctx(root, "other" if race == "other_task" else "owner", attempt=4)
    consumer.pending_events, consumer.event_queue, consumer.working_recovery = [], stdqueue.Queue(), handoff
    saved = wc.load_recovery(consumer)
    owner_wait.restore_continuation_state(next_limit.tools, saved, [], {}, {}, set())
    assert saved["messages"] == limit.messages and not getattr(consumer, "_received_owner_grant", None)
    assert all(block["wait_for_answer"] for block in owner_quiz.quiz_states(root, "owner").values())
    if race == "park":
        owner_wait.set_owner_wait(root, "owner", {**wait, "wait_id": "newer", "state": "waiting", "task_attempt": 4})
    elif race == "attempt":
        write_task_result(root, "owner", "running", admitted_dispatch_attempt=5)
    elif race.startswith("pause"):
        owner_pause.install_fence(root, "owner", request_id="pause")
    elif race == "stop":
        cancel_intents.request_cancel(root, "owner", source="test")
    if race == "answer":
        replies = []
        with database_reader(root, write=True) as release:
            def answer(_seconds):
                release()
                replies.append(owner_quiz.record_answered(root, "owner", quiz_id="last", option_index=None,
                                                           comment="Yes", request_id="r")["block"])
            monkeypatch.setattr(owner_wait_store, "time", SimpleNamespace(sleep=answer))
            wc.consume_recovery(consumer, saved["_working_handoff"])
    else:
        wc.consume_recovery(consumer, saved["_working_handoff"])
    row = load_task_result(root, "owner")
    assert (row.get("owner_wait") or {}).get("wait_id") == ("newer" if race == "park" else previous.get("wait_id"))
    continued = race in ("none", "prior", "prior_cold", "prior_budget", "older_attempt")
    expected = ["first", "last"] if continued else ["first"] if race == "answer" else []
    blocks = row["owner_quiz"]
    if race == "answer":
        assert replies == [blocks["last"]] and "Keep draft" not in owner_quiz.recorded_answer_frame(blocks["last"])
    if expected:
        ends = consumer.event_queue.get_nowait()["wait_ends"]
        assert list(ends) == expected and len(set(ends.values())) == 1
        assert all(blocks[qid]["wait_ended_at"] == ends[qid] for qid in expected)
    assert {key for key, block in blocks.items() if not block.get("wait_for_answer")} == set(expected)
    assert consumer.event_queue.empty() and pool.original.in_q.empty() and not owner_quiz._DELIVERED
    if race.startswith("pause"):
        queue.RUNNING["owner"] = {"task": queue.PENDING.pop(), "attempt": 4, "worker_id": 0, "started_at": consumer.task_started_at}
        consumer.model_wait_context = TaskModelWait(task=task, drive_root=root, event_queue=None, worker_slot_held=True)
        _resume_questions(pool, monkeypatch, queue, consumer, next_limit, race.removeprefix("pause_"), recovered=True)


@pytest.mark.parametrize("route", ["direct", "exact", "warm", "retained", "answered"])
def test_owner_pause_ends_the_question_wait_only_on_resume_consumption(pool, monkeypatch, route):
    q, state, workers = _install_queue(pool.root, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    workers.RUNNING["owner"] = pool.meta
    pool.meta["task"].update(root_task_id="owner", execution_timeout_sec=600)
    pool.meta["started_at"] = time.time()
    ctx, limit = _context(pool.root, pool.meta["task"], pool.meta["started_at"])
    ctx.task_attempt, ctx._owner_wait_requested = 3, "quiz"
    _resume_questions(pool, monkeypatch, q, ctx, limit, route)


def _resume_questions(pool, monkeypatch, q, ctx, limit, route, *, recovered=False):
    from ouroboros import owner_quiz, owner_pause, review_pause
    from supervisor import events_chat_delivery, message_bus, owner_pause_control, restart_retention, workers

    root, attempt = pool.root, ctx.task_attempt
    questions = ["first", "last"] if recovered else ["quiz"]
    workers.WORKERS[0], pool.original.proc.pid = pool.original, os.getpid()
    _quiet_external(monkeypatch, budget_pause)
    monkeypatch.setattr(review_pause, "live_detached_operations", lambda *_: ["review"] if route in ("warm", "retained") else [])
    frames = []
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(
        send_quiz_state=lambda *args, **kwargs: frames.append(args)))

    class Shutdown(Exception):
        pass

    def waiting():
        assert all(b["wait_for_answer"] for b in owner_quiz.quiz_states(root, "owner").values()) and not frames

    def deliver(event):
        worker_owner_wait.handle_owner_wait(event, workers)
        if event["phase"] == "resume":
            worker_owner_wait.grant_warm_returns()
        elif event["phase"] == "park":
            if event["checkpoint"]["reason"] == "owner":
                assert owner_pause_control.request_owner_pause("owner", request_id="p")["ok"]
            elif route == "retained":
                raise Shutdown
            else:
                assert owner_pause_control.refresh_owner_pause_tree("owner") == owner_pause.FENCE_PAUSED
                assert q.resume_budget_paused_task("owner")["warm"]
                waiting()

    def receive(**_):
        assert not pool.original.in_q.empty()
        return pool.original.in_q.get_nowait()

    ctx.owner_wait_callback = lambda c, w: owner_wait.worker_owner_wait(
        0, SimpleNamespace(get=receive), SimpleNamespace(put=deliver), c, w)
    if not recovered:
        owner_quiz.record_asked(root, "owner", quiz_id="quiz", question="Proceed?", options=[], wait_for_answer=True)
        if route == "direct":
            ctx.owner_wait_callback, ctx.event_queue = owner_wait.direct_owner_wait, stdqueue.Queue()
            assert owner_pause_control.request_owner_pause("owner", request_id="p")["ok"]
        owner_wait.wait_after_tools(ctx, limit.messages, {}, {}, 1, [], set())
        row = load_task_result(root, "owner")
        assert row["owner_wait"]["resume_reason"] == "control:owner_pause"
        assert "wait_ended_at" not in row["owner_wait"]
        assert owner_quiz.wait_for_display(row["owner_wait"], row["owner_quiz"])["state"] == "waiting"
    waiting()
    if route == "warm":
        assert budget_pause.enter_owner_pause(limit)
    else:
        with pytest.raises(Shutdown if route == "retained" else budget_pause.BudgetPauseRequested) as stopped:
            budget_pause.enter_owner_pause(limit)
        budget_pause.end_dispatch_fence("owner")
        pause = (restart_retention.retain_owner_pause_park(root, "owner", attempt) if route == "retained"
                 else stopped.value.pause)
        events_budget.install_exact_budget_pause(_supervisor_ctx(root, workers, q, [], []), "owner", pause)
        assert q.resume_budget_paused_task("owner")["ok"]
        ctx, limit = _loop_ctx(root, "owner", attempt=attempt)
        ctx.event_queue, ctx.budget_pause_resume = stdqueue.Queue(), q.PENDING[0]["_budget_pause_resume"]
        saved = budget_pause.load_budget_pause(ctx)
        waiting()
        if route == "answered":
            answer = owner_quiz.record_answered(root, "owner", quiz_id=questions.pop(), request_id="r", option_index=None, comment="Yes")
            assert answer["ok"] and answer["block"]["wait_for_answer"]
            assert "Keep draft" not in owner_quiz.recorded_answer_frame(answer["block"])
        elif route == "newer":
            owner_wait.set_owner_wait(root, "owner", {**pool.wait, "wait_id": "newer", "state": "waiting", "task_attempt": attempt})
            questions.clear()
        before = load_task_result(root, "owner")
        monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_kw: (None, "max"))
        with monkeypatch.context() as once:
            for module in (owner_wait_store, owner_quiz):
                once.setattr(module, "patch_document", lambda *a, **kw: pytest.fail("separate card write"))
            budget_pause.resume_paused_loop(limit.tools, saved, [], {}, {}, set(), budget_remaining_usd=5.0)
        assert not q.resume_budget_paused_task("owner")["ok"]
        row = load_task_result(root, "owner")
        assert row["budget_pause"]["grant"]["consumed_at"]
        assert not recovered or row.get("owner_wait") == before.get("owner_wait")
        assert all(row["owner_quiz"][k] == v for k, v in before["owner_quiz"].items() if k not in questions)
    if ctx.event_queue is not None:
        events = [e for e in ctx.event_queue.queue if e["type"] == "send_quiz_state"]
        assert len(events) == bool(questions)
        for event in events:
            events_chat_delivery._handle_send_quiz_state(event, workers)
    blocks = owner_quiz.quiz_states(root, "owner")
    assert frames == [(qid, "owner", "open") for qid in questions]
    assert all(blocks[qid]["state"] == "open" and blocks[qid]["wait_ended_at"] and not blocks[qid].get("wait_for_answer")
               for qid in questions)
    if recovered:
        assert blocks["unrelated"]["wait_for_answer"]
        late = owner_quiz.record_answered(root, "owner", quiz_id="first", request_id="late", option_index=None, comment="Yes")
        assert late["ok"] and ("Keep draft" in owner_quiz.recorded_answer_frame(late["block"])) == bool(questions)


@pytest.mark.parametrize("lost", ["put", "stack", "newer", "retained", "fault", "answer"])
def test_denied_grant_keeps_compensation_after_stack_loss(pool, monkeypatch, lost):
    from ouroboros.owner_quiz import record_answered, record_asked, recorded_answer_frame, quiz_states
    from supervisor import queue, workers

    record_asked(pool.root, "owner", quiz_id="quiz", question="Proceed?", options=[], wait_for_answer=True,
                 assumption="Stay here")
    park(pool)
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume", "resume_reason": "timeout"}, workers)
    original, calls = worker_owner_wait.set_owner_wait, []

    def interleave(root, tid, transition, **expected):
        assert not queue._queue_lock._is_owned()
        calls.append(expected["expected_state"])
        if len(calls) == 2:
            if lost == "fault":
                raise store.StoreError("temporary read failure during compensation")
            raise _busy()
        if len(calls) == 1:
            original(root, tid, lambda row: {**row, "owner_pause": {"settled": True}})
        result = original(root, tid, transition, **expected)
        if len(calls) == 1 and lost not in {"put", "fault", "answer"}:
            workers.RUNNING.pop(tid)
        return result

    def fail(*_a, **_k):
        raise OSError("no command sent")

    with monkeypatch.context() as mp:
        mp.setattr(worker_owner_wait, "set_owner_wait", interleave)
        mp.setattr(worker_owner_wait, "_command", fail)
        worker_owner_wait.grant_warm_returns()
        assert pool.original.in_q.empty() and not pool.original.active_capacity
        assert quiz_states(pool.root, "owner")["quiz"]["wait_for_answer"]
        row = load_task_result(pool.root, "owner")["owner_wait"]
        assert row["state"] == "resumed" and row["owner_pause"]["settled"]
        if lost == "answer":
            block = record_answered(pool.root, "owner", quiz_id="quiz", option_index=None, comment="Yes",
                                    request_id="r")["block"]
            assert block["wait_for_answer"] and "wait_ended_at" not in block
            assert "Stay here" not in recorded_answer_frame(block)
        changed = {"newer": {"resume_grant_id": "later"}, "retained": {"state": "retained"}}.get(lost, {})
        original(pool.root, "owner", {**row, **changed, "late_fact": 1})
        worker_owner_wait.retry_pending_owner_waits(workers)
    assert calls == ["waiting", "resumed", "resumed"]
    stored = load_task_result(pool.root, "owner")["owner_wait"]
    if changed:
        assert stored == {**row, **changed, "late_fact": 1}
    else:
        assert stored == {**pool.wait, "state": "waiting", "owner_pause": {"settled": True}, "late_fact": 1}
    if lost in {"put", "fault"}:
        worker_owner_wait.grant_warm_returns()
        assert take_grant(workers, pool.original)["resume_reason"] == "timeout"
        assert load_task_result(pool.root, "owner")["owner_wait"]["late_fact"] == 1
        assert quiz_states(pool.root, "owner")["quiz"]["wait_ended_at"]
    if lost == "answer":
        assert quiz_states(pool.root, "owner")["quiz"] == block


@pytest.mark.parametrize("stage", ["before_put", "failed_put", "queued", "delivered"])
@pytest.mark.parametrize("terminal", [False, True])
def test_only_a_delivered_grant_can_precede_an_answer_or_expiry(pool, monkeypatch, stage, terminal):
    from ouroboros import owner_quiz
    from supervisor import workers

    owner_quiz.record_asked(pool.root, "owner", quiz_id="quiz", question="Proceed?", options=[],
                            wait_for_answer=True, assumption="Keep the draft")
    park(pool)
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume", "resume_reason": "timeout"}, workers)
    write = worker_owner_wait.set_owner_wait

    class Crash(BaseException):
        pass

    def commit(*args, **kw):
        if kw["expected_state"] == "resumed":
            raise _busy()  # failed put, rollback not yet durable
        result = write(*args, **kw)
        if stage == "before_put":
            raise Crash
        return result

    def fail(*args, **kw):
        raise OSError("put failed")

    def busy(*args, **kw):
        raise _busy()

    with monkeypatch.context() as patch:
        patch.setattr(worker_owner_wait, "set_owner_wait", commit)
        if stage == "failed_put":
            patch.setattr(worker_owner_wait, "_command", fail)
        if stage == "before_put":
            with pytest.raises(Crash):
                worker_owner_wait.grant_warm_returns()
        else:
            worker_owner_wait.grant_warm_returns()
    stored = load_task_result(pool.root, "owner")
    wait = stored["owner_wait"]
    assert wait["state"] == "resumed" and wait["wait_ended_at"]
    assert stored["owner_quiz"]["quiz"]["wait_for_answer"]
    assert not owner_quiz._DELIVERED
    delivered = stage == "delivered"
    if delivered:
        with monkeypatch.context() as patch:
            patch.setattr(owner_quiz, "patch_document", busy)
            take_grant(workers, pool.original)
        assert wait["resume_grant_id"] in owner_quiz._DELIVERED
    elif stage == "queued":
        assert not pool.original.in_q.empty() and not owner_wait_store._pending
    else:
        assert pool.original.in_q.empty()
        assert bool(owner_wait_store._pending) == (stage == "failed_put")
        # The next server has the committed row but no outstanding jobs or receipts.
        owner_wait_store._pending.clear()
        owner_quiz._DELIVERED.clear()
    if terminal:
        write_task_result(pool.root, "owner", "failed")
        assert owner_quiz.reconcile_terminal(pool.root, "owner") == ["quiz"]
    block = owner_quiz.record_answered(pool.root, "owner", quiz_id="quiz", option_index=None, comment="Yes",
                                       request_id="r", allow_expired=terminal)["block"]
    if stage == "queued":
        take_grant(workers, pool.original)  # the late receipt cannot change the answer
    assert ("Keep the draft" in owner_quiz.recorded_answer_frame(block)) == delivered
    if delivered:
        assert block["wait_ended_at"] == wait["wait_ended_at"]
    elif terminal:
        assert block["wait_ended_at"] == block["reconciled_at"]
    else:
        assert block["wait_for_answer"] and "wait_ended_at" not in block
    worker_owner_wait.retry_pending_owner_waits(workers)
    assert not owner_quiz._DELIVERED and not owner_wait_store._pending and pool.original.in_q.empty()
    assert owner_quiz.quiz_states(pool.root, "owner")["quiz"] == block


def test_answer_after_the_wait_commit_but_before_a_successful_put_wins(pool, monkeypatch):
    from ouroboros import owner_quiz
    from supervisor import workers

    owner_quiz.record_asked(pool.root, "owner", quiz_id="quiz", question="Proceed?", options=[],
                            wait_for_answer=True, assumption="Keep the draft")
    park(pool)
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume", "resume_reason": "timeout"}, workers)
    write = worker_owner_wait.set_owner_wait

    def commit(*args, **kw):
        wait = write(*args, **kw)
        assert wait["wait_ended_at"] and pool.original.in_q.empty()
        assert owner_quiz.record_answered(pool.root, "owner", quiz_id="quiz", option_index=None,
                                          request_id="r", comment="Yes")["ok"]
        return wait

    monkeypatch.setattr(worker_owner_wait, "set_owner_wait", commit)
    worker_owner_wait.grant_warm_returns()
    assert pool.original.in_q.get_nowait()["phase"] == "resume_granted"
    block = owner_quiz.quiz_states(pool.root, "owner")["quiz"]
    assert block["state"] == "answered" and block["wait_for_answer"] and "wait_ended_at" not in block
    assert "Keep the draft" not in owner_quiz.recorded_answer_frame(block)


@pytest.mark.parametrize("operation", [
    "stop", "repark", "accepted", "recovered", "stale", "pre_grant_save",
    "pre_grant_changed_token", "pre_grant_changed_source", "pre_grant_new_attempt", "different_batch",
])
def test_receipt_belongs_to_the_stack_that_took_the_grant(pool, monkeypatch, operation):
    from ouroboros import owner_quiz, working_checkpoint
    from ouroboros.gateway.task_list_projection import compact_queue_snapshot
    from supervisor import message_bus, queue, workers

    owner_quiz.record_asked(pool.root, "owner", quiz_id="quiz", question="Proceed?", options=[],
                            wait_for_answer=True, assumption="Keep the draft")
    ctx, limit = _context(pool.root, {**pool.meta["task"], "root_task_id": "owner", "execution_timeout_sec": 600},
                          time.time())
    ctx.task_attempt = 3
    pool.original.proc.pid = os.getpid()
    frames, receipts = [], []
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(
        send_quiz_state=lambda *args, **kwargs: frames.append(args)))

    def event(row):
        if row["phase"] == "accepted":
            receipts.append(row)
            return
        worker_owner_wait.handle_owner_wait(row, workers)
        if row["phase"] == "resume":
            worker_owner_wait.grant_warm_returns()

    class LostWorker(Exception):
        pass

    def receive(**kwargs):
        command = pool.original.in_q.get_nowait()
        if command["phase"] == "resume_granted" and pre_grant:
            raise LostWorker  # grant committed, never received
        if command["phase"] == "resume_granted" and operation == "stop":
            ctx.model_wait_context.task["deadline_at"] = "2000-01-01T00:00:00Z"
        if command["phase"] == "resume_granted" and operation == "accepted":
            held.enter_context(contextlib.closing(write_hold(pool.root / "state/current.sqlite")))
        return command

    def run(wait):
        return owner_wait.worker_owner_wait(0, SimpleNamespace(get=receive), SimpleNamespace(put=event), ctx, wait)

    pre_grant = operation.startswith("pre_grant") or operation == "different_batch"
    checkpoint = {**pool.wait, "wait_deadline_at": "2000-01-01T00:00:00Z"}
    if operation == "stop":
        with pytest.raises(ModelWaitInterrupted) as exc:
            run(checkpoint)
        assert exc.value.control_reason == "deadline" and not receipts
        assert owner_quiz.quiz_states(pool.root, "owner")["quiz"]["wait_for_answer"]
        assert not owner_quiz._DELIVERED and not owner_wait_store._pending
        return

    recovering = pre_grant or operation in ("recovered", "stale")
    if recovering:
        owner_quiz.request_quiz_wait(ctx, "quiz")
        _spent_bound(ctx)
        working_checkpoint.save_round(limit, "post_batch")
        checkpoint = owner_wait.checkpoint_owner_wait(ctx, limit.messages, {}, {}, 4, [], set())
        if operation == "different_batch":
            checkpoint = owner_wait.checkpoint_owner_wait(ctx, limit.messages, {}, {}, 4, [], set())
    if pre_grant:
        with pytest.raises(LostWorker):
            run(checkpoint)
        assert not receipts and not getattr(ctx, "_received_owner_grant", None)
    else:
        with contextlib.ExitStack() as held:
            assert run(checkpoint) == "timeout"
        [receipt] = receipts
        assert receipt["resume_grant_id"] == pool.meta["owner_wait"]["resume_grant_id"]
    wait = pool.meta["owner_wait"]
    if recovering:
        from supervisor import events_chat_delivery, restart_retention

        if not pre_grant:
            worker_owner_wait.handle_owner_wait(receipt, workers)
            assert working_checkpoint.save_round(limit, "ready")  # only the receipt changed
        owner_quiz._DELIVERED.clear()
        owner_wait_store._pending.clear()
        if operation == "stale":
            owner_wait.set_owner_wait(pool.root, "owner", {**wait, "resume_grant_id": "another"})
        if operation == "pre_grant_save":
            queue, state, _ = _install_queue(pool.root, monkeypatch)
            [task] = restart_retention.recover_saved_running([pool.meta], pool.root, transaction={}, cause="app_stop")
            queue.PENDING.append(task)
            assert task["_budget_pause_hold"] and owner_quiz.quiz_states(pool.root, "owner")["quiz"]["wait_for_answer"]
            monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
            assert queue.resume_budget_paused_task("owner")["ok"]
        else:
            task = {"id": "owner", "_attempt": 4}
            assert restart_retention._recovery_source(pool.root, task, 3, "app_stop")
        if operation == "pre_grant_changed_token":
            owner_wait.set_owner_wait(pool.root, "owner", {**wait, "resume_grant_id": "another"})
        if operation == "pre_grant_changed_source":
            owner_wait.set_owner_wait(pool.root, "owner", {**wait, "source_ref": pool.wait["source_ref"]})
        if operation == "pre_grant_new_attempt":
            write_task_result(pool.root, "owner", "running", task_attempt=5)
        consumer, next_limit = _loop_ctx(pool.root, "owner", attempt=4)
        consumer.event_queue = stdqueue.Queue()
        consumer.working_recovery = task["_working_recovery"]
        saved = working_checkpoint.load_recovery(consumer)
        owner_wait.restore_continuation_state(next_limit.tools, saved, [], {}, {}, set())
        if pre_grant:
            assert not owner_quiz._DELIVERED and not owner_wait_store._pending
        assert owner_quiz.quiz_states(pool.root, "owner")["quiz"]["wait_for_answer"]
        monkeypatch.setattr("ouroboros.utils.utc_now_iso", lambda: "2026-12-31T12:00:00Z")
        working_checkpoint.consume_recovery(consumer, saved["_working_handoff"])
        block = owner_quiz.quiz_states(pool.root, "owner")["quiz"]
        if operation in ("recovered", "pre_grant_save"):
            expected = wait["wait_ended_at"] if operation == "recovered" else "2026-12-31T12:00:00Z"
            assert block["wait_ended_at"] == load_task_result(pool.root, "owner")["owner_wait"]["wait_ended_at"] == expected
            assert not block.get("wait_for_answer") and not frames
            events_chat_delivery._handle_send_quiz_state(consumer.event_queue.get_nowait(), workers)
            assert frames == [("quiz", "owner", "open")]
        else:
            assert block["wait_for_answer"] and "wait_ended_at" not in block
        assert consumer.event_queue.empty() and pool.original.in_q.empty()
        return
    public = compact_queue_snapshot({"running": [pool.meta]})["running"][0]["owner_wait"]
    assert not {"resume_grant_id", "wait_ended_at", "resume_reason"} & public.keys()
    assert public.get("state") != "resumed"
    for wrong in ({"task_attempt": 4}, {"wait_id": "stale"}, {"resume_grant_id": "stale"}, {"pid": -1}):
        worker_owner_wait.handle_owner_wait({**receipt, **wrong}, workers)
    assert not owner_quiz._DELIVERED and not owner_wait_store._pending
    if operation == "repark":
        # The second park itself carries the receipt even if the first event is still in transit.
        assert run({**checkpoint, "wait_id": "next", "quiz_id": ""}) == "timeout"
        assert len(receipts) == 1
        assert owner_quiz.quiz_states(pool.root, "owner")["quiz"]["wait_ended_at"] == wait["wait_ended_at"]
    with monkeypatch.context() as patch:
        patch.setattr(owner_quiz, "patch_document", lambda *a, **k: pytest.fail("receipt handler wrote a task"))
        worker_owner_wait.handle_owner_wait(receipt, workers)
    stored = owner_quiz.patch_document

    def write(*args, **kwargs):
        assert not queue._queue_lock._is_owned()
        return stored(*args, **kwargs)

    monkeypatch.setattr(owner_quiz, "patch_document", write)
    worker_owner_wait.retry_pending_owner_waits(workers)
    worker_owner_wait.handle_owner_wait(receipt, workers)
    worker_owner_wait.retry_pending_owner_waits(workers)
    assert not owner_quiz._DELIVERED and not owner_wait_store._pending
    assert frames == [("quiz", "owner", "open")]
    assert compact_queue_snapshot({"running": [pool.meta]})["running"][0]["owner_wait"]["state"] == "resumed"
    assert owner_quiz.quiz_states(pool.root, "owner")["quiz"]["wait_ended_at"] == wait["wait_ended_at"]


@pytest.mark.parametrize("kind", ["sleep", "sleep_written", "question"])
def test_worker_returns_before_the_server_retries_its_write(pool, monkeypatch, kind):
    import multiprocessing

    from ouroboros import display_projections, owner_mailbox, owner_quiz, swarm_receipt
    from ouroboros.subagent_metrics import set_name
    from supervisor import workers
    from tests._owner_wait_helpers import run_parked_worker

    def receive():
        assert server.poll(20)
        return server.recv()

    refresh = []
    monkeypatch.setattr(swarm_receipt, "refresh_for_task", lambda *args, **kw: refresh.append(args))
    spawn = multiprocessing.get_context("spawn")
    server, child = spawn.Pipe()
    proc = spawn.Process(target=run_parked_worker, args=(pool.root, child, kind))
    proc.start()
    child.close()
    pool.original.proc.pid = proc.pid
    try:
        event = receive()
        assert event["phase"] == "park"
        worker_owner_wait.handle_owner_wait(event, workers)
        assert owner_mailbox.write_owner_message(pool.root, "New message", "owner", msg_id="m")
        server.send(pool.original.in_q.get_nowait())
        resume = receive()
        assert resume["phase"] == "resume" and resume["resume_reason"] == "owner_text"
        worker_owner_wait.handle_owner_wait(resume, workers)
        worker_owner_wait.grant_warm_returns()
        grant = pool.original.in_q.get_nowait()
        assert grant["phase"] == "resume_granted"
        if kind.startswith("sleep"):
            with (contextlib.closing(write_hold(pool.root / "state/current.sqlite")) if kind == "sleep"
                  else contextlib.nullcontext()):
                server.send(grant)
                fact = receive()
                assert fact["phase"] == "refresh" and fact["sleep_id"] == event["checkpoint"]["sleep"]["sleep_id"]
                assert fact["recorded"] is (kind == "sleep_written")
                worker_owner_wait.handle_owner_wait(fact, workers)
                if kind == "sleep":
                    display_projections.project(display_projections.take(workers))
                assert receive() == {"returned": True, "budgets": [0]}
        else:
            server.send(grant)
            receipt = receive()
            assert receipt["phase"] == "accepted" and receipt["resume_grant_id"] == grant["resume_grant_id"]
            assert receive() == {"returned": True, "budgets": []}
            with contextlib.closing(write_hold(pool.root / "state/current.sqlite")):
                worker_owner_wait.handle_owner_wait(receipt, workers)
                worker_owner_wait.retry_pending_owner_waits(workers)
            quiz_id = event["checkpoint"]["quiz_id"]
            assert owner_quiz.quiz_states(pool.root, "owner")[quiz_id]["wait_for_answer"]
    finally:
        server.close()
        proc.join(20)
    assert proc.exitcode == 0 and len(owner_wait_store._pending) == 1
    workers.RUNNING.clear()  # the worker's custody ended before the retry
    worker_owner_wait.retry_pending_owner_waits(workers)
    assert not refresh
    if kind.startswith("sleep"):
        work = display_projections.take(workers)
        assert work is not None
        display_projections.project(work)
        assert refresh == [(pool.root, "owner")]
    assert not owner_wait_store._pending and not owner_quiz._DELIVERED and pool.original.in_q.empty()
    if kind.startswith("sleep"):
        with store.open_store(pool.root, write=False) as txn:
            row = txn.get_row(set_name("swarm_waits", "owner"), fact["sleep_id"])
        assert row["selection"]["sleep_id"] == fact["sleep_id"]
        assert row["woke_at"] == fact["woke_at"] and row["woke_by"] == "owner_text"
    else:
        assert owner_quiz.quiz_states(pool.root, "owner")[quiz_id]["wait_ended_at"]


@pytest.mark.parametrize("busy", ["anchor", "publish", "lock"])
def test_sleep_display_retries_only_the_unpublished_tree(pool, monkeypatch, busy):
    from ouroboros import display_projections, platform_layer, swarm_receipt, swarm_wait_facts, task_store
    from supervisor import workers

    assert swarm_receipt.publish(pool.root, "owner")["selected_waits"] == []
    wake = "2026-12-31T12:00:00Z"
    swarm_wait_facts.defer_sleep_wake(pool.root, "owner", "sleep", wake, "timeout")
    with monkeypatch.context() as held:
        acquire = platform_layer.acquire_exclusive_file_lock
        receipt = pool.root / "state" / f"swarm_receipt.{hashlib.sha256(b'owner').hexdigest()}.lock"

        def locked(lock_path, **kwargs):
            if lock_path != receipt:
                return acquire(lock_path, **kwargs)
            assert kwargs["timeout_sec"] == 0
            kwargs["outcome"].update(reason="contention")

        if busy == "lock":
            held.setattr(platform_layer, "acquire_exclusive_file_lock", locked)
        else:
            held.setattr(task_store, "receipt_anchor" if busy == "anchor" else "patch_document", Mock(side_effect=_busy()))
        display_projections.project(display_projections.take(workers))
    assert owner_wait_store.sleep_measurements_pending()
    monkeypatch.setattr(swarm_wait_facts, "_write", lambda *a, **kw: pytest.fail("wake written twice"))
    display_projections.project(display_projections.take(workers))
    assert not owner_wait_store.sleep_measurements_pending()
    [saved] = load_task_result(pool.root, "owner")["swarm_receipt"]["selected_waits"]
    assert saved["woke_at"] == wake and saved["woke_by"] == "timeout"


def test_in_slot_return_does_not_claim_an_armed_sleep(pool):
    ctx, _ = _loop_ctx(pool.root, "owner", attempt=3)
    assert model_sleep.request_sleep(ctx, model_sleep.selectors(ctx), "warm")["reason"] == "sleep_armed"
    with model_sleep.in_slot_wait(ctx, 1):
        pass
    assert not owner_wait_store.sleep_measurements_pending()
    assert ctx._owner_wait_requested == "sleep:" + ctx._model_sleep["sleep_id"]


def test_redeferring_a_busy_write_keeps_a_newer_observation():
    observed, key = [], ("reason", "root", "task", "wait")

    def old():
        observed.append("old")
        owner_wait_store.defer_wait_write(key, lambda: observed.append("new"))
        raise _busy()

    owner_wait_store.defer_wait_write(key, old)
    owner_wait_store.retry_wait_writes()
    owner_wait_store.retry_wait_writes()
    assert observed == ["old", "new"] and not owner_wait_store._pending


def test_bad_rollback_is_reported_and_retired_even_with_intervening_contention(caplog):
    faults = [store.StoreBusy("invalid", reason="uninspectable"), _busy(), ValueError("bad row")]

    def write():
        raise faults.pop(0)

    owner_wait_store.after_grant(("rollback", "t", "grant"), write)
    for _ in range(3):
        owner_wait_store.retry_wait_writes()
    assert not faults and not owner_wait_store._pending
    warnings = [r for r in caplog.records if r.name == owner_wait_store.__name__ and r.levelname == "WARNING"]
    assert [r.exc_info[0] for r in warnings] == [store.StoreBusy, ValueError]


def test_busy_warm_return_yields_the_lane_without_an_extra_sleep(monkeypatch):
    from supervisor.workspace_preparation import ADMISSION_LANE

    queued, meta = [], {"_resume_claim": "claim"}
    generation = SimpleNamespace(launches_closed=lambda: False,
                                 submit=lambda job, lane: queued.append((job, lane)) or True)

    def busy(*args):
        raise _busy()

    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("a busy grant slept on the admission lane"))
    monkeypatch.setattr(worker_owner_wait, "_resume_attempt", busy)
    worker_owner_wait._resume_job("t", meta, object(), "claim", generation)
    assert meta["_resume_claim"] == "claim" and [lane for _, lane in queued] == [ADMISSION_LANE]


@pytest.mark.parametrize("bad", [3, -1, False, 1.0, "1", None])
def test_park_and_readback_reject_a_newer_or_malformed_task_attempt(tmp_path, bad):
    from ouroboros.task_store import patch_document

    write_task_result(tmp_path, "task", "running", task_attempt=1)
    park = {"state": "waiting", "task_attempt": 2, "wait_id": "w", "source_ref": "ref"}
    patch_document(tmp_path, "task", lambda row: {**row, "task_attempt": bad})
    with pytest.raises(owner_wait.OwnerWaitSuperseded):
        owner_wait.set_owner_wait(tmp_path, "task", park, expected_attempt=2)
    patch_document(tmp_path, "task", lambda row: {**row, "owner_wait": park})
    with pytest.raises(owner_wait.OwnerWaitSuperseded):
        owner_wait_store.current_wait(tmp_path, "task", 2)


@pytest.mark.parametrize("gap", ["source", "retirement", "answer"])
def test_new_park_after_recovery_can_replace_only_the_earlier_wait(pool, monkeypatch, gap):
    from ouroboros import artifacts, loop, owner_quiz, working_checkpoint
    from supervisor import events_chat_delivery, message_bus, restart_retention, workers

    prior, limit = _loop_ctx(pool.root, "owner", attempt=2)
    prior._owner_wait_requested = "previous"
    owner_quiz.record_asked(pool.root, "owner", quiz_id="previous", question="Proceed?", options=[],
                            wait_for_answer=True, assumption="Keep the draft")
    saved = owner_wait.checkpoint_owner_wait(prior, limit.messages, {}, {}, 4, [], set())
    old = owner_wait.set_owner_wait(pool.root, "owner", {**saved, "state": "waiting"}, expected_attempt=2)
    task = pool.meta["task"]
    assert restart_retention._recovery_source(pool.root, task, 2, "app_stop")
    ctx, _ = _loop_ctx(pool.root, "owner", attempt=task["_attempt"])
    ctx.working_recovery = task["_working_recovery"]
    if gap == "source":
        def unavailable(*_):
            raise OSError("source unreadable")
        with monkeypatch.context() as patch:
            patch.setattr(artifacts, "read_actor_source_bytes", unavailable)
            assert not loop._load_working_recovery(ctx, []) and ctx.working_recovery is None
        assert load_task_result(pool.root, "owner")["owner_wait"] == old
    else:
        recovered = working_checkpoint.load_recovery(ctx)
        retries, frames = [], []
        ctx.event_queue = stdqueue.Queue()
        monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(
            send_quiz_state=lambda *args, **kwargs: frames.append(args)))
        with database_reader(pool.root, write=True) as release, monkeypatch.context() as patch:
            def unblock(_seconds):
                assert not retries
                retries.append(True)
                release()
                owner_wait.set_owner_wait(pool.root, "owner", lambda wait: {**wait, "settled": True})
                if gap == "answer":
                    assert owner_quiz.record_answered(pool.root, "owner", quiz_id="previous", option_index=None,
                                                      request_id="r", comment="Yes")["ok"]

            patch.setattr(owner_wait_store, "time", SimpleNamespace(sleep=unblock))
            working_checkpoint.consume_recovery(ctx, recovered["_working_handoff"])
        current = load_task_result(pool.root, "owner")["owner_wait"]
        assert retries == [True] and current["settled"] and current["state"] == "resumed"
        assert current["resume_reason"] == "recovered_after_stop"
        assert not frames
        if gap == "retirement":
            events_chat_delivery._handle_send_quiz_state(ctx.event_queue.get_nowait(), workers)
            assert frames == [("previous", "owner", "open")]
        assert ctx.event_queue.empty()

    # The first park write had no confirmed outcome. RUNNING has no copy of the old wait.
    def uncertain(*args, **kwargs):
        raise _busy(uncertain=True)

    with monkeypatch.context() as patch:
        patch.setattr(worker_owner_wait, "set_owner_wait", uncertain)
        worker_owner_wait.handle_owner_wait(pool.event, workers)
    assert pool.original.in_q.empty()
    worker_owner_wait.retry_pending_owner_waits(workers)
    assert pool.original.in_q.get_nowait()["phase"] == "parked"
    live = {**pool.wait, "state": "waiting"}
    with pytest.raises(owner_wait.OwnerWaitSuperseded):
        owner_wait.set_owner_wait(pool.root, "owner", {**live, "wait_id": "another"}, expected_attempt=3)
    assert load_task_result(pool.root, "owner")["owner_wait"] == live
    if gap != "answer":
        assert owner_quiz.record_answered(pool.root, "owner", quiz_id="previous", option_index=None,
                                          request_id="r", comment="Yes")["ok"]
    block = owner_quiz.quiz_states(pool.root, "owner")["previous"]
    assert ("Keep the draft" in owner_quiz.recorded_answer_frame(block)) == (gap == "retirement")
    if gap == "retirement":
        assert block["wait_ended_at"] == current["wait_ended_at"]
    else:
        assert block["wait_for_answer"] and "wait_ended_at" not in block


@pytest.mark.parametrize("phase", ["park", "grant", "unconfirmed_read"])
def test_uncertain_commit_is_identified_before_any_command(pool, monkeypatch, phase):
    from supervisor import workers
    # The retry's best-effort RUNNING mirror never made it to the canonical drive.
    write_task_result(pool.root, "owner", "running", task_attempt=1)
    pool.meta["attempt"] = pool.meta["task"]["_attempt"] = 2
    pool.event["task_attempt"] = pool.wait["task_attempt"] = 2
    write, read = worker_owner_wait.set_owner_wait, worker_owner_wait.current_wait
    uncertain = ["waiting" if phase == "park" else "resumed"]

    def committed(*a, **kw):
        result = write(*a, **kw)
        if uncertain and result["state"] == uncertain[0]:
            uncertain.pop()
            raise _busy(uncertain=True)
        return result

    monkeypatch.setattr(worker_owner_wait, "set_owner_wait", committed)
    worker_owner_wait.handle_owner_wait(pool.event, workers)
    if phase == "park":
        assert pool.original.in_q.empty()
        worker_owner_wait.retry_pending_owner_waits(workers)
    assert pool.original.in_q.get_nowait()["phase"] == "parked"
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume", "resume_reason": "owner_text"}, workers)
    if phase == "unconfirmed_read":
        def unreadable(*_):
            raise _busy()
        monkeypatch.setattr(worker_owner_wait, "current_wait", unreadable)
    worker_owner_wait.grant_warm_returns()
    if phase == "unconfirmed_read":
        assert pool.original.in_q.empty()
        assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "waiting"
        monkeypatch.setattr(worker_owner_wait, "current_wait", read)
    worker_owner_wait.grant_warm_returns()
    assert not uncertain
    command = pool.original.in_q.get_nowait()
    assert command["phase"] == "resume_granted" and command["task_attempt"] == 2
    owner_wait_store.correct_wake_reason(pool.root, "owner", "wait", 2, "owner_text", "answer")
    saved = load_task_result(pool.root, "owner")
    assert saved["task_attempt"] == 1 and saved["owner_wait"]["resume_reason"] == "answer"
    assert pool.original.in_q.empty() and pool.original.active_capacity


@pytest.mark.parametrize("phase", ["parked", "requested"])
@pytest.mark.parametrize("presence", [False, True])
def test_hard_stop_reaches_a_parked_stack_even_without_a_grant(tmp_path, phase, presence):
    from ouroboros.cancel_intents import request_cancel

    ctx, events = context(tmp_path), []
    ctx.model_wait_context = TaskModelWait(task={"id": ctx.task_id, "_presence_turn": presence},
                                           drive_root=tmp_path, event_queue=None, worker_slot_held=presence)
    checkpoint = {"wait_id": "one", "quiz_id": "q1", "wait_deadline_at": "2000-01-01T00:00:00+00:00"}
    polls = []

    def receive(**_kw):
        polls.append(len(events))
        assert len(polls) <= 2
        if phase == "parked" or len(events) == 2:
            request_cancel(tmp_path, ctx.task_id, source="test")
        if len(polls) == 1:
            return {**events[0], "phase": "parked"}
        raise stdqueue.Empty

    with pytest.raises(ModelWaitInterrupted) as interrupted:
        owner_wait.worker_owner_wait(0, SimpleNamespace(get=receive), SimpleNamespace(put=events.append), ctx, checkpoint)
    assert interrupted.value.control_reason == "cancelled"
    assert polls == ([1] if phase == "parked" else [1, 2])


def test_parked_pool_worker_leaves_control_reads_to_supervisor(tmp_path, monkeypatch):
    events, replies = [], iter(("parked", None, "resume_granted"))
    ctx = SimpleNamespace(task_id="t", task_attempt=1, pending_events=[], drive_root=tmp_path,
                          model_wait_context=SimpleNamespace(worker_slot_held=True, task={"id": "t"}))
    monkeypatch.setattr(owner_wait, "hard_wait_control", lambda *_: pytest.fail("extra control read"))

    def receive(**kwargs):
        if phase := next(replies):
            return {**events[-1], "phase": phase}
        raise stdqueue.Empty

    outcome = owner_wait.worker_owner_wait(0, SimpleNamespace(get=receive), SimpleNamespace(put=events.append), ctx,
                                           {"wait_id": "wait", "wait_deadline_at": "2000-01-01T00:00:00+00:00"})
    assert outcome == "timeout" and [e["phase"] for e in events] == ["park", "resume"]


def test_a_wrap_up_still_waits_for_the_grant(tmp_path):
    from ouroboros.cancel_intents import request_cancel, STOP_POLICY_FINALIZE
    from ouroboros.owner_mailbox import write_owner_message, KIND_FINALIZE_NOW

    ctx, events = context(tmp_path), []
    request_cancel(tmp_path, ctx.task_id, source="test", requested_stop_policy=STOP_POLICY_FINALIZE)
    assert write_owner_message(tmp_path, "finish", ctx.task_id, msg_id="wrap", kind=KIND_FINALIZE_NOW)
    commands = iter(["parked", None, "resume_granted"])

    def receive(**_kw):
        if phase := next(commands):
            return {**events[-1], "phase": phase}
        raise stdqueue.Empty

    result = owner_wait.worker_owner_wait(0, SimpleNamespace(get=receive), SimpleNamespace(put=events.append),
                                          ctx, {"wait_id": "wait"})
    assert result == "control:finalize_now" and [e["phase"] for e in events] == ["park", "resume"]


def test_a_retained_wait_never_grants_the_old_stack(pool):
    from supervisor import workers

    park(pool)
    retained = owner_wait.set_owner_wait(pool.root, "owner", lambda row: {**row, "state": "retained"})
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume", "resume_reason": "answer"}, workers)
    worker_owner_wait.grant_warm_returns()
    assert pool.original.in_q.empty() and not pool.original.active_capacity
    assert load_task_result(pool.root, "owner")["owner_wait"] == retained


@pytest.mark.parametrize("uncertain", [False, True])
def test_direct_wait_retries_each_write_without_repeating_the_question_or_admission(tmp_path, monkeypatch, uncertain):
    from ouroboros.owner_mailbox import KIND_QUIZ_ANSWER, write_owner_message

    ctx = native_context(tmp_path)
    ctx.task_attempt = 2
    write_task_result(tmp_path, ctx.task_id, "running", task_attempt=1)
    _spent_bound(ctx)
    question = {"type": "send_quiz", "task_id": ctx.task_id, "quiz_id": "q1"}
    ctx.pending_events = [question]
    write, admit, attempts, admissions = owner_wait.set_owner_wait, owner_wait._admit_direct_continuation_wake, [], []

    def contended(*args, **kwargs):
        step = kwargs.get("expected_state") or "park"
        attempts.append(step)
        assert store.bounded_wait(10) == 0
        if attempts.count(step) == 1:
            if uncertain:
                write(*args, **kwargs)
            raise _busy(uncertain=uncertain)
        return write(*args, **kwargs)

    def retry(_seconds):
        assert len(attempts) <= 4
        if attempts[-1] == "waiting" and not uncertain:
            assert write_owner_message(tmp_path, "Proceed", ctx.task_id, kind=KIND_QUIZ_ANSWER, msg_id="quiz_answer:q1")

    monkeypatch.setattr(owner_wait, "set_owner_wait", contended)
    monkeypatch.setattr(owner_wait, "_admit_direct_continuation_wake",
                        lambda *args: admissions.append(True) or admit(*args))
    monkeypatch.setattr(time, "sleep", retry)
    messages = []
    owner_wait.wait_after_tools(ctx, messages, {}, {}, 1, [], set())
    row = load_task_result(tmp_path, ctx.task_id)["owner_wait"]
    assert row["state"] == "resumed" and row["task_attempt"] == 2
    assert row["resume_reason"] == ("timeout" if uncertain else "answer")
    assert attempts == (["park", "waiting"] if uncertain else ["park", "park", "waiting", "waiting"])
    assert admissions == [True] and ctx.event_queue.get_nowait() == question
    assert ctx.event_queue.get_nowait()["type"] == "typing_start" and ctx.event_queue.empty()
    assert not ctx._loop_mailbox_seen_ids
    assert len(messages) == int(uncertain)


def test_required_restore_rechecks_live_handoff_and_stops_on_real_faults(tmp_path, monkeypatch):
    from ouroboros.agent import _load_start_continuation
    from ouroboros.evidence_packs import EvidenceUnavailable

    ctx = native_context(tmp_path)
    block = owner_wait.checkpoint_owner_wait(ctx, [{"role": "tool", "content": "done"}], {}, {}, 1, [], set())
    owner_wait.set_owner_wait(tmp_path, ctx.task_id, {**block, "state": "waiting"})
    handoff = {**block, "restart_transaction_id": "tx"}
    original, reads = owner_wait.read_actor_source_bytes, []

    def read(*args):
        reads.append(True)
        if len(reads) == 1:
            raise EvidenceUnavailable("locked source", reason="busy")
        return original(*args)

    monkeypatch.setattr(owner_wait, "read_actor_source_bytes", read)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    assert _load_start_continuation(ctx, {"_owner_wait_resume": handoff})["messages"][0]["content"] == "done"
    assert len(reads) == 2
    with database_reader(tmp_path, exclusive=True) as release:
        monkeypatch.setattr(time, "sleep", lambda _: release())
        assert owner_wait.load_owner_wait(ctx)["wait_id"] == handoff["wait_id"]
    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("a permanent error cannot wait"))

    def permanent(*args, **kwargs):
        raise store.StoreBusy("broken", reason="uninspectable")
    monkeypatch.setattr(owner_wait, "load_task_result", permanent)
    with pytest.raises(store.StoreBusy, match="broken"):
        owner_wait.load_owner_wait(ctx)
    monkeypatch.setattr(owner_wait, "set_owner_wait", permanent)
    with pytest.raises(store.StoreBusy, match="broken"):
        owner_wait.direct_owner_wait(ctx, block)


def test_presence_preflight_retries_only_its_question_read_before_lending(tmp_path, monkeypatch):
    from ouroboros import owner_quiz, presence_continuation

    ctx = native_context(tmp_path)
    seen = []
    def read(root, task, *, strict):
        assert strict and store.bounded_wait(1) == 0
        seen.append("read")
        if len(seen) == 1:
            raise _busy()
        return {"q1": {"presence_contact": {"task_id": task, "binding_id": "room", "source_event_id": "event"}}}

    monkeypatch.setattr(owner_quiz, "quiz_states", read)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    lease = SimpleNamespace(review_wait=lambda *_: seen.append("park") or "timeout")
    binding = SimpleNamespace(lease=lease, drive_root=tmp_path, task_id=ctx.task_id)
    monkeypatch.setattr(presence_continuation, "_yield_conversation", lambda *_: seen.append("lend") or False)
    assert presence_continuation.presence_review_wait(binding, ctx, {"reason": "owner", "quiz_id": "q1"}, []) == "timeout"
    assert seen == ["read", "read", "lend", "park"]


@pytest.mark.parametrize("worker", [False, True])
@pytest.mark.parametrize("stop", [False, True])
def test_only_a_returning_presence_author_confirms_its_shared_questions(pool, monkeypatch, worker, stop):
    from ouroboros import cancel_intents, owner_quiz, presence_continuation as presence
    from supervisor import message_bus, workers

    ctx, _ = _context(pool.root, {**pool.meta["task"], "root_task_id": "owner", "execution_timeout_sec": 600},
                      time.time())
    ctx.task_attempt = 3
    pool.original.proc.pid = os.getpid()
    frames = []
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(
        send_quiz_state=lambda qid, *a, **kw: frames.append(qid)))
    for qid in ("first", "second"):
        owner_quiz.record_asked(pool.root, "owner", quiz_id=qid, question="Proceed?", options=[],
            wait_for_answer=True, assumption="Keep draft",
            presence_contact={"task_id": "owner", "binding_id": "room", "source_event_id": "event"})
        owner_quiz.request_quiz_wait(ctx, qid)
    _spent_bound(ctx)
    checkpoint = owner_wait.checkpoint_owner_wait(ctx, [], {}, {}, 1, [], set())

    def deliver(event):
        worker_owner_wait.handle_owner_wait(event, workers)
        if event["phase"] == "resume":
            worker_owner_wait.grant_warm_returns()

    def reacquire(check):
        worker_owner_wait.retry_pending_owner_waits(workers)
        assert not frames and not getattr(ctx, "_received_owner_grant", None)
        row = load_task_result(pool.root, "owner")
        assert owner_quiz.wait_for_display(row["owner_wait"], row["owner_quiz"])["state"] == "waiting"
        answer = owner_quiz.record_answered(pool.root, "owner", quiz_id="first", option_index=None,
                                            comment="Yes", request_id="r")["block"]
        assert answer["wait_for_answer"] and "Keep draft" not in owner_quiz.recorded_answer_frame(answer)
        if stop:
            cancel_intents.request_cancel(pool.root, "owner", source="test")
        return not check()

    lease = SimpleNamespace(reacquire=reacquire)
    if worker:
        lease.review_wait = lambda c, w: owner_wait.worker_owner_wait(
            0, pool.original.in_q, SimpleNamespace(put=deliver), c, w)
    binding = SimpleNamespace(lease=lease, drive_root=pool.root, task_id="owner")
    monkeypatch.setattr(presence, "_yield_conversation", lambda *_: True)
    monkeypatch.setattr(presence, "reentry_note", lambda *a, **kw: "resumed")
    monkeypatch.setattr(presence, "record_reentry_contribution", lambda *_: None)
    assert presence.presence_review_wait(binding, ctx, checkpoint, []) == "timeout"
    worker_owner_wait.retry_pending_owner_waits(workers)
    assert frames == ([] if stop else ["second"])
    assert presence.conversation_lost(ctx) == ("cancelled" if stop else "")
    owner_quiz.reconcile_terminal(pool.root, "owner")
    second = owner_quiz.quiz_states(pool.root, "owner")["second"]
    assert bool(owner_quiz.asker_went_on(second, "owner")) is not stop


@pytest.mark.parametrize("at_resume", [False, True])
def test_direct_stop_ends_only_the_blocked_transition(tmp_path, monkeypatch, at_resume):
    ctx = native_context(tmp_path)
    stopped = []
    monkeypatch.setattr(ctx.model_wait_context, "control_reason", lambda: "cancelled" if stopped else None)
    write = owner_wait.set_owner_wait

    def contend(*args, **kwargs):
        if bool(kwargs.get("expected_state")) == at_resume:
            stopped.append(True)
            with contextlib.closing(write_hold(tmp_path / "state/current.sqlite")):
                return write(*args, **kwargs)
        return write(*args, **kwargs)

    monkeypatch.setattr(owner_wait, "set_owner_wait", contend)
    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("a hard stop must end the hold"))
    with pytest.raises(ModelWaitInterrupted) as interrupted:
        owner_wait.direct_owner_wait(ctx, {"wait_id": "wait", "wait_deadline_at": "2000-01-01T00:00:00+00:00"})
    assert interrupted.value.control_reason == "cancelled" and stopped == [True]
    row = load_task_result(tmp_path, ctx.task_id).get("owner_wait") or {}
    assert row.get("state") == ("waiting" if at_resume else None)
