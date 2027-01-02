"""Saved warm parks retain custody across restart selection and legacy handoffs.

Real checkpoint, worker-stop, snapshot, Resume and loop-restore owners; no live
provider or application process. Legacy carriers model the pre-fix stop output.
"""
from __future__ import annotations

import copy
import json
import queue as stdqueue
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros import budget_pause, delegate_recovery, model_sleep, owner_pause, owner_wait
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.store import StoreBusy
from ouroboros.task_results import STATUS_RUNNING, STATUS_SCHEDULED, load_task_result, write_task_result
from supervisor import restart_retention, restart_returns, worker_owner_wait
from supervisor.events_budget import budget_hold_fact
from tests._budget_pause_exact_helpers import _install_queue, _loop_ctx
from tests.test_restart_retention import _pool_events



def _started(root, *, direct=False, attempt=1):
    tid = "saved-warm"
    write_task_result(root, tid, STATUS_RUNNING, chat_id=0, task_attempt=attempt,
                      root_task_id=tid, _is_direct_chat=direct,
                      origin_message_text="Keep the completed effect; continue the analysis",
                      origin_message_ref={"chat_id": 0, "client_message_id": "original"},
                      billing_group={"billing_group_id": tid, "billing_group_limit_usd": 20.0,
                          "billing_group_limit_source": "initial_task_admission",
                          "billing_group_limit_revision": "original"})
    ctx, limit = _loop_ctx(root, tid, direct=direct, attempt=attempt)
    from tests.test_context_fit_v664 import _plan
    # Use the real loop's governance + initial-input shape, matching its fit plan.
    limit.messages[:1] = _plan().messages_for("max")
    return ctx, limit


def _park(root, workers, reason, *, direct=False, attempt=1, answered=False):
    tid = "saved-warm"
    ctx, limit = _started(root, direct=direct, attempt=attempt)
    extra = {}
    if reason == "owner_pause":
        fence, _ = owner_pause.install_fence(root, tid, request_id="pause-once")
        extra["pause"] = {"fence_id": fence["fence_id"], "generation": 1, "root_task_id": tid,
                          "detached_reviews": [{"operation_id": "paid-review", "state": "in_flight"}],
                          "external_runs": {"runs": [], "custody_read": "ok"}}
    elif reason == "sleep":
        ctx._model_sleep = {"sleep_id": "sleep-once", "mode": "warm",
                            "wake_at": "2099-01-01T00:00:00+00:00", "senders": []}
    elif reason == "review":
        extra["review_binding"] = "paid-review"
    # call_a completed; call_b was sent without a result, unless ``answered``. Neither may replay.
    if answered:
        limit.messages.append({"role": "tool", "tool_call_id": "call_b", "content": "done b"})
    wait = owner_wait.checkpoint_owner_wait(ctx, limit.messages, {}, limit.accumulated_usage,
                                            4, [], {"seen-owner"}, **extra)
    owner_wait.set_owner_wait(root, tid, {**wait, "state": "waiting"})
    task = {"id": tid, "type": "task", "chat_id": 0, "root_task_id": tid, "_attempt": attempt}
    workers.RUNNING[tid] = {"task": task, "worker_id": 0, "attempt": attempt}
    return ctx, limit, wait, task


def _handoff(root, workers, wait, *, legacy=False, include_sleep=True, ack=False):
    tid = "saved-warm"
    if legacy:
        # Exact carrier the old common selector wrote, before any stop mutation.
        workers.RUNNING[tid]["task"]["_owner_wait_resume"] = {
            **wait, "state": "waiting", "restart_transaction_id": "restart-once"}
        selected = {tid}
    else:
        selected = owner_wait.prepare_owner_wait_handoffs(root, workers.RUNNING, "restart-once",
                                                          include_sleep=include_sleep)
    restart_retention.prepare_restart_returns(root, workers.RUNNING, workers.PENDING,
                                               transaction_id="restart-once", owner_wait_ids=selected)
    if ack:
        transaction = delegate_recovery._read_restart_transaction(root, "restart-once")
        delegate_recovery._write_restart_transaction(root, {
            **transaction, "status": "normal_exit_acknowledged", "exit_code": 42})
    return selected


def _stop_boot(queue, workers, selected):
    workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                         stop_source="server_shutdown", retain_saved_work=True, preserve_pending=True,
                         preserve_running_task_ids=selected)
    workers.PENDING.clear()
    workers.RUNNING.clear()
    queue.restore_pending_from_snapshot()
    return next(task for task in workers.PENDING if task["id"] == "saved-warm")


@pytest.mark.parametrize("reason", ["owner_pause", "sleep", "owner", "review"])
@pytest.mark.parametrize("ack", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_current_and_legacy_handoffs_keep_source_and_applicable_hold(tmp_path, monkeypatch, reason, ack, legacy):
    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _, limit, wait, _ = _park(tmp_path, workers, reason)
    original = read_actor_source_bytes(tmp_path, "saved-warm", wait["source_ref"])
    selected = _handoff(tmp_path, workers, wait, legacy=legacy, ack=ack)
    if not legacy:
        assert selected == (set() if reason == "owner_pause" else {"saved-warm"})
    task = _stop_boot(queue, workers, selected)
    assert read_actor_source_bytes(tmp_path, "saved-warm", wait["source_ref"]) == original
    current = load_task_result(tmp_path, "saved-warm")
    if reason == "owner_pause" or reason == "sleep" and not ack:
        pause = current["budget_pause"]
        assert pause["state"] == "paused" and pause["exact_continuation"]
        assert not task.get("_owner_wait_resume")
        assert task["_attempt"] == 1
        source = pause["source_ref"]
        if reason == "sleep":
            assert budget_hold_fact(task)["reason"] == "saved_sleep_recovery"
        else:
            assert owner_pause.fence_closed(owner_pause.read_fence(tmp_path, "saved-warm"))
    elif ack:
        assert task["_owner_wait_resume"]["wait_id"] == wait["wait_id"]
        assert budget_hold_fact(task) is None
        source = wait["source_ref"]
    else:
        assert budget_hold_fact(task)["reason"] == "saved_work_hold"
        source = task["_working_recovery"]["source_ref"]
    assert json.loads(read_actor_source_bytes(tmp_path, "saved-warm", source))["messages"] == limit.messages


@pytest.mark.parametrize("snapshot", ["running", "older_grant", "holdless_pause"])
def test_retained_sleep_without_a_grant_still_needs_resume(tmp_path, monkeypatch, snapshot):
    """The conversion committed before the queue saved its hold. Older builds could also save the bare marker."""
    from ouroboros.owner_mailbox import write_owner_message
    from supervisor.sleep_wake import wake_ready_sleepers

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    _, _, _, task = _park(tmp_path, workers, "sleep")
    tid = task["id"]
    row = restart_retention.retain_sleep_checkpoint(tmp_path, tid, 1)
    assert not row.get("grant")
    if snapshot != "running":
        workers.RUNNING.clear()
        workers.PENDING.append(task)
        if snapshot == "older_grant":
            task["_budget_pause_resume"] = {"pause_id": "earlier", "grant_id": "spent",
                                             "pause": {"checkpoint": {"pause_id": "earlier"}}}
        else:
            task["_budget_pause"] = budget_pause.exact_pause_marker(row, default_root=tid)
    assert queue.persist_queue_snapshot(reason="before_restore")
    workers.RUNNING.clear()
    workers.PENDING.clear()
    assert queue.restore_pending_from_snapshot() == 1
    [saved] = workers.PENDING
    assert budget_hold_fact(saved)["reason"] == "saved_sleep_recovery"
    assert write_owner_message(tmp_path, "ready", tid, msg_id="wake")
    if snapshot == "holdless_pause":  # the grant must check the durable row even without the queue's hold
        saved.pop("_budget_pause_hold")
    [wake] = wake_ready_sleepers(queue)
    assert wake["error"] == "sleep_wake_vetoed" and "_budget_pause_resume" not in saved
    assert budget_pause.budget_pause_row(tmp_path, tid)["sleep_ready"]["reason"] == "owner_text"
    assert queue.resume_budget_paused_task(tid)["ok"]
    assert saved["_budget_pause_resume"]["pause_id"] == row["pause_id"]


@pytest.mark.parametrize(("door", "fault"), [
    ("panic_hold", "unreadable"), ("owner_restart_hold", "unreadable"), ("saved_sleep_recovery", "unreadable"),
    ("panic_hold", "new_panic"), ("panic_hold", "missing_grant"), ("panic_hold", "missing_handoff_id"),
])
def test_failed_warm_revocation_keeps_the_stop_beside_the_refusal_after_boot(tmp_path, monkeypatch, door, fault):
    """An unused grant loses its carrier on a failed read. Only a fresh choice can lift the restored stop."""
    from ouroboros.control_actor import mind_control, owner_door
    from ouroboros.work_stop import continuation_refusal, panic_hold_id
    from supervisor.budget_resume import revoke_exact_budget_resume
    from supervisor.events_budget import _root_resume_grants, _root_resume_state
    from tests._work_stop_helpers import live_panic

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    _, _, _, task = _park(tmp_path, workers, "sleep")
    tid = task["id"]
    assert restart_retention.park_saved_running_rows(
        workers.RUNNING, workers.PENDING, (), tmp_path, sleep_hold_reason=door) == [tid]
    [task] = workers.PENDING
    prior, press = copy.deepcopy(budget_hold_fact(task)), panic_hold_id(task)
    with owner_door("api_task_resume"):
        first = queue.resume_budget_paused_task(tid)
    assert first["ok"] and first["released_hold"] == door
    handoff = task["_budget_pause_resume"]

    def unreadable(*_args):
        raise OSError("temporary read failure withdrawing Resume")

    refusal = "pause_record_unreadable_at_revoke"
    with monkeypatch.context() as failure:
        if fault == "missing_handoff_id":
            del handoff["grant_id"]
            refusal = "malformed_resume_identity"
        elif fault == "missing_grant":
            row = budget_pause.budget_pause_row(tmp_path, tid)
            failure.setattr(budget_pause, "budget_pause_row", lambda *_a: {**row, "grant": {}})
            refusal = "malformed_resume_identity"
        else:
            failure.setattr(budget_pause, "budget_pause_row", unreadable)
            if fault == "new_panic":
                live_panic(tmp_path, failure)
        with queue._queue_lock:
            assert not revoke_exact_budget_resume(task, "budget_exhausted_before_dispatch")
    assert "_budget_pause_resume" not in task
    assert budget_pause.budget_pause_row(tmp_path, tid)["state"] == budget_pause.STATE_RESUME_GRANTED
    assert queue.persist_queue_snapshot(reason="withdrawal_failed")
    workers.PENDING.clear()
    assert queue.restore_pending_from_snapshot() == 1
    [saved] = workers.PENDING
    stop, point = budget_hold_fact(saved), continuation_refusal(saved)
    assert point["reason"] == refusal and point["pause_id"] == handoff["pause_id"]
    assert point["grant_id"] == handoff.get("grant_id", "") and saved.get("_budget_pause_resume") is None
    assert stop == budget_hold_fact(task) and (fault == "new_panic" or stop == prior)
    assert load_task_result(tmp_path, tid)["resource_limit"]["held_at"] == stop["held_at"]
    assert not _root_resume_grants(_root_resume_state(queue, tid, tmp_path))[0], "no permission to lend to a child"
    with mind_control("other", "resume"):
        answer = queue.resume_budget_paused_task(tid)
    if press:
        assert answer.get("error") == "panic_requires_owner_resume", answer
        assert budget_pause.budget_pause_row(tmp_path, tid)["grant"]["grant_id"] == first["grant_id"]
        with owner_door("api_task_resume"):
            if fault == "new_panic":
                assert panic_hold_id(saved) not in {"", press}
                stale = queue.resume_budget_paused_task(tid, expected_panic_hold_id=press)
                assert stale["error"] == "panic_selection_changed"
            answer = queue.resume_budget_paused_task(tid, expected_panic_hold_id=panic_hold_id(saved))
    assert answer["ok"] and answer["grant_id"] != first["grant_id"], answer
    assert not budget_hold_fact(saved) and not continuation_refusal(saved)
    assert saved["_budget_pause_resume"]["by"]["actor"] == ("owner" if press else "ouroboros")


def _consume_before_snapshot(root, workers, ctx, limit, monkeypatch):
    """The launch barrier saves the first grant. Its worker runs before the next tick."""
    from supervisor import queue_publication
    from tests._budget_pause_exact_helpers import _idle_worker

    sent = []
    _idle_worker(workers, sent)
    with monkeypatch.context() as tick:
        tick.setattr(queue_publication, "tick_publisher_alive", lambda: True)
        workers.assign_tasks()
    [packet] = sent
    ctx.budget_pause_resume = packet["_budget_pause_resume"]
    saved = budget_pause.load_budget_pause(ctx)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    budget_pause.resume_paused_loop(limit.tools, saved, [], {}, {}, set(), budget_remaining_usd=5.0)
    assert budget_pause.budget_pause_row(root, ctx.task_id)["grant"]["consumed_at"]


def _sleep_again_before_snapshot(root, workers, ctx, limit, monkeypatch):
    """Shutdown converts the next sleep in the store, then loses its queue write."""
    from tests._budget_pause_exact_helpers import _save_warm_sleep

    _consume_before_snapshot(root, workers, ctx, limit, monkeypatch)
    wait = _save_warm_sleep(root, ctx.task_id)
    assert restart_retention.park_saved_running_rows(workers.RUNNING, workers.PENDING, (), root) == [ctx.task_id]
    workers.WORKERS.clear()
    return "sleep-" + wait["wait_id"]


def _resume_after_panic(tmp_path, monkeypatch):
    from ouroboros.control_actor import owner_door
    from ouroboros.work_stop import panic_hold_id

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    ctx, limit, _, task = _park(tmp_path, workers, "sleep")
    tid = task["id"]
    assert restart_retention.park_saved_running_rows(
        workers.RUNNING, workers.PENDING, (), tmp_path, sleep_hold_reason="panic_hold") == [tid]
    spent = panic_hold_id(workers.PENDING[0])
    with owner_door("api_task_resume"):
        assert spent and queue.resume_budget_paused_task(tid, expected_panic_hold_id=spent)["ok"]
    return queue, state, workers, ctx, limit, spent


def _restore_with_failed_read(queue, workers, monkeypatch):
    def unreadable(*_args):
        raise OSError("withdrawal read failed")

    workers.PENDING.clear()
    with monkeypatch.context() as failure:
        failure.setattr(budget_pause, "budget_pause_row", unreadable)
        assert queue.restore_pending_from_snapshot() == 1
    [held] = workers.PENDING
    return held


@pytest.mark.parametrize(("reason", "both", "door"), [
    ("budget", True, ""), ("budget", False, ""), ("authority", False, "owner_restart_hold"),
    ("authority", False, "panic_hold"), ("cold", False, "panic_hold"),
])
def test_failed_withdrawal_of_spent_panic_respects_the_next_exact_pause(tmp_path, monkeypatch, reason, both, door):
    """A snapshot can hold the first handoff alone or beside the next park of the same worker."""
    from ouroboros.control_actor import owner_door
    from ouroboros.work_stop import panic_hold_id
    from supervisor.events_budget import install_exact_budget_pause
    from tests._budget_pause_exact_helpers import _fast_hold, _quiet_external, _supervisor_ctx, cold_park

    queue, state, workers, ctx, limit, spent = _resume_after_panic(tmp_path, monkeypatch)
    tid = ctx.task_id
    _consume_before_snapshot(tmp_path, workers, ctx, limit, monkeypatch)
    if reason == "cold":
        cold_park(tmp_path, monkeypatch, workers, queue, tid)
    else:
        _fast_hold(monkeypatch, budget_pause)
        _quiet_external(monkeypatch, budget_pause)
        rail, scope = ((budget_pause.RAIL_GLOBAL_EXHAUSTED, "global") if reason == "budget"
                       else (budget_pause.RAIL_CONTROL_AUTHORITY, "task"))
        with pytest.raises(budget_pause.BudgetPauseRequested) as parked:
            budget_pause.request_pause(limit, rail=rail, scope=scope, reason_text="second pause")
        budget_pause.end_dispatch_fence(tid)
        if both:
            checkpoint = budget_pause.exact_pause_marker(parked.value.pause)["checkpoint"]
            install_exact_budget_pause(_supervisor_ctx(tmp_path, workers, queue, [], []), tid, checkpoint)
        else:
            workers.RUNNING.clear()  # the store has the source but the park event never arrived
    workers.WORKERS.clear()
    second = budget_pause.budget_pause_row(tmp_path, tid)
    assert second["pause_generation"] == 2 and "grant" not in second
    if both:
        assert workers.PENDING[0]["_budget_pause_resume"]["pause_generation"] == 1
        assert queue.persist_queue_snapshot(reason="paused_again")
    held = _restore_with_failed_read(queue, workers, monkeypatch)
    if both:
        assert held["_budget_pause"]["checkpoint"]["pause_id"] == second["pause_id"]
    else:
        assert panic_hold_id(held) == spent
    if door:
        assert restart_retention.retained_pending(held, sleep_hold_reason=door)
    fresh = panic_hold_id(held) if door == "panic_hold" else ""
    if door == "panic_hold":
        assert fresh and fresh != spent
    with owner_door("api_task_resume"):
        stale = queue.resume_budget_paused_task(tid, expected_panic_hold_id=spent)
        assert stale.get("error") == "panic_selection_changed", stale
        if reason == "budget":
            with monkeypatch.context() as empty:
                empty.setattr(state, "budget_remaining", lambda *_a, **_k: 0.0)
                empty.setattr("ouroboros.usage_admission.global_limit_refusals",
                              lambda works, **_k: dict.fromkeys(works, True))
                assert queue.resume_budget_paused_task(tid)["error"] == "budget_still_exhausted"
            assert budget_hold_fact(held) is None
        assert "grant" not in budget_pause.budget_pause_row(tmp_path, tid)
        answer = queue.resume_budget_paused_task(tid, expected_panic_hold_id=fresh)
    assert answer["ok"] and answer.get("released_hold", "") == door, answer
    assert held["_budget_pause_resume"]["pause_id"] == second["pause_id"]


@pytest.mark.parametrize("door", ["saved_sleep_recovery", "owner_restart_hold", "panic_hold"])
def test_spent_panic_cannot_select_a_later_sleep_before_its_first_grant(tmp_path, monkeypatch, door):
    """A source read can fail after Resume discovers the newer pause. Retry must still answer its own stop."""
    from ouroboros import artifacts
    from ouroboros.control_actor import owner_door
    from ouroboros.work_stop import panic_hold_id

    queue, _, workers, ctx, limit, spent = _resume_after_panic(tmp_path, monkeypatch)
    tid = ctx.task_id
    pause_id = _sleep_again_before_snapshot(tmp_path, workers, ctx, limit, monkeypatch)
    second = budget_pause.budget_pause_row(tmp_path, tid)
    assert second["pause_id"] == pause_id and "grant" not in second

    held = _restore_with_failed_read(queue, workers, monkeypatch)
    assert panic_hold_id(held) == spent
    assert restart_retention.retained_pending(held, sleep_hold_reason=door)
    fresh = panic_hold_id(held) if door == "panic_hold" else ""
    assert fresh != spent

    read = artifacts.read_actor_source_bytes
    reads = []

    def busy(root, task_id, ref, *args, **kwargs):
        if ref == second["source_ref"]:
            reads.append(queue._queue_lock._is_owned())
            raise OSError("checkpoint busy")
        return read(root, task_id, ref, *args, **kwargs)

    with owner_door("api_task_resume"):
        if door == "saved_sleep_recovery":
            for unknown in (None, {}, {**second, "grant": None}, {**second, "pause_generation": 1},
                            {**second, "task_attempt": 2}, {**second, "source_ref": None}):
                with monkeypatch.context() as failure:
                    failure.setattr(budget_pause, "budget_pause_row", lambda *_: unknown)
                    refused = queue.resume_budget_paused_task(tid, expected_panic_hold_id=spent)
                assert refused["error"] == "selection_authority_unavailable"
                assert panic_hold_id(held) == spent and held["_budget_pause"]["checkpoint"]["pause_id"] != pause_id
        with monkeypatch.context() as failure:
            failure.setattr(artifacts, "read_actor_source_bytes", busy)
            if not fresh:
                assert queue.resume_budget_paused_task(tid)["error"] == "selection_authority_changed"
            answer = queue.resume_budget_paused_task(tid)
            assert (answer["error"], answer["action"]) == ("pause_source_unreadable", "retry_or_cancel")
        assert reads == [False] and held["_budget_pause"]["checkpoint"]["pause_id"] == pause_id
        assert "provisional_hold_id" not in held["_budget_pause"]
        stale = queue.resume_budget_paused_task(tid, expected_panic_hold_id=spent)
        assert stale.get("error") == "panic_selection_changed", stale
        with monkeypatch.context() as failure:
            failure.setattr(queue, "publish_queue_snapshot", lambda **_kw: False)
            refused = queue.resume_budget_paused_task(tid, expected_panic_hold_id=fresh)
            assert refused["error"] == "snapshot_not_persisted"
        assert "grant" not in budget_pause.budget_pause_row(tmp_path, tid)
        assert panic_hold_id(held) == fresh and "_budget_pause_resume" not in held
        answer = queue.resume_budget_paused_task(tid, expected_panic_hold_id=fresh)
        assert answer["ok"] and answer["released_hold"] == door
        assert held["_budget_pause_resume"]["pause_id"] == pause_id


@pytest.mark.parametrize(("first_stop", "failed_read"), [
    ("saved_sleep_recovery", "none"), ("saved_sleep_recovery", "before_revocation"),
    ("saved_sleep_recovery", "another_boot"), ("saved_sleep_recovery", "new_panic"),
    ("saved_sleep_recovery", "after_revocation"), ("owner_restart_hold", "before_revocation"),
    ("owner_restart_hold", "after_revocation"), ("owner_restart_hold", "another_boot"),
    ("owner_restart_hold", "new_panic"), ("panic_hold", "before_revocation"),
    ("panic_hold", "after_revocation"), ("panic_hold", "another_boot"), ("panic_hold", "new_panic"),
    ("panic_hold", "owner_first"), ("owner_restart_hold", "unnamed_press"),
    ("owner_restart_hold", "next_sleep"), ("panic_hold", "next_sleep"), ("panic_hold", "next_sleep_panic"),
    ("saved_sleep_recovery", "next_sleep_ordinary"), ("owner_restart_hold", "next_sleep_ordinary"),
    ("panic_hold", "next_sleep_ordinary"),
    ("panic_hold", "next_sleep_restart"), ("panic_hold", "next_sleep_ordinary_panic"),
    ("panic_hold", "next_sleep_ordinary_restart"), ("saved_sleep_recovery", "next_sleep_ordinary_restart"),
    ("saved_sleep_recovery", "legacy_restart"), ("saved_sleep_recovery", "legacy_panic"),
])
def test_a_later_warm_grant_owns_its_stop_if_the_saved_queue_still_names_the_first(
        tmp_path, monkeypatch, first_stop, failed_read):
    """Boot can see the first handoff beside a later grant, even for a different sleep.
    Only the current stop can be selected, including a new stop after the failed withdrawal."""
    from ouroboros import installation_stop
    from ouroboros.control_actor import mind_control, owner_door
    from ouroboros.queue_observation import load_queue_document
    from ouroboros.work_stop import panic_hold_id

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    ctx, limit, _, task = _park(tmp_path, workers, "sleep")
    tid = task["id"]
    assert restart_retention.park_saved_running_rows(
        workers.RUNNING, workers.PENDING, (), tmp_path, sleep_hold_reason=first_stop) == [tid]
    first_press = panic_hold_id(workers.PENDING[0])
    with owner_door("api_task_resume"), monkeypatch.context() as version:
        if failed_read.startswith("legacy_"):
            # Before the queue kept a rollback neither the stored grant nor its handoff named the stop.
            write = budget_pause.set_budget_pause

            def older_grant(root, task_id, row, **kwargs):
                row["grant"].pop("released_hold")
                return write(root, task_id, row, **kwargs)

            version.setattr(budget_pause, "set_budget_pause", older_grant)
        first = queue.resume_budget_paused_task(tid)
    assert first["ok"] and first["released_hold"] == first_stop
    handoff = workers.PENDING[0]["_budget_pause_resume"]
    pause_id = handoff["pause_id"]
    if failed_read.startswith("next_sleep"):
        pause_id = _sleep_again_before_snapshot(tmp_path, workers, ctx, limit, monkeypatch)
        assert pause_id != handoff["pause_id"]
    elif failed_read.startswith("legacy_"):
        assert "released_hold" not in handoff

    def unreadable(*_args):
        raise OSError("temporary read failure")

    class Interrupted(Exception):
        pass

    def interrupt(reason):
        assert reason == "budget_exact_resume_granted"
        raise Interrupted

    workers.PENDING.clear()
    second_stop = "panic_hold"
    if failed_read.startswith("next_sleep_ordinary"):
        second_stop = "saved_sleep_recovery"
    elif failed_read == "next_sleep_restart":
        second_stop = "owner_restart_hold"
    with monkeypatch.context() as failure:
        if second_stop == "panic_hold":
            failure.setattr(installation_stop, "panic_input", unreadable)
        failure.setattr(queue, "publish_queue_snapshot", lambda **_kw: False)
        assert queue.restore_pending_from_snapshot(waiting=lambda code, _: code == "read") == 1
    [held] = workers.PENDING
    if second_stop == "owner_restart_hold":
        assert restart_retention.retained_pending(held, sleep_hold_reason=second_stop)
    assert budget_hold_fact(held)["reason"] == second_stop
    press = panic_hold_id(held)
    if second_stop == "panic_hold":
        assert press not in {"", first_press} and not installation_stop.installation_panic(tmp_path)
    with monkeypatch.context() as failure, owner_door("api_task_resume"):
        failure.setattr(queue, "publish_queue_snapshot", interrupt)
        with pytest.raises(Interrupted):
            queue.resume_budget_paused_task(tid)
    second = budget_pause.budget_pause_row(tmp_path, tid)
    assert second["grant"]["grant_id"] != first["grant_id"] and second["state"] == "resume_granted"
    assert second["pause_id"] == pause_id
    [pending] = load_queue_document(tmp_path)["pending"]
    queued = pending["task"]["_budget_pause_resume"]
    assert (queued["grant_id"], queued["pause_id"]) == (first["grant_id"], handoff["pause_id"])
    workers.PENDING.clear()
    if failed_read == "after_revocation":
        with monkeypatch.context() as failure:
            failure.setattr(queue, "publish_queue_snapshot", lambda **_kw: False)
            assert queue.restore_pending_from_snapshot() == 1
        assert budget_pause.budget_pause_row(tmp_path, tid)["grant"]["revoked_at"]
        workers.PENDING.clear()
    with monkeypatch.context() as failure:
        if failed_read != "none":
            failure.setattr(budget_pause, "budget_pause_row", unreadable)
        assert queue.restore_pending_from_snapshot() == 1
    [restored] = workers.PENDING
    if failed_read == "none":
        assert panic_hold_id(restored) == press
    stale = {first_press} - {""}
    restart = failed_read == "next_sleep_ordinary_restart"
    if restart or failed_read.endswith("_panic") or failed_read in {"another_boot", "legacy_restart"}:
        if first_stop == "saved_sleep_recovery" or restart:
            assert restart_retention.retained_pending(restored, sleep_hold_reason="owner_restart_hold")
            assert budget_hold_fact(restored)["reason"] == ("panic_hold" if first_press else "owner_restart_hold")
        if failed_read.endswith("_panic"):
            from tests._work_stop_helpers import live_panic

            with monkeypatch.context() as live:
                live_panic(tmp_path, live)
                door = restart_retention.saved_sleep_hold_reason(tmp_path)
                assert restart_retention.retained_pending(restored, sleep_hold_reason=door)
            if press:
                stale.add(press)
            press = panic_hold_id(restored)
            assert press and press not in stale
        assert queue.persist_queue_snapshot(reason="saved_withdrawal")
        workers.PENDING.clear()
        assert queue.restore_pending_from_snapshot() == 1
        [restored] = workers.PENDING
    if failed_read == "unnamed_press" or (failed_read == "next_sleep_ordinary" and not first_press):
        with owner_door("api_task_resume"):
            assert queue.resume_budget_paused_task(tid)["error"] == "selection_authority_changed"
    elif press and failed_read != "owner_first":
        with mind_control("other", "resume"):
            answer = queue.resume_budget_paused_task(tid)
            assert answer.get("error") == "panic_requires_owner_resume", answer
    with owner_door("api_task_resume"):
        prior = budget_pause.budget_pause_row(tmp_path, tid)["grant"]
        for old in sorted(stale):
            refused = queue.resume_budget_paused_task(tid, expected_panic_hold_id=old)
            assert refused.get("error") == "panic_selection_changed", refused
            assert budget_pause.budget_pause_row(tmp_path, tid)["grant"] == prior
        assert panic_hold_id(restored) == press and restored.get("_budget_pause_resume") is None
        answer = queue.resume_budget_paused_task(tid, expected_panic_hold_id=press)
        assert answer["ok"] and answer["released_hold"] == (
            "panic_hold" if press else "owner_restart_hold" if restart else second_stop)
    assert not {"provisional_hold_id", "provisional_grant"} & restored["_budget_pause_resume"]["pause"].keys()
    assert restored["_budget_pause_resume"]["pause_id"] == pause_id


def test_panic_at_update_abort_holds_an_already_retained_sleep(tmp_path, monkeypatch):
    from tests._work_stop_helpers import live_panic

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _, _, _, task = _park(tmp_path, workers, "sleep")
    monkeypatch.setattr(restart_retention, "_update_returns", {})
    dead = SimpleNamespace(proc=SimpleNamespace(is_alive=lambda: False))
    captured = restart_retention.capture_update_returns(tmp_path, workers.RUNNING, {0: dead}, return_ids=workers.RUNNING)
    captured["quiesced"] = True
    workers.RUNNING[task["id"]][restart_retention.RETAINED_FOR_BOOT] = True
    restart_retention.retain_sleep_checkpoint(tmp_path, task["id"], 1)
    live_panic(tmp_path, monkeypatch)
    with queue._queue_lock:
        assert restart_retention.recover_aborted_update(tmp_path, workers.RUNNING, workers.PENDING)
    [saved] = workers.PENDING
    assert budget_hold_fact(saved)["reason"] == "panic_hold"


@pytest.mark.parametrize("project_hold", [False, True])
def test_legacy_pause_under_project_hold_is_not_cancelled(tmp_path, monkeypatch, project_hold):
    from supervisor.task_admission import revalidate_project_holds
    from ouroboros.cancel_intents import has_active_intent

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _, _, wait, task = _park(tmp_path, workers, "owner_pause")
    if project_hold:
        task["_project_admission_restore_hold"] = {"reason": "project_routing_fence_lookup_failed"}
    selected = _handoff(tmp_path, workers, wait, legacy=True)
    restored = _stop_boot(queue, workers, selected)
    revalidate_project_holds()
    assert restored["_budget_pause"]["exact_continuation"]
    assert not has_active_intent(tmp_path, "saved-warm", strict=True)


@pytest.mark.parametrize("prior_pause", [False, True])
def test_direct_warm_owner_pause_retains_current_attempt(tmp_path, monkeypatch, prior_pause):
    from ouroboros.cancel_intents import has_active_intent

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _, limit, wait, _ = _park(tmp_path, workers, "owner_pause", direct=True, attempt=2)
    if prior_pause:
        write_task_result(tmp_path, "saved-warm", STATUS_RUNNING, budget_pause={
            "state": "resumed", "task_attempt": 1, "is_direct_chat": True,
            "source_ref": wait["source_ref"], "pause_id": "old-consumed"})
    workers.RUNNING.clear()
    monkeypatch.setattr(queue, "PRIOR_DIRECT_ROOTS", {"task_ids": ["saved-warm"]})
    queue.persist_queue_snapshot(reason="before-crash")
    queue.restore_pending_from_snapshot()
    task = next(row for row in workers.PENDING if row["id"] == "saved-warm")
    pause = load_task_result(tmp_path, "saved-warm")["budget_pause"]
    assert task["_attempt"] == pause["task_attempt"] == 2
    assert pause["rail"] == "owner_pause" and pause["state"] == "paused"
    assert json.loads(read_actor_source_bytes(tmp_path, "saved-warm", pause["source_ref"]))["messages"] == limit.messages
    assert not has_active_intent(tmp_path, "saved-warm", strict=True)


@pytest.mark.parametrize("reason", ["owner_pause", "sleep"])
def test_retained_warm_pause_resumes_without_replaying_effects(tmp_path, monkeypatch, reason):
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    ctx, limit, wait, _ = _park(tmp_path, workers, reason)
    selected = _handoff(tmp_path, workers, wait, legacy=True)
    task = _stop_boot(queue, workers, selected)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    before_group = load_task_result(tmp_path, "saved-warm")["billing_group"]
    outcome = queue.resume_budget_paused_task("saved-warm")
    assert outcome["ok"], outcome
    ctx.budget_pause_resume = task["_budget_pause_resume"]
    saved = budget_pause.load_budget_pause(ctx)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    messages, trace, usage, seen = [], {}, {}, set()
    model, effort, _, mode, round_idx, _ = budget_pause.resume_paused_loop(
        SimpleNamespace(_ctx=ctx), saved, messages, trace, usage, seen, budget_remaining_usd=5.0)
    assert (model, effort, mode, round_idx) == ("m", "high", "max", 4)
    assert messages[:len(limit.messages)] == limit.messages
    unknown = [m for m in messages if m.get("tool_call_id") == "call_b" and m.get("role") == "tool"]
    assert len(unknown) == 1 and "UNKNOWN" in unknown[0]["content"]
    assert usage["cost"] == 1.25 and "seen-owner" in seen
    assert load_task_result(tmp_path, "saved-warm")["billing_group"] == before_group
    assert budget_pause.budget_pause_row(tmp_path, "saved-warm")["grant"]["consumed_at"]
    with pytest.raises(ValueError):
        budget_pause.load_budget_pause(ctx, task["_budget_pause_resume"])


WORDS = "Compare the two trail maps"
FORWARD = f"[Forwarded; its text is the next line]\n{WORDS}"


def _opened_row(root, opening):
    """The queue's row of a root opened so, or of a helper, before its worker starts: what only that worker prepares is
    absent."""
    from ouroboros.consciousness_authority import apply_consciousness_authority
    from ouroboros.contracts.task_contract import attach_task_contract
    from supervisor.continuation_admission import _successor_drive_fields
    from supervisor.worker_chat_lane import _seed_task

    row = {"id": "saved-warm", "type": "task", "chat_id": 0, "root_task_id": "saved-warm", "text": WORDS}
    opened = {"origin_message_ref": {"chat_id": 0, "client_message_id": "original"}, "origin_message_text": WORDS}
    if opening == "answer_with_a_file":  # a chat turn: its worker stages the file and writes the answered card's frame
        (root / "map.txt").write_text("north trail", encoding="utf-8")
        return {**_seed_task(0, WORDS, None, None, {
            "late_answer": {"task_id": "asker", "quiz_id": "trail"},
            "chat_attachment_uploads": [{"path": str(root / "map.txt"), "label": "map.txt", "mime": "text/plain"}]}),
            "id": "saved-warm", "root_task_id": "saved-warm", "_conversation_prepare": {"quiet": False}}
    if opening == "forwarded":
        opened["origin_message_snapshot"] = {"input": {"source": "owner_forward", "content": FORWARD}}
    elif opening == "continued_on_its_own_drive":
        write_task_result(root, "earlier-work", "completed", chat_id=0, result="the north trail is shorter")
        row.update(_successor_drive_fields(SimpleNamespace(DRIVE_ROOT=root), {
            "memory_mode": "empty", "successor_task_id": "saved-warm"}), predecessor_authority_source={
            "kind": "task_result", "task_id": "earlier-work", "tool": "get_task_result",
            "arguments": {"task_id": "earlier-work", "include_authority": True}})
        type(root)(row["drive_root"]).mkdir(parents=True)
    elif opening == "helper":
        from ouroboros.headless import prepare_task_drive
        from supervisor.task_dispatch import build_scheduled_task_payload
        from supervisor.worker_assignment import _mirror_assigned_running_status

        row = build_scheduled_task_payload({
            "tid": "saved-warm", "parent_id": "asker", "root_task_id": "asker", "delegation_role": "subagent",
            "depth": 1, "text": WORDS, "desc": WORDS, "memory_mode": "empty", "budget_drive_root": str(root),
            "drive_root": str(prepare_task_drive(root, "saved-warm", "empty")), "configured_subagent": {
                "schema": 1, "selected_subagent_id": "scout", "config_fingerprint": "c" * 64,
                "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-sol"}},
            "task_contract": {"delegation_budget": {"depth_provenance": {"attempted_depth": 1, "permitted_depth": 4}}}})
        _mirror_assigned_running_status(row)  # its dispatch writes the depth it reached into the contract
        assert row["task_contract"]["delegation_budget"]["depth_provenance"]["achieved_depth"] == 1
        return attach_task_contract({**row, "_attempt": 1})
    elif opening == "own_initiative":
        opened = {"initiator": "consciousness", "consciousness_autonomy": "act"}
    elif opening == "folder_in_metadata":
        (root / "folder").mkdir()
        opened.update(workspace_root=str(root / "folder"), workspace_mode="external",
                      task_constraint={"mode": "local_readonly_subagent"})
    return attach_task_contract(apply_consciousness_authority({**row, "_attempt": 1, "metadata": opened}))


def _worker_context(root, row, monkeypatch):
    """The context a worker builds from its own copy of the queue's row."""
    from ouroboros.agent import Env, OuroborosAgent
    from supervisor.worker_chat_lane import prepare_conversation_task

    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr("ouroboros.agent.build_llm_messages", lambda **_kw: ([], {}))
    row = copy.deepcopy(row)
    if row.get("_conversation_prepare"):
        prepare_conversation_task(SimpleNamespace(), row, root)
    drive = type(root)(row.get("drive_root") or root)
    worker = OuroborosAgent(Env(repo_dir=root, drive_root=drive, budget_drive_root=root))
    return worker._prepare_task_context(row)[0]


@pytest.mark.parametrize("opening", ["typed", "forwarded", "answer_with_a_file", "continued_on_its_own_drive",
                                     "own_initiative", "folder_in_metadata", "helper"])
def test_explicit_resume_returns_a_saved_sleep_to_its_own_sessions_question_once(tmp_path, monkeypatch, opening):
    """A session asked its author while a stop ended the author's worker. The binding taken from that worker's real
    context proves the session against the queue's own row, so one Resume lets the author read the question it has not
    seen, and its next sessions keep that authority. A reviewer's question beside it stays with its controller, and
    the engine is asked nothing."""
    from ouroboros import server_maintenance, sleep_custody
    from ouroboros.contracts.task_contract import attach_task_contract
    from ouroboros.delegate_collection import BodyRuntime
    from ouroboros.delegate_custody_current import run
    from ouroboros.gateways import claudexor
    from ouroboros.subagent_work_order import start_binding_fingerprints
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests._run_wait_shared import held_run

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    admitted, direct = _opened_row(tmp_path, opening), opening == "answer_with_a_file"
    author = _worker_context(tmp_path, admitted, monkeypatch)
    alone = attach_task_contract(copy.deepcopy(admitted))["task_contract"]
    assert (alone == author.task_contract) is (opening in {"typed", "own_initiative", "folder_in_metadata", "helper"})
    order, authority = start_binding_fingerprints(author, "the order")
    ctx, limit, _wait, task = _park(tmp_path, workers, "sleep", answered=True, direct=direct)
    task.update(admitted)
    if direct:  # a chat turn's row names no attempt, and its worker records its first one as 0
        assert "_attempt" not in admitted
        write_task_result(tmp_path, "saved-warm", STATUS_RUNNING, task_attempt=0)
    held_run(tmp_path, "own-session", "saved-warm", asks="own-question", access="workspace_write",
             selected_subagent_id="writer", config_fingerprint="c" * 64, work_order_fingerprint=order,
             authority_fingerprint=authority)
    held_run(tmp_path, "panel-run", "saved-warm", asks="panel-question", source="review_substrate",
             authority_source="readonly")
    saved = _stop_boot(queue, workers, set())
    assert budget_hold_fact(saved)["reason"] == "saved_sleep_recovery"

    # The body's own check and record of the runs it answers for, without its threads.
    body = SimpleNamespace(root=tmp_path, active=True, lock=threading.Lock(), changed=threading.Event(),
                           requested=set())
    body.ensure_runs = lambda pairs, *, task_id="": BodyRuntime.ensure_runs(body, pairs, task_id=task_id)
    monkeypatch.setattr(sleep_custody, "_runtime", lambda _root: body)
    monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda *_a, **_k: pytest.fail("a return asks no engine"))
    assert not any(woken["ok"] for woken in wake_ready_sleepers(queue)) and not body.requested
    if opening in {"continued_on_its_own_drive", "helper"}:
        # Queue restore precedes boot's check for an ending on the old worker's own drive.
        refused = queue.resume_budget_paused_task("saved-warm")
        assert refused["ok"] is False and refused["error"] == "saved_work_unverified", refused
        returns = server_maintenance._hold_split_returns(tmp_path)
        report = {"recovered": [], "unresolved": [], "errors": []}
        server_maintenance._check_split_returns(
            tmp_path, returns, report, live=server_maintenance._startup_live_task_ids(tmp_path))
        assert not any(report.values()) and not body.requested, report
    returned = queue.resume_budget_paused_task("saved-warm")
    assert returned["ok"] and body.requested == {"own-session"}, returned
    if opening == "continued_on_its_own_drive":  # what its first start read there is not read anew
        write_task_result(tmp_path, "earlier-work", "completed", result="corrected later: the south trail is shorter")
    assert start_binding_fingerprints(_worker_context(tmp_path, saved, monkeypatch), "the order") == (order, authority)
    ctx.budget_pause_resume = saved["_budget_pause_resume"]
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    messages = []
    budget_pause.resume_paused_loop(SimpleNamespace(_ctx=ctx), budget_pause.load_budget_pause(ctx), messages, {}, {},
                                    set(), budget_remaining_usd=5.0)
    assert messages[:len(limit.messages)] == limit.messages
    told = [str(message["content"]) for message in messages[len(limit.messages):]]
    assert sum("own-question" in text for text in told) == 1 and "panel-question" not in "".join(told), told
    assert any("own-session" in text and "own-question" not in text for text in told), "the session it got back"
    assert ctx._sleep_interaction_seen == {"own-session": ["own-question"]}
    assert not run(tmp_path, "own-session").settled
    with pytest.raises(ValueError):
        budget_pause.load_budget_pause(ctx, saved["_budget_pause_resume"])


@pytest.mark.parametrize(("reason", "ack"), [("owner_pause", False), ("sleep", True)])
def test_a_resumed_owner_pause_returns_at_the_next_stop_from_its_newer_work(tmp_path, monkeypatch, ack, reason):
    """19.10.2026: an owner Pause landed while the task's own review ran, the update's stop
    retained that warm wait into an exact pause, and Resume continued the SAME attempt. The
    next update's stop promised to return the task, but restore read the old ``retained``
    wait as a live park, refused the newer working state and cancelled the task. The Resume
    ended that park: the task returns under its own id from the work it did after it."""
    from ouroboros import working_checkpoint
    from ouroboros.cancel_intents import has_active_intent
    from tests.test_restart_retention import _supervisor_rows

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    ctx, limit, wait, _ = _park(tmp_path, workers, reason)
    task = _stop_boot(queue, workers, _handoff(tmp_path, workers, wait, legacy=True))
    assert load_task_result(tmp_path, "saved-warm")["owner_wait"]["state"] == "retained"
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    assert queue.resume_budget_paused_task("saved-warm")["ok"]
    ctx.budget_pause_resume = task["_budget_pause_resume"]
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    messages, trace, usage, seen = [], {}, {}, set()
    budget_pause.resume_paused_loop(SimpleNamespace(_ctx=ctx), budget_pause.load_budget_pause(ctx),
                                    messages, trace, usage, seen, budget_remaining_usd=5.0)
    assert budget_pause.budget_pause_row(tmp_path, "saved-warm")["state"] == budget_pause.STATE_RESUMED
    # The dispatched attempt works on and saves its newer state; then the next update stops it.
    workers.PENDING.remove(task)
    workers.RUNNING["saved-warm"] = {"task": task, "worker_id": 0, "attempt": 1}
    limit.messages = messages + [{"role": "user", "content": "[owner] work after the Resume"}]
    working_checkpoint.save_round(limit, "ready")
    returns = restart_retention.prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING,
                                                        transaction_id="restart-twice")
    assert returns == {"saved-warm"}
    if ack:
        transaction = delegate_recovery._read_restart_transaction(tmp_path, "restart-twice")
        delegate_recovery._write_restart_transaction(tmp_path, {
            **transaction, "status": "normal_exit_acknowledged", "exit_code": 42})
    returned = _stop_boot(queue, workers, set())
    assert not has_active_intent(tmp_path, "saved-warm", strict=True)
    assert load_task_result(tmp_path, "saved-warm")["status"] == STATUS_SCHEDULED, "queued again, not cancelled"
    assert returned["_attempt"] == 2
    source = returned["_working_recovery"]
    assert source["source_kind"] == working_checkpoint.SOURCE_WORKING
    frozen = json.loads(read_actor_source_bytes(tmp_path, "saved-warm", source["source_ref"]))
    assert frozen["messages"][-1]["content"] == "[owner] work after the Resume"
    hold = budget_hold_fact(returned)
    assert hold is None if ack else hold["reason"] == "saved_work_hold"
    assert not [row for row in _supervisor_rows(tmp_path) if row.get("type") == "restart_return_refused"]


def test_a_promised_return_that_cannot_come_back_says_why(tmp_path, monkeypatch):
    """The other direction: a returned id with nothing saved keeps the ordinary interrupted
    path, and the refusal is a typed supervisor fact, not silence."""
    from tests.test_restart_retention import _supervisor_rows

    _install_queue(tmp_path, monkeypatch)
    write_task_result(tmp_path, "nothing-saved", STATUS_RUNNING, chat_id=0)
    row = {"task": {"id": "nothing-saved", "type": "task", "chat_id": 0, "_attempt": 1}, "attempt": 1}
    assert restart_retention.recover_saved_running(
        [row], tmp_path, transaction={"return_ids": ["nothing-saved"]}, cause="app_stop") == []
    [refused] = [r for r in _supervisor_rows(tmp_path) if r.get("type") == "restart_return_refused"]
    assert refused["refused"] == {"nothing-saved": "no_usable_recovery_source"} and refused["cause"] == "app_stop"
    assert restart_retention.recover_saved_running([row], tmp_path, transaction={}, cause="app_stop") == []
    assert len([r for r in _supervisor_rows(tmp_path) if r.get("type") == "restart_return_refused"]) == 1, \
        "a row nothing promised to return is the ordinary path, not a refusal"
    # A promised return whose final answer the host already holds is not lost work: the fact says so.
    from supervisor import terminal_delivery as td

    write_task_result(tmp_path, "answered", STATUS_RUNNING, chat_id=1)
    text = "the authored answer"
    assert td.register_pending_delivery(tmp_path, {
        "type": "send_message", "task_id": "answered", "chat_id": 1, "text": text,
        "delivery_id": td.delivery_id_for("answered", text), "terminal_origin": "model_final"})
    answered = {"task": {"id": "answered", "type": "task", "chat_id": 1, "_attempt": 1}, "attempt": 1}
    assert restart_retention.recover_saved_running(
        [answered], tmp_path, transaction={"return_ids": ["answered"]}, cause="app_stop") == []
    refusals = lambda: [r["refused"] for r in _supervisor_rows(tmp_path) if r.get("type") == "restart_return_refused"]  # noqa: E731
    assert refusals()[-1] == {"answered": "answer_owed"}
    # An unreadable registry is said as that, never as a held answer.
    (tmp_path / "state" / "terminal_deliveries.json").write_text("{bad json", encoding="utf-8")
    assert restart_retention.recover_saved_running(
        [answered], tmp_path, transaction={"return_ids": ["answered"]}, cause="app_stop") == []
    assert refusals()[-1] == {"answered": "answer_unreadable"}


@pytest.mark.parametrize("reason", ["orphaned_running_after_worker_restart", "interrupted_retry_lost"])
def test_historical_orphan_continue_uses_known_cause_and_keeps_vetoes(tmp_path, monkeypatch, reason):
    from ouroboros.owner_continue import continuation_eligibility
    from supervisor.continuation_admission import admit_continuation
    from tests.test_owner_continue import _interrupted, NONCE

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, reason_code=reason)
    assert continuation_eligibility(load_task_result(tmp_path, "pred-1"), "pred-1")["cause"] == reason
    result = admit_continuation("pred-1", action_nonce=NONCE)
    assert result["ok"], result
    assert admit_continuation("pred-1", action_nonce=NONCE)["successor_task_id"] == result["successor_task_id"]
    assert len(workers.PENDING) == 1
    original = load_task_result(tmp_path, "pred-1")
    for source in ("owner", "panic"):
        blocked = continuation_eligibility({**original, "cancel_origin": {"source": source}}, "pred-1")
        assert not blocked["eligible"] and blocked["refusal"] == "stopped_by_owner"
    assert not continuation_eligibility({**original, "deadline_at": "2000-01-01T00:00:00Z"}, "pred-1")["eligible"]


@pytest.mark.parametrize("door", ["planned", "update", "manual"])
@pytest.mark.parametrize("reason", ["owner_pause", "sleep"])
@pytest.mark.parametrize("ack", [False, True])
def test_real_stop_door_selection_and_boot(tmp_path, monkeypatch, door, reason, ack):
    import threading
    import server
    from ouroboros import server_restart
    from ouroboros.delegate_restart_records import active_path
    from ouroboros.gateway import control
    from supervisor import git_ops

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _park(tmp_path, workers, reason)
    monkeypatch.setattr(workers, "direct_chat_turns", lambda: [])
    monkeypatch.setattr(server_restart, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server_restart, "_LAST_RETURN_TX", {"id": ""})
    monkeypatch.setattr(server_restart, "_OWNER_STOP_BEGAN", threading.Event())
    monkeypatch.setattr(server_restart, "_owner_restart_requested", threading.Event())
    monkeypatch.setattr(server_restart, "_LAST_RETURNING", set())
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING=workers.RUNNING, PENDING=workers.PENDING,
                          kill_workers=workers.kill_workers, load_state=lambda: {},
                          update_state=lambda mutate: mutate({}), safe_restart=lambda **_k: (True, ""),
                          persist_queue_snapshot=queue.persist_queue_snapshot)
    if door == "planned":
        monkeypatch.setattr(server, "_safe_restart_serialized", lambda *_a, **_k: (True, ""))
        monkeypatch.setattr(server, "_request_restart_exit", lambda: None)
        monkeypatch.setattr(server, "_planned_delegate_restart_transaction_id", "")
        server._perform_supervisor_restart(ctx)
    elif door == "update":
        monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path)
        monkeypatch.setattr(restart_retention, "_update_returns", {})
        monkeypatch.setattr(workers, "close_repo_writer_admission", lambda *_a: None)
        monkeypatch.setattr(workers, "drain_repo_writers", lambda: [])
        monkeypatch.setattr(workers, "open_repo_writer_admission", lambda: None)
        monkeypatch.setattr("ouroboros.tools.services.kill_all_services", lambda *_a, **_k: [])
        monkeypatch.setattr("ouroboros.process_custody.quiesce_custodied_services", lambda *_a: (True, []))
        assert control._quiesce_repo_writers("managed_update") == []
    else:
        transaction = delegate_recovery.prepare_owner_restart(tmp_path)
        server_restart._LAST_RETURN_TX["id"] = transaction["transaction_id"]
        monkeypatch.setattr(server_restart, "_stop_owned_daemon", lambda *_a: None)
        monkeypatch.setattr("ouroboros.delegate_custody.reconcile_orphaned_runs", lambda *_a, **_k: None)
        monkeypatch.setattr("ouroboros.owned_shutdown.stop_owned_work", lambda *_a: None)
        server_restart._stop_owned_work(ctx)
    active = json.loads(active_path(tmp_path).read_text())
    tx = delegate_recovery._read_restart_transaction(tmp_path, active["transaction_id"])
    if ack:
        assert delegate_recovery.acknowledge_observed_restart_exit(tmp_path,
            supervisor_pid=tx["supervisor_pid"], exit_code=42)
    workers.PENDING.clear()
    workers.RUNNING.clear()
    monkeypatch.setattr(server_restart, "_OWNER_STOP_BEGAN", threading.Event())
    monkeypatch.setattr(delegate_recovery, "_PROCESS_GENERATION", "next-boot")
    queue.restore_pending_from_snapshot()
    [task] = workers.PENDING
    assert task["id"] == "saved-warm"
    if reason == "sleep" and ack and door != "manual":
        assert task["_owner_wait_resume"]["reason"] == "sleep" and budget_hold_fact(task) is None
        assert door == "update" or not restart_returns.awaited_update(task), "an ordinary Restart owes no word"
    else:
        assert task["_budget_pause"]["exact_continuation"]
        if reason == "sleep":
            assert budget_hold_fact(task)
        else:
            assert owner_pause.fence_closed(owner_pause.read_fence(tmp_path, "saved-warm"))


def test_first_resumed_model_boundary_sees_tool_results_unknown_and_review_custody(tmp_path, monkeypatch):
    import copy
    from ouroboros import loop, agent
    from tests.test_working_checkpoint import _registry
    from tests.test_loop_transport_wait import _loop_kwargs

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _, limit, wait, _ = _park(tmp_path, workers, "owner_pause")
    selected = _handoff(tmp_path, workers, wait, legacy=True)
    task = _stop_boot(queue, workers, selected)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    assert queue.resume_budget_paused_task("saved-warm")["ok"]
    registry = _registry(tmp_path, monkeypatch, "saved-warm", 1)
    registry._ctx.model_wait_context = None
    agent._restore_saved_clocks(registry._ctx, task)
    observed = []

    class ModelBoundary(BaseException):
        pass

    def first_model(ctx, *_a, **_k):
        observed.append(copy.deepcopy(ctx.messages))
        raise ModelBoundary()

    monkeypatch.setattr(loop, "_dispatch_round_model", first_model)
    monkeypatch.setattr(registry, "execute_result", lambda *_a, **_k: pytest.fail("old tool replayed"))
    args = _loop_kwargs(tmp_path, registry, [])
    args["task_id"] = "saved-warm"
    with pytest.raises(ModelBoundary):
        loop.run_llm_loop(**args)
    [messages] = observed
    # Context rebind adds a text-block cache marker to the initial user input;
    # it must not change that input or any saved tool call/result.
    start = messages.index(limit.messages[0])
    content = messages[start + 1]["content"]
    assert content == limit.messages[1]["content"] or (
        isinstance(content, list) and len(content) == 1
        and content[0]["type"] == "text" and content[0]["text"] == limit.messages[1]["content"])
    assert messages[start + 2:start + len(limit.messages)] == limit.messages[2:]
    unknown = [m for m in messages if m.get("role") == "tool" and m.get("tool_call_id") == "call_b"]
    assert len(unknown) == 1 and "UNKNOWN" in unknown[0]["content"]
    notices = "\n".join(str(m.get("content") or "") for m in messages)
    assert "paid-review" in notices and "not current liveness or a verdict" in notices
    assert "not permission to dispatch it again" in notices
    from ouroboros.llm_messages import _MessageShapingMixin
    wire = _MessageShapingMixin._normalize_system_message_placement(messages)
    calls = next(i for i, m in enumerate(wire) if m.get("tool_calls"))
    assert [m.get("tool_call_id") for m in wire[calls + 1:calls + 3]] == ["call_a", "call_b"]
    assert budget_pause.budget_pause_row(tmp_path, "saved-warm")["grant"]["consumed_at"]


@pytest.mark.parametrize("reason,ack", [("owner_pause", False), ("owner_pause", True), ("sleep", False)])
def test_failed_legacy_conversion_keeps_project_custody_and_recovers(tmp_path, monkeypatch, reason, ack):
    from supervisor.task_admission import revalidate_project_holds
    from ouroboros.cancel_intents import has_active_intent

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _, _, wait, task = _park(tmp_path, workers, reason)
    task["_project_admission_restore_hold"] = {"reason": "project_routing_fence_lookup_failed"}
    selected = _handoff(tmp_path, workers, wait, legacy=True, ack=ack)
    name = "retain_owner_pause_park" if reason == "owner_pause" else "retain_sleep_checkpoint"
    with monkeypatch.context() as broken:
        def cannot_publish(*_a, **_k):
            raise OSError("controlled conversion write failure")
        broken.setattr(restart_retention, name, cannot_publish)
        restored = _stop_boot(queue, workers, selected)
        assert budget_hold_fact(restored)
        revalidate_project_holds()
        assert not has_active_intent(tmp_path, "saved-warm", strict=True)
    revalidate_project_holds()
    assert restored["_budget_pause"]["exact_continuation"]
    assert not restored.get("_owner_wait_resume")
    assert not has_active_intent(tmp_path, "saved-warm", strict=True)
    snapshot = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text())
    [durable] = [row for row in snapshot["pending"] if row["id"] == "saved-warm"]
    assert durable["task"]["_budget_pause"] == restored["_budget_pause"]
    assert not durable["task"].get("_owner_wait_resume")
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    outcome = queue.resume_budget_paused_task("saved-warm")
    assert outcome["ok"], outcome


@pytest.mark.parametrize("reason", ["owner_pause", "sleep"])
def test_update_abort_preserves_pause_and_returns_existing_sleep(tmp_path, monkeypatch, reason):
    from ouroboros.gateway import control
    from supervisor import git_ops

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _park(tmp_path, workers, reason)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(restart_retention, "_update_returns", {})
    monkeypatch.setattr(workers, "direct_chat_turns", lambda: [])
    monkeypatch.setattr(workers, "close_repo_writer_admission", lambda *_a: None)
    monkeypatch.setattr(workers, "drain_repo_writers", lambda: [])
    monkeypatch.setattr("ouroboros.tools.services.kill_all_services", lambda *_a, **_k: [])
    monkeypatch.setattr("ouroboros.process_custody.quiesce_custodied_services", lambda *_a: (True, []))
    assert control._quiesce_repo_writers("managed_update") == []
    assert restart_retention.recover_aborted_update(tmp_path, workers.RUNNING, workers.PENDING)
    [task] = workers.PENDING
    if reason == "owner_pause":
        assert task["_budget_pause"]["exact_continuation"]
        assert owner_pause.fence_closed(owner_pause.read_fence(tmp_path, "saved-warm"))
    else:
        assert task["_owner_wait_resume"]["reason"] == "sleep"
        assert budget_hold_fact(task) is None


def test_acknowledged_sleep_returns_to_its_selected_wake_source(tmp_path, monkeypatch):
    from ouroboros import model_sleep, deadline_utils
    from datetime import datetime, timezone

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    ctx, limit, wait, _ = _park(tmp_path, workers, "sleep")
    selected = _handoff(tmp_path, workers, wait, ack=True)
    task = _stop_boot(queue, workers, selected)
    ctx.owner_wait_resume = task["_owner_wait_resume"]
    saved = owner_wait.load_owner_wait(ctx)
    wakes = []

    def wake_on_original_source(context, checkpoint):
        chosen = checkpoint["sleep"]
        assert chosen["wake_at"] == "2099-01-01T00:00:00+00:00"
        assert model_sleep.wake_reason(context, chosen) == ""
        monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime(2099, 1, 2, tzinfo=timezone.utc))
        wake = model_sleep.wake_reason(context, chosen)
        wakes.append(wake)
        return wake

    ctx.owner_wait_callback = wake_on_original_source
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    messages, trace, usage, seen = [], {}, {}, set()
    result = owner_wait.resume_native_loop(SimpleNamespace(_ctx=ctx), saved, messages, trace, usage, seen)
    assert wakes == ["timeout"] and result[4] == 4
    assert messages[:len(limit.messages)] == limit.messages
    assert usage["cost"] == 1.25 and "seen-owner" in seen


@pytest.mark.parametrize("reason", ["owner_pause", "sleep"])
def test_panic_overrides_acknowledged_warm_return(tmp_path, monkeypatch, reason):
    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _, _, wait, _ = _park(tmp_path, workers, reason)
    selected = _handoff(tmp_path, workers, wait, legacy=True, ack=True)
    (tmp_path / "state" / "panic_stop.flag").write_text("panic", encoding="utf-8")
    task = _stop_boot(queue, workers, selected)
    assert not task.get("_owner_wait_resume")
    assert task["_budget_pause"]["exact_continuation"]
    if reason == "sleep":
        from supervisor.events_budget import HOLD_PANIC
        assert budget_hold_fact(task)["reason"] == HOLD_PANIC
    else:
        assert owner_pause.fence_closed(owner_pause.read_fence(tmp_path, "saved-warm"))


def test_unreadable_unrelated_row_does_not_remove_manual_restart_returns(tmp_path, monkeypatch):
    from ouroboros import server_restart

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    _park(tmp_path, workers, "owner")
    workers.RUNNING["unreadable"] = {"task": {"id": "unreadable", "_attempt": 1}, "attempt": 1}
    read = owner_wait.load_task_result

    def fault(root, tid, **kwargs):
        if tid == "unreadable":
            raise ValueError("controlled unreadable unrelated result")
        return read(root, tid, **kwargs)

    monkeypatch.setattr(owner_wait, "load_task_result", fault)
    monkeypatch.setattr(server_restart, "DATA_DIR", tmp_path)
    transaction = delegate_recovery.prepare_owner_restart(tmp_path)
    monkeypatch.setattr(server_restart, "_LAST_RETURN_TX", {"id": transaction["transaction_id"]})
    monkeypatch.setattr(server_restart, "_LAST_RETURNING", set())
    monkeypatch.setattr(workers, "direct_chat_turns", lambda: [])
    selected, _ = server_restart._prepare_owner_restart_returns(SimpleNamespace(
        RUNNING=workers.RUNNING, PENDING=workers.PENDING))
    assert selected == {"saved-warm"}


@pytest.mark.parametrize(("ack", "legacy"), [(False, False), (True, True)])
def test_conversion_failure_without_project_hold_recovers_on_resume(tmp_path, monkeypatch, legacy, ack):
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _, _, wait, task = _park(tmp_path, workers, "owner_pause")
    task["_wake_prepare"] = {"reason": "heartbeat"}
    selected = _handoff(tmp_path, workers, wait, legacy=legacy, ack=ack)
    with monkeypatch.context() as broken:
        def cannot_publish(*_a, **_k):
            raise OSError("controlled non-Project conversion failure")
        broken.setattr(restart_retention, "retain_owner_pause_park", cannot_publish)
        restored = _stop_boot(queue, workers, selected)
        assert not restored.get("_budget_pause")
        assert not restored.get("_project_admission_restore_hold")
        assert "_wake_prepare" not in restored
        [published] = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text())["pending"]
        assert "_wake_prepare" not in published["task"]
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    outcome = queue.resume_budget_paused_task("saved-warm")
    assert outcome["ok"], outcome
    restored = next(t for t in workers.PENDING if t["id"] == "saved-warm")
    assert restored["_budget_pause_resume"]["grant_id"]
    assert not restored.get("_owner_wait_resume")
    snapshot = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text())
    [durable] = [row for row in snapshot["pending"] if row["id"] == "saved-warm"]
    assert durable["task"]["_budget_pause_resume"] == restored["_budget_pause_resume"]
    assert not durable["task"].get("_owner_wait_resume")


def test_a_closed_wait_with_a_retention_hold_still_reaches_shutdown_custody(tmp_path, monkeypatch):
    from supervisor.task_admission import revalidate_project_holds
    from ouroboros.cancel_intents import has_active_intent

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _, _, wait, task = _park(tmp_path, workers, "owner_pause")
    task["_project_admission_restore_hold"] = {"reason": "project_routing_fence_lookup_failed"}
    selected = _handoff(tmp_path, workers, wait, legacy=True)
    with monkeypatch.context() as broken:
        def fail(*_a, **_k):
            raise OSError("controlled conversion failure")
        broken.setattr(restart_retention, "retain_owner_pause_park", fail)
        restored = _stop_boot(queue, workers, selected)
    assert budget_hold_fact(restored)
    owner_wait.set_owner_wait(tmp_path, "saved-warm", {**wait, "state": "resumed"})
    revalidate_project_holds()
    assert has_active_intent(tmp_path, "saved-warm", strict=True)


@pytest.mark.parametrize(("reason", "project_hold", "ack"), [("owner", False, False), ("owner_pause", True, True)])
def test_unreadable_wait_does_not_abort_other_pending_restore(tmp_path, monkeypatch, ack, project_hold, reason):
    from ouroboros import task_results
    from ouroboros.work_stop import continuation_refusal
    from ouroboros.cancel_intents import has_active_intent

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    _, _, wait, task = _park(tmp_path, workers, reason)
    if project_hold:
        task["_project_admission_restore_hold"] = {"reason": "project_routing_fence_lookup_failed"}
    from tests.test_restart_retention import _queued
    from ouroboros.task_results import STATUS_SCHEDULED
    write_task_result(tmp_path, "bystander", STATUS_SCHEDULED, chat_id=0)
    workers.PENDING.append(_queued("bystander", root_task_id="bystander"))
    selected = _handoff(tmp_path, workers, wait, legacy=True, ack=ack)
    workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                         stop_source="server_shutdown", retain_saved_work=True, preserve_pending=True,
                         preserve_running_task_ids=selected)
    workers.RUNNING.clear()
    workers.PENDING.clear()
    original = task_results.load_task_result

    def unreadable(root, tid, **kwargs):
        if tid == "saved-warm":
            raise ValueError("controlled unreadable wait result")
        return original(root, tid, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(task_results, "load_task_result", unreadable)
        fault.setattr(owner_wait, "load_task_result", unreadable)
        queue.restore_pending_from_snapshot()
    restored = {t["id"]: t for t in workers.PENDING}
    assert {"saved-warm", "bystander"} <= restored.keys()
    assert restored["saved-warm"]["_owner_wait_resume"]["wait_id"] == wait["wait_id"]
    assert continuation_refusal(restored["saved-warm"]) and not restored["saved-warm"].get("_resume_selection")
    assert not restored["saved-warm"].get("_terminalization_retry")
    assert not has_active_intent(tmp_path, "saved-warm", strict=True)
    if reason == "owner_pause":
        from supervisor import state
        monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
        assert queue.resume_budget_paused_task("saved-warm")["ok"]
        row = next(t for t in workers.PENDING if t["id"] == "saved-warm")
        assert row["_budget_pause_resume"]["grant_id"] and not row.get("_terminalization_retry")


class _Stack:
    """A helper's process with no number of its own: the stop can end it, and no signal can leave the test."""

    pid, alive = 0, True

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.alive = False

    def join(self, timeout=None):
        pass


class _ManagedUpdate:
    """One working helper with sessions of its own meets a managed update. The start claims, stop door, writer gate,
    receipt, queue, restore, finalizer and assignment are the real ones; process ends, services and the engine are not
    here. ``files`` are its turn's own, which only its worker's contract names. ``adopted``: this is the retry of a
    dead worker and has taken over the session that one started, ``bound`` or not yet answered by the engine."""

    def __init__(self, tmp_path, monkeypatch, *, files=(), adopted="", upload=False):
        from ouroboros import sleep_custody, working_checkpoint
        from ouroboros.contracts.task_contract import attach_task_contract
        from ouroboros.delegate_collection import BodyRuntime
        from ouroboros.gateways import claudexor
        from supervisor import git_ops
        from tests._budget_pause_exact_helpers import _own_start
        from tests._run_wait_shared import held_run
        from tests._workspace_git import git, git_repository

        self.root, self.patch = tmp_path / "data", monkeypatch
        repo, self.branch = git_repository(tmp_path / "repo"), "master"
        self.served = self.head = git(repo, "rev-parse", "HEAD").decode().strip()
        monkeypatch.setattr("ouroboros.server_process.server_source_baseline", lambda: self.served)
        for name, value in (("REPO_DIR", repo), ("BRANCH_DEV", self.branch), ("DRIVE_ROOT", self.root)):
            monkeypatch.setattr(git_ops, name, value)
        (self.root / "logs").mkdir(parents=True)
        self.queue, state, self.workers = _install_queue(self.root, monkeypatch)
        _pool_events(self.workers, monkeypatch)
        monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
        monkeypatch.setattr(restart_retention, "_update_returns", {})
        monkeypatch.setattr("ouroboros.gateway.update_progress._current", {})  # no earlier test's attempt is open
        for name, open_value in (("reason", ""), ("owner", None)):
            monkeypatch.setattr(self.workers, f"_repo_writer_gate_{name}", open_value)
        monkeypatch.setattr(self.workers, "_repo_writer_return_id", "")
        monkeypatch.setattr(self.workers, "direct_chat_turns", lambda: [])
        monkeypatch.setattr("ouroboros.tools.services.kill_all_services", lambda *_a, **_k: [])
        monkeypatch.setattr("ouroboros.process_custody.quiesce_custodied_services", lambda *_a: (True, []))
        monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda *_a, **_k: pytest.fail("a return asks no engine"))
        body = SimpleNamespace(root=self.root, active=True, lock=threading.Lock(), changed=threading.Event(),
                               requested=set())
        body.ensure_runs = lambda pairs, *, task_id="": BodyRuntime.ensure_runs(body, pairs, task_id=task_id)
        monkeypatch.setattr(sleep_custody, "_runtime", lambda _root: body)
        attempt = 2 if adopted else 1
        self.ctx, self.limit = _started(self.root, attempt=attempt, direct=upload)
        working_checkpoint.save_round(self.limit, "ready")  # the older step a return without the sleep would take
        self.limit.messages.append({"role": "tool", "tool_call_id": "call_b", "content": "done b"})
        self.task = {"id": "saved-warm", "type": "task", "chat_id": 0, "root_task_id": "saved-warm",
                     "_attempt": attempt, "text": "Compare the two trail maps", "metadata": {},
                     "drive_root": str(self.root), "task_constraint": {}, "_project_scope_none": True}
        if upload:
            from supervisor.conversation_lane import stamp_conversation_seed

            self.task.update(_opened_row(self.root, "answer_with_a_file"), admitted_dispatch="possible")
            self.task["metadata"].pop("late_answer")
            self.task["metadata"]["origin_suppressed"] = True
            stamp_conversation_seed(self.task, "turn", quiet=False, reply_expected=True, census={})
        self.task.update(attach_task_contract(copy.deepcopy(self.task)))
        self.binding = _own_start(self.root, self.task)
        if upload:
            self.author = _worker_context(self.root, self.task, monkeypatch)
            self.binding["authority_fingerprint"] = delegate_recovery.authority_fingerprint_from_context(self.author)
        if files:  # as its worker saved it when it started
            told = {**self.task["task_contract"], "attachment_manifest": [{"name": name} for name in files]}
            write_task_result(self.root, "saved-warm", STATUS_RUNNING, task_attempt=attempt, task_contract=told)
            self.binding = _own_start(self.root, {**self.task, "task_contract": told})
        if adopted:
            self.open("first-session", by=1, bound=adopted == "bound")
            assert delegate_recovery.prepare_handoff(self.root, self.task, cause=delegate_recovery.CAUSE_WORKER_CRASH,
                                                     old_attempt=1, new_attempt=2)
            retry = {**self.task, "_working_recovery": {}}  # it goes on from a saved step, so no start is asked again
            assert delegate_recovery.adopt_handoff(self.ctx, retry)["status"] == "adopted"
        self.owes_word = True  # its wait is a sleep beside open sessions
        self.stack = _Stack()
        self.workers.WORKERS[0] = self.workers.Worker(0, self.stack, stdqueue.Queue(), busy_task_id="saved-warm")
        self.commands = self.workers.WORKERS[0].in_q
        self.workers.RUNNING["saved-warm"] = {"task": self.task, "worker_id": 0, "attempt": attempt,
                                              "started_at": time.time() - 100, "last_heartbeat_at": time.time()}
        self.open("own-session", asks="own-question")
        self.open("own-quiet")
        held_run(self.root, "panel-run", "saved-warm", asks="panel-question", source="review_substrate",
                 authority_source="readonly")

    def open(self, run_id, *, by=0, bound=True, letter=False, **facts):
        """A session of this attempt, or ``by`` an earlier one: the real claim names the attempt on its start row. An
        unbound one has no answer of the engine yet. A ``letter`` goes to a linked Ouroboros: its start names the link,
        and no authority or order of this task."""
        from ouroboros.delegate_start_claims import claimed_start_request
        from tests._run_wait_shared import held_run

        author = SimpleNamespace(**{**vars(self.ctx), "task_attempt": by or self.ctx.task_attempt})
        binding = {**self.binding, **{key: facts.pop(key) for key in ("authority_fingerprint", "source") if key in facts}}
        start = {"route": "route", **binding} if not letter else {
            "route": "peer", "source": "peer_letter",
            "engine_ref": {"kind": "peer", "place_id": "place", "link_id": "link"}}
        assert claimed_start_request(
            self.root, actor_ctx=author, first_start=True, task_id="saved-warm", root_task_id="saved-warm",
            invocation_id=f"invoke-{run_id}", request={"prompt": "the order"}, **start) == (True, {})
        if bound:
            access = {} if letter else {"access": "workspace_write"}
            held_run(self.root, run_id, "saved-warm", **access, **start, **facts)

    def sleep(self):
        """The helper saves a warm sleep and asks the supervisor to park it."""
        self.ctx._model_sleep = {"sleep_id": "sleep-once", "mode": "warm", "wake_at": "2099-01-01T00:00:00+00:00",
                                 "senders": []}
        self.ask()

    def ask(self, **extra):
        """The helper saves the wait it is in, a sleep or else a question to my human, and asks for its park. ``extra``
        names a Pause it stops under instead."""
        self.wait = {**owner_wait.checkpoint_owner_wait(self.ctx, self.limit.messages, {}, self.limit.accumulated_usage,
                                                        4, [], {"seen-owner"}, **extra), "budget_paused_sec": 0.0}
        worker_owner_wait.handle_owner_wait({
            "type": "owner_wait", "phase": "park", "task_id": "saved-warm", "worker_id": 0, "pid": 0,
            "task_attempt": self.ctx.task_attempt, "wait_id": self.wait["wait_id"], "checkpoint": self.wait}, self.workers)

    def stop(self, *, between=lambda: None, after=lambda: None):
        """The update's own stop; ``between`` runs between its two selections of returns, ``after`` after the second."""
        from ouroboros.gateway import control

        select, advance = delegate_recovery.prepare_planned_restart_handoffs, control.update_progress.advance
        with self.patch.context() as patch:
            patch.setattr(delegate_recovery, "prepare_planned_restart_handoffs",
                          lambda *args, **kwargs: (between(), select(*args, **kwargs))[1])
            patch.setattr(control.update_progress, "advance",
                          lambda step, *args: (step == "stopping_workers" and after(), advance(step, *args))[1])
            return control._quiesce_repo_writers("managed_update")

    def mark(self, **marker):
        """The Apply leaves its marker."""
        from supervisor import update_merge

        update_merge.write_update_tx({"attempt_id": "attempt", "pre_update_sha": self.head,
                                      "pre_update_branch": self.branch, **marker})

    def start_next(self, *, ahead=lambda: None, **marker):
        """With the marker left, this process ends for the restart."""
        self.mark(**marker)
        return self.restart(ahead)

    def restart(self, ahead=lambda: None):
        """The launcher observes exit 42 and starts the next process."""
        receipt = delegate_recovery.active_restart_transaction(self.root)
        assert delegate_recovery.acknowledge_observed_restart_exit(
            self.root, supervisor_pid=receipt["supervisor_pid"], exit_code=42)
        return self.boot(ahead)

    def boot(self, ahead=lambda: None):
        """Another process takes the saved queue and its reservations; ``ahead`` is what it does before that."""
        for rows in (self.workers.PENDING, self.workers.RUNNING, self.workers.WORKERS, self.queue.RETURNS_NAMED):
            rows.clear()
        self.patch.setattr(delegate_recovery, "_PROCESS_GENERATION", f"after-{delegate_recovery._PROCESS_GENERATION}")
        for name in ("AWAITING_UPDATE", "UNAPPLIED_HERE"):
            self.patch.setattr(restart_returns, name, set())
        self.workers.open_repo_writer_admission()
        self.serve()
        ahead()
        self.queue.restore_pending_from_snapshot()
        delegate_recovery.pre_adopt_planned_handoffs(self.root, list(self.workers.PENDING))
        return next(task for task in self.workers.PENDING if task["id"] == "saved-warm")

    def serve(self):
        """One free worker that keeps what it is sent."""
        from tests.worker_pool_support import worker

        self.patch.setattr(self.workers, "_WORKER_POOL_DISABLED_REASON", "")
        self.sent = worker(None, self.patch)

    def finalize(self, **start):
        """The finalizer works beside the ticking loop: one tick finds its marker gone before it said its last word."""
        from ouroboros.gateway.update_progress import check_return_source
        from supervisor import update_merge

        say = restart_returns.confirm_update_returns

        def tick_first(root, result, check):
            self.workers.assign_tasks()
            assert not (self.sent and self.owes_word), "no such sleep starts, or is given up, on a removed marker"
            say(root, result, check)

        with self.patch.context() as patch:
            patch.setattr(restart_returns, "confirm_update_returns", tick_first)
            if start.pop("adopted", True):
                start["check_return_source"] = check_return_source
            return update_merge.finalize_managed_update_on_boot(**start)

    def first_prompt(self, *, unread=None):
        """What the returned process reads before its first model call: its saved words, then what woke it. ``unread``
        is the error its own look at its sessions meets."""
        [sent] = self.sent
        ctx, _limit = _loop_ctx(self.root, "saved-warm", attempt=sent["_attempt"])
        ctx.owner_wait_resume, ctx.owner_wait_callback = sent["_owner_wait_resume"], owner_wait._sleep_wake
        messages = []
        with self.patch.context() as patch:
            patch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
            if unread:
                patch.setattr(model_sleep, "_owned_runs", Mock(side_effect=unread))
            owner_wait.resume_native_loop(
                SimpleNamespace(_ctx=ctx), owner_wait.load_owner_wait(ctx), messages, {}, {}, set())
        return messages


@pytest.fixture
def update(tmp_path, monkeypatch):
    return _ManagedUpdate(tmp_path, monkeypatch)


def test_update_returns_a_conversation_with_the_contract_its_worker_prepared(tmp_path, monkeypatch):
    """The queue admitted a turn before staging its upload. Its returned worker keeps the same start authority."""
    from ouroboros.task_carrier import LANE_CONVERSATION
    from supervisor.conversation_lane import resumes_on_lane

    update = _ManagedUpdate(tmp_path, monkeypatch, upload=True)
    assert not update.task["task_contract"]["attachment_manifest"]
    assert update.author.task_contract["attachment_manifest"]
    assert update.stop(after=update.sleep) == []
    row = update.start_next(phase="pending_boot_smoke", merge_commit=update.head)
    assert resumes_on_lane(row) and not row["task_contract"]["attachment_manifest"]
    update.workers.WORKERS[0].lane = LANE_CONVERSATION
    assert update.finalize()["finalized"]
    update.workers.assign_tasks()
    [packet] = update.sent
    assert packet["_conversation_prepare"] and packet["_owner_wait_resume"]["wait_id"] == update.wait["wait_id"]
    assert "author_contract" not in packet["_owner_wait_resume"]["observed_runs"]
    returned = _worker_context(update.root, packet, monkeypatch)
    assert returned.task_contract == update.author.task_contract
    assert delegate_recovery.authority_fingerprint_from_context(returned) == update.binding["authority_fingerprint"]
    assert sum("own-question" in str(m.get("content")) for m in update.first_prompt()) == 1


@pytest.mark.parametrize("moment", ["before", "between", "after", "unanswered"])
def test_a_sleep_saved_while_an_update_stops_work_returns_by_itself(tmp_path, monkeypatch, moment):
    """The sleep was saved before the update came, behind its first selection of returns, behind both, where the
    helper's older step is already named, or without an answer to its dying worker. Once the update is confirmed the
    helper returns from that very sleep as the same attempt. Its accepted sessions stay its own, though only its worker
    knew the file their contract names, and so does a start the engine has not answered yet. The question one of them
    asked opens its first prompt."""
    from ouroboros.delegate_custody_current import run
    from ouroboros.delegate_custody_reconcile import delegate_wait_custody
    from ouroboros.delegate_pending import pending_invocations

    update = _ManagedUpdate(tmp_path, monkeypatch, files=["map.png"])
    assert update.binding["authority_fingerprint"] != delegate_recovery.authority_fingerprint_from_task(update.task)
    update.open("own-unanswered", bound=False)

    def unanswered():
        update.patch.setattr(worker_owner_wait, "_park_request_held", lambda *_a: False)
        update.sleep()

    if moment == "before":
        update.sleep()
    assert update.stop(**{"unanswered": {"after": unanswered}}.get(
        moment, {} if moment == "before" else {moment: update.sleep})) == []
    assert update.commands.empty() == (moment == "unanswered") and not update.stack.alive
    task = update.start_next(phase="pending_boot_smoke", merge_commit=update.head)
    assert task["_attempt"] == 1 and budget_hold_fact(task) is None
    assert task["_owner_wait_resume"]["wait_id"] == update.wait["wait_id"]
    sessions = {("saved-warm", "" if name == "own-unanswered" else name, f"invoke-{name}")
                for name in ("own-session", "own-quiet", "own-unanswered")}
    assert delegate_wait_custody(update.root)[0] == sessions
    update.workers.assign_tasks()
    assert not update.sent, "nothing starts before the update is confirmed"
    assert update.finalize()["finalized"]
    update.workers.assign_tasks()
    messages = update.first_prompt()
    assert messages[:len(update.limit.messages)] == update.limit.messages
    told = [str(message["content"]) for message in messages[len(update.limit.messages):]]
    assert sum("own-question" in text for text in told) == 1 and "panel-question" not in "".join(told), told
    assert any("woken by delegated run own-session" in text for text in told), told
    assert not any(run(update.root, name).settled for name in ("own-session", "own-quiet"))
    assert [start["invocation_id"] for start in pending_invocations(update.root)] == ["invoke-own-unanswered"]


@pytest.mark.parametrize("late", [False, True])
def test_a_sleep_beside_open_sessions_returns_only_after_a_confirmed_update_and_is_otherwise_held_for_resume(update, late):
    """The launcher saw exit 42, but the replacement never touched the checkout and its marker went. The sleep does not
    go on beside its sessions by itself, whenever it was saved; my human's Resume still returns it."""
    from ouroboros.gateway.update_progress import check_return_source

    if not late:
        update.sleep()
    assert update.stop(**{"after": update.sleep} if late else {}) == []
    update.start_next(phase="applying_replace", target_sha="f" * 40)
    with update.patch.context() as patch:
        # After a rollback the files on disk are another version, so only an applied update loads a module here. A load
        # that fails is logged: an exception would replace the finalizer's own result.
        patch.setitem(sys.modules, "ouroboros.delegate_recovery", None)
        for word in ({"finalized": False, "observed": {"outcome": "applied"}}, {"finalized": True},
                     {"finalized": True, "observed": {"outcome": "rolled_back"}},
                     {"finalized": True, "observed": {"outcome": "applied", "commit": update.head}}):
            restart_returns.confirm_update_returns(update.root, word, check_return_source)
    update.workers.assign_tasks()
    assert not update.sent
    result = update.finalize()
    assert result["reason"] == "replace_not_applied" and not result["finalized"]
    update.workers.assign_tasks()
    [task] = update.workers.PENDING
    assert not update.sent and budget_hold_fact(task)["reason"] == "saved_sleep_recovery"
    returned = update.queue.resume_budget_paused_task("saved-warm")
    assert returned["ok"], returned
    update.workers.assign_tasks()
    assert [row["id"] for row in update.sent] == ["saved-warm"]


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("waiting", ["a sleep with no session open", "a question", "an outside chat's question",
                                     "a question my human moved from an outside chat"])
def test_a_wait_that_asks_nothing_of_the_update_goes_on_whatever_became_of_it(update, waiting, late):
    """The same replacement that applied nothing. A sleep whose sessions have ended and a wait for an answer go on by
    themselves, as after any restart. In an outside chat nobody could press Resume."""
    from ouroboros import presence_carrier
    from ouroboros.work_stop import continuation_refusal
    from tests._run_wait_shared import held_run

    update.owes_word, save = False, update.sleep if "sleep" in waiting else update.ask
    if "sleep" in waiting:
        for session in ("own-session", "own-quiet"):
            held_run(update.root, session, "saved-warm", ended="succeeded")
    if "chat" in waiting:
        update.patch.setattr(presence_carrier, "moved_text_turn_binding",
                             lambda *_a: {"project_chat_id": 7} if "moved" in waiting else {})
        update.task.update(_presence_turn=True, metadata={"presence": {}, "presence_request_waits": False})
    if not late:
        save()
    assert update.stop(**{"after": save} if late else {}) == []
    update.start_next(phase="applying_replace", target_sha="f" * 40)
    assert update.finalize()["reason"] == "replace_not_applied"
    update.workers.assign_tasks()
    [task] = update.sent or update.workers.PENDING
    assert update.sent or "chat" in waiting  # no conversation lane works here
    assert not (budget_hold_fact(task) or continuation_refusal(task)) and update.workers.repo_writer_task_allowed(task)
    assert task["_owner_wait_resume"]["wait_id"] == update.wait["wait_id"]


@pytest.mark.parametrize("ending", ["applied", "not applied", "given up"])
def test_a_helper_asleep_on_a_letter_goes_on_whatever_became_of_the_update(update, ending):
    """The helper wrote to a linked Ouroboros and sleeps until the answer. That letter works elsewhere and can change
    nothing here, so it asks nothing of the update and pins no folder of this work. Its start names this attempt and
    the link, and the question it asked meanwhile opens the helper's first prompt."""
    from ouroboros import sleep_custody
    from tests._run_wait_shared import held_run

    for session in ("own-session", "own-quiet"):
        held_run(update.root, session, "saved-warm", ended="succeeded")
    update.open("letter", letter=True, asks="letter-question")
    update.owes_word = False
    assert update.stop(after=update.sleep) == []
    if ending == "given up":
        assert update.workers.open_repo_writer_admission_after_update_abort()
        update.serve()
    else:
        update.start_next(**({"phase": "pending_boot_smoke", "merge_commit": update.head} if ending == "applied" else
                             {"phase": "applying_replace", "target_sha": "f" * 40}))
        assert update.finalize()["finalized"] == (ending == "applied")
    update.workers.assign_tasks()
    [sent] = update.sent
    assert sent["_attempt"] == 1 and sent["_owner_wait_resume"]["wait_id"] == update.wait["wait_id"]
    assert not sleep_custody.returns_warm(sent)
    told = [str(message["content"]) for message in update.first_prompt()[len(update.limit.messages):]]
    assert sum("letter-question" in text for text in told) == 1, told


@pytest.mark.parametrize("applied", [True, False])
def test_a_finalizer_ahead_of_the_restore_decides_the_same(update, applied):
    """The word is read from the receipt, so it counts the same when it was said, or not, before the queue was read."""
    assert update.stop(after=update.sleep) == []
    update.start_next(ahead=update.finalize, **(
        {"phase": "pending_boot_smoke", "merge_commit": update.head} if applied else
        {"phase": "applying_replace", "target_sha": "f" * 40}))
    update.workers.assign_tasks()
    assert [row["id"] for row in update.sent] == ["saved-warm"] * applied
    assert applied or budget_hold_fact(update.workers.PENDING[0])["reason"] == "saved_sleep_recovery"


@pytest.mark.parametrize(("door", "origin", "mark", "named"), [
    ("plain", "plain", "", ""),
    ("owed", "owed", "", "owed"),
    ("said", "said", "", "said"),
    ("owed", "plain", "", "owed"),  # the update carries on what an ordinary Restart stopped
    ("plain", "owed", "", "owed"),  # and the other way round
    ("said", "owed", "", "said"),  # the update that applied the names answers for those it carried
    ("plain", "plain", "owed", "owed"),  # an earlier start was still waiting for that update
    ("plain", "plain", "gone", "gone"),  # and its receipt is gone
    ("owed", "said", "said", "owed"),  # a second update stopped it before its first start
])
def test_a_returned_sleep_needs_the_word_of_its_update(tmp_path, monkeypatch, door, origin, mark, named):
    """An ordinary Restart's receipt owes no word; an update's owes it, or has it. Boot names the receipt that decides
    and the later look takes its answer for a sleep that has a session open."""
    from ouroboros import delegate_restart_records as records, sleep_custody

    for name, word in (("plain", {}), ("owed", {"update_confirmed_at": ""}), ("said", {"update_confirmed_at": "then"})):
        records.write(tmp_path, {"schema": 1, "transaction_id": name, **word})

    monkeypatch.setattr(sleep_custody, "observe_update_return",
                        lambda *_a: {"sessions": ["own"], "runs": [], "author_contract": {}})

    def ask(boot, marked, permitted=True, reason="sleep"):
        monkeypatch.setattr(owner_wait, "restore_owner_wait_allowed", lambda *_a, **_k: permitted)
        look = records.RestartLook(tmp_path)
        look.boot = boot
        task = {"id": "saved-warm", "_owner_wait_resume": {
            "restart_transaction_id": origin, "reason": reason, **({"awaits_update": marked} if marked else {})}}
        allowed = restart_returns.returned_wait_allowed(tmp_path, task, {"look": look, "returns": look.read(door)})
        return allowed, restart_returns.awaited_update(task)

    assert ask(True, mark) == (True, named)
    assert not named or ask(False, named) == (named == "said", "")
    assert ask(True, mark, False) == ask(False, mark, False) == (False, ""), "no mark may stay in Resume's way"
    assert ask(True, "", reason="owner") == (True, "")


@pytest.mark.parametrize(("marker", "receipt", "owed"), [
    ("valid", {}, True), ("unreadable", {}, True), ("absent", {}, False), ("valid", {"door": "owner_restart"}, False),
    ("valid", {"update_confirmed_at": "then"}, False)])
def test_a_receipt_that_says_nothing_of_an_update_owes_its_word_while_the_marker_stands(monkeypatch, marker, receipt, owed):
    from ouroboros import delegate_restart_records as records, settings_tier_boot

    monkeypatch.setattr(settings_tier_boot, "read_marker", lambda: (marker, {}))
    assert records.unsaid_update(receipt) == ({"update_confirmed_at": ""} if owed else {})


@pytest.mark.parametrize(("ending", "returns"), [("applied", True), ("not applied", False), ("an ordinary Restart", True)])
def test_a_sleep_an_older_version_handed_over_needs_the_same_word_of_its_update(update, ending, returns):
    """The version that stopped the sleeping helper knew no word of an update: its receipt and its queue say nothing of
    one. The process that receives that receipt beside the update's marker still asks for the word before the sleep goes
    on beside its sessions. Without a marker it was an ordinary Restart, and the sleep goes on at once."""
    from ouroboros import delegate_restart_records as records

    update.sleep()  # that version named no later one: such a sleep waits for Resume
    assert update.stop() == []
    receipt, path = delegate_recovery.active_restart_transaction(update.root), update.queue.QUEUE_SNAPSHOT_PATH
    assert receipt.pop(records.UPDATE_CONFIRMED) == ""
    records.write(update.root, receipt)
    saved = json.loads(path.read_text(encoding="utf-8"))
    for row in saved["pending"]:
        assert row["task"]["_owner_wait_resume"].pop("awaits_update") == receipt["transaction_id"]
    path.write_text(json.dumps(saved), encoding="utf-8")
    update.patch.delenv(delegate_recovery.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    update.patch.setenv(records.RECEIVER_ENV, "")  # a reception names its process there: put back after this test

    def receive():
        delegate_recovery.receive_restart_return(update.root)

    if ending == "an ordinary Restart":
        assert not restart_returns.awaited_update(update.restart(receive))
    else:
        assert restart_returns.awaited_update(update.start_next(ahead=receive, **(
            {"phase": "pending_boot_smoke", "merge_commit": update.head} if ending == "applied" else
            {"phase": "applying_replace", "target_sha": "f" * 40}))) == receipt["transaction_id"]
        update.workers.assign_tasks()
        assert not update.sent
        assert update.finalize()["finalized"] == returns
    update.workers.assign_tasks()
    assert [(row["id"], row["_attempt"]) for row in update.sent] == [("saved-warm", 1)] * returns
    assert returns or budget_hold_fact(update.workers.PENDING[0])["reason"] == "saved_sleep_recovery"


@pytest.mark.parametrize("meanwhile", ["changed", "removed", "correspondent"])
def test_the_second_look_at_a_wait_leaves_the_row_to_whoever_changed_it(update, meanwhile):
    """The look runs beside the queue. A control's own change to the row stands until the next look, a row a Stop took
    does not come back, and a correspondent's turn is not taken for one its place has ended."""
    from supervisor import queue_snapshot

    assert update.stop(after=update.sleep) == []
    row = update.start_next(phase="pending_boot_smoke", merge_commit=update.head)
    assert update.finalize()["finalized"] and restart_returns.awaited_update(row)
    look, pending = queue_snapshot._retain_snapshot_pending, update.workers.PENDING
    if meanwhile == "correspondent":
        row["_presence_turn"] = True
    else:
        change = {"changed": lambda: row.update(priority=7), "removed": lambda: pending.remove(row)}[meanwhile]
        with update.patch.context() as patch:
            patch.setattr(queue_snapshot, "_retain_snapshot_pending", lambda *a, **k: (look(*a, **k), change())[0])
            restart_returns.settle_update_waits(update.queue)
        assert pending == ([row] if meanwhile == "changed" else [])
        assert restart_returns.awaited_update(row)
    restart_returns.settle_update_waits(update.queue)
    assert [(task["id"], restart_returns.awaited_update(task)) for task in pending] == (
        [("saved-warm", "")] if meanwhile != "removed" else [])
    assert meanwhile != "changed" or pending[0]["priority"] == 7


@pytest.mark.parametrize("ending", ["saved", "busy", "endless", "panic"])
def test_an_update_waits_beside_a_park_being_saved_and_is_refused_before_it_touches_a_worker(update, ending):
    """Another thread is writing the helper's park when the update comes to end the workers, or a busy store left it to
    the loop's next tick. The update waits without a lock, so that write and its answer go on. If it does not end in
    time, or Panic is accepted, the update is refused with every helper at work, the gate open and nothing of the park
    lost."""
    from ouroboros import server_control
    from supervisor import worker_pool_lifecycle

    entered, finish, clock = threading.Event(), threading.Event(), [0.0]
    write, writer = worker_owner_wait.set_owner_wait, threading.Thread(target=update.sleep)

    def slow_write(*args, **kwargs):
        retried = entered.is_set()
        entered.set()
        if ending == "busy" and not retried:
            raise StoreBusy("another writer", reason="contention")
        assert finish.wait(30)
        return write(*args, **kwargs)

    def begin():
        writer.start()
        assert entered.wait(30)

    def poll(_seconds):
        assert update.stack.alive and not update.workers._WORKER_POOL_DISABLED_REASON
        assert not update.queue._queue_lock._is_owned()
        assert not worker_pool_lifecycle._WORKER_LIFECYCLE_LOCK._is_owned()
        if ending in ("saved", "busy"):
            finish.set()
            writer.join(30)
            worker_owner_wait.retry_pending_owner_waits(update.workers)  # the loop's next tick
        elif ending == "endless":
            clock[0] += 3600
        else:
            update.patch.setattr(server_control, "_restart_stop_requested", True)

    update.patch.setattr(worker_owner_wait, "set_owner_wait", slow_write)
    update.patch.setattr(worker_owner_wait, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=poll))
    answer = update.stop(after=begin)
    if ending in ("saved", "busy"):
        [row] = update.workers.PENDING
        assert answer == [] and not update.stack.alive
        assert (row["_attempt"], row["_owner_wait_resume"]["wait_id"]) == (1, update.wait["wait_id"])
    else:
        assert answer == ["owner_wait_handoff: a helper's wait was still being saved"]
        assert update.stack.alive and update.workers.RUNNING["saved-warm"]["worker_id"] == 0
        assert not update.workers.repo_writer_admission_closed() and not update.workers._WORKER_POOL_DISABLED_REASON
        finish.set()
        writer.join(30)
        assert update.workers.RUNNING["saved-warm"]["owner_wait"]["wait_id"] == update.wait["wait_id"]
    assert update.commands.get_nowait()["phase"] == "parked"


def test_no_other_stop_waits_for_a_park_or_looks_for_late_waits(update):
    busy = StoreBusy("another writer", reason="contention")
    update.patch.setattr(worker_owner_wait, "set_owner_wait", Mock(side_effect=busy))
    update.sleep()
    assert worker_owner_wait.park_owed()
    update.patch.setattr(owner_wait, "prepare_owner_wait_handoffs", lambda *_a, **_k: pytest.fail("only updates ask"))
    assert update.workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                                       stop_source="server_shutdown", retain_saved_work=True) is True
    assert not update.stack.alive


def test_only_the_attempt_that_saved_a_wait_is_handed_it(tmp_path, monkeypatch):
    _queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _park(tmp_path, workers, "sleep")
    row = workers.RUNNING["saved-warm"]
    row["attempt"] = 2
    assert not owner_wait.prepare_owner_wait_handoffs(tmp_path, workers.RUNNING, "door", direct=())
    assert "_owner_wait_resume" not in row["task"]
    row["attempt"] = 1
    assert owner_wait.prepare_owner_wait_handoffs(tmp_path, workers.RUNNING, "door", direct=()) == {"saved-warm"}


@pytest.mark.parametrize(("late", "meanwhile"), [
    (True, ""), (False, ""), (True, "a standing fault"), (False, "a standing fault"), (True, "another Project"),
    (True, "a crash")])
def test_an_update_given_up_in_this_process_returns_its_sleep_and_lends_a_later_boot_nothing(update, late, meanwhile):
    """No restart followed the stop, so nobody confirms anything and no boot looks at the sleep. The first tick does:
    the helper goes on here from that very sleep if every open session is its own and its work still belongs where it
    was admitted. Until then no sweep takes its sessions for orphans, a start without an answer included. A crash
    before that tick leaves a receipt no exit answered, and the sleep waits for Resume."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_current import run
    from ouroboros.delegate_custody_reconcile import delegate_wait_custody

    update.open("own-unanswered", bound=False)
    if meanwhile == "a standing fault":
        assert custody.record_containment_fault(update.root, run(update.root, "own-quiet"), "cancel_unverified")
    if not late:
        update.sleep()
    assert update.stop(**{"after": update.sleep} if late else {}) == []
    assert update.workers.open_repo_writer_admission_after_update_abort()
    assert {start for *_, start in delegate_wait_custody(update.root)[0]} == {
        "invoke-own-session", "invoke-own-quiet", "invoke-own-unanswered"}
    if meanwhile == "a crash":
        update.boot()
    else:
        update.serve()
    if meanwhile == "another Project":
        write_task_result(update.root, "saved-warm", STATUS_RUNNING, project_id="elsewhere")
    update.workers.assign_tasks()
    assert [(row["_attempt"], row["_owner_wait_resume"]["wait_id"]) for row in update.sent] == (
        [] if meanwhile else [(1, update.wait["wait_id"])])
    if meanwhile:
        [row] = update.workers.PENDING
        held, reason = ((row["_project_admission_restore_hold"], "project_routing_fence_changed")
                        if meanwhile == "another Project" else (budget_hold_fact(row), "saved_sleep_recovery"))
        assert held["reason"] == reason


def _restart_after_abort(update, restart, park):
    from ouroboros import delegate_restart_records as records

    assert update.stop(after=park) == []
    assert update.workers.open_repo_writer_admission_after_update_abort()
    update.serve()
    if restart == "asked for since":
        delegate_recovery.prepare_owner_restart(update.root)
    else:
        earlier = delegate_recovery._prepared_owner_restart(legacy=True)
        if restart == "already applied":
            earlier["door_applied_at"] = "then"
        records.write(update.root, earlier)
        records.write(update.root, {**delegate_recovery.active_restart_transaction(update.root),
                                    "carried_owner_restart": earlier["transaction_id"]})
    update.workers.assign_tasks()


@pytest.mark.parametrize("restart", ["asked for since", "an earlier process left", "already applied"])
def test_an_owner_restart_outranks_an_update_given_up_in_this_process(update, restart):
    """The update was given up here, which alone would let the sleep it stopped go on. A Restart my human asked for
    since, or one an earlier process left unapplied and the update's receipt carries, still holds it for Resume."""
    _restart_after_abort(update, restart, update.sleep)
    if restart == "already applied":
        assert [row["id"] for row in update.sent] == ["saved-warm"]
        return
    [row] = update.workers.PENDING
    assert not update.sent and not restart_returns.awaited_update(row)
    assert budget_hold_fact(row)["reason"] == "owner_restart_hold"
    assert update.queue.resume_budget_paused_task("saved-warm")["error"] == "external_runs_unsettled"


@pytest.mark.parametrize(("restart", "reason"), [
    ("asked for since", "owner"), ("an earlier process left", "review"), ("already applied", "owner")])
def test_a_restart_after_abort_keeps_the_question_or_review_under_its_own_door(update, restart, reason):
    _restart_after_abort(update, restart, update.ask if reason == "owner" else
                         lambda: update.ask(review_binding="independent-review"))
    if restart == "already applied":
        [sent] = update.sent
        assert sent["_owner_wait_resume"]["wait_id"] == update.wait["wait_id"]
        return
    [row] = update.workers.PENDING
    assert not update.sent
    if restart == "asked for since":
        assert restart_returns.awaited_update(row) and row["_owner_wait_resume"]["wait_id"] == update.wait["wait_id"]
        assert row["_attempt"] == 1 and not budget_hold_fact(row)
    else:
        assert budget_hold_fact(row)["door"] == "owner_restart"
        assert row["_working_recovery"]["wait_id"] == update.wait["wait_id"]


@pytest.mark.parametrize("reader", [False, True])
def test_a_quiz_bound_sleep_returns_only_to_a_version_that_reads_quiz_words(update, reader):
    """The helper's work grew out of a late quiz answer. Its sleep is named once the version to be started is known to
    read those words; before that, and for a version that does not, it waits for Resume."""
    from ouroboros import delegate_restart_records as records
    from supervisor import update_quiz_turn as quiz

    update.task["metadata"][quiz.WINDOW] = 17
    assert update.stop(after=update.sleep) == []
    assert "saved-warm" not in records.return_task_names(records.RestartLook(update.root).decision())
    update.patch.setattr(quiz, "target_reads_quiz_interval", lambda _repo, commit: reader and commit == update.head)
    quiz.bind_apply_quiz_reader(update.head)
    task = update.start_next(phase="pending_boot_smoke", merge_commit=update.head)
    assert (budget_hold_fact(task) is None) == reader
    assert update.finalize()["finalized"]
    update.workers.assign_tasks()
    assert [row["id"] for row in update.sent] == ["saved-warm"] * reader


@pytest.mark.parametrize("saved", ["before", "after"])
@pytest.mark.parametrize(("session", "returns"), [
    ("another attempt's", False), ("another attempt's, unanswered", False), ("under another authority", False),
    ("with a standing fault", False), ("another attempt's, ended", True), ("a panel's, unanswered", True),
    ("another attempt's letter", False), ("a letter, unanswered", True), ("a letter with a standing fault", False)])
def test_a_confirmed_update_returns_a_sleep_only_over_sessions_that_are_its_own(
        tmp_path, monkeypatch, saved, session, returns):
    """The helper is a dead worker's retry and took over one session of that worker. Beside it stands one more. If that
    one can still ask or write and is not proven this attempt's, the sleep waits for Resume, early or late, and nobody
    touches the session. An ended one, or a start that a review panel answers for, is no obstacle. A letter to a linked
    Ouroboros is proven by its attempt and its link, with nothing standing against it."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_current import run

    update = _ManagedUpdate(tmp_path, monkeypatch, adopted="bound")
    if session != "with a standing fault":
        own = "authority" in session or session.startswith("a letter")
        update.open("beside", by=0 if own else 1, bound="unanswered" not in session, letter="letter" in session, **(
            {"authority_fingerprint": "f" * 64} if "authority" in session else
            {"source": "review_substrate"} if "panel" in session else {"ended": "succeeded"} if "ended" in session else {}))
    if "fault" in session:
        faulty = run(update.root, "beside" if "letter" in session else "own-quiet")
        assert custody.record_containment_fault(update.root, faulty, "cancel_unverified")
    if saved == "before":
        update.sleep()
    assert update.stop(**({} if saved == "before" else {"after": update.sleep})) == []
    update.start_next(phase="pending_boot_smoke", merge_commit=update.head)
    assert update.finalize()["finalized"]
    update.workers.assign_tasks()
    assert [row["_attempt"] for row in update.sent] == [2] * returns
    if not returns:
        [row] = update.workers.PENDING
        assert budget_hold_fact(row)["reason"] == "saved_sleep_recovery" and not restart_returns.awaited_update(row)
    assert not any(run(update.root, name).settled for name in ("first-session", "own-session", "own-quiet"))


@pytest.mark.parametrize("case", ["applied", "aborted", "unmarked", "other loss", "after cancel"])
def test_only_a_yielding_peer_observation_loss_allows_the_sender_to_return(update, case):
    """A lost link leaves the local question answerable. No return clears an incident or settles the letter."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_collection import record_observation_loss
    from ouroboros.delegate_custody_current import run

    update.open("letter", letter=True)
    letter = run(update.root, "letter")
    if case == "unmarked":
        assert custody.record_containment_fault(update.root, letter, "peer_observation_lost")
    else:
        if case == "after cancel":
            assert custody.record_containment_fault(update.root, letter, "cancel_unverified")
        # The observer still holds its earlier read when the cancellation lands.
        record_observation_loss(update.root, letter, peer_error=None if case == "other loss" else OSError("link paused"))
    fault = run(update.root, "letter").containment_fault
    assert fault["reason"] == {"after cancel": "cancel_unverified", "other loss": "run_absence_identity_unproven"}.get(
        case, "peer_observation_lost")
    assert update.stop(after=update.sleep) == []
    if case == "aborted":
        assert update.workers.open_repo_writer_admission_after_update_abort()
        update.serve()
    else:
        update.start_next(phase="pending_boot_smoke", merge_commit=update.head)
        assert update.finalize()["finalized"]
    update.workers.assign_tasks()
    if case in ("applied", "aborted"):
        [sender] = update.sent
        assert sender["_attempt"] == 1 and sender["_owner_wait_resume"]["wait_id"] == update.wait["wait_id"]
        assert sum("own-question" in str(row.get("content")) for row in update.first_prompt()) == 1
    else:
        [held] = update.workers.PENDING
        assert not update.sent and budget_hold_fact(held)["reason"] == "saved_sleep_recovery"
    kept = run(update.root, "letter")
    assert not kept.settled and kept.containment_fault == fault


@pytest.mark.parametrize(("adopted", "ending"), [
    ("bound", "confirmed"), ("bound", "given up"), ("bound", "refused first"), ("unbound", "confirmed"),
    ("unbound", "given up"), ("bound", "held")])  # my human's Resume waits for the engine's word about an unbound start
def test_a_returned_sleep_still_answers_for_the_session_it_took_over(tmp_path, monkeypatch, adopted, ending):
    """The update reserves the helper's next attempt before the sleep is saved, and the sleep brings back the present
    one. The reservation ends unused: the attempt keeps the session it took over from a dead worker, accepted or not
    yet, and the question it owes from it. No session is stopped or started anew."""
    from ouroboros import delegate_custody as custody, delegate_supervision as supervision
    from tests.test_delegate_plural_recovery import asks

    update = _ManagedUpdate(tmp_path, monkeypatch, adopted=adopted)
    owed = "first-session" if adopted == "bound" else "own-session"
    monkeypatch.setattr(supervision, "_loop_gateway", lambda _entry: None)
    monkeypatch.setattr("ouroboros.delegate_interactions._REPORTED_INTERACTIONS", {})
    wake = asks(update.ctx, owed, "which-path")["supervision_wake_id"]
    if ending == "refused first":  # an earlier stop reserved it too, and was refused before it ended anybody
        assert delegate_recovery.prepare_planned_restart_handoffs(
            update.root, update.workers.RUNNING, restart_transaction_id="refused", reserve_only=True) == {"saved-warm"}
    assert update.stop(after=update.sleep) == []
    record = delegate_recovery._read(update.root, "saved-warm")
    assert (record["status"], record["new_attempt"], record["displaced"]["new_attempt"]) == ("reserved", 3, 2)
    if ending == "given up":
        assert update.workers.open_repo_writer_admission_after_update_abort()
        update.serve()
    else:
        update.start_next(**({"phase": "applying_replace", "target_sha": "f" * 40} if ending == "held" else
                             {"phase": "pending_boot_smoke", "merge_commit": update.head}))
        update.finalize()
    update.workers.assign_tasks()
    if ending == "held":
        assert not update.sent and update.queue.resume_budget_paused_task("saved-warm")["ok"]
        update.workers.assign_tasks()
    [sent] = update.sent
    with monkeypatch.context() as patch:
        patch.setattr(custody, "reconcile_task_runs", lambda *_a, **_k: pytest.fail("a session was given up"))
        assert delegate_recovery.adopt_handoff(update.ctx, sent)["status"] == "adopted"
    record = delegate_recovery._read(update.root, "saved-warm")
    assert (record["status"], record["new_attempt"], record.get("displaced")) == ("adopted", 2, None)
    assert supervision._load_state(update.ctx, owed)["pending_wake"]["wake_id"] == wake


def test_a_question_the_update_saw_is_told_when_the_helper_cannot_read_its_sessions(update):
    """A letter wakes the returned helper while its own look at its sessions fails. The question of its session is
    still in its first prompt once, as of the look that let it start."""
    from ouroboros.owner_mailbox import write_owner_message

    assert update.stop(after=update.sleep) == []
    update.start_next(phase="pending_boot_smoke", merge_commit=update.head)
    assert update.finalize()["finalized"]
    update.workers.assign_tasks()
    write_owner_message(update.root, "Take the north trail", "saved-warm")
    told = [str(message["content"]) for message in
            update.first_prompt(unread=StoreBusy("contention"))[len(update.limit.messages):]]
    assert [text.count("own-question") for text in told if "own-question" in text] == [1], told
    assert any("own-question" in text and "as of 20" in text for text in told) and "panel-question" not in "".join(told)


@pytest.mark.parametrize("door", ["restart", "update", "restart after the word"])
def test_another_stop_before_a_tick_took_the_word_of_the_update_leaves_its_sleep_owing_it(update, door):
    """The new process is ended before its finalizer spoke, by a Restart I asked for or by the next stop of the same
    update, which an assisted merge makes. The sleep saved at the first stop still waits for the word, and the word
    said after the last start lets it go on. A word said before that Restart is found where it was written."""
    assert update.stop(after=update.sleep) == []
    first = restart_returns.awaited_update(update.start_next(phase="pending_boot_smoke", merge_commit=update.head))
    said = door == "restart after the word"
    assert not said or update.finalize()["finalized"]
    update.workers.WORKERS.clear()
    if door == "update":
        assert update.stop() == []
    else:
        restart_retention.prepare_restart_returns(update.root, {}, update.workers.PENDING, transaction_id="restart")
        update.queue.persist_queue_snapshot(reason="restart")
    second = restart_returns.awaited_update(update.restart())
    assert first and second and (first == second) == said
    if not said:
        update.workers.assign_tasks()
        assert not update.sent
        assert update.finalize()["finalized"]
    update.workers.assign_tasks()
    assert [row["_owner_wait_resume"]["wait_id"] for row in update.sent] == [update.wait["wait_id"]]


@pytest.mark.parametrize("fault", [False, True])
@pytest.mark.parametrize("restarted", [False, True])
def test_a_sleeping_conversation_is_asked_about_its_sessions_before_it_goes_on_beside_a_resolver(update, restarted, fault):
    """A conversation may start while a merge is being resolved, so the look at one an update's stop caught asleep
    comes then, in the process that stopped it and in one started since. No word can come before the merge lands:
    its own sessions alone decide, and one with a standing fault keeps it for Resume. Pooled work waits for the gate."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_current import run
    from supervisor import conversation_lane, update_merge

    if fault:
        assert custody.record_containment_fault(update.root, run(update.root, "own-quiet"), "cancel_unverified")
    assert update.stop(after=update.sleep) == []
    if restarted:
        update.start_next(phase="assisted_resolution", task_id="resolver")
    else:
        update.mark(phase="assisted_resolution", task_id="resolver")
        update.workers.handoff_repo_writer_admission(
            update_merge.assisted_writer_gate_reason(update_merge.active_update_tx()),
            replacing="managed_update:managed_update")
    for conversation in (False, True):
        update.patch.setattr(conversation_lane, "resumes_on_lane", lambda _row: conversation)
        [row] = update.workers.PENDING
        assert restart_returns.awaited_update(row) and not update.workers.repo_writer_task_allowed(row)
        restart_returns.settle_update_waits(update.queue)
    [row] = update.workers.PENDING
    assert not restart_returns.awaited_update(row) and update.workers.repo_writer_task_allowed(row)
    assert (budget_hold_fact(row) or {}).get("reason") == ("saved_sleep_recovery" if fault else None)


@pytest.mark.parametrize("ending", ["landed", "given up"])
def test_a_returned_sleep_owes_the_word_only_after_the_restart_that_lands_a_resolved_merge(update, ending):
    """The server restarted while the resolver works, and the gate keeps the sleep. Nothing is applied yet, so when
    the update is given up it goes on by its sessions alone. After the restart that lands the merge the word is owed."""
    from supervisor import update_merge

    assert update.stop(after=update.sleep) == []
    row = update.start_next(phase="assisted_resolution", task_id="resolver")
    update.workers.assign_tasks()
    assert not update.sent and restart_returns.awaited_update(row) and budget_hold_fact(row) is None
    if ending == "given up":
        assert update_merge.clear_update_tx()
    else:
        update.workers.WORKERS.clear()
        assert update.stop() == []
        row = update.start_next(phase="pending_boot_smoke", merge_commit=update.head)
        assert restart_returns.awaited_update(row) and update.finalize()["finalized"]
    update.workers.assign_tasks()
    assert [row["_owner_wait_resume"]["wait_id"] for row in update.sent] == [update.wait["wait_id"]]


@pytest.mark.parametrize(("start", "attempt", "returns"), [
    ({"adopted": False}, {}, False), ({"supervisor_ready": False}, {}, False), ({"served": "f" * 40}, {}, False),
    ({}, {"tx_attempt_id": "another"}, False), ({}, {"tx_attempt_id": "attempt"}, True),
    ({}, {"tx_attempt_id": "another", "outcome": "not_applied", "concluded_by": "executor"}, True),
    ({}, {"tx_attempt_id": ""}, True)])
def test_only_a_whole_start_of_the_very_update_that_stopped_the_work_gives_the_word(update, start, attempt, returns):
    """The new code is in place. A start that did not come up whole gives no word, nor does a server that runs another
    source than the update left, nor the marker of an update other than the one still open since the stop: the sleep
    waits for Resume. A concluded attempt, or one never bound to an update, is no objection."""
    from ouroboros.gateway import update_progress
    from supervisor import update_merge

    # Only a marker left to remove is finished without a ready supervisor, and it too reports an applied update.
    marker = {"phase": "pending_boot_smoke"} if "supervisor_ready" not in start else {
        "phase": update_merge.MARKER_CLEANUP_RETRY_PHASE, "gate_blocked_reason": "stash_marker_cleanup_failed",
        "gate_blocked_from_phase": "pending_boot_smoke"}
    assert update.stop(after=update.sleep) == []
    update.start_next(merge_commit=update.head, **marker)
    update.patch.setattr(update_progress, "_current", attempt and {
        "operation_id": "press", "generation": update_progress._generation(), "result": "restart_requested", **attempt})
    update.served = start.get("served", update.head)
    result = update.finalize(**{key: value for key, value in start.items() if key != "served"})
    assert result["finalized"] and result["observed"]["outcome"] == "applied"
    update.workers.assign_tasks()
    assert [row["id"] for row in update.sent] == ["saved-warm"] * returns
    assert returns or budget_hold_fact(update.workers.PENDING[0])["reason"] == "saved_sleep_recovery"


@pytest.mark.parametrize("missing", ["the wait", "the sessions", "the adoption", "the observer"])
def test_what_has_no_answer_yet_is_asked_again_at_the_next_tick(update, missing):
    """The tick waits for no store, and no answer yet is neither a permission nor a refusal; nor are sessions that
    nothing observes yet. Until something does, a look reads what is open and neither the task's past runs nor its
    contract. Once the wait has gone on an ordinary tick looks at no queue for it."""
    from ouroboros import delegate_custody_current, sleep_custody
    from ouroboros.store import _WAIT_BUDGET

    def unanswered(*_a, **_k):
        assert _WAIT_BUDGET.get() == 0
        raise StoreBusy("contention")

    assert update.stop(after=update.sleep) == []
    update.start_next(phase="pending_boot_smoke", merge_commit=update.head)
    assert update.finalize()["finalized"]
    with update.patch.context() as patch:
        patch.setattr(*{"the wait": (owner_wait, "restore_owner_wait_allowed", unanswered),
                        "the sessions": (sleep_custody, "observe_update_return", unanswered),
                        "the adoption": (delegate_recovery, "_path", lambda *_a: update.root),  # a folder has no text
                        "the observer": (sleep_custody, "_runtime", lambda _root: None)}[missing])
        if missing == "the observer":
            for module, name in ((delegate_custody_current, "task_snapshot"), (sleep_custody, "recorded_authority")):
                patch.setattr(module, name, lambda *_a, **_k: pytest.fail("nothing could observe the sessions yet"))
        update.workers.assign_tasks()
    [row] = update.workers.PENDING
    assert not update.sent and restart_returns.awaited_update(row) and budget_hold_fact(row) is None
    update.workers.assign_tasks()
    assert [row["id"] for row in update.sent] == ["saved-warm"]
    restart_returns.settle_update_waits(None)


@pytest.mark.parametrize("boot", [False, True])
@pytest.mark.parametrize("reason", ["owner", "review"])
@pytest.mark.parametrize("verified", [True, False])
def test_an_earlier_selection_keeps_a_late_wait_when_the_extension_fails(update, boot, reason, verified):
    """The update already named this task. A failure to write that name again cannot turn its wait into a round."""
    update.owes_word = False
    with update.patch.context() as patch:
        def late():
            assert "saved-warm" in delegate_recovery.active_restart_transaction(update.root)["return_ids"]
            update.ask(**({"review_binding": "independent-review"} if reason == "review" else {}))
            patch.setattr(restart_returns, "record_named_returns", lambda *_a, **_k: False)
            if not verified:
                patch.setattr(owner_wait, "prepare_owner_wait_handoffs", lambda *_a, **_k: set())

        assert update.stop(after=late) == []
    if boot:
        update.start_next(phase="pending_boot_smoke", merge_commit=update.head)
        assert update.finalize()["finalized"]
    else:
        assert update.workers.open_repo_writer_admission_after_update_abort()
        update.serve()
    update.workers.assign_tasks()
    assert load_task_result(update.root, "saved-warm")["owner_wait"]["state"] == "waiting"
    if not verified:
        [held] = update.workers.PENDING
        assert not update.sent and budget_hold_fact(held)["reason"] == "saved_work_hold"
        assert held["_working_recovery"]["wait_id"] == update.wait["wait_id"]
        return
    [sent] = update.sent
    wait = sent["_owner_wait_resume"]
    assert sent["_attempt"] == 1 and wait["reason"] == reason and wait["wait_id"] == update.wait["wait_id"]
    assert owner_wait.load_owner_wait(update.ctx, wait)["messages"] == update.limit.messages


@pytest.mark.parametrize(("obstacle", "ending"), [
    ("a busy store", "restart"), ("a busy store", "given up"), ("a receipt that takes no name", "restart"),
    ("a receipt that takes no name", "given up"), ("Panic", "a cold start"), ("my human's Pause", "given up")])
def test_a_late_park_the_update_could_not_name_waits_for_resume_in_its_own_attempt(update, obstacle, ending):
    """The update had named an older step of the helper and reserved its next attempt when the helper parked. The
    workers have ended, and the store cannot be read now, the receipt takes no more names, or Panic or my human's Pause
    came. The stop goes on at once. Nobody takes the older step in the park's place or starts another attempt, after a
    restart or when the update is given up here: Resume returns the helper from that very sleep."""
    from ouroboros import delegate_supervision as supervision, server_control
    from ouroboros.store import _WAIT_BUDGET
    from ouroboros.utils import utc_now_iso
    from tests.test_delegate_plural_recovery import asks

    update.patch.setattr(supervision, "_loop_gateway", lambda _entry: None)
    update.patch.setattr("ouroboros.delegate_interactions._REPORTED_INTERACTIONS", {})
    asks(update.ctx, "own-session", "which-path")  # the wake it owes is what the update reserves an attempt for
    read = owner_wait.load_task_result

    def busy(*args, **kwargs):
        if _WAIT_BUDGET.get() == 0:
            raise StoreBusy("contention")
        return read(*args, **kwargs)

    with update.patch.context() as patch:
        def late():
            assert delegate_recovery._read(update.root, "saved-warm")["new_attempt"] == 2
            if obstacle == "my human's Pause":
                fence, _ = owner_pause.install_fence(update.root, "saved-warm", request_id="pause-once")
                update.ask(pause={"fence_id": fence["fence_id"], "generation": 1, "root_task_id": "saved-warm",
                                  "external_runs": {"runs": [], "custody_read": "ok"}, "parked_at": utc_now_iso()})
                return
            update.sleep()
            patch.setattr(*{
                "a busy store": (owner_wait, "load_task_result", busy),
                "a receipt that takes no name": (restart_returns, "record_named_returns", lambda *_a, **_k: False),
                "Panic": (server_control, "_restart_stop_requested", True)}[obstacle])

        assert update.stop(after=late) == []
    if ending == "restart":
        update.start_next(phase="pending_boot_smoke", merge_commit=update.head)
        assert update.finalize()["finalized"]
    elif ending == "given up":
        assert update.workers.open_repo_writer_admission_after_update_abort()
        update.serve()
    else:
        update.boot()
    update.workers.assign_tasks()
    [row] = update.workers.PENDING
    assert not update.sent and row["_attempt"] == 1 and restart_retention.exact_pause_row(row)
    assert not (row.get("_owner_wait_resume") or row.get("_working_recovery"))
    if obstacle == "my human's Pause":
        assert owner_pause.fence_closed(owner_pause.read_fence(update.root, "saved-warm"))
        return
    assert budget_hold_fact(row)["reason"] == "saved_sleep_recovery"
    returned = update.queue.resume_budget_paused_task("saved-warm")
    assert returned["ok"], returned
    update.workers.assign_tasks()
    assert [(sent["id"], sent["_attempt"]) for sent in update.sent] == [("saved-warm", 1)]


@pytest.mark.parametrize("control", ["stop", "pause", "panic", "restart"])
def test_a_control_pressed_before_the_word_of_the_update_was_taken_keeps_its_force(update, control):
    """My human stops or pauses the returned helper before the update is confirmed, or presses Panic or Restart before a
    tick took that word. Nothing starts, and the row stays with the control that has it; a Restart leaves the question
    to the process that follows."""
    from ouroboros import server_control, server_restart
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.delegate_restart_records import RestartLook
    from supervisor.owner_pause_control import request_owner_pause

    assert update.stop(after=update.sleep) == []
    update.start_next(phase="pending_boot_smoke", merge_commit=update.head)
    if control == "stop":
        request_cancel(update.root, "saved-warm", reason="Stop", source="ui", requested_by="owner",
                       requested_stop_policy="immediate")
    elif control == "pause":
        assert request_owner_pause("saved-warm", request_id="press")["ok"]
    assert update.finalize()["finalized"]
    if control == "panic":
        update.patch.setattr(server_control, "_restart_stop_requested", True)
    elif control == "restart":
        [row], look = update.workers.PENDING, RestartLook(update.root)
        assert owner_wait.restore_owner_wait_allowed(update.root, row, boot_look=look)
        update.patch.setattr(server_restart, "DATA_DIR", update.root)
        update.patch.setattr(server_restart, "_OWNER_STOP_BEGAN", SimpleNamespace(is_set=lambda: True))
        assert not owner_wait.restore_owner_wait_allowed(update.root, row, boot_look=look), "only a boot looks past it"
    for _ in range(2):
        update.workers.assign_tasks()
    [row] = update.workers.PENDING
    assert not update.sent and bool(restart_returns.awaited_update(row)) == (control in ("panic", "restart"))
