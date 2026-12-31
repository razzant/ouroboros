"""Saved warm parks retain custody across restart selection and legacy handoffs.

Real checkpoint, worker-stop, snapshot, Resume and loop-restore owners; no live
provider or application process. Legacy carriers model the pre-fix stop output.
"""
from __future__ import annotations

import copy
import json
import threading
from types import SimpleNamespace

import pytest

from ouroboros import budget_pause, delegate_recovery, owner_pause, owner_wait
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.task_results import STATUS_RUNNING, STATUS_SCHEDULED, load_task_result, write_task_result
from supervisor import restart_retention
from supervisor.events_budget import budget_hold_fact
from tests._budget_pause_exact_helpers import _install_queue, _loop_ctx
from tests.test_restart_retention import _pool_events



def _park(root, workers, reason, *, direct=False, attempt=1, answered=False):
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


@pytest.mark.parametrize("opening", ["typed", "forwarded", "answer_with_a_file", "continued_on_its_own_drive",
                                     "own_initiative", "folder_in_metadata", "helper"])
def test_explicit_resume_returns_a_saved_sleep_to_its_own_sessions_question_once(tmp_path, monkeypatch, opening):
    """A session asked its author while a stop ended the author's worker. The binding taken from that worker's real
    context proves the session against the queue's own row, so one Resume lets the author read the question it has not
    seen, and its next sessions keep that authority. A reviewer's question beside it stays with its controller, and
    the engine is asked nothing."""
    from ouroboros import sleep_custody
    from ouroboros.agent import Env, OuroborosAgent
    from ouroboros.contracts.task_contract import attach_task_contract
    from ouroboros.delegate_collection import BodyRuntime
    from ouroboros.delegate_custody_current import run
    from ouroboros.gateways import claudexor
    from ouroboros.subagent_work_order import start_binding_fingerprints
    from supervisor.sleep_wake import wake_ready_sleepers
    from supervisor.worker_chat_lane import prepare_conversation_task
    from tests._run_wait_shared import held_run

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr("ouroboros.agent.build_llm_messages", lambda **_kw: ([], {}))
    admitted, direct = _opened_row(tmp_path, opening), opening == "answer_with_a_file"

    def started(row):
        """The context a worker builds from its own copy of the queue's ``row``."""
        row = copy.deepcopy(row)
        if row.get("_conversation_prepare"):
            prepare_conversation_task(SimpleNamespace(), row, tmp_path)
        drive = row.get("drive_root") or tmp_path
        worker = OuroborosAgent(Env(repo_dir=tmp_path, drive_root=type(tmp_path)(drive), budget_drive_root=tmp_path))
        return worker._prepare_task_context(row)[0]

    author = started(admitted)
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
    returned = queue.resume_budget_paused_task("saved-warm")
    assert returned["ok"] and body.requested == {"own-session"}, returned
    if opening == "continued_on_its_own_drive":  # what its first start read there is not read anew
        write_task_result(tmp_path, "earlier-work", "completed", result="corrected later: the south trail is shorter")
    assert start_binding_fingerprints(started(saved), "the order") == (order, authority)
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
    _, _, wait, _ = _park(tmp_path, workers, "owner_pause")
    selected = _handoff(tmp_path, workers, wait, legacy=legacy, ack=ack)
    with monkeypatch.context() as broken:
        def cannot_publish(*_a, **_k):
            raise OSError("controlled non-Project conversion failure")
        broken.setattr(restart_retention, "retain_owner_pause_park", cannot_publish)
        restored = _stop_boot(queue, workers, selected)
        assert not restored.get("_budget_pause")
        assert not restored.get("_project_admission_restore_hold")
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
