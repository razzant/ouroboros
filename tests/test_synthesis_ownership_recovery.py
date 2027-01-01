"""One synthesis owner: canonical progress, unsent recovery and publication-only retry."""
from __future__ import annotations

import contextlib
import copy
import json
import threading
from types import SimpleNamespace

import pytest

from ouroboros import agent_task_pipeline as pipeline, post_task_checkpoint as phase
from ouroboros import obligations, projects_registry as projects, task_store, terminal_projection
from ouroboros import usage_accounting as money
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.task_results import load_task_result, write_task_result
from supervisor import terminal_delivery
from tests._budget_pause_exact_helpers import _install_queue
from tests._dialogue import chat_rows
from tests._post_task_synthesis import _charge, _move, _rows, _stubbed_stages, room as _room
from tests.test_delegate_body_collection import _until

room = _room


@pytest.fixture
def work(tmp_path, monkeypatch):
    q, _state, _workers = _install_queue(tmp_path, monkeypatch)
    task = {"id": "synthesis", "root_task_id": "synthesis", "task_attempt": 1,
            "budget_drive_root": str(tmp_path), "type": "task"}
    write_task_result(tmp_path, task["id"], "failed", task_attempt=1, result="Preserved solve answer",
                      root_task_id=task["id"], root_phase_checkpoint={"post_task_synthesis": "pending_once"})
    env = SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path, drive_path=lambda rel: tmp_path / rel)
    calls = []
    monkeypatch.setattr(pipeline, "_pre_synthesis_usage_snapshot", lambda *a: {})
    monkeypatch.setattr(pipeline, "_record_task_facts", lambda *a: None)
    monkeypatch.setattr(pipeline, "_run_memory_fallback_draft", lambda *a: calls.append("fallback"))
    monkeypatch.setattr("ouroboros.post_task_evolution.maybe_promote", lambda *a: calls.append("promotion"))
    monkeypatch.setattr("ouroboros.llm.LLMClient", lambda: object())
    monkeypatch.setattr("ouroboros.memory.Memory", lambda **k: object())
    yield SimpleNamespace(root=tmp_path, env=env, task=task, calls=calls, q=q)
    _until(lambda: not phase.post_task_synthesis_in_flight(tmp_path, task["id"]))


def run(work, **kwargs):
    return pipeline._run_post_task_processing_async(work.env, work.task, {}, {},
        work.root / "logs", blocking=True, **kwargs)


def recover(work, **kwargs):
    return pipeline.recover_pending_root_post_task_synthesis(work.root, work.root,
        startup=False, owner_liveness=work.q.task_settlement_liveness,
        claim_guard=work.q.task_settlement_interlock, **kwargs)


def checkpoint(work):
    return load_task_result(work.root, work.task["id"], strict=True)["root_phase_checkpoint"]


def contention():
    from ouroboros.store import StoreBusy
    error = StoreBusy("controlled result publication contention", reason="contention")
    error.rollback_confirmed = True
    return error


@pytest.mark.parametrize("canonical", ["running", "paused", "completed"])
def test_child_pending_cannot_regress_canonical_phase_during_actual_copyback(work, canonical):
    from ouroboros.headless import copy_child_task_result
    from ouroboros.task_status import load_effective_task_result
    child = work.root / "child"
    saved = {"post_task_synthesis": canonical, "post_task_pause": {"payload_ref": {"sha256": "kept"}}}
    write_task_result(work.root, work.task["id"], "failed", child_drive_root=str(child),
                      root_phase_checkpoint=saved)
    write_task_result(child, work.task["id"], "failed", task_attempt=1,
        result="Child answer enriched", root_phase_checkpoint={"post_task_synthesis": "pending_once", "status": "pass"})
    viewed = load_effective_task_result(work.root, work.task["id"], materialize_artifacts=False)
    copied = copy_child_task_result(work.root, {**work.task, "drive_root": str(child)})
    for row in (viewed, copied):
        assert row["root_phase_checkpoint"]["post_task_synthesis"] == canonical
        assert row["root_phase_checkpoint"]["status"] == "pass"  # the child's checkpoint was applied, its phase not
    # Same attempt, contrary failed words: the settled ending stays whole and the child's row stays retrievable (#3929).
    assert copied["result"] == viewed["result"] == "Preserved solve answer"
    [kept] = copied["late_attempt_results"]
    rejected = json.loads(read_actor_source_bytes(work.root, work.task["id"], kept["source_ref"]))
    assert rejected["result"] == "Child answer enriched"
    assert checkpoint(work)["post_task_pause"] == saved["post_task_pause"]


def test_unconfirmed_running_publication_never_enters_stages_and_recovers_once(work, monkeypatch):
    writer = phase.write_task_result
    def busy(*args, **kwargs):
        if kwargs.get("root_phase_checkpoint", {}).get("post_task_synthesis") == "running":
            raise contention()
        return writer(*args, **kwargs)
    monkeypatch.setattr(phase, "write_task_result", busy)
    with pytest.raises(type(contention())):
        run(work)
    assert work.calls == [] and checkpoint(work)["post_task_synthesis"] == "pending_once"
    assert not phase.post_task_synthesis_in_flight(work.root, work.task["id"])
    monkeypatch.setattr(phase, "write_task_result", writer)
    assert recover(work) == 1
    _until(lambda: checkpoint(work)["post_task_synthesis"] == "completed")
    _until(lambda: not phase.post_task_synthesis_in_flight(work.root, work.task["id"]))
    assert work.calls == ["fallback", "promotion"]
    assert recover(work) == 0


@pytest.mark.parametrize("at", ["snapshot", "thread"])
def test_unstarted_preparation_exception_leaves_no_physical_reservation(work, monkeypatch, at):
    def fail(*a, **k):
        raise RuntimeError("controlled pre-worker failure")
    if at == "snapshot":
        monkeypatch.setattr(pipeline, "_pre_synthesis_usage_snapshot", fail)
    else:
        monkeypatch.setattr(pipeline.threading, "Thread", lambda *a, **k: SimpleNamespace(start=fail))
    with pytest.raises(RuntimeError, match="pre-worker"):
        pipeline._run_post_task_processing_async(work.env, work.task, {}, {}, work.root / "logs")
    assert not phase.post_task_synthesis_in_flight(work.root, work.task["id"])
    assert work.calls == []


def test_final_publication_retries_only_the_computed_result_with_locks_released(work, monkeypatch):
    writer, final_writes, pauses = phase.write_task_result, [], []
    def write(*args, **kwargs):
        if kwargs.get("root_phase_checkpoint", {}).get("post_task_synthesis") == "completed":
            final_writes.append(True)
            if len(final_writes) == 1:
                raise contention()
        return writer(*args, **kwargs)
    def wait(_seconds):
        assert phase.POST_TASK_SYNTHESIS_LOCK.acquire(blocking=False)
        phase.POST_TASK_SYNTHESIS_LOCK.release()
        assert phase._CHECKPOINT_WRITE_LOCK.acquire(blocking=False)
        phase._CHECKPOINT_WRITE_LOCK.release()
        assert phase.post_task_synthesis_in_flight(work.root, work.task["id"])
        pauses.append(True)
    monkeypatch.setattr(phase, "write_task_result", write)
    monkeypatch.setattr(pipeline.time, "sleep", wait)
    run(work)
    assert final_writes == [True, True] and pauses == [True]
    assert work.calls == ["fallback", "promotion"]
    assert checkpoint(work)["post_task_synthesis"] == "completed"
    assert load_task_result(work.root, work.task["id"])["result"] == "Preserved solve answer"


def test_acceptance_enrichment_during_paid_work_does_not_disown_its_final_checkpoint(work, monkeypatch):
    def promote(*a, **k):
        work.calls.append("promotion")
        current = checkpoint(work)
        write_task_result(work.root, work.task["id"], "failed",
            root_phase_checkpoint={**current, "phase": "task_acceptance", "status": "pass", "pass_index": 3})
    monkeypatch.setattr("ouroboros.post_task_evolution.maybe_promote", promote)
    run(work)
    assert checkpoint(work)["post_task_synthesis"] == "completed"
    assert checkpoint(work)["status"] == "pass" and checkpoint(work)["pass_index"] == 3
    assert work.calls.count("promotion") == 1


@pytest.mark.parametrize("ending", ["stop", "unconfirmed_write", "permission"])
def test_final_publication_debt_keeps_paid_results_without_retrying_unknown_writes(work, monkeypatch, ending):
    stopped, attempts = threading.Event(), []
    writer = phase.write_task_result
    def write(*args, **kwargs):
        if kwargs.get("root_phase_checkpoint", {}).get("post_task_synthesis") == "completed":
            attempts.append(True)
            if ending == "permission":
                raise PermissionError("publication unavailable")
            error = contention()
            if ending == "stop":
                stopped.set()
            else:
                error.rollback_confirmed = False
            raise error
        return writer(*args, **kwargs)
    monkeypatch.setattr(phase, "write_task_result", write)
    run(work, stop_requested=stopped.is_set)
    assert attempts == [True] and work.calls == ["fallback", "promotion"]
    assert checkpoint(work)["post_task_synthesis"] == "running"
    assert not phase.post_task_synthesis_in_flight(work.root, work.task["id"])
    assert load_task_result(work.root, work.task["id"])["result"] == "Preserved solve answer"


def test_new_attempt_during_phase_cannot_receive_the_previous_attempts_final(work, monkeypatch):
    from ouroboros.task_store import patch_document
    def promote(*a, **k):
        patch_document(work.root, work.task["id"], lambda current: {**current, "task_attempt": 2})
    monkeypatch.setattr("ouroboros.post_task_evolution.maybe_promote", promote)
    run(work)
    assert checkpoint(work)["post_task_synthesis"] == "running"
    assert not phase.post_task_synthesis_in_flight(work.root, work.task["id"])


def test_stale_original_callback_cannot_start_current_attempts_phase(work):
    from ouroboros.task_store import patch_document
    patch_document(work.root, work.task["id"], lambda current: {**current, "task_attempt": 2})
    with pytest.raises(phase.PostTaskCheckpointChanged):
        run(work)
    assert checkpoint(work)["post_task_synthesis"] == "pending_once" and not work.calls
    assert not phase.post_task_synthesis_in_flight(work.root, work.task["id"])
    # The admitted worker's carrier uses _attempt while its result uses task_attempt.
    work.task.pop("task_attempt")
    work.task["_attempt"] = 2
    run(work)
    assert checkpoint(work)["post_task_synthesis"] == "completed"


@pytest.mark.parametrize("direct", [False, True])
def test_real_agent_start_record_allows_the_original_unstamped_task_to_finish(work, monkeypatch, direct):
    import queue
    from ouroboros.agent import OuroborosAgent

    task = {"id": "real-start", "root_task_id": "real-start", "type": "task", "chat_id": 0,
            "text": "Finish the admitted work", "_is_direct_chat": direct}
    if not direct:
        task["_attempt"] = 2
    actor = SimpleNamespace(env=work.env, _task_started_ts=1_800_000_000.0)
    OuroborosAgent._persist_running_record(actor, task)
    started = load_task_result(work.root, task["id"], strict=True)
    assert started["started_at"] and "started_at" not in task
    assert started["task_attempt"] == (0 if direct else 2)
    monkeypatch.setattr(pipeline, "in_worker_process", lambda: not direct)
    pipeline.emit_task_results(work.env, None, None, [], task, "Actual completed answer", {"rounds": 1},
        {"tool_calls": [], "reasoning_notes": []}, actor._task_started_ts, work.root / "logs", event_queue=queue.Queue())
    stored = load_task_result(work.root, task["id"], strict=True)
    assert stored["root_phase_checkpoint"]["post_task_synthesis"] == "completed"
    assert stored["result"] == "Actual completed answer"
    assert work.calls == ["fallback", "promotion"]
    assert not phase.post_task_synthesis_in_flight(work.root, task["id"])


@pytest.fixture
def recovery(room, monkeypatch):
    room.q, _, _ = _install_queue(room.root, monkeypatch)
    room.calls = []
    _stubbed_stages(monkeypatch, room.calls)
    # Keep the real claim and checkpoint writes, finishing them before the next pass.
    dispatch = pipeline._run_post_task_processing_async
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async",
                        lambda *a, **kw: dispatch(*a, **{**kw, "blocking": True}))
    return room


def test_stop_can_finish_over_a_legacy_naming_refresh_without_synthesis(recovery):
    root, tid, events = recovery.root, "stop-harvest", []
    write_task_result(root, tid, "running", task_attempt=0,
                      root_phase_checkpoint={"post_task_synthesis": "refresh"})
    task = {"id": tid, "type": "task", "_is_direct_chat": True, "chat_id": 1,
            "_execution_owner": {"task_id": tid, "task_attempt": 0}}
    reason = pipeline.REASON_OWNER_REQUESTED_FINALIZATION
    usage = {"reason_code": reason, "execution_status": "infra_failed", "terminal_origin": "host_notice"}
    env = SimpleNamespace(drive_root=root, repo_dir=root, drive_path=root.joinpath)
    pipeline.emit_task_results(env, None, None, events, task, "Stopped", usage, {"tool_calls": []},
                               0.0, root / "logs", ctx=SimpleNamespace(_skip_post_task_synthesis=True))
    row = load_task_result(root, tid, strict=True)
    assert (row["status"], row["task_attempt"], row["reason_code"]) == ("failed", 0, reason)
    assert row["result"] == "Stopped"
    assert [e["status"] for e in events if e["type"] == "task_done"] == ["failed"]
    did = terminal_delivery.delivery_id_for(tid, "Stopped")
    assert terminal_delivery.terminal_answer_receipts(root, tid)["owed_delivery_ids"] == [did]
    assert not row.get("root_phase_checkpoint") and tid not in obligations.members(root, "project_letters")
    assert recover(recovery) == 0
    assert recovery.calls == ["facts"]


def _legacy_ending(root, tid, status="completed"):
    task = {"id": tid, "type": "task", "_attempt": 1, "project_id": "plot", "chat_id": 1}
    usage = {"rounds": 1, "terminal_origin": "model_final"}
    if status == "failed":
        usage.update(execution_status="infra_failed", reason_code="task_exception")
    row = pipeline._store_task_result(SimpleNamespace(drive_root=root, repo_dir=root), task,
                                      "Harvest report.", usage, {"tool_calls": [], "reasoning_notes": []})
    assert row["status"] == status and row["root_phase_checkpoint"]["project_result"] is None
    assert tid in obligations.members(root, "project_letters")
    # Reproduce the checkpoint left on disk by the old writer, keeping the accepted ending and its debt.
    return write_task_result(root, tid, status, root_phase_checkpoint={
        **row["root_phase_checkpoint"], "post_task_synthesis": "refresh"})


def test_unknown_owner_cannot_start_legacy_synthesis(recovery):
    root, tid = recovery.root, "unconfirmed"
    _legacy_ending(root, tid)
    pipeline.recover_pending_root_post_task_synthesis(root, startup=False, owner_liveness=lambda _: None)
    assert not recovery.calls
    checkpoint = load_task_result(root, tid, strict=True)["root_phase_checkpoint"]
    assert checkpoint["post_task_synthesis"] == "refresh"


@pytest.mark.parametrize("status,paid,startup", [
    ("completed", False, False), ("failed", False, True), ("completed", True, False),
])
def test_recovery_records_the_moved_result_once_and_waits_for_the_answer(recovery, status, paid, startup):
    root, tid = recovery.root, "harvest"
    _charge(root, tid, synthesis=paid)
    old = _legacy_ending(root, tid, status)
    _move(root, tid)
    did = terminal_delivery.delivery_id_for(tid, old["result"])
    event = {"task_id": tid, "chat_id": recovery.chat, "resolved_chat_id": recovery.chat,
             "task_attempt": 1, "text": old["result"], "delivery_id": did, "terminal_origin": "model_final"}
    assert terminal_delivery.register_pending_delivery(root, event)
    recovered = pipeline.recover_pending_root_post_task_synthesis(root) if startup else recover(recovery)
    checkpoint = load_task_result(root, tid, strict=True)["root_phase_checkpoint"]
    # An empty synthesis ledger does not exclude prior unmetered work.
    assert checkpoint["post_task_synthesis"] == "degraded" and checkpoint.get("post_task_stop_reason")
    assert recovered == 1 and not recovery.calls
    assert not recovery.sent and tid in obligations.members(root, "terminal_projection")
    assert terminal_delivery.terminal_answer_receipts(root, tid)["owed_delivery_ids"] == [did]
    assert terminal_delivery.register_delivery(root, did, emitted=event, strict=True)
    for _ in range(2):
        terminal_projection.reconcile_terminal_projections(root)
        assert recover(recovery) == 0

    row = load_task_result(root, tid, strict=True)
    assert (row["status"], row["result"], row["terminal_time"]) == (status, old["result"], old["terminal_time"])
    assert row["root_phase_checkpoint"]["post_task_synthesis"] == checkpoint["post_task_synthesis"]
    assert not recovery.calls
    assert len(money.read_usage_records(root)) == 1
    assert terminal_delivery.terminal_answer_receipts(root, tid)["state"] == "delivered"
    marker = row["canonical_terminal_projection"]
    assert marker["main_disposition"] == "delivered" and marker["chat_id"] == recovery.chat
    assert [e["terminal_projection_token"] for e in recovery.sent] == [marker["token"]]
    assert [c["chat_id"] for c in chat_rows(root) if c.get("type") == "task_summary"] == [recovery.chat]
    assert [r["task_id"] for r in _rows()] == [tid] and not _rows("plot")
    assert projects.get_project(root, "garden")["last_task_result_id"] == tid
    for debt in ("project_letters", "synthesis", "terminal_projection"):
        assert tid not in obligations.members(root, debt)


@pytest.mark.parametrize("case", ["unknown_phase", "missing_mark", "missing_origin", "missing_debt", "wrong_attempt"])
def test_recovery_requires_the_literal_phase_and_matching_placement_authority(recovery, case):
    root, tid = recovery.root, "crop"
    phase = _legacy_ending(root, tid)["root_phase_checkpoint"]
    if case == "unknown_phase":
        phase["post_task_synthesis"] = "refreshing"
    elif case == "missing_mark":
        del phase["project_result"]
    elif case == "missing_origin":
        task_store.patch_document(root, tid, lambda row: {
            k: v for k, v in row.items() if k != "canonical_terminal_projection_origin"})
    elif case == "missing_debt":
        obligations.remove(root, "project_letters", tid)
    else:
        debt = obligations.members(root, "project_letters")[tid]
        obligations.add(root, "project_letters", tid, {**debt, "attempt": {**debt["attempt"], "task_attempt": 2}})
    write_task_result(root, tid, "completed", root_phase_checkpoint=phase)
    before = obligations.members(root, "project_letters")
    assert recover(recovery) == 0
    assert load_task_result(root, tid, strict=True)["root_phase_checkpoint"] == phase
    assert obligations.members(root, "project_letters") == before
    assert not recovery.calls and not recovery.sent and not _rows("plot")


@pytest.mark.parametrize(("state", "source", "category"), [
    ("dispatched", "memory_fallback", "consolidation"),
    ("settled", "post_task_synthesis", "post_task"),
    ("unresolved", "scratchpad_consolidation", "consolidation"),
])
def test_legacy_pending_with_actual_paid_facts_is_never_replayed(work, source, category, state):
    held = money.reserve_attempt(money.AttemptRequest(model="test", provider="test", task_id=work.task["id"],
        root_task_id=work.task["id"], drive_root=work.root, category=category, source=source, reservation_usd=0))
    money.mark_dispatched(held)
    if state == "settled":
        money.settle_attempt(held, {}, cost_usd=0, cost_final=True)
    elif state == "unresolved":
        money.mark_unresolved(held, "transport_outcome_unknown")
    assert recover(work) == 1
    assert work.calls == [] and checkpoint(work)["post_task_synthesis"] == "degraded"
    assert checkpoint(work)["post_task_stop_reason"] == "owner_ended_indeterminate_post_task"
    assert len(money.read_usage_records(work.root)) == 1
    assert recover(work) == 0


def test_a_positively_unrun_release_does_not_remove_synthesis_recovery(work):
    held = money.reserve_attempt(money.AttemptRequest(model="test", provider="test", task_id=work.task["id"],
        root_task_id=work.task["id"], drive_root=work.root, category="post_task", source="post_task_synthesis",
        reservation_usd=0))
    money.release_attempt(held, "not_sent")
    assert recover(work) == 1
    _until(lambda: checkpoint(work)["post_task_synthesis"] == "completed")
    assert work.calls == ["fallback", "promotion"]


@pytest.mark.parametrize("case", ["busy", "reserved", "other_attempt", "paid", "unknown", "wrap_up", "hardened", "retry"])
def test_stop_settlement_matches_the_physical_phase_and_keeps_an_unconfirmed_stop(work, monkeypatch, case):
    from ouroboros import cancel_intents as stops
    from tests._cancel_intents_shared import _write_root_retry_pair

    root, tid = work.root, work.task["id"]
    target = tid
    if case == "retry":
        target = "first"
        _write_root_retry_pair(root, target, tid, new_status="failed")
    policy = stops.STOP_POLICY_FINALIZE if case in ("wrap_up", "hardened") else stops.STOP_POLICY_IMMEDIATE
    stops.request_cancel(root, target, source="http_cascade", scope="cascade", allow_settled_target=True,
                         requested_stop_policy=policy)
    if case == "hardened":
        stops.request_cancel(root, tid, source="http_single", requested_stop_policy=stops.STOP_POLICY_IMMEDIATE)
    if case == "paid":
        _charge(root, tid, synthesis=True)
    if case == "unknown":
        def unavailable(*_):
            raise OSError("Unreadable usage ledger")
        monkeypatch.setattr(phase, "post_task_dispatch_evidence", unavailable)

    def retire():
        return stops.settle_intent(root, target, outcome=stops.SETTLED_CANCELLED, allow_cascade_scope=True)

    if case == "reserved":
        key = phase.reserve_post_task_synthesis(root, tid)
        try:
            with pytest.raises(RuntimeError, match="still owns"):
                retire()
            assert stops.active_intent(root, target, strict=True)
            assert checkpoint(work)["post_task_synthesis"] == "pending_once"
        finally:
            phase.release_post_task_synthesis(key)
    if case in ("busy", "other_attempt"):
        patch = task_store.patch_document

        def race(drive, key, update, **kwargs):
            assert phase.post_task_synthesis_in_flight(root, tid)
            assert stops.active_intent(root, target, strict=True)
            if case == "busy":
                raise contention()
            patch(drive, key, lambda row: {**row, "task_attempt": 2})
            return patch(drive, key, update, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(task_store, "patch_document", race)
            with pytest.raises(type(contention()) if case == "busy" else phase.PostTaskCheckpointChanged):
                retire()
        assert checkpoint(work)["post_task_synthesis"] == "pending_once"
        assert stops.active_intent(root, target, strict=True)
        assert not phase.post_task_synthesis_in_flight(root, tid)
        if case == "other_attempt":
            return
    assert retire() and not stops.active_intent(root, target, strict=True)
    if case == "wrap_up":
        assert checkpoint(work)["post_task_synthesis"] == "pending_once"
    else:
        assert checkpoint(work)["post_task_synthesis"] == "degraded"
        assert checkpoint(work)["post_task_stop_reason"] == (
            "owner_ended_indeterminate_post_task" if case in ("paid", "unknown")
            else "owner_stopped:skipped=memory_fallback_draft,promotion")
        assert recover(work) == 0 and not work.calls


def test_unreadable_legacy_dispatch_history_keeps_debt_without_a_paid_retry(work, monkeypatch):
    from ouroboros import usage_store
    from ouroboros.usage_ledger import UsageLedgerCorrupt
    monkeypatch.setattr(usage_store, "read", lambda *args: (_ for _ in ()).throw(UsageLedgerCorrupt("test corrupt")))
    assert recover(work) == 0
    assert checkpoint(work)["post_task_synthesis"] == "pending_once" and work.calls == []


@pytest.mark.parametrize("liveness", [True, None])
def test_live_or_unknown_physical_owner_prevents_recovery_even_after_paid_phase(work, liveness):
    phase.set_root_post_task_checkpoint(work.env, work.task, "running")
    assert pipeline.recover_pending_root_post_task_synthesis(work.root, startup=False,
        owner_liveness=lambda _tid: liveness) == 0
    assert checkpoint(work)["post_task_synthesis"] == "running" and work.calls == []


def test_startup_revival_never_degrades_an_inprocess_owner(work):
    phase.set_root_post_task_checkpoint(work.env, work.task, "running")
    key = phase.reserve_post_task_synthesis(work.root, work.task["id"])
    try:
        assert pipeline.recover_pending_root_post_task_synthesis(work.root) == 0
        assert checkpoint(work)["post_task_synthesis"] == "running"
    finally:
        phase.release_post_task_synthesis(key)


def test_newer_phase_write_wins_exact_phase_cas_and_periodic_recovery_keeps_it(work, monkeypatch):
    writer, changed = phase.write_task_result, []
    stopped = {"post_task_synthesis": "degraded",
               "post_task_stop_reason": "owner_stopped:skipped=memory_fallback_draft,promotion"}
    def race(*args, **kwargs):
        if kwargs.get("root_phase_checkpoint", {}).get("post_task_synthesis") == "running" and not changed:
            changed.append(True)
            writer(work.root, work.task["id"], "failed", root_phase_checkpoint=stopped)
        return writer(*args, **kwargs)
    monkeypatch.setattr(phase, "write_task_result", race)
    with pytest.raises(phase.PostTaskCheckpointChanged):
        run(work)
    before = copy.deepcopy(checkpoint(work))
    assert recover(work) == 0
    assert checkpoint(work) == before and before["post_task_stop_reason"] == stopped["post_task_stop_reason"]
    assert work.calls == []


def test_closed_generation_cannot_claim_a_late_recovery(work):
    stopped = threading.Event()
    @contextlib.contextmanager
    def guard(stop):
        stopped.set()
        yield not stop()
    assert pipeline.recover_pending_root_post_task_synthesis(work.root, startup=False,
        owner_liveness=lambda _tid: False, claim_guard=guard, stop_requested=stopped.is_set) == 0
    assert checkpoint(work)["post_task_synthesis"] == "pending_once" and work.calls == []


def test_blocked_checkpoint_cost_does_not_block_queue_owner_observation(work, monkeypatch):
    from supervisor import state
    entered, release, errors = threading.Event(), threading.Event(), []
    original = state.reconstruct_task_cost
    def cost(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)
    monkeypatch.setattr(state, "reconstruct_task_cost", cost)
    def finish():
        try:
            phase.set_root_post_task_checkpoint(work.env, work.task, "completed")
        except BaseException as exc:
            errors.append(exc)
    writer = threading.Thread(target=finish)
    writer.start()
    observed = threading.Event()
    def control():
        work.q.task_settlement_liveness(work.task["id"])
        with work.q._queue_lock:
            assert not phase.post_task_synthesis_in_flight(work.root, work.task["id"])
            observed.set()
    reader = threading.Thread(target=control)
    try:
        assert entered.wait(3)
        reader.start()
        assert observed.wait(3), "control waited on another phase's final-cost publication"
        assert not release.is_set()
    finally:
        release.set()
        writer.join(10)
        if reader.ident is not None:
            reader.join(10)
    assert not errors and not writer.is_alive() and not reader.is_alive()
