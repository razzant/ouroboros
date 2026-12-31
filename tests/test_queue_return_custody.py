"""Interrupted publications through the import and restore readers, with synthetic state and no workers."""
from __future__ import annotations

import pytest

from ouroboros import working_checkpoint
from ouroboros.budget_pause import exact_pause_marker
from ouroboros.owner_continue import binding_sha, successor_id
from ouroboros.task_results import load_task_result
from ouroboros.work_stop import (
    SELECTION_KEY, archive_source_state, continuation_refusal, current_stop, interrupted_selection, resume_selection,
)
from supervisor import queue, queue_return, queue_transfer, restart_retention
from supervisor.queue_transitions import pending_member_replay_safe
from tests._budget_pause_exact_helpers import _loop_ctx
from tests._queue_transfer import (
    ALIVE, INTENT, SNAP, _pause, _pending, _read, _restore, _results, _save, _second_attempt, _switch, _task,
    _verified_return, _write,
)
from tests._queue_transfer import profile as profile
from tests._queue_transfer import root as root


def _refused(root, reason):
    packet = root / queue_transfer.PACKET_REL
    initial, active = (packet / SNAP).read_bytes(), queue_transfer.read_inputs(root)
    with pytest.raises(ValueError, match=reason):
        queue_return.before_restore(root)
    assert (packet / SNAP).read_bytes() == initial and queue_transfer.read_inputs(root) == active
    assert not (packet / "returning").exists()


@pytest.mark.parametrize("receipted", [False, True])
def test_prepared_successor_returns_to_the_same_publisher(root, monkeypatch, receipted):
    from supervisor.continuation_admission import _replay

    # 7.14.0 saved the digest before the receipt and could lose the publication that removed it.
    pred, nonce = "prior", "same-press"
    tid = successor_id(pred, nonce)
    billing = {"billing_group_id": pred, "billing_group_limit_usd": 9, "billing_group_limit_source": "legacy_default"}
    binding = {"verb": "continue", "binding_version": 1, "predecessor_task_id": pred, "successor_task_id": tid,
               "action_nonce": nonce, "cause": "interrupted", "chat_id": 1, "project_id": "", **billing}
    binding["admission_token"] = "continue:" + binding_sha(binding)[:40]
    claim = {"successor_task_id": tid, "state": "bound", "action_nonce": nonce, "binding": binding,
             "binding_sha256": binding_sha(binding)}
    admission = {"binding": binding, "binding_sha256": binding_sha(binding), "held": False, "by": {}}
    link = {"predecessor_task_id": pred, "admission": admission, **billing}
    metadata = {"continuation": link, "billing_group": billing}
    task = _task(tid, _admission_owner_token=binding["admission_token"], _continuation_prepared=binding_sha(binding),
                 metadata=metadata, delegation_role="root")
    _save(root, task)
    with pytest.raises(ValueError, match="_continuation_prepared"):
        queue_transfer.freeze(root, intent=INTENT)
    packet = _switch(root)
    _save(root, task)
    prior = {"status": "interrupted", "chat_id": 1, "billing_group": billing, "continued_by": claim}
    child = {"metadata": metadata, "chat_id": 1, "root_task_id": tid, "continuation_admission": admission}
    if receipted:
        _results(root, **{tid: child})
    for wrong in ({"action_nonce": "new-press"}, {"binding_sha256": "b" * 64}, {"successor_task_id": "other"}):
        _results(root, prior={**prior, "continued_by": {**claim, **wrong}})
        _refused(root, "Continue")
    _results(root, prior=prior)
    for wrong in ({"_continuation_prepared": "a" * 64}, {"admitted_dispatch": "possible"},
                  {"metadata": {**metadata, "billing_group": {**billing, "billing_group_limit_usd": 99}}},
                  {"_admission_owner_token": "another"}):
        _save(root, {**task, **wrong})
        _refused(root, "Continue")
    _save(root, task)
    _verified_return(root, _read(packet / "receipt")["step"])
    held = _restore(root, monkeypatch, "", tid)[tid]
    assert held["_continuation_prepared"] == binding_sha(binding)
    assert pending_member_replay_safe(queue, held)[1] == "continuation_publication_unconfirmed"
    assert bool(load_task_result(root, tid)) is receipted
    published = _replay(queue, pred, nonce, tid)
    assert published["ok"] and published["held"] and published["recovered"] is not receipted
    assert queue.PENDING == [held] and "_continuation_prepared" not in held and current_stop(held)
    assert load_task_result(root, tid)["continuation_admission"] == admission
    assert load_task_result(root, pred)["continued_by"]["state"] == "admitted"


@pytest.mark.parametrize("before", [None, {"dev": 1, "inode": 2, "mtime_ns": 3, "ctime_ns": 4, "size": 5}])
def test_received_stop_while_away_only_extends_to_hidden_work(root, monkeypatch, before):
    # No stop command or flag. A boot has already acknowledged the input it applied to its own queue.
    state = root / "state/state.json"
    if before:
        _write(state, {"panic_ingress_receipt": before})
    packet = _switch(root, _task("hidden"))
    _save(root, _task("after"))
    _results(root, hidden={}, after={})
    after = {"dev": 1, "inode": 8, "mtime_ns": 3, "ctime_ns": 4, "size": 5}
    _write(state, {"panic_ingress_receipt": after, "_recovery": {"unconfirmed": ["panic_ingress_receipt"]}})
    _refused(root, "Panic")
    if before:
        _write(state, {})
        _refused(root, "Panic")
    _write(state, {"panic_ingress_receipt": after})
    original = state.read_bytes()
    _verified_return(root, _read(packet / "receipt")["step"])
    assert state.read_bytes() == original
    returned = _restore(root, monkeypatch, "", "hidden", "after")
    assert current_stop(returned["hidden"])["release"] == "owner"
    assert current_stop(returned["after"])["door"] == "app_stop"
    assert load_task_result(root, "hidden")["resource_limit"]["release"] == "owner"


def test_a_receipt_landing_during_the_join_invalidates_its_plan(root, monkeypatch):
    packet = _switch(root, _task("job"))
    _results(root, job={})
    apply = queue_return._move_all
    state = root / "state/state.json"

    def change(folder, moves):
        apply(folder, moves)
        if not state.exists():
            _write(state, {"panic_ingress_receipt": {"dev": 1, "inode": 2, "mtime_ns": 3, "ctime_ns": 4, "size": 5}})

    monkeypatch.setattr(queue_return, "_move_all", change)
    _verified_return(root, _read(packet / "receipt")["step"])
    assert current_stop(_pending(root)["job"])["release"] == "owner"


def test_stopped_running_helper_keeps_its_selection_only_as_history(root, monkeypatch):
    from supervisor.ended_work_helpers import _resumed_when_stopped

    _switch(root)
    agent, context = _loop_ctx(root, "helper")
    agent.root_task_id = "parent"
    assert working_checkpoint.save_round(context, "post_batch")
    lineage = {"root_task_id": "parent", "parent_task_id": "parent", "delegation_role": "subagent"}
    selection = resume_selection({"root_task_id": "parent", "fence_id": "budget"}, selected_by="owner",
                                 selected_at="then", by={"actor": "owner"})
    task = _task("helper", admitted_dispatch="possible", _resume_selection=selection, **lineage)
    _save(root, running=[{"id": "helper", "task": task, "attempt": 1}],
          budget_root_fences=[{"root_task_id": "parent", "status": "paused", "fence_id": "budget"}])
    _write(root / "state" / ALIVE, {"generation": "snapshot", "heartbeats": {"helper": None}})
    _results(root, parent={"status": "completed"}, helper={"status": "running", "task_attempt": 2, **lineage})
    _refused(root, "attempt")
    _results(root, helper={"status": "running", "task_attempt": 1, **lineage})
    queue_return.before_restore(root)
    joined = queue_transfer.read_inputs(root)
    assert SELECTION_KEY not in joined.snapshot["running"][0]["task"]
    assert SELECTION_KEY not in joined.dispatch["members"]["helper"]
    held = _restore(root, monkeypatch, "", "helper")["helper"]
    assert interrupted_selection(held) == {**selection, "source_task_id": "helper", "from_attempt": 1}
    assert _resumed_when_stopped(held, {})
    assert not _resumed_when_stopped({**held, "_working_recovery": {**held["_working_recovery"], "from_attempt": 2}}, {})


@pytest.mark.parametrize("settled", [False, True])
def test_request_only_pause_returns_to_its_archive_duty(root, monkeypatch, settled):
    from ouroboros.budget_pause import RESTORE_REFUSAL_SOURCE_MISSING
    from ouroboros.work_stop import refuse_continuation

    request = {"pause_id": "request", "state": "pausing", "task_attempt": 1, "source_ref": None, "reason": "budget"}
    task = restart_retention.settling_row(_task("job", admitted_dispatch="possible"), 1, request,
                                         pause_source="restart_during_pausing", observed_at=123.5)
    if settled:
        marker = task["_budget_pause"]
        marker.pop("settling")
        marker["settled"] = {"pause_id": "request", "task_attempt": 1, "outcome": RESTORE_REFUSAL_SOURCE_MISSING}
        refuse_continuation(task, {"reason": "restore_refused:" + RESTORE_REFUSAL_SOURCE_MISSING})
    _switch(root)
    _save(root, task)
    for change in ({"task_attempt": 2}, {"pause_id": "another"}, {"state": "paused"}, {"root_task_id": "other"}):
        _results(root, job={"task_attempt": 1, "budget_pause": {**request, **change}})
        _refused(root, "pause")
    _results(root, job={"task_attempt": 1, "budget_pause": request})
    queue_return.before_restore(root)
    held = _restore(root, monkeypatch, "", "job")["job"]
    assert held["_budget_pause"] == task["_budget_pause"]
    assert archive_source_state(held) == ("held" if settled else "waiting")
    assert bool(restart_retention.settling_pause(held)) is not settled
    assert continuation_refusal(held) == continuation_refusal(task)


def test_proven_lost_checkpoint_stays_unavailable(root, monkeypatch):
    from supervisor.task_admission import working_resume_refusal

    _switch(root)
    refusal = {"reason": "dispatch_outcome_unknown", "refusal_basis": "saved_work_unverified", "dispatch_unknown": True}
    source = {"source_kind": "working", "source_task_id": "job", "from_attempt": 1, "cause": "restart",
              "unavailable_rolling_sha256": "a" * 64, "refusal": refusal}
    task = _task("job", _attempt=2, admitted_dispatch="possible", _working_recovery=source)
    _results(root, job={"task_attempt": 1, "admitted_dispatch_attempt": 1})
    for change in ({"pending_rolling_sha256": "a" * 64}, {"from_attempt": 2}, {"unavailable_rolling_sha256": "bad"},
                   {"refusal": {}}, {"source_ref": _pause("job")["source_ref"]}):
        _save(root, {**task, "_working_recovery": {**source, **change}})
        _refused(root, "working source")
    _save(root, task)
    queue_return.before_restore(root)
    held = _restore(root, monkeypatch, "", "job")["job"]
    assert archive_source_state(held) == "held" and working_resume_refusal(held, root)
    assert continuation_refusal(held) == refusal and held["_working_recovery"] == source


def test_consumed_resume_beside_wait_on_the_same_attempt(root, monkeypatch):
    from ouroboros.artifacts import store_actor_source_bytes

    _switch(root)
    pause = _pause("job")
    marker = exact_pause_marker(pause)
    grant = {"authority": "explicit_resume", "grant_id": "spent", "pause_id": "p", "pause_generation": 1,
             "generation": 3, "consumed_at": 39}
    handoff = {**marker["checkpoint"], "grant_id": "spent", "grant_generation": 3, "pause": marker,
               "authority": grant["authority"]}
    source = store_actor_source_bytes(root, "job", category="context_checkpoints", source_id="later",
        data=b'{"task_id":"job","task_attempt":1,"wait_id":"later","reason":"owner","quiz_id":"q",'
             b'"retained_work_dispatch_protocol":1,"messages":[{"role":"user","content":"question"}]}',
        extension="json", loose=True)
    wait = {"wait_id": "later", "reason": "owner", "state": "waiting", "task_attempt": 1,
            "quiz_id": "q", "source_ref": source}
    _save(root, _task("job", admitted_dispatch="possible", _budget_pause_resume=handoff,
                      _owner_wait_resume={**wait, "restart_transaction_id": "old"}))
    card = {"status": "running", "task_attempt": 1, "owner_wait": wait,
            "budget_pause": {**pause, "state": "resumed", "grant": grant}}
    for wrong in ({"owner_wait": {**wait, "wait_id": "another"}},
                  {"budget_pause": {**card["budget_pause"], "grant": {**grant, "grant_id": "another"}}}):
        _results(root, job={**card, **wrong})
        _refused(root, "wait|Resume")
    _results(root, job=card)
    queue_return.before_restore(root)
    held = _restore(root, monkeypatch, "", "job")["job"]
    assert held["_working_recovery"]["source_ref"] == wait["source_ref"] and held["_attempt"] == 2
    assert working_checkpoint.recovery_source_for_task(root, held)["quiz_id"] == "q"
    assert not held.get("_budget_pause_resume") and not held.get("_owner_wait_resume")
    assert load_task_result(root, "job")["budget_pause"]["grant"] == grant


@pytest.mark.parametrize("stage", ["proposed", "granted", "published", "card_only"])
def test_an_unspent_offer_returns_as_the_same_pause(root, stage):
    from supervisor.queue_transitions import budget_pause_fact

    pause = _pause("job")
    marker = exact_pause_marker(pause)
    grant = {"authority": "explicit_resume" if stage == "card_only" else "sleep_readiness",
             "grant_id": "one", "pause_id": "p", "pause_generation": 1,
             "generation": 1, "single_use": True}
    offer = {**marker["checkpoint"], "pause": marker, "grant_id": "one", "grant_generation": 1,
             "authority": grant["authority"]}
    task = _task("job", admitted_dispatch="possible", _budget_pause_resume=offer)
    if stage != "published":  # sleep_wake.publish_wake_grant saves the proposal before committing it
        task["_budget_pause"] = marker
    if stage != "proposed":
        pause = {**pause, "state": "resume_granted", "resume_generation": 1, "grant": grant}
    _results(root, job={"task_attempt": 1, "budget_pause": pause})
    if stage == "card_only":
        task.pop("_budget_pause_resume")
    _save(root, task)
    with pytest.raises(ValueError, match="Resume|_budget_pause_resume"):
        queue_transfer.freeze(root, intent=INTENT)
    _switch(root)
    _save(root, {**task, "_budget_pause_resume": {**offer, "pause_id": "foreign"}})
    _refused(root, "Resume")
    _save(root, task)
    queue_return.before_restore(root)
    returned = _pending(root)["job"]
    assert not returned.get("_budget_pause_resume") and current_stop(returned)
    assert budget_pause_fact(returned, {}) and returned["_budget_pause"]["checkpoint"] == marker["checkpoint"]
    assert load_task_result(root, "job")["budget_pause"] == pause


@pytest.mark.parametrize("trigger, status, written", [
    ("acceptance_fence", "cancelled", False), ("pending_result_authority", "failed", True),
    ("pending_parent_interrupted", "cancelled", False), ("deadline", "failed", True)])
def test_terminal_retry_survives_before_and_after_the_result_write(root, monkeypatch, trigger, status, written):
    _switch(root)
    retry = {"status": status, "trigger": trigger, "reason": "owed", "reconcile_delegate_custody": True}
    lineage = ({"parent_task_id": "prior", "root_task_id": "prior", "delegation_role": "subagent"}
               if trigger == "pending_parent_interrupted" else {})
    task = _task("job", _terminalization_retry=retry, **lineage)
    card = {"status": status if written else "scheduled", "task_attempt": 1, "chat_id": 1, **lineage}
    _results(root, job={**card, "task_attempt": 2})
    _save(root, task)
    _refused(root, "attempt")
    _results(root, job=card)
    for wrong in ({"status": "completed"}, {"status": "interrupted"}, {"event_published": 1}):
        _save(root, {**task, "_terminalization_retry": {**retry, **wrong}})
        _refused(root, "terminal retry")
    _save(root, task)
    queue_return.before_restore(root)
    held = _restore(root, monkeypatch, "", "job")["job"]
    assert held["_terminalization_retry"] == retry
    assert load_task_result(root, "job")["status"] == card["status"]


@pytest.mark.parametrize("written", [False, True], ids=["before-write", "event-owed"])
def test_deadline_keeps_its_non_put_evidence_for_the_reaper(root, written):
    from supervisor.queue_timeouts import _deadline_launch_claim

    _switch(root)
    task = _second_attempt(root, "job")
    card = {"task_id": "job", "task_attempt": 1, "admitted_dispatch": "possible", "admitted_dispatch_attempt": 2,
            "chat_id": task["chat_id"], "status": "scheduled", "admitted_dispatch_mark": "last"}
    launch = {"task_id": "job", "task_attempt": 2, "source": task["_working_recovery"],
              "data_root": str(root), "claim": _deadline_launch_claim(card), "dispatch_mark": "last"}
    if written:
        card.update(status="failed", reason_code="deadline")
    _results(root, job=card)
    retry = {"status": "failed", "reason": "expired", "trigger": "deadline", "reconcile_delegate_custody": True,
             "unsubmitted_launch": launch}
    for wrong in ({"task_attempt": 1}, {"task_id": "another"}, {"dispatch_mark": "other"}, {"source": {}},
                  {"claim": {**launch["claim"], "task_attempt": 2}}):
        _save(root, {**task, "_terminalization_retry": {**retry, "unsubmitted_launch": {**launch, **wrong}}})
        _refused(root, "terminal retry")
    _save(root, {**task, "_terminalization_retry": retry})
    queue_return.before_restore(root)
    returned = _pending(root)["job"]
    assert returned["_terminalization_retry"] == retry and not current_stop(returned)


def _crash_retry(root, *, saved):
    from ouroboros.task_status import execution_owner_record

    # worker_health readmits a copy of the assigned task. The interrupted
    # result and its dispatch stamp still describe the worker that died.
    owner = execution_owner_record(root, _task("job"), "pooled")
    task = _second_attempt(root, "job") if saved else _task("job", _attempt=2, admitted_dispatch="possible")
    task["_execution_owner"] = owner
    card = {"status": "interrupted", "chat_id": 1, "task_attempt": 1, "execution_owner": owner,
            "api_admission": {"token": task["_admission_owner_token"], "status": "accepted"},
            "admitted_dispatch": "possible", "admitted_dispatch_attempt": 1, "admitted_dispatch_mark": "first"}
    return task, card


def _assigned_before_put(root):
    from ouroboros.task_status import execution_owner_record
    from supervisor.queue_timeouts import _deadline_launch_claim
    from supervisor.workers import _make_terminalization_retry_task

    task, card = _crash_retry(root, saved=True)
    task["deadline_at"] = "2000-01-01T00:00:00Z"
    # The canonical drive gets no RUNNING mirror until the worker takes the assignment.
    task["_execution_owner"] = execution_owner_record(root, task, "pooled")
    card.update(task_id="job", admitted_dispatch_attempt=2, admitted_dispatch_mark="second")
    retry = _make_terminalization_retry_task(task, "job", reason="Expired", status="failed", trigger="deadline")
    retry["_terminalization_retry"]["unsubmitted_launch"] = {
        "task_id": "job", "task_attempt": 2, "data_root": str(root), "source": task["_working_recovery"],
        "dispatch_mark": "second", "claim": _deadline_launch_claim(card)}
    return retry, card


@pytest.mark.parametrize("written", [False, True], ids=["before-write", "event-owed"])
def test_deadline_binds_the_new_assignment_and_the_previous_executor(root, monkeypatch, written):
    _switch(root)
    task, card = _assigned_before_put(root)
    if written:
        card.update(status="failed", result="Expired", reason_code="deadline")
    _results(root, job=card)
    assigned = task["_execution_owner"]
    for change in ({"task_id": "other"}, {"task_attempt": 3}, {"kind": "direct"}, {"data_root": "foreign"}):
        _save(root, {**task, "_execution_owner": {**assigned, **change}})
        _refused(root, "terminal retry")
    retry = task["_terminalization_retry"]
    _save(root, {**task, "_terminalization_retry": {k: v for k, v in retry.items() if k != "unsubmitted_launch"}})
    _refused(root, "terminal retry")
    proof = {k: v for k, v in retry["unsubmitted_launch"].items() if k != "dispatch_mark"}
    _save(root, {**task, "_terminalization_retry": {**retry, "unsubmitted_launch": {**proof, "dispatch_mark": ""}}})
    _refused(root, "terminal retry")
    _save(root, task)
    for change in ({"execution_owner": {**card["execution_owner"], "kind": "direct"}},
                   {"admitted_dispatch_mark": "first"}, {"admitted_dispatch_attempt": 1}):
        _results(root, job={**card, **change})
        _refused(root, "terminal retry")
    _results(root, job=card)
    queue_return.before_restore(root)
    assert _pending(root)["job"]["_execution_owner"] == assigned
    _settle_deadline(root, monkeypatch, task, card)


@pytest.mark.parametrize("case", ["legacy", "legacy-written", "interrupted", "scheduled", "running", "requested"])
def test_prior_assignment_at_non_put_survives_a_return(root, monkeypatch, case):
    from ouroboros.cancel_intents import active_intent
    from supervisor.queue_timeouts import _deadline_launch_claim

    _switch(root, _task("other"))
    task, card = _assigned_before_put(root)
    proof = task["_terminalization_retry"]["unsubmitted_launch"]
    if case.startswith("legacy"):
        # 7.13.3 on a canonical drive: mark on the card, only a claim in the receipt.
        proof.pop("dispatch_mark")
        if case == "legacy-written":
            card.update(status="failed", result="Expired", reason_code="deadline")
    else:
        # A missing intermediate status write can leave the earlier card active.
        card["status"] = case
        proof["claim"] = _deadline_launch_claim(card)
        _write(root / "state/cancel_intents.json", {"schema_version": 1, "intents": {"job": {
            "task_id": "job", "request_id": "ci_123456789012", "state": "requested", "scope": "single",
            "source": "owner", "generation": 0}}})
    _save(root, task)
    _results(root, job={**card, "execution_owner": {**card["execution_owner"], "kind": "direct"}})
    _refused(root, "attempt|terminal retry")
    _results(root, job=card)
    queue_return.before_restore(root)
    assert current_stop(_pending(root)["other"])
    if not case.startswith("legacy"):
        assert active_intent(root, "job", strict=True)["request_id"] == "ci_123456789012"
        assert "job" not in _pending(root)
    else:
        assert _pending(root)["job"]["_terminalization_retry"]["unsubmitted_launch"] == proof


@pytest.mark.parametrize("control", ["restart", "pause", "stop", "panic"])
def test_ordinary_restart_leaves_pre_put_expiry_to_the_reaper(root, monkeypatch, control):
    from ouroboros import delegate_recovery
    from ouroboros.work_stop import stop_record
    from supervisor import queue_snapshot

    (root / "state/switch_intent.json").unlink()  # ordinary boot, no transfer or selection
    task, card = _assigned_before_put(root)
    if control == "pause":
        task["_budget_pause_hold"] = stop_record("unsaved_pause_intent", held_at="later",
                                                 binding={"root_task_id": "job"})
    if control == "stop":
        _write(root / "state/cancel_intents.json", {"schema_version": 1, "intents": {"job": {
            "task_id": "job", "request_id": "ci_123456789012", "state": "requested", "scope": "single",
            "source": "owner", "generation": 0}}})
    _results(root, job=card)
    _save(root, task)

    def boot_door(path, *, seen, receipt):
        seen.append(None)
        receipt.update(returns={}, restriction={})
        return "panic" if control == "panic" else "owner_restart"

    monkeypatch.setattr(delegate_recovery, "boot_door", boot_door)
    monkeypatch.setattr(queue_snapshot, "_owe_remote_stops", lambda *_: None)
    _settle_deadline(root, monkeypatch, task, card, blocked=control != "restart")
    if control in ("pause", "panic"):
        assert current_stop(queue.PENDING[0])["cause"] == control
    elif control == "stop":
        from ouroboros.cancel_intents import active_intent

        assert active_intent(root, "job", strict=True)["request_id"] == "ci_123456789012"


def test_crash_before_first_save_keeps_the_retry_but_cannot_replay(root, monkeypatch):
    _switch(root, _task("other"))
    task, card = _crash_retry(root, saved=False)
    task[SELECTION_KEY] = {"selected_by": "owner"}
    _save(root, task)
    for wrong in ({"task_attempt": 3}, {"admitted_dispatch_attempt": 2}, {"admitted_dispatch_mark": ""},
                  {"execution_owner": None}, {"admitted_dispatch": "none"},
                  {"execution_owner": {**card["execution_owner"], "kind": "direct"}},
                  {"api_admission": {**card["api_admission"], "token": "other"}},
                  {"status": "failed", "reason_code": "deadline"}):
        _results(root, job={**card, **wrong})
        _refused(root, "attempt|executor|receipt")
    _results(root, job=card)
    queue_return.before_restore(root)
    held = _restore(root, monkeypatch, "", "job", "other")["job"]
    assert held["_attempt"] == 2 and held["admitted_dispatch"] == "possible"
    assert held["_execution_owner"] == card["execution_owner"] and not held.get("_working_recovery")
    assert continuation_refusal(held)["reason"] == "dispatch_outcome_unknown"
    assert pending_member_replay_safe(queue, held) == (False, "dispatch_outcome_unknown", "dispatch_unconfirmed")


@pytest.mark.parametrize("saved", [False, True], ids=["no-checkpoint", "checkpoint"])
@pytest.mark.parametrize("published", [False, True], ids=["notify", "release-only"])
def test_cancelled_crash_retry_returns_only_the_remaining_debt(root, monkeypatch, saved, published):
    from supervisor import dispatch_choice, workers
    from supervisor.cancel_publication import _intent_outcome_fields

    _switch(root)
    task, card = _crash_retry(root, saved=saved)
    claim = {"task_id": "job", "request_id": "ci_123456789012", "source": "owner", "scope": "single",
             "claim_owner": "pending_drop", "claim_pid": 123, "generation": 1}
    card.update(status="cancelled", **_intent_outcome_fields(claim))
    task = workers._make_terminalization_retry_task(
        task, "job", reason="Unpublished event", status="cancelled", trigger="pending_cancel_event",
        reconcile_delegate_custody=False)
    task = workers._attach_retry_claim(task, claim)
    task = workers._attach_retry_event_state(task, event_published=published)
    if published:
        # On a failed release the guest republishes this claim after the event was emitted.
        claim.update(state="claimed", scope="cascade")
        _write(root / "state/cancel_intents.json", {"schema_version": 1, "intents": {"job": claim}})
    _save(root, task)
    for change in ({"status": "completed"}, {"status": "failed"}, {"cancel_origin": {}},
                   {"cancel_origin": {"request_id": "another"}}, {"admitted_dispatch_attempt": 2},
                   {"admitted_dispatch_mark": ""}, {"execution_owner": None}, {"task_attempt": 2}):
        _results(root, job={**card, **change})
        _refused(root, "attempt|executor")
    _results(root, job=card)
    marker = task["_terminalization_retry"]
    for change in ({"trigger": "pending_cancel_result"}, {"claim_owner": "other"}, {"claim_request_id": ""},
                   {"claim_generation": True}, {"claim_pid": 0}, {"event_published": 1},
                   {"reconcile_delegate_custody": True}):
        _save(root, {**task, "_terminalization_retry": {**marker, **change}})
        _refused(root, "attempt|terminal retry")
    if saved:
        _save(root, {**task, "_working_recovery": {**task["_working_recovery"], "cause": "restart"}})
        _refused(root, "attempt")
    _save(root, task)
    before = load_task_result(root, "job", strict=True)
    queue_return.before_restore(root)
    held = _restore(root, monkeypatch, "", "job")["job"]
    assert held["_attempt"] == 2 and held["_terminalization_retry"] == marker
    assert dispatch_choice.choose(queue, 5.0) == []
    sent = []

    def report(row, tid, status, **fields):
        sent.append((tid, row["_attempt"], status))
        return True

    monkeypatch.setattr(workers, "_emit_task_done_terminal", report)
    monkeypatch.setattr(workers, "_audit_delegate_terminal_custody", lambda *a, **kw: None)
    released = []
    if published:
        from ouroboros import cancel_intents
        monkeypatch.setattr(workers, "_retry_claim_matches", workers._retry_claim_identity)
        monkeypatch.setattr(cancel_intents, "claim_still_owned", lambda path, tid, row: row == claim)
        monkeypatch.setattr(cancel_intents, "release_claim",
                            lambda path, tid, **kw: released.append((tid, kw["request_id"])) is None)
    with queue._queue_lock:
        assert workers._retry_terminalization_pending() == (["job"], [])
        assert workers._retry_terminalization_pending() == ([], [])
    assert released == ([("job", claim["request_id"])] if published else [])
    assert sent == ([] if published else [("job", 2, "cancelled")]) and not queue.PENDING and not queue.RUNNING
    assert load_task_result(root, "job", strict=True) == before


@pytest.mark.parametrize("saved", [False, True], ids=["no-checkpoint", "checkpoint"])
@pytest.mark.parametrize("written", [False, True], ids=["before-write", "event-owed"])
def test_retry_deadline_returns_to_reaper_without_a_second_launch(root, monkeypatch, saved, written):
    from supervisor import workers

    _switch(root)
    task, card = _crash_retry(root, saved=saved)
    task["deadline_at"] = "2000-01-01T00:00:00Z"
    task = workers._make_terminalization_retry_task(task, "job", reason="Expired", status="failed", trigger="deadline")
    if saved and not written:
        # An older first attempt need not have a dispatch stamp. The reaper
        # still requires the launch protocol saved in its checkpoint.
        task.pop("_execution_owner")
        card = {"status": "interrupted", "chat_id": 1, "task_attempt": 1}
    _save(root, task)
    if written:
        card.update(status="failed", result="Expired", reason_code="deadline")
        for wrong in ({"status": "completed"}, {"reason_code": "other"}, {"task_attempt": 3}):
            _results(root, job={**card, **wrong})
            _refused(root, "attempt|executor")
    _results(root, job=card)
    queue_return.before_restore(root)
    assert not current_stop(_pending(root)["job"])
    _settle_deadline(root, monkeypatch, task, card)


def _settle_deadline(root, monkeypatch, task, card, *, blocked=False):
    from queue import SimpleQueue
    from supervisor import dispatch_choice, queue_timeouts, terminal_delivery, workers
    from tests._budget_pause_exact_helpers import _install_queue

    q, _, _ = _install_queue(root, monkeypatch)
    jobs, done = SimpleQueue(), []
    monkeypatch.setattr(q, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(q, "_reap_queue", jobs)
    monkeypatch.setattr(queue_timeouts, "_pending_deadline_jobs", {})
    monkeypatch.setattr(q, "reconstruct_task_cost", lambda *a, **kw: {"cost_accounting_status": "unavailable"})
    monkeypatch.setattr(workers, "_audit_delegate_terminal_custody", lambda *a: None)
    monkeypatch.setattr(terminal_delivery, "salvage_cancelled_output", lambda *a: (False, "", ""))
    monkeypatch.setattr(terminal_delivery, "build_unreviewed_salvage_event", lambda *a, **kw: None)
    monkeypatch.setattr(terminal_delivery, "deliver_unreviewed_salvage", lambda *a, **kw: True)

    def report(row, tid, status, **fields):
        done.append((tid, row["_attempt"], status, fields["reason_code"]))
        return True

    monkeypatch.setattr(workers, "_emit_task_done_terminal", report)
    assert q.restore_pending_from_snapshot() == 1
    [restored] = q.PENDING
    assert restored["_terminalization_retry"] == task["_terminalization_retry"]
    if not blocked:
        assert not current_stop(restored) and not continuation_refusal(restored)
    assert dispatch_choice.choose(q, 5.0) == []
    with q._queue_lock:
        workers._retry_terminalization_pending()
    job = jobs.get_nowait()
    assert job["task"] is restored and jobs.empty()
    queue_timeouts._reap_pending_deadline(job)
    if blocked:
        assert q.PENDING == [restored] and not q.RUNNING and not done
        assert load_task_result(root, "job", strict=True)["status"] != "failed"
        return
    assert not q.PENDING and not q.RUNNING and not workers.WORKERS
    assert done == [("job", 2, "failed", "deadline")]
    result = load_task_result(root, "job", strict=True)
    assert (result["status"], result["reason_code"], result["task_attempt"]) == ("failed", "deadline", 1)
    for key in ("execution_owner", "admitted_dispatch_attempt", "admitted_dispatch_mark"):
        assert result.get(key) == card.get(key)


def test_retry_deadline_cannot_borrow_a_later_launch_or_override_a_pause(root, monkeypatch):
    from ouroboros.work_stop import stop_record
    from supervisor.queue_timeouts import pending_deadline_expirable
    from supervisor.workers import _make_terminalization_retry_task
    from tests._budget_pause_exact_helpers import _install_queue

    _switch(root)
    task, card = _crash_retry(root, saved=True)
    task = _make_terminalization_retry_task(task, "job", reason="Expired", status="failed", trigger="deadline")
    _save(root, task)
    for status in ("interrupted", "failed"):
        _results(root, job={**card, "status": status, "reason_code": "deadline", "admitted_dispatch_attempt": 2})
        _refused(root, "terminal retry")
    pause = stop_record("unsaved_pause_intent", held_at="later", binding={"root_task_id": "job"})
    _results(root, job=card)
    _save(root, {**task, "_budget_pause_hold": pause})
    queue_return.before_restore(root)
    q, _, _ = _install_queue(root, monkeypatch)
    assert q.restore_pending_from_snapshot() == 1
    [restored] = q.PENDING
    assert restored["_budget_pause_hold"] == pause and not pending_deadline_expirable(restored)
