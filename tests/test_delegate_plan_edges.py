"""Plan custody stays immutable across legacy rows, task cards and resource bindings."""
from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path

import pytest

from ouroboros import delegate_collection, delegate_custody as custody, delegate_custody_current as current
from ouroboros.delegate_continuation import ContinuationStart, NO_CONTINUATION, REFUSAL_SUPERSEDED
from ouroboros.delegate_evidence import START_BLOCKED
from ouroboros.delegate_plan import bind_start
from ouroboros.delegate_shared import AGENT_FAULT_CODE
from ouroboros.subagent_runtime import exact_start
from ouroboros.subagents import DelegationRoute, delegated_run_shape
from tests import _delegate_plan_shared
from tests.test_delegate_plan_promotion import ready_plan

plan_setup = _delegate_plan_shared.plan_setup


def _observed_recovered_plan(p):
    from ouroboros.delegate_accepted import bind_started
    from ouroboros.delegate_custody_reconcile import recovered_custody

    p.engine.store_identity = "store-plan"
    p.engine.fail_next = True
    lost = p.start(mode="plan")
    key = lost["pending_invocation_id"]
    record = custody.invocation_record(p.root, key)
    assert record["state"] == "pending"
    run_id = p.engine.accepted[key]["runId"]
    prior, shape = recovered_custody(p.root, p.engine, {**record, "invocation_id": key},
                                     run_id, p.engine.store_identity)
    assert bind_started(p.root, prior, shape=shape, exclusive=True, observed_state="running").durable
    prior = current.run(p.root, run_id)
    assert prior.mode == "plan" and prior.daemon_store_id == p.engine.store_identity
    assert prior.window_started_at == record["requested_at"] and prior.window_started_at
    p.engine.runs[run_id]["summary"]["state"] = "succeeded"
    detail = p.engine.get_run(run_id)
    assert delegate_collection.observe_run(p.root, prior, detail)
    assert not current.run(p.root, run_id).output_source
    return prior


def _other_plan_store(p, monkeypatch):
    from ouroboros import claudexor_daemon

    # Matching run and thread IDs cannot prove ownership across stores.
    other = _delegate_plan_shared.PlanEngine(p.root)
    other.store_identity = "store-other"
    other.runs, other.threads = copy.deepcopy((p.engine.runs, p.engine.threads))
    other.plan = b"# Wrong store's plan\n"
    other.questions["questions"][0]["prompt"] = "A question from the wrong store"

    def forbidden(*args, **kwargs):
        pytest.fail(f"Replacement store must not be queried: {args!r}")

    for method in ("get_run", "get_thread", "get_run_artifact", "_request"):
        monkeypatch.setattr(other, method, forbidden)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: other)
    return other


def test_observed_recovered_plan_keeps_answer_address_when_store_changes_before_collection(plan_setup, monkeypatch):
    from ouroboros.delegate_interactions import _delegate_answer

    p = plan_setup
    prior = _observed_recovered_plan(p)
    with monkeypatch.context() as replacement:
        other = _other_plan_store(p, replacement)
        collected = delegate_collection.collect_terminal(p.root, prior.run_id, gateway=other)
        assert collected["status"] == "collected", collected
        current_plan = current.run(p.root, prior.run_id)
        saved = delegate_collection.retained_payload(p.root, current_plan)
        plan = saved["plan"]
        assert plan["questions"] == p.engine.questions["questions"]
        assert plan["readiness"] == "unverified" and plan["source_gaps"] == ["plan_transport_unavailable"]
        assert not {"plan_ref", "questions_ref", "plan_sha256"} & plan.keys()
        address = {"starter_task_id": p.ctx.task_id, "run_id": prior.run_id,
                   "plan_run_id": prior.run_id, "question_ids": ["q1"]}
        assert plan["reply_to"] == address
        assert len(p.engine.calls) == 2  # observing and retaining the answer did not start a turn

    refused = p.start("Implement", mode="agent", continue_from=prior.run_id)
    assert refused["reason"] == "plan_readiness_required" and len(p.engine.calls) == 2
    with monkeypatch.context() as answering:
        def unexpected_artifact(*args):
            pytest.fail(f"Answering should use the retained address without fetching artifacts: {args!r}")

        answering.setattr(p.engine, "get_run_artifact", unexpected_artifact)
        answer = json.loads(_delegate_answer(p.ctx, prior.run_id, reply_to=address,
            answers=[{"question_id": "q1", "free_text": "README.md"}]).text)
    assert answer["status"] == "started" and len(p.engine.calls) == 3, answer
    path, body, _key = p.engine.calls[-1]
    assert path == f"/v2/threads/{prior.thread_id}/turns"
    assert (body["answersPlanRunId"], body["mode"], body["access"]) == (prior.run_id, "plan", "readonly")


def test_recovered_plan_answer_refuses_foreign_store_before_any_thread_request(plan_setup, monkeypatch):
    from ouroboros.delegate_interactions import _delegate_answer

    p = plan_setup
    prior = _observed_recovered_plan(p)
    _, report = p.finish(prior.run_id)  # complete artifacts isolate the binding control from the partial receipt case
    assert report["plan"]["plan_sha256"]
    with monkeypatch.context() as replacement:
        _other_plan_store(p, replacement)
        answer = json.loads(_delegate_answer(p.ctx, prior.run_id, reply_to=report["plan"]["reply_to"],
            answers=[{"question_id": "q1", "free_text": "README.md"}]).text)
        assert answer["reason"] == "run_store_mismatch", answer
        refused = p.start("Implement", mode="agent", continue_from=prior.run_id, override_plan_readiness=True)
        assert refused["reason"] == "run_store_mismatch", refused
        assert len(p.engine.calls) == 2


def test_ordinary_plan_without_transport_keeps_questions_without_answer_address(plan_setup):
    from ouroboros.delegate_interactions import _delegate_answer

    p = plan_setup
    run_id = p.start(mode="plan")["run_id"]
    entry = current.run(p.root, run_id)
    assert entry.daemon_store_id and entry.window_started_at is None
    p.engine.runs[run_id]["summary"]["state"] = "succeeded"
    collected = delegate_collection.collect_terminal(p.root, run_id, detail=p.engine.get_run(run_id))
    assert collected["status"] == "collected", collected
    plan = delegate_collection.retained_payload(p.root, current.run(p.root, run_id))["plan"]
    assert plan["questions"] == p.engine.questions["questions"]
    assert plan["readiness"] == "unverified" and plan["source_gaps"] == ["plan_transport_unavailable"]
    assert not {"reply_to", "plan_ref", "questions_ref", "plan_sha256"} & plan.keys()
    assert "delegate_answer" not in plan["note"] and "reply_to" not in plan["note"]

    promotion = p.start("Implement", mode="agent", continue_from=run_id)
    assert promotion["reason"] == "plan_readiness_required" and promotion["definitely_unrun"] is True, promotion
    assert promotion["detail"] == ("The plan has open or unverified questions. "
        "Clarify with mode=plan and continue_from, or explicitly set override_plan_readiness=true."), promotion
    assert len(p.engine.calls) == 2  # Live reads for promotion did not send a turn.

    refused = json.loads(_delegate_answer(p.ctx, run_id,
        answers=[{"question_id": "q1", "free_text": "README.md"}]).text)
    assert refused["reason"] == "reply_to_mismatch" and len(p.engine.calls) == 2, refused
    clarified = p.start("Use README.md", mode="plan", continue_from=run_id)
    assert clarified["status"] == "started" and len(p.engine.calls) == 3, clarified
    path, body, _key = p.engine.calls[-1]
    assert path == f"/v2/threads/{entry.thread_id}/turns"
    assert body["mode"] == "plan" and "answersPlanRunId" not in body


@pytest.mark.parametrize("problem", ["duplicates", "withheld"])
def test_no_transport_does_not_address_invalid_or_withheld_plan_projection(plan_setup, problem):
    from ouroboros.delegate_plan import terminal_plan

    p = plan_setup
    prior = ready_plan(p)
    detail = p.engine.get_run(prior.run_id)
    q = {"id": "same", "kind": "text", "prompt": "Which file?"}
    detail["planQuestions"] = [q, q] if problem == "duplicates" else [q]
    if problem == "withheld":
        detail["summary"]["contentWithheld"] = "paused"
    receipt = terminal_plan(prior, None, detail)
    assert receipt["readiness"] == "unverified" and receipt["questions"] == [] and "reply_to" not in receipt
    assert ("projection:ValueError" if problem == "duplicates" else "plan_content_withheld") in receipt["source_gaps"]


def test_plan_hash_drift_refuses_before_send_then_unchanged_plan_implements(plan_setup):
    p = plan_setup
    prior = ready_plan(p)
    original = p.engine.plan
    p.engine.plan = b"# Different plan\n"
    refused = p.start("Implement", continue_from=prior.run_id, mode="agent")
    assert refused["reason"] == "plan_hash_mismatch"
    assert len(p.engine.calls) == 2
    p.engine.plan = original
    assert p.start("Implement", continue_from=prior.run_id, mode="agent")["status"] == "started"


@pytest.mark.parametrize("options,reason", [({"mode": "agent", "continue_carrier": "packet"}, "plan_carrier_conflict"),
                                         ({"mode": "ask"}, "plan_mode_required")])
def test_plan_turn_refuses_carrier_or_mode_substitution(plan_setup, options, reason):
    p = plan_setup
    prior = ready_plan(p)
    assert p.start("Continue", continue_from=prior.run_id, **options)["reason"] == reason
    assert len(p.engine.calls) == 2
    assert p.start("Implement", continue_from=prior.run_id, mode="agent")["status"] == "started"


@pytest.mark.parametrize("financial_failure", [False, True], ids=["temporary_read_gap", "cost_unverifiable"])
def test_missing_plan_artifact_never_implements_a_bare_prompt(plan_setup, monkeypatch, financial_failure):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    p = plan_setup
    p.engine.questions = {"parse": "found", "questions": []}
    started = p.start(mode="plan")
    run_id = started["run_id"]
    original = p.engine.get_run_artifact

    def missing(run_id, path):
        if path == "final/plan.md" or (financial_failure and path == "final/questions.json"):
            raise ClaudexorUnavailable("artifact_not_found", path, status_code=404)
        return original(run_id, path)

    monkeypatch.setattr(p.engine, "get_run_artifact", missing)
    detail = p.engine.get_run(run_id)
    detail["summary"]["state"] = "succeeded"
    if financial_failure:
        detail["summary"].update(state="failed", outcomeFacts={"lifecycle": "failed", "reason": "cost_unverifiable"})
        detail.update(planReadiness=None, primaryOutput={"kind": "report", "path": "final/diagnostic-plan.md",
            "text": "Diagnostic report", "truncated": False})
    p.engine.runs[run_id]["summary"] = detail["summary"]
    collected = delegate_collection.collect_terminal(p.root, run_id, detail=detail, gateway=p.engine)
    assert collected["status"] == "collected", collected
    prior = current.run(p.root, run_id)
    receipt = delegate_collection.retained_payload(p.root, prior)
    plan = receipt["plan"]
    assert plan["readiness"] == "unverified" and not plan.get("plan_sha256")
    assert plan["questions"] == [] and "reply_to" not in plan
    note = plan["note"]
    assert "final/plan.md" in note and "primary_output" in note and "override_plan_readiness" in note
    assert all(verb not in note for verb in ("mode=agent", "mode=plan", "delegate_answer", "reply_to", "retry"))
    assert ("cost_unverifiable" in note) is financial_failure
    if financial_failure:
        assert receipt["state"] == "failed" and receipt["outcome_facts"]["reason"] == "cost_unverifiable"
        assert receipt["primary_output"]["text"] == "Diagnostic report"
    for options in ({}, {"override_plan_readiness": True}):
        assert p.start("Implement", continue_from=prior.run_id, mode="agent", **options)["reason"] == "plan_artifact_unavailable"
    assert len(p.engine.calls) == 2
    if not financial_failure:
        monkeypatch.setattr(p.engine, "get_run_artifact", original)
        assert p.start("Implement", continue_from=prior.run_id, mode="agent")["status"] == "started"


def test_terminal_plan_note_keeps_addressed_answers_and_explicit_implementation(plan_setup):
    from ouroboros.delegate_interactions import _delegate_answer

    p = plan_setup
    prior, receipt = p.finish(p.start(mode="plan")["run_id"])
    plan = receipt["plan"]
    note = plan["note"]
    assert plan["readiness"] == "needs_answers" and plan["reply_to"]["question_ids"] == ["q1"]
    assert all(affordance in note for affordance in ("delegate_answer", "reply_to", "mode=agent", "override_plan_readiness"))
    answered = json.loads(_delegate_answer(p.ctx, prior.run_id, reply_to=plan["reply_to"],
        answers=[{"question_id": "q1", "free_text": "Edit README.md"}]).text)
    assert answered["status"] == "started", answered
    assert p.engine.calls[-1][1]["answersPlanRunId"] == prior.run_id


def test_readiness_comes_from_server_projection_not_question_count(plan_setup):
    from ouroboros.delegate_plan import terminal_plan

    p = plan_setup
    prior = ready_plan(p)
    detail = p.engine.get_run(prior.run_id)
    detail["planReadiness"] = None
    unknown = terminal_plan(prior, p.engine, detail)
    assert unknown["readiness"] == "unverified" and unknown["source_gaps"]
    detail["planReadiness"] = {"state": "unverified", "questionCount": 0}
    assert terminal_plan(prior, p.engine, detail)["readiness"] == "unverified"
    detail["planReadiness"]["state"] = "ready"
    ready = terminal_plan(prior, p.engine, detail)
    assert ready["readiness"] == "ready"
    assert "mode=agent" in ready["note"] and "delegate_answer" not in ready["note"]


def test_override_does_not_attach_to_an_ordinary_continuation(plan_setup):
    p = plan_setup
    ordinary = p.start(mode="ask")
    p.finish(ordinary["run_id"])
    refused = p.start("Continue", continue_from=ordinary["run_id"], mode="agent", access="readonly",
                      override_plan_readiness=True)
    assert refused["reason"] == "plan_override_conflict", refused
    plan = ready_plan(p)
    assert p.start("Implement", continue_from=plan.run_id, mode="agent",
                   override_plan_readiness=True)["status"] == "started"


def test_legacy_ceiling_cannot_be_filled_by_duplicate_start_or_clarification(plan_setup):
    p = plan_setup
    prior = ready_plan(p)
    legacy = replace(prior, run_id="legacy", thread_id="", authority_ceiling={},
                     execution_mode="", effective_access="", promotion={})
    assert custody.record_started(p.root, legacy, shape={"access": "readonly", "mode": "plan"})
    assert custody.record_started(p.root, replace(legacy, thread_id="invented", authority_ceiling=prior.authority_ceiling),
                                  shape={"access": "workspace_write", "mode": "agent"})
    restored = current.run(p.root, "legacy")
    assert restored.authority_ceiling == {} and restored.thread_id == "" and restored.mode == "plan"
    request = {"scope": {"root": prior.target_root}, "mode": "plan", "access": "readonly"}
    args = (p.engine, request, DelegationRoute("some-route"), "fresh-invocation")
    tail = (delegated_run_shape(True, "workspace_write", "plan"), delegated_run_shape(True),
            {"authority_fingerprint": "current"}, prior.target_root, "")
    clarified = bind_start(*args, ContinuationStart(custody={"thread_id": prior.thread_id, "authority_ceiling": {}}), *tail)
    assert clarified.custody["authority_ceiling"] == {}
    fresh = bind_start(*args, NO_CONTINUATION, *tail)
    assert fresh.custody["authority_ceiling"]["allowed_access"] == "workspace_write"


def test_readonly_plan_heads_advance_without_patch_duties(plan_setup):
    p = plan_setup
    p.snapshot["access"] = "readonly"
    prior = ready_plan(p)
    successor = p.start("Clarify", continue_from=prior.run_id, mode="plan")
    assert successor["status"] == "started", successor
    restored = current.run(p.root, prior.run_id)
    assert restored.superseded_by == successor["run_id"] and not restored.patch_disposed
    p.engine.threads[prior.thread_id]["thread"]["headRunId"] = prior.run_id
    assert p.start("Stale clarification", continue_from=prior.run_id)["reason"] == REFUSAL_SUPERSEDED


@pytest.mark.parametrize("compiled", [True, False], ids=["compiled_helper", "direct"])
def test_a_plan_thread_turn_sends_its_own_clarification_never_the_canonical_order(plan_setup, monkeypatch, compiled):
    """A configured session's plan turn carries the caller's new note (``_coordination_context``), its own clarification,
    as its prompt; an implementation with no note sends this turn's access, never the canonical work order again. A
    direct start's turn sends its own text."""
    import ouroboros.tools.delegate as delegate

    p = plan_setup
    prior = ready_plan(p)
    if compiled:
        bound = delegate.prepare_delegate_start_actor

        def actor(ctx, drive, **kwargs):
            found, refusal = bound(ctx, drive, **kwargs)
            return ({**found, "compiled_work_order": True} if found else found), refusal
        monkeypatch.setattr(delegate, "prepare_delegate_start_actor", actor)
    clarification = ("THE CANONICAL WORK ORDER", {"_coordination_context": "Use the second file"}) if compiled else (
        "Use the second file", {})
    turn = p.start(clarification[0], continue_from=prior.run_id, mode="plan", **clarification[1])
    assert turn["status"] == "started", turn
    path, body, _key = p.engine.calls[-1]
    assert path.startswith("/v2/threads/") and "Use the second file" in body["prompt"] and "CANONICAL" not in body["prompt"]
    implemented, _payload = p.finish(turn["run_id"])
    result = p.start("THE CANONICAL WORK ORDER" if compiled else "Implement it", continue_from=implemented.run_id,
                     mode="agent", **({"_coordination_context": ""} if compiled else {}))
    assert result["status"] == "started", result
    _path, body, _key = p.engine.calls[-1]
    assert "CANONICAL" not in body["prompt"] and ("Implement it" in body["prompt"]) is not compiled


@pytest.mark.parametrize("compiled", [True, False], ids=["compiled_helper", "direct"])
def test_an_empty_plan_clarification_sends_its_own_empty_text_never_the_canonical_order(plan_setup, monkeypatch, compiled):
    """A plan turn owing nothing new (no note, no rows of my human, no inputs or named notes) sends the caller's own empty
    text in a configured session as a direct start does; the canonical work order, which the plan thread already holds,
    is never sent again in its place. The engine judges the empty turn; the host adds no input of its own. A read of my
    human's rows that fails is a host line said once, never a clarification: beside the caller's text it rides the
    prompt, which a resumed thread reads, and brings no access text; an empty turn stays empty, so its instructions
    say it."""
    import ouroboros.tools.delegate as delegate
    from ouroboros import owner_words

    p = plan_setup
    p.ctx.task_contract = {"objective": "Plan the change"}  # a direct start's own instructions carry its words too
    prior = ready_plan(p)
    if compiled:
        bound = delegate.prepare_delegate_start_actor

        def actor(ctx, drive, **kwargs):
            found, refusal = bound(ctx, drive, **kwargs)
            return ({**found, "compiled_work_order": True} if found else found), refusal
        monkeypatch.setattr(delegate, "prepare_delegate_start_actor", actor)
    turn = p.start("THE CANONICAL WORK ORDER" if compiled else "", continue_from=prior.run_id, mode="plan",
                   **({"_coordination_context": ""} if compiled else {}))
    assert turn["status"] == "started", turn
    path, body, _key = p.engine.calls[-1]
    assert path.startswith("/v2/threads/") and path.endswith("/turns") and body["prompt"] == "", body
    gap = "[Host fact: my human's rows of room 7 could not be read here (OSError); the host's memory_read(room_id='7', rows=true) reads that room.]"
    monkeypatch.setattr(owner_words, "_live_words", lambda *_a, **_k: ([], [gap]))
    for said in ("Use the second file", ""):
        prior, _payload = p.finish(turn["run_id"])
        turn = p.start("THE CANONICAL WORK ORDER" if compiled else said, continue_from=prior.run_id, mode="plan",
                       **({"_coordination_context": said} if compiled else {}))
        assert turn["status"] == "started", turn
        _path, body, _key = p.engine.calls[-1]
        assert (body["prompt"].count(gap), body["instructions"].count(gap)) == ((1, 0) if said else (0, 1)), body
        assert body["prompt"].startswith(said) and bool(body["prompt"]) == bool(said) and "ACCESS:" not in body["prompt"]


def test_authorization_card_names_the_starter_act_after_durable_record(plan_setup):
    p, frames = plan_setup, []
    p.ctx.emit_progress_fn = lambda text, **meta: frames.append((text, meta))
    prior = ready_plan(p)
    assert not frames
    result = p.start("Implement", mode="agent", continue_from=prior.run_id)
    assert result["status"] == "started", result
    assert len(frames) == 1 and "This task authorized plan implementation" in frames[0][0]
    assert frames[0][1] == {"card_row": "timeline", "card_row_id": f'plan-implementation:{result["invocation_id"]}'}
    assert current.run(p.root, result["run_id"]).promotion["authorized_by_task_id"] == p.ctx.task_id


@pytest.mark.parametrize("args,reason", [({"mode": "wrong"}, "mode_invalid"),
    ({"mode": "plan", "override_plan_readiness": True}, "plan_override_conflict"),
    ({"mode": "agent", "override_plan_readiness": "yes"}, "mode_invalid")])
def test_invalid_mode_and_override_are_definite_no_run(plan_setup, args, reason):
    result = plan_setup.start(**args)
    assert result["reason"] == reason and result["definitely_unrun"]
    assert not plan_setup.engine.calls
    assert plan_setup.start(mode="plan")["status"] == "started"


def test_plain_folder_plan_implements_in_place_only_with_directory_support(plan_setup, monkeypatch):
    p = plan_setup
    folder = p.root.parent / (p.root.name + "-folder")
    folder.mkdir()
    p.ctx.workspace_root = str(folder)
    p.ctx.task_constraint = replace(p.ctx.task_constraint, write_root=str(folder))
    (folder / "reference.md").write_text("Planning reference", encoding="utf-8")

    def unexpected_discovery(*args, **kwargs):
        pytest.fail("Fresh Plan geometry must refuse before engine discovery")

    options = {"mode": "plan", "directory_strategy": "copy", "scope_paths": ["."],
               "input_files": [{"root": "active_workspace", "path": "reference.md"}]}
    events = custody.event_log_path(p.root)
    before = len(list(custody._iter_rows(events)))
    with monkeypatch.context() as early:
        early.setattr("ouroboros.execution_domain.start_engine", unexpected_discovery)
        geometry = p.start(**options)
        in_place = p.start(**options, workspace="in_place")
    assert geometry["reason"] == "directory_execution_unavailable" and geometry["definitely_unrun"] is True
    assert geometry["host_code"] == AGENT_FAULT_CODE and "choose directory geometry" in geometry["detail"]
    assert "Omit directory_strategy and scope_paths" in geometry["detail"]
    assert in_place["reason"] == "workspace_in_place_unavailable" and in_place["definitely_unrun"] is True
    rows = list(custody._iter_rows(events))[before:]
    assert [(row["task_id"], row["reason"]) for row in rows if row["type"] == START_BLOCKED] == [
        (p.ctx.task_id, result["reason"]) for result in (geometry, in_place)]
    assert not any(row["type"] in (custody.START_REQUESTED, custody.STARTED) for row in rows)
    prior = ready_plan(p)
    assert prior.target_root == str(folder) and not prior.snapshot_id
    assert p.engine.calls[0][1]["workspace"] == "in_place"
    refused = p.start(mode="agent", continue_from=prior.run_id)
    assert refused["reason"] == "directory_execution_unavailable" and len(p.engine.calls) == 2
    catalog = p.engine.agent_capabilities()
    monkeypatch.setattr(p.engine, "agent_capabilities", lambda: {**catalog, "mutability": {"workspaceKinds": ["directory"]}})
    copied = p.start(mode="agent", continue_from=prior.run_id, directory_strategy="copy", scope_paths=["."])
    assert copied["reason"] == "same_session_promotion_unsupported" and len(p.engine.calls) == 2
    result = p.start(mode="agent", continue_from=prior.run_id)
    assert result["status"] == "started", result
    request = p.engine.calls[-1][1]
    assert request["execution"] == {"workspaceKind": "directory", "isolation": "live"}
    assert request["planRunId"] == prior.run_id and request["access"] == "workspace_write"
    assert current.run(p.root, result["run_id"]).resource_ref["strategy"] == "direct"
    assert not (folder / ".git").exists()


def test_plan_workspace_is_retained_without_capture_or_apply_duty(plan_setup, monkeypatch):
    from ouroboros.tools.delegate_integration import capture_terminal_patch_for_drive

    p = plan_setup
    prior = ready_plan(p)
    assert capture_terminal_patch_for_drive(p.root, prior, gateway=p.engine) is None
    writable = replace(prior, mode="agent", execution_mode="agent", access="workspace_write",
                       authority_source="acting_constraint", delegated=True)
    assert capture_terminal_patch_for_drive(p.root, writable, gateway=p.engine) is not None
    assert custody.candidate_apply_possible(writable)
    assert not custody.candidate_apply_possible(replace(writable, mode="plan", execution_mode="plan"))
    monkeypatch.setattr(current, "held_runs", lambda *a, **kw: {prior.run_id: prior})
    assert prior.snapshot_id not in custody.open_snapshot_ids(p.root)
    prior.mode = "agent"
    assert prior.snapshot_id in custody.open_snapshot_ids(p.root)


def test_skill_plan_answer_and_implementation_keep_exact_payload_baseline(plan_setup, monkeypatch):
    from tests.test_delegated_skill_payload import _payload_ctx, _seed_skill
    from ouroboros.delegate_interactions import _delegate_answer

    p = plan_setup
    ctx = _payload_ctx(p.root, monkeypatch)
    _seed_skill(ctx.drive_root)
    p.engine.root = ctx.drive_root
    selector = {"root": "skill_payload", "bucket": "external", "skill_name": "alpha"}
    first = json.loads(exact_start(ctx, "Plan the skill edit", {"snapshot": ctx._payload_subagent_snapshot,
        "mode": "plan", **selector}).text)
    assert first["status"] == "started", first
    rid = first["run_id"]

    def finish(run_id):
        p.engine.runs[run_id]["summary"]["state"] = "succeeded"
        result = delegate_collection.collect_terminal(ctx.drive_root, run_id,
            detail=p.engine.get_run(run_id), gateway=p.engine)
        assert result["status"] == "collected", result

    finish(rid)
    original = current.run(ctx.drive_root, rid)
    assert original.resource_ref["payload_hash"]
    answer = json.loads(_delegate_answer(ctx, rid, answers=[{"question_id": "q1", "free_text": "Edit the skill"}]).text)
    assert answer["status"] == "started", answer
    p.engine.questions = {"parse": "found", "questions": []}
    finish(answer["run_id"])
    result = json.loads(exact_start(ctx, "Implement", {"snapshot": ctx._payload_subagent_snapshot,
        "mode": "agent", "continue_from": answer["run_id"], **selector}).text)
    assert result["status"] == "started", result
    implemented = current.run(ctx.drive_root, result["run_id"])
    assert implemented.resource_ref == original.resource_ref and implemented.snapshot_id == original.snapshot_id
    assert Path(implemented.execution_root).is_dir()
