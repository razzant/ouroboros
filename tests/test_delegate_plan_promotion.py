"""Only the starter's recorded, still-current ceiling authorizes plan implementation."""
from __future__ import annotations

import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from ouroboros import delegate_continuation as continuation, delegate_custody as custody, delegate_custody_current as current
from ouroboros.delegate_evidence import START_BLOCKED
from tests import _delegate_plan_shared
from tests._private_scratch import _synthetic_temp_parent, scratch_allocations  # noqa: F401 -- autouse fixture

plan_setup = _delegate_plan_shared.plan_setup


def ready_plan(p):
    p.engine.questions = {"parse": "found", "questions": []}
    result = p.start(mode="plan")
    assert result["status"] == "started", result
    return p.finish(result["run_id"])[0]


def test_starter_implements_frozen_plan_with_authorization_before_send(plan_setup):
    p = plan_setup
    p.engine.questions = {"parse": "found", "questions": []}
    plan = p.start(mode="plan")
    prior = p.finish(plan["run_id"])[0]
    result = p.start("Implement it", continue_from=prior.run_id, mode="agent")
    assert result["status"] == "started", result
    # Only the writing turn names a write root; the read-only plan turn keeps its snapshot for this continuation.
    assert "write root: private snapshot" in result["note"] and "write root" not in plan["note"], plan["note"]
    assert "evidence-only investigation" not in plan["note"], "a plan keeps a snapshot, yet it is no investigation"
    path, request, key = p.engine.calls[-1]
    assert path == f"/v2/threads/{prior.thread_id}/turns"
    assert request["mode"] == "agent" and request["access"] == "workspace_write"
    assert "ACCESS: you may edit inside this root" in request["prompt"]
    assert "ACCESS: The starting folder is a location, not a read boundary" not in request["prompt"]
    assert request["prompt"].count("this line governs native process access") == 1
    # A resumed plan session may keep its read-only first instructions: the writing turn's own copy and scratch ride
    # its prompt too, the same binding text its instructions got (#2513).
    binding = next(part for part in request["instructions"].split("\n\n") if part.startswith("DELEGATED EXECUTION BINDING"))
    assert request["prompt"].count(binding) == 1, request["prompt"]
    assert request["planRunId"] == prior.run_id
    assert hashlib.sha256(p.engine.plan).hexdigest() == result["promotion"]["plan_sha256"]
    assert request["overridePlanReadiness"] is False and "continueFrom" not in request
    custody._CUSTODY.clear()
    promoted = current.run(p.root, result["run_id"])
    assert promoted.authority_ceiling == prior.authority_ceiling
    assert promoted.snapshot_id == prior.snapshot_id and promoted.target_root == prior.target_root
    assert current.run(p.root, prior.run_id).superseded_by == promoted.run_id
    assert promoted.promotion == custody.invocation_record(p.root, key)["promotion"] == {
        "from_run_id": prior.run_id, "from_mode": "plan", "to_mode": "agent",
        "from_access": "readonly", "to_access": "workspace_write", "authorized_by_task_id": p.ctx.task_id,
        "authority_fingerprint": prior.authority_fingerprint, "invocation_id": key,
        "plan_sha256": hashlib.sha256(p.engine.plan).hexdigest(), "override_plan_readiness": False}
    assert custody.candidate_apply_possible(promoted)
    assert not custody.candidate_apply_possible(prior)


@pytest.mark.parametrize("readiness", ["needs_answers", "unverified"])
def test_unready_requires_explicit_recorded_override(plan_setup, readiness):
    p = plan_setup
    p.engine.questions["parse"] = "none_found" if readiness == "unverified" else "found"
    result = p.start(mode="plan")
    p.finish(result["run_id"])
    refused = p.start("Implement", continue_from=result["run_id"], mode="agent")
    assert refused["reason"] == "plan_readiness_required", refused
    assert len(p.engine.calls) == 2
    implemented = p.start("Implement", continue_from=result["run_id"], mode="agent", override_plan_readiness=True)
    assert implemented["status"] == "started", implemented
    assert implemented["promotion"]["override_plan_readiness"] is True
    assert p.engine.calls[-1][1]["overridePlanReadiness"] is True


def _configured_start(p, assigned_mode="agent", **placement):
    from ouroboros.tools import delegate

    work_order = "Inspect README.md and implement the agreed change."
    p.ctx._configured_actor_bootstrap = {
        "selected_subagent_id": p.snapshot["selected_subagent_id"], "snapshot": p.snapshot, "delegated_mode": assigned_mode,
        "canonical_work_order": work_order, "work_order_fingerprint": hashlib.sha256(work_order.encode()).hexdigest(),
        **placement,
    }
    handler = next(tool.handler for tool in delegate.get_tools() if tool.name == "delegate_start")
    return lambda prompt, **options: json.loads(handler(p.ctx, prompt=prompt, **options))


def test_configured_agent_clarifies_its_plan_by_default_but_explicit_agent_checks_readiness(plan_setup):
    p = plan_setup
    start = _configured_start(p)
    plan = start("Plan the work first.", mode="plan")
    assert plan["status"] == "started", plan
    prior, _ = p.finish(plan["run_id"])

    reply = start("Clarify the first step.", continue_from=prior.run_id)
    assert reply["status"] == "started" and reply["mode"] == "plan", reply
    path, body, _ = p.engine.calls[-1]
    assert path == f"/v2/threads/{prior.thread_id}/turns"
    assert (body["mode"], body["access"]) == ("plan", "readonly") and "Clarify the first step." in body["prompt"]
    next_plan, _ = p.finish(reply["run_id"])
    calls = list(p.engine.calls)

    refused = start("Implement it.", continue_from=next_plan.run_id, mode="agent")
    assert refused["reason"] == "plan_readiness_required" and refused["definitely_unrun"] is True, refused
    assert p.engine.calls == calls


def test_configured_git_plan_refuses_scope_instead_of_ignoring_it_on_adoption(plan_setup):
    p = plan_setup
    start = _configured_start(p)
    plan = start("Plan the work first.", mode="plan")
    assert plan["status"] == "started", plan
    prior, _ = p.finish(plan["run_id"])
    assert prior.snapshot_id
    calls = list(p.engine.calls)
    events = custody.event_log_path(p.root)

    for geometry, name in (({"scope_paths": ["docs"]}, "scope_paths"), ({"directory_strategy": "copy"}, "directory_strategy")):
        before = len(list(custody._iter_rows(events)))
        refused = start("Clarify the first step.", continue_from=prior.run_id, **geometry)
        assert (refused["status"], refused.get("reason")) == ("refused", "directory_execution_unavailable"), refused
        assert refused["definitely_unrun"] is True
        assert refused["detail"].endswith(f"Omit {name} for this Git workspace.") and p.engine.calls == calls
        rows = list(custody._iter_rows(events))[before:]
        blocked = [(row["task_id"], row["reason"]) for row in rows if row["type"] == START_BLOCKED]
        assert blocked == [(p.ctx.task_id, refused["reason"])]
        assert not any(row["type"] in (custody.START_REQUESTED, custody.STARTED) for row in rows)

    allowed = start("Clarify the first step.", continue_from=prior.run_id, directory_strategy="direct", scope_paths=[])
    assert (allowed["status"], allowed["mode"]) == ("started", "plan"), allowed
    path, body, _ = p.engine.calls[-1]
    assert path == f"/v2/threads/{prior.thread_id}/turns" and body["access"] == "readonly"
    continued, _ = p.finish(allowed["run_id"])
    assert continued.snapshot_id == prior.snapshot_id


def test_assigned_in_place_git_writer_cannot_promote_its_private_plan_in_place(plan_setup):
    p = plan_setup
    p.engine.questions = {"parse": "found", "questions": []}
    start = _configured_start(p, workspace="in_place")
    plan = start("Plan the work first.", mode="plan")
    assert (plan["status"], plan["mode"], plan["workspace"]) == ("started", "plan", "copy"), plan
    prior, _ = p.finish(plan["run_id"])
    assert prior.snapshot_id
    calls = list(p.engine.calls)

    refused = start("Implement it.", continue_from=prior.run_id, mode="agent")
    assert refused["reason"] == "workspace_in_place_unavailable" and refused["definitely_unrun"] is True, refused
    assert "start a fresh executor with the retained plan" in refused["detail"]
    assert "if in-place placement is assigned" in refused["detail"] and p.engine.calls == calls


def test_configured_plan_continues_a_promoted_agent_as_agent(plan_setup, monkeypatch):
    p = plan_setup
    p.engine.questions = {"parse": "found", "questions": []}
    capabilities = p.engine.agent_capabilities
    monkeypatch.setattr(p.engine, "agent_capabilities", lambda: {**capabilities(), "runControlKeys": ["continueFrom"]})
    start = _configured_start(p, assigned_mode="plan")
    plan = start("Plan the work first.")
    assert (plan["status"], plan["mode"]) == ("started", "plan"), plan
    p.finish(plan["run_id"])
    promoted = start("Implement it.", continue_from=plan["run_id"], mode="agent")
    assert (promoted["status"], promoted["mode"]) == ("started", "agent"), promoted
    p.finish(promoted["run_id"])

    result = start("Finish the implementation.", continue_from=promoted["run_id"])
    assert (result["status"], result["mode"]) == ("started", "agent"), result
    path, body, _ = p.engine.calls[-1]
    assert path == "/v2/runs" and (body["mode"], body["access"]) == ("agent", "workspace_write")
    assert body["continueFrom"] == promoted["run_id"]


@pytest.mark.parametrize("blocked", ["leaf", "beyond_ceiling", "changed_target"])
def test_promotion_floor_refuses_without_ceiling_authority_and_keeps_ordinary_floor(plan_setup, monkeypatch, blocked):
    p = plan_setup
    prior = ready_plan(p)
    actor = {"authority_fingerprint": prior.authority_fingerprint}
    ctx = copy.copy(p.ctx)
    access, target = "workspace_write", prior.target_root
    if blocked in ("leaf", "peer"): ctx.task_id = blocked
    if blocked == "unrecorded_starter": prior.task_id = ctx.task_id = ""
    if blocked == "legacy": prior.authority_ceiling = {}
    if blocked == "beyond_ceiling": access = "full"
    if blocked == "changed_authority": actor["authority_fingerprint"] = "changed"
    if blocked == "changed_target": target += "-other"
    monkeypatch.setattr(current, "run", lambda *a, **kw: prior)
    facts, reason, _detail = continuation.bind_continuation(ctx, p.root, prior.run_id,
        actor=actor, route=SimpleNamespace(route_id=prior.route_id),
        authority=SimpleNamespace(access=access), target_root=target, plan_promotion=True)
    assert not facts and reason == continuation.REFUSAL_AUTHORITY_WIDENED
    assert len(p.engine.calls) == 2
    # Explicit mode selection is the exception; ordinary continuations never widen.
    prior.task_id = p.ctx.task_id
    _facts, reason, _detail = continuation.bind_continuation(p.ctx, p.root, prior.run_id,
        actor={"authority_fingerprint": prior.authority_fingerprint}, route=SimpleNamespace(route_id=prior.route_id),
        authority=SimpleNamespace(access="workspace_write"), target_root=prior.target_root)
    assert reason == continuation.REFUSAL_AUTHORITY_WIDENED


@pytest.mark.parametrize("problem", ["engine", "head", "workspace", "route"])
def test_implementation_contract_and_thread_binding_refuse_before_new_intent(plan_setup, problem):
    p = plan_setup
    prior = ready_plan(p)
    if problem == "engine": p.engine.engine_version = "4.4.9"
    if problem == "head": p.engine.threads[prior.thread_id]["thread"]["headRunId"] = "other-run"
    if problem == "workspace":
        from pathlib import Path
        Path(prior.execution_root).rename(prior.execution_root + ".retired")
    if problem == "route": p.snapshot["route"]["credential_profile_id"] = "another-account"
    before = len(list(custody.custody_rows(p.root)))
    result = p.start("Implement", continue_from=prior.run_id, mode="agent")
    expected = {"engine": "same_session_promotion_unsupported", "head": "plan_thread_head_mismatch",
                "workspace": continuation.REFUSAL_SNAPSHOT_MISSING, "route": "plan_thread_route_mismatch"}[problem]
    assert result["reason"] == expected, result
    assert len(p.engine.calls) == 2
    assert not [r for r in list(custody.custody_rows(p.root))[before:]
                if r["type"] in (custody.START_REQUESTED, custody.STARTED)]


@pytest.mark.parametrize("recover", ["explicit", "background"])
def test_ambiguous_promotion_replays_one_authorized_turn(plan_setup, recover, monkeypatch):
    p = plan_setup
    prior = ready_plan(p)
    p.engine.fail_next = True
    unknown = p.start("Implement", continue_from=prior.run_id, mode="agent")
    key = unknown["pending_invocation_id"]
    record = custody.invocation_record(p.root, key)
    assert record["promotion"]["authorized_by_task_id"] == p.ctx.task_id
    sent = copy.deepcopy(p.engine.calls)
    original = sent[-1]
    custody._CUSTODY.clear()
    if recover == "explicit":
        recovered = p.start("", retry_of=key)
        assert recovered["status"] == "started", recovered
        assert recovered["promotion"] == record["promotion"]
        assert p.engine.calls == [*sent, original]
        rid = recovered["run_id"]
    else:
        from ouroboros.delegate_custody_reconcile import _recover_pending_invocation
        pending = next(r for r in custody.pending_invocations(p.root) if r["invocation_id"] == key)
        # The sweep's attached gateway already knows the store from its handshake.
        monkeypatch.setattr(p.engine, "store_identity", "store-plan", raising=False)
        monkeypatch.setattr(p.engine, "operations", lambda: [
            {"method": "POST", "path": "/v2/threads/:id/turns/lookup"}], raising=False)
        lookups = []

        def lookup(thread_id, body, *, idempotency_key):
            assert thread_id == prior.thread_id and (body, idempotency_key) == (original[1], original[2])
            lookups.append(idempotency_key)
            return {"status": "found", "storeId": "store-plan", "handle": {
                "jobId": "accepted-turn", "runId": p.engine.accepted[key]["runId"], "state": "running",
                "threadId": thread_id}}
        monkeypatch.setattr(p.engine, "lookup_thread_turn", lookup, raising=False)
        recovered = _recover_pending_invocation(p.root, p.engine, pending, may_read=True)
        assert (recovered["action"], recovered["state"]) == ("left_live", "running"), recovered
        assert lookups == [key] and p.engine.calls == sent
        rid = recovered["run_id"]
    assert len(p.engine.accepted) == 2 and len(p.engine.threads) == 1
    entry = current.run(p.root, rid)
    assert entry.invocation_id == key and entry.daemon_store_id == "store-plan"
    assert entry.thread_id == prior.thread_id and entry.promotion == record["promotion"]
    assert entry.authority_ceiling == prior.authority_ceiling and entry.execution_mode == "agent"


def test_second_promotion_cannot_race_an_unknown_first_send(plan_setup):
    p = plan_setup
    prior = ready_plan(p)
    p.engine.fail_next = True
    unknown = p.start("Implement", continue_from=prior.run_id, mode="agent")
    assert unknown["pending_invocation_id"]
    # An engine whose head observation is stale must still meet the host's pending handover fence.
    p.engine.threads[prior.thread_id]["thread"]["headRunId"] = prior.run_id
    other = p.start("Another implementation", continue_from=prior.run_id, mode="agent")
    assert other["reason"] == continuation.REFUSAL_SUPERSEDED, other
    assert len(p.engine.accepted) == 2


def test_job_identity_implements_the_thread_head_run(plan_setup):
    p = plan_setup
    prior = ready_plan(p)
    p.engine.runs[prior.run_id]["summary"].update(runId="physical-run", jobId=prior.run_id)
    p.engine.threads[prior.thread_id]["thread"]["headRunId"] = "physical-run"
    result = p.start("Implement", continue_from=prior.run_id, mode="agent")
    assert result["status"] == "started", result
    assert p.engine.calls[-1][1]["planRunId"] == "physical-run"


def test_readonly_ceiling_can_implement_readonly_but_not_gain_write_access(plan_setup):
    p = plan_setup
    p.snapshot["access"] = "readonly"
    prior = ready_plan(p)
    assert not prior.snapshot_id
    p.snapshot["access"] = "workspace_write"
    assert p.start(continue_from=prior.run_id, mode="agent")["reason"] == continuation.REFUSAL_AUTHORITY_WIDENED
    allowed = p.start(continue_from=prior.run_id, mode="agent", access="readonly")
    assert allowed["status"] == "started" and allowed["effective_access"] == "readonly", allowed


def test_a_promoted_writing_turn_is_not_told_of_a_scratch_its_thread_turn_cannot_carry(plan_setup, monkeypatch):
    """A thread's turn sends its engine execution geometry only (``thread_turn_request``), so a route that negotiates
    ``auxiliaryWritableRoots`` is still sent none for it. The writing turn restates its binding in its prompt (#2513): it is
    told it has none, and none is made, instead of being promised folders its engine never granted."""
    from ouroboros.delegate_start_instructions import UNOWNED_SCRATCH

    p = plan_setup
    prior = ready_plan(p)
    attempts, catalog = scratch_allocations(monkeypatch, made=True), p.engine.agent_capabilities

    def negotiating():
        found = catalog()
        for row in found["harnesses"]:
            row.update(writeMechanism="fs_sandbox", accessControl={"auxiliaryWritableRoots": True})
        return found

    monkeypatch.setattr(p.engine, "agent_capabilities", negotiating)
    result = p.start("Implement it", continue_from=prior.run_id, mode="agent")
    assert result["status"] == "started" and "service_gap" not in result, result
    path, request, key = p.engine.calls[-1]
    assert path == f"/v2/threads/{prior.thread_id}/turns" and request["access"] == "workspace_write"
    assert attempts == [] and not set(request.get("execution") or {}) - {"workspaceKind", "scopePaths", "isolation"}
    assert "auxiliaryWritableRoots" not in json.dumps([request, custody.invocation_record(p.root, key)["request"]])
    binding = next(part for part in request["instructions"].split("\n\n") if part.startswith("DELEGATED EXECUTION BINDING"))
    assert UNOWNED_SCRATCH in binding and request["prompt"].count(binding) == 1
    assert "your engine grants this run none (thread_turns_carry_no_grant:" in request["instructions"]
    for text in (request["instructions"], request["prompt"]):
        assert "this run's disposable scratch" not in text and "granted to this run" not in text, text


@pytest.mark.parametrize("access, thread, prepared", [
    ("workspace_write", True, False),  # its turn's grant would never reach its engine: none is made or named
    ("full", True, True),  # a full turn owns and names its scratch and sends no grant anyway
    ("workspace_write", False, True),  # an ordinary start keeps its negotiated grant
])
def test_a_thread_turn_is_prepared_only_the_scratch_it_owns_not_a_grant_it_cannot_carry(tmp_path, monkeypatch, access, thread, prepared):
    from ouroboros import tool_access_paths, workspace_preflight
    from ouroboros.subagent_work_order import session_service_directories

    made, asked = workspace_preflight.ServiceDirectories(roots=("/scratch",), scratch="/scratch"), []
    monkeypatch.setattr(tool_access_paths, "canonical_data_root", lambda _ctx: tmp_path)
    monkeypatch.setattr(workspace_preflight, "session_service_directories", lambda *a, **k: asked.append(k) or made)
    got = session_service_directories(
        SimpleNamespace(drive_root=tmp_path, task_id="t1"), SimpleNamespace(engine_ref=None), SimpleNamespace(route_id="route"),
        SimpleNamespace(access=access, mode="agent"), snapshot=SimpleNamespace(snapshot_id="snap-1"), payload=False,
        execution_root=str(tmp_path), thread=thread)
    assert [call["access"] for call in asked] == ([access] if prepared else [])
    if prepared:
        assert got == made
    else:  # a typed limitation that is no failed preparation: it reports no service gap
        assert got.limitation.startswith("thread_turns_carry_no_grant:") and (got.roots, got.scratch) == ((), "")
        assert workspace_preflight.preparation_failure(got.limitation) == ""
