"""Each hosted seat negotiates its own tier once per new command."""
import asyncio
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import remote_placement
from ouroboros import reviewer_slot_config as pool
from ouroboros.gateways.claudexor import ClaudexorGateway
from ouroboros.review_execution import (
    AgentSessionReviewExecutor,
    ReviewAssignment,
    ReviewRouteUnavailable,
    SessionInvocation,
    run_delegated_review_session,
)
from ouroboros.review_session_preparation import (
    prepare_review_processing,
    prepare_review_session_request,
    review_route_capabilities,
    seat_service_directories,
)
from ouroboros.review_session_usage import recorded_source_delivery
from ouroboros.subagents import DelegationRoute, delegated_run_shape
from ouroboros.supervisor_route import processing_source
from tests._review_session_route_shared import FakeGateway, _agent_request
from tests._review_session_route_shared import fake_route as fake_route
from tests._socket_seal import block_network_except_socketpair
from tests.review_pool_rosters import pool_roster, pool_seat
from tests.test_plan_explicit_continuation import harness as _harness, plan_session as _plan_session

harness, plan_session = _harness, _plan_session


@pytest.fixture(autouse=True)
def sealed(monkeypatch):
    block_network_except_socketpair(monkeypatch, lambda *_a, **_kw: pytest.fail("unexpected network access"))


def _settings(tier, target="fake-review=small"):
    row = pool_seat("reader", target, kind="agent_session", access="readonly", processing_preference=tier)
    return {"OUROBOROS_SUBAGENTS": pool_roster(row), "OUROBOROS_PROCESSING_PREFERENCE": "fast"}


def _choose_fast(settings, *, remote=False):
    """Use the Settings writer, including the empty marker in the saved catalog."""
    ref = {}
    if remote:
        ref = {"kind": "remote", "connection": "server", "ssh_host": "test.invalid", "engine_home": "/home/test/engine",
               "store": "11111111-2222-4333-8444-555555555555", "principal": "uid:1001"}
        settings[remote_placement.COMPUTERS_KEY] = {"reader": "server"}
        settings["OUROBOROS_ENGINE_CONNECTIONS"] = [
            {"name": "server", "trusted": True, "ssh_host": ref["ssh_host"], "engine_home": ref["engine_home"]}]
        settings["OUROBOROS_ENGINE_TRUST"] = {"server": {"store": ref["store"], "principal": ref["principal"]}}
    remote_placement.bind_agent_fast(settings, "reader", {})
    return ref


@pytest.fixture
def engine(monkeypatch, fake_route):
    """Count reads across headroom, the real input-limit projection and request preparation."""
    gateway = FakeGateway()
    gateway.engine_build_sha = "a" * 40
    gateway.ask_input_limits = ClaudexorGateway.ask_input_limits.__get__(gateway)
    gateway.catalog_reads = []
    gateway.tiers = ["standard", "economy", "fast"]
    gateway.catalog_entry.update(promptCacheTtls=["1h"], inputLimits=[{
        "scope": "turn_text", "unit": "unicode_scalars", "limit": 91_000, "source": "fixture",
        "verified_against": "engine v1", "askPromptBudget": {"shape": "ordinary_initial_attempt",
                                                           "engineOverheadMax": 1000}}])

    def capabilities():
        gateway.catalog_reads.append(True)
        return {"runControlKeys": ["strictModel", "promptCacheTtl"], "harnesses": [
            {"id": "other", "processingPreferences": ["standard", "economy", "fast"]},
            {**gateway.catalog_entry, "processingPreferences": gateway.tiers}]}

    gateway.agent_capabilities = capabilities
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "1h")
    monkeypatch.setattr("ouroboros.execution_domain.native_gateway", lambda **_kw: gateway)
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", lambda: gateway)
    return gateway


@pytest.mark.parametrize(("tier", "offered", "target", "sent"), [
    ("standard", ["standard"], "fake-review", "standard"),
    ("economy", ["standard"], "fake-review=small", None),
])
def test_admission_and_receipt_share_one_catalog(tmp_path, engine, monkeypatch, tier, offered, target, sent):
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "fast")
    slot, = pool.review_pool_slots(_settings(tier, target))
    # This carrier comes from the configured row, independently of the old resolved preference.
    assert slot.row_processing == {"processing_preference": tier}
    slot = replace(slot, processing_preference="fast")
    request = _agent_request(session_root=str(tmp_path))
    engine.tiers = offered
    executor = AgentSessionReviewExecutor(ReviewAssignment(request, slot, call_id="read", custody_root=tmp_path))
    result = executor.execute()
    assert engine.catalog_reads == [True]
    [body], [token] = engine.start_requests, engine.start_keys
    start = custody.invocation_record(tmp_path, token)
    assert start["request"] == body and start["row_processing"] == tier
    assert body.get("processingPreference") == sent and ("processingPreference" in body) == bool(sent)
    assert body.get("strictModel") == (True if "=" in target else None)
    assert body["promptCacheTtl"] == "1h"
    facts = result.usage["review_source_delivery"]
    assert facts["first_send_bytes"] == len(json.dumps(body, ensure_ascii=False).encode())
    assert facts["input_limit"]["prompt_budget"] == 90_000
    receipt = facts["processing"]
    assert receipt == start["processing"] == recorded_source_delivery(start)["processing"]
    assert receipt == {"requested": tier, "submitted": sent, "observed": "unknown", "source": "host_request",
                       "reason": "submitted" if sent else "processing_not_submitted"}


def test_a_malformed_offer_cannot_drop_the_choice_or_pay_for_a_fresh_review(tmp_path, engine, monkeypatch):
    """Headroom and strictness are both readable, but the selected harness's tier list is not."""
    stamps = []
    call = SessionInvocation("task", "multi_model_review", "reader", 30,
                             session_route=DelegationRoute("fake-review", "small"),
                             dispatch_stamp=lambda: stamps.append(True),
                             row_processing={"processing_preference": "economy"})

    def send():
        return run_delegated_review_session(prompt="Review", root=str(tmp_path), custody_drive=tmp_path, invocation=call)

    engine.tiers = ["economy", None]
    with monkeypatch.context() as bad:
        bad.setattr(custody, "record_start_requested", lambda *a, **kw: pytest.fail("unexpected START"))
        with pytest.raises(ReviewRouteUnavailable) as refusal:
            send()
    assert refusal.value.code == "review_capability_unread" and refusal.value.delegated_start_unrequested
    assert engine.catalog_reads == [True] and not stamps and not engine.start_requests
    engine.tiers = ["economy"]
    send()
    [wire] = engine.start_requests
    assert wire["processingPreference"] == "economy" and wire["strictModel"]
    assert engine.catalog_reads == [True, True] and stamps == [True]


@pytest.mark.parametrize("bounded", [False, True])
def test_local_result_pages_only_when_the_negotiated_tier_pushes_the_post_over_limit(tmp_path, monkeypatch, bounded):
    from ouroboros import review_session_preparation as preparation
    from ouroboros.review_execution import review_session_output_schema
    from ouroboros.tools.review_result import _retrieving_task

    root = tmp_path / "repo"
    root.mkdir()
    prompt = _retrieving_task("Review the result.", None, 'Строка "A"\n' * 1000)
    route = DelegationRoute("fake-review", "small", profile_id="first")
    call = SessionInvocation("result-size", "multi_model_review", "reader", 30,
                             output_schema=review_session_output_schema("multi_model_review", "array"),
                             row_processing={"processing_preference": "fast",
                                             "processing_chosen_on": ["claudexor::fake-review=small", False]})
    limit = {"prompt_budget": len(prompt) + len(call.instructions)} if bounded else None

    def prepare(offered):
        facts = {}
        catalog = {"harnesses": [{"id": route.route_id, "processingPreferences": offered}]}
        body = prepare_review_session_request(call, route, prompt=prompt, root=str(root), thread_id="",
            schema_asked=True, input_limit=limit, source_root=tmp_path / "data", delivery_facts=facts,
            capabilities=catalog, engine={})
        return body, facts

    plain, _ = prepare([])
    expected = {**plain, "processingPreference": "fast"}
    cap = len(preparation._post_body(expected))
    monkeypatch.setattr(preparation, "ENGINE_POST_BODY_BYTES", cap)
    assert prepare(["fast"])[0] == expected  # even if the receipt's JSON with spaces is larger
    monkeypatch.setattr(preparation, "ENGINE_POST_BODY_BYTES", cap - 1)
    assert prepare([])[0] == plain
    body, facts = prepare(["fast"])
    assert len(preparation._post_body(body)) <= cap - 1
    assert {**body, "prompt": prompt} == expected and facts["processing"]["submitted"] == "fast"
    page = facts["turn_sources"]["prompt"]
    assert page["session_relative_path"] in body["prompt"] and page["sha256"] in body["prompt"]
    assert (root / page["session_relative_path"]).read_bytes() == prompt.encode()
    assert preparation.review_rejoin_prompt(prompt, body, facts) == body["prompt"]


def test_result_tool_sends_the_own_tier_and_books_what_the_engine_reported(tmp_path, engine):
    from ouroboros.settings_integrity import task_settings_scope, task_settings_snapshot
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_change import run_review_change
    from tests._usage_store_testing import ledger_rows

    settings = _settings("fast")
    _choose_fast(settings)
    repo, drive = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id="task-result")
    attempts = [{"attemptId": "a01", "processing": {"requested": "fast", "observed": "standard"},
                 "processingCostBasis": {"kind": "included"},
                 "usageCost": {"cashUsd": 0, "cashKnowledge": "exact", "valuationUsd": 3.25}}]
    FakeGateway.detail["attemptExecution"] = attempts
    with task_settings_scope(task_settings_snapshot(settings, {})):
        wave = run_review_change(ctx, subject="result", answer="The report is ready.")
        again = run_review_change(ctx, subject="result", answer="The report is ready.")
    assert wave["aggregate"] == "PASS", wave
    [body], [key] = engine.start_requests, engine.start_keys
    assert body["processingPreference"] == "fast" and body["outputSchema"]["required"] == ["findings"]
    start = custody.invocation_record(drive, key)
    assert start["processing"]["submitted"] == "fast" and start["processing"]["observed"] == "unknown"
    assert again["record_id"] == wave["record_id"]
    assert engine.start_keys == [key] and engine.catalog_reads == [True]
    [booked] = [row for row in ledger_rows(drive) if row["kind"] == "subscription_session"]
    assert booked["attempt_execution"] == attempts
    assert booked["cost_usd"] == 0 and booked["cost_final"] is True


def test_a_session_with_only_the_old_resolved_preference_starts_without_it(tmp_path, engine):
    slot, = pool.review_pool_slots(_settings(""))
    assert slot.row_processing == {}
    slot = replace(slot, processing_preference="fast")
    request = _agent_request(session_root=str(tmp_path))
    executor = AgentSessionReviewExecutor(ReviewAssignment(request, slot, call_id="legacy", custody_root=tmp_path))
    executor.execute()
    [body], [token] = engine.start_requests, engine.start_keys
    assert "processingPreference" not in body
    start = custody.invocation_record(tmp_path, token)
    assert start["row_processing"] == "" and start["processing"] == {"requested": ""}


def test_context_turn_reuses_the_strict_admission_and_sends_only_explicit_options(tmp_path, engine):
    from ouroboros.gateways.claudexor_metadata import HARNESS_MODELS_PATH

    engine.catalog_entry["id"] = "cursor"
    engine.operations = lambda: [{"method": "GET", "path": HARNESS_MODELS_PATH, "parameters": [
        {"location": "query", "name": "view", "enum": ["accounts"]},
        {"location": "query", "name": "includeModelContexts", "enum": ["true"]}]}]
    route = DelegationRoute("cursor", "context/1m/test-high")
    catalog = review_route_capabilities(engine, route, delegated_run_shape(False), None, check_headroom=False)
    turn = SessionInvocation("plan", "plan_review", "seat", 20, use_thread=True,
                             row_processing={"processing_preference": "economy"})
    body = prepare_review_session_request(turn, route, prompt="next", root=str(tmp_path), thread_id="thread",
                                          gateway=engine, schema_asked=False, admitted_context=catalog)
    assert engine.catalog_reads == [True]
    assert body["strictModel"] is True and body["processingPreference"] == "economy"


def test_writable_seat_uses_its_admission_for_the_scratch_grant(tmp_path, engine):
    shape = delegated_run_shape(False, "workspace_write")
    route = DelegationRoute("fake-review")
    catalog = review_route_capabilities(engine, route, shape, None, check_headroom=True)
    service = seat_service_directories(engine, route.route_id, shape, tmp_path, "task", "op", str(tmp_path),
                                       capabilities=catalog)
    assert service.limitation.startswith("auxiliary_roots_unsupported") and engine.catalog_reads == [True]


def test_neither_legacy_defaults_nor_an_old_placement_authorize_speed(monkeypatch, tmp_path):
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "fast")
    for tier, computer in (("", "server"), ("fast", "server"), ("fast", "")):
        settings = _settings(tier, "codex")
        if computer:
            settings["OUROBOROS_SUBAGENT_COMPUTERS"] = {"reader": computer}
        slot, = pool.review_pool_slots(settings)
        assert slot.engine == computer
        invocation = SessionInvocation("task", "scope_review", "reader", 30, row_processing=slot.row_processing)
        body = prepare_review_session_request(
            invocation, DelegationRoute("codex"), prompt="read", root=str(tmp_path), thread_id="", schema_asked=False,
            engine={"engine_ref": {"kind": "remote", "connection": computer}} if computer else {},
            capabilities={"harnesses": [{"id": "codex", "processingPreferences": ["fast"]}]})
        assert "processingPreference" not in body


def test_the_physical_marker_is_required_on_the_original_document(tmp_path):
    settings = _settings("fast", "codex")
    _choose_fast(settings)
    frozen = pool.catalog_review_row(settings, "reader")
    assert frozen.row_processing == {"processing_preference": "fast", "processing_chosen_on": ["claudexor::codex=", False]}
    assert "row_processing" not in asdict(frozen)
    assert asdict(frozen) == asdict(replace(frozen, row_processing={}))
    assert replace(frozen, effort="high").row_processing == frozen.row_processing
    # An old writer saves bare Fast, or omits the marker. Neither can reuse the companion.
    bare = remote_placement.agent_catalog_view(settings)
    missing = {**settings, "OUROBOROS_SUBAGENTS": pool_roster(pool_seat("reader", "codex", kind="agent_session"))}
    assert pool.catalog_review_row(bare, "reader").row_processing == {"processing_preference": "fast"}
    assert pool.catalog_review_row(missing, "reader").row_processing == {}
    settings[remote_placement.COMPUTERS_KEY] = {"reader": "server"}
    moved, = pool.review_pool_slots(settings)
    assert moved.engine == "server" and moved.row_processing == frozen.row_processing
    body = prepare_review_session_request(
        SessionInvocation("task", "scope_review", "reader", 30, row_processing=moved.row_processing),
        DelegationRoute("codex"), prompt="read", root=str(tmp_path), thread_id="", schema_asked=False,
        engine={"engine_ref": {"kind": "remote", "connection": "server"}},
        capabilities={"harnesses": [{"id": "codex", "processingPreferences": ["fast"]}]})
    assert "processingPreference" not in body


def test_acceleration_is_checked_against_the_serving_engine_and_its_trusted_recipient():
    from ouroboros.delegate_start_claims import _recipient_digest

    server = {"kind": "remote", "connection": "server", "ssh_host": "machine", "engine_home": "/home/engine",
              "store": "first", "principal": "worker"}
    remote = {"processing_chosen_on": ["claudexor@server::codex=model", False],
              "processing_recipient": _recipient_digest(server)}
    local = {"processing_chosen_on": ["claudexor::codex=auto", False]}

    def sent(source, actual):
        body = {"primaryHarness": "codex"}
        catalog = {"harnesses": [{"id": "codex", "processingPreferences": ["fast"]}]}
        prepare_review_processing(body, preference="fast", origin=source, facts={},
                                  engine={"engine_ref": actual} if actual else {}, capabilities=catalog)
        return body.get("processingPreference")

    assert sent(local, {}) == sent(remote, server) == "fast"
    assert sent(None, {}) is None and sent(local, {"kind": "work"}) is None
    assert sent(local, server) is None and sent(remote, {}) is None
    assert sent(remote, {**server, "store": "replacement"}) is None


@pytest.mark.parametrize("command", ["direct", "turn", "continue"])
@pytest.mark.parametrize("tier,chosen,model,profile,submitted", [
    ("fast", ["claudexor::fake-review=small", False], "other", "second", True),
    ("fast", ["claudexor::other=small", False], "small", "first", False),
])
def test_review_request_checks_the_recorded_assignment(tmp_path, engine, monkeypatch, command, tier, chosen,
                                                       model, profile, submitted):
    """The row's Fast stays on its payer even across a model or account choice."""
    from ouroboros import config
    from ouroboros.observability import write_blob
    from ouroboros.review_continuation import _start_requested
    from ouroboros.review_thread_continuity import thread_turn_request

    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    engine.tiers = ["fast"]
    proof = {"processing_chosen_on": chosen}
    if command == "continue":
        monkeypatch.setattr("ouroboros.execution_domain.run_gateway", lambda *_: engine)
        body = {"prompt": "continue", "primaryHarness": "fake-review", "harnesses": ["fake-review"],
                "authPreference": "subscription", "model": model, "credentialProfileId": profile or None}
        assert custody.record_start_requested(tmp_path, task_id="task", invocation_id="first", idempotency_key="first",
                                              route="fake-review", request=body, row_processing=tier,
                                              processing={"requested": tier, "choice": proof})
        # Even if an older request carried the field, the new START has to negotiate it again.
        template = {**body, "continueFrom": "stopped", "processingPreference": tier}
        decision = {"invocation_id": "next", "origin_invocation_id": "first", "operation_id": "op-next",
                    "surface": "multi_model_review", "request_ref": write_blob(tmp_path, template, kind="json")}
        assert _start_requested(tmp_path, "task", "reader", decision, {}, None)
        start = custody.invocation_record(tmp_path, "next")
        assert start["row_processing"] == tier and start["processing"]["choice"] == proof
        wire, receipt = start["request"], recorded_source_delivery(start)["processing"]
        assert _start_requested(tmp_path, "task", "reader", decision, {}, None) is False
    else:
        turn = command == "turn"
        call = SessionInvocation("task", "plan_review" if turn else "scope_review", "reader", 30, use_thread=turn,
                                 row_processing={"processing_preference": tier, **proof})
        facts = {}
        body = prepare_review_session_request(call, DelegationRoute("fake-review", model, profile_id=profile),
            prompt="review", root=str(tmp_path), thread_id="thread" if turn else "", schema_asked=False,
            engine={}, capabilities=engine.agent_capabilities(), delivery_facts=facts)
        wire, receipt = thread_turn_request(body) if turn else body, facts["processing"]
    assert wire["model"] == model and (wire.get("credentialProfileId") or "") == profile
    assert ("processingPreference" in wire) is submitted
    assert wire.get("processingPreference") == receipt["submitted"] == (tier if submitted else None)
    assert receipt["requested"] == tier and receipt["observed"] == "unknown"
    assert receipt["reason"] == ("submitted" if submitted else "processing_not_submitted")
    assert "choice" not in receipt and "processing_chosen_on" not in wire


@pytest.mark.parametrize("support", [True, False])
def test_pending_replay_and_bound_collection_do_not_renegotiate(tmp_path, engine, support):
    from tests._usage_store_testing import ledger_rows

    engine.tiers = ["standard"] if support else []
    FakeGateway.start_error = TimeoutError("lost")
    state = {}
    invocation = SessionInvocation("review", "scope_review", "reader", 30, session_route=DelegationRoute("fake-review"),
                                   operation_id="op", retry_state=state, row_processing={"processing_preference": "standard"})

    def send(call):
        return run_delegated_review_session(prompt="read", root=str(tmp_path), custody_drive=tmp_path, invocation=call)

    with pytest.raises(TimeoutError):
        send(invocation)
    [key], [body] = engine.start_keys, engine.start_requests
    assert state["pending_invocation_id"] == key
    before = custody.invocation_record(tmp_path, key)
    state["processing"] = {"requested": "economy"}
    engine.tiers = ["economy"] if support else ["standard", "economy"]
    changed = replace(invocation, row_processing={"processing_preference": "economy"},
                      source_delivery={"processing": {"requested": "economy"}})
    replay = send(changed)
    assert engine.start_requests == [body, body] and engine.start_keys == [key, key]
    assert replay["review_source_delivery"]["processing"] == before["processing"]
    assert "processing" not in state
    again = send(replace(changed, retry_state={"pending_invocation_id": key}))
    assert again["run_id"] == replay["run_id"] and engine.start_keys == [key, key]
    assert engine.catalog_reads == [True]
    assert len([row for row in ledger_rows(tmp_path) if row["kind"] == "subscription_session"]) == 1


def test_reviewer_only_carries_its_rows_proof_across_a_filtered_panel(tmp_path, monkeypatch):
    from ouroboros.review_dispatch import review_reconciliation_identity
    from ouroboros.tools import review, review_multi_model
    from ouroboros.tools.review_admission import drop_api_rows

    settings = {"OUROBOROS_SUBAGENTS": pool_roster(
        pool_seat("packet", "test/other"),
        pool_seat("reader", "codex", kind="agent_session", processing_preference="fast"))}
    _choose_fast(settings, remote=True)
    source = {"processing_preference": "fast", **processing_source(remote_placement.agent_fast_source(settings, "reader"))}
    panel = pool.compose_review_panel(snapshot=settings, surface="change")
    other, reader = panel.seats
    slot = reader.slot
    assert slot.row_processing == source and source["processing_recipient"]
    with pool.composed_review_pool((other, reader)):
        plan = drop_api_rows(pool.commit_triad_delivery())
    assert plan["slot_ids"] == ["reader"]
    assert "row_processing" not in asdict(slot)
    assert asdict(slot) == asdict(replace(slot, row_processing=None))
    ids = [review_reconciliation_identity(_agent_request(), [s], root_task_id="root")
           for s in (slot, replace(slot, row_processing=None))]
    assert ids[0] == ids[1]
    delivered = []

    def run(request, *, slots, **_kwargs):
        delivered.extend(slots)
        return SimpleNamespace(actors=[{"slot_id": "reader", "status": "ok", "raw_text": "[]"}])

    monkeypatch.setattr("ouroboros.review_substrate.run_review_request", run)
    monkeypatch.setattr(review, "LLMClient", lambda: object())
    monkeypatch.setattr(review, "_parse_model_response", lambda _model, payload, _headers: payload)
    ctx = SimpleNamespace(task_id="read", drive_root=tmp_path, task_metadata={})
    asyncio.run(review_multi_model._multi_model_review_async(
        "read", "", plan["models"], ctx, routes=plan["routes"], row_plan=plan, session_task="read",
        session_root=str(tmp_path), checking_source={}, layer="core"))
    [picked] = delivered
    assert picked.row_processing == source and "row_processing" not in asdict(picked)


def test_an_unmarked_preflight_seat_names_its_own_choice_in_the_record():
    from ouroboros.tools.parallel_review import _describe_review_wave

    settings = _settings("standard")
    settings["OUROBOROS_SUBAGENTS"] = pool_roster(
        pool_seat("other", "test/other"), pool_seat("reader", "fake-review=small", kind="agent_session",
                                                    marked=False, processing_preference="standard"))
    panel = pool.compose_review_panel(["reader"], surface="preflight", snapshot=settings)
    assert panel.seats[0].slot.row_processing["processing_preference"] == "standard"
    with pool.composed_review_pool(panel.seats):
        plan = pool.commit_triad_delivery()
    wave = _describe_review_wave({"row_plan": plan}, started_ts="", retry_key="",
                                 wave_refusal="", exited=False, early="")
    [row] = wave["rows"]
    assert row["processing_preference"] == "standard" and row["slot_id"] == "reader"


def test_new_run_uses_the_frozen_choice_but_never_infers_it_from_a_predecessor_body(tmp_path, engine, monkeypatch):
    from ouroboros.observability import write_blob
    from ouroboros.review_continuation import _start_requested

    monkeypatch.setattr("ouroboros.execution_domain.run_gateway", lambda *_: engine)
    template = {"prompt": "continue", "primaryHarness": "fake-review", "harnesses": ["fake-review"],
                "processingPreference": "fast", "continueFrom": "earlier", "authPreference": "subscription"}
    for before, selected, submitted in (("unbound", None, None), ("blank", "", None),
                                         ("bare", "fast", None), ("chosen", "standard", "standard")):
        original = {"row_processing": selected} if selected is not None else {}
        assert custody.record_start_requested(tmp_path, task_id="task", invocation_id=before, idempotency_key=before, route="fake-review",
                                               request={"prompt": "initial", "processingPreference": "fast"}, **original)
        key = before + "-next"
        choice = {"invocation_id": key, "origin_invocation_id": before, "operation_id": "op-" + key,
                  "surface": "multi_model_review", "request_ref": write_blob(tmp_path, template, kind="json")}
        assert _start_requested(tmp_path, "task", "reader", choice, {}, None)
        start = custody.invocation_record(tmp_path, key)
        assert start["request"].get("processingPreference") == submitted
        assert start["processing"].get("requested") == start.get("row_processing") == selected
        if before == "bare":
            assert start["processing"]["reason"] == "processing_not_submitted"
        assert _start_requested(tmp_path, "task", "reader", choice, {}, None) is False
    assert engine.catalog_reads == [True, True]


def test_continue_retries_the_recorded_plan_choice_after_a_catalog_failure(plan_session, engine, monkeypatch):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_ledger import load_record
    from tests.test_plan_explicit_continuation import _call, _offered, _participant, _settled, _write

    h, ctx = plan_session, plan_session.make_ctx()
    monkeypatch.setattr(pool, "_last_execution_path", lambda: h.drive / "last.json")
    original = replace(h.state["slots"][0], row_processing={"processing_preference": "standard"})
    h.state["slots"] = [original]
    _write(ctx, ask=["s2"])
    stopped, _ = _offered(h, ctx)
    ask, _ = _participant(h)
    engine.catalog_reads.clear()  # Count only the continuation, independent of the first ask's preflight.
    selection = [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]
    h.state["slots"] = [replace(original, row_processing={"processing_preference": "economy"})]
    failures = [ClaudexorUnavailable("daemon_unreachable", "catalog timed out"), {}, {"harnesses": []}]
    reads = []

    def unread():
        error = failures[len(reads)]
        reads.append(error)
        if isinstance(error, Exception):
            raise error
        return error

    keys = set()
    with monkeypatch.context() as bad:
        bad.setattr(engine, "agent_capabilities", unread)
        for index, failure in enumerate(failures):
            text, result = _call(ctx, continue_seats=selection)
            assert result.code == "TOOL_ERROR" and "PLAN_CONTINUATION_UNSENT" in text, text
            assert getattr(failure, "code", "review_capability_unread") in text
            [seat] = load_record(h.drive, ask["record_id"])["rows"]
            [decision] = seat["continuations"]
            keys.add(decision["invocation_id"])
            assert custody.invocation_record(h.drive, decision["invocation_id"]) is None
            assert len(reads) == index + 1 and len(h.engine.turns) == 1

    _call(ctx, continue_seats=selection)
    answered = _settled(h, "answered")
    assert answered["operation_id"] == decision["operation_id"]
    (_, _, first), (thread, turn, key) = h.engine.turns
    assert keys == {key} and first != key and thread == "thread-1"
    assert turn["processingPreference"] == custody.invocation_record(h.drive, key)["row_processing"] == "standard"
    _call(ctx, continue_seats=selection)
    assert len(h.engine.turns) == 2 and engine.catalog_reads == [True]


def test_plan_successor_checks_the_new_ask_budget_before_start(plan_session, engine, monkeypatch):
    from ouroboros.review_ledger import load_record
    from tests.test_plan_explicit_continuation import _call, _offered, _participant, _settled, _write

    h, ctx = plan_session, plan_session.make_ctx()
    monkeypatch.setattr(pool, "_last_execution_path", lambda: h.drive / "last.json")
    h.state["slots"] = [replace(h.state["slots"][0], session_access="readonly",
                                row_processing={"processing_preference": "standard"})]
    _write(ctx, ask=["s2"])
    stopped, _ = _offered(h, ctx)
    ask, _ = _participant(h)
    selection = [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]
    [(thread, first, key)] = h.engine.turns
    before = custody.invocation_record(h.drive, key)["work_order_source_request"]
    prompt = "Continue 📌"
    monkeypatch.setattr("ouroboros.review_continuation.continuation_prompt", lambda *_: prompt)
    chars = len(prompt) + len(first["instructions"])
    [rule] = engine.catalog_entry["inputLimits"]
    engine.catalog_reads.clear()
    monkeypatch.setitem(rule, "limit", chars + rule["askPromptBudget"]["engineOverheadMax"] - 1)
    text, result = _call(ctx, continue_seats=selection)
    assert result.code == "TOOL_ERROR" and "PLAN_CONTINUATION_UNSENT" in text and "input_too_large" in text, text
    [decision] = load_record(h.drive, ask["record_id"])["rows"][0]["continuations"]
    token = decision["invocation_id"]
    assert custody.invocation_record(h.drive, token) is None
    assert len(h.engine.turns) == 1 and engine.catalog_reads == [True]

    rule["limit"] += 1  # The same decision now fits exactly, including instructions.
    _call(ctx, continue_seats=selection)
    _settled(h, "answered")
    _, (continued, turn, sent) = h.engine.turns
    assert (continued, sent, turn["prompt"], turn["instructions"]) == (thread, token, prompt, first["instructions"])
    limit = custody.invocation_record(h.drive, token)["work_order_source_request"]["input_limit"]
    assert limit["prompt_budget"] == limit["prompt_chars"] == chars and limit["fits"]
    assert custody.invocation_record(h.drive, key)["work_order_source_request"] == before
    rule["limit"] = 1
    _call(ctx, continue_seats=selection)
    assert len(h.engine.turns) == 2 and engine.catalog_reads == [True, True]


def test_ask_turn_uses_the_saved_budget_until_a_new_catalog_withdraws_it(engine, monkeypatch):
    from ouroboros.review_continuation import ContinuationRefused, _continuation_source_request

    body = {"_thread_id": "thread", "mode": "ask", "primaryHarness": "fake-review", "prompt": "ab"}
    previous = {"work_order_source_request": {"input_limit": {"prompt_budget": 1}}}
    with pytest.raises(ContinuationRefused, match="input_too_large"):
        _continuation_source_request(previous, body, stages_workspace=False, gateway=engine)
    assert not engine.catalog_reads
    [rule] = engine.catalog_entry["inputLimits"]
    monkeypatch.setitem(rule["askPromptBudget"], "shape", "unknown")
    facts = _continuation_source_request(previous, body, stages_workspace=False, gateway=engine,
                                         catalog=engine.agent_capabilities())
    assert "input_limit" not in facts and engine.catalog_reads == [True]


@pytest.mark.parametrize("thread,mode,tier", [
    (False, "ask", "standard"), (True, "agent", "standard"), (True, "ask", ""),
])
def test_continuation_post_boundary_is_the_final_local_wire(tmp_path, engine, monkeypatch, thread, mode, tier):
    from ouroboros import review_session_preparation as prep
    from ouroboros.observability import write_blob
    from ouroboros.review_continuation import ContinuationRefused, _start_requested
    from ouroboros.review_thread_continuity import thread_turn_request

    monkeypatch.setattr("ouroboros.execution_domain.run_gateway", lambda *_: engine)
    body = {"mode": mode, "access": "readonly" if mode == "ask" else "workspace_write",
            "primaryHarness": "fake-review", "harnesses": ["fake-review"], "authPreference": "subscription",
            "scope": {"kind": "project", "root": str(tmp_path), "ephemeral": True},
            "instructions": "Read.", "prompt": 'Continue "π"\n'}
    if mode == "agent":
        body["execution"] = {"workspaceRoot": str(tmp_path / "copy"), "delegated": True, "isolation": "live"}
    if thread:
        body.update(_thread_id="thread", _use_thread=True)
    else:
        body["continueFrom"] = "stopped"
    # A one-shot continuation and an Agent turn have no ordinary ASK framing.
    monkeypatch.setitem(engine.catalog_entry["inputLimits"][0], "limit", 1)
    original = {**body, "prompt": "Read."}
    original.pop("continueFrom", None)
    saved = {"input_limit": {"prompt_budget": 10}} if tier else {}
    assert custody.record_start_requested(tmp_path, task_id="task", invocation_id="first", idempotency_key="first",
                                          route="fake-review", request=original, row_processing=tier,
                                          work_order_source_request=saved)
    decision = {"invocation_id": "next", "origin_invocation_id": "first", "operation_id": "op-next",
                "surface": "plan_review" if thread else "multi_model_review", "thread_id": body.get("_thread_id", ""),
                "request_ref": write_blob(tmp_path, body, kind="json")}
    expected = {**body, **({"processingPreference": tier} if tier else {})}
    size = len(prep._post_body(thread_turn_request(expected) if thread else expected))
    assert len(json.dumps(expected, ensure_ascii=False).encode()) > size
    monkeypatch.setattr(prep, "ENGINE_POST_BODY_BYTES", size - 1)
    with pytest.raises(ContinuationRefused) as refusal:
        _start_requested(tmp_path, "task", "reader", decision, {}, None)
    assert refusal.value.reason == "input_too_large" and f"{size} bytes" in str(refusal.value)
    assert custody.invocation_record(tmp_path, "next") is None

    monkeypatch.setattr(prep, "ENGINE_POST_BODY_BYTES", size)
    assert _start_requested(tmp_path, "task", "reader", decision, {}, None)
    start = custody.invocation_record(tmp_path, "next")
    assert start["request"] == expected
    if tier:
        assert start["work_order_source_request"]["input_limit"]["fits"] is False
    monkeypatch.setattr(prep, "ENGINE_POST_BODY_BYTES", 1)
    assert _start_requested(tmp_path, "task", "reader", decision, {}, None) is False
    assert engine.catalog_reads == ([True, True] if tier else [])


@pytest.mark.parametrize(("remote", "changed"), [(False, False), (True, False), (True, True)])
def test_continuation_uses_only_the_first_start_for_the_payment_source(tmp_path, engine, monkeypatch, remote, changed):
    """Settings, placement, payer, START, bound custody and successor all run on real synthetic records."""
    from ouroboros.delegate_custody_current import run
    from ouroboros.delegate_custody_reconcile import recovered_custody
    from ouroboros.observability import write_blob
    from ouroboros.review_continuation import _start_requested

    settings = _settings("fast")
    ref = _choose_fast(settings, remote=remote)
    proof = processing_source(remote_placement.agent_fast_source(settings, "reader"))
    chosen = "claudexor@server::fake-review=small" if remote else "claudexor::fake-review=small"
    assert proof["processing_chosen_on"] == [chosen, False]
    assert bool(proof.get("processing_recipient")) == remote
    slot, = pool.review_pool_slots(settings)
    assert slot.row_processing == {"processing_preference": "fast", **proof}
    engine.engine_ref = ref or None
    engine.tiers = [] if remote else ["fast"]  # Enable a previously unsupported option on the next command.
    request = _agent_request(session_root=str(tmp_path))
    result = AgentSessionReviewExecutor(ReviewAssignment(request, slot, call_id="first", custody_root=tmp_path)).execute()
    [initial], [token] = engine.start_requests, engine.start_keys
    assert initial.get("processingPreference") == (None if remote else "fast")
    start = custody.invocation_record(tmp_path, token)
    assert start["row_processing"] == start["processing"]["requested"] == "fast"
    assert start["processing"]["choice"] == proof
    assert "choice_id" not in proof
    assert start["processing"]["reason"] == ("processing_not_submitted" if remote else "submitted")
    assert start.get("engine_ref", {}) == ref
    assert "choice" not in result.usage["review_source_delivery"]["processing"]
    assert recorded_source_delivery(start)["processing"] == result.usage["review_source_delivery"]["processing"]
    assert not proof.keys() & initial.keys()
    bound = run(tmp_path, "run-1")
    assert bound.processing_source == proof and bound.row_processing == bound.processing_preference == "fast"

    # The origin alone owns the tier and proof, even if the preceding turn recorded another choice.
    engine.tiers = ["fast", "economy"]
    if remote:
        monkeypatch.setattr("ouroboros.execution_domain.run_gateway", lambda *_: engine)
        if changed:
            engine.engine_ref = {**ref, "store": "replacement"}
    other = {"processing_chosen_on": ["claudexor::other=auto", False], "processing_recipient": "later"}
    assert custody.record_start_requested(tmp_path, task_id=request.task_id, invocation_id="other", idempotency_key="other",
                                          request=initial, row_processing="economy", route="fake-review",
                                          processing={"requested": "economy", "choice": other}, engine_ref=ref)
    choice = {"invocation_id": "next", "origin_invocation_id": token, "predecessor_invocation_id": "other",
              "operation_id": "op-next", "surface": request.surface,
              "request_ref": write_blob(tmp_path, {**initial, "continueFrom": "run-1"}, kind="json")}
    assert _start_requested(tmp_path, request.task_id, slot.slot_id, choice, {}, None)
    next_start = custody.invocation_record(tmp_path, "next")
    assert next_start["row_processing"] == "fast" and next_start["processing"]["choice"] == proof
    assert next_start["request"].get("processingPreference") == (None if changed else "fast")
    assert next_start["processing"]["reason"] == ("processing_not_submitted" if changed else "submitted")
    # The addressed reader takes its key separately. Review recovery passes both to the binder.
    pending = {**next_start, "invocation_id": choice["invocation_id"]}
    recovered, _ = recovered_custody(tmp_path, engine, pending, "run-2", bound.daemon_store_id)
    assert recovered.processing_source == proof and recovered.row_processing == recovered.processing_preference == "fast"
    assert engine.catalog_reads == [True, True]
