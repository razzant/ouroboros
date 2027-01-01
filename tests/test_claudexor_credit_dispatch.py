"""Opt-in credits are dispatch authority, not subscription or cash evidence."""

import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import claudexor_credit_dispatch as dispatch
from ouroboros import claudexor_credits
from ouroboros import consciousness_allowance
from ouroboros import llm_claudexor as transport
from ouroboros import usage_accounting as ua
from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable
from ouroboros.gateways.claudexor_metadata import ACCOUNT_CREDITS_DETAIL
from ouroboros.llm_claudexor import ClaudexorModelError, ClaudexorModelNotDispatched
from ouroboros.loop_transport import new_generation_after_unknown
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.model_wait import ModelWaitInterrupted
from ouroboros.observability import call_manifest_path, read_call_payload
from ouroboros.review_substrate import ReviewRequest, ReviewSlot, continuation_payer_scope, run_review_request
from ouroboros.review_thread_continuity import thread_turn_request
from ouroboros.task_results import write_task_result
from tests._native_model_testing import MODEL, REF, ROUTE, ROUTE_B, _loop_tools, _reply, _run_denial_loop
from tests._native_model_testing import live_wait as live_wait
from tests._native_model_testing import tracked_round as tracked_round
from tests._native_model_testing import main_call as main_call
from tests._native_model_testing import setup as setup
from tests._usage_store_testing import attempt_rows_in_start_order
from tests.fixtures_usage_store import _settle

CLIENT = "ouroboros-" + "a" * 32
OPERATIONS = [{"method": method, "path": "/v2/account-credits"} for method in ("GET", "PATCH")]
ACCOUNT = {"harnessId": "codex", "profileId": "account-a", "mode": "native_credits", "payerId": "payer-a",
           "payerLabel": "Fixture A", "enabled": True, "revision": "revision-a", "eligible": True, "reason": None}
APPROVAL = {"client": CLIENT, "revisions": ["revision-a"]}
ADMISSION = {"client": CLIENT, "harnessId": "codex", "profileId": "account-a", "payerId": "payer-a"}
CREATE = "/v2/model-operations"
LOOKUP = f"{CREATE}/lookup"
FLAGS = ("captureFailureEvidence", "captureEffortEvidence")
ASK = [{"role": "user", "content": "fixture"}]


@pytest.fixture
def grants(monkeypatch):
    snapshot = {"client": CLIENT, "accounts": [dict(ACCOUNT)]}
    reads = []

    def read(gateway, *, model, timeout_sec):
        assert timeout_sec > 0
        reads.append((gateway, model))
        return snapshot

    monkeypatch.setattr(claudexor_credits, "credit_client", lambda: CLIENT)
    monkeypatch.setattr(claudexor_credits, "read_credits", read)
    return snapshot, reads


@pytest.mark.parametrize("case", ["admitted", "old", "off", "wrong-pin", "host-denied", "image", "provider-ban"])
def test_raw_create_approval_is_optional_per_send(setup, grants, monkeypatch, case):  # noqa: F811
    _, gateway, client = setup
    snapshot, reads = grants
    gateway.operation_catalog = OPERATIONS[:1] if case == "old" else OPERATIONS
    if case == "off":
        snapshot["accounts"][0]["enabled"] = False
    if case == "provider-ban":
        snapshot["accounts"][0].update(eligible=False, reason="provider_spending_blocked")
    if case == "wrong-pin":
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, '{"main":"other-account"}')
    monkeypatch.setattr(dispatch, "paid_dispatch_allowed", lambda _ctx=None: case != "host-denied")
    content = ([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
               if case == "image" else "fixture")
    client.chat([{"role": "user", "content": content}], MODEL, model_role="main")
    assert len(gateway.creates) == 1
    assert "creditApproval" not in gateway.uploads[0][0]
    assert gateway.capture_requests[0].get("credit_approval") == (APPROVAL if case == "admitted" else None)
    assert bool(reads) is (case not in {"old", "image"})


def test_unconfirmed_credit_create_is_neither_reposted_nor_a_new_generation(setup, grants, monkeypatch):  # noqa: F811
    _, gateway, client = setup
    gateway.operation_catalog, gateway.lose_create = OPERATIONS, True
    monkeypatch.setattr(dispatch, "paid_dispatch_allowed", lambda _ctx=None: True)
    with pytest.raises(ClaudexorModelError) as caught:
        client.chat([{"role": "user", "content": "fixture"}], MODEL)
    error = caught.value
    assert error.code == "model_outcome_unknown" and error.new_generation_forbidden
    assert len(gateway.creates) == 1 and gateway.reads == []
    usage = {"_pending_transport_outcome": {"new_generation_forbidden": error.new_generation_forbidden}}
    assert not new_generation_after_unknown(SimpleNamespace(task_id="task-one"), usage)


def test_session_turn_uses_current_pin_and_keeps_frozen_body_if_host_gate_closes(grants, monkeypatch):
    snapshot, reads = grants
    snapshot["accounts"].append({**ACCOUNT, "profileId": "account-b", "revision": "revision-b"})
    gateway = SimpleNamespace(operations=lambda **_: OPERATIONS)
    request = {"harnesses": ["codex"], "primaryHarness": "codex", "model": "exact-model", "prompt": "Answer",
               "authPreference": "subscription", "credentialProfileId": "account-b", "_thread_id": "thread-a"}
    allowed = True
    monkeypatch.setattr(dispatch, "paid_dispatch_allowed", lambda _ctx: allowed)
    with ua.usage_scope(ua.UsageScope(task_id="task-one", root_task_id="task-one")):
        dispatch.add_session_approval(gateway, request)
        assert reads == [(gateway, "exact-model")]
        wire = thread_turn_request(request)
        assert wire["creditApproval"] == {"client": CLIENT, "revisions": ["revision-b"]}
        assert wire["credentialProfileId"] == "account-b" and "_thread_id" not in wire
        snapshot["accounts"][1]["revision"] = "revision-after-revoke-and-enable"
        with pytest.raises(ClaudexorUnavailable, match="Nothing was sent"):
            dispatch.require_paid_dispatch(request, retained_gateway=gateway)
        allowed = False
        with pytest.raises(ClaudexorUnavailable, match="Nothing was sent"):
            dispatch.require_paid_dispatch(request)
    assert thread_turn_request(request) == wire


@pytest.mark.parametrize("carrier,pin", [("run", ""), ("plan-turn", "account-b"), ("multi-program", "")])
def test_engine_default_credit_approval_preserves_one_codex_selection(setup, monkeypatch, carrier, pin):
    from ouroboros.review_session_preparation import prepare_review_session_request
    from ouroboros.subagents import DelegationRoute, delegated_run_shape
    from ouroboros.tools.delegate import _start_request

    root, _, _ = setup
    calls = []

    def read(method, path, **_kwargs):
        assert (method, path) == ("GET", f"/v2/account-credits?client={CLIENT}")
        calls.append(path)
        return {"client": CLIENT, "accounts": [ACCOUNT, {**ACCOUNT, "profileId": "account-b", "revision": "revision-b"}]}

    gateway = SimpleNamespace(operations=lambda **_: OPERATIONS, _request=read)
    monkeypatch.setattr(claudexor_credits, "credit_client", lambda: CLIENT)
    monkeypatch.setattr(dispatch, "paid_dispatch_allowed", lambda _ctx=None: True)
    route = DelegationRoute("codex", "", "", profile_id=pin)
    if carrier == "plan-turn":
        review = SimpleNamespace(timeout_sec=60, instructions="review", use_thread=True, output_schema=None,
                                 access="readonly", source_delivery={}, task_id="test-review")
        request = prepare_review_session_request(review, route, prompt="Review", root=str(root), thread_id="thread",
            schema_asked=False, gateway=gateway, capabilities={"runControlKeys": ["strictModel"]})
        request = thread_turn_request(request)
    else:
        request = _start_request(None, route, delegated_run_shape(False), str(root), "Work", 60, "Work")
        if carrier == "multi-program":
            request["harnesses"].append("claude")
        dispatch.add_session_approval(gateway, request)
    assert not {"model", "models", "strictModel"}.intersection(request)
    assert request.get("credentialProfileId", "") == pin
    if carrier == "multi-program":
        assert not calls and "creditApproval" not in request and request["harnesses"] == ["codex", "claude"]
    else:
        assert len(calls) == 1 and request["harnesses"] == [request["primaryHarness"]] == ["codex"]
        assert request["creditApproval"] == {"client": CLIENT, "revisions": ["revision-b"] if pin else ["revision-a", "revision-b"]}


def test_generation_wire_and_detail_observation_keep_admission_separate(monkeypatch):
    gateway = object.__new__(ClaudexorGateway)
    reads = []
    admission = {"client": CLIENT, "harnessId": "codex", "profileId": "account-a", "payerId": "payer-a"}
    detail = {"id": "op-one", "dispatch": {"creditAdmission": admission}}

    def request(method, path, **kwargs):
        reads.append((method, path, kwargs))
        return detail

    monkeypatch.setattr(gateway, "_request", request)
    assert gateway.create_model_operation(REF, idempotency_key="one", credit_approval=APPROVAL) == detail
    assert gateway.get_model_operation("op-one") == detail
    assert reads[0] == ("POST", "/v2/model-operations", {"json_body": {"request": REF, "creditApproval": APPROVAL},
                        "headers": {"Idempotency-Key": "one", **ACCOUNT_CREDITS_DETAIL}})
    assert reads[1] == ("GET", "/v2/model-operations/op-one", {"headers": ACCOUNT_CREDITS_DETAIL, "timeout_sec": None})


def _manifest(root, key):
    return json.loads(call_manifest_path(root, "task-one", f"{key}_model_request").read_bytes())


@pytest.fixture
def wire(monkeypatch, request):
    """Exercise HTTP status parsing and serialization without a socket or provider."""
    def attach(root, gateway, *, paid=True):
        state = SimpleNamespace(status=200, code="", lose=True, paths=[], identity=None,
                                timeout_count=0, stop_after_lookup=False, stopped=False, lookup_timeouts=[],
                                create_fault=None, lookup_faults=[], catalog=None)
        gateway.operation_catalog = [*OPERATIONS, {"method": "POST", "path": CREATE, "parameters": [
            {"name": flag, "location": "query", "enum": ["true"]} for flag in FLAGS]},
            {"id": "post:model-operations.lookup", "method": "POST", "path": LOOKUP}]
        route = ROUTE if paid else ROUTE_B
        gateway.results = [_reply(route, {"role": "assistant", "content": "Retained answer"})]
        append_create = gateway.create_model_operation

        def reply(req):
            path = req.url.path
            if path == "/v2/operations":
                return state.catalog(req)
            state.paths.append(path)
            assert req.headers["X-Claudexor-Account-Credits"] == "1"
            if path in (CREATE, LOOKUP):
                body, key = json.loads(req.content), req.headers["Idempotency-Key"]
                assert req.method == "POST" and dict(req.url.params) == dict.fromkeys(FLAGS, "true")
                if path == CREATE:
                    if state.identity is not None and state.create_fault:
                        assert (req.content, key) == state.identity
                        return httpx.Response(202, json=append_create(REF, idempotency_key=key))
                    assert state.identity is None, "Creating again is never a lookup"
                    state.identity = (req.content, key)
                    kept = _manifest(root, key)  # exact metadata must exist before the HTTP handoff
                    assert kept["invocation_id"] == key and body["request"] == kept["request_ref"] == REF
                    assert body.get("creditApproval") == kept.get("creditApproval")
                    assert kept["capture_failure_evidence"] is kept["capture_effort_evidence"] is True
                    if state.create_fault == "connect":
                        raise httpx.ConnectTimeout("No socket", request=req)
                    if state.create_fault == "not_received":
                        raise httpx.ReadError("Connection lost before acceptance", request=req)
                    detail = append_create(REF, idempotency_key=key)
                    if state.create_fault == "busy":
                        return httpx.Response(503, json={"code": "daemon_busy", "message": "RPC timed out"})
                    if state.lose:
                        raise httpx.ReadTimeout("Create reply lost after acceptance", request=req)
                else:
                    assert (req.content, key) == state.identity
                    state.lookup_timeouts.append(req.extensions["timeout"]["read"])
                    if state.lookup_faults:
                        status, code = state.lookup_faults.pop(0)
                        return httpx.Response(status, json={"code": code, "message": "Receipt pending"})
                    if state.timeout_count:
                        state.timeout_count -= 1
                        raise httpx.ReadTimeout("No answer from lookup", request=req)
                    if state.status != 200:
                        return httpx.Response(state.status, json={"code": state.code, "message": "Lookup did not bind"})
                    if key not in gateway.accepted_operations:
                        pytest.fail("Kept looking up a request the engine never received")
                    state.stopped = state.stop_after_lookup
                    detail = gateway.detail(gateway.accepted_operations[key])
            else:
                assert req.method == "GET" and path == f"{CREATE}/op-0"
                detail = gateway.detail(0)
            if paid:
                assert json.loads(state.identity[0]).get("creditApproval") == APPROVAL
                detail["dispatch"]["creditAdmission"] = ADMISSION
            return httpx.Response(202 if path == CREATE else 200, json=detail)

        engine = object.__new__(ClaudexorGateway)
        engine._client = httpx.Client(base_url="http://engine.invalid", transport=httpx.MockTransport(reply), trust_env=False)
        engine._endpoint = None
        state.operations = engine.operations
        request.addfinalizer(engine.close)
        send = httpx.Client.send

        def only_fixture(client, *args, **kwargs):
            assert client is engine._client, "No real HTTP is allowed in this test"
            return send(client, *args, **kwargs)

        monkeypatch.setattr(httpx.Client, "send", only_fixture)
        monkeypatch.setattr(httpx.AsyncClient, "send", lambda *_a, **_kw: pytest.fail("Unexpected async HTTP"))
        for name in ("create_model_operation", "lookup_model_operation", "get_model_operation"):
            monkeypatch.setattr(gateway, name, getattr(engine, name), raising=False)
        monkeypatch.setattr(transport, "model_gateway", lambda factory: factory())
        monkeypatch.setattr(transport, "read_owned_gateway", lambda **_kw: gateway)
        monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda **_kw: gateway)
        monkeypatch.setattr(dispatch, "paid_dispatch_allowed", lambda _ctx=None: True)
        return state
    return attach


@pytest.mark.parametrize("paid", [True, False], ids=["credit", "included"])
def test_lost_create_reply_rejoins_exact_operation_even_after_grant_is_revoked(setup, grants, wire, monkeypatch, paid):
    root, gateway, client = setup
    control = wire(root, gateway, paid=paid)
    snapshot, reads = grants
    monkeypatch.setattr(dispatch, "paid_dispatch_allowed", lambda _ctx=None: not gateway.accepted_operations)

    def revoke_while_waiting():
        if gateway.accepted_operations:
            snapshot["accounts"][0]["enabled"] = False

    answer, usage = client.chat(ASK, MODEL, model_poll_control=revoke_while_waiting)

    assert answer["content"] == "Retained answer" and not snapshot["accounts"][0]["enabled"]
    assert control.paths == [CREATE, LOOKUP] and len(gateway.creates) == len(reads) == 1
    [row] = attempt_rows_in_start_order(root)
    assert row["state"] == "settled" and row["cost_usd"] is None and not row["cost_final"]
    assert row.get("credit_admissions", []) == ([ADMISSION] if paid else [])
    assert usage["claudexor"]["route"]["credentialProfileId"] == ("account-a" if paid else "account-b")
    assert _manifest(root, row["attempt_id"])["operation_id"] == "op-0"
    assert gateway.acks == [("op-0", REF["sha256"])]


@pytest.mark.parametrize("surface, axis", [
    ("scope_review", "rolling"), ("plan_review", "producer"),
    ("plan_review", "room"), ("scope_review", "late-producer"), ("scope_review", "late-hard-root"),
    ("scope_review", "late-producer-unwritten"),
])
def test_background_review_applies_its_payers_special_budget_at_wire_handoff(setup, grants, wire, monkeypatch, surface, axis):
    from ouroboros.review_dispatch import ReviewPaidStamp

    root, gateway, client = setup
    paid_gate = dispatch.paid_dispatch_allowed
    control = wire(root, gateway, paid=axis == "room")
    control.lose = False
    monkeypatch.setattr(dispatch, "paid_dispatch_allowed", paid_gate)
    monkeypatch.setattr(consciousness_allowance, "get_consciousness_daily_usd", lambda: 1.0 if axis == "rolling" else 10.0)
    capture = consciousness_allowance.capture_dispatch_allowance
    allowance_reads = []

    def count_allowance(view, root_task_id):
        allowance_reads.append(root_task_id)
        return capture(view, root_task_id)

    monkeypatch.setattr(consciousness_allowance, "capture_dispatch_allowance", count_allowance)
    payer = replace(ua.current_usage_scope(), category="consciousness", consciousness_cause="own",
                    root_cost_ceiling_usd={"room": 3.0, "producer": 1.0,
                                           "late-producer": 1.0, "late-producer-unwritten": 1.0}.get(axis),
                    **({"root_limit_usd": 1.0} if axis == "late-hard-root" else {}))
    # Publish the payer without duplicating its producer stop in the durable fallback:
    # the scope-review adapter must preserve the live ceiling and wake origin itself.
    write_task_result(root, payer.task_id, "running", root_task_id=payer.root_task_id)
    if axis == "room":
        for i in range(24):  # a rolling window with existing spend from other wakes
            wake = f"other-wake-{i}"
            _settle(root, task_id=wake, root_task_id=wake, cost=0.01, cost_final=True, category="consciousness")
    spend_root = "other-wake" if axis == "rolling" else payer.root_task_id
    frozen, stamped = [], []
    stamp = ReviewPaidStamp(lambda: stamped.append(gateway.uploads[-1][1]), fail_closed=True)
    create = gateway.create_model_operation

    def stamped_create(*args, **kwargs):
        assert stamped == [kwargs["idempotency_key"]], "Creating POST cannot leave without the paid stamp"
        return create(*args, **kwargs)

    monkeypatch.setattr(gateway, "create_model_operation", stamped_create)
    if axis not in {"late-producer", "late-hard-root", "late-producer-unwritten"}:
        _settle(root, task_id=spend_root, root_task_id=spend_root, cost=2.0, cost_final=True,
                category="consciousness" if axis == "rolling" else "task")
    else:
        _settle(root, task_id=spend_root, root_task_id=spend_root, cost=0.25, cost_final=True, category="task")
        pending_charge = ua.reserve_attempt(ua.AttemptRequest(model="priced-fixture", provider="openai",
            drive_root=root, task_id=spend_root, root_task_id=spend_root, reservation_usd=0.75))
        ua.mark_dispatched(pending_charge)
        assert ua.usage_projection(root, billing_group_id=spend_root)["settled_usd"] == 0.25
        hold_engine = transport._ModelInvocation.hold_row_engine

        def charge_after_freeze(invocation):
            hold_engine(invocation)
            kept = _manifest(root, invocation.invocation_id)
            assert not stamp.fired, "A frozen selection and ledger claim are not a creating handoff"
            if frozen:
                assert invocation.invocation_id != frozen[0] and "creditApproval" not in kept
                return
            assert kept.get("creditApproval") == APPROVAL, kept.get("creditApproval")
            assert not invocation.posted
            frozen.append(invocation.invocation_id)
            ua.settle_attempt(pending_charge, cost_usd=0.75, cost_final=True)

        monkeypatch.setattr(transport._ModelInvocation, "hold_row_engine", charge_after_freeze)
        if axis == "late-producer-unwritten":
            from ouroboros import store

            transition = ua._transition

            def busy_release(reservation, state, **fields):
                if state == "released" and reservation.attempt_id in frozen:
                    raise store.StoreBusy("release could not acquire the ledger", reason="contention")
                return transition(reservation, state, **fields)

            monkeypatch.setattr(ua, "_transition", busy_release)

    with ua.usage_scope(payer):
        result = run_review_request(ReviewRequest(surface=surface, task_id=payer.task_id, goal="Check the fixture"),
            slots=[ReviewSlot(slot_id="review-budget", model=MODEL)], drive_root=root, llm=client,
            usage_ctx=SimpleNamespace(_review_paid_stamp=stamp))
    [actor] = result.actors
    assert grants[1], "Without a real grant candidate, the budget is never challenged"
    if axis in {"late-hard-root", "late-producer-unwritten"}:
        [key] = frozen
        assert not stamp.fired and not stamped and not control.paths and not actor.get("raw_text")
        [row] = [row for row in attempt_rows_in_start_order(root) if row["attempt_id"] == key]
        assert row["state"] == ("released" if axis == "late-hard-root" else "unresolved")
        assert not row.get("credit_admissions")
        assert ua.usage_projection(root, root_task_id=spend_root)["settled_usd"] == 1.0
        return
    assert allowance_reads == [payer.root_task_id] * {"rolling": 1, "producer": 0, "room": 2, "late-producer": 1}[axis]
    assert actor["raw_text"] == "Retained answer" and control.paths == [CREATE], actor
    body, sent = control.identity
    assert stamped == [sent] and stamp.fired
    assert json.loads(body).get("creditApproval") == (APPROVAL if axis == "room" else None)
    assert _manifest(root, sent).get("creditApproval") == json.loads(body).get("creditApproval")
    if axis == "late-producer":
        [key] = frozen
        assert len(gateway.uploads) == 2 and sent != key and key not in gateway.accepted_operations
        assert _manifest(root, key)["creditApproval"] == APPROVAL
        assert ua.usage_projection(root, billing_group_id=spend_root)["settled_usd"] == 1.0
        [row] = [row for row in attempt_rows_in_start_order(root) if row["attempt_id"] == key]
        assert row["state"] == "released" and row["category"].endswith("_review") and not row.get("credit_admissions")


# The $1 explicit planning point is crossed strictly, unlike a producer allowance.
@pytest.mark.parametrize("charge_when,spent,admits_credits", [
    pytest.param("before-review", 0.75, True, id="early-below"),
    pytest.param("before-review", 1.0, True, id="early-equal"),
    pytest.param("before-review", 1.25, False, id="early-over"),
    pytest.param("after-freeze", 0.75, True, id="late-below"),
    pytest.param("after-freeze", 1.0, True, id="late-equal"),
    pytest.param("after-freeze", 1.25, False, id="late-over"),
    pytest.param("lost-reply", 0.0, True, id="lost-reply"),
])
def test_isolated_review_keeps_its_payers_explicit_planning_stop(
    live_wait, grants, wire, monkeypatch, charge_when, spent, admits_credits,
):
    from ouroboros import model_wait
    from ouroboros.loop import _resolve_task_cost_ceiling
    from ouroboros.task_pacing import COST_PLANNING_MARGIN_USD

    root, gateway, client, author, _, _ = live_wait
    paid_gate = dispatch.paid_dispatch_allowed
    control = wire(root, gateway, paid=admits_credits)
    control.lose = charge_when == "lost-reply"
    if control.lose:
        control.status, control.code = 404, "model_operation_not_found"
    monkeypatch.setattr(dispatch, "paid_dispatch_allowed", paid_gate)
    payer = replace(ua.current_usage_scope(), root_limit_usd=COST_PLANNING_MARGIN_USD + 1)
    contract = {"budget_profile": {"cost_hard_stop_pct": 50}}
    ctx = SimpleNamespace(task_id=payer.task_id, task_metadata={"root_task_id": payer.root_task_id},
                          task_attempt=1, drive_root=root, budget_drive_root=root, task_contract=contract)
    author.tool_context = ctx
    write_task_result(root, payer.task_id, "running", root_task_id=payer.root_task_id, task_contract=contract)
    hold = transport._ModelInvocation.hold_row_engine
    frozen = []
    charge = dict(task_id=payer.task_id, root_task_id=payer.root_task_id, reservation_usd=spent,
                  cost=spent, cost_final=True)

    def while_preparing(invocation):
        hold(invocation)
        waiter = model_wait.current_model_wait()
        assert waiter is not author and waiter.tool_context is None
        if charge_when == "after-freeze" and not frozen:
            assert _manifest(root, invocation.invocation_id)["creditApproval"] == APPROVAL
            frozen.append(invocation.invocation_id)
            _settle(root, **charge)

    monkeypatch.setattr(transport._ModelInvocation, "hold_row_engine", while_preparing)
    if charge_when == "before-review":
        _settle(root, **charge)
    with ua.usage_scope(payer):
        assert _resolve_task_cost_ceiling(ctx, 100).ceiling_usd == 1.0
        result = run_review_request(ReviewRequest(surface="scope_review", task_id=payer.task_id, goal="Check fixture"),
            slots=[ReviewSlot(slot_id="isolated-credit", model=MODEL)], drive_root=root, llm=client, usage_ctx=ctx)

    [actor] = result.actors
    assert grants[1] and control.paths == ([CREATE, LOOKUP] if control.lose else [CREATE])
    body, key = control.identity
    submitted, kept = json.loads(body), _manifest(root, key)
    if admits_credits:
        assert submitted["creditApproval"] == kept["creditApproval"] == APPROVAL
    else:
        assert "creditApproval" not in submitted and "creditApproval" not in kept
    assert gateway.creates == [key]
    rows = {row["attempt_id"]: row for row in attempt_rows_in_start_order(root)}
    if control.lose:
        assert not actor.get("raw_text") and rows[key]["state"] == "unresolved" and rows[key].get("cost_usd") is None
    else:
        assert actor["raw_text"] == "Retained answer" and rows[key]["state"] == "settled"
    if charge_when == "after-freeze" and not admits_credits:
        [retired] = frozen
        assert retired != key and rows[retired]["state"] == "released" and retired not in gateway.accepted_operations
        assert not _manifest(root, retired).get("operation_id") and not rows[retired].get("credit_admissions")
        assert [attempt for _, attempt in gateway.uploads] == [retired, key]
    else:
        assert frozen == ([key] if charge_when == "after-freeze" else [])
        assert [attempt for _, attempt in gateway.uploads] == [key]


@pytest.mark.parametrize("payer_type", ["reached", "disabled", "unavailable", "explicit-member"])
def test_foreign_continuation_checks_its_payer_not_the_deciders_live_stop(setup, grants, monkeypatch, payer_type):
    from ouroboros import delegate_invocation
    from ouroboros.task_pacing import COST_CEILING_ACTIVE, CostCeiling

    root, gateway, _ = setup
    gateway.operation_catalog = OPERATIONS
    payer = "original-payer"
    if payer_type != "unavailable":
        write_task_result(root, payer, "running", **({"root_cost_ceiling_usd": 1.0} if payer_type == "reached" else {}))
        _settle(root, task_id=payer, root_task_id=payer, cost=1.0, cost_final=True)
    else:
        from ouroboros import task_results

        load = task_results.load_task_result

        def unavailable(drive, task_id, **kwargs):
            if task_id == payer:
                raise OSError("payer's authoritative policy is unavailable")
            return load(drive, task_id, **kwargs)

        monkeypatch.setattr(task_results, "load_task_result", unavailable)
    member = payer
    if payer_type == "explicit-member":
        member = "original-child"
        write_task_result(root, member, "running", root_task_id=payer,
                          task_contract={"budget_profile": {"cost_hard_stop_pct": 50}})
    monkeypatch.setattr(delegate_invocation, "invocation_record", lambda *args: {"task_id": member, "root_task_id": payer})
    decider = SimpleNamespace(task_id="task-one", task_metadata={"root_task_id": "task-one"},
                              _cost_ceiling=CostCeiling(COST_CEILING_ACTIVE,
                                                       ceiling_usd=0.5 if payer_type == "disabled" else 10.0))
    scope = continuation_payer_scope(decider, root, task_id=decider.task_id,
                                     decision={"origin_invocation_id": "synthetic-original"}, surface="scope_review")
    with ua.usage_scope(scope):
        approval = dispatch.approval_for_send(gateway, "codex", "exact-model", ctx=decider)
    assert grants[1] and scope.root_task_id == payer
    assert approval == (APPROVAL if payer_type == "disabled" else None)


@pytest.mark.parametrize("status,code", [(404, "model_operation_not_found"), (409, "idempotency_conflict"),
                                         (400, "model_request_invalid"), (401, "auth_required")])
def test_lookup_refusal_is_not_request_or_quota_refusal(setup, grants, wire, status, code):
    root, gateway, client = setup
    control = wire(root, gateway)
    control.status, control.code = status, code
    with pytest.raises(ClaudexorModelError) as caught:
        client.chat(ASK, MODEL)
    err = caught.value
    assert err.code == "model_outcome_unknown" and err.status_code == 0 and not err.operation_id
    assert err.problem["code"] == code and err.new_generation_forbidden
    assert not new_generation_after_unknown(SimpleNamespace(task_id="task-one"),
                                           {"_pending_transport_outcome": {"new_generation_forbidden": err.new_generation_forbidden}})
    assert control.paths == [CREATE, LOOKUP] and not gateway.acks and not gateway.cancels
    [row] = attempt_rows_in_start_order(root)
    assert row["state"] == "unresolved" and row.get("cost_usd") is None


def test_lookup_can_recover_a_proved_non_delivery_under_the_original_pin(setup, grants, wire, monkeypatch):
    root, gateway, client = setup
    control = wire(root, gateway, paid=False)  # approval was sent; credits were never selected
    gateway.results = [{"outcome": "failed", "route": ROUTE, "message": None, "usage": None, "cost": None,
                        "problem": {"code": "transport_not_delivered", "context": {"generationStarted": False}}}]
    gateway.dispatch = ["not_started"]
    detail = gateway.detail

    def upload_started(index):
        row = detail(index)
        row["dispatch"]["startedAt"] = "2026-12-15T00:00:00Z"  # timestamp alone doesn't prove the model ran
        return row

    monkeypatch.setattr(gateway, "detail", upload_started)
    with pytest.raises(ClaudexorModelNotDispatched, match="transport_not_delivered") as caught:
        client.chat(ASK, MODEL, model_role="main", model_account_override="account-a")

    error = caught.value
    assert error.non_delivery_operation == error.operation_id == "op-0" and error.non_delivery_pin == "account-a"
    assert error.physical_attempt_capture.state == "released" and not getattr(error, "new_generation_forbidden", False)
    assert control.paths == [CREATE, LOOKUP] and json.loads(control.identity[0])["creditApproval"] == APPROVAL
    assert gateway.uploads[0][0]["account"] == {"mode": "pin", "profileId": "account-a"}
    assert gateway.acks == [("op-0", REF["sha256"])]


def test_exhausted_paid_option_before_freeze_still_sends_included_subscription(setup, grants, wire, monkeypatch):
    root, gateway, client = setup
    control = wire(root, gateway, paid=False)
    control.lose = False
    permits = iter([False])
    monkeypatch.setattr(dispatch, "paid_dispatch_allowed", lambda _ctx=None: next(permits))
    answer, _ = client.chat(ASK, MODEL)
    assert answer["content"] == "Retained answer" and control.paths == [CREATE]
    body, key = control.identity
    assert "creditApproval" not in json.loads(body) and "creditApproval" not in _manifest(root, key)
    with pytest.raises(StopIteration):
        next(permits)


@pytest.mark.parametrize("mode", ["sync", "strict", "root-budget", "pause"])
def test_budget_closed_during_credit_identity_persistence_reprepares_included_only(
    setup, grants, wire, monkeypatch, mode,
):
    from contextlib import nullcontext
    from ouroboros.transport_custody import single_physical_send

    root, gateway, client = setup
    control = wire(root, gateway, paid=False)
    control.lose = False  # a regression must return promptly, not enter recovery
    persist = transport.update_call_manifest_metadata
    frozen, checks, claims = [], [], []
    payer = ua.current_usage_scope()
    if mode == "root-budget":
        payer = replace(payer, root_limit_usd=1.0)
        spend = ua.reserve_attempt(ua.AttemptRequest(model="priced-fixture", provider="openai",
            task_id=payer.task_id, root_task_id=payer.root_task_id, reservation_usd=1.0))
        ua.mark_dispatched(spend)

    def freeze(*args, **kwargs):
        result = persist(*args, **kwargs)
        if kwargs["metadata"].get("creditApproval") == APPROVAL:
            frozen.append(kwargs["call_id"])
            if mode == "root-budget":
                ua.settle_attempt(spend, cost_usd=1.0, cost_final=True)
        return result

    def paid(_ctx=None):
        checks.append(not frozen)
        return checks[-1]

    def poll():
        return "paused" if mode == "pause" and frozen else None

    call_options = dict(model_role="main", model_account_override="account-a", model_poll_control=poll)
    monkeypatch.setattr(transport, "update_call_manifest_metadata", freeze)
    monkeypatch.setattr(dispatch, "paid_dispatch_allowed", paid)
    with ua.usage_scope(payer), (single_physical_send(lambda r: claims.append(r.attempt_id)) if mode == "strict" else nullcontext()):
        if mode in {"strict", "pause"}:
            with pytest.raises(ClaudexorModelNotDispatched) as caught:
                client.chat(ASK, MODEL, **call_options)
            if mode == "strict":
                from ouroboros.loop_llm_call import classify_llm_exception, provider_no_call_source
                from ouroboros.loop_transport import fallback_chain_allowed

                error = classify_llm_exception(caught.value)
                assert error.kind == "host_dispatch_withheld" and not error.retry_same_request
                assert not fallback_chain_allowed(SimpleNamespace(), error.kind, None)
                assert provider_no_call_source({"_last_llm_error_kind": error.kind}, False)[0] == "same_route_refusal_no_resend"
            else:
                assert caught.value.control_reason == "paused"
        elif mode == "root-budget":
            with pytest.raises(ua.BudgetExceeded):
                client.chat(ASK, MODEL, **call_options)
        else:
            answer, _ = client.chat(ASK, MODEL, **call_options)
            assert answer["content"] == "Retained answer"
    key = gateway.uploads[0][1]
    rows = {r["attempt_id"]: r for r in attempt_rows_in_start_order(root)}
    row = rows[key]
    assert row["state"] == "released" and checks == [True, False]
    assert row.get("cost_usd") in (None, 0) and not row.get("credit_admissions")
    assert frozen == [f"{key}_model_request"] and key not in gateway.accepted_operations
    assert _manifest(root, key)["creditApproval"] == APPROVAL and not _manifest(root, key).get("operation_id")
    assert claims == ([key] if mode == "strict" else []) and len(grants[1]) == 1
    if mode in {"sync", "async"}:
        assert control.paths == [CREATE] and len(gateway.uploads) == 2
        (initial, _), (reprepared, accepted) = gateway.uploads
        assert initial["account"] == reprepared["account"] == {"mode": "pin", "profileId": "account-a"}
        assert initial["model"] == reprepared["model"] == "exact-model" and rows[accepted]["state"] == "settled"
        assert "creditApproval" not in _manifest(root, accepted) and gateway.creates == [accepted]
        body, sent = control.identity
        assert sent == accepted and "creditApproval" not in json.loads(body)
    else:
        assert not control.paths and len(gateway.uploads) == 1


@pytest.mark.parametrize("case", [
    "first-create-unknown", "strict-write-refused",
    "sibling-stamped", "included-create-refused"])
def test_raw_review_stamp_is_write_ahead_at_create_and_shared_only_once(setup, grants, wire, monkeypatch, case):
    from ouroboros.review_dispatch import ReviewPaidStamp, bind_api_review_paid_stamp

    root, gateway, client = setup
    included_retry = case in {"sibling-stamped", "included-create-refused"}
    control = wire(root, gateway, paid=not included_retry)
    control.lose = case == "first-create-unknown"
    control.status, control.code = 404, "model_operation_not_found"
    writes, handoffs = [], []

    def write():
        writes.append(gateway.uploads[-1][1] if gateway.uploads else "sibling")
        if case == "strict-write-refused":
            raise RuntimeError("Synthetic review stamp write failed")

    stamp = ReviewPaidStamp(write, fail_closed=True)
    create = gateway.create_model_operation

    def checked_create(*args, **kwargs):
        key = kwargs["idempotency_key"]
        handoffs.append(key)
        assert writes == ["sibling" if case == "sibling-stamped" else key]
        if case == "included-create-refused":
            assert len(gateway.uploads) == 2 and "credit_approval" not in kwargs
            raise ClaudexorUnavailable("model_request_invalid", "Synthetic create refusal", status_code=400)
        return create(*args, **kwargs)

    monkeypatch.setattr(gateway, "create_model_operation", checked_create)
    with bind_api_review_paid_stamp(stamp):
        if included_retry:
            if case == "sibling-stamped":
                ua.execute_physical_attempt(ua.AttemptRequest(model="sibling", provider="local"), lambda: {})
            monkeypatch.setattr(dispatch, "paid_dispatch_allowed", lambda _ctx=None:
                                "creditApproval" not in _manifest(root, gateway.uploads[0][1]))
            if case == "sibling-stamped":
                assert client.chat(ASK, MODEL)[0]["content"] == "Retained answer"
            else:
                with pytest.raises(ClaudexorModelNotDispatched, match="model_request_invalid"):
                    client.chat(ASK, MODEL)
            refused, sent = [key for _, key in gateway.uploads]
            rows = {row["attempt_id"]: row for row in attempt_rows_in_start_order(root)}
            assert rows[refused]["state"] == "released" and handoffs == [sent]
            assert writes == ["sibling" if case == "sibling-stamped" else sent]
            if case == "sibling-stamped":
                assert rows[sent]["state"] == "settled" and control.paths == [CREATE] and gateway.creates == [sent]
                assert "creditApproval" not in json.loads(control.identity[0])
            else:
                assert rows[sent]["state"] == "released" and not control.paths and not gateway.creates
        else:
            error_type = ClaudexorModelError if control.lose else ClaudexorModelNotDispatched
            with pytest.raises(error_type) as error:
                client.chat(ASK, MODEL)
            [row] = attempt_rows_in_start_order(root)
            assert writes == [row["attempt_id"]] and stamp.fired
            if control.lose:
                assert control.paths == [CREATE, LOOKUP] and row["state"] == "unresolved"
                assert error.value.new_generation_forbidden
            else:
                assert not control.paths and row["state"] == "released"
                assert error.value.code == "review_paid_stamp_unavailable"


@pytest.mark.parametrize("interrupt", ["stop", "window-ended"])
def test_raw_review_refuses_before_create_if_control_changes_in_stamp(setup, grants, wire, monkeypatch, interrupt):
    from ouroboros import model_wait
    from ouroboros.review_dispatch import ReviewPaidStamp, bind_api_review_paid_stamp
    from ouroboros.transport_custody import ProviderNotDispatched

    root, gateway, client = setup
    control = wire(root, gateway)
    clock, stopped, writes = [100.0], [False], []
    monkeypatch.setattr(model_wait, "monotonic_now", lambda _slot=None: clock[0])

    def write():
        key = gateway.uploads[-1][1]
        assert _manifest(root, key)["creditApproval"] == APPROVAL and not control.paths
        writes.append(key)
        if interrupt == "stop":
            stopped[0] = True
        else:
            clock[0] += 30.

    stamp = ReviewPaidStamp(write, fail_closed=True)
    with bind_api_review_paid_stamp(stamp), model_wait.execution_deadline_scope(130.0):
        with pytest.raises(ProviderNotDispatched) as failure:
            client.chat(ASK, MODEL, model_poll_control=lambda: "cancelled" if stopped[0] else None)
    [row] = attempt_rows_in_start_order(root)
    assert not (control.paths or gateway.creates) and stamp.fired and writes == [row["attempt_id"]]
    assert row["state"] == "released" and not row.get("credit_admissions")
    assert failure.value.credit_create_refused_attempt_id == row["attempt_id"]
    assert failure.value.control_reason == ("cancelled" if stopped[0] else "deadline")


def test_raw_credit_approval_needs_write_ahead_review_recovery(setup, grants, wire, monkeypatch):
    from ouroboros import claudexor_model_recovery

    root, gateway, client = setup
    control = wire(root, gateway, paid=False)
    control.lose = False
    writes = []

    def unavailable(drive_root, invocation_id):
        assert drive_root == root and "creditApproval" not in _manifest(root, invocation_id)
        writes.append(invocation_id)
        raise OSError("recovery obligation unavailable")

    monkeypatch.setattr(claudexor_model_recovery, "owe_review_model_recovery", unavailable)
    monkeypatch.setattr(dispatch, "paid_dispatch_allowed", lambda _ctx=None: True)
    with ua.usage_scope(replace(ua.current_usage_scope(), review_slot_id="review-slot")):
        answer, _ = client.chat(ASK, MODEL)
    body, key = control.identity
    assert writes == gateway.creates == [key] and control.paths == [CREATE]
    assert "creditApproval" not in json.loads(body) and "creditApproval" not in _manifest(root, key)
    assert answer["content"] == "Retained answer"


@pytest.mark.parametrize("after_replace", [False, True], ids=["before-replace", "after-replace"])
@pytest.mark.parametrize("mode", ["sync", "contended-review"])
def test_failed_raw_credit_freeze_releases_its_exact_unsent_attempt(setup, grants, wire, monkeypatch, after_replace, mode):
    from ouroboros import claudexor_daemon, obligations, observability, store
    from ouroboros.claudexor_model_recovery import REVIEW_RECOVERY_SET
    from ouroboros.credit_admission_evidence import HOST_REFUSAL
    from ouroboros.loop_llm_call import classify_llm_exception
    from ouroboros.review_dispatch import ReviewPaidStamp, bind_api_review_paid_stamp
    from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage
    from supervisor import queue

    root, gateway, client = setup
    control = wire(root, gateway, paid=False)
    control.lose = False
    persist, create = observability.atomic_write_json, gateway.create_model_operation
    faults, stamps = [], []
    stamp = ReviewPaidStamp(lambda: stamps.append(gateway.uploads[-1][1]), fail_closed=True)
    payer = replace(ua.current_usage_scope(), review_slot_id="paid-seat", review_wave_id="review-wave")

    def fail_freeze(path, manifest, **kwargs):
        if manifest.get("creditApproval") != APPROVAL:
            return persist(path, manifest, **kwargs)
        attempt = manifest["invocation_id"]
        [row] = attempt_rows_in_start_order(root)
        assert row["attempt_id"] == attempt and row["state"] == "dispatched"
        assert path == call_manifest_path(root, payer.task_id, f"{attempt}_model_request")
        assert "creditApproval" not in _manifest(root, attempt) and not (control.paths or stamps)
        assert obligations.members(root, REVIEW_RECOVERY_SET) == {attempt: {"task_id": payer.task_id}}
        faults.append(attempt)
        if after_replace:
            persist(path, manifest, **kwargs)
        raise OSError("Cannot confirm the approval manifest replacement")

    def checked_create(*args, **kwargs):
        first, ready = attempt_rows_in_start_order(root)
        assert first["attempt_id"] == faults[0] and first["state"] == "released"
        assert kwargs["idempotency_key"] == ready["attempt_id"] != first["attempt_id"]
        assert "credit_approval" not in kwargs
        return create(*args, **kwargs)

    monkeypatch.setattr(observability, "atomic_write_json", fail_freeze)
    monkeypatch.setattr(gateway, "create_model_operation", checked_create)
    if mode == "contended-review":
        transition = ua._transition

        def reject_first_release(reservation, state, **kwargs):
            if state == "released" and kwargs.get("_expected_revision") is None:
                assert reservation.attempt_id == faults[0]
                raise store.StoreBusy("release held by another writer", reason="contention")
            return transition(reservation, state, **kwargs)

        monkeypatch.setattr(ua, "_transition", reject_first_release)

    with ua.usage_scope(payer), bind_api_review_paid_stamp(stamp):
        if mode == "contended-review":
            with pytest.raises(ClaudexorModelNotDispatched, match="approval could not be recorded") as raised:
                client.chat(ASK, MODEL)
        else:
            answer, _ = client.chat(ASK, MODEL)
            assert answer["content"] == "Retained answer"

    [key] = faults
    first, *later = attempt_rows_in_start_order(root)
    kept = _manifest(root, key)
    assert kept.get("creditApproval") == (APPROVAL if after_replace else None) and not kept.get("operation_id")
    assert first["attempt_id"] == key and first["physical_failure"][HOST_REFUSAL] == key
    assert not first.get("credit_admissions") and key not in gateway.accepted_operations
    if mode != "contended-review":
        [sent] = later
        assert sent["state"] == "settled" and first["state"] == "released"
        assert stamps == gateway.creates == [sent["attempt_id"]] and control.paths == [CREATE]
        assert "creditApproval" not in _manifest(root, sent["attempt_id"])
        return

    assert not later and not (control.paths or stamps or gateway.creates)
    assert first["state"] == "unresolved" and [upload_key for _, upload_key in gateway.uploads] == [key]
    assert raised.value.credit_create_refused_attempt_id == raised.value.physical_attempt_capture.attempt_id == key
    assert raised.value.physical_attempt_capture.state == "unresolved"
    assert classify_llm_exception(raised.value).kind == "host_dispatch_withheld"
    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *_a, **_kw: False)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda: pytest.fail("No engine read for a local refusal"))
    write_task_result(root, payer.task_id, "cancelled")
    reconcile_abandoned_usage(root)
    [released] = attempt_rows_in_start_order(root)
    assert released["state"] == "released" and released["physical_failure"] == first["physical_failure"]
    assert not (control.paths or stamps or gateway.creates or obligations.members(root, REVIEW_RECOVERY_SET))


@pytest.mark.parametrize("case", ["primary-included", "primary-refused", "held-primary"])
def test_raw_fallback_waits_for_actual_reference_route_refusal(main_call, grants, monkeypatch, case):
    from ouroboros import loop
    from tests._native_model_testing import _bounded_creates

    ctx, gateway, owner, events, _, _ = main_call
    tools = _loop_tools(ctx, owner)
    tools._ctx.is_direct_chat = True
    tools._ctx.model_wait_context = owner
    owner.worker_slot_held = False
    for key, value in {"OUROBOROS_MODEL": MODEL, "OUROBOROS_MODEL_FALLBACKS": MODEL,
                       "OUROBOROS_CONTEXT_MODE": "max", "OUROBOROS_TASK_REVIEW_MODE": "off",
                       "OUROBOROS_SAFETY_MODE": "off", "MCP_ENABLED": "false", "OUROBOROS_MAX_ROUNDS": "4",
                       MODEL_ACCOUNTS_KEY: '{"main":"account-a","fallback":["account-b"]}'}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("USE_LOCAL_MAIN", raising=False)
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    second = {**APPROVAL, "revisions": ["revision-b"]}
    grants[0]["accounts"].append({**ACCOUNT, "profileId": "account-b", "revision": "revision-b"})
    gateway.operation_catalog = OPERATIONS
    frozen = []
    persist = transport.update_call_manifest_metadata

    def remember(*args, **kwargs):
        stored = persist(*args, **kwargs)
        if kwargs["metadata"].get("creditApproval") == APPROVAL:
            frozen.append(gateway.uploads[-1][1])
        return stored

    def paid(_ctx=None):
        return not frozen or gateway.uploads[-1][0]["account"]["profileId"] == "account-b"

    monkeypatch.setattr(transport, "update_call_manifest_metadata", remember)
    monkeypatch.setattr(dispatch, "paid_dispatch_allowed", paid)
    if case == "held-primary":
        reset = loop._reset_turn_state

        def held(slot):
            reset(slot)
            slot.route_wait_on_primary = True

        monkeypatch.setattr(loop, "_reset_turn_state", held)
    if case == "primary-included":
        gateway.results = [_reply(ROUTE, {"role": "assistant", "content": "Included on A."})]
        expected = [("account-a", None)]
    else:
        refusal = _reply(ROUTE, None)
        # A received provider refusal may use the same code; it is not local proof.
        refusal.update(outcome="failed", problem={"code": "credit_dispatch_not_admitted", "message": "Provider refused",
                                                 "context": {"httpStatus": 400}})
        gateway.results = [refusal, _reply(ROUTE_B, {"role": "assistant", "content": "Fallback on B."})]
        gateway.dispatch = ["response_received", "response_received"]
        expected = [("account-a", None), ("account-b", second)]
    _bounded_creates(monkeypatch, gateway, len(expected))
    answer, usage, _ = _run_denial_loop(ctx, tools, events)
    assert answer == ("Included on A." if case == "primary-included" else "Fallback on B.")
    if case != "primary-included":
        assert any(row.get("provider_code") == "credit_dispatch_not_admitted" and row.get("failure_code") == "provider_error"
                   for row in usage["llm_call_refs"])
    by_key = {key: payload for payload, key in gateway.uploads}
    assert [(by_key[key]["account"]["profileId"], options.get("credit_approval"))
            for key, options in zip(gateway.creates, gateway.capture_requests)] == expected
    assert len(frozen) == (0 if case == "held-primary" else 1) and not (set(frozen) & set(gateway.creates))


@pytest.mark.parametrize("replacement_granted", [False, True], ids=["no-grant", "separate-grant"])
@pytest.mark.parametrize("replace_model", [False, True], ids=["same-model", "changed-model"])
def test_kept_quota_retry_cannot_move_a_credit_grant_to_the_replacement_account(
        main_call, grants, monkeypatch, replacement_granted, replace_model):
    """Editing Settings on the quota card restarts the round without retrying the waiting call.
    The replacement login needs its own approval even when the model stays the same."""
    from ouroboros import route_choice
    from tests._native_model_testing import A, B, C, SIBLING, THIRD, _BAD, _QUOTA, _edit_settings, _says, _scripted_round

    ctx, gateway, _, _, _, _ = main_call
    gateway.operation_catalog = OPERATIONS
    old = {**ACCOUNT, "profileId": "account-b", "payerId": "old-payer", "revision": "old-revision",
           "eligible": False, "reason": "balance_unavailable"}
    new = {**ACCOUNT, "profileId": "account-e", "payerId": "new-payer", "revision": "new-revision"}
    grants[0]["accounts"] = [old]
    edited, poll = [], route_choice.wait_watch_change

    def change_during_card(*args, **kwargs):
        passive = poll(*args, **kwargs)
        if not edited:  # exact K4 interleaving: after the passive watch, before the quota card's own read
            (_, original), = [(payload, key) for payload, key in gateway.uploads if payload["model"] == B]
            assert _manifest(ctx.drive_root, original)["creditApproval"]["revisions"] == ["old-revision"]
            edited.append(original)
            _edit_settings(monkeypatch)
            if not replace_model:
                monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{SIBLING},{THIRD}")
            if replacement_granted:
                grants[0]["accounts"].append(new)
        return passive

    monkeypatch.setattr(route_choice, "wait_watch_change", change_during_card)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                          {A: [_BAD], B: [_QUOTA, _says("Spare answered")], C: [_BAD, _says("Spare answered")]})
    assert run.cards == 1 and edited and run.text == "Spare answered"
    by_key = {key: payload for payload, key in gateway.uploads}
    sent = []
    for key, options in zip(gateway.creates, gateway.capture_requests, strict=True):
        payload = by_key[key]
        approval = options.get("credit_approval")
        assert approval == _manifest(ctx.drive_root, key).get("creditApproval")
        sent.append((payload["model"], payload["account"], approval))
    expected = {"client": CLIENT, "revisions": ["new-revision"]} if replacement_granted else None
    assert sent == [
        (A, {"mode": "pin", "profileId": "account-a"}, None),
        (B, {"mode": "pin", "profileId": "account-b"}, {"client": CLIENT, "revisions": ["old-revision"]}),
        (C, {"mode": "pin", "profileId": "account-c"}, None),
        (A, {"mode": "pin", "profileId": "account-a"}, None),
        (C if replace_model else B, {"mode": "pin", "profileId": "account-e"}, expected),
    ]
    _, old_key, _, _, new_key = gateway.creates
    assert [old_key] == edited and old_key != new_key


@pytest.mark.parametrize("pending", [True, False], ids=["cancel-a-live-operation", "keep-a-terminal-receipt"])
def test_stop_during_lookup_preserves_the_operation_and_its_evidence(setup, grants, wire, pending):
    root, gateway, client = setup
    control = wire(root, gateway)
    control.stop_after_lookup, gateway.pending = True, pending
    with pytest.raises(ClaudexorModelError) as caught:
        client.chat(ASK, MODEL, model_poll_control=lambda: "cancelled" if control.stopped else None)
    assert caught.value.control_reason == "cancelled" and caught.value.operation_id == "op-0"
    assert gateway.cancels == ([("op-0", "host_cancelled")] if pending else []) and not gateway.acks
    assert control.paths == [CREATE, LOOKUP]
    [row] = attempt_rows_in_start_order(root)
    assert row["state"] == ("unresolved" if pending else "settled") and row["credit_admissions"] == [ADMISSION]
    if not pending:
        assert caught.value.model_result["message"]["content"] == "Retained answer"
        kept, _, _ = read_call_payload(root, task_id="task-one", call_id=f"{row['attempt_id']}_model_response")
        assert kept["operation_id"] == "op-0" and kept["dispatch_state"] == "response_received"


@pytest.mark.parametrize("store", ["original", ""])
def test_lost_create_on_an_engine_without_lookup_rejoins_by_the_same_post(setup, wire, store):
    root, gateway, client = setup
    control = wire(root, gateway, paid=False)
    control.create_fault = "read_timeout"  # lose the reply after acceptance
    gateway.operation_catalog = gateway.operation_catalog[len(OPERATIONS):-1]  # pre-6.8 create, no lookup
    gateway.store_identity = store  # pre-4.4 can only reuse the original gateway
    answer, _ = client.chat(ASK, MODEL)
    body, key = control.identity  # wire checks the exact bytes, query and key of both POSTs
    assert answer["content"] == "Retained answer" and "creditApproval" not in json.loads(body)
    assert control.paths == [CREATE, CREATE] and gateway.creates == [key, key]
    assert gateway.accepted_operations == {key: 0} and len(gateway.uploads) == 1
    [row] = attempt_rows_in_start_order(root)
    assert (row["attempt_id"], row["state"]) == (key, "settled")


@pytest.mark.parametrize("approved", [True, False])
def test_lookup_that_cannot_match_the_frozen_limits_never_drops_them(setup, grants, monkeypatch, approved):
    root, gateway, client = setup
    parameter = {"name": "includeModelLimits", "location": "query", "enum": ["true"]}
    gateway.operation_catalog = [*(OPERATIONS if approved else []),
                                 {"method": "POST", "path": CREATE, "parameters": [parameter]},
                                 {"method": "POST", "path": LOOKUP, "parameters": [parameter]}]
    gateway.lose_create = True
    monkeypatch.setattr(dispatch, "paid_dispatch_allowed", lambda _ctx=None: True)
    read = gateway.operations

    def catalog(**kw):
        rows = read(**kw)
        if gateway.creates:
            rows[-1].pop("parameters")
        return rows

    monkeypatch.setattr(gateway, "operations", catalog)
    if approved:
        with pytest.raises(ClaudexorModelError) as caught:
            client.chat(ASK, MODEL)
        assert caught.value.new_generation_forbidden
        assert gateway.capture_requests == [{"credit_approval": APPROVAL, "include_model_limits": True}]
    else:
        client.chat(ASK, MODEL)
        assert gateway.capture_requests == [{"include_model_limits": True}] * 2
    assert len(gateway.accepted_operations) == len(attempt_rows_in_start_order(root)) == 1
    assert not gateway.lookups


@pytest.mark.parametrize("fault", ["disconnect", "timeout", "busy", "empty", "missing", "bad_row"])
def test_unread_catalog_after_create_is_read_again_before_lookup(setup, wire, monkeypatch, fault):
    root, gateway, client = setup
    control = wire(root, gateway, paid=False)
    catalog = gateway.operation_catalog[len(OPERATIONS):]
    reads = []

    def serve(req):
        assert req.url.path == "/v2/operations"
        reads.append(list(control.paths))
        if len(reads) == 2:  # no catalog cached on the replacement gateway
            if fault == "disconnect":
                raise httpx.ReadError("disconnected", request=req)
            if fault == "timeout":
                raise httpx.ReadTimeout("timeout", request=req)
            if fault == "busy":
                return httpx.Response(503, json={"code": "daemon_busy"})
            if fault == "missing":
                return httpx.Response(200, json={})
            return httpx.Response(200, json={"operations": [None] if fault == "bad_row" else []})
        return httpx.Response(200, json={"operations": catalog})

    control.catalog = serve
    monkeypatch.setattr(gateway, "operations", control.operations)
    answer, _ = client.chat(ASK, MODEL, timeout=1)
    assert answer["content"] == "Retained answer"
    assert reads == [[], [CREATE], [CREATE]] and control.paths == [CREATE, LOOKUP]
    assert len(gateway.creates) == 1


@pytest.mark.parametrize("source", ["lookup", "catalog"])
def test_unrelated_lookup_404_ends_a_live_call_unknown(main_call, wire, monkeypatch, source):
    ctx, gateway, *_ = main_call
    control = wire(ctx.drive_root, gateway, paid=False)
    gateway.operation_catalog = gateway.operation_catalog[len(OPERATIONS):]
    monkeypatch.setattr(transport.config, "NETWORK_WAIT_BACKOFF_START_SEC", 0.001)
    if source == "lookup":
        control.lookup_faults = [(404, "http_404")]  # another read would spuriously succeed
    else:
        read = gateway.operations

        def once(**kw):
            if gateway.catalog_reads == 1:
                gateway.catalog_reads += 1
                raise ClaudexorUnavailable("model_operation_not_found", "wrong endpoint", status_code=404)
            return read(**kw)

        monkeypatch.setattr(gateway, "operations", once)
    with pytest.raises(ClaudexorModelError) as caught:
        ctx.llm.chat(ASK, MODEL)
    assert caught.value.code == "model_outcome_unknown" and caught.value.new_generation_forbidden
    assert control.paths == ([CREATE, LOOKUP] if source == "lookup" else [CREATE])
    assert attempt_rows_in_start_order(ctx.drive_root)[0]["state"] == "unresolved"


@pytest.mark.parametrize("reason", ["owner_stop", "owner_pause", "deadline", None])
def test_live_misses_outlast_the_socket_timeout_and_keep_the_wait_clock(tracked_round, monkeypatch, reason):
    ctx, gateway, *_ = tracked_round
    clock, silence, creates, probes = [0.0], [], [], []
    monkeypatch.setattr(transport.config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.25)
    monkeypatch.setattr(transport.config, "NETWORK_WAIT_BACKOFF_START_SEC", 1)
    monkeypatch.setattr(transport, "time", SimpleNamespace(monotonic=lambda: clock[0],
                        sleep=lambda delay: clock.__setitem__(0, clock[0] + delay)))
    monkeypatch.setattr("ouroboros.reply_wait.engine_wait", lambda seconds, **kw: silence.append(seconds))
    send = gateway.create_model_operation

    def lose(ref, **kw):
        creates.append((ref, kw))
        if not reason and len(creates) == 4:
            return send(ref, **kw)
        assert len(creates) <= 10
        raise ClaudexorUnavailable("daemon_unreachable", "lost reply")

    def lookup(*args, **kw):
        probes.append(len(creates))
        if len(probes) == 3:
            clock[0] += 0.5
            raise ClaudexorUnavailable("daemon_unreachable", "silent")
        raise ClaudexorUnavailable("model_operation_not_found", "not accepted", status_code=404)

    monkeypatch.setattr(gateway, "create_model_operation", lose)
    monkeypatch.setattr(gateway, "lookup_model_operation", lookup)
    if reason:
        with pytest.raises(ModelWaitInterrupted) as caught:
            ctx.llm.chat(ASK, MODEL, timeout=0.2, model_poll_control=lambda: reason if clock[0] >= 4 else None)
        assert caught.value.control_reason == reason
        assert clock[0] == 4 and len(creates) == 3
        assert [value for value in silence if value is not None] == [0, 1, 3.5]  # neither miss ended the chat's wait
    else:
        answer, _ = ctx.llm.chat(ASK, MODEL, timeout=0.2)
        assert answer["content"] == "Ответ 🐍"
        assert len(creates) == 4
    assert all(call == creates[0] for call in creates)


@pytest.mark.parametrize("remote", [False, True])
def test_key_recovery_keeps_the_callers_gateway_signature(setup, remote):
    from ouroboros.observability import persist_call

    root, gateway, _ = setup
    ref = {"kind": "remote", "connection": "other"} if remote else {}
    persist_call(root, task_id="task-one", call_id="one_model_request", call_type="llm_claudexor_request",
                 payload={}, keep_raw=True, manifest={"invocation_id": "one", "request_ref": REF,
                 "capture_failure_evidence": False, "capture_effort_evidence": False, "engine_ref": ref})
    gateway.accepted_operations["one"] = 0
    gateway.pending = True

    def bound(request):
        assert request["engine_ref"] == ref
        return gateway

    row = {"task_id": "task-one", "attempt_id": "one"}
    assert transport.recover_model_attempt(root, row, gateway_factory=bound if remote else lambda: gateway) is None
    assert gateway.lookups == ["one"] and gateway.closed == int(remote)
    assert not gateway.creates


@pytest.mark.parametrize("create_fault", ["not_received", "read_timeout", "busy"])
def test_uncertain_create_reposts_only_after_an_exact_lookup_miss(main_call, wire, monkeypatch, create_fault):
    ctx, gateway, owner, events, _, _ = main_call
    control = wire(ctx.drive_root, gateway, paid=False)
    gateway.operation_catalog = gateway.operation_catalog[len(OPERATIONS):]  # no account credits
    control.create_fault = create_fault
    control.lookup_faults = [(503, "daemon_busy"), (503, "daemon_unavailable"), (404, "model_operation_not_found")]
    monkeypatch.setattr(transport.config, "NETWORK_WAIT_BACKOFF_START_SEC", 0.001)
    monkeypatch.setattr(ctx.llm, "_get_remote_client", lambda *_: pytest.fail("Paid API fallback"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    for key, value in {"OUROBOROS_MODEL": MODEL, "OUROBOROS_MODEL_FALLBACKS": "openai/gpt-4o",
                       "OUROBOROS_CONTEXT_MODE": "max", "OUROBOROS_TASK_REVIEW_MODE": "off",
                       "OUROBOROS_SAFETY_MODE": "off", "MCP_ENABLED": "false", "OUROBOROS_MAX_ROUNDS": "4"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("USE_LOCAL_MAIN", raising=False)
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    tools = _loop_tools(ctx, owner)
    tools._ctx.is_direct_chat = True
    tools._ctx.model_wait_context = owner
    owner.worker_slot_held = False
    answer, _, _ = _run_denial_loop(ctx, tools, events)
    assert answer == "Retained answer"
    body, key = control.identity
    assert "creditApproval" not in json.loads(body)
    assert control.paths == [CREATE, LOOKUP, LOOKUP, LOOKUP, CREATE]
    assert gateway.creates == [key] * (1 if create_fault == "not_received" else 2)
    assert list(gateway.accepted_operations) == [key] and len(gateway.uploads) == 1
    [row] = attempt_rows_in_start_order(ctx.drive_root)
    assert (row["attempt_id"], row["state"]) == (key, "settled")


def test_approved_create_ends_unknown_on_the_first_lookup_miss(setup, grants, wire):
    root, gateway, client = setup
    control = wire(root, gateway)
    control.lookup_faults = [(404, "model_operation_not_found")]
    with pytest.raises(ClaudexorModelError) as missed:
        client.chat(ASK, MODEL)
    assert missed.value.new_generation_forbidden and missed.value.problem["code"] == "model_operation_not_found"
    assert control.paths == [CREATE, LOOKUP] and attempt_rows_in_start_order(root)[0]["state"] == "unresolved"


def test_approved_first_connection_failure_releases_without_lookup(setup, grants, wire):
    root, gateway, client = setup
    control = wire(root, gateway)
    control.create_fault = "connect"
    control.lookup_faults = [(404, "model_operation_not_found")]
    with pytest.raises(ClaudexorModelNotDispatched):
        client.chat(ASK, MODEL)
    assert control.paths == [CREATE] and json.loads(control.identity[0])["creditApproval"] == APPROVAL
    assert not gateway.accepted_operations and attempt_rows_in_start_order(root)[0]["state"] == "released"


@pytest.mark.parametrize("state", ["released", "unresolved", "dispatched"])
def test_model_create_connect_timeout_proves_non_delivery(setup, wire, monkeypatch, state):
    from ouroboros.loop_llm_call import classify_llm_exception

    transition = ua._transition

    def write(reservation, next_state, **kwargs):
        if next_state == "released" and state != "released" or next_state == "unresolved" and state == "dispatched":
            raise OSError("ledger write failed")
        return transition(reservation, next_state, **kwargs)

    monkeypatch.setattr(ua, "_transition", write)
    root, gateway, client = setup
    control = wire(root, gateway, paid=False)
    gateway.operation_catalog = gateway.operation_catalog[len(OPERATIONS):]
    control.create_fault = "connect"
    with pytest.raises(ClaudexorModelNotDispatched) as refused:
        client.chat(ASK, MODEL, timeout=0.2)
    assert refused.value.code == "daemon_unreachable" and control.paths == [CREATE]
    assert not gateway.accepted_operations and attempt_rows_in_start_order(root)[0]["state"] == state
    classified = classify_llm_exception(refused.value, repr(refused.value))
    assert (classified.kind, classified.retry_same_request) == ("transport_unavailable", True)


def test_lookup_control_timeout_rejoins_without_fallback_or_web(main_call, grants, wire, monkeypatch):
    ctx, gateway, owner, events, _, _ = main_call
    control = wire(ctx.drive_root, gateway)
    control.timeout_count = 1
    monkeypatch.setattr(transport.config, "NETWORK_WAIT_BACKOFF_START_SEC", 0.001)
    get_result, reads = gateway.get_model_result, []

    def delayed_result(operation_id, **kwargs):
        reads.append(operation_id)
        if len(reads) == 1:
            raise ClaudexorUnavailable("model_result_not_ready", "Result read during control outage", status_code=409)
        return get_result(operation_id, **kwargs)

    monkeypatch.setattr(gateway, "get_model_result", delayed_result)
    for key, value in {"OUROBOROS_MODEL": MODEL, "OUROBOROS_MODEL_FALLBACKS": "claudexor::codex=spare-model",
                       "OUROBOROS_CONTEXT_MODE": "max", "OUROBOROS_TASK_REVIEW_MODE": "off",
                       "OUROBOROS_SAFETY_MODE": "off", "MCP_ENABLED": "false", "OUROBOROS_MAX_ROUNDS": "4"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("USE_LOCAL_MAIN", raising=False)
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    tools = _loop_tools(ctx, owner)
    tools._ctx.is_direct_chat = True
    tools._ctx.model_wait_context = owner
    owner.worker_slot_held = False
    answer, _, _ = _run_denial_loop(ctx, tools, events)
    assert answer == "Retained answer"
    assert control.paths == [CREATE, LOOKUP, LOOKUP, f"{CREATE}/op-0"] and reads == ["op-0", "op-0"]
    assert all(0 < timeout <= 60 for timeout in control.lookup_timeouts)
    journal = (ctx.drive_logs / "events.jsonl").read_text(encoding="utf-8")
    assert "same_model_operation_pending" in journal and "same_model_operation_rejoined" in journal


@pytest.mark.parametrize("paid", [True, False, None], ids=["credit", "included", "no-grant"])
def test_terminal_recovery_reads_the_saved_identity_then_rejoins_by_id(setup, grants, wire, monkeypatch, paid):
    from ouroboros import usage_store
    from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage
    from supervisor import queue

    root, gateway, client = setup
    control = wire(root, gateway, paid=paid)
    if paid is None:
        gateway.operation_catalog = gateway.operation_catalog[len(OPERATIONS):]
        control.create_fault = "read_timeout"
        control.lookup_faults = [(401, "auth_required")]  # leave a key without an id for the next process
    control.status, control.code = 404, "model_operation_not_found"
    with pytest.raises(ClaudexorModelError, match="model_outcome_unknown") as raised:
        client.chat(ASK, MODEL)
    assert raised.value.new_generation_forbidden
    [first] = attempt_rows_in_start_order(root)
    key = first["attempt_id"]
    assert not _manifest(root, key).get("operation_id")
    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *_a, **_kw: False)
    write_task_result(root, "task-one", "cancelled")
    reconcile_abandoned_usage(root)  # still a miss: keep the debit unproven
    [miss] = attempt_rows_in_start_order(root)
    assert miss["state"] == "unresolved" and not _manifest(root, key).get("operation_id")
    with usage_store.hold(root) as txn:
        assert txn.record_recovery(key, {**miss["recovery"], "due_at": "2000-01-01T00:00:00+00:00"},
                                   expected_revision=miss["revision"])

    control.status, gateway.pending = 200, True
    reconcile_abandoned_usage(root)  # lookup finds the running operation
    assert _manifest(root, key)["operation_id"] == "op-0"
    [pending] = attempt_rows_in_start_order(root)
    assert pending["state"] == "unresolved" and not gateway.acks
    gateway.pending = False
    reconcile_abandoned_usage(root)  # only the known id now
    [settled] = attempt_rows_in_start_order(root)
    assert settled["attempt_id"] == key and settled["state"] == "settled"
    assert settled.get("credit_admissions", []) == ([ADMISSION] if paid else [])
    assert settled["cost_usd"] is None and not settled["cost_final"]
    assert control.paths == [CREATE, LOOKUP, LOOKUP, LOOKUP, f"{CREATE}/op-0"]
    kept, payload, _ = read_call_payload(root, task_id="task-one", call_id=f"{key}_model_response")
    assert kept["operation_id"] == "op-0" and json.loads(payload["result_json_utf8"])["outcome"] == "completed"
    assert gateway.acks == [("op-0", REF["sha256"])] and not gateway.cancels
