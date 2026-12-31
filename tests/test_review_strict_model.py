"""#784: a named review-panel route asks the engine to keep its exact model.

The wire field rides only the engine's declared ``runControlKeys`` support (the G12
contract): an engine that does not declare it keeps ordinary routing, and the
omission is recorded (``engine_capability_missing``), never claimed as a guarantee.
Recovery replays the stored request bytes, so a refused strict start replays strict
and a pre-change recorded send is never back-filled.
"""
from types import SimpleNamespace

import pytest

from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable
from ouroboros.review_session_preparation import (
    prepare_review_session_request,
    session_strict_model_request,
    strict_model_candidate,
)
from ouroboros.review_thread_continuity import thread_turn_request
from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session
from tests._review_session_route_shared import FakeGateway, fake_route as _fake_route

fake_route = _fake_route

SUPPORTING = {"runControlKeys": ["promptCacheTtl", "strictModel"],
              "harnesses": [{"id": "worker", "promptCacheTtls": ["5m", "1h"],
                            "accessProfilesSupported": ["readonly", "workspace_write"]}]}
UNDECLARED = {"runControlKeys": ["promptCacheTtl"],  # 6.6.0 and older never list strictModel
              "harnesses": [{"id": "worker", "promptCacheTtls": ["5m", "1h"],
                            "accessProfilesSupported": ["readonly", "workspace_write"]}]}


class _Gateway:
    engine_version = "6.7.0"

    def __init__(self, catalog=None, fail=False):
        self._catalog, self._fail, self.capability_calls = catalog, fail, 0

    def agent_capabilities(self, **_kw):
        self.capability_calls += 1
        if self._fail:
            raise RuntimeError("capabilities refused")
        return dict(self._catalog)


@pytest.fixture(autouse=True)
def _deterministic_ttl(monkeypatch):
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "default")


def _prepare(gateway, model="model-a", use_thread=False):
    invocation = SimpleNamespace(timeout_sec=60, instructions="review", use_thread=use_thread,
                                 output_schema=None, thread_id="th-1" if use_thread else "",
                                 access="readonly", source_delivery={}, task_id="t-1")
    route = SimpleNamespace(route_id="worker", model=model, effort="", profile_id="")
    facts = {}
    request = prepare_review_session_request(
        invocation, route, prompt="review diff", root="/repo",
        thread_id="th-1" if use_thread else "", schema_asked=False,
        delivery_facts=facts, gateway=gateway)
    return request, facts


def test_named_panel_sends_strict_model_on_declared_support_with_one_shared_lookup():
    gateway = _Gateway(SUPPORTING)
    request, facts = _prepare(gateway)
    assert request["strictModel"] is True
    assert (request["harnesses"], request["primaryHarness"], request["model"]) == (
        ["worker"], "worker", "model-a")
    assert facts["strict_model"] == {"requested": True, "submitted": True, "reason": None}
    assert gateway.capability_calls == 1  # one shared catalog read; the TTL gate adds none


def test_thread_turn_body_keeps_strict_model():
    request, _facts = _prepare(_Gateway(SUPPORTING), use_thread=True)
    turn = thread_turn_request(request)
    assert turn["strictModel"] is True
    for stripped in ("_use_thread", "_thread_id", "scope", "execution"):
        assert stripped not in turn


def test_engine_without_declaration_keeps_ordinary_routing():
    gateway = _Gateway(UNDECLARED)
    request, facts = _prepare(gateway)
    assert "strictModel" not in request
    assert facts["strict_model"] == {"requested": True, "submitted": None,
                                     "reason": "engine_capability_missing"}
    assert gateway.capability_calls == 1


def test_unnamed_route_and_auto_are_not_strict_candidates():
    gateway = _Gateway(SUPPORTING)
    request, facts = _prepare(gateway, model="")
    assert "strictModel" not in request
    assert facts["strict_model"]["reason"] == "route_model_unpinned"
    assert gateway.capability_calls == 0  # no named model: no lookup at all
    auto_request, auto_facts = _prepare(_Gateway(SUPPORTING), model="auto")
    assert "strictModel" not in auto_request
    assert auto_facts["strict_model"]["reason"] == "route_model_unpinned"
    assert not strict_model_candidate(SimpleNamespace(model="auto"))
    assert strict_model_candidate(SimpleNamespace(model="model-a"))


def test_capabilities_failure_is_recorded_not_swallowed():
    request, facts = _prepare(_Gateway(SUPPORTING, fail=True))
    assert "strictModel" not in request
    assert facts["strict_model"]["reason"] == "capabilities_read_failed"


def test_malformed_run_control_keys_do_not_admit_strict_model():
    for malformed in (1, "strictModel", {"strictModel": True}):
        gateway = _Gateway({"runControlKeys": malformed})
        request, facts = _prepare(gateway)
        assert "strictModel" not in request
        assert facts["strict_model"]["reason"] == "engine_capability_missing"


def test_ttl_active_shares_the_single_catalog_read(monkeypatch):
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "1h")
    gateway = _Gateway(SUPPORTING)
    request, facts = _prepare(gateway)
    assert request["strictModel"] is True and request["promptCacheTtl"] == "1h"
    assert gateway.capability_calls == 1  # the strict gate and the TTL gate share one read


def test_session_strict_model_request_gate_vocabulary():
    route = SimpleNamespace(route_id="worker", model="model-a", effort="", profile_id="")
    request = {}
    assert session_strict_model_request(request, route=route, capabilities=SUPPORTING) == {
        "requested": True, "submitted": True, "reason": None}
    assert request["strictModel"] is True
    assert session_strict_model_request({}, route=route, capabilities={})["reason"] == "engine_capability_missing"
    assert session_strict_model_request({}, route=route, capabilities=None)["reason"] == "capabilities_unavailable"
    unnamed = SimpleNamespace(route_id="worker", model="", effort="", profile_id="")
    assert session_strict_model_request({}, route=unnamed, capabilities=SUPPORTING) == {
        "requested": False, "submitted": None, "reason": "route_model_unpinned"}


def _thread_transport(monkeypatch):
    original_init = FakeGateway.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.engine_version = "3.23.0"

    def create_thread(self, request, *, idempotency_key=""):
        self.thread_creates = getattr(self, "thread_creates", [])
        self.thread_creates.append(dict(request))
        return {"id": "thr-strict"}

    def start_thread_turn(self, thread_id, request, *, idempotency_key=""):
        self.start_requests.append(dict(request))
        self.start_keys.append(idempotency_key)
        if FakeGateway.start_error is not None:  # the POST entered; its outcome is unknown
            exc, FakeGateway.start_error = FakeGateway.start_error, None
            raise exc
        return {"runId": "run-thread", "turnId": "turn-thread"}

    def get_thread(self, thread_id):
        return {"thread": {"headRunId": "run-thread"},
                "turns": [{"id": "turn-thread", "runId": "run-thread"}]}

    monkeypatch.setattr(FakeGateway, "__init__", init)
    monkeypatch.setattr(FakeGateway, "create_thread", create_thread, raising=False)
    monkeypatch.setattr(FakeGateway, "start_thread_turn", start_thread_turn, raising=False)
    monkeypatch.setattr(FakeGateway, "get_thread", get_thread, raising=False)


def _start(tmp_path, monkeypatch, catalog, *, thread=False, retry_state=None, operation_id=""):
    monkeypatch.setattr(FakeGateway, "agent_capabilities", lambda self: dict(catalog))
    gateway = FakeGateway()
    monkeypatch.setattr("ouroboros.execution_domain.seat_gateway", lambda *_args, **_kwargs: ({}, gateway))
    monkeypatch.setenv("OUROBOROS_REVIEW_SESSION_ROUTE", "worker=model-a")
    if thread:
        _thread_transport(monkeypatch)
    invocation = SessionInvocation(task_id="t-strict", surface="scope_review", slot_id="scope_slot_1",
                                   timeout_sec=30, use_thread=thread,
                                   thread_id="thr-strict" if thread else "",
                                   retry_state=retry_state, operation_id=operation_id)
    return run_delegated_review_session(prompt="review diff", root=str(tmp_path),
                                        custody_drive=tmp_path, invocation=invocation)


def _sent(fake_route):
    """Every start POST this test made, first to last: (idempotency key, body)."""
    return [(key, body) for gateway in fake_route.instances
            for key, body in zip(gateway.start_keys, gateway.start_requests)]


def test_named_send_reaches_both_transports_and_undeclaring_engine_keeps_ordinary_routing(
        tmp_path, monkeypatch, fake_route):
    # A named review-panel route on a supporting engine sends strict in both
    # transports: the direct body and the thread-turn body (thread_turn_request).
    direct = _start(tmp_path, monkeypatch, SUPPORTING)
    assert direct["run_id"] == "run-1" and direct["idempotent_recovery"] is False
    assert direct["review_source_delivery"]["strict_model"]["submitted"] is True
    assert _sent(fake_route)[-1][1]["strictModel"] is True

    threaded = _start(tmp_path, monkeypatch, SUPPORTING, thread=True)
    assert threaded["run_id"] == "run-thread" and threaded["idempotent_recovery"] is False
    assert _sent(fake_route)[-1][1]["strictModel"] is True

    # The same named route on an engine that never lists strictModel keeps
    # ordinary routing: no field on the wire, and the omission is recorded as
    # engine_capability_missing, never claimed as a guarantee.
    ordinary = _start(tmp_path, monkeypatch, UNDECLARED)
    assert ordinary["run_id"] == "run-1" and ordinary["idempotent_recovery"] is False
    assert ordinary["review_source_delivery"]["strict_model"] == {
        "requested": True, "submitted": None, "reason": "engine_capability_missing"}
    assert "strictModel" not in _sent(fake_route)[-1][1]


def test_next_plan_turn_needs_a_readable_catalog_but_not_tier_support(tmp_path, monkeypatch, fake_route):
    from ouroboros import delegate_custody
    from ouroboros.subagents import DelegationRoute

    _thread_transport(monkeypatch)
    gateway = FakeGateway()
    gateway.engine_build_sha = "a" * 40
    gateway.ask_input_limits = ClaudexorGateway.ask_input_limits.__get__(gateway)
    monkeypatch.setattr("ouroboros.execution_domain.seat_gateway", lambda *_a, **_kw: ({}, gateway))
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "1h")
    unavailable = ClaudexorUnavailable("daemon_unreachable", "catalog timed out")
    invalid = [
        None, {}, {"harnesses": []}, {"harnesses": "worker"}, {"harnesses": [{"id": "other"}]},
        {"harnesses": [{"id": "worker"}, {"id": "worker", "processingPreferences": ["standard"]}]},
        {"harnesses": [{"id": "worker", "processingPreferences": "standard"}]},
        {"harnesses": [{"id": "worker", "processingPreferences": None}]},
    ]
    reads = []

    def catalog():
        reads.append(True)
        if len(reads) == 1:
            raise unavailable
        if len(reads) <= len(invalid) + 1:
            return invalid[len(reads) - 2]
        limit = {"scope": "turn_text", "unit": "unicode_scalars", "limit": 50_000, "source": "fixture",
                 "verified_against": "v1", "askPromptBudget": {"shape": "ordinary_initial_attempt", "engineOverheadMax": 500}}
        return {**SUPPORTING, "harnesses": [{**SUPPORTING["harnesses"][0], "inputLimits": [limit]}]}

    gateway.agent_capabilities = catalog
    invocation = SessionInvocation("t-strict", "plan_review", "reader", 30, use_thread=True, thread_id="thr-strict",
                                   session_route=DelegationRoute("worker", "model-a"),
                                   row_processing={"processing_preference": "standard"})

    def ask():
        return run_delegated_review_session(prompt="Check the revision.", root=str(tmp_path),
                                            custody_drive=tmp_path, invocation=invocation)

    with monkeypatch.context() as unread:
        unread.setattr(delegate_custody, "record_start_requested", lambda *_a, **_kw: pytest.fail("unexpected START"))
        with pytest.raises(ClaudexorUnavailable) as refused:
            ask()
        assert refused.value is unavailable and unavailable.delegated_start_unrequested
        for expected in range(2, len(invalid) + 2):
            with pytest.raises(ReviewRouteUnavailable) as malformed:
                ask()
            assert malformed.value.code == "review_capability_unread" and malformed.value.delegated_start_unrequested
            assert len(reads) == expected and not _sent(fake_route)

    delivery = ask()["review_source_delivery"]
    [(key, turn)] = _sent(fake_route)
    assert len(reads) == len(invalid) + 2 and turn["strictModel"] and turn["promptCacheTtl"] == "1h"
    assert delivery["input_limit"]["prompt_budget"] == 49_500
    assert "processingPreference" not in turn and delivery["processing"]["reason"] == "processing_not_submitted"
    assert delegate_custody.invocation_record(tmp_path, key)["request"]["_thread_id"] == "thr-strict"


@pytest.mark.parametrize("thread", [False, True])
def test_started_recovery_rejoins_the_recorded_run_without_a_new_post(
        tmp_path, monkeypatch, fake_route, thread):
    started = _start(tmp_path, monkeypatch, UNDECLARED, thread=thread)
    posts = list(_sent(fake_route))
    token, recorded = posts[-1][0], dict(posts[-1][1])
    assert started["idempotent_recovery"] is False
    assert "strictModel" not in recorded

    # The run is durable, so recovery with this token rejoins it by lookup:
    # no request body is re-sent, and the recorded opt-out bytes stand.
    recovered = _start(tmp_path, monkeypatch, SUPPORTING, thread=thread,
                        retry_state={"pending_invocation_id": token})
    assert recovered["idempotent_recovery"] is True
    assert recovered["run_id"] == started["run_id"]
    assert _sent(fake_route) == posts  # zero new POSTs; a lookup answered the key
    assert _sent(fake_route)[-1][1] == recorded


@pytest.mark.parametrize("recorded, decision", [
    (SUPPORTING, {"requested": True, "submitted": True, "reason": None}),
    (UNDECLARED, {"requested": True, "submitted": None, "reason": "engine_capability_missing"}),
    (None, None),  # a start an older body recorded kept no decision at all
])
def test_a_cold_attach_only_collection_reports_the_strict_decision_its_start_recorded(
        tmp_path, monkeypatch, fake_route, recorded, decision):
    # The worker that sent the seat is gone: ``_observe_delegated_review`` reads the
    # started run attach-only (``_attach_only_run``), and its receipt carries only what
    # that start recorded, never today's catalog (which declares support here).
    from ouroboros import claudexor_daemon, usage_accounting as ua
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_operation import COLLECTED, _observe_delegated_review
    from ouroboros.review_records import ReviewRequest, ReviewSlot

    if recorded is None:
        monkeypatch.setattr("ouroboros.review_session_preparation.session_strict_model_request",
                            lambda *_args, **_kwargs: None)
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="t-strict", root_task_id="t-strict")):
        _start(tmp_path, monkeypatch, recorded or SUPPORTING, operation_id="op-strict")
    posts = list(_sent(fake_route))
    monkeypatch.setattr(FakeGateway, "agent_capabilities", lambda self: dict(SUPPORTING))
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: FakeGateway())
    request = ReviewRequest(surface="scope_review", task_id="t-strict", goal="review diff")
    slot = ReviewSlot(slot_id="scope_slot_1", model="model-a", route=ReviewRouteKind.AGENT_SESSION)
    row = {"operation_id": "op-strict", "slot_id": "scope_slot_1", "pending_invocation_id": posts[-1][0]}
    actor, fact = _observe_delegated_review(tmp_path, request, slot, row, "op-strict")
    assert fact == COLLECTED and actor.usage["collection"] == "attach_only_observation"
    assert (actor.usage.get("review_source_delivery") or {}).get("strict_model") == decision
    assert _sent(fake_route) == posts  # the collection read the run; nothing was posted again


@pytest.mark.parametrize("thread", [False, True])
def test_pending_replay_resends_the_recorded_bytes_under_the_recorded_key(
        tmp_path, monkeypatch, fake_route, thread):
    # The POST entered and its outcome is unknown: the invocation row stays
    # pending with the exact request bytes recorded before the wire attempt.
    FakeGateway.start_error = TimeoutError("accepted response lost")
    with pytest.raises(TimeoutError):
        _start(tmp_path, monkeypatch, UNDECLARED, thread=thread)
    posts = list(_sent(fake_route))
    token, recorded = posts[-1][0], dict(posts[-1][1])
    assert "strictModel" not in recorded

    # Supporting appears: a pending invocation is re-sent under its recorded key
    # with its recorded bytes — never re-derived, never back-filled.
    replayed = _start(tmp_path, monkeypatch, SUPPORTING, thread=thread,
                       retry_state={"pending_invocation_id": token})
    assert replayed["idempotent_recovery"] is True
    assert _sent(fake_route)[len(posts):] == [(token, recorded)]  # exactly one new POST
    assert "strictModel" not in _sent(fake_route)[-1][1]

    # A strict recorded start replays strict when the engine that accepted it has
    # since lost the declaration: the opt-in rides the recorded bytes too.
    FakeGateway.start_error = TimeoutError("accepted response lost")
    with pytest.raises(TimeoutError):
        _start(tmp_path, monkeypatch, SUPPORTING, thread=thread)
    posts = list(_sent(fake_route))
    strict_token, strict_recorded = posts[-1][0], dict(posts[-1][1])
    assert strict_recorded["strictModel"] is True

    replayed = _start(tmp_path, monkeypatch, UNDECLARED, thread=thread,
                       retry_state={"pending_invocation_id": strict_token})
    assert replayed["idempotent_recovery"] is True
    assert _sent(fake_route)[len(posts):] == [(strict_token, strict_recorded)]
    assert _sent(fake_route)[-1][1]["strictModel"] is True


def test_ordinary_delegate_request_builder_has_no_strict_model_seam():
    # The plain delegate dispatch (tools/delegate) never carries the G12 panel
    # field: an engine without the declaration keeps ordinary routing because
    # the ordinary request has no strictModel key to send at all.
    from ouroboros.subagents import DelegationRoute, delegated_run_shape
    from ouroboros.tools.delegate import _start_request

    for access in ("readonly", "workspace_write"):
        request = _start_request(
            SimpleNamespace(), DelegationRoute("worker", model="model-a"),
            delegated_run_shape(False, access), "/repo", "do the work", 60, "host instructions")
        assert request["model"] == "model-a" and "strictModel" not in request
