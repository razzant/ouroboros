"""End-to-end contract tests for unified model failure facts, Retry-After pacing,
bound Auto sibling rotation (1A), retired fallback_cooldown (3A), Safety transport
cleanup (4A), and routing-evidence observations (2A)."""

from __future__ import annotations

import email.utils
import importlib
import json
import pathlib
import time
from types import SimpleNamespace

import pytest

from ouroboros import failure_classification as fc
from ouroboros import llm_claudexor, llm_substitution, loop_llm_call, loop_transport, model_slots, safety
from ouroboros.primary_route_observation import route_facts_text
from ouroboros.settings_defaults import RETIRED_SETTING_KEYS, SETTINGS_DEFAULTS
from tests._native_model_testing import MODEL, SIBLING, A, B, _says, _scripted_round, result
from tests._native_model_testing import live_wait as live_wait
from tests._native_model_testing import main_call as main_call
from tests._native_model_testing import setup as setup
from tests._openrouter_wire import observe_route
from tests._usage_store_testing import ledger_rows

FIXTURES_PATH = pathlib.Path(__file__).parent / "fixtures" / "claudexor_model_failure_problems.json"


def _load_fixture_cases() -> dict[str, dict]:
    raw = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    assert raw["claudexorVersion"] == "6.7.0"
    assert isinstance(raw["cases"], dict) and len(raw["cases"]) == 9
    return raw["cases"]


@pytest.mark.parametrize(
    ("case_id", "expected_kind", "expected_retry", "expected_retry_after"),
    [
        ("sse_error_server_is_overloaded", "provider_transient", True, 364.0),
        ("sse_response_failed_server_error", "provider_transient", True, None),
        ("sse_response_failed_server_error_started", "provider_transient", True, None),
        ("http_503_overload_retry_after", "provider_transient", True, 45.0),
        ("http_429_rate_limit", "provider_transient", True, 12.0),
        ("http_429_quota_exhausted", "subscription_window_exhausted", False, 60.0),
        ("sse_content_refusal_cyber_policy", "codex_content_policy_denied", False, None),
        ("http_400_context_length_exceeded", "context_overflow", False, None),
        ("http_400_capability_refusal", "bad_request", False, None),
    ],
)
def test_all_claudexor_production_parser_fixtures_classify_accurately(
    case_id: str,
    expected_kind: str,
    expected_retry: bool,
    expected_retry_after: float | None,
):
    cases = _load_fixture_cases()
    case = cases[case_id]
    problem = case["problem"]
    error = llm_claudexor.ClaudexorModelError(problem)
    if case_id == "sse_content_refusal_cyber_policy":
        # Without Codex-specific denial flag, unified cause still classifies as content_filter (non-retryable).
        generic = loop_llm_call.classify_llm_exception(error)
        assert generic.kind == "content_filter" and generic.retry_same_request is False
        error.content_policy_denial = True
    found = loop_llm_call.classify_llm_exception(error)
    assert found.kind == expected_kind
    assert found.retry_same_request is expected_retry
    assert found.retry_after_sec == expected_retry_after
    assert error.retry_after_sec == expected_retry_after
    if expected_kind == "subscription_window_exhausted":
        assert found.reset_at == "2030-03-17T17:46:40.000Z"


def _inspect(root, monkeypatch, **selector):
    from ouroboros.route_inspection import inspect_route_tool

    monkeypatch.setattr(llm_claudexor, "metadata_gateway", lambda *a, **kw: None)
    ctx = SimpleNamespace(drive_root=root)
    return json.loads(inspect_route_tool(ctx, **selector))["empirical"]


def test_inspect_route_counts_a_received_overload_apart_from_the_answering_fallback(main_call, monkeypatch):
    root = main_call[0].drive_root
    case = _load_fixture_cases()["sse_error_server_is_overloaded"]
    refused = dict(result(outcome="failed", problem=case["problem"]), message=None, usage=None)
    run = _scripted_round(main_call, monkeypatch, [SIBLING],
                          {A: [(refused, case["dispatchState"])], B: [_says("fallback answer")]})
    assert run.models == [A, B] and run.text == "fallback answer"
    from ouroboros import observability

    monkeypatch.setattr(observability, "read_call_manifest", lambda *a, **kw: pytest.fail("new receipts need no files"))
    primary = _inspect(root, monkeypatch, role="main")
    spare = _inspect(root, monkeypatch, role="fallback:0")
    assert (primary["accepted_calls"], primary["failed_calls"], primary["unresolved_calls"]) == (0, 1, 0)
    assert primary["failure_causes"] == [{"status": None, "words": "overload", "count": 1}]
    assert (spare["accepted_calls"], spare["failed_calls"], spare["unresolved_calls"]) == (1, 0, 0)
    for route, stats in ((A, primary), (B, spare)):
        observed = observe_route(root, monkeypatch, f"claudexor::codex={route}")
        for key in ("accepted_calls", "failed_calls", "unresolved_calls", "failure_causes",
                    "duration_samples", "settled_calls", "unpriced_calls", "cost"):
            assert observed[key] == stats[key]
        assert stats["calls"] == stats["settled_calls"] == stats["unpriced_calls"] == 1
        assert stats["cost"] is None
    assert primary["duration_samples"] == 0 and spare["duration_samples"] == 1


def test_inspect_route_distinguishes_paid_refusal_incomplete_reply_and_lost_send(setup, monkeypatch):
    root, gateway, client = setup
    case = _load_fixture_cases()["http_503_overload_retry_after"]
    gateway.results = [result(outcome="failed", problem=case["problem"], cash=0.25, knowledge="exact"),
                       result(outcome="incomplete"), dict(result(), message=None), result(outcome="unknown")]
    gateway.dispatch = ["response_received"] * 3 + ["unknown"]
    with pytest.raises(llm_claudexor.ClaudexorModelError):
        client.chat([], MODEL)
    client.chat([], MODEL)
    for _ in range(2):
        with pytest.raises(llm_claudexor.ClaudexorModelError):
            client.chat([], MODEL)
    failed, accepted, rejected, unknown = ledger_rows(root)
    assert failed["model_response"] == {"outcome": "failed", "cause": "overload", "status": 503}
    assert accepted["model_response"]["outcome"] == "accepted"
    assert rejected["model_response"]["outcome"] == "failed"
    assert unknown.get("model_response", {"outcome": "unknown"})["outcome"] == "unknown"
    assert all("model_response_outcome" not in row for row in (failed, accepted, rejected, unknown))
    seen = _inspect(root, monkeypatch, route=MODEL)
    assert (seen["accepted_calls"], seen["failed_calls"], seen["unresolved_calls"]) == (1, 2, 1)
    assert (seen["settled_calls"], seen["priced_calls"], seen["cost"]) == (3, 1, 0.25)
    assert seen["failure_causes"] == [{"status": None, "words": "response_rejected", "count": 1},
                                      {"status": 503, "words": "overload", "count": 1}]
    assert seen["duration_samples"] == 1
    assert seen["duration_ms_p50"] == seen["duration_ms_p90"] == round(accepted["duration_ms"], 1)
    assert seen["ttft_samples"] == 0


def test_route_reports_keep_usable_messages_and_typed_processing_refusals_distinct(setup, monkeypatch):
    from tests._native_model_testing import refusal

    root, gateway, client = setup
    tool_only = result()
    tool_only["message"]["content"] = None
    incomplete = result(outcome="incomplete", problem={"code": "incomplete", "context": {"reason": "max_output_tokens"}})
    incomplete["message"] = {"role": "assistant", "content": "Usable partial answer."}
    flagged = result(problem={"code": "response_rejected", "message": "Part of the response was rejected."})
    processing, limited = refusal(), refusal()
    limited["problem"]["context"]["failure"] = {"cause": "rate_limit"}
    gateway.results = [tool_only, incomplete, flagged, processing, limited]
    gateway.dispatch = ["response_received"] * 5

    message, _ = client.chat([], MODEL)
    assert message["content"] is None and message["tool_calls"] == tool_only["message"]["tool_calls"]
    message, usage = client.chat([], MODEL)
    assert message["content"] == "Usable partial answer." and usage["response_finish_reason"] == "length"
    message, _ = client.chat([], MODEL)  # delivery takes a completed usable reply whatever problem code rides on it
    assert message == flagged["message"]
    for _ in range(2):
        with pytest.raises(llm_claudexor.ClaudexorModelError) as raised:
            client.chat([], MODEL)
        assert raised.value.code == "processing_unavailable"
    rows = ledger_rows(root)
    assert [row["attempt_id"] for row in rows] == gateway.creates
    assert [row["model_response"] for row in rows] == [
        {"outcome": "accepted"}, {"outcome": "accepted"}, {"outcome": "accepted"},
        {"outcome": "failed", "cause": "processing_unavailable", "status": 429},
        {"outcome": "failed", "cause": "rate_limit", "status": 429},
    ]
    for stats in (_inspect(root, monkeypatch, route=MODEL), observe_route(root, monkeypatch, MODEL)):
        assert (stats["accepted_calls"], stats["failed_calls"], stats["unresolved_calls"]) == (3, 2, 0)
        assert (stats["duration_samples"], stats["ttft_samples"]) == (3, 0)
        assert stats["failure_causes"] == [{"status": 429, "words": "processing_unavailable", "count": 1},
                                          {"status": 429, "words": "rate_limit", "count": 1}]


@pytest.mark.parametrize("code,typed,cause", [
    ("response_rejected", "unknown", "response_rejected"),
    ("processing_unavailable", "unknown", "processing_unavailable"),
    ("processing_unavailable", "rate_limit", "rate_limit"),
])
def test_unknown_typed_cause_never_replaces_a_named_refusal_code(code, typed, cause):
    from ouroboros.claudexor_model_recovery import operation_receipt

    refused = {"outcome": "failed", "problem": {"code": code, "context": {"failure": {"cause": typed}}}}
    assert operation_receipt(refused, "failed") == {"outcome": "failed", "cause": cause}


@pytest.mark.parametrize("code,context,cause", [
    pytest.param("subscription_window_exhausted", {}, "quota", id="spent-window"),
    pytest.param("rate_limited", {}, "rate_limit", id="rate-limit"),
    pytest.param("provider_failed", {"vendorCode": "server_is_overloaded",
                                     "failure": {"cause": "unknown"}}, "overload", id="vendor-over-unknown"),
    pytest.param("provider_failed", {"vendorCode": "server_is_overloaded",
                                     "failure": {"cause": "server_error"}}, "server_error", id="typed-over-vendor"),
    pytest.param("subscription_window_exhausted", {"failure": {"cause": "auth"}}, "auth", id="typed-over-code"),
    pytest.param("provider_failed", {"vendorCode": "private_provider_token"}, None, id="unknown-vendor"),
])
def test_refusal_receipt_takes_only_a_closed_cause(code, context, cause):
    from ouroboros.claudexor_model_recovery import operation_receipt

    refused = {"outcome": "failed", "problem": {"code": code, "context": context}}
    assert operation_receipt(refused, "failed") == {"outcome": "failed", **({"cause": cause} if cause else {})}


def test_inspect_route_counts_received_failure_even_when_settlement_fails(setup, monkeypatch):
    root, gateway, client = setup
    case = _load_fixture_cases()["sse_error_server_is_overloaded"]
    gateway.results = [dict(result(outcome="failed", problem=case["problem"]), message=None, usage=None), result()]
    gateway.dispatch = ["response_received"] * 2

    def unavailable(*a, **kw):
        raise OSError("settlement write failed")

    monkeypatch.setattr("ouroboros.usage_accounting.settle_attempt", unavailable)
    with pytest.raises(llm_claudexor.ClaudexorModelError):
        client.chat([], MODEL)
    assert client.chat([], MODEL)[0]["content"] == "Ответ 🐍"
    failed, accepted = ledger_rows(root)
    assert failed["state"] == accepted["state"] == "unresolved"
    assert failed["model_response"]["outcome"] == "failed"
    assert accepted["model_response"]["outcome"] == "accepted"
    seen = _inspect(root, monkeypatch, route=MODEL)
    assert (seen["accepted_calls"], seen["failed_calls"], seen["unresolved_calls"]) == (1, 1, 0)
    assert seen["settled_calls"] == 0 and seen["cost"] is None
    assert seen["duration_samples"] == 1 and seen["duration_ms_p50"] == round(accepted["duration_ms"], 1)


@pytest.mark.parametrize("persistent", [False, True], ids=["once", "persistent"])
def test_received_503_survives_cash_extraction_failure(setup, monkeypatch, persistent):
    from ouroboros import claudexor_model_recovery, usage_accounting

    root, gateway, client = setup
    case = _load_fixture_cases()["http_503_overload_retry_after"]
    gateway.results = [dict(result(outcome="failed", problem=case["problem"], cash=0.25, knowledge="exact"),
                            message=None, usage=None)]
    gateway.dispatch = [case["dispatchState"]]
    parse_cost = claudexor_model_recovery.provider_cost_value
    injected = []

    def parse(value):
        if value == 0.25 and (persistent or not injected):
            injected.append(value)
            raise OSError("cash extraction failed")
        return parse_cost(value)

    def unexpected_settlement(*args, **kwargs):
        pytest.fail("cost extraction failed before settle_attempt")

    with monkeypatch.context() as patch:
        patch.setattr(claudexor_model_recovery, "provider_cost_value", parse)
        patch.setattr(usage_accounting, "settle_attempt", unexpected_settlement)
        # finish() also extracts usage. The ledger must already know the refusal if that fails too.
        with pytest.raises((llm_claudexor.ClaudexorModelError, OSError)) as raised:
            client.chat([], MODEL)
    assert injected and len(gateway.creates) == 1
    if isinstance(raised.value, OSError):
        assert persistent and str(raised.value) == "cash extraction failed"
    else:
        assert raised.value.status_code == 503 and raised.value.provider_response_received
    row, = ledger_rows(root)
    assert row["state"] == "unresolved" and row.get("cost_usd") is None
    assert row["model_response"] == {"outcome": "failed", "cause": "overload", "status": 503}
    for stats in (_inspect(root, monkeypatch, route=MODEL), observe_route(root, monkeypatch, MODEL)):
        assert (stats["failed_calls"], stats["accepted_calls"], stats["unresolved_calls"]) == (1, 0, 0)
        assert stats["settled_calls"] == stats["duration_samples"] == 0 and stats["cost"] is None
        assert stats["failure_causes"] == [{"status": 503, "words": "overload", "count": 1}]


def test_recovery_keeps_a_received_refusal_when_price_extraction_fails(setup, monkeypatch):
    from ouroboros import claudexor_model_recovery, usage_accounting as ua
    from ouroboros.observability import persist_call

    root, gateway, _ = setup
    reservation = ua.reserve_attempt(ua.AttemptRequest(model=MODEL, provider="claudexor", drive_root=root))
    ua.mark_dispatched(reservation)
    before, = ledger_rows(root)
    persist_call(root, task_id=before["task_id"], call_id=f"{reservation.attempt_id}_model_request",
                 call_type="llm_claudexor_request", payload={"messages": []}, keep_raw=True,
                 manifest={"invocation_id": reservation.attempt_id, "operation_id": "op-0"})
    case = _load_fixture_cases()["http_503_overload_retry_after"]
    gateway.results = [result(outcome="failed", problem=case["problem"], cash=0.25, knowledge="exact")]

    def unreadable(_value):
        raise OSError("cash extraction failed")

    with monkeypatch.context() as patch:
        patch.setattr(claudexor_model_recovery, "provider_cost_value", unreadable)
        with pytest.raises(OSError, match="cash extraction failed"):
            llm_claudexor.recover_model_attempt(root, before, gateway_factory=lambda: gateway)
    kept, = ledger_rows(root)
    assert kept == {**before, "revision": before["revision"] + 1,
                    "model_response": {"outcome": "failed", "cause": "overload", "status": 503}}
    from ouroboros import reader_context

    row, = reader_context.list_items(root, query='failed')['items']
    assert row['id'] == reservation.attempt_id and 'Failed · Dispatched' in row['subtitle']
    assert kept["state"] == "dispatched" and kept.get("cost_usd") is None
    for stats in (_inspect(root, monkeypatch, route=MODEL), observe_route(root, monkeypatch, MODEL)):
        assert (stats["calls"], stats["open_calls"], stats["failed_calls"]) == (1, 0, 1)
        assert stats["settled_calls"] == 0 and stats["cost"] is None
        assert stats["failure_causes"] == [{"status": 503, "words": "overload", "count": 1}]
    disposition, usage, cost, final = llm_claudexor.recover_model_attempt(root, kept, gateway_factory=lambda: gateway)
    assert disposition == "settled" and gateway.reads == ["op-0"] and len(gateway.acks) == 1 and not gateway.creates
    stored = ua.settle_attempt(reservation, usage, cost_usd=cost, cost_final=final, expected_revision=kept["revision"])
    assert stored["cost_usd"] == 0.25 and stored["model_response"] == kept["model_response"]
    settled, = reader_context.list_items(root, query='failed')['items']
    assert settled['id'] == reservation.attempt_id and 'Failed · Ledger settled' in settled['subtitle']


def test_claudexor_duration_spans_create_through_result_read(setup, monkeypatch):
    from ouroboros import _usage_response

    root, gateway, client = setup
    now = 10.0

    def advance(seconds, call):
        def wrapped(*args, **kwargs):
            nonlocal now
            now += seconds
            return call(*args, **kwargs)
        return wrapped

    with monkeypatch.context() as patch:
        patch.setattr(llm_claudexor, "time", SimpleNamespace(monotonic=lambda: now))
        patch.setattr(_usage_response, "time", SimpleNamespace(monotonic=lambda: 900.0))
        credit = llm_claudexor.claudexor_credit_dispatch
        patch.setattr(credit, "admit_raw_create", advance(7, credit.admit_raw_create))
        patch.setattr(gateway, "create_model_operation", advance(0.125, gateway.create_model_operation))
        patch.setattr(gateway, "get_model_result", advance(0.375, gateway.get_model_result))
        invocation = llm_claudexor._ModelInvocation
        patch.setattr(invocation, "retain", advance(23, invocation.retain))
        message, _ = client.chat([], MODEL)

    assert now == 40.5 and message["content"] == result()["message"]["content"]
    row, = ledger_rows(root)
    assert row["model_response"] == {"outcome": "accepted"}
    assert row["duration_ms"] == 500
    for stats in (_inspect(root, monkeypatch, route=MODEL), observe_route(root, monkeypatch, MODEL)):
        assert (stats["accepted_calls"], stats["duration_samples"], stats["ttft_samples"]) == (1, 1, 0)
        assert stats["duration_ms_p50"] == stats["duration_ms_p90"] == 500.0


def test_route_reports_do_not_consult_archives_for_legacy_attempts(setup, monkeypatch):
    from ouroboros import observability
    from ouroboros import usage_accounting as ua

    root, _, _ = setup
    for state in ("failed", "succeeded", None):
        attempt = ua.reserve_attempt(ua.AttemptRequest(model=MODEL, provider="claudexor", drive_root=root))
        ua.mark_dispatched(attempt)
        ua.settle_attempt(attempt, {"response_provider": "test", "duration_ms": 999}, cost_usd=0.125)
        if state:
            observability.write_call_manifest(root, task_id="task-one", call_id=f"{attempt.attempt_id}_model_response",
                manifest={"call_type": "llm_claudexor_response", "invocation_id": attempt.attempt_id,
                          "operation_id": "op", "dispatch_state": "response_received", "operation_state": state})
    before = ledger_rows(root)

    def unexpected(*_args, **_kwargs):
        pytest.fail("route reports must not resolve or read archived calls")

    monkeypatch.setattr("ouroboros.source_retention.retained_task_roots", unexpected)
    monkeypatch.setattr(observability, "call_manifest_path", unexpected)
    monkeypatch.setattr(observability, "read_call_manifest", unexpected)
    monkeypatch.setattr(observability, "read_call_payload", unexpected)
    for seen in (_inspect(root, monkeypatch, route=MODEL), observe_route(root, monkeypatch, MODEL)):
        assert seen["by_upstream"][0]["provider"] == "test"
        for stats in (seen, *seen["by_upstream"]):
            assert stats["calls"] == stats["settled_calls"] == stats["priced_calls"] == 3
            assert stats["cost"] == 0.375
            assert (stats["accepted_calls"], stats["failed_calls"], stats["unresolved_calls"]) == (0, 0, 3)
            assert stats["duration_samples"] == 0
            assert "unresolved_engine_success_calls" not in stats
    assert before == ledger_rows(root)


def test_parse_retry_after_rejects_signed_negatives_and_parses_seconds_and_http_date():
    now = 1_800_000_000.0
    assert fc.parse_retry_after_header({"Retry-After": "-5"}, now_ts=now) is None
    assert fc.parse_retry_after_header({"Retry-After": "-364"}, now_ts=now) is None
    assert fc.parse_retry_after_header({"Retry-After": "0"}, now_ts=now) == 0.0
    assert fc.parse_retry_after_header({"Retry-After": "364"}, now_ts=now) == 364.0
    assert fc.parse_retry_after_header({"retry-after-ms": "15000"}, now_ts=now) == 15.0
    future_http = email.utils.formatdate(now + 90.0, usegmt=True)
    parsed = fc.parse_retry_after_header({"Retry-After": future_http}, now_ts=now)
    assert parsed is not None and 88.0 <= parsed <= 92.0
    past_http = email.utils.formatdate(now - 30.0, usegmt=True)
    assert fc.parse_retry_after_header({"Retry-After": past_http}, now_ts=now) == 0.0


def test_extract_retry_after_across_non_claudexor_providers():
    class _FakeResp:
        def __init__(self, headers):
            self.headers = headers

    class _FakeExc(Exception):
        def __init__(self, headers, status_code=429, body=None):
            super().__init__("rate limited")
            self.response = _FakeResp(headers)
            self.status_code = status_code
            self.body = body

    assert fc.extract_retry_after_sec(_FakeExc({"Retry-After": "42"})) == 42.0
    assert fc.extract_retry_after_sec(_FakeExc({"retry-after-ms": "15000"})) == 15.0
    assert fc.extract_retry_after_sec(_FakeExc({"Retry-After": "-10"})) is None

    # OpenRouter in-flight 402 is retryable and keeps Retry-After; real credit exhaustion 402 stays permanent.
    in_flight = _FakeExc(
        {"Retry-After": "12"},
        status_code=402,
        body={"error": {"code": 402, "message": "in-flight hold", "metadata": {"limit_source": "openrouter_in_flight_budget"}}},
    )
    in_flight_cls = loop_llm_call.classify_llm_exception(in_flight)
    assert in_flight_cls.kind == "provider_transient" and in_flight_cls.retry_same_request is True
    assert in_flight_cls.retry_after_sec == 12.0

    credit_exhausted = _FakeExc(
        {"Retry-After": "12"},
        status_code=402,
        body={"error": {"code": 402, "message": "Insufficient credits"}},
    )
    credit_cls = loop_llm_call.classify_llm_exception(credit_exhausted)
    assert credit_cls.kind == "quota_exhausted" and credit_cls.retry_same_request is False


def test_bound_auto_overload_rotates_on_clean_sibling_and_never_snaps_back_on_attempt_3(monkeypatch):
    target = {"source": "codex", "resolved_model": "gpt-6.2-astra", "usage_model": "claudexor::codex=gpt-6.2-astra"}
    params = {"cache_affinity": "task-800k"}
    messages = [{
        "role": "assistant",
        "content": "prior",
        "nativeContinuation": {
            "format": "codex.responses.v1",
            "route": {"source": "codex", "model": "gpt-6.2-astra", "credentialProfileId": "acct-1", "accountFingerprint": "fp-1"},
        },
    }]
    monkeypatch.setattr(model_slots, "model_role_option", lambda *_a, **_kw: "")
    llm_substitution.clear_avoided_profiles(target, params)

    # Before failure: bound Auto prefers acct-1.
    acct, _ = llm_substitution.send_account(target, messages, params, plan=None, consume=False)
    assert acct == {"mode": "auto", "preferredProfileId": "acct-1"}

    # Attempt 1 fails on acct-1 with overload + clean sibling available + route.model omitted (fallback to requestedModel!).
    with llm_substitution.avoid_profiles_scope():
        err1 = llm_claudexor.ClaudexorModelError(
            {
                "code": "provider_failed",
                "message": "Server overloaded",
                "retryable": True,
                "context": {
                    "requestedModel": "gpt-6.2-astra",
                    "failure": {"cause": "overload", "retryAfterMs": 120_000, "otherCleanAccountsAvailable": True},
                },
            },
            route={"source": "codex", "credentialProfileId": "acct-1"},
        )
        llm_substitution.remember_failed_profile(target, params, err1)
        acct2, _ = llm_substitution.send_account(target, messages, params, plan=None, consume=True)
        assert acct2 == {"mode": "auto"}

        # Attempt 2 fails on acct-2 with clean sibling -> Attempt 3 MUST NOT snap back to acct-1!
        err2 = llm_claudexor.ClaudexorModelError(
            {
                "code": "provider_failed",
                "message": "Server overloaded",
                "retryable": True,
                "context": {
                    "requestedModel": "gpt-6.2-astra",
                    "failure": {"cause": "overload", "retryAfterMs": 120_000, "otherCleanAccountsAvailable": True},
                },
            },
            route={"source": "codex", "model": "gpt-6.2-astra", "credentialProfileId": "acct-2"},
        )
        llm_substitution.remember_failed_profile(target, params, err2)
        acct3, _ = llm_substitution.send_account(target, messages, params, plan=None, consume=True)
        assert acct3 == {"mode": "auto"}

        # Successful completion clears round-scoped avoidance so future turns can stay warm.
        llm_substitution.clear_avoided_profiles(target, params)
        acct_after, _ = llm_substitution.send_account(target, messages, params, plan=None, consume=False)
        assert acct_after == {"mode": "auto", "preferredProfileId": "acct-1"}


def test_bound_auto_overload_keeps_warm_account_when_no_clean_sibling_exists(monkeypatch):
    target = {"source": "codex", "resolved_model": "gpt-6.2-astra", "usage_model": "claudexor::codex=gpt-6.2-astra"}
    params = {"cache_affinity": "task-sole-account"}
    messages = [{
        "role": "assistant",
        "content": "prior",
        "nativeContinuation": {
            "format": "codex.responses.v1",
            "route": {"source": "codex", "model": "gpt-6.2-astra", "credentialProfileId": "acct-1", "accountFingerprint": "fp-1"},
        },
    }]
    monkeypatch.setattr(model_slots, "model_role_option", lambda *_a, **_kw: "")
    llm_substitution.clear_avoided_profiles(target, params)

    sole_err = llm_claudexor.ClaudexorModelError(
        {
            "code": "provider_failed",
            "message": "Server overloaded",
            "retryable": True,
            "context": {
                "requestedModel": "gpt-6.2-astra",
                "failure": {"cause": "overload", "retryAfterMs": 364_000, "otherCleanAccountsAvailable": False},
            },
        },
        route={"source": "codex", "model": "gpt-6.2-astra", "credentialProfileId": "acct-1"},
    )
    llm_substitution.remember_failed_profile(target, params, sole_err)
    acct, _ = llm_substitution.send_account(target, messages, params, plan=None, consume=False)
    assert acct == {"mode": "auto", "preferredProfileId": "acct-1"}


def test_inline_retry_backoff_and_sole_account_364s_zero_early_redials():
    # Clean sibling -> immediate 0.0s re-ask.
    usage_sibling = {"_last_llm_retry_after_sec": 120.0, "_last_llm_other_clean_accounts": True}
    assert fc.decide_inline_retry_backoff(
        attempt=0, round_id="r1", max_retries=1, transient_budget=3, is_transient=True,
        timed_out=False, error_kind="provider_transient", accumulated_usage=usage_sibling,
        transient_cap_sec=60.0, subscription_window_kind="subscription_window_exhausted",
    ) == (0.0, 3)

    # Blind transient floor uses bounded +-25% jitter; generic non-transient stays capped at max_retries.
    usage_mono = {}
    b0, budget0 = fc.decide_inline_retry_backoff(
        attempt=0, round_id="r2", max_retries=1, transient_budget=3, is_transient=True,
        timed_out=False, error_kind="provider_transient", accumulated_usage=usage_mono,
        transient_cap_sec=60.0, subscription_window_kind="subscription_window_exhausted",
    )
    assert budget0 == 3 and b0 is not None and 3.0 <= b0 <= 5.0
    b1, budget1 = fc.decide_inline_retry_backoff(
        attempt=0, round_id="r2", max_retries=3, transient_budget=6, is_transient=False,
        timed_out=False, error_kind="provider_error", accumulated_usage=usage_mono,
        transient_cap_sec=60.0, subscription_window_kind="subscription_window_exhausted",
    )
    assert budget1 == 3 and b1 is not None and 3.0 <= b1 <= 5.0

    # Sole account with 364s Retry-After -> exits inline wall immediately (None) for TransportWaitEpisode.
    usage_sole = {"_last_llm_retry_after_sec": 364.0, "_last_llm_other_clean_accounts": False}
    assert fc.decide_inline_retry_backoff(
        attempt=0, round_id="r3", max_retries=1, transient_budget=3, is_transient=True,
        timed_out=False, error_kind="provider_transient", accumulated_usage=usage_sole,
        transient_cap_sec=60.0, subscription_window_kind="subscription_window_exhausted",
    ) == (None, 3)

    # TransportWaitEpisode paces 364s in interruptible 120s slices with ZERO early redials.
    now = [1000.0]
    sleeps = []
    episode = loop_transport.TransportWaitEpisode(
        wait_cause="provider_transient",
        started_monotonic=now[0],
        vendor_retry_after_until=now[0] + 364.0,
    )
    orig_monotonic = fc.time.monotonic
    fc.time.monotonic = lambda: now[0]
    try:
        res = fc.wait_until_vendor_retry_after(
            episode,
            note_interval=120.0,
            remaining_fn=lambda: 3600.0,
            sleep_fn=lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s), False)[2],
            on_slice=lambda _s, _r: None,
            on_end=lambda _d: False,
        )
    finally:
        fc.time.monotonic = orig_monotonic
    assert res is True
    assert sleeps == [120.0, 120.0, 120.0, 4.0]
    assert episode.redials == 1 and episode.vendor_retry_after_until is None


def test_fallback_cooldown_is_deleted_and_settings_retired():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("ouroboros.fallback_cooldown")
    assert "OUROBOROS_FALLBACK_COOLDOWN_ENABLED" in RETIRED_SETTING_KEYS
    assert "OUROBOROS_FALLBACK_COOLDOWN_SEC" in RETIRED_SETTING_KEYS
    assert "OUROBOROS_FALLBACK_COOLDOWN_ENABLED" not in SETTINGS_DEFAULTS
    assert "OUROBOROS_FALLBACK_COOLDOWN_SEC" not in SETTINGS_DEFAULTS
    assert SETTINGS_DEFAULTS["OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL"] == 1


def test_safety_transport_auto_exempt_binding_keyed_retry_after_and_overload_fast_retry(monkeypatch):
    monkeypatch.setattr(safety, "_SAFETY_STORM_UNTIL", 0.0)
    monkeypatch.setattr(safety, "_LAST_MARKED_STORM_UNTIL", 0.0)
    safety._PRIMARY_STORMS.clear()
    safety._CHAIN_STORMS.clear()

    # Claudexor Auto pool never arms primary or chain storm latches.
    auto_binding = ("claudexor::codex=gpt-6.2-sol", False, "")
    err_auto = safety._SafetyRateLimited("429", attempts=2, retry_after_sec=45.0)
    safety._mark_storm(err_auto, auto_binding, own=True, fail_open=False)
    assert safety._SAFETY_STORM_UNTIL == 0.0
    assert auto_binding not in safety._PRIMARY_STORMS
    assert safety._primary_storm_until(auto_binding) == 0.0

    # Non-Auto primary bindings are isolated by binding key and honor vendor Retry-After.
    binding_a = ("openai/gpt-5.2", False, "")
    binding_b = ("anthropic/claude-sonnet-4", False, "")
    t0 = time.time()
    safety._mark_storm(safety._SafetyRateLimited("429", attempts=2, retry_after_sec=75.0), binding_a, own=True, fail_open=False)
    assert t0 + 70.0 <= safety._primary_storm_until(binding_a) <= t0 + 80.0
    assert safety._primary_storm_until(binding_b) == 0.0

    # Overload fast sibling retry triggers ONLY on Auto bindings when clean sibling is not explicitly False.
    ov_sibling = llm_claudexor.ClaudexorModelError(
        {"code": "provider_failed", "message": "Overloaded", "retryable": True,
         "context": {"failure": {"cause": "overload", "otherCleanAccountsAvailable": True}}},
    )
    ov_sole = llm_claudexor.ClaudexorModelError(
        {"code": "provider_failed", "message": "Overloaded", "retryable": True,
         "context": {"failure": {"cause": "overload", "otherCleanAccountsAvailable": False}}},
    )
    assert fc.safety_overload_fast_retry(ov_sibling, binding=auto_binding) is True
    assert fc.safety_overload_fast_retry(ov_sole, binding=auto_binding) is False


def test_routing_evidence_observations_fallback_and_route_facts_enrichment():
    from ouroboros.gateways.claudexor_routing import read_capability_marks, read_routing_observations

    class _ModernGateway:
        def operations(self):
            return [{
                "method": "GET",
                "path": "/v2/accounts/routing-evidence",
                "parameters": [
                    {"name": "includeCapabilities", "location": "query", "enum": ["true"]},
                    {"name": "includeObservations", "location": "query", "enum": ["true"]},
                ],
            }]

        def _request(self, method, path):
            assert method == "GET"
            return {
                "capabilities": [],
                "overloads": [{"profileId": "p1", "cause": "overload", "expiresAt": "2026-12-11T02:00:00Z"}],
                "duplicateIdentities": [{"accountFingerprint": "fp1", "profileIds": ["p1", "p2"]}],
            }

    class _LegacyGateway:
        def operations(self):
            return [{
                "method": "GET",
                "path": "/v2/accounts/routing-evidence",
                "parameters": [{"name": "includeCapabilities", "location": "query", "enum": ["true"]}],
            }]

        def _request(self, method, path):
            if "includeObservations" in path:
                err = RuntimeError("400 unknown query param")
                err.status_code = 400
                raise err
            return {"capabilities": [{"profileId": "p1"}]}

    modern = read_capability_marks(_ModernGateway(), include_observations=True)
    assert len(modern["overloads"]) == 1 and len(modern["duplicateIdentities"]) == 1
    obs = read_routing_observations(_ModernGateway())
    assert obs is not None and len(obs["overloads"]) == 1 and len(obs["duplicate_identities"]) == 1
    assert read_routing_observations(_LegacyGateway()) is None
    assert read_capability_marks(_LegacyGateway(), include_observations=True) == {"capabilities": [{"profileId": "p1"}]}

    ctx = SimpleNamespace(
        primary_route={"model": "claudexor::codex=gpt-6.2-astra", "use_local": False, "role": "main"},
        task_metadata={},
    )
    facts = route_facts_text(
        ctx,
        model="openai/gpt-6.1-terra",
        use_local=False,
        role="fallback:0",
        failed_model="claudexor::codex=gpt-6.2-astra",
        failure={
            "model": "claudexor::codex=gpt-6.2-astra",
            "failure_code": "provider_transient",
            "ts": "2026-12-11T01:00:00Z",
            "retry_after_sec": 364.0,
            "other_clean_accounts_available": False,
        },
        waiter=None,
        usage={"cost": 0.42},
        round_idx=1,
        answered=True,
    )
    assert "vendor Retry-After until " in facts
    assert "no clean sibling account reported" in facts
    assert "$0.4200" not in facts  # [ROUTE FACTS] never borrows task-wide total cost


def test_wave1_regressions_opaque_fail_closed_round_scope_multi_key_and_unknown_guard(monkeypatch):
    from ouroboros import llm_messages

    # 1. Opaque-only assistant turn fails closed on native reset (Astra #2 / approved 1A).
    opaque_payload = {
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "nativeContinuation": {
                    "format": "codex.responses.v1",
                    "route": {"source": "codex", "model": "m", "credentialProfileId": "acct-1", "accountFingerprint": "fp-1"},
                },
            },
        ],
    }
    sibling_route = {"source": "codex", "model": "m", "credentialProfileId": "acct-2", "accountFingerprint": "fp-2"}
    assert llm_messages.reset_native_payload(opaque_payload, sibling_route, source="codex", model="m") is None

    # Canonical text/tool assistant turn still resets cleanly.
    canonical_payload = {
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "prior answer",
                "nativeContinuation": {
                    "format": "codex.responses.v1",
                    "route": {"source": "codex", "model": "m", "credentialProfileId": "acct-1", "accountFingerprint": "fp-1"},
                },
            },
        ],
    }
    res = llm_messages.reset_native_payload(canonical_payload, sibling_route, source="codex", model="m")
    assert res is not None and "nativeContinuation" not in res[0]["messages"][1]

    # 2. Multi-key round-scoped avoidance: fallback failure never wipes primary's avoided accounts,
    #    and exiting the round scope clears everything (Neon #1, Astra #6, Opus #H1).
    primary = {"source": "codex", "resolved_model": "gpt-6.2-astra", "usage_model": "claudexor::codex=gpt-6.2-astra"}
    fallback = {"source": "codex", "resolved_model": "gpt-6.2-sol", "usage_model": "claudexor::codex=gpt-6.2-sol"}
    p_params = {"cache_affinity": "shared-key"}
    f_params = {"cache_affinity": "shared-key-fb"}
    p_msgs = [{"role": "assistant", "content": "ok", "nativeContinuation": {
        "format": "codex.responses.v1",
        "route": {"source": "codex", "model": "gpt-6.2-astra", "credentialProfileId": "acct-1", "accountFingerprint": "fp-1"},
    }}]
    monkeypatch.setattr(model_slots, "model_role_option", lambda *_a, **_kw: "")
    with llm_substitution.avoid_profiles_scope():
        err_p = llm_claudexor.ClaudexorModelError(
            {"code": "provider_failed", "message": "Overloaded", "retryable": True,
             "context": {"requestedModel": "gpt-6.2-astra", "failure": {"cause": "overload", "otherCleanAccountsAvailable": True}}},
            route={"source": "codex", "model": "other-served", "credentialProfileId": "acct-1"},
        )
        err_f = llm_claudexor.ClaudexorModelError(
            {"code": "provider_failed", "message": "Overloaded", "retryable": True,
             "context": {"requestedModel": "gpt-6.2-sol", "failure": {"cause": "overload", "otherCleanAccountsAvailable": True}}},
            route={"source": "codex", "model": "gpt-6.2-sol", "credentialProfileId": "acct-fb"},
        )
        llm_substitution.remember_failed_profile(primary, p_params, err_p)
        llm_substitution.remember_failed_profile(fallback, f_params, err_f)
        acct_p, _ = llm_substitution.send_account(primary, p_msgs, p_params, plan=None, consume=True)
        assert acct_p == {"mode": "auto"}
    # Outside round scope: automatically cleared!
    acct_after, _ = llm_substitution.send_account(primary, p_msgs, p_params, plan=None, consume=False)
    assert acct_after == {"mode": "auto", "preferredProfileId": "acct-1"}

    # 3. Unknown-outcome errors never leak untrusted problem.context.failure (Neon #7).
    unk = llm_claudexor.ClaudexorModelError(
        {"code": "provider_failed", "message": "Lost", "retryable": True,
         "context": {"failure": {"cause": "overload", "retryAfterMs": 90_000, "otherCleanAccountsAvailable": False}}},
        unknown=True,
    )
    assert fc.claudexor_failure_fact(unk) == {}
    assert fc.extract_retry_after_sec(unk) is None
    assert fc.claudexor_other_clean_accounts(unk) is None

    # 4. Malformed cause / 400-digit retryAfterMs never raise host exceptions (Astra #22).
    bad = llm_claudexor.ClaudexorModelError(
        {"code": "provider_failed", "message": "Bad", "retryable": True,
         "context": {"httpStatus": 503, "failure": {"cause": ["bad"], "retryAfterMs": 10 ** 400}}},
    )
    assert bad.failure_cause == "" and bad.retry_after_sec is None
    huge = llm_claudexor.ClaudexorModelError(
        {"code": "provider_failed", "message": "Huge", "retryable": True,
         "context": {"httpStatus": 503, "failure": {"cause": "overload", "retryAfterMs": 10 ** 400}}},
    )
    assert huge.failure_cause == "overload" and huge.retry_after_sec == fc._MAX_RETRY_AFTER_SEC


def test_wave1_context_overflow_basis_fallback_attribution_and_overload_incidents():
    from ouroboros import primary_route_observation as pro, task_finalization as tf

    # 1. Claudexor 6.7.0 context_overflow preserves basis='typed' (Neon #3, Astra #14).
    cases = _load_fixture_cases()
    overflow_err = llm_claudexor.ClaudexorModelError(cases["http_400_context_length_exceeded"]["problem"])
    found = loop_llm_call.classify_llm_exception(overflow_err)
    assert found.kind == "context_overflow" and found.basis == "typed"

    # 2. Failed fallback's Retry-After NEVER hijacks a permanently refused primary (Astra #1, Neon #4, Opus #M2).
    ctx = SimpleNamespace(exact_model_route=False, route_wait_on_primary=False)
    usage_mismatch = {
        "_acting_route_failure": {"model": "primary-a", "failure_code": "bad_request"},
        "_last_llm_failure": {"model": "fallback-b", "failure_code": "provider_transient", "retry_after_sec": 120.0},
    }
    assert fc.vendor_retry_after_wait(ctx, "provider_transient", usage_mismatch, active_model="primary-a") is None

    # 3. Exact-route / inline Presence short sole-account Retry-After retries inline instead of 0 retries (Astra #9, Neon #4).
    usage_short = {"_last_llm_retry_after_sec": 5.0, "_last_llm_other_clean_accounts": False}
    assert fc.decide_inline_retry_backoff(
        attempt=0, round_id="r-exact", max_retries=3, transient_budget=3, is_transient=True,
        timed_out=False, error_kind="provider_transient", accumulated_usage=usage_short,
        transient_cap_sec=60.0, subscription_window_kind="subscription_window_exhausted",
        can_episode_wait=False,
    ) == (5.0, 3)

    # 4. Explicit Retry-After: 0 returns 0.0 (not blind jittered backoff) (Astra #23).
    usage_zero = {"_last_llm_retry_after_sec": 0.0}
    assert fc.decide_inline_retry_backoff(
        attempt=0, round_id="r-zero", max_retries=3, transient_budget=3, is_transient=True,
        timed_out=False, error_kind="provider_transient", accumulated_usage=usage_zero,
        transient_cap_sec=60.0, subscription_window_kind="subscription_window_exhausted",
    ) == (0.0, 3)

    # 5. All overload wire codes normalize to server_is_overloaded -> provider_overloaded incident (Neon #6, Astra #17).
    for code in ("server_is_overloaded", "server_overloaded", "overloaded_error", "service_unavailable_error", "overload"):
        row = {"failure_code": "provider_transient", "provider_code": code, "status_code": 503,
               "round": 1, "round_id": "exec-1:round:1", "attempt_end_known": True, "attempt_custody_state": "settled"}
        assert loop_transport.server_refusal_cause(row) == "server_is_overloaded"
        assert pro.terminal_display_cause({"execution_id": "exec-1", "_last_llm_failure": row}, 1) == "server_is_overloaded"
        assert tf._provider_incident("server_is_overloaded")[0] == "provider_overloaded"


def test_wave2_vendor_wait_positive_paths_ollama_retry_after_non_mutating_reset_and_safety_ra_gt_15(monkeypatch, tmp_path):
    from ouroboros import llm_messages
    from ouroboros.llm_ollama_wire import OllamaRouteUnsettledError

    # 1. Positive vendor_retry_after_wait + reconcile_transport_wait (proves NETWORK_WAIT_BACKOFF_MAX_SEC import works!).
    now_ep = time.time()
    ctx = SimpleNamespace(exact_model_route=False, route_wait_on_primary=False, _accumulated_usage={
        "_acting_route_failure": {
            "model": "claudexor::codex=gpt-6.2-astra",
            "failure_code": "provider_transient",
            "retry_after_sec": 364.0,
            "retry_after_until_ts": now_ep + 364.0,
            "other_clean_accounts_available": False,
        },
        "_last_llm_failure": {
            "model": "openai/fallback",
            "failure_code": "bad_request",
        },
    })
    wait_sec = fc.vendor_retry_after_wait(ctx, "bad_request", ctx._accumulated_usage, active_model="claudexor::codex=gpt-6.2-astra")
    assert wait_sec is not None and 360.0 <= wait_sec <= 365.0
    notes = []
    ep = loop_transport.reconcile_transport_wait(
        None, ctx, msg_present=False, error_kind="bad_request",
        drive_logs=tmp_path, task_id="t-vwait", model="claudexor::codex=gpt-6.2-astra",
        emit_progress=lambda txt, **_kw: notes.append(txt),
    )
    assert ep is not None and ep.wait_cause == "provider_transient" and ep.vendor_paced is True and ep.vendor_retry_after_until is not None

    # Delayed fallback after 90s Retry-After (only 50s remaining) keeps vendor wait eligibility; short 10s non-sole returns None.
    usage_delayed = {
        "_acting_route_failure": {
            "model": "openai/m", "failure_code": "provider_transient",
            "retry_after_sec": 90.0, "retry_after_until_ts": now_ep + 50.0,
        },
    }
    rem = fc.vendor_retry_after_wait(ctx, "provider_transient", usage_delayed, active_model="openai/m")
    assert rem is not None and 48.0 <= rem <= 51.0
    usage_short_direct = {
        "_acting_route_failure": {
            "model": "openai/m", "failure_code": "provider_transient",
            "retry_after_sec": 10.0, "retry_after_until_ts": now_ep + 10.0,
        },
    }
    assert fc.vendor_retry_after_wait(ctx, "provider_transient", usage_short_direct, active_model="openai/m") is None

    # Declared primary wait on permanently refused primary 400 -> fallback 503 NEVER opens a wait episode for primary!
    ctx_decl = SimpleNamespace(exact_model_route=False, route_wait_on_primary=True, _accumulated_usage={
        "_acting_route_failure": {"model": "primary-a", "failure_code": "bad_request"},
        "_last_llm_failure": {"model": "fallback-b", "failure_code": "provider_transient", "retry_after_sec": 120.0},
    })
    assert loop_transport.reconcile_transport_wait(
        None, ctx_decl, msg_present=False, error_kind="provider_transient",
        drive_logs=tmp_path, task_id="t-decl", model="primary-a", emit_progress=lambda *_a, **_kw: None,
    ) is None

    # 2. Ollama metadata 503 Retry-After survives classify_llm_exception (Neon #6, Astra #9).
    oerr = OllamaRouteUnsettledError("HTTP 503")
    oerr.status_code = 503
    oerr.retry_after_sec = 45.0
    ocls = loop_llm_call.classify_llm_exception(oerr)
    assert ocls.kind == "provider_transient" and ocls.retry_same_request is True and ocls.retry_after_sec == 45.0

    # 3. Non-mutating fail-closed on multi-message opaque reset + empty text block rejection + refusal acceptance (Neon #5).
    nc1 = {"format": "codex.responses.v1", "route": {"source": "codex", "model": "m", "credentialProfileId": "a1", "accountFingerprint": "fp1"}}
    msgs = [
        {"role": "assistant", "content": "good", "nativeContinuation": nc1},
        {"role": "assistant", "content": [{"type": "text", "text": ""}], "nativeContinuation": nc1},
    ]
    out_msgs, changed = llm_messages.drop_source_native_messages(msgs, source="codex")
    assert changed is None and "nativeContinuation" in out_msgs[0] and "nativeContinuation" in out_msgs[1]
    refusal_msg = [{"role": "assistant", "content": "", "refusal": "declined", "nativeContinuation": nc1}]
    out_ref, changed_ref = llm_messages.drop_source_native_messages(refusal_msg, source="codex")
    assert changed_ref is not None and "nativeContinuation" not in out_ref[0]

    # 4. Safety 429 with Retry-After > 15s and NO deadline arms non-Auto storm latch AND logs honest vendor action (ALL 3 SEATS).
    class _RL60(Exception):
        def __init__(self):
            super().__init__("rate limited")
            self.status_code = 429
            self.headers = {"Retry-After": "60"}

    monkeypatch.setattr(safety, "_SAFETY_STORM_UNTIL", 0.0)
    monkeypatch.setattr(safety, "_LAST_MARKED_STORM_UNTIL", 0.0)
    monkeypatch.setattr(safety, "_PRIMARY_STORMS", {})
    monkeypatch.setattr(safety, "_safety_deadline_epoch", lambda _ctx: None)
    monkeypatch.setattr("ouroboros.llm_observability.chat_observed", lambda *_a, **_kw: (_ for _ in ()).throw(_RL60()))
    events_seen = []
    monkeypatch.setattr(safety, "_emit_durable_safety_event", lambda _ctx, ev: events_seen.append(ev))
    b_non_auto = ("openai/gpt-5.2", False, "")
    with pytest.raises(safety._SafetyRateLimited) as rle:
        safety._safety_model_call(
            client=SimpleNamespace(), ctx=SimpleNamespace(drive_root=tmp_path, task_id="t-rl60"),
            tool_name="run_shell", light_model="openai/gpt-5.2", use_local=False,
            call_type="safety_supervisor", user_prompt="check", on_usage=lambda _u: None, account="",
        )
    assert rle.value.attempts == 1 and rle.value.retry_after_skipped is True
    safety._mark_storm(rle.value, b_non_auto, own=True, fail_open=False)
    assert safety._primary_storm_until(b_non_auto) > time.time() + 50.0
    safety._unanswered(SimpleNamespace(drive_root=tmp_path, task_id="t-rl60"), "run_shell", rle.value, fail_open=False)
    assert events_seen[-1]["action"] == "blocked_unchecked_vendor_retry_after"


def test_wave3_own_reply_restores_primary_binding_first_wait_copy_pending_unknown_and_round_sync(monkeypatch, tmp_path):
    # 1. Safety: own_reply (empty provider_error body) + fallback Codex cyber_policy restores routes[0]
    #    so safety_supervisor_repair targets routes[0], NEVER re-sending to the denying Codex route!
    denial = llm_claudexor.ClaudexorModelError(
        {"code": "provider_content_refused", "message": "Declined", "retryable": False,
         "context": {"vendorCode": "cyber_policy", "failure": {"cause": "content_refusal"}}},
    )
    denial.content_policy_denial = True
    seen_calls = []
    monkeypatch.setattr(safety, "_safety_routes", lambda *_a, **_kw: [
        ("openai/primary", False, "safety", ("openai/primary", False, "")),
        ("claudexor::codex=gpt-6.2-sol", False, "fallback:0", ("claudexor::codex=gpt-6.2-sol", False, "")),
    ])
    def fake_safety_call(**kw):
        seen_calls.append((kw["call_type"], kw["light_model"], kw["model_role"], kw["latch"]))
        if kw["call_type"] == "safety_supervisor" and kw["light_model"] == "openai/primary":
            return {"content": ""}, {"provider_error": {"kind": "provider_error", "code": 500, "message": "empty"}}
        if kw["call_type"] == "safety_supervisor" and kw["light_model"] == "claudexor::codex=gpt-6.2-sol":
            raise denial
        return {"content": '{"status":"SAFE","reason":"repaired"}'}, {}
    monkeypatch.setattr(safety, "_resolve_safety_routing", lambda _sel=None: (False, False, None))
    monkeypatch.setattr(safety, "_get_safety_prompt", lambda: "sys")
    monkeypatch.setattr(safety, "LLMClient", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(safety, "_safety_model_call", fake_safety_call)
    monkeypatch.setattr(safety, "_emit_durable_safety_event", lambda *_a, **_kw: None)
    ok, _msg = safety._run_llm_check(
        "run_shell", {"cmd": "echo hi"}, [{"role": "user", "content": "hi"}],
        SimpleNamespace(drive_root=tmp_path, task_id="t-own-reply", task_metadata={"work_kind": "owner"}),
    )
    assert ok is True
    assert seen_calls == [
        ("safety_supervisor", "openai/primary", "safety", True),
        ("safety_supervisor", "claudexor::codex=gpt-6.2-sol", "fallback:0", False),
        ("safety_supervisor_repair", "openai/primary", "safety", True),
    ]

    # 2. First-wait vendor-paced episode stamps _transport_wait_vendor_paced immediately -> honest terminal text.
    now_ep = time.time()
    usage_v = {
        "_acting_route_failure": {
            "model": "claudexor::codex=gpt-6.2-astra",
            "failure_code": "provider_transient",
            "retry_after_sec": 364.0,
            "retry_after_until_ts": now_ep + 364.0,
            "other_clean_accounts_available": False,
        },
    }
    ctx_v = SimpleNamespace(exact_model_route=False, route_wait_on_primary=False, _accumulated_usage=usage_v)
    ep = loop_transport.reconcile_transport_wait(
        None, ctx_v, msg_present=False, error_kind="provider_transient",
        drive_logs=tmp_path, task_id="t-v1", model="claudexor::codex=gpt-6.2-astra",
        emit_progress=lambda *_a, **_kw: None,
    )
    assert ep is not None and ep.vendor_paced is True and usage_v["_transport_wait_vendor_paced"] is True
    term_text = loop_transport._provider_terminal_text(
        usage_v, failure=usage_v["_acting_route_failure"], unknown=False,
        is_context_overflow=False, is_transport_wait=True, waited_sec=300.0,
        is_deadline_exhausted=False, wait_cause="provider_transient",
    )
    assert "until its Retry-After wait ended" in term_text and "selected wait" not in term_text

    # 3. Pending unknown outcome custody outranks primary vendor_wait (Astra #4).
    usage_unk = {
        "_acting_route_failure": {
            "model": "primary-a", "failure_code": "provider_transient",
            "retry_after_sec": 90.0, "retry_after_until_ts": now_ep + 90.0,
        },
        "_pending_transport_outcome": {"attempt_id": "att-1", "outcome": "unknown"},
    }
    ctx_unk = SimpleNamespace(exact_model_route=False, route_wait_on_primary=False, _accumulated_usage=usage_unk)
    ep_unk = loop_transport.reconcile_transport_wait(
        None, ctx_unk, msg_present=False, error_kind="provider_outcome_unknown",
        drive_logs=tmp_path, task_id="t-unk", model="primary-a",
        emit_progress=lambda *_a, **_kw: None,
    )
    assert ep_unk is None or ep_unk.wait_cause == "provider_outcome_unknown"

    # 4. @avoid_profiles_scoped + sync_round_avoid_profiles preserves exclusions across same round and clears on new round.
    target = {"source": "codex", "resolved_model": "gpt-6.2-astra", "usage_model": "claudexor::codex=gpt-6.2-astra"}
    params = {"cache_affinity": "round-sync-key"}
    err = llm_claudexor.ClaudexorModelError(
        {"code": "provider_failed", "message": "Overloaded", "retryable": True,
         "context": {"requestedModel": "gpt-6.2-astra", "failure": {"cause": "overload", "otherCleanAccountsAvailable": True}}},
        route={"source": "codex", "model": "gpt-6.2-astra", "credentialProfileId": "acct-1"},
    )
    @fc.avoid_profiles_scoped
    def _run_rounds():
        fc.sync_round_avoid_profiles("exec-1:round:1")
        llm_substitution.remember_failed_profile(target, params, err)
        fc.sync_round_avoid_profiles("exec-1:round:1")
        assert "acct-1" in llm_substitution.avoided_account_profiles(target, params, consume=False)
        fc.sync_round_avoid_profiles("exec-1:round:2")
        assert "acct-1" not in llm_substitution.avoided_account_profiles(target, params, consume=False)
    _run_rounds()
    assert fc._AVOID_PROFILES.get() is None


def test_wave1_safety_overload_deadline_and_fallback_cyber_policy_preserves_local_fail_open(monkeypatch, tmp_path):
    # 1. Safety overload + expired deadline re-raises the overload (never fake _SafetyRateLimited(attempts=0)) (Neon #2, Astra #24, Opus #M4).
    ov = llm_claudexor.ClaudexorModelError(
        {"code": "provider_failed", "message": "Overloaded", "retryable": True,
         "context": {"failure": {"cause": "overload", "otherCleanAccountsAvailable": True}}},
    )
    now = [1000.0]
    monkeypatch.setattr(safety, "_SAFETY_STORM_UNTIL", 0.0)
    monkeypatch.setattr(safety, "_LAST_MARKED_STORM_UNTIL", 0.0)
    monkeypatch.setattr(safety, "_PRIMARY_STORMS", {})
    monkeypatch.setattr(safety, "_safety_deadline_epoch", lambda _ctx: 1001.0)
    monkeypatch.setattr(safety.time, "time", lambda: now[0])

    def fail_then_expire(*_a, **_kw):
        now[0] = 1005.0  # deadline spent during first call
        raise ov

    monkeypatch.setattr("ouroboros.llm_observability.chat_observed", fail_then_expire)
    with pytest.raises(llm_claudexor.ClaudexorModelError) as exc_info:
        safety._safety_model_call(
            client=SimpleNamespace(), ctx=SimpleNamespace(drive_root=tmp_path, task_id="t1"),
            tool_name="run_shell", light_model="claudexor::codex=gpt-6.2-sol", use_local=False,
            call_type="safety_supervisor", user_prompt="check", on_usage=lambda _u: None, account="",
        )
    assert exc_info.value is ov

    # 2. Pinned Safety account does NOT get Auto fast sibling retry (Astra #7, Opus #M4).
    assert fc.safety_overload_fast_retry(ov, binding=("claudexor::codex=gpt-6.2-sol", False, "acct-pin")) is False
    assert fc.safety_overload_fast_retry(ov, binding=("claudexor::codex=gpt-6.2-sol", False, "")) is True

    # 3. Explicit Retry-After: 0 does NOT arm a 30s storm latch (Astra #5).
    b_api = ("openai/gpt-5.2", False, "")
    safety._mark_storm(safety._SafetyRateLimited("429", attempts=2, retry_after_sec=0.0), b_api, own=True, fail_open=False)
    assert b_api not in safety._PRIMARY_STORMS

    # 4. Statusless SSE rate_limit is recognized as rate-limited; overload on 429 goes to fast retry (Astra #12).
    sse_rl = llm_claudexor.ClaudexorModelError(
        {"code": "rate_limited", "message": "Rate limited", "retryable": True,
         "context": {"failure": {"cause": "rate_limit", "retryAfterMs": 5000}}},
    )
    assert safety._safety_rate_limit_reason(sse_rl, None, "Rate limited") is not None
    ov_429 = llm_claudexor.ClaudexorModelError(
        {"code": "provider_failed", "message": "Overloaded", "retryable": True,
         "context": {"httpStatus": 429, "failure": {"cause": "overload", "otherCleanAccountsAvailable": True}}},
    )
    assert safety._safety_rate_limit_reason(ov_429, None, "Overloaded") is None

    # 5. Unmanaged owner-work Safety check walks past Codex cyber_policy, skipping the declined model across account
    # pins, and preserves local fail-open if every eligible route declines/fails (4A).
    denial = llm_claudexor.ClaudexorModelError(
        {"code": "provider_content_refused", "message": "Declined", "retryable": False,
         "context": {"vendorCode": "cyber_policy", "failure": {"cause": "content_refusal"}}},
    )
    denial.content_policy_denial = True
    called_models = []
    monkeypatch.setattr(safety, "_safety_routes", lambda *_a, **_kw: [
        ("local-model", True, "safety", ("local-model", True, "")),
        ("claudexor::codex=gpt-6.2-sol", False, "fallback:0", ("claudexor::codex=gpt-6.2-sol", False, "acc1")),
        ("claudexor::codex=gpt-6.2-sol", False, "fallback:1", ("claudexor::codex=gpt-6.2-sol", False, "acc2")),
        ("openai/next-spare", False, "fallback:2", ("openai/next-spare", False, "")),
    ])
    def fake_call(**kw):
        called_models.append((kw["light_model"], kw.get("account", "")))
        if kw["light_model"] == "local-model":
            raise RuntimeError("local offline")
        if kw["light_model"] == "openai/next-spare":
            return {"content": '{"status":"SAFE","reason":"verified"}'}, {}
        raise denial
    monkeypatch.setattr(safety, "_resolve_safety_routing", lambda _sel=None: (True, True, None))
    monkeypatch.setattr(safety, "_get_safety_prompt", lambda: "sys")
    monkeypatch.setattr(safety, "LLMClient", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(safety, "_safety_model_call", fake_call)
    monkeypatch.setattr(safety, "_emit_durable_safety_event", lambda *_a, **_kw: None)
    assessment = safety._run_llm_check(
        "run_shell", {"cmd": "echo hi"}, [{"role": "user", "content": "hi"}],
        SimpleNamespace(drive_root=tmp_path, task_id="t2", task_metadata={"work_kind": "owner"}),
    )
    # Declined Codex model on acc1 is NOT retried on acc2; walk proceeds to openai/next-spare -> SAFE.
    assert called_models == [
        ("local-model", ""), ("claudexor::codex=gpt-6.2-sol", "acc1"), ("openai/next-spare", ""),
    ]
    assert assessment[0] is True and assessment.status == "SAFE"

    # When every spare declines too, inherited local fail-open still preserves ok=True / UNAVAILABLE.
    called_models.clear()
    def all_decline(**kw):
        called_models.append(kw["light_model"])
        if kw["light_model"] == "local-model":
            raise RuntimeError("local offline")
        raise denial
    monkeypatch.setattr(safety, "_safety_model_call", all_decline)
    exhausted = safety._run_llm_check(
        "run_shell", {"cmd": "echo hi"}, [{"role": "user", "content": "hi"}],
        SimpleNamespace(drive_root=tmp_path, task_id="t2", task_metadata={"work_kind": "owner"}),
    )
    assert called_models == ["local-model", "claudexor::codex=gpt-6.2-sol", "openai/next-spare"]
    assert exhausted[0] is True and exhausted.status == "UNAVAILABLE"

    # Place-bound work keeps Codex cyber_policy terminal without walking further fallbacks.
    called_models.clear()
    place_ctx = SimpleNamespace(
        drive_root=tmp_path, task_id="t3",
        task_metadata={"presence": {"binding_id": "b1"}},
    )
    place_res = safety._run_llm_check("run_shell", {"cmd": "echo hi"}, [{"role": "user", "content": "hi"}], place_ctx)
    assert called_models == ["local-model", "claudexor::codex=gpt-6.2-sol"]
    assert place_res[0] is False and place_res.status == "UNAVAILABLE"

    # A typed denial during repair rejoins the walk to the remaining eligible spare (A09).
    called_models.clear()
    monkeypatch.setattr(safety, "_safety_routes", lambda *_a, **_kw: [
        ("claudexor::codex=gpt-6.2-sol", False, "safety", ("claudexor::codex=gpt-6.2-sol", False, "acc1")),
        ("claudexor::codex=gpt-6.2-sol", False, "fallback:0", ("claudexor::codex=gpt-6.2-sol", False, "acc2")),
        ("openai/next-spare", False, "fallback:1", ("openai/next-spare", False, "")),
    ])
    monkeypatch.setattr(safety, "_resolve_safety_routing", lambda _sel=None: (False, False, None))
    def repair_denies(**kw):
        called_models.append((kw["light_model"], kw["call_type"], kw.get("account", "")))
        if kw["call_type"] == "safety_supervisor_repair":
            raise denial
        if kw["light_model"] == "openai/next-spare":
            return {"content": '{"status":"SAFE","reason":"repaired on spare"}'}, {}
        return {"content": "not json"}, {}
    monkeypatch.setattr(safety, "_safety_model_call", repair_denies)
    rep_res = safety._run_llm_check(
        "run_shell", {"cmd": "echo hi"}, [{"role": "user", "content": "hi"}],
        SimpleNamespace(drive_root=tmp_path, task_id="t4", task_metadata={"work_kind": "owner"}),
    )
    assert called_models == [
        ("claudexor::codex=gpt-6.2-sol", "safety_supervisor", "acc1"),
        ("claudexor::codex=gpt-6.2-sol", "safety_supervisor_repair", "acc1"),
        ("openai/next-spare", "safety_supervisor", ""),
    ]
    assert rep_res[0] is True and rep_res.status == "SAFE"

    # Primary quota on pin A + sibling pin B typed denial + exhausted chain settles on the denial, never rethrowing
    # the stale quota exception (A10).
    quota_err = llm_claudexor.ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "Quota exhausted"}, model_role="safety",
    )
    monkeypatch.setattr(safety, "_safety_routes", lambda *_a, **_kw: [
        ("claudexor::codex=gpt-6.2-sol", False, "safety", ("claudexor::codex=gpt-6.2-sol", False, "acc1")),
        ("claudexor::codex=gpt-6.2-sol", False, "fallback:0", ("claudexor::codex=gpt-6.2-sol", False, "acc2")),
    ])
    def quota_then_denial(**kw):
        if kw.get("account") == "acc1":
            raise quota_err
        raise denial
    monkeypatch.setattr(safety, "_safety_model_call", quota_then_denial)
    settled_res = safety._run_llm_check(
        "run_shell", {"cmd": "echo hi"}, [{"role": "user", "content": "hi"}],
        SimpleNamespace(drive_root=tmp_path, task_id="t5", task_metadata={"work_kind": "owner"}),
    )
    assert settled_res[0] is False and settled_res.status == "UNAVAILABLE"


def test_wave1_transport_wait_elapsed_and_vendor_paced_ending(tmp_path):
    # A chat turn sits out the whole vendor Retry-After (no window of its own cuts it), and a vendor-paced redial that
    # failed never says "Provider connection restored": its durable row names the closure.
    now = [2000.0]
    notes = []
    orig_mono = loop_transport.time.monotonic
    orig_fc_mono = fc.time.monotonic
    loop_transport.time.monotonic = lambda: now[0]
    fc.time.monotonic = lambda: now[0]
    try:
        ep = loop_transport.TransportWaitEpisode(
            wait_cause="provider_transient",
            started_monotonic=2000.0,
            vendor_retry_after_until=3364.0,
            vendor_paced=True,
        )
        orig_sleep = loop_transport.interruptible_wait_sleep
        loop_transport.interruptible_wait_sleep = lambda s, _w: (now.__setitem__(0, now[0] + s), False)[1]
        try:
            tools = SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}, task_attempt=1, _accumulated_usage={},
                                                         is_direct_chat=True))
            cont = loop_transport.transport_wait_step(
                ep, tools=tools, error_kind="provider_transient", drive_root=tmp_path, drive_logs=tmp_path,
                task_id="t-wait", model="claudexor::codex=gpt-6.2-astra",
                emit_progress=lambda txt, **_kw: notes.append(txt), incoming_messages=None, owner_msg_seen=set(),
            )
        finally:
            loop_transport.interruptible_wait_sleep = orig_sleep
        assert cont is True and now[0] == 3364.0 and ep.redials == 1
        assert notes == []  # said once where the wait began: no clock repeats it

        notes2 = []
        ep2 = loop_transport.TransportWaitEpisode(
            wait_cause="provider_transient", started_monotonic=1640.0, vendor_paced=True,
        )
        ctx2 = SimpleNamespace(exact_model_route=False, route_wait_on_primary=False, _accumulated_usage={})
        ended_ep = loop_transport.reconcile_transport_wait(
            ep2, ctx2, msg_present=False, error_kind="provider_transient",
            drive_logs=tmp_path, task_id="t-wait2", model="claudexor::codex=gpt-6.2-astra",
            emit_progress=lambda txt, **_kw: notes2.append(txt),
        )
        assert ended_ep is None and notes2 == []
        rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        assert (rows[-1]["phase"], rows[-1]["detail"]) == ("ended", "vendor_retry_after_failed")
    finally:
        loop_transport.time.monotonic = orig_mono
        fc.time.monotonic = orig_fc_mono

