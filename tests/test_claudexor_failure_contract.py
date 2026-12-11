"""End-to-end contract tests for unified model failure facts, Retry-After pacing,
bound Auto sibling rotation (1A), retired fallback_cooldown (3A), Safety transport
cleanup (4A), and routing-evidence observations (2A)."""

from __future__ import annotations

import email.utils
import importlib
import json
import pathlib
from types import SimpleNamespace
import time

import pytest

from ouroboros import failure_classification as fc
from ouroboros import llm_claudexor, llm_substitution, loop_llm_call, loop_transport, model_slots, safety
from ouroboros.primary_route_observation import route_facts_text
from ouroboros.settings_defaults import RETIRED_SETTING_KEYS, SETTINGS_DEFAULTS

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

    # Monotonic per-round retry budget: attempt 1 with generic error keeps budget 3 from attempt 0.
    usage_mono = {}
    b0, budget0 = fc.decide_inline_retry_backoff(
        attempt=0, round_id="r2", max_retries=1, transient_budget=3, is_transient=True,
        timed_out=False, error_kind="provider_transient", accumulated_usage=usage_mono,
        transient_cap_sec=60.0, subscription_window_kind="subscription_window_exhausted",
    )
    assert budget0 == 3 and b0 is not None and 3.0 <= b0 <= 5.0
    b1, budget1 = fc.decide_inline_retry_backoff(
        attempt=1, round_id="r2", max_retries=1, transient_budget=3, is_transient=False,
        timed_out=False, error_kind="provider_error", accumulated_usage=usage_mono,
        transient_cap_sec=60.0, subscription_window_kind="subscription_window_exhausted",
    )
    assert budget1 == 3 and b1 is not None and usage_mono["_round_retry_budget"] == ("r2", 3)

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
            remaining_fn=lambda: (3600.0, False),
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

    # Overload fast sibling retry triggers ONLY when clean sibling is not explicitly False.
    ov_sibling = llm_claudexor.ClaudexorModelError(
        {"code": "provider_failed", "message": "Overloaded", "retryable": True,
         "context": {"failure": {"cause": "overload", "otherCleanAccountsAvailable": True}}},
    )
    ov_sole = llm_claudexor.ClaudexorModelError(
        {"code": "provider_failed", "message": "Overloaded", "retryable": True,
         "context": {"failure": {"cause": "overload", "otherCleanAccountsAvailable": False}}},
    )
    assert fc.safety_overload_fast_retry(ov_sibling) is True
    assert fc.safety_overload_fast_retry(ov_sole) is False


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
                raise RuntimeError("400 unknown query param")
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
