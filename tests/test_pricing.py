"""Route-aware best-effort pricing tests."""

from __future__ import annotations

import json
import queue
from unittest.mock import MagicMock, patch

import pytest

from ouroboros.llm import fetch_cloudru_pricing, fetch_openrouter_pricing
from ouroboros.pricing import (
    PricingSchedule,
    emit_llm_usage_event,
    estimate_cost_optional,
    get_pricing,
    infer_api_key_type,
    infer_model_category,
)


def _forget_prices():
    import ouroboros.pricing as pricing

    pricing._cached_pricing.clear()
    pricing._pricing_fetched_at.clear()
    pricing._pricing_retry_after.clear()
    pricing._pricing_fetch_in_progress.clear()


@pytest.fixture(autouse=True)
def _reset_pricing_cache():
    _forget_prices()
    yield
    _forget_prices()


def test_unknown_direct_model_cost_is_none_and_does_not_query_openrouter():
    with patch("ouroboros.llm.fetch_openrouter_pricing") as fetch:
        assert estimate_cost_optional(
            "openai::future-model", 1_000, 500, provider="openai",
        ) is None
    fetch.assert_not_called()


def test_provider_is_inferred_without_openrouter_fallback():
    with patch("ouroboros.llm.fetch_openrouter_pricing") as fetch:
        assert estimate_cost_optional(
            "openai::future-model", 1_000, 500, provider=None,
        ) is None
    fetch.assert_not_called()


def test_manual_pricing_prices_a_catalog_less_route():
    from ouroboros.pricing import price_source

    table = json.dumps({"qwen4-35b-a3b": {"input": 0.06, "cache_read": 0.018, "output": 0.36}})
    with patch("ouroboros.pricing.runtime_setting", return_value=table):
        cost = estimate_cost_optional(
            "openai-compatible::qwen4-35b-a3b", 1_000_000, 1_000_000, provider="openai-compatible",
        )
        cached = estimate_cost_optional(
            "openai-compatible::qwen4-35b-a3b", 1_000_000, 0, provider="openai-compatible",
            cache_usage={"cached_tokens": 500_000},
        )
        assert price_source("openai-compatible", None, "qwen4-35b-a3b") == "manual"
    assert cost is not None and abs(cost - (0.06 + 0.36)) < 1e-9
    # 500k regular input at 0.06 + 500k cached reads at 0.018, USD per 1M.
    assert cached is not None and abs(cached - (0.03 + 0.009)) < 1e-9


def test_manual_pricing_survives_an_unobserved_processing_mode():
    # The settlement path passes processing_mode="unknown" for endpoints whose processing receipt is
    # unobserved; that mode must not block the owner's manual tariff on a non-openrouter route.
    table = json.dumps({"qwen4-35b-a3b": {"input": 0.06, "cache_read": 0.018, "output": 0.36}})
    with patch("ouroboros.pricing.runtime_setting", return_value=table):
        cost = estimate_cost_optional(
            "openai-compatible/qwen4-35b-a3b", 1_000_000, 1_000_000, provider="openai-compatible",
            processing_mode="unknown",
        )
        assert cost is not None and abs(cost - (0.06 + 0.36)) < 1e-9


def test_manual_pricing_reads_an_explicit_settings_dict_and_full_route_keys():
    from ouroboros.pricing import price_source

    table = {"openai-compatible::qwen4-35b-a3b": {"input": 0.06, "cache_read": 0.018, "output": 0.36}}
    settings = {"OUROBOROS_MANUAL_PRICING": table}
    assert price_source("openai-compatible", settings, "qwen4-35b-a3b",
                        full_route="openai-compatible::qwen4-35b-a3b") == "manual"
    assert price_source("openai-compatible", settings, "qwen4-35b-a3b") == "unknown"


def test_manual_pricing_absent_or_malformed_stays_unknown():
    from ouroboros.pricing import price_source

    for value in ("", "not json", "[]", '{"other": {"input": 1}}',
                  '{"qwen4-35b-a3b": {}}', '{"qwen4-35b-a3b": {"input": 1}}',
                  '{"qwen4-35b-a3b": {"input": -1, "cache_read": 0, "output": 1}}',
                  '{"qwen4-35b-a3b": {"input": true, "cache_read": 0, "output": 1}}',
                  '{"qwen4-35b-a3b": {"input": "inf", "cache_read": 0, "output": 1}}',
                  '{"qwen4-35b-a3b": {"input": 1, "cache_read": 0, "output": 1, "cache_write": "bad"}}'):
        with patch("ouroboros.pricing.runtime_setting", return_value=value):
            assert estimate_cost_optional(
                "openai-compatible::qwen4-35b-a3b", 1_000, 500, provider="openai-compatible",
            ) is None
            assert price_source("openai-compatible", None, "qwen4-35b-a3b") == "unknown"


def test_manual_pricing_never_bleeds_onto_catalog_routes():
    table = json.dumps({"qwen4-35b-a3b": {"input": 0.06, "cache_read": 0.018, "output": 0.36}})
    with patch("ouroboros.pricing.runtime_setting", return_value=table):
        with patch("ouroboros.llm.fetch_openrouter_pricing", return_value={}), \
                patch("ouroboros.llm_pricing.is_public_openrouter_route", return_value=True):
            assert estimate_cost_optional("qwen/qwen4-35b-a3b", 1_000_000, 1_000_000) is None
        with patch("ouroboros.llm.fetch_cloudru_pricing", return_value={}):
            assert estimate_cost_optional("cloudru::qwen4-35b-a3b", 1_000, 500, provider="cloudru") is None
        assert estimate_cost_optional("claudexor::qwen4-35b-a3b", 1_000, 500, provider="claudexor") is None
        # DeepSeek keeps its own pinned catalog; a bare manual tariff never prices it.
        assert estimate_cost_optional("deepseek::qwen4-35b-a3b", 1_000, 500, provider="deepseek") is None


def test_manual_pricing_matches_full_route_and_slash_keys_on_resolved_targets():
    from ouroboros.pricing import _manual_pricing
    from ouroboros.transport_custody import provider_reported_cost_only

    # The runtime resolves a route to the slash form (usage_model / AttemptRequest.model); a tariff keyed with
    # ``provider::model`` or the bare name must price that same route, and a connection suffix stays distinct.
    target = {"provider": "openai-compatible", "usage_model": "openai-compatible/qwen4-35b-a3b",
              "resolved_model": "qwen4-35b-a3b", "base_url": "http://127.0.0.1:9999/v1"}
    for key in ("openai-compatible::qwen4-35b-a3b", "openai-compatible/qwen4-35b-a3b", "qwen4-35b-a3b"):
        table = json.dumps({key: {"input": 0.06, "cache_read": 0.018, "output": 0.36}})
        with patch("ouroboros.pricing.runtime_setting", return_value=table):
            assert _manual_pricing("openai-compatible/qwen4-35b-a3b") is not None
            assert provider_reported_cost_only(target) is False
    # A connection-specific key does not match a different connection's target.
    table = json.dumps({"openai-compatible@other::qwen4-35b-a3b": {"input": 0.06, "cache_read": 0.018, "output": 0.36}})
    with patch("ouroboros.pricing.runtime_setting", return_value=table):
        assert provider_reported_cost_only(target) is True


def test_relocated_openrouter_keeps_isolation_under_a_manual_tariff():
    from ouroboros.transport_custody import provider_reported_cost_only

    # A relocated OpenRouter route never yields to a manual tariff at the custody layer: it stays
    # provider-reported-cost-only, so no public catalog ratio and no service_tier injection reach a private relay.
    table = json.dumps({"qwen/qwen-2.5-72b": {"input": 0.06, "cache_read": 0.018, "output": 0.36}})
    target = {"provider": "openrouter", "usage_model": "qwen/qwen-2.5-72b",
              "base_url": "http://127.0.0.1:9999/v1"}
    with patch("ouroboros.pricing.runtime_setting", return_value=table):
        assert provider_reported_cost_only(target) is True


def test_provider_reported_cost_only_yields_to_a_manual_tariff():
    from ouroboros.transport_custody import provider_reported_cost_only

    target = {"provider": "openai-compatible", "usage_model": "openai-compatible/qwen4-35b-a3b",
              "resolved_model": "qwen4-35b-a3b", "base_url": "http://127.0.0.1:9999/v1"}
    table = json.dumps({"qwen4-35b-a3b": {"input": 0.06, "cache_read": 0.018, "output": 0.36}})
    with patch("ouroboros.pricing.runtime_setting", return_value=table):
        assert provider_reported_cost_only(target) is False
        assert provider_reported_cost_only({**target, "usage_model": "openai-compatible/other-model",
                                            "resolved_model": "other-model"}) is True


def test_live_catalog_prices_exact_new_openrouter_model():
    with patch(
        "ouroboros.llm.fetch_openrouter_pricing",
        return_value={"openai/gpt-new": (2.0, 0.2, None, 8.0)},
    ) as fetch:
        cost = estimate_cost_optional(
            "openai/gpt-new", 1_000, 500, provider="openrouter",
        )
    assert cost == 0.006
    fetch.assert_called_once_with(timeout_sec=5.0)


def test_similar_model_name_does_not_inherit_prefix_price():
    with patch(
        "ouroboros.llm.fetch_openrouter_pricing",
        return_value={"openai/gpt-new": (2.0, 0.2, None, 8.0)},
    ):
        assert estimate_cost_optional(
            "openai/gpt-new:beta", 1_000, 500, provider="openrouter",
        ) is None


def test_failed_catalog_fetch_has_short_process_local_cooldown():
    with patch("ouroboros.llm.fetch_openrouter_pricing", return_value={}) as fetch:
        assert get_pricing(provider="openrouter") == {}
        assert get_pricing(provider="openrouter") == {}
    fetch.assert_called_once_with(timeout_sec=5.0)


def test_missing_cache_prices_are_not_invented():
    with patch(
        "ouroboros.llm.fetch_openrouter_pricing",
        return_value={"provider/model": (1.0, None, None, 3.0)},
    ):
        assert estimate_cost_optional(
            "provider/model", 1_000, 100, provider="openrouter",
        ) == pytest.approx(0.0013)
        assert estimate_cost_optional(
            "provider/model", 1_000, 100, cache_usage={"cached_tokens": 10},
            provider="openrouter", allow_live_fetch=False,
        ) is None
        assert estimate_cost_optional(
            "provider/model", 1_000, 100, cache_usage={"cache_write_tokens": 10},
            provider="openrouter", allow_live_fetch=False,
        ) is None


def test_cache_heavy_anthropic_usage_keeps_a_nonzero_fresh_input_component():
    """v6.77.0 accounting boundary: `regular_input = prompt_tokens - cached - cache_write`
    only yields the FRESH input when `prompt_tokens` is the OpenAI-semantics TOTAL input.
    Direct Anthropic used to report `input_tokens` alone (cache reads/writes excluded), so
    the subtraction clamped fresh input to 0 and the row understated the prompt."""
    with patch(
        "ouroboros.llm.fetch_openrouter_pricing",
        return_value={"anthropic/claude-x": (3.0, 0.3, 3.75, 15.0)},
    ):
        # Provider row: input_tokens=500, cache_read=9_000, cache_creation=500.
        pre_fix = estimate_cost_optional(
            "anthropic/claude-x", 500, 100,
            cache_usage={"cached_tokens": 9_000, "cache_write_tokens": 500},
            provider="openrouter",
        )
        post_fix = estimate_cost_optional(
            "anthropic/claude-x", 10_000, 100,
            cache_usage={"cached_tokens": 9_000, "cache_write_tokens": 500},
            provider="openrouter",
        )

    cached_and_write = (9_000 * 0.3 + 500 * 3.75) / 1_000_000
    completion = 100 * 15.0 / 1_000_000
    assert pre_fix == pytest.approx(cached_and_write + completion)  # regular_input clamped to 0
    assert post_fix == pytest.approx(500 * 3.0 / 1_000_000 + cached_and_write + completion)
    assert post_fix > pre_fix


def test_prompt_tier_starts_strictly_above_its_threshold(monkeypatch):
    from ouroboros.loop_messages import cached_tariff_text

    row = PricingSchedule((1.0, 0.1, None, 3.0), ((100_000, (2.0, 0.2, None, 5.0)),))
    monkeypatch.setattr("ouroboros.pricing.get_pricing", lambda **_: {"x/model": row})
    assert estimate_cost_optional("x/model", 100_000, 1_000) == pytest.approx(0.103)
    assert estimate_cost_optional("x/model", 100_001, 1_000) == pytest.approx(0.205002)
    assert "$1.00/M in" in cached_tariff_text("x/model", "openrouter", 100_000)
    assert "$2.00/M in" in cached_tariff_text("x/model", "openrouter", 100_001)


def test_round_tariff_reads_public_named_connection_but_not_relocated_builtin(monkeypatch):
    import time

    from ouroboros import openrouter_attribution, pricing
    from ouroboros.loop_messages import cached_tariff_text

    monkeypatch.setattr(openrouter_attribution, "OPENROUTER_BASE_URL", "https://gateway.example/Tenant//")
    key = ("openrouter", "vendor/model")
    monkeypatch.setattr(pricing, "_cached_pricing", {key: {"bound-tag": (1.0, 0.1, None, 3.0)}})
    monkeypatch.setattr(pricing, "_pricing_fetched_at", {key: time.time()})
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *args: pytest.fail("display must not fetch"))
    assert cached_tariff_text("openrouter::vendor/model", "openrouter", 100) == "tariff unknown"
    assert "$1.00/M in" in cached_tariff_text("openrouter@public::vendor/model", "openrouter", 100)


def test_openrouter_catalog_accepts_arbitrary_model_family():
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "data": [{
            "id": "mistralai/brand-new",
            "pricing": {"prompt": "0.000002", "completion": "0.000006"},
        }]
    }
    with patch("requests.get", return_value=response) as request:
        rows = fetch_openrouter_pricing(timeout_sec=5.0)
    assert rows["mistralai/brand-new"] == (2.0, None, None, 6.0)
    request.assert_called_once_with("https://openrouter.ai/api/v1/models", timeout=5.0)


def test_cloudru_requires_explicit_fx_rate(monkeypatch):
    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_API_KEY", "secret")
    monkeypatch.delenv("OUROBOROS_RUB_USD_RATE", raising=False)
    with patch("requests.get") as request:
        assert fetch_cloudru_pricing(timeout_sec=5.0) == {}
    request.assert_not_called()


def test_a_relocated_builtin_cloudru_base_fills_no_public_catalog(monkeypatch):
    """#5062: the one ``cloudru`` catalog every connection reads is the public endpoint's; a built-in connection moved
    to another base prices only by what it reports, so it never fills that catalog (no request at all)."""
    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_API_KEY", "secret")
    monkeypatch.setenv("OUROBOROS_RUB_USD_RATE", "100")
    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_BASE_URL", "https://private.invalid/v1")
    with patch("requests.get") as request:
        assert fetch_cloudru_pricing(timeout_sec=5.0) == {}
    request.assert_not_called()


def test_cloudru_catalog_uses_exact_model_and_explicit_fx(monkeypatch):
    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_API_KEY", "secret")
    monkeypatch.setenv("OUROBOROS_RUB_USD_RATE", "100")
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"data": [{
        "id": "vendor/new-model",
        "metadata": {
            "is_billable": True,
            "prompt_tokens_cost": 100,
            "generated_tokens_cost": 500,
            "cache_read_tokens_cost": None,
            "cache_write_tokens_cost": None,
        },
    }]}
    with patch("requests.get", return_value=response):
        rows = fetch_cloudru_pricing(timeout_sec=5.0)
    assert rows["cloudru/vendor/new-model"] == (1.0, None, None, 5.0)


@pytest.mark.parametrize("provider", ["openai", "gigachat", "anthropic"])
def test_routes_without_automatic_catalog_return_empty(provider):
    assert get_pricing(provider=provider) == {}


def test_nullable_usage_event_does_not_label_unknown_as_estimated():
    events = queue.Queue()
    emit_llm_usage_event(
        events,
        "task",
        "openai::future-model",
        {"prompt_tokens": 3, "completion_tokens": 2},
        None,
        provider="openai",
    )
    event = events.get_nowait()
    assert event["cost"] is None
    assert event["cost_estimated"] is False


def test_provider_reported_zero_cost_remains_known_zero():
    events = queue.Queue()
    emit_llm_usage_event(
        events, "task", "local/model", {"cost": 0}, 0.0, provider="local",
    )
    assert events.get_nowait()["cost"] == 0.0


def test_inference_helpers_keep_route_identity(monkeypatch):
    assert infer_api_key_type("openai::gpt-x") == "openai"
    assert infer_api_key_type("mistralai/model") == "openrouter"
    # Direct MiniMax uses the :: spelling; the slash form is a REAL OpenRouter
    # vendor namespace and must keep routing (and safety-key inference) through
    # the OpenRouter key, unlike cloudru/gigachat which exist nowhere on OpenRouter.
    assert infer_api_key_type("minimax::MiniMax-M3") == "minimax"
    assert infer_api_key_type("minimax/minimax-m2") == "openrouter"
    monkeypatch.setenv("OUROBOROS_MODEL", "mistralai/model")
    assert infer_model_category("mistralai/model") == "main"


_NO_TIER = object()  # the record carries no ``service_tier`` field at all


def _endpoint(tag, prompt="0.000002", completion="0.000008", *, service_tier=None, **pricing):
    return {"tag": tag, "model_id": "vendor/tier-model", "status": 0,
            "supported_parameters": ["temperature"],
            **({} if service_tier is _NO_TIER else {"service_tier": service_tier}),
            "pricing": {"prompt": prompt, "completion": completion, **pricing}}


@pytest.fixture
def endpoint_catalog():
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"data": {"id": "vendor/tier-model", "endpoints": [
        _endpoint("vendor", "0.000002", "0.000008"),
        _endpoint("vendor/flex", "0.000001", "0.000003", service_tier="flex"),
        _endpoint("vendor/fast", "0.000004", "0.000015", service_tier="priority"),
        _endpoint("other/region", "0.000005", "0.000006"),
    ]}}
    with patch("requests.get", return_value=response) as request:
        yield response.json.return_value["data"]["endpoints"], request


@pytest.mark.parametrize("mode,expected", [("default", 0.008), ("priority", 0.0115), ("flex", 0.0025)])
def test_processing_prices_the_complete_eligible_endpoint_pool(endpoint_catalog, mode, expected):
    rows, request = endpoint_catalog
    # Endpoint status and supported_parameters are not tariff eligibility:
    # unhealthy price rows remain covered; service_tier need not be in the list.
    rows[3]["status"] = -2
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode=mode) == pytest.approx(expected)
    request.assert_called_once_with("https://openrouter.ai/api/v1/models/vendor/tier-model/endpoints", timeout=5.0)


@pytest.mark.parametrize("prefix", ["", "openrouter::", "openrouter@team::"], ids=["bare", "builtin", "named"])
def test_a_dotted_router_id_reads_its_own_endpoints_not_its_shared_identity(endpoint_catalog, prefix):
    """``anthropic/claude-opus-5.5`` shares its identity with direct ``claude-opus-5-5``, yet its
    tariffs are OpenRouter's for the slug the route names."""
    rows, request = endpoint_catalog
    slug = "anthropic/claude-opus-5.5"
    request.return_value.json.return_value = {"data": {"id": slug, "endpoints": [{**r, "model_id": slug} for r in rows]}}
    assert estimate_cost_optional(prefix + slug, 1000, 500, processing_mode="fast") == pytest.approx(0.0115)
    request.assert_called_once_with(f"https://openrouter.ai/api/v1/models/{slug}/endpoints", timeout=5.0)


def test_priority_bound_includes_a_more_expensive_standard_fallback(endpoint_catalog):
    rows, _ = endpoint_catalog
    rows[3]["pricing"]["completion"] = "0.0001"
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority") == pytest.approx(0.055)
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="flex") == pytest.approx(0.0025)


@pytest.mark.parametrize("split", [False, True])
def test_named_router_connection_keeps_its_identity_after_tiered_settlement(endpoint_catalog, tmp_path, monkeypatch,
                                                                           split):
    from ouroboros import usage_accounting as ua, usage_store

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tmp_path / "settings.json"))
    if split:
        monkeypatch.setattr("ouroboros.openrouter_attribution.OPENROUTER_BASE_URL", "https://gateway.invalid/v1")
    model = "openrouter@team::vendor/tier-model"
    request = ua.AttemptRequest(model=model, provider="openrouter", drive_root=tmp_path,
                                processing_preference="fast", submitted_processing_mode="priority",
                                prompt_tokens_estimate=1000, max_completion_tokens=500)
    attempt = ua.reserve_attempt(request)
    ua.mark_dispatched(attempt)
    ua.settle_attempt(attempt, {"prompt_tokens": 1000, "completion_tokens": 500, "service_tier": "priority"})
    with usage_store.read(tmp_path) as txn:
        row = txn.attempt(attempt.attempt_id)
    assert row["model"] == model and row["provider"] == "openrouter"
    assert row["reservation_upper_bound_usd"] == pytest.approx(0.0115)
    assert row["cost_estimated"] and row["cost_usd"] == pytest.approx(0.0115)


@pytest.mark.parametrize("mode,expected", [("ordinary", 0.0115), ("priority", 0.0115), ("default", 0.008)])
def test_named_public_tariffs_survive_a_different_builtin_endpoint(endpoint_catalog, monkeypatch, mode, expected):
    from ouroboros import usage_accounting as ua
    from ouroboros.pricing import declared_token_limits

    monkeypatch.setattr("ouroboros.openrouter_attribution.OPENROUTER_BASE_URL", "https://gateway.invalid/v1")
    rows, fetch = endpoint_catalog
    rows[0]["max_prompt_tokens"] = 123456
    model = "vendor/tier-model"
    named = f"openrouter@team::{model}"
    pricing = {"processing_mode": mode, "routing_pinned": False}
    assert estimate_cost_optional(named, 1000, 500, **pricing, allow_live_fetch=False) is None
    assert estimate_cost_optional(named, 1000, 500, **pricing) == pytest.approx(expected)
    assert estimate_cost_optional(named, 1000, 500, **pricing, allow_live_fetch=False) == pytest.approx(expected)
    assert declared_token_limits("openrouter", named) == {123456: ("input", "the endpoint catalogue (vendor max_prompt_tokens)")}
    assert declared_token_limits("openrouter", model) == {}
    assert estimate_cost_optional(model, 1000, 500, processing_mode=mode) is None
    request = ua.AttemptRequest(model=named, provider="openrouter", prompt_tokens_estimate=1000,
                                max_completion_tokens=500, estimate_ordinary_pool=mode == "ordinary",
                                submitted_processing_mode="" if mode == "ordinary" else mode,
                                provider_routing_pinned=False, allow_live_fetch=False)
    assert ua._reservation_cost(request) == pytest.approx(expected)
    fetch.assert_called_once_with(f"https://openrouter.ai/api/v1/models/{model}/endpoints", timeout=5.0)


def test_empty_processing_mode_uses_public_reference_prices_only_for_its_routes(monkeypatch):
    monkeypatch.setattr("ouroboros.openrouter_attribution.OPENROUTER_BASE_URL", "https://gateway.invalid/v1")
    model = "vendor/model"
    named = f"openrouter@team::{model}"
    with patch("ouroboros.llm.fetch_openrouter_pricing", return_value={model: (2.0, None, None, 8.0)}) as fetch:
        assert estimate_cost_optional(model, 1000, 500) is None
        fetch.assert_not_called()
        assert estimate_cost_optional(named, 1000, 500) == pytest.approx(0.006)
        assert estimate_cost_optional(named, 1000, 500, allow_live_fetch=False) == pytest.approx(0.006)
        assert estimate_cost_optional(model, 1000, 500, allow_live_fetch=False) is None
        assert estimate_cost_optional(f"openrouter@default::{model}", 1000, 500) is None
        fetch.assert_called_once_with(timeout_sec=5.0)


def test_processing_picker_and_attempt_accounting_share_the_public_endpoint_rows(endpoint_catalog, monkeypatch):
    from ouroboros import usage_accounting as ua
    from ouroboros.llm_attempt import _attempt_request
    from ouroboros.llm_routing import resolve_target
    from ouroboros.pricing import route_processing
    from ouroboros.provider_models import CONNECTIONS_KEY

    monkeypatch.setattr("ouroboros.openrouter_attribution.OPENROUTER_BASE_URL", "https://gateway.invalid/v1")
    _, fetch = endpoint_catalog
    model = "vendor/tier-model"
    named = f"openrouter@team::{model}"
    settings = {"OPENROUTER_API_KEY": "synthetic-gateway-key", CONNECTIONS_KEY: [
        {"kind": "openrouter", "name": "team", "api_key": "synthetic-public-key"}]}

    listing = route_processing(named, lambda: settings)["processing"]
    assert listing["complete"] and listing["modes"] == ["standard", "fast", "economy"]
    assert listing["endpoints"][0]["price"] == {"input": 2.0, "output": 8.0}
    assert route_processing(model, lambda: settings)["processing"] == {"modes": [], "complete": False, "endpoints": []}
    payload = {"model": model, "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 500}
    public = _attempt_request(resolve_target(named, settings), payload)
    private = _attempt_request(resolve_target(model, settings), payload)
    assert public.model == named and public.estimate_ordinary_pool and not public.provider_reported_cost_only
    assert ua._reservation_cost(public) == pytest.approx(public.prompt_tokens_estimate * 4e-6 + 500 * 15e-6)
    assert private.provider_reported_cost_only and not private.estimate_ordinary_pool
    assert ua._reservation_cost(private) is None
    fetch.assert_called_once()


def test_flex_without_a_flex_endpoint_routes_as_the_ordinary_route_does(endpoint_catalog):
    """No Flex endpoint: the call routes normally. Default routing may land on a Priority endpoint (an open-weight
    model's take part, and no catalogue field says which are open-weight), so it bounds it; an explicit Standard
    keeps Priority out."""
    rows, _ = endpoint_catalog
    rows[:] = [row for row in rows if row.get("service_tier") != "flex"]
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="flex") == pytest.approx(0.0115)
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="economy") == pytest.approx(0.0115)
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="default") == pytest.approx(0.008)


def test_flex_admits_what_either_reading_of_its_rule_could_admit(endpoint_catalog):
    """Flex is billed by a Flex endpoint or another no dearer than one by input AND by output. Whether the provider
    compares base rates or this prompt's input-length band, the bound covers both: an endpoint dearer at base but
    cheaper past its threshold is in the pool there, and its large cache-write rate decides the amount."""
    rows, _ = endpoint_catalog
    cheap_past_2000 = [{"min_prompt_tokens": 2000, "prompt": "0.0000005"}]
    rows[:] = [_endpoint("vendor/flex", "0.000001", "0.000003", service_tier="flex", input_cache_write="0.000001"),
               _endpoint("vendor", "0.000002", "0.000003", input_cache_write="0.00002", overrides=cheap_past_2000),
               _endpoint("vendor/fast", "0.000004", "0.000015", service_tier="priority")]
    writes = {"cache_write_tokens": 1000, "prompt_cache_ttl": "5m"}
    # Below the threshold the Standard endpoint is dearer by input under both readings: Flex alone.
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, cache_usage=writes,
                                  processing_mode="economy") == pytest.approx(0.001 + 0.0015)
    # Past it, its band is no dearer: its 20/1M cache write makes it the bound (0.001 + 0.02 + 0.0015).
    assert estimate_cost_optional("vendor/tier-model", 3000, 500, cache_usage=writes,
                                  processing_mode="economy") == pytest.approx(0.0225)
    # The other reading: no dearer at base, dearer in its band; still admitted, billed at its band's 5/1M input.
    rows[1]["pricing"].update(prompt="0.0000005", overrides=[{"min_prompt_tokens": 2000, "prompt": "0.000005"}])
    _forget_prices()
    assert estimate_cost_optional("vendor/tier-model", 3000, 500, cache_usage=writes,
                                  processing_mode="economy") == pytest.approx(0.01 + 0.02 + 0.0015)
    rows[1]["pricing"]["completion"] = "0.0000031"  # dearer by output under both readings: out of the pool
    _forget_prices()
    assert estimate_cost_optional("vendor/tier-model", 3000, 500, cache_usage=writes,
                                  processing_mode="economy") == pytest.approx(0.002 + 0.001 + 0.0015)


def test_an_explicit_ultrafast_endpoint_bounds_only_ultrafast_and_needs_its_price(endpoint_catalog):
    rows, _ = endpoint_catalog
    rows.append(_endpoint("vendor/ultra", "0.00001", "0.00004", service_tier="ultrafast"))
    assert get_pricing(provider="openrouter", model="vendor/tier-model")["vendor/ultra"].source["processing"] == "ultrafast"
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="ultrafast") == pytest.approx(0.03)
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="fast") == pytest.approx(0.0115)
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="standard") == pytest.approx(0.008)
    rows[-1]["pricing"].pop("completion")  # Ultra listed without a price: what Ultrafast may cost is unknown
    _forget_prices()
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="ultrafast") is None
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="fast") == pytest.approx(0.0115)
    # Without an Ultra endpoint, Ultrafast falls back to Priority, then Standard: a priced Standard can bound it.
    rows.pop()
    rows[2]["pricing"]["completion"] = "0.000001"
    _forget_prices()
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="ultrafast") == pytest.approx(0.008)


@pytest.mark.parametrize("word", ["default", "standard", "fast", "ultra-new"])
def test_only_the_documented_tier_words_name_a_tier(endpoint_catalog, word):
    """null, flex, priority and ultrafast are the endpoints API's words; any other string is kept as stated and read
    as no tier, so its price joins every pool rather than being taken for Standard."""
    rows, _ = endpoint_catalog
    rows.append(_endpoint("vendor/odd", "0.00001", "0.00004", service_tier=word))
    source = get_pricing(provider="openrouter", model="vendor/tier-model")["vendor/odd"].source
    assert source["service_tier"] == word and "processing" not in source
    for mode in ("standard", "fast", "economy", "ultrafast"):
        assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode=mode) == pytest.approx(0.03)
    rows[-1]["pricing"].pop("completion")
    _forget_prices()
    for mode in ("standard", "fast", "economy", "ultrafast"):
        assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode=mode) is None


@pytest.mark.parametrize("value", [5, True, ["priority"]])
def test_a_non_string_tier_is_no_tier_and_is_not_kept_as_one(endpoint_catalog, value):
    rows, _ = endpoint_catalog
    rows[0]["service_tier"] = value
    source = get_pricing(provider="openrouter", model="vendor/tier-model")["vendor"].source
    assert "service_tier" not in source and "processing" not in source  # never null: null would say Standard


def test_a_missing_tier_field_is_unknown_but_null_is_standard(endpoint_catalog):
    rows, _ = endpoint_catalog
    rows[:] = [_endpoint("vendor", service_tier=None),
               _endpoint("vendor/fast", "0.00001", "0.00004", service_tier=_NO_TIER)]
    endpoints = get_pricing(provider="openrouter", model="vendor/tier-model")
    assert endpoints["vendor"].source["service_tier"] is None and endpoints["vendor"].source["processing"] == "standard"
    assert "service_tier" not in endpoints["vendor/fast"].source and "processing" not in endpoints["vendor/fast"].source
    # The tag says "fast", the record says nothing: no tier is read from a name, and its price stays in the bound.
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="standard") == pytest.approx(0.03)


@pytest.mark.parametrize("tag", ["vendor/fast", "vendor/turbo", "prime/fast", "vendor/flex"])
def test_a_tag_name_is_never_a_tier(endpoint_catalog, tag):
    rows, _ = endpoint_catalog
    rows[:] = [_endpoint(tag, "0.00001", "0.00004")]  # service_tier null: the record's own word is Standard
    assert get_pricing(provider="openrouter", model="vendor/tier-model")[tag].source["processing"] == "standard"
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="fast") == pytest.approx(0.03)


@pytest.mark.parametrize("route", ["vendor/tier-model:nitro", "vendor/tier-model:floor",
                                   "openrouter::vendor/tier-model:nitro", "openrouter@team::vendor/tier-model"])
def test_pool_shortcuts_and_route_spellings_price_the_models_own_endpoints(endpoint_catalog, route):
    _, request = endpoint_catalog
    assert estimate_cost_optional(route, 1000, 500, processing_mode="priority") == pytest.approx(0.0115)
    request.assert_called_once_with("https://openrouter.ai/api/v1/models/vendor/tier-model/endpoints", timeout=5.0)


@pytest.mark.parametrize("route", ["unknown::private/model", "private/model::x", "~vendor/model",
                                   "vendor/model (local)", "openai-compatible::vendor/tier-model"])
def test_no_private_or_foreign_route_reaches_the_public_endpoint_list(endpoint_catalog, route):
    from ouroboros.llm_pricing import fetch_openrouter_endpoint_pricing, openrouter_endpoint_slug

    _, request = endpoint_catalog
    assert openrouter_endpoint_slug(route) == ""
    assert fetch_openrouter_endpoint_pricing(route) == {}
    assert estimate_cost_optional(route, 1000, 500, provider="openrouter", processing_mode="fast") is None
    request.assert_not_called()


def test_a_missing_potential_tariff_makes_the_bound_unknown(endpoint_catalog):
    rows, _ = endpoint_catalog
    rows[3]["pricing"].pop("completion")
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority") is None
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="default") is None
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="flex") == pytest.approx(0.0025)


@pytest.mark.parametrize("mode", ["unknown", "auto", "unsupported"])
def test_unknown_processing_never_uses_an_ordinary_model_price(endpoint_catalog, mode):
    _, request = endpoint_catalog
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode=mode) is None
    request.assert_not_called()


@pytest.mark.parametrize("provider", ["openai", "anthropic", "cloudru"])
def test_direct_processing_does_not_borrow_openrouter_tariffs(endpoint_catalog, provider):
    _, request = endpoint_catalog
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, provider=provider, processing_mode="priority") is None
    request.assert_not_called()


def test_endpoint_tiers_keep_literal_cache_prices_and_original_precision(endpoint_catalog):
    rows, _ = endpoint_catalog
    rows[:] = [_endpoint("vendor", input_cache_read="0.0000001", input_cache_write="0.000003",
        input_cache_write_1h="0.000007", discount=0.9,
        overrides=[{"min_prompt_tokens": 2000, "prompt": "0.000003", "input_cache_write_1h": "0.000009"}])]
    cache = {"cached_tokens": 100, "cache_write_tokens": 500, "prompt_cache_ttl": "1h",
             "cache_write_tokens_by_ttl": {"5m": 200, "1h": 300}}
    assert estimate_cost_optional("vendor/tier-model", 1000, 100, cache_usage=cache,
                                  processing_mode="default") == pytest.approx(0.00431)
    assert estimate_cost_optional("vendor/tier-model", 2000, 100, cache_usage=cache,
                                  processing_mode="default") == pytest.approx(0.00631)
    assert estimate_cost_optional("vendor/tier-model", 2001, 100, cache_usage=cache,
                                  processing_mode="default") == pytest.approx(0.008313)
    schedule = get_pricing(provider="openrouter", model="vendor/tier-model")["vendor"]
    assert schedule.cache_write_1h == 7 and schedule.tiers[0][1].cache_write_1h == 9
    assert schedule.source == {"provider": "openrouter", "model": "vendor/tier-model", "endpoint_tag": "vendor",
        "service_tier": None, "processing": "standard", "price": {"input": 2.0, "output": 8.0, "tiers": [
            {"min_prompt_tokens": 2000, "input": 3.0, "output": 8.0}]},
        "url": "https://openrouter.ai/api/v1/models/vendor/tier-model/endpoints", "status": 0,
        "supported_parameters": ["temperature"]}


def test_endpoint_rows_keep_their_declared_token_limits_beside_the_tariffs(endpoint_catalog):
    """The read that prices a model's endpoints also carries what each declares it accepts. ``max_prompt_tokens``
    caps the input and ``context_length`` is a total; an endpoint that declares neither adds nothing. The refusal
    path reads them through the same cache: one free fetch at a miss, none after, and a route without a catalogue
    declares nothing and fetches nothing."""
    from ouroboros.pricing import declared_token_limits

    rows, request = endpoint_catalog
    rows[0].update(context_length=1_000_000, max_prompt_tokens=983_616)
    rows[1].update(context_length=1_000_000, max_prompt_tokens=None)
    rows[2].update(context_length=262_144)
    limits = declared_token_limits("openrouter", "vendor/tier-model")
    rows[2].update(max_prompt_tokens=1_000_000)  # one number, a total on an earlier row and an input cap here
    monkeypatch_rows = {tag: PricingSchedule((1.0, None, None, 2.0), source={key: row[key] for key in (
        "context_length", "max_prompt_tokens") if row.get(key) is not None}) for tag, row in (("a", rows[0]), ("b", rows[2]))}
    with patch("ouroboros.pricing.get_pricing", lambda **_route: monkeypatch_rows):
        both = declared_token_limits("openrouter", "vendor/tier-model")
    assert both[1_000_000] == ("input", "the endpoint catalogue (b max_prompt_tokens)")  # the input reading sheds less
    assert both[262_144][0] == "total" and both[983_616][0] == "input"
    rows[2].update(max_prompt_tokens=None)
    assert limits == {983_616: ("input", "the endpoint catalogue (vendor max_prompt_tokens)"),
                      1_000_000: ("total", "the endpoint catalogue (vendor context_length)"),
                      262_144: ("total", "the endpoint catalogue (vendor/fast context_length)")}
    assert declared_token_limits("openrouter", "openrouter::vendor/tier-model") == limits  # the route's other spelling
    request.assert_called_once()
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="default") == pytest.approx(0.008)
    assert get_pricing(provider="openrouter", model="vendor/tier-model")["other/region"].source.keys() == {
        "provider", "model", "endpoint_tag", "service_tier", "processing", "price", "url", "status",
        "supported_parameters"}  # no token limit declared; the fields it accepts, which ``require_parameters`` reads
    assert declared_token_limits("anthropic", "claude-fixture") == {} == declared_token_limits("openai-compatible", "vendor/tier-model")
    assert declared_token_limits("openrouter", "vendor/unlisted") == {}  # an endpoint list for another id certifies nothing
    assert request.call_count == 2


def test_missing_exact_hour_cache_rate_does_not_use_the_legacy_multiplier(endpoint_catalog):
    rows, _ = endpoint_catalog
    rows[:] = [_endpoint("vendor", input_cache_write="0.000003")]
    assert estimate_cost_optional("vendor/tier-model", 1000, 100, processing_mode="default",
                                  cache_usage={"cache_write_tokens": 500, "prompt_cache_ttl": "1h"}) is None
    assert estimate_cost_optional("vendor/tier-model", 1000, 100, processing_mode="default",
                                  cache_usage={"cached_tokens": 1}) is None


def test_tiny_endpoint_prices_are_not_rounded_into_free_work(endpoint_catalog):
    rows, _ = endpoint_catalog
    rows[:] = [_endpoint("vendor", "0.000000000123456789", "0.000000000234567891")]
    cost = estimate_cost_optional("vendor/tier-model", 1, 1, processing_mode="default")
    assert cost == pytest.approx(0.000000000358024680, rel=1e-12, abs=0)


@pytest.mark.parametrize("value", [True, "nan", "unknown"])
def test_invalid_endpoint_rates_remain_unknown(endpoint_catalog, value):
    rows, _ = endpoint_catalog
    rows[3]["pricing"]["prompt"] = value
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="default") is None


def test_endpoint_fetch_reuses_existing_cache_owner_without_fetching_all_models(endpoint_catalog):
    _, request = endpoint_catalog
    for mode in ("priority", "flex", "default"):
        assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode=mode) is not None
    request.assert_called_once()
    import ouroboros.pricing as pricing
    assert set(pricing._cached_pricing) == {("openrouter", "vendor/tier-model")}
    assert estimate_cost_optional("vendor/other-model", 1000, 500, processing_mode="priority",
                                  allow_live_fetch=False) is None


def test_expired_endpoint_prices_are_unknown_until_the_shared_cache_refreshes(endpoint_catalog, monkeypatch):
    import ouroboros.pricing as pricing
    rows, request = endpoint_catalog
    clock = [100.0]
    monkeypatch.setattr(pricing.time, "time", lambda: clock[0])
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority") is not None
    clock[0] += 21601
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority", allow_live_fetch=False) is None
    rows.clear()
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority") is None
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority") is None
    assert request.call_count == 2


def test_incomplete_endpoint_pool_retries_after_the_existing_short_cooldown(endpoint_catalog, monkeypatch):
    import ouroboros.pricing as pricing

    rows, request = endpoint_catalog
    clock = [100.0]
    monkeypatch.setattr(pricing.time, "time", lambda: clock[0])
    rows.append({"tag": "unbound"})
    model = "vendor/tier-model"
    assert estimate_cost_optional(model, 1000, 500, processing_mode="priority") is None
    rows.pop()
    clock[0] += 29
    assert estimate_cost_optional(model, 1000, 500, processing_mode="priority") is None
    clock[0] += 2
    assert estimate_cost_optional(model, 1000, 500, processing_mode="priority") == pytest.approx(0.0115)
    assert request.call_count == 2


def test_a_reader_that_may_fetch_joins_the_read_in_flight_and_one_that_may_not_answers_at_once(monkeypatch):
    """#5062: a caller allowed to read that meets a read of the same key in flight waits for it and prices from its
    rows (never an unknown it could have joined); a caller that may not read keeps its immediate answer."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from ouroboros import llm_pricing

    entered, release = Event(), Event()
    calls = []
    schedule = PricingSchedule((2.0, None, None, 8.0), source={"service_tier": None, "processing": "standard"})
    def fetch(model, **kwargs):
        calls.append(model)
        entered.set()
        assert release.wait(5)
        return {"vendor": schedule}
    monkeypatch.setattr(llm_pricing, "fetch_openrouter_endpoint_pricing", fetch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(estimate_cost_optional, "vendor/tier-model", 1000, 500, processing_mode="default")
        try:
            assert entered.wait(2)
            joined = pool.submit(estimate_cost_optional, "vendor/tier-model", 1000, 500, processing_mode="default")
            assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="default",
                                          allow_live_fetch=False) is None
            time.sleep(0.2)
            assert not joined.done()  # waiting for the read in flight, not answering unknown
        finally:
            release.set()
        assert first.result() == pytest.approx(0.006) and joined.result() == pytest.approx(0.006)
    assert calls == ["vendor/tier-model"]


def test_a_failed_read_wakes_its_waiters_and_releases_its_claim(monkeypatch):
    """The read's owner releases its claim and wakes every waiter whatever happened: a raising fetcher too. The second
    caller is waiting for the read when it fails and answers at once, not at the end of its own 5 s wait."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Condition, Event
    import ouroboros.pricing as pricing
    from ouroboros import llm_pricing

    entered, release, waiting = Event(), Event(), Event()

    class Watched(Condition):
        def wait(self, timeout=None):
            waiting.set()  # set under the lock: the read's owner can wake this caller only once it waits
            return super().wait(timeout)

    def fetch(model, **kwargs):
        entered.set()
        assert release.wait(5)
        raise RuntimeError("the catalog went away")
    monkeypatch.setattr(llm_pricing, "fetch_openrouter_endpoint_pricing", fetch)
    monkeypatch.setattr(pricing, "_pricing_lock", Watched())
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(estimate_cost_optional, "vendor/tier-model", 1000, 500, processing_mode="default")
        assert entered.wait(2)
        joined = pool.submit(estimate_cost_optional, "vendor/tier-model", 1000, 500, processing_mode="default")
        assert waiting.wait(2) and not joined.done()  # it joined the read in flight
        release.set()
        assert first.result(timeout=2) is None
        assert joined.result(timeout=1) is None  # woken by the failed read, well inside its 5 s wait
    assert pricing._pricing_fetch_in_progress == set()


@pytest.mark.parametrize("published", [True, False], ids=["published-as-the-wait-ends", "unfinished-at-the-deadline"])
def test_a_joiner_decides_on_what_is_stored_when_its_wait_ends(monkeypatch, published):
    """J (#5062): the read's owner stores a free row just as the joiner's wait times out (it holds the lock at its
    notify until the joiner's deadline has passed), so the joiner looks at the entry under the reacquired lock and both
    callers admit on one read. A read still unfinished at the deadline leaves the joiner unknown. One read each way."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Condition, Event
    import ouroboros.pricing as pricing
    from ouroboros import llm_pricing

    entered, release, waiting, published_rows, resume = Event(), Event(), Event(), Event(), Event()
    calls = []

    class PausedAtPublication(Condition):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(timeout)

        def notify_all(self):
            published_rows.set()  # stored; this lock stays held, so the joiner cannot look before its deadline
            assert resume.wait(5)
            super().notify_all()

    def fetch(model, **kwargs):
        calls.append(model)
        entered.set()
        assert release.wait(5)
        return {"vendor": _tariff(_FREE)}

    def zero():
        return pricing.zero_tariff("vendor/tier-model", provider="openrouter", processing_mode="ordinary",
                                   allow_live_fetch=True)
    monkeypatch.setattr(llm_pricing, "fetch_openrouter_endpoint_pricing", fetch)
    monkeypatch.setattr(pricing, "_pricing_lock", PausedAtPublication())
    monkeypatch.setattr(pricing, "_FETCH_TIMEOUT_SEC", 0.3)  # the joiner's deadline, scaled
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(zero)
        try:
            assert entered.wait(2)
            joined = pool.submit(zero)
            assert waiting.wait(2)  # it joined the read in flight
            if published:
                release.set()
                assert published_rows.wait(2)
            time.sleep(0.6)  # past the joiner's deadline
        finally:
            release.set()
            resume.set()
        answers = first.result(timeout=5), joined.result(timeout=5)
    assert calls == ["vendor/tier-model"]
    assert answers == ((True, True) if published else (True, None))


def test_a_joiner_back_on_the_lock_past_its_deadline_starts_no_read_of_its_own(monkeypatch):
    """J (#5062, third review): a pricing-warm thread that fails to start releases its claim and wakes the joiners of
    its read with no retry cooldown. A joiner woken in time that gets the lock back only past its deadline (the clock
    passes it while the waker still holds the lock) starts no read of its own and answers as a timed-out joiner: a
    provider's cached rows, nothing under ``require_fresh`` or for an endpoint list. Woken before its deadline, the
    same joiner still reads once."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Condition, Event
    from types import SimpleNamespace
    import ouroboros.pricing as pricing
    from ouroboros.llm_pricing import openrouter_endpoint_slug

    clock, reads, waiting = [100.0], [], Event()
    stale, current = {"vendor/model": (1.0, None, None, 2.0)}, {"vendor/model": (0.0, None, None, 0.0)}

    class Waker(Condition):
        late = False  # the clock passes the joiner's deadline before the waker lets the lock go

        def wait(self, timeout=None):
            waiting.set()  # set under the lock: the waker can wake this joiner only once it waits
            return super().wait(timeout)

        def notify_all(self):
            super().notify_all()
            if self.late:
                clock[0] += 2 * pricing._FETCH_TIMEOUT_SEC

    def fetch(provider, route_model=""):
        reads.append(route_model or provider)
        return {"vendor": _tariff(_FREE)} if route_model else dict(current)

    def joined(read, *, late, processing_mode=""):
        """``read``'s answer as the joiner of a warm read whose thread fails to start, and the reads it started."""
        _forget_prices()
        for key, rows in (("openrouter", stale), (("openrouter", openrouter_endpoint_slug("vendor/model")),
                                                  {"vendor": _tariff(_FREE)})):
            pricing._cached_pricing[key], pricing._pricing_fetched_at[key] = rows, time.time() - 7 * 86400  # expired
        reads.clear()
        waiting.clear()
        lock.late, answers = late, []

        class FailsToStart:  # the warm read's thread, refused by the platform once a joiner waits for its read
            def __init__(self, **_kwargs):
                pass

            def start(self):
                answers.append(pool.submit(read))
                waiting.wait(5)
                raise RuntimeError("can't start new thread")

        monkeypatch.setattr(pricing, "threading", SimpleNamespace(Thread=FailsToStart))
        assert pricing.tariff_read_pending("vendor/model", provider="openrouter", processing_mode=processing_mode,
                                           warm=True) is False
        assert waiting.is_set()  # it joined the read in flight
        return answers[0].result(timeout=10), list(reads)

    lock = Waker()
    monkeypatch.setattr(pricing, "_pricing_lock", lock)
    monkeypatch.setattr(pricing, "time", SimpleNamespace(time=time.time, monotonic=lambda: clock[0]))
    monkeypatch.setattr(pricing, "_fetch_live_rows", fetch)
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert [joined(lambda: get_pricing(provider="openrouter"), late=True),
                joined(lambda: get_pricing(provider="openrouter", require_fresh=True), late=True),
                joined(lambda: get_pricing(provider="openrouter", model="vendor/model"), late=True,
                       processing_mode="ordinary")] == [(stale, []), ({}, []), ({}, [])]
        assert joined(lambda: get_pricing(provider="openrouter"), late=False) == (current, ["openrouter"])


def _hold_endpoints(model, rows):
    """This process holds ``model``'s endpoint list fresh (``rows``: tag -> schedule), as a completed read leaves it."""
    import time
    import ouroboros.pricing as pricing
    from ouroboros.llm_pricing import openrouter_endpoint_slug

    key = ("openrouter", openrouter_endpoint_slug(model))
    pricing._cached_pricing[key] = rows
    pricing._pricing_fetched_at[key] = time.time()


def _tariff(rates, tier="standard", *, tiers=(), hour=None, **source):
    return PricingSchedule(rates, tiers, cache_write_1h=hour,
                           source={"endpoint_tag": "vendor", "service_tier": None, "processing": tier, **source})


_FREE = (0.0, None, None, 0.0)  # a real ``:free`` row: no cache meter it never bills


@pytest.mark.parametrize("rows,mode,expected", [
    pytest.param({"a": _tariff(_FREE), "b": _tariff(_FREE, "economy")}, "ordinary", True, id="all-zero-pool"),
    pytest.param({"a": _tariff(_FREE), "b": _tariff((0.0, None, None, 0.000001))}, "ordinary", False,
                 id="one-positive-endpoint"),
    pytest.param({"a": _tariff(_FREE, tiers=((128_000, (1.0, None, None, 2.0)),))}, "ordinary", False,
                 id="short-free-long-paid"),
    pytest.param({"a": _tariff(_FREE), "b": _tariff(_FREE, unpriced="per-request fee")}, "ordinary", None,
                 id="unpriced-endpoint"),
    pytest.param({"a": _tariff((0.0, None, None, None))}, "ordinary", None, id="unknown-output-rate"),
    pytest.param({"a": _tariff(_FREE), "b": _tariff((3.0, None, None, 9.0), "fast")}, "default", True,
                 id="a-paid-tier-outside-the-pool"),
    pytest.param({"a": _tariff(_FREE), "b": _tariff((3.0, None, None, 9.0), "fast")}, "ordinary", False,
                 id="ordinary-bounds-every-tier"),
])
def test_zero_tariff_reads_every_row_the_estimate_may_bill(rows, mode, expected):
    """#5062: True only when every row the request may be billed by bills $0 at every prompt length; any positive
    rate is False; an unpriced row or an unknown rate the request bills is None."""
    from ouroboros.pricing import zero_tariff

    _hold_endpoints("vendor/free-model", rows)
    assert zero_tariff("vendor/free-model", provider="openrouter", processing_mode=mode,
                       routing_pinned=False) is expected


def test_zero_tariff_follows_the_exclusive_boundary_the_pool_and_the_charge_share():
    """#5144: the Flex pool selects by the charge's own rates (``pricing_at_prompt``; OpenRouter's ``min_prompt_tokens``
    is exclusive, so a band begins one token past its threshold). Astra's case (Flex always $0; a Standard endpoint paid
    at base, $0 in its band past 64 tokens, paid again past 65) is free at every length now: Standard joins the pool
    only at 65 tokens, where it bills $0. A paid band that begins one token past a threshold is found, and the
    estimate draws the same line."""
    from ouroboros.pricing import zero_tariff

    standard = _tariff((1.0, None, None, 1.0), tiers=((64, (0.0, 0.0, 0.0, 0.0)), (65, (1.0, None, None, 1.0))))
    _hold_endpoints("vendor/boundary", {"flex": _tariff((0.0, 0.0, 0.0, 0.0), "economy"), "standard": standard})
    flex = {"processing_mode": "flex", "routing_pinned": False}
    assert zero_tariff("vendor/boundary", provider="openrouter", **flex) is True
    assert {estimate_cost_optional("vendor/boundary", prompt, 10, allow_live_fetch=False, **flex)
            for prompt in (10, 64, 65, 66)} == {0.0}
    _hold_endpoints("vendor/late-paid", {"a": _tariff(_FREE, tiers=((64, (1.0, None, None, 1.0)),))})
    standard_only = {"processing_mode": "default", "routing_pinned": False}
    assert estimate_cost_optional("vendor/late-paid", 64, 10, allow_live_fetch=False, **standard_only) == 0.0
    assert estimate_cost_optional("vendor/late-paid", 65, 10, allow_live_fetch=False, **standard_only) > 0
    assert zero_tariff("vendor/late-paid", provider="openrouter", **standard_only) is False


def test_zero_tariff_meets_the_reservations_media_gate(endpoint_catalog):
    """#5144's media rules reach the zero test through the estimate's own selection (#5062), so the door and the
    reservation read one evidence: a $0 text tariff stating a conditional media meter stays free for a text-only
    request and is unknown for one carrying non-text input (the reservation's bound agrees both ways); a media-metered
    tariff the classifier calls "Price unknown" is unknown whatever the request, in the endpoint list and in the model
    catalog, where it also leaves a free endpoint list unknown for non-text input."""
    import time
    import ouroboros.pricing as pricing
    from ouroboros import usage_accounting as ua
    from ouroboros.llm_pricing import openrouter_pricing_rows
    from ouroboros.pricing import zero_tariff

    shape = {"provider": "openrouter", "processing_mode": "default", "routing_pinned": False}
    _hold_endpoints("vendor/free-vision", {"a": _tariff(_FREE, conditional_charges=["image"])})
    assert zero_tariff("vendor/free-vision", **shape) is True
    assert zero_tariff("vendor/free-vision", has_nontext_input=True, **shape) is None
    for nontext, bound in ((False, 0.0), (True, None)):
        request = ua.AttemptRequest(model="vendor/free-vision", provider="openrouter", task_id="t",
                                    prompt_tokens_estimate=1000, max_completion_tokens=100,
                                    submitted_processing_mode="default", provider_routing_pinned=False,
                                    has_nontext_input=nontext, allow_live_fetch=False)
        assert ua._reservation_cost(request) == bound
    rows, _ = endpoint_catalog
    for row in rows:
        row["pricing"] = {"prompt": "0", "completion": "0", "image": "0.02"}
    listed = get_pricing(provider="openrouter", model="vendor/tier-model")
    assert listed and all(row.source.get("unpriced") for row in listed.values())
    assert zero_tariff("vendor/tier-model", **shape) is None
    catalog = openrouter_pricing_rows([
        {"id": "vendor/free-img", "pricing": {"prompt": "0", "completion": "0", "image": "0.02"}},
        {"id": "vendor/free-text", "pricing": {"prompt": "0", "completion": "0"}}])
    pricing._cached_pricing["openrouter"], pricing._pricing_fetched_at["openrouter"] = catalog, time.time()
    assert zero_tariff("vendor/free-img", provider="openrouter") is None
    assert zero_tariff("vendor/free-text", provider="openrouter") is True
    _hold_endpoints("vendor/free-img", {"a": _tariff(_FREE)})
    assert zero_tariff("vendor/free-img", **shape) is True
    assert zero_tariff("vendor/free-img", has_nontext_input=True, **shape) is None


def test_zero_tariff_without_a_complete_fresh_catalog_is_unknown(monkeypatch):
    """A partial endpoint list, a missing one and a provider catalog past its TTL prove nothing (None); a display
    still reads the stale provider catalog it holds."""
    import time
    import ouroboros.pricing as pricing
    from ouroboros.pricing import PartialEndpointCatalog, zero_tariff

    key = ("openrouter", "vendor/partial")
    pricing._cached_pricing[key] = PartialEndpointCatalog({"a": _tariff(_FREE)})
    pricing._pricing_retry_after[key] = time.time() + 30
    assert zero_tariff("vendor/partial", provider="openrouter", processing_mode="ordinary") is None
    assert zero_tariff("vendor/never-read", provider="openrouter", processing_mode="ordinary") is None
    pricing._cached_pricing["cloudru"] = {"cloudru/free": (0.0, 0.0, 0.0, 0.0)}
    pricing._pricing_fetched_at["cloudru"] = time.time()
    assert zero_tariff("cloudru::free", provider="cloudru") is True
    pricing._pricing_fetched_at["cloudru"] = time.time() - pricing._pricing_ttl_sec() - 1
    assert zero_tariff("cloudru::free", provider="cloudru") is None
    assert get_pricing(provider="cloudru", allow_live_fetch=False) == {"cloudru/free": (0.0, 0.0, 0.0, 0.0)}
    assert zero_tariff("some-model", provider="local") is True


@pytest.mark.parametrize("cache_ttl", ["5m", "1h"])
def test_a_zero_tariff_is_a_zero_reservation_at_every_band_floor(monkeypatch, cache_ttl):
    """Equivalence: where ``zero_tariff`` says True, the reservation's own bound is $0.00 at every band floor and both
    cache lifetimes (an ``anthropic/`` prompt is reserved as cache reads and writes, ``reservation_cache_usage``)."""
    from ouroboros import usage_accounting as ua
    from ouroboros._usage_cache_splits import reservation_cache_write
    from ouroboros.pricing import zero_tariff

    zero = (0.0, 0.0, 0.0, 0.0)
    band = PricingSchedule(zero, cache_write_1h=0.0, source={"endpoint_tag": "vendor", "processing": "standard"})
    rows = {"a": _tariff(zero, hour=0.0, tiers=((1000, band), (32_000, band))),
            "b": _tariff(zero, "economy", hour=0.0)}
    _hold_endpoints("anthropic/claude-free", rows)
    for prompt in (0, 1, 1000, 1001, 32_000, 32_001, 200_000):
        for fields in ({"estimate_ordinary_pool": True},
                       {"submitted_processing_mode": "default", "provider_routing_pinned": False}):
            request = ua.AttemptRequest(model="anthropic/claude-free", provider="openrouter", task_id="t",
                                        prompt_tokens_estimate=prompt, max_completion_tokens=4096,
                                        prompt_cache_ttl=cache_ttl, allow_live_fetch=False, **fields)
            mode = "ordinary" if request.estimate_ordinary_pool else request.submitted_processing_mode
            assert zero_tariff(request.model, provider="openrouter", processing_mode=mode, routing_pinned=False,
                               cache_ttl=reservation_cache_write(request)) is True
            assert ua._reservation_cost(request) == 0.0, (prompt, fields)
    hourly_unknown = {"a": _tariff(zero, hour=None)}  # the hour's write is a class this request bills
    _hold_endpoints("anthropic/claude-free", hourly_unknown)
    assert zero_tariff("anthropic/claude-free", provider="openrouter", processing_mode="ordinary",
                       cache_ttl="1h") is None
    assert zero_tariff("anthropic/claude-free", provider="openrouter", processing_mode="ordinary",
                       cache_ttl="5m") is True


def test_a_loop_door_warms_a_cold_tariff_off_its_thread_and_reads_nothing_itself(monkeypatch):
    """The asking thread claims a cold key at once (pending this tick) and one short-lived thread reads it; a second
    ask starts no second read; a completed read with no rows leaves the price unknown and is not read again inside
    its retry cooldown; a fresh tariff is not pending."""
    import threading
    import time
    from threading import Event
    import ouroboros.pricing as pricing
    from ouroboros import llm_pricing
    from ouroboros.pricing import tariff_read_pending, zero_tariff

    release, readers = Event(), []
    answers = [{"vendor": _tariff(_FREE)}, {}]
    def fetch(model, **kwargs):
        readers.append(threading.current_thread().name)
        assert release.wait(5)
        return answers.pop(0)
    monkeypatch.setattr(llm_pricing, "fetch_openrouter_endpoint_pricing", fetch)
    shape = {"provider": "openrouter", "processing_mode": "ordinary"}

    def settled():
        for _ in range(500):
            if not pricing._pricing_fetch_in_progress:
                return True
            time.sleep(0.01)
        return False

    assert zero_tariff("vendor/free-model", **shape) is None  # cache only
    assert tariff_read_pending("vendor/free-model", **shape) is False  # nothing in flight, nothing started
    assert tariff_read_pending("vendor/free-model", warm=True, **shape) is True
    assert tariff_read_pending("vendor/free-model", warm=True, **shape) is True  # the same read
    release.set()
    assert settled() and readers == ["pricing-warm"]
    assert zero_tariff("vendor/free-model", **shape) is True
    assert tariff_read_pending("vendor/free-model", warm=True, **shape) is False  # fresh: nothing to read
    assert tariff_read_pending("vendor/other-model", warm=True, **shape) is True
    assert settled() and readers == ["pricing-warm", "pricing-warm"]
    assert zero_tariff("vendor/other-model", **shape) is None  # read, no rows: unknown
    assert tariff_read_pending("vendor/other-model", warm=True, **shape) is False  # its retry cooldown holds
    assert len(readers) == 2


def test_empty_mode_uses_the_published_price_for_each_cache_tier():
    with patch("ouroboros.llm.fetch_openrouter_pricing", return_value={"vendor/model": (2.0, None, 3.0, 8.0)}):
        assert estimate_cost_optional("vendor/model", 1000, 100,
            cache_usage={"cache_write_tokens": 500, "prompt_cache_ttl": "1h"}) is None
        assert estimate_cost_optional("vendor/model", 1000, 100,
            cache_usage={"cache_write_tokens": 500, "prompt_cache_ttl": "5m"}) == pytest.approx(0.0033)


@pytest.mark.parametrize("charge", [
    {"request": "0.01"}, {"internal_reasoning": "0.00002"},
    {"future_billable_unit": "0.03"},
    {"image": "-0.01"},  # negative meter is never free
    {"overrides": [{"min_prompt_tokens": 2000, "request": "0.01"}]},
    {"overrides": [{"min_prompt_tokens": 2000, "internal_reasoning": "0.00002"}]},  # a tier's own reasoning rate
    {"request": "free?"}, {"request": "inf"},  # an unreadable or non-finite fee is no free one
    {"overrides": [{"min_prompt_tokens": 2000, "internal_reasoning": "n/a"}]},
])
def test_a_charge_token_rates_cannot_carry_keeps_the_bound_unknown(endpoint_catalog, charge):
    """An unconditional fee, distinct reasoning rate, negative or unknown meter keeps the bound unknown,
    while published base rates still prove it outside Flex's pool."""
    rows, _ = endpoint_catalog
    rows[3]["pricing"].update(charge)
    source = get_pricing(provider="openrouter", model="vendor/tier-model")["other/region"].source
    assert source["unpriced"] is True and "price" not in source and source["processing"] == "standard"  # its tier stays
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="standard") is None
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="economy") == pytest.approx(0.0025)
    rows[3]["pricing"].update(prompt="0.0000005", completion="0.000003")  # now Flex may land on it: unknown
    _forget_prices()
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="economy") is None


@pytest.mark.parametrize("charge,expected_meters", [
    ({"web_search": "0.01"}, ["web_search"]),
    ({"image": "0.02", "audio": "0.001"}, ["audio", "image"]),
    ({"overrides": [{"min_prompt_tokens": 2000, "image_token": "0.000003"}]}, ["image_token"]),
])
def test_conditional_opt_in_meters_price_text_calls_and_record_conditional_charges(endpoint_catalog, charge, expected_meters):
    """Opt-in add-on and media meters leave text-only tariffs priced (unified across catalog, endpoints and reservations)
    and publish ``conditional_charges`` so send-time modality/add-on guards and Vision UI fail closed."""
    from ouroboros.llm_pricing import openrouter_catalog_price, openrouter_price_row
    from ouroboros.pricing import endpoint_processing, wrapup_screen_bound

    rows, _ = endpoint_catalog
    rows[3]["pricing"].update(charge)
    catalog = get_pricing(provider="openrouter", model="vendor/tier-model")
    source = catalog["other/region"].source
    assert "unpriced" not in source
    assert source["conditional_charges"] == expected_meters
    assert source["price"] == openrouter_catalog_price({"id": "other/region", "pricing": rows[3]["pricing"]})
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="standard") is not None
    listed = {ep["tag"]: ep for ep in endpoint_processing(catalog)["endpoints"]}
    assert listed["other/region"]["conditional_charges"] == expected_meters
    # Model-level row rejects unconditional fees on the same classifier and keeps conditional_charges.
    assert openrouter_price_row({"id": "vendor/m", "pricing": {"prompt": "0.000003", "completion": "0.000015", "request": "0.01"}}) is None
    row = openrouter_price_row({"id": "vendor/m", "pricing": {"prompt": "0.000003", "completion": "0.000015", **charge}})
    assert row is not None and row.source["conditional_charges"] == expected_meters
    # Free-input ($0) output-priced row with conditional meters sends wrapup_screen_bound to candidate inspection (inf).
    for ep in rows:
        ep["pricing"] = {"prompt": "0", "completion": "0.00001", **charge}
    _forget_prices()
    assert wrapup_screen_bound("vendor/tier-model", "default", 1000, routing_pinned=False) == float("inf")


def test_flex_pool_uses_exclusive_prompt_threshold_and_free_discount_is_not_paid_extra(endpoint_catalog):
    """``processing_pool`` uses ``pricing_at_prompt`` (exclusive ``>``), and ``discount`` is metadata on $0/$0 models."""
    from ouroboros.llm_pricing import classify_openrouter_tariff
    from ouroboros.pricing import processing_pool

    assert classify_openrouter_tariff({"prompt": "0", "completion": "0", "discount": "0.2"}) == ("", ())
    assert classify_openrouter_tariff({"prompt": "0", "completion": "0", "image": "0.01"})[0] == "unpriced"

    flex = PricingSchedule((1.5, None, None, 7.5), ((200_000, PricingSchedule((3.0, None, None, 15.0))),),
                           source={"processing": "economy"})
    std = PricingSchedule((3.0, None, None, 15.0), ((200_000, PricingSchedule((2.0, None, None, 10.0))),),
                          source={"processing": "standard"})
    # At exact threshold 200_000 (exclusive >), neither row enters its >200k band: std ($3/$15) > flex ($1.5/$7.5).
    assert processing_pool({"flex": flex, "std": std}, "economy", prompt_tokens=200_000) == [flex]
    # At 200_001, std drops to $2/$10 <= flex's $3/$15 band and enters the Flex pool.
    assert processing_pool({"flex": flex, "std": std}, "economy", prompt_tokens=200_001) == [flex, std]


@pytest.mark.parametrize("payload,expected_unknown", [
    ({"model": "google/gemini-4-neon", "messages": [{"role": "user", "content": "hello"}]}, False),
    ({"model": "google/gemini-4-neon", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}, False),
    ({"model": "google/gemini-4-neon", "web_search_options": {}}, True),
    ({"model": "google/gemini-4-neon", "extra_body": {"web_search_options": {}}}, True),
    ({"model": "google/gemini-4-neon", "extra_body": {"tools": [{"type": "openrouter:web_search"}]}}, True),
    ({"model": "google/gemini-4-neon", "modalities": ["text"]}, False),
    ({"model": "google/gemini-4-neon", "modalities": ["text", "image"]}, True),
    ({"model": "google/gemini-4-neon", "extra_body": {"image_config": {"aspect_ratio": "1:1"}}}, True),
    ({"model": "google/gemini-4-neon", "audio": {"voice": "alloy"}}, True),
    ({"model": "google/gemini-4-neon", "messages": [{"role": "tool", "content": [{"type": "tool_result", "content": [{"type": "text", "text": "ok"}]}]}]}, False),
])
def test_send_time_pricing_fields_fail_closed_on_addons_and_nontext_modalities(payload, expected_unknown):
    from ouroboros.transport_custody import attempt_pricing_fields

    target = {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "usage_model": "google/gemini-4-neon"}
    fields = attempt_pricing_fields(target, {**payload, "service_tier": "flex"})
    if expected_unknown:
        assert fields == {"force_unknown_reservation": True, "unpriced_add_on": True}
    else:
        assert "force_unknown_reservation" not in fields and "unpriced_add_on" not in fields


def test_send_time_nontext_input_evaluated_at_pricing_seam_cold_and_warm(monkeypatch):
    """Non-text OpenRouter input sets has_nontext_input and is checked against fetched endpoint conditional_charges
    at reservation AND settlement (cold workers, :nitro/:floor, endpoint-only surcharges fail closed; pure
    token-billed vision models keep linear token reservations and settlements)."""
    from pathlib import Path
    from ouroboros._usage_settlement import settlement_fields
    from ouroboros.pricing import PricingSchedule, estimate_cost_optional, openrouter_has_conditional_media, spend_coverage
    from ouroboros.transport_custody import attempt_pricing_fields
    from ouroboros.usage_accounting import AttemptRequest, AttemptReservation, _reservation_cost

    target = {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "usage_model": "google/gemini-4-neon"}
    image_payload = {
        "model": "google/gemini-4-neon", "service_tier": "default",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/a.png"}}]}],
    }
    tool_image_payload = {
        "model": "google/gemini-4-neon", "service_tier": "default",
        "messages": [{"role": "tool", "content": [{"type": "tool_result", "content": [{"type": "image", "source": {}}]}]}],
    }
    assert attempt_pricing_fields(target, image_payload) == {"has_nontext_input": True, "provider_routing_pinned": False}
    assert attempt_pricing_fields(target, tool_image_payload) == {"has_nontext_input": True, "provider_routing_pinned": False}
    # Cold worker: display_tariffs empty, live endpoint fetch returns conditional image surcharge -> reservation & settlement unknown.
    media_ep = PricingSchedule((1.0, None, None, 4.0), source={"processing": "standard", "conditional_charges": ["image"]})
    token_ep = PricingSchedule((1.0, None, None, 4.0), source={"processing": "standard", "conditional_charges": ["web_search"]})
    monkeypatch.setattr("ouroboros.pricing.display_tariffs", lambda provider: ({}, ""))
    monkeypatch.setattr("ouroboros.pricing.get_pricing", lambda provider=None, model=None, allow_live_fetch=True: {"ep1": media_ep})
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: {"ep1": media_ep})
    req_media = AttemptRequest(
        model="google/gemini-4-neon", provider="openrouter", prompt_tokens_estimate=1000,
        max_completion_tokens=1000, submitted_processing_mode="default", has_nontext_input=True,
        provider_routing_pinned=False,
    )
    assert _reservation_cost(req_media) is None
    res_media = AttemptReservation("a1", Path("."), "google/gemini-4-neon", "openrouter", None,
                                   submitted_processing_mode="default", has_nontext_input=True)
    settled = settlement_fields(res_media, {"prompt_tokens": 1000, "completion_tokens": 1000, "service_tier": "default"},
                                cost_usd=None, cost_final=False, estimate_cost_optional=estimate_cost_optional)
    assert settled["cost_usd"] is None
    # :nitro/:floor shortcuts resolve against /models display tariffs too.
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: {})
    monkeypatch.setattr("ouroboros.pricing.display_tariffs", lambda provider: ({"google/gemini-4-neon": media_ep}, ""))
    assert openrouter_has_conditional_media("google/gemini-4-neon:nitro") is True
    assert openrouter_has_conditional_media("google/gemini-4-neon:floor") is True
    # Vision spend_coverage surfaces conditional-media OpenRouter models as unknown under spending limits.
    cov = spend_coverage({"OPENROUTER_API_KEY": "sk-or-test", "OUROBOROS_MODEL": "google/gemini-4-neon",
                          "OUROBOROS_MODEL_VISION": "google/gemini-4-neon"})
    assert "Vision" in cov[0]
    # Pure token-billed vision model (no media meters in conditional_charges) keeps real token reservation & settlement!
    monkeypatch.setattr("ouroboros.pricing.get_pricing", lambda provider=None, model=None, allow_live_fetch=True: {"ep1": token_ep})
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: {"ep1": token_ep})
    req_token = AttemptRequest(
        model="google/gemini-token-vision", provider="openrouter", prompt_tokens_estimate=1000,
        max_completion_tokens=1000, submitted_processing_mode="default", has_nontext_input=True,
        provider_routing_pinned=False,
    )
    assert _reservation_cost(req_token) == pytest.approx(0.005)
    assert estimate_cost_optional("google/gemini-token-vision", 1000, 1000, provider="openrouter",
                                  processing_mode="default", has_nontext_input=True) == pytest.approx(0.005)
    # Non-text output or web_search add-on still fails closed unconditionally at attempt_pricing_fields.
    assert attempt_pricing_fields(target, {**image_payload, "modalities": ["text", "image"]}) == {
        "force_unknown_reservation": True, "unpriced_add_on": True,
    }
    assert attempt_pricing_fields(target, {**image_payload, "web_search_options": {}}) == {
        "force_unknown_reservation": True, "unpriced_add_on": True,
    }


def test_openrouter_conditional_media_duplicates_model_level_and_post_send_consistency(monkeypatch):
    """PartialEndpointCatalog.duplicates raw dicts, model-level conditional media on tiered calls,
    and post-send multimodal normalization all stay consistent without breaking token-billed vision."""
    from ouroboros.pricing import (
        PartialEndpointCatalog, PricingSchedule, estimate_cost_optional, normalize_usage_cost,
        openrouter_has_conditional_media,
    )
    from ouroboros.request_wire_recovery import note_wire_send_succeeded

    # 1. PartialEndpointCatalog.duplicates holds raw summary dicts (no .source) — media meter still detected.
    token_ep = PricingSchedule((1.0, None, None, 4.0), source={"processing": "standard"})
    partial_media = PartialEndpointCatalog(
        rows={"ep1": token_ep},
        duplicates=({"tag": "ep2", "pricing": {"prompt": "0.000001", "completion": "0.000004", "image": "0.002"}},),
    )
    partial_token = PartialEndpointCatalog(
        rows={"ep1": token_ep},
        duplicates=({"tag": "ep2", "pricing": {"prompt": "0.000001", "completion": "0.000004"}},),
    )
    monkeypatch.setattr("ouroboros.pricing.display_tariffs", lambda provider: ({}, ""))
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: partial_media)
    assert openrouter_has_conditional_media("google/gemini-4-neon") is True
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: partial_token)
    assert openrouter_has_conditional_media("google/gemini-token-vision") is False

    # 2. Model-level conditional media gates tiered processing_mode when has_nontext_input=True,
    #    even if an endpoint row omitted the media key; text-only still prices linearly.
    media_model = PricingSchedule((1.0, None, None, 4.0), source={"conditional_charges": ["image"]})
    monkeypatch.setattr("ouroboros.pricing.display_tariffs",
                        lambda provider: ({"google/gemini-4-neon": media_model}, ""))
    monkeypatch.setattr("ouroboros.pricing.get_pricing",
                        lambda provider=None, model=None, allow_live_fetch=True: {"ep1": token_ep})
    assert estimate_cost_optional("google/gemini-4-neon", 1000, 1000, provider="openrouter",
                                  processing_mode="default", has_nontext_input=True) is None
    assert estimate_cost_optional("google/gemini-4-neon", 1000, 1000, provider="openrouter",
                                  processing_mode="default", has_nontext_input=False) == pytest.approx(0.005)

    # 3. Post-send multimodal OpenRouter normalization (cold endpoint cache, provider omits cost):
    #    marks provider_reported_cost_only so neither llm_openai_compatible nor normalize_usage_cost invents a text price.
    from ouroboros.llm import LLMClient
    from ouroboros.usage_accounting import PhysicalAttemptCapture

    target = {
        "provider": "openrouter", "base_url": "https://openrouter.ai/api/v1",
        "resolved_model": "google/gemini-4-neon", "usage_model": "google/gemini-4-neon",
    }
    cap = PhysicalAttemptCapture(attempt_id="a-media", provider="openrouter", model="google/gemini-4-neon",
                                 state="settled", candidate_measurement_kind="canonical_json_v1",
                                 candidate_raw_sha256="x")
    note_wire_send_succeeded(cap, target, unpriced_add_on=False, has_nontext_input=True)
    assert target["received_has_nontext_input"] is True
    monkeypatch.setattr("ouroboros.pricing.display_tariffs", lambda provider: ({}, ""))
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: {})
    monkeypatch.setattr("ouroboros.pricing.get_pricing",
                        lambda provider=None, model=None, allow_live_fetch=True: {"google/gemini-4-neon": token_ep})
    resp = {
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "seen"}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 1000, "total_tokens": 2000},
    }
    client = LLMClient()
    _, usage = client._normalize_remote_response(resp, target=target, skip_cost_fetch=True)
    assert usage["cost"] is None and usage.get("provider_reported_cost_only") is True
    norm_cost, _, _, norm_est = normalize_usage_cost(usage, model="google/gemini-4-neon", use_local=False)
    assert norm_cost is None and norm_est is False
    # Reverse: pure token-billed cached endpoint estimates linearly when provider omits cost.
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: {"ep1": token_ep})
    _, usage_tok = client._normalize_remote_response(resp, target=target, skip_cost_fetch=True)
    assert usage_tok["cost"] == pytest.approx(0.005) and usage_tok["cost_estimated"] is True
    assert not usage_tok.get("provider_reported_cost_only")

    # 4. $0/$0 text model with a paid image fee ($0.02/image) is classified ("unpriced", ("image",)),
    #    preserved in OpenRouterPriceRows.unpriced_media_models and in PartialEndpointCatalog.duplicates,
    #    so reservation, reply normalization, and display all keep cost unknown while text-only stays priced.
    from ouroboros.llm_pricing import classify_openrouter_tariff, openrouter_pricing_rows
    from ouroboros.usage_accounting import AttemptRequest, _reservation_cost

    zero_text_media = {"prompt": "0", "completion": "0", "image": "0.02"}
    assert classify_openrouter_tariff(zero_text_media) == ("unpriced", ("image",))
    parsed_rows = openrouter_pricing_rows([{"id": "vendor/free-img", "pricing": zero_text_media}])
    assert parsed_rows == {} and "vendor/free-img" in parsed_rows.unpriced_media_models
    monkeypatch.setattr("ouroboros.pricing._read_catalog", lambda key, *a, **k: parsed_rows if key == "openrouter" else {"ep1": token_ep})
    monkeypatch.setattr("ouroboros.pricing.display_tariffs", lambda provider: (parsed_rows, ""))
    monkeypatch.setattr("ouroboros.pricing.get_pricing", lambda provider=None, model=None, allow_live_fetch=True: {"ep1": token_ep})
    req_zero = AttemptRequest(
        model="vendor/free-img", provider="openrouter", prompt_tokens_estimate=1000,
        max_completion_tokens=1000, submitted_processing_mode="default", has_nontext_input=True,
        provider_routing_pinned=False,
    )
    assert _reservation_cost(req_zero) is None
    assert estimate_cost_optional("vendor/free-img", 1000, 1000, provider="openrouter",
                                  processing_mode="default", has_nontext_input=True) is None
    assert estimate_cost_optional("vendor/free-img", 1000, 1000, provider="openrouter",
                                  processing_mode="default", has_nontext_input=False) == pytest.approx(0.005)
    partial_zero_media = PartialEndpointCatalog(
        rows={"ep1": token_ep},
        duplicates=({"tag": "ep2", "pricing": zero_text_media},),
    )
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: partial_zero_media)
    monkeypatch.setattr("ouroboros.pricing._read_catalog", lambda *_a, **_k: {})
    monkeypatch.setattr("ouroboros.pricing.display_tariffs", lambda provider: ({}, ""))
    assert openrouter_has_conditional_media("vendor/free-img") is True


def test_classify_openrouter_tariff_cumulative_overrides_and_zero_text_bad_cache():
    """Per-key cumulative length overrides catch inherited distinct internal_reasoning, and $0/$0 with
    an unreadable optional cache rate never publishes a free label."""
    from ouroboros.llm_pricing import classify_openrouter_tariff

    # Band >1000 sets completion & internal_reasoning to $12/M; band >2000 lowers only completion to $6/M.
    # At 2001 tokens, inherited internal_reasoning ($12/M) != completion ($6/M) -> unpriced!
    stacked = {
        "prompt": "0.000001", "completion": "0.000004", "web_search": "0.01",
        "overrides": [
            {"min_prompt_tokens": 1000, "completion": "0.000012", "internal_reasoning": "0.000012"},
            {"min_prompt_tokens": 2000, "completion": "0.000006"},
        ],
    }
    assert classify_openrouter_tariff(stacked)[0] == "unpriced"
    # $0/$0 with negative optional cache write must stay unpriced even when allow_unreadable_cache_rates=True.
    free_bad_cache = {"prompt": "0", "completion": "0", "input_cache_write": "-0.000001"}
    assert classify_openrouter_tariff(free_bad_cache, allow_unreadable_cache_rates=True)[0] == "unpriced"
    # Nonzero text prices with negative optional cache write keep existing compatibility (omitted cache rate).
    paid_bad_cache = {"prompt": "0.000001", "completion": "0.000002", "input_cache_write": "-0.000001"}
    assert classify_openrouter_tariff(paid_bad_cache, allow_unreadable_cache_rates=True) == ("", ())


@pytest.mark.parametrize("pricing", [
    {"prompt": "0", "completion": "0", "image": "0.01"},  # free by tokens, charged for something else
    {"prompt": "0.000005", "completion": "0.000006",
     "overrides": [{"min_prompt_tokens": 1, "utc_start": "22:00", "prompt": "0.0000001"}]},  # a time window
    {"prompt": "0.000005", "completion": "0.000006", "overrides": ["cheap at night"]},  # a tier that is no object
])
def test_a_schedule_token_rates_cannot_state_prices_nothing_and_shows_no_price(endpoint_catalog, pricing):
    rows, _ = endpoint_catalog
    rows[3]["pricing"] = pricing
    source = get_pricing(provider="openrouter", model="vendor/tier-model")["other/region"].source
    assert source["unpriced"] is True and "price" not in source
    for mode in ("standard", "economy"):  # its Flex eligibility cannot be ruled out either
        assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode=mode) is None


# --- one route's endpoint cache: its exact public slug, never another route's warm rows -------------------------

def test_a_warm_endpoint_list_answers_only_its_own_public_slug(endpoint_catalog):
    _, request = endpoint_catalog
    assert get_pricing(provider="openrouter", model="vendor/tier-model")
    for spelling in ("vendor/tier-model:nitro", "vendor/tier-model:floor", "openrouter::vendor/tier-model",
                     "openrouter@team::vendor/tier-model:nitro"):
        assert get_pricing(provider="openrouter", model=spelling, allow_live_fetch=False)  # one read, shared
    for other in ("Vendor/Tier-Model", "vendor/tier-model-2", "vendor/tier-model (local)", "openai::vendor/tier-model",
                  "unknown::vendor/tier-model", "anthropic::vendor/tier-model"):
        assert get_pricing(provider="openrouter", model=other, allow_live_fetch=False) == {}
    assert estimate_cost_optional("vendor/tier-model (local)", 1000, 500, provider="openrouter",
                                  processing_mode="fast") is None
    request.assert_called_once()


def test_two_similar_public_slugs_are_two_reads(endpoint_catalog):
    """``normalize_model_identity`` folds a dotted and a hyphenated Anthropic id together; their endpoint lists
    (and the dot's direct ``anthropic::`` twin) never share a cache entry."""
    rows, request = endpoint_catalog

    def answer(url, **_kwargs):
        slug = url.split("/models/", 1)[1].rsplit("/endpoints", 1)[0]
        response = MagicMock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"data": {"id": slug, "endpoints": [{**row, "model_id": slug} for row in rows]}}
        return response

    request.side_effect = answer
    dotted, hyphen = "anthropic/claude-opus-5.5", "anthropic/claude-opus-5-5"
    assert get_pricing(provider="openrouter", model=dotted)
    assert get_pricing(provider="openrouter", model=hyphen, allow_live_fetch=False) == {}
    assert get_pricing(provider="openrouter", model=hyphen)
    assert [call.args[0] for call in request.call_args_list] == [
        f"https://openrouter.ai/api/v1/models/{dotted}/endpoints", f"https://openrouter.ai/api/v1/models/{hyphen}/endpoints"]
    assert get_pricing(provider="anthropic", model="anthropic::claude-opus-5-5") == {}


def test_no_route_without_a_public_slug_reads_or_scans_for_a_tier(endpoint_catalog):
    from ouroboros.pricing import declared_token_limits

    _, request = endpoint_catalog
    with patch("ouroboros.llm.fetch_openrouter_pricing") as scan:
        for route in ("", ":nitro", "unknown::private/model", "vendor/model (local)"):
            for mode in ("fast", "ordinary"):
                assert estimate_cost_optional(route, 1000, 500, provider="openrouter", processing_mode=mode) is None
        assert declared_token_limits("openrouter", "") == {}
    scan.assert_not_called()
    request.assert_not_called()


# --- "ordinary": a public OpenRouter reservation that carries no native tier --------------------------------------

def test_ordinary_fetches_only_the_selected_models_endpoints_when_allowed(endpoint_catalog):
    _, request = endpoint_catalog
    with patch("ouroboros.llm.fetch_openrouter_pricing") as scan:
        assert estimate_cost_optional("vendor/tier-model", 1000, 500, allow_live_fetch=False,
                                      processing_mode="ordinary") is None
        request.assert_not_called()
        for route in ("vendor/tier-model", "vendor/tier-model:nitro"):
            assert estimate_cost_optional(route, 1000, 500, processing_mode="ordinary") == pytest.approx(0.0115)
    scan.assert_not_called()
    request.assert_called_once_with("https://openrouter.ai/api/v1/models/vendor/tier-model/endpoints", timeout=5.0)


def test_ordinary_bounds_every_tier_ultra_included_from_a_fresh_complete_list(endpoint_catalog):
    """A workspace default or preset the host cannot see may serve the call at any tier: the dearest endpoint bounds
    it, at this prompt's band and with every price the call needs, whatever sort shortcut the route names."""
    rows, request = endpoint_catalog
    rows.append(_endpoint("vendor/ultra", "0.0001", "0.0004", service_tier="ultrafast",
                          overrides=[{"min_prompt_tokens": 2000, "prompt": "0.0002"}]))
    assert get_pricing(provider="openrouter", model="vendor/tier-model")  # a priced call read it
    for route in ("vendor/tier-model", "vendor/tier-model:nitro", "vendor/tier-model:floor",
                  "openrouter::vendor/tier-model"):
        assert estimate_cost_optional(route, 1000, 500, processing_mode="ordinary") == pytest.approx(0.3)
    assert estimate_cost_optional("vendor/tier-model", 3000, 500, processing_mode="ordinary") == pytest.approx(0.8)
    # Ultra states no cache-read price: a call reading the cache has no bound.
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, cache_usage={"cached_tokens": 100},
                                  processing_mode="ordinary") is None
    # An explicit tier keeps its own pool: Standard pins Standard, a shortcut's admission included.
    assert estimate_cost_optional("vendor/tier-model:nitro", 1000, 500, processing_mode="default") == pytest.approx(0.008)
    assert estimate_cost_optional("vendor/tier-model:floor", 1000, 500, processing_mode="standard") == pytest.approx(0.008)
    for provider in ("openai", "anthropic", "cloudru", "openai-compatible"):
        assert estimate_cost_optional("vendor/tier-model", 1000, 500, provider=provider, processing_mode="ordinary") is None
    request.assert_called_once()


@pytest.mark.parametrize("change", ["absent tier", "unread tier", "fee", "no price"])
def test_ordinary_is_unknown_while_any_endpoint_is_unread_or_unpriced(endpoint_catalog, change):
    rows, _ = endpoint_catalog
    if change == "absent tier":
        rows[3].pop("service_tier")
    elif change == "unread tier":
        rows[3]["service_tier"] = "hyper"
    elif change == "fee":
        rows[3]["pricing"]["request"] = "0.01"
    else:
        rows[3]["pricing"].pop("completion")
    assert get_pricing(provider="openrouter", model="vendor/tier-model")
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="ordinary") is None


def test_ordinary_never_uses_an_expired_list(endpoint_catalog, monkeypatch):
    import ouroboros.pricing as pricing

    _, request = endpoint_catalog
    clock = [100.0]
    monkeypatch.setattr(pricing.time, "time", lambda: clock[0])
    assert get_pricing(provider="openrouter", model="vendor/tier-model")
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="ordinary") == pytest.approx(0.0115)
    clock[0] += 21601
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="ordinary", allow_live_fetch=False) is None
    request.assert_called_once()


def test_an_empty_mode_keeps_its_model_price_and_adds_no_endpoint_read(endpoint_catalog):
    """The historic reference figure, no bound on the serving endpoint: one model-level catalogue, no per-model read,
    and a shortcut id it does not list stays unpriced."""
    _, request = endpoint_catalog
    with patch("ouroboros.llm.fetch_openrouter_pricing", return_value={"vendor/tier-model": (1.0, None, None, 2.0)}):
        assert estimate_cost_optional("vendor/tier-model", 1000, 500) == pytest.approx(0.002)
        assert estimate_cost_optional("vendor/tier-model:nitro", 1000, 500) is None
    request.assert_not_called()


def test_provider_routing_makes_the_whole_list_the_bound(endpoint_catalog, monkeypatch):
    """An order or preset may admit any endpoint, Ultra included: with routing set only the whole list bounds a call."""
    from ouroboros import llm_routing

    rows, _ = endpoint_catalog
    rows.append(_endpoint("vendor/ultra", "0.00001", "0.00004", service_tier="ultrafast"))
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority") == pytest.approx(0.0115)
    monkeypatch.setattr(llm_routing, "_resolve_or_provider", lambda routing=None: {"order": ["vendor/ultra"]})
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority") == pytest.approx(0.03)
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="default") == pytest.approx(0.03)


def test_a_candidates_own_routing_fact_outranks_what_the_settings_say_now(endpoint_catalog, monkeypatch):
    """A reservation prices the routing its sealed candidate carries (``routing_pinned``), never a setting read later;
    without a candidate the settings decide. The host's filters (``require_parameters``/``allow_fallbacks``, as the
    ``resilience``/``repro`` presets) keep a tier pool, never a Flex one: dropping every Flex endpoint may route the
    call normally, so the whole list bounds it."""
    from ouroboros import llm_routing
    from ouroboros.pricing import wrapup_screen_bound

    rows, _ = endpoint_catalog
    rows.append(_endpoint("vendor/ultra", "0.00001", "0.00004", service_tier="ultrafast"))
    monkeypatch.setattr(llm_routing, "_resolve_or_provider", lambda routing=None: {"order": ["vendor/ultra"]})
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority",
                                  routing_pinned=False) == pytest.approx(0.0115)
    for narrowing in ({"allow_fallbacks": True}, {"allow_fallbacks": False, "require_parameters": True}):
        monkeypatch.setattr(llm_routing, "_resolve_or_provider", lambda routing=None, value=narrowing: dict(value))
        assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority") == pytest.approx(0.0115)
        assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority",
                                      routing_pinned=True) == pytest.approx(0.03)
        assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="flex") == pytest.approx(0.03)
    monkeypatch.setattr(llm_routing, "_resolve_or_provider", lambda routing=None: {})
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="flex") == pytest.approx(0.0025)
    # The last-fit screen reads the same fact: an output-only tariff, the dearest output of the pool it admits.
    for row in rows:
        row["pricing"]["prompt"] = "0"
    _forget_prices()
    assert wrapup_screen_bound("vendor/tier-model", "priority", 1000, routing_pinned=False) == pytest.approx(0.015)
    assert wrapup_screen_bound("vendor/tier-model", "priority", 1000, routing_pinned=True) == pytest.approx(0.04)


@pytest.fixture(params=["model", "endpoint"])
def load_openrouter_tariff(request, monkeypatch, endpoint_catalog):
    from ouroboros.llm_pricing import openrouter_pricing_rows

    def load(fields):
        mode = "" if request.param == "model" else "default"
        if mode:
            endpoints, _ = endpoint_catalog
            endpoints[:] = [_endpoint("vendor", **fields)]
            row = get_pricing(provider="openrouter", model="vendor/tier-model")["vendor"]
        else:
            rows = openrouter_pricing_rows([{"id": "vendor/tier-model", "pricing": fields}])
            monkeypatch.setattr("ouroboros.pricing.get_pricing", lambda **_: rows)
            row = rows["vendor/tier-model"]
        return row, mode

    return load


def test_catalog_rates_follow_provider_order_per_key_at_each_threshold(load_openrouter_tariff):
    from ouroboros.pricing import cost_class_weights

    row, mode = load_openrouter_tariff({
        "prompt": "0.000002", "completion": "0.000008", "input_cache_read": "0.0000005",
        "input_cache_write": "0.000003", "input_cache_write_1h": "0.00001100049", "overrides": [
            {"min_prompt_tokens": 3000, "prompt": "0.000004", "completion": "0.000010", "input_cache_write_1h": "0.000013"},
            {"min_prompt_tokens": 2000, "completion": "0.000009"},
            {"min_prompt_tokens": 2000, "input_cache_write": "0"},
            {"min_prompt_tokens": 4000, "input_cache_write": "0.000005"},
        ],
    })
    assert tuple(row) == (2, 0.5, 3, 8) and row.cache_write_1h == 11.00049
    assert [(minimum, tuple(tier), tier.cache_write_1h) for minimum, tier in row.tiers] == [
        (2000, (2, 0.5, 0, 9), 11.00049), (3000, (4, 0.5, 0, 9), 13), (4000, (4, 0.5, 5, 9), 13)]
    cache = {"cached_tokens": 100, "cache_write_tokens": 500, "prompt_cache_ttl": "1h",
             "cache_write_tokens_by_ttl": {"5m": 200, "1h": 300}}
    for prompt, expected in [(2000, 0.007550147), (2001, 0.007052147), (3001, 0.014454), (4001, 0.019454)]:
        assert estimate_cost_optional("vendor/tier-model", prompt, 100, cache_usage=cache,
                                      processing_mode=mode) == pytest.approx(expected, rel=1e-12, abs=0)
    weights = cost_class_weights(row, {**cache, "prompt_tokens": 4001, "completion_tokens": 100})
    assert weights == pytest.approx({"cache_write": 0.0049, "cache_read": 0.00005, "output": 0.0009,
                                     "uncached_input": 0.013604})


@pytest.mark.parametrize("base_hour, override", [({}, {}), ({"input_cache_write_1h": "0.000011"}, {"input_cache_write_1h": None})])
def test_a_missing_or_explicitly_unknown_hour_rate_is_not_a_short_rate(load_openrouter_tariff, base_hour, override):
    _, mode = load_openrouter_tariff({
        "prompt": "0.000002", "completion": "0.000008", "input_cache_write": "0.000003", **base_hour,
        "overrides": [{"min_prompt_tokens": 1000, "input_cache_write": "0.000005", **override}],
    })
    for lifetime, expected in [("1h", None), ("5m", pytest.approx(0.002305))]:
        value = estimate_cost_optional("vendor/tier-model", 1001, 0, processing_mode=mode,
                                       cache_usage={"cache_write_tokens": 101, "prompt_cache_ttl": lifetime})
        assert value == expected


def test_unresolved_utc_overrides_only_erase_rates_they_could_change(load_openrouter_tariff):
    row, mode = load_openrouter_tariff({
        "prompt": "0.000002", "completion": "0.000008", "input_cache_read": "0.000001",
        "input_cache_write_1h": "0.000011", "overrides": [
            {"min_prompt_tokens": 1000, "utc_start": 1500, "utc_end": 100, "input_cache_write_1h": "0.000007"},
            {"min_prompt_tokens": 2000, "input_cache_write_1h": "0"},
            {"utc_start": 1500, "utc_end": 100, "input_cache_read": "0.0000005"},
        ],
    })
    assert tuple(row) == (2, None, None, 8)  # time-only rule may change just the listed read rate
    cache = {"cache_write_tokens": 100, "prompt_cache_ttl": "1h"}
    for prompt, expected in [(1000, pytest.approx(0.0037)), (1001, None), (2001, pytest.approx(0.004602))]:
        assert estimate_cost_optional("vendor/tier-model", prompt, 100, cache_usage=cache, processing_mode=mode) == expected
    assert estimate_cost_optional("vendor/tier-model", 1000, 100, cache_usage={"cached_tokens": 100}, processing_mode=mode) is None
    assert estimate_cost_optional("vendor/tier-model", 1001, 100, processing_mode=mode) == pytest.approx(0.002802)


@pytest.mark.parametrize("short_rate,hour_rate,short_tokens,hour_tokens,expected", [
    ("0.000003", "0.000011", 40, 60, 0.00078),
    (None, "0.000011", 0, 100, 0.0011),
    (None, "0", 0, 100, 0.0),
    ("0.000003", None, 100, 0, 0.0003),
    ("0.000003", None, 0, 100, None),
    ("0.000003", None, 40, 60, None),
    (None, "0.000011", 40, 60, None),
    ("0.000003", "unreadable", 100, 0, 0.0003),
    ("0.000003", False, 0, 100, None),
])
def test_only_the_rates_for_reported_writes_are_required(monkeypatch, short_rate, hour_rate, short_tokens, hour_tokens, expected):
    from ouroboros.llm_pricing import openrouter_pricing_rows
    from ouroboros.pricing import cost_class_weights

    rows = openrouter_pricing_rows([{"id": "vendor/model", "pricing": {"prompt": "0.000002", "completion": "0.000008",
        "input_cache_write": short_rate, "input_cache_write_1h": hour_rate}}])
    monkeypatch.setattr("ouroboros.pricing.get_pricing", lambda **_: rows)
    usage = {"prompt_tokens": 100, "completion_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 100,
             "prompt_cache_ttl": "default", "cache_write_tokens_by_ttl": {"5m": short_tokens, "1h": hour_tokens}}
    estimate = estimate_cost_optional("vendor/model", 100, 0, cache_usage=usage)
    weights = cost_class_weights(rows["vendor/model"], usage)
    if expected is None:
        assert estimate is None and weights is None
    else:
        assert estimate == pytest.approx(expected, rel=1e-12, abs=0)
        assert weights["cache_write"] == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("ttl,split,hour_rate,expected", [
    ("1h", {"5m": 40}, None, None),
    ("1h", {"5m": 40}, 11, None),
    ("1h", {"1h": 60}, 11, None),
    ("1h", {"5m": True, "1h": 99}, 11, None),
    ("1h", {"5m": 100, "1h": -1}, 11, None),
    ("1h", {"2h": 100}, 11, None),
    ("1h", [], 11, None),
    ("1h", {"5m": 100}, None, 0.0003),
    ("1h", {"5m": 40, "1h": 60}, 11, 0.00078),
    ("1h", {}, 11, 0.0011),
    ("", {"1h": 60}, 11, None),
    ("", {"1h": 60}, None, None),
    ("", {}, 11, 0.0003),
    ("default", None, None, 0.0003),
])
def test_only_absent_bins_allow_the_requested_or_default_write_tier(monkeypatch, ttl, split, hour_rate, expected):
    rate = PricingSchedule((2, None, 3, 8), cache_write_1h=hour_rate)
    monkeypatch.setattr("ouroboros.pricing.get_pricing", lambda **_: {"vendor/model": rate})
    usage = {"cache_write_tokens": 100, "prompt_cache_ttl": ttl, "cache_write_tokens_by_ttl": split}
    estimate = estimate_cost_optional("vendor/model", 100, 0, cache_usage=usage)
    if expected is None:
        assert estimate is None
    else:
        assert estimate == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("reported,expected", [
    pytest.param({}, 20e-6, id="absent"),
    pytest.param({"cache_creation_input_tokens": False}, None, id="boolean"),
    pytest.param({"cache_creation_input_tokens": -1}, None, id="negative"),
    pytest.param({"cache_creation_input_tokens": 0}, 20e-6, id="zero"),
])
def test_native_and_raw_estimates_distinguish_absent_and_malformed_writes(monkeypatch, reported, expected):
    from ouroboros.llm import LLMClient

    model = "vendor/model"
    monkeypatch.setattr("ouroboros.pricing.get_pricing", lambda **_: {model: PricingSchedule((1, 0, 3, 0))})
    amount = estimate_cost_optional(model, 20, 0, cache_usage=reported)
    body = {"content": [], "usage": {"input_tokens": 20, "output_tokens": 0, **reported}}
    _, reply = LLMClient(api_key="unused")._normalize_anthropic_response(
        body, {"provider": "anthropic", "usage_model": model, "base_url": "https://api.anthropic.com/v1"})
    for cost in (amount, reply["cost"]):
        assert cost == (None if expected is None else pytest.approx(expected, rel=1e-12, abs=0))


def test_model_rates_keep_precision_at_each_prompt_tier(monkeypatch):
    from ouroboros.llm_pricing import openrouter_catalog_price, openrouter_price_row

    rates = {"prompt": "0.000000000012", "input_cache_read": "0.000000000013",
             "input_cache_write": "0.000000000014", "completion": "0.000000000015"}
    override = {"min_prompt_tokens": 5, "prompt": "0.000000000022", "input_cache_read": "0.000000000023",
                "input_cache_write": "0.000000000024", "completion": "0.000000000025"}
    record = {"id": "vendor/model", "pricing": {**rates, "overrides": [override]}}
    row = openrouter_price_row(record)
    monkeypatch.setattr("ouroboros.pricing.get_pricing", lambda **_: {"vendor/model": row})
    usage = {"cached_tokens": 1, "cache_write_tokens": 1}
    assert estimate_cost_optional("vendor/model", 3, 1, cache_usage=usage) == pytest.approx(54e-12, rel=1e-12, abs=0)
    assert estimate_cost_optional("vendor/model", 5, 1, cache_usage=usage) == pytest.approx(78e-12, rel=1e-12, abs=0)
    assert estimate_cost_optional("vendor/model", 6, 1, cache_usage=usage) == pytest.approx(160e-12, rel=1e-12, abs=0)
    assert openrouter_catalog_price(record) is None  # these prices would print as zero in the picker


@pytest.mark.parametrize("override,completion,expected", [
    pytest.param({"completion": None}, 0, 0.0011, id="unknown-output-rate-explicit-zero-output"),
    pytest.param({"prompt": None}, 0, 0.0011, id="unknown-input-rate-no-uncached-input"),
    pytest.param({"completion": None}, 1, None, id="unknown-output-rate-reported-output"),
    pytest.param({"input_cache_write_1h": None}, 0, None, id="unknown-hour-rate-hourly-writes"),
])
def test_a_rate_is_required_only_for_a_class_the_call_reported(load_openrouter_tariff, override, completion, expected):
    """100 hourly writes at $11/M above a threshold whose override leaves one other rate unknown: the unknown
    rate prices nothing the call reported, so the estimate and the Costs shares are the writes alone."""
    from ouroboros.pricing import cost_class_weights

    row, mode = load_openrouter_tariff({
        "prompt": "0.000002", "completion": "0.000008", "input_cache_write": "0.000003",
        "input_cache_write_1h": "0.000011", "overrides": [{"min_prompt_tokens": 50, **override}]})
    usage = {"prompt_tokens": 100, "completion_tokens": completion, "cached_tokens": 0, "cache_write_tokens": 100,
             "prompt_cache_ttl": "1h", "cache_write_tokens_by_ttl": {"5m": 0, "1h": 100}}
    estimate = estimate_cost_optional("vendor/tier-model", 100, completion, cache_usage=usage, processing_mode=mode)
    weights = cost_class_weights(row, usage)
    if expected is None:
        assert estimate is None and weights is None
    else:
        assert estimate == pytest.approx(expected, rel=1e-12, abs=0)
        assert weights == pytest.approx({"cache_write": expected, "cache_read": 0, "output": 0, "uncached_input": 0})
    assert cost_class_weights(row, {**usage, "completion_tokens": None}) is None  # an absent count stays unknown
