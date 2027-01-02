"""Route-aware best-effort pricing tests."""

from __future__ import annotations

import json
import pathlib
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
from tests._safety_fixtures import settings_install as settings_install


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


_RATES = {"input": 2.0, "cache_read": 0.5, "cache_write": 3.0, "output": 10.0}  # USD per 1M tokens


def _manual(table, route, provider=""):
    from ouroboros.manual_pricing import manual_pricing

    return manual_pricing(route, {"OUROBOROS_MANUAL_PRICING": table}, provider=provider)


def test_manual_tariff_selects_the_most_specific_key_in_either_route_spelling():
    named, kind, bare = ({**_RATES, "input": 1.0}, {**_RATES, "input": 2.0}, {**_RATES, "input": 3.0})
    entries = {"openai-compatible@lab::vendor/model-x": named, "openai-compatible::vendor/model-x": kind,
               "vendor/model-x": bare, "model-x": {**_RATES, "input": 9.0}}
    for table in (entries, dict(reversed(list(entries.items())))):  # never the table's order
        assert _manual(table, "openai-compatible@lab::vendor/model-x")[0] == 1.0
        assert _manual(table, "openai-compatible@other::vendor/model-x")[0] == 2.0  # another connection: its kind's
        assert _manual(table, "openai-compatible/vendor/model-x", "openai-compatible")[0] == 2.0  # usage spelling
        assert _manual(table, "vendor/model-x", "minimax")[0] == 3.0
    # Only ``::`` names a kind; a key without it is a full model id as written, never a suffix.
    assert _manual({"openai::gpt-x": kind, "gpt-x": bare}, "gpt-x", "openai")[0] == 2.0
    assert _manual({"openai/gpt-x": kind, "gpt-x": bare}, "gpt-x", "openai")[0] == 3.0
    assert _manual({"model-x": bare}, "openai-compatible/vendor/model-x", "openai-compatible") is None
    assert _manual({"@cf/meta/llama-x": bare}, "openai-compatible::@cf/meta/llama-x")[0] == 3.0
    # A recorded route keeps its usage spelling; a key names its connection with ``::`` alone.
    usage_named = {"openai-compatible@lab/vendor/model-x": named, "openai-compatible::vendor/model-x": kind}
    assert _manual(usage_named, "openai-compatible@lab::vendor/model-x")[0] == 2.0
    assert _manual(usage_named, "openai-compatible@lab/vendor/model-x", "openai-compatible")[0] == 2.0


def test_manual_tariff_never_crosses_to_a_sibling_provider_or_connection():
    assert _manual({"openrouter::openai/gpt-4o": _RATES}, "openai::gpt-4o") is None
    assert _manual({"openai::gpt-4o": _RATES}, "openai/gpt-4o", "openrouter") is None
    assert _manual({"openrouter::openai/gpt-4o": _RATES}, "openai/gpt-4o", "openrouter")[0] == 2.0
    assert _manual({"openai-compatible@lab::m": _RATES}, "openai-compatible@other::m") is None
    assert _manual({"anthropic::claude-x": _RATES}, "anthropic/claude-x", "anthropic")[0] == 2.0
    assert _manual({"anthropic::claude-x": _RATES}, "anthropic/claude-x", "openrouter") is None
    # ``@default`` names the built-in connection alone, never a sibling named one.
    builtin = {"openai-compatible@default::m": _RATES}
    assert _manual(builtin, "openai-compatible@lab::m") is None
    assert _manual(builtin, "openai-compatible::m")[0] == _manual(builtin, "openai-compatible/m", "openai-compatible")[0] == 2.0
    assert _manual({"openai-compatible@default/m": _RATES}, "openai-compatible@lab::m") is None


def test_a_full_native_model_id_with_a_vendor_prefix_is_priced_by_its_exact_bare_key():
    kind, bare = {**_RATES, "input": 2.0}, {**_RATES, "input": 3.0}
    for provider in ("openai-compatible", "openrouter"):  # a compatible proxy, a private OpenRouter: ``openai/gpt-x``
        assert _manual({"openai/gpt-x": bare}, "openai/gpt-x", provider)[0] == 3.0
        assert _manual({"openai/gpt-x": bare, f"{provider}::openai/gpt-x": kind}, "openai/gpt-x", provider)[0] == 2.0
        assert _manual({"openai/gpt-x": bare, f"{provider}@lab::openai/gpt-x": kind}, f"{provider}@lab::openai/gpt-x")[0] == 2.0
        # ``@`` after the first ``/`` is part of the model text, not a connection marker.
        assert _manual({"openai/gpt-x@rev": bare}, "openai/gpt-x@rev", provider)[0] == 3.0
        for route in ("gpt-x", "vendor/openai/gpt-x", "openai/gpt-y", "openai/gpt-x-mini"):  # no suffix, no neighbor
            assert _manual({"openai/gpt-x": bare}, route, provider) is None
    # Only ``openai::gpt-x`` names this direct OpenAI route.
    assert _manual({"openai/gpt-x": kind, "gpt-x": bare}, "gpt-x", "openai")[0] == 3.0
    assert _manual({"openai/gpt-x": bare}, "openai::gpt-x") is None
    assert _manual({"openai/gpt-x": bare}, "anthropic::gpt-x") is None
    assert _manual({"openai/gpt-x": bare}, "openai-compatible@lab::gpt-x") is None
    # A key spelled like a connection's usage name without ``::`` is that literal id, never the connection's route.
    other = {**_RATES, "input": 4.0}
    key = "openai-compatible@lab/m"
    assert _manual({key: bare}, key, "openai-compatible") is None
    assert _manual({key: bare}, f"openai-compatible@other::{key}", "openai-compatible")[0] == 3.0
    assert _manual({key: bare, "openai-compatible::m": other}, "openai-compatible/m", "openai-compatible")[0] == 4.0


def test_a_model_id_with_an_unknown_head_before_double_colon_keeps_its_recorded_provider():
    """``vendor@x::m`` names no route kind: given with its provider it is that provider's model, priced as its full
    route is. An explicit route, a slash usage spelling and an OpenRouter row keep their own provider."""
    from ouroboros.pricing import price_source

    kind, bare = {**_RATES, "input": 2.0}, {**_RATES, "input": 3.0}
    table = {"openai-compatible::vendor@x::m": kind}
    assert _manual(table, "vendor@x::m", "openai-compatible")[0] == 2.0
    assert _manual(table, "openai-compatible::vendor@x::m")[0] == 2.0
    assert _manual({"vendor@x::m": bare, **table}, "vendor@x::m", "openai-compatible")[0] == 2.0  # its kind's first
    assert _manual({"vendor@x::m": bare}, "vendor@x::m", "minimax")[0] == 3.0
    assert _manual(table, "vendor@x::m", "openrouter") is None  # an OpenRouter row is never the proxy's
    assert _manual({"openai::gpt-x": kind}, "openai::gpt-x", "openai-compatible")[0] == 2.0  # a route says its own
    assert _manual({"openai::gpt-x": kind}, "openai/gpt-x", "openai")[0] == 2.0  # and so does its usage spelling
    assert _manual(table, "openai-compatible/vendor@x::m", "openai-compatible")[0] == 2.0  # a slash spelling, too
    named = {"openai-compatible@lab::vendor@x::m": bare, **table}
    assert _manual(named, "openai-compatible@lab/vendor@x::m", "openai-compatible")[0] == 3.0
    assert _manual(named, "openai-compatible@other/vendor@x::m", "openai-compatible")[0] == 2.0
    assert _manual(table, "openai-compatible/vendor@x::m", "openrouter") is None  # an OpenRouter literal stays one
    assert _manual({"openai-compatible/vendor@x::m": bare}, "openai-compatible/vendor@x::m", "openrouter")[0] == 3.0
    settings = {"OUROBOROS_MANUAL_PRICING": table, "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:9/v1",
                "OPENAI_COMPATIBLE_API_KEY": "fixture", "OPENROUTER_API_KEY": "fixture"}
    assert price_source("openai-compatible", settings, "vendor@x::m") == "manual"
    assert price_source("openai-compatible", settings, "m", full_route="openai-compatible::vendor@x::m") == "manual"
    assert price_source("openai-compatible", settings, "vendor@y::m") == "unknown"
    assert price_source("openrouter", settings, "vendor@x::m") == "catalog"


def test_a_slash_key_is_a_literal_model_id_and_only_double_colon_names_a_provider(monkeypatch):
    """A proxy's free ``openai/gpt-x`` tariff leaves the direct OpenAI route unpriced, even at a reached limit.
    Conversely, an explicit ``openai::gpt-x`` tariff never prices the proxy's literal model ID."""
    from ouroboros import manual_pricing
    from ouroboros.pricing import price_source

    free = dict.fromkeys(("input", "cache_read", "cache_write", "output"), 0)
    direct = {"provider": "openai", "usage_model": "openai/gpt-x", "resolved_model": "gpt-x",
              "base_url": "https://api.openai.com/v1"}
    proxy = {"provider": "openai-compatible", "usage_model": "openai-compatible/openai/gpt-x",
             "resolved_model": "openai/gpt-x", "base_url": "http://127.0.0.1:9/v1"}
    assert _pin(direct, {"model": "gpt-x"}, table={"openai/gpt-x": free}) == {}
    assert manual_pricing.pinned_zero({}) is None  # an unpinned call is never free at a reached limit
    assert _pin(proxy, {"model": "openai/gpt-x"}, table={"openai/gpt-x": free})["cost_evidence"]["manual_tariff"][
        "key"] == "openai/gpt-x"
    assert _pin(proxy, {"model": "openai/gpt-x"}, table={"openai::gpt-x": _RATES}) == {
        "provider_reported_cost_only": True}
    assert _pin(direct, {"model": "gpt-x"}, table={"openai::gpt-x": _RATES})["cost_evidence"]["manual_tariff"][
        "key"] == "openai::gpt-x"
    settings = {"OPENAI_API_KEY": "fixture", "OUROBOROS_MANUAL_PRICING": {"openai/gpt-x": free}}
    assert price_source("openai", settings, "gpt-x", full_route="openai::gpt-x") == "unknown"
    assert price_source("openai", {**settings, "OUROBOROS_MANUAL_PRICING": {"openai::gpt-x": free}}, "gpt-x",
                        full_route="openai::gpt-x") == "manual"
    # The paid-admission door at a reached limit: the slash key leaves the direct route's bound unknown (it pays).
    from ouroboros import usage_admission

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    for table, bound in (({"openai/gpt-x": free}, None), ({"openai::gpt-x": free}, 0.0)):
        with patch("ouroboros.config.runtime_setting", lambda key, default="", table=table: json.dumps(table)
                   if key == "OUROBOROS_MANUAL_PRICING" else default):
            assert usage_admission._route_evidence(("openai::gpt-x", False, "", False), "cache")[1] == bound


def test_ai_ml_api_counts_only_its_replies_price_whatever_the_owners_table_says(monkeypatch):
    """First release (#5240): an AI/ML API call counts by the price its reply states, even beside the owner's tariff
    (``manual_pricing.PINNED_ROUTES``). Neither an explicit nor a bare zero tariff pins on it, so neither admits its paid
    call at a reached global limit; a bare id keeps pricing every other route it names (the test above)."""
    from ouroboros import usage_admission
    from ouroboros.pricing import price_source

    free = dict.fromkeys(("input", "cache_read", "cache_write", "output"), 0)
    target = {"provider": "aimlapi", "usage_model": "aimlapi/m", "resolved_model": "m",
              "base_url": "https://api.aimlapi.com/v1"}
    monkeypatch.setenv("AIMLAPI_API_KEY", "fixture")
    # An AI/ML API route is priced only by what its reply states; the neighbouring routes keep their own answers.
    assert price_source("aimlapi") == "reported"
    assert price_source("openrouter", {}) == "catalog" and price_source("openai", {}) == "unknown"
    for table in ({"aimlapi::m": free}, {"m": free}):
        assert _pin(target, table=table) == {"provider_reported_cost_only": True}
        assert price_source("aimlapi", {"AIMLAPI_API_KEY": "fixture", "OUROBOROS_MANUAL_PRICING": table}, "m",
                            full_route="aimlapi::m") == "reported"
        with patch("ouroboros.config.runtime_setting", lambda key, default="", table=table: json.dumps(table)
                   if key == "OUROBOROS_MANUAL_PRICING" else default):
            assert usage_admission._route_evidence(("aimlapi::m", False, "", False), "cache")[1] is None


def test_an_invalid_selected_tariff_stays_unknown_and_blocks_a_cheaper_fallback():
    valid = {"input": 0.0, "cache_read": 0.0, "output": 0.0}
    for broken in (None, [], "1", {}, {"input": 1}, {**_RATES, "input": -1}, {**_RATES, "input": True},
                   {**_RATES, "input": "inf"}, {**_RATES, "cache_write": "bad"}, {**_RATES, "input": 10 ** 400}):
        assert _manual({"openai-compatible::m": broken, "m": valid}, "openai-compatible::m") is None
    for table in ("", "not json", "[]", "[" * 100_000, '{"m": {"input": 1e999, "cache_read": 0, "output": 1}}'):
        assert _manual(table, "openai-compatible::m") is None
    # An explicit zero tariff is a price; an absent write rate stays unknown, never zero.
    assert tuple(_manual({"m": valid}, "openai-compatible::m")) == (0.0, 0.0, None, 0.0)


def test_a_resolved_endpoint_is_priced_by_the_route_it_is_never_by_its_usage_name():
    """A compatible endpoint serving a model id that itself contains ``::`` stays its own kind's route: its own key
    prices it and a key of the kind its usage name would parse as never does. A full native id with a slash stays a
    bare id on a proxy, and a target that states no resolved model is still read by its usage name."""
    from ouroboros import manual_pricing
    from ouroboros.llm_routing import resolve_target

    lab = {"provider": "openai-compatible", "base_url": "http://127.0.0.1:9/v1"}
    target = resolve_target("openai-compatible::vendor::m", {**lab, "OPENAI_COMPATIBLE_API_KEY": "fixture"})
    assert (target["provider"], target["resolved_model"], target["usage_model"]) == (
        "openai-compatible", "vendor::m", "openai-compatible/vendor::m")
    assert manual_pricing._selected(target, {"openai-compatible::vendor::m": _RATES})[0] == "openai-compatible::vendor::m"
    assert manual_pricing._selected(target, {"openrouter::openai-compatible/vendor::m": _RATES}) is None
    own = {"provider_reported_cost_only": True,
           "cost_evidence": {"manual_tariff": {"key": "openai-compatible::vendor::m", **_RATES}}}
    assert _pin({**lab, "resolved_model": "vendor::m", "usage_model": "openai-compatible/vendor::m"},
                table={"openai-compatible::vendor::m": _RATES}) == own
    assert _pin({**lab, "resolved_model": "vendor::m", "usage_model": "openai-compatible/vendor::m"},
                table={"openrouter::openai-compatible/vendor::m": dict.fromkeys(_RATES, 0)}) == {
        "provider_reported_cost_only": True}  # another kind's explicit zero never becomes this route's tariff
    named = {**lab, "connection": "lab", "resolved_model": "vendor::m", "usage_model": "openai-compatible@lab::vendor::m"}
    assert manual_pricing._selected(named, {"openai-compatible@lab::vendor::m": _RATES})[0] == "openai-compatible@lab::vendor::m"
    assert manual_pricing._selected(named, {"openai-compatible::vendor::m": _RATES})[0] == "openai-compatible::vendor::m"
    assert manual_pricing._selected(named, {"openai-compatible@other::vendor::m": _RATES}) is None
    proxy = {**lab, "resolved_model": "openai/gpt-x", "usage_model": "openai-compatible/openai/gpt-x"}
    assert _pin(proxy, table={"openai/gpt-x": _RATES})["cost_evidence"]["manual_tariff"]["key"] == "openai/gpt-x"


def _pin(target, payload=None, table=None):
    from ouroboros.transport_custody import attempt_pricing_fields

    with patch("ouroboros.config.runtime_setting", lambda key, default="": json.dumps(
            {"m": _RATES} if table is None else table) if key == "OUROBOROS_MANUAL_PRICING" else default):
        return attempt_pricing_fields(dict(target), dict(payload or {"model": "m"}))


def test_one_physical_candidate_pins_its_tariff_beside_the_endpoint_facts():
    lab = {"provider": "openai-compatible", "usage_model": "openai-compatible/m", "base_url": "http://127.0.0.1:9/v1"}
    assert _pin(lab) == {"provider_reported_cost_only": True, "cost_evidence": {"manual_tariff": {"key": "m", **_RATES}}}
    assert _pin(lab, table={}) == {"provider_reported_cost_only": True}
    relocated = {"provider": "openrouter", "usage_model": "m", "base_url": "http://127.0.0.1:9/v1"}
    assert _pin(relocated)["provider_reported_cost_only"] is True  # no public rejection or tariff semantics
    zai = {"provider": "zai", "usage_model": "zai/m"}
    assert "cost_evidence" in _pin({**zai, "base_url": "https://api.z.ai/api/paas/v4"})
    for target in ({**zai, "base_url": "https://api.z.ai/api/coding/paas/v4"},  # the Coding Plan subscription
                   {**lab, "base_url": "https://opencode.ai/inference/go/openai/v1"},  # Go Chat's own usage.cost
                   {"provider": "openrouter", "usage_model": "m", "base_url": "https://openrouter.ai/api/v1"},
                   {"provider": "cloudru", "usage_model": "cloudru/m", "base_url": "http://127.0.0.1:9/v1"},
                   {"provider": "deepseek", "usage_model": "deepseek/m"}, {"provider": "local", "usage_model": "m"}):
        assert "cost_evidence" not in _pin(target), target
    openai = {"provider": "openai", "usage_model": "openai/m", "base_url": "https://api.openai.com/v1"}
    assert _pin(openai, {"model": "m", "service_tier": "default"}) == {"cost_evidence": {"manual_tariff": {"key": "m", **_RATES}}}
    assert _pin(openai, {"model": "m", "service_tier": "priority"}) == {}  # a special mode bills otherwise
    assert _pin({"provider": "anthropic", "usage_model": "anthropic/m", "base_url": "https://api.anthropic.com/v1"},
                {"model": "m", "speed": "fast"}) == {}
    for payload, reason in (({"tools": [{"type": "web_search"}]}, "add_on"),
                            ({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}, "add_on"),
                            ({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}, "nontext")):
        assert _pin(openai, {"model": "m", **payload})["cost_evidence"]["manual_tariff"]["unpriced"] == reason
    assert "unpriced" not in _pin(openai, {"model": "m", "tools": [{"type": "function"}]})["cost_evidence"]["manual_tariff"]


def test_a_pinned_tariff_funds_every_class_and_is_zero_only_when_every_class_is():
    from ouroboros import manual_pricing
    from ouroboros.usage_accounting import AttemptRequest, _reservation_cost

    pin = {"key": "m", **_RATES}
    request = AttemptRequest(model="openai-compatible/m", provider="openai-compatible", prompt_tokens_estimate=1_000,
                             max_completion_tokens=500, provider_reported_cost_only=True,
                             cost_evidence={"manual_tariff": pin})
    # Every prompt token at the dearest input class (3.0, a write), output at 10.0.
    assert _reservation_cost(request) == pytest.approx((1_000 * 3.0 + 500 * 10.0) / 1e6)
    unpriced = {"manual_tariff": {**pin, "unpriced": "add_on"}}
    assert _reservation_cost(AttemptRequest(**{**request.__dict__, "cost_evidence": unpriced})) is None
    zero = dict.fromkeys(("input", "cache_read", "cache_write", "output"), 0)
    for pin, free in ((zero, True), ({**zero, "cache_read": 0.1}, False), ({**zero, "unpriced": "add_on"}, None),
                      ({k: v for k, v in zero.items() if k != "cache_write"}, None)):
        assert manual_pricing.pinned_zero({"manual_tariff": pin}) is free


def test_a_pinned_bound_is_unknown_while_a_prompt_class_or_the_amount_is():
    """An unknown write rate leaves a prompt's dearest class unknown, so the bound is unknown (paid at a reached limit),
    never the $0 of the rates it knows; an explicit $0 write is free, a positive cache-only rate pays, and a rate too
    large to multiply out is an unknown bound, never infinite money."""
    from ouroboros.usage_accounting import AttemptRequest, _reservation_cost, paid_admission

    zero = dict.fromkeys(("input", "cache_read", "output"), 0)

    def bound(pin, prompt=1_000, completion=500):
        return _reservation_cost(AttemptRequest(
            model="openai-compatible/m", provider="openai-compatible", prompt_tokens_estimate=prompt,
            max_completion_tokens=completion, provider_reported_cost_only=True, cost_evidence={"manual_tariff": pin}))

    assert bound(zero) is None and paid_admission("openai-compatible", bound(zero)) is True
    assert bound({k: v for k, v in _RATES.items() if k != "cache_write"}) is None  # positive rates, write unknown
    assert bound({**zero, "cache_write": 0}) == 0.0 and paid_admission("openai-compatible", 0.0) is False
    assert bound({**zero, "cache_write": 5.0}) == pytest.approx(1_000 * 5.0 / 1e6)  # a positive cache-only price
    assert paid_admission("openai-compatible", bound({**zero, "cache_write": 5.0})) is True
    assert bound(zero, prompt=0) == 0.0  # no prompt: the unknown write class cannot be incurred
    assert bound({**_RATES, "input": 1e308}) is None


def test_price_source_and_spend_coverage_read_the_resolved_endpoint():
    from ouroboros.pricing import price_source, spend_coverage

    settings = {"OUROBOROS_MANUAL_PRICING": {"openai-compatible::m": _RATES, "zai::glm-x": _RATES},
                "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:9/v1", "OPENAI_COMPATIBLE_API_KEY": "fixture",
                "ZAI_API_KEY": "fixture", "OUROBOROS_MODEL": "openai-compatible::m"}
    assert price_source("openai-compatible", settings, "m", full_route="openai-compatible::m") == "manual"
    assert price_source("openai-compatible", settings, "other") == "unknown"
    assert price_source("zai", settings, "glm-x") == "manual"
    assert price_source("zai", {**settings, "ZAI_PLAN": "coding"}, "glm-x") == "unknown"
    go = {**settings, "OPENAI_COMPATIBLE_BASE_URL": "https://opencode.ai/inference/go/openai/v1"}
    assert price_source("openai-compatible", go, "m") == "unknown"
    # Vision follows Main here, and its image calls are no text the flat tariff prices.
    assert spend_coverage(settings)[0] == ["Vision"] and spend_coverage(go)[0] == ["all model roles"]


def test_spend_coverage_follows_the_tier_each_group_is_dispatched_with():
    """A flat tariff prices no special mode, so a group whose sends carry one is not counted: a fallback chain's own
    entry tier, an API helper row's own, and without one the tier of the work it runs for. Ordinary sends keep their
    coverage, and a route whose transport submits no tier stays ordinary."""
    from ouroboros.pricing import spend_coverage

    settings = {"OUROBOROS_MANUAL_PRICING": {"openai-compatible::m": _RATES, "openai::gpt-x": _RATES},
                "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:9/v1", "OPENAI_COMPATIBLE_API_KEY": "fixture",
                "OPENAI_API_KEY": "fixture", "OUROBOROS_MODEL": "openai-compatible::m",
                "OUROBOROS_MODEL_FALLBACKS": "openai::gpt-x"}
    fast_main = {**settings, "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "fast"}}
    row = {"subagent_id": "x", "enabled": True, "route": {"kind": "api_model", "target_id": "openai::gpt-x"}}
    assert not {"Fallback", "Agents", "Main"} & set(spend_coverage(settings, [row])[0])
    authored = spend_coverage({**settings, "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"fallback": ["fast"]}}, [row])[0]
    assert "Fallback" in authored and "Main" not in authored  # the compatible proxy submits no tier
    # Both the fallback and the helper leave the compatible proxy's payment source.
    inherited = spend_coverage(fast_main, [row])[0]
    assert not {"Fallback", "Agents", "Main"} & set(inherited)
    same = spend_coverage({**fast_main, "OUROBOROS_MODEL": "openai::gpt-x",
                           "OUROBOROS_MODEL_LIGHT": "openai-compatible::m"}, [row])[0]
    assert {"Fallback", "Agents", "Main"} <= set(same)
    assert "Agents" in spend_coverage(settings, [{**row, "processing_preference": "fast"}])[0]
    # A helper with no tier of its own started from work running on ``fallback:0`` asks that entry's tier, even where
    # its own resolution is the global Standard (``subagent_runtime.run_processing``); an explicit Standard on the row
    # is its own, and a tier for no entry of the enabled chain is nobody's.
    chain_fast = {**settings, "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"fallback": ["fast"]}}
    assert {"Fallback", "Agents"} <= set(spend_coverage(chain_fast, [row])[0])
    assert "Agents" in spend_coverage({**chain_fast, "OUROBOROS_PROCESSING_PREFERENCE": "standard"}, [row])[0]
    assert "Agents" not in spend_coverage(chain_fast, [{**row, "processing_preference": "standard"}])[0]
    assert "Agents" not in spend_coverage({**chain_fast, "OUROBOROS_MODEL_FALLBACKS": ""}, [row])[0]
    assert "Agents" not in spend_coverage({**settings, "OUROBOROS_PROCESSING_PREFERENCE": "standard"}, [row])[0]


@pytest.mark.parametrize("primary,role,chosen,sent", [
    ("openai::primary", "main", "fast", "fast"),
    ("openai::primary", "main", "ultrafast", ""),  # confirmed for one destination
    ("openai@work::primary", "main", "fast", ""),
    ("openai@work::primary", "consciousness", "fast", ""),
    ("openai@work::primary", "consciousness", "economy", "economy"),
])
def test_spend_coverage_follows_the_primary_tier_on_the_fallback_connection(monkeypatch, primary, role, chosen, sent):
    from ouroboros.model_slots import send_processing_preference
    from ouroboros.pricing import spend_coverage
    from ouroboros.route_choice import live_route_scope

    fallback = "openai::reserve"
    tiers = {"main": "standard", "light": "standard", "consciousness": "standard"}
    tiers[role] = chosen
    settings = {**_NO_SEARCH, "OPENAI_API_KEY": "fixture", "OUROBOROS_MODEL": primary,
                "OUROBOROS_CONNECTIONS": [{"kind": "openai", "name": "work", "api_key": "fixture-work"}],
                "OUROBOROS_MODEL_FALLBACKS": fallback, "OUROBOROS_MODEL_PROCESSING_PREFERENCES": tiers,
                "OUROBOROS_MANUAL_PRICING": dict.fromkeys((primary, fallback), _RATES),
                "OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "off"}
    # Dropping an authored Fast on another connection must not bring back a retired Fast.
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "fast")
    with live_route_scope(read_only_settings=settings):
        assert send_processing_preference({"model_role": role}, fallback, False, "fallback:0") == sent
    assert ("Fallback" in spend_coverage(settings, live=True)[0]) is bool(sent)


def test_spend_coverage_names_the_tier_a_safety_walk_asks_on_a_chain_entry(monkeypatch):
    """While a Safety mode asks the Supervisor it walks the fallback chain too (``safety._safety_routes``), its
    entry send asking the entry's own tier, else the operator's launch default. A stored global Fast has no
    payment source. Both modes off, an explicit Standard or a route already sent keep the ordinary answer."""
    from ouroboros import search_routes
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.pricing import spend_coverage

    monkeypatch.setattr(search_routes, "resolve_web_search_route", lambda **_kw: {"legs": []})
    ordinary = {"OUROBOROS_MANUAL_PRICING": {"openai-compatible::m": _RATES, "openai::gpt-x": _RATES},
                "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:9/v1", "OPENAI_COMPATIBLE_API_KEY": "fixture",
                "OPENAI_API_KEY": "fixture", "OUROBOROS_MODEL": "openai-compatible::m",
                "OUROBOROS_MODEL_FALLBACKS": "openai::gpt-x",
                "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "standard", "consciousness": "standard"},
                "OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "off"}
    assert "Fallback" not in spend_coverage(ordinary)[0]  # no Safety mode walks the chain
    asked = {**ordinary, "OUROBOROS_SAFETY_MODE": "light", "OUROBOROS_PROCESSING_PREFERENCE": "fast"}
    assert not resolve_processing_preference("fallback:0", settings=asked, model="openai::gpt-x")
    assert "Fallback" not in spend_coverage(asked)[0]
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "fast")
    asked.pop("OUROBOROS_PROCESSING_PREFERENCE")
    assert resolve_processing_preference("fallback:0", settings=asked, model="openai::gpt-x", allow_env_fallback=True) == "fast"
    assert "Fallback" in spend_coverage(asked, live=True)[0]
    explicit = {**asked, "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "standard", "consciousness": "standard",
                                                                    "fallback": ["standard"]}}
    assert "Fallback" not in spend_coverage(explicit, live=True)[0]  # the entry's own Standard stays Standard
    sent = {**asked, "OUROBOROS_MODEL_SAFETY": "openai::gpt-x",
            "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "standard", "consciousness": "standard",
                                                       "safety": "standard"}}
    assert "Fallback" not in spend_coverage(sent, live=True)[0]  # the walk's first route is never sent again as an entry


@pytest.mark.parametrize("main,own,retired,counted", [
    ("fast", "", "", True),
    ("standard", "fast", "", False),
    ("standard", "", "fast", True),  # no payer for a saved retired choice
    ("fast", "standard", "fast", True),
])
def test_spend_coverage_uses_the_second_safety_checks_own_tier(monkeypatch, main, own, retired, counted):
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.pricing import spend_coverage

    model = "openai::gpt-x"
    settings = {
        **_NO_SEARCH, "OPENAI_API_KEY": "fixture", "OUROBOROS_MODEL": model, "OUROBOROS_MANUAL_PRICING": {model: _RATES},
        "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": main, "consciousness": "standard"},
        "OUROBOROS_PROCESSING_PREFERENCE": retired, "OUROBOROS_SAFETY_MODE": "light",
        "OUROBOROS_MODEL_SAFETY_RECHECK": model, "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING": own}
    gaps, _ = spend_coverage(settings)
    assert ("Safety second check" not in gaps) is counted
    assert ("Main" in gaps) is (main == "fast")
    if retired and not own:
        assert not resolve_processing_preference("safety_recheck", model=model, settings=settings)
        monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", settings.pop("OUROBOROS_PROCESSING_PREFERENCE"))
        assert resolve_processing_preference("safety_recheck", model=model, settings=settings, allow_env_fallback=True) == "fast"
        assert "Safety second check" in spend_coverage(settings, live=True)[0]


@pytest.mark.parametrize("confirmed", [False, True])
def test_costs_follow_main_chat_and_second_checks_effective_fast(settings_install, confirmed):
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.pricing import spend_coverage
    from ouroboros.safety_config import resolve_safety_second_check
    from tests._task_settings_helpers import save_role_choices

    model = "openai::priced"
    settings = {**_NO_SEARCH, "OPENAI_API_KEY": "fixture", "OUROBOROS_MODEL": model,
                "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "fast", "light": "standard"},
                "OUROBOROS_SAFETY_MODE": "light", "OUROBOROS_MODEL_SAFETY_RECHECK": model,
                "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING": "fast", "OUROBOROS_MANUAL_PRICING": {model: _RATES}}
    settings_install.write_text(json.dumps(settings))
    if confirmed:
        save_role_choices(dict.fromkeys(("main", "safety_recheck"), (model, False)))
    assert resolve_processing_preference("main", model=model, options={}) == ("fast" if confirmed else "")
    assert resolve_safety_second_check(settings)["processing"] == ("fast" if confirmed else "")
    row = {"subagent_id": "helper", "route": {"kind": "api_model", "target_id": model}}
    gaps, _ = spend_coverage(settings, [row], live=True)
    for group in ("Main", "Agents", "Safety second check"):
        assert (group in gaps) is confirmed, group


def test_manual_coverage_uses_the_deployments_own_safety_routes_and_tier(monkeypatch):
    from ouroboros import deployment_policy, search_routes
    from ouroboros.pricing import spend_coverage

    # The deployment's checker never sends on the owner's fallback and requests no special tier.
    policy = deployment_policy.parse_policy(
        b'{"version":1,"safety":{"checker":{"model":"openai::judge","fallbacks":["openai::backup-judge"]}}}')
    monkeypatch.setattr(deployment_policy, "current", lambda: policy)
    monkeypatch.setattr(search_routes, "resolve_web_search_route", lambda **_: {"legs": []})
    rates = dict.fromkeys(("openai::primary", "openai::reserve", "openai::judge", "openai::backup-judge"), _RATES)
    settings = deployment_policy.effective_settings({
        "OPENAI_API_KEY": "fixture", "OUROBOROS_MODEL": "openai::primary",
        "OUROBOROS_MODEL_FALLBACKS": "openai::reserve", "OUROBOROS_SAFETY_MODE": "light",
        "OUROBOROS_PROCESSING_PREFERENCE": "fast", "OUROBOROS_MANUAL_PRICING": rates,
        "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "standard", "consciousness": "standard"},
    })
    gaps, _ = spend_coverage(settings)
    assert "Fallback" not in gaps and "Safety Supervisor" not in gaps
    # Only the checker's own reserve lost its price. The unrelated work reserve remains covered.
    del rates["openai::backup-judge"]
    gaps, _ = spend_coverage(settings)
    assert "Safety Supervisor" in gaps and "Fallback" not in gaps

    # Changing one price cannot remove a reserve from the walk. Only switching off manual pricing restores
    # the old notice (which evaluated only the primary checker).
    policy = deployment_policy.parse_policy(
        b'{"version":1,"safety":{"checker":{"model":"claudexor::codex=org-judge","fallbacks":["openai::a","openai::b"]}}}')
    settings = deployment_policy.effective_settings(settings)
    for priced_backups, gap in ((["a", "b"], False), (["a"], True), ([], True)):
        active = {**rates, **{"openai::" + m: _RATES for m in priced_backups}}
        assert ("Safety Supervisor" in spend_coverage({**settings, "OUROBOROS_MANUAL_PRICING": active})[0]) == gap
    for disabled in ({}, "{}", "", "invalid"):
        assert "Safety Supervisor" not in spend_coverage({**settings, "OUROBOROS_MANUAL_PRICING": disabled})[0]
    # Without a table a reserve that only its reply prices still names that condition; an unpriced one stays unnamed.
    policy = deployment_policy.parse_policy(b'{"version":1,"safety":{"checker":{"model":"claudexor::codex=org-judge",'
                                            b'"fallbacks":["openai::a","aimlapi::anthropic/claude-sonnet-5.5"]}}}')
    settings = deployment_policy.effective_settings(settings)
    for disabled in ({}, "invalid"):
        gaps, conditions = spend_coverage({**settings, "OUROBOROS_MANUAL_PRICING": disabled})
        assert "Safety Supervisor" not in gaps
        assert {"name": "Safety Supervisor", "condition": "reported"} in conditions


def test_spend_coverage_keeps_a_switched_off_catalogs_rows_independent_reviewers(monkeypatch):
    """Only an enabled helper can take the work's tier, and only on its payment source.
    A named reviewer's own Fast can still cost extra while delegation is off."""
    from ouroboros import search_routes
    from ouroboros.pricing import spend_coverage

    monkeypatch.setattr(search_routes, "resolve_web_search_route", lambda **_kw: {"legs": []})
    settings = {"OUROBOROS_MANUAL_PRICING": {"openai-compatible::m": _RATES, "openai::helper": _RATES},
                "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:9/v1", "OPENAI_COMPATIBLE_API_KEY": "fixture",
                "OPENAI_API_KEY": "fixture", "OUROBOROS_MODEL": "openai-compatible::m",
                "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "fast"},
                "OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "off"}
    row = {"subagent_id": "x", "enabled": True, "route": {"kind": "api_model", "target_id": "openai::helper"}}
    off = {"enabled": False, "items": [row]}
    assert "Agents" not in spend_coverage(settings, off)[0]  # the row runs only as a reviewer: no work's tier
    own = spend_coverage(settings, {"enabled": False, "items": [{**row, "processing_preference": "fast"}]})[0]
    assert "Agents" in own  # a reviewer with its own Fast still sends it
    retired = spend_coverage({**settings, "OUROBOROS_PROCESSING_PREFERENCE": "fast"}, off)[0]
    assert "Agents" not in retired
    same = {**settings, "OUROBOROS_MODEL": "openai::helper"}
    assert "Agents" not in spend_coverage(same, off)[0]
    for enabled in ([row], {"enabled": True, "items": [row]}):
        assert "Agents" not in spend_coverage(settings, enabled)[0]
        assert "Agents" in spend_coverage(same, enabled)[0]


def test_live_costs_follow_an_agents_confirmed_api_revision(monkeypatch):
    from ouroboros.pricing import spend_coverage
    from ouroboros.remote_placement import bind_agent_fast
    from tests._helper_owner_words_shared import _api_row, _settings

    model, revision = "openai::helper", "a" * 32
    settings = {**_settings({**_api_row("reader", model), "processing_preference": "fast"}),
                "OPENAI_API_KEY": "fixture", "OUROBOROS_MANUAL_PRICING": {model: _RATES},
                "OUROBOROS_MODEL": model, "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "standard"},
                "OUROBOROS_WEBSEARCH_BACKEND": "ddgs"}
    monkeypatch.setattr("ouroboros.route_health.live_connection_revision_key", lambda _: "api:openai#" + revision)
    assert "Agents" not in spend_coverage(settings, live=True)[0]  # bare Fast from an older writer
    bind_agent_fast(settings, "reader", {"before": {}, "after": {"openai": revision}}, confirmed_connection="openai")
    assert "Agents" in spend_coverage(settings, live=True)[0]
    revision = "b" * 32
    assert "Agents" not in spend_coverage(settings, live=True)[0]


def _confirm_chat_fast(monkeypatch, model):
    """Use a saved Fast word and its synthetic API revision."""
    from ouroboros import provider_connections

    name = provider_connections.api_connection_for_model(model, False)
    revision = f"api:{name}#" + "a" * 32
    monkeypatch.setattr(provider_connections, "live_connection_account",
                        lambda route: revision if provider_connections.api_connection_for_model(route, False) == name else "")
    return "fast@" + json.dumps([model, False, provider_connections.processing_revision(revision)])


def test_spend_coverage_reads_the_main_chats_tier_and_only_the_work_that_runs(monkeypatch):
    """The Main chat's own tier is the tier of its work: on Main's route while the chat follows Main, else on the
    chat's own model under the same label; on a fallback entry (over the entry's own) and for a helper that takes its
    work's, never for a helper with its own Standard or on Main's route when the chat runs elsewhere. The Safety
    Supervisor's tier is its own route's alone. Only this installation's own read also resolves the retired
    environment tier its dispatch still reads."""
    from ouroboros import search_routes
    from ouroboros.pricing import spend_coverage

    monkeypatch.setattr(search_routes, "resolve_web_search_route", lambda **_kw: {"legs": []})
    settings = {"OUROBOROS_MANUAL_PRICING": {"openai::test-model": _RATES, "openai::chat-model": _RATES,
                                             "openai-compatible::m": _RATES},
                "OPENAI_API_KEY": "fixture", "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:9/v1",
                "OPENAI_COMPATIBLE_API_KEY": "fixture",
                "OUROBOROS_MODEL": "openai::test-model", "OUROBOROS_MODEL_FALLBACKS": "openai::test-model",
                "OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "off",
                "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "standard", "fallback": ["standard"]}}
    row = {"subagent_id": "x", "enabled": True, "route": {"kind": "api_model", "target_id": "openai::test-model"}}

    def gaps(config, rows=(row,), **kw):
        return set(spend_coverage(config, list(rows), **kw)[0])

    assert gaps(settings) == {"Vision"}
    fast_chat = {**settings, "OUROBOROS_MAIN_CHAT_PROCESSING": "fast"}
    assert gaps(fast_chat) == {"Vision"}  # a legacy chip cannot identify the payer
    fast_chat["OUROBOROS_MAIN_CHAT_PROCESSING"] = _confirm_chat_fast(monkeypatch, "openai::test-model")
    assert gaps(fast_chat) == {"Vision", "Main", "Fallback", "Agents"}
    assert "Agents" not in gaps(fast_chat, [{**row, "processing_preference": "standard"}])
    # The chat's own priced model is Main's work at Fast; a proxy that submits no tier keeps it ordinary, and the
    # chat's tier never reaches Main's own route there.
    assert "Main" in gaps({**fast_chat, "OUROBOROS_MAIN_CHAT_MODEL": "openai::chat-model"})
    proxy = gaps({**fast_chat, "OUROBOROS_MAIN_CHAT_MODEL": "openai-compatible::m"})
    assert "Main" not in proxy and {"Fallback", "Agents"} <= proxy
    safety_fast = {**settings, "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"safety": "fast"}}
    assert gaps(safety_fast) == {"Vision"}
    assert gaps({**safety_fast, "OUROBOROS_SAFETY_MODE": "light"}) == {"Vision", "Safety Supervisor"}
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "fast")  # an old operator's environment
    unauthored = {**settings, "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"fallback": ["standard"]}}
    assert gaps(unauthored) == {"Vision"}  # an isolated document never reads the process environment
    live = gaps(unauthored, live=True)
    assert {"Main", "Agents"} <= live and "Fallback" not in live  # the entry's own Standard outranks the default


@pytest.mark.parametrize("chat, roles, retired, expected", [
    ("openai::chat", {}, "fast", {"Main", "Fallback", "Agents"}),  # the chat's own model: lead at the retired Fast
    ("openai::primary", {}, "fast", {"Main", "Fallback", "Agents"}),  # Main's model: still the chat's work, not Main's
    ("openai::chat", {"fallback": ["standard"]}, "fast", {"Main", "Agents"}),  # an entry's own tier answers there
    ("", {"fallback": ["standard"]}, "fast", set()),  # an independent reviewer has no recorded payer
    ("", {"vision": "fast"}, "", set()),  # only Vision is Fast: no work and no helper sends at its tier
    ("openai::chat", {}, "", set()),
])
def test_costs_names_the_groups_the_dispatch_sends_in_a_special_mode(monkeypatch, chat, roles, retired, expected):
    """Costs' reading for Main, Fallback and an unbound helper is the tier the dispatch resolves for the Main chat's
    work (``model_slots.task_processing_preference``) on each route, Main's and the work's roles all Standard."""
    import os

    from ouroboros import composer_cognition, model_slots, reviewer_slot_config, route_choice, search_routes
    from ouroboros.llm_routing import resolve_target
    from ouroboros.manual_pricing import ORDINARY_MODES
    from ouroboros.pricing import spend_coverage
    from ouroboros.transport_custody import apply_processing_preference, submitted_processing_mode

    main, fallback, helper = "openai::primary", "openai::fallback", "openai::helper"
    work = dict.fromkeys(("main", "light", "vision", "consciousness"), "standard")
    config = {"OPENAI_API_KEY": "fixture", "OUROBOROS_MODEL": main, "OUROBOROS_MODEL_FALLBACKS": fallback,
              "OUROBOROS_MAIN_CHAT_MODEL": chat, "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {**work, **roles},
              "OUROBOROS_MANUAL_PRICING": dict.fromkeys((main, fallback, helper, "openai::chat"), _RATES),
              "OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "off"}
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", retired)  # an old operator's environment
    monkeypatch.setattr(model_slots, "runtime_setting",
                        lambda key, default="": config.get(key, os.environ.get(key, default)))
    monkeypatch.setattr(search_routes, "resolve_web_search_route", lambda **_kw: {"legs": []})
    chosen = composer_cognition.main_chat_choice(config)["model_choice"]
    lead = ({"source": "room", "model": chosen["model"], "use_local": False} if chosen["kind"] == "model"
            else {"source": "main"})
    task = {"metadata": {route_choice.LEAD_KEY: lead,
                         route_choice.PROCESSING_KEY: dict(route_choice.DEFAULT_PROCESSING)}}
    tiers = [model_slots.task_processing_preference(task, model_role=role)
             for role in (model_slots.task_model_binding(task)[0], "fallback:0")]

    def special(model, tier):
        target, payload = {**resolve_target(model, config), "processing_preference": tier}, {}
        apply_processing_preference(target, payload)
        return submitted_processing_mode(target, payload) not in ORDINARY_MODES

    row = {"subagent_id": "x", "recommended_use": "Review changes.", "enabled": True,
           "route": {"kind": "api_model", "target_id": helper}}
    monkeypatch.setattr(reviewer_slot_config, "runtime_catalog_settings",
                        lambda: {**config, "OUROBOROS_SUBAGENTS": {"enabled": True, "items": [row]}})
    reviewer_tier = reviewer_slot_config.catalog_review_row(None, "x").processing_preference
    sent = {"Main": special(chat or main, tiers[0]), "Fallback": special(fallback, tiers[1]),
            "Agents": any(special(helper, value) for value in (*tiers, reviewer_tier))}
    assert {name for name, spent in sent.items() if spent} == expected
    assert set(spend_coverage(config, [row], live=True)[0]) == expected | {"Vision"}  # images: never a text tariff


def test_the_main_label_separates_the_chats_own_model_from_mains_authored_tier(monkeypatch):
    """The Main chat on a model of its own runs there as the lead role: at its chip's tier, never at Main's authored
    one, so a Fast Main role does not make its Default or Standard chat uncounted — only its own Fast chip does. The
    chat's model joins Main's routes only while the owner's tariff or its own replies price it, so an empty table
    leaves the display as it was: Main's catalog-priced route stays counted and the chat's unpriced model never
    appears, while a chat on AI/ML API puts Main under its condition beside Main's OpenRouter work."""
    from ouroboros import search_routes
    from ouroboros.pricing import spend_coverage

    monkeypatch.setattr(search_routes, "resolve_web_search_route", lambda **_kw: {"legs": []})
    # Main runs Fast on a proxy that carries no native tier; the chat's own model carries its chip's.
    settings = {"OUROBOROS_MANUAL_PRICING": {"openai-compatible::m": _RATES, "openai::chat-model": _RATES},
                "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:9/v1", "OPENAI_COMPATIBLE_API_KEY": "fixture",
                "OPENAI_API_KEY": "fixture", "OUROBOROS_MODEL": "openai-compatible::m",
                "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "fast"},
                "OUROBOROS_MAIN_CHAT_MODEL": "openai::chat-model",
                "OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "off"}

    def gaps(config):
        return set(spend_coverage(config)[0])

    assert gaps(settings) == {"Vision"}  # the chat chip at Default: its own model, the lead role's default tier
    assert gaps({**settings, "OUROBOROS_MAIN_CHAT_PROCESSING": "standard"}) == {"Vision"}
    assert gaps({**settings, "OUROBOROS_MAIN_CHAT_PROCESSING": "fast"}) == {"Vision"}
    fast = _confirm_chat_fast(monkeypatch, "openai::chat-model")
    assert gaps({**settings, "OUROBOROS_MAIN_CHAT_PROCESSING": fast}) == {"Vision", "Main"}
    # An empty table leaves the display as it was: the chat's unpriced model never joins Main's catalog-priced route.
    empty = {**settings, "OUROBOROS_MODEL": "openrouter::vendor/model", "OPENROUTER_API_KEY": "fixture-key"}
    empty.pop("OUROBOROS_MANUAL_PRICING")
    assert not gaps(empty)
    priced = {**empty, "OUROBOROS_MANUAL_PRICING": {"openai::chat-model": _RATES},
              "OUROBOROS_MAIN_CHAT_PROCESSING": fast}
    assert gaps(priced) == {"Main"}  # the owner's tariff for the chat's model brings its Fast chip under Main
    reported = {**empty, "AIMLAPI_API_KEY": "fixture", "OUROBOROS_MAIN_CHAT_MODEL": "aimlapi::vendor/chat"}
    assert spend_coverage(reported) == ([], [{"name": "Main", "condition": "reported"}])
    assert spend_coverage({**reported, "OUROBOROS_MAIN_CHAT_RULES": True}) == spend_coverage(reported)
    assert gaps({**priced, "OUROBOROS_MAIN_CHAT_RULES": True}) == gaps(priced)


# What the limits can count of AI/ML API spend: a call counts only when its reply states its own price.
# ``pricing.spend_coverage`` feeds Dashboard › Costs and the setup wizard's limits step (one shared line,
# ``spendGapsWords``). AI/ML API has no price table, so a route there is neither ``Not counted`` (a reply that states
# its price does count) nor plainly counted (one that carries no sum adds nothing): it is partly counted, under the
# condition ``reported``.
_AIMLAPI_KEY = "aimlapi-test-key-not-real"
_SONNET = "aimlapi::anthropic/claude-sonnet-5.5"
_FLASH = "aimlapi::google/gemini-3.8-flash"
_REPORTED = "reported"
_NO_SEARCH = {"OUROBOROS_WEBSEARCH_BACKEND": "ddgs"}  # the free backend carries no price of its own


def _api_helper(target_id, ident="helper"):
    return {"subagent_id": ident, "enabled": True, "route": {"kind": "api_model", "target_id": target_id}}


def _routing_price_settings(*, evaluator, lead, tool):
    return {**_NO_SEARCH, "OUROBOROS_MODEL": "claudexor::codex=fixture", "OPENAI_API_KEY": "fixture",
            "AIMLAPI_API_KEY": _AIMLAPI_KEY, "OUROBOROS_SAFETY_MODE": "off",
            "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "off", "OUROBOROS_MAIN_CHAT_RULES": True,
            "OUROBOROS_MODEL_ROUTING": {
                "policy": {"router": "test-skill:route", "rules": "Choose a lead", "reads": [],
                           "evaluator": {"model": evaluator, "use_local": False}, "default": "lead",
                           "options": [{"id": "lead", "name": "Lead", "model": lead, "use_local": False},
                                       {"id": "local", "name": "Local", "model": "local-fixture", "use_local": True}]},
                "tool_models": {"test-skill": {"model": tool, "use_local": False, "reads": []}},
            }}


def test_spend_coverage_lists_configured_routing_and_tool_models_without_claiming_use():
    from ouroboros.pricing import spend_coverage

    settings = _routing_price_settings(evaluator="openai::fixture/evaluator", lead=_SONNET,
                                       tool="openai::fixture/tool")
    # The settings snapshot has neither approvals nor an installed plugin. This is price coverage, not readiness.
    assert spend_coverage(settings) == (["Configured router model", "Configured plugin tool models"],
                                        [{"name": "Configured lead options", "condition": _REPORTED}])
    profile = settings["OUROBOROS_MODEL_ROUTING"]
    assert spend_coverage({**settings, "OUROBOROS_MODEL_ROUTING": {**profile, "policy": None}}) == (
        ["Configured plugin tool models"], [])
    assert spend_coverage({**settings, "OUROBOROS_MODEL_ROUTING": {**profile, "tool_models": []}}) == (
        ["Configured router model"], [{"name": "Configured lead options", "condition": _REPORTED}])


def test_spend_coverage_tracks_the_rules_rooms_tier_only_on_its_lead(monkeypatch):
    from ouroboros.pricing import spend_coverage

    route = "openai::priced-fixture"
    settings = _routing_price_settings(evaluator=route, lead=route, tool=route)
    settings["OUROBOROS_MANUAL_PRICING"] = {route: _RATES}
    assert spend_coverage(settings) == ([], [])
    assert spend_coverage({**settings, "OUROBOROS_MAIN_CHAT_PROCESSING": "fast"}) == ([], [])
    fast = _confirm_chat_fast(monkeypatch, route)
    assert spend_coverage({**settings, "OUROBOROS_MAIN_CHAT_PROCESSING": fast}) == (
        ["Configured lead options"], [])


def test_a_role_on_aimlapi_is_partly_counted_never_hidden_and_never_not_counted():
    from ouroboros.pricing import spend_coverage

    gaps, partial = spend_coverage({"AIMLAPI_API_KEY": _AIMLAPI_KEY, "OUROBOROS_MODEL": _SONNET, **_NO_SEARCH})
    assert gaps == [], "a reply that states its price counts: no `Not counted`"
    assert partial == [{"name": "all model roles", "condition": _REPORTED}], "a reply without a sum counts nothing"


def test_roles_inheriting_main_and_explicit_ones_are_named_one_by_one():
    from ouroboros.pricing import spend_coverage

    base = {"AIMLAPI_API_KEY": _AIMLAPI_KEY, "OPENAI_API_KEY": "k", "OUROBOROS_MODEL": _SONNET, **_NO_SEARCH}
    gaps, partial = spend_coverage({**base, "OUROBOROS_MODEL_LIGHT": _FLASH})
    assert partial == [{"name": "all model roles", "condition": _REPORTED}] and gaps == []
    gaps, partial = spend_coverage({**base, "OUROBOROS_MODEL_LIGHT": "openai::gpt-6"})
    assert "Light" in gaps and "Main" not in gaps, "a route with no known price stays not counted"
    assert {"name": "Main", "condition": _REPORTED} in partial
    assert all(entry["name"] not in ("Light", "all model roles") for entry in partial)


def test_fallbacks_and_agents_on_aimlapi_are_partly_counted_beside_an_unknown_member():
    from ouroboros.pricing import spend_coverage

    settings = {"AIMLAPI_API_KEY": _AIMLAPI_KEY, "OPENAI_API_KEY": "k", "OUROBOROS_MODEL": _SONNET,
                "OUROBOROS_MODEL_FALLBACKS": _FLASH, **_NO_SEARCH}
    gaps, partial = spend_coverage(settings, {"items": [_api_helper(_SONNET)]})
    assert gaps == [] and partial == [{"name": "all model roles", "condition": _REPORTED},
                                      {"name": "Agents", "condition": _REPORTED}]
    gaps, partial = spend_coverage({**settings, "OUROBOROS_MODEL_FALLBACKS": "openai::gpt-6"},
                                   {"items": [_api_helper(_SONNET)]})
    assert "Fallback" in gaps and {"name": "Fallback", "condition": _REPORTED} not in partial
    gaps, partial = spend_coverage(settings, {"items": [_api_helper(_SONNET), _api_helper("openai::gpt-6", "other")]})
    # Both facts stay: the unpriced member is not counted, while AI/ML API's reply-priced calls still count.
    assert "Agents" in gaps and {"name": "Agents", "condition": _REPORTED} in partial
    # A listed-price OpenRouter helper beside them changes neither list: the line names the gap, never "the rest".
    three = [_api_helper(_SONNET), _api_helper("openai::gpt-6", "other"), _api_helper("openrouter::vendor/model", "third")]
    assert spend_coverage({**settings, "OPENROUTER_API_KEY": "fixture-key"}, {"items": three}) == (gaps, partial)
    # Every role unpriced, Main's chat priced by its replies: no `all model roles` hides that Main partly counts.
    gaps, partial = spend_coverage({"OPENAI_API_KEY": "k", "AIMLAPI_API_KEY": _AIMLAPI_KEY, **_NO_SEARCH,
                                    "OUROBOROS_MODEL": "openai::gpt-6", "OUROBOROS_MAIN_CHAT_MODEL": "aimlapi::vendor/chat"})
    assert "all model roles" not in gaps and "Main" in gaps and partial == [{"name": "Main", "condition": _REPORTED}]
    off = {**_api_helper(_SONNET), "enabled": False}
    assert "Agents" not in [entry["name"] for entry in spend_coverage(settings, {"items": [off]})[1]]


def test_deepseek_conditions_stay_and_a_group_under_two_conditions_is_named_once_for_each(monkeypatch):
    from ouroboros import pricing_catalog
    from ouroboros.pricing import price_source, spend_coverage

    # DeepSeek's published entry as a condition, without the retained catalog: v4 models only, off-peak and USD.
    monkeypatch.setattr(pricing_catalog, "price_condition",
                        lambda model, *, search=False: "usd" if search else (
                            "off_peak_usd" if "deepseek-v4" in model else ""))
    deepseek = {"DEEPSEEK_API_KEY": "k", "AIMLAPI_API_KEY": _AIMLAPI_KEY, "OUROBOROS_MODEL": "deepseek::deepseek-v4-pro",
                "OUROBOROS_MODEL_LIGHT": _FLASH, **_NO_SEARCH}
    gaps, partial = spend_coverage(deepseek)
    assert gaps == ["Vision"], "Vision follows Main: a text-only off-peak tariff prices none of its images"
    assert {"name": "Main", "condition": "off_peak_usd"} in partial
    assert {"name": "Light", "condition": _REPORTED} in partial
    mixed = {**deepseek, "OUROBOROS_MODEL_FALLBACKS": "deepseek::deepseek-v4-flash," + _FLASH}
    _, partial = spend_coverage(mixed)
    assert [entry for entry in partial if entry["name"] == "Fallback"] == [
        {"name": "Fallback", "condition": "off_peak_usd"}, {"name": "Fallback", "condition": _REPORTED}]
    helpers = {"items": [_api_helper("deepseek::deepseek-v4-pro"), _api_helper(_SONNET, "other")]}
    _, partial = spend_coverage(deepseek, helpers)
    assert [entry for entry in partial if entry["name"] == "Agents"] == [
        {"name": "Agents", "condition": "off_peak_usd"}, {"name": "Agents", "condition": _REPORTED}]
    # Unpriced, off-peak and reply-priced members at once: the gap and both conditions its counted calls carry.
    three = {"items": [*helpers["items"], _api_helper("openai::gpt-6", "third")]}
    gaps, partial = spend_coverage({**deepseek, "OPENAI_API_KEY": "k"}, three)
    assert "Agents" in gaps and [entry for entry in partial if entry["name"] == "Agents"] == [
        {"name": "Agents", "condition": "off_peak_usd"}, {"name": "Agents", "condition": _REPORTED}]
    # Without a reply-priced member an unpriced one still hides the published condition, as before.
    two = {"items": [_api_helper("deepseek::deepseek-v4-pro"), _api_helper("openai::gpt-6", "other")]}
    gaps, partial = spend_coverage({**deepseek, "OPENAI_API_KEY": "k"}, two)
    assert "Agents" in gaps and all(entry["name"] != "Agents" for entry in partial)
    # Every role reply-priced, the fallback chain also off-peak: no `all model roles` names Fallback a second time.
    chain = {"DEEPSEEK_API_KEY": "k", "AIMLAPI_API_KEY": _AIMLAPI_KEY, "OUROBOROS_MODEL": _SONNET,
             "OUROBOROS_MODEL_FALLBACKS": "deepseek::deepseek-v4-flash," + _FLASH, **_NO_SEARCH}
    gaps, partial = spend_coverage(chain)
    assert gaps == [] and all(entry["name"] != "all model roles" for entry in partial)
    assert [entry["condition"] for entry in partial if entry["name"] == "Fallback"] == ["off_peak_usd", _REPORTED]
    assert {"name": "Main", "condition": _REPORTED} in partial
    assert price_source("deepseek", {}, search=True) == "usd"


def test_a_search_leg_is_answered_by_its_own_route_and_never_by_the_owner_table(monkeypatch):
    from ouroboros import openrouter_attribution as endpoint, search_routes
    from ouroboros.pricing import price_source, spend_coverage

    # A search leg is priced by its provider's own search price, never by the owner's token table: that table prices
    # the call itself, and the public catalog must not reach a leg whose own route is a relocated endpoint.
    settings = {"OPENROUTER_API_KEY": "fixture-key", "OUROBOROS_CONNECTIONS": [
        {"kind": "openrouter", "name": "named", "api_key": "fixture-public"}],
        "OUROBOROS_MANUAL_PRICING": {"vendor/model": {"input": 0.06, "cache_read": 0.018, "output": 0.36}}}
    leg = {"source": "openrouter", "model": "vendor/model"}
    monkeypatch.setattr(search_routes, "resolve_web_search_route", lambda **_kw: {"legs": [leg]})
    monkeypatch.setattr(endpoint, "OPENROUTER_BASE_URL", "https://router-gateway.invalid/custom/v1")
    assert "Web search" in spend_coverage(settings)[0], "a relocated leg stays uncounted even under the owner's tariff"
    monkeypatch.setattr(endpoint, "OPENROUTER_BASE_URL", endpoint.PUBLIC_OPENROUTER_BASE_URL)
    assert "Web search" not in spend_coverage(settings)[0], "the public endpoint keeps the provider's search price"
    leg["connection"] = "named"
    assert "Web search" not in spend_coverage(settings)[0], "a named public connection keeps it too"
    assert price_source("openai-compatible", settings, "vendor/model", search=True) == "unknown"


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
    """A relocated built-in connection prices only by what it reports; no request to a catalog."""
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
    response.status_code = 200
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


@pytest.mark.parametrize("payload", [
    {"error": "secret-leak", "data": [{"id": "vendor/m", "pricing": {"prompt": "0.000001", "completion": "0.000002"}}]},
    {"error": {"message": "secret-leak"}, "data": {"id": "vendor/m", "endpoints": []}},
    {"error": "secret-leak", "data": {"id": "vendor/m", "endpoints": [{
        "tag": "vendor/std", "model_id": "vendor/m", "service_tier": None,
        "pricing": {"prompt": "0.000002", "completion": "0.000006"}}]}},
    {"error": "secret-leak", "data": [{"id": "vendor/m", "metadata": {"is_billable": False}}]},
    {"error": 0, "data": [{"id": "vendor/m"}]},
    {"data": None},
    {"data": [{"id": "  "}]},
])
def test_tariff_readers_reject_error_and_malformed_catalogs_without_echo(monkeypatch, caplog, payload):
    from ouroboros.llm_pricing import fetch_openrouter_endpoint_pricing

    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_API_KEY", "secret")
    monkeypatch.setenv("OUROBOROS_RUB_USD_RATE", "100")
    response = MagicMock()
    response.status_code = 200
    response.raise_for_status.return_value = None
    response.json.return_value = payload
    with patch("requests.get", return_value=response):
        assert fetch_openrouter_pricing(timeout_sec=5.0) == {}
        assert fetch_openrouter_endpoint_pricing("vendor/m", timeout_sec=5.0) == {}
        assert fetch_cloudru_pricing(timeout_sec=5.0) == {}
    assert "secret-leak" not in caplog.text


@pytest.mark.parametrize("error_value", [False, ""])
def test_tariff_readers_accept_non_error_flags_and_padded_ids(monkeypatch, error_value):
    from ouroboros.llm_pricing import fetch_openrouter_endpoint_pricing

    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_API_KEY", "secret")
    monkeypatch.setenv("OUROBOROS_RUB_USD_RATE", "100")
    response = MagicMock()
    response.status_code = 200
    response.raise_for_status.return_value = None
    with patch("requests.get", return_value=response):
        response.json.return_value = {"error": error_value, "data": [
            {"id": " vendor/m ", "pricing": {"prompt": "0.000002", "completion": "0.000006"}}]}
        assert fetch_openrouter_pricing(timeout_sec=5.0)["vendor/m"] == (2.0, None, None, 6.0)

        response.json.return_value = {"error": error_value, "data": {"id": "vendor/m", "endpoints": [{
            "tag": "vendor/std", "model_id": "vendor/m", "service_tier": None,
            "pricing": {"prompt": "0.000002", "completion": "0.000006"}}]}}
        assert "vendor/std" in fetch_openrouter_endpoint_pricing("vendor/m", timeout_sec=5.0)

        response.json.return_value = {"error": error_value, "data": [{"id": " vendor/m ", "metadata": {
            "is_billable": True, "prompt_tokens_cost": 100, "generated_tokens_cost": 500,
            "cache_read_tokens_cost": None, "cache_write_tokens_cost": None}}]}
        assert fetch_cloudru_pricing(timeout_sec=5.0)["cloudru/vendor/m"] == (1.0, None, None, 5.0)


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
    from ouroboros.llm_pricing import cloudru_catalog

    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_API_KEY", "offline-test")
    cloudru = cloudru_catalog().cache_key
    monkeypatch.setitem(pricing._cached_pricing, cloudru, {"cloudru/free": (0.0, 0.0, 0.0, 0.0)})
    monkeypatch.setitem(pricing._pricing_fetched_at, cloudru, time.time())
    assert zero_tariff("cloudru::free", provider="cloudru") is True
    pricing._pricing_fetched_at[cloudru] = time.time() - pricing._pricing_ttl_sec() - 1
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
    from ouroboros import llm_route_options

    rows, _ = endpoint_catalog
    rows.append(_endpoint("vendor/ultra", "0.00001", "0.00004", service_tier="ultrafast"))
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority") == pytest.approx(0.0115)
    monkeypatch.setattr(llm_route_options, "_resolve_or_provider", lambda routing=None: {"order": ["vendor/ultra"]})
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority") == pytest.approx(0.03)
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="default") == pytest.approx(0.03)


def test_a_candidates_own_routing_fact_outranks_what_the_settings_say_now(endpoint_catalog, monkeypatch):
    """A reservation prices the routing its sealed candidate carries (``routing_pinned``), never a setting read later;
    without a candidate the settings decide. The host's filters (``require_parameters``/``allow_fallbacks``, as the
    ``resilience``/``repro`` presets) keep a tier pool, never a Flex one: dropping every Flex endpoint may route the
    call normally, so the whole list bounds it."""
    from ouroboros import llm_route_options
    from ouroboros.pricing import wrapup_screen_bound

    rows, _ = endpoint_catalog
    rows.append(_endpoint("vendor/ultra", "0.00001", "0.00004", service_tier="ultrafast"))
    monkeypatch.setattr(llm_route_options, "_resolve_or_provider", lambda routing=None: {"order": ["vendor/ultra"]})
    assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority",
                                  routing_pinned=False) == pytest.approx(0.0115)
    for narrowing in ({"allow_fallbacks": True}, {"allow_fallbacks": False, "require_parameters": True}):
        monkeypatch.setattr(llm_route_options, "_resolve_or_provider", lambda routing=None, value=narrowing: dict(value))
        assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority") == pytest.approx(0.0115)
        assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="priority",
                                      routing_pinned=True) == pytest.approx(0.03)
        assert estimate_cost_optional("vendor/tier-model", 1000, 500, processing_mode="flex") == pytest.approx(0.03)
    monkeypatch.setattr(llm_route_options, "_resolve_or_provider", lambda routing=None: {})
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


def test_a_named_openrouter_connection_key_outranks_its_kind_and_a_bare_id_keeps_its_namespace():
    named, kind = {**_RATES, "input": 1.0}, {**_RATES, "input": 9.0}
    table = {"openrouter@default::vendor/m": named, "openrouter::vendor/m": kind}
    assert _manual(table, "openrouter::vendor/m")[0] == 1.0  # ``@default`` names the built-in connection
    assert _manual(table, "vendor/m", "openrouter")[0] == 1.0
    assert _manual({"openrouter/auto": named}, "openrouter::openrouter/auto")[0] == 1.0  # a bare id, never a kind
    assert _manual({"meta/llama-x": named}, "openai-compatible::meta/llama-x")[0] == 1.0


@pytest.mark.parametrize("reverse", [False, True], ids=["literal-first", "explicit-first"])
def test_a_key_whose_head_names_no_route_kind_is_a_literal_model_id(reverse):
    """``vendor@x::m`` names no provider or connection: it is the literal model id (any route serving exactly that
    name), so an explicit ``openrouter::vendor@x::m`` outranks it in either table order. An explicit kind still
    qualifies a native id that itself contains ``::``, for that kind alone."""
    from ouroboros import manual_pricing

    literal, explicit = {**_RATES, "input": 1.0}, {**_RATES, "input": 2.0}
    table = {"vendor@x::m": literal, "openrouter::vendor@x::m": explicit}
    table = dict(reversed(table.items())) if reverse else table
    relocated = {"provider": "openrouter", "resolved_model": "vendor@x::m", "connection": "",
                 "base_url": "https://private.invalid/v1"}
    assert manual_pricing._selected(relocated, table)[0] == "openrouter::vendor@x::m"
    assert _manual(table, "openrouter::vendor@x::m")[0] == 2.0
    assert _manual({"vendor@x::m": literal}, "openai-compatible::vendor@x::m")[0] == 1.0  # literal: any kind
    assert _manual({"vendor::m": literal}, "openrouter::other") is None
    native = {"openai::x::y": explicit}
    assert _manual(native, "openai::x::y")[0] == 2.0 and _manual(native, "openai-compatible::x::y") is None


def test_text_parts_of_a_real_history_are_text_and_media_anywhere_in_it_is_not():
    from ouroboros._usage_response import usage_from_response
    from ouroboros._usage_settlement import has_nontext_usage
    from ouroboros.transport_custody import carries_nontext_input

    fixture = pathlib.Path(__file__).parent / "fixtures/llm_wire/anthropic/claude-sonnet-5/native_nonstream.json"
    reply = json.loads(fixture.read_text(encoding="utf-8"))  # thinking, text and two tool_use blocks, as served
    history = {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "read it"}]},
        {"role": "assistant", "content": [*reply["content"], {"type": "redacted_thinking", "data": "x"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [{"type": "text", "text": "4"}]}]},
    ], "input": [{"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "no"}]}]}
    assert not carries_nontext_input(history)
    assert "unpriced" not in _pin({"provider": "anthropic", "usage_model": "anthropic/m"}, {"model": "m", **history})[
        "cost_evidence"]["manual_tariff"]
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}
    for media in ({"messages": [{"role": "user", "content": [image]}]},
                  {"messages": [{"role": "user", "content": [{"type": "document", "source": {"type": "text"}}]}]},
                  {"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]},
                  {"messages": [{"role": "user", "content": [{"type": "tool_result", "content": [image]}]}]},
                  {"messages": [{"role": "user", "content": "look", "images": ["AA=="]}]}):  # Ollama's own field
        assert carries_nontext_input(media), media
    assert not carries_nontext_input({"messages": [{"role": "user", "content": "look", "images": []}]})
    usage = usage_from_response(reply, payload=reply, provider="anthropic")[0]
    assert usage["output_tokens_details"]["thinking_tokens"] and not has_nontext_usage(usage)  # inside the output
    assert has_nontext_usage({**usage, "thinking_tokens": 3})  # an axis of its own (Realtime, Live)


def test_a_role_the_flat_tariff_cannot_price_is_not_counted_on_it(monkeypatch):
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.pricing import spend_coverage

    settings = {"OUROBOROS_MANUAL_PRICING": {"openai-compatible::m": _RATES, "openai::m": _RATES},
                "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:9/v1", "OPENAI_COMPATIBLE_API_KEY": "fixture",
                "OUROBOROS_MODEL": "openai-compatible::m", "OUROBOROS_MODEL_VISION": "openai-compatible::m"}
    assert spend_coverage(settings, {"items": []})[0] == ["Vision"]  # every Vision call carries an image
    fast = {**settings, "OUROBOROS_PROCESSING_PREFERENCE": "fast"}  # a compatible route sends no tier: still text
    assert spend_coverage(fast, {"items": []})[0] == ["Vision"]
    native = {**fast, "OPENAI_API_KEY": "fixture", "OUROBOROS_MODEL": "openai::m", "OUROBOROS_MODEL_VISION": ""}
    assert not resolve_processing_preference("main", settings=native, model="openai::m")
    # The key also enables OpenAI search on Auto. Its tool charge falls outside the text tariff.
    assert spend_coverage(native, {"items": []})[0] == ["Vision", "Web search"]
    assert spend_coverage({**native, **_NO_SEARCH}, {"items": []})[0] == ["Vision"]
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", native.pop("OUROBOROS_PROCESSING_PREFERENCE"))
    assert spend_coverage(native, {"items": []})[0] == ["Vision", "Web search"]
    assert resolve_processing_preference("main", settings=native, model="openai::m", allow_env_fallback=True) == "fast"
    assert spend_coverage(native, {"items": []}, live=True)[0] == ["all model roles", "Web search"]
