"""What the limits can count of AI/ML API spend: a call counts only when its reply states its own price.

``pricing.spend_coverage`` feeds Dashboard › Costs and the setup wizard's limits step (one shared line,
``spendGapsWords``). AI/ML API has no price table, so a route there is neither ``Not counted`` (a reply that states its
price does count) nor plainly counted (one that carries no sum adds nothing): it is partly counted, under the
condition ``reported``.
"""

from __future__ import annotations

import pytest

from ouroboros import pricing_catalog
from ouroboros.pricing import price_source, spend_coverage

_KEY = "aimlapi-test-key-not-real"
_SONNET = "aimlapi::anthropic/claude-sonnet-5.5"
_FLASH = "aimlapi::google/gemini-3.8-flash"
_REPORTED = "reported"
_NO_SEARCH = {"OUROBOROS_WEBSEARCH_BACKEND": "ddgs"}  # the free backend carries no price of its own


def _api_helper(target_id, ident="helper"):
    return {"subagent_id": ident, "enabled": True, "route": {"kind": "api_model", "target_id": target_id}}


@pytest.fixture
def deepseek_off_peak(monkeypatch):
    """DeepSeek's published entry as a condition, without the retained catalog: v4 models only, off-peak and USD."""
    monkeypatch.setattr(pricing_catalog, "price_condition",
                        lambda model, *, search=False: "usd" if search else (
                            "off_peak_usd" if "deepseek-v4" in model else ""))


def test_an_aimlapi_route_is_priced_only_by_what_its_reply_states():
    assert price_source("aimlapi") == _REPORTED
    assert price_source("openrouter", {}) == "catalog" and price_source("openai", {}) == "unknown"


def test_a_role_on_aimlapi_is_partly_counted_never_hidden_and_never_not_counted():
    gaps, partial = spend_coverage({"AIMLAPI_API_KEY": _KEY, "OUROBOROS_MODEL": _SONNET, **_NO_SEARCH})
    assert gaps == [], "a reply that states its price counts: no `Not counted`"
    assert partial == [{"name": "all model roles", "condition": _REPORTED}], "a reply without a sum counts nothing"


def test_roles_inheriting_main_and_explicit_ones_are_named_one_by_one():
    base = {"AIMLAPI_API_KEY": _KEY, "OPENAI_API_KEY": "k", "OUROBOROS_MODEL": _SONNET, **_NO_SEARCH}
    gaps, partial = spend_coverage({**base, "OUROBOROS_MODEL_LIGHT": _FLASH})
    assert partial == [{"name": "all model roles", "condition": _REPORTED}] and gaps == []
    gaps, partial = spend_coverage({**base, "OUROBOROS_MODEL_LIGHT": "openai::gpt-6"})
    assert "Light" in gaps and "Main" not in gaps, "a route with no known price stays not counted"
    assert {"name": "Main", "condition": _REPORTED} in partial
    assert all(entry["name"] not in ("Light", "all model roles") for entry in partial)


def test_fallbacks_and_agents_on_aimlapi_are_partly_counted_and_one_unknown_member_is_not_counted():
    settings = {"AIMLAPI_API_KEY": _KEY, "OPENAI_API_KEY": "k", "OUROBOROS_MODEL": _SONNET,
                "OUROBOROS_MODEL_FALLBACKS": _FLASH, **_NO_SEARCH}
    gaps, partial = spend_coverage(settings, {"items": [_api_helper(_SONNET)]})
    assert gaps == [] and partial == [{"name": "all model roles", "condition": _REPORTED},
                                      {"name": "Agents", "condition": _REPORTED}]
    gaps, partial = spend_coverage({**settings, "OUROBOROS_MODEL_FALLBACKS": "openai::gpt-6"},
                                   {"items": [_api_helper(_SONNET)]})
    assert "Fallback" in gaps and {"name": "Fallback", "condition": _REPORTED} not in partial
    gaps, partial = spend_coverage(settings, {"items": [_api_helper(_SONNET), _api_helper("openai::gpt-6", "other")]})
    assert "Agents" in gaps and {"name": "Agents", "condition": _REPORTED} not in partial, "an unknown member is not counted"
    off = {**_api_helper(_SONNET), "enabled": False}
    assert "Agents" not in [entry["name"] for entry in spend_coverage(settings, {"items": [off]})[1]]


def test_deepseek_conditions_stay_and_a_group_under_two_conditions_is_named_once_for_each(deepseek_off_peak):
    deepseek = {"DEEPSEEK_API_KEY": "k", "AIMLAPI_API_KEY": _KEY, "OUROBOROS_MODEL": "deepseek::deepseek-v4-pro",
                "OUROBOROS_MODEL_LIGHT": _FLASH, "OUROBOROS_WEBSEARCH_BACKEND": "ddgs"}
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
    assert price_source("deepseek", {}, search=True) == "usd"
