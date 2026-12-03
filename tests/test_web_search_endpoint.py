"""Endpoint routing across actual HTTP consumers, over fake HTTP peers only."""
from __future__ import annotations

import asyncio
import copy
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from openai import APIStatusError

from ouroboros import openrouter_attribution as endpoint
from ouroboros.gateway import models as catalog
from ouroboros.llm import LLMClient, openrouter_web_search_server_tool
from ouroboros.tools import search
from ouroboros.transport_custody import provider_reported_cost_only
from supervisor import state
from tests._openrouter_wire import (
    _ABSENT, _COMPLETION, _OR, _chat, _identity, _keepalive_wire, _peer, _socket_wire,
)
from tests._openrouter_wire import isolated as isolated

_GATEWAY = "https://router-gateway.invalid/custom/v1"
_MODEL = "vendor/model"
_KEY = "synthetic-router-key"
_SEARCH = "search for a public library catalog"
_SOURCE = {"url": "https://library.example/catalog", "title": "Library catalog", "content": "Search the catalog."}
_ANSWER = "The library catalog is searchable online."
pytestmark = pytest.mark.usefixtures("isolated")


def _ctx():
    return SimpleNamespace(pending_events=[])


def _settings(monkeypatch, base_url):
    monkeypatch.setattr(endpoint, "OPENROUTER_BASE_URL", base_url)
    monkeypatch.setenv("OUROBOROS_WEBSEARCH_BACKEND", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", _KEY)
    monkeypatch.delenv("OUROBOROS_CONNECTIONS", raising=False)
    return f"openrouter::{_MODEL}"


def _query(model):
    return json.loads(search._web_search(_ctx(), _SEARCH, model=model))


def _catalog(settings, provider_id="openrouter"):
    async def get():
        async with httpx.AsyncClient(follow_redirects=True, trust_env=False) as client:
            return {descriptor["id"]: await load(client) for descriptor, load in
                    catalog._provider_specs(settings, provider_id=provider_id)}

    return asyncio.run(get())


@pytest.mark.parametrize("base_url,public_origin,public_api", [
    (_OR, True, True), ("https://openrouter.ai/api/v1/example", True, False), (_GATEWAY, False, False),
])
def test_one_owner_binds_chat_search_readiness_catalog_and_usage(monkeypatch, base_url, public_origin, public_api):
    sent = []

    def handle(request):
        sent.append(request)
        if request.url.path.endswith("/auth/key"):
            return httpx.Response(200, json={"data": {"usage": 1, "usage_daily": 0.25}})
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": _MODEL, "name": "Model"}]})
        assert request.url.path.endswith("/chat/completions")
        if "tools" in json.loads(request.content):
            completion = copy.deepcopy(_COMPLETION)
            completion["choices"][0]["message"].update(content=_ANSWER, annotations=[{
                "type": "url_citation", "url_citation": _SOURCE,
            }])
            return httpx.Response(200, json=completion)
        return httpx.Response(200, json=_COMPLETION)

    client = LLMClient()  # The same instance sees the owner patched after initialization.
    route = _settings(monkeypatch, base_url)
    _keepalive_wire(monkeypatch, handle)
    _socket_wire(monkeypatch, handle)
    settings = {"OPENROUTER_API_KEY": _KEY}
    target = client.resolve_remote_target(route)
    assert target["base_url"] == base_url
    assert target["supports_generation_cost"] is public_api
    assert provider_reported_cost_only(target) is not public_api
    _, (message, _usage) = _chat(route, "sync", client)
    assert message["content"] == "ok"
    search_result = _query(route)
    assert search_result["answer"] == _ANSWER
    assert (search_result["answer_type"], search_result["backend"]) == ("summary", "openrouter_server_tool")
    assert search_result["sources"] == [{"url": _SOURCE["url"], "title": _SOURCE["title"], "snippet": _SOURCE["content"]}]
    assert (search_result["model"], search_result["reported_model"]) == (_MODEL, _MODEL)
    assert search_result["ledger_attempt_ids"]
    assert client.probe_provider_readiness(route, settings=settings)["ok"]
    assert _catalog(settings)["openrouter"][0]["id"] == _MODEL
    observed = state.check_openrouter_ground_truth(_KEY)
    assert observed == ({"total_usd": 1, "daily_usd": 0.25} if public_api else None)
    urls = [base_url + suffix for suffix in ["/chat/completions"] * 3 + ["/models"]]
    if public_api:
        urls.append(base_url + "/auth/key")
    assert [str(request.url) for request in sent] == urls
    assert all(request.headers["authorization"] == f"Bearer {_KEY}" for request in sent)
    for request in sent[:3]:
        assert _identity(request) == (endpoint.OPENROUTER_APP_HEADERS if public_origin else _ABSENT)
        assert request.headers.get("x-openrouter-metadata") == ("enabled" if public_origin else None)
    # One rule for the three Chat producers (Chat, the search leg, Settings Test): the public API's compression opt-out,
    # never another namespace on the same origin or a gateway (#3578); the search keeps its tool and gains no other field.
    opt_out = [{"id": "context-compression", "enabled": False}]
    expected_search = {
        "messages": [{"role": "user", "content": _SEARCH}], "model": _MODEL,
        "tools": [{"type": "openrouter:web_search", "parameters": {
            "search_context_size": "medium", "max_total_results": 10,
        }}], **({"plugins": opt_out} if public_api else {}),
    }
    assert json.loads(sent[1].content) == expected_search
    assert [json.loads(request.content).get("plugins") for request in sent[:3]] == [opt_out if public_api else None] * 3
    assert json.loads(sent[2].content)["provider"] == {"allow_fallbacks": False}  # the Test's own routing stays


def test_builtin_and_named_openrouter_keys_remain_bound_to_their_origins(monkeypatch):
    sent = []
    gateway = "http://gateway.invalid/api/v1"
    key_b = "synthetic-public-search-key"
    builtin = _settings(monkeypatch, gateway)
    row = {"kind": "openrouter", "name": "search", "api_key": key_b, "enabled": True}
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([row]))
    settings = {"OPENROUTER_API_KEY": _KEY, "OUROBOROS_CONNECTIONS": [row]}
    named = f"openrouter@search::{_MODEL}"

    def handle(request):
        sent.append(request)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": _MODEL, "name": "Model"}]})
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(200, json=_COMPLETION)

    _keepalive_wire(monkeypatch, handle)
    _socket_wire(monkeypatch, handle)
    client = LLMClient()
    assert _chat(builtin, "sync", client)[1][0]["content"] == "ok"
    assert _chat(named, "sync", client)[1][0]["content"] == "ok"
    assert _query(named)["answer"] == "ok"
    assert client.probe_provider_readiness(named, settings=settings)["ok"]
    loaded = _catalog(settings, provider_id=None)  # Actual all-connections enumeration.
    assert set(loaded) == {"openrouter", "openrouter@search"}
    assert loaded["openrouter@search"][0]["value"] == named
    assert state.check_openrouter_ground_truth(_KEY) is None
    assert [(str(request.url), request.headers["authorization"]) for request in sent] == [
        (gateway + "/chat/completions", f"Bearer {_KEY}"),
        *((_OR + "/chat/completions", f"Bearer {key_b}") for _ in range(3)),
        (gateway + "/models", f"Bearer {_KEY}"),
        (_OR + "/models", f"Bearer {key_b}"),
    ]
    assert _identity(sent[0]) == _ABSENT
    assert "x-openrouter-metadata" not in sent[0].headers
    assert all(_identity(request) == endpoint.OPENROUTER_APP_HEADERS for request in sent[1:4])


@pytest.mark.parametrize("base_url", [_OR, _OR + "/example", _GATEWAY])
def test_dedicated_chat_and_search_never_follow_a_redirect(monkeypatch, base_url):
    sent = []
    route = _settings(monkeypatch, base_url)
    redirect_from = httpx.URL(base_url).host
    redirect_to = _OR + "/other/chat/completions"
    _keepalive_wire(monkeypatch, _peer(sent, redirect_from=redirect_from, location=redirect_to))
    with pytest.raises(APIStatusError) as refusal:
        _chat(route, "sync")
    assert refusal.value.response.status_code == 307
    assert "answer" not in _query(route)
    assert [str(request.url) for request in sent] == [base_url + "/chat/completions"] * 2
    assert all(request.headers["authorization"] == f"Bearer {_KEY}" for request in sent)


def test_spend_coverage_does_not_lend_public_tariffs_to_gateway_search(monkeypatch):
    from ouroboros.pricing import spend_coverage
    from ouroboros import search_routes

    settings = {"OPENROUTER_API_KEY": _KEY, "OUROBOROS_CONNECTIONS": [
        {"kind": "openrouter", "name": "named", "api_key": "fixture-public"}]}
    monkeypatch.setattr(endpoint, "OPENROUTER_BASE_URL", _GATEWAY)
    leg = {"source": "openrouter", "model": _MODEL}
    monkeypatch.setattr(search_routes, "resolve_web_search_route", lambda **_kw: {"legs": [leg]})
    assert "Web search" in spend_coverage(settings)[0]
    leg["connection"] = "named"
    assert "Web search" not in spend_coverage(settings)[0]
    leg.pop("connection")
    monkeypatch.setattr(endpoint, "OPENROUTER_BASE_URL", _OR)
    assert "Web search" not in spend_coverage(settings)[0]


def test_low_level_search_without_a_resolved_target_stays_public(monkeypatch):
    sent = []
    _settings(monkeypatch, _GATEWAY)
    _keepalive_wire(monkeypatch, _peer(sent))
    assert openrouter_web_search_server_tool(api_key=_KEY, model=_MODEL, query=_SEARCH,
                                             search_context_size="medium")
    [request] = sent
    assert str(request.url) == _OR + "/chat/completions"
    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert _identity(request) == endpoint.OPENROUTER_APP_HEADERS
    assert "x-openrouter-metadata" not in request.headers  # unchanged fallback wire


@pytest.mark.parametrize("base_url", [_OR, _GATEWAY])
def test_low_level_search_legacy_target_recomputes_wire_policy(monkeypatch, base_url):
    sent = []
    _keepalive_wire(monkeypatch, _peer(sent, redirect_from=httpx.URL(base_url).host,
                                      location=base_url + "/other/chat/completions"))
    target = {"provider": "openrouter", "base_url": base_url, "api_key": _KEY,
              "resolved_model": _MODEL, "usage_model": _MODEL,
              "default_headers": endpoint.OPENROUTER_APP_HEADERS, "supports_generation_cost": True}
    with pytest.raises(APIStatusError) as refusal:
        openrouter_web_search_server_tool(api_key=_KEY, model=_MODEL, query=_SEARCH,
                                          search_context_size="medium", target=target)
    assert refusal.value.response.status_code == 307
    [request] = sent
    assert str(request.url) == base_url + "/chat/completions"
    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert _identity(request) == (endpoint.OPENROUTER_APP_HEADERS if base_url == _OR else _ABSENT)


@pytest.mark.parametrize("status,error,advances", [
    (401, {"code": 401, "message": "opaque refusal"}, False),
    (403, {"code": 403, "message": "opaque refusal"}, False),
    (404, {"code": "model_not_found", "type": "invalid_request_error",
           "message": "No endpoints found for vendor/model."}, True),
])
def test_gateway_http_refusal_preserves_search_custody(monkeypatch, status, error, advances):
    sent = []
    _settings(monkeypatch, _GATEWAY)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-anthropic-key")
    monkeypatch.setenv("OUROBOROS_WEBSEARCH_BACKEND", "auto")
    monkeypatch.setitem(sys.modules, "anthropic", ModuleType("anthropic"))
    another = MagicMock(return_value=json.dumps({"answer": "other source", "backend": "anthropic_server_tool"}))
    monkeypatch.setattr(search, "_web_search_anthropic", another)
    monkeypatch.setattr(search, "_web_search_ddgs", lambda *_a, **_kw: pytest.fail("unexpected scraper leg"))

    def refusal(request):
        sent.append(request)
        return httpx.Response(status, json={"error": error})

    _keepalive_wire(monkeypatch, refusal)
    result = json.loads(search._web_search(_ctx(), _SEARCH))
    assert [str(request.url) for request in sent] == [_GATEWAY + "/chat/completions"]
    assert another.called is advances
    if advances:
        assert result["answer"] == "other source"
    else:
        assert result["reason_code"] == "provider_outcome_unknown"
