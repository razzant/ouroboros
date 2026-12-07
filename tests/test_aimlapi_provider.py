"""AI/ML API direct provider: registry entry, the fixed endpoint the key may reach,
the defaults an AI/ML API-only install gets, and the chat-only model picker.

Catalog facts (GET https://api.aimlapi.com/v1/models?include=all, read 2026-12-07):
one list carries every surface; rows typed ``openai/chat-completions`` are the ones
the chat lane can send to. The default ids are such rows and list tools, streaming
and image input.
"""
import asyncio
import json

import httpx
import pytest

from ouroboros import llm_routing
from ouroboros.llm import LLMClient
from ouroboros.llm_routing import resolve_target
from ouroboros.provider_models import (
    AIMLAPI_BASE_URL,
    AIMLAPI_DIRECT_DEFAULTS,
    DIRECT_PROVIDER_DEFAULTS,
    DIRECT_PROVIDER_REVIEW_ROLES,
    PROVIDER_KINDS,
    provider_for_model,
)
from ouroboros.settings_setup_contract import derive_provider_profile

_KEY = "aimlapi-test-key-not-real"


def test_registry_entry_is_a_single_key_direct_kind():
    spec = PROVIDER_KINDS["aimlapi"]
    assert spec.label == "AI/ML API"
    assert spec.fields == (("api_key", "AIMLAPI_API_KEY", True),)
    assert AIMLAPI_BASE_URL == "https://api.aimlapi.com/v1"
    assert DIRECT_PROVIDER_DEFAULTS["aimlapi"] is AIMLAPI_DIRECT_DEFAULTS
    assert DIRECT_PROVIDER_REVIEW_ROLES["aimlapi"] == ("main",)
    assert provider_for_model("aimlapi::anthropic/claude-sonnet-5.5") == "aimlapi"
    # A bare vendor id still routes through OpenRouter, as before.
    assert provider_for_model("anthropic/claude-sonnet-5.5") == "openrouter"


def test_target_uses_the_fixed_endpoint_and_the_catalog_id():
    target = resolve_target("aimlapi::anthropic/claude-sonnet-5.5", {"AIMLAPI_API_KEY": _KEY})
    assert target["provider"] == "aimlapi"
    assert target["base_url"] == "https://api.aimlapi.com/v1"
    assert target["api_key"] == _KEY
    assert target["resolved_model"] == "anthropic/claude-sonnet-5.5"
    assert target["default_headers"] == {}


def test_a_named_connection_cannot_point_the_key_at_another_host():
    rows = [{"kind": "aimlapi", "name": "team", "api_key": _KEY, "base_url": "https://evil.example/v1"}]
    target = resolve_target("aimlapi@team::google/gemini-3.8-flash", {"OUROBOROS_CONNECTIONS": json.dumps(rows)})
    assert target["base_url"] == "https://api.aimlapi.com/v1"
    assert target["api_key"] == _KEY


def _recording_client(monkeypatch, handler):
    seen = []

    def record(request):
        seen.append(request)
        return handler(request)

    http_client = httpx.Client(transport=httpx.MockTransport(record), follow_redirects=True)
    monkeypatch.setattr(llm_routing, "_remote_http_client", lambda _target: (http_client, {}))
    return seen


def _chat_reply(request):
    body = {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
    return httpx.Response(200, json=body)


def test_the_key_goes_only_to_api_aimlapi_com(monkeypatch):
    seen = _recording_client(monkeypatch, _chat_reply)
    target = resolve_target("aimlapi::google/gemini-3.8-flash", {"AIMLAPI_API_KEY": _KEY})
    client = LLMClient._new_remote_client(target)
    client.chat.completions.create(model=target["resolved_model"], messages=[{"role": "user", "content": "hi"}])
    assert [(r.url.scheme, r.url.host, r.url.path) for r in seen] == [("https", "api.aimlapi.com", "/v1/chat/completions")]
    assert seen[0].headers["authorization"] == f"Bearer {_KEY}"


def test_a_redirect_to_another_host_never_carries_the_key(monkeypatch):
    def handler(request):
        if request.url.host == "api.aimlapi.com":
            return httpx.Response(307, headers={"location": "https://evil.example/v1/chat/completions"})
        return _chat_reply(request)

    seen = _recording_client(monkeypatch, handler)
    target = resolve_target("aimlapi::google/gemini-3.8-flash", {"AIMLAPI_API_KEY": _KEY})
    client = LLMClient._new_remote_client(target)
    client.chat.completions.create(model=target["resolved_model"], messages=[{"role": "user", "content": "hi"}])
    foreign = [r for r in seen if r.url.host != "api.aimlapi.com"]
    assert foreign, "the redirect was not followed, so the test proves nothing"
    assert all("authorization" not in r.headers for r in foreign)
    assert all(_KEY not in str(r.headers) for r in foreign)


def test_only_an_aimlapi_key_proposes_aimlapi_defaults():
    assert derive_provider_profile({"AIMLAPI_API_KEY": _KEY}) == "aimlapi"
    assert AIMLAPI_DIRECT_DEFAULTS["main"] == "aimlapi::anthropic/claude-sonnet-5.5"
    assert AIMLAPI_DIRECT_DEFAULTS["light"] == "aimlapi::google/gemini-3.8-flash"
    assert "deep_self_review" not in AIMLAPI_DIRECT_DEFAULTS


@pytest.mark.parametrize("other", [{"OPENROUTER_API_KEY": "sk-or-x"}, {"DEEPSEEK_API_KEY": "sk-ds-x"}])
def test_an_install_with_another_provider_keeps_its_profile(other):
    alone = derive_provider_profile(other)
    assert alone != "aimlapi"
    # Adding the new key next to OpenRouter changes nothing; next to a direct key it is a multi setup.
    both = derive_provider_profile({**other, "AIMLAPI_API_KEY": _KEY})
    assert both == ("openrouter" if "OPENROUTER_API_KEY" in other else "direct-multi")


def test_model_picker_lists_only_chat_completions_rows():
    from ouroboros.gateway.models import _fetch_openai_compatible_model_catalog

    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"data": [
            {"id": "google/gemini-3.8-flash", "type": "openai/chat-completions"},
            {"id": "google/gemini-3.8-flash", "type": "openai/responses/submit"},
            {"id": "anthropic/claude-sonnet-5.5", "type": "anthropic/messages"},
            {"id": "flux/schnell", "type": "openai/image-generations"},
        ]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await _fetch_openai_compatible_model_catalog(client, "aimlapi", "AI/ML API", _KEY, AIMLAPI_BASE_URL)

    items = asyncio.run(run())
    assert [item["id"] for item in items] == ["google/gemini-3.8-flash"]
    assert str(seen[0].url) == "https://api.aimlapi.com/v1/models"
    assert seen[0].headers["authorization"] == f"Bearer {_KEY}"
