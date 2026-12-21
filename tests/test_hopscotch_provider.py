"""Hopscotch direct provider: registry entry, the fixed endpoint the key may reach, the
defaults a Hopscotch-only install gets, the chat-only model picker and GLM's effort tiers.

Catalog facts (GET https://api.hopscotchlabs.ai/v1/models with the key, read 2026-12-21):
ids are pinned ``vendor/model`` (Hopscotch's API refuses a bare id); one list carries every surface and
each row's ``uniblock.endpoint_families`` names the ones it serves.
"""
import asyncio
import json

import httpx
import pytest

from ouroboros.llm import LLMClient
from ouroboros.llm_routing import resolve_target
from ouroboros.provider_models import (
    DIRECT_PROVIDER_DEFAULTS,
    DIRECT_PROVIDER_REVIEW_ROLES,
    HOPSCOTCH_BASE_URL,
    HOPSCOTCH_DIRECT_DEFAULTS,
    PROVIDER_KINDS,
    provider_for_model,
)
from ouroboros.settings_setup_contract import derive_provider_profile

_KEY = "hopscotch-test-key-not-real"


def test_registry_entry_is_a_single_key_direct_kind():
    spec = PROVIDER_KINDS["hopscotch"]
    assert spec.label == "Hopscotch"
    assert spec.fields == (("api_key", "HOPSCOTCH_API_KEY", True),)
    assert HOPSCOTCH_BASE_URL == "https://api.hopscotchlabs.ai/v1"
    assert DIRECT_PROVIDER_DEFAULTS["hopscotch"] is HOPSCOTCH_DIRECT_DEFAULTS
    assert DIRECT_PROVIDER_REVIEW_ROLES["hopscotch"] == ("main",)
    assert provider_for_model("hopscotch::z-ai/glm-5.3") == "hopscotch"
    # A bare vendor id keeps the default unprefixed route, as before.
    assert provider_for_model("z-ai/glm-5.3") == "openrouter"


def test_target_uses_the_fixed_endpoint_and_the_pinned_id():
    target = resolve_target("hopscotch::z-ai/glm-5.3", {"HOPSCOTCH_API_KEY": _KEY})
    assert target["provider"] == "hopscotch"
    assert target["base_url"] == "https://api.hopscotchlabs.ai/v1"
    assert target["api_key"] == _KEY
    assert target["resolved_model"] == "z-ai/glm-5.3"
    assert target["default_headers"] == {}
    assert target["follow_redirects"] is False


def test_a_named_connection_cannot_point_the_key_at_another_host():
    rows = [{"kind": "hopscotch", "name": "team", "api_key": _KEY, "base_url": "https://evil.example/v1"}]
    target = resolve_target("hopscotch@team::z-ai/glm-5.3-flash", {"OUROBOROS_CONNECTIONS": json.dumps(rows)})
    assert target["base_url"] == "https://api.hopscotchlabs.ai/v1"
    assert target["api_key"] == _KEY


def _recording_client(monkeypatch, handler):
    """Every request the route's real SDK client sends; only the wire beneath it is synthetic."""
    from ouroboros import net_transport

    seen = []

    def record(request):
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(net_transport, "env_proxies_configured", lambda: False)
    monkeypatch.setattr(net_transport, "remote_httpx_transport", lambda *_args, **_kwargs: httpx.MockTransport(record))
    return seen


def _chat_reply(_request):
    body = {"id": "x", "object": "chat.completion", "created": 0, "model": "z-ai/glm-5.3", "provider": "z-ai",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
    return httpx.Response(200, json=body)


def test_the_key_goes_only_to_api_hopscotchlabs_ai(monkeypatch):
    seen = _recording_client(monkeypatch, _chat_reply)
    target = resolve_target("hopscotch::z-ai/glm-5.3", {"HOPSCOTCH_API_KEY": _KEY})
    client = LLMClient._new_remote_client(target)
    client.chat.completions.create(model=target["resolved_model"], messages=[{"role": "user", "content": "hi"}])
    assert [(r.url.scheme, r.url.host, r.url.path) for r in seen] == [
        ("https", "api.hopscotchlabs.ai", "/v1/chat/completions")]
    assert seen[0].headers["authorization"] == f"Bearer {_KEY}"


def test_a_redirect_is_the_reply_and_never_carries_the_key(monkeypatch):
    import openai

    def handler(request):
        if request.url.host == "api.hopscotchlabs.ai":
            return httpx.Response(307, headers={"location": "https://evil.example/v1/chat/completions"})
        return _chat_reply(request)

    seen = _recording_client(monkeypatch, handler)
    target = resolve_target("hopscotch::z-ai/glm-5.3", {"HOPSCOTCH_API_KEY": _KEY})
    with pytest.raises(openai.APIStatusError) as redirected:
        LLMClient._new_remote_client(target).chat.completions.create(
            model=target["resolved_model"], messages=[{"role": "user", "content": "hi"}])
    assert redirected.value.status_code == 307
    assert [r.url.host for r in seen] == ["api.hopscotchlabs.ai"]


def test_only_a_hopscotch_key_proposes_hopscotch_defaults():
    assert derive_provider_profile({"HOPSCOTCH_API_KEY": _KEY}) == "hopscotch"
    assert HOPSCOTCH_DIRECT_DEFAULTS["main"] == "hopscotch::z-ai/glm-5.3"
    assert HOPSCOTCH_DIRECT_DEFAULTS["light"] == "hopscotch::z-ai/glm-5.3-flash"
    assert HOPSCOTCH_DIRECT_DEFAULTS["vision"] == "hopscotch::z-ai/glm-5.3-flash"
    assert HOPSCOTCH_DIRECT_DEFAULTS["fallback"] == "hopscotch::z-ai/glm-5.3-flash"
    assert "deep_self_review" not in HOPSCOTCH_DIRECT_DEFAULTS


@pytest.mark.parametrize("other", [{"OPENROUTER_API_KEY": "sk-or-x"}, {"DEEPSEEK_API_KEY": "sk-ds-x"}])
def test_an_install_with_another_provider_keeps_its_profile(other):
    assert derive_provider_profile(other) != "hopscotch"
    both = derive_provider_profile({**other, "HOPSCOTCH_API_KEY": _KEY})
    assert both == ("openrouter" if "OPENROUTER_API_KEY" in other else "direct-multi")


def test_model_picker_lists_only_rows_that_serve_chat_completions():
    from ouroboros.gateway.models import _fetch_openai_compatible_model_catalog

    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"data": [
            {"id": "z-ai/glm-5.3", "uniblock": {"endpoint_families": ["chat_completions"]}},
            {"id": "anthropic/claude-sonnet-5", "uniblock": {"endpoint_families": ["chat_completions", "messages"]}},
            {"id": "cohere/embed-english-v3.0", "uniblock": {"endpoint_families": ["embeddings"]}},
            {"id": "google-aistudio/gemini-2.5-flash-preview-tts", "uniblock": {"endpoint_families": ["audio_speech"]}},
            {"id": "vendor/undescribed"},
        ]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await _fetch_openai_compatible_model_catalog(client, "hopscotch", "Hopscotch", _KEY,
                                                                HOPSCOTCH_BASE_URL)

    items = asyncio.run(run())
    assert [item["id"] for item in items] == ["z-ai/glm-5.3", "anthropic/claude-sonnet-5", "vendor/undescribed"]
    assert str(seen[0].url) == "https://api.hopscotchlabs.ai/v1/models"
    assert seen[0].headers["authorization"] == f"Bearer {_KEY}"


def _build(model, effort):
    target = resolve_target(f"hopscotch::{model}", {"HOPSCOTCH_API_KEY": _KEY})
    client = LLMClient()
    kwargs = client._build_remote_kwargs(target, [{"role": "user", "content": "hi"}], effort, 256, "auto", None, None)
    return kwargs, client._pop_effort_clamp_disclosure()


@pytest.mark.parametrize("model", ["z-ai/glm-5.3", "z-ai/glm-5.3-flash"])
@pytest.mark.parametrize(("requested", "wire"), [("none", "low"), ("low", "low"), ("medium", "high"),
                                                 ("xhigh", "max")])
def test_the_exact_glm_ids_carry_zai_effort_tiers(model, requested, wire):
    """Evidence at provider_models.HOPSCOTCH_ZAI_TIER_MODELS: live medium drew a reasonless 400; low/high/max 200."""
    kwargs, note = _build(model, requested)
    assert kwargs["reasoning_effort"] == wire
    assert kwargs["max_tokens"] == 256 and "max_completion_tokens" not in kwargs
    assert (note is None) if requested == wire else (note["applied"] == wire)


@pytest.mark.parametrize("model", ["z-ai/glm-5.2", "google-aistudio/gemini-3.8-flash"])
def test_other_ids_keep_the_standard_field_unprojected(model):
    kwargs, note = _build(model, "medium")
    assert kwargs["reasoning_effort"] == "medium"
    assert note is None


def test_the_client_carries_no_ambient_sdk_identity(monkeypatch):
    """As for the other profiled routes: no ambient OpenAI org, project, custom header or key reaches the router."""
    from ouroboros.net_transport import new_openai_client, sdk_environment_identity

    for name, value in {"OPENAI_API_KEY": "ambient-openai-key", "OPENAI_ORG_ID": "org-ambient",
                        "OPENAI_PROJECT_ID": "proj-ambient",
                        "OPENAI_CUSTOM_HEADERS": "Authorization: Bearer ambient-custom\nX-Tenant: ambient-tenant",
                        "OPENAI_BASE_URL": "https://ambient.invalid/v1"}.items():
        monkeypatch.setenv(name, value)
    target, seen = resolve_target("hopscotch::z-ai/glm-5.3", {"HOPSCOTCH_API_KEY": _KEY}), []
    assert sdk_environment_identity(target) == []

    def answer(request):
        seen.append(request)
        return _chat_reply(request)

    client = new_openai_client(target, http_client=httpx.Client(transport=httpx.MockTransport(answer)),
                               api_key=target["api_key"], base_url=target["base_url"], max_retries=0)
    for variant in (client, client.copy(), client.with_options(timeout=5)):
        variant.chat.completions.create(model="z-ai/glm-5.3", messages=[{"role": "user", "content": "x"}])
    assert len(seen) == 3
    for request in seen:
        assert (request.url.host, request.url.path) == ("api.hopscotchlabs.ai", "/v1/chat/completions")
        assert request.headers.get_list("authorization") == [f"Bearer {_KEY}"]
        assert not {"openai-organization", "openai-project", "x-tenant"} & set(request.headers)
        assert "ambient" not in json.dumps(dict(request.headers))
