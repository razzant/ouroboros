"""A route with no key this request could read sends nothing and ends the call at once, on every transport.

The openai SDK, native Anthropic and native Ollama each refuse before any HTTP (``credential_refusal.require_key``); a
named connection that exists but holds no key refuses where the route reads it (``provider_connections``). One
refusal, ``CredentialMissing``: unavailable to every reader asking whether the connection can serve, it opens no
model wait, unlike a key that is gone or turned off. Keys here are fixtures; no request leaves the test.
"""
from __future__ import annotations

import asyncio

import pytest
import requests

import ouroboros.usage_accounting as ua
from ouroboros.llm import LLMClient
from ouroboros.llm_attempt import PROVIDER_POLICY_REFUSAL, ConnectionUnavailable
from ouroboros.llm_routing import resolve_target
from ouroboros.model_wait import model_wait_reason
from ouroboros.provider_models import CONNECTIONS_KEY

MESSAGES = [{"role": "user", "content": "Reply OK"}]
ANTHROPIC = "anthropic::claude-opus-5-5"
CHECK = "Check the connection in Settings › Accounts and keys, or choose another model."


def _refused_at_once(error, where, model):
    """The one refusal: unavailable to readers, typed permanent, no wait, nothing dispatched, its words the turn's reason."""
    from ouroboros.transport_custody import ProviderNotDispatched

    assert isinstance(error, ConnectionUnavailable) and isinstance(error, ProviderNotDispatched)
    assert error.reason == "missing_credential"
    assert error.code == PROVIDER_POLICY_REFUSAL and model_wait_reason(error) == "" and error.route_withheld is True
    assert error.route_caution == error.display_message == (
        f"This request could not get an API key for {where}, so {model} was not asked. {CHECK}")


@pytest.fixture
def sends(tmp_path, monkeypatch):
    """Every POST the native transports attempt, recorded and stopped before the network."""
    import ouroboros.pricing as pricing
    import ouroboros.request_wire_contract as wire

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *a, **k: None)
    monkeypatch.setattr(ua, "_reservation_cost", lambda _request: 0.01)
    monkeypatch.setattr(LLMClient, "_get_supported_parameters", lambda *a, **k: None)
    posted = []

    def post(*args, **kwargs):
        posted.append({"url": str(args[-1] if args else kwargs.get("url")), **(kwargs.get("headers") or {})})
        raise requests.ConnectionError("the test sends nothing")

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(requests.Session, "post", lambda self, *args, **kwargs: post(*args, **kwargs))
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="no-key-task", root_task_id="no-key-task")):
        yield posted


NATIVE_ANTHROPIC = {
    "sync": lambda: LLMClient().chat(messages=MESSAGES, model=ANTHROPIC, max_tokens=16, timeout=5),
    "no-proxy": lambda: LLMClient().chat(messages=MESSAGES, model=ANTHROPIC, max_tokens=16, timeout=5, no_proxy=True),
    "async": lambda: asyncio.run(LLMClient().chat_async(messages=MESSAGES, model=ANTHROPIC, max_tokens=16, timeout=5)),
}


@pytest.mark.parametrize("send", list(NATIVE_ANTHROPIC))
def test_native_anthropic_without_its_key_sends_nothing(sends, send):
    """Native Anthropic posted the model request to /v1/messages with an empty x-api-key (Astra r1)."""
    with pytest.raises(ConnectionUnavailable) as refused:
        NATIVE_ANTHROPIC[send]()
    _refused_at_once(refused.value, "Anthropic", "claude-opus-5-5")
    assert sends == []


def test_a_blank_key_is_no_key_and_a_real_one_is_sent(sends, monkeypatch):
    """Whitespace is no key on either SDK or native route; a keyless endpoint the route declares keeps its keyless
    client, and a real key is what the native request carries."""
    import openai

    from ouroboros.net_transport import openai_client_class

    monkeypatch.setenv("ANTHROPIC_API_KEY", "   ")
    with pytest.raises(ConnectionUnavailable) as refused:
        NATIVE_ANTHROPIC["sync"]()
    _refused_at_once(refused.value, "Anthropic", "claude-opus-5-5")
    target = {"provider": "openrouter", "connection": "", "resolved_model": "vendor/model", "api_key": "  \t"}
    with pytest.raises(ConnectionUnavailable) as refused:
        openai_client_class(target)
    _refused_at_once(refused.value, "OpenRouter", "vendor/model")
    keyless = openai_client_class({**target, "provider": "openai-compatible", "keyless": True})
    assert keyless is not openai.OpenAI and issubclass(keyless, openai.OpenAI)
    assert sends == []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fixture")
    with pytest.raises(Exception):
        NATIVE_ANTHROPIC["sync"]()
    assert [sent["x-api-key"] for sent in sends] == ["sk-ant-fixture"] and sends[0]["url"].endswith("/v1/messages")


ROWS = [
    {"kind": "openai", "name": "work", "api_key": ""},  # the owner cleared its key; the row stays enabled
    {"kind": "openai", "name": "off", "api_key": "row-oa", "enabled": False},
    {"kind": "gigachat", "name": "corp", "user": "u", "password": "row-pw"},  # its other credential, no auth key
    {"kind": "openai-compatible", "name": "box", "api_key": "row-ck"},  # no endpoint: not a key question
]


def test_a_named_connection_without_its_key_refuses_at_once_and_an_absent_or_disabled_one_still_waits():
    """An enabled ``openai@work`` row with a cleared key read as a missing connection, so the call opened an owner
    wait (``model_wait``) where a built-in route without its key ends at once (Astra r1). The fact is one: no key."""
    from ouroboros.provider_connections import connection_configured, connection_references, settings_view
    from ouroboros.provider_models import parse_model_route

    settings = {CONNECTIONS_KEY: [dict(row) for row in ROWS], "OUROBOROS_MODEL": "openai@work::gpt-5.5"}
    with pytest.raises(ConnectionUnavailable) as refused:
        resolve_target("openai@work::gpt-5.5", settings)
    _refused_at_once(refused.value, "the openai@work connection", "gpt-5.5")
    for route, reason in (("openai@gone::gpt-5.5", "missing"), ("openai@off::gpt-5.5", "disabled"),
                          ("openai-compatible@box::m", "missing")):
        with pytest.raises(ConnectionUnavailable) as unavailable:
            resolve_target(route, settings)
        assert (unavailable.value.code, unavailable.value.reason) == ("connection_unavailable", reason), route
        assert model_wait_reason(unavailable.value) == "connection_unavailable", route
    assert resolve_target("gigachat@corp::GigaChat", settings)["password"] == "row-pw"  # alternate auth still serves
    read, rows = settings_view(settings)
    assert not connection_configured(parse_model_route("openai@work::gpt-5.5"), read, rows)
    assert [(row["route"], row["reason"]) for row in connection_references(settings)] == [
        ("openai@work::gpt-5.5", "missing_credential")]


def test_native_ollama_without_its_key_is_the_same_refusal():
    from ouroboros.llm_ollama import _client_options

    with pytest.raises(ConnectionUnavailable) as refused:
        _client_options({"provider": "openai", "connection": "lab", "resolved_model": "qwen3.5:9b", "api_key": " ",
                         "keyless": False}, False, 5)
    _refused_at_once(refused.value, "the openai@lab connection", "qwen3.5:9b")
