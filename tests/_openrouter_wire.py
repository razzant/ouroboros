"""Shared OpenRouter HTTP doubles: real clients with synthetic keys and responses; no sockets."""
from __future__ import annotations

import pytest

from ouroboros.openrouter_attribution import OPENROUTER_APP_HEADERS


_OR = "https://openrouter.ai/api/v1"
_MESSAGES = [{"role": "user", "content": "hi"}]
_COMPLETION = {"id": "c", "object": "chat.completion", "created": 0, "model": "vendor/model",
               "choices": [{"index": 0, "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "ok"}}],
               "usage": {"prompt_tokens": 3, "completion_tokens": 1}}


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    import ouroboros.pricing as pricing
    import ouroboros.request_wire_contract as wire
    from ouroboros import usage_accounting as ua
    from ouroboros.llm import LLMClient

    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *a, **k: None)
    monkeypatch.setattr(ua, "_reservation_cost", lambda request: 1.0)
    monkeypatch.setattr(LLMClient, "_get_supported_parameters", lambda *a, **k: None)
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="attr-task", root_task_id="attr-task")):
        yield tmp_path


def _peer(sent, *, redirect_from="", location="https://elsewhere.example/v1/chat/completions"):
    import httpx

    def handler(request):
        sent.append(request)
        if request.url.host == redirect_from and request.url.path.endswith("/chat/completions"):
            return httpx.Response(307, headers={"Location": location})
        return httpx.Response(200, json=_COMPLETION)

    return handler


def _keepalive_wire(monkeypatch, handler):
    """Production clients (keepalive and no-proxy) over a recording transport."""
    import httpx

    from ouroboros import net_transport

    monkeypatch.setattr(net_transport, "env_proxies_configured", lambda: False)
    monkeypatch.setattr(net_transport, "remote_httpx_transport", lambda *_a, **_kw: httpx.MockTransport(handler))


def _socket_wire(monkeypatch, handler):
    """Whatever client the SDK or httpx builds itself: only the connection layer records."""
    import httpx

    async def handle_async(_transport, request):
        await request.aread()
        return handler(request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda _transport, request: handler(request))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async)


def _chat(model, delivery, client=None):
    import asyncio

    from ouroboros.llm import LLMClient

    client = client or LLMClient()
    call = dict(messages=list(_MESSAGES), model=model, max_tokens=16, no_proxy=delivery.startswith("no_proxy"))
    if delivery.endswith("async"):
        return client, asyncio.run(client.chat_async(**call))
    return client, client.chat(**call)


def _identity(request):
    return {key: request.headers.get(key) for key in OPENROUTER_APP_HEADERS}


_ABSENT = dict.fromkeys(OPENROUTER_APP_HEADERS)
