"""Shared OpenRouter wire doubles, no sockets: real HTTP clients with synthetic keys and responses, and the
in-memory chat driver (its route, request, completion, SSE frames and ledger rows)."""
from __future__ import annotations

import asyncio
import copy
import json

import pytest

from ouroboros.openrouter_attribution import OPENROUTER_APP_HEADERS
from tests._usage_store_testing import ledger_rows


_OR = "https://openrouter.ai/api/v1"
_MESSAGES = [{"role": "user", "content": "hi"}]
_COMPLETION = {"id": "c", "object": "chat.completion", "created": 0, "model": "vendor/model",
               "choices": [{"index": 0, "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "ok"}}],
               "usage": {"prompt_tokens": 3, "completion_tokens": 1}}


CREDITS = ("This request's maximum cost exceeds your available credits. "
           "Add credits, or lower max_tokens or prompt size.")


def http_error(status, body):
    """A real SDK status error: ``body`` keeps only ``error``; the read response keeps all."""
    import httpx
    import openai

    response = httpx.Response(status, json=body, request=httpx.Request(
        "POST", "https://openrouter.ai/api/v1/chat/completions"))
    error_class = openai.BadRequestError if status == 400 else openai.APIStatusError
    return error_class(f"Error code: {status} - {json.dumps(body)}", response=response, body=body.get("error", body))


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


# The in-memory chat driver: ``LLMClient``'s own retry driver over a fake ``create``.
MESSAGES = [{"role": "user", "content": "preserve the complete answer"}]


def target(provider="openrouter"):
    return {"provider": provider, "resolved_model": "vendor/test-stream", "usage_model": "vendor/test-stream",
            "base_url": "https://provider.invalid/v1", "supports_openrouter_extensions": provider == "openrouter",
            "supports_generation_cost": False, "api_key": "fixture"}


def payload(**extra):
    return {"model": "vendor/test-stream", "messages": copy.deepcopy(MESSAGES), "max_tokens": 1024,
            "reasoning_effort": "high", **extra}


def completion(**extra):
    return {"id": "gen-test", "object": "chat.completion", "model": "vendor/test-stream",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.25}, **extra}


def chunk(delta=None, finish=None, *, index=0, **extra):
    return {"id": "gen-test", "object": "chat.completion.chunk", "model": "vendor/test-stream",
            "choices": [{"index": index, "delta": delta or {}, "finish_reason": finish}], **extra}


def sse(*events, done=True):
    wire = b""
    for event in events:
        if isinstance(event, tuple):
            kind, body = event
            wire += f"event: {kind}\r\n".encode()
        else:
            body = event
        wire += ("data: " + json.dumps(body, ensure_ascii=False) + "\r\n\r\n").encode()
    return wire + (b"data: [DONE]\r\n\r\n" if done else b"")


class WireResponse:
    status_code = 200
    reason = "OK"
    url = "https://provider.invalid/v1/messages"

    def __init__(self, wire, *, failure=None, step=None, chunk_size=13):
        self.wire, self.failure, self.step, self.chunk_size = wire, failure, step, chunk_size
        self.headers = {"x-generation-id": "header-generation"}
        self.closed = False

    def iter_bytes(self):
        # Fragment through UTF-8, CRLF and JSON boundaries (13 bytes by default).
        for offset in range(0, len(self.wire), self.chunk_size):
            if self.step:
                self.step()
            yield self.wire[offset:offset + self.chunk_size]
        if self.failure:
            raise self.failure

    def iter_content(self, **kwargs):
        return self.iter_bytes()

    async def aiter_bytes(self):
        for item in self.iter_bytes():
            yield item

    def close(self):
        self.closed = True

    async def aclose(self):
        self.close()


class Rejected(RuntimeError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status_code = status
        self.body = {"error": {"type": "invalid_request_error", "message": message}}


def rows(root):
    return ledger_rows(root)


def run_driver(create, kwargs, route, *, asynchronous=False):
    from ouroboros.llm import LLMClient

    client = LLMClient()
    if asynchronous:
        async def send(**values):
            return create(**values)
        return asyncio.run(client._create_chat_completion_with_retries_async(send, kwargs, route))
    return client._create_chat_completion_with_retries(create, kwargs, route)


def observe_route(root, monkeypatch, route):
    """``GET /api/route-observation`` for ``route`` over 24 h: its ``empirical`` section."""
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from ouroboros.gateway.route_preferences_api import route_preferences_routes

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setattr("ouroboros.config.DATA_DIR", root)
    monkeypatch.setattr("ouroboros.pricing.read_openrouter_endpoint_catalog", lambda *_a, **_k: ({}, ""))
    got = TestClient(Starlette(routes=route_preferences_routes(root))).get(
        f"/api/route-observation?route={route}&period=24h")
    assert got.status_code == 200, got.text
    return got.json()["empirical"]
