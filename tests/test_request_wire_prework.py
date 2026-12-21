"""The retry driver distinguishes routing diagnostics from incurred work on the same physical send."""
from __future__ import annotations

import asyncio
import copy
import json

import httpx
import openai
import pytest

from ouroboros import net_transport
from ouroboros.llm import LLMClient
from ouroboros.llm_stream import AssembledResponse
from tests._openrouter_wire import (_keepalive_wire, completion, http_error, isolated as isolated, payload, rows,
                                    run_driver, target)


def _metadata(status):
    return {"attempts": [{"provider": "Fixture", "status": status}],
            "endpoints": {"available": [{"selected": True}]}}


@pytest.mark.parametrize("case", ["filter", "effort", "affinity", "body-field"])
def test_openrouter_routing_metadata_keeps_real_wire_repairs(isolated, case):
    body = payload(temperature=0.2, extra_body={"reasoning": {"effort": "high"}, "session_id": "sticky-fixture"})
    body.pop("reasoning_effort")
    expected = copy.deepcopy(body)
    reply = {"code": 400, "metadata": {"provider_name": "Fixture", "raw": {
        "error": {"type": "BadRequestError", "message": "The endpoint refused this request shape"}}}}
    if case == "filter":
        reply = {"code": 404, "message": "No endpoints found that can handle the requested parameters",
                 "metadata": {"failed_routing_step": "Filter by Parameters"}}
        expected.pop("temperature")
    elif case == "effort":
        reply.update(param="reasoning.effort", message="reasoning.effort: Invalid option: expected one of 'low'|'max'")
        expected["extra_body"]["reasoning"]["effort"] = "low"
    elif case == "affinity":
        reply.update(param="session_id", message="Unsupported parameter: session_id")
        expected["extra_body"].pop("session_id")
    else:
        reply.update(param="temperature", message="Unsupported parameter: temperature")
        expected.pop("temperature")
    refused = {"error": reply, "openrouter_metadata": _metadata(reply["code"])}
    received = AssembledResponse(completion())
    calls = []

    def create(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        if len(calls) == 1:
            if case == "body-field":
                return AssembledResponse({**refused, "choices": []})
            raise http_error(reply["code"], refused)
        return received

    assert run_driver(create, body, target(), asynchronous=case in {"affinity", "body-field"}) is received
    assert calls == [body, expected]
    first, second = rows(isolated)
    assert first["attempt_id"] != second["attempt_id"]
    assert first["model"] == second["model"] and first["provider"] == second["provider"]


@pytest.mark.parametrize("usage", [{}, {"completion_tokens": 1}, {"cost": 0.02}], ids=["pre-work", "output", "charge"])
def test_transient_200_body_only_reroutes_before_work(isolated, usage):
    first = AssembledResponse({"error": {"code": 429, "message": "rate limit exceeded"}, "choices": [],
                               "usage": usage, "openrouter_metadata": _metadata(429)})
    second = AssembledResponse(completion())
    request = payload(messages=[{"role": "user", "content": "Begin."},
                               {"role": "assistant", "content": "I started.", "reasoning_details": [
                                   {"type": "reasoning.encrypted", "data": "fixture"}]},
                               {"role": "user", "content": "Continue."}])
    original = copy.deepcopy(request)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return first if len(calls) == 1 else second

    result = run_driver(create, request, target())
    assert result is (first if usage else second)
    assert len(calls) == len(rows(isolated)) == (1 if usage else 2)
    assert request == original


def _wire(monkeypatch, status, refusal):
    """The route's real SDK client over a recording transport: its first POST is refused, a repeat succeeds."""
    posts = []

    def handler(request):
        if request.method != "POST":  # a catalog read: no model listed, nothing recorded
            return httpx.Response(200, json={"data": []}, request=request)
        posts.append((str(request.url), json.loads(request.content)))
        if len(posts) == 1:
            return httpx.Response(status, json=refusal)
        return httpx.Response(200, json={
            "id": "gen-ok", "object": "chat.completion", "created": 0, "model": posts[-1][1]["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4, "cost": 0.0001}})

    _keepalive_wire(monkeypatch, handler)
    monkeypatch.setattr(net_transport, "model_read_get", lambda url, **_kw: handler(httpx.Request("GET", url)))
    return posts


def _send(model, *, asynchronous, **options):
    client = LLMClient()
    call = dict(messages=[{"role": "user", "content": "Reply."}], model=model, max_tokens=16, **options)
    if not asynchronous:
        try:
            return client.chat(**call)
        finally:
            for sdk in client._remote_clients.values():
                sdk.close()

    async def run():
        try:
            return await client.chat_async(**call)
        finally:
            for sdk in client._async_remote_clients.values():
                await sdk.close()

    return asyncio.run(run())


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("spent", [0.000012, 0], ids=["paid", "free"])
def test_aimlapi_route_bill_on_a_raised_refusal_stops_the_repair(isolated, monkeypatch, spent, asynchronous):
    """AI/ML API states a refusal's charge only as its own ``meta.usage.usd_spent`` (synthetic amounts)."""
    monkeypatch.setenv("AIMLAPI_API_KEY", "aimlapi-test-key-not-real")
    posts = _wire(monkeypatch, 400, {
        "error": {"message": "Unsupported parameter: temperature", "type": "invalid_request_error",
                  "param": "temperature", "code": 400},
        "meta": {"provider": "opentree", "usage": {"usd_spent": spent}}})
    send = dict(asynchronous=asynchronous, default_temperature=0.2)  # a host hint either repair may withdraw
    if spent:
        with pytest.raises(openai.BadRequestError):
            _send("aimlapi::anthropic/claude-sonnet-5.5", **send)
        [(_, first)] = posts
        assert first["temperature"] == 0.2
    else:
        message, _ = _send("aimlapi::anthropic/claude-sonnet-5.5", **send)
        [(_, first), (_, second)] = posts
        assert message["content"] == "ok" and first.pop("temperature") == 0.2 and first == second
    assert {url for url, _ in posts} == {"https://api.aimlapi.com/v1/chat/completions"}


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("charge", [0.002, 0], ids=["charged", "uncharged"])
def test_openrouter_completion_charge_keeps_a_returned_refusal_final(isolated, monkeypatch, charge, asynchronous):
    """A refused HTTP-200 body whose only amount is the upstream's completion charge (synthetic)."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-key")
    posts = _wire(monkeypatch, 200, {
        "id": "gen-refused", "object": "chat.completion", "created": 0, "model": "vendor/model", "choices": [],
        "error": {"code": 400, "param": "session_id", "message": "Unsupported parameter: session_id"},
        "usage": {"cost_details": {"upstream_inference_completions_cost": charge}}})
    message, usage = _send("openrouter::vendor/model", asynchronous=asynchronous, cache_affinity="fixture-affinity")
    assert {url for url, _ in posts} == {"https://openrouter.ai/api/v1/chat/completions"}
    assert posts[0][1]["session_id"].startswith("ouroboros-session-")
    if charge:
        assert len(posts) == 1 and usage["provider_error"]
    else:
        [(_, first), (_, second)] = posts
        assert message["content"] == "ok" and first.pop("session_id") and first == second
