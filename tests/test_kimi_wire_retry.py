"""Fixed-effort Kimi Chat recovery at the SDK boundary, using synthetic refusals."""
from __future__ import annotations

import asyncio
import copy
import json

import httpx
import openai
import pytest

from ouroboros import request_wire_contract as wire
from ouroboros.kimi_payg import BASE_URL as PLATFORM_URL, PROFILE as PLATFORM_PROFILE
from ouroboros.llm import LLMClient
from ouroboros.llm_attempt import single_physical_send
from ouroboros.llm_stream import IncompleteProviderStream
from tests._kimi_code_fixtures import BODY, MODEL, ROW, TOOLS, Stub, chat, stub as stub_fixture
from tests._openrouter_wire import chunk, sse

stub = stub_fixture

PLATFORM = {**ROW, "name": "platform", "profile": PLATFORM_PROFILE, "base_url": PLATFORM_URL,
            "api_key": "fixture-platform-key"}
FIXED = [(ROW, "kimi-for-coding-highspeed"), (PLATFORM, "kimi-k2.7-code")]
ADJUSTABLE = [(ROW, MODEL), (PLATFORM, "kimi-k3.1-pro")]
MESSAGE = {"message": "Unknown field cache_control", "param": "messages.0.content.0.cache_control"}
TOOL = {"message": "tools[-1].cache_control: Extra inputs are not permitted"}
TTL = {"message": "Unknown field `ttl`, expected `type`", "param": "messages.0.content.0.cache_control.ttl"}
KEY = {"message": "unknown field `prompt_cache_key`, expected one of `temperature`, `response_format`"}


@pytest.fixture
def peer(stub, tmp_path, monkeypatch):
    server, _ = stub
    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path)
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "1h")
    return server, tmp_path / "state" / wire.REQUEST_WIRE_STATE_FILE


def _route(row, model, monkeypatch, server):
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([row]))
    server.body = {**BODY, "model": model}
    return f"openai-compatible@{row['name']}::{model}"


def _chat(route, messages, *, asynchronous, tools=None, **options):
    if not asynchronous:
        return chat(route=route, messages=messages, tools=tools, **options)

    async def run():
        client = LLMClient()
        try:
            return await client.chat_async(messages=messages, model=route, tools=tools, max_tokens=128, **options)
        finally:
            for sdk in client._async_remote_clients.values():
                await sdk.close()

    return asyncio.run(run())


def _messages(*, second=False):
    blocks = [{"type": "text", "text": "Stable", "cache_control": {"type": "ephemeral"}}]
    if second:
        blocks.append({"type": "text", "text": "Other", "cache_control": {"type": "ephemeral"}})
    return [{"role": "system", "content": blocks}, {"role": "user", "content": "Read the fixture."}]


def _install_response(monkeypatch, response, *, match=None):
    original = Stub.__call__

    def answer(self, request):
        ordinary = original(self, request)
        body = self.requests[-1][1]
        return response() if request.method == "POST" and (match is None or match(body)) else ordinary

    monkeypatch.setattr(Stub, "__call__", answer)


def _assert_binding(request, body, row, model):
    assert str(request.url) == f"{row['base_url']}/chat/completions"
    assert request.headers.get_list("authorization") == [f"Bearer {row['api_key']}"]
    assert body["model"] == model


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("row,model", FIXED, ids=["membership-highspeed", "platform-k27"])
def test_fixed_effort_retry_preserves_bound_tool_reasoning(peer, monkeypatch, row, model, asynchronous):
    server, evidence = peer
    route = _route(row, model, monkeypatch, server)
    server.exchange = True
    messages = _messages(second=True)
    first, _ = _chat(route, messages, asynchronous=asynchronous, tools=TOOLS)
    transcript = [*messages, first, {"role": "tool", "content": "four", "tool_call_id": first["tool_calls"][0]["id"]}]
    unchanged = copy.deepcopy(transcript)
    server.requests.clear()
    _install_response(monkeypatch, lambda: httpx.Response(400, json={"error": MESSAGE}),
                      match=lambda body: "cache_control" in body["messages"][0]["content"][0])

    reply, usage = _chat(route, transcript, asynchronous=asynchronous, tools=TOOLS)
    assert reply["content"] == "OK"
    [(req1, original), (req2, repaired)] = server.requests
    for request, body in ((req1, original), (req2, repaired)):
        _assert_binding(request, body, row, model)
        assert "reasoning_effort" not in body and "thinking" not in body
        assert body["messages"][2]["reasoning_content"] == "Read it first."
        assert "_kimi_echo_owner" not in body["messages"][2]
    assert original["messages"][0]["content"][0].pop("cache_control") == {"type": "ephemeral", "ttl": "1h"}
    assert original == repaired and transcript == unchanged
    assert repaired["messages"][0]["content"][1]["cache_control"]["ttl"] == "1h"
    assert repaired["tools"][-1]["cache_control"]["ttl"] == usage["prompt_cache_ttl"] == "1h"
    assert not evidence.exists() and "request_wire" not in usage
    # The next logical call sees the first diagnostic again: a carrierless correction stays local to its call.
    _chat(route, transcript, asynchronous=asynchronous, tools=TOOLS)
    assert len(server.requests) == 4


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("where,refusal,final_ttl", [
    ("tool", TOOL, None), ("ttl", TTL, "default"), ("key", KEY, "1h"),
])
def test_carrierless_retry_changes_only_the_named_hint_and_reports_final_ttl(peer, monkeypatch, asynchronous, where,
                                                                           refusal, final_ttl):
    server, evidence = peer
    row, model = PLATFORM, "kimi-k2.6"
    route = _route(row, model, monkeypatch, server)
    messages = [{"role": "user", "content": "Use a tool."}] if where == "tool" else _messages()
    # Provide an intentionally inaccurate provider extension: only the physical attempt can report its TTL.
    server.body = {**server.body, "usage": {**BODY["usage"], "prompt_cache_ttl": "1h"}}

    def holder(body):
        if where == "tool":
            return body["tools"][-1], "cache_control"
        if where == "ttl":
            return body["messages"][0]["content"][0]["cache_control"], "ttl"
        return body, "prompt_cache_key"

    def reject():
        if where == "tool" and asynchronous:  # the same refusal in a Chat-shaped HTTP-200 error body
            return httpx.Response(200, json={**server.body, "error": {**refusal, "code": 400}, "choices": [], "usage": {}})
        return httpx.Response(400, json={"error": refusal})

    _install_response(monkeypatch, reject, match=lambda body: holder(body)[1] in holder(body)[0])
    reply, usage = _chat(route, messages, asynchronous=asynchronous, tools=TOOLS if where == "tool" else None)
    assert reply["content"] == "OK"
    [(first_request, first), (second_request, second)] = server.requests
    for request, body in ((first_request, first), (second_request, second)):
        _assert_binding(request, body, row, model)
        assert "reasoning_effort" not in body
    parent, key = holder(first)
    assert parent.pop(key)
    assert first == second, "the provider's expected fields and other request content remain"
    assert usage.get("prompt_cache_ttl") == final_ttl
    assert ("prompt_cache_ttl" in usage) is (final_ttl is not None)
    assert not evidence.exists()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("row,model", ADJUSTABLE, ids=["membership-k3", "platform-k3"])
def test_adjustable_k3_keeps_the_bound_cache_repair_and_effort(peer, monkeypatch, row, model, asynchronous):
    server, evidence = peer
    route = _route(row, model, monkeypatch, server)
    _install_response(monkeypatch, lambda: httpx.Response(400, json={"error": MESSAGE}),
                      match=lambda body: "cache_control" in body["messages"][0]["content"][0])
    reply, usage = _chat(route, _messages(), asynchronous=asynchronous, reasoning_effort="medium")
    assert reply["content"] == "OK" and "prompt_cache_ttl" not in usage
    [(req1, before), (req2, after)] = server.requests
    _assert_binding(req1, before, row, model)
    _assert_binding(req2, after, row, model)
    assert before["reasoning_effort"] == after["reasoning_effort"] == "high"
    assert "cache_control" in before["messages"][0]["content"][0]
    assert "cache_control" not in after["messages"][0]["content"][0]
    assert evidence.exists() and usage["request_wire"]["applied_actions"]


@pytest.mark.parametrize("legacy", ["remove", "lower"])
def test_documented_code_keeps_effort_but_applies_cache_evidence_for_the_same_profile(peer, monkeypatch, legacy):
    from ouroboros import kimi_code

    server, evidence = peer
    route = _route(ROW, MODEL, monkeypatch, server)
    ordinary = Stub.__call__
    fault = ({"message": "Unknown field reasoning_effort", "param": "reasoning_effort"} if legacy == "remove" else
             {"message": "Invalid value: must be one of low and max", "param": "reasoning_effort", "value": "high"})

    def old_peer(self, request):
        response = ordinary(self, request)
        body = self.requests[-1][1]
        if request.method == "POST":
            if "cache_control" in body["messages"][0]["content"][0]:
                return httpx.Response(400, json={"error": MESSAGE})
            if body.get("reasoning_effort") == "high":
                return httpx.Response(400, json={"error": fault})
        return response

    with monkeypatch.context() as historical:
        # Write real, successful compatibility records with the old effort rule allowed on this exact profile.
        historical.setattr(kimi_code, "known_adjustable_effort", lambda _: False)
        historical.setattr(Stub, "__call__", old_peer)
        chat(route=route, messages=_messages(), reasoning_effort="medium")
    assert [body.get("reasoning_effort") for _, body in server.requests] == ["high", "high", None if legacy == "remove" else "low"]
    store = evidence.read_bytes()
    records = [record["action"] for entry in json.loads(store)["profiles"].values() for record in entry["records"]]
    assert any(action.get("fields") == ["cache_control"] for action in records)
    assert any("reasoning_effort" in action.get("fields", ()) or action.get("field") == "effort" for action in records)

    server.requests.clear()
    chat(route=route, messages=_messages(), reasoning_effort="medium")
    [(request, body)] = server.requests
    _assert_binding(request, body, ROW, MODEL)
    assert body["reasoning_effort"] == "high" and "cache_control" not in body["messages"][0]["content"][0]
    assert evidence.read_bytes() == store  # new intent does not overwrite old observations


def test_an_unlisted_code_model_can_still_take_a_named_effort_repair(peer, monkeypatch):
    server, _ = peer
    route = _route(ROW, "fixture-preview", monkeypatch, server)
    refusal = {"message": "Invalid value: must be one of low and max", "param": "reasoning_effort", "value": "high"}
    _install_response(monkeypatch, lambda: httpx.Response(400, json={"error": refusal}),
                      match=lambda body: body.get("reasoning_effort") == "high")
    chat(route=route, reasoning_effort="medium")
    assert [body.get("reasoning_effort") for _, body in server.requests] == ["high", "low"]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("case", ["auth", "quota", "unrelated", "wrong-index", "spent", "body-spent", "cut-stream", "work-stream", "one-send"])
def test_non_compatibility_or_already_working_refusals_do_not_repeat(peer, monkeypatch, asynchronous, case):
    server, evidence = peer
    route = _route(ROW, "kimi-for-coding-highspeed", monkeypatch, server)
    status = {"auth": 401, "quota": 429}.get(case, 400)
    error = {**MESSAGE, "code": status}
    if case == "unrelated":
        error = {"message": "unknown field `other`, expected one of `prompt_cache_key`, `cache_control`"}
    if case == "wrong-index":
        error["param"] = "messages.0.content.1.cache_control"
    body = {"error": error}
    if case in {"spent", "body-spent"}:
        body = {**BODY, **body, "usage": {**BODY["usage"], "cost": 0.02}, "choices": []}
    stream = case.endswith("stream")

    def refuse():
        if stream:
            started = chunk({"role": "assistant", "content": "partial"})
            frames = (started, body) if case == "work-stream" else (started,)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse(*frames, done=False))
        return httpx.Response(200 if case == "body-spent" else status, json=body)

    _install_response(monkeypatch, refuse)
    options = {"asynchronous": asynchronous, "stream": stream}
    if case == "body-spent":
        _, usage = _chat(route, _messages(), **options)
        assert usage["provider_error"]
    elif case == "one-send":
        with single_physical_send(lambda _: None), pytest.raises(openai.BadRequestError):
            _chat(route, _messages(), **options)
    else:
        with pytest.raises(IncompleteProviderStream if stream else openai.APIStatusError):
            _chat(route, _messages(), **options)
    assert len(server.requests) == 1 and not evidence.exists()
