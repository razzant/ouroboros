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
from ouroboros.usage_accounting import read_usage_records
from tests._kimi_code_fixtures import BODY, MODEL, ROW, TOOLS, Stub, chat, stub as stub_fixture
from tests._openrouter_wire import chunk, sse

stub = stub_fixture

PLATFORM = {**ROW, "name": "platform", "profile": PLATFORM_PROFILE, "base_url": PLATFORM_URL,
            "api_key": "fixture-platform-key"}
FIXED = [(ROW, "kimi-for-coding-highspeed"), (PLATFORM, "kimi-k2.7-code")]
ADJUSTABLE = [(ROW, MODEL), (PLATFORM, "kimi-k3.1-pro")]
EACH_CONNECTION = pytest.mark.parametrize(("platform", "asynchronous"), [(False, False), (True, False), (True, True)],
                                          ids=["code-sync", "platform-sync", "platform-async"])
MESSAGE = {"message": "Unknown field cache_control", "param": "messages.0.content.0.cache_control"}
MESSAGE_ALTERNATIVES = {**MESSAGE, "message": "Unknown field cache_control, expected one of type, text, ttl"}
TOOL = {"message": "tools[-1].cache_control: Extra inputs are not permitted"}
TTL = {"message": "Unknown field `ttl`, expected `type`", "param": "messages.0.content.0.cache_control.ttl"}
KEY = {"message": "unknown field `prompt_cache_key`, expected one of `temperature`, `response_format`"}
SERIALIZED_TTL = {"message": "[{'type': 'extra_forbidden', 'loc': ('body', 'messages', 0, 'content', 0, "
                             "'cache_control', 'ttl'), 'msg': 'Extra inputs are not permitted', 'input': '1h'}]",
                  "type": "BadRequestError", "code": 400}
SERIALIZED_MARKER = {"message": '[{"type": "extra_forbidden", "loc": ("body", "messages", 0, "content", 0, '
                                '"cache_control"), "msg": "Extra inputs are not permitted", '
                                '"input": {"type": "ephemeral", "ttl": "1h"}}]'}
LITELLM_TOOL = {"message": "litellm.BadRequestError: OpenAIException - Unknown parameter: 'tools[-1].cache_control'."}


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


def _accepted_row(drive_root, usage):
    attempts = {row["attempt_id"]: row for row in read_usage_records(drive_root)}
    return attempts[usage["ledger_attempt_ids"][-1]]


@pytest.mark.parametrize("row,model", FIXED, ids=["membership-highspeed", "platform-k27"])
def test_safety_retries_a_carrierless_unknown_response_format(peer, monkeypatch, row, model):
    from ouroboros.safety import _run_llm_check

    server, evidence = peer
    route = _route(row, model, monkeypatch, server)
    monkeypatch.setenv("OUROBOROS_MODEL_SAFETY", route)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "")
    server.error = (400, "Unknown field response_format, expected one of `stream`, `temperature`")

    allowed, detail = _run_llm_check("fixture_tool", {"path": "fixture.txt"}, [], None)
    assert not allowed and "response_format" in detail
    posts = [(request, body) for request, body in server.requests if request.method == "POST"]
    [(req1, first), (req2, second)] = posts
    for request, body in posts:
        _assert_binding(request, body, row, model)
        assert "reasoning_effort" not in body
    assert first.pop("response_format") == {"type": "json_object"}
    assert {key: value for key, value in first.items() if key != "messages"} == {
        key: value for key, value in second.items() if key != "messages"}
    assert req1.url == req2.url and not evidence.exists()


@pytest.mark.parametrize("field,asynchronous", [("stream_options", False), ("stream_options", True), ("stream", False)])
def test_fixed_stream_retry_removes_only_the_rejected_stream_field(peer, monkeypatch, field, asynchronous):
    server, evidence = peer
    row, model = FIXED[0]
    route = _route(row, model, monkeypatch, server)
    ordinary = Stub.__call__

    def reply(self, request):
        result = ordinary(self, request)
        body = self.requests[-1][1]
        if request.method == "POST" and field in body:
            if field == "stream":
                return httpx.Response(400, text="Unsupported parameter: stream")
            return httpx.Response(422, json={"error": {"message": f"Unsupported parameter: {field}", "code": 400}})
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=sse(chunk({"role": "assistant", "content": "OK"}, "stop", usage=BODY["usage"])))
        return result

    monkeypatch.setattr(Stub, "__call__", reply)
    assert _chat(route, _messages(), asynchronous=asynchronous, stream=True)[0]["content"] == "OK"
    [(req1, first), (req2, second)] = server.requests
    _assert_binding(req1, first, row, model)
    _assert_binding(req2, second, row, model)
    assert first.pop("stream_options")["include_usage"] is True
    if field == "stream":
        assert first.pop("stream") is True and "stream" not in second
    assert first == second and not evidence.exists()


@EACH_CONNECTION
@pytest.mark.parametrize("echoed,setting", [(False, "1h"), (False, "default"), (True, "1h")],
                         ids=["alternatives", "alternatives-bare-marker", "echoed-input"])
def test_fixed_cache_retry_uses_the_rejected_field_not_suggested_or_echoed_ttl(peer, monkeypatch, platform,
                                                                               asynchronous, echoed, setting):
    server, evidence = peer
    row, model = FIXED[platform]
    route = _route(row, model, monkeypatch, server)
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", setting)
    refusal = {**(SERIALIZED_MARKER if echoed else MESSAGE_ALTERNATIVES), "type": "invalid_request_error"}
    _install_response(monkeypatch, lambda: httpx.Response(400, json={"error": refusal}),
                      match=lambda body: "cache_control" in body["messages"][0]["content"][0])

    # A later 1h breakpoint would automatically remove an earlier marker after a TTL-only repair,
    # hiding the bug. Send just one marker and make the peer refuse it until the entire mark is gone.
    reply, usage = _chat(route, _messages(), asynchronous=asynchronous)
    assert reply["content"] == "OK" and "prompt_cache_ttl" not in usage
    posts = [(request, body) for request, body in server.requests if request.method == "POST"]
    [(_, first), (_, second)] = posts
    for request, body in posts:
        _assert_binding(request, body, row, model)
        assert "reasoning_effort" not in body
    marker = {"type": "ephemeral", **({"ttl": "1h"} if setting == "1h" else {})}
    assert first["messages"][0]["content"][0].pop("cache_control") == marker
    assert first == second and not evidence.exists() and "request_wire" not in usage


@pytest.mark.parametrize("case,asynchronous", [
    ("serialized", False), ("scoped-tool", False), ("parent-param", False), ("parent-param", True),
    ("litellm-negative-index", False)])
def test_fixed_cache_path_repairs_only_the_named_holder(peer, monkeypatch, case, asynchronous, tmp_path):
    server, evidence = peer
    row, model = FIXED[case in {"parent-param", "litellm-negative-index"}]
    route = _route(row, model, monkeypatch, server)
    refusal = {"serialized": SERIALIZED_TTL, "litellm-negative-index": LITELLM_TOOL,
               "scoped-tool": {"message": "Unsupported parameter: tools.cache_control.ttl"},
               "parent-param": {"message": "Unsupported field ttl in cache_control",
                                "param": "messages.0.content.1.cache_control"}}[case]
    tools = copy.deepcopy(TOOLS)
    if case == "scoped-tool":
        server.body = {**server.body, "usage": {**BODY["usage"], "prompt_cache_ttl": "5m",
                                                "cache_creation": {"ephemeral_5m_input_tokens": 4, "ephemeral_1h_input_tokens": 1}}}
    if case == "litellm-negative-index":
        tools.append(copy.deepcopy(tools[0]))
        tools[1]["function"]["name"] = "zeta_fixture"
        # The Chat builder discards caller-supplied tool hints and marks the last schema itself.

    def holder(body):
        if case == "scoped-tool":
            return body["tools"][0]
        if case == "litellm-negative-index":
            return body["tools"][-1]
        return body["messages"][0]["content"][int(case == "parent-param")]

    def carried(body):
        marker = holder(body).get("cache_control")
        return marker is not None and (case == "litellm-negative-index" or "ttl" in marker)

    _install_response(monkeypatch, lambda: httpx.Response(400, json={"error": refusal}), match=carried)
    reply, usage = _chat(route, _messages(second=True), asynchronous=asynchronous, tools=tools)
    assert reply["content"] == "OK" and usage["prompt_cache_ttl"] == "1h"
    if case == "scoped-tool":
        settled = _accepted_row(tmp_path, usage)
        assert settled["prompt_cache_ttl"] == "1h"
        assert usage["cache_write_tokens_by_ttl"] == {"5m": 4, "1h": 1} == settled["cache_write_tokens_by_ttl"]
    [(req1, first), (req2, second)] = server.requests
    _assert_binding(req1, first, row, model)
    _assert_binding(req2, second, row, model)
    if case == "parent-param":
        assert holder(first)["cache_control"].pop("ttl") == "1h"
    else:
        assert holder(first).pop("cache_control") == {"type": "ephemeral", "ttl": "1h"}
    assert first == second and not evidence.exists()


def test_negative_tool_index_selects_only_the_marked_schema():
    from ouroboros.request_wire_recovery import plan_nonlearning_optional_retry

    # Exercise an earlier marker at the planner boundary, where both hints are actually present.
    body = {"tools": [{"cache_control": {"type": "ephemeral"}, "name": name} for name in ("a", "b")]}
    refusal = {"message": LITELLM_TOOL["message"].replace("[-1]", "[-2]"), "code": 400}
    assert plan_nonlearning_optional_retry(body, error=refusal, body_error=True) == {
        "tools": [{"name": "a"}, {"name": "b", "cache_control": {"type": "ephemeral"}}]}
    assert all("cache_control" in tool for tool in body["tools"])


def test_serialized_value_error_location_does_not_grant_a_cache_repair():
    from ouroboros.request_wire_recovery import plan_nonlearning_optional_retry

    body = {"tools": [{"cache_control": {"type": "ephemeral"}}]}
    error = {"code": 400, "message": "[{'type': 'value_error', 'loc': ('body', 'tools', 0, 'cache_control'), "
             "'msg': 'Value error, Extra inputs are not permitted', 'input': 'fixture'}]"}
    assert plan_nonlearning_optional_retry(body, error=error, body_error=True) is None


@pytest.mark.parametrize("carrierless,asynchronous", [(True, False), (True, True), (False, False)])
def test_invalid_cache_key_value_keeps_the_first_refusal_without_learning(peer, monkeypatch, carrierless, asynchronous):
    server, evidence = peer
    row, model = (FIXED if carrierless else ADJUSTABLE)[1]
    route = _route(row, model, monkeypatch, server)
    refusal = {"error": {"param": "prompt_cache_key", "message": "Invalid value for parameter prompt_cache_key"}}
    _install_response(monkeypatch, lambda: httpx.Response(400, json=refusal), match=lambda body: "prompt_cache_key" in body)
    with pytest.raises(openai.BadRequestError) as error:
        _chat(route, _messages(), asynchronous=asynchronous, reasoning_effort="medium")
    assert error.value.response.json() == refusal
    [(request, body)] = server.requests
    _assert_binding(request, body, row, model)
    assert body["prompt_cache_key"] and not evidence.exists()


@pytest.mark.parametrize("cache_first", [True, False])
def test_two_different_cache_refusals_repair_the_current_fixed_effort_body(peer, monkeypatch, cache_first):
    server, evidence = peer
    row, model = FIXED[int(cache_first)]
    route = _route(row, model, monkeypatch, server)
    ordinary = Stub.__call__

    def reply(self, request):
        result = ordinary(self, request)
        body = self.requests[-1][1]
        marked = "cache_control" in body["messages"][0]["content"][0]
        if "cache" in body and (cache_first or not marked):
            # The body offender may arrive after a raised rejection; both see the same physical progression.
            return httpx.Response(200, json={**self.body, "error": {"code": 400, "param": "cache",
                "message": "Unsupported parameter: cache"}, "choices": [], "usage": {}})
        if marked:
            return httpx.Response(400, json={"error": MESSAGE})
        return result

    monkeypatch.setattr(Stub, "__call__", reply)
    # Only synchronous Chat offers the response-cache bypass used by the Main loop.
    assert chat(route=route, messages=_messages(), bypass_response_cache=True)[0]["content"] == "OK"
    [(req1, first), (req2, second), (req3, third)] = server.requests
    for request, body in ((req1, first), (req2, second), (req3, third)):
        _assert_binding(request, body, row, model)
        assert "reasoning_effort" not in body
    if cache_first:
        assert first.pop("cache") == {"no-cache": True} and first == second
        assert second["messages"][0]["content"][0].pop("cache_control")
    else:
        assert first["messages"][0]["content"][0].pop("cache_control") and first == second
        assert second.pop("cache") == {"no-cache": True}
    assert second == third and not evidence.exists()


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
@pytest.mark.parametrize("where,refusal,final_ttl,returned", [
    ("tool", TOOL, None, False), ("tool", TOOL, None, True), ("ttl", TTL, "default", False), ("key", KEY, "1h", False),
])
def test_carrierless_retry_changes_only_the_named_hint_and_reports_final_ttl(peer, monkeypatch, tmp_path, asynchronous, where,
                                                                           refusal, final_ttl, returned):
    server, evidence = peer
    row, model = PLATFORM, "kimi-k2.6"
    route = _route(row, model, monkeypatch, server)
    messages = [{"role": "user", "content": "Use a tool."}] if where == "tool" else _messages()
    # Provide an intentionally inaccurate provider extension: only the physical attempt can report its TTL.
    server.body = {**server.body, "usage": {**BODY["usage"], "prompt_cache_ttl": "1h",
                                            "cache_creation": {"ephemeral_5m_input_tokens": 2, "ephemeral_1h_input_tokens": 3}}}

    def holder(body):
        if where == "tool":
            return body["tools"][-1], "cache_control"
        if where == "ttl":
            return body["messages"][0]["content"][0]["cache_control"], "ttl"
        return body, "prompt_cache_key"

    def reject():
        if returned:  # the same refusal in a Chat-shaped HTTP-200 error body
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
    settled = _accepted_row(tmp_path, usage)
    assert (settled.get("prompt_cache_ttl") or None) == final_ttl
    # The provider's lifetime bins remain independent of the accepted request's TTL.
    assert usage["cache_write_tokens_by_ttl"] == {"5m": 2, "1h": 3} == settled["cache_write_tokens_by_ttl"]
    assert not evidence.exists()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("row,model", [(ROW, "kimi-for-coding-highspeed"), (PLATFORM, "kimi-k2.6")],
                         ids=["membership", "platform"])
def test_kimi_ledger_row_matches_chat_for_an_ordinary_accepted_send(peer, monkeypatch, tmp_path, asynchronous, row, model):
    server, _ = peer
    route = _route(row, model, monkeypatch, server)
    server.body = {**server.body, "usage": {**BODY["usage"], "prompt_cache_ttl": "5m",
                                            "cache_creation": {"ephemeral_5m_input_tokens": 2, "ephemeral_1h_input_tokens": 3}}}
    reply, usage = _chat(route, _messages(), asynchronous=asynchronous)
    assert reply["content"] == "OK" and len(server.requests) == 1
    settled = _accepted_row(tmp_path, usage)
    assert usage["prompt_cache_ttl"] == "1h" == settled["prompt_cache_ttl"]
    assert usage["cache_write_tokens_by_ttl"] == {"5m": 2, "1h": 3} == settled["cache_write_tokens_by_ttl"]


def test_non_kimi_ordinary_route_keeps_its_own_reported_ttl_and_bins(stub, tmp_path, monkeypatch):
    server, _ = stub
    row = {**ROW, "profile": "", "base_url": "https://proxy.invalid/v1"}
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([row]))
    server.body = {**BODY, "usage": {**BODY["usage"], "prompt_cache_ttl": "5m",
                                     "cache_creation": {"ephemeral_5m_input_tokens": 6}}}
    reply, usage = chat()  # no client-side cache markers
    assert reply["content"] == "OK" and len(server.requests) == 1
    settled = _accepted_row(tmp_path, usage)
    assert usage["prompt_cache_ttl"] == "5m" == settled["prompt_cache_ttl"]
    assert usage["cache_write_tokens_by_ttl"] == {"5m": 6} == settled["cache_write_tokens_by_ttl"]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("row,model", ADJUSTABLE, ids=["membership-k3", "platform-k3"])
@pytest.mark.parametrize("refusal,ttl_only", [(MESSAGE_ALTERNATIVES, False), (SERIALIZED_MARKER, False),
                                            (SERIALIZED_TTL, True)],
                         ids=["alternatives", "echoed-input", "explicit-ttl"])
def test_adjustable_k3_keeps_the_bound_cache_repair_and_effort(peer, monkeypatch, row, model, asynchronous,
                                                              refusal, ttl_only):
    server, evidence = peer
    route = _route(row, model, monkeypatch, server)

    def carried(body):
        hint = body["messages"][0]["content"][0].get("cache_control")
        return hint is not None and (not ttl_only or "ttl" in hint)

    _install_response(monkeypatch, lambda: httpx.Response(400, json={"error": {**refusal, "type": "invalid_request_error"}}),
                      match=carried)
    reply, usage = _chat(route, _messages(), asynchronous=asynchronous, reasoning_effort="medium")
    assert reply["content"] == "OK"
    [(req1, before), (req2, after)] = server.requests
    _assert_binding(req1, before, row, model)
    _assert_binding(req2, after, row, model)
    assert before["reasoning_effort"] == after["reasoning_effort"] == "high"
    assert before["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert after["messages"][0]["content"][0].get("cache_control") == ({"type": "ephemeral"} if ttl_only else None)
    if not ttl_only:
        assert "prompt_cache_ttl" not in usage
    assert evidence.exists() and usage["request_wire"]["applied_actions"]


@pytest.mark.parametrize("tools", [None, TOOLS], ids=["messages-only", "with-tool-marker"])
@pytest.mark.parametrize("field", ["tools.34.cache_control", "tools[-1].cache_control", "tools[-1].cache_control.ttl"])
def test_adjustable_k3_does_not_retry_a_prefixed_tool_cache_diagnostic(peer, monkeypatch, tools, field):
    server, evidence = peer
    row, model = PLATFORM, "kimi-k3.1-pro"
    route = _route(row, model, monkeypatch, server)
    refusal = {"message": f"Previous diagnostic: {field}: Extra inputs are not permitted", "code": 400}
    _install_response(monkeypatch, lambda: httpx.Response(400, json=refusal))

    with pytest.raises(openai.BadRequestError) as error:
        _chat(route, _messages(), asynchronous=False, tools=tools, reasoning_effort="medium")
    assert error.value.response.json() == refusal
    [(request, body)] = server.requests
    _assert_binding(request, body, row, model)
    assert body["reasoning_effort"] == "high"
    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert any("cache_control" in tool for tool in body.get("tools", [])) is (tools is not None)
    assert not evidence.exists()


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
@pytest.mark.parametrize("status,quoted_tier,quote_usage", [
    pytest.param(200, "high", None, id="matching-quote"),
    pytest.param(200, "medium", None, id="foreign-quote"),
    pytest.param(200, "high", {"cost": 0}, id="returned-agreeing-sse-counted-input"),
    pytest.param(400, "high", {}, id="raised-agreeing-sse-counted-input"),
    pytest.param(200, "medium", {"cost": 0}, id="returned-foreign-sse"),
    pytest.param(200, "high", {"cost": 0.02}, id="returned-billed-sse"),
    pytest.param(400, "high", {"completion_tokens": 2}, id="raised-worked-sse"),
])
def test_code_cache_retry_reads_the_whole_returned_effort_refusal(peer, monkeypatch, asynchronous, status,
                                                                 quoted_tier, quote_usage):
    """The accepted cache repair stays bound while the next refusal's current quote decides the tier resend."""
    server, evidence = peer
    model = "fixture-preview"
    route = _route(ROW, model, monkeypatch, server)
    ordinary = Stub.__call__
    statement = f'unsupported {model} reasoning_effort "{{tier}}"; expected low, or off'

    def reply(self, request):
        result = ordinary(self, request)
        body = self.requests[-1][1]
        if request.method != "POST":
            return result
        if "cache_control" in body["messages"][0]["content"][0]:
            return httpx.Response(400, json={"error": MESSAGE_ALTERNATIVES})
        if body["reasoning_effort"] == "high":
            quoted = {"error": {"code": 400, "message": statement.format(tier=quoted_tier)}}
            raw, counted = json.dumps(quoted), {}
            if quote_usage is not None:
                raw = sse(quoted, {**quoted, "usage": quote_usage}, done=False).decode()
                counted = {"prompt_tokens": 9, "completion_tokens": 0, "total_tokens": 9}
            return httpx.Response(status, json={**self.body, "choices": [], "usage": counted,
                "error": {"code": 400, "message": statement.format(tier="high")},
                "metadata": {"raw": raw}})
        return result

    monkeypatch.setattr(Stub, "__call__", reply)
    repaired = quoted_tier == "high" and not any((quote_usage or {}).values())
    if status == 400 and not repaired:
        with pytest.raises(openai.BadRequestError):
            _chat(route, _messages(), asynchronous=asynchronous, reasoning_effort="medium")
    else:
        answer, usage = _chat(route, _messages(), asynchronous=asynchronous, reasoning_effort="medium")
        if repaired:
            assert answer["content"] == "OK" and evidence.exists() and "prompt_cache_ttl" not in usage
        else:
            assert usage["provider_error"]["code"] == 400
    posts = [(request, body) for request, body in server.requests if request.method == "POST"]
    for request, body in posts:
        _assert_binding(request, body, ROW, model)
    sent = [body for _, body in posts]
    assert [body["reasoning_effort"] for body in sent] == (["high", "high", "low"] if repaired else ["high", "high"])
    assert sent[0]["messages"][0]["content"][0].pop("cache_control")["ttl"] == "1h" and sent[0] == sent[1]
    if repaired:
        assert sent[2] == {**sent[1], "reasoning_effort": "low"}
    else:
        assert not evidence.exists()


@EACH_CONNECTION
@pytest.mark.parametrize("carrierless", [True, False], ids=["fixed", "bound"])
@pytest.mark.parametrize("status,code,kind,usage", [
    pytest.param(400, None, "authentication_error", {}, id="auth-type-without-code"),
    pytest.param(400, 400, "authentication_error", {}, id="raised-auth-type-numeric-code"),
    pytest.param(200, 400, "authentication_error", {}, id="returned-auth-type-numeric-code"),
    pytest.param(400, 400, "invalid_api_key", {}, id="raised-key-type-numeric-code"),
    pytest.param(200, 400, "invalid_api_key", {}, id="returned-key-type-numeric-code"),
    pytest.param(400, "invalid_request_error", "invalid_api_key", {}, id="key-type-beside-text-code"),
    pytest.param(400, "invalid_api_key", "invalid_request_error", {}, id="key-code-beside-other-type"),
    pytest.param(400, 400, "invalid_request_error", {"prompt_tokens": 9}, id="raised-counted-input"),
    pytest.param(200, 400, "invalid_request_error", {"prompt_tokens": 9}, id="returned-counted-input"),
])
def test_only_effort_repair_can_follow_counted_input_and_auth_type_never_drops_cache(
        peer, monkeypatch, platform, asynchronous, carrierless, status, code, kind, usage):
    server, evidence = peer
    row, model = (FIXED if carrierless else ADJUSTABLE)[platform]
    route = _route(row, model, monkeypatch, server)
    error = {**MESSAGE, "type": kind, **({"code": code} if code is not None else {})}
    refusal = {**server.body, "choices": [], "usage": usage, "error": error}
    _install_response(monkeypatch, lambda: httpx.Response(status, json=refusal),
                      match=lambda body: "cache_control" in body["messages"][0]["content"][0])
    options = {"asynchronous": asynchronous, "reasoning_effort": "medium"}
    if status == 400:
        with pytest.raises(openai.BadRequestError) as failure:
            _chat(route, _messages(), **options)
        assert failure.value.response.json() == refusal
    else:
        _, observed = _chat(route, _messages(), **options)
        assert observed["provider_error"]["code"] == 400
    [(request, body)] = [(request, body) for request, body in server.requests if request.method == "POST"]
    _assert_binding(request, body, row, model)
    assert body.get("reasoning_effort") == (None if carrierless else "high")
    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert not evidence.exists()


@EACH_CONNECTION
@pytest.mark.parametrize("carrierless", [True, False], ids=["fixed", "bound"])
@pytest.mark.parametrize("status", [400, 200], ids=["raised", "returned"])
@pytest.mark.parametrize("metadata,denied", [
    pytest.param({"error_type": "invalid_api_key"}, True, id="current-type"),
    pytest.param({"cause": {"code": "invalid_api_key"}}, True, id="current-cause"),
    pytest.param({"diagnostics": [{} for _ in range(400)], "cause": {"code": "invalid_api_key"}},
                 True, id="scan-exhausted-before-cause"),
    pytest.param({"previous_errors": [{"error_type": "invalid_api_key"}]}, False, id="previous-only"),
    pytest.param({}, False, id="field-only"),
])
def test_cache_repair_uses_current_key_denial_not_previous_errors(peer, monkeypatch, platform, asynchronous,
                                                                  carrierless, status, metadata, denied):
    server, evidence = peer
    row, model = (FIXED if carrierless else ADJUSTABLE)[platform]
    route = _route(row, model, monkeypatch, server)
    error = {**MESSAGE, "type": "invalid_request_error", "code": 400, "metadata": metadata}
    refusal = {**server.body, "choices": [], "usage": {}, "error": error}
    _install_response(monkeypatch, lambda: httpx.Response(status, json=refusal),
                      match=lambda body: "cache_control" in body["messages"][0]["content"][0])
    options = {"asynchronous": asynchronous, "reasoning_effort": "medium"}
    if denied and status == 400:
        with pytest.raises(openai.BadRequestError) as failure:
            _chat(route, _messages(), **options)
        assert failure.value.response.json() == refusal
    else:
        reply, usage = _chat(route, _messages(), **options)
        if denied:
            assert usage["provider_error"]["code"] == 400
        else:
            assert reply["content"] == "OK" and "prompt_cache_ttl" not in usage

    posts = [(request, body) for request, body in server.requests if request.method == "POST"]
    assert len(posts) == (1 if denied else 2)
    for request, body in posts:
        _assert_binding(request, body, row, model)
        assert body.get("reasoning_effort") == (None if carrierless else "high")
    first = posts[0][1]
    assert first["messages"][0]["content"][0].pop("cache_control") == {"type": "ephemeral", "ttl": "1h"}
    if not denied:
        assert first == posts[1][1]
    assert evidence.exists() is (not denied and not carrierless)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("case", ["auth", "quota", "unrelated", "wrong-index", "spent", "body-spent", "body-key-denial",
                                  "cut-stream", "work-stream", "one-send"])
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
    if case == "body-key-denial":
        body = {**BODY, **body, "choices": [], "usage": {}, "metadata": {"error_type": "invalid_api_key"}}
    stream = case.endswith("stream")

    def refuse():
        if stream:
            started = chunk({"role": "assistant", "content": "partial"})
            frames = (started, body) if case == "work-stream" else (started,)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse(*frames, done=False))
        return httpx.Response(200 if case.startswith("body-") else status, json=body)

    _install_response(monkeypatch, refuse)
    options = {"asynchronous": asynchronous, "stream": stream}
    if case.startswith("body-"):
        _, usage = _chat(route, _messages(), **options)
        assert usage["provider_error"]
    elif case == "one-send":
        with single_physical_send(lambda _: None), pytest.raises(openai.BadRequestError):
            _chat(route, _messages(), **options)
    else:
        with pytest.raises(IncompleteProviderStream if stream else openai.APIStatusError):
            _chat(route, _messages(), **options)
    assert len(server.requests) == 1 and not evidence.exists()


HOUR = {"type": "ephemeral", "ttl": "1h"}


def test_carrierless_ttl_retry_restores_only_the_tool_result_whose_marker_is_dropped():
    from ouroboros.request_wire_recovery import plan_nonlearning_optional_retry

    text = "  first\r\nsecond\n"
    body = {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "Read the fixture."}]},
        {"role": "tool", "tool_call_id": "first", "content": [{"type": "text", "text": text,
                                                              "cache_control": dict(HOUR)}]},
        {"role": "tool", "tool_call_id": "second", "content": [{"type": "text", "text": "other",
                                                               "cache_control": dict(HOUR)}]},
        {"role": "tool", "tool_call_id": "third", "content": [{"type": "text", "text": "unmarked"}]},
    ]}
    unchanged = copy.deepcopy(body)
    for index in (1, 2):
        refusal = {**TTL, "param": f"messages.{index}.content.0.cache_control.ttl", "code": 400}
        expected = copy.deepcopy(unchanged)
        row = expected["messages"][index]
        if index == 1:  # A default marker cannot precede the second tool result's 1h marker.
            row["content"] = text
        else:
            row["content"][0]["cache_control"].pop("ttl")
        assert plan_nonlearning_optional_retry(body, error=refusal, body_error=True) == expected
        assert body == unchanged


def _sealed_transcript(route, server, *, asynchronous, text="four", user_mark=False):
    """Main's transcript after one tool exchange, sealed at the tool result's row or at a following user turn."""
    server.exchange = True
    messages = _messages()
    first, _ = _chat(route, messages, asynchronous=asynchronous, tools=TOOLS)
    server.requests.clear()
    tool = {"role": "tool", "content": text, "tool_call_id": first["tool_calls"][0]["id"]}
    if not user_mark:
        return [*messages, first, {**tool, "cache_control": {"type": "ephemeral"}}]
    return [*messages, first, tool, {"role": "user", "content": "Go on.", "cache_control": {"type": "ephemeral"}}]


def _sealed_refusal(body, case):
    """A validator's refusal of the send whose sealed tool result (row 3) is still the list its mark made."""
    if case == "exact":
        return 400, {"error": {"message": "Unknown field cache_control", "param": "messages.3.content.0.cache_control"}}
    if case == "prose":
        return 400, {"error": {"message": "Invalid request: cache_control is not supported",
                               "type": "invalid_request_error"}}
    row = 1 if case in {"user-row", "mismatched-param"} else 3
    entry = {"type": "string_type", "loc": ["body", "messages", row, "content", "str"],
             "msg": "Input should be a valid string", "input": body["messages"][row]["content"]}
    if case in {"serialized", "mismatched-param"}:  # vLLM's top-level error: its Pydantic list as Python text
        loc = ", ".join(repr(part) for part in entry["loc"])
        return 400, {"object": "error", "type": "BadRequestError", "code": 400,
                     "param": "messages.3.content" if case == "mismatched-param" else None,
                     "message": f"[{{'type': 'string_type', 'loc': ({loc}), 'msg': 'Input should be a valid string', "
                                f"'input': {entry['input']!r}}}]"}
    if case == "echoed":  # another refusal of row 3 that echoes a result quoting these words
        entry = {**entry, "type": "value_error", "loc": entry["loc"][:-1], "msg": "Value error, tool output rejected"}
    refusal = {"detail": [entry]}
    if case == "two-locations":
        refusal["detail"].append({**entry, "loc": ["body", "messages", 1, "content", "str"],
                                  "input": body["messages"][1]["content"]})
    if case == "paid":
        refusal["usage"] = {"cost": 0.02}
    return 422, refusal


def _refuse_listed_tool_result(monkeypatch, case):
    """A string-only server: it refuses each send whose tool result is a list (the prose one: any mark at all)."""
    ordinary = Stub.__call__

    def strict(self, request):
        result = ordinary(self, request)
        body = self.requests[-1][1]
        if request.method == "POST" and (isinstance(body["messages"][3]["content"], list)
                                         or case == "prose" and "cache_control" in json.dumps(body)):
            status, refusal = _sealed_refusal(body, case)
            return httpx.Response(status, json=refusal)
        return result

    monkeypatch.setattr(Stub, "__call__", strict)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("row,model", FIXED, ids=["membership-highspeed", "platform-k27"])
@pytest.mark.parametrize("case,text", [
    *((case, "four") for case in ("exact", "prose", "detail", "serialized")),
    pytest.param("detail", '  {"code":"invalid_api_key","records":[1,2]}\r\n', id="detail-echoes-code"),
    pytest.param("serialized", '  {"error_type":"invalid_api_key","records":[1,2]}\r\n',
                 id="serialized-echoes-error-type"),
    pytest.param("detail", '  {"code":"context_length_exceeded"}\r\n', id="detail-echoes-size-code"),
    pytest.param("serialized", "  The previous report mentioned a context window.\r\n", id="serialized-echoes-size-words"),
])
def test_sealed_tool_result_returns_to_its_string(peer, monkeypatch, case, text, row, model, asynchronous):
    server, evidence = peer
    route = _route(row, model, monkeypatch, server)
    transcript = _sealed_transcript(route, server, asynchronous=asynchronous, text=text)
    unchanged = copy.deepcopy(transcript)
    _refuse_listed_tool_result(monkeypatch, case)

    reply, usage = _chat(route, transcript, asynchronous=asynchronous, tools=TOOLS)
    assert reply["content"] == "OK" and transcript == unchanged
    posts = [(request, body) for request, body in server.requests if request.method == "POST"]
    [(_, first), (_, second)] = posts
    for request, body in posts:
        _assert_binding(request, body, row, model)
        assert "reasoning_effort" not in body and body["messages"][2]["reasoning_content"] == "Read it first."
        assert body["messages"][1]["content"] == [{"type": "text", "text": "Read the fixture."}]  # a sealed user turn
    assert first["messages"][3]["content"] == [{"type": "text", "text": text, "cache_control": HOUR}]
    assert second["messages"][3]["content"] == text
    first["messages"][3]["content"] = text
    if case == "prose":  # the sentence names no holder: every mark goes
        system, tool = first["messages"][0]["content"][0], first["tools"][-1]
        assert system.pop("cache_control") == tool.pop("cache_control") == HOUR
    assert first == second and not evidence.exists() and "request_wire" not in usage
    assert usage.get("prompt_cache_ttl") == (None if case == "prose" else "1h")


def _wrap_validator_message(body, *, as_object):
    message = body.pop("message")
    body["error"] = {"message": message} if as_object else message
    return body


@EACH_CONNECTION
@pytest.mark.parametrize("as_object", [False, True], ids=["error-string", "error-object"])
def test_wrapped_validator_keeps_sibling_size_refusal(peer, monkeypatch, platform, asynchronous, as_object):
    from ouroboros.llm_attempt import is_size_refusal

    server, evidence = peer
    row, model = FIXED[platform]
    route = _route(row, model, monkeypatch, server)
    transcript = _sealed_transcript(route, server, asynchronous=asynchronous)

    def refuse():
        status, body = _sealed_refusal(server.requests[-1][1], "serialized")
        body["detail"] = "This model's maximum context length is 128000 tokens."
        return httpx.Response(status, json=_wrap_validator_message(body, as_object=as_object))

    # A mistaken shape retry would restore the string and get an ordinary success.
    _install_response(monkeypatch, refuse, match=lambda body: isinstance(body["messages"][3]["content"], list))
    with pytest.raises(openai.BadRequestError) as failure:
        _chat(route, transcript, asynchronous=asynchronous, tools=TOOLS)
    [(request, body)] = server.requests
    _assert_binding(request, body, row, model)
    assert body["messages"][3]["content"][0]["cache_control"] == HOUR
    assert is_size_refusal(failure.value) and not evidence.exists()


@pytest.mark.parametrize("carrier", ["error-string", "error-object", "nested-error"])
def test_wrapped_validator_preserves_current_codes_without_walking_the_wrapper(carrier):
    from ouroboros._usage_response import provider_answer

    text = '{"code":"context_length_exceeded"}'
    _, body = _sealed_refusal({"messages": [{}, {}, {}, {"content": [{"text": text}]}]}, "serialized")
    body = _wrap_validator_message(body, as_object=carrier == "error-object")
    if carrier == "nested-error":
        body["error"] = {"error": body["error"]}
    body.update(type="invalid_request_error", metadata={"error_type": "invalid_api_key", "raw": "old raw diagnostic"},
                wrapper="unrelated wrapper prose", usage={"message": "unrelated usage prose"},
                previous_errors=[{"message": "an earlier error", "code": "historical_code"}])
    if carrier != "error-string":
        body["error"]["metadata"] = {"provider_error_code": "current_inner_code"}

    answer = provider_answer(body)
    expected = {"400", "invalid_request_error", "invalid_api_key"}
    if carrier != "error-string":
        expected.add("current_inner_code")
    assert answer.walk_complete and answer.validator_echo and answer.status == 400
    assert set(answer.own_codes()) == expected
    assert [sentence for _, sentence, _ in answer.said] == ["Input should be a valid string"]


def test_wrapped_validator_keeps_distinct_reasons_with_same_field_name():
    from ouroboros._usage_response import provider_answer

    _, body = _sealed_refusal({"messages": [{}, {}, {}, {"content": [{"text": "four"}]}]}, "serialized")
    body = _wrap_validator_message(body, as_object=True)
    body["error"].update(detail="Invalid tool result", metadata={"error_type": "string_type"})
    body.update(detail="This model's maximum context length is 128000 tokens.", metadata={"error_type": "invalid_api_key"})
    answer = provider_answer(body)
    assert {body["detail"], body["error"]["detail"]} <= {text for _, text, _ in answer.said}
    assert {"string_type", "invalid_api_key"} <= set(answer.own_codes())


@EACH_CONNECTION
@pytest.mark.parametrize("body_case", ["provider-size", "plain-cache-refusal-with-size", "quoted-size", "billed"])
def test_returned_validator_uses_whole_reply_for_size(peer, monkeypatch, platform, asynchronous, body_case):
    from ouroboros.loop_llm_call import _classify_empty_response

    server, evidence = peer
    row, model = FIXED[platform]
    route = _route(row, model, monkeypatch, server)
    detail = "This model's maximum context length is 128000 tokens."
    text = f"  {detail}\r\n"
    transcript = _sealed_transcript(route, server, asynchronous=asynchronous, text=text)

    def refuse():
        if body_case == "plain-cache-refusal-with-size":
            _, body = _sealed_refusal(server.requests[-1][1], "exact")
            error = {**body["error"], "type": "BadRequestError", "code": 400}
        else:
            _, error = _sealed_refusal(server.requests[-1][1], "serialized")
        reply = {**server.body, "choices": [], "error": error}
        reply.pop("usage")
        if body_case in {"provider-size", "plain-cache-refusal-with-size"}:
            reply["detail"] = detail
        elif body_case == "billed":
            reply["usage"] = {"cost": 0.02}
        return httpx.Response(200, json=reply)

    _install_response(monkeypatch, refuse, match=lambda body: isinstance(body["messages"][3]["content"], list))
    msg, usage = _chat(route, transcript, asynchronous=asynchronous, tools=TOOLS)
    posts = [(request, body) for request, body in server.requests if request.method == "POST"]
    assert len(posts) == (2 if body_case == "quoted-size" else 1)
    for request, body in posts:
        _assert_binding(request, body, row, model)
    first = posts[0][1]
    assert first["messages"][3]["content"] == [{"type": "text", "text": text, "cache_control": HOUR}]
    assert not evidence.exists()
    if body_case == "quoted-size":
        first["messages"][3]["content"] = text
        assert posts[1][1] == first and msg["content"] == "OK" and "provider_error" not in usage
    else:
        error = usage["provider_error"]
        assert error["code"] == 400 and error["type"] == "BadRequestError" and error["kind"] == "provider_error"
        event = _classify_empty_response(usage, msg)
        if body_case in {"provider-size", "plain-cache-refusal-with-size"}:
            assert error["message"] == detail and error["answer"]["basis"] == "frozen"
            assert event == ("remote_context_overflow", False, True)
        else:
            assert event[0] == "provider_body_error" and event[2]


@EACH_CONNECTION
@pytest.mark.parametrize("shape", ["serialized", "serialized-no-msg", "structured-no-msg", "serialized-value-error"])
@pytest.mark.parametrize("provider_output_limit", [False, True], ids=["quoted-output-limit", "actual-output-limit"])
def test_wrapped_validator_terminal_output_limit_comes_from_provider(peer, monkeypatch, provider_output_limit, shape,
                                                                     platform, asynchronous):
    from ouroboros.loop_llm_call import classify_llm_exception

    server, _ = peer
    row, model = FIXED[platform]
    route = _route(row, model, monkeypatch, server)
    transcript = _sealed_transcript(route, server, asynchronous=asynchronous, text="The old report mentioned max_tokens.")

    def refuse():
        if shape == "structured-no-msg":
            status, body = _sealed_refusal(server.requests[-1][1], "detail")
            body["detail"][0].pop("msg")
            if provider_output_limit:
                body["message"] = "max_tokens must not exceed 64."
            return httpx.Response(status, json=body)
        status, body = _sealed_refusal(server.requests[-1][1], "serialized")
        if shape == "serialized-no-msg":
            body["message"] = body["message"].replace("'msg': 'Input should be a valid string', ", "")
        if shape == "serialized-value-error":
            body["message"] = body["message"].replace("'type': 'string_type'", "'type': 'value_error'").replace(
                "'msg': 'Input should be a valid string'", "'msg': 'Value error, tool output rejected'")
        if provider_output_limit:
            body["detail"] = "max_tokens must not exceed 64."
        return httpx.Response(status, json=_wrap_validator_message(body, as_object=False))

    _install_response(monkeypatch, refuse)
    with single_physical_send(lambda _: None), pytest.raises(openai.APIStatusError) as failure:
        _chat(route, transcript, asynchronous=asynchronous, tools=TOOLS)
    assert len(server.requests) == 1
    assert failure.value.status_code == (422 if shape == "structured-no-msg" else 400)
    expected = "request_too_large" if provider_output_limit else "bad_request"
    assert classify_llm_exception(failure.value).kind == expected


@EACH_CONNECTION
@pytest.mark.parametrize("case,provider_fields", [
    pytest.param("detail", {"code": "context_length_exceeded"}, id="provider-size-code"),
    pytest.param("serialized", {"detail": "This model's maximum context length is 128000 tokens."},
                 id="provider-size-words"),
])
def test_a_provider_size_refusal_still_withholds_string_repair(peer, monkeypatch, platform, asynchronous, case,
                                                               provider_fields):
    from ouroboros.llm_attempt import is_size_refusal

    server, evidence = peer
    row, model = FIXED[platform]
    route = _route(row, model, monkeypatch, server)
    transcript = _sealed_transcript(route, server, asynchronous=asynchronous)

    def refuse():
        status, body = _sealed_refusal(server.requests[-1][1], case)
        return httpx.Response(status, json={**body, **provider_fields})

    _install_response(monkeypatch, refuse)
    with pytest.raises(openai.APIStatusError) as failure:
        _chat(route, transcript, asynchronous=asynchronous, tools=TOOLS)
    [(request, body)] = server.requests
    _assert_binding(request, body, row, model)
    assert body["messages"][3]["content"][0]["cache_control"] == HOUR
    assert is_size_refusal(failure.value) and not evidence.exists()


@EACH_CONNECTION
@pytest.mark.parametrize("denied", [False, True], ids=["quoted-key-code", "provider-key-code"])
def test_terminal_validator_diagnostic_uses_only_the_providers_key_refusal(peer, tmp_path, monkeypatch, platform,
                                                                           asynchronous, denied):
    from ouroboros.failure_classification import confirmed_api_key_refusal
    from ouroboros.route_health import API_KEY_AUTH, active_connection_refusal

    server, evidence = peer
    row, model = FIXED[platform]
    route = _route(row, model, monkeypatch, server)
    text = '  {"error_type":"invalid_api_key"}\r\n'
    transcript = _sealed_transcript(route, server, asynchronous=asynchronous, text=text)

    def refuse():
        status, body = _sealed_refusal(server.requests[-1][1], "serialized")
        if denied:
            body["metadata"] = {"error_type": "invalid_api_key"}
        return httpx.Response(status, json=body)

    _install_response(monkeypatch, refuse)
    # Observe the failed attempt before a successful retry could clear its connection episode.
    with single_physical_send(lambda _: None), pytest.raises(openai.BadRequestError) as failure:
        _chat(route, transcript, asynchronous=asynchronous, tools=TOOLS)
    [(request, body)] = server.requests
    _assert_binding(request, body, row, model)
    assert body["messages"][3]["content"] == [{"type": "text", "text": text, "cache_control": HOUR}]
    rev = failure.value.physical_attempt_capture.connection_revision
    assert rev and not evidence.exists()
    episode = active_connection_refusal(tmp_path, row["kind"], row["name"], current_revision=rev)
    assert confirmed_api_key_refusal(failure.value, model=route, use_local=False) == (API_KEY_AUTH if denied else "")
    if denied:
        assert (episode["status_code"], episode["code"], episode["words"]) == (
            400, "invalid_api_key", "Input should be a valid string")
    else:
        assert episode is None


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("case", ["two-locations", "user-row", "mismatched-param", "echoed", "paid"])
def test_a_string_refusal_repairs_only_one_attributed_marked_tool_result(peer, monkeypatch, case, asynchronous):
    server, evidence = peer
    row, model = FIXED[case in {"user-row", "echoed"}]
    route = _route(row, model, monkeypatch, server)
    text = "string_type: Input should be a valid string" if case == "echoed" else "four"
    transcript = _sealed_transcript(route, server, asynchronous=asynchronous, text=text)
    _refuse_listed_tool_result(monkeypatch, case)
    with pytest.raises(openai.APIStatusError):
        _chat(route, transcript, asynchronous=asynchronous, tools=TOOLS)
    [(request, body)] = [(request, body) for request, body in server.requests if request.method == "POST"]
    _assert_binding(request, body, row, model)
    assert body["messages"][3]["content"] == [{"type": "text", "text": text, "cache_control": HOUR}]
    assert not evidence.exists()


@EACH_CONNECTION
def test_a_refused_user_turn_mark_keeps_every_sealed_user_list(peer, monkeypatch, platform, asynchronous):
    """A sealed transcript sends every user turn as a list, marked or not (``llm_messages``): the refused mark goes
    and the turn stays that list, unlike a tool result, which only its own mark made one."""
    server, evidence = peer
    row, model = FIXED[platform]
    route = _route(row, model, monkeypatch, server)
    transcript = _sealed_transcript(route, server, asynchronous=asynchronous, user_mark=True)
    refusal = {"message": "Unknown field cache_control", "param": "messages.4.content.0.cache_control"}
    _install_response(monkeypatch, lambda: httpx.Response(400, json={"error": refusal}),
                      match=lambda body: "cache_control" in body["messages"][4]["content"][0])
    reply, usage = _chat(route, transcript, asynchronous=asynchronous, tools=TOOLS)
    assert reply["content"] == "OK" and usage["prompt_cache_ttl"] == "1h"
    [(_, first), (_, second)] = [(request, body) for request, body in server.requests if request.method == "POST"]
    assert first["messages"][4]["content"][0].pop("cache_control") == HOUR
    assert first == second and second["messages"][3]["content"] == "four" and not evidence.exists()
    assert second["messages"][1]["content"] == [{"type": "text", "text": "Read the fixture."}]
    assert second["messages"][4]["content"] == [{"type": "text", "text": "Go on."}]
