"""QwenCloud as a named OpenAI-compatible key (#5018), on the real client and the real Provider Test.

The endpoint is QwenCloud's official Singapore pay-as-you-go address, served in memory (``httpx.MockTransport``):
no request leaves the process, and a public host keeps the client off the private-server (Ollama) path. The fake
follows QwenCloud's published Chat API (docs.qwencloud.com, read 2026-12-08): streamed tool arguments arrive in
pieces, ``reasoning_content`` streams beside them and is passed back with the assistant turn, usage carries
``prompt_tokens_details.cached_tokens``, a key is answered 401 ``invalid_api_key`` outside its region, and
``GET /models`` is not served. It is a contract fake, not a measurement of the live service.

A key is QwenCloud's by its saved ``profile`` (``ROW``); the same address typed into a key without it (``MANUAL``, as
an install may already have) and any other compatible key (``LAB``) keep exactly the generic behaviour they had.
"""
from __future__ import annotations

import asyncio
import json
import queue
import types

import httpx
import pytest

import ouroboros.gateway.models as provider_api
import ouroboros.net_transport as net_transport
import ouroboros.usage_accounting as ua
from ouroboros.llm import LLMClient
from ouroboros.server_runtime import provider_slot_proposals

QWEN = "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1"
KEY = "sk-qwen-synthetic"
ROUTE = "openai-compatible@qwencloud::qwen3.8-flash"
ROW = {"kind": "openai-compatible", "name": "qwencloud", "label": "QwenCloud", "base_url": QWEN, "api_key": KEY,
       "profile": "qwencloud"}
PLAIN = {key: value for key, value in ROW.items() if key != "profile"}
MANUAL = {**PLAIN, "name": "manual"}  # QwenCloud's address typed into an ordinary compatible key, never chosen as QwenCloud
MANUAL_ROUTE = "openai-compatible@manual::qwen3.8-flash"
DEEPSEEK_KEY = "sk-deepseek-synthetic"
TOOLS = [{"type": "function", "function": {
    "name": "lookup_weather", "description": "Weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
_AMBIENT = ("OPENAI_API_KEY", "OPENAI_ADMIN_KEY", "OPENAI_CUSTOM_HEADERS", "OPENAI_BASE_URL", "OPENAI_ORG_ID",
            "OPENAI_PROJECT_ID", "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL", "OUROBOROS_CONNECTIONS",
            "OPENROUTER_API_KEY", "DEEPSEEK_API_KEY")


def _sse(chunks: list[dict]) -> bytes:
    return b"".join(f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks) + b"data: [DONE]\n\n"


def _chunk(delta: dict, finish: str | None = None, usage: dict | None = None) -> dict:
    chunk = {"id": "chatcmpl-qwen", "object": "chat.completion.chunk", "created": 0, "model": "qwen3.8-flash",
             "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage:
        chunk["usage"] = usage
    return chunk


USAGE = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150,
         "prompt_tokens_details": {"cached_tokens": 64}}


GENERIC = "https://llm.example.com/v1"  # an ordinary compatible server, for what must stay as it was
LAB = {**PLAIN, "name": "lab", "base_url": GENERIC, "api_key": "sk-lab-synthetic"}


class _QwenCloud:
    """Every request the process sends, answered as QwenCloud would (DeepSeek and a generic server on their hosts)."""

    tool = ("lookup_weather", "{\"city\": \"Paris\"}")
    final = "It is sunny in Paris."

    def __init__(self):
        self.requests: list[dict] = []
        self.refusal: tuple[int, str] | None = None  # (status, code) every chat request is answered with
        self.redirect = ""  # a host every chat request to its Singapore endpoint is redirected to

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}") if request.method == "POST" else {}
        self.requests.append({"method": request.method, "url": str(request.url), "host": request.url.host,
                              "path": request.url.path, "authorization": request.headers.get_list("authorization"),
                              "headers": {k.lower() for k in request.headers.keys()}, "body": body})
        if self.redirect and request.method == "POST" and request.url.host.startswith("ap-southeast-1."):
            return httpx.Response(307, headers={"Location": str(request.url.copy_with(host=self.redirect))})
        if self.refusal and request.method == "POST":
            status, code = self.refusal
            return httpx.Response(status, json={"error": {"code": code, "type": code, "message": f"synthetic {code}"}})
        if request.url.host == "api.deepseek.com":
            return httpx.Response(200, json=self._message({"role": "assistant", "content": "DeepSeek here."}))
        if request.url.host == "llm.example.com":
            return httpx.Response(200, json=self._message({"role": "assistant", "content": "Generic here."}))
        if request.method == "GET":  # QwenCloud publishes no model list on this API
            return httpx.Response(404, json={"error": {"code": "not_found", "message": "Not found"}})
        if request.headers.get_list("authorization") != [f"Bearer {KEY}"]:
            return httpx.Response(401, json={"error": {"code": "invalid_api_key", "type": "invalid_request_error",
                                                       "message": "Incorrect API key provided."}})
        if not body.get("stream"):
            return httpx.Response(200, json=self._message({"role": "assistant", "content": "Hello from Qwen."}))
        if not any(message.get("role") == "tool" for message in body["messages"]):
            name, arguments = self.tool
            half = len(arguments) // 2
            stream = [
                _chunk({"role": "assistant", "reasoning_content": "I should "}),
                _chunk({"reasoning_content": "call the tool."}),
                _chunk({"tool_calls": [{"index": 0, "id": "call_qwen_1", "type": "function",
                                        "function": {"name": name, "arguments": ""}}]}),
                _chunk({"tool_calls": [{"index": 0, "function": {"arguments": arguments[:half]}}]}),
                _chunk({"tool_calls": [{"index": 0, "function": {"arguments": arguments[half:]}}]}),
                _chunk({}, "tool_calls"),
                _chunk({}, usage=USAGE),
            ]
        else:
            stream = [_chunk({"role": "assistant", "content": self.final[:6]}), _chunk({"content": self.final[6:]}),
                      _chunk({}, "stop"), _chunk({}, usage=USAGE)]
        return httpx.Response(200, content=_sse(stream), headers={"Content-Type": "text/event-stream"})

    @staticmethod
    def _message(message: dict) -> dict:
        return {"id": "chatcmpl-qwen", "object": "chat.completion", "created": 0, "model": "qwen3.8-flash",
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}], "usage": USAGE}

    def chats(self, host: str = "ap-southeast-1.maas.qwencloudapi.com") -> list[dict]:
        return [r for r in self.requests if r["method"] == "POST" and r["host"] == host]


@pytest.fixture
def qwen(tmp_path, monkeypatch):
    import ouroboros.pricing as pricing
    import ouroboros.request_wire_contract as wire

    for name in _AMBIENT:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([ROW]))
    monkeypatch.setenv("DEEPSEEK_API_KEY", DEEPSEEK_KEY)  # an existing key beside it
    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *a, **k: None)
    monkeypatch.setattr(ua, "_reservation_cost", lambda _request: 0.01)
    monkeypatch.setattr(LLMClient, "_get_supported_parameters", lambda *a, **k: None)
    served = _QwenCloud()
    transport = httpx.MockTransport(served)

    monkeypatch.setattr(net_transport, "keepalive_http_client", lambda **_kwargs: httpx.Client(transport=transport))
    monkeypatch.setattr(net_transport, "remote_httpx_transport", lambda *_a, **_kwargs: transport)
    monkeypatch.setattr(net_transport, "env_proxies_configured", lambda: False)
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="qwen-task", root_task_id="qwen-task")):
        yield served


def _closing(client: LLMClient, call):
    try:
        return call()
    finally:
        for sdk in client._remote_clients.values():
            sdk.close()


def _chat(model=ROUTE, **kwargs):
    client = LLMClient()
    return _closing(client, lambda: client.chat(messages=kwargs.pop("messages", [{"role": "user", "content": "hi"}]),
                                                model=model, timeout=20, **kwargs))


def test_text_reply_reaches_the_regional_endpoint_with_its_own_key_and_the_default_budget(qwen):
    # No max_tokens here: the size every task's call sends by default. qwen3.8-flash thinks by default, where the
    # legacy max_tokens is refused above 32768; the budget goes as max_completion_tokens, unchanged.
    message, usage = _chat(messages=[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Say hello."}],
                           reasoning_effort="low")
    assert message["content"] == "Hello from Qwen."
    assert usage["prompt_tokens"] == 120 and usage["completion_tokens"] == 30
    [sent] = qwen.chats()
    assert sent["url"] == f"{QWEN}/chat/completions" and sent["authorization"] == [f"Bearer {KEY}"]
    body = sent["body"]
    assert body["model"] == "qwen3.8-flash" and body["max_completion_tokens"] == 65536 and "max_tokens" not in body
    assert {m["role"] for m in body["messages"]} <= {"system", "user", "assistant", "tool"}  # no developer role
    assert body["reasoning_effort"] == "low" and "thinking_budget" not in body  # never both (Chat API reference)


def test_effort_and_cache_hints_take_only_documented_values_on_qwencloud(qwen, monkeypatch):
    marked = [{"role": "system", "content": [{"type": "text", "text": "Stable rules.",
                                              "cache_control": {"type": "ephemeral", "ttl": "1h"}}]},
              {"role": "user", "content": "hi"}]
    _, usage = _chat(messages=[dict(m) for m in marked], reasoning_effort="ultra")
    sent = qwen.chats()[-1]["body"]
    assert sent["reasoning_effort"] == "max"  # Ouroboros's ultra is outside QwenCloud's listed values
    assert usage["reasoning_effort_clamped"] == {"requested": "ultra", "applied": "max", "reason": "provider_wire_mapping",
                                                 "model": "qwen3.8-flash"}  # disclosed, as DeepSeek's projection is
    assert sent["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}  # ttl is qwen4/kimi-only
    _, usage = _chat(model="openai-compatible@qwencloud::qwen4-max", messages=[dict(m) for m in marked], reasoning_effort="high")
    assert "reasoning_effort_clamped" not in usage  # an effort sent as asked has nothing to disclose
    sent = qwen.chats()[-1]["body"]
    assert sent["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert sent["reasoning_effort"] == "high" and sent["max_completion_tokens"] == 65536
    # An older model keeps the field its API reference lists for it; a generic server keeps every old choice.
    _chat(model="openai-compatible@qwencloud::qwen3-max", max_tokens=64)
    assert "max_tokens" in qwen.chats()[-1]["body"]
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([ROW, LAB, MANUAL]))
    for route, host in (("openai-compatible@lab::qwen3.8-flash", "llm.example.com"), (MANUAL_ROUTE, None)):
        _, usage = _chat(model=route, messages=[dict(m) for m in marked], reasoning_effort="ultra")
        generic = qwen.chats(host)[-1] if host else qwen.chats()[-1]
        assert "reasoning_effort_clamped" not in usage
        assert generic["body"]["reasoning_effort"] == "ultra" and generic["body"]["max_tokens"] == 65536
        assert generic["body"]["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_a_recording_takes_qwencloud_s_data_url_spelling_and_every_other_server_the_usual_one(qwen, monkeypatch):
    """Its API documents ``input_audio.data`` as a data URL (docs.qwencloud.com multimodal speech, read 2026-12-20),
    where OpenAI's and a generic server's take bare base64. A video's ``video_url`` is the same on both."""
    from ouroboros.tools.vision_media import media_part, media_token_proxy, pin_required_original

    voice, clip = media_part(b"ID3 voice", "audio/mpeg", "audio", "v.mp3"), media_part(b"clip", "video/mp4", "video", "c.mp4")
    bare = voice["input_audio"]["data"]
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([ROW, LAB, MANUAL]))
    for route, host, data in ((ROUTE, None, f"data:audio/mpeg;base64,{bare}"), (MANUAL_ROUTE, None, bare),
                              ("openai-compatible@lab::m", "llm.example.com", bare)):
        parts = [{"type": "text", "text": "What is said?"}, *(pin_required_original(part, route) for part in (voice, clip))]
        _chat(model=route, messages=[{"role": "user", "content": parts}], max_tokens=16)
        sent = (qwen.chats(host) if host else qwen.chats())[-1]["body"]["messages"][0]["content"][1:]
        assert sent == [{"type": "input_audio", "input_audio": {"data": data, "format": "mp3"}}, clip]
        assert media_token_proxy(sent[0]) == media_token_proxy(voice)


def test_streamed_tool_call_round_trip_replays_reasoning_and_reaches_a_final_answer(qwen):
    messages = [{"role": "user", "content": "What is the weather in Paris?"}]
    first, usage = _chat(messages=messages, tools=TOOLS, tool_choice="auto", reasoning_effort="low", stream=True)
    [call] = first["tool_calls"]
    assert call["id"] == "call_qwen_1" and call["function"]["name"] == "lookup_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}  # split pieces, joined
    assert first.get("reasoning_content") == "I should call the tool."
    assert usage["prompt_tokens"] == 120 and usage["completion_tokens"] == 30 and usage.get("cached_tokens") == 64
    asked = qwen.chats()[0]["body"]
    assert asked["tool_choice"] == "auto" and asked["tools"][0]["function"]["name"] == "lookup_weather"
    assert asked["stream_options"] == {"include_usage": True}

    follow = [*messages, first, {"role": "tool", "tool_call_id": "call_qwen_1", "content": "{\"sky\": \"sunny\"}"}]
    final, _usage = _chat(messages=follow, tools=TOOLS, tool_choice="auto", reasoning_effort="low", stream=True)
    assert final["content"] == "It is sunny in Paris." and not final.get("tool_calls")
    replayed = qwen.chats()[1]["body"]["messages"]
    assistant = next(m for m in replayed if m["role"] == "assistant")
    assert assistant.get("reasoning_content") == "I should call the tool."  # thinking with tools is passed back
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}


def test_a_task_round_runs_a_real_local_tool_and_answers_from_its_result(qwen, monkeypatch, tmp_path):
    """The agent's own loop and tool registry: QwenCloud asks for read_file, the executor reads a synthetic file,
    the result goes back as the tool turn, and the next reply is the task's answer."""
    from ouroboros.install_identity import acting_as
    from ouroboros.loop import run_llm_loop
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolRegistry

    (tmp_path / "result.txt").write_text("Synthetic result: four.\n", encoding="utf-8")
    qwen.tool, qwen.final = ("read_file", "{\"path\": \"result.txt\"}"), "The file says four."
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", ROUTE)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.task_metadata = {"model_role": "light"}
    write_task_result(tmp_path, "qwen-task", "running", root_task_id="qwen-task", _attempt=1)
    with acting_as(tmp_path):
        text, usage, trace = run_llm_loop([{"role": "user", "content": "What does result.txt say?"}], registry,
                                          LLMClient(), tmp_path / "logs", lambda _text, **_kw: None, queue.Queue(),
                                          task_id="qwen-task", drive_root=tmp_path)
    assert text == "The file says four." and [entry["tool"] for entry in trace["tool_calls"]] == ["read_file"]
    first, second = qwen.chats()
    assert first["body"]["model"] == "qwen3.8-flash" and "max_tokens" not in first["body"]
    tool_turns = [m for m in second["body"]["messages"] if m.get("role") == "tool"]
    assert len(tool_turns) == 1 and tool_turns[0]["tool_call_id"] == "call_qwen_1"
    assert "Synthetic result: four." in str(tool_turns[0]["content"])
    assert all(r["authorization"] == [f"Bearer {KEY}"] for r in qwen.requests)


def test_a_wrong_key_is_refused_by_the_api_and_said_as_an_invalid_key(qwen, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([{**ROW, "api_key": "sk-from-another-region"}]))
    with pytest.raises(Exception) as raised:
        _chat(max_tokens=16)
    assert getattr(raised.value, "status_code", None) == 401 or "401" in str(raised.value)
    from ouroboros.llm_probe import controlled_probe_error
    assert controlled_probe_error(raised.value)["error"] == "Invalid key"


def test_a_qwencloud_row_without_its_key_is_refused_before_any_send(qwen, monkeypatch):
    # Settings refuses such a row before Save; a row that reaches the runtime anyway (environment, older file)
    # is no keyless server: nothing is sent, and no ambient key is borrowed.
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([{**ROW, "api_key": ""}, {**LAB, "api_key": ""}]))
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-openai-key")
    with pytest.raises(Exception) as raised:
        _chat(max_tokens=16)
    assert "key" in str(raised.value).lower()
    assert qwen.requests == []
    from ouroboros.llm_routing import resolve_target
    settings = {"OUROBOROS_CONNECTIONS": [{**ROW, "api_key": ""}, {**LAB, "api_key": ""}]}
    assert resolve_target("openai-compatible@lab::m", settings)["keyless"] is True  # a generic keyless server as before
    _chat(model="openai-compatible@lab::m", max_tokens=16)
    assert [r["authorization"] for r in qwen.chats("llm.example.com")] == [[]]


AMBIENT = {"OPENAI_CUSTOM_HEADERS": "Authorization: Bearer ambient-custom\nX-Trace: ambient",
           "OPENAI_ORG_ID": "org-ambient", "OPENAI_PROJECT_ID": "proj-ambient"}


@pytest.mark.parametrize("header", ["Authorization", "authorization"])
def test_only_the_rows_own_key_and_headers_reach_qwencloud(qwen, monkeypatch, header):
    """openai's SDK lays OPENAI_CUSTOM_HEADERS over its own Authorization (same case replaces the key, another case
    sends both) and adds OPENAI_ORG_ID/OPENAI_PROJECT_ID. On QwenCloud the task's send and the Settings Test
    (``with_options``) carry the row's key and nothing from that environment."""
    for name, value in AMBIENT.items():
        monkeypatch.setenv(name, value.replace("Authorization", header))
    assert _chat(max_tokens=16)[0]["content"] == "Hello from Qwen."
    settings = {"OUROBOROS_CONNECTIONS": [ROW], "OUROBOROS_MODEL": ROUTE}
    assert LLMClient().probe_provider_readiness(ROUTE, settings=settings, timeout=20)["ok"] is True
    assert [r["authorization"] for r in qwen.chats()] == [[f"Bearer {KEY}"]] * 2
    assert not any({"x-trace", "openai-organization", "openai-project"} & r["headers"] for r in qwen.chats())


def test_every_other_compatible_key_still_hears_the_sdk_environment(qwen, monkeypatch):
    """Unchanged elsewhere: the narrow client belongs to the profile, not to an address typed into another key."""
    for name, value in AMBIENT.items():
        monkeypatch.setenv(name, value.replace("Authorization", "X-Other"))
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([LAB, MANUAL]))
    assert _chat(model="openai-compatible@lab::m", max_tokens=16)[0]["content"] == "Generic here."
    _chat(model=MANUAL_ROUTE, max_tokens=16)
    for sent in (*qwen.chats("llm.example.com"), *qwen.chats()):
        assert {"x-other", "x-trace", "openai-organization", "openai-project"} <= sent["headers"]
    assert qwen.chats()[0]["body"]["max_tokens"] == 16


def _test_settings(**more) -> dict:
    return {"OUROBOROS_CONNECTIONS": [ROW], "DEEPSEEK_API_KEY": DEEPSEEK_KEY, **more}


def _discovery_on(qwen, monkeypatch):
    """The catalog read builds its own httpx client: give it the same in-memory QwenCloud."""
    real = httpx.AsyncClient
    fake = types.SimpleNamespace(**{name: getattr(httpx, name) for name in dir(httpx) if not name.startswith("__")})
    fake.AsyncClient = lambda **kwargs: real(transport=httpx.MockTransport(qwen), timeout=kwargs.get("timeout"))
    monkeypatch.setattr(provider_api, "httpx", fake)


def test_provider_test_with_a_chosen_model_sends_one_request_and_reads_a_real_auth_answer(qwen, monkeypatch):
    _discovery_on(qwen, monkeypatch)
    assert provider_api._run_provider_test_with_settings(
        "openai-compatible", _test_settings(OUROBOROS_MODEL=ROUTE), "qwencloud") == {"ok": True}
    assert [r["path"] for r in qwen.requests] == ["/compatible-mode/v1/chat/completions"]  # no model list read
    probe = qwen.chats()[0]["body"]  # the Test's small budget, in the field its thinking models take
    assert probe["max_completion_tokens"] == 16 and "max_tokens" not in probe
    lab = LAB
    assert provider_api._run_provider_test_with_settings("openai-compatible", {
        "OUROBOROS_CONNECTIONS": [lab], "OUROBOROS_MODEL": "openai-compatible@lab::qwen3.8-flash"}, "lab") == {"ok": True}
    generic = qwen.chats("llm.example.com")[0]["body"]
    assert generic["max_tokens"] == 16 and "max_completion_tokens" not in generic  # elsewhere as before

    wrong = {**ROW, "api_key": "sk-from-another-region"}
    assert provider_api._run_provider_test_with_settings(
        "openai-compatible", {**_test_settings(OUROBOROS_MODEL=ROUTE), "OUROBOROS_CONNECTIONS": [wrong]},
        "qwencloud") == {"ok": False, "error": "Invalid key"}


def test_provider_test_without_a_model_sends_nothing_and_says_which_model_to_enter(qwen, monkeypatch):
    _discovery_on(qwen, monkeypatch)
    result = provider_api._run_provider_test_with_settings("openai-compatible", _test_settings(), "qwencloud")
    assert result == {"ok": False, "error": provider_api.QWENCLOUD_NO_MODEL}
    assert "qwen3.8-flash" in result["error"] and qwen.requests == []  # neither the unserved list nor a guess
    # The model pickers' catalog for this key is empty without asking; a generic key still reads its list.
    from ouroboros.llm_routing import resolve_target
    target = resolve_target("openai-compatible@qwencloud::catalog", _test_settings())  # the catalog's own resolution
    assert target["profile"] == "qwencloud"
    assert asyncio.run(provider_api._connection_loader("openai-compatible", target, False)(None)) == []
    assert qwen.requests == []


@pytest.mark.parametrize("pair", [{"OPENAI_COMPATIBLE_BASE_URL": QWEN, "OPENAI_COMPATIBLE_API_KEY": KEY},
                                  {"OPENAI_BASE_URL": QWEN, "OPENAI_API_KEY": KEY}], ids=["dedicated", "legacy"])
def test_the_built_in_pair_at_qwenclouds_address_is_tested_as_before(qwen, monkeypatch, pair):
    """The built-in key has no profile: at that address it is the generic server it always was (its list is read,
    a keyless pair is the no-auth setting, the budget goes as max_tokens)."""
    from ouroboros.llm_routing import resolve_target

    _discovery_on(qwen, monkeypatch)
    test = provider_api._run_provider_test_with_settings
    assert test("openai-compatible", dict(pair)) == {"ok": False, "error": "Model unavailable"}  # its list read, a 404
    assert [(r["method"], r["path"]) for r in qwen.requests] == [("GET", "/compatible-mode/v1/models")]
    keyless = {name: ("" if name.endswith("API_KEY") else value) for name, value in pair.items()}
    # The dedicated pair's no-auth setting; a legacy address needs its key (``compatible_endpoint_configured``).
    assert resolve_target("openai-compatible::qwen3.8-flash", keyless)["keyless"] is ("OPENAI_COMPATIBLE_BASE_URL" in pair)
    assert test("openai-compatible", {**pair, "OUROBOROS_MODEL": "openai-compatible::qwen3.8-flash"}) == {"ok": True}
    assert qwen.chats()[-1]["body"]["max_tokens"] == 16


def test_a_qwencloud_key_lists_no_models_and_its_listing_checks_the_request_first(qwen, monkeypatch, tmp_path):
    """The pickers' catalog and the listing endpoint answer a QwenCloud key with no models and read nothing; the
    request's own shape is checked first, and a masked key there is no server error. A key without the profile is
    listed as before; the capability probe reads no window metadata for the QwenCloud key and still does for it."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import capability_evidence
    from ouroboros.llm_routing import resolve_target
    from ouroboros.secret_masking import mask_settings_secret

    _discovery_on(qwen, monkeypatch)
    monkeypatch.setattr(provider_api, "skill_settings", lambda _load: {"OUROBOROS_CONNECTIONS": [ROW, MANUAL]})
    asked: list[str] = []
    monkeypatch.setattr(httpx, "get", lambda url, **_kw: asked.append(str(url)) or httpx.Response(404))  # the window's read
    masked = mask_settings_secret("OPENAI_COMPATIBLE_API_KEY", KEY)
    app = Starlette(routes=[Route("/models", provider_api.api_openai_compatible_models, methods=["POST"])])
    with TestClient(app) as client:
        wrong = client.post("/models", json={"baseUrl": QWEN, "connection": "qwencloud", "apiKeySetting": "OPENAI_API_KEY"})
        assert wrong.status_code == 400 and "apiKeySetting" in wrong.json()["error"]
        for key in (KEY, masked, ""):
            answer = client.post("/models", json={"baseUrl": QWEN, "apiKey": key, "connection": "qwencloud"})
            assert (answer.status_code, answer.json()) == (200, {"models": []})
        assert qwen.requests == []
        manual = client.post("/models", json={"baseUrl": QWEN, "apiKey": masked, "connection": "manual"})
    assert manual.status_code == 502 and [r["path"] for r in qwen.requests] == ["/compatible-mode/v1/models"]
    settings = {"OUROBOROS_CONNECTIONS": [ROW, MANUAL]}
    for route, reads in ((ROUTE, []), (MANUAL_ROUTE, [f"{QWEN}/models"])):
        asked.clear()
        target = resolve_target(route, settings)
        evidence = capability_evidence.probe(tmp_path / route.split("::")[0], provider="openai-compatible",
                                             model="qwen3.8-flash", base_url=QWEN, target=target, api_key=KEY)
        assert sorted(set(asked)) == reads and evidence.window_tokens == 0
    assert qwen.requests[1:] == []  # the probe's reads went through httpx.get alone


@pytest.mark.parametrize("status, code, kind, retry", [
    (429, "insufficient_quota", "provider_transient", True),  # its token-rate quota waits as any rate limit
    (400, "Arrearage", "quota_exhausted", False),  # its billing refusals are final
    (429, "PostpaidBillOverdue", "quota_exhausted", False),
])
def test_the_task_loop_reads_a_send_to_qwencloud_by_its_reference(qwen, monkeypatch, status, code, kind, retry):
    from ouroboros.loop_llm_call import classify_llm_exception

    qwen.refusal = (status, code)
    with pytest.raises(Exception) as raised:
        _chat(max_tokens=16)
    verdict = classify_llm_exception(raised.value)
    assert (verdict.kind, verdict.retry_same_request, verdict.status_code, verdict.provider_code) == (kind, retry, status, code)
    # The same answer from any other compatible server reads as before: insufficient_quota is money there.
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([LAB]))
    with pytest.raises(Exception) as other:
        _chat(model="openai-compatible@lab::m", max_tokens=16)
    assert not getattr(other.value, "qwencloud_attempt", False)
    if code == "insufficient_quota":
        assert classify_llm_exception(other.value).kind == "quota_exhausted"


def test_a_returned_quota_body_reads_by_the_key_it_was_sent_with(qwen, monkeypatch, tmp_path):
    """A body's ``insufficient_quota`` is QwenCloud's token rate, so its row's answer never parks a work as unpaid; the
    same body from any other compatible server stays a billing refusal. The compatible lane marks the row's own error."""
    from ouroboros.failure_classification import confirmed_api_key_refusal
    from ouroboros.llm_observability import SendRefusals
    from ouroboros.route_health import API_KEY_BILLING
    from ouroboros.transport_custody import track_physical_attempts

    qwen.refusal = (200, "insufficient_quota")
    for route, row, reading in ((ROUTE, ROW, None), ("openai-compatible@lab::m", LAB, API_KEY_BILLING)):
        monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([row]))
        tracker = SendRefusals(None, tmp_path, None, {})
        with track_physical_attempts(tracker):
            _message, usage = _chat(model=route, max_tokens=16)
        assert usage["provider_error"].get("qwencloud", False) is (row is ROW)
        refusal = tracker.api_key_refusal(usage=usage)
        assert (refusal and confirmed_api_key_refusal(refusal, model=route, use_local=False)) == reading


def test_a_qwencloud_key_without_its_api_key_is_not_ready_anywhere(qwen, monkeypatch):
    """Readiness, the pickers' meta and the route all read one fact: a QwenCloud key has no keyless setting. Without its
    API key it is unconfigured and refused as a missing credential; every keyless key without the profile is as before."""
    from ouroboros.credential_refusal import CredentialMissing
    from ouroboros.llm_routing import resolve_target
    from ouroboros.provider_connections import configured_connections, connections_meta

    rows = [{**ROW, "api_key": ""}, {**LAB, "api_key": ""}]
    settings = {"OUROBOROS_CONNECTIONS": rows}
    meta = {(c["kind"], c["name"]): c for c in connections_meta(settings, settings)}
    assert meta[("openai-compatible", "qwencloud")]["configured"] is False
    assert meta[("openai-compatible", "lab")]["configured"] is True
    assert configured_connections(settings) == [("openai-compatible", "lab")]
    with pytest.raises(CredentialMissing):
        resolve_target(ROUTE, settings)
    assert resolve_target("openai-compatible@lab::m", settings)["keyless"] is True
    # The built-in pair and a key without the profile at that address are keyless servers as before.
    for builtin in ({"OPENAI_COMPATIBLE_BASE_URL": QWEN}, {"OPENAI_COMPATIBLE_BASE_URL": GENERIC}):
        assert configured_connections(builtin) == [("openai-compatible", "")]
        assert resolve_target("openai-compatible::m", builtin)["keyless"] is True
    manual = {"OUROBOROS_CONNECTIONS": [{**MANUAL, "api_key": ""}]}
    assert configured_connections(manual) == [("openai-compatible", "manual")]
    assert resolve_target(MANUAL_ROUTE, manual)["keyless"] is True
    # Provider Test says it is not configured, with or without a chosen model, and sends nothing.
    _discovery_on(qwen, monkeypatch)
    for more in ({}, {"OUROBOROS_MODEL": ROUTE}):
        assert provider_api._run_provider_test_with_settings(
            "openai-compatible", {**settings, **more}, "qwencloud") == {"ok": False, "error": "Provider is not configured"}
    assert qwen.requests == []


@pytest.mark.parametrize("status, code, reason", [
    (429, "insufficient_quota", "Rate limited"),  # its token-rate quota (TPS/TPM), not money
    (400, "Arrearage", "No credits"),  # an overdue payment or insufficient balance
    (429, "PostpaidBillOverdue", "No credits"),
    (401, "invalid_api_key", "Invalid key"),
])
def test_provider_test_reads_qwenclouds_own_error_codes(qwen, monkeypatch, status, code, reason):
    _discovery_on(qwen, monkeypatch)
    qwen.refusal = (status, code)
    assert provider_api._run_provider_test_with_settings(
        "openai-compatible", _test_settings(OUROBOROS_MODEL=ROUTE), "qwencloud") == {"ok": False, "error": reason}
    # The shared table is unchanged elsewhere: a generic server's 429 insufficient_quota still reads as credits.
    if code == "insufficient_quota":
        lab = LAB
        assert provider_api._run_provider_test_with_settings(
            "openai-compatible", {"OUROBOROS_CONNECTIONS": [lab], "OUROBOROS_MODEL": "openai-compatible@lab::m"},
            "lab") == {"ok": False, "error": "No credits"}


def test_a_manually_named_model_works_while_the_model_list_is_404(qwen, monkeypatch):
    _discovery_on(qwen, monkeypatch)
    assert _chat(max_tokens=16)[0]["content"] == "Hello from Qwen."
    assert [r["method"] for r in qwen.requests] == ["POST"]


def test_saving_never_carries_a_masked_key_to_another_qwencloud_endpoint_or_profile():
    """The server's own Save (``normalize_connections`` then ``rehydrate_connections``), whatever the page did: a
    QwenCloud key stays at its canonical endpoint, no key becomes QwenCloud's or stops being it with its masked key,
    and every key without the profile moves with its masked key as before."""
    from ouroboros.gateway.secret_rows import (
        ConnectionSecretIdentityAmbiguous,
        QwenCloudKeyMoved,
        mask_connections,
        rehydrate_connections,
    )
    from ouroboros.provider_connections import normalize_connections

    frankfurt = "https://eu-central-1.maas.qwencloudapi.com/compatible-mode/v1"
    saved = [ROW, LAB, MANUAL]
    shown_qwen, shown_lab, shown_manual = mask_connections(saved)
    assert shown_qwen["api_key"] != KEY and shown_qwen["profile"] == "qwencloud"
    plain_qwen = {key: value for key, value in shown_qwen.items() if key != "profile"}
    for moved in ([{**shown_qwen, "base_url": frankfurt}, shown_lab, shown_manual],
                  [plain_qwen, shown_lab, shown_manual],  # the profile dropped, the key kept
                  [shown_qwen, shown_lab, {**shown_manual, "profile": "qwencloud"}],  # a plain key made QwenCloud's
                  [shown_qwen, {**shown_lab, "base_url": QWEN, "profile": "qwencloud"}, shown_manual]):
        rows, error = normalize_connections(moved)
        assert error == ""
        with pytest.raises(QwenCloudKeyMoved) as raised:
            rehydrate_connections(rows, saved)
        assert isinstance(raised.value, ConnectionSecretIdentityAmbiguous)  # the 409 path Settings already maps
        assert raised.value.code == "QWENCLOUD_KEY_ADDRESS_CHANGED" and KEY not in str(raised.value)
    rows, error = normalize_connections([{**shown_qwen, "base_url": " HTTPS://AP-SOUTHEAST-1.maas.qwencloudapi.com/compatible-mode/v1/ "}])
    assert error == "" and rows[0]["base_url"] == QWEN  # one endpoint, saved in one spelling
    assert rehydrate_connections(rows, saved)[0]["api_key"] == KEY
    typed = rehydrate_connections(normalize_connections([{**shown_qwen, "base_url": frankfurt, "api_key": "sk-new"}])[0], saved)
    assert typed[0]["api_key"] == "sk-new" and typed[0]["base_url"] == frankfurt
    other = rehydrate_connections([shown_qwen, {**shown_lab, "base_url": "https://other.example/v1"},
                                   {**shown_manual, "base_url": frankfurt}], saved)
    assert [row["api_key"] for row in other[1:]] == ["sk-lab-synthetic", KEY]  # keys without the profile, as before


@pytest.mark.parametrize("row, error", [
    ({**ROW, "base_url": GENERIC}, "QwenCloud needs a pay-as-you-go Base URL"),
    ({**ROW, "base_url": "https://token-plan.maas.qwencloudapi.com/compatible-mode/v1"}, "pay-as-you-go Base URL"),
    ({**ROW, "profile": "dashscope"}, "profile must be qwencloud"),
    ({**ROW, "profile": True}, "profile must be qwencloud"),
    ({"kind": "deepseek", "name": "work", "api_key": KEY, "profile": "qwencloud"}, "unknown field(s) profile"),
    ({"kind": "openai-compatible", "name": "default", "profile": "qwencloud"}, "carries only kind, name and enabled"),
])
def test_the_profile_is_one_closed_choice_of_a_named_compatible_key(row, error):
    from ouroboros.provider_connections import normalize_connections

    rows, said = normalize_connections([row])
    assert rows == [] and error in said
    assert normalize_connections([{**ROW, "profile": " QwenCloud "}])[0][0]["profile"] == "qwencloud"
    assert "profile" not in normalize_connections([{**MANUAL, "profile": ""}])[0][0]  # a blank word is no profile


def test_the_existing_direct_key_keeps_its_endpoint_key_and_proposed_roles(qwen):
    from ouroboros.provider_models import exclusive_direct_kind

    assert _chat(model="deepseek::deepseek-flash", max_tokens=16)[0]["content"] == "DeepSeek here."
    [deepseek] = qwen.chats("api.deepseek.com")
    assert deepseek["authorization"] == [f"Bearer {DEEPSEEK_KEY}"] and not qwen.chats()
    # Main, Light and Fallbacks the owner has not chosen stay DeepSeek's after the QwenCloud key is added.
    roles = ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS")
    alone = provider_slot_proposals({"DEEPSEEK_API_KEY": DEEPSEEK_KEY})
    beside = provider_slot_proposals(_test_settings())
    assert {key: beside[key] for key in roles} == {key: alone[key] for key in roles}
    assert alone["OUROBOROS_MODEL"].startswith("deepseek::")
    # Every key without the profile, QwenCloud's address typed by hand among them, counts as it always did.
    assert exclusive_direct_kind(_test_settings()) == "deepseek"
    for row in (LAB, MANUAL):
        assert exclusive_direct_kind({**_test_settings(), "OUROBOROS_CONNECTIONS": [ROW, row]}) == ""


def test_one_exact_spelling_set_with_the_settings_page():
    """The server's test and the page's (``isQwenCloudUrl``, web/tests/settings_accounts.test.js) read one fixture."""
    from pathlib import Path

    from ouroboros.qwencloud import is_qwencloud_payg

    cases = json.loads((Path(__file__).resolve().parent.parent / "web/tests/fixtures/qwencloud_urls.json").read_text())
    assert [url for url in cases["accepted"] if not is_qwencloud_payg(url)] == []
    assert [url for url in cases["rejected"] if is_qwencloud_payg(url)] == []


ELSEWHERE = [GENERIC, "http://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1", f"{QWEN}?region=us-east-1",
             "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1/chat", "https://maas.qwencloudapi.com:444/compatible-mode/v1"]


@pytest.mark.parametrize("address", ELSEWHERE)
def test_a_qwencloud_key_saved_at_another_address_is_refused_before_any_send(qwen, monkeypatch, address):
    """Settings never saves it (``connections_invalid``); a document that holds one anyway (environment, a hand edit)
    sends nothing, a task's call or the Test, and is not configured anywhere: the key goes to its endpoint or nowhere."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target
    from ouroboros.provider_connections import configured_connections, connections_meta

    rows = [{**ROW, "base_url": address}]
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps(rows))
    with pytest.raises(ConnectionUnavailable) as raised:
        _chat(max_tokens=16)
    assert raised.value.reason == "not_a_qwencloud_endpoint" and KEY not in str(raised.value)
    settings = {"OUROBOROS_CONNECTIONS": rows, "OUROBOROS_MODEL": ROUTE}
    with pytest.raises(ConnectionUnavailable):
        resolve_target(ROUTE, settings)
    assert configured_connections(settings) == []
    assert {(c["kind"], c["name"]): c["configured"] for c in connections_meta(settings, settings)}[
        ("openai-compatible", "qwencloud")] is False
    _discovery_on(qwen, monkeypatch)
    assert provider_api._run_provider_test_with_settings("openai-compatible", settings, "qwencloud")["ok"] is False
    assert qwen.requests == []
    manual = {"OUROBOROS_CONNECTIONS": [{**MANUAL, "base_url": address}]}  # without the profile: any address, as before
    assert resolve_target(MANUAL_ROUTE, manual)["base_url"] == address


def test_a_qwencloud_key_sends_to_its_canonical_endpoint_and_follows_no_redirect(qwen, monkeypatch):
    """A loosely spelled saved address is the one endpoint its key is bound to (``qwencloud_address``, as Settings saves
    it); the HTTP client follows no redirect, so another host or region never receives the request, and a client that
    would follow one is refused as it is built. Other compatible keys keep the SDK's redirect default."""
    from ouroboros.llm_routing import resolve_target

    loose = " HTTPS://AP-SOUTHEAST-1.maas.qwencloudapi.com/compatible-mode/v1/\n"
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([{**ROW, "base_url": loose}, LAB]))
    target = resolve_target(ROUTE)
    assert (target["base_url"], target["follow_redirects"]) == (QWEN, False)
    transport = net_transport.remote_httpx_transport()
    follows: list[bool] = []

    def keepalive(*, follow_redirects: bool = True, target=None):
        follows.append(follow_redirects)
        return httpx.Client(transport=transport, follow_redirects=follow_redirects)

    monkeypatch.setattr(net_transport, "keepalive_http_client", keepalive)
    assert _chat(max_tokens=16)[0]["content"] == "Hello from Qwen."
    assert [r["url"] for r in qwen.chats()] == [f"{QWEN}/chat/completions"]
    _chat(model="openai-compatible@lab::m", max_tokens=16)
    assert follows == [False, True]
    qwen.redirect = "us-east-1.maas.qwencloudapi.com"
    with pytest.raises(Exception) as raised:
        _chat(max_tokens=16)
    assert getattr(raised.value, "status_code", None) == 307
    assert not qwen.chats("us-east-1.maas.qwencloudapi.com") and len(qwen.chats()) == 2
    monkeypatch.setattr(net_transport, "keepalive_http_client",
                        lambda **_kw: httpx.Client(transport=transport, follow_redirects=True))
    with pytest.raises(RuntimeError, match="must not follow redirects"):
        _chat(max_tokens=16)
    assert len(qwen.chats()) == 2


def test_a_qwencloud_key_and_a_plain_key_at_one_address_and_key_never_share_a_client(qwen, monkeypatch):
    """An install moving to the profile may hold both rows at the same address with the same key. Each gets its own
    SDK client, in either order: the plain one keeps hearing the SDK environment and its ``max_tokens``, the profile
    one never does."""
    for name, value in AMBIENT.items():
        monkeypatch.setenv(name, value.replace("Authorization", "X-Other"))
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([ROW, MANUAL]))
    for routes in ((MANUAL_ROUTE, ROUTE, MANUAL_ROUTE), (ROUTE, MANUAL_ROUTE)):
        client = LLMClient()
        _closing(client, lambda: [client.chat(messages=[{"role": "user", "content": "hi"}], model=route, max_tokens=16,
                                              timeout=20) for route in routes])
        assert len(client._remote_clients) == 2
    sent = [("x-other" in r["headers"], "max_tokens" in r["body"]) for r in qwen.chats()]
    assert sent == [(True, True), (False, False), (True, True), (False, False), (True, True)]
    assert all(r["authorization"][-1] == f"Bearer {KEY}" for r in qwen.chats())


@pytest.mark.parametrize("kind", [" openai-compatible ", "openai-compatible\n"])
def test_an_operator_rows_padded_kind_is_judged_as_the_row_it_finds(qwen, monkeypatch, kind):
    """``find_row`` reads a kind without its surrounding blanks; the profile is judged on that same reading (an
    operator's variable is not normalized by Settings). At another address such a key is refused before any send, at a
    loose spelling of its endpoint it sends there; a padded key without the profile keeps any address, as before."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target
    from ouroboros.provider_connections import configured_connections

    elsewhere = {"OUROBOROS_CONNECTIONS": [{**ROW, "kind": kind, "base_url": GENERIC}]}
    with pytest.raises(ConnectionUnavailable) as raised:
        resolve_target(ROUTE, elsewhere)
    assert raised.value.reason == "not_a_qwencloud_endpoint" and configured_connections(elsewhere) == []
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps(elsewhere["OUROBOROS_CONNECTIONS"]))
    with pytest.raises(ConnectionUnavailable):
        _chat(max_tokens=16)
    assert qwen.requests == []
    loose = {"OUROBOROS_CONNECTIONS": [{**ROW, "kind": kind,
                                        "base_url": " HTTPS://AP-SOUTHEAST-1.maas.qwencloudapi.com/compatible-mode/v1/"}]}
    target = resolve_target(ROUTE, loose)
    assert (target["base_url"], target["profile"], target["follow_redirects"]) == (QWEN, "qwencloud", False)
    plain = resolve_target("openai-compatible@lab::m", {"OUROBOROS_CONNECTIONS": [{**LAB, "kind": kind}]})
    assert plain["base_url"] == GENERIC and "profile" not in plain


def test_the_final_target_refuses_a_profile_address_its_row_reader_did_not_bind():
    """The target's own check, not a second reading of the row: a profiled named reader whose address is not the
    canonical pay-as-you-go one (a reader that bypassed ``connection_values``) is refused, with nothing sent."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.compatible_profiles import target_profile

    def reader(base_url):
        return lambda field, default="": {"profile": "qwencloud", "base_url": base_url}.get(field, default)

    assert target_profile("openai-compatible", reader(QWEN), "qwencloud") == {"profile": "qwencloud",
                                                                              "follow_redirects": False}
    for address in (GENERIC, f"{QWEN}/", QWEN.upper(), ""):
        with pytest.raises(ConnectionUnavailable) as raised:
            target_profile("openai-compatible", reader(address), "qwencloud")
        assert raised.value.reason == "not_a_qwencloud_endpoint"
    assert target_profile("openai-compatible", reader(GENERIC), "") == {}  # the built-in pair carries no profile
    assert target_profile("deepseek", reader(GENERIC), "qwencloud") == {}
