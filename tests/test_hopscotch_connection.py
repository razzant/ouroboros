"""Fixed-address gateway connections: shared key binding, discovery and Test, plus Hopscotch's GLM dialect.

Catalog facts reported in #5878 (GET https://api.hopscotchlabs.ai/v1/models, 2026-12-21): ids are pinned
``vendor/model`` (Hopscotch's API refuses a bare id); one list carries every surface and each row's
``uniblock.endpoint_families`` names the ones it serves.
"""
import asyncio
import json
from copy import deepcopy
from pathlib import Path

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Route

from ouroboros.compatible_profiles import profile_error, row_error
from ouroboros.gateway import models as provider_api
from ouroboros.hopscotch import BASE_URL, PROFILE, ZAI_MODELS
from ouroboros.llm_attempt import ConnectionUnavailable
from ouroboros.llm_routing import resolve_target
from ouroboros.provider_connections import configured_connections
from ouroboros.secret_masking import mask_settings_secret
from ouroboros.settings_setup_contract import derive_provider_profile
from tests._kimi_code_fixtures import BODY, ROW as KIMI, TOOLS, chat, settings, stub as stub_fixture
from tests._openrouter_wire import chunk, sse

stub = stub_fixture

KEY = "hopscotch-test-key-not-real"
ROW = {"kind": "openai-compatible", "name": "router", "profile": PROFILE, "base_url": BASE_URL, "api_key": KEY}
MANUAL = {**{key: value for key, value in ROW.items() if key != "profile"}, "name": "manual"}
GLM = ("z-ai/glm-5.3", "z-ai/glm-5.3-flash")
OTHER = "google-aistudio/gemini-3.8-flash"
HOUR = {"type": "ephemeral", "ttl": "1h"}  # the marks Main puts on its messages at the default cache lifetime


def route(model, row=ROW):
    return f"openai-compatible@{row['name']}::{model}"


def text(role, words):
    return {"role": role, "content": [{"type": "text", "text": words, "cache_control": HOUR}]}


@pytest.fixture
def wire(stub, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([ROW, MANUAL]))
    return stub[0]


def sent(wire, model, row=ROW, **kwargs):
    chat(route(model, row), [text("system", "rules"), text("user", "read it")], tools=TOOLS, **kwargs)
    request, body = wire.requests[-1]
    return request, body, json.dumps(body)


XINDU = {"kind": "openai-compatible", "name": "desk", "profile": "xindu",
         "base_url": "https://xindu.xyz/v1", "api_key": "synthetic-xindu-key"}


def test_xindu_uses_only_the_selected_key_for_discovery_and_chat(stub, monkeypatch):
    server, async_client = stub
    model = "gpt-6.3-astra"
    server.catalog = {"id": model}
    monkeypatch.setattr(provider_api, "env_proxies_configured", lambda: False)
    selection = route(model, XINDU)
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([XINDU]))
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")

    async def read():
        [(source, load)] = provider_api._provider_specs(settings(rows=[XINDU]))
        assert source["id"] == "openai-compatible@desk"
        async with async_client(transport=httpx.MockTransport(server)) as client:
            return await load(client)

    [item] = asyncio.run(read())
    assert item["value"] == selection
    chat(selection)
    assert [(request.method, str(request.url)) for request, _ in server.requests] == [
        ("GET", "https://xindu.xyz/v1/models"), ("POST", "https://xindu.xyz/v1/chat/completions"),
    ]
    for request, _ in server.requests:
        assert request.headers.get_list("authorization") == ["Bearer synthetic-xindu-key"]
        assert not {"openai-organization", "x-ambient"} & set(request.headers)
    assert server.requests[-1][1]["model"] == model


def test_xindu_refuses_a_missing_key_or_a_changed_endpoint_before_dispatch(stub, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")
    for row in [{**XINDU, "api_key": "  "}, {**XINDU, "base_url": "https://other.invalid/v1"}]:
        doc = settings(rows=[row])
        assert not provider_api._provider_specs(doc)
        with pytest.raises(ConnectionUnavailable):
            resolve_target(route("claude-opus-5-6", row), doc)
    assert not stub[0].requests


def test_the_exact_glm_ids_are_the_measured_ones():
    assert set(ZAI_MODELS) == set(GLM) and BASE_URL == "https://api.hopscotchlabs.ai/v1"


@pytest.mark.parametrize("model", GLM)
def test_the_first_tool_request_of_both_glm_passes_on_default_settings(wire, model):
    """What Hopscotch refused on a manual key (PR #5878, 2026-12-22): an hour-long cache mark, then ``medium``."""
    request, body, raw = sent(wire, model)
    assert str(request.url) == f"{BASE_URL}/chat/completions" and body["model"] == model and body["tools"]
    assert body["reasoning_effort"] == "high" and "cache_control" not in raw
    assert request.headers.get_list("authorization") == [f"Bearer {KEY}"]
    assert not {"openai-organization", "x-ambient"} & set(request.headers), "no ambient SDK identity reaches the router"


@pytest.mark.parametrize("model", GLM)
@pytest.mark.parametrize("retry", [False, True])
def test_glm_streams_a_tool_then_answers_its_result(wire, monkeypatch, model, retry):
    from ouroboros.llm import LLMClient
    from ouroboros.llm_messages import BLOCK_ROLE_KEY, STABLE_PREFIX_BLOCKS_KEY

    system = text("system", "Rules.")
    system[STABLE_PREFIX_BLOCKS_KEY] = 1
    system["content"][0][BLOCK_ROLE_KEY] = "A"
    system["content"].append({"type": "text", "text": "Evidence.", BLOCK_ROLE_KEY: "C"})
    asked = [system, text("user", "Read it."), text("assistant", "Earlier."), text("user", "Again.")]
    tools = deepcopy(TOOLS)
    tools[0]["cache_control"] = tools[0]["function"]["cache_control"] = HOUR
    saved = deepcopy((asked, tools))
    requests = []
    original = type(wire).__call__

    def handler(self, request):
        if request.method != "POST":
            return original(self, request)
        requests.append(request)
        if retry and len(requests) == 1:
            return httpx.Response(400, json={"error": {
                "code": "unsupported_parameter", "param": "stream_options",
                "message": "Unsupported parameter: 'stream_options'."}})
        if len(requests) == 1 + retry:
            events = [chunk({"role": "assistant", "reasoning_content": "Read "}, model=model),
                      chunk({"reasoning_content": "first.", "tool_calls": [{
                          "index": 0, "id": "call_fixture", "type": "function",
                          "function": {"name": "read_fixture", "arguments": "{"}}]}, model=model),
                      chunk({"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]}, model=model),
                      chunk(finish="tool_calls", model=model)]
        else:
            events = [chunk({"role": "assistant", "content": "It is "}, model=model),
                      chunk({"content": "7."}, "stop", model=model)]
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse(*events))

    monkeypatch.setattr(type(wire), "__call__", handler)
    reply, usage = chat(route(model), asked, tools=tools, stream=True)
    result = {**text("tool", "7"), "tool_call_id": "call_fixture"}
    continued = deepcopy(asked)
    continued[0]["content"][1]["text"] = "Later evidence."
    continued.extend([reply, result])
    continued_saved = deepcopy(continued)
    final, _ = chat(route(model), continued, tools=tools, stream=True)
    assert final["content"] == "It is 7." and len(requests) == 2 + retry
    assert (asked, tools) == saved and continued == continued_saved
    sent = [json.loads(request.content) for request in requests]
    # As for the owner's own server in test_compatible_cache_hints: name the original first block,
    # even after system text is joined, the later evidence changes, or stream_options is repaired.
    cache_key = LLMClient._prompt_cache_identity(route(model), asked)
    for index, (request, body) in enumerate(zip(requests, sent)):
        assert str(request.url) == f"{BASE_URL}/chat/completions"
        assert body["model"] == model and body["stream"] is True and body["reasoning_effort"] == "high"
        assert body["prompt_cache_key"] == cache_key
        rows = body["messages"]
        tail = "Later evidence." if index == len(sent) - 1 else "Evidence."
        assert rows[0]["content"] == f"Rules.\n\n{tail}" and rows[2]["content"] == "Earlier."
        for row_index, words in [(1, "Read it."), (3, "Again.")]:
            assert rows[row_index]["content"] == (words if model == GLM[0] else [{"type": "text", "text": words}])
        assert "cache_control" not in json.dumps(body)
    assert usage["wire_layout"]["system_spans"] == [[0, 6, "A"], [8, 17, "C"]]
    assert len(sent[-2]["messages"]) == 4
    assistant, answer = sent[-1]["messages"][4:]
    assert assistant["content"] == "" and assistant["reasoning_content"] == "Read first."
    [call] = assistant["tool_calls"]
    assert call["id"] == answer["tool_call_id"] == "call_fixture"
    assert call["function"] == {"name": "read_fixture", "arguments": "{}"}
    assert answer["role"] == "tool" and answer["content"] == "7"
    if retry:
        assert sent[0]["stream_options"] == {"include_usage": True}
        assert sent[1] == {key: value for key, value in sent[0].items() if key != "stream_options"}


def test_flash_keeps_the_users_media_and_a_schema_parameter_named_cache_control(wire):
    user = text("user", "What is this?")
    image = {"type": "image_url", "image_url": {"url": "https://example.invalid/fixture.png"}}
    user["content"].append(image)
    tools = deepcopy(TOOLS)
    tools[0]["function"]["parameters"]["properties"]["cache_control"] = {"type": "string"}
    chat(route(GLM[1]), [user], tools=tools)
    body = wire.requests[-1][1]
    assert body["messages"][0]["content"] == [{"type": "text", "text": "What is this?"}, image]
    assert body["tools"][0]["function"]["parameters"]["properties"]["cache_control"] == {"type": "string"}


@pytest.mark.parametrize(("asked", "tier"), [("none", "low"), ("low", "low"), ("xhigh", "max")])
@pytest.mark.parametrize("model", GLM)
def test_the_exact_glm_ids_carry_zai_effort_tiers(wire, model, asked, tier):
    assert sent(wire, model, reasoning_effort=asked)[1]["reasoning_effort"] == tier


@pytest.mark.parametrize("model", ["z-ai/glm-5.2", OTHER])
def test_other_models_keep_their_effort_and_five_minute_marks(wire, model):
    _request, body, raw = sent(wire, model)
    assert body["reasoning_effort"] == "medium"
    assert isinstance(body["messages"][0]["content"], list)
    assert '"ttl": "5m"' in raw and '"1h"' not in raw


def test_a_manual_key_at_the_same_address_is_left_as_it_was(wire):
    _request, body, raw = sent(wire, GLM[0], MANUAL)
    assert isinstance(body["messages"][0]["content"], list)
    assert body["reasoning_effort"] == "medium" and '"ttl": "1h"' in raw
    assert "profile" not in resolve_target(route(GLM[0], MANUAL), settings(rows=[ROW, MANUAL]))


def test_the_key_stays_at_its_own_address(wire):
    moved = {**ROW, "base_url": "https://evil.example/v1"}
    assert row_error(ROW) == "" and BASE_URL in row_error(moved)
    with pytest.raises(ConnectionUnavailable) as caught:
        resolve_target(route(GLM[0]), settings(rows=[moved]))
    assert caught.value.reason == "not_a_hopscotch_endpoint"
    wire.redirect = True
    with pytest.raises(Exception, match="307"):
        sent(wire, GLM[0])
    assert {request.url.host for request, _body in wire.requests} == {"api.hopscotchlabs.ai"}


@pytest.mark.parametrize("before,after", [(ROW, KIMI), (KIMI, ROW), (XINDU, ROW), (ROW, XINDU)])
def test_a_kept_key_never_moves_to_another_service(before, after):
    from ouroboros.gateway.secret_rows import ProfileKeyMoved, mask_connections, rehydrate_connections

    [shown] = mask_connections([before])
    with pytest.raises(ProfileKeyMoved):
        rehydrate_connections([{**shown, "base_url": after["base_url"], "profile": after["profile"]}], [before])


def _test_connection(stub, monkeypatch, model, row=ROW, *, overrides=None):
    selected = route(model, row) if model else ""
    doc = settings(rows=[row], model=selected if row is MANUAL else "", OUROBOROS_MAIN_CHAT_MODEL=selected)
    monkeypatch.setattr(provider_api, "skill_settings", lambda *_: doc)
    path = "/api/providers/test"
    app = Starlette(routes=[Route(path, provider_api.api_provider_test, methods=["POST"])])

    async def press():
        async with stub[1](transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.post(path, json={"provider_id": "openai-compatible", "connection": row["name"],
                                                 "overrides": overrides or {}})

    reply = asyncio.run(press())
    assert reply.status_code == 200
    return reply.json()


def test_xindu_test_waits_for_a_chosen_model_and_reports_the_one_sent(stub, monkeypatch):
    refused = _test_connection(stub, monkeypatch, "", XINDU)
    assert not refused["ok"] and "Xindu" in refused["error"] and not stub[0].requests
    model = "gemini-4-argon"
    result = _test_connection(stub, monkeypatch, model, XINDU)
    assert result["ok"] and result["model"] == model
    [(request, body)] = stub[0].requests
    assert str(request.url) == "https://xindu.xyz/v1/chat/completions" and body["model"] == model


def test_hopscotch_test_names_the_key_and_where_to_choose_its_model(stub, monkeypatch):
    refused = _test_connection(stub, monkeypatch, "")
    assert not refused["ok"] and "Hopscotch" in refused["error"] and GLM[0] in refused["error"]
    assert "Kimi" not in refused["error"] and "Start Ouroboros" not in refused["error"]
    assert "model" not in refused and not stub[0].requests


def test_hopscotch_test_withheld_at_admission_reports_no_tested_model(stub, monkeypatch):
    from ouroboros import model_concurrency

    def unavailable(*_args, **_kwargs):
        raise model_concurrency.ModelSlotTimeout("Synthetic expiry before dispatch")

    monkeypatch.setattr(model_concurrency, "model_call_scope", unavailable)
    refused = _test_connection(stub, monkeypatch, GLM[0])
    assert not refused["ok"] and "request was not sent" in refused["error"]
    assert "model" not in refused and not stub[0].requests


@pytest.mark.parametrize("model,outcome", [
    (GLM[0], "aliased"), (GLM[1], "aliased"), (GLM[0], "http-refusal"), (GLM[0], "empty"),
    (GLM[0], "empty-cutoff"), (GLM[0], "reasoning-cutoff"), (GLM[0], "text-cutoff"),
])
def test_hopscotch_test_reports_the_model_sent(stub, monkeypatch, model, outcome):
    server = stub[0]
    finish = "length" if outcome.endswith("cutoff") else "stop"
    content = None if outcome in {"empty", "empty-cutoff", "reasoning-cutoff"} else "OK"
    message = {"role": "assistant", "content": content}
    if outcome == "reasoning-cutoff":
        message["reasoning_content"] = "Still thinking"
    server.body = {**BODY, "model": "upstream/glm-alias", "choices": [
        {"index": 0, "message": message, "finish_reason": finish}]}
    if outcome == "http-refusal":
        server.error = (400, "Synthetic upstream refusal")

    reply = _test_connection(stub, monkeypatch, model)
    ok = outcome in {"aliased", "reasoning-cutoff", "text-cutoff"}
    assert reply["ok"] is ok and bool(reply.get("error")) is not ok
    assert reply["model"] == model
    [(request, body)] = server.requests
    assert request.method == "POST" and str(request.url) == f"{BASE_URL}/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert body == {"model": model, "messages": [{"role": "user", "content": "Reply OK"}],
                    "max_tokens": 512, "reasoning_effort": "low"}


@pytest.mark.parametrize("model,signal", [
    (GLM[0], signal) for signal in ("content_filter", "refusal", "error", "message-refusal", "body-error", "error-only")
] + [(OTHER, "body-error"), (OTHER, "content_filter")])
def test_hopscotch_test_reports_explicit_completion_failure(stub, monkeypatch, model, signal):
    message = {"role": "assistant", "content": "OK"}
    choice = {"index": 0, "message": message,
              "finish_reason": signal if signal in {"content_filter", "refusal", "error"} else "stop"}
    body = {**BODY, "model": "upstream/alias", "choices": [choice]}
    if signal == "message-refusal":
        message["refusal"] = "Synthetic upstream refusal"
    if signal in {"body-error", "error-only"}:
        body["error"] = {"message": "Synthetic upstream error"}
    if signal == "error-only":
        body.pop("choices")
    stub[0].body = body

    reply = _test_connection(stub, monkeypatch, model)
    assert reply["ok"] is False and reply["model"] == model and reply.get("error")
    [(_request, sent_body)] = stub[0].requests
    assert sent_body["model"] == model


def test_hopscotch_test_never_shows_a_model_id_containing_the_key(stub, monkeypatch):
    model = f"vendor/{KEY}"
    reply = _test_connection(stub, monkeypatch, model)
    assert reply == {"ok": True}
    [(_request, body)] = stub[0].requests
    assert body["model"] == model


@pytest.mark.parametrize("model,row,finish,ok", [
    (OTHER, ROW, "stop", True), (OTHER, ROW, "length", True),
    (GLM[0], MANUAL, "stop", True), (GLM[0], MANUAL, "content_filter", True),
])
def test_hopscotch_test_probe_parameters_only_change_for_the_profiled_glms(stub, monkeypatch, model, row, finish, ok):
    message = {"role": "assistant", "content": "OK" if finish == "stop" else None}
    stub[0].body = {**BODY, "model": "upstream/alias", "error": None, "choices": [
        {"index": 0, "message": message, "finish_reason": finish}]}
    reply = _test_connection(stub, monkeypatch, model, row)
    assert reply["ok"] is ok
    assert reply.get("model") == (model if row is ROW else None)
    if not ok:
        assert reply.get("error")
    [(_request, body)] = stub[0].requests
    assert body == {"model": model, "messages": [{"role": "user", "content": "Reply OK"}], "max_tokens": 16}


def _catalog(stub, monkeypatch, handler, *, row=ROW, base_url=BASE_URL):
    monkeypatch.setattr(provider_api, "skill_settings", lambda *_: settings(rows=[row]))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: stub[1](transport=httpx.MockTransport(handler), **kw))
    path = "/api/openai-compatible/models"
    app = Starlette(routes=[Route(path, provider_api.api_openai_compatible_models, methods=["POST"])])
    asked = {"baseUrl": base_url, "apiKey": mask_settings_secret("OPENAI_COMPATIBLE_API_KEY", KEY), "connection": row["name"]}

    async def read():
        async with stub[1](transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.post(path, json=asked)

    return asyncio.run(read())


def test_whitespace_only_profiled_key_does_not_claim_a_kept_secret_moved(stub, monkeypatch):
    row = {**ROW, "api_key": " \t "}
    wrong = "https://another.invalid/v1"
    hint = row_error({**row, "base_url": wrong})
    with monkeypatch.context() as listing:
        catalog = _catalog(stub, listing, lambda _: pytest.fail("must not list models"), row=row, base_url=wrong)
    assert catalog.status_code == 400 and catalog.json() == {"error": hint}
    tested = _test_connection(stub, monkeypatch, GLM[0], row, overrides={"base_url": wrong})
    assert tested == {"ok": False, "error": hint} and not stub[0].requests


@pytest.mark.parametrize("row", [MANUAL, {**ROW, "profile": "later-router"}])
def test_the_named_model_list_refuses_an_unknown_profile_before_dispatch(stub, monkeypatch, row):
    seen = []

    def handler(request):
        seen.append((str(request.url), request.headers["authorization"]))
        return httpx.Response(200, json={"data": [{"id": OTHER}]})

    reply = _catalog(stub, monkeypatch, handler, row=row)
    if row is MANUAL:
        assert reply.status_code == 200 and reply.json()["models"] == [OTHER]
        assert seen == [(f"{BASE_URL}/models", f"Bearer {KEY}")]
    else:
        assert not seen
        assert reply.status_code == 400 and reply.json()["error"] == profile_error(row["profile"])


async def _picked(stub, handler):
    [(_source, load)] = provider_api._provider_specs(settings(rows=[ROW]))
    async with stub[1](transport=httpx.MockTransport(handler)) as client:
        return [item["id"] for item in await load(client)]


@pytest.mark.parametrize("surface", ["the key's form", "the model pickers"])
def test_the_model_list_hides_only_rows_that_say_they_do_not_chat(stub, monkeypatch, surface):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"data": [
            {"id": GLM[0], "uniblock": {"endpoint_families": ["chat_completions"]}},
            {"id": "anthropic/claude-sonnet-5", "uniblock": {"endpoint_families": ["chat_completions", "messages"]}},
            {"id": "cohere/embed-english-v3.0", "uniblock": {"endpoint_families": ["embeddings"]}},
            {"id": "google-aistudio/gemini-2.5-flash-preview-tts", "uniblock": {"endpoint_families": ["audio_speech"]}},
            {"id": "vendor/undescribed"},
            {"id": "vendor/empty", "uniblock": {"endpoint_families": []}},
        ]})

    if surface == "the key's form":
        listed = _catalog(stub, monkeypatch, handler).json()["models"]
    else:
        listed = asyncio.run(_picked(stub, handler))
    assert sorted(listed) == ["anthropic/claude-sonnet-5", "vendor/empty", "vendor/undescribed", GLM[0]]
    assert [(str(request.url), request.headers["authorization"]) for request in seen] == [
        (f"{BASE_URL}/models", f"Bearer {KEY}")]


def test_a_redirected_model_list_never_carries_the_key(stub, monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.url.host)
        return httpx.Response(307, headers={"location": "https://evil.example/v1/models"})

    assert _catalog(stub, monkeypatch, handler).status_code != 200
    assert seen == ["api.hopscotchlabs.ai"]


PROFILED_KEYS = json.loads((Path(__file__).parents[1] / "web/tests/fixtures/profiled_keys.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", PROFILED_KEYS, ids=[case["case"] for case in PROFILED_KEYS])
def test_which_keys_serve_and_what_they_propose(case):
    """The table the browser reads too (web/tests/api_connections.test.js): setup and the server judge a key alike."""
    doc = {"OUROBOROS_CONNECTIONS": case["rows"]}
    assert sorted(name for _kind, name in configured_connections(doc) if name) == case["configured"]
    assert derive_provider_profile(doc) == case["profile"]
