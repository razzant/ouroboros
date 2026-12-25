"""Z.ai (GLM) direct provider: registry, plan-selected endpoint, the effort
projection at the send boundary, and the 429/1113 billing classification.

Facts pinned here come from the contributor's live probe (PR #1207, 2026-09-21,
Coding Plan key, glm-5.3) and docs.z.ai: the provider accepts exactly
``low``/``high``/``max``, an ABSENT ``reasoning_effort`` is served at max,
thinking cannot be disabled (HTTP 400 code 1210), forced tool_choice works with
thinking on, and plan exhaustion arrives as HTTP 429 code 1113.
"""
import json
import os

import pytest

from ouroboros import provider_models
from ouroboros.llm import LLMClient
from tests._openrouter_wire import WireResponse, chunk, completion, isolated as isolated, payload, rows, run_driver, sse
from tests.test_stream_timeout_repeat import CHILD, WireLLM, sleeps as sleeps, wire_env as wire_env
from ouroboros.provider_models import (
    DIRECT_PROVIDER_DEFAULTS,
    DIRECT_PROVIDER_REVIEW_ROLES,
    ZAI_DIRECT_DEFAULTS,
    ZAI_PLAN_ENDPOINTS,
    ZAI_REASONING_EFFORT_ALIASES,
    migrate_model_value,
    normalize_model_identity,
    normalize_zai_reasoning_effort,
    provider_for_model,
    provider_has_credentials,
    resolve_zai_base_url,
)

_PROVIDER_ENV_KEYS = (
    "OPENROUTER_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL",
    "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL",
    "ANTHROPIC_API_KEY", "MINIMAX_API_KEY", "DEEPSEEK_API_KEY",
    "ZAI_API_KEY", "ZAI_PLAN",
    "CLOUDRU_FOUNDATION_MODELS_API_KEY", "GIGACHAT_CREDENTIALS",
    "GIGACHAT_USER", "GIGACHAT_PASSWORD", "USE_LOCAL_MAIN",
)


def _clear_provider_env(monkeypatch):
    for key in _PROVIDER_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _zai_target(model="glm-5.3"):
    return {
        "provider": "zai",
        "resolved_model": model,
        "usage_model": f"zai/{model}",
        "api_key": "sk-x",
        "base_url": ZAI_PLAN_ENDPOINTS["payg"],
        "supports_openrouter_extensions": False,
    }


def _build(target, effort, tool_choice="auto", tools=None):
    client = LLMClient()
    kwargs = client._build_remote_kwargs(
        target, [{"role": "user", "content": "hi"}], effort, 256, tool_choice, None, tools,
    )
    return kwargs, client._pop_effort_clamp_disclosure()


def _refusal(code, message, status=400):
    import httpx

    return httpx.Response(status, json={"error": {"code": code, "message": message}})


TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
THOUGHT = "  first\r\n\u03bb\tsecond  "  # what the recorded stream assembles to


@pytest.fixture
def zai_wire(monkeypatch, tmp_path):
    """The real client and SDK over synthetic HTTP: ``(sent, answers)``. ``answers`` holds one-shot replies."""
    from pathlib import Path

    import httpx
    from ouroboros import net_transport, request_wire_contract
    from ouroboros.usage_accounting import UsageScope, usage_scope
    from tests._socket_seal import block_network_except_socketpair

    recorded = (Path(__file__).parent / "fixtures/llm_wire/zai/glm-5.4/tool_stream.sse").read_bytes()
    sent, answers = [], []

    def answer(request):
        body = json.loads(request.content)
        sent.append((request, body))
        if answers:
            return answers.pop(0)
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=recorded.replace(b"glm-5.4", body["model"].encode()))
        return httpx.Response(200, json=completion(model=body["model"], choices=[
            {"index": 0, "finish_reason": "stop",
             "message": {"role": "assistant", "content": "ok", "reasoning_content": "later"}}]))

    block_network_except_socketpair(monkeypatch, lambda *_a, **_kw: pytest.fail("unexpected network access"))
    monkeypatch.setattr(net_transport, "remote_httpx_transport", lambda *_a, **_kw: httpx.MockTransport(answer))
    monkeypatch.setattr(net_transport, "env_proxies_configured", lambda: False)
    monkeypatch.setattr(request_wire_contract, "canonical_wire_evidence_root", lambda: tmp_path)
    monkeypatch.setenv("ZAI_PLAN", "payg")
    monkeypatch.setenv("ZAI_API_KEY", "fixture-first")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer ambient\nX-Ambient: no")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-ambient")
    with usage_scope(UsageScope(drive_root=tmp_path, task_id="echo")):
        yield sent, answers


def _tool_turn(client, route):
    from ouroboros.loop_completion_schema import append_ordinary_tool_reply

    history = [{"role": "user", "content": "look up"}]
    append_ordinary_tool_reply(None, history, client.chat(
        messages=history, model=route, tools=[TOOL], max_tokens=128, stream=True)[0])
    history.append({"role": "tool", "tool_call_id": "call_a", "content": "four"})
    return json.loads(json.dumps(history))  # a task keeps its history as JSON between sends


class TestPreservedThinking:
    @pytest.mark.parametrize("plan", ["coding", "payg"])
    @pytest.mark.parametrize("model", ["glm-5.4", "glm-5.3"])
    def test_streamed_tool_reply_returns_only_to_its_producer(self, monkeypatch, zai_wire, model, plan):
        """Two turns through the SDK, read from the serialized requests, for each model on each plan."""
        import httpx
        from openai import APIStatusError
        from ouroboros.reasoning_artifacts import ECHO_OWNER_KEY

        sent, answers = zai_wire
        other = {"glm-5.4": "glm-5.3", "glm-5.3": "glm-5.4"}[model]
        monkeypatch.setenv("ZAI_PLAN", plan)
        monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([
            {"kind": "zai", "name": "other", "api_key": "fixture-first", "plan": plan},
            {"kind": "openai-compatible", "name": "plain", "api_key": "fixture-key", "base_url": "https://plain.invalid/v1"},
        ]))
        client = LLMClient()
        history = _tool_turn(client, f"zai::{model}")
        saved = json.dumps(history)

        def send(route=f"zai::{model}", **options):
            client.chat(messages=history, model=route, tools=[TOOL], max_tokens=128, **options)
            return sent[-1][1]["messages"][1]

        assistant = send()
        request, body = sent[-1]
        assert assistant["reasoning_content"] == THOUGHT
        assert assistant["tool_calls"][0]["id"] == body["messages"][2]["tool_call_id"] == "call_a"
        assert body["messages"][2]["content"] == "four"
        assert request.url == resolve_zai_base_url(plan) + "/chat/completions"
        assert "thinking" not in body and "clear_thinking" not in json.dumps(body)  # the model's own mode stands
        assert send(f"zai@default::{model}") == send(no_proxy=True) == assistant
        negative_start = len(sent)
        for route in (f"zai::{other}", f"zai@other::{model}", f"openai-compatible@plain::{model}"):
            send(route)
        monkeypatch.setenv("ZAI_PLAN", "coding" if plan == "payg" else "payg")
        send()
        monkeypatch.setenv("ZAI_PLAN", plan)
        monkeypatch.setenv("ZAI_API_KEY", "fixture-second")
        send()
        for _request, body in sent[negative_start:]:
            assert "reasoning_content" not in body["messages"][1]
            assert body["messages"][1]["tool_calls"] == assistant["tool_calls"]
        monkeypatch.setenv("ZAI_API_KEY", "fixture-first")
        assert send() == assistant and json.dumps(history) == saved
        previous = len(sent)
        answers.append(httpx.Response(307, headers={"location": "https://elsewhere.invalid/v1"}))
        with pytest.raises(APIStatusError) as error:
            send()
        assert error.value.status_code == 307 and len(sent) == previous + 1
        zai_keys = ["fixture-first"] * negative_start + [
            "fixture-first", "fixture-first", "fixture-first", "fixture-second", "fixture-first", "fixture-first",
        ]
        assert [request.headers.get_list("authorization") for request, _ in sent if request.url.host == "api.z.ai"] == [
            [f"Bearer {key}"] for key in zai_keys
        ]
        for request, body in sent:
            wire = json.dumps(body) + str(dict(request.headers))
            assert ECHO_OWNER_KEY not in wire and history[1][ECHO_OWNER_KEY][-1] not in wire
            if request.url.host == "api.z.ai":
                assert "x-ambient" not in request.headers and "openai-organization" not in request.headers

    @pytest.mark.parametrize(("field", "echo"), [
        ("reasoning_content", THOUGHT), ("messages[1].reasoning_content", THOUGHT),
        ("messages.1.reasoning_content", THOUGHT), ("reasoning_content", ""),
    ])
    @pytest.mark.parametrize("asynchronous", [False, True])
    def test_a_refusal_naming_the_echo_is_answered_once_without_it(self, zai_wire, tmp_path, field, echo, asynchronous):
        """Z.ai's documented 1214 names the field. One retry omits it, the transcript adopts what was read, the
        route learns nothing, and the next turn carries only the new reasoning."""
        import asyncio

        from ouroboros.request_wire_contract import REQUEST_WIRE_STATE_FILE
        from ouroboros.send_clock import main_send_scope

        sent, answers = zai_wire
        client = LLMClient()
        history = _tool_turn(client, "zai::glm-5.3")
        history[1]["reasoning_content"] = echo
        fresh = json.loads(json.dumps(history))
        options = dict(model="zai::glm-5.3", tools=[TOOL], max_tokens=128)

        async def send_async(messages):
            with main_send_scope(None, messages):
                return await client.chat_async(messages=messages, **options)

        def send(messages):
            if asynchronous:
                return asyncio.run(send_async(messages))
            with main_send_scope(None, messages):
                return client.chat(messages=messages, **options)

        answers.append(_refusal("1214", f"Parameter `{field}` is invalid. Please check the documentation."))
        reply, usage = send(history)
        refused, retried = (body for _request, body in sent[-2:])
        assert len(sent) == 3 and refused["messages"][1].pop("reasoning_content") == echo
        assert refused == retried  # nothing but the refused field left the request
        assert usage["request_wire"]["applied_actions"][0]["action"]["fields"] == ["messages.reasoning_content"]
        store = tmp_path / "state" / REQUEST_WIRE_STATE_FILE
        assert not store.exists() or "messages.reasoning_content" not in store.read_text()
        assert "reasoning_content" not in history[1] and history[1]["tool_calls"] and history[2]["content"] == "four"
        history += [reply, {"role": "user", "content": "go on"}]
        send(history)
        assert len(sent) == 4
        assert [row.get("reasoning_content") for row in sent[-1][1]["messages"]] == [None, None, None, "later", None]
        send(fresh)  # another conversation keeps its own reasoning at once
        assert len(sent) == 5 and sent[-1][1]["messages"][1]["reasoning_content"] == echo

    @pytest.mark.parametrize(("status", "code", "message"), [
        (400, "1210", "Invalid API parameter, please check the documentation."),
        (400, "1213", "Parameter `reasoning_content` was not received."),
        (400, "1214", "Parameter `messages` is invalid. Please check the documentation."),
        (400, "1214", "Parameter `thinking` is invalid. Please check reasoning_content."),
        (400, "1214", "Parameter `messages[2].reasoning_content` is invalid."),  # tool result
        (400, "1214", "Parameter `messages.99.reasoning_content` is invalid."),  # no such row
        (400, "1261", "Prompt too long"),
        (429, "1302", "Parameter `reasoning_content` is invalid. Please check the documentation."),
        (500, "1214", "Parameter `reasoning_content` is invalid. Please check the documentation."),
        (400, "", "Extra inputs are not permitted"),
    ])
    def test_no_other_refusal_resends_without_the_echo(self, zai_wire, status, code, message):
        from openai import APIStatusError

        sent, answers = zai_wire
        client = LLMClient()
        history = _tool_turn(client, "zai::glm-5.4")
        answers += [_refusal(code, message, status) for _ in range(8)]
        with pytest.raises(APIStatusError):
            client.chat(messages=history, model="zai::glm-5.4", tools=[TOOL], max_tokens=128)
        assert len(sent) > 1 and all(body["messages"][1]["reasoning_content"] == THOUGHT for _, body in sent[1:])

    @pytest.mark.parametrize(("status", "param", "diagnostic", "retry"), [
        (400, "messages[1].reasoning_content", "reasoning_content", True),
        (400, "messages.1.reasoning_content", "reasoning_content", True),
        (400, "messages[2].reasoning_content", "reasoning_content", False),
        (400, "messages.99.reasoning_content", "reasoning_content", False),
        (400, "reasoning_content", "messages[2].reasoning_content", False),
        (422, "reasoning_content", "body.messages[2].reasoning_content", False),
        (422, "reasoning_content", "body.messages[-1].reasoning_content", False),
        (422, "body.messages[1].reasoning_content", "body.messages[1].reasoning_content", True),
    ])
    def test_typed_echo_refusal_checks_the_sent_row_without_1214(self, zai_wire, status, param, diagnostic, retry):
        import httpx
        from openai import APIStatusError
        from ouroboros.reasoning_artifacts import ECHO_OWNER_KEY
        from ouroboros.send_clock import main_send_scope

        sent, answers = zai_wire
        client = LLMClient()
        route = "zai::glm-5.3"
        history = _tool_turn(client, route)
        saved = json.dumps(history)
        answers.append(httpx.Response(status, json={"error": {
            "code": "unsupported_parameter", "param": param,
            "message": f"Unsupported parameter: '{diagnostic}'.",
        }}))
        with main_send_scope(None, history):
            if retry:
                client.chat(messages=history, model=route, tools=[TOOL], max_tokens=128)
            else:
                with pytest.raises(APIStatusError):
                    client.chat(messages=history, model=route, tools=[TOOL], max_tokens=128)

        assert len(sent) == (3 if retry else 2)
        assert sent[1][1]["messages"][1]["reasoning_content"] == THOUGHT
        if retry:
            refused = json.loads(json.dumps(sent[1][1]))
            refused["messages"][1].pop("reasoning_content")
            assert sent[2][1] == refused
            assert "reasoning_content" not in history[1] and ECHO_OWNER_KEY not in history[1]
        else:
            assert json.dumps(history) == saved

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("reply_kind", ["sse_network_error", "sse_legacy_function_call", "json_empty",
                                            "json_blank", "json_error_with_text", "json_malformed_tool"])
    def test_unsuccessful_echo_retry_does_not_change_history(self, zai_wire, asynchronous, reply_kind):
        import asyncio

        import httpx
        from ouroboros.send_clock import main_send_scope

        sent, answers = zai_wire
        client = LLMClient()
        route = "zai::glm-5.3"
        history = _tool_turn(client, route)
        saved = json.dumps(history)
        streamed = reply_kind.startswith("sse_")
        answers.append(_refusal("1214", "Parameter `reasoning_content` is invalid."))
        if streamed:
            data, finish = {"role": "assistant"}, "network_error"
            if reply_kind == "sse_legacy_function_call":
                data["function_call"] = {"name": "lookup", "arguments": "{}"}
                finish = "function_call"
            answers.append(httpx.Response(
                200, headers={"content-type": "text/event-stream"},
                content=sse(chunk(data, finish, model="glm-5.3")),
            ))
        else:
            finish, text = ("error", "partial") if reply_kind == "json_error_with_text" else ("stop", "  ")
            message = {"role": "assistant", "content": text}
            if reply_kind == "json_malformed_tool":
                finish, message["content"] = "tool_calls", None
                message["tool_calls"] = [{"id": "c", "type": "function", "function": {"name": "", "arguments": "{}"}}]
            choices = [] if reply_kind == "json_empty" else [{
                "index": 0, "finish_reason": finish, "message": message,
            }]
            answers.append(httpx.Response(200, json=completion(model="glm-5.3", choices=choices)))
        options = dict(messages=history, model=route, tools=[TOOL], max_tokens=128, stream=streamed)

        async def send_async():
            with main_send_scope(None, history):
                await client.chat_async(**options)

        if asynchronous:
            asyncio.run(send_async())
        else:
            with main_send_scope(None, history):
                client.chat(**options)

        assert len(sent) == 3
        assert sent[1][1]["messages"][1]["reasoning_content"] == THOUGHT
        assert "reasoning_content" not in sent[2][1]["messages"][1]
        assert json.dumps(history) == saved

    @pytest.mark.parametrize("second", ["refused", "worked", "cut"])
    def test_a_second_refusal_reported_work_or_a_cut_reply_is_not_repeated(self, zai_wire, second):
        import httpx
        from ouroboros.send_clock import main_send_scope

        sent, answers = zai_wire
        client = LLMClient()
        history = _tool_turn(client, "zai::glm-5.4")
        named = {"code": "1214", "message": "Parameter `reasoning_content` is invalid. Please check the documentation."}
        streamed = second == "cut"
        if second == "refused":
            answers += [_refusal(named["code"], named["message"]) for _ in range(8)]
        elif second == "worked":  # the refusal reports generated tokens: work was done, so nothing is sent again
            answers += [httpx.Response(400, json={"error": named, "usage": {
                "prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}}) for _ in range(8)]
        else:
            partial = chunk({"role": "assistant", "content": "partial"}, model="glm-5.4")
            answers += [httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"".join(
                b"data: " + json.dumps(frame).encode() + b"\n\n" for frame in (partial, {"error": named}))) for _ in range(8)]
        with pytest.raises(Exception, match="SSE error" if streamed else "reasoning_content"), main_send_scope(None, history):
            client.chat(messages=history, model="zai::glm-5.4", tools=[TOOL], max_tokens=128, stream=streamed)
        carried = ["reasoning_content" in body["messages"][1] for _request, body in sent[1:]]
        assert carried == ([True, False] if second == "refused" else [True])
        assert history[1]["reasoning_content"] == THOUGHT

    def test_native_review_adopts_the_accepted_echo_removal(self, zai_wire, tmp_path):
        import httpx
        from dataclasses import replace
        from ouroboros.reasoning_artifacts import ECHO_OWNER_KEY
        from ouroboros.review_execution import ReviewAssignment, ReviewRouteKind
        from ouroboros.review_native_episode import NativeToolRoundReviewExecutor
        from ouroboros.review_substrate import ReviewRequest, ReviewSlot
        from ouroboros.usage_accounting import current_usage_scope, usage_scope

        foreign = {"role": "assistant", "content": "earlier route", "reasoning_content": "foreign echo",
                   ECHO_OWNER_KEY: ["zai", "other", "https://other.invalid/v1", "key-only", "glm-5.3", "fixture"]}

        class SeededEpisode(NativeToolRoundReviewExecutor):
            def _open_episode(self, *args):
                registry, schemas, self.history, size = super()._open_episode(*args)
                self.history += [dict(foreign), {"role": "user", "content": "Continue the review"}]
                return registry, schemas, self.history, size

            def _store_source(self, source_id, source, **kwargs):
                if source_id == "round-1":
                    self.first_source_echo = source["messages"][0]["reasoning_content"]
                return super()._store_source(source_id, source, **kwargs)

        def tool_reply(call_id, reasoning):
            return httpx.Response(200, json=completion(model="glm-5.3", choices=[{
                "index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                "reasoning_content": reasoning, "tool_calls": [{"id": call_id, "type": "function", "function": {
                    "name": "read_file", "arguments": '{"path":"subject.txt"}'}}]},
            }]))

        repo = tmp_path / "subject"
        repo.mkdir()
        (repo / "subject.txt").write_text("synthetic review source", encoding="utf-8")
        request = ReviewRequest(surface="multi_model_review", goal="review", task_id="t-zai",
                                session_root=str(repo), session_task="Read the file and return []", no_proxy=True)
        slot = ReviewSlot(slot_id="zai", model="zai::glm-5.3", effort="low", route=ReviewRouteKind.API_CHAT)
        sent, answers = zai_wire
        answers += [tool_reply("first", ""), _refusal("1214", "Parameter reasoning_content is invalid."),
                    tool_reply("next", THOUGHT), httpx.Response(200, json=completion(model="glm-5.3", choices=[{
                        "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "[]"},
                    }]))]
        episode = SeededEpisode(ReviewAssignment(request=request, slot=slot, call_id="zai-op", custody_root=tmp_path),
                                llm=LLMClient())
        with usage_scope(replace(current_usage_scope(), non_task_operation=True)):
            result = episode.execute()
        assert result.raw_text == "[]" and result.usage["native_rounds"] == 3 and len(sent) == 4
        refused, retried, third = [body["messages"] for _, body in sent[1:]]
        assert [row["reasoning_content"] for row in refused if "reasoning_content" in row] == [""]
        first_holder = next(row for row in refused if "reasoning_content" in row)
        assert first_holder.pop("reasoning_content") == "" and refused == retried
        assert episode.history[2] == foreign  # another connection's canonical history was never a repair target
        assert episode.first_source_echo == ""  # the source remains the original answer
        assert [row["reasoning_content"] for row in third if "reasoning_content" in row] == [THOUGHT]
        tool_results = [row for row in third if row["role"] == "tool"]
        assert [row["tool_call_id"] for row in tool_results] == ["first", "next"]
        assert all("synthetic review source" in row["content"] for row in tool_results), tool_results

    def test_only_original_assistant_strings_survive_replay_and_estimation(self):
        from ouroboros.context_measurement import estimate_context_prompt_tokens
        from ouroboros.loop_output_exhaustion import kept_assistant_fields
        from ouroboros.reasoning_artifacts import ECHO_OWNER_KEY

        client = LLMClient()
        target = _zai_target("glm-5.4")
        plain = {"role": "assistant", "content": "ok"}

        def receive(value, *, model="GLM-5.4-1220", role="assistant"):  # the producer is our dispatch, not a reply label
            msg = {**plain, "role": role, "reasoning_content": value, ECHO_OWNER_KEY: ["from-body"]}
            return client._normalize_remote_response({"model": model, "choices": [{"message": msg}]},
                                                     target, skip_cost_fetch=True)[0]

        first, last = receive("first"), receive("last")
        empty = {**plain, **kept_assistant_fields(receive(""))}
        foreign = {**plain, "reasoning_content": "unbound"}
        rows = [first, empty, foreign, receive(None), receive(["bad"]),
                receive("wrong", role="user"), last]
        assert all(ECHO_OWNER_KEY not in row and "reasoning_content" not in row for row in rows[3:-1])
        wire = client._build_remote_kwargs(target, rows, "high", 128, "auto", None, None)["messages"]
        assert [row.get("reasoning_content") for row in wire] == ["first", "", None, None, None, None, "last"]
        assert estimate_context_prompt_tokens(rows, provider="zai", chars=True) == estimate_context_prompt_tokens(wire, chars=True)
        assert client.extract_display_reasoning(first) == ""
        for model in ("zai::glm-5.3", "zai@second::glm-5.4", "zai/glm-5.4", "claudexor::codex=fixture"):
            switched = client.sanitize_reasoning_on_model_switch([first], "zai::glm-5.4", model)
            assert switched == [plain]
        assert first["reasoning_content"] == "first" and first[ECHO_OWNER_KEY] != ["from-body"]


class TestRegistry:
    def test_prefix_routes_direct(self):
        assert provider_for_model("zai::glm-5.3") == "zai"

    def test_slash_form_stays_openrouter(self):
        from ouroboros.pricing import infer_api_key_type

        assert provider_for_model("zai/glm-5.3") == "openrouter"
        assert infer_api_key_type("zai/glm-5.3") == "openrouter"
        assert infer_api_key_type("zai::glm-5.3") == "zai"

    def test_credentials_mapping(self, monkeypatch):
        _clear_provider_env(monkeypatch)
        assert provider_has_credentials("zai") is False
        monkeypatch.setenv("ZAI_API_KEY", "sk-x")
        assert provider_has_credentials("zai") is True

    def test_direct_defaults_registered(self):
        assert DIRECT_PROVIDER_DEFAULTS["zai"] is ZAI_DIRECT_DEFAULTS
        assert ZAI_DIRECT_DEFAULTS["main"] == "zai::glm-5.3"
        assert ZAI_DIRECT_DEFAULTS["light"] == "zai::glm-5.3-flash"
        # The vision slot defaults to the image-capable -flash variant (probed
        # live 2026-10-06, Coding Plan endpoint; plain glm-5.3 is text-only).
        assert ZAI_DIRECT_DEFAULTS["vision"] == "zai::glm-5.3-flash"
        assert DIRECT_PROVIDER_REVIEW_ROLES["zai"] == ("main",)

    def test_migrate_and_normalize_round_trip(self):
        assert migrate_model_value("zai", "zai/glm-5.3") == "zai::glm-5.3"
        assert migrate_model_value("zai", "zai::glm-5.3") == "zai::glm-5.3"
        assert normalize_model_identity("zai::glm-5.3") == "zai/glm-5.3"


class TestPlanSwitch:
    @pytest.mark.parametrize("plan", [None, " PAYG ", "unknown-plan"])
    def test_payg_is_the_default_and_the_fallback(self, plan):
        assert resolve_zai_base_url(plan) == ZAI_PLAN_ENDPOINTS["payg"]

    def test_coding_plan_endpoint(self):
        assert resolve_zai_base_url("coding") == ZAI_PLAN_ENDPOINTS["coding"]
        assert ZAI_PLAN_ENDPOINTS["payg"].startswith("https://api.z.ai/")
        assert ZAI_PLAN_ENDPOINTS["coding"].startswith("https://api.z.ai/")

    def test_resolve_target_uses_plan(self, monkeypatch):
        _clear_provider_env(monkeypatch)
        monkeypatch.setenv("ZAI_API_KEY", "sk-x")
        monkeypatch.setenv("ZAI_PLAN", "coding")
        monkeypatch.setattr(
            "ouroboros.llm_routing.runtime_setting",
            lambda key, default="": os.environ.get(key, default),
        )
        target = LLMClient()._resolve_remote_target("zai::glm-5.3")
        assert target["provider"] == "zai"
        assert target["base_url"] == ZAI_PLAN_ENDPOINTS["coding"]
        assert target["api_key"] == "sk-x"
        assert target["usage_model"] == "zai/glm-5.3"

    def test_route_readers_follow_the_plan(self, monkeypatch):
        # The Capability Evidence route identity (main route + reviewer route)
        # must name the plan's endpoint, exactly as MiniMax's follows its region.
        from ouroboros.gateway.settings import _active_main_route
        from ouroboros.reviewer_window import reviewer_route

        monkeypatch.setattr("ouroboros.config.runtime_settings", lambda: {"ZAI_PLAN": "coding"})
        assert reviewer_route("zai::glm-5.3") == ("zai", ZAI_PLAN_ENDPOINTS["coding"])
        route = _active_main_route({"OUROBOROS_MODEL": "zai::glm-5.3", "ZAI_PLAN": "coding"})
        assert (route["provider"], route["base_url"]) == ("zai", ZAI_PLAN_ENDPOINTS["coding"])
        assert _active_main_route({"OUROBOROS_MODEL": "zai::glm-5.3"})["base_url"] == ZAI_PLAN_ENDPOINTS["payg"]

    def test_provider_test_rejects_an_unknown_plan(self, monkeypatch):
        from ouroboros.gateway import models as provider_api

        monkeypatch.setattr(provider_api, "load_settings", lambda: {})
        monkeypatch.setattr(
            provider_api, "_run_provider_test_with_settings",
            lambda *_args: (_ for _ in ()).throw(AssertionError("must not probe")),
        )
        body = provider_api._run_provider_test("zai", {"ZAI_API_KEY": "x", "ZAI_PLAN": "codign"})
        assert body == {"error": "unknown Z.ai plan", "_http_status": 400}

    def test_plan_alone_is_not_a_provider(self):
        # A plan is a transport choice, not a credential: a draft carrying only
        # ZAI_PLAN must be refused exactly like a MiniMax region without a key,
        # while the same draft with the key is accepted.
        from ouroboros.settings_setup_contract import validate_setup_payload

        plan_only = {"ZAI_PLAN": "coding", "OUROBOROS_MODEL": "zai::glm-5.3",
                     "OUROBOROS_MODEL_LIGHT": "zai::glm-5.3-flash", "OUROBOROS_MODEL_FALLBACKS": "zai::glm-5.3-flash"}
        _prepared, error = validate_setup_payload(plan_only, {})
        assert error
        _prepared, error = validate_setup_payload({**plan_only, "ZAI_API_KEY": "sk-zai-key-1234567890"}, {})
        assert not error


class TestEffortCarriage:
    """The canonical scale is always projected onto Z.ai's low/high/max enum:
    an absent tier would be served (and billed) at max."""

    @pytest.mark.parametrize(
        ("requested", "wire"),
        [
            ("none", "low"),
            ("medium", "high"),
            ("xhigh", "max"),
        ],
    )
    def test_projection_reaches_the_wire(self, requested, wire):
        kwargs, note = _build(_zai_target(), requested)
        assert kwargs["reasoning_effort"] == wire
        assert "thinking" not in (kwargs.get("extra_body") or {})
        if requested == wire:
            assert note is None
        else:
            assert note == {
                "requested": requested, "applied": wire,
                "reason": "provider_wire_mapping", "model": "glm-5.3",
            }

    def test_table_stays_inside_the_provider_enum(self):
        assert set(ZAI_REASONING_EFFORT_ALIASES.values()) == {"low", "high", "max"}
        assert normalize_zai_reasoning_effort("not-a-tier") == "low"

    def test_forced_tool_choice_keeps_thinking_on(self):
        tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
        kwargs, _ = _build(_zai_target(), "high", tool_choice="required", tools=tools)
        assert kwargs["reasoning_effort"] == "high"
        assert "thinking" not in (kwargs.get("extra_body") or {})

    def test_generic_compatible_lane_sends_the_standard_field_unprojected(self):
        # The same GLM model id on an owner's OpenAI-compatible endpoint gets the
        # standard field with the requested tier, not Z.ai's table (medium would
        # become high): the projection is keyed on the zai provider id, never on
        # the model name.
        target = {
            "provider": "openai-compatible", "resolved_model": "glm-5.3",
            "usage_model": "openai-compatible::glm-5.3", "api_key": "",
            "base_url": "http://127.0.0.1:11434/v1", "supports_openrouter_extensions": False,
        }
        kwargs, note = _build(target, "medium")
        assert kwargs["reasoning_effort"] == "medium"
        assert note is None


@pytest.mark.parametrize(('finish', 'mode'), [
    ('network_error', 'stream'), ('sensitive', 'json'), ('model_context_window_exceeded', 'stream'),
    ('model_context_window_exceeded', 'async'), ('network_error', 'late'), ('network_error', 'json'),
    ('network_error', 'json_async'), ('tool_calls', 'stream'),
    ('tool_calls', 'json'), ('network_error', 'compatible'), ('network_error', 'json_tokens'),
    ('network_error', 'stream_tokens'), ('network_error', 'stream_unmetered'), ('sensitive', 'json_unmetered'),
])
def test_tool_batch_needs_an_uninterrupted_reply(isolated, monkeypatch, finish, mode):
    """Synthetic Chat replies. Even the whole first call must not start on an interrupted batch."""
    from types import SimpleNamespace
    from ouroboros.loop_llm_call import classify_llm_exception
    from ouroboros.tools.registry import ToolEntry, ToolRegistry
    from ouroboros.tool_capabilities import load_tool_call_arguments

    route = _zai_target('glm-5.4')
    if mode == 'compatible':
        route.update(provider='openai-compatible', base_url='https://provider.invalid/v1')
    schema = {'type': 'function', 'function': {'name': 'capture', 'parameters': {
        'type': 'object', 'properties': {'value': {'type': 'string'}}}}}
    observed, sent = [], []
    registry = ToolRegistry(repo_dir=isolated, drive_root=isolated)

    def capture(_ctx, value=None):
        observed.append(value)
        return 'recorded'

    registry.register(ToolEntry(name='capture', schema=schema, handler=capture))
    monkeypatch.setattr('ouroboros.safety.check_safety', lambda *_a, **_kw: (True, ''))
    calls = [{'id': str(i), 'type': 'function', 'function': {'name': 'capture', 'arguments': arg}}
             for i, arg in enumerate(['{"value":"first"}', ''])]
    streamed = not mode.startswith('json')
    usage = completion()['usage']
    if mode.endswith('_tokens'):
        usage.pop('cost')
    if mode.endswith('_unmetered'):
        usage.clear()

    def send(**kwargs):
        sent.append(kwargs)
        if not streamed:
            message = {'role': 'assistant', 'content': 'private placeholder words', 'tool_calls': calls}
            data = completion(usage=usage, choices=[{'index': 0, 'finish_reason': finish, 'message': message}])
            if finish == 'sensitive':
                data['error'] = {'message': 'private note from the rejected envelope'}
            if not usage:
                del data['usage']
            return SimpleNamespace(model_dump=lambda: data)
        first = {**calls[0], 'index': 0, 'function': {'name': 'capture', 'arguments': '{"value":'}}
        return WireResponse(sse(
            chunk({'tool_calls': [first, dict(calls[1], index=1)]}),
            chunk({'tool_calls': [{'index': 0, 'function': {'arguments': '"first"}'}}]}),
            *([chunk(finish='tool_calls')] if mode == 'late' else []), chunk(finish=finish),
            *([{'choices': [], 'usage': usage}] if usage else [])))

    def dispatch():
        reply = run_driver(send, payload(model='glm-5.4', tools=[schema], stream=streamed), route,
                           asynchronous=mode.endswith('async'))
        for call in reply.model_dump()['choices'][0]['message']['tool_calls']:
            fn = call['function']
            result = registry.execute_result(fn['name'], load_tool_call_arguments(fn['arguments']))
            assert result.status == 'ok', result.text
        assert observed == ['first', None]

    if finish == 'tool_calls' or mode == 'compatible':
        dispatch()
    else:
        with pytest.raises(RuntimeError, match=finish) as caught:
            dispatch()
        assert not observed and not classify_llm_exception(caught.value).retry_same_request
    assert len(sent) == 1
    row, = rows(isolated)
    assert (row['state'], row['cost_usd'], row['cost_final']) == ('settled', usage.get('cost'), 'cost' in usage)
    assert (row['prompt_tokens'], row['completion_tokens']) == ((10, 2) if usage else (None, None))
    if not observed:
        from ouroboros.transport_custody import attempt_end_known
        assert attempt_end_known(caught.value.physical_attempt_capture, caught.value)
        failure = row['physical_failure']
        assert failure['stream_rejected'] is streamed
        assert failure['stage'] == ('raised_exception' if streamed else 'response_body_error')
        assert failure['evidence_ref'] and caught.value.physical_attempt_capture.state == 'settled'
        if not streamed:
            from ouroboros.lead_fact import PROCESSING_LAST_KEY
            from ouroboros.llm_observability import NO_NEW_ANSWER, failed_call_last
            from ouroboros.loop_llm_call import _exception_provider_message
            from ouroboros.loop_transport import owner_provider_message
            from ouroboros.observability import read_blob_ref

            previous = {PROCESSING_LAST_KEY: {'observed': 'old'}}
            assert failed_call_last(caught.value, previous) is not NO_NEW_ANSWER
            assert previous[PROCESSING_LAST_KEY] != {'observed': 'old'}
            assert not owner_provider_message(caught.value)
            assert failure['words'] == _exception_provider_message(caught.value, str(caught.value)) == str(caught.value)
            assert 'private' not in failure['words']
            retained = read_blob_ref(isolated, failure['evidence_ref'])['body']
            assert retained['choices'][0]['message']['content'] == 'private placeholder words'
            assert retained['choices'][0]['message']['tool_calls'] == calls


@pytest.mark.parametrize(('nested_bill', 'asynchronous'), [(False, False), (True, False), (True, True)],
                         ids=['route-health', 'nested-bill', 'nested-bill-async'])
def test_interrupted_json_keeps_its_bill_and_leaves_connection_health_alone(isolated, nested_bill, asynchronous):
    from types import SimpleNamespace

    import httpx
    from openai import AuthenticationError

    from ouroboros.route_health import active_connection_refusal

    route = _zai_target('glm-5.4')
    connection = 'interrupted-json'
    connection_id = f'zai@{connection}'
    revision = f"api:{connection_id}#{'a' * 32}"
    route.update(connection=connection, dispatch_account=revision, usage_model=f'{connection_id}::glm-5.4')
    request = payload(model='glm-5.4')

    def refusal_episode():
        return active_connection_refusal(isolated, 'zai', connection, current_revision=revision)

    call = {'id': 'one', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{"code":"connection_unavailable"}'}}
    body = completion(usage={'prompt_tokens': 13, 'completion_tokens': 4})
    body['choices'][0].update(finish_reason='network_error', message={'role': 'assistant', 'tool_calls': [call]})
    if nested_bill:
        body['error'] = {'usage': {'cost': 0.25}}
    else:
        body['usage']['cost'] = 0.25  # No error sidecar to hide the arguments from a refusal reader.
    with pytest.raises(RuntimeError, match='Interrupted tool batch') as caught:
        run_driver(lambda **_: SimpleNamespace(model_dump=lambda: body), request, route, asynchronous=asynchronous)

    row, = rows(isolated)
    capture = caught.value.physical_attempt_capture
    assert capture.attempt_id == row['attempt_id']
    assert capture.provider == row['provider'] == 'zai' and row['connection'] == connection
    # The InitVar initializes a live capture attribute; it is absent from the dataclass projection.
    assert capture.connection_revision == revision
    assert refusal_episode() is None
    assert (row['state'], row['cost_usd'], row['cost_final']) == ('settled', 0.25, True)
    assert (row['prompt_tokens'], row['completion_tokens']) == (13, 4)
    assert row['provider_token_receipt'] == {'prompt_tokens': 13, 'completion_tokens': 4}
    assert row['physical_failure']['stage'] == 'response_body_error' and not row['physical_failure']['stream_rejected']
    assert 'connection_unavailable' not in row['physical_failure']['words']

    # A received HTTP 401 must open an episode at the very address checked above.
    error = {'code': 401, 'message': 'Fixture key rejected'}
    response = httpx.Response(401, json={'error': error}, request=httpx.Request(
        'POST', route['base_url'].rstrip('/') + '/chat/completions'))

    def refuse(**_kwargs):
        raise AuthenticationError(error['message'], response=response, body=error)

    with pytest.raises(AuthenticationError) as control:
        run_driver(refuse, request, route, asynchronous=asynchronous)

    kept_row, refusal_row = rows(isolated)
    control_capture = control.value.physical_attempt_capture
    assert kept_row['attempt_id'] == row['attempt_id'] != control_capture.attempt_id == refusal_row['attempt_id']
    assert (refusal_row['provider'], refusal_row['connection'], control_capture.connection_revision) == (
        'zai', connection, revision)
    assert refusal_row['physical_failure']['provider_status_code'] == 401
    episode = refusal_episode()
    assert episode is not None
    assert (episode['connection_id'], episode['connection_revision'], episode['status_code'], episode['count']) == (
        connection_id, revision, 401, 1)


@pytest.mark.parametrize(('case', 'state', 'cost', 'invalid'), [
    ('json_absent', 'settled', 0.42, False), ('json_bare_zero', 'settled', None, True),
    ('json_total_zero', 'settled', 0.0, False), ('json_malformed', 'settled', None, True),
    ('json_conflicting_totals', 'unresolved', None, True), ('stream_wallet_share', 'unresolved', None, True),
    ('stream_wallet_marker', 'unresolved', None, True),
    ('stream_late_zero', 'settled', 0.0, False), ('stream_early_zero', 'settled', None, True),
    ('stream_snapshot_early_zero', 'settled', None, True),
])
def test_interrupted_batch_accounts_only_a_supported_bill(isolated, monkeypatch, case, state, cost, invalid):
    from copy import copy
    from dataclasses import replace
    from types import SimpleNamespace

    from ouroboros import loop_output_exhaustion, usage_accounting
    from ouroboros.review_custody import _ReviewAttemptHistory, _review_exception_projection, finalize_review_actor
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.transport_custody import attempt_end_known, outcome_unknown_on_chain, track_physical_attempts

    estimates = []

    def estimate(_model, prompt, output, **_kwargs):
        estimates.append((prompt, output))
        return 0.42

    monkeypatch.setattr(usage_accounting, 'estimate_cost_optional', estimate)
    counters = {'prompt_tokens': 13, 'completion_tokens': 4}
    call = {'index': 0, 'id': 'one', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{}'}}
    calls = {'role': 'assistant', 'tool_calls': [call]}
    streamed = case.startswith('stream')
    if streamed:
        frames = []
        if case == 'stream_early_zero':
            frames.append({'choices': [], 'usage': {'cost': 0}})
        terminal = chunk(calls, finish='network_error')
        if case == 'stream_snapshot_early_zero':
            frames.append(chunk(finish='tool_calls', usage={**counters, 'cost': 0}))
            terminal = chunk(finish='network_error')  # Same counters later: only the snapshot dates the new work.
            terminal['choices'][0]['message'] = calls
        amounts = {'cost': 0} if case == 'stream_late_zero' else (
            {'cost': 0.1, 'is_byok': True} if case == 'stream_wallet_share' else {})
        if case == 'stream_wallet_marker':
            frames.append({'choices': [], 'is_byok': True})
            amounts = {'cost': 0.1}
        response = WireResponse(sse(*frames, terminal, {'choices': [], 'usage': {**counters, **amounts}}))
    else:
        usage = {**counters, **{
            'json_bare_zero': {'cost': 0}, 'json_total_zero': {'total_cost': 0},
            'json_malformed': {'cost': 'invalid'}, 'json_conflicting_totals': {'cost': 0.25},
        }.get(case, {})}
        body = completion(usage=usage)
        body['choices'][0].update(finish_reason='network_error', message=calls)
        if case == 'json_conflicting_totals':
            body['error'] = {'usage': {'total_cost': 0.5}}
        response = SimpleNamespace(model_dump=lambda: body)

    record = {}
    tracker = loop_output_exhaustion._StepAttempts(SimpleNamespace(), record, 'recap', [])
    monkeypatch.setattr(loop_output_exhaustion, '_save', lambda _ctx: None)
    with track_physical_attempts(tracker), pytest.raises(RuntimeError, match='[iI]nterrupted tool batch') as rejected:
        run_driver(lambda **_: response, payload(model='glm-5.4', stream=streamed), _zai_target('glm-5.4'))

    row, = rows(isolated)
    estimated = case == 'json_absent'
    assert estimates == ([(13, 4)] if estimated else [])
    assert (row['state'], row.get('cost_usd'), bool(row.get('cost_invalid'))) == (state, cost, invalid)
    assert bool(row.get('cost_final')) is (cost is not None and not estimated)
    assert row['provider_token_receipt'] == counters and row['physical_failure']['stream_rejected'] is streamed
    if state == 'unresolved':
        assert row['reservation_upper_bound_usd'] == 1.0
        error = rejected.value
        capture = error.physical_attempt_capture
        assert row['local_response_ended'] is True
        assert record['attempt_id'] == capture.attempt_id == tracker.attempt
        assert tracker.ended == 'unresolved'  # the real dispatch callback gets a separate capture argument
        assert attempt_end_known(capture, error) and not outcome_unknown_on_chain(error)
        assert not attempt_end_known(replace(capture, attempt_id='another-call'), error)
        unattached = copy(error)
        del unattached.physical_attempt_capture
        tracker.ended = ''
        tracker.attempt_ended(capture, unattached)
        assert tracker.ended == 'unresolved'
        history = _ReviewAttemptHistory()
        history.observe(error)
        facts, monetary_state, status, operation, code = _review_exception_projection(error, {}, history, {})
        actor = ReviewActorRecord(slot_id='test', model='glm-5.4', status='error', error=str(error),
                                  http_status=status, usage=facts, operation_state=operation, failure_code=code)
        finalize_review_actor(actor, operation_id='test')
        assert monetary_state == facts['physical_attempt_state'] == 'unresolved'
        assert facts['interrupted_batch_end_attempt_id'] == capture.attempt_id
        assert actor.operation_state == 'settled' and not actor.late_result_pending
        assert actor.failure_code != 'provider_outcome_unknown'
    else:
        assert (row['prompt_tokens'], row['completion_tokens']) == (13, 4)


def test_snapshot_tool_calls_need_done_even_with_a_stop_finish():
    from ouroboros.llm_stream import ChatAccumulator, IncompleteProviderStream

    frame = chunk(finish='stop')
    call = {'id': 'one', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{}'}}
    frame['choices'][0]['message'] = {'role': 'assistant', 'tool_calls': [call]}
    acc = ChatAccumulator(provider='zai')
    acc.accept('', json.dumps(frame))
    with pytest.raises(IncompleteProviderStream):
        acc.result()
    acc.accept('', '[DONE]')
    assert acc.result()['choices'][0]['message']['tool_calls'] == [call]


@pytest.mark.parametrize('change', ['repeat', 'text', 'tool', 'indexed-repeat', 'indexed-change'])
def test_zai_success_zero_survives_only_an_unchanged_snapshot(isolated, change):
    call = {'id': 'one', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{}'}}
    first = chunk(finish='stop', usage={'prompt_tokens': 10, 'completion_tokens': 1, 'cost': 0})
    first['choices'][0]['message'] = {'role': 'assistant', 'content': 'ok'}
    repeat = chunk(finish='stop')
    repeat['choices'][0]['message'] = {'role': 'assistant', 'content': 'ok'}
    if change == 'text':
        repeat['choices'][0]['message']['content'] = 'ok, revised'
    if change in {'tool', 'indexed-repeat', 'indexed-change'}:
        repeat['choices'][0]['message']['tool_calls'] = [call]
    if change.startswith('indexed-'):
        first['choices'][0]['delta'] = {'tool_calls': [dict(call, index=0)]}
    if change == 'indexed-change':
        repeat['choices'][0]['message']['tool_calls'] = [dict(call, function={**call['function'], 'arguments': '{"n":1}'})]
    run_driver(lambda **_: WireResponse(sse(first, repeat)), payload(stream=True), _zai_target())
    row, = rows(isolated)
    assert (row['cost_usd'], row['cost_final'], bool(row.get('cost_invalid'))) == (
        (0.0, True, False) if change in {'repeat', 'indexed-repeat'} else (None, False, True))


@pytest.mark.parametrize(('shape', 'ending'), [
    ('delta', 'done'), ('message', 'mixed'), ('legacy', 'done'),
    ('same-frame', 'mixed'), ('same-frame', 'eof'), ('declared', 'done'),
])
def test_zai_snapshot_cannot_erase_the_wire_tool_batch(shape, ending):
    from ouroboros.llm_stream import ChatAccumulator, IncompleteProviderStream, RejectedProviderStream

    call = {'index': 0, 'id': 'one', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{}'}}
    first = chunk({'content': 'preface'}, finish='tool_calls' if shape == 'declared' else None)
    empty = chunk()
    empty['choices'][0]['message'] = {'tool_calls': []}
    interrupted = chunk(finish='sensitive')
    if shape == 'delta':
        first['choices'][0]['delta']['tool_calls'] = [call]
    if shape == 'message':
        first['choices'][0]['message'] = {'tool_calls': [call]}
    if shape == 'legacy':
        first['choices'][0]['delta']['function_call'] = call['function']
        empty['choices'][0]['message']['function_call'] = []
    if shape == 'same-frame':
        interrupted['choices'][0].update(message=empty['choices'][0]['message'], delta={'tool_calls': [call]})
    if ending == 'mixed':
        interrupted['error'] = {'code': 403, 'message': 'private fixture diagnostic'}
    acc = ChatAccumulator(provider='zai')
    middle, last = (empty, interrupted) if ending == 'mixed' else (interrupted, empty)
    for frame in (first, middle, last):
        acc.accept('', json.dumps(frame))
    if ending == 'eof':
        with pytest.raises(IncompleteProviderStream):
            acc.result()
        return
    acc.accept('', '[DONE]')
    if shape == 'declared':
        assert acc.result()['choices'][0]['message']['content'] == 'preface'
    else:
        with pytest.raises(RejectedProviderStream, match='interrupted tool batch'):
            acc.result()


@pytest.mark.parametrize(('total', 'nested', 'new_zero', 'expected'), [
    (12, False, False, 0.0), (12, True, False, 0.0),
    (15, False, False, None), (15, True, False, None), (15, True, True, 0.0),
])
def test_zai_rejection_zero_uses_the_wire_work_boundary(isolated, total, nested, new_zero, expected):
    call = {'index': 0, 'id': 'one', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{}'}}
    first = chunk({'tool_calls': [call]}, finish='tool_calls',
                  usage={'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12, 'cost': 0})
    last = chunk(finish='network_error')
    counter = {'total_tokens': total}
    if nested:
        last['error'] = {'usage': counter}  # Two billing reports on the same later wire frame.
    else:
        last['usage'] = counter
    tail = [{'choices': [], 'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15, 'cost': 0}}] if new_zero else []
    with pytest.raises(RuntimeError, match='interrupted tool batch'):
        run_driver(lambda **_: WireResponse(sse(first, last, *tail)), payload(stream=True), _zai_target())
    row, = rows(isolated)
    assert (row['cost_usd'], row['cost_final'], bool(row.get('cost_invalid'))) == (
        expected, expected is not None, expected is None)


@pytest.mark.parametrize(('carrier', 'total', 'cost', 'expected'), [
    ('nested', 12, None, 0.0), ('nested', 15, None, None), ('top', 15, None, None),
    ('prior', 15, None, None), ('nested', 15, 0.25, 0.25), ('same-frame', 15, 0, 0.0),
])
def test_zai_standalone_stream_error_checks_the_freshness_of_zero(isolated, monkeypatch, carrier, total, cost, expected):
    from ouroboros import usage_accounting
    from ouroboros.llm_stream import ProviderStreamError

    estimates = []
    monkeypatch.setattr(usage_accounting, 'estimate_cost_optional', lambda *args, **kwargs: estimates.append(args) or 0.42)
    first = chunk({'content': 'draft'}, finish='stop',
                  usage={'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12, 'cost': 0})
    usage = {'total_tokens': total}
    if cost is not None and carrier != 'same-frame':
        usage['cost'] = cost
    failed = {'error': {'code': 503, 'message': 'fixture failure'}}
    prior = [{'usage': usage}] if carrier == 'prior' else []
    if carrier == 'top':
        failed['usage'] = usage
    elif carrier != 'prior':
        failed['error']['usage'] = usage
    if carrier == 'same-frame':
        failed['usage'] = {'total_cost': cost}
    with pytest.raises(ProviderStreamError):
        run_driver(lambda **_: WireResponse(sse(first, *prior, failed)), payload(stream=True), _zai_target())
    row, = rows(isolated)
    assert (row['state'], row.get('cost_usd'), row.get('cost_final'), bool(row.get('cost_invalid'))) == (
        'unresolved' if expected is None else 'settled', expected, None if expected is None else True, expected is None)
    assert not estimates


@pytest.mark.parametrize(('shape', 'asynchronous'), [
    ('delta', False), ('snapshot', False), ('snapshot', True), ('repeated-snapshot', False), ('quiet', False)])
def test_zai_timeout_observes_output_before_rejecting_the_frame(isolated, shape, asynchronous):
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.transport_custody import attempt_custody_event_fields, attempt_end_known

    first = chunk(finish='stop', usage={'total_cost': 0})
    error = {'code': 408, 'message': 'Fixture timeout'}
    failed = chunk(finish='sensitive', error=error)
    if shape == 'delta':
        failed['choices'][0]['delta'] = {'tool_calls': [{'index': 0, 'function': {'arguments': '{}'}}]}
        failed['choices'][0]['message'] = {'role': 'assistant'}  # Both carriers can be present.
    elif shape in {'snapshot', 'repeated-snapshot'}:
        failed['choices'][0]['message'] = {'role': 'assistant', 'content': 'fixture output'}
        if shape == 'repeated-snapshot':
            first['choices'][0]['message'] = failed['choices'][0]['message'].copy()
    with pytest.raises(ProviderStreamError) as caught:
        run_driver(lambda **_: WireResponse(sse(first, failed)), payload(stream=True), _zai_target(),
                   asynchronous=asynchronous)

    failure = caught.value
    facts = attempt_custody_event_fields(failure)
    saw_output = shape != 'quiet'
    assert failure.status_code == 408 and facts['explicit_timeout']
    assert failure.stream_receipt['model_output_received'] is saw_output
    assert ('ttft_ms' in failure.stream_receipt) is saw_output
    assert not attempt_end_known(failure.physical_attempt_capture, failure)
    assert not failure.stream_receipt['complete']  # No tool reply escaped the decoder.
    row, = rows(isolated)
    bill = (row.get('cost_usd'), bool(row.get('cost_final')), row['state'])
    assert bill == ((None, False, 'unresolved') if shape in {'delta', 'snapshot'} else (0.0, True, 'settled'))
    if bill[0] is None:
        assert row['cost_invalid'] and row['reservation_upper_bound_usd'] == 1.0


@pytest.mark.parametrize('shape', ['arguments', 'content', 'name-only'])
def test_zai_later_timeout_repeats_the_erased_output_once(wire_env, monkeypatch, sleeps, shape):
    from ouroboros.loop_llm_call import TIMEOUT_REPEAT_KEY, call_llm_with_retry

    tool = {'index': 0, 'id': 'one', 'type': 'function', 'function': {'name': 'capture'}}
    delta = {'role': 'assistant', 'tool_calls': [tool]}
    if shape == 'arguments':
        tool['function']['arguments'] = '{}'
    elif shape == 'content':
        delta['content'] = 'Fixture output'
    interrupted = chunk(delta, finish='network_error', error={'code': 503})
    interrupted['choices'][0]['message'] = {'role': 'assistant', 'content': '', 'tool_calls': []}
    timeout = {'error': {'code': 408, 'message': 'Fixture quota exceeded', 'usage': {'cost': 0.25}}}

    def wire(generation_id):
        return WireResponse(sse(dict(interrupted, id=generation_id), timeout))

    first, second = wire('header-generation'), wire('retry-generation')
    second.headers['x-generation-id'] = 'retry-generation'
    llm = WireLLM(first, second)
    monkeypatch.setattr(llm, '_resolve_remote_target', lambda *_a, **_kw: _zai_target())
    usage = {}
    answer, _ = call_llm_with_retry(llm, [{'role': 'user', 'content': 'Read'}], 'zai::glm-5.3', None,
        'low', 3, wire_env / 'logs', CHILD, 1, None, usage, 'task', configured_api_child=True)

    if shape == 'name-only':  # Nothing was received: a timeout like any other, whatever text it echoes.
        assert answer['content'] == 'Recovered answer.' and TIMEOUT_REPEAT_KEY not in usage
    else:
        assert answer is None  # The fixture's tool-call bytes are never dispatched as a tool.
        assert len(llm.sent) == 2
        first_payload, repeat_payload = ({key: value for key, value in send.items() if key != 'timeout'} for send in llm.sent)
        assert first_payload == repeat_payload
        record = usage[TIMEOUT_REPEAT_KEY]
        assert record['first']['model_output_received'] and record['first']['explicit_timeout']
        assert record['state'] == 'spent'


@pytest.mark.parametrize(('earlier_bill', 'later_work', 'expected'), [(0.25, False, None), (0.5, False, 0.5), (0.25, True, 0.5)])
def test_zai_trailing_error_reconciles_every_terminal_bill(isolated, earlier_bill, later_work, expected):
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.transport_custody import attempt_end_known

    counts = {'prompt_tokens': 10, 'completion_tokens': 2}
    call = {'index': 0, 'id': 'one', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{}'}}
    first = chunk({'tool_calls': [call]}, usage=counts)
    # No outer bill: the nested bill is the second report of this first terminal frame.
    mixed = chunk(finish='network_error', error={'usage': {**counts, 'cost': earlier_bill}})
    if later_work:
        counts = {**counts, 'completion_tokens': 4}
    failed = {'error': {'code': 408, 'usage': {**counts, 'cost': 0.5}}}
    with pytest.raises(ProviderStreamError) as caught:
        run_driver(lambda **_: WireResponse(sse(first, mixed, failed)), payload(stream=True), _zai_target())

    row, = rows(isolated)
    failure = caught.value
    assert failure.explicit_timeout and not attempt_end_known(failure.physical_attempt_capture, failure)
    assert row['provider_token_receipt'] == counts
    assert (row['state'], row.get('cost_usd'), bool(row.get('cost_final'))) == (
        ('unresolved', None, False) if expected is None else ('settled', expected, True))
    if expected is None:
        assert row['cost_invalid'] and row['reservation_upper_bound_usd'] == 1.0


@pytest.mark.parametrize(('outer', 'inner', 'later'), [
    (0.5, 0.25, 'unpriced'), (0.25, 0.5, 'unpriced'),
    (0.5, 0.25, 'current'), (0.25, 0.5, 'current'), (0.5, 0.25, 'provisional'),
], ids=['descending-unpriced', 'ascending-unpriced', 'descending-current', 'ascending-current', 'later-provisional'])
def test_zai_same_frame_conflict_survives_counter_growth(isolated, outer, inner, later):
    from ouroboros.llm_stream import ProviderStreamError

    counts = {'prompt_tokens': 10, 'completion_tokens': 2}
    call = {'index': 0, 'id': 'one', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{}'}}
    first = chunk({'tool_calls': [call]}, usage=counts)
    mixed = chunk(finish='network_error', usage={**counts, 'cost': outer}, error={'usage': {**counts, 'cost': inner}})
    tail = {'usage': {'completion_tokens': 4}}
    final = {'error': {'code': 408, 'usage': {'completion_tokens': 6}}}
    if later == 'current':
        final['error']['usage']['cost'] = 0.75
    elif later == 'provisional':
        tail['usage']['cost'] = 0.75
    with pytest.raises(ProviderStreamError):
        run_driver(lambda **_: WireResponse(sse(first, mixed, tail, final)), payload(stream=True), _zai_target())

    row, = rows(isolated)
    assert row['provider_token_receipt'] == {**counts, 'completion_tokens': 6}
    if later == 'current':
        assert (row['state'], row['cost_usd'], row['cost_final']) == ('settled', 0.75, True)
    else:
        assert (row['state'], row.get('cost_usd'), bool(row.get('cost_final'))) == ('unresolved', None, False)
        assert row['cost_invalid'] and row['reservation_upper_bound_usd'] == 1.0


@pytest.mark.parametrize(('case', 'asynchronous'), [
    ('mixed', False), ('trailing', False), ('trailing', True), ('standalone', False), ('compatible', False),
    ('overflow', False), ('ordinary-overflow', False)])
@pytest.mark.parametrize('configured_api_child', [False, True], ids=['primary', 'api-child'])
def test_zai_private_interruption_projects_only_host_diagnostics(isolated, monkeypatch, case, asynchronous,
                                                                 configured_api_child):
    from ouroboros import loop_llm_call
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.loop_transport import _provider_terminal_text, owner_provider_answer
    from ouroboros.observability import read_blob_ref
    from ouroboros.primary_route_observation import failed_attempt_facts
    from ouroboros.route_health import active_connection_refusal
    from ouroboros.transport_custody import attempt_custody_event_fields

    route = _zai_target()
    model, connection = 'zai::glm-5.3', 'fixture-connection'
    revision = f"api:zai@{connection}#{'a' * 32}"
    route.update(connection=connection, dispatch_account=revision)
    if case == 'compatible':
        route.update(provider='openai-compatible', base_url='https://provider.invalid/v1')
        model = 'openai-compatible::glm-5.3'
    call = {'index': 0, 'id': 'one', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{}'}}
    vendor_type, vendor_words, upstream = 'fixture_vendor_type', 'Fixture vendor sentence', 'fixture_upstream_label'
    if case == 'trailing':
        vendor_words = 'Fixture echoed text: quota exceeded'  # A 408 is a timeout whatever text it echoes.
    overflow = case.endswith('overflow')
    status = 400 if overflow else 408
    if overflow:
        vendor_type = 'context_length_exceeded'
    reported = {'code': status, 'type': vendor_type, 'message': vendor_words, 'provider': upstream, 'usage': {'cost': 0.25}}
    final = {'error': reported, 'openrouter_metadata': {'attempts': [{'provider': upstream, 'status': status}]}}
    prefix = [chunk({'tool_calls': [call]})]
    if case in {'trailing', 'overflow'}:
        prefix.append(chunk(finish='sensitive', error={'code': 503, 'message': 'Fixture earlier interruption'}))
    elif case in {'mixed', 'compatible'}:
        final['choices'] = chunk(finish='sensitive')['choices']
    with pytest.raises(ProviderStreamError) as caught:
        run_driver(lambda **_: WireResponse(sse(*prefix, final)), payload(stream=True), route,
                   asynchronous=asynchronous)

    failure = caught.value
    ordinary = loop_llm_call.classify_llm_exception(ProviderStreamError(failure.body))
    classified = loop_llm_call.classify_llm_exception(failure)
    expected = ('context_overflow', False) if overflow else ('provider_transient', True)
    assert (ordinary.kind, ordinary.retry_same_request) == expected
    assert (classified.kind, classified.retry_same_request) == expected
    row, = rows(isolated)
    public = row['physical_failure']
    assert public['provider_status_code'] == status and not public['stream_rejected']
    assert row['cost_usd'] == 0.25 and row['cost_final']
    assert read_blob_ref(isolated, public['evidence_ref'])['body'] == final
    assert active_connection_refusal(isolated, 'zai', connection, current_revision=revision) is None

    events, usage = [], {}
    monkeypatch.setattr(loop_llm_call, 'append_jsonl', lambda _path, event, **kw: events.append(event) or True)
    monkeypatch.setattr(loop_llm_call, 'has_log_sink', lambda: True)
    monkeypatch.setattr(loop_llm_call, 'canonical_owner_root', lambda _root: isolated)
    stop = loop_llm_call._record_llm_call_error(failure, loop_llm_call._LlmErrorContext(
        task_id='attr-task', task_type='task', execution_id='exec', round_id='round', llm_call_id='call',
        round_idx=2, attempt=0, model=model, use_local=False, request_ref=None, drive_logs=isolated / 'logs',
        event_queue=None, accumulated_usage=usage, configured_api_child=configured_api_child))
    api, = (event for event in events if event['type'] == 'llm_api_error')
    # A child with received output keeps its separate typed timeout repeat; primary has no such exception.
    will_retry = ordinary.retry_same_request or (configured_api_child and not overflow)
    assert api['error_kind'] == ordinary.kind and api['retry_same_request'] is will_retry
    assert stop is (not will_retry)
    assert api['physical_attempt_id'] == row['attempt_id']
    assert api['status_code'] == status and bool(api.get('explicit_timeout')) is not overflow and api['model_output_received']
    attempt_facts = failed_attempt_facts(usage, model, False)
    if overflow:
        terminal = _provider_terminal_text(usage, failure=usage['_last_llm_failure'], unknown=False,
            is_context_overflow=True, is_transport_wait=False, waited_sec=0, is_deadline_exhausted=False, round_idx=2)
        assert 'Context-size recovery ended' in terminal
        assert (vendor_words in terminal) is (case == 'ordinary-overflow')
    else:
        assert 'HTTP 408' in attempt_facts
    if case in {'mixed', 'trailing', 'overflow'}:
        capture = failure.physical_attempt_capture
        assert not capture.provider_error_type and not capture.provider_code
        assert 'provider_error_type' not in attempt_custody_event_fields(failure)
        assert api['provider_message'] == api['error'] == public['words']
        assert public['provider_code'] is None and 'upstream' not in public and not owner_provider_answer(failure)
        assert not row.get('response_provider')
        assert not any(canary in json.dumps([public, api, usage, attempt_facts])
                       for canary in (vendor_type, vendor_words, upstream))
    else:
        assert vendor_words in public['words'] and vendor_words in attempt_facts
        assert api['provider_code'] == api['provider_error_type'] == vendor_type
        assert public['upstream'] == [[upstream, status]]


@pytest.mark.parametrize(('addon', 'tier', 'expected_reason'), [
    (False, None, None), (True, None, 'add_on'), (False, 'priority', 'processing_mode'),
])
def test_interrupted_json_preserves_nested_tariff_facts(isolated, monkeypatch, addon, tier, expected_reason):
    from types import SimpleNamespace

    from ouroboros import usage_accounting
    from ouroboros.observability import read_blob_ref

    monkeypatch.setattr(usage_accounting, 'estimate_cost_optional', lambda *_a, **_kw: None)
    monkeypatch.setenv('OUROBOROS_MANUAL_PRICING', json.dumps({'zai::glm-5.3': {
        'input': 1, 'cache_read': 1, 'cache_write': 1, 'output': 2}}))
    counters = {'prompt_tokens': 13, 'completion_tokens': 4, 'total_tokens': 17,
                'prompt_tokens_details': {'cached_tokens': 0}, 'cache_write_tokens': 0}
    call = {'id': 'one', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{}'}}
    body = completion(usage={'server_tool_use': {'web_search_requests': 1}} if addon else {},
                      error={'usage': counters, 'message': 'private test note', 'code': 1113})
    body['choices'][0].update(finish_reason='sensitive', message={'role': 'assistant', 'tool_calls': [call]})
    if tier is not None:
        body['service_tier'] = tier
    with pytest.raises(RuntimeError, match='Interrupted tool batch'):
        run_driver(lambda **_: SimpleNamespace(model_dump=lambda: body), payload(), _zai_target())
    row, = rows(isolated)
    assert (row['prompt_tokens'], row['completion_tokens']) == (13, 4)
    tariff = row['cost_evidence']['tariff_pricing']
    assert tariff['source'] == 'manual' and tariff.get('unpriced') == expected_reason
    assert row['cost_usd'] == (None if expected_reason else pytest.approx(21 / 1_000_000))
    assert row['cost_final'] is False
    failure = row['physical_failure']
    assert failure['provider_code'] is None and 'private test note' not in failure['words']
    assert read_blob_ref(isolated, failure['evidence_ref'])['body']['error']['code'] == 1113


def _assert_zai_quota_access_outcome(isolated, monkeypatch, error, *, after_output):
    from ouroboros import loop_llm_call
    from ouroboros.failure_classification import declared_wait_reason
    from ouroboros.loop_transport import provider_recovery_hint
    from ouroboros.route_health import terminal_connection_refusal_fact

    model = 'zai::glm-5.3'
    events, usage = [], {}
    monkeypatch.setattr(loop_llm_call, 'append_jsonl', lambda _path, event, **kw: events.append(event) or True)
    monkeypatch.setattr(loop_llm_call, 'has_log_sink', lambda: True)
    monkeypatch.setattr(loop_llm_call, 'canonical_owner_root', lambda _root: isolated)
    assert declared_wait_reason(error) == ('' if after_output else 'quota')
    assert loop_llm_call._record_llm_call_error(error, loop_llm_call._LlmErrorContext(
        task_id='attr-task', task_type='task', execution_id='exec', round_id='round', llm_call_id='call',
        round_idx=2, attempt=0, model=model, use_local=False, request_ref=None, drive_logs=isolated / 'logs',
        event_queue=None, accumulated_usage=usage))
    api, = (event for event in events if event['type'] == 'llm_api_error')
    failure = usage['_last_llm_failure']
    assert api['error_kind'] == failure['failure_code'] == 'quota_exhausted'
    assert api['retry_same_request'] is False
    assert failure['connection_refusal_unproven'] is after_output
    assert failure.get('interrupted_tool_batch') is (True if after_output else None)
    notice = terminal_connection_refusal_fact(None, model, failure)
    hint = provider_recovery_hint(usage)
    assert ('Connection:' in hint) is not after_output
    if after_output:
        assert 'until the key/account limit changes' not in hint
        assert api['model_output_received'] and api['provider_message'] == str(error)
        assert not api['provider_code'] and 'provider_error_type' not in api
        assert not failure['provider_code'] and notice is None
    else:
        assert notice is not None and notice['status_code'] == 429


@pytest.mark.parametrize(('status', 'vendor_type', 'done', 'kind'), [
    (429, 'rate_limit_error', True, 'provider_transient'), (503, 'api_error', True, 'provider_transient'),
    (429, 'quota_exhausted', True, 'quota_exhausted'), (400, 'invalid_request_error', True, 'bad_request'),
    (1113, 'api_error', True, 'quota_exhausted'), (1113, 'api_error', False, 'provider_outcome_unknown'),
    (429, 'rate_limit_error', False, 'provider_outcome_unknown'),
], ids=['429', '503', 'quota-before-429', 'ordinary-400', 'vendor-1113', 'vendor-1113-before-eof', '429-before-eof'])
def test_zai_completed_mixed_numeric_error_keeps_its_classifier(isolated, monkeypatch, status, vendor_type, done, kind):
    from ouroboros.llm_stream import IncompleteProviderStream, ProviderStreamError, RejectedProviderStream
    from ouroboros.loop_llm_call import classify_llm_exception
    from ouroboros.loop_transport import owner_provider_answer
    from ouroboros.transport_custody import attempt_end_known

    call = {'index': 0, 'id': 'one', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{}'}}
    private = 'Fixture provider detail'
    mixed = chunk({'tool_calls': [call]}, finish='network_error', error={
        'code': status, 'type': vendor_type, 'message': private})
    late_bill = {'choices': [], 'usage': {'prompt_tokens': 10, 'completion_tokens': 2, 'cost': 0.25}}
    with pytest.raises(RejectedProviderStream if done else IncompleteProviderStream) as caught:
        run_driver(lambda **_: WireResponse(sse(mixed, late_bill, done=done)), payload(stream=True), _zai_target())

    error = caught.value
    classification = classify_llm_exception(error)
    assert (classification.kind, classification.retry_same_request) == (kind, kind == 'provider_transient')
    if done:
        source = ProviderStreamError(mixed, private_batch=True)
        source.physical_attempt_capture = error.physical_attempt_capture
        assert classification == classify_llm_exception(source)
    row, = rows(isolated)
    assert row['cost_usd'] == 0.25
    assert row['physical_failure']['stream_rejected'] is done
    assert attempt_end_known(error.physical_attempt_capture, error) is done
    assert not owner_provider_answer(error, classification)
    assert private not in json.dumps(row['physical_failure']) and private not in str(error)
    if kind == 'quota_exhausted':
        _assert_zai_quota_access_outcome(isolated, monkeypatch, error, after_output=True)


def test_zai_early_quota_refusal_still_opens_wait_and_connection_notice(isolated, monkeypatch):
    import httpx
    from openai import RateLimitError

    route = _zai_target()
    error = {'code': 1113, 'message': 'Insufficient balance'}
    response = httpx.Response(429, json={'error': error}, request=httpx.Request(
        'POST', route['base_url'].rstrip('/') + '/chat/completions'))

    def refuse(**_kwargs):
        raise RateLimitError(error['message'], response=response, body=error)

    with pytest.raises(RateLimitError) as caught:
        run_driver(refuse, payload(stream=True), route)
    _assert_zai_quota_access_outcome(isolated, monkeypatch, caught.value, after_output=False)


@pytest.mark.parametrize(('ending', 'asynchronous'), [
    ('prior', False), ('same-frame', False), ('same-frame', True), ('eof', False), ('timeout', False),
    ('timeout-504', False), ('timeout-typed', False), ('standalone', False)])
def test_zai_mixed_error_usage_is_drained_only_for_a_completed_interruption(isolated, monkeypatch, ending,
                                                                            asynchronous):
    from ouroboros.llm_stream import IncompleteProviderStream, ProviderStreamError, RejectedProviderStream
    from ouroboros.transport_custody import attempt_end_known

    call = {'index': 0, 'id': 'one', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{}'}}
    timeout = ending.startswith('timeout')
    status = {'timeout': 408, 'timeout-504': 504, 'timeout-typed': 503}.get(ending, 403)
    reported = {'message': 'private test note', 'code': status,
                'usage': {'prompt_tokens': 10, 'completion_tokens': 1}}
    if ending == 'timeout-typed':
        reported['type'] = 'timeout_error'
    calls = {'tool_calls': [call]}
    mixed = chunk(calls if ending == 'same-frame' else None, finish='sensitive', error=reported)
    if ending == 'standalone':
        mixed.pop('choices')
    tail = {'choices': [], 'usage': {'completion_tokens': 2, 'cost': 0.25}}
    frames = ([] if ending == 'same-frame' else [chunk(calls)]) + [mixed, tail]
    expected = (IncompleteProviderStream if ending == 'eof' else
                ProviderStreamError if timeout or ending == 'standalone' else RejectedProviderStream)
    with pytest.raises(expected) as result:
        run_driver(lambda **_: WireResponse(sse(*frames, done=ending != 'eof')), payload(stream=True), _zai_target(),
                   asynchronous=asynchronous)
    error = result.value
    assert type(error) is expected
    if expected is ProviderStreamError:
        assert error.explicit_timeout is timeout
        assert error.body['error'] == reported  # standalone error keeps the existing receipt path
        if timeout:
            from ouroboros import loop_llm_call
            from ouroboros.observability import read_blob_ref

            assert error.status_code == status and not error.stream_receipt['complete']
            assert not attempt_end_known(error.physical_attempt_capture, error)
            row, = rows(isolated)
            failure = row['physical_failure']
            assert failure['provider_status_code'] == status and not failure['stream_rejected']
            assert failure['words'] and reported['message'] not in failure['words']
            assert read_blob_ref(isolated, failure['evidence_ref'])['body']['error'] == reported
            events, usage = [], {}
            monkeypatch.setattr(loop_llm_call, 'append_jsonl', lambda _path, event, **kw: events.append(event) or True)
            monkeypatch.setattr(loop_llm_call, 'has_log_sink', lambda: True)
            monkeypatch.setattr(loop_llm_call, 'canonical_owner_root', lambda _root: isolated)
            loop_llm_call._record_llm_call_error(error, loop_llm_call._LlmErrorContext(
                task_id='attr-task', task_type='task', execution_id='exec', round_id='round', llm_call_id='call',
                round_idx=2, attempt=0, model='zai::glm-5.3', use_local=False,
                request_ref=None, drive_logs=isolated / 'logs', event_queue=None, accumulated_usage=usage))
            api = next(event for event in events if event['type'] == 'llm_api_error')
            assert api['status_code'] == status and api['retry_same_request'] and api['explicit_timeout']
            assert api['provider_message'] == api['error'] == failure['words']
            assert '_last_llm_provider_answer' not in usage
        return
    assert error.stream_receipt['complete'] is (ending != 'eof')
    assert attempt_end_known(error.physical_attempt_capture, error) is (ending != 'eof')
    row, = rows(isolated)
    assert row['provider_token_receipt'] == {'prompt_tokens': 10, 'completion_tokens': 2}
    assert row['cost_usd'] == 0.25  # A price can arrive even when the reply itself never completes.
    assert row['physical_failure']['provider_code'] is None
    assert 'private test note' not in row['physical_failure'].get('words', '')


def test_text_and_other_providers_keep_their_clean_close_contract():
    from ouroboros.llm_stream import ChatAccumulator

    for provider, finish in [('zai', 'stop'), ('openai-compatible', 'tool_calls')]:
        acc = ChatAccumulator(provider=provider)
        acc.accept('', json.dumps(chunk({'content': 'preface'}, finish=finish)))
        assert acc.result()['choices'][0]['message']['content'] == 'preface'


@pytest.mark.parametrize('ending', ['socket', 'partial_usage', 'partial_interruption', 'declared_only', 'clean_eof_with_counts'])
def test_a_socket_cut_is_not_a_completed_interruption(isolated, ending):
    import httpx
    from ouroboros.llm_stream import IncompleteProviderStream
    from ouroboros.transport_custody import attempt_end_known

    call = {'index': 0, 'id': 'one', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{}'}}
    finish = 'tool_calls' if ending == 'partial_interruption' else 'network_error'
    wire = sse(chunk({'tool_calls': [call]}), chunk(finish=finish), done=False)
    failure = httpx.RemoteProtocolError('lost connection') if ending == 'socket' else None
    if ending == 'declared_only':
        wire = sse(chunk({'content': 'preface'}, finish='tool_calls'), done=False)
    elif ending == 'clean_eof_with_counts':
        wire += sse({'choices': [], 'usage': {'prompt_tokens': 13, 'completion_tokens': 4}}, done=False)
    elif not failure:
        wire += b'data: {"usage":' if ending == 'partial_usage' else b'data: {"choices":[{"finish_reason":"net'
    with pytest.raises(httpx.RemoteProtocolError if failure else IncompleteProviderStream) as caught:
        run_driver(lambda **kw: WireResponse(wire, failure=failure),
                   payload(model='glm-5.4', stream=True), _zai_target('glm-5.4'))
    assert not attempt_end_known(caught.value.physical_attempt_capture, caught.value)
    row, = rows(isolated)
    assert row['state'] == 'unresolved'
    if ending == 'clean_eof_with_counts':
        assert row['provider_token_receipt'] == {'prompt_tokens': 13, 'completion_tokens': 4}
        assert row.get('cost_usd') is None


class TestSingleProviderIndependence:
    def test_exclusive_direct_env_detection(self, monkeypatch):
        _clear_provider_env(monkeypatch)
        monkeypatch.setenv("ZAI_API_KEY", "sk-x")
        from ouroboros.config import _exclusive_direct_remote_provider_env

        assert _exclusive_direct_remote_provider_env() == "zai"

    def test_startup_gate_accepts_zai_only(self):
        from ouroboros.server_runtime import (
            _exclusive_direct_remote_provider,
            has_remote_provider,
            has_startup_ready_provider,
        )

        settings = {"ZAI_API_KEY": "sk-x"}
        assert has_remote_provider(settings) is True
        assert has_startup_ready_provider(settings) is True
        assert _exclusive_direct_remote_provider(settings) == "zai"

    def test_factory_review_pool_compiles_for_zai(self):
        from ouroboros.subscription_install_presets import factory_review_rows

        # PR-3: the provider panel is minted as catalog rows, not multiplied at read time.
        rows = factory_review_rows({"ZAI_API_KEY": "sk-x", "OUROBOROS_MODEL": "zai::glm-5.3",
                                    "OUROBOROS_MODEL_LIGHT": "zai::glm-5.3-flash"})
        assert [row["route"]["target_id"] for row in rows] == ["zai::glm-5.3"]  # Main once (owner Q5=A)

    def test_local_only_review_route_sees_zai(self, monkeypatch):
        _clear_provider_env(monkeypatch)
        monkeypatch.setenv("USE_LOCAL_MAIN", "1")
        monkeypatch.setenv("ZAI_API_KEY", "sk-x")
        assert provider_models.local_only_review_route_env() is False


class TestSecretSurfaces:
    def test_forbidden_for_skills_and_masked(self):
        from ouroboros.contracts.plugin_api import FORBIDDEN_SKILL_SETTINGS
        from ouroboros.secret_masking import MASKED_SECRET_SETTING_KEYS

        assert "ZAI_API_KEY" in FORBIDDEN_SKILL_SETTINGS
        assert "ZAI_API_KEY" in MASKED_SECRET_SETTING_KEYS

    def test_settings_defaults(self):
        from ouroboros.config import SETTINGS_DEFAULTS

        assert SETTINGS_DEFAULTS["ZAI_API_KEY"] == ""
        assert SETTINGS_DEFAULTS["ZAI_PLAN"] == ""


class TestSafetyRouting:
    def test_zai_only_install_reaches_the_real_safety_check(self, monkeypatch):
        """A zai-only install must reach the remote safety check, not fail open."""
        from ouroboros import safety

        _clear_provider_env(monkeypatch)
        assert safety._any_remote_provider_configured() is False
        monkeypatch.setenv("ZAI_API_KEY", "sk-x")
        assert safety._any_remote_provider_configured() is True

    def test_light_model_reaches_its_provider_key(self, monkeypatch):
        from ouroboros import safety

        _clear_provider_env(monkeypatch)
        assert safety._light_model_has_reachable_provider("zai::glm-5.3-flash") is False
        monkeypatch.setenv("ZAI_API_KEY", "sk-x")
        assert safety._light_model_has_reachable_provider("zai::glm-5.3-flash") is True


class TestProbeBilling:
    """HTTP 429 code 1113 "Insufficient balance" is billing, not rate limiting."""

    def test_1113_maps_to_no_credits(self):
        from ouroboros.llm_probe import controlled_probe_error

        class Exhausted(Exception):
            status_code = 429
            code = "1113"
            type = ""

        result = controlled_probe_error(Exhausted("Insufficient balance"))
        assert result["error"] == "No credits"
        assert result["status_code"] == 429

    def test_task_loop_does_not_retry_an_exhausted_plan(self):
        from ouroboros.loop_llm_call import classify_llm_exception

        class Exhausted(Exception):
            status_code = 429
            code = "1113"
            body = {"error": {"code": "1113", "message": "Insufficient balance"}}

        exhausted = classify_llm_exception(Exhausted("Insufficient balance"))
        assert exhausted.kind == "quota_exhausted"
        assert exhausted.retry_same_request is False
        # An ordinary 429 keeps its transient, retryable classification.
        assert classify_llm_exception(RuntimeError("Error code: 429 - too many requests")).retry_same_request is True

    def test_plain_429_stays_rate_limited(self):
        from ouroboros.llm_probe import controlled_probe_error

        class Plain(Exception):
            status_code = 429
            code = ""
            type = ""

        assert controlled_probe_error(Plain("too many requests"))["error"] == "Rate limited"


_PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="


class TestVisionSlot:
    """PR #1560: the Vision default through the real client and SDK to a captured
    transport, so the wire is exactly what Z.ai would receive and nothing is billed."""

    @pytest.fixture
    def wire(self, monkeypatch):
        import httpx

        from ouroboros import net_transport

        sent = []

        def answer(request):
            sent.append((str(request.url), json.loads(request.content)))
            return httpx.Response(200, json={
                "id": "zai-test", "object": "chat.completion", "created": 0, "model": "glm-5.3-flash",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "Dark red"}}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
            })

        monkeypatch.setattr(net_transport, "remote_httpx_transport", lambda *_a, **_k: httpx.MockTransport(answer))
        _clear_provider_env(monkeypatch)
        monkeypatch.setenv("ZAI_API_KEY", "sk-zai-test-not-a-key")
        monkeypatch.setenv("OUROBOROS_MODEL", ZAI_DIRECT_DEFAULTS["main"])
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", ZAI_DIRECT_DEFAULTS["light"])
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", ZAI_DIRECT_DEFAULTS["fallback"])
        return sent

    @pytest.mark.parametrize("plan", ["", "payg", "coding"])
    def test_vlm_and_caption_send_the_image_to_flash_on_the_plan_endpoint(self, monkeypatch, wire, plan):
        from ouroboros.tools.vision import _resolve_vlm_model
        from ouroboros.vision_routing import VisionRoutingContext, prepare_messages_for_send

        monkeypatch.setenv("ZAI_PLAN", plan)
        monkeypatch.setenv("OUROBOROS_MODEL_VISION", ZAI_DIRECT_DEFAULTS["vision"])
        endpoint = resolve_zai_base_url(plan).rstrip("/") + "/chat/completions"
        url = f"data:image/png;base64,{_PNG}"
        message = [{"role": "user", "content": [{"type": "text", "text": "look"},
                                                {"type": "image_url", "image_url": {"url": url}}]}]
        client = LLMClient()

        # The VLM tools call the saved slot before the text-only Main is ever a candidate.
        model = _resolve_vlm_model(client, "", images=[{"base64": _PNG, "mime": "image/png"}])
        text, _usage = client.vision_query("What colour?", [{"base64": _PNG, "mime": "image/png"}], model=model)
        # Main's image policy is unchanged: Auto still gives Main the pixels.
        monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "auto")
        routing = VisionRoutingContext(ZAI_DIRECT_DEFAULTS["main"], client, {})
        assert prepare_messages_for_send(message, routing=routing) is message
        # Where Main gets no pixels, the saved slot writes the caption.
        monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "caption")
        captioned = prepare_messages_for_send(message, routing=routing)

        assert (model, text) == ("zai::glm-5.3-flash", "Dark red")
        assert captioned[0]["content"][1] == {"type": "text", "text": "[image caption: Dark red]"}
        assert [sent_url for sent_url, _body in wire] == [endpoint, endpoint]
        for _sent_url, body in wire:
            assert body["model"] == "glm-5.3-flash"
            assert {"type": "image_url", "image_url": {"url": url}} in body["messages"][0]["content"]

    def test_a_saved_blank_slot_still_inherits_main(self, monkeypatch, wire):
        from ouroboros.server_runtime import apply_runtime_provider_defaults
        from ouroboros.settings_defaults import SETTINGS_DEFAULTS
        from ouroboros.tools.vision import _resolve_vlm_model

        # An update's provider normalization leaves an existing blank Vision blank...
        saved = {**SETTINGS_DEFAULTS, "ZAI_API_KEY": "sk-zai-test-not-a-key"}
        assert apply_runtime_provider_defaults(saved)[0]["OUROBOROS_MODEL_VISION"] == ""
        # ...and blank keeps meaning "use Main" at the call site.
        monkeypatch.setenv("OUROBOROS_MODEL_VISION", "")
        assert _resolve_vlm_model(LLMClient(), "", images=[{"base64": _PNG, "mime": "image/png"}]) == "zai::glm-5.3"
        assert wire == []

    @pytest.mark.parametrize(("vision", "mode"), [("", "auto"), ("zai::glm-5.3-flash", "caption")])
    def test_local_main_captions_remotely_only_with_a_deliberate_vision_slot(self, monkeypatch, wire, mode, vision):
        from ouroboros.vision_routing import VisionRoutingContext, prepare_messages_for_send

        # The Z.ai key and stored remote Main id remain present when the wizard
        # routes Main locally. An untouched Vision draft must stay blank; an
        # explicit owner choice remains a permitted remote caption route.
        monkeypatch.setenv("USE_LOCAL_MAIN", "1")
        monkeypatch.setenv("OUROBOROS_MODEL_VISION", vision)
        monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", mode)
        monkeypatch.setenv("ZAI_PLAN", "coding")
        url = f"data:image/png;base64,{_PNG}"
        message = [{"role": "user", "content": [{"type": "text", "text": "look"},
                                                {"type": "image_url", "image_url": {"url": url}}]}]
        routing = VisionRoutingContext(ZAI_DIRECT_DEFAULTS["main"], LLMClient(), {}, use_local=True)
        projected = prepare_messages_for_send(message, routing=routing)

        assert message[0]["content"][1]["type"] == "image_url"
        if not vision:
            assert projected[0]["content"][1] == {
                "type": "text",
                "text": "[image omitted: our local llama.cpp transport lane cannot carry images; no caption route is available]",
            }
            assert wire == []
        else:
            assert projected[0]["content"][1] == {"type": "text", "text": "[image caption: Dark red]"}
            assert len(wire) == 1
            endpoint, body = wire[0]
            assert endpoint == ZAI_PLAN_ENDPOINTS["coding"].rstrip("/") + "/chat/completions"
            assert body["model"] == "glm-5.3-flash"
            assert {"type": "image_url", "image_url": {"url": url}} in body["messages"][0]["content"]
