"""The generic OpenAI-compatible lane sends prompt-cache hints and learns a server's refusal.

A compatible server uses the hints (OpenRouter or LiteLLM in front of Anthropic, DashScope),
ignores them (vLLM, SGLang, llama.cpp, Ollama) or refuses one with a 4xx that names it.
Unknown is not no: the lane sends the canonical block markers the OpenRouter ``anthropic/``
lane renders (at most four, the owner's TTL stamped by the send-time finalizer) and the
governance ``prompt_cache_key``. Request-wire recovery drops the narrowest named hint inside
the same call and keeps that fact for the exact route profile (endpoint, model, request
shape) for 14 days, and only once the repaired call succeeded.

The refusal bodies are recorded ones: Kimi K3 and GLM 5.2/5.3 behind one OpenAI-wire
gateway (FreePeak/onegw issue 156, probed 2026-09-29), OpenRouter's Claude 3 passthrough
(earendil-works/pi issue 7938, 2026-08-11, index ours); the ``extra_forbidden`` list is the
FastAPI/vLLM validation body, the ``prompt_cache_key`` line Azure OpenAI's unknown-argument
wording. Other direct lanes keep their strip, and policy, auth, quota and overflow
refusals never cost a hint.
"""

from __future__ import annotations

import copy
import json
import re

import httpx
import openai
import pytest

import ouroboros.request_wire_contract as wire
from ouroboros.llm import LLMClient
from ouroboros.llm_attempt import ProviderPolicyRefusal
from ouroboros.request_wire_recovery import (
    plan_wire_retry_from_exception,
    prepare_wire_payload_for_send,
    request_wire_call_scope,
)
from ouroboros.usage_accounting import UsageScope, usage_scope
from tests._ollama import install_http as install_http
from tests._openrouter_wire import chunk, completion, isolated as isolated, rows, sse

KIMI = {"error": {"message": "The parameter cache_control is not supported for the requested model",
                  "type": "invalid_request_error"}}
GLM = {"error": {"message": "Input should be a valid string, field: 'messages[0].content.str', value: "
                            "[{'type': 'text', ..., 'cache_control': ...}]; Extra inputs are not permitted",
                 "type": "invalid_request_error"}}
TTL_FORBIDDEN = {"object": "error", "type": "BadRequestError", "param": None, "code": 400, "message": (
    "[{'type': 'extra_forbidden', 'loc': ('body', 'messages', 0, 'content', 0, 'cache_control', 'ttl'), "
    "'msg': 'Extra inputs are not permitted', 'input': '1h'}]")}
TOOL_MARKER = {"error": {"message": "tools.1.cache_control: Extra inputs are not permitted",
                         "type": "invalid_request_error"}}
PREFIXED_TOOL_MARKER = {"message": "Previous diagnostic: tools.34.cache_control: Extra inputs are not permitted",
                        "code": 400}
PREFIXED_TOOL_TTL = {**PREFIXED_TOOL_MARKER,
                     "message": PREFIXED_TOOL_MARKER["message"].replace("cache_control:", "cache_control.ttl:")}
KEY_UNRECOGNIZED = {"error": {"message": "Unrecognized request argument supplied: prompt_cache_key",
                              "type": "invalid_request_error", "param": None, "code": None}}
# A strict validator refusing the one-part text list a marked tool row became, naming no field of ours.
UNATTRIBUTED = {"object": "error", "type": "BadRequestError", "param": None, "code": 400, "message": (
    "[{'type': 'string_type', 'loc': ('body', 'messages', 5, 'content', 'str'), "
    "'msg': 'Input should be a valid string', 'input': [{'type': 'text', 'text': 'second output'}]}]")}
UNRELATED = {"error": {"message": "Extra inputs are not permitted", "type": "invalid_request_error"}}

TOOLS = [{"type": "function", "function": {"name": name, "description": name,
                                           "parameters": {"type": "object", "properties": {}}}}
         for name in ("zeta_tool", "alpha_tool")]


class _Refusal(RuntimeError):
    """The OpenAI SDK's shape of a provider 4xx: ``status_code`` and the JSON ``body``."""

    def __init__(self, body, status=400):
        super().__init__(f"Error code: {status} - {json.dumps(body)}")
        self.status_code = status
        self.body = copy.deepcopy(body)


class _Response:
    def model_dump(self):
        return {"id": "resp-ok", "choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {}}


@pytest.fixture
def evidence_root(tmp_path, monkeypatch):
    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path)
    monkeypatch.delenv("OUROBOROS_PROMPT_CACHE_TTL", raising=False)  # the shipped 1h tier
    return tmp_path


def _target(provider="openai-compatible", model="kimi-k3"):
    return {"provider": provider, "resolved_model": model, "usage_model": f"{provider}/{model}",
            "base_url": "https://gateway.example/v1", "supports_openrouter_extensions": False,
            "supports_generation_cost": False}


def _transcript(rounds=2):
    """Main's shape: two marked stable system blocks, the task, tool rounds, the rolling seal."""
    from ouroboros.loop import seal_task_transcript

    messages = [
        {"role": "system", "content": [
            {"type": "text", "text": "governance prefix", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "identity and story", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "dynamic tail"},
        ]},
        {"role": "user", "content": "task"},
    ]
    outputs = ["first output", [{"type": "text", "text": "second "}, {"type": "text", "text": "output"}],
               "third output"]
    for index in range(rounds):
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{index}", "type": "function", "function": {"name": "zeta_tool", "arguments": "{}"}}]})
        messages.append({"role": "tool", "tool_call_id": f"call_{index}", "content": copy.deepcopy(outputs[index])})
    seal_task_transcript(messages, min_prefix_tokens=0)
    return messages


def _sealed_on_a_user_row(messages):
    """``messages`` with round facts after the last result, sealed again: the seal on a user row, whose mark the
    person's own server is sent as the gateway is (a tool result's mark is not: it is sent as a string, #4691)."""
    from ouroboros.loop import seal_task_transcript

    messages.append({"role": "user", "content": "round facts"})
    seal_task_transcript(messages, min_prefix_tokens=0)
    return messages


def _payload(target=None, messages=None):
    target = target or _target()
    client = LLMClient(api_key="unused")
    kwargs = client._build_remote_kwargs(copy.deepcopy(target), copy.deepcopy(messages or _transcript()),
                                         "high", 512, "auto", None, copy.deepcopy(TOOLS), skip_capability_fetch=True)
    return kwargs, client._normalize_payload_cache_ttl(target, kwargs)


def _markers(payload):
    return [holder["cache_control"] for holder in LLMClient._payload_cache_breakpoints(payload)]


def _send(tmp_path, label, refuses, refusal, *, target=None, sent=None):
    """One logical call through the production driver; returns (sends, usage)."""
    target = target or _target()
    kwargs = _payload(target)[0]
    sent = [] if sent is None else sent

    def create(**candidate):
        candidate.pop("timeout", None)
        sent.append(copy.deepcopy(candidate))
        if refuses(candidate):
            raise refusal
        return _Response()

    client = LLMClient(api_key="unused")
    with request_wire_call_scope(), usage_scope(UsageScope(drive_root=tmp_path / label, task_id=label)):
        response = client._create_chat_completion_with_retries(create, copy.deepcopy(kwargs), target)
        _msg, usage = client._normalize_remote_response(response.model_dump(), target, skip_cost_fetch=True,
                                                        prompt_cache_ttl="1h")
    return sent, usage


def _learned(root):
    path = root / "state" / wire.REQUEST_WIRE_STATE_FILE
    store = json.loads(path.read_text()) if path.exists() else {"profiles": {}}
    return sorted(field for entry in store["profiles"].values() for record in entry["records"]
                  for field in record["action"].get("fields") or ())


def _has_markers(candidate):
    return "cache_control" in json.dumps(candidate)


# Synthetic HTTP responses shaped after #5269's report, not captures from Google or the reporter's proxy.
GOOGLE_CHAT = "https://generativelanguage.googleapis.com/v1beta/openai/"
TOOL_FIELD = 'Unknown name "cache_control" at \'tools[34]\': Cannot find field.'
GOOGLE_ERROR = {"error": {"code": 400, "status": "INVALID_ARGUMENT",
                          "message": "Invalid JSON payload received. " + TOOL_FIELD}}
GOOGLE_DETAILS = {"@type": "type.googleapis.com/google.rpc.BadRequest", "fieldViolations": [
    {"field": "tools[34]", "description": GOOGLE_ERROR["error"]["message"]},
]}
TOOL_PATH = "tools[34].cache_control"


def _forward(reply, **overrides):
    """A gateway's neutral error carrying the upstream reply whole, as OpenRouter forwards one."""
    return {"error": {"code": 400, "message": "Provider returned error",
                      "metadata": {"raw": json.dumps(reply), "provider_name": "Google"}, **overrides}}


@pytest.fixture
def gateway(install_http, isolated, monkeypatch):
    """The ordinary LLMClient.chat over the OpenAI SDK; the peer answers the first POST with ``refusal``."""
    def setup(base_url="https://gateway.example/v1", *, refusal=None, stream=False, refuse_every=False):
        monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", base_url)
        monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "inert-fixture")
        monkeypatch.delenv("OUROBOROS_PROMPT_CACHE_TTL", raising=False)
        seen = []

        def peer(request):
            if not request.url.path.endswith("/chat/completions"):
                return httpx.Response(404, json={"detail": "Not Found"})
            seen.append((str(request.url), json.loads(request.content)))
            if refusal is not None and (len(seen) == 1 or refuse_every):
                return httpx.Response(400, json=refusal)
            if stream:
                frame = chunk({"role": "assistant", "content": "done"}, "stop", usage=completion()["usage"])
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse(frame))
            return httpx.Response(200, json=completion())

        install_http(peer)
        tools = [{"type": "function", "function": {"name": f"inert_{i:02}", "description": "No operation",
                  "parameters": {"type": "object", "properties": {}}}} for i in range(35)]
        tools[2]["function"]["parameters"]["properties"]["cache_control"] = {"type": "string"}
        messages = _transcript()
        original = copy.deepcopy((tools, messages))
        client = LLMClient()

        def chat():
            result, _ = client.chat(model="openai-compatible::gemini-4-neon", messages=messages, tools=tools,
                                    reasoning_effort="high", max_tokens=512, stream=stream)
            assert (tools, messages) == original
            assert result["content"] == "done"

        return chat, seen

    return setup


def _tool_marks(body):
    return [i for i, tool in enumerate(body["tools"]) if "cache_control" in tool]


@pytest.mark.parametrize("stream", [False, True])
def test_direct_gemini_omits_only_the_tool_envelope_marker(gateway, stream):
    chat, seen = gateway(GOOGLE_CHAT, stream=stream)
    chat()
    [(url, wire)] = seen
    assert url == GOOGLE_CHAT + "chat/completions"
    assert wire.get("stream", False) is stream
    assert len(wire["tools"]) == 35 and not _tool_marks(wire)
    assert wire["tools"][2]["function"]["parameters"]["properties"]["cache_control"] == {"type": "string"}
    assert _markers(wire) == [{"type": "ephemeral", "ttl": "1h"}] * 3
    assert wire["model"] == "gemini-4-neon" and wire["reasoning_effort"] == "high"


@pytest.mark.parametrize("reply", [
    GOOGLE_ERROR, [GOOGLE_ERROR], {"error": {"message": TOOL_FIELD}},
    {"error": {**GOOGLE_ERROR["error"], "details": [GOOGLE_DETAILS]}},
    [{**GOOGLE_ERROR, "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5, "cost": 0.125}}],
    {**_forward(GOOGLE_ERROR), "usage": {"prompt_tokens": 5, "total_tokens": 5, "cost": 0.125,
                                        "cost_details": {"upstream_inference_prompt_cost": 0.125,
                                                         "upstream_inference_completions_cost": 0.0}}},
    _forward(GOOGLE_ERROR), _forward([GOOGLE_ERROR]), _forward(GOOGLE_ERROR, message=GOOGLE_ERROR["error"]["message"]),
], ids=["object", "singleton", "bare-message", "details", "singleton-prompt-billed", "forwarded-prompt-billed",
        "forwarded-object", "forwarded-singleton", "forwarded-same-message"])
@pytest.mark.parametrize("stream", [False, True])
def test_googles_tool_marker_refusal_retries_once_then_reuses_the_successful_shape(gateway, isolated, reply, stream):
    chat, seen = gateway(refusal=reply, stream=stream)
    chat()
    chat()  # same client and endpoint, a new logical call
    first, repaired, later = [body for _, body in seen]
    assert _tool_marks(first) == [34]
    assert first["tools"][34].pop("cache_control") == {"type": "ephemeral", "ttl": "1h"}
    assert repaired == first == later  # message markers, effort and the function's own property stay
    assert len(_markers(repaired)) == 3 and "cache_control" in repaired["tools"][2]["function"]["parameters"]["properties"]
    assert _learned(isolated) == ["tools.cache_control"]
    assert len({row["attempt_id"] for row in rows(isolated)}) == 3


def test_a_refused_repair_teaches_nothing(gateway, isolated):
    chat, seen = gateway(refusal=GOOGLE_ERROR, refuse_every=True)
    with pytest.raises(openai.BadRequestError):
        chat()
    assert [_tool_marks(body) for _, body in seen] == [[34], []]
    assert _learned(isolated) == []


# Not Google's positive refusal: an unclear or contradictory reason, an unmarked index, or started output.
# The base classifier reads none of these, so the first refusal stands exactly as before #5269.
@pytest.mark.parametrize("reply", [
    {"error": {**GOOGLE_ERROR["error"], "message": GOOGLE_ERROR["error"]["message"].replace("[34]", "[2]")}},
    {"error": {"message": TOOL_FIELD.replace("tools[34]", "tools[2].function.parameters.properties")}},
    {"error": {"message": TOOL_FIELD + '\nUnknown name "strict": Cannot find field.'}},
    {"error": {"message": "Previous response: " + TOOL_FIELD}},
    {"error": {**GOOGLE_ERROR["error"], "code": 429, "status": "RESOURCE_EXHAUSTED"}},
    {"error": {**GOOGLE_ERROR["error"], "details": [GOOGLE_DETAILS, {"@type": "type.googleapis.com/google.rpc.QuotaFailure"}]}},
    {"error": {**GOOGLE_ERROR["error"], "details": [{**GOOGLE_DETAILS, "fieldViolations": [
        {"field": "tools[2]", "description": GOOGLE_ERROR["error"]["message"]}]}]}},
    {"error": {**GOOGLE_ERROR["error"], "type": "authentication_error"}},
    _forward(GOOGLE_ERROR, type="authentication_error"),
    _forward(GOOGLE_ERROR, message="Rate limit exceeded"),
    [{**GOOGLE_ERROR, "choices": [{"index": 0, "message": {"role": "assistant", "content": "partial"}}]}],
    [{**GOOGLE_ERROR, "usage": {"completion_tokens": 1}}],
    [{**GOOGLE_ERROR, "usage": {"completion_tokens_details": {"audio_tokens": 2}}}],
    [{**GOOGLE_ERROR, "usage": {"prompt_tokens": 5, "total_tokens": 9}}],
    {**_forward(GOOGLE_ERROR), "usage": {"cost_details": {"upstream_inference_completions_cost": 0.25}}},
    _forward({**GOOGLE_ERROR, "usage": {"cost_details": {"upstream_inference_completions_cost": 0.25}}}),
    {"error": {"message": TOOL_FIELD.replace("[34]", f"[{'9' * 5000}]")}},
    [GOOGLE_ERROR, GOOGLE_ERROR],
], ids=["unmarked-index", "nested-property", "second-field", "cited", "quota-code", "quota-details",
        "details-other-index", "typed-auth", "forwarded-auth", "forwarded-rate-limit", "output-choices",
        "output-tokens", "output-audio", "output-in-total", "output-billed-by-gateway",
        "output-billed-in-forwarded-body", "outsize-tool-index", "two-errors"])
def test_an_unclear_or_started_google_refusal_keeps_the_first_failure(gateway, isolated, reply):
    chat, seen = gateway(refusal=reply, stream=True)
    with pytest.raises(openai.BadRequestError) as error:
        chat()
    assert error.value.response.json() == reply
    assert [_tool_marks(body) for _, body in seen] == [[34]]
    assert _learned(isolated) == []


# Other gateways' dialects keep the base classifier's POSTs exactly (recorded on ab9c3057).
PYDANTIC_TTL_ECHO = {"object": "error", "type": "BadRequestError", "param": None, "code": 400, "message": (
    "[{'type': 'extra_forbidden', 'loc': ('body', 'tools', 34, 'cache_control'), "
    "'msg': 'Extra inputs are not permitted', 'input': {'type': 'ephemeral', 'ttl': '1h'}}]")}


@pytest.mark.parametrize("reply,learned", [
    (PYDANTIC_TTL_ECHO, "cache_control.ttl"),
    ({"error": {"message": "tools.34.cache_control: Extra inputs are not permitted; input: "
                           + json.dumps({"type": "ephemeral", "ttl": "1h"})}}, "cache_control.ttl"),
    ({"error": {"message": "tools.34.cache_control.ttl: Extra inputs are not permitted"}}, "cache_control.ttl"),
    ({"error": {"message": f"litellm.BadRequestError: OpenAIException - Unknown parameter: '{TOOL_PATH}'.",
                "type": "None", "param": None, "code": "400"}}, "tools.cache_control"),
    ({"error": {"message": f"litellm.BadRequestError: Unknown parameter: '{TOOL_PATH}'.",
                "type": "bad_request", "param": None, "code": "400"}}, "tools.cache_control"),
    (PREFIXED_TOOL_MARKER, "tools.cache_control"),
    (PREFIXED_TOOL_TTL, "cache_control.ttl"),
    ({"error": {"param": TOOL_PATH, "message": ""}}, None),
    ({"error": {"param": TOOL_PATH, "message": "Bad request", "code": "invalid_request_error"}}, None),
    ({"error": {"message": "litellm.BadRequestError: VertexAIException - " + json.dumps(GOOGLE_ERROR),
                "type": None, "param": None, "code": "400"}}, None),
], ids=["pydantic-ttl-echo", "json-ttl-echo", "ttl-only", "litellm-none", "litellm-bad-request", "flat-citation",
        "flat-citation-ttl", "param-empty-message", "param-generic-message", "litellm-quoting-google"])
def test_other_gateway_dialects_keep_the_base_posts(gateway, isolated, reply, learned):
    chat, seen = gateway(refusal=reply)
    if learned is None:
        with pytest.raises(openai.BadRequestError):
            chat()
        assert [_tool_marks(body) for _, body in seen] == [[34]] and _learned(isolated) == []
        return
    chat()
    first, repaired = [body for _, body in seen]
    if learned == "tools.cache_control":
        assert first["tools"][34].pop("cache_control") == {"type": "ephemeral", "ttl": "1h"}
    else:  # the ttl goes from every marker, every marker stays
        assert _tool_marks(repaired) == [34] and _markers(repaired) == [{"type": "ephemeral"}] * 4
        for holder in LLMClient._payload_cache_breakpoints(first):
            assert holder["cache_control"].pop("ttl") == "1h"
    assert first == repaired and _learned(isolated) == [learned]


# ---------------------------------------------------------------------------
# What the lane sends
# ---------------------------------------------------------------------------

def test_the_compatible_lane_sends_the_canonical_markers_and_the_governance_key(evidence_root):
    kwargs, ttl = _payload()
    messages = kwargs["messages"]
    ephemeral = {"type": "ephemeral", "ttl": "1h"}
    assert ttl == "1h" and _markers(kwargs) == [ephemeral] * 4  # A', B, the seal, the last schema
    assert [block.get("cache_control") for block in messages[0]["content"]] == [ephemeral, ephemeral, None]
    # Tool rows flatten as before; only the sealed row becomes a one-part list carrying the mark.
    assert messages[3] == {"role": "tool", "tool_call_id": "call_0", "content": "first output"}
    assert messages[5]["content"] == [{"type": "text", "text": "second output", "cache_control": ephemeral}]
    # A sealed transcript keeps user rows in one shape while the mark rolls.
    assert messages[1]["content"] == [{"type": "text", "text": "task"}]
    assert "cache_control" in kwargs["tools"][-1] and "cache_control" not in kwargs["tools"][0]
    assert re.fullmatch(r"ouroboros-[0-9a-f]{32}", kwargs["prompt_cache_key"])


def test_the_finalizer_owns_the_compatible_schema_marker_and_ttl(evidence_root):
    """The builder leaves tools unmarked; the send-time finalizer marks the last schema
    within the cap and stamps the owner's TTL, as on the other normalizing routes."""
    client = LLMClient(api_key="unused")
    review_pack = [{"role": "system", "content": [
        {"type": "text", "text": "stable governance", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
        {"type": "text", "text": "mutable evidence"}]}, {"role": "user", "content": "review this"}]
    kwargs = client._build_remote_kwargs(_target(), review_pack, "high", 512, "auto", None,
                                         copy.deepcopy(TOOLS), skip_capability_fetch=True)
    assert all("cache_control" not in tool for tool in kwargs["tools"])
    assert client._normalize_payload_cache_ttl(_target(), kwargs) == "1h"
    assert kwargs["tools"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "cache_control" not in kwargs["tools"][0]
    assert [block.get("cache_control") for block in kwargs["messages"][0]["content"]] == [
        {"type": "ephemeral", "ttl": "1h"}, None]
    assert kwargs["messages"][1]["content"] == "review this"  # an unsealed prompt keeps its shape


@pytest.mark.parametrize("setting,expected,report", [
    ("5m", {"type": "ephemeral", "ttl": "5m"}, "5m"),
    ("default", {"type": "ephemeral"}, "default"),
])
def test_the_owner_ttl_reaches_every_compatible_marker(evidence_root, monkeypatch, setting, expected, report):
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", setting)
    kwargs, ttl = _payload()
    assert ttl == report and _markers(kwargs) == [expected] * 4


def test_never_more_than_four_markers_and_no_schema_marker_without_a_slot(evidence_root):
    messages = _transcript()
    messages[0]["content"] = [{"type": "text", "text": f"block {index}", "cache_control": {"type": "ephemeral"}}
                              for index in range(4)]
    kwargs, _ttl = _payload(messages=messages)
    assert len(_markers(kwargs)) == 4
    assert all("cache_control" not in tool for tool in kwargs["tools"])
    assert "cache_control" not in json.dumps(kwargs["messages"][5])  # the cap keeps the earliest four


@pytest.mark.parametrize("marked", [2, 3])
def test_the_persons_own_server_marks_a_schema_where_its_system_blocks_left_room(evidence_root, marked):
    """The person's own server is sent the leading system message as one string, which carries none of its blocks'
    marks (``llm_openai_compatible.project_route_system``); the finalizer still counts them, so the last schema is
    marked exactly where the same request sent as blocks marks it: with two marked blocks and the seal, yes; with
    three, no (a server that refuses a schema mark answered that send before the join; Astra, sys-r1). The sealed tool
    result goes to that server as a string (#4691), its mark counted the same way (``tool_cache_marks``)."""
    client = LLMClient(api_key="unused")
    messages = _transcript()
    if marked == 3:
        messages[0]["content"][2]["cache_control"] = {"type": "ephemeral"}
    decided = []
    for base_url in ("https://gateway.example/v1", "http://127.0.0.1:8080/v1"):
        target = {**_target(), "base_url": base_url}
        kwargs = client._build_remote_kwargs(target, copy.deepcopy(messages), "high", 512, "auto", None,
                                             copy.deepcopy(TOOLS), skip_capability_fetch=True)
        client._normalize_payload_cache_ttl(target, kwargs)
        decided.append((type(kwargs["messages"][0]["content"]).__name__, "cache_control" in kwargs["tools"][-1],
                        type(kwargs["messages"][-1]["content"]).__name__))
    assert decided == [("list", marked == 2, "list"), ("str", marked == 2, "str")]


def test_the_persons_own_server_keeps_its_system_blocks_slots_under_the_cap(evidence_root):
    """Joined into one string, the system blocks' marks still hold their slots under the four-mark cap
    (``wire_layout["system_cache_marks"]``): with four marked blocks the seal's mark, a fifth, is dropped and disclosed
    before the owner's TTL is stamped, as where the blocks go as a list, and with three it stays. A kept fifth took that
    ``ttl`` to a server that refuses the field, on the one send ``single_physical_send`` allows (Astra, sys-r2). The
    seal is on a user row, whose mark both shapes send."""
    client, seen = LLMClient(api_key="unused"), []
    for marked in (3, 4):
        messages = _sealed_on_a_user_row(_transcript())
        messages[0]["content"] = [{"type": "text", "text": f"block {index}", "cache_control": {"type": "ephemeral"}}
                                  for index in range(marked)]
        for base_url in ("https://gateway.example/v1", "http://127.0.0.1:8080/v1"):
            target = {**_target(), "base_url": base_url}
            kwargs = client._build_remote_kwargs(target, copy.deepcopy(messages), "high", 512, "auto", None,
                                                 copy.deepcopy(TOOLS), skip_capability_fetch=True)
            client._normalize_payload_cache_ttl(target, kwargs)
            shape, note = type(kwargs["messages"][0]["content"]).__name__, client._cache_breakpoint_tls.pending or {}
            seen.append((shape, _markers({"messages": kwargs["messages"][1:]}), note.get("dropped")))
    sealed = [{"type": "ephemeral", "ttl": "1h"}]
    assert seen == [("list", sealed, None), ("str", sealed, None), ("list", [], 1), ("str", [], 1)], seen


def test_the_persons_own_server_keeps_the_hour_a_joined_system_mark_asked_for(evidence_root, monkeypatch):
    """Joined into one string, a system block's explicit ``ttl="1h"`` leaves the wire with its mark and still sets the
    hour where it would have from its slot: with the owner's ``default`` the schema and the seal carry 1h in both
    shapes and the send reports 1h; with ``5m`` the owner's tier is stamped in both (Astra, sys-r3). The seal is on a
    user row, whose mark both shapes send."""
    client, seen = LLMClient(api_key="unused"), []
    messages = _sealed_on_a_user_row(_transcript())
    messages[0]["content"] = [{"type": "text", "text": "policy", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                              {"type": "text", "text": "other"}]
    for setting in ("default", "5m"):
        monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", setting)
        for base_url in ("https://gateway.example/v1", "http://127.0.0.1:8080/v1"):
            target = {**_target(), "base_url": base_url}
            kwargs = client._build_remote_kwargs(target, copy.deepcopy(messages), "high", 512, "auto", None,
                                                 copy.deepcopy(TOOLS), skip_capability_fetch=True)
            ttl = client._normalize_payload_cache_ttl(target, kwargs)
            rest = _markers({"tools": kwargs["tools"], "messages": kwargs["messages"][1:]})
            seen.append((type(kwargs["messages"][0]["content"]).__name__, [mark.get("ttl") for mark in rest], ttl))
    assert seen == [("list", ["1h", "1h"], "1h"), ("str", ["1h", "1h"], "1h"),
                    ("list", ["5m", "5m"], "5m"), ("str", ["5m", "5m"], "5m")], seen


def _normalized(messages, base_url):
    """``(payload, reported ttl)`` of ``messages`` built for ``base_url`` and finalized at send time."""
    client, target = LLMClient(api_key="unused"), {**_target(), "base_url": base_url}
    kwargs = client._build_remote_kwargs(target, copy.deepcopy(messages), "high", 64, "auto", None,
                                         copy.deepcopy(TOOLS), skip_capability_fetch=True)
    return kwargs, client._normalize_payload_cache_ttl(target, kwargs)


_MARK, _CALL = {"type": "ephemeral"}, {"id": "c1", "type": "function", "function": {"name": "zeta_tool", "arguments": "{}"}}
_SYSTEM3 = {"role": "system", "content": [{"type": "text", "text": f"block {index}", "cache_control": dict(_MARK)}
                                          for index in range(3)]}


@pytest.mark.parametrize("base_url", ["https://gateway.example/v1", "http://127.0.0.1:18080/v1"],
                         ids=["public", "own server"])
@pytest.mark.parametrize("case", ["four marked parts before an hour-marked result",
                                  "three system marks, a marked part, a marked result",
                                  "three system marks, an hour-marked result, a marked tail"])
def test_a_tool_results_gone_mark_keeps_its_own_slot_after_the_marks_the_wire_carries(evidence_root, monkeypatch,
                                                                                      case, base_url):
    """The person's own server is sent tool results as strings (#4691), so their marks leave the wire; each keeps its
    slot after the marks the send copy carries before it, a marked text part of a user row included, as the list form
    put it: four marked parts stay as they were (the target, 06e99c41); a marked part keeps its mark under the cap
    beside three joined system marks; and the reported hour is the wire's own, never the gone mark's stand-in
    (Astra M4, Neon R2-5 C1 and C2)."""
    from ouroboros.llm_attempt import _applied_payload_cache_ttl

    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "default")
    hour = {**_MARK, "ttl": "1h"}
    turn = [{"role": "assistant", "content": "", "tool_calls": [_CALL]}]
    messages = {
        "four marked parts before an hour-marked result": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": [{"type": "text", "text": f"part {i}", "cache_control": dict(_MARK)}
                                         for i in range(4)]},
            *turn, {"role": "tool", "tool_call_id": "c1", "content": "42", "cache_control": hour}],
        "three system marks, a marked part, a marked result": [
            _SYSTEM3, {"role": "user", "content": [{"type": "text", "text": "inline", "cache_control": dict(_MARK)}]},
            *turn, {"role": "tool", "tool_call_id": "c1", "content": "42", "cache_control": dict(_MARK)}],
        "three system marks, an hour-marked result, a marked tail": [
            _SYSTEM3, {"role": "user", "content": "u1"}, *turn,
            {"role": "tool", "tool_call_id": "c1", "content": "42", "cache_control": hour},
            {"role": "user", "content": "tail", "cache_control": dict(_MARK)}],
    }[case]
    kwargs, ttl = _normalized(messages, base_url)
    own = base_url.startswith("http://127")
    assert ttl == _applied_payload_cache_ttl(kwargs)
    if case.startswith("four"):
        assert [part.get("cache_control") for part in kwargs["messages"][1]["content"]] == [_MARK] * 4
    elif case.endswith("a marked result"):
        user = next(row for row in kwargs["messages"] if row["role"] == "user")
        assert user["content"][0].get("cache_control") == _MARK
    else:
        assert ttl == (None if own else "1h")


@pytest.mark.parametrize("base_url", ["https://gateway.example/v1", "http://127.0.0.1:18080/v1"],
                         ids=["public", "own server"])
@pytest.mark.parametrize("case", ["three marked parts", "a row mark over a marked last part", "a marked photo-only row"])
def test_a_gone_tool_mark_counts_the_marks_the_send_copy_renders_before_it(evidence_root, monkeypatch, case, base_url):
    """Three marked user parts, a tool result marked for an hour, a marked tail: the parts keep the hour and the
    tail stays unmarked, as on the target, also when the user row's own mark lands on its already marked last part
    (one mark, not two) or a photo-only row's mark has no text to land on (none): the gone mark's slot counts the
    marks of the converted rows before it (Astra, r3 A4, ``edge-head-final.log:14``, ``edge-base-final.log:14``)."""
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "default")
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}}
    rows = [{"role": "system", "content": "policy"},
            {"role": "user", "content": [{"type": "text", "text": f"p{i}", "cache_control": dict(_MARK)} for i in range(3)]}]
    if case == "a row mark over a marked last part":
        rows[-1]["cache_control"] = dict(_MARK)
    elif case == "a marked photo-only row":
        rows.append({"role": "user", "content": [image], "cache_control": dict(_MARK)})
    rows += [{"role": "assistant", "content": "", "tool_calls": [_CALL]},
             {"role": "tool", "tool_call_id": "c1", "content": "42", "cache_control": {**_MARK, "ttl": "1h"}},
             {"role": "user", "content": "later", "cache_control": dict(_MARK)}]
    kwargs, ttl = _normalized(rows, base_url)
    marks = [part.get("cache_control") for row in kwargs["messages"] if row["role"] == "user"
             for part in row["content"] if isinstance(part, dict) and part.get("type") == "text"]
    assert ttl == "1h" and marks == [{**_MARK, "ttl": "1h"}] * 3 + [None], (ttl, marks)


def test_the_persons_own_server_keeps_the_first_blocks_key_across_review_rounds(evidence_root):
    """The person's own server is sent the system message as one string, and the affinity key still names its first
    block (``_prompt_cache_identity``, the block read back by its recorded range): two rounds of one review, whose
    tails differ, share the key, the key the same request has where the blocks go as a list (Astra, Opus; sys-r1)."""
    from ouroboros.tools.review_multi_model import triad_api_messages

    client, prefix, sent = LLMClient(api_key="unused"), "Stable checklist.\n", []
    for base_url in ("http://127.0.0.1:8080/v1", "https://gateway.example/v1"):
        for tail in ("round 1", "round 2"):
            rows, _bible = triad_api_messages(prefix + tail, len(prefix), "same task", layer="core")
            kwargs = client._build_remote_kwargs({**_target(), "base_url": base_url}, rows, "high", 64, "auto", None,
                                                 None, skip_capability_fetch=True)
            sent.append((type(kwargs["messages"][0]["content"]).__name__, kwargs["prompt_cache_key"]))
    assert [shape for shape, _key in sent] == ["str", "str", "list", "list"]
    assert len({key for _shape, key in sent}) == 1


def test_the_next_round_extends_the_previous_prefix(evidence_root):
    """Rows before the previous boundary stay byte-identical; that row keeps its text and
    loses only the moved mark, as on the OpenRouter ``anthropic/`` lane."""
    before, _ = _payload(messages=_transcript(rounds=2))
    after, _ = _payload(messages=_transcript(rounds=3))
    boundary = 5
    assert after["messages"][:boundary] == before["messages"][:boundary]
    assert before["messages"][boundary]["content"][0]["text"] == after["messages"][boundary]["content"] == "second output"
    assert "cache_control" in json.dumps(after["messages"][-1])
    assert after["prompt_cache_key"] == before["prompt_cache_key"]


@pytest.mark.parametrize("provider", ["openai", "deepseek", "cloudru"])
def test_the_other_direct_lanes_keep_their_strip(evidence_root, provider):
    target = _target(provider, "some-model")
    kwargs, ttl = _payload(target)
    assert ttl is None and _markers(kwargs) == [] and not _has_markers(kwargs)
    assert all(isinstance(m["content"], str) for m in kwargs["messages"] if m["role"] == "tool")
    assert kwargs["messages"][1]["content"] == "task"
    assert ("prompt_cache_key" in kwargs) is (provider == "openai")


def test_the_local_projection_keeps_its_strip():
    copied = LLMClient._copy_messages_with_cache_policy(
        _transcript(), allow_message_cache_control=False, flatten_tool_content_blocks=True)
    assert not _has_markers(copied) and copied[1]["content"] == "task"
    assert [m["content"] for m in copied if m["role"] == "tool"] == ["first output", "second output"]


# ---------------------------------------------------------------------------
# A recorded refusal is repaired in the same call and learned for that route
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("body", [KIMI, GLM], ids=["kimi-k3", "glm"])
def test_a_named_cache_control_refusal_drops_every_marker_and_is_learned(evidence_root, tmp_path, body):
    sent, usage = _send(tmp_path, "named", _has_markers, _Refusal(body))
    assert len(sent) == 2 and _has_markers(sent[0]) and not _has_markers(sent[1])
    # The marker-free wire is the lane's former shape: tool and user rows are plain strings.
    assert sent[1]["messages"][5]["content"] == "second output" and sent[1]["messages"][1]["content"] == "task"
    assert sent[1]["prompt_cache_key"] == sent[0]["prompt_cache_key"]
    assert '"cache_control"' in json.dumps(usage["request_wire"]["applied_actions"])
    assert "prompt_cache_ttl" not in usage  # the terminal candidate carried no marker
    assert _learned(evidence_root) == ["cache_control"]


def test_a_refused_ttl_drops_only_the_ttl(evidence_root, tmp_path):
    sent, usage = _send(tmp_path, "ttl", lambda candidate: '"ttl"' in json.dumps(candidate), _Refusal(TTL_FORBIDDEN))
    assert len(sent) == 2 and _markers(sent[1]) == [{"type": "ephemeral"}] * 4
    assert usage["prompt_cache_ttl"] == "default"  # what the repaired candidate carried, not the 1h asked for
    assert _learned(evidence_root) == ["cache_control.ttl"]


def test_a_refused_tool_marker_drops_only_the_tool_marker(evidence_root, tmp_path):
    sent, _usage = _send(tmp_path, "tools", lambda c: any("cache_control" in tool for tool in c.get("tools") or []),
                         _Refusal(TOOL_MARKER))
    assert len(sent) == 2 and all("cache_control" not in tool for tool in sent[1]["tools"])
    assert len(_markers(sent[1])) == 3  # the message markers stay
    assert _learned(evidence_root) == ["tools.cache_control"]


@pytest.mark.parametrize("refusal", [TOOL_MARKER, PREFIXED_TOOL_MARKER, PREFIXED_TOOL_TTL],
                         ids=["leading", "prefixed-marker", "prefixed-ttl"])
def test_a_tool_marker_refusal_with_only_message_markers_does_not_retry(evidence_root, refusal):
    kwargs, _ttl = _payload()
    for tool in kwargs["tools"]:
        tool.pop("cache_control", None)
    assert not _tool_marks(kwargs) and len(_markers(kwargs)) == 3
    with request_wire_call_scope():
        prepare_wire_payload_for_send(_target(), kwargs, api_surface="chat.completions")
        assert plan_wire_retry_from_exception(_Refusal(refusal)) is None


def test_an_unrecognized_prompt_cache_key_drops_only_the_key(evidence_root, tmp_path):
    sent, _usage = _send(tmp_path, "key", lambda c: "prompt_cache_key" in c, _Refusal(KEY_UNRECOGNIZED))
    assert len(sent) == 2 and "prompt_cache_key" not in sent[1] and len(_markers(sent[1])) == 4
    assert _learned(evidence_root) == ["prompt_cache_key"]


def test_a_field_less_validation_refusal_gets_one_marker_free_retry(evidence_root, tmp_path):
    def refuses(candidate):
        return any(m["role"] == "tool" and isinstance(m["content"], list) for m in candidate["messages"])

    sent, _usage = _send(tmp_path, "unattributed", refuses, _Refusal(UNATTRIBUTED))
    assert len(sent) == 2 and not _has_markers(sent[1]) and not refuses(sent[1])
    assert _learned(evidence_root) == ["cache_control"]


def test_an_unrelated_refusal_costs_one_marker_free_retry_and_teaches_nothing(evidence_root, tmp_path):
    sent = []
    with pytest.raises(_Refusal):
        _send(tmp_path, "unrelated", lambda _candidate: True, _Refusal(UNRELATED), sent=sent)
    assert len(sent) == 2 and _has_markers(sent[0]) and not _has_markers(sent[1])
    assert _learned(evidence_root) == []  # the provider's own error stands


# ---------------------------------------------------------------------------
# The learned fact's scope and lifetime
# ---------------------------------------------------------------------------

def _accepted(_candidate):
    return False  # a server that answers everything


def test_a_learned_refusal_scopes_to_its_route_and_expires(evidence_root, tmp_path):
    _send(tmp_path, "learn", _has_markers, _Refusal(KIMI))
    accepted = _accepted
    sent, _usage = _send(tmp_path, "same-route", accepted, None)
    assert len(sent) == 1 and not _has_markers(sent[0])  # no refusal paid twice
    other = _target(model="kimi-k2.7")
    sent, _usage = _send(tmp_path, "other-model", accepted, None, target=other)
    assert _has_markers(sent[0])  # the same gateway's other model is judged on its own
    path = evidence_root / "state" / wire.REQUEST_WIRE_STATE_FILE
    store = json.loads(path.read_text())
    for entry in store["profiles"].values():
        for record in entry["records"]:
            record["observed_at"] = "2026-01-01T00:00:00+00:00"
    path.write_text(json.dumps(store))
    sent, _usage = _send(tmp_path, "expired", accepted, None)
    assert _has_markers(sent[0])  # after 14 days the hints return


# ---------------------------------------------------------------------------
# Refusals of another class never cost a hint
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status,body", [
    (401, {"error": {"message": "cache_control: Extra inputs are not permitted"}}),
    (402, {"error": {"message": "cache_control: Extra inputs are not permitted"}}),
    (400, {"error": {"code": "content_policy_violation", "message": "cache_control is not supported"}}),
], ids=["401", "402", "policy"])
def test_auth_quota_overflow_and_policy_refusals_never_strip_hints(evidence_root, status, body):
    kwargs, _ttl = _payload()
    with request_wire_call_scope():
        prepare_wire_payload_for_send(_target(), kwargs, api_surface="chat.completions")
        assert plan_wire_retry_from_exception(_Refusal(body, status)) is None
    with request_wire_call_scope():  # the same words on an ordinary 400 do repair: the guard is not vacuous
        prepare_wire_payload_for_send(_target(), kwargs, api_surface="chat.completions")
        repaired = plan_wire_retry_from_exception(_Refusal({"error": {"message": body["error"]["message"]}}))
    assert repaired is not None and not _has_markers(repaired)


def test_a_typed_policy_refusal_is_never_resent_without_hints(evidence_root, tmp_path):
    sent = []
    with pytest.raises(ProviderPolicyRefusal):
        _send(tmp_path, "policy", lambda _candidate: True, ProviderPolicyRefusal("connection not permitted"), sent=sent)
    assert len(sent) == 1 and _has_markers(sent[0]) and _learned(evidence_root) == []


def test_a_compatible_servers_cache_counters_reach_usage_and_the_ledger():
    from ouroboros._usage_response import usage_from_response

    body = {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {
        "prompt_tokens": 100, "completion_tokens": 5,
        "prompt_tokens_details": {"cached_tokens": 80, "cache_write_tokens": 10}}}
    _msg, usage = LLMClient(api_key="unused")._normalize_remote_response(
        copy.deepcopy(body), _target(), skip_cost_fetch=True)
    assert (usage["cached_tokens"], usage["cache_write_tokens"]) == (80, 10)
    normalized, _cost, _final = usage_from_response(body)
    assert (normalized["cached_tokens"], normalized["cache_write_tokens"]) == (80, 10)


def test_settings_names_a_learned_refusal_on_its_endpoint_until_it_expires(evidence_root, tmp_path):
    from ouroboros.provider_connections import connections_meta

    base = "https://gateway.example/v1"
    assert wire.endpoint_cache_hint_refusal("openai-compatible", base) == ""
    _send(tmp_path, "learn", _has_markers, _Refusal(KIMI))
    learned = wire.endpoint_cache_hint_refusal("openai-compatible", base)
    assert learned
    assert wire.endpoint_cache_hint_refusal("openai-compatible", "https://GATEWAY.example/v1/") == learned
    assert wire.endpoint_cache_hint_refusal("openai-compatible", "https://other.example/v1") == ""
    assert wire.endpoint_cache_hint_refusal("openai", base) == ""
    rows = [{"kind": "openai-compatible", "name": "gateway", "base_url": base, "api_key": "fixture-key"},
            {"kind": "openai-compatible", "name": "local", "base_url": "http://127.0.0.1:8000/v1"}]
    settings = {"OUROBOROS_CONNECTIONS": rows, "OPENAI_COMPATIBLE_BASE_URL": base}
    meta = {entry["id"]: entry for entry in connections_meta(settings, settings)}
    assert meta["openai-compatible@gateway"]["cache_hints"] == {"refused": True, "learned_at": learned}
    assert meta["openai-compatible"]["cache_hints"] == {"refused": True, "learned_at": learned}  # same server
    assert "cache_hints" not in meta["openai-compatible@local"]
    path = evidence_root / "state" / wire.REQUEST_WIRE_STATE_FILE
    store = json.loads(path.read_text())
    records = [record for entry in store["profiles"].values() for record in entry["records"]]
    for record in records:
        record["observed_at"] = "2026-01-01T00:00:00+00:00"
    path.write_text(json.dumps(store))
    assert wire.endpoint_cache_hint_refusal("openai-compatible", base) == ""  # 14 days later it is forgotten
    records[0].update(observed_at=learned, action={"kind": "drop_field", "fields": ["temperature"],
                                                    "reason_code": "provider_unsupported_field"})
    path.write_text(json.dumps(store))
    assert wire.endpoint_cache_hint_refusal("openai-compatible", base) == ""  # another field taught nothing about hints


# ---------------------------------------------------------------------------
# messages.reasoning_content recovery on openai-compatible (D5a–D5d, D6-B)
# ---------------------------------------------------------------------------

REASONING_EXTRA = {"error": {"message": "messages.1.reasoning_content: Extra inputs are not permitted",
                             "type": "invalid_request_error"}}
PYDANTIC_REASONING_422 = {
    "detail": [{
        "type": "extra_forbidden",
        "loc": ["body", "messages", 2, "reasoning_content"],
        "msg": "Extra inputs are not permitted",
        "input": "reasoning high effort cache thought prose",
    }]
}


def _transcript_with_reasoning(*, sealed=True, empty_reasoning=False):
    messages = _transcript(rounds=1) if sealed else [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_0", "type": "function", "function": {"name": "zeta_tool", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_0", "content": "first output"},
    ]
    messages[2]["reasoning_content"] = "" if empty_reasoning else "step-by-step thought"
    return messages


def _has_reasoning_content(candidate):
    return any(isinstance(m, dict) and "reasoning_content" in m for m in candidate.get("messages") or [])


@pytest.mark.parametrize(("body", "status"), [
    (REASONING_EXTRA, 400),
    (PYDANTIC_REASONING_422, 422),
], ids=["openai-400", "pydantic-422-echoed-prose"])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_named_reasoning_content_refusal_drops_only_reasoning_content_learns_and_never_notes_omission(
    evidence_root, tmp_path, body, status, asynchronous,
):
    import asyncio
    from ouroboros.reasoning_artifacts import note_replay_omission, pop_replay_omission

    target = _target()
    messages = _transcript_with_reasoning(sealed=True)
    kwargs, _ = _payload(target, messages)
    sent = []

    def create(**candidate):
        candidate.pop("timeout", None)
        sent.append(copy.deepcopy(candidate))
        if _has_reasoning_content(candidate):
            raise _Refusal(body, status=status)
        return _Response()

    async def create_async(**candidate):
        return create(**candidate)

    client = LLMClient(api_key="unused")

    async def run_async():
        note_replay_omission(True)
        with request_wire_call_scope(), usage_scope(UsageScope(drive_root=tmp_path / "async", task_id="rc-async")):
            resp = await client._create_chat_completion_with_retries_async(create_async, copy.deepcopy(kwargs), target)
            _m, usage = client._normalize_remote_response(resp.model_dump(), target, skip_cost_fetch=True)
        return usage, pop_replay_omission()

    def run_sync():
        note_replay_omission(True)
        with request_wire_call_scope(), usage_scope(UsageScope(drive_root=tmp_path / "sync", task_id="rc-sync")):
            resp = client._create_chat_completion_with_retries(create, copy.deepcopy(kwargs), target)
            _m, usage = client._normalize_remote_response(resp.model_dump(), target, skip_cost_fetch=True)
        return usage, pop_replay_omission()

    usage, omitted = asyncio.run(run_async()) if asynchronous else run_sync()
    assert len(sent) == 2
    assert _has_reasoning_content(sent[0]) and not _has_reasoning_content(sent[1])
    # Echoed "reasoning high effort cache" in Pydantic input must NOT drop effort or cache markers.
    assert sent[1].get("reasoning_effort") == sent[0].get("reasoning_effort") == "high"
    assert _has_markers(sent[1])
    assert omitted is False  # D6-B: compatible drop does not fire OpenRouter replay omission
    assert _learned(evidence_root) == [wire.MESSAGE_REASONING_CONTENT_FIELD]
    # Must NOT pollute endpoint_cache_hint_refusal.
    assert wire.endpoint_cache_hint_refusal("openai-compatible", target["base_url"]) == ""
    assert '"messages.reasoning_content"' in json.dumps(usage["request_wire"]["applied_actions"])

    # Second call on the same route applies learned drop before first send.
    sent2 = []
    with request_wire_call_scope(), usage_scope(UsageScope(drive_root=tmp_path / "second", task_id="rc-2")):
        client._create_chat_completion_with_retries(
            lambda **c: (sent2.append(copy.deepcopy(c)), _Response())[1],
            copy.deepcopy(_payload(target, _transcript_with_reasoning(sealed=True, empty_reasoning=True))[0]),
            target,
        )
    assert len(sent2) == 1 and not _has_reasoning_content(sent2[0])


def test_composed_effort_then_reasoning_content_recovery_preserves_dropped_effort(evidence_root, tmp_path):
    """D5a: dropping reasoning_effort then dropping messages.reasoning_content keeps BOTH drops composed."""
    target = _target()
    kwargs, _ = _payload(target, _transcript_with_reasoning(sealed=False))
    sent = []

    def create(**candidate):
        candidate.pop("timeout", None)
        sent.append(copy.deepcopy(candidate))
        if "reasoning_effort" in candidate:
            raise _Refusal({"error": {"message": "Unknown parameter: 'reasoning_effort'", "param": "reasoning_effort"}})
        if _has_reasoning_content(candidate):
            raise _Refusal(REASONING_EXTRA)
        return _Response()

    client = LLMClient(api_key="unused")
    with request_wire_call_scope(), usage_scope(UsageScope(drive_root=tmp_path / "composed", task_id="composed")):
        client._create_chat_completion_with_retries(create, copy.deepcopy(kwargs), target)
    assert len(sent) == 3
    assert "reasoning_effort" in sent[0] and _has_reasoning_content(sent[0])
    assert "reasoning_effort" not in sent[1] and _has_reasoning_content(sent[1])
    assert "reasoning_effort" not in sent[2] and not _has_reasoning_content(sent[2])


def test_field_less_422_solo_reasoning_learns_while_compound_cache_plus_reasoning_does_not_learn(evidence_root, tmp_path):
    """D5c: a field-less 422 with ONLY messages.reasoning_content learns cleanly; when both cache_control
    and messages.reasoning_content are present and a blind cache_control drop fails before reasoning_content
    succeeds, the compound recovery stays non-learning so cache_control is not falsely burned for 14 days."""
    client = LLMClient(api_key="unused")

    # Solo (no cache markers): learns messages.reasoning_content.
    target_solo = _target(model="strict-solo")
    kwargs_solo = client._build_remote_kwargs(
        copy.deepcopy(target_solo), _transcript_with_reasoning(sealed=False),
        "high", 512, "auto", None, None, skip_capability_fetch=True,
    )
    assert not _has_markers(kwargs_solo) and _has_reasoning_content(kwargs_solo)
    sent_solo = []
    with request_wire_call_scope(), usage_scope(UsageScope(drive_root=tmp_path / "solo", task_id="solo")):
        resp = client._create_chat_completion_with_retries(
            lambda **c: (sent_solo.append(copy.deepcopy(c)),
                         (_Response() if not _has_reasoning_content(c) else (_ for _ in ()).throw(_Refusal(UNRELATED, 422))))[1],
            copy.deepcopy(kwargs_solo), target_solo,
        )
        client._normalize_remote_response(resp.model_dump(), target_solo, skip_cost_fetch=True)
    assert len(sent_solo) == 2 and not _has_reasoning_content(sent_solo[1])
    assert _learned(evidence_root) == [wire.MESSAGE_REASONING_CONTENT_FIELD]

    # Compound (both cache_control AND reasoning_content, server rejects ONLY reasoning_content with blind 422):
    target_comp = _target(model="strict-compound")
    kwargs_comp, _ = _payload(target_comp, _transcript_with_reasoning(sealed=True))
    assert _has_markers(kwargs_comp) and _has_reasoning_content(kwargs_comp)
    sent_comp = []
    with request_wire_call_scope(), usage_scope(UsageScope(drive_root=tmp_path / "comp", task_id="comp")):
        resp = client._create_chat_completion_with_retries(
            lambda **c: (sent_comp.append(copy.deepcopy(c)),
                         (_Response() if not _has_reasoning_content(c) else (_ for _ in ()).throw(_Refusal(UNRELATED, 422))))[1],
            copy.deepcopy(kwargs_comp), target_comp,
        )
        client._normalize_remote_response(resp.model_dump(), target_comp, skip_cost_fetch=True)
    assert len(sent_comp) == 3
    assert _has_markers(sent_comp[0]) and _has_reasoning_content(sent_comp[0])
    assert not _has_markers(sent_comp[1]) and _has_reasoning_content(sent_comp[1])
    assert not _has_markers(sent_comp[2]) and not _has_reasoning_content(sent_comp[2])
    # Compound sequence keeps honest request_wire disclosure while NOT poisoning the durable store (WARN-1).
    _m_comp, usage_comp = client._normalize_remote_response(_Response().model_dump(), target_comp, skip_cost_fetch=True)
    # (Already normalized once above; check directly on the captured call inside scope below.)
    path = evidence_root / "state" / wire.REQUEST_WIRE_STATE_FILE
    store = json.loads(path.read_text(encoding="utf-8"))
    comp_records = [
        r for entry in store["profiles"].values()
        if entry.get("profile", {}).get("model") == "strict-compound"
        for r in entry.get("records") or ()
    ]
    assert comp_records == []


def test_fastapi_422_body_prefix_and_echoed_cache_control_and_foreign_path_guards(evidence_root, tmp_path):
    """CRITICAL-2, CRITICAL-3, B5, WARN-1, WARN-5: FastAPI 422 ['body', <field>] recovers ordinary fields
    without stripping cache_control; echoed 'cache_control' inside reasoning_content input never poisons
    cache_control; foreign/value-rejected reasoning_content paths never drop reasoning_content; and blind
    compound discloses both applied actions honestly while keeping the durable store empty."""
    client = LLMClient(api_key="unused")

    # CRITICAL-2: FastAPI 422 ['body', 'reasoning_effort'] and ['body', 'prompt_cache_key'] recover while keeping markers.
    for field in ("reasoning_effort", "prompt_cache_key"):
        target = _target(model=f"fastapi-{field}")
        kwargs, _ = _payload(target)
        body = {"detail": [{"type": "extra_forbidden", "loc": ["body", field], "msg": "Extra inputs are not permitted"}]}
        sent = []
        with request_wire_call_scope(), usage_scope(UsageScope(drive_root=tmp_path / field, task_id=field)):
            resp = client._create_chat_completion_with_retries(
                lambda **c: (sent.append(copy.deepcopy(c)),
                             (_Response() if field not in c else (_ for _ in ()).throw(_Refusal(body, 422))))[1],
                copy.deepcopy(kwargs), target,
            )
            client._normalize_remote_response(resp.model_dump(), target, skip_cost_fetch=True)
        assert len(sent) == 2 and field not in sent[1] and _has_markers(sent[1]), field

    # CRITICAL-3: Pydantic 422 on messages.2.reasoning_content echoing 'cache_control' drops ONLY reasoning_content.
    target_echo = {**_target(model="fastapi-echo-cache"), "base_url": "https://echo-gateway.example/v1"}
    kwargs_echo, _ = _payload(target_echo, _transcript_with_reasoning(sealed=True))
    echo_422 = {"detail": [{
        "type": "extra_forbidden",
        "loc": ["body", "messages", 2, "reasoning_content"],
        "msg": "Extra inputs are not permitted",
        "input": "check cache_control in llm_messages.py",
    }]}
    sent_echo = []
    with request_wire_call_scope(), usage_scope(UsageScope(drive_root=tmp_path / "echo", task_id="echo")):
        resp = client._create_chat_completion_with_retries(
            lambda **c: (sent_echo.append(copy.deepcopy(c)),
                         (_Response() if not _has_reasoning_content(c) else (_ for _ in ()).throw(_Refusal(echo_422, 422))))[1],
            copy.deepcopy(kwargs_echo), target_echo,
        )
        client._normalize_remote_response(resp.model_dump(), target_echo, skip_cost_fetch=True)
    assert len(sent_echo) == 2 and _has_markers(sent_echo[1]) and not _has_reasoning_content(sent_echo[1])
    assert wire.endpoint_cache_hint_refusal("openai-compatible", target_echo["base_url"]) == ""

    # B5, WARN-5, WARN-W2-1 & W2-B2: value-error echoing 'extra', foreign ['body', 'foo', 'reasoning_content'],
    # or nested tool_calls path must NOT drop reasoning_content OR cache_control (tested with sealed=True too!),
    # while bracket-indexed messages[2].reasoning_content DOES repair cleanly.
    target_guard = _target(model="fastapi-value-guard")
    kwargs_guard, _ = _payload(target_guard, _transcript_with_reasoning(sealed=True))
    for err_body in (
        {"detail": [{"type": "literal_error", "loc": ["body", "messages", 2, "reasoning_content"],
                     "msg": "Input should be 'approved' (got extra tokens)"}]},
        {"detail": [{"type": "extra_forbidden", "loc": ["body", "foo", "reasoning_content"],
                     "msg": "Extra inputs are not permitted"}]},
        {"detail": [{"type": "extra_forbidden", "loc": ["body", "messages", 2, "tool_calls", 0, "function", "reasoning_content"],
                     "msg": "Extra inputs are not permitted"}]},
    ):
        with request_wire_call_scope():
            prepare_wire_payload_for_send(target_guard, kwargs_guard, api_surface="chat.completions")
            assert plan_wire_retry_from_exception(_Refusal(err_body, 422)) is None
    with request_wire_call_scope():
        prepare_wire_payload_for_send(target_guard, kwargs_guard, api_surface="chat.completions")
        bracket_repaired = plan_wire_retry_from_exception(_Refusal(
            {"error": {"message": "Unsupported parameter", "param": "messages[2].reasoning_content"}}, 400,
        ))
    assert bracket_repaired is not None and not _has_reasoning_content(bracket_repaired) and _has_markers(bracket_repaired)

    # WARN-1: blind compound retry preserves honest applied_actions disclosure in usage["request_wire"] with 0 store writes.
    target_disc = _target(model="strict-compound-disclosure")
    kwargs_disc, _ = _payload(target_disc, _transcript_with_reasoning(sealed=True))
    with request_wire_call_scope(), usage_scope(UsageScope(drive_root=tmp_path / "disc", task_id="disc")):
        resp = client._create_chat_completion_with_retries(
            lambda **c: (_Response() if not _has_reasoning_content(c) else (_ for _ in ()).throw(_Refusal(UNRELATED, 422))),
            copy.deepcopy(kwargs_disc), target_disc,
        )
        _m, usage_disc = client._normalize_remote_response(resp.model_dump(), target_disc, skip_cost_fetch=True)
    applied_fields = [f for a in usage_disc["request_wire"]["applied_actions"] for f in ((a.get("action") or {}).get("fields") or ())]
    assert "cache_control" in applied_fields and wire.MESSAGE_REASONING_CONTENT_FIELD in applied_fields
    store_after = json.loads((evidence_root / "state" / wire.REQUEST_WIRE_STATE_FILE).read_text(encoding="utf-8"))
    assert not any(
        entry.get("profile", {}).get("model") == "strict-compound-disclosure" and entry.get("records")
        for entry in store_after["profiles"].values()
    )


def test_carrier_less_optional_retry_and_cache_param_guard_both_directions():
    """D5b, D5d, CRITICAL-1, B11: carrier-less retry repairs messages.reasoning_content only for
    openai-compatible and skips policy codes; _retry_without_prompt_cache_parameter accepts all real
    cache refusal wordings while rejecting echoed prose mentioning 'cache'."""
    from ouroboros.request_wire_recovery import plan_nonlearning_optional_retry

    payload = {
        "model": "bonsai",
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a", "reasoning_content": "thought"},
            {"role": "user", "content": "next"},
        ],
    }
    err = _Refusal(PYDANTIC_REASONING_422, status=422)
    repaired = plan_nonlearning_optional_retry(payload, error=err, target={"provider": "openai-compatible"})
    assert repaired is not None and not _has_reasoning_content(repaired)
    assert plan_nonlearning_optional_retry(payload, error=err, target={"provider": "deepseek"}) is None
    policy_err = _Refusal({"error": {"code": "content_policy_violation", "message": "reasoning_content is not supported"}}, 400)
    assert plan_nonlearning_optional_retry(payload, error=policy_err, target={"provider": "openai-compatible"}) is None

    # D5d + CRITICAL-1: both directions for extra_body.cache stripping.
    client = LLMClient(api_key="unused")
    compat_target = _target()
    base_kwargs = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "extra_body": {"cache": {"type": "ephemeral"}}}
    for blocked in (
        _Refusal({"error": {"message": "messages.1.reasoning_content: input 'check cache' extra forbidden"}}, 422),
        RuntimeError("400 messages.1.reasoning_content: Extra inputs are not permitted (input: 'cache')"),
    ):
        assert client._retry_without_prompt_cache_parameter(base_kwargs, compat_target, blocked) is None
    for allowed in (
        _Refusal({"error": {"message": "Unknown parameter: 'cache'", "param": "cache"}}, 400),
        RuntimeError("400 unknown parameter: cache"),
        RuntimeError("unsupported parameter: cache"),
        RuntimeError("Unrecognized request argument supplied: cache"),
        RuntimeError('400 json: unknown field "cache"'),
        RuntimeError("400 Additional properties are not allowed ('cache' was unexpected)"),
    ):
        stripped = client._retry_without_prompt_cache_parameter(base_kwargs, compat_target, allowed)
        assert stripped is not None and "cache" not in (stripped.get("extra_body") or {}), allowed
