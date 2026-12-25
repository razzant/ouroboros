"""v6.37.0 regression guards (C1.1/C1.2): cross-FAMILY model switches must not
replay provider-private reasoning/thinking blocks to a different upstream family.

The forensic failure: GLM (z-ai) reasoning + Anthropic-shaped ``thinking`` content
blocks were replayed verbatim into the ``anthropic/claude-sonnet-4.6`` fallback,
which 400'd with "Invalid `signature` in `thinking` block" — and the old recovery
keyed on an error-STRING allowlist that did not contain that phrase, so it never
fired. These guards lock in the structural fix."""

import pytest


def _thinking_history():
    return [
        {
            "role": "assistant",
            "reasoning_details": [{"type": "reasoning.text", "text": "glm thoughts"}],
            "response_id": "resp_123",
            "content": [
                {"type": "thinking", "thinking": "secret chain", "signature": "glm-sig-xyz"},
                {"type": "text", "text": "the answer"},
            ],
        },
        {"role": "user", "content": "hi"},
    ]


def test_model_family_boundary():
    from ouroboros.llm import LLMClient
    assert LLMClient._model_family("z-ai/glm-5.2") == "z-ai"
    assert LLMClient._model_family("anthropic/claude-sonnet-4.6") == "anthropic"
    assert LLMClient._model_family("openai/gpt-5.5") == "openai"
    # bare/local id -> itself (still a usable boundary)
    assert LLMClient._model_family("local-model") == "local-model"


def test_has_replayed_reasoning_metadata_detects_all_shapes():
    from ouroboros.llm import LLMClient
    assert LLMClient._has_replayed_reasoning_metadata(_thinking_history()) is True
    assert LLMClient._has_replayed_reasoning_metadata(
        [{"role": "assistant", "reasoning_details": [{"x": 1}], "content": "p"}]
    ) is True
    assert LLMClient._has_replayed_reasoning_metadata(
        [{"role": "assistant", "content": [{"type": "thinking", "signature": "s"}]}]
    ) is True
    # clean transcript -> no replayed reasoning
    assert LLMClient._has_replayed_reasoning_metadata(
        [{"role": "assistant", "content": "plain"}, {"role": "user", "content": "x"}]
    ) is False


def test_strip_removes_thinking_blocks_and_signatures_keeps_text():
    from ouroboros.llm import LLMClient
    out = LLMClient._strip_openrouter_roundtrip_metadata(_thinking_history())
    assert LLMClient._has_replayed_reasoning_metadata(out) is False
    asst = out[0]
    assert "reasoning_details" not in asst and "response_id" not in asst
    # the thinking block is gone; the real text answer survives
    assert asst["content"] == [{"type": "text", "text": "the answer"}]
    # canonical input is NOT mutated (deep copy)
    assert any(
        isinstance(b, dict) and b.get("type") == "thinking"
        for b in _thinking_history()[0]["content"]
    )


def test_is_http_status_structural():
    from ouroboros.llm import LLMClient

    class _BadReq(Exception):
        status_code = 400

    assert LLMClient._is_http_status(_BadReq("boom"), 400) is True
    assert LLMClient._is_http_status(_BadReq("boom"), 429) is False
    # fallback to OpenAI-SDK message shape when no status_code attribute
    assert LLMClient._is_http_status(Exception("Error code: 400 - bad"), 400) is True
    assert LLMClient._is_http_status(Exception("nope"), 400) is False


def test_signature_retry_fires_on_400_with_thinking_block_no_string_marker():
    """The exact forensic failure: a 400 whose message ('Invalid signature in
    thinking block') matches NONE of the old markers must STILL trigger the
    strip-and-retry, because the trigger is now structural (400 + request carried
    replayed reasoning)."""
    from ouroboros.llm import LLMClient

    class _BadReq(Exception):
        status_code = 400

    inst = LLMClient.__new__(LLMClient)
    target = {"supports_openrouter_extensions": True}
    kwargs = {
        "messages": _thinking_history(),
        "extra_body": {"provider": {"allow_fallbacks": False}},
    }
    exc = _BadReq("messages.1.content.0: Invalid `signature` in `thinking` block")
    out = inst._openrouter_signature_retry_kwargs(target, kwargs, exc)
    assert out is not None
    assert LLMClient._has_replayed_reasoning_metadata(out["messages"]) is False

    # a genuine 400 WITHOUT replayed reasoning is left alone (re-raised upstream)
    clean = {"messages": [{"role": "user", "content": "x"}]}
    assert inst._openrouter_signature_retry_kwargs(target, clean, exc) is None
    # a non-400 error never triggers the reasoning strip
    assert inst._openrouter_signature_retry_kwargs(target, kwargs, Exception("Error code: 429")) is None


def test_signature_retry_leaves_a_textual_context_overflow_to_size_recovery():
    """An OpenRouter 400 whose upstream says the prompt is too long goes to the loop's size
    recovery (the same shared classifier), not to a reasoning strip that history would keep."""
    from ouroboros.llm import LLMClient

    class _BadReq(Exception):
        status_code = 400

    def routed(raw: str, previous: str = "") -> _BadReq:
        nested = f", 'previous_errors': [{{'raw': '{previous}'}}]" if previous else ""
        return _BadReq("Error code: 400 - {'error': {'message': 'Provider returned error', 'code': 400, "
                       f"'metadata': {{'raw': '{raw}'{nested}}}}}}}")

    inst = LLMClient.__new__(LLMClient)
    target = {"supports_openrouter_extensions": True}
    kwargs = {"messages": _thinking_history(), "extra_body": {"provider": {"allow_fallbacks": False}}}
    too_long = "prompt is too long: 1000794 tokens > 1000000 maximum"
    bound = "messages.3.content.0: Invalid `signature` in `thinking` block: bound to a different conversation"
    from ouroboros.loop_llm_call import classify_llm_exception

    for overflow in (routed(too_long), routed(bound, too_long)):
        assert inst._openrouter_signature_retry_kwargs(target, kwargs, overflow) is None
        assert classify_llm_exception(overflow).kind == "context_overflow"  # the loop takes it over
    assert inst._openrouter_signature_retry_kwargs(target, kwargs, routed(bound)) is not None


def test_signature_retry_excludes_the_refused_physical_output_field():
    from types import SimpleNamespace

    import httpx
    from openai import APIStatusError

    from ouroboros.llm import LLMClient
    from ouroboros.request_wire_contract import physical_candidate_sha256

    client = LLMClient.__new__(LLMClient)
    target = {"supports_openrouter_extensions": True}
    source = {"messages": _thinking_history(), "max_tokens": 524_288}
    sent = {**source, "max_tokens": 131_072}
    native = {"type": "invalid_request_error", "message": "max_tokens: 131072 > 98304, "
              "which is the maximum allowed number of output tokens for this model"}
    response = httpx.Response(400, json={"error": native}, request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"))
    error = APIStatusError("output refused", response=response, body=native)
    error.physical_attempt_capture = SimpleNamespace(provider_status_code=400, state="unresolved",
        max_completion_tokens=131_072, candidate_raw_sha256=physical_candidate_sha256(sent))
    assert client._openrouter_signature_retry_kwargs(target, source, error, sent) is None


def test_sanitize_on_model_switch_strips_cross_family_preserves_same_family():
    from ouroboros.llm import LLMClient
    hist = _thinking_history()
    # cross-family (z-ai -> anthropic): sanitized copy, reasoning gone
    cross = LLMClient.sanitize_reasoning_on_model_switch(hist, "z-ai/glm-5.2", "anthropic/claude-sonnet-4.6")
    assert cross is not hist
    assert LLMClient._has_replayed_reasoning_metadata(cross) is False
    # same family (anthropic -> anthropic): identity, continuity preserved
    same = LLMClient.sanitize_reasoning_on_model_switch(hist, "anthropic/claude-opus-4.8", "anthropic/claude-sonnet-4.6")
    assert same is hist


def _image_history():
    return [
        {"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]},
    ]


def _direct_lane_payload(monkeypatch, verdict):
    """A direct (non-OpenRouter) OpenAI-lane send: the one send policy, then the builder."""
    import json as _json
    from ouroboros import vision_routing
    from ouroboros.llm import LLMClient

    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "auto")
    monkeypatch.setattr(vision_routing, "supports_vision", lambda *_a, **_k: verdict)
    monkeypatch.setattr(vision_routing, "resolve_vision_caption_model", lambda *_a, **_k: "")
    sent = vision_routing.prepare_messages_for_send(_image_history(), routing=vision_routing.VisionRoutingContext(
        "openai::some-direct-model", object(), {}))
    target = {"resolved_model": "some-direct-model", "provider": "openai",
              "supports_openrouter_extensions": False}
    kwargs = LLMClient()._build_remote_kwargs(
        target, sent, reasoning_effort="low", max_tokens=64,
        tool_choice="auto", temperature=None, tools=None,
    )
    return _json.dumps(kwargs["messages"])


def test_confirmed_text_only_route_gets_no_pixels_on_the_direct_lane(monkeypatch):
    """C2.3, moved to the policy: a route whose own metadata says it cannot see gets
    an honest marker on the DIRECT lane too (Auto, no caption route); the builder
    itself only encodes what the policy gave it."""
    blob = _direct_lane_payload(monkeypatch, False)
    assert "image_url" not in blob  # raw image block was replaced
    assert "base64,AAAA" not in blob  # the image payload is gone
    assert "image omitted" in blob


def test_unknown_or_seeing_route_keeps_image_on_direct_lane(monkeypatch):
    """Unknown is not no: an unknown route and a confirmed one both keep the image."""
    for verdict in (True, None):
        assert "image_url" in _direct_lane_payload(monkeypatch, verdict)

# --- B1 (v6.39): GLM/cloud.ru OpenAI-compatible top-level reasoning_content ---

def _reasoning_content_history():
    return [
        {
            "role": "assistant",
            "reasoning_content": "glm internal chain of thought",
            "content": "the answer",
        },
        {"role": "user", "content": "next"},
    ]


def test_strip_removes_top_level_reasoning_content():
    from ouroboros.llm import LLMClient
    out = LLMClient._strip_openrouter_roundtrip_metadata(_reasoning_content_history())
    assert "reasoning_content" not in out[0]
    assert out[0]["content"] == "the answer"
    # canonical input not mutated (deep copy)
    assert "reasoning_content" in _reasoning_content_history()[0]


def test_has_replayed_reasoning_metadata_detects_reasoning_content():
    from ouroboros.llm import LLMClient
    assert LLMClient._has_replayed_reasoning_metadata(_reasoning_content_history()) is True


def test_normalize_remote_response_drops_reasoning_content_before_transcript():
    """OFFLINE: GLM/cloud.ru echo their OWN reasoning_content -> strict vLLM 400 on
    the next same-model turn. It must never enter the canonical transcript."""
    from ouroboros.llm import LLMClient
    client = LLMClient(api_key="x")
    resp_dict = {
        "id": "chatcmpl-1",
        "choices": [{"message": {
            "role": "assistant",
            "content": "hello",
            "reasoning_content": "secret glm reasoning",
        }}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    target = {
        "provider": "cloudru",
        "supports_openrouter_extensions": False,
        "supports_generation_cost": False,
        "usage_model": "cloudru/zai-org/GLM-4.7",
    }
    msg, usage = client._normalize_remote_response(resp_dict, target, skip_cost_fetch=True)
    assert "reasoning_content" not in msg
    assert msg.get("content") == "hello"


# --- MiniMax split reasoning: the wire contract, not a parser-level <think> strip ---

def _split_reasoning_history():
    return [
        {
            "role": "assistant",
            "content": "the answer",
            "reasoning": "flat rollup",
            "response_id": "resp_minimax_1",
            "reasoning_details": [{
                "type": "reasoning.text",
                "id": "reasoning-text-1",
                "format": "MiniMax-response-v1",
                "index": 0,
                "text": "minimax chain of thought",
            }],
        },
        {"role": "user", "content": "next"},
    ]


def test_minimax_request_asks_for_split_reasoning():
    """MiniMax wraps its thinking in ``<think>`` tags inside ``content`` unless the
    request carries ``reasoning_split``; it must ride in extra_body because the
    OpenAI SDK rejects unknown top-level kwargs."""
    from ouroboros.llm import LLMClient
    client = LLMClient()
    target = {"resolved_model": "MiniMax-M3", "provider": "minimax",
              "supports_openrouter_extensions": False, "reasoning_split": True}
    kwargs = client._build_remote_kwargs(
        target, [{"role": "user", "content": "hi"}], reasoning_effort="low",
        max_tokens=64, tool_choice="auto", temperature=None, tools=None,
    )
    assert kwargs["extra_body"]["reasoning_split"] is True
    # "reasoning_split" is not a top-level request field on any lane.
    assert "reasoning_split" not in kwargs


def test_lanes_without_split_reasoning_send_no_such_field():
    """Only a target that declares the contract carries it: the DeepSeek and direct
    OpenAI lanes must keep their own wire shape."""
    from ouroboros.llm import LLMClient
    client = LLMClient()
    for target in (
        {"resolved_model": "deepseek-chat", "provider": "deepseek",
         "supports_openrouter_extensions": False, "requires_reasoning_echo": True},
        {"resolved_model": "gpt-5.5", "provider": "openai",
         "supports_openrouter_extensions": False},
    ):
        kwargs = client._build_remote_kwargs(
            target, [{"role": "user", "content": "hi"}], reasoning_effort="low",
            max_tokens=64, tool_choice="auto", temperature=None, tools=None,
        )
        assert "reasoning_split" not in kwargs
        assert "reasoning_split" not in (kwargs.get("extra_body") or {})


def test_split_reasoning_lane_replays_reasoning_details_only():
    """MiniMax's interleaved-thinking contract wants its ``reasoning_details`` records
    back unchanged on the same lane; every OTHER round-trip artifact still goes."""
    from ouroboros.llm import LLMClient
    out = LLMClient._strip_openrouter_roundtrip_metadata(
        _split_reasoning_history(), keep_reasoning_details=True,
    )
    asst = out[0]
    assert asst["reasoning_details"] == _split_reasoning_history()[0]["reasoning_details"]
    assert "reasoning" not in asst and "response_id" not in asst
    assert asst["content"] == "the answer"


def test_default_still_strips_reasoning_details():
    """The default (every other lane, and any cross-family send) is unchanged."""
    from ouroboros.llm import LLMClient
    out = LLMClient._strip_openrouter_roundtrip_metadata(_split_reasoning_history())
    assert "reasoning_details" not in out[0]
    assert "reasoning" not in out[0] and "response_id" not in out[0]
    # a cross-family switch scrubs the split-reasoning transcript like any other
    cross = LLMClient.sanitize_reasoning_on_model_switch(
        _split_reasoning_history(), "minimax/MiniMax-M3", "anthropic/claude-sonnet-4.6",
    )
    assert LLMClient._has_replayed_reasoning_metadata(cross) is False


def _signed_turn_kwargs(client, target):
    history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
         "reasoning_details": [{"type": "reasoning.text", "text": "t", "signature": "s",
                                "format": "anthropic-claude-v1", "index": 0}]},
        {"role": "tool", "tool_call_id": "call-1", "content": "ok"},
    ]
    return client._build_remote_kwargs(target, history, "high", 128, "auto", None, None, skip_capability_fetch=True)


@pytest.mark.parametrize(("scenario", "asynchronous"), [
    ("answered", False),
    ("refused_then_answered", False),
    ("refused_then_answered", True),
    ("refused_twice", False),
    ("refused_then_error_body", False),
    ("refused_then_error_body", True),
])
def test_only_an_answered_send_without_the_replayed_reasoning_notes_the_omission(monkeypatch, asynchronous, scenario):
    """The omission fact describes the send whose generated answer came back: the stripped
    retry after a 400 notes it; an untouched success, a retry answered only with an error
    body (the model read nothing) and a ladder that ends in an exception note nothing."""
    import asyncio
    from ouroboros.llm import LLMClient
    from ouroboros.reasoning_artifacts import note_replay_omission, pop_replay_omission

    class _BadReq(Exception):
        status_code = 400

    class _Resp:
        def __init__(self, body):
            self.body = body

        def model_dump(self):
            return self.body

    answer = {"id": "gen-1", "provider": "P", "usage": {"prompt_tokens": 1},
              "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
    error_body = {"id": "gen-2", "error": {"code": 502, "message": "upstream unavailable"}, "choices": None}
    plan = {"answered": [answer], "refused_then_answered": [None, answer], "refused_twice": [None, None],
            "refused_then_error_body": [None, error_body]}[scenario]
    client = LLMClient()
    monkeypatch.setattr(client, "_get_supported_parameters", lambda _m: None)
    target = client._resolve_remote_target("anthropic/claude-opus-5.5")
    sent = []

    def create(**candidate):
        sent.append(candidate["messages"])
        reply = plan[min(len(sent), len(plan)) - 1]
        if reply is None:
            raise _BadReq("Error code: 400 - Invalid `signature` in `thinking` block")
        return _Resp(reply)

    async def create_async(**candidate):
        return create(**candidate)

    def observe(outcome):  # the fact lives in the caller's context: read it there
        return outcome, pop_replay_omission()

    async def run_async():
        note_replay_omission(True)  # residue of an earlier call must not survive the ladder's entry
        try:
            return observe(await client._create_chat_completion_with_retries_async(
                create_async, _signed_turn_kwargs(client, target), target))
        except _BadReq as error:
            return observe(error)

    def run_sync():
        note_replay_omission(True)
        try:
            return observe(client._create_chat_completion_with_retries(create, _signed_turn_kwargs(client, target), target))
        except _BadReq as error:
            return observe(error)

    outcome, omitted = asyncio.run(run_async()) if asynchronous else run_sync()
    assert isinstance(outcome, _BadReq) is (scenario == "refused_twice")
    assert omitted is (scenario == "refused_then_answered")
    assert LLMClient._has_replayed_reasoning_metadata(sent[-1]) is (scenario == "answered")


@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize("public", [False, True])
def test_alibaba_size_refusal_does_not_strip_reasoning(monkeypatch, declared, public):
    from pathlib import Path
    from tests._size_refusal import _sdk_error
    from ouroboros.llm import LLMClient
    exc = _sdk_error(400, (Path(__file__).parent / 'fixtures/size_refusals/bodies/issue-3518-openrouter-alibaba.body.json').read_bytes())
    from ouroboros import pricing
    reads = []

    def read_catalog(**route):
        reads.append(route)
        return {'alibaba': pricing.PricingSchedule(
            (1., None, None, 2.), source={'max_prompt_tokens': 983616})} if declared else {}

    monkeypatch.setattr(pricing, 'get_pricing', read_catalog)
    client = LLMClient.__new__(LLMClient)
    kwargs = {'messages': _thinking_history(), 'extra_body': {'provider': {'allow_fallbacks': False}}}
    kwargs.update(model='qwen/fixture', max_tokens=65536)
    gateway = 'https://gateway.invalid/api/v1'
    named = 'openrouter@team::qwen/fixture'
    monkeypatch.setattr('ouroboros.openrouter_attribution.OPENROUTER_BASE_URL', gateway)
    retry = client._openrouter_signature_retry_kwargs(
        {'supports_openrouter_extensions': True, 'provider': 'openrouter',
         'usage_model': named if public else 'qwen/fixture',
         'base_url': 'https://openrouter.ai/api/v1' if public else gateway}, kwargs, exc)
    assert (retry is None) is (declared and public)
    assert reads == ([{'provider': 'openrouter', 'model': named}] if public else [])
    if retry is not None:
        assert not client._has_replayed_reasoning_metadata(retry['messages'])


@pytest.mark.parametrize("reason", ["declared_input", "equal_to_sent", "signature"])
def test_openrouter_signature_recovery_uses_the_reply_actually_sent(tmp_path, monkeypatch, reason):
    from pathlib import Path
    from types import SimpleNamespace

    from ouroboros.llm import LLMClient
    from ouroboros.response_limits import ResponseLimit
    from ouroboros.usage_accounting import UsageScope, usage_scope
    from tests._size_refusal import _sdk_error

    limit = 131_072 if reason == "equal_to_sent" else 262_144
    fixture = Path(__file__).with_name("fixtures") / "size_refusals/bodies/issue-3518-openrouter-alibaba.body.json"
    body = (b'{"error":{"code":400,"message":"Invalid signature in thinking block"}}' if reason == "signature"
            else fixture.read_bytes().replace(b"983616", str(limit).encode()))
    refusal = _sdk_error(400, body)
    monkeypatch.setattr("ouroboros.pricing.get_pricing", lambda **_route: {})
    monkeypatch.setattr("ouroboros.pricing.declared_token_limits", lambda *_args: {limit: ("input", "catalogue")})
    monkeypatch.setattr("ouroboros.response_limits.response_limit_for_target",
                        lambda *_a, **_kw: ResponseLimit(131_072, "confirmed", "legacy_owner_ceiling"))
    client = LLMClient()
    target = {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "usage_model": "qwen/fixture",
              "resolved_model": "qwen/fixture", "supports_openrouter_extensions": True,
              "_routing_provenance": {"allow_fallbacks": "host_pin"}}
    kwargs = {"model": "qwen/fixture", "messages": _thinking_history(), "max_tokens": 393_216,
              "extra_body": {"provider": {"allow_fallbacks": False}}}
    sent = []

    def create(**candidate):
        sent.append(candidate)
        if len(sent) == 1:
            raise refusal
        return SimpleNamespace(model_dump=lambda: {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    with usage_scope(UsageScope(drive_root=tmp_path, task_id="signature-recovery")):
        if reason == "declared_input":
            with pytest.raises(type(refusal)) as caught:
                client._create_chat_completion_with_retries(create, kwargs, target)
            assert caught.value is refusal and len(sent) == 1
        else:
            client._create_chat_completion_with_retries(create, kwargs, target)
            assert len(sent) == 2 and not client._has_replayed_reasoning_metadata(sent[1]["messages"])
            assert "allow_fallbacks" not in (sent[1].get("extra_body") or {}).get("provider", {})
    assert kwargs["max_tokens"] == 393_216 and all(post["max_tokens"] == 131_072 for post in sent)
    assert sent[0]["extra_body"]["provider"]["allow_fallbacks"] is False
    assert client._has_replayed_reasoning_metadata(sent[0]["messages"])


def test_openai_compatible_preserves_string_reasoning_content_including_empty_and_drops_non_str():
    """Generic openai-compatible preserves string reasoning_content (including explicit '') on receive and send,
    drops None/non-string values, leaves other direct lanes stripping it, and keeps cross-family switch scrub."""
    from ouroboros.llm import LLMClient

    client = LLMClient(api_key="x")
    compat_target = {
        "provider": "openai-compatible",
        "resolved_model": "bonsai-2.5",
        "supports_openrouter_extensions": False,
        "supports_generation_cost": False,
        "usage_model": "openai-compatible/bonsai-2.5",
    }

    for raw_val, keep in (("chain of thought", True), ("", True), (None, False), (123, False), (["x"], False)):
        resp_dict = {
            "id": "chatcmpl-c1",
            "choices": [{"message": {"role": "assistant", "content": "ok", "reasoning_content": raw_val}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        msg, _usage = client._normalize_remote_response(resp_dict, compat_target, skip_cost_fetch=True)
        assert ("reasoning_content" in msg) is keep, f"raw_val={raw_val!r}"
        if keep:
            assert msg["reasoning_content"] == raw_val

    # Other direct lanes keep dropping reasoning_content on receive (direct Z.ai keeps it: test_zai_provider).
    for other_provider in ("cloudru", "openai"):
        resp_dict = {
            "id": "chatcmpl-c2",
            "choices": [{"message": {"role": "assistant", "content": "ok", "reasoning_content": "thought"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        msg, _usage = client._normalize_remote_response(
            resp_dict,
            {**compat_target, "provider": other_provider, "usage_model": f"{other_provider}/m"},
            skip_cost_fetch=True,
        )
        assert "reasoning_content" not in msg

    # Explicit empty reasoning_content="" must NOT trigger </think> display splitting of visible text (B2).
    resp_empty_rc = {
        "id": "chatcmpl-c3",
        "choices": [{"message": {
            "role": "assistant",
            "content": "first visible paragraph\n</think>\nsecond paragraph",
            "reasoning_content": "",
        }}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    msg_empty, _ = client._normalize_remote_response(resp_empty_rc, compat_target, skip_cost_fetch=True)
    assert msg_empty["reasoning_content"] == ""
    assert msg_empty["content"] == "first visible paragraph\n</think>\nsecond paragraph"
    assert "reasoning" not in msg_empty

    # Outbound send preserves string (incl. "") and strips None/non-str + OpenRouter-only metadata.
    history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a1", "reasoning_content": "thought 1", "reasoning_details": [{"x": 1}], "response_id": "r1"},
        {"role": "assistant", "content": "a2", "reasoning_content": ""},
        {"role": "assistant", "content": "a3", "reasoning_content": None},
        {"role": "assistant", "content": "a4", "reasoning_content": ["not-a-str"]},
        {"role": "user", "content": "next"},
    ]
    compat_kwargs = client._build_remote_kwargs(
        compat_target, history, "low", 64, "auto", None, None, skip_capability_fetch=True,
    )
    sent = compat_kwargs["messages"]
    assert sent[1]["reasoning_content"] == "thought 1"
    assert "reasoning_details" not in sent[1] and "response_id" not in sent[1]
    assert sent[2]["reasoning_content"] == ""
    assert "reasoning_content" not in sent[3]
    assert "reasoning_content" not in sent[4]

    # Cloudru / zai / openai still strip reasoning_content on send.
    for other_provider in ("cloudru", "zai", "openai"):
        other_kwargs = client._build_remote_kwargs(
            {**compat_target, "provider": other_provider}, history, "low", 64, "auto", None, None,
            skip_capability_fetch=True,
        )
        assert all("reasoning_content" not in m for m in other_kwargs["messages"])

    # Cross-family switch AND same-gateway different-model switch both strip reasoning_content (B6);
    # same compatible connection + same model preserves it.
    cross = LLMClient.sanitize_reasoning_on_model_switch(
        history, "openai-compatible::model-a", "anthropic/claude-opus-5.5",
    )
    assert all("reasoning_content" not in m for m in cross)
    same_gw_other_model = LLMClient.sanitize_reasoning_on_model_switch(
        history, "openai-compatible::model-a", "openai-compatible::model-b",
    )
    assert all("reasoning_content" not in m for m in same_gw_other_model)
    same_gw_same_model = LLMClient.sanitize_reasoning_on_model_switch(
        history, "openai-compatible::model-a", "openai-compatible::model-a",
    )
    assert same_gw_same_model[1]["reasoning_content"] == "thought 1"


def test_normalize_replayed_tool_call_arguments_matrix():
    """Shared outbound historical function-argument sanitizer keeps valid JSON objects byte-identical,
    maps empty/None to {}, wraps non-dict JSON in {'value': ...} and malformed/NaN/Infinity/too-deep in {'raw': ...},
    leaves custom tool calls untouched, and never mutates the caller's list."""
    import copy
    import json
    from ouroboros.llm_messages import (
        normalize_replayed_tool_call_arguments,
        normalize_tool_call_arguments_json,
        normalize_tool_call_arguments_object,
    )

    valid_raw = '{"b": 1,  "a": [true, null]}'
    assert normalize_tool_call_arguments_json(valid_raw) is valid_raw
    assert normalize_tool_call_arguments_object(valid_raw) == {"b": 1, "a": [True, None]}

    for empty in ("", "   \n\t ", None):
        assert normalize_tool_call_arguments_json(empty) == "{}"
        assert normalize_tool_call_arguments_object(empty) == {}

    for non_dict, expected in (
        ("[1, 2]", {"value": [1, 2]}),
        ('"hello"', {"value": "hello"}),
        ("42", {"value": 42}),
        ("true", {"value": True}),
        ("null", {"value": None}),
    ):
        assert normalize_tool_call_arguments_object(non_dict) == expected
        assert json.loads(normalize_tool_call_arguments_json(non_dict)) == expected

    deep_truncated = '{"x": ' + "[" * 200_000
    lone_surrogate = r'"\ud800"'
    for bad in ('{"cmd": "python -c', '{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}', '{"x": 1e400}', deep_truncated, lone_surrogate):
        obj = normalize_tool_call_arguments_object(bad)
        assert obj == {"raw": bad}
        encoded = normalize_tool_call_arguments_json(bad)
        encoded.encode("utf-8")  # must be strictly UTF-8 encodable for physical_candidate_bytes (B7)
        parsed = json.loads(encoded, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert parsed == {"raw": bad}

    # Deeply nested Python dict (~600 levels) must not crash with RecursionError (WARN-3).
    deep_dict: dict = {"leaf": 1}
    for _ in range(650):
        deep_dict = {"a": deep_dict}
    norm_deep = normalize_tool_call_arguments_object(deep_dict)
    assert isinstance(norm_deep, dict) and json.dumps(norm_deep, allow_nan=False).encode("utf-8")

    canonical = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": valid_raw}},
            {"id": "c2", "type": "function", "function": {"name": "f", "arguments": '{"cut": 1'}},
            {"id": "c3", "type": "function", "function": {"name": "f", "arguments": "[1, 2]"}},
            {"id": "c4", "type": "function", "function": {"name": "f", "arguments": '{"n": NaN}'}},
            {"id": "c5", "type": "custom", "custom": {"name": "apply_patch", "input": "*** Begin Patch\nraw"}},
        ]},
    ]
    before = copy.deepcopy(canonical)
    out = normalize_replayed_tool_call_arguments(canonical)
    assert canonical == before
    calls = out[0]["tool_calls"]
    assert calls[0]["function"]["arguments"] == valid_raw
    assert json.loads(calls[1]["function"]["arguments"]) == {"raw": '{"cut": 1'}
    assert json.loads(calls[2]["function"]["arguments"]) == {"value": [1, 2]}
    assert json.loads(calls[3]["function"]["arguments"]) == {"raw": '{"n": NaN}'}
    assert calls[4] == canonical[0]["tool_calls"][4]


def test_openai_compatible_openrouter_and_anthropic_normalize_malformed_historical_arguments():
    """Outbound wire payloads across openai-compatible, openrouter, and anthropic normalize malformed/NaN/non-dict
    historical function arguments to strict JSON objects without mutating canonical history."""
    import copy
    import json
    from ouroboros.llm import LLMClient

    valid_raw = '{"b": 1,  "a": 2}'
    history = [
        {"role": "user", "content": "run"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "t", "arguments": valid_raw}},
            {"id": "c2", "type": "function", "function": {"name": "t", "arguments": '{"broken": '}},
            {"id": "c3", "type": "function", "function": {"name": "t", "arguments": '{"x": NaN}'}},
            {"id": "c4", "type": "function", "function": {"name": "t", "arguments": "[1, 2]"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {"role": "tool", "tool_call_id": "c2", "content": "TOOL_ARG_ERROR"},
        {"role": "tool", "tool_call_id": "c3", "content": "TOOL_ARG_ERROR"},
        {"role": "tool", "tool_call_id": "c4", "content": "TOOL_ARG_ERROR"},
    ]
    before = copy.deepcopy(history)
    client = LLMClient(api_key="x")

    for target in (
        {"provider": "openai-compatible", "resolved_model": "bonsai", "supports_openrouter_extensions": False},
        {"provider": "openrouter", "resolved_model": "qwen/qwen3", "supports_openrouter_extensions": True},
    ):
        kwargs = client._build_remote_kwargs(
            target, history, "low", 64, "auto", None, None, skip_capability_fetch=True,
        )
        wire_calls = kwargs["messages"][1]["tool_calls"]
        assert wire_calls[0]["function"]["arguments"] == valid_raw
        assert json.loads(wire_calls[1]["function"]["arguments"]) == {"raw": '{"broken": '}
        assert json.loads(wire_calls[2]["function"]["arguments"]) == {"raw": '{"x": NaN}'}
        assert json.loads(wire_calls[3]["function"]["arguments"]) == {"value": [1, 2]}

    _sys_blocks, anth_messages = client._build_anthropic_messages(
        history, {"provider": "anthropic", "resolved_model": "claude-opus-5-5"},
    )
    tool_uses = [b for b in anth_messages[1]["content"] if b.get("type") == "tool_use"]
    assert [b["input"] for b in tool_uses] == [
        {"b": 1, "a": 2},
        {"raw": '{"broken": '},
        {"raw": '{"x": NaN}'},
        {"value": [1, 2]},
    ]
    # Strict JSON dump succeeds (no NaN float leaked).
    json.dumps(anth_messages, allow_nan=False)
    assert history == before
