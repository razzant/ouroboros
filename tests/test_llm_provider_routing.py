from tests._ollama import TARGET, MESSAGES, OllamaHTTP, LlamaCppHTTP, chat, _compatible_target, install_http as install_http

import pytest

from ouroboros.llm import LLMClient
from ouroboros.openrouter_attribution import OPENROUTER_APP_HEADERS


def test_resolve_openrouter_target_uses_canonical_app_attribution():
    target = LLMClient()._resolve_remote_target("openai/gpt-5.6-sol")

    assert OPENROUTER_APP_HEADERS == {
        "HTTP-Referer": "https://ouroboros-agent.ai/",
        "X-OpenRouter-Title": "Ouroboros",
        "X-OpenRouter-Categories": "personal-agent,programming-app",
    }
    # Attribution stays its own SSOT; the router is also asked for its upstream attempts.
    assert target["default_headers"] == {**OPENROUTER_APP_HEADERS, "X-OpenRouter-Metadata": "enabled"}


def test_resolve_openai_target(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")

    target = LLMClient()._resolve_remote_target("openai::gpt-4.1")

    assert target["provider"] == "openai"
    assert target["resolved_model"] == "gpt-4.1"
    assert target["usage_model"] == "openai/gpt-4.1"
    assert target["base_url"] == "https://api.openai.com/v1"


def test_build_remote_kwargs_uses_max_completion_tokens_for_openai_gpt5(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")

    client = LLMClient()
    target = client._resolve_remote_target("openai::gpt-5.2")
    kwargs = client._build_remote_kwargs(
        target,
        [{"role": "user", "content": "hi"}],
        "high",
        512,
        "auto",
        None,
        None,
    )

    assert kwargs["max_completion_tokens"] == 512
    assert "max_tokens" not in kwargs


def test_build_remote_kwargs_uses_current_carriers_provider_wide_for_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")

    client = LLMClient()
    target = client._resolve_remote_target("openai::gpt-4.1")
    kwargs = client._build_remote_kwargs(
        target,
        [{"role": "user", "content": "hi"}],
        "high",
        512,
        "auto",
        None,
        None,
    )

    assert kwargs["max_completion_tokens"] == 512
    assert kwargs["reasoning_effort"] == "high"
    assert "max_tokens" not in kwargs


def test_build_remote_kwargs_normalizes_tool_descriptions_for_openrouter():
    client = LLMClient()
    target = client._resolve_remote_target("anthropic/claude-sonnet-4.6")

    kwargs = client._build_remote_kwargs(
        target,
        [{"role": "user", "content": "hi"}],
        "high",
        512,
        "auto",
        None,
        [{
            "type": "function",
            "function": {
                "name": "bad_tool",
                "description": ("first half ", "second half"),
                "parameters": {"type": "object", "properties": {}},
            },
        }],
    )

    assert kwargs["tools"][0]["function"]["description"] == "first half second half"


def test_build_remote_kwargs_deduplicates_tool_names_for_openrouter():
    client = LLMClient()
    target = client._resolve_remote_target("anthropic/claude-sonnet-4.6")

    kwargs = client._build_remote_kwargs(
        target,
        [{"role": "user", "content": "hi"}],
        "high",
        512,
        "auto",
        None,
        [
            {
                "type": "function",
                "function": {
                    "name": "dup_tool",
                    "description": "first",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "dup_tool",
                    "description": "second",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ],
    )

    assert [tool["function"]["name"] for tool in kwargs["tools"]] == ["dup_tool"]
    assert kwargs["tools"][0]["function"]["description"] == "first"


def test_openrouter_reasoning_returned_by_default_and_env_disables(monkeypatch):
    client = LLMClient()
    monkeypatch.setattr(client, "_get_supported_parameters", lambda _model_id: None)
    target = client._resolve_remote_target("anthropic/claude-sonnet-4.6")

    monkeypatch.delenv("OUROBOROS_RETURN_REASONING", raising=False)
    default_kwargs = client._build_remote_kwargs(
        target,
        [{"role": "user", "content": "hi"}],
        "high",
        512,
        "auto",
        None,
        None,
    )

    assert default_kwargs["extra_body"]["reasoning"] == {"effort": "high", "exclude": False}

    monkeypatch.setenv("OUROBOROS_RETURN_REASONING", "false")
    disabled_kwargs = client._build_remote_kwargs(
        target,
        [{"role": "user", "content": "hi"}],
        "high",
        512,
        "auto",
        None,
        None,
    )

    assert disabled_kwargs["extra_body"]["reasoning"] == {"effort": "high", "exclude": True}

    monkeypatch.setenv("OUROBOROS_RETURN_REASONING", "")
    empty_disabled_kwargs = client._build_remote_kwargs(
        target,
        [{"role": "user", "content": "hi"}],
        "high",
        512,
        "auto",
        None,
        None,
    )

    assert empty_disabled_kwargs["extra_body"]["reasoning"] == {"effort": "high", "exclude": True}


def test_non_openrouter_payload_strips_reasoning_roundtrip_metadata(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    client = LLMClient()
    messages = [
        {"role": "user", "content": "inspect"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
            "reasoning": "read first",
            "reasoning_details": [{"type": "reasoning.text", "text": "read first"}],
            "response_id": "gen-123",
        },
    ]

    kwargs = client._build_remote_kwargs(
        client._resolve_remote_target("openai::gpt-5.2"),
        messages,
        "medium",
        512,
        "auto",
        None,
        None,
    )

    assistant_msg = kwargs["messages"][1]
    assert "reasoning" not in assistant_msg
    assert "reasoning_details" not in assistant_msg
    assert "response_id" not in assistant_msg
    assert messages[1]["reasoning_details"] == [{"type": "reasoning.text", "text": "read first"}]


def test_openrouter_payload_keeps_full_details_without_duplicate_flat_reasoning(monkeypatch):
    client = LLMClient()
    monkeypatch.setattr(client, "_get_supported_parameters", lambda _model_id: None)
    messages = [
        {"role": "user", "content": "inspect"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
            "reasoning": "read first",
            "reasoning_details": [{"type": "reasoning.text", "text": "read first"}],
            "response_id": "gen-123",
        },
    ]

    kwargs = client._build_remote_kwargs(
        client._resolve_remote_target("anthropic/claude-sonnet-4.6"),
        messages,
        "medium",
        512,
        "auto",
        None,
        None,
    )

    assistant_msg = kwargs["messages"][1]
    assert "reasoning" not in assistant_msg
    assert assistant_msg["reasoning_details"] == [{"type": "reasoning.text", "text": "read first"}]
    assert assistant_msg["response_id"] == "gen-123"
    assert messages[1]["reasoning"] == "read first"


def test_system_message_placement_demotes_late_notices_preserving_tool_adjacency():
    client = LLMClient()
    messages = [
        {"role": "system", "content": "authoritative"},
        {"role": "user", "content": "start"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        },
        {"role": "system", "content": "late notice"},
        {"role": "tool", "tool_call_id": "call-1", "content": "result"},
        {"role": "user", "content": "continue"},
    ]

    normalized = client._normalize_system_message_placement(messages)

    assert [m["role"] for m in normalized] == ["system", "user", "assistant", "tool", "user", "user"]
    assert normalized[0]["content"] == "authoritative"
    assert normalized[3]["role"] == "tool"
    assert normalized[4]["content"].startswith("[SYSTEM NOTICE]\nlate notice")


def test_build_remote_kwargs_never_sends_non_leading_system_to_strict_providers(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://compatible.example/v1")
    client = LLMClient()
    target = client._resolve_remote_target("openai-compatible::qwen-test")

    kwargs = client._build_remote_kwargs(
        target,
        [
            {"role": "system", "content": "root"},
            {"role": "user", "content": "start"},
            {"role": "system", "content": "late"},
        ],
        "medium",
        512,
        "auto",
        None,
        None,
    )

    assert [m["role"] for m in kwargs["messages"]] == ["system", "user", "user"]
    assert kwargs["messages"][2]["content"].startswith("[SYSTEM NOTICE]\nlate")


def test_openrouter_reasoning_details_disable_provider_fallbacks(monkeypatch):
    """A SEALED artifact (here an encrypted block on ``z-ai/glm`` — the original
    GLM->Claude cross-family signature bug) keeps the conservative
    ``allow_fallbacks=false`` pin, so an endpoint-bound artifact cannot silently fail
    over to a sibling provider. Readable artifacts stay failover-eligible — see
    ``test_portable_reasoning_replay_stays_failover_eligible``."""
    client = LLMClient()
    monkeypatch.setattr(client, "_get_supported_parameters", lambda _model_id: None)
    messages = [
        {"role": "user", "content": "inspect"},
        {
            "role": "assistant",
            "content": "thinking",
            "reasoning_details": [{"type": "reasoning.encrypted", "data": "sig"}],
        },
    ]

    kwargs = client._build_remote_kwargs(
        client._resolve_remote_target("z-ai/glm-4.6"),
        messages,
        "medium",
        512,
        "auto",
        None,
        None,
    )

    assert kwargs["extra_body"]["provider"]["allow_fallbacks"] is False
    assert kwargs["messages"][1]["reasoning_details"] == [{"type": "reasoning.encrypted", "data": "sig"}]


def test_unverified_family_signed_reasoning_block_keeps_pin(monkeypatch):
    """The pin sees CONTENT blocks, not just top-level ``reasoning_details``: a
    non-roster family carrying a SIGNED thinking block with NO ``reasoning_details``
    must STILL be pinned, else an endpoint-bound signature could fail over to a sibling
    provider through a non-``reasoning_details`` artifact."""
    client = LLMClient()
    monkeypatch.setattr(client, "_get_supported_parameters", lambda _model_id: None)
    messages = [
        {"role": "user", "content": "inspect"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "private", "signature": "sig"},
                {"type": "text", "text": "answer"},
            ],
        },
    ]

    kwargs = client._build_remote_kwargs(
        client._resolve_remote_target("z-ai/glm-4.6"),
        messages,
        "medium",
        512,
        "auto",
        None,
        None,
    )

    assert kwargs["extra_body"]["provider"]["allow_fallbacks"] is False


_SIGNED_TEXT = [{"type": "reasoning.text", "text": "t", "signature": "sig"}]
_PLAIN_TEXT = [{"type": "reasoning.text", "text": "t"}]


def _replay_assistant_turn(**extra):
    return [
        {"role": "user", "content": "inspect"},
        {"role": "assistant", "content": "thinking", **extra},
    ]


def _dispatch_provider_block(monkeypatch, model, messages):
    client = LLMClient()
    monkeypatch.setattr(client, "_get_supported_parameters", lambda _model_id: None)
    kwargs = client._build_remote_kwargs(
        client._resolve_remote_target(model),
        messages,
        "medium",
        512,
        "auto",
        None,
        None,
    )
    return kwargs, kwargs["extra_body"].get("provider", {})


@pytest.mark.parametrize("model,details", [
    # Roster-vouched families: their SIGNED artifacts replay across sibling endpoints.
    ("anthropic/claude-sonnet-4.6", _SIGNED_TEXT),
    # Shape-first: an UNSIGNED readable artifact is portable for EVERY family — the
    # issue #468 case (a deepseek run pinned to one 429ing endpoint with 30 healthy ones).
    ("deepseek/deepseek-v4-flash-0731", _PLAIN_TEXT),
    ("openai/gpt-5.5", _PLAIN_TEXT),
])
def test_portable_reasoning_replay_stays_failover_eligible(monkeypatch, model, details):
    """A replayed artifact that is NOT sealed must never pin ``allow_fallbacks=false``:
    same-model provider failover keeps continuity and stays eligible under an upstream
    rate-limit. The anthropic cache route still pins ``require_parameters``; the others
    add no provider block at all. The replayed reasoning is preserved either way."""
    kwargs, provider = _dispatch_provider_block(
        monkeypatch, model, _replay_assistant_turn(reasoning_details=details),
    )

    assert "allow_fallbacks" not in provider  # same-model provider failover stays eligible
    if model.startswith("anthropic/"):
        assert provider.get("require_parameters") is True
    assert kwargs["messages"][1]["reasoning_details"] == details


def test_bare_response_id_no_longer_pins_the_provider(monkeypatch):
    """``response_id`` is stamped on EVERY OpenRouter response, so treating it as a
    replay artifact pinned every round after the first — for a transcript carrying no
    reasoning at all. It is an identifier, not an artifact: no pin (issue #468)."""
    _kwargs, provider = _dispatch_provider_block(
        monkeypatch, "deepseek/deepseek-v4-flash-0731",
        _replay_assistant_turn(response_id="gen-1"),
    )

    assert "allow_fallbacks" not in provider


def test_openai_encrypted_reasoning_pins_the_provider(monkeypatch):
    """Field 2026-07 (gpt-5.6-sol over 3x OpenAI + 2x Azure): replayed ENCRYPTED items
    answered "The encrypted content for item rs_... could not be ..." with a 400 after
    429-driven reroutes and killed benchmark waves. The reactive reroute path already
    stripped for openai/*; the proactive dispatch pin used to let it through. Both now
    read the same artifact-shape truth, so openai/* encrypted reasoning pins."""
    _kwargs, provider = _dispatch_provider_block(
        monkeypatch, "openai/gpt-5.5",
        _replay_assistant_turn(
            reasoning_details=[{"type": "reasoning.encrypted", "data": "rs_blob"}],
        ),
    )

    assert provider["allow_fallbacks"] is False


@pytest.mark.parametrize("model,pinned", [
    ("openai/gpt-5.5", True),
    ("google/gemini-3.5-flash", False),
])
def test_mixed_artifacts_seal_on_the_worst_form(monkeypatch, model, pinned):
    """A transcript is sealed if ANY carried artifact is — a readable summary sitting
    next to an encrypted blob does not make the turn replayable. The roster still
    vouches every form for its own families."""
    _kwargs, provider = _dispatch_provider_block(
        monkeypatch, model,
        _replay_assistant_turn(reasoning_details=[
            {"type": "reasoning.summary", "summary": "s"},
            {"type": "reasoning.encrypted", "data": "blob"},
        ]),
    )

    assert (provider.get("allow_fallbacks") is False) is pinned


def test_body_error_reroute_preserves_reasoning_for_portable_family():
    """On a TRANSIENT 200-body provider error (the rate-limit reroute path the failover
    exists for), a verified-portable family KEEPS its replayed reasoning across the
    same-model sibling-provider switch (the signature is portable), while an unverified
    family still strips. The 400 signature-REJECTION path strips for every family."""
    def _mk(model):
        return {
            "model": model,
            "messages": [
                {"role": "assistant", "reasoning_details": [{"type": "reasoning.text", "signature": "s"}]},
                {"role": "user", "content": "hi"},
            ],
            "extra_body": {"provider": {}},
        }

    inst = LLMClient.__new__(LLMClient)
    target = {"supports_openrouter_extensions": True}

    # transient body-error path (allow_portable_reasoning=True): portable family preserved
    portable = inst._reroute_same_model_kwargs(
        target, _mk("google/gemini-3.5-flash"), allow_portable_reasoning=True
    )
    assert portable is not None
    assert LLMClient._has_replayed_reasoning_metadata(portable["messages"]) is True

    # transient body-error path: unverified family still strips
    unverified = inst._reroute_same_model_kwargs(
        target, _mk("z-ai/glm-4.6"), allow_portable_reasoning=True
    )
    assert LLMClient._has_replayed_reasoning_metadata(unverified["messages"]) is False

    # 400 signature-rejection path (default allow_portable_reasoning=False): strips even portable
    sig400 = inst._reroute_same_model_kwargs(target, _mk("google/gemini-3.5-flash"))
    assert LLMClient._has_replayed_reasoning_metadata(sig400["messages"]) is False


def test_body_error_reroute_preserves_plain_reasoning_for_any_family():
    """The rate-limit reroute keeps an UNSIGNED readable artifact for a non-roster
    family too — its portability is a property of the artifact, not of the vendor
    (issue #468). The sticky session key is still rotated: replaying the old
    ``session_id`` would land the retry back on the endpoint that just 429'd."""
    inst = LLMClient.__new__(LLMClient)
    kwargs = {
        "model": "deepseek/deepseek-v4-flash-0731",
        "messages": [
            {"role": "assistant", "reasoning_details": [{"type": "reasoning.text", "text": "t"}]},
            {"role": "user", "content": "hi"},
        ],
        "extra_body": {"provider": {}, "session_id": "ouroboros-session-old"},
    }

    out = inst._reroute_same_model_kwargs(
        {"supports_openrouter_extensions": True}, kwargs, allow_portable_reasoning=True,
    )

    assert out is not None
    assert out["messages"][0]["reasoning_details"] == [{"type": "reasoning.text", "text": "t"}]
    assert out["extra_body"]["session_id"] != "ouroboros-session-old"
    assert out["extra_body"]["session_id"].startswith("ouroboros-session-")


def test_openrouter_signature_error_retries_once_with_reasoning_stripped(monkeypatch):
    client = LLMClient()
    target = client._resolve_remote_target("google/gemini-3.5-flash")
    # The sending composition (``openrouter_chat_routing``) records that the sealed-reasoning host pin alone
    # asked for allow_fallbacks=False; only such a pin is dropped by the stripped retry (#4951).
    target["_routing_provenance"] = {"allow_fallbacks": "host_pin"}
    kwargs = {
        "model": "google/gemini-3.5-flash",
        "extra_body": {"provider": {"allow_fallbacks": False}},
        "messages": [
            {"role": "user", "content": "inspect"},
            {
                "role": "assistant",
                "content": "thinking",
                "reasoning": "private",
                "reasoning_details": [{"type": "reasoning.encrypted", "data": "sig"}],
                "response_id": "gen-1",
            },
        ],
    }
    calls = []

    class _Resp:
        def model_dump(self):
            return {"choices": [{"message": {"content": "ok"}}], "usage": {}}

    def fake_create(**call_kwargs):
        calls.append(call_kwargs)
        if len(calls) == 1:
            raise RuntimeError("400 INVALID_ARGUMENT: Corrupted thought signature")
        return _Resp()

    resp = client._create_chat_completion_with_retries(fake_create, kwargs, target)

    assert resp.model_dump()["choices"][0]["message"]["content"] == "ok"
    assert len(calls) == 2
    retried_assistant = calls[1]["messages"][1]
    assert "reasoning" not in retried_assistant
    assert "reasoning_details" not in retried_assistant
    assert "response_id" not in retried_assistant
    assert "extra_body" not in calls[1]


def test_openrouter_encrypted_reasoning_item_error_triggers_same_strip_retry():
    """gpt-5-style 400s about encrypted reasoning items replayed from the
    transcript must reuse the existing strip-and-retry (same model, once)."""
    client = LLMClient()
    target = client._resolve_remote_target("openai/gpt-5.5")
    kwargs = {
        "model": "openai/gpt-5.5",
        "extra_body": {"provider": {"allow_fallbacks": False}},
        "messages": [
            {"role": "user", "content": "inspect"},
            {
                "role": "assistant",
                "content": "thinking",
                "reasoning": "private",
                "reasoning_details": [{"type": "reasoning.encrypted", "data": "rs_abc"}],
                "response_id": "gen-2",
            },
        ],
    }
    calls = []

    class _Resp:
        def model_dump(self):
            return {"choices": [{"message": {"content": "ok"}}], "usage": {}}

    def fake_create(**call_kwargs):
        calls.append(call_kwargs)
        if len(calls) == 1:
            raise RuntimeError(
                "Error code: 400 - Could not load the encrypted content for item rs_abc."
            )
        return _Resp()

    resp = client._create_chat_completion_with_retries(fake_create, kwargs, target)

    assert resp.model_dump()["choices"][0]["message"]["content"] == "ok"
    assert len(calls) == 2
    retried_assistant = calls[1]["messages"][1]
    assert "reasoning" not in retried_assistant
    assert "reasoning_details" not in retried_assistant
    assert "response_id" not in retried_assistant


def test_openrouter_gemini_preserves_message_cache_blocks_and_strips_tool_cache(monkeypatch):
    client = LLMClient()
    monkeypatch.setattr(client, "_get_supported_parameters", lambda _model_id: None)
    messages = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "stable", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                {"type": "text", "text": "dynamic"},
            ],
        },
        {"role": "user", "content": "hi"},
    ]
    tools = [{
        "type": "function",
        "function": {
            "name": "alpha_tool",
            "description": "a",
            "parameters": {"type": "object", "properties": {}},
        },
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
    }]

    kwargs = client._build_remote_kwargs(
        client._resolve_remote_target("google/gemini-3.5-flash"),
        messages,
        "medium",
        512,
        "auto",
        None,
        tools,
    )

    assert isinstance(kwargs["messages"][0]["content"], list)
    # v6.69.0: ttl passthrough is ROUTE-GATED — anthropic/* keeps a valid
    # "5m"/"1h" ttl, while the Gemini route collapses to the bare marker
    # (its explicit cache documents no ttl field; an unknown field risks a
    # hard 400). Anthropic-route behavior is pinned in
    # tests/test_review_prompt_caching.py.
    assert kwargs["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in kwargs["tools"][0]
    assert messages[0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert tools[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

    messages = [
        {"role": "tool", "tool_call_id": "call-1", "content": [
            {"type": "text", "text": "cached result", "cache_control": {"type": "ephemeral"}},
        ]},
        {"role": "user", "content": [
            {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}},
        ]},
    ]

    tool_schema = {
        "type": "function",
        "function": {"name": "alpha_tool", "description": "a", "parameters": {"type": "object"}},
        "cache_control": {"type": "ephemeral"},
    }
    or_target = client._resolve_remote_target("x-ai/grok-4")
    kwargs = client._build_remote_kwargs(
        or_target,
        messages,
        "medium",
        512,
        "auto",
        None,
        [dict(tool_schema)],
    )

    assert kwargs["messages"][0]["content"] == "cached result"
    assert "cache_control" not in kwargs["messages"][1]["content"][0]
    assert "cache_control" not in kwargs["tools"][0]
    # An unsupported OpenRouter family gains no marker at the send-time finalizer either.
    assert client._normalize_payload_cache_ttl(or_target, kwargs) is None
    assert "cache_control" not in kwargs["tools"][0]
    assert "cache_control" in messages[0]["content"][0]
    assert "cache_control" in messages[1]["content"][0]

    # OpenAI on OpenRouter keeps the message markers (OpenRouter translates them to
    # prompt_cache_breakpoint on GPT-5.6+); tools and TTLs still gain nothing.
    or_target = client._resolve_remote_target("openai/gpt-4.1")
    kwargs = client._build_remote_kwargs(or_target, messages, "medium", 512, "auto", None, [dict(tool_schema)])
    assert kwargs["messages"][0]["content"][0] == {"type": "text", "text": "cached result",
                                                   "cache_control": {"type": "ephemeral"}}
    assert kwargs["messages"][1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in kwargs["tools"][0]
    assert client._normalize_payload_cache_ttl(or_target, kwargs) == "default"
    assert "cache_control" not in kwargs["tools"][0]

    kwargs = client._build_remote_kwargs(
        or_target,
        [{"role": "user", "content": "hi"}],
        "medium",
        512,
        "auto",
        None,
        [{
            "type": "function",
            "function": {
                "name": "schema_tool",
                "description": "schema property collision",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cache_control": {"type": "string"},
                    },
                },
            },
        }],
    )
    assert client._normalize_payload_cache_ttl(or_target, kwargs) is None


def test_build_anthropic_tools_deduplicates_tool_names():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "dup_tool",
                "description": "first",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "dup_tool",
                "description": "second",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]

    anthropic_tools = LLMClient._build_anthropic_tools(tools)

    assert anthropic_tools == [
        {
            "name": "dup_tool",
            "description": "first",
            "input_schema": {"type": "object", "properties": {}},
        }
    ]
    sorted_tools = [
        {"type": "function", "function": {"name": "zeta_tool", "description": "z", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "alpha_tool", "description": "a", "parameters": {"type": "object"}}},
    ]

    anthropic_tools = LLMClient._build_anthropic_tools(sorted_tools)

    assert [tool["name"] for tool in anthropic_tools] == ["alpha_tool", "zeta_tool"]
    # v6.77.0: the builder no longer marks anything — the send-time payload finalizer is
    # the single home for cache markers (end-to-end lock:
    # test_chat_anthropic_sends_tool_cache_control_without_ttl).
    assert all("cache_control" not in tool for tool in anthropic_tools)


def test_chat_anthropic_sends_tool_cache_control_without_ttl(monkeypatch):
    from types import SimpleNamespace
    import requests

    # Pinned under the explicit 'default' global TTL: this golden is about the
    # finalizer's marker placement, not the global-override stamping (which has
    # its own goldens in test_review_prompt_caching.py).
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "default")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    captured = {}
    fake_response = SimpleNamespace(
        raise_for_status=lambda: None,
        status_code=200,
        json=lambda: {"content": [{"type": "text", "text": "ok"}], "usage": {}},
    )
    monkeypatch.setattr(
        requests,
        "post",
        lambda _url, headers=None, json=None, timeout=None: (
            captured.update({"payload": json}) or fake_response
        ),
    )
    client = LLMClient()
    message, usage = client._chat_anthropic(
        client._resolve_remote_target("anthropic::claude-sonnet-4.6"),
        [{"role": "user", "content": "hi"}],
        [
            {"type": "function", "function": {"name": "zeta_tool", "description": "z", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "alpha_tool", "description": "a", "parameters": {"type": "object"}}},
        ],
        "medium",
        128,
        "auto",
    )

    assert message["content"] == "ok"
    assert [tool["name"] for tool in captured["payload"]["tools"]] == ["alpha_tool", "zeta_tool"]
    assert captured["payload"]["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "ttl" not in captured["payload"]["tools"][-1]["cache_control"]
    assert usage["prompt_cache_ttl"] == "default"


def test_resolve_anthropic_target_normalizes_direct_model(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")

    target = LLMClient()._resolve_remote_target("anthropic::claude-sonnet-4.6")

    assert target["provider"] == "anthropic"
    assert target["resolved_model"] == "claude-sonnet-4-6"
    assert target["usage_model"] == "anthropic/claude-sonnet-4-6"
    assert target["base_url"] == "https://api.anthropic.com/v1"


def test_normalize_anthropic_response_maps_tool_use(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")

    client = LLMClient()
    target = client._resolve_remote_target("anthropic::claude-sonnet-4-6")
    message, usage = client._normalize_anthropic_response(
        {
            "content": [
                {"type": "text", "text": "Working on it."},
                {"type": "tool_use", "id": "toolu_1", "name": "echo_tool", "input": {"text": "hello"}},
            ],
            "usage": {
                "input_tokens": 11,
                "output_tokens": 7,
                "cache_read_input_tokens": 3,
                "cache_creation_input_tokens": 2,
            },
        },
        target,
    )

    assert message["content"] == "Working on it."
    assert message["tool_calls"][0]["function"]["name"] == "echo_tool"
    assert message["tool_calls"][0]["function"]["arguments"] == '{"text": "hello"}'
    assert usage["provider"] == "anthropic"
    assert usage["resolved_model"] == "anthropic/claude-sonnet-4-6"
    assert usage["cached_tokens"] == 3
    assert usage["cache_write_tokens"] == 2
    # v6.77.0: Anthropic EXCLUDES cache reads/writes from input_tokens, while every
    # prompt_tokens consumer (pricing's regular_input subtraction, cache_hit_rate, the
    # route calibration ratio) assumes the OpenAI-semantics TOTAL input.
    assert usage["prompt_tokens"] == 11 + 3 + 2
    assert usage["prompt_tokens"] - usage["cached_tokens"] - usage["cache_write_tokens"] == 11
    assert usage.get("cost") is None
    assert usage.get("cost_estimated") is None
    assert usage.get("cost_final") is False


def test_build_anthropic_messages_preserves_system_blocks_and_cache_control(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")

    client = LLMClient()
    system_blocks, anthropic_messages = client._build_anthropic_messages([
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "stable", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                {"type": "text", "text": "dynamic"},
            ],
        },
        {"role": "user", "content": "hi"},
    ])

    assert system_blocks == [
        # v6.69.0: a provider-valid caller ttl survives on the direct
        # Anthropic lane (the 1h tier is GA on the Messages API).
        {"type": "text", "text": "stable", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
        {"type": "text", "text": "dynamic"},
    ]
    assert anthropic_messages == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]


def test_resolve_openai_compatible_target_prefers_dedicated_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "legacy-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://legacy.example/v1")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "compat-key")
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://compat.example/v1")

    target = LLMClient()._resolve_remote_target("openai-compatible::meta-llama/compatible")

    assert target["provider"] == "openai-compatible"
    assert target["api_key"] == "compat-key"
    assert target["base_url"] == "https://compat.example/v1"
    assert target["usage_model"] == "openai-compatible/meta-llama/compatible"


def test_resolve_cloudru_target_uses_default_base_url(monkeypatch):
    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_API_KEY", "cloudru-key")
    monkeypatch.delenv("CLOUDRU_FOUNDATION_MODELS_BASE_URL", raising=False)

    target = LLMClient()._resolve_remote_target("cloudru::giga-model")

    assert target["provider"] == "cloudru"
    assert target["api_key"] == "cloudru-key"
    assert target["base_url"] == "https://foundation-models.api.cloud.ru/v1"
    assert target["usage_model"] == "cloudru/giga-model"


@pytest.mark.parametrize(("region", "expected_base_url"), [
    ("", "https://api.minimax.io/v1"),
    ("global_en", "https://api.minimax.io/v1"),
    ("CN_ZH", "https://api.minimaxi.com/v1"),
])
def test_resolve_minimax_target_uses_regional_endpoint(monkeypatch, region, expected_base_url):
    monkeypatch.setenv("MINIMAX_API_KEY", "minimax-key")
    if region:
        monkeypatch.setenv("MINIMAX_REGION", region)
    else:
        monkeypatch.delenv("MINIMAX_REGION", raising=False)

    target = LLMClient()._resolve_remote_target("minimax::MiniMax-M3")

    assert target["provider"] == "minimax"
    assert target["resolved_model"] == "MiniMax-M3"
    assert target["usage_model"] == "minimax/MiniMax-M3"
    assert target["api_key"] == "minimax-key"
    assert target["base_url"] == expected_base_url
    assert target["supports_openrouter_extensions"] is False


def test_resolve_gigachat_target_uses_defaults(monkeypatch):
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "giga-creds")
    monkeypatch.delenv("GIGACHAT_SCOPE", raising=False)
    monkeypatch.delenv("GIGACHAT_BASE_URL", raising=False)
    monkeypatch.delenv("GIGACHAT_VERIFY_SSL_CERTS", raising=False)

    target = LLMClient()._resolve_remote_target("gigachat::GigaChat-2-Max")

    assert target["provider"] == "gigachat"
    assert target["api_key"] == "giga-creds"
    assert target["scope"] == "GIGACHAT_API_PERS"
    assert target["base_url"] == "https://api.giga.chat/v1"
    assert target["verify_ssl_certs"] is True
    assert target["usage_model"] == "gigachat/GigaChat-2-Max"


def test_resolve_gigachat_target_honors_overrides(monkeypatch):
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "giga-creds")
    monkeypatch.setenv("GIGACHAT_SCOPE", "GIGACHAT_API_CORP")
    monkeypatch.setenv("GIGACHAT_BASE_URL", "https://giga.example/api/v1")
    monkeypatch.setenv("GIGACHAT_VERIFY_SSL_CERTS", "false")

    target = LLMClient()._resolve_remote_target("gigachat::GigaChat")

    assert target["scope"] == "GIGACHAT_API_CORP"
    assert target["base_url"] == "https://giga.example/api/v1"
    assert target["verify_ssl_certs"] is False


def test_normalize_remote_response_keeps_direct_openai_cost_unknown(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")

    client = LLMClient()
    target = client._resolve_remote_target("openai::gpt-5.2")
    message, usage = client._normalize_remote_response(
        {
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "prompt_tokens_details": {"cached_tokens": 10, "cache_write_tokens": 5},
            },
        },
        target,
    )

    assert message["content"] == "ok"
    assert usage["provider"] == "openai"
    assert usage["resolved_model"] == "openai/gpt-5.2"
    assert usage["cached_tokens"] == 10
    assert usage["cache_write_tokens"] == 5
    assert usage.get("cost") is None
    assert usage.get("cost_estimated") is None
    assert usage.get("cost_final") is False


def test_normalize_remote_response_preserves_reasoning_and_response_id():
    client = LLMClient()
    target = client._resolve_remote_target("anthropic/claude-sonnet-4.6")
    message, usage = client._normalize_remote_response(
        {
            "id": "gen-123",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
                    "reasoning": "look up the file",
                    "reasoning_details": [{"type": "reasoning.text", "text": "look up the file"}],
                },
            }],
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "response_finish_reason": "provider-fake",
                "response_provider": "provider-secret",
            },
        },
        target,
        skip_cost_fetch=True,
    )

    assert message["response_id"] == "gen-123"
    assert message["reasoning"] == "look up the file"
    assert message["reasoning_details"] == [{"type": "reasoning.text", "text": "look up the file"}]
    assert usage["provider"] == "openrouter"
    assert "response_finish_reason" not in usage
    assert "response_provider" not in usage


def test_build_anthropic_messages_rejects_tool_result_without_tool_call_id(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")

    client = LLMClient()

    with pytest.raises(ValueError, match="tool_call_id"):
        client._build_anthropic_messages([
            {"role": "user", "content": "hi"},
            {"role": "tool", "content": "done"},
        ])


def test_body_error_reroute_strips_reasoning_for_openai_family():
    """Field 2026-07: OpenAI encrypted-reasoning items are NOT reliably portable
    across OpenRouter sibling upstreams (gpt-5.6-sol on 3x OpenAI + 2x Azure:
    'The encrypted content for item rs_... could not be ...' 400s after
    429-reroutes killed benchmark waves). The transient reroute therefore strips
    for openai/* as it did before v6.49.0; Anthropic/Gemini preserve is pinned by
    test_body_error_reroute_preserves_reasoning_for_portable_family."""
    inst = LLMClient.__new__(LLMClient)
    target = {"supports_openrouter_extensions": True}
    kwargs = {
        "model": "openai/gpt-5.6-sol",
        "messages": [
            {"role": "assistant", "reasoning_details": [{"type": "reasoning.text", "signature": "s"}]},
            {"role": "user", "content": "hi"},
        ],
        "extra_body": {"provider": {}},
    }
    rerouted = inst._reroute_same_model_kwargs(target, kwargs, allow_portable_reasoning=True)
    assert rerouted is not None
    assert LLMClient._has_replayed_reasoning_metadata(rerouted["messages"]) is False


def _encrypted_400_kwargs():
    return {
        "model": "openai/gpt-5.6-sol",
        "extra_body": {"provider": {}},
        "messages": [
            {"role": "user", "content": "inspect"},
            {
                "role": "assistant",
                "content": "prior",
                "reasoning_details": [{"type": "reasoning.encrypted", "data": "blob"}],
                "response_id": "resp-1",
            },
        ],
    }


def test_encrypted_body_error_400_strips_and_retries_once():
    """An encrypted-reasoning 400 arriving in the BODY of an HTTP-200 gets the same
    one-shot strip-and-retry as the exception path, instead of surfacing as a
    permanent bad_request that kills the task (body-error hole open since v6.36.0)."""
    client = LLMClient()
    target = client._resolve_remote_target("openai/gpt-5.6-sol")
    calls = []

    class _ErrResp:
        def model_dump(self):
            return {"error": {"code": 400, "message": (
                "The encrypted content for item rs_abc123 could not be verified"
            )}, "usage": {}}

    class _OkResp:
        def model_dump(self):
            return {"choices": [{"message": {"content": "ok"}}], "usage": {}}

    def fake_create(**call_kwargs):
        calls.append(call_kwargs)
        return _ErrResp() if len(calls) == 1 else _OkResp()

    resp = client._create_chat_completion_with_retries(
        fake_create, _encrypted_400_kwargs(), target
    )
    assert resp.model_dump()["choices"][0]["message"]["content"] == "ok"
    assert len(calls) == 2
    assert LLMClient._has_replayed_reasoning_metadata(calls[1]["messages"]) is False


def test_genuine_400_body_error_is_not_strip_retried():
    """A non-encrypted bad_request body error must NOT trigger the strip-retry:
    it stays a single send whose typed permanent classification is preserved."""
    client = LLMClient()
    target = client._resolve_remote_target("openai/gpt-5.6-sol")
    calls = []

    class _ErrResp:
        def model_dump(self):
            return {"error": {"code": 400, "message": "Invalid request: bad tool schema"}, "usage": {}}

    def fake_create(**call_kwargs):
        calls.append(call_kwargs)
        return _ErrResp()

    resp = client._create_chat_completion_with_retries(
        fake_create, _encrypted_400_kwargs(), target
    )
    assert resp.model_dump().get("error", {}).get("code") == 400
    assert len(calls) == 1


# --- issue #468: shape-first sealed-reasoning classification -------------------

def _sealed(details=None, content=None, model="z-ai/glm-4.6", **extra):
    from ouroboros.reasoning_artifacts import transcript_has_sealed_reasoning

    msg = {"role": "assistant", **extra}
    if details is not None:
        msg["reasoning_details"] = details
    if content is not None:
        msg["content"] = content
    return transcript_has_sealed_reasoning([{"role": "user", "content": "q"}, msg], model)


@pytest.mark.parametrize("kwargs,expected", [
    # --- portable for EVERY family: readable text carries no endpoint binding ---
    ({"details": [{"type": "reasoning.text", "text": "t"}]}, False),
    ({"details": [{"type": "reasoning.summary", "summary": "s"}]}, False),
    # A sidecar ``data`` on a READABLE type must not seal: opaqueness is a property
    # of the TYPE. Reading it as "has data => opaque" is how #468 comes back dressed up.
    ({"details": [{"type": "reasoning.text", "text": "t", "data": "x"}]}, False),
    # ``None``/``""`` is how providers spell "unsigned" on a readable artifact.
    ({"details": [{"type": "reasoning.text", "text": "t", "signature": None}]}, False),
    ({"details": [{"type": "reasoning.text", "text": "t", "signature": ""}]}, False),
    ({"details": [{"type": "reasoning.text", "text": "t", "signature": "  "}]}, False),
    ({"content": [{"type": "thinking", "thinking": "p"}]}, False),
    ({"content": [{"type": "reasoning", "text": "p"}]}, False),
    ({"reasoning": "plain chain of thought"}, False),
    ({"reasoning_content": "plain chain of thought"}, False),
    ({"response_id": "gen-1"}, False),  # an identifier is not an artifact (Q3)
    ({}, False),
    # Non-string truthy flat reasoning fields are unrecognized shapes => fail-closed.
    ({"reasoning": {"weird": "dict"}}, True),
    # FALSY-present reasoning_details is the common JSON idiom for "no reasoning at
    # all" — NOT an artifact. Sealing it would pin transcripts with zero reasoning
    # (the response_id bug class); parity with the presence predicate's truthiness.
    ({"details": {}}, False),
    ({"details": ""}, False),
    ({"details": 0}, False),
    ({"details": False}, False),
    ({"reasoning_details": None}, False),  # explicit present-null via **extra
])
def test_sealed_classifier_single_forms(kwargs, expected):
    """One artifact form at a time, on a NON-ROSTER family, so the verdict is the
    shape's alone."""
    assert _sealed(**kwargs) is expected


@pytest.mark.parametrize(("form", "model"), [
    pytest.param({"details": [{"type": "reasoning.encrypted", "data": "blob"}]}, "anthropic/claude-sonnet-4.6", id='form0-anthropic/claude-sonnet-4.6'),
    pytest.param({"details": [{"type": "reasoning.encrypted", "data": "blob"}]}, "Anthropic/Claude-Opus-5", id='form0-Anthropic/Claude-Opus-5'),
    pytest.param({"details": [{"type": "reasoning.text", "text": "t", "signature": "sig"}]}, "google/gemini-3.5-flash", id='form1-google/gemini-3.5-flash'),
    pytest.param({"details": [{"type": "reasoning.unknown_future"}]}, "~google/gemini-3.5-flash", id='form2-~google/gemini-3.5-flash'),
    pytest.param({"content": [{"type": "redacted_thinking", "data": "blob"}]}, " anthropic/claude-opus-5 ", id='form3- anthropic/claude-opus-5 '),
])
def test_signed_portable_roster_vouches_every_opaque_form(model, form):
    """The roster is the SECOND axis and it vouches ALL non-plain forms for its
    families — exactly the exemption they held before the classifier, so their
    same-model failover behavior is byte-for-byte unchanged. Model ids are
    normalized (leading ``~``, surrounding whitespace) before the prefix test."""
    assert _sealed(model=model, **form) is False


def test_sealed_classifier_ignores_malformed_transcript_entries():
    from ouroboros.reasoning_artifacts import transcript_has_sealed_reasoning

    assert transcript_has_sealed_reasoning([], "z-ai/glm-4.6") is False
    assert transcript_has_sealed_reasoning(["not-a-dict", None], "z-ai/glm-4.6") is False
    assert transcript_has_sealed_reasoning(
        ["not-a-dict", {"reasoning_details": [{"type": "reasoning.encrypted"}]}],
        "z-ai/glm-4.6",
    ) is True


def test_sealed_artifact_label_is_a_bounded_vocabulary():
    """The label rides into usage telemetry, so it must come from a closed host-owned
    set — never provider-controlled text."""
    from ouroboros.reasoning_artifacts import sealed_reasoning_artifact

    cases = {
        "encrypted": [{"type": "reasoning.encrypted", "data": "b"}],
        "signed_text": [{"type": "reasoning.text", "signature": "s"}],
        "unknown_type": [{"type": "reasoning.mystery"}],
        "reasoning_details_malformed": "not-a-list",
    }
    for label, details in cases.items():
        assert sealed_reasoning_artifact(
            [{"role": "assistant", "reasoning_details": details}], "z-ai/glm-4.6",
        ) == label
    assert sealed_reasoning_artifact(
        [{"role": "assistant", "content": [{"type": "redacted_thinking"}]}], "z-ai/glm-4.6",
    ) == "redacted_thinking"


# --- issue #468: gap-merge against the owner provider policy -------------------

@pytest.mark.parametrize("details,expect_pin", [
    ([{"type": "reasoning.encrypted", "data": "blob"}], True),
    ([{"type": "reasoning.text", "text": "t"}], False),
])
def test_owner_allow_fallbacks_policy_loses_only_to_a_sealed_pin(monkeypatch, details, expect_pin):
    """The owner's ``OUROBOROS_OR_PROVIDER`` resilience policy is honored unless the
    continuity pin would be silently overwritten into a GUARANTEED 400. A portable
    transcript has no such pin, so ``allow_fallbacks:true`` must reach the wire — that
    is the exact configuration issue #468 was filed against."""
    monkeypatch.setenv(
        "OUROBOROS_OR_PROVIDER", '{"allow_fallbacks": true, "require_parameters": true}',
    )
    _kwargs, provider = _dispatch_provider_block(
        monkeypatch, "deepseek/deepseek-v4-flash-0731",
        _replay_assistant_turn(reasoning_details=details),
    )

    assert provider["require_parameters"] is True
    assert provider["allow_fallbacks"] is (False if expect_pin else True)


# --- issue #468: pin telemetry ------------------------------------------------

def _pin_usage(model, messages, monkeypatch):
    """Drive a real send through the retry ladder and return the normalized usage."""
    client = LLMClient()
    monkeypatch.setattr(client, "_get_supported_parameters", lambda _model_id: None)
    target = client._resolve_remote_target(model)
    kwargs = client._build_remote_kwargs(
        target, messages, "medium", 512, "auto", None, None,
    )

    class _Resp:
        def model_dump(self):
            return {
                "id": "gen-1", "provider": "Fireworks",
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                          # A provider usage extension must not be able to spoof the
                          # host-owned pin fact.
                          "reasoning_pin": {"sealed": False, "artifact": "spoofed"}},
            }

    resp = client._create_chat_completion_with_retries(lambda **_kw: _Resp(), kwargs, target)
    _msg, usage = client._normalize_remote_response(
        resp.model_dump(), target, skip_cost_fetch=True,
    )
    return usage


def test_sealed_pin_is_disclosed_in_usage(monkeypatch):
    """Why same-model failover was withheld must be recoverable from the call's own
    usage record, not by excavating observability blobs (issue #468)."""
    usage = _pin_usage(
        "z-ai/glm-4.6",
        _replay_assistant_turn(
            reasoning_details=[{"type": "reasoning.encrypted", "data": "blob"}],
        ),
        monkeypatch,
    )

    assert usage["reasoning_pin"] == {"sealed": True, "artifact": "encrypted"}
    assert usage["response_provider"] == "Fireworks"


def test_portable_transcript_discloses_no_pin(monkeypatch):
    usage = _pin_usage(
        "z-ai/glm-4.6",
        _replay_assistant_turn(reasoning_details=[{"type": "reasoning.text", "text": "t"}]),
        monkeypatch,
    )

    # The spoofed provider-supplied key is popped and NOT replaced: no pin, no fact.
    assert "reasoning_pin" not in usage


def test_pin_fact_follows_the_terminal_candidate_not_the_built_one(monkeypatch):
    """The recovery ladder can strip reasoning and drop the pin. The disclosure is
    staged on send SUCCESS, so it describes what actually reached the wire — a
    build-time guess would report a pin the terminal request never carried."""
    client = LLMClient()
    monkeypatch.setattr(client, "_get_supported_parameters", lambda _model_id: None)
    target = client._resolve_remote_target("z-ai/glm-4.6")
    kwargs = client._build_remote_kwargs(
        target,
        _replay_assistant_turn(
            reasoning_details=[{"type": "reasoning.encrypted", "data": "blob"}],
        ),
        "medium", 512, "auto", None, None,
    )
    assert kwargs["extra_body"]["provider"]["allow_fallbacks"] is False

    sent = []

    class _Resp:
        def __init__(self, dump):
            self._dump = dump

        def model_dump(self):
            return self._dump

    rate_limited = {"error": {"code": 429, "message": "rate"}, "choices": None}
    healthy = {"id": "gen-2", "provider": "Nebius",
               "choices": [{"message": {"content": "ok"}}],
               "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    def fake_create(**call_kwargs):
        sent.append(call_kwargs)
        return _Resp(rate_limited if len(sent) == 1 else healthy)

    resp = client._create_chat_completion_with_retries(fake_create, kwargs, target)
    _msg, usage = client._normalize_remote_response(
        resp.model_dump(), target, skip_cost_fetch=True,
    )

    # The reroute stripped the sealed artifact and unpinned; the terminal candidate
    # carried no pin, so no pin is disclosed.
    assert len(sent) == 2
    assert "allow_fallbacks" not in sent[-1].get("extra_body", {}).get("provider", {})
    assert "reasoning_pin" not in usage


# Local-compatible leading reasoning and literal code tags.
REASONING_TARGET = {"provider": "openai-compatible", "supports_openrouter_extensions": False,
          "supports_generation_cost": False, "usage_model": "openai-compatible::qwen-stand"}


def _normalize_reasoning(content, *, provider="openai-compatible", finish="stop", **message):
    from ouroboros.llm import LLMClient

    resp = {"id": "chatcmpl-1", "choices": [{"finish_reason": finish, "message": {
        "role": "assistant", "content": content, **message}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    return LLMClient(api_key="x")._normalize_remote_response(resp, {**REASONING_TARGET, "provider": provider},
                                                             skip_cost_fetch=True)


@pytest.mark.parametrize("content,answer,reasoning", [
    ("The user asks for a sum.\n120 + 80 = 200.\n</think>\n\nThe sum is 200.", "The sum is 200.",
     "The user asks for a sum.\n120 + 80 = 200."),
    ("<think>plan the reply</think>\n\nПривет!", "Привет!", "plan the reply"),
    ("<think>\n\n</think>\n\nПривет!", "Привет!", ""),
])
def test_leading_reasoning_is_split_off_the_answer(content, answer, reasoning):
    msg, _usage = _normalize_reasoning(content)
    assert msg["content"] == answer
    assert msg.get("reasoning", "") == reasoning
    assert "</think>" not in msg["content"]


@pytest.mark.parametrize("content", [
    "Use the </think> tag to close reasoning in Qwen templates.",  # a sentence that mentions the tag
    "Plain answer, no reasoning.",
])
def test_an_answer_without_leading_reasoning_is_kept_whole(content):
    msg, _usage = _normalize_reasoning(content)
    assert msg["content"] == content and "reasoning" not in msg


def test_a_tool_call_and_another_provider_are_not_touched():
    call = [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]
    msg, _usage = _normalize_reasoning("thinking\n</think>\n", tool_calls=call)
    assert msg["content"] == "thinking\n</think>\n"
    msg, _usage = _normalize_reasoning("thinking\n</think>\nanswer", provider="openrouter")
    assert msg["content"] == "thinking\n</think>\nanswer"


def test_a_reply_that_is_only_reasoning_takes_the_empty_response_recovery():
    from ouroboros.loop_llm_call import _classify_empty_response

    msg, usage = _normalize_reasoning("I should answer briefly.\n</think>\n", finish="length")
    assert msg["content"] == "" and msg["reasoning"] == "I should answer briefly."
    assert _classify_empty_response(usage, msg)[0] == "llm_empty_response"  # output exhausted: the existing path


# --- Only the reply's first think tag outside code ends reasoning; tool calls split for display only ---

@pytest.mark.parametrize("content", [
    "Вот сырой шаблон:\n```text\ninternal plan\n</think>\nVisible answer\n```",  # a template quoted in a code block
    "Qwen's template looks like this:\n<think>\nthe plan\n</think>\nThen the answer follows.",  # an explanation
    "`<think>example</think>` marks reasoning, and a lone\n`</think>`\ncloses it.",  # literal examples in inline code
])
def test_a_tag_the_answer_quotes_or_explains_is_the_answer(content):
    msg, _usage = _normalize_reasoning(content)
    assert msg["content"] == content and "reasoning" not in msg


def test_a_reply_with_its_own_reasoning_field_is_not_read_again():
    details = [{"type": "reasoning.text", "text": "plan"}]
    msg, _usage = _normalize_reasoning("plan\n</think>\n\nAnswer.", reasoning_details=details)
    assert msg["content"] == "plan\n</think>\n\nAnswer." and "reasoning" not in msg


def test_the_stands_reasoning_beside_a_tool_call_stays_in_history_and_leaves_the_display():
    """Nine progress messages on the stand showed <think> blocks; this is a real streamed reply (see the fixture
    README)."""
    import json
    from pathlib import Path

    from ouroboros.loop_messages import _emit_round_progress

    witness = json.loads((Path(__file__).parent / "fixtures" / "local_reasoning"
                          / "llama-b12421-qwen35-9b-think-tool-call.json").read_text(encoding="utf-8"))["message"]
    msg, _usage = _normalize_reasoning(witness["content"], finish="tool_calls", tool_calls=witness["tool_calls"])
    assert msg["content"] == witness["content"]  # history keeps the reply as the server sent it
    shown, trace = [], {"reasoning_notes": []}
    _emit_round_progress(msg["content"], msg, lambda text, **kw: shown.append((text, kw)), trace)
    assert shown == [("Понял. Работаю в изолированном стенде. Проверяю структуру папок через реальные инструменты.",
                      {"narration": True})]
    assert "think>" not in str(trace) and msg["content"] == witness["content"]


def test_a_tool_call_round_of_reasoning_only_is_shown_as_reasoning(monkeypatch):
    from ouroboros.loop_messages import _emit_round_progress

    call = [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]
    msg, _usage = _normalize_reasoning("secret plan\n</think>\n", finish="tool_calls", tool_calls=call)
    assert msg["content"] == "secret plan\n</think>\n"  # history keeps the bytes; the lane stamped their display
    shown = []
    _emit_round_progress(msg["content"], msg, lambda text, **kw: shown.append((text, kw)), {"reasoning_notes": []})
    assert shown == [("secret plan", {"narration": True, "reasoning": True})]
    # Core parses no provider grammar: the same bytes without the lane's projection are shown as they came.
    shown.clear()
    _emit_round_progress(msg["content"], {"content": msg["content"], "tool_calls": call},
                         lambda text, **kw: shown.append((text, kw)), {"reasoning_notes": []})
    assert shown == [("secret plan\n</think>", {"narration": True})]


def test_provider_failure_salvage_shows_no_reasoning_and_skips_a_reasoning_only_reply(tmp_path):
    """Panel 7 (Astra): the stand's reasoning-beside-a-call reply, then provider death. The salvaged final is the
    reply's visible text; a reply of reasoning alone yields to earlier visible text. History keeps its bytes."""
    import json
    from pathlib import Path

    from tests.test_delivery_forced_finalization import _forced_test_context

    witness = json.loads((Path(__file__).parent / "fixtures" / "local_reasoning"
                          / "llama-b12421-qwen35-9b-think-tool-call.json").read_text(encoding="utf-8"))["message"]
    message, _usage = _normalize_reasoning(witness["content"], finish="tool_calls", tool_calls=witness["tool_calls"])
    loop, _registry, context, _trace = _forced_test_context(tmp_path / "stand")
    context.messages.extend([message, {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"],
                                       "content": "File listing completed."}])
    terminal, usage, _ = loop._provider_unavailable_result(context, error_kind="provider_unavailable",
                                                           wait_cause="transport_unavailable")
    assert terminal == "Понял. Работаю в изолированном стенде. Проверяю структуру папок через реальные инструменты."
    assert usage["terminal_origin"] == "host_salvage" and context.messages[-2]["content"] == witness["content"]

    call = [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]
    thinking, _usage = _normalize_reasoning("only a plan\n</think>\n", finish="tool_calls", tool_calls=call)
    loop, _registry, context, _trace = _forced_test_context(tmp_path / "earlier")
    context.messages.extend([{"role": "assistant", "content": "Visible progress so far."}, thinking,
                             {"role": "tool", "tool_call_id": "c2", "content": "ok"}])
    terminal, _usage, _ = loop._provider_unavailable_result(context, error_kind="provider_unavailable",
                                                            wait_cause="transport_unavailable")
    assert terminal == "Visible progress so far." and "only a plan" not in terminal


@pytest.mark.parametrize("fence", ["```python", "~~~python"])
@pytest.mark.parametrize("tool_call", [False, True])
def test_unclosed_fence_in_reasoning_does_not_hide_its_end(fence, tool_call):
    from ouroboros.loop_messages import _emit_round_progress

    raw = f"Let me check the sandbox.\n{fence}\nprint(1)\n</think>\nThe answer is 42."
    calls = [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]
    msg, _usage = _normalize_reasoning(raw, **({"tool_calls": calls} if tool_call else {}))
    if tool_call:
        shown, trace = [], {"reasoning_notes": []}
        _emit_round_progress(msg["content"], msg, lambda text, **kw: shown.append((text, kw)), trace)
        assert shown == [("The answer is 42.", {"narration": True})]
        assert msg["content"] == raw
        assert "</think>" not in str(trace)
    else:
        assert msg["content"] == "The answer is 42."
        assert msg["reasoning"] == raw.split("\n</think>")[0]


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_closed_fence_keeps_a_literal_closing_think_tag(fence):
    raw = f"Here is code:\n{fence}text\n</think>\n{fence}\nThe answer is 42."
    msg, _usage = _normalize_reasoning(raw)
    assert msg["content"] == raw and "reasoning" not in msg


# --- Reasoning ends at its own closing line; a sentence that mentions the tag does not end it ---

def test_reasoning_ends_at_its_own_closing_line_and_a_mention_does_not_end_it():
    """The first ``</think>`` on a line of its own and outside code ends reasoning, unless an opening tag outside code
    comes before it; mentions of the tag inside sentences or code are reasoning (or answer) text."""
    cases = [  # (reply, answer, reasoning)
        # The review's probe (panel 7, split_inline_mention_probe.py): template-opened reasoning about the tag itself.
        ("The user asks what </think> does. Explain briefly.\n</think>\n\nThe </think> tag closes reasoning.",
         "The </think> tag closes reasoning.", "The user asks what </think> does. Explain briefly."),
        ("I must not write </think> inside the answer.\n</think>\nThe answer is 42.", "The answer is 42.",
         "I must not write </think> inside the answer."),
        ("Plan: quote `</think>` literally, then close.\n</think>\n\nDone.", "Done.",
         "Plan: quote `</think>` literally, then close."),
    ]
    whole = "Templates use <think> to open reasoning.\n</think>\nSo the answer follows."  # an opening tag before it
    for content, answer, reasoning in [*cases, (whole, whole, "")]:
        msg, _usage = _normalize_reasoning(content)
        assert (msg["content"], msg.get("reasoning", "")) == (answer, reasoning), content


@pytest.mark.parametrize("text", [
    "Here is the result: " + "`" * 20000,
    "Here is the result: " + "`" * 20000 + "\n</think>\nAnswer.",
    " ".join("`" * length for length in range(1, 121)),
    " ".join("`" * length for length in range(1, 121)) + "\n</think>\nAnswer.",
    "</think> " * 32000,  # review 8 (Fable): a looping small model's closing tags, 288 thousand characters on a line
    "plan\n" + "</think> " * 32000,
], ids=["one-run", "one-run-then-answer", "growing-runs", "growing-runs-then-answer", "closing-tags",
        "plan-then-closing-tags"])  # a whole parameter as the id outgrows Windows' 32,767-character environment value
def test_backtick_runs_are_read_in_linear_time(text):
    """A reply of backtick runs once took minutes in the inline-code scan (a backtracking pattern). An inline span
    still closes at the next run of its own length; a run without a partner is text. The budget is this process's
    CPU time, which a loaded machine's waiting does not inflate."""
    import time

    from ouroboros.llm_local import _code_spans, _split_leading_reasoning

    for read in (_code_spans, _split_leading_reasoning):
        began = time.process_time()
        read(text)
        assert time.process_time() - began < 0.2, read.__name__
    sample = "a ``x ` y`` b `c` d ``` e"
    assert [sample[start:end] for start, end in _code_spans(sample)] == ["``x ` y``", "`c`"]


# --- The paired form ends at the first closing tag outside code (review 8, Kimi) ---

@pytest.mark.parametrize("content,answer,reasoning", [
    # Kimi: the reasoning quotes a closing tag in a fence; the real one comes after it.
    ("<think>\nПокажу шаблон:\n```text\n</think>\n```\nещё рассуждение\n</think>\nОтвет — 42.", "Ответ — 42.",
     "Покажу шаблон:\n```text\n</think>\n```\nещё рассуждение"),
    ("<think>коротко</think>Ответ", "Ответ", "коротко"),  # small models close on the same line
    ("<think>use `</think>` literal\nmore</think>\nAnswer", "Answer", "use `</think>` literal\nmore"),
])
def test_the_paired_form_ends_at_the_first_closing_tag_outside_code(content, answer, reasoning):
    msg, _usage = _normalize_reasoning(content)
    assert (msg["content"], msg.get("reasoning", "")) == (answer, reasoning)


@pytest.mark.parametrize("content", [
    "<think>plan\n```\n</think>\n```\nand no closing tag outside code",  # the closing tag only quoted in code
    "<think>plan that never closes",  # how an opening tag without a closing one has always read
])
def test_a_paired_form_without_a_closing_tag_outside_code_stays_whole(content):
    msg, _usage = _normalize_reasoning(content)
    assert msg["content"] == content and "reasoning" not in msg


def test_the_stands_text_answer_is_kept_without_its_reasoning():
    """Both halves of the contract on real server replies (fixture README): a text answer is stored without its think
    block, the reasoning beside it; a reply with tool calls keeps its bytes
    (``test_the_stands_reasoning_beside_a_tool_call_stays_in_history_and_leaves_the_display``)."""
    import json
    from pathlib import Path

    witness = json.loads((Path(__file__).parent / "fixtures" / "local_reasoning"
                          / "llama-b12421-qwen35-9b-think-text-answer.json").read_text(encoding="utf-8"))["message"]
    msg, _usage = _normalize_reasoning(witness["content"])
    assert msg["content"].startswith("Готово! Вот итоги выполнения задачи:") and "think>" not in msg["content"]
    assert msg["reasoning"].startswith("Команда python3 была успешно выполнена") and "think>" not in msg["reasoning"]
    assert witness["content"].endswith(msg["content"])

def test_shared_main_light_safety_runner_uses_one_explicit_load_window(install_http, monkeypatch):
    from ouroboros import config
    from ouroboros.llm_routing import configured_window
    from ouroboros.model_slots import MODEL_CONTEXT_WINDOWS_KEY

    settings = {"OUROBOROS_MODEL": TARGET["requested_model"], "OUROBOROS_MODEL_LIGHT": TARGET["requested_model"],
                "OUROBOROS_MODEL_SAFETY": TARGET["requested_model"],
                "OPENAI_COMPATIBLE_BASE_URL": TARGET["base_url"], "OPENAI_COMPATIBLE_API_KEY": "test-only",
                MODEL_CONTEXT_WINDOWS_KEY: {"main": 80_000, "light": 32_768, "safety": 4096}}
    monkeypatch.setattr(config, "runtime_settings", lambda: settings)
    assert configured_window(TARGET) == 80_000
    server = install_http(OllamaHTTP())
    for role in ("main", "light", "safety"):
        chat(model_role=role)
    assert [body["options"]["num_ctx"] for body in server.posts] == [80_000] * 3



@pytest.mark.parametrize("role", ["light", "vision", "safety"])
def test_blank_following_slot_contributes_its_window_to_shared_runner(monkeypatch, role):
    from ouroboros import config
    from ouroboros.llm_routing import configured_window
    from ouroboros.model_slots import MODEL_CONTEXT_WINDOWS_KEY, MODEL_ROLE_SETTINGS

    settings = {"OUROBOROS_MODEL": TARGET["requested_model"], "OUROBOROS_MODEL_LIGHT": "",
                MODEL_ROLE_SETTINGS[role]: "", "OPENAI_COMPATIBLE_BASE_URL": TARGET["base_url"],
                MODEL_CONTEXT_WINDOWS_KEY: {"main": 80_000, role: 96_000}}
    monkeypatch.setattr(config, "runtime_settings", lambda: settings)
    assert configured_window(TARGET) == 96_000
    settings["USE_LOCAL_MAIN"] = True
    assert configured_window(TARGET) == 0, "inherited built-in local routes do not configure the API server"



def test_separate_builtin_local_light_cap_does_not_reconfigure_api_main(monkeypatch):
    from ouroboros import config
    from ouroboros.llm_routing import configured_window
    from ouroboros.model_slots import MODEL_CONTEXT_WINDOWS_KEY

    settings = {"OUROBOROS_MODEL": TARGET["requested_model"], "OUROBOROS_MODEL_LIGHT": "",
                "USE_LOCAL_LIGHT": True, "USE_LOCAL_MAIN": False,
                "OPENAI_COMPATIBLE_BASE_URL": TARGET["base_url"],
                MODEL_CONTEXT_WINDOWS_KEY: {"main": 80_000, "light": 96_000}}
    monkeypatch.setattr(config, "runtime_settings", lambda: settings)
    assert configured_window(TARGET) == 80_000



def test_unrelated_role_with_disabled_connection_does_not_block_ollama_window(monkeypatch):
    """R3 Qwen F2, review-scratch/qwen/repro_configured_window.py."""
    from ouroboros import config
    from ouroboros.llm_routing import configured_window

    settings = {
        "OUROBOROS_MODEL": "openai-compatible::mock-model",
        "OUROBOROS_MODEL_LIGHT": "openai-compatible@dead::some-model",
        "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:11434/v1", "OPENAI_COMPATIBLE_API_KEY": "k",
        "OUROBOROS_CONNECTIONS": [{"kind": "openai-compatible", "name": "dead", "enabled": False,
                                   "base_url": "http://127.0.0.1:9/v1", "api_key": "x"}],
        "OUROBOROS_MODEL_CONTEXT_WINDOWS": {"main": 80000, "light": 32768},
    }
    monkeypatch.setattr(config, "runtime_settings", lambda: settings)
    assert configured_window({**TARGET, "base_url": "http://127.0.0.1:11434/v1"}) == 80_000



@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("no_proxy", [False, True])
def test_ollama_replaced_by_llamacpp_on_same_address_retires_identity_and_answers_via_v1(
        install_http, monkeypatch, asynchronous, no_proxy):
    import asyncio
    import copy
    from ouroboros import capability_evidence as ce, llm_ollama
    from ouroboros.llm import LLMClient

    target = _compatible_target(monkeypatch, "http://127.0.0.1:11464/v1")
    install_http(OllamaHTTP())
    assert llm_ollama.is_ollama(target)
    identity = llm_ollama._identity(target)
    assert ce._read(ce.canonical_evidence_root())["native_protocols"][identity]["protocol"] == "ollama"
    server = install_http(LlamaCppHTTP())
    monkeypatch.setattr("ouroboros.llm.transport_no_proxy", lambda: False)
    client = LLMClient()
    monkeypatch.setattr(client, "_resolve_remote_target", lambda model: dict(target))
    kwargs = dict(messages=copy.deepcopy(MESSAGES), model=TARGET["requested_model"], max_tokens=64, no_proxy=no_proxy)
    if asynchronous:
        message, usage = asyncio.run(client.chat_async(**kwargs))
    else:
        message, usage = client.chat(**kwargs)
    assert message["content"] == "from llama.cpp"
    assert "no longer answers as Ollama" in usage["route_notice"] and "11464" in usage["route_notice"]
    assert server.paths[:2] == [("GET", "/api/version"), ("GET", "/api/ps")]
    assert ("POST", "/api/chat") not in server.paths
    assert "truncat" in usage["route_notice"]
    assert server.paths[-1] == ("POST", "/v1/chat/completions")
    assert ce._read(ce.canonical_evidence_root())["native_protocols"][identity]["replaced"] == "ollama"
    assert not llm_ollama.is_ollama(target)
    assert server.paths.count(("GET", "/api/version")) == 1, "the retired route is not probed again at once"


def test_review_admission_uses_the_effective_openrouter_override(monkeypatch):
    from ouroboros.credential_refusal import CredentialMissing
    from ouroboros.llm_routing import resolve_target

    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    target = resolve_target("openai/gpt-5", api_key_override="fixture", require_configured=True)
    assert target["api_key"] == "fixture"
    monkeypatch.setenv("OPENROUTER_API_KEY", "configured")
    with pytest.raises(CredentialMissing):
        resolve_target("openai/gpt-5", api_key_override="", require_configured=True)


def _sdk_account_env(monkeypatch, organization=None, project=None, custom=None):
    for name, value in (("OPENAI_ORG_ID", organization), ("OPENAI_PROJECT_ID", project), ("OPENAI_CUSTOM_HEADERS", custom)):
        monkeypatch.delenv(name, raising=False) if value is None else monkeypatch.setenv(name, value)


@pytest.fixture
def sent_account(monkeypatch):
    """``send(sdk)``: the (organization, project) headers one real SDK request put on the wire (a local peer)."""
    import asyncio
    import httpx
    from ouroboros import net_transport

    def peer(request):
        seen.append((request.headers.get("OpenAI-Organization"), request.headers.get("OpenAI-Project")))
        return httpx.Response(200, json={})

    def send(sdk):
        answer = sdk.post("/chat/completions", cast_to=object, body={})
        if asyncio.iscoroutine(answer):
            asyncio.run(answer)
        return seen[-1]

    seen = []
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-key")
    monkeypatch.setattr(net_transport, "remote_httpx_transport", lambda *_a, **_kw: httpx.MockTransport(peer))
    monkeypatch.setattr(net_transport, "keepalive_http_client", lambda async_client=False, **_kw: (
        httpx.AsyncClient if async_client else httpx.Client)(transport=httpx.MockTransport(peer)))
    return send


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("no_proxy", [False, True])
@pytest.mark.parametrize("env,resolved", [
    (("org-a", "proj-a"), ("org-a", "proj-a")), (("org-a", None), ("org-a", None)), ((), (None, None)), (("", ""), ("", "")),
    ((None, None, "openai-organization: org-c\nOpenAI-Project:proj-c"), ("org-c", "proj-c")),
    (("org-a", "proj-a", "X-Trace: 1\nOPENAI-PROJECT: proj-c"), ("org-a", "proj-c")),
])
@pytest.mark.parametrize("later", [("org-b", "proj-b", "openai-organization: org-d\nopenai-project: proj-d"), ()])
def test_openai_sends_the_account_its_target_resolved(monkeypatch, sent_account, env, resolved, later, no_proxy,
                                                      asynchronous):
    """The SDK reads OPENAI_ORG_ID, OPENAI_PROJECT_ID and OPENAI_CUSTOM_HEADERS (whose lines, in any case, overlay
    the two) as it is built: a change since the target was resolved, a removal included, must not send to an account
    the recipient never named."""
    client = LLMClient()
    _sdk_account_env(monkeypatch, *env)
    target = client._resolve_remote_target("openai::gpt-4.1")
    _sdk_account_env(monkeypatch, *later)
    if no_proxy:
        sdk, _http = (client._make_no_proxy_async_client if asynchronous else client._make_no_proxy_client)(target)
    else:
        sdk = (client._get_async_remote_client if asynchronous else client._get_remote_client)(target)
    assert sent_account(sdk) == resolved


@pytest.mark.parametrize("asynchronous", [False, True])
def test_openai_account_change_rotates_client_and_opaque_recipient_together(monkeypatch, sent_account, asynchronous):
    from ouroboros.llm_attempt import recipient_scope

    client = LLMClient()
    lane = client._get_async_remote_client if asynchronous else client._get_remote_client

    def resolve(*account):
        _sdk_account_env(monkeypatch, *account)
        target = client._resolve_remote_target("openai::gpt-4.1")
        return lane(target), recipient_scope(target)

    accounts = {(): (None, None), ("org-a", "proj-a"): ("org-a", "proj-a"), ("org-b", "proj-a"): ("org-b", "proj-a"),
                ("org-a", "proj-b"): ("org-a", "proj-b"),
                ("org-a", "proj-a", "OpenAI-Organization: org-c"): ("org-c", "proj-a")}  # the SDK's own override
    first = {account: resolve(*account) for account in accounts}
    assert len({id(sdk) for sdk, _ in first.values()}) == len({scope for _, scope in first.values()}) == len(accounts)
    for account, headers in accounts.items():
        sdk, scope = resolve(*account)
        assert sdk is first[account][0] and scope == first[account][1]  # unchanged: reused, the same recipient
        assert sent_account(sdk) == headers
        assert len(scope) == 24 and not set(scope) - set("0123456789abcdef")  # a digest, no identifier in clear
    # the same effective pair is the same recipient and client, whichever variable names it or what else it carries
    for account in (("org-x", "proj-a", "openai-organization: org-a"), ("org-a", "proj-a", "X-Trace: 1"),
                    (None, None, "OpenAI-Organization: org-a\nopenai-project: proj-a")):
        sdk, scope = resolve(*account)
        assert sdk is first[("org-a", "proj-a")][0] and scope == first[("org-a", "proj-a")][1]
        assert sent_account(sdk) == ("org-a", "proj-a")


def test_openai_routed_account_header_still_decides(monkeypatch, sent_account):
    client = LLMClient()
    _sdk_account_env(monkeypatch, "org-a", "proj-a", "openai-project: proj-c")
    target = {**client._resolve_remote_target("openai::gpt-4.1"), "default_headers": {"OpenAI-Project": "proj-routed"}}
    _sdk_account_env(monkeypatch, "org-b", None, "openai-organization: org-d\nopenai-project: proj-d")
    assert sent_account(client._get_remote_client(target)) == ("org-a", "proj-routed")


@pytest.mark.parametrize("model,settings", [
    ("openai-compatible::m", {"OPENAI_COMPATIBLE_BASE_URL": "https://compatible.invalid/v1",
                              "OPENAI_COMPATIBLE_API_KEY": "synthetic-key"}),
    ("deepseek::deepseek-chat", {"DEEPSEEK_API_KEY": "synthetic-key"}),
])
def test_openai_account_binds_no_other_provider(monkeypatch, sent_account, model, settings):
    from ouroboros.llm_attempt import recipient_scope
    from ouroboros.llm_routing import resolve_target

    client, seen = LLMClient(), []
    for account in ((), ("org-a", "proj-a")):
        _sdk_account_env(monkeypatch, *account)
        target = resolve_target(model, settings)
        assert "sdk_account" not in target
        seen.append((client._get_remote_client(target), recipient_scope(target)))
    assert seen[0] == seen[1] and seen[0][1]
    routed = {**target, "default_headers": {"OpenAI-Organization": "org-routed"}}  # a configured header still decides
    assert sent_account(client._get_remote_client(routed)) == ("org-routed", "proj-a")
