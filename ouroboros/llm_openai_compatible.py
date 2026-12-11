"""The OpenAI-compatible request and response projection.

Every non-native route — OpenRouter, direct OpenAI, cloud.ru, MiniMax, a vLLM
server — speaks the OpenAI chat-completions shape, and the differences between
them are request options: which token-limit key, which reasoning carrier, which
cache affinity, which provider routing block — and, for OpenAI's public API, which
part of the leading system message its whole-section prompt cache may see
(``_project_openai_family_system``). This module owns building that payload and
reading the response back into the normalized ``(message, usage)`` every caller
consumes.
"""


from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set, Tuple


from ouroboros.llm_attempt import (
    _applied_payload_cache_ttl, apply_processing_preference, attach_processing_receipt, body_error_facts,
    openai_family_route, supports_message_cache_control,
)
from ouroboros.llm_messages import (
    ALTERNATING_TURNS_KEY, STABLE_PREFIX_BLOCKS_KEY, STRING_ROLE_JOIN, alternating_turns,
    normalize_replayed_tool_call_arguments, project_declared_system_prefix, project_local_system_prefix,
    strip_empty_sdk_fields, system_spans,
)
from ouroboros.local_request_pages import paged_route_system
from ouroboros.openai_responses import (
    REPLY_FACT_KEYS, attach_reply_facts, completion_view, responses_payload, responses_route,
)
from ouroboros.usage_accounting import UsageScope, usage_scope
from ouroboros.opencode_go import go_chat_headers, is_go_chat_route
from ouroboros.qwencloud import qwencloud_completion_tokens, qwencloud_effort
from ouroboros.llm_capability_policy import (
    _EFFORT_CLAMP_CVAR,
    _OPTIONAL_DROPPABLE_PARAMS,
    normalize_reasoning_effort,
)
from ouroboros.llm_routing import _resolve_or_provider, openrouter_chat_routing
from ouroboros.openrouter_attribution import (
    apply_chat_compression_policy,
    apply_pdf_engine_policy,
    disable_context_compression,
    is_public_openrouter_api,
    seal_openrouter_session_id,
)
from ouroboros.provider_models import (
    normalize_deepseek_reasoning_effort,
    normalize_minimax_reasoning_effort,
    normalize_openrouter_reasoning_effort,
    normalize_zai_reasoning_effort,
)
from ouroboros.request_wire_recovery import (
    current_wire_candidate,
    finalize_wire_response,
    note_provider_metadata_drop_fields,
)
from ouroboros.config import runtime_setting
from ouroboros._usage_response import (
    _RESPONSE_METADATA_LABEL_MAX_CHARS,  # noqa: F401 -- retained for the llm facade
    _bounded_response_metadata_label, _reported_token_count, cache_pricing_usage, cache_read_count, cache_write_total,
    malformed_token_counts, normalize_go_price, observed_processing_mode, preserve_round_finish, provider_cost_value,
    response_reported_price, sdk_choice_has_finish_reason, text_token_counts,
)
from ouroboros.event_usage import REPORTED_TOKENS_KEY, event_token_counts
from ouroboros.llm_stream import LATER_OUTPUT_LIMIT_USAGE_KEY, AssembledResponse


# The moved warnings keep the logger identity they were emitted under.
log = logging.getLogger("ouroboros.llm")


_FALSE_LIKE_ENV_VALUES = {"", "0", "false", "no", "off"}

# The Chat body fields OpenRouter's ``require_parameters`` matches by name against an endpoint's
# ``supported_parameters`` (``extra_body.reasoning`` as ``reasoning``); stream and routing carriers are no parameters.
_REQUIRE_MATCHED = frozenset({"max_tokens", "temperature", "response_format", "tools", "tool_choice"})


def _project_openai_family_system(target: Dict[str, Any], messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The OpenAI-family send copy of a declared leading system message.

    Without explicit breakpoints OpenAI looks a cache up only at the end of the leading
    system group (``llm_attempt.openai_family_model``): keep only the builder-declared stable
    governance blocks there and carry the mutable context as a host notice before the task,
    so a new conversation is served the prefix its predecessors already cached. OpenRouter
    turns the block markers into explicit breakpoints for this family, so there each marked
    leading block also stays its own system item and is reused independently. Runs before
    the direct/OpenRouter branch split and the marker strip, so direct OpenAI, OpenRouter
    and the prospective wrap-up candidate project from one function; the canonical
    transcript keeps its single system message. The shape that was sent rides
    ``target["wire_layout"]`` (per-call, never a thread-local) into ``usage`` in
    ``_normalize_remote_response``.
    """
    if not openai_family_route(target):
        return messages
    keep_marked = bool(target.get("supports_openrouter_extensions")) and supports_message_cache_control(
        str(target.get("resolved_model") or ""))
    return project_declared_system_prefix(target, messages, keep_marked=keep_marked)


def aimlapi_reported_cost(resp_dict: Any) -> Optional[float]:
    """The USD amount AI/ML API charged for one reply, read from ``meta.usage.usd_spent``.

    A non-streamed reply carries ``meta`` at the top level; a stream carries it on its last frame, which the
    stream assembler keeps on the assembled body. Absent or malformed (and a stream cut before that frame) stays
    unknown (``None``); an explicit ``0`` is a reported zero."""
    meta = resp_dict.get("meta") if isinstance(resp_dict, dict) else None
    usage = meta.get("usage") if isinstance(meta, dict) else None
    if not isinstance(usage, dict) or "usd_spent" not in usage:
        return None
    return provider_cost_value(usage["usd_spent"])


def local_server_route(target: Dict[str, Any]) -> bool:
    """The local-server send-copy predicate (``llm_messages.split_local_system_prefix``): the built-in model, or a
    compatible connection to the person's own llama.cpp, Ollama or vLLM, on a private host
    (``server_window.private_host``) or a tailnet node; never a public gateway speaking the same API. The tailnet
    widens this layout alone: discovery and root readers keep ``private_host``. Native Ollama projects in its lane."""
    from ouroboros.server_window import private_host

    provider = str(target.get("provider") or "").strip().lower()
    base_url = str(target.get("base_url") or "")
    return provider == "local" or provider == "openai-compatible" and (private_host(base_url) or _tailnet_host(base_url))


def _tailnet_host(base_url: str) -> bool:
    """A Tailscale or Headscale node: an address in RFC 6598's 100.64.0.0/10 or a MagicDNS name under ``ts.net``."""
    import ipaddress
    from urllib.parse import urlsplit

    from ouroboros.server_window import host_address

    try:
        host = (urlsplit(base_url.strip()).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    address = host_address(host)
    if address is not None:
        return address.version == 4 and address in ipaddress.ip_network("100.64.0.0/10")
    return host.endswith(".ts.net")


def local_endpoint(model: str, use_local: bool = False) -> str:
    """The address of the person's own model a call on ``(model, use_local)`` reaches, else ``""``.

    The built-in model's one server, which every local call queues on (``model_concurrency.built_in_route``), or the
    server ``local_server_route`` takes for the person's own (llama.cpp, vLLM, SGLang, or Ollama, which is discovered
    only at such an address), spelled as the wire evidence names an endpoint. Calls with one address share that
    model; a route that does not resolve has none."""
    from ouroboros.request_wire_contract import normalize_endpoint

    if use_local:
        from ouroboros.model_concurrency import built_in_route

        return normalize_endpoint(built_in_route()["base_url"])
    try:
        from ouroboros.llm_routing import resolve_target

        target = resolve_target(model)
    except Exception:
        return ""
    return normalize_endpoint(target.get("base_url")) if local_server_route(target) else ""


def service_call_effort(model: str, use_local: bool = False) -> str:
    """The reasoning a host service call asks (project naming, UI translation, verdict extraction):
    ``none`` on the person's own model (``local_endpoint``), whose reasoning holds the slot their work waits on
    (council 28.11: a local 9B spent a name's whole 256 tokens reasoning and held the slot 6.2 s), ``low`` elsewhere.
    Safety and the memory draft keep ``low`` until their own comparison of verdicts and kept facts."""
    return "none" if local_endpoint(model, use_local) else "low"


SERVICE_EFFORT = "service"  # a service call's effort: ``service_call_effort`` of the route its attempt finally takes


def resolve_service_effort(effort: Any, model: str, use_local: bool) -> Any:
    """``service_call_effort`` for ``SERVICE_EFFORT``, on the route an attempt is finally sent on (``LLMClient.chat``:
    after a Light override or a model change); any other effort, an explicit one, passes unchanged."""
    return service_call_effort(model, use_local) if effort == SERVICE_EFFORT else effort


def project_route_system(target: Dict[str, Any], messages: List[Dict[str, Any]], *,
                         layered: bool = False) -> List[Dict[str, Any]]:
    """This route's send copy of a declared leading system message, for its builder and its fit alike.

    A local server (``local_server_route``) gets one system message and the notice before the task
    (``project_local_system_prefix``), stamped with its insertion fact on ``target["wire_layout"]`` as the
    OpenAI-family split is; every other route goes through ``_project_openai_family_system``, unchanged off
    that family. The person's own server is sent that system message as one string whatever moved
    (``_one_system_string``), each block's place in it and its role stamped as ``wire_layout["system_spans"]`` for
    the readers of the sent copy (with the stable blocks before C as the notice's ``stable_blocks``, C's head the
    range after them) and the cache marks its blocks carried as ``wire_layout["system_cache_marks"]`` (the first
    that asked for an hour as ``system_cache_first_1h``) for the send-time finalizer; the built-in model's sender
    folds its own copy (``llm_local``). The turn order a strict template accepts is joined later, on the send copy's
    rows (``_build_remote_kwargs``), where its first repair joins it too (``local_role_order``). ``layered``: the
    local server's paged form (``local_request_pages.paged_route_system``); every count and fit prices the one notice."""
    target.pop("wire_layout", None)  # a reused target keeps no earlier build's shape, whichever route it now takes
    if not local_server_route(target):
        return _project_openai_family_system(target, messages)
    projected, moved_blocks, notice = project_local_system_prefix(messages, layered=layered)
    layout = {"local_stable_prefix": True, "moved_blocks": moved_blocks, "notice": notice} if moved_blocks else {}
    if str(target.get("provider") or "").strip().lower() != "local":
        projected, spans, marks = _one_system_string(projected)
        if spans:
            layout["system_spans"] = spans
            if notice is not None:  # where C starts in the string: after the declared stable blocks
                notice["stable_blocks"] = int(messages[0][STABLE_PREFIX_BLOCKS_KEY])
        if marks:
            layout["system_cache_marks"] = len(marks)
        if (hour := next((i for i, mark in enumerate(marks) if mark.get("ttl") == "1h"), None)) is not None:
            layout["system_cache_first_1h"] = hour  # the first of those marks that asked for an hour
    if layout:
        target["wire_layout"] = layout
    return projected


def _tool_cache_marks(messages: List[Dict[str, Any]], sent: List[Dict[str, Any]]) -> List[list]:
    """The marks a local server's tool results no longer carry (#4691), each ``[n, mark]``: the mark of a result with
    text (an empty one carried none in its list form either) after ``n`` marks the send copy ``sent`` (row for row
    ``messages`` converted) renders before it, counted by ``_payload_cache_breakpoints`` (a row's mark joins its last
    text's, a photo-only row renders none), so the send-time finalizer counts it in its own slot with its own hour
    (``LLMClient._normalize_payload_cache_ttl``)."""
    from ouroboros.llm_attempt import _PayloadCachePolicyMixin
    from ouroboros.tool_result_record import logical_tool_result_text

    return [[len(_PayloadCachePolicyMixin._payload_cache_breakpoints({"messages": sent[:index]})), dict(mark)]
            for index, message in enumerate(messages) if isinstance(message, dict) and message.get("role") == "tool"
            and isinstance(mark := message.get("cache_control"), dict)
            and (logical_tool_result_text(message.get("content")) or "").strip()]


_SYSTEM_JOIN = "\n\n"  # the blank line the person's own server's blocks were composed with (``_one_system_string``)


def _one_system_string(messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[list], List[Dict]]:
    """``messages`` with a leading system message of text blocks as one string, each block's ``[start, end]`` in it
    and its role (``system_spans``, so a reader locates a block only in its own role), and the cache marks those
    blocks carried on non-empty text, in order (the marks the compatible lane's send copy kept,
    ``_copy_messages_with_cache_policy``); any other shape comes back as it is, with no spans and no marks.

    llama.cpp hands a list of parts as it is to a template that iterates them, and a template that also takes a
    string may print only the first part (Mistral Small 3.2, Magistral, Devstral, Gemma 3: 18 of 110 templates
    surveyed on 01.12.2026; Main's system message shrank to its first 257 of about 7,000 characters, silently) or
    every part with no seam between them (Qwen 3.5: "…`docs/DEVELOPMENT.md`.## Available subagents"). The blocks
    are joined by the blank line they were composed with, as the built-in model's sender joins them. Their cache
    hints go with the list (a local server reads none), but the finalizer still counts them in their slots, with the
    hour one of them asked for (``LLMClient._normalize_payload_cache_ttl``): a server that refuses a schema mark is
    sent none where the blocks left it no room, and the marks that stay keep the hour they had beside the list."""
    leading = messages[0] if messages else None
    if not (spans := system_spans(leading, _SYSTEM_JOIN)):
        return messages, [], []
    blocks = leading["content"]
    marks = [block["cache_control"] for block in blocks
             if isinstance(block.get("cache_control"), dict) and block["text"].strip()]
    return [{**leading, "content": _SYSTEM_JOIN.join(block["text"] for block in blocks)}, *messages[1:]], spans, marks


def _joined_blocks_read_back(target: Dict[str, Any], messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``messages`` with a leading system string this route joined read back as its blocks, by the ranges it recorded
    (``wire_layout["system_spans"]``), for the affinity key alone: ``_prompt_cache_identity`` names the first
    non-empty block, as before the join, so the rounds of one review keep one key while the server gets the string."""
    spans = (target.get("wire_layout") or {}).get("system_spans")
    content = messages[0].get("content") if messages and isinstance(messages[0], dict) else None
    if not spans or not isinstance(content, str):
        return messages
    blocks = [{"type": "text", "text": content[span[0]:span[1]]} for span in spans]
    return [{**messages[0], "content": blocks}, *messages[1:]]


def _stage_effort_clamp_disclosure(
    requested: str, applied: str, model: str, *, reason: str = "provider_wire_mapping",
) -> None:
    """Stage this call's requested/applied effort note for ``_pop_effort_clamp_disclosure``.

    A tier the provider dialect changed is disclosed; an unchanged one stages ``None``, so a
    stale note from an earlier call is never inherited.
    """
    _EFFORT_CLAMP_CVAR.set(
        None if applied == requested
        else {"requested": requested, "applied": applied, "reason": reason, "model": model}
    )


class _OpenAICompatibleLaneMixin:
    """OpenAI-compatible payload assembly and response normalisation."""

    @staticmethod
    def _openrouter_main_web_search_tool() -> Optional[Dict[str, Any]]:
        mode = str(runtime_setting("OUROBOROS_MAIN_WEB_SEARCH") or "off").strip().lower()
        if mode not in {"openrouter", "openrouter_server", "server", "on", "true", "1"}:
            return None
        engine = str(runtime_setting("OUROBOROS_MAIN_WEB_SEARCH_ENGINE") or "auto").strip() or "auto"
        parameters: Dict[str, Any] = {}
        if engine != "auto":
            parameters["engine"] = engine
        try:
            max_total = int(runtime_setting("OUROBOROS_MAIN_WEB_SEARCH_MAX_TOTAL_RESULTS", "") or 0)
        except ValueError:
            max_total = 0
        if max_total > 0:
            parameters["max_total_results"] = max_total
        tool: Dict[str, Any] = {"type": "openrouter:web_search"}
        if parameters:
            tool["parameters"] = parameters
        return tool

    def _build_remote_kwargs(
        self,
        target: Dict[str, Any],
        messages: List[Dict[str, Any]],
        reasoning_effort: str,
        max_tokens: int,
        tool_choice: str,
        temperature: Optional[float],
        tools: Optional[List[Dict[str, Any]]],
        skip_capability_fetch: bool = False,
        allow_server_web_search: bool = False,
        response_format: Optional[Dict[str, Any]] = None,
        cache_affinity: str = "",
        bypass_response_cache: bool = False,
        stream: bool = False,
    ) -> Dict[str, Any]:
        target["requested_reasoning_effort"] = normalize_reasoning_effort(reasoning_effort)
        messages = self._normalize_system_message_placement(messages)
        resolved_model = str(target.get("resolved_model") or "")
        provider = str(target.get("provider") or "")
        # Image blocks are encoded as received: whether this route gets pixels,
        # a caption or a marker was decided by the send policy (vision_routing),
        # never by this builder from a model name.
        messages = paged_route_system(target, messages, tools, max_tokens)
        if responses_route(target):  # the connection's own API: the same options in a Responses body
            return self._responses_kwargs(target, messages, max_tokens, tool_choice, temperature, tools,
                                          response_format, cache_affinity, stream)
        # Official direct OpenAI Chat uses the current completion-token carrier:
        # provider-wide; model names are not capability authority across routes.
        direct_openai = provider == "openai"
        # QwenCloud's thinking models cap the legacy field at 32768 and recommend this one (``ouroboros.qwencloud``).
        modern = direct_openai or qwencloud_completion_tokens(target, resolved_model)
        token_limit_key = "max_completion_tokens" if modern else "max_tokens"
        if not target.get("supports_openrouter_extensions"):
            prepared_tools = [
                {k: v for k, v in tool.items() if k != "cache_control"}
                for tool in self._sanitize_chat_completion_tools(tools)
            ]
            # A generic compatible server gets the canonical cache hints (unknown is not
            # no); one that refuses a hint is repaired and remembered by request-wire
            # recovery on that exact route. The other direct lanes keep their strip.
            # The person's own server reads no hints: its tool results stay strings,
            # which a template printing ``content|string`` prints as text (#4691); the
            # marks those rows' text carried keep their slots and hours where the send-time
            # finalizer decides a schema's mark, the cap and the hour, as their list form did.
            compatible, local = provider == "openai-compatible", local_server_route(target)
            if provider == "deepseek" and (spans := system_spans(messages[0] if messages else None, STRING_ROLE_JOIN)):
                target.setdefault("wire_layout", {})["system_spans"] = spans  # where its fold below puts each block
            clean_messages = self._strip_openrouter_roundtrip_metadata(
                self._copy_messages_with_cache_policy(
                    messages,
                    allow_message_cache_control=compatible,
                    flatten_tool_content_blocks=True,
                    # DeepSeek accepts content arrays only on user turns.
                    flatten_non_user_content_blocks=provider == "deepseek",
                    allow_cache_ttl=compatible,
                    tool_cache_boundary=not local,
                ),
                keep_reasoning_content=(
                    provider in {"minimax", "openai-compatible"} or bool(target.get("requires_reasoning_echo"))
                ),
                keep_reasoning_details=bool(target.get("reasoning_split")),
            )
            if local and (gone := _tool_cache_marks(messages, clean_messages)):
                target.setdefault("wire_layout", {})["tool_cache_marks"] = gone
            if compatible and not target.get("requires_reasoning_echo"):
                for _msg in clean_messages:
                    if isinstance(_msg, dict) and "reasoning_content" in _msg and (
                        _msg.get("role") != "assistant" or not isinstance(_msg.get("reasoning_content"), str)
                    ):
                        _msg.pop("reasoning_content", None)
            if target.get("requires_reasoning_echo"):
                # A reasoning-echo route (DeepSeek) REQUIRES every assistant
                # turn's ``reasoning_content`` on tool-bearing requests (v4-pro
                # 400s otherwise; probed 2026-09-01). Foreign or non-string
                # values become the explicit empty string the gate accepts —
                # the honest value for reasoning that does not exist. Harmless
                # without tools (the API ignores the field).
                for _msg in clean_messages:
                    if isinstance(_msg, dict) and _msg.get("role") == "assistant":
                        if not isinstance(_msg.get("reasoning_content"), str):
                            _msg["reasoning_content"] = ""
            from ouroboros.local_role_order import alternating_route

            if local and alternating_route(target, "/v1"):  # a strict template's turn order (``local_role_order``), joined
                # on these rows as its first repair joins them, so a turn already answered keeps its bytes
                clean_messages, fact = alternating_turns(clean_messages)
                target["wire_layout"] = {**(target.get("wire_layout") or {}), ALTERNATING_TURNS_KEY: fact}
            requested_effort = normalize_reasoning_effort(reasoning_effort)
            # Direct OpenAI Chat custom-ladder candidates normalize function rungs in
            # ``request_wire_receipts._derive_physical_payload`` so custom rungs keep raw ``custom.input``.
            if not (direct_openai and prepared_tools and requested_effort not in {"", "none"}):
                clean_messages = normalize_replayed_tool_call_arguments(clean_messages)
            kwargs: Dict[str, Any] = {
                "model": resolved_model,
                "messages": clean_messages,
                token_limit_key: max_tokens,
            }
            if target.get("reasoning_split"):
                # Split thinking from final content at the provider boundary.
                # The SDK forwards this extension through extra_body, not a keyword.
                kwargs.setdefault("extra_body", {})["reasoning_split"] = True
            if stream:
                kwargs.update(stream=True, stream_options={"include_usage": True})
            if direct_openai or compatible:
                cache_identity = self._prompt_cache_identity(
                    str(target.get("usage_model") or resolved_model),
                    _joined_blocks_read_back(target, clean_messages),
                ) or self._explicit_cache_affinity_identity(
                    str(target.get("usage_model") or resolved_model), cache_affinity,
                )
                if cache_identity:
                    # OpenAI's named affinity key keeps requests sharing the
                    # stable governance prefix on the same cache bucket; a
                    # request without a leading system (a Light prompt) uses
                    # its caller-declared affinity instead.
                    kwargs["prompt_cache_key"] = cache_identity
            if provider not in {"deepseek", "minimax", "zai"}:
                # Every Chat Completions route carries the owner's effort in the
                # standard field: direct OpenAI, Cloud.ru and any
                # OpenAI-compatible server alike. No provider or model list
                # decides it — unknown is not no — so a route that refuses the
                # field or a value is adapted by request-wire recovery on that
                # exact route's own rejection, requested and sent kept apart.
                # DeepSeek, MiniMax and Z.ai keep their sourced projections below.
                kwargs["reasoning_effort"] = qwencloud_effort(target, requested_effort)
                if kwargs["reasoning_effort"] != requested_effort:  # QwenCloud's top tier, disclosed like DeepSeek's
                    _stage_effort_clamp_disclosure(requested_effort, kwargs["reasoning_effort"], resolved_model)
                if local_server_route(target):
                    from ouroboros.llm_local import carry_template_effort

                    carry_template_effort(kwargs, requested_effort)
            elif provider == "minimax":
                # Exact Flash only; omitting none would serve max. Reuse the
                # requested/applied disclosure, including clearing a stale note.
                applied = normalize_minimax_reasoning_effort(resolved_model, requested_effort)
                kwargs["reasoning_effort"] = applied
                _stage_effort_clamp_disclosure(requested_effort, applied, resolved_model)
            elif provider == "deepseek":
                # Same carriage, projected onto DeepSeek's wire dialect
                # (low/high/max; thinking is switched off by a toggle, not an
                # effort value). Thinking mode accepts only tool_choice
                # auto/none (probed 2026-09-03: required and named 400 on both
                # v4 models), so a forced tool call is served with thinking
                # disabled. Any tier change is disclosed on usage as
                # ``reasoning_effort_clamped``. Re-probe the exact endpoint when the
                # dialect changes: removed early, forced calls break; kept after a
                # change, supported thinking is suppressed.
                forced_tool = bool(prepared_tools) and tool_choice not in (None, "", "auto", "none")
                applied = "none" if forced_tool else normalize_deepseek_reasoning_effort(requested_effort)
                if applied == "none":
                    kwargs.setdefault("extra_body", {})["thinking"] = {"type": "disabled"}
                else:
                    kwargs["reasoning_effort"] = applied
                _stage_effort_clamp_disclosure(
                    requested_effort, applied, resolved_model,
                    reason="provider_forced_tool_choice" if forced_tool else "provider_wire_mapping",
                )
            elif provider == "zai":
                # Use Z.ai's map, not DeepSeek's; see the scoped evidence at
                # ZAI_REASONING_EFFORT_ALIASES in provider_models.py. Send the
                # applied tier (unmapped -> low), disclosing changes on usage.
                applied = normalize_zai_reasoning_effort(requested_effort)
                kwargs["reasoning_effort"] = applied
                _stage_effort_clamp_disclosure(requested_effort, applied, resolved_model)
            if temperature is not None:
                kwargs["temperature"] = temperature
            if response_format:
                kwargs["response_format"] = dict(response_format)
            if prepared_tools:
                kwargs["tools"] = prepared_tools
                kwargs["tool_choice"] = tool_choice
            if headers := go_chat_headers(target):
                kwargs["extra_headers"] = headers
            if bypass_response_cache and provider == "openai-compatible":
                # Must ride in extra_body: the OpenAI SDK rejects unknown top-level
                # kwargs with TypeError, so a raw `cache=` argument never reaches
                # the wire.
                _eb = kwargs.setdefault("extra_body", {})
                if isinstance(_eb, dict):
                    _eb["cache"] = {"no-cache": True}
            apply_chat_compression_policy(target.get("base_url"), kwargs)
            apply_pdf_engine_policy(target.get("base_url"), kwargs)
            apply_processing_preference(target, kwargs)
            return kwargs

        # OpenRouter cannot echo direct-provider ``reasoning_content`` (DeepSeek
        # and MiniMax), even when empty: upstreams reject it, and malformed values
        # would also pin same-model failover below. Only change the physical copy.
        from ouroboros.reasoning_artifacts import project_wire_reasoning

        messages = [
            dict(projected) if isinstance(projected := project_wire_reasoning(m, provider="openrouter"), dict)
            else projected
            for m in messages
        ]
        effort = normalize_reasoning_effort(reasoning_effort)
        public_openrouter = provider == "openrouter" and is_public_openrouter_api(target.get("base_url"))
        wire_effort = normalize_openrouter_reasoning_effort(effort) if public_openrouter else effort
        _stage_effort_clamp_disclosure(effort, wire_effort, resolved_model)
        raw_return_reasoning = runtime_setting("OUROBOROS_RETURN_REASONING")
        return_reasoning = (
            True if raw_return_reasoning is None
            else str(raw_return_reasoning).strip().lower() not in _FALSE_LIKE_ENV_VALUES
        )
        cache_model = resolved_model.strip().lstrip("~")
        allow_message_cache = supports_message_cache_control(resolved_model)
        extra_body: Dict[str, Any] = {
            "reasoning": {"effort": wire_effort, "exclude": not return_reasoning},
        }
        cache_identity = self._explicit_cache_affinity_identity(
            str(target.get("usage_model") or resolved_model),
            cache_affinity,
        ) or self._openrouter_session_identity(
            str(target.get("usage_model") or resolved_model),
            messages,
        )
        if cache_identity:
            # The OpenAI SDK forwards extra_body members as top-level
            # OpenRouter request fields; session_id provides sticky routing.
            target["openrouter_session_base"] = cache_identity
            extra_body["session_id"] = cache_identity
        else:
            target.pop("openrouter_session_base", None)

        server_web_tool = self._openrouter_main_web_search_tool() if (tools and allow_server_web_search) else None
        kwargs: Dict[str, Any] = {
            "model": resolved_model,
            "messages": normalize_replayed_tool_call_arguments(
                self._copy_messages_with_cache_policy(
                    messages,
                    allow_message_cache_control=allow_message_cache,
                    flatten_tool_content_blocks=not allow_message_cache,
                    allow_cache_ttl=cache_model.startswith("anthropic/"),
                )
            ),
            "max_tokens": max_tokens,
            "extra_body": extra_body,
        }
        if stream:
            kwargs.update(stream=True, stream_options={"include_usage": True})
        if temperature is not None:
            kwargs["temperature"] = temperature
        if response_format:
            kwargs["response_format"] = dict(response_format)
        if tools or server_web_tool:
            prepared_tools = [
                {k: v for k, v in tool.items() if k != "cache_control"}
                for tool in self._sanitize_chat_completion_tools(tools)
            ]
            for tool in prepared_tools:  # each "function" is the sanitizer's own copy
                # The Responses API serving OpenAI models here tries strict mode for a
                # tool WITHOUT `strict`, requiring every property; a set value stays.
                tool["function"].setdefault("strict", False)
            if server_web_tool:
                prepared_tools.append(server_web_tool)
            # Tool cache markers are placed once, at the send-time payload finalizer
            # (`_normalize_payload_cache_ttl`) — it is the only point that sees tools,
            # system and messages together and can order their TTLs.
            kwargs["tools"] = prepared_tools
            # OpenRouter's implicit default keeps neutral intent out of its parameter filter.
            if tool_choice != "auto":
                kwargs["tool_choice"] = tool_choice

        # The public /models catalogue doesn't describe another API namespace,
        # even when both use OpenRouter's dialect and the same model id.
        dropped: List[str] = []
        if public_openrouter:
            # A no-proxy worker uses only its already-warm public cache. The ordinary
            # path may also adopt the recorded public catalogue. Unknown means no stripping.
            supported = None
            if not skip_capability_fetch:
                supported = self._get_supported_parameters(resolved_model)
            elif self._SUPPORTED_PARAMS_FETCHED:
                supported = self._SUPPORTED_PARAMS_CACHE.get(resolved_model)
            if supported is not None:
                dropped = [param for param in _OPTIONAL_DROPPABLE_PARAMS if param not in supported and param in kwargs]
                note_provider_metadata_drop_fields(dropped)
        # The pool check prices this request as sent: its tool list with the server tool, and the fields a
        # ``require_parameters`` filter matches against an endpoint's ``supported_parameters``: those this body
        # carries to the wire (``_REQUIRE_MATCHED``), its reasoning object always, a field dropped just above never.
        routing = openrouter_chat_routing(
            target, messages, tools=[*(tools or []), *([server_web_tool] if server_web_tool else [])],
            reply_tokens=max_tokens, parameters=frozenset({"reasoning", *_REQUIRE_MATCHED.intersection(kwargs)}
                                                          - set(dropped)))
        if routing:
            extra_body["provider"] = routing
        apply_chat_compression_policy(target.get("base_url"), kwargs)
        apply_pdf_engine_policy(target.get("base_url"), kwargs)
        apply_processing_preference(target, kwargs)
        seal_openrouter_session_id(target, kwargs)
        if (allow_message_cache and cache_model.startswith("anthropic/")
                and (layout := self._cache_declared_system_context(messages, kwargs))):
            target["wire_layout"] = layout
        return kwargs

    def _responses_kwargs(self, target: Dict[str, Any], messages: List[Dict[str, Any]], max_tokens: int,
                          tool_choice: Any, temperature: Optional[float], tools: Optional[List[Dict[str, Any]]],
                          response_format: Optional[Dict[str, Any]], cache_affinity: str, stream: bool) -> Dict[str, Any]:
        """One direct OpenAI Responses body: the same sanitized tools, effort, affinity key and processing as Chat."""
        model = str(target.get("usage_model") or target.get("resolved_model") or "")
        kwargs = responses_payload(
            target, messages, effort=target["requested_reasoning_effort"], max_tokens=max_tokens,
            tool_choice=tool_choice, temperature=temperature, response_format=response_format, stream=stream,
            tools=[{k: v for k, v in tool.items() if k != "cache_control"} for tool in self._sanitize_chat_completion_tools(tools)],
            cache_identity=self._prompt_cache_identity(model, messages) or self._explicit_cache_affinity_identity(model, cache_affinity))
        apply_processing_preference(target, kwargs)
        return kwargs

    def _normalize_remote_response(
        self,
        resp_dict: Dict[str, Any],
        target: Dict[str, Any],
        skip_cost_fetch: bool = False,
        prompt_cache_ttl: Optional[str] = None,
        wire_completion: Any = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Normalize a reply without generation lookup; skip_cost_fetch also skips tariffs.

        A Responses reply is read through ``openai_responses.completion_view`` and leaves with its exact items
        and terminal facts attached (``attach_reply_facts``); every other step is the one Chat takes."""
        responses_facts = None
        cost, cost_invalid, cost_basis = response_reported_price(
            resp_dict, dict(resp_dict.get("usage") or {}), getattr(wire_completion, "total_cost_usd", None))
        if target.get("provider") == "aimlapi" and cost is None and not cost_invalid:
            cost = aimlapi_reported_cost(resp_dict)  # the reply's own charged amount; unknown stays None
        if responses_route(target):
            # Only an explicit incomplete_details.reason is a reported ending; completed Chat labels are synthesized.
            details = resp_dict.get("incomplete_details") if resp_dict.get("status") == "incomplete" else None
            reported = details if isinstance(details, dict) else {}
            resp_dict, responses_facts = completion_view(resp_dict)
        usage = dict(resp_dict.get("usage") or {})
        for host_key in REPLY_FACT_KEYS:  # host-owned terminal facts: a provider usage extension never sets them
            usage.pop(host_key, None)
        if is_go_chat_route(target.get("provider"), target.get("base_url")):
            normalize_go_price(usage)
        else:
            # What the reply consumed (a BYOK reply: gateway charge + provider-billed share).
            usage["cost"] = cost
            usage.pop("cost_estimated", None)  # Only the host's estimator below sets this flag.
            usage.pop("cost_invalid", None)  # Host fact, never a provider usage extension.
            if cost_invalid:
                usage["cost_invalid"] = True
            if cost_basis:
                usage["cost_basis"] = cost_basis
        usage.pop("processing", None)  # The adapter constructs this receipt, including on compatible endpoints.
        usage.pop("service_tier", None)
        if "service_tier" in resp_dict:
            usage["service_tier"] = resp_dict["service_tier"]
        attach_processing_receipt(target, usage)
        usage.pop("stream_receipt", None)  # host-owned stream receipt, never a provider usage extension
        # Physical timings are ledger facts (settlement reads the attempt's own), never returned usage.
        usage.pop("duration_ms", None)
        usage.pop("ttft_ms", None)
        if (wire_completion is None or isinstance(wire_completion, AssembledResponse)) and isinstance(
                resp_dict.get("_stream_receipt"), dict):
            usage["stream_receipt"] = dict(resp_dict["_stream_receipt"])
        if isinstance(usage, dict):
            # These keys are host-owned projections of designated outer fields;
            # provider usage extensions must not spoof their provenance.
            # Only the native adapter states a bounded input count and the load it answered under.
            for native_fact in ("capacity_input_tokens", "ollama_load_statement", "ollama_context"):
                usage.pop(native_fact, None)
            usage.pop("reported_model", None)
            usage.pop("route_notice", None)
            usage.pop("route_caution", None)
            usage.pop("route_caution_key", None)
            usage.pop("response_finish_reason", None)
            usage.pop(LATER_OUTPUT_LIMIT_USAGE_KEY, None)
            usage.pop("response_provider", None)
            usage.pop("reasoning_pin", None)
            usage.pop("reasoning_effort_clamped", None)
            usage.pop("provider_error", None)
            usage.pop("wire_layout", None)
            usage.pop(REPORTED_TOKENS_KEY, None)
            # The projected wire shape of THIS call's candidate (per-call target, never a
            # thread-local): the request blob keeps the canonical messages, the sealed
            # physical candidate keeps the exact wire, this fact says which one was sent.
            if isinstance(target.get("wire_layout"), dict):
                usage["wire_layout"] = dict(target["wire_layout"])
        # An HTTP-200 that carried a provider body-error (OpenRouter passes
        # 429/5xx through the body) reaches here only when a same-model reroute
        # was unavailable or also errored. Surface it as a typed marker so the
        # caller classifies it as a real rate_limit/provider_transient instead of
        # a blank finish_reason=null "incomplete response".
        _body_err = self._provider_body_error(resp_dict)
        if _body_err:
            usage["provider_error"] = body_error_facts(_body_err, self._is_transient_body_error(_body_err))
        choices = resp_dict.get("choices") or [{}]
        first_choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        msg = dict(first_choice.get("message") or {})
        # Keep the existing reader unchanged. Round telemetry uses the original choice, before bounding.
        finish_reason = first_choice.get("finish_reason")
        if "finish_reason" in first_choice:
            usage["response_finish_reason"] = _bounded_response_metadata_label(finish_reason)
        if responses_facts is not None:
            preserve_round_finish(usage, msg, value=reported.get("reason"), present="reason" in reported)
        else:
            preserve_round_finish(usage, msg, value=finish_reason, present="finish_reason" in first_choice and (
                wire_completion is None or isinstance(wire_completion, AssembledResponse)
                or sdk_choice_has_finish_reason(wire_completion, finish_reason)))
        # The first finish stays every reader's. A real stream's receipt may name this choice's output limit stated
        # after it (``llm_stream``: Chat only); that label rides beside it for ordinary call admission alone.
        later = (usage.get("stream_receipt") or {}).get("later_output_limits") or {}
        if isinstance(wire_completion, AssembledResponse) and (label := later.get(str(first_choice.get("index")))):
            usage[LATER_OUTPUT_LIMIT_USAGE_KEY] = label
        response_provider = _bounded_response_metadata_label(resp_dict.get("provider"))
        if response_provider is not None:
            # This optional upstream serving label never replaces the accounting
            # provider assigned below.
            usage["response_provider"] = response_provider
        reported_model = _bounded_response_metadata_label(resp_dict.get("model"))
        if reported_model is not None:
            # The model this reply names in its own outer field (a Responses reply's too, through
            # ``completion_view``). It never replaces the accounting ``resolved_model`` assigned below:
            # that is the request target the price and ledger row stay under, not what answered.
            usage["reported_model"] = reported_model
        if resp_dict.get("id") and "response_id" not in msg:
            msg["response_id"] = resp_dict["id"]

        # OpenAI SDK model_dump() adds nullable fields that strict OpenAI-compatible
        # providers reject as extra inputs when the message re-enters conversation history.
        strip_empty_sdk_fields(msg)
        annotations = msg.get("annotations") if isinstance(msg.get("annotations"), list) else []
        web_sources: List[Dict[str, str]] = []
        for annotation in annotations:
            if not isinstance(annotation, dict):
                continue
            citation = annotation.get("url_citation") if isinstance(annotation.get("url_citation"), dict) else annotation
            url = str(citation.get("url") or "").strip() if isinstance(citation, dict) else ""
            if not url:
                continue
            web_sources.append({
                "url": url[:500],
                "title": str(citation.get("title") or "")[:300] if isinstance(citation, dict) else "",
                "content": str(citation.get("content") or citation.get("snippet") or "")[:1000] if isinstance(citation, dict) else "",
            })
        if web_sources:
            usage["web_search_sources"] = web_sources[:20]
        # Provider response annotations are transport metadata, not valid chat
        # input fields for the next round. Persist harvested citations in usage.
        msg.pop("annotations", None)
        if isinstance(usage.get("server_tool_use"), dict):
            usage["server_tool_use"] = dict(usage["server_tool_use"])
        # Provider-private reasoning text on the direct lanes: Cloud.ru/Z.ai/OpenAI
        # keep their strip (v6.39 B1: Cloud.ru rejects echoed ``reasoning_content``
        # with 400). Generic ``openai-compatible`` follows "unknown is not no":
        # string ``reasoning_content`` (explicit ``""`` included) stays on the
        # canonical message and replays on the same route, while strict servers
        # refusing it adapt via ``request_wire_recovery`` (``messages.reasoning_content``).
        # DeepSeek requires its echo on tool-bearing turns; MiniMax keeps both
        # continuation carriers verbatim. Non-string extras leave before display
        # splitting so a malformed extra never masks ``<think>`` separation.
        provider = str(target.get("provider") or "")
        if provider == "openai-compatible":
            if "reasoning_content" in msg and not isinstance(msg.get("reasoning_content"), str):
                msg.pop("reasoning_content", None)
            if not isinstance(msg.get("reasoning_content"), str):
                # Native Ollama and compatible local servers share the built-in lane's reader.
                # Explicit string reasoning_content (including "") means the server already separated it.
                from ouroboros.llm_local import split_message_reasoning
                split_message_reasoning(msg)
        # MiniMax's two continuation carriers stay verbatim, including unknown
        # shapes. Retention does not make an opaque value displayable or portable.
        if provider not in {"deepseek", "minimax", "openai-compatible"}:
            msg.pop("reasoning_content", None)
        elif provider == "deepseek" and not isinstance(msg.get("reasoning_content", ""), str):
            # The SDK surfaces server extras verbatim (same hazard the
            # refusal/annotations pops above guard): a null here would live on
            # the canonical assistant turn forever and the direct lane has no
            # message-level 400 recovery. Only strings enter the transcript.
            msg.pop("reasoning_content", None)

        # The billing-shaped counters hold a reported count or nothing: a malformed one (negative, fractional,
        # not a number) is neither lifted nor left for a later fold or tariff to read as a number.
        malformed = malformed_token_counts(usage)
        # The ledger's reading of the reply as reported (``cache_read_count``): the details block wins, DeepSeek's
        # top-level prompt_cache_hit_tokens mirror is the fallback, and a reported zero is a measurement.
        cache_read = cache_read_count(usage)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens"):
            if usage.get(key) is not None:
                usage[key] = _reported_token_count(usage, key)
        # A positive count is lifted to the top level. A zero is written there only when the reply's other names
        # would read as something else in the event (``event_token_counts``, whose own order puts the top-level
        # names first); reported nowhere else, it stays where the reply put it.
        if cache_read or (cache_read == 0 and event_token_counts(usage)["cached_tokens"] != 0):
            usage["cached_tokens"] = cache_read
        # LM Studio MLX exposes prefix-cache hits only in stderr/logs, not
        # OpenAI-compatible usage; cached_tokens=0 is therefore expected.

        write_split = self._cache_write_split(usage)
        written, invalid_write = cache_write_total(usage, write_split)
        usage.pop("cache_write_tokens_invalid", None)
        if invalid_write:
            usage["cache_write_tokens_invalid"] = True
            usage["cache_write_tokens"] = written
        if write_split:
            usage["cache_write_tokens_by_ttl"] = write_split
        # A zero reported only inside Responses details stays there. A complete pair of bins establishes a total.
        if written is not None and (responses_facts is None or written or write_split or "cache_write_tokens" in usage):
            usage["cache_write_tokens"] = written

        usage["provider"] = str(target.get("provider") or "openrouter")
        from ouroboros.provider_connections import PROVIDER_KINDS
        if target.get("connection") or usage["provider"] in PROVIDER_KINDS:
            usage["connection"] = str(target.get("connection") or "default")
        usage["resolved_model"] = str(target.get("usage_model") or target.get("resolved_model") or "")
        terminal = current_wire_candidate()  # the TTL the terminal candidate carried, after any hint repair
        prompt_cache_ttl = _applied_payload_cache_ttl(terminal.physical_payload()) if terminal is not None else prompt_cache_ttl
        if prompt_cache_ttl and not usage.get("prompt_cache_ttl"):
            usage["prompt_cache_ttl"] = prompt_cache_ttl
        if usage["provider"] == "deepseek" and usage.get("cost") is None and not usage.get("cost_invalid"):
            from ouroboros._usage_settlement import settled_cost_facts

            usage.update(settled_cost_facts(usage))  # its attempt row's pinned amount, never a fresh price
        counts = text_token_counts(usage)  # the ledger's reading: an unreported count stays None, never 0
        has_nontext_input = bool(target.get("received_has_nontext_input"))
        if (usage.get("cost") is None and not usage.get("cost_invalid") and not usage.get("provider_reported_cost_only")
                and any(counts)):
            from ouroboros._usage_settlement import has_nontext_usage
            from ouroboros.pricing import estimate_cost_optional

            # The ledger's rules: reported audio or image usage is never priced as text, and a malformed count is
            # no observed zero. A reported bill stays.
            nontext_usage = has_nontext_usage(usage)
            estimated_cost = None if nontext_usage or malformed else estimate_cost_optional(
                usage["resolved_model"],
                *counts,
                cache_usage=cache_pricing_usage(usage, written, write_split),
                allow_live_fetch=not skip_cost_fetch,
                provider=usage["provider"],
                **({"has_nontext_input": True} if has_nontext_input else {}),
                **({"processing_mode": observed_processing_mode(usage["provider"], usage)}
                   if usage.get("processing") else {}),
            )
            if estimated_cost is not None:
                usage["cost"] = estimated_cost
                usage["cost_estimated"] = True
            elif has_nontext_input and usage["provider"] == "openrouter" and not nontext_usage and not malformed:
                # Prevent downstream display normalizers (pricing.normalize_usage_cost) from re-estimating
                # an unverified or media-metered OpenRouter multimodal call from the model-level catalog.
                usage["provider_reported_cost_only"] = True
        if usage.get("cost") is None:
            usage["cost"] = None
            if malformed:  # settlement's own fact: the loop's estimator stays off the malformed count as well
                usage["cost_coverage"] = "partial"
        usage["cost_final"] = bool(
            usage.get("cost") is not None and not usage.get("cost_estimated")
        )
        # Merge the tier note staged at build (DeepSeek/MiniMax/Z.ai/QwenCloud/public-OpenRouter projections);
        # normal dispatch adaptation is disclosed through usage.request_wire.
        _clamp_note = self._pop_effort_clamp_disclosure()
        if _clamp_note:
            usage["reasoning_effort_clamped"] = _clamp_note
        # Same disclosure norm for a ≤4-cap cache-marker reduction (v6.77.0): never silent.
        _cache_note = self._pop_thread_disclosure("_cache_breakpoint_tls")
        if _cache_note:
            usage["prompt_cache_breakpoints_reduced"] = _cache_note
        # Why same-model provider failover was withheld on THIS call (issue #468):
        # typed, bounded, and read off the terminal sent candidate — never a guess.
        from ouroboros.reasoning_artifacts import pop_reasoning_pin_note

        _pin_note = pop_reasoning_pin_note()
        if _pin_note:
            usage["reasoning_pin"] = _pin_note
        from ouroboros.openai_chat_dispatch import normalize_direct_openai_completion

        if responses_facts is not None:
            msg, usage = attach_reply_facts(msg, usage, responses_facts, target)
        msg, usage = normalize_direct_openai_completion(msg, usage, wire_completion)
        _custom_receipts = usage.get("_request_wire_custom_receipts", ())
        finalize_wire_response(msg, usage, custom_receipts=_custom_receipts)
        return msg, usage

    @staticmethod
    def extract_display_reasoning(msg: Dict[str, Any]) -> str:
        """Provider-agnostic, SHAPE-based reader for human-readable reasoning to NARRATE in an
        otherwise-empty tool-round bubble. Reads only the readable forms a provider may already
        leave on the normalized message — flat ``reasoning`` (OpenRouter / some OpenAI-compatible),
        structured ``reasoning_details`` of readable types, or ``content`` thinking/thought blocks
        (Anthropic ``thinking`` / Gemini ``part.thought``) — and SKIPS opaque/encrypted payloads
        (``reasoning.encrypted``, ``redacted_thinking``, signature/data-only blocks), which carry no
        display text and must round-trip byte-for-byte. DISPLAY-ONLY: the caller keeps the result in
        a local variable and never appends it to the transcript nor sends it to a provider — the raw
        fields it reads are already on the message and handled by the outbound scrubbers."""
        if not isinstance(msg, dict):
            return ""
        parts: List[str] = []

        flat = msg.get("reasoning")
        if isinstance(flat, str) and flat.strip():
            parts.append(flat.strip())

        details = msg.get("reasoning_details")
        if isinstance(details, list):
            for d in details:
                if not isinstance(d, dict):
                    continue
                if str(d.get("type") or "") in ("reasoning.text", "reasoning.summary"):
                    txt = d.get("text") or d.get("summary")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt.strip())
                # reasoning.encrypted / signature / data-only payloads are opaque -> skipped.

        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = str(block.get("type") or "")
                if btype == "thinking":
                    txt = block.get("thinking")
                elif btype == "reasoning":
                    txt = block.get("text") or block.get("reasoning")
                elif block.get("thought") is True:  # Gemini part.thought == true
                    txt = block.get("text")
                else:
                    continue  # text / tool_use / redacted_thinking / encrypted -> not display text
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt.strip())

        # De-dup across the whole set (order-preserving): a provider often carries the SAME
        # readable rollup in both flat ``reasoning`` and a ``reasoning.summary`` detail (verified
        # against live gpt-5.5), so a consecutive-only check would still double it.
        deduped: List[str] = []
        seen: Set[str] = set()
        for p in parts:
            if p not in seen:
                seen.add(p)
                deduped.append(p)
        return "\n".join(deduped).strip()



def openrouter_web_search_server_tool(
    *,
    api_key: str,
    model: str,
    query: str,
    search_context_size: str,
    accounting_scope: Optional[UsageScope] = None,
    timeout: Optional[float] = None,
    processing_preference: str | None = None,
    target: Optional[Dict[str, Any]] = None,
    _recovery: Any,
) -> Any:
    """Run OpenRouter's provider-owned web_search server tool.

    ``target`` is the search leg's resolved connection (``llm_routing.resolve_target``): the send carries its
    endpoint, credential, billing identity (``usage_model``) and provider routing, merged
    as a chat send merges it (``_resolve_or_provider``), so a named connection's restrictions hold and it is
    priced as that connection. Wire policy follows the endpoint and denies redirects. Without a target:
    the public OpenRouter endpoint and supplied ``api_key``.
    The tier and the public API's compression opt-out (``disable_context_compression``) ride as on any Chat send;
    the server tool's per-use charge leaves the reservation unknown (``llm_routing.carries_add_on_charge``)."""

    from ouroboros.net_transport import web_search_openai_client
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.usage_accounting import current_usage_scope
    from dataclasses import replace

    from ouroboros.llm_routing import openrouter_transport
    from ouroboros.openrouter_attribution import PUBLIC_OPENROUTER_BASE_URL

    include_metadata = target is not None
    target = dict(target) if target is not None else {
        "provider": "openrouter", "usage_model": model, "resolved_model": model,
        "api_key": api_key, "base_url": PUBLIC_OPENROUTER_BASE_URL}
    target.update(openrouter_transport(target["base_url"], include_metadata=include_metadata))
    target["processing_preference"] = resolve_processing_preference("websearch", override=processing_preference)

    client = web_search_openai_client(
        api_key=target["api_key"],
        base_url=target["base_url"],
        timeout=timeout,
        default_headers=dict(target.get("default_headers") or {}),
        follow_redirects=False,
    )
    payload = dict(
        model=str(target.get("resolved_model") or model),
        messages=[{"role": "user", "content": query}],
        tools=[{
            "type": "openrouter:web_search",
            "parameters": {
                "search_context_size": search_context_size,
                "max_total_results": 10,
            },
        }],
    )
    routing = _resolve_or_provider(target.get("provider_routing"))
    if routing:
        payload["extra_body"] = {"provider": routing}
    disable_context_compression(target, payload)  # a Chat request like any other there: the same public-API rule
    apply_processing_preference(target, payload)
    if timeout is not None:
        payload["timeout"] = float(timeout)  # the leg's own bound: each send narrows it, never replaces it (#572)
    scope = replace(accounting_scope or current_usage_scope() or UsageScope(), source="web_search.openrouter")
    with usage_scope(scope):
        return _recovery(client.chat.completions.create, payload, target, search_server_tool=True)
