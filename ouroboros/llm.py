"""LLM client for OpenRouter, direct providers, and optional local inference."""

from __future__ import annotations

import asyncio
import copy  # noqa: F401  (prior import surface)
import hashlib  # noqa: F401  (prior import surface)
import inspect  # noqa: F401  (prior import surface)
import json
import logging
import re
import threading  # noqa: F401  (prior import surface)
import time  # noqa: F401  (prior import surface)
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from ouroboros.model_wait import dispatch_deadline_remaining_sec, model_waitable
from ouroboros._usage_response import UnusableReplyError, usage_reply_unfinished, usage_reply_usability
from ouroboros.deadline_utils import caller_deadline_scoped

from ouroboros.anthropic_native_custody import (  # noqa: F401  (prior import surface)
    anthropic_replay_scoped,
    custody_private_key,
    is_replayed_native_content,
    mark_replayed_receipts_consumed,
    native_content_for_replay,
    retain_native_assistant_content,
    scrub_native_custody,
)
from ouroboros.context_budget import (  # noqa: F401
    CONTEXT_OVERFLOW_CODES,
    context_overflow_message,
)
from ouroboros.llm_anthropic import (

    anthropic_web_search_server_tool as _anthropic_web_search_server_tool,
    _AnthropicLaneMixin,  # noqa: F401
)
from ouroboros.llm_attempt import (
    _attempt_request,  # noqa: F401 -- historical public import surface
    PROVIDER_POLICY_REFUSAL,  # noqa: F401
    ProviderPolicyRefusal,  # noqa: F401
    _applied_payload_cache_ttl,  # noqa: F401
    _CACHE_TTL_SECONDS,  # noqa: F401
    _canonical_candidate_bytes,  # noqa: F401
    _candidate_before_dispatch,  # noqa: F401 -- historical public import surface
    _execute_candidate_async,  # noqa: F401
    _execute_candidate,  # noqa: F401 -- historical public import surface
    _physical_candidate,  # noqa: F401 -- historical public import surface
    _finalized_physical_candidate,  # noqa: F401
    _is_provider_policy_refusal,  # noqa: F401
    _PayloadCachePolicyMixin,  # noqa: F401
    _route_normalizes_cache_breakpoints,  # noqa: F401
    _VALID_CACHE_TTLS,  # noqa: F401
    cache_ttl_seconds,  # noqa: F401
    supports_message_cache_control,  # noqa: F401
    apply_processing_preference,  # noqa: F401 -- historical public import surface
    processing_contract_headers,  # noqa: F401 -- historical public import surface
)
from ouroboros.llm_capability_policy import (
    _CapabilityPolicyMixin,  # noqa: F401
    _OPTIONAL_DROPPABLE_PARAMS,  # noqa: F401
    _OPTIONAL_SAMPLING_PARAMS,  # noqa: F401
    normalize_reasoning_effort,  # noqa: F401
)
from ouroboros.llm_fallback import (
    _RecoveryLadderMixin,  # noqa: F401
)
from ouroboros.llm_gigachat import (
    _GigaChatLaneMixin,  # noqa: F401
)
from ouroboros.context_budget import estimate_message_chars as _estimate_message_chars  # noqa: F401 -- the historical private name
from ouroboros.llm_local import (
    _LocalLaneMixin,  # noqa: F401
    LocalContextTooLargeError,  # noqa: F401
    leading_thought,
    outside_code,
)
from ouroboros.llm_messages import (
    _MessageShapingMixin,  # noqa: F401
)
from ouroboros.local_reply_grammar import LINE_END, _code_line
from ouroboros.llm_openai_compatible import (

    openrouter_web_search_server_tool as _openrouter_web_search_server_tool,
    _bounded_response_metadata_label,  # noqa: F401
    _FALSE_LIKE_ENV_VALUES,  # noqa: F401
    _OpenAICompatibleLaneMixin,  # noqa: F401
    _RESPONSE_METADATA_LABEL_MAX_CHARS,  # noqa: F401
    resolve_service_effort,
)
from ouroboros.llm_pricing import (
    add_usage,  # noqa: F401
    fetch_cloudru_pricing,  # noqa: F401
    fetch_openrouter_pricing,  # noqa: F401
)
from ouroboros.llm_routing import (
    _OR_PROVIDER_PRESETS,  # noqa: F401
    _ProviderRoutingMixin,  # noqa: F401
    _resolve_or_provider,  # noqa: F401
)
from ouroboros.llm_routing import _create_fn, _reply_dict
from ouroboros.provider_models import (  # noqa: F401  (prior import surface)
    DEEPSEEK_BASE_URL,
    OPENROUTER_DEFAULTS,
    PROVIDER_PREFIXES,
    normalize_anthropic_model_id,
    normalize_deepseek_reasoning_effort,
    normalize_model_identity,
    resolve_minimax_base_url,
)
from ouroboros.request_wire_recovery import (
    SchemaReader,
    finalize_wire_response,  # noqa: F401
    note_provider_metadata_drop_fields,  # noqa: F401
    note_wire_send_failed,  # noqa: F401
    note_wire_send_succeeded,  # noqa: F401
    plan_next_wire_retry,  # noqa: F401
    prepare_wire_payload_for_send,  # noqa: F401
    request_wire_call_scope,
    request_wire_scoped,
)
from ouroboros.request_wire_recovery import resolve_temperature_hint
from ouroboros.transport_custody import is_loopback_base_url  # noqa: F401
from ouroboros.openrouter_attribution import OPENROUTER_APP_HEADERS  # noqa: F401 -- historical public import surface
from ouroboros.usage_accounting import (
    AttemptRequest,  # noqa: F401
    PhysicalAttemptCapture,  # noqa: F401
    PhysicalAttemptPreconditionFailed,  # noqa: F401
    PhysicalAttemptPreparationFailed,  # noqa: F401
    UsageAccountingError,  # noqa: F401
    UsageScope,
    capture_attempt_ids,
    current_physical_attempt_context,  # noqa: F401
    current_physical_attempt_predicate,  # noqa: F401
    current_usage_scope,  # noqa: F401
    execute_physical_attempt,  # noqa: F401
    execute_physical_attempt_async,  # noqa: F401
    last_physical_attempt_capture,  # noqa: F401
    usage_scope,  # noqa: F401 -- historical public import surface
    )
from ouroboros.utils import sanitize_tool_result_for_log, transport_no_proxy  # noqa: F401
from ouroboros.config import runtime_setting

log = logging.getLogger(__name__)

DEFAULT_LIGHT_MODEL = OPENROUTER_DEFAULTS["light"]


def _declared_types(schema: Any) -> Set[str]:
    """The JSON types a parameter schema allows, through ``anyOf``/``oneOf`` branches too."""
    if not isinstance(schema, dict):
        return set()
    kinds = schema.get("type")
    found = {kinds} if isinstance(kinds, str) else {
        kind for kind in (kinds if isinstance(kinds, (list, tuple)) else ()) if isinstance(kind, str)}
    for key in ("anyOf", "oneOf"):
        branches = schema.get(key)
        for branch in branches if isinstance(branches, (list, tuple)) else ():
            found |= _declared_types(branch)
    return found


def _xml_tool_argument(value: str, schema: Any) -> Any:
    """One ``<parameter>`` value typed as the tool declares it: the template writes strings raw, other values as
    JSON. A value a string may hold stays text; an undeclared one stays text unless it is a JSON object or array."""
    kinds = _declared_types(schema)
    if "string" in kinds:
        return value
    if "boolean" in kinds and value.strip() in ("True", "False"):
        return value.strip() == "True"
    try:
        parsed = json.loads(value)
    except ValueError:
        return value
    if not kinds and not isinstance(parsed, (dict, list)):
        return value
    return parsed


# What ``_strip_reasoning_wrappers`` pairs: the tag's kind is the group that matched, never its letters as written.
_WRAPPER_TAG = re.compile(r"<(/?)(?:(think)|(reasoning))>", re.IGNORECASE)
_THOUGHT_OPENER = re.compile(r"<(?:think|reasoning)>", re.IGNORECASE)
_CALL_MARKER = re.compile("<tool_call>")


def _first_call_line(text: str) -> int:
    """Where the first ``<tool_call>`` that opens a line of a reply's visible ``text`` stands, else -1: the first
    visible character of its line (the visible text's own start counts as a line's start), outside Markdown code
    (``llm_local.code_ranges``: a fenced block, closed or still open at the end of the reply, a line indented four
    spaces or by a tab, inline code). A blockquote's ``>`` or any other text before it keeps it inside that line."""
    return next((call.start() for call, first, _last in outside_code(text, _CALL_MARKER) if first == call.start()), -1)


def _tool_call_bodies(text: str, i: int = 0) -> Optional[List[str]]:
    """The bodies of ``text[i:]`` when it is nothing but ``<tool_call>`` blocks, else None. A JSON body is read by the
    JSON decoder, so a string argument may itself contain ``</tool_call>``. A block that starts a new line
    (``local_reply_grammar.LINE_END``) after the one before must not be indented as Markdown code there
    (``local_reply_grammar._code_line``): then all of it is text."""
    decoder, bodies, n = json.JSONDecoder(), [], len(text)
    while True:
        gap = i
        while i < n and text[i].isspace():
            i += 1
        if i == n:
            return bodies or None
        if not text.startswith("<tool_call>", i) or (bodies and LINE_END.search(text, gap, i) and _code_line(text, i, gap)):
            return None
        i += len("<tool_call>")
        while i < n and text[i].isspace():
            i += 1
        end = None
        if text.startswith("{", i):
            try:
                end = decoder.raw_decode(text, i)[1]
            except ValueError:
                end = None  # a double-brace or malformed object: its own reader decides below
        if end is None:
            end = text.find("</tool_call>", i)
            if end < 0:
                return None
        body, j = text[i:end], end
        while j < n and text[j].isspace():
            j += 1
        if not text.startswith("</tool_call>", j):
            return None
        bodies.append(body.strip())
        i = j + len("</tool_call>")


def _parse_tool_call_block(body: str, tool_schemas: Optional[Dict[str, Any]],
                           schema_lookup: Optional[Callable[[str], Any]] = None) -> Tuple[str, Dict[str, Any]]:
    """``(name, arguments)`` of one ``<tool_call>`` body: a JSON object (Qwen3 and earlier) or a
    ``<function=NAME><parameter=KEY>VALUE</parameter>…</function>`` block (Qwen3.5 and later), whose values a tool's
    parameters schema types: the request's own (``tool_schemas``), else ``schema_lookup``'s for a tool outside it."""
    if body.startswith("{"):
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            if body.startswith("{{") and body.endswith("}}"):
                obj = json.loads(body[1:-1])
            else:
                raise
        if not isinstance(obj, dict):
            raise ValueError("tool_call payload must be an object")
        return str(obj.get("name", "")).strip(), obj.get("arguments", {})
    if not body.startswith("<function=") or not body.endswith("</function>"):
        raise ValueError("tool_call is neither a JSON object nor a <function=...> block")
    gt = body.find(">", len("<function="))
    if gt < 0 or gt >= len(body) - len("</function>"):
        raise ValueError("tool_call is neither a JSON object nor a <function=...> block")
    name = body[len("<function="):gt]
    if not name or any(ch.isspace() for ch in name):
        raise ValueError("tool_call is neither a JSON object nor a <function=...> block")
    inner = body[gt + 1:-len("</function>")]
    param_open = re.compile(r"<parameter=([^>\s]+)>")
    params: List[Tuple[str, str]] = []
    pos, n = 0, len(inner)
    while pos < n:
        while pos < n and inner[pos].isspace():
            pos += 1
        if pos == n:
            break
        om = param_open.match(inner, pos)
        if om is None:
            raise ValueError("text outside <parameter> blocks")
        close_pos = inner.find("</parameter>", om.end())
        if close_pos < 0:
            raise ValueError("text outside <parameter> blocks")
        val = inner[om.end():close_pos]
        if val.startswith("\n"):
            val = val[1:]
        if val.endswith("\n"):
            val = val[:-1]
        params.append((om.group(1), val))
        pos = close_pos + len("</parameter>")
    schema = (tool_schemas or {}).get(name) if isinstance(tool_schemas, dict) else None
    if schema is None and schema_lookup is not None:
        schema = schema_lookup(name)
    properties = schema.get("properties") if isinstance(schema, dict) else None
    properties = properties if isinstance(properties, dict) else {}
    return name, {key: _xml_tool_argument(value, properties.get(key)) for key, value in params}


def _one_shot_result(result: Tuple[Dict[str, Any], Dict[str, Any]],
                     tools: Optional[List[Dict[str, Any]]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """A tool-less call has no loop to continue an intermediate or unfinished reply in: it and a provider-stated
    non-result (``reply_usability``) reach the caller as ``UnusableReplyError`` before any text or JSON is parsed."""
    usability = usage_reply_usability(result[1], result[0])
    if not tools and usability == "usable" and usage_reply_unfinished(result[1]):
        usability = "unfinished"
    if not tools and usability != "usable":
        raise UnusableReplyError(usability, result[0], result[1])
    return result


class LLMClient(
    _PayloadCachePolicyMixin,
    _CapabilityPolicyMixin,
    _ProviderRoutingMixin,
    _MessageShapingMixin,
    _RecoveryLadderMixin,
    _AnthropicLaneMixin,
    _GigaChatLaneMixin,
    _LocalLaneMixin,
    _OpenAICompatibleLaneMixin,
):
    """LLM API wrapper. Routes calls to OpenRouter or a local llama-cpp-python server."""

    def __init__(self, api_key: Optional[str] = None):
        # Route resolution owns credentials at dispatch. Constructing an ordinary
        # actor for preparation must not fetch an unused provider key.
        self._api_key_override = api_key
        self._client = None
        self._client_api_key: Optional[str] = None
        self._async_client = None
        self._async_client_api_key: Optional[str] = None
        self._local_clients: Dict[bool, Tuple[int, Any]] = {}
        self._remote_clients: Dict[Tuple[str, str, str, Tuple[Tuple[str, str], ...]], Any] = {}
        self._async_remote_clients: Dict[Tuple[str, str, str, Tuple[Tuple[str, str], ...]], Any] = {}
        self._gigachat_clients: Dict[Tuple[str, str, str, str, str, bool], Any] = {}

    @caller_deadline_scoped
    @model_waitable
    def chat(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        reasoning_effort: str = "medium",
        max_tokens: int = 65536,
        tool_choice: str = "auto",
        use_local: bool = False,
        temperature: Optional[float] = None,
        no_proxy: bool = False,
        timeout: Optional[float] = None,
        allow_server_web_search: bool = False,
        response_format: Optional[Dict[str, Any]] = None,
        cache_affinity: str = "",
        bypass_response_cache: bool = False,
        model_role: str = "",
        model_poll_control: Any = None,
        model_operation_observer: Any = None,
        model_account_override: str | None = None,
        model_turn_state: Any = None,
        default_temperature: Optional[float] = None,
        stream: bool = False,
        caller_deadline_ts: Optional[float] = None,
        caller_execution_deadline: Optional[float] = None,
        wait_for_resources: bool = True,
        processing_preference: str | None = None,
        caller_dispatch_deadline_ts: Optional[float] = None,
        chat_conversation_id: str = "",
        processing_connection: tuple[str, str] | None = None,
        schema_reader: Optional[SchemaReader] = None,
        work_role: str = "",
        *,
        tools_optional: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Single LLM call returning (message, usage); no_proxy avoids macOS fork proxy crashes.

        ``response_format`` (e.g. ``{"type": "json_object"}``) is request intent: the
        OpenAI-compatible/OpenRouter lanes carry it; local, Anthropic-native and GigaChat
        routes ignore it; Claudexor refuses any non-``None`` value before creating the
        operation (``unsupported_parameter``). ``supports_response_format`` answers only
        whether a route carries the field, not whether a model accepts every format.
        Where it is not carried, omit it and ask for JSON in the prompt.

        ``default_temperature`` is a host hint, unlike explicit ``temperature``.
        Resolve it on this invocation's effective route after any model wait:
        raw model operations defer to provider defaults; explicit values win.
        Its origin stays on the route: a bounded value refusal may withdraw a hint
        and no explicit value (``request_wire_recovery``).

        ``model_turn_state`` is the caller's optional active-turn transport slot
        (``llm_claudexor.ModelTurnState``); this seam is where a dispatch that
        leaves that transport ends the turn. ``wait_for_resources=False`` returns
        a confirmed quota/auth refusal to this caller without entering resource
        waiting; task overrides, controls and dispatched-operation custody remain.
        ``caller_dispatch_deadline_ts`` is a helper's send window, never a wait's end
        (``deadline_utils.caller_deadline_scoped``). ``chat_conversation_id`` is
        caller-owned wire affinity, separate from cache, role and billing scope;
        no identity is inherited by other calls. A service call's ``SERVICE_EFFORT`` is chosen here, on the route
        this attempt finally takes (``llm_openai_compatible.resolve_service_effort``). ``work_role`` names the role
        whose work a fallback row's send serves (``model_slots.send_processing_options``); the built-in lane's template
        switch reads it in place of ``model_role``. ``tools_optional`` (keyword only: no positional caller sets it): the
        caller takes an answer without its tools on this call (off by default); native Ollama then withholds a
        catalogue its own ``/api/show`` says the model takes no tools for (``llm_ollama_wire.payload_for``), a request
        Ollama itself refuses with the catalogue."""
        from ouroboros.delegate_start_claims import check_computer_model
        from ouroboros.llm_claudexor import turn_state_for_route
        from ouroboros.model_slots import processing_on_target

        check_computer_model(model, use_local, model_role)
        reasoning_effort = resolve_service_effort(reasoning_effort, model, use_local)
        messages = self._normalize_system_message_placement(messages)
        with request_wire_call_scope(schema_reader), capture_attempt_ids() as attempt_ids:
            if use_local:
                turn_state_for_route(model_turn_state, "local")
                role = work_role or model_role  # whose work the send serves (``work_role``)
                local_kwargs = {"timeout": timeout, **({"model_role": role} if role else {})}
                if reasoning_effort is not None:
                    local_kwargs["reasoning_effort"] = reasoning_effort
                if processing_preference is not None:
                    local_kwargs["processing_preference"] = processing_preference
                message, usage = self._chat_local(
                    messages, tools, max_tokens, tool_choice, **local_kwargs,
                )
            else:
                # The spawner's transport policy (``utils.transport_no_proxy``): a forked child
                # avoids OS proxy lookup; a spawned carrier keeps the server's policy.
                no_proxy = no_proxy or transport_no_proxy()
                target = self._resolve_remote_target(model)
                target = {**target, "processing_preference": processing_on_target(target, processing_preference, processing_connection),
                          "chat_conversation_id": chat_conversation_id}
                temperature = resolve_temperature_hint(target, temperature, default_temperature)
                message, usage = self._chat_remote(
                    target, messages, tools, reasoning_effort, max_tokens, tool_choice, temperature,
                    no_proxy=no_proxy,
                    timeout=timeout,
                    allow_server_web_search=allow_server_web_search,
                    response_format=response_format,
                    cache_affinity=cache_affinity,
                    bypass_response_cache=bypass_response_cache,
                    model_role=model_role,
                    model_poll_control=model_poll_control,
                    model_operation_observer=model_operation_observer,
                    model_account_override=model_account_override,
                    model_turn_state=turn_state_for_route(model_turn_state, target.get("provider")),
                    **({"stream": True} if stream else {}),
                    **({"tools_optional": tools_optional} if tools_optional else {}),  # a reader stays one
                )
            usage["ledger_attempt_ids"] = list(attempt_ids)
            return _one_shot_result((message, usage), tools)

    @request_wire_scoped(independent=True)
    @caller_deadline_scoped
    @model_waitable
    async def chat_async(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        reasoning_effort: str = "medium",
        max_tokens: int = 65536,
        tool_choice: str = "auto",
        temperature: Optional[float] = None,
        no_proxy: bool = False,
        timeout: Optional[float] = None,
        allow_server_web_search: bool = False,
        cache_affinity: str = "",
        model_role: str = "",
        model_poll_control: Any = None,
        model_operation_observer: Any = None,
        model_account_override: str | None = None,
        model_turn_state: Any = None,
        use_local: bool = False,
        default_temperature: Optional[float] = None,
        stream: bool = False,
        caller_deadline_ts: Optional[float] = None,
        caller_execution_deadline: Optional[float] = None,
        wait_for_resources: bool = True,
        processing_preference: str | None = None,
        caller_dispatch_deadline_ts: Optional[float] = None,
        chat_conversation_id: str = "",
        processing_connection: tuple[str, str] | None = None,
        response_format: Optional[Dict[str, Any]] = None,
        work_role: str = "",
        *,
        tools_optional: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Async remote chat; no_proxy keeps forked macOS workers off OS proxy APIs.

        Temperature hints, resource waiting and caller conversation identity
        follow ``chat``'s effective-route contract, and so does a service call's effort."""
        from ouroboros.delegate_start_claims import check_computer_model
        from ouroboros.llm_claudexor import turn_state_for_route
        from ouroboros.model_slots import processing_on_target

        check_computer_model(model, use_local, model_role)
        reasoning_effort = resolve_service_effort(reasoning_effort, model, use_local)
        messages = self._normalize_system_message_placement(messages)
        no_proxy = no_proxy or transport_no_proxy()
        if use_local:
            turn_state_for_route(model_turn_state, "local")
            from ouroboros.usage_accounting import adopt_physical_attempt_capture, last_physical_attempt_capture

            def local_call():
                adopt_physical_attempt_capture(None)
                role = work_role or model_role  # whose work the send serves (``work_role``)
                local_kwargs = {"timeout": timeout, **({"model_role": role} if role else {})}
                if reasoning_effort is not None:
                    local_kwargs["reasoning_effort"] = reasoning_effort
                if processing_preference is not None:
                    local_kwargs["processing_preference"] = processing_preference
                result = self._chat_local(messages, tools, max_tokens, tool_choice, **local_kwargs)
                return result, last_physical_attempt_capture()

            with capture_attempt_ids() as attempt_ids:
                try:
                    result, capture = await asyncio.to_thread(local_call)
                except BaseException as exc:
                    adopt_physical_attempt_capture(getattr(exc, "physical_attempt_capture", None))
                    raise
                adopt_physical_attempt_capture(capture)
            result[1]["ledger_attempt_ids"] = list(attempt_ids)
            return result
        target = self._resolve_remote_target(model)
        target = {**target, "processing_preference": processing_on_target(target, processing_preference, processing_connection),
                  "chat_conversation_id": chat_conversation_id}
        temperature = resolve_temperature_hint(target, temperature, default_temperature)
        carried_turn_state = turn_state_for_route(model_turn_state, target.get("provider"))
        if target.get("provider") == "claudexor":
            from ouroboros.llm_claudexor import chat_claudexor_async

            with capture_attempt_ids() as attempt_ids:
                result = await chat_claudexor_async(
                    target, messages, tools, reasoning_effort=reasoning_effort,
                    max_tokens=max_tokens, tool_choice=tool_choice, temperature=temperature,
                    timeout=timeout, allow_server_web_search=allow_server_web_search,
                    cache_affinity=cache_affinity, model_role=model_role,
                    model_poll_control=model_poll_control,
                    model_operation_observer=model_operation_observer,
                    **({"response_format": response_format} if response_format is not None else {}),
                    model_account_override=model_account_override,
                    model_turn_state=carried_turn_state,
                )
            result[1]["ledger_attempt_ids"] = list(attempt_ids)
            return result
        if target.get("provider") == "anthropic":
            with capture_attempt_ids() as attempt_ids:
                result = await self._chat_anthropic_async(
                    target, messages, tools, reasoning_effort,
                    max_tokens, tool_choice, temperature, no_proxy, timeout,
                    **({"stream": True} if stream else {}),
                )
            result[1]["ledger_attempt_ids"] = list(attempt_ids)
            return result
        if target.get("provider") == "gigachat":
            if tools:
                raise ValueError("chat_async does not support GigaChat tool calls")
            # The gigachat library client is synchronous; offload to a thread
            # like the Anthropic path so the event loop is never blocked.
            with capture_attempt_ids() as attempt_ids:
                result = await asyncio.to_thread(
                    self._chat_gigachat, target, messages, tools, reasoning_effort,
                    max_tokens, tool_choice, temperature, no_proxy, timeout,
                )
            result[1]["ledger_attempt_ids"] = list(attempt_ids)
            return result
        from ouroboros.llm_routing import configured_window
        from ouroboros.llm_ollama import OllamaProgramChanged, chat_ollama_async, is_ollama_async, route_notices
        retired_attempt_ids = []
        if await is_ollama_async(target, no_proxy=no_proxy, before_send=True):
            try:
                with capture_attempt_ids() as attempt_ids:
                    result = await chat_ollama_async(
                        target, messages, tools, reasoning_effort, max_tokens, tool_choice, temperature,
                        no_proxy=no_proxy, timeout=timeout, stream=stream, model_role=model_role,
                        window=configured_window(target), response_format=response_format,
                        **({"tools_optional": True} if tools_optional else {}))
                result[1]["ledger_attempt_ids"] = list(attempt_ids)
                return _one_shot_result(result, tools)
            except OllamaProgramChanged:  # retired: this call continues on /v1 below
                retired_attempt_ids = list(attempt_ids)
        if no_proxy:
            _oa_client, _http_client = self._make_no_proxy_async_client(target, timeout=timeout)
            try:
                kwargs = self._build_remote_kwargs(
                    target, messages, reasoning_effort, max_tokens, tool_choice, temperature, tools,
                    skip_capability_fetch=True,
                    allow_server_web_search=allow_server_web_search,
                    **({"response_format": response_format} if response_format is not None else {}),
                    cache_affinity=cache_affinity,
                    **({"stream": True} if stream else {}),
                )
                if dispatch_deadline_remaining_sec() is not None:
                    kwargs["timeout"] = self._no_proxy_timeout(timeout)
                prompt_cache_ttl = self._normalize_payload_cache_ttl(target, kwargs)
                with capture_attempt_ids() as attempt_ids:
                    resp = await self._create_chat_completion_with_retries_async(
                        _create_fn(_oa_client, target), kwargs, target,
                    )
                result = self._normalize_remote_response(
                    _reply_dict(resp, target),
                    target,
                    skip_cost_fetch=True,
                    prompt_cache_ttl=prompt_cache_ttl,
                    wire_completion=resp,
                )
                result[1].update(ledger_attempt_ids=[*retired_attempt_ids, *attempt_ids], **route_notices(target, tools))
                return _one_shot_result(result, tools)
            finally:
                try:
                    from ouroboros._usage_wait import aclose_after_model_send
                    await aclose_after_model_send(_http_client)
                except Exception:
                    pass
        client = self._get_async_remote_client(target)
        kwargs = self._build_remote_kwargs(
            target, messages, reasoning_effort, max_tokens, tool_choice, temperature, tools,
            allow_server_web_search=allow_server_web_search,
            **({"response_format": response_format} if response_format is not None else {}),
            cache_affinity=cache_affinity,
            **({"stream": True} if stream else {}),
        )
        if timeout and timeout > 0:
            # Cached clients are built without a timeout; honor the caller's
            # per-request timeout instead of silently using the SDK default.
            kwargs["timeout"] = float(timeout)
        elif dispatch_deadline_remaining_sec() is not None:
            kwargs["timeout"] = getattr(client, "timeout", None)
        prompt_cache_ttl = self._normalize_payload_cache_ttl(target, kwargs)
        with capture_attempt_ids() as attempt_ids:
            resp = await self._create_chat_completion_with_retries_async(
                _create_fn(client, target), kwargs, target,
            )
        result = self._normalize_remote_response(
            _reply_dict(resp, target),
            target,
            prompt_cache_ttl=prompt_cache_ttl,
            wire_completion=resp,
        )
        result[1].update(ledger_attempt_ids=[*retired_attempt_ids, *attempt_ids], **route_notices(target, tools))
        return _one_shot_result(result, tools)

    @staticmethod
    def _strip_reasoning_wrappers(text: str, thought: Any = False):
        """``(visible, reasoning)``: the leading thought (``llm_local.leading_thought``; ``thought`` is its result where
        the caller has it) and the think/reasoning blocks before the first <tool_call> go to the reasoning; the rest is
        the reply as written, never trimmed or joined, so each line keeps its start. A tag in Markdown code
        (``llm_local.code_ranges``) is the reply's own text: it opens and closes nothing."""
        thought = leading_thought(text) if thought is False else thought
        reasoning_parts = [thought[0]] if thought and thought[0] else []
        text = text[thought[1]:] if thought else text
        # Stop at the first <tool_call> so we never touch JSON inside tool payloads.
        call = re.search(r"<tool_call\b", text, re.IGNORECASE)
        cut = call.start() if call else len(text)
        kept, pos, opener = [], 0, None
        for tag, _first, _last in outside_code(text, _WRAPPER_TAG):
            if tag.start() >= cut:
                break
            if opener is None:
                opener = None if tag.group(1) else tag
            elif tag.group(1) and tag.lastindex == opener.lastindex:
                kept.append(text[pos:opener.start()])
                inner = text[opener.end():tag.start()].strip()
                if inner:
                    reasoning_parts.append(inner)
                pos, opener = tag.end(), None
        kept.append(text[pos:])
        return "".join(kept), "\n\n".join(reasoning_parts)

    @staticmethod
    def _parse_tool_calls_from_content(
        msg: Dict[str, Any],
        allowed_tool_names: Optional[Set[str]] = None,
        tool_schemas: Optional[Dict[str, Any]] = None,
        *,
        schema_lookup: Optional[Callable[[str], Any]] = None,
        think_opened: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Read a local reply's calls: the ``<tool_call>`` blocks it ends with, after any words of its own.

        A reply that is nothing but whole calls, from its first visible character to its end, is those calls: its
        arguments are no reasoning, whatever they hold, and a call refused there (a name outside
        ``allowed_tool_names``) leaves all of it text, never read again past a tag in an argument. The same holds for
        the whole package a reply ends with after words: a ``</think>`` in its arguments ends no thought, unless a
        ``<tool_call>`` opens a line between that tag and the block's end (an unfinished block of the thought). Any other is
        read as written after its reasoning (``_strip_reasoning_wrappers``): its calls start at the first ``<tool_call>`` that opens a line outside
        Markdown code (``_first_call_line``) and run to its end, nothing but whole blocks (``_tool_call_bodies``) of
        tools in ``allowed_tool_names``; anything else, or a thought opened before them outside code and never closed,
        keeps the whole reply text. ``think_opened`` True (the request's exact count: its template opened the reply's
        thought, ``llm_local.counted_think_opened``) leaves such a reply that never closes that thought
        (``llm_local.leading_thought``) all thought: no call. The words before the calls stay the reply's content
        (None without words); its reasoning goes beside the calls.

        ``tool_schemas`` (tool name -> its JSON parameters schema) types the values of the XML form, and
        ``schema_lookup`` (``tool_discovery.local_catalog_schema_lookup``) those of a tool outside them."""
        content = str(msg.get("content", "") or "")
        allowed = {name for name in (allowed_tool_names or set()) if name}

        def package(text: str, at: int) -> Optional[List[Tuple[str, Any, str]]]:
            """``(name, arguments, body)`` of each block where ``text[at:]`` is a whole package: nothing but
            ``<tool_call>`` blocks (``_tool_call_bodies``), every one of them parsing; else None."""
            blocks = []
            for raw in _tool_call_bodies(text, at) or ():
                try:
                    blocks.append((*_parse_tool_call_block(raw, tool_schemas, schema_lookup), raw))
                except (json.JSONDecodeError, ValueError, TypeError, AttributeError) as exc:
                    log.warning("Rejected local <tool_call> block: %s (%s)", raw[:200], exc)
                    return None
            return blocks or None

        def admitted(blocks: Optional[List[Tuple[str, Any, str]]]) -> Optional[List[Dict[str, Any]]]:
            """The calls of a whole package (``package``), None where there is none; [] where a call of it is refused
            (a name outside ``allowed``, no name, arguments that are no object): only a package whose every block
            parses is refused as a whole, and that ends the reading."""
            for name, args, raw in blocks or ():
                refusal = ("tool_call missing function name" if not name else f"unknown tool '{name}'"
                           if allowed and name not in allowed else "" if isinstance(args, dict)
                           else "tool_call arguments must be an object")
                if refusal:
                    log.warning("Rejected local <tool_call> block: %s (%s)", raw[:200], refusal)
                    return []
            return blocks and [{"id": f"call_local_{i}", "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)}}
                               for i, (name, args, _raw) in enumerate(blocks)]

        visible, reasoning, at = content, "", _first_call_line(content)
        whole = at >= 0 and not content[:at].strip()
        ending = package(content, at) if at >= 0 else None
        tool_calls = admitted(ending) if whole else None
        if tool_calls is None:
            thought = leading_thought(content)
            if thought is not None and 0 <= at < thought[1]:
                # The closing tag stands after a call line. Inside the arguments of the package the reply ends with
                # it closes no thought: the package is looked for where the reply's first call line opens and where
                # the last one before the tag does, so two readings at most, whatever the reply holds. A block that
                # holds, after the tag and before its own end, a ``<tool_call>`` opening a line is one the thought left
                # unfinished: it swallowed the thought's end and the reply's real call, so there the tag does close.
                # That stretch is read as the visible text after the tag will be: its reasoning wrappers taken away;
                # a marker that removal assembled from pieces around a wrapper is no opening. And the tag closes only
                # where the reply after it then reads as calls: else the lines after it are the argument's own text.
                last, block_end = at, content.find("</tool_call>", thought[1])
                for call, first, _last in outside_code(content[:thought[1]], _CALL_MARKER):
                    last = call.start() if first == call.start() else last
                stretch = content[thought[1]:max(block_end, thought[1])]
                after = LLMClient._strip_reasoning_wrappers(stretch, None)[0]
                closes = _first_call_line(after) >= 0 and after.count("<tool_call>") <= stretch.count("<tool_call>")
                if closes:
                    rest = LLMClient._strip_reasoning_wrappers(content, thought)[0]
                    closes = _first_call_line(rest) >= 0 and package(rest, _first_call_line(rest)) is not None
                if not closes and (ending is not None or (last != at and package(content, last) is not None)):
                    thought = None
            if thought is None and (whole or think_opened is True):
                return msg
            visible, reasoning = LLMClient._strip_reasoning_wrappers(content, thought)
            at = _first_call_line(visible)
            if at < 0 or next(outside_code(visible[:at], _THOUGHT_OPENER), None):
                return msg
            tool_calls = admitted(package(visible, at))
        if not tool_calls:
            return msg

        msg = dict(msg)
        msg["tool_calls"] = tool_calls
        # The calls and the words before them are the reply; its reasoning is the model's, kept for progress in the
        # portable ``reasoning`` that the outbound scrubber drops.
        msg["content"] = visible[:at].strip() or None
        if reasoning:
            msg["reasoning"] = reasoning
        log.info("Parsed %d local tool call(s) from text output", len(tool_calls))
        return msg

    @staticmethod
    def _stringify_tool_description(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, (list, tuple)):
            return "".join(str(part) for part in value if part is not None)
        if isinstance(value, dict):
            return json.dumps(value, ensure_ascii=False)
        return str(value)

    @staticmethod
    def _build_anthropic_tools(
        tools: Optional[List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        anthropic_tools: List[Dict[str, Any]] = []
        for tool in LLMClient._sanitize_chat_completion_tools(tools):
            function = tool.get("function") or {}
            name = str(function.get("name") or "").strip()
            if not name:
                continue
            anthropic_tools.append({
                "name": name,
                "description": LLMClient._stringify_tool_description(function.get("description")),
                "input_schema": function.get("parameters") or {"type": "object", "properties": {}},
            })
        return anthropic_tools

    @staticmethod
    def _sanitize_chat_completion_tools(
        tools: Optional[List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        from ouroboros.openai_chat_dispatch import sanitize_function_tools

        def _warn(reason: str, name: str) -> None:
            log.warning("Dropping %s tool schema name: %s", reason, name)

        return sanitize_function_tools(
            tools,
            description_normalizer=LLMClient._stringify_tool_description,
            on_drop=_warn,
        )

    @staticmethod
    def _gigachat_sanitize_schema(node: Any) -> Any:
        """Make a JSON-Schema node acceptable to GigaChat's stricter validator.

        GigaChat rejects any ``"type": "object"`` node that lacks a ``properties``
        key with HTTP 422 ("Field is missing"), whereas OpenAI/JSON-Schema allow a
        free-form object. Recursively ensure every object node carries
        ``properties`` (default ``{}``), descending through ``properties`` values,
        array ``items``, ``additionalProperties``, and ``anyOf``/``oneOf``/``allOf``.
        ``cache_control`` markers are dropped wherever they appear.
        """
        if isinstance(node, list):
            return [LLMClient._gigachat_sanitize_schema(v) for v in node]
        if not isinstance(node, dict):
            return node
        out: Dict[str, Any] = {}
        for key, value in node.items():
            if key == "cache_control":
                continue
            if key == "properties" and isinstance(value, dict):
                out[key] = {
                    pk: LLMClient._gigachat_sanitize_schema(pv) for pk, pv in value.items()
                }
            elif key in ("items", "additionalProperties") and isinstance(value, (dict, list)):
                out[key] = LLMClient._gigachat_sanitize_schema(value)
            elif key in ("anyOf", "oneOf", "allOf") and isinstance(value, list):
                out[key] = [LLMClient._gigachat_sanitize_schema(v) for v in value]
            else:
                out[key] = value
        if out.get("type") == "object" and "properties" not in out:
            out["properties"] = {}
        return out

    @staticmethod
    def _gigachat_functions(
        tools: Optional[List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        """Convert OpenAI tool definitions to GigaChat ``functions`` entries."""
        functions: List[Dict[str, Any]] = []
        for tool in tools or []:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") if "function" in tool else tool
            fn = fn or {}
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            entry: Dict[str, Any] = {"name": name}
            if fn.get("description"):
                entry["description"] = str(fn["description"])
            params = fn.get("parameters")
            if isinstance(params, dict):
                entry["parameters"] = LLMClient._gigachat_sanitize_schema(params)
            functions.append(entry)
        return functions

    def vision_query(
        self,
        prompt: str,
        images: List[Dict[str, Any]],
        model: str = DEFAULT_LIGHT_MODEL,
        max_tokens: int = 32768,
        reasoning_effort: str = "medium",
        timeout: float = 90.0,
        *,
        model_role: str = "vision",
        use_local: bool = False,
        model_poll_control: Any = None,
        model_operation_observer: Any = None,
        model_account_override: str | None = None,
        processing_preference: str | None = None,
        purpose: str = "vlm",
        caller_dispatch_deadline_ts: Optional[float] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Run a lightweight vision query; image dicts use url or base64+mime.

        ``model`` is named explicitly, so the one image policy sends its pixels
        (``purpose`` "vlm" for a VLM tool, "caption" for a send-time caption);
        it never captions here, so a caption cannot recurse into another.
        ``caller_dispatch_deadline_ts`` is ``chat``'s send window, reserve already subtracted."""
        from ouroboros.vision_routing import VisionRoutingContext, prepare_messages_for_send
        from ouroboros.vision_image_limits import query_image_messages
        from ouroboros.model_wait import current_model_wait
        from contextlib import nullcontext

        canonical = query_image_messages(prompt, images)
        sent = {}

        def prepare(values):
            from ouroboros.vision_routing import _has_image, _image_digest, _is_image

            messages = prepare_messages_for_send(canonical, routing=VisionRoutingContext(
                values["model"], self, {}, use_local=values.get("use_local", False),
                model_role=values.get("model_role", model_role),
                model_account_override=values.get("model_account_override")), purpose=purpose)
            parts = [part for message in messages for part in message.get("content", [])]
            sent.update(model=values["model"], digests=[_image_digest(part) for part in parts if _is_image(part)],
                        note=" ".join(part["text"] for part in parts[1:] if part.get("type") == "text"))
            if _has_image(canonical) and not sent["digests"]:
                error = ValueError(f"VLM_NO_IMAGE_PIXELS: {values['model']}: {sent['note']}")
                error.vision_query_receipt = dict(sent)
                raise error
            return {**values, "messages": messages}

        values = prepare(dict(
            model=model,
            tools=None,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            no_proxy=True,
            timeout=timeout,
            use_local=use_local,
            model_role=model_role,
            model_poll_control=model_poll_control,
            model_operation_observer=model_operation_observer,
            model_account_override=model_account_override,
            processing_preference=processing_preference,
            **({"caller_dispatch_deadline_ts": caller_dispatch_deadline_ts}
               if caller_dispatch_deadline_ts is not None else {}),
        ))
        waiter = current_model_wait()
        with waiter.register_reprepare(model_role, prepare) if waiter else nullcontext():
            try:
                response_msg, usage = self.chat(**values)
            except Exception as exc:
                exc.vision_query_receipt = dict(sent)
                raise
        usage = {**usage, "_vision_query_receipt": dict(sent)}
        text = response_msg.get("content") or ""
        return text, usage

    def default_model(self) -> str:
        """Return the single default model from env. LLM switches via tool if needed."""
        return runtime_setting("OUROBOROS_MODEL", OPENROUTER_DEFAULTS["main"])

    def available_models(self) -> List[str]:
        """Return list of available models from env (for switch_model tool schema)."""
        main = self.default_model()
        light = runtime_setting("OUROBOROS_MODEL_LIGHT", "")
        models = [main]
        if light and light != main:
            models.append(light)
        return models


@caller_deadline_scoped
def openrouter_web_search_server_tool(

    *, api_key: str, model: str, query: str, search_context_size: str,
    accounting_scope: Optional[UsageScope] = None, timeout: Optional[float] = None,
    processing_preference: str | None = None, caller_dispatch_deadline_ts: Optional[float] = None,
    target: Optional[Dict[str, Any]] = None,
) -> Any:
    """Keep native search tools on the shared physical-send recovery driver.

    ``caller_dispatch_deadline_ts`` is the leg's send window as in ``chat``, reserve already subtracted;
    ``target`` the leg's resolved connection (``llm_openai_compatible.openrouter_web_search_server_tool``)."""
    return _openrouter_web_search_server_tool(
        api_key=api_key, model=model, query=query, search_context_size=search_context_size,
        accounting_scope=accounting_scope, timeout=timeout, processing_preference=processing_preference,
        target=target, _recovery=LLMClient()._create_chat_completion_with_retries,
    )


@caller_deadline_scoped
def anthropic_web_search_server_tool(
    *, api_key: str, model: str, query: str,
    accounting_scope: Optional[UsageScope] = None, timeout: Optional[float] = None,
    processing_preference: str | None = None, caller_dispatch_deadline_ts: Optional[float] = None,
    target: Optional[Dict[str, Any]] = None,
) -> Any:
    """Compose native Messages search without converting its provider-owned tool.

    ``caller_dispatch_deadline_ts`` is the leg's send window as in ``chat``, reserve already subtracted."""
    return _anthropic_web_search_server_tool(
        api_key=api_key, model=model, query=query, accounting_scope=accounting_scope,
        timeout=timeout, processing_preference=processing_preference, target=target,
        _recovery=LLMClient()._create_chat_completion_with_retries,
    )
