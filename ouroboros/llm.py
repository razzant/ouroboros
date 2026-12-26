"""LLM client for OpenRouter, direct providers, and optional local inference."""

from __future__ import annotations

from collections import OrderedDict
import contextlib
import copy  # noqa: F401  (prior import surface)
import hashlib  # noqa: F401  (prior import surface)
import inspect  # noqa: F401  (prior import surface)
import json
import logging
import re
import threading
import time  # noqa: F401  (prior import surface)
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from ouroboros.model_wait import model_waitable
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
)
from ouroboros.llm_messages import (
    _MessageShapingMixin,  # noqa: F401
)
from ouroboros.local_reply_grammar import read_qwen_reply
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
)
from ouroboros.request_wire_recovery import resolve_temperature_hint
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
    last_physical_attempt_capture,  # noqa: F401
    usage_scope,  # noqa: F401 -- historical public import surface
    )
from ouroboros.utils import sanitize_tool_result_for_log, transport_no_proxy  # noqa: F401
from ouroboros.config import runtime_setting

log = logging.getLogger(__name__)

DEFAULT_LIGHT_MODEL = OPENROUTER_DEFAULTS["light"]

from ouroboros.llm_gigachat import _MAX_GIGACHAT_CLIENTS  # noqa: E402, F401
from ouroboros.llm_routing import _MAX_LOCAL_CLIENTS, _MAX_REMOTE_CLIENTS  # noqa: E402, F401


class _ClientLease:
    """Refcount active physical sends on one cached SDK client so close/eviction waits for them."""

    __slots__ = ("client", "in_flight", "retired")

    def __init__(self, client: Any) -> None:
        self.client = client
        self.in_flight = 0
        self.retired = False


def _close_sdk_client(client: Any) -> None:
    """Close an evicted or drained SDK client without letting a transport error abort cleanup."""
    close_fn = getattr(client, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            log.debug("Failed to close cached LLM SDK client %s", type(client).__name__, exc_info=True)


def _lease_table(owner: Any) -> Dict[int, _ClientLease]:
    leases = getattr(owner, "_client_leases", None)
    if leases is None:
        leases = owner._client_leases = {}
    return leases


def _checkout_locked(
    owner: Any, client: Any, active_leases: Optional[List[Callable[[], None]]], *, retired: bool = False,
) -> None:
    leases = _lease_table(owner)
    lease = leases.get(id(client))
    if lease is None or lease.client is not client:
        lease = leases[id(client)] = _ClientLease(client)
    if retired:
        lease.retired = True
    if active_leases is None:
        return
    lease.in_flight += 1
    released = False

    def _release() -> None:
        nonlocal released
        lock = getattr(owner, "_clients_lock", None)
        should_close = False
        if lock is not None:
            with lock:
                if released:
                    return
                released = True
                lease.in_flight = max(0, lease.in_flight - 1)
                should_close = lease.retired and lease.in_flight == 0
                if should_close and _lease_table(owner).get(id(lease.client)) is lease:
                    _lease_table(owner).pop(id(lease.client), None)
        else:
            if released:
                return
            released = True
            lease.in_flight = max(0, lease.in_flight - 1)
            should_close = lease.retired and lease.in_flight == 0
        if should_close:
            _close_sdk_client(lease.client)

    active_leases.append(_release)


def _retire_client_locked(owner: Any, client: Any) -> bool:
    leases = _lease_table(owner)
    lease = leases.get(id(client))
    if lease is not None and lease.client is client and lease.in_flight > 0:
        lease.retired = True
        return False
    if lease is not None and lease.client is client:
        leases.pop(id(client), None)
    return True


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
    from ouroboros.tool_capabilities import DuplicateToolArgument, load_unique_tool_json

    try:
        parsed = load_unique_tool_json(value)
    except DuplicateToolArgument:
        raise
    except ValueError:
        return value
    if not kinds and not isinstance(parsed, (dict, list)):
        return value
    return parsed


def _parse_tool_call_block(body: str, tool_schemas: Optional[Dict[str, Any]],
                           schema_lookup: Optional[Callable[[str], Any]] = None) -> Tuple[str, Dict[str, Any]]:
    """``(name, arguments)`` of one ``<tool_call>`` body: a JSON object (Qwen3 and earlier) or a
    ``<function=NAME><parameter=KEY>VALUE</parameter>…</function>`` block (Qwen3.5 and later), whose values a tool's
    parameters schema types: the request's own (``tool_schemas``), else ``schema_lookup``'s for a tool outside it."""
    from ouroboros.tool_capabilities import load_unique_tool_json, unique_tool_fields

    if body.startswith("{"):
        try:
            obj = load_unique_tool_json(body)
        except json.JSONDecodeError:
            if body.startswith("{{") and body.endswith("}}"):
                obj = load_unique_tool_json(body[1:-1])
            else:
                raise
        if not isinstance(obj, dict):
            raise ValueError("tool_call payload must be an object")
        # A misplaced argument is not a request to use the tool's defaults.
        if obj.keys() - {"name", "arguments"}:
            raise ValueError("JSON tool_call accepts just name and arguments")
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
    return name, {key: _xml_tool_argument(value, properties.get(key))
                  for key, value in unique_tool_fields(params).items()}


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
        self._clients_lock = threading.RLock()
        self._close_gen = 0
        self._client_leases: Dict[int, _ClientLease] = {}
        self._client_send_local = threading.local()
        self._local_clients: "OrderedDict[Tuple[int, bool], Any]" = OrderedDict()  # built-in server: port, one strict send
        self._remote_clients: "OrderedDict[Any, Any]" = OrderedDict()
        self._gigachat_clients: "OrderedDict[Any, Any]" = OrderedDict()

    @contextlib.contextmanager
    def _client_send_scope(self):
        """Keep every cached SDK client acquired in this send alive until its physical sender finishes."""
        local = getattr(self, "_client_send_local", None)
        if local is None:
            local = self._client_send_local = threading.local()
        prev = getattr(local, "leases", None)
        leases: List[Callable[[], None]] = []
        local.leases = leases
        try:
            yield
        except BaseException as exc:
            from ouroboros._usage_wait import run_after_model_send

            for release in leases:
                run_after_model_send(release, exc)
            raise
        else:
            for release in leases:
                release()
        finally:
            local.leases = prev

    def _cached_client(
        self,
        cache: Any,
        key: Any,
        max_entries: int,
        factory: Callable[[], Any],
    ) -> Any:
        """Return a cached SDK client, creating outside the lock and deferring close of busy evictions.

        Production dispatch paths enter ``_client_send_scope()`` before acquiring a client so
        concurrent ``close()`` always defers disposal until the physical sender ends; an unscoped
        private acquisition that races ``close()`` is kept out of the closed pool and owned by
        its caller.
        """
        lock = getattr(self, "_clients_lock", None)
        if lock is None:
            lock = self._clients_lock = threading.RLock()
        active_leases = getattr(getattr(self, "_client_send_local", None), "leases", None)
        with lock:
            close_gen = getattr(self, "_close_gen", 0)
            existing = cache.get(key)
            if existing is not None:
                if isinstance(cache, OrderedDict):
                    cache.move_to_end(key)
                _checkout_locked(self, existing, active_leases)
                return existing
        created = factory()
        to_close: List[Any] = []
        with lock:
            if getattr(self, "_close_gen", 0) != close_gen:
                # close() ran while factory() was in flight: keep created out of the closed pool,
                # and retire it once this active send finishes.
                if active_leases is not None:
                    _checkout_locked(self, created, active_leases, retired=True)
                result = created
            elif (existing := cache.get(key)) is not None:
                if isinstance(cache, OrderedDict):
                    cache.move_to_end(key)
                _checkout_locked(self, existing, active_leases)
                to_close.append(created)
                result = existing
            else:
                cache[key] = created
                if isinstance(cache, OrderedDict):
                    cache.move_to_end(key)
                _checkout_locked(self, created, active_leases)
                limit = max(1, int(max_entries))
                while len(cache) > limit:
                    if isinstance(cache, OrderedDict):
                        _, evicted = cache.popitem(last=False)
                    else:
                        evicted = cache.pop(next(iter(cache)))
                    if _retire_client_locked(self, evicted):
                        to_close.append(evicted)
                result = created
        for stale in to_close:
            _close_sdk_client(stale)
        return result

    def close(self) -> None:
        """Close idle cached SDK clients and defer any client with an active or abandoned sender."""
        lock = getattr(self, "_clients_lock", None)
        caches = tuple(
            cache for attr in ("_remote_clients", "_local_clients", "_gigachat_clients")
            if isinstance((cache := getattr(self, attr, None)), dict)
        )
        to_close: List[Any] = []
        if lock is not None:
            with lock:
                self._close_gen = getattr(self, "_close_gen", 0) + 1
                for cache in caches:
                    for client in list(cache.values()):
                        if _retire_client_locked(self, client):
                            to_close.append(client)
                    cache.clear()
        else:
            self._close_gen = getattr(self, "_close_gen", 0) + 1
            for cache in caches:
                to_close.extend(cache.values())
                cache.clear()
        for client in to_close:
            _close_sdk_client(client)

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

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
        default_response_format: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Single LLM call returning (message, usage).

        ``no_proxy`` asks for three things: a client of this one call, closed after it (a caller whose ``LLMClient``
        lives for one call leaves no cached one open), no live catalogue read before the send, and no live tariff read
        after it. It does not choose the way to the provider: the process and the address do
        (``net_transport.reaches_directly``).

        ``response_format`` (e.g. ``{"type": "json_object"}``) is request intent: the
        OpenAI-compatible/OpenRouter lanes carry it; local, Anthropic-native and GigaChat
        routes ignore it; Claudexor refuses any non-``None`` value before creating the
        operation (``unsupported_parameter``). ``supports_response_format`` answers only
        whether a route carries the field, not whether a model accepts every format.
        ``default_response_format`` is an optional hint for a prompt that can
        work without it. Choose it on the actual route after waiting, only when
        there is no explicit format and that route carries the field.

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
        from ouroboros.tools.vision_media import bind_for_target, bind_projected_originals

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
                    bind_projected_originals(messages, model, {}), tools, max_tokens, tool_choice, **local_kwargs,
                )
            else:
                # The spawner's transport policy (``utils.transport_no_proxy``): a child forked on macOS sends by a
                # client of one call, whoever asks.
                no_proxy = no_proxy or transport_no_proxy()
                target = self._resolve_remote_target(model)
                # An original reaches the resolved address or none, never a redirect's.
                messages, target = bind_for_target(messages, model, target)
                target = {**target, "processing_preference": processing_on_target(target, processing_preference, processing_connection),
                          "chat_conversation_id": chat_conversation_id}
                temperature = resolve_temperature_hint(target, temperature, default_temperature)
                if response_format is None and default_response_format is not None and self.supports_response_format(model):
                    response_format = default_response_format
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

    @staticmethod
    def _parse_tool_calls_from_content(
        msg: Dict[str, Any],
        allowed_tool_names: Optional[Set[str]] = None,
        tool_schemas: Optional[Dict[str, Any]] = None,
        *,
        schema_lookup: Optional[Callable[[str], Any]] = None,
        think_opened: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Read a local reply's calls by one rule (``local_reply_grammar.read_qwen_reply``, which names what it still
        misreads): the calls are the whole blocks that END the reply, the thought ends at the last ``</think>`` line
        before them and what the reply quotes is text. Every block must parse into a call of a tool in
        ``allowed_tool_names``: one refused or malformed block keeps the reply as it came. The words before the calls
        stay its content (None without words); the thoughts go beside the calls in the portable ``reasoning`` the
        outbound scrubber drops. ``think_opened`` True (the request's exact count: its template opened the reply's
        thought, ``llm_local.counted_think_opened``) on a reply that never closes that thought still reads the calls it
        ends with: all before them is that thought.

        ``tool_schemas`` (tool name -> its JSON parameters schema) types the values of the XML form, and
        ``schema_lookup`` (``tool_discovery.local_catalog_schema_lookup``) those of a tool outside them."""
        content = str(msg.get("content", "") or "")
        found = read_qwen_reply(content, think_opened) if content.rstrip().endswith("</tool_call>") else None
        if found is None:
            return msg
        (thoughts, gaps, bodies), tool_calls = found, []
        allowed = {name for name in (allowed_tool_names or set()) if name}
        for raw in bodies:
            try:
                name, args = _parse_tool_call_block(raw, tool_schemas, schema_lookup)
                refusal = ("tool_call missing function name" if not name else f"unknown tool '{name}'"
                           if allowed and name not in allowed else "" if isinstance(args, dict)
                           else "tool_call arguments must be an object")
            except (ValueError, TypeError, AttributeError, RecursionError) as exc:
                refusal = str(exc) or type(exc).__name__
            if refusal:  # one refused block leaves the whole reply text
                log.warning("Rejected local <tool_call> block: %s (%s)", raw[:200], refusal)
                return msg
            tool_calls.append({"id": f"call_local_{len(tool_calls)}", "type": "function",
                               "function": {"name": name, "arguments": json.dumps(args)}})
        words = "".join(content[a:b] for a, b in zip(gaps[::2], gaps[1::2])).strip()
        thought = "\n\n".join(part for a, b in thoughts if (part := content[a:b].strip()))
        if think_opened is True and not gaps[0]:
            words, thought = "", content[:gaps[-1]].strip()  # the template's thought, never closed
        msg = {**msg, "tool_calls": tool_calls, "content": words or None, **({"reasoning": thought} if thought else {})}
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
        media: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Run a lightweight vision query; image dicts use url or base64+mime.

        ``model`` is named explicitly, so the one image policy sends its pixels
        (``purpose`` "vlm" for a VLM tool, "caption" for a send-time caption);
        it never captions here, so a caption cannot recurse into another.
        ``media`` are Chat content parts carrying a video, audio or PDF original
        (``tools/vision_media``), sent as given; a route our lane cannot carry them on refuses.
        ``caller_dispatch_deadline_ts`` is ``chat``'s send window, reserve already subtracted."""
        from ouroboros.vision_routing import VisionRoutingContext, prepare_messages_for_send
        from ouroboros.vision_image_limits import own_lane_without_media, query_image_messages
        from ouroboros.model_wait import current_model_wait
        from contextlib import nullcontext

        canonical = query_image_messages(prompt, images, media)
        sent, pinned_for = {}, [(model, bool(use_local))]

        def prepare(values):
            nonlocal canonical
            from ouroboros.vision_routing import _has_image, _image_digest, _is_image
            from ouroboros.tools.vision_media import repin_required_originals

            route = (values["model"], bool(values.get("use_local", False)))
            if media and (lane := own_lane_without_media(*route)):
                raise ValueError(f"VLM_NO_MEDIA_ROUTE: {values['model']}: our {lane} lane does not carry "
                                 "a video, audio or PDF original; nothing was sent")
            if media and route != pinned_for[0]:  # a new route only the owner's choice during a wait names
                canonical = query_image_messages(prompt, images, repin_required_originals(media, route[0]))
                pinned_for[0] = route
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
        """Main's and Light's models: the two a work moves between by itself (``switch_model``)."""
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
