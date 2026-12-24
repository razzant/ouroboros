"""Direct-OpenAI Chat custom-tool dispatch and ephemeral validation custody.

The canonical request and transcript remain function-shaped.  This leaf owns
the physical custom projection, the owner-selected same-route candidate order,
response normalization, and the non-history validation sidecar consumed
before any custom-origin call reaches a handler.
"""

from __future__ import annotations

import copy
import json
import re
from typing import TYPE_CHECKING, Any, Callable, Dict, Mapping, MutableMapping, Optional, Sequence, Tuple

from ouroboros.openai_chat_custom import (
    CustomToolProjectionError,
    custom_receipts_prove_wire_acceptance,
    normalize_openai_custom_tool_calls,
    project_function_tool_request_to_openai_custom,
    project_messages_for_openai_custom,
)
from ouroboros.request_wire_contract import (
    EphemeralWireAdjustment,
    apply_effort_action,
    canonical_sha256,
    infer_tool_dialect,
    payload_effort,
)
from ouroboros.request_wire_custom_validation import CustomArgumentValidationReceipt
from ouroboros.request_wire_receipts import (
    WireAppliedAction,
    WireCandidateManifest,
    WireCandidateSpec,
    bind_wire_candidate,
    observe_wire_semantics,
)

if TYPE_CHECKING:
    from ouroboros.request_wire_refusal import WireRejection

REQUEST_WIRE_USAGE_KEY = "request_wire"
CUSTOM_RECEIPTS_USAGE_KEY = "_request_wire_custom_receipts"

# What the custom form spells its own way: a tool's kind and envelope, its grammar, the choice's. A path inside a tool
# (its name, description or schema) refuses content, and the custom description's length is this host's own bound.
_DIALECT_PATH = re.compile(r"tools(?:\[\d+\]|\.\d+)\.(?:type|function|custom(?:\.format(?:\..*)?)?)"
                           r"|tool_choice\.(?:type|function|custom)")
_TOOLS_AS_A_WHOLE = re.compile(r"tools(?:\[\d+\]|\.\d+)?|tool_choice")
_NAMES_EFFORT = re.compile(r"(?<![a-z0-9_])(?:reasoning(?:[._]?effort)?|effort)(?![a-z0-9_])")
_DIALECT_REJECTION_CODES = frozenset({
    "invalid_parameter",
    "invalid_value",
    "unsupported_parameter",
    "unsupported_value",
})
_DIALECT_REJECTION_MARKERS = (
    "not supported",
    "unsupported",
    "not allowed",
    "not compatible",
    "cannot be used",
    "only supports",
    "must use",
)
_HISTORY_ERROR_MARKERS = (
    "followed by",
    "history",
    "matching tool result",
    "previous tool",
    "tool result for",
    "tool message for",
    "tool_call_id",
)


def sanitize_function_tools(
    tools: Optional[Sequence[Mapping[str, Any]]],
    *,
    description_normalizer: Callable[[Any], str],
    on_drop: Optional[Callable[[str, str], None]] = None,
) -> list[Dict[str, Any]]:
    """Build the deterministic effective function catalog used by every projection."""
    prepared = []
    seen = set()
    name_pattern = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
    for tool in tools or ():
        if not isinstance(tool, Mapping):
            continue
        function = tool.get("function")
        if not isinstance(function, Mapping):
            continue
        name = str(function.get("name") or "").strip()
        reason = ""
        if not name or not name_pattern.fullmatch(name):
            reason = "invalid"
        elif name in seen:
            reason = "duplicate"
        if reason:
            if on_drop is not None:
                on_drop(reason, name)
            continue
        seen.add(name)
        function_copy = dict(function)
        function_copy["name"] = name
        function_copy["description"] = description_normalizer(
            function_copy.get("description")
        )
        if not isinstance(function_copy.get("parameters"), dict):
            function_copy["parameters"] = {"type": "object", "properties": {}}
        tool_copy = dict(tool)
        tool_copy["function"] = function_copy
        prepared.append(tool_copy)
    prepared.sort(key=lambda item: str((item.get("function") or {}).get("name") or ""))
    return prepared


def exact_tool_dialect_rejection(refusal: "WireRejection", candidate: "WireCandidateManifest | str") -> bool:
    """Whether the one refusal reader's facts (``request_wire_refusal.read_wire_rejection``) refuse the exact
    function/custom dialect: a bound candidate's, or the dialect name of a request sent outside the wire seam
    (Provider Test's one-shot forms, ``llm_probe``). The custom form is refused by its own path whatever the words, by
    ``tools`` as a whole beside a code or a word of refusal, by ``tool_choice`` beside a word (its bare code may say
    that the chosen tool is absent), and by the words that name it. The function form gives way to the same tools with
    reasoning off: its refusal must also speak of the model's effort."""
    from ouroboros.request_wire_refusal import field_text

    if refusal.status not in {400, 422}:
        return False
    param, message = refusal.typed_param, refusal.message
    dialect, model = (candidate, "") if isinstance(candidate, str) else (
        candidate.accepted_profile.tool_dialect, candidate.accepted_profile.model)
    speaks_of_effort = _NAMES_EFFORT.search(f"{param} {field_text(message, model)}") is not None
    custom, refused = dialect == "openai_chat_custom", any(marker in message for marker in _DIALECT_REJECTION_MARKERS)
    if param.startswith(("tools", "tool_choice")):
        own, whole = _DIALECT_PATH.fullmatch(param), _TOOLS_AS_A_WHOLE.fullmatch(param)
        if custom:
            return own is not None or whole is not None and (
                refused or param != "tool_choice" and refusal.code in _DIALECT_REJECTION_CODES)
        return (own or whole) is not None and refused and speaks_of_effort
    if (param.startswith("messages") or "tool_call_id" in param or not refused
            or any(marker in message for marker in _HISTORY_ERROR_MARKERS)
            or not custom and not speaks_of_effort):
        return False
    word = "custom" if custom else "function"
    return bool(re.search(rf"\b{word}\s+(?:tools?|calls?|calling)\b", message)
                or re.search(rf"\btools?\s+(?:of\s+)?type\s+['\"]?{word}\b", message))


def is_direct_openai_ladder_candidate(candidate: WireCandidateManifest) -> bool:
    """Whether a manifest belongs to the owner-selected custom/function/none rail."""
    return bool(
        candidate.source_profile.provider == "openai"
        and candidate.source_profile.api_surface == "chat.completions"
        and candidate.source_profile.tool_dialect == "function"
        and candidate.requested_effort != "none"
        and candidate.ladder_ordinal in {1, 2, 3}
    )


def _applied_effort(
    requested: str,
    actions: Sequence[WireAppliedAction],
) -> str:
    effort = requested
    for item in actions:
        action = item.action
        if action.get("kind") == "set_value":
            effort = apply_effort_action(effort, action)
        elif action.get("kind") == "drop_field" and set(
            action.get("fields") or ()
        ) & {"reasoning_effort", "thinking", "output_config", "extra_body.reasoning"}:
            effort = "provider_default"
    return effort


def plan_direct_openai_dialect_candidate(
    *,
    target: Mapping[str, Any],
    source_payload: Mapping[str, Any],
    current: WireCandidateManifest,
    refusal: "WireRejection",
) -> Optional[WireCandidateManifest]:
    """Advance one cognition-preserving rung, or create the final task-local none; that last rung's own refusal ends
    the ladder (the same request is never sent again)."""
    if (not is_direct_openai_ladder_candidate(current) or current.candidate_spec.task_local
            or not exact_tool_dialect_rejection(refusal, current)):
        return None
    requested = current.requested_effort
    durable = tuple(
        item for item in current.applied_actions
        if item.source == "durable"
        and item.profile.tool_dialect == "function"
        and item.action.get("kind") != "replace_dialect"
    )
    api_surface = current.source_profile.api_surface
    if current.accepted_profile.tool_dialect == "openai_chat_custom":
        return bind_wire_candidate(
            target=target,
            api_surface=api_surface,
            source_payload=source_payload,
            candidate_spec=WireCandidateSpec(
                "function",
                _applied_effort(requested, durable),
                "provider_rejected_tool_dialect",
            ),
            requested_effort=requested,
            ladder_ordinal=2,
            applied_actions=durable,
        )
    if current.accepted_profile.tool_dialect != "function":
        return None
    baseline = bind_wire_candidate(
        target=target,
        api_surface=api_surface,
        source_payload=source_payload,
        candidate_spec=WireCandidateSpec(
            "function",
            _applied_effort(requested, durable),
            "provider_rejected_tool_dialect",
        ),
        requested_effort=requested,
        ladder_ordinal=2,
        applied_actions=durable,
    )
    adjustment = EphemeralWireAdjustment(baseline.accepted_profile, {
        "kind": "set_value",
        "field": "effort",
        "mode": "exact",
        "from": payload_effort(baseline.physical_payload()),
        "to": "none",
        "reason_code": "task_local_availability_fallback",
    })
    return bind_wire_candidate(
        target=target,
        api_surface=api_surface,
        source_payload=source_payload,
        candidate_spec=WireCandidateSpec(
            "function", "none", "task_local_availability_fallback", task_local=True,
        ),
        requested_effort=requested,
        ladder_ordinal=3,
        applied_actions=(*durable, WireAppliedAction.task_local(adjustment)),
    )


def normalize_direct_openai_completion(
    message: Mapping[str, Any],
    usage: MutableMapping[str, Any],
    bound: Any,
) -> Tuple[Dict[str, Any], MutableMapping[str, Any]]:
    """Normalize custom calls; the shared recovery finalizer owns commit/disclosure."""
    canonical_message = dict(message)
    del bound
    from ouroboros.request_wire_recovery import current_wire_candidate

    candidate = current_wire_candidate()
    if candidate is None:
        return canonical_message, usage
    receipts: Tuple[CustomArgumentValidationReceipt, ...] = ()
    if candidate.accepted_profile.tool_dialect == "openai_chat_custom":
        calls = canonical_message.get("tool_calls") or []
        if calls:
            normalized, receipts = normalize_openai_custom_tool_calls(calls, candidate)
            canonical_message["tool_calls"] = normalized
        content = canonical_message.get("content")
        text_success = (
            not calls
            and isinstance(content, str)
            and bool(content.strip())
            and "provider_error" not in usage
        )
        if text_success or custom_receipts_prove_wire_acceptance(receipts):
            observe_wire_semantics(
                candidate=candidate,
                normalized_response=canonical_message,
                normalized_usage=usage,
                custom_receipts=receipts,
            )
    if receipts:
        usage[CUSTOM_RECEIPTS_USAGE_KEY] = receipts
    return canonical_message, usage


def pop_custom_validation_receipts(
    usage: MutableMapping[str, Any],
    tool_calls: Sequence[Mapping[str, Any]],
) -> Tuple[CustomArgumentValidationReceipt, ...]:
    """Pop and exact-call-bind the ephemeral custom validation sidecar."""
    raw = usage.pop(CUSTOM_RECEIPTS_USAGE_KEY, ())
    if not raw:
        return ()
    if not isinstance(raw, tuple) or any(
        not isinstance(item, CustomArgumentValidationReceipt) for item in raw
    ):
        raise ValueError("custom validation sidecar is not parser-issued")
    canonical_calls = {}
    for call in tool_calls:
        if not isinstance(call, Mapping) or call.get("type") != "function":
            raise ValueError("custom validation requires canonical function calls")
        call_id = str(call.get("id") or "")
        function = call.get("function")
        if not call_id or not isinstance(function, Mapping):
            raise ValueError("custom validation requires canonical function calls")
        name = function.get("name")
        arguments = function.get("arguments")
        if not isinstance(name, str) or not name or not isinstance(arguments, str):
            raise ValueError("custom validation requires exact canonical calls")
        if call_id in canonical_calls:
            raise ValueError("custom validation sidecar differs from canonical calls")
        canonical_calls[call_id] = (name, arguments)
    call_ids = tuple(canonical_calls)
    receipt_ids = tuple(item.tool_call_id for item in raw)
    if (
        not call_ids
        or len(call_ids) != len(set(call_ids))
        or set(call_ids) != set(receipt_ids)
        or len(receipt_ids) != len(set(receipt_ids))
    ):
        raise ValueError("custom validation sidecar differs from canonical calls")
    candidates = {item.candidate_sha256 for item in raw}
    catalogs = {item.catalog_sha256 for item in raw}
    if len(candidates) != 1 or len(catalogs) != 1:
        raise ValueError("custom validation sidecar spans physical candidates")
    disclosure = usage.get(REQUEST_WIRE_USAGE_KEY)
    if (
        not isinstance(disclosure, Mapping)
        or disclosure.get("candidate_sha256") not in candidates
    ):
        raise ValueError("custom validation sidecar differs from physical candidate")
    for receipt in raw:
        name, arguments = canonical_calls[receipt.tool_call_id]
        if (
            receipt.tool_name != name
            or receipt.arguments_sha256 != canonical_sha256(arguments)
        ):
            raise ValueError("custom validation sidecar differs from canonical calls")
    return raw


def custom_validation_by_call_id(
    receipts: Sequence[CustomArgumentValidationReceipt],
) -> Dict[str, CustomArgumentValidationReceipt]:
    if any(not isinstance(item, CustomArgumentValidationReceipt) for item in receipts):
        raise ValueError("custom validation requires parser-issued receipts")
    result = {item.tool_call_id: item for item in receipts}
    if len(result) != len(receipts):
        raise ValueError("custom validation contains duplicate call ids")
    return result


def custom_tool_argument_error(
    tool_name: str,
    receipt: CustomArgumentValidationReceipt,
    *,
    label: str = "",
    form: str = "",
) -> str:
    """The refusal of a call the custom schema rejected before any handler ran; names what failed where.
    The executor passes how a name that is no bare token is written (``label``) and what replaces the advice
    to correct the arguments (``form``), from the tool-name grammar this layer does not read."""
    detail = f": {receipt.detail}" if receipt.detail else ""
    named = label or f"'{str(tool_name or receipt.tool_name)}'"
    return (
        "⚠️ TOOL_ARG_ERROR: Arguments for "
        f"{named} failed the exact custom-tool schema "
        f"({receipt.error_code}){detail}. {form or 'Correct the arguments and call the tool again.'}"
    )


def custom_tool_error_continuation(
    message: Mapping[str, Any],
    receipts: Sequence[CustomArgumentValidationReceipt],
) -> list[Dict[str, Any]]:
    """Return canonical assistant + role=tool errors for invalid custom calls only."""
    by_id = custom_validation_by_call_id(receipts)
    continuation = [dict(message)]
    for call in message.get("tool_calls") or []:
        receipt = by_id.get(str(call.get("id") or ""))
        if receipt is None:
            raise ValueError("custom continuation lacks an exact call receipt")
        function = call.get("function") if isinstance(call, Mapping) else {}
        name = str(function.get("name") or "") if isinstance(function, Mapping) else ""
        content = (
            "⚠️ TOOL_ARG_ERROR: This custom-tool batch was not accepted because "
            "another call failed exact schema validation. Call the tool again."
            if receipt.allows_execution
            else custom_tool_argument_error(name, receipt)
        )
        continuation.append({
            "role": "tool",
            "tool_call_id": receipt.tool_call_id,
            "content": content,
        })
    return continuation


def direct_openai_context_projections(
    messages: Sequence[Mapping[str, Any]],
    tools: Optional[Sequence[Mapping[str, Any]]],
    *,
    provider: str,
    reasoning_effort: str,
    tool_choice: Any = "auto",
    schema_reader: Optional[Callable[[set[str]], Optional[set[str]]]] = None,
    declarations_only: bool = False,
) -> Tuple[Tuple[list[Dict[str, Any]], list[Dict[str, Any]]], ...]:
    """Return the ladder's transcript/catalog shapes, or just declarations for the schema segment."""
    from ouroboros.llm_messages import normalize_replayed_tool_call_arguments

    canonical_messages = [] if declarations_only else [copy.deepcopy(dict(item)) for item in messages]
    canonical_tools = [copy.deepcopy(dict(item)) for item in tools or []]
    function_messages = normalize_replayed_tool_call_arguments(canonical_messages)
    if (
        str(provider or "").strip().lower() != "openai"
        or str(reasoning_effort or "").strip().lower() in {"", "none"}
        or infer_tool_dialect({"tools": canonical_tools}) != "function"
    ):
        return ((function_messages, canonical_tools),)
    try:
        projected = project_function_tool_request_to_openai_custom(
            canonical_tools,
            tool_choice,
        )
        custom_messages = [] if declarations_only else project_messages_for_openai_custom(
            canonical_messages,
            projected.catalog,
            tool_choice=projected.tool_choice, schema_reader=schema_reader,
        )
        custom_tools = projected.catalog.wire_tools()
    except CustomToolProjectionError:
        return ((function_messages, canonical_tools),)
    return (
        (function_messages, canonical_tools),
        (custom_messages, custom_tools),
    )


def projected_context_size_bytes(
    messages: Sequence[Mapping[str, Any]],
    tools: Optional[Sequence[Mapping[str, Any]]],
    *,
    provider: str,
    reasoning_effort: str,
    tool_choice: Any = "auto",
    schema_reader: Optional[Callable[[set[str]], Optional[set[str]]]] = None,
) -> int:
    projections = direct_openai_context_projections(
        messages, tools, provider=provider, reasoning_effort=reasoning_effort,
        tool_choice=tool_choice, schema_reader=schema_reader,
    )
    return max(
        len(json.dumps(
            {"messages": projected_messages, "tools": projected_tools},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8"))
        for projected_messages, projected_tools in projections
    )


__all__ = (
    "CUSTOM_RECEIPTS_USAGE_KEY",
    "REQUEST_WIRE_USAGE_KEY",
    "custom_tool_argument_error",
    "custom_tool_error_continuation",
    "custom_validation_by_call_id",
    "direct_openai_context_projections",
    "exact_tool_dialect_rejection",
    "is_direct_openai_ladder_candidate",
    "normalize_direct_openai_completion",
    "plan_direct_openai_dialect_candidate",
    "pop_custom_validation_receipts",
    "projected_context_size_bytes",
    "sanitize_function_tools",
)
