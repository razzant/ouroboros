"""Exact direct-OpenAI Responses output custody.

A Responses reply is an ordered list of output items: reasoning (opaque ``encrypted_content`` under
``store: false``), assistant messages with their ``phase``, and function calls with their ``call_id``.
The canonical transcript keeps the visible text and calls; one private receipt beside them keeps the
items exactly as returned. The next request on the SAME connection, endpoint, API and model replays
a completed turn whole, so reasoning continuity, phases and call identity survive tool rounds,
commentary rounds, owner follow-ups, checkpoints and restores.

A receipt binds that route and the canonical text and calls it was produced with. An edited, folded,
incomplete or route-changed turn projects canonically, without item ids, never as a partial native
replay, and no item reaches another provider, connection or model (``llm_messages`` scrubs every
receipt from other routes' send copies). Whether the server used replayed reasoning is its own report
(``input_transformations`` on the reply), not something this receipt asserts. Public projections drop
the receipt; checkpoints keep it. A replayed turn stays active for compaction until a later answered
request consumed it, as the native Anthropic unit does (``responses_tool_unit_active``).
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ouroboros.request_wire_contract import canonical_sha256, normalize_endpoint

RESPONSES_RECEIPT_KEY = "_openai_responses_items"
RESPONSES_CONSUMED_KEY = "_openai_responses_consumed"
RESPONSES_CUSTODY_PROJECTION_KEY = "_openai_responses_custody"
RESPONSES_PRIVATE_KEYS = frozenset({RESPONSES_RECEIPT_KEY, RESPONSES_CONSUMED_KEY})
# Per-call witnesses: input span, canonical hash of the ordered items, and original item receipt digest.
REPLAYED_TARGET_KEY = "_openai_responses_replayed"
EXCHANGE_TARGET_KEY = "_openai_responses_exchange_starts"
_VERSION = 1
_RECEIPT_FIELDS = frozenset({"version", "route", "status", "items_sha256", "items_json", "call_ids"})


def _items_json(items: Sequence[Any]) -> str:
    return json.dumps(list(items), ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def route_identity(target: Mapping[str, Any]) -> Dict[str, str]:
    """The exact route a receipt may replay on: provider, endpoint, API, connection and model."""
    endpoint = normalize_endpoint(target.get("base_url"))
    model = str(target.get("resolved_model") or "").strip()
    if (str(target.get("provider") or "") != "openai" or target.get("api_surface") != "responses"
            or not endpoint or not model):
        raise ValueError("Responses custody requires an exact direct OpenAI Responses route")
    return {"provider": "openai", "endpoint_sha256": canonical_sha256(endpoint), "api_surface": "responses",
            "connection": str(target.get("connection") or ""), "model": model}


def message_text(item: Mapping[str, Any]) -> str:
    """The visible text of one assistant ``message`` item (its ``output_text`` parts, in order)."""
    parts = item.get("content") if isinstance(item.get("content"), list) else []
    return "".join(str(part.get("text") or "") for part in parts
                   if isinstance(part, Mapping) and part.get("type") == "output_text")


def visible_text(items: Sequence[Any]) -> str:
    """The canonical ``content`` of a reply: its assistant messages' text, a blank line between messages."""
    texts = [message_text(item) for item in items if isinstance(item, Mapping) and item.get("type") == "message"]
    return "\n\n".join(text for text in texts if text)


def final_answer_text(message: Mapping[str, Any]) -> Optional[str]:
    """The text the provider marked ``final_answer``, read from the items an intact completed reply carries.

    ``None``: the canonical ``content`` is the reply's text (no intact receipt, as on any Chat-shaped lane, or no
    message carries a ``phase``). ``""``: phases are marked and none is the final answer, so the reply's
    commentary is progress, never its answer. The canonical text, log and accounting copies are untouched."""
    validated = validated_items(message)
    if validated is None:
        return None
    marked = [(item.get("phase"), message_text(item)) for item in validated[1] if item.get("type") == "message"]
    marked = [(phase, text) for phase, text in marked if text]
    if not any(phase for phase, _text in marked):
        return None
    return "\n\n".join(text for phase, text in marked if phase == "final_answer")


def function_calls(items: Sequence[Any]) -> List[Dict[str, Any]]:
    return [dict(item) for item in items if isinstance(item, Mapping) and item.get("type") == "function_call"]


def retain_items(message: Mapping[str, Any], items: Sequence[Any], target: Mapping[str, Any],
                 status: str) -> Dict[str, Any]:
    """The canonical reply with its exact output items attached, whatever its status. Only a completed turn
    whose canonical text and calls equal the items ever replays; any other one is retained, never re-sent."""
    out = copy.deepcopy(dict(message))
    if not items:
        return out
    encoded = _items_json(items)
    out[RESPONSES_RECEIPT_KEY] = {
        "version": _VERSION, "route": route_identity(target), "status": str(status or ""),
        "items_sha256": _sha256(encoded), "items_json": encoded,
        "call_ids": [str(call.get("call_id") or "") for call in function_calls(items)],
    }
    return out


def _canonical_matches(message: Mapping[str, Any], items: Sequence[Mapping[str, Any]]) -> bool:
    """The canonical row still says what the items said: the same text and the same calls in order."""
    if str(message.get("content") or "") != visible_text(items):
        return False
    native = function_calls(items)
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list) or len(calls) != len(native):
        return False
    for call, item in zip(calls, native):
        function = call.get("function") if isinstance(call, Mapping) else None
        if not (isinstance(function, Mapping) and call.get("id") == item.get("call_id")
                and function.get("name") == item.get("name") and function.get("arguments") == item.get("arguments")):
            return False
    return True


def validated_items(message: Mapping[str, Any],
                    target: Optional[Mapping[str, Any]] = None) -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Intact completed items bound to their row and, when given, the exact replay route."""
    return _bound_items(message, target=target)


def _bound_items(message, *, target=None, for_exposure=False):
    raw = message.get(RESPONSES_RECEIPT_KEY) if isinstance(message, Mapping) else None
    if not isinstance(raw, Mapping) or set(raw) != _RECEIPT_FIELDS or raw.get("version") != _VERSION:
        return None
    incomplete = for_exposure and raw.get("status") == "incomplete"
    if raw.get("status") != "completed" and not incomplete:
        return None
    if target is not None:
        try:
            if dict(raw.get("route") or {}) != route_identity(target):
                return None
        except ValueError:
            return None
    encoded = raw.get("items_json")
    if not isinstance(encoded, str) or _sha256(encoded) != raw.get("items_sha256"):
        return None
    try:
        items = json.loads(encoded)
    except (TypeError, ValueError):
        return None
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        return None
    if [str(call.get("call_id") or "") for call in function_calls(items)] != list(raw.get("call_ids") or []):
        return None
    if incomplete:
        # The reply adapter keeps the received text; a function-call fragment is not a canonical call.
        if message.get("tool_calls") or message.get("content") != visible_text(items):
            return None
    elif not _canonical_matches(message, items):
        return None
    return dict(raw), items


def native_items_for_replay(message: Mapping[str, Any], target: Dict[str, Any],
                            matching_result_ids: Sequence[str], *, start: int) -> Optional[List[Dict[str, Any]]]:
    """The exact items of a completed same-route turn whose following tool results are exactly its calls;
    None sends the canonical projection instead. Records the replayed digest on the per-call ``target``."""
    validated = validated_items(message, target)
    if validated is None:
        return None
    receipt, items = validated
    if list(matching_result_ids) != list(receipt["call_ids"]):
        return None
    # Finalization may reorder object keys; array order and every field value are significant.
    target.setdefault(REPLAYED_TARGET_KEY, []).append((start, len(items), canonical_sha256(items), receipt["items_sha256"]))
    return copy.deepcopy(items)


def following_result_ids(messages: Sequence[Mapping[str, Any]], index: int) -> List[str]:
    """The call ids of the tool rows right after an assistant row, read in place: a replay needs exactly its own."""
    ids: List[str] = []
    for row in (messages[position] for position in range(index + 1, len(messages))):
        if str(row.get("role") or "") != "tool":
            break
        ids.append(str(row.get("tool_call_id") or ""))
    return ids


def items_for_exposure(message: Mapping[str, Any]) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
    """A bound reply's replay digest (``""``: incomplete, never replayed) and items, for comparison, never a replay."""
    bound = _bound_items(message, for_exposure=True)
    if bound is None:
        return None
    receipt, items = bound
    return (receipt["items_sha256"] if receipt["status"] == "completed" else ""), items


def response_exchange_digests(items, spans):
    """One ordered exchange per assistant span, including its contiguous bound results.

    The old projection can show an ordinary canonical input, but cannot recover provider-native
    fields or the boundary between a textless call and preceding prose. A new seal has that boundary.
    """
    from ouroboros.context_source_view import exchange_digest, native_exchange_digest

    def kind(index):
        return items[index].get("type") if index < len(items) and isinstance(items[index], dict) else None

    i = 0
    while i < len(items):
        start = i
        i += 1
        head = items[start]
        if not isinstance(head, dict):
            continue
        if spans is not None:
            if start not in spans:
                continue
            i, native = spans[start]
            assistant = items[start:i]
            text = visible_text(assistant) if native else next(
                (row["content"] for row in assistant if row.get("role") == "assistant" and not row.get("type")), "")
            calls = function_calls(assistant)
        else:
            native = None
            plain = head.get("role") == "assistant" and not kind(start)
            if not plain and kind(start) != "function_call":
                continue
            if not plain and start and (not isinstance(items[start - 1], dict)
                    or items[start - 1].get("role") == "assistant" or kind(start - 1) == "reasoning"):
                continue  # a textless prefix with an unbound preceding row is not a proven exchange
            text = head.get("content", "") if plain else ""
            i = start + int(plain)
            while kind(i) == "function_call":
                i += 1
            calls = items[start + int(plain):i]
            if any(set(call) != {"type", "call_id", "name", "arguments"} for call in calls):
                continue  # no canonical witness for a native item in an old record
        j = i
        while kind(j) == "function_call_output":
            j += 1
        outputs, i = items[i:j], j
        if i < len(items) and items[i] is None:
            continue
        key = exchange_digest([{"role": "assistant", "content": text, "tool_calls": [
            {"id": c.get("call_id"), "function": {"name": c.get("name"), "arguments": c.get("arguments")}} for c in calls]},
            *({"role": "tool", "tool_call_id": out.get("call_id"), "content": out.get("output")} for out in outputs)])
        if key is not None:
            yield native_exchange_digest(key, native) if native else key


def replay_exposure(candidate, spans, canonical_spans):
    """Bind each span to the FINAL input; optional native evidence is separate from its visible exchange."""
    from ouroboros.model_send_seal import counted_wire_exposure

    items = candidate.get("input") or []
    matched = {start: (start + count, digest) for start, count, expected, digest in (*spans, *canonical_spans)
               if canonical_sha256(items[start:start + count]) == expected}
    return counted_wire_exposure(candidate, responses_spans=matched)


def mark_consumed(message: Dict[str, Any], target: Mapping[str, Any]) -> Dict[str, Any]:
    """Bind the receipts this request replayed to its answered reply (releases them for compaction)."""
    consumed = [digest for _, _, _, digest in target.get(REPLAYED_TARGET_KEY) or ()]
    if consumed:
        message[RESPONSES_CONSUMED_KEY] = list(dict.fromkeys(consumed))
    return message


def responses_tool_unit_active(messages: Sequence[Mapping[str, Any]], assistant_index: int,
                               result_end_index: int) -> bool:
    """True for a replayable turn until a later answered request consumed its replay."""
    if not (0 <= assistant_index < len(messages)):
        return False
    validated = validated_items(messages[assistant_index])
    if validated is None:
        return False
    digest = validated[0]["items_sha256"]
    for later in (messages[position] for position in range(result_end_index + 1, len(messages))):
        consumed = later.get(RESPONSES_CONSUMED_KEY) if isinstance(later, Mapping) else None
        if isinstance(consumed, list) and digest in consumed:
            return False
    return True


def receipt_projection(receipt: Any) -> Dict[str, Any]:
    """Type, order, size and digest of a receipt's items, never their values."""
    encoded = receipt.get("items_json") if isinstance(receipt, Mapping) else None
    if not isinstance(encoded, str):
        return {"item_types": [], "size_bytes": 0, "sha256": ""}
    try:
        items = json.loads(encoded)
    except (TypeError, ValueError):
        items = []
    return {"item_types": [str(item.get("type") or "opaque") for item in items if isinstance(item, Mapping)]
            if isinstance(items, list) else [], "status": str(receipt.get("status") or ""),
            "size_bytes": len(encoded.encode("utf-8")), "sha256": _sha256(encoded)}


def receipt_size_bytes(message: Mapping[str, Any]) -> int:
    """Bytes of the items a receipt would replay, for the context estimator's proxy."""
    raw = message.get(RESPONSES_RECEIPT_KEY) if isinstance(message, Mapping) else None
    encoded = raw.get("items_json") if isinstance(raw, Mapping) else None
    return len(encoded.encode("utf-8")) if isinstance(encoded, str) else 0


def reasoning_receipt_bytes(message: Mapping[str, Any]) -> int:
    """UTF-8 bytes contributed by ``reasoning`` items in a validated Responses receipt (size only)."""
    validated = validated_items(message)
    if validated is None:
        return 0
    raw, items = validated
    encoded = raw.get("items_json")
    if not isinstance(encoded, str):
        return 0
    non_r = [item for item in items if not (isinstance(item, Mapping) and item.get("type") == "reasoning")]
    if len(non_r) == len(items):
        return 0
    total_bytes = len(encoded.encode("utf-8"))
    return max(0, total_bytes - (len(_items_json(non_r).encode("utf-8")) if non_r else 0))
