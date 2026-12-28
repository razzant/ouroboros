"""Speaks Anthropic's own Messages API: its blocks for text, tools, thinking and cache marks.

Anthropic is not OpenAI-compatible: system text is its own block list, tool
calls and tool results are content blocks, thinking is a request-level setting,
and cache writes are reported per tier. This module owns that translation in
both directions plus the request that carries it, so the OpenAI-compatible
shape never leaks into the native wire format or back out of it.
"""


from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ouroboros.model_concurrency import limit_physical_send
from ouroboros.openai_responses_custody import RESPONSES_RECEIPT_KEY, following_result_ids

from ouroboros.anthropic_native_custody import (
    ANTHROPIC_NATIVE_RECEIPT_KEY,
    ANTHROPIC_OPAQUE_PROJECTION_KEY,
    anthropic_replay_scoped,
    mark_replayed_receipts_consumed,
    native_content_for_replay,
    retain_native_assistant_content,
)
from ouroboros.llm_attempt import (
    reply_reserve_send,
    _VALID_CACHE_TTLS,
    _attempt_request,
    _candidate_before_dispatch,
    single_physical_send_active,
    _execute_candidate,
    _finalized_physical_candidate,
    preserve_prior_dispatch,
    strongest_dispatch_capture,
    apply_processing_preference,
    attach_processing_receipt,
    processing_contract_headers,
    processing_refusal,
    reasoning_strip_retry_allowed,
)
from ouroboros.deadline_utils import physical_dispatch_timeout
from ouroboros.llm_messages import _MessageShapingMixin
from ouroboros.llm_stream import AssembledResponse, consume_stream
from ouroboros.llm_capability_policy import normalize_reasoning_effort
from ouroboros.provider_models import anthropic_thinking_off_type
from ouroboros.reasoning_artifacts import note_replay_omission, pop_replay_omission
from ouroboros.request_wire_recovery import (
    finalize_wire_response,
    note_wire_send_failed,
    note_wire_send_succeeded,
    plan_next_wire_retry,
    request_wire_scoped,
)

from ouroboros.transport_custody import is_processing_refusal, standard_retry_send, stream_answered
from ouroboros.usage_accounting import UsageAccountingError, last_physical_attempt_capture, UsageScope, usage_scope
from ouroboros._usage_settlement import settled_cost_facts
from ouroboros._usage_response import (
    _bounded_response_metadata_label, cache_pricing_usage, cache_write_split, cache_write_total,
    malformed_token_counts, native_prompt_tokens, observed_processing_mode, preserve_round_finish, reported_price,
    response_reported_price, stamp_physical_timing, text_token_counts,
)
from ouroboros.event_usage import REPORTED_TOKENS_KEY, anthropic_token_counts, token_count


log = logging.getLogger("ouroboros.llm")


ANTHROPIC_EXPOSURE_BASIS = "anthropic_ordered_blocks_v1_pre_redaction"
ROUTE_ONLY_MASK = "route-only-masked"  # a retained projection's masked reasoning block: a position to skip, no digest
_RETAINED_BLOCK_PATH = re.compile(r"^(?:\$\.)?messages\[(\d+)\](?:\.content\[(\d+)\])?(?=\.|\[|$)")


def _without_cache(block: Any) -> Any:
    return {key: value for key, value in block.items() if key != "cache_control"} if isinstance(block, dict) else block


def _exposure_block(role: str, block: Any) -> Optional[str]:
    from ouroboros.context_compaction import _canonical_bytes, _sha256

    block = _without_cache(block)
    if not isinstance(block, dict) or ANTHROPIC_OPAQUE_PROJECTION_KEY in block or role not in ("assistant", "user"):
        return None
    if block.get("type") == "tool_result" and isinstance(block.get("content"), list):
        block["content"] = [_without_cache(part) for part in block["content"]]
    try:
        return _sha256(_canonical_bytes((role, block)))
    except (RecursionError, UnicodeError):
        return None  # no identity on either side can prove this block


def anthropic_wire_exposure(messages: Any, *, excluded_paths=()) -> Optional[List[Optional[str]]]:
    """Hash the ordered role/block stream before redaction. Coalescing only removes row boundaries."""
    if not isinstance(messages, list) or not all(isinstance(row, dict) and isinstance(row.get("content"), list)
            and row.get("role") in ("assistant", "user") for row in messages):
        return None
    excluded = set()
    for path in excluded_paths:  # legacy projection only: keep each unavailable block's position
        if path in {"$", "$.messages", "messages"}:
            return None
        if match := _RETAINED_BLOCK_PATH.match(path):
            i, j = match.groups()
            excluded.add((int(i), None if j is None else int(j)))
    from ouroboros.llm_messages import route_only_block

    def entry(i, j, role, block):
        masked = (i, None) in excluded or (i, j) in excluded
        digest = None if masked else _exposure_block(role, block)
        masked = masked or isinstance(block, dict) and ANTHROPIC_OPAQUE_PROJECTION_KEY in block
        return ROUTE_ONLY_MASK if masked and role == "assistant" and route_only_block(block) else digest

    return [entry(i, j, row["role"], block) for i, row in enumerate(messages) for j, block in enumerate(row["content"])]


def anthropic_exposure_facts(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Describe one final native candidate for the seal without changing the payload."""
    try:
        blocks = anthropic_wire_exposure(candidate.get("messages"))
    except Exception:  # optional evidence never blocks dispatch or falls back to unordered matches
        log.debug("Anthropic exposure unavailable for the prepared candidate", exc_info=True)
        blocks = None
    return {"exposure_anthropic_blocks": blocks, "exposure_atoms_basis": ANTHROPIC_EXPOSURE_BASIS}


def anthropic_wire_shape(payload: Any) -> bool:
    """Recognize the native envelope on old retained captures lacking a transport stamp."""
    rows = payload.get("messages") if isinstance(payload, dict) else None
    return bool(isinstance(rows, list) and rows and all(isinstance(row, dict) and
        row.get("role") in ("assistant", "user") and isinstance(row.get("content"), list) for row in rows) and
        ("system" in payload or any(isinstance(block, dict) and block.get("type") in ("tool_use", "tool_result")
                                    for row in rows for block in row["content"])))


def _canonical_exposure_row(row: Dict[str, Any]) -> Tuple[List[tuple], Optional[List[tuple]]]:
    """A row's ``(digest, route_only)`` blocks in the order this adapter sends them; ``None`` is shown content they lose.

    A bound native turn is its exact blocks and, beside them, the ordinary projection another route gets. Any other turn
    is that projection alone: neither a Responses reply's items nor a damaged receipt ride here."""
    from ouroboros.context_source_view import native_exposure
    from ouroboros.llm_messages import route_only_block, text_part

    role, content, lost = row.get("role"), row.get("content"), (None, False)
    if role == "system":
        return [], None
    try:
        if role == "tool":
            # The send adapter wraps a marked string in one text block. Strip
            # cache metadata after rendering that exact shape, not by flattening wire blocks.
            if isinstance(content, str) and isinstance(row.get("cache_control"), dict):
                content = _MessageShapingMixin._content_with_cache_boundary(content, row["cache_control"])
            return [(_exposure_block("user", _AnthropicLaneMixin._anthropic_tool_result(row, content)), False)], None
        if role not in ("user", "assistant"):
            return [lost], None
        ordinary = []
        for part in content if isinstance(content, list) else [content]:
            blocks = _AnthropicLaneMixin._anthropic_blocks_from_content([part])
            if role == "assistant" and route_only_block(part):  # sent as a text block of its text, or not at all
                ordinary.extend((_exposure_block(role, block), True) for block in blocks or [part])
                continue
            ordinary.extend((_exposure_block(role, block), False) for block in blocks)
            if isinstance(part, dict) and not text_part(part) and not (blocks and blocks[0]["type"] in ("image", "document")):
                ordinary.append(lost)  # the retained blocks still constrain the order
        calls, arguments_lost = _AnthropicLaneMixin._anthropic_assistant_blocks({**row, "content": None})
        ordinary.extend((_exposure_block(role, block), False) for block in calls)
        whole, native, _ = native_exposure(row)
    except (TypeError, ValueError, AttributeError, RecursionError):
        return [lost], None
    if not whole or arguments_lost:
        ordinary.append(lost)
    if native is None:
        return ordinary, None
    exact = [(_exposure_block(role, block), route_only_block(block)) for block in native]
    return [*exact, *([lost] if arguments_lost else ())], ordinary


def _ordered_exposure_positions(source: Sequence[tuple], wire: Sequence[Optional[str]]) -> List[Optional[int]]:
    """Pair all occurrences of a repeated identity, else its shown ones alone (the route-only ones may be absent), else
    none. A shown pair must be ordered against every other shown pair. One paired alone stands only if a certain pair,
    of an identity paired whole, lies between it and every occurrence that could have been sent in its place."""
    expected, actual = defaultdict(list), defaultdict(list)
    for i, (digest, _) in enumerate(source):
        if digest is not None:
            expected[digest].append(i)
    for i, digest in enumerate(wire):
        actual[digest].append(i)
    pairs: List[Optional[int]] = [None] * len(source)
    alone = []  # each identity paired by its shown occurrences alone, beside its route-only ones left unpaired
    for digest, wanted in expected.items():
        for chosen in (wanted, [i for i in wanted if not source[i][1]]):
            if len(chosen) == len(actual[digest]):
                for left, right in zip(chosen, actual[digest]):
                    pairs[left] = right
                if chosen is not wanted:
                    alone.append((chosen, [i for i in wanted if source[i][1]]))
                break
    shown = [i for i, (_, route_only) in enumerate(source) if not route_only and pairs[i] is not None]
    verified, high, low = pairs.copy(), -1, len(wire)
    for i in shown:
        if pairs[i] < high:
            verified[i] = None
        high = max(pairs[i], high)
    for i in reversed(shown):
        if pairs[i] > low:
            verified[i] = None
        low = min(pairs[i], low)
    # A position's region counts the certain pairs before it. In a region that holds a route-only occurrence, or a shown
    # one out of order, nothing sent tells which occurrence a copy there is, so no shown one of that identity is proven.
    guessed = {i for chosen, _ in alone for i in chosen}
    regions, certain = [], 0
    for i, pair in enumerate(verified):
        regions.append(certain)
        if pair is not None and not source[i][1] and i not in guessed:
            certain += 1
    for chosen, unpaired in alone:
        doubt = {regions[i] for i in unpaired} | {regions[i] for i in chosen if verified[i] is None}
        for i in chosen:
            if regions[i] in doubt:
                verified[i] = None
    return verified


def anthropic_exposed_units(messages: list, wire: Sequence[Optional[str]]) -> tuple:
    """Units whose shown blocks, results included, reached this native send contiguously and in order.

    Route-only blocks may lie between them or be absent: they never prove or withhold a unit and only name
    ``replay_field`` as the atom reader does (``model_send_seal.replay_field_exposure``). One this adapter renders with a
    shown block's own bytes takes its own copy, never the shown one's; one copy of the two proves neither unless a block
    sent between them tells which it is. A flat reasoning carrier never rides this lane."""
    from collections import Counter
    from ouroboros.context_compaction import context_units

    rows = [_canonical_exposure_row(row) for row in messages]
    optional = Counter(digest for blocks, _ in rows for digest, route_only in blocks if route_only and digest)
    between = {*optional, ROUTE_ONLY_MASK}

    def ends_before(anchor: int, blocks: Sequence[tuple]) -> bool:
        for digest in reversed([digest for digest, route_only in blocks if digest and not route_only]):
            while anchor and wire[anchor - 1] != digest and wire[anchor - 1] in between:
                anchor -= 1
            if not anchor or wire[anchor - 1] != digest:
                return False
            anchor -= 1
        return True

    # The first exact result supplies the same anchor on either representation. Reserve all
    # occurrences in order before choosing a shape, so repeated calls cannot borrow that result.
    results = [i for i, row in enumerate(messages) if row.get("role") == "tool"]
    anchors = dict(zip(results, _ordered_exposure_positions([rows[i][0][0] for i in results], wire)))
    source, offsets, replayed, projected = [], [0], set(), set()
    for i, (blocks, ordinary) in enumerate(rows):
        if ANTHROPIC_NATIVE_RECEIPT_KEY in messages[i] and (anchor := anchors.get(i + 1)) is not None:
            if list(wire[max(0, anchor - len(blocks)):anchor]) == [digest for digest, _ in blocks]:
                replayed.add(i)
            elif ordinary and not ends_before(anchor, blocks) and ends_before(anchor, ordinary):
                blocks = ordinary
                projected.add(i)
        source.extend(blocks)
        offsets.append(len(source))
    pairs = _ordered_exposure_positions(source, wire)
    copies = {pair for pair, (_, route_only) in zip(pairs, source) if not route_only}
    visible = [position for position, digest in enumerate(wire) if position in copies or digest not in between]
    places = {position: place for place, position in enumerate(visible)}
    shown = Counter(digest for digest, route_only in source if not route_only)
    sent = {digest: max(0, count - shown[digest]) for digest, count in Counter(wire).items() if digest in optional}
    exposed = []
    for unit in context_units(messages, scope="dialogue"):
        span = [places.get(pairs[i]) for i in range(offsets[unit.start], offsets[unit.end + 1]) if not source[i][1]]
        if not span or span[0] is None or span != list(range(span[0], span[0] + len(span))):
            continue
        unit_rows, native = messages[unit.start:unit.end + 1], ANTHROPIC_NATIVE_RECEIPT_KEY in messages[unit.start]
        own = [] if unit.start in replayed else [
            digest for blocks, _ in rows[unit.start:unit.end + 1] for digest, route_only in blocks if route_only and digest]
        absent = any(not sent.get(digest) for digest in own)
        carried = any(row.get(key) for row in unit_rows if row.get("role") == "assistant"
                      for key in ("reasoning", "reasoning_details", "reasoning_content", RESPONSES_RECEIPT_KEY))
        # Native optional blocks are replayed only when their exact position agrees. A matching
        # hash elsewhere in this send is not enough; the ordinary projection omits the exact form.
        field = ("unknown" if absent and ROUTE_ONLY_MASK in wire else
                 "unbound" if any(sent.get(d) and (native or sent[d] < optional[d]) for d in own) else
                 "omitted" if absent or carried or unit.start in projected else None)
        exposed.append({"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256,
                        **({"replay_field": field} if field else {})})
    return tuple(exposed)


class _AnthropicLaneMixin:
    """Native Anthropic request building, dispatch and response normalisation."""

    @staticmethod
    def _stringify_anthropic_content(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        return str(value)

    @staticmethod
    def _coalesce_anthropic_message(
        messages: List[Dict[str, Any]],
        role: str,
        content: List[Dict[str, Any]],
    ) -> None:
        if not content:
            return
        if messages and messages[-1].get("role") == role and isinstance(messages[-1].get("content"), list):
            messages[-1]["content"].extend(content)
            return
        messages.append({"role": role, "content": list(content)})

    @staticmethod
    def _anthropic_image_block(image_url: str) -> Optional[Dict[str, Any]]:
        url = str(image_url or "").strip()
        if not url:
            return None
        if url.startswith("data:") and ";base64," in url:
            header, data = url.split(",", 1)
            mime = header[5:].split(";", 1)[0] or "image/png"
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": mime,
                    "data": data,
                },
            }
        return {
            "type": "image",
            "source": {
                "type": "url",
                "url": url,
            },
        }

    @staticmethod
    def _anthropic_document_block(part: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The ``document`` block of a canonical PDF original (``tools/vision_media.media_part``), its bytes unchanged
        and its file name as the documented ``title`` (1 to 500 characters); None for any other file part."""
        from ouroboros.media_wire import part_media

        if part_media(part) != ("file", "application/pdf"):
            return None
        title = str(part["file"].get("filename") or "").strip()[:500]
        return {"type": "document", **({"title": title} if title else {}), "source": {
            "type": "base64", "media_type": "application/pdf", "data": part["file"]["file_data"].split(";base64,", 1)[-1]}}

    @classmethod
    def _anthropic_blocks_from_content(cls, content: Any) -> List[Dict[str, Any]]:
        if content is None:
            return []
        if isinstance(content, str):
            return [{"type": "text", "text": content}] if content else []
        if not isinstance(content, list):
            text = cls._stringify_anthropic_content(content)
            return [{"type": "text", "text": text}] if text else []

        blocks: List[Dict[str, Any]] = []
        for block in content:
            if isinstance(block, str):
                if block:
                    blocks.append({"type": "text", "text": block})
                continue
            if not isinstance(block, dict):
                text = cls._stringify_anthropic_content(block)
                if text:
                    blocks.append({"type": "text", "text": text})
                continue

            block_type = str(block.get("type") or "").strip()
            if block_type in {"text", "input_text", "output_text"}:
                text = str(block.get("text") or "")
                if text:
                    normalized = {"type": "text", "text": text}
                    if isinstance(block.get("cache_control"), dict):
                        _ttl = str(block["cache_control"].get("ttl") or "")
                        normalized["cache_control"] = (
                            {"type": "ephemeral", "ttl": _ttl}
                            if _ttl in _VALID_CACHE_TTLS
                            else {"type": "ephemeral"}
                        )
                    blocks.append(normalized)
                continue
            if block_type == "image_url":
                image_url = str((block.get("image_url") or {}).get("url") or "")
                image_block = cls._anthropic_image_block(image_url)
                if image_block:
                    blocks.append(image_block)
                continue
            if block_type == "file" and (document := cls._anthropic_document_block(block)):
                blocks.append(document)
                continue
            if block.get("text"):
                normalized = {"type": "text", "text": str(block.get("text") or "")}
                if isinstance(block.get("cache_control"), dict):
                    _ttl = str(block["cache_control"].get("ttl") or "")
                    normalized["cache_control"] = (
                        {"type": "ephemeral", "ttl": _ttl}
                        if _ttl in _VALID_CACHE_TTLS
                        else {"type": "ephemeral"}
                    )
                blocks.append(normalized)
        return blocks

    @staticmethod
    def _sanitize_anthropic_tool_result_content(content: Any) -> Any:
        """Anthropic rejects empty tool_result content (and 400s on cache_control set
        for an empty text block). Drop empty text blocks, KEEP non-empty / non-text
        (image/document/search) blocks, and substitute a single placeholder only when
        the whole tool result would otherwise be empty (scalar ``""`` or list ``[]``)."""
        placeholder = "(no tool output)"
        if isinstance(content, list):
            cleaned = [
                b for b in content
                if not (
                    isinstance(b, dict)
                    and str(b.get("type") or "") == "text"
                    and not str(b.get("text") or "").strip()
                )
            ]
            return cleaned if cleaned else placeholder
        text = "" if content is None else str(content)
        return text if text.strip() else placeholder

    @classmethod
    def _anthropic_assistant_blocks(cls, msg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], bool]:
        """Fallback assistant blocks and the host-only fact that any call lost its argument representation."""
        from ouroboros.llm_messages import project_tool_call_arguments_object

        blocks = cls._anthropic_blocks_from_content(msg.get("content"))
        arguments_lost = False
        for tool_call in msg.get("tool_calls") or []:
            function = tool_call.get("function") or {}
            arguments, lost = project_tool_call_arguments_object(function.get("arguments"))
            blocks.append({"type": "tool_use", "id": str(tool_call.get("id") or ""),
                           "name": str(function.get("name") or ""), "input": arguments})
            arguments_lost |= lost
        return blocks, arguments_lost

    @classmethod
    def _anthropic_tool_result(cls, msg: Dict[str, Any], content: Any) -> Dict[str, Any]:
        from ouroboros.media_wire import TOOL_WIRE_PART_KEY

        tool_use_id = str(msg.get("tool_call_id") or "")
        if not tool_use_id:
            raise ValueError("Anthropic direct tool result is missing tool_call_id.")
        if isinstance(content, list):
            # Only the explicit current-model read adds canonical media to a tool result.
            # Existing native result blocks and cache boundaries retain their spelling.
            content = [part for block in content for part in (
                cls._anthropic_blocks_from_content([block])
                if isinstance(block, dict) and block.get(TOOL_WIRE_PART_KEY) else [block])]
            content = _MessageShapingMixin._copy_messages_with_cache_policy(
                [{"role": "tool", "content": content}], allow_message_cache_control=True,
                flatten_tool_content_blocks=False,
            )[0]["content"]
        else:
            content = cls._stringify_anthropic_content(content)
        return {"type": "tool_result", "tool_use_id": tool_use_id,
                "content": cls._sanitize_anthropic_tool_result_content(content)}

    def _build_anthropic_messages(
        self,
        messages: List[Dict[str, Any]],
        target: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        messages = self._normalize_system_message_placement(messages)
        system_blocks: List[Dict[str, Any]] = []
        anthropic_messages: List[Dict[str, Any]] = []

        for message_index, msg in enumerate(messages):
            role = str(msg.get("role") or "").strip().lower()
            if role == "system":
                system_blocks.extend(self._anthropic_blocks_from_content(msg.get("content")))
                continue
            content = msg.get("content")
            if role in {"user", "tool"} and isinstance(msg.get("cache_control"), dict):
                # The seal's host-only row mark, rendered on this send copy only.
                content = self._content_with_cache_boundary(content, msg["cache_control"])

            if role == "user":
                self._coalesce_anthropic_message(
                    anthropic_messages,
                    "user",
                    self._anthropic_blocks_from_content(content),
                )
                continue

            if role == "assistant":
                assistant_blocks = (
                    native_content_for_replay(msg, target, following_result_ids(messages, message_index))
                    if target is not None else None
                )
                if assistant_blocks is None:
                    assistant_blocks, _ = self._anthropic_assistant_blocks(msg)
                self._coalesce_anthropic_message(anthropic_messages, "assistant", assistant_blocks)
                continue

            if role == "tool":
                self._coalesce_anthropic_message(
                    anthropic_messages, "user", [self._anthropic_tool_result(msg, content)],
                )

        return system_blocks, anthropic_messages

    @staticmethod
    def _build_anthropic_tool_choice(tool_choice: Any) -> Optional[Dict[str, Any]]:
        if not tool_choice or tool_choice == "auto":
            return None
        if isinstance(tool_choice, dict):
            function = tool_choice.get("function") or {}
            name = str(function.get("name") or "").strip()
            if name:
                return {"type": "tool", "name": name}
            return None
        if not isinstance(tool_choice, str):
            return None
        if tool_choice in {"required", "any"}:
            return {"type": "any"}
        if tool_choice == "none":
            return {"type": "none"}
        return {"type": "tool", "name": tool_choice}

    @staticmethod
    def _cache_write_split(raw_usage: Dict[str, Any]) -> Dict[str, Optional[int]]:
        """The native write bins exposed by both native and OpenRouter replies."""
        return cache_write_split(raw_usage) if isinstance(raw_usage, dict) else {}

    def _normalize_anthropic_response(
        self,
        resp_dict: Dict[str, Any],
        target: Dict[str, Any],
        prompt_cache_ttl: Optional[str] = None,
        *, wire_response: Any = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        content_blocks = resp_dict.get("content") or []
        text_parts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        for block in content_blocks:
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type") or "").strip()
            if block_type == "text":
                text = str(block.get("text") or "")
                if text:
                    text_parts.append(text)
            elif block_type == "tool_use":
                tool_calls.append({
                    "id": str(block.get("id") or ""),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or ""),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                    },
                })

        raw_usage = resp_dict.get("usage") or {}
        write_split = self._cache_write_split(raw_usage)
        written, invalid_write = cache_write_total(raw_usage, write_split)
        # The one write total the ledger reads (any valid alias, or both lifetime bins); unknown stays unknown.
        reported_written = None if invalid_write else written
        # v6.77.0: Anthropic EXCLUDES cache reads/writes from `input_tokens`, while
        # `prompt_tokens` is the OpenAI-semantics TOTAL input every consumer assumes —
        # `pricing.regular_input = prompt_tokens - cached - cache_write` clamped fresh
        # input to 0 on a cache-heavy call (and cache_hit_rate could exceed 1.0).
        inclusive = native_prompt_tokens(raw_usage, write_split, written, invalid_write)
        # With no reported writes the historical billing default is zero.
        if written is None and not (write_split or invalid_write):
            written = 0
        # An invalid counter is never laundered into a measured one: ``token_count`` keeps a
        # reported zero, keeps an unreported count unknown and never raises, so a malformed
        # count neither zeroes the row nor costs it its healthy neighbours or the reported
        # bill below. The read counter keeps the unreported-adds-nothing billing zero cache
        # routing reads (#1580); only a count that was reported may measure zero.
        cache_read = token_count(raw_usage.get("cache_read_input_tokens"))
        if raw_usage.get("cache_read_input_tokens") is None:
            cache_read = 0
        usage: Dict[str, Any] = {
            "prompt_tokens": inclusive,
            "completion_tokens": token_count(raw_usage.get("output_tokens")),
            "cached_tokens": cache_read,
            "cache_write_tokens": written,
            **({"cache_write_tokens_invalid": True} if invalid_write else {}),
            "provider": "anthropic",
            "resolved_model": str(target.get("usage_model") or target.get("resolved_model") or ""),
        }
        if (reported_model := _bounded_response_metadata_label(resp_dict.get("model"))) is not None:
            usage["reported_model"] = reported_model  # the reply's own ``model``; ``resolved_model`` stays the priced target
        # The counters above keep their billing shape; events read what was REPORTED (#1578).
        usage[REPORTED_TOKENS_KEY] = anthropic_token_counts({**raw_usage, "cache_creation_input_tokens": reported_written})
        for key in ("speed", "service_tier", "processing"):
            if key in raw_usage:
                usage[key] = raw_usage[key]
        attach_processing_receipt(target, usage)
        if isinstance(resp_dict.get("_stream_receipt"), dict):
            usage["stream_receipt"] = dict(resp_dict["_stream_receipt"])
        if prompt_cache_ttl:
            usage["prompt_cache_ttl"] = prompt_cache_ttl
        if write_split:
            usage["cache_write_tokens_by_ttl"] = write_split
        if isinstance(target.get("wire_layout"), dict):  # the shape this call's payload took (``_build_remote_candidate``)
            usage["wire_layout"] = dict(target["wire_layout"])
        if isinstance(wire_response, AssembledResponse):
            amount, invalid, basis, _ = response_reported_price(resp_dict, raw_usage, wire_response)
        else:
            amount, invalid, basis = reported_price(raw_usage, resp_dict.get("total_cost_usd"))
        if basis:
            usage["cost_basis"] = basis
        if amount is not None:
            usage["cost"] = amount
        elif invalid:
            usage["cost_invalid"] = True
        elif settled := settled_cost_facts(usage):
            usage.update(settled)  # the owner's tariff its attempt pinned (``manual_pricing``), never a fresh price
        elif (not usage.get("provider_reported_cost_only")
                and not malformed_token_counts(raw_usage) and any(counts := (inclusive, text_token_counts(raw_usage)[1]))):
            # The ledger's reading: a malformed count prices nothing; an unreported output count is no observed zero.
            from ouroboros.pricing import estimate_cost_optional

            estimated_cost = estimate_cost_optional(
                usage["resolved_model"],
                *counts,
                cache_usage=cache_pricing_usage(usage, written, write_split),
                provider="anthropic",
                **({"processing_mode": observed_processing_mode("anthropic", usage)}
                   if usage.get("processing") else {}),
            )
            if estimated_cost is not None:
                usage["cost"] = estimated_cost
                usage["cost_estimated"] = True
        if usage.get("cost") is None:
            usage["cost"] = None
            if malformed_token_counts(raw_usage):
                # The row keeps its projection; the partial fact that settlement already
                # refuses keeps the loop's estimator off a malformed count as well.
                usage["cost_coverage"] = "partial"
        usage["cost_final"] = bool(
            usage.get("cost") is not None and not usage.get("cost_estimated")
        )
        # Disclose and clear any tier note pending for this call (this lane's payload stages
        # none); normal dispatch adaptation is disclosed through usage.request_wire.
        _clamp_note = self._pop_effort_clamp_disclosure()
        if _clamp_note:
            usage["reasoning_effort_clamped"] = _clamp_note
        _cache_note = self._pop_thread_disclosure("_cache_breakpoint_tls")
        if _cache_note:
            usage["prompt_cache_breakpoints_reduced"] = _cache_note

        message: Dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_parts),
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        # Surface Anthropic's stop_reason for direct-lane empty-response classification.
        stop_reason = resp_dict.get("stop_reason")
        if stop_reason:
            message["stop_reason"] = str(stop_reason)
        preserve_round_finish(usage, message, present="stop_reason" in resp_dict, value=stop_reason)
        if isinstance(details := resp_dict.get("stop_details"), dict):  # a refusal's category and explanation: a call fact
            usage["stop_details"] = {key: details.get(key) for key in ("category", "explanation")}
        message = retain_native_assistant_content(message, content_blocks, target)
        if tool_calls or str(message.get("content") or "").strip():
            message = mark_replayed_receipts_consumed(message)
        finalize_wire_response(message, usage)
        return message, usage

    def _build_remote_candidate(
        self, target: Dict[str, Any], messages: List[Dict[str, Any]],
        reasoning_effort: str, max_tokens: int, tool_choice: str,
        temperature: Optional[float], tools: Optional[List[Dict[str, Any]]],
        **remote_kwargs: Any,
    ) -> Dict[str, Any]:
        if target.get("provider") != "anthropic":
            return self._build_remote_kwargs(
                target, messages, reasoning_effort, max_tokens, tool_choice,
                temperature, tools, **remote_kwargs,
            )
        target["requested_reasoning_effort"] = normalize_reasoning_effort(reasoning_effort)
        source_messages = messages
        system, messages = self._build_anthropic_messages(messages, target)
        payload: Dict[str, Any] = {
            "model": str(target.get("resolved_model") or ""),
            "messages": messages, "max_tokens": max_tokens,
        }
        effort = normalize_reasoning_effort(reasoning_effort)
        if effort == "none":
            # The exact model's own off state; its signed between-tool notes replay through custody.
            payload["thinking"] = {"type": anthropic_thinking_off_type(payload["model"])}
        elif effort:
            payload["thinking"] = {"type": "adaptive"}
            payload["output_config"] = {"effort": "low" if effort == "minimal" else effort}
        if system:
            payload["system"] = system
        if temperature is not None:
            payload["temperature"] = temperature
        anthropic_tools = self._build_anthropic_tools(tools)
        if anthropic_tools:
            payload["tools"] = anthropic_tools
            choice = self._build_anthropic_tool_choice(tool_choice)
            if choice:
                payload["tool_choice"] = choice
        # A builder input, never a later mutation: whoever prices this payload
        # before the send (the budget wrap-up) builds it here too, and a key added
        # after the builder is a key the priced copy never has.
        if remote_kwargs.get("stream"):
            payload["stream"] = True
        apply_processing_preference(target, payload)
        target.pop("wire_layout", None)  # a reused target keeps no earlier build's shape
        if layout := self._cache_declared_system_context(source_messages, payload):
            target["wire_layout"] = layout
        return payload

    @request_wire_scoped
    @anthropic_replay_scoped
    def _chat_anthropic(
        self,
        target: Dict[str, Any],
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        reasoning_effort: str,
        max_tokens: int,
        tool_choice: str,
        temperature: Optional[float] = None,
        timeout: Optional[float] = None,
        allow_server_web_search: bool = False,
        stream: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        import requests

        from ouroboros.credential_refusal import require_key

        require_key(target)  # no x-api-key, no request
        pop_replay_omission()
        reasoning_omitted = False
        request_timeout = float(timeout) if timeout and timeout > 0 else 120
        # A caller that leaves this lane its own two minutes is answered by a stream: they bound a silence then, not the
        # time Claude thinks. One that allows less keeps the whole answer within its time.
        asked, stream = stream, stream or request_timeout >= 120
        payload = self._build_remote_candidate(
            target, messages, reasoning_effort, max_tokens, tool_choice, temperature, tools,
            stream=stream,
        )
        self._normalize_payload_cache_ttl(target, payload)

        url = f"{str(target.get('base_url') or '').rstrip('/')}/messages"
        headers = {
            "x-api-key": str(target.get("api_key") or ""),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        prior_capture = None
        sent = None

        def _send_once(candidate: Dict[str, Any]):
            nonlocal prior_capture, sent
            candidate = sent = _finalized_physical_candidate(target, candidate, "messages", fresh_clock=True)
            request = _attempt_request(target, candidate, source="llm.anthropic")

            def _post():
                from urllib.request import getproxies

                from ouroboros.net_transport import answer_hook, reaches_directly, requests_verify_kwargs
                from ouroboros.utils import transport_no_proxy

                # A send holding an original follows no redirect either: requests could repeat its bytes
                # and the key's own header at another address (``vision_media.bind_for_target``).
                reject_redirects = single_physical_send_active() or target.get("follow_redirects") is False
                t_dispatch = time.monotonic()

                def receive(sent):
                    if reject_redirects and 300 <= sent.status_code < 400:
                        # The first request received a reply; it cannot be released as unsent.
                        sent.close()
                        raise requests.HTTPError(f"Model endpoint redirect not followed (HTTP {sent.status_code})",
                                                 response=sent)
                    if sent.status_code >= 400:
                        body_preview = (sent.text or "")[:2000]
                        error = requests.HTTPError(
                            f"{sent.status_code} {sent.reason} for url {sent.url}: {body_preview}",
                            response=sent,
                        )
                        refusal = processing_refusal(target, candidate, error)
                        if refusal is error:
                            raise error
                        raise refusal from error
                    if not candidate.get("stream"):
                        return sent
                    headers = getattr(sent, "headers", None) or {}
                    if asked or "text/event-stream" in str(headers.get("content-type")).lower():
                        return consume_stream(stream_answered(sent), native=True, started_mono=t_dispatch)
                    getattr(sent, "content", None)  # a gateway that does not stream answers whole; read inside this send
                    return sent

                def post(sender):
                    nonlocal t_dispatch
                    t_dispatch = time.monotonic()
                    try:
                        out = receive(sender(url, headers={**headers, **processing_contract_headers(target, candidate)},
                                             json=candidate, timeout=physical_dispatch_timeout(request_timeout),
                                             hooks=answer_hook(follows_redirects=not reject_redirects),
                                             **({"allow_redirects": False} if reject_redirects else {}),
                                             **requests_verify_kwargs(),
                                             **({"stream": True} if candidate.get("stream") else {})))
                    except Exception as error:
                        stamp_physical_timing(error, t_dispatch)  # a refused send's measured time rides its error
                        raise
                    if not isinstance(out, AssembledResponse):
                        stamp_physical_timing(out, t_dispatch)
                    return out

                # ``requests`` asks for a proxy by itself; an address reached past one takes a session that does not and
                # is told the certificates the environment names.
                if (transport_no_proxy() or getproxies()) and reaches_directly(target):
                    with requests.Session() as session:
                        session.trust_env = False
                        session.verify = (os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("CURL_CA_BUNDLE")
                                          or True)
                        return post(session.post)
                return post(requests.post)

            try:
                result = _execute_candidate(
                    request,
                    limit_physical_send(target, _post),
                    _candidate_before_dispatch(candidate, request, exposure=anthropic_exposure_facts),
                )
                note_wire_send_succeeded(last_physical_attempt_capture(), target)
                prior_capture = strongest_dispatch_capture(prior_capture, last_physical_attempt_capture())
                return result, request.prompt_cache_ttl
            except UsageAccountingError as exc:
                self._pop_effort_clamp_disclosure()
                note_wire_send_failed()
                preserve_prior_dispatch(exc, prior_capture)
                raise
            except Exception as exc:
                prior_capture = strongest_dispatch_capture(prior_capture, getattr(exc, "physical_attempt_capture", None))
                note_wire_send_failed()
                raise

        from ouroboros.request_wire_recovery import rebind_registered_source

        send = reply_reserve_send(target, _send_once, lambda: sent)
        standard = False
        for attempt in range(9):
            try:
                with standard_retry_send(standard):
                    response, prompt_cache_ttl = send(payload)
                break
            except UsageAccountingError:
                raise
            except Exception as exc:
                retry = None if single_physical_send_active() else plan_next_wire_retry(payload, error=exc, target=target)
                standard = retry is not None and is_processing_refusal(exc)
                if (retry is None and not single_physical_send_active() and not reasoning_omitted
                        and sent is not None and reasoning_strip_retry_allowed(exc, sent)
                        and any(isinstance(block, dict) and block.get("type") in {"thinking", "redacted_thinking"}
                                for row in sent["messages"] if row["role"] == "assistant" and isinstance(row["content"], list)
                                for block in row["content"])):
                    # Rebuild only the transcript Main will adopt; the sent tier, cap and wire repairs stay.
                    rebuilt = self._build_remote_candidate(
                        target, self._strip_openrouter_roundtrip_metadata(messages, keep_reasoning_content=True),
                        reasoning_effort, sent["max_tokens"], tool_choice, temperature, tools, stream=stream,
                    )
                    self._normalize_payload_cache_ttl(target, rebuilt)
                    def strip(source):
                        return {**source, "messages": rebuilt["messages"]}
                    retry = rebind_registered_source(sent, strip) or strip(sent)
                    reasoning_omitted = True
                if retry is None or attempt == 8:
                    self._pop_effort_clamp_disclosure()
                    if retry is None:
                        raise
                    raise RuntimeError("request-wire recovery action bound exhausted") from exc
                payload = retry
        body = response.json()
        result = self._normalize_anthropic_response(
            body,
            target,
            prompt_cache_ttl=prompt_cache_ttl,
            wire_response=response,
        )
        if reasoning_omitted and self._provider_body_error(body) is None:
            note_replay_omission(True)
            log.warning("Anthropic 400: retry succeeded without the replayed reasoning")
        return result



def anthropic_web_search_server_tool(
    *,
    api_key: str,
    model: str,
    query: str,
    accounting_scope: Optional[UsageScope] = None,
    timeout: Optional[float] = None,
    processing_preference: str | None = None,
    target: Optional[Dict[str, Any]] = None,
    _recovery: Any,
) -> Any:
    """Run Anthropic's provider-owned web_search server tool."""

    import anthropic
    import os
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.usage_accounting import current_usage_scope
    from dataclasses import replace

    if target is None:
        base_url = os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"
        target = {"provider": "anthropic", "usage_model": model, "resolved_model": model,
                  "api_key": api_key, "base_url": base_url.rstrip("/") + "/v1"}
    target = {**target, "processing_preference": resolve_processing_preference("websearch", override=processing_preference)}
    # Messages.create adds /v1/messages; keep any prefix on the chosen endpoint.
    messages_base = target["base_url"].rstrip("/")
    if not messages_base.endswith("/v1"):
        raise ValueError("Anthropic Messages search needs a resolved /v1 base")
    client_kwargs: Dict[str, Any] = {"api_key": target["api_key"], "base_url": messages_base.removesuffix("/v1"),
                                     "max_retries": 0}
    if target.get("default_headers"):
        client_kwargs["default_headers"] = dict(target["default_headers"])
    if timeout is not None:
        client_kwargs["timeout"] = float(timeout)
    payload = dict(
        model=target["resolved_model"],
        max_tokens=2048,
        tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
        messages=[{"role": "user", "content": query}],
    )
    apply_processing_preference(target, payload)
    from ouroboros.net_tls import ssl_context_for_bundle
    from ouroboros.net_transport import extra_ca_bundle, observe_sends

    bundle = extra_ca_bundle()
    http_cls = getattr(anthropic, "DefaultHttpxClient", None)
    if bundle is not None and http_cls is not None:
        # The SDK's own Default client keeps env proxies and takes the trust bundle as ``verify``.
        client_kwargs["http_client"] = http_cls(verify=ssl_context_for_bundle(bundle))
    client = observe_sends(anthropic.Anthropic(**client_kwargs))
    def send(**candidate):
        # The stable Messages SDK exposes beta speed only through extra_body.
        # The merged HTTP body still equals the sealed native candidate above.
        kwargs = {key: value for key, value in candidate.items() if key != "speed"}
        if "speed" in candidate:
            kwargs["extra_body"] = {"speed": candidate["speed"]}
        if headers := processing_contract_headers(target, candidate):
            kwargs["extra_headers"] = headers
        return client.messages.create(**kwargs)
    if timeout is not None:
        payload["timeout"] = float(timeout)  # the leg's own bound: each send narrows it, never replaces it (#572)
    scope = replace(accounting_scope or current_usage_scope() or UsageScope(), source="web_search.anthropic")
    with usage_scope(scope):
        return _recovery(send, payload, target, search_server_tool=True)
