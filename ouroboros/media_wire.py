"""Canonical inline media parts, Chat's observation envelope, and their fit estimates.

These codecs know representations, not routes or grants. ``vision_media`` decides
and measures delivery; projecting a part does not authorize a send.
"""
from __future__ import annotations

import base64
from typing import Any, Iterator, Tuple

TOOL_WIRE_PART_KEY = "_tool_native_media"
TOOL_IMAGE_TYPE = "_tool_image"
# ``input_audio.format`` by the MIME we detect, and the video label the gateway documents for QuickTime
# (OpenRouter multimodal audio and video guides, read 2026-12-10); a Claudexor source's classes name the same MIME types.
AUDIO_FORMATS = {"audio/wav": "wav", "audio/mpeg": "mp3", "audio/ogg": "ogg", "audio/flac": "flac",
                 "audio/aac": "aac", "audio/mp4": "m4a", "audio/webm": "webm"}
_AUDIO_MIMES = {name: mime for mime, name in AUDIO_FORMATS.items()}
_VIDEO_LABELS = {"video/quicktime": "video/mov"}

# The fit estimate's allowance per KiB of an original (``context_measurement._bounded_prompt_rows``): a proxy of the
# request window, which is measured in tokens, from the size of the bytes carried inline. It is neither a tariff nor
# an upper bound on cost: what a provider charges for video, speech or pages follows its own units. A picture has no
# rate here: whatever its size, it takes the estimator's one image allowance (``media_token_proxy``).
_TOKENS_PER_KIB = {"video_url": 16, "input_audio": 16, "file": 32}
MEDIA_PART_TYPES = frozenset({*_TOKENS_PER_KIB, TOOL_IMAGE_TYPE})


def media_part(raw: bytes, mime: str, kind: str, name: str) -> dict:
    """The Chat content part that carries ``raw`` unchanged."""
    if kind == "image":
        from ouroboros.image_preparation import EXPLICIT_IMAGE_MAX_BYTES, prepare_image_bytes

        image = prepare_image_bytes(raw, max_bytes=EXPLICIT_IMAGE_MAX_BYTES)
        return {"type": TOOL_IMAGE_TYPE, TOOL_IMAGE_TYPE: {"url": "data:" + image.mime + ";base64," +
                base64.b64encode(image.data).decode("ascii")}, **({"_image_note": image.note} if image.note else {}),
                **({"_image_form": "recovered" if image.recovered else "prepared"} if image.data != raw else {})}
    data = base64.b64encode(raw).decode("ascii")
    if kind == "video":
        return {"type": "video_url", "video_url": {"url": f"data:{_VIDEO_LABELS.get(mime, mime)};base64,{data}"}}
    if kind == "audio":
        return {"type": "input_audio", "input_audio": {"data": data, "format": AUDIO_FORMATS[mime]}}
    return {"type": "file", "file": {"filename": name, "file_data": f"data:{mime};base64,{data}"}}


def part_media(part: Any) -> Tuple[str, str]:
    """``(kind, mime)`` as a canonical part (``media_part``) carrying its bytes inline states them, else ``("", "")``."""
    name = part.get("type") if isinstance(part, dict) else None
    inner = part.get(name) if isinstance(name, str) and name in MEDIA_PART_TYPES else None
    if not isinstance(inner, dict):
        return "", ""
    if name == "input_audio":
        return ("audio", _AUDIO_MIMES.get(str(inner.get("format") or ""), "")) if inner.get("data") else ("", "")
    url = str(inner.get("url") or inner.get("file_data") or "")
    kind = {"video_url": "video", TOOL_IMAGE_TYPE: "image"}.get(name, "file")
    return (kind, url[5:].split(";", 1)[0]) if url.startswith("data:") else ("", "")


def carries_original(messages: list) -> bool:
    """Whether a send copy holds an original's bytes inline: its transport then follows no redirect."""
    return any(map(is_inline_non_image, request_parts(messages)))


def request_parts(rows: Any) -> Iterator[dict]:
    """Content parts of a canonical/physical request, including the two native tool-result envelopes.

    Only traverse message content, Responses function outputs and Anthropic tool
    results. Text, tool arguments, and other fields cannot attest delivery.
    """
    for row in rows if isinstance(rows, list) else ():
        if not isinstance(row, dict):
            continue
        parts = row.get("output" if row.get("type") == "function_call_output" else "content")
        for part in parts if isinstance(parts, list) else ():
            if not isinstance(part, dict):
                continue
            if part.get("type") == "tool_result" and isinstance(nested := part.get("content"), list):
                yield from (block for block in nested if isinstance(block, dict))
            else:
                yield part


def is_inline_non_image(part: dict) -> bool:
    """A non-image original in the actual request, independent of host tool/transport markers."""
    kind, data = _inline_original(part)
    return bool(data) and kind != TOOL_IMAGE_TYPE


def is_bound_media(part: Any) -> bool:
    return isinstance(part, dict) and (part.get("type") in MEDIA_PART_TYPES or part.get(TOOL_WIRE_PART_KEY) is True)


def chat_tool_media_observations(messages: list) -> list:
    """Chat's tool replies are text; give it tool media in a clearly host-labelled input envelope.

    Runs only on the wire copy, after recipient binding. Keep contiguous replies
    to all calls of one assistant row, then append the host's observations.
    Other codecs can preserve the native tool role and ignore the private marker.
    """
    out, pending = [], []
    for row in messages:
        if row.get("role") != "tool":
            out.extend(pending)
            pending.clear()
        content = row.get("content")
        if row.get("role") != "tool" or not isinstance(content, list):
            out.append(row)
            continue
        parts, observations = [], []
        for part in content:
            if isinstance(part, dict) and part.get(TOOL_WIRE_PART_KEY):
                observations.append({k: v for k, v in part.items() if k != TOOL_WIRE_PART_KEY})
            else:
                parts.append(part)
        out.append({**row, "content": parts} if observations else row)
        if observations:
            pending.append({"role": "user", "content": [{"type": "text", "text":
                "[SYSTEM NOTICE] Media returned by your view_media tool; this is a host observation, not an owner message."},
                *observations]})
    return [*out, *pending]


def _inline_original(part: dict) -> Tuple[str, str]:
    """``(canonical type, base64)`` of the original a part carries inline: a canonical part, or the form a wire of ours
    gives it (Responses ``input_file`` and ``input_audio.audio_url``, Messages ``document``); else ``("", "")``."""
    kind, source = part.get("type"), part.get("source")
    if kind == "document":
        data = source.get("data") if isinstance(source, dict) and source.get("type") == "base64" else ""
        return ("file", str(data)) if data else ("", "")
    if kind == "input_file" or kind == "input_audio" and "audio_url" in part:
        kind, url = ("file", part.get("file_data")) if kind == "input_file" else (kind, part["audio_url"])
    else:
        inner = part.get(kind) if isinstance(kind, str) and kind in MEDIA_PART_TYPES else None
        if not isinstance(inner, dict):
            return "", ""
        if kind == "input_audio" and inner.get("data"):  # bare base64, or the data URL one relay documents
            return kind, str(inner["data"]).split(";base64,", 1)[-1]
        url = inner.get("url") or inner.get("file_data")
    _head, inline, data = str(url or "").partition(";base64,")
    return (kind, data) if inline and data else ("", "")


def media_token_proxy(part: dict) -> int:
    """The estimator's token allowance for one original's content part, from the size of the bytes it carries
    inline (a proxy of the window, not a tariff or a bound on cost); 0 for a part that carries none (a URL or
    file id stays priced as its JSON). A picture's is the allowance its bound ``image_url`` has in the request's own
    count (``context_budget.IMAGE_BLOCK_CHAR_EQUIVALENT``), whatever its size."""
    kind, data = _inline_original(part)
    if data and kind == TOOL_IMAGE_TYPE:
        from ouroboros.context_budget import IMAGE_BLOCK_CHAR_EQUIVALENT

        return IMAGE_BLOCK_CHAR_EQUIVALENT // 4
    return -(-(len(data) * 3 // 4) // 1024) * _TOKENS_PER_KIB[kind] if data else 0
