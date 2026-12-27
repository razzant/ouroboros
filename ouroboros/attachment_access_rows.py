"""The row an answer carries about each file the owner attached (``progress_meta.attachment_access``) and the words
every surface says for it: the terminal, Telegram and the browser (``web/modules/chat_attachment_receipts.js``
ACCESS_PHRASES, the same English). The browser shows gaps and discloses full deliveries; when requested, text
surfaces say every file's line.

``ouroboros/attachment_access.py`` makes the rows from an answer's send facts; the record keeps what ``stored``
keeps (``supervisor/message_ingress``, history replays it verbatim). Pure: it imports no other part of Ouroboros.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional

FIELD = "attachment_access"
ACCESS = ("original", "read", "sample", "path", "omitted", "unknown")
KINDS = ("image", "video", "audio", "pdf", "file")
DELIVERED = frozenset({"original", "read", "sample"})
NAME_CHARS, BY_CHARS = 120, 80
_PAGES = re.compile(r"[0-9]{1,9}(-[0-9]{1,9})?(,[0-9]{1,9}(-[0-9]{1,9})?)*")
_MODEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:/+@\[\] -]*")
MAX_PARTS, PAGE_CHARS = 16, 256  # pieces or frame times, and characters of page numbers, a record names before counting

# English source of every owner line (``web/modules/chat_attachment_receipts.js`` ACCESS_PHRASES, Telegram's "access" table).
PHRASES = {
    "line": "{name}: {state}",
    "same_name": "{name} (#{number})",
    "message_name": "{name} (message {message}, #{number})",
    "path": "not opened; only its path reached the model",
    "path_because": "not opened ({reason}); only its path reached the model",
    "omitted": "not shown to the model",
    "omitted_because": "not shown to the model ({reason})",
    "read": "partly read",
    "read_part": "partly read ({part})",
    "sample": "partly seen",
    "sample_part": "partly seen ({part})",
    "sample_because": "partly seen ({reason})",
    "separate_model": "a separate model",
    "other": "seen by {by}, not by the model that answered",
    "other_part": "partly seen by {by} ({part}), not by the model that answered",
    "other_because": "seen by {by}, not by the model that answered ({reason})",
    "earlier": "seen in an earlier request, not in the one that answered",
    "earlier_because": "seen in an earlier request, not in the one that answered ({reason})",
    "unknown": "delivery not confirmed",
    "unknown_because": "delivery not confirmed ({reason})",
    "unknown_earlier": "received earlier by {by}; delivery for this reply is unconfirmed",
    "unknown_earlier_part": "seen earlier by {by} ({part}); delivery for this reply is unconfirmed",
    "original": "original received",
    "original_by": "original received by {by}",
    "whole_read": "read in full",
    "whole_read_by": "read in full by {by}",
    "delivered_details": "Files received in full ({count})",
    "next": "{state}. {step}",
    "next_check": "Ask what the model could access before relying on this answer.",
    "next_video": "Ask about a shorter clip or a specific moment.",
    "next_audio": "Try a shorter recording or attach a transcript.",
    "next_pdf": "Try attaching only the pages you need.",
    "next_image": "Try one smaller image in a new message.",
    "next_file": "Ask the model to open the file or paste the relevant part.",
    "next_model": "Choose a model that accepts this file, then attach it again.",
    "next_audio_format": "Save it as a 16-bit WAV or an MP3, then attach it again.",
    "next_media_sharing": "Turn on Media sharing for this connection, then attach it again.",
    "next_new_message": "Attach it again in a new message, with a model chosen in the chat.",
    "next_images_off": "Turn on images in Settings before sending it again.",
    "pages": "pages {pages} of {of}",
    "pages_only": "pages {pages}",
    "page": "page {pages} of {of}",
    "page_only": "page {pages}",
    "frames": "{frames} frames",
    "frame": "1 frame",
    "frame_times": "frames at {times}",
    "frame_time": "frame at {times}",
    "time_unknown": "some frame times unconfirmed",
    "frames_untimed": "{frames} frames at unknown times",
    "frame_untimed": "1 frame at an unknown time",
    "more": "and {count} more",
    "frames_sound": "{frames} frames with sound",
    "sound_only": "sound only",
    "picture_sound": "picture and sound",
    "picture_only": "picture without sound",
    "span": "{start}–{end}",
    "percent": "about {percent}%",
    "why_images_off": "images are turned off in Settings",
    "why_transport_marker": "this connection carries no pictures",
    "why_refusal_marker": "the provider refused this picture",
    "why_caption": "a description in words replaced it",
    "why_caption_failed": "no description could be made",
    "why_caption_unavailable": "no description could be made",
    "why_earlier_delivery": "the file reached an earlier request",
    "why_media_refused": "the provider did not accept the original",
    "why_no_media_form": "the connection does not carry this file type",
    "why_recipient_changed": "the answering connection differs from the one chosen for this file",
    "why_recipient_missing": "no connection was confirmed for this file when it was sent",
    "why_encoding_unsupported": "the model does not take this file's encoding",
    "why_preparation_failed": "it could not be prepared for this model",
    "why_image_count_limit": "only the first {limit} pictures of a message are shown",
    "why_image_byte_limit": "over the {limit} MB a picture may have",
    "why_image_prepared": "a converted or resized image reached the model",
    "why_image_recovered": "a partially recovered image reached the model",
    "why_over_request_limit": "over the {limit} MB one request carries",
    "why_unreadable": "its saved copy could not be read",
    "why_request_too_large": "the request was too large with it",
    "why_remote_media_unconfirmed": "the remote connection did not confirm it may receive files",
}
REASONS = frozenset(key[4:] for key in PHRASES if key.startswith("why_"))


def clean_name(value: Any, limit: int = NAME_CHARS) -> str:
    text = "".join(ch if ch.isprintable() else " " for ch in str(value or "")).strip()
    return text[:limit - 1] + "…" if len(text) > limit else text


def shown_name(value: Any) -> str:
    """A file as every surface names it, without the folders its label may hold."""
    return clean_name(str(value or "").replace("\\", "/").rsplit("/", 1)[-1])


def model_label(value: Any) -> str:
    """A public model id, never a connection selector, URL, path, or an opaque digest."""
    label = str(value or "").strip()
    if (not _MODEL.fullmatch(label) or "::" in label or "://" in label or "@" in label
            or label.count("/") > 1 or re.fullmatch(r"[0-9a-fA-F]{32,64}", label)):
        return ""
    return clean_name(label, BY_CHARS)


def _seconds(raw: Any) -> bool:
    return type(raw) in (int, float) and 0 <= raw < 10 ** 9


def part_of(raw: Any, *, combined: bool = True) -> Dict[str, Any]:
    """A typed coverage mapping (pages; a time span with frames, picture or sound; percent), else none. It is whole:
    pieces can still be added up, and only then does ``bounded`` choose what a record names."""
    if not isinstance(raw, Mapping):
        return {}
    part: Dict[str, Any] = {}
    if isinstance(pages := raw.get("pages"), str) and _PAGES.fullmatch(pages):
        part["pages"] = pages
        if type(total := raw.get("of")) is int and total > 0:
            part["of"] = total
    span = [raw.get(key) for key in ("from_sec", "to_sec")]
    if all(map(_seconds, span)) and span[0] <= span[1]:
        part.update(from_sec=round(float(span[0]), 6), to_sec=round(float(span[1]), 6))
    if isinstance(times := raw.get("times_sec"), (list, tuple)):
        known = sorted({round(float(at), 6) for at in times if _seconds(at)})
        if known:
            part["times_sec"] = known
    for key in ("frames", "more"):
        if type(count := raw.get(key)) is int and count > 0:
            part[key] = count
    for key in ("picture", "sound"):
        if type(raw.get(key)) is bool:
            part[key] = raw[key]
    if type(percent := raw.get("percent")) is int and 0 <= percent <= 100:
        part["percent"] = percent
    if combined and isinstance(pieces := raw.get("pieces"), list):
        kept = [item for row in pieces if (item := part_of(row, combined=False))]
        if kept:
            part["pieces"] = kept
    return part


def bounded(part: Dict[str, Any]) -> Dict[str, Any]:
    """What a record names of a whole part: its first page numbers, times and pieces; the rest is counted in ``more``.
    ``frames`` above the named times stay the ones whose time is unknown."""
    more = part.get("more", 0)
    if len(pages := part.get("pages", "")) > PAGE_CHARS:
        part["pages"] = pages[:PAGE_CHARS + 1].rpartition(",")[0]  # never half a number
        for group in pages[len(part["pages"]) + 1:].split(","):
            first, _, last = group.partition("-")
            more += int(last or first) - int(first) + 1
    if len(times := part.get("times_sec", ())) > MAX_PARTS:
        more += len(times) - MAX_PARTS
        part.update(times_sec=times[:MAX_PARTS], frames=MAX_PARTS + max(0, part.get("frames", 0) - len(times)))
    if pieces := part.get("pieces"):
        part["pieces"] = [bounded(piece) for piece in pieces[:MAX_PARTS]]
        more += len(pieces[MAX_PARTS:])
    if more > 0:
        part["more"] = more
    return part


def stored(value: Any) -> Optional[List[Dict[str, Any]]]:
    """The rows a record may keep and a surface may show; anything else is dropped (``message_ingress``, history)."""
    if not isinstance(value, list):
        return None
    rows = []
    for raw in value:
        if not isinstance(raw, Mapping) or raw.get("access") not in ACCESS or type(raw.get("n")) is not int:
            continue
        if not (name := shown_name(raw.get("name"))) or raw["n"] <= 0:
            continue
        kind = raw.get("kind") if raw.get("kind") in KINDS else "file"
        row: Dict[str, Any] = {"n": raw["n"], "name": name, "kind": kind, "access": raw["access"]}
        if type(message := raw.get("m")) is int and message > 0:
            row["m"] = message
        if by := model_label(raw.get("by")):
            row["by"] = by
        for key in ("whole", "other", "later", "same_name"):
            if raw.get(key) is True:
                row[key] = True
        if row.get("other") and row["access"] not in DELIVERED:
            row.pop("other")
        if row.get("later") and row["access"] != "original":
            row.pop("later")
        if part := bounded(part_of(raw.get("part"))):
            row["part"] = part
        if isinstance(why := raw.get("why"), str) and why in REASONS and (
                row["access"] != "original" or row.get("later")):
            row["why"] = why
        if type(limit := raw.get("limit")) is int and 0 < limit < 10 ** 6:
            row["limit"] = limit
        rows.append(row)
    return rows or None


def quiet(row: Mapping[str, Any]) -> bool:
    """A whole delivery for the browser's disclosure and optional CLI/Telegram lines."""
    whole = row.get("access") == "original" or row.get("access") == "read" and row.get("whole") is True
    return whole and not row.get("other") and not row.get("later")


def _clock(seconds: Any) -> str:
    whole, fraction = divmod(math.floor(float(seconds) * 100 + 0.5), 100)
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    text = f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"
    return f"{text}.{fraction:02d}".rstrip("0") if fraction else text


def _part_text(part: Mapping[str, Any], say) -> str:
    more = part.get("more", 0)
    if pieces := part.get("pieces"):
        texts = [_part_text(item, say) for item in pieces]
        return "; ".join(filter(None, [*texts, say("more", count=more) if more else ""]))
    bits = []
    if part.get("pages"):
        pages = str(part["pages"]).replace(",", ", ").replace("-", "–")
        word = "page" if pages.isdigit() else "pages"
        bits.append(say(word, pages=pages, of=part["of"]) if part.get("of") else say(f"{word}_only", pages=pages))
    frames, picture, sound = part.get("frames"), part.get("picture"), part.get("sound")
    if times := part.get("times_sec"):
        bits.append(say("frame_time" if len(times) == 1 else "frame_times", times=", ".join(map(_clock, times))))
        if frames and frames > len(times):
            bits.append(say("time_unknown"))
    elif frames and not sound and "from_sec" not in part:
        bits.append(say("frame_untimed") if frames == 1 else say("frames_untimed", frames=frames))
    elif frames:
        bits.append(say("frames_sound", frames=frames) if sound else say("frame" if frames == 1 else "frames", frames=frames))
    elif sound and not picture:
        bits.append(say("sound_only"))
    elif picture:
        bits.append(say("picture_sound") if sound else say("picture_only"))
    if "from_sec" in part and "to_sec" in part:
        bits.append(say("span", start=_clock(part["from_sec"]), end=_clock(part["to_sec"])))
    if "percent" in part:
        bits.append(say("percent", percent=part["percent"]))
    if more:
        bits.append(say("more", count=more))
    return ", ".join(bits)


def _english(key: str, **values: Any) -> str:
    return PHRASES[key].format(**values)


def line(row: Mapping[str, Any], say=None, name=None, *, next_step: bool = True, said: Optional[set] = None) -> str:
    """One owner line for a stored row. ``say(key, **values)`` localizes ``PHRASES`` (English when absent);
    ``name(text)`` marks up the file's name for its surface; ``said`` keeps the advice earlier lines already gave."""
    say, said = say or _english, set() if said is None else said
    part, why, access = _part_text(row.get("part") or {}, say), row.get("why"), row.get("access")
    reason = say(f"why_{why}", limit=row.get("limit", "")) if why in REASONS else ""
    if quiet(row):
        key = "original" if access == "original" else "whole_read"
        state = say(f"{key}_by", by=row["by"]) if row.get("by") else say(key)
    elif row.get("other") and access in DELIVERED:
        by = row.get("by") or say("separate_model")
        state = (say("other_part", by=by, part=part) if part
                 else say("other_because", by=by, reason=reason) if reason else say("other", by=by))
    elif row.get("later") and access == "original":
        state = say("earlier_because", reason=reason) if reason else say("earlier")
    elif access in ("read", "sample"):
        state = (say(f"{access}_part", part=part) if part else say("sample_because", reason=reason)
                 if access == "sample" and reason else say(access))
    elif access in ("path", "omitted"):
        state = say(f"{access}_because", reason=reason) if reason else say(access)
    else:
        state = (say("unknown_earlier_part", by=row["by"], part=part) if why == "earlier_delivery" and row.get("by") and part
                 else say("unknown_earlier", by=row["by"]) if why == "earlier_delivery" and row.get("by")
                 else say("unknown_because", reason=reason) if reason else say("unknown"))
    if next_step and not quiet(row):
        seen_whole = row.get("other") and (access == "original" or row.get("whole"))
        key = ("next_images_off" if why == "images_off" else "next_new_message" if why == "recipient_missing" else
               "next_media_sharing" if why == "remote_media_unconfirmed" else
               "next_audio_format" if why == "encoding_unsupported" and row["kind"] == "audio" else
               "next_model" if why in {"transport_marker", "no_media_form", "recipient_changed", "encoding_unsupported"}
               else "next_check" if why in {"earlier_delivery", "image_prepared", "image_recovered"}
               or access == "unknown" and not reason else
               "" if seen_whole or why in {"caption", "caption_failed", "caption_unavailable"} else f"next_{row['kind']}")
        if key and key not in said:
            said.add(key)
            state = say("next", state=state, step=say(key))
    label = name(str(row.get("name"))) if name else str(row.get("name"))
    if row.get("same_name"):
        label = (say("message_name", name=label, message=row["m"], number=row.get("n")) if row.get("m")
                 else say("same_name", name=label, number=row.get("n")))
    return say("line", name=label, state=state)


def lines(value: Any, say=None, name=None, *, include_whole: bool = False, next_step: bool = True) -> List[str]:
    """Owner lines (CLI and Telegram) in recorded order; advice several files share is said once, with the first."""
    said: set = set()
    return [line(row, say, name, next_step=next_step, said=said)
            for row in stored(value) or () if include_whole or not quiet(row)]
