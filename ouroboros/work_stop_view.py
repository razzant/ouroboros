"""Closed public projections for stop and refusal records.

Durable stop/pause records carry internal recovery custody (``park_task``,
``checkpoint``, ``local_producers``, ``external_runs``, ``resume_point``,
``source_ref``, raw ``requests`` maps, etc.). Public consumers — system prompts
(``live_works``), roster tools (``live_roots``), and HTTP state projections
(``/api/state``) — name their own keys explicitly here instead of spreading
storage records or patching them with downstream blacklists.
"""
from __future__ import annotations

from typing import Any

# Policy, identity, timing, and human-attribution keys safe for every public surface.
STOP_VIEW_KEYS = frozenset({
    "scope", "cause", "release", "ui_code", "reason", "door",
    "door_replaceable", "replaces_door", "needs_source", "wait_for",
    "grant_state", "dispatch_unknown", "refusal_basis",
    "state", "status", "rail", "settlement", "auto_resume", "deadline",
    "fence_id", "pause_id", "pause_generation", "generation",
    "grant_id", "root_grant_id", "root_resume_generation", "request_id",
    "held_at", "paused_at", "requested_at", "returns_on",
    "detail", "reason_text",
})

# Keys read from saved_budget_pause when assembling a display task (omits park_task & heavy custody).
PAUSE_DISPLAY_KEYS = STOP_VIEW_KEYS | frozenset({"exact_continuation", "by", "actor", "text"})

REFUSAL_VIEW_KEYS = frozenset({
    "reason", "refusal_basis", "cause", "ui_code",
    "grant_state", "dispatch_unknown", "detail", "reason_text",
    "pause_id", "pause_generation", "fence_id",
    "grant_id", "root_grant_id", "root_resume_generation",
    "held_at", "paused_at", "requested_at", "scope", "door",
})

_AUTHOR_KEYS = ("actor", "task_id", "text", "at")
_PRESS_META_KEYS = ("fence_id", "generation")


def _normalize_by(raw_by: Any) -> dict | None:
    if not isinstance(raw_by, dict) or not str(raw_by.get("actor") or "").strip():
        return None
    out = {key: raw_by[key] for key in _AUTHOR_KEYS if key in raw_by}
    out["actor"] = str(out["actor"]).strip()
    if "text" in out:
        out["text"] = str(out["text"] or "").strip()
    if "at" in out:
        out["at"] = str(out["at"] or "")
    return out


def _author_for_view(raw: dict) -> dict | None:
    """Preserve explicit ``by`` (including ``task_id`` when recorded), or recover legacy mind attribution."""
    explicit = _normalize_by(raw.get("by"))
    if explicit is not None:
        return explicit
    from ouroboros.control_actor import pause_author

    legacy = pause_author(raw)
    return legacy if legacy.get("actor") else None


def _press_entry_view(req_id: str, entry: Any) -> dict | None:
    if not isinstance(entry, dict):
        return None
    out: dict[str, Any] = {"request_id": str(req_id)}
    by = _normalize_by(entry.get("by"))
    if by is None and entry.get("actor") == "mind":
        by = {"actor": "ouroboros", "text": str(entry.get("text") or entry.get("reason") or "").strip(),
              "at": str(entry.get("at") or "")}
    if by is not None:
        out["by"] = by
    for key in _PRESS_META_KEYS:
        if entry.get(key) not in (None, ""):
            out[key] = entry[key]
    return out


def _same_own_press(raw: dict, top_by: dict | None, req_id: str, press: dict) -> bool:
    """Collapse ONLY the proven exact repeat of the stop's own creating press under ``requests[request_id]``."""
    own_id = raw.get("request_id")
    if not (isinstance(own_id, str) and own_id and req_id == own_id and top_by):
        return False
    if raw.get("fence_id") in (None, "") or raw.get("generation") in (None, ""):
        return False
    return (press.get("by") == top_by
            and press.get("fence_id") == raw.get("fence_id")
            and press.get("generation") == raw.get("generation"))


def _other_presses(raw: dict, top_by: dict | None) -> list[dict]:
    """Preserve every distinct Pause press (with verbatim words and request_id), dropping raw map bloat."""
    requests = raw.get("requests")
    if isinstance(requests, dict):
        presses = []
        for req_id, entry in requests.items():
            view = _press_entry_view(str(req_id), entry)
            if view is not None and not _same_own_press(raw, top_by, str(req_id), view):
                presses.append(view)
        return presses
    # Idempotence: keep already-projected ``other_presses`` through re-projection.
    existing = raw.get("other_presses")
    if isinstance(existing, list):
        presses = []
        for item in existing:
            if isinstance(item, dict) and item.get("request_id"):
                view = _press_entry_view(str(item["request_id"]), item)
                if view is not None:
                    presses.append(view)
        return presses
    return []


def stop_view(record: Any) -> dict:
    """Closed, idempotent public projection of a stop record; recursively projects ``member_stop``."""
    if not isinstance(record, dict) or not record:
        return {}
    top_by = _author_for_view(record)
    out: dict[str, Any] = {}
    for key, value in record.items():
        if key == "by" and top_by is not None:
            out["by"] = top_by
        elif key in STOP_VIEW_KEYS:
            out[key] = value
    if top_by is not None and "by" not in out:
        out["by"] = top_by
    presses = _other_presses(record, top_by)
    if presses:
        out["other_presses"] = presses
    if isinstance(record.get("member_stop"), dict) and record["member_stop"]:
        nested = stop_view(record["member_stop"])
        if nested:
            out["member_stop"] = nested
    return out


def refusal_view(record: Any) -> dict:
    """Closed, idempotent public projection of a continuation/resume refusal record."""
    if not isinstance(record, dict) or not record:
        return {}
    return {key: value for key, value in record.items() if key in REFUSAL_VIEW_KEYS}


def pause_by_text(fence: Any) -> str:
    """Format who declared the current Pause plus any distinct additional press words on the same fence generation."""
    from ouroboros.control_actor import pause_author

    author = pause_author(fence)
    head = "Ouroboros" if author["actor"] == "ouroboros" else author["actor"]
    parts = [f"{head}: {author['text']}" if head and author["text"] else head] if head else []
    cur_fence = fence.get("fence_id") if isinstance(fence, dict) else None
    cur_gen = fence.get("generation") if isinstance(fence, dict) else None
    for press in (fence.get("other_presses") if isinstance(fence, dict) else None) or ():
        if not isinstance(press, dict):
            continue
        if cur_fence not in (None, "") and press.get("fence_id") not in (None, "", cur_fence):
            continue
        if cur_gen not in (None, "") and press.get("generation") not in (None, "", cur_gen):
            continue
        extra = pause_author(press)
        if extra.get("actor"):
            ehead = "Ouroboros" if extra["actor"] == "ouroboros" else extra["actor"]
            label = f"{ehead}: {extra['text']}" if extra.get("text") else ehead
            if label not in parts:
                parts.append(label)
    return "; ".join(parts)
