"""Shapes the one dated line the mind writes about what a work is doing, at most 280 characters.

Focus is one authored line with its date and author, not a second transcript or an authority channel.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Optional

from ouroboros.utils import utc_now_iso

_MAX_TEXT = 280


def normalize_focus(text: Any, source_ref: Any = None, *, task_id: str = "", authored_at: str = "",
                    source_handle: Any = None) -> Dict[str, Any]:
    """One focus row. ``source_ref`` (the reader its author cited) and ``source_handle`` (the answer retained beside
    it) stand only in rows an earlier version wrote: they are kept as stored, and nothing writes new ones. A handle
    without the two facts its readers name is dropped; the dated line stays."""
    body = str(text or "").strip()
    if not body:
        raise ValueError("focus text is required")
    if len(body) > _MAX_TEXT:
        raise ValueError(f"text has {len(body)} characters, {len(body) - _MAX_TEXT} more than the {_MAX_TEXT} of a focus")
    row = {
        "text": body,
        "authored_at": str(authored_at or utc_now_iso()),
        "author_task_id": str(task_id or ""),
    }
    if isinstance(source_ref, Mapping):
        row["source_ref"] = dict(source_ref)
    if isinstance(source_handle, Mapping) and {"sha256", "size"} <= source_handle.keys():
        row["source_handle"] = dict(source_handle)
    return row


def compact_focus(value: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(value, Mapping):
        return None
    authored_at = str(value.get("authored_at") or "").strip()
    if not authored_at:
        return None
    try:
        return normalize_focus(
            value.get("text"), value.get("source_ref"),
            task_id=str(value.get("author_task_id") or ""),
            authored_at=authored_at,
            source_handle=value.get("source_handle"),
        )
    except ValueError:
        return None


def focus_fingerprint(value: Any) -> str:
    compact = compact_focus(value)
    if compact is None:
        return ""
    return json.dumps(compact, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


__all__ = ["compact_focus", "focus_fingerprint", "normalize_focus"]
