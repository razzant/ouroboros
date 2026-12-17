"""Strict reading of the old dialogue writer's frozen cursor, memory/dialogue_meta.json.

The writer is gone; its cursor and the knowledge nominations it never published
stay in that file. ``chronicle_import`` reads them once: every pending
nomination becomes a global mark the mind releases, and an unreadable cursor
becomes a ``cursor_gap``. A malformed obligation list is refused, never read
as empty, so no nomination silently disappears.
"""
from __future__ import annotations

import json
from typing import Any


KEY = "pending_knowledge_nominations"


class DialogueMetaUnreadable(ValueError):
    """Existing cursor or nomination obligations cannot be safely interpreted."""


MISSING_CURSOR = "the old cursor file is missing while legacy blocks exist"


def missing_cursor(meta: dict[str, Any], *, has_blocks: bool) -> bool:
    """The legacy writer could publish its first blocks before committing their cursor."""
    return not meta and has_blocks


def parse_meta(raw: bytes) -> dict[str, Any]:
    """The cursor's bytes as an object; unreadable bytes are never an empty cursor.

    This file holds the only index of the pending nominations; a permissive JSON
    read would report them as absent. Reject duplicate keys as well: the second
    copy of an obligation field cannot silently replace the first.
    """
    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate dialogue meta key: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(raw, object_pairs_hook=unique_pairs)
    except (UnicodeError, ValueError) as exc:
        raise DialogueMetaUnreadable(f"Dialogue meta unreadable: {type(exc).__name__}: {exc}") from exc
    if not isinstance(value, dict):
        raise DialogueMetaUnreadable("Dialogue meta must be a JSON object")
    _pending(value)  # Corrupt obligations are refused, never read as none.
    offset = value.get("last_consolidated_offset", 0)
    if type(offset) is not int or offset < 0:
        raise DialogueMetaUnreadable("legacy cursor offset is invalid")
    signature = value.get("chat_log_signature", {})
    if not isinstance(signature, dict) or not isinstance(signature.get("first_line_sha256", ""), str):
        raise DialogueMetaUnreadable("legacy cursor generation is invalid")
    return value


def _pending(meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = meta.get(KEY, [])
    if not isinstance(rows, list) or any(not isinstance(row, dict) or not isinstance(row.get("id"), str)
                                          for row in rows):
        raise DialogueMetaUnreadable("Unreadable nomination obligations; refusing to replace their bytes")
    if len({row["id"] for row in rows}) != len(rows):
        raise DialogueMetaUnreadable("Duplicate nomination obligation IDs")
    return {row["id"]: row for row in rows}

