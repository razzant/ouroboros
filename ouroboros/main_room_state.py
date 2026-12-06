"""Live, read-only Main-room state facts for non-Main foci deciding whether to speak in Main.

One O(1) segment for the uncached round facts row (``loop_messages.append_context_facts``,
exact ``subscription_census.quota_part`` pattern): bare dated facts with honest provenance,
zero thresholds/timers/advice (BIBLE P5), zero KV-cache impact on cached blocks A'/D/B
(CHECKLISTS #24). Missing or unreadable sources fail closed as ``unknown``/``untracked``/
``stale_non_web_activity``, never as a fake ``0``.
"""
from __future__ import annotations

import datetime as _dt
import logging
import pathlib
from collections.abc import Mapping
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

log = logging.getLogger(__name__)

_PREFIX = "main_room (partial facts, not proof): "


def _parse_iso_utc(raw: str) -> Optional[_dt.datetime]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = _dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt.astimezone(_dt.timezone.utc)


def _mtime_utc(path: pathlib.Path) -> Optional[_dt.datetime]:
    try:
        return _dt.datetime.fromtimestamp(path.stat().st_mtime, tz=_dt.timezone.utc)
    except OSError:
        return None


def _project_and_place_chats(root: pathlib.Path) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    from ouroboros.place_arrivals import place_room_chats
    from ouroboros.projects_registry import list_reserved_projects

    project_chats = frozenset(int(p["chat_id"]) for p in list_reserved_projects(root) if p.get("chat_id") is not None)
    placed = frozenset(int(c) for c in place_room_chats(root))
    return project_chats, placed


def _is_canonical_main_chat(chat: Any, project_chats: FrozenSet[int], placed: FrozenSet[int]) -> bool:
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID, WEB_UI_CHAT_ID, is_a2a_chat_id

    if not isinstance(chat, int) or isinstance(chat, bool):
        return False
    if chat == WEB_UI_CHAT_ID:
        return True
    return chat != HIDDEN_CHAT_ID and not is_a2a_chat_id(chat) and chat not in project_chats and chat not in placed


def _last_human_in_main(root: pathlib.Path, project_chats: FrozenSet[int], placed: FrozenSet[int]) -> Tuple[str, str]:
    """``(iso_ts_or_marker, channel)`` for the newest owner inbound row across canonical Main:
    Web UI ``chat_id=1`` and any non-Project, non-Place, non-A2A, non-hidden owner transport chat
    (e.g. Telegram DM) that projects into Main (``history_paging.py``)."""
    from ouroboros import dialogue_store as ds
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID

    try:
        candidates = [WEB_UI_CHAT_ID]
        for room in ds.rooms(root):
            chat = room.get("chat_id")
            if chat != WEB_UI_CHAT_ID and _is_canonical_main_chat(chat, project_chats, placed):
                candidates.append(chat)
        newest: Optional[Tuple[int, str, str]] = None
        for chat in candidates:
            entry = ds.last_inbound(root, chat)
            if entry is None:
                continue
            body = entry.row if hasattr(entry, "row") else entry
            ts = str((body or {}).get("ts") or "").strip()
            seq = int(getattr(entry, "seq", None) if hasattr(entry, "seq") else (body or {}).get("seq") or 0)
            channel = "web" if chat == WEB_UI_CHAT_ID else "non_web"
            if newest is None or seq > newest[0]:
                newest = (seq, ts, channel)
        if newest is None:
            return "none", "none"
        return (newest[1] or "unknown"), newest[2]
    except Exception:
        log.debug("Main last_human read failed", exc_info=True)
        return "unknown", "unknown"


def _web_unread(root: pathlib.Path, last_human_ts: str, last_human_channel: str) -> str:
    """Web-SPA unread count over ``main_seen_revision`` minus ``read_ahead_revisions['1']``.

    Reports ``untracked`` when Web UI never recorded a read cursor, ``stale_non_web_activity``
    when the owner spoke via a non-SPA channel (e.g. Telegram DM) after the cursor file's last
    update while unread > 0, and ``unknown`` when the revision or preferences cannot be read.
    """
    from ouroboros.gateway.ui_preferences import _stored_preferences, main_room_revision, read_ahead_spans

    try:
        prefs_path = root / "state" / "ui_preferences.json"
        prefs = _stored_preferences(prefs_path) if prefs_path.exists() else {}
        seen = prefs.get("main_seen_revision")
        if seen is None:
            return "untracked"
        current = main_room_revision(root)
        if current is None:
            return "unknown"
        seen_int = max(0, int(seen))
        raw = max(0, int(current) - seen_int)
        if raw == 0:
            return "0"
        ahead = 0
        for lo, hi in read_ahead_spans(root, 1):
            clipped_lo = max(int(lo), seen_int + 1)
            clipped_hi = min(int(hi), int(current))
            if clipped_lo <= clipped_hi:
                ahead += clipped_hi - clipped_lo + 1
        unread = max(0, raw - ahead)
        if unread > 0 and last_human_channel == "non_web":
            human_dt = _parse_iso_utc(last_human_ts)
            prefs_dt = _mtime_utc(prefs_path)
            if human_dt is not None and prefs_dt is not None and human_dt > prefs_dt:
                return "stale_non_web_activity"
        return str(unread)
    except Exception:
        log.debug("Main web_unread read failed", exc_info=True)
        return "unknown"


def _open_main_questions(root: pathlib.Path, project_chats: FrozenSet[int], placed: FrozenSet[int]) -> str:
    """Count open owner questions currently addressed to canonical Main (Web or Telegram DM)."""
    from ouroboros.obligations import members
    from ouroboros.owner_quiz import quiz_needs_retention
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.task_results import load_task_result

    try:
        candidates = members(root, "owner_questions")
        if not candidates:
            return "0"
        resolver = RoomResolver(root, strict=True)
        count = 0
        for task_id in candidates:
            result = load_task_result(root, task_id, strict=True)
            if not isinstance(result, dict):
                return "unknown"
            quizzes = result.get("owner_quiz") or {}
            if not isinstance(quizzes, dict):
                continue
            bound_chat = resolver(task_id, result.get("parent_task_id"), result.get("root_task_id"))
            for block in quizzes.values():
                if not isinstance(block, dict) or not quiz_needs_retention(block):
                    continue
                pub = block.get("publication_chat_id")
                if bound_chat is None and (pub is None or _is_canonical_main_chat(pub, project_chats, placed)):
                    count += 1
        return str(count)
    except Exception:
        log.debug("Main open_questions read failed", exc_info=True)
        return "unknown"


def _active_main_works(root: pathlib.Path, project_chats: FrozenSet[int], placed: FrozenSet[int]) -> str:
    """Count running root works currently in canonical Main (unbound, non-Place, non-hidden, non-A2A)."""
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.task_store import task_facts

    try:
        running = task_facts(root, where="status=?", params=("running",))
        if not running:
            return "0"
        resolver = RoomResolver(root, strict=True)
        count = 0
        for task_id, facts in running.items():
            if facts.get("parent_task_id") or facts.get("project_id"):
                continue
            if resolver(task_id, None, facts.get("root_task_id")) is not None:
                continue
            chat = facts.get("chat_id")
            if chat is None or _is_canonical_main_chat(chat, project_chats, placed):
                count += 1
        return str(count)
    except Exception:
        log.debug("Main active_works read failed", exc_info=True)
        return "unknown"


def main_room_snapshot(drive_root: Any) -> Dict[str, str]:
    """Return the 4 bare facts of Main as strings (never raises; fail-closed on gaps)."""
    root = pathlib.Path(drive_root)
    try:
        project_chats, placed = _project_and_place_chats(root)
    except Exception:
        log.debug("Main room topology read failed", exc_info=True)
        return {"web_unread": "unknown", "last_human": "unknown", "open_questions": "unknown", "active_works": "unknown"}
    last_human, channel = _last_human_in_main(root, project_chats, placed)
    return {
        "web_unread": _web_unread(root, last_human, channel),
        "last_human": last_human,
        "open_questions": _open_main_questions(root, project_chats, placed),
        "active_works": _active_main_works(root, project_chats, placed),
    }


def _should_receive_main_facts(ctx: Any, root: Optional[pathlib.Path] = None) -> bool:
    """True for root foci that decide whether to interrupt Main: Project roots, Presence roots,
    and autonomous/scheduled roots in Main (own-clock wakes, schedules). Excludes direct owner
    Main dialogue turns (both Web and Telegram DM), hidden/A2A roots, and delegated children/nannies."""
    from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES
    from ouroboros.consciousness_authority import is_consciousness_origin, is_own_work
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID, WEB_UI_CHAT_ID, is_a2a_chat_id, is_project_chat_id
    from ouroboros.memory_view import view_role

    tool_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    if tool_ctx is None:
        return False
    metadata = getattr(tool_ctx, "task_metadata", None)
    metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
    if metadata.get("parent_task_id") or str(metadata.get("delegation_role") or "").lower() == "subagent":
        return False
    contract = getattr(tool_ctx, "task_contract", None)
    role = view_role({"metadata": metadata, "task_contract": dict(contract) if isinstance(contract, Mapping) else {}})
    if role in DELEGATED_FOCUS_ROLES:
        return False
    chat_id = getattr(tool_ctx, "current_chat_id", None)
    if isinstance(chat_id, int) and not isinstance(chat_id, bool) and (chat_id == HIDDEN_CHAT_ID or is_a2a_chat_id(chat_id)):
        return False
    if role == "presence" or metadata.get("presence_event_identity") or metadata.get("focus"):
        return True
    if metadata.get("project_id") or getattr(tool_ctx, "project_id", None):
        return True
    if isinstance(chat_id, int) and not isinstance(chat_id, bool) and chat_id != WEB_UI_CHAT_ID:
        if root is not None and is_project_chat_id(chat_id):
            from ouroboros.projects_registry import reserved_project_for_chat

            if reserved_project_for_chat(root, chat_id):
                return True
    return bool(is_consciousness_origin(metadata) or is_own_work(metadata) or metadata.get("schedule_occurrence"))


def _latest_in_view(messages: List[Any]) -> Optional[str]:
    """Newest intact ``main_room`` segment currently visible in the transcript."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, host_row_intact
    from ouroboros.context_view_facts import CONTEXT_FACTS_NAME

    for row in reversed(messages):
        if not isinstance(row, dict) or row.get(HOST_CONTEXT_KIND_KEY) != CONTEXT_FACTS_NAME:
            continue
        content = row.get("content")
        if isinstance(content, str) and _PREFIX in content and host_row_intact(row):
            for segment in content.split(" | "):
                if segment.startswith(_PREFIX):
                    return segment.split("\n", 1)[0]
    return None


def main_room_part(ctx: Any) -> Tuple[Optional[str], str]:
    """``(part, signature)`` for ``loop_messages.append_context_facts`` (change-only)."""
    try:
        tool_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
        metadata = getattr(tool_ctx, "task_metadata", None) or {}
        raw_root = (metadata.get("budget_drive_root") or getattr(tool_ctx, "budget_drive_root", None)
                    or getattr(tool_ctx, "drive_root", None) or getattr(ctx, "drive_root", None))
        root = pathlib.Path(raw_root) if raw_root else None
        if not _should_receive_main_facts(ctx, root=root):
            return None, ""
        if root is None:
            return None, ""
        snap = main_room_snapshot(root)
        text = (f"{_PREFIX}web_unread={snap['web_unread']}, last_human={snap['last_human']}, "
                f"open_questions={snap['open_questions']}, active_works={snap['active_works']}")
        latest = _latest_in_view(getattr(ctx, "messages", None) or [])
        return (text if latest != text else None), text
    except Exception:
        log.debug("Main room state part unavailable for facts row", exc_info=True)
        return None, ""
