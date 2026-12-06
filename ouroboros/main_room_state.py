"""Live, read-only Main-room state facts for non-Main foci deciding whether to speak in Main.

One O(1) segment for the uncached round facts row (``loop_messages.append_context_facts``,
exact ``subscription_census.quota_part`` pattern): bare dated facts with honest provenance,
zero thresholds/timers/advice (BIBLE P5), zero KV-cache impact on cached blocks A'/D/B
(CHECKLISTS #24). Missing or unreadable sources fail closed as ``unknown``/``untracked``/
``stale_non_web_activity``, never as a fake ``0``.
"""
from __future__ import annotations

import logging
import pathlib
from collections.abc import Mapping
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

log = logging.getLogger(__name__)

_PREFIX = "main_room (partial facts, not proof): "
_INBOUND_SKIP_CAP = 64


def _project_and_place_chats(root: pathlib.Path) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    from ouroboros.place_arrivals import place_room_chats
    from ouroboros.projects_registry import list_reserved_projects

    project_chats = frozenset(int(p["chat_id"]) for p in list_reserved_projects(root) if p.get("chat_id") is not None)
    placed = frozenset(int(c) for c in place_room_chats(root))
    return project_chats, placed


def _is_canonical_main_chat(chat: Any, project_chats: FrozenSet[int], placed: FrozenSet[int]) -> bool:
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.dialogue_store import OWNER_ROOMS

    if not isinstance(chat, int) or isinstance(chat, bool):
        return False
    if chat == WEB_UI_CHAT_ID:
        return True
    return OWNER_ROOMS[0] <= chat <= OWNER_ROOMS[1] and chat not in project_chats and chat not in placed


def _main_revision_of_row(body: Any) -> Optional[int]:
    if not isinstance(body, Mapping):
        return None
    revs = body.get("room_revisions")
    if isinstance(revs, Mapping):
        raw = revs.get("1")
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
    return None


def _is_main_owner_row(root: pathlib.Path, chat: Any, body: Any, project_chats: FrozenSet[int], resolver: Any) -> bool:
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.dialogue_store import OWNER_ROOMS
    from ouroboros.owner_words import owner_row
    from ouroboros.room_membership import row_rooms

    if not isinstance(chat, int) or isinstance(chat, bool) or not (OWNER_ROOMS[0] <= chat <= OWNER_ROOMS[1]):
        return False
    if not isinstance(body, Mapping) or row_provenance(body) == "place":
        return False
    if not owner_row(body, root, accounts={}):
        return False
    return WEB_UI_CHAT_ID in row_rooms(chat, body, project_chats, resolver)


def _last_human_in_main(
    root: pathlib.Path, project_chats: FrozenSet[int], placed: FrozenSet[int], resolver: Any,
) -> Tuple[str, str, int, Optional[int]]:
    """``(iso_ts_or_marker, channel, seq, main_rev)`` for the newest owner inbound row across canonical Main:
    Web UI ``chat_id=1`` and any owner transport chat (e.g. Telegram DM, including one colliding with a Project
    chat id) that belongs to Main under ``room_membership.row_rooms`` and ``owner_words.owner_row``."""
    from ouroboros import dialogue_store as ds
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.dialogue_store import OWNER_ROOMS

    try:
        candidates = [WEB_UI_CHAT_ID]
        for room in ds.rooms(root):
            chat = room.get("chat_id")
            if chat != WEB_UI_CHAT_ID and _is_canonical_main_chat(chat, project_chats, placed):
                candidates.append(chat)
        newest: Optional[Tuple[int, str, str, Optional[int]]] = None

        def _consider(seq: int, chat: int, body: Any) -> None:
            nonlocal newest
            if not _is_main_owner_row(root, chat, body, project_chats, resolver):
                return
            ts = str((body or {}).get("ts") or "").strip()
            channel = "web" if chat == WEB_UI_CHAT_ID else "non_web"
            rev1 = _main_revision_of_row(body)
            if newest is None or seq > newest[0]:
                newest = (seq, ts, channel, rev1)

        for chat in candidates:
            cursor: Optional[int] = None
            for _ in range(_INBOUND_SKIP_CAP):
                entry = ds.last_inbound(root, chat, before=cursor)
                if entry is None:
                    break
                body = entry.row if hasattr(entry, "row") else entry
                seq = int(getattr(entry, "seq", None) if hasattr(entry, "seq") else (body or {}).get("seq") or 0)
                if _is_main_owner_row(root, chat, body, project_chats, resolver):
                    _consider(seq, chat, body)
                    break
                if cursor is not None and seq >= cursor:
                    break
                cursor = seq

        project_owner_chats = sorted(
            c for c in project_chats if c != WEB_UI_CHAT_ID and OWNER_ROOMS[0] <= c <= OWNER_ROOMS[1]
        )
        if project_owner_chats:
            keys = [("telegram_inbound_chat", c) for c in project_owner_chats] + [("appearance", "room:1")]
            for entry in ds.probe_rows(root, "chat", keys, limit=32, newest_first=True):
                body = entry.row if hasattr(entry, "row") else entry
                if not isinstance(body, Mapping) or body.get("direction") != "in":
                    continue
                chat = body.get("chat_id")
                seq = int(getattr(entry, "seq", None) if hasattr(entry, "seq") else body.get("seq") or 0)
                if isinstance(chat, int) and not isinstance(chat, bool):
                    _consider(seq, chat, body)

        if newest is None:
            return "none", "none", 0, None
        return (newest[1] or "unknown"), newest[2], newest[0], newest[3]
    except Exception:
        log.debug("Main last_human read failed", exc_info=True)
        return "unknown", "unknown", 0, None


def _non_web_after_seen(
    root: pathlib.Path, seen_int: int, raw_unread: int, last_human_seq: int, last_human_main_rev: Optional[int],
) -> bool:
    """True when the newest non-Web Main owner row landed after the Web SPA's acknowledged ``seen_int``."""
    if isinstance(last_human_main_rev, int):
        return last_human_main_rev > seen_int
    if last_human_seq <= 0:
        return False
    from ouroboros import dialogue_store as ds

    with ds.transaction(root, write=False) as conn:
        seen_row = conn.execute(
            "SELECT seq FROM dialogue INDEXED BY dialogue_room "
            "WHERE stream='chat' AND chat_id=1 ORDER BY seq DESC LIMIT 1 OFFSET ?",
            (raw_unread,),
        ).fetchone()
        if seen_row is not None:
            return last_human_seq > int(seen_row["seq"])
        first_unread = conn.execute(
            "SELECT seq FROM dialogue INDEXED BY dialogue_room "
            "WHERE stream='chat' AND chat_id=1 ORDER BY seq DESC LIMIT 1 OFFSET ?",
            (max(0, raw_unread - 1),),
        ).fetchone()
        return first_unread is None or last_human_seq >= int(first_unread["seq"])


def _web_unread(
    root: pathlib.Path, last_human_channel: str, last_human_seq: int, last_human_main_rev: Optional[int],
) -> str:
    """Web-SPA unread count over ``main_seen_revision`` minus ``read_ahead_revisions['1']``.

    Reads ``state/ui_preferences.json`` once via ``read_json_dict`` + ``confirm_absent``:
    reports ``untracked`` only when absent or valid JSON has ``main_seen_revision=None``,
    ``stale_non_web_activity`` when a non-SPA owner message landed after ``main_seen_revision``
    while unread > 0, and ``unknown`` on any unreadable/corrupt file or store error.
    """
    from ouroboros.gateway.ui_preferences import _preferences_of, main_room_revision
    from ouroboros.installation_stop import confirm_absent
    from ouroboros.utils import read_json_dict

    try:
        prefs_path = root / "state" / "ui_preferences.json"
        stored = read_json_dict(prefs_path)
        if stored is None:
            confirm_absent(prefs_path)
            return "untracked"
        prefs = _preferences_of(stored)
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
        spans = (prefs.get("read_ahead_revisions") or {}).get("1") or []
        for span in spans:
            if not isinstance(span, (list, tuple)) or len(span) != 2:
                continue
            lo, hi = int(span[0]), int(span[1])
            clipped_lo = max(lo, seen_int + 1)
            clipped_hi = min(hi, int(current))
            if clipped_lo <= clipped_hi:
                ahead += clipped_hi - clipped_lo + 1
        unread = max(0, raw - ahead)
        if unread > 0 and last_human_channel == "non_web":
            if _non_web_after_seen(root, seen_int, raw, last_human_seq, last_human_main_rev):
                return "stale_non_web_activity"
        return str(unread)
    except Exception:
        log.debug("Main web_unread read failed", exc_info=True)
        return "unknown"


def _open_main_questions(
    root: pathlib.Path, project_chats: FrozenSet[int], placed: FrozenSet[int], resolver: Any,
) -> str:
    """Count unanswered open owner questions currently addressed to canonical Main (Web, DM, or private Presence)."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.obligations import members
    from ouroboros.owner_quiz import current_question
    from ouroboros.task_results import load_task_result

    try:
        candidates = members(root, "owner_questions")
        if not candidates:
            return "0"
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
                if not current_question(block):
                    continue
                pub = block.get("publication_chat_id")
                is_private_main = bool(block.get("presence_contact")) and pub in (None, WEB_UI_CHAT_ID)
                if is_private_main:
                    count += 1
                    continue
                if bound_chat:
                    continue
                eff_chat = pub if pub is not None else result.get("chat_id")
                if eff_chat is None:
                    if not result.get("presence_binding_id"):
                        count += 1
                elif _is_canonical_main_chat(eff_chat, project_chats, placed):
                    count += 1
        return str(count)
    except Exception:
        log.debug("Main open_questions read failed", exc_info=True)
        return "unknown"


def _active_main_works(
    root: pathlib.Path, project_chats: FrozenSet[int], placed: FrozenSet[int], resolver: Any,
) -> str:
    """Count running root works currently in canonical Main (unbound, non-Place, non-hidden, non-A2A)."""
    from ouroboros.chat_references import telegram_chat_row
    from ouroboros.dialogue_provenance import is_presence_task
    from ouroboros.dialogue_store import OWNER_ROOMS
    from ouroboros.task_store import documents_by_ids, task_facts

    try:
        running = task_facts(root, where="status=?", params=("running",))
        if not running:
            return "0"
        candidate_ids: List[str] = []
        for task_id, facts in running.items():
            if (facts.get("parent_task_id") or facts.get("project_id")
                    or facts.get("presence_binding_id")
                    or str(facts.get("delegation_role") or "").strip().lower() == "subagent"):
                continue
            if resolver(task_id, None, facts.get("root_task_id")):
                continue
            candidate_ids.append(task_id)
        if not candidate_ids:
            return "0"
        docs = documents_by_ids(root, candidate_ids)
        count = 0
        for task_id in candidate_ids:
            doc = docs.get(task_id)
            if not isinstance(doc, dict):
                return "unknown"
            meta = doc.get("metadata") if isinstance(doc.get("metadata"), Mapping) else {}
            if (is_presence_task(doc) or doc.get("presence_binding_id")
                    or meta.get("presence_event_identity") or doc.get("_presence_turn")):
                continue
            chat = doc.get("chat_id")
            if _is_canonical_main_chat(chat, project_chats, placed):
                count += 1
            elif (isinstance(chat, int) and not isinstance(chat, bool) and chat in project_chats
                  and OWNER_ROOMS[0] <= chat <= OWNER_ROOMS[1]
                  and telegram_chat_row(meta.get("source") or doc.get("source"), chat,
                                        meta.get("client_message_id") or doc.get("client_message_id"))):
                count += 1
        return str(count)
    except Exception:
        log.debug("Main active_works read failed", exc_info=True)
        return "unknown"


def main_room_snapshot(drive_root: Any) -> Dict[str, str]:
    """Return the 4 bare facts of Main as strings (never raises; fail-closed on gaps)."""
    from ouroboros.projects_registry import RoomResolver

    root = pathlib.Path(drive_root)
    try:
        project_chats, placed = _project_and_place_chats(root)
        resolver = RoomResolver(root, strict=True)
    except Exception:
        log.debug("Main room topology read failed", exc_info=True)
        return {"web_unread": "unknown", "last_human": "unknown", "open_questions": "unknown", "active_works": "unknown"}
    last_human, channel, seq, main_rev = _last_human_in_main(root, project_chats, placed, resolver)
    return {
        "web_unread": _web_unread(root, channel, seq, main_rev),
        "last_human": last_human,
        "open_questions": _open_main_questions(root, project_chats, placed, resolver),
        "active_works": _active_main_works(root, project_chats, placed, resolver),
    }


def _should_receive_main_facts(ctx: Any, root: Optional[pathlib.Path] = None) -> bool:
    """True for root foci that decide whether to interrupt Main: Project roots, Presence roots,
    and autonomous/scheduled roots in Main (own-clock wakes, schedules). Excludes direct owner
    Main dialogue turns (both Web and Telegram DM, even when colliding with a Project chat id),
    hidden/A2A roots, and delegated children/nannies."""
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
    if root is not None:
        task_id = getattr(tool_ctx, "task_id", None) or metadata.get("task_id")
        if task_id:
            from ouroboros.projects_registry import RoomResolver

            if RoomResolver(root, strict=True)(task_id, metadata.get("parent_task_id"), metadata.get("root_task_id")):
                return True
        if isinstance(chat_id, int) and not isinstance(chat_id, bool) and chat_id != WEB_UI_CHAT_ID and is_project_chat_id(chat_id):
            from ouroboros.chat_references import telegram_chat_row
            from ouroboros.projects_registry import reserved_project_for_chat

            if (not telegram_chat_row(metadata.get("source"), chat_id, metadata.get("client_message_id"))
                    and reserved_project_for_chat(root, chat_id)):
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
