"""Live, read-only Main-room state facts for non-Main foci deciding whether to speak in Main.

One bounded segment for the uncached round facts row (``loop_messages.append_context_facts``,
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
_INBOUND_PAGE_SIZE = 32
_INBOUND_MAX_PAGES = 16
_NON_WEB_FEED_SCAN_CAP = 512
_STAMP_LOOKBACK_CAP = 64
# Non-feed chat row kinds on chat_id=1 that never advance rooms.revision (message_bus.py:1351-1355).
_NON_FEED_CHAT_KINDS = (
    "task_summary", "project_started", "project_handoff", "routing_options",
    "skill_review", "quiz_answer", "quiz_closed", "task_model_wait",
    "relay_entry", "secret_allow_result",
)


def _projects_and_places(root: pathlib.Path) -> Tuple[Dict[str, dict], FrozenSet[int], FrozenSet[int]]:
    from ouroboros.place_arrivals import place_room_chats
    from ouroboros.projects_registry import list_reserved_projects

    projects = {str(p["id"]): p for p in list_reserved_projects(root, strict=True)}
    project_chats = frozenset(int(p["chat_id"]) for p in projects.values() if p.get("chat_id") is not None)
    placed = frozenset(int(c) for c in place_room_chats(root))
    return projects, project_chats, placed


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


def _inbound_channel(chat: int, body: Mapping[str, Any]) -> str:
    """Classify the owner's channel: only ordinary Web UI rows in chat 1 count as ``web``;
    CLI/``api_command`` rows in chat 1 and external owner transports (e.g. Telegram DM) are ``non_web``."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID

    if chat != WEB_UI_CHAT_ID:
        return "non_web"
    surface = body.get("client_surface")
    if isinstance(surface, Mapping):
        ch = str(surface.get("channel") or "").strip().lower()
        if ch and ch not in {"web", "web_ui"}:
            return "non_web"
    return "web"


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


def _newest_owner_in_chat(
    root: pathlib.Path, chat: int, project_chats: FrozenSet[int], resolver: Any,
) -> Tuple[Optional[Tuple[int, str, str, Optional[int]]], bool]:
    """Newest verified Main owner inbound row in ``chat``, via indexed SQL pre-filtering non-owner notes.
    Returns ``(match_or_None, resolved)``; ``resolved=False`` when a safety page cap stopped before EOF."""
    from ouroboros import dialogue_store as ds

    before: Optional[int] = None
    for _ in range(_INBOUND_MAX_PAGES):
        with ds.transaction(root, write=False) as conn:
            records = conn.execute(
                f"{ds._SELECT} INDEXED BY dialogue_inbound "
                "WHERE stream='chat' AND chat_id IS ? AND direction='in' AND kind IS NULL AND seq<? "
                "AND json_extract(body, '$.system_type') IS NULL "
                "AND json_extract(body, '$.declared_author.kind') IS NOT 'agent' "
                "AND coalesce(json_extract(body, '$.source'), '') != 'skill_repair' "
                "ORDER BY seq DESC LIMIT ?",
                (chat, ds._bound(before), _INBOUND_PAGE_SIZE),
            ).fetchall()
        if not records:
            return None, True
        for rec in records:
            row = ds._row(rec)
            body = row.row
            if _is_main_owner_row(root, chat, body, project_chats, resolver):
                ts = str(body.get("ts") or "").strip()
                return (row.seq, ts, _inbound_channel(chat, body), _main_revision_of_row(body)), True
        if len(records) < _INBOUND_PAGE_SIZE:
            return None, True
        next_before = ds._row(records[-1]).seq
        if before is not None and next_before >= before:
            return None, False
        before = next_before
    return None, False


def _last_human_in_main(
    root: pathlib.Path, project_chats: FrozenSet[int], placed: FrozenSet[int], resolver: Any,
) -> Tuple[str, str, Optional[int], Optional[int]]:
    """``(iso_ts_or_marker, channel, seq, main_rev)`` for the newest owner inbound row across canonical Main:
    Web UI / CLI ``chat_id=1`` and any owner transport chat (including a Telegram DM colliding with a Project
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
        unresolved = False

        def _consider(item: Optional[Tuple[int, str, str, Optional[int]]]) -> None:
            nonlocal newest
            if item is not None and (newest is None or item[0] > newest[0]):
                newest = item

        for chat in candidates:
            found, resolved = _newest_owner_in_chat(root, chat, project_chats, resolver)
            _consider(found)
            if not resolved:
                unresolved = True

        # Probe ONLY telegram_inbound_chat for colliding Project numbers (never outbound room_appearances!).
        project_owner_chats = sorted(
            c for c in project_chats if c != WEB_UI_CHAT_ID and OWNER_ROOMS[0] <= c <= OWNER_ROOMS[1]
        )
        if project_owner_chats:
            keys = [("telegram_inbound_chat", c) for c in project_owner_chats]
            before: Optional[int] = None
            found_dm = False
            for _ in range(_INBOUND_MAX_PAGES):
                page = ds.probe_rows(root, "chat", keys, before=before, limit=_INBOUND_PAGE_SIZE, newest_first=True)
                if not page:
                    break
                for entry in page:
                    body = entry.row
                    chat = body.get("chat_id")
                    if isinstance(chat, int) and not isinstance(chat, bool) and _is_main_owner_row(
                        root, chat, body, project_chats, resolver
                    ):
                        ts = str(body.get("ts") or "").strip()
                        _consider((entry.seq, ts, "non_web", _main_revision_of_row(body)))
                        found_dm = True
                        break
                if found_dm or len(page) < _INBOUND_PAGE_SIZE:
                    break
                next_before = page[-1].seq
                if before is not None and next_before >= before:
                    unresolved = True
                    break
                before = next_before
            else:
                if not found_dm:
                    unresolved = True

        if unresolved:
            return "unknown", "unknown", None, None
        if newest is None:
            return "none", "none", None, None
        return (newest[1] or "unknown"), newest[2], newest[0], newest[3]
    except Exception:
        log.debug("Main last_human read failed", exc_info=True)
        return "unknown", "unknown", None, None


def _non_web_after_seen(
    root: pathlib.Path, seen_int: int, raw_unread: int, last_human_seq: Optional[int], last_human_main_rev: Optional[int],
) -> Optional[bool]:
    """Whether the newest non-Web Main owner row landed after the Web SPA's acknowledged ``seen_int``.
    Returns ``None`` when the feed boundary cannot be established reliably (fail closed to ``unknown``)."""
    if isinstance(last_human_main_rev, int):
        return last_human_main_rev > seen_int
    if last_human_seq is None or last_human_seq < 0:
        return None
    from ouroboros import dialogue_store as ds
    from ouroboros.project_dialogue import SUBJECT_ROW_TYPES
    from ouroboros.subagent_messages import CARD_ROW_PLACEMENTS, DELIVERY_KINDS

    non_feed_sql = ", ".join(f"'{k}'" for k in _NON_FEED_CHAT_KINDS)
    card_rows_sql = ", ".join(f"'{k}'" for k in CARD_ROW_PLACEMENTS)
    delivery_sql = ", ".join(f"'{k}'" for k in DELIVERY_KINDS)
    child_ok_sql = ", ".join(f"'{k}'" for k in sorted(set(DELIVERY_KINDS) | set(SUBJECT_ROW_TYPES)))
    raw_cap = _NON_WEB_FEED_SCAN_CAP
    stamp_cap = _STAMP_LOOKBACK_CAP
    with ds.transaction(root, write=False) as conn:
        # Bound every indexed scan BEFORE inspecting JSON body so unstamped histories stay strictly O(1).
        has_app = bool(conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='room_appearances'"
        ).fetchone())
        rev_after_vals: List[int] = []
        rev_before_vals: List[int] = []
        after_feed_seqs: set[int] = set()

        # Fetch up to raw_cap newest rows on chat_id=1 after last_human_seq in one bounded indexed scan,
        # marking each row as feed-advancing or not so we know both the exact scanned count and matching seqs.
        rows_after = conn.execute(
            "SELECT seq, json_extract(body, '$.room_revisions.\"1\"') AS rev1, "
            "(direction != 'in' "
            f"AND (kind IS NULL OR kind NOT IN ({non_feed_sql})) "
            "AND coalesce(json_extract(body, '$.is_progress'), 0) != 1 "
            f"AND coalesce(json_extract(body, '$.card_row'), '') NOT IN ({card_rows_sql}) "
            f"AND (kind IN ({delivery_sql}) OR trim(coalesce(json_extract(body, '$.text'), '')) NOT IN ('', char(8203))) "
            f"AND (kind IN ({child_ok_sql}) OR (parent_task_id IS NULL "
            "AND lower(coalesce(json_extract(body, '$.delegation_role'), '')) != 'subagent'))) AS is_feed "
            "FROM ("
            "  SELECT seq, direction, kind, parent_task_id, body "
            "  FROM dialogue INDEXED BY dialogue_room "
            "  WHERE stream='chat' AND chat_id=1 AND seq>? "
            "  ORDER BY seq DESC LIMIT ?"
            ")",
            (last_human_seq, raw_cap),
        ).fetchall()
        raw_after_truncated = len(rows_after) >= raw_cap
        for seq_val, rev1, is_feed in rows_after:
            if is_feed:
                after_feed_seqs.add(int(seq_val))
            if isinstance(rev1, int):
                rev_after_vals.append(rev1)

        row_before = conn.execute(
            "SELECT rev1 FROM ("
            "  SELECT json_extract(body, '$.room_revisions.\"1\"') AS rev1 "
            "  FROM dialogue INDEXED BY dialogue_room "
            "  WHERE stream='chat' AND chat_id=1 AND seq<=? "
            "  ORDER BY seq DESC LIMIT ?"
            ") WHERE rev1 IS NOT NULL LIMIT 1",
            (last_human_seq, stamp_cap),
        ).fetchone()
        if row_before is not None and isinstance(row_before[0], int):
            rev_before_vals.append(row_before[0])

        app_after_truncated = False
        if has_app:
            app_after = conn.execute(
                "SELECT d.seq, json_extract(d.body, '$.room_revisions.\"1\"') AS rev1 "
                "FROM ("
                "  SELECT stream, seq FROM room_appearances "
                "  WHERE key='room:1' AND stream='chat' AND seq>? "
                "  ORDER BY seq DESC LIMIT ?"
                ") a JOIN dialogue d ON d.stream=a.stream AND d.seq=a.seq",
                (last_human_seq, raw_cap),
            ).fetchall()
            app_after_truncated = len(app_after) >= raw_cap
            for seq_val, rev1 in app_after:
                if isinstance(rev1, int):
                    after_feed_seqs.add(int(seq_val))
                    rev_after_vals.append(rev1)
            app_before = conn.execute(
                "SELECT rev1 FROM ("
                "  SELECT json_extract(d.body, '$.room_revisions.\"1\"') AS rev1 "
                "  FROM ("
                "    SELECT stream, seq FROM room_appearances "
                "    WHERE key='room:1' AND stream='chat' AND seq<=? "
                "    ORDER BY seq DESC LIMIT ?"
                "  ) a JOIN dialogue d ON d.stream=a.stream AND d.seq=a.seq"
                ") WHERE rev1 IS NOT NULL LIMIT 1",
                (last_human_seq, stamp_cap),
            ).fetchone()
            if app_before is not None and isinstance(app_before[0], int):
                rev_before_vals.append(app_before[0])

        if rev_after_vals and min(rev_after_vals) <= seen_int:
            return False
        if rev_before_vals and max(rev_before_vals) >= seen_int:
            return True
        if len(after_feed_seqs) > raw_unread:
            return False
        if raw_after_truncated or app_after_truncated:
            return None
        return True


def _web_unread(
    root: pathlib.Path, last_human_channel: str, last_human_seq: Optional[int], last_human_main_rev: Optional[int],
) -> str:
    """Web-SPA unread count over ``main_seen_revision`` minus ``read_ahead_revisions['1']``.

    Reads ``state/ui_preferences.json`` once via ``read_json_dict`` + ``confirm_absent``:
    reports ``untracked`` only when absent or valid JSON has ``main_seen_revision=None``,
    ``stale_non_web_activity`` when a non-SPA owner message (Telegram DM or CLI ``api_command``)
    landed after ``main_seen_revision`` while unread > 0, and ``unknown`` on any unreadable/corrupt
    file or ambiguous feed boundary.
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
        if unread > 0:
            if last_human_channel == "unknown":
                return "unknown"
            if last_human_channel == "non_web":
                after = _non_web_after_seen(root, seen_int, raw, last_human_seq, last_human_main_rev)
                if after is None:
                    return "unknown"
                if after:
                    return "stale_non_web_activity"
        return str(unread)
    except Exception:
        log.debug("Main web_unread read failed", exc_info=True)
        return "unknown"


def _open_main_questions(
    root: pathlib.Path, projects: Dict[str, dict], project_chats: FrozenSet[int],
    placed: FrozenSet[int], resolver: Any,
) -> str:
    """Count unanswered current owner questions whose answer form is visible in Main, using the same
    canonical display-room & mirror rules as ``gateway/main_decisions.py`` (native Main questions,
    private Presence Main questions, and mirrored bound Project questions). Fails closed to ``unknown``
    when source/publication/room proof is unavailable."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.gateway.main_decisions import question_display_rooms
    from ouroboros.obligations import members
    from ouroboros.owner_quiz import current_question
    from ouroboros.project_dialogue import project_question_pointer
    from ouroboros.task_results import load_task_result

    try:
        candidates = members(root, "owner_questions")
        if not candidates:
            return "0"
        resolver.warm(list(candidates))
        project_ids = {int(row["chat_id"]): row["id"] for row in projects.values() if row.get("chat_id")}
        counted: set[Tuple[str, str]] = set()
        for task_id in candidates:
            result = load_task_result(root, task_id, strict=True)
            if not isinstance(result, dict):
                return "unknown"
            quizzes = result.get("owner_quiz") or {}
            if not isinstance(quizzes, dict):
                continue
            current_blocks = {qid: blk for qid, blk in quizzes.items() if current_question(blk)}
            if not current_blocks:
                continue
            proof = question_display_rooms(root, task_id, current_blocks, rooms=resolver, project_ids=project_ids)
            for quiz_id, block in current_blocks.items():
                pub = block.get("publication_chat_id")
                has_ev = block.get("publication_evidence") in {"pre_exposure", "history"}
                if not isinstance(pub, int) or isinstance(pub, bool) or not has_ev:
                    return "unknown"
                room = proof.get(quiz_id) or {}
                if room.get("state") != "known":
                    return "unknown"
                project = projects.get(room.get("project_id"))
                if project:
                    if project_question_pointer({"task_id": task_id, "quiz_id": quiz_id}, block, project, result.get("owner_wait")):
                        counted.add((task_id, str(quiz_id)))
                    else:
                        return "unknown"
                    continue
                room_chat = room.get("chat_id")
                if room_chat == WEB_UI_CHAT_ID and not room.get("project_id"):
                    counted.add((task_id, str(quiz_id)))
                elif _is_canonical_main_chat(room_chat, project_chats, placed):
                    counted.add((task_id, str(quiz_id)))
        return str(len(counted))
    except Exception:
        log.debug("Main open_questions read failed", exc_info=True)
        return "unknown"


def _is_colliding_telegram_dm_task(
    root: pathlib.Path, chat: Any, source: Any, cmid: Any, reply_to: Any,
    origin_ref: Any, project_chats: FrozenSet[int],
) -> bool:
    """True when an unbound task on a colliding Project chat id is a physical Telegram DM turn (not a
    Project-addressed Reply), matching ``chat_references._project_work_here``."""
    from ouroboros.chat_references import telegram_chat_row
    from ouroboros.dialogue_store import OWNER_ROOMS

    if not (isinstance(chat, int) and not isinstance(chat, bool) and chat in project_chats
            and OWNER_ROOMS[0] <= chat <= OWNER_ROOMS[1]):
        return False
    if telegram_chat_row(source, chat, cmid):
        if isinstance(reply_to, Mapping) and reply_to.get("telegram_room_chat_id") == chat:
            return False
        return True
    if isinstance(origin_ref, Mapping):
        from ouroboros.project_dialogue import owner_message_ref_is_valid, resolve_owner_message_source

        if owner_message_ref_is_valid(origin_ref):
            row = resolve_owner_message_source(root, dict(origin_ref))
            if isinstance(row, Mapping) and telegram_chat_row(row.get("source"), row.get("chat_id"), row.get("client_message_id")):
                row_reply = row.get("reply_to")
                return not (isinstance(row_reply, Mapping) and row_reply.get("telegram_room_chat_id") == chat)
    return False


def _has_explicit_binding(resolver: Any, task_id: Any, parent_id: Any = "", root_id: Any = "") -> bool:
    """Check durable task-to-Project bindings ONLY (never the numeric chat_id fallback)."""
    for tid in (task_id, parent_id, root_id):
        key = str(tid or "").strip()
        if key and resolver.binding_chat(key):
            return True
    return False


def _active_main_works(
    root: pathlib.Path, project_chats: FrozenSet[int], placed: FrozenSet[int], resolver: Any,
) -> str:
    """Count running root works currently in canonical Main (unbound, non-Place, non-hidden, non-A2A),
    including persisted unbound Telegram DMs whose physical chat id collides with a Project."""
    from ouroboros.dialogue_provenance import is_presence_task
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
            if _has_explicit_binding(resolver, task_id, None, facts.get("root_task_id")):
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
            elif _is_colliding_telegram_dm_task(
                root, chat, meta.get("source") or doc.get("source"),
                meta.get("client_message_id") or doc.get("client_message_id"),
                meta.get("reply_to") or doc.get("reply_to"),
                doc.get("origin_message_ref") or meta.get("origin_message_ref"),
                project_chats,
            ):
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
        projects, project_chats, placed = _projects_and_places(root)
        resolver = RoomResolver(root, strict=True, reserved=projects)
    except Exception:
        log.debug("Main room topology read failed", exc_info=True)
        return {"web_unread": "unknown", "last_human": "unknown", "open_questions": "unknown", "active_works": "unknown"}
    last_human, channel, seq, main_rev = _last_human_in_main(root, project_chats, placed, resolver)
    return {
        "web_unread": _web_unread(root, channel, seq, main_rev),
        "last_human": last_human,
        "open_questions": _open_main_questions(root, projects, project_chats, placed, resolver),
        "active_works": _active_main_works(root, project_chats, placed, resolver),
    }


def _should_receive_main_facts(ctx: Any, root: Optional[pathlib.Path] = None) -> bool:
    """True for root foci that decide whether to interrupt Main: Project roots, Presence roots,
    and autonomous/scheduled roots in Main (own-clock wakes, schedules). Excludes direct owner
    Main dialogue turns (both Web and Telegram DM, even when persisted on a colliding Project chat id),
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
        from ouroboros.projects_registry import RoomResolver, list_reserved_projects

        projects = {str(p["id"]): p for p in list_reserved_projects(root, strict=True)}
        project_chats = frozenset(int(p["chat_id"]) for p in projects.values() if p.get("chat_id") is not None)
        resolver = RoomResolver(root, strict=True, reserved=projects)
        if task_id and _has_explicit_binding(resolver, task_id, metadata.get("parent_task_id"), metadata.get("root_task_id")):
            return True
        if isinstance(chat_id, int) and not isinstance(chat_id, bool) and chat_id != WEB_UI_CHAT_ID and is_project_chat_id(chat_id):
            if chat_id in project_chats:
                if not _is_colliding_telegram_dm_task(
                    root, chat_id, metadata.get("source"), metadata.get("client_message_id"),
                    metadata.get("reply_to"), metadata.get("origin_message_ref"), project_chats,
                ):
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
