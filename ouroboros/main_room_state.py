"""Live, read-only Main-room state facts for non-Main foci deciding whether to speak in Main.

One bounded segment for the uncached round facts row (``loop_messages.append_context_facts``,
exact ``subscription_census.quota_part`` pattern): bare dated facts with honest provenance,
zero thresholds/timers/advice (BIBLE P5), zero KV-cache impact on cached blocks A'/D/B
(CHECKLISTS #24), single read transaction, O(1) tail fast-path, and bounded indexed fallbacks.
Missing or unreadable sources fail closed as ``unknown``/``untracked``/``stale_non_web_activity``.
"""
from __future__ import annotations

import json
import logging
import pathlib
from collections.abc import Mapping
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

log = logging.getLogger(__name__)

_PREFIX = "main_room (partial facts, not proof): "
_INBOUND_PAGE_SIZE = 32
_INBOUND_MAX_PAGES = 16
_TAIL_FAST_PATH_PAGE = 64
_TAIL_FAST_PATH_PAGES = 8
_NON_WEB_FEED_SCAN_CAP = 512
_STAMP_LOOKBACK_CAP = 64
# Non-feed chat row kinds on chat_id=1 that never advance rooms.revision (message_bus.py:1351-1355).
_NON_FEED_CHAT_KINDS = frozenset((
    "task_summary", "project_started", "project_handoff", "routing_options",
    "skill_review", "quiz_answer", "quiz_closed", "task_model_wait",
    "relay_entry", "secret_allow_result",
))


class _Reservations(dict):
    """Borrowed ``reserved_rooms`` map tagged with the registry identity observed before its read."""

    __slots__ = ("stamp",)


def _topology(root: pathlib.Path) -> Tuple[Dict[str, dict], FrozenSet[int], Any]:
    from ouroboros.project_admission import reserved_rooms
    from ouroboros.project_registry_recovery import routing_row
    from ouroboros.projects_registry import RoomResolver, _reply_registry_identity

    # The counter checks only the rooms of its questions. Main's other facts and recipient
    # check still need every route. Both borrow one registry reading while its identity holds.
    stamp = _reply_registry_identity(root)
    projects = _Reservations((row["id"], row) for row in reserved_rooms(root))
    projects.stamp = stamp
    try:
        project_chats = frozenset(routing_row(row)["chat_id"] for row in projects.values())
    except ValueError:
        log.debug("Main room routes unavailable", exc_info=True)
        return projects, frozenset(), None
    return projects, project_chats, RoomResolver(root, strict=True, reserved=projects)


def _is_canonical_main_chat(chat: Any, project_chats: FrozenSet[int]) -> bool:
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.dialogue_store import OWNER_ROOMS

    if not isinstance(chat, int) or isinstance(chat, bool):
        return False
    if chat == WEB_UI_CHAT_ID:
        return True
    return OWNER_ROOMS[0] <= chat <= OWNER_ROOMS[1] and chat not in project_chats


def _main_revision_of_row(body: Any) -> Optional[int]:
    if not isinstance(body, Mapping):
        return None
    revs = body.get("room_revisions")
    raw = revs.get("1") if isinstance(revs, Mapping) else None
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else None


def _inbound_channel(chat: int, body: Mapping[str, Any]) -> str:
    """Only ordinary Web UI rows in chat 1 count as ``web``; CLI/``api_command`` and external chats are ``non_web``."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID

    if chat != WEB_UI_CHAT_ID:
        return "non_web"
    surface = body.get("client_surface")
    ch = str(surface.get("channel") or "").strip().lower() if isinstance(surface, Mapping) else ""
    return "non_web" if (ch and ch not in {"web", "web_ui"}) else "web"


def _is_main_owner_row(root: pathlib.Path, chat: Any, body: Any, project_chats: FrozenSet[int], resolver: Any) -> bool:
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.dialogue_store import OWNER_ROOMS
    from ouroboros.owner_words import owner_row
    from ouroboros.room_membership import row_rooms

    if not isinstance(chat, int) or isinstance(chat, bool) or not (OWNER_ROOMS[0] <= chat <= OWNER_ROOMS[1]):
        return False
    if not isinstance(body, Mapping) or row_provenance(body) == "place" or not owner_row(body, root, accounts={}):
        return False
    return WEB_UI_CHAT_ID in row_rooms(chat, body, project_chats, resolver)


def _match_owner_record(
    root: pathlib.Path, rec: Any, project_chats: FrozenSet[int], resolver: Any,
) -> Optional[Tuple[int, str, str, Optional[int]]]:
    from ouroboros import dialogue_store as ds

    row = ds._row(rec)
    body = row.row
    chat = body.get("chat_id")
    if body.get("type") or not _is_main_owner_row(root, chat, body, project_chats, resolver):
        return None
    return (row.seq, str(body.get("ts") or "").strip(), _inbound_channel(int(chat), body), _main_revision_of_row(body))


def _scan_room_owner(
    conn: Any, root: pathlib.Path, chat_id: int, project_chats: FrozenSet[int], resolver: Any, *, floor_seq: int = -1,
) -> Tuple[Optional[Tuple[int, str, str, Optional[int]]], bool]:
    """Bounded paged scan (up to 512 inbound rows) on one room via ``dialogue_inbound`` strictly above ``floor_seq``."""
    from ouroboros import dialogue_store as ds

    before: Optional[int] = None
    for _ in range(_INBOUND_MAX_PAGES):
        records = conn.execute(
            f"{ds._SELECT} INDEXED BY dialogue_inbound "
            "WHERE stream='chat' AND chat_id=? AND direction='in' AND kind IS NULL AND seq>? AND seq<? "
            "ORDER BY seq DESC LIMIT ?",
            (chat_id, floor_seq, ds._bound(before), _INBOUND_PAGE_SIZE),
        ).fetchall()
        if not records:
            return None, True
        for rec in records:
            if hit := _match_owner_record(root, rec, project_chats, resolver):
                return hit, True
        if len(records) < _INBOUND_PAGE_SIZE:
            return None, True
        next_before = int(records[-1][1])
        if before is not None and next_before >= before:
            return None, False
        before = next_before
    return None, False


def _inbound_candidates(conn, floor_seq, project_chats):
    """One pass over the owner range for the deep read. Discard old rooms in SQLite and check
    for actual inbound traffic before crossing into Python. An unknown last_seq cannot exclude a room.
    Rank the ordinary rooms once. Their best coordinates can only drop out as the floor rises."""
    from ouroboros.chat_chain import main_addresses
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.dialogue_store import OWNER_ROOMS

    rooms = ("FROM rooms r WHERE r.chat_id BETWEEN ? AND ? AND r.chat_id<>? "
             "AND (r.last_seq IS NULL OR r.last_seq>?)")
    params = (*OWNER_ROOMS, WEB_UI_CHAT_ID, floor_seq)
    candidates, collisions = f"SELECT r.chat_id {rooms}", ()
    if project_chats:
        active = json.loads(conn.execute(
            f"SELECT json_group_array(r.chat_id) {rooms} AND EXISTS ("
            "SELECT 1 FROM dialogue INDEXED BY dialogue_inbound WHERE stream='chat' AND chat_id=r.chat_id "
            "AND direction='in' AND seq>?)", (*params, floor_seq),
        ).fetchone()[0])
        ordinary, collisions = main_addresses(active, project_chats, active)
        candidates, params = "SELECT value AS chat_id FROM json_each(?)", (json.dumps(list(ordinary)),)
    winners = conn.execute(
        f"WITH candidates AS ({candidates}) SELECT c.chat_id, ("
        "SELECT seq FROM dialogue INDEXED BY dialogue_inbound "
        "WHERE stream='chat' AND chat_id=c.chat_id AND direction='in' AND kind IS NULL "
        "AND seq>? ORDER BY seq DESC LIMIT 1) AS s FROM candidates c ORDER BY s DESC LIMIT ?",
        (*params, floor_seq, _INBOUND_MAX_PAGES + 1),
    ).fetchall()
    # NULL sorts last. Discard it after the limit so SQLite seeks each room's winner only once.
    return [row for row in winners if row[1] is not None], [("telegram_inbound_chat", chat) for chat in collisions]


def _last_human_in_main(
    root: pathlib.Path, project_chats: FrozenSet[int], resolver: Any,
) -> Tuple[str, str, Optional[int], Optional[int]]:
    """``(iso_ts_or_marker, channel, seq, main_rev)`` across canonical Main in ONE read transaction.

    Uses an O(1) primary-key tail fast-path for up to eight pages of 64 chat rows after the latest
    ``chat_id=1`` owner message, falling back to bounded indexed room/Telegram probes otherwise.
    """
    from ouroboros import dialogue_store as ds
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.dialogue_store import OWNER_ROOMS

    try:
        with ds.transaction(root, write=False) as conn:
            newest, resolved = _scan_room_owner(conn, root, WEB_UI_CHAT_ID, project_chats, resolver)
            unresolved = not resolved
            floor_seq = newest[0] if newest is not None else -1

            # O(1) primary-key tail scan: stream up to 8*64=512 newest chat rows strictly above ``floor_seq``.
            # Streaming lazily avoids materializing 64 rows when the newest row already matches; because rows arrive
            # in descending seq order, the first verified owner row is globally newest, and reaching ``floor_seq``
            # within 512 rows proves no newer transport owner exists with zero ``rooms`` scans.
            tail_before: Optional[int] = None
            tail_resolved = False
            for _ in range(_TAIL_FAST_PATH_PAGES):
                cur = conn.execute(
                    "SELECT seq, chat_id, direction, kind, client_message_id FROM dialogue "
                    "WHERE stream='chat' AND seq>? AND seq<? ORDER BY seq DESC LIMIT ?",
                    (floor_seq, ds._bound(tail_before), _TAIL_FAST_PATH_PAGE),
                )
                seen_in_page = 0
                last_seq_in_page: Optional[int] = None
                try:
                    for seq_val, chat_val, dir_val, kind_val, cmid_val in cur:
                        seen_in_page += 1
                        last_seq_in_page = int(seq_val)
                        if (dir_val != "in" or kind_val is not None or not isinstance(chat_val, int)
                                or chat_val == WEB_UI_CHAT_ID or not (OWNER_ROOMS[0] <= chat_val <= OWNER_ROOMS[1])):
                            continue
                        is_colliding = chat_val in project_chats
                        if is_colliding and not (isinstance(cmid_val, str) and cmid_val.startswith("tg:")):
                            continue
                        rec = conn.execute(f"{ds._SELECT} WHERE stream='chat' AND seq=?", (last_seq_in_page,)).fetchone()
                        if rec is not None and (hit := _match_owner_record(root, rec, project_chats, resolver)):
                            newest = (hit[0], hit[1], "non_web" if is_colliding else hit[2], hit[3])
                            tail_resolved = True
                            break
                finally:
                    cur.close()
                if tail_resolved or seen_in_page < _TAIL_FAST_PATH_PAGE or last_seq_in_page is None:
                    tail_resolved = True
                    break
                if tail_before is not None and last_seq_in_page >= tail_before:
                    break
                tail_before = last_seq_in_page

            if not tail_resolved:
                winners, bridges = _inbound_candidates(conn, floor_seq, project_chats)
                for step, (win_chat, cand_seq) in enumerate(winners):
                    if cand_seq <= floor_seq:
                        break
                    if step == _INBOUND_MAX_PAGES:
                        unresolved = True
                        break
                    rec = conn.execute(f"{ds._SELECT} WHERE stream='chat' AND seq=?", (cand_seq,)).fetchone()
                    if rec is not None and (hit := _match_owner_record(root, rec, project_chats, resolver)):
                        newest = hit
                        floor_seq = hit[0]
                        break
                    room_hit, room_ok = _scan_room_owner(
                        conn, root, win_chat, project_chats, resolver, floor_seq=floor_seq,
                    )
                    if not room_ok:
                        unresolved = True
                    if room_hit is not None and room_hit[0] > floor_seq:
                        newest = room_hit
                        floor_seq = room_hit[0]

                # Probe only possible collisions above the new floor, even before the selective index exists.
                if bridges:
                    before_tg: Optional[int] = None
                    found_dm = False
                    for _ in range(_INBOUND_MAX_PAGES):
                        seqs = ds._probe_seqs(conn, "chat", bridges, lower=floor_seq + 1, before=before_tg,
                                              newest_first=True, limit=_INBOUND_PAGE_SIZE)
                        if not seqs:
                            break
                        marks = ",".join("?" for _ in seqs)
                        recs = conn.execute(
                            f"{ds._SELECT} WHERE stream='chat' AND seq IN ({marks}) ORDER BY seq DESC",
                            tuple(seqs),
                        ).fetchall()
                        for rec in recs:
                            if hit := _match_owner_record(root, rec, project_chats, resolver):
                                newest = (hit[0], hit[1], "non_web", hit[3])
                                found_dm = True
                                break
                        if found_dm or len(seqs) < _INBOUND_PAGE_SIZE:
                            break
                        next_before = min(seqs)
                        if before_tg is not None and next_before >= before_tg:
                            unresolved = True
                            break
                        before_tg = next_before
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


def _is_main_feed_row(direction: Any, kind: Any, parent_task_id: Any, body: Mapping[str, Any]) -> bool:
    """Whether a ``chat_id=1`` row counts as a Main feed revision (matching ``message_bus.py``)."""
    from ouroboros.project_dialogue import SUBJECT_ROW_TYPES
    from ouroboros.subagent_messages import CARD_ROW_PLACEMENTS, DELIVERY_KINDS

    if direction == "in" or (kind is not None and kind in _NON_FEED_CHAT_KINDS):
        return False
    if body.get("is_progress") is True or body.get("card_row") in CARD_ROW_PLACEMENTS:
        return False
    if kind not in DELIVERY_KINDS:
        text = str(body.get("text") or "").strip()
        if not text or text == "\u200b":
            return False
    if kind not in DELIVERY_KINDS and kind not in SUBJECT_ROW_TYPES:
        if parent_task_id is not None or str(body.get("delegation_role") or "").strip().lower() == "subagent":
            return False
    return True


def _non_web_after_seen(
    root: pathlib.Path, seen_int: int, raw_unread: int,
    last_human_seq: Optional[int], last_human_main_rev: Optional[int],
) -> Optional[bool]:
    """Whether a non-Web Main owner row landed after ``seen_int`` (stamps first, else bounded Main feed count).
    Returns ``None`` when the boundary cannot be established reliably (fail closed to ``unknown``)."""
    if isinstance(last_human_main_rev, int):
        return last_human_main_rev > seen_int
    if last_human_seq is None or last_human_seq < 0:
        return None
    from ouroboros import dialogue_store as ds

    raw_cap, stamp_cap = _NON_WEB_FEED_SCAN_CAP, _STAMP_LOOKBACK_CAP
    with ds.transaction(root, write=False) as conn:
        has_app = bool(conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='room_appearances'"
        ).fetchone())
        rev_after_vals: List[int] = []
        rev_before_vals: List[int] = []
        after_feed_seqs: set[int] = set()

        rows_after = conn.execute(
            "SELECT seq, direction, kind, parent_task_id, body "
            "FROM dialogue INDEXED BY dialogue_room "
            "WHERE stream='chat' AND chat_id=1 AND seq>? "
            "ORDER BY seq DESC LIMIT ?",
            (last_human_seq, raw_cap + 1),
        ).fetchall()
        raw_after_truncated = len(rows_after) > raw_cap
        for seq_val, dir_val, kind_val, parent_val, body_raw in rows_after[:raw_cap]:
            body = ds.decode(body_raw) if isinstance(body_raw, str) else {}
            if not isinstance(body, Mapping):
                continue
            rev1 = _main_revision_of_row(body)
            if isinstance(rev1, int):
                rev_after_vals.append(rev1)
            if _is_main_feed_row(dir_val, kind_val, parent_val, body):
                after_feed_seqs.add(int(seq_val))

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
                (last_human_seq, raw_cap + 1),
            ).fetchall()
            app_after_truncated = len(app_after) > raw_cap
            for seq_val, rev1 in app_after[:raw_cap]:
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
    """Web-SPA unread count over ``main_seen_revision`` minus ``read_ahead_revisions['1']`` (fail-closed)."""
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
        for span in (prefs.get("read_ahead_revisions") or {}).get("1") or []:
            if isinstance(span, (list, tuple)) and len(span) == 2:
                lo, hi = max(int(span[0]), seen_int + 1), min(int(span[1]), int(current))
                if lo <= hi:
                    ahead += hi - lo + 1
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


def _main_questions(root: pathlib.Path, projects: Dict[str, dict]) -> Tuple[str, str, str]:
    """``(open_questions, unanswered_finished, unconfirmed_answers)`` of Main's attention pill: the census's own reading
    (``main_decisions.read_current_questions``) counted by its rule (``question_waits``); a gap in it or a registry
    change across the borrowed reading leaves them unknown. No card address is sought for a number."""
    from ouroboros.gateway.main_decisions import question_waits, read_current_questions
    from ouroboros.projects_registry import _reply_registry_identity

    try:
        stamp = getattr(projects, "stamp", None)
        if stamp is None:
            return "unknown", "unknown", "unknown"
        current = read_current_questions(root, projects)
        if current.gaps or _reply_registry_identity(root) != stamp:
            return "unknown", "unknown", "unknown"
        waiting = [row["quiz_state"] for row in current.rows if question_waits(row)]
        return str(waiting.count("open")), str(waiting.count("expired_terminal")), str(waiting.count("answered"))
    except Exception:
        log.debug("Main questions read failed", exc_info=True)
        return "unknown", "unknown", "unknown"


def _is_colliding_telegram_dm_task(
    root: pathlib.Path, chat: Any, source: Any, cmid: Any, reply_to: Any,
    origin_ref: Any, project_chats: FrozenSet[int],
) -> bool:
    from ouroboros.chat_references import telegram_chat_row
    from ouroboros.dialogue_store import OWNER_ROOMS

    if not (isinstance(chat, int) and not isinstance(chat, bool) and chat in project_chats
            and OWNER_ROOMS[0] <= chat <= OWNER_ROOMS[1]):
        return False
    if telegram_chat_row(source, chat, cmid):
        return not (isinstance(reply_to, Mapping) and reply_to.get("telegram_room_chat_id") == chat)
    if isinstance(origin_ref, Mapping):
        from ouroboros.project_dialogue import owner_message_ref_is_valid, resolve_owner_message_source

        if owner_message_ref_is_valid(origin_ref):
            row = resolve_owner_message_source(root, dict(origin_ref))
            if isinstance(row, Mapping) and telegram_chat_row(row.get("source"), row.get("chat_id"), row.get("client_message_id")):
                row_reply = row.get("reply_to")
                return not (isinstance(row_reply, Mapping) and row_reply.get("telegram_room_chat_id") == chat)
    return False


def _has_explicit_binding(resolver: Any, task_id: Any, parent_id: Any = "", root_id: Any = "") -> bool:
    return any(bool(resolver.binding_chat(key)) for tid in (task_id, parent_id, root_id) if (key := str(tid or "").strip()))


def _active_main_works(root: pathlib.Path, project_chats: FrozenSet[int], resolver: Any) -> str:
    from ouroboros.dialogue_provenance import is_presence_task
    from ouroboros.task_store import documents_by_ids, task_facts

    try:
        running = task_facts(root, where="status=?", params=("running",))
        candidates = [
            tid for tid, facts in running.items()
            if not (facts.get("parent_task_id") or facts.get("project_id") or facts.get("presence_binding_id")
                    or str(facts.get("delegation_role") or "").strip().lower() == "subagent"
                    or _has_explicit_binding(resolver, tid, None, facts.get("root_task_id")))
        ]
        if not candidates:
            return "0"
        docs = documents_by_ids(root, candidates)
        count = 0
        for tid in candidates:
            doc = docs.get(tid)
            if not isinstance(doc, dict):
                return "unknown"
            meta = doc.get("metadata") if isinstance(doc.get("metadata"), Mapping) else {}
            if is_presence_task(doc) or doc.get("presence_binding_id") or meta.get("presence_event_identity") or doc.get("_presence_turn"):
                continue
            chat = doc.get("chat_id")
            if _is_canonical_main_chat(chat, project_chats) or _is_colliding_telegram_dm_task(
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


def main_room_snapshot(
    drive_root: Any, *, topology: Optional[Tuple[Dict[str, dict], FrozenSet[int], Any]] = None,
) -> Dict[str, str]:
    """Return bare facts of Main as strings (never raises; fail-closed on gaps)."""
    root = pathlib.Path(drive_root)
    snapshot = dict.fromkeys(("web_unread", "last_human", "open_questions", "unanswered_finished",
                              "unconfirmed_answers", "active_works"), "unknown")
    try:
        projects, project_chats, resolver = _topology(root) if topology is None else topology
    except Exception:
        log.debug("Main room topology read failed", exc_info=True)
        return snapshot
    open_q, finished_q, unconfirmed_q = _main_questions(root, projects)
    snapshot.update(open_questions=open_q, unanswered_finished=finished_q, unconfirmed_answers=unconfirmed_q)
    if resolver is not None:
        last_human, channel, seq, main_rev = _last_human_in_main(root, project_chats, resolver)
        snapshot.update(last_human=last_human, web_unread=_web_unread(root, channel, seq, main_rev),
                        active_works=_active_main_works(root, project_chats, resolver))
    return snapshot


def _classify_recipient(
    ctx: Any, root: Optional[pathlib.Path],
) -> Tuple[bool, Optional[Tuple[Dict[str, dict], FrozenSet[int], Any]]]:
    """Decide eligibility (cheap checks first) and return any topology read so ``main_room_snapshot`` reuses it."""
    from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES
    from ouroboros.consciousness_authority import is_consciousness_origin, is_own_work
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID, WEB_UI_CHAT_ID, is_a2a_chat_id, is_project_chat_id
    from ouroboros.memory_view import view_role

    tool_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    if tool_ctx is None:
        return False, None
    metadata = getattr(tool_ctx, "task_metadata", None)
    metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
    if metadata.get("parent_task_id") or str(metadata.get("delegation_role") or "").lower() == "subagent":
        return False, None
    contract = getattr(tool_ctx, "task_contract", None)
    role = view_role({"metadata": metadata, "task_contract": dict(contract) if isinstance(contract, Mapping) else {}})
    if role in DELEGATED_FOCUS_ROLES:
        return False, None
    chat_id = getattr(tool_ctx, "current_chat_id", None)
    if isinstance(chat_id, int) and not isinstance(chat_id, bool) and (chat_id == HIDDEN_CHAT_ID or is_a2a_chat_id(chat_id)):
        return False, None
    if role == "presence" or metadata.get("presence_event_identity") or metadata.get("focus"):
        return True, None
    if metadata.get("project_id") or getattr(tool_ctx, "project_id", None):
        return True, None
    if is_consciousness_origin(metadata) or is_own_work(metadata) or metadata.get("schedule_occurrence"):
        return True, None
    if root is None:
        return False, None
    task_id = getattr(tool_ctx, "task_id", None) or metadata.get("task_id")
    check_project_chat = isinstance(chat_id, int) and not isinstance(chat_id, bool) and chat_id != WEB_UI_CHAT_ID and is_project_chat_id(chat_id)
    if not task_id and not check_project_chat:
        return False, None
    topo = _topology(root)
    _projects, project_chats, resolver = topo
    if resolver is None:
        return False, None
    if task_id and _has_explicit_binding(resolver, task_id, metadata.get("parent_task_id"), metadata.get("root_task_id")):
        return True, topo
    if check_project_chat and chat_id in project_chats and not _is_colliding_telegram_dm_task(
        root, chat_id, metadata.get("source"), metadata.get("client_message_id"),
        metadata.get("reply_to"), metadata.get("origin_message_ref"), project_chats,
    ):
        return True, topo
    return False, topo


def _latest_in_view(messages: List[Any]) -> Optional[str]:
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


def main_room_due(ctx: Any, signature: str) -> Optional[str]:
    """Check whether ``signature`` is still due against ``ctx.messages`` with zero store reads."""
    if not signature:
        return None
    return signature if _latest_in_view(getattr(ctx, "messages", None) or []) != signature else None


def main_room_part(ctx: Any) -> Tuple[Optional[str], str]:
    """``(part, signature)`` for ``loop_messages.append_context_facts`` (change-only, one topology read)."""
    try:
        tool_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
        metadata = getattr(tool_ctx, "task_metadata", None) or {}
        raw_root = (metadata.get("budget_drive_root") or getattr(tool_ctx, "budget_drive_root", None)
                    or getattr(tool_ctx, "drive_root", None) or getattr(ctx, "drive_root", None))
        root = pathlib.Path(raw_root) if raw_root else None
        eligible, topo = _classify_recipient(ctx, root)
        if not eligible or root is None:
            return None, ""
        snap = main_room_snapshot(root, topology=topo)
        unconf = snap.get("unconfirmed_answers", "0")
        unconf_part = f", unconfirmed_answers={unconf}" if unconf != "0" else ""
        text = (f"{_PREFIX}web_unread={snap['web_unread']}, last_human={snap['last_human']}, "
                f"open_questions={snap['open_questions']}, unanswered_finished={snap['unanswered_finished']}"
                f"{unconf_part}, active_works={snap['active_works']}")
        return main_room_due(ctx, text), text
    except Exception:
        log.debug("Main room state part unavailable for facts row", exc_info=True)
        return None, ""
