"""The correlation outbox: what was sent where, who carries its answer, and where that answer goes.

``correlations.sqlite`` is shared by the server's watcher and by tool calls in worker processes. Every change
is one transactional compare-and-set (``transition``), so a record has one carrier at a time: ``inline``
while the send that made it still waits (until its ``lease``), then ``watcher``; a step whose expected state or
carrier no longer holds writes nothing. A record is saved as ``pending_send`` before any transport runs; one still
``pending_send`` ``RECOVER_SEC`` later (its sender died mid-send) is never resent; an unarmed Codex offer is a
proven refusal, while other sends become ``unknown``.
``pending.flag`` exists while some record is owed anything (a send in flight, a reply, a room delivery), so the
dormant watcher's idle pass is one ``stat``. A change that leaves its record owed sets it inside its own transaction,
before the commit, so no crash between the two leaves an owed record behind a clear flag (a change rolled back leaves
at most a flag the next pass clears). It is cleared only under the database's write lock, which every change also
takes, so a check that saw an older state can never clear it after a newer change. ``begin`` checks earlier letters
under that same lock. Codex can hold a native queue entry and an unclaimed exact-turn offer for different bodies.
An in-flight or uncertain handoff still holds both routes. A Cursor chat holds one open
letter at a time — in flight, of unknown fate within its watch, or waiting, whatever a legacy record's keys say or
fail to say. Send Now can pass watches for its exact live turn and its proven, still-watched chain of interrupted
predecessors (``_cursor_holder``), without changing their reply custody. The hook's waiting slot is created, never
replaced. The hook claims a slot by
renaming it and writes the claim's facts afterwards, so a letter is taken back only by removing its unclaimed slot
(``withdraw_cursor``): a claim, whole or still being written, is the chat's and stays as the hook wrote it. Terminal
records older than 30 days are deleted unless a Codex reply watch still needs their placement evidence. A room notice
the host has not taken yet (``notices.py``) is owed in ``notice``: it holds the flag and goes unsent after 30 days.
"""
from __future__ import annotations

import json
import os
import pathlib
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Optional

from ouroboros.store_access import bounded_wait

from . import common as c

PENDING_SEND, WAITING, POSTING, REPLIED, STEERED, FAILED, EXPIRED, UNKNOWN = (
    "pending_send", "waiting_reply", "reply_to_post", "replied", "steered", "failed", "expired", "unknown")
ACTIVE = frozenset({WAITING, POSTING})  # a carrier still owes these a check or a room delivery
OWED = ACTIVE | {PENDING_SEND}  # what keeps the watcher awake: a send in flight ends ``unknown`` if its sender died
TERMINAL = frozenset({REPLIED, STEERED, FAILED, EXPIRED, UNKNOWN})
RETAIN_SEC = 30 * 86400
RECOVER_SEC = 300  # longer than any transport call; a pending_send this old lost its sender
_SCHEMA = ("CREATE TABLE IF NOT EXISTS corr (corr_id TEXT PRIMARY KEY, state TEXT NOT NULL, carrier TEXT NOT NULL,"
           " updated REAL NOT NULL, data TEXT NOT NULL)")
_INDEX = "CREATE INDEX IF NOT EXISTS corr_state ON corr (state, updated)"  # every pass asks by state, never by id
_NOTICE = ("CREATE TABLE IF NOT EXISTS notice (key TEXT PRIMARY KEY, due REAL NOT NULL, created REAL NOT NULL,"
           " data TEXT NOT NULL)")
ACTIVE_SQL = "SELECT data FROM corr WHERE state IN (?, ?) ORDER BY updated"
PENDING_SQL = "SELECT data FROM corr WHERE state = ?"
_CHAT_KEYS = "json_extract(data, '$.program'), json_extract(data, '$.session_id')"
_CHAT = "(" + _CHAT_KEYS + ") = (?, ?)"
_STEER_TURN = "json_extract(data, '$.pre_send_watermark.steer_turn_id')"
_POSSIBLE_STEER = (f"{_STEER_TURN} IS NOT NULL AND COALESCE(json_extract(data, '$.transport_status'), '') "
                   f"NOT IN ('{c.CURRENT_TURN_UNAVAILABLE}', '{c.FAILED}')")
_STEER_INDEX = (f"CREATE INDEX IF NOT EXISTS corr_steers ON corr ({_CHAT_KEYS}, {_STEER_TURN}) "
                f"WHERE {_POSSIBLE_STEER}")
_HOLD = (f"(state IN ('{PENDING_SEND}', '{UNKNOWN}') OR json_extract(data, '$.transport_status') "
         f"IN ('{c.QUEUED_NEXT_TURN}', '{c.SENT_UNCONFIRMED}')) "
         "AND NOT COALESCE(json_extract(data, '$.pre_send_watermark.took'), 0) "
         "AND NOT COALESCE(json_extract(data, '$.queue_observation.took'), 0)")
_HOLDER_INDEX = f"CREATE INDEX IF NOT EXISTS corr_holders ON corr ({_CHAT_KEYS}, updated) WHERE {_HOLD}"
_ROOM_REF = "'corr_id', corr_id, 'return_to', json_extract(data, '$.return_to')"
# The watcher publishes OFFERED before any payload claim and replaces it with SENT_UNCONFIRMED before a possible
# write. The conservative transport_status is identical in both phases; never use it to infer an open offer alone.
_OPEN_OFFER = (f"state = '{WAITING}' AND json_type(data, '$.codex_offer') IS 'true' "
               f"AND json_type(data, '$.pre_send_watermark.steer_turn_id') IS 'text' AND {_STEER_TURN} IS NOT '' "
               f"AND json_extract(data, '$.status') IS '{c.OFFERED_CURRENT_TURN}' "
               f"AND json_extract(data, '$.transport_status') IS '{c.SENT_UNCONFIRMED}'")
_NATIVE_QUEUE = (f"state NOT IN ('{PENDING_SEND}', '{UNKNOWN}') AND {_STEER_TURN} IS NULL "
                 "AND json_type(data, '$.codex_offer') IS NOT 'true' "
                 f"AND json_extract(data, '$.transport_status') IS '{c.QUEUED_NEXT_TURN}' "
                 "AND json_type(data, '$.native_message_id') IS 'text' "
                 "AND json_extract(data, '$.native_message_id') IS NOT ''")
_BODY = "NULLIF(json_extract(data, '$.body_sha256'), '')"
_DIFFERENT_BODY = f"{_BODY} IS NOT NULL AND :body IS NOT NULL AND {_BODY} IS NOT :body"
_HOLDERS = f"FROM corr WHERE {_CHAT} AND {_HOLD}"
# A native queue may leave evidence in the rollout; the mailbox never creates a native queue entry.
_QUEUE_SCAN = (f"SELECT json_object({_ROOM_REF}, 'state', state, 'pre_send_watermark', "
               "json_extract(data, '$.pre_send_watermark'), 'queue_observation', "
               f"json_extract(data, '$.queue_observation')) {_HOLDERS} AND {_STEER_TURN} IS NULL")
_DISTINCT_QUEUE = f"({_NATIVE_QUEUE} AND {_DIFFERENT_BODY})"
_SCAN_LIMIT = " ORDER BY updated LIMIT ?"
HOLDERS_SQL = _QUEUE_SCAN + _SCAN_LIMIT
# The scan uses positional parameters like the other _rows calls. :body is the third binding here.
_STEER_SCAN = f"{_QUEUE_SCAN} AND NOT {_DISTINCT_QUEUE.replace(':body', '?3')}" + _SCAN_LIMIT
_HOLDER_ROW = (f"SELECT json_object({_ROOM_REF}, 'hold_kind', CASE WHEN {_OPEN_OFFER} THEN 'offer' "
               f"WHEN {_NATIVE_QUEUE} THEN CASE WHEN {_BODY} IS NULL THEN 'queued_body_unknown' ELSE 'queued' END "
               f"ELSE 'unconfirmed' END) FROM corr WHERE ({_CHAT_KEYS}) = ('codex', :sid) AND {_HOLD}")
# An unclaimed offer still waiting for its watcher's next look is bound to its old turn too.
# Leave its withdrawal and notice to that watcher. Never pass an in-flight payload claim.
# :file_id is JSON text: a device or inode can exceed SQLite's integer (Windows, Python 3.12), where binding it raises
# and extracting it alone rounds it to REAL. Both paths in one json_extract keep every digit.
_OLD_OFFER = (f"(state = '{UNKNOWN}' OR (:successor AND {_OPEN_OFFER})) AND json_type(data, '$.codex_offer') IS 'true' "
              f"AND json_type(data, '$.pre_send_watermark.steer_turn_id') IS 'text' AND {_STEER_TURN} IS NOT '' "
              f"AND {_DIFFERENT_BODY} AND ((state = '{UNKNOWN}' AND "
              "COALESCE(julianday(json_extract(data, '$.expires_at')) <= julianday(:now), 0)) "
              f"OR (json_extract(data, '$.transport_status') IS '{c.SENT_UNCONFIRMED}' "
              f"AND :turn IS NOT NULL AND (:lifecycle = 'idle' OR (:lifecycle = 'busy' AND {_STEER_TURN} IS NOT :turn)) "
              "AND :path IS NOT NULL AND json_extract(data, '$.pre_send_watermark.path') IS :path "
              "AND json_extract(data, '$.pre_send_watermark.thread') IS :sid "
              "AND :source IS NOT NULL AND json_extract(data, '$.pre_send_watermark.codex_source') IS :source "
              "AND json_extract(data, '$.workspace_path') IS :workspace "
              "AND :file_id IS NOT NULL AND json_extract(data, '$.pre_send_watermark.file[0]', "
              "'$.pre_send_watermark.file[1]') IS :file_id "
              "AND typeof(:boundary) = 'integer' AND json_type(data, '$.pre_send_watermark.offset') IS 'integer' "
              "AND COALESCE(:boundary >= json_extract(data, '$.pre_send_watermark.offset'), 0)))")
_CODEX_HOLDER_SQL = (f"{_HOLDER_ROW} AND NOT ({_OLD_OFFER}) AND NOT (:steer AND {_DISTINCT_QUEUE}) "
                     f"AND NOT (:defer AND {_OPEN_OFFER} AND {_DIFFERENT_BODY}) ORDER BY updated LIMIT 1")
_CURSOR_EXPIRY = "julianday(json_extract(data, '$.expires_at'))"
_CURSOR_HOLDS = (f"FROM corr WHERE ({_CHAT_KEYS}) = ('cursor', :sid) "
                 f"AND (state IN ('{PENDING_SEND}', '{WAITING}') OR state = '{UNKNOWN}' AND "
                 f"NOT COALESCE({_CURSOR_EXPIRY} <= julianday(:now), 0)) ORDER BY updated")


def _cursor_holder(conn: sqlite3.Connection, sid: str, now_for: str, live_turn: str) -> Optional[dict]:
    """Under begin's write lock, keep every hold outside the unambiguous, backward interruption chain.

    Admission separately checks the live target and native queue. The exact live row places a matching QUEUE or
    INTERRUPTED receipt. Remember that witness even if the watch already saw the turn: a stale observation can
    still overwrite the watch's placement. Older watches need their own placement; the interrupt target and successor
    identify the link, without changing reply custody.
    """
    args = {"sid": sid, "now": now_iso()}
    if not now_for or live_turn and live_turn != now_for:
        held = conn.execute(f"SELECT json_object({_ROOM_REF}) {_CURSOR_HOLDS} LIMIT 1", args).fetchone()
        return json.loads(held[0]) if held else None

    holders, by_turn = {}, {}
    for data, live in conn.execute(f"SELECT data, {_CURSOR_EXPIRY} > julianday(:now) {_CURSOR_HOLDS}", args):
        row = json.loads(data)
        holders[row["corr_id"]] = row
        mark = row.get("pre_send_watermark")
        turn = mark.get("sent_turn_id") if isinstance(mark, dict) else None
        if live and row["state"] == WAITING and not row.get("via_hook") and isinstance(turn, str) and turn:
            by_turn.setdefault(turn, []).append(row)

    target, newer, placed_here = now_for, float("inf"), None
    while holders and len(matches := by_turn.pop(target, ())) == 1:
        row = matches[0]
        previous, mark, created = row.get("send_now_for"), row["pre_send_watermark"], row.get("created")
        if type(created) not in (int, float) or not created < newer:
            break  # not a strictly older reservation
        how = row.get("delivered_as")
        ordinary = previous in (None, "") and how == c.QUEUE_DELIVERY
        # SendAction can race the end of its target and receive QUEUE. A fresh placement
        # starts a new chain; that receipt cannot establish an interruption of the old target.
        queued_start = (how == c.QUEUE_DELIVERY and row.get("turn_effect") == "queued"
                        and isinstance(previous, str) and bool(previous) and previous != target
                        and (target == now_for == live_turn or row.get("cursor_placed_turn") == target))
        interrupted = (isinstance(previous, str) and bool(previous) and previous != target
                       and how == c.INTERRUPTED_DELIVERY and row.get("turn_effect") == "interrupted")
        if not (ordinary or queued_start or interrupted):
            break
        placed = row.get("cursor_placed_turn") == target or (row.get("status") == c.DELIVERED_WAITING
                 and mark.get("ran") == target and mark.get("took") is True)
        if target == now_for == live_turn:
            if row.get("cursor_placed_turn") != target:
                placed_here = row["corr_id"]
        elif not placed and not (ordinary and target == now_for):
            break
        holders.pop(row["corr_id"])
        if not interrupted:
            break  # a QUEUE receipt has no proven parent
        target, newer = previous, created
    held = next(iter(holders.values()), None)
    if held is None and placed_here is not None:
        # This write and the new reservation commit together; transition() later merges into the latest row.
        conn.execute("UPDATE corr SET data = json_set(data, '$.cursor_placed_turn', ?) WHERE corr_id = ?",
                     (live_turn, placed_here))
    return {"corr_id": held["corr_id"], "return_to": held.get("return_to")} if held else None


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_corr_id() -> str:
    return "dag-" + uuid.uuid4().hex[:12]


def unproved_reply(record: dict) -> dict:
    """Withhold earlier replies without the current sole-input proof; keep the original for history.
    Earlier Codex and Cursor proofs missed peer tool inputs and answered cards respectively."""
    expected = c.REPLY_PROOFS.get(record.get("program"))
    history = ("reply_text", "late_report", "post_body", "delivered_by", "pointer", "late_delivery", "reply_delivered_at")
    if expected is None or record.get("proof") == expected:
        return {}
    if record.get("state") not in (POSTING, REPLIED) and not any(record.get(key) for key in history):
        return {}
    return {"state": FAILED, "status": c.REPLY_AMBIGUOUS, **dict.fromkeys(history),
            "unproved": {key: record[key] for key in ("state", "status", "last_error", "proof", *history)
                         if record.get(key) not in (None, "")},
            "last_error": "an earlier version kept an answer without proving its turn was on this letter alone; "
                          "that answer is withheld from this read; nothing is replayed"}


def ungranted_sidecar(record: dict) -> dict:
    """A lost sidecar receipt without a grant is conclusive only once pending_send closes.
    Authority._grant_letter requires that state and commits granted_at before it can say yes."""
    if (record.get("state") == WAITING and record.get("program") == "antigravity"
            and record.get("transport_status") == c.SENT_UNCONFIRMED and record.get("authority_epoch")
            and not record.get("granted_at") and not c.letter_taken(record)):
        return {"state": FAILED, "status": c.FAILED, "lease": 0,
                "last_error": "The Antigravity sidecar never got permission to launch this send."}
    return {}


def answer_line(record: dict) -> str:
    """The passive line about a kept answer: which chat, which letter and what the owner does next, never its text."""
    return (f"{c.DISPLAY.get(record.get('program', ''), 'A desktop agent')} chat "
            f"{c.short_id(record.get('session_id', ''))} answered Ouroboros letter {record['corr_id']}. The answer is "
            "kept: ask Ouroboros in this room to show it.")[:400]


def _ending_line(before: str, record: dict) -> tuple[str, str]:
    """The key and text of the line a letter's room is owed by the write that ends it, or two empty strings: an answer
    kept for reading, or a watch that ended with no take confirmed. A Codex offer has its placement line instead, a
    refused send only its own result."""
    ref, state = record["corr_id"], record["state"]
    if state == REPLIED:
        kept = record.get("delivered_by") == "kept_for_read" and (
            before == WAITING or before == POSTING and record.get("late_report"))
        return (f"peer-reply:{ref}", answer_line(record)) if kept else ("", "")
    fate = c.letter_fate(record) if before in (PENDING_SEND, WAITING) and state in TERMINAL else ""
    if record.get("codex_offer") or fate not in (c.WATCH_ENDED, c.NOT_DELIVERED):
        return "", ""
    fact = (f"did not get Ouroboros letter {ref}: it was never handed over and no longer waits"
            if fate == c.NOT_DELIVERED else
            f"never confirmed that it took Ouroboros letter {ref}, and the watch on it has ended")
    return f"peer-untaken:{ref}", (
        f"{c.DISPLAY.get(record.get('program', ''), 'A desktop agent')} chat "
        f"{c.short_id(record.get('session_id', ''))} {fact}. It was not sent again. If something depends on it, ask "
        "Ouroboros in this room to check.")[:400]


class Outbox:
    tells_rooms = False  # set by a service whose host takes room notices: a letter's last write then owes its line

    def __init__(self, state_dir: Any) -> None:
        self.root = pathlib.Path(state_dir)
        self.db = self.root / "correlations.sqlite"
        self.flag = self.root / "pending.flag"
        self.cursor_inbox = self.root / "cursor_inbox"

    def _connect(self) -> sqlite3.Connection:
        if not self.db.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            os.close(os.open(self.db, os.O_WRONLY | os.O_CREAT, 0o600))  # other programs' words: owner-only
        conn = sqlite3.connect(self.db, timeout=bounded_wait(15.0), isolation_level=None)
        try:
            # Ask the opened file, even after replacement. A ready database needs no DDL or journal switch.
            if conn.execute("SELECT count(*) FROM sqlite_master WHERE name IN "
                            "('corr','corr_state','corr_holders','corr_steers','notice')").fetchone()[0] != 5:
                # Keep the existing journal. A new file uses SQLite's default even on an unknown volume.
                for statement in (_SCHEMA, _INDEX, _HOLDER_INDEX, _STEER_INDEX, _NOTICE):
                    conn.execute(statement)
            return conn
        except BaseException:
            conn.close()
            raise

    def _rows(self, sql: str, args: Iterable = ()) -> list[dict]:
        conn = self._connect()
        try:
            return [json.loads(data) for (data,) in conn.execute(sql, tuple(args))]
        finally:
            conn.close()

    def get(self, corr_id: str) -> Optional[dict]:
        found = self._rows("SELECT data FROM corr WHERE corr_id = ?", (str(corr_id or ""),))
        return found[0] if found else None

    def begin(self, *, check_queue: bool = False, **fields: Any) -> dict:
        """Save ``pending_send`` before a transport is called. For a Codex thread or a Cursor chat (``_cursor_holder``),
        check and insert under one write lock. A different correction can pass a comparable native queue receipt;
        an explicit deferral or a proven later turn can pass an unclaimed offer. Unknown handoffs hold repeats and other
        bodies until expiry or evidence of another turn."""
        record = {"corr_id": fields.pop("corr_id", None) or new_corr_id(), **fields, "state": PENDING_SEND,
                  "carrier": "inline", "created_at": now_iso(), "created": time.time()}
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if check_queue:
                sid = record.get("session_id")
                if record.get("program") == "cursor":
                    held = _cursor_holder(conn, sid, str(record.get("send_now_for") or ""),
                                          (record.get("pre_send_watermark") or {}).get("running_turn_id", ""))
                else:
                    mark = record.get("pre_send_watermark") or {}
                    direct = mark.get("steer_turn_id")
                    successor = bool(direct and record.get("codex_offer") is True and mark.get("thread") == sid
                                     and direct == mark.get("live_turn_id") and mark.get("lifecycle") == "busy")
                    file = mark.get("file")
                    known = isinstance(file, list) and len(file) == 3 and all(type(part) is int for part in file[:2])
                    held = conn.execute(_CODEX_HOLDER_SQL, {"sid": sid, "body": record.get("body_sha256") or None,
                        "turn": mark.get("live_turn_id") or None, "lifecycle": mark.get("lifecycle") or "",
                        "boundary": mark.get("boundary_offset"), "path": mark.get("path") or None,
                        "workspace": record.get("workspace_path"), "source": mark.get("codex_source"),
                        "file_id": json.dumps(file[:2], separators=(",", ":")) if known else None,
                        "now": now_iso(), "steer": bool(direct), "successor": successor,
                        "defer": not direct and record.get("delivery") == c.NEXT_TURN}).fetchone()
                    held = json.loads(held[0]) if held else None
                if held:
                    conn.execute("ROLLBACK")
                    return held
            conn.execute("INSERT INTO corr VALUES (?, ?, ?, ?, ?)", (record["corr_id"], PENDING_SEND, "inline",
                                                                    time.time(), json.dumps(record, ensure_ascii=False)))
            self.flag.touch()  # owed before it commits: a crash right after the commit still leaves the watcher awake
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        return record

    def transition(self, corr_id: str, *, states: Optional[Iterable[str]] = None, by: Optional[str] = None,
                   where: Optional[Callable[[dict], bool]] = None, watcher_notice: str = "",
                   before_commit: Optional[Callable[[dict], None]] = None, **changes: Any) -> Optional[dict]:
        """Apply ``changes`` only while the record is in one of ``states``, carried ``by`` that carrier and ``where``
        holds for it (each when given); the new record, or None if someone else moved it. A fact and the room's
        line about it (``watcher_notice``, ``_ending_line``) commit together; a line waits while the sender may still
        report the fact itself. A grant's final check can still roll the write back before COMMIT."""
        conn = self._connect()
        try:
            if before_commit:
                conn.execute(f"PRAGMA busy_timeout = {int(1000 * bounded_wait(15.0))}")
            # In a rollback journal a reader can block COMMIT. Wait for it before admission, within
            # the request's remaining budget. In WAL, EXCLUSIVE takes the same lock as IMMEDIATE.
            conn.execute("BEGIN EXCLUSIVE" if before_commit else "BEGIN IMMEDIATE")
            if before_commit:
                conn.execute("PRAGMA busy_timeout = 0")  # never wait on a reader after checking authority
            row = conn.execute("SELECT data FROM corr WHERE corr_id = ?", (corr_id,)).fetchone()
            record = json.loads(row[0]) if row else None
            if record is None or (states is not None and record.get("state") not in set(states)) \
                    or (by is not None and record.get("carrier") != by) or (where is not None and not where(record)):
                conn.execute("ROLLBACK")
                return None
            before, inline_until = str(record.get("state")), float(record.get("lease") or 0)
            record = {**record, **changes, "updated_at": now_iso()}
            if before == PENDING_SEND:  # decide against the same row and under the same lock as a racing grant
                record.update(ungranted_sidecar(record))
            conn.execute("UPDATE corr SET state = ?, carrier = ?, updated = ?, data = ? WHERE corr_id = ?",
                         (record["state"], record["carrier"], time.time(), json.dumps(record, ensure_ascii=False),
                          corr_id))
            room, key, line = record.get("return_to") or {}, f"peer-placement:{corr_id}", watcher_notice
            if not line and self.tells_rooms:
                key, line = _ending_line(before, record)
                if before == PENDING_SEND:  # no lease yet: its sender reports until ``recover`` would call it dead
                    inline_until = float(record.get("created") or 0) + RECOVER_SEC
            if line and room and "local" not in room:
                wait = max(0, inline_until - time.time()) if record["carrier"] == "inline" else 0
                self._insert_notice(conn, key, wait, {
                    "text": line, "return_to": room, "origin_task_id": record.get("origin_task_id"),
                    "call_ref": record.get("call_ref"), **({} if watcher_notice else {"corr_id": corr_id})})
            if record["state"] in OWED:
                self.flag.touch()  # before the commit, as in ``begin``
            if before_commit:
                before_commit(record)
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        if record["state"] not in OWED:
            self.sync_flag()
        return record

    def active(self) -> list[dict]:
        return self._rows(ACTIVE_SQL, tuple(ACTIVE))

    def queue_holders(self, session_id: str, limit: int, *, steer_body_sha256: Optional[str] = None) -> list[dict]:
        """Same native eligibility as begin for a steer; don't spend its read budget on a proven different letter."""
        if steer_body_sha256:
            return self._rows(_STEER_SCAN, ("codex", session_id, steer_body_sha256, limit))
        return self._rows(HOLDERS_SQL, ("codex", session_id, limit))

    def codex_reply_conflict(self, record: dict, turn_id: str) -> str:
        """Read only whether another offer could have added input to the completed thread+turn.

        The offer's reservation precedes any release of text; even a lost ACK is not proof of non-delivery.
        Read the reply watch and the conflicting offers in one snapshot: a finished watch may let GC remove
        its evidence between a passive reader's first look and this check.
        """
        pending = f"(state = '{PENDING_SEND}' OR (state = '{WAITING}' AND json_type(data, '$.codex_offer') IS 'true'))"
        found = self._rows(
            f"SELECT json_object('state', (SELECT CASE WHEN {pending} THEN ? ELSE state END AS evidence "
            f"FROM corr WHERE {_CHAT} AND {_STEER_TURN} = ? AND {_POSSIBLE_STEER} AND corr_id != ? "
            "ORDER BY evidence = ? LIMIT 1)) "
            "FROM corr WHERE corr_id = ? AND state = ?",
            (PENDING_SEND, "codex", record["session_id"], turn_id, record["corr_id"], PENDING_SEND,
             record["corr_id"], WAITING))
        if not found:
            return "unconfirmed"
        state = found[0]["state"]
        return "attribution_pending" if state == PENDING_SEND else "ambiguous" if state else ""

    def advance_queue(self, corr_id: str, prior: Optional[dict], mark: dict) -> None:
        """Compare-and-set only the separate queue observation. Never change the watcher's cursor, the record's
        outcome, or ``updated`` (and never recreate a pruned record)."""
        conn = self._connect()
        try:
            conn.execute("UPDATE corr SET data = json_set(data, '$.queue_observation', json(?)) "
                         "WHERE corr_id = ? AND state != ? AND json_extract(data, '$.queue_observation') IS json(?)",
                         (json.dumps(mark, ensure_ascii=False), corr_id, PENDING_SEND,
                          json.dumps(prior, ensure_ascii=False) if prior is not None else None))
        finally:
            conn.close()

    def pending(self) -> list[dict]:
        return self._rows(PENDING_SQL, (PENDING_SEND,))

    def record_codex_placement(self, record: dict, expected: str, where: Callable[[dict], bool], outcome: str, *,
                               notify: bool, **changes: Any) -> Optional[dict]:
        """Settle one exact phase with its keyed notice, due after a still-live inline sender's lease."""
        ref, notice = record["corr_id"], ""
        if notify:
            fact = {c.CURRENT_TURN_UNAVAILABLE: "did not reach the selected turn. The offer is closed; "
                                                "nothing was queued.",
                    c.SENT_UNCONFIRMED: "may have reached the selected turn. Confirmation was lost. Do not resend it.",
                    c.DELIVERED_STEERED: "was acknowledged in its original turn. This does not confirm a change in the "
                                         "agent's actions."}[outcome]
            notice = f"Codex chat {c.short_id(record.get('session_id', ''))}: letter {ref} {fact}"
        changes.update(status=outcome, transport_status=outcome, lease=0)
        if record.get("carrier") == "inline":
            ended = self.transition(ref, states={expected}, by="inline", watcher_notice=notice,
                                    where=lambda row: where(row) and float(row.get("lease") or 0) > time.time(),
                                    **changes)
            if ended is not None:
                return ended
        # Settlement can beat the first due look after expiry. Move custody with the fact, never with a resend.
        return self.transition(ref, states={expected}, where=where, carrier="watcher", watcher_notice=notice, **changes)

    def refuse_codex_setup(self, record: dict, reason: str, *, notify: bool) -> Optional[dict]:
        """Close only this unarmed reservation. An already armed offer owns its outcome."""
        digest = (record.get("pre_send_watermark") or {}).get("letter_sha256")

        def same_setup(row: dict) -> bool:
            return (_unarmed_codex_offer(row)
                    and (row.get("pre_send_watermark") or {}).get("letter_sha256") == digest)

        if record.get("state") != PENDING_SEND or not same_setup(record):
            return None
        return self.record_codex_placement(record, PENDING_SEND, same_setup, c.CURRENT_TURN_UNAVAILABLE,
                                           notify=notify, state=FAILED, last_error=reason)

    def recover(self, *, now: Optional[float] = None, notify: bool = False) -> int:
        """Settle stale ``pending_send`` rows without replay. Only an unarmed Codex offer proves no handoff."""
        cutoff = (now or time.time()) - RECOVER_SEC
        stale = [r for r in self.pending() if float(r.get("created") or 0) < cutoff]
        for record in stale:
            if _unarmed_codex_offer(record):
                self.refuse_codex_setup(record, "the sender stopped before the watcher armed the offer; "
                                               "nothing was handed over", notify=notify)
            else:
                self.transition(record["corr_id"], states={PENDING_SEND}, state=UNKNOWN, status="unknown",
                                last_error="the sender stopped before its outcome was recorded; not resent")
        return len(stale)

    def compact(self, *, now: Optional[float] = None) -> int:
        """Age out terminal records; a not-yet-settled Codex reply may still need its thread's steer evidence."""
        conn = self._connect()
        try:
            conn.execute(
                f"DELETE FROM corr WHERE state IN ({','.join('?' * len(TERMINAL))}) AND updated < ? "
                f"AND NOT (json_extract(data, '$.program') IS 'codex' AND {_POSSIBLE_STEER} AND EXISTS ("
                "SELECT 1 FROM corr AS awaiting WHERE awaiting.state = ? "
                "AND json_extract(awaiting.data, '$.program') = 'codex' "
                "AND json_extract(awaiting.data, '$.pre_send_watermark.steer_turn_id') IS NULL "
                "AND json_extract(awaiting.data, '$.session_id') = json_extract(corr.data, '$.session_id')))",
                (*sorted(TERMINAL), (now or time.time()) - RETAIN_SEC, WAITING))
            conn.execute("DELETE FROM notice WHERE created < ?", ((now or time.time()) - RETAIN_SEC,))
            return int(conn.execute("SELECT COUNT(*) FROM corr").fetchone()[0])
        finally:
            conn.close()

    def sync_flag(self) -> None:
        """The flag follows the records, decided and written while no change can land in between (a change that leaves
        nothing owed runs this after its commit, so the last one to run saw the newest state)."""
        conn = self._connect()
        try:
            def owed():
                return conn.execute(f"SELECT 1 FROM corr WHERE state IN ({','.join('?' * len(OWED))}) "
                                    "UNION ALL SELECT 1 FROM notice LIMIT 1", tuple(OWED)).fetchone()

            if self.flag_mtime() and owed():
                return  # a writer that ends the last obligation runs its own sync after commit
            conn.execute("BEGIN IMMEDIATE")
            try:
                if not owed():
                    self.flag.unlink(missing_ok=True)
                elif not self.flag_mtime():
                    self.flag.touch()
            finally:
                conn.execute("ROLLBACK")
        finally:
            conn.close()

    def flag_mtime(self) -> int:
        try:
            return self.flag.stat().st_mtime_ns
        except OSError:
            return 0

    # -- room notices the host has not taken yet (``notices.py``) ------------------------------------------------
    def _insert_notice(self, conn: sqlite3.Connection, key: str, wait: float, row: dict) -> None:
        conn.execute("INSERT OR IGNORE INTO notice VALUES (?, ?, ?, ?)", (
            key, time.time() + wait, time.time(), json.dumps({"key": key, **row}, ensure_ascii=False)))
        self.flag.touch()  # owed before it commits, as in ``begin``

    def owe_notice(self, key: str, wait: float, **row: Any) -> dict:
        """Write a room notice down as owed, due ``wait`` seconds on (its writer tries it at once), and return it as
        it is kept: a key already owed keeps the room and text it was first written with, and those are sent."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            self._insert_notice(conn, key, wait, row)
            kept = json.loads(conn.execute("SELECT data FROM notice WHERE key = ?", (key,)).fetchone()[0])
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        return kept

    def due_notices(self, *, now: Optional[float] = None) -> list[dict]:
        return self._rows("SELECT data FROM notice WHERE due <= ? ORDER BY created", (now or time.time(),))

    def end_notice(self, key: str, *, wait: Optional[float] = None) -> None:
        """Put an owed notice off by ``wait`` seconds, or without one forget it (acknowledged, or refused for good)."""
        conn = self._connect()
        try:
            if wait is None:
                conn.execute("DELETE FROM notice WHERE key = ?", (key,))
            else:
                conn.execute("UPDATE notice SET due = ? WHERE key = ?", (time.time() + wait, key))
        finally:
            conn.close()
        if wait is None:
            self.sync_flag()

    # -- Cursor next-turn inbox (written here, claimed by hooks/cursor_hook.py) -------------------------------
    def _slot(self, session_id: str, suffix: str = "") -> pathlib.Path:
        return self.cursor_inbox / f"{_safe(session_id)}{suffix}.json"

    def enqueue_cursor(self, session_id: str, record: dict) -> Optional[pathlib.Path]:
        """The chat's one waiting letter, or None while it holds another (waiting or claimed): sends racing for one
        chat are decided under the outbox's write lock, and the slot is created, never replaced."""
        self.cursor_inbox.mkdir(parents=True, exist_ok=True)
        path = self._slot(session_id)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if self.cursor_pending(session_id, held=True):
                    return None
                _private_create(path, json.dumps(record, ensure_ascii=False))
            finally:
                conn.execute("ROLLBACK")
        except FileExistsError:  # a slot the hook put back between our two looks
            return None
        finally:
            conn.close()
        return path

    def cursor_pending(self, session_id: str, *, held: bool = False) -> bool:
        """An unclaimed slot or a live claim holds the chat; an expired one is removed and no longer does. A claim
        whose letter's record still waits keeps the chat, and its observation, past its window: only the watcher's
        last look ends that letter (and then removes them), so a later send never takes its answer away. Swept under
        the outbox's write lock, which a new slot is created under (``held``: the caller's own transaction has it), so
        a slot removed is never one another sender created after the look."""
        if not held:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    return self.cursor_pending(session_id, held=True)
                finally:
                    conn.execute("ROLLBACK")
            finally:
                conn.close()
        busy = False
        for suffix in ("", ".taken"):
            queued = read_json(self._slot(session_id, suffix))
            if queued is None:
                continue
            corr_id = str(queued.get("corr_id") or "")
            if float(queued.get("expires_at") or 0) >= time.time() \
                    or (suffix and (self.get(corr_id) or {}).get("state") in (PENDING_SEND, WAITING)):
                busy = True
            elif suffix:
                self.drop_cursor(session_id, corr_id)
            else:  # only the unclaimed slot: a hook that took it after our look holds a live claim we never remove
                self._drop_unclaimed(session_id, corr_id)
        return busy

    def _drop_unclaimed(self, session_id: str, corr_id: str) -> None:
        """Remove ``corr_id``'s unclaimed slot, nothing else. A plain file step, safe inside a caller's transaction."""
        path = self._slot(session_id)
        if (read_json(path) or {}).get("corr_id") == corr_id:
            try:
                path.unlink()
            except OSError:  # a hook's rename took it in between (or a Windows reader holds it): the claim stays
                pass

    def cursor_claim(self, session_id: str, corr_id: str) -> tuple[Optional[dict], dict]:
        """``(claim, observation)`` the hook recorded for ``corr_id``: the claim names the generation that took our
        letter; the observation is the first stop after it, ``{generation, loop, status}`` (no words of any turn)."""
        claim = read_json(self._slot(session_id, ".taken"))
        if not claim or claim.get("corr_id") != corr_id:
            return None, {}
        return claim, read_json(self._slot(session_id, ".obs")) or {}

    def cursor_slot(self, session_id: str, *, claimed: bool = False) -> Optional[dict]:
        """The chat's unclaimed letter as queued (its ``corr_id`` among the rest), or with ``claimed`` the one a
        hook took; None when there is none."""
        return read_json(self._slot(session_id, ".taken" if claimed else ""))

    def cursor_letter(self, session_id: str, corr_id: str) -> tuple[str, Optional[dict], dict]:
        """Where ``corr_id`` is now: ``("queued", None, {})`` in its unclaimed slot, ``("claimed", claim,
        observation)`` once a hook took it, ``("lost", None, {})`` when neither names it. The hook's rename, and the
        put-back of a slot it took for another letter, land between two looks, so each place is looked at twice
        before a letter counts as lost. A place that cannot be read may still hold it: that raises, and the letter
        is looked at again."""
        for _ in range(2):
            claim, seen = self.cursor_claim(session_id, corr_id)
            if claim is not None:
                return "claimed", claim, seen
            if (self.cursor_slot(session_id) or {}).get("corr_id") == corr_id:
                return "queued", None, {}
        if self._may_hold(session_id, corr_id):
            raise OSError("the chat's letter slot could not be read")
        return "lost", None, {}

    def _may_hold(self, session_id: str, corr_id: str) -> bool:
        """Whether a slot or claim names the letter or cannot be read: only an absent file, or another's, rules it out."""
        return any(_slot_ref(self._slot(session_id, suffix)) in (None, corr_id) for suffix in ("", ".taken"))

    def withdraw_cursor(self, session_id: str, corr_id: str) -> bool:
        """Take ``corr_id`` back before any hook has it: remove its unclaimed slot. True when no hook holds the letter
        and none can take it any more; False when a claim names it (with or without its facts yet) or the slot could
        not be read or removed. A claim is never touched here: a claimed letter is the chat's. Decided under the outbox's
        write lock, which a new slot is created under, so the slot removed is the one looked at."""
        slot, taken = self._slot(session_id), self._slot(session_id, ".taken")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for _ in range(2):  # twice, for a hook that puts back a slot it took for another letter
                    if (read_json(slot) or {}).get("corr_id") == corr_id:
                        try:
                            slot.unlink()
                        except FileNotFoundError:  # a hook's rename took it between the look and the removal
                            pass
                        except OSError:  # still there (a reader holds it open on Windows): not withdrawn this time
                            return False
                        else:
                            return True
                    if (read_json(taken) or {}).get("corr_id") == corr_id:
                        return False
                return not self._may_hold(session_id, corr_id)
            finally:
                conn.execute("ROLLBACK")
        finally:
            conn.close()

    def drop_cursor(self, session_id: str, corr_id: str) -> None:
        """Forget a letter that is over (answered, failed, expired): its slot, its claim and the claim's
        observations. A letter that may still be with the chat is taken back by ``withdraw_cursor`` instead."""
        for suffix in ("", ".taken"):
            path = self._slot(session_id, suffix)
            if (read_json(path) or {}).get("corr_id") == corr_id:
                path.unlink(missing_ok=True)
                if suffix:
                    self._slot(session_id, ".obs").unlink(missing_ok=True)

    def drop_unclaimed_cursor(self, epoch: str = "") -> list[str]:
        """Withdraw every letter no hook has claimed yet (a claimed one is already the chat's), only those queued
        under ``epoch`` when one is named; returns their refs."""
        refs = []
        for path in sorted(self.cursor_inbox.glob("*.json")) if self.cursor_inbox.is_dir() else []:
            if path.name.endswith((".taken.json", ".obs.json")):
                continue
            queued = read_json(path) or {}
            if epoch and queued.get("epoch") != epoch:
                continue
            refs.append(str(queued.get("corr_id") or ""))
            path.unlink(missing_ok=True)
        return refs

    def drop_all_cursor(self) -> int:
        """Withdraw every waiting Cursor letter (the person disabled the hook); returns how many files went."""
        removed = 0
        for path in self.cursor_inbox.glob("*.json") if self.cursor_inbox.is_dir() else []:
            path.unlink(missing_ok=True)
            removed += 1
        return removed


def _unarmed_codex_offer(record: dict) -> bool:
    return (record.get("program") == "codex" and record.get("codex_offer") is True
            and record.get("authority_epoch") in (None, ""))


def read_json(path: pathlib.Path) -> Optional[dict]:
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _slot_ref(path: pathlib.Path) -> Optional[str]:
    """Which letter a Cursor slot file names: '' for no file, None for one that cannot be read."""
    try:
        ref = json.loads(path.read_text("utf-8")).get("corr_id")
        return ref if isinstance(ref, str) and ref else None
    except FileNotFoundError:
        return ""
    except (OSError, ValueError, AttributeError):
        return None


def _private_create(path: pathlib.Path, text: str) -> None:
    """An owner-only (0600) file appearing whole, only where none exists (FileExistsError otherwise, nothing
    replaced): these files hold other programs' words. Windows' rename already refuses an existing target and needs
    no hard links (FAT, some shares); elsewhere a hard link does that."""
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)
    try:
        (os.rename if os.name == "nt" else os.link)(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _safe(value: str) -> str:
    return "".join(ch for ch in str(value) if ch.isalnum() or ch in "-_")[:128] or "unknown"


def expired(record: dict, *, now: Optional[float] = None) -> bool:
    try:
        return datetime.fromisoformat(str(record.get("expires_at"))).timestamp() < (now or time.time())
    except ValueError:
        return False
