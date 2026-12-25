"""The correlation outbox: what was sent where, who carries its answer, and where that answer goes.

``correlations.sqlite`` (WAL) is shared by the server's watcher and by tool calls in worker processes. Every change
is one ``BEGIN IMMEDIATE`` compare-and-set (``transition``), so a record has one carrier at a time: ``inline``
while the send that made it still waits (until its ``lease``), then ``watcher``; a step whose expected state or
carrier no longer holds writes nothing. A record is saved as ``pending_send`` before any transport runs; one still
``pending_send`` ``RECOVER_SEC`` later (its sender died mid-send) becomes ``unknown`` and is never resent.
``pending.flag`` exists while some record is owed anything (a send in flight, a reply, a room delivery), so the
dormant watcher's idle pass is one ``stat``. A change that leaves its record owed sets it inside its own transaction,
before the commit, so no crash between the two leaves an owed record behind a clear flag (a change rolled back leaves
at most a flag the next pass clears). It is cleared only under the database's write lock, which every change also
takes, so a check that saw an older state can never clear it after a newer change. A send can have ``begin`` test
the earlier letters to its chat under that same lock (a Codex thread takes one at a time), so of two processes
sending at once only one begins. A Cursor chat holds one open
letter at a time — in flight, of unknown fate within its watch, or waiting, whatever a legacy record's keys say or
fail to say (``_CURSOR_HOLD``); a letter sent now passes only the earlier ordinary one whose receipt named the very
turn it interrupts. The hook's one waiting slot is created, never replaced. The hook claims a slot by
renaming it and writes the claim's facts afterwards, so a letter is taken back only by removing its unclaimed slot
(``withdraw_cursor``): a claim, whole or still being written, is the chat's and stays as the hook wrote it. Terminal
records older than 30 days are deleted. A room notice the host has not taken yet (``notices.py``) is owed in the
same file, in ``notice``: it holds the flag like a record and goes unsent after the same 30 days.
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

from . import common as c

PENDING_SEND, WAITING, POSTING, REPLIED, FAILED, EXPIRED, UNKNOWN = (
    "pending_send", "waiting_reply", "reply_to_post", "replied", "failed", "expired", "unknown")
ACTIVE = frozenset({WAITING, POSTING})  # a carrier still owes these a check or a room delivery
OWED = ACTIVE | {PENDING_SEND}  # what keeps the watcher awake: a send in flight ends ``unknown`` if its sender died
TERMINAL = frozenset({REPLIED, FAILED, EXPIRED, UNKNOWN})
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
_HOLD = (f"(state IN ('{PENDING_SEND}', '{UNKNOWN}') OR json_extract(data, '$.transport_status') "
         f"IN ('{c.QUEUED_NEXT_TURN}', '{c.SENT_UNCONFIRMED}')) "
         "AND NOT COALESCE(json_extract(data, '$.pre_send_watermark.took'), 0) "
         "AND NOT COALESCE(json_extract(data, '$.queue_observation.took'), 0)")
_HOLDER_INDEX = f"CREATE INDEX IF NOT EXISTS corr_holders ON corr ({_CHAT_KEYS}, updated) WHERE {_HOLD}"
_ROOM_REF = "'corr_id', corr_id, 'return_to', json_extract(data, '$.return_to')"
_HOLDERS = f"FROM corr WHERE {_CHAT} AND {_HOLD} ORDER BY updated"
HOLDERS_SQL = (f"SELECT json_object({_ROOM_REF}, 'state', state, 'pre_send_watermark', "
               "json_extract(data, '$.pre_send_watermark'), 'queue_observation', "
               f"json_extract(data, '$.queue_observation')) {_HOLDERS} LIMIT ?")
FIRST_HOLDER_SQL = f"SELECT json_object({_ROOM_REF}) {_HOLDERS} LIMIT 1"
# Only the exact receipt of an ordinary letter running now permits Send Now beside it. SQLite IS (not =) keeps
# a waiting record with a missing ID or delivery mode in the result. Unknown sends hold until proven expired.
_CURSOR_HOLD = (f"(state IN ('{PENDING_SEND}', '{WAITING}') OR state = '{UNKNOWN}' AND "
                "NOT COALESCE(julianday(json_extract(data, '$.expires_at')) <= julianday(:now), 0)) "
                f"AND NOT (:now_for != '' AND state = '{WAITING}' "
                "AND COALESCE(json_extract(data, '$.send_now_for'), '') = '' "
                "AND json_extract(data, '$.delivered_as') IS :queue "
                "AND json_extract(data, '$.pre_send_watermark.sent_turn_id') IS :now_for)")
CURSOR_HOLDER_SQL = (f"SELECT json_object({_ROOM_REF}) FROM corr WHERE json_extract(data, '$.program') = 'cursor' "
                     f"AND json_extract(data, '$.session_id') = :sid AND {_CURSOR_HOLD} ORDER BY updated LIMIT 1")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_corr_id() -> str:
    return "dag-" + uuid.uuid4().hex[:12]


def unproved_reply(record: dict) -> dict:
    """Withhold old answers and their delivery claims without losing their history. Codex already checked for a
    sole input when it introduced proof; Cursor's earlier ``turn`` proof could still certify a shared answer."""
    program, proof = record.get("program"), record.get("proof")
    legacy = (program == "codex" and not proof) or (program == "cursor" and proof != c.CURSOR_REPLY_PROOF)
    answer = ("reply_text", "late_report", "post_body")
    if not legacy or not any(record.get(key) for key in answer):
        return {}
    history = (*answer, "delivered_by", "pointer", "late_delivery", "reply_delivered_at")
    return {"state": FAILED, "status": c.REPLY_AMBIGUOUS, **dict.fromkeys(history),
            "unproved": {key: record[key] for key in ("state", "status", "last_error", "proof", *history)
                         if record.get(key) not in (None, "")},
            "last_error": "an earlier version kept an answer without proving its turn was on this letter alone; "
                          "that answer is withheld from this read; nothing is replayed"}


class Outbox:
    def __init__(self, state_dir: Any) -> None:
        self.root = pathlib.Path(state_dir)
        self.db = self.root / "correlations.sqlite"
        self.flag = self.root / "pending.flag"
        self.cursor_inbox = self.root / "cursor_inbox"

    def _connect(self) -> sqlite3.Connection:
        if not self.db.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            os.close(os.open(self.db, os.O_WRONLY | os.O_CREAT, 0o600))  # other programs' words: owner-only
        conn = sqlite3.connect(self.db, timeout=15.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(_SCHEMA)
        conn.execute(_INDEX)
        conn.execute(_HOLDER_INDEX)
        conn.execute(_NOTICE)
        return conn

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
        """Save ``pending_send`` before a transport is called. For a Codex thread or a Cursor chat (``_CURSOR_HOLD``),
        check the earlier possible holder and insert under one write lock: of two senders to it only one begins."""
        record = {"corr_id": fields.pop("corr_id", None) or new_corr_id(), **fields, "state": PENDING_SEND,
                  "carrier": "inline", "created_at": now_iso(), "created": time.time()}
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if check_queue:
                sid = record.get("session_id")
                held = conn.execute(CURSOR_HOLDER_SQL, {
                    "sid": sid, "now": now_iso(), "now_for": str(record.get("send_now_for") or ""),
                    "queue": c.QUEUE_DELIVERY}).fetchone() if record.get("program") == "cursor" else \
                    conn.execute(FIRST_HOLDER_SQL, ("codex", sid)).fetchone()
                if held:
                    conn.execute("ROLLBACK")
                    return json.loads(held[0])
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
                   where: Optional[Callable[[dict], bool]] = None, **changes: Any) -> Optional[dict]:
        """Apply ``changes`` only while the record is in one of ``states``, carried ``by`` that carrier and ``where``
        holds for it (each when given); the new record, or None when a condition no longer holds (someone else
        moved it)."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT data FROM corr WHERE corr_id = ?", (corr_id,)).fetchone()
            record = json.loads(row[0]) if row else None
            if record is None or (states is not None and record.get("state") not in set(states)) \
                    or (by is not None and record.get("carrier") != by) or (where is not None and not where(record)):
                conn.execute("ROLLBACK")
                return None
            record = {**record, **changes, "updated_at": now_iso()}
            conn.execute("UPDATE corr SET state = ?, carrier = ?, updated = ?, data = ? WHERE corr_id = ?",
                         (record["state"], record["carrier"], time.time(), json.dumps(record, ensure_ascii=False),
                          corr_id))
            if record["state"] in OWED:
                self.flag.touch()  # before the commit, as in ``begin``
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

    def queue_holders(self, session_id: str, limit: int) -> list[dict]:
        """At most this many possible holders of a Codex thread, without their answers."""
        return self._rows(HOLDERS_SQL, ("codex", session_id, limit))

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

    def recover(self, *, now: Optional[float] = None) -> int:
        """A ``pending_send`` whose sender died (older than RECOVER_SEC) becomes ``unknown``: it may have been sent,
        so it is never resent. Returns how many."""
        cutoff = (now or time.time()) - RECOVER_SEC
        stale = [r for r in self.pending() if float(r.get("created") or 0) < cutoff]
        for record in stale:
            self.transition(record["corr_id"], states={PENDING_SEND}, state=UNKNOWN, status="unknown",
                            last_error="the sender stopped before its outcome was recorded; not resent")
        return len(stale)

    def compact(self, *, now: Optional[float] = None) -> int:
        """Delete terminal records older than RETAIN_SEC; returns how many remain."""
        conn = self._connect()
        try:
            conn.execute(f"DELETE FROM corr WHERE state IN ({','.join('?' * len(TERMINAL))}) AND updated < ?",
                         (*sorted(TERMINAL), (now or time.time()) - RETAIN_SEC))
            conn.execute("DELETE FROM notice WHERE created < ?", ((now or time.time()) - RETAIN_SEC,))
            return int(conn.execute("SELECT COUNT(*) FROM corr").fetchone()[0])
        finally:
            conn.close()

    def sync_flag(self) -> None:
        """The flag follows the records, decided and written while no change can land in between (a change that leaves
        nothing owed runs this after its commit, so the last one to run saw the newest state)."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                owed = conn.execute(f"SELECT 1 FROM corr WHERE state IN ({','.join('?' * len(OWED))}) LIMIT 1",
                                    tuple(sorted(OWED))).fetchone()
                if owed or conn.execute("SELECT 1 FROM notice LIMIT 1").fetchone():
                    self.flag.touch()
                else:
                    self.flag.unlink(missing_ok=True)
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
    def owe_notice(self, key: str, wait: float, **row: Any) -> dict:
        """Write a room notice down as owed, due ``wait`` seconds on (its writer tries it at once), and return it as
        it is kept: a key already owed keeps the room and text it was first written with, and those are sent."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("INSERT OR IGNORE INTO notice VALUES (?, ?, ?, ?)", (
                key, time.time() + wait, time.time(), json.dumps({"key": key, **row}, ensure_ascii=False)))
            kept = json.loads(conn.execute("SELECT data FROM notice WHERE key = ?", (key,)).fetchone()[0])
            self.flag.touch()  # owed before it commits, as in ``begin``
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
        before a letter counts as lost."""
        for _ in range(2):
            claim, seen = self.cursor_claim(session_id, corr_id)
            if claim is not None:
                return "claimed", claim, seen
            if (self.cursor_slot(session_id) or {}).get("corr_id") == corr_id:
                return "queued", None, {}
        return "lost", None, {}

    def withdraw_cursor(self, session_id: str, corr_id: str) -> bool:
        """Take ``corr_id`` back before any hook has it: remove its unclaimed slot. True when no hook holds the letter
        and none can take it any more; False when a claim names it (with or without its facts yet) or the slot could
        not be removed. A claim is never touched here: a claimed letter is the chat's. Decided under the outbox's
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
                return (read_json(slot) or {}).get("corr_id") != corr_id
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


def read_json(path: pathlib.Path) -> Optional[dict]:
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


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
