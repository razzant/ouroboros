"""The dialogue in ``state/dialog.sqlite``: exact chat/progress JSON and one writer seam.

Stream/chat/task/lineage/direction/kind/client/origin facts index JSON. ``seq``/``length`` retain original
byte spans (newline/CRLF included), even after revision: history ids/cursors/wake boundaries stay ordered.
``ordinal`` counts objects; ``pos`` counts non-A2A chat for task-events/logs/chronicle, relative to import
segments. Newest-first ``import_ledger`` settles absolute bases; earlier answers say importing. Skips and
legacy (gen, line) aliases stay indexed; room revisions inherit the project's visible_revision at cutover.
``append`` atomically writes rows, room revision/last row/activity and named inbound dispatch (UNIQUE
chat_id/client_message_id). Dispatch: NULL for unnamed/imported, none for named acceptance without handoff,
else pending/dispatched/completed/abandoned. ``message_ingress`` claims once. Required writers use WAIT_SEC;
best-effort uses zero wait and content-addressed dialogue_retry, transactionally deduped without live replay.
Reads union bounded room/task/owner probes; Main excludes Project rooms; below-import coverage is unknown.
Separate from current.sqlite waits: store errors, thread handles and header lock tier (PERSIST+FULL/gated WAL).
``dialogue_import`` owns cutover, frozen archives and rollback export; text revisions retain all other facts.
A row's provider thread keeps each element once (``shared``); a reader that consumes it reads it whole.
A version-4 file may keep a progress row's line as one zlib stream: this body reads it (``body_text``), writes none.
"""

from __future__ import annotations

import contextlib
import heapq
import json
import logging
import os
import pathlib
import re
import sqlite3
import uuid
import zlib
from typing import Any, Callable, Dict, Iterable, Iterator, List, NamedTuple, Optional, Tuple

from ouroboros import installation_stop, room_messages, shared_values, store, store_empty, store_timing
from ouroboros.dialogue_read_budget import ReadBudget, within_bytes
from ouroboros.dialogue_retry import append_progress, append_quietly  # noqa: F401 -- progress/best-effort writer API
from ouroboros.host_notice import project_notice_words
from ouroboros.store import StoreBusy, StoreError, StoreLost, StoreMigrating, TIER_ENFORCED, TIER_NAME
from ouroboros.store_access import _PUBLISHED_DIALOGUE
from ouroboros.store_capture import capture, in_halves
from ouroboros.utils import json_dumps_utf8, utc_now_iso

log = logging.getLogger(__name__)

STORE_REL = pathlib.Path("state/dialog.sqlite")
LOCK_NAME = "dialog.lock"  # the name tier's one lock around every access
IMPORT_LOCK_NAME = "dialog_import.lock"  # creation, cutover, tier changes
SCHEMA_VERSION = 2  # meta.schema_version and the baseline user_version
SHARED_VERSION = 3  # the same file while a row holds its provider thread by reference: a body that reads none refuses it
PACKED_VERSION = 4  # the same file where a progress row may be one zlib stream (``body_text``); ``dialogue_unpack`` lowers it
STREAMS = ("chat", "progress")
STATE_REVISION = "dialogue_state_revision"  # changes outside append, chat text and message dating
LIVE_REL = {"chat": pathlib.Path("logs/chat.jsonl"), "progress": pathlib.Path("logs/progress.jsonl")}  # the frozen chains
WAIT_SEC = store.STORE_WAIT_SEC
# The header's application id names the lock protocol before the file is opened ('OUDE'/'OUDN').
_APPLICATION_ID = {TIER_ENFORCED: 0x4F554445, TIER_NAME: 0x4F55444E}
DISPATCH_STATES = ("none", "pending", "dispatched", "completed", "abandoned")
# Every probe names its index (``INDEXED BY``): the plan is a fact of the schema, not the planner's
# estimate -- without statistics SQLite walks the primary key (every newer row of every room) instead.
_PROBE_INDEX = {"chat_id": "dialogue_room", "task_id": "dialogue_task", "parent_task_id": "dialogue_parent",
                "root_task_id": "dialogue_root", "subagent_task_id": "dialogue_subagent", "origin": "dialogue_origin",
                "client_message_id": "dialogue_named", "kind": "dialogue_kind",
                "appearance": "room_appearances", "telegram_inbound_chat": "dialogue_inbound"}  # named non-column probes
_TASK_KEYS = ("task_id", "parent_task_id", "root_task_id", "subagent_task_id")  # every identifier a task's row may carry
SKIPPED_KINDS = ("invalid", "non_object")  # a line that is not JSON; valid JSON that is not an object
_TELEGRAM_INBOUND = "direction='in' AND client_message_id GLOB 'tg:*'"
TELEGRAM_INBOUND_DDL = ("CREATE INDEX IF NOT EXISTS dialogue_telegram_inbound ON dialogue(stream, chat_id, seq) "
                        f"WHERE {_TELEGRAM_INBOUND}")


def has_telegram_inbound_index(conn) -> bool:
    return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name='dialogue_telegram_inbound'").fetchone())


_SCHEMA = """
CREATE TABLE dialogue (
  stream TEXT NOT NULL, seq INTEGER NOT NULL, length INTEGER NOT NULL, segment INTEGER NOT NULL,
  ordinal INTEGER NOT NULL, pos INTEGER, ts TEXT NOT NULL DEFAULT '', chat_id INTEGER,
  task_id TEXT, parent_task_id TEXT, root_task_id TEXT, subagent_task_id TEXT, direction TEXT NOT NULL DEFAULT '',
  kind TEXT, client_message_id TEXT, origin TEXT, dispatch TEXT, dispatch_input TEXT, body TEXT NOT NULL,
  PRIMARY KEY (stream, seq)) WITHOUT ROWID;
CREATE INDEX dialogue_room ON dialogue(stream, chat_id, seq);
CREATE INDEX dialogue_room_ts ON dialogue(stream, chat_id, ts);
CREATE INDEX dialogue_task ON dialogue(stream, task_id, seq) WHERE task_id IS NOT NULL;
CREATE INDEX dialogue_parent ON dialogue(stream, parent_task_id, seq) WHERE parent_task_id IS NOT NULL;
CREATE INDEX dialogue_root ON dialogue(stream, root_task_id, seq) WHERE root_task_id IS NOT NULL;
CREATE INDEX dialogue_subagent ON dialogue(stream, subagent_task_id, seq) WHERE subagent_task_id IS NOT NULL;
CREATE INDEX dialogue_ordinal ON dialogue(segment, ordinal);
CREATE INDEX dialogue_pos ON dialogue(segment, pos) WHERE pos IS NOT NULL;
CREATE INDEX dialogue_kind ON dialogue(stream, kind, seq) WHERE kind IS NOT NULL;
CREATE INDEX dialogue_named ON dialogue(stream, client_message_id, chat_id, seq) WHERE client_message_id IS NOT NULL;
CREATE INDEX dialogue_origin ON dialogue(stream, origin, seq) WHERE origin IS NOT NULL;
CREATE INDEX dialogue_inbound ON dialogue(stream, chat_id, seq) WHERE direction='in';
CREATE UNIQUE INDEX dialogue_accepted ON dialogue(chat_id, client_message_id)
  WHERE direction='in' AND client_message_id IS NOT NULL AND dispatch IS NOT NULL;
CREATE INDEX dialogue_pending ON dialogue(stream, seq) WHERE dispatch='pending';
CREATE TABLE streams (stream TEXT PRIMARY KEY, next_seq INTEGER NOT NULL, cutover_seq INTEGER, files_seq INTEGER NOT NULL DEFAULT 0,
  live INTEGER NOT NULL, next_ordinal INTEGER NOT NULL DEFAULT 0, next_pos INTEGER NOT NULL DEFAULT 0);
CREATE TABLE rooms (chat_id INTEGER PRIMARY KEY, revision INTEGER NOT NULL DEFAULT 0, last_seq INTEGER,
  read_revision INTEGER NOT NULL DEFAULT 0, activity_at TEXT NOT NULL DEFAULT '');
CREATE TABLE legacy_addresses (gen TEXT NOT NULL, line INTEGER NOT NULL, seq INTEGER NOT NULL, PRIMARY KEY (gen, line, seq)) WITHOUT ROWID;
CREATE INDEX legacy_seq ON legacy_addresses(seq);
CREATE TABLE skipped (stream TEXT NOT NULL, seq INTEGER NOT NULL, length INTEGER NOT NULL, kind TEXT NOT NULL,
  PRIMARY KEY (stream, seq)) WITHOUT ROWID;
CREATE TABLE import_ledger (id INTEGER PRIMARY KEY, stream TEXT NOT NULL, name TEXT NOT NULL, base INTEGER NOT NULL,
  size INTEGER NOT NULL, mtime_ns INTEGER, state TEXT NOT NULL, rows INTEGER, stream_rows INTEGER, bad INTEGER, gen TEXT,
  ordinal_base INTEGER, pos_base INTEGER, imported_at TEXT, UNIQUE (stream, name));
CREATE INDEX ledger_state ON import_ledger(stream, state, base);
CREATE INDEX ledger_gen ON import_ledger(gen) WHERE gen IS NOT NULL;
CREATE INDEX ledger_ordinal ON import_ledger(stream, ordinal_base) WHERE ordinal_base IS NOT NULL;
CREATE INDEX ledger_pos ON import_ledger(stream, pos_base) WHERE pos_base IS NOT NULL;
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
""" + TELEGRAM_INBOUND_DDL + ";\n"


class Row(NamedTuple):
    """Coordinate, decoded body, dispatch and allocated span; ``end`` is the next boundary."""

    stream: str
    seq: int
    row: Dict[str, Any]
    dispatch: Optional[str]
    length: int

    @property
    def history_id(self) -> str:
        return f"{self.stream}:{self.seq}"

    @property
    def end(self) -> int:
        return self.seq + self.length


class Receipt(NamedTuple):
    """Append's coordinate, stored row, duplicate flag, dispatch and allocated span."""

    stream: str
    seq: int
    row: Dict[str, Any]
    duplicate: bool
    dispatch: Optional[str]
    length: int

    @property
    def end(self) -> int:
        return self.seq + self.length


class ProjectNoticeConflict(ValueError):
    """The existing notice with this delivery identity has different text."""


# --- the file, its tier and its transactions -------------------------------------------------

def path(root: Any) -> pathlib.Path:
    return pathlib.Path(root) / STORE_REL


def present(root: Any) -> bool:
    return store.file_identity(path(root)) is not None


def encode(row: Dict[str, Any]) -> str:
    """The dialogue line's JSON without the newline, with its original spacing for byte coordinates.
    Escape POSIX name bytes so typed document rows also have a UTF-8 representation."""
    return json_dumps_utf8(row, ensure_ascii=False)


def decode(body: str) -> Dict[str, Any]:
    value = json.loads(body)
    return value if isinstance(value, dict) else {}


def body_text(record: Any) -> str:
    """A stored row's exact line, no newline (a ``_page`` record carries a BLOB as ``body_hex``). A packed progress row
    keeps it as one complete zlib stream of its UTF-8 JSON object, ``length`` its bytes + 1, no ``ROW_SHA_KEY``; any
    other BLOB (damage, a trailing or longer stream, another stream's, a line break, other JSON) is ``StoreLost``."""
    body = record["body"]
    if isinstance(body, str):
        return body
    length, where = record["length"], f"dialogue row {record['stream']}:{record['seq']}"
    if record["stream"] != "progress" or type(length) is not int or length < 2:
        raise StoreLost(f"{where}: invalid packed body stream or length")
    inflate = zlib.decompressobj()
    try:  # bounded by the row's own length: a longer stream never inflates whole
        raw = inflate.decompress(bytes.fromhex(record["body_hex"]) if body is None else body, length)
        text = raw.decode("utf-8")
        value = json.loads(text)
    except (zlib.error, ValueError, RecursionError, TypeError, LookupError, OverflowError) as exc:
        raise StoreLost(f"{where}: packed body unreadable ({exc})") from exc
    if (not inflate.eof or inflate.unused_data or len(raw) + 1 != length or b"\n" in raw or b"\r" in raw
            or not isinstance(value, dict) or ROW_SHA_KEY in value):
        raise StoreLost(f"{where}: packed body is not its progress line")
    return text


def _typed(exc: sqlite3.Error) -> StoreError:
    """Keep the store's timing marks and rollback evidence when typing a SQLite error."""
    if isinstance(exc, sqlite3.OperationalError) and store.busy(exc):
        error: StoreError = StoreBusy(f"dialogue store busy: {exc}{store_timing.busy_note(exc)}", reason="contention")
    elif isinstance(exc, sqlite3.DatabaseError) and not isinstance(
            exc, (sqlite3.OperationalError, sqlite3.IntegrityError, sqlite3.ProgrammingError)):
        error = StoreLost(f"dialogue store unreadable: {exc}")
    else:
        error = StoreError(f"dialogue store unavailable: {exc}")
    for key in ("store_phase", "store_elapsed_sec", "store_busy_timeout_sec", "rollback_confirmed"):
        if hasattr(exc, key):
            setattr(error, key, getattr(exc, key))
    return error


def probed_tier(root: Any) -> str:
    """The tier today's kernel enforces for this root (the boot re-probe, as ``current.sqlite``)."""
    from ouroboros.platform_layer import kernel_file_locks_enforced

    return TIER_ENFORCED if kernel_file_locks_enforced(pathlib.Path(root) / "state" / LOCK_NAME) else TIER_NAME


def header_tier(root: Any, identity: Optional[tuple] = None) -> Optional[str]:
    """The tier the file's header names; ``None`` for a missing or foreign file (read once per file ``identity``)."""
    return store.header_tier(path(root), _APPLICATION_ID, identity)


def _tier(root: pathlib.Path, identity: Optional[tuple] = None) -> str:
    tier = header_tier(root, identity)
    if tier is None:
        if present(root):
            raise StoreLost(f"dialogue store unreadable or foreign, never replaced: {path(root)}")
        raise StoreMigrating(f"dialogue store not created yet: {path(root)}")
    return tier


def _open(path: pathlib.Path, tier: str, **kwargs: Any) -> sqlite3.Connection:
    """``store.connect`` plus the schema gate: a header ``user_version`` this body does not read (``SCHEMA_VERSION``
    to ``PACKED_VERSION``) is refused typed (``StoreLost``); a dialogue store is never migrated or replaced."""
    conn = store.connect(path, tier, **kwargs)
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version not in (SCHEMA_VERSION, SHARED_VERSION, PACKED_VERSION):
            raise StoreLost(f"dialogue store schema {version}, this body reads {SCHEMA_VERSION} to {PACKED_VERSION}, "
                            f"never replaced: {path}")
    except (sqlite3.Error, StoreLost):
        conn.close()
        raise
    return conn


def hand_off(root: Any) -> bool:
    """``store.hand_off`` for the dialogue store: a WAL file is checkpointed into DELETE mode before
    another body takes the root (a rollback-journal file is left untouched)."""
    target = path(root)
    if not store.wal_file(target):
        return False
    store.prepare_handoff(target, _tier(pathlib.Path(root)))  # WAL is never chosen on the name tier
    return True


def holds_dialogue_files(root: Any, *, strict: bool = False) -> bool:
    """Whether cutover has input; strict absence proof distinguishes I/O failure from missing files."""
    root = pathlib.Path(root)
    if strict:
        from ouroboros.dialogue_history_evidence import _pending_dialogue_files
        return _pending_dialogue_files(root)
    for stream in STREAMS:
        with contextlib.suppress(OSError):
            if (root / LIVE_REL[stream]).stat().st_size:
                return True
    with contextlib.suppress(OSError), os.scandir(root / "archive") as entries:
        return any(entry.name.startswith(("chat_", "progress_")) and entry.name.endswith(".jsonl") for entry in entries)
    return False


def create(root: Any, *, tier: Optional[str] = None) -> pathlib.Path:
    """The empty store, built as a sibling and published by rename (idempotent; under the import lock)."""
    root = pathlib.Path(root)
    target = path(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    with store.process_lock(target), store.name_lock(root, IMPORT_LOCK_NAME, timeout_sec=WAIT_SEC, stale_sec=600.0):
        if present(root):
            return target
        tier = tier or probed_tier(root)
        tmp = target.with_name(f"{target.name}.import-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        try:
            with contextlib.closing(store.connect(tmp, tier, create=True)) as conn:
                # Keep DDL, header and seed rows in the same durable commit.
                conn.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA)
                conn.execute(f"PRAGMA application_id = {_APPLICATION_ID[tier]}")
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                for stream in STREAMS:
                    # The stream's live unit: every row stored after the cutover counts in it.
                    live = conn.execute("INSERT INTO import_ledger (stream, name, base, size, state) VALUES (?, ?, 0, 0, 'live')",
                                        (stream, LIVE_REL[stream].name)).lastrowid
                    conn.execute("INSERT INTO streams (stream, next_seq, live) VALUES (?, 0, ?)", (stream, live))
                # An empty store has nothing to derive: its appearance mark starts at the first row's start.
                conn.execute(APPEARANCES_DDL)
                for key, value in (("schema_version", SCHEMA_VERSION), ("lock_tier", tier), ("created_at", utc_now_iso()),
                                   (APPEARANCES_MARK, 0), (APPEARANCES_CONTACT_REPLIES, {"next": 0, "upper": 0}),
                                   (APPEARANCES_COVERED, 0), (room_messages.THROUGH_KEY, 0)):
                    conn.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (key, json.dumps(value)))
                store.commit(conn)
            os.replace(tmp, target)
        except sqlite3.Error as exc:
            raise _typed(exc) from exc
        finally:
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()
        store.fsync_directory(target.parent)
    return target


def retier(root: Any) -> Optional[str]:
    """Bring the header to today's probed tier (the boot re-probe); returns the former tier when it changed.
    The file leaves WAL under the former tier first: the new one is published only on a DELETE file."""
    root = pathlib.Path(root)
    wanted, current = probed_tier(root), header_tier(root)
    if current is None or current == wanted:
        return None
    with store.process_lock(path(root)), store.name_lock(root, IMPORT_LOCK_NAME, timeout_sec=WAIT_SEC, stale_sec=600.0):
        known = (str(path(root)), store.file_identity(path(root)))
        store._TIERS[known] = None  # the header changes in place: read it every time until the new tier commits
        try:
            store.prepare_handoff(path(root), current, wait_sec=WAIT_SEC, seam=False)  # closes this process's handles
            with contextlib.closing(store.connect(path(root), current, wait_sec=WAIT_SEC)) as conn:
                conn.execute(f"PRAGMA application_id = {_APPLICATION_ID[wanted]}")
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('lock_tier', ?)", (json.dumps(wanted),))
                store.commit(conn)
        except sqlite3.Error as exc:
            raise _typed(exc) from exc
        store._TIERS[known] = wanted
    return current


def _cutover(root: Any) -> None:
    if _PUBLISHED_DIALOGUE.get():
        raise StoreMigrating("Dialogue history awaits cutover")
    from ouroboros.dialogue_import import cutover
    cutover(root)


def ensure(root: Any) -> pathlib.Path:
    """Use the existing store or cut over this root's files at boot for Main, at first ordinary use for a child."""
    if not present(root):
        _cutover(root)
    return path(root)


@contextlib.contextmanager
def transaction(root: Any, *, write: bool, wait_sec: float = WAIT_SEC,
                existing_only: bool = False, strict_legacy: bool = False) -> Iterator[sqlite3.Connection]:
    """Lease under the tier's lock (``StoreBusy`` on contention). Ordinary access cuts over legacy files;
    an empty read uses memory. Display reads never import or write. Existing-only access requires the file. A refusal
    before a lease proves no effect. After entry only this transaction's rollback evidence speaks for it."""
    wait_sec = store.bounded_wait(wait_sec)
    root = pathlib.Path(root)
    published = _PUBLISHED_DIALOGUE.get()
    if published and write:
        raise StoreError("A display read cannot write dialogue")
    identity = store.file_identity(path(root))  # one stat: the presence and the file its header's tier is kept for
    if identity is None and not existing_only and not write:
        legacy = holds_dialogue_files(root, strict=strict_legacy or published)
        if strict_legacy or published:
            installation_stop.confirm_absent(path(root))  # a dangling link or a store published during the scan
        if not legacy:
            with store_empty.empty_store(_SCHEMA) as conn, store.transaction(conn, write=False):
                yield conn
            return
    with contextlib.ExitStack() as stack:
        try:  # a name-tier lease states its file again, behind the lock it may have waited for
            if identity is None:
                if existing_only:
                    raise StoreLost(f"Existing dialogue store is unavailable: {path(root)}")
                ensure(root)
            tier = _tier(root, identity)
            deadline = store.acquisition_deadline(wait_sec) if tier == TIER_NAME else None
            if deadline is not None:
                stack.enter_context(store.name_lock(root, LOCK_NAME, timeout_sec=wait_sec))
            conn = stack.enter_context(store.connection(path(root), tier, wait_sec=wait_sec, opener=_open, _deadline=deadline,
                                                        identity=identity if tier == TIER_ENFORCED else None))
        except (StoreError, sqlite3.Error) as exc:  # typed with its reason, marked where it met the store
            error = exc if isinstance(exc, StoreError) else _typed(exc)
            error.store_phase = "acquire"
            error.rollback_confirmed = True  # no lease was yielded for this transaction's body
            raise error from exc.__cause__ if error is exc else exc
        try:
            with store.transaction(conn, write=write, commit_wait_sec=wait_sec if tier == TIER_ENFORCED else None):
                if published and _meta(conn, "cutover") is None:  # ``_PLANNED`` outlives a file
                    raise StoreMigrating("Dialogue history awaits cutover")
                yield conn
        except sqlite3.Error as exc:
            raise _typed(exc) from exc


def meta(root: Any, key: str) -> Any:
    with transaction(root, write=False) as conn:
        return _meta(conn, key)


def _meta(conn: sqlite3.Connection, key: str) -> Any:
    record = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return None if record is None else json.loads(record["value"])


def _set_meta(conn: sqlite3.Connection, key: str, value: Any) -> None:
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, json.dumps(value, ensure_ascii=False)))


def advance_revision(conn: sqlite3.Connection, key: str = STATE_REVISION) -> None:
    _set_meta(conn, key, int(_meta(conn, key) or 0) + 1)


_PLANNED: set = set()  # stores (by path) whose cutover fact this process has seen: it is never removed


def _plan_first(root: pathlib.Path, wait_sec: float = WAIT_SEC) -> None:
    """Finish a stopped cutover before allocating coordinates or looking up ids the rotated tail might hold."""
    if str(path(root)) in _PLANNED or not present(root):
        return
    with transaction(root, write=False, wait_sec=wait_sec) as conn:
        planned = _planned(conn, root)
    if not planned:
        _cutover(root)


def _planned(conn: sqlite3.Connection, root: Any) -> bool:
    """After ``create``, ``append`` finishes a stopped plan and live tail import. Readers report importing until then."""
    key = str(path(root))
    if key in _PLANNED or not present(root):  # absent: a root without chain files, read in memory
        return True
    if _meta(conn, "cutover") is None:
        return False
    _PLANNED.add(key)
    return True


# --- the row's typed facts -------------------------------------------------------------------

def facts(row: Dict[str, Any]) -> Dict[str, Any]:
    """The columns a row is addressed by, read from the body as every chain reader read them
    (an absent or empty key is ``None``: the partial indexes hold only rows that carry the fact)."""
    try:
        chat_id: Optional[int] = int(row["chat_id"]) if row.get("chat_id") not in (None, "") else None
    except (TypeError, ValueError):
        chat_id = None

    def text(key: str) -> str:
        value = row.get(key)
        return "" if value is None or isinstance(value, (dict, list)) else str(value)

    return {"ts": text("ts"), "chat_id": chat_id,
            **{key: text(key) or None for key in _TASK_KEYS}, "direction": text("direction"),
            "kind": text("type") or None, "client_message_id": text("client_message_id") or None,
            "origin": origin_key(row.get("origin_message_ref")) or None}


def origin_key(ref: Any) -> str:
    """The owner message an ``origin_message_ref`` names, ``<chat_id>:<client_message_id>`` (a Host
    Service ``operation_ref``): the discovery key of the dialogue's ``origin`` column and of a task's
    own top-level origin (``store_hot_facts.task_columns``); "" for none. Authority stays with the ref."""
    if not isinstance(ref, dict) or not ref.get("client_message_id"):
        return ""
    try:
        return f"{int(ref.get('chat_id') or 0)}:{ref['client_message_id']}"
    except (TypeError, ValueError, OverflowError):
        return ""


def stream_row(stream: str, columns: Dict[str, Any]) -> bool:
    """Whether the row takes a chat stream position (``pos``): a chat row outside A2A traffic, as
    ``chat_chain._stream_rows`` and the consolidation cursor counted."""
    return stream == "chat" and (columns["chat_id"] is None or columns["chat_id"] >= 0)


def _row(record: Any) -> Row:  # a ``sqlite3.Row``, or a record of ``_page``
    from ouroboros.place_arrivals import project_source
    return Row(record["stream"], record["seq"], project_source(record), record["dispatch"], record["length"])


_SELECT = "SELECT stream, seq, body, dispatch, dispatch_input, length FROM dialogue"


# --- the one writer seam ---------------------------------------------------------------------

_INSERT = ("INSERT{} INTO dialogue (stream, seq, length, segment, ordinal, pos, ts, chat_id, task_id, parent_task_id, "
           "root_task_id, subagent_task_id, direction, kind, client_message_id, origin, dispatch, dispatch_input, body) "
           "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)")


def row_values(stream: str, seq: int, length: int, segment: int, ordinal: int, pos: Optional[int], columns: Dict[str, Any],
               body: str, dispatch: Optional[str] = None, dispatch_input: Optional[Dict[str, Any]] = None) -> Tuple[Any, ...]:
    """The ``_INSERT`` parameters of one row (``append`` and the importer share the column order)."""
    return (stream, seq, length, segment, ordinal, pos, columns["ts"], columns["chat_id"], columns["task_id"],
            columns["parent_task_id"], columns["root_task_id"], columns["subagent_task_id"], columns["direction"],
            columns["kind"], columns["client_message_id"], columns["origin"], dispatch,
            None if dispatch_input is None else json.dumps(dispatch_input, ensure_ascii=False), body)


def insert_row(conn: sqlite3.Connection, stream: str, seq: int, row: Dict[str, Any], body: str, *, length: int,
               segment: int, ordinal: int, pos: Optional[int], dispatch: Optional[str] = None,
               dispatch_input: Optional[Dict[str, Any]] = None, revision: int = 0) -> None:
    """One row and its room facts inside the caller's transaction (``append`` and the importer)."""
    columns = facts(row)
    conn.execute(_INSERT.format(""), row_values(stream, seq, length, segment, ordinal, pos, columns, body, dispatch, dispatch_input))
    if columns["chat_id"] is not None:
        touch_room(conn, columns["chat_id"], seq if stream == "chat" else None, columns["ts"], revision)


def touch_room(conn: sqlite3.Connection, chat_id: int, last_seq: Optional[int], activity_at: str, revision: int) -> None:
    conn.execute(
        "INSERT INTO rooms (chat_id, revision, last_seq, read_revision, activity_at) VALUES (?, ?, ?, 0, ?) "
        "ON CONFLICT(chat_id) DO UPDATE SET revision = rooms.revision + excluded.revision, "
        "last_seq = CASE WHEN excluded.last_seq IS NULL THEN rooms.last_seq "
        "ELSE max(coalesce(rooms.last_seq, -1), excluded.last_seq) END, "
        "activity_at = max(rooms.activity_at, excluded.activity_at)",
        (chat_id, revision, last_seq, activity_at))


def _existing_named(conn, chat_id, client_message_id, direction="in", kind=None):
    """The newest matching named row of this direction in the chat."""
    return conn.execute(
        f"{_SELECT} INDEXED BY dialogue_named WHERE stream='chat' AND client_message_id=? AND chat_id IS ? "
        "AND direction=? AND (? IS NULL OR kind=?) ORDER BY seq DESC LIMIT 1",
        (client_message_id, chat_id, direction, kind, kind)).fetchone()


# Appearance keys (room:<chat>, task:<id>) propose extra rooms; room_membership decides.
# The index is lazy. Appends advance only a contiguous mark, leaving older-body rows to maintenance.
APPEARANCES_DDL = ("CREATE TABLE IF NOT EXISTS room_appearances (key TEXT NOT NULL, stream TEXT NOT NULL, "
                   "seq INTEGER NOT NULL, PRIMARY KEY (key, stream, seq)) WITHOUT ROWID")
APPEARANCES_MARK = "room_appearances_mark"
# Chat import segments this body planned and has not derived yet (``dialogue_import``): one an older
# body imports turns ``done`` while still listed, and the job derives exactly its rows.
APPEARANCES_AWAITING = "room_appearances_awaiting"
# The job's one-time pass over Main's rows below the mark it began under that an older rule kept there
# alone, private contact and the owner's Replies (``room_appearances._contact_replies``): ``{"next",
# "upper"}``; a new store has none to pass. Absent, every row below the mark is unknown to a reader.
APPEARANCES_CONTACT_REPLIES = "room_appearances_contact_replies"
# Below it every chat row took this body's rule or is owed to that pass: this body's appends, import planning and
# job move it with the mark, from exactly the same start, and a plan owes the pass its rows until this body's own
# import derives them. An older body that moves the mark leaves it behind, and the job owes the pass exactly the
# rows between (``room_appearances._owe_uncovered``).
APPEARANCES_COVERED = "room_appearances_covered"


# A stored row whose provider thread is held by reference names the identity of its whole row under this
# key, its last (``chat_chain.source_row_id`` answers it unexpanded); no caller's row carries it.
ROW_SHA_KEY = "$row_sha256"


def _unstamped(row: Dict[str, Any], *also: str) -> Dict[str, Any]:
    """A row's content identity without its in-transaction revision stamp (``room_revisions``), a stored row's
    own identity (``ROW_SHA_KEY``) and the keys ``also`` names (those the idempotent append sets aside)."""
    return {key: value for key, value in row.items() if key not in ("room_revisions", ROW_SHA_KEY, *also)}


# --- provider threads held once ----------------------------------------------------------------
# A connector copies the thread an event belongs to into ``transport.conversation`` (Slack
# ``thread_history.data.messages``, GitHub ``history.rows``, a ``transport_queue``'s ``events``), so a thread
# of a hundred messages stored its first one a hundred times. ``append`` applies the ``shared_values`` rule
# with ``transport.conversation`` as its scope root: every dict that is an element of a list reached there
# through dicts is kept once in ``shared``, as its exact ``encode`` text under that text's sha256, and the
# stored row holds the token in its place and its whole row's identity last (``ROW_SHA_KEY``). Nothing else
# in the row changes, so every SQL path and every reader of other fields reads it as before; a reader that
# consumes the thread expands it (``whole_body``, ``whole_rows``, ``whole_line``), and a reference the
# table does not answer is an unreadable row (``StoreLost``), never a shorter thread. Created on first use.
# Rows are biography and so are their elements: nothing removes one. Rows written before stay whole.
# A body reads such rows only when its copy of this module names ``THREAD_FORMAT`` (``store_switch.switch_needs``
# looks for it): before a body that does not takes the file, every row held by reference is written whole again,
# from its stream's first one (``SHARED_FROM``, set by ``append``; ``dialogue_import.expand_for_older_body``).
# While references remain the header is at least ``SHARED_VERSION``: a body without support refuses it typed.
# ``PACKED_VERSION`` (4) survives thread expansion and falls only on explicit unpack.
SHARED_DDL = "CREATE TABLE IF NOT EXISTS shared (sha256 TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID"
THREAD_FORMAT = "dialogue_shared_v2"  # thread capability marker, not the SQLite header version
SHARED_FROM = "shared_from:"  # + stream: the meta key of the coordinate of the stream's first row held by reference
_MARKER = re.compile(rb', "\$row_sha256": "[0-9a-f]{64}"\}\Z')


def _thread(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    transport = row.get("transport")
    conversation = transport.get("conversation") if isinstance(transport, dict) else None
    return conversation if isinstance(conversation, dict) else None


def _encoded(value: Any) -> bytes:
    return encode(value).encode("utf-8")


def thread_references(conversation: Any) -> List[str]:
    """The digests a conversation names where a stored thread keeps its elements (empty when it is whole)."""
    return list(shared_values.expand_order(conversation))


def _by_reference(row: Dict[str, Any], body: str) -> Tuple[str, Dict[str, str]]:
    """The text ``append`` stores for ``row`` (its line is ``body``) and the elements it names: ``body`` and none
    when the thread shares nothing, or when the row's own content reads as a reference so that the references
    would not give ``body`` back byte for byte (that row stays whole, as every row was)."""
    conversation = _thread(row)
    thread = shared_values.tokenize(conversation, _encoded) if conversation is not None else None
    if thread is None:
        return body, {}
    skeleton = {**row, "transport": {**row["transport"], "conversation": json.loads(thread.skeleton)}}
    try:
        if shared_values.splice(_encoded(skeleton), thread.parts) != body.encode("utf-8"):
            return body, {}
    except shared_values.SharedValueMissing:  # a value shaped as a reference elsewhere in the row
        return body, {}
    from ouroboros.chat_chain import source_row_id

    return encode({**skeleton, ROW_SHA_KEY: source_row_id(row)}), {
        digest: part.decode("utf-8") for digest, part in thread.parts.items()}


def _parts(conn: sqlite3.Connection, digests: Iterable[str]) -> Callable[[str], bytes]:
    """The resolver of ``digests``, read in one step: a digest the table does not hold is an unreadable row."""
    wanted = sorted(set(digests))
    held = {record[0]: record[1].encode("utf-8") for record in conn.execute(
        "SELECT sha256, value FROM shared WHERE sha256 IN (SELECT value FROM json_each(?))",
        (json.dumps(wanted),))} if wanted else {}

    def resolve(digest: str) -> bytes:
        if digest not in held:
            raise StoreLost(f"dialogue row names a thread element the store does not hold: {digest!r}")
        return held[digest]

    return resolve


def _whole_row(row: Dict[str, Any], resolve: Callable[[str], bytes]) -> Dict[str, Any]:
    """A decoded stored row as it was written (``place_arrivals.SourceProjection`` keeps its projection)."""
    from ouroboros.place_arrivals import SourceProjection

    if ROW_SHA_KEY not in row:
        return row
    if isinstance(row, SourceProjection):
        return SourceProjection(_whole_row(row.source_body, resolve), row["context_source_ref"])
    whole = {key: value for key, value in row.items() if key != ROW_SHA_KEY}
    whole["transport"] = {**row["transport"], "conversation": shared_values.expand(
        _thread(row), lambda digest: json.loads(resolve(digest)))}
    return whole


def whole_body(conn: sqlite3.Connection, body: str) -> Dict[str, Any]:
    """A stored body decoded as its row was written, inside the caller's transaction: what a reader that hands
    the thread on (a rebuilt event, a receipt, the idempotent comparison) reads."""
    row = decode(body)
    return _whole_row(row, _parts(conn, thread_references(_thread(row)))) if ROW_SHA_KEY in row else row


def whole_line(conn: sqlite3.Connection, body: str) -> str:
    """A stored body as the exact line its row was written as (the rollback export's bytes)."""
    raw = body.encode("utf-8")
    marker = _MARKER.search(raw)
    if marker is None:
        return body
    skeleton = raw[:marker.start()] + b"}"
    return shared_values.splice(skeleton, _parts(conn, shared_values.token_digests(skeleton))).decode("utf-8")


def whole_row(root: Any, row: Dict[str, Any]) -> Dict[str, Any]:
    """One decoded row a reader returned (``resolve_row``'s), as it was written."""
    if ROW_SHA_KEY not in row:
        return row
    with transaction(root, write=False) as conn:
        resolve = _parts(conn, thread_references(_thread(row)))
    return _whole_row(row, resolve)


def whole_rows(root: Any, rows: Iterable["Row"]) -> List["Row"]:
    """Rows any reader returned, each as it was written, from one read: for a reader that hands rows on whole."""
    rows = list(rows)
    held = [digest for entry in rows if ROW_SHA_KEY in entry.row for digest in thread_references(_thread(entry.row))]
    if not held:
        return rows
    with transaction(root, write=False) as conn:
        resolve = _parts(conn, held)
    return [entry._replace(row=_whole_row(entry.row, resolve)) for entry in rows]


def release_shared_version(root: Any) -> int:
    """The header back to ``SCHEMA_VERSION`` once no stream marks a row held by reference (``SHARED_FROM``: the
    rollback expansion removes a stream's mark with its last such row written whole), so a body that reads no
    reference opens the file again; a mark still held keeps ``SHARED_VERSION``, and ``PACKED_VERSION`` is the unpack's
    (``dialogue_unpack``) to lower. Returns the version."""
    with transaction(root, write=True) as conn:
        held = conn.execute(f"SELECT 1 FROM meta WHERE key IN ({','.join('?' * len(STREAMS))}) LIMIT 1",
                            [SHARED_FROM + stream for stream in STREAMS]).fetchone()
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if held is None and version == SHARED_VERSION:
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            version = SCHEMA_VERSION
        return version


def append(root: Any, stream: str, row: Dict[str, Any], *, dispatch: Optional[Dict[str, Any]] = None,
           feed: bool = False, wait_sec: float = WAIT_SEC, idempotent: bool = False,
           emit_live: bool = True, also_feed: Iterable[int] = (), room_revisions: bool = False,
           appearances: Optional[Iterable[str]] = (), shown_in: Iterable[int] = (), _placed: Optional[list] = None) -> Receipt:
    """Atomically store dialogue and its room facts. Named inbound rows replay their unique receipt; dispatch JSON marks them pending.
    A named Project notice replays only identical text, else ``ProjectNoticeConflict``. Other idempotent writes compare content by
    room/time without revision stamps and the reply's attempt; a delivery's row stored without its ``task_attempt``, or a child's
    without its ``terminal_origin``, answers as stored, a named Stop or Wrap up receipt also across Restart's session change.
    Feed advances each shown unread revision (``also_feed``); ``room_revisions`` records those on the row.
    ``appearances`` are index keys (None delegates to maintenance); ``shown_in`` dates other rooms.
    Provider threads share storage; identity stays whole. ``append_quietly`` owns best-effort fallback.
    """
    if stream not in STREAMS:
        raise ValueError(f"unknown dialogue stream: {stream!r}")
    row = _unstamped(row)
    body = encode(row)
    columns = facts(row)
    named = columns["direction"] == "in" and bool(columns["client_message_id"])
    notice = columns["kind"] == "project_notice" and bool(columns["client_message_id"])
    state = None if not named else ("pending" if dispatch is not None else "none")
    root = pathlib.Path(root)
    length = len(body.encode("utf-8")) + 1
    counted = stream_row(stream, columns)
    _plan_first(root, wait_sec)
    message = False
    if stream == "chat":
        try:
            from ouroboros.projects_registry import RoomResolver

            with store.acquisition_budget(0):
                message = bool(room_messages.classified([row], RoomResolver(root, strict=True)))
        except Exception:
            message = None  # the append survives; the message job still owes this row's classification
            log.debug("Message lineage left to maintenance", exc_info=True)
    with transaction(root, write=True, wait_sec=wait_sec) as conn:
        if idempotent:
            from ouroboros.chat_chain import source_row_id

            aside = ("reply_attempt",)  # one row, written with it or without it
            if row.get("delivery_id") and (
                columns["kind"] == "cancel_receipt" or (
                    columns["kind"] == "custody_notice" and columns["direction"] == "system"
                    and str(row["delivery_id"]).endswith(":retained_work")
                )
            ):
                aside += ("session_id",)
            mark = ("terminal_origin",) if row.get("delegation_role") == "subagent" else ()
            unsaid = {(), ("task_attempt",), mark, ("task_attempt", *mark)} if row.get("delivery_id") else {()}
            same = {source_row_id(_unstamped(row, *aside, *keys)) for keys in unsaid}  # the stored row may lack them, not differ
            for existing in conn.execute(
                f"{_SELECT} INDEXED BY dialogue_room_ts WHERE stream=? AND chat_id IS ? AND ts=?",
                (stream, columns["chat_id"], columns["ts"])):
                if source_row_id(_unstamped(whole_body(conn, body_text(existing)), *aside)) in same:
                    return _receipt(conn, existing)
        if named or notice:
            notice_scope = (columns["direction"], "project_notice") if notice else ()
            existing = _existing_named(conn, columns["chat_id"], columns["client_message_id"], *notice_scope)
            if existing is not None:
                receipt = _receipt(conn, existing)
                if notice_scope and project_notice_words(receipt.row) != project_notice_words(row):
                    raise ProjectNoticeConflict
                return receipt
        marks = conn.execute("SELECT next_seq, live, next_ordinal, next_pos FROM streams WHERE stream=?", (stream,)).fetchone()
        seq = int(marks["next_seq"])
        others = [int(chat) for chat in dict.fromkeys(also_feed) if feed and int(chat) != columns["chat_id"]]
        if room_revisions and feed and columns["chat_id"] is not None:
            fed = [columns["chat_id"], *others]
            held = {record["chat_id"]: int(record["revision"]) for record in conn.execute(
                f"SELECT chat_id, revision FROM rooms WHERE chat_id IN ({','.join('?' * len(fed))})", fed)}
            row = {**row, "room_revisions": {str(chat): held.get(chat, 0) + 1 for chat in fed}}
            body = encode(row)
            length = len(body.encode("utf-8")) + 1
        stored, parts = _by_reference(row, body)
        try:
            insert_row(conn, stream, seq, row, stored, length=length, segment=int(marks["live"]), ordinal=int(marks["next_ordinal"]),
                       pos=int(marks["next_pos"]) if counted else None, dispatch=state, dispatch_input=dispatch,
                       revision=int(bool(feed)))
        except sqlite3.IntegrityError:
            existing = _existing_named(conn, columns["chat_id"], columns["client_message_id"]) if named else None
            if existing is None:
                raise
            return _receipt(conn, existing)
        if parts:
            conn.execute(SHARED_DDL)
            conn.executemany("INSERT OR IGNORE INTO shared (sha256, value) VALUES (?, ?)", sorted(parts.items()))
            conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)", (SHARED_FROM + stream, json.dumps(seq)))
            if conn.execute("PRAGMA user_version").fetchone()[0] < SHARED_VERSION:  # PACKED_VERSION stays
                conn.execute(f"PRAGMA user_version = {SHARED_VERSION}")
        for chat in others:
            touch_room(conn, chat, None, columns["ts"], 1)
        if message:
            room_messages.note(conn, [(chat, columns["ts"]) for chat in (columns["chat_id"], *shown_in, *others)])
        keys = sorted(set(appearances)) if appearances is not None else []
        if keys:
            conn.execute(APPEARANCES_DDL)
            conn.executemany("INSERT OR IGNORE INTO room_appearances (key, stream, seq) VALUES (?, ?, ?)",
                             [(key, stream, seq) for key in keys])
        if stream == "chat" and appearances is not None:
            markers = (APPEARANCES_MARK, APPEARANCES_COVERED)
            for key in markers if message is None else (*markers, room_messages.THROUGH_KEY):
                conn.execute("UPDATE meta SET value=? WHERE key=? AND value=?",
                             (json.dumps(seq + length), key, json.dumps(seq)))
        conn.execute("UPDATE streams SET next_seq=?, next_ordinal=next_ordinal+1, next_pos=next_pos+? WHERE stream=?",
                     (seq + length, int(counted), stream))
        receipt = Receipt(stream, seq, row, False, state, length)
        if _placed is not None:  # before COMMIT: ``append_progress`` reads an unconfirmed one back at this coordinate
            _placed.append(receipt)
    if stream == "progress" and emit_live:
        _stream_live(row)
    return receipt


def revise_text(root: Any, stream: str, seq: int, text: str) -> Dict[str, Any]:
    """Revise a row's text atomically; keep its allocated span (mapped on export) and other facts, not the old words'
    writer: ``reply_attempt``, and on a child's delivered report ``terminal_origin`` (any other row's is its attempt's
    ending). A thread held by reference stays so; the stored identity is the revised whole row's."""
    with transaction(root, write=True) as conn:
        existing = conn.execute(f"{_SELECT} WHERE stream=? AND seq=?", (stream, seq)).fetchone()
        if existing is None:
            raise ValueError("dialogue row missing for text revision")
        row = decode(body_text(existing))
        resolve = _parts(conn, thread_references(_thread(row))) if ROW_SHA_KEY in row else None
        if row.get("text") != text:
            mark = ("terminal_origin",) if row.get("delivery_id") and row.get("delegation_role") == "subagent" else ()
            row = {**{key: value for key, value in row.items() if key not in ("reply_attempt", *mark)}, "text": text}
            if resolve is not None:
                from ouroboros.chat_chain import source_row_id

                row[ROW_SHA_KEY] = source_row_id(_whole_row(row, resolve))
            conn.execute("UPDATE dialogue SET body=? WHERE stream=? AND seq=?", (encode(row), stream, seq))
            columns = facts(row)
            if stream == "chat":
                advance_revision(conn, "chat_text_revision")
            elif columns["chat_id"] is not None:
                advance_revision(conn)
            if columns["chat_id"] is not None:
                touch_room(conn, columns["chat_id"], None, columns["ts"], 1)
        return row if resolve is None else _whole_row(row, resolve)


def _receipt(conn: sqlite3.Connection, existing: sqlite3.Row) -> Receipt:
    """The receipt of a row already stored: its row as written (``whole_body``), as a fresh receipt's is."""
    return Receipt(existing["stream"], existing["seq"], whole_body(conn, body_text(existing)), True,
                   existing["dispatch"], existing["length"])


def _progress_placement_matches(root: Any, placed: Receipt) -> bool:
    """Check one proposed coordinate and its whole row from a single existing-store snapshot."""
    from ouroboros.chat_chain import source_row_id

    with transaction(root, write=False, existing_only=True) as conn:
        found = conn.execute(f"{_SELECT} WHERE stream='progress' AND seq=?", (placed.seq,)).fetchone()
        return found is not None and found["length"] == placed.length and source_row_id(
            whole_body(conn, body_text(found))) == source_row_id(placed.row)


def _stream_live(row: Dict[str, Any]) -> None:
    """The live frame a progress row's writer owed through ``append_jsonl``'s sink (``utils.set_log_sink``):
    the file is gone, the one live frame is not. Chat rows have their own live channel."""
    from ouroboros import utils

    sink = getattr(utils, "_log_sink", None)
    if sink is not None:
        try:
            sink(row)
        except Exception:
            pass


# --- the dispatch obligation -----------------------------------------------------------------

_NAMED_INBOUND = "stream='chat' AND client_message_id=? AND chat_id IS ? AND direction='in'"


def _dispatch_update(root: Any, chat_id: Optional[int], client_message_id: str, change: str,
                     values: tuple, guard: str, *checks: Any, reply: bool = False,
                     require_id: bool = True) -> tuple[int, Optional[Dict[str, Any]]]:
    """One indexed mutation of an accepted address; optionally capture only its original Reply, not inline media."""
    if (require_id and not client_message_id) or not present(root):
        return 0, None  # no named dispatch exists without its persisted acceptance
    returning = (" RETURNING json_quote(json_extract(dispatch_input, '$.message.task_metadata.reply_reference'))"
                 if reply else "")
    with transaction(root, write=True) as conn:
        cursor = conn.execute(f"UPDATE dialogue INDEXED BY dialogue_named SET {change} "
                              f"WHERE {_NAMED_INBOUND} AND {guard}{returning}",
                              (*values, client_message_id, chat_id, *checks))
        rows = cursor.fetchall() if reply else ()
        snapshot = json.loads(rows[0][0]) if len(rows) == 1 else None
        return cursor.rowcount, snapshot if isinstance(snapshot, dict) else None


def dispatch_facts(root: Any, chat_id: Optional[int], client_message_id: str) -> Optional[Dict[str, Any]]:
    """The accepted row's dispatch facts: ``state`` and, once handed over, the ``process`` (the
    custody session that took it) and ``dispatcher``; ``None`` for no row, an imported row or
    an unnamed one."""
    if not client_message_id or not present(root):
        return None
    with transaction(root, write=False) as conn:
        record = conn.execute(f"SELECT dispatch, dispatch_input FROM dialogue INDEXED BY dialogue_named "
                              f"WHERE {_NAMED_INBOUND} ORDER BY seq DESC LIMIT 1",
                              (client_message_id, chat_id)).fetchone()
    if record is None or record["dispatch"] is None:
        return None
    recorded = json.loads(record["dispatch_input"] or "{}")
    return {"state": record["dispatch"], "process": str(recorded.get("process") or ""),
            "dispatcher": str(recorded.get("dispatcher") or ""),
            **{key: str(recorded[key]) for key in ("refused", "delivery", "claim") if recorded.get(key)}}


def dispatch_state(root: Any, chat_id: Optional[int], client_message_id: str) -> Optional[str]:
    facts_ = dispatch_facts(root, chat_id, client_message_id)
    return None if facts_ is None else facts_["state"]


def _move_dispatch(root: Any, chat_id: Optional[int], client_message_id: str, *, states: Tuple[str, ...],
                   process: str, read_reply: bool = False, claim: str = "") -> tuple[bool, Optional[Dict[str, Any]]]:
    claim_facts = {"process": process, **({"claim": claim} if claim else {})}
    count, reply = _dispatch_update(
        root, chat_id, client_message_id, "dispatch='dispatched', dispatch_input=json_patch(coalesce(dispatch_input, '{}'), ?)",
        (json.dumps(claim_facts),), f"dispatch IN ({','.join('?' * len(states))})", *states, reply=read_reply)
    return count == 1, reply


def claim_dispatch(root: Any, chat_id: Optional[int], client_message_id: str, *, process: str = "", claim: str = "") -> bool:
    """Take the owed dispatch of an accepted row (pending -> dispatched): the durable "entered"
    mark, with the ``process`` (custody session) that takes it. Exactly one caller wins -- the
    acceptor, a same-id retry or the recovery."""
    return _move_dispatch(root, chat_id, client_message_id, states=("pending",), process=process, claim=claim)[0]


def claim_dispatch_with_reply(root: Any, chat_id: Optional[int], client_message_id: str, *,
                              process: str = "", claim: str = "") -> tuple[bool, Optional[Dict[str, Any]]]:
    """The same one-winner claim plus its accepted Reply reference, when one was recorded."""
    return _move_dispatch(root, chat_id, client_message_id, states=("pending",), process=process, read_reply=True, claim=claim)


def note_dispatched(root: Any, chat_id: Optional[int], client_message_id: str, *, process: str = "") -> bool:
    """The entry mark of a named acceptance that owed no bus dispatch (``none`` -> dispatched):
    its caller hands it to its own dispatcher now."""
    return _move_dispatch(root, chat_id, client_message_id, states=("none", "pending"), process=process)[0]


def defer_dispatch(root: Any, chat_id: int, client_message_id: str, *, dispatcher: str, process: str, claim: str) -> bool:
    """The same dispatcher proves it had no effect: return only its own claim, keeping the accepted input."""
    with transaction(root, write=True) as conn:
        return conn.execute(
            "UPDATE dialogue INDEXED BY dialogue_named SET dispatch='pending', "
            "dispatch_input=json_remove(dispatch_input, '$.process', '$.claim') "
            "WHERE stream='chat' AND client_message_id=? AND chat_id=? AND direction='in' AND dispatch='dispatched' "
            "AND json_extract(dispatch_input, '$.dispatcher')=? AND json_extract(dispatch_input, '$.process')=? "
            "AND json_extract(dispatch_input, '$.claim')=?",
            (client_message_id, chat_id, dispatcher, process, claim)).rowcount == 1


def complete_dispatch(root: Any, chat_id: Optional[int], client_message_id: str, *, delivery: str = "", claim: str = "") -> bool:
    """The handoff returned (dispatched -> completed; the input shrinks to dispatcher and process, with any
    refusal, delivery and claim). A callback that raised after entry leaves ``dispatched``: ambiguous,
    never replayed."""
    return _dispatch_update(
        root, chat_id, client_message_id, "dispatch='completed', dispatch_input=json_patch("
        "json_object('dispatcher', json_extract(dispatch_input, '$.dispatcher'), "
        "'process', json_extract(dispatch_input, '$.process')), "
        "json_object('refused', json_extract(dispatch_input, '$.refused'), "
        "'delivery', coalesce(nullif(?, ''), json_extract(dispatch_input, '$.delivery')), "
        "'claim', json_extract(dispatch_input, '$.claim')))",
        (delivery,), "dispatch='dispatched' AND (?='' OR json_extract(dispatch_input, '$.claim')=?)", claim, claim)[0] == 1


def refuse_dispatch(root: Any, chat_id: Optional[int], client_message_id: str, cause: str) -> bool:
    """The owner router refused the accepted row's message before any work began: its typed end (``cause``, the
    owner-facing sentence its notice said), kept on the row's own dispatch record as ``dispatch_facts``' ``refused``
    (``complete_dispatch`` keeps it), so the named operation answers it after any restart."""
    if not cause:
        return False
    return _dispatch_update(root, chat_id, client_message_id,
                            "dispatch_input=json_set(coalesce(dispatch_input, '{}'), '$.refused', ?)",
                            (cause,), "dispatch IN ('dispatched', 'completed')")[0] >= 1


def abandon_dispatch(root: Any, chat_id: Optional[int], client_message_id: str, reason: str) -> bool:
    """A pending obligation nobody can dispatch (its inputs are gone): the typed outcome."""
    return _dispatch_update(root, chat_id, client_message_id,
                            "dispatch='abandoned', dispatch_input=json_set(coalesce(dispatch_input, '{}'), '$.abandoned', ?)",
                            (reason,), "dispatch='pending'", require_id=False)[0] == 1


def pending_dispatches(root: Any) -> List[Tuple[Row, Dict[str, Any]]]:
    """Every accepted row whose dispatch is still owed, oldest first, with the input it recorded
    (the partial index ``dialogue_pending``; no chain is read)."""
    if not present(root):
        return []
    with transaction(root, write=False) as conn:
        records = conn.execute("SELECT stream, seq, body, dispatch, length, dispatch_input FROM dialogue INDEXED BY dialogue_pending "
                               "WHERE stream='chat' AND dispatch='pending' ORDER BY seq").fetchall()
    return [(_row(record), json.loads(record["dispatch_input"] or "{}")) for record in records]


# --- addressed reads -------------------------------------------------------------------------

def row_at(root: Any, stream: str, seq: int) -> Optional[Row]:
    return rows_at(root, stream, [seq]).get(int(seq))


_PAGE = ("SELECT CAST(json_group_array(json_object('stream',stream,'seq',seq,'body',CASE WHEN typeof(body)='text' THEN "
         "body END,'body_hex',CASE WHEN typeof(body)='blob' THEN hex(body) END,'dispatch',dispatch,'dispatch_input',"
         "dispatch_input,'length',length)) AS BLOB) FROM (SELECT stream,seq,body,dispatch,dispatch_input,length FROM dialogue ")


def _page(conn: sqlite3.Connection, where: str, params: Tuple[Any, ...]) -> bytes:
    """The rows ``where`` selects in ONE step, as its bytes (a text is as wide as its widest character; ``_decoded``
    after the transaction closed): every ``sqlite3_step`` releases the GIL, so a page re-queues once, not once per row."""
    return conn.execute(_PAGE + where + ")", params).fetchone()[0] or b"[]"


def _decoded(*pages: bytes) -> List[Dict[str, Any]]:
    """The records of captured pages by coordinate (``_row`` takes them as it takes ``sqlite3.Row``)."""
    return sorted((record for page in pages for record in json.loads(page)), key=lambda record: record["seq"])


def _records(pages: List[bytes]) -> Iterator[Dict[str, Any]]:
    """Captured pages' records once their read closed, page by page by coordinate, each page let go before the next."""
    pages.reverse()  # taken from the end, so linear in the pages
    while pages:
        yield from _decoded(pages.pop())


def _pages_at(conn: sqlite3.Connection, stream: str, seqs: List[int], size: int = 500) -> List[bytes]:
    """The rows of ``stream`` at ``seqs`` as ``_page`` captures: ONE step per ``size`` coordinates (+1 parameter)."""
    def take(chunk: List[int]) -> bytes:
        return _page(conn, f"WHERE stream=? AND seq IN ({','.join('?' * len(chunk))})", (stream, *chunk))

    return [page for start in range(0, len(seqs), size) for page in in_halves(conn, take, seqs[start:start + size])]


def range_pages(conn: sqlite3.Connection, stream: str, lower: int, upper: int) -> List[bytes]:
    """The rows with ``lower <= seq < upper`` as ``_page`` captures of ``conn``'s read, for ``_records`` after it."""
    return in_halves(conn, lambda span: _page(conn, "WHERE seq>=? AND seq<? AND stream=?",
                                              (span.start, span.stop, stream)), range(lower, upper))


def rows_at(root: Any, stream: str, seqs: Iterable[int]) -> Dict[int, Row]:
    """The rows found at many coordinates, in one read (a statement per 500; each page parsed, then let go)."""
    wanted = sorted({int(seq) for seq in seqs})
    with transaction(root, write=False) as conn:
        pages = _pages_at(conn, stream, wanted)
    return {record["seq"]: _row(record) for record in _records(pages)}


def rows_after(root: Any, stream: str, seq: int, *, limit: int = 1000) -> List[Row]:
    """The rows appended after ``seq`` (a live follower's next batch, a wake's window), in order."""
    with transaction(root, write=False) as conn:
        page = _page(conn, "WHERE stream=? AND seq>? ORDER BY seq LIMIT ?", (stream, seq, limit))
    return [_row(record) for record in _decoded(page)]


def iter_rows(root: Any, stream: str, *, lower: int = 0, upper: Optional[int] = None, batch: int = 500) -> Iterator[Row]:
    """Every row with ``lower <= seq < upper`` in order, one short read transaction per
    ``batch`` rows (a whole-stream reader -- consolidation, the chronicle import, an audit --
    never holds the store's read lock across its own work)."""
    bound = _bound(upper)
    while True:
        with transaction(root, write=False) as conn:
            page = _page(conn, "WHERE stream=? AND seq>=? AND seq<? ORDER BY seq LIMIT ?",
                         (stream, lower, bound, batch))
        records = _decoded(page)
        for record in records:
            yield _row(record)
        if len(records) < batch:
            return
        lower = records[-1]["seq"] + 1


def last_inbound(root: Any, chat_id: Optional[int], *, before: Optional[int] = None) -> Optional[Row]:
    """The newest inbound (owner) row of one chat below ``before`` (the partial index
    ``dialogue_inbound``: the chat's own inbound rows, not its outbound history)."""
    with transaction(root, write=False) as conn:
        record = conn.execute(f"{_SELECT} INDEXED BY dialogue_inbound WHERE stream='chat' AND chat_id IS ? AND direction='in' "
                              "AND seq<? ORDER BY seq DESC LIMIT 1", (chat_id, _bound(before))).fetchone()
    return None if record is None else _row(record)


def inbound_since(root: Any, chats: Iterable[int], start: int) -> List[Row]:
    """Named inputs in the selected chats, in one snapshot from the shared cursor."""
    chats = set(chats)
    query = (f"{_SELECT} INDEXED BY dialogue_inbound WHERE stream='chat' AND chat_id=? "
             "AND direction='in' AND seq>=? AND dispatch IS NOT NULL ORDER BY seq")
    with transaction(root, write=False) as conn:
        _raise_unimported(_unimported(conn, root, "chat", start, _bound(None)))
        if _gaps(conn, "chat", start, _bound(None)):
            raise StoreError("the accepted input interval has unreadable rows")
        rows = [row for chat in chats for row in conn.execute(query, (chat, start)).fetchall()]
    return [_row(row) for row in (sorted(rows, key=lambda row: row["seq"]) if len(chats) > 1 else rows)]


def newest_owner_candidates(root: Any, *, before: int, limit: int) -> List[Row]:
    """The newest rows below ``before`` across every chat that may be my human's words to me, newest first: untyped
    inbound rows (Main, a room, a bound chat) and card answers and closures (``quiz_answer``, ``quiz_closed``); the
    caller confirms the speaker. The primary key is read backwards over the columns before the body; only matches
    fetch it."""
    with transaction(root, write=False) as conn:
        records = conn.execute(f"{_SELECT} WHERE stream='chat' AND seq<? AND ((direction='in' AND kind IS NULL) "
                               "OR kind IN ('quiz_answer', 'quiz_closed')) ORDER BY seq DESC LIMIT ?",
                               (_bound(before), int(limit))).fetchall()
    return [_row(record) for record in records]


# The rooms my human reads: Main, Project rooms and owner transport chats; 0 is the hidden partition, negative ids
# are A2A traffic; a place room is in PLACE_ROOMS (``places.conversation_chat_id``), and that number alone tells it.
OWNER_ROOMS = (1, (1 << 40) - 1)
PLACE_ROOMS = (1 << 40, (1 << 41) - 1)
# What I write to my human besides an untyped answer: send_user_message's rows, my questions, what the message bus
# delivers for me (a photo, a video, a document with my caption, a links card), a living card I show (``show_card``)
# and my retained words of a live call.
_MY_MESSAGE_KINDS = ("proactive_message", "main_notice", "relay_reply", "quiz", "photo", "video", "document", "links",
                     "card", "model_narration")
_BOTH_WROTE: set = set()  # stores (path, file identity) where both have written: that answer never turns back


def owner_exchange(root: Any) -> Tuple[bool, bool]:
    """``(my human has written, I have written to them)`` in the rooms my human reads, in ONE statement of two
    existence probes over those rooms that stop at their first match: an untyped inbound row (``dialogue_inbound``;
    except a host-stamped program message, including the old author format) and an outbound row of mine, untyped (an answer)
    or one of ``_MY_MESSAGE_KINDS`` (``dialogue_room``; host rows are System or other types). A store that cannot be
    read raises: the caller says unknown, never no; so does a negative answer while the store's history is still
    importing (``require_imported``'s probes, in the same read: a segment whose import commits meanwhile is in neither
    or both). Once both have written, this store is not asked again in this process (keyed by its file, so a Reset's
    new store is asked afresh)."""
    low, high = OWNER_ROOMS
    kinds = ", ".join(f"'{kind}'" for kind in _MY_MESSAGE_KINDS)
    known = (str(path(root)), store.file_identity(path(root)))
    if known in _BOTH_WROTE:
        return True, True
    if not present(root) and holds_dialogue_files(root):  # never a cutover from a read
        raise StoreMigrating(f"dialogue store not created yet: {path(root)}")
    with transaction(root, write=False) as conn:
        theirs, mine = conn.execute(
            "SELECT EXISTS(SELECT 1 FROM dialogue INDEXED BY dialogue_inbound WHERE stream='chat' AND direction='in' "
            "AND chat_id BETWEEN ? AND ? AND kind IS NULL "
            "AND json_extract(body, '$.system_type') IS NOT 'agent_note_received' "
            "AND json_extract(body, '$.declared_author.kind') IS NOT 'agent'), "
            "EXISTS(SELECT 1 FROM dialogue INDEXED BY dialogue_room "
            "WHERE stream='chat' AND chat_id BETWEEN ? AND ? AND direction='out' "
            f"AND (kind IS NULL OR kind IN ({kinds})))",
            (low, high, low, high)).fetchone()
        # A no the history still importing could turn is unknown, never no: judged in this same snapshot.
        missing = "" if theirs and mine else _unimported(conn, root, "chat", 0, _bound(None))
    _raise_unimported(missing)
    if theirs and mine and known[1] is not None:
        _BOTH_WROTE.add(known)
    return bool(theirs), bool(mine)


def latest_inbound_transport(root: Any, chat_ids: Iterable[int]) -> Dict[int, Dict[str, Any]]:
    """Each chat's newest inbound row's ``transport``, by chat id, in one read (``dialogue_inbound``: one seek a chat):
    only that object leaves the store, never the row (what names a room, ``RoomLabelResolver.warm``)."""
    wanted = json.dumps(sorted({int(chat) for chat in chat_ids}))
    with transaction(root, write=False) as conn:
        page = conn.execute(
            "SELECT json_group_array(json_array(chat_id, json_extract(body, '$.transport'))) FROM dialogue "
            "WHERE stream='chat' AND seq IN (SELECT (SELECT seq FROM dialogue INDEXED BY dialogue_inbound "
            "WHERE stream='chat' AND chat_id=+value AND direction='in' ORDER BY seq DESC LIMIT 1) FROM json_each(?))",
            (wanted,)).fetchone()[0] or "[]"
    return {int(chat): transport for chat, transport in json.loads(page)
            if chat is not None and isinstance(transport, dict)}


def transport_witnesses(root: Any, *, skip_chat_ids: Iterable[int], chat_ids: Optional[Iterable[int]] = None):
    """Project distinct inbound routes and positive delivery receipts; a supplied room set bounds both reads."""
    fields = ("provider", "account_id", "conversation_id", "thread_id")
    coordinates = ", ".join(f"json_extract(body, '$.transport.{field}')" for field in fields)
    route = f"json_array(chat_id, {coordinates})"
    selected = None if chat_ids is None else set(chat_ids) - set(skip_chat_ids)
    rooms, index = (("SELECT chat_id FROM rooms WHERE chat_id NOT IN (SELECT value FROM json_each(?))", "dialogue_kind")
                    if selected is None else ("SELECT value FROM json_each(?) WHERE value IN (SELECT chat_id FROM rooms)", "dialogue_room"))
    params = json.dumps(sorted(set(skip_chat_ids) if selected is None else selected))
    with transaction(root, write=False) as conn:
        rows = conn.execute(
            f"SELECT {route} FROM dialogue INDEXED BY dialogue_inbound WHERE stream='chat' AND direction='in' "
            f"AND chat_id IN ({rooms}) AND json_type(body, '$.transport')='object' UNION "
            f"SELECT {route} FROM dialogue INDEXED BY {index} WHERE stream='chat' AND kind='presence_delivery' "
            f"AND direction='out' AND chat_id IN ({rooms}) AND json_extract(body, '$.transport.delivery.state') IN ('accepted', 'delivered')",
            (params, params)).fetchall()
    return [(chat, dict(zip(fields, parts))) for chat, *parts in (json.loads(encoded) for (encoded,) in rows)]


def newest(root: Any, stream: str, *, limit: int, before: Optional[int] = None) -> List[Row]:
    """The stream's newest rows below ``before`` (its end when None), oldest first."""
    with transaction(root, write=False) as conn:
        records = conn.execute(f"{_SELECT} WHERE stream=? AND seq<? ORDER BY seq DESC LIMIT ?",
                               (stream, _bound(before), limit)).fetchall()
    return [_row(record) for record in reversed(records)]


def _bound(before: Optional[int]) -> int:
    return (1 << 62) if before is None else int(before)


def probe_rows(root: Any, stream: str, keys: Iterable[Tuple[str, Any]], *, before: Optional[int] = None,
               lower: int = 0, limit: int = 200, newest_first: bool = True,
               max_bytes: int | ReadBudget | None = None, existing_only: bool = False,
               seqs: Iterable[int] = (), kind: Optional[str] = None, direction: Optional[str] = None) -> List[Row]:
    """Rows in ``[lower, before)`` matching a key or exact coordinate; ``kind`` and ``direction`` filter before ``limit``.
    ``("chat_id", None)`` probes NULL chats; ``existing_only`` requires an on-disk store. Decoding follows release.
    ``ReadBudget`` charges snapshot bodies, an integer bounds allocated spans; both include the crossing row."""
    with transaction(root, write=False, existing_only=existing_only) as conn:
        probed = _probe(conn, stream, keys, before=before, lower=lower, limit=limit, newest_first=newest_first,
                        max_bytes=max_bytes, seqs=seqs, kind=kind, direction=direction)
    return _probed(*probed)


def has_probe_rows(root, stream, keys, *, lower, before, seqs=()) -> bool:
    """Whether the same bounded union has an older candidate, without reading its body."""
    with transaction(root, write=False) as conn:
        return bool(_probe_seqs(conn, stream, keys, lower=lower, before=before, limit=1, seqs=seqs))


def _probed(chosen: List[int], pages: List[bytes]) -> List[Row]:
    """``_probe``'s winning rows in its order once its read closed: a record waits for its turn beside its page only."""
    records, held, rows = _records(pages), {}, []
    for seq in chosen:  # in its pages' order; a winner without its row: KeyError after the rows before it, as before
        while seq not in held and (record := next(records, None)) is not None:
            held[record["seq"]] = record
        rows.append(_row(held.pop(seq)))
    return rows


def _probe(conn: sqlite3.Connection, stream: str, keys: Iterable[Tuple[str, Any]], *, before: Optional[int],
           lower: int, limit: int, newest_first: bool, max_bytes: int | ReadBudget | None = None,
           seqs: Iterable[int] = (), kind: Optional[str] = None, direction: Optional[str] = None) -> Tuple[List[int], List[bytes]]:
    """Capture the winners, decoded after release. One indexed statement per column binds its keys as one JSON list.
    The union's first ``limit`` need only each arm's first ``limit``; adding keys does not enlarge an arm's return."""
    found = _probe_seqs(conn, stream, keys, before=before, lower=lower, limit=limit, newest_first=newest_first,
                        seqs=seqs, kind=kind, direction=direction)
    chosen = heapq.nlargest(limit, found) if newest_first else heapq.nsmallest(limit, found)
    if isinstance(max_bytes, ReadBudget):
        chosen = max_bytes.take(conn, stream, chosen)
    elif max_bytes is not None:
        chosen = within_bytes(conn, stream, chosen, max_bytes)
    # 500 coordinates a page at most, as every addressed read (Python 3.10 has no getlimit: 999, our SQLite floor's).
    variables = conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER) if hasattr(conn, "getlimit") else 999
    return chosen, _pages_at(conn, stream, chosen, min(500, variables - 1))


def _probe_seqs(conn: sqlite3.Connection, stream: str, keys: Iterable[Tuple[str, Any]], *, before: Optional[int],
                lower: int = 0, limit: Optional[int] = None, newest_first: bool = False, only: Optional[Iterable[int]] = None,
                seqs: Iterable[int] = (), kind: Optional[str] = None, direction: Optional[str] = None) -> set:
    """Indexed candidate coordinates, batched per column, optionally within ``only`` (a page of another index). No limit
    means the complete candidate union (message dating orders it by event time); else at most ``limit`` per column."""
    values: Dict[str, list] = {}
    for column, value in dict.fromkeys(tuple(keys)):
        if column not in _PROBE_INDEX:
            raise ValueError(f"not a dialogue probe column: {column!r}")
        if value is not None or column == "chat_id":  # the partial indexes hold only rows that carry the fact
            values.setdefault(column, []).append(value)
    found = set()
    tail, bounds = " AND seq<? AND seq>=?", (_bound(before), lower)
    exact = {column: value for column, value in (("kind", kind), ("direction", direction)) if value is not None}
    tail, bounds = tail + "".join(f" AND {column}=?" for column in exact), (*bounds, *exact.values())
    if only is not None:
        tail += " AND seq IN (SELECT value FROM json_each(?))"
        bounds += (json.dumps(list(only)),)
    if limit is not None:
        tail += f" ORDER BY seq {'DESC' if newest_first else 'ASC'} LIMIT ?"
        bounds += (limit,)
        if limit <= 0:
            return found

    def take(select, *parameters):
        found.update(json.loads(conn.execute(f"SELECT json_group_array(seq) FROM ({select}{tail})",
                                            (stream, *parameters, *bounds)).fetchone()[0]))

    for column, listed in values.items():
        if column == "appearance":  # one seek per key of the derived index; absent before its first row
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='room_appearances'").fetchone():
                source = "room_appearances" + (" JOIN dialogue USING (stream, seq)" if exact else "")
                take(f"SELECT DISTINCT seq FROM {source} WHERE stream=? AND key IN (SELECT value FROM json_each(?))",
                     json.dumps(listed))
            continue
        index, extra = _PROBE_INDEX[column], ""
        if column == "telegram_inbound_chat":  # older stores use the ordinary inbound index until maintenance
            index = "dialogue_telegram_inbound" if has_telegram_inbound_index(conn) else "dialogue_inbound"
            column, extra = "chat_id", f" AND {_TELEGRAM_INBOUND}"
        seek = f"SELECT seq FROM dialogue INDEXED BY {index} WHERE stream=? AND {column}"
        if None in listed:  # the chat-less rows, through the full room index
            take(seek + " IS NULL")
        if nonnull := [value for value in listed if value is not None]:
            take(seek + " IN (SELECT +value FROM json_each(?))" + extra, json.dumps(nonnull))  # column affinity
    if seqs:
        take("SELECT seq FROM dialogue WHERE stream=? AND seq IN (SELECT value FROM json_each(?))", json.dumps(list(seqs)))
    return found


def first_room_row(root: Any, chat_id: int, client_message_id: str) -> Optional[Row]:
    """The named physical row if it opens this room's known history. This optional witness never waits."""
    if not present(root):
        return None
    with transaction(root, write=False, wait_sec=0) as conn:
        row = conn.execute("SELECT seq, client_message_id FROM dialogue INDEXED BY dialogue_room "
                           "WHERE stream='chat' AND chat_id=? ORDER BY seq LIMIT 1", (chat_id,)).fetchone()
        if row is None or row["client_message_id"] != client_message_id or not _planned(conn, root) or conn.execute(
            "SELECT 1 FROM import_ledger INDEXED BY ledger_state "
            "WHERE stream='chat' AND state IN ('pending', 'mismatch') AND base<? LIMIT 1", (row["seq"],),
        ).fetchone() or conn.execute("SELECT 1 FROM skipped WHERE stream='chat' AND seq<? LIMIT 1",
                                    (row["seq"],)).fetchone():
            return None
        record = conn.execute(f"{_SELECT} WHERE stream='chat' AND seq=?", (row["seq"],)).fetchone()
    return _row(record)


def task_rows(root: Any, task_ids: Iterable[str], *, stream: str, after: int = -1,
              before: Optional[int] = None, limit: int = 1000) -> List[Row]:
    """A task tree's rows in one stream, oldest first: every row whose task, parent, root or
    ``subagent_task_id`` (a child's rows written under its parent's task) is one of ``task_ids``
    and lies after ``after`` and before ``before`` (a captured boundary, or the live end)."""
    keys: List[Tuple[str, Any]] = [(column, task) for task in task_ids for column in _TASK_KEYS]
    return probe_rows(root, stream, keys, lower=after + 1, before=before, limit=limit, newest_first=False)


def accepted_row(root: Any, chat_id: Optional[int], client_message_id: str) -> Optional[Row]:
    """The inbound row ``(chat_id, client_message_id)`` names (the newest), as the full chain scan
    answered. While the chat archive is still importing, a miss is checked against the segments
    not yet imported (``dialogue_import.scan_pending``): unknown is never answered "absent"."""
    if not client_message_id:
        return None
    _plan_first(pathlib.Path(root))
    with transaction(root, write=False) as conn:
        record = _existing_named(conn, chat_id, client_message_id)
        importing = record is None and conn.execute(
            "SELECT 1 FROM import_ledger WHERE stream='chat' AND state='pending' LIMIT 1").fetchone() is not None
    if record is not None:
        return _row(record)
    if importing:
        from ouroboros.dialogue_import import scan_pending

        return scan_pending(root, chat_id, client_message_id)
    return None


def rows_by_client_id(root: Any, client_message_id: str, *, stream: str = "chat", chat_id: Any = -1,
                      limit: int = 50) -> List[Row]:
    """The rows carrying a client message id (any direction), newest first; ``chat_id`` narrows
    when given (``None`` for rows without one)."""
    if not client_message_id:
        return []
    where, params = (" AND chat_id IS ?", (chat_id,)) if chat_id != -1 else ("", ())
    with transaction(root, write=False) as conn:
        records = conn.execute(f"{_SELECT} INDEXED BY dialogue_named WHERE stream=? AND client_message_id=?{where} "
                               "ORDER BY seq DESC LIMIT ?", (stream, client_message_id, *params, limit)).fetchall()
    return [_row(record) for record in records]


def carried_ids(root: Any, client_message_ids: Iterable[str], *, stream: str = "chat") -> set:
    """The ids among ``client_message_ids`` some row of ``stream`` carries (``rows_by_client_id`` non-empty), in ONE
    step: one ``dialogue_named`` seek an id inside one statement, never a transaction an id (each releases the GIL).
    Ids travel as JSON: SQLite 3.44 and older (not 3.51) ask an id holding U+0000 by its prefix, as _probe_seqs."""
    wanted = list(dict.fromkeys(str(value) for value in client_message_ids if value))
    if not wanted:
        return set()
    with transaction(root, write=False) as conn:
        found = conn.execute("SELECT json_group_array(key) FROM json_each(?) WHERE EXISTS (SELECT 1 FROM dialogue "
                             "INDEXED BY dialogue_named WHERE stream=? AND client_message_id=+value)",
                             (json.dumps(wanted, ensure_ascii=False), stream)).fetchone()[0]
    return {wanted[index] for index in json.loads(found or "[]")}


def annotation_rooms(root: Any, message_ids: Iterable[str]) -> dict:
    """Resolve pre-room receipt ids in one indexed read. Only a unique readable owner row can wear the receipt;
    an unread line hides only itself."""
    return {message: source[0] for (room, message), source in annotation_sources(root, message_ids).items()
            if room is None and source}


def annotation_sources(root: Any, message_ids: Iterable[str]) -> dict:
    """Room/id and pre-room ids with one identifiable owner row, addressed together."""
    from ouroboros.chat_chain import format_address, row_address
    wanted = set(message_ids)
    if not wanted or not range_coverage(root, "chat")["imported"]:
        return {}  # an unread line hides only itself
    sources = {}
    with transaction(root, write=False) as conn:
        for record in conn.execute(
            "SELECT body FROM dialogue INDEXED BY dialogue_named WHERE stream='chat' "
            "AND client_message_id IN (SELECT value FROM json_each(?)) AND (direction='in' OR kind='quiz_answer')",
            (json.dumps(sorted(wanted)),),
        ):
            row = decode(record["body"])
            address = row_address(row)
            identity = (address["chat_id"], format_address(address))
            for room in (None, address["chat_id"]):
                key = (room, row["client_message_id"])
                if sources.setdefault(key, identity) != identity:
                    sources[key] = None
    return sources


def rows_by_identity(root: Any, chat_id: Optional[int], ts: str, *, stream: str = "chat") -> List[Row]:
    """The rows ``facts`` filed at ``(chat_id, ts)``, in order; a row's own key is ``chat_chain.row_slot``."""
    with transaction(root, write=False) as conn:
        records = conn.execute(f"{_SELECT} INDEXED BY dialogue_room_ts WHERE stream=? AND chat_id IS ? AND ts=? ORDER BY seq",
                               (stream, chat_id, ts)).fetchall()
    return [_row(record) for record in records]


def legacy_candidates(root: Any, gen: str, line: int) -> List[Row]:
    """Every chat row a legacy ``(gen, line)`` address may name, in chain order: ``gen`` the
    generation's first-line sha256 (``utils.jsonl_generation_signature``), ``line`` its physical
    line number. Two generations that start with the same line share a signature; the old
    reader checked each against the address's chat, time and hash -- the caller still does."""
    return legacy_candidates_of(root, [(gen, line)]).get((str(gen), int(line)), []) if gen and line else []


def legacy_candidates_of(root: Any, pairs: Iterable[Tuple[str, int]]) -> Dict[Tuple[str, int], List[Row]]:
    """The candidates of many ``(gen, line)`` addresses in one read: each address's rows in chain order (a chunk
    of addresses, then of rows, in ONE step each, as ``_page`` reads a page)."""
    wanted = sorted({(str(gen), int(line)) for gen, line in pairs if gen and line})
    seqs: Dict[Tuple[str, int], List[int]] = {}
    with transaction(root, write=False) as conn:
        for start in range(0, len(wanted), 250):
            chunk = wanted[start:start + 250]
            listed = conn.execute("SELECT json_group_array(json_array(gen, line, seq)) FROM legacy_addresses WHERE "
                                  + " OR ".join("(gen=? AND line=?)" for _pair in chunk),
                                  [value for pair in chunk for value in pair]).fetchone()[0]
            for gen, line, seq in json.loads(listed or "[]"):
                seqs.setdefault((gen, line), []).append(seq)
        pages = _pages_at(conn, "chat", sorted({seq for listed in seqs.values() for seq in listed}))
    rows = {record["seq"]: _row(record) for record in _records(pages)}
    return {pair: [rows[seq] for seq in sorted(seqs.get(pair, ())) if seq in rows] for pair in wanted}


def legacy_address(root: Any, seq: int) -> Optional[Tuple[str, int]]:
    """The ``(gen, line)`` an imported chat row had (``None`` for a row appended here)."""
    return legacy_addresses(root, [seq]).get(int(seq))


def legacy_addresses(root: Any, seqs: Iterable[int]) -> Dict[int, Tuple[str, int]]:
    """The ``(gen, line)`` each imported chat row had, for many rows in one indexed read (``legacy_seq``,
    a statement and ONE step per 500 rows, whatever the other rooms imported): a row's first in
    ``(gen, line)`` order when an alias gave it several; no entry for a row appended here."""
    wanted = sorted({int(seq) for seq in seqs})
    found: Dict[int, Tuple[str, int]] = {}
    with transaction(root, write=False) as conn:
        for start in range(0, len(wanted), 500):
            chunk = wanted[start:start + 500]
            listed = conn.execute("SELECT json_group_array(json_array(seq, gen, line)) FROM legacy_addresses "
                                  f"INDEXED BY legacy_seq WHERE seq IN ({','.join('?' * len(chunk))})",
                                  chunk).fetchone()[0]
            for seq, gen, line in sorted(json.loads(listed or "[]")):
                found.setdefault(seq, (gen, line))
    return found


def legacy_generation(root: Any, gen: str) -> Optional[Dict[str, Any]]:
    """The imported chat segment whose first-line signature is ``gen`` (the first in chain order
    when the signature repeats, as the chain reader chose): its ledger row -- ``id`` (the unit),
    ``name``, ``base`` (the coordinate of its first byte; a legacy ``(gen, byte offset)`` cursor
    is the coordinate ``base + offset``), ``size``, ``rows`` (its stored objects), ``stream_rows``
    (its stream rows outside A2A), ``ordinal_base``/``pos_base`` (the absolute counts before its
    first row, None until the archive is complete). ``None`` while the segment is not imported
    yet (its signature is read at import) or never existed: a caller then reports the range as
    still importing when ``dialogue_import.coverage`` says so, never as gone."""
    if not gen:
        return None
    with transaction(root, write=False) as conn:
        record = conn.execute("SELECT * FROM import_ledger WHERE stream='chat' AND gen=? AND state='done' ORDER BY base LIMIT 1",
                              (gen,)).fetchone()
    return None if record is None else dict(record)


def _gaps(conn: sqlite3.Connection, stream: str, lower: int, upper: int) -> int:
    return int(conn.execute("SELECT count(*) AS n FROM skipped WHERE stream=? AND seq>=? AND seq<?",
                            (stream, lower, upper)).fetchone()["n"])



def stream_end(root: Any, stream: str, *, existing_only: bool = False, strict_legacy: bool = False) -> int:
    """Next coordinate: a page's frozen upper bound and the change counter compared instead of a file's stat."""
    with transaction(root, write=False, existing_only=existing_only, strict_legacy=strict_legacy) as conn:
        record = conn.execute("SELECT next_seq FROM streams WHERE stream=?", (stream,)).fetchone()
    return 0 if record is None else int(record["next_seq"])


def room(root: Any, chat_id: int) -> Optional[Dict[str, Any]]:
    with transaction(root, write=False) as conn:
        record = conn.execute("SELECT * FROM rooms WHERE chat_id=?", (int(chat_id),)).fetchone()
    return None if record is None else dict(record)


_ROOM_COLUMNS = ("chat_id", "revision", "last_seq", "read_revision", "activity_at")


def rooms(root: Any) -> List[Dict[str, Any]]:
    """Every room the store knows (its revision, last chat row and activity), by chat id, captured in one
    step (``store_capture``): rows stepped one by one hand the interpreter lock over once per room."""
    with transaction(root, write=False) as conn:
        captured = capture(conn, f"SELECT {', '.join(_ROOM_COLUMNS)} FROM rooms", columns=_ROOM_COLUMNS)
    return captured.rows(key=lambda room: room["chat_id"])


def mark_room_read(root: Any, chat_id: int, revision: int) -> Dict[str, Any]:
    """The owner read the room through ``revision`` (never backwards); returns the room."""
    with transaction(root, write=True) as conn:
        if conn.execute("INSERT INTO rooms (chat_id, read_revision) VALUES (?, ?) ON CONFLICT(chat_id) DO UPDATE SET "
                        "read_revision=excluded.read_revision WHERE excluded.read_revision>rooms.read_revision",
                        (int(chat_id), int(revision))).rowcount:
            advance_revision(conn)
        return dict(conn.execute("SELECT * FROM rooms WHERE chat_id=?", (int(chat_id),)).fetchone())


def counts(root: Any) -> Dict[str, int]:
    """Rows per stream (tests and the import report; a full count, not a hot-path read)."""
    with transaction(root, write=False) as conn:
        return {record["stream"]: record["n"] for record in conn.execute("SELECT stream, count(*) AS n FROM dialogue GROUP BY stream")}


def iter_probes(root: Any, stream: str, keys: Iterable[Tuple[str, Any]], *, lower: int = 0, upper: Optional[int] = None,
                batch: int = 200, newest_first: bool = False, existing_only: bool = False,
                kind: Optional[str] = None) -> Iterator[Row]:
    """Deduplicated indexed probes in a frozen range, advancing by coordinate; no connection held across yields.
    ``existing_only`` never cuts a store over (``transaction``)."""
    if batch < 1:
        raise ValueError("a dialogue probe batch must be positive")
    keys = tuple(keys)
    if not keys:
        return
    upper = stream_end(root, stream, existing_only=existing_only) if upper is None else int(upper)
    while lower < upper:
        rows = probe_rows(root, stream, keys, lower=lower, before=upper,
                          limit=batch, newest_first=newest_first, existing_only=existing_only, kind=kind)
        yield from rows
        if len(rows) < batch:
            return
        if newest_first:
            upper = rows[-1].seq
        else:
            lower = rows[-1].seq + 1


def range_coverage(root: Any, stream: str, *, lower: int = 0,
                   upper: Optional[int] = None) -> Dict[str, Any]:
    """``dialogue_import.coverage`` for segments intersecting ``[lower, upper)``. An older pending archive
    leaves a fully imported recent page complete. This read may start normal cutover but never the archive job.
    ``gaps`` counts imported lines skipped at offsets in the range (``skipped_between``), never rows."""
    if stream not in STREAMS:
        raise ValueError(f"not a dialogue stream: {stream!r}")
    with transaction(root, write=False) as conn:
        counts = {record["state"]: record["n"] for record in conn.execute(
            "SELECT state, count(*) AS n FROM import_ledger INDEXED BY ledger_state "
            "WHERE stream=? AND state IN ('pending', 'mismatch') AND base<? AND base+size>? "
            "GROUP BY state", (stream, _bound(upper), lower))} if lower < _bound(upper) else {}
        gaps = _gaps(conn, stream, lower, _bound(upper))
        planned = _planned(conn, root)
    pending, mismatch = int(counts.get("pending", 0)), int(counts.get("mismatch", 0))
    if not planned:  # a cutover that failed after ``create``: the chain files are still to plan and import
        pending = max(pending, 1)
    return {"imported": not pending and not mismatch, "pending": pending, "mismatch": mismatch, "gaps": gaps,
            **({} if planned else {"unplanned": True})}


class HistoryGap(StoreError):
    """A recorded gap in the source, distinct from a failed read or work still pending."""


def require_imported(root: Any, stream: str, *, lower: int = 0, upper: Optional[int] = None) -> None:
    """Require coverage to prove absence or a complete fold. Partial readers use ``range_coverage``."""
    if stream not in STREAMS:
        raise ValueError(f"not a dialogue stream: {stream!r}")
    if lower < (bound := _bound(upper)):
        with transaction(root, write=False) as conn:
            missing = _unimported(conn, root, stream, lower, bound)
        _raise_unimported(missing)


def _unimported(conn: sqlite3.Connection, root: Any, stream: str, lower: int, bound: int) -> str:
    """In this snapshot of ``[lower, bound)``: "mismatch" before "pending", else "". One indexed probe per state."""
    def holds(state: str) -> bool:
        return conn.execute(
            "SELECT 1 FROM import_ledger INDEXED BY ledger_state WHERE stream=? AND state=? AND base<? "
            "AND base+size>? LIMIT 1", (stream, state, bound, lower)).fetchone() is not None

    return "mismatch" if holds("mismatch") else "pending" if holds("pending") or not _planned(conn, root) else ""


def _raise_unimported(missing: str) -> None:
    if missing == "mismatch":
        raise HistoryGap("Dialogue history: a segment could not be imported")
    if missing:
        raise StoreMigrating("Dialogue history is still importing")


def generation_metadata(root: Any, stream: str) -> List[Dict[str, Any]]:
    """Imported generations and the live counting unit for whole-stream recall and legacy cursor translation.
    Addressed room and row readers never enumerate this catalogue."""
    with transaction(root, write=False) as conn:
        return [dict(record) for record in conn.execute(
            "SELECT * FROM import_ledger WHERE stream=? ORDER BY base, id", (stream,))]


def last_legacy_generation(root: Any, *, gen: str = "", name: str = "") -> Optional[Dict[str, Any]]:
    """Appended read function (Q1b2 M): the last matching legacy segment for a Presence byte cursor.

    Presence selected the last repeated first-line signature, unlike the memory
    ordinal cursor's first match. A named empty-live boundary uses its archive name.
    """
    column, value = ("name", name) if name else ("gen", gen)
    with transaction(root, write=False) as conn:
        record = conn.execute(f"SELECT * FROM import_ledger WHERE stream='chat' AND {column}=? "
                              "AND state='done' ORDER BY base DESC LIMIT 1", (value,)).fetchone()
    return None if record is None else dict(record)
