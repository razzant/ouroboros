"""Task-to-Project bindings as rows of ``state/current.sqlite`` (``task_bindings``, ``binding_texts``; schema 15).

A binding names the Project room a task's work lives in; ``projects_registry`` keeps the facade, the registry
lock that orders a bind with a deletion, and the room rule. One row per task: ``facts`` is the row exactly as
written without ``source_text`` (a non-dict legacy value too), beside the two projections a reader selects by:
``project_chat_id`` (the room index; only a positive signed-64-bit integer, else NULL with the value kept in
``facts``) and the ``text_digest`` of a retained copy. ``seq`` moves with every insert and with the one one-way enrichment
(a ref-less row gains its origin); ``first_seq``, the insertion ordinal, never moves: it orders every whole
map and the schema-1 export, so a warm and a cold process answer the same map bytes. A retained copy of the
owner's opening words (a cross-room origin) is stored once per exact byte sequence in ``binding_texts``,
keyed by the SHA-256 of its exact UTF-8 bytes (``surrogatepass``), never by ``source_ref.text_sha256``,
which hashes the whitespace-normalized words and stays the integrity check; TEXT when valid UTF-8, else
the exact bytes as a BLOB. ``meta``: ``bindings_epoch`` (minted with the table), ``bindings_seq``,
``bindings_import`` (the boot import's receipt: ``none``/``done``/``failed``/``owed``) and
``bindings_export`` (the export for an older body, which fences binds until it is abandoned or consumed).

Readers raise the store's typed errors; an import recorded ``failed`` or ``owed`` is ``StoreMigrating``,
never "no binding" (that is the recorded state, never a test of the legacy file's presence). The whole map
is one process-held slim projection per store file and ``(epoch, seq)``, refreshed by ``WHERE seq > ?``; it
serves only after a successful read of the current revision. A display (``display``) reads without waiting and,
when the store cannot answer now, shows the map this process last read (``last_known``, memory only).
The legacy file ``state/project_task_bindings.json`` is imported at boot (``import_legacy``, also at the
first write that creates the table) and archived byte-identical under ``archive/``; ``export_for_older_body``
writes it back, with every copy inline, for a body without this reader, and ``python -m
ouroboros.store_bindings export <root>`` does that offline for an image swapped by hand.
"""
from __future__ import annotations

import contextlib
import contextvars
import errno
import hashlib
import json
import logging
import os
import pathlib
import re
import shutil
import sqlite3
import sys
import threading
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ouroboros.utils import append_jsonl, machine_json, utc_now_iso

log = logging.getLogger(__name__)

TABLE, TEXTS = "task_bindings", "binding_texts"
VERSION = 15  # the store schema version that holds the tables
LEGACY_REL = pathlib.Path("state") / "project_task_bindings.json"
LEGACY_SCHEMA_VERSION = 1
ARCHIVE_PREFIX = "project_task_bindings_"
EPOCH, SEQ, IMPORT, EXPORT = "bindings_epoch", "bindings_seq", "bindings_import", "bindings_export"
_STATEMENTS = (
    f"CREATE TABLE IF NOT EXISTS {TABLE} (task_id TEXT PRIMARY KEY, first_seq INTEGER NOT NULL, seq INTEGER NOT NULL,"
    " project_chat_id INTEGER, text_digest TEXT, facts TEXT NOT NULL)",
    f"CREATE INDEX IF NOT EXISTS task_bindings_seq ON {TABLE}(seq)",
    f"CREATE INDEX IF NOT EXISTS task_bindings_room ON {TABLE}(project_chat_id, seq)",
    f"CREATE TABLE IF NOT EXISTS {TEXTS} (digest TEXT PRIMARY KEY, text NOT NULL)",
)
SCHEMA = "".join(statement + ";\n" for statement in _STATEMENTS)
_COLUMNS = ("project_chat_id", "text_digest")
_SLIM = ("task_id", "first_seq", "seq", "facts")
COPY_UNREADABLE = "source_text_unreadable"  # on a content reader's row: its retained copy is missing or damaged
_SURROGATE = re.compile("[\ud800-\udfff]")
_HELD: Dict[str, Tuple[Any, str, int, Dict[str, Any]]] = {}  # root -> (store file, epoch, seq, the slim map then)
_HELD_LOCK = threading.Lock()
_ONE_READ: contextvars.ContextVar = contextvars.ContextVar("bindings_one_read", default=None)


# ---------------------------------------------------------------------------------------------- the codec

def text_digest(text: str) -> str:
    """The key of a retained copy: SHA-256 of its exact UTF-8 bytes (a lone surrogate as its ``surrogatepass`` bytes)."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _stored(text: str) -> Any:
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return sqlite3.Binary(text.encode("utf-8", "surrogatepass"))


def _decoded(kind: str, value: Any) -> str:
    return bytes.fromhex(value).decode("utf-8", "surrogatepass") if kind == "blob" else str(value)


def _split(value: Any) -> Tuple[str, Optional[str], Optional[str]]:
    """``(facts, text, digest)``: only a string ``source_text`` leaves the facts."""
    if isinstance(value, dict) and isinstance(value.get("source_text"), str):
        text = value["source_text"]
        return machine_json({key: item for key, item in value.items() if key != "source_text"}), text, text_digest(text)
    return machine_json(value), None, None


def room_address(value: Any) -> int:
    """A room address as a binding names it: an exact positive integer SQLite holds losslessly, else 0 (never
    coerced: a JSON ``true`` is no chat 1, a value beyond signed 64 bits no room)."""
    return value if type(value) is int and 0 < value < 2 ** 63 else 0


def _columns(value: Any, digest: Optional[str]) -> Tuple[Any, ...]:
    """The projections: the room only when it is a room address (any other legacy value stays in ``facts`` alone,
    never failing the write), and the copy's digest."""
    return (room_address(value.get("project_chat_id") if isinstance(value, dict) else None) or None, digest)


def _put(txn: Any, tid: str, value: Any, seq: int, found: bool) -> int:
    """Write one row at ``seq``: its copy once by digest, then in place (the insertion ordinal stays) or new.
    Returns the number of copies inserted (0 or 1)."""
    facts, text, digest = _split(value)
    added = 0
    if text is not None:
        added = txn.conn.execute(f"INSERT OR IGNORE INTO {TEXTS} (digest, text) VALUES (?, ?)",
                                 (digest, _stored(text))).rowcount
    if found:
        txn.conn.execute(f"UPDATE {TABLE} SET seq=?, {', '.join(f'{name}=?' for name in _COLUMNS)}, facts=? "
                         "WHERE task_id=?", (seq, *_columns(value, digest), facts, tid))
    else:
        txn.conn.execute(f"INSERT INTO {TABLE} (task_id, first_seq, seq, {', '.join(_COLUMNS)}, facts) "
                         f"VALUES ({', '.join('?' * (4 + len(_COLUMNS)))})", (tid, seq, seq, *_columns(value, digest), facts))
    return added


def _joined(facts: Any, text: str) -> Dict[str, Any]:
    """The row as written: the copy back right after its ``source_ref``, where the writer put it."""
    row: Dict[str, Any] = {}
    for key, value in facts.items():
        row[key] = value
        if key == "source_ref":
            row["source_text"] = text
    row.setdefault("source_text", text)
    return row


# ---------------------------------------------------------------------------------------------- the schema

def upgrade(txn: Any, held: int, target: int) -> None:
    """The schema-15 step inside the store's version publication gate (``Txn.set_meta``): DDL and the epoch."""
    if held < VERSION <= target:
        for statement in _STATEMENTS:
            txn.conn.execute(statement)
        if txn.meta(EPOCH) is None:
            txn.set_meta(EPOCH, uuid.uuid4().hex)


def _present(txn: Any) -> bool:
    """Whether the store holds the table (memoized on the transaction): a store below schema 15 holds no binding."""
    held = getattr(txn, "_bindings", None)
    if held is None:
        held = txn._bindings = txn.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (TABLE,)).fetchone() is not None
    return held


def _drop_meta(txn: Any, key: str) -> None:
    txn.conn.execute("DELETE FROM meta WHERE key=?", (key,))


def _state(txn: Any) -> Dict[str, Any]:
    """The bindings' meta keys and the store's phase in ONE query."""
    found = {record[0]: json.loads(record[1]) for record in txn.conn.execute(
        "SELECT key, value FROM meta WHERE key IN (?, ?, ?, ?, 'phase')", (EPOCH, SEQ, IMPORT, EXPORT))}
    return {"epoch": str(found.get(EPOCH) or ""), "seq": int(found.get(SEQ) or 0),
            "import": found.get(IMPORT) or {}, "export": found.get(EXPORT), "phase": found.get("phase")}


def _point(epoch: str, seq: int) -> list:
    """A revision as its witnesses hold it: ``[epoch, seq]``; no binding yet is one point whatever the store (a
    store created meanwhile mints its epoch without changing what the bindings say)."""
    return [epoch, seq] if seq else ["", 0]


def _require_readable(state: Dict[str, Any]) -> None:
    """Bindings read only from a published store (or by the store's own service steps) whose import is ready: an
    export's or a retired store's rows, and an import recorded failed or owed, are typed-unavailable, never a map."""
    from ouroboros import store

    if (state.get("phase") or store.PUBLISHED) != store.PUBLISHED and not getattr(store._SERVICE, "active", False):
        raise store.StoreRetired(f"task bindings unavailable: the current store's phase is {state['phase']}")
    receipt = state["import"] if isinstance(state["import"], dict) else {}
    if receipt.get("state") in ("failed", "owed"):
        raise store.StoreMigrating(f"task bindings unavailable: their import is {receipt['state']}"
                                   f" ({receipt.get('reason') or receipt.get('error') or 'unknown'})")


def _require_writable(txn: Any, state: Dict[str, Any]) -> None:
    from ouroboros import store

    if not _present(txn):
        raise store.StoreMigrating("task bindings unavailable: the store predates their table")
    _require_readable(state)
    if state["export"]:
        raise store.StoreRetired("task bindings are handed to an older body (export at "
                                 f"{(state['export'] or {}).get('at') or 'unknown'}); binds wait for the switch's end")


# ---------------------------------------------------------------------------------------------- reads

class _Rows:
    """The rows one read captured in ONE aggregate step (``store_capture``), each with its copy joined when asked;
    decoded only after the transaction ended. No table: no rows."""

    __slots__ = ("captured", "texts")

    def __init__(self, txn: Any, where: str = "", params: Tuple[Any, ...] = (), *, texts: bool = False) -> None:
        from ouroboros.store_capture import capture

        self.texts, self.captured = texts, None
        if _present(txn):
            joined = (", typeof(t.text) AS kind, CASE WHEN typeof(t.text)='blob' THEN hex(t.text) ELSE t.text END AS value"
                      f" FROM {TABLE} b LEFT JOIN {TEXTS} t ON t.digest = b.text_digest") if texts else f" FROM {TABLE} b"
            sql = ("SELECT b.task_id AS task_id, b.first_seq AS first_seq, b.seq AS seq, b.facts AS facts, "
                   "b.text_digest AS text_digest" + joined + (f" {where}" if where else ""))
            self.captured = capture(txn.conn, sql, params, (*_SLIM, "text_digest", *(("kind", "value") if texts else ())))

    def tuples(self) -> List[tuple]:
        return [] if self.captured is None else sorted(self.captured.tuples(), key=lambda record: record[1])

    def full(self) -> List[Tuple[str, Any, bool]]:
        """``(task id, row, intact)`` in insertion order; a row whose copy is missing or damaged is not intact."""
        out = []
        for record in self.tuples():
            task_id, value, digest = str(record[0]), json.loads(record[3]), record[4]
            try:
                text = _decoded(record[5], record[6]) if digest and record[5] in ("text", "blob") else None
            except ValueError:  # bytes no surrogatepass decoding gives back: this row's copy, not the read, is damaged
                text = None
            intact = not digest or (text is not None and text_digest(text) == digest)
            out.append((task_id, _joined(value, text) if digest and intact else value, intact))
        return out


def _read(root: Any, where: str, params: Tuple[Any, ...] = ()) -> "_Rows":
    """One read of the rows ``where`` selects, their copies joined: typed errors when the bindings cannot be read now."""
    from ouroboros import store

    with store.open_store(root, write=False) as txn:
        _require_readable(_state(txn))
        return _Rows(txn, where, params, texts=True)


def _marked(row: Any, intact: bool) -> Any:
    """A content reader's row: one whose retained copy is missing or damaged says so (``COPY_UNREADABLE``), so its
    words read as a named gap, never as absent; the store holds no such key."""
    return {**row, COPY_UNREADABLE: True} if not intact and isinstance(row, dict) else row


def task_row(root: Any, task_id: str) -> Tuple[bool, Any]:
    """``(held, value)``: whether the store holds a binding for the task and its value as written (its copy joined;
    a held value can be a malformed legacy ``None``). Typed store errors propagate; a copy that is missing or
    damaged leaves the row without it, marked (``_marked``; the export names it too)."""
    for tid, row, intact in _read(root, "WHERE b.task_id=?", (str(task_id),)).full():
        if not intact:
            log.warning("The retained opening of task %s's binding is missing or damaged", tid)
        return True, _marked(row, intact)
    return False, None


def room_rows(root: Any, chat_id: int) -> List[Dict[str, Any]]:
    """Every row of one Project room with its copy joined, in insertion order (the room index; texts of this
    room only). A row whose copy is missing or damaged comes without it, marked (``_marked``)."""
    return [_marked(row, intact) for _tid, row, intact in _read(root, "WHERE b.project_chat_id=?", (int(chat_id),)).full()
            if isinstance(row, dict)]


def with_texts(root: Any, rows: Iterable[Any]) -> List[Any]:
    """``rows`` (slim projection rows, or full ones) with each retained copy joined by the row's own task id."""
    rows = list(rows)
    wanted = sorted({str(row["task_id"]) for row in rows if isinstance(row, dict)
                     and "source_text" not in row and isinstance(row.get("task_id"), str)})
    if not wanted:
        return rows
    found = _read(root, "WHERE b.task_id IN (SELECT value FROM json_each(?)) AND b.text_digest IS NOT NULL",
                  (json.dumps(wanted),))
    read = found.full()
    copies = {tid: row["source_text"] for tid, row, intact in read if intact and isinstance(row, dict)}
    damaged = {tid for tid, _row, intact in read if not intact}
    return [(_joined(row, copies[row["task_id"]]) if row.get("task_id") in copies else _marked(row, False))
            if isinstance(row, dict) and "source_text" not in row and row.get("task_id") in copies.keys() | damaged
            else row for row in rows]


def revision(root: Any) -> Tuple[str, int]:
    """``(epoch, seq)`` of ROOT's bindings: one meta read; typed errors when they cannot be read now."""
    from ouroboros import store

    with store.open_store(root, write=False) as txn:
        state = _state(txn)
    _require_readable(state)
    return tuple(_point(state["epoch"], state["seq"]))


def rooms_since(root: Any, seq: Optional[int]) -> Tuple[set, list]:
    """The Project rooms of the bindings written after ``seq`` (every bound room for ``None``) and the current
    revision ``[epoch, seq]``, in one read (the sequence index); typed errors when they cannot be read now."""
    from ouroboros import store
    from ouroboros.store_capture import capture

    with store.open_store(root, write=False) as txn:
        state = _state(txn)
        _require_readable(state)
        captured = capture(txn.conn, f"SELECT DISTINCT project_chat_id AS chat FROM {TABLE} WHERE seq > ? AND "
                           "project_chat_id IS NOT NULL", (-1 if seq is None else int(seq),),
                           ("chat",)) if _present(txn) else None
    return {int(record[0]) for record in (captured.tuples() if captured else [])}, _point(state["epoch"], state["seq"])


@contextlib.contextmanager
def one_read():
    """One operation over many roots or rows (a roster, the roots one message may address, one events pass) reads
    each data root's bindings once: the first current read inside is remembered with its outcome (the map, or the
    typed unavailability a later strict read raises again without a second wait; a busy store is read again, its
    contention transient); a display's fallback is never remembered, and this context's own bind forgets the root.
    Nested inside another, it is that operation's (one read still). Nothing outlives the outermost operation."""
    if _ONE_READ.get() is not None:
        yield
        return
    token = _ONE_READ.set({})
    try:
        yield
    finally:
        _ONE_READ.reset(token)


@contextlib.contextmanager
def read_before(root: Any, wait_sec: Optional[float] = None):
    """An operation that reads ROOT's bindings under a lock it must never hold through a store wait (the queue lock):
    their one current read is taken here, before that lock (within ``wait_sec`` when given), and every read inside
    is served from it (``one_read``): the lock spans memory only. A failure is remembered and raised where the
    bindings are read, typed, with no wait there. A placement committed between this read and the lock is not in it
    (disclosed: the placement marks its queued row under Q itself)."""
    from ouroboros import store

    outer = _ONE_READ.get()  # inside a plain operation (an events pass) a before-Q read is its own
    token = _ONE_READ.set({}) if outer is not None and None not in outer else None
    try:
        with one_read():
            _ONE_READ.get()[None] = True  # read before a lock: its contention is its answer, never read again under it
            try:
                with store.acquisition_budget(wait_sec) if wait_sec is not None else contextlib.nullcontext():
                    projection(root)
            except store.StoreError:
                pass  # remembered, contention too: the read under the lock raises it again with no store wait
            yield
    finally:
        if token is not None:
            _ONE_READ.reset(token)


def projection(root: Any) -> Dict[str, Any]:
    """The whole slim map ``{task_id: row without its copy}`` in insertion order, one object per store file and
    ``(epoch, seq)`` shared by this process (no reader mutates it), served only after a successful read of the
    current revision (inside ``one_read``, that operation's own read); a failed read raises its typed error."""
    from ouroboros import store

    key = str(pathlib.Path(root))
    scope = _ONE_READ.get()
    if scope is not None and key in scope:
        if isinstance(scope[key], store.StoreError):
            raise scope[key]
        return scope[key]
    try:
        rows = _current(root, key)
    except store.StoreError as exc:
        if scope is not None and (None in scope or not isinstance(exc, store.StoreBusy)):
            scope[key] = exc  # contention is transient in a pass; read before a lock it is that operation's answer
        raise
    if scope is not None:
        scope[key] = rows
    return rows


def display(root: Any) -> Dict[str, Any]:
    """The map a display shows: read now without waiting, else (the store busy or unable to answer) the map this
    process last read (``last_known``; none when it read none). Only a current read is remembered by ``one_read``.
    A display never fails on SQLite's errors, typed or untyped: a reader standing in for the store's own (a read-only
    report's immutable one raises them untyped) is unable to answer too, and a memory capture goes on without it."""
    from ouroboros import store

    key = str(pathlib.Path(root))
    scope = _ONE_READ.get()
    if scope is not None and key in scope:
        return last_known(root) if isinstance(scope[key], store.StoreError) else scope[key]
    try:
        with store.acquisition_budget(0):
            rows = _current(root, key)
    except store.StoreError:
        return last_known(root)
    except sqlite3.Error:
        log.warning("task bindings unreadable by a stand-in store reader; the display shows the last-known map",
                    exc_info=True)
        return last_known(root)
    if scope is not None:
        scope[key] = rows
    return rows


def last_known(root: Any) -> Dict[str, Any]:
    """The map this process last read for ROOT (memory only: no store acquisition), ``{}`` when none."""
    held = _HELD.get(str(pathlib.Path(root)))
    return held[3] if held is not None else {}


def _identity(root: Any) -> Any:
    """The store file's identity: a replaced file (a restored copy) is never answered from the map of another."""
    from ouroboros import store

    try:
        info = os.stat(store.store_path(root))
    except OSError:
        return None
    return (info.st_dev, info.st_ino)


def _current(root: Any, key: str) -> Dict[str, Any]:
    from ouroboros import store

    identity, held = _identity(root), _HELD.get(key)
    held = held if held is not None and held[0] == identity else None
    with store.open_store(root, write=False) as txn:
        state = _state(txn)
        _require_readable(state)
        if held is not None and held[1:3] == (state["epoch"], state["seq"]):
            return held[3]
        delta = held is not None and held[1] == state["epoch"] and held[2] < state["seq"]
        records = _Rows(txn, "WHERE b.seq > ?", (held[2],)) if delta else _Rows(txn)
    rows: Dict[str, Any] = dict(held[3]) if delta else {}
    for task_id, _first, _seq, facts, _digest in records.tuples():
        rows[str(task_id)] = json.loads(facts)
    with _HELD_LOCK:
        current = _HELD.get(key)
        if current is None or current[:2] != (identity, state["epoch"]) or current[2] <= state["seq"]:
            _HELD[key] = (identity, state["epoch"], state["seq"], rows)
    return rows


def forget(root: Any = None) -> None:
    """Drop the held map (of ROOT, or of every root): a replaced store, a test's fresh root."""
    with _HELD_LOCK:
        if root is None:
            _HELD.clear()
        else:
            _HELD.pop(str(pathlib.Path(root)), None)


# ---------------------------------------------------------------------------------------------- the writer

def prepare(root: Any) -> None:
    """Before any lock a bind takes: a store below schema 15 gets its tables (the import owner's upgrade, under the
    caller's acquisition budget) and, when this first write creates them, a legacy file ROOT holds is imported."""
    from ouroboros import store

    with store.open_store(root, write=False) as txn:
        ready = int(txn.meta("schema_version") or 1) >= VERSION and _present(txn)
        receipt = txn.meta(IMPORT) if ready else None
    if not ready:
        from ouroboros.store_import import upgrade_current_schema

        upgrade_current_schema(root)
    if receipt is None:
        import_legacy(root)


def bind(root: Any, row: Dict[str, Any], origin: Dict[str, Any]) -> Tuple[Dict[str, Any], str, list, list]:
    """Store ``row`` (a whole binding) for its task in one transaction: insert it, or give a ref-less row of the
    same Project the ``origin`` fields it lacks (one-way); an existing ref is never changed, another Project is a
    ``ValueError`` (a binding is immutable). Returns ``(stored row, "inserted"|"enriched"|"unchanged", start,
    end)``, ``start``/``end`` the ``[epoch, seq]`` before and after (equal when nothing was written)."""
    from ouroboros import store

    tid = str(row["task_id"])
    with store.open_store(root, write=True) as txn:
        state = _state(txn)
        _require_writable(txn, state)
        found = _Rows(txn, "WHERE b.task_id=?", (tid,), texts=True).full()  # a write: decided inside it
        existing = found[0][1] if found else None
        start = _point(state["epoch"], state["seq"])
        outcome = "inserted"
        if isinstance(existing, dict):
            bound = str(existing.get("project_id") or "")
            if bound != row["project_id"]:
                raise ValueError(f"task {tid!r} is already bound to project {bound!r}; project binding is immutable")
            if isinstance(existing.get("source_ref"), dict) or "source_ref" not in origin:
                return dict(existing), "unchanged", start, start
            row = {key: value for key, value in existing.items() if key != "origin_absent"}
            row.update(origin)  # the ref-less row gains its origin and keeps its binding time and room
            outcome = "enriched"
        epoch = state["epoch"] or uuid.uuid4().hex
        seq = state["seq"] + 1
        _put(txn, tid, row, seq, bool(found))
        if not state["epoch"]:
            txn.set_meta(EPOCH, epoch)
        txn.set_meta(SEQ, seq)
    scope = _ONE_READ.get()
    if scope is not None:
        scope.pop(str(pathlib.Path(root)), None)  # this operation's later reads see its own bind
    return dict(row), outcome, start, [epoch, seq]


# ---------------------------------------------------------------------------------------------- the import

def legacy_path(root: Any) -> pathlib.Path:
    return pathlib.Path(root) / LEGACY_REL


def _archive_path(root: Any, sha: str) -> pathlib.Path:
    return pathlib.Path(root) / "archive" / f"{ARCHIVE_PREFIX}{sha}.json"


def _parse_legacy(raw: bytes) -> Dict[str, Any]:
    """The strict parse: an unreadable, malformed or bindings-less file raises, never reads as no bindings."""
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("bindings"), dict):
        raise ValueError("the legacy bindings file holds no bindings object")
    return data["bindings"]


def _expected_export(root: pathlib.Path, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The completed export this root still expects back: the store's own (its fence), else the one a version
    switch's receipt records for a store retired since (``state/switch_receipt.json``) that no merge consumed."""
    if isinstance(state["export"], dict):
        return state["export"] if state["export"].get("status") == "completed" else None
    from ouroboros.utils import read_json_dict

    switch = read_json_dict(root / "state" / "switch_receipt.json") or {}
    step = (switch.get("steps") or {}).get("bindings")
    merged = (state["import"] or {}).get("merged_exports") or []
    if (isinstance(step, dict) and step.get("status") == "completed" and step.get("sha256") not in merged
            and (switch.get("abandonment") or {}).get("status") != "completed"):  # an abandoned switch owes nothing
        return {**step, "retired_store": True}
    return None


def _merge(txn: Any, root: pathlib.Path, bindings: Dict[str, Any], sha: str, state: Dict[str, Any]) -> Dict[str, Any]:
    """One transaction: absent rows inserted in file order, a ref-less row enriched one way, identical rows left;
    a row naming another Project keeps the table's and writes ``binding_import_conflict`` with both values."""
    seq, counts, conflicts = state["seq"], {"rows": len(bindings), "inserted": 0, "enriched": 0, "texts": 0}, []
    epoch = state["epoch"] or uuid.uuid4().hex
    table = {tid: row for tid, row, _intact in _Rows(txn, texts=True).full()}  # one read of the table
    for tid, value in bindings.items():
        tid = str(tid)
        found = tid in table
        existing = table.get(tid)
        if found and existing == value:
            continue
        if found:
            if not (isinstance(existing, dict) and isinstance(value, dict)):
                continue  # a malformed value on either side: the table's stays
            if str(existing.get("project_id") or "") != str(value.get("project_id") or ""):
                conflicts.append({"task_id": tid, "kept": {key: existing.get(key) for key in ("project_id", "project_chat_id", "bound_at")},
                                  "file": {key: value.get(key) for key in ("project_id", "project_chat_id", "bound_at")}})
                value = {**existing, "import_conflict": {**conflicts[-1]["file"], "archived": _archive_path(root, sha).name}}
            elif isinstance(existing.get("source_ref"), dict) or not isinstance(value.get("source_ref"), dict):
                continue  # enrichment is one way
            else:
                value = {**{key: item for key, item in existing.items() if key != "origin_absent"},
                         **{key: item for key, item in value.items() if key.startswith("source_")}}
                counts["enriched"] += 1
        else:
            counts["inserted"] += 1
        seq += 1
        counts["texts"] += _put(txn, tid, value, seq, found)
        table[tid] = value
    if seq != state["seq"]:
        if not state["epoch"]:
            txn.set_meta(EPOCH, epoch)
        txn.set_meta(SEQ, seq)
    for conflict in conflicts:
        append_jsonl(root / "logs" / "events.jsonl", {"ts": utc_now_iso(), "type": "binding_import_conflict",
                                                      "archived": _archive_path(root, sha).name, **conflict})
    return {**counts, "conflicts": len(conflicts)}


def _verified(path: pathlib.Path, sha: str) -> bool:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() == sha
    except FileNotFoundError:
        return False


def _archive(root: pathlib.Path, source: pathlib.Path, sha: str) -> str:
    """Move the imported file byte-identical to ``archive/`` (idempotent by its content name). Across volumes the
    copy is staged beside the destination, synced and verified before it is published atomically; the source goes
    only once the destination holds its exact bytes (a torn earlier copy is replaced, never trusted)."""
    from ouroboros.store import fsync_directory

    target = _archive_path(root, sha)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not _verified(target, sha):
        try:
            os.replace(source, target)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            staged = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
            try:
                shutil.copyfile(source, staged)
                with open(staged, "r+b") as handle:
                    os.fsync(handle.fileno())
                if not _verified(staged, sha):
                    raise OSError("the staged archive copy does not hold the imported file's bytes")
                os.replace(staged, target)
            finally:
                staged.unlink(missing_ok=True)
        fsync_directory(target.parent)
    source.unlink(missing_ok=True)
    fsync_directory(source.parent)
    return target.name


def boot_state(txn: Any) -> Optional[Dict[str, Any]]:
    """The bindings' state read in the boot's own transaction (``store_import``), so a steady boot reads nothing more."""
    return _state(txn) if _present(txn) else None


def _no_file(path: pathlib.Path) -> bool:
    """Proven absence only: any error but ENOENT is the import's failure (recorded), never "no file"."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return True
    return False


def import_legacy(root: Any, *, state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The boot import (also run by the first write that creates the table): the legacy file merged in one
    transaction, then archived byte-identical, or removed when its bytes are this store's own unchanged export;
    the older writer's ``.lock`` name removed. A steady boot (receipt settled, no export, no legacy file, no return
    expected) reads and writes nothing more (``state``: the boot transaction's own read, ``boot_state``). Otherwise,
    before it reads the legacy file it records ``owed`` (pending), so readers are unavailable, never empty, until it
    records its outcome; any failure records ``failed`` with the error (readers unavailable, the file stays); a
    completed export this root expects back whose file is gone records ``owed`` and tells the owner once.
    Idempotent: a death after the commit finds the receipt and only finishes the move."""
    from ouroboros import store

    root = pathlib.Path(root)
    if state is None:
        with store.open_store(root, write=False) as txn:
            if not _present(txn):
                return {"state": "unavailable", "reason": "the store predates the bindings table"}
            state = _state(txn)
    prior = state["import"] if isinstance(state["import"], dict) else {}
    kept = {key: prior[key] for key in ("legacy", "merged_exports") if key in prior}
    try:
        source = legacy_path(root)
        if (prior.get("state") in ("none", "done") and state["export"] is None and _no_file(source)
                and _expected_export(root, state) is None):
            return dict(prior)  # steady: nothing to read, nothing to record
        if prior.get("state") not in ("failed", "owed"):  # a recorded failure or debt already reads as unavailable
            _record(root, {**kept, "state": "owed", "reason": "import_pending", "at": utc_now_iso()}, clear_export=False)
        return _import(root, source, state, prior, kept)
    except Exception as exc:
        outcome = {**kept, "state": "failed", "error": f"{type(exc).__name__}: {exc}", "at": utc_now_iso()}
        _record(root, outcome, clear_export=False)
        log.error("Task bindings import failed; the file stays and bindings read as unavailable", exc_info=True)
        return outcome


def record_failure(root: Any, exc: BaseException) -> None:
    """Best effort for an import that escaped (the boot step's last line): ``failed`` with the error, so readers
    answer unavailable, never an empty map."""
    from ouroboros import store

    try:
        with store.open_store(root, write=True) as txn:
            if _present(txn):
                prior = txn.meta(IMPORT) if isinstance(txn.meta(IMPORT), dict) else {}
                txn.set_meta(IMPORT, {**{key: prior[key] for key in ("legacy", "merged_exports") if key in prior},
                                      "state": "failed", "error": f"{type(exc).__name__}: {exc}", "at": utc_now_iso()})
    except Exception:
        log.error("The failure of the task bindings import was not recorded", exc_info=True)


def _import(root: pathlib.Path, source: pathlib.Path, state: Dict[str, Any], prior: Dict[str, Any],
            kept: Dict[str, Any]) -> Dict[str, Any]:
    from ouroboros import store

    expected = _expected_export(root, state)
    try:
        raw = source.read_bytes()
    except FileNotFoundError:
        raw = None
    if raw is None:
        if expected is not None:
            same = prior.get("state") == "owed" and (prior.get("export") or {}).get("sha256") == expected.get("sha256")
            outcome = {**kept, "state": "owed", "reason": "expected_export_missing", "export": expected,
                       "notice": _missing_notice(expected)[0], "told": bool(same and prior.get("told")),
                       "at": prior.get("at") if same else utc_now_iso()}
            _record(root, outcome, clear_export=False)
            if not same:
                append_jsonl(root / "logs" / "events.jsonl", {"ts": utc_now_iso(), "type": "bindings_export_missing",
                                                              "export": expected, "message": outcome["notice"]})
        elif not prior or prior.get("state") in ("failed", "owed") or state["export"] is not None:
            outcome = {**kept, "state": "none" if not prior.get("legacy") else "done", "at": utc_now_iso(),
                       **({"lost_source": prior.get("file_sha256")} if prior.get("state") == "failed" else {})}
            _record(root, outcome, clear_export=True)
        else:
            outcome = dict(prior)
            _record(root, outcome, clear_export=False)  # the pending mark gives way to the receipt it replaced
    else:
        sha = hashlib.sha256(raw).hexdigest()
        own = isinstance(state["export"], dict) and state["export"].get("sha256") == sha
        try:
            bindings = {} if own else _parse_legacy(raw)
            with store.open_store(root, write=True) as txn:
                current = _state(txn)
                counts = ({"rows": len(bindings), "inserted": 0, "enriched": 0, "texts": 0, "conflicts": 0} if own
                          else _merge(txn, root, bindings, sha, current))
                merged = [*(kept.get("merged_exports") or []),
                          *([expected["sha256"]] if expected is not None and expected.get("sha256") else [])]
                outcome = {"state": "done", "legacy": bool(kept.get("legacy") or not own), "file_sha256": sha,
                           **counts, "at": utc_now_iso(), **({"merged_exports": merged} if merged else {})}
                txn.set_meta(IMPORT, outcome)
                _drop_meta(txn, EXPORT)
        except Exception as exc:
            outcome = {**kept, "state": "failed", "error": f"{type(exc).__name__}: {exc}", "file_sha256": sha,
                       "at": utc_now_iso()}
            _record(root, outcome, clear_export=False)
            log.error("Task bindings import failed; the file stays and bindings read as unavailable", exc_info=True)
            return outcome
        try:  # the receipt is committed: a move that fails leaves the file for the next boot to finish
            if own:
                source.unlink()
                store.fsync_directory(source.parent)
            else:
                outcome["archived"] = _archive(root, source, sha)
        except OSError:
            log.warning("The imported bindings file was not moved; the next boot finishes the move", exc_info=True)
            outcome["move_pending"] = True
    lock = source.with_name(source.name + ".lock")
    try:
        lock.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        log.warning("The older bindings lock name could not be removed", exc_info=True)
    forget(root)
    return outcome


def _record(root: pathlib.Path, receipt: Dict[str, Any], *, clear_export: bool) -> None:
    from ouroboros import store

    with store.open_store(root, write=True) as txn:
        txn.set_meta(IMPORT, receipt)
        if clear_export:
            _drop_meta(txn, EXPORT)


def _missing_notice(expected: Dict[str, Any]) -> tuple[str, dict]:
    """What the owner hears when a version switch exported the bindings for an older body and the file it should
    return is gone: readers stay unavailable (an empty table is never published over it), and the ways out."""
    from ouroboros.host_notice import phrase

    retired = " or recover it from the retired store the switch receipt names" if expected.get("retired_store") else ""
    return phrase("task_bindings_unavailable",
                  "The task bindings exported for an older version ({n} rows, {path}) did not come back, so which "
                  f"Project each task belongs to cannot be read. Put that file back{retired}, or Reset.",
                  n=expected.get("rows", "?"), path=LEGACY_REL)


def owed_notice(root: Any) -> str:
    return owed_notice_parts(root)[0]


def owed_notice_parts(root: Any) -> tuple[str, dict]:
    """What the owner has not heard yet about task bindings that cannot be read (``store_switch.startup_notice``
    sends it once): a missing expected return, a failed import, or an import still pending after its boot; else ""."""
    from ouroboros import store
    from ouroboros.host_notice import phrase

    with store.open_store(root, write=False) as txn:
        receipt = txn.meta(IMPORT) if _present(txn) else None
    if not isinstance(receipt, dict) or receipt.get("state") not in ("owed", "failed") or receipt.get("told"):
        return "", {}
    if existing := receipt.get("notice"):
        text, said = _missing_notice(receipt.get("export") or {})
        # Preserve an older writer's exact message without offering its contents for translation.
        return str(existing), said if existing == text else {}
    error = receipt.get("error")
    cause = "{error}" if error else "its import did not finish"
    return phrase("task_bindings_unavailable",
                  f"The task bindings file {{path}} could not be imported ({cause}), so which Project each task belongs "
                  "to cannot be read: Project rooms read as unavailable and binds wait. The next start retries it; "
                  "fix or move that file, or go back to the previous version (Restore keeps the file).",
                  path=LEGACY_REL, **({"error": error} if error else {}))


def notice_told(root: Any) -> None:
    from ouroboros import store

    with store.open_store(root, write=True) as txn:
        receipt = txn.meta(IMPORT)
        if isinstance(receipt, dict) and receipt.get("state") in ("owed", "failed"):
            txn.set_meta(IMPORT, {**receipt, "told": True})


# ---------------------------------------------------------------------------------------------- the export

def _encoded(payload: Dict[str, Any]) -> bytes:
    """The schema-1 file as the older writer wrote it (``machine_json``); any other lone surrogate escaped."""
    return _SURROGATE.sub(lambda match: f"\\u{ord(match[0]):04x}", machine_json(payload)).encode("utf-8")


def export_for_older_body(root: Any, *, door: str = "") -> Dict[str, Any]:
    """Write ``state/project_task_bindings.json`` (schema 1, every copy inline, insertion order) for a body that
    lacks this reader, under the registry writer lock so it covers the last admitted bind; binds stay fenced
    (``meta.bindings_export``) until the switch is abandoned (``abandon_export``) or the next boot consumes the
    file, and a failure after the fence lifts it and removes only the bytes this attempt wrote. A root that never
    had a binding nor a genuine legacy file writes nothing. While an older body's return is owed the export refuses
    (its notice says why); after a failed import the legacy file on disk stays as it is, the older body's own
    (``legacy_file_kept``: no bind committed since); any other file is never overwritten unless it is this store's
    own recorded export (it is merged at the next boot). A copy that is missing or damaged leaves its row without
    inline text, named in the receipt; anything else that fails raises."""
    from ouroboros import store
    from ouroboros.project_registry_recovery import registry_path, writer_lock

    root = pathlib.Path(root)
    source = legacy_path(root)
    if store.probe(root)[0] == "absent":  # no store, no binding: nothing is created for an export
        return {"status": "nothing_to_export", "at": utc_now_iso(), "door": str(door), "rows": 0, "path": ""}
    with writer_lock(registry_path(root)):
        with store.open_store(root, write=True, service=True) as txn:
            state = _state(txn)
            receipt = state["import"] if isinstance(state["import"], dict) else {}
            pending = receipt.get("state") == "owed" and receipt.get("reason") == "import_pending"
            if receipt.get("state") == "owed" and not pending:  # an older body's return is missing (A6): refuse
                raise store.StoreMigrating(receipt.get("notice") or "task bindings unavailable: their import is owed")
            if source.exists():
                if receipt.get("state") == "failed" or pending or not (
                        _present(txn) and txn.conn.execute(f"SELECT 1 FROM {TABLE} LIMIT 1").fetchone()):
                    # no bind committed since, or none at all: the file on disk is all the older body needs
                    return {"status": "legacy_file_kept", "at": utc_now_iso(), "door": str(door), "path": str(LEGACY_REL)}
                fence = state["export"] if isinstance(state["export"], dict) else {}
                if not fence.get("sha256") or hashlib.sha256(source.read_bytes()).hexdigest() != fence["sha256"]:
                    raise store.StoreMigrating("a task bindings file not merged yet is on disk; it is merged at the next "
                                               "boot and never overwritten")
            captured = _Rows(txn, texts=True)
            records = captured.captured is not None and txn.conn.execute(f"SELECT count(*) FROM {TABLE}").fetchone()[0]
            genuine = bool(receipt.get("legacy"))  # a genuine legacy file was imported here, an empty one included
            fence = {"at": utc_now_iso(), "door": str(door), "rows": int(records or 0), "path": str(LEGACY_REL)}
            if not records and not genuine:
                fence.update(nothing_to_export=True, path="")
            txn.set_meta(EXPORT, fence)  # the snapshot and the fence commit together
        if fence.get("nothing_to_export"):
            return {"status": "nothing_to_export", **fence}
        data = None
        try:
            rows = captured.full()  # decoded after the fence committed
            missing = [tid for tid, _row, intact in rows if not intact]
            payload = {"bindings": {tid: row for tid, row, _intact in rows}, "_schema_version": LEGACY_SCHEMA_VERSION}
            data = _encoded(payload)
            from ouroboros import utils

            utils.write_bytes_atomic(source, data, fsync=True)
            store.fsync_directory(source.parent)
            if source.read_bytes() != data:  # the bytes written from the rows, read back whole
                raise OSError("the exported bindings file did not read back as written")
            fence.update(status="completed", sha256=hashlib.sha256(data).hexdigest(), size=len(data),
                         **({"texts_missing": missing} if missing else {}))
            with store.open_store(root, write=True, service=True) as txn:
                txn.set_meta(EXPORT, fence)
        except BaseException:
            _unwind(root, source, data)
            raise
    return dict(fence)


def completed_export(root: Any) -> Optional[Dict[str, Any]]:
    """This store's completed export whose file still holds its exact bytes (a restart's preflight wrote it), else
    None: the restart exit then reuses it rather than writing it again."""
    from ouroboros import store

    if store.probe(root)[0] == "absent":
        return None
    with store.open_store(root, write=False) as txn:
        fence = txn.meta(EXPORT) if _present(txn) else None
    sha = fence.get("sha256") if isinstance(fence, dict) and fence.get("status") == "completed" else ""
    return dict(fence) if sha and _verified(legacy_path(root), sha) else None


def _unwind(root: pathlib.Path, source: pathlib.Path, written: Optional[bytes]) -> None:
    """A failed export: its fence goes (binds open again) and only the bytes this attempt wrote are removed."""
    from ouroboros import store

    try:
        with store.open_store(root, write=True, service=True) as txn:
            _drop_meta(txn, EXPORT)
    except Exception:
        log.warning("The fence of a failed task bindings export was not lifted", exc_info=True)
    try:
        if written is not None and source.read_bytes() == written:
            source.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        log.warning("The file of a failed task bindings export was not removed", exc_info=True)


def abandon_export(root: Any) -> bool:
    """The switch did not happen: remove this body's own export (its digest) and lift the bind fence."""
    from ouroboros import store

    root = pathlib.Path(root)
    with store.open_store(root, write=True, service=True) as txn:
        fence = txn.meta(EXPORT)
        if fence is None:
            return False
        _drop_meta(txn, EXPORT)
    source = legacy_path(root)
    try:
        if isinstance(fence, dict) and fence.get("sha256") and hashlib.sha256(source.read_bytes()).hexdigest() == fence["sha256"]:
            source.unlink()
    except FileNotFoundError:
        pass
    return True


# ---------------------------------------------------------------------------------------------- evidence

def evidence(root: Any) -> bool:
    """Whether ROOT's current store proves Project history: a binding row, or a genuine legacy file imported
    (an empty one included). Non-creating; a store that cannot answer raises its typed error. Another install's
    root is read only by that install (``install_identity``): here it proves nothing."""
    from ouroboros import store
    from ouroboros.install_identity import StoreForeign

    if store.probe(root)[0] == "absent":
        return False
    try:
        with store.open_store(root, write=False) as txn:
            if not _present(txn):
                return False
            receipt = txn.meta(IMPORT) or {}
            if isinstance(receipt, dict) and (receipt.get("legacy") or receipt.get("state") in ("failed", "owed")):
                return True
            return txn.conn.execute(f"SELECT 1 FROM {TABLE} LIMIT 1").fetchone() is not None
    except StoreForeign:
        return False


def main(argv: Optional[List[str]] = None) -> int:
    """``python -m ouroboros.store_bindings export <root>``: the export for an older body, with the app stopped,
    before an image or package is swapped by hand (the in-app doors run it themselves)."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2 or args[0] != "export":
        print("usage: python -m ouroboros.store_bindings export <data root>", file=sys.stderr)
        return 2
    print(json.dumps(export_for_older_body(args[1], door="offline"), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
