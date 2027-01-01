"""Task-to-Project bindings as rows of ``state/current.sqlite`` (``task_bindings``, ``binding_texts``; schema 15).

A binding names the Project room a task's work lives in; ``projects_registry`` keeps the facade, the registry
lock that orders a bind with a deletion, and the room rule. One row per task: ``facts`` is the row exactly as
written without ``source_text`` (a non-dict legacy value too), beside the two projections a reader selects by:
``project_chat_id`` (the room index; only a positive signed-64-bit integer, else NULL with the value kept in
``facts``) and the ``text_digest`` of a retained copy. Inserts, origin enrichment and import conflicts advance
``seq``. The insertion ordinal ``first_seq`` never moves. It orders every whole
map and the schema-1 export, so a warm and a cold process answer the same map bytes. A retained copy of the
owner's opening words (a cross-room origin) is stored once per exact byte sequence in ``binding_texts``,
keyed by the SHA-256 of its exact UTF-8 bytes (``surrogatepass``), never by ``source_ref.text_sha256``,
which hashes the whitespace-normalized words and stays the integrity check; TEXT when valid UTF-8, else
the exact bytes as a BLOB. ``meta``: ``bindings_epoch`` (minted with the table), ``bindings_seq``,
``bindings_import`` (the boot import's receipt: ``none``/``done``/``failed``/``owed``) and
``bindings_export`` (the export for an older body, which fences binds until it is abandoned or consumed).

Strict reads raise typed errors for unavailable bindings, including an import still owed or failed.
``select_bindings`` and ``select_in`` take matching slim rows in insertion order. ``project_activity`` proves
exact Project ids and reports gaps. The optional reverse keys and their backfill live in ``store_binding_index``.
Inside ``one_read`` or ``read_before``, ``select_bindings`` and ``project_activity`` use the operation's pinned
map. The process checks the file and runs one meta query per warm hit, refreshing by ``WHERE seq > ?`` on
change. This assumes inserts and in-place updates with a fresh sequence. Raw SQL DELETE or REPLACE needs
a cold map even if the sequence advances. A warm hit cannot detect schema damage at the same revision.
A display alone may fall back to ``last_known``.
Only standalone address lookups can reuse recent positive placements from this file.
History, membership and effects never borrow them. ``store_binding_rows`` owns the schema and codec.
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
import stat
import sys
import threading
import uuid
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Tuple

from ouroboros import store, store_binding_index as _index
from ouroboros.store_binding_index import BindingRequest, BindingSelection, BindingStamp, UnreadableBinding
from ouroboros.store_binding_rows import (
    EPOCH, EXPORT, IMPORT, SEQ, TABLE, VERSION, _Rows, _joined, _present, _put, room_address as room_address,
    SCHEMA as SCHEMA, TEXTS as TEXTS, text_digest as text_digest, upgrade as upgrade, binding_address, binding_chat,
    binding_in, checked_binding,
)
from ouroboros.utils import append_jsonl, machine_json, utc_now_iso

log = logging.getLogger(__name__)

LEGACY_REL = pathlib.Path("state") / "project_task_bindings.json"
LEGACY_SCHEMA_VERSION = 1
ARCHIVE_PREFIX = "project_task_bindings_"
COPY_UNREADABLE = "source_text_unreadable"  # on a content reader's row: its retained copy is missing or damaged
_SURROGATE = re.compile("[\ud800-\udfff]")


class _Held(NamedTuple):
    file: Any
    epoch: str
    seq: int  # revision of the whole map, -1 before its first read
    rows: dict
    recent: dict  # task id -> (read revision, positive placement), display fallback only


_HELD: Dict[str, _Held] = {}
_RECENT_LIMIT = 256
_HELD_LOCK = threading.Lock()
_ONE_READ: contextvars.ContextVar = contextvars.ContextVar("bindings_one_read", default=None)


def _drop_meta(txn: Any, key: str) -> None:
    txn.conn.execute("DELETE FROM meta WHERE key=?", (key,))


def _decode_meta(raw: str) -> Any:
    try:
        return json.loads(raw)
    except (ValueError, RecursionError, TypeError) as exc:
        raise store.StoreMigrating("Unreadable task binding metadata") from exc


def _state(txn: Any) -> Dict[str, Any]:
    """The bindings' meta keys and the store's phase in ONE query."""
    records = txn.conn.execute("SELECT key, value FROM meta WHERE key IN (?, ?, ?, ?, 'phase')", (EPOCH, SEQ, IMPORT, EXPORT))
    found = {key: _decode_meta(raw) for key, raw in records}
    epoch, seq = found.get(EPOCH, ""), found.get(SEQ, 0)
    if not isinstance(epoch, str) or type(seq) is not int or seq < 0:
        raise store.StoreMigrating("Unreadable task binding revision")
    return {"epoch": epoch, "seq": seq,
            "import": found.get(IMPORT, {}), "export": found.get(EXPORT), "phase": found.get("phase")}


def _refusal(receipt: Any) -> str:
    """Why an import receipt withholds the bindings: ``failed``, ``owed`` or ``malformed``; ``""`` when they read.
    ``{}`` is no receipt: a store older than the tables, or one no import has reached."""
    state = receipt.get("state") if isinstance(receipt, dict) else None
    if receipt == {} or state in ("none", "done"):
        return ""
    return state if state in ("failed", "owed") else "malformed"


def import_refusal(txn: Any) -> str:
    """``_refusal`` of the receipt in the caller's snapshot, in one read. A missing key is no receipt; a stored null
    and broken JSON are malformed."""
    record = txn.conn.execute("SELECT value FROM meta WHERE key=?", (IMPORT,)).fetchone()
    try:
        return _refusal({} if record is None else _decode_meta(record[0]))
    except store.StoreMigrating:
        return "malformed"


def _require_readable(state: Dict[str, Any]) -> None:
    """Bindings read only from a published store (or by the store's own service steps) whose import is ready: an
    export's or a retired store's rows, and an import recorded failed or owed, are typed-unavailable, never a map."""
    if (state.get("phase") or store.PUBLISHED) != store.PUBLISHED and not getattr(store._SERVICE, "active", False):
        raise store.StoreRetired(f"task bindings unavailable: the current store's phase is {state['phase']}")
    receipt = state["import"]
    refusal = _refusal(receipt)
    if refusal == "malformed":
        raise store.StoreMigrating("task bindings unavailable: malformed import receipt")
    if refusal:
        raise store.StoreMigrating(f"task bindings unavailable: their import is {refusal}"
                                   f" ({receipt.get('reason') or receipt.get('error') or 'unknown'})")


def _require_writable(txn: Any, state: Dict[str, Any]) -> None:

    if not _present(txn):
        raise store.StoreMigrating("task bindings unavailable: the store predates their table")
    _require_readable(state)
    if state["export"]:
        raise store.StoreRetired("task bindings are handed to an older body (export at "
                                 f"{(state['export'] or {}).get('at') or 'unknown'}); binds wait for the switch's end")


# ---------------------------------------------------------------------------------------------- reads

_EMPTY_IMPORT_PROBE_BYTES = 4096  # room for whitespace around the empty schema-1 object


def legacy_present(root: Any) -> bool | str:
    """Before the display snapshot, return False for absence, a small file's SHA-256
    or True for presence alone. The digest also keys reuse of the publication."""
    path = legacy_path(root)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode) or info.st_size > _EMPTY_IMPORT_PROBE_BYTES:
        return True
    try:
        with path.open("rb") as source:
            raw = source.read(info.st_size + 1)
    except OSError:
        return True  # The file was present. Only an empty import needs its bytes.
    return hashlib.sha256(raw).hexdigest() if len(raw) == info.st_size else True


def _import_ready(state: dict, legacy: bool | str | None) -> bool:
    """A non-empty table needs an export fence to reach an older writer. An empty
    import can leave its file unfenced, so its receipt covers only the same bytes."""
    if not legacy:
        return legacy is False  # an unreadable file probe proves no absence
    receipt = state["import"]
    digest = receipt.get("file_sha256")
    rows = receipt.get("rows")
    unchanged_empty = type(rows) is int and rows == 0 and legacy == digest
    return (state["export"] is None and receipt.get("state") == "done"
            and isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest) is not None
            and (state["seq"] > 0 or unchanged_empty))


def _readable_state(txn: Any, *, legacy: bool | str = False) -> Dict[str, Any]:
    state = _state(txn)
    _require_readable(state)
    if not _import_ready(state, legacy):
        raise store.StoreMigrating("Project bindings await import")
    return state


def placement_revision_in(txn: Any, *, legacy: bool | str) -> tuple[str, int]:
    """Raw epoch and sequence, even before the first move. A token and a negative
    address need the same evidence. This reads no binding rows or openings."""
    state = _readable_state(txn, legacy=legacy)
    _check_table(txn, state)
    return state["epoch"], state["seq"]


def _read(txn: Any, where: str = "", params: Tuple[Any, ...] = (), *, texts: bool,
          task_ids: Iterable[str] | None = None) -> _Rows:
    """Capture one selection from a readable store. Only content readers join retained copies."""
    revision = placement_revision_in(txn, legacy=False)
    rows = _Rows(txn, where, params, texts=texts, task_ids=task_ids)
    rows.revision = revision
    return rows


def _content(root: Any, where: str = "", params: Tuple[Any, ...] = (), *, task_ids: Iterable[str] | None = None) -> _Rows:
    with store.open_store(root, write=False) as txn:
        return _read(txn, where, params, texts=True, task_ids=task_ids)


def reply_snapshot(*, effect=False) -> bool:
    """A pure Reply read joins one_read. Delivery needs a fresh selection; neither may start I/O under Q."""
    scope = _ONE_READ.get()
    if scope is not None and (effect or None in scope):
        raise store.StoreError("Reply placement needs an independent read outside the queue lock")
    return scope is not None


def require_independent_read() -> None:
    """Check before gathering keys. An outer map read owns its revision and may already hold Q."""
    if _ONE_READ.get() is not None:
        raise RuntimeError("Prepare task rooms outside one_read and read_before")


def slim_rows_in(txn: Any, task_ids: Iterable[str]) -> _Rows:
    """Capture by primary key in an independent read. Decode with .slim() after release."""
    require_independent_read()
    return _read(txn, texts=False, task_ids=tuple(task_ids))


def display_rows_in(txn: Any, task_ids: Iterable[str], *, legacy: bool | str) -> _Rows:
    """Ordinary keyed reads already check the revision. Only a file needs the extra proof."""
    if legacy is not False:
        _readable_state(txn, legacy=legacy)
    return slim_rows_in(txn, task_ids)


def result_project(txn: Any, task_id: str) -> dict:
    """One root's binding in the caller's transaction, independent of any display or event snapshot."""
    if not _check_table(txn, _readable_state(txn)):
        raise store.StoreMigrating("Result placement requires the task bindings table")
    tid = str(task_id or "").strip()
    row = txn.conn.execute(f"SELECT facts FROM {TABLE} WHERE task_id=?", (tid,)).fetchone()
    if row is None:
        return {}
    facts = checked_binding(_index.decode_facts(row[0]), tid)
    binding_chat(facts, strict=True)
    return facts


def observe_result_project(root: Any, task_id: str) -> tuple[str, str]:
    """An unpaid lane check. Only two empty strings prove absence at this instant."""
    try:
        with store.open_store(root, write=False, wait_sec=0) as txn:
            return result_project(txn, task_id).get("project_id", ""), ""
    except (store.StoreError, OSError, ValueError, sqlite3.Error) as exc:
        return "", type(exc).__name__


def slim_rows(root: Any, task_ids: Iterable[str], *, strict: bool = True) -> Dict[str, Any]:
    """Only the named tasks' held rows, without openings. A legacy null has a key, an unbound task has none.

    A surrounding one_read (including read_before) owns the snapshot or failure for the whole operation.
    Outside it, only a display may fall back to a recent address (project id and chat alone)
    or a row of the last whole map on an outage. A bad document instead stays under its key
    as None for display and raises on a strict read. No selection becomes a whole map.
    """

    ids = list(dict.fromkeys(task_ids))
    if not ids:
        return {}
    if _ONE_READ.get() is not None:
        rows = projection(root) if strict else display(root)
        return {tid: rows[tid] for tid in ids if tid in rows}

    key, identity = str(pathlib.Path(root)), _identity(root)
    try:
        budget = contextlib.nullcontext() if strict else store.acquisition_budget(0)
        with budget, store.open_store(root, write=False) as txn:
            selected = slim_rows_in(txn, ids)
    except (store.StoreError, sqlite3.Error):
        if strict:
            raise
        log.debug("Task addresses unavailable, showing the last known bindings", exc_info=True)
        with _HELD_LOCK:
            held = _HELD.get(key)
            if held is None or held.file != identity:
                return {}
            return {tid: dict(held.recent[tid][1]) if tid in held.recent else held.rows[tid]
                    for tid in ids if tid in held.recent or tid in held.rows}
    rows = selected.slim(isolate_errors=not strict)
    if identity is not None:
        _remember(key, identity, *selected.revision, ids, rows)
    return rows


def _remember(key, identity, epoch, seq, ids, rows):
    """A newer whole map covers a selection. A selection can neither advance it nor fill its holes."""
    with _HELD_LOCK:
        held = _HELD.get(key)
        if held is None or held[:2] != (identity, epoch):
            held = _HELD[key] = _Held(identity, epoch, -1, {}, {})
        if held.seq >= seq:
            return
        for tid in ids:
            if tid in held.recent and held.recent[tid][0] > seq:
                continue
            held.recent.pop(tid, None)
            project, chat = binding_address(rows.get(tid))
            if chat:
                held.recent[tid] = seq, {"project_id": project, "project_chat_id": chat}
                if len(held.recent) > _RECENT_LIMIT:
                    held.recent.pop(next(iter(held.recent)))


def _marked(row: Any, intact: bool) -> Any:
    """A content reader's row: one whose retained copy is missing or damaged says so (``COPY_UNREADABLE``), so its
    words read as a named gap, never as absent; the store holds no such key."""
    return {**row, COPY_UNREADABLE: True} if not intact and isinstance(row, dict) else row


def task_row(root: Any, task_id: str) -> Tuple[bool, Any]:
    """``(held, value)``: whether the store holds a binding for the task and its value as written (its copy joined;
    a held value can be a malformed legacy ``None``). Typed store errors propagate; a copy that is missing or
    damaged leaves the row without it, marked (``_marked``; the export names it too)."""
    for tid, row, intact in _content(root, "WHERE unlikely(b.task_id=?)", (str(task_id),)).full():
        if not intact:
            log.warning("The retained opening of task %s's binding is missing or damaged", tid)
        return True, _marked(row, intact)
    return False, None


def project_binding_for_task(drive_root: Any, task_id: str, *, strict: bool = False,
                             bindings_snapshot: Optional[dict] = None) -> Optional[Dict[str, Any]]:
    """The binding from a caller's snapshot, else the full row with its opening for Continue.
    Only display readers may reuse the last whole map when the store cannot answer."""
    tid = str(task_id or "").strip()
    if not tid:
        return None
    if bindings_snapshot is not None:
        return binding_in(bindings_snapshot, tid, strict=strict)
    try:
        with contextlib.nullcontext() if strict else store.acquisition_budget(0):
            held, row = task_row(drive_root, tid)
    except store.StoreError as exc:
        if strict or isinstance(exc, UnreadableBinding):
            raise
        log.debug("task binding unreadable now; a display takes the last map", exc_info=True)
        held, row = False, last_known(drive_root).get(tid)
    if strict and held:
        checked_binding(row, tid)
    return dict(row) if isinstance(row, dict) else None


def _slim(drive_root: Any, task_id: str, strict: bool) -> dict | None:
    """The binding alone, including a held null for strict validation."""
    tid = str(task_id or "").strip()
    if not tid:
        return None
    return binding_in(slim_rows(drive_root, [tid], strict=strict), tid, strict=strict)


def project_chat_for_task(drive_root: Any, task_id: str, *, strict: bool = False) -> int:
    return binding_chat(_slim(drive_root, task_id, strict), strict)


def project_id_for_task(drive_root: Any, task_id: str, *, strict: bool = False) -> str:
    """A move outranks the worker's original scope. Outside a snapshot read only this key.
    Use strict=True for decisions so only confirmed absence answers an empty id."""
    row = _slim(drive_root, task_id, strict)
    return str(row.get("project_id") or "").strip() if row else ""


def room_rows(root: Any, chat_id: int, *, snapshot: Optional[dict] = None,
              selected: Optional[dict] = None) -> List[Dict[str, Any]]:
    """Every row of one Project room with its copy joined, in insertion order (the room index; texts of this
    room only). A snapshot excludes later insertions and one-way origin enrichments. Match the table key
    even when a legacy row omits its task id. A damaged copy has a mark (``_marked``).
    An indexed reader supplies the tasks it placed in this room by reservation. Their stored
    chat numbers can differ, so join the copies by the selected primary keys alone."""
    if selected is not None:
        if not selected:
            return []
        snapshot = selected
        source = _content(root, task_ids=selected)
    else:
        source = _content(root, "WHERE b.project_chat_id=?", (int(chat_id),))
    rows = []
    for tid, row, intact in source.full():
        if not isinstance(row, dict):
            continue
        if snapshot is not None:
            held = snapshot.get(tid)
            if not isinstance(held, dict):
                continue
            if binding_address(row) != binding_address(held):
                raise store.StoreError("Project placement changed while reading openings")
            if held.get("source_ref") != row.get("source_ref"):
                row, intact = dict(held), True
        rows.append(_marked(row, intact))
    if selected is not None and len(selected) != len(rows):
        raise store.StoreError("Project opening selection changed")
    return rows


def with_texts(root: Any, rows: Iterable[Any]) -> List[Any]:
    """``rows`` (slim projection rows, or full ones) with each retained copy joined by the row's own task id."""
    rows = list(rows)
    wanted = sorted({str(row["task_id"]) for row in rows if isinstance(row, dict)
                     and "source_text" not in row and isinstance(row.get("task_id"), str)})
    if not wanted:
        return rows
    found = _content(root, "WHERE b.text_digest IS NOT NULL", task_ids=wanted)
    read = found.full()
    copies = {tid: row["source_text"] for tid, row, intact in read if intact and isinstance(row, dict)}
    damaged = {tid for tid, _row, intact in read if not intact}
    return [(_joined(row, copies[row["task_id"]]) if row.get("task_id") in copies else _marked(row, False))
            if isinstance(row, dict) and "source_text" not in row and row.get("task_id") in copies.keys() | damaged
            else row for row in rows]


def revision(root: Any, *, legacy: bool | str = False) -> Tuple[str, int]:
    """Public point of ROOT's readable bindings, shared by all empty maps."""

    with store.open_store(root, write=False) as txn:
        return tuple(_index.point(*placement_revision_in(txn, legacy=legacy)))


def rooms_since(root: Any, seq: Optional[int]) -> Tuple[set, list]:
    """The Project rooms of the bindings written after ``seq`` (every bound room for ``None``) and the current
    revision ``[epoch, seq]``, in one read (the sequence index); typed errors when they cannot be read now."""
    from ouroboros.store_capture import capture

    with store.open_store(root, write=False) as txn:
        state = _readable_state(txn)
        captured = capture(txn.conn, f"SELECT DISTINCT project_chat_id AS chat FROM {TABLE} WHERE seq > ? AND "
                           "project_chat_id IS NOT NULL", (-1 if seq is None else int(seq),),
                           ("chat",)) if _check_table(txn, state) else None
    return {int(record[0]) for record in (captured.tuples() if captured else [])}, _index.point(state["epoch"], state["seq"])


@contextlib.contextmanager
def one_read():
    """One operation over many roots or rows (the roots one message may address, one events pass) reads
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
def independent_read():
    """Set the operation's pinned map aside while it reads what its own commit changed, then restore it.
    Under the queue lock (``read_before``) refuse before any I/O."""
    scope = _ONE_READ.get()
    if scope is not None and None in scope:
        raise store.StoreError("Task bindings cannot be read again under the queue lock")
    token = _ONE_READ.set(None)
    try:
        yield
    finally:
        _ONE_READ.reset(token)


def history_index(root, capture):
    """Share an indexed history read's reservations with its other streams and retained openings.
    A live frame or a read under the queue lock never asks for this, nor does an effect rely on it.
    """
    scope = _ONE_READ.get()
    if scope is None or None in scope:
        return capture()
    key = ("history", str(pathlib.Path(root)))
    if key not in scope:
        scope[key] = capture()
    return scope[key]


@contextlib.contextmanager
def read_before(root: Any, wait_sec: Optional[float] = None):
    """An operation that reads ROOT's bindings under a lock it must never hold through a store wait (the queue lock):
    their one current read is taken here, before that lock (within ``wait_sec`` when given), and every read inside
    is served from it (``one_read``): the lock spans memory only. A failure is remembered and raised where the
    bindings are read, typed, with no wait there. A placement committed between this read and the lock is not in it
    (disclosed: the placement marks its queued row under Q itself)."""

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


def display_read(root: Any) -> tuple[Dict[str, Any], bool]:
    """A complete map and whether it is current. Only a successful read is remembered by ``one_read``.
    Store outages, including raw SQLite errors from a stand-in reader, permit a stale map.
    Damaged binding facts propagate even when a strict read already recorded the failure."""

    key = str(pathlib.Path(root))
    scope = _ONE_READ.get()
    try:
        if scope is not None and key in scope:
            return projection(root), True
        with store.acquisition_budget(0):
            rows = _current(root, key)
    except UnreadableBinding:
        raise
    except store.StoreError:
        return last_known(root), False
    except sqlite3.Error:
        log.warning("task bindings unreadable by a stand-in store reader; the display shows the last-known map",
                    exc_info=True)
        return last_known(root), False
    if scope is not None:
        scope[key] = rows
    return rows, True


def display(root: Any) -> Dict[str, Any]:
    """Read without waiting, else show the last whole map."""
    return display_read(root)[0]


def last_known(root: Any) -> Dict[str, Any]:
    """The map this process last read for ROOT (memory only: no store acquisition), ``{}`` when none."""
    held = _HELD.get(str(pathlib.Path(root)))
    return held.rows if held is not None else {}


def _identity(root: Any) -> Any:
    """The store file's identity: a replaced file (a restored copy) is never answered from the map of another."""

    try:
        return store.file_identity(store.store_path(root))
    except OSError:
        return None


class _Projection(dict):
    """The operation can outlive the process cache's copy of its revision."""
    stamp: BindingStamp


def projection_matches(txn: Any, rows: _Projection, *, legacy: bool | str) -> bool:
    """Confirm the import and revision before using a decoded map with this task snapshot."""
    state = _readable_state(txn, legacy=legacy)
    _check_table(txn, state)
    return rows.stamp == BindingStamp.observed(txn, txn.root, state, _identity)


def _check_table(txn, state: Dict[str, Any]) -> bool:
    """Only a pre-15 store lacks both witnesses. An absent root has an empty in-memory schema."""
    if _present(txn):
        if state["epoch"]:
            return True
        # Check the open database itself only on a missing epoch. A failed stat cannot prove absence.
        if not state["seq"] and txn.conn.execute("PRAGMA database_list").fetchone()["file"] == "":
            return True
    elif not state["epoch"] and not state["seq"]:
        # Only a missing key means schema 1. A stored JSON null is damage too.
        record = txn.conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        version = 1 if record is None else _decode_meta(record[0])
        if type(version) is int and 0 < version < VERSION:
            return False
    raise store.StoreMigrating("Task bindings table or epoch unavailable")


def _current(root: Any, key: str) -> Dict[str, Any]:
    held = _HELD.get(key)
    if held is not None and held.file != _identity(root):  # invalidate a fallback even if the open below fails
        with _HELD_LOCK:
            if _HELD.get(key) is held:
                del _HELD[key]
        held = None
    before_open = held
    scope = _ONE_READ.get()
    if scope is not None:
        # Probe before the pinned snapshot: an import can remove the file afterwards,
        # and a later activity check under Q must use memory alone.
        try:
            legacy = legacy_present(root)
        except OSError:
            legacy = None
    with store.open_store(root, write=False) as txn:
        state = _readable_state(txn)
        if scope is not None:
            # A receipt can change without moving a row, even on a warm map hit.
            scope["activity", key] = _import_ready(state, legacy)
        stamp = BindingStamp.observed(txn, key, state, _identity)
        identity = stamp.file
        if held is not None and held.file != identity:
            held = None
        if held is not None and held[1:3] == (state["epoch"], state["seq"]):
            return held.rows
        _check_table(txn, state)
        delta = held is not None and held.epoch == state["epoch"] and 0 <= held.seq < state["seq"]
        records = _Rows(txn, "WHERE b.seq > ?", (held.seq,)) if delta else _Rows(txn)
    rows = _Projection(held.rows if delta else ())
    rows.stamp = stamp
    for task_id, _first, _seq, facts, _digest in records.tuples():
        rows[str(task_id)] = _index.decode_facts(facts)
    with _HELD_LOCK:
        current = _HELD.get(key)
        if current is None or current[:2] != (identity, state["epoch"]):
            # Keep a file-backed map published while this reader held an older snapshot.
            if current is not None and current.file is not None and (identity is None or current is not before_open):
                return rows
            current = _Held(identity, state["epoch"], -1, {}, {})
        if current.seq <= state["seq"]:
            recent = {tid: pair for tid, pair in current.recent.items() if pair[0] > state["seq"]}
            _HELD[key] = _Held(identity, state["epoch"], state["seq"], rows, recent)
    return rows


def forget(root: Any = None) -> None:
    """Drop the held map and keyed addresses for ROOT, or for every root."""
    with _HELD_LOCK:
        if root is None:
            _HELD.clear()
        else:
            _HELD.pop(str(pathlib.Path(root)), None)


def _capture(txn, request, *, legacy=False):
    state = _readable_state(txn, legacy=legacy)
    stamp = BindingStamp.observed(txn, txn.root, state, _identity)
    if not _check_table(txn, state):
        return _index.BindingCapture(request, stamp)
    return _index.select(txn, request, stamp, state["epoch"])


def select_in(txn, *, task_ids=(), source_keys=(), project_chats=(), project_ids=(),
              placement_chats=()) -> _index.BindingCapture:
    """Copy from the caller's store snapshot. Call finish() after its transaction has closed."""
    scope = _ONE_READ.get()
    if scope is not None:
        error = scope.get(str(txn.root))
        if isinstance(error, store.StoreError):
            raise error
        raise store.StoreError("Use select_bindings for an operation with pinned bindings")
    return _capture(txn, BindingRequest.of(task_ids, source_keys, project_chats, project_ids, placement_chats))


def scoped_projection(root: Any, *, require_imported: bool = False) -> Optional[Dict[str, Any]]:
    """Use the operation's map, including its import proof when needed to infer absence.
    None means the caller owns an independent read."""
    scope = _ONE_READ.get()
    if scope is None:
        return None
    key = str(pathlib.Path(root))
    if None in scope and key not in scope:
        raise store.StoreError("Task bindings were not read for this root before the lock")
    rows = projection(root)
    if require_imported and not scope.get(("activity", key)):
        raise store.StoreMigrating("Project bindings await import")
    return rows


def _selection(root, request):
    try:
        if (rows := scoped_projection(root, require_imported=request.activity)) is not None:
            return _index.BindingCapture(request, rows.stamp, pinned=rows)
        legacy = request.activity and legacy_present(root)
        with store.open_store(root, write=False) as txn:
            return _capture(txn, request, legacy=legacy)
    except sqlite3.Error as exc:  # a stand-in store reader may leave SQLite errors untyped
        raise store.StoreError("Task bindings unavailable") from exc


def select_bindings(root, *, task_ids=(), source_keys=(), project_chats=(), project_ids=(),
                    placement_chats=()) -> BindingSelection:
    """A strict union of slim rows and independent placement proofs, all at one revision."""
    request = BindingRequest.of(task_ids, source_keys, project_chats, project_ids, placement_chats)
    return _selection(root, request).finish()


def project_activity(root, project_ids: Iterable[str]) -> tuple[frozenset[str], bool]:
    """Requested ids proved by exact Project ids, and whether every binding names one."""
    return _selection(root, BindingRequest.of(project_ids=project_ids, activity=True)).activity()


def display_activity(root, project_ids: set[str]) -> tuple[frozenset[str], bool]:
    """A display never waits. A stale map cannot establish absence."""
    try:
        with store.acquisition_budget(0), store.published_transactions():
            return project_activity(root, project_ids)
    except (store.StoreError, OSError):
        return frozenset(), False


def index_due(root, row, facts, child):
    """Only published, writable bindings can advance the job. Let an interrupted pass settle even if
    a foreground writer has since repaired the last dirty id."""
    failed = row.get("state") == "failed"
    if not child and failed and row.get("last_error"):
        return False
    try:
        with store.open_store(root, write=False, published_only=True) as txn:
            state = _readable_state(txn)
            if state["export"] or not state["epoch"]:
                return False
            return _present(txn) and (row.get("state") == "pending" or _index.due(txn, state["epoch"], failed))
    except (store.StoreMigrating, store.StoreRetired):
        return False


def fill_index(root, should_stop):
    """A bounded page at a time. An interruption or a racing change leaves the cursor where it was."""
    items = 0
    while not should_stop():
        with store.open_store(root, write=False) as txn:
            state = _state(txn)
            _require_writable(txn, state)
            if not state["epoch"]:
                raise store.StoreMigrating("Task bindings epoch unavailable")
            page = _index.page(txn, state["epoch"])
            if page.complete:
                return {"state": "failed" if _index.damaged(txn) else "done", "items": items}
        derived = page.derive()
        live, gone, _ = derived
        if should_stop():
            break
        with store.open_store(root, write=True) as txn:
            state = _state(txn)
            _require_writable(txn, state)
            if not _index.publish(txn, state["epoch"], page, derived):
                break
        items += len(live) + len(gone)
    return {"state": "pending", "items": items}


# ---------------------------------------------------------------------------------------------- the writer

def prepare(root: Any) -> None:
    """Before any lock a bind takes: a store below schema 15 gets its tables (the import owner's upgrade, under the
    caller's acquisition budget) and, when this first write creates them, a legacy file ROOT holds is imported."""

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

    tid = str(row["task_id"])
    with store.open_store(root, write=True) as txn:
        state = _state(txn)
        _require_writable(txn, state)
        found = _Rows(txn, "WHERE unlikely(b.task_id=?)", (tid,), texts=True).full()  # decide inside the write
        existing = found[0][1] if found else None
        start = _index.point(state["epoch"], state["seq"])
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
        scope.pop(("history", str(pathlib.Path(root))), None)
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
        noted = False
        if found:
            if not (isinstance(existing, dict) and isinstance(value, dict)):
                continue  # a malformed value on either side: the table's stays
            if str(existing.get("project_id") or "") != str(value.get("project_id") or ""):
                conflicts.append({"task_id": tid, "kept": {key: existing.get(key) for key in ("project_id", "project_chat_id", "bound_at")},
                                  "file": {key: value.get(key) for key in ("project_id", "project_chat_id", "bound_at")}})
                value = {**existing, "import_conflict": {**conflicts[-1]["file"], "archived": _archive_path(root, sha).name}}
                noted = True  # only the facts gain the note: the row's copy stays its own, readable or not
            elif isinstance(existing.get("source_ref"), dict) or not isinstance(value.get("source_ref"), dict):
                continue  # enrichment is one way
            else:
                value = {**{key: item for key, item in existing.items() if key != "origin_absent"},
                         **{key: item for key, item in value.items() if key.startswith("source_")}}
                counts["enriched"] += 1
        else:
            counts["inserted"] += 1
        seq += 1
        counts["texts"] += _put(txn, tid, value, seq, found, facts_only=noted)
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
        store.fsync_directory(target.parent)
    source.unlink(missing_ok=True)
    store.fsync_directory(source.parent)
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

    if store.probe(root)[0] == "absent":
        return None
    with store.open_store(root, write=False) as txn:
        fence = txn.meta(EXPORT) if _present(txn) else None
    sha = fence.get("sha256") if isinstance(fence, dict) and fence.get("status") == "completed" else ""
    return dict(fence) if sha and _verified(legacy_path(root), sha) else None


def _unwind(root: pathlib.Path, source: pathlib.Path, written: Optional[bytes]) -> None:
    """A failed export: its fence goes (binds open again) and only the bytes this attempt wrote are removed."""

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
