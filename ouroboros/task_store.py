"""Task result documents in the current-facts store: the primitives every consumer uses.

Readers select typed facts before decoding only the bodies they need, after closing
the transaction. ``patch_document`` owns document updates; ``patch_handoff`` /
``put_handoffs`` write one operation row of the ``store.ROW_BACKED_FIELDS``
projections (a tool claim, a model wait, a retired consumer) without a body write;
``load`` projects the rows back.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import nullcontext
from typing import Any, Callable, Collection, Dict, Iterable, Iterator, List, NamedTuple, Optional, Tuple

from ouroboros import store, store_hot_facts, store_task_cards
from ouroboros.store import Txn, open_store
from ouroboros.store_capture import Captured, capture, in_halves

FACT_KEYS = ("task_id", "status", "ts", "updated_at", "delegation_role", "parent_task_id", "project_id", "root_task_id",
             "child_drive_root", "headless_child_drive_root", "superseded_by", "retry_task_id",
             "presence_binding_id", "presence_authority_recorded")
_NEWEST_ORDER = "ORDER BY ts DESC, task_id DESC"  # NULL ts sorts last: a row without one is oldest
_PAGE = 256  # documents per body capture: one aggregate far below SQLite's string limit at stored body sizes;
# a page past that limit halves (``_fetch``). A physical bound, not a policy.


def _newest(column: str) -> Callable[[Dict[str, Any]], tuple]:
    """``ORDER BY <column> DESC, task_id DESC`` (``_NEWEST_ORDER`` for ``ts``) restored after a capture
    (sorted with ``reverse``): a NULL ``column`` last."""
    return lambda record: (record[column] is not None, record[column] or "", record["task_id"])


def _control_revisions(root: Any, task_ids: Iterable[str]) -> tuple:
    """The binding generation and task stamps at one SQLite snapshot, including a newly bound Main task."""
    from ouroboros import store_bindings

    with open_store(root, write=False) as txn:
        return store_bindings._state(txn), signatures(root, task_ids, txn=txn)


def check_revisions(root: Any, check: Callable[[dict], Any]) -> Any:
    """Validate a read-only decision at the final read transaction. The control files are atomically
    replaced. A replacement, even a Stop arriving and retiring to the task body, invalidates the read.
    Keep all file IO and decision work outside both transactions. Never retry an effect."""
    import time
    from ouroboros.cancel_intents import _intents_path_read
    from ouroboros.launch_roots import witness_path
    from ouroboros.project_registry_recovery import registry_path
    from ouroboros.store_access import acquisition_until
    from ouroboros.utils import file_identity

    paths = _intents_path_read(root), registry_path(root), witness_path(root)

    def identity(path):
        try:
            return file_identity(path.stat())
        except FileNotFoundError:
            return None

    until = time.monotonic() + store.bounded_wait(store.STORE_WAIT_SEC)
    with acquisition_until(until):
        while True:
            before = tuple(map(identity, paths))
            bindings, _ = _control_revisions(root, ())
            stamps = {}
            result = check(stamps)
            if stamps and _control_revisions(root, stamps) == (bindings, stamps) and tuple(map(identity, paths)) == before:
                return result
            if time.monotonic() >= until:
                raise store.StoreBusy("task revisions did not settle")


def signed_body(root: Any, task_id: str) -> tuple:
    """For control decisions only. No operation history or card fields are part of task authority."""
    with open_store(root, write=False) as txn:
        stamp = signature(root, task_id, txn=txn)
        body = txn.body_text(task_id)
    return (json.loads(body) if body is not None else None), stamp


class TaskDocumentDecodeError(json.JSONDecodeError):
    """Malformed JSON in a captured task body or handoff. Only a write can change those bytes."""


def read_document(root: Any, task_id: str, *, txn: Optional[Txn] = None, signed: bool = False) -> Any:
    """One coherent document; implicit reads decode only after releasing the store.

    A supplied transaction keeps its own read/modify/write snapshot and lifetime.
    ``signed=True`` returns ``(document, signature)`` captured in that same read
    transaction, so an ownership check compares the stamp of the body it holds and
    never a second read's.
    """
    if txn is not None:
        document = txn.load(str(task_id))
        return (document, signature(root, task_id, txn=txn)) if signed else document
    task_id = str(task_id)
    with open_store(root, write=False) as txn:
        stamp = signature(root, task_id, txn=txn) if signed else None
        raw = txn.raw(task_id)
    try:
        document = store.materialize(task_id, *raw)
    except json.JSONDecodeError as exc:
        # A decode failure during acquisition (e.g. store metadata) says nothing about this document.
        raise TaskDocumentDecodeError(exc.msg, exc.doc, exc.pos) from exc
    return (document, stamp) if signed else document


def exists(root: Any, task_id: str) -> bool:
    with open_store(root, write=False) as txn:
        return txn.row(str(task_id), "task_id") is not None


def receipt_anchor(root: Any, task_id: str) -> Optional[Tuple[str, bool, Optional[int]]]:
    """Root id, receipt presence and optional revision in one snapshot, without decoding a body in Python.

    The root is the task's typed column, else the body's ``metadata.root_task_id``,
    else the task itself; ``None`` for an absent task. A publication hook asks this
    instead of parsing two task results merely to learn whether a receipt exists."""
    with open_store(root, write=False) as txn:
        record = txn.conn.execute(
            "SELECT COALESCE(NULLIF(t.root_task_id, ''), NULLIF(json_extract(b.body, '$.metadata.root_task_id'), ''),"
            " t.task_id) AS root_id FROM tasks AS t JOIN task_bodies AS b ON b.task_id = t.task_id WHERE t.task_id = ?",
            (str(task_id),)).fetchone()
        if record is None:
            return None
        root_id = str(record["root_id"])
        receipt = txn.conn.execute(
            "SELECT json_type(body, '$.swarm_receipt') AS kind, "
            "CASE WHEN json_type(body, '$.swarm_receipt.revision')='integer' "
            "THEN json_extract(body, '$.swarm_receipt.revision') END AS revision "
            "FROM task_bodies WHERE task_id = ?", (root_id,)).fetchone()
    if receipt is None or receipt["kind"] in (None, "null"):
        return root_id, False, None
    return root_id, True, receipt["revision"]


def receipt_closed(root: Any, task_id: str) -> bool:
    """Whether the receipt of this task's tree says ``closed``: addressed as ``receipt_anchor`` is, no body decoded."""
    anchor = receipt_anchor(root, task_id)
    if not anchor or not anchor[1]:
        return False
    with open_store(root, write=False) as txn:
        row = txn.conn.execute("SELECT json_extract(body, '$.swarm_receipt.state') FROM task_bodies WHERE task_id = ?",
                               (anchor[0],)).fetchone()
    return row is not None and row[0] == "closed"


def result_text_at(root: Any, task_id: str, write_seq: int) -> Optional[str]:
    """Fetch just the answer omitted from a display view, only while its source revision still matches."""
    with open_store(root, write=False) as txn:
        row = txn.conn.execute(
            "SELECT json_extract(b.body, '$.result') FROM tasks t JOIN task_bodies b USING (task_id) "
            "WHERE t.task_id=? AND t.write_seq=? AND json_type(b.body, '$.result')='text'",
            (task_id, write_seq)).fetchone()
    return row[0] if row else None


def manifest_rows_at(root: Any, pins: Dict[str, int]) -> Dict[str, List[Dict[str, Any]]]:
    """Only the kind, path and digest used in capture selection, at each display view's pinned revision."""
    from ouroboros.workspace_capture_result import _CAPTURE_FILES

    if not pins:
        return {}
    kinds = json.dumps(sorted(_CAPTURE_FILES | {"workspace_capture_history"}))
    with open_store(root, write=False) as txn:
        captured = capture(txn.conn, "SELECT t.task_id, '' || (SELECT json_group_array(json_object("
                           "'kind', json_extract(a.value, '$.kind'), 'path', json_extract(a.value, '$.path'), "
                           "'sha256', json_extract(a.value, '$.sha256'))) FROM json_each(b.body, '$.artifacts') AS a "
                           "WHERE CASE WHEN a.type = 'object' THEN json_extract(a.value, '$.kind') END "
                           "IN (SELECT value FROM json_each(?))) AS manifest FROM json_each(?) AS pin "
                           "JOIN tasks AS t ON t.task_id = pin.key AND t.write_seq = pin.value "
                           "JOIN task_bodies AS b ON b.task_id = t.task_id", (kinds, json.dumps(pins)), ("task_id", "manifest"))
    return {task_id: json.loads(rows) for task_id, rows in captured.tuples()}


def signature(root: Any, task_id: str, *, txn: Optional[Txn] = None) -> Optional[Tuple[int, str]]:
    """``(write_seq, updated_at)``: changes on every write; ``None`` for an absent task. The key
    the memos compare that used to compare a result file's stat."""
    if txn is not None:
        return txn.row(str(task_id), "write_seq", "updated_at")
    with open_store(root, write=False) as txn:
        return signature(root, task_id, txn=txn)


def signatures(root: Any, task_ids: Iterable[str], *, tree_ids: Iterable[str] = (),
               txn: Optional[Txn] = None) -> Dict[str, Tuple[int, Any]]:
    """Each stored task's ``signature`` in ONE read, typed columns only: what a memo over many rows compares.
    An id the store does not hold is absent. For a tree proof include new indexed
    root or parent edges to the known closure; the first new edge suffices."""
    ids = sorted({str(task_id) for task_id in task_ids if str(task_id or "").strip()})
    if not ids:
        return {}
    trees, args = sorted(set(tree_ids)), (json.dumps(ids),)
    select = "SELECT task_id, write_seq, updated_at FROM tasks WHERE "
    sql = select + "task_id IN (SELECT value FROM json_each(?))"
    if trees:
        sql += (" UNION " + select + "root_task_id IN (SELECT value FROM json_each(?))"
                " UNION " + select + "parent_task_id IN (SELECT value FROM json_each(?))")
        args += (json.dumps(trees), args[0])
    with open_store(root, write=False) if txn is None else nullcontext(txn) as reader:
        captured = capture(reader.conn, sql, args, ("task_id", "write_seq", "updated_at"))
    return {str(task_id): (seq, updated) for task_id, seq, updated in captured.tuples()}


def terminal_writes_since(root: Any, counter: int) -> List[str]:
    """The task ids whose rows were written terminal after the terminal-write counter stood at COUNTER
    (``obligations.terminal_written`` stamps each such row with the counter's new value, ``terminal_seq``),
    in that order, through the ``tasks_terminal_seq`` index: what a pass keyed on the counter looks at
    again, never the rows it did not move."""
    with open_store(root, write=False) as txn:
        captured = capture(txn.conn, "SELECT task_id, terminal_seq FROM tasks INDEXED BY tasks_terminal_seq "
                           "WHERE terminal_seq>?", (int(counter),), ("task_id", "terminal_seq"))
    ordered = captured.rows(key=lambda record: (record["terminal_seq"], record["task_id"]))
    return [record["task_id"] for record in ordered]


def terminal_write_page(root: Any, since: int, through: int, limit: int) -> List[Tuple[str, int]]:
    """Newest terminal row writes in ``(since, through]``; bound the index before capturing anything.
    The writer gives each terminal write a unique counter, so the last row's predecessor is the next upper bound."""
    with open_store(root, write=False) as txn:
        page = capture(txn.conn, "SELECT task_id, terminal_seq FROM tasks INDEXED BY tasks_terminal_seq "
                       "WHERE terminal_seq>? AND terminal_seq<=? ORDER BY terminal_seq DESC LIMIT ?",
                       (since, through, limit), ("task_id", "terminal_seq"))
    return sorted(page.tuples(), key=lambda row: row[1], reverse=True)


def delete_document(root: Any, task_id: str, *, when: Optional[Callable[[Dict[str, Any]], bool]] = None) -> bool:
    """Remove one task's row and body (a scheduling refusal undoing its own requested row); with ``when``, only a
    row whose current document satisfies it, decided inside the same write."""
    with open_store(root, write=True) as txn:
        present = txn.row(str(task_id), "task_id") is not None
        if present and when is not None and not when(store.materialize(str(task_id), *txn.raw(str(task_id))) or {}):
            return False
        txn.delete_task(str(task_id))
        return present


def patch_document(root: Any, task_id: str, mutator: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]], *,
                   last_word: Any = None) -> Dict[str, Any]:
    """Mutate CURRENT in one write; None writes nothing. Return the current document. ``last_word``: ``store.update_task``."""
    from ouroboros.obligations import pending_drive_rule

    task_id = str(task_id)
    seen: Dict[str, Any] = {}

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        seen["current"] = current
        return mutator(current)

    updated = store.update_task(root, task_id, _mutate, pending_drive=pending_drive_rule, last_word=last_word)
    return seen.get("current", {}) if updated is None else {**updated, "task_id": task_id}


def _fetch(txn: Txn, where: str = "", params: Iterable[Any] = ()) -> List[Tuple[Captured, Captured]]:
    """The matching rows (id, body, card columns) and their handoff rows as stored, captured inside the
    caller's read transaction (one snapshot; ``store_capture``): all the store is held for. A reader decodes
    AFTER its transaction closed (``_documents``), so a writer's COMMIT never waits behind a listing's
    ``json.loads`` or a row-by-row step. The selected ids come first (ids only), then bodies and handoff
    rows by pages of ids: every body of a store in one aggregate would pass SQLite's string limit."""
    clause = f"WHERE {where}" if where else ""
    cards, join = store_task_cards.select(txn)
    tables = f"FROM tasks AS t JOIN task_bodies AS b ON b.task_id = t.task_id{join}"
    # ``write_seq`` is in no index: the selection reads the rows it selects, as the listing always did, so the planner
    # keeps the WHERE's index; an id-only select can scan a covering index of every task instead once ANALYZE
    # statistics make that look cheaper (tests/test_cost_contract.py B7).
    selected = capture(txn.conn, f"SELECT t.task_id, t.write_seq {tables} {clause}", params, ("task_id", "write_seq"))
    ids = sorted(row[0] for row in selected.tuples())
    columns = ("task_id", "body", *(store_task_cards.FIELDS if join else ()))
    select = f"SELECT t.task_id, b.body{cards} {tables} WHERE t.task_id IN (SELECT value FROM json_each(?))"
    return [(rows, _handoff_capture(txn, page)) for page, rows in _pages(txn, ids, select, columns)]


def _pages(txn: Txn, ids: List[str], select: str, columns: Tuple[str, ...]) -> Iterator[Tuple[str, Captured]]:
    """``(ids page, capture)`` of SELECT (one ``?``: a JSON array of task ids) over IDS in pages of ``_PAGE``,
    inside the caller's read (one snapshot): the bodies of many tasks in one aggregate could pass SQLite's string
    limit. A page past it halves; one document past it, or a NOMEM that rolled the read back, raises (the store
    types it), never an answer without that row."""
    start, size = 0, _PAGE
    while start < len(ids):
        page = json.dumps(ids[start:start + size])
        try:
            rows = capture(txn.conn, select, (page,), columns)
        except (sqlite3.DataError, MemoryError):  # past SQLite's string limit: the same ids in smaller pages,
            if size == 1 or not txn.conn.in_transaction:  # in the same snapshot (a NOMEM may have rolled it back)
                raise
            size = max(1, size // 2)
            continue
        yield page, rows
        start += size


def _handoff_capture(txn: Txn, ids_json: str) -> Captured:
    """The handoff rows of the tasks ``ids_json`` names, as stored, in ONE step (decoded after release)."""
    return capture(txn.conn, "SELECT rowid AS seq, task_id, kind, op_id, facts FROM task_handoffs WHERE task_id IN "
                   "(SELECT value FROM json_each(?))", (ids_json,), ("seq", "task_id", "kind", "op_id", "facts"))


def _handoff_records(captured: Captured) -> List[Dict[str, Any]]:
    """``Txn.handoff_records``' rows from a capture: each task's rows in row order."""
    return captured.rows(key=lambda record: record["seq"])


def _documents(pages: List[Tuple[Captured, Captured]]) -> List[Tuple[str, Dict[str, Any]]]:
    """``(task id, document)`` of ``_fetch``'s pages in task-id order: body, handoff rows, card columns."""
    documents = []
    for rows, handoff_rows in pages:
        records = rows.rows(key=lambda record: record["task_id"])
        handoffs = store.decode_handoffs([record["task_id"] for record in records], _handoff_records(handoff_rows))
        documents.extend((str(record["task_id"]), store_task_cards.project(store.project_handoffs(
            json.loads(record["body"]), handoffs[record["task_id"]]), record)) for record in records)
    return documents


def _decode(pages: List[Tuple[Captured, Captured]]) -> List[Dict[str, Any]]:
    """The documents of ``_fetch``'s pages, in task-id order."""
    return [document for _task_id, document in _documents(pages)]


def capture_selected_documents(txn: Txn, task_ids: Iterable[str]) -> Iterator[Tuple[str, Optional[dict], str]]:
    """After release yield (SQL key, document, fault) per distinct key. Check all operations,
    project known fields without card progress. A project mismatch requires a binding or a gap."""
    ids = sorted(set(task_ids))
    if not ids:
        return iter(())
    chat = "t.chat_id" if int(txn.meta("schema_version") or 1) >= store_hot_facts.CHAT_VERSION else "NULL"
    routing = ("parent_task_id", "delegation_role", "project_id")
    columns = ", ".join(f"CASE typeof(t.{k}) WHEN 'null' THEN '' WHEN 'text' THEN t.{k} END" for k in routing)
    derived = ", ".join(f"CASE typeof({k}) WHEN 'null' THEN 0 WHEN 'text' THEN {k} END" for k in ("t.root_task_id", chat))

    def take(keys):
        # Direct binding keeps NUL; unlikely avoids a full scan per key with one prolific handoff owner.
        values = ",".join(["(?)"] * len(keys))
        bodies = txn.conn.execute(
            "SELECT CAST(json_group_array(json_array(q.column1, t.status IS NULL, "
            "CASE WHEN typeof(t.status)='text' THEN t.status END, b.task_id IS NOT NULL, "
            f"CASE WHEN typeof(b.body)='text' THEN b.body END, {derived}, {columns})) AS BLOB) "
            f"FROM (VALUES {values}) AS q LEFT JOIN tasks AS t ON t.task_id=q.column1 "
            "LEFT JOIN task_bodies AS b ON b.task_id=t.task_id", keys).fetchone()[0]
        handoffs = txn.conn.execute(
            "SELECT CAST(json_group_array(json_array(h.rowid, task_id, CASE WHEN typeof(kind)='text' THEN kind END, "
            "CASE WHEN typeof(op_id)='text' THEN op_id END, CASE WHEN typeof(facts)='text' THEN facts END)) AS BLOB) "
            f"FROM (VALUES {values}) AS q CROSS JOIN task_handoffs AS h ON unlikely(h.task_id=q.column1)", keys).fetchone()[0]
        return bodies, handoffs

    pages = [page for start in range(0, len(ids), _PAGE)
             for page in in_halves(txn.conn, take, ids[start:start + _PAGE])]
    return _selected_documents(pages, routing)


def _selected_rows(page: bytes) -> list:
    try:
        return json.loads(page.decode("utf-8"))
    except UnicodeDecodeError:
        from ouroboros.recorded_text import has_surrogate

        # The outer array quotes stored JSON escapes, so a surrogate here marks an invalid byte.
        return [[None if isinstance(value, str) and has_surrogate(value) else value for value in row]
                for row in json.loads(page.decode("utf-8", "surrogateescape"))]


def _selected_documents(pages, routing):
    pages.reverse()
    while pages:
        bodies, handoffs = pages.pop()
        operations: dict = {}
        for _seq, tid, kind, op_id, facts in sorted(_selected_rows(handoffs)):
            operations.setdefault(tid, []).append(dict(task_id=tid, kind=kind, op_id=op_id, facts=facts))
        for tid, no_status, status, present, text, root, chat, *columns in sorted(_selected_rows(bodies)):
            document, fault = store_hot_facts.own_document(tid, (text or "") if present else None)
            if not tid.strip():
                document, fault = None, "identity_missing"
            elif document is not None:
                address = document.get("chat_id")
                links = ["" if document.get(k) is None else str(document[k]).strip() for k in routing]
                if not (status and status.strip() and document.get("status") == status
                        or no_status and "status" not in document):
                    document, fault = None, "status_mismatch"
                elif (links[:2] != columns[:2] or root != 0 and root != store_hot_facts.lineage_root(document)
                      or isinstance(address, (dict, list)) or chat != 0 and chat != store_hot_facts.admitted_chat(address)):
                    document, fault = None, "lineage_mismatch"
                elif links != columns:
                    fault = "project_mismatch"
            if document is not None and (rows := operations.get(tid)):
                if any(row["kind"] in (None, "", "task_id", "status") or row["op_id"] is None for row in rows):
                    yield tid, None, "handoff_invalid"
                    continue
                try:
                    held = store.decode_handoffs([tid], rows)[tid]
                    store.project_handoffs(document, {kind: held[kind] for kind in store.ROW_BACKED_FIELDS})
                except (TypeError, ValueError, RecursionError):
                    document, fault = None, "handoff_unreadable"
            yield tid, document, fault


class Reprepare(Exception):
    """A mutator's answer when the write needs an input it may only prepare OUTSIDE the lock
    (a mailbox read, an event-chain snapshot, an artifact write): the transaction rolls back
    empty and ``prepared_write`` repeats the whole write with that input prepared first."""

    def __init__(self, what: str) -> None:
        super().__init__(what)
        self.what = what


def prepared_write(write: Callable[[set], Any]) -> Any:
    """Run ``write(needs)`` until its mutator stops asking: every ``Reprepare`` adds its name to
    ``needs`` and the next round prepares it before ``BEGIN``. No I/O happens under the lock."""
    needs: set = set()
    for _round in range(4):
        try:
            return write(needs)
        except Reprepare as exc:
            needs.add(exc.what)
    return write(needs)


DELETE_ROW = object()  # a handoff mutator's answer: drop the row


def patch_handoff(root: Any, task_id: str, kind: str, op_id: str,
                  mutator: Callable[[Optional[Dict[str, Any]]], Any]) -> Optional[Dict[str, Any]]:
    """One operation row of a task's projection ``kind`` (a ``store.ROW_BACKED_FIELDS`` name) in
    its own write transaction, no body write: the mutator sees the current row (``None`` when
    absent) and returns the new row, ``None`` to leave the store untouched, or ``DELETE_ROW``.
    ``LookupError`` when the task has no lifecycle row: a projection needs its owner. Returns the
    row that is current when the transaction ends."""
    task_id, op_id = str(task_id), str(op_id)
    with open_store(root, write=True) as txn:
        if not txn.row(task_id, "status"):
            raise LookupError(f"task {task_id} has no lifecycle row")
        current = txn.handoff(task_id, op_id)
        updated = mutator(json.loads(json.dumps(current)) if current is not None else None)
        if updated is None:
            return current
        if updated is DELETE_ROW:
            txn.delete_handoff(task_id, op_id)
        else:
            txn.put_handoff(task_id, kind, op_id, updated)
        txn.touch(task_id)
        return None if updated is DELETE_ROW else updated


def handoff_row(root: Any, task_id: str, op_id: str) -> Optional[Any]:
    """One operation row as recorded (``patch_handoff``), None when absent; a read transaction, no body decoded."""
    with open_store(root, write=False) as txn:
        return txn.handoff(str(task_id), str(op_id))


def put_handoffs(root: Any, task_id: str, kind: str, rows: Dict[str, Any], *, only_absent: bool = False) -> None:
    """Upsert several operation rows of one projection in one transaction (``LookupError`` as above).
    ``only_absent`` keeps a row already recorded, decided inside the same write."""
    task_id = str(task_id)
    with open_store(root, write=True) as txn:
        if not txn.row(task_id, "status"):
            raise LookupError(f"task {task_id} has no lifecycle row")
        for op_id, facts in rows.items():
            if not (only_absent and txn.handoff(task_id, str(op_id)) is not None):
                txn.put_handoff(task_id, kind, str(op_id), facts)
        txn.touch(task_id)


def list_documents(root: Any, *, statuses: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Every document, or those whose stored status is one of ``statuses`` (the WHERE prefilter;
    a caller filtering on the EFFECTIVE status still filters the overlaid rows itself)."""
    wanted = None if statuses is None else sorted({str(status) for status in statuses})
    if wanted is not None and not wanted:
        return []
    with open_store(root, write=False) as txn:
        fetched = _fetch(txn) if wanted is None else _fetch(txn, f"t.status IN ({','.join('?' * len(wanted))})", wanted)
    return _decode(fetched)


# (root, ``owes``) -> task id -> (stamp, document ``owes`` selected, or None for one it declined): this process's
# memory of what a recurring pass read last, kept for the selected rows only.
_SEEN: Dict[Tuple[str, Callable[[Dict[str, Any]], bool]], Dict[str, Tuple[tuple, Optional[Dict[str, Any]]]]] = {}
_SEEN_LOCK = threading.Lock()


def owing_documents(root: Any, statuses: Iterable[str], owes: Callable[[Dict[str, Any]], bool]) -> List[Tuple[tuple, Dict[str, Any]]]:
    """The signed documents among STATUSES that ``owes`` selects, in task-id order, as (stamp, private body).
    A recurring pass asks with the same ``owes``: a row whose stamp (``write_seq``, ``updated_at``:
    every write moves it) stands since this process last read it is not read again, so an unchanged selection costs
    one indexed read of the stamps. ``owes`` is a pure function of the document; what only time or another process
    can change is the caller's to judge on each row it gets. A read that fails keeps nothing."""
    import copy

    wanted = sorted({str(status) for status in statuses})
    if not wanted:
        return []
    key = (str(root), owes)
    with _SEEN_LOCK:
        seen = dict(_SEEN.get(key) or {})
    with open_store(root, write=False) as txn:
        stamps = {record["task_id"]: (record["write_seq"], record["updated_at"]) for record in txn.conn.execute(
            f"SELECT task_id, write_seq, updated_at FROM tasks WHERE unlikely(status IN ({','.join('?' * len(wanted))}))",
            wanted)}
        moved = sorted(task_id for task_id, stamp in stamps.items() if task_id not in seen or seen[task_id][0] != stamp)
        fetched = _fetch(txn, "t.task_id IN (SELECT value FROM json_each(?))", (json.dumps(moved),)) if moved else []
    kept = {task_id: seen[task_id] for task_id in stamps if task_id in seen and task_id not in moved}
    kept.update((task_id, (stamps[task_id], None)) for task_id in moved)  # a row without a body owes no document
    for task_id, document in _documents(fetched):
        if task_id in stamps:
            kept[task_id] = (stamps[task_id], document if owes(document) else None)
    with _SEEN_LOCK:
        _SEEN[key] = kept
    return [(stamp, copy.deepcopy(document)) for _, (stamp, document) in sorted(kept.items()) if document is not None]


def filtered_list_candidates(root: Any, statuses: Iterable[str], limit: Optional[int]) -> Iterator[List[Dict[str, Any]]]:
    """Full documents only for the stable page and rows needing an effective overlay, a page of ``_PAGE`` at a time.

    A stable row's status cannot change in that overlay (``task_status`` owns
    the writer's predicate), so the first N matches by their stored ``ts`` are the
    page, even when every uncertain row sorts ahead of them. A completion its drive
    dates otherwise is placed by the stored time until copy-back, as in the list
    without a status. The uncertain rows run through the complete effective reader
    before filtering/limiting.
    The caller keeps what it answers and lets each page go: a store whose rows are not derived yet can hold
    thousands of uncertain ones, tens of GB decoded together. Selected in one read, each page's bodies in its own;
    task-id tie order is preserved.
    Old schemas/NULLs fall back per row, without GET writes. Maintenance's
    existing hot_facts job derives legacy NULLs under the body's write_seq CAS.
    """
    wanted = sorted(set(statuses))
    if not wanted:
        return
    with open_store(root, write=False) as txn:
        where, params = "1", ()
        if int(txn.meta("schema_version") or 1) >= store_hot_facts.LIST_VERSION:
            bound = "" if limit is None else " LIMIT ?"
            params = (*wanted,) if limit is None else (*wanted, int(limit))
            selected = ("SELECT task_id FROM tasks WHERE list_stable=1 "
                        f"AND status IN ({','.join('?' * len(wanted))}) "
                        f"ORDER BY ts DESC, task_id ASC{bound}")
            where = f"t.list_stable IS NULL OR t.list_stable=0 OR t.task_id IN ({selected})"
        selection = capture(txn.conn, f"SELECT t.task_id FROM tasks AS t WHERE {where}", params, ("task_id",))
    ids = sorted(row[0] for row in selection.tuples())
    for start in range(0, len(ids), _PAGE):
        yield list(documents_by_ids(root, ids[start:start + _PAGE]).values())


def _ended_uncertain(txn: Txn, limit: str = "") -> List[str]:
    """Ended rows held uncertain with no retry pointer: an earlier rule left every ended child here for naming its
    drive, the present one only a row whose workspace capture is unfinished."""
    from ouroboros.task_status import FINAL_STATUSES

    if int(txn.meta("schema_version") or 1) < store_hot_facts.LIST_VERSION:
        return []
    ended = sorted(FINAL_STATUSES)
    return [row[0] for row in capture(
        txn.conn, "SELECT task_id FROM tasks INDEXED BY tasks_list_stable WHERE list_stable=0 AND "
        f"status IN ({','.join('?' * len(ended))}) AND superseded_by IS NULL AND retry_task_id IS NULL{limit}",
        ended, ("task_id",)).tuples()]


def list_order_due(root: Any, row: Dict[str, Any], _facts: Any, child: bool) -> bool:
    """One pass over the rows an earlier rule derived (``settle_list_order``); a root without them owes none."""
    if row.get("state") in ("done", "failed"):  # a failed pass waits for the child to run for another reason
        return child and row["state"] == "failed"
    with open_store(root, write=False) as txn:
        return bool(_ended_uncertain(txn, " LIMIT 1"))


def settle_list_order(root: Any, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    """Derive ``list_stable`` again for those rows, in the maintenance child. No body or ``write_seq`` changes, a
    racing body writer wins, and a settled row is not selected again: a stopped pass goes on where it stood."""
    from ouroboros.task_status import stored_list_order_is_final

    with open_store(root, write=False) as txn:
        ids = _ended_uncertain(txn)
    items = 0
    for start in range(0, len(ids), _PAGE // 4):
        if should_stop():
            return {"state": "pending", "items": items}
        with open_store(root, write=False) as txn:
            page = [(txn.row(task_id, "write_seq"), task_id, txn.body_text(task_id)) for task_id in ids[start:start + _PAGE // 4]]
        settled = [(seq, task_id) for seq, task_id, body in page
                   if (document := store_hot_facts.own_document(task_id, body)[0]) and stored_list_order_is_final(document)]
        if settled:
            with open_store(root, write=True) as txn:
                items += txn.conn.executemany("UPDATE tasks SET list_stable=1 WHERE write_seq=? AND task_id=? "
                                              "AND list_stable=0", settled).rowcount
    return {"state": "done", "items": items}


def lineage_where(parent: str, root_id: str, *, direct_only: bool,
                  queue_members: Iterable[str] = ()) -> Tuple[str, Tuple[str, ...]]:
    """The ``find_child_tasks`` prefilter as SQL, starting from this parent's children. Anchors: the
    rows naming PARENT as their parent or (subtree scope) ROOT_ID as their root, any role, and the
    QUEUE_MEMBERS (queued items naming either, whose parent or role may live only in the queue),
    bound as ONE JSON array: the statement's variables never grow with the queue.
    Their lineage closes over ``superseded_by``/``retry_task_id`` in both directions to a fixed
    point. Selected from that closure: the rows the projection can fold onto a child (a retry or
    supersession pointer, or a ``subagent`` row naming the parent/root). The typed pointers are the
    body's own (``store.typed_columns``), so a predecessor whose chain ends on a child is reached
    however long the chain, and unrelated retry history is never read."""
    kin = [(column, value) for column, value in (("parent_task_id", parent),
                                                ("root_task_id", "" if direct_only else root_id)) if value]
    if not kin:
        return "0", ()
    values = tuple(value for _column, value in kin)
    members = sorted({str(member) for member in queue_members if str(member or "").strip()})
    seeds = (json.dumps(members),) if members else ()
    anchors = " OR ".join([f"{column}=?" for column, _value in kin]
                          + ["task_id IN (SELECT value FROM json_each(?))"] * len(seeds))
    reach = (f"WITH RECURSIVE reach(id, successor, retry) AS (SELECT task_id, superseded_by, retry_task_id "
             f"FROM tasks WHERE {anchors} UNION SELECT tasks.task_id, tasks.superseded_by, tasks.retry_task_id "
             "FROM reach JOIN tasks ON tasks.superseded_by=reach.id OR tasks.retry_task_id=reach.id "
             "OR tasks.task_id=reach.successor OR tasks.task_id=reach.retry) SELECT id FROM reach")
    child = " OR ".join(f"t.{column}=?" for column, _value in kin)
    return (f"t.task_id IN ({reach}) AND (t.superseded_by IS NOT NULL OR t.retry_task_id IS NOT NULL "
            f"OR (t.delegation_role='subagent' AND ({child})))", (*values, *seeds, *values))


def select_lineage(root: Any, parent: str, root_id: str, *, direct_only: bool = False,
                   queue_members: Iterable[str] = (), unread: Iterable[str] = (),
                   skipped: Optional[set] = None) -> List[Dict[str, Any]]:
    """The child-lookup candidates in ``task_id`` order (``lineage_where``); the Python projection decides the rest.
    A candidate named in UNREAD that no retry or supersession pointer redirects (its effective row is its own) is not
    fetched: its id goes, in the same read, to SKIPPED, the set a caller passing UNREAD passes with it
    (``task_status.find_child_tasks(settled=...)``)."""
    where, params = lineage_where(str(parent or ""), str(root_id or ""), direct_only=direct_only,
                                  queue_members=queue_members)
    names = sorted({str(task_id) for task_id in unread if str(task_id or "")})
    if names and skipped is None:
        raise TypeError("select_lineage: UNREAD needs the SKIPPED set that receives the rows not fetched")
    captured = None
    with open_store(root, write=False) as txn:
        if names:
            held = ("t.task_id IN (SELECT value FROM json_each(?)) AND t.superseded_by IS NULL "
                    "AND t.retry_task_id IS NULL")
            params = (*params, json.dumps(names))
            captured = capture(txn.conn, "SELECT t.task_id FROM tasks AS t JOIN task_bodies AS b "
                               f"ON b.task_id = t.task_id WHERE ({where}) AND {held}", params, ("task_id",))
            where = f"({where}) AND NOT ({held})"
        fetched = _fetch(txn, where, params)
    if captured is not None:
        skipped.update(row[0] for row in captured.tuples())
    return _decode(fetched)


def task_facts(root: Any, *, where: str = "", params: Iterable[Any] = ()) -> Dict[str, Dict[str, Any]]:
    """Typed facts of every task (keyed by task id) without reading a body: the keys
    ``FACT_KEYS`` as strings (``""`` for no fact), ``presence_authority_recorded`` as a bool."""
    clause = f"WHERE {where}" if where else ""
    with open_store(root, write=False) as txn:
        captured = capture(txn.conn, f"SELECT {','.join(FACT_KEYS)} FROM tasks {clause}", params, FACT_KEYS)
    facts = {}
    for record in captured.rows(key=lambda record: record["task_id"]):
        row = {key: str(record[key] or "") for key in FACT_KEYS if key != "presence_authority_recorded"}
        row["presence_authority_recorded"] = bool(record["presence_authority_recorded"])
        facts[row["task_id"]] = row
    return facts


def presence_task_rows(root: Any, queue_ids: Iterable[str], *, binding: Optional[str] = None) -> Dict[str, dict]:
    """Capture the binding's result candidates and exact queue keys, newest write first, without bodies.

    A queue key must see its canonical row even when that row records a different or empty binding.
    Without a binding, the running header only needs the addressed queue keys.
    """
    columns = ("task_id", "status", "delegation_role", "parent_task_id", "presence_binding_id",
               "presence_authority_recorded", "write_seq", "updated_at")
    select = "SELECT " + ",".join(f"t.{name}" for name in columns)
    ids = sorted(set(queue_ids))
    if binding is None and not ids:
        return {}
    # Make the small queue the outer loop even on stores with planner statistics.
    by_id = f"{select} FROM json_each(?) AS q CROSS JOIN tasks AS t ON t.task_id=q.value"
    with open_store(root, write=False) as txn:
        sql, params = by_id, (json.dumps(ids),)
        if binding is not None:
            # The partial index covers settled rows too. Before the additive schema upgrade the same
            # query still gives the exact result, without write-on-read; boot prepares the index.
            index = (" INDEXED BY tasks_presence_binding"
                     if int(txn.meta("schema_version") or 1) >= store.PRESENCE_BINDING_VERSION else "")
            sql = (f"{select} FROM tasks AS t{index} WHERE t.presence_binding_id=? UNION ALL "
                   f"{by_id} WHERE t.presence_binding_id IS NOT ?")
            params = (binding, *params, binding)
        captured = capture(txn.conn, sql, params, columns)
    return {row["task_id"]: row for row in captured.rows(key=_newest("updated_at") if binding is not None else None,
                                                        reverse=True)}


def newest_ids(root: Any, limit: Optional[int] = None, *, where: str = "", params: Iterable[Any] = ()) -> List[str]:
    """Task ids newest first by the stored ``ts`` (a row without one sorts oldest), ties by id."""
    clause = f"WHERE {where} " if where else ""
    bound = "" if limit is None else f" LIMIT {int(limit)}"
    with open_store(root, write=False) as txn:
        captured = capture(txn.conn, f"SELECT task_id, ts FROM tasks {clause}{_NEWEST_ORDER}{bound}", params,
                           ("task_id", "ts"))
    return [record["task_id"] for record in captured.rows(key=_newest("ts"), reverse=True)]


ROOT_RESULT_WHERE = store.ROOT_RESULT_WHERE


def newest_root_ids(root: Any, limit: Optional[int] = None, *, project_id: str = "") -> List[str]:
    """Root task ids (``ROOT_RESULT_WHERE``) newest first, walked in the root-only index of that
    order (``store.ROOT_WINDOWS``: one project's ``tasks_project_root_ts``, the whole
    store's ``tasks_root_ts``), so ``limit`` bounds the entries read: no child is visited, however
    many are newer than the roots or between them. Unpinned, the planner reads every root through
    ``tasks_parent`` and sorts them all."""
    if not project_id and limit is None:
        raise ValueError("the whole store's newest roots need a limit")
    index, scope, params = (("tasks_project_root_ts", "project_id=? AND ", (project_id,)) if project_id
                            else ("tasks_root_ts", "", ()))
    bound = "" if limit is None else f" LIMIT {int(limit)}"
    with open_store(root, write=False) as txn:
        captured = capture(txn.conn, f"SELECT task_id, ts FROM tasks INDEXED BY {index} "
                           f"WHERE {scope}{ROOT_RESULT_WHERE} {_NEWEST_ORDER}{bound}", params, ("task_id", "ts"))
    return [record["task_id"] for record in captured.rows(key=_newest("ts"), reverse=True)]


def project_result_counts(root: Any, project_id: str) -> Tuple[int, int]:
    """``(roots, children)`` among one project's results, counted without a body: its roots over
    its root index, all its rows over ``tasks_project`` alone (a child's table row is never read)."""
    with open_store(root, write=False) as txn:
        roots = txn.conn.execute(f"SELECT COUNT(*) FROM tasks INDEXED BY tasks_project_root_ts WHERE project_id=? "
                                 f"AND {ROOT_RESULT_WHERE}", (project_id,)).fetchone()[0]
        results = txn.conn.execute("SELECT COUNT(*) FROM tasks INDEXED BY tasks_project WHERE project_id=?",
                                   (project_id,)).fetchone()[0]
    return int(roots), int(results) - int(roots)


def documents_by_ids(root: Any, task_ids: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    ids = [str(task_id) for task_id in task_ids]
    if not ids:
        return {}
    with open_store(root, write=False) as txn:
        fetched = _fetch(txn, f"t.task_id IN ({','.join('?' * len(ids))})", ids)
    # Keyed by each row's stored id: a body that names another task never stands for that one.
    return dict(_documents(fetched))


_NOTE_KEYS = ("task_id", "status", "working_notes")
_QUESTION_KEYS = ("task_id", "status", "owner_quiz", "owner_wait")
_EPISODE_KEYS = ("task_id", "status", "continued_by", "continuation_admission")


def working_note_documents(root: Any, task_ids: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    """Only identity, status and the working-notes pointer, from one current-body snapshot."""
    ids = sorted({str(task_id) for task_id in task_ids})
    if not ids:
        return {}
    with open_store(root, write=False) as txn:
        pages = _field_pages(txn, ids, _NOTE_KEYS)
    return _field_documents(pages, _NOTE_KEYS)


class QuestionIndexUnavailable(RuntimeError):
    """The owner_questions set could not be read inside the task snapshot."""


def question_documents(root: Any, task_ids: Optional[Iterable[str]] = None) -> Dict[str, Dict[str, Any]]:
    """Body identity, status, questions and wait, keyed by stored id for the caller to admit.

    With no ids, capture owner_questions members and tasks whose flag boot has yet to derive
    in the same snapshot as their fields. Only the quiz blocks say which questions are current.
    Even a member without a task row gets {}. An explicit id can still read its body if the
    index row was lost. Only an id missing from both tables is omitted. A missing or unreadable
    body gives {}. Only membership failures raise QuestionIndexUnavailable.
    """
    from ouroboros import obligations

    if task_ids is not None:
        ids = sorted({str(task_id) for task_id in task_ids})
        if not ids:
            return {}
    with open_store(root, write=False) as txn:
        if task_ids is None:
            try:
                members = obligations.members_in(txn, "owner_questions")
                # A separate probe uses tasks_underived_flags. OR with the 1s would walk all tasks.
                underived = txn.conn.execute("SELECT task_id FROM tasks WHERE has_owner_questions IS NULL")
                ids = list(members)
                ids.extend(tid for (tid,) in underived if tid not in members)
            except Exception as exc:
                raise QuestionIndexUnavailable("could not read owner_questions") from exc
        pages = _field_pages(txn, ids, _QUESTION_KEYS, include_unindexed=task_ids is not None)
    return _field_documents(pages, _QUESTION_KEYS, required=ids if task_ids is None else ())


def episode_documents(root: Any, task_ids: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    """Identity, status and Continue links, captured briefly and decoded after the snapshot closes."""
    ids = sorted({str(task_id) for task_id in task_ids})
    if not ids:
        return {}
    with open_store(root, write=False) as txn:
        pages = _field_pages(txn, ids, _EPISODE_KEYS)
    return _field_documents(pages, _EPISODE_KEYS)


class UnindexedEpisode(NamedTuple):
    view: Optional[str]
    raw: Optional[str]

    def document(self) -> Dict[str, Any]:
        return _field_document(_EPISODE_KEYS, *self)


def episode_stamps(root: Any, ids: Collection[str], *, txn: Optional[Txn] = None) -> Dict[str, tuple]:
    """Without an index row, compare the captured episode fields themselves at close."""
    found: Dict[str, tuple] = signatures(root, ids, txn=txn)
    if len(found) < len(ids):
        with open_store(root, write=False) if txn is None else nullcontext(txn) as reader:
            sql = _field_select(_EPISODE_KEYS, include_unindexed=True)
            rows = reader.conn.execute(sql, (json.dumps(sorted(set(ids) - found.keys())),)).fetchall()
        found.update((tid, UnindexedEpisode(view, raw)) for tid, view, raw in rows)
    return found


def occupied_in(txn: Txn) -> bytes:
    from ouroboros.store_import import OCCUPIED

    record = txn.conn.execute(
        "SELECT CAST(value AS BLOB) FROM meta WHERE key=?", (OCCUPIED,)).fetchone()
    return b"{}" if record is None else record[0]


def decode_occupied(raw: bytes) -> Optional[dict]:
    try:
        occupied = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        return None
    return occupied if isinstance(occupied, dict) else None


def _field_pages(txn: Txn, ids: List[str], keys: Tuple[str, ...], *, include_unindexed: bool = False) -> List[Captured]:
    select = _field_select(keys, include_unindexed=include_unindexed)
    return [rows for _page, rows in _pages(txn, ids, select, ("task_id", "view", "raw"))]


def _field_select(keys: Tuple[str, ...], *, include_unindexed: bool) -> str:
    """Capture named body fields together for decoding after the snapshot closes.

    Multi-path extraction preserves JSON types. TEXT outside strict JSON (including the
    NaN/Infinity ``machine_json`` writes) travels whole. Even a string that passes json_valid
    can contain invalid UTF-8. Carry question and episode fields in hex to isolate damage to one
    row, keeping the compact text encoding of working-note pointers.
    """
    paths = ", ".join(f"'$.{key}'" for key in keys)
    extract = f"json_extract(b.body, {paths})"
    view = f"'' || {extract}"
    if keys == _QUESTION_KEYS:
        # A quiz can precede the first status. Neither field, when written, may be JSON null.
        view = f"""CASE WHEN typeof(b.body) = 'text' AND json_type(b.body, '$.owner_quiz') IS NOT 'null'
                      AND json_type(b.body, '$.status') IS NOT 'null' THEN hex({extract}) END"""
    elif keys == _EPISODE_KEYS:
        # Multi-path extraction returns null for both an absent link and an explicit JSON null.
        present = ", ".join(f"json_type(b.body, '$.{key}') IS NOT NULL" for key in keys)
        view = f"hex(json_array({extract}, {present}))"
    if include_unindexed:
        # Seek both halves by the requested id. The body's own id still has to pass admission.
        identity, source = "ids.value", """FROM json_each(?) AS ids
            LEFT JOIN tasks AS t ON t.task_id = ids.value
            LEFT JOIN task_bodies AS b ON b.task_id = ids.value
            WHERE t.task_id IS NOT NULL OR b.task_id IS NOT NULL"""
    else:
        identity, source = "t.task_id", """FROM tasks AS t LEFT JOIN task_bodies AS b ON b.task_id = t.task_id
            WHERE t.task_id IN (SELECT value FROM json_each(?))"""
    return f"""SELECT {identity} AS task_id, CASE WHEN json_valid(b.body) THEN
        CASE WHEN json_type(b.body) = 'object' THEN {view} END END AS view,
        CASE WHEN typeof(b.body) = 'text' AND NOT json_valid(b.body) THEN hex(b.body) END AS raw
        {source}"""


def _field_documents(pages: List[Captured], keys: Tuple[str, ...], *,
                     required: Iterable[str] = ()) -> Dict[str, Dict[str, Any]]:
    documents = {task_id: {} for task_id in required}
    for page in pages:
        for task_id, view, raw in page.tuples():
            documents[task_id] = _field_document(keys, view, raw)
    return documents


def _field_document(keys: Tuple[str, ...], view: Optional[str], raw: Optional[str]) -> Dict[str, Any]:
    try:
        if view is not None:
            if keys in (_QUESTION_KEYS, _EPISODE_KEYS):
                view = bytes.fromhex(view).decode("utf-8")
            values = json.loads(view)
            if keys == _EPISODE_KEYS:
                values, *present = values
                return {key: value for key, value, seen in zip(keys, values, present) if seen}
            fields = dict(zip(keys, values))
        else:
            document = json.loads(bytes.fromhex(raw).decode("utf-8")) if raw is not None else None
            if not isinstance(document, dict):
                return {}
            if keys == _EPISODE_KEYS:
                return {key: document[key] for key in keys if key in document}
            if keys == _QUESTION_KEYS and any(document.get(k, False) is None for k in ("status", "owner_quiz")):
                return {}
            fields = {key: document.get(key) for key in keys}
    except (ValueError, RecursionError):
        return {}
    if keys == _QUESTION_KEYS and all(value is None for value in fields.values()):
        return {}
    return fields


def origin_documents(root: Any, origin: str) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """``(documents, faults)`` an owner message's operation may be: each row whose typed top-level origin is
    ORIGIN (``<chat_id>:<client_message_id>``, ``store_hot_facts.task_columns``), and each row an older writer
    left underived (NULL) whose stored body holds the client message id as a writer encodes it (the only way
    its own origin could name it). The stored bodies (no handoff or card rows) are decoded after the read;
    ``faults`` names each selected row whose body is missing or not its own task's object (``own_document``):
    unknown, never absent. The key is discovery: the caller validates the complete origin of every document it
    uses. Once every row derives its origin, unrelated rows cost nothing here."""
    client_message_id = str(origin).partition(":")[2]
    needles = sorted({json.dumps(client_message_id, ensure_ascii=escaped) for escaped in (False, True)})
    holds = " OR ".join("instr(b.body, ?) > 0" for _needle in needles)
    with open_store(root, write=False) as txn:
        if int(txn.meta("schema_version") or 1) >= store_hot_facts.ORIGIN_VERSION:
            select, params = ("SELECT task_id FROM tasks INDEXED BY tasks_origin WHERE origin=? AND origin<>'' UNION "
                              "SELECT t.task_id FROM tasks AS t INDEXED BY tasks_underived_origin JOIN task_bodies AS b "
                              f"ON b.task_id=t.task_id WHERE t.origin IS NULL AND ({holds})"), (str(origin), *needles)
        else:  # a store before the column: every row is underived
            select, params = f"SELECT b.task_id FROM task_bodies AS b WHERE {holds}", tuple(needles)
        ids = sorted(row[0] for row in capture(txn.conn, select, params, ("task_id",)).tuples())
        pages = [page for _ids, page in _pages(txn, ids, _BODY_PAGE, ("task_id", "body", "body_hex"))]
    documents: Dict[str, Dict[str, Any]] = {}
    faults: Dict[str, str] = {}
    for record in _with_bodies([{"task_id": task_id} for task_id in ids], pages):  # each selected id, body or None
        document, fault = store_hot_facts.own_document(record["task_id"], record["body"])
        if fault:
            faults[record["task_id"]] = fault
        else:
            documents[record["task_id"]] = document
    return documents, faults


# A display read (``task_reads``: history cards; ``effective_task_result`` with
# ``materialize_artifacts=False``, retry successors and child replicas included) takes every
# stored key except the bulky evidence no such reader uses — 94 MB of heads for 1.46 GB of
# bodies on a long-lived install. A DROPPED key goes; a KEPT key keeps only the named sub-keys
# it is read through; every other key, a new fact included, arrives as stored. The evidence
# goes to task detail, Continue and writers (cost planes, verification, plan/review state,
# traces, artifacts — whose materialized view is the ``materialize_artifacts=True`` read).
# A display reader that needs a dropped path names it here; ``tests/test_task_reads.py``
# builds a page from display views and from full documents and requires the same page.
DISPLAY_DROPPED: Tuple[str, ...] = (
    "trace_refs", "review_evidence", "artifacts", "result", "trace_summary", "governing_owner_words",
    "governing_schedule_text", "work_order_room_words", "work_order_room_gaps", "park_task", "swarm_receipt",
    "promotion_intent", "held_owner_messages", "_update_quiz_post_answer", "governing_owner_words_gaps",
    "verification_ledger", "plan_review_state", "acceptance_debt", "mutation_evidence", "context",
    "continuation_narrative", "origin_message_text", "owner_mailbox", "subagent_availability", "plan_record",
    "review_status", "schedule_admission", "task_acceptance_review_accounting", "review_thread_releases",
    "delegated_result_taken", "payload_release", "read_spans", "admitted_opening_ref",  # the wake reads it whole
    *(f"metadata.{key}" for key in (
        "task_contract", "main_routing_manifest", "governing_owner_words", "work_order_room_words", "work_order_room_gaps",
        "routing_contract", "project_routing_manifest", "subagent_envelope", "owner_corpus", "origin_message_text", "wake_observation",
        "project_last_task_result", "current_chat", "workspace_preflight", "workspace_copy", "late_answer",
        "governing_schedule_text", "governing_owner_words_gaps")),
)
DISPLAY_KEPT: Dict[str, Tuple[str, ...]] = {
    "artifact_bundle": ("status",), "task_contract": ("deadline_at", "capability_ceiling"),
    "task_contract.capability_ceiling": ("schema_version",),  # history classifies legacy schedule reports by shape, not grants
    "loop_outcome": ("usage",), "loop_outcome.usage": ("total_rounds",),  # history's accepted solve responses
    # Who asked for a Continue (``initiator_meta``), without the continuation's evidence.
    "metadata.continuation": ("admission",), "metadata.continuation.admission": ("by",),
    "metadata.continuation.admission.by": ("actor",),
    # The executor a child selected (``subagent_messages.requested_executor_route``): its route's kind and display
    # target, never the row's account pin, local API connection name, or other snapshot facts. A parent key precedes
    # its nested key (each reads the stored body).
    "configured_subagent": ("route",), "configured_subagent.route": ("kind", "target_id"),
    "metadata.configured_subagent": ("route",), "metadata.configured_subagent.route": ("kind", "target_id"),
}
_KEEP = "__keep__"  # a path no kept object holds: the no-op target of a conditional edit


def _display_sql(column: str = "b.body") -> str:
    """One stored body's display view in SQLite JSON1 functions of the store's SQLite floor (no
    ``->``): presence, booleans and nulls are kept exactly, a non-object KEPT value as stored."""
    def path(*parts: str) -> str:
        return "'$." + ".".join(parts) + "'"

    view = (f"json_remove({column}, {', '.join(path(*key.split('.')) for key in DISPLAY_DROPPED)})"
            if DISPLAY_DROPPED else f"json({column})")
    for key, kept in DISPLAY_KEPT.items():
        is_object = f"json_type({column}, {path(key)}) = 'object'"
        values = [f"CASE json_type({column}, {path(key, sub)}) WHEN 'true' THEN json('true') WHEN 'false' "
                  f"THEN json('false') WHEN 'null' THEN json('null') ELSE json_extract({column}, {path(key, sub)}) END"
                  for sub in kept]
        built = "json_object(" + ", ".join(f"'{sub}', {value}" for sub, value in zip(kept, values)) + ")"
        absent = ", ".join(f"CASE WHEN json_type({column}, {path(key, sub)}) IS NULL THEN {path(sub)} "
                           f"ELSE {path(_KEEP)} END" for sub in kept)
        view = (f"json_replace({view}, CASE WHEN {is_object} THEN {path(key)} ELSE {path(key, _KEEP)} END, "
                f"CASE WHEN {is_object} THEN json_remove({built}, {absent}) END)")
    # The old-review presenter needs affirmative answer evidence even when this view
    # drops result. Project one bit from the same body; no extra read or stored field.
    present = f"json_type({column}, '$.result') = 'text' AND json_extract({column}, '$.result') <> ''"
    return f"json_set({view}, '$._result_text_present', json(CASE WHEN {present} THEN 'true' ELSE 'false' END))"


def _card_sql(view: str) -> str:
    """``view`` with the task's card row merged over it (``store_task_cards.project`` in SQL, one
    ``json_patch`` per carded row): the row's non-NULL facts replace the view's, in place or appended."""
    patch = ("json_remove(json_object(" + ", ".join(f"'{name}', c.{name}" for name in store_task_cards.FIELDS) + "), "
             + ", ".join(f"CASE WHEN c.{name} IS NULL THEN '$.{name}' ELSE '$.held' END" for name in store_task_cards.FIELDS) + ")")
    return f"CASE WHEN c.task_id IS NULL THEN {view} ELSE json_patch({view}, {patch}) END"


def _project_display_configured_route(document: Dict[str, Any]) -> bool:
    """Re-project kept ``configured_subagent.route`` through ``requested_executor_route`` in display views."""
    from ouroboros.subagent_messages import requested_executor_route

    changed = False
    for container in (document, document.get("metadata")):
        if not isinstance(container, dict):
            continue
        snapshot = container.get("configured_subagent")
        route = snapshot.get("route") if isinstance(snapshot, dict) else None
        if not isinstance(route, dict) or route.get("kind") != "api_model" or not isinstance(route.get("target_id"), str):
            continue
        projected = requested_executor_route(container)
        if projected:
            if projected != route:
                snapshot["route"] = projected
                changed = True
        else:
            route.pop("target_id", None)
            changed = True
    return changed


def display_documents(root: Any, task_ids: Iterable[str],
                      versions: Optional[Dict[str, int]] = None) -> Dict[str, str]:
    """The display views (``DISPLAY_DROPPED``) of several documents as JSON text, row-backed
    fields projected: ONE aggregated row in ONE short read, everything else after it closes.
    A page of tasks costs a few interpreter hand-offs and kilobytes, not a row step per task and
    the megabytes of evidence; each caller decodes its own private copy of a text. ``versions``
    receives each view's ``write_seq`` from the same read."""
    ids = sorted({str(task_id) for task_id in task_ids if str(task_id or "").strip()})
    if not ids:
        return {}
    with open_store(root, write=False) as txn:
        _columns, join = store_task_cards.select(txn)
        view = _card_sql(_display_sql()) if join else _display_sql()
        views = capture(txn.conn,  # '' || ...: the view travels as a string, decoded per use
                        f"SELECT t.task_id, '' || {view} AS view, t.write_seq FROM tasks AS t JOIN task_bodies AS b "
                        f"ON b.task_id = t.task_id{join} WHERE t.task_id IN (SELECT value FROM json_each(?))",
                        (json.dumps(ids),), ("task_id", "view", "write_seq"))
        handoff_capture = _handoff_capture(txn, json.dumps(ids))
    handoff_rows = _handoff_records(handoff_capture)
    handoffs = store.decode_handoffs(ids, handoff_rows)
    held = {record["task_id"] for record in handoff_rows}
    found = views.tuples()
    if versions is not None:
        versions.update((task_id, int(seq or 0)) for task_id, _text, seq in found)
    projected: Dict[str, str] = {}
    for task_id, text, _seq in found:
        needs_route = '"configured_subagent"' in text and '"api_model"' in text and "@" in text and "::" in text
        if task_id not in held and not needs_route:
            projected[task_id] = text
            continue
        doc = json.loads(text)
        changed = False
        if task_id in held:
            doc = store.project_handoffs(doc, handoffs[task_id])
            changed = True
        if needs_route and _project_display_configured_route(doc):
            changed = True
        projected[task_id] = store.document_text(doc) if changed else text
    return projected


def task_versions(root: Any, task_ids: Iterable[str]) -> Dict[str, Tuple[int, str, bool]]:
    """Each stored task's ``(write_seq, status, owes_synthesis)``, typed columns only, in ONE
    aggregated row: whether documents a window shows changed since it read them, and which of them
    are settled now. An id the store does not hold is absent from the answer."""
    ids = sorted({str(task_id) for task_id in task_ids if str(task_id or "").strip()})
    if not ids:
        return {}
    with open_store(root, write=False) as txn:
        captured = capture(txn.conn, "SELECT task_id, write_seq, status, owes_synthesis FROM tasks WHERE task_id IN "
                           "(SELECT value FROM json_each(?))", (json.dumps(ids),),
                           ("task_id", "write_seq", "status", "owes_synthesis"))
    return {task_id: (int(seq or 0), str(status or ""), bool(owes)) for task_id, seq, status, owes in captured.tuples()}


def task_drive_status(root: Any, task_ids: Iterable[str]) -> Dict[str, Tuple[str, str]]:
    """Each stored task's ``(status, its own drive)`` from typed columns in ONE read, no body
    decoded: the drive is its ``child_drive_root``, else ``headless_child_drive_root``, else
    ``drive_root`` (``""`` for none). An id the store does not hold is absent from the answer."""
    ids = sorted({str(task_id) for task_id in task_ids if str(task_id or "").strip()})
    if not ids:
        return {}
    with open_store(root, write=False) as txn:
        captured = capture(txn.conn, "SELECT task_id, status, COALESCE(child_drive_root, headless_child_drive_root, "
                           "drive_root) AS drive FROM tasks WHERE task_id IN (SELECT value FROM json_each(?))",
                           (json.dumps(ids),), ("task_id", "status", "drive"))
    return {str(task_id): (str(status or ""), str(drive or "")) for task_id, status, drive in captured.tuples()}


def process_scope_outcomes(root: Any, task_ids: Iterable[str]) -> tuple[int, list[dict]]:
    """Addressed scope outcomes and their store revision, without loading answers.

    The canonical store may never adopt this row (e.g. cancellation). Absence is
    legal; a damaged stored body or outcome is not evidence that the scope ended.
    """
    with open_store(root, write=False) as txn:
        revision = txn.revision()
        raw = capture(txn.conn,
                      "SELECT '' || CASE WHEN json_valid(b.body) THEN CASE WHEN json_extract(b.body, '$.task_id')=t.task_id "
                      "AND json_type(b.body, '$.status')='text' THEN CASE COALESCE(json_type(b.body, '$.process_scope'), 'null') "
                      "WHEN 'object' THEN json_extract(b.body, '$.process_scope') WHEN 'null' THEN '{}' END "
                      "END END AS outcome FROM tasks t LEFT JOIN task_bodies b USING (task_id) "
                      "WHERE t.task_id IN (SELECT value FROM json_each(?))", (json.dumps(sorted(task_ids)),), ("outcome",))
    rows = [json.loads(text) for (text,) in raw.tuples()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("invalid process scope outcome")
    return revision, rows


def collection_flags(root: Any, task_ids: Iterable[str]) -> Dict[str, Tuple[Optional[bool], Optional[bool]]]:
    """Each stored task's derived ``(review_collection_pending, plan_collection_pending)`` in ONE read, no body
    decoded: what ``obligations.review_collection_pending`` and ``plan_record.collection_pending`` answered for its
    stored body, ``None`` while the row is underived. An id the store does not hold is absent from the answer."""
    ids = sorted({str(task_id) for task_id in task_ids if str(task_id or "").strip()})
    if not ids:
        return {}
    with open_store(root, write=False) as txn:
        captured = capture(txn.conn, "SELECT task_id, review_collection_pending, plan_collection_pending FROM tasks "
                           "WHERE task_id IN (SELECT value FROM json_each(?))", (json.dumps(ids),),
                           ("task_id", "review_collection_pending", "plan_collection_pending"))
    return {str(task_id): (None if review is None else bool(review), None if plan is None else bool(plan))
            for task_id, review, plan in captured.tuples()}


def stable_finals(root: Any, task_ids: Iterable[str]) -> Dict[str, Optional[bool]]:
    """Each stored task's derived ``list_stable`` in ONE read, no body decoded: whether its writer found the stored
    status final with no overlay of the effective reader able to change it (``task_status.stored_list_order_is_final``:
    no retry or supersession pointer, workspace finalization settled; a child drive changes neither). A fact about the
    row its writer committed with the body, not a fresh read of that body. ``None`` while the row is underived; ``{}``
    below the schema that holds the column. An id the store does not hold with a body, or not a valid id as given,
    is absent."""
    from ouroboros.task_results import validate_task_id

    def exact(task_id: Any) -> bool:  # only an id its own reader would take as given: a padded one is not this row
        try:
            return validate_task_id(task_id) == task_id
        except ValueError:
            return False

    ids = sorted({str(task_id) for task_id in task_ids if exact(str(task_id or ""))})
    if not ids:
        return {}
    with open_store(root, write=False) as txn:
        if int(txn.meta("schema_version") or 1) < store_hot_facts.LIST_VERSION:
            return {}
        captured = capture(txn.conn, "SELECT t.task_id, t.list_stable FROM tasks AS t JOIN task_bodies AS b "
                           "ON b.task_id=t.task_id WHERE t.task_id IN (SELECT value FROM json_each(?))",
                           (json.dumps(ids),), ("task_id", "list_stable"))
    return {str(task_id): None if stable is None else bool(stable) for task_id, stable in captured.tuples()}


def stated_roots(root: Any, task_ids: Iterable[str]) -> Dict[str, str]:
    """The top-level ``root_task_id`` each task's own stored body states, for the rows no retry or supersession
    pointer redirects, in ONE read: SQLite reads the one field, no body is decoded here. What the effective reader
    answers for such a row (its replica and queue overlays never replace a stated root), for a body the store's writer
    serialized (one key each: SQLite takes a repeated key's first value, Python its last). A row that states none
    (absent, empty or not text), has no readable text body, or is redirected is absent: its own read answers."""
    ids = sorted({str(task_id) for task_id in task_ids if str(task_id or "").strip()})
    if not ids:
        return {}
    with open_store(root, write=False) as txn:
        captured = capture(txn.conn, "SELECT t.task_id, CASE WHEN typeof(b.body)<>'text' THEN NULL WHEN NOT "
                           "json_valid(b.body) THEN NULL WHEN json_type(b.body, '$.root_task_id')='text' THEN "
                           "json_extract(b.body, '$.root_task_id') END AS stated FROM tasks AS t JOIN task_bodies AS b "
                           "ON b.task_id=t.task_id WHERE t.task_id IN (SELECT value FROM json_each(?)) "
                           "AND t.superseded_by IS NULL AND t.retry_task_id IS NULL", (json.dumps(ids),),
                           ("task_id", "stated"))
    return {str(task_id): str(stated) for task_id, stated in captured.tuples() if stated}


def task_ids(root: Any) -> List[str]:
    with open_store(root, write=False) as txn:
        captured = capture(txn.conn, "SELECT task_id FROM tasks", (), ("task_id",))
    return sorted(row[0] for row in captured.tuples())


# Python's strip alphabet ends at U+3000. Only these code points travel through json_each.
_PLAN_SPACES = json.dumps([code for code in range(0x3001) if chr(code).isspace()])
# Walk existing whitespace prefixes on either side of the literal tree id (the step with no upper bound).
# Under BINARY, [prefix + c, prefix + successor(c)) tests one branch with one seek, even across NUL.
# Drive both equality lookups from these spellings after ANALYZE too, skipping entire non-space suffixes.
_PLAN_CANDIDATES = """
WITH RECURSIVE step(lo, hi) AS (
    SELECT ?1, NULL UNION ALL SELECT char(value), char(value + 1) FROM json_each(?2)
), spelling(prefix, matched) AS (
    VALUES ('', ?1 = '')
    UNION ALL
    SELECT prefix || lo, matched OR hi IS NULL FROM spelling CROSS JOIN step
    WHERE CASE WHEN hi IS NULL THEN NOT matched ELSE
        EXISTS (SELECT 1 FROM tasks INDEXED BY tasks_root
                WHERE root_task_id >= prefix || lo AND root_task_id < prefix || hi)
        OR EXISTS (SELECT 1 FROM tasks WHERE task_id >= prefix || lo AND task_id < prefix || hi)
    END
)
SELECT task_id FROM spelling CROSS JOIN tasks INDEXED BY tasks_root WHERE matched AND root_task_id = prefix
UNION
SELECT task_id FROM spelling CROSS JOIN tasks WHERE matched AND task_id = prefix
"""


def plan_candidates(txn: Txn, tree_id: str) -> Captured:
    """Capture raw keys for the binding lookup. Only a document can confirm the plan root.

    A plan uses the stripped top-level root or the stripped task id. A legacy NULL root leaves only
    the latter. Today's lineage_root can index a nested metadata root instead, so probe both columns.
    """
    if not tree_id.strip():
        return Captured("[]", ("task_id",))
    return capture(txn.conn, _PLAN_CANDIDATES, (tree_id.strip(), _PLAN_SPACES), ("task_id",))


class TreeCensus(NamedTuple):
    """One tree's membership read (``tree_facts``): ``members`` by task id, and ``unresolved``, each
    row whose own record could not be read, as ``{"reason", "linked"}``. A member reached by ancestry
    is in both: its membership is proven, its own record is still unknown."""
    members: Dict[str, dict]
    unresolved: Dict[str, dict]


_TREE_ROW = ("task_id", "status", "parent_task_id", "root_task_id", "retry_task_id", "superseded_by")
_TREE_SQL = ",".join(f"t.{name}" for name in _TREE_ROW)
_LINKS = ("parent_task_id", "retry_task_id", "superseded_by")


class UnderivedTreeRows(NamedTuple):
    stamps: dict
    rows: dict
    faults: dict
    roots: dict


_UNDERIVED_TREE = "FROM tasks AS t INDEXED BY tasks_underived_root WHERE t.root_task_id IS NULL"


def underived_tree_rows(root: Any, known: Optional[UnderivedTreeRows] = None) -> UnderivedTreeRows:
    """One off-lock legacy lookup per drive pass; refresh only changed source rows for a move.

    The old writers left NULL roots even for live children. Read those bodies once,
    not once per possible root, and retain only lineage facts and their revisions.
    """
    columns = (*_TREE_ROW, "write_seq", "updated_at")
    with open_store(root, write=False) as txn:
        records = capture(txn.conn, f"SELECT {_TREE_SQL},t.write_seq,t.updated_at {_UNDERIVED_TREE}", (), columns).rows()
        stamps = {row["task_id"]: (row["write_seq"], row["updated_at"]) for row in records}
        if known is not None and stamps == known.stamps:
            return known
        changed = [row for row in records if known is None or known.stamps.get(row["task_id"]) != stamps[row["task_id"]]]
        ids = [row["task_id"] for row in changed]
        pages = [page for _ids, page in _pages(txn, ids, _BODY_PAGE, ("task_id", "body", "body_hex"))]
    _, rows, faults = _validated("", {}, _with_bodies(changed, pages))
    if known is not None:
        rows.update({tid: known.rows[tid] for tid in stamps.keys() - rows.keys()})
        faults.update({tid: fault for tid, fault in known.faults.items() if tid in stamps and
                       stamps[tid] == known.stamps[tid]})
    roots: dict = {}
    for tid, row in rows.items():
        if row["root_task_id"] is not None:
            roots.setdefault(row["root_task_id"], {})[tid] = row
    return UnderivedTreeRows(stamps, rows, faults, roots)


def underived_tree_unchanged(txn: Txn, known: UnderivedTreeRows) -> bool:
    """Move barrier: a narrow index read, no legacy bodies or history replay under Q."""
    rows = txn.conn.execute(f"SELECT t.task_id,t.write_seq,t.updated_at {_UNDERIVED_TREE} LIMIT ?",
                            (len(known.stamps) + 1,))
    return {tid: (seq, updated) for tid, seq, updated in rows} == known.stamps


def _validated(tree_id: str, selected: Dict[str, dict], captured: list) -> Tuple[dict, dict, dict]:
    """``(members, rows, faults)`` once each CAPTURED body is validated as its own row's object:
    ``rows`` hold the root each captured row may be read with (``None``: unknown)."""
    members, rows, faults = dict(selected), {}, {}
    for record in captured:
        tid, row = record["task_id"], {name: record[name] for name in _TREE_ROW}
        document, fault = store_hot_facts.own_document(tid, record["body"])
        if fault:
            faults[tid], row["root_task_id"] = fault, None
            members.pop(tid, None)  # a flagged row's typed root may be another task's
        elif row["root_task_id"] is None:
            row["root_task_id"] = store_hot_facts.lineage_root(document)
            if row["root_task_id"] == tree_id:
                members[tid] = row
        rows[tid] = row
    return members, rows, faults


def _tied(tree_id: str, members: Dict[str, dict], rows: Dict[str, dict], faults: Dict[str, str],
          ties: set) -> Dict[str, dict]:
    """Each fault, ``linked`` when it is a member or typed edges to or from this tree or TIES tie it."""
    tied = {tid for tid in faults if tid == tree_id or tid in ties or tid in members}
    while True:
        known = {tree_id, *members, *tied}
        named = {row.get(link) for row in (*members.values(), *(rows[tid] for tid in tied)) for link in _LINKS}
        more = {tid for tid in faults.keys() - tied if tid in named or {rows[tid][link] for link in _LINKS} & known}
        if not more:
            return {tid: {"reason": fault, "linked": tid in tied} for tid, fault in sorted(faults.items())}
        tied |= more


_BODY_PAGE = ("SELECT b.task_id, CASE WHEN typeof(b.body)='blob' THEN NULL ELSE b.body END AS body, "
              "CASE WHEN typeof(b.body)='blob' THEN hex(b.body) END AS body_hex FROM task_bodies AS b "
              "WHERE b.task_id IN (SELECT value FROM json_each(?))")  # a damaged BLOB body travels as its bytes


def _with_bodies(records: List[dict], pages: List[Captured]) -> List[dict]:
    """Each census row with its stored body as the per-row read saw it: the text, a BLOB's own bytes, or ``None``
    for a row without one."""
    bodies = {}
    for page in pages:
        for task_id, text, hexed in page.tuples():
            bodies[task_id] = bytes.fromhex(hexed) if hexed is not None else text
    return [{**record, "body": bodies.get(record["task_id"])} for record in records]


def _keyed(captured: Captured) -> Dict[str, dict]:
    """A captured census selection by task id, in the aggregate's order. None of the census statements has an
    ORDER BY, so the per-row read's order was unspecified as well; that the two answer in the same order, with and
    without planner statistics, is pinned by tests/test_store_capture_readers.py, not promised by SQLite."""
    return {row["task_id"]: row for row in captured.rows()}


def tree_facts(root: Any, tree_id: str, *, descendants: bool = False,
               queue_rows: Iterable[dict] = (), linked: Iterable[str] = (),
               underived: Optional[UnderivedTreeRows] = None) -> TreeCensus:
    """Typed membership; a row whose root rests on its own record is validated alone.

    The indexed root column selects the tree. An underived (NULL) root, and this tree's
    flagged row (``control_valid=0``: a bad status, or an older job's columns from another
    task's body), counts once its body is its own object, rooted by ``store_hot_facts.lineage_root``.
    A missing, unparsable, non-object or other task's body leaves that ROW unresolved, never the
    census: ``linked`` when a typed parent/retry/supersession edge to or from this tree, a handoff
    naming it or a caller's ``linked`` id (queue, custody, model request) ties it here; otherwise
    a named gap, neither member nor proof of absence. A store failure raises. Each statement is
    captured in one step (``store_capture``), the bodies in pages of ids (``_pages``), and decoded after
    the read, unless descendant anchors need them within it (one snapshot either way).
    Descendant selection closes over the indexed parent chain, including bridges present only in
    the queue snapshot; a row reached so is a member by ancestry, and a damaged one stays named
    (linked) beside it. Durable rows win over queue rows. The caller still applies its own
    depth/ancestry rule to this selected superset. Drive settlement can supply its pass's
    ``underived`` selection and rechecks that witness before moving. Damaged rows tied to
    neither the indexed tree nor its links do not hold an unrelated drive.
    """
    tree_id = str(tree_id)
    with open_store(root, write=False) as txn:
        version = store_hot_facts.VERSION  # first schema with control_valid
        flagged = int(txn.meta("schema_version") or version) >= version
        conditions, params = ([] if underived is not None else ["t.root_task_id IS NULL"]), ()
        if flagged:
            conditions.append("(t.root_task_id=? AND t.control_valid=0)")
            params = (tree_id,)
        # The rows first, then their bodies by pages of ids: every underived body of an install still deriving
        # them, in one aggregate, could pass SQLite's string limit.
        where = " OR ".join(conditions)
        records = capture(txn.conn, f"SELECT {_TREE_SQL} FROM tasks AS t WHERE {where}", params, _TREE_ROW).rows() if where else []
        ids = [record["task_id"] for record in records]
        bodies = [page for _ids, page in _pages(txn, ids, _BODY_PAGE, ("task_id", "body", "body_hex"))]
        selected = capture(txn.conn, f"SELECT {_TREE_SQL} FROM tasks AS t WHERE t.root_task_id=?", (tree_id,),
                           _TREE_ROW)
        handoffs = capture(txn.conn,  # a damaged handoff ties nothing
                           "SELECT task_id FROM task_handoffs WHERE task_id IN (SELECT value FROM json_each(?)) AND "
                           "CASE WHEN json_valid(facts) THEN json_extract(facts, '$.root_task_id') END=?",
                           (json.dumps([*ids, *(underived.faults if underived is not None else ())]), tree_id), ("task_id",))
        if descendants:  # the closure's anchors are these rows: decoded inside this one snapshot
            ties = {*map(str, linked), *(row[0] for row in handoffs.tuples())}
            members, rows, faults = _validated(tree_id, _keyed(selected), _with_bodies(records, bodies))
            if underived is not None:
                from collections import ChainMap

                ties.update(faults)  # this statement selected flagged rows by the very root they claimed
                members = {**underived.roots.get(tree_id, {}), **members}
                rows = ChainMap(rows, underived.rows)
                faults = {**underived.faults, **faults}
            queued = {}
            for row in queue_rows:
                tid = str(row.get("task_id") or row.get("id") or "")
                if tid:
                    queued.setdefault(tid, row)
            # A queue record cannot replace a durable row, even when that row is
            # outside the selected tree. This addressed read preserves that rule.
            durable_queue = _keyed(capture(txn.conn, f"SELECT {_TREE_SQL} FROM tasks AS t WHERE t.task_id IN "
                                           "(SELECT value FROM json_each(?))", (json.dumps(list(queued)),), _TREE_ROW))
            queued.update({tid: rows.get(tid, row) for tid, row in durable_queue.items()})
            anchors = {tree_id, *members}
            while True:
                reach = capture(txn.conn,
                                "WITH RECURSIVE reach(id) AS (SELECT value FROM json_each(?) UNION "
                                "SELECT t.task_id FROM tasks AS t JOIN reach ON t.parent_task_id=reach.id) "
                                f"SELECT {_TREE_SQL} FROM tasks AS t "
                                "WHERE t.task_id IN (SELECT id FROM reach)", (json.dumps(sorted(anchors)),),
                                _TREE_ROW).rows()
                members.update({row["task_id"]: rows.get(row["task_id"], row) for row in reach})
                reached = {tree_id, *members}
                while True:
                    extra = {tid for tid, row in queued.items() if tid not in reached and (
                        str(row.get("root_task_id") or "") == tree_id or str(row.get("parent_task_id") or "") in reached)}
                    if not extra:
                        break
                    reached.update(extra)
                new = reached - anchors - members.keys()
                members.update({tid: row for tid, row in queued.items() if tid in reached and tid not in members})
                if not new:
                    unresolved = _tied(tree_id, members, rows, faults, ties)
                    if underived is not None:
                        unresolved = {tid: fact for tid, fact in unresolved.items() if fact["linked"]}
                    return TreeCensus(members, unresolved)
                anchors.update(reached)
    ties = {*map(str, linked), *(row[0] for row in handoffs.tuples())}
    members, rows, faults = _validated(tree_id, _keyed(selected), _with_bodies(records, bodies))
    return TreeCensus(members, _tied(tree_id, members, rows, faults, ties))


_COLLECTION_BATCH = 64  # bounds selection/materialization and one classification commit
DRIVE_RETENTION_BATCH = 64  # bounds directory-name selection and one classification commit


def drive_retention_facts(root: Any, task_ids: Iterable[str], *,
                          stop: Optional[Callable[[], bool]] = None, record: bool = True) -> Dict[str, Dict[str, Any]]:
    """Cheap facts for one bounded batch of drive names, never a scan of task history.

    A missing row/body or NULL projection stays a strict-read candidate. Legacy
    classification reads coherent bodies outside the selector transaction and
    commits only still-NULL write_seq matches, without changing bodies/signatures.
    An old body's REPLACE clears the nullable projection even after schema upgrade.
    ``record=False`` is the read-only reader (the free-space preview): the facts a
    legacy body yields fill the answer but no column, and a store behind the current
    schema answers nothing rather than upgrading (the next prune does both).
    """
    from ouroboros.retention import task_result_retention_at
    from ouroboros.task_results import load_task_result

    ids = [str(task_id) for task_id in task_ids]
    if not ids:
        return {}
    stopped = stop or (lambda: False)
    with open_store(root, write=False) as txn:
        schema = txn.meta("schema_version")
    if schema is not None and int(schema) < store.SCHEMA_VERSION:
        if not record:
            return {}
        from ouroboros.store_import import upgrade_current_schema

        upgrade_current_schema(root)
    with open_store(root, write=False) as txn:
        captured = capture(txn.conn, "SELECT t.task_id, t.root_task_id, t.status, t.delegation_role, t.drive_retention_at, "
                           "b.task_id IS NOT NULL AS body_present FROM tasks AS t "
                           "LEFT JOIN task_bodies AS b ON b.task_id=t.task_id "
                           f"WHERE t.task_id IN ({','.join('?' * len(ids))})", ids,
                           ("task_id", "root_task_id", "status", "delegation_role", "drive_retention_at", "body_present"))
    facts = {row["task_id"]: row for row in captured.rows(key=lambda row: row["task_id"])}
    classified = []
    for task_id, row in facts.items():
        if stopped():
            break
        if row["drive_retention_at"] is not None or not row["body_present"]:
            continue
        try:
            document, stamp = load_task_result(root, task_id, strict=True, signed=True)
            if document is None or stamp is None:
                continue
            value = task_result_retention_at(document)
            if value is None:
                continue
            # This coherent body's facts improve this pass's hint too. A racing
            # writer may still postpone a skip; actual candidates are read afresh.
            row.update(status=document["status"], delegation_role=document.get("delegation_role"),
                       drive_retention_at=value)
            classified.append((value, task_id, stamp[0]))
        except (store.StoreError, ValueError, TypeError, AttributeError):
            # Leave NULL: the pruner's strict read retains the original diagnostic.
            continue
    if record and classified and not stopped():
        with open_store(root, write=True) as txn:
            txn.conn.executemany(
                "UPDATE tasks SET drive_retention_at=? WHERE task_id=? AND write_seq=? "
                "AND drive_retention_at IS NULL", classified)
    return facts


def _collection_ids(root: Any, column: str, pending: Optional[int], after: str) -> List[str]:
    where = "IS NULL" if pending is None else "=1"
    with open_store(root, write=False) as txn:
        captured = capture(txn.conn, f"SELECT task_id FROM tasks WHERE {column} {where} AND task_id>? "
                           "ORDER BY task_id LIMIT ?", (after, _COLLECTION_BATCH), ("task_id",))
    return sorted(row[0] for row in captured.tuples())


def _classify_collection(root: Any, column: str, predicate: Callable[[dict], bool],
                        task_ids: List[str], stop: Callable[[], bool]) -> List[str]:
    """Decode each legacy body after its coherent read; batch still-NULL sequence CAS updates.
    Classification changes no body/write_seq. A racing body writer or handoff wins."""
    classified, candidates = [], []
    for task_id in task_ids:
        if stop():
            break
        try:
            with open_store(root, write=False) as txn:
                stamp = txn.row(task_id, "write_seq", column)
                body = txn.body_text(task_id) if stamp is not None and stamp[1] is None else None
            if body is None:
                if stamp is not None and stamp[1] == 1:
                    candidates.append(task_id)
                continue
            pending = int(predicate(json.loads(body)))
            classified.append((pending, task_id, stamp[0]))
            if pending:
                candidates.append(task_id)
        except (store.StoreError, ValueError, TypeError, AttributeError):
            candidates.append(task_id)  # unreadable stays unknown; the collector retains its diagnostics
    if classified and not stop():
        with open_store(root, write=True) as txn:
            txn.conn.executemany(f"UPDATE tasks SET {column}=? WHERE task_id=? AND write_seq=? "
                                 f"AND {column} IS NULL", classified)
    return candidates


def _collection_candidates(root: Any, column: str, predicate: Callable[[dict], bool],
                           stop: Optional[Callable[[], bool]],
                           on_unavailable: Optional[Callable[[store.StoreError], None]] = None) -> Iterable[str]:
    """Known work first, then bounded legacy classification through the existing maintenance owner.
    Column/predicate belong to the two callers below. No transaction spans a yield;
    every candidate's authority is re-read by its collector. A store error that ends the scan
    stays soft, but a caller can observe it to distinguish an interrupted scan from exhaustion."""
    stopped = stop or (lambda: False)
    try:
        with open_store(root, write=False) as txn:
            schema = txn.meta("schema_version")
        if schema is not None and int(schema) < store.SCHEMA_VERSION:
            from ouroboros.store_import import upgrade_current_schema
            upgrade_current_schema(root)
        for pending in (1, None):
            after = ""
            while not stopped():
                identities = _collection_ids(root, column, pending, after)
                if not identities:
                    break
                after = identities[-1]
                yield from identities if pending == 1 else _classify_collection(root, column, predicate, identities, stopped)
    except store.StoreError as exc:
        if on_unavailable is not None:
            on_unavailable(exc)


def reclassify_review_collection(root: Any, task_id: str) -> bool:
    """Write back a ``review_collection_pending`` 1 the current predicate no longer selects (a row an older
    body flagged for its acceptance collection, which nothing rewrites now). Changes no body or write_seq;
    a racing body writer wins. A closed row's clear is its terminal write (``obligations.terminal_written``),
    in the same transaction: the row became packable, and a census that already passed it (a recorded
    position, a whole census's saved place) looks again only at the rows written since. True when the
    column was cleared."""
    from ouroboros.obligations import review_collection_pending, terminal_written

    with open_store(root, write=False) as txn:
        stamp = txn.row(str(task_id), "write_seq", "review_collection_pending")
        body = txn.body_text(str(task_id)) if stamp is not None and stamp[1] == 1 else None
    if body is None or review_collection_pending(json.loads(body)):
        return False
    with open_store(root, write=True) as txn:
        if txn.conn.execute("UPDATE tasks SET review_collection_pending=0 WHERE task_id=? AND write_seq=? "
                            "AND review_collection_pending=1", (str(task_id), stamp[0])).rowcount != 1:
            return False
        terminal_written(txn, str(task_id), txn.row(str(task_id), "status"))
        return True


def review_collection_candidates(root: Any, *, stop: Optional[Callable[[], bool]] = None) -> Iterable[str]:
    """Tasks holding an open review operation pointer (``obligations.review_collection_pending``);
    unrelated plans stay out."""
    from ouroboros.obligations import review_collection_pending

    yield from _collection_candidates(root, "review_collection_pending", review_collection_pending, stop)


def plan_collection_candidates(root: Any, *, stop: Optional[Callable[[], bool]] = None,
                               on_unavailable: Optional[Callable[[store.StoreError], None]] = None) -> Iterable[str]:
    """Possible pending plan seats; an optional observer gets the store error that ended a scan."""
    from ouroboros.plan_record import PLAN_RECORD_KEY, collection_pending

    yield from _collection_candidates(root, "plan_collection_pending",
                                     lambda row: collection_pending(row.get(PLAN_RECORD_KEY)), stop, on_unavailable)


def inventory(root: Any) -> List[Dict[str, Any]]:
    """Every task's paging identity, newest write first: ``name`` (the task id), ``write_seq``
    (changes with every write, the role the file size and mtime played) and ``updated_at``."""
    with open_store(root, write=False) as txn:  # ordered: the scan reads the ``tasks_updated`` index, not the table
        captured = capture(txn.conn, "SELECT task_id, write_seq, updated_at FROM tasks ORDER BY updated_at DESC, "
                           "task_id DESC", (), ("task_id", "write_seq", "updated_at"))
    return [{"name": record["task_id"], "write_seq": int(record["write_seq"] or 0),
             "updated_at": str(record["updated_at"] or "")}
            for record in captured.rows(key=_newest("updated_at"), reverse=True)]
