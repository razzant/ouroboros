"""SQL schema and row codecs for task placement and its lineage.

The store installs the schema. Binding reads and writes supply the transaction and
choose the rows and whether to join retained words. Decode captured rows outside
a read transaction except for the links needed to select the next generation.
During a write the old row decides the edit inside it.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ouroboros import store_binding_index as _index
from ouroboros.binding_keys import binding_address as binding_address, room_address as room_address
from ouroboros.utils import machine_json

TABLE, TEXTS = "task_bindings", "binding_texts"
VERSION = 15  # the store schema version that holds the tables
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


class InvalidBinding(ValueError):
    """The store answered for this key, but its binding or admitted address cannot prove a placement.
    A checked Project id narrows the gap to the room another task would have to prove."""

    def __init__(self, message: str, *, project_id: str | None = None) -> None:
        super().__init__(message)
        self.project_id = project_id


def keyed_address(row: Any, task_id: str | None) -> tuple[str, int]:
    """For current placement a legacy row may omit its copy of the normalized table key.
    A contradiction invalidates both Project and chat. Indexed history passes None."""
    if task_id is not None and isinstance(row, dict) and row.get("task_id", task_id) != task_id:
        return "", 0
    return binding_address(row)


def checked_binding(row: Any, task_id: str | None = None) -> dict:
    """A held value, even a legacy null, must name an exact Project id for the given key."""
    if not keyed_address(row, task_id)[0]:
        raise InvalidBinding("Project binding is unavailable")
    return row


def binding_in(rows: dict, key: str, *, strict: bool, indexed: bool = False) -> dict | None:
    """One normalized key in a held map. Indexed history places rows by the table key alone."""
    if not key or key not in rows:
        return None
    row = rows[key]
    if strict:
        checked_binding(row, None if indexed else key)
    return dict(row) if isinstance(row, dict) else None


def binding_chat(row: Any, strict: bool = False) -> int:
    """Strict readers pass a key-checked binding. Its Project may be known even when its address fails."""
    chat = room_address(row.get("project_chat_id")) if isinstance(row, dict) else 0
    if strict and row is not None and not chat:
        raise InvalidBinding("Project binding is unavailable", project_id=binding_address(row)[0] or None)
    return chat


def _columns(value: Any, digest: Optional[str]) -> Tuple[Any, ...]:
    """The projections: the room only when it is a room address (any other legacy value stays in ``facts`` alone,
    never failing the write), and the copy's digest."""
    return (room_address(value.get("project_chat_id") if isinstance(value, dict) else None) or None, digest)


def _put(txn: Any, tid: str, value: Any, seq: int, found: bool, *, facts_only: bool = False) -> int:
    """Write one row at ``seq``: its copy once by digest, then in place (the insertion ordinal stays) or new.
    ``facts_only`` leaves a held row's projections as stored, even when its copy cannot be read.
    Returns the number of copies inserted (0 or 1)."""
    facts, text, digest = _split(value)
    indexed = _index.prepare_write(txn)
    added = 0
    if text is not None and not facts_only:
        added = txn.conn.execute(f"INSERT OR IGNORE INTO {TEXTS} (digest, text) VALUES (?, ?)",
                                 (digest, _stored(text))).rowcount
    if found and facts_only:
        txn.conn.execute(f"UPDATE {TABLE} SET seq=?, facts=? WHERE task_id=?", (seq, facts, tid))
    elif found:
        txn.conn.execute(f"UPDATE {TABLE} SET seq=?, {', '.join(f'{name}=?' for name in _COLUMNS)}, facts=? "
                         "WHERE task_id=?", (seq, *_columns(value, digest), facts, tid))
    else:
        txn.conn.execute(f"INSERT INTO {TABLE} (task_id, first_seq, seq, {', '.join(_COLUMNS)}, facts) "
                         f"VALUES ({', '.join('?' * (4 + len(_COLUMNS)))})", (tid, seq, seq, *_columns(value, digest), facts))
    if indexed:
        _index.wrote(txn, tid, facts)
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


class _TaskCapture:
    """Capture a set of exact task keys now. Only the caller decides when to decode.

    Keep one statement even for ordinary pages larger than SQLite's parameter limit.
    Bind a set with embedded NULs directly so its meaning cannot depend on the JSON1 version.
    """

    def __init__(self, conn, sql, task_ids, columns, **fields):
        from ouroboros.store_capture import capture, value_queries

        self.pages = [capture(conn, sql.format(ids=query, **fields), params, columns)
                      for query, params in value_queries(dict.fromkeys(task_ids))]

    def tuples(self) -> List[tuple]:
        return [row for page in self.pages for row in page.tuples()]

    def has_rows(self) -> bool:
        """Only the empty aggregate proves a miss. Leave the captured facts encoded."""
        return any(page.text != "[]" for page in self.pages)


class _Rows:
    """One aggregate step per batch (``store_capture``), with retained copies only when asked.
    Restore insertion order across batches after closing the read. No table: no rows."""

    __slots__ = ("captured", "texts", "revision")

    def __init__(self, txn: Any, where: str = "", params: Tuple[Any, ...] = (), *, texts: bool = False,
                 task_ids: Iterable[str] | None = None) -> None:
        from ouroboros.store_capture import capture

        self.texts, self.captured, self.revision = texts, None, None
        if _present(txn):
            # After ANALYZE of a tiny table even a short IN list can scan the grown table.
            # Schema 15 onward has one implicit index, the task_id primary key.
            source = f" FROM {TABLE} b"
            if task_ids is not None:
                source += f" INDEXED BY sqlite_autoindex_{TABLE}_1"
            joined = (", typeof(t.text) AS kind, CASE WHEN typeof(t.text)='blob' THEN hex(t.text) ELSE t.text END AS value"
                      f"{source} LEFT JOIN {TEXTS} t ON unlikely(t.digest=b.text_digest)") if texts else source
            sql = ("SELECT b.task_id AS task_id, b.first_seq AS first_seq, b.seq AS seq, b.facts AS facts, "
                   "b.text_digest AS text_digest" + joined + (f" {where}" if where else ""))
            columns = (*_SLIM, "text_digest", *(("kind", "value") if texts else ()))
            if task_ids is None:
                self.captured = capture(txn.conn, sql, params, columns)
            else:
                sql += (" AND" if where else " WHERE") + " b.task_id IN ({ids})"
                self.captured = _TaskCapture(txn.conn, sql, task_ids, columns)

    def tuples(self) -> List[tuple]:
        return [] if self.captured is None else sorted(self.captured.tuples(), key=lambda record: record[1])

    def slim(self, *, isolate_errors: bool = False) -> Dict[str, Any]:
        """Raise on unreadable JSON. Isolated walks keep the key with None so only its lookup fails."""
        rows = {}
        for tid, _, _, facts, _ in self.tuples():
            try:
                rows[tid] = _index.decode_facts(facts)
            except _index.UnreadableBinding:
                if not isolate_errors:
                    raise
                rows[tid] = None
        return rows

    def full(self) -> List[Tuple[str, Any, bool]]:
        """``(task id, row, intact)`` in insertion order; a row whose copy is missing or damaged is not intact."""
        out = []
        for record in self.tuples():
            task_id, value, digest = str(record[0]), _index.decode_facts(record[3]), record[4]
            try:
                text = _decoded(record[5], record[6]) if digest and record[5] in ("text", "blob") else None
            except ValueError:  # bytes no surrogatepass decoding gives back: this row's copy, not the read, is damaged
                text = None
            intact = not digest or (text is not None and text_digest(text) == digest)
            out.append((task_id, _joined(value, text) if digest and intact else value, intact))
        return out


# Only an underived chat reads its body. Apply store_hot_facts.own_document's shape
# checks here and compare the id in Python. Multi-path extraction preserves JSON types
# and embedded NULs. Hex keeps a damaged string out of the aggregate's UTF-8.
# Since SQLite 3.42 the reader also accepts machine_json's NaN and Infinity.
_READABLE = "json_error_position(b.body)=0" if sqlite3.sqlite_version_info >= (3, 42) else "json_valid(b.body)"
_LINEAGE_SELECT = """
    SELECT t.task_id, t.parent_task_id, t.root_task_id, t.delegation_role, t.status, {chat} AS chat_id,
        CASE WHEN {chat} IS NULL THEN (
            SELECT CASE WHEN typeof(b.body)='text' AND {readable} THEN
                CASE WHEN json_type(b.body)='object'
                    AND coalesce(json_type(b.body, '$.status'), '') NOT IN ('array', 'object')
                    THEN hex(json_extract(b.body, '$.task_id', '$.chat_id')) END END
            FROM task_bodies b WHERE unlikely(b.task_id=t.task_id)
        ) END AS body_chat
    FROM ({ids}) k CROSS JOIN tasks t ON unlikely(t.task_id=k.value)"""


# Seek both edges from each reached id. OR and even rowid IN can walk every task under stale
# statistics. Before SQLite 3.34 a recursive CTE allows only one recursive term: give it both
# edges in turn, disabling the other seek with NULL so the fan-outs never multiply.
_SINGLE_TERM = """
    UNION SELECT coalesce(p.task_id, r.task_id) AS id FROM reach
    CROSS JOIN (SELECT 0 AS via_root UNION ALL SELECT 1) AS arm
    LEFT JOIN tasks p INDEXED BY tasks_parent ON p.parent_task_id = CASE WHEN NOT arm.via_root THEN reach.id END
    LEFT JOIN tasks r INDEXED BY tasks_root ON r.root_task_id = CASE WHEN arm.via_root THEN reach.id END
    WHERE coalesce(p.task_id, r.task_id) IS NOT NULL
) SELECT id FROM reach"""
_REACH_TAIL = _SINGLE_TERM if sqlite3.sqlite_version_info < (3, 34) else """
    UNION SELECT task_id FROM reach CROSS JOIN tasks INDEXED BY tasks_parent
        WHERE parent_task_id=reach.id AND task_id IS NOT NULL
    UNION SELECT task_id FROM reach CROSS JOIN tasks INDEXED BY tasks_root
        WHERE root_task_id=reach.id AND task_id IS NOT NULL
) SELECT id FROM reach"""


def descendant_queries(tasks: Iterable[str]) -> list[tuple[str, tuple[Any, ...]]]:
    """Prepare exact seeds before opening the task store."""
    from ouroboros.store_capture import value_queries

    return [("WITH RECURSIVE reach(id) AS (" + seed + _REACH_TAIL, params)
            for seed, params in value_queries(sorted(set(tasks)))]


def capture_lineage(txn: Any, task_ids: Iterable[str]) -> _TaskCapture:
    """Copy the addressing columns of one generation."""
    from ouroboros.store_hot_facts import CHAT_VERSION

    chat = "t.chat_id" if int(txn.meta("schema_version") or 1) >= CHAT_VERSION else "NULL"
    columns = ("task_id", "parent_task_id", "root_task_id", "delegation_role", "status", "chat_id", "body_chat")
    return _TaskCapture(txn.conn, _LINEAGE_SELECT, task_ids, columns, chat=chat, readable=_READABLE)


def lineage_facts(record: tuple) -> tuple[str, dict, bool]:
    """A task id, the links and address it supplied, and whether it passed the request stage."""
    tid, parent, root, role, status, address, body_chat = record
    if address is None and body_chat is not None:
        from ouroboros.store_hot_facts import admitted_chat

        try:
            body_id, value = json.loads(bytes.fromhex(body_chat).decode("utf-8"))
            if str(body_id or "") == tid:
                address = admitted_chat(value)  # "" for a known absence, including a missing or null chat
        except (ValueError, RecursionError):
            pass  # This row keeps its typed links but cannot supply a chat.
    try:
        chat = int(address) if address not in (None, "") else None
    except (TypeError, ValueError):
        chat = None
    facts = {"parent_task_id": str(parent or ""), "root_task_id": str(root or ""),
             "delegation_role": str(role or ""), "chat_id": chat}
    if address is None:
        facts["chat_unavailable"] = True
    return str(tid), facts, bool(status) and status != "requested"


class ParentPaths:
    """Prepare each room walk up to its nearest binding in one read.

    Walks share exact links, but only a completed walk can use its own admitted
    chat. A link on another path alone says nothing about this start's root hint.
    """

    def __init__(self, pinned, starts):
        self.pinned = pinned
        self.direct: dict[str, _Rows | None] = {}
        # These placements survive even if the task store cannot open.
        self.ready = {tid for tid in starts if tid in pinned} if pinned is not None else set()
        self.links = dict.fromkeys(self.ready)

    def _bound(self, tid, select) -> bool | None:
        """A held key stops the walk even on a damaged value. None means the read failed."""
        if not (key := tid.strip()):
            return False
        if self.pinned is not None:
            return key in self.pinned
        if key not in self.direct:
            self.direct[key] = select((key,))
        rows = self.direct[key]
        if rows is None:
            return None
        return rows.captured is not None and rows.captured.has_rows()

    def walk(self, txn, start, select):
        """Follow exact parent links. Only an unbound chain needs the start's root hint."""
        tid, seen = start, set()
        while tid and tid not in seen:
            seen.add(tid)
            held = self._bound(tid, select)
            if held is None:
                return
            if held:
                self.links[tid] = None  # Prepared for binding lookup only.
                break
            if tid not in self.links:
                self.links[tid] = None
                self.links.update(lineage_in(txn, (tid,), False))
            if (row := self.links[tid]) is None:
                return  # An earlier walk could not read this link.
            tid = row.get("parent_task_id")
        else:
            root = self.links[start].get("root_task_id")
            if root and root not in seen and self._bound(root, select) is None:
                return
        self.ready.add(start)

    def finish(self):
        """Add binding-only keys after all walks so a hint cannot hide another walk's links."""
        for tid in self.ready:
            if root := (self.links[tid] or {}).get("root_task_id"):
                self.links.setdefault(root, None)
        if self.pinned is not None:
            return self.pinned
        bindings = {}
        for rows in self.direct.values():
            if rows is not None:
                bindings.update(rows.slim(isolate_errors=True))
        return bindings


def lineage_in(txn: Any, task_ids: Iterable[str], follow_links: bool = True) -> dict[str, dict]:
    """Named tasks, including {} for each missing task. By default visit parents and roots too.

    Follow exact stored links once, even through a cycle. Only binding keys lose leading
    and trailing whitespace. Decode these small columns in the transaction to choose
    the next generation. ParentPaths chooses each generation itself.
    """
    facts = {}
    wanted = set(task_ids)
    while wanted:
        facts.update((tid, {}) for tid in wanted)
        links = set()
        for record in capture_lineage(txn, wanted).tuples():
            tid, row, _ = lineage_facts(record)
            facts[tid] = row
            if follow_links:
                links.update((row["parent_task_id"], row["root_task_id"]))
        wanted = {tid for tid in links if tid and tid not in facts}
    return facts
