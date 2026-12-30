"""SQL schema and row codecs for task placement and its lineage.

The store installs the schema. Binding reads and writes supply the transaction and
choose the rows and whether to join retained words. Decode captured rows outside
a read transaction. During a write the old row decides the edit inside it.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from typing import Any, Dict, List, Optional, Tuple

from ouroboros.project_facts import sanitize_project_id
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


def room_address(value: Any) -> int:
    """A room address as a binding names it: an exact positive integer SQLite holds losslessly, else 0 (never
    coerced: a JSON ``true`` is no chat 1, a value beyond signed 64 bits no room)."""
    return value if type(value) is int and 0 < value < 2 ** 63 else 0


def binding_address(row: Any) -> tuple[str, int]:
    """The exact Project id and its chat. An id can prove a move even when the address is damaged (0)."""
    pid = row.get("project_id") if isinstance(row, dict) else None
    if not isinstance(pid, str) or not pid or sanitize_project_id(pid) != pid:
        return "", 0
    return pid, room_address(row.get("project_chat_id"))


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


class _Rows:
    """The rows one read captured in ONE aggregate step (``store_capture``), each with its copy joined when asked;
    decoded only after the transaction ended. No table: no rows."""

    __slots__ = ("captured", "texts", "revision")

    def __init__(self, txn: Any, where: str = "", params: Tuple[Any, ...] = (), *, texts: bool = False) -> None:
        from ouroboros.store_capture import capture

        self.texts, self.captured, self.revision = texts, None, None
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


# One capture (``store_capture``). ``chat_id`` is the column its writer derived (``store_hot_facts.admitted_chat``);
# only a row an older writer left underived, and every row of a store before that column, reads its body for it:
# text or, from a JSON real, its integer part (what ``int()`` gave). A derived row's body is never read
# (a legacy metadata role is message dating's own read: ``room_messages.classified``).
_BODY_CHAT = ("(SELECT CASE json_type(b.body, '$.chat_id') WHEN 'real' THEN CAST(json_extract(b.body, '$.chat_id') "
              "AS INTEGER) ELSE '' || json_extract(b.body, '$.chat_id') END FROM task_bodies b WHERE b.task_id = t.task_id)")
_LINEAGE_SELECT = ("SELECT t.task_id, t.parent_task_id, t.root_task_id, t.delegation_role, {chat} AS chat_id, t.status "
                   "FROM tasks t WHERE t.task_id IN (SELECT value FROM json_each(?))")


def capture_lineage(txn: Any, task_ids: Any):
    """Copy the addressing columns of one generation. Decode them after the transaction closes."""
    from ouroboros.store_capture import capture
    from ouroboros.store_hot_facts import CHAT_VERSION

    typed = int(txn.meta("schema_version") or 1) >= CHAT_VERSION
    chat = f"CASE WHEN t.chat_id IS NULL THEN {_BODY_CHAT} ELSE t.chat_id END" if typed else _BODY_CHAT
    return capture(txn.conn, _LINEAGE_SELECT.format(chat=chat), (json.dumps(sorted(task_ids)),),
                   ("task_id", "parent_task_id", "root_task_id", "delegation_role", "chat_id", "status"))


def lineage_facts(record: tuple) -> tuple[str, dict, bool]:
    """A task id, the links and address it supplied, and whether it passed the request stage."""
    tid, parent, root, role, address, status = record
    try:
        chat = int(address) if address not in (None, "") else None
    except (TypeError, ValueError):
        chat = None
    facts = {"parent_task_id": str(parent or ""), "root_task_id": str(root or ""),
             "delegation_role": str(role or ""), "chat_id": chat}
    return str(tid), facts, bool(status) and status != "requested"
