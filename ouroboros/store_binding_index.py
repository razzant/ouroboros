"""Rebuildable reverse keys for the slim facts of task_bindings.

Older writers know only task_bindings. Its triggers mark changed task ids
in meta, a table every such writer already needs. They never name the optional
table, so losing that table cannot break an old bind. A current writer clears
its own mark with the keys in the same transaction. A reader checks the marked
ids directly. One old edit therefore costs one lookup even after many new ones.

The maintenance child walks the original rows by descending (seq, task_id).
Writers advance seq on every insert or edit, so new rows cannot enlarge the
unclassified range. An edit that leaves it is indexed or marked in the same
transaction. The sequence index is non-unique, so task_id breaks ties at a
page boundary. Readers combine the remaining range, marked ids and indexed
hits in one snapshot and restore insertion order by first_seq.
"""
from __future__ import annotations

import json
import sys
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Literal, NamedTuple

from ouroboros.binding_keys import binding_address, lens_chat, projectable_ref, room_address, source_ref_identity
from ouroboros.store_capture import Captured, capture
from ouroboros.store_connections import StoreBusy, StoreError


def point(epoch: str, seq: int) -> list:
    """A revision as its witnesses hold it: ``[epoch, seq]``; no binding yet is one point whatever the store (a
    store created meanwhile mints its epoch without changing what the bindings say)."""
    return [epoch, seq] if seq else ["", 0]


class BindingStamp(NamedTuple):
    root: str
    file: tuple | None
    epoch: str
    seq: int

    @classmethod
    def observed(cls, txn, root, state, identity):
        """The public revision (``point``) and its file: the open connection's inode on POSIX. Windows and a stand-in
        reader name none, so only there ``identity(root)`` stats it; on Windows the open handle prevents a rename."""
        inode = getattr(txn.conn, "_store_key", None)
        # The empty reader may still be open when a writer creates the file at this root.
        if inode is None and not state["epoch"] and txn.conn.execute("PRAGMA database_list").fetchone()[2] == "":
            return cls(str(root), None, "", 0)
        file = inode[::-1] if inode is not None else identity(root)
        if file is None and state["epoch"]:
            raise StoreBusy("Task bindings file identity unavailable", reason="uninspectable")
        return cls(str(root), file, *point(state["epoch"], state["seq"]))


@dataclass(frozen=True)
class BindingRequest:
    task_ids: frozenset[str]
    source_keys: frozenset[tuple]
    project_chats: frozenset[int]
    project_ids: frozenset[str]
    placement_chats: frozenset[int]
    activity: bool = False

    @property
    def reverse(self) -> bool:
        return bool(self.project_ids or self.project_chats or self.source_keys or self.placement_chats
                    or self.activity)  # completeness even for an empty page

    @classmethod
    def of(cls, task_ids=(), source_keys=(), project_chats=(), project_ids=(), placement_chats=(),
           *, activity=False):
        """Own the caller's iterables. Both stored and requested lens numbers use Python int()."""
        return cls(
            frozenset(t for t in task_ids if isinstance(t, str)),
            frozenset(tuple(k) for k in source_keys if isinstance(k, (list, tuple)) and len(k) in (4, 5)
                      and type(k[0]) is int and all(isinstance(part, str) for part in k[1:])),
            frozenset(number for c in project_chats if (number := lens_chat(c)) is not None),
            frozenset(p for p in project_ids if isinstance(p, str)),
            frozenset(c for c in placement_chats if room_address(c)),
            activity,
        )

    def matches(self, tid: str, row: Any) -> bool:
        if tid in self.task_ids:
            return True
        if not isinstance(row, dict):
            return False
        if self.project_ids and _project(row) in self.project_ids:
            return True
        if self.project_chats and lens_chat(row.get("project_chat_id")) in self.project_chats:
            return True
        return bool(self.source_keys and _source(row) in self.source_keys)


@dataclass(frozen=True)
class BindingRows:
    """Iterate the matches without offering a whole map's get() or implicit negative membership."""
    _matches: dict[str, Any]
    _requested: frozenset[str]

    def __iter__(self):
        return iter(self._matches)

    def __len__(self) -> int:
        return len(self._matches)

    def __contains__(self, task_id: str) -> bool:
        if task_id in self._matches:
            return True
        if task_id not in self._requested:
            raise KeyError("task outside the requested binding ids")
        return False

    def __getitem__(self, task_id: str) -> Any:
        return self._matches[task_id]

    def items(self):
        return self._matches.items()

    def values(self):
        return self._matches.values()


@dataclass(frozen=True)
class BindingSelection:
    """Ordered matches for an explicit union. Only requested task ids prove absence by id."""
    requested: BindingRequest
    stamp: BindingStamp
    _matches: dict[str, Any]
    placed_chats: frozenset[int]

    @property
    def rows(self) -> BindingRows:
        return BindingRows(self._matches, self.requested.task_ids)

    def task(self, task_id: str) -> tuple[bool, Any]:
        """Keep a held legacy null distinct from an unbound task."""
        if task_id not in self.requested.task_ids:
            raise KeyError("task outside the requested binding ids")
        return task_id in self._matches, self._matches.get(task_id)


def _source(row: dict) -> tuple | None:
    ref = projectable_ref(row)
    return source_ref_identity(ref) if ref is not None else None


def _project(row: dict) -> str:
    return str(row.get("project_id") or "")


def _key(value: Any) -> str | None:
    # ASCII JSON preserves large integers, tuple arity, NUL and escaped name bytes.
    # In particular, a five-part physical key never competes with its four-part prefix.
    return None if value is None else json.dumps(value, ensure_ascii=True, separators=(",", ":"))


class UnreadableBinding(StoreError):
    """A damaged JSON document, distinct from a valid non-object legacy value."""


def decode_facts(raw: str) -> Any:
    try:
        return json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise UnreadableBinding("Unreadable task binding facts") from exc


_BROKEN_JSON = 1
_UNKNOWN_PROJECT = 2


def _keys(tid: str, raw: str) -> tuple:
    try:
        row = decode_facts(raw)
    except UnreadableBinding:
        # Settle this input once. Any rewrite invalidates the failure with the other keys.
        return tid, None, None, None, None, _BROKEN_JSON
    if not isinstance(row, dict):
        return tid, None, None, None, None, _UNKNOWN_PROJECT
    pid, chat = binding_address(row)
    return (tid, _key(_source(row)), _key(lens_chat(row.get("project_chat_id"))),
            _key(_project(row)), chat or None, None if pid else _UNKNOWN_PROJECT)


_TABLE = "task_binding_keys"
_PROGRESS = "binding_keys_v1"
_PREFIX = "binding_dirty:"
_DIRTY = f"m.key >= '{_PREFIX}' AND m.key < 'binding_dirty;'"
_CLEAN = f"NOT EXISTS (SELECT 1 FROM meta WHERE key='{_PREFIX}' || k.task_id)"
# SQLite substr on TEXT stops at NUL. Slice the bytes of the fixed prefix only.
_TASK = f"CAST(substr(CAST(m.key AS BLOB), length(CAST('{_PREFIX}' AS BLOB))+1) AS TEXT)"
_COLUMNS = ("source", "lens", "placement", "unreadable")
_SCHEMA = {
    _TABLE: f"CREATE TABLE {_TABLE} (task_id TEXT PRIMARY KEY, source TEXT, lens TEXT, project TEXT,"
            " placement INTEGER, unreadable INTEGER) WITHOUT ROWID",
    # Seek past every coerced spelling of the requested id when only an exact string can prove activity.
    f"{_TABLE}_project": f"CREATE INDEX {_TABLE}_project ON {_TABLE}(project, unreadable) WHERE project IS NOT NULL",
    **{f"{_TABLE}_{col}": f"CREATE INDEX {_TABLE}_{col} ON {_TABLE}({col}) WHERE {col} IS NOT NULL"
       for col in _COLUMNS},
}
_TRIGGERS = {}
for _op, _sides in (("INSERT", ("NEW",)), ("UPDATE", ("OLD", "NEW")), ("DELETE", ("OLD",))):
    _name = f"{_TABLE}_{_op.lower()}"
    _values = ",".join(f"('{_PREFIX}' || {side}.task_id, '1')" for side in _sides)
    _TRIGGERS[_name] = (f"CREATE TRIGGER {_name} AFTER {_op} ON task_bindings BEGIN "
                        f"INSERT INTO meta(key, value) VALUES {_values} ON CONFLICT(key) DO NOTHING; END")
_SCHEMA.update(_TRIGGERS)
_SLOTS = ",".join("?" * len(_SCHEMA))
_OBJECTS = f"SELECT 1 FROM sqlite_master WHERE name IN ({_SLOTS}) LIMIT 1"
_INSTALLED = f"SELECT count(*) FROM sqlite_master WHERE name IN ({_SLOTS}) AND sql IN ({_SLOTS})"
_WRITE = f"INSERT OR REPLACE INTO {_TABLE}(task_id, source, lens, project, placement, unreadable) VALUES (?,?,?,?,?,?)"
_CLEAR = f"DELETE FROM meta WHERE key='{_PREFIX}' || ?"
_PAGE = 128
_HISTORY = " FROM task_bindings b INDEXED BY task_bindings_seq"
_REMAINING = _HISTORY + " WHERE (b.seq, b.task_id) <= (?, ?)"
_DESC = " ORDER BY b.seq DESC, b.task_id DESC"


class Progress(NamedTuple):
    """The next page starts at ``before``, inclusive. Dirty ids are read separately throughout."""
    state: Literal["missing", "building", "ready"]
    before: tuple[int, str] | None = None


def _receipt(epoch: str, before: tuple[int, str] | None) -> dict:
    # All runtimes replace the same receipt. Returning to an earlier one must see the last rebuild.
    # Version the key rules and cursor together. Legacy int()/str() also depend on Python.
    digits = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else None
    return {"bindings_epoch": epoch, "rules": [4, unicodedata.unidata_version, digits], "before": before}


def progress(txn, epoch: str) -> Progress:
    """Readiness requires the objects as well as their receipt, including every old-writer trigger."""
    try:
        value = txn.meta(_PROGRESS)
    except (ValueError, RecursionError):
        return Progress("missing")  # the receipt is as disposable as the keys
    if not epoch or not isinstance(value, dict) or value != _receipt(epoch, value.get("before")):
        return Progress("missing")
    if txn.conn.execute(_INSTALLED, (*_SCHEMA, *_SCHEMA.values())).fetchone()[0] != len(_SCHEMA):
        return Progress("missing")
    before = value["before"]
    if before is None:
        return Progress("ready")
    if (isinstance(before, list) and len(before) == 2 and type(before[0]) is int
            and isinstance(before[1], str)):
        return Progress("building", tuple(before))
    return Progress("missing")


def _install(txn, epoch: str) -> None:
    """Publish the empty indexes with the upper bound of the pre-existing rows."""
    for statement in _SCHEMA.values():
        txn.conn.execute(statement)
    last = txn.conn.execute("SELECT b.seq, b.task_id" + _HISTORY + _DESC + " LIMIT 1").fetchone()
    txn.set_meta(_PROGRESS, _receipt(epoch, tuple(last) if last else None))


def prepare_write(txn) -> bool:
    """Install once on a fresh write. Repair of partially missing objects belongs to maintenance."""
    if not hasattr(txn, "_binding_keys"):
        epoch = txn.meta("bindings_epoch")
        ready = progress(txn, epoch).state != "missing"
        if epoch and not ready and not txn.conn.execute(_OBJECTS, tuple(_SCHEMA)).fetchone():
            _install(txn, epoch)
            ready = True
        txn._binding_keys = ready
    return txn._binding_keys


def wrote(txn, tid: str, raw: str) -> None:
    """Publish keys of the facts as stored, including any JSON coercion of legacy values."""
    txn.conn.execute(_WRITE, _keys(tid, raw))
    txn.conn.execute(_CLEAR, (tid,))


def _probe(column: str, *, exists: bool) -> str:
    # The requested keys drive the seeks, including after ANALYZE of a very skewed store.
    match = f"{_TABLE} k INDEXED BY {_TABLE}_{column}"
    if not exists:
        return f"SELECT k.task_id AS tid FROM json_each(?) w CROSS JOIN {match} WHERE k.{column}=w.value"
    # A pending id can have an obsolete posting. Check its original separately.
    exact = " AND k.unreadable IS NULL" if column == "project" else ""
    return (f"SELECT 1 AS hit, w.value AS id, NULL AS ordinal, NULL AS facts FROM json_each(?) w WHERE EXISTS("
            f"SELECT 1 FROM {match} CROSS JOIN task_bindings b ON b.task_id=k.task_id WHERE k.{column}=w.value "
            f"AND {_CLEAN}{exact})")


def _flagged(txn, flag: int) -> bool:
    return bool(txn.conn.execute(
        f"SELECT 1 FROM {_TABLE} k INDEXED BY {_TABLE}_unreadable WHERE k.unreadable=? AND {_CLEAN} LIMIT 1", (flag,)
    ).fetchone())


def damaged(txn) -> bool:
    """An unreadable original could belong to any reverse key. A direct PK lookup has narrower scope."""
    return _flagged(txn, _BROKEN_JSON)


_RESULT = ("hit", "id", "ordinal", "facts")
_ROWS = "SELECT 0 AS hit, b.task_id AS id, b.first_seq AS ordinal, b.facts AS facts"


def task_batches(task_ids: Iterable[str]) -> Iterable[tuple[str, ...]]:
    """Bind exact keys directly. Older JSON1 truncates strings at NUL. Stay below SQLite's
    old 999-parameter limit even when the first batch also carries the reverse probes."""
    ids = tuple(task_ids)
    for start in range(0, max(1, len(ids)), 500):  # run the reverse probes even without direct keys
        yield ids[start:start + 500]


def _read(conn, request: BindingRequest, current: Progress) -> Iterable[Captured]:
    """Keep the unclassified range out of the union. _items deduplicates overlaps after the read."""
    if request.reverse and current.state == "missing":
        # Before first installation or after loss, every original is unclassified.
        yield capture(conn, _ROWS + " FROM task_bindings b", (), _RESULT)
        return
    branches, params = [], []
    hits = ""
    if request.reverse:
        branches.append(f"SELECT {_TASK} AS tid FROM meta m WHERE {_DIRTY}")
        if current.before is not None:
            yield capture(conn, _ROWS + _REMAINING, current.before, _RESULT)
        for column, values in (("source", request.source_keys), ("lens", request.project_chats),
                               ("project", () if request.activity else request.project_ids)):
            if values:
                branches.append(_probe(column, exists=False))
                params.append(json.dumps([_key(v) for v in values]))
        if request.activity or request.placement_chats:
            hits = " UNION ALL " + _probe("project" if request.activity else "placement", exists=True)
            args = [_key(v) for v in request.project_ids] if request.activity else list(request.placement_chats)
            params.append(json.dumps(args))
    for batch in task_batches(request.task_ids):
        if batch:
            branches.insert(0, "SELECT column1 AS tid FROM (VALUES " + ",".join(["(?)"] * len(batch)) + ")")
        if branches:
            sql = (_ROWS + " FROM (" + " UNION ".join(branches) + ") w "
                   "CROSS JOIN task_bindings b ON unlikely(b.task_id=w.tid)" + hits)
            yield capture(conn, sql, (*batch, *params), _RESULT)
        branches, params, hits = [], [], ""


@dataclass(frozen=True)
class BindingCapture:
    requested: BindingRequest
    stamp: BindingStamp
    pages: tuple[Captured, ...] = ()
    pinned: dict | None = None
    unknown_project: bool = False

    def _items(self, hits: set):
        if self.pinned is not None:
            if not self.requested.reverse and len(self.requested.task_ids) <= 1:
                for tid in self.requested.task_ids:
                    if tid in self.pinned:
                        yield tid, self.pinned[tid]
            else:
                yield from self.pinned.items()  # multiple matches need the map's insertion order
            return
        rows = {}
        for page in self.pages:
            for hit, tid, first, raw in page.tuples():
                if hit:
                    hits.add(tid)
                else:
                    rows[tid] = first, raw
        for tid in sorted(rows, key=lambda t: rows[t][0]):
            yield tid, decode_facts(rows[tid][1])

    def finish(self) -> BindingSelection:
        """Recheck pending and matched rows against the same rules after releasing the store."""
        placed, matches = set(), {}
        for tid, row in self._items(placed):
            if self.requested.placement_chats and (chat := binding_address(row)[1]) in self.requested.placement_chats:
                placed.add(chat)
            if self.requested.matches(tid, row):
                matches[tid] = row
        return BindingSelection(self.requested, self.stamp, matches, frozenset(placed))

    def activity(self) -> tuple[frozenset[str], bool]:
        """A bad Project id prevents negative answers but leaves every known id usable."""
        hits, found = set(), set()
        complete = not self.unknown_project
        for _, row in self._items(hits):
            pid, _ = binding_address(row)
            if not pid:
                complete = False
            elif pid in self.requested.project_ids:
                found.add(pid)
        return frozenset(found.union(json.loads(hit) for hit in hits)), complete


def select(txn, request: BindingRequest, stamp: BindingStamp, epoch: str) -> BindingCapture:
    """``epoch`` is the one the store holds. Its keys are ready for that one before the first binding too, while the
    public ``stamp`` still names none."""
    current = Progress("missing")
    unknown = False
    if request.reverse:
        current = progress(txn, epoch)
        if current.state != "missing":
            if damaged(txn):
                raise UnreadableBinding("A damaged task binding prevents reverse lookup")
            unknown = request.activity and _flagged(txn, _UNKNOWN_PROJECT)
    return BindingCapture(request, stamp, tuple(_read(txn.conn, request, current)), unknown_project=unknown)


def due(txn, epoch: str, failed: bool) -> bool:
    """An indexed look at outstanding work. Empty stores can wait for the first bind."""
    current = progress(txn, epoch)
    if current.state == "missing":
        return bool(txn.conn.execute("SELECT 1 FROM task_bindings LIMIT 1").fetchone()
                    or txn.conn.execute(_OBJECTS, tuple(_SCHEMA)).fetchone())
    if current.before is not None or txn.conn.execute(f"SELECT 1 FROM meta m WHERE {_DIRTY} LIMIT 1").fetchone():
        return True
    # A crash after the last page commits can leave either damage or its repair unreported.
    return damaged(txn) != failed


@dataclass(frozen=True)
class Page:
    epoch: str
    current: Progress
    snapshot: Captured | None

    @property
    def complete(self) -> bool:
        return self.current.state == "ready" and self.snapshot.text == "[]"

    def derive(self):
        """Outside both transactions, keep a deleted task's mark for removing its old keys."""
        if self.snapshot is None:
            return [], [], None
        rows, before = self.snapshot.tuples(), None
        if self.current.before is not None:
            rows.sort(key=lambda r: (r[1], r[0]), reverse=True)
            if len(rows) > _PAGE:
                tid, seq, _ = rows.pop()
                before = (seq, tid)
        live = [_keys(tid, raw) for tid, _, raw in rows if raw is not None]
        return live, [(tid,) for tid, _, raw in rows if raw is None], before


def page(txn, epoch: str) -> Page:
    current = progress(txn, epoch)
    if current.state == "missing":
        return Page(epoch, current, None)
    if current.before is not None:
        # The extra row starts the next page, even when its sequence ties the last row of this one.
        sql = "SELECT b.task_id, b.seq, b.facts" + _REMAINING + _DESC + " LIMIT ?"
        params = (*current.before, _PAGE + 1)
    else:
        sql = (f"SELECT {_TASK} AS task_id, b.seq, b.facts FROM meta m "
               f"LEFT JOIN task_bindings b ON b.task_id={_TASK} WHERE {_DIRTY} ORDER BY m.key LIMIT ?")
        params = (_PAGE,)
    return Page(epoch, current, capture(txn.conn, sql, params, ("task_id", "seq", "facts")))


def publish(txn, epoch: str, prior: Page, derived: tuple) -> bool:
    """Recheck the cursor and the bounded page byte for byte. A racing change leaves the work owed."""
    if epoch != prior.epoch:
        return False
    now = page(txn, epoch)
    if now.current != prior.current:
        return False
    if now.current.state == "missing":
        # No writer ever names a missing projection. Recreate all of it in this one transaction.
        for name in _TRIGGERS:
            txn.conn.execute(f"DROP TRIGGER IF EXISTS {name}")
        txn.conn.execute(f"DROP TABLE IF EXISTS {_TABLE}")
        _install(txn, epoch)
        if progress(txn, epoch).state == "missing":
            raise StoreError("Cannot verify the rebuilt binding index")
        return True
    if now.snapshot.text != prior.snapshot.text:
        return False
    live, gone, before = derived
    txn.conn.executemany(_WRITE, live)
    txn.conn.executemany(f"DELETE FROM {_TABLE} WHERE task_id=?", gone)
    txn.conn.executemany(_CLEAR, [(r[0],) for r in live] + gone)
    if now.current.before is not None:
        txn.set_meta(_PROGRESS, _receipt(epoch, before))
    return True
