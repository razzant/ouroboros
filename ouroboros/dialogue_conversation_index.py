"""A disposable index of the chat rows' conversation ids inside ``state/dialog.sqlite``, for ``chat_history``.

It only PROPOSES rows: ``memory.chat_history_filter`` decides each one on the original, and a row the index has not
covered is proposed too. A missing, unfinished or older index changes the time of an answer, never the answer. A row
damaged after it was covered fails the reads that propose it, where a pass over every row fails every read.

- ``dc_row(conversation, seq)``: every covered row that names a conversation, under the bytes of the very string the
  filter compares (a number, ``true`` and a lone surrogate included). A row whose id is a list or an object stands under
  empty bytes, which no query has, and is proposed to every query (``_key``).
- ``dc_mark(segment, next_ord)``: per storage unit (an ``import_ledger`` id) the ordinal below which its rows are
  covered. A unit's rows take their ordinals in the transaction that stores them, so a row an older body appends and an
  archive that lands later below a covered range are uncovered until the next pass; one mark by ``seq`` would lose them.
  Unit 0 is no unit: it adds up the archives' marks for ``due``, in the commits that move them.

There is no trigger, because no writer changes a stored row's ``transport.conversation_id``: ``dialogue_store.
revise_text`` edits the text, ``dialogue_import`` expands the thread a row names by reference. Both tables are optional,
written by the maintenance job alone, and leave ``user_version`` as it is, so an older body opens the file and ignores
them. Another rule for the stored string takes other table names.
"""
from __future__ import annotations

import json
import logging
import pathlib
import sqlite3
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple

from ouroboros import chat_chain, dialogue_store as ds
from ouroboros.store_capture import capture

log = logging.getLogger(__name__)

CHUNK_ROWS = 128  # one commit's rows, as ``dialogue_word_index.CHUNK_ROWS``; fewer uncovered rows start no pass
_SHARE = 4  # Above a quarter of the history, prefer a full scan to scattered reads, especially on a cold WAL store.
_DDL = (
    "CREATE TABLE dc_row (conversation BLOB NOT NULL, seq INTEGER NOT NULL, PRIMARY KEY (conversation, seq)) WITHOUT ROWID",
    "CREATE TABLE dc_mark (segment INTEGER PRIMARY KEY, next_ord INTEGER NOT NULL)",
)
_DROP = ("DROP TABLE IF EXISTS dc_row", "DROP TABLE IF EXISTS dc_mark")
# Each unit with its mark, and its rows at or above the mark through the (segment, ordinal) index: one probe a covered unit.
_MARKED = "FROM import_ledger u INDEXED BY ledger_state LEFT JOIN dc_mark m ON m.segment=u.id"
_ABOVE = ("dialogue d INDEXED BY dialogue_ordinal "
          "WHERE d.segment=u.id AND d.stream='chat' AND d.ordinal>=coalesce(m.next_ord, 0)")
_PROPOSED = ("SELECT json_group_array(seq) FROM (SELECT seq FROM dc_row WHERE conversation IN (?, x'') AND seq<? "
             f"UNION ALL SELECT d.seq {_MARKED} CROSS JOIN {_ABOVE} AND u.stream='chat' AND d.seq<? LIMIT ?)")
# The units of one pass: those with such a row, and always the live one, which gets rows while the pass is under way.
_OWED = (f"SELECT u.state AS state, u.base AS base, u.id AS id, coalesce(m.next_ord, 0) AS mark {_MARKED} "
         f"WHERE u.stream='chat' AND (u.state='live' OR EXISTS (SELECT 1 FROM {_ABOVE}))")
_PAGE = ("SELECT ordinal, seq FROM dialogue INDEXED BY dialogue_ordinal WHERE segment=? AND stream='chat' AND ordinal>=? "
         "ORDER BY ordinal LIMIT ?")
# The live unit, its rows so far and the archives' rows, counted there once every archive is imported
# (``dialogue_import._settle``); the rows of a file that joins later count in the live unit.
_SETTLED = ("SELECT s.live, s.next_ordinal, u.ordinal_base FROM streams s JOIN import_ledger u ON u.id=s.live "
            "WHERE s.stream='chat' AND u.ordinal_base IS NOT NULL")


def _key(transport: Any) -> Optional[bytes]:
    """``transport.conversation_id`` as the filter compares it, in bytes; None for a row no filter by it can keep. Empty for
    a list or an object: its ``str`` escapes what the running Python's Unicode tables do not print, so the Python that reads
    may spell it otherwise than the one that covered it. A string and a number are spelled alike by all."""
    value = transport.get("conversation_id") if isinstance(transport, Mapping) else None
    if not value:
        return None
    return b"" if isinstance(value, (list, dict)) else str(value).encode("utf-8", "surrogatepass")


def _installed(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT count(*) FROM sqlite_master WHERE name IN ('dc_row', 'dc_mark')").fetchone()[0] == 2


def _mark(conn: sqlite3.Connection, segment: int) -> int:
    record = conn.execute("SELECT next_ord FROM dc_mark WHERE segment=?", (segment,)).fetchone()
    return 0 if record is None else int(record[0])


def rows(root: Any, conversation: str, *, upper: int) -> Iterator[ds.Row]:
    """The chat rows below ``upper`` that can name ``conversation``, in stored order: those ``dc_row`` has for it and every
    uncovered one, seen by one read. Without an index, or when they are more than one row in ``_SHARE`` of the covered
    ones (a small room history, a first build under way) or than ``RECHECK_BOUND``, every row, as without this module."""
    from ouroboros.dialogue_recall import RECHECK_BOUND  # the words reader's bound on rows read by coordinate

    seqs, most = "[]", -1
    with ds.transaction(root, write=False) as conn:
        try:
            if _installed(conn):
                covered = conn.execute("SELECT coalesce(sum(next_ord), 0) FROM dc_mark WHERE segment>0").fetchone()[0]
                most = min(covered // _SHARE, RECHECK_BOUND)
                seqs = conn.execute(_PROPOSED, (_key({"conversation_id": conversation}), upper, upper, most + 1)).fetchone()[0]
        except sqlite3.Error:
            log.debug("conversation index unreadable; every row is read", exc_info=True)
            most = -1
    if most < 0 or len(found := json.loads(seqs)) > most:
        return chat_chain.whole_stream(root, upper=upper)
    return chat_chain._bodies(root, "chat", sorted(set(found)), 500, 500)


# ---- the maintenance child ------------------------------------------------------------------------

def due(root: pathlib.Path, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """A whole chunk of rows is uncovered, the archives' and the live unit's together, by a few keyed reads whatever the
    history holds. Before the import is complete nothing is owed, because the reader still takes every row. Fewer rows
    wait for the next reason; each read proposes them meanwhile."""
    if not ds.present(root):
        return False
    if row.get("state") == "failed":
        return child
    try:
        with ds.transaction(root, write=False, wait_sec=0) as conn:
            settled = conn.execute(_SETTLED).fetchone()
            if settled is None:
                return False
            live, stored, archived = settled
            covered = _mark(conn, 0) + _mark(conn, live) if _installed(conn) else 0
            return archived + stored - covered >= CHUNK_ROWS
    except Exception:
        log.debug("conversation index facts unreadable; the next look asks again", exc_info=True)
        return False


def _ahead(root: Any, unit: int, mark: int) -> List[Tuple[int, int]]:
    """A unit's next chunk from ``mark`` as (ordinal, seq), in ordinal order, by one short read; empty at the unit's end."""
    with ds.transaction(root, write=False) as conn:
        page = capture(conn, _PAGE, (unit, mark, CHUNK_ROWS), ("ordinal", "seq"))
    return sorted(page.tuples())


def run(root: pathlib.Path, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    """Cover every uncovered row, one commit a chunk. The units are listed once, then each is walked from its mark by
    ordinal, so a chunk costs the same whatever history stands before it. The live unit, empty right after a cutover, comes
    last and is walked to its end as it then stands; an archive imported meanwhile waits for the next pass. The rows are
    read before the write lock, by the reader every history read uses: one it refuses ends the pass uncovered. A write
    waits as any other does: SQLite's wait polls and holds nothing, while a refusal would end the pass until a later look."""
    with ds.transaction(root, write=True) as conn:
        if not _installed(conn):  # both tables or none: a mark never outlives the rows it vouches for
            for statement in (*_DROP, *_DDL):
                conn.execute(statement)
    with ds.transaction(root, write=False) as conn:
        owed = capture(conn, _OWED, columns=("state", "base", "id", "mark"))
    items = 0
    for state, _base, unit, mark in sorted(owed.tuples()):  # the archives ("done") in chain order, then the live unit
        while page := _ahead(root, unit, mark):
            if items and should_stop():
                return {"state": "pending", "items": items}
            stored = ds.rows_at(root, "chat", [seq for _ordinal, seq in page])
            named = [(key, seq) for _ordinal, seq in page if (key := _key(stored[seq].row.get("transport"))) is not None]
            after = page[-1][0] + 1
            with ds.transaction(root, write=True) as conn:
                if _mark(conn, unit) != mark:
                    return {"state": "pending", "items": items}  # another pass or a rebuild moved it: its work stands
                conn.executemany("INSERT OR IGNORE INTO dc_row (conversation, seq) VALUES (?, ?)", named)
                conn.executemany("INSERT INTO dc_mark (segment, next_ord) VALUES (?, ?) ON CONFLICT (segment) "
                                 "DO UPDATE SET next_ord=next_ord+excluded.next_ord",
                                 [(segment, after - mark) for segment in ((unit,) if state == "live" else (unit, 0))])
            mark, items = after, items + len(page)
            if len(page) < CHUNK_ROWS:
                break  # the unit's end as it was read: a row stored behind it meanwhile waits for the next pass
    return {"state": "pending" if due(root, {}, {}, True) else "done", "items": items}


def retire(root: Any) -> None:
    """Drop both tables in one write, the maintenance job removed first (its next look builds them again). The rows are
    untouched and the file does not shrink."""
    with ds.transaction(root, write=True, existing_only=True) as conn:
        for statement in _DROP:
            conn.execute(statement)
