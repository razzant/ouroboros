"""Turns a row's place in the chat store into the counts that older records cite, and back.

The counts and exact intervals the chain readers kept, answered from ``state/dialog.sqlite``.

The JSONL readers addressed rows by counting: ``chat_chain._stream_rows`` numbered the chat
rows outside A2A traffic (the consolidation cursor's offset inside one generation, chronicle
``raw_range.pos`` and ``stream_span``), task-events v1 ``line`` and the logs tail's ``_line``
numbered every parsed object of a source. ``dialogue_store`` keeps both counts with every row,
relative to the row's unit (an archive segment, or the live unit of everything stored after the
cutover) and the import settles the units' absolute bases in one transaction once the archive
below the cutover is complete (``dialogue_import._settle``). This module turns a coordinate
into its absolute counts and back, resolves a legacy generation cursor, and lists the exact
byte intervals the import skipped. A point probes the row's indexed unit, never a count over other
rooms' history; an ordinal interval also checks joined segments that can cross its coordinate bounds.
An absolute count that is not settled yet is a typed
``StoreMigrating`` (or ``StoreError`` when a segment never will be imported), never a number.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Dict, Iterable, List, NamedTuple, Optional

from ouroboros import dialogue_store as ds
from ouroboros.dialogue_store import Row
from ouroboros.store import StoreError, StoreMigrating


class Ordinals(NamedTuple):
    """A row's absolute counts: ``ordinal`` among every stored object of its stream (0-based; the
    chain readers' ``line`` is ``ordinal + 1`` from a window's first object), ``pos`` its chat
    stream position outside A2A rows (None for an A2A or a progress row)."""

    ordinal: int
    pos: Optional[int]


class Skipped(NamedTuple):
    """A line the import did not store: its coordinate, exact length and kind (``SKIPPED_KINDS``)."""

    stream: str
    seq: int
    length: int
    kind: str

    @property
    def end(self) -> int:
        return self.seq + self.length


# --- ordinals, exact ends, skipped intervals --------------------------------------------------

def _uncovered(conn: sqlite3.Connection, stream: str) -> StoreError:
    """Why an absolute count is unknown: the archive below the cutover is still importing
    (``StoreMigrating``) or holds a segment that never will be (``StoreError``)."""
    states = {record["state"] for record in conn.execute(
        "SELECT state FROM import_ledger WHERE stream=? AND state IN ('pending', 'mismatch')", (stream,))}
    if "mismatch" in states:
        return StoreError("Dialogue history: a segment could not be imported")
    return StoreMigrating("Dialogue history is still importing")


_ORDINALS = ("SELECT seq, ordinal + (SELECT ordinal_base FROM import_ledger WHERE id=segment) AS ordinal, "
             "pos + (SELECT pos_base FROM import_ledger WHERE id=segment) AS pos, "
             "(SELECT ordinal_base FROM import_ledger WHERE id=segment) IS NULL AS unknown FROM dialogue")


def ordinals_of(root: Any, stream: str, seqs: Iterable[int]) -> Dict[int, Ordinals]:
    """The absolute ``Ordinals`` of the rows at ``seqs`` (a page's ``line`` numbers in one
    statement and ONE step per 500 rows, as ``dialogue_store._page`` reads a page; an absent
    coordinate is absent). Each row's unit answers through its own base: never another room's
    history. Raises ``StoreMigrating``/``StoreError`` while the counts below the cutover are not
    settled: an unknown ordinal is never a number."""
    wanted = sorted({int(seq) for seq in seqs})
    found: Dict[int, Ordinals] = {}
    with ds.transaction(root, write=False) as conn:
        for start in range(0, len(wanted), 500):
            chunk = wanted[start:start + 500]
            listed = conn.execute(f"SELECT json_group_array(json_array(seq, ordinal, pos, unknown)) FROM ({_ORDINALS} "
                                  f"WHERE stream=? AND seq IN ({','.join('?' * len(chunk))}))",
                                  (stream, *chunk)).fetchone()[0]
            for seq, ordinal, pos, unknown in json.loads(listed or "[]"):
                if unknown:
                    raise _uncovered(conn, stream)
                found[seq] = Ordinals(int(ordinal), pos)
    return found


def ordinal_at(root: Any, stream: str, seq: int) -> Optional[Ordinals]:
    """The absolute counts of one row (``None`` for no row at ``seq``); typed while unsettled."""
    return ordinals_of(root, stream, [seq]).get(int(seq))


def _unit_source(column: str, index: str, stream_sql: str, value_sql: str) -> str:
    """A unit is an archive segment below cutover or the live unit; joined segments count in live."""
    start, span = f"{column}_base", "rows" if column == "ordinal" else "stream_rows"
    return (f"FROM import_ledger INDEXED BY {index} WHERE stream={stream_sql} AND {start}<={value_sql} AND (state='live' OR "
            f"(base<(SELECT cutover_seq FROM streams WHERE streams.stream=import_ledger.stream) "
            f"AND {start}+coalesce({span}, 0)>{value_sql})) ORDER BY {start} DESC LIMIT 1")


def _unit_row(conn: sqlite3.Connection, stream: str, column: str, index: str, value: int, *,
              select: str = ds._SELECT) -> Optional[sqlite3.Row]:
    """The row at an absolute count: its unit by base, then its row by the relative count."""
    unit = conn.execute(f"SELECT id, {column}_base AS start " + _unit_source(column, index, "?", "?"),
                        (stream, value, value)).fetchone()
    if unit is None:
        return None
    return conn.execute(f"{select} INDEXED BY dialogue_{column} WHERE segment=? AND {column}=?",
                        (unit["id"], value - int(unit["start"]))).fetchone()


def _settled(conn: sqlite3.Connection, stream: str) -> bool:
    return conn.execute("SELECT ordinal_base FROM import_ledger WHERE id=(SELECT live FROM streams WHERE stream=?)",
                        (stream,)).fetchone()["ordinal_base"] is not None


def row_at_ordinal(root: Any, stream: str, ordinal: int) -> Optional[Row]:
    """The row at absolute object ``ordinal`` (0-based; ``None`` beyond the stream's end); typed
    while the counts are unsettled."""
    with ds.transaction(root, write=False) as conn:
        record = _unit_row(conn, stream, "ordinal", "ledger_ordinal", int(ordinal))
        if record is None and not _settled(conn, stream):
            raise _uncovered(conn, stream)
    return None if record is None else ds._row(record)


def row_at_position(root: Any, pos: int) -> Optional[Row]:
    """The chat row at absolute stream position ``pos`` (``chat_chain`` ``pos``, a chronicle
    ``raw_range``/``stream_span`` bound; ``None`` beyond the end); typed while unsettled."""
    with ds.transaction(root, write=False) as conn:
        record = _unit_row(conn, "chat", "pos", "ledger_pos", int(pos))
        if record is None and not _settled(conn, "chat"):
            raise _uncovered(conn, "chat")
    return None if record is None else ds._row(record)


def chat_coordinates(root: Any, positions: Iterable[int]) -> Dict[int, int]:
    """Resolve already-read chat positions to physical coordinates in one indexed read of metadata only."""
    wanted = sorted(set(positions))
    if not wanted:
        return {}
    unit = _unit_source("pos", "ledger_pos", "'chat'", "wanted.value")
    with ds.transaction(root, write=False) as conn:
        raw = conn.execute("SELECT json_group_array(json_array(wanted.value, d.seq)) FROM json_each(?) AS wanted "
                           "CROSS JOIN import_ledger AS u CROSS JOIN dialogue AS d INDEXED BY dialogue_pos "
                           f"WHERE u.id=(SELECT id {unit}) AND d.segment=u.id AND d.pos=wanted.value-u.pos_base",
                           (json.dumps(wanted),)).fetchone()[0]
    found = dict(json.loads(raw or "[]"))
    if len(found) != len(wanted):
        raise StoreError("Dialogue history: a selected chat position has no stored coordinate")
    return found


def last_stream_position(root: Any) -> int:
    """The chat projection's current head, excluding A2A, or -1 for an empty stream; no history scan."""
    ds.require_imported(root, "chat")
    with ds.transaction(root, write=False) as conn:
        row = conn.execute("SELECT next_pos, pos_base FROM streams JOIN import_ledger ON id=live "
                           "WHERE streams.stream='chat'").fetchone()
        if row is None:
            return -1
        if row["pos_base"] is None:
            raise _uncovered(conn, "chat")
        return int(row["pos_base"]) + int(row["next_pos"]) - 1


_JOINED = " FROM import_ledger AS j INDEXED BY ledger_state WHERE j.stream='chat' AND j.base>=?"


def position_window(root: Any, start: int, stop: Optional[int] = None, *, upper: Optional[int] = None) -> tuple[int, int]:
    """Coordinate envelope for ``start <= pos < stop`` (or an open suffix), not its membership predicate.

    The preceding row's allocated end remains a lower fence even when activation was at EOF. Only a joined
    segment can place later ordinals below that fence; probe its coordinate range before widening. Conversely,
    an excluded upper row in a joined segment can precede included live rows, so check that ordinal slice by
    its index. Callers read in coordinate order and keep only the requested positions. No bodies are read here.
    Resolving an ordinal bound returns an empty envelope for an absent stream and raises a store error for a
    stream without its live ledger entry.
    """
    if stop is None and start <= 0:
        return 0, ds.stream_end(root, "chat") if upper is None else upper
    if stop is not None and stop <= start:
        return 0, 0
    with ds.transaction(root, write=False) as conn:
        marks = conn.execute("SELECT next_seq, cutover_seq, next_pos, l.id AS live, l.pos_base FROM streams AS s "
                             "LEFT JOIN import_ledger AS l ON l.id=s.live AND l.stream=s.stream AND l.state='live' "
                             "WHERE s.stream='chat'").fetchone()
        if marks is None:
            return 0, 0  # a read of a root without dialogue opens a schema-only in-memory store
        if marks["live"] is None:
            raise StoreError("Dialogue history: the chat stream's live ledger entry is missing")
        end = min(int(marks["next_seq"]), ds._bound(upper))
        if marks["pos_base"] is None:
            raise _uncovered(conn, "chat")
        cutover, base, live = int(marks["cutover_seq"] or 0), int(marks["pos_base"]), int(marks["live"])

        def edge(pos):
            return _unit_row(conn, "chat", "pos", "ledger_pos", pos, select="SELECT seq, length FROM dialogue")

        before = edge(start - 1) if start > 0 else None
        after = edge(stop) if stop is not None else None
        lower = min(end, before["seq"] + before["length"]) if before else end if start > 0 else 0
        bound = min(end, after["seq"]) if after else end
        first, last = max(0, start - base), int(marks["next_pos"]) if stop is None else stop - base
        if lower > cutover and first < last:
            earlier = conn.execute("SELECT min((SELECT seq FROM dialogue WHERE stream='chat' AND segment=? "
                                   "AND seq>=j.base AND seq<min(j.base+j.size, ?) AND pos>=? AND pos<? "
                                   "ORDER BY seq LIMIT 1))" + _JOINED + " AND j.state='done' AND j.base<?",
                                   (live, lower, first, last, cutover, lower)).fetchone()[0]
            if earlier is not None:
                lower = earlier
        if lower > cutover and after is None:  # a pending join can still add positions to the suffix
            pending = conn.execute("SELECT min(base)" + _JOINED +
                                   " AND j.state IN ('pending','mismatch') AND j.base<?",
                                   (cutover, lower)).fetchone()[0]
            if pending is not None:
                lower = pending
        if after is not None and cutover <= bound < end and conn.execute(
                "SELECT 1" + _JOINED + " AND j.state='done' AND j.base<=? AND j.base+j.size>? LIMIT 1",
                (cutover, bound, bound)).fetchone():
            later = conn.execute("SELECT max(seq) FROM dialogue INDEXED BY dialogue_pos WHERE segment=? "
                                 "AND pos>=? AND pos<? AND seq>=? AND seq<?",
                                 (live, first, last, bound, end)).fetchone()[0]
            if later is not None:
                bound = later + 1
    return lower, bound


def joined_ranges(conn: sqlite3.Connection, upper: int) -> List[List[int]]:
    """``[lower, upper)`` of every chat segment below ``upper`` that joined the chain at or past the cutover coordinate, in
    the caller's read: its rows count in the live unit, numbered when they were stored (``dialogue_import._live_rows``),
    so there alone a position does not follow its coordinate (a resumed import numbers them past later live rows)."""
    joined = conn.execute("SELECT json_group_array(json_array(base, min(base + size, ?))) FROM import_ledger WHERE "
                          "stream='chat' AND state='done' AND base<? AND base>=(SELECT cutover_seq FROM streams "
                          "WHERE stream='chat')", (upper, upper)).fetchone()[0]
    return json.loads(joined or "[]")


def generation_row(root: Any, gen: str, offset: int) -> Optional[Row]:
    """The row a legacy consolidation cursor names: the ``offset``-th stream row counted from
    the first line of generation ``gen`` on, through the following generations
    (``chat_chain._resolve_generation_segments``; ``None`` past the chain's end). An unknown
    ``gen`` while chat segments are pending is ``StoreMigrating``; absolute counts are needed
    only past the generation's own rows."""
    if not gen or int(offset) < 0:
        return None
    with ds.transaction(root, write=False) as conn:
        unit = conn.execute("SELECT * FROM import_ledger WHERE stream='chat' AND gen=? AND state='done' ORDER BY base LIMIT 1",
                            (gen,)).fetchone()
        if unit is None:
            if conn.execute("SELECT 1 FROM import_ledger WHERE stream='chat' AND state='pending' LIMIT 1").fetchone():
                raise StoreMigrating("Dialogue history is still importing")
            return None
        cutover = conn.execute("SELECT cutover_seq FROM streams WHERE stream='chat'").fetchone()["cutover_seq"]
        if unit["pos_base"] is not None:
            record = _unit_row(conn, "chat", "pos", "ledger_pos", int(unit["pos_base"]) + int(offset))
        elif cutover is not None and int(unit["base"]) < int(cutover) and int(offset) < int(unit["stream_rows"] or 0):
            record = conn.execute(f"{ds._SELECT} INDEXED BY dialogue_pos WHERE segment=? AND pos=?", (unit["id"], int(offset))).fetchone()
        else:
            raise _uncovered(conn, "chat")
    return None if record is None else ds._row(record)


def skipped_between(root: Any, stream: str, lower: int = 0, upper: Optional[int] = None) -> List[Skipped]:
    """The lines the import did not store whose coordinates start in ``[lower, upper)``, in
    order: the exact gaps a reader reports (``history_gap``, an unreadable-row reset). Blank
    lines are not among them: they hold nothing and are no gap."""
    with ds.transaction(root, write=False) as conn:
        records = conn.execute("SELECT stream, seq, length, kind FROM skipped WHERE stream=? AND seq>=? AND seq<? ORDER BY seq",
                               (stream, int(lower), ds._bound(upper))).fetchall()
    return [Skipped(record["stream"], record["seq"], record["length"], record["kind"]) for record in records]
