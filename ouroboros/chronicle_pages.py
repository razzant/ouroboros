"""Pack chronicle projection reads as bytes and materialize them after the index releases its read.

These buffers belong to one capture. They carry row facts and seal identities, never a decision about room
membership. A story may read the terminal slice before the ordinary rows; its decoded facts are shared.
"""
from __future__ import annotations

import heapq
import json
import re
import sqlite3
from operator import itemgetter
from typing import NamedTuple


class ViewReadPlan(NamedTuple):
    """Which seals a memory view reads and the only tail metadata version that view can use."""

    tail_version: int
    seal_room: str | None = None  # None holds every seal; "", no room's id, none but the legacy rooms'
    legacy_seals: bool = False  # a room page or story may need another room's legacy section
    heads: bool = False  # the open-row grouping reads ordinary facts' heads, then its rows whole (``chronicle_heads``)


SEALS_SQL = "SELECT CAST(group_concat(json_array(room,row_ref),char(30)) AS BLOB) FROM page_rows"
_LEGACY_SEAL_ROOMS = ("SELECT room FROM records WHERE kind IN ('legacy','gap') "
                      "AND json_extract(body,'$.covers.raw_range.status')='exact'")


def read_seals(db, plan: ViewReadPlan | None):
    """One aggregate step, even for a large seal set. The paired index order starts with room."""
    if plan is None or plan.seal_room is None:
        return db.execute(SEALS_SQL).fetchone()[0]
    # A requested room with no seal needs a row too: distinguish a proved empty set from an unread room.
    rooms = "SELECT ? AS room" + (" UNION " + _LEGACY_SEAL_ROOMS if plan.legacy_seals else "")
    return db.execute("SELECT CAST(group_concat(json_array(rooms.room,page_rows.row_ref),char(30)) AS BLOB) "
                      f"FROM ({rooms}) AS rooms LEFT JOIN page_rows USING(room)", (plan.seal_room,)).fetchone()[0]


def seal_pairs(blob, size):
    """Parse at most one page of pairs at a time. JSON escapes the record separator in every string."""
    if not blob:
        return
    start, end = 0, -1
    while True:
        for _item in range(size):
            end = blob.find(b"\x1e", end + 1)
            if end == -1:
                yield from json.loads(b"[" + blob[start:].replace(b"\x1e", b",") + b"]")
                return
        yield from json.loads(b"[" + blob[start:end].replace(b"\x1e", b",") + b"]")
        start = end + 1


TASK_KEYS = ("task_id", "parent_task_id", "root_task_id")
_TASK_KEY_SUFFIX = b'task_id"'  # shared end of all three key tokens; only tests possible presence
# A fact's header through the opening of the metadata object, for ordinary SQLite frames.
_META_START = re.compile(rb'\[-?[0-9]+,-?[0-9]+,"[^"\\\x00-\x1f]*",(?:null|\["[^"\\\x00-\x1f]*",-?[0-9]+\]),\{')
_TASK_MEMBER = re.compile(rb'"(' + b"|".join(key.encode("ascii") for key in TASK_KEYS) +
                          rb')"[ \t\r\n]*:[ \t\r\n]*(?:("[^"\\\x00-\x1f]*"|null)(?=[ \t\r\n]*[,}]))?')
# Consume whole strings inside one regex match per structural brace, or stop at the candidate boundary.
_META_PREFIX = re.compile(rb'[^"{}]*(?:"[^"\\]*(?:\\.[^"\\]*)*"[^"{}]*)*([{}])?')
# Quote arbitrary SHA/status values as before, including the JSON1 error on a non-JSON BLOB. Use printf
# only after quoting: raw fields need length-preserving concatenation if the index contains a NUL.
_FACT_HEAD = "'[' || pos || ',' || seq || printf(',%s,',json_quote(row_sha256)) || coalesce(legacy,'null') || ','"
_ORDINARY_GROUP = f"group_concat({_FACT_HEAD} || (meta || ',null]'),char(30))"
_TERMINAL_GROUP = f"group_concat({_FACT_HEAD} || (meta || (',' || json_quote(terminal) || ']')),char(30))"
TAIL_PAGE_SQL = (f"SELECT CAST({_ORDINARY_GROUP} FILTER (WHERE terminal IS NULL) AS BLOB), "
                 f"CAST({_TERMINAL_GROUP} FILTER (WHERE terminal IS NOT NULL) AS BLOB), "
                 "max(pos), min(seq), max(seq), count(*) "
                 "FROM (SELECT * FROM tail_rows WHERE pos>?{terminal} ORDER BY pos LIMIT ?)")
_SEQ = itemgetter(1)


def _constant(value):
    # Match json(meta) on the insert's only non-standard tokens, outside the index transaction.
    if sqlite3.sqlite_version_info < (3, 42, 0):
        raise sqlite3.OperationalError("malformed JSON")
    return None if value == "NaN" else float(value)


def _frames(blob):
    return blob.split(b"\x1e") if blob else ()  # JSON escapes a record separator anywhere inside a frame


def _load(blob):
    return json.loads(b"[" + blob.replace(b"\x1e", b",") + b"]", parse_constant=_constant) if blob else []


def _frame_task_values(frame):
    """Prove simple members of an already serialized metadata object; None asks the ordinary decoder."""
    if b"\\u" in frame:  # JSON's Unicode escapes may spell a key without its literal token
        return None
    if _TASK_KEY_SUFFIX not in frame:
        return ()
    meta = _META_START.match(frame)
    if meta is None or not frame.endswith(b"},null]"):
        return None
    start = cursor = meta.end()
    nested, depth = frame.find(b"{", start), 1
    fields = {}
    for match in _TASK_MEMBER.finditer(frame, start):
        offset = match.start()
        if frame[offset - 1] not in b"{, \t\r\n":  # not a member name (e.g. an escaped quote inside a string)
            continue
        if nested != -1 and offset > nested:
            # Only objects have members, so count braces and skip entire quoted strings. Reuse the
            # previous candidate's cursor: even many nested lookalikes cost at most one prefix scan.
            while cursor < offset:
                prefix = _META_PREFIX.match(frame, cursor, offset)
                cursor = prefix.end()
                brace = prefix[1]
                if brace is None:
                    if cursor != offset:  # a prefix ending inside a string does not prove a key
                        return None
                    break
                depth += 1 if brace == b"{" else -1
                if depth < 1:
                    return None
            if depth != 1:
                continue
        key, value = match.groups()
        if value is None:
            return None
        fields[key] = "" if value == b"null" else value[1:-1].decode("utf-8", "surrogatepass")
    return fields.values()  # JSON objects keep the last occurrence of a duplicate key


def _task_values(rows):
    return {str(fact[4].get(key) or "") for fact in rows for key in TASK_KEYS}


def _stored_tasks(blob):
    if not blob:
        return set()
    if sqlite3.sqlite_version_info < (3, 42, 0) and (b"NaN" in blob or b"Infinity" in blob):
        return _task_values(_load(blob))  # diagnose nonstandard numbers before the lineage read, even without keys
    if _TASK_KEY_SUFFIX not in blob and b"\\u" not in blob:
        return {""}
    tasks, fallback = set(), []
    for frame in _frames(blob):
        values = _frame_task_values(frame)
        if values is None:
            fallback.append(frame)
        else:
            tasks.update(values)
            if len(values) < len(TASK_KEYS):
                tasks.add("")
    if fallback:
        tasks.update(_task_values(_load(b"\x1e".join(fallback))))
    return tasks


def _frame_pos(frame):
    return int(frame[1:frame.index(b",")])


def _frame_spans(blob, terminal):
    """Sort by coordinate, lane and then the old byte order, without slicing out the row payload."""
    if not blob:
        return
    start = 0
    while True:
        end = blob.find(b"\x1e", start)
        limit = end if end != -1 else len(blob)
        pos_end = blob.index(b",", start, limit)
        seq_end = blob.index(b",", pos_end + 1, limit)
        # Pos is unique across the index pages. In a coordinate tie within a lane, its ASCII token
        # orders frames exactly as their bytes did (a comma sorts before another digit).
        yield int(blob[pos_end + 1:seq_end]), terminal, blob[start + 1:pos_end], blob, start, limit
        if end == -1:
            return
        start = end + 1


def _join_spans(part, terminal):
    return b"\x1e".join(memoryview(blob)[start:end] for _, lane, _, blob, start, end in part if lane == terminal)


class FactPage:
    """A slice of ``[pos, seq, sha, legacy, meta, terminal]`` facts, decoded on demand in dialogue order."""

    __slots__ = ("blob", "terminal_blob", "count", "bounds", "_terminal", "_tasks", "_live", "_unpacked")

    def __init__(self, blob, terminal_blob, count, bounds):
        self.blob, self.terminal_blob, self.count, self.bounds = blob, terminal_blob, count, bounds
        self._terminal = self._tasks = self._unpacked = None
        self._live = False

    @classmethod
    def from_facts(cls, facts, *, pack=True):
        """A live page in coordinate order. Compact long suffixes; the last page may keep its projected rows."""
        ordinary, terminal, keys = [], [], set()
        for fact in facts:
            (ordinary if fact[5] is None else terminal).append(fact)
            keys.update(str(fact[4].get(k) or "") for k in TASK_KEYS)
        # One frame per fact, as the index frames them, so a few positions decode alone (``at_positions``).
        page = cls(b"\x1e".join(json.dumps(fact, separators=(",", ":")).encode() for fact in ordinary) if pack else None,
                   None, len(facts), (facts[0][1], facts[-1][1]))
        page._terminal, page._tasks = terminal, keys
        page._live = True
        if not pack:
            page._unpacked = ordinary
        return page

    def terminals(self):
        blob = self.terminal_blob
        if self._terminal is None:
            self._terminal = sorted(_load(blob), key=_SEQ)
            self.terminal_blob = None  # the rows stay for the capture; the bytes they came from have no other reader
        return self._terminal

    def _ordinary(self):
        return self._unpacked if self._unpacked is not None else self._decode(self.blob)

    def _decode(self, frames):
        if self._live:  # this JSON was only packed in-process; keep the values of the live projection
            return json.loads(b"[" + frames.replace(b"\x1e", b",") + b"]")
        return _load(frames)

    def rows(self):
        ordinary = self._ordinary()
        terminal = self.terminals()
        if not self._live:
            ordinary.sort(key=_SEQ)
        return heapq.merge(ordinary, terminal, key=_SEQ) if ordinary and terminal else iter(ordinary or terminal)

    def facts(self):
        """The facts the open-row grouping reads, in ``rows`` order (a ``chronicle_heads.HeadPage`` gives heads)."""
        return self.rows()

    def tasks(self):
        # A preliminary off-lock pass gives RoomResolver its original single lineage warm before any grouping.
        if self._tasks is not None:
            return self._tasks
        return _stored_tasks(self.blob) | _task_values(self.terminals())

    def at_positions(self, wanted):
        """Revisit a sealed place's exact rows without rematerializing the other stored metadata in its page."""
        ordinary = (self._ordinary() if self._unpacked is not None or len(wanted) == self.count else
                    self._decode(b"\x1e".join(frame for frame in _frames(self.blob) if _frame_pos(frame) in wanted)))
        return (fact for rows in (ordinary, self.terminals()) for fact in rows if fact[0] in wanted)


def coordinate_pages(pages, size):
    """The index pages by ordinal; a resumed import can place earlier coordinates at later ordinals.

    Reorder disjoint pages and repack only overlapping ranges, with no full decoded tail and no extra SQL.
    """
    if all(left.bounds[1] < right.bounds[0] for left, right in zip(pages, pages[1:])):
        return pages
    ordered, band, until = [], [], -1
    for page in sorted(pages, key=lambda part: part.bounds[0]):
        if band and page.bounds[0] > until:
            ordered.extend(_repage(band, size))
            band = []
        until = max(until, page.bounds[1])
        band.append(page)
    ordered.extend(_repage(band, size))
    return ordered


def _repage(band, size):
    if len(band) == 1:
        yield band[0]
        return
    # One late coordinate can join the whole tail. Keep offsets into its original blobs, and use
    # buffer views only for the next output page, so sorting never holds another payload of that band.
    spans = sorted(span for page in band for terminal, blob in ((False, page.blob), (True, page.terminal_blob))
                   for span in _frame_spans(blob, terminal))
    for start in range(0, len(spans), size):
        part = spans[start:start + size]
        yield type(band[0])(_join_spans(part, False), _join_spans(part, True),  # one capture reads one kind of page
                            len(part), (part[0][0], part[-1][0]))
