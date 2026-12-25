"""Words over what I wrote myself: the chronicle's records and my knowledge notes.

Two faces print it: ``chat_history(words=…)`` adds it under the messages it found (``beside_messages``), and
``memory_read(words=…)`` pages the whole list (``listing``). Both read through ``dialogue_words``, the one predicate:
all words of an alternative stand in one field. A record's own text and each correction under it are fields of their
own; a note is read by section, from one heading to the next, because a long note holds almost any two words.

- **What is searched.** Tellings, pages, parts, accounts, notes and imported retellings of every room, and the marks a
  mind or a helper placed (never the host's own), withdrawn, offered, released and archived ones too, each named as
  what it is. Knowledge notes of the global shelf and of every Project's, as they read now, not their versions.
- **How it is told.** One line a room, by its newest match: how many records there hold the words, that match with its
  reader, and the call that lists them all. A note is a line of its own. Nothing is ranked. A room named in the call
  gives its records, a line each, and those recorded elsewhere over its rows.
- **What a time bound means.** A record written inside it, or one that stands over rows of it; a note last written
  before its beginning is out. What the bound left out is counted.
- **What it costs.** One pass over the stored texts, a page of records at a time, each page its own short read, so no
  publisher waits behind it: a plain substring test first, then the predicate. No index of its own and no cache.

It activates nothing and imports nothing. A chronicle that is absent, not activated or not current, and a shelf or a
note that could not be read, are said as gaps, never as "no matches". Whose reader may be printed is the caller's
question (``readable``): an actor without that very call gets neither text nor count.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Tuple

import yaml

from ouroboros import dialogue_words as dw

KINDS = ("telling", "page", "part", "account", "note", "legacy", "mark")
_PAGE = 500  # records one short read takes: a publisher never waits behind the whole pass
_EXCERPT = 240  # as a message's excerpt (``dialogue_recall.EXCERPT_CHARS``)
_ORDER = "newest first"
_STATUS = {"draft": "a helper's draft, not yet accepted", "candidate": "offered, not accepted", "rejected": "withdrawn"}
_SQL = ("SELECT sequence, id, kind, room, target, json_extract(body,'$.ts'), json_extract(body,'$.text'), "
        "json_extract(body,'$.covers.ts_span'), json_extract(body,'$.covers.raw_range.ts_span'), "
        "json_extract(body,'$.over.scope.rooms') FROM records WHERE sequence>? AND sequence<=? "
        f"AND kind IN ({','.join('?' * (len(KINDS) + 1))}) AND NOT (kind='mark' AND json_extract(body,'$.author.kind')='host')")
_ROOM_SQL = " AND (room=? OR id IN (SELECT page_id FROM page_rows WHERE room=?))"


class Hit(NamedTuple):
    """One record whose text or one correction holds the words: ``said`` is that field, ``fix`` its correction's id."""
    sequence: int
    ident: str
    kind: str
    room: str
    ts: str
    said: str
    fix: str = ""


class NoteHit(NamedTuple):
    """One knowledge note with the words: ``sections`` are ``(start, end, text)`` of each section that holds them."""
    scope: str
    topic: str
    revision: str
    written: str
    archived: bool
    sections: Tuple[Tuple[int, int, str], ...]


class Found(NamedTuple):
    records: List[Hit]  # inside the bound, newest first
    outside: int  # records and notes that hold the words but fall outside the bound
    notes: List[NoteHit]
    gaps: List[str]


def readable(ctx: Any, tool: str, args: Mapping[str, Any]) -> bool:
    """Whether this actor's own call ``tool(args)`` runs exactly as it would be printed: granted, not withheld, and
    bound by nothing (a Presence binding would read another thing than the line names)."""
    from ouroboros.held_notes import tool_restriction
    from ouroboros.tools.arg_feedback import repair_call_available

    return repair_call_available(ctx, tool) and tool_restriction(ctx, tool, args) == (dict(args), "")


# --- the pass over the records ------------------------------------------------------------------------

class _Unread(Exception):
    """The chronicle cannot be read on this path; its text is the gap."""


@contextmanager
def _open(store: Any, catch_up: bool) -> Iterator[sqlite3.Connection]:
    current = store._current()  # lock-free and only when the index holds every authority byte
    if current is not None:
        with closing(current) as db:
            yield db
    elif catch_up:
        with store._index() as db:
            yield db
    else:
        raise _Unread("my records were not read (no current chronicle index at hand); memory_read(words=…) reads them")


def _maybe(query: dw.WordQuery) -> Callable[[str], bool]:
    """A plain substring test that no match can fail: every word of one alternative stands somewhere in the text."""
    needles = [(*each.prefixes, *(word for phrase in each.phrases for word in phrase)) for each in query.alternatives]
    return lambda text: any(all(word in text for word in words) for words in needles)


def _holds(query: dw.WordQuery, maybe: Callable[[str], bool], text: str) -> bool:
    return bool(text) and maybe(dw.normalize(text)) and dw.match_text(query, text)


def _spans(own: Any, raw: Any, rooms: Any) -> Iterator[Tuple[str, str]]:
    """The times of the rows a record stands over: its page's or its imported range's, or each room's of a telling."""
    for value in (own, raw):
        span = json.loads(value) if value else {}
        if span.get("start") and span.get("end"):
            yield str(span["start"]), str(span["end"])
    for each in (json.loads(rooms) if rooms else {}).values():
        first, last = (str((each or {}).get(key) or "").partition("@")[2].partition("#")[0] for key in ("from", "to"))
        if first and last:
            yield first, last


def _record_hits(root: Path, query: dw.WordQuery, room: str, bound: Optional["Bound"], catch_up: bool
                 ) -> Tuple[List[Hit], int]:
    from ouroboros.chronicle_store import ChronicleStore

    store = ChronicleStore(root)
    if not store.log_path.exists():
        raise _Unread("chronicle not activated: my records are unknown here, not none")
    maybe, inside, outside, fixes = _maybe(query), {}, {}, []
    after, newest, narrowed = 0, None, (_ROOM_SQL, (room, room)) if room else ("", ())
    while newest is None or after < newest:
        with _open(store, catch_up) as db:
            if newest is None:
                if not store._state(db, "activation", None):
                    raise _Unread("chronicle not activated: my records are unknown here, not none")
                newest = int(db.execute("SELECT coalesce(max(sequence),0) FROM records").fetchone()[0])
            rows = db.execute(_SQL + narrowed[0] + " ORDER BY sequence LIMIT ?",
                              (after, newest, *KINDS, "correction", *narrowed[1], _PAGE)).fetchall()
        for sequence, ident, kind, where, target, ts, text, *spans in rows:
            if not _holds(query, maybe, text):
                continue
            hit = Hit(sequence, ident, kind, where, str(ts or ""), text)
            if kind == "correction":
                fixes.append((str(target), hit))
            else:
                (inside if bound is None or bound.takes(hit.ts, _spans(*spans)) else outside)[ident] = hit
        after = rows[-1][0] if len(rows) == _PAGE else newest
    for target, fix in fixes:  # a correction speaks for the record under which it stands
        if target in inside or (record := store.get(target)) is None or record.get("kind") not in KINDS:
            continue
        hit = Hit(record["sequence"], target, record["kind"], str(record["room_id"]), str(record.get("ts") or ""), fix.said, fix.ident)
        if bound is None or bound.takes(fix.ts, ()) or bound.takes(hit.ts, ()):
            inside[target] = hit
            outside.pop(target, None)
        else:
            outside.setdefault(target, hit)
    return sorted(inside.values(), reverse=True), len(outside)


class Bound(NamedTuple):
    """The caller's time bound: ``has(ts)`` tests one time; ``first``/``last`` are its ends as given ("" for open)."""
    has: Callable[[Any], bool]
    first: str
    last: str

    def takes(self, written: str, spans: Iterable[Tuple[str, str]]) -> bool:
        from ouroboros.memory import chat_history_period

        if self.has(written):
            return True
        for start, end in spans:  # over rows of it: an end inside, or the whole bound within the span
            around = chat_history_period({"date_from": start, "date_to": end})
            if self.has(start) or self.has(end) or around is not None and any(around(edge) for edge in (self.first, self.last) if edge):
                return True
        return False


def bound_of(filters: Mapping[str, Any]) -> Optional[Bound]:
    from ouroboros.memory import chat_history_period

    given = {key: str(filters.get(key) or "") for key in ("date_from", "date_to")}
    has = chat_history_period(given)
    return None if has is None else Bound(has, given["date_from"], given["date_to"])


# --- the pass over the notes --------------------------------------------------------------------------

def _shelves(root: Path) -> Iterator[Any]:
    from ouroboros.knowledge import resolve_knowledge_address
    from ouroboros.memory_reader import _project_dirs

    yield resolve_knowledge_address(root, "index", "global")
    for project in _project_dirs(root)[0]:
        yield resolve_knowledge_address(root, "index", f"project:{project}")


def _sections(raw: bytes, path: Path) -> List[Tuple[int, int, str]]:
    """The note cut at each heading, whatever its level: ``(start_char, end_char, text)``; what stands before the first
    heading, its title and summary included, is a section too. A note that does not parse is one section."""
    from ouroboros.knowledge_versions import _char_offsets
    from ouroboros.markdown_source import markdown_heading_starts

    try:
        starts = markdown_heading_starts(raw, str(path))
    except (yaml.YAMLError, ValueError):
        starts = []
    cuts = sorted({0, len(raw), *starts})
    chars = _char_offsets(raw, set(cuts))
    return [(chars[a], chars[b], raw[a:b].decode("utf-8")) for a, b in zip(cuts, cuts[1:])]


def _note_hits(root: Path, query: dw.WordQuery, bound: Optional[Bound], gaps: List[str]) -> Tuple[List[NoteHit], int]:
    from datetime import datetime, timezone

    from ouroboros.knowledge import _navigation_descriptor, _shelf_addresses

    maybe, found, outside, unread = _maybe(query), [], 0, 0
    since = bound_of({"date_from": bound.first}) if bound is not None and bound.first else None
    for shelf in _shelves(root):
        skipped: List[Any] = []
        try:
            for address, topic, _resolved in _shelf_addresses(shelf, gaps=skipped) or ():
                try:
                    raw, stamp = address.path.read_bytes(), address.path.stat().st_mtime
                    if not maybe(dw.normalize(raw.decode("utf-8"))):
                        continue
                    held = tuple(each for each in _sections(raw, address.path) if dw.match_text(query, each[2]))
                except (OSError, UnicodeDecodeError):
                    unread += 1
                    continue
                if not held:
                    continue
                written = datetime.fromtimestamp(stamp, timezone.utc).isoformat()
                if since is not None and not since.has(written):
                    outside += 1
                    continue
                archived = _navigation_descriptor(address, raw).get("state") == "archived"
                found.append(NoteHit(address.scope, topic, hashlib.sha256(raw).hexdigest(), written, archived, held))
        except OSError as exc:
            skipped.append(exc)
        if skipped:
            gaps.append(f"part of the {shelf.scope} shelf was not read")
    if unread:
        gaps.append(f"{unread} {'note was' if unread == 1 else 'notes were'} not read")
    return sorted(found, key=lambda note: note.written, reverse=True), outside


def find(root: Path, query: dw.WordQuery, *, room: str = "", bound: Optional[Bound] = None, records: bool = True,
         notes: bool = True, catch_up: bool = False) -> Found:
    gaps: List[str] = []
    hits, outside, held, passed = [], 0, [], 0
    if records:
        try:
            hits, outside = _record_hits(root, query, room, bound, catch_up)
        except _Unread as exc:
            gaps.append(str(exc))
        except (OSError, sqlite3.Error, ValueError) as exc:
            gaps.append(f"my records were not read ({type(exc).__name__})")
    if notes and not room:
        held, passed = _note_hits(root, query, bound, gaps)
    return Found(hits, outside + passed, held, gaps)


# --- the lines ----------------------------------------------------------------------------------------

def _n(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _record_line(store: Any, query: dw.WordQuery, hit: Hit) -> str:
    """One record: its kind, id, date and what it is now, the words around the match, and its reader."""
    record = store.interpret([store.get(hit.ident)], sources=False)[0]
    now = [_STATUS.get(str(record.get("status")), ""), "released" if record.get("released") else "",
           f"in a correction of it, {hit.fix}" if hit.fix else ""]
    return (f"{hit.kind} {hit.ident}, {hit.ts[:10] or 'undated'}" + "".join(f", {each}" for each in now if each)
            + f": «{dw.excerpt(query, hit.said, _EXCERPT)}»; memory_read(node_id='{hit.ident}')")


def _note_line(query: dw.WordQuery, note: NoteHit) -> str:
    start, end, text = note.sections[0]
    more = f", {len(note.sections)} sections hold the words, the first" if len(note.sections) > 1 else ""
    return (f"- knowledge note {note.topic} ({note.scope}{', archived' if note.archived else ''}), written {note.written[:10]}"
            f"{more}: «{dw.excerpt(query, text, _EXCERPT)}»; knowledge_read(topic={note.topic!r}, scope={note.scope!r}, "
            f"version='{note.revision}', start_char={start}, end_char={end})")


def _place_lines(root: Path, query: dw.WordQuery, found: Found) -> Iterator[Tuple[str, Callable[[], str]]]:
    """``(time, line)`` of each room and each note, unordered: a line is drawn only when it is shown."""
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.dialogue_provenance import RoomLabelResolver

    store, labels, rooms = ChronicleStore(root), RoomLabelResolver(root), {}  # type: ignore[var-annotated]
    for hit in found.records:
        rooms.setdefault(hit.room, []).append(hit)

    def line(room: str, hits: List[Hit]) -> str:
        name = labels.label({"chat_id": int(room)}) if room.lstrip("-").isdigit() else "imported retellings of no room"
        every = f"; all {len(hits)}: memory_read(words={list(query.items)!r}, room_id='{room}')" if len(hits) > 1 else ""
        return f"- {name}, room:{room}, {_n(len(hits), 'record')}: {_record_line(store, query, hits[0])}{every}"

    for room, hits in rooms.items():
        yield hits[0].ts, (lambda room=room, hits=hits: line(room, hits))
    for note in found.notes:
        yield note.written, (lambda note=note: _note_line(query, note))


def _counted(found: Found, bound: Optional[Bound]) -> str:
    rooms = len({hit.room for hit in found.records})
    said = [f"{_n(len(found.records), 'record')} in {_n(rooms, 'room')}"] if found.records else []
    said += [_n(len(found.notes), "knowledge note")] if found.notes else []
    text = " and ".join(said) or ("none in the part that was read" if found.gaps else "none")
    if bound is not None and found.outside:
        text += f" in these dates, {found.outside} at other times"
    return text + "".join(f"; {gap}" for gap in found.gaps)


def beside_messages(ctx: Any, root: Path, query: dw.WordQuery, *, room: Optional[int], order: str, count: int,
                    filters: Mapping[str, Any], voice: str) -> Tuple[str, str]:
    """``(a phrase for the header, the lines under the messages)`` of one ``chat_history(words=…)`` page."""
    transport = any(str(filters.get(key) or "").strip() for key in ("provider", "account_id", "conversation_id", "thread_id", "actor_id"))
    if voice or transport:  # these name whose messages: no record of mine answers them
        return "My own records and notes: not searched with " + ("voice" if voice else "a transport or actor filter"), ""
    words, where = list(query.items), {} if room is None else {"room_id": str(room)}
    records = readable(ctx, "memory_read", {"words": words, **where})
    notes = room is None and readable(ctx, "knowledge_read", {"topic": "index", "scope": "global"})
    if not records and not notes:
        return "My own records and notes: not read here, this work has no reader of them", ""
    bound = bound_of(filters)
    found = find(root, query, room="" if room is None else str(room), bound=bound, records=records, notes=notes)
    lines = (_room_lines(root, query, found, str(room)) if room is not None else
             [each for _ts, each in sorted(_place_lines(root, query, found), key=lambda pair: pair[0], reverse=True)])
    if order == "oldest":
        lines.reverse()
    shown = lines[:max(1, int(count))]
    call = f"memory_read(words={words!r}" + (f", room_id='{room}')" if room is not None else ")")
    rest = f"\n- {_n(len(lines) - len(shown), 'more line')}: {call}" if len(lines) > len(shown) and records else ""
    phrase = "My own records" + ("" if room is not None else " and notes") + f": {_counted(found, bound)}"
    return phrase, "\n\nIn what I wrote myself:\n" + "\n".join(line() for line in shown) + rest if shown else ""


def _room_lines(root: Path, query: dw.WordQuery, found: Found, room: str) -> List[Callable[[], str]]:
    from ouroboros.chronicle_store import ChronicleStore

    store = ChronicleStore(root)
    here = lambda hit: "" if hit.room == room else f"recorded in room:{hit.room} over rows of this one, "  # noqa: E731
    return [(lambda hit=hit: "- " + here(hit) + _record_line(store, query, hit)) for hit in found.records]


def listing(ctx: Any, root: Path, words: Any, start: int, limit: int, *, room_id: Any = None) -> str:
    """``memory_read(words=…)``: the whole list, by room and note, or one room's records a line each."""
    from ouroboros.tool_capabilities import result_window

    query = dw.parse(words)
    room = str(room_id).strip() if room_id is not None else ""
    if room and room != "legacy" and not room.lstrip("-").isdigit():
        raise ValueError(f"room_id {room!r} is not a room address: words reads one room by its chat id as text (or 'legacy'), "
                         "or every room without it")
    notes = readable(ctx, "knowledge_read", {"topic": "index", "scope": "global"})
    found = find(root, query, room=room, notes=notes, catch_up=True)
    lines = (_room_lines(root, query, found, room) if room else
             [each for _ts, each in sorted(_place_lines(root, query, found), key=lambda pair: pair[0], reverse=True)])
    head = (f"what I wrote with {json.dumps(list(query.items), ensure_ascii=False)}"
            + (f" in room:{room}" if room else " in every room" + ("" if notes else " (knowledge notes not read here)"))
            + f": {_counted(found, None)}; chat_history(words=…) finds the messages")
    return result_window(head, "\n".join(line() for line in lines), start, limit, lambda end: (
        f"memory_read(words={list(query.items)!r}" + (f", room_id='{room}'" if room else "") + f", start={end})"), _ORDER)
