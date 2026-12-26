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
- **What a time bound means.** A record written inside it, or one that stands over rows of it. A note has only the text
  it holds now, so the end leaves none out and one last written before the beginning is out. Both are counted apart.
- **What it costs.** One pass over the stored texts, a page of records at a time, each page its own short read, so no
  publisher waits behind it: a plain substring test first, then the predicate. No index of its own and no cache.

It activates nothing and imports nothing. A chronicle that is absent, not activated or not current, and a shelf or a
note that could not be read, are said as gaps, never as "no matches". Whose reader may be printed is the caller's
question (``readable``): an actor without that very call gets neither text nor count.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Tuple

import yaml

from ouroboros import dialogue_words as dw

KINDS = ("telling", "page", "part", "account", "note", "legacy", "mark")
_ACTS = ("correction", "decision", "mark_release")  # what says how a record stands now
_PAGE = 500  # records one short read takes: a publisher never waits behind the whole pass
_WAIT = 0.25  # seconds a read beside messages gives a publisher's commit; a longer one is a gap there
_EXCERPT = 240  # as a message's excerpt (``dialogue_recall.EXCERPT_CHARS``)
_ORDER = "newest first"
_STATUS = {"draft": "a helper's draft, not yet accepted", "candidate": "offered, not accepted", "rejected": "withdrawn"}
_SQL = ("SELECT sequence, id, kind, room, target, json_extract(body,'$.ts'), json_extract(body,'$.text'), "
        "json_extract(body,'$.author.kind'), json_extract(body,'$.metadata.candidate'), json_extract(body,'$.accepted'), "
        "json_extract(body,'$.covers.ts_span'), json_extract(body,'$.covers.raw_range.ts_span'), "
        "json_extract(body,'$.over.scope.ts_span'), coalesce(json_type(body,?1), json_type(body,?2)) FROM records WHERE ")


class Hit(NamedTuple):
    """One record whose text or one correction holds the words: ``said`` is that field, ``fix`` its correction's id;
    ``state`` is what the record is now, where that is not simply acting."""
    sequence: int
    ident: str
    kind: str
    room: str
    ts: str
    said: str
    state: str = ""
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
    outside: int  # records that hold the words but fall outside the bound
    notes: List[NoteHit]
    older: int  # notes that hold them, last written before the bound begins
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


_UNKNOWN = "chronicle not activated: my records are unknown here, not none"


@contextmanager
def _open(store: Any, catch_up: bool, *, any_offset: bool = False) -> Iterator[sqlite3.Connection]:
    """One short read. Beside messages it locks and writes nothing and waits for no more than a commit (``catch_up``
    false): an index that is behind or busy is a gap there. ``any_offset``: a pass that has begun reads on while others
    publish."""
    from ouroboros.store import acquisition_budget

    with nullcontext() if catch_up else acquisition_budget(_WAIT):
        current = store._current(probe_lock=catch_up, any_offset=any_offset)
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


def _record_hits(root: Path, query: dw.WordQuery, room: str, bound: Optional["Bound"], catch_up: bool
                 ) -> Tuple[List[Hit], int, List[str]]:
    from ouroboros.chronicle_store import ChronicleStore

    store = ChronicleStore(root)
    if not store.log_path.exists():
        raise _Unread(_UNKNOWN)
    with _open(store, catch_up) as db:
        if not store._state(db, "activation", None):
            raise _Unread(_UNKNOWN)
        newest = int(db.execute("SELECT coalesce(max(sequence),0) FROM records").fetchone()[0])
        lost = int(db.execute("SELECT count(*) FROM records WHERE kind='gap' AND id LIKE 'journal-gap-%'").fetchone()[0])
    # A record made elsewhere covers this room by its own words, acting or not: a page's or a telling's rooms.
    maybe, kinds, over = _maybe(query), (*KINDS, *_ACTS), [f'$.{key}.rooms."{room}"' for key in ("covers", "over")]
    rows, fixes, accepted, released = {}, {}, {}, set()  # type: ignore[var-annotated]
    for after in range(0, newest, _PAGE):
        with _open(store, catch_up, any_offset=True) as db:
            page = db.execute(_SQL + f"sequence>? AND sequence<=? AND kind IN ({','.join('?' * len(kinds))}) ORDER BY sequence",
                              (*over, after, min(after + _PAGE, newest), *kinds)).fetchall()
        for row in page:
            kind, target = row[2], str(row[4])
            if kind == "decision":
                accepted[target] = bool(row[9])  # the last one stands
            elif kind == "mark_release":
                released.add(target)
            elif _holds(query, maybe, row[6]):
                if kind == "correction":
                    fixes.setdefault(target, []).append(row)
                elif kind != "mark" or row[7] != "host":
                    rows[row[1]] = row
    others = [target for target in fixes if target not in rows]  # found by a correction alone
    for at in range(0, len(others), _PAGE):
        with _open(store, catch_up, any_offset=True) as db:
            rows.update((row[1], row) for row in db.execute(
                _SQL + "id IN (SELECT value FROM json_each(?))", (*over, json.dumps(others[at:at + _PAGE]))).fetchall())
    inside, outside = [], 0
    for sequence, ident, kind, where, _target, ts, text, author, candidate, _accepted, *spans, covers in rows.values():
        if room and where != room and not covers:
            continue
        under = fixes.get(ident, ())
        if bound is not None and not bound.takes([ts, *(fix[5] for fix in under)], spans):
            outside += 1
            continue
        status = "" if kind not in ("page", "part", "telling") else ("accepted" if accepted[ident] else "rejected") if (
            ident in accepted) else store.undecided({"author": {"kind": author}, "metadata": {"candidate": candidate}})
        own = kind in KINDS and _holds(query, maybe, text)
        inside.append(Hit(sequence, ident, kind, where, str(ts or ""), text if own else under[-1][6],
                          _STATUS.get(status, "released" if ident in released else ""), "" if own else under[-1][1]))
    gaps = [f"{_n(lost, 'stretch', 'es')} of my chronicle's journal could not be read"] if lost else []
    return sorted(inside, reverse=True), outside, gaps


class Bound(NamedTuple):
    """The caller's time bound: ``has(ts)`` tests one time; ``first``/``last`` are its ends as given ("" for open)."""
    has: Callable[[Any], bool]
    first: str
    last: str

    def takes(self, written: Iterable[Any], spans: Iterable[Optional[str]]) -> bool:
        """A record written or corrected inside, or one over rows of it: an end inside, or the bound within its span."""
        from ouroboros.memory import chat_history_period

        if any(self.has(ts) for ts in written):
            return True
        for start, end in ((span.get("start"), span.get("end")) for span in map(json.loads, filter(None, spans))):
            if start and end and (self.has(start) or self.has(end) or any(
                    chat_history_period({"date_from": start, "date_to": end})(edge) for edge in (self.first, self.last) if edge)):
                return True
        return False


def bound_of(filters: Mapping[str, Any]) -> Optional[Bound]:
    from ouroboros.memory import chat_history_period

    given = {key: str(filters.get(key) or "") for key in ("date_from", "date_to")}
    has = chat_history_period(given)
    return None if has is None else Bound(has, given["date_from"], given["date_to"])


# --- the pass over the notes --------------------------------------------------------------------------

def _shelves(root: Path, gaps: List[str]) -> Iterator[Any]:
    from ouroboros.knowledge import resolve_knowledge_address
    from ouroboros.memory_reader import _project_dirs

    yield resolve_knowledge_address(root, "index", "global")
    try:
        projects = _project_dirs(root)[0]
    except OSError:
        gaps.append("the shelves of my Projects were not read")
        return
    for project in projects:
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

    from ouroboros.knowledge import GLOBAL_ADDRESS_TOPICS, _navigation_descriptor, _shelf_addresses

    maybe, found, outside, unread = _maybe(query), [], 0, 0
    since = bound_of({"date_from": bound.first}) if bound is not None and bound.first else None
    for shelf in _shelves(root, gaps):
        skipped: List[Any] = []
        try:
            for address, topic, _resolved in _shelf_addresses(shelf, gaps=skipped) or ():
                if shelf.scope != "global" and address.topic in GLOBAL_ADDRESS_TOPICS:
                    continue  # an old Project's copy: every reader of that name opens the global note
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
            hits, outside, gaps = _record_hits(root, query, room, bound, catch_up)
        except _Unread as exc:
            gaps.append(str(exc))
        except (OSError, sqlite3.Error, ValueError) as exc:
            gaps.append(f"my records were not read ({type(exc).__name__})")
    if notes and not room:
        held, passed = _note_hits(root, query, bound, gaps)
    if room:
        gaps.append("knowledge notes are searched only without room_id")
    return Found(hits, outside, held, passed, gaps)


# --- the lines ----------------------------------------------------------------------------------------

def _n(count: int, noun: str, plural: str = "s") -> str:
    return f"{count} {noun}{'' if count == 1 else plural}"


def _record_line(query: dw.WordQuery, hit: Hit) -> str:
    """One record: its kind, id, date and what it is now, the words around the match, and its reader."""
    now = [hit.state, f"in a correction of it, {hit.fix}" if hit.fix else ""]
    return (f"{hit.kind} {hit.ident}, {hit.ts[:10] or 'undated'}" + "".join(f", {each}" for each in now if each)
            + f": «{dw.excerpt(query, hit.said, _EXCERPT)}»; memory_read(node_id='{hit.ident}')")


def _note_line(query: dw.WordQuery, note: NoteHit) -> str:
    start, end, text = note.sections[0]
    more = f", {len(note.sections)} sections hold the words, the first" if len(note.sections) > 1 else ""
    return (f"- knowledge note {note.topic} ({note.scope}{', archived' if note.archived else ''}), written {note.written[:10]}"
            f"{more}: «{dw.excerpt(query, text, _EXCERPT)}»; knowledge_read(topic={note.topic!r}, scope={note.scope!r}, "
            f"version='{note.revision}', start_char={start}, end_char={end})")


def _place_lines(root: Path, query: dw.WordQuery, found: Found, dated: bool = False) -> List[Callable[[], str]]:
    """A line of each room and of each note, newest first; a line is drawn only when it is shown. The room's own reader
    also lists what is recorded elsewhere over its rows, and knows no dates."""
    from ouroboros.dialogue_provenance import RoomLabelResolver

    labels, rooms = RoomLabelResolver(root), {}  # type: ignore[var-annotated]
    for hit in found.records:
        rooms.setdefault(hit.room, []).append(hit)
    chats = {room: int(room) for room in rooms if re.fullmatch(r"-?[0-9]+", room)}
    labels.warm(chats.values())

    def line(room: str, hits: List[Hit]) -> str:
        name = labels.label({"chat_id": chats[room]}) if room in chats else (
            "imported retellings of no room" if room == "legacy" else "no chat of this address")
        every = f"; {'at any date' if dated else 'all'}: memory_read(words={list(query.items)!r}, room_id='{room}')" if len(hits) > 1 else ""
        return f"- {name}, room:{room}, {_n(len(hits), 'record')}: {_record_line(query, hits[0])}{every}"

    lines = [(hits[0].ts, lambda room=room, hits=hits: line(room, hits)) for room, hits in rooms.items()]
    lines += [(note.written, lambda note=note: _note_line(query, note)) for note in found.notes]
    return [each for _ts, each in sorted(lines, key=lambda pair: pair[0], reverse=True)]


def _room_lines(query: dw.WordQuery, found: Found, room: str) -> List[Callable[[], str]]:
    here = lambda hit: "" if hit.room == room else f"recorded in room:{hit.room} over rows of this one, "  # noqa: E731
    return [(lambda hit=hit: "- " + here(hit) + _record_line(query, hit)) for hit in found.records]


def _counted(found: Found, bound: Optional[Bound]) -> str:
    """The counts, with what the dates left out: a record is of its time, a note only reads as it does now."""
    rooms, dated = len({hit.room for hit in found.records}), bound is not None
    said = [f"{_n(len(found.records), 'record')} in {_n(rooms, 'room')}" + (" in these dates" if dated else "")
            + (f", {found.outside} at other times" if found.outside else "")] if found.records or found.outside else []
    said += [_n(len(found.notes), "knowledge note") + (" as they read now" if dated else "")
             + (f", {found.older} last written before these dates" if found.older else "")] if found.notes or found.older else []
    text = " and ".join(said) or ("none in the part that was read" if found.gaps else "none")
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
    if room is None and not (records and notes):
        found.gaps.append(f"my {'knowledge notes' if records else 'records'} were not read here, this work has no reader of them")
    lines = _room_lines(query, found, str(room)) if room is not None else _place_lines(root, query, found, bound is not None)
    if order == "oldest":
        lines.reverse()
    shown, call = lines[:max(1, int(count))], f"memory_read(words={words!r}" + (f", room_id='{room}')" if room is not None else ")")
    rest = f"\n- {_n(len(lines) - len(shown), 'more line')}: " + (call if records else "a larger count shows them") if len(lines) > len(shown) else ""
    phrase = "My own records" + ("" if room is not None else " and notes") + f": {_counted(found, bound)}"
    return phrase, "\n\nIn what I wrote myself:\n" + "\n".join(line() for line in shown) + rest if shown else ""


def listing(ctx: Any, root: Path, words: Any, start: int, limit: int, *, room_id: Any = None) -> str:
    """``memory_read(words=…)``: the whole list, by room and note, or one room's records a line each."""
    from ouroboros.tool_capabilities import result_window

    query = dw.parse(words)
    room = str(room_id).strip() if room_id is not None else ""
    records = readable(ctx, "memory_read", {"words": list(query.items), **({"room_id": room} if room else {})})
    notes = readable(ctx, "knowledge_read", {"topic": "index", "scope": "global"})
    found = find(root, query, room=room, records=records, notes=notes, catch_up=True)
    found.gaps.extend(f"my {half} were not read here, this work has no reader of them" for half, read in (
        ("records", records), ("knowledge notes", notes or bool(room))) if not read)
    lines = _room_lines(query, found, room) if room else _place_lines(root, query, found)
    head = (f"what I wrote with {json.dumps(list(query.items), ensure_ascii=False)} in " + (f"room:{room}" if room else "every room")
            + f": {_counted(found, None)}; chat_history(words=…) finds the messages")
    return result_window(head, "\n".join(line() for line in lines), start, limit, lambda end: (
        f"memory_read(words={list(query.items)!r}" + (f", room_id='{room}'" if room else "") + f", start={end})"), _ORDER)
