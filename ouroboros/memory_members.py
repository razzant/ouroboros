"""``memory_read(members=true)``: what stands under a room or a record, by the relations the chronicle records.

Descent through my tellings by ``RELATIONS`` and the record's ``_under_*`` reader. There is no common parent
or containment tree; a room is the place of its records and rows.

- **A room** (``room_id``): its acting tellings in publication order (``ChronicleStore.room_records`` and other
  rooms' acting seals via ``page_rows``), each with its home; then its withdrawn and candidate pages and parts,
  then untold rows. One ``memory_inventory.open_room_rows`` supplies maximal runs in reading order with bounds,
  count, period and speakers, no calendar bucket. The heading names its ``claims`` key ``room:<id>`` without a pointer.
- **A record** (``node_id``): what its own relation names, in its recorded order: a page's sealed rows as runs in
  each sealed room's reading order, recorded, found and missing counted per room, then its notes (a withdrawn page
  says it formerly sealed them); a part's members; an account's sources, each at the version it cites with what
  changed since (``ChronicleStore._source_state``); a selection's account and the records it replaces; a legacy
  section's range; a telling's rows as a page's, by room, then the records it holds and those it cites, each at the
  version it froze. A record with no such relation says so.

A run follows reading order; rows=true reads stored order, so `_readers` names maximal stored-contiguous slices,
one row apiece when a record's read has a gap. Following them returns exactly the run's rows. Bounds use
``chat_chain.reader_address``. For exact saved digests, bounds, recovery and copy choice see ``_read_sealed``;
``_sealed_facts`` names other copies, missing rows and read gaps.

A record line gives kind, id, status, author (``record_byline``), period, counts, corrections, fold and teller,
then its first sentence: a lead if ``metadata.lead_rule`` records it, otherwise ``(record opening, no lead)``.
Exact readers follow the line.

When the listed entries fit the tool's own page bound with room left, the next stored level is added whole, in
stored order, labelled as context. A level that does not fit remains behind its readers, never reduced to
"the important" entries. ``_filtered`` applies the words filter before paging, using a cited source's cited revision.

Passive: no activation or legacy import (``tools/chronicle._activated``); before activation the listing names that
unknown, never "no untold rows". Normal disposable index catch-up may run. ``chronicle_store.capture`` reads one
state per answer; a room's acting seals take one more index statement.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from math import inf
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Tuple

from ouroboros import chat_chain, memory_inventory
from ouroboros.chronicle_import import LEGACY_ROOM_ID, legacy_frontier, row_lineage
from ouroboros.chronicle_store import STORY_KINDS, ChronicleStore, capture, draft_signer, source_time_span
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
from ouroboros.dialogue_provenance import in_reading_order, rooms_read_by_time, row_author
from ouroboros.memory_coverage import STREAM_ORDER, ProjectChats, _project_chats, copy_admission_may_vary, retained_copy_positions
from ouroboros.store import StoreError
from ouroboros.text_sentences import first_sentence
from ouroboros.tool_capabilities import result_window

NO_LEAD = " (record opening, no lead)"  # the view's label (``memory_view._page_label``, ``_note_pointer``)
NOT_ACTIVATED = "chronicle not activated"
RELATIONS = {"page": "seals", "part": "folds", "account": "cites", "selection": "replaces", "legacy": "retells",
             "telling": "stands over"}
_FORMER = {"seals": "formerly sealed", "folds": "formerly folded", "stands over": "formerly stood over"}
_LISTED = (*STORY_KINDS, "telling")  # a room's acting tellings of every kind, in publication order
_SELECTORS = ("rows", "story", "owner_words", "source_ref", "after_seq", "revision", "task_id", "period", "from", "to")
_ORDER, _MAIN = "listed order", str(WEB_UI_CHAT_ID)  # Main's conversation is Main alone (``memory_view_conversations.conversation_of``)


def members_text(root: Path, members: bool, words: Any, start: int, limit: int, *, room_id: Any, node_id: Any,
                 others: Mapping[str, Any]) -> str:
    """``memory_read(members=true, …)``'s answer, after its own argument rules (ValueError: the tool's argument error)."""
    check_call(room_id=room_id, node_id=node_id, words=words, members=members, others=others)
    return read_members(root, room_id=room_id, node_id=node_id, start=start, limit=limit, words=words)


def check_call(*, room_id: Any, node_id: Any, words: Any, members: bool, others: Mapping[str, Any]) -> None:
    """The members call's own argument rules (ValueError): one address, no other mode, words only with members."""
    if not members:
        raise ValueError("words filters a members listing: memory_read(members=true, room_id=… or node_id=…, words=[…])")
    given = [name for name in _SELECTORS if others.get(name) not in (None, False, 0, "", [], {})]
    if given:
        raise ValueError(f"members=true is its own mode; it takes room_id or node_id, words and start, not {', '.join(given)}")
    room, node = room_id is not None and str(room_id).strip() != "", bool(str(node_id or "").strip())
    if room == node:
        raise ValueError("members=true needs one address: room_id=<chat id as text> (or 'legacy') for a room, "
                         "or node_id=<record id> for a record")
    if room and str(room_id).strip() != LEGACY_ROOM_ID and not str(room_id).strip().lstrip("-").isdigit():
        raise ValueError(f"room_id {str(room_id).strip()!r} is not a room address: members reads one room by its chat id "
                         "as text (or 'legacy')")
    if words is not None:  # the shared predicate's own rules (``dialogue_words.parse``) name a bad item
        from ouroboros.dialogue_words import parse

        parse(words)


def read_members(root: Path, *, room_id: Any = None, node_id: Any = None, start: int = 0, limit: int,
                 words: Optional[List[str]] = None) -> str:
    """One page of what stands under ``room_id`` or ``node_id`` (``check_call`` has passed)."""
    store = ChronicleStore(root)
    active = store.log_path.exists() and bool(store.activation())  # never ``ensure_activated``: a reader imports nothing
    room = str(room_id).strip() if room_id is not None and str(room_id).strip() != "" else None
    node = str(node_id or "").strip()
    if not active:
        head = (f"members of room:{room}" if room is not None else f"members of record {node}") + (
            f"; {NOT_ACTIVATED}: the one-time legacy import has not run, so "
            + ("this room's tellings and untold rows are unknown here, not none" if room is not None
               else "no record can be read") + "; a memory_read of a room or a record, or any chronicle_write, "
            "activates it")
        return result_window(head, "", 0, limit, lambda _end: "", _ORDER)
    with capture(root, tail="none"):  # one state of the chronicle for every line of the answer
        lister = _Lister(root, store)
        head, entries = lister.room(room) if room is not None else lister.node(node)
        shown = entries if words is None else _filtered(entries, words)
        if words is not None:
            told = [entry for entry in entries if entry.fields is not None]
            head += (f"; words: {sum(1 for entry in shown if entry.fields is not None)} of {len(told)} listed records "
                     "match in their own text or one correction (applied before paging); runs of rows are not filtered")
        text = "\n".join(entry.line for entry in shown)
        reader = f"room_id='{room}'" if room is not None else f"node_id='{node}'"
        also = f", words={words!r}" if words is not None else ""

        def resume(end: int) -> str:
            return f"memory_read(members=true, {reader}{also}, start={end})"

        if words is None and shown:  # the widest continuation line ``result_window`` may print for a one-page answer
            widest = len(f"chars {limit}–{limit} of {limit}; next_start={limit} ({_ORDER}); " + resume(limit))
            text += lister.context(shown, limit - len(head) - widest - 2 - len(text))
    return result_window(head, text, start, limit, resume, _ORDER)


def _filtered(entries: List["_Entry"], words: List[str]) -> List["_Entry"]:
    """The listed set under ``words``: a record stays when its own text or one correction under it matches, each
    field on its own (never its id, facts or readers), with an excerpt naming the field when the match is not in its
    printed opening; each room's runs of rows, whose words this listing never reads, become one search line; any
    other line stays."""
    from ouroboros.dialogue_words import excerpt, match_text, parse

    query, kept, runs = parse(words), [], {}
    for entry in entries:
        if entry.run is not None:
            if entry.run[1] not in runs:
                runs[entry.run[1]] = [entry.run[0], entry.run[1], []]
                kept.append(runs[entry.run[1]])
            runs[entry.run[1]][2].append(entry.run[2])
        elif entry.fields is None:
            kept.append(entry)
        elif hit := next(((name, text) for name, text in entry.fields if match_text(query, text)), None):
            opening = first_sentence(" ".join(str(entry.record.get("text") or "").split()))
            near = "" if hit[0] == "text" and match_text(query, opening) else excerpt(query, hit[1], 200)
            label = "excerpt" if hit[0] == "text" else f"excerpt ({hit[0]})"
            kept.append(_Entry(entry.line + (f"; {label}: «{near}»" if near else ""), entry.record, entry.fields))
    return [item if isinstance(item, _Entry) else _Entry(_search_line(words, *item)) for item in kept]


def _search_line(words: List[str], what: str, room: str, runs: List[List[memory_inventory.Entry]]) -> str:
    """One room's runs under ``words``: their count, and a word search of that room over their period (parsed times)."""
    rows = [meta for run in runs for _address, meta, _pos in run]
    span = source_time_span(meta.get("ts") for meta in rows)
    dates = f", date_from='{span['start']}', date_to='{span['end']}'" if span["start"] else ""
    from ouroboros.deadline_utils import parse_deadline_ts

    undated = sum(1 for meta in rows if parse_deadline_ts(meta.get("ts")) is None)  # empty or unreadable alike
    return (f"- {what} rows of room:{room}: {_n(len(rows), 'row')} in {_n(len(runs), 'run')}, not filtered by words "
            f"here (this listing reads no row's words); a word search of room:{room} over their period, which also "
            f"returns told rows of that period: chat_history(words={words!r}, room_id='{room}'{dates})"
            + (f"; {undated} of them {'carries' if undated == 1 else 'carry'} no readable time: chat_history(words="
               f"{words!r}, room_id='{room}') searches the room at every time" if undated else "")
            + "; the unfiltered listing prints each run's exact readers")


class _Entry:
    """One listed line; for a record the record itself and its own fields (what ``words`` judges: ``(name, text)``,
    its text and each correction); for a run of rows ``(what, room, run)``."""
    __slots__ = ("line", "record", "fields", "run")

    def __init__(self, line: str, record: Optional[Dict[str, Any]] = None,
                 fields: Optional[List[Tuple[str, str]]] = None,
                 run: Optional[Tuple[str, str, List[memory_inventory.Entry]]] = None):
        self.line, self.record, self.fields, self.run = line, record, fields, run


class _Lister:
    """The lines of one answer, read inside one capture of the chronicle."""

    def __init__(self, root: Path, store: ChronicleStore):
        self.root, self.store = root, store
        self.lineage = row_lineage(root)
        self._units: Optional[Dict[str, Any]] = None
        self._whole: Dict[str, Any] = {}  # this answer's reads: ``_read_sealed``'s rooms and spans, ``_first``

    # --- addresses ------------------------------------------------------------------------------------

    def room(self, room: str) -> Tuple[str, List[_Entry]]:
        head = (f"members of room:{room}: its acting tellings in publication order, then its untold rows as runs in "
                "the room's reading order")
        own = self.store.room_records(room, kinds=_LISTED)
        elsewhere = [page for ident in self._sealing_pages(room) - {record["id"] for record in own}
                     if (page := self.store.get(ident)) is not None]
        own.extend(record for record in self.store.interpret(elsewhere) if record.get("status") not in ("rejected", "candidate"))
        withdrawn = [record for record in self.store.interpreted(room, kinds=("page", "part", "telling"))
                     if record.get("status") in ("rejected", "candidate")]
        entries = self._record_entries(sorted(own, key=lambda record: record["sequence"]), here=room) + self._record_entries(withdrawn)
        if withdrawn:
            head += f"; {_n(len(withdrawn), 'withdrawn or candidate record')} of this room listed after the acting ones"
        if room == LEGACY_ROOM_ID:
            return head + "; the legacy room names no chat, so no row stands in it", entries
        frontier = legacy_frontier(self.store)
        if type(frontier.get("pos")) is not int:
            return head + "; untold rows unknown: the legacy frontier is not recorded", entries
        gaps: set = set()
        every: List[memory_inventory.Entry] = []
        try:
            runs: List[List[memory_inventory.Entry]] = []
            memory_inventory.open_room_rows(self.root, room, gaps=gaps, runs=runs, every=every)  # one read of the room
            index = _position_map(every)  # one map for this room read, passed to each of its runs
            apart = bool(gaps)  # a gap may hide a row between two observed ones: one reader per row
            keys = {chat_chain.row_slot(edge[1]) for run in runs for edge in _edges(run, every, index, apart)}
            # Each edge with the rows of its key the read holds: a key it holds whole answers from its one key read.
            first = _first(self.root, [entry for entry in every if chat_chain.row_slot(entry[1]) in keys], self._whole)
        except StoreError as exc:  # an interval still importing or unreadable is unknown, never "no untold rows"
            return head + f"; untold rows unknown: the dialogue store answered {type(exc).__name__}", entries
        if gaps:
            from ouroboros.room_appearances import GAP_DETAILS  # D15->D17 is lazy-only

            head += "".join(f"; incomplete: {GAP_DETAILS.get(kind, kind)}" for kind in sorted(gaps))
        head += (f"; untold rows: {sum(len(run) for run in runs)} in {_n(len(runs), 'run')}" if runs else
                 "; untold rows: none observed" if gaps else "; untold rows: none")
        return head, entries + [_Entry(self._run_line("untold", room, run, every, index, first, apart),
                                       run=("untold", room, run)) for run in runs]

    def _sealing_pages(self, room: str) -> set:
        """The pages that hold an acting seal of this room's rows: one statement over the index's ``page_rows``."""
        with self.store._index() as db:  # the snapshot keeps seals without their page; the index keeps both
            return {ident for (ident,) in db.execute("SELECT DISTINCT page_id FROM page_rows WHERE room=?", (room,))}

    def node(self, node_id: str) -> Tuple[str, List[_Entry]]:
        record = self.store.get(node_id)
        if record is None:
            raise ValueError(f"memory node {node_id} not found")
        record = self.store.interpret([record])[0]
        kind = record["kind"]
        head = f"members of {kind} {record['id']} (room:{record['room_id']})"
        if (relation := RELATIONS.get(kind)) is None:
            what = ("nothing stands under a note in the chronicle's relations; a page that seals it names it"
                    if kind == "note" else f"a {kind} has no members relation")
            return f"{head}: {what}; memory_read(node_id='{record['id']}') reads it", []
        if record.get("status") == "rejected":  # a withdrawn page or part holds nothing now: what it once named
            relation, head = _FORMER[relation], head + ", withdrawn"
        elif record.get("status") == "candidate":
            head += ", a candidate, not acting"
        what, entries = getattr(self, f"_under_{kind}")(record)
        return f"{head}: it {relation} {what}", entries

    # --- what each relation holds ---------------------------------------------------------------------

    def _under_page(self, record: Dict[str, Any]) -> Tuple[str, List[_Entry]]:
        entries: List[_Entry] = []
        notes: List[str] = []
        counted: List[str] = []
        for room, refs in _rooms_of(record).items():
            notes += [ref[5:] for ref in refs if str(ref).startswith("note:") and ref[5:] not in notes]
            wanted = {str(ref) for ref in refs if not str(ref).startswith("note:")}
            if not wanted:
                continue
            try:
                read = _read_sealed(self.root, self.store, record, room, wanted, self._whole)
            except StoreError as exc:  # an interval still importing or unreadable: named, never "no rows"
                counted.append(f"room:{room} {len(wanted)} recorded, not read ({type(exc).__name__})")
                entries.append(_Entry(f"- sealed rows of room:{room}: {_n(len(wanted), 'recorded row')} not read here: "
                                      f"the dialogue store answered {type(exc).__name__}"))
                continue
            runs = self._runs(read.stored, {entry[2] for entry in read.members})
            counted.append(f"room:{room} {len(wanted)} recorded, {len(wanted) - len(read.missing)} found, "
                           f"{len(read.missing)} missing")
            entries += [_Entry(self._run_line("sealed", room, run, read.stored, read.index, read.first,
                                              bool(read.gaps)), run=("sealed", room, run)) for run in runs]
            entries += [_Entry(f"- sealed rows of room:{room} {fact}") for fact in _sealed_facts(read)]
        found_notes = [note for ident in notes if (note := self.store.get(ident)) is not None]
        entries += self._record_entries(self.store.interpret(found_notes) if found_notes else [])
        return (f"rows ({'; '.join(counted) or 'none recorded'}) and {_n(len(notes), 'note')}: the rows as runs in "
                "each sealed room's reading order, then the notes"
                + (f"; {missing} sealed notes are not in this chronicle" if (missing := len(notes) - len(found_notes)) else ""), entries)

    def _under_part(self, record: Dict[str, Any]) -> Tuple[str, List[_Entry]]:
        ids = [str(ident) for ident in (record.get("covers") or {}).get("member_ids") or ()]
        return f"{_n(len(ids), 'record')}, in its recorded order", self._named(ids)

    def _named(self, ids: List[str]) -> List[_Entry]:
        """The records ``ids`` names, in that order; one that is not in this chronicle keeps its recorded id."""
        hits = [hit for ident in dict.fromkeys(ids) if (hit := self.store.get(ident)) is not None]
        listed = {entry.record["id"]: entry for entry in self._record_entries(self.store.interpret(hits) if hits else ())}
        return [listed[ident] if ident in listed else _Entry(f"- record {ident}: NOT in this chronicle; its words "
                                                            "cannot be read here") for ident in ids]

    def _under_telling(self, record: Dict[str, Any]) -> Tuple[str, List[_Entry]]:
        """Its rows as a page's (runs in each room's reading order, with their readers), then the records it holds
        and those it cites, each at the version it froze with what changed since."""
        rows, entries = self._under_page(record)
        over = record.get("over") if isinstance(record.get("over"), Mapping) else {}
        held = self._versions(over.get("tellings"), "holds", "telling")
        cited = self._versions(record.get("cite"), "cites", "telling")
        return (f"{rows}; then {_n(len(held), 'record')} it holds" + (f" and {_n(len(cited), 'record')} it cites, which "
                "keep their place" if cited else "") + ", each at the version it froze", entries + held + cited)

    def _under_account(self, record: Dict[str, Any]) -> Tuple[str, List[_Entry]]:
        entries = self._versions(record.get("sources"), "cites", "account")
        return f"{_n(len(entries), 'source version')}, in its recorded order; nothing sealed or folded", entries

    def _versions(self, refs: Any, verb: str, of: str) -> List[_Entry]:
        """Frozen record versions as interpreted (``ChronicleStore._source_state``): an account's sources, a
        telling's held and cited records, each with the revision frozen and what changed since."""
        sources = [src for src in refs or () if isinstance(src, Mapping)]
        entries = []
        for src in sources:
            cited = f"{verb} revision {src.get('revision')}" + (f" ({src['status']} then)" if src.get("status") and
                                                                src["status"] != "final" else "")
            found = None if src.get("missing") else self.store.get(str(src.get("id") or ""))
            if found is None:
                entries.append(_Entry(f"- source {src.get('kind')} {src.get('id')} (room:{src.get('room_id')}); {cited}; "
                                      "NOT in this chronicle: its words cannot be read here"))
                continue
            source = self.store.interpret([found])[0]
            fields: List[Tuple[str, str]] = []  # what words judge: the cited revision's text, never today's in its place
            known = bool(src.get("revision_known", True) and src.get("revision"))
            if known:
                try:
                    fields = self._fields(self.store.interpret([found], revision=str(src.get("revision")))[0])
                except ValueError:
                    known = False
            since = [f"later corrections not in this {of}: {', '.join(src['later_corrections'])}"
                     if src.get("later_corrections") else "",
                     "" if known else "that revision is not in this chronicle; its words cannot be judged here",
                     f"now {src['status_now']}" if src.get("status_now") and src.get("status_now") != src.get("status") else ""]
            reader = (f"memory_read(node_id='{src['id']}', revision='{src.get('revision')}')" if known
                      else f"memory_read(node_id='{src['id']}')")
            entries.append(_Entry(self._record_line(source, extra=[cited, *filter(None, since)], reader=reader),
                                  source, fields))
        return entries

    def _under_selection(self, record: Dict[str, Any]) -> Tuple[str, List[_Entry]]:
        ids = [str(ident) for ident in record.get("replaces") or ()]
        account = record.get("target_id")
        shown = "shows" if record.get("shown") else "withdraws"
        return (f"{_n(len(ids), 'record')}: it {shown} account {account} (memory_read(node_id='{account}')) in place of them",
                self._named(ids))

    def _under_legacy(self, record: Dict[str, Any]) -> Tuple[str, List[_Entry]]:
        raw = (record.get("covers") or {}).get("raw_range") or {}
        room = str(record["room_id"])
        if raw.get("status") != "exact" or not raw.get("pos"):
            return "a positional range of its room that is not established (raw_range unknown)", []
        unit, span = self._legacy_units().get(record["id"]), f"positions {raw['pos'][0]}–{raw['pos'][1]}"
        rows = (f"{unit.rows} rows of room:{room} in it, {unit.uncovered} not sealed by a page" if unit is not None
                else "its rows not counted")
        return f"{span} of the chat stream", [_Entry(f"- range: {span}; {rows}; {self._legacy_readers(room, *raw['pos'])}")]

    def _legacy_readers(self, room: str, lo: int, hi: int) -> str:
        """The readers of this room's own rows at positions ``lo``–``hi``, never the window's stored endpoints
        (another room's rows, or a copy whose row address reads another): the rows its room reader admits there, read
        with the room's rows of other positions between them as separators, one reader a stored-contiguous slice,
        each edge as a reader names that occurrence (a later copy by its ``copy:``)."""
        if not room.lstrip("-").isdigit():
            return "the legacy room names no chat"
        key = f"(legacy) {room} {lo}–{hi}"  # one window read an answer, under a name no room has
        if key not in self._whole:
            gaps, crossings = set(), set()
            try:
                stored = memory_inventory._room_entries(self.root, self.store, room, (lo, hi), gaps,
                                                        crossings=crossings)
            except StoreError as exc:
                return f"its rows unknown: the dialogue store answered {type(exc).__name__}"
            self._whole[key] = stored, [entry for entry in stored if entry[2] not in crossings], gaps
        stored, inside, gaps = self._whole[key]
        index, apart = _position_map(stored), bool(gaps)  # a gap may hide a row between two observed: one reader a row
        keys = {chat_chain.row_slot(edge[1]) for pair in _slices(inside, stored, index, apart) for edge in pair}
        first = _first(self.root, [entry for entry in stored if chat_chain.row_slot(entry[1]) in keys], self._whole)
        readers = _readers(room, inside, stored, index, first, apart) or [f"no row of room:{room} stands at these positions"]
        if gaps:
            from ouroboros.room_appearances import GAP_DETAILS  # D15->D17 is lazy-only
            readers += [f"incomplete: {GAP_DETAILS.get(kind, kind)}" for kind in sorted(gaps)]
        return "; ".join(readers)

    # --- lines ----------------------------------------------------------------------------------------

    def _record_entries(self, records: Iterable[Dict[str, Any]], *, here: str = "") -> List[_Entry]:
        records = list(records)
        from ouroboros.memory_view_account import told_by

        told = told_by(self.store, [record["id"] for record in records]) if records else {}
        return [_Entry(self._record_line(record, told=told.get(record["id"]) or "", here=here), record,
                       self._fields(record)) for record in records]

    def _fields(self, record: Mapping[str, Any]) -> List[Tuple[str, str]]:
        """What a record says, field by field: its own text, then each correction standing under it (as interpreted:
        at a cited revision, only those up to it)."""
        fixes = [fix for item in record.get("corrections") or () if (fix := self.store.get(str(item.get("id")))) is not None]
        return [("text", str(record.get("text") or "")), *((f"correction {fix['id']}", str(fix.get("text") or ""))
                                                          for fix in fixes)]

    def _record_line(self, record: Dict[str, Any], *, told: str = "", extra: Iterable[str] = (), reader: str = "",
                     here: str = "") -> str:
        kind, ident = record["kind"], record["id"]
        status = record.get("status")
        facts = [f"room:{record.get('room_id')}" if not here or str(record.get("room_id")) == here else
                 f"recorded in room:{record.get('room_id')}, seals rows of room:{here}",
                 {"draft": f"draft by {draft_signer(record.get('author'))}, not yet accepted", "accepted": "accepted draft",
                  "candidate": "candidate, not acting", "rejected": "withdrawn"}.get(str(status), ""),
                 f"by {memory_inventory.record_byline(record)}", self._period(record), _counts(record),
                 f"{_n(len(record['corrections']), 'correction')} under it (revision {record.get('revision')})"
                 if record.get("corrections") else "",
                 f"folded into part {record['folded_into']}" if record.get("folded_into") else "",
                 f"under my telling {record['held_by']}" if record.get("held_by") else
                 f"told in my story by account {told}" if told else "", _selected(record), *extra]
        meta = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
        words = first_sentence(" ".join(str(record.get("text") or "").split()))
        if meta.get("transfer") and words:  # a transfer's words are data, never a line of their own
            words = memory_inventory.quoted(words)
        opening = (f"«{words}»" if words else "(no words)") + ("" if "lead_rule" in meta else NO_LEAD)
        readers = [reader or f"memory_read(node_id='{ident}')"]
        if kind in RELATIONS:
            readers.append(f"under it: memory_read(members=true, node_id='{ident}')")
        return f"- {kind} {ident} [" + "; ".join(fact for fact in facts if fact) + f"] {opening}; " + "; ".join(readers)

    def _period(self, record: Dict[str, Any]) -> str:
        kind = record["kind"]
        if kind == "note":
            return f"written {memory_inventory.minute(record['ts'])}" if record.get("ts") else "date not recorded"
        if kind == "selection":
            return "period not recorded (a choice" + (f", made {memory_inventory.minute(record['ts'])})"
                                                      if record.get("ts") else ")")
        if kind == "page":
            return memory_inventory.period_text((record.get("covers") or {}).get("ts_span"))
        try:
            period = memory_inventory.record_period(self.store, record, self._legacy_units())
        except StoreError as exc:
            return f"period unknown ({type(exc).__name__})"
        return memory_inventory.period_text(period.span, period.note())

    def _legacy_units(self) -> Dict[str, Any]:
        if self._units is None:
            self._units = {unit.record_id: unit for unit in memory_inventory.legacy_units(self.store, self.root)}
        return self._units

    def _run_line(self, what: str, room: str, run: List[memory_inventory.Entry], stored: List[memory_inventory.Entry],
                  index: Mapping[int, int], first: set, apart: bool = False) -> str:
        ends = [chat_chain.reader_address(entry, first) for entry in (run[0], run[-1])]
        span = memory_inventory.period_text(source_time_span(meta.get("ts") for _address, meta, _pos in run))
        speakers = Counter(str(row_author(meta, pos=pos, **self.lineage).get("label") or "author not recorded")
                           for _address, meta, pos in run)
        named = ", ".join(f"{label} {count}" for label, count in speakers.most_common())
        return (f"- {what} rows of room:{room}: {_n(len(run), 'row')}, {span}; speakers: {named}; from {ends[0]} to "
                f"{ends[1]} in reading order; " + "; ".join(_readers(room, run, stored, index, first, apart)))

    # --- runs -----------------------------------------------------------------------------------------

    def _runs(self, entries: List[memory_inventory.Entry], members: set) -> List[List[memory_inventory.Entry]]:
        """The maximal consecutive runs of the rows at ``members`` (stream positions) among ``entries`` in their
        room's reading order."""
        ordered = in_reading_order(entries, rooms_read_by_time(self.root, (meta for _a, meta, _p in entries)),
                                   lambda entry: entry[1])
        runs: List[List[memory_inventory.Entry]] = []
        current: List[memory_inventory.Entry] = []
        for entry in [*ordered, None]:
            if entry is not None and entry[2] in members:
                current.append(entry)
                continue
            if current:
                runs.append(current)
                current = []
        return runs

    # --- context levels -------------------------------------------------------------------------------

    def context(self, listed: List[_Entry], room: int) -> str:
        """The next stored levels under the listed records, each added whole while it fits ``room``, else none of it."""
        def below_of(entries: List[_Entry]) -> List[_Entry]:
            return [entry for entry in entries if entry.record is not None and entry.record["kind"] in RELATIONS]

        added, level, parents = "", 2, below_of(listed)
        expanded = set()  # a record reached twice (a folded page listed beside its part) is expanded once
        while parents and room > 0:
            block, below, used = [], [], 0
            for parent in parents:
                if parent.record["id"] in expanded:
                    continue
                expanded.add(parent.record["id"])
                _relation, entries = getattr(self, f"_under_{parent.record['kind']}")(parent.record)
                if not entries:
                    continue
                lines = [f"under {parent.record['kind']} {parent.record['id']}:"] + ["  " + e.line for e in entries]
                used += sum(len(line) + 1 for line in lines)
                if used > room:
                    return added
                block += lines
                below += below_of(entries)
            if not block:
                return added
            text = (f"\ncontext, level {level}: what stands under the entries above, added whole because the page "
                    "bound fits it (not asked; its own readers page it)\n" + "\n".join(block))
            if len(text) > room:
                return added
            added, room, parents, level = added + text, room - len(text), below, level + 1
        return added


def _position_map(stored: List[memory_inventory.Entry]) -> Dict[int, int]:
    """Each row's place in one read of a room in stored order, by stream position: built once per read."""
    return {entry[2]: at for at, entry in enumerate(stored)}


def _slices(run: List[memory_inventory.Entry], stored: List[memory_inventory.Entry],
            index: Mapping[int, int], apart: bool = False) -> List[Tuple[Any, Any]]:
    """The run's maximal stored-contiguous slices, ``(first, last)`` rows in stored order: rows=true between
    each pair returns exactly those rows of the run, whatever the room's reading order (``index``: ``_position_map``
    of ``stored``). When the read names a gap (``apart``), a row it could not observe may stand between two it did,
    so each row is its own slice."""
    places = sorted(index[entry[2]] for entry in run if entry[2] in index)
    slices, begin = [], None
    for at, place in enumerate(places):
        begin = place if begin is None else begin
        if apart or at + 1 == len(places) or places[at + 1] != place + 1:
            slices.append((stored[begin], stored[place]))
            begin = None
    return slices


def _edges(run: List[memory_inventory.Entry], stored: List[memory_inventory.Entry],
           index: Mapping[int, int], apart: bool = False) -> List[memory_inventory.Entry]:
    """The rows a run's line names: its ends in reading order and each reader's bounds (``_slices``)."""
    return [run[0], run[-1], *(entry for pair in _slices(run, stored, index, apart) for entry in pair)]


def _readers(room: str, rows: List[memory_inventory.Entry], stored: List[memory_inventory.Entry],
             index: Mapping[int, int], first: set, apart: bool = False) -> List[str]:
    return [f"memory_read(room_id='{room}', rows=true, from='{chat_chain.reader_address(a, first)}', "
            f"to='{chat_chain.reader_address(b, first)}')" for a, b in _slices(rows, stored, index, apart)]


def _first(root: Path, entries: List[memory_inventory.Entry], whole: Dict[str, Any]) -> set:
    """``chat_chain.first_copies`` under the answer's own memo, kept in ``whole`` under a name no room has, so the
    records of one answer that share a time read each key once."""
    return chat_chain.first_copies(root, entries, whole.setdefault("(first copies)", {})) if entries else set()


class _Sealed(NamedTuple):
    """One record's rows of one room as ``_read_sealed`` read them back."""
    stored: List[memory_inventory.Entry]  # the room's rows read, in stored order: separators included
    index: Dict[int, int]  # ``_position_map`` of ``stored``, built once per read
    members: List[memory_inventory.Entry]  # the copy the record took of each recorded digest found (``_taken``)
    first: set  # the positions their row address reads back (``chat_chain.first_copies``): a reader names any other
    copies: Dict[str, List[int]]  # the other copies found, by why no reader here returns them
    missing: List[str]  # the recorded digests no member holds
    where: str  # where those were looked for
    gaps: set  # what the room's rows read so may lack (``chat_chain.room_rows``)


def _page_edge(root: Path, address: Mapping[str, Any], span: Any) -> Tuple[Optional[int], bool, bool]:
    """Recover a range edge as (coordinate or None, hint names its slot, span chose among several).
    Revisions keep coordinates and metadata: a differing digest must match its slot and the saved ordinal span to
    corroborate a fence, never membership. Ambiguous hints leave address resolution to another copy. The fallback
    writer recorded its segment's positions, which can differ from the copies it read."""
    from ouroboros import dialogue_positions, dialogue_store  # D15->D17 is lazy-only
    hint = address.get("hint") if isinstance(address.get("hint"), Mapping) else {}
    if type(seq := hint.get("seq")) is int:
        rows = dialogue_store.rows_at(root, "chat", [seq]).values()
    elif isinstance(gen := hint.get("gen"), str) and type(line := hint.get("line")) is int:
        rows = dialogue_store.legacy_candidates(root, gen, line)
    else:
        return None, False, False
    slot = {key: value for key, value in hint.items() if key not in ("seq", "gen", "line")}
    matches = {row.seq: current["row_sha256"] == address["row_sha256"] for row in rows
               if (current := chat_chain.row_address(row.row))["chat_id"] == address.get("chat_id")
               and current["ts"] == address.get("ts") and current["hint"] == slot}
    if len(matches) == 1 and any(matches.values()):
        return next(iter(matches)), True, False
    if not matches or not (isinstance(span, list) and len(span) == 2 and all(type(pos) is int for pos in span)):
        return None, bool(matches), False
    lo, hi = sorted(span)  # legacy range edges can be reversed; this is not an interior membership test
    inside = [seq for seq, order in dialogue_positions.ordinals_of(root, "chat", matches).items()
              if order.pos is not None and lo <= order.pos <= hi]
    return (inside[0], True, len(matches) > 1) if len(inside) == 1 else (None, True, False)


def _page_window(root: Path, covers: Mapping[str, Any], wanted: set
                 ) -> Tuple[Optional[Tuple[int, int]], bool, Tuple[Optional[int], Optional[int]], Tuple[bool, bool]]:
    """Return a physical window, whether resolved bounds fence it, individually proven edges (discard two reversed
    ones), and whether the span alone picked each edge. A disputed hint prevents a resolved fence (``_page_edge``);
    old ordinal spans may clip or reverse physical bounds."""
    first, last = covers.get("first"), covers.get("last")
    edges = (first,) if first == last else (first, last)
    proved = [_page_edge(root, edge, covers.get("stream_span"))
              if isinstance(edge, Mapping) and isinstance(edge.get("row_sha256"), str) else (None, False, False)
              for edge in edges]
    fences = not any(seq is None and named for seq, named, _picked in proved)
    (lower, _named, low), (upper, _also_named, high) = proved[0], proved[-1]
    if lower is not None and upper is not None and lower > upper:
        lower = upper = None
    window = (lower, upper + 1) if lower is not None and upper is not None and all(e["row_sha256"] in wanted for e in edges) else None
    return window, fences, (lower, upper), (low, high)


def _asked(root: Path, record: Mapping[str, Any], room: str) -> List[tuple]:
    """Ordered nonempty selectors (from, to, conversation, tasks, surely in room); absent room means the signed
    writer's room, except a place's signature can name the place instead. Main and each Project are standalone
    conversations; other rooms may share one. Unknown scope constrains a possible choice, never proves one."""
    def tasks(ids: Any) -> frozenset:
        return frozenset(str(t).strip() for t in ids if str(t or "").strip()) if isinstance(ids, (list, tuple)) else frozenset()

    focus = record["author"].get("focus") if isinstance(record.get("author"), Mapping) else None
    signed = str(focus.get("room_id") or "").strip() if isinstance(focus, Mapping) and not (
        focus.get("place_id") or focus.get("conversation_key")) else ""  # an assignment may name a place's room

    if record.get("kind") == "page":
        covers = record.get("covers") if isinstance(record.get("covers"), Mapping) else {}
        request = covers.get("request") if isinstance(covers.get("request"), Mapping) else {}
        own, mode = tasks(request.get("task_ids")) or tasks(covers.get("task_ids")), covers.get("mode")
        return ([(None, None, False, own, True)] if mode == "tasks" and own else
                [(None, request["to"], True, None, True)] if mode == "conversation" and request.get("to") else [])
    if record.get("kind") != "telling" or not isinstance(over := record.get("over"), Mapping):
        return []
    left, scope, requests = (over.get(key) for key in ("left", "scope", "request"))
    empty = {item.get("selector") for item in left.get("empty") or () if isinstance(item, Mapping)} if isinstance(left, Mapping) else set()
    asked = []
    for item in requests if isinstance(requests, list) else ():
        if not isinstance(item, Mapping) or not {"from", "to", "task_ids"} & item.keys() or json.dumps(item, ensure_ascii=False, sort_keys=True) in empty:
            continue  # notes, records and selections which took nothing
        seen = (str(item["room_id"]).strip() if item.get("room_id") is not None else "") or signed
        own, conversation = seen == room, bool(item.get("conversation"))
        if seen and not own:
            if not conversation:
                continue
            keys = (scope.get("conversations") or ()) if isinstance(scope, Mapping) else ()
            projects = memory_inventory.membership_facts(root).project_chat_ids or ()
            if any(r == _MAIN or f"project:{r}" in keys or r.lstrip("-").isdigit() and int(r) in projects for r in (seen, room)):
                continue  # either conversation is its own (conversation_of)
            # If both rooms contributed, their only recorded non-Project conversation can prove the related threads.
            own = isinstance(scope, Mapping) and {seen, room} <= set(scope.get("rooms") or ()) and len(
                places := [key for key in keys if key != "main" and not str(key).startswith("project:")]) == 1 and str(places[0]).count(":") == 2
        asked.append((None, None, False, tasks(item["task_ids"]), own) if item.get("task_ids") is not None else
                     (item.get("from"), item.get("to"), conversation, None, own))
    return asked


def _holds(tasks: frozenset, row: Mapping[str, Any]) -> Optional[bool]:
    """Whether a task selector over ``tasks`` held a row (``chronicle_task_coverage.task_rows``): every copy of their
    lineage; owner words where a binding the record does not keep ties them (None: every copy or none); no other work."""
    if tasks & {str(row.get(field) or "") for field in chat_chain._LINEAGE_FIELDS}:
        return True
    return None if tasks and str(row.get("direction") or "") == "in" else False


def _earliest(root: Path, whole: Dict[str, Any], row: Mapping[str, Any], seq: float, kept: Any = ()) -> float:
    """The earliest place the copy an address reads at ``seq`` may have stood when written: once a text was revised (``revise_text`` keeps a row's place, not its digest), the first row its key files before it but one that holds a digest of the record now (``kept``), as it did then."""
    from ouroboros import dialogue_store  # D15->D17 is lazy-only

    seqs = whole.get("(first copies)", {}).get("slots", {}).get(slot := chat_chain.row_slot(row), whole.get("(identity)", {}).get(slot))
    if seqs is not None and not any(other < seq and other not in kept for other in seqs):
        return seq  # nothing its key files stands before it: no look at the store
    if "(revised)" not in whole:  # under a name no room has: one look an answer
        whole["(revised)"] = bool(dialogue_store.meta(root, "chat_text_revision"))
    if whole["(revised)"] and seqs is None:  # each key's rows read once an answer, as ``_first``'s are
        seqs = whole.setdefault("(identity)", {})[slot] = [entry.seq for entry in dialogue_store.rows_by_identity(root, *slot)]
    return min((other for other in seqs or () if other < seq and other not in kept), default=seq) if whole["(revised)"] else seq


def _intervals(root: Path, room: str, asked: List[tuple], known: Dict[str, Any], whole: Dict[str, Any]) -> List[tuple]:
    """Possible and certain coordinate intervals. Open edges are unbounded. Each bound resolves once (``known``,
    seeded from rows read), then may move back via ``_earliest``; a missing bound could be anywhere. Reversed edges
    prove nothing. The certain interval runs from the latest possible start to the earliest possible end."""
    def at(edge: Any, where: Optional[str], end: float) -> Tuple[float, float]:
        if not edge:  # an empty edge is open, as its writer read it
            return end, end
        key = edge.strip() if isinstance(edge, str) else json.dumps(edge, sort_keys=True, default=str)
        if key not in known:
            try:
                if isinstance(edge, str) and edge.strip().startswith("copy:"):  # one place: it never moves
                    known[key] = (chat_chain._bound(root, edge, where),) * 2
                elif (found := chat_chain.resolve_row(root, edge))[0] is None:
                    raise chat_chain.RowAddressError(found[1])
                else:  # its row kept (``(raw)``): a wider read that holds more of the record moves its earliest place (``members``)
                    known.setdefault("(raw)", {})[key] = found[0], found[1]["seq"]
                    known[key] = _earliest(root, whole, found[0], found[1]["seq"], known.get("(kept)", ())), found[1]["seq"]
            except (chat_chain.RowAddressError, ValueError):
                known[key] = -inf, inf
        return known[key]

    held = []
    for low, high, conversation, *_rest in asked:  # a conversation's bound is a row of any of its rooms
        (lo, first), (last, hi) = at(low, room, -inf), at(high, None if conversation else room, inf)
        held.append((lo, hi, min(first, hi), last) if lo <= hi else (-inf, inf, inf, -inf))
    return held


def _unseen(root: Path, entries: List[memory_inventory.Entry], matched: List[memory_inventory.Entry], whole: dict) -> set:
    """The digests of ``matched`` whose key (``chat_chain.row_slot``) files a row the read ``entries`` lack, so a copy
    may lie outside the read, or one before it (``_earliest``). ``_first`` read each key's rows into the answer's memo."""
    keys, kept = whole.get("(first copies)", {}).get("slots", {}), {e[0]["hint"].get("seq") for e in matched}
    here = Counter(chat_chain.row_slot(row) for _, row, _ in entries)
    return {entry[0]["row_sha256"] for entry in matched
            if (filed := len(keys.get(slot := chat_chain.row_slot(entry[1]), ()))) > here[slot]
            or filed > 1 and _earliest(root, whole, entry[1], seq := entry[0]["hint"].get("seq", inf), kept) < seq}


def _choose(copies: List[memory_inventory.Entry], room: str, asked: List[tuple], intervals: List[tuple],
            at: Mapping[int, int], read: Optional[Tuple[int, int]], present: set, frontier: int, opened: set, open_tasks: set,
            may_open: set, possible_open_tasks: Optional[set], earlier: dict, projects: ProjectChats, unseen: set) -> Optional[memory_inventory.Entry]:
    """First provable selector wins; unproved selectors share a default room except conversations spanning rooms."""
    sha, room_taken = copies[0][0]["row_sha256"], False
    read, below, deferred, possible = read if sha in unseen else None, sha not in present, [], set()
    projected = copy_admission_may_vary(room, copies[0], projects)
    for (start, _end, conversation, tasks, own), (low, high, first, last) in zip(asked, intervals):
        stream = conversation or tasks is not None
        full_task = tasks is not None and possible_open_tasks is not None and not (tasks & possible_open_tasks)
        maybe_open = not (start or conversation or sha in opened or full_task)
        if maybe_open and sha not in may_open and (tasks is None or tasks & open_tasks):
            continue  # {to} requires openness; tasks fall back only if none were open
        floor = frontier if conversation else 0
        if (before := earlier.get(sha)) and (before[1] is None or before[1] >= floor) and low <= before[0] <= high:
            return None  # a possibly revised earlier occurrence could already have met this selector
        inside = [entry for entry in copies if entry[2] >= floor and low <= at[entry[2]] <= high
                  and (tasks is None or _holds(tasks, entry[1]) is not False)]
        if read is not None and (tasks is None or inside) and (  # a task selector holding none here holds none at all
                below and low < read[0] or (stream or not inside) and high > read[1]):
            return None
        if not inside:
            continue
        take = min(inside, key=lambda entry: entry[2]) if stream else inside[0]
        sure = take if first <= at[take[2]] <= last else None
        may_vary = projected and (stream or len(asked) > 1)
        task_holds = None if may_vary else True if tasks is None else _holds(tasks, take[1])
        if own and task_holds and not maybe_open:
            return sure if not possible or possible == {take[2]} else None
        if maybe_open or (task_holds is None if own else conversation or not room_taken):
            possible.update(entry[2] for entry in (inside if sure is None or may_vary else (take,)))
        room_taken = room_taken or not (own or conversation or maybe_open) and task_holds is True and sure is not None
        deferred.append(sure)
    return deferred[0] if deferred and len(possible) <= 1 else None


def _reaching(root: Path, covers: Mapping[str, Any], room: str, edges: tuple, picked: tuple, whole: dict) -> tuple:
    """A range page's ``edges``, each one the span alone chose moved out to the bound its request names: its writer
    read from there, as surely as its edges stood (``_intervals``)."""
    request = covers.get("request") if isinstance(covers.get("request"), Mapping) else {}
    if not (request.get("from") and request.get("to")) or request.get("task_ids") is not None:
        return edges
    [(*_may, lower, upper)] = _intervals(root, room, [(request["from"], request["to"], False, None, True)], {}, whole)
    if not -inf < lower <= upper < inf:  # a bound that no longer resolves, or one its edges no longer prove
        return edges
    return (min(edges[0], lower) if picked[0] and edges[0] is not None else edges[0],
            max(edges[1], upper) if picked[1] and edges[1] is not None else edges[1])


_SEARCHED = {(False, False): "anywhere in the room", (True, True): "between the record's first and last row",
             (True, False): "in the room from the record's first row on",
             (False, True): "in the room up to the record's last row"}  # by the edges a search keeps


def _read_sealed(root: Path, store: ChronicleStore, record: Mapping[str, Any], room: str, wanted: set,
                 whole: Dict[str, Any]) -> _Sealed:
    """Read exact digests and separators in the logical room, keeping `_page_window`'s proved fences.
    Recover clipped/reversed bounds by ordinal span or one room search per answer; `_taken` pins or reconstructs."""
    first, last, named = _bounds(record, room)
    span, gaps, rooms = _recorded_span(record), set(), _rooms_of(record)
    if span and len(rooms) > 1 and whole.get("(shared)", (None,))[0] != record["id"]:
        whole["(shared)"] = record["id"], Counter(ref for refs in rooms.values() for ref in set(refs))
    shared = whole["(shared)"][1] if span and len(rooms) > 1 else {}
    covers = record.get("covers") or {}
    range_page = record.get("kind") == "page" and isinstance(covers, Mapping) and covers.get("mode") in ("range", "open_to")
    asked, known = _asked(root, record, room), {}
    window, fences, edges, picked = _page_window(root, covers, wanted) if range_page else (None, False, (None, None), (False, False))
    proof = [(-inf if edges[0] is None else edges[0], inf if edges[1] is None else edges[1])] if edges != (None, None) else []
    bound = (record.get("metadata") or {}).get("terminal_after_pos")
    bound = bound.get(room) if isinstance(bound, Mapping) else bound
    def members(entries: List[memory_inventory.Entry], settled: bool, proven: Iterable[tuple] = (), *, ordinal_read=False) -> tuple:
        matched = [entry for entry in entries if entry[0]["row_sha256"] in wanted and (span is None or span[0] <= entry[2] <= span[1])]
        firsts, choice = _first(root, matched, whole), None
        end = bound if type(bound) is int and max((entry[2] for entry in matched), default=bound) <= bound else None
        named_here = {a["row_sha256"]: pos for a, _, pos in matched if span and pos in span
                      and shared.get(a["row_sha256"], 0) <= 1} | named  # span ends prove an occurrence only for its sole room
        unseen = _unseen(root, entries, matched, whole) if asked and matched and not settled else set()
        # Contested: a row the record names no copy of stands twice, where its address does not read, or maybe unseen.
        count = Counter(entry[0]["row_sha256"] for entry in matched)
        asking = bool(asked and matched and (settled or any((sha := entry[0]["row_sha256"]) not in named_here and (
            count[sha] > 1 or entry[2] not in firsts or sha in unseen) for entry in matched)))  # recovery keeps
        if matched and (proven or asking):  # only coordinates inside an interval proven, not between two
            from ouroboros.dialogue_positions import chat_coordinates  # D15->D17 is lazy-only

            ends = (entries[0], entries[-1]) if asking and not settled else ()
            # The rows read that a selector's edge names give its coordinate before any edge is resolved alone.
            edges = {edge.strip() for low, high, *_ in asked for edge in (low, high) if isinstance(edge, str)}
            named_rows = ([entry for entry in entries if chat_chain.format_address(entry[0]) in edges
                           or f"copy:{entry[2]}#{entry[0]['row_sha256']}" in edges]
                          if asking and edges and "intervals" not in known else [])
            at = chat_coordinates(root, [entry[2] for entry in (*matched, *ends, *named_rows)])
            if asking:  # an edge's earliest place depends on which rows hold the record's digests: on a wider read, anew
                heads, kept, raw = _first(root, named_rows, whole), {at[entry[2]] for entry in matched}, known.setdefault("(raw)", {})
                raw.update((chat_chain.reader_address(entry, heads), (entry[1], at[entry[2]])) for entry in named_rows if entry[2] in heads)
                known.update((chat_chain.reader_address(entry, heads), (at[entry[2]],) * 2) for entry in named_rows if entry[2] not in heads)
                if known.get("(kept)") != kept:  # the edges' intervals anew; the rows each address files, once (``_earliest``)
                    known["(kept)"] = kept
                    known.update((key, (_earliest(root, whole, row, seq, kept), seq)) for key, (row, seq) in raw.items())
                    known["intervals"] = _intervals(root, room, asked, known, whole)
                proven = known["intervals"]
                if settled:  # a missing edge cannot displace the sole recorded digest in an uncontested slot
                    from ouroboros.dialogue_store import ROW_SHA_KEY  # D15->D17 is lazy-only
                    slots = whole["(first copies)"]["slots"]
                    unseen = {a["row_sha256"] for a, row, _ in matched if gaps or ROW_SHA_KEY in row
                              or not (seqs := slots.get(chat_chain.row_slot(row))) or not kept.issuperset(seqs)}
                frontier = legacy_frontier(store).get("pos", 0) if any(not a[0] for a in asked) else 0
                frontier = frontier if type(frontier) is int else 0
                visible = [(a, row, pos) for a, row, pos in entries if pos >= frontier and (end is None or pos <= end)]
                opened = {a["row_sha256"] for a, _, pos in visible if not span or pos <= span[1]}
                late = {a["row_sha256"] for a, _, pos in visible if span and pos > span[1]}
                unseen.update(late)
                lineage = chat_chain._LINEAGE_FIELDS
                open_tasks = {str(row[field]) for _, row, pos in matched if pos >= frontier for field in lineage if row.get(field)}
                # A missing ordinal may have moved out of the room since publication.
                observed = len({pos for _, _, pos in visible}) if ordinal_read and not gaps else 0
                complete = end is not None and (end < frontier or observed == end - frontier + 1)
                possible_open_tasks = ({str(row[field]) for _, row, _ in visible for field in lineage if row.get(field)}
                                       if complete and all(row.get("direction") != "in" for _, row, _ in visible) else None)
                may_open = unseen.copy() if gaps and not complete else late
                if not (complete or gaps) and any(not start and not conv for start, _, conv, *_ in asked):
                    probe_refs = unseen - opened - late - named_here.keys()
                    probe = {e[0]["row_sha256"]: e for e in matched if e[0]["row_sha256"] in probe_refs}
                    if probe:  # ask for that digest, not just another row filed at its time
                        may_open |= chat_chain.held_from(root, room, probe.values(), 0, start_pos=frontier, end_pos=end)
                moved = {sha: seq for a, row, pos in matched if (sha := a["row_sha256"]) in unseen and sha not in named_here
                         and (seq := _earliest(root, whole, row, at[pos], kept)) < at[pos]}
                positions = ({a["hint"].get("seq"): pos for a, _, pos in entries if span is None or span[0] <= pos <= span[1]}
                             if moved else {})
                earlier = {sha: (seq, positions.get(seq)) for sha, seq in moved.items() if not settled or seq in positions}
                choice = (room, asked, proven, at, (at[ends[0][2]], at[ends[1][2]]) if ends else None,
                          {a["row_sha256"] for a, _, pos in matched if pos in firsts}, frontier,
                          opened, open_tasks, may_open, possible_open_tasks, earlier, whole.setdefault("(project chats)", _project_chats(root)), unseen)
            matched = [entry for entry in matched if any(low <= at[entry[2]] <= high for low, high, *_ in proven)]
        named_here.update(retained_copy_positions(root, room, matched, named_here, whole, span=span, end=end,
                          refs=rooms.get(room) if span and record.get("kind") == "telling" else None,
                          limits=proven, fences=() if any(picked) else proof, gaps=gaps, conversation_page=covers.get("mode") == "conversation"))
        return (*_taken(matched, firsts, named_here, settled, choice), firsts)

    stored, index = [], None
    where = "within the record's stored row bounds" if window else "between the record's first and last row"
    try:
        if window or (first is not None and last is not None):
            bounds = {"lower": window[0], "upper": window[1]} if window else {"from_addr": first, "to_addr": last}
            stored = list(chat_chain.iter_room_rows(root, room, gaps=gaps, **bounds))
    except (chat_chain.RowAddressError, ValueError):  # an address bound that no longer resolves
        if window:
            raise

    # A resolved window fences an address-only range's interior; without one, each proven edge bounds this read.
    fenced = window is not None or (fences and bool(stored))
    held, copies, firsts = members(stored, fenced, [] if window is not None else proof)
    if not fenced and {entry[0]["row_sha256"] for entry in held} != wanted:
        key = f"(span) {room}" if span is not None else room  # keep one bounded recovery and one full search per room
        if key not in whole or whole[key][0] != span:
            lacks: set = set()
            limits = (span[0], span[1] + 1) if span is not None else (0, None)
            entries = memory_inventory._room_entries(root, store, room, limits, lacks, crossings=set() if span else None)
            whole[key] = span, entries, _position_map(entries), lacks
        _span, stored, index, read_gaps = whole[key]
        gaps |= read_gaps
        where = f"at the record's positions {span[0]}–{span[1]}" if span else _SEARCHED[edges[0] is not None, edges[1] is not None]
        held, copies, firsts = members(stored, True, proof, ordinal_read=span is not None)
        bounds = known.get("intervals") or _intervals(root, room, asked, known, whole)
        if bounds and any(all(abs(pair[n]) < inf for pair in bounds) for n in (0, 1)):
            where = "within the range its request names"
    if any(picked) and len(held) < len(wanted) and (reach := _reaching(root, covers, room, edges, picked, whole)) != edges:
        more: set = set()
        rows = list(chat_chain.iter_room_rows(root, room, lower=reach[0] or 0,
                                              upper=None if reach[1] is None else reach[1] + 1, gaps=more))
        if len((again := members(rows, True))[0]) > len(held):
            stored, index, (held, copies, firsts) = rows, None, again
            gaps, where = gaps | more, "within the range its request names"
    return _Sealed(stored, _position_map(stored) if index is None else index, held, firsts, copies,
                   sorted(wanted - {entry[0]["row_sha256"] for entry in held}), where, gaps)


def _taken(matched: List[memory_inventory.Entry], first: set, named: Mapping[str, Optional[int]], settled: bool,
           choice: Optional[tuple] = None) -> Tuple[List[memory_inventory.Entry], Dict[str, List[int]]]:
    """Keep stored order. Per digest, honor an explicit pin even if missing, else reapply the request if contested,
    else take the first readable copy (earliest found on a settled read). Group other copies by why they stay out."""
    found: Dict[str, List[memory_inventory.Entry]] = defaultdict(list)
    taken, copies = set(), defaultdict(list)
    for entry in matched:
        found[entry[0]["row_sha256"]].append(entry)
    for sha, entries in found.items():
        take = (next((entry for entry in entries if entry[2] == named[sha]), None) if sha in named else
                _choose(entries, *choice) if choice and (len(entries) > 1 or entries[0][2] not in first or sha in choice[-1])
                else next((entry for entry in entries if entry[2] in first), entries[0] if settled else None))
        why = ("a row address reads the row's first copy" if take is not None and take[2] in first else
               "the recorded evidence identifies another occurrence" if named.get(sha) is not None else
               "the recorded evidence does not distinguish the original occurrence")
        taken |= {take[2]} if take is not None else set()
        copies[why].extend(entry[2] for entry in entries if entry is not take)
    return ([entry for entry in matched if entry[2] in taken],
            {why: sorted(places) for why, places in copies.items() if places})


def _recorded_span(record: Mapping[str, Any]) -> Optional[Tuple[int, int]]:
    """The least and greatest stream position of a record's rows where its write kept them: a telling's
    ``over.scope.stream_span``, a task or conversation page's ``covers.stream_span``. Older range and open_to spans
    name only edge ordinals, which can clip or reverse physical order, so they never filter members."""
    covers = record.get("covers")
    scope = ((record.get("over") or {}).get("scope") if record.get("kind") == "telling" else
             covers if isinstance(covers, Mapping) and covers.get("mode") in STREAM_ORDER else None)
    span = scope.get("stream_span") if isinstance(scope, Mapping) else None
    ok = isinstance(span, list) and len(span) == 2 and all(type(pos) is int for pos in span) and span[0] <= span[1]
    return (span[0], span[1]) if ok else None


def _sealed_facts(read: _Sealed) -> List[str]:
    """What of a room's recorded rows its readers do not return: other copies, rows not found, a gap of the read."""
    facts = [(f"at position {places[0]}: a copy of a recorded row" if len(places) == 1 else
              f"at positions {', '.join(map(str, places))}: copies of recorded rows")
             + f", which no reader here returns: {why}" for why, places in read.copies.items()]
    if read.missing:
        facts.append(f"not found {read.where}: {_n(len(read.missing), 'recorded row')}: "
                     + ", ".join(ref[:12] for ref in read.missing))
    if read.gaps:
        from ouroboros.room_appearances import GAP_DETAILS  # D15->D17 is lazy-only

        details = {**GAP_DETAILS, **chat_chain.ROOM_RULE_GAPS}
        facts.append("may be incomplete here: " + "; ".join(details.get(kind, kind) for kind in sorted(read.gaps)))
    return facts


def sealed_readers(root: Path, store: ChronicleStore, record: Mapping[str, Any], room: str, refs: Iterable[Any],
                   whole: Dict[str, Any]) -> Optional[Tuple[float, str]]:
    """``(the first position found, the readers)`` of the rows ``record`` seals in ``room`` (``_read_sealed``):
    each stored slice's exact reader, then what those do not return; None for a room of notes alone."""
    wanted = {str(ref) for ref in refs if not str(ref).startswith("note:")}
    if not wanted:
        return None
    try:
        read = _read_sealed(root, store, record, room, wanted, whole)
    except StoreError as exc:
        return inf, f"{_n(len(wanted), 'recorded row')} not read here: the dialogue store answered {type(exc).__name__}"
    return (min((entry[2] for entry in read.members), default=inf), "; ".join(
        _readers(room, read.members, read.stored, read.index, read.first, bool(read.gaps)) + _sealed_facts(read)))


def _counts(record: Mapping[str, Any]) -> str:
    covers = record.get("covers") if isinstance(record.get("covers"), Mapping) else {}
    kind = record.get("kind")
    if kind == "page":
        notes = len(covers.get("note_ids") or ())
        return f"seals {_n(covers.get('count', 0), 'row')}" + (f" and {_n(notes, 'note')}" if notes else "")
    if kind == "part":
        return f"folds {_n(len(covers.get('member_ids') or ()), 'record')}"
    if kind == "account":
        return f"cites {_n(len(record.get('sources') or ()), 'source version')}"
    if kind == "selection":
        shown = "shows" if record.get("shown") else "withdraws"
        return f"{shown} account {record.get('target_id')}, replaces {len(record.get('replaces') or ())}"
    if kind == "telling":
        over = record.get("over") if isinstance(record.get("over"), Mapping) else {}
        refs = [str(ref) for held in (over.get("rooms") or {}).values() for ref in held]
        return (f"stands over {_n(sum(not ref.startswith('note:') for ref in refs), 'row')} of "
                f"{_n(len(over.get('rooms') or {}), 'room')} and {_n(len(over.get('tellings') or ()), 'record')}")
    if kind == "legacy":
        raw = covers.get("raw_range") if isinstance(covers.get("raw_range"), Mapping) else {}
        return (f"retells positions {raw['pos'][0]}–{raw['pos'][1]}" if raw.get("status") == "exact" and raw.get("pos")
                else "retells a range not established")
    return {"gap": "a torn line of the chronicle's journal",
            "note": f"task {record.get('task_id') or 'not recorded'}"}.get(str(kind), "")


def _rooms_of(page: Mapping[str, Any]) -> Dict[str, Any]:
    """The row refs a page seals, by room: a conversation page's ``covers.rooms``, any other page's own room; a
    telling's ``over.rooms``."""
    if page.get("kind") == "telling":
        return dict((page.get("over") or {}).get("rooms") or {})
    covers = page.get("covers") if isinstance(page.get("covers"), Mapping) else {}
    rooms = covers.get("rooms")
    return dict(rooms) if isinstance(rooms, Mapping) else {str(page.get("room_id")): covers.get("rows") or []}


def _bounds(record: Mapping[str, Any], room: str) -> Tuple[Any, Any, Dict[str, int]]:
    """The first and last row a record seals in ``room``, as it recorded them, and the copies it names (digest ->
    stream position: of a row its selection held twice, or whose row address reads another copy): a page's
    ``covers``, a telling's ``over.scope.rooms``; ``(None, None, {})`` reads the room whole (a telling from before
    that fact)."""
    telling = record.get("kind") == "telling"
    scope = (record.get("over") or {}).get("scope") if telling else None
    held = (((scope.get("rooms") or {}).get(room) if isinstance(scope, Mapping) else None) if telling
            else record.get("covers"))
    if not isinstance(held, Mapping):
        return None, None, {}
    copies = held.get("copies") if isinstance(held.get("copies"), Mapping) else {}
    return (held.get("from" if telling else "first"), held.get("to" if telling else "last"),
            {str(sha): pos for sha, pos in copies.items() if type(pos) is int})


def _n(count: Any, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def _selected(record: Mapping[str, Any]) -> str:
    """An account's acting selection, the record that shows it in my story or withdraws it; '' for other kinds."""
    if record.get("kind") != "account":
        return ""
    chosen = record.get("selection") if isinstance(record.get("selection"), Mapping) else None
    return ("never selected, so not in my story" if chosen is None else
            f"{'shown' if chosen.get('shown') else 'withdrawn'} by selection {chosen.get('id')} "
            f"(memory_read(members=true, node_id='{chosen.get('id')}'))")
