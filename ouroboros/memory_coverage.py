"""A writer's coverage follows what it was shown whole or read (``memory_reading``'s record).

One floor for every writer and every kind (``sort_rows``, ``knows``): a record takes a row its author was shown
whole or read, a row of the author's own work (its own bound output) and the opening that work was delivered; a
finished work's task rows and established replies it takes through that work's gist when the gist was carried whole
(``record["gists"]``), the host's facts of a finished work with its end, both kept apart from the rows read;
everything else is left where it stood, and only a delegated author is kept from running work. ``bound`` applies it
to a page's covers and names what stayed open with its exact readers; ``restrict`` rebuilds covers over exactly what is kept; a telling sorts its own rows the same way
(``tools.chronicle_telling``). ``foldable`` names the records a delegated part may not fold because they are another
writer's.

``bound_delegated`` is the fallback writer's call: every row it gave Light whole is kept, none of running work and
no note. Behind the floor every writer passes ``owner_words``: which of my human's messages the record takes.
"""
from __future__ import annotations

from functools import cache
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, TypeVar

from ouroboros import chat_chain
from ouroboros.chat_chain import address_text, format_address
from ouroboros.chronicle_quotes import same_words
from ouroboros.chronicle_rules import current_revision, own_draft, refuse
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.memory_reading import ProjectChats, inside, needs_exact_span, read_revision, row_keys
from ouroboros.memory_sealing import in_view_over
from ouroboros.memory_view_account import kept_quotes


NOTES_LEFT = "notes not shown to this writer whole or read, or of running work"


class NotShown(ValueError):
    """A writer's covers hold nothing it may take: ``left`` what it did not read, ``standing`` and ``told`` as ``owner_words``."""

    def __init__(self, left: Mapping[str, Any], standing: Iterable[Any] = (), told: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__("covers name no row or note this writer was shown whole or read")
        self.left, self.standing, self.told = dict(left), list(standing), dict(told or {})


def _project_chats(root: Any) -> ProjectChats:
    """At most one reservation lookup per coverage operation, for ambiguous legacy intervals only."""
    @cache
    def read():
        from ouroboros.room_archive import registry_reservations
        from ouroboros.store import StoreError

        try:
            return registry_reservations(root)
        except StoreError:
            return None  # still allow recorded endpoints, exact reads, and rows that do not depend on reservations

    return read


def _shown_row(record: Mapping[str, Any], room: str, entry: Tuple[Any, Mapping[str, Any], int], lane: int,
               project_chat_ids: ProjectChats) -> bool:
    """A row the writer was shown whole or read: read exactly, my human's row by digest, or (a spoken row) inside a
    span its view drew whole (its own room's ``spans``; another conversation's words drawn whole, ``drawn``) or
    named by an event or thread message it was given. A task row stands in a view only as
    its task's line: it counts when read."""
    entry_room = (record.get("rooms") or {}).get(room) or {}
    if str(entry[0].get("row_sha256")) in (entry_room.get("shas") or ()):
        return True
    exact, pos = entry_room.get("exact") or {}, entry[2]
    for key in (("read", "spans", "drawn") if lane == 1 else ("read",)):
        if inside(exact.get(key) or (), pos):
            return True
        older = entry_room.get(key) or ()
        if inside(older, pos) and (inside(older, pos, endpoints_only=True)
                                   or not needs_exact_span(room, entry, project_chat_ids)):
            return True
    if lane != 1:
        return False
    event, keys = row_keys(entry[1])
    return bool(event) and event in (record.get("events") or ()) or bool(set(keys) & set(record.get("messages") or ()))


def bound_delegated(root: Any, record: Optional[Mapping[str, Any]], room: Any, covers: Dict[str, Any],
                    rows: List[Tuple[Dict[str, Any], Dict[str, Any], int]], lineage: Optional[Mapping[str, Any]] = None
                    ) -> Tuple[Dict[str, Any], List[Tuple[Any, Any, int]], Dict[str, Any]]:
    """``(covers, rows, left)``: of a writer's covers, the rows (each in its own room) and notes it was shown whole or
    read (``record``; None: the fallback writer, every row it gave was whole and it seals no note), never a row of
    running work (by the row's task, or by a running task a ``task_ids`` selector named). ``left`` names how many
    stayed open, why, and their first and last address. Nothing left raises ``NotShown``."""
    from ouroboros.dialogue_provenance import row_class
    from ouroboros.task_store import task_facts

    rooms = {sha: str(each) for each, refs in (covers.get("rooms") or {}).items() for sha in refs}
    notes = [ref for ref in covers.get("rows", ()) if str(ref).startswith("note:")]
    busy = set(task_facts(root, where="status=?", params=("running",))) if rows or notes else set()
    named = set((covers.get("request") or {}).get("task_ids") or ()) & busy
    projects = _project_chats(root)
    kept, unread, live = [], [], []
    for entry in rows:
        tasks = {str(entry[1].get(key) or "") for key in ("task_id", "root_task_id")} - {""}
        if tasks & busy or not tasks and named:
            live.append(entry)
        elif record is None or _shown_row(record, rooms.get(entry[0]["row_sha256"], str(room)), entry,
                                          row_class(entry[1], pos=entry[2], **(lineage or {}))["lane"], projects):
            kept.append(entry)
        else:
            unread.append(entry)
    store = ChronicleStore(root) if notes else None
    note_tasks = {ref: str((store.get(ref[5:]) or {}).get("task_id") or "") for ref in notes}
    held = [ref for ref in notes if record is not None and ref[5:] in (record.get("nodes") or ())
            and note_tasks[ref] not in busy]
    left = {reason: {"count": len(items), "from": chat_chain.format_address(items[0][0]),
                     "to": chat_chain.format_address(items[-1][0])}
            for reason, items in (("not shown to this writer whole or read", unread), ("running work", live)) if items}
    if len(held) < len(notes) and record is not None:
        left[NOTES_LEFT] = [r[5:] for r in notes if r not in held]
    if not kept and not held:
        raise NotShown(left)
    return restrict(covers, kept, notes=held, note_tasks=[note_tasks[ref] for ref in held]), kept, left


READ, GIST, ENDED, UNREAD, RUNNING = "read", "gist", "ended", "unread", "running"
UNREAD_LEFT, RUNNING_LEFT = "not shown to this writer whole or read", "running work"
_ReaderRow = TypeVar("_ReaderRow")
_Placed = Tuple[Any, Tuple[Any, Any, int]]  # (room, (address, row, stream position))


def order_reader_groups(root: Any, groups: Iterable[List[_ReaderRow]], *, position: Callable[[_ReaderRow], int]) -> None:
    """Order left-open reader bounds by physical coordinate, in one lookup for all multi-row groups."""
    from ouroboros.dialogue_positions import chat_coordinates

    multiple = [group for group in groups if len(group) > 1]
    coordinates = chat_coordinates(root, (position(row) for group in multiple for row in group))
    for group in multiple:
        group.sort(key=lambda row: coordinates[position(row)])


def bound(root: Any, record: Mapping[str, Any], author: Mapping[str, Any], room: Any, covers: Dict[str, Any],
          rows: List[Tuple[Dict[str, Any], Dict[str, Any], int]], lineage: Optional[Mapping[str, Any]] = None,
          opening: Iterable[str] = (), quotes: Iterable[Any] = (), told: Sequence[Any] = (), *, store=None,
          ) -> Tuple[Dict[str, Any], List[Tuple[Any, Any, int]], Dict[str, Any], List[Any]]:
    """``(covers, rows, left, words)``: a page's covers under the one read floor, whoever writes it, less my human's
    messages it neither quotes whole nor names (``words``: what ``owner_words`` left standing, its quotes, its fact).

    Kept: the rows ``sort_rows`` names read or taken with a finished work (those noted on the covers as
    ``through_gist``, as a telling notes them, never as rows read), each in its own room, and the notes the writer
    knows (``knows``). A delegated writer keeps no row or note of running work, a row without a task included when
    its ``task_ids`` selector named a running task. ``left`` names, by reason, how many rows stayed open, their
    first and last address and one exact reader a room; the notes left by id. Nothing kept raises ``NotShown``."""
    rooms = {sha: str(each) for each, refs in (covers.get("rooms") or {}).items() for sha in refs}
    placed = [(rooms.get(entry[0]["row_sha256"], str(room)), entry) for entry in rows]
    asked = [str(task) for task in (covers.get("request") or {}).get("task_ids") or ()]
    store = store or ChronicleStore(root)
    groups = sort_rows(
        root, record, author, placed, lineage, opening, store=store,
        selected={entry[0]["row_sha256"]: asked for entry in rows} if asked else None)
    free, *words = owner_words(root, author, lineage, groups[READ] + groups[GIST], quotes=quotes, told=told, store=store,
                               unread=groups[UNREAD])
    notes = [ref for ref in covers.get("rows", ()) if str(ref).startswith("note:")]
    tasks, _running = select_notes(store, record, author, [ref[5:] for ref in notes], lineage)
    held = [ref for ref in notes if ref[5:] in tasks]
    taken = {id(entry) for _room, entry in with_facts(groups, free, beside=bool(held))}
    kept = [entry for entry in rows if id(entry) in taken]
    left: Dict[str, Any] = {}
    reasons = ((UNREAD_LEFT, groups[UNREAD]), (RUNNING_LEFT, groups[RUNNING]))
    if covers.get("mode") in ("tasks", "conversation"):
        # Those selectors return stream order. Only their left-open readers need coordinate order.
        order_reader_groups(root, (items for _, items in reasons), position=lambda item: item[1][2])
    for reason, items in reasons:
        if items:
            by_room: Dict[str, List[Any]] = {}
            for where, entry in items:
                by_room.setdefault(where, []).append(entry)
            left[reason] = {"count": len(items), "from": chat_chain.format_address(items[0][1][0]),
                            "to": chat_chain.format_address(items[-1][1][0]),
                            "readers": [f"memory_read(room_id='{where}', rows=true, from='"
                                        f"{chat_chain.format_address(span[0][0])}', to='"
                                        f"{chat_chain.format_address(span[-1][0])}')" for where, span in by_room.items()]}
    if len(held) < len(notes):
        left[NOTES_LEFT] = [ref[5:] for ref in notes if ref not in held]
    if not kept and not held:
        raise NotShown(left, words[0], words[2])
    out = restrict(covers, kept, notes=held, note_tasks=list(tasks.values()))
    if through := told_through(record, groups):
        out["through_gist"] = through
    return out, kept, left, words


def with_facts(groups: Dict[str, Any], taken: List[_Placed], *, beside: bool) -> List[_Placed]:
    """The rows a record takes: ``taken`` and, beside them or a note or record it tells (``beside``), the host's facts of ended
    work (``ENDED``), which then leave ``UNREAD``. A record that tells nothing else takes none: that write is refused as before."""
    if not (taken or beside):
        groups[ENDED] = []
        return taken
    facts = set(map(id, groups[ENDED]))
    groups[UNREAD] = [placed for placed in groups[UNREAD] if id(placed) not in facts]
    return taken + groups[ENDED]


def told_through(record: Mapping[str, Any], groups: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """What a record notes of the rows it took with their finished work, never as rows read: how many through a gist and of
    which tasks, and under ``host_facts`` how many ``ENDED`` ones, each of their works with how it ended."""
    gists, facts = record.get("gists") or {}, groups[ENDED]
    if not (groups[GIST] or facts):
        return None
    through = {"count": len(groups[GIST]), "task_ids": sorted({task for _room, entry in groups[GIST] for task in (
        str(entry[1].get(key) or "") for key in ("task_id", "root_task_id", "parent_task_id")) if task in gists})}
    return {**through, "host_facts": {"count": len(facts), "works": {
        work: groups["ends"][work] for work in sorted({_work(entry[1]) for _room, entry in facts})}}} if facts else through


def _work(row: Mapping[str, Any]) -> str:
    return str(row.get("root_task_id") or row.get("task_id") or "")


def _wordless(row: Mapping[str, Any]) -> bool:
    """A host's row that holds nobody's words: a work is done, its counters, the runs it left. Any other may hold some: a gist,
    why I stopped a work or closed a question, what a pause was for, a draft that was saved. It waits until it is read."""
    return not row.get("wake_summary") and (
        row.get("type") == "custody_notice" or row.get("outcome_authority") == "pre_finalization_host_facts"
        or row.get("outcome_phase") == "done" and row.get("terminal_origin") != "host_salvage")


def _ended(root: Any, works: Iterable[str], *, store=None) -> Tuple[Dict[str, str], set]:
    """``({work: how it ended}, tasks not at an end)``: the works whose newest finish row names an end, but one the saved state
    of its task says goes on (it runs again, sleeps, is paused or held)."""
    from ouroboros.memory_inventory import terminal_rows
    from ouroboros.task_status import FINAL_STATUSES
    from ouroboros.task_store import task_facts

    works = set(works) - {""}
    ends = {str(meta["task_id"]): str(status) for _address, meta, _pos, status
            in terminal_rows(root, tasks=works, store=store)} if works else {}
    final = sorted(FINAL_STATUSES)
    live = set(task_facts(root, where=f"status NOT IN ({','.join('?' * len(final))})", params=final)) if ends else set()
    return {work: how for work, how in ends.items() if how in FINAL_STATUSES and work not in live}, live


def delegated(author: Mapping[str, Any]) -> bool:
    """A child or nanny writing under its own focus: a helper that is not the integrating mind."""
    from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES

    focus = author.get("focus") if isinstance(author.get("focus"), Mapping) else {}
    return author.get("kind") == "helper" and focus.get("role") in DELEGATED_FOCUS_ROLES


def sort_rows(root: Any, record: Mapping[str, Any], author: Mapping[str, Any],
              entries: Iterable[Tuple[str, Tuple[Dict[str, Any], Dict[str, Any], int]]],
              lineage: Optional[Mapping[str, Any]] = None, opening: Iterable[str] = (),
              selected: Optional[Mapping[str, Iterable[str]]] = None, *, store=None
              ) -> Dict[str, Any]:
    """Each ``(room, (address, row, pos))`` under one of four names, for any writer, and some of the last under a fifth:

    - ``running``: a row of running work, for a delegated writer only (as ``bound_delegated`` keeps it): by the
      row's own task, or, for a row that names no task (the opening a work was given, found through its binding),
      by a running task its ``task_ids`` selector named (``selected``: row digest -> those task ids). One rule for
      a page and a telling;
    - ``read``: shown whole or read (``_shown_row``); or a row of the writer's own work (its task, or a task under
      it, signed the row: its own bound output, never a person's words: my human's answer to the work's question is
      stored under the work's id before the work is delivered it); or the opening that work was delivered
      (``opening``: row digests);
    - ``gist``: a row of a finished work whose gist the writer was carried whole, at or before that gist: one that
      stands in a view only as its task's line, or a reply of mine the gist is established for. Never a row read, nor
      one another attempt of that work wrote (a Retry): that gist does not tell it;
    - ``unread``: the rest, a human row of such a work among them;
    - ``ended``: of these, the host's facts about a work that has ended (``ends`` says how) which hold nobody's words.
      Nobody retells them and no view draws them as rows, so nobody was ever shown one: they stayed open for good after all
      of their conversation had been told, and its line with them (``with_facts`` says where they go)."""
    from ouroboros.dialogue_provenance import row_class
    from ouroboros.memory_inventory import membership_facts, row_meta, rooms_of_row
    from ouroboros.project_completion_facts import recorded_attempt
    from ouroboros.task_store import task_facts

    entries, own, first = list(entries), str(author.get("task_id") or ""), set(opening)
    busy = set(task_facts(root, where="status=?", params=("running",))) if entries and delegated(author) else set()
    gists, out, facts = record.get("gists") or {}, {READ: [], GIST: [], UNREAD: [], RUNNING: []}, []
    projects, members = _project_chats(root), cache(lambda: membership_facts(root))
    for room, entry in entries:
        address, row, pos = entry
        tasks = [str(row.get(key) or "") for key in ("task_id", "root_task_id", "parent_task_id") if row.get(key)]
        cls = row_class(row, pos=pos, **(lineage or {}))
        attempt = recorded_attempt(row)  # of the row's own task; what either side does not record separates nothing
        told = next((gists[task] for task in tasks if task in gists and pos <= int(gists[task]["pos"]) and (
            attempt is None or task != row.get("task_id") or gists[task].get("finish_attempt", attempt) == attempt)), None)
        if busy.intersection(tasks) or not any(row.get(key) for key in ("task_id", "root_task_id")) and busy.intersection(
                (selected or {}).get(address.get("row_sha256"), ())):
            name = RUNNING
        elif ((own and own in tasks and cls["author"].get("kind") != "human") or address.get("row_sha256") in first
              or any(_shown_row(record, each, entry, cls["lane"], projects) for each in {room, *rooms_of_row(row_meta(row), members())})):
            name = READ  # in any room where it stands
        elif told is not None and (cls["lane"] != 1 or cls["author"].get("kind") == "ouroboros"
                                   and pos in (told.get("replies") or {}).get(room, ())):
            name = GIST
        else:
            name = UNREAD
        out[name].append((room, entry))
        if name == UNREAD and cls["lane"] != 1 and cls["author"].get("kind") == "host" and _wordless(row):
            facts.append(out[name][-1])
    ends, live = _ended(root, {_work(entry[1]) for _room, entry in facts}, store=store)
    return {**out, ENDED: [placed for placed in facts if _work(placed[1][1]) in ends and str(placed[1][1].get("task_id")) not in live],
            "ends": ends}


def message_code(address: Any) -> str:
    """The ``#…`` that ends a row's address, as ``told`` takes it."""
    return "#" + format_address(address).rpartition("#")[2]


def settled(root: Any, messages: Iterable[Tuple[Any, Any, int]], *, store=None) -> set:
    """Of my human's ``messages``, the ``message_code`` of those that a finish of mine named (``finish_task(told=…)``), read
    from the endings after the earliest message. Only that name closes: a stop, a forced or failed ending, or one that
    names nothing leaves them open, and of a work that ended more than once (a Retry) the last ending counts."""
    from ouroboros.memory_inventory import terminal_rows

    wanted = {message_code(address): pos for address, _row, pos in messages}
    named = {meta.get("task_id"): status == "completed" and meta["read_spans"].get("told") or () for _address, meta, _pos, status
             in terminal_rows(root, after_pos=min(wanted.values()) - 1, store=store)
             if isinstance(meta.get("read_spans"), Mapping)} if wanted else {}
    return wanted.keys() & {code for codes in named.values() for code in codes}


def knows(record: Mapping[str, Any], author: Mapping[str, Any], found: Mapping[str, Any]) -> bool:
    """Whether the writer was shown whole or read a chronicle record (``record["nodes"]``), or wrote it in this work."""
    signer = found.get("author") if isinstance(found.get("author"), Mapping) else {}
    return str(found.get("id")) in (record.get("nodes") or ()) or bool(author.get("task_id")) and (
        str(signer.get("task_id") or "") == str(author.get("task_id")))


def known_revision(reading: Mapping[str, Any], author: Mapping[str, Any], shown: Mapping[str, Any],
                   wanted: Any = None) -> Optional[str]:
    """The version the writer knows. Membership of an explicitly named revision is checked by the store."""
    ident = shown["id"]
    if not knows(reading, author, shown):
        return None
    fixes = shown.get("corrections") or ()
    versions = [ident, *(fix["id"] for fix in fixes)]
    through = versions.index(read_revision(reading, ident, versions) or ident)
    for fix in fixes[through:]:  # an author's own correction cannot prove an intervening peer's words
        if not knows(reading, author, fix):
            break
        through += 1
    if wanted not in versions or versions.index(wanted) <= through:
        return wanted or (reading.get("revisions") or {}).get(ident) or versions[through]
    return None


def select_notes(store: ChronicleStore, reading: Mapping[str, Any], author: Mapping[str, Any],
                 ids: Sequence[str], lineage: Optional[Mapping[str, Any]]) -> Tuple[Dict[str, str], set]:
    """A page or telling seals notes by id alone, so it must know each through its latest correction.
    Return the tasks of the notes taken and the ids left open for running work."""
    from ouroboros.task_store import task_facts

    if not ids:
        return {}, set()
    busy = set(task_facts(store.data_root, where="status=?", params=("running",))) if delegated(author) else set()
    tasks, running = {}, set()
    notes = [note for ident in ids if (note := store.get(ident)) is not None]
    for note in store.interpret(notes, sources=False):
        ident, revision = note["id"], note["revision"]
        if note["task_id"] in busy:
            running.add(ident)
        elif known_revision(reading, author, note, revision):
            tasks[ident] = note["task_id"]
            if isinstance(lineage, WriteLineage):
                lineage.note_revisions[ident] = revision
    return tasks, running


def foldable(store: Any, author: Mapping[str, Any], members: Iterable[Any], record: Mapping[str, Any]
             ) -> Tuple[List[str], List[str]]:
    """``(foreign, unshown)`` part members of a delegated writer: foreign ones are neither a legacy section nor its own
    draft (the mind's and other writers' records are the integrating mind's to fold); unshown ones are legacy
    sections it was neither shown whole nor read. Its own drafts count as held. A missing id is left to the store."""
    nodes, foreign, unshown = set(record.get("nodes") or ()), [], []
    for member in (str(m) for m in members):
        found = store.get(member)
        own = own_draft(author, found)
        if found is not None and found.get("kind") != "legacy" and not own:
            foreign.append(member)
        elif found is not None and not own and member not in nodes:
            unshown.append(member)
    return foreign, unshown


def restrict(covers: Dict[str, Any], kept: List[Tuple[Dict[str, Any], Dict[str, Any], int]], *,
             notes: Sequence[str] = (), note_tasks: Sequence[str] = ()) -> Dict[str, Any]:
    """Covers over exactly ``kept`` (``(address, row, pos)``, stored order) and the named notes (with their tasks):
    the rows, their bounds, tasks, times and stream span; a conversation's room map keeps only what is kept."""
    from ouroboros.chronicle_store import source_time_span

    shas = [entry[0]["row_sha256"] for entry in kept]
    out = {**covers, "rows": shas + list(notes), "note_ids": [str(n)[5:] for n in notes], "count": len(kept),
           "first": kept[0][0] if kept else None, "last": kept[-1][0] if kept else None,
           "task_ids": list(dict.fromkeys([*(str(e[1].get("task_id")) for e in kept if e[1].get("task_id")),
                                           *(task for task in note_tasks if task)]))}
    if kept:  # a notes-only page keeps the stream and time spans its notes were named with
        out.update(ts_span=source_time_span(e[1].get("ts") for e in kept), stream_span=[kept[0][2], kept[-1][2]])
    if isinstance(covers.get("rooms"), dict):
        held = set(shas)
        out["rooms"] = {room: [ref for ref in refs if ref in held or ref in notes]
                        for room, refs in covers["rooms"].items()}
        out["rooms"] = {room: refs for room, refs in out["rooms"].items() if refs}
    return out


class WriteLineage(dict):
    """One tool call's row lineage. Keep the selected note revisions and Place sender checks of every offer
    in a batch on that call's store, so the final check needs neither the room history nor a second store."""

    def __init__(self, store: ChronicleStore):
        from ouroboros.chronicle_import import row_lineage

        self.root, self.checked = store.data_root, {}
        self.note_revisions: Dict[str, str] = {}
        self.before = self._generation()
        super().__init__(row_lineage(self.root, store=store))
        store.coverage_refusal = self.coverage_refusal

    def _generation(self):
        from ouroboros.own_sends import own_sends_path
        from ouroboros.places import places_path
        from ouroboros.utils import file_identity

        def stamp(path):
            try:
                return file_identity(path.stat())
            except FileNotFoundError:
                return None
            except OSError:
                return object()  # cannot prove reuse

        return stamp(places_path(self.root)), stamp(own_sends_path(self.root))

    def coverage_refusal(self, db):
        """After the lock wait, compare only changed inputs. Never read the conversation again."""
        for ident, expected in self.note_revisions.items():
            if (current := current_revision(db, ident)) != expected:
                return refuse("revision_conflict", "A note changed. Nothing was written. Read it with "
                              f"memory_read(node_id='{ident}').", current_revision=current, conflict_ids=(ident,))
        if not self.checked or self.before == (current := self._generation()):
            return None
        from ouroboros.places import PlaceError, owner_confirmed_row, place_owner_accounts

        try:
            now = place_owner_accounts(self.root)
        except PlaceError:
            return refuse("revision_conflict", "Place accounts could not be checked. Nothing was written.")
        if any(owner_confirmed_row(row, now) != confirmed for row, confirmed in self.checked.values()):
            return refuse("revision_conflict", "A Place sender's confirmation changed. Nothing was written. Try again.")
        if current != self._generation():
            return refuse("revision_conflict", "Place accounts changed during the check. Nothing was written. Try again.")
        return None


def whose(row: Mapping[str, Any], pos: Optional[int], lineage: Mapping[str, Any]) -> str:
    """``his``: my human's message (``owner_speech``, a forward to Main too), and any person's in a messenger while the
    list of their accounts cannot be read; ``other``: a person's there, not confirmed as my human's; else ''."""
    from ouroboros.dialogue_provenance import owner_speech, recorded_person, row_class, row_provenance

    author = row_class(row, pos=pos, **lineage)["author"]
    place = row_provenance(row) == "place"
    person = place and recorded_person(author)
    if isinstance(lineage, WriteLineage) and (person or place and author.get("via") == "own_account"):
        lineage.checked[id(row)] = row, bool(author.get("owner_confirmed"))
    return ("his" if owner_speech(row, author, forwards=True) or person and "owner_accounts" not in lineage
            else "other" if person else "")


def open_words(root: Any, placed: Iterable[_Placed], lineage: Mapping[str, Any], *, every: bool = False, store=None) -> List[_Placed]:
    """My human's messages among ``placed`` that stand open in their room now (room None: in every room where they
    stand, which the chat they were written in need not be); with ``every``, sealed ones too."""
    from ouroboros.memory_inventory import membership_facts, open_candidate_rows, row_meta, rooms_of_row

    rooms, facts = {}, cache(lambda: membership_facts(root))
    for room, entry in placed:
        if whose(entry[1], entry[2], lineage) == "his":
            for each in [room] if room else sorted(rooms_of_row(row_meta(entry[1]), facts())):
                rooms.setdefault(each, []).append(entry)
    return [(room, entry) for room, entries in rooms.items()
            for entry in open_candidate_rows(root, room, entries, every=every, store=store)]


def untold(root: Any, offer: Mapping[str, Any], lineage: Mapping[str, Any], *, store=None) -> List[str]:
    """My human's messages an offer names or hides that no quote it shows holds whole, open now or not: it was written
    before they stood until told, or before their sender was confirmed. Taken, it would be all that is left of them."""
    from ouroboros.memory_inventory import _room_entries
    from ouroboros.memory_members import _rooms_of

    store = store or ChronicleStore(root)
    rows = [(room, judged(root, {"address": address, "text": ""})[1]) for room, refs in _rooms_of(offer).items()
            for address, *_facts in _room_entries(root, store, room) if address["row_sha256"] in refs]
    taken, _standing, _quotes, fact = owner_words(
        root, {}, lineage, rows, held=[ref["id"] for ref in (offer.get("over") or {}).get("tellings", ())],
        quotes=[*(offer.get("quotes") or ()), *kept_quotes(store, offer)], store=store)
    known = {id(each) for each in taken}
    return [*(format_address(each[1][0]) for each in rows if id(each) not in known),
            *(address_text(store.get(ident)["quotes"][n]["address"]) for ident, n in fact.get("kept", ()))]


def judged(root: Any, quote: Any) -> Tuple[str, Any, Optional[str]]:
    """``(address, entry, words)`` of the row a quote names, its own words where the quote holds it whole. No quote holds
    a row that is more than words (a press, a card's form, a card closed, a choice beside a comment, a file alone): only
    a name closes it. ``entry`` is None where no row stands there; whose row it is, ``whose`` says."""
    from ouroboros.answer_facts import answered_card_source, pressed_index
    from ouroboros.dialogue_provenance import quote_words

    try:
        row, found = chat_chain.resolve_row(root, quote["address"])
        if row is None:
            return address_text(quote["address"]), None, None
        card, typed = answered_card_source(row, root)[0], str(row.get("text") or "")
        more = (row.get("type") == "quiz_closed" or row.get("kind") == "card_input" or pressed_index(card) is not None
                or any(row.get(key) for key in ("text_placeholder", "card_press", "card_delivery", "corpus_answer"))
                or not (card or typed.strip()))
        return (chat_chain.format_address(found["address"]),
                (found["address"], row, chat_chain.stream_position_of(root, found["address"]) or 0),
                next((words.strip() for words in (() if more else (quote_words(row, root), typed)) if same_words(quote["text"], words)), None))
    except (KeyError, TypeError, ValueError):  # no address or no text: the store's own check refuses it
        return "", None, None


def owner_words(root: Any, author: Mapping[str, Any], lineage: Optional[Mapping[str, Any]], entries: Iterable[_Placed] = (),
                *, quotes: Iterable[Any] = (), told: Iterable[Any] = (), held: Iterable[str] = (),
                unread: Iterable[_Placed] = (), store=None) -> Tuple[List[_Placed], List[_Placed], List[Any], Dict[str, Any]]:
    """``(taken, standing, quotes, fact)``: every writer's one filter behind its read floor (owner, 22 Dec 2026). A
    record takes a message of my human's only when its quote holds it whole (stored as the row spells it) or I named it by
    its address or the ``#…`` that ends it: my own call in ``told``, or my finish of the work that held it (``settled``),
    whoever writes the record but the Light model, whose page takes none; ``standing``: the others open now. A helper names none. The records in ``held`` leave the view with this write: my human's whole quotes in view there stay beside it by
    reference (``kept``) unless quoted or named again; ``partial``: messages open nowhere whose last quote held a part."""
    def codes(addresses: Iterable[str]) -> set:
        return {code for address in addresses for code in (address, "#" + address.rpartition("#")[2])}

    @cache
    def shown(ident: str) -> List[Tuple[Any, ...]]:  # my human's quotes a record puts in view, its own or kept from below
        record = store.get(ident) or {}
        return [(quote["kept"], address, entry, words) for quote in (*({**quote, "kept": [ident, n]} for n, quote in enumerate(
                    record.get("quotes") or ())), *kept_quotes(store, record)) for address, entry, words in [judged(root, quote)]
                if address and (whose(entry[1], entry[2], lineage) == "his" if entry else quote.get("speaker") == "human")]  # gone: its label

    def why(name: str) -> str:
        found = [(None, entry) for entry in [judged(root, {"address": name, "text": ""})[1]] if entry and mine and name not in missed]
        for holder in store.row_holders({room: [entry[0]["row_sha256"]] for room, entry in open_words(
                root, found, lineage, every=True, store=store)}).values():
            return f"told already; if its quote still stands on {in_view_over(store, holder)}, a telling over that record names it"
        return ("a helper names none" if not mine else "not shown to me whole nor read" if name in missed else
                "no message of my human's open here; without over, only a whole address names one")

    store = store or ChronicleStore(root)
    lineage, mine, entries = lineage or {}, author.get("kind") == "mind", list(entries)
    names, said = [str(name).strip() for name in told], [(quote, *judged(root, quote)) for quote in quotes]
    his = [(format_address(entry[0]), room, entry) for room, entry in open_words(root, entries, lineage, every=True, store=store)]
    below = [each for ident in held for over in [in_view_over(store, ident)] for each in shown(ident) if over == ident or each[3] is not None
             and any(there[1] == each[1] and there[3] is not None for there in shown(over))]  # under another record: what that shows whole
    whole = {address for _quote, address, _entry, words in said if words is not None}
    named = {address for address in (*(each[0] for each in his), *(each[1] for each in below))
             if mine and codes([address]).intersection(names)}
    if (ask := [entry for address, _room, entry in his if address not in whole | named]) and author.get("writer") != "fallback_page":
        done = settled(root, ask, store=store)
        named |= {format_address(entry[0]) for entry in ask if message_code(entry[0]) in done}
    kept = {address: ref for ref, address, _entry, words in below if words is not None and address not in whole | named}
    parts = {address: entry for _ref, address, entry, _words in below if address not in whole | named | set(kept)}
    seen = open_words(root, ((None, entry) for entry in parts.values() if entry), lineage, store=store) if parts else ()
    loose = {address for address, _room, _entry in his} - whole - named
    standing, rooms = open_words(root, ((room, entry) for address, room, entry in his if address in loose), lineage, store=store), {}
    for room, entry in standing:
        rooms.setdefault(room, []).append(entry)
    order_reader_groups(root, rooms.values(), position=lambda entry: entry[2])
    used, missed = codes(named), codes(format_address(entry[0]) for _room, entry in unread)
    fact = {"quoted": len({each[0] for each in his} & whole), "named": sorted(named - whole),
            "open": {room: {"count": len(rows), "from": format_address(rows[0][0]), "to": format_address(rows[-1][0])}
                     for room, rows in rooms.items()},
            "unsure": bool(standing) and "owner_accounts" not in lineage,
            "others": sum(whose(entry[1], entry[2], lineage) == "other" for _room, entry in entries),
            "ignored": {name: why(name) for name in names if name not in used},
            "kept": list(kept.values()), "partial": sorted(set(parts) - {format_address(entry[0]) for _room, entry in seen})}
    return ([each for each in entries if format_address(each[1][0]) not in loose], standing,
            [quote if words is None else {**quote, "text": words} for quote, _address, _entry, words in said],
            {key: value for key, value in fact.items() if value})
