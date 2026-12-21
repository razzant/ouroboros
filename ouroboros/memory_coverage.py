"""A writer's coverage follows what it was shown whole or read (``memory_reading``'s record).

One floor for every writer and every kind (``sort_rows``, ``knows``): a record takes a row its author was shown
whole or read, a row of the author's own work (its own bound output) and the opening that work was delivered; a
finished work's task rows and established replies it takes through that work's gist when the gist was carried whole
(``record["gists"]``), kept apart from the rows read; everything else is left where it stood, and only a delegated
author is kept from running work. ``bound`` applies it to a page's covers and names what stayed open with its reader
ranges; ``restrict`` rebuilds covers over exactly what is kept; a telling sorts its own rows the same way
(``tools.chronicle_telling``). ``foldable`` names the records a delegated part may not fold because they are another
writer's.

``bound_delegated`` is the fallback writer's call: every row it gave Light whole is kept, none of running work and
no note.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from functools import cache
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, TypeVar

from ouroboros.chronicle_rules import own_draft
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
from ouroboros.memory_reading import ProjectChats, inside, needs_exact_span, row_keys


NOTES_LEFT = "notes not shown to this writer whole or read, or of running work"
RowEntry = Tuple[Dict[str, Any], Dict[str, Any], int]
RoomEntry = Tuple[str, RowEntry]


class NotShown(ValueError):
    """A writer's covers hold no row or note it was shown whole or read: ``left`` names what stayed open."""

    def __init__(self, left: Mapping[str, Any]) -> None:
        super().__init__("covers name no row or note this writer was shown whole or read")
        self.left = dict(left)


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
    from ouroboros import chat_chain
    from ouroboros.dialogue_provenance import row_class
    from ouroboros.task_store import task_facts

    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.chronicle_task_coverage import selected_tasks

    rooms = {sha: str(each) for each, refs in (covers.get("rooms") or {}).items() for sha in refs}
    notes = [ref for ref in covers.get("rows", ()) if str(ref).startswith("note:")]
    busy = set(task_facts(root, where="status=?", params=("running",))) if rows or notes else set()
    named = busy.intersection(selected_tasks((covers.get("request") or {}).get("task_ids") or ()))
    projects = _project_chats(root)
    classified = []
    for entry in rows:
        where = rooms.get(entry[0]["row_sha256"], str(room))
        tasks = {str(entry[1].get(key) or "") for key in ("task_id", "root_task_id")} - {""}
        if tasks & busy or not tasks and named:
            name = RUNNING
        elif record is None or _shown_row(record, where, entry,
                                          row_class(entry[1], pos=entry[2], **(lineage or {}))["lane"], projects):
            name = READ
        else:
            name = UNREAD
        classified.append((name, where, entry))
    groups = _representatives(root, classified)
    kept, unread, live = ([entry for _where, entry in groups[name]] for name in (READ, UNREAD, RUNNING))
    store = ChronicleStore(root) if notes else None
    note_tasks = {ref: str((store.get(ref[5:]) or {}).get("task_id") or "") for ref in notes}
    held = [ref for ref in notes if record is not None and ref[5:] in (record.get("nodes") or ())
            and note_tasks[ref] not in busy]
    first = chat_chain.first_copies(root, [entry for items in (unread, live) if items for entry in (items[0], items[-1])])
    left = {reason: {"count": len(items), "from": chat_chain.reader_address(items[0], first),
                     "to": chat_chain.reader_address(items[-1], first)}
            for reason, items in ((UNREAD_LEFT, unread), (RUNNING_LEFT, live)) if items}
    if len(held) < len(notes) and record is not None:
        left[NOTES_LEFT] = [r[5:] for r in notes if r not in held]
    if not kept and not held:
        raise NotShown(left)
    return restrict(covers, kept, notes=held, note_tasks=[note_tasks[ref] for ref in held], root=root,
                    selected=rows), kept, left


READ, GIST, UNREAD, RUNNING = "read", "gist", "unread", "running"
_COVERAGE_RANK = {name: index for index, name in enumerate((RUNNING, READ, GIST, UNREAD))}
UNREAD_LEFT, RUNNING_LEFT = "not shown to this writer whole or read", "running work"
STREAM_ORDER = ("tasks", "conversation")  # the page selectors whose rows come in stream order, not coordinate order
_ReaderRow = TypeVar("_ReaderRow")


def order_reader_groups(root: Any, groups: Iterable[List[_ReaderRow]], *, position: Callable[[_ReaderRow], int]) -> None:
    """Order rows by physical coordinate, in one lookup for all multi-row groups."""
    from ouroboros.dialogue_positions import chat_coordinates

    multiple = [group for group in groups if len(group) > 1]
    coordinates = chat_coordinates(root, (position(row) for group in multiple for row in group))
    for group in multiple:
        group.sort(key=lambda row: coordinates[position(row)])


def reader_ends(root: Any, rows: Sequence[Tuple[Any, Any, int]], *, ordered: bool) -> Tuple[Any, Any, List[int]]:
    """``(first, last, stream_span)`` of rows ``(address, row, pos)``: the first and last by physical coordinate, the
    bounds rows=true reads them back within, and their least and greatest stream position. A resumed import can give
    an earlier coordinate a later position, so neither order stands for the other; ``ordered`` rows come in coordinate
    order already (a range or open_to read)."""
    ends = list(rows)
    if not ordered:
        order_reader_groups(root, [ends], position=lambda entry: entry[2])
    return ends[0][0], ends[-1][0], [min(entry[2] for entry in rows), max(entry[2] for entry in rows)]


LEFT_RANGE = "Reader ranges may include rows outside the selection."
_Group = TypeVar("_Group")


def left_ranges(root: Any, selected: Iterable[RoomEntry], groups: Mapping[Tuple[_Group, str], List[RowEntry]]
                ) -> Iterable[Tuple[_Group, str, List[RowEntry]]]:
    """Split each coordinate-ordered exclusion group at other selected occurrences, including discarded copies.
    A selector can itself skip rows. Its readers cover the exclusions, without a second read of the whole room."""
    rooms = {room for (_, room), entries in groups.items() if len(entries) > 1}
    ordered: Dict[str, List[RowEntry]] = {}
    if rooms:
        for room, entry in selected:
            if room in rooms:
                ordered.setdefault(room, []).append(entry)
        order_reader_groups(root, ordered.values(), position=lambda entry: entry[2])
    rank = {(room, entry[2]): i for room, entries in ordered.items() for i, entry in enumerate(entries)}
    for (reason, room), entries in groups.items():
        start = 0
        for i in range(1, len(entries)):
            if rank[room, entries[i][2]] != rank[room, entries[i - 1][2]] + 1:
                yield reason, room, entries[start:i]
                start = i
        if entries:
            yield reason, room, entries[start:]


def bound(root: Any, record: Mapping[str, Any], author: Mapping[str, Any], room: Any, covers: Dict[str, Any],
          rows: List[Tuple[Dict[str, Any], Dict[str, Any], int]], lineage: Optional[Mapping[str, Any]] = None,
          opening: Iterable[str] = ()) -> Tuple[Dict[str, Any], List[Tuple[Any, Any, int]], Dict[str, Any]]:
    """``(covers, rows, left)``: a page's covers under the one read floor, whoever writes it.

    Kept: the rows ``sort_rows`` names read or taken through a finished work's gist (those counted on the covers as
    ``through_gist``, as a telling counts them, never as rows read), each in its own room, and the notes the writer
    knows (``knows``). A delegated writer keeps no row or note of running work, a row without a task included when
    its ``task_ids`` selector named a running task. ``left`` names, by reason, how many rows stayed open, their
    first and last address and their reader ranges by room; the notes left by id. Nothing kept raises ``NotShown``."""
    from ouroboros import chat_chain
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.chronicle_task_coverage import selected_tasks
    from ouroboros.task_store import task_facts

    rooms = {sha: str(each) for each, refs in (covers.get("rooms") or {}).items() for sha in refs}
    placed = [(rooms.get(entry[0]["row_sha256"], str(room)), entry) for entry in rows]
    asked = selected_tasks((covers.get("request") or {}).get("task_ids") or ())
    groups = sort_rows(root, record, author, placed, lineage, opening,
                       selected={entry[0]["row_sha256"]: asked for entry in rows} if asked else None)
    named = {id(entry): name for name, items in groups.items() for _room, entry in items}
    notes = [ref for ref in covers.get("rows", ()) if str(ref).startswith("note:")]
    busy = set(task_facts(root, where="status=?", params=("running",))) if delegated(author) and notes else set()
    kept = [entry for entry in rows if named.get(id(entry)) in (READ, GIST)]
    through = [entry for _where, entry in groups[GIST]]
    left: Dict[str, Any] = {}
    reasons = ((UNREAD_LEFT, groups[UNREAD]), (RUNNING_LEFT, groups[RUNNING]))
    if covers.get("mode") in STREAM_ORDER:  # their left-open readers need coordinate order, as the kept rows' bounds
        order_reader_groups(root, (items for _, items in reasons), position=lambda item: item[1][2])
    excluded: Dict[Tuple[str, str], List[RowEntry]] = {}
    for reason, items in reasons:
        for where, entry in items:
            excluded.setdefault((reason, where), []).append(entry)
    ranges = list(left_ranges(root, placed, excluded))
    first = chat_chain.first_copies(root, [entry for _, _, run in ranges for entry in (run[0], run[-1])])
    for reason, items in reasons:
        if items:  # a copy no row address reads back is named by its copy address (``chat_chain.reader_address``)
            start, end = (chat_chain.reader_address(item[1], first) for item in (items[0], items[-1]))
            left[reason] = {"count": len(items), "from": start, "to": end, "readers": []}
    for reason, where, run in ranges:
        lo, hi = (chat_chain.reader_address(entry, first) for entry in (run[0], run[-1]))
        left[reason]["readers"].append(f"memory_read(room_id='{where}', rows=true, from='{lo}', to='{hi}')")
        if len(run) > 1:
            left[reason]["scope"] = LEFT_RANGE
    store = ChronicleStore(root) if notes else None
    found = {ref: store.get(ref[5:]) or {} for ref in notes}
    held = [ref for ref in notes if knows(record, author, {**found[ref], "id": ref[5:]})
            and str(found[ref].get("task_id") or "") not in busy]
    if len(held) < len(notes):
        left[NOTES_LEFT] = [ref[5:] for ref in notes if ref not in held]
    if not kept and not held:
        raise NotShown(left)
    out = restrict(covers, kept, notes=held, note_tasks=[str(found[ref].get("task_id") or "") for ref in held],
                   root=root, selected=rows)
    if through:
        gists = record.get("gists") or {}
        out["through_gist"] = {"count": len(through), "task_ids": sorted({task for entry in through for task in (
            str(entry[1].get(key) or "") for key in ("task_id", "root_task_id", "parent_task_id")) if task in gists})}
    return out, kept, left


def delegated(author: Mapping[str, Any]) -> bool:
    """A child or nanny writing under its own focus: a helper that is not the integrating mind."""
    from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES

    focus = author.get("focus") if isinstance(author.get("focus"), Mapping) else {}
    return author.get("kind") == "helper" and focus.get("role") in DELEGATED_FOCUS_ROLES


def _representatives(root: Any, classified: Sequence[Tuple[str, str, RowEntry]]) -> Dict[str, List[RoomEntry]]:
    """Keep one classified occurrence per room and digest, in the kept occurrences' input order.

    Read credit belongs to its actual position. A running restriction wins, then a read outranks a gist. Among
    copies under one name, in every group (one left open or running too), the first by physical coordinate is
    kept, so the bounds and readers printed over a group run forward; a later copy keeps its own position when the
    evidence does not support the first, and a reader names it by its copy address (``chat_chain.reader_address``).
    Only tied positions need a coordinate lookup; this adds no candidate to the selection.
    """
    choices: Dict[Tuple[str, str], Tuple[str, List[int]]] = {}
    for index, (name, room, entry) in enumerate(classified):
        key = room, entry[0]["row_sha256"]
        current = choices.get(key)
        if current is None or _COVERAGE_RANK[name] < _COVERAGE_RANK[current[0]]:
            choices[key] = name, [index]
        elif name == current[0]:
            current[1].append(index)
    order_reader_groups(root, (copies for _, copies in choices.values()), position=lambda i: classified[i][2][2])
    kept = {copies[0] for _, copies in choices.values()}
    out: Dict[str, List[RoomEntry]] = {READ: [], GIST: [], UNREAD: [], RUNNING: []}
    for index, (name, room, entry) in enumerate(classified):
        if index in kept:
            out[name].append((room, entry))
    return out


def sort_rows(root: Any, record: Mapping[str, Any], author: Mapping[str, Any],
              entries: Iterable[RoomEntry], lineage: Optional[Mapping[str, Any]] = None, opening: Iterable[str] = (),
              selected: Optional[Mapping[str, Iterable[str]]] = None) -> Dict[str, List[RoomEntry]]:
    """Classify each ``(room, (address, row, pos))`` under one of four names, then coalesce copies by room:

    - ``running``: a row of running work, for a delegated writer only (as ``bound_delegated`` keeps it): by the
      row's own task, or, for a row that names no task (the opening a work was given, found through its binding),
      by a running task its ``task_ids`` selector named (``selected``: row digest -> those task ids). One rule for
      a page and a telling;
    - ``read``: shown whole or read (``_shown_row``); or a row of the writer's own work (its task, or a task under
      it, signed the row: its own bound output, never a person's words: my human's answer to the work's question is
      stored under the work's id before the work is delivered it); or the opening that work was delivered
      (``opening``: row digests);
    - ``gist``: a row of a finished work whose gist the writer was carried whole, at or before that gist: one that
      stands in a view only as its task's line, or a reply of mine the gist is established for. Never a row read;
    - ``unread``: the rest, a human row of such a work among them."""
    from ouroboros.dialogue_provenance import row_class
    from ouroboros.task_store import task_facts

    entries, own, first = list(entries), str(author.get("task_id") or ""), set(opening)
    busy = set(task_facts(root, where="status=?", params=("running",))) if entries and delegated(author) else set()
    gists, classified = record.get("gists") or {}, []
    projects = _project_chats(root)
    for room, entry in entries:
        address, row, pos = entry
        tasks = [str(row.get(key) or "") for key in ("task_id", "root_task_id", "parent_task_id") if row.get(key)]
        cls = row_class(row, pos=pos, **(lineage or {}))
        told = next((gists[task] for task in tasks if task in gists and pos <= int(gists[task]["pos"])), None)
        if busy.intersection(tasks) or not any(row.get(key) for key in ("task_id", "root_task_id")) and busy.intersection(
                (selected or {}).get(address.get("row_sha256"), ())):
            name = RUNNING
        elif ((own and own in tasks and cls["author"].get("kind") != "human") or address.get("row_sha256") in first
              or _shown_row(record, room, entry, cls["lane"], projects)):
            name = READ
        elif told is not None and (cls["lane"] != 1 or cls["author"].get("kind") == "ouroboros"
                                   and pos in (told.get("replies") or {}).get(room, ())):
            name = GIST
        else:
            name = UNREAD
        classified.append((name, room, entry))
    return _representatives(root, classified)


def knows(record: Mapping[str, Any], author: Mapping[str, Any], found: Mapping[str, Any]) -> bool:
    """Whether the writer was shown whole or read a chronicle record (``record["nodes"]``), or wrote it in this work."""
    signer = found.get("author") if isinstance(found.get("author"), Mapping) else {}
    return str(found.get("id")) in (record.get("nodes") or ()) or bool(author.get("task_id")) and (
        str(signer.get("task_id") or "") == str(author.get("task_id")))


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
             notes: Sequence[str] = (), note_tasks: Sequence[str] = (), root: Any = None,
             selected: Iterable[RowEntry] = ()) -> Dict[str, Any]:
    """Covers over exactly ``kept`` (``(address, row, pos)``, in its selector's order, which the rows keep) and the
    named notes (with their tasks): the rows, their bounds and stream span (``reader_ends``, which reads coordinates
    under ``root`` for a selector of ``STREAM_ORDER``), tasks and times; a conversation's room map keeps only what
    is kept. ``copies`` (``copy_hints``) pins selected occurrences that a reader cannot infer safely, including
    contested slots in a selection. ``memory_members`` reads that copy, no other."""
    from ouroboros import chat_chain
    from ouroboros.chronicle_store import source_time_span

    shas = [entry[0]["row_sha256"] for entry in kept]
    copied = {sha for sha, count in Counter(entry[0]["row_sha256"] for entry in selected).items() if count > 1}
    first, last, span = (reader_ends(root, kept, ordered=covers.get("mode") not in STREAM_ORDER) if kept
                         else (None, None, None))
    out = {**covers, "rows": shas + list(notes), "note_ids": [str(n)[5:] for n in notes], "count": len(kept),
           "first": first, "last": last,
           "task_ids": list(dict.fromkeys([*(str(e[1].get("task_id")) for e in kept if e[1].get("task_id")),
                                           *(task for task in note_tasks if task)]))}
    if kept:  # a notes-only page keeps the stream and time spans its notes were named with
        out.update(ts_span=source_time_span(e[1].get("ts") for e in kept), stream_span=span)
    if kept and root is not None:
        memo: Dict[str, dict] = {}
        first_copies = chat_chain.first_copies(root, kept, memo)
        copied |= contested_pins(kept, memo["slots"])
        if named := copy_hints(kept, copied, first_copies):
            out["copies"] = named
    if isinstance(covers.get("rooms"), dict):
        held = set(shas)
        out["rooms"] = {room: [ref for ref in refs if ref in held or ref in notes]
                        for room, refs in covers["rooms"].items()}
        out["rooms"] = {room: refs for room, refs in out["rooms"].items() if refs}
    return out


def contested_pins(kept: Iterable[RowEntry], filed: Mapping[Any, Any]) -> set[str]:
    """Name the selected position when another row shares its slot: without reading those rows we cannot rule
    out a rival occurrence. A later binding can change which copies a Project reads. ``filed`` is the existing
    batched first-copy probe; a singleton needs no pin."""
    from ouroboros import chat_chain

    return {address["row_sha256"] for address, row, _pos in kept
            if len(filed.get(chat_chain.row_slot(row), ())) > 1}


def copy_admission_may_vary(room: str, entry: RowEntry, projects: ProjectChats) -> bool:
    """Byte-identical rows need not have been readable together. Bridges, work speech in another room and owner
    Replies can need one appearance per copy, even at a fixed destination. Bound openings can change after writing."""
    address, row, _pos = entry
    chat = int(address["chat_id"])
    if room == str(chat):
        return False
    if room == str(WEB_UI_CHAT_ID):
        if row.get("direction") != "out" or row.get("logical_room_chat_id") != WEB_UI_CHAT_ID or row.get("type"):
            return False
        reserved = projects() if callable(projects) else projects
        return reserved is None or chat in reserved
    from ouroboros.owner_relay import source_words
    from ouroboros.presence_owner_contact import private_main_row
    from ouroboros.project_dialogue import WORK_SPEECH_ELSEWHERE_TYPES
    from ouroboros.room_membership import binding_origin_allowed

    if row.get("type") in WORK_SPEECH_ELSEWHERE_TYPES or private_main_row(row):
        return True
    if not binding_origin_allowed(chat, row):
        return False
    return (bool(row.get("source_keys")) if "text_chars" in row and "text" not in row else source_words(row) is not None)


def _stamped_project_reply(room, entry):
    """An inbound Telegram Reply whose durable destination already placed every copy in the old open projection."""
    from ouroboros.chat_references import telegram_chat_row

    address, row, _ = entry
    ref = row.get("reply_to")
    target = ref.get("telegram_room_chat_id") if isinstance(ref, Mapping) and not ref.get("unresolved") else None
    return (type(target) is int and target > WEB_UI_CHAT_ID and str(target) == room and row.get("direction") == "in"
            and telegram_chat_row(row.get("source"), int(address["chat_id"]), row.get("client_message_id")))


def retained_copy_positions(root, room, matched, named, whole, *, refs, span, end, limits, fences, gaps,
                            conversation_page=False):
    """Prove a position for unpinned digests whose copies may have been admitted differently at publication.

    A telling orders its room's refs by ordinal. A page does not promise that order. Use only pinned or
    singleton-slot anchors and proven envelopes. Old conversation pages picked the least ordinal in their
    open projection; a stamped Telegram Reply joined that Project before any per-copy reader indexing.
    New pages pin rivals at write time. A key with None lacked proof. Batch contested slots once per answer.
    """
    from ouroboros import chat_chain, dialogue_positions, dialogue_store

    if not matched:
        return {}
    slots = whole["(first copies)"]["slots"]
    projects = whole.get("(project chats)") or _project_chats(root)
    disputed = {sha: slot for entry in matched if (sha := entry[0]["row_sha256"]) not in named
                and len(slots.get(slot := chat_chain.row_slot(entry[1]), ())) > 1
                and copy_admission_may_vary(room, entry, projects)}
    if not disputed:
        return {}
    whole["(project chats)"] = projects
    refs = [str(ref) for ref in refs or () if not str(ref).startswith("note:")]
    ranks = {sha: rank for rank, sha in enumerate(refs)}
    fixed = {address["row_sha256"]: pos for address, row, pos in matched
             if len(slots.get(chat_chain.row_slot(row), ())) == 1} | named
    anchors = [(rank, fixed[sha]) for sha, rank in ranks.items() if sha in fixed]
    if len(ranks) != len(refs) or any(a[1] >= b[1] for a, b in zip(anchors, anchors[1:])):
        anchors = []
    seqs = {seq: slot for slot in set(disputed.values()) for seq in slots[slot]
            if (not limits or any(lo <= seq <= hi for lo, hi, *_ in limits))
            and (not fences or any(lo <= seq <= hi for lo, hi, *_ in fences))}
    memo = whole.setdefault("(retained occurrence facts)", {})
    if fresh := seqs.keys() - memo.keys():
        bodies = dialogue_store.rows_at(root, "chat", fresh)
        positions = dialogue_positions.ordinals_of(root, "chat", fresh)
        memo.update({seq: (chat_chain.source_row_id(bodies[seq].row) if seq in bodies else None,
                           positions[seq].pos if seq in positions else None) for seq in fresh})
    alternatives, opaque = defaultdict(list), defaultdict(list)
    for seq, slot in seqs.items():
        sha, pos = memo[seq]
        (opaque[slot] if sha is None else alternatives[slot, sha]).append(pos)
    base_low, base_high = (span[0] - 1, span[1] + 1) if span else (float("-inf"), float("inf"))
    if type(end) is int:
        base_high = min(base_high, end + 1)
    # No other selector inherits the old conversation page's projection-before-dedup rule. Require a
    # certain cutoff as well as the saved ordinal envelope, and keep the selected position even if no
    # current reader holds it. A later index rebuild is not evidence that the old writer took another copy.
    stamped = ({entry[0]["row_sha256"] for entry in matched if _stamped_project_reply(room, entry)}
               if conversation_page and span and len(limits) == 1 and limits[0][:2] == limits[0][2:] else set())
    result = {}
    for sha, slot in disputed.items():
        rank = bisect_left(anchors, (ranks[sha], base_low)) if sha in ranks else 0
        low = max(base_low, anchors[rank - 1][1]) if rank else base_low
        high = min(base_high, anchors[rank][1]) if sha in ranks and rank < len(anchors) else base_high
        possible = [pos for pos in alternatives[slot, sha] if pos is None or low < pos < high]
        unknown = gaps or any(pos is None or low < pos < high for pos in opaque[slot])
        result[sha] = (min(possible) if not unknown and possible and None not in possible
                       and (len(possible) == 1 or sha in stamped) else None)
    return result


def copy_hints(kept: Iterable[RowEntry], copied: set, first: set) -> Dict[str, int]:
    """Pin the position of every kept member named in ``copied`` or not read back by its row address (``first``)."""
    return {address["row_sha256"]: int(pos) for address, _row, pos in kept
            if address["row_sha256"] in copied or pos not in first}
