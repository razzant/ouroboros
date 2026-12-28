"""Terminal links, covered rooms and the conversation view's projection of sealed rows.

A work that closes with a page or a telling and then finishes writes its final reply and the host's summary after
that record. Those rows are linked below it (``terminal_links``, ``linked_rows``), never taken into what it seals:
for a page in its room, for a telling in its home room and in every room it took rows in, each from the room's last
position its writer recorded there (``metadata.terminal_after_pos``). View-time row selection changes no seal."""
from __future__ import annotations

import logging
from itertools import chain

from ouroboros import chat_chain, memory_inventory
from ouroboros.chronicle_heads import HeadPage, HeadsUnproven, read_whole
from ouroboros.chronicle_rules import mapping
from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES, capture_memo
from ouroboros.dialogue_provenance import owner_speech, recorded_finality, row_author
from ouroboros.store import StoreBusy, StoreError, StoreMigrating

log = logging.getLogger(__name__)
_SEAL_FIELDS = ("id", "kind", "room_id", "revision", "author", "metadata", "covers")
_SEAL_KINDS = ("page", "telling")


class LocalSealFacts:
    """Seals needed by a Main/Project conversation: gists, quiet finishes, label sample and join candidates.

    These rooms cannot become Places. Their view still uses seals for repeats and the later finish/reply join,
    so remember candidate coordinates on the first pass, then reduce them against the open sequence.
    """

    def __init__(self):
        self.gists_and_quiet = {}
        self.sample = None
        self.repeats = []
        self.later = []

    def keep(self, rank, entry, fact, page, meta, pos):
        row = entry if entry is not None else fact
        if meta.get("transport") or meta.get("presence_provenance"):
            self.sample = rank, row
        if (meta.get("task_id") and meta.get("wake_summary")) or meta.get("quiet_finish") is True:
            self.gists_and_quiet[rank] = row
            return
        source = page if entry is None else entry
        if digest := meta.get("text_sha256"):
            self.repeats.append((digest, rank, pos, source))
        if meta.get("direction") not in ("in", "system") or meta.get("summary_kind"):
            self.later.append((rank, pos, source))

    def select(self, opened):
        selected = self.gists_and_quiet.copy()
        if self.sample is not None:
            rank, row = self.sample
            selected[rank] = row
        if opened:
            first = min(entry[2] for entry in opened)
            # Only open recipients need a repeat lookup. A sealed owner row may still be the earlier copy for
            # someone else. Use the facts in hand: without the Place account snapshot, keep a possible recipient.
            words = {digest for _, meta, _ in opened if (digest := meta.get("text_sha256"))
                     and not owner_speech(meta, row_author(meta), forwards=True)}
            repeats = ((rank, pos, source) for digest, rank, pos, source in self.repeats if digest in words) if words else ()
            for rank, pos, source in chain(repeats, (row for row in self.later if row[1] > first)):
                if rank not in selected:
                    selected[rank] = source if isinstance(source, tuple) else (source, pos)
        return sorted(selected.items())


class WholeRows:
    """The whole stored rows behind the heads an automatic view grouped (``chronicle_heads``). Until it is read, a
    head's entry is ``(head fact, head metadata, pos)``; the rows the view keeps are read whole by position, each
    once, in bounded batches for the rows shown and the quiet finishes (``entries``) and for the selected seals
    (``handles``). Each read proves the rows against their heads. A row read whole has one entry, as a fact has."""

    def __init__(self, store, source):
        self.store, self.source, self.read, self.addressed = store, source, {}, {}

    @classmethod
    def of(cls, store, pages):
        """For the pages one capture groups, or None when none of them holds heads."""
        if not any(isinstance(page, HeadPage) for page in pages):
            return None
        snapshot = store._pinned()  # the pages are this capture's: its tail state is theirs
        tail = snapshot.state("tail") if snapshot is not None else None
        if not isinstance(tail, dict) or tail.get("source") is None:
            raise HeadsUnproven("the capture that read the heads holds no tail state")
        return cls(store, tail["source"])

    def entry(self, fact):
        return (fact, fact[4], fact[0]) if len(fact) == 5 else memory_inventory._addressed_fact(fact)

    def _fetch(self, heads):  # ``{pos: head fact}``: the rows not read yet, in one read transaction
        wanted = {pos: (fact[1], fact[2]) for pos, fact in heads.items() if pos not in self.read}
        if wanted:
            self.read.update(read_whole(self.store, self.source, wanted))

    def _entry(self, pos):
        if pos not in self.addressed:
            self.addressed[pos] = memory_inventory._addressed_fact(self.read[pos])
        return self.addressed[pos]

    def _whole(self, entry):
        """A grouped entry as the full reader has it: a head's is its row's, with the rank the grouping gave it."""
        if not isinstance(entry[0], list):
            return entry
        whole, rank = self._entry(entry[2]), entry[1].get("_event_reader_rank")
        return whole if rank is None else memory_inventory._event_reader_rank(whole, rank)

    def entries(self, *groups):
        """Each of ``groups`` (``{room: entries}``) with its heads' rows read whole, together."""
        self._fetch({entry[2]: entry[0] for rows_by_room in groups for rows in rows_by_room.values()
                     for entry in rows if isinstance(entry[0], list)})
        return tuple({room: [self._whole(entry) for entry in rows] for room, rows in rows_by_room.items()}
                     for rows_by_room in groups)

    def handles(self, closed):
        """``closed`` (``materialize_seals``) with every head, placeholder and handle into a page of heads replaced
        by its row read whole; whole facts and a live page's handles stay as they are."""
        at, heads = {}, {}
        for entries in closed.values():
            for _rank, row in entries:
                if len(row) == 2 and isinstance(row[0], HeadPage):
                    at.setdefault(row[0], set()).add(row[1])
                elif len(row) == 5 or len(row) == 3 and isinstance(row[0], list):
                    fact = row if len(row) == 5 else row[0]
                    heads[fact[0]] = fact
        held = {page: page.heads_at(positions) for page, positions in at.items()}
        heads.update((pos, fact) for facts in held.values() for pos, fact in facts.items() if len(fact) == 5)
        self._fetch(heads)

        def whole(row):
            if len(row) == 2 and isinstance(row[0], HeadPage):
                fact = held[row[0]][row[1]]
                return self._entry(fact[0]) if len(fact) == 5 else fact
            return self._entry(row[0]) if len(row) == 5 else self._whole(row) if len(row) == 3 else row

        return {room: [(rank, whole(row)) for rank, row in entries] for room, entries in closed.items()}


def materialize_seals(closed, ordered_seals, full, whole=None):
    """Resolve only selected handles; partial histories cannot certify bounds for a room join. ``whole``
    (``WholeRows``) reads the rows behind heads first."""
    if whole is not None:
        closed = whole.handles(closed)
    need = {}
    for entries in closed.values():
        for _rank, row in entries:
            if len(row) == 2:
                page, pos = row
                need.setdefault(page, set()).add(pos)
    addressed = {page: {fact[0]: memory_inventory._addressed_fact(fact) for fact in page.at_positions(positions)}
                 for page, positions in need.items()}
    out = {}
    for room, entries in closed.items():
        rows, previous = [], -1
        ordered = ordered_seals is not None and (full is None or room in full)
        for rank, row in entries:
            entry = addressed[row[0]][row[1]] if len(row) == 2 else memory_inventory._addressed_fact(row) if len(row) == 6 else row
            pos = entry[2]
            ordered = ordered and previous <= pos
            previous = pos
            rows.append(memory_inventory._event_reader_rank(entry, rank))
        out[room] = rows
        if ordered_seals is not None:
            (ordered_seals.add if ordered else ordered_seals.discard)(room)
    return out


def sealing_records(store, story_records=None):
    """The sealing inputs shared by a room and the open-conversation reader for one pinned capture.

    A fresh global story already interpreted these records in order, including folded pages (before
    its display filter). A story hit or no story uses the same full reader here, preserving refusals
    from nested sources. Retain only references to the sealing fields, not the interpreted text,
    corrections, or expanded source graph. Outside a capture nothing is retained.
    """
    def project():
        records = (store.room_records(None, kinds=_SEAL_KINDS) if story_records is None else
                   (row for row in story_records if row.get("kind") in _SEAL_KINDS))
        return tuple({**{key: row[key] for key in _SEAL_FIELDS if key in row},
                      **({"over": {"rooms": mapping(row.get("over")).get("rooms")}} if row.get("kind") == "telling" else {})}
                     for row in records)

    return capture_memo(store.data_root, "sealing_records", project)


def in_view_over(store, ident):
    """The record in view over this one, through every holder (``ChronicleStore.holder_of``), or itself. Every start asks,
    so any journal answers: a holder whose own line cannot be read and a part still proposed stand nowhere, and two that
    hold each other end where the chain first returns."""
    seen = {ident}
    while (over := store.holder_of(ident)) and over not in seen and (found := store.get(over)):
        if store.interpret([found], sources=False)[0].get("status") == "candidate":
            break
        seen.add(over)
        ident = over
    return ident


def room_seals(store, room):
    """A room's telling count, and what stands now over the rows that pages and tellings homed elsewhere took here: the
    record in view over each (``in_view_over``), once."""
    from ouroboros import memory_view_telling as tellings

    sealing = [record for record in sealing_records(store) if room in tellings.rooms_of(record)]
    standing = dict.fromkeys(in_view_over(store, record["id"]) for record in sealing if str(record["room_id"]) != room)
    return tellings.room_fact(sealing), [
        {"id": record["id"], "kind": record["kind"], "revision": record["revision"], "room_id": str(record["room_id"])}
        for record in store.interpret([store.get(ident) for ident in standing], sources=False)]


def _terminal_writer(record):
    author = record.get("author", {})
    task_id = str(author.get("task_id") or "")
    own_writer = author.get("kind") == "mind" or (author.get("kind") == "helper" and
        author.get("focus", {}).get("role") in DELEGATED_FOCUS_ROLES)
    return task_id if record.get("kind") in ("page", "telling") and own_writer else ""


def _terminal_after(record):
    return int(record.get("metadata", {}).get("terminal_after_pos",
        (record.get("covers", {}).get("stream_span") or [0, 0])[-1]))


def _terminal_rooms(record):
    """``{room: the stream position after which its writer's terminal rows are later}``: a page's own room; a
    telling's home room and each room it took rows in, as its write recorded them. A telling that recorded none
    links nothing (its writer's rows stay open and in view)."""
    if record.get("kind") != "telling":
        return {str(record["room_id"]): _terminal_after(record)}
    recorded = (record.get("metadata") or {}).get("terminal_after_pos")
    return {str(room): int(pos) for room, pos in recorded.items()} if isinstance(recorded, dict) else {}


# The stored facts a linked row's finality is read from (``dialogue_provenance.recorded_finality``).
_FINALITY_FACTS = ("summary_kind", "outcome_final", "outcome_authority")


def capture_terminal_rows(root, records):
    """Group the writers' later terminal rows once, from the stored facts of the rows after the legacy frontier
    (``memory_inventory.terminal_rows``): a page's writer ran after the chronicle's activation, so its later
    terminal rows lie after the frontier. Each is ``(address, {"type", "status", <the finality facts it
    stored>}, pos)``."""
    return writer_terminal_rows(root, terminal_starts(records))


def terminal_starts(records):
    """``{(room, writer task): the stream position after which its terminal rows are later}`` of the pages and
    tellings (``_terminal_rooms``)."""
    starts = {}
    for record in records:
        task_id = _terminal_writer(record)
        for room, after in (_terminal_rooms(record) if task_id else {}).items():
            starts[room, task_id] = min(starts.get((room, task_id), after), after)
    return starts


def writer_terminal_rows(root, starts):
    """``capture_terminal_rows`` for the writers' ``terminal_starts``: all it reads besides the pages."""
    if not starts:
        return {}
    tasks, first = {task_id for _room, task_id in starts}, min(starts.values())
    chosen = memory_inventory.terminal_rows(root, tasks=tasks, after_pos=first)
    facts, grouped = memory_inventory.membership_facts(root), {}
    # The terminal rows' task lineages in one read a generation, then their rooms.
    facts.rooms.warm({str(meta.get(key) or "") for _address, meta, _pos, _status in chosen
                      for key in ("task_id", "parent_task_id", "root_task_id")} - {""})
    for address, meta, pos, status in chosen:
        task_id = str(meta["task_id"])
        for room in memory_inventory.rooms_of_row(meta, facts):
            if (room, task_id) in starts and pos > starts[(room, task_id)]:
                finality = {key: meta[key] for key in _FINALITY_FACTS if key in meta}
                grouped.setdefault((room, task_id), []).append(
                    (address, {"type": meta.get("type"), "status": status, **finality}, pos))
    return grouped


def held_finishes(root, by_room):
    """``{room: entries}``: of each work that still has a reply of mine open in ``by_room``, the finish rows with a gist
    that are not open there: a page or a telling holds them (or, for a view of one room, another room shows them).
    A capture of every room already has these terminal facts and reads nothing more.

    Whoever writes a record was shown such replies by the gist alone, so it can take the finish row and leave them
    open. The gist stands for the work until they are taken too (``memory_view_work.gists``). A relay's stored facts
    name its receiver, so its sender is not looked up."""
    from ouroboros.memory_reading import sender_of

    works, opened = set(), set()
    for address, meta, _pos in chain.from_iterable(by_room.values()):
        if meta.get("direction") == "out":
            works.add(sender_of(meta))
        elif meta.get("wake_summary"):
            opened.add(address["row_sha256"])
    if not (works := works - {""}):
        return {}
    rows = [row for row in memory_inventory.terminal_rows(root, tasks=works)
            if row[1].get("wake_summary") and row[0]["row_sha256"] not in opened]
    facts, found = memory_inventory.membership_facts(root), {}
    facts.rooms.warm({meta["task_id"] for _address, meta, _pos, _status in rows})  # their lineages in one read
    for address, meta, pos, _status in rows:
        for room in memory_inventory.rooms_of_row(meta, facts):
            found.setdefault(room, []).append((address, meta, pos))
    return dict(sorted(found.items()))  # one order of rooms, for a row held in two


def linked_rows(root, store, by_room, projects=()):
    """The ``row_sha256`` of every writer's later terminal row its page or telling links below it (``terminal_links``), and of
    each closure's own notice among the open rows ``by_room`` (``closure_notices``, over the registry's ``projects``
    the capture holds): that page's or closed record's, never read as an open row of my other conversations
    (``memory_view_conversations``) or a debt."""
    pages = sealing_records(store)
    grouped = capture_terminal_rows(root, pages)
    return {address["row_sha256"] for rows in grouped.values() for address, _facts, _pos in rows} | closure_notices(
        pages, by_room, projects)


def _closures(pages, projects=()):
    """``{room: the closure deliveries its closing pages and its closed project name}`` (``metadata.closure_delivery``,
    ``closed.delivery``)."""
    named = {}
    for page in pages:
        if (page.get("metadata") or {}).get("closure_delivery"):
            named.setdefault(str(page["room_id"]), set()).add(page["metadata"]["closure_delivery"])
    for project in projects:
        if (project.get("closed") or {}).get("delivery"):
            named.setdefault(str(project["chat_id"]), set()).add(project["closed"]["delivery"])
    return named


def closure_notices(pages, by_room, projects=()):
    """``close_project`` names the delivery of the System row it posts in the room (``project_closure``) on the
    project's closed record and on the page it writes there from its closing note first, when anything is open: that
    one row, wherever it lands, is the closure's, linked below the page or held by the record, so a project closed with
    nothing open leaves nothing open. A reopening removes the record and posts a notice of its own delivery: the room
    is open again. No position or text decides it."""
    return {address["row_sha256"] for room, ids in _closures(pages, projects).items()
            for address, meta, _pos in by_room.get(room, ()) if meta.get("delivery_id") in ids}


def closure_link(root, record):
    """A closing page's own closure notice (``closure_notices``) as one line with its exact address and reader, or
    that it is not in the room yet; nothing for any other record."""
    delivery, project = ((record.get("metadata") or {}).get(key) for key in ("closure_delivery", "closes_project"))
    if not delivery or record.get("kind") != "page":
        return []
    try:  # read from the page's first row on; a first address that no longer resolves reads the room whole
        rows = chat_chain.iter_room_rows(root, record["room_id"], from_addr=(record.get("covers") or {}).get("first"))
    except (chat_chain.RowAddressError, ValueError):
        rows = chat_chain.iter_room_rows(root, record["room_id"])
    found = next((address for address, row, _pos in rows if row.get("delivery_id") == delivery), None)
    if found is None:
        return [f"- The closure notice of project {project} (delivery {delivery}) is not in the room yet."]
    at = chat_chain.format_address(found)
    return [f"- The closure notice of project {project}: memory_read(room_id='{record['room_id']}', rows=true, "
            f"from='{at}', to='{at}')"]


def covered_rooms(root, record, *, make_label):
    """A conversation page's rooms (``covers.rooms``) as ``(room, label, first, last)``, oldest first: the first and
    last address of the rows it sealed there, read from that room's rows inside the page's span; none for a page over
    one room."""
    covers = record.get("covers") if isinstance(record.get("covers"), dict) else {}
    rooms = covers.get("rooms") if record.get("kind") == "page" and isinstance(covers.get("rooms"), dict) else {}
    if not rooms:  # a note, an account, a page over one room: no labeler to build (it reads two registries)
        return []
    label, found = make_label(root), []
    label.warm(list(rooms))
    for room, refs in rooms.items():
        try:
            rows = chat_chain.iter_room_rows(root, room, from_addr=covers.get("first"), to_addr=covers.get("last"))
        except (chat_chain.RowAddressError, ValueError):  # a span bound that no longer resolves reads the room whole
            rows = chat_chain.iter_room_rows(root, room)
        wanted = set(refs)
        sealed = [(pos, chat_chain.format_address(address)) for address, _row, pos in rows
                  if address["row_sha256"] in wanted]
        found += [(sealed[0][0], room, label(room), sealed[0][1], sealed[-1][1])] if sealed else []
    return [entry[1:] for entry in sorted(found)]


def with_answered(root, records, *, whole=False):
    """``records``, each quote of my human's with what it answered where its row records that (``plan_dialogue.answered``):
    under a record a short yes otherwise reads as a yes to the record's own matter. Rows that cannot be read now add
    nothing; to a text read by parts (``whole``) a store that is only busy or importing is an error, or its next part would
    begin elsewhere."""
    from ouroboros.tools.plan_dialogue import answered

    def key(address):  # "" for what names no chat row
        return address.rpartition("#")[2] if chat_chain._TEXT_ADDRESS.fullmatch(address) else ""

    def replied(row):
        return str(row["reply_to"].get("address") or "") if isinstance(row.get("reply_to"), dict) else ""

    asked, said = {address for record in records for quote in record.get("quotes") or () if quote.get("speaker") == "human"
                   and key(address := chat_chain.address_text(quote.get("address")))}, {}
    try:
        rows = chat_chain.rows_by_address(root, asked) if asked else {}
        targets = {address for row in rows.values() if key(address := replied(row))}
        chat = chat_chain.rows_by_address(root, targets) if targets else {}
        notes = {address for address in targets if key(address) not in chat}  # a Reply to a running note of mine
        progress = chat_chain.rows_by_address(root, notes, stream="progress") if notes else {}
        for sha, row in rows.items():
            target = key(replied(row))
            said[sha] = answered(row, chat.get(target) or progress.get(target), progress=target in progress)
    except (OSError, StoreError) as exc:
        if whole and isinstance(exc, (StoreBusy, StoreMigrating)):
            raise
        log.warning("What my human's quoted words answered could not be read", exc_info=True)

    def told(quote):
        to = said.get(key(chat_chain.address_text(quote.get("address"))), "") if quote.get("speaker") == "human" else ""
        return {**quote, "answered": to} if to or "answered" in quote else quote  # never a writer's own word for it
    return [{**record, "quotes": [*map(told, record["quotes"])]} if record.get("quotes") else record for record in records]


def terminal_links(root, record, cache=None):
    """This page's or telling's writer's later typed terminal rows as one separately attributed line a room
    (``_terminal_rooms``): each row's kind, status and recorded finality (its authority stays in the row), and one
    reader over their span."""
    task_id = _terminal_writer(record)
    if not task_id:
        return []
    cache = capture_terminal_rows(root, (record,)) if cache is None else cache
    what = "what the telling stands over" if record.get("kind") == "telling" else "page coverage"
    return [line for room, end in _terminal_rooms(record).items() for line in _terminal_line(
        task_id, room, [(address, row) for address, row, pos in cache.get((room, task_id), ()) if pos > end], what)]


def _terminal_line(task_id, room, rows, what):
    if not rows:
        return []
    items = []
    for _address, row in rows:
        speaker = "host summary" if row.get("type") in ("task_summary", "project_completion_summary") else "task final report"
        finality = recorded_finality(row.get("outcome_final"), row.get("outcome_authority"),
                                     host_facts=row.get("summary_kind") == "host_task_facts").partition(";")[0]
        status = row.get("status") or row.get("task_terminal_status") or "status not recorded"
        items.append(f"{speaker} ({status}{', ' + finality if finality else ''})")
    first, last = (chat_chain.format_address(rows[index][0]) for index in (0, -1))
    return [f"- Later terminal rows of task {task_id} (host-linked, not {what}): {'; '.join(items)}; "
            f"memory_read(room_id='{room}', rows=true, from='{first}', to='{last}')"]
