"""Terminal links and covered rooms of authored pages and tellings; they never invent coverage.

A work that closes with a page or a telling and then finishes writes its final reply and the host's summary after
that record. Those rows are linked below it (``terminal_links``, ``linked_rows``), never taken into what it seals:
for a page in its room, for a telling in its home room and in every room it took rows in, each from the room's last
position its writer recorded there (``metadata.terminal_after_pos``)."""
from __future__ import annotations

from ouroboros import chat_chain, memory_inventory
from ouroboros.chronicle_rules import mapping
from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES, capture_memo
from ouroboros.dialogue_provenance import recorded_finality

_SEAL_FIELDS = ("id", "kind", "room_id", "revision", "author", "metadata", "covers")
_SEAL_KINDS = ("page", "telling")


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


def room_seals(store, room, label):
    """A room's telling count and the addresses of pages and tellings homed elsewhere that took its rows."""
    from ouroboros import memory_view_telling as tellings

    sealing = [record for record in sealing_records(store) if room in tellings.rooms_of(record)]
    return tellings.room_fact(sealing), [
        {"id": record["id"], "revision": record["revision"], "room_id": str(record["room_id"]),
         "label": str(mapping(record.get("metadata")).get("room_label") or label(record["room_id"])),
         **tellings.kind_fact(record)} for record in sealing if str(record["room_id"]) != room]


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
    chosen = [(address, meta, pos, status) for address, meta, pos, status in memory_inventory.terminal_rows(root)
              if pos > first and str(meta.get("task_id") or "") in tasks]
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


def covered_rooms(root, record):
    """A conversation page's rooms (``covers.rooms``) as ``(room, label, first, last)``, oldest first: the first and
    last address of the rows it sealed there, read from that room's rows inside the page's span; none for a page over
    one room."""
    from ouroboros.memory_view import room_labeler

    covers = record.get("covers") if isinstance(record.get("covers"), dict) else {}
    rooms = covers.get("rooms") if record.get("kind") == "page" and isinstance(covers.get("rooms"), dict) else {}
    if not rooms:  # a note, an account, a page over one room: no labeler to build (it reads two registries)
        return []
    label, found = room_labeler(root), []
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
