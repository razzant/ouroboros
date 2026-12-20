"""What the chronicle's writers share before a record is published: the room a call addresses, the exact rows its
selectors name, the host's own stamp and quote check, and the typed reply.

``chronicle_write`` and its telling writer (``tools.chronicle``, ``tools.chronicle_telling``) both start here, and
so do the Light fallback writer and Project close. A page selector (``{from, to}``, ``{to}``, ``{to, conversation}``,
``{task_ids}``, ``{note_ids}``) becomes the exact SET of a room's rows before the publication lock (``_select_coverage``:
the lock is not re-entrant and reading the chain needs none); each covered task gets the host's recorded outcome
(``host_stamp``); a quote is checked against the row at its address by speaker (``_quote_resolver``). A reply is
JSON with ids and heads, never record text (``_published``, ``_refused``). Nothing here publishes a record or
imports a writer.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Tuple

from ouroboros import chat_chain, memory_inventory
from ouroboros.chronicle_import import LEGACY_ROOM_ID, row_lineage
from ouroboros.chronicle_quotes import QuoteResolver, QuoteSource
from ouroboros.chronicle_store import ChronicleStore, PublishResult, capture, source_time_span, verify_quotes
from ouroboros.chronicle_task_coverage import selected_tasks, task_rows
from ouroboros.dialogue_provenance import quote_parts, row_author
from ouroboros.memory_coverage import STREAM_ORDER, RowEntry, reader_ends
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result
from ouroboros.utils import utc_now_iso

# --- the store, the room, the reply --------------------------------------------------------------

def _root(ctx: Any) -> Path:
    from ouroboros.tool_access import canonical_data_root

    return canonical_data_root(ctx)


class _NotActivated(Exception):
    """The one-time legacy import has not completed; the tool reads and writes nothing."""

    def __init__(self, receipt: Dict[str, Any]):
        super().__init__(str(receipt.get("reason") or receipt.get("kind")))
        self.receipt = receipt


def _activated(root: Path) -> ChronicleStore:
    """The store after the one-time legacy import: a repeat call is the fast path.

    A busy import lock is waited for until the other importer finishes; a refused
    or failed import raises ``_NotActivated``, so no tool reads or writes before the import.
    """
    store = ChronicleStore(root)
    try:
        receipt = store.ensure_activated(wait=True)
    except ValueError as exc:  # the store's own refusal to open its journal, not an argument error
        raise _NotActivated({"kind": "import_failed", "reason": f"{type(exc).__name__}: {exc}"}) from exc
    if not isinstance(receipt, dict) or receipt.get("kind") != "activation":
        raise _NotActivated(receipt if isinstance(receipt, dict) else {"kind": "import_failed"})
    return store


def _existing_store(root: Path) -> Optional[ChronicleStore]:
    """The store only when its journal exists; a reader never creates the chronicle itself."""
    store = ChronicleStore(root)
    return store if store.log_path.exists() else None


def _room(ctx: Any, root: Path, room_id: Any) -> str:
    """An explicit room, else this task's own room; chat id 0 is an address, not absence.

    A room is its chat id as text (or ``legacy``, the old memory's mixed room): a name such
    as ``Main`` is refused with the repair, never read as an empty room or written into one.
    """
    if room_id is not None and str(room_id).strip() != "":
        room = str(room_id).strip()
        if room != LEGACY_ROOM_ID and not room.lstrip("-").isdigit():
            raise ValueError(f"room_id {room!r} is not a room address: a room is its chat id as text, as "
                             "memory_read and my memory view print it (or 'legacy' for the old memory)")
        return room
    from ouroboros.dialogue_evidence import own_room_chat  # D15->D06 is lazy-only

    own = own_room_chat(ctx, root)
    if own is None:
        raise ValueError("room_id is required: this task has no room address")
    return str(own)


def _reply(ctx: Any, payload: Dict[str, Any], *, code: str = "OK", meta: Optional[Dict[str, Any]] = None) -> str:
    status = "ok" if code == "OK" else "error"
    return _publish_tool_result(ctx, ToolResult(status=status, code=code, meta=meta or {},
                                                text=json.dumps(payload, ensure_ascii=False, sort_keys=True)))


def _arg_error(ctx: Any, message: str) -> str:
    return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
                                                text=f"⚠️ TOOL_ARG_ERROR: {message}"))


def _failure(ctx: Any, exc: BaseException) -> str:
    return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_REPORTED_FAILURE",
                                                text=f"⚠️ TOOL_ERROR: chronicle unavailable: {type(exc).__name__}: {exc}"))


def _refused(ctx: Any, reason: str, detail: str = "", **fields: Any) -> str:
    payload = {"ok": False, "reason": reason, "detail": detail,
               **{key: value for key, value in fields.items() if value not in (None, (), [])}}
    return _reply(ctx, payload, code="TOOL_REPORTED_FAILURE")


def _not_activated(ctx: Any, exc: _NotActivated) -> str:
    receipt = exc.receipt
    detail = "; ".join(str(part) for part in (receipt.get("kind"), receipt.get("reason"), receipt.get("detail"))
                       if part)
    return _refused(ctx, "memory_not_activated",
                    f"memory is not active ({detail}): the one-time legacy memory import has not completed "
                    "or the journal cannot be opened; nothing was read or written",
                    conflict_ids=list(receipt.get("conflict_ids") or ()))


def _published(ctx: Any, result: PublishResult, **extra: Any) -> str:
    """Saved: the record's address, its revision and sequence. Refused: ids and heads, never text."""
    if not result.ok:
        return _refused(ctx, result.reason, result.detail, current_revision=result.current_revision,
                        current_head=result.current_head, conflict_ids=list(result.conflict_ids))
    record = result.record or {}
    payload = {"ok": True, "reason": result.reason, "kind": record.get("kind"), "node_id": record.get("id"),
               "room_id": record.get("room_id"), "sequence": record.get("sequence"),
               "revision": result.current_revision, "room_head": result.current_head, **extra}
    return _reply(ctx, {k: v for k, v in payload.items() if v is not None},
                  meta={"chronicle_record_id": str(record.get("id") or ""), "memory_written": True})


# --- page coverage, host stamp, quotes (also used by the Light fallback writer) -------------------

def _note_covers(root: Path, room: str, ids: Any) -> tuple:
    """A page may close selected notes even when no chat row remains open; no mark is affected."""
    if (not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i.strip() for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("covers.note_ids is a non-empty array of distinct note ids")
    store = _activated(root)
    notes = [store.get(ident) for ident in ids]
    if any(not note or note.get("kind") != "note" or str(note.get("room_id")) != room for note in notes):
        raise ValueError("covers.note_ids must resolve to notes of this room")
    tasks = list(dict.fromkeys(str(note["task_id"]) for note in notes if note.get("task_id")))
    from ouroboros.dialogue_positions import last_stream_position

    head = max(0, last_stream_position(root))  # an empty stream starts at position zero
    covers = {"room_id": room, "mode": "notes", "request": {"note_ids": ids},
              "rows": [f"note:{ident}" for ident in ids], "first": None, "last": None, "count": 0,
              "task_ids": tasks, "note_ids": ids, "stream_span": [head, head],
              "ts_span": source_time_span(note.get("ts") for note in notes)}
    return covers, {"rows": 0, "notes": len(notes), "by_author": {}}, []


def opening_refs(ctx: Any) -> List[str]:
    """The row digests of the opening this work was delivered (its origin message and its admitted opening): the
    writer's own, with its work's rows, under the read floor (``memory_coverage.sort_rows``)."""
    meta = getattr(ctx, "task_metadata", None)
    meta = meta if isinstance(meta, dict) else {}
    return [str(ref["row_sha256"]) for ref in (meta.get("origin_message_ref"), meta.get("admitted_opening_ref"))
            if isinstance(ref, dict) and ref.get("row_sha256")]


def record_left(store: ChronicleStore, reading: Any, author: Any, found: Any, wanted: Any = None) -> Optional[Dict[str, Any]]:
    """None when the writer knows this record at the revision asked (``memory_coverage.knows``; a revision later
    than the one it read is not known), else what a refusal names: its id, its kind and its exact reader."""
    from ouroboros.memory_coverage import knows
    from ouroboros.memory_reading import read_revision

    shown = store.interpret([found], sources=False)[0]
    versions = [found["id"], *(fix["id"] for fix in shown.get("corrections") or ())]
    top = read_revision(reading, found["id"], versions)  # the latest it was shown whole or read
    later = wanted in versions and top is not None and versions.index(wanted) > versions.index(top)
    if knows(reading, author, found) and not later:
        return None
    at = f", revision='{wanted}'" if wanted else ""
    return {"id": found["id"], "kind": found["kind"], "reader": f"memory_read(node_id='{found['id']}'{at})"}


def _held_copies(root: Path, picked: list, facts: Any, first: Optional[set] = None,
                 coordinates: Optional[Dict[int, int]] = None) -> Tuple[list, Dict[str, Any]]:
    """``picked`` without the copies their room's own read does not hold, and the bodies read to decide, by digest. The
    open-row projection (``memory_inventory.rooms_of_row`` by ``facts``, the projection's own) shows a Project every
    stored copy of an owner message its binding names, and a room a row written elsewhere at once, though that room's
    read reaches such a row through its derived appearance (``room_appearances._candidate``: no other row is shown
    outside its written chat but by a probe of that chat). A room reads the copies its rule admits
    (``chat_chain.room_holds``: of a bound opening the first stored, any its probes reach). A bound copy past the first
    (``first``: the positions their row address reads back, else one ``chat_chain.first_copies`` over the bound rows)
    is checked, and so is every copy, the first too, of a row written elsewhere that its appearance shows, while
    appearances are being derived over those copies (``room_appearances.pending_below``): one read of their bodies and
    one rule a room. A body no longer of the copy's digest (revised) is not held."""
    from ouroboros import dialogue_store as ds
    from ouroboros.dialogue_positions import chat_coordinates
    from ouroboros.room_appearances import _candidate, pending_below

    bound = {index for index, (_address, meta, _pos, other) in enumerate(picked)
             if any(other == str(chat) for key in meta.get("source_keys") or ()
                    for chat in facts.projects_by_source_key.get(tuple(key), ()))}
    if first is None and bound:
        first = chat_chain.first_copies(root, [picked[index][:3] for index in sorted(bound)])
    later = [index for index in sorted(bound) if picked[index][2] not in first]
    apart = [index for index, (address, meta, _pos, other) in enumerate(picked)
             if index not in bound and str(address.get("chat_id")) != other and _candidate(meta)]
    if (later or apart) and coordinates is None:  # the coordinate a projected address keeps, else one read
        coordinates = {pos: (address.get("hint") or {}).get("seq")
                       for address, _meta, pos, _other in (picked[index] for index in (*later, *apart))}
        if unknown := [pos for pos, seq in coordinates.items() if type(seq) is not int]:
            coordinates.update(chat_coordinates(root, unknown))
    elsewhere = sorted(coordinates[picked[index][2]] for index in apart)
    if elsewhere and pending_below(root, elsewhere[-1] + 1, elsewhere[0]):
        later += apart
    suspects: Dict[str, Dict[int, int]] = {}  # room -> index in ``picked`` -> coordinate
    for index in later:
        suspects.setdefault(picked[index][3], {})[index] = coordinates[picked[index][2]]
    if not suspects:
        return picked, {}
    bodies = ds.rows_at(root, "chat", (seq for seqs in suspects.values() for seq in seqs.values()))
    read: Dict[str, Any] = {}
    dropped = set()
    for other, seqs in suspects.items():
        same = {index: bodies[seq] for index, seq in seqs.items()
                if seq in bodies and chat_chain.source_row_id(bodies[seq].row) == picked[index][0]["row_sha256"]}
        held = {entry.seq for entry in chat_chain.room_holds(root, other)(same.values())}
        dropped.update(index for index, seq in seqs.items() if seq not in held)
        read.update((picked[index][0]["row_sha256"], entry.row) for index, entry in same.items())
    return [entry for index, entry in enumerate(picked) if index not in dropped], read


def _conversation_rows(root: Path, room: str, to_addr: Any) -> Tuple[str, List[Tuple[Dict[str, Any], Dict[str, Any], int, str]]]:
    """Open rows of every room of the conversation through ``to_addr``'s coordinate, returned in stream order.

    A resumed import can give an earlier coordinate a later stream position. The public bound names the reader's
    coordinate (as with a room page), while the return order and positions still serve the coverage facts. Each room
    gives the copies its own read holds (``_held_copies``, by the membership facts of the projection's own capture).
    ``to_addr`` is a row address, or the ``copy:<position>#<digest>`` a reader prints for a copy no row address reads
    back: one of these open copies still of that digest, else (sealed, or in a room without open rows) one that a
    room of this conversation the row is in holds (``chat_chain._bound``): another thread of a place conversation,
    a Project's own read.
    """
    from ouroboros import dialogue_store as ds
    from ouroboros.dialogue_positions import chat_coordinates, ordinal_at
    from ouroboros.memory_view_conversations import conversation_of

    copy = isinstance(to_addr, str) and to_addr.strip().startswith("copy:")
    if copy:  # its form and the digest at its position are checked here, its room below
        cutoff = chat_chain._bound(root, to_addr)
        row = getattr(ds.row_at(root, "chat", cutoff), "row", None)
    else:
        row, found = chat_chain.resolve_row(root, to_addr)
        cutoff = found["seq"] if row is not None else None
    ordinal = ordinal_at(root, "chat", cutoff) if row is not None else None
    if row is None or ordinal is None or ordinal.pos is None:
        raise ValueError("covers.to names no readable row of this conversation")
    with capture(root, view_plan=memory_inventory.tail_read_plan()):  # ``open_rows_by_room``'s: one membership snapshot
        facts, opened = memory_inventory.membership_facts(root), memory_inventory.open_rows_by_room(root)
    named = [({}, row, ordinal.pos)]
    key = conversation_of(room, named, [], facts.project_chat_ids)[0]
    candidates = [(address, meta, pos, other) for other, entries in opened.items()
                  if conversation_of(other, entries, [], facts.project_chat_ids)[0] == key
                  for address, meta, pos in entries]
    coordinates = chat_coordinates(root, (entry[2] for entry in candidates))
    picked, read = _held_copies(root, [entry for entry in candidates if coordinates[entry[2]] <= cutoff], facts,
                                coordinates=coordinates)
    if copy and not any(coordinates[entry[2]] == cutoff and entry[0]["row_sha256"] == to_addr.strip().rpartition("#")[2]
                        for entry in picked):  # a revised text there is not this copy: ``_bound`` says row_mismatch
        rooms = dict.fromkeys([*memory_inventory.rooms_of_row(memory_inventory.row_meta(row), facts), room])
        homes = [other for other in rooms if conversation_of(other, named, [], facts.project_chat_ids)[0] == key]
        for other in homes:  # the room whose reader printed it holds it; row_missing and row_mismatch hold everywhere
            try:
                chat_chain._bound(root, to_addr, other)
                break
            except chat_chain.RowAddressError as exc:
                if str(exc) != "row_not_in_room" or other == homes[-1]:
                    raise
    if not any(other == room for *_rest, other in picked):
        raise ValueError("a conversation page lives in a room it seals: room_id names a room of that conversation "
                         "with open rows up to covers.to")
    texts = {**chat_chain.rows_by_address(root, [address for address, *_rest in picked
                                                 if address["row_sha256"] not in read]), **read}
    return key, sorted(((address, texts.get(address["row_sha256"], meta), pos, other)
                        for address, meta, pos, other in picked), key=lambda item: (item[2], item[3]))


def _page_covers_hint(room: str) -> str:
    if room == LEGACY_ROOM_ID:
        return ("The legacy room has no chat rows. For a page about notes, use covers={note_ids} with the "
                "exact note IDs; if available, memory_read(room_id='legacy') lists the room's records.")
    return (f"If available, memory_read(room_id={room!r}, rows=true) prints row addresses; narrow by period or "
            "task_id if needed. Use covers={from, to} only if your page retells the entire inclusive room range. "
            "Use {task_ids} for selected tasks or {note_ids} for notes. {to} covers the open room rows up to "
            "that address; {to, conversation: true} the conversation's; each only what its author was shown or read.")


class _CoverageSelection(NamedTuple):
    covers: Dict[str, Any]
    facts: Dict[str, Any]
    rows: List[RowEntry]  # one representative per digest, for callers without a read floor
    occurrences: List[RowEntry]  # each physical copy selected by the request; evidence is checked before coalescing


def _select_coverage(root: Path, room: str, lineage: Dict[str, Any], *, from_addr: Any = None, to_addr: Any = None,
                     task_ids: Any = None, note_ids: Any = None, conversation: bool = False) -> _CoverageSelection:
    rooms: Dict[str, List[str]] = {}
    if conversation and (from_addr or not to_addr or task_ids is not None or note_ids is not None):
        raise ValueError("covers.conversation takes {to}: the open rows of every room of that row's conversation up to it")
    if note_ids is not None:
        if task_ids is not None or from_addr or to_addr:
            raise ValueError("covers.note_ids is a separate coverage choice, without row bounds or task_ids")
        return _CoverageSelection(*_note_covers(root, room, note_ids), [])
    if task_ids is not None and (from_addr or to_addr):
        raise ValueError("covers is either {from, to}, {to} or {task_ids}, not both")
    if task_ids is not None:
        if not isinstance(task_ids, (list, tuple)):
            raise ValueError("covers.task_ids is a list of task ids")
        from ouroboros.dialogue_store import meta
        from ouroboros.store_bindings import one_read  # D15->D17 is lazy-only

        with one_read():  # the strict task read also supplies membership to the open-rows check
            revision = meta(root, "chat_text_revision")  # ``revise_text`` keeps a row's coordinate, not its identity
            found, request, mode = task_rows(root, room, task_ids), {"task_ids": [str(t) for t in task_ids]}, "tasks"
            # Like {to}: the task's rows still open; when none is left, the store names the existing seals.
            still = memory_inventory.open_candidate_rows(root, room, found)
            if meta(root, "chat_text_revision") != revision:
                opened = {address["row_sha256"] for address, _row, _pos in memory_inventory.open_room_rows(root, room)}
                still = [entry for entry in found if entry[0]["row_sha256"] in opened]
                if not still:  # the full-selection fallback must not name vanished sources
                    live = chat_chain.held_from(root, room, found, 0)
                    found = [entry for entry in found if entry[0]["row_sha256"] in live]
            found = still or found
    elif conversation:  # S3: the whole conversation's open rows, each in its own room, up to the address
        key, picked = _conversation_rows(root, room, to_addr)
        for address, _row, _pos, other in picked:
            rooms.setdefault(other, []).append(address["row_sha256"])
        rooms = {other: list(dict.fromkeys(refs)) for other, refs in rooms.items()}  # ``page_rows``: a ref once a room
        found, request, mode = [entry[:3] for entry in picked], {"to": to_addr, "conversation": True}, "conversation"
    elif to_addr and not from_addr:  # "up to here": the room's open copies, as the view counts them, to the address
        open_rows = {(address["row_sha256"], pos) for address, _meta, pos in memory_inventory.open_room_rows(root, room)}
        found = [entry for entry in chat_chain.iter_room_rows(root, room, to_addr=to_addr)
                 if (entry[0]["row_sha256"], entry[2]) in open_rows]  # an older copy is not the open one past it
        request, mode = {"to": to_addr}, "open_to"
    else:
        if not from_addr or not to_addr:
            raise ValueError(_page_covers_hint(room))
        found = list(chat_chain.iter_room_rows(root, room, from_addr=from_addr, to_addr=to_addr))
        request, mode = {"from": from_addr, "to": to_addr}, "range"
    seen, rows = set(), []
    for entry in found:
        ref = entry[0]["row_sha256"]
        if ref not in seen:
            seen.add(ref)
            rows.append(entry)
    if not rows:
        raise ValueError(f"covers resolve to no {'open ' if mode in ('open_to', 'conversation') else ''}row of "
                         f"{'the conversation of ' if mode == 'conversation' else ''}room {room}")
    tasks = list(dict.fromkeys([str(row.get("task_id")) for _a, row, _p in rows if row.get("task_id")]
                               + list(selected_tasks(request.get("task_ids") or ()))))
    store = _existing_store(root)
    notes: List[str] = []
    for each in (rooms or {room: ()}) if store is not None else ():  # a task's notes go with its rows, in their room
        sealed = store.sealed_row_refs(each)
        held = [record["id"] for record in store.records(each, kinds=["note"])
                if str(record.get("task_id") or "") in tasks and f"note:{record['id']}" not in sealed]
        notes += held
        if rooms:
            rooms[each] = list(dict.fromkeys([*rooms[each], *(f"note:{ident}" for ident in held)]))
    authors = Counter(row_author(row, pos=pos, **lineage)["kind"] for _a, row, pos in rows)
    first, last, span = reader_ends(root, rows, ordered=mode not in STREAM_ORDER)  # rows keep their selector's order
    covers = {"room_id": room, "mode": mode, "request": request,
              "rows": [address["row_sha256"] for address, _r, _p in rows] + [f"note:{n}" for n in notes],
              "first": first, "last": last, "count": len(rows), "task_ids": tasks, "note_ids": notes,
              "ts_span": source_time_span(row.get("ts") for _a, row, _p in rows), "stream_span": span,
              **({"conversation": key, "rooms": rooms} if rooms else {})}
    facts = {"rows": len(rows), "notes": len(notes), "by_author": dict(sorted(authors.items())),
             **({"rooms": len(rooms)} if rooms else {})}
    return _CoverageSelection(covers, facts, rows, found)


def _expand(root: Path, room: str, lineage: Dict[str, Any], **selector: Any
            ) -> Tuple[Dict[str, Any], Dict[str, Any], List[RowEntry]]:
    """Coverage geometry without a writer's reading record (the Light input and non-publishing previews)."""
    result = _select_coverage(root, room, lineage, **selector)
    return result.covers, result.facts, result.rows


def page_covers(root: Any, room_id: Any, *, from_addr: Any = None, to_addr: Any = None,
                task_ids: Any = None, note_ids: Any = None) -> Dict[str, Any]:
    """The exact row set a page request names, with its coverage facts and the rows read.

    ``{"covers", "coverage_facts", "rows": [(address, row), ...]}``. ``from_addr``/``to_addr``
    bound the room's stream inclusively; ``to_addr`` alone takes the room's open rows up to it;
    ``task_ids`` takes those tasks' rows and the owner's words bound to them. Unresolved bounds
    raise ``chat_chain.RowAddressError``.
    """
    covers, facts, rows = _expand(Path(root), str(room_id), row_lineage(Path(root)), from_addr=from_addr,
                                  to_addr=to_addr, task_ids=task_ids, note_ids=note_ids)
    return {"covers": covers, "coverage_facts": facts, "rows": [(address, row) for address, row, _p in rows]}


def page_room_label(root: Any, room_id: Any, rows: Iterable[Any] = ()) -> str:
    """The room's label as it reads now (``memory_view.room_labeler``), recorded on a page at publication
    (``metadata.room_label``): the story names the room from it even when no row of the room is left open."""
    from ouroboros.memory_view import room_labeler

    sample = next((row for _address, row, *_pos in reversed(list(rows))
                   if isinstance(row, dict) and (row.get("transport") or row.get("presence_provenance"))), None)
    return room_labeler(Path(root))(room_id, sample)


def host_stamp(root: Any, task_ids: Iterable[Any], *, rows: Iterable[Any] = ()) -> Dict[str, Any]:
    """The host's facts about each covered task, so a page cannot silently call a failure done.

    ``{"tasks": [...], "computed_at"}``. The facts are ``terminal_projection.stamp_facts``:
    per task, its terminal projection row, then its host facts row (both among ``rows``,
    the page's already-read ``(address, row)`` pairs), then the strict task result,
    else ``not_recorded``.
    """
    from ouroboros.terminal_projection import stamp_facts  # D15->D17 is lazy-only

    return {"tasks": list(stamp_facts(root, task_ids, rows=rows).values()), "computed_at": utc_now_iso()}


def _quote_resolver(root: Path, lineage: Dict[str, Any],
                    positions: Optional[Dict[str, int]] = None) -> QuoteResolver:
    """``address -> (sources, author kind)`` for ``verify_quotes``; reads chat, takes no lock. The sources are
    ``quote_parts``, one per field, ``()`` when the row holds none of its speaker's words (a press, a host's card)."""
    def resolve(address: Any) -> Optional[Tuple[QuoteSource, str]]:
        try:
            row, found = chat_chain.resolve_row(root, address)
        except ValueError:
            return None
        if row is None:
            return None
        try:
            author = row_author(row, pos=None, **lineage)
        except TypeError:  # a pre-epoch candidate needs its stream position
            sha = found["address"]["row_sha256"]
            pos = (positions or {}).get(sha)
            pos = pos if pos is not None else chat_chain.stream_position_of(root, found["address"])
            if pos is None:
                return None
            author = row_author(row, pos=pos, **lineage)
        return quote_parts(row, root), author["kind"]
    return resolve


def check_quotes(root: Any, quotes: Any) -> Tuple[bool, Optional[int]]:
    """Each quote is an exact substring of the row at its address, by the named speaker class.

    ``(True, None)`` or ``(False, index of the first failing quote)``.
    """
    resolver = _quote_resolver(Path(root), row_lineage(Path(root)))
    for index, quote in enumerate(quotes or ()):
        if verify_quotes([quote], resolver) is not None:
            return False, index
    return True, None
