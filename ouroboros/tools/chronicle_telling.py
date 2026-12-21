"""``chronicle_write(kind='telling')``: one text that stands in place of what it retells.

The writer names what the telling stands over (``over``): rows of any rooms by the selectors a page takes
(``tools.chronicle_coverage._select_coverage``), earlier records by id, or a room's records that nothing holds. The host turns that
into an exact set before the publication lock, in this order:

1. *One holder.* A row another acting record seals and a record another holds are left, each with its holder's id
   (``ChronicleStore.row_holders``, ``holder_of``): to take what is held one stands over its holder.
2. *The read floor, for every author* (``memory_coverage.sort_rows``, ``knows``, over ``memory_reading``'s record):
   a row or record is taken when its author was shown it whole or read it; the author's own work's rows and the
   opening that work was delivered are its own; a finished work's task rows and established replies are taken
   through that work's gist when the gist was carried whole, and are recorded as such (``over.through_gist``),
   never as rows read. A delegated author takes no row of running work. What is not taken is left where it stood
   and named with its reader ranges (``over.left``); only when nothing at all is taken is the write refused.
3. *Publication* (``ChronicleStore.publish_telling``): quotes verified as a page's are, each covered task stamped
   with the host's recorded outcome, the revision of each record frozen as the author read it, and where the
   telling stands recorded while its rows are in hand (``over.scope``, ``_scope``): the conversations of what it
   stands over, so the view reads its scope and never guesses it. A holder that appeared meanwhile refuses the
   transaction once; the set is then built again and the outcome reported.

A delegated child's or nanny's telling over a record that is neither a legacy section nor its own draft is an
offer (the store decides, ``chronicle_rules.offers``): it takes nothing until the integrating mind accepts it, by a
decision or by naming it in ``accept`` of its own telling.
The receipt (``memory_fold_receipt.telling_lines``) is read from the committed record alone, so the same call
again returns the first receipt and writes nothing; its reply says so (``repeated``), with the telling it already
wrote and that more is taken by a new telling standing over that one.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, TypeVar

from ouroboros import chat_chain, memory_coverage as coverage, memory_fold_receipt as receipts
from ouroboros.chronicle_import import LEGACY_ROOM_ID, row_lineage
from ouroboros.memory_view_telling import UNKNOWN_KEY
from ouroboros.chronicle_store import ChronicleStore, PublishResult
from ouroboros.chronicle_task_coverage import selected_tasks
from ouroboros.dialogue_provenance import owner_speech, row_class
from ouroboros.memory_reading import read_revision, record_of
from ouroboros.tool_call_log import chronicle_lead_metadata
from ouroboros.tools.chronicle_coverage import (_arg_error, _published, _quote_resolver, _refused, _room,
                                                _select_coverage, host_stamp, opening_refs, page_room_label)

Entry = Tuple[Dict[str, Any], Dict[str, Any], int]
_RoomKey = TypeVar("_RoomKey", str, Tuple[str, str])
_STANDING = ("page", "part", "legacy", "telling")  # what {tellings_of} lists of a room; an account is named by id
_TAKEN_BY_ID = (*_STANDING, "account")
_GAPS = ("gap", "cursor_gap")  # the import's records of something missing (``chronicle_import``): no retelling
_SELECTOR = frozenset({"room_id", "from", "to", "conversation", "task_ids", "note_ids"})
OVER_HINT = ("over is a list; each item is a record id or {id, revision} (an earlier page, part, legacy section, "
             "account or telling), {tellings_of: {room_id}} (that room's pages, parts, legacy sections and tellings "
             "that nothing holds), or a row selector of any room: {room_id, to}, {room_id, from, to}, {room_id, to, "
             "conversation: true}, {room_id, task_ids} or {room_id, note_ids} (room_id defaults to this task's room)")


def _parse(over: Any, cite: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Any], List[Dict[str, Any]]]:
    """``(row selectors, records named, rooms whose unheld records are asked for, records cited)``."""
    def named(item: Any) -> Optional[Dict[str, Any]]:
        if isinstance(item, str) and item.strip():
            return {"id": item.strip()}
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip() and set(item) <= {"id", "revision"}:
            return {key: str(value) for key, value in item.items() if value}
        return None

    if not isinstance(over, list) or not isinstance(cite, list) or not (over or cite):
        raise ValueError("No telling was written: " + OVER_HINT + "; cite is a list of record ids or {id, revision}")
    selectors, records, rooms = [], [], []
    for item in over:
        if (ref := named(item)) is not None:
            records.append(ref)
        elif isinstance(item, dict) and set(item) == {"tellings_of"} and isinstance(item["tellings_of"], dict):
            unknown = sorted(set(item["tellings_of"]) - {"room_id"})
            if unknown:  # a misspelt or narrowing key is never read as "this task's room, all of it"
                raise ValueError("No telling was written: tellings_of does not know "
                                 + ", ".join(repr(key) for key in unknown)
                                 + "; its form is {tellings_of: {room_id}} (room_id defaults to this task's room)")
            rooms.append(item["tellings_of"].get("room_id"))
        elif isinstance(item, dict) and set(item) <= _SELECTOR and set(item) & {"to", "task_ids", "note_ids"}:
            selectors.append(item)
        else:
            raise ValueError("No telling was written: " + OVER_HINT)
    cited = [named(item) for item in cite]
    if None in cited:
        raise ValueError("No telling was written: cite is a list of record ids or {id, revision}")
    return selectors, records, rooms, cited


def _span(room: str, entries: List[Entry], first_copies: set, **more: Any) -> Dict[str, Any]:
    first, last = (chat_chain.reader_address(entry, first_copies) for entry in (entries[0], entries[-1]))
    return {"room": room, "count": len(entries), "from": first, "to": last, **more,
            **({"scope": coverage.LEFT_RANGE} if len(entries) > 1 else {}),
            "reader": f"memory_read(room_id='{room}', rows=true, from='{first}', to='{last}')"}


def _once(entries: List[Entry]) -> List[Entry]:
    """Each row's first copy among ``entries`` (in coordinate order: the one a reader reaches first), in that order."""
    kept: Dict[str, Entry] = {}
    for entry in entries:
        kept.setdefault(entry[0]["row_sha256"], entry)
    return list(kept.values())


def _by_room(pairs: Iterable[Tuple[_RoomKey, Entry]], *, stream_order: bool = True) -> Dict[_RoomKey, List[Entry]]:
    out: Dict[_RoomKey, List[Entry]] = {}
    for room, entry in pairs:
        out.setdefault(room, []).append(entry)
    if stream_order:
        for entries in out.values():
            entries.sort(key=lambda entry: entry[2])
    return dict(sorted(out.items()))


def _facts(root: Path, store: ChronicleStore, lineage: Mapping[str, Any], taken: List[Tuple[str, Entry]],
           held: List[Mapping[str, Any]], quotes: List[Any], bounded: Mapping[str, List[Entry]],
           first: set) -> Dict[str, Any]:
    """Facts of what was taken, read from the rows and records the write read; no verdict. ``by_author`` counts
    every speaker class; the facts named my human's count the rows the owner-speech rule names
    (``dialogue_provenance.owner_speech``): in a place another participant's row is a person's, never my human's.
    ``last_human`` uses the last taken row and later replies in coordinate order: a resumed import can invert
    their stream positions."""
    classes = [(room, entry, (author := row_class(entry[1], pos=entry[2], **lineage)["author"]).get("kind"),
                owner_speech(entry[1], author)) for room, entry in taken]
    mine = {(str(q.get("address")), str(q.get("text"))) for q in quotes if isinstance(q, Mapping)}
    quoted = {address for address, _text in mine}
    kept = [(str(q.get("address")), str(q.get("text"))) for found in held for q in found.get("quotes") or ()
            if isinstance(q, Mapping) and q.get("speaker") == "human"]
    shas, ids = {entry[0]["row_sha256"] for _room, entry in taken}, {str(found["id"]) for found in held}
    marks = [mark.get("target_ref") if isinstance(mark.get("target_ref"), Mapping) else {} for mark in store.active_marks(None)]
    last = {room: entry for room, entry, _kind, owner in classes if owner and entry is bounded[room][-1]}
    waiting = [room for room, entry in sorted(last.items()) if not any(
        row_class(row, pos=pos, **lineage)["author"].get("kind") == "ouroboros"
        for _address, row, pos in chat_chain.iter_room_rows(root, room, from_addr=chat_chain.reader_address(entry, first)))]
    return {"by_author": dict(sorted(Counter(str(kind) for _room, _entry, kind, _owner in classes).items())),
            "human_rows": sum(owner for _room, _entry, _kind, owner in classes),
            "human_rows_quoted": sum(owner and chat_chain.format_address(entry[0]) in quoted
                                     for _room, entry, _kind, owner in classes),
            "record_human_quotes": len(kept), "record_human_quotes_carried": sum(quote in mine for quote in kept),
            "marks": sum(ref.get("kind") == "chronicle" and str(ref.get("id")) in ids or ref.get("row_sha256") in shas
                         for ref in marks),
            "last_human": waiting}


def _scope(root: Path, rooms: Mapping[str, Any], taken: List[Tuple[str, Entry]], held: List[Mapping[str, Any]],
           bounded: Mapping[str, List[Entry]], first: set, copied: set) -> Dict[str, Any]:
    """Where the telling stands, as facts its readers cannot recompute once its rows are sealed; no verdict.

    ``conversations``: the conversation of each room it takes rows or notes in and of each record it holds, by the
    key ``{to, conversation: true}`` gathers rooms by (``memory_view_conversations.conversation_of`` over the room's
    open rows, else its sealed ones, as the view reads a room); a telling under it gives the ones it recorded.
    ``across``: the records under it that belong to no one conversation: an account, a telling that recorded
    none (through a telling under it, that one's own), and a record of the import's pseudo-room, whose provenance
    is unknown (a mixed era, a flat summary, a part over them). ``ts_span`` and ``stream_span``: of the rows it takes;
    ``rooms``: each room's first and last taken row by physical coordinate (``bounded``, ordered so), the bounds its
    rows are read back within, as a reader names them (``chat_chain.reader_address``), and ``copies``, exact positions
    for repeated, contested or non-first members (``memory_coverage.copy_hints``)."""
    from ouroboros import memory_inventory
    from ouroboros.chronicle_store import source_time_span
    from ouroboros.memory_view_conversations import conversation_of

    projects = memory_inventory.membership_facts(root).project_chat_ids
    rows: Dict[str, Dict[str, List[Entry]]] = {}

    def key_of(room: str) -> str:
        key = conversation_of(room, [], [], projects)[0]  # Main and a Project are their own, without a row
        if key == f"room:{room}" and room.lstrip("-").isdigit():  # a place names itself in its rows' own facts
            if not rows:
                rows["sealed"] = {}
                rows["open"] = memory_inventory.open_rows_by_room(root, sealed=rows["sealed"])
            key = conversation_of(room, rows["open"].get(room) or rows["sealed"].get(room, []), [], projects)[0]
        return key

    # The import's pseudo-room holds retellings whose rooms it could not tell: unknown provenance is no conversation,
    # so what lies there is named across, as an account is, never under a key of its own.
    keys = {key_of(str(room)) for room in rooms if str(room) != LEGACY_ROOM_ID}
    across = [UNKNOWN_KEY] if any(str(room) == LEGACY_ROOM_ID for room in rooms) else []  # a note taken there
    for found in held:
        recorded = found["over"].get("scope") if found["kind"] == "telling" else None
        if isinstance(recorded, Mapping) and UNKNOWN_KEY in (recorded.get("conversations") or ()):
            across.append(str(found["id"]))  # written before the rule: it recorded the pseudo-room as a conversation
            keys.update(str(key) for key in recorded["conversations"] if key != UNKNOWN_KEY)
            across += [str(ident) for ident in recorded.get("across") or () if str(ident) not in across]
        elif isinstance(recorded, Mapping) and (recorded.get("conversations") or recorded.get("across")):
            keys.update(str(key) for key in recorded.get("conversations") or ())
            across += [str(ident) for ident in recorded.get("across") or () if str(ident) not in across]
        elif found["kind"] in ("account", "telling") or str(found["room_id"]) == LEGACY_ROOM_ID:
            across.append(str(found["id"]))
        else:
            keys.add(key_of(str(found["room_id"])))
    entries = [entry for _room, entry in taken]
    return {"conversations": sorted(keys), **({"across": across} if across else {}),
            **({"ts_span": source_time_span(entry[1].get("ts") for entry in entries),
                "stream_span": [min(entry[2] for entry in entries), max(entry[2] for entry in entries)],
                "rooms": {room: {"from": chat_chain.reader_address(held[0], first),
                                 "to": chat_chain.reader_address(held[-1], first),
                                 **({"copies": hints} if (hints := coverage.copy_hints(held, copied, first)) else {})}
                          for room, held in bounded.items()}} if entries else {})}


def _pinned(selectors: List[Dict[str, Any]], taken: List[Tuple[str, Entry]], filed: Mapping[Any, Any], *,
            mixed_rooms: bool) -> set:
    """Name a selected copy whose historical scope, open membership or task binding might be lost. Reuse
    ``first_copies``' slots: an extra row in a slot can be a rival copy or another text at the same time."""
    task = any(selector.get("task_ids") is not None for selector in selectors)
    keep_openings = task or len(selectors) > 1 or any(s.get("conversation") is True for s in selectors)
    pinned = coverage.opening_pins((entry for _, entry in taken), filed) if keep_openings else set()
    wide = mixed_rooms or any(selector.get("to") and not selector.get("from") for selector in selectors)
    if len(selectors) < 2 or not (wide or task):
        return pinned
    here = Counter((room, chat_chain.row_slot(row)) for room, (_address, row, _pos) in taken)
    return pinned | {address["row_sha256"] for room, (address, row, _pos) in taken
                     if len(filed.get(slot := chat_chain.row_slot(row), ())) > here[room, slot]}


def _answer(ctx: Any, result: PublishResult, store: ChronicleStore) -> str:
    """The reply of a saved (or repeated) telling, from its committed record alone."""
    record = result.record or {}
    over, offer = record["over"], bool((record.get("metadata") or {}).get("candidate"))
    repeated = None
    if result.current_revision is None:  # the same call again: the record as it stands now
        result = result._replace(current_revision=store.interpret([record], sources=False)[0].get("revision"))
        # Said in words: what the first receipt left may have been read since, and this call still takes none of it.
        repeated = (f"this same call already wrote telling {record['id']}: nothing was written or taken now. To take "
                    f"more, write a new telling that stands over {record['id']} and what is still open")
    return _published(ctx, result, offer=offer or None, repeated=repeated, records=len(over["tellings"]), cites=len(record.get("cite") or ()),
                      rows=sum(not str(ref).startswith("note:") for refs in over["rooms"].values() for ref in refs),
                      rooms=sorted(over["rooms"]), left=over.get("left"), through_gist=over.get("through_gist"),
                      effect=receipts.fold_receipt(record, lambda: receipts.telling_lines(record),
                                                   (lambda: receipts.OFFERED) if offer else (lambda: receipts.CLOSE)))


def write_telling(ctx: Any, root: Path, store: ChronicleStore, author: Dict[str, Any], a: Dict[str, Any],
                  retried: bool = False) -> str:
    over, cite, quotes = a.get("over") or [], a.get("cite") or [], a.get("quotes") or []
    selectors, named, open_rooms, cited = _parse(over, cite)
    home, accept = _room(ctx, root, a["room_id"]), [str(offer) for offer in a.get("accept") or ()]
    if accept and not str(a.get("reason") or "").strip():
        return _arg_error(ctx, "No telling was written: accept takes helpers' offers with it, and that needs reason")
    named += [{"id": offer} for offer in accept if offer not in {ref["id"] for ref in named}]
    ident = hashlib.sha256(json.dumps([author.get("task_id"), home, a["text"], over, cite, accept, quotes], sort_keys=True,
                                      ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:32]
    while (first := store.get(ident)) is not None:  # the same call again returns its first receipt and writes nothing
        if first.get("kind") == "telling" and store.interpret([first], sources=False)[0].get("status") != "rejected":
            return _answer(ctx, PublishResult(True, "unchanged", first), store)
        ident = hashlib.sha256(ident.encode("ascii")).hexdigest()[:32]  # withdrawn since: this call writes anew
    reading, lineage = record_of(ctx), row_lineage(root)
    left: Dict[str, List[Dict[str, Any]]] = {}  # what stays where it stood, by reason, with its readers
    picked: Dict[Tuple[str, str], Dict[int, Entry]] = {}  # room and digest -> selected physical copies
    notes: Dict[Tuple[str, str], None] = {}
    selected: Dict[str, set[str]] = {}  # a running task protects its opening in every room
    asked_rooms: set[str] = set()
    for selector in selectors:
        room = _room(ctx, root, selector.get("room_id"))
        try:
            covers, _facts_of, _rows, occurrences = _select_coverage(
                root, room, lineage, from_addr=selector.get("from"), to_addr=selector.get("to"),
                task_ids=selector.get("task_ids"), note_ids=selector.get("note_ids"),
                conversation=selector.get("conversation") is True)
        except chat_chain.RowAddressError as exc:
            return _refused(ctx, "target_missing", "No telling was written: a row address in over does not resolve: "
                            f"{exc.resolution.get('status')}", selector=selector)
        except ValueError as exc:  # a selector that names nothing there: said, and the rest of the telling goes on
            left.setdefault("empty", []).append({"selector": json.dumps(selector, ensure_ascii=False, sort_keys=True),
                                                 "why": str(exc)})
            continue
        where = {str(ref): str(each) for each, refs in (covers.get("rooms") or {}).items() for ref in refs}
        if occurrences:
            asked_rooms.add(room)
        tasks = selected_tasks(selector.get("task_ids") or ())
        for entry in occurrences:
            ref = entry[0]["row_sha256"]
            key = where.get(ref, room), ref
            picked.setdefault(key, {}).setdefault(entry[2], entry)
            if tasks:
                selected.setdefault(ref, set()).update(tasks)
        for ref in covers["rows"]:
            if str(ref).startswith("note:"):
                notes.setdefault((where.get(str(ref), room), str(ref)[5:]))
    # --- one holder: what another acting record seals is left, with its holder --------------------------------
    asked: Dict[str, List[str]] = {}
    for room, ref in [*picked, *((room, "note:" + note) for room, note in notes)]:
        asked.setdefault(room, []).append(ref)
    sealed = store.row_holders(asked) if asked else {}
    held_rows = _by_room((((sealed[key], key[0]), entry) for key, copies in picked.items() if key in sealed
                          for entry in copies.values()), stream_order=False)
    # --- the read floor ------------------------------------------------------------------------------------------
    sorted_rows = coverage.sort_rows(root, reading, author, ((key[0], entry) for key, copies in picked.items()
                                     if key not in sealed for entry in copies.values()), lineage, opening_refs(ctx),
                                     selected)
    left_rows = {name: _by_room(sorted_rows[name], stream_order=False) for name in (coverage.UNREAD, coverage.RUNNING)}
    taken = sorted_rows[coverage.READ] + sorted_rows[coverage.GIST]
    bounded = _by_room(taken, stream_order=False)  # each room's taken rows again, for its reader bounds (``_scope``)
    coverage.order_reader_groups(root, (*held_rows.values(), *bounded.values(), *(
        entries for rooms in left_rows.values() for entries in rooms.values())), position=lambda entry: entry[2])
    excluded = {(("held", holder), room): _once(entries) for (holder, room), entries in held_rows.items()}
    excluded.update({((name, ""), room): entries for name, rooms in left_rows.items() for room, entries in rooms.items()})
    spans = list(coverage.left_ranges(root, ((room, entry) for (room, _), copies in picked.items()
                                             for entry in copies.values()), excluded))
    memo: Dict[str, dict] = {}  # ``first_copies``' reads of each key, kept for ``_pinned``
    first = chat_chain.first_copies(root, [*(entry for _room, entry in taken), *(
        entry for _, _, entries in spans for entry in (entries[0], entries[-1]))], memo)
    for (name, holder), room, entries in spans:
        left.setdefault(name, []).append(_span(room, entries, first, **({"holder": holder} if holder else {})))
    for room, note in notes:
        if (room, "note:" + note) in sealed:
            left.setdefault("held", []).append({"id": note, "kind": "note", "holder": sealed[room, "note:" + note]})
    rooms_out: Dict[str, List[str]] = {room: [entry[0]["row_sha256"] for entry in entries]
                                       for room, entries in _by_room(taken).items()}
    busy = set()
    if notes and coverage.delegated(author):  # a delegated author seals no note of running work either
        from ouroboros.task_store import task_facts

        busy = set(task_facts(root, where="status=?", params=("running",)))
    for room, note in notes:
        found = store.get(note) or {}
        if (room, "note:" + note) in sealed:
            continue
        if str(found.get("task_id")) in busy:
            left.setdefault("running", []).append({"id": note, "kind": "note"})
        elif coverage.knows(reading, author, found):
            rooms_out.setdefault(room, []).append("note:" + note)
        else:
            left.setdefault("unread", []).append({"id": note, "kind": "note", "reader": f"memory_read(node_id='{note}')"})
    # --- records: named by id, a room's unheld ones, and the cited -----------------------------------------------
    members: List[Dict[str, Any]] = []
    held_records: List[Dict[str, Any]] = []
    revisions = reading.get("revisions") or {}

    def consider(ref: Mapping[str, Any], cited_only: bool = False) -> Optional[Dict[str, Any]]:
        found = store.get(ref["id"])
        if found is None:
            raise LookupError(ref["id"])
        if found["kind"] not in _TAKEN_BY_ID and not cited_only:
            raise ValueError(f"No telling was written: over names {found['kind']} {found['id']}; a telling stands over "
                             "pages, parts, legacy sections, accounts and tellings by id, and a note by {note_ids}")
        shown = store.interpret([found], sources=False)[0]
        status, holder = shown.get("status"), None if cited_only else store.holder_of(found["id"])
        versions = [found["id"], *(fix["id"] for fix in shown.get("corrections") or ())]
        read_at, wanted = revisions.get(found["id"]), ref.get("revision")
        item = {"id": found["id"], "kind": found["kind"]}
        if holder is not None:
            left.setdefault("held", []).append({**item, "holder": holder})
        elif not cited_only and (status == "rejected" or status == "candidate" and found["id"] not in accept):
            left.setdefault("not_acting", []).append({**item, "why": "withdrawn" if status == "rejected" else
                                                      "a pending offer: name it in accept, with reason, to take it"})
        elif not coverage.knows(reading, author, found) or (  # named: later than every revision shown whole or read
                wanted in versions and (top := read_revision(reading, found["id"], versions)) is not None
                and versions.index(wanted) > versions.index(top)):
            at = f", revision='{wanted}'" if wanted else ""
            left.setdefault("unread", []).append({**item, "reader": f"memory_read(node_id='{found['id']}'{at})"})
        else:  # the revision named, else the one the reading record holds, else the current one (the store's default)
            return {"id": found["id"], **({"revision": wanted or read_at} if wanted or read_at else {})}
        return None

    try:
        for ref in named:
            if (taken_ref := consider(ref)) is not None and taken_ref["id"] not in {m["id"] for m in members}:
                members.append(taken_ref)
                held_records.append(store.get(taken_ref["id"]))
        cites = [kept for ref in cited if (kept := consider(ref, cited_only=True)) is not None]
    except LookupError as exc:
        return _refused(ctx, "target_missing", "No telling was written: over or cite names a record that is not in "
                        "this chronicle", conflict_ids=[str(exc.args[0])])
    for room in (_room(ctx, root, each) for each in open_rooms):
        unread = 0
        for standing in store.room_records(room, kinds=_STANDING):
            if (standing.get("folded_into") or standing.get("held_by") or store.holder_of(standing["id"])
                    or standing["id"] in {m["id"] for m in members}):
                continue
            if (standing.get("metadata") or {}).get("legacy_type") in _GAPS:
                continue  # what is missing stays said where it stands: a gap is named by its id or not at all
            if coverage.knows(reading, author, standing):
                at = revisions.get(standing["id"])
                members.append({"id": standing["id"], **({"revision": at} if at else {})})
                held_records.append(standing)
            else:
                unread += 1
        if unread:
            left.setdefault("unread", []).append({"room": room, "count": unread, "unit": "record",
                                                  "reader": f"memory_read(room_id='{room}', members=true)"})
    # To stand over a record and to cite it are opposite instructions; neither is dropped for the other, however
    # ``over`` came to name the record (by id, or among its room's unheld records) or the note (by ``note_ids``,
    # or with its task's rows): a sealed note leaves its room, which a citation promises it does not.
    stood = {m["id"] for m in members} | {ref[5:] for refs in rooms_out.values() for ref in refs if ref.startswith("note:")}
    both = [ref["id"] for ref in cited if ref["id"] in stood]
    if both:
        return _refused(ctx, "invalid", "No telling was written: over and cite both name " + ", ".join(both)
                        + "; a record is stood over or cited, not both", conflict_ids=both)
    left = {reason: items for reason, items in left.items() if items}
    if not (rooms_out or members) and (over or not cites):
        if left.get("unread"):  # each thing named has its own reason in left: no sentence here speaks for them all
            return _refused(ctx, "not_read", "No telling was written: a telling stands over what its author was shown "
                            "whole or read; nothing over names can be taken, and left says why for each, with a "
                            "reader for what is unread", left=left)
        holders = list(dict.fromkeys(str(item["holder"]) for item in left.get("held", ())))
        if holders:
            return _refused(ctx, "already_held", "No telling was written: " + (
                "everything over names stands under another acting record; to take it, stand over its holder"
                if set(left) == {"held"} else "nothing over names can be taken, and left says why for each; what "
                "stands under another acting record is taken by standing over its holder"), conflict_ids=holders, left=left)
        return _refused(ctx, "invalid", "No telling was written: over named nothing that can be taken", left=left)
    # --- publication -------------------------------------------------------------------------------------------
    entries = [entry for _room, entry in taken]
    tasks = list(dict.fromkeys(str(entry[1]["task_id"]) for entry in entries if entry[1].get("task_id")))
    gists = reading.get("gists") or {}
    through = sorted({task for _room, entry in sorted_rows[coverage.GIST]
                      for task in (str(entry[1].get(key) or "") for key in ("task_id", "root_task_id", "parent_task_id"))
                      if task in gists})
    facts = {**_facts(root, store, lineage, taken, held_records, quotes, bounded, first),
             **receipts.telling_sizes(store, entries, [(m["id"], m.get("revision")) for m in members], root=root)}
    # Where its writer's later terminal rows begin, in its home room and each room it took rows in (``memory_sealing``).
    ends = {room: chat_chain.last_room_position(root, room) for room in sorted({home, *rooms_out}) if room != LEGACY_ROOM_ID}
    result = store.publish_telling(
        room_id=home, text=a["text"], author=author, rooms=rooms_out, tellings=members, cite=cites, left=left or None,
        request=over, quotes=quotes, record_id=ident, accept=[offer for offer in accept if offer in {m["id"] for m in members}],
        accept_reason=str(a.get("reason") or ""), host_stamp=host_stamp(root, tasks, rows=entries) if tasks else None,
        through_gist={"count": len(sorted_rows[coverage.GIST]), "task_ids": through} if through else None,
        scope=_scope(root, rooms_out, taken, held_records, bounded, first,
                     {ref for (_room, ref), copies in picked.items() if len(copies) > 1}
                     | _pinned(selectors, taken, memo.get("slots", {}), mixed_rooms=len(asked_rooms) > 1)),
        quote_resolver=_quote_resolver(root, lineage, {entry[0]["row_sha256"]: entry[2] for entry in entries}),
        metadata={"coverage_facts": facts, "room_label": page_room_label(root, home, entries),
                  "terminal_after_pos": ends, **chronicle_lead_metadata()})
    if not result.ok and result.reason in ("already_sealed", "already_held") and not retried:
        return write_telling(ctx, root, store, author, a, retried=True)  # another writer took something meanwhile
    return _answer(ctx, result, store) if result.ok else _published(ctx, result)
