"""When each room last had a message: the time the sidebar orders Projects by (DESIGN Shell "Navigation").

``counts`` reads a stored chat row's declared fields: the owner's words and answers, Ouroboros's standalone
reply, question, delivery or reminder, and a root's final or terminal incident count; any other System row (a
closure, a pause, a receipt), a task card's line, a child's words (also recovered from task lineage), and a task's summary row
(a technical projection, also of a salvaged end) do not. ``state/dialog.sqlite`` keeps, per room, the newest
original event time (``ts``) of such a row the room shows (``room_membership``): an append dates the rooms it is
shown in, an archive import its segment's, the appearance job the rooms it derives for a row later, a binding (or
the origin a ref-less one gains) only its admitted delta, and the maintenance job dates the history once per
``GENERATION`` and, whenever the bindings' revision (``store_bindings``: ``[epoch, seq]``) is not the one the store
last covered, every room of a binding written since (``BINDINGS_KEY``: a bind that dated its room moves that witness
only from exactly its own start). A witness of another epoch or a later sequence (a replaced or restored store, or
the identity an earlier body kept) takes the generation's full correction. ``THROUGH_KEY`` covers appends; old-body
writes leave the job owed. A full correction lowers a maximum only on complete evidence. A recorded gap keeps
that room's maximum and is logged. A failed read leaves the pass owed. The public revision hashes Project times;
technical activity, unread revisions, raw rows and read cursors stay what they were. Retained binding origins
share history's canonical reader.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ouroboros.store_capture import capture
from ouroboros.subagent_messages import DELIVERY_KINDS, is_conversation_card_content, is_task_card_message

log = logging.getLogger(__name__)

JOB = "room_messages"
GENERATION = 2  # recovered child lineage: replace maxima an older rule incorrectly raised
GENERATION_KEY, REVISION_KEY = "room_messages_generation", "room_messages_revision"  # the store's meta
BINDINGS_KEY = "room_messages_bindings"  # meta: the bindings revision [epoch, seq] every binding through it dated its room by
THROUGH_KEY = "room_messages_through"  # chat coordinate below which this rule dated every row
DDL = "CREATE TABLE IF NOT EXISTS room_messages (chat_id INTEGER PRIMARY KEY, at TEXT NOT NULL)"
_HOST_ROWS = frozenset({"relay_entry", "routing_options", "task_summary"})  # beside the conversation, not in it
_SYSTEM_MESSAGES = frozenset({"terminal_incident", "reminder"})  # System rows written for the owner to read
_FINAL = re.compile(r"final:[^:]+:[^:]+")  # a task's own final delivery (``terminal_outbox.delivery_id_for``)
_PAGE = 32


def counts(row: Any, child=lambda _row: False) -> bool:
    """Whether a stored chat row is a message of its conversation (module docstring)."""
    kind = str(row.get("type") or "")
    if row.get("direction") == "in" or kind == "quiz_answer":
        return True
    if kind in _HOST_ROWS or is_conversation_card_content(row, kind, child):
        return False
    if row.get("direction") == "system" or row.get("role") == "system":
        # A root's final, its Stop receipt too; a child's Stop receipt only names its subject, a receipt here as ever.
        final = bool(_FINAL.fullmatch(str(row.get("delivery_id") or "")))
        return kind in _SYSTEM_MESSAGES or final and not (
            kind == "cancel_receipt" and (is_task_card_message(row) or child(row)))
    return row.get("direction") == "out" and (str(row.get("text") or "").strip() not in ("", "​")
                                              or kind in DELIVERY_KINDS)


def classified(rows: Iterable[Any], rooms: Any) -> List[Any]:
    """Recover only the speaker's role before any writer lock. A failed read leaves coverage owed."""
    return _messages_and_role_keys(rows, rooms)[0]


def _messages_and_role_keys(rows: Iterable[Any], rooms: Any, *, share_roles: bool = True) -> Tuple[List[Any], set[str]]:
    """Messages and the task keys probed for their roles. The typed lookup strips ids as
    RoomResolver.lineage does. Legacy metadata and the set of rows sharing a recovered role
    (even a row stamped root in the same batch) use the original id. With ``share_roles=False``
    only rows missing their own role use the recovered one."""
    from ouroboros.store import StoreBusy, StoreError, StoreMigrating

    candidates = [row for row in rows if counts(row)]
    wanted = set()

    def collect(row):
        if row.get("task_id") and not row.get("delegation_role"):
            wanted.add(str(row["task_id"]))
        return False

    for row in candidates:
        counts(row, collect)  # asks only for the speaker of possible card content, never an owner or delivery
    if not wanted:
        return candidates, wanted
    keys = {tid.strip() for tid in wanted} - {""}
    try:
        typed = _role_rows(rooms.root, keys)
    except Exception as exc:
        if isinstance(exc, (StoreBusy, StoreMigrating)) and rooms.current:
            raise
        raise StoreError("message lineage unavailable") from exc
    untyped = {tid for tid in wanted if tid.strip() not in typed}
    legacy = _legacy_roles(rooms, untyped) if untyped else {}
    if legacy is None:
        raise StoreError("message lineage unavailable")
    children = {tid for tid in wanted if is_task_card_message(typed.get(tid.strip()) or legacy.get(tid))}

    def recovered_child(row):
        return (share_roles or not row.get("delegation_role")) and str(row.get("task_id") or "") in children

    if children:
        candidates = [row for row in candidates if counts(row, recovered_child)]
    return candidates, keys


def _role_rows(root: Any, task_ids: Iterable[str], *, legacy: bool = False) -> Dict[str, Dict[str, str]]:
    """Drive primary-key seeks with direct binds because older json_each can shorten an id at NUL.
    Each source has one snapshot. Only keys and roles leave SQLite, decoded after release."""
    from ouroboros.store import open_store
    from ouroboros.store_binding_index import task_batches

    ids = sorted(task_ids)
    if not ids:
        return {}
    table, role = "tasks", "delegation_role"
    if legacy:
        table, role = "task_bodies", "json_extract(body, '$.metadata.delegation_role')"
    pages = []
    with open_store(root, write=False) as txn:
        for keys in task_batches(ids):
            values = ",".join(["(?)"] * len(keys))
            sql = (f"SELECT task_id, {role} AS delegation_role FROM (VALUES {values}) AS wanted "
                   f"CROSS JOIN {table} ON task_id=wanted.column1")
            pages.append(capture(txn.conn, sql, keys, ("task_id", "delegation_role")))
    return {str(tid): {"delegation_role": str(role)} for page in pages for tid, role in page.tuples() if role}


def _legacy_roles(rooms: Any, task_ids: Iterable[str]) -> Optional[Dict[str, Dict[str, str]]]:
    """Dating and search share metadata roles. Only contention propagates to a current reader.
    Other failures return None so dating defers and search retains the matches."""
    from ouroboros.store import StoreBusy

    try:
        return _role_rows(rooms.root, task_ids, legacy=True)
    except Exception as exc:
        if isinstance(exc, StoreBusy) and rooms.current and exc.reason == "contention":
            raise
        log.debug("legacy task role read failed", exc_info=True)
        return None


def placement_tasks(rows: Iterable[Any]) -> set[str]:
    """Batch hints only. Place speech stays put, private contact follows work, and a direct
    Reply can name work even when the message itself has no task. Membership still decides."""
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.presence_owner_contact import private_main_row
    from ouroboros.room_membership import TARGET_ROOM

    keys = set()
    for row in rows:
        if row_provenance(row) == "place" and row.get("type") != "task_summary" and not private_main_row(row):
            continue
        if tid := row.get("task_id"):
            keys.add(str(tid).strip())
            keys.add(str(row.get("parent_task_id") or "").strip())
        reply = row.get("reply_to") if row.get("direction") == "in" else None
        if isinstance(reply, dict) and not reply.get("unresolved") and "telegram_room_chat_id" not in reply:
            if reply.get("work_task_id") or reply.get("target_home") != TARGET_ROOM:
                target = reply.get("task_id")
                address = str(reply.get("address") or "")
                if reply.get("target_home") is None and address.startswith("task:"):
                    target = address[5:]  # legacy work card (room_membership._target_facts)
                keys.add(str(reply.get("work_task_id") or target or "").strip())
    return keys - {""}


def _for_placement(entries: Iterable[Any], rooms: Any, *, share_roles: bool = True,
                   every_key: bool = False) -> List[Any]:
    """Batch lineage only for role keys still named in placement. A child's words can drop
    out while its delivery, a row naming it as parent or a direct Reply still needs its room.
    ``every_key``: a keyed rule (``binding_rooms``) holds no map, so it takes the page's other tasks along."""
    from ouroboros.store import StoreError

    messages, tasks = _messages_and_role_keys((entry.row for entry in entries), rooms, share_roles=share_roles)

    if every_key:
        tasks = placement_tasks(messages)
        tasks.update(str(row.get("root_task_id") or "").strip() for row in messages if row.get("task_id"))
    elif tasks:
        tasks.intersection_update(placement_tasks(messages))
    if tasks and not rooms.warm(tasks):
        raise StoreError("message lineage unavailable")
    return messages


def note(conn: Any, times: Iterable[Tuple[Any, str]]) -> None:
    """Raise rooms' times inside the caller's transaction; the revision grows when one moved."""
    pairs = sorted({(int(chat), str(at)) for chat, at in times if chat is not None and int(chat) > 0 and at})
    if not pairs:
        return
    conn.execute(DDL)
    before = conn.total_changes
    conn.executemany("INSERT INTO room_messages (chat_id, at) VALUES (?, ?) ON CONFLICT(chat_id) DO UPDATE "
                     "SET at=excluded.at WHERE excluded.at > room_messages.at", pairs)
    if conn.total_changes != before:
        _advance(conn)


def _advance(conn: Any) -> None:
    conn.execute("INSERT INTO meta (key, value) VALUES (?, '1') ON CONFLICT(key) DO UPDATE "
                 "SET value=CAST(value AS INTEGER)+1", (REVISION_KEY,))


def shown(entries: Iterable[Any], projects: Any, rooms: Any, *, share_roles: bool = True) -> List[Tuple[int, str]]:
    """``(room, time)`` of each message among ``entries`` (``ds.Row``) for every Project the room rule shows it in:
    what ``room_appearances`` owes the rooms it derives for a row after its write (or an older body's rows)."""
    from ouroboros.room_membership import row_rooms

    pairs: List[Tuple[int, str]] = []
    for row in _for_placement(entries, rooms, share_roles=share_roles):
        try:
            written = int(row.get("chat_id", 1))
        except (TypeError, ValueError):
            written = 1
        pairs.extend((chat, str(row.get("ts") or "")) for chat in row_rooms(written, row, projects, rooms)
                     if chat in projects)
    return pairs


def _date_table(conn):
    """The caller's dialogue snapshot. A dated history can still lack the lazily created table."""
    from ouroboros import dialogue_store as ds

    if ds._meta(conn, GENERATION_KEY) != GENERATION:
        return False, None
    revision = f"{GENERATION}.{int(ds._meta(conn, REVISION_KEY) or 0)}"
    table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='room_messages'").fetchone()
    return bool(table), revision


def _dates_by_chat(dates, revision, wanted=None):
    if revision is None:
        return None
    if dates is None:
        return {}
    return {int(chat): str(at) for chat, at in dates.tuples() if wanted is None or chat in wanted}


def read(root: Any, *, chat_id: Optional[int] = None) -> Tuple[Optional[Dict[int, str]], Optional[str]]:
    """``(times by chat id, revision)``, both ``None`` until this generation has dated the history.
    A chat address narrows the times only. The revision moves whenever any time does and when history is dated."""
    from ouroboros import dialogue_store as ds

    where, params = ("", ()) if chat_id is None else (" WHERE chat_id=?", (chat_id,))
    with ds.transaction(root, write=False) as conn:
        table, revision = _date_table(conn)
        dates = (capture(conn, "SELECT chat_id, at FROM room_messages" + where, params, ("chat_id", "at"))
                 if table else None)
    return _dates_by_chat(dates, revision), revision


def project_snapshot(root: Any, chat_ids: Iterable[int]) -> Tuple[Optional[Dict[int, str]], Dict[int, dict]]:
    """Dates and room facts from the same commit of the existing store, decoded after release.
    A page derives its own revision from these Projects alone. The store's includes Main."""
    from ouroboros import dialogue_store as ds

    wanted = set(chat_ids)
    encoded = json.dumps(list(wanted))
    # Each table can be sparse independently (a binding can date a room without
    # a row in rooms). Probe at most one key per four requests. A smaller range
    # can be captured whole and filtered after release. Text bounds also accept
    # legacy ids wider than a SQLite integer parameter.
    budget = len(wanted) // 4
    bounds = (str(min(wanted)), str(max(wanted))) if budget else None

    def take(conn, table, columns):
        span = f"{table} WHERE chat_id BETWEEN ? AND ?"
        probe = f"SELECT 1 FROM {span} LIMIT 1 OFFSET ?"
        if bounds and conn.execute(probe, (*bounds, budget - 1)).fetchone() is None:
            source, params = span, bounds
        else:
            # Drive integer primary key lookups even when most stored rooms are foreign.
            source, params = f"json_each(?) AS q CROSS JOIN {table} ON chat_id=q.value", (encoded,)
        return capture(conn, f"SELECT {', '.join(columns)} FROM {source}", params, columns)

    with ds.transaction(root, write=False, existing_only=True) as conn:
        table, revision = _date_table(conn)
        dates = take(conn, "room_messages", ("chat_id", "at")) if table else None
        rooms = take(conn, "rooms", ("chat_id", "revision", "last_seq", "activity_at"))
    facts = {row["chat_id"]: row for row in rooms.rows() if row["chat_id"] in wanted}
    return _dates_by_chat(dates, revision, wanted), facts


def project_activity(root, unchecked: set[int], *, complete: Optional[bool], addressed: bool) -> tuple[set[int], bool]:
    """Probe quiet Projects together. Only an imported, gap-free snapshot proves inactivity.
    Pages already checked coverage before reading their facts. Other lists recheck missing rooms
    alongside coverage: an archive import can commit while the caller reads bindings."""
    from ouroboros import dialogue_store as ds

    active_chats = set()
    if unchecked:
        sql = ("SELECT rooms.chat_id FROM json_each(?) AS q CROSS JOIN rooms ON rooms.chat_id=q.value "
               "WHERE rooms.revision OR rooms.last_seq IS NOT NULL OR rooms.activity_at<>'' OR EXISTS("
               "SELECT 1 FROM dialogue INDEXED BY dialogue_room WHERE stream='progress' "
               "AND dialogue.chat_id=rooms.chat_id AND seq>=0 AND seq<?)")
        encoded, upper = json.dumps(sorted(unchecked)), ds._bound(None)
        try:
            with ds.transaction(root, write=False) as conn:
                active_chats.update(int(r[0]) for r in conn.execute(sql, (encoded, upper)))
                if complete is None and not unchecked.issubset(active_chats):
                    for stream in ds.STREAMS:
                        ds._raise_unimported(ds._unimported(conn, root, stream, 0, upper))
                        if ds._gaps(conn, stream, 0, upper):
                            raise ds.StoreError("dialogue history has gaps; room activity is unknown")
                    complete = True
        except ds.StoreError:
            if addressed:
                raise
            complete = False
    return active_chats, bool(complete)


def dated(project: Any, times: Dict[int, str]) -> Tuple[str, str]:
    """A Project's list time and what it is: ``(its newest message's time, "message")``, or ``(its creation,
    "created")`` while it has none. One pair, so a first message stamped in its room's creation second still moves it."""
    at = times.get(int(project.get("chat_id") or 0))
    return (str(at), "message") if at else (str(project.get("created_at") or ""), "created")


def project_revision(root: Any, projects: Iterable[Any]) -> Optional[str]:
    """The public refresh token: only the list's Project times and what each is (``dated``), never Main/place-only
    writes. The store's own revision still invalidates publication after maintenance corrects a time."""
    times, _revision = read(root)
    if times is None:
        return None
    values = sorted((int(project["chat_id"]), *dated(project, times)) for project in projects)
    return f"{GENERATION}." + hashlib.sha256(json.dumps(values).encode()).hexdigest()


def _times(conn: Any, keys: Iterable[Tuple[str, Any]], upper: int) -> Dict[int, str]:
    """``{seq: ts}`` of every chat row the probe keys address below ``upper``, from each key's index
    (``dialogue_store._PROBE_INDEX``) and the row's own ``ts`` column: no body is read."""
    from ouroboros import dialogue_store as ds

    seqs = ds._probe_seqs(conn, "chat", keys, before=upper)
    times = {int(seq): str(ts or "") for seq, ts in conn.execute(
        "SELECT seq, ts FROM dialogue WHERE stream='chat' AND seq IN (SELECT value FROM json_each(?))",
        (json.dumps(sorted(seqs)),))} if seqs else {}
    if len(times) != len(seqs):
        raise ds.StoreLost("An indexed message is missing")
    return times


def binding_rooms(root: Any, end: Optional[list], index: Any) -> Any:
    """The keyed rule that dates one new binding (``project_routing_reads.BindingRooms``), over the caller's
    reservations ``index`` (``HistoryReservations``). ``end``, the witness this dates through, must be a point of the
    bindings found now (``_covered``; None asks nothing). They must then stay as found: a later read at another
    revision raises ``StoreError``, and ``confirm()`` is the caller's last read before it writes the date."""
    from ouroboros.project_routing_reads import BindingRooms
    from ouroboros.store import StoreError

    rooms = BindingRooms(root, index)
    stamp = rooms.confirm()
    if end is not None and not _covered(end, [stamp.epoch, stamp.seq]):
        raise StoreError("Task bindings are not at the revision to date")
    return rooms


def newest(root: Any, chat: int, *, binding: Optional[dict] = None, rooms: Any = None, upper: Optional[int] = None,
           errors: Optional[list] = None) -> str:
    """The newest original time of a message a Project shows: every candidate of its canonical read
    (``chat_chain.room_keys``: its own rows, late bindings, rows shown from elsewhere, the owner rows its bindings
    name) by ``(seq, ts)``, then bodies in that time's order to the first one that counts and is the room's. The
    order rows were written in never stands in for their time; bodies past the answer stay unread.
    A maintenance read collects gaps alongside proven dates. A direct read propagates the failure.
    ``binding`` dates only what it admits: its task tree when its address is a room number, and the message it names.
    ``rooms`` is a ready rule: ``binding_rooms`` for a binding, an indexed current ``RoomResolver`` for a whole room."""
    from ouroboros import chat_chain, dialogue_store as ds, room_appearances
    from ouroboros.project_dialogue import project_origin_rows, projectable_ref
    from ouroboros.projects_registry import RoomResolver, reserved_rooms
    from ouroboros.room_membership import HistoryReservations, history_address

    # Current store facts, historical placement. A new binding dates only its admitted delta.
    if rooms is None:
        index = HistoryReservations(reserved_rooms(root))
        rooms = (RoomResolver(root, current=True, indexed=True, reserved=index) if binding is None
                 else binding_rooms(root, None, index))
    importing = None
    if binding is not None:
        if history_address(binding, rooms.reserved, opening=True) != chat:
            return ""
        if projectable_ref(binding) is not None:
            try:  # before the lookup: an archive that lands after a miss would seem to confirm it
                ds.require_imported(root, "chat")
            except (ds.StoreMigrating, ds.HistoryGap) as exc:
                importing = exc
    keys, identities, admits, upper = chat_chain.room_keys(
        root, chat, binding=binding, upper=upper, strict=True, resolver=rooms)

    def unreadable(exc):
        if errors is None or not isinstance(exc, ds.HistoryGap):
            raise exc
        errors.append(exc)

    if errors is not None and binding is None:  # only a whole-room correction can lower a date
        shown = [key for field, key in keys if field == "appearance"]
        try:
            if room_appearances.unknown_targets(root, shown, 0, upper, chat=chat, strict=True):
                errors.append(ds.HistoryGap(room_appearances.REPLY_TARGET_UNREADABLE))
        except ds.HistoryGap as gap:  # a target in a mismatched segment
            errors.append(gap)
    origins = []
    if binding is None or projectable_ref(binding) is not None:
        held = rooms.bindings if binding is None else {str(binding["task_id"]): binding}
        origins = project_origin_rows(root, chat, snapshot=rooms.index.select(held, chat), on_unreadable=unreadable)
    retained = max((str(row["ref"].get("ts") or "") for row in origins), default="")
    if importing is not None and not (identities or retained):
        unreadable(importing)  # the message this binding names may still arrive
    with ds.transaction(root, write=False) as conn:
        times = _times(conn, keys, upper)
    times.update((seq, str(entry.row.get("ts") or "")) for seq, entry in identities.items())
    order = sorted((seq for seq in times if times[seq] > retained), key=lambda seq: (times[seq], seq), reverse=True)
    for start in range(0, len(order), _PAGE):
        positions = order[start:start + _PAGE]
        page = ds.rows_at(root, "chat", [seq for seq in positions if seq not in identities])
        page.update((seq, identities[seq]) for seq in positions if seq in identities)
        counted = {id(row) for row in _for_placement(page.values(), rooms, every_key=binding is not None)}
        for seq in positions:
            entry = page.get(seq)
            if entry is None:
                raise ds.StoreLost("Message disappeared during dating")
            try:
                if id(entry.row) in counted and admits(entry.row):
                    return times[seq]
            except ds.HistoryGap as gap:
                unreadable(gap)
    return retained


def _coverage(conn: Any, root: Any, upper: int) -> str:
    """Check before lowering a date. A real import can finish beside a mismatch; the appearance
    job itself waits for a clean archive, so its mark cannot turn that recorded gap into a retry."""
    from ouroboros import dialogue_store as ds, room_appearances

    missing = ds._unimported(conn, root, "chat", 0, ds._bound(None))
    if missing == "mismatch" and (not ds._planned(conn, root) or conn.execute(
            "SELECT 1 FROM import_ledger INDEXED BY ledger_state WHERE stream='chat' AND state='pending' LIMIT 1").fetchone()):
        return "pending"
    return missing or ("pending" if room_appearances.pending_in(conn, upper) else "")


def reread(root: Any, chat: int, *, replace: bool = False) -> bool:
    """Proven messages can raise a date. Lowering or removing it also needs a complete read."""
    from ouroboros import dialogue_store as ds

    upper = ds.stream_end(root, "chat")
    errors = []
    if replace:
        with ds.transaction(root, write=False) as conn:
            before = _coverage(conn, root, upper)
    at = newest(root, chat, upper=upper, errors=errors)
    with ds.transaction(root, write=True) as conn:
        if replace:
            if conn.execute("SELECT next_seq FROM streams WHERE stream='chat'").fetchone()[0] != upper:
                return False  # a concurrent append may be below the incorrect old maximum: read again
            conn.execute(DDL)
            previous = conn.execute("SELECT at FROM room_messages WHERE chat_id=?", (chat,)).fetchone()
            if previous and previous[0] > at:
                after = _coverage(conn, root, upper)
                if "pending" in (before, after):
                    raise ds.StoreMigrating("Room message indexing is still in progress")
                if errors:
                    raise errors[0]
                ds._raise_unimported(before or after)
                conn.execute("DELETE FROM room_messages WHERE chat_id=?", (chat,))
                if not at:  # note advances the revision for a nonempty replacement
                    _advance(conn)
        if at:
            note(conn, [(chat, at)])
    if errors:
        log.warning("Room %s dated from confirmed messages with %d history gaps (%s)", chat, len(errors), errors[0])
    return True


def bindings_witness(root: Any) -> list:
    """The bindings' revision ``[epoch, seq]`` (``store_bindings.revision``); the store's typed error when unreadable."""
    from ouroboros.store_bindings import revision

    return list(revision(root))


def _covered(witness: Any, current: list) -> bool:
    """Whether a witness is an earlier point of the same bindings: none yet, or the same epoch at a sequence not past
    the current one (a later sequence or another epoch is a replaced or restored store: the full correction)."""
    return witness == ["", 0] or isinstance(witness, list) and len(witness) == 2 and witness[0] == current[0] \
        and type(witness[1]) is int and witness[1] <= current[1]


def _advance_bindings(conn: Any, start: Optional[list], end: Optional[list]) -> None:
    """A binding and an incremental pass cover only the interval each read."""
    if start is not None and end is not None and start != end:
        conn.execute("UPDATE meta SET value=? WHERE key=? AND value=?",
                     (json.dumps(end), BINDINGS_KEY, json.dumps(start)))


def bound(root: Any, binding: dict, start: Optional[list], end: Optional[list]) -> None:
    """A binding or its enrichment (the bindings going from revision ``start`` to ``end``) makes its task tree's
    rows and the owner message it names its Project's: date the room now, without waiting for a lock, and move the
    witness on from exactly ``start``. Only this delta is read, by its tasks' own keys, at one bindings revision that
    covers ``end`` and apart from a map the caller's operation has pinned. A store that cannot answer at once, a
    revision that moved, an address that names no room or a caller under the queue lock leaves the witness behind: the
    server's next look finds the job owed. A root with no store yet has nothing stored to date. Never raises."""
    from ouroboros import dialogue_store as ds, store, store_bindings
    from ouroboros.projects_registry import reserved_rooms
    from ouroboros.room_membership import HistoryReservations, history_address

    try:
        with store_bindings.independent_read(), store.acquisition_budget(0):
            if not ds.present(root):
                return
            rooms = binding_rooms(root, end, HistoryReservations(reserved_rooms(root)))
            chat = history_address(binding, rooms.reserved, opening=True)  # as registered, not as the row wrote it
            if not chat:
                raise store.StoreError("The binding names no room")
            at = newest(root, chat, binding=binding, rooms=rooms)
            rooms.confirm()
            with ds.transaction(root, write=True, wait_sec=0) as conn:
                note(conn, [(chat, at)])
                _advance_bindings(conn, start, end)
    except Exception:
        log.debug("The binding at %s waits for the room_messages job", end, exc_info=True)


def due(root: Any, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """History this generation has not dated (once the archive is in), or bindings the store has not covered (one
    bindings revision and one meta read: no binding is read here)."""
    from ouroboros import dialogue_store as ds

    if row.get("state") == "failed":
        return child
    try:
        if not ds.present(root):
            return False
        try:
            ds.require_imported(root, "chat")
        except ds.StoreMigrating:
            return False  # dated once the archive arrived; a segment that cannot be imported holds nothing to date
        except ds.HistoryGap:
            pass
        through = ds.meta(root, THROUGH_KEY)
        return (ds.meta(root, GENERATION_KEY) != GENERATION or ds.meta(root, BINDINGS_KEY) != bindings_witness(root)
                or type(through) is not int or through < ds.stream_end(root, "chat"))
    except Exception:
        log.debug("Room message facts unreadable; the next look asks again", exc_info=True)
        return False


def run(root: Any, should_stop: Any) -> Dict[str, Any]:
    """Date every Project once per generation, or when the bindings witness is not an earlier point of the current
    bindings (``_covered``), checkpointing chat id and the pass's original input bounds. Resuming covers no newer
    debt behind that cursor; later passes date the rooms of bindings written since the witness and append gaps."""
    from ouroboros import dialogue_store as ds, maintenance_jobs
    from ouroboros.projects_registry import reserved_project_chat_ids
    from ouroboros.store_bindings import rooms_since

    row, items = maintenance_jobs.job(root, JOB) or {}, 0
    end = ds.stream_end(root, "chat")
    held = ds.meta(root, BINDINGS_KEY)
    rooms, witness = rooms_since(root, held[1] if isinstance(held, list) and len(held) == 2 else None)
    dating = ds.meta(root, GENERATION_KEY) != GENERATION or not _covered(held, witness)
    cursor, history = 0, None
    if dating:
        history = row.get("history") if row.get("generation") == GENERATION else None
        if isinstance(history, dict):
            cursor = int(row.get("cursor") or 0)
        else:
            # A resumed prefix covers only the pass's original inputs. New bindings or old-body
            # appends behind its cursor remain owed after this generation becomes readable.
            history = {"end": end, "bindings": witness}
        maintenance_jobs.record(root, JOB, state="pending", cursor=cursor, generation=GENERATION, history=history)
        rooms = {chat for chat in reserved_project_chat_ids(root, strict=True) if chat > cursor}
    for chat in sorted(rooms):
        # A concurrent append need not throw away the completed prefix or wait for the next sweep.
        # One immediate reread handles the ordinary collision; repeated contention yields with its cursor.
        try:
            settled = reread(root, chat, replace=dating) or (dating and reread(root, chat, replace=True))
        except ds.HistoryGap as gap:
            log.warning("Room %s kept its previous message time (%s)", chat, gap)
            settled = True
        if not settled:
            if dating:
                maintenance_jobs.record(root, JOB, state="pending", cursor=cursor, generation=GENERATION, history=history)
            return {"state": "pending", "items": items}
        items += 1
        cursor = chat
        stop = should_stop()
        if dating and (stop or items % _PAGE == 0):
            maintenance_jobs.record(root, JOB, state="pending", cursor=cursor, generation=GENERATION, history=history)
        if stop:
            return {"state": "pending", "items": items}
    if dating:
        end, witness = history["end"], history["bindings"]
    elif not _catch_up(root, end, should_stop):
        return {"state": "pending", "items": items}
    with ds.transaction(root, write=True) as conn:
        if dating:
            ds._set_meta(conn, GENERATION_KEY, GENERATION)
            ds._set_meta(conn, THROUGH_KEY, end)
            ds._set_meta(conn, BINDINGS_KEY, witness)
        else:
            _advance_bindings(conn, held, witness)
    maintenance_jobs.record(root, JOB, state="done", cursor=0, history=None)
    return {"state": "done", "items": items}


def _catch_up(root: Any, end: int, should_stop: Any) -> bool:
    """Rows an older body appended after this one, using the append coverage pattern; a busy
    append's unresolved lineage or membership leaves the same debt. No binding/history rescan."""
    from ouroboros import dialogue_store as ds
    from ouroboros.room_appearances import _rule

    projects, rooms = _rule(root)
    with ds.transaction(root, write=True) as conn:
        conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES (?, '0')", (THROUGH_KEY,))
        start = ds._meta(conn, THROUGH_KEY)
    while start < end:
        with ds.transaction(root, write=False) as conn:
            page = ds._page(conn, "WHERE stream='chat' AND seq>=? AND seq<? ORDER BY seq LIMIT 500", (start, end))
        entries = [ds._row(record) for record in ds._decoded(page)]
        upto = entries[-1].seq + entries[-1].length if len(entries) == 500 else end
        dated = shown(entries, projects, rooms)
        with ds.transaction(root, write=True) as conn:
            note(conn, dated)
            if not conn.execute("UPDATE meta SET value=? WHERE key=? AND value=?",
                                (json.dumps(upto), THROUGH_KEY, json.dumps(start))).rowcount:
                return False
        start = upto
        if should_stop() and start < end:
            return False
    return True
