"""What the chronicle's writers share before a record is published: the store and how long a busy one is tried
again, the room a call addresses, the exact rows its selectors name, the host's own stamp and quote check, and the
typed reply.

``chronicle_write`` and its telling writer (``tools.chronicle``, ``tools.chronicle_telling``) both start here, and
so do the Light fallback writer and Project close. A page selector (``{from, to}``, ``{to}``, ``{to, conversation}``,
``{task_ids}``, ``{note_ids}``) becomes the exact SET of a room's rows before the publication lock (``_expand``:
the lock is not re-entrant and reading the chain needs none); each covered task gets the host's recorded outcome
(``host_stamp``); a quote is checked against the row at its address by speaker (``_quote_resolver``). A reply is
JSON with ids and heads, never record text (``_published``, ``_refused``). Nothing here publishes a record or
imports a writer.
"""
from __future__ import annotations

import hashlib
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ouroboros import chat_chain, memory_inventory
from ouroboros.chronicle_import import LEGACY_ROOM_ID, row_lineage
from ouroboros.chronicle_quotes import QuoteResolver, QuoteSource
from ouroboros.chronicle_store import (ChronicleBusy, ChronicleStore, ChronicleWriteUnconfirmed, PublishResult, is_late_review_mark,
                                       source_time_span, verify_quotes)
from ouroboros.chronicle_task_coverage import task_rows
from ouroboros.deadline_utils import deadline_clamped_timeout_sec, seconds_until
from ouroboros.dialogue_provenance import quote_parts, row_author
from ouroboros.recorded_text import recorded_json
from ouroboros.task_carrier import is_live_call
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result
from ouroboros.utils import utc_now_iso

HIDES_UNTOLD = ("Nothing was written: an offer taken here would hide messages of my human's it does not hold whole; the integrating "
                "mind tells the same rows and records itself, with told")  # ``memory_coverage.untold``
# Probe the file lock without queuing. Between SQLite attempts, leave both locks free for new readers.
WRITE_WAIT_SEC, TRY_SEC, PAUSE_SEC = 60, 0.25, 0.5

# --- the store, the room, the reply --------------------------------------------------------------

def _root(ctx: Any) -> Path:
    from ouroboros.tool_access import canonical_data_root

    return canonical_data_root(ctx)


class _NotActivated(Exception):
    """The one-time legacy import has not completed; the tool reads and writes nothing."""

    def __init__(self, receipt: Dict[str, Any]):
        super().__init__(str(receipt.get("reason") or receipt.get("kind")))
        self.receipt = receipt


def _activated(root: Path, *, wait=None) -> ChronicleStore:
    """The store after the one-time legacy import: a repeat call is the fast path.

    Wait for the importer within the caller's allowance. A refused or failed import raises
    ``_NotActivated``, so no tool reads or writes before the import.
    """
    store = ChronicleStore(root, wait=wait)
    try:
        while True:
            receipt = store.ensure_activated(wait=wait is None)
            if wait is None or receipt != {"kind": "import_pending", "reason": "legacy_memory_lock_busy"}:
                break
            try:
                wait.pause("legacy memory import busy")
                wait.retry(wait.check)  # do not enter the import until the Stop check itself could read
            except TimeoutError as exc:
                raise _NotActivated({**receipt, "detail": str(exc)}) from exc
    except ValueError as exc:  # the store's own refusal to open its journal, not an argument error
        raise _NotActivated({"kind": "import_failed", "reason": f"{type(exc).__name__}: {exc}"}) from exc
    if not isinstance(receipt, dict) or receipt.get("kind") != "activation":
        raise _NotActivated(receipt if isinstance(receipt, dict) else {"kind": "import_failed"})
    return store


class _WriteWait:
    """One call's wait, including activation, a revised telling and each release in a batch."""

    # Overlapping snapshots may never leave a gap. Occasionally hold SQLite's PENDING for a whole
    # snapshot, first a typical one, then up to the store's ordinary write limit.
    DRAINS = {3: 3.25, 7: ChronicleStore.WRITE_SEC}

    def __init__(self, ctx):
        from ouroboros.owner_pause import _member_coordinates

        self.ctx = ctx
        self.root, self.tree, self.task = _member_coordinates(ctx)
        self.managed = getattr(ctx, "task_lifecycle_bound", False) is True
        self.try_until = time.monotonic() + TRY_SEC
        self.until = None
        self.ended = None

    def _stop(self):
        """The member's own Stop or a covering cascade, even before the supervisor reaches this child."""
        from ouroboros.cancel_intents import CancelIntentLineageIndeterminate
        from ouroboros.cancel_stop_observation import live_stop_reason
        from ouroboros.store import StoreBusy, acquisition_budget
        from ouroboros.store_hot_facts import statuses

        waiter = getattr(self.ctx, "model_wait_context", None)
        if waiter is not None:
            try:
                if reason := waiter.control_reason():
                    return reason
            except StoreBusy:
                raise
            except Exception:
                if self.managed:
                    return "control_unreadable"
        if not self.root or not self.task:
            return "stop_unreadable" if self.managed else None
        with acquisition_budget(0):
            try:
                reason = live_stop_reason(self.root, self.task, tree_root_id=self.tree)
            except CancelIntentLineageIndeterminate as exc:
                if isinstance(exc.__cause__, StoreBusy):
                    raise exc.__cause__
                reason = "stop_unreadable"
            # A standalone tool may carry an attribution id alone. Only a proved absence excuses that gap.
            if not self.managed and reason == "stop_unreadable":
                status = statuses(self.root, (self.task,))[self.task]
                if isinstance(status, StoreBusy):
                    raise status
                if status is None:
                    return None
            return reason

    def remaining(self, limit: Optional[float] = None) -> float:
        """The actual clock also bounds the first attempt and sub-second waits inside the finalization reserve."""
        from ouroboros.model_wait import dispatch_deadline_remaining_sec, explicit_execution_window_remaining

        waiter = getattr(self.ctx, "model_wait_context", None)
        sources = (getattr(self.ctx, "task_metadata", None), getattr(self.ctx, "task_contract", None),
                   getattr(waiter, "task", None))
        clock = getattr(waiter, "execution_window_remaining", None)
        clocks = [dispatch_deadline_remaining_sec(), clock() if clock else explicit_execution_window_remaining(self.ctx)]
        clocks.extend(seconds_until(source.get("deadline_at")) for source in sources if isinstance(source, dict))
        left = min((sec for sec in clocks if sec is not None), default=float("inf"))
        if left <= 0:
            self.ended = "deadline"
        if self.ended:
            raise TimeoutError(f"chronicle write stopped ({self.ended})")
        if self.until is not None:
            left = min(left, max(0, self.until - time.monotonic()))
        return min(left, limit if limit is not None else max(0, self.try_until - time.monotonic()))

    def narrow(self, db):
        """Setup and BEGIN EXCLUSIVE share one SQLite wait, including any tighter caller limit."""
        from ouroboros.store import narrow_busy_timeout

        narrow_busy_timeout(db, self.remaining())

    def check(self, *, waiting=False) -> float:
        """Check before acquiring and before appending. A slow page can finish even after its wait runs out."""
        from ouroboros.store import StoreBusy

        if not self.ended:
            try:
                self.ended = self._stop()
            except StoreBusy as exc:
                if exc.reason != "contention" or getattr(exc, "rollback_confirmed", None) is False:
                    self.ended = "stop_unreadable"
                elif not waiting:  # the next probe must run outside the publication and SQLite locks
                    raise ChronicleBusy("chronicle Stop check busy") from exc
            except Exception:
                self.ended = "stop_unreadable"
        return self.remaining(PAUSE_SEC if waiting else None)

    def retry(self, attempt):
        """Every publication starts with short tries. Only SQLite contention earns a longer drain."""
        from ouroboros.store import bounded_wait

        misses = 0
        while True:
            self.try_until = time.monotonic() + bounded_wait(self.DRAINS.get(misses, TRY_SEC))
            try:
                return attempt()
            except ChronicleBusy as busy:
                if isinstance(busy.__cause__, sqlite3.DatabaseError):
                    misses = (misses + 1) % 8  # a competing publisher cannot consume a drain
                self.pause(str(busy))

    def pause(self, busy: str) -> None:
        if self.until is None:
            self.until = time.monotonic() + deadline_clamped_timeout_sec(self.ctx, WRITE_WAIT_SEC)
        time.sleep(self.check(waiting=True))
        if time.monotonic() >= self.until:
            self.ended = "wait expired"
            raise ChronicleBusy(f"{busy} until the wait expired")


def _writing_store(ctx: Any, root: Path) -> ChronicleStore:
    """Live tools hold a call open. They keep the host's single attempt."""
    live = is_live_call({"metadata": getattr(ctx, "task_metadata", None)})
    return _activated(root, wait=None if live else _WriteWait(ctx))


def _existing_store(root: Path) -> Optional[ChronicleStore]:
    """The store only when its journal exists; a reader never creates the chronicle itself."""
    store = ChronicleStore(root)
    return store if store.log_path.exists() else None


class _RoomUnavailable(OSError):
    """The call named no room and the work's current address cannot be proved."""


def _room(ctx: Any, root: Path, room_id: Any, *, writing: bool = True) -> str:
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
    from ouroboros.store import StoreError

    try:
        own = own_room_chat(ctx, root, strict=writing)
    except (StoreError, OSError, ValueError, sqlite3.Error) as exc:
        raise _RoomUnavailable(f"Could not read this work's room ({type(exc).__name__}).") from exc
    if own is None:
        raise ValueError("room_id is required: this task has no room address")
    return str(own)


def _reply(ctx: Any, payload: Dict[str, Any], *, code: str = "OK", meta: Optional[Dict[str, Any]] = None) -> str:
    status = "ok" if code == "OK" else "error"
    return _publish_tool_result(ctx, ToolResult(status=status, code=code, meta=meta or {},
                                                text=recorded_json(payload, sort_keys=True)))


def _arg_error(ctx: Any, message: str) -> str:
    return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
                                                text=f"⚠️ TOOL_ARG_ERROR: {message}"))


def _failure(ctx: Any, exc: BaseException) -> str:
    if isinstance(exc, _RoomUnavailable):
        return _refused(ctx, "task_room_unavailable", str(exc))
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

def _note_covers(root: Path, room: str, ids: Any, store: Optional[ChronicleStore] = None) -> tuple:
    """A page may close selected notes even when no chat row remains open; no mark is affected."""
    if (not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i.strip() for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("covers.note_ids is a non-empty array of distinct note ids")
    store = store or _activated(root)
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


def record_source(reading: Any, author: Any, shown: Mapping[str, Any], wanted: Any = None) -> Dict[str, Any]:
    """An exact source reference, or the reader for an unread record. Pin even an author's own original:
    a peer may add a correction while publication waits. The store still checks membership and status."""
    from ouroboros.memory_coverage import known_revision

    ident = shown["id"]
    if revision := known_revision(reading, author, shown, wanted):
        return {"id": ident, "revision": revision}
    at = f", revision='{wanted}'" if wanted else ""
    return {"id": ident, "kind": shown["kind"], "reader": f"memory_read(node_id='{ident}'{at})"}


def _conversation_rows(root: Path, room: str, to_addr: Any, store=None) -> Tuple[str, List[Tuple[Dict[str, Any], Dict[str, Any], int, str]]]:
    """Open rows of every room of the conversation through ``to_addr``'s coordinate, returned in stream order.

    A resumed import can give an earlier coordinate a later stream position. The public bound names the reader's
    coordinate (as with a room page), while the return order and positions still serve the coverage facts.
    """
    from ouroboros.dialogue_positions import chat_coordinates, ordinal_at
    from ouroboros.memory_view_conversations import conversation_of

    row, found = chat_chain.resolve_row(root, to_addr)
    ordinal = ordinal_at(root, "chat", found["seq"]) if row is not None else None
    if row is None or ordinal is None or ordinal.pos is None:
        raise ValueError("covers.to names no readable row of this conversation")
    projects = memory_inventory.membership_facts(root).project_chat_ids
    key = conversation_of(room, [({}, row, ordinal.pos)], [], projects)[0]
    candidates = [(address, meta, pos, other) for other, entries in memory_inventory.open_rows_by_room(root, store=store).items()
                  if conversation_of(other, entries, [], projects)[0] == key
                  for address, meta, pos in entries]
    coordinates = chat_coordinates(root, (entry[2] for entry in candidates))
    picked = [entry for entry in candidates if coordinates[entry[2]] <= found["seq"]]
    if not any(other == room for *_rest, other in picked):
        raise ValueError("a conversation page lives in a room it seals: room_id names a room of that conversation "
                         "with open rows up to covers.to")
    texts = chat_chain.rows_by_address(root, [address for address, *_rest in picked])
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


def _expand(root: Path, room: str, lineage: Dict[str, Any], *, from_addr: Any = None, to_addr: Any = None,
            task_ids: Any = None, note_ids: Any = None, store: Optional[ChronicleStore] = None,
            conversation: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any], List[Tuple[Dict[str, Any], Dict[str, Any], int]]]:
    rooms: Dict[str, List[str]] = {}
    if conversation and (from_addr or not to_addr or task_ids is not None or note_ids is not None):
        raise ValueError("covers.conversation takes {to}: the open rows of every room of that row's conversation up to it")
    if note_ids is not None:
        if task_ids is not None or from_addr or to_addr:
            raise ValueError("covers.note_ids is a separate coverage choice, without row bounds or task_ids")
        return _note_covers(root, room, note_ids, store)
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
            still = memory_inventory.open_candidate_rows(root, room, found, store=store)
            if meta(root, "chat_text_revision") != revision:
                opened = {address["row_sha256"] for address, _row, _pos in memory_inventory.open_room_rows(root, room, store=store)}
                still = [entry for entry in found if entry[0]["row_sha256"] in opened]
                if not still:  # the full-selection fallback must not name vanished sources
                    live = chat_chain.held_from(root, room, found, 0)
                    found = [entry for entry in found if entry[0]["row_sha256"] in live]
            found = still or found
    elif conversation:  # S3: the whole conversation's open rows, each in its own room, up to the address
        key, picked = _conversation_rows(root, room, to_addr, store)
        for address, _row, _pos, other in picked:
            rooms.setdefault(other, []).append(address["row_sha256"])
        found, request, mode = [entry[:3] for entry in picked], {"to": to_addr, "conversation": True}, "conversation"
    elif to_addr and not from_addr:  # "up to here": the room's open rows, as the view counts them, to the address
        open_rows = {address["row_sha256"] for address, _meta, _pos in memory_inventory.open_room_rows(root, room, store=store)}
        found = [entry for entry in chat_chain.iter_room_rows(root, room, to_addr=to_addr)
                 if entry[0]["row_sha256"] in open_rows]
        request, mode = {"to": to_addr}, "open_to"
    else:
        if not from_addr or not to_addr:
            raise ValueError(_page_covers_hint(room))
        found = list(chat_chain.iter_room_rows(root, room, from_addr=from_addr, to_addr=to_addr))
        request, mode = {"from": from_addr, "to": to_addr}, "range"
    seen, rows = set(), []
    for entry in found:  # a byte-identical redelivered row is one member of the set
        if entry[0]["row_sha256"] not in seen:
            seen.add(entry[0]["row_sha256"])
            rows.append(entry)
    if not rows:
        raise ValueError(f"covers resolve to no {'open ' if mode in ('open_to', 'conversation') else ''}row of "
                         f"{'the conversation of ' if mode == 'conversation' else ''}room {room}")
    tasks = list(dict.fromkeys([str(row.get("task_id")) for _a, row, _p in rows if row.get("task_id")]
                               + (list(request.get("task_ids") or []))))
    store = store or _existing_store(root)
    notes: List[str] = []
    for each in (rooms or {room: ()}) if store is not None else ():  # a task's notes go with its rows, in their room
        sealed = store.sealed_row_refs(each)
        held = [record["id"] for record in store.records(each, kinds=["note"])
                if str(record.get("task_id") or "") in tasks and f"note:{record['id']}" not in sealed]
        notes += held
        if rooms:
            rooms[each] = list(dict.fromkeys([*rooms[each], *(f"note:{ident}" for ident in held)]))
    authors = Counter(row_author(row, pos=pos, **lineage)["kind"] for _a, row, pos in rows)
    covers = {"room_id": room, "mode": mode, "request": request,
              "rows": [address["row_sha256"] for address, _r, _p in rows] + [f"note:{n}" for n in notes],
              "first": rows[0][0], "last": rows[-1][0], "count": len(rows), "task_ids": tasks, "note_ids": notes,
              "ts_span": source_time_span(row.get("ts") for _a, row, _p in rows),
              "stream_span": [rows[0][2], rows[-1][2]],
              **({"conversation": key, "rooms": rooms} if rooms else {})}
    facts = {"rows": len(rows), "notes": len(notes), "by_author": dict(sorted(authors.items())),
             **({"rooms": len(rooms)} if rooms else {})}
    return covers, facts, rows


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


def _source_bytes(ctx: Any, root: Path, ref: Any) -> Tuple[bytes, str]:
    """A retained source's exact bytes and its header facts; a chat row's address reads the context recorded
    with that row (``chat_chain.recorded_context``), its provider thread whole. Reads and quote checks
    share source admission; a reference grants no rights."""
    from ouroboros.tools.recent_tasks import read_scoped_actor_source  # D15->D05 is lazy-only

    if not isinstance(ref, dict):
        raise ValueError("source_ref is a retained source reference object")
    if ref.get("kind") == "chat_row":
        address, raw = chat_chain.recorded_context(root, ref)
        return raw, (f"[source {chat_chain.format_address(address)}; recorded with this chat row; {len(raw)} bytes; "
                     f"sha256 {hashlib.sha256(raw).hexdigest()[:12]}]")
    raw = read_scoped_actor_source(ctx, root, ref)
    location = f"; location {ref['location']}" if ref.get("location") else ""
    return raw, (f"[source {ref.get('path')}; task {ref.get('task_id')}; {len(raw)} bytes; "
                 f"sha256 {str(ref.get('sha256') or '')[:12]}{location}]")


def _unconfirmed_write(ctx: Any, operation: str, exc: ChronicleWriteUnconfirmed, **fields: Any) -> str:
    if exc.activation:
        operation, fields = "legacy_import", {"requested_action_started": False}
    return _reply(ctx, {"ok": False, "operation": operation, "reason": "write_unconfirmed", "detail": str(exc),
                        "record_ids": exc.record_ids, **fields}, code="TOOL_REPORTED_FAILURE",
                  meta={"operation_outcome": "unknown"})


def told_out(root: Path, last: Mapping[str, int], ends: Mapping[str, int]) -> List[str]:
    """The Projects' rooms among ``last`` (a room: the position of the last row taken there) told to their very last row
    (``ends``): a Project is one matter, and this is how it most often ends in my memory. Main and places go on."""
    ended = [room for room, pos in last.items() if room.isdecimal() and room in ends and pos >= ends[room]]
    projects = memory_inventory.membership_facts(root).project_chat_ids if ended else ()
    return [room for room in ended if int(room) in projects]


def marks_on(store: ChronicleStore, rows: Iterable[Any], records: Iterable[Any], tasks: Iterable[Any],
             rooms: Iterable[str] = ()) -> List[str]:
    """The acting marks a page or a telling meets, by id: those whose target it takes (a row, a record or note, a work
    it tells) and those of ``rooms`` it told out (``told_out``). Kept whole in the record's coverage facts; its receipt
    names those its reader holds (``memory_fold_receipt.standing_marks``). The host's late reviews are no marks of mine."""
    rooms = set(rooms)
    taken = {("chat_row", str(row)) for row in rows} | {("chronicle", str(ident)) for ident in records} | {
        ("task", str(task)) for task in tasks}
    key = {"chat_row": "row_sha256", "chronicle": "id", "task": "task_id"}
    found = []
    for mark in store.active_marks(None):
        target = mark.get("target_ref") if isinstance(mark.get("target_ref"), dict) else {}
        kind = str(target.get("kind") or "")
        met = kind in key and (kind, str(target.get(key[kind]) or "")) in taken or (
            mark.get("scope") != "global" and str(mark.get("room_id")) in rooms)
        if met and not is_late_review_mark(mark):
            found.append(str(mark["id"]))
    return found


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
