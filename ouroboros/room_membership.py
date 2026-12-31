"""Canonical presentation membership for indexed history, evidence and memory readers.

A row is written once, to one address. ``row_rooms`` says every room that shows it: the room
its work lives in by the room rule, the room it was written to for host rows and Main for private
Presence contact (which also joins its work's Project), and, for the owner's direct Reply to a
Project message, that Project as well. Readers address
their candidates through the dialogue store (``gateway.history_paging.history_source``,
``chat_chain.room_rows``: a superset, including ``appearance_keys`` for rows written elsewhere);
this rule decides each one.
"""
from __future__ import annotations

from collections.abc import KeysView
from contextvars import ContextVar
from typing import Any, Callable, FrozenSet, List, Mapping, Optional

from ouroboros import store_bindings
from ouroboros.binding_keys import lens_chat as opening_address
from ouroboros.store import StoreBusy, StoreError, StoreMigrating
from ouroboros.store_binding_rows import binding_address, room_address

# ``chat_references.reference_from_row`` stamps what decides a Reply target's room, read at
# Reply time from the target row itself: its task's room ("work": a later binding moves the
# link with the task), the room it was written in ("room"), or none (host receipts and
# refusals of an act in Main). Private Presence contact was "none" before it joined its
# work's Project; ``reply_target`` reads such a saved stamp again from its exact target.
TARGET_WORK, TARGET_ROOM, TARGET_NONE = "work", "room", "none"
# The reference roles a private contact's saved stamp takes (``reference_from_row``): my words (its notice
# or question) and the answer row the host records for that question (a system reference, as a host
# receipt's is: its exact target decides, never the role). Role, not kind: the memory inventory keeps a
# reference's role (``memory_inventory._REPLY_FIELDS``), so every reader decides alike.
_CONTACT_ROLES = frozenset({"assistant", "system"})
# A saved target whose stored bytes cannot be read: its room is unknown, never guessed. The Reply
# stays Main's; the Projects it could join find ``GAP_KEY`` keys and disclose the gap. One proven
# absent (both streams readable, no row at its address) is no room's. Either is a fact of the store
# it was read under: the rooms the saved reference names stay candidates, decided again on a read
# once a stream's end moved (an import or a repair may bring the target) or a text was revised.
TARGET_UNKNOWN, TARGET_ABSENT, GAP_KEY = "unknown", "absent", "gap:"
# The same fact as this rule decides it, beside ``GAP_KEY`` (which an older body reads and, by its own rule, may
# erase): outside that key's range, so only this rule's catch-up closes it, both keys together.
CURRENT_GAP_KEY = "gap2:"
GAP_KEYS = (CURRENT_GAP_KEY, GAP_KEY)


class ReservedChatIds(KeysView):
    """The reservation index's keys, with their actual extent including legacy addresses."""

    first = last = None


class HistoryReservations:
    """One indexed read's identities, including closed and deleted rooms. Never used to send.

    A display can still show a healthy room beside a bad row. Neither a repeated id nor
    a repeated chat proves a binding's destination. Keep such claims distinct from absence.
    """

    def __init__(self, rows, *, stamp=None):
        self.by_id, self.by_chat = {}, {}
        self.chat_ids = ReservedChatIds(self.by_chat)
        self.stamp = stamp
        self.direct_only = False
        self._selection = None
        for row in rows:
            pid, chat = row["id"], row["chat_id"]
            if self.chat_ids.first is None or chat < self.chat_ids.first:
                self.chat_ids.first = chat
            if self.chat_ids.last is None or chat > self.chat_ids.last:
                self.chat_ids.last = chat
            if chat in self.by_chat:
                if other := self.by_chat[chat]:
                    self.by_id[other["id"]] = None
                self.by_chat[chat] = self.by_id[pid] = None
            else:
                self.by_id[pid] = None if pid in self.by_id else row
                self.by_chat[chat] = row

    @classmethod
    def display(cls, records):
        """Keep the claims of even an unreadable neighbour on a readable id or chat.
        A bad row by itself establishes no room. Check only its keys after the pass.
        """
        from ouroboros.project_admission import display_row

        damaged = []

        def readable():
            for raw in records:
                if (row := display_row(raw)) is not None:
                    yield row
                elif isinstance(raw, dict):
                    damaged.append((raw.get("id"), raw.get("chat_id")))

        index = cls(readable())
        for pid, chat in damaged:
            if isinstance(pid, str) and pid in index.by_id:
                index.by_id[pid] = None
            if type(chat) is int and (row := index.by_chat.get(chat)):
                index.by_id[row["id"]] = index.by_chat[chat] = None
        return index

    def room(self, chat):
        row = self.by_chat.get(chat)
        if chat in self.by_chat and (row is None or self.by_id.get(row["id"]) is not row):
            raise StoreError("Ambiguous Project reservation")
        return row

    def select(self, bindings, chat, *, destinations=None, gaps=None, subset=False):
        """One pass for the room's probes, references and copies. A new map invalidates the selection."""
        self.room(chat)
        selected = self._selection
        if destinations is not None or selected is None or selected.snapshot is not bindings or selected.chat != chat:
            selected = HistoryBindings(bindings, self.by_id, chat, destinations=destinations, direct_only=self.direct_only)
            if not subset:  # a quoted source may need just a few tasks; keep the page's selection
                self._selection = selected
        if selected.unavailable:
            if gaps is None:
                raise StoreError("Project binding has no unique reservation")
            gaps.add("rooms_unreadable_bindings")
        return selected

    def openings(self, root, chat):
        """A physical read can stop at a gap. Join only the rows it selected, even
        if the store can now supply a newer binding map than the display had."""
        if self._selection is not None and self._selection.chat == chat:
            return self._selection
        return self.select(store_bindings.projection(root) if self.room(chat) else {}, chat)


def history_reservations(root, reserved=None, strict=False):
    """Borrow a reader's verified reservations, or take its one identity snapshot."""
    from ouroboros.project_admission import _registry_snapshot
    from ouroboros.projects_registry import reserved_rooms

    if isinstance(reserved, HistoryReservations):
        return reserved
    if reserved is not None:
        return HistoryReservations(row if "id" in row else {"id": pid, **row} for pid, row in reserved.items())
    if strict:
        return HistoryReservations(reserved_rooms(root))
    return store_bindings.history_index(
        root, lambda: HistoryReservations.display(_registry_snapshot(root, allow_missing=True)[0]["projects"]))


def history_address(row, reserved, *, opening=False, direct_only=False):
    """Return the registered chat of an explicit placement, zero without a usable
    address. A numeric string can name a physical opening but never move a task.
    A missing or competing reservation cannot give another Project the old number.
    """
    if not isinstance(row, dict):
        return 0
    raw = row.get("project_chat_id")
    if not room_address(opening_address(raw) if opening and isinstance(raw, str) else raw):
        return 0
    pid, _ = binding_address(row)
    project = reserved.get(pid)
    chat = room_address(project.get("chat_id")) if project else 0
    if not chat:
        # An unclassified address can still show a row where it was written. Honour
        # readable moves and refuse competing claims, never use a binding's old number.
        if direct_only and pid not in reserved:
            return 0
        raise StoreError("Project binding has no unique reservation")
    return chat


class HistoryBindings:
    """The task probes and all opening candidates of one Project from one immutable map.
    A page also takes the explicit destinations for its cursor in this same pass.
    """

    def __init__(self, bindings, reserved, chat, *, destinations=None, direct_only=False):
        self.snapshot, self.chat = bindings, chat
        self.unavailable = self.malformed = False
        self.tasks, self.openings = {}, {}
        if direct_only and not reserved:
            return
        for tid, row in bindings.items():
            try:
                placed = history_address(row, reserved, opening=True, direct_only=direct_only)
            except StoreError:
                # A broken neighbour cannot take a healthy room down. The row predicate still
                # refuses if the task is reached by another probe, e.g. its written chat.
                self.unavailable |= opening_address(row.get("project_chat_id")) == chat
                self.malformed = True
                continue
            if not placed:
                self.malformed = True
                continue
            if room_address(row["project_chat_id"]):
                if destinations is not None:
                    destinations[tid] = placed
                if placed == chat:
                    self.tasks[tid] = row
            else:
                self.malformed = True  # a checked reader reports the task gap beside a usable opening
            if placed == chat and isinstance(row.get("source_ref"), dict):
                self.openings[tid] = row


def _ref_chat(ref: Mapping[str, Any]) -> int:
    try:
        return int(ref.get("chat_id") or 0)
    except (TypeError, ValueError):
        return 0


def reply_target_home(target: Mapping[str, Any]) -> str:
    """What decides the room of one Reply target row (``TARGET_*``); never its words. Private
    Presence contact is its work's speech: a Reply to it follows that work, one hop."""
    from ouroboros.project_dialogue import MAIN_PINNED_ROW_TYPES, ORIGIN_ADDRESSED_NOTICE_TYPES

    if target.get("direction") == "in":
        from ouroboros.chat_references import telegram_chat_row

        if telegram_chat_row(target.get("source"), target.get("chat_id"), target.get("client_message_id")):
            return TARGET_NONE  # a Reply to my human's own words never inherits the transport number
    if (target.get("type") == "restart_notice" and target.get("direction") == "system"
            and target.get("about_work_task_id")):
        # Its task is still queued and may have no Project lineage row. The notice's own published room is proven.
        return TARGET_ROOM
    if target.get("type") in (MAIN_PINNED_ROW_TYPES | ORIGIN_ADDRESSED_NOTICE_TYPES) - {
            "project_completion_summary", "relay_reply"}:
        return TARGET_NONE
    return TARGET_WORK if target.get("direction") != "in" and target.get("task_id") else TARGET_ROOM


# (root, address) -> (target only, dialogue identity, revision, ends). An unlocated target
# carries no task or room of its own; each reference supplies its own fallback.
_SAVED_TARGETS: dict = {}
_SAVED_TARGETS_MAX = 4096
_CAPTURED_TARGETS: ContextVar[Optional[dict]] = ContextVar("captured_reply_targets", default=None)


def _store_identity(root: Any) -> Optional[tuple]:
    from ouroboros import dialogue_store as ds, store

    return store.file_identity(ds.path(root))


def capture_reply_targets(rooms: Any, read: Callable[[], Any]) -> Any:
    """Batch a pure whole-view membership pass, not a transaction around its Python work.

    Take version marks lazily so a pass with no unstamped target costs nothing.
    A store identity or chat text revision that moved during the pass makes its answers
    stale: read again once, ordinary live resolution. A row appended meanwhile restarts
    no grouping (this pass's own list of rows is fixed), and a target that stays
    unresolved is decided again, under fresh marks, by the next read. The closure
    returns its own facts, never writes them.
    """
    capture = {"rooms": rooms}
    token = _CAPTURED_TARGETS.set(capture)
    try:
        result = read()
    finally:
        _CAPTURED_TARGETS.reset(token)
    if "version" in capture:
        root = rooms.root
        if capture["version"] != (_store_identity(root), _text_revision(root)):
            return read()
    return result


def _text_revision(root: Any) -> int:
    """The chat text revision ``dialogue_store.revise_text`` counts: a revised row keeps its coordinate and
    answers another address, so under unchanged stream ends a target found may answer no more and one not
    found may answer now. A progress row's revision is not counted; no caller revises one."""
    from ouroboros import dialogue_store as ds

    return int(ds.meta(root, "chat_text_revision") or 0)


def _stream_ends(root: Any) -> tuple:
    """The dialogue streams' ends (``dialogue_store.stream_end``, the readers' change counter): an append and
    a newly planned segment move them. The archive import stores rows under unchanged ends, but only into
    intervals planned before it: while one is pending a row not found answers importing (``resolve_row``), and
    ``_target_facts`` looks once more after a miss, so no absence outlives an import. An ambiguous address
    answers before that check and stays unknown: no import makes it exact. Apart from a text revision
    (``_text_revision``) no code rewrites the rows or skipped lines of an imported interval in place; were it
    done by hand, this process would see it after the next append, text revision or restart."""
    from ouroboros import dialogue_store as ds

    return tuple(ds.stream_end(root, stream) for stream in ds.STREAMS)


def _saved_target(rooms: Any, ref: Mapping[str, Any]) -> tuple:
    """``(home, task, chat)`` of a Reply target saved before ``target_home``, read from the target row
    itself at its exact address (chat, then progress, as ``chat_references.resolve_reply`` does), as
    that address answers now: no link is kept apart from it, so a target whose text was revised is
    not found until its text is back, and its Reply is shown only where it was written (owner decision
    2026-11-11).
    One proven absent is ``TARGET_ABSENT``; one whose bytes cannot be read (a recorded unreadable
    interval, an ambiguous address, another row of its chat and time beside unreadable lines, as
    ``chat_references.resolve_history_row`` holds) is ``TARGET_UNKNOWN``: both with the saved
    reference's task and chat, the rooms it could join, and read again once the store moved. An
    unreadable or importing store raises its typed error, the reader's gap, never a guess."""
    return _target_facts(rooms, ref)[:3]


def _target_facts(rooms: Any, ref: Mapping[str, Any]) -> tuple:
    """``_saved_target``'s answer and whether the row found there is private Presence contact."""
    address = str(ref.get("address") or "")
    if address.startswith("task:"):  # a work card names its work; it has no row of its own
        return TARGET_WORK, address[5:], 0, False
    root = getattr(rooms, "root", None)
    if not address or root is None:
        return TARGET_NONE, "", 0, False
    key = (str(root), address)
    capture = _CAPTURED_TARGETS.get()
    if capture is not None and capture["rooms"] is rooms:
        if "version" not in capture:
            capture["version"] = _store_identity(root), _text_revision(root)
        identity, revision = capture["version"]
    else:
        capture = None
        identity, revision = _store_identity(root), _text_revision(root)
    held = _SAVED_TARGETS.get(key) if identity is not None else None
    if held is not None and held[1:] == (identity, revision, None):
        return held[0]
    if capture is None:
        ends = _stream_ends(root)
    else:
        if "ends" not in capture:
            capture["ends"] = _stream_ends(root)
        ends = capture["ends"]
    # A cached miss is a fact of the stream ends it was decided under: an import between two of
    # one pass's lookups moves them and stores the target at its exact address, so read them
    # again now before reusing one -- no absence outlives an import the pass itself may meet.
    # A found target never pays for that, and a lookup outside a pass read its pair above, as before.
    if held is not None and held[3] is not None:
        fresh = ends if capture is None else _stream_ends(root)
        if held[1:] == (identity, revision, fresh):
            return held[0][0], str(ref.get("task_id") or ""), _ref_chat(ref), False
    from ouroboros import dialogue_positions as dp
    from ouroboros.chat_chain import _row_chat_id, resolve_row
    from ouroboros.presence_owner_contact import private_main_row

    # A miss looks once more. A stream whose miss was not an ambiguous address answered imported in the first
    # look (``resolve_row``), so the second reads the rows an import stored meanwhile, under unchanged marks.
    for _look in range(2):
        target, statuses = None, set()
        for stream in ("chat", "progress"):
            try:
                target, found = resolve_row(root, address, stream=stream)
            except StoreMigrating as exc:
                raise OpeningImport(str(exc)) from exc
            if target:
                break
            status = found.get("status")
            statuses.add("row_unreadable" if status == "row_mismatch" and dp.skipped_between(root, stream) else status)
        if target:
            break
    if target:
        decision, ends = (reply_target_home(target), str(target.get("task_id") or ""), _row_chat_id(target),
                          private_main_row(dict(target))), None
    else:
        decision = (TARGET_UNKNOWN if statuses & {"row_unreadable", "row_ambiguous"} else TARGET_ABSENT,
                    "", 0, False)
    if identity is not None:
        _SAVED_TARGETS[key] = (decision, identity, revision, ends)
        while len(_SAVED_TARGETS) > _SAVED_TARGETS_MAX:
            _SAVED_TARGETS.pop(next(iter(_SAVED_TARGETS)), None)
    return decision if target else (decision[0], str(ref.get("task_id") or ""), _ref_chat(ref), False)


def reply_target(rooms: Any, ref: Mapping[str, Any]) -> tuple:
    """``(home, task, chat)`` of one direct Reply's target: the one decision membership, gap disclosure
    and the appearance index (its derivation and the job's one-time pass) all read. The host's stamp,
    else the target row itself (``_saved_target``). A "none" stamp a private contact's reference could
    carry (a row in Main with its task: my notice or question, or its answer) is read again at its exact
    address: the target proven private Presence contact follows its work, as a Reply saved now does
    (owner choice, every such Reply); one unreadable is ``TARGET_UNKNOWN``; any other "none" stays none."""
    if work_id := ref.get("work_task_id"):
        if not isinstance(work_id, str):
            return TARGET_UNKNOWN, "", _ref_chat(ref)
        return TARGET_WORK, work_id, _ref_chat(ref)
    home = ref.get("target_home")
    if home is None:
        return _saved_target(rooms, ref)
    task, chat = str(ref.get("task_id") or ""), _ref_chat(ref)
    if (home == TARGET_ROOM and chat > 1 and ref.get("role") == "user" and ref.get("address")
            and ref.get("room_verified") is not True and getattr(rooms, "root", None) is not None):
        # Older versions stamped the physical owner-bot number as a written room. Resolve
        # only that original, never the earlier Reply it might itself carry.
        return _saved_target(rooms, ref)
    if home == TARGET_NONE and task and chat == 1 and ref.get("role") in _CONTACT_ROLES:
        found, found_task, found_chat, private = _target_facts(rooms, ref)
        if private:
            return TARGET_WORK, found_task, found_chat
        if found == TARGET_UNKNOWN:
            return TARGET_UNKNOWN, task, chat
    return home, task, chat


def _could(task: str, chat: int, written: int, project_chat_ids, rooms: Callable[..., int]) -> tuple:
    """The Projects other than the written room a Reply whose target is not found could join as
    either home: its saved task's room now and the chat its saved reference names."""
    return tuple(sorted(room for room in {int(rooms(task) or 0) if task else 0, chat}
                        if room != written and room in project_chat_ids))


def unknown_target_rooms(row: Mapping[str, Any], project_chat_ids, rooms: Callable[..., int]) -> FrozenSet[int]:
    """The Projects an owner Reply could be a member of while its saved target cannot be read
    (``TARGET_UNKNOWN``): a read of theirs may lack it and says so; empty for every other row."""
    ref = row.get("reply_to") if row.get("direction") == "in" else None
    if not isinstance(ref, dict) or ref.get("unresolved") or "telegram_room_chat_id" in ref:  # decided: no gap
        return frozenset()
    home, task, chat, _ = reply_placement(rooms, ref)
    if home != TARGET_UNKNOWN:
        return frozenset()
    try:
        written = int(row.get("chat_id", 1))
    except (TypeError, ValueError):
        written = 1
    return frozenset(_could(task, chat, written, project_chat_ids, rooms))


def reply_chat(record) -> int | None:
    """The work's original address, including zero. No default or numeric truncation for malformed records."""
    value = record.get("chat_id")
    if type(value) is int:
        return value
    if isinstance(value, str) and value.isascii() and value.strip().removeprefix("-").isdecimal():
        try:
            return int(value)
        except ValueError:  # outside the interpreter's decimal input limit
            return None
    return None


class OpeningImport(StoreMigrating):
    """The dialogue containing the Reply target or its opener is not ready. Strict readers still retry."""


class InvalidOpeningRecord(ValueError):
    """A strict read rejected the saved task id or body in a Reply's opening chain."""


def _opening_record(root, task_id):
    from ouroboros.task_results import load_task_result
    try:
        return load_task_result(root, task_id, strict=True, body_only=True)
    except ValueError as exc:
        raise InvalidOpeningRecord(str(exc)) from exc


class OpeningUnavailable(ValueError):
    """The work names an opener we cannot verify. Its room is not a negative fact."""

    def __init__(self, reason, *, possible=None):
        super().__init__(reason)
        self.possible = possible


def _helper_origin(record, meta, lineage):
    # Older children can name only a parent: the task index then fills the root with self.
    links = (lineage or {}, record, meta)
    own = record.get("task_id") or record.get("id")

    def first(key, skip=None):
        return next((v.strip() for link in links if isinstance(v := link.get(key), str)
                     and v.strip() and v.strip() != skip), None)

    parent = first("parent_task_id")
    if parent or any(str(link.get("delegation_role")).strip().lower() == "subagent" for link in links):
        return first("root_task_id", own) or parent or ""
    return None


def opening_predecessor(record, lineage=None):
    """The turn that set this work in motion. This link grants no Project rights."""
    from ouroboros.schedule_contract import scheduled_run
    from ouroboros.schedule_continuation import recorded_origin

    meta = record.get("metadata") or {}
    if not isinstance(meta, Mapping):
        raise OpeningUnavailable("Invalid opening metadata")
    helper = _helper_origin(record, meta, lineage)
    if helper is not None:
        return helper or None
    author = meta.get("objective_author") or record.get("objective_author")
    author = author if isinstance(author, Mapping) else {}
    if author.get("kind") == "task_api" or isinstance(record.get("api_admission"), Mapping):
        return None
    if record.get("schedule_admission") and not record.get("task_id"):
        record = {**record, "task_id": record.get("id")}  # recorded_origin expects a result, not a queue row
    if previous := author.get("predecessor_task_id") or recorded_origin(record) or meta.get("origin_task_id"):
        return previous
    if record.get("actor_id") == "scheduler" or record.get("schedule_admission") or scheduled_run(meta):
        return meta.get("origin_root_task_id")  # a later editor of the text is not the launcher
    return author.get("task_id") or meta.get("origin_root_task_id")


def _exact_room_reply(reply, chat):
    return (isinstance(reply, Mapping) and type(reply.get("telegram_room_chat_id")) is int
            and reply["telegram_room_chat_id"] == chat)


def _opening_message(root, record, meta, chat):
    """Only a turn's own message can identify its transport."""
    from ouroboros.chat_references import TELEGRAM_SOURCE, telegram_chat_row
    from ouroboros.project_dialogue import owner_message_ref_is_valid, resolve_owner_message_source

    first, second = record.get("origin_message_ref"), meta.get("origin_message_ref")
    if first and second and first != second:
        raise OpeningUnavailable("Conflicting opening messages")
    ref = first or second
    if not ref:
        return _opening_transport(record, meta, chat)
    if not owner_message_ref_is_valid(ref):
        raise OpeningUnavailable("Invalid opening message")
    if ref["chat_id"] != chat or (ref["client_message_id"] and not telegram_chat_row(
            TELEGRAM_SOURCE, chat, ref["client_message_id"])):
        return False  # a valid direct opening outside that physical conversation
    try:
        row = resolve_owner_message_source(root, ref)
    except StoreMigrating as exc:
        raise OpeningImport(str(exc)) from exc
    if not row or reply_chat(row) is None:
        raise OpeningUnavailable("Cannot establish the work's opening message")
    return (reply_chat(row) == chat and telegram_chat_row(row.get("source"), chat, row.get("client_message_id"))
            and not _exact_room_reply(row.get("reply_to"), chat))


def _opening_transport(record, meta, chat):
    """Direct host turns only. The wire reply_to string can coexist with the resolved reply_reference."""
    from ouroboros.chat_references import TELEGRAM_SOURCE, telegram_chat_row

    raw = meta.get("source") or record.get("source")
    surface = meta.get("client_surface")
    if surface is not None and not isinstance(surface, Mapping):
        raise OpeningUnavailable("Invalid client surface")
    surface = surface or {}
    channel = surface.get("channel")
    cmid = meta.get("client_message_id") or record.get("client_message_id")
    physical = telegram_chat_row(TELEGRAM_SOURCE, chat, cmid)
    if raw == "promote_chat_to_task":
        return None  # the earlier turn, not a copy of its client surface, decides
    if channel == TELEGRAM_SOURCE:
        if raw not in (None, "", TELEGRAM_SOURCE) or not (
                surface.get("received_at") or record.get("_is_direct_chat") is True or meta.get("origin_suppressed") is True):
            raise OpeningUnavailable("Unconfirmed Telegram opening")
    elif surface or raw != TELEGRAM_SOURCE:
        if raw == TELEGRAM_SOURCE or physical:
            raise OpeningUnavailable("Conflicting Telegram opening")
        return None
    resolved = next((v for v in (meta.get("reply_reference"), record.get("reply_to"), meta.get("reply_to"))
                     if isinstance(v, Mapping)), None)
    if _exact_room_reply(resolved, chat) or isinstance(meta.get("late_answer"), Mapping) or isinstance(meta.get("card_press"), Mapping):
        return False
    if physical:
        return True
    raise OpeningUnavailable("Missing Telegram opening")


def _followup_room_proven(root, meta, author, pid, chat):
    """Use the host's actual selection. Only for an old receipt can an earlier Move
    attest a room independently of the opening conversation."""
    from datetime import datetime
    from ouroboros.store_binding_rows import binding_in, binding_chat

    occurrence = meta.get("schedule_occurrence")
    if isinstance(occurrence, Mapping) and "room_proven" in occurrence:
        return occurrence["room_proven"] is True
    claimed = occurrence.get("claimed_at") if isinstance(occurrence, Mapping) else None
    if not claimed or not isinstance(author, str) or not author:
        return False
    ids = [author]
    if isinstance(top := meta.get("origin_root_task_id"), str) and top:
        ids.append(top)
    store_bindings.reply_snapshot()
    rows = store_bindings.slim_rows(root, ids, strict=True)
    for key in ids:
        if not (bound := binding_in(rows, key, strict=True)):
            continue
        if bound["project_id"] != pid or binding_chat(bound, strict=True) != chat:
            return False
        try:
            start = datetime.fromisoformat(str(bound.get("bound_at")).replace("Z", "+00:00"))
            end = datetime.fromisoformat(str(claimed).replace("Z", "+00:00"))
        except ValueError:
            return False
        return start.tzinfo is not None and end.tzinfo is not None and start < end
    return False


def private_owner_turn(root, tid, chat, record, lineage, *, reserved_project_id=None):
    """Only after ruling out a move. The chat's reservation stays fixed while the walk
    follows transport evidence. A missing link is a gap."""
    from ouroboros.project_admission import host_unscoped
    from ouroboros.schedule_contract import scheduled_run
    from ouroboros.schedule_continuation import admission_basis

    seen = set()
    while isinstance(tid, str) and tid and tid not in seen:
        if record is None:
            record = _opening_record(root, tid)
        if not isinstance(record, Mapping) or not record:
            break
        meta = record.get("metadata")
        if meta is not None and not isinstance(meta, Mapping):
            break
        meta = meta or {}
        address = reply_chat(record)
        if address is None and (seen or "chat_id" in record):
            break
        if address is not None and address != chat:
            # The author can resume in a different room. Its new address cannot
            # turn a descendant's old transport number into a Project.
            return True
        seen.add(tid)
        frozen = record["schedule_admission"]["task"] if admission_basis(record, tid) else {}
        if host_unscoped(record) or host_unscoped(frozen):
            return True
        author = meta.get("objective_author") or record.get("objective_author")
        author = author if isinstance(author, Mapping) else {}
        if author.get("kind") == "task_api" or isinstance(record.get("api_admission"), Mapping):
            return False  # an API caller's client metadata does not establish the transport
        if not (record.get("task_id") or record.get("id")):
            record = {**record, "task_id": tid}
        helper = _helper_origin(record, meta, lineage)
        timer = record.get("actor_id") == "scheduler" or record.get("schedule_admission") or scheduled_run(meta)
        continued = author.get("kind") == "continuation" or isinstance(meta.get("continuation"), Mapping)
        # A drafted start can select any held owner_source. Its ref and surface name that
        # message, even on Continue. The transport comes from the turn that started it.
        drafted = author.get("kind") == "task" and not timer
        if helper is None and not timer and not continued and not drafted:
            private = _opening_message(root, record, meta, chat)
            if private is not None:
                return private
        pid = record.get("project_id") or frozen.get("project_id") or meta.get("project_id")
        # Descendants inherit a workspace id even when their opener never entered its room.
        previous = helper if helper is not None else opening_predecessor(record, lineage)
        if pid and not drafted and not continued and helper is None:
            # A follow-up keeps the original chat even when admission chose another Project.
            # Readers without a reservation by id can use the admission's own room.
            basis = record.get("_project_admission") or frozen.get("_project_admission")
            room = basis.get("project") if isinstance(basis, Mapping) else None
            schedule = frozen.get("metadata") or meta
            intent = schedule.get("resource_intent")
            recovered = isinstance(intent, Mapping) and intent.get("recovered_from") not in (None, "", "owner_door")
            followup = previous or recovered or schedule.get("source") == "task_followup" or schedule.get("followup_origin")
            scope_only = timer and followup and isinstance(intent, Mapping) and intent.get("kind") != "room_default"
            if reserved_project_id and reserved_project_id != pid:
                return True
            if isinstance(room, Mapping) and reply_chat(room) != chat:
                return True
            if scope_only:
                if _followup_room_proven(root, schedule, previous, pid, chat):
                    return False
                if not previous:
                    break  # Neither a resource nor a later editor can attest the missing launcher's room.
            elif reserved_project_id or isinstance(room, Mapping) or not timer:
                return False
        if not previous:
            if helper is not None or continued or drafted or (
                    timer and (meta.get("source") == "task_followup" or meta.get("followup_origin"))):
                break
            return False
        tid, lineage, record = previous, {}, None
    raise OpeningUnavailable("Cannot establish the work's opening turn")


def reply_rooms(root, task_ids, *, reserved=None, indexed=False, main_only=False, allow_missing_main=False):
    """One strict Reply read. Live intake may precede the first task record, so even an empty
    lineage needs the room reservations. A history reader lends its own binding revision."""
    from ouroboros.projects_registry import RoomResolver

    def reservations(path):
        try:
            return history_reservations(path, strict=True).by_id
        except (OSError, ValueError, StoreError):
            if not allow_missing_main:
                raise
            # Only the work's own Main can repair a lost registry. A binding still
            # requires a reservation: an empty snapshot will refuse any such walk.
            return {}

    if main_only:  # observer classification asks for binding ids alone
        reserved = {}
    if store_bindings.reply_snapshot():
        return RoomResolver(root, strict=True, indexed=True, reserved=reservations(root) if reserved is None else reserved)
    rooms = RoomResolver.for_tasks(root, task_ids, reserved=reserved, read_reserved=reservations)
    if indexed:  # Exact progress lookup, like the page, uses the table key rather than any legacy copy.
        rooms.index = history_reservations(root, rooms.reserved, strict=True)
    return rooms


def reply_project(rooms, task_id, *, record=None, parent="", top=""):
    """The work's Project for a Reply. A move wins, even to the room with the same number.
    A bare chat may be a legacy admission or a private transport. Prove which from the opening
    outside Q, never by substituting Main for a number the work did not hold."""
    from ouroboros.dialogue_store import OWNER_ROOMS
    from ouroboros.project_admission import host_unscoped
    from ouroboros.schedule_continuation import admission_basis

    try:
        store_bindings.reply_snapshot()
        if moved := rooms(task_id, parent, top, admitted=False):
            return moved
        chat = rooms.lineage(task_id).get("chat_id") if record is None else reply_chat(record)
        if chat is None or chat <= 0:
            return 0
        homes = rooms.home_reservations(chat)
        if homes is None:
            if rooms(task_id, parent, top) != chat:
                return 0
        elif not (home := next((row for row in homes if row and row.get("chat_id") == chat), None)):
            return 0
        if record is None:
            record = _opening_record(rooms.root, task_id)
            if not record or reply_chat(record) != chat:
                raise OpeningUnavailable("Missing or changed opening address")
        if host_unscoped(record) or (admission_basis(record, task_id)
                                     and host_unscoped(record["schedule_admission"]["task"])):
            return 0
        if 1 < chat <= OWNER_ROOMS[1]:
            if homes is None:  # an unindexed display has proved registration but not its owner
                from ouroboros.projects_registry import project_of_room
                if not (home := project_of_room(rooms.root, chat)):
                    raise OpeningUnavailable("Unconfirmed room reservation")
            if private_owner_turn(rooms.root, task_id, chat, record, rooms.lineage(task_id),
                                  reserved_project_id=home.get("id")):
                return 0
        return chat
    except KeyError as exc:
        raise StoreError("Reply target changed") from exc
    except OpeningUnavailable:
        raise  # a recoverable gap in a saved target, not a store outage
    except (OSError, StoreError, ValueError):
        if rooms.current:
            raise
        rooms.complete = False
        return 0


def progress_home(root, row, chat, *, strict_transient):
    """An outgoing progress row cannot be a binding's owner-message origin."""
    from ouroboros.chat_references import history_row_destination

    try:
        keys = (row.get(key) for key in ("task_id", "parent_task_id", "root_task_id"))
        rooms = reply_rooms(root, keys, indexed=True)
        return history_row_destination(root, row, chat, rooms.index.by_chat.keys(), [], rooms)["state"]
    except (OSError, ValueError, KeyError, TypeError, StoreError) as exc:
        if strict_transient and isinstance(exc, (StoreBusy, StoreMigrating)):
            raise
        return "unavailable"


def reply_keys(root, row):
    """The row, any explicit lineage and the single target the membership rule can ask about."""
    from types import SimpleNamespace

    store_bindings.reply_snapshot()
    ids = [row.get(key) for key in ("task_id", "parent_task_id", "root_task_id")]
    ref = row.get("reply_to")
    if isinstance(ref, dict) and not ref.get("unresolved") and "telegram_room_chat_id" not in ref:
        home, task, _ = reply_target(SimpleNamespace(root=root), ref)
        if home in (TARGET_WORK, TARGET_UNKNOWN, TARGET_ABSENT):
            ids.append(task)
    return ids


def _saved_reply_project(rooms, task):
    """One answer per work in this read only. Mailbox effects always supply fresh records."""
    from ouroboros.projects_registry import RoomResolver, _TASK_LINEAGE_LIMIT

    if not isinstance(rooms, RoomResolver):
        return int(rooms(task) or 0)
    store_bindings.reply_snapshot()
    if task in rooms.reply_projects:
        return rooms.reply_projects[task]
    project = reply_project(rooms, task)
    if rooms.complete and len(rooms.reply_projects) < _TASK_LINEAGE_LIMIT:
        rooms.reply_projects[task] = project
    return project


def reply_placement(rooms, ref):
    """A missing opener keeps the same candidate and gap keys as an unreadable reference."""
    home, task, chat = reply_target(rooms, ref)
    if "telegram_room_chat_id" in ref:
        room = ref["telegram_room_chat_id"]
        room = room if type(room) is int and room > 0 else 0
    elif home == TARGET_WORK and task:
        try:
            room = _saved_reply_project(rooms, task)
        except OpeningUnavailable:
            return TARGET_UNKNOWN, task, chat, 0
    else:
        room = chat if home == TARGET_ROOM else 0
    return home, task, chat, room


def reply_target_room(row: Mapping[str, Any], project_chat_ids, rooms: Callable[..., int], on_unreadable=None) -> int:
    """The Project of an owner row's direct Reply target, 0 when none: one hop, never its ancestry.

    The reference is the host's, resolved when the row was accepted; one saved before
    ``target_home`` existed, or stamped as a private contact once was, is decided by its actual
    target row (``reply_target``). The bundled Telegram bridge's Reply keeps the room its turn was
    given at acceptance (``telegram_room_chat_id``; 0: its own conversation's), never decided again."""
    ref = row.get("reply_to") if row.get("direction") == "in" else None
    if not isinstance(ref, dict) or ref.get("unresolved"):
        return 0
    if "telegram_room_chat_id" in ref:  # the room the host decided once for the bundled bridge's Reply: never again
        room = ref["telegram_room_chat_id"]
        return room if type(room) is int and room > 0 and room in project_chat_ids else 0
    home, task, chat, room = reply_placement(rooms, ref)
    if home == TARGET_UNKNOWN and hasattr(rooms, "reply_gaps"):
        # An earlier index can name this candidate without gap keys. Report only the
        # additional Project(s) in doubt, never invalidate the independent written room.
        possible = _could(task, chat, reply_chat(row), project_chat_ids, rooms)
        rooms.reply_gaps.update(possible)
        if possible and on_unreadable is not None:
            on_unreadable(OpeningUnavailable("Uncertain Reply rooms", possible=possible))
    return room if room in project_chat_ids else 0


def stamped_room_echo(row: Mapping[str, Any], entry_chat: int) -> bool:
    """Whether a stored row is an accepted web echo whose persisted ``kind: "room_echo"`` stamp limits
    its display, replay included, to the room it was written in (CLIENT_CONTRACT §5; the live twin is
    ``chat_activity.mainThreadAccepts``). The producer writes the stamp only on an accepted inbound web
    row outside Main, so Main is never a stamped row's *guessed* room: a reservation lost after the
    acceptance leaves the row in its written room instead of resurfacing it in Main. The stamp grants
    no routing authority — unstamped legacy and external-transport rows keep their implicit Main
    mirror, a row written to Main stays Main's, and a Reply-target appearance (``reply_target_room``)
    is untouched."""
    return (entry_chat != 1 and row.get("kind") == "room_echo"
            and row.get("direction") == "in" and row.get("source") == "web")


def read_room_fact(read, *args, on_unreadable=None):
    """A checked projection may name one unavailable fact without treating it as a negative answer."""
    if on_unreadable is None:
        return read(*args)
    try:
        return read(*args)
    except (OSError, StoreError, ValueError) as exc:
        on_unreadable(exc)
        return None


def row_rooms(entry_chat: int, row: Mapping[str, Any], project_chat_ids, rooms: Callable[..., int], *,
              on_unreadable=None, placement=None) -> FrozenSet[int]:
    """Every room the room rule puts one stored row in, as chat ids (binding-origin copies apart).

    ``rooms`` is the room rule (``projects_registry.RoomResolver``), the one the live bus addresses
    by, so a task's rows replay where its frames went: a later binding moves ordinary task speech.
    Host rows about an act keep their issuing room; work speech written elsewhere keeps that room
    too and joins its work's room. An accepted web echo keeps its persisted display stamp
    (``stamped_room_echo``): a reservation lost after the acceptance never guesses it into Main.
    Private Presence contact (its notice, question and their answers)
    is Main's and its work's Project's, never a place room's: one row, wherever it is shown. A place's
    rows stay its room's; the host's Done row of work it started also stands in the Project that work
    lives in, as every root's does. Checked projections can report unavailable facts and keep other proofs;
    ``project_chat_ids=None`` means the reservations are unavailable, not that there are no Projects."""
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID, is_a2a_chat_id
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.presence_owner_contact import private_main_row
    from ouroboros.project_dialogue import (MAIN_PINNED_ROW_TYPES, ORIGIN_ADDRESSED_NOTICE_TYPES,
                                            WORK_SPEECH_ELSEWHERE_TYPES, bound_room_chat)

    if is_a2a_chat_id(entry_chat):
        return frozenset()
    if row.get("type") == "project_notice":
        return frozenset({entry_chat})  # A Project notice's receipt always stays in its written room.
    from ouroboros.chat_references import telegram_chat_row

    def work_room():
        return read_room_fact(bound_room_chat, rooms, row, on_unreadable=on_unreadable)

    def reply_room():
        if placement is not None:
            return placement[3]
        if project_chat_ids is not None:
            return read_room_fact(lambda: reply_target_room(row, project_chat_ids, rooms, on_unreadable),
                                  on_unreadable=on_unreadable)
        return None

    def known_nonproject_chat():
        return project_chat_ids is not None and entry_chat not in project_chat_ids

    if row.get("direction") == "in" and telegram_chat_row(row.get("source"), entry_chat, row.get("client_message_id")):
        # The bridge's own chat id is a Telegram address, never a room's: its owner rows are Main's and that
        # conversation's, never a Project bearing the same number by that number alone; a Reply joins the room the
        # host decided for its turn, even that Project's (an older row's target there is this conversation's).
        ref = row.get("reply_to")
        extra = reply_room()
        decided = isinstance(ref, dict) and "telegram_room_chat_id" in ref
        return frozenset({1, *({entry_chat} if known_nonproject_chat() else ()),
                          *({extra} if extra and (decided or extra != entry_chat) else ())})
    if private_main_row(dict(row)):
        work = work_room() if project_chat_ids is not None else None
        return frozenset({1, work}) if work in (project_chat_ids or ()) else frozenset({1})
    kind = row.get("type")
    if entry_chat == 1 and kind == "task_summary" and row.get("schedule_report_only") is True:
        return frozenset({1})  # a schedule's local terminal card is not a Place reply
    if row_provenance(row) == "place":  # a place's rows stay its room's; its work's Done row is its Project's too
        work = work_room() if kind == "task_summary" and project_chat_ids is not None else None
        return frozenset(({entry_chat} if entry_chat != 1 else set()) |
                         ({work} if work in (project_chat_ids or ()) else set()))
    speech = kind in WORK_SPEECH_ELSEWHERE_TYPES
    if row.get("direction") == "out" and row.get("logical_room_chat_id") == 1 and not kind:
        task = str(row.get("task_id") or "")
        bound_key = read_room_fact(lambda: rooms.explicitly_bound(task) if hasattr(rooms, "explicitly_bound")
                                   else task in getattr(rooms, "bindings", {}), on_unreadable=on_unreadable)
        if bound_key is None:
            return frozenset()  # this stamp's Main effect depends on absence of a binding
        if not bound_key:
            return frozenset({1, *({entry_chat} if known_nonproject_chat() else ())})
    lifecycle = kind in MAIN_PINNED_ROW_TYPES
    if lifecycle and entry_chat == 1:
        return frozenset({1})  # Main's own lifecycle notices need neither the registry nor task lineage
    bound = 0 if speech or kind in ORIGIN_ADDRESSED_NOTICE_TYPES else work_room()
    if project_chat_ids is None:
        # A proven unbound ordinary row shows in its own room whether it is reserved or not. Additional
        # memberships are not known. A lifecycle row's placement does depend on that distinction.
        return frozenset({entry_chat}) if bound == 0 and not lifecycle else frozenset()
    found = set()
    if not lifecycle and bound is not None and (bound or entry_chat) in project_chat_ids:
        found.add(bound or entry_chat)
    if bound == 0 and entry_chat not in project_chat_ids and entry_chat != 1:
        found.add(entry_chat)
    if (entry_chat != HIDDEN_CHAT_ID and entry_chat not in project_chat_ids and (lifecycle or bound == 0)
            and not stamped_room_echo(row, entry_chat)):  # a stamped echo keeps its written address, replay included
        found.add(1)
    extra = work_room() if speech else reply_room()
    if extra in project_chat_ids:
        found.add(extra)
    return frozenset(found)


def appearance_keys(row: Mapping[str, Any], project_chat_ids, rooms: Callable[..., int], *, placement=None) -> List[str]:
    """The ``dialogue_store`` appearance index keys of a row some Project shows outside its written
    room: ``room:<chat>`` where that room is fixed when the row is written (work speech and private
    contact: their work's room then), ``task:<id>`` for a Reply whose target follows its task, so a
    later binding reaches it through the Project's bound tasks (and their own rows by their task ids).
    A candidate superset; ``row_rooms`` decides. A Reply whose saved target is not found takes the keys
    it could have as either home, so a read after an import or a repair finds and decides it; one whose
    target is ``TARGET_UNKNOWN`` takes them behind ``GAP_KEYS`` too: the Projects it could join disclose
    it while it stays unknown (``room_appearances.unknown_targets`` decides it again)."""
    from ouroboros.presence_owner_contact import private_main_row
    from ouroboros.project_dialogue import WORK_SPEECH_ELSEWHERE_TYPES, bound_room_chat

    try:
        written = int(row.get("chat_id", 1))
    except (TypeError, ValueError):
        written = 1
    if written != 1 and row.get("direction") == "out" and row.get("logical_room_chat_id") == 1:
        return ["room:1"]  # membership still follows a later Project binding, if any
    keys: set = set()
    if row.get("type") in WORK_SPEECH_ELSEWHERE_TYPES or private_main_row(dict(row)):
        keys.add(bound_room_chat(rooms, row))
    elif isinstance(row.get("reply_to"), dict) and row.get("direction") == "in" and not row["reply_to"].get("unresolved"):
        home, task, chat, room = placement or reply_placement(rooms, row["reply_to"])
        keys.add(room)
        if home == TARGET_WORK and task:
            keys.add(f"task:{task}")
        elif home in (TARGET_UNKNOWN, TARGET_ABSENT):  # the keys it would have as either home stay candidates
            could = [*([f"task:{task}"] if task else ()),
                     *(f"room:{room}" for room in _could(task, chat, written, project_chat_ids, rooms))]
            keys.update([*could, *(gap + key for gap in GAP_KEYS for key in could if home == TARGET_UNKNOWN)])
    return sorted(f"room:{key}" if isinstance(key, int) else key for key in keys
                  if not isinstance(key, int) or (key in project_chat_ids and key != written))


def binding_origin_allowed(entry_chat: int, row: Mapping[str, Any]) -> bool:
    """Whether a Project may also show this row as the owner message its binding names: never
    A2A traffic, private contact, a place's row or a host row pinned to Main."""
    from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.presence_owner_contact import private_main_row
    from ouroboros.project_dialogue import MAIN_PINNED_ROW_TYPES

    return not (is_a2a_chat_id(entry_chat) or private_main_row(dict(row)) or row_provenance(row) == "place"
                or row.get("type") in MAIN_PINNED_ROW_TYPES)


def room_membership(chat_id: int, project_chat_ids: set, source_refs: list | Callable[[], list],
                    rooms: Callable[..., int], *, on_unreadable=None):
    """Canonical room membership shared by history, exact-row and evidence readers.

    ``gateway.history_paging.history_source`` (the resolved lens) and ``chat_chain.room_holds`` (a filter)
    address the Project admissions in the dialogue store; change them with this rule. A Project also shows the owner
    message a binding names (its origin), kept by the room it was written in.
    Bounded readers can defer the origin lookup until a row actually needs it.
    Presentation-only hiding and cross-room question pointers belong to the UI caller.
    """
    from ouroboros.project_dialogue import entry_matches_source_ref

    def matches(entry_chat: int, entry: Optional[dict] = None) -> bool:
        row = entry if isinstance(entry, dict) else {}
        unknown = [] if on_unreadable is not None else None
        if chat_id in row_rooms(entry_chat, row, project_chat_ids, rooms,
                                on_unreadable=unknown.append if unknown is not None else None):
            return True
        if chat_id in project_chat_ids and source_refs and binding_origin_allowed(entry_chat, row):
            if callable(source_refs):
                from ouroboros.owner_relay import source_words

                if source_words(row) is not None and entry_matches_source_ref(row, source_refs()):
                    return True
            elif entry_matches_source_ref(row, source_refs):
                return True
        for error in unknown or ():
            if not isinstance(error, OpeningUnavailable) or error.possible is None or chat_id in error.possible:
                on_unreadable(error)  # only an undecided hit can change the selection
                break
        return False

    return matches
