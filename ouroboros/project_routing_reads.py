"""Display facts for routing, the live roster and addressed dialogue, and the keyed rule that dates a new binding.
Admission checks its own reservations.

The JSON reader must decode every record. Keep only the winning records for presentation.
The activity read can still scan the span of the Projects in a dense dialogue store.
"""
from __future__ import annotations

import heapq
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, Iterable

from ouroboros import dialogue_store, project_admission, projects_registry, room_membership, store, store_bindings
from ouroboros.binding_keys import binding_address, lens_chat, room_address
from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
from ouroboros.dialogue_provenance import row_provenance
from ouroboros.store import StoreBusy, StoreMigrating, acquisition_budget
from ouroboros.store_binding_index import decode_facts
from ouroboros.store_binding_rows import InvalidBinding, lineage_in
from ouroboros.store_capture import capture

_WINDOW = 40


def _reservation_time(row):
    """First sort in list_reserved_projects. Equal times keep file order."""
    return str(row.get("last_active_at") or row.get("updated_at") or row.get("created_at") or "")


def display_reservations(root: Any, ids: Iterable[str], *, require_readable: bool = False) -> dict[str, dict]:
    """The first reservation per requested id, even when a newer deletion hides an active namesake."""
    selected = {}
    for row in project_admission.display_candidates(root, ids=ids, require_readable=require_readable):
        pid = row["id"]
        if pid not in selected or _reservation_time(row) > _reservation_time(selected[pid]):
            selected[pid] = row
    return selected


def active_project_id_for_chat(root: Any, chat: int) -> str:
    """The first active match in registry-only list_projects order, including closed rooms."""
    matches = project_admission.display_candidates(root, chat_ids=(chat,))
    active = (row for row in matches if row["lifecycle"] == projects_registry.PROJECT_ACTIVE)
    winner = max(active, key=lambda row: (str(row.get("last_active_at") or ""), row["id"]), default=None)
    return winner["id"] if winner else ""


def dialogue_reservations(root, projects, chats):
    """Keep rival claims in either direction, including damaged and deleted neighbours."""
    data, present = project_admission._registry_snapshot(root, allow_missing=True)
    records = data["projects"]
    select = project_admission._addressed_rows
    display = room_membership.HistoryReservations.display
    index = display(select(records, projects, chats))
    if not index.by_chat:
        project_admission._check_display_source(root, present, records)
    elif not (index.by_chat.keys() <= chats and index.by_id.keys() <= projects):
        # A move can name a new chat, an admission a previously unknown id.
        # A competing claim on the other key can precede either in the file.
        index = display(select(records, projects | index.by_id.keys(), chats | index.by_chat.keys()))
    return index


def _membership_row(root, row, written, chats, gaps):
    """Freeze a legacy Reply's actual target before collecting keys. A later
    import must not make membership ask for a task outside this selection."""
    from ouroboros.chat_chain import MalformedRowAddress

    ref = row.get("reply_to")
    if not isinstance(ref, dict) or ref.get("unresolved"):
        return row
    if row.get("direction") != "in" or is_a2a_chat_id(written) or row_provenance(row) == "place":
        return {**row, "reply_to": None}  # foreign addresses need no local lookup
    if "telegram_room_chat_id" in ref:
        if type(chat := ref["telegram_room_chat_id"]) is int:
            chats.add(chat)
        return row
    try:
        home, task, chat = room_membership.reply_target(SimpleNamespace(root=root), ref)
    except MalformedRowAddress:
        gaps.add("rooms_unreadable_reply")
    except (room_membership.OpeningImport, dialogue_store.HistoryGap) as exc:
        gaps.add("rooms_import_failed" if isinstance(exc, dialogue_store.HistoryGap) else "rooms_importing")
    else:
        chats.add(chat)
        return {**row, "reply_to": {"target_home": home, "task_id": task, "chat_id": chat}}
    return {**row, "reply_to": None}  # Only the extra appearance depends on this lookup.


class _DialogueRooms(projects_registry.RoomResolver):
    """Indexed history follows exact stored links and table keys, without launch checks."""

    def binding_chat(self, task_id):
        if task_id not in self._local:
            raise KeyError(task_id)
        if task_id not in self._selected:
            return 0
        row = self._selected[task_id]
        # A legacy string identifies only an opening. Its reservation has no say
        # in placement; a damaged address still blocks a fall-through to a parent.
        raw = row.get("project_chat_id") if isinstance(row, dict) else None
        if isinstance(raw, str) and binding_address(row)[0] and room_address(lens_chat(raw)):
            return 0
        try:
            chat = room_membership.history_address(row, self.reserved)
        except store.StoreError as exc:
            raise InvalidBinding(str(exc), project_id=binding_address(row)[0] or None) from exc
        if not chat:
            raise InvalidBinding("Unreadable task binding")
        return chat

    def home_reservations(self, chat_id):
        # An ambiguous admission still occupies its number. It cannot lend an
        # identity to a Reply, or make an ordinary row fall back to Main.
        if self.requested_project and self.requested_project["chat_id"] != chat_id:
            return []  # after ruling out a move, another admission cannot prove this appearance
        if chat_id in self.ambiguous:
            raise InvalidBinding("Ambiguous Project reservation")
        row = self.index.room(chat_id)
        return [row] if row is not None else []

    def lineage(self, task_id):
        # reply_project asks only after ruling out a move. A missing task
        # can be ordinary, or an identity the importer explicitly set aside.
        facts = super().lineage(task_id)
        if not facts:
            from ouroboros.store_import import occupied_reason

            if occupied_reason(self.root, self._key(task_id)):
                raise room_membership.InvalidOpeningRecord("Reply target set aside")
        return facts


class BindingRooms(projects_registry.RoomResolver):
    """The indexed current rule for dating one new binding (``room_messages.binding_rooms``). A task answers from its
    own stored row and links, read with a page's keys or on demand, never from the whole map. The row stays as
    stored until asked, so a miss, a stored null and a damaged document stay apart, and only a walk that needs the
    damaged one fails. Every read must find the file and revision of the first (``stamp``). ``confirm`` looks once
    more, which also covers what its caller read beside this rule."""

    def __init__(self, root, index):
        super().__init__(root, current=True, indexed=True, reserved=index)
        self._answers, self._held, self.stamp = {}, {}, None  # these answers serve no other reader
        self._direct = {}  # inherited answers can vary with the caller's hints, direct addresses cannot

    @property
    def bindings(self):
        raise RuntimeError("A new binding's rooms have no whole bindings map")

    def _read(self, task_ids):
        legacy = store_bindings.legacy_present(self.root)  # before the snapshot: an import can remove the file
        with store.open_store(self.root, write=False, published_only=True) as txn:
            if legacy is not False:
                store_bindings.placement_revision_in(txn, legacy=legacy)
            lineage = lineage_in(txn, task_ids)
            captured = store_bindings.select_in(txn, task_ids=lineage)
        if self.stamp not in (None, captured.stamp):
            raise store.StoreError("Task bindings changed while a new one was dated")
        self.stamp = captured.stamp
        self._local.update(lineage)
        self._held.update((tid, raw) for page in captured.pages for _hit, tid, _first, raw in page.tuples())

    def confirm(self):
        self._read(())
        return self.stamp

    def warm(self, task_ids):
        if missing := {str(tid) for tid in task_ids if tid} - self._local.keys():
            self._read(missing)
        return True

    def _facts(self, task_id):
        if task_id not in self._local:
            self._read((task_id,))
        return self._local[task_id]

    def explicitly_bound(self, task_id):
        key = self._key(task_id)
        self._facts(key)
        return key in self._held

    def binding_chat(self, task_id):
        self._facts(task_id)
        if task_id not in self._held:
            return 0
        if task_id not in self._direct:
            row = decode_facts(self._held[task_id])
            self._direct[task_id] = room_membership.history_address(row, self.reserved, direct_only=self.index.direct_only)
        return self._direct[task_id]


def _dialogue_facts(root, tasks, source_keys, project_gaps):
    """Capture links, placements and possible openings together. A failed reverse read
    cannot invalidate a placement proved by the task's own key."""
    if not tasks and not source_keys:
        return {}, {}, {}

    def opening_read(read):
        try:
            return read()
        except store_bindings.UnreadableBinding:  # known damage at capture or on decoding a pending row
            project_gaps.add("rooms_unreadable_bindings")
            return None

    try:
        pinned = store_bindings.scoped_projection(root, require_imported=True)
    except StoreMigrating:
        # The enclosing operation could not prove the map complete at its revision.
        project_gaps.add("rooms_unreadable_bindings")
        with store.open_store(root, write=False) as txn:
            lineage = lineage_in(txn, tasks)
        return lineage, dict.fromkeys(lineage), {}
    legacy = store_bindings.legacy_present(root) if pinned is None else False
    with store.open_store(root, write=False) as txn:
        lineage = lineage_in(txn, tasks)
        if pinned is None:
            # An empty table cannot refute a legacy move until its file is accounted for.
            if legacy is not False:
                try:
                    store_bindings.placement_revision_in(txn, legacy=legacy)
                except StoreMigrating:
                    project_gaps.add("rooms_unreadable_bindings")
                    return lineage, dict.fromkeys(lineage), {}
            try:
                selected = store_bindings.slim_rows_in(txn, lineage) if lineage else None
                candidates = None
                if source_keys:
                    candidates = opening_read(lambda: store_bindings.select_in(txn, source_keys=source_keys))
            except StoreMigrating:
                if not store_bindings.import_refusal(txn):
                    raise
                # No walk may infer absence. Fixed memberships still stand.
                project_gaps.add("rooms_unreadable_bindings")
                return lineage, dict.fromkeys(lineage), {}
    if pinned is not None:
        bindings = {key: pinned[key] for key in lineage if key in pinned}
        matches = store_bindings.select_bindings(root, source_keys=source_keys) if source_keys else None
    else:
        bindings = selected.slim(isolate_errors=True) if selected is not None else {}
        matches = opening_read(candidates.finish) if candidates is not None else None
    return lineage, bindings, matches.rows if matches is not None else {}


def dialogue_rooms(root, rows, gaps, *, requested=None):
    """Reservations and proven rooms for each (written chat, original row), in order.

    Main needs one reader per row. A read of one address may also ask whether
    its requested Project holds the original as a binding's opening.
    """
    from ouroboros.project_dialogue import _entry_source_identities, entry_matches_source_ref, source_refs_for_project

    scoped = store_bindings.reply_snapshot()
    chats = set() if requested is None else {requested}
    project_gaps = gaps if requested is None else set()
    source_keys = set()
    tasks, views = set(), []
    for written, row in rows:
        chats.add(written)
        view = _membership_row(root, row, written, chats, project_gaps)
        tasks.update(str(tid).strip() for tid in room_membership.reply_keys(root, view) if tid)
        origin = requested is not None and room_membership.binding_origin_allowed(written, row)
        if origin:
            source_keys.update(_entry_source_identities(row))
        views.append((written, view, row if origin else None))
    lineage, bindings, openings = _dialogue_facts(root, tasks - {""}, source_keys, project_gaps)
    chats.update(row["chat_id"] for row in lineage.values() if row.get("chat_id") is not None)
    # A matched opening may still name the requested chat even after its Project moved.
    projects = {pid for row in openings.values() if (pid := binding_address(row)[0])}
    for binding in bindings.values():
        pid, chat = binding_address(binding)
        if pid:
            projects.add(pid)
        if chat:
            chats.add(chat)
    try:
        index = (room_membership.history_reservations(root) if scoped
                 else dialogue_reservations(root, projects, chats))
    except (OSError, ValueError):
        if requested is not None:
            raise
        gaps.add("rooms_unreadable_registry")
        return None, [frozenset()] * len(views)

    reserved = {pid: row for pid, row in index.by_id.items() if row}
    # A nearer move still wins over a competing claim on the admitted chat.
    ambiguous = index.by_chat.keys() - {row["chat_id"] for row in reserved.values()}
    rule = _DialogueRooms.from_selection(root, lineage=lineage, bindings=bindings, reserved=reserved,
                                         history_chats=index.by_chat.keys())
    rule.index = index
    rule.ambiguous = ambiguous
    rule.requested_project = index.room(requested) if requested is not None else None

    def unreadable(exc):
        if (isinstance(exc, InvalidBinding) and exc.project_id and rule.requested_project
                and exc.project_id != rule.requested_project["id"]):
            return  # this binding cannot place the row in the requested Project
        if isinstance(exc, (InvalidBinding, store_bindings.UnreadableBinding)):
            gaps.add("rooms_unreadable_bindings")
        elif isinstance(exc, room_membership.OpeningImport):
            gaps.add("rooms_importing")
        elif isinstance(exc, dialogue_store.HistoryGap):
            gaps.add("rooms_import_failed")
        elif isinstance(exc, room_membership.InvalidOpeningRecord):
            gaps.add("rooms_unreadable_reply")
        elif isinstance(exc, room_membership.OpeningUnavailable):
            if requested is None or exc.possible is None or requested in exc.possible:
                gaps.add("rooms_unreadable_reply")
        else:
            raise exc

    # A Reply or a binding's opening can only add a Project. Main's manifest
    # needs every appearance, an exact read only those in the requested room.
    project = requested in index.by_chat
    if project:
        gaps.update(project_gaps)
    memberships = []
    for written, view, original in views:
        if requested is not None and not project and view.get("reply_to"):
            view = {**view, "reply_to": None}
        shown = room_membership.row_rooms(written, view, index.by_chat.keys(), rule, on_unreadable=unreadable)
        if ambiguous.intersection(shown):
            if not rule.requested_project:
                gaps.add("rooms_unreadable_bindings")
            shown = shown - ambiguous
        if project and requested not in shown and openings and original is not None:
            lens = index.select(openings, requested, subset=True, gaps=gaps)
            # Check the original bytes, never the view with its resolved Reply.
            if entry_matches_source_ref(original, source_refs_for_project(root, requested, bindings=lens)):
                shown = shown | {requested}
        memberships.append(shown)
    return index, memberships


def _select(records, limit, clocks):
    best, total, low, high = [], 0, None, None
    for index, raw in enumerate(records):
        chat = project_admission.display_chat_id(raw)
        if chat is None or raw.get("lifecycle", projects_registry.PROJECT_ACTIVE) != projects_registry.PROJECT_ACTIVE:
            continue
        total += 1
        low = chat if low is None else min(low, chat)
        high = chat if high is None else max(high, chat)
        at = max(str(raw.get("last_active_at") or ""), clocks.get(chat, ""))
        # list_projects sorts the reservation list stably. Only duplicate keys use its earlier order.
        entry = (at, raw["id"], _reservation_time(raw), -index, chat, raw)
        if len(best) < limit:
            heapq.heappush(best, entry)
        else:
            heapq.heappushpop(best, entry)
    return best, total, (low, high)


def _room_clocks(root, best, total, span):
    # A clock can only raise a rank. Include cutoff ties; lower clocks cannot
    # move even the last winner. A legacy id may exceed SQLite's integer range.
    if total == len(best):
        keys = tuple(str(chat) for *_, chat, raw in best)
        where = f"chat_id IN ({','.join('?' for _ in keys)})"
    else:
        cutoff = best[0][0]
        try:
            cutoff.encode('utf-8')
        except UnicodeEncodeError as exc:  # JSON accepts lone surrogates; the prefix is still a lower bound.
            cutoff = cutoff[:exc.start]
        where = "chat_id BETWEEN ? AND ? AND activity_at >= ?"
        keys = (str(span[0]), str(span[1]), cutoff)
    with dialogue_store.transaction(root, write=False) as conn:
        clocks = capture(conn, f"SELECT chat_id, activity_at FROM rooms WHERE {where}", keys,
                         ("chat_id", "activity_at"))
    return dict(clocks.tuples())


def routing_window(root: Any, *, limit: int = _WINDOW, foreground: bool = False) -> tuple[list[dict], int, bool]:
    """Main's routing fields in activity order, exact active total, and whether the clock was unavailable."""
    data, present = project_admission._registry_snapshot(root, allow_missing=True)
    records = data["projects"]
    limit = max(0, min(limit, _WINDOW))
    best, total, span = _select(records, limit, {})
    if not best:
        project_admission._check_display_source(root, present, records)
        # Only known inactive reservations prove that there are no active Projects.
        inactive = (projects_registry.PROJECT_DELETING, projects_registry.PROJECT_TOMBSTONED)
        if not total and any(project_admission.display_chat_id(row) is None or row.get("lifecycle") not in inactive
                             for row in records):
            raise ValueError("Unreadable reservations prevent an empty Project window")
        return [], total, False
    try:
        with acquisition_budget(0) if foreground else nullcontext():
            clocks = _room_clocks(root, best, total, span)
    except (StoreBusy, StoreMigrating):
        if not foreground:
            raise
        clocks = None  # the same registry winners, with no second decode or inferred room facts
    if clocks:
        best, _, _ = _select(records, limit, clocks)
    rows = []
    for *_, raw in sorted(best, reverse=True):
        row = project_admission.display_row(raw)
        rows.append({key: row[key] for key in ("id", "chat_id", "lifecycle", "name", "working_dir") if key in row})
    return rows, total, clocks is None
