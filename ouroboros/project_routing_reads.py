"""Display facts for routing and the live roster. Admission still checks its own reservations.

The JSON reader must decode every record. Keep only the winning records for presentation.
The activity read can still scan the span of the Projects in a dense dialogue store.
"""
from __future__ import annotations

import heapq
from contextlib import nullcontext
from typing import Any, Iterable

from ouroboros import dialogue_store, project_admission, projects_registry
from ouroboros.store import StoreBusy, StoreMigrating, acquisition_budget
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
