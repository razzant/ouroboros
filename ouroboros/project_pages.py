"""Read a page of Project rooms. A continuation belongs to one search and one observed catalogue.

The file reader still visits the registry. Only matches and requested chats need room clocks,
and only matches determine the order a continuation must preserve. An indexed reader can
replace _read_page without changing the gateway or the continuation protocol.
"""
from __future__ import annotations

import base64
import hashlib
import heapq
import json
import re
import unicodedata
from typing import Any, NamedTuple

from ouroboros import dialogue_history_evidence
from ouroboros import dialogue_store as ds
from ouroboros import projects_registry as registry
from ouroboros import room_messages, store, store_bindings
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
from ouroboros.store_access import acquisition_budget, published_dialogue_reads, published_transactions


class InvalidProjectPage(ValueError):
    """The client supplied an invalid page size or continuation."""


class ProjectCatalogChanged(Exception):
    """Restart the selection because a continuation would skip or repeat rooms."""


class _Cursor(NamedTuple):
    mode: str
    query: str
    basis: str
    at: str
    project_id: str
    revision: str

    def encode(self) -> str:
        raw = json.dumps(self, separators=(",", ":")).encode("ascii")
        return base64.urlsafe_b64encode(raw).decode("ascii")


def _decode(after: str) -> _Cursor:
    try:
        parts = json.loads(base64.b64decode(after, altchars=b"-_", validate=True).decode("ascii"))
        if isinstance(parts, list) and len(parts) == 6 and all(isinstance(p, str) for p in parts):
            cursor = _Cursor(*parts)
            if cursor.encode() == after and cursor.basis in ("activity", "message") and cursor.revision:
                return cursor
    except (TypeError, ValueError, RecursionError):
        pass
    raise InvalidProjectPage("Invalid Project page key.")


# ECMAScript whitespace and line terminators (projects_nav.js foldName). Python's \s includes
# U+0085 and the information separators and misses U+FEFF.
_SPACE = re.compile(r"[\t-\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]+")


def _fold(name: str) -> str:
    # Lowercase the whole string *after* removing marks: the final sigma depends on context.
    if not name.isascii():
        name = "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.category(c).startswith("M"))
    return _SPACE.sub(" ", name.lower()).strip(" ")


def _name(project):
    """Use the registry's room label for both matching and display, including legacy unnamed rows."""
    return str(project.get("name") or project["id"])


def _matcher(mode: str, query: str):
    if mode == "cli" and query:
        needle = query.casefold()
        return lambda project: needle in _name(project).casefold() or needle in project["id"].casefold()
    if mode != "find" or not (folded_query := _fold(query)):
        return None
    words = folded_query.split(" ")

    def matches(project):
        folded = _fold(_name(project))
        return all(word in folded for word in words)

    return matches


def project_page(drive_root: Any, *, mode: str, query: str = "", after: str | None = None,
                 limit: int | None = None, keep: tuple[int, ...] | list[int] = ()) -> dict:
    """Return one slice. Only matching ordinary rows spend the limit or advance the key."""
    if mode not in ("browse", "find", "cli") or not isinstance(query, str):
        raise InvalidProjectPage("Invalid Project page mode or query.")
    if limit is None:
        limit = 30 if mode == "cli" else 50
    if type(limit) is not int or not 1 <= limit <= 200:
        raise InvalidProjectPage("limit must be an integer from 1 to 200.")
    if not isinstance(keep, (tuple, list)) or any(type(chat) is not int for chat in keep):
        raise InvalidProjectPage("keep must contain integer chat ids.")
    cursor = _decode(after) if after is not None else None
    if cursor and (cursor.mode, cursor.query) != (mode, query):
        raise ProjectCatalogChanged
    return _read_page(drive_root, mode, query, cursor, limit, set(keep))


def _candidates(snapshot, mode, query, keep):
    """Check the entire display snapshot for ambiguity, even outside the search."""
    matches = _matcher(mode, query)
    complete = snapshot["sidebar_complete"]
    seen, chats = set(), set()
    hits, kept = [], []
    for project in snapshot["projects"]:
        pid, chat = project["id"], project["chat_id"]
        if pid in seen or chat in chats:
            raise ValueError("Ambiguous Project identity")
        seen.add(pid)
        chats.add(chat)
        if mode == "cli":
            if project["lifecycle"] != registry.PROJECT_ACTIVE or "closed" in project:
                continue
            # display_row checks ids and positive chats and normalizes folders and generations.
            # Main and paths containing NUL still fail cli_rooms.room_of, even on a partial page.
            if chat == WEB_UI_CHAT_ID or "\x00" in project.get("working_dir", ""):
                complete = False
                continue
        if matches is None or matches(project):
            hits.append(project)
        if chat in keep:
            kept.append(project)
    return hits, kept, complete


def _room_snapshot(root, chats, *, has_projects):
    """Check coverage before the room read. An import completing meanwhile leaves a conservative gap."""
    try:
        identity = dialogue_history_evidence.saved_history_identity(root)
    except ds.StoreMigrating:
        if has_projects:
            raise  # the rooms need clocks that are still in the legacy files
        return None, {}, {"unprepared": True}
    if identity is None:
        return None, {}, {}
    gaps = {}
    with published_dialogue_reads():
        for stream in ds.STREAMS:
            coverage = ds.range_coverage(root, stream)
            if not coverage["imported"] or coverage["gaps"]:
                gaps[stream] = coverage
    times, facts = room_messages.project_snapshot(root, chats)
    if store.file_identity(ds.path(root)) != identity:
        raise ds.StoreLost("Dialogue history changed while reading Projects")
    return times, facts, gaps


def _binding_activity(root, project_ids: set[str]) -> tuple[frozenset[str], bool]:
    """Return the Projects with a binding and whether the others are known to have none.

    A display's last-known map cannot establish absence. An unidentifiable legacy
    row leaves negatives open but cannot undo a binding that names a selected Project.
    """
    try:
        with acquisition_budget(0), published_transactions():
            bindings = store_bindings.projection(root)
    except store.StoreError:
        return frozenset(), False
    bound, complete = set(), True
    for row in bindings.values():
        try:
            pid = registry._checked(row)["project_id"]
        except ValueError:
            complete = False
            continue
        if pid in project_ids:
            bound.add(pid)
    return frozenset(bound), complete


def _read_page(root, mode, query, cursor, limit, keep):
    # The registry is replaced atomically. Its primary and profile must stand across the
    # clock read, or the pair may describe a catalogue that never existed.
    stamp = registry._reply_registry_identity(root)
    snapshot = registry.display_registry_snapshot(root, sidebar=True, require_readable=True, prove_absence=True)
    hits, kept, complete = _candidates(snapshot, mode, query, keep)
    chats = (p["chat_id"] for group in (hits, kept) for p in group)
    times, facts, gaps = _room_snapshot(root, chats, has_projects=bool(snapshot["projects"]))
    current = registry._reply_registry_identity(root)
    if stamp is None or current is None:
        raise OSError("Project registry identity unavailable")
    if stamp != current:
        raise ProjectCatalogChanged

    basis = "message" if times is not None else "activity"
    if stamp[0] is None and "unprepared" in gaps:
        # With no registry, legacy files still awaiting cutover cannot prove first use.
        complete = False
    # The registry stamp fixes the order of the matched slots and each creation
    # time. A first message at that same time is a new source. A keep-only room
    # may change or drop out of the request without moving the boundary.
    if times is not None:
        clock = (room_messages.GENERATION, [times.get(p["chat_id"]) or "" for p in hits])
    else:
        clock = [facts.get(p["chat_id"], {}).get("activity_at") or "" for p in hits]
    revision = hashlib.sha256(json.dumps([stamp, complete, basis, clock, gaps],
                                         sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if cursor and (cursor.basis, cursor.revision) != (basis, revision):
        raise ProjectCatalogChanged

    selected, total, remaining, boundary = _select(hits, facts, times, mode, cursor, limit, kept)
    next_key = _Cursor(mode, query, basis, *boundary, revision).encode() if boundary else None
    rows = []
    if selected:
        quiet = {p["id"] for p in selected if not registry._direct_activity(p, facts.get(p["chat_id"]) or {})}
        bound, bindings_complete = _binding_activity(root, quiet) if quiet else (frozenset(), True)
        with published_dialogue_reads():
            rows = registry._summary_rows(root, selected, facts, registry.main_cognition(),
                                          bound=bound, activity_complete=bindings_complete and not gaps)
    return {"projects": rows, "basis": basis, "next_key": next_key, "complete": complete,
            "remaining": remaining if complete else None, "total": total if complete else None,
            "catalog_revision": revision}


def _select(projects, facts, times, mode, cursor, limit, kept):
    def order(project):
        if times is not None:
            at = room_messages.dated(project, times)[0]
        else:
            room = facts.get(project["chat_id"], {})
            at = max(str(project.get("last_active_at") or ""), str(room.get("activity_at") or ""))
        return at, project["id"]

    boundary = (cursor.at, cursor.project_id) if cursor else None
    found = boundary is None
    pins, ordinary = [], []
    below = 0
    for project in projects:
        key = order(project)
        if mode != "cli" and project.get("pinned") is True:
            if cursor is None:
                pins.append((key, project))
        elif key == boundary:
            found = True
        elif boundary is None or key < boundary:
            below += 1
            if len(ordinary) < limit:
                heapq.heappush(ordinary, (key, project))
            else:
                heapq.heappushpop(ordinary, (key, project))
    if not found:
        raise InvalidProjectPage("Unknown Project page boundary.")
    remaining = below - len(ordinary)
    following = ordinary[0][0] if remaining else None
    selected = {}
    for group in (pins, ordinary, ((order(p), p) for p in kept)):
        for _, project in sorted(group, reverse=True):
            selected.setdefault(project["id"], project)
    rows = []
    for project in selected.values():
        row = registry._with_dialogue_facts(project, facts.get(project["chat_id"]), times)
        row["name"] = _name(project)
        rows.append(registry._presentation_row(row))
    return rows, len(projects), remaining, following
