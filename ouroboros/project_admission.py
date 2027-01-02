"""Project execution authority: committed reads, carried basis and final admission.

The registry remains the only durable authority. The registry facade re-exports
these operations for preparation consumers; queue admission holds Q through append.
Routing comparison covers identity and routing fields only, so activity or lock
occupancy never invalidates admission; each pass parses registry and bindings once.
"""
from __future__ import annotations

import copy
import os
import stat
from contextlib import ExitStack, contextmanager, nullcontext
from typing import Any, Collection, Iterable, Optional

from ouroboros.contracts.chat_id_policy import project_chat_id
from ouroboros.project_facts import (
    active_project_name_key, has_project_name_fallback, project_display_name, project_id_from_display_name,
    project_name_key, same_project_name, sanitize_project_id,
)
from ouroboros.project_registry_recovery import (
    PROJECT_ACTIVE, PROJECT_DELETING, could_be_first_registry, history_generation as _history_generation,
    read_document, registry_path, routing_row as _routing_row, validated_registry, writer_owns,
)
from ouroboros.utils import file_identity


class ProjectAdmissionError(RuntimeError):
    """A semantic refusal, distinct from an unreadable routing authority."""

    def __init__(self, reason: str, detail: str, lifecycle: str = ""):
        super().__init__(detail)
        self.reason, self.lifecycle = reason, lifecycle


def host_unscoped(task: dict) -> bool:
    """Fresh host admission proved no Project scope; restore never backfills it."""
    return (task.get("_project_scope_none") is True
            and not task.get("project_id") and "_project_admission" not in task)


def fresh_seed_unscoped(task: dict) -> bool:
    """Whether a conversation seed the host minted just now proves no Project scope (#2555).

    No binding can name an id this new, so the membership owner reads only what the
    seed carries. A room, a resource intent's room or a carried lineage stays
    uncertain: it is never attested absent here, and nothing is read from disk. A
    Presence place's own seed reads no intent's room (``task_project_membership``).
    """
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    if "_project_admission" in task or any(
            metadata.get(key) for key in ("origin_task_id", "origin_root_task_id", "root_task_id", "parent_task_id")):
        return False
    return task_project_membership(None, task, bindings_snapshot={}) == ("", False)


def carried_basis(source: dict) -> dict:
    """The Project basis a row or result carries, copied unchanged (#2547).

    The one definition every writer of a task result and every rebuild of a
    queue row (snapshot, direct root, restored locator) uses. A missing basis
    stays missing, so restore still holds the row; nothing is recaptured.
    Host-attested absence stays a queue-row fact: a Main row rebuilt from a
    result takes no Project hold that it would release.
    """
    return {"_project_admission": copy.deepcopy(source["_project_admission"])} if "_project_admission" in source else {}


def returned_basis(task: dict, stored: dict, attempt: int) -> dict:
    """The basis a returned row lacks, carried from its own result of the same attempt (#2725); else ``{}``.

    A room turn's body records the basis its carrier bound before the frame that teaches the queue row
    (``conversation_lane.handle_direct_turn_bound``) lands; a stop between them leaves the row without it.
    Only that gap is filled: the result is this task's, of the row's attempt (a direct first launch records
    0 for the row's 1, as ``task_admission._working_attempt_unstarted`` reads it), for the room the row names.
    A deferred program note's legacy stamp is provisional: only its carrier binds the actual folder.
    Never replace a real binding or attested absence, or look up today's folder to fill the gap."""
    prior = task.get("_project_admission")
    note = task.get("admission_author")
    provisional = (note and isinstance(prior, dict) and prior.get("legacy_basis") is True
                   and prior.get("project_id") == task.get("project_id"))
    if ("_project_admission" in task and not provisional) or task.get("_project_scope_none") is True or not isinstance(
            stored.get("_project_admission"), dict):
        return {}
    pid, recorded, owner = str(task.get("project_id") or "").strip(), stored.get("task_attempt"), stored.get("execution_owner")
    first_direct = (attempt == 1 and recorded == 0 and "admitted_dispatch_attempt" not in stored and isinstance(owner, dict)
                    and owner.get("kind") in {"direct", "presence"} and owner.get("task_attempt") == 0)
    if (not pid or stored.get("task_id") != task.get("id") or stored.get("project_id") != pid
            or stored["_project_admission"].get("project_id") != pid
            or type(recorded) is not int or recorded != attempt and not first_direct):
        return {}
    if note:
        try:
            basis = validate_project_admission(stored["_project_admission"])
        except ProjectAdmissionError:
            return {}
        room = basis["project"]
        if (not basis["frozen"] or basis.get("legacy_basis") or room is None
                or not room["chat_id"] == task.get("chat_id") == stored.get("chat_id")):
            return {}
    return carried_basis(stored)


def admitted_folder(basis: Any, project_id: str) -> Optional[str]:
    """The room folder a carried basis recorded, ``""`` for a room with none (#2547).

    Work admitted on this basis keeps that resource across stops and pooled
    continuations: a later rebind, or a sibling's first folder for the room, never
    moves it. ``None`` when nothing usable is carried (no basis, a legacy stamp,
    another room), and the caller reads the room's current row as before.
    """
    if (not isinstance(basis, dict) or basis.get("legacy_basis") or basis.get("project_id") != project_id
            or not isinstance(basis.get("project"), dict)):
        return None
    return str(basis["project"].get("working_dir") or "").strip()


def hold_unreadable_result(task: dict) -> bool:
    """Whether accepted Project work whose own result is unreadable waits held, never failed.

    Restore and live assignment share this rule: the same row keeps its id,
    payload and resources; hold release rechecks its original receipt, scope and
    no-dispatch or exact continuation evidence (exact budget, owner wait or
    resolver continuation) and canonical bindings; Stop/terminal results stay
    independent. An invalid basis or unreadable authority keeps the hold at any
    snapshot age, and bases are never recaptured. Exact budget pauses keep their
    own hold authority.
    """
    pause = task.get("_budget_pause")
    if (not task.get("_project_admission_restore_hold")
            and not (isinstance(pause, dict) and pause.get("exact_continuation") is True)
            and (task.get("project_id") or "_project_admission" in task)):
        task["_project_admission_restore_hold"] = {"reason": "project_routing_fence_lookup_failed",
                                                   "detail": "The task result is unreadable; the accepted task waits for it."}
    return bool(task.get("_project_admission_restore_hold"))


# A held row whose original Project nothing on record proves: no reread releases it (``revalidate_project_holds``),
# its deadline or the owner's Stop ends it (``pending_deadline_expirable``). The labelled holds are the ones that
# promise no start by themselves (an unconfirmed earlier run is the other); a failed lookup is checked again.
ASSIGNMENT_UNPROVEN = "project_assignment_unproven"
HOLD_LABELS = {"project_dispatch_unconfirmed": "Waiting: previous run unconfirmed",
               ASSIGNMENT_UNPROVEN: "Held: original Project not recorded"}
ENDING_LABEL = "Ending: its outcome is being recorded"


def project_hold_fact(task: dict) -> dict:
    """Read-only waiting fact; no new task phase or owner-action claim.

    Its label tells the waits apart: an authority reread until it answers, a previous run not confirmed
    unsent, and an original assignment nothing on record proves, which does not start by itself. A row whose
    failure or cancellation its host is already recording (``_terminalization_retry``) is checked no more: it
    says that ending (``ending``: the status recorded), never the wait it was held for."""
    hold = task.get("_project_admission_restore_hold")
    if not isinstance(hold, dict) or not hold:
        return {}
    ending = task.get("_terminalization_retry")
    if isinstance(ending, dict) and ending:
        return {**hold, "label": ENDING_LABEL, "ending": str(ending.get("status") or "")}
    reason = hold.get("reason")
    return {**hold, "label": isinstance(reason, str) and HOLD_LABELS.get(reason) or (
        "Waiting for task scope verification" if host_unscoped(task) else "Waiting for Project verification")}


def hold_after_resume(fact: Any) -> str:
    """What a Resume leaves holding its row (``project_hold_fact``), for its answer: its label, then what follows:
    an ending whose record is still being written gets no new start and no further Project check (only its record
    is retried; nothing is said about what an earlier attempt did), a read that failed is checked again by itself
    (no start is promised: other holds may remain), an unproven or invalid assignment never starts by itself and
    says what ends it and how to go on with only its unfinished part, and an unconfirmed previous run is promised
    nothing (it may have run). A hold read from a stale queue snapshot (``queue_freshness``) says only that, and
    asks for no stop or new order: the row may have changed since."""
    if not isinstance(fact, dict) or not fact.get("label"):
        return ""
    reason = fact.get("reason")
    if fact.get("queue_freshness") == "unknown":
        return f" {fact['label']}. The age of this queue reading is unknown; check the current status before acting."
    if fact.get("queue_freshness") == "stale":
        return f" {fact['label']}. This is an old queue reading: the row may have changed since, so read it again."
    return f" {fact['label']}." + (
        " Ouroboros is still recording its outcome; it gets no new start and no further Project check."
        if fact.get("ending")
        else "" if reason == "project_dispatch_unconfirmed"
        else " Nothing on record proves its original Project, so it does not start by itself: it waits until you"
             " stop it or its deadline passes. To go on, stop it and give again only what it has not finished."
        if reason == ASSIGNMENT_UNPROVEN else " Ouroboros checks it again by itself.")


def holds_for_reader(data: Any, reader: str = "", *, reader_dispatch: dict | None = None) -> dict:
    """What holds a task now, as one reader may act on it: its ``current_stop`` (``work_stop.stop_for_reader``) and,
    a fact apart and never in its place, the Project hold an effective result carries (``project_hold_fact``)."""
    from ouroboros.work_stop import stop_for_reader

    data = data if isinstance(data, dict) else {}
    stop = stop_for_reader(data.get("current_stop") or {}, data, reader, reader_dispatch=reader_dispatch)
    hold = data.get("project_admission_hold")
    return {**({"current_stop": stop} if stop else {}),
            **({"project_admission_hold": dict(hold)} if isinstance(hold, dict) and hold else {})}


def _confirmed_registry_path(drive_root: Any):
    """A readable registry cannot override a pending Reset or a damaged initialization witness."""
    path = registry_path(drive_root)
    generation = _history_generation(drive_root)
    if generation == "reset_pending":
        raise FileNotFoundError(f"Reset cleanup is unconfirmed for {path}")
    if generation != "current":
        raise FileNotFoundError(f"Profile initialization is unconfirmed for {path}")
    return path


def _registry_snapshot(drive_root: Any, *, allow_missing: bool = False,
                       require_known_absence: bool = False, pin=None) -> tuple[dict, bool]:
    """Read one revision. An absence-sensitive reader admits ENOENT only as first use."""
    path = _confirmed_registry_path(drive_root)
    try:
        stream = path.open(encoding="utf-8")
        with (pin(stream) if pin else stream) as source:
            return read_document(source), True
    except FileNotFoundError:
        if not allow_missing:
            raise
        if require_known_absence and not could_be_first_registry(drive_root):
            raise FileNotFoundError(str(path)) from None
        return {"projects": []}, False


def _strict_admission_snapshot(drive_root: Any, *, allow_missing: bool = False,
                               identity_only: bool = False, preserve_raw: bool = False) -> tuple[dict, bool]:
    """Lockless committed authority. Only absent legacy fields receive defaults.

    A missing registry is available as empty only without surviving evidence of
    an earlier registry or Project store. ``identity_only`` checks every row's object, unique id and
    chat reservation, leaving routing fields to the reader that selects a room
    (``_routing_row``): a malformed unrelated room never blocks a healthy one.
    Writers preserve raw neighbours and validate the selected row; the derived
    folder census needs every room's routing. Raw rows are never normalized.
    """
    data, present = _registry_snapshot(drive_root, allow_missing=allow_missing, require_known_absence=True)
    return validated_registry(data, identity_only=identity_only, preserve_raw=preserve_raw), present


def reserved_rooms(drive_root: Any) -> list:
    """Every reservation with its identity checked, read once: what one read lends its strict room checks
    (``reserved_project_for_chat``'s ``rows``, ``RoomResolver``'s ``reserved``) instead of a parse each."""
    return _strict_admission_snapshot(drive_root, allow_missing=True, identity_only=True)[0]["projects"]


def _batch_keys(values: Iterable, kind: type) -> set:
    """Check each address before deduplication: True and 1 would otherwise share a key."""
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError("Expected a collection of Project addresses")
    keys = set()
    for value in values:
        if type(value) is not kind:
            raise TypeError(f"Expected an exact {kind.__name__} Project address")
        keys.add(value)
    return keys


def by_ids(root: Any, ids: Iterable[str]) -> dict[str, dict]:
    """Exact reservations in file order, any lifecycle. Even an empty batch checks every identity.
    Only matches get routing checks and defaults. A failed check refuses the entire read."""
    wanted = _batch_keys(ids, str)
    data, _ = _strict_admission_snapshot(root, allow_missing=True, identity_only=True, preserve_raw=True)
    return {row["id"]: _routing_row(row) for row in data["projects"] if row["id"] in wanted}


def by_chats(root: Any, chat_ids: Iterable[int]) -> dict[int, dict]:
    """As by_ids, by reserved chat (including a legacy row's derived address). Nonpositive ids miss."""
    wanted = _batch_keys(chat_ids, int)
    return {row["chat_id"]: _routing_row(row) for row in reserved_rooms(root) if row["chat_id"] in wanted}


def _addressed_rows(rows: list, ids: set[str], chats: set[int]) -> Iterable[dict]:
    """Raw matches on either key, including a damaged row that still claims one of them."""
    for raw in rows:
        if not isinstance(raw, dict):
            continue
        pid, chat = raw.get("id"), raw.get("chat_id")
        if isinstance(pid, str) and pid in ids:
            yield raw
        elif chats:
            if "chat_id" not in raw:
                try:
                    chat = _routing_row(raw, identity_only=True)["chat_id"]
                except ValueError:
                    continue  # no legacy address can be derived
            if type(chat) is int and chat in chats:
                yield raw


_SIDEBAR_LIFECYCLES = (PROJECT_ACTIVE, PROJECT_DELETING)


def display_chat_id(raw: Any) -> int | None:
    """Check a display identity without copying the record. Only a missing chat gets a legacy address."""
    if not isinstance(raw, dict):
        return None
    pid = raw.get("id")
    if not isinstance(pid, str) or not pid or sanitize_project_id(pid) != pid:
        return None
    chat = raw["chat_id"] if "chat_id" in raw else project_chat_id(pid)
    return chat if type(chat) is int and chat > 0 else None


def display_row(raw: Any, *, sidebar: bool = False) -> dict | None:
    """One identifiable reservation. The sidebar only counts rows it excludes, without reading their fields."""
    chat = display_chat_id(raw)
    if chat is None:
        return None
    row = {"lifecycle": PROJECT_ACTIVE, "chat_id": chat, **raw}
    if sidebar and row["lifecycle"] not in _SIDEBAR_LIFECYCLES:
        return row
    if not isinstance(row["lifecycle"], str):
        row["lifecycle"] = "invalid"
    for field in ("routing_generation", "visible_revision"):
        try:
            row[field] = max(0, int(row.get(field) or 0))
        except (TypeError, ValueError):
            row[field] = 0
    if not isinstance(row.get("working_dir", ""), str):
        row["working_dir"] = ""
    return row


def _check_display_source(root, present, records):
    """An empty selection can only stand for a readable document or an unwitnessed absence."""
    from ouroboros.project_registry_recovery import witness_path

    if not present and witness_path(root).exists():
        raise FileNotFoundError("Project registry is missing beside its commit witness")
    if records and not any(display_chat_id(raw) is not None for raw in records):
        raise ValueError("Project registry contains no readable room")


def display_candidates(root: Any, *, ids: Iterable[str] = (), chat_ids: Iterable[int] = (),
                       require_readable: bool = False) -> list[dict]:
    """Display matches in file order, retaining duplicates and every lifecycle. Document errors propagate."""
    wanted, chats = _batch_keys(ids, str), _batch_keys(chat_ids, int)
    if not wanted and not chats:
        return []
    data, present = _registry_snapshot(root, allow_missing=True)
    rows = [row for raw in _addressed_rows(data["projects"], wanted, chats) if (row := display_row(raw)) is not None]
    if require_readable and not rows:
        _check_display_source(root, present, data["projects"])
    return rows


def _read_mark_claims(rows: list, requested: set[str], stamped: set[int]) -> Iterable[dict]:
    """A competing reservation can precede the row that tells us its other key."""
    ids, chats = set(), set()
    for raw in _addressed_rows(rows, requested, stamped):
        row = _routing_row(raw, identity_only=True)
        ids.add(row["id"])
        chats.add(row["chat_id"])
    if ids:
        yield from _addressed_rows(rows, ids, chats)


def read_mark_rooms(root: Any, ids: Iterable[str], chat_ids: Iterable[int]) -> tuple[dict[str, int], dict[int, str]]:
    """Map requested active ids to chats and all selected chats back to their reserving ids.

    A read mark needs an unambiguous identity, never a launch route. History keeps the reservation
    through deletion. A missing document cannot confirm a mark and needs no search of past dialogue.
    """
    requested, stamped = _batch_keys(ids, str), _batch_keys(chat_ids, int)
    if not requested and not stamped:
        return {}, {}
    data, _ = _registry_snapshot(root)
    claims = _read_mark_claims(data["projects"], requested, stamped)
    rows = validated_registry({**data, "projects": claims}, identity_only=True)["projects"]
    active = {row["id"]: row["chat_id"] for row in rows
              if row["id"] in requested and row["lifecycle"] == PROJECT_ACTIVE}
    return active, {row["chat_id"]: row["id"] for row in rows}


class InvalidRoomRoute(ValueError):
    """The prepared registry lacks the bound Project or its reservation fails the routing check."""


def reserved_project_for_chat(drive_root: Any, chat_id: int, *, rows: Optional[list] = None) -> dict:
    """Strict execution chat routing: every row's identity, then the matched room's routing; ``rows`` is a
    ``reserved_rooms`` read the caller already holds.

    Only a root with no surviving registry or Project store can attest to absence.
    """
    if rows is None and type(chat_id) is int:
        return by_chats(drive_root, (chat_id,)).get(chat_id, {})
    candidates = reserved_rooms(drive_root) if rows is None else rows
    selected = next((row for row in candidates if row["chat_id"] == chat_id), None)
    if selected is None:
        return {}
    try:
        return _routing_row(selected)
    except ValueError as exc:
        if rows is None:
            raise
        raise InvalidRoomRoute(str(exc)) from exc


def routed_reservation(root, chat, *, rows):
    """A strict walk only uses prepared rows. None would silently start a second read."""
    if rows is None:
        raise RuntimeError("Room reservations were not prepared")
    return reserved_project_for_chat(root, chat, rows=rows) or None


def display_registry_snapshot(drive_root: Any, *, require_readable: bool = False, sidebar: bool = False,
                              require_known_absence: bool = False, prove_absence: bool = False) -> dict:
    """Identity/history projection, never execution authority or a repair writer.

    Healthy rows survive an invalid neighbor. Retain identifiable chat reservations
    even when their routing fields are invalid; never turn invalid lifecycle active.
    The sidebar selects active and deleting rooms and carries ``sidebar_complete``
    for this read; tombstones are exclusions, not gaps. ``require_readable`` rejects a
    missing file with a commit witness. ``require_known_absence`` requires first-use evidence;
    ``prove_absence`` asks that evidence of the sidebar's completeness alone: the same rows, and
    a missing file complete only on first use (a lost or unconfirmed registry proves no absence).
    """
    from ouroboros.projects_registry import PROJECT_TOMBSTONED

    data, present = _registry_snapshot(
        drive_root, allow_missing=True, require_known_absence=require_known_absence)
    rows, tombstones, invalid_lifecycle = [], 0, False
    for raw in data["projects"]:
        row = display_row(raw, sidebar=sidebar)
        if row is None:
            continue
        if sidebar and row["lifecycle"] not in _SIDEBAR_LIFECYCLES:
            if row["lifecycle"] == PROJECT_TOMBSTONED:
                tombstones += 1
            else:
                invalid_lifecycle = True
            continue
        rows.append(row)
    complete = (present or require_readable) and len(data["projects"]) == len(rows) + tombstones
    if require_readable and not rows:
        _check_display_source(drive_root, present, data["projects"])
        if invalid_lifecycle:
            raise ValueError("Project registry contains a room with an invalid lifecycle")
        if not complete:
            raise ValueError("Project registry contains unreadable sidebar rows")
    if prove_absence and complete and not present:
        try:
            complete = could_be_first_registry(drive_root)
        except OSError:  # a history still importing or a trace that cannot be examined: first use is unconfirmed
            complete = False
    return {**data, "projects": rows, **({"sidebar_complete": complete} if sidebar else {})}


def frozen_admission(view: dict) -> dict:
    """Keep the admitted route. The folder census is only for the final check before enqueue."""
    basis = dict(view)
    basis.pop("workspace_claims", None)
    basis["frozen"] = True
    return basis


def validate_project_admission(view: Any) -> dict:
    """Malformed carried evidence is unavailable, never legacy absence."""
    try:
        if view is None:
            # Older snapshot/result writers also emitted null for absence. There
            # is no evidence to distinguish that from a lost prepared identity.
            raise ProjectAdmissionError("project_routing_fence_lookup_failed",
                                        "A null Project admission basis has unknown historical identity.")
        if (not isinstance(view, dict) or "project" not in view
                or not isinstance(view.get("project_id"), str)
                or sanitize_project_id(view["project_id"]) != view["project_id"]
                or type(view.get("frozen")) is not bool
                or "registry_present" in view and type(view["registry_present"]) is not bool):
            raise ValueError("invalid admission carrier")
        prior = view["project"]
        if prior is not None:
            if not isinstance(prior, dict) or prior.get("id") != view["project_id"]:
                raise ValueError("invalid prepared Project")
            required = {"id", "chat_id", "lifecycle", "routing_generation", "working_dir"}
            if not required <= prior.keys():
                raise ValueError("incomplete prepared Project")
            _routing_row({k: v for k, v in prior.items()
                          if not (k in {"created_at", "routing_incarnation"} and v is None)})
        if "workspace_claims" in view:
            claims = view["workspace_claims"]
            if (not isinstance(claims, dict) or not isinstance(claims.get("workspace"), str)
                    or not claims["workspace"] or not isinstance(claims.get("owners"), list)
                    or any(not isinstance(v, list) or len(v) != 4 or not isinstance(v[0], str)
                           or not v[0] or sanitize_project_id(v[0]) != v[0]
                           or type(v[1]) is not int or v[1] < 0
                           or any(x is not None and (not isinstance(x, str) or not x) for x in v[2:])
                           for v in claims["owners"])):
                raise ValueError("invalid workspace claims")
    except (ValueError, TypeError) as exc:
        raise ProjectAdmissionError("project_routing_fence_lookup_failed",
                                    "The carried Project admission basis is invalid.") from exc
    return view


def child_project_lineage(task_id: str, metadata: dict, *, row: Optional[dict] = None) -> list[str]:
    """Use the same host IDs at preparation and admission, in nearest-first order.

    The worker already has the row's nonempty parent and root overlaid on metadata.
    An old root retry's root names the prior attempt. Client retry labels name no room.
    """
    row = row or {}
    ids = [task_id, *(row.get(key) or metadata.get(key) for key in ("parent_task_id", "root_task_id"))]
    return list(dict.fromkeys(str(value) for value in ids if value))


def lineage_project(drive_root: Any, identities: Any, *, bindings_snapshot: Optional[dict] = None) -> str:
    """The room the nearest bound identity of a lineage names now, else ``""``.

    A move binds the moved root alone (``project_placement``); its running rows and workers keep
    the room they were admitted with. New work its tree schedules reads its room here, once,
    before anything is prepared for it, and its queue admission reads it again from the map read
    before Q (``bindings_snapshot``). Strict: an unreadable store or damaged row raises.
    """
    from ouroboros.projects_registry import project_binding_for_task
    from ouroboros.store_bindings import projection

    bindings = projection(drive_root) if bindings_snapshot is None else bindings_snapshot
    rows = (project_binding_for_task(drive_root, str(i or ""), strict=True, bindings_snapshot=bindings)
            for i in identities)
    return next((row["project_id"] for row in rows if row), "")


def task_project_membership(drive_root: Any, task: dict, *, bindings_snapshot: Optional[dict] = None) -> tuple[str, bool]:
    """Recover positive room evidence from host lineage before any scope-only permit.

    One strict bindings snapshot; no registry lock. The task's own, retry-attempt,
    ancestor and launching-task bindings are authority; a shared origin message is not.
    Explicit scopes remain valid without any room binding. A root acting for a Presence
    binding (its place's own turn, promoted root or follow-up) keeps the scope its place
    chose without a room: its own lineage, never an inherited intent's, root's or launching
    task's room. Its children and the owner's related work read their lineage like any work.
    """
    from ouroboros.dialogue_provenance import presence_metadata_binding, presence_record_metadata
    from ouroboros.store_binding_rows import checked_binding
    from ouroboros.store_bindings import projection

    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    intent = metadata.get("resource_intent")
    intent = intent if isinstance(intent, dict) else {}
    carried = presence_record_metadata(task)
    place = not str(carried.get("parent_task_id") or "").strip() and presence_metadata_binding(carried) is not None
    pid = str(task.get("project_id") or ("" if place else intent.get("project_id")) or "").strip()
    bindings = projection(drive_root) if bindings_snapshot is None else bindings_snapshot
    identities = [task.get(k) for k in ("id", "original_task_id", "timeout_retry_from")]
    identities += [] if place else [*(task.get(k) for k in ("root_task_id", "parent_task_id")),
                                    *(metadata.get(k) for k in ("origin_task_id", "origin_root_task_id"))]
    known = intent.get("kind") == "room_default" and (not place or intent.get("project_id") == pid != "")
    for identity in identities:
        if not identity or identity not in bindings:
            continue
        bound = checked_binding(bindings[identity], identity)["project_id"]
        if not pid:
            pid = bound
        known = known or bound == pid
    return pid, known


def own_room(task: dict, bindings_snapshot: dict) -> tuple[str, bool]:
    """The room a row names as its own, as ``task_project_membership``: its ``project_id``, else a binding of its own
    id or retry attempt, ``("", False)`` when none.

    A restored row without a basis or attested absence keeps this, its own earlier record, and only this: an
    ancestor's, launcher's or inherited intent's room (a move may have bound it since) is never its own, even when
    its own names another (``ASSIGNMENT_UNPROVEN``)."""
    own = {key: task.get(key) for key in ("id", "original_task_id", "timeout_retry_from", "project_id")}
    return task_project_membership(None, own, bindings_snapshot=bindings_snapshot)


def project_admission_basis(project_id: str, project: Optional[dict], *, frozen: bool = False) -> dict:
    """Carry the row actually consumed by preparation, including absence evidence.

    Frozen resources (explicit, inherited or already admitted) keep their folder;
    only room-default preparation depends on the room's generation and folder.
    Legacy rows have no incarnation: their existing created_at stays part of the
    basis. An exact restore carries those original fields across the loss.
    """
    return {"project_id": project_id, "project": None if project is None else {
        key: project.get(key) for key in (
            "id", "chat_id", "lifecycle", "routing_generation", "working_dir",
            "routing_incarnation", "created_at",
        )}, "frozen": frozen}


def answers_to_name(room: dict, name: str) -> bool:
    """Match a real name, else the one title a row could only key, else keep the id lookup of a source start or
    rebuild that had no title to store."""
    if key := active_project_name_key(room):
        return project_name_key(name) == key
    return same_project_name(name, room.get("name") or room["id"]) or (
        room.get("origin") in ("promote_chat_to_task", "reconcile") and has_project_name_fallback(room))


def require_project_name(room: dict, chosen_from: str) -> None:
    """An id selected by name still has to answer to it at the effect's reader or writer."""
    if chosen_from and not answers_to_name(room, chosen_from):
        raise ProjectAdmissionError("project_routing_fence_changed", f"ID {room['id']!r} now belongs to a Project "
                                    "with another name. Try again by name.")


def named_project_view(drive_root: Any, name: str, *, include_name: bool = False) -> dict:
    """The first id derived from this name that holds an active room now so titled, or is free for a new one.

    Only for a fresh request by name, never an explicit id, binding or replayed admission. The ids tried
    follow from the name alone, so a retry finds the room an earlier one made, while a room of that title
    under any other id needs its id. A deleting, deleted or renamed room keeps its id and chat, not the name.
    """
    import hashlib
    from itertools import count

    base = project_id_from_display_name(name)
    if not base:
        raise ValueError("A project name is required")
    data, present = _strict_admission_snapshot(drive_root, allow_missing=True, identity_only=True)
    rooms = {row["id"]: row for row in data["projects"]}
    chats = {row["chat_id"] for row in rooms.values()}
    pid = base
    for generation in count(1):
        row = _routing_row(rooms[pid]) if pid in rooms else None
        if row is None:
            if project_chat_id(pid) not in chats:
                break
        elif row["lifecycle"] == PROJECT_ACTIVE and answers_to_name(row, name):
            break
        suffix = hashlib.sha256(f"{base}:{generation}".encode()).hexdigest()[:12]
        # "--" never occurs in an id derived from a name. A hash-only id must still look unnamed.
        pid = f"{base[:50]}--{suffix}" if project_display_name(base, base) else f"proj_{suffix}"
    return _admission_view(pid, row, present, include_name=include_name)


def project_admission_view(drive_root: Any, project_id: str, *,
                           allow_unregistered: bool = False, frozen: bool = False, chosen_from: str = "",
                           include_name: bool = False) -> dict:
    """An addressed routing basis. Check a selected name on the same full row, without carrying it into the basis."""
    data, present = _strict_admission_snapshot(drive_root, allow_missing=allow_unregistered, identity_only=True)
    project = next((_routing_row(row) for row in data["projects"] if row["id"] == project_id), None)
    if project is None and not allow_unregistered:
        raise ProjectAdmissionError("project_routing_fence_changed", "The registered Project is missing.")
    if project is not None and project["lifecycle"] == PROJECT_ACTIVE:
        require_project_name(project, chosen_from)
    return _admission_view(project_id, project, present, frozen=frozen, include_name=include_name)


def _admission_view(pid, row, present, *, frozen=False, include_name=False) -> dict:
    view = {**project_admission_basis(pid, row, frozen=frozen), "registry_present": present}
    # Same-read presentation for a duplicate receipt, outside the fenced room fields.
    if include_name and row is not None:
        view["project_name"] = row.get("name") or pid
    return view


def direct_turn_basis(drive_root: Any, project_id: str) -> dict:
    """The room row a direct turn's binding consumes, frozen as queued work keeps it (#2547).

    A direct turn has no queue append, so its binding is the admission: the caller
    binds under this basis. An absent room is registered first, as binding always did.
    """
    from ouroboros.projects_registry import create_project

    basis = project_admission_view(drive_root, project_id, allow_unregistered=True, frozen=True)
    if basis["project"] is None:
        basis = project_admission_basis(
            project_id, create_project(drive_root, project_id, admission_basis=basis), frozen=True)
    return basis


def _folder_claim(row: dict) -> list:
    return [row["id"], row["routing_generation"], row.get("routing_incarnation"), row.get("created_at")]


def _folder_owners(rows: Any, canonical: str, *, skip_unresolved: bool = False) -> list:
    """Ordered claims of the active rooms whose folder resolves to ``canonical`` now.

    Every folder is resolved at each call: an earlier normcase(realpath) cannot
    certify a path that an external rename or symlink swap has since redirected.
    Only display snapshots pass ``skip_unresolved=True``: they stop at the first
    owner and skip rows before it whose folder fails to resolve.
    """
    from ouroboros.project_facts import _normalized_workspace

    owners = []
    for row in rows:
        if row["lifecycle"] != PROJECT_ACTIVE or not (wd := row.get("working_dir")):
            continue
        try:
            if _normalized_workspace(wd) != canonical:
                continue
        except (OSError, ValueError, RuntimeError, OverflowError):
            if not skip_unresolved:
                raise
            continue
        owners.append(_folder_claim(row))
        if skip_unresolved:
            break
    return owners


def select_folder_scope(rows: Collection[dict], canonical: str, *, skip_unresolved: bool = False,
                        recheck: bool = False) -> tuple[str, list]:
    """First exact owner in registry order, else the folder's own shelf and any claim on it (#6787).

    A recheck streams full routing validation over the identity-only snapshot. Display alone
    may skip a broken path and stop at the first match. All rows still reserve their ids.
    Only a collision needs an index and a test for two spellings of the same directory.
    Folder generations use a different hash input from a room named after the old id.
    A bare shelf opens no chat, so a matching chat number alone never moves it.
    """
    import hashlib
    import pathlib
    from itertools import count

    owners = _folder_owners(map(_routing_row, rows) if recheck else rows, canonical,
                            skip_unresolved=skip_unresolved)
    if owners:
        return owners[0][0], owners

    base = candidate = "proj_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    if all(row["id"] != base for row in rows):
        return base, []

    from ouroboros.workspace_admission import directory_file_id

    rooms = {row["id"]: row for row in rows}
    for generation in count(1):
        if (room := rooms.get(candidate)) is None:
            return candidate, []
        if recheck:
            room = _routing_row(room)
        if room["lifecycle"] == PROJECT_ACTIVE and (wd := room.get("working_dir")):
            folder = directory_file_id(pathlib.Path(canonical))
            if folder and directory_file_id(pathlib.Path(wd)) == folder:
                return candidate, [_folder_claim(room)]
        candidate = f"proj_{hashlib.sha256(f'folder:{base}:{generation}'.encode()).hexdigest()[:12]}"


def project_scope_admission(drive_root: Any, *, project_id: str = "", workspace_root: str = "") -> dict:
    """Select API/derived scope and its basis in ONE read, before drive preparation.

    Path matching uses normcase(realpath). For a derived scope, the ordered
    ownership claims are fenced at the final read, which resolves the folders
    again; activity and presentation fields never participate in that comparison.
    An unclaimed folder whose hash a registered Project already holds by id takes
    the folder's first free derived generation, never that Project's room, shelf
    or deletion fence, unless that room is active on this very directory (#6787).
    """
    if not project_id and not workspace_root:
        return project_admission_basis("", None, frozen=True)
    from ouroboros.project_facts import _normalized_workspace

    derived = not project_id  # its folder census reads every row's routing strictly
    data, present = _strict_admission_snapshot(drive_root, allow_missing=True, identity_only=not derived)
    rows = data["projects"]
    if derived:
        canonical = _normalized_workspace(workspace_root)
        project_id, owners = select_folder_scope(rows, canonical)
        census = {"workspace": canonical, "owners": owners}
    else:
        census = None
    project = None
    if census is None or census["owners"]:  # an unclaimed folder's chosen id is already known to be free
        project = next((_routing_row(row) for row in rows if row["id"] == project_id), None)
    view = {**project_admission_basis(project_id, project, frozen=True), "registry_present": present}
    if census is not None:
        view["workspace_claims"] = census
    return view


@contextmanager
def project_admission_guard(drive_root: Any, view: dict, *, snapshot: Optional[tuple[dict, bool]] = None,
                            admitted: bool = False, bound: bool = False):
    """Final strict read while the caller holds Q continuously through append.

    Opening the committed file is the admission linearization point. Assignment,
    snapshot and deletion census also own Q. A rebind overlapping read→append may
    linearize after admission; a completed prior rebind must match the original
    resource basis. No registry lock, stat shortcut or provisional queue row.
    This removes lock waits, not the O(registry size) read/parse cost under Q,
    nor a derived census's filesystem resolution of each active folder.

    ``admitted``: the host takes back work it accepted on this view (a saved row, a crash retry, a republished
    occurrence, a released hold). An id with no Project then stays so for that work: one registered since
    changes neither its chat nor its folder, and nothing is recaptured (yields ``None``, as then: a retry is stamped
    with no model or helper mode of that room, while a setting read live by id is that room's). A preparation still
    compares it, for it chose both without that room. ``bound``: a binding names this room, so it has to exist; a
    released hold judges the work's own binding itself.
    """
    validate_project_admission(view)
    pid = view["project_id"]
    if snapshot is None:
        data, present = _strict_admission_snapshot(
            drive_root, allow_missing=not view.get("registry_present", True), identity_only=True)
        indexed = {row["id"]: row for row in data["projects"]}
    else:
        # Only a caller continuously holding Q may share this committed read.
        # It is operation-local, never a cache across assignment passes.
        indexed, present = snapshot
        if not present and view.get("registry_present", True):
            raise FileNotFoundError("Project registry is unavailable")
    yield _checked_admission(view, indexed.get(pid), indexed.values(), admitted=admitted, bound=bound)


def _writer_document(drive_root: Any, view: Optional[dict]) -> dict:
    """Under the writer lock, reuse only the revision we checked, before normalizing the target."""
    if view is not None:
        pid = validate_project_admission(view)["project_id"]
        with ExitStack() as hold:
            opened = None

            def pin(source):
                nonlocal opened
                # Prevent inode reuse on POSIX. On Windows an open handle would prevent replacement.
                if os.name != "nt":
                    hold.enter_context(source)
                try:
                    opened = os.fstat(source.fileno())
                except OSError:
                    pass  # no identity: keep the old strict reload
                return source if os.name == "nt" else nullcontext(source)

            raw, present = _registry_snapshot(drive_root, allow_missing=not view.get("registry_present", True),
                                              require_known_absence=True, pin=pin)
            data = validated_registry(raw, identity_only=True, preserve_raw=True)
            rows = data["projects"]
            _checked_admission(view, next((row for row in rows if row["id"] == pid), None), rows)
            # Reset has a separate lock. A displaced predecessor could still publish during the check.
            if present and _still_current(_confirmed_registry_path(drive_root), opened):
                return data
        # Drop the whole first revision before decoding another on volumes without stable identities.
        del raw, data, rows
    return _strict_admission_snapshot(drive_root, allow_missing=True, identity_only=True, preserve_raw=True)[0]


def _still_current(path, opened) -> bool:
    if not (opened and opened.st_ino and stat.S_ISREG(opened.st_mode) and writer_owns(path)):
        return False
    try:
        return file_identity(opened) == file_identity(path.lstat())
    except OSError:
        return False


def _checked_admission(view: dict, current: Optional[dict], rows: Collection[dict], *,
                       admitted: bool = False, bound: bool = False) -> Optional[dict]:
    """Compare a validated basis with its reservation and, for a folder, all reservations in file order."""
    prior = view["project"]
    current = None if current is None else _routing_row(current)
    if current is not None and current["lifecycle"] != PROJECT_ACTIVE:
        gone = "is being" if current["lifecycle"] == PROJECT_DELETING else "was"
        raise ProjectAdmissionError("project_routing_fence", f"The Project no longer accepts new work: it {gone} deleted.",
                                    current["lifecycle"])
    if prior is None and current is None and bound:
        raise ProjectAdmissionError("project_routing_fence_changed", "The registered Project is missing.")
    if prior is None and admitted:
        return None
    keys = ("id", "chat_id", "lifecycle", "routing_incarnation", "created_at")
    if not view.get("frozen"):
        keys += ("routing_generation", "working_dir")
    if prior is None or current is None:
        change = "" if prior is current else "it was not registered then" if prior is None else "it is no longer registered"
    else:
        change = ", ".join(key for key in keys if prior.get(key) != current.get(key))  # the names, never the values
    if change:
        raise ProjectAdmissionError("project_routing_fence_changed",
                                    f"The Project changed since this task was prepared: {change}.")
    if "workspace_claims" in view:
        from ouroboros.project_facts import _normalized_workspace

        claims = view["workspace_claims"]
        # The task folder and every active room folder resolve again under the caller's lock, so a
        # symlink swap before this read cannot admit a second identity for one
        # folder; a swap after admission stays unfenced. The census is whole-registry strict.
        if (_normalized_workspace(claims["workspace"]) != claims["workspace"]
                or select_folder_scope(rows, claims["workspace"], recheck=True) != (view["project_id"], claims["owners"])):
            raise ProjectAdmissionError("project_routing_fence_changed", "Project folder ownership changed during preparation.")
    return current
