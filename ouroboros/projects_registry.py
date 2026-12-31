"""Project registry (data/state/projects.json): id/name/memory/positive chat id, optional folder.
Mind/owner closure is reversible; only owners delete. Tombstones preserve history/data and prevent
rediscovery, never age pruning. A missing registry can return from a certified complete copy."""

from __future__ import annotations

import hashlib
import logging
import time
import uuid
import pathlib
import threading
from contextlib import ExitStack, contextmanager, nullcontext
from typing import AbstractSet, Any, Dict, Iterator, List, Literal, Optional

from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID, project_chat_id
from ouroboros.composer_cognition import (_seed_rows as _seed_cognition_rows, ensure_project_cognition, main_cognition,
                                          new_room_choice, new_room_cognition, project_cognition, project_model_choice,
                                          project_processing_fields)
from ouroboros.contracts.schema_versions import with_schema_version
from ouroboros.project_facts import (
    can_be_workspace_shelf, has_project_name_fallback, keyed_project_name, project_display_name, sanitize_project_id,
)
from ouroboros.project_closure import apply_closed, closed_identity, select_projects
from ouroboros.project_sources import apply_folder, require_durable_folder
from ouroboros.room_membership import HistoryReservations, history_address, history_reservations
from ouroboros.store import StoreBusy, StoreError, StoreMigrating, acquisition_budget, open_store, published_transactions
from ouroboros.store_binding_rows import (
    InvalidBinding, binding_address, binding_chat as _binding_chat, binding_in, capture_lineage,
    checked_binding as _checked, lineage_facts, lineage_in,
)
from ouroboros.store_bindings import project_binding_for_task, project_chat_for_task, project_id_for_task
from ouroboros import project_registry_recovery as recovery, store_bindings, utils
from ouroboros.project_registry_recovery import (
    PROJECT_ACTIVE, PROJECT_DELETING, PROJECT_LIFECYCLES as PROJECT_LIFECYCLES, PROJECT_TOMBSTONED,
    registry_path as _registry_path, routing_row as _routing_row, witness_path as _registry_witness_path,
)
from ouroboros.utils import atomic_write_json, read_json_dict, utc_now_iso, strip_markdown

log = logging.getLogger(__name__)

# Bindings (``store_bindings``) optionally retain source_text, source_projectable, measured source_attachments,
# source_channel, source_text_placeholder and a card answer's typed source_input. origin_absent records an
# explicitly absent opening.
_LOCK = threading.RLock()
_REGISTRY_WAIT_SEC = 4.0  # the registry writer lock's acquisition budget; a bind's store write spends what remains

PROJECT_NAME_MAX = 80


@contextmanager
def _file_write_lock(target_path: pathlib.Path, *, timeout_sec: float = _REGISTRY_WAIT_SEC) -> Iterator[None]:
    """The registry's writer lock (``project_registry_recovery.writer_lock``) for load→modify→atomic-write;
    nested _LOCK serializes threads. A process-local lock alone permits lost updates."""
    utils.assert_test_data_path(target_path)
    with recovery.writer_lock(target_path, timeout_sec):
        if not _LOCK.acquire(timeout=timeout_sec):
            raise TimeoutError("projects_registry: thread lock busy")
        try:
            yield
        finally:
            _LOCK.release()


# Keep the registry facade stable; execution reads have their own strict contract.
from ouroboros.project_admission import (  # noqa: E402, F401
    InvalidRoomRoute, ProjectAdmissionError, _strict_admission_snapshot, by_chats, by_ids, display_registry_snapshot,
    project_admission_basis, project_admission_guard, project_admission_view, require_project_name,
    project_scope_admission, read_mark_rooms, reserved_rooms, routed_reservation, task_project_membership,
    validate_project_admission,
)


def _presentation_row(row: dict) -> dict:
    try:
        row["visible_revision"] = max(0, int(row.get("visible_revision") or 0))
    except (TypeError, ValueError):
        row["visible_revision"] = 0
    row["delete_error"] = str(row.get("delete_error") or "")
    row["pinned"] = row.get("pinned") is True
    return row


def _load(drive_root: Any, *, strict: bool = False, project_id: Optional[str] = None, require_readable: bool = False,
          sidebar: bool = False, prove_absence: bool = False) -> Dict[str, Any]:
    targeted = strict and project_id is not None  # Writers keep raw neighbours. "" selects no row.
    data = (_strict_admission_snapshot(drive_root, allow_missing=True, identity_only=targeted,
                                       preserve_raw=targeted)[0] if strict
            else display_registry_snapshot(drive_root, require_readable=require_readable, sidebar=sidebar,
                                           prove_absence=prove_absence))
    for index, row in enumerate(data["projects"]):
        if not targeted or row["id"] == project_id:
            data["projects"][index] = _presentation_row(_routing_row(row) if targeted else row)
    return data


def _validated_name(value: Any, fallback: str = "") -> str:
    name = str(value or "").strip() or str(fallback or "").strip()
    if len(name) > PROJECT_NAME_MAX:
        raise ValueError(f"project name must be <= {PROJECT_NAME_MAX} characters")
    return name


def _save(drive_root: Any, data: Dict[str, Any], *, cell=None) -> None:
    recovery.save(drive_root, with_schema_version(data, recovery.SCHEMA_VERSION), cell=cell)


# Closed enum of typed origin-absence reasons. ``producer_missing_ref`` is the
# truthful signal for a chat-born event whose producer failed to attach the ref
# (a grep-able producer bug, never a silent default). Upgrade-window note: tasks
# QUEUED before v6.73.0 predate the ingress capture, so their post-upgrade
# promotes legitimately land here until the pre-upgrade queue drains.
# NB: headless tasks are project-SCOPED but never project-BOUND (benchmark
# constraint), so the enum deliberately has no 'headless' member — it stays an
# honest map of reasons that actually have producers.
ORIGIN_ABSENT_REASONS = frozenset({
    "system",
    "mid_task_no_origin",
    "post_hoc_unresolved",
    "producer_missing_ref",
})

_ORIGIN_REF_KEYS = ("chat_id", "client_message_id", "ts", "text_sha256", "row_sha256")


def _validated_origin(origin: Any, resolved_chat: int) -> Dict[str, Any]:
    """Require an ingress ref by value or typed absence, never an identity inferred from text.
    Retain a verified text copy only across rooms; a same-room origin renders natively."""
    if not isinstance(origin, dict) or ("ref" in origin) == ("absent" in origin):
        raise ValueError(
            "bind_task_to_project requires origin={'ref': {...}, 'text': ...} for a "
            "chat-born binding or origin={'absent': <reason>} — exactly one of 'ref'/'absent'"
        )
    if "absent" in origin:
        reason = str(origin.get("absent") or "")
        if reason not in ORIGIN_ABSENT_REASONS:
            raise ValueError(
                f"invalid origin absence reason {reason!r}; expected one of {sorted(ORIGIN_ABSENT_REASONS)}"
            )
        return {"origin_absent": reason}
    ref = origin.get("ref")
    from ouroboros.project_dialogue import _text_sha256, owner_message_ref_is_valid
    if not owner_message_ref_is_valid(ref):
        raise ValueError("origin['ref'] requires a room, client id (possibly empty), non-empty timestamp and SHA-256")
    clean_ref = {key: ref[key] for key in _ORIGIN_REF_KEYS if key in ref}
    try:
        cross_thread = int(clean_ref.get("chat_id") or 0) != int(resolved_chat or 0)
    except (TypeError, ValueError):
        cross_thread = True
    text = origin.get("text")
    if not cross_thread and text is None:
        return {"source_ref": clean_ref}
    if not isinstance(text, str) or not text.strip():
        raise ValueError(
            "origin['text'] (the full original message) is required for a cross-thread "
            "origin — it is the retention-proof copy the Project lens projects"
        )
    if _text_sha256(text) != str(clean_ref.get("text_sha256") or ""):
        raise ValueError("origin['text'] does not match origin['ref']['text_sha256'] (integrity check)")
    return {"source_ref": clean_ref, **({"source_text": text} if cross_thread else {})}


def _origin_media(drive_root: Any, origin: Any) -> Dict[str, Any]:
    """Keep the canonical row's projection decision, media and a card answer's typed facts (``opening_input``: a press
    is never kept as words). A held row can attest visibility across drives."""
    ref = origin.get("ref") if isinstance(origin, dict) else None
    from ouroboros.project_dialogue import opening_input, owner_message_ref_is_valid, resolve_owner_message_source
    if not owner_message_ref_is_valid(ref) or not isinstance(origin.get("text"), str):
        return {}
    from ouroboros.chat_uploads import stored_refs
    from ouroboros.room_membership import binding_origin_allowed
    from ouroboros.store import StoreError
    snapshot = origin.get("snapshot") or {}
    try:
        row = resolve_owner_message_source(drive_root, ref)
    except (OSError, StoreError):
        row = None
    facts = {"source_projectable": snapshot["projectable"]} if type(snapshot.get("projectable")) is bool else {}
    if snapshot.get("attachments"):
        facts.update(source_attachments=stored_refs(snapshot["attachments"]), source_channel=str(snapshot.get("source") or ""))
    if row:
        facts["source_projectable"] = snapshot.get("projectable") is not False and binding_origin_allowed(ref["chat_id"], row)
        if row.get("attachments") and "source_attachments" not in facts:
            facts.update(source_attachments=stored_refs(row["attachments"]), source_channel=str(row.get("source") or ""))
    if snapshot.get("placeholder_text") or (row or {}).get("text_placeholder"):
        facts["source_text_placeholder"] = True
    typed = opening_input(row, drive_root, retained=snapshot.get("input"))
    return {**facts, **({"source_input": typed} if typed else {})}


def bind_task_to_project(
    drive_root: Any,
    task_id: str,
    project_id: str,
    chat_id: Any = None,
    *,
    origin: Dict[str, Any],
    admission_basis: Optional[dict] = None,
    execution_readmission: bool = False,
    reopen_closed: bool | Literal["after_admission"] = True,
    chosen_from: str = "",
) -> Dict[str, Any]:
    """Durably bind an existing task/live card to a project thread.

    A start, move, direct turn, Continue and "Turn into project" share it. Old audit logs keep their files;
    history and live routing resolve the task's project chat from this row of the current store (``store_bindings``).

    ``origin`` is REQUIRED and typed (see ``_validated_origin``). A same-task same-project re-bind that supplies a
    valid ref UPGRADES a ref-less existing row (one-way enrichment); an existing valid ref is never changed.
    The registry writer lock spans the ACTIVE check and the store commit (deletion is linearized by it); the
    store's wait is what remains of that lock's own budget, a shorter inherited one kept (``StoreBusy`` past it).
    ``reopen_closed=False`` requires an open room at the exact chat address. ``"after_admission"`` allows a
    closed room at that address without changing its closure: Continue is only preparing its binding here.
    ``chosen_from``: the name this id was chosen by, which the locked row must still answer to.
    """
    tid = str(task_id or "").strip()
    pid = sanitize_project_id(project_id)
    if not tid:
        raise ValueError("task_id is required")
    if not pid:
        raise ValueError(f"unusable project id: {project_id!r}")
    defer_reopen = reopen_closed == "after_admission"
    reopen_now = bool(reopen_closed) and not defer_reopen
    if reopen_now and admission_basis is None and get_reserved_project(drive_root, pid) is None:
        _validated_origin(origin, int(chat_id) if chat_id is not None else project_chat_id(pid))
        create_project(drive_root, pid)
    store_bindings.prepare(drive_root)  # the schema and a first-touch import, before either lock
    media = _origin_media(drive_root, origin)  # a chat read: never under the registry's cross-process lock
    requested = time.monotonic()
    # Registry lock linearizes binding with destination deletion.
    with _file_write_lock(_registry_path(drive_root)), \
            project_admission_guard(drive_root, admission_basis) if admission_basis is not None else nullcontext():
        registry_data = _load(drive_root, strict=True, project_id=pid)
        project = next((row for row in registry_data["projects"] if row.get("id") == pid), None)
        if not isinstance(project, dict) or project.get("lifecycle") != PROJECT_ACTIVE:
            lifecycle = project.get("lifecycle") if isinstance(project, dict) else "missing"
            raise ValueError(f"project {pid!r} is {lifecycle}; it cannot accept bindings")
        require_project_name(project, chosen_from)
        if not reopen_now and (project.get("chat_id") != chat_id or (not defer_reopen and "closed" in project)):
            raise ValueError("the local Project return address no longer accepts bindings")
        try:
            resolved_chat = int(chat_id if chat_id is not None else project.get("chat_id"))
        except (TypeError, ValueError):
            resolved_chat = project_chat_id(pid)
        origin_fields = _validated_origin(origin, resolved_chat)
        if "source_text" in origin_fields:  # only a cross-thread origin keeps a copy, and so its media
            origin_fields.update(media)
        row = {
            "task_id": tid,
            "project_id": pid,
            "project_chat_id": resolved_chat,
            "bound_at": utc_now_iso(),
            **({"placement_admission": admission_basis} if execution_readmission else {}),
            **origin_fields,
        }
        with acquisition_budget(max(0.0, _REGISTRY_WAIT_SEC - (time.monotonic() - requested))):
            row, outcome, start, end = store_bindings.bind(drive_root, row, origin_fields)
        if reopen_now and outcome == "inserted" and "closed" in project:
            apply_closed(project, None)
            try:
                _save(drive_root, registry_data)
            except OSError:
                if not execution_readmission:
                    raise
                # The placement binding already committed. Leave the closure as the registry records it;
                # rejecting the move here would make a preparing turn miss its already accepted room.
                log.warning("Placement of %s committed; reopening %s failed", tid, pid, exc_info=True)
    if outcome == "inserted":
        touch_project(drive_root, pid)
    if outcome != "unchanged":
        from ouroboros.room_messages import bound

        bound(drive_root, row, start, end)  # its task's rows and origin now show there (never raises)
    return dict(row)


def _map(drive_root: Any, strict: bool) -> Dict[str, Any]:
    """The whole slim map: read now (``strict``: the store's typed error when it cannot answer), else a display's
    (``store_bindings.display``: no wait; the map this process last read while the store cannot answer)."""
    return store_bindings.projection(drive_root) if strict else store_bindings.display(drive_root)


def project_task_bindings(drive_root: Any, *, strict: bool = False) -> Dict[str, Dict[str, Any]]:
    """Copy of the immutable task-to-Project bindings without their retained copies (``_map``). ``strict`` raises
    when the store cannot answer now and on a damaged row; any other reader is a display."""
    bindings = _map(drive_root, strict)
    return {str(task_id): dict(_checked(row) if strict else row)
            for task_id, row in bindings.items() if strict or isinstance(row, dict)}


def all_task_bindings(drive_root: Any, bindings: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    """Map task_id -> project chat_id for ALL post-hoc 'Turn into project' bindings: the explicit roots (cursor
    fingerprints, the census), from the map its caller read (``bindings``) or one bounded read; no registry names."""
    rows = _map(drive_root, False) if bindings is None else bindings
    return {str(tid): cid for tid, row in rows.items() if (cid := binding_address(row)[1])}


def all_task_project_bindings(drive_root: Any, *, strict: bool = False) -> Dict[str, Dict[str, Any]]:
    """Map task_id -> {project_id, chat_id} for ALL post-hoc 'Turn into project'
    bindings. Richer than all_task_bindings (chat-id only): the UI uses project_id
    to turn a bound main-chat card into a pointer that opens the project panel
    (F4), not merely to suppress the stray convert button (P2). Only a positive
    binding places a card: an exact Project id and an exact positive chat, as its
    writer stores them; any other value is no placement, never coerced into one.
    Strict snapshot readers propagate source failures so absence never
    impersonates completeness; a display reader takes the last map its process read."""
    out: Dict[str, Dict[str, Any]] = {}
    try:
        names = {row["id"]: row.get("name") or row["id"] for row in _load(drive_root)["projects"]}
        for tid, row in _map(drive_root, strict).items():
            pid, cid = binding_address(row)
            if cid:
                out[str(tid)] = {"project_id": pid, "chat_id": cid, "project_name": str(names.get(pid) or pid)}
    except Exception:
        if strict:
            raise
        log.debug("all_task_project_bindings failed", exc_info=True)
    return out


_PROCESS_STAMP = uuid.uuid4().hex[:8]  # this process's code shapes the map it answers


def bindings_revision(drive_root: Any) -> str:
    """Key state production by process, bindings (epoch, seq), registry identity and witness presence.
    Reconciliation touches the witness every tick, so ignore its times. Failed or racy reads give "".
    Clients reuse the map by its own digest (``gateway.state_publication.map_revision``)."""
    started = time.time_ns()
    try:
        stamps: List[Any] = [_PROCESS_STAMP, list(store_bindings.revision(drive_root))]
    except Exception:
        log.debug("bindings revision unreadable", exc_info=True)
        return ""
    try:
        info = _registry_path(drive_root).stat()
    except FileNotFoundError:
        stamps.append(None)
    except OSError:
        return ""
    else:
        if max(info.st_mtime_ns, info.st_ctime_ns) >= started - utils._RACY_NS:
            return ""
        stamps.append(utils.file_identity(info))
    stamps.append(_registry_witness_path(drive_root).exists())
    return hashlib.sha256(repr(stamps).encode("utf-8")).hexdigest()[:16]


def origin_key(ref: Any) -> Optional[tuple]:
    """Return (chat_id, client_message_id), or None to skip a missing or malformed ref.
    Only ``_validated_origin`` checks time and text digest, at write time."""
    if not isinstance(ref, dict):
        return None
    message = str(ref.get("client_message_id") or "").strip()
    if not message or ref.get("chat_id") in (None, ""):
        return None
    try:
        return (int(ref["chat_id"]), message)
    except (TypeError, ValueError):
        return None


_ORIGIN_CLAIM_LOCK = threading.RLock()


def origin_claim_lock() -> Any:
    """Serialize mind/button placement from binding read through commit. Naming stays outside.
    A shared origin identifies no work and transfers no room."""
    return _ORIGIN_CLAIM_LOCK


_TASK_LINEAGE: Dict[tuple, Dict[str, Any]] = {}
_TASK_LINEAGE_LIMIT = 50_000  # a memory bound, not a policy: the facts are re-read on the next sight
_ROOM_ANSWERS: Dict[str, tuple] = {}


def _read_lineage(drive_root: Any, task_ids: Any, *, strict: bool = False,
                  local: Optional[dict] = None) -> Optional[Dict[str, Dict[str, Any]]]:
    """One generation by task id. Only complete admitted lineage is shared. A requested record can
    still gain its parent, role and chat. A missing legacy body leaves the typed links readable
    for this observation. None means a failed read. Strict readers propagate contention and migration."""
    try:
        with open_store(drive_root, write=False) as txn:
            captured = capture_lineage(txn, task_ids)
        records = [lineage_facts(record) for record in captured.tuples()]
    except Exception as exc:
        if strict and isinstance(exc, (StoreBusy, StoreMigrating)):
            raise
        log.debug("task lineage read failed", exc_info=True)
        return None
    if len(_TASK_LINEAGE) >= _TASK_LINEAGE_LIMIT:
        _TASK_LINEAGE.clear()
        _ROOM_ANSWERS.clear()
    facts = {}
    for tid, row, admitted in records:
        facts[tid] = row
        if admitted and not row.get("chat_unavailable"):
            _TASK_LINEAGE[(str(drive_root), tid)] = row
        elif local is not None:
            local[tid] = row
    if local is not None:
        local.update((tid, {}) for tid in task_ids if tid not in facts)
    return facts


def _reply_registry_identity(root: Any) -> Optional[tuple]:
    """Files owning a strict reservation read: the primary and the profile witness that admits it."""
    from ouroboros.launch_roots import witness_path

    def identity(path):
        try:
            return utils.file_identity(path.stat())
        except FileNotFoundError:
            return None

    try:
        return identity(_registry_path(root)), identity(witness_path(root))
    except OSError:
        return None  # A stat failure disqualifies a loan, not the strict source read.


def registry_reusable(stamp: Optional[tuple]) -> bool:
    """Without a primary, history can invalidate first use while the stamp stays equal."""
    return stamp is not None and stamp[0] is not None


def registry_profile(stamp: tuple) -> Optional[tuple]:
    """The profile of a known stamp, stable across writes to other rooms."""
    return stamp[1]


class RoomResolver:
    """Walk nearest binding, parents, root, then admitted chat. Zero keeps the caller's address.
    History uses one map for candidates and membership. Only whole-history grouping borrows missing tasks'
    stamps; indexed reads use row links. Displays share proven homes until a move; effects require fresh
    bindings and readable lineage. Strict publication checks Project id; ``prove_absence`` requires a readable
    registry even for unbound Main. ``for_tasks`` prepares a strict subset."""

    __slots__ = ("root", "_bindings", "_answers", "_local", "_projects", "strict", "current", "reserved", "index",
                 "prove_absence", "_reply_homes", "_pending_answers", "_stamps", "_borrow", "complete", "_selected",
                 "reply_projects", "reply_gaps")

    def __init__(self, drive_root: Any, *, strict: bool = False, reserved: dict | HistoryReservations | None = None,
                 current: bool = False, indexed: bool = False, prove_absence: bool = False) -> None:
        self.root, self.strict, self.prove_absence = drive_root, strict, prove_absence
        self.index = history_reservations(drive_root, reserved, strict) if indexed else None
        self.reserved = self.index.by_id if indexed else reserved if strict else None
        self.current = strict or current
        self._borrow = not (self.current or indexed)
        self.complete = True
        self._bindings = self._answers = None  # even a prepared history lens reads bindings only at the first question
        self._reply_homes = self.index.by_chat if indexed else None
        self._selected, self.reply_projects, self.reply_gaps = None, {}, set()
        self._stamps: Dict[str, tuple] = {}
        self._pending_answers: Optional[Dict[str, int | tuple]] = None
        self._local: dict = {}
        self._projects: Optional[AbstractSet[int]] = self._reply_homes.keys() if indexed else (
            None if self.reserved is None else frozenset(row["chat_id"] for row in self.reserved.values()) - {0})

    @classmethod
    def for_tasks(cls, root, task_ids, *, reserved=None, read_reserved=None, history_chats=None):
        """Before Q, snapshot tasks, hints and ancestors. Walks reject unprepared keys and do no I/O.
        After SQLite, read reservations as needed or borrow verified ones (history also supplies chats).
        Unread ``home_reservations`` is None, never proof of a free chat."""
        store_bindings.require_independent_read()
        wanted = {str(tid or "").strip() for tid in task_ids} - {""}
        facts, rows = {}, {}
        if wanted:
            legacy = store_bindings.legacy_present(root)
            with published_transactions(), open_store(root, write=False) as txn:
                facts = lineage_in(txn, wanted)
                selected = store_bindings.display_rows_in(txn, {tid.strip() for tid in facts} - {""}, legacy=legacy)
            rows = selected.slim(isolate_errors=True)
        needed = True
        if reserved is None and read_reserved is not None:
            reserved = read_reserved(root)
        elif reserved is None:
            needed = any(binding_address(row)[1] for row in rows.values()) or any(
                (row.get("chat_id") or 0) > 0 for tid, row in facts.items() if tid.strip() not in rows)
            reserved = {p["id"]: p for p in reserved_rooms(root)} if needed else {}
        rooms = cls.from_selection(root, lineage=facts, bindings=rows, reserved=reserved, history_chats=history_chats)
        if not needed:
            rooms.reserved = rooms._reply_homes = None
        return rooms

    @classmethod
    def from_selection(cls, root, *, lineage, bindings, reserved, history_chats=None):
        """Borrow lineage_in (including misses), normalized bindings (omit only unbound keys) and
        reservations by Project id, unchanged during the walk. Supply missing ids to both launch
        lookups without changing the caller's map. Read lineage and bindings in one transaction,
        except history may lend earlier pinned bindings and checked chats without launch checks."""
        if lineage is None or bindings is None or reserved is None:
            raise TypeError("Task rooms need lineage, bindings and reservations")
        rooms = cls(root, strict=True)
        rooms._answers, rooms._local, rooms._selected, rooms.reserved = {}, lineage, bindings, reserved
        if history_chats is not None:
            rooms._projects = history_chats
            return rooms
        rooms._reply_homes = {}
        for pid, project in reserved.items():
            if "id" not in project:
                if rooms.reserved is reserved:
                    rooms.reserved = dict(reserved)
                project = {"id": pid, **project}
                rooms.reserved[pid] = project
            rooms._reply_homes[project["chat_id"]] = project
        rooms._projects = rooms._reply_homes.keys()
        return rooms

    def _key(self, task_id, *, binding=False):
        raw = str(task_id or "")
        tid = raw.strip()
        # A stored link prepares its exact task row and its normalized binding key.
        if tid and self._selected is not None and tid not in self._local and not (binding and raw in self._local):
            raise KeyError(tid)
        return tid

    @classmethod
    def read_source_reply(cls, root, visibility, read):
        """Lend only validated reservations. Check the loan after the pure read: creation and
        deletion can change homes even without a binding change. Never lend a resolver or failure."""
        if visibility is not None:
            key = ("source_reply_reservations", str(root))
            stamp, index = visibility.get(key) or (_reply_registry_identity(root), None)
            if stamp is not None:
                rooms = cls(root, strict=True, indexed=True, reserved=index)
                reply = read(rooms, rooms._projects)
                if stamp == _reply_registry_identity(root):
                    if index is None and registry_reusable(stamp):
                        visibility[key] = stamp, rooms.index
                    return reply
                visibility.pop(key, None)
        rooms = cls(root, strict=True, indexed=True)
        return read(rooms, rooms._projects)

    def home_reservations(self, chat_id: int) -> Optional[list]:
        """Candidates for a strict home lookup, or None when none are held: a live reader may read the
        registry now, a prepared walk may not (``routed_reservation`` refuses)."""
        if self._reply_homes is None:
            return None if self.reserved is None else list(self.reserved.values())
        row = self.index.room(chat_id) if self.index is not None else self._reply_homes.get(chat_id)
        return [row] if row is not None else []

    @property
    def bindings(self) -> Dict[str, Any]:
        """One revision from the first lookup. History reports a fallback as incomplete."""
        if self._selected is not None:
            raise RuntimeError("A task selection has no whole bindings map")
        if self._bindings is None:
            self._bindings, self.complete = (_map(self.root, True), True) if self.current else store_bindings.display_read(self.root)
            # An indexed answer also depends on this read's reservations. Never lend it to a live frame or vice versa.
            key, shared = str(pathlib.Path(self.root)), self._borrow and self.complete
            cached = _ROOM_ANSWERS.get(key) if shared else None
            if cached is None or cached[0] is not self._bindings:
                cached = (self._bindings, {})
                if shared:
                    _ROOM_ANSWERS[key] = cached
            self._answers = cached[1]
        return self._bindings

    @property
    def answers(self) -> Dict[str, int | tuple]:
        if self._answers is None:
            self.bindings  # the map first: the answers are keyed by it
        return self._answers

    @contextmanager
    def defer_answers(self) -> Iterator[None]:
        """Reuse warm answers; nested reads join the enclosing read's pending answers until it succeeds."""
        if self._pending_answers is not None:
            yield
            return
        self._pending_answers = pending = {}
        try:
            yield
        finally:
            self._pending_answers = None
        # Publish to the captured revision's dict without replacing another reader's accepted answer.
        for tid, answer in pending.items():
            self._accept(tid, answer, deferred=True)

    def _accept(self, tid: str, answer: int | tuple, *, deferred: bool = False) -> None:
        # Later rows in this observation need the stamp even if the process cache is full.
        if isinstance(answer, tuple):
            self._stamps[tid] = answer
        if len(self._answers) < _TASK_LINEAGE_LIMIT or tid in self._answers:
            if deferred:
                self._answers.setdefault(tid, answer)
            else:
                self._answers[tid] = answer

    def _remembered(self, task_id: str) -> Optional[dict]:
        return self._local.get(task_id, _TASK_LINEAGE.get((str(self.root), task_id)))

    def _facts(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Cached or read facts; ``{}`` for a known miss; ``None`` when unavailable now."""
        if self._selected is not None:
            return self._local[task_id]
        facts = self._remembered(task_id)
        if facts is not None:
            return facts
        read = _read_lineage(self.root, [task_id], strict=self.current, local=self._local)
        if read is not None:
            return read.get(task_id) or {}
        if self.strict:
            raise ValueError("project_source_unknown")
        if self.current:
            raise StoreError("task lineage cannot be read now")
        self.complete = False
        return None

    def lineage(self, task_id: Any) -> Dict[str, Any]:
        """The task's facts, {} when unknown or unavailable now."""
        tid = self._key(task_id)
        return (self._facts(tid) if tid else None) or {}

    def explicitly_bound(self, task_id):
        """Even a broken row blocks an inference of absence from a display stamp."""
        return self._key(task_id, binding=True) in (self.bindings if self._selected is None else self._selected)

    def recorded_binding(self, task_id: str) -> Optional[dict]:
        """The explicit binding at this id, before the registry supplies its current chat."""
        rows = self.bindings if self._selected is None else self._selected
        key = self._key(task_id, binding=True)
        if self.index is not None:
            return binding_in(rows, key, strict=self.current, indexed=True)
        return project_binding_for_task(self.root, key, strict=self.current, bindings_snapshot=rows)

    def binding_chat(self, task_id: str) -> int:
        """Explicit binding at this id, without ancestry, under this resolver's snapshot and rules."""
        if self.index is not None and not self.strict:
            # Indexed history finds descendants by exact stored links. A broader match here could hide a row
            # from its original chat without making it a candidate in the Project (history_paging, chat_chain).
            return history_address(self.bindings.get(task_id), self.reserved, direct_only=self.index.direct_only)
        row = self.recorded_binding(task_id)
        chat = _binding_chat(row, self.current)
        if self.strict and row:
            project = (get_reserved_project(self.root, row["project_id"], strict=True) if self.reserved is None
                       else self.reserved.get(row["project_id"]))
            if self._reply_homes is not None and project is not None:
                project = routed_reservation(self.root, project["chat_id"], rows=[project])
            registered = store_bindings.room_address(project.get("chat_id") if project else None)
            if not registered:
                raise (InvalidRoomRoute if self._selected is not None else ValueError)("project_source_unknown")
            return registered
        return chat

    def opening_chat(self, binding: Dict[str, Any]) -> int:
        """Check a founding reference's room in the captured registry using the read-side lens, not task placement."""
        if not (chat := history_address(_checked(binding), self.reserved or {}, opening=True)):
            raise ValueError("project_source_unknown")
        return chat

    def __call__(self, task_id: Any, parent_task_id: Any = "", root_task_id: Any = "", *,
                 history: bool = True, admitted: bool = True) -> int:
        tid, parent, root = map(self._key, (task_id, parent_task_id, root_task_id))
        if not tid:
            return 0
        answers, pending = self.answers, self._pending_answers
        answer = pending.get(tid) if pending is not None else None
        if answer is None:
            answer = self._stamps.get(tid, answers.get(tid))
        # A saved row can supply links missing from the task even after a bare
        # row warmed its answer. Only a missing task can borrow another row's links.
        if isinstance(answer, int) and not (parent or root):
            return answer
        hint = None
        if (history and self._borrow and (answer or parent or root) and tid not in self.bindings
                and self._facts(tid) == {}):
            hint = (parent, root) if parent or root else answer
            parent, root = hint

        stable = not (parent or root) or hint is not None
        chain: set[str] = set()
        cur, chat = tid, 0
        while cur and cur not in chain:
            chain.add(cur)
            if chat := self.binding_chat(cur):
                break
            if not parent:
                facts = self._facts(cur)
                # A hint saves only the stamp. A later read walks even a missing middle link again.
                if facts is None or facts.get("chat_unavailable") or (
                        self._selected is None and cur in self._local and hint is None):
                    stable = False
                parent = (facts or {}).get("parent_task_id", "")
            cur, parent = parent, ""
        if not chat:
            own = self._facts(tid) or {}
            root = root or own.get("root_task_id", "")
            chat = self.binding_chat(root) if root and root not in chain else 0
            if not chat and own.get("chat_unavailable"):
                if self.strict:
                    raise InvalidBinding("project_source_unknown")
                if self.current:
                    raise StoreError("task chat cannot be read now")
                self.complete = False
                return 0
            address = own.get("chat_id") if admitted else None
            if not chat and address is not None and address > 0:
                if self._projects is None:
                    try:
                        self._projects = (reserved_project_chat_ids(self.root, strict=True) if self.strict
                                          else project_thread_chat_ids(self.root))
                    except (OSError, ValueError, StoreError):
                        # Honour a legacy reservation of 1 when readable. Unbound Main can repair a lost registry.
                        if address == WEB_UI_CHAT_ID and not self.prove_absence:
                            return 0
                        raise
                return address if address in self._projects else 0
        if chat and stable:
            if pending is None:
                self._accept(tid, hint or chat)
            elif hint or len(answers) < _TASK_LINEAGE_LIMIT:
                pending[tid] = hint or chat
        return chat

    def warm(self, task_ids: Any) -> bool:
        """Read one generation per transaction so a page can walk dozens of tasks without a read per id.
        Fetch every unseen task, then the parents and roots of those just read. From a remembered task
        follow its parent only while neither is bound. The walk asks a remembered task's root only for
        its binding. Return False on a failed read. A prepared selection needs only a key check."""
        if self._selected is not None:
            for task_id in task_ids:
                self._key(task_id)
            return True
        wanted, seen = {str(tid) for tid in task_ids if tid}, set()
        while wanted:
            seen |= wanted
            unseen = {tid for tid in wanted if self._remembered(tid) is None}
            read = _read_lineage(self.root, unseen, strict=self.current, local=self._local) if unseen else {}
            if read is None:
                return False
            fresh = {row[key] for row in read.values() for key in ("parent_task_id", "root_task_id") if row[key]}
            walked = {row["parent_task_id"] for tid in wanted - unseen if not self._ends_walk(tid)
                      and (row := self._remembered(tid)) and row["parent_task_id"]}
            wanted = (fresh | {tid for tid in walked if not self._ends_walk(tid)}) - seen
        return True

    def _ends_walk(self, task_id: str) -> bool:
        """The rule's walk ends at a task bound to a Project; a binding that cannot be read ends nothing here."""
        try:
            return bool(self.binding_chat(task_id))
        except Exception:
            return False


def project_chat_for_task_tree(
    drive_root: Any, task_id: Any, parent_task_id: Any = "", root_task_id: Any = "", *, strict: bool = False
) -> int:
    """Live addressing returns 0 to keep the caller's address on absence or read failure.
    Strict effects propagate the store's typed error on failure."""
    if strict:
        return RoomResolver(drive_root, current=True)(task_id, parent_task_id, root_task_id)
    try:
        return RoomResolver(drive_root)(task_id, parent_task_id, root_task_id, history=False)
    except Exception:
        log.debug("project_chat_for_task_tree failed", exc_info=True)
        return 0


def _registry_projects_snapshot(drive_root: Any, *, strict: bool = False, require_readable: bool = False,
                                sidebar: bool = False,
                                prove_absence: bool = False) -> tuple[List[Dict[str, Any]], bool]:
    with _LOCK:
        snapshot = _load(drive_root, strict=strict, require_readable=require_readable, sidebar=sidebar,
                         prove_absence=prove_absence)
    projects = snapshot["projects"]
    projects.sort(key=lambda p: str(p.get("last_active_at") or p.get("updated_at") or p.get("created_at") or ""),
                  reverse=True)
    return projects, snapshot["sidebar_complete"] if sidebar else False


def list_reserved_projects(drive_root: Any, *, strict: bool = False,
                           require_readable: bool = False) -> List[Dict[str, Any]]:
    """Raw reservations (including frozen importer revisions); ``require_readable`` refuses unproved emptiness."""
    return _registry_projects_snapshot(drive_root, strict=strict, require_readable=require_readable)[0]


def list_projects(drive_root: Any, *, strict: bool = False, closed: Optional[bool] = None,
                  oldest_first: bool = False, dialogue_facts: bool = True) -> List[Dict[str, Any]]:
    """Active, routable Projects; ``dialogue_facts=False`` uses only registry fields and activity for ordering."""
    projects = [project for project in list_reserved_projects(drive_root, strict=strict)
                if project.get("lifecycle") == PROJECT_ACTIVE]
    if dialogue_facts and projects:
        from ouroboros import dialogue_store as ds

        facts = {room["chat_id"]: room for room in ds.rooms(drive_root)}
        projects = [_with_dialogue_facts(project, facts.get(project["chat_id"])) for project in projects]
    return select_projects(projects, closed=closed, oldest_first=oldest_first)


def list_sidebar_projects(drive_root: Any, *, require_readable: bool = False, with_coverage: bool = False,
                          prove_absence: bool = False) -> List[Dict[str, Any]] | tuple[List[Dict[str, Any]], bool]:
    """Active and quiescing rooms; optionally pair rows with completeness. Strict about unproved emptiness on request.
    ``prove_absence``: the completeness a client may erase by, where a missing registry counts only on first use."""
    snapshot = _registry_projects_snapshot(drive_root, require_readable=require_readable, sidebar=True,
                                           prove_absence=prove_absence)
    return snapshot if with_coverage else snapshot[0]


def reserved_project_chat_ids(drive_root: Any, *, strict: bool = False) -> set:
    """All Project reservations, even tombstones. Only membership distinguishes these chats
    from external ones whose numbers overlap. It determines UI history and fan-out, routing
    and a Project task's own thread in context. Unified memory still sees every thread.
    An unreadable registry raises for strict readers and yields an empty set for display.
    """
    if not strict:
        return readable_rooms(drive_root) or set()
    return {project["chat_id"] for project in reserved_rooms(drive_root)}


_UNREADABLE_SAID: set = set()  # the causes of an unknown room set this process has logged
_UNREADABLE_LOCK = threading.Lock()


def warn_unreadable_rooms(error: Exception) -> None:
    """Name the cause once per process, using the failure the reader already saw."""
    said = f"{type(error).__name__}: {error}"
    with _UNREADABLE_LOCK:
        if said in _UNREADABLE_SAID:
            return
        _UNREADABLE_SAID.add(said)
    log.warning("The Project registry vouches for no room; Main's saved history is withheld while it lasts: %s", said)


def readable_rooms(drive_root: Any) -> Optional[set]:
    """Keep every readable room. An unreadable registry or one with only bad rows yields None.
    As in ``room_archive.registry_reservations``, a missing file proves emptiness only on first
    use, without surviving bindings or other evidence."""
    try:
        snapshot = display_registry_snapshot(drive_root, require_readable=True, require_known_absence=True)
        return {project["chat_id"] for project in snapshot["projects"]}
    except Exception as error:
        warn_unreadable_rooms(error)
        log.debug("readable_rooms failed", exc_info=True)
        return None


_THREAD_LENS_CACHE: Dict[str, tuple] = {}


def _project_thread_lens(drive_root: Any, *, prove_absence: bool = True) -> tuple[frozenset, dict, dict]:
    """Share membership, labels and each room's reserving row at one file identity, without sorting rooms.

    Display's lenient row handling remains; read failures are never memoized.
    The private maps stay inside this owner, not execution authority.
    """
    path = _registry_path(drive_root)
    try:
        stamp = utils.file_identity(path.stat())
    except FileNotFoundError:
        if prove_absence and not recovery.could_be_first_registry(drive_root):
            raise
        return frozenset(), {}, {}
    key = str(path)
    cached = _THREAD_LENS_CACHE.get(key)
    if cached is not None and cached[0] == stamp:
        return cached[1], cached[2], cached[3]
    names, rows = {}, {}
    for row in display_registry_snapshot(drive_root)["projects"]:
        chat = row["chat_id"]
        names[chat] = None if chat in names else str(row.get("name") or row["id"])
        rows[chat] = None if chat in rows else row
    ids = frozenset(names)
    if utils.file_identity(path.stat()) == stamp:
        _THREAD_LENS_CACHE[key] = (stamp, ids, names, rows)
    return ids, names, rows


def project_thread_chat_ids(drive_root: Any) -> frozenset:
    """Per-frame membership for the live bus; unavailable reads keep its lenient contract."""
    try:
        return _project_thread_lens(drive_root, prove_absence=False)[0]
    except Exception:
        log.debug("Project thread lens failed", exc_info=True)
        return frozenset()


def project_thread_name(drive_root: Any, chat_id: Any) -> Optional[str]:
    """Receipt label, None for a non-Project; unreadable/ambiguous sources raise."""
    ids, names, _rows = _project_thread_lens(drive_root)
    name = names.get(chat_id)
    if chat_id in ids and name is None:
        raise ValueError("Project chat reservation is ambiguous")
    return name


def project_of_room(drive_root: Any, chat_id: Any) -> Optional[Dict[str, Any]]:
    """A copy of the registry row reserving this room (any lifecycle) at the registry's current identity; ``None`` for
    a room no single Project reserves. Unreadable sources raise. One parse serves every row of a read."""
    row = _project_thread_lens(drive_root)[2].get(chat_id)
    return dict(row) if row else None


def stamp_project_thread(drive_root: Any, payload: Dict[str, Any]) -> None:
    """Set ``project_thread=True`` iff the payload's FINAL chat_id is a reserved
    Project thread. Called by the live broadcast choke (``supervisor.message_bus``)
    AFTER the envelope literal is built (constant-key assignment — the WS
    envelope-parity scanner forbids ``**`` widening inside the literal), so
    Main's fan-out can reject a not-yet-learned Project frame. Registry
    MEMBERSHIP, never a numeric range: external transport ids (Telegram) are
    not members and stay unstamped.
    """
    try:
        chat_id = int(payload.get("chat_id") or 0)
        if drive_root is not None and chat_id in project_thread_chat_ids(drive_root):
            payload["project_thread"] = True
    except Exception:
        log.debug("Project thread lens failed", exc_info=True)


def get_project(drive_root: Any, project_id: str, *, strict: bool = False,
                dialogue_facts: bool = True) -> Optional[Dict[str, Any]]:
    """Read an active Project, optionally without its dialogue activity and visible revision."""
    project = get_reserved_project(drive_root, project_id, strict=strict)
    if not project or project.get("lifecycle") != PROJECT_ACTIVE:
        return None
    from ouroboros import dialogue_store as ds

    return _with_dialogue_facts(project, ds.room(drive_root, project["chat_id"])) if dialogue_facts else project


def get_reserved_project(drive_root: Any, project_id: str, *, strict: bool = False) -> Optional[Dict[str, Any]]:
    """Lookup irrespective of lifecycle (history/recovery only)."""
    pid = sanitize_project_id(project_id)
    if not pid:
        return None
    if strict:
        row = by_ids(drive_root, (pid,)).get(pid)
        return _presentation_row(row) if row is not None else None
    return next((dict(project) for project in list_reserved_projects(drive_root) if project.get("id") == pid), None)


def _bounded_presentation_name(value: Any, *, fallback: str = "") -> str:
    name = " ".join(str(value or "").split()) or str(fallback or "")
    return name if len(name) <= PROJECT_NAME_MAX else name[: PROJECT_NAME_MAX - 1].rstrip() + "…"


def task_presentation_name(*sources: Any, fallback: str = "Task") -> str:
    """Plain work title from structured task/result rows, without storage reads (``fallback`` when none names it).

    A title or coined name is shown whole; a bare request shows its first line, the
    one derivation admission gives every run (``project_naming.admission_names``)."""
    from ouroboros.project_naming import clean_model_title

    sources = [row for row in sources if isinstance(row, dict)]
    for field in ("title", "suggested_name", "objective", "description"):
        for source in sources:
            # Strip markdown while the lines remain: the first line is the request's name.
            text = strip_markdown(str(source.get(field) or ""))
            name = (_bounded_presentation_name(text) if field in ("title", "suggested_name")
                    else clean_model_title(text, max_len=PROJECT_NAME_MAX))
            if name:
                return name
    return fallback


def task_presentation_snapshot(drive_root: Any, task_id: str, *, task: Any = None,
                               result: Any = None, project_id: str = "", strict: bool = False,
                               fallback: str = "Task") -> Dict[str, Any]:
    """``fallback``: a nameless work's name outside a Project ("" leaves it unnamed, its label empty)."""
    tid = str(task_id or "").strip()
    sources = [row for row in (task, result) if isinstance(row, dict)]
    if tid and not strict:
        try:
            from ouroboros.task_status import load_effective_task_result
            stored = load_effective_task_result(
                pathlib.Path(drive_root), tid, materialize_artifacts=False)
            if isinstance(stored, dict):
                sources.append(stored)
        except Exception:
            log.debug("task presentation result lookup failed for %s", tid, exc_info=True)
        from ouroboros.queue_observation import load_queue_document

        snapshot = load_queue_document(drive_root)  # shared task values expanded, parsed once per publication
        for row in [*(snapshot.get("running") or ()), *(snapshot.get("pending") or ())]:
            queued = row.get("task") if isinstance(row, dict) else None
            if isinstance(queued, dict) and str(queued.get("id") or row.get("id") or "") == tid:
                sources.append(queued)
                break
    source_ids = (str(source.get("project_id") or "").strip() for source in sources)
    pid = str(project_id or "").strip() or next(filter(None, source_ids), "")
    if not pid and tid:
        pid = project_id_for_task(drive_root, tid, strict=strict)
    pname = ""
    registered = False
    if pid:
        # One read supplies the name and routability. Workspace-only scopes and
        # historical reservations (deleting or deleted) have no room to open.
        project = get_reserved_project(drive_root, pid, strict=strict) or {}
        registered = str(project.get("lifecycle") or "") == PROJECT_ACTIVE
        pname = _bounded_presentation_name(project_display_name(project.get("name"), pid), fallback="Project")
    # Nameless work of a Project is called by its Project: never a bare "Project › Task".
    task_name = task_presentation_name(*sources, fallback=pname or fallback)
    # One name, said once: a task whose own name IS the project name renders
    # "Launch › Launch", which reads as two different things. Exact equality
    # only — a prefix rule would fold "Art" into "Arthur".
    label = f"{pname} › {task_name}" if pname and task_name != pname else task_name
    return {"project_id": pid, "project_name": pname, "task_id": tid,
            "project_routable": registered, "task_name": task_name,
            "target_label": label}


# A Project root's final answer rides Main's completion row so Main can show it as
# an ordinary Ouroboros message (DESIGN "Project completion mirror"). Above this
# size the row stays a pointer: nothing is ever cut host-side (BIBLE P1).
MIRRORED_ANSWER_MAX_CHARS = 32000
_TERMINAL_MIRROR_PHASES = frozenset({"done", "warn", "error", "cancelled"})


def mirrored_answer(result: Any, phase: str) -> Dict[str, str]:
    """The typed key Main's completion row carries, or nothing.

    Present only for a MODEL-AUTHORED final answer of a settled task: host
    salvage, internal quiet results and host notices are not published answers; a row sent while the
    task still reads ``working`` is frozen by the outbox and must stay a pointer.
    """
    from ouroboros.task_finalization import TERMINAL_ORIGIN_MODEL_FINAL, schedule_report_run

    row = result if isinstance(result, dict) else {}
    answer = row["result"].strip() if isinstance(row.get("result"), str) else ""
    if (schedule_report_run(row)
            or str(row.get("terminal_origin") or "") != TERMINAL_ORIGIN_MODEL_FINAL
            or row.get("wake_silent") is True
            or str(phase or "") not in _TERMINAL_MIRROR_PHASES
            or not answer or len(answer) > MIRRORED_ANSWER_MAX_CHARS):
        return {}
    return {"completion_answer": answer}


def create_project(
    drive_root: Any, project_id: str, *, name: str = "", working_dir: str = "", origin: str = "owner",
    admission_basis: Optional[dict] = None, chosen_from: str = "",
    initial_choice: Optional[dict] = None, settings: Optional[dict] = None,
    provenance: str = "", clone_url: str = "", trusted_at: str = "",
) -> Dict[str, Any]:
    """Register a room with deterministic chat id. A replay returns the unchanged row (transient created=False).
    Only creation records source facts, checks TemporaryCopyRefused and seeds a model (initial_choice when
    authorized) with Main's tier. An unreadable settings document refuses creation (SettingsDocumentUnknown);
    pass the caller's single strict read if it preceded a clone or paid naming. A by-name start or move can
    key an overlong title while keeping a readable label."""
    pid = sanitize_project_id(project_id)
    if not pid:
        raise ValueError(f"unusable project id: {project_id!r}")
    from ouroboros import config
    from ouroboros.settings_integrity import SettingsDocumentUnknown
    keyed = len(chosen_from) > PROJECT_NAME_MAX
    if keyed:
        name = _bounded_presentation_name(chosen_from)
    fallback = keyed or not str(name or "").strip()
    unknown = None
    try:  # one read, before the registry lock: Main's cognition and the room's first model
        settings = config.load_settings(strict=True) if settings is None else settings
    except SettingsDocumentUnknown as exc:
        unknown = exc
    else:
        cognition, choice = main_cognition(settings), new_room_choice(settings, initial_choice)
        ensure_project_cognition(drive_root, baseline=cognition)
    path = _registry_path(drive_root)
    with _file_write_lock(path), ExitStack() as admission:
        if not path.exists():
            if admission_basis is not None:
                basis = validate_project_admission(admission_basis)
                if (basis.get("registry_present", True) or basis["project"] is not None
                        or basis.get("workspace_claims", {}).get("owners")):
                    raise FileNotFoundError(str(path))
            require_durable_folder(working_dir, drive_root=drive_root)
            _validated_name(name, pid)
            recovery.require_primary(drive_root, path)
        if admission_basis is not None:
            admission.enter_context(project_admission_guard(drive_root, admission_basis))
        data = _load(drive_root, strict=True, project_id=pid)
        for existing in data["projects"]:
            if existing.get("id") == pid:
                if (lifecycle := existing.get("lifecycle")) != PROJECT_ACTIVE:
                    raise ProjectAdmissionError("project_routing_fence", f"project id {pid!r} is permanently reserved "
                                                f"by a {lifecycle} project", lifecycle)
                require_project_name(existing, chosen_from)
                return {**existing, "created": False}
        if unknown is not None:
            raise unknown
        require_durable_folder(working_dir, drive_root=drive_root)  # a new row only, before _save
        chat_id = project_chat_id(pid)
        if any(_routing_row(row, identity_only=True)["chat_id"] == chat_id for row in data["projects"]):
            raise ValueError(f"Project {pid!r} cannot use chat {chat_id}: already reserved")
        entry = {
            "id": pid, "name": _validated_name(name, pid),
            "name_is_fallback": fallback, "chat_id": chat_id,
            **({"name_key": keyed_project_name(chosen_from, name or pid)} if chosen_from and fallback else {}),
            "working_dir": str(working_dir or "").strip(),
            "cognition": new_room_cognition(cognition), **choice,
            "origin": str(origin or "owner"),
            "created_at": utc_now_iso(),
            "last_active_at": utc_now_iso(),
            "lifecycle": PROJECT_ACTIVE,
            "routing_generation": 0,
            "routing_incarnation": uuid.uuid4().hex,
            "visible_revision": 0,
            "pinned": False,
            "delete_error": "",
        }
        if provenance or clone_url or trusted_at:
            entry.update(provenance=provenance, clone_url=clone_url, trusted_at=trusted_at)
        data["projects"].append(entry)
        _save(drive_root, data)
        log.info("Project registered: %s (chat_id=%s)", pid, entry["chat_id"])
        return {**entry, "created": True}


def update_project(
    drive_root: Any, project_id: str, *, only_if_empty: tuple = (), admission_basis: Optional[dict] = None,
    return_changed: bool = False, lock_wait_sec: float = 4.0, expected_closure: tuple | None = None,
    chosen_from: str = "", recovered_result_at: str = "", expected_result_id: str | None = None, **updates: Any,
) -> Optional[Dict[str, Any] | tuple[Dict[str, Any], bool]]:
    """Update metadata, including ``closed={at, by, note}`` or None to reopen. Attach facts
    (provenance, clone_url, trusted_at) describe the original choice, not the live repository.
    Wait up to ``lock_wait_sec``. Under the writer lock ``only_if_empty`` counts ``no_folder`` as
    a choice. ``apply_folder`` rejects temporary copies and implicit overrides of ``no_folder``.
    ``return_changed`` also reports whether we wrote. The router repairs only the empty or child
    pointer it saw. A finishing root compares (ts, id) with the previous root under the same lock.
    """
    pid = sanitize_project_id(project_id)
    if not pid:
        return None
    allowed = {"name", "pinned", "closed", "working_dir", "no_folder", "last_active_at", "provenance",
               "clone_url", "trusted_at", "thread_activity_seen", "last_task_result_id"}
    with _file_write_lock(_registry_path(drive_root), timeout_sec=lock_wait_sec):
        if admission_basis is not None:
            with project_admission_guard(drive_root, admission_basis):
                pass  # the writer lock keeps this comparison valid through _save
        data = _load(drive_root, strict=True, project_id=pid)
        for index, entry in enumerate(data["projects"]):
            if entry.get("id") != pid or entry.get("lifecycle") != PROJECT_ACTIVE:
                continue
            require_project_name(entry, chosen_from)
            original = dict(entry)
            previous, new = entry.get("last_task_result_id") or "", updates.get("last_task_result_id")
            if ((expected_closure is not None and closed_identity(entry) != expected_closure)
                    or (expected_result_id is not None and previous != expected_result_id)):
                return (original, False) if return_changed else original
            if previous and new and previous != new:
                from ouroboros.task_status import SETTLED_STATUSES
                with open_store(drive_root, write=False, wait_sec=0) as txn:
                    held = txn.row(previous, "ts", "project_id", "status", "parent_task_id", "delegation_role")
                    stamp = recovered_result_at or txn.row(new, "ts") or ""
                    if ((held and held[2] not in SETTLED_STATUSES and expected_result_id is None)
                            or (not held and txn.get_row("pending_drives", previous) is not None)):
                        raise RuntimeError("Project result still in flight")
                if (held and held[1] == pid and held[2] in SETTLED_STATUSES and not held[3] and held[4] != "subagent"
                        and (held[0] or "", previous) > (stamp, new)):
                    return (original, False) if return_changed else original
            if recovered_result_at and str(entry.get("last_active_at") or "") >= recovered_result_at:
                updates.pop("last_active_at", None)
            for key, value in updates.items():
                if key not in allowed or key in only_if_empty and (
                        str(entry.get(key) or "").strip() or key == "working_dir" and "no_folder" in entry):
                    continue
                if key == "name":
                    value = _validated_name(value, str(entry.get("id") or ""))
                    entry.pop("name_key", None)
                    entry["name_is_fallback"] = not bool(str(updates[key] or "").strip())
                if key == "pinned" and type(value) is not bool:
                    raise ValueError("pinned must be a boolean")
                if key in ("working_dir", "no_folder"):  # before _save: a refusal writes nothing
                    apply_folder(entry, key, value, chosen="no_folder" in updates, drive_root=drive_root)
                elif key == "closed":
                    apply_closed(entry, value)
                else:
                    entry[key] = value
            if entry != original:
                field = next(iter(updates)) if len(updates) == 1 else None
                if field in ("last_active_at", "pinned"):
                    _save(drive_root, data, cell=(index, field))
                else:
                    _save(drive_root, data)
            return (dict(entry), entry != original) if return_changed else dict(entry)
    return None


def begin_project_deletion(drive_root: Any, project_id: str) -> Optional[Dict[str, Any]]:
    """Close admission/routing before the supervisor cancels the live subtree."""
    pid = sanitize_project_id(project_id)
    if not pid:
        return None
    with _file_write_lock(_registry_path(drive_root)):
        data = _load(drive_root, strict=True, project_id=pid)
        for entry in data["projects"]:
            if entry.get("id") != pid:
                continue
            if entry.get("lifecycle") in {PROJECT_DELETING, PROJECT_TOMBSTONED}:
                return dict(entry)
            entry["lifecycle"] = PROJECT_DELETING
            entry["routing_generation"] = int(entry.get("routing_generation") or 0) + 1
            entry["admission_closed_at"] = utc_now_iso()
            entry["deleting_at"] = entry["admission_closed_at"]
            entry["delete_error"] = ""
            _save(drive_root, data)
            return dict(entry)
    return None


def fail_project_deletion(
    drive_root: Any, project_id: str, error: str
) -> Optional[Dict[str, Any]]:
    """Keep a fenced Project recoverably deleting while quiescence is pending."""
    pid = sanitize_project_id(project_id)
    if not pid:
        return None
    with _file_write_lock(_registry_path(drive_root)):
        data = _load(drive_root, strict=True, project_id=pid)
        for entry in data["projects"]:
            if entry.get("id") == pid and entry.get("lifecycle") == PROJECT_DELETING:
                entry["delete_error"] = str(error or "deletion did not quiesce")[:2000]
                _save(drive_root, data)
                return dict(entry)
    return None


def complete_project_deletion(drive_root: Any, project_id: str) -> Optional[Dict[str, Any]]:
    """Commit the tombstone after the supervisor proves subtree quiescence."""
    pid = sanitize_project_id(project_id)
    if not pid:
        return None
    with _file_write_lock(_registry_path(drive_root)):
        data = _load(drive_root, strict=True, project_id=pid)
        for entry in data["projects"]:
            if entry.get("id") != pid:
                continue
            if entry.get("lifecycle") == PROJECT_TOMBSTONED:
                return dict(entry)
            if entry.get("lifecycle") != PROJECT_DELETING:
                raise ValueError(f"project {pid!r} is not deleting")
            entry["lifecycle"] = PROJECT_TOMBSTONED
            entry["tombstoned_at"] = utc_now_iso()
            entry["delete_error"] = ""
            _save(drive_root, data)
            # Older bodies can discover a room through this marker. Retire it
            # with its row while preserving the owner's store.
            _store_marker_due(pathlib.Path(drive_root) / "projects" / pid, entry, repair=True)
            log.info(
                "Project tombstoned: %s (history, bindings, folder and memory preserved)",
                pid,
            )
            return dict(entry)
    return None


def delete_project(drive_root: Any, project_id: str) -> bool:
    """Compatibility completion; live deletion must first erect its queue fence."""
    row = get_reserved_project(drive_root, project_id)
    if row is None:
        return False
    if row.get("lifecycle") == PROJECT_TOMBSTONED:
        return True
    if row.get("lifecycle") != PROJECT_DELETING:
        raise RuntimeError("live Project deletion requires cancellation/quiescence first")
    complete_project_deletion(drive_root, project_id)
    return True


def touch_project(drive_root: Any, project_id: str) -> None:
    """Record activity (never raises)."""
    try:
        update_project(drive_root, project_id, last_active_at=utc_now_iso())
    except Exception:
        log.debug("touch_project failed for %s", project_id, exc_info=True)


_PROJECT_MARKER_NAME = ".project.json"


def _read_store_marker(store_dir: pathlib.Path) -> Dict[str, Any]:
    """Read the store's historical provenance echo. A missing or malformed marker supplies no facts."""
    marker = read_json_dict(store_dir / _PROJECT_MARKER_NAME)
    return marker if isinstance(marker, dict) and isinstance(marker.get("id"), str) else {}


def _store_marker_due(store: pathlib.Path, row: dict, *, repair: bool = False) -> bool:
    """Is the store's marker stale for its row (absent for a tombstone)? ``repair`` fixes it, writer lock held."""
    marker = store / _PROJECT_MARKER_NAME
    utils.assert_test_data_path(marker)
    tombstoned = row["lifecycle"] == PROJECT_TOMBSTONED
    echo = {key: row.get(key) for key in ("id", "name", "origin", "created_at", "cognition")}
    try:
        due = (marker.is_symlink() or marker.exists()) if tombstoned else (
            row["lifecycle"] == PROJECT_ACTIVE and row.get("origin") != "reconcile" and store.is_dir()
            and _read_store_marker(store) != echo)
        if due and repair and tombstoned:
            marker.unlink(missing_ok=True)
        elif due and repair:
            atomic_write_json(marker, echo)
        return due
    except OSError:
        log.warning("Project store marker unavailable for %s", row["id"], exc_info=True)
        return False


def unregistered_project_stores(drive_root, rows):
    """Yield shelves a legacy reconciler would register, without changing the shelves or registry."""
    stores = pathlib.Path(drive_root) / "projects"
    known = {row["id"] for row in rows}
    try:
        shelves = sorted(stores.iterdir())
    except FileNotFoundError:
        from ouroboros.installation_stop import confirm_absent
        confirm_absent(stores)
        return
    except NotADirectoryError:
        return
    bound = {
        sanitize_project_id(row["project_id"])
        for row in store_bindings.projection(drive_root).values()  # unreadable now: no legacy store registers
        if isinstance(row, dict) and isinstance(row.get("project_id"), str)
    }
    for store in shelves:
        if store.name.startswith(".") or not store.is_dir():
            continue
        pid = sanitize_project_id(store.name)
        if not pid or pid in known:
            continue
        marker = _read_store_marker(store)
        name, origin, created = pid, "reconcile", ""
        if can_be_workspace_shelf(pid) and pid not in bound:
            if marker.get("id") != pid:
                continue  # an unbound bare workspace also has a facts shelf
            name = str(marker.get("name") or pid)[:PROJECT_NAME_MAX]
            origin = str(marker.get("origin") or "reconcile")
            created = str(marker.get("created_at") or "")
        yield pid, marker, name, origin, created
        known.add(pid)


def _register_legacy_stores(drive_root, data, rows, cognition) -> int:
    """Import eligible pre-registry stores alongside a fully readable registry. Every lifecycle reserves its ids."""
    from ouroboros.launch_roots import read_witness
    status, initialization = read_witness(drive_root)
    if status not in {"missing", "ok"} or initialization.get("origin") == "owner_reset":
        return 0
    chats = {row["chat_id"] for row in rows}
    for pid, marker, name, origin, created in unregistered_project_stores(drive_root, rows):
        chat_id = project_chat_id(pid)
        if chat_id in chats:
            continue
        now = utc_now_iso()
        data["projects"].append({
            "id": pid, "name": name, "chat_id": chat_id, "working_dir": "",
            "cognition": project_cognition(marker, cognition), "origin": origin,
            "created_at": created or now, "last_active_at": now, "lifecycle": PROJECT_ACTIVE,
            "routing_generation": 0, "routing_incarnation": uuid.uuid4().hex,
            "visible_revision": 0, "delete_error": "",
        })
        chats.add(chat_id)
    return len(data["projects"]) - len(rows)


def reconcile_projects(drive_root: Any) -> int:
    """Restore a certified loss or maintain a healthy registry and its eligible legacy stores.

    Only a confirmed profile generation restores or maintains (``history_generation``): a pending Reset
    must not read its predecessor, and an unreadable or invalid initialization witness proves no
    generation -- a valid registry certificate alone cannot establish which profile owns it."""
    if recovery.history_generation(drive_root) != "current":
        return 0
    path = _registry_path(drive_root)
    try:
        if not path.is_file():
            if not recovery.witness_path(drive_root).exists():
                # A busy dialogue store or unfinished import may have deferred first
                # use at boot. The ordinary maintenance pass retries the same decision.
                recovery.initialize_new_root(drive_root)
            else:
                recovery.reconcile(drive_root)
            return 0
        cognition = main_cognition()  # settings writers take their lock before the registry's
        stores, due, legacy = pathlib.Path(drive_root) / "projects", None, False
        while due is None or due or legacy:  # hold 1 certifies and seeds; hold 2 repairs what the reads found due
            with _file_write_lock(path):
                snapshot = recovery.read_primary(path)
                data = recovery.read_bytes(snapshot[1])
                recovery.validated_registry(data, identity_only=True, preserve_raw=True)
                rows, editable = [], []
                for raw in data["projects"]:
                    try:
                        rows.append(_routing_row(raw))
                    except ValueError:
                        continue
                    editable.append(raw)
                complete = len(rows) == len(data["projects"])
                if complete and recovery.reconcile(drive_root, snapshot=snapshot):
                    return 0
                original = utils.file_identity(snapshot[0])
                if original != utils.file_identity(path.lstat()):
                    return 0
                # Valid neighbours keep their own maintenance. Only a fully readable
                # registry authorizes importing another store or certifying recovery.
                seeded = _seed_cognition_rows({"projects": editable}, cognition)
                for row, raw in zip(rows, editable):
                    row["cognition"] = raw["cognition"]
                    if row["id"] in (due or ()):
                        _store_marker_due(stores / row["id"], row, repair=True)
                added = _register_legacy_stores(drive_root, data, rows, cognition) if complete and legacy else 0
                if added or seeded:
                    if original != utils.file_identity(path.lstat()):
                        return 0
                    _save(drive_root, data)
                if due is not None:
                    return added
            # Every room's store is read outside the lock: an owner's edit never waits behind this look.
            due = {row["id"] for row in rows if _store_marker_due(stores / row["id"], row)}
            taken = {row["chat_id"] for row in rows}  # a shelf whose chat is reserved never registers: no second hold
            try:  # bindings unreadable now: this pass registers no legacy store and still repairs the markers due
                legacy = complete and any(project_chat_id(pid) not in taken
                                          for pid, *_ in unregistered_project_stores(drive_root, rows))
            except StoreError:
                legacy = False
    except Exception:
        log.warning("Project registry reconcile failed", exc_info=True)
    return 0


def ensure_project_workspace(drive_root: Any, project_id: str, repo_dir: Any,
                             *, return_project: bool = False, admission_basis: Optional[dict] = None) -> Any:
    """Choose the existing folder, or provision one only while the row names none and no ``no_folder``.

    Preparation callers can consume the exact chosen row with return_project;
    reading again after provisioning would lose an intervening rebind/ABA. A
    refused work-root setting raises ``WorkRootUnavailable`` with the repair.
    """
    entry = create_project(drive_root, project_id, admission_basis=admission_basis)
    if not str(entry.get("working_dir") or "").strip() and "no_folder" not in entry:
        from ouroboros.launch_roots import WorkRootUnavailable

        try:
            from ouroboros.genesis_project import provision_genesis_project

            handle = provision_genesis_project(
                repo_dir=repo_dir, task_id=f"project_{entry['id']}", data_dir=drive_root,
                dir_name=str(entry.get("name") or ""),
            )
            entry = update_project(drive_root, entry["id"], working_dir=str(handle.path),
                                   only_if_empty=("working_dir",),
                                   admission_basis=project_admission_basis(entry["id"], entry))
        except WorkRootUnavailable:
            raise
        except Exception:
            log.warning("Project workspace provisioning failed for %s", project_id, exc_info=True)
            entry = None
    if return_project:
        return entry
    return str((entry or {}).get("working_dir") or "")


def _with_dialogue_facts(project: Dict[str, Any], room: Optional[dict],
                         messages: Optional[Dict[int, str]] = None) -> Dict[str, Any]:
    """A dated room also tells clients which label to use, Last message or Created (room_messages.dated)."""
    from ouroboros.room_messages import dated

    facts = room or {}
    when = {} if messages is None else dict(zip(("last_message_at", "last_message_source"), dated(project, messages)))
    return {**project, "visible_revision": int(facts.get("revision") or 0), **when,
            "last_active_at": max(str(project.get("last_active_at") or ""), str(facts.get("activity_at") or ""))}


def projects_summary(drive_root: Any, *, limit: Optional[int] = 50, chat_id: Any = None,
                     project_id: Any = None, include_pinned: bool = False, closed: Optional[bool] = None,
                     oldest_first: bool = False, start: int = 0,
                     sidebar_rows: Optional[List[Dict[str, Any]]] = None, by_message: bool = False,
                     keep: Any = (), main_route=None) -> List[Dict[str, Any]]:
    """Strict chat (active) or id (also deleting) lookup, else sidebar (``limit=None`` for all). ``sidebar_rows`` shares
    the caller's coverage snapshot. Only complete imports prove inactivity. With pins, append ``keep`` chat ids past the
    recent limit in list order. ``by_message`` sorts by ``last_message_at`` or omits it and uses activity if undated."""
    from ouroboros import dialogue_store as ds, room_messages

    cognition = main_cognition()
    addressed = chat_id is not None or project_id is not None
    if addressed:
        if chat_id is not None:
            address = int(chat_id)
            with _LOCK:
                matches = by_chats(drive_root, (address,)).values()
                projects = [row for row in map(_presentation_row, matches) if row["lifecycle"] == PROJECT_ACTIVE]
        else:
            row = get_reserved_project(drive_root, project_id, strict=True)
            projects = [row] if row and row["lifecycle"] in {PROJECT_ACTIVE, PROJECT_DELETING} else []
        facts = {p["chat_id"]: ds.room(drive_root, p["chat_id"]) for p in projects}
        messages = room_messages.read(drive_root, chat_id=projects[0]["chat_id"])[0] if by_message and projects else None
    else:
        projects = [p for p in (list_sidebar_projects(drive_root) if sidebar_rows is None else sidebar_rows)
                    if closed is None or p.get("lifecycle") == PROJECT_ACTIVE]
        facts = {room["chat_id"]: room for room in ds.rooms(drive_root)} if projects else {}
        messages = room_messages.read(drive_root)[0] if by_message and projects else None
    projects = [_with_dialogue_facts(project, facts.get(project["chat_id"]), messages) for project in projects]
    projects = select_projects(projects, closed=closed, oldest_first=oldest_first,
                               by="last_active_at" if messages is None else "last_message_at")
    if not addressed and limit is not None and include_pinned:
        # Pins remain reachable without starving the ordinary recent-room slice.
        recent, cut = [p for p in projects if p.get("pinned") is not True], max(1, int(limit))
        projects = ([p for p in projects if p.get("pinned") is True] + recent[:cut]
                    + [p for p in recent[cut:] if p["chat_id"] in keep])
    elif not addressed and limit is not None:
        start = max(0, int(start))
        projects = projects[start:start + max(1, int(limit))]
    return _summary_rows(drive_root, projects, facts, cognition, addressed=addressed, main_route=main_route)


def _direct_activity(project, room):
    return bool(project.get("origin") == "owner_ui" or project.get("thread_activity_seen")
                or room.get("revision") or room.get("activity_at") or room.get("last_seq") is not None)


def _summary_rows(drive_root, projects, facts, cognition, *, addressed=False, activity_complete=None, main_route=None):
    """Only quiet rows on the selected page need binding and progress probes."""
    from ouroboros import room_messages
    from ouroboros.route_choice import following_route

    quiet = [p for p in projects if not _direct_activity(p, facts.get(p["chat_id"]) or {})]
    bound, complete = store_bindings.display_activity(drive_root, {p["id"] for p in quiet}) if quiet else (frozenset(), True)
    activity_complete = activity_complete if complete else False
    # Untimed progress and a read marker both leave a room row. Recheck missing rooms
    # only when proving coverage here: an import may have committed since the first read.
    unchecked = {p["chat_id"] for p in quiet if p["id"] not in bound
                 and (activity_complete is None or facts.get(p["chat_id"]))}
    active_chats, activity_complete = room_messages.project_activity(
        drive_root, unchecked, complete=activity_complete, addressed=addressed)
    accounts, main = {}, main_route or (following_route("main") if projects else None)
    out = []
    for project in projects:
        room = facts.get(project["chat_id"]) or {}
        active = _direct_activity(project, room) or project["id"] in bound or project["chat_id"] in active_chats
        out.append({
            "id": project.get("id"), "name": project.get("name"),
            "name_is_fallback": has_project_name_fallback(project), "pinned": project.get("pinned") is True,
            "chat_id": project.get("chat_id"), "working_dir": project.get("working_dir") or "",
            "cognition": project_cognition(project, cognition),
            "model_choice": project_model_choice(project), **project_processing_fields(project, main=main, accounts=accounts),
            **({"processing_main_route": {"model": main[0], "use_local": main[1]}} if addressed else {}),
            **{key: project.get(key) or "" for key in ("provenance", "last_active_at")},
            **({key: project[key] for key in ("last_message_at", "last_message_source")} if "last_message_at" in project else {}),
            **({"closed": dict(project["closed"])} if "closed" in project else {}),
            "lifecycle": project.get("lifecycle") or PROJECT_ACTIVE,
            "routing_generation": int(project.get("routing_generation") or 0),
            "visible_revision": int(project.get("visible_revision") or 0),
            "delete_error": project.get("delete_error") or "",
            **({"has_thread_activity": active} if active or activity_complete else {}),
        })
    return out


__all__ = [
    "PROJECT_ACTIVE", "PROJECT_DELETING", "PROJECT_NAME_MAX", "PROJECT_TOMBSTONED",
    "all_task_bindings",
    "begin_project_deletion",
    "bind_task_to_project",
    "by_chats", "by_ids",
    "read_mark_rooms",
    "complete_project_deletion",
    "create_project",
    "delete_project",
    "ensure_project_workspace",
    "fail_project_deletion",
    "get_project", "get_reserved_project",
    "list_projects", "list_reserved_projects", "list_sidebar_projects",
    "origin_claim_lock",
    "origin_key",
    "project_binding_for_task",
    "project_chat_for_task",
    "project_thread_note_for_task",
    "project_chat_for_task_tree",
    "RoomResolver",
    "project_task_bindings",
    "task_presentation_snapshot", "task_presentation_name",
    "reserved_project_chat_ids",
    "projects_summary",
    "reconcile_projects",
    "touch_project",
    "update_project",
]


def project_thread_note_for_task(task: Any) -> str:
    """One-line pointer to the Project thread when a task is project-bound.

    The raw final answer of a bound task lives in the PROJECT room while the
    initiating (Main) chat receives only the task summary — twice in one night
    the owner read that silence as a hung agent. The pointer names where the
    full result lives (v6.70.0); an unbound task gets no extra text."""
    try:
        from ouroboros.config import DATA_DIR

        root = pathlib.Path(DATA_DIR)
        chat_id = project_chat_for_task_tree(root, task.get("id"), task.get("parent_task_id"), task.get("root_task_id"))
        if not chat_id or int(task.get("chat_id") or 0) == int(chat_id):
            return ""
        room = next((p for p in list_projects(root) if int(p.get("chat_id") or 0) == int(chat_id)), {})
        name = str(room.get("name") or "").strip()
        return f" Full result in the '{name}' project thread." if name else " Full result in the project thread."
    except Exception:
        return ""
