"""Project registry (data/state/projects.json): id/name/memory/positive chat id, optional folder.
Mind/owner closure is reversible; only owners delete. Tombstones preserve history/data and prevent
rediscovery, never age pruning. A missing registry can return from a certified complete copy."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
import pathlib
import threading
from contextlib import ExitStack, contextmanager, nullcontext
from typing import Any, Dict, Iterator, List, Optional

from ouroboros.contracts.chat_id_policy import project_chat_id
from ouroboros.composer_cognition import (_seed_rows as _seed_cognition_rows, ensure_project_cognition, main_cognition,
                                          new_room_choice, new_room_cognition, project_cognition, project_model_choice,
                                          project_processing_choice)
from ouroboros.contracts.schema_versions import with_schema_version
from ouroboros.project_facts import can_be_workspace_shelf, project_display_name, sanitize_project_id
from ouroboros.project_closure import apply_closed, select_projects
from ouroboros.project_sources import apply_folder, require_durable_folder
from ouroboros.store import StoreBusy, StoreMigrating, open_store
from ouroboros.store_capture import capture
from ouroboros.store_hot_facts import CHAT_VERSION
from ouroboros import project_registry_recovery as recovery, utils
from ouroboros.project_registry_recovery import (
    PROJECT_ACTIVE, PROJECT_DELETING, PROJECT_LIFECYCLES as PROJECT_LIFECYCLES, PROJECT_TOMBSTONED,
    registry_path as _registry_path, routing_row as _routing_row, witness_path as _registry_witness_path,
)
from ouroboros.utils import atomic_write_json, json_snapshot, read_json_dict, utc_now_iso, strip_markdown

log = logging.getLogger(__name__)

_BINDINGS_NAME = "project_task_bindings.json"
# Bindings optionally retain source_text, source_projectable, measured source_attachments, source_channel,
# source_text_placeholder and a card answer's typed source_input. origin_absent records an explicitly absent opening.
_BINDINGS_SCHEMA_VERSION = 1
_LOCK = threading.RLock()

PROJECT_NAME_MAX = 80


@contextmanager
def _file_write_lock(target_path: pathlib.Path, *, timeout_sec: float = 4.0) -> Iterator[None]:
    """Server create/bind and worker journal share a sidecar flock for load→modify→atomic-write;
    nested _LOCK serializes threads. A process-local lock alone permits lost updates."""
    utils.assert_test_data_path(target_path)
    with ExitStack() as locks:
        if target_path.name == "projects.json":
            locks.enter_context(recovery.writer_lock(target_path, timeout_sec))
        else:
            from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
            lock_path = target_path.with_name(target_path.name + ".lock")
            fd = acquire_exclusive_file_lock(lock_path, timeout_sec=timeout_sec)
            if fd is None:
                raise TimeoutError(f"projects_registry: could not lock {lock_path} in time")
            locks.callback(release_exclusive_file_lock, lock_path, fd)
        if not _LOCK.acquire(timeout=timeout_sec):
            raise TimeoutError("projects_registry: thread lock busy")
        try:
            yield
        finally:
            _LOCK.release()


def _bindings_path(drive_root: Any) -> pathlib.Path:
    return pathlib.Path(drive_root) / "state" / _BINDINGS_NAME


# Keep the registry facade stable; execution reads have their own strict contract.
from ouroboros.project_admission import (  # noqa: E402, F401
    ProjectAdmissionError, _strict_admission_snapshot, display_registry_snapshot,
    project_admission_basis, project_admission_guard, project_admission_view,
    project_scope_admission, task_project_membership, validate_project_admission,
)


def _load(drive_root: Any, *, strict: bool = False, project_id: Optional[str] = None, require_readable: bool = False,
          sidebar: bool = False, prove_absence: bool = False) -> Dict[str, Any]:
    # A writer validates global identity and its target, preserving every other
    # raw row. None means a full strict reader; "" selects no row (append/census).
    data = (_strict_admission_snapshot(drive_root, allow_missing=True,
            identity_only=project_id is not None, preserve_raw=project_id is not None)[0] if strict
            else display_registry_snapshot(drive_root, require_readable=require_readable, sidebar=sidebar,
                                           prove_absence=prove_absence))
    for index, row in enumerate(data["projects"]):
        if strict and project_id is not None:
            if row["id"] != project_id:
                continue
            row = data["projects"][index] = _routing_row(row)
        try:
            row["visible_revision"] = max(0, int(row.get("visible_revision") or 0))
        except (TypeError, ValueError):
            row["visible_revision"] = 0
        row["delete_error"] = str(row.get("delete_error") or "")
        row["pinned"] = row.get("pinned") is True
    return data


def _validated_name(value: Any, fallback: str = "") -> str:
    name = str(value or "").strip() or str(fallback or "").strip()
    if len(name) > PROJECT_NAME_MAX:
        raise ValueError(f"project name must be <= {PROJECT_NAME_MAX} characters")
    return name


def _save(drive_root: Any, data: Dict[str, Any]) -> None:
    recovery.save(drive_root, with_schema_version(data, recovery.SCHEMA_VERSION))


_NO_BINDINGS: Dict[str, Any] = {"bindings": {}}  # what a reader of an absent or unreadable store shares


def _load_bindings(drive_root: Any, *, strict: bool = False, fresh: bool = False) -> Dict[str, Any]:
    """Every reader shares one parse per file identity (``json_snapshot``) and never mutates it;
    the one writer reads a ``fresh`` copy. Strict raises on an unreadable or malformed store."""
    data = read_json_dict(_bindings_path(drive_root)) if fresh else json_snapshot(_bindings_path(drive_root),
                                                                                  strict=strict)
    if isinstance(data, dict) and isinstance(data.get("bindings"), dict):
        return data
    if strict and data is not None:
        raise ValueError("Project bindings are unavailable")
    return {"bindings": {}} if fresh else _NO_BINDINGS


def _save_bindings(drive_root: Any, data: Dict[str, Any]) -> None:
    path = _bindings_path(drive_root)
    # v6.73.0: bindings carry an opt-in _schema_version (legacy files read as 0).
    atomic_write_json(path, with_schema_version(dict(data), _BINDINGS_SCHEMA_VERSION))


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
    reopen_closed: bool = True,
) -> Dict[str, Any]:
    """Durably bind an existing task/live card to a project thread.

    This is the post-hoc "Turn into project" bridge: old audit logs remain in
    their original files, while history/live routing can resolve the task's
    project chat from this lightweight binding.

    ``origin`` is REQUIRED and typed (see ``_validated_origin``). A same-task same-project re-bind that supplies a
    valid ref UPGRADES a ref-less existing row (one-way enrichment); an existing valid ref is never changed.
    """
    tid = str(task_id or "").strip()
    pid = sanitize_project_id(project_id)
    if not tid:
        raise ValueError("task_id is required")
    if not pid:
        raise ValueError(f"unusable project id: {project_id!r}")
    if reopen_closed and admission_basis is None and get_reserved_project(drive_root, pid) is None:
        _validated_origin(origin, int(chat_id) if chat_id is not None else project_chat_id(pid))
        create_project(drive_root, pid)
    media = _origin_media(drive_root, origin)  # a chat read: never under the registry's cross-process lock
    # Registry lock linearizes binding with destination deletion.
    with _file_write_lock(_registry_path(drive_root)), \
            project_admission_guard(drive_root, admission_basis) if admission_basis is not None else nullcontext():
        registry_data = _load(drive_root, strict=True, project_id=pid)
        project = next((row for row in registry_data["projects"] if row.get("id") == pid), None)
        if not isinstance(project, dict) or project.get("lifecycle") != PROJECT_ACTIVE:
            lifecycle = project.get("lifecycle") if isinstance(project, dict) else "missing"
            raise ValueError(f"project {pid!r} is {lifecycle}; it cannot accept bindings")
        if not reopen_closed and ("closed" in project or project.get("chat_id") != chat_id):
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
        with _file_write_lock(_bindings_path(drive_root)):
            data = _load_bindings(drive_root, fresh=True)
            existing = data["bindings"].get(tid)
            enriching = isinstance(existing, dict)
            if enriching:
                existing_pid = str(existing.get("project_id") or "")
                if existing_pid != pid:
                    raise ValueError(
                        f"task {tid!r} is already bound to project {existing_pid!r}; "
                        "project binding is immutable"
                    )
                if isinstance(existing.get("source_ref"), dict) or "source_ref" not in origin_fields:
                    return dict(existing)
                # The ref-less row gains its origin and keeps its binding time and room.
                row = {key: value for key, value in existing.items() if key != "origin_absent"}
                row.update(origin_fields)
            from ouroboros.room_messages import bindings_identity, bound

            data["bindings"][tid] = row
            start = bindings_identity(drive_root)  # under the lock: this save's own step of the file
            _save_bindings(drive_root, data)
            end = bindings_identity(drive_root)
            if reopen_closed and not enriching and "closed" in project:
                apply_closed(project, None)
                _save(drive_root, registry_data)
    if not enriching:
        touch_project(drive_root, pid)
    # Its task's rows and origin now show there (never raises).
    bound(drive_root, row, start, end)
    return dict(row)


def project_task_bindings(drive_root: Any, *, strict: bool = False) -> Dict[str, Dict[str, Any]]:
    """Copy of the immutable task-to-Project bindings (the shared parse); ``strict`` raises on a broken store or row."""
    bindings = _load_bindings(drive_root, strict=strict)["bindings"]
    for task_id in bindings if strict else ():  # a damaged row raises in the per-task reader's own strict check
        project_binding_for_task(drive_root, task_id, strict=True, bindings_snapshot=bindings)
    return {str(task_id): dict(row) for task_id, row in bindings.items() if isinstance(row, dict)}


def all_task_bindings(drive_root: Any) -> Dict[str, int]:
    """Map task_id -> project chat_id for ALL post-hoc 'Turn into project' bindings:
    the explicit roots (cursor fingerprints, the census). One bounded read; no
    per-row lock (atomic writes guarantee complete reads)."""
    return {tid: int(row["chat_id"]) for tid, row in all_task_project_bindings(drive_root).items()}


def all_task_project_bindings(drive_root: Any, *, strict: bool = False) -> Dict[str, Dict[str, Any]]:
    """Map task_id -> {project_id, chat_id} for ALL post-hoc 'Turn into project'
    bindings. Richer than all_task_bindings (chat-id only): the UI uses project_id
    to turn a bound main-chat card into a pointer that opens the project panel
    (F4), not merely to suppress the stray convert button (P2). Only a positive
    binding places a card: an exact Project id and an exact positive chat, as its
    writer stores them; any other value is no placement, never coerced into one.
    Strict snapshot readers propagate source failures so absence never
    impersonates completeness."""
    out: Dict[str, Dict[str, Any]] = {}
    try:
        names = {row["id"]: row.get("name") or row["id"] for row in _load(drive_root)["projects"]}
        bindings = _load_bindings(drive_root, strict=strict)["bindings"]
        for tid, row in bindings.items():
            if not isinstance(row, dict):
                continue
            pid, cid = row.get("project_id"), row.get("project_chat_id")
            if (isinstance(pid, str) and pid and sanitize_project_id(pid) == pid
                    and type(cid) is int and cid > 0):
                out[str(tid)] = {"project_id": pid, "chat_id": cid, "project_name": str(names.get(pid) or pid)}
    except Exception:
        if strict:
            raise
        log.debug("all_task_project_bindings failed", exc_info=True)
    return out


_PROCESS_STAMP = uuid.uuid4().hex[:8]  # this process's code shapes the map it answers


def bindings_revision(drive_root: Any) -> str:
    """An opaque stamp of the files ``all_task_project_bindings`` reads in this process: the identities of the
    bindings and the registry naming their projects, and whether its commit witness exists (one indication of loss;
    reconcile touches it each tick, so its times are no part of the stamp). ``""`` when the files are unreadable
    or changed within a clock tick (``utils._RACY_NS``). It keys the state publication (a touched
    registry is a new production); the revision a reader holds the map by is the map's own digest
    (``gateway.state_publication.map_revision``)."""
    started, stamps = time.time_ns(), [_PROCESS_STAMP]
    for path in (_bindings_path(drive_root), _registry_path(drive_root)):
        try:
            info = path.stat()
        except FileNotFoundError:
            stamps.append(None)
            continue
        except OSError:
            return ""
        if max(info.st_mtime_ns, info.st_ctime_ns) >= started - utils._RACY_NS:
            return ""
        stamps.append(utils.file_identity(info))
    stamps.append(_registry_witness_path(drive_root).exists())
    return hashlib.sha256(repr(stamps).encode("utf-8")).hexdigest()[:16]


def project_binding_for_task(drive_root: Any, task_id: str, *, strict: bool = False,
                             bindings_snapshot: Optional[dict] = None) -> Optional[Dict[str, Any]]:
    tid = str(task_id or "").strip()
    if not tid:
        return None
    # Read needs no lock: atomic_write_json renames into place, so a reader
    # always sees a complete (old or new) bindings file, never a torn one.
    bindings = (_load_bindings(drive_root, strict=strict)["bindings"]
                if bindings_snapshot is None else bindings_snapshot)
    row = bindings.get(tid)
    if strict and tid in bindings and (not isinstance(row, dict) or not isinstance(row.get("project_id"), str)
            or not row["project_id"] or sanitize_project_id(row["project_id"]) != row["project_id"]):
        raise ValueError("Project binding is unavailable")
    return dict(row) if isinstance(row, dict) else None


def _binding_chat(row: Any) -> int:
    """The Project chat a binding row names; 0 when it names none or an unreadable one."""
    try:
        return int(row.get("project_chat_id") or 0) if isinstance(row, dict) else 0
    except (TypeError, ValueError):
        return 0


def project_chat_for_task(drive_root: Any, task_id: str) -> int:
    return _binding_chat(project_binding_for_task(drive_root, task_id))


def project_id_for_task(drive_root: Any, task_id: str, *, strict: bool = False) -> str:
    """Project a task is DURABLY bound to, "" when it is bound to nothing.

    The binding is the ONE truth about a task's project (owner decision B4=A):
    ``task["project_id"]`` and a worker's in-memory ``ctx.project_id`` are
    copies that a mid-run conversion never reaches. Reads the one shared parse
    the live addressing seam already uses, so a hot-path caller pays no extra
    parse. ``strict=True`` RAISES on an unreadable store instead
    of reporting "unbound", for the one caller that authorizes creating a
    project and must not do that blind.
    """
    tid = str(task_id or "").strip()
    if not tid:
        return ""
    row = _load_bindings(drive_root, strict=strict)["bindings"].get(tid)
    return str(row.get("project_id") or "").strip() if isinstance(row, dict) else ""


def origin_key(ref: Any) -> Optional[tuple]:
    """Identity of an owner message BY VALUE: ``(chat_id, client_message_id)``.

    ``ts``/``text_sha256`` are deliberately NOT part of the key. The binding
    validated them once at write time (``_validated_origin``), and a later
    reader must never re-derive identity from content (DEVELOPMENT.md
    anti-pattern). ``None`` for a missing/malformed ref, so a caller can skip
    the lookup entirely instead of matching on an empty key.
    """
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
    """Serialize mind/button placement from the task binding read through commit.

    Naming stays outside the lock. Shared message origin is provenance only;
    independent works never acquire each other's room through this serializer.
    """
    return _ORIGIN_CLAIM_LOCK


def _live_task_ids() -> set:
    """Best-effort ids of tasks that are running right now: queue roots/children and
    in-flight direct turns. Used ONLY to break a tie between several projects bound
    to one origin (legacy state), so the common path never touches the supervisor."""
    live: set = set()
    try:
        from supervisor.queue import _queue_lock
        from supervisor.workers import PENDING, RUNNING

        with _queue_lock:
            live.update(str(tid) for tid in RUNNING)
            live.update(
                str(row.get("id") or "") for row in (PENDING or ()) if isinstance(row, dict)
            )
    except Exception:
        log.debug("_live_task_ids: queue read failed", exc_info=True)
    try:
        from supervisor.active_activity import get_direct_activity_registry

        live.update(str(entry.activity_id) for entry in get_direct_activity_registry().actors())
    except Exception:
        log.debug("_live_task_ids: direct activity read failed", exc_info=True)
    live.discard("")
    return live


def project_id_for_origin(drive_root: Any, origin_ref: Any, *, strict: bool = False,
                          include_inactive: bool = False, bindings_snapshot: Optional[dict] = None) -> str:
    """Project bound to ANY task whose binding names this owner-message origin, else "".

    One owner message can spawn several task ids (the direct turn that received
    it, a root it promotes, a retry of that root), and each of them used to be a
    separately convertible unit — which is how ONE message minted TWO Projects.
    The origin is the identity of that work: it is captured at ingress, copied
    by value onto every task the message spawns, and already stored in the
    binding's ``source_ref``, so this reverse lookup needs no new field. A
    malformed ref resolves to "" and never aliases another message.

    Reads the same shared parse ``project_id_for_task`` uses;
    ``strict=True`` RAISES on an unreadable store, for the callers
    that authorize creating a project. A binding whose project is no longer
    ACTIVE does not count, unless admission requests ``include_inactive`` to
    preserve positive membership evidence even after a room closes/disappears.
    LEGACY state can name SEVERAL active projects for one origin (the measured
    incident left exactly that): prefer the one whose task is still LIVE, else the
    LATEST binding — where the work actually continued — and disclose the choice
    durably. Never raises on ambiguity; a refusal would either block the owner or
    re-mint the duplicate it is meant to end.
    """
    key = origin_key(origin_ref)
    if key is None:
        return ""
    bindings = bindings_snapshot
    if bindings is None:
        bindings = _load_bindings(drive_root, strict=strict)["bindings"]
    candidates = []
    for task_id, row in bindings.items():
        if not isinstance(row, dict) or origin_key(row.get("source_ref")) != key:
            continue
        pid = row.get("project_id")
        # Validate matching evidence before display coercion can alias an ID or
        # turn corrupt positive membership into an apparently unbound origin.
        if strict and (not isinstance(pid, str) or not pid or sanitize_project_id(pid) != pid):
            raise ValueError("Project origin binding is unavailable")
        pid = str(pid or "").strip()
        if pid:
            candidates.append((str(row.get("bound_at") or ""), str(task_id), pid))
    candidates.sort()
    if not candidates:
        return ""  # the common case: no binding names this message, so no registry read
    if not include_inactive:
        if strict:
            ids = {row[2] for row in candidates}
            projects = (_routing_row(row) for row in _load(drive_root, strict=True, project_id="")["projects"]
                        if row["id"] in ids)
        else:
            projects = list_projects(drive_root)
        active = {project["id"] for project in projects if project["lifecycle"] == PROJECT_ACTIVE}
        candidates = [row for row in candidates if row[2] in active]
    if not candidates:
        return ""
    chosen = candidates[-1][2]
    if len({row[2] for row in candidates}) > 1:
        live = _live_task_ids()
        chosen = next(
            (row[2] for row in reversed(candidates) if row[1] in live), candidates[-1][2],
        )
        _emit_origin_ambiguous(drive_root, key, candidates, chosen)
    return chosen


_DISCLOSED_AMBIGUOUS_ORIGINS: set = set()


def _emit_origin_ambiguous(drive_root: Any, key: tuple, candidates: list, chosen: str) -> None:
    """Durable disclosure (P1) that one owner message names several projects, and
    which one the adopt chose. Best-effort; never raises.

    ONCE per (store, origin, choice) per process: legacy state is read on every
    promote tool call, every promote admission and every convert click, and a fact
    that has not changed is not news — a row per lookup would bury the disclosure in
    its own repetitions. A restart discloses once more, and a CHANGED choice (the
    bound task went live, or a candidate's project was deleted) is a new fact and is
    always written."""
    disclosure = (str(drive_root), key, chosen)
    if disclosure in _DISCLOSED_AMBIGUOUS_ORIGINS:
        return
    try:
        from ouroboros.utils import append_jsonl

        # Marked only once the row is durably appended: a failed append must not
        # silence every later disclosure of the same fact in this process.
        written = append_jsonl(pathlib.Path(drive_root) / "logs" / "events.jsonl", {
            "ts": utc_now_iso(),
            "type": "project_origin_ambiguous",
            "origin": {"chat_id": key[0], "client_message_id": key[1]},
            "candidates": [
                {"task_id": task_id, "project_id": project_id, "bound_at": bound_at}
                for bound_at, task_id, project_id in candidates
            ],
            "chosen": chosen,
        })
        if written:
            _DISCLOSED_AMBIGUOUS_ORIGINS.add(disclosure)
    except Exception:
        log.debug("project_origin_ambiguous row failed", exc_info=True)


_TASK_LINEAGE: Dict[tuple, Dict[str, Any]] = {}
_TASK_LINEAGE_LIMIT = 50_000  # a memory bound, not a policy: the facts are re-read on the next sight
_ROOM_ANSWERS: Dict[str, tuple] = {}
# One capture (``store_capture``). ``chat_id`` is the column its writer derived (``store_hot_facts.admitted_chat``);
# only a row an older writer left underived, and every row of a store before that column, reads its body for it:
# text or, from a JSON real, its integer part (what ``int()`` gave). A derived row's body is never read
# (a legacy metadata role is message dating's own read: ``room_messages.classified``).
_BODY_CHAT = ("(SELECT CASE json_type(b.body, '$.chat_id') WHEN 'real' THEN CAST(json_extract(b.body, '$.chat_id') "
              "AS INTEGER) ELSE '' || json_extract(b.body, '$.chat_id') END FROM task_bodies b WHERE b.task_id = t.task_id)")
_LINEAGE_SELECT = ("SELECT t.task_id, t.parent_task_id, t.root_task_id, t.delegation_role, {chat} AS chat_id "
                   "FROM tasks t WHERE t.task_id IN (SELECT value FROM json_each(?))")


def _read_lineage(drive_root: Any, task_ids: Any, *, strict: bool = False) -> Optional[Dict[str, Dict[str, Any]]]:
    """ONE indexed read of the lineage facts of ``task_ids`` (parent, root, role and the
    admitted ``chat_id``), remembered per task id for the process (an existing task's
    lineage never changes); an id the store does not hold is absent from the answer
    (admission creates it later); ``None`` when the store cannot answer right now, except
    that a ``strict`` reader propagates a busy or importing store: a temporary
    inability to read is not unknown lineage."""
    try:
        with open_store(drive_root, write=False) as txn:
            typed = int(txn.meta("schema_version") or 1) >= CHAT_VERSION
            chat = f"CASE WHEN t.chat_id IS NULL THEN {_BODY_CHAT} ELSE t.chat_id END" if typed else _BODY_CHAT
            captured = capture(txn.conn, _LINEAGE_SELECT.format(chat=chat), (json.dumps(sorted(task_ids)),),
                               ("task_id", "parent_task_id", "root_task_id", "delegation_role", "chat_id"))
        records = captured.tuples()
    except (StoreBusy, StoreMigrating):
        if strict:
            raise
        log.debug("task lineage read failed", exc_info=True)
        return None
    except Exception:
        log.debug("task lineage read failed", exc_info=True)
        return None
    if len(_TASK_LINEAGE) >= _TASK_LINEAGE_LIMIT:
        _TASK_LINEAGE.clear()
    facts = {}
    for record in records:
        try:
            chat = int(record[4]) if record[4] not in (None, "") else None
        except (TypeError, ValueError):
            chat = None
        facts[str(record[0])] = {"parent_task_id": str(record[1] or ""), "root_task_id": str(record[2] or ""),
                                 "delegation_role": str(record[3] or ""), "chat_id": chat}
    for tid, row in facts.items():
        _TASK_LINEAGE[(str(drive_root), tid)] = row
    return facts


class RoomResolver:
    """One rule for live/history/cognition: nearest explicit binding on task→parent→…,
    then root; else own admitted registered Project chat (never project_id), else 0
    preserves the caller's address. Caller/store lineage is shared. Answers cache per
    bindings snapshot: conversion invalidates, commit does not; unavailable ancestors
    retry, absent ids read once per resolver. Strict publication uses fresh bindings
    and propagates unreadable authority instead of pinning a guessed room. A strict caller's
    one registry read (``reserved``, rows by id) answers Project membership, not a parse per task."""

    __slots__ = ("root", "bindings", "answers", "misses", "_projects", "strict", "reserved")

    def __init__(self, drive_root: Any, *, strict: bool = False, reserved: Optional[dict] = None) -> None:
        self.root, self.strict, self.reserved = drive_root, strict, reserved if strict else None
        self.bindings = _load_bindings(drive_root, strict=strict)["bindings"]  # one ``stat`` per resolver
        key = str(_bindings_path(drive_root))
        cached = None if strict else _ROOM_ANSWERS.get(key)
        if cached is None or cached[0] is not self.bindings:
            cached = (self.bindings, {})
            if not strict:
                _ROOM_ANSWERS[key] = cached
        self.answers: Dict[str, int] = cached[1]
        self.misses: set = set()
        self._projects: Optional[frozenset] = (
            None if self.reserved is None else frozenset(row["chat_id"] for row in self.reserved.values()) - {0})

    def _facts(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Cached or read facts; ``{}`` for a known miss; ``None`` when unavailable now."""
        facts = _TASK_LINEAGE.get((str(self.root), task_id))
        if facts is None and task_id not in self.misses:
            read = _read_lineage(self.root, [task_id], strict=self.strict)
            if read is None:
                if self.strict:
                    raise ValueError("project_source_unknown")
                return None
            facts = read.get(task_id)
            if facts is None:
                self.misses.add(task_id)
        return facts or {}

    def lineage(self, task_id: Any) -> Dict[str, Any]:
        """The task's facts (``{}`` when unknown or unavailable now): what a reader anchors by."""
        tid = str(task_id or "").strip()
        return (self._facts(tid) if tid else None) or {}

    def _bound(self, task_id: str) -> int:
        row = project_binding_for_task(self.root, task_id, strict=self.strict, bindings_snapshot=self.bindings)
        if self.strict and row:
            project = (get_reserved_project(self.root, row["project_id"], strict=True) if self.reserved is None
                       else self.reserved.get(row["project_id"]))
            if not project or type(project.get("chat_id")) is not int:
                raise ValueError("project_source_unknown")
            return project["chat_id"]
        return _binding_chat(row)

    def __call__(self, task_id: Any, parent_task_id: Any = "", root_task_id: Any = "") -> int:
        tid = str(task_id or "").strip()
        if not tid:
            return 0
        answer = self.answers.get(tid)
        if answer is not None:
            return answer
        reads: List[Optional[Dict[str, Any]]] = []  # ``None``: an ancestor the store could not answer
        chain: List[str] = []
        cur, parent, chat = tid, str(parent_task_id or "").strip(), 0
        while cur and cur not in chain:
            chain.append(cur)
            if chat := self._bound(cur):
                break
            if not parent:
                reads.append(self._facts(cur))
                parent = (reads[-1] or {}).get("parent_task_id", "")
            cur, parent = parent, ""
        own = {} if chat else self._facts(tid)
        reads.append(own)
        own = own or {}
        if not chat:
            root = str(root_task_id or "").strip() or own.get("root_task_id", "")
            chat = self._bound(root) if root and root not in chain else 0
            if not chat and own.get("chat_id"):
                if self._projects is None:
                    self._projects = (frozenset(reserved_project_chat_ids(self.root, strict=True)) if self.strict
                                      else project_thread_chat_ids(self.root))
                chat = own["chat_id"] if own["chat_id"] in self._projects else 0
        if (chat or own) and None not in reads:  # an incomplete ancestry read is never memoized
            self.answers[tid] = chat
        return chat

    def warm(self, task_ids: Any) -> bool:
        """Read, ONE transaction per generation, the lineage the rule then walks one id at a time (a page
        names dozens): every unseen id and the parents and roots of the rows read now, and from a
        remembered task its parent while the walk goes on there (neither is bound to a Project; a root
        is only asked for its binding); ``False`` when the store could not answer them all now."""
        wanted, seen = {str(tid) for tid in task_ids if tid}, set()
        while wanted:
            seen |= wanted
            unseen = {tid for tid in wanted if (str(self.root), tid) not in _TASK_LINEAGE} - self.misses
            read = _read_lineage(self.root, unseen, strict=self.strict) if unseen else {}
            if read is None:
                return False
            self.misses.update(unseen - read.keys())
            fresh = {row[key] for row in read.values() for key in ("parent_task_id", "root_task_id") if row[key]}
            walked = {row["parent_task_id"] for tid in wanted - unseen if not self._ends_walk(tid)
                      and (row := _TASK_LINEAGE.get((str(self.root), tid))) and row["parent_task_id"]}
            wanted = (fresh | {tid for tid in walked if not self._ends_walk(tid)}) - seen
        return True

    def _ends_walk(self, task_id: str) -> bool:
        """The rule's walk ends at a task bound to a Project; a binding that cannot be read ends nothing here."""
        try:
            return bool(self._bound(task_id))
        except Exception:
            return False


def project_chat_for_task_tree(
    drive_root: Any, task_id: Any, parent_task_id: Any = "", root_task_id: Any = ""
) -> int:
    """The room rule (``RoomResolver``) under its live-addressing name: 0 when none; never raises."""
    try:
        return RoomResolver(drive_root)(task_id, parent_task_id, root_task_id)
    except Exception:
        log.debug("project_chat_for_task_tree failed", exc_info=True)
        return 0


def _registry_projects_snapshot(drive_root: Any, *, strict: bool = False, require_readable: bool = False,
                                sidebar: bool = False,
                                prove_absence: bool = False) -> tuple[List[Dict[str, Any]], bool]:
    with _LOCK:
        snapshot = _load(drive_root, strict=strict, require_readable=require_readable, sidebar=sidebar,
                         prove_absence=prove_absence)
    projects = sorted(
        snapshot["projects"],
        key=lambda p: str(p.get("last_active_at") or p.get("updated_at") or p.get("created_at") or ""),
        reverse=True,
    )
    return projects, snapshot["sidebar_complete"] if sidebar else False


def list_reserved_projects(drive_root: Any, *, strict: bool = False,
                           require_readable: bool = False) -> List[Dict[str, Any]]:
    """Raw reservations (including frozen importer revisions); ``require_readable`` refuses unproved emptiness."""
    return _registry_projects_snapshot(drive_root, strict=strict, require_readable=require_readable)[0]


def list_projects(drive_root: Any, *, strict: bool = False,
                  closed: Optional[bool] = None, oldest_first: bool = False) -> List[Dict[str, Any]]:
    """Active, routable Projects; optional closure filter and oldest activity first."""
    from ouroboros import dialogue_store as ds

    projects = [
        project for project in list_reserved_projects(drive_root, strict=strict)
        if project.get("lifecycle") == PROJECT_ACTIVE
    ]
    facts = {room["chat_id"]: room for room in ds.rooms(drive_root)} if projects else {}
    return select_projects((_with_dialogue_facts(project, facts.get(project["chat_id"])) for project in projects),
                           closed=closed, oldest_first=oldest_first)


def list_sidebar_projects(drive_root: Any, *, require_readable: bool = False, with_coverage: bool = False,
                          prove_absence: bool = False) -> List[Dict[str, Any]] | tuple[List[Dict[str, Any]], bool]:
    """Active and quiescing rooms; optionally pair rows with completeness. Strict about unproved emptiness on request.
    ``prove_absence``: the completeness a client may erase by, where a missing registry counts only on first use."""
    snapshot = _registry_projects_snapshot(drive_root, require_readable=require_readable, sidebar=True,
                                           prove_absence=prove_absence)
    return snapshot if with_coverage else snapshot[0]


def reserved_project_chat_ids(drive_root: Any, *, strict: bool = False) -> set:
    """The set of chat_ids reserved by every Project lifecycle state.

    The TRUTH source for "is this chat a project thread" — a bare numeric range
    cannot disambiguate from large external-transport (e.g. Telegram) chat ids,
    so routing/history/UI classify by registry membership instead.

    NOT an isolation boundary (full project awareness, v6.32.0): the one identity
    sees ALL threads in its unified memory. This classifier drives (a) the UI
    history/fan-out partition that organizes threads into panels, (b) message
    routing, and (c) the project TASK's FOCUSED passive context (build_recent_
    sections shows the task its own thread). ``strict=True`` RAISES on an
    unreadable registry instead of answering "no Projects".
    """
    if not strict:
        return readable_rooms(drive_root) or set()
    projects = _strict_admission_snapshot(drive_root, allow_missing=True, identity_only=True)[0]["projects"]
    return {project["chat_id"] for project in projects} - {0}


_UNREADABLE_SAID: set = set()  # the causes of an unknown room set this process has logged


def readable_rooms(drive_root: Any) -> Optional[set]:
    """The chat ids the registry's readable rows reserve (a healthy row survives an invalid neighbour). ``None``
    when the registry names no room it can vouch for: it cannot be read, is missing with surviving evidence, or
    holds rows none of which is readable. That is an unknown set, never "no Projects". A missing file is "no
    Projects" only on the root's first use, the rule Main's history decides its readiness by
    (``room_archive.registry_reservations``): task bindings or another trace surviving it make it unknown."""
    try:
        snapshot = display_registry_snapshot(drive_root, require_readable=True, require_known_absence=True)
        return {project["chat_id"] for project in snapshot["projects"]}
    except Exception as error:
        # Main's saved history and the room set wait on this answer, and a broken registry can outlast a restart:
        # its cause is named once a process and cause, where a person reading the log looks.
        if (said := f"{type(error).__name__}: {error}") not in _UNREADABLE_SAID:
            _UNREADABLE_SAID.add(said)
            log.warning("The Project registry vouches for no room; Main's saved history is withheld while it lasts: %s",
                        said)
        log.debug("readable_rooms failed", exc_info=True)
        return None


_THREAD_LENS_CACHE: Dict[str, tuple] = {}


def _project_thread_lens(drive_root: Any) -> tuple[frozenset, dict, dict]:
    """Share membership, labels and each room's reserving row at one file identity, without sorting rooms.

    Display's lenient row handling remains; read failures are never memoized.
    The private maps stay inside this owner, not execution authority.
    """
    path = _registry_path(drive_root)
    try:
        stamp = utils.file_identity(path.stat())
    except FileNotFoundError:
        if not recovery.could_be_first_registry(drive_root):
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
        return _project_thread_lens(drive_root)[0]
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


def get_project(drive_root: Any, project_id: str, *, strict: bool = False) -> Optional[Dict[str, Any]]:
    project = get_reserved_project(drive_root, project_id, strict=strict)
    if not project or project.get("lifecycle") != PROJECT_ACTIVE:
        return None
    from ouroboros import dialogue_store as ds

    return _with_dialogue_facts(project, ds.room(drive_root, project["chat_id"]))


def get_reserved_project(drive_root: Any, project_id: str, *, strict: bool = False) -> Optional[Dict[str, Any]]:
    """Lookup irrespective of lifecycle (history/recovery only)."""
    pid = sanitize_project_id(project_id)
    if not pid:
        return None
    rows = (_load(drive_root, strict=True, project_id=pid)["projects"] if strict
            else list_reserved_projects(drive_root))
    return next((dict(project) for project in rows if project.get("id") == pid), None)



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
        for row in [*list(snapshot.get("running") or []), *list(snapshot.get("pending") or [])]:
            queued = row.get("task") if isinstance(row, dict) else None
            if isinstance(queued, dict) and str(queued.get("id") or row.get("id") or "") == tid:
                sources.append(queued)
                break
    pid = str(project_id or "").strip()
    if not pid:
        for source in sources:
            pid = str(source.get("project_id") or "").strip()
            if pid:
                break
    if not pid and tid:
        binding = project_binding_for_task(drive_root, tid, strict=strict) or {}
        pid = str(binding.get("project_id") or "").strip()
    pname = ""
    registered = False
    if pid:
        # ONE registry read serves both the display name and the additive
        # ``project_routable`` fact: a workspace-derived proj_<hash> is
        # project-SCOPED without having a room, and a producer that announces it
        # would point the owner at a project that does not exist.
        project = get_reserved_project(drive_root, pid, strict=strict) or {}
        # ROUTABLE, not merely reserved: list_reserved_projects deliberately
        # includes deleting/tombstoned history reservations, and those have no
        # room left to open.
        registered = str(project.get("lifecycle") or "") == PROJECT_ACTIVE
        pname = _bounded_presentation_name(project_display_name(project.get("name"), pid))
    if pid and not pname:
        pname = "Project"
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
    drive_root: Any,
    project_id: str,
    *,
    name: str = "",
    working_dir: str = "",
    origin: str = "owner",
    admission_basis: Optional[dict] = None,
) -> Dict[str, Any]:
    """Register an active room with deterministic chat id and an optional folder; a NEW row never
    names a host-managed temporary copy (``TemporaryCopyRefused``), a replay returns its row as it is.
    The unpersisted ``created`` flag distinguishes this registration from replay. The new row copies the
    Main chat's saved model and tier once (``composer_cognition.new_room_choice``), from the same settings read."""
    pid = sanitize_project_id(project_id)
    if not pid:
        raise ValueError(f"unusable project id: {project_id!r}")
    from ouroboros import config

    settings = config.load_settings()  # one read, before the registry lock: Main's cognition and the Main chat's choice
    cognition = main_cognition(settings)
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
                if existing.get("lifecycle") != PROJECT_ACTIVE:
                    raise ValueError(
                        f"project id {pid!r} is permanently reserved by a "
                        f"{existing.get('lifecycle')} project"
                    )
                return {**existing, "created": False}
        require_durable_folder(working_dir, drive_root=drive_root)  # a new row only, before _save
        chat_id = project_chat_id(pid)
        if any(_routing_row(row, identity_only=True)["chat_id"] == chat_id for row in data["projects"]):
            raise ValueError(f"Project {pid!r} cannot use chat {chat_id}: already reserved")
        entry = {
            "id": pid,
            "name": _validated_name(name, pid),
            "chat_id": chat_id,
            "working_dir": str(working_dir or "").strip(),
            "cognition": new_room_cognition(cognition),
            **new_room_choice(settings),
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
        data["projects"].append(entry)
        _save(drive_root, data)
        log.info("Project registered: %s (chat_id=%s)", pid, entry["chat_id"])
        return {**entry, "created": True}


def update_project(
    drive_root: Any, project_id: str, *, only_if_empty: tuple = (), admission_basis: Optional[dict] = None,
    return_changed: bool = False, lock_wait_sec: float = 4.0, **updates: Any,
) -> Optional[Dict[str, Any] | tuple[Dict[str, Any], bool]]:
    """Update metadata, including ``closed={at, by, note}`` or None to reopen.
    Provenance/clone_url/trusted_at are historical attach facts, not live Git data.
    ``only_if_empty`` compares under the writer lock (a recorded ``no_folder`` is a set folder choice), which
    ``lock_wait_sec`` waits for; ``return_changed`` also returns whether it wrote. The folder's own rules (a
    temporary copy, an unchosen folder over ``no_folder``) raise from ``apply_folder``, writing nothing."""
    pid = sanitize_project_id(project_id)
    if not pid:
        return None
    allowed = {
        "name", "pinned", "closed", "working_dir", "no_folder", "last_active_at", "provenance", "clone_url", "trusted_at",
        # Retained legacy activity fact; current activity comes from dialogue rooms.
        "thread_activity_seen",
        # Durable pointer to the project's newest finalized task result
        # (stamped by record_task_finalization; read first by
        # server._latest_project_task_result before its bounded scan).
        "last_task_result_id",
    }
    with _file_write_lock(_registry_path(drive_root), timeout_sec=lock_wait_sec):
        if admission_basis is not None:
            with project_admission_guard(drive_root, admission_basis):
                pass  # the writer lock keeps this comparison valid through _save
        data = _load(drive_root, strict=True, project_id=pid)
        for entry in data["projects"]:
            if entry.get("id") != pid or entry.get("lifecycle") != PROJECT_ACTIVE:
                continue
            original = dict(entry)
            for key, value in updates.items():
                if key not in allowed or key in only_if_empty and (
                        str(entry.get(key) or "").strip() or key == "working_dir" and "no_folder" in entry):
                    continue
                if key == "name":
                    value = _validated_name(value, str(entry.get("id") or ""))
                if key == "pinned" and type(value) is not bool:
                    raise ValueError("pinned must be a boolean")
                if key in ("working_dir", "no_folder"):  # before _save: a refusal writes nothing
                    apply_folder(entry, key, value, chosen="no_folder" in updates, drive_root=drive_root)
                elif key == "closed":
                    apply_closed(entry, value)
                else:
                    entry[key] = value
            if entry != original:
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
        for row in _load_bindings(drive_root)["bindings"].values()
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
            legacy = complete and any(project_chat_id(pid) not in taken
                                      for pid, *_ in unregistered_project_stores(drive_root, rows))
    except Exception:
        log.warning("Project registry reconcile failed", exc_info=True)
    return 0


def ensure_project_workspace(drive_root: Any, project_id: str, repo_dir: Any,
                             *, return_project: bool = False, admission_basis: Optional[dict] = None) -> Any:
    """Choose the existing folder, or provision one only while the row names none and no ``no_folder``.

    Preparation callers can consume the exact chosen row with return_project;
    reading again after provisioning would lose an intervening rebind/ABA.
    """
    entry = create_project(drive_root, project_id, admission_basis=admission_basis)
    if not str(entry.get("working_dir") or "").strip() and "no_folder" not in entry:
        try:
            from ouroboros.genesis_project import provision_genesis_project

            handle = provision_genesis_project(
                repo_dir=repo_dir, task_id=f"project_{entry['id']}", data_dir=drive_root,
                dir_name=str(entry.get("name") or ""),
            )
            entry = update_project(drive_root, entry["id"], working_dir=str(handle.path),
                                   only_if_empty=("working_dir",),
                                   admission_basis=project_admission_basis(entry["id"], entry))
        except Exception:
            log.warning("Project workspace provisioning failed for %s", project_id, exc_info=True)
            entry = None
    if return_project:
        return entry
    return str((entry or {}).get("working_dir") or "")


def _with_dialogue_facts(project: Dict[str, Any], room: Optional[dict],
                         messages: Optional[Dict[int, str]] = None) -> Dict[str, Any]:
    """Room facts over the registry row; with dated ``messages`` (``room_messages.read``) also its newest
    message's time, or its creation while it has none (a registry row made again today keeps its old time), with
    which of the two it is (``room_messages.dated``): a client says "Last message" or "Created" from that fact."""
    from ouroboros.room_messages import dated

    facts = room or {}
    when = {} if messages is None else dict(zip(("last_message_at", "last_message_source"), dated(project, messages)))
    return {**project, "visible_revision": int(facts.get("revision") or 0), **when,
            "last_active_at": max(str(project.get("last_active_at") or ""), str(facts.get("activity_at") or ""))}


def projects_summary(drive_root: Any, *, limit: Optional[int] = 50, chat_id: Any = None,
                     project_id: Any = None, include_pinned: bool = False, closed: Optional[bool] = None,
                     oldest_first: bool = False, start: int = 0,
                     sidebar_rows: Optional[List[Dict[str, Any]]] = None, by_message: bool = False,
                     keep: Any = ()) -> List[Dict[str, Any]]:
    """Sidebar, its whole list (``limit=None``) or a strict addressed room, with unread/activity from room facts.

    ``chat_id`` addresses an active room, ``project_id`` an active or deleting one; registry reads retain lifecycle
    and binding authority. An unproved inactive room requires complete import; a pending, failed or invalid
    interval is never inactivity. ``sidebar_rows``, for the unaddressed list only, carries the caller's observed rows.
    Counts or coverage the caller carries from that same read describe the input, not a second registry observation.
    ``by_message`` (the owner's clients) orders and selects by ``last_message_at`` once the history is dated
    (``room_messages``); until then the rows carry none and keep the activity order. ``keep`` names chat ids whose
    rows the pinned-and-recent list holds beyond its recent slice, after it, in the same order.
    """
    from ouroboros import dialogue_store as ds, room_messages

    out: List[Dict[str, Any]] = []
    cognition = main_cognition()
    bound = {str(row.get("project_id") or "") for row in _load_bindings(drive_root)["bindings"].values()
             if isinstance(row, dict)}
    addressed = chat_id is not None or project_id is not None
    if chat_id is not None:
        address = int(chat_id)
        projects = [row for row in list_reserved_projects(drive_root, strict=True)
                    if row.get("chat_id") == address and row.get("lifecycle") == PROJECT_ACTIVE]
        if len(projects) > 1:
            raise ValueError("Project chat identity is ambiguous")
        facts = {address: ds.room(drive_root, address)} if projects else {}
    elif project_id is not None:
        # One strict row: another room's malformed routing never hides this one; a tombstone answers none.
        row = get_reserved_project(drive_root, project_id, strict=True)
        projects = [row] if row and row.get("lifecycle") in {PROJECT_ACTIVE, PROJECT_DELETING} else []
        facts = {row["chat_id"]: ds.room(drive_root, row["chat_id"])} if projects else {}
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
    absence_covered = False
    for project in projects:
        room = facts.get(project["chat_id"]) or {}
        active = bool(project.get("origin") == "owner_ui" or project["id"] in bound
                      or project.get("thread_activity_seen") or room.get("revision")
                      or room.get("activity_at") or room.get("last_seq") is not None)
        if not active and room:
            # A progress row without a timestamp still proves activity. A bare read
            # marker can create an empty room too, so presence of the room alone cannot.
            active = bool(ds.probe_rows(drive_root, "progress", [("chat_id", project["chat_id"])], limit=1))
        if not active and absence_covered is False:  # None: already unknown for this request
            try:
                for stream in ("chat", "progress"):
                    ds.require_imported(drive_root, stream)
                    if ds.range_coverage(drive_root, stream)["gaps"]:
                        raise ds.StoreError("dialogue history has gaps; room activity is unknown")
                absence_covered = True
            except (ds.StoreMigrating, ds.StoreError):
                if addressed:
                    raise  # the addressed room answers its typed outcome
                # The sidebar keeps every room while the archive imports: an unproved room reads as
                # not yet active (as before the import found its rows), never as a missing project.
                absence_covered = None
        out.append({
            "id": project.get("id"),
            "name": project.get("name"),
            "pinned": project.get("pinned") is True,
            "chat_id": project.get("chat_id"),
            "working_dir": project.get("working_dir") or "",
            "cognition": project_cognition(project, cognition),
            "model_choice": project_model_choice(project), "processing_choice": project_processing_choice(project),
            "provenance": project.get("provenance") or "",
            "last_active_at": project.get("last_active_at") or "",
            **({key: project[key] for key in ("last_message_at", "last_message_source")} if "last_message_at" in project else {}),
            **({"closed": dict(project["closed"])} if "closed" in project else {}),
            "lifecycle": project.get("lifecycle") or PROJECT_ACTIVE,
            "routing_generation": int(project.get("routing_generation") or 0),
            "visible_revision": int(project.get("visible_revision") or 0),
            "delete_error": project.get("delete_error") or "",
            "has_thread_activity": active,
        })
    return out


__all__ = [
    "PROJECT_ACTIVE",
    "PROJECT_DELETING",
    "PROJECT_NAME_MAX",
    "PROJECT_TOMBSTONED",
    "all_task_bindings",
    "begin_project_deletion",
    "bind_task_to_project",
    "complete_project_deletion",
    "create_project",
    "delete_project",
    "ensure_project_workspace",
    "fail_project_deletion",
    "get_project",
    "get_reserved_project",
    "list_projects",
    "list_reserved_projects",
    "list_sidebar_projects",
    "origin_claim_lock",
    "origin_key",
    "project_binding_for_task",
    "project_chat_for_task",
    "project_thread_note_for_task",
    "project_chat_for_task_tree",
    "RoomResolver",
    "project_id_for_origin",
    "project_task_bindings",
    "task_presentation_snapshot",
    "task_presentation_name",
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
        import pathlib as _pathlib

        from ouroboros.config import DATA_DIR

        chat_id = project_chat_for_task_tree(
            _pathlib.Path(DATA_DIR),
            str(task.get("id") or ""),
            str(task.get("parent_task_id") or ""),
            str(task.get("root_task_id") or ""),
        )
        if not chat_id or int(task.get("chat_id") or 0) == int(chat_id):
            return ""
        name = next(
            (
                str(project.get("name") or "").strip()
                for project in list_projects(_pathlib.Path(DATA_DIR))
                if int(project.get("chat_id") or 0) == int(chat_id)
            ),
            "",
        )
        return f" Full result in the '{name}' project thread." if name else " Full result in the project thread."
    except Exception:
        return ""
