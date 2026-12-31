"""Isolated drives and patch artifacts for CLI/workspace runs; the gateway owns transport."""

from __future__ import annotations

import copy
import io
import json
import logging
import os
import pathlib
import shutil
import subprocess  # noqa: F401
import tempfile  # noqa: F401
import threading  # noqa: F401
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from typing import Any, BinaryIO, Dict, Iterable, List, Literal, Optional, Sequence, Tuple  # noqa: F401
from uuid import uuid4

from ouroboros.artifact_storage import compress_in_place
from ouroboros.contracts.task_constraint import normalize_task_constraint  # noqa: F401
from ouroboros.post_task_checkpoint import (
    canonical_keeps_replica_ending, project_replica_task_result_fields, replica_attempt_matches,
)
from ouroboros.delegate_named_evidence import published_workspace_evidence
from ouroboros.history_retention import _with_late, build_memory_export, has_readable_memory_export, recovery_memory_export
from ouroboros.workspace_file_outputs import UNAPPLIED_FILE_ARTIFACT, _directory_direct_artifacts, share_earlier_saves
from ouroboros.task_results import (
    STATUS_RUNNING, cancellation_blocks_child_result, load_task_result, task_result_ended as _ended,
    terminal_source_present, validate_task_id, write_task_result,
)
from ouroboros.terminal_time import accept_resume_notice, held_result, refused_resume, split_attempt_fields, split_handoff_displaced
from ouroboros.utils import atomic_write_json, utc_now_iso
from ouroboros.headless_status import (  # noqa: F401
    ARTIFACT_STATUS_FAILED, ARTIFACT_STATUS_FINALIZING, ARTIFACT_STATUS_MISSING, ARTIFACT_STATUS_PENDING,
    ARTIFACT_STATUS_READY, ARTIFACT_STATUS_READY_NO_CHANGES, ARTIFACT_STATUS_READY_WITH_CHANGES,
    ARTIFACT_TERMINAL_STATUSES, _ARTIFACT_LIFECYCLE_FIELDS, _FINAL_STATUSES, _LOCAL_READONLY_SUBAGENT_MODE,
)
from ouroboros.workspace_patch_capture import (  # noqa: F401
    SCRATCH_MANIFEST_NAME, _GIT_UNBORN_HEAD, _acting_constraint_from_task, _append_git_output, _empty_patch_manifest,
    _git_bytes, _git_empty_tree_oid, _git_path_list, _git_stdout, _looks_like_git_oid,
    _preflight_head_from_task, _preflight_head_present, _untracked_blob_exclude_reason, _workspace_patch_base,
    _write_patch_separator, build_workspace_patch, pem_private_key_reason, untracked_capture_veto_reason,
    write_workspace_patch_artifacts,
)

log = logging.getLogger(__name__)


class _RefPublicationChanged(Exception):
    """Retry preparation outside the result lock against the new CURRENT refs."""


ARTIFACTS_DIR = pathlib.Path("task_results") / "artifacts"

# Drive retention lives in ``drive_pruning``; the facade keeps its public names.
from ouroboros.drive_pruning import (  # noqa: F401
    DRIVE_SETTLEMENTS_PER_PASS, HEADLESS_TASKS_DIR, TASK_DRIVES_DIR, drive_candidates, prune_headless_task_drives,
    prune_task_drives, prune_task_trees, remove_subagent_task_drive,
)


def task_state_dir(drive_root: pathlib.Path, task_id: str) -> pathlib.Path:
    return pathlib.Path(drive_root) / HEADLESS_TASKS_DIR / validate_task_id(task_id)


def task_artifacts_dir(drive_root: pathlib.Path, task_id: str, *, create: bool = True) -> pathlib.Path:
    path = pathlib.Path(drive_root) / ARTIFACTS_DIR / validate_task_id(task_id)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def write_workspace_preflight_artifact(
    parent_drive_root: pathlib.Path,
    task_id: str,
    preflight: Dict[str, Any],
) -> Dict[str, Any]:
    """Persist the full workspace preflight report as a task artifact."""

    artifact_dir = task_artifacts_dir(parent_drive_root, task_id)
    path = artifact_dir / "workspace_preflight.json"
    atomic_write_json(path, preflight, trailing_newline=True)
    raw = path.read_bytes() if path.exists() else b""
    return {
        "kind": "workspace_preflight",
        "name": "workspace_preflight.json",
        "path": str(path),
        "size": len(raw),
        "sha256": sha256(raw).hexdigest() if raw else "",
        "workspace_root": str(preflight.get("workspace_root") or ""),
    }


def prepare_task_drive(parent_drive_root: pathlib.Path, task_id: str, memory_mode: str,
                       project_id: str = "") -> Optional[pathlib.Path]:
    """Create a forked or empty execution drive; other modes keep the parent.

    Forks copy identity/world/registry and global knowledge except on Project
    tasks, which copy no knowledge file. Memory initializes empties. The drive's
    ``state/state.json`` is written last, after the seed: a drive it names is complete.
    """

    mode = str(memory_mode or "shared").strip().lower()
    if mode not in {"forked", "empty"}:
        return None

    task_id = validate_task_id(task_id)
    parent = pathlib.Path(parent_drive_root)
    child = task_state_dir(parent, task_id) / "data"
    child.mkdir(parents=True, exist_ok=True)
    for rel in ("memory", "logs", "state", "task_results"):
        (child / rel).mkdir(parents=True, exist_ok=True)
    if mode == "forked":
        _copy_stable_memory(parent, child, project_id=str(project_id or "").strip())
    atomic_write_json(
        child / "state" / "state.json",
        {
            "schema_version": 1,
            "headless_task_id": str(task_id),
            "memory_mode": mode,
            "created_at": utc_now_iso(),
        },
        trailing_newline=True,
    )
    from ouroboros.drive_pruning import record_drive_arrival

    record_drive_arrival(parent, parent / HEADLESS_TASKS_DIR, task_id)  # the settlement lap looks at it alone
    return child


def prepared_drive_mode(drive: pathlib.Path, task_id: str) -> Optional[str]:
    """``prepare_task_drive``'s own record of the complete drive it made for ``task_id``: its mode; "" when the
    record is unreadable or names another task or mode; ``None`` when none was written (no drive, or one whose
    preparation never finished)."""
    path = pathlib.Path(drive) / "state" / "state.json"
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    named = isinstance(state, dict) and state.get("headless_task_id") == task_id
    return state["memory_mode"] if named and state.get("memory_mode") in {"forked", "empty"} else ""


# How long a publisher waits for the task's custody lock before answering ``CustodyBusy``.
PUBLICATION_LOCK_SEC = 30.0


def adopt_child_drive(
    parent_drive_root: pathlib.Path, child_drive: pathlib.Path, task_id: str, *,
    task: Optional[Dict[str, Any]] = None, stop: Any = None, timeout_sec: Optional[float] = None, strict_source: bool = False,
) -> Optional[Dict[str, Any]]:
    """Copy back under custody; ``strict_source`` distinguishes absence from a refused result."""
    from ouroboros.observability import child_ref_promotion_scope
    from ouroboros.task_custody import CustodyBusy, publication_fence, task_custody_lock

    with child_ref_promotion_scope(), publication_fence(stop):
        if stop is not None and stop():
            raise CustodyBusy(f"adoption of {task_id} stopped")
        canonical_existing = load_task_result(parent_drive_root, task_id) or {}
        if cancellation_blocks_child_result(canonical_existing):
            return canonical_existing
        wait = PUBLICATION_LOCK_SEC if timeout_sec is None else max(0.05, min(PUBLICATION_LOCK_SEC, float(timeout_sec)))
        with task_custody_lock(parent_drive_root, task_id, timeout_sec=wait) as locked:
            if not locked:
                raise CustodyBusy(f"custody lock of {task_id} is held by another publisher")
            if stop is not None and stop():
                raise CustodyBusy(f"adoption of {task_id} stopped")
            canonical_existing = load_task_result(parent_drive_root, task_id) or {}
            if cancellation_blocks_child_result(canonical_existing):
                return canonical_existing  # cancelled while this publisher waited: the child's authority is declined
            return _copy_child_task_result_locked(parent_drive_root, task, task_id, canonical_existing,
                                                  child_drive, stop=stop, strict_source=strict_source)


def copy_child_task_result(parent_drive_root: pathlib.Path, task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Copy a child-drive task result back to the parent data root under the task's custody lock
    (``task_custody.task_custody_lock``) from the child read to the row write, so a settlement never moves
    the drive under a copy in flight; a settled (gone) drive publishes nothing; a busy lock is ``CustodyBusy``."""
    task_id = str(task.get("id") or "")
    if not task_id:
        return None
    canonical_existing = load_task_result(parent_drive_root, task_id) or {}
    # Cancellation is authoritative before any child-root read or artifact copy.
    if cancellation_blocks_child_result(canonical_existing):
        return canonical_existing
    child_drive = _child_drive_from_task(task)
    return None if child_drive is None else adopt_child_drive(parent_drive_root, child_drive, task_id, task=task)


def _terminal_source_basis(root, child, task, current, source, *, txn=None):
    """Stop and copy-back share the projected assignment and its patch (None for a displaced handoff)."""
    claim = {}
    if _ended(source) and not _ended(current) and (
            refused_resume(source) and held_result(current, root=root, fields=claim, replica=source)
            or split_handoff_displaced(root, child, task, current, source, txn=txn)):
        return current, None
    claim.update(split_attempt_fields(root, child, task, {**current, **claim} if claim else current, source, txn=txn))
    projected = {**current, **claim} if claim else current
    return (current, None) if claim and not replica_attempt_matches(projected, source) else (projected, claim)


def _copy_child_task_result_locked(parent_drive_root: pathlib.Path, task: Optional[Dict[str, Any]], task_id: str,
                                   canonical_existing: Dict[str, Any], child_drive: pathlib.Path,
                                   *, stop: Any = None, source: Optional[Dict[str, Any]] = None,
                                   startup=None, strict_source: bool = False) -> Optional[Dict[str, Any]]:
    from ouroboros.task_custody import CustodyBusy
    if stop is not None and stop():
        raise CustodyBusy(f"adoption of {task_id} stopped")
    child_result = source if source is not None else load_task_result(child_drive, task_id, strict=strict_source)
    if not isinstance(child_result, dict):
        return None
    dispatch, original = (None if startup is not None else task), canonical_existing
    canonical_existing, claim = _terminal_source_basis(parent_drive_root, child_drive, dispatch, canonical_existing, child_result)
    if claim is None:
        return canonical_existing
    if task is None:
        task = {**child_result, **canonical_existing, "id": task_id}
    own = replica_attempt_matches(canonical_existing, child_result)
    if (not own or _ended(child_result)) and not terminal_source_present(
            canonical_existing, child_result, root=parent_drive_root, task_id=task_id, producer=child_drive):
        return canonical_existing  # neither a foreign live row nor a retired ending adopts this drive
    late_source = child_result  # the unmodified child record a rejected ending keeps whole (never the prepared replica)
    # Adopt the answer and files now. History keeps its refs and drive until archive verification;
    # settlement places another attempt's files create-only.
    from ouroboros.history_retention import prepare_result_retention
    from ouroboros.outcomes import artifact_bundle_from_result
    from ouroboros.workspace_capture_result import (
        copied_replica_targets, current_capture_rows, keep_current_capture_on_repeat, read_replica, rebuild_artifact_bundle,
        replica_files_for_copyback, verify_replica_copyback,
    )

    capture_basis, targets = None, None
    if startup is not None and not (startup[0] or {}).get("capture_started"):
        _, producer = read_replica(parent_drive_root, task_id, canonical_existing, child_drive,
                                   lambda _drive, _task: child_result, startup=True)
        if producer is not None:
            staged, rows, held, targets = replica_files_for_copyback(
                parent_drive_root, task_id, child_result, producer, canonical_existing)
            child_result = {**child_result, "artifacts": rows}
            capture_basis = original, startup[0]  # compare the unprojected row again at commit
    if capture_basis is None and own:
        targets = copied_replica_targets(parent_drive_root, task_id, child_drive, canonical_existing, child_result)
    child_result, ref_promotion = prepare_result_retention(
        pathlib.Path(parent_drive_root), child_drive, task_id,
        child_result if own else {**child_result, "artifacts": []}, capture_targets=targets)
    if capture_basis is not None:
        verify_replica_copyback(parent_drive_root, task_id, staged, child_result)
    _publish_child_verification_receipts(parent_drive_root, task_id, child_drive)
    child_status = str(child_result.pop("status", None) or "completed")
    child_result.pop("task_id", None)
    child_result["child_ref_promotion"] = ref_promotion
    if isinstance(child_result.get("artifacts"), list):
        try:
            child_result["artifact_bundle"] = artifact_bundle_from_result(child_result)
        except Exception:
            child_result.pop("artifact_bundle", None)
    if child_status in _FINAL_STATUSES and task_requires_workspace_capture(task):
        if capture_basis is not None:
            child_result["artifacts"] = _merge_artifacts(held, child_result["artifacts"])
            child_result.update(_artifact_projection(child_result, {"artifact_status": child_result["artifact_status"]}))
            child_result.update(_preserve_memory_export(parent_drive_root, task_id, {**child_result, "id": task_id}, child_drive))
        elif (state := _artifact_state(canonical_existing)) in ARTIFACT_TERMINAL_STATUSES | {ARTIFACT_STATUS_PENDING, ARTIFACT_STATUS_FINALIZING}:
            incoming = list(child_result.get("artifacts") or [])
            has_history = any(row.get("kind") == "workspace_capture_history"
                              for row in canonical_existing.get("artifacts") or [])
            if (has_history or current_capture_rows(canonical_existing)
                    or (state == ARTIFACT_STATUS_MISSING and canonical_existing.get("artifact_error"))
                    or (native_capture_owner(parent_drive_root, task_id, _workspace_root_from_task(canonical_existing))
                        and any(row.get("kind") == "workspace_patch_manifest"
                                for row in canonical_existing.get("artifacts", [])))):
                incoming = keep_current_capture_on_repeat(parent_drive_root, canonical_existing, incoming)
            child_result["artifacts"] = _merge_artifacts(
                list(canonical_existing.get("artifacts") or []), incoming)
            child_result.update({key: canonical_existing[key] for key in _ARTIFACT_LIFECYCLE_FIELDS
                            if key in canonical_existing})
            if has_history:
                child_result["artifact_bundle"] = rebuild_artifact_bundle(child_result)
        else:
            child_result["artifact_status"] = ARTIFACT_STATUS_FINALIZING
        child_result["child_status"] = child_status

    return _retry_child_task_refs_locked(parent_drive_root, child_drive, task_id,
                                         replica={**child_result, "task_id": task_id, "status": child_status},
                                         stop=stop, late_source=late_source, capture_basis=capture_basis, dispatch=dispatch)


class _GenerationClosed(Exception):
    """The maintenance generation closed before this publication's commit."""


class LateResultRetentionFailed(Exception):
    """The rejected ending could not be archived; the drive stays unadopted and the winner's bundle unchanged."""


def retry_child_task_refs(parent: pathlib.Path, child: pathlib.Path, task_id: str,
                          *, replica: Optional[Dict[str, Any]] = None, stop: Any = None,
                          timeout_sec: Optional[float] = None) -> Dict[str, Any]:
    """One optimistic publisher for pending CURRENT refs and prepared copyback, under the task's custody
    lock (``CustodyBusy`` when held). ``stop()`` fences every file it promotes (``publication_fence``) and is
    re-asked at the commit: a closed generation starts no further write and returns CURRENT."""
    from ouroboros.task_custody import CustodyBusy, publication_fence, task_custody_lock

    wait = PUBLICATION_LOCK_SEC if timeout_sec is None else max(0.05, min(PUBLICATION_LOCK_SEC, float(timeout_sec)))
    with task_custody_lock(parent, task_id, timeout_sec=wait) as locked, publication_fence(stop):
        if not locked:
            raise CustodyBusy(f"custody lock of {task_id} is held by another publisher")
        return _retry_child_task_refs_locked(parent, child, task_id, replica=replica, stop=stop)


def _retry_child_task_refs_locked(parent: pathlib.Path, child: pathlib.Path, task_id: str,
                                  *, replica: Optional[Dict[str, Any]] = None, stop: Any = None,
                                  late_source: Optional[Dict[str, Any]] = None, capture_basis=None, dispatch=None) -> Dict[str, Any]:
    """Publish from CURRENT; copyback supplies the original row for retention, ref-only retry supplies neither row."""
    from ouroboros.confined_files import physical_path
    from ouroboros.observability import (
        _has_pending_ref_promotion,
        child_ref_promotion_scope, promote_child_task_ref_patch,
    )
    from ouroboros.task_custody import copied_child_drive
    from ouroboros.workspace_capture_result import restored_store_spellings
    with child_ref_promotion_scope():
        while True:
            source = load_task_result(parent, task_id, strict=True) or {}
            if stop is not None and stop():
                return source  # a closed generation starts no file promotion, not only no commit
            if replica is None and not source:
                raise ValueError("pending child-ref authority is missing")
            source, claim = _terminal_source_basis(parent, child, dispatch, source, late_source or replica)
            if claim is None:
                return source
            own = replica is None or replica_attempt_matches(source, replica)
            keeps_ending = replica is not None and own and canonical_keeps_replica_ending(source, replica)
            # Archive the exact original off-lock for this basis alone; the row transaction rechecks its rejection.
            late = None
            if _ended(late_source) and (keeps_ending or (not own and _ended(source))):
                from ouroboros.history_retention import retain_late_result

                try:
                    late = retain_late_result(parent, task_id, late_source)
                except Exception as exc:
                    raise LateResultRetentionFailed(exc) from exc
            if replica is None:
                if not _has_pending_ref_promotion(source.get("child_ref_promotion")):
                    return source
                patch = promote_child_task_ref_patch(parent, child, task_id, source)
                basis = {key: source.get(key) for key in patch}
            elif not own and not _ended(source):
                # another attempt's ending neither settles this live one nor adopts its drive
                return source
            else:
                locator = child
                # A repeat via a trusted alias must not replace the same drive's established locator.
                if (copied := copied_child_drive(source)) is not None and copied != child:
                    spellings = restored_store_spellings(parent)
                    if physical_path(spellings, copied) == physical_path(spellings, child):
                        locator = copied
                source = {**source, **project_replica_task_result_fields(source, replica)}
                review = source.get("review_projection")
                promotion = copy.deepcopy(replica["child_ref_promotion"])
                patch = {"child_ref_promotion": promotion, "headless_child_drive_root": str(locator)}
                if isinstance(review, dict):
                    patch["review_projection"] = review
                basis = {"review_projection": review}

            def project(current: dict, _incoming: dict) -> Optional[dict]:
                if stop is not None and stop():
                    raise _GenerationClosed()  # re-asked at the commit, not only before the walk
                if replica is not None and cancellation_blocks_child_result(current):
                    return None  # cancelled under the row lock: the child enriches nothing, not even by replica
                if claim:
                    current = {**current, **claim}  # accept_replica revalidates the handoff in this transaction
                if replica is not None and (replica_attempt_matches(current, replica) != own
                                            or (not own and not _ended(current))):
                    raise _RefPublicationChanged()  # the attempt or its end moved since this preparation
                if (replica is not None and own and canonical_keeps_replica_ending(current, replica)) != keeps_ending:
                    raise _RefPublicationChanged()  # the ending's clock and retention decision changed
                selected = {**current, **project_replica_task_result_fields(current, replica)} if replica is not None else current
                if {key: selected.get(key) for key in basis} != basis:
                    raise _RefPublicationChanged()
                if replica is None and all(key in current and current[key] == value for key, value in patch.items()):
                    return None  # an unchanged retry rewrites nothing: no fresh updated_at/mtime (#1305)
                kept = {"late_attempt_results": _with_late(current.get("late_attempt_results"), late)} if late else {}
                return {**(selected if replica is not None else {}), **patch, **kept, "status": selected["status"]}

            def accept_replica(txn, current, document):
                if _terminal_source_basis(parent, child, dispatch, current, late_source or replica, txn=txn)[1] != claim:
                    raise _RefPublicationChanged()
                if capture_basis is not None:
                    from ouroboros.task_custody import CustodyBusy

                    held, debt = capture_basis
                    if (not _same_startup_capture_owner(held, current)
                            or _startup_capture_state(held) != _startup_capture_state(current)
                            or txn.get_row("pending_drives", task_id) != debt):
                        raise CustodyBusy(f"replica capture owner changed for {task_id}")
                if own and not keeps_ending and _ended(replica):
                    from ouroboros.obligations import owe_project_letters

                    accept_resume_notice(txn, child, current, late_source or replica, document)
                    return owe_project_letters(txn, current, document, replica=late_source)
                return document

            # Only the worker's own clock is stamped over the projector's field; a foreign attempt's and a kept ending's stay their own.
            clock = {"ts": replica.get("ts", "")} if replica and own and not keeps_ending else {}
            try:
                return write_task_result(parent, task_id, source["status"], _field_projector=project,
                                         strict_existing_dict=True, _terminal_time_source=replica,
                                         _last_word=accept_replica if replica is not None else None,
                                         **clock)
            except _RefPublicationChanged:
                continue
            except _GenerationClosed:
                return source


def _child_result_adopted(child: pathlib.Path, result: Dict[str, Any]) -> bool:
    """The drive was taken by copy-back and the row answers for itself: its own ``result``, or the exact late result it
    kept of another attempt (``late_attempt_results``), never a fabricated empty answer."""
    from ouroboros.task_custody import copied_child_drive

    source = copied_child_drive(result)
    return (_ended(result) and ("result" in result or bool(result.get("late_attempt_results")))
            and source is not None and source.resolve(strict=False) == child.resolve(strict=False))


def terminal_task_files_ready(canonical_root: pathlib.Path, task: Dict[str, Any], result: Any) -> bool:
    """CURRENT readiness requires split adoption, not just a checkpoint; refs may still be pending."""
    task_id = str(task.get("id") or task.get("task_id") or "")
    if not _ended(result) or not task_id or str(result.get("task_id") or "") != task_id:
        return False
    if result.get("resume_notice") and task.get("_phase_generation", result.get("execution_handoff")) == result.get("execution_handoff"):
        return False  # this launch still owes the transfer, even on a restart after successful copy-back
    if cancellation_blocks_child_result(result):
        return True
    try:
        child = _child_drive_from_task(task)
        if child is not None and child.resolve(strict=False) != pathlib.Path(canonical_root).resolve(strict=False):
            if not _child_result_adopted(child, result):
                return False
    except (OSError, ValueError, RuntimeError):
        return False
    return not task_requires_workspace_capture(task) or (
        str(result.get("artifact_status") or "").strip().lower() in ARTIFACT_TERMINAL_STATUSES
    )


def _same_startup_capture_owner(before, after):
    """Compare two canonical reads. Only the separate replica check can authorize an ending."""
    from ouroboros.terminal_time import UNREADABLE_ATTEMPT, named_attempt, same_attempt_witness, task_attempt_witness

    marks = (row["admitted_dispatch_attempt"] for row in (before, after) if "admitted_dispatch_attempt" in row)
    return (named_attempt(before) is not UNREADABLE_ATTEMPT and all(type(n) is int and n > 0 for n in marks)
            and same_attempt_witness(task_attempt_witness(before), task_attempt_witness(after))
            and all(before.get(key) == after.get(key) for key in (
                "task_id", "execution_owner", "execution_handoff", "admitted_dispatch", "admitted_dispatch_attempt",
                "admitted_dispatch_mark", "drive_root", "child_drive_root"))
            and _workspace_root_from_task(before) == _workspace_root_from_task(after))


def _startup_capture_state(row):
    return ("result" in row, bool(row.get("late_attempt_results")), _workspace_capture_mode(row),
            *(row.get(key) for key in ("status", "child_status", "artifact_status", "artifact_error", "artifact_finalized_at",
              "workspace_capture_gap", "artifacts", "headless_child_drive_root", "child_ref_promotion",
              "native_capture_pending", "received_file_outputs")))


def _startup_child_drive(root, row, debt):
    """Recorded execution placement precedes copy-back, which can only locate an old source."""
    from ouroboros.confined_files import physical_path
    from ouroboros.workspace_capture_result import restored_store_spellings

    spellings = restored_store_spellings(root)
    canonical = spellings[0]
    if (debt or {}).get("execution_drive_root"):
        return physical_path(spellings, debt["execution_drive_root"])
    for source in (row, debt or {}):
        paths = {physical_path(spellings, source[key]) for key in ("child_drive_root", "drive_root") if source.get(key)}
        children = paths - {canonical}
        if len(children) > 1:
            raise ValueError("startup execution drive placement is ambiguous")
        if paths:
            return next(iter(children), canonical)
    locator = row.get("headless_child_drive_root")
    return physical_path(spellings, locator) if locator else None


def _workspace_capture_mode(row):
    from ouroboros.workspace_copies import copy_binding

    metadata = row.get("metadata") or {}
    metadata = metadata if isinstance(metadata, dict) else {}
    constraint = row.get("task_constraint") or metadata.get("task_constraint") or {}
    return (row.get("workspace_mode") or metadata.get("workspace_mode"),
            constraint.get("surface") if isinstance(constraint, dict) else "unknown", copy_binding(row))


def _startup_historical_materials(root, task_id, before_adoption, current, task, debt, *, retired_child=None):
    """Historical rows (possibly empty for a lost own source), or None to keep ordinary capture rules."""
    from ouroboros.obligations import explicit_capture_debt
    from ouroboros.task_custody import child_layout_owner, copied_child_drive
    from ouroboros.workspace_capture_result import legacy_workspace_materials

    if (explicit_capture_debt(debt) or not _ended(before_adoption) or current.get("status") not in {"completed", "failed"}
            or "result" not in before_adoption or any(current.get(key) for key in (
                "artifact_error", "artifact_finalized_at", "native_capture_pending", "received_file_outputs"))
            or any(row.get("kind") in _CAPTURE_KINDS | {"workspace_capture_history"} for row in current.get("artifacts") or [])):
        return None
    state = _artifact_state(current)
    if state and not (state == ARTIFACT_STATUS_FINALIZING and copied_child_drive(current) is not None
                      and current.get("child_status") == current.get("status")):
        return None  # a pending/reopened row, or finalizing without a proven adoption, still owes its capture
    mode, surface, binding = _workspace_capture_mode(task)
    workspace = _workspace_root_from_task(task)
    if not workspace or binding or not (surface == "external_workspace" or not surface and mode in {"external", "external_workspace"}):
        return None
    rows = legacy_workspace_materials(root, task_artifacts_dir(root, task_id, create=False), workspace, current)
    if rows:
        return rows
    # Only the accepted own ending can disclose a gap. An ambiguous legacy row cannot pay
    # a capture debt, but it does not contradict the independently established loss of the source.
    lost_source = (retired_child is not None and state == ARTIFACT_STATUS_FINALIZING
                   and not current.get("late_attempt_results")
                   and current["child_ref_promotion"]["status"] == "complete"
                   and child_layout_owner(retired_child.relative_to(root.resolve()).parts) == task_id)
    return [] if lost_source else None


def prepare_terminal_task_files(canonical_root: pathlib.Path, task: Dict[str, Any], *,
                                startup_result: Optional[Dict[str, Any]] = None, startup_debt=None,
                                source_recovery: Literal["terminal", "terminal_or_absent", "absent_only"] = "terminal") -> Dict[str, Any]:
    """Finish one file-save attempt without turning an I/O failure into a worker crash.

    ``terminal_source_present`` is True after a strict terminal read, False for absent/nonterminal or another attempt's
    end beside a live row, None for unknown. Re-read CURRENT; pending refs stay held. A later write error keeps the
    observation and stamps only that attempt, never over Stop. Boot locks before re-read and retains debt on errors.
    Stop can confirm absence; without an attempt witness, ``absent_only`` needs no row at all and never adopts one.
    """
    task_id = str(task.get("id") or task.get("task_id") or "")
    report: Dict[str, Any] = {"task_id": task_id, "result": None, "error": "", "terminal_source_present": None}
    own_source, observed = False, {}  # whether the settled source read is this row's own attempt's, and the row read beside it
    from ouroboros import store
    from ouroboros.confined_files import physical_path
    from ouroboros.task_custody import CustodyBusy, child_layout_owner, task_custody_lock
    from ouroboros.install_identity import StoreForeign, require_owned_root
    from ouroboros.obligations import capture_gap_owes_debt, drive_finished
    from ouroboros.startup_task_files import child_drive_absent, retired_first_capture, unplaced_capture_has_child_result
    from ouroboros.store_access import published_transactions
    from ouroboros.store_import import legacy_child_result_present
    from ouroboros.terminal_time import task_attempt_witness
    from ouroboros.workspace_capture_result import read_replica, restored_store_spellings

    try:
        root = require_owned_root(canonical_root)
        child = _child_drive_from_task(task)
        startup = startup_result is not None
        if startup and child is not None:
            spellings = restored_store_spellings(canonical_root)
            child = physical_path(spellings, child)
            child = None if child == spellings[0] else child  # canonical is not a separate producer
        if child is not None and not startup:
            require_owned_root(child)
        with (task_custody_lock(root, task_id, timeout_sec=PUBLICATION_LOCK_SEC) if startup else nullcontext(True)) as held:
            if not held:
                raise CustodyBusy(f"custody lock of {task_id} is held by another publisher")
            current = load_task_result(root, task_id, strict=True) or {}
            if startup:
                from ouroboros import store

                with store.open_store(root, write=False) as txn:
                    debt = txn.get_row("pending_drives", task_id)
                    # A publisher that won custody may have marked and paid the same obligation.
                    paid_while_waiting = (startup_debt is not None and debt == {**startup_debt, "capture_started": True,
                                              "capture_attempt": task_attempt_witness(current)}
                                          and _artifact_state(current) in ARTIFACT_TERMINAL_STATUSES
                                          and _same_startup_capture_owner(startup_result, current))
                    if debt != startup_debt and not paid_while_waiting:
                        raise CustodyBusy(f"explicit file-save debt changed for {task_id}")
                    startup_debt = debt
            cancelled = cancellation_blocks_child_result(current)
            if startup and not cancelled and (not _same_startup_capture_owner(startup_result, current)
                    or _ended(startup_result) and not _ended(current)):
                raise CustodyBusy(f"startup capture owner changed for {task_id}")
            if startup and capture_gap_owes_debt(current, startup_debt):
                raise CustodyBusy(f"historical files do not settle the current capture debt of {task_id}")
            child_missing = startup and child is not None and not cancelled and child_drive_absent(canonical_root, child, task_id)
            if startup and child is not None and not cancelled and not child_missing:
                require_owned_root(child)
            adopted = not cancelled and child is not None and _child_result_adopted(child, current)
            source = current
            if child is not None and not cancelled and (not adopted
                    or startup and _artifact_state(current) not in ARTIFACT_TERMINAL_STATUSES):
                with published_transactions() if source_recovery != "terminal" else nullcontext():
                    source = (current if adopted else None) if child_missing else load_task_result(child, task_id, strict=True)
            basis, claim = _terminal_source_basis(root, child, None if startup else task, current, source)
            report["terminal_source_present"] = claim is not None and terminal_source_present(
                basis, source, root=canonical_root, task_id=task_id, producer=None if source is current else child)
            observed, own_source = basis or source, replica_attempt_matches(basis or source, source)
            if source_recovery == "absent_only" or not report["terminal_source_present"]:
                if (source_recovery != "terminal" and startup and child is not None and not child_missing and source is not current
                        and (source is None or source_recovery == "terminal_or_absent"
                             and own_source and source["status"] in {"scheduled", "running"})
                        and not legacy_child_result_present(root, child, task_id)):
                    return {**report, "terminal_source_absent": True}
                raise ValueError("terminal task source is missing, not settled or no longer current")
            copied_now = published_at_boot = False
            if child is not None and not cancelled and (not adopted or (
                    startup and source is not current and not (startup_debt or {}).get("capture_started")
                    and read_replica(canonical_root, task_id, current, child, lambda *_: source, startup=True)[1] is not None)):
                if startup:
                    from ouroboros.observability import child_ref_promotion_scope
                    with child_ref_promotion_scope():
                        current = _copy_child_task_result_locked(canonical_root, task, task_id, current, child,
                                                                 source=source, startup=(startup_debt,)) or current
                    copied_now = _child_result_adopted(child, current)
                else:
                    current = copy_child_task_result(root, {**task, "id": task_id}) or current
            if not _ended(current):
                raise ValueError("terminal task result is missing or not settled")
            if current.get("resume_notice"):
                from ouroboros.terminal_outbox import transfer_resume_notice

                current = transfer_resume_notice(root, None if startup else task, current, report)
            capture_task = task
            if startup and not cancelled and isinstance(source, dict):
                capture_task = {**(source if own_source else {}), **current, "id": task_id}
                if child is not None:
                    capture_task["drive_root"] = str(child)
            memory_export = (child is not None and _workspace_root_from_task(capture_task) is None
                             and not task_is_readonly_subagent(capture_task))
            capture_workspace = task_requires_workspace_capture(capture_task)
            if (not cancelled and (capture_workspace or memory_export)
                    and _artifact_state(current) not in ARTIFACT_TERMINAL_STATUSES):
                if startup:
                    selected = _startup_child_drive(canonical_root, current, startup_debt)
                    if (not own_source or not replica_attempt_matches(current, source)
                            or (selected is not None and selected != (child or root))):
                        raise CustodyBusy(f"startup capture source is not the canonical attempt of {task_id}")
                    if child is None and selected is None and unplaced_capture_has_child_result(root, task_id):
                        raise CustodyBusy(f"unplaced child result prevents canonical capture of {task_id}")
                    retired = child if child_missing and not retired_first_capture(root, task_id, current, startup_debt) else None
                    history = _startup_historical_materials(pathlib.Path(canonical_root), task_id, startup_result,
                                                           current, capture_task, startup_debt, retired_child=retired)
                    if retired is not None and history is None:
                        return {**report, "reason_code": "retired_capture_source_unproven", "error": "No verified retired capture source."}
                    artifacts = _finalize_task_artifacts_locked(root, capture_task, task_id, startup_result=current,
                        historical=history, startup_child=None if child_missing else child, startup_debt=startup_debt,
                        export_source=source, refresh_swarm=not copied_now, retired_first=child_missing and history is None)
                    # That writer pays the debt atomically with its workspace rows. A Stop before any
                    # materialization returns no rows; it still needs the separate staleness-checked retirement below.
                    published_at_boot = capture_workspace and (history is not None or bool(artifacts))
                else:
                    finalize_task_artifacts(root, {**task, "id": task_id})
            result = load_task_result(root, task_id, strict=True)
            if startup and not cancellation_blocks_child_result(result) and not _same_startup_capture_owner(current, result or {}):
                raise CustodyBusy(f"startup capture owner changed before retiring {task_id}")
            report["result"] = result
            selected_task = {**capture_task, "drive_root": str(child or root)} if startup else task
            if ((not published_at_boot or cancellation_blocks_child_result(result))
                    and not drive_finished(root, selected_task, report["result"],
                    recheck=startup, expected_debt=startup_debt) and startup):
                raise CustodyBusy(f"startup capture has no current terminal file receipt for {task_id}")
            if (child is not None and not child_missing and child.resolve(strict=False) != root.resolve(strict=False)
                    and (not startup or not cancelled and child_layout_owner(child.relative_to(root).parts) == task_id)):
                shutil.rmtree(child / "state" / "code_intel", ignore_errors=True)  # a retry's inherited inventory stays
    except StoreForeign as exc:
        report.update(error=str(exc), reason_code=exc.reason, reason_detail=str(exc))
        log.warning("Terminal file preparation for %s refused: %s", task_id, exc)
    except CustodyBusy as exc:
        # Another publisher (a settlement or copy-back) holds the store: the next attempt
        # completes the same work; nothing failed and no failure is stamped.
        report["error"] = f"CustodyBusy: {exc}"
        log.warning("Terminal file preparation for %s waits: %s", task_id, exc)
    except store.StoreBusy as exc:
        # A transient result-store lock during terminal capture (#6782): the capture is not
        # failed. The failing call is a store write/read (``write_task_result`` through
        # ``task_store.patch_document``/``store.update_task`` into ``store.open_store``); the
        # row keeps its recoverable artifact state and the next preparation attempt completes
        # the same capture on the same retained copy. No failure is stamped.
        report["error"] = f"StoreBusy: {exc}"
        report["reason_code"] = "store_busy"
        log.warning("Terminal file preparation for %s waits on the busy result store: %s", task_id, exc)
    except Exception as exc:
        from ouroboros.observability import redact_projection

        report["error"] = str(redact_projection(f"{type(exc).__name__}: {exc}").value)
        log.warning("Terminal file preparation failed for %s: %s", task_id, report["error"])
        if isinstance(exc, LateResultRetentionFailed):
            report["reason_code"] = "late_result_retention_failed"
            return report
        # Only the attempt whose own settled source was read may take a file failure.
        # Boot never settles debt from an unexpected publication/read failure. The capture writer
        # still publishes its own typed failure when the capture failed and the store can record it.
        if startup_result is not None or report["terminal_source_present"] is not True or not own_source:
            return report
        try:
            existing = load_task_result(canonical_root, task_id, strict=True)
            if existing:
                fields = dict(artifact_status=ARTIFACT_STATUS_FAILED, artifact_error=report["error"],
                              artifact_finalized_at=utc_now_iso())
                def stamp(live: Dict[str, Any], _incoming: Dict[str, Any]) -> Optional[Dict[str, Any]]:
                    # Under lock, stamp only this attempt. Until adoption a refused Resume still belongs to its pause.
                    if (not live or cancellation_blocks_child_result(live) or not replica_attempt_matches(live, observed)
                            or "budget_pause" in claim and not _ended(live)):
                        return None
                    return {**_artifact_projection(live, fields), "status": live["status"]}

                report["result"] = write_task_result(  # the live row's bundle and outcome axis take the failure
                    canonical_root, task_id, existing["status"], strict_existing_dict=True, **fields,
                    _field_projector=stamp, _last_word=lambda t, r, d: None if _terminal_source_basis(root, child, task, r, source, txn=t)[1] is None else d)
        except Exception:
            log.warning("Terminal file failure could not be persisted for %s", task_id, exc_info=True)
    return report


def _publish_child_verification_receipts(
    parent_drive_root: pathlib.Path, task_id: str, child_drive: pathlib.Path
) -> None:
    """Union child verification receipts with canonical delegation_zero_run rows.
    Exact-row dedup makes re-entry idempotent; failures log without blocking."""
    try:
        from ouroboros.outcome_receipt_store import publish_verification_receipt_union

        publish_verification_receipt_union(
            parent_drive_root, task_id, child_drive,
        )
    except Exception:
        log.warning("Failed to publish child receipts for task %s", task_id, exc_info=True)


def _copy_child_artifacts_to_parent(
    parent_drive_root: pathlib.Path, task_id: str,
    child_drive: pathlib.Path, artifacts: List[Dict[str, Any]],
    *, promotion: Dict[str, Any] | None = None, capture_targets=None,
) -> List[Dict[str, Any]]:
    """Copy back at child-store relpaths. Editable files keep their prior version; returned and historical capture
    addresses are not replaced. A failure keeps the row and its fact (``history_retention.record_failed_copy``)."""
    from ouroboros import artifacts as files
    from ouroboros.confined_files import lexical_relative, physical_path
    from ouroboros.delegate_folder_results import free_beside, returned_file_home
    from ouroboros.history_retention import record_failed_copy
    from ouroboros.outcome_receipt_store import is_verification_receipts_path
    from ouroboros.payload_release_state import copyback_collision_path, read_release_state, released_publication_row
    from ouroboros.task_custody import _collision
    from ouroboros.workspace_capture_result import (
        capture_reservations, copy_replica_member, current_capture_matches, history_matches_bytes, restored_store_spellings,
    )

    spellings = restored_store_spellings(parent_drive_root)
    parent_dir = task_artifacts_dir(spellings[0], task_id)
    parent_base = parent_dir.resolve(strict=False)
    releases = read_release_state(parent_drive_root, task_id)
    earlier = capture_reservations(parent_base, releases.document, spellings)
    child_base = task_artifacts_dir(child_drive, task_id, create=False).resolve(strict=False)
    rebased: List[Dict[str, Any]] = []
    for artifact in artifacts:
        item = dict(artifact)
        raw_path = str(item.get("path") or "").strip()
        if not raw_path:
            rebased.append(item)
            continue
        if item.get("kind") == "workspace_capture_history" and not lexical_relative(child_base, raw_path, spellings):
            rebased.append(item)  # neither a canonical reservation nor an unbound history path is a copy source
            continue
        source = src = (child_drive / raw_path).resolve(strict=False)  # an absolute path stands as it is
        if is_verification_receipts_path(child_drive, task_id, src):
            # Receipt union has its own locked writer; never replace its rows.
            continue
        expected = item if item.get("immutable") else None
        dest = (src if src.is_relative_to(parent_base) else
                parent_dir / (src.relative_to(child_base) if src.is_relative_to(child_base) else src.name))
        canonical_candidate = dest
        try:
            if capture_address := (capture_targets or {}).get(raw_path):
                dest = parent_base / capture_address
                measured = copy_replica_member(physical_path(spellings, raw_path), dest, item,
                                               earlier(capture_address)[1], releases)
                rebased.append({**item, **measured, "path": str(dest),
                                **({"relpath": capture_address} if "/" in capture_address else {})})
                continue
            reserved, prior = earlier(lexical_relative(parent_base, dest.absolute(), spellings))
            if current_capture_matches(prior, item):
                # Share the ordinary immutable copy/read-back; do not re-label these bytes as a later capture.
                item, expected, prior = prior.copy(), prior, None
            if not prior and dest != src and (home := returned_file_home(parent_dir, dest, src, item, releases)):
                dest, src = home  # src is dest where that name holds these very bytes: nothing to copy
                item["name"] = dest.name
            if settled := released_publication_row(releases, src, dest, item):
                rebased.append(prior if prior and settled.get("path") == prior["path"] else settled)
                continue
            if prior:
                if dest == src:
                    rebased.append(prior)  # already the canonical row
                    continue
                expected = files.stream_artifact_file(src, expected=expected)
                beside = _collision(parent_base / reserved, expected["sha256"])
                if settled := released_publication_row(releases, src, beside, {**item, **expected, "immutable": True}):
                    rebased.append(settled)
                    continue
                dest, src = free_beside(beside, src, own=expected)
                item.update(name=dest.name, immutable=True)
            elif dest != src and expected is not None and dest.exists() and dest.resolve(strict=False) != src:
                try:
                    files.stream_artifact_file(dest, expected=item)
                    src = dest  # Exact canonical bytes already survive this copy-back.
                except OSError:  # beside it, never over another file there
                    dest, src = free_beside(copyback_collision_path(src, dest), src, item)
            rel = dest.resolve(strict=False).relative_to(parent_base).as_posix()
            if (final_rel := releases.address(rel)) in releases.pending or final_rel in releases.released:
                raise OSError("payload_release_pending" if final_rel in releases.pending else "released_path_conflict")
            if (saved := earlier(rel)[1]) and saved is not expected:
                # The collision helper has checked both copies and returned the destination itself.
                if prior and dest == src and history_matches_bytes(saved, expected):
                    rebased.append(saved)
                    continue
                raise OSError("historical_capture_address_conflict")
            if dest == src and item.get("sha256") and not os.path.lexists(dest):  # carried once, and gone from here since
                own = task_artifacts_dir(child_drive.resolve(), task_id, create=False) / rel  # through no link
                if own.is_file() and own.resolve() == own:
                    src, expected = own, item  # the child's copy, if it holds these very bytes
            if expected is None and dest != src and dest.is_file() and not dest.is_symlink():
                files._archive_previous_artifact_version(pathlib.Path(parent_drive_root), task_id, dest, src)
            measured = files.copy_artifact_file(src, dest, expected=expected, exclusive=dest != canonical_candidate)
        except OSError as exc:
            item.update(copy_status="failed", copy_error=f"{type(exc).__name__}: {exc}")
            if promotion is not None:
                record_failed_copy(promotion, item, exc, source=source, dest=dest, canonical=canonical_candidate,
                                   mismatch=expected is not None and isinstance(exc, files.ArtifactIdentityError))
            rebased.append(item)
            continue
        item.pop("copy_status", None)
        item.pop("copy_error", None)
        item.update(path=str(dest), name=str(item.get("name") or dest.name), **measured)
        relpath = dest.resolve(strict=False).relative_to(parent_base).as_posix()
        item.update({"relpath": relpath} if "/" in relpath else {})
        rebased.append(item)
    return rebased


def task_is_readonly_subagent(task: Dict[str, Any]) -> bool:
    """The shared completion/reaper exception: readonly children need no artifacts."""
    if not isinstance(task, dict):
        return False
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    task_constraint = task.get("task_constraint") if isinstance(task.get("task_constraint"), dict) else {}
    if not task_constraint and isinstance(metadata.get("task_constraint"), dict):
        task_constraint = metadata.get("task_constraint") or {}
    return (
        str(task.get("delegation_role") or metadata.get("delegation_role") or "") == "subagent"
        and str(task_constraint.get("mode") or "") == _LOCAL_READONLY_SUBAGENT_MODE
    )


def task_requires_workspace_capture(task: Dict[str, Any]) -> bool:
    """Capture applicability shared by completion, preparation and status readers.

    The actual execution owner wins over historical direct/Presence origin.
    Source verification, cancellation and split-result adoption precede this test. Never admitted: nothing to capture.
    """
    from ouroboros.task_carrier import conversation_origin

    return (task.get("admission_outcome") != "never_admitted" and _workspace_root_from_task(task) is not None
            and not task_is_readonly_subagent(task) and not conversation_origin(task))


def _build_deliverable_manifest(
    workspace_root: pathlib.Path, task_id: str, project_id: str
) -> Dict[str, Any]:
    """List genesis outputs with streamed hashes, junk excluded, symlinks unfollowed.
    Read/change gaps are disclosed, not delivery failures; actual copies stay strict.
    """
    from ouroboros.artifacts import stream_artifact_file
    from ouroboros.store import is_wal_index
    from ouroboros.workspace_patch_rules import standing_store_reason

    contents: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []  # a tool's own folder, unopened; a WAL index: shared memory never read
    def failed(exc: OSError) -> None:
        path = pathlib.Path(exc.filename) if exc.filename else workspace_root
        contents.append({"rel": path.relative_to(workspace_root).as_posix(), "type": "directory",
                         "status": "unavailable", "error": f"{type(exc).__name__}: {exc}"})
    for root, dirs, files in os.walk(workspace_root, onerror=failed):
        stores = {name: standing_store_reason(workspace_root, pathlib.Path(root) / name) for name in dirs if name != ".git"}
        excluded.extend({"rel": (pathlib.Path(root) / name).relative_to(workspace_root).as_posix(), "type": "directory",
                         "reason": why} for name, why in sorted(stores.items()) if why)
        dirs[:] = sorted(name for name, why in stores.items() if not why)
        for fname in sorted(files):
            fpath = pathlib.Path(root) / fname
            entry = {"rel": fpath.relative_to(workspace_root).as_posix()}
            if is_wal_index(fpath):
                excluded.append({**entry, "reason": "SQLite WAL index"})
                continue
            try:
                if fpath.is_symlink():
                    entry.update(symlink=True, sha256="")
                else:
                    entry.update(stream_artifact_file(fpath))
            except OSError as exc:
                entry.update(status="unavailable", error=f"{type(exc).__name__}: {exc}")
            contents.append(entry)
    gap_count = sum(item.get("status") == "unavailable" for item in contents)
    return {
        "schema_version": 1, "task_id": task_id, "project_id": project_id,
        "project_root": str(workspace_root), "created_at": utc_now_iso(),
        "file_count": sum(item.get("type") != "directory" for item in contents),
        "complete": gap_count == 0, "gap_count": gap_count,
        "truncated": False, "contents": contents, **({"excluded": excluded} if excluded else {}),
    }


def _file_artifact(kind: str, path: pathlib.Path, **facts: Any) -> Dict[str, Any]:
    """One row shape for an artifact written straight into the task artifact dir, measured by the one
    owner as published: retaining the same bytes changes no identity (#1969); producer facts stay."""
    from ouroboros.artifacts import stream_artifact_file
    return {"kind": kind, "name": path.name, "path": str(path), **stream_artifact_file(path), **facts}


def _memory_export_artifact(directory, payload, task, *, fsync=False, staging=None):
    path = directory / "memory_export.json"
    atomic_write_json(staging or path, payload, trailing_newline=True, fsync=fsync)
    compress_in_place(staging or path)  # before it is measured, as a patch is
    row = _file_artifact("memory_export", staging or path, memory_mode=str(task.get("memory_mode") or ""))
    return {**row, "path": str(path), "name": path.name}


def _preserve_memory_export(root, task_id, result, child):
    """An adopted capture needs its missing export, not a second workspace capture."""
    from ouroboros.artifacts import merge_artifact_records

    base = task_artifacts_dir(root, task_id)
    previous = result.get("artifacts") or []
    if has_readable_memory_export(root, base, previous):
        return {}
    export, error = recovery_memory_export(base, child, {**result, "id": task_id}, source=result)
    if not error:
        previous = _capture_history(previous, {"memory_export"})
    fields = {"artifacts": merge_artifact_records(previous, [export]), "artifact_status": result["artifact_status"]}
    return _artifact_projection(result, fields)


def finalize_task_artifacts(parent_drive_root: pathlib.Path, task: Dict[str, Any],
                            *, lock_timeout_sec: Optional[float] = None) -> List[Dict[str, Any]]:
    """Publish under the custody lock shared by copy-back, ref retry, settlement and mailbox cleanup.
    Publishers never place/list one task's files concurrently; an exhausted lock budget is ``CustodyBusy``."""
    from ouroboros.task_custody import CustodyBusy, task_custody_lock

    task_id = str(task.get("id") or "")
    if not task_id:
        return []
    budget = PUBLICATION_LOCK_SEC if lock_timeout_sec is None else lock_timeout_sec
    with task_custody_lock(parent_drive_root, task_id, timeout_sec=budget) as locked:
        if not locked:
            raise CustodyBusy(f"custody lock of {task_id} is held by another publisher")
        return _finalize_task_artifacts_locked(parent_drive_root, task, task_id)


def _finalize_task_artifacts_locked(parent_drive_root: pathlib.Path, task: Dict[str, Any], task_id: str,
                                    *, late: bool = False, startup_result=None, historical=None, startup_child=None,
                                    startup_debt=None, export_source=None, refresh_swarm: bool = True,
                                    retired_first: bool = False) -> List[Dict[str, Any]]:
    from ouroboros.headless_status import CAPTURE_GAP_RETIRED_SOURCE
    from ouroboros.obligations import capture_gap_keeps_debt, drive_capture_started
    from ouroboros.task_custody import CustodyBusy

    startup = startup_result is not None
    history_gap = historical is not None
    lost_source = history_gap and not historical
    ready_task = task  # the selected source address, not a drive spelling overlaid by the result
    artifacts: List[Dict[str, Any]] = []
    existing = load_task_result(parent_drive_root, task_id, strict=startup) or {}
    # A cancellation latch wins before artifact creation or surviving-root reads.
    if cancellation_blocks_child_result(existing):
        return artifacts
    if startup and (not _same_startup_capture_owner(startup_result, existing)
                    or _startup_capture_state(startup_result) != _startup_capture_state(existing)):
        raise CustodyBusy(f"startup capture changed before materializing {task_id}")
    task = {**task, **existing, "id": task_id}
    if not history_gap:
        _in_place_capture_inputs(parent_drive_root, task)
    existing = load_task_result(parent_drive_root, task_id, strict=startup) or ({} if startup else existing)
    if cancellation_blocks_child_result(existing):
        return artifacts
    if startup and (not _same_startup_capture_owner(startup_result, existing)
                    or existing.get("status") != startup_result.get("status")
                    or history_gap and _startup_capture_state(startup_result) != _startup_capture_state(existing)):
        raise CustodyBusy(f"startup capture owner changed for {task_id}")
    capture_basis = existing if startup else None
    task = {**task, **existing, "id": task_id}
    blockers = _native_capture_blockers(parent_drive_root, existing)
    artifact_base = task_artifacts_dir(parent_drive_root, task_id)
    workspace_root = _workspace_root_from_task(task)
    native = bool(native_capture_owner(parent_drive_root, task_id, workspace_root))
    # A settled, unversioned capture without recovery evidence may still refresh at the base (#3248, #5129).
    rows = existing.get("artifacts") or []
    manifests = [row for row in rows if row.get("kind") == "workspace_patch_manifest"]
    fixed = artifact_base.resolve() / "workspace_patch.json"
    in_place = (not (startup or native or history_gap) and existing.get("status") in _FINAL_STATUSES
                and _artifact_state(existing) in ARTIFACT_TERMINAL_STATUSES
                and not any(row.get("kind") == UNAPPLIED_FILE_ARTIFACT for row in rows)
                and len(manifests) == 1 and pathlib.Path(str(manifests[0].get("path") or "")).resolve() == fixed)
    if in_place:
        from ouroboros.confined_files import confined_directory
        from ouroboros.workspace_capture_result import checked_bytes
        from ouroboros.workspace_patch_rules import unapplied_file_rows

        try:
            with confined_directory(fixed.parent) as held, held.open_for_read(fixed.name)[0] as source:
                prior_manifest = json.loads(checked_bytes(source.read(), manifests[0]))
            in_place = isinstance(prior_manifest, dict) and not any(unapplied_file_rows(prior_manifest))
        except (OSError, ValueError, TypeError):
            in_place = False  # unreadable evidence is not permission to overwrite it
    # A first capture still owed after retirement must not overwrite unbound pre-manifest bytes.
    artifact_dir = (artifact_base if history_gap or in_place else
                    _capture_version_dir(artifact_base, existing, force_version=retired_first))
    versioned = history_gap or native or artifact_dir != artifact_base
    status = str(existing.get("status") or "completed")
    artifact_status = ARTIFACT_STATUS_MISSING if history_gap else ARTIFACT_STATUS_READY
    artifact_error = ("The task's execution files are no longer available. The shared folder was not captured again."
                      if lost_source else "The earlier capture could not be linked to this run. The shared folder was not "
                      "captured again. Earlier files may be incomplete." if history_gap else "")
    recorded_capture = False
    if history_gap:
        artifacts.extend(historical)
    elif workspace_root is not None:
        def record_capture(txn, current, document):
            nonlocal recorded_capture, artifact_dir, versioned
            if drive_capture_started(txn, task_id, current) and artifact_dir == artifact_base:
                artifact_dir, versioned = artifact_base / "captures" / uuid4().hex, True
            recorded_capture = True
            return document

        if startup:
            from ouroboros import store

            # Write actual debt before file effects, without a second result/receipt fold.
            with store.open_store(parent_drive_root, write=True) as txn:
                live = txn.load(task_id) or {}
                if (not _same_startup_capture_owner(capture_basis, live)
                        or _startup_capture_state(capture_basis) != _startup_capture_state(live)
                        or txn.get_row("pending_drives", task_id) != startup_debt):
                    raise CustodyBusy(f"startup capture changed before beginning {task_id}")
                if drive_capture_started(txn, task_id, live) and artifact_dir == artifact_base:
                    artifact_dir, versioned = artifact_base / "captures" / uuid4().hex, True
                startup_debt = txn.get_row("pending_drives", task_id)
        if not late and not blockers and not startup:
            write_task_result(parent_drive_root, task_id, status, artifact_status=ARTIFACT_STATUS_FINALIZING,
                              _last_word=record_capture)
        try:
            if blockers:
                manifest = _empty_patch_manifest(workspace_root, status=ARTIFACT_STATUS_FAILED,
                    errors=[{"type": "native_capture_not_current", "message": "; ".join(blockers)}])
                manifest_path = artifact_dir / "workspace_patch.json"
                atomic_write_json(manifest_path, manifest, trailing_newline=True)
                patch_artifacts = [_file_artifact("workspace_patch_manifest", manifest_path)]
            else:
                # The task's own copy or folder has no run to retain its evidence folder: this capture retains it
                # once (reusing the last published generation while unchanged), held out of any patch (#2711).
                evidence = {"retain_evidence_dir": artifact_dir / "named_evidence",
                            "retained_evidence": published_workspace_evidence(existing)}
                direct = _directory_direct_artifacts(workspace_root, artifact_dir, task, existing,
                                                     drive_root=parent_drive_root, **evidence)
                patch_artifacts, manifest = direct if direct is not None else write_workspace_patch_artifacts(
                    workspace_root, artifact_dir, task=task, scratch_dir=artifact_base, **evidence)
                share_earlier_saves(parent_drive_root, task, patch_artifacts)
                summary_path = (manifest.get("named_evidence") or {}).get("summary_path")
                if summary_path and manifest["named_evidence"].get("status") == "retained":
                    patch_artifacts.append(_file_artifact("named_evidence_manifest", pathlib.Path(summary_path),
                                                          workspace_root=str(workspace_root),
                                                          files=manifest["named_evidence"]["files"],
                                                          evidence_dir=manifest["named_evidence"]["evidence_dir"]))
            if existing.get("native_capture_pending"):
                from ouroboros.delegate_custody_current import run
                sources = {key: dict(value) for key, value in existing["native_capture_pending"].items()}
                for source in sources.values():
                    if source.get("effect") == "in_place" and source.get("run_id"):
                        entry = run(parent_drive_root, source["run_id"])
                        source["terminal_source"] = entry.terminal_source if entry else {}
                manifest["native_capture_sources"] = sources
                manifest_path = artifact_dir / "workspace_patch.json"
                atomic_write_json(manifest_path, manifest, trailing_newline=True)
                patch_artifacts = [({**row, **_file_artifact("workspace_patch_manifest", manifest_path)}
                                    if row["kind"] == "workspace_patch_manifest" else row) for row in patch_artifacts]
            artifacts.extend(patch_artifacts)
            artifact_status = str(manifest.get("status") or ARTIFACT_STATUS_READY_WITH_CHANGES)
            if manifest.get("status") == ARTIFACT_STATUS_FAILED:
                artifact_status = ARTIFACT_STATUS_FAILED
                artifact_error = "; ".join(str(err.get("message") or err) for err in manifest.get("errors") or [])[:1000]
        except Exception as exc:
            from ouroboros import store

            if isinstance(exc, store.StoreBusy):
                # A transient result-store lock is not a capture failure (#6782): the row keeps
                # its recoverable state and the next preparation completes the same capture.
                raise
            artifact_status = ARTIFACT_STATUS_FAILED
            artifact_error = f"{type(exc).__name__}: {exc}"
            manifest_path = artifact_dir / "workspace_patch.json"
            manifest = _empty_patch_manifest(
                workspace_root,
                status=ARTIFACT_STATUS_FAILED,
                errors=[{"type": "exception", "message": artifact_error}],
            )
            atomic_write_json(
                manifest_path,
                manifest,
                trailing_newline=True,
            )
            try:
                row = _file_artifact("workspace_patch_manifest", manifest_path, workspace_root=str(workspace_root))
            except OSError as unmeasured:  # a read-back fault never replaces the capture failure it records
                note = f"failure manifest unmeasured: {type(unmeasured).__name__}: {unmeasured}"
                artifact_error = f"{artifact_error}; {note}"
                row = {"kind": "workspace_patch_manifest", "name": manifest_path.name, "path": str(manifest_path),
                       "workspace_root": str(workspace_root), "measured": False, "errors": [note]}
            artifacts.append(row)

    child_drive = startup_child if startup else _child_drive_from_task(task)
    if child_drive is not None and not late:
        if startup:
            export, error = recovery_memory_export(artifact_base, child_drive, task, source=export_source)
            artifacts.append(export)
            if error and history_gap:
                artifact_error += " " + error
        else:
            try:
                artifacts.append(_memory_export_artifact(artifact_dir, build_memory_export(child_drive, task), task))
            except Exception as exc:
                if workspace_root is not None:
                    artifact_status = ARTIFACT_STATUS_FAILED
                message = f"{type(exc).__name__}: {exc}"
                artifact_error = f"{artifact_error}; {message}" if artifact_error else message

    # Deferral 3: a from-scratch (genesis) project gets a typed deliverable manifest on
    # the artifact axis, so its OUTPUT files (not only the patch diff) are inspectable.
    tc = task.get("task_constraint") if isinstance(task.get("task_constraint"), dict) else \
        (existing.get("task_constraint") if isinstance(existing.get("task_constraint"), dict) else {})
    if (
        not history_gap and workspace_root is not None
        and str((tc or {}).get("surface") or "") == "genesis"
        and workspace_root.is_dir()
    ):
        try:
            manifest_path = artifact_dir / "deliverable_manifest.json"
            dm = _build_deliverable_manifest(workspace_root, task_id, str(task.get("project_id") or ""))
            atomic_write_json(manifest_path, dm, trailing_newline=True)
            artifacts.append(_file_artifact(
                "deliverable_manifest", manifest_path,
                file_count=int(dm.get("file_count") or 0), truncated=bool(dm.get("truncated")),
                complete=dm["complete"], gap_count=dm["gap_count"],
                errors=([f"Automatic workspace listing is partial: {dm['gap_count']} read gaps."]
                        if dm["gap_count"] else []),
                workspace_root=str(workspace_root),
            ))
        except Exception as exc:
            artifact_status = ARTIFACT_STATUS_FAILED
            artifact_error = f"Deliverable manifest failed: {type(exc).__name__}: {exc}"
            log.warning("deliverable_manifest build failed for %s", task_id, exc_info=True)

    if artifacts or workspace_root is not None:
        existing = load_task_result(parent_drive_root, task_id, strict=startup) or {}
        drop_kinds = {"workspace_patch"} if workspace_root is not None and artifact_status == ARTIFACT_STATUS_FAILED else set()
        merged = (_capture_artifact_rows(existing, artifacts, artifact_base) if versioned else
                  _merge_artifacts(list(existing.get("artifacts") or []), artifacts, drop_kinds=drop_kinds))
        fields: Dict[str, Any] = {
            "artifacts": merged,
            "artifact_status": artifact_status if workspace_root is not None else str(existing.get("artifact_status") or ""),
            "artifact_finalized_at": utc_now_iso(),
            "artifact_error": artifact_error,
        }
        if lost_source or "workspace_capture_gap" in existing:
            fields["workspace_capture_gap"] = CAPTURE_GAP_RETIRED_SOURCE if lost_source else None
        if native and artifact_status != ARTIFACT_STATUS_FAILED:
            fields["native_capture_pending"] = {}
        try:
            from ouroboros.outcomes import refresh_verification_ledger_artifacts

            fields = _artifact_projection(existing, fields)  # ``fields`` carries "artifacts" and "artifact_status"
            artifact_bundle = fields["artifact_bundle"]
            # The row's ledger gets the current artifact status; a published ledger file keeps
            # its captured bytes, so the identity copy-back recorded stays true (#2472).
            ledger = refresh_verification_ledger_artifacts(existing.get("verification_ledger"), artifact_bundle)
            if isinstance(ledger, dict) and ledger.get("omitted_to_artifact"):
                current = _published_ledger_summary(task_id, merged, artifact_bundle)
                ledger = {**ledger, **current} if current else None  # unverified file: the stub stays
            if isinstance(ledger, dict):
                fields["verification_ledger"] = {**ledger, "summary_refreshed_at": fields["artifact_finalized_at"]}
        except Exception:
            log.warning("Artifact bundle/ledger refresh failed for task %s", task_id, exc_info=True)
        def current_capture(live, incoming):
            if (not _same_startup_capture_owner(capture_basis, live)
                    or _startup_capture_state(capture_basis) != _startup_capture_state(live)
                    or cancellation_blocks_child_result(live)
                    or any(live.get(key) != existing.get(key) for key in ("outcome_axes", "verification_ledger"))):
                raise CustodyBusy(f"startup capture changed before publication for {task_id}")
            return incoming

        def settle_capture_debt(txn, _live, document):
            debt = txn.get_row("pending_drives", task_id)
            if startup:
                if debt != startup_debt:
                    raise CustodyBusy(f"explicit file-save debt changed for {task_id}")
                if not terminal_task_files_ready(parent_drive_root, ready_task, document):
                    raise CustodyBusy(f"startup capture has no current terminal file receipt for {task_id}")
                if debt is not None and not (history_gap and capture_gap_keeps_debt(debt)):
                    txn.delete_row("pending_drives", task_id)
            elif (recorded_capture and (debt or {}).get("capture_only") is True
                    and _same_startup_capture_owner(capture_basis or existing, _live)):
                txn.delete_row("pending_drives", task_id)
            return document

        write_task_result(
            parent_drive_root,
            task_id,
            str(existing.get("status") or status or "completed"),
            _field_projector=current_capture if startup else None,
            _last_word=settle_capture_debt if startup and workspace_root is not None or recorded_capture else None,
            _refresh_swarm_receipt=refresh_swarm,
            **fields,
        )
    return artifacts


_CAPTURE_KINDS = {"workspace_patch", "workspace_patch_manifest", "workspace_file_outputs_manifest", "workspace_file_outputs",
                  "named_evidence_manifest", "workspace_registered_output", UNAPPLIED_FILE_ARTIFACT}


def current_workspace_manifest(root: pathlib.Path, task_id: str, result: Dict[str, Any]) -> pathlib.Path:
    """Current pointer, with a fixed-name fallback only for pre-publication rows."""
    row = next((item for item in result.get("artifacts", []) if item.get("kind") == "workspace_patch_manifest"), {})
    if not row and (_artifact_state(result) == ARTIFACT_STATUS_MISSING
                    or any(item.get("kind") == "workspace_capture_history" for item in result.get("artifacts", []))):
        raise FileNotFoundError("The current capture has not been published; historical captures remain available.")
    return pathlib.Path(row["path"]) if row.get("path") else task_artifacts_dir(root, task_id, create=False) / "workspace_patch.json"


def _capture_version_dir(base, result, *, force_version=False):
    # Never rewrite a published manifest OR any of the addresses it names. A new
    # store-relative version uses the existing nested-artifact/copy-back readers.
    return base / "captures" / uuid4().hex if (force_version or any(os.path.lexists(base / name) for name in (
        "workspace_patch.json", "workspace.patch", "memory_export.json", "deliverable_manifest.json"))
        or any(row.get("kind") in _CAPTURE_KINDS | {"workspace_capture_history"}
               for row in result.get("artifacts", []))) else base


def _capture_history(rows, kinds=_CAPTURE_KINDS):
    """Published capture rows as history: their kind kept in ``capture_kind``, their bytes at their addresses."""
    return [{**row, "kind": "workspace_capture_history", "capture_kind": row["kind"], "immutable": bool(row.get("sha256"))}
            if row.get("kind") in kinds else row for row in rows]


def _capture_artifact_rows(result, artifacts, base):
    # A fresh memory export or genesis listing retires the current one too: a Continue reads the first export it finds
    # (owner_continue), and one listing names the version's outputs.
    previous = _capture_history(result.get("artifacts", []), _CAPTURE_KINDS | (
        {"memory_export", "deliverable_manifest"} & {row.get("kind") for row in artifacts if row.get("path")}))
    fresh = [{**row, "immutable": bool(row.get("sha256")), "relpath": pathlib.Path(row["path"]).relative_to(base).as_posix()}
             if row.get("kind") in _CAPTURE_KINDS else row for row in artifacts]
    # Paths, not basenames: separate versions can contain identically named files.
    from ouroboros.artifacts import merge_artifact_records
    return merge_artifact_records(previous, fresh)


def native_capture_owner(root, task_id, target):
    """Only the registered native owner's exact write root, never the disposer."""
    from ouroboros.workspace_copies import copy_binding, same_directory
    if not task_id or not target:
        return {}
    row = load_task_result(root, task_id, strict=True) or {}
    constraint = _acting_constraint_from_task(row)
    binding = copy_binding(row)
    if (constraint is None or constraint.surface != "self_worktree"
            or not same_directory(constraint.write_root, target)
            or binding and not same_directory(binding.get("execution_root"), target)):
        return {}
    return row


@contextmanager
def native_capture_custody(root, entry):
    """Serialize a supported late writer with native capture, publication and release."""
    from ouroboros.task_custody import CustodyBusy, task_custody_lock
    owner = native_capture_owner(root, entry.task_id, entry.target_root)
    with (task_custody_lock(root, entry.task_id, timeout_sec=PUBLICATION_LOCK_SEC) if owner else nullcontext(True)) as held:
        if not held:
            raise CustodyBusy(f"native capture of {entry.task_id} is held by another publisher")
        yield owner


def _native_capture_gap(root, task_id, pending, reason):
    """Artifact-only gap BEFORE mutation; lifecycle and old bytes stand; settled owner: failed, live owner: owed (pending)."""
    row = load_task_result(root, task_id, strict=True) or {}
    status = ARTIFACT_STATUS_FAILED if row.get("status") in _FINAL_STATUSES else ARTIFACT_STATUS_PENDING
    base = task_artifacts_dir(root, task_id)
    folder = _capture_version_dir(base, row)
    manifest = _empty_patch_manifest(_workspace_root_from_task(row), status=ARTIFACT_STATUS_FAILED,
                                    errors=[{"type": "native_capture_not_current", "message": reason}])
    sources = {**row.get("native_capture_pending", {}), **pending}
    manifest["native_capture_sources"] = sources
    path = folder / "workspace_patch.json"
    failure, artifacts = None, []
    try:
        atomic_write_json(path, manifest, trailing_newline=True)
        artifacts = [_file_artifact("workspace_patch_manifest", path)]
    except Exception as exc:
        failure = exc
        reason += f" Capture manifest unavailable: {type(exc).__name__}: {exc}"
        artifacts = [{"kind": "workspace_patch_manifest", "name": path.name, "path": str(path),
                      "status": "missing", "measured": False, "errors": [reason]}]
    fields = {"artifacts": _capture_artifact_rows(row, artifacts, base), "artifact_status": status,
              "artifact_error": reason, "native_capture_pending": sources}
    write_task_result(root, task_id, row["status"], **_artifact_projection(row, fields))
    if failure is not None:
        raise failure
    return artifacts


def _artifact_projection(row, fields):
    """``fields`` with the artifact bundle they imply over ``row``; the row's outcome axis takes that bundle's status."""
    from ouroboros.workspace_capture_result import rebuild_artifact_bundle

    bundle = rebuild_artifact_bundle({**row, **fields})
    projected, axes = {**fields, "artifact_bundle": bundle}, row.get("outcome_axes")
    if isinstance(axes, dict) and axes:
        status = str(bundle.get("status") or fields["artifact_status"] or "")
        projected["outcome_axes"] = {**axes, "artifacts": {**(axes.get("artifacts") or {}), "status": status}}
    return projected


def _reopen_owed(row):
    """An unfinished row of a task that owes captures, whose earlier capture says done."""
    return (bool(row) and row.get("status") not in _FINAL_STATUSES and _artifact_state(row) in ARTIFACT_TERMINAL_STATUSES
            and task_requires_workspace_capture(row))


def reopen_capture_at_entry(root, task_id) -> None:
    """The execution's entry (#3248): after its start consumed the continuation and passed every start check, before
    its first model or tool effect (``loop._resume_continuation``). An unfinished row whose capture says done (a withdrawn
    closure's) owes this execution's tree: that capture becomes history beside its bytes and the row's capture is
    ``pending``, so the finish, any Stop or a closure publishes a version. A start
    that never got here ran nothing, so its row keeps that capture. ``root`` is the canonical row's store
    (``preflight_receipts.canonical_data_root``: a split task's budget root, as terminal preparation reads it). Other
    publishers are waited out, attempt after attempt; a first read that fails leaves the decision to the row read under
    the lock; a write that raises ends the attempt before any effect."""
    from ouroboros.task_custody import task_custody_lock

    def reopen(current, _fields):
        if not _reopen_owed(current):
            return None  # nothing done to reopen: no capture yet, already owed, settled, or no workspace
        fields = {"artifacts": _capture_history(current.get("artifacts") or []), "artifact_error": "",
                  "artifact_status": ARTIFACT_STATUS_PENDING, "artifact_finalized_at": None}
        if "workspace_capture_gap" in current:
            fields["workspace_capture_gap"] = None
        return {**_artifact_projection(current, fields), "status": current["status"]}

    try:
        if root is None or not task_id or not _reopen_owed(load_task_result(root, task_id, strict=True) or {}):
            return  # the ordinary start: nothing is locked or written
    except Exception:
        log.warning("The capture of %s was not read at its execution's entry; the row decides", task_id, exc_info=True)
    while True:
        with task_custody_lock(root, task_id, timeout_sec=PUBLICATION_LOCK_SEC) as held:
            if held:
                write_task_result(root, task_id, STATUS_RUNNING, _field_projector=reopen, strict_existing_dict=True)
                return
        log.warning("The capture of %s is held by another publisher; its execution waits to start", task_id)


def begin_native_capture_update(root, entry):
    """Called under native custody after the durable apply intent, before any effect."""
    owner = native_capture_owner(root, entry.task_id, entry.target_root)
    if owner:
        _native_capture_gap(root, entry.task_id, {entry.run_id: {
            "run_id": entry.run_id, "invocation_id": entry.invocation_id, "target_root": entry.target_root,
            "apply_idempotency_key": entry.patch_apply_key, "effect": "unknown"}},
            f"Native capture is not current: delegated apply {entry.run_id} is unresolved.")


def record_native_received_files(root, task_id, target, paths, source):
    """Only addressed successful deliveries; CURRENT union survives concurrent additions.

    This is a path selection with an apply reference, not another preimage store.
    Capture uses the native copy's admitted preimages or Git base.
    """
    if not paths:
        return
    owner = native_capture_owner(root, task_id, target)
    if not owner or cancellation_blocks_child_result(owner):
        return
    def merge(current, fields):
        fields["received_file_outputs"] = {**current.get("received_file_outputs", {}),
                                           **{path: dict(source) for path in paths}}
        return fields
    write_task_result(root, task_id, owner["status"], _field_projector=merge)


def record_native_capture_effect(root, entry, outcome):
    owner = native_capture_owner(root, entry.task_id, entry.target_root)
    if not owner or entry.run_id not in owner.get("native_capture_pending", {}):
        return
    proc = outcome.get("proc")
    effect = ("unmutated" if outcome.get("reverted") or proc is None else "unknown" if outcome.get("staging_failure")
              else "unmutated" if proc.returncode else "applied")
    source = {"run_id": entry.run_id, "apply_idempotency_key": entry.patch_apply_key}
    if effect == "applied":
        record_native_received_files(root, entry.task_id, entry.target_root, outcome.get("unindexed") or [], source)
    def merge(current, fields):
        pending = dict(current.get("native_capture_pending") or {})
        pending[entry.run_id] = {**pending[entry.run_id], "effect": effect}
        return {**fields, "native_capture_pending": pending}
    write_task_result(root, entry.task_id, owner["status"], _field_projector=merge)


def _native_capture_blockers(root, row):
    from ouroboros.delegate_custody import invocation_record
    from ouroboros.delegate_custody_current import run
    from ouroboros.delegate_directory import direct_writer_ended
    from ouroboros.workspace_copies import removal_began, same_directory
    blockers = [why] if (why := removal_began(_workspace_root_from_task(row), root)) else []
    for rid, source in (row.get("native_capture_pending") or {}).items():
        entry = run(root, rid) if source.get("run_id") else None
        if not source.get("run_id"):
            request = invocation_record(root, source.get("invocation_id")) or {}
            if (request.get("task_id") == row["task_id"] and request.get("target_root") == source.get("target_root")
                    and request.get("state") == "failed_definite" and not request.get("run_id")):
                continue  # this exact start authoritatively created no writer
            entry = run(root, request["run_id"]) if request.get("run_id") else None
        if entry is None or entry.invocation_id != source.get("invocation_id", ""):
            blockers.append(f"{rid}: writer identity unavailable")
        elif (entry.task_id != row["task_id"] or entry.target_root != source.get("target_root")
              or not native_capture_owner(root, entry.task_id, entry.target_root)):
            blockers.append(f"{rid}: native owner target mismatch")
        elif source.get("effect") == "in_place":
            if not same_directory(entry.execution_root, entry.target_root):
                blockers.append(f"{rid}: in-place execution target mismatch")
            elif not direct_writer_ended(entry):
                blockers.append(f"{rid}: in-place writer live or unknown")
        elif entry.patch_apply_pending or entry.patch_apply_key != source.get("apply_idempotency_key", ""):
            blockers.append(f"{rid}: apply outcome unknown")
        elif source.get("effect") == "applied" and entry.patch_disposed == "applied":
            continue
        elif source.get("effect") != "unmutated":
            blockers.append(f"{rid}: apply confirmation unavailable")
    return blockers


def _in_place_capture_inputs(root, task):
    from ouroboros.delegate_directory import in_place_writers
    if (pending := in_place_writers(root, task)) != (task.get("native_capture_pending") or {}):
        _native_capture_gap(root, str(task.get("id") or task.get("task_id") or ""), pending,
                            "Native capture awaits the recorded in-place writers' terminal observations.")


def refresh_native_capture(root, task_id, *, locked=False, read_refusal=None):
    """Finish addressed publication debt, never replay apply. GET does not call this."""
    from ouroboros.task_custody import CustodyBusy, task_custody_lock
    with (nullcontext(True) if locked else task_custody_lock(root, task_id, timeout_sec=PUBLICATION_LOCK_SEC)) as held:
        if not held:
            raise CustodyBusy(f"native capture of {task_id} is held by another publisher")
        row = load_task_result(root, task_id, strict=True) or {}
        if not native_capture_owner(root, task_id, _workspace_root_from_task(row)):
            return ""
        if cancellation_blocks_child_result(row):
            return "Native capture promotion refused: the native owner is cancelled; the run result remains separate."
        if not row.get("native_capture_pending") or row.get("status") not in _FINAL_STATUSES:
            return ""
        blockers = _native_capture_blockers(root, row)
        if blockers:
            return "Native capture is unavailable: " + "; ".join(blockers)
        if read_refusal and (refusal := read_refusal()):
            return "Native capture publication is still owed: " + refusal
        try:
            _finalize_task_artifacts_locked(root, {**row, "id": task_id}, task_id, late=True)
        except Exception as exc:
            return f"Native capture publication is still owed: {type(exc).__name__}: {exc}"
        fresh = load_task_result(root, task_id, strict=True) or {}
        if fresh.get("artifact_status") == ARTIFACT_STATUS_FAILED:
            return "Native capture publication is still owed: " + str(fresh.get("artifact_error") or "capture failed")
        return "Native capture refreshed; inspect the current result before native integration."


def refresh_in_place_native_capture(root, entry):
    owner = native_capture_owner(root, entry.task_id, entry.target_root)
    if not owner or owner.get("status") not in _FINAL_STATUSES:
        return ""
    with native_capture_custody(root, entry):
        owner = native_capture_owner(root, entry.task_id, entry.target_root)
        if not owner or owner.get("status") not in _FINAL_STATUSES:
            return ""
        refusal = "Native capture promotion refused: the native owner is cancelled." if cancellation_blocks_child_result(owner) else ""
        if entry.run_id not in owner.get("native_capture_pending", {}):
            # Output revisions do not create another writer or require the retired checkout.
            try:
                path = current_workspace_manifest(root, entry.task_id, owner)
                previous = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                previous = {}
            ready = previous.get("status") in {ARTIFACT_STATUS_READY_NO_CHANGES, ARTIFACT_STATUS_READY_WITH_CHANGES}
            if refusal and not ready:
                return refusal  # a cancelled owner has no capture to invalidate, and no debt is written back for it
            source = {"run_id": entry.run_id, "invocation_id": entry.invocation_id,
                      "target_root": entry.target_root, "effect": "in_place", "terminal_source": entry.terminal_source}
            covered = previous.get("native_capture_sources", {}).get(entry.run_id, {})
            from ouroboros.delegate_directory import direct_writer_ended
            from ouroboros.workspace_copies import same_directory
            if (ready and direct_writer_ended(entry) and (covered.get("terminal_source") or not entry.terminal_source)
                    and same_directory(entry.execution_root, entry.target_root)
                    and all(covered.get(key) == source[key] for key in ("run_id", "invocation_id", "target_root", "effect"))):
                return refusal
            _native_capture_gap(root, entry.task_id, {entry.run_id: source}, f"Native capture is owed after {entry.run_id}.")
        if refusal:
            return refusal
        return refresh_native_capture(root, entry.task_id, locked=True)


def _published_ledger_summary(task_id: str, rows: List[Dict[str, Any]],
                              artifact_bundle: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """An omitted ledger's current summary, computed in memory from the first complete file
    whose bytes verify against their recorded identity, with that identity as its source;
    None when none verifies. The stub is never a source and the file is never rewritten."""
    from ouroboros.artifacts import stream_artifact_file
    from ouroboros.outcomes import refresh_verification_ledger_artifacts

    for row in rows:
        if not isinstance(row, dict) or row.get("kind") != "verification_ledger" or not row.get("path"):
            continue
        body = io.BytesIO()
        try:
            measured = stream_artifact_file(str(row["path"]), body, expected=row)
            current = refresh_verification_ledger_artifacts(json.loads(body.getvalue().decode("utf-8")), artifact_bundle)
        except Exception:
            log.debug("Verification ledger of task %s unavailable for its summary", task_id, exc_info=True)
            continue
        if isinstance(current, dict) and not current.get("omitted_to_artifact") and isinstance(current.get("summary"), dict):
            return {"summary": current["summary"], "summary_source_sha256": measured["sha256"]}
    return None


def _copy_stable_memory(parent: pathlib.Path, child: pathlib.Path, *, project_id: str = "") -> None:
    from ouroboros.artifact_storage import clone_or_copy2  # tens of MB for each helper, shared where the disk can
    parent_memory, child_memory = parent / "memory", child / "memory"
    project = bool(str(project_id or "").strip())
    # A project child inherits none of the global knowledge topics or index.
    paths = ["identity.md", "WORLD.md", "registry.md"]
    for rel in paths:
        src = parent_memory / rel
        if src.is_file():
            dst = child_memory / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            clone_or_copy2(src, dst)
    src_knowledge = parent_memory / "knowledge"
    dst_knowledge = child_memory / "knowledge"
    if not project and src_knowledge.is_dir():
        shutil.copytree(src_knowledge, dst_knowledge, dirs_exist_ok=True, copy_function=clone_or_copy2)


def _artifact_state(row):
    return str(row.get("artifact_status") or "").strip().lower()


def _child_drive_from_task(task: Dict[str, Any]) -> Optional[pathlib.Path]:
    text = str(task.get("drive_root") or task.get("child_drive_root") or "").strip()
    return pathlib.Path(text) if text else None


def _workspace_root_from_task(task: Dict[str, Any]) -> Optional[pathlib.Path]:
    text = str(task.get("workspace_root") or "").strip()
    if not text:
        meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
        text = str(meta.get("workspace_root") or "").strip()
    return pathlib.Path(text) if text else None


def _merge_artifacts(
    existing: List[Dict[str, Any]],
    new_items: List[Dict[str, Any]],
    *,
    drop_kinds: Optional[set[str]] = None,
) -> List[Dict[str, Any]]:

    drop = drop_kinds or set()
    key_for = lambda item: (
        str(item.get("kind") or ""),
        str(item.get("path")) if item.get("kind") == "workspace_capture_history" else
        str(item.get("name") or pathlib.Path(str(item.get("path") or "")).name),
    )
    keys = {key_for(item) for item in new_items if isinstance(item, dict)}
    return [item for item in existing if isinstance(item, dict)
            and key_for(item)[0] not in drop and key_for(item) not in keys] + new_items


__all__ = [
    "ARTIFACT_STATUS_FAILED",
    "ARTIFACT_STATUS_FINALIZING",
    "ARTIFACT_STATUS_PENDING",
    "ARTIFACT_STATUS_READY",
    "build_memory_export",
    "build_workspace_patch",
    "copy_child_task_result",
    "prepare_terminal_task_files",
    "terminal_task_files_ready",
    "finalize_task_artifacts",
    "task_is_readonly_subagent",
    "task_requires_workspace_capture",
    "prepare_task_drive",
    "drive_candidates",
    "prune_headless_task_drives",
    "prune_task_drives",
    "task_artifacts_dir",
    "task_state_dir",
    "write_workspace_patch_artifacts",
    "write_workspace_preflight_artifact",
]
