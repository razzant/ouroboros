"""Separates what of a helper's work is taken over at once from the history that follows later.

Separate result adoption from bulk retention using the existing custody ledger.

The answer, output files, raw QA and verification receipts are completion work.
Historical call/source closure belongs to the off-loop child-ref retry owner. Its
pending row holds the execution drive across restart; readers can still resolve exact
sources there until canonical copies have been verified.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import shutil
import stat
import uuid
from pathlib import Path
from typing import Any

from ouroboros.utils import append_jsonl, machine_json, utc_now_iso


log = logging.getLogger(__name__)
DEFERRED_KIND = "history_retention_deferred"
_EVIDENCE_GAP_KIND = "test_evidence"
_EVIDENCE_GAP_ROWS = 20  # transient facts one result row keeps (the rest is one count); deterministic ones stay exact
_EVIDENCE_COLLISION = "different or unreadable bytes already hold this canonical address"
_MEMORY_EXPORT_ERROR = "The child’s memory export could not be saved."


def build_memory_export(child_drive_root: Path, task: dict[str, Any], strict: bool = False) -> dict[str, Any]:
    """Build an explicit export without merging child memory into the parent's.

    Recovery must not treat an unreadable source as a successful empty/partial copy;
    ordinary exports keep their existing best-effort read contract.
    """
    root = Path(child_drive_root)
    memory = root / "memory"

    def unreadable(exc):
        raise exc

    if strict:
        if not stat.S_ISDIR(memory.lstat().st_mode):
            raise NotADirectoryError(memory)
        paths = (Path(folder) / name for folder, _, names in os.walk(memory, onerror=unreadable) for name in names)
    else:
        paths = memory.rglob("*") if memory.is_dir() else ()
    files: dict[str, str] = {}
    for path in sorted(paths):
        if path.name.startswith("."):
            continue
        try:
            if strict:
                mode = path.lstat().st_mode
                if stat.S_ISLNK(mode):
                    raise OSError("linked memory file cannot be verified in this execution drive")
                if not stat.S_ISREG(mode):
                    continue
            elif not path.is_file():
                continue
            files[path.relative_to(memory).as_posix()] = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # binary files were never part of this export
        except OSError:
            if strict:
                raise
    return {"schema_version": 1, "created_at": utc_now_iso(), "task_id": str(task.get("id") or ""),
            "memory_mode": str(task.get("memory_mode") or ""), "child_drive_root": str(root), "files": files}


def _write_recovery_memory_export(base, payload, task, *, staged=False):
    from ouroboros.headless import _memory_export_artifact
    from ouroboros.task_custody import fence_publication
    from ouroboros.temp_sweep import atomic_temp_path
    from ouroboros.utils import fsync_folder

    directory = base / f"memory-export-{uuid.uuid4().hex}"
    fence_publication()
    directory.mkdir(exist_ok=False)
    fence_publication()
    staging = atomic_temp_path(directory / "memory_export.json") if staged else None
    row = _memory_export_artifact(directory, payload, task, fsync=True, staging=staging)
    fsync_folder(base)
    return {**row, "immutable": True, "relpath": f"{directory.name}/memory_export.json", "status": "ready"}, staging


def _memory_files_digest(payload):
    # The exporter walks sorted paths; a new export timestamp is not a new source.
    return hashlib.sha256(machine_json(payload["files"]).encode("utf-8")).hexdigest()


def has_readable_memory_export(root, base, rows):
    """The adopted export already has its own readable canonical address."""
    from ouroboros.confined_files import confined_directory, lexical_relative, physical_path
    from ouroboros.workspace_capture_result import restored_store_spellings

    spellings = restored_store_spellings(root)
    base = physical_path(spellings, base)
    for row in rows:
        if (row.get("kind") != "memory_export" or row.get("copy_status") or row.get("released")
                or row.get("status") not in (None, "ready")):
            continue
        if address := lexical_relative(base, row.get("path"), spellings):
            parts = address.split("/")
            try:
                with confined_directory(spellings[0], (*base.relative_to(spellings[0]).parts, *parts[:-1])) as held:
                    held.open_for_read(parts[-1])[0].close()
            except FileNotFoundError:
                continue
            return True
    return False


def recovery_memory_export(base, child, task, *, source):
    """Publish beside previous exports, outside workspace capture generations.

    The failed artifact itself holds the exact input witness for drive settlement.
    It cannot satisfy or reopen a workspace capture obligation.
    """
    from ouroboros.headless import build_memory_export
    from ouroboros.task_custody import PublicationClosed
    from ouroboros.terminal_time import task_attempt_witness

    payload, source = None, source or {}
    try:
        payload = build_memory_export(child, task, True)
        row, _ = _write_recovery_memory_export(base, payload, task)
        return row, ""
    except PublicationClosed:
        raise
    except Exception:
        log.warning("Memory export failed for %s", task["id"], exc_info=True)
        return {"kind": "memory_export", "name": "memory_export.json", "status": "failed",
                "errors": [_MEMORY_EXPORT_ERROR], "recovery_export_source": {
                    "drive": str(child), "attempt": task_attempt_witness(source), "owner": source.get("execution_owner"),
                    **({"files_sha256": _memory_files_digest(payload)} if payload is not None else {})}}, _MEMORY_EXPORT_ERROR


def retry_recovery_memory_export(parent, child, current, spellings):
    """Phase A, under custody and off Q: retry only this drive's own failed recovery export."""
    from ouroboros.confined_files import physical_path
    from ouroboros.headless import _artifact_projection, _capture_history, build_memory_export, task_artifacts_dir
    from ouroboros.post_task_checkpoint import replica_attempt_matches
    from ouroboros.task_custody import _Retained, fence_publication, recorded_execution_drive
    from ouroboros.task_results import cancellation_blocks_child_result, load_task_result, write_task_result
    from ouroboros.terminal_time import same_attempt_witness, task_attempt_witness
    from ouroboros.utils import fsync_folder

    rows = current.get("artifacts") or []
    owed = [(row, evidence) for row in rows if isinstance(row, dict)
            and isinstance(evidence := row.get("recovery_export_source"), dict)
            and physical_path(spellings, evidence.get("drive")) == child]
    if not owed:
        return current
    if (len(owed) != 1 or owed[0][0].get("kind") != "memory_export" or owed[0][0].get("status") != "failed"
            or cancellation_blocks_child_result(current) or not recorded_execution_drive(current, child, spellings)):
        raise _Retained("memory_export_source_unproven")
    failed, evidence = owed[0]
    task_id = current["task_id"]
    source = load_task_result(child, task_id, strict=True) or {}
    witness = task_attempt_witness(source)
    owner = evidence.get("owner")
    if (source.get("status") not in {"completed", "failed"} or not replica_attempt_matches(current, source)
            or not same_attempt_witness(witness, evidence.get("attempt"))
            or source.get("execution_owner") != owner
            or (owner and current.get("execution_owner") not in (None, owner))
            or not (any(type(value) is int for value in witness.values())
                    or witness["started_at"] and witness["started_at"] == current.get("started_at"))):
        raise _Retained("memory_export_source_changed")
    try:
        # A prepared execution drive has this directory even in empty-memory mode.
        (child / "memory").lstat()
    except FileNotFoundError as exc:
        raise _Retained("memory_export_source_missing") from exc
    staging = None
    try:
        task = {**current, "id": task_id}
        payload = build_memory_export(child, task, True)
        if (expected := evidence.get("files_sha256")) and _memory_files_digest(payload) != expected:
            raise _Retained("memory_export_source_changed")  # the original write failed after reading different bytes
        if source != load_task_result(child, task_id, strict=True):
            raise _Retained("canonical_changed")  # changed while the memory was being read; don't publish it
        base = task_artifacts_dir(parent, task_id, create=False)
        export, staging = _write_recovery_memory_export(base, payload, task, staged=True)
        kept = _capture_history([row for row in rows if row is not failed], {"memory_export"})
        fields = _artifact_projection(current, {
            "artifacts": [*kept, export], "artifact_status": current["artifact_status"],
            "artifact_error": str(current.get("artifact_error") or "").removesuffix(" " + _MEMORY_EXPORT_ERROR),
        })

        def project(row, _incoming):
            fence_publication()
            if row != current or not same_attempt_witness(task_attempt_witness(current), task_attempt_witness(row)):
                raise _Retained("canonical_changed")
            # Only the verified row can expose these bytes. The heavy read, write and hash are done.
            os.replace(staging, export["path"])
            fsync_folder(staging.parent)
            return fields

        row = write_task_result(parent, task_id, current["status"], strict_existing_dict=True,
                                _field_projector=project, _refresh_swarm_receipt=False)
        if export not in row.get("artifacts", []):
            raise _Retained("memory_export_pending")
        return row
    except OSError as exc:
        raise _Retained("memory_export_pending") from exc  # next custody pass, not the boot/ZIP path
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)


def prepare_result_retention(parent: Path, child: Path, task_id: str,
                             result: dict[str, Any], *, capture_targets=None) -> tuple[dict, dict]:
    """Copy deliverables, retain source custody, and leave history to maintenance."""
    from ouroboros.artifacts import promote_task_attachment_refs
    from ouroboros.headless import _copy_child_artifacts_to_parent

    copied = copy.deepcopy(result)
    separate = parent.resolve(strict=False) != child.resolve(strict=False)
    state = {"schema_version": 1, "status": "incomplete" if separate else "complete",
             "promoted_ref_count": 0, "promoted_source_handle_count": 0,
             "pending_refs": [], "unavailable_refs": []}
    if not separate:
        return copied, state
    state["pending_refs"].append({"kind": DEFERRED_KIND, "path": str(child.resolve(strict=False)),
                                  "reason": "background_history_retention"})
    promote_task_attachment_refs(parent, child, task_id, copied, state)
    if isinstance(copied.get("artifacts"), list):
        copied["artifacts"] = _copy_child_artifacts_to_parent(
            parent, task_id, child, copied["artifacts"], promotion=state, capture_targets=capture_targets)
    carry_raw_evidence(parent, child, task_id, state)
    # Logs is diagnostic only: the task-result publication owns the durable duty.
    event = {
        "ts": utc_now_iso(), "type": "history_retention", "task_id": task_id,
        **retention_summary({"child_ref_promotion": state}),
        "diagnostics": retention_diagnostics({"child_ref_promotion": state}),
        **{key: result[key] for key in ("chat_id", "project_id", "parent_task_id", "root_task_id") if key in result},
    }
    try:
        append_jsonl(parent / "logs" / "events.jsonl", event)
    except OSError:
        pass  # The task-result duty still owns custody if the diagnostic log is unavailable.
    return copied, state


def retain_late_result(parent: Path, task_id: str, result: dict[str, Any]) -> dict[str, Any]:
    """Keep a settled result only its child drive holds — another attempt's, or the same attempt's rejected
different ending — as exact bytes in the canonical store
    (``artifacts.store_actor_source_bytes``: write-once by digest, flushed) and return the record the row keeps
    (``late_attempt_results``). The copy is read back and verified before the record exists, so nothing certifies a
    missing copy; a failure raises and the drive stays unadopted. Its files and calls keep their own owners."""
    from ouroboros.artifacts import read_actor_source_bytes, store_actor_source_bytes

    attempt = result.get("task_attempt")
    named = type(attempt) is int and attempt >= 0
    ref = store_actor_source_bytes(
        parent, task_id, category="context_checkpoints", source_id=f"late-result-a{attempt}" if named else "late-result",
        data=json.dumps(result, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"), extension="json",
        fsync=True)
    read_actor_source_bytes(parent, task_id, ref, retained=False)  # size and digest verified; raises if the copy is absent
    return {**({"task_attempt": attempt} if named else {}), "status": str(result.get("status") or ""), "source_ref": ref}


def carry_raw_evidence(parent: Path, child: Path, task_id: str, state: dict[str, Any]) -> int:
    """Carry a child-local ``source_handles/test-evidence`` to the same canonical relpaths; files placed.

    A context-aware gate writes this family canonical-first, but ``safe_test --evidence-dir`` may select the
    execution drive's copy, which no row, typed reference or store listing carries: an authored index could
    outlive the only files it names. Copy-back, its retry and settlement therefore carry this one writer's
    family, under the task's custody lock and without a row per stream; the other reserved families keep their
    owners, and the index is neither read nor rewritten. Identical bytes are already delivered. Other bytes at
    the address, a family or folder custody cannot read (a link at or above the family included), an unreadable
    file or a refused placement become a pending fact in ``state``: its original holds the drive
    (``task_custody._pending_refs_under``), the parent reads ``raw_evidence_notice``, and nothing is placed beside
    or over the address. Links are never followed on either side; as in the store listing, a member that is no
    regular file (a link, a FIFO) carries no bytes of its own and is left out.
    """
    import os
    import stat

    from ouroboros.artifacts import copy_artifact_file, stream_artifact_file, task_artifact_dir_path
    from ouroboros.observability import _append_promotion_fact, _promotion_fact
    from ouroboros.store import is_wal_index
    from ouroboros.task_custody import _STAGING_DIR, PublicationClosed, _publish, _Retained, _verified

    from ouroboros.payload_release_state import task_release_state
    from ouroboros.task_store import read_document

    root, drive = Path(parent).resolve(strict=False), Path(child).resolve(strict=False)
    if root == drive:
        return 0  # one store: nothing to carry
    store = task_artifact_dir_path(drive, task_id, create=False)
    source = store / "source_handles" / "test-evidence"  # the path ``test_evidence.evidence_directory`` writes

    def gap(path: Any, reason: Any, **facts: Any) -> dict[str, Any]:
        text = reason if isinstance(reason, str) else f"{type(reason).__name__}: {reason}"
        return _promotion_fact({"kind": _EVIDENCE_GAP_KIND, "path": str(path), **facts}, text)

    gaps: list[dict[str, Any]] = []
    members: list[Path] = []

    def unlisted(exc: OSError) -> None:
        gaps.append(gap(exc.filename or source, exc))  # this folder only: the readable rest still arrives

    try:
        info = source.lstat()  # ``is_dir`` raises on an unsearchable parent; ``lexists`` would call that absence
    except (FileNotFoundError, NotADirectoryError):
        return 0  # no family in this store
    except OSError as exc:
        gaps.append(gap(source, exc))  # hidden by an unsearchable folder above it: unreadable, never absent
    else:
        if source.resolve(strict=False) != source:
            link = drive
            for part in source.relative_to(drive).parts:
                link = link / part
                if link.is_symlink():
                    break
            try:
                text = os.readlink(link)
            except OSError:
                text = "unreadable link text"
            # Named by the real folder holding the link: a pending path must resolve inside the drive it holds.
            # Deterministic: kept, and walked again only once that folder or the link changes (``RetentionMemo``).
            gaps.append({**gap(link.parent, f"reached through a link, which custody never follows: "
                                            f"{link.relative_to(drive).as_posix()} -> {text}"),
                         "failure_kind": "invalid_source", "watched_paths": [str(link)]})
        elif stat.S_ISDIR(info.st_mode):
            for folder, dirs, files in os.walk(source, onerror=unlisted):  # never into a linked folder
                dirs.sort()
                for name in sorted(files):
                    path = Path(folder) / name
                    try:  # what the store listing admits: regular files (never through a link), no WAL index
                        if stat.S_ISREG(path.lstat().st_mode) and not is_wal_index(path):
                            members.append(path)
                    except OSError as exc:
                        gaps.append(gap(path, exc))
        else:
            return 0  # its writer makes only directories: a file of this name is not that family
    document = read_document(root, task_id)
    target = task_artifact_dir_path(root, task_id, create=False)
    releases = task_release_state(document, target)
    staging = root / _STAGING_DIR / f"{task_id}-{uuid.uuid4().hex[:12]}"
    placed = 0
    try:
        for path in members:
            rel = path.relative_to(store).as_posix()
            dest = target.joinpath(*rel.split("/"))
            try:
                if dest.parent.resolve(strict=False) != dest.parent or dest.is_symlink():
                    raise _Retained("canonical_store_unsafe")  # a linked component would redirect or fake it
                address = releases.address(rel)
                if address in releases.pending:
                    raise _Retained("payload_release_pending")
                if address in releases.released:
                    observed, receipt = stream_artifact_file(path), releases.released[address]
                    if not receipt.get("sha256") or (observed["sha256"], observed["size"]) != (receipt["sha256"], receipt.get("bytes")):
                        gaps.append(gap(path, "released_path_conflict", **observed))
                    continue  # same released bytes stay gone; different/unproved bytes keep their child drive
                if dest.exists():
                    observed = stream_artifact_file(path)
                    if _verified(dest, observed) is None:
                        # Deterministic (``source_retention.InvalidRetainedSource``): retried once a file changes.
                        gaps.append({**gap(path, _EVIDENCE_COLLISION, **observed),
                                     "failure_kind": "invalid_source", "watched_paths": [str(dest)]})
                    continue
                staged = staging / str(placed)
                staged.parent.mkdir(parents=True, exist_ok=True)
                copy_artifact_file(path, staged)
                _publish(root, task_id, [{"rel": rel, "staged": staged, "dest_identity": None}])
                placed += 1
            except PublicationClosed:
                raise
            except (OSError, _Retained) as exc:
                gaps.append(gap(path, str(exc) if isinstance(exc, _Retained) else exc))
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    # A deterministic fact keeps its exact watched paths: they let ``RetentionMemo`` skip an unchanged retry and
    # notice a repair of any one of them. A transient one is retried anyway, so only those are counted past the bound.
    transient = 0
    for fact in gaps:
        transient += fact.get("failure_kind") != "invalid_source"
        if fact.get("failure_kind") == "invalid_source" or transient <= _EVIDENCE_GAP_ROWS:
            _append_promotion_fact(state["pending_refs"], fact)
    if transient > _EVIDENCE_GAP_ROWS:
        _append_promotion_fact(state["pending_refs"], gap(source, f"{transient - _EVIDENCE_GAP_ROWS} more raw test "
                                                          "evidence facts; every original is under this folder"))
    state["promoted_source_handle_count"] = state.get("promoted_source_handle_count", 0) + placed
    return placed


def raw_evidence_custodied(parent: Path, child: Path, task_id: str, current: dict[str, Any]) -> int | None:
    """Settlement's carry, under its custody lock: files placed, or None once a gap was armed on the row,
    where the parent reads it and the same background duty ``call_inventory_custodied`` arms retries it."""
    from ouroboros.observability import _append_promotion_fact
    from ouroboros.task_custody import attempt_basis, fence_publication
    from ouroboros.task_results import write_task_result

    found: dict[str, Any] = {"pending_refs": []}
    placed = carry_raw_evidence(parent, child, task_id, found)
    if not found["pending_refs"]:
        return placed

    def owe_gap(row, _incoming):
        fence_publication()
        if attempt_basis(row) != attempt_basis(current):
            return None
        state = copy.deepcopy(row.get("child_ref_promotion") or {})
        pending = list(state.get("pending_refs") or [])
        for fact in found["pending_refs"]:
            _append_promotion_fact(pending, fact)
        if state.get("status") == "incomplete" and pending == state.get("pending_refs"):
            return None  # these facts are on the row already: a later pass rewrites nothing
        state.update(schema_version=1, status="incomplete", pending_refs=pending)
        return {"status": row["status"], "child_ref_promotion": state}

    write_task_result(parent, task_id, current["status"], _field_projector=owe_gap, strict_existing_dict=True)
    return None


def record_failed_copy(promotion: dict, item: dict, exc: OSError, *, source: Path, dest: Path, canonical: Path,
                       mismatch: bool) -> None:
    """The fact a file's failed copy-back leaves in PROMOTION: owed while a later walk may carry it. A file that was
    carried and is gone from the canonical store, while the child's holds no copy of those bytes, is lost: no walk of
    that folder brings it back, so it is recorded as unavailable."""
    from ouroboros.artifacts import ArtifactIdentityError

    fact = {"path": str(source), "kind": "task_artifact", "reason": item["copy_error"]}
    if (source == canonical and isinstance(exc, (FileNotFoundError, ArtifactIdentityError))
            and not os.path.lexists(canonical)):  # any other failure (a release that is moving it, the disk) is owed
        promotion["unavailable_refs"].append(fact)
        return
    if mismatch:
        fact.update(failure_kind="immutable_identity_mismatch", source_path=str(source), destination_path=str(dest),
                    canonical_path=str(canonical), sha256=item.get("sha256"), size=item.get("size"),
                    failed_path=str(exc.source_path), failed_stamp=list(exc.source_stamp))
    promotion["pending_refs"].append(fact)


def raw_evidence_notice(result: Any, *, limit: int = 5) -> str:
    """One bounded host line naming raw QA that is not at its canonical address (``carry_raw_evidence``)."""
    promotion = result.get("child_ref_promotion")
    rows = [row for row in (promotion.get("pending_refs") or []) if isinstance(row, dict)
            and row.get("kind") == _EVIDENCE_GAP_KIND] if isinstance(promotion, dict) else []
    if not rows:
        return ""
    # JSON: a file name is the child's text, and a newline in it must not forge a host line.
    shown = "\n".join("- " + json.dumps({"path": row.get("path"), "reason": row.get("reason")}, ensure_ascii=False)
                      for row in rows[:limit])
    more = f"\n- ... {len(rows) - limit} more" if len(rows) > limit else ""
    return (f"[TEST_EVIDENCE_GAP] {len(rows)} raw test evidence fact(s): these sources did not reach this task's "
            "canonical store, so an index naming them proves no bytes there. Each path is an original kept on the "
            "execution drive, read there by absolute path; its reason says why it was not carried:\n"
            f"{shown}{more}\nThe row keeps each conflict or link exactly; transient failures past {_EVIDENCE_GAP_ROWS} "
            "are counted under the folder holding them: "
            "get_task_result(include_authority=True) -> authority.child_ref_promotion.pending_refs.")


def retention_diagnostics(result: dict[str, Any]) -> dict[str, Any]:
    """Full existing failure facts for Logs/raw detail, excluding routine deferral."""
    state = result.get("child_ref_promotion")
    if not isinstance(state, dict) or state.get("schema_version") != 1:
        return {}
    pending = state.get("pending_refs") or []
    problems = [row for row in pending if isinstance(row, dict) and row.get("kind") != DEFERRED_KIND]
    unavailable = state.get("unavailable_refs") or []
    return {"pending_refs": copy.deepcopy(problems), "unavailable_refs": copy.deepcopy(unavailable)}


def retention_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Group failure reasons for display; preserve every full fact in diagnostics."""
    from collections import Counter

    diagnostics = retention_diagnostics(result)
    if not diagnostics:
        return {}
    state = result["child_ref_promotion"]
    pending = state.get("pending_refs") or []
    problems, unavailable = diagnostics["pending_refs"], diagnostics["unavailable_refs"]
    reasons = Counter(str(row.get("reason") or "No failure reason was recorded.")
                      for row in (*problems, *unavailable) if isinstance(row, dict))
    return {"status": "problem" if problems or unavailable else
            "complete" if state.get("status") == "complete" else "pending",
            "pending_count": len(pending), "problem_count": len(problems) + len(unavailable),
            "problem_reasons": [{"reason": reason, "count": count} for reason, count in reasons.items()],
            "promoted_ref_count": state.get("promoted_ref_count", 0),
            "promoted_source_handle_count": state.get("promoted_source_handle_count", 0)}


def call_inventory_custodied(parent: Path, child: Path, task_id: str,
                             current: dict[str, Any], *, stop=None) -> bool:
    """Arm the same background duty before GC of old/cancelled or newly grown history.

    Manifest writers atomically replace files, changing their directory revision.
    Compare that cheap revision here; scanning and copying calls remains off the
    completion path. The no-live custody check owns whether GC may proceed.
    """
    from ouroboros.task_custody import _calls_revision, attempt_basis, fence_publication, publication_fence, task_custody_lock
    from ouroboros.task_results import write_task_result

    revision = _calls_revision(child, task_id)
    if revision is None:
        return True
    promotion = current.get("child_ref_promotion") or {}
    if promotion.get("call_inventory_preserved") is True and promotion.get("call_inventory_mtime_ns") == revision:
        return True
    with publication_fence(stop), task_custody_lock(parent, task_id, timeout_sec=0.5) as locked:
        if not locked:
            return False
        def owe(row, _incoming):
            fence_publication()
            if attempt_basis(row) != attempt_basis(current):
                return None
            state = copy.deepcopy(row.get("child_ref_promotion") or {})
            pending = list(state.get("pending_refs") or [])
            marker = {"kind": DEFERRED_KIND, "path": str(child), "reason": "background_history_retention"}
            if marker not in pending:
                pending.append(marker)
            state.update(schema_version=1, status="incomplete", pending_refs=pending)
            return {"status": row["status"], "child_ref_promotion": state}
        write_task_result(parent, task_id, current["status"], _field_projector=owe, strict_existing_dict=True)
    return False
