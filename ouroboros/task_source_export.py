"""Export, loose materialization, and child merge for ``sources.sqlite``."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import pathlib
import sqlite3
import stat
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from ouroboros import confined_files as cf, source_retention, task_source_store as tss, utils  # noqa: F401
from ouroboros import task_source_views as tsv
from ouroboros.task_results import validate_task_id

CHECKPOINT_CATEGORY = tss.CHECKPOINT_CATEGORY
CAPTURE_CATEGORY = "delegated_capture"  # a delegated run's captured files, at ``delegated_runs/<run>/...``
# What a body that a version switch starts reads of the task containers (``store_switch.container_target_kind``).
BEFORE_CONTAINERS, STEP_1, CURRENT = "before_containers", "step_1", "current"

_RESERVED_FILENAMES_CF = frozenset({
    ".artifact_manifest.json",
    ".artifact_manifest.json.lock",
    ".scratch_manifest.json",
    "verification_receipts.jsonl",
})
_RESERVED_CONTAINER_CF = frozenset(name.casefold() for name in tss.SOURCE_CONTAINER_FILES)


def validate_container_namespace(
    rel_path: Any, category: Any, error_cls: Any = ValueError, *, prefix: str = "",
) -> List[str]:
    """Validate that ``rel_path`` stays within the admitted prefix for ``category`` and avoids reserved names."""
    parts = cf.relative_parts(rel_path)
    if not parts:
        raise error_cls(f"{prefix}unsafe container relative path: {rel_path}")
    if any(part.casefold() in _RESERVED_FILENAMES_CF for part in parts):
        raise error_cls(f"{prefix}reserved artifact metadata path in container: {rel_path}")
    if len(parts) >= 2 and parts[0].casefold() == "source_handles" and parts[1].casefold() in _RESERVED_CONTAINER_CF:
        raise error_cls(f"{prefix}reserved source container path: {rel_path}")
    cat = str(category or "")
    if cat == tss.CHECKPOINT_CATEGORY:
        if len(parts) < 3 or parts[0] != "source_handles" or parts[1] != "context_checkpoints":
            raise error_cls(f"{prefix}checkpoint path outside source_handles/context_checkpoints/: {rel_path}")
    elif cat == "workspace_residual":
        if len(parts) < 2 or parts[0] != "workspace_residual":
            raise error_cls(f"{prefix}residual path outside workspace_residual/: {rel_path}")
    elif cat == CAPTURE_CATEGORY:
        if len(parts) < 3 or parts[0] != "delegated_runs":
            raise error_cls(f"{prefix}capture path outside delegated_runs/<run>/: {rel_path}")
    else:
        raise error_cls(f"{prefix}unsupported container category {cat!r} for {rel_path}")
    return parts


def _iter_task_containers(
    roots: Iterable[Any], *, deadline: Optional[float] = None, strict: bool = False,
) -> Iterator[Tuple[pathlib.Path, str, pathlib.Path]]:
    """Every task container under ``roots``, directory links followed. ``strict`` (the rollback export) raises on an
    unreadable artifacts folder and yields every container entry, a readable file or not (or one whose task folder
    cannot be entered), so the caller skips and records the one it cannot open (``_skip_record``)."""
    for root in roots:
        if deadline is not None and time.monotonic() > deadline:
            return
        art_dir = pathlib.Path(root) / "task_results" / "artifacts"
        try:
            listing = os.scandir(art_dir)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            if strict:
                raise
            continue
        with listing:
            for entry in listing:
                if deadline is not None and time.monotonic() > deadline:
                    return
                if not entry.is_dir():
                    continue
                db_path = pathlib.Path(entry.path) / "source_handles" / tss.SOURCE_CONTAINER_NAME
                try:
                    present = db_path.is_file() or (strict and os.path.lexists(db_path))
                except OSError:  # a task folder that cannot be entered: the strict caller skips and records it
                    present = strict
                if present:
                    yield pathlib.Path(root), entry.name, db_path


def _container_errors() -> Tuple[type, ...]:
    """What one container can raise when it cannot be read or locked (``ContainerLockBusy`` is an ``OSError``)."""
    from ouroboros.evidence_packs import EvidenceCorrupt
    from ouroboros.store import StoreError

    return (EvidenceCorrupt, sqlite3.Error, OSError, ValueError, StoreError)


def _skip_record(task_id: str, db_path: pathlib.Path, exc: BaseException) -> Dict[str, str]:
    return {"task_id": str(task_id), "container": str(db_path), "error": f"{type(exc).__name__}: {exc}"}


def _rows_to_write(
    root: pathlib.Path, tid: str, db_path: pathlib.Path, wanted: Optional[Callable[[Dict[str, Any]], bool]],
) -> List[Tuple[Dict[str, Any], pathlib.Path]]:
    """The active, not retired rows ``wanted`` accepts (every row when None), each with its loose target in the task's
    own folder (``db_path``'s, a linked ``task_results`` or task folder followed), whose target is absent or, for a
    checkpoint whose name carries its digest, holds other bytes: what the export writes and the sizing sums. A present
    target that holds the row's bytes, or any present non-checkpoint target, is left alone. A row outside its
    namespace, or a checkpoint whose name carries another digest, raises ``ValueError``."""
    from ouroboros.artifacts import stream_artifact_file
    from ouroboros.source_retention import source_handle_digest

    retired = tsv.retired_keys(root, tid)
    pending = []
    for row in tss.list_sources(root, tid, include_retired=False, container_path=db_path):
        if (wanted is not None and not wanted(row)) or tsv.row_retired(retired, row["path"], row["sha256"]):
            continue
        parts = validate_container_namespace(row["path"], row["category"], ValueError)
        digest = source_handle_digest(row["path"]) if row["category"] == CHECKPOINT_CATEGORY else None
        if digest and digest != row["sha256"]:
            raise ValueError(f"checkpoint digest mismatch for {row['path']}")
        target = db_path.parent.parent.joinpath(*parts)
        if not target.exists() or (digest and stream_artifact_file(target)["sha256"] != row["sha256"]):
            pending.append((row, target))
    return pending


def _materialize_container_rows(
    root: pathlib.Path, task_id: str, db_path: pathlib.Path, report: Dict[str, Any],
    wanted: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> None:
    """Write each ``_rows_to_write`` row back as its loose file under the container lock (the store's read verifies
    every piece and the whole-source SHA-256; ``utils.write_bytes_atomic`` writes a temp and renames it over a damaged
    copy). The rows stay in the container."""
    tid = validate_task_id(task_id)
    with tss._container_lock(db_path, create_parent=False) as locked:
        if not locked:
            return
        rows = _rows_to_write(root, tid, db_path, wanted)
        if rows:
            report["packs"] += 1
        for row, target in rows:
            raw = tss.get_source_bytes(root, tid, row["path"], container_path=db_path)
            if raw is None:
                continue
            utils.write_bytes_atomic(target, raw)
            report["handles"] += 1
            report["bytes"] += int(row["size"])


def container_pending_restore_bytes(roots: Iterable[Any]) -> int:
    """Raw bytes of the checkpoint rows a rollback export would write. A container that cannot be read is skipped
    (the export skips and records it the same way)."""
    total = 0
    for root, task_id, db_path in _iter_task_containers(roots, strict=True):
        try:
            total += _container_pending_bytes(pathlib.Path(root), task_id, db_path)
        except _container_errors():
            continue
    return total


def _container_pending_bytes(root_p: pathlib.Path, task_id: str, db_path: pathlib.Path) -> int:
    return sum(int(row["size"]) for row, _target in _rows_to_write(root_p, validate_task_id(task_id), db_path, _is_checkpoint))


def container_restore_checkpoint_handles(roots: Iterable[Any], report: Dict[str, Any]) -> None:
    materialize_containers_for_older_body(roots, report)


def materialize_containers_for_older_body(roots: Iterable[Any], report: Dict[str, Any]) -> None:
    """Write the checkpoint rows of every container back as loose files before rolling back (no older body reads
    ``workspace_residual`` rows). A container that cannot be read or locked is skipped and listed in
    ``report["skipped_containers"]``; the others are exported and its bytes stay on disk."""
    for root, task_id, db_path in _iter_task_containers(roots, strict=True):
        try:
            _materialize_container_rows(root, task_id, db_path, report, _is_checkpoint)
        except _container_errors() as exc:
            report.setdefault("skipped_containers", []).append(_skip_record(task_id, db_path, exc))


def _is_checkpoint(row: Dict[str, Any]) -> bool:
    return row["category"] == CHECKPOINT_CATEGORY


def _open_capture_dirs(drive: pathlib.Path, report: Dict[str, Any]) -> set:
    """``(task id, capture folder name)`` of every delegated run on ``drive`` whose capture is not yet applied or
    disposed (``patch_captured`` without ``patch_disposed``). A custody that cannot be read is recorded in
    ``report["skipped_containers"]`` and names none."""
    from ouroboros import delegate_custody as custody

    try:
        return {(run.task_id, custody.delegated_capture_dir(drive, run.task_id, custody.capture_key(run)).name)
                for run in custody.replay(drive).values() if run.patch_captured and not run.patch_disposed}
    except _container_errors() as exc:
        report.setdefault("skipped_containers", []).append(_skip_record("", custody.event_log_path(drive), exc))
        return set()


def _task_over(drive: pathlib.Path, task_id: str) -> bool:
    """Whether ``task_id``'s result on ``drive`` is terminal. An absent or unreadable result reads as not over, so its
    captures are written."""
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result

    try:
        result = load_task_result(drive, task_id, strict=True)
    except _container_errors():
        return False
    return isinstance(result, dict) and result.get("status") in _TRULY_TERMINAL_STATUSES


def export_for_older_body(drive: Any, target_kind: str, report: Dict[str, Any]) -> None:
    """The task containers' share of the export at a version switch (``store_switch.export_sources_for_older_body`` decides
    ``target_kind``): for a body ``BEFORE_CONTAINERS`` every active, not retired checkpoint; for it and a ``STEP_1``
    body the captures an older body may still open, every ``delegated_capture`` row of a run whose capture is not yet
    applied or disposed and of every task that is not over. Each is written as its loose file at its logical address
    (``_materialize_container_rows``). A ``CURRENT`` body reads the containers: nothing is written. A container that
    cannot be read or written is skipped and listed in ``report["skipped_containers"]``; no row is ever deleted."""
    drive = pathlib.Path(drive)
    open_captures: Optional[set] = None
    over: Dict[str, bool] = {}

    def wanted(task_id: str, row: Dict[str, Any]) -> bool:
        nonlocal open_captures
        if row["category"] == CHECKPOINT_CATEGORY:
            return target_kind == BEFORE_CONTAINERS
        if row["category"] != CAPTURE_CATEGORY or target_kind == CURRENT:
            return False
        if open_captures is None:
            open_captures = _open_capture_dirs(drive, report)
        if (task_id, cf.relative_parts(row["path"])[1]) in open_captures:
            return True
        if task_id not in over:
            over[task_id] = _task_over(drive, task_id)
        return not over[task_id]

    for root, task_id, db_path in _iter_task_containers([drive], strict=True):
        try:
            _materialize_container_rows(root, task_id, db_path, report, functools.partial(wanted, task_id))
        except _container_errors() as exc:
            report.setdefault("skipped_containers", []).append(_skip_record(task_id, db_path, exc))


def _container_disk_stamp(db_path: pathlib.Path) -> Any:
    parts: List[Any] = []
    any_present = False
    for suffix in ("", "-wal", "-journal"):
        p = pathlib.Path(f"{db_path}{suffix}")
        try:
            st = p.stat()
        except FileNotFoundError:
            parts.append((p.name, None))
            continue
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"unsafe child source container: {p}")
        any_present = True
        parts.append((p.name, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return tuple(parts) if any_present else "absent"


def child_container_stamp(drive: pathlib.Path, task_id: str) -> Any:
    """Zero-SQLite ``stat`` stamp over ``drive``'s container + WAL/journal (``'absent'`` when none)."""
    return _container_disk_stamp(tss.container_path_for_task(drive, task_id))


def child_container_error_reason(exc: Exception) -> str:
    """Classify a child container exception into a ``task_custody`` retention reason."""
    from ouroboros import store as _store

    if isinstance(exc, (tss.ContainerLockBusy, _store.StoreBusy)) or (
        isinstance(exc, sqlite3.OperationalError) and _store.busy(exc)
    ):
        return "store_busy"
    if isinstance(exc, ValueError) and not isinstance(exc, tss.SourceContainerError):
        return "child_artifact_store_unsafe"
    return "child_artifact_store_unreadable"


def merge_child_container(
    canonical: pathlib.Path, drive: pathlib.Path, task_id: str, *, error_cls: Any = None,
    stamp_out: Optional[List[Any]] = None,
) -> int:
    """Merge all active rows from child drive's ``sources.sqlite`` into ``canonical`` under child container lock."""
    from ouroboros.task_custody import PublicationClosed

    try:
        return _merge_child_container_inner(canonical, drive, task_id, stamp_out=stamp_out)
    except PublicationClosed:
        raise
    except Exception as exc:
        if error_cls is not None:
            raise error_cls(exc) from exc
        raise


def _rewrite_conflict_manifest(
    raw_bytes: bytes, old_prefix: str, new_prefix: str,
    canonical: pathlib.Path, task_id: str, remapped: Dict[str, Tuple[str, str, int]],
) -> bytes:
    doc = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("child residual manifest is not a JSON object")
    changed = False

    def _verify_ref(old_ref: str, exp_sha: Any = None, exp_size: Any = None) -> str:
        nonlocal changed
        new_ref = (new_prefix + old_ref[len(old_prefix):]) if old_ref.startswith(old_prefix) else old_ref
        if new_ref != old_ref:
            changed = True
        if new_ref != old_ref and old_ref in remapped:
            r_rel, r_sha, r_size = remapped[old_ref]
            if r_rel != new_ref or not tss.verify_source_sha256(canonical, task_id, r_rel, r_sha, r_size):
                raise ValueError(f"remapped residual artifact missing in canonical container: {r_rel}")
            if exp_sha and exp_sha != r_sha:
                raise ValueError(f"residual manifest checksum mismatch for {new_ref}")
            if exp_size is not None and int(exp_size) != int(r_size):
                raise ValueError(f"residual manifest size mismatch for {new_ref}")
        elif new_ref != old_ref:
            if not exp_sha or exp_size is None or not tss.verify_source_sha256(canonical, task_id, new_ref, str(exp_sha), int(exp_size)):
                raise ValueError(f"remapped residual artifact unverified in canonical container: {new_ref}")
        return new_ref

    if isinstance(doc.get("bundle"), str) and doc["bundle"]:
        old_b = doc["bundle"]
        b_meta = remapped.get(old_b)
        if b_meta is None:
            raise ValueError(f"remapped residual bundle missing from child capture group: {old_b}")
        doc["bundle"] = _verify_ref(old_b, b_meta[1], b_meta[2])
    files = doc.get("files")
    if isinstance(files, dict):
        for entry in files.values():
            if isinstance(entry, dict) and isinstance(entry.get("blob"), str) and entry["blob"]:
                entry["blob"] = _verify_ref(entry["blob"], entry.get("sha256"), entry.get("size"))
    return (utils.json_dumps_utf8(doc, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8") if changed else raw_bytes


def _merge_residual_conflict_group(
    canonical: pathlib.Path, drive: pathlib.Path, task_id: str, child_db: pathlib.Path,
    group_rows: List[Tuple[Dict[str, Any], List[str]]],
) -> int:
    from ouroboros.task_custody import fence_publication

    sorted_rows = sorted(group_rows, key=lambda pair: str(pair[0]["path"]))
    sig_lines = "\n".join(f"{r['path']}\0{r['sha256']}\0{int(r['size'])}" for r, _p in sorted_rows)
    group_tag = hashlib.sha256(sig_lines.encode("utf-8")).hexdigest()[:16]
    sample_parts = sorted_rows[0][1]
    is_dir_group = len(sample_parts) >= 3
    old_prefix = f"workspace_residual/{sample_parts[1]}/" if is_dir_group else ""
    new_prefix = f"workspace_residual/conflicts/{group_tag}/{sample_parts[1]}/" if is_dir_group else f"workspace_residual/conflicts/{group_tag}/"
    remapped: Dict[str, Tuple[str, str, int]] = {}
    manifest_items: List[Tuple[Dict[str, Any], List[str]]] = []
    merged = 0
    for row, parts in sorted_rows:
        if is_dir_group and len(parts) == 3 and parts[2] == "manifest.json":
            manifest_items.append((row, parts))
            continue
        fence_publication()
        rel, sha, size, cat = row["path"], row["sha256"], int(row["size"]), row["category"]
        target_rel = (new_prefix + rel[len(old_prefix):]) if is_dir_group else f"{new_prefix}{parts[1]}"
        remapped[rel] = (target_rel, sha, size)
        if tss.verify_source_sha256(canonical, task_id, target_rel, sha, size):
            continue
        res = tss._put_with_chunks(
            canonical, task_id, target_rel,
            lambda r=rel: tss.iter_source_chunks(drive, task_id, r, container_path=child_db),
            digest=sha, size=size, category=cat, source_id=row["source_id"],
            preserve_retired=True, conflict_on_diff=True,
        )
        if res.get("preserved_retired"):
            continue
        if not tss.verify_source_sha256(canonical, task_id, target_rel, sha, size):
            raise ValueError(f"canonical container readback verification failed: {target_rel}")
        merged += 1
    for row, _parts in manifest_items:
        fence_publication()
        rel, cat = row["path"], row["category"]
        with contextlib.closing(tss.iter_source_chunks(drive, task_id, rel, container_path=child_db)) as manifest_chunks:
            raw_manifest = b"".join(manifest_chunks)
        rewritten = _rewrite_conflict_manifest(raw_manifest, old_prefix, new_prefix, canonical, task_id, remapped)
        m_sha, m_size = hashlib.sha256(rewritten).hexdigest(), len(rewritten)
        target_rel = f"{new_prefix}manifest.json"
        if tss.verify_source_sha256(canonical, task_id, target_rel, m_sha, m_size):
            continue
        tss.put_source(
            canonical, task_id, target_rel, rewritten, category=cat, source_id=row["source_id"],
        )
        if not tss.verify_source_sha256(canonical, task_id, target_rel, m_sha, m_size):
            raise ValueError(f"canonical container readback verification failed: {target_rel}")
        merged += 1
    return merged


def _merge_single_row(
    canonical: pathlib.Path, drive: pathlib.Path, task_id: str, child_db: pathlib.Path,
    row: Dict[str, Any], *, target_rel: Optional[str] = None,
) -> int:
    src_rel, sha, size, cat = row["path"], row["sha256"], int(row["size"]), row["category"]
    dst_rel = target_rel or src_rel
    if tss.verify_source_sha256(canonical, task_id, dst_rel, sha, size):
        return 0
    res = tss._put_with_chunks(
        canonical, task_id, dst_rel,
        lambda r=src_rel: tss.iter_source_chunks(drive, task_id, r, container_path=child_db),
        digest=sha, size=size, category=cat, source_id=row["source_id"],
        preserve_retired=True, conflict_on_diff=True,
    )
    if res.get("preserved_retired"):
        return 0
    if not tss.verify_source_sha256(canonical, task_id, dst_rel, sha, size):
        raise ValueError(f"canonical container readback verification failed: {dst_rel}")
    return 1


def _merge_child_container_inner(
    canonical: pathlib.Path, drive: pathlib.Path, task_id: str, *,
    stamp_out: Optional[List[Any]] = None,
) -> int:
    from ouroboros.task_custody import fence_publication

    child_db = tss.container_path_for_task(drive, task_id)
    if not os.path.lexists(child_db):
        if stamp_out is not None:
            stamp_out[:] = [_container_disk_stamp(child_db)]
        return 0
    if tss._is_link_or_junction(child_db) or not child_db.is_file():
        raise ValueError(f"unsafe child source container: {child_db}")
    with tss._container_lock(child_db, create_parent=False) as locked:
        if not locked:
            if stamp_out is not None:
                stamp_out[:] = [_container_disk_stamp(child_db)]
            return 0
        fence_publication()
        retired_ledger = tsv.retired_keys(canonical, task_id) | tsv.retired_keys(drive, task_id)
        rows = tss.list_sources(drive, task_id, include_retired=False, container_path=child_db)
        merged = 0
        residual_groups: Dict[Tuple[str, ...], List[Tuple[Dict[str, Any], List[str]]]] = {}
        from ouroboros.source_retention import source_handle_digest
        for row in rows:
            parts = validate_container_namespace(row["path"], row["category"], ValueError)
            if row["category"] == "workspace_residual":
                gkey = tuple(parts[:2]) if len(parts) >= 3 else tuple(parts)
                residual_groups.setdefault(gkey, []).append((row, parts))
                continue
            if (d := source_handle_digest(row["path"])) and d != row["sha256"]:
                raise ValueError(f"child checkpoint digest mismatch: {row['path']}")
            fence_publication()
            if tsv.row_retired(retired_ledger, row["path"], row["sha256"]):
                continue
            try:
                merged += _merge_single_row(canonical, drive, task_id, child_db, row)
            except tss.SourcePathConflict:
                tag = hashlib.sha256(f"{row['path']}\0{row['sha256']}\0{int(row['size'])}".encode("utf-8")).hexdigest()[:16]
                target_rel = f"source_handles/context_checkpoints/conflicts/{tag}/{'/'.join(parts[2:])}"
                merged += _merge_single_row(canonical, drive, task_id, child_db, row, target_rel=target_rel)
        for group_rows in residual_groups.values():
            fence_publication()
            has_conflict = False
            for r, _parts in group_rows:
                existing = tss.get_source_info(canonical, task_id, r["path"], include_retired=True)
                if existing is not None and (existing["sha256"] != r["sha256"] or int(existing["size"]) != int(r["size"])):
                    has_conflict = True
                    break
            if not has_conflict:
                try:
                    for r, _parts in group_rows:
                        fence_publication()
                        merged += _merge_single_row(canonical, drive, task_id, child_db, r)
                    continue
                except tss.SourcePathConflict:
                    pass
            merged += _merge_residual_conflict_group(canonical, drive, task_id, child_db, group_rows)
        if stamp_out is not None:
            stamp_out[:] = [_container_disk_stamp(child_db)]
    fence_publication()
    return merged
