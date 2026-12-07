"""Export, loose materialization, container sealing, and child merge for ``sources.sqlite``."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import pathlib
import sqlite3
import stat
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from ouroboros import confined_files as cf, source_retention, task_source_store as tss, utils  # noqa: F401
from ouroboros.task_results import validate_task_id

CHECKPOINT_CATEGORY = tss.CHECKPOINT_CATEGORY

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
    else:
        raise error_cls(f"{prefix}unsupported container category {cat!r} for {rel_path}")
    return parts


def _iter_task_containers(
    roots: Iterable[Any], *, deadline: Optional[float] = None, strict: bool = False,
) -> Iterator[Tuple[pathlib.Path, str, pathlib.Path]]:
    for root in roots:
        if deadline is not None and time.monotonic() > deadline:
            return
        tr_dir = pathlib.Path(root) / "task_results"
        art_dir = tr_dir / "artifacts"
        if tss._is_link_or_junction(tr_dir) or tss._is_link_or_junction(art_dir):
            if strict:
                raise PermissionError(f"unsafe artifacts symlink: {tr_dir if tss._is_link_or_junction(tr_dir) else art_dir}")
            continue
        try:
            listing = os.scandir(art_dir)
        except FileNotFoundError:
            continue
        except OSError:
            if strict:
                raise
            continue
        with listing:
            for entry in listing:
                if deadline is not None and time.monotonic() > deadline:
                    return
                if entry.is_symlink() or tss._is_link_or_junction(pathlib.Path(entry.path)):
                    if strict:
                        raise PermissionError(f"unsafe task artifacts symlink: {entry.path}")
                    continue
                if not entry.is_dir(follow_symlinks=False):
                    continue
                sh_dir = pathlib.Path(entry.path) / "source_handles"
                db_path = sh_dir / tss.SOURCE_CONTAINER_NAME
                if strict:
                    if tss._is_link_or_junction(sh_dir):
                        raise PermissionError(f"unsafe source_handles symlink: {sh_dir}")
                    try:
                        st = db_path.lstat()
                    except (FileNotFoundError, NotADirectoryError):
                        continue
                    if stat.S_ISLNK(st.st_mode) or tss._is_link_or_junction(db_path) or not stat.S_ISREG(st.st_mode):
                        raise PermissionError(f"unsafe source container: {db_path}")
                    yield pathlib.Path(root), entry.name, db_path
                elif db_path.is_file() and not tss._is_link_or_junction(db_path):
                    yield pathlib.Path(root), entry.name, db_path


def seal_all_containers(drive_root: Any, *, strict: bool = False, wal_only: bool = False) -> None:
    """Seal every ``sources.sqlite`` under ``drive_root`` before a body handoff."""
    for root, _task_id, db_path in _iter_task_containers((drive_root,), strict=strict):
        tss.seal_container(db_path, strict=strict, anchor=root, wal_only=wal_only)


def _confined_parts(base: pathlib.Path, rel: str, error_cls: Any, prefix: str = "") -> List[str]:
    del base  # ConfinedDirectory treats base as the configured anchor and confines all descendant parts.
    parts = cf.relative_parts(rel)
    if not parts:
        raise error_cls(f"{prefix}unsafe relative export path: {rel}")
    return parts


def _confined_file_sha256(
    base: pathlib.Path, rel: str, error_cls: Any, *, prefix: str = "", sync_dirs: bool = False,
) -> Optional[str]:
    parts = _confined_parts(base, rel, error_cls, prefix)
    try:
        with contextlib.ExitStack() as stack:
            directory = stack.enter_context(cf.ConfinedDirectory(base))
            dirs = [directory]
            for part in parts[:-1]:
                directory = stack.enter_context(directory.child(part))
                dirs.append(directory)
            fh, _st = directory.open(parts[-1])
            with fh:
                h = hashlib.sha256()
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
                digest = h.hexdigest()
                if sync_dirs:
                    cf.sync_file(fh)
            if sync_dirs:
                for d in reversed(dirs):
                    d.sync_dir()
            return digest
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise error_cls(f"{prefix}unsafe loose target {rel}: {exc}") from exc


def _stream_verified_chunks(
    chunks: Iterable[bytes], out: Any, expected_sha: str, expected_size: int, error_cls: Any, rel: str, prefix: str,
) -> None:
    h = hashlib.sha256()
    written = 0
    for chunk in chunks:
        h.update(chunk)
        written += len(chunk)
        out.write(chunk)
    if (written, h.hexdigest()) != (int(expected_size), str(expected_sha)):
        raise error_cls(f"{prefix}container handle {rel} unavailable")
    out.flush()
    os.fsync(out.fileno())


def _write_confined_stream(
    base: pathlib.Path, rel: str, chunks: Iterable[bytes], expected_sha: str, expected_size: int, error_cls: Any,
    *, prefix: str = "", replace: bool = True,
) -> None:
    from ouroboros.temp_sweep import atomic_temp_path

    parts = _confined_parts(base, rel, error_cls, prefix)
    utils.assert_test_data_path(base.joinpath(*parts))
    tmp_name = atomic_temp_path(base.joinpath(*parts)).name
    try:
        if not os.path.lexists(base):
            tss._mkdir_and_sync_ancestors(base, anchor=base)
        with contextlib.ExitStack() as stack:
            directory = stack.enter_context(cf.ConfinedDirectory(base))
            dirs = [directory]
            for part in parts[:-1]:
                directory = stack.enter_context(directory.ensure_child(part, fsync_on_create=True))
                dirs.append(directory)
            directory.write_atomic_stream(
                parts[-1], tmp_name,
                lambda out: _stream_verified_chunks(chunks, out, expected_sha, expected_size, error_cls, rel, prefix),
                replace=replace,
            )
            for d in reversed(dirs[:-1]):
                d.sync_dir()
    except FileExistsError:
        if not replace:
            raise
        raise error_cls(f"{prefix}unsafe loose export target {rel}: target exists")
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR, errno.EEXIST, errno.EMLINK, errno.EACCES):
            raise error_cls(f"{prefix}unsafe loose export target {rel}: {exc}") from exc
        raise


def _retired_set_for(root: Any, task_id: str) -> set:
    from ouroboros.saved_state_retirement import retired_lines

    if root is None:
        return set()
    return {
        (str(item.get("folder") or ""), str(item.get("name") or ""), item.get("sha256"))
        for item in retired_lines(pathlib.Path(root), task_id, strict=True)
    }


def _is_retired_row(retired: set, rel_path: str, sha256: str) -> bool:
    if not retired:
        return False
    parts = pathlib.PurePosixPath(rel_path).parts
    if len(parts) != 3 or parts[0] != "source_handles" or parts[1] not in ("context_checkpoints", "working"):
        return False
    return (parts[1], parts[2], sha256) in retired or (parts[1], parts[2], None) in retired


def _can_replace_differing_loose(rel_path: str, category: str, row_sha: str) -> bool:
    from ouroboros.source_retention import source_handle_digest

    return category == CHECKPOINT_CATEGORY and bool(d := source_handle_digest(rel_path)) and d == row_sha


def _export_rows_locked(
    drive_root: pathlib.Path, tid: str, db_path: pathlib.Path, base: pathlib.Path, rel_prefix: str,
    categories: Optional[Iterable[str]], error_cls: Any, *, prefix: str = "", report: Optional[Dict[str, Any]] = None,
) -> int:
    from ouroboros.source_retention import source_handle_digest

    allowed_cats = set(categories) if categories is not None else None
    try:
        retired = _retired_set_for(drive_root, tid)
    except (OSError, ValueError) as exc:
        raise error_cls(f"{prefix}unreadable retirement ledger for {tid}: {exc}") from exc
    rows = [
        row for row in tss.list_sources(drive_root, tid, include_retired=False, container_path=db_path)
        if (allowed_cats is None or row["category"] in allowed_cats)
        and not _is_retired_row(retired, row["path"], row["sha256"])
    ]
    if not rows:
        return 0
    if report is not None:
        report["packs"] += 1
    exported = 0
    for row in rows:
        validate_container_namespace(row["path"], row["category"], error_cls, prefix=prefix)
        if row["category"] == CHECKPOINT_CATEGORY and (d := source_handle_digest(row["path"])) and d != row["sha256"]:
            raise error_cls(f"{prefix}checkpoint digest mismatch for {row['path']}")
        target_rel = f"{rel_prefix}{row['path']}"
        existing = _confined_file_sha256(base, target_rel, error_cls, prefix=prefix, sync_dirs=True)
        if existing == row["sha256"]:
            continue
        can_replace = _can_replace_differing_loose(row["path"], row["category"], row["sha256"])
        if existing is not None and not can_replace:
            raise error_cls(f"{prefix}conflicting loose file at {row['path']}; refusing overwrite")
        try:
            with contextlib.closing(tss.iter_source_chunks(drive_root, tid, row["path"], container_path=db_path)) as chunks:
                _write_confined_stream(
                    base, target_rel, chunks, row["sha256"], int(row["size"]),
                    error_cls, prefix=prefix, replace=can_replace,
                )
        except FileExistsError as exc:
            if _confined_file_sha256(base, target_rel, error_cls, prefix=prefix, sync_dirs=True) == row["sha256"]:
                continue
            raise error_cls(f"{prefix}conflicting loose file at {row['path']}; refusing overwrite: {exc}") from exc
        except error_cls:
            raise
        except (ValueError, sqlite3.Error) as exc:
            raise error_cls(f"{prefix}container handle {row['path']}: {exc}") from exc
        exported += 1
        if report is not None:
            report["handles"] += 1
            report["bytes"] += int(row["size"])
    return exported


def _materialize_container_rows(
    root: pathlib.Path, task_id: str, db_path: pathlib.Path, report: Dict[str, Any], *,
    categories: Optional[Iterable[str]] = None,
) -> None:
    from ouroboros.evidence_packs import EvidenceCorrupt

    tid = validate_task_id(task_id)
    with tss._container_lock(db_path, create_parent=False, anchor=root) as locked:
        if not locked:
            return
        tss._seal_container_unlocked(db_path, strict=True)
        _export_rows_locked(
            root, tid, db_path, root, f"task_results/artifacts/{tid}/",
            categories, EvidenceCorrupt, prefix="evidence_corrupt: ", report=report,
        )


def container_pending_restore_bytes(roots: Iterable[Any], *, categories: Optional[Iterable[str]] = None) -> int:
    from ouroboros.source_retention import source_handle_digest

    allowed_cats = set(categories) if categories is not None else None
    total = 0
    for root, task_id, db_path in _iter_task_containers(roots, strict=True):
        tid, root_p = validate_task_id(task_id), pathlib.Path(root)
        retired = _retired_set_for(root_p, tid)
        for row in tss.list_sources(root, task_id, include_retired=False, container_path=db_path):
            if (allowed_cats is not None and row["category"] not in allowed_cats) or _is_retired_row(retired, row["path"], row["sha256"]):
                continue
            validate_container_namespace(row["path"], row["category"], ValueError)
            if row["category"] == CHECKPOINT_CATEGORY and (d := source_handle_digest(row["path"])) and d != row["sha256"]:
                raise ValueError(f"checkpoint digest mismatch for {row['path']}")
            existing = _confined_file_sha256(root_p, f"task_results/artifacts/{tid}/{row['path']}", ValueError)
            if existing == row["sha256"]:
                continue
            if existing is not None and not _can_replace_differing_loose(row["path"], row["category"], row["sha256"]):
                raise ValueError(f"conflicting loose file at {row['path']}; refusing overwrite")
            total += int(row["size"])
    return total


def container_restore_checkpoint_handles(roots: Iterable[Any], report: Dict[str, Any]) -> None:
    for root, task_id, db_path in _iter_task_containers(roots, strict=True):
        _materialize_container_rows(root, task_id, db_path, report, categories=(CHECKPOINT_CATEGORY,))


def materialize_containers_for_older_body(roots: Iterable[Any], report: Dict[str, Any]) -> None:
    """Materialize all active container sources (checkpoints + residuals) before rolling back."""
    for root, task_id, db_path in _iter_task_containers(roots, strict=True):
        _materialize_container_rows(root, task_id, db_path, report, categories=None)


def _container_disk_stamp(db_path: pathlib.Path) -> Any:
    if tss._is_link_or_junction(db_path.parent):
        raise ValueError(f"unsafe container parent symlink: {db_path.parent}")
    parts: List[Any] = []
    any_present = False
    for suffix in ("", "-wal", "-journal"):
        p = pathlib.Path(f"{db_path}{suffix}")
        try:
            st = p.lstat()
        except FileNotFoundError:
            parts.append((p.name, None))
            continue
        if stat.S_ISLNK(st.st_mode) or tss._is_link_or_junction(p) or not stat.S_ISREG(st.st_mode):
            raise ValueError(f"unsafe child source container: {p}")
        any_present = True
        parts.append((p.name, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return tuple(parts) if any_present else "absent"


def child_container_stamp(drive: pathlib.Path, task_id: str) -> Any:
    """Zero-SQLite ``lstat`` stamp over ``drive``'s container + WAL/journal (``'absent'`` when none)."""
    return _container_disk_stamp(tss.container_path_for_task(drive, task_id))


def child_container_error_reason(exc: Exception) -> str:
    """Classify a child container exception into a ``task_custody`` retention reason."""
    from ouroboros import store as _store

    if isinstance(exc, (tss.ContainerLockBusy, tss.SourceContainerBusy, _store.StoreBusy)) or (
        isinstance(exc, sqlite3.OperationalError) and _store.busy(exc)
    ):
        return "store_busy"
    if isinstance(exc, ValueError) and not isinstance(exc, tss.SourceContainerError):
        return "child_artifact_store_unsafe"
    return "child_artifact_store_unreadable"


def export_sources_to_loose(
    drive_root: Any, task_id: str, *, target_root: Any = None,
    container_path: Any = None, categories: Optional[Iterable[str]] = None,
) -> int:
    """Materialize active sources from ``sources.sqlite`` back to loose files atomically under lock."""
    tid = validate_task_id(task_id)
    db_path = tss._resolve_db_path(drive_root, tid, container_path)
    if not os.path.lexists(db_path):
        return 0
    if tss._is_link_or_junction(db_path) or not db_path.is_file():
        raise ValueError(f"unsafe source container: {db_path}")
    with tss._container_lock(db_path, create_parent=False, anchor=drive_root) as locked:
        if not locked:
            return 0
        tss._seal_container_unlocked(db_path, strict=True)
        base, rel_prefix = (pathlib.Path(target_root), "") if target_root is not None else (pathlib.Path(drive_root), f"task_results/artifacts/{tid}/")
        return _export_rows_locked(pathlib.Path(drive_root), tid, db_path, base, rel_prefix, categories, ValueError)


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


def _record_amp(amp_totals: Dict[str, Tuple[int, int, int]], cat: str, size: int, delta: int) -> None:
    logical, stored, cnt = amp_totals.get(cat, (0, 0, 0))
    amp_totals[cat] = (logical + int(size), stored + int(delta), cnt + 1)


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
    group_rows: List[Tuple[Dict[str, Any], List[str]]], amp_totals: Dict[str, Tuple[int, int, int]],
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
            record_amp=False, verify_existing=True, preserve_retired=True, conflict_on_diff=True,
        )
        if res.get("preserved_retired"):
            continue
        if not tss.verify_source_sha256(canonical, task_id, target_rel, sha, size):
            raise ValueError(f"canonical container readback verification failed: {target_rel}")
        _record_amp(amp_totals, cat, size, res["stored_delta"])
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
        res = tss.put_source(
            canonical, task_id, target_rel, rewritten, category=cat, source_id=row["source_id"],
            record_amp=False, verify_existing=True,
        )
        if not tss.verify_source_sha256(canonical, task_id, target_rel, m_sha, m_size):
            raise ValueError(f"canonical container readback verification failed: {target_rel}")
        _record_amp(amp_totals, cat, m_size, res["stored_delta"])
        merged += 1
    return merged


def _merge_single_row(
    canonical: pathlib.Path, drive: pathlib.Path, task_id: str, child_db: pathlib.Path,
    row: Dict[str, Any], amp_totals: Dict[str, Tuple[int, int, int]], *, target_rel: Optional[str] = None,
) -> int:
    src_rel, sha, size, cat = row["path"], row["sha256"], int(row["size"]), row["category"]
    dst_rel = target_rel or src_rel
    if tss.verify_source_sha256(canonical, task_id, dst_rel, sha, size):
        return 0
    res = tss._put_with_chunks(
        canonical, task_id, dst_rel,
        lambda r=src_rel: tss.iter_source_chunks(drive, task_id, r, container_path=child_db),
        digest=sha, size=size, category=cat, source_id=row["source_id"],
        record_amp=False, verify_existing=True, preserve_retired=True, conflict_on_diff=True,
    )
    if res.get("preserved_retired"):
        return 0
    if not tss.verify_source_sha256(canonical, task_id, dst_rel, sha, size):
        raise ValueError(f"canonical container readback verification failed: {dst_rel}")
    _record_amp(amp_totals, cat, size, res["stored_delta"])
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
        retired_ledger = _retired_set_for(canonical, task_id) | _retired_set_for(drive, task_id)
        tss._seal_container_unlocked(child_db, strict=True)
        rows = tss.list_sources(drive, task_id, include_retired=False, container_path=child_db)
        merged = 0
        amp_totals: Dict[str, Tuple[int, int, int]] = {}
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
            if _is_retired_row(retired_ledger, row["path"], row["sha256"]):
                continue
            try:
                merged += _merge_single_row(canonical, drive, task_id, child_db, row, amp_totals)
            except tss.SourcePathConflict:
                tag = hashlib.sha256(f"{row['path']}\0{row['sha256']}\0{int(row['size'])}".encode("utf-8")).hexdigest()[:16]
                target_rel = f"source_handles/context_checkpoints/conflicts/{tag}/{'/'.join(parts[2:])}"
                merged += _merge_single_row(canonical, drive, task_id, child_db, row, amp_totals, target_rel=target_rel)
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
                        merged += _merge_single_row(canonical, drive, task_id, child_db, r, amp_totals)
                    continue
                except tss.SourcePathConflict:
                    pass
            merged += _merge_residual_conflict_group(canonical, drive, task_id, child_db, group_rows, amp_totals)
        if stamp_out is not None:
            stamp_out[:] = [_container_disk_stamp(child_db)]
    fence_publication()
    for cat, (logical, stored, cnt) in amp_totals.items():
        with contextlib.suppress(OSError, ValueError):
            tss.record_write_amp(canonical, logical_bytes=logical, stored_bytes=stored, category=cat, writes=cnt)
    return merged
