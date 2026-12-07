"""Export, loose materialization, container sealing, and child merge for ``sources.sqlite``."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import pathlib
import sqlite3
import stat
import time
import uuid
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from ouroboros import confined_files as cf, task_source_store as tss, utils
from ouroboros.task_results import validate_task_id

CHECKPOINT_CATEGORY = tss.CHECKPOINT_CATEGORY

_RESERVED_FILENAMES_CF = frozenset({
    ".scratch_manifest.json",
    "artifacts_manifest.json",
    "artifacts_manifest.json.lock",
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
        if tr_dir.is_symlink() or art_dir.is_symlink():
            if strict:
                raise PermissionError(f"unsafe artifacts symlink: {tr_dir if tr_dir.is_symlink() else art_dir}")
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
                if not entry.is_dir(follow_symlinks=False):
                    continue
                sh_dir = pathlib.Path(entry.path) / "source_handles"
                db_path = sh_dir / tss.SOURCE_CONTAINER_NAME
                if strict:
                    if sh_dir.is_symlink():
                        raise PermissionError(f"unsafe source_handles symlink: {sh_dir}")
                    try:
                        st = db_path.lstat()
                    except (FileNotFoundError, NotADirectoryError):
                        continue
                    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                        raise PermissionError(f"unsafe source container: {db_path}")
                    yield pathlib.Path(root), entry.name, db_path
                elif db_path.is_file() and not db_path.is_symlink():
                    yield pathlib.Path(root), entry.name, db_path


def seal_all_containers(drive_root: Any, *, strict: bool = False) -> None:
    """Seal every ``sources.sqlite`` under ``drive_root`` before a body handoff."""
    for _root, _task_id, db_path in _iter_task_containers((drive_root,), strict=strict):
        tss.seal_container(db_path, strict=strict)


def _confined_parts(base: pathlib.Path, rel: str, error_cls: Any, prefix: str = "") -> List[str]:
    if base.is_symlink():
        raise error_cls(f"{prefix}export base is a symlink: {base}")
    parts = cf.relative_parts(rel)
    if not parts:
        raise error_cls(f"{prefix}unsafe relative export path: {rel}")
    return parts


def _confined_file_sha256(base: pathlib.Path, rel: str, error_cls: Any, *, prefix: str = "") -> Optional[str]:
    parts = _confined_parts(base, rel, error_cls, prefix)
    try:
        with cf.confined_directory(base, parts[:-1]) as directory:
            fh, _st = directory.open(parts[-1])
            with fh:
                h = hashlib.sha256()
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
                return h.hexdigest()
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


def _fsync_dir_fd(fd: int) -> None:
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in utils._FOLDER_SYNC_UNSUPPORTED:
            raise


def _write_confined_stream(
    base: pathlib.Path, rel: str, chunks: Iterable[bytes], expected_sha: str, expected_size: int, error_cls: Any,
    *, prefix: str = "",
) -> None:
    parts = _confined_parts(base, rel, error_cls, prefix)
    utils.assert_test_data_path(base.joinpath(*parts))
    tmp_name = f".{parts[-1]}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}"
    if not cf.POSIX_CONFINED:
        cur = base
        for part in parts:
            cur = cur / part
            if cur.is_symlink():
                raise error_cls(f"{prefix}loose target traverses symlink: {cur}")
        if not cur.resolve(strict=False).is_relative_to(base.resolve(strict=False)):
            raise error_cls(f"{prefix}loose target escapes root: {cur}")
        with contextlib.suppress(FileNotFoundError):
            if not stat.S_ISREG(cur.lstat().st_mode):
                raise error_cls(f"{prefix}loose target is non-regular: {rel}")
        cur.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cur.with_name(tmp_name)
        try:
            with tmp_path.open("wb") as out:
                _stream_verified_chunks(chunks, out, expected_sha, expected_size, error_cls, rel, prefix)
            os.replace(tmp_path, cur)
            tmp_name = ""
        finally:
            if tmp_name:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
        return
    if not base.exists():
        base.mkdir(parents=True, exist_ok=True)
    cur_fd = os.open(base, cf.DIR_FLAGS)
    open_tmp = ""
    try:
        for part in parts[:-1]:
            try:
                nxt_fd = os.open(part, cf.DIR_FLAGS, dir_fd=cur_fd)
            except FileNotFoundError:
                created = False
                try:
                    os.mkdir(part, 0o755, dir_fd=cur_fd)
                    created = True
                except FileExistsError:
                    pass
                if created:
                    _fsync_dir_fd(cur_fd)
                nxt_fd = os.open(part, cf.DIR_FLAGS, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt_fd
        leaf = parts[-1]
        with contextlib.suppress(FileNotFoundError):
            if not stat.S_ISREG(os.stat(leaf, dir_fd=cur_fd, follow_symlinks=False).st_mode):
                raise error_cls(f"{prefix}loose target is non-regular: {rel}")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        fd = os.open(tmp_name, flags, 0o644, dir_fd=cur_fd)
        open_tmp = tmp_name
        with os.fdopen(fd, "wb") as out:
            _stream_verified_chunks(chunks, out, expected_sha, expected_size, error_cls, rel, prefix)
        os.replace(open_tmp, leaf, src_dir_fd=cur_fd, dst_dir_fd=cur_fd)
        open_tmp = ""
        _fsync_dir_fd(cur_fd)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR, errno.EEXIST, errno.EMLINK):
            raise error_cls(f"{prefix}unsafe loose export target {rel}: {exc}") from exc
        raise
    finally:
        if open_tmp:
            with contextlib.suppress(OSError):
                os.unlink(open_tmp, dir_fd=cur_fd)
        os.close(cur_fd)


def _materialize_container_rows(
    root: pathlib.Path, task_id: str, db_path: pathlib.Path, report: Dict[str, Any], *,
    categories: Optional[Iterable[str]] = None,
) -> None:
    from ouroboros.evidence_packs import EvidenceCorrupt

    allowed_cats = set(categories) if categories is not None else None
    tid = validate_task_id(task_id)
    with tss._container_lock(db_path, create_parent=False):
        tss._seal_container_unlocked(db_path, strict=True)
        rows = tss.list_sources(root, task_id, include_retired=False, container_path=db_path)
        if allowed_cats is not None:
            rows = [row for row in rows if row["category"] in allowed_cats]
        if not rows:
            return
        report["packs"] += 1
        for row in rows:
            validate_container_namespace(row["path"], row["category"], EvidenceCorrupt, prefix="evidence_corrupt: ")
            root_rel = f"task_results/artifacts/{tid}/{row['path']}"
            if _confined_file_sha256(root, root_rel, EvidenceCorrupt, prefix="evidence_corrupt: ") == row["sha256"]:
                continue
            try:
                chunks = tss.iter_source_chunks(root, task_id, row["path"], container_path=db_path)
                _write_confined_stream(root, root_rel, chunks, row["sha256"], int(row["size"]), EvidenceCorrupt, prefix="evidence_corrupt: ")
            except EvidenceCorrupt:
                raise
            except (ValueError, sqlite3.Error) as exc:
                raise EvidenceCorrupt(f"evidence_corrupt: container handle {row['path']}: {exc}") from exc
            report["handles"] += 1
            report["bytes"] += int(row["size"])


def container_pending_restore_bytes(roots: Iterable[Any], *, categories: Optional[Iterable[str]] = None) -> int:
    allowed_cats = set(categories) if categories is not None else None
    total = 0
    for root, task_id, db_path in _iter_task_containers(roots, strict=True):
        tid, root_p = validate_task_id(task_id), pathlib.Path(root)
        for row in tss.list_sources(root, task_id, include_retired=False, container_path=db_path):
            if allowed_cats is not None and row["category"] not in allowed_cats:
                continue
            validate_container_namespace(row["path"], row["category"], ValueError)
            if _confined_file_sha256(root_p, f"task_results/artifacts/{tid}/{row['path']}", ValueError) != row["sha256"]:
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
    if db_path.parent.is_symlink():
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
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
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

    if isinstance(exc, (tss.ContainerLockBusy, _store.StoreBusy)) or (isinstance(exc, sqlite3.OperationalError) and _store.busy(exc)):
        return "store_busy"
    if isinstance(exc, ValueError) and not isinstance(exc, tss.SourceContainerError):
        return "child_artifact_store_unsafe"
    return "child_artifact_store_unreadable"


def export_sources_to_loose(
    drive_root: Any, task_id: str, *, target_root: Any = None,
    container_path: Any = None, categories: Optional[Iterable[str]] = None,
) -> int:
    """Materialize active sources from ``sources.sqlite`` back to loose files atomically."""
    allowed_cats = set(categories) if categories is not None else None
    rows = tss.list_sources(drive_root, task_id, include_retired=False, container_path=container_path)
    base = pathlib.Path(target_root) if target_root is not None else pathlib.Path(drive_root) / "task_results" / "artifacts" / validate_task_id(task_id)
    exported = 0
    for row in rows:
        if allowed_cats is not None and row["category"] not in allowed_cats:
            continue
        rel = row["path"]
        validate_container_namespace(rel, row["category"], ValueError)
        if _confined_file_sha256(base, rel, ValueError) == row["sha256"]:
            continue
        chunks = tss.iter_source_chunks(drive_root, task_id, rel, container_path=container_path)
        _write_confined_stream(base, rel, chunks, row["sha256"], int(row["size"]), ValueError)
        exported += 1
    return exported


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


def _merge_child_container_inner(
    canonical: pathlib.Path, drive: pathlib.Path, task_id: str, *,
    stamp_out: Optional[List[Any]] = None,
) -> int:
    from ouroboros.task_custody import fence_publication

    child_db = tss.container_path_for_task(drive, task_id)
    if not child_db.exists():
        if stamp_out is not None:
            stamp_out[:] = [_container_disk_stamp(child_db)]
        return 0
    if child_db.is_symlink() or not child_db.is_file():
        raise ValueError(f"unsafe child source container: {child_db}")
    with tss._container_lock(child_db, create_parent=False):
        fence_publication()
        tss._seal_container_unlocked(child_db, strict=True)
        rows = tss.list_sources(drive, task_id, include_retired=False, container_path=child_db)
        merged = 0
        amp_totals: Dict[str, Tuple[int, int, int]] = {}
        for row in rows:
            fence_publication()
            rel, sha, size, cat = row["path"], row["sha256"], int(row["size"]), row["category"]
            parts = validate_container_namespace(rel, cat, ValueError)
            if tss.verify_source_sha256(canonical, task_id, rel, sha, size):
                continue

            def _chunks(r: str = rel) -> Iterator[bytes]:
                return tss.iter_source_chunks(drive, task_id, r, container_path=child_db)

            target_rel = rel
            try:
                res = tss._put_with_chunks(
                    canonical, task_id, target_rel, _chunks,
                    digest=sha, size=size, category=cat, source_id=row["source_id"],
                    record_amp=False, verify_existing=True,
                    preserve_retired=True, conflict_on_diff=True,
                )
            except tss.SourcePathConflict:
                tag = hashlib.sha256(f"{rel}\0{sha}\0{size}".encode("utf-8")).hexdigest()[:16]
                if cat == tss.CHECKPOINT_CATEGORY:
                    target_rel = f"source_handles/context_checkpoints/conflicts/{tag}/{'/'.join(parts[2:])}"
                else:
                    target_rel = f"workspace_residual/conflicts/{tag}/{'/'.join(parts[1:])}"
                if tss.verify_source_sha256(canonical, task_id, target_rel, sha, size):
                    continue
                res = tss._put_with_chunks(
                    canonical, task_id, target_rel, _chunks,
                    digest=sha, size=size, category=cat, source_id=row["source_id"],
                    record_amp=False, verify_existing=True,
                    preserve_retired=True, conflict_on_diff=True,
                )
            if res.get("preserved_retired"):
                continue
            if not tss.verify_source_sha256(canonical, task_id, target_rel, sha, size):
                raise ValueError(f"canonical container readback verification failed: {target_rel}")
            logical, stored, cnt = amp_totals.get(cat, (0, 0, 0))
            amp_totals[cat] = (logical + size, stored + int(res["stored_delta"]), cnt + 1)
            merged += 1
        if stamp_out is not None:
            stamp_out[:] = [_container_disk_stamp(child_db)]
    fence_publication()
    for cat, (logical, stored, cnt) in amp_totals.items():
        with contextlib.suppress(OSError, ValueError):
            tss.record_write_amp(canonical, logical_bytes=logical, stored_bytes=stored, category=cat, writes=cnt)
    return merged
