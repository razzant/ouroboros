"""Virtual directory/read/search views, confinement, custody merge, and switch bridges for ``sources.sqlite``."""

from __future__ import annotations

import contextlib, errno, hashlib, os, pathlib, re, shutil, sqlite3, stat, tempfile, time, uuid
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from ouroboros import task_source_store as tss, utils
from ouroboros.task_results import validate_task_id

CHECKPOINT_CATEGORY = tss.CHECKPOINT_CATEGORY


class ContainerEntryStat:
    """Minimal stat-compatible descriptor for a worked copy inside ``sources.sqlite``."""

    __slots__ = (
        "st_mode", "st_ino", "st_dev", "st_size", "st_mtime_ns", "st_mtime",
        "st_blocks", "is_container", "rel_path", "sha256", "container_path",
    )

    def __init__(self, *, size: int, mtime_ns: int, rel_path: str, sha256: str, container_path: pathlib.Path) -> None:
        self.st_mode, self.st_ino, self.st_dev = 0o100644, 0, 0
        self.st_size, self.st_mtime_ns = int(size), int(mtime_ns)
        self.st_mtime, self.st_blocks = mtime_ns / 1e9, (int(size) + 511) // 512
        self.is_container, self.rel_path, self.sha256, self.container_path = True, rel_path, sha256, container_path


def _parse_iso_ns(stamp: str) -> int:
    try:
        return int(datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp() * 1e9)
    except Exception:
        return 0


def _artifact_path_parts(target: pathlib.Path) -> Optional[Tuple[pathlib.Path, str, Tuple[str, ...]]]:
    parts = pathlib.Path(target).parts
    idx = next((i for i in range(len(parts) - 3, -1, -1) if parts[i : i + 2] == ("task_results", "artifacts")), None)
    if idx is None:
        return None
    try:
        tid = validate_task_id(parts[idx + 2])
    except ValueError:
        return None
    return pathlib.Path(*parts[:idx]), tid, tuple(parts[idx + 3 :])


def _packed_checkpoint_names(root: pathlib.Path, task_id: str) -> Dict[str, str]:
    from ouroboros import evidence_packs as packs

    if not packs.packs_dir(root).is_dir():
        return {}
    return packs.packed_handle_packs(root, task_id, include_container=False) or {}


def _translate_container_error(exc: BaseException, label: str) -> BaseException:
    from ouroboros import store
    from ouroboros.evidence_packs import EvidenceCorrupt, EvidenceUnavailable, _damaged

    if isinstance(exc, (EvidenceCorrupt, EvidenceUnavailable)):
        return exc
    if isinstance(exc, sqlite3.Error):
        if store.busy(exc):
            return EvidenceUnavailable(f"evidence_unavailable: container busy ({label}): {exc}", reason="busy")
        if _damaged(exc):
            return EvidenceCorrupt(f"evidence_corrupt: container damaged ({label}): {exc}")
        return EvidenceUnavailable(f"evidence_unavailable: container unreadable ({label}): {exc}", reason="unreadable")
    return EvidenceCorrupt(f"evidence_corrupt: container handle {label}: {exc}")


def container_handle_info(root: Any, task_id: str, rel_path: str) -> Optional[Dict[str, Any]]:
    try:
        info = tss.get_source_info(root, task_id, rel_path)
    except (sqlite3.Error, ValueError) as exc:
        raise _translate_container_error(exc, rel_path) from exc
    return {"size": int(info["size"]), "sha256": info["sha256"], "loose": False} if info else None


def container_handle_bytes(root: Any, task_id: str, rel_path: str) -> Optional[bytes]:
    try:
        return tss.get_source_bytes(root, task_id, rel_path)
    except (sqlite3.Error, ValueError) as exc:
        raise _translate_container_error(exc, rel_path) from exc


def container_member_bytes(root: Any, task_id: str, member: Dict[str, Any]) -> bytes:
    """Read verified checkpoint bytes for a packed-candidate member from ``sources.sqlite``."""
    from ouroboros.evidence_packs import EvidenceCorrupt

    try:
        raw = tss.get_source_bytes(root, task_id, member["path"], container_path=member["source"])
    except (sqlite3.Error, ValueError) as exc:
        raise _translate_container_error(exc, member["path"]) from exc
    if raw is None:
        raise EvidenceCorrupt(f"evidence_corrupt: container member missing: {member['path']}")
    return raw


def container_loose_checkpoints(
    root: Any, task_id: str, worked_copy_fn: Callable[[str, str], Optional[str]], saved_states: bool, seen: set,
) -> List[Dict[str, Any]]:
    """Return packable/saved-state checkpoint descriptors from ``sources.sqlite`` excluding ``seen`` basenames."""
    db_path = tss.container_path_for_task(root, task_id)
    if not db_path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for row in tss.list_sources(root, task_id, category=CHECKPOINT_CATEGORY, container_path=db_path):
        name = pathlib.PurePosixPath(row["path"]).name
        if name in seen or (worked_copy_fn(CHECKPOINT_CATEGORY, name) is not None) != saved_states:
            continue
        out.append({"sha256": row["sha256"], "kind": "checkpoint", "size": int(row["size"]), "path": row["path"], "source": db_path, "container": True})
    return out


def container_has_packable_rows(root: Any, task_id: str) -> bool:
    """True when ``sources.sqlite`` for ``task_id`` has active non-saved-state checkpoint rows or pending cleanup."""
    from ouroboros.saved_state_retirement import worked_copy

    if container_loose_checkpoints(root, task_id, worked_copy, False, set()):
        return True
    db_path = tss.container_path_for_task(root, task_id)
    if not db_path.is_file():
        return False
    try:
        conn = tss._connect(db_path, create=False, readonly=True)
        if conn is None:
            return False
        with contextlib.closing(conn):
            return bool(conn.execute("SELECT 1 FROM meta WHERE key IN ('unlink_pending', 'vacuum_pending') AND value = '1'").fetchone())
    except (OSError, sqlite3.Error, ValueError):
        return True


def has_packable_container(task_dir: Any) -> bool:
    """True when ``task_dir/sources.sqlite`` holds active packable checkpoint rows or is unreadable."""
    try:
        parsed = _artifact_path_parts(pathlib.Path(task_dir))
        return tss.has_source_container(task_dir) if parsed is None else container_has_packable_rows(parsed[0], parsed[1])
    except (OSError, sqlite3.Error, ValueError):
        return True


def container_packed_handle_packs(root: Any, task_id: str) -> Dict[str, str]:
    return {pathlib.PurePosixPath(r["path"]).name: tss.SOURCE_CONTAINER_NAME
            for r in tss.list_sources(root, task_id, category=CHECKPOINT_CATEGORY)}


def _reconcile_corrupt_loose(drive_root: Any, task_id: str, rel_path: str, expected_sha: str, expected_size: int, fence: Callable[[], Any]) -> None:
    from ouroboros import evidence_packs as packs

    loose = packs._handle_path(drive_root, task_id, rel_path)
    if not (loose.is_file() and not loose.is_symlink()):
        return
    h, size = hashlib.sha256(), 0
    with loose.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            size += len(chunk); h.update(chunk)
    if (size, h.hexdigest()) != (int(expected_size), expected_sha) and tss.verify_source_sha256(drive_root, task_id, rel_path, expected_sha, int(expected_size)):
        fence()
        loose.unlink(missing_ok=True)


def store_checkpoint_if_absent(
    drive_root: Any, task_id: str, rel_path: str, data: Optional[bytes] = None,
    *, source_id: str, fence: Callable[[], Any], file_path: Optional[pathlib.Path] = None,
) -> None:
    """Write checkpoint into ``sources.sqlite`` unless verified readable copy already exists (repairs corrupt container/loose)."""
    from ouroboros import evidence_packs as packs

    try:
        info = packs.handle_info(drive_root, task_id, rel_path)
    except packs.EvidenceCorrupt:
        tss.get_source_info(drive_root, task_id, rel_path)
        info = None
    if info is not None:
        if tss.get_source_info(drive_root, task_id, rel_path) is None:
            if info.get("loose"):
                return
            try:
                raw = packs.handle_bytes(drive_root, task_id, rel_path)
                if len(raw) == int(info["size"]) and hashlib.sha256(raw).hexdigest() == info["sha256"]:
                    return
            except Exception:
                pass
        else:
            verified = False
            with contextlib.suppress(ValueError, OSError, sqlite3.Error):
                verified = bool(tss.verify_source_sha256(drive_root, task_id, rel_path, info["sha256"], int(info["size"])))
            if verified:
                _reconcile_corrupt_loose(drive_root, task_id, rel_path, info["sha256"], int(info["size"]), fence)
                return
    fence()
    if file_path is not None:
        tss.put_source_file(drive_root, task_id, rel_path, file_path, category=CHECKPOINT_CATEGORY, source_id=source_id, verify_existing=True)
    else:
        tss.put_source(drive_root, task_id, rel_path, b"" if data is None else data, category=CHECKPOINT_CATEGORY, source_id=source_id, verify_existing=True)
    if (sinfo := tss.get_source_info(drive_root, task_id, rel_path)) is not None:
        _reconcile_corrupt_loose(drive_root, task_id, rel_path, sinfo["sha256"], int(sinfo["size"]), fence)


def virtual_entries_at(directory: pathlib.Path, *, include_packs: bool = True) -> List[Tuple[str, bool]]:
    """Sorted ``(name, is_dir)`` entries from ``sources.sqlite`` and (optionally) ``.xz`` packs at ``directory``."""
    parsed = _artifact_path_parts(directory)
    if not parsed:
        return []
    root, task_id, prefix = parsed
    entries: Dict[str, bool] = {}

    def _add_rel(rel_path: str) -> None:
        parts = pathlib.PurePosixPath(rel_path).parts
        if len(parts) <= len(prefix) or parts[: len(prefix)] != prefix:
            return
        name = parts[len(prefix)]
        is_dir = len(parts) > len(prefix) + 1
        entries[name] = entries.get(name, False) or is_dir

    with contextlib.suppress(OSError, sqlite3.Error, ValueError):
        for row in tss.list_sources(root, task_id, include_retired=False):
            _add_rel(row["path"])
    if include_packs:
        with contextlib.suppress(OSError, ValueError):
            for name in _packed_checkpoint_names(root, task_id):
                _add_rel(f"source_handles/context_checkpoints/{name}")
    return sorted(entries.items(), key=lambda item: item[0])


def tree_virtual_dir_entries(folder: pathlib.Path) -> Dict[str, str]:
    """Per-task container virtual entries at ``folder`` keyed by name -> ``'dir'|'file'`` (never scans ``.xz``)."""
    return {name: ("dir" if is_dir else "file") for name, is_dir in virtual_entries_at(folder, include_packs=False)}


def merge_virtual_tree_entries(folder: pathlib.Path, kinds: Dict[pathlib.Path, str], batch: List[pathlib.Path], scanned: int, max_scan: int) -> bool:
    for vn, vk in tree_virtual_dir_entries(folder).items():
        vp = folder / vn
        if vp not in kinds:
            if scanned + len(batch) >= max_scan:
                return True
            batch.append(vp)
            kinds[vp] = vk
    return False


def verify_parent_source_race(parent: Any, task_id: str, ref: Dict[str, Any], raw: bytes) -> bool:
    """Confirm whether a concurrent publisher already persisted exact bytes for ``ref`` on ``parent``."""
    from ouroboros import artifacts

    try:
        return bool(artifacts.read_actor_source_bytes(parent, task_id, ref, retained=False) == raw)
    except (OSError, sqlite3.Error, ValueError):
        return False


def virtual_handle_names_at(directory: pathlib.Path) -> List[str]:
    """Combined sorted virtual entry names at ``directory`` (compat helper)."""
    return [name for name, _is_dir in virtual_entries_at(directory)]


def verify_virtual_retained_handle(root: Any, owner: str, relative: str, digest: str, target: pathlib.Path) -> Optional[pathlib.Path]:
    """Verify virtual retained handle metadata without decompressing full bytes during read admission."""
    from ouroboros import evidence_packs as packs
    from ouroboros.payload_release_state import check_source_release

    info = packs.handle_info(root, owner, relative)
    if info is None:
        return None
    if str(info.get("sha256") or "") != str(digest):
        raise ValueError("actor source ref failed sha256 verification")
    check_source_release(root, owner, pathlib.PurePosixPath(relative).parts)
    return target


def read_virtual_handle_bytes(target: pathlib.Path, *, max_bytes: Optional[int] = None) -> Optional[bytes]:
    """Read raw virtual source bytes from ``sources.sqlite`` or ``.xz`` pack without loose extraction."""
    from ouroboros import evidence_packs as packs

    parsed = _artifact_path_parts(target)
    if not parsed:
        return None
    root, task_id, rest = parsed
    if not rest:
        return None
    rel = pathlib.PurePosixPath(*rest).as_posix()
    try:
        raw = tss.get_source_bytes(root, task_id, rel, max_bytes=max_bytes)
    except tss.SourceSizeExceeded:
        raise
    except (sqlite3.Error, ValueError) as exc:
        raise _translate_container_error(exc, rel) from exc
    if raw is not None:
        return raw
    if len(rest) == 3 and rest[:2] == packs.CHECKPOINTS_REL.parts:
        with contextlib.suppress(FileNotFoundError):
            if max_bytes is not None:
                info = packs.handle_info(root, task_id, rel)
                if info is None:
                    return None
                if int(info["size"]) > max_bytes:
                    raise tss.SourceSizeExceeded(f"{rel}: {info['size']} > {max_bytes}")
            return packs.handle_bytes(root, task_id, rel)
    return None


def _fstat_key(st: Any) -> Tuple[int, int]:
    return (int(st.st_size), int(getattr(st, "st_mtime_ns", 0)))


def _wal_identity_or_none(directory: Any, name: str) -> Any:
    try:
        return directory.identity(name)
    except FileNotFoundError:
        return None


def confined_container_handle(
    anchor: Any, root: pathlib.Path, task_id: str, rel_path: str, *, info_only: bool = False,
) -> Any:
    """Read/inspect ``rel_path`` in ``sources.sqlite`` via ``confined_files`` without dropping POSIX locks or copying torn WAL."""
    from ouroboros.confined_files import confined_directory
    from ouroboros.evidence_packs import EvidenceUnavailable

    try:
        rel_parts = pathlib.Path(root).relative_to(anchor).parts
    except ValueError as exc:
        raise PermissionError(f"root escapes anchor: {root}") from exc
    dir_parts = (*rel_parts, "task_results", "artifacts", task_id, "source_handles")
    journal_name, wal_name = f"{tss.SOURCE_CONTAINER_NAME}-journal", f"{tss.SOURCE_CONTAINER_NAME}-wal"
    try:
        with confined_directory(anchor, dir_parts) as directory:
            for attempt in range(6):
                if _wal_identity_or_none(directory, journal_name) is not None:
                    if attempt == 5:
                        raise EvidenceUnavailable(f"evidence_unavailable: container journal active: {rel_path}", reason="busy")
                    time.sleep(0.01 * (attempt + 1)); continue
                handle, st_before = directory.open_for_read(tss.SOURCE_CONTAINER_NAME)
                wal_handle, wal_before = None, None
                try:
                    with contextlib.suppress(FileNotFoundError):
                        wal_handle, wal_before = directory.open_for_read(wal_name)
                    with tempfile.TemporaryDirectory(prefix="ob_csrc_") as tmp_dir:
                        snap_db = pathlib.Path(tmp_dir) / tss.SOURCE_CONTAINER_NAME
                        with open(snap_db, "wb") as dst:
                            shutil.copyfileobj(handle, dst, 1 << 20)
                        if wal_handle is not None:
                            with open(pathlib.Path(tmp_dir) / wal_name, "wb") as wdst:
                                shutil.copyfileobj(wal_handle, wdst, 1 << 20)
                        st_after = os.fstat(handle.fileno())
                        wal_after = os.fstat(wal_handle.fileno()) if wal_handle is not None else None
                        db_same = directory.identity(tss.SOURCE_CONTAINER_NAME) == directory.identity(held=handle)
                        wal_live = _wal_identity_or_none(directory, wal_name)
                        wal_same = (
                            (wal_before is None and wal_live is None)
                            or (wal_before is not None and wal_after is not None and wal_live == directory.identity(held=wal_handle)
                                and _fstat_key(wal_before) == _fstat_key(wal_after))
                        )
                        if _wal_identity_or_none(directory, journal_name) is not None or not db_same or _fstat_key(st_before) != _fstat_key(st_after) or not wal_same:
                            if attempt == 5:
                                raise EvidenceUnavailable(f"evidence_unavailable: container busy: {rel_path}", reason="busy")
                            time.sleep(0.01 * (attempt + 1))
                            continue
                        try:
                            if info_only:
                                info = tss.get_source_info(None, task_id, rel_path, container_path=snap_db)
                                return {"size": int(info["size"]), "sha256": info["sha256"], "loose": False} if info else None
                            return tss.get_source_bytes(None, task_id, rel_path, container_path=snap_db)
                        except (sqlite3.Error, ValueError) as exc:
                            raise _translate_container_error(exc, rel_path) from exc
                finally:
                    with contextlib.suppress(OSError):
                        handle.close()
                    if wal_handle is not None:
                        with contextlib.suppress(OSError):
                            wal_handle.close()
    except FileNotFoundError:
        return None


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
    from ouroboros import confined_files as cf

    if base.is_symlink():
        raise error_cls(f"{prefix}export base is a symlink: {base}")
    parts = cf.relative_parts(rel)
    if not parts:
        raise error_cls(f"{prefix}unsafe relative export path: {rel}")
    return parts


def _confined_file_sha256(base: pathlib.Path, rel: str, error_cls: Any, *, prefix: str = "") -> Optional[str]:
    from ouroboros import confined_files as cf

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


def _stream_verified_chunks(chunks: Iterable[bytes], out: Any, expected_sha: str, expected_size: int, error_cls: Any, rel: str, prefix: str) -> None:
    h, written = hashlib.sha256(), 0
    for chunk in chunks:
        h.update(chunk); written += len(chunk); out.write(chunk)
    if (written, h.hexdigest()) != (int(expected_size), str(expected_sha)):
        raise error_cls(f"{prefix}container handle {rel} unavailable")
    out.flush(); os.fsync(out.fileno())


def _write_confined_stream(
    base: pathlib.Path, rel: str, chunks: Iterable[bytes], expected_sha: str, expected_size: int, error_cls: Any, *, prefix: str = "",
) -> None:
    from ouroboros import confined_files as cf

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
            os.replace(tmp_path, cur); tmp_name = ""
        finally:
            if tmp_name:
                with contextlib.suppress(OSError): tmp_path.unlink()
        return
    if not base.exists():
        base.mkdir(parents=True, exist_ok=True)
    cur_fd, open_tmp = os.open(base, cf.DIR_FLAGS), ""
    try:
        for part in parts[:-1]:
            try:
                nxt_fd = os.open(part, cf.DIR_FLAGS, dir_fd=cur_fd)
            except FileNotFoundError:
                with contextlib.suppress(FileExistsError): os.mkdir(part, 0o755, dir_fd=cur_fd)
                nxt_fd = os.open(part, cf.DIR_FLAGS, dir_fd=cur_fd)
            os.close(cur_fd); cur_fd = nxt_fd
        leaf = parts[-1]
        with contextlib.suppress(FileNotFoundError):
            if not stat.S_ISREG(os.stat(leaf, dir_fd=cur_fd, follow_symlinks=False).st_mode):
                raise error_cls(f"{prefix}loose target is non-regular: {rel}")
        fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0), 0o644, dir_fd=cur_fd)
        open_tmp = tmp_name
        with os.fdopen(fd, "wb") as out:
            _stream_verified_chunks(chunks, out, expected_sha, expected_size, error_cls, rel, prefix)
        os.replace(open_tmp, leaf, src_dir_fd=cur_fd, dst_dir_fd=cur_fd); open_tmp = ""
        try:
            os.fsync(cur_fd)
        except OSError as exc:
            if exc.errno not in utils._FOLDER_SYNC_UNSUPPORTED: raise
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR, errno.EEXIST, errno.EMLINK):
            raise error_cls(f"{prefix}unsafe loose export target {rel}: {exc}") from exc
        raise
    finally:
        if open_tmp:
            with contextlib.suppress(OSError): os.unlink(open_tmp, dir_fd=cur_fd)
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


def container_worked_copies(
    folder: pathlib.Path, worked_copy_fn: Callable[[str, str], Optional[str]], seen_names: set,
) -> List[Tuple[pathlib.Path, str, ContainerEntryStat]]:
    db_path = pathlib.Path(folder) / "source_handles" / tss.SOURCE_CONTAINER_NAME
    if db_path.parent.is_symlink() or db_path.is_symlink():
        raise OSError(errno.ELOOP, f"unsafe source container symlink: {db_path}")
    if not db_path.is_file():
        return []
    out: List[Tuple[pathlib.Path, str, ContainerEntryStat]] = []
    for row in tss.list_sources(None, pathlib.Path(folder).name, category=CHECKPOINT_CATEGORY, container_path=db_path):
        name = pathlib.PurePosixPath(row["path"]).name
        kind = None if ("context_checkpoints", name) in seen_names else worked_copy_fn("context_checkpoints", name)
        if not kind:
            continue
        info = ContainerEntryStat(size=int(row["size"]), mtime_ns=_parse_iso_ns(row["stored_at"]), rel_path=row["path"], sha256=row["sha256"], container_path=db_path)
        out.append((pathlib.Path(folder) / pathlib.PurePosixPath(row["path"]), kind, info))
    return out


def read_source_head(folder: pathlib.Path, rel_path: str, size: int) -> bytes:
    db_path = pathlib.Path(folder) / "source_handles" / tss.SOURCE_CONTAINER_NAME
    chunks = tss.iter_source_chunks(None, pathlib.Path(folder).name, rel_path, container_path=db_path)
    buf = bytearray()
    for chunk in chunks:
        buf.extend(chunk)
        if len(buf) >= size:
            break
    return bytes(buf[:size])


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
        if _confined_file_sha256(base, rel, ValueError) == row["sha256"]:
            continue
        chunks = tss.iter_source_chunks(drive_root, task_id, rel, container_path=container_path)
        _write_confined_stream(base, rel, chunks, row["sha256"], int(row["size"]), ValueError)
        exported += 1
    return exported


def retry_pending_container_unlink(
    root: Any, task_id: str, *, revision: str, sweep: Any, report: Dict[str, Any], unlink_phase: Any, task_packable: Any,
) -> None:
    """Retry unlinking an empty container or incrementally vacuuming freed pages under custody/store barriers."""
    from ouroboros.evidence_packer import plan_reader_proof, task_stamps
    from ouroboros.task_custody import task_custody_lock

    db_path = tss.container_path_for_task(root, task_id)
    if not db_path.is_file() or not container_has_packable_rows(root, task_id):
        return
    plan_proof = plan_reader_proof(sweep.portion.get(task_id))
    with task_custody_lock(root, task_id) as acquired:
        if not acquired:
            report["deferred"] = 1
            return
        with unlink_phase(root) as (allowed, txn):
            packable = txn is not None and task_packable(txn, task_id, **({} if plan_proof is None else {"plan_proof": plan_proof}))
            if not (allowed and packable and task_stamps(root, task_id, txn=txn, plan_proof=plan_proof) == revision):
                report["deferred"] = 1
                return
            try:
                res = tss.retry_unlink_empty_container(db_path, lock_timeout_sec=1.0)
                if res is None:
                    res = tss.vacuum_pending_container(db_path, lock_timeout_sec=1.0)
            except (PermissionError, tss.ContainerLockBusy):
                res = False
        if res is True:
            report["unlinked"] = int(report.get("unlinked") or 0) + 1
        elif res is False:
            report["busy"] = int(report.get("busy") or 0) + 1
        else:
            report["deferred"] = 1


def merge_child_container(canonical: pathlib.Path, drive: pathlib.Path, task_id: str, *, error_cls: Any = None,
                          stamp_out: Optional[List[Any]] = None) -> int:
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


def _merge_child_container_inner(canonical: pathlib.Path, drive: pathlib.Path, task_id: str, *,
                                 stamp_out: Optional[List[Any]] = None) -> int:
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
        merged, amp_totals = 0, {}
        for row in rows:
            fence_publication()
            rel, sha, size, cat = row["path"], row["sha256"], int(row["size"]), row["category"]
            if tss.verify_source_sha256(canonical, task_id, rel, sha, size):
                continue
            res = tss._put_with_chunks(canonical, task_id, rel, lambda r=rel: tss.iter_source_chunks(drive, task_id, r, container_path=child_db), digest=sha, size=size, category=cat, source_id=row["source_id"], record_amp=False, verify_existing=True)
            if not tss.verify_source_sha256(canonical, task_id, rel, sha, size):
                raise ValueError(f"canonical container readback verification failed: {rel}")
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


def _admitted_artifact_roots(search_root: pathlib.Path, *, deadline: Optional[float] = None) -> List[pathlib.Path]:
    """Return admitted ``<drive>`` roots holding ``task_results/artifacts/`` beneath or enclosing ``search_root``."""
    roots: List[pathlib.Path] = []
    if (parsed := _artifact_path_parts(search_root)) is not None:
        return [parsed[0]]
    sr = pathlib.Path(search_root)
    if sr.name == "artifacts" and sr.parent.name == "task_results":
        return [sr.parent.parent]
    if sr.name == "task_results" and (sr / "artifacts").is_dir():
        return [sr.parent]
    if (sr / "task_results" / "artifacts").is_dir():
        roots.append(sr)
    for sub, tail in (("task_drives", ()), ("state/headless_tasks", ("data",))):
        base = sr.joinpath(*sub.split("/"))
        if not base.is_dir() or base.is_symlink():
            continue
        with contextlib.suppress(OSError), os.scandir(base) as listing:
            for entry in listing:
                if deadline is not None and time.monotonic() > deadline:
                    return roots
                if not entry.is_dir(follow_symlinks=False):
                    continue
                cand = pathlib.Path(entry.path).joinpath(*tail) if tail else pathlib.Path(entry.path)
                if (cand / "task_results" / "artifacts").is_dir():
                    roots.append(cand)
    return roots


def _container_targets(search_root: pathlib.Path, *, deadline: Optional[float] = None) -> List[pathlib.Path]:
    root = pathlib.Path(search_root)
    if (parsed := _artifact_path_parts(root)) is not None:
        cand = tss.container_path_for_task(parsed[0], parsed[1])
        return [cand] if cand.is_file() and not cand.is_symlink() else []
    targets: List[pathlib.Path] = []
    for _drive, _tid, db_path in _iter_task_containers(_admitted_artifact_roots(root, deadline=deadline), deadline=deadline):
        targets.append(db_path)
    return sorted(set(targets))


def _call_path_allowed(path_allowed: Any, vpath: pathlib.Path, size: Optional[int]) -> bool:
    if path_allowed is None:
        return True
    try:
        return bool(path_allowed(vpath, virtual=True, size=size))
    except TypeError:
        return bool(path_allowed(vpath))


def _scan_virtual_bytes(virtual_path: pathlib.Path, raw: bytes, pattern: "re.Pattern[str]", max_results: int, matches: List[Any]) -> bool:
    from ouroboros.code_search_rg import MATCH_WINDOW_CHARS, RgMatch, match_window, search_text

    text, decodable = search_text(raw)
    for lineno, line in enumerate(text.splitlines(), 1):
        found = pattern.search(line)
        if not found:
            continue
        shown = (line.rstrip() if len(line) <= MATCH_WINDOW_CHARS
                 else match_window(line, found.start(), found.end(), count=sum(1 for _ in pattern.finditer(line)), read_line=lineno if decodable else 0))
        matches.append(RgMatch(path=virtual_path, line=lineno, text=shown))
        if len(matches) >= max_results:
            return True
    return False


def search_container_sources(
    search_root: pathlib.Path, query: str, *, regex: bool, include: str = "", max_results: int = 200,
    path_allowed: Any = None, deadline: Optional[float] = None, dropped: Optional[Dict[str, int]] = None,
    skip_existing: bool = False, seen_handles: Optional[set] = None,
) -> Tuple[List[Any], bool, bool, bool, int]:
    """Streamingly search admitted ``sources.sqlite`` containers without disk extraction."""
    from ouroboros.code_search_rg import MAX_FILE_SIZE_BYTES, MAX_SEARCH_FILES_SCANNED, RgMatch, matches_include

    try:
        pattern = re.compile(query if regex else re.escape(query))
    except re.error as exc:
        raise ValueError(f"invalid regex: {exc}") from exc
    matches: List[RgMatch] = []
    files_searched = 0
    truncated = file_capped = deadline_hit = False
    root = pathlib.Path(search_root)
    for db_path in _container_targets(root, deadline=deadline):
        if deadline is not None and time.monotonic() > deadline:
            deadline_hit = True
            break
        if files_searched >= MAX_SEARCH_FILES_SCANNED or len(matches) >= max_results:
            break
        task_dir = db_path.parent.parent
        try:
            rows = tss.list_sources(None, task_dir.name, include_retired=False, container_path=db_path)
        except (OSError, sqlite3.Error, ValueError):
            if dropped is not None:
                dropped["read_error"] = int(dropped.get("read_error") or 0) + 1
            continue
        for row in rows:
            if deadline is not None and time.monotonic() > deadline:
                deadline_hit = True; break
            if files_searched >= MAX_SEARCH_FILES_SCANNED:
                file_capped = True; break
            if len(matches) >= max_results:
                truncated = True; break
            rel = row["path"]
            virtual_path = task_dir / rel
            if root.name != tss.SOURCE_CONTAINER_NAME and not (virtual_path == root or virtual_path.is_relative_to(root)):
                continue
            if seen_handles is not None:
                seen_handles.add(str(virtual_path))
            if skip_existing and virtual_path.exists():
                continue
            if not matches_include(virtual_path.name, include) or not _call_path_allowed(path_allowed, virtual_path, int(row.get("size") or 0)):
                continue
            if int(row.get("size") or 0) > MAX_FILE_SIZE_BYTES:
                if dropped is not None: dropped["oversized"] = int(dropped.get("oversized") or 0) + 1
                continue
            try:
                raw = tss.get_source_bytes(None, task_dir.name, rel, container_path=db_path)
            except (OSError, sqlite3.Error, ValueError):
                if dropped is not None: dropped["read_error"] = int(dropped.get("read_error") or 0) + 1
                continue
            if raw is None:
                continue
            files_searched += 1
            if _scan_virtual_bytes(virtual_path, raw, pattern, max_results, matches):
                truncated = True; break
        if truncated or file_capped or deadline_hit:
            break
    return matches, truncated, file_capped, deadline_hit, files_searched


def _pack_search_targets(search_root: pathlib.Path, *, deadline: Optional[float] = None) -> List[Tuple[pathlib.Path, str, Optional[str]]]:
    parsed = _artifact_path_parts(search_root)
    if parsed is not None:
        root, task_id, rest = parsed
        if len(rest) == 3 and rest[:2] == ("source_handles", "context_checkpoints"):
            return [(root, task_id, rest[2])]
        if len(rest) <= 2 and rest == ("source_handles", "context_checkpoints")[: len(rest)]:
            return [(root, task_id, None)]
        return []
    targets: List[Tuple[pathlib.Path, str, Optional[str]]] = []
    for drive in _admitted_artifact_roots(search_root, deadline=deadline):
        from ouroboros import evidence_packs as packs
        if not packs.packs_dir(drive).is_dir():
            continue
        seen_tids = set()
        for _path, sidecar in packs.list_sidecars(drive):
            if deadline is not None and time.monotonic() > deadline:
                return targets
            tid = str(sidecar.get("task_id") or "")
            if tid and tid not in seen_tids:
                seen_tids.add(tid); targets.append((drive, tid, None))
    return targets


def _search_pack_archives(search_root: pathlib.Path, pattern: "re.Pattern[str]", *, include: str, max_results: int, path_allowed: Any, deadline: Optional[float], dropped: Optional[Dict[str, int]], matches: List[Any], files_searched: int, seen_handles: set) -> Tuple[bool, bool, bool, int]:
    from ouroboros import evidence_packs as packs
    from ouroboros.code_search_rg import MAX_FILE_SIZE_BYTES, MAX_SEARCH_FILES_SCANNED, matches_include

    for root, task_id, exact_name in _pack_search_targets(search_root, deadline=deadline):
        pack_map = _packed_checkpoint_names(root, task_id)
        names = [exact_name] if exact_name and exact_name in pack_map else (sorted(pack_map) if exact_name is None else [])
        for name in names:
            if deadline is not None and time.monotonic() > deadline:
                return False, False, True, files_searched
            if files_searched >= MAX_SEARCH_FILES_SCANNED:
                return False, True, False, files_searched
            if len(matches) >= max_results:
                return True, False, False, files_searched
            rel = (packs.CHECKPOINTS_REL / name).as_posix()
            vpath = root / "task_results" / "artifacts" / task_id / rel
            if str(vpath) in seen_handles or vpath.exists() or not matches_include(vpath.name, include):
                continue
            seen_handles.add(str(vpath))
            try:
                info = packs.handle_info(root, task_id, rel)
                if not info or info.get("loose"):
                    continue
                size = int(info.get("size") or 0)
                if not _call_path_allowed(path_allowed, vpath, size):
                    continue
                if size > MAX_FILE_SIZE_BYTES:
                    if dropped is not None: dropped["oversized"] = int(dropped.get("oversized") or 0) + 1
                    continue
                raw = packs.handle_bytes(root, task_id, rel)
            except Exception:
                if dropped is not None: dropped["read_error"] = int(dropped.get("read_error") or 0) + 1
                continue
            files_searched += 1
            if _scan_virtual_bytes(vpath, raw, pattern, max_results, matches):
                return True, False, False, files_searched
    return False, False, False, files_searched


def search_virtual_sources(
    search_root: pathlib.Path, query: str,
    *, regex: bool, include: str = "", max_results: int = 200,
    path_allowed: Any = None, deadline: Optional[float] = None,
    dropped: Optional[Dict[str, int]] = None, skip_existing: bool = False,
) -> Tuple[List[Any], bool, bool, bool, int]:
    """Search virtual sources (``sources.sqlite`` + packed checkpoints) without extracting files to disk."""
    seen_handles: set = set()
    matches, truncated, file_capped, deadline_hit, files_searched = search_container_sources(search_root, query, regex=regex, include=include, max_results=max_results, path_allowed=path_allowed, deadline=deadline, dropped=dropped, skip_existing=skip_existing, seen_handles=seen_handles)
    if truncated or file_capped or deadline_hit or len(matches) >= max_results:
        return matches, truncated, file_capped, deadline_hit, files_searched
    pattern = re.compile(query if regex else re.escape(query))
    truncated, file_capped, deadline_hit, files_searched = _search_pack_archives(search_root, pattern, include=include, max_results=max_results, path_allowed=path_allowed, deadline=deadline, dropped=dropped, matches=matches, files_searched=files_searched, seen_handles=seen_handles)
    return matches, truncated, file_capped, deadline_hit, files_searched


def has_virtual_source(path: pathlib.Path) -> bool:
    """True if ``path`` names a virtual directory or file inside ``sources.sqlite`` or XZ packs."""
    parsed = _artifact_path_parts(path)
    if not parsed:
        return False
    root, task_id, rest = parsed
    if not rest:
        return bool(virtual_entries_at(path))
    rel = pathlib.PurePosixPath(*rest).as_posix()
    try:
        if tss.get_source_info(root, task_id, rel) is not None:
            return True
    except (OSError, sqlite3.Error, ValueError):
        return False
    if rest[:2] == ("source_handles", "context_checkpoints") and len(rest) == 3:
        return rest[2] in _packed_checkpoint_names(root, task_id)
    return bool(virtual_entries_at(path))


def merge_virtual_search(rg_result: Any, search_root: pathlib.Path, query: str, *, regex: bool, include: str = "", max_results: int = 200, path_allowed: Any = None, deadline: Optional[float] = None, dropped: Optional[Dict[str, int]] = None) -> Any:
    """Append virtual source search hits into an ``RgSearchResult`` without disk extraction."""
    from ouroboros.code_search_rg import RgSearchResult

    if rg_result.truncated or len(rg_result.matches) >= max_results:
        return rg_result
    remaining = max(0, max_results - len(rg_result.matches))
    v_matches, v_trunc, v_capped, v_dead, v_files = search_virtual_sources(search_root, query, regex=regex, include=include, max_results=remaining, path_allowed=path_allowed, deadline=deadline, dropped=dropped, skip_existing=True)
    selected = (rg_result.files_selected or 0) + v_files if rg_result.files_selected is not None or v_files else None
    return RgSearchResult([*rg_result.matches, *v_matches], rg_result.truncated or v_trunc, rg_result.file_capped or v_capped, rg_result.deadline_hit or v_dead, selected)


def append_fallback_virtual_matches(matches: List[str], search_root: pathlib.Path, root_path: pathlib.Path, display_fn: Callable[[str], str], query: str, *, regex: bool, include: str, max_results: int, path_allowed: Any, deadline: Optional[float], dropped: Optional[Dict[str, int]]) -> Tuple[int, bool, bool, bool]:
    """Append formatted virtual hits to fallback ``search_code`` output; return ``(files, trunc, capped, dead)``."""
    v_matches, v_trunc, v_capped, v_dead, v_files = search_virtual_sources(search_root, query, regex=regex, include=include, max_results=max(0, max_results - len(matches)), path_allowed=path_allowed, deadline=deadline, dropped=dropped, skip_existing=True)
    for m in v_matches:
        matches.append(f"{display_fn(m.path.relative_to(root_path).as_posix())}:{m.line}: {m.text}")
    return v_files, v_trunc, v_capped, v_dead
