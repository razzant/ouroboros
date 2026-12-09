"""Virtual directory/read/search views, confinement, custody merge, and switch bridges for ``sources.sqlite``."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import logging
import os
import pathlib
import re
import shutil
import sqlite3
import tempfile
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros import task_source_store as tss
from ouroboros.task_results import validate_task_id

CHECKPOINT_CATEGORY = tss.CHECKPOINT_CATEGORY
log = logging.getLogger(__name__)
_UNREADABLE_LOGGED: set = set()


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


def logical_virtual_path(ctx: Any, binding: Any, path: Any) -> pathlib.Path:
    """``path`` (inside a file tool's settled base) at the address its root was given: a task's container and packs
    are found by the ``task_results/artifacts/<task>`` components that a directory link on the layout settles away.
    Any other path, root or inherited base is returned as it is."""
    path = pathlib.Path(path)
    if (binding.root not in ("artifact_store", "runtime_data") or binding.logical_base_path is not None
            or _artifact_path_parts(path) is not None):
        return path
    try:
        rel = path.relative_to(binding.base_path)
    except ValueError:
        return path
    from ouroboros.artifacts import task_artifact_dir_path, task_id_for_artifacts

    drive = pathlib.Path(ctx.drive_root)
    base = drive if binding.root == "runtime_data" else task_artifact_dir_path(drive, task_id_for_artifacts(ctx))
    return base.joinpath(*rel.parts)


def _physical_matches(matches: List[Any], logical_root: Optional[pathlib.Path], search_root: pathlib.Path) -> List[Any]:
    """Matches found under ``logical_root`` reported at their addresses under the physical ``search_root``."""
    if logical_root is None or logical_root == search_root:
        return matches
    from dataclasses import replace

    if logical_root.name == tss.SOURCE_CONTAINER_NAME:  # a search of the container file reports its rows in the task folder
        logical_root, search_root = logical_root.parent.parent, search_root.parent.parent
    return [replace(m, path=search_root.joinpath(*m.path.relative_to(logical_root).parts)) for m in matches]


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
    if isinstance(exc, (tss.ContainerLockBusy, tss.SourceContainerBusy)):
        return EvidenceUnavailable(f"evidence_unavailable: container busy ({label}): {exc}", reason="busy")
    if isinstance(exc, (OSError, tss.SourceContainerUnreadable)):
        return EvidenceUnavailable(f"evidence_unavailable: container unreadable ({label}): {exc}", reason="unreadable")
    if isinstance(exc, sqlite3.Error):
        if store.busy(exc):
            return EvidenceUnavailable(f"evidence_unavailable: container busy ({label}): {exc}", reason="busy")
        if _damaged(exc):
            return EvidenceCorrupt(f"evidence_corrupt: container damaged ({label}): {exc}")
        return EvidenceUnavailable(f"evidence_unavailable: container unreadable ({label}): {exc}", reason="unreadable")
    return EvidenceCorrupt(f"evidence_corrupt: container handle {label}: {exc}")


def try_container_lookup(fn: Any, *args: Any, **kwargs: Any) -> Tuple[Any, Optional[BaseException]]:
    """Call container lookup ``fn`` returning ``(result, None)`` or ``(None, exc)`` on corrupt/unavailable."""
    from ouroboros.evidence_packs import EvidenceCorrupt, EvidenceUnavailable

    try:
        return fn(*args, **kwargs), None
    except (EvidenceCorrupt, EvidenceUnavailable) as exc:
        return None, exc


def retired_keys(root: Any, task_id: str) -> set:
    """``(folder, name, sha256)`` keys the task's ``retired_copies.jsonl`` records (malformed lines skipped)."""
    if root is None:
        return set()
    from ouroboros import saved_state_retirement as ssr

    return {(str(item.get("folder") or ""), str(item.get("name") or ""), item.get("sha256"))
            for item in ssr.retired_lines(pathlib.Path(root), validate_task_id(task_id))}


def row_retired(retired: set, rel_path: Any, sha256: Any) -> bool:
    """True when a container row at ``rel_path`` with ``sha256`` is a saved state the ledger records as retired."""
    if not retired:
        return False
    parts = pathlib.PurePosixPath(str(rel_path)).parts
    if len(parts) != 3 or parts[0] != "source_handles" or parts[1] not in ("context_checkpoints", "working"):
        return False
    return (parts[1], parts[2], sha256) in retired or (parts[1], parts[2], None) in retired


def container_handle_info(root: Any, task_id: str, rel_path: str) -> Optional[Dict[str, Any]]:
    try:
        info = tss.get_source_info(root, task_id, rel_path)
        if info is None:
            return None
        if row_retired(retired_keys(root, task_id), rel_path, info["sha256"]):
            return None
        return {"size": int(info["size"]), "sha256": info["sha256"], "loose": False}
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise _translate_container_error(exc, rel_path) from exc


def container_handle_bytes(root: Any, task_id: str, rel_path: str, *, max_bytes: Optional[int] = None) -> Optional[bytes]:
    try:
        info = tss.get_source_info(root, task_id, rel_path)
        if info is None or row_retired(retired_keys(root, task_id), rel_path, info["sha256"]):
            return None
        return tss.get_source_bytes(root, task_id, rel_path, max_bytes=max_bytes)
    except tss.SourceSizeExceeded:
        raise
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise _translate_container_error(exc, rel_path) from exc


def container_member_bytes(root: Any, task_id: str, member: Dict[str, Any]) -> bytes:
    """Read verified checkpoint bytes for a packed-candidate member from ``sources.sqlite``."""
    from ouroboros.evidence_packs import EvidenceCorrupt

    try:
        raw = tss.get_source_bytes(root, task_id, member["path"], container_path=member["source"])
    except (OSError, sqlite3.Error, ValueError) as exc:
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
    retired = retired_keys(root, task_id)
    out: List[Dict[str, Any]] = []
    for row in tss.list_sources(root, task_id, category=CHECKPOINT_CATEGORY, container_path=db_path):
        parts = pathlib.PurePosixPath(row["path"]).parts
        if len(parts) != 3 or row_retired(retired, row["path"], row["sha256"]):
            continue
        name = parts[2]
        if name in seen or (worked_copy_fn(CHECKPOINT_CATEGORY, name) is not None) != saved_states:
            continue
        out.append({"sha256": row["sha256"], "kind": "checkpoint", "size": int(row["size"]), "path": row["path"],
                    "source": db_path, "container": True})
    return out


def _log_unreadable_once(key: Any, exc: BaseException) -> None:
    if str(key) not in _UNREADABLE_LOGGED:
        _UNREADABLE_LOGGED.add(str(key))
        log.warning("Source container %s is unreadable; the packer skips it until it reads: %s", key, exc)


def container_has_packable_rows(root: Any, task_id: str) -> bool:
    """True when ``sources.sqlite`` for ``task_id`` has active non-saved-state checkpoint rows or pending cleanup.

    An unreadable container is not packable (logged once per container per process); the next readable pass
    picks it up.
    """
    from ouroboros.saved_state_retirement import worked_copy

    db_path = tss.container_path_for_task(root, task_id)
    try:
        if container_loose_checkpoints(root, task_id, worked_copy, False, set()):
            return True
        with tss._ro_conn(root, task_id, db_path) as (conn, _db, _rel):
            if conn is None:
                return False
            return bool(conn.execute("SELECT 1 FROM meta WHERE key IN ('unlink_pending', 'vacuum_pending') AND value = '1'").fetchone())
    except (OSError, sqlite3.Error, ValueError) as exc:
        _log_unreadable_once(db_path, exc)
        return False


def has_packable_container(task_dir: Any) -> bool:
    """True when ``task_dir/sources.sqlite`` holds active packable checkpoint rows; False when it is unreadable."""
    try:
        parsed = _artifact_path_parts(pathlib.Path(task_dir))
        return tss.has_source_container(task_dir) if parsed is None else container_has_packable_rows(parsed[0], parsed[1])
    except (OSError, sqlite3.Error, ValueError) as exc:
        _log_unreadable_once(pathlib.Path(task_dir) / "source_handles" / tss.SOURCE_CONTAINER_NAME, exc)
        return False


def container_packed_handle_packs(root: Any, task_id: str) -> Dict[str, str]:
    retired = retired_keys(root, task_id)
    out: Dict[str, str] = {}
    try:
        rows = tss.list_sources(root, task_id, category=CHECKPOINT_CATEGORY)
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise _translate_container_error(exc, "listing") from exc
    for r in rows:
        parts = pathlib.PurePosixPath(r["path"]).parts
        if len(parts) == 3 and not row_retired(retired, r["path"], r["sha256"]):
            out[parts[2]] = tss.SOURCE_CONTAINER_NAME
    return out


def store_checkpoint_if_absent(
    drive_root: Any, task_id: str, rel_path: str, data: Optional[bytes] = None,
    *, source_id: str, fence: Callable[[], Any], file_path: Optional[pathlib.Path] = None,
) -> None:
    """Write checkpoint into ``sources.sqlite`` unless a copy of these bytes is already in place.

    A streamed file is hashed once here and read once more to chunk it; an existing container row is not read back.
    A container that refuses the write (a full volume, an I/O error) raises ``OSError``, as a loose file write does.
    """
    from ouroboros import evidence_packs as packs
    from ouroboros.source_retention import source_handle_digest

    if file_path is not None:
        hasher, in_size = hashlib.sha256(), 0
        with open(file_path, "rb") as stream:
            while block := stream.read(1 << 20):
                hasher.update(block)
                in_size += len(block)
        in_sha = hasher.hexdigest()
    else:
        raw_in = b"" if data is None else bytes(data)
        in_sha, in_size = hashlib.sha256(raw_in).hexdigest(), len(raw_in)
    if (path_digest := source_handle_digest(rel_path)) and path_digest != in_sha:
        raise ValueError(f"checkpoint bytes sha256 {in_sha} does not match path digest {path_digest}")

    try:
        try:
            info = packs.handle_info(drive_root, task_id, rel_path)
        except packs.EvidenceCorrupt:
            tss.get_source_info(drive_root, task_id, rel_path)
            info = None
        if info is not None and info.get("sha256") == in_sha and int(info.get("size", -1)) == in_size:
            if tss.get_source_info(drive_root, task_id, rel_path) is None:
                if info.get("loose"):
                    return
                try:
                    raw = packs.handle_bytes(drive_root, task_id, rel_path)
                    if len(raw) == in_size and hashlib.sha256(raw).hexdigest() == in_sha:
                        return
                except Exception:
                    pass
            else:
                return  # the container row already holds these bytes; reads verify every piece
        fence()
        if file_path is not None:
            tss.put_source_file(drive_root, task_id, rel_path, file_path, category=CHECKPOINT_CATEGORY,
                                source_id=source_id, digest=in_sha, size=in_size)
        else:
            tss.put_source(drive_root, task_id, rel_path, b"" if data is None else data, category=CHECKPOINT_CATEGORY,
                           source_id=source_id)
    except sqlite3.Error as exc:
        raise OSError(errno.EIO, f"source container write failed: {exc}") from exc


def virtual_entries_at(directory: pathlib.Path, *, include_packs: bool = True) -> List[Tuple[str, bool]]:
    """Sorted ``(name, is_dir)`` entries from ``sources.sqlite`` and (optionally) ``.xz`` packs at ``directory``.

    A container that cannot be enumerated raises its typed ``EvidenceUnavailable``/``EvidenceCorrupt``: a listing
    never presents a partial union as complete.
    """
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

    failure: Optional[BaseException] = None
    try:
        retired = retired_keys(root, task_id)
        for row in tss.list_sources(root, task_id, include_retired=False):
            if not row_retired(retired, row["path"], row["sha256"]):
                _add_rel(row["path"])
    except (OSError, sqlite3.Error, ValueError) as exc:
        failure = _translate_container_error(exc, "listing")
    if include_packs:
        with contextlib.suppress(OSError, ValueError):
            for name in _packed_checkpoint_names(root, task_id):
                _add_rel(f"source_handles/context_checkpoints/{name}")
    if failure is not None:
        raise failure
    return sorted(entries.items(), key=lambda item: item[0])


def tree_virtual_dir_entries(folder: pathlib.Path) -> Dict[str, str]:
    """Per-task container virtual entries at ``folder`` keyed by name -> ``'dir'|'file'`` (never scans ``.xz``)."""
    return {name: ("dir" if is_dir else "file") for name, is_dir in virtual_entries_at(folder, include_packs=False)}


def merge_virtual_tree_entries(
    folder: pathlib.Path, kinds: Dict[pathlib.Path, str], batch: List[pathlib.Path], scanned: int, max_scan: int,
    *, logical: Optional[pathlib.Path] = None,
) -> bool:
    """Add the container entries at ``logical`` (default: ``folder``) to ``batch`` at their addresses under ``folder``."""
    for vn, vk in tree_virtual_dir_entries(logical or folder).items():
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
    raw, c_err = try_container_lookup(container_handle_bytes, root, task_id, rel, max_bytes=max_bytes)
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
    if c_err is not None:
        raise c_err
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
    """Read/inspect ``rel_path`` in the ``sources.sqlite`` of ``root``, which must lie inside ``anchor``.

    The container is read in place through the ordinary read-only path: nothing is copied or written. Only when
    that path is refused because the container's directory gives no writable lock (a read-only directory on a
    lock-less volume) is a verified snapshot of the container read instead.
    """
    try:
        pathlib.Path(root).resolve().relative_to(pathlib.Path(anchor).resolve())
    except ValueError as exc:
        raise PermissionError(f"root escapes anchor: {root}") from exc
    try:
        info = tss.get_source_info(root, task_id, rel_path)
        if info is None or row_retired(retired_keys(root, task_id), rel_path, info["sha256"]):
            return None
        if info_only:
            return {"size": int(info["size"]), "sha256": info["sha256"], "loose": False}
        return tss.get_source_bytes(root, task_id, rel_path)
    except PermissionError as exc:
        db_dir = tss.container_path_for_task(root, task_id).parent
        if exc.errno != errno.EACCES or os.access(db_dir, os.W_OK | os.X_OK):
            raise _translate_container_error(exc, rel_path) from exc
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise _translate_container_error(exc, rel_path) from exc
    return _confined_snapshot_handle(anchor, root, task_id, rel_path, info_only=info_only)


def _confined_snapshot_handle(anchor: Any, root: pathlib.Path, task_id: str, rel_path: str, *, info_only: bool = False) -> Any:
    """Query a verified copy of a container whose directory cannot hold a lock, through ``confined_files``."""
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
                    time.sleep(0.01 * (attempt + 1))
                    continue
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
                        journal_live = _wal_identity_or_none(directory, journal_name) is not None
                        if journal_live or not db_same or _fstat_key(st_before) != _fstat_key(st_after) or not wal_same:
                            if attempt == 5:
                                raise EvidenceUnavailable(f"evidence_unavailable: container busy: {rel_path}", reason="busy")
                            time.sleep(0.01 * (attempt + 1))
                            continue
                        try:
                            retired = retired_keys(root, task_id)
                            info = tss.get_source_info(None, task_id, rel_path, container_path=snap_db)
                            if info is None or row_retired(retired, rel_path, info["sha256"]):
                                return None
                            if info_only:
                                return {"size": int(info["size"]), "sha256": info["sha256"], "loose": False}
                            return tss.get_source_bytes(None, task_id, rel_path, container_path=snap_db)
                        except (OSError, sqlite3.Error, ValueError) as exc:
                            raise _translate_container_error(exc, rel_path) from exc
                finally:
                    with contextlib.suppress(OSError):
                        handle.close()
                    if wal_handle is not None:
                        with contextlib.suppress(OSError):
                            wal_handle.close()
    except FileNotFoundError:
        return None


def container_worked_copies(
    folder: pathlib.Path, worked_copy_fn: Callable[[str, str], Optional[str]], seen_names: set,
) -> List[Tuple[pathlib.Path, str, ContainerEntryStat]]:
    db_path = pathlib.Path(folder) / "source_handles" / tss.SOURCE_CONTAINER_NAME
    if db_path.is_symlink():
        raise OSError(errno.ELOOP, f"unsafe source container symlink: {db_path}")
    if not db_path.is_file():
        return []
    out: List[Tuple[pathlib.Path, str, ContainerEntryStat]] = []
    for row in tss.list_sources(None, pathlib.Path(folder).name, category=CHECKPOINT_CATEGORY, container_path=db_path):
        parts = pathlib.PurePosixPath(row["path"]).parts
        if len(parts) != 3:
            continue
        name = parts[2]
        kind = None if ("context_checkpoints", name) in seen_names else worked_copy_fn("context_checkpoints", name)
        if not kind:
            continue
        info = ContainerEntryStat(size=int(row["size"]), mtime_ns=_parse_iso_ns(row["stored_at"]), rel_path=row["path"],
                                  sha256=row["sha256"], container_path=db_path)
        out.append((pathlib.Path(folder) / pathlib.PurePosixPath(row["path"]), kind, info))
    return out


def read_source_head(folder: pathlib.Path, rel_path: str, size: int) -> bytes:
    db_path = pathlib.Path(folder) / "source_handles" / tss.SOURCE_CONTAINER_NAME
    buf = bytearray()
    with contextlib.closing(tss.iter_source_chunks(None, pathlib.Path(folder).name, rel_path, container_path=db_path)) as chunks:
        for chunk in chunks:
            buf.extend(chunk)
            if len(buf) >= size:
                break
    return bytes(buf[:size])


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


def _holds_artifacts(drive: pathlib.Path) -> bool:
    """Whether ``drive`` has a ``task_results/artifacts`` folder; one that cannot be entered holds none to search."""
    try:
        return (drive / "task_results" / "artifacts").is_dir()
    except OSError:
        return False


def _admitted_artifact_roots(search_root: pathlib.Path, *, deadline: Optional[float] = None) -> List[pathlib.Path]:
    """Return admitted ``<drive>`` roots holding ``task_results/artifacts/`` beneath or enclosing ``search_root``."""
    roots: List[pathlib.Path] = []
    if (parsed := _artifact_path_parts(search_root)) is not None:
        return [parsed[0]]
    sr = pathlib.Path(search_root)
    if sr.name == "artifacts" and sr.parent.name == "task_results":
        return [sr.parent.parent]
    if sr.name == "task_results" and _holds_artifacts(sr.parent):
        return [sr.parent]
    if _holds_artifacts(sr):
        roots.append(sr)
    headless_drive = sr / "data"  # one drive of ``state/headless_tasks``, searched from its own folder
    if sr.parent.name == "headless_tasks" and sr.parent.parent.name == "state" and _holds_artifacts(headless_drive):
        roots.append(headless_drive)
    layouts = [(sr / "task_drives", ()), (sr / "state" / "headless_tasks", ("data",))]
    if sr.name == "task_drives":  # the child-drive layout folders themselves admit the drives beneath them
        layouts.append((sr, ()))
    elif sr.name == "headless_tasks" and sr.parent.name == "state":
        layouts.append((sr, ("data",)))
    elif sr.name == "state":
        layouts.append((sr / "headless_tasks", ("data",)))
    for base, tail in layouts:
        if not base.is_dir() or base.is_symlink():
            continue
        with contextlib.suppress(OSError), os.scandir(base) as listing:
            for entry in listing:
                if deadline is not None and time.monotonic() > deadline:
                    return roots
                if not entry.is_dir(follow_symlinks=False):
                    continue
                cand = pathlib.Path(entry.path).joinpath(*tail) if tail else pathlib.Path(entry.path)
                if _holds_artifacts(cand):
                    roots.append(cand)
    return roots


def _container_targets(search_root: pathlib.Path, *, deadline: Optional[float] = None) -> List[pathlib.Path]:
    from ouroboros.task_source_export import _iter_task_containers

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
                 else match_window(line, found.start(), found.end(), count=sum(1 for _ in pattern.finditer(line)),
                                   read_line=lineno if decodable else 0))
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
    from ouroboros import store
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
            retired = retired_keys(task_dir.parents[2], task_dir.name)
            rem = max(0.0, deadline - time.monotonic()) if deadline is not None else 30.0
            rows = tss.list_sources(None, task_dir.name, include_retired=False, container_path=db_path, lock_timeout_sec=rem)
        except (OSError, sqlite3.Error, ValueError) as exc:
            if (
                (isinstance(exc, (tss.ContainerLockBusy, tss.SourceContainerBusy))
                 or (isinstance(exc, sqlite3.OperationalError) and store.busy(exc)))
                and deadline is not None and time.monotonic() + 0.005 >= deadline
            ):
                deadline_hit = True
                break
            if dropped is not None:
                dropped["read_error"] = int(dropped.get("read_error") or 0) + 1
            continue
        for row in rows:
            if row_retired(retired, row["path"], row["sha256"]):
                continue
            if deadline is not None and time.monotonic() > deadline:
                deadline_hit = True
                break
            if files_searched >= MAX_SEARCH_FILES_SCANNED:
                file_capped = True
                break
            if len(matches) >= max_results:
                truncated = True
                break
            rel = row["path"]
            virtual_path = task_dir / rel
            if root.name != tss.SOURCE_CONTAINER_NAME and not (virtual_path == root or virtual_path.is_relative_to(root)):
                continue
            if (skip_existing and virtual_path.exists()) or (
                not matches_include(virtual_path.name, include)
                or not _call_path_allowed(path_allowed, virtual_path, int(row.get("size") or 0))
            ):
                if seen_handles is not None:  # an intentional skip: the pack copy is skipped too
                    seen_handles.add(str(virtual_path))
                continue
            if int(row.get("size") or 0) > MAX_FILE_SIZE_BYTES:
                if seen_handles is not None:
                    seen_handles.add(str(virtual_path))
                if dropped is not None:
                    dropped["oversized"] = int(dropped.get("oversized") or 0) + 1
                continue
            try:
                rem = max(0.0, deadline - time.monotonic()) if deadline is not None else 30.0
                raw = tss.get_source_bytes(None, task_dir.name, rel, container_path=db_path, max_bytes=MAX_FILE_SIZE_BYTES,
                                           lock_timeout_sec=rem)
            except tss.SourceSizeExceeded:
                if seen_handles is not None:
                    seen_handles.add(str(virtual_path))
                if dropped is not None:
                    dropped["oversized"] = int(dropped.get("oversized") or 0) + 1
                continue
            except (OSError, sqlite3.Error, ValueError) as exc:
                if (
                    (isinstance(exc, (tss.ContainerLockBusy, tss.SourceContainerBusy))
                     or (isinstance(exc, sqlite3.OperationalError) and store.busy(exc)))
                    and deadline is not None and time.monotonic() + 0.005 >= deadline
                ):
                    deadline_hit = True
                    break
                if dropped is not None:
                    dropped["read_error"] = int(dropped.get("read_error") or 0) + 1
                continue
            if raw is None:
                continue
            if seen_handles is not None:  # read: the pack copy of this path is not searched again
                seen_handles.add(str(virtual_path))
            files_searched += 1
            if _scan_virtual_bytes(virtual_path, raw, pattern, max_results, matches):
                truncated = True
                break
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
                seen_tids.add(tid)
                targets.append((drive, tid, None))
    return targets


def _search_pack_archives(
    search_root: pathlib.Path, pattern: "re.Pattern[str]", *, include: str, max_results: int, path_allowed: Any,
    deadline: Optional[float], dropped: Optional[Dict[str, int]], matches: List[Any], files_searched: int, seen_handles: set,
) -> Tuple[bool, bool, bool, int]:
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
                    if dropped is not None:
                        dropped["oversized"] = int(dropped.get("oversized") or 0) + 1
                    continue
                raw = packs.handle_bytes(root, task_id, rel)
            except Exception:
                if dropped is not None:
                    dropped["read_error"] = int(dropped.get("read_error") or 0) + 1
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
    matches, truncated, file_capped, deadline_hit, files_searched = search_container_sources(
        search_root, query, regex=regex, include=include, max_results=max_results, path_allowed=path_allowed,
        deadline=deadline, dropped=dropped, skip_existing=skip_existing, seen_handles=seen_handles,
    )
    if truncated or file_capped or deadline_hit or len(matches) >= max_results:
        return matches, truncated, file_capped, deadline_hit, files_searched
    pattern = re.compile(query if regex else re.escape(query))
    truncated, file_capped, deadline_hit, files_searched = _search_pack_archives(
        search_root, pattern, include=include, max_results=max_results, path_allowed=path_allowed, deadline=deadline,
        dropped=dropped, matches=matches, files_searched=files_searched, seen_handles=seen_handles,
    )
    return matches, truncated, file_capped, deadline_hit, files_searched


def has_virtual_source(path: pathlib.Path) -> bool:
    """True if ``path`` names a virtual directory or file inside ``sources.sqlite`` or XZ packs."""
    parsed = _artifact_path_parts(path)
    if not parsed:
        return False
    root, task_id, rest = parsed
    if not rest:
        try:
            return bool(virtual_entries_at(path))
        except (OSError, ValueError):
            return True
    rel = pathlib.PurePosixPath(*rest).as_posix()
    c_info, c_err = try_container_lookup(container_handle_info, root, task_id, rel)
    if c_info is not None:
        return True
    if rest[:2] == ("source_handles", "context_checkpoints") and len(rest) == 3:
        with contextlib.suppress(OSError, ValueError):
            if rest[2] in _packed_checkpoint_names(root, task_id):
                return True
        return c_err is not None  # an unreadable container may hold it: let the reader report what it could not read
    try:
        return bool(virtual_entries_at(path))
    except (OSError, ValueError):
        return True


def merge_virtual_search(
    rg_result: Any, search_root: pathlib.Path, query: str, *, regex: bool, include: str = "", max_results: int = 200,
    path_allowed: Any = None, deadline: Optional[float] = None, dropped: Optional[Dict[str, int]] = None,
    logical_root: Optional[pathlib.Path] = None,
) -> Any:
    """Append virtual source search hits into an ``RgSearchResult`` without disk extraction (the containers are
    found at ``logical_root`` when given, the hits reported under ``search_root``)."""
    from ouroboros.code_search_rg import RgSearchResult

    if rg_result.truncated or len(rg_result.matches) >= max_results:
        return rg_result
    remaining = max(0, max_results - len(rg_result.matches))
    v_matches, v_trunc, v_capped, v_dead, v_files = search_virtual_sources(
        logical_root or search_root, query, regex=regex, include=include, max_results=remaining, path_allowed=path_allowed,
        deadline=deadline, dropped=dropped, skip_existing=True,
    )
    v_matches = _physical_matches(v_matches, logical_root, search_root)
    selected = (rg_result.files_selected or 0) + v_files if rg_result.files_selected is not None or v_files else None
    return RgSearchResult([*rg_result.matches, *v_matches], rg_result.truncated or v_trunc, rg_result.file_capped or v_capped,
                          rg_result.deadline_hit or v_dead, selected, python_regex_files=v_files if regex else 0)


def append_fallback_virtual_matches(
    matches: List[str], search_root: pathlib.Path, root_path: pathlib.Path, display_fn: Callable[[str], str], query: str,
    *, regex: bool, include: str, max_results: int, path_allowed: Any, deadline: Optional[float],
    dropped: Optional[Dict[str, int]], logical_root: Optional[pathlib.Path] = None,
) -> Tuple[int, bool, bool, bool]:
    """Append formatted virtual hits to fallback ``search_code`` output; return ``(files, trunc, capped, dead)``."""
    v_matches, v_trunc, v_capped, v_dead, v_files = search_virtual_sources(
        logical_root or search_root, query, regex=regex, include=include, max_results=max(0, max_results - len(matches)),
        path_allowed=path_allowed, deadline=deadline, dropped=dropped, skip_existing=True,
    )
    for m in _physical_matches(v_matches, logical_root, search_root):
        matches.append(f"{display_fn(m.path.relative_to(root_path).as_posix())}:{m.line}: {m.text}")
    return v_files, v_trunc, v_capped, v_dead
