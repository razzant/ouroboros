"""Virtual directory/read/search views, confinement, custody merge, and switch bridges for ``sources.sqlite``."""

from __future__ import annotations

import contextlib
import hashlib
import os
import pathlib
import re
import shutil
import sqlite3
import tempfile
import time
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from ouroboros import task_source_store as tss
from ouroboros.task_results import validate_task_id
from ouroboros.utils import write_bytes_atomic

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


def container_handle_info(root: Any, task_id: str, rel_path: str) -> Optional[Dict[str, Any]]:
    info = tss.get_source_info(root, task_id, rel_path)
    return {"size": int(info["size"]), "sha256": info["sha256"], "loose": False} if info else None


def container_handle_bytes(root: Any, task_id: str, rel_path: str) -> Optional[bytes]:
    from ouroboros.evidence_packs import EvidenceCorrupt

    try:
        return tss.get_source_bytes(root, task_id, rel_path)
    except ValueError as exc:
        raise EvidenceCorrupt(f"evidence_corrupt: container handle {rel_path}: {exc}") from exc


def container_member_bytes(root: Any, task_id: str, member: Dict[str, Any]) -> bytes:
    """Read verified checkpoint bytes for a packed-candidate member from ``sources.sqlite``."""
    from ouroboros.evidence_packs import EvidenceCorrupt

    try:
        raw = tss.get_source_bytes(root, task_id, member["path"], container_path=member["source"])
    except ValueError as exc:
        raise EvidenceCorrupt(f"evidence_corrupt: container member {member['path']}: {exc}") from exc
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
        out.append({
            "sha256": row["sha256"], "kind": "checkpoint", "size": int(row["size"]),
            "path": row["path"], "source": db_path, "container": True,
        })
    return out


def container_has_packable_rows(root: Any, task_id: str) -> bool:
    """True when ``sources.sqlite`` for ``task_id`` has active non-saved-state checkpoint rows."""
    from ouroboros.saved_state_retirement import worked_copy

    return bool(container_loose_checkpoints(root, task_id, worked_copy, False, set()))


def has_packable_container(task_dir: Any) -> bool:
    """True when ``task_dir/sources.sqlite`` holds active packable checkpoint rows."""
    parsed = _artifact_path_parts(pathlib.Path(task_dir))
    if parsed is None:
        return tss.has_source_container(task_dir)
    return container_has_packable_rows(parsed[0], parsed[1])


def container_packed_handle_packs(root: Any, task_id: str) -> Dict[str, str]:
    rows = tss.list_sources(root, task_id, category=CHECKPOINT_CATEGORY)
    return {pathlib.PurePosixPath(r["path"]).name: tss.SOURCE_CONTAINER_NAME for r in rows}


def store_checkpoint_if_absent(
    drive_root: Any, task_id: str, rel_path: str, data: Optional[bytes] = None,
    *, source_id: str, fence: Callable[[], Any], file_path: Optional[pathlib.Path] = None,
) -> None:
    """Write checkpoint into ``sources.sqlite`` unless verified readable copy already exists (repairs corrupt container)."""
    from ouroboros.evidence_packs import handle_info

    info = handle_info(drive_root, task_id, rel_path)
    if info is not None:
        if tss.get_source_info(drive_root, task_id, rel_path) is None:
            return
        with contextlib.suppress(ValueError, OSError, sqlite3.Error):
            if tss.verify_source_sha256(drive_root, task_id, rel_path, info["sha256"], int(info["size"])):
                return
    fence()
    if file_path is not None:
        tss.put_source_file(
            drive_root, task_id, rel_path, file_path,
            category=CHECKPOINT_CATEGORY, source_id=source_id, verify_existing=True,
        )
    else:
        tss.put_source(
            drive_root, task_id, rel_path, b"" if data is None else data,
            category=CHECKPOINT_CATEGORY, source_id=source_id, verify_existing=True,
        )


def virtual_entries_at(directory: pathlib.Path) -> List[Tuple[str, bool]]:
    """Sorted ``(name, is_dir)`` entries from ``sources.sqlite`` and ``.xz`` packs at ``directory``."""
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
    with contextlib.suppress(OSError, ValueError):
        for name in _packed_checkpoint_names(root, task_id):
            _add_rel(f"source_handles/context_checkpoints/{name}")
    return sorted(entries.items(), key=lambda item: item[0])


def virtual_handle_names_at(directory: pathlib.Path) -> List[str]:
    """Combined sorted virtual entry names at ``directory`` (compat helper)."""
    return [name for name, _is_dir in virtual_entries_at(directory)]


def read_virtual_handle_bytes(target: pathlib.Path) -> Optional[bytes]:
    """Read raw virtual source bytes from ``sources.sqlite`` or ``.xz`` pack without loose extraction."""
    from ouroboros import evidence_packs as packs

    parsed = _artifact_path_parts(target)
    if not parsed:
        return None
    root, task_id, rest = parsed
    if not rest:
        return None
    rel = pathlib.PurePosixPath(*rest).as_posix()
    raw = tss.get_source_bytes(root, task_id, rel)
    if raw is not None:
        return raw
    if len(rest) == 3 and rest[:2] == packs.CHECKPOINTS_REL.parts:
        with contextlib.suppress(FileNotFoundError):
            return packs.handle_bytes(root, task_id, rel)
    return None


def confined_container_handle(
    anchor: Any, root: pathlib.Path, task_id: str, rel_path: str, *, info_only: bool = False,
) -> Any:
    """Read/inspect ``rel_path`` in ``sources.sqlite`` via ``confined_files`` without opening symlinked dirs/DBs."""
    from ouroboros.confined_files import confined_directory
    from ouroboros.evidence_packs import EvidenceCorrupt

    try:
        rel_parts = pathlib.Path(root).relative_to(anchor).parts
    except ValueError as exc:
        raise PermissionError(f"root escapes anchor: {root}") from exc
    dir_parts = (*rel_parts, "task_results", "artifacts", task_id)
    try:
        with confined_directory(anchor, dir_parts) as directory:
            handle, _ = directory.open(tss.SOURCE_CONTAINER_NAME)
            wal_handle = None
            try:
                wal_handle, _ = directory.open(f"{tss.SOURCE_CONTAINER_NAME}-wal")
            except FileNotFoundError:
                pass
            try:
                with tempfile.TemporaryDirectory(prefix="ob_csrc_") as tmp_dir:
                    snap_db = pathlib.Path(tmp_dir) / tss.SOURCE_CONTAINER_NAME
                    with open(snap_db, "wb") as dst:
                        shutil.copyfileobj(handle, dst, 1 << 20)
                    if wal_handle is not None:
                        with open(pathlib.Path(tmp_dir) / f"{tss.SOURCE_CONTAINER_NAME}-wal", "wb") as wdst:
                            shutil.copyfileobj(wal_handle, wdst, 1 << 20)
                    if info_only:
                        info = tss.get_source_info(None, task_id, rel_path, container_path=snap_db)
                        return {"size": int(info["size"]), "sha256": info["sha256"], "loose": False} if info else None
                    try:
                        return tss.get_source_bytes(None, task_id, rel_path, container_path=snap_db)
                    except ValueError as exc:
                        raise EvidenceCorrupt(f"evidence_corrupt: container handle {rel_path}: {exc}") from exc
            finally:
                with contextlib.suppress(OSError):
                    handle.close()
                if wal_handle is not None:
                    with contextlib.suppress(OSError):
                        wal_handle.close()
    except FileNotFoundError:
        return None


def _iter_task_containers(
    roots: Iterable[Any], *, deadline: Optional[float] = None,
) -> Iterator[Tuple[pathlib.Path, str, pathlib.Path]]:
    for root in roots:
        if deadline is not None and time.monotonic() > deadline:
            return
        art_dir = pathlib.Path(root) / "task_results" / "artifacts"
        if not art_dir.is_dir() or art_dir.is_symlink():
            continue
        with contextlib.suppress(OSError), os.scandir(art_dir) as listing:
            for entry in listing:
                if deadline is not None and time.monotonic() > deadline:
                    return
                if not entry.is_dir(follow_symlinks=False):
                    continue
                db_path = pathlib.Path(entry.path) / tss.SOURCE_CONTAINER_NAME
                if db_path.is_file() and not db_path.is_symlink():
                    yield pathlib.Path(root), entry.name, db_path


def seal_all_containers(drive_root: Any, *, strict: bool = False) -> None:
    """Seal every ``sources.sqlite`` under ``drive_root`` before a body handoff."""
    for _root, _task_id, db_path in _iter_task_containers((drive_root,)):
        tss.seal_container(db_path, strict=strict)


def _materialize_container_rows(
    root: pathlib.Path, task_id: str, db_path: pathlib.Path, report: Dict[str, Any], *,
    categories: Optional[Iterable[str]] = None,
) -> None:
    from ouroboros.evidence_packs import EvidenceCorrupt

    tss.seal_container(db_path, strict=True)
    allowed_cats = set(categories) if categories is not None else None
    rows = tss.list_sources(root, task_id, include_retired=False, container_path=db_path)
    if allowed_cats is not None:
        rows = [row for row in rows if row["category"] in allowed_cats]
    if not rows:
        return
    report["packs"] += 1
    task_dir = root / "task_results" / "artifacts" / validate_task_id(task_id)
    for row in rows:
        target = task_dir / row["path"]
        if target.is_symlink():
            raise EvidenceCorrupt(f"evidence_corrupt: loose target is a symlink: {target}")
        if target.is_file():
            try:
                if hashlib.sha256(target.read_bytes()).hexdigest() == row["sha256"]:
                    continue
            except OSError:
                pass
        try:
            raw = tss.get_source_bytes(root, task_id, row["path"], container_path=db_path)
        except ValueError as exc:
            raise EvidenceCorrupt(f"evidence_corrupt: container handle {row['path']}: {exc}") from exc
        if raw is None or hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise EvidenceCorrupt(f"evidence_corrupt: container handle {row['path']} unavailable")
        write_bytes_atomic(target, raw)
        report["handles"] += 1
        report["bytes"] += int(row["size"])


def container_pending_restore_bytes(roots: Iterable[Any], *, categories: Optional[Iterable[str]] = None) -> int:
    allowed_cats = set(categories) if categories is not None else None
    total = 0
    for root, task_id, db_path in _iter_task_containers(roots):
        for row in tss.list_sources(root, task_id, include_retired=False, container_path=db_path):
            if allowed_cats is not None and row["category"] not in allowed_cats:
                continue
            loose = pathlib.Path(root) / "task_results" / "artifacts" / task_id / row["path"]
            if not loose.is_file():
                total += int(row["size"])
                continue
            with contextlib.suppress(OSError):
                if hashlib.sha256(loose.read_bytes()).hexdigest() != row["sha256"]:
                    total += int(row["size"])
    return total


def container_restore_checkpoint_handles(roots: Iterable[Any], report: Dict[str, Any]) -> None:
    for root, task_id, db_path in _iter_task_containers(roots):
        _materialize_container_rows(root, task_id, db_path, report, categories=(CHECKPOINT_CATEGORY,))


def materialize_containers_for_older_body(roots: Iterable[Any], report: Dict[str, Any]) -> None:
    """Materialize all active container sources (checkpoints + residuals) before rolling back."""
    for root, task_id, db_path in _iter_task_containers(roots):
        _materialize_container_rows(root, task_id, db_path, report, categories=None)


def container_worked_copies(
    folder: pathlib.Path, worked_copy_fn: Callable[[str, str], Optional[str]], seen_names: set,
) -> List[Tuple[pathlib.Path, str, ContainerEntryStat]]:
    db_path = pathlib.Path(folder) / tss.SOURCE_CONTAINER_NAME
    if not db_path.is_file():
        return []
    out: List[Tuple[pathlib.Path, str, ContainerEntryStat]] = []
    for row in tss.list_sources(None, pathlib.Path(folder).name, category=CHECKPOINT_CATEGORY, container_path=db_path):
        name = pathlib.PurePosixPath(row["path"]).name
        kind = None if ("context_checkpoints", name) in seen_names else worked_copy_fn("context_checkpoints", name)
        if not kind:
            continue
        info = ContainerEntryStat(
            size=int(row["size"]), mtime_ns=_parse_iso_ns(row["stored_at"]),
            rel_path=row["path"], sha256=row["sha256"], container_path=db_path,
        )
        out.append((pathlib.Path(folder) / pathlib.PurePosixPath(row["path"]), kind, info))
    return out


def read_source_head(folder: pathlib.Path, rel_path: str, size: int) -> bytes:
    db_path = pathlib.Path(folder) / tss.SOURCE_CONTAINER_NAME
    chunks = tss.iter_source_chunks(None, pathlib.Path(folder).name, rel_path, container_path=db_path)
    buf = bytearray()
    for chunk in chunks:
        buf.extend(chunk)
        if len(buf) >= size:
            break
    return bytes(buf[:size])


def merge_child_container(canonical: pathlib.Path, drive: pathlib.Path, task_id: str, *, error_cls: Any = None) -> int:
    """Merge all active rows from child drive's ``sources.sqlite`` into ``canonical`` with readback check."""
    try:
        return _merge_child_container_inner(canonical, drive, task_id)
    except Exception as exc:
        if error_cls is not None:
            raise error_cls(exc) from exc
        raise


def _merge_child_container_inner(canonical: pathlib.Path, drive: pathlib.Path, task_id: str) -> int:
    child_db = tss.container_path_for_task(drive, task_id)
    if not child_db.exists():
        return 0
    if child_db.is_symlink() or not child_db.is_file():
        raise ValueError(f"unsafe child source container: {child_db}")
    tss.seal_container(child_db, strict=True)
    rows = tss.list_sources(drive, task_id, include_retired=False, container_path=child_db)
    if not rows:
        return 0
    merged, amp_totals = 0, {}
    for row in rows:
        rel, sha, size, cat = row["path"], row["sha256"], int(row["size"]), row["category"]
        if tss.verify_source_sha256(canonical, task_id, rel, sha, size):
            continue
        res = tss._put_with_chunks(
            canonical, task_id, rel,
            lambda r=rel: tss.iter_source_chunks(drive, task_id, r, container_path=child_db),
            digest=sha, size=size, category=cat, source_id=row["source_id"], record_amp=False, verify_existing=True,
        )
        if not tss.verify_source_sha256(canonical, task_id, rel, sha, size):
            raise ValueError(f"canonical container readback verification failed: {rel}")
        logical, stored, cnt = amp_totals.get(cat, (0, 0, 0))
        amp_totals[cat] = (logical + size, stored + int(res["stored_delta"]), cnt + 1)
        merged += 1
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
        cand = parsed[0] / "task_results" / "artifacts" / parsed[1] / tss.SOURCE_CONTAINER_NAME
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


def _scan_virtual_bytes(
    virtual_path: pathlib.Path, raw: bytes, pattern: "re.Pattern[str]",
    max_results: int, matches: List[Any],
) -> bool:
    from ouroboros.code_search_rg import MATCH_WINDOW_CHARS, RgMatch, match_window, search_text

    text, decodable = search_text(raw)
    for lineno, line in enumerate(text.splitlines(), 1):
        found = pattern.search(line)
        if not found:
            continue
        shown = (
            line.rstrip() if len(line) <= MATCH_WINDOW_CHARS
            else match_window(line, found.start(), found.end(),
                              count=sum(1 for _ in pattern.finditer(line)),
                              read_line=lineno if decodable else 0)
        )
        matches.append(RgMatch(path=virtual_path, line=lineno, text=shown))
        if len(matches) >= max_results:
            return True
    return False


def search_container_sources(
    search_root: pathlib.Path, query: str, *, regex: bool, include: str = "", max_results: int = 200,
    path_allowed: Any = None, deadline: Optional[float] = None,
    dropped: Optional[Dict[str, int]] = None, skip_existing: bool = False,
    seen_handles: Optional[set] = None,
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
        task_dir = db_path.parent
        try:
            rows = tss.list_sources(None, task_dir.name, include_retired=False, container_path=db_path)
        except (OSError, sqlite3.Error, ValueError):
            if dropped is not None:
                dropped["read_error"] = int(dropped.get("read_error") or 0) + 1
            continue
        for row in rows:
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
            if seen_handles is not None:
                seen_handles.add(str(virtual_path))
            if skip_existing and virtual_path.exists():
                continue
            if not matches_include(virtual_path.name, include):
                continue
            size = int(row.get("size") or 0)
            if not _call_path_allowed(path_allowed, virtual_path, size):
                continue
            if size > MAX_FILE_SIZE_BYTES:
                if dropped is not None:
                    dropped["oversized"] = int(dropped.get("oversized") or 0) + 1
                continue
            try:
                raw = tss.get_source_bytes(None, task_dir.name, rel, container_path=db_path)
            except (OSError, sqlite3.Error, ValueError):
                if dropped is not None:
                    dropped["read_error"] = int(dropped.get("read_error") or 0) + 1
                continue
            if raw is None:
                continue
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
    search_root: pathlib.Path, pattern: "re.Pattern[str]",
    *, include: str, max_results: int, path_allowed: Any,
    deadline: Optional[float], dropped: Optional[Dict[str, int]], matches: List[Any],
    files_searched: int, seen_handles: set,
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
        search_root, query, regex=regex, include=include, max_results=max_results,
        path_allowed=path_allowed, deadline=deadline, dropped=dropped,
        skip_existing=skip_existing, seen_handles=seen_handles,
    )
    if truncated or file_capped or deadline_hit or len(matches) >= max_results:
        return matches, truncated, file_capped, deadline_hit, files_searched
    pattern = re.compile(query if regex else re.escape(query))
    truncated, file_capped, deadline_hit, files_searched = _search_pack_archives(
        search_root, pattern, include=include, max_results=max_results,
        path_allowed=path_allowed, deadline=deadline, dropped=dropped,
        matches=matches, files_searched=files_searched, seen_handles=seen_handles,
    )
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
    if tss.get_source_info(root, task_id, rel) is not None:
        return True
    if rest[:2] == ("source_handles", "context_checkpoints") and len(rest) == 3:
        return rest[2] in _packed_checkpoint_names(root, task_id)
    return bool(virtual_entries_at(path))


def merge_virtual_search(
    rg_result: Any, search_root: pathlib.Path, query: str,
    *, regex: bool, include: str = "", max_results: int = 200,
    path_allowed: Any = None, deadline: Optional[float] = None, dropped: Optional[Dict[str, int]] = None,
) -> Any:
    """Append virtual source search hits into an ``RgSearchResult`` without disk extraction."""
    from ouroboros.code_search_rg import RgSearchResult

    if rg_result.truncated or len(rg_result.matches) >= max_results:
        return rg_result
    remaining = max(0, max_results - len(rg_result.matches))
    v_matches, v_trunc, v_capped, v_dead, v_files = search_virtual_sources(
        search_root, query, regex=regex, include=include, max_results=remaining,
        path_allowed=path_allowed, deadline=deadline, dropped=dropped, skip_existing=True,
    )
    selected = (rg_result.files_selected or 0) + v_files if rg_result.files_selected is not None or v_files else None
    return RgSearchResult(
        [*rg_result.matches, *v_matches], rg_result.truncated or v_trunc,
        rg_result.file_capped or v_capped, rg_result.deadline_hit or v_dead, selected,
    )


def append_fallback_virtual_matches(
    matches: List[str], search_root: pathlib.Path, root_path: pathlib.Path,
    display_fn: Callable[[str], str], query: str, *, regex: bool, include: str, max_results: int,
    path_allowed: Any, deadline: Optional[float], dropped: Optional[Dict[str, int]],
) -> Tuple[int, bool, bool, bool]:
    """Append formatted virtual hits to fallback ``search_code`` output; return ``(files, trunc, capped, dead)``."""
    v_matches, v_trunc, v_capped, v_dead, v_files = search_virtual_sources(
        search_root, query, regex=regex, include=include, max_results=max(0, max_results - len(matches)),
        path_allowed=path_allowed, deadline=deadline, dropped=dropped, skip_existing=True,
    )
    for m in v_matches:
        matches.append(f"{display_fn(m.path.relative_to(root_path).as_posix())}:{m.line}: {m.text}")
    return v_files, v_trunc, v_capped, v_dead
