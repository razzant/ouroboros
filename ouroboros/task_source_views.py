"""Virtual directory/read/search views, confinement, custody merge, and switch bridges for ``sources.sqlite``."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import logging
import os
import pathlib
import re
import sqlite3
import time
from datetime import datetime
from functools import partial
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from ouroboros import call_cards, task_source_store as tss
from ouroboros.task_results import validate_task_id

CHECKPOINT_CATEGORY = tss.CHECKPOINT_CATEGORY
log = logging.getLogger(__name__)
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
    An inherited (lineage) base maps to the lineage task folder it settles from, on this drive or the canonical one.
    Any other path or root, or a base that maps to none, is returned as it is."""
    path = pathlib.Path(path)
    if binding.root not in ("artifact_store", "runtime_data") or _artifact_path_parts(path) is not None:
        return path
    try:
        rel = path.relative_to(binding.base_path)
    except ValueError:
        return path
    from ouroboros.artifacts import task_artifact_dir_path, task_id_for_artifacts
    from ouroboros.tool_access import canonical_data_root, lineage_task_ids

    drive = pathlib.Path(ctx.drive_root)
    if binding.logical_base_path is None:
        base = drive if binding.root == "runtime_data" else task_artifact_dir_path(drive, task_id_for_artifacts(ctx))
        return base.joinpath(*rel.parts)
    lineage = (task_artifact_dir_path(root, task_id, create=False) for root in dict.fromkeys(
        (drive, pathlib.Path(canonical_data_root(ctx)))) for task_id in lineage_task_ids(ctx))
    base = next((folder for folder in lineage if folder.resolve(strict=False) == binding.base_path), None)
    return path if base is None else base.joinpath(*rel.parts)


def archive_index_drives(ctx: Any, binding: Any) -> frozenset:
    """Drives where a search under ``binding`` may consult the shared XZ index. That lookup takes a lock file and can
    mark the index for repair. Use it only on the task's drive, the canonical one and the admitted ``runtime_data``
    drive. In other trees with this layout (projects or nested drives), search the XZ sidecars alone."""
    if binding.root not in ("artifact_store", "runtime_data"):
        return frozenset()
    drives = [ctx.drive_root, binding.state_drive_root] + ([binding.base_path] if binding.root == "runtime_data" else [])
    return frozenset(pathlib.Path(drive).resolve(strict=False) for drive in drives)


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
    from ouroboros.evidence_packs import EvidenceCorrupt, EvidenceUnavailable, _damaged
    from ouroboros.store import busy

    if isinstance(exc, (EvidenceCorrupt, EvidenceUnavailable)):
        return exc
    if isinstance(exc, tss.ContainerLockBusy) or busy(exc, exact=True):
        return EvidenceUnavailable(f"evidence_unavailable: container busy ({label}): {exc}", reason="busy")
    if isinstance(exc, (OSError, tss.SourceContainerUnreadable)):
        return EvidenceUnavailable(f"evidence_unavailable: container unreadable ({label}): {exc}", reason="unreadable")
    if isinstance(exc, sqlite3.Error):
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
    """Verified bytes of an active row the ledger does not retire, read in one open and one snapshot."""
    try:
        retired = retired_keys(root, task_id)
        with tss._ro_conn(root, task_id, None, rel_path, txn=True) as (conn, _db, norm_rel):
            snap = None if conn is None else tss._read_snapshot_chunks(conn, norm_rel, include_retired=False)
            if snap is None or row_retired(retired, rel_path, snap[1]):
                return None
            return tss._snapshot_bytes(snap, norm_rel, max_bytes=max_bytes)
    except tss.SourceSizeExceeded:
        raise
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise _translate_container_error(exc, rel_path) from exc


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
    """Write checkpoint into ``sources.sqlite``.

    A streamed file is hashed once here and read once more to chunk it; the write's own transaction reuses an
    identical active container row without reading it back (one container open per write).
    As for a refused loose write, a native I/O failure (including unavailable stat during the SQLite open) can
    satisfy the save only if these exact bytes are already held (loose, a container row or a legacy pack, verified
    through ``evidence_packs.handle_bytes``). After a refused lock that verification does not wait again. A SQLite
    transaction error is not a readback opportunity, even when its error code says the source container is busy.
    """
    from ouroboros import evidence_packs as packs
    from ouroboros.source_retention import source_handle_digest
    from ouroboros.store import StoreBusy, StoreOpenUnavailable, acquisition_budget, busy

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
        fence()
        if file_path is not None:
            tss.put_source_file(drive_root, task_id, rel_path, file_path, category=CHECKPOINT_CATEGORY,
                                source_id=source_id, digest=in_sha, size=in_size)
        else:
            tss.put_source(drive_root, task_id, rel_path, b"" if data is None else data, category=CHECKPOINT_CATEGORY,
                           source_id=source_id)
    except (OSError, sqlite3.Error) as exc:
        if isinstance(exc, (OSError, StoreOpenUnavailable)):
            immediate = acquisition_budget(0) if isinstance(exc, tss.ContainerLockBusy) else contextlib.nullcontext()
            try:
                with immediate:
                    raw = packs.handle_bytes(drive_root, task_id, rel_path)
            except (OSError, ValueError, sqlite3.Error, StoreBusy) as readback_error:
                if isinstance(exc, tss.ContainerLockBusy):
                    raise exc from readback_error  # the exact fallback can carry a distinct, harder refusal
            else:
                if len(raw) == in_size and hashlib.sha256(raw).hexdigest() == in_sha:
                    return
        if busy(exc, exact=True):
            raise _translate_container_error(exc, rel_path) from exc
        if isinstance(exc, sqlite3.Error):
            raise OSError(errno.EIO, f"source container write failed: {exc}") from exc
        raise


def virtual_entries_at(directory: pathlib.Path, *, include_packs: bool = True) -> List[Tuple[str, bool]]:
    """Sorted ``(name, is_dir)`` entries from ``sources.sqlite`` and (optionally) ``.xz`` packs at ``directory``; in a
    finished task's call folder, the cards that moved into its call container (``call_cards``).

    A container that cannot be enumerated raises its typed ``EvidenceUnavailable``/``EvidenceCorrupt``: a listing
    never presents a partial union as complete.
    """
    parsed = _artifact_path_parts(directory)
    if not parsed:
        with call_cards.CallFolder(directory) as cards:
            return sorted((name, False) for name in cards.moved_names())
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


def verify_parent_source_race(parent: Any, task_id: str, ref: Dict[str, Any], raw: bytes, *, write_error: OSError) -> bool:
    """Confirm a winning publisher on the exact parent, without re-waiting on a refused container."""
    from ouroboros import artifacts
    from ouroboros.evidence_packs import EvidenceUnavailable
    from ouroboros.store import acquisition_budget

    if isinstance(write_error, tss.ContainerLockBusy):
        return False  # this refusal already took the immediate readback in store_checkpoint_if_absent
    busy = isinstance(write_error, EvidenceUnavailable) and write_error.reason == "busy"
    try:
        with acquisition_budget(0) if busy else contextlib.nullcontext():
            return artifacts.read_actor_source_bytes(parent, task_id, ref, retained=False) == raw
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
    """Read raw virtual source bytes from ``sources.sqlite`` or ``.xz`` pack, or a moved call card, without loose extraction."""
    from ouroboros import evidence_packs as packs

    parsed = _artifact_path_parts(target)
    if not parsed:
        return call_cards.moved(target, max_bytes=max_bytes)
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


def confined_container_handle(
    anchor: Any, root: pathlib.Path, task_id: str, rel_path: str, *, info_only: bool = False,
) -> Any:
    """Read/inspect ``rel_path`` in the ``sources.sqlite`` of ``root``, which must lie inside ``anchor``.

    The container is read in place through the ordinary read path, a read-only directory included: nothing is
    copied.
    """
    try:
        pathlib.Path(root).resolve().relative_to(pathlib.Path(anchor).resolve())
    except ValueError as exc:
        raise PermissionError(f"root escapes anchor: {root}") from exc
    if info_only:
        return container_handle_info(root, task_id, rel_path)
    return container_handle_bytes(root, task_id, rel_path)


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


def _holds_artifacts(drive: pathlib.Path) -> bool:
    """Whether ``drive`` has a ``task_results/artifacts`` folder; one that cannot be entered holds none to search."""
    try:
        return (drive / "task_results" / "artifacts").is_dir()
    except OSError:
        return False


def _admitted_artifact_roots(search_root: pathlib.Path, unread: set, *,
                             deadline: Optional[float] = None) -> List[pathlib.Path]:
    """Return admitted ``<drive>`` roots holding ``task_results/artifacts/`` beneath or enclosing ``search_root``.
    ``unread`` gains each folder of child drives that refuses its listing; the drives already met stay."""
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
        if os.path.islink(base):
            continue
        try:
            with os.scandir(base) as listing:
                for entry in listing:
                    if deadline is not None and time.monotonic() > deadline:
                        return roots
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    cand = pathlib.Path(entry.path).joinpath(*tail) if tail else pathlib.Path(entry.path)
                    if _holds_artifacts(cand):
                        roots.append(cand)
        except (FileNotFoundError, NotADirectoryError):
            continue  # no such folder: no child drives here
        except OSError:
            unread.add(base)
    return roots


def _container_targets(search_root: pathlib.Path, unread: set, *, deadline: Optional[float] = None) -> List[pathlib.Path]:
    from ouroboros.task_source_export import _iter_task_containers

    root = pathlib.Path(search_root)
    if (parsed := _artifact_path_parts(root)) is not None:
        cand = tss.container_path_for_task(parsed[0], parsed[1])
        return [cand] if cand.is_file() and not cand.is_symlink() else []
    targets: List[pathlib.Path] = []
    drives = _admitted_artifact_roots(root, unread, deadline=deadline)
    for _drive, _tid, db_path in _iter_task_containers(drives, deadline=deadline, unread=unread):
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


def _busy_at_deadline(exc: BaseException, deadline: Optional[float], wait_end: Optional[float]) -> bool:
    """A container held by a writer when the search's own deadline is about to pass: the search ends there."""
    from ouroboros import store

    busy = isinstance(exc, tss.ContainerLockBusy) or (isinstance(exc, sqlite3.OperationalError) and store.busy(exc))
    return busy and deadline is not None and (
        time.monotonic() + 0.005 >= deadline or (wait_end is not None and time.perf_counter() >= wait_end)
    )


def search_container_sources(
    search_root: pathlib.Path, query: str, *, regex: bool, include: str = "", max_results: int = 200,
    path_allowed: Any = None, deadline: Optional[float] = None, dropped: Optional[Dict[str, int]] = None,
    skip_existing: bool = False, seen_handles: Optional[set] = None, unread: Optional[set] = None,
) -> Tuple[List[Any], bool, bool, bool, int]:
    """Streamingly search admitted ``sources.sqlite`` containers without disk extraction: one read connection per
    container, one short transaction per row. The scan holds the container's in-process lock throughout (and its file
    lock on a volume without SQLite locks or for a container still in WAL mode, ``tss._ro_conn``): a writer in this
    process, or any writer there, waits for the scan of that container; a writer in another process otherwise waits at
    most one row's read. ``unread``: as in ``_admitted_artifact_roots``."""
    from ouroboros.code_search_rg import MAX_FILE_SIZE_BYTES, MAX_SEARCH_FILES_SCANNED, RgMatch, matches_include

    try:
        pattern = re.compile(query if regex else re.escape(query))
    except re.error as exc:
        raise ValueError(f"invalid regex: {exc}") from exc
    matches: List[RgMatch] = []
    files_searched = 0
    truncated = file_capped = deadline_hit = False
    root = pathlib.Path(search_root)
    targets = _container_targets(root, set() if unread is None else unread, deadline=deadline)
    # Discovery itself may have exhausted the budget without finding a target.
    if deadline is not None and time.monotonic() > deadline:
        return matches, truncated, file_capped, True, files_searched
    for db_path in targets:
        if deadline is not None and time.monotonic() > deadline:
            deadline_hit = True
            break
        if files_searched >= MAX_SEARCH_FILES_SCANNED:
            file_capped = True
            break
        if len(matches) >= max_results:
            break
        task_dir = db_path.parent.parent
        wait_end = None
        try:
            retired = retired_keys(task_dir.parents[2], task_dir.name)
            rem = max(0.0, deadline - time.monotonic()) if deadline is not None else 30.0
            # A coarse monotonic tick can still show time left after a timed lock has used all of it.
            # Measure that same remaining allowance once across the open and its rows.
            if deadline is not None:
                wait_end = time.perf_counter() + rem
            with tss._ro_conn(None, task_dir.name, db_path, timeout_sec=rem) as (conn, _db, _rel):
                rows = [] if conn is None else tss._list_rows(conn, db_path)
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
                        conn.execute("BEGIN")
                        snap = tss._read_snapshot_chunks(conn, rel, include_retired=False)
                        raw = None if snap is None else tss._snapshot_bytes(snap, rel, max_bytes=MAX_FILE_SIZE_BYTES)
                    except tss.SourceSizeExceeded:
                        if seen_handles is not None:
                            seen_handles.add(str(virtual_path))
                        if dropped is not None:
                            dropped["oversized"] = int(dropped.get("oversized") or 0) + 1
                        continue
                    except (OSError, sqlite3.Error, ValueError) as exc:
                        if _busy_at_deadline(exc, deadline, wait_end):
                            deadline_hit = True
                            break
                        if dropped is not None:
                            dropped["read_error"] = int(dropped.get("read_error") or 0) + 1
                        continue
                    finally:
                        with contextlib.suppress(sqlite3.Error):
                            conn.execute("ROLLBACK")
                    if raw is None:
                        continue
                    if seen_handles is not None:  # read: the pack copy of this path is not searched again
                        seen_handles.add(str(virtual_path))
                    files_searched += 1
                    if _scan_virtual_bytes(virtual_path, raw, pattern, max_results, matches):
                        truncated = True
                        break
        except (OSError, sqlite3.Error, ValueError) as exc:
            if _busy_at_deadline(exc, deadline, wait_end):
                deadline_hit = True
                break
            if dropped is not None:
                dropped["read_error"] = int(dropped.get("read_error") or 0) + 1
            continue
        if truncated or file_capped or deadline_hit:
            break
    return matches, truncated, file_capped, deadline_hit, files_searched


def _packed_under(search_root: pathlib.Path, unread: set, index_drives: Any = (), *,
                  deadline: Optional[float] = None) -> Iterator[Tuple[pathlib.Path, Tuple[str, int], int, Callable[[], bytes]]]:
    """``(address, (path, generation), size, reader)`` of each packed checkpoint and each moved call card at or under
    ``search_root``. ``unread`` gains what hides an unknown number of them: a sidecar or a call container that does not
    read, or a folder, of archives or of child drives, that refuses the look. The shared index is asked about such a
    sidecar only in ``index_drives`` (``archive_index_drives``); elsewhere the walk only reads."""
    from ouroboros import evidence_packs as packs

    if (place := packs._checkpoint_path(search_root)) is not None:
        places, exact = [place[:2]], "/".join(place[2]) if len(place[2]) == 3 else ""
    elif _artifact_path_parts(search_root) is not None:
        return  # elsewhere in a task's folder: packs hold checkpoints alone
    else:
        places, exact = [(drive, "") for drive in _admitted_artifact_roots(search_root, unread, deadline=deadline)], ""
    for drive, task_id in places:
        if deadline is not None and time.monotonic() > deadline:
            return
        try:
            for pack, owner, member in packs.packed_checkpoints(
                    drive, unread, task_id, indexed=drive.resolve(strict=False) in index_drives, deadline=deadline):
                if exact:
                    if member["path"] != exact:
                        continue
                    unread.clear()  # found: damage to another generation hides nothing from this search
                yield (drive / "task_results" / "artifacts" / owner / member["path"], (member["path"], member["generation"]),
                       int(member["size"]), partial(packs.member_bytes, pack, member))
                if exact:
                    return
        except NotADirectoryError:
            continue  # a file of that name: no archive folder here
        except OSError:
            unread.add(packs.packs_dir(drive))
    for folder in call_cards.folders_under(search_root, unread):
        if deadline is not None and time.monotonic() > deadline:
            return
        try:
            with call_cards.CallFolder(folder) as cards:
                for name, (_, size) in sorted(cards.moved_names().items()):
                    if (folder / name).is_relative_to(search_root):
                        yield folder / name, (name, 0), size, partial(cards.moved, name)
        except (OSError, ValueError):
            unread.add(folder)


def _search_pack_archives(
    search_root: pathlib.Path, pattern: "re.Pattern[str]", *, include: str, max_results: int, path_allowed: Any,
    deadline: Optional[float], dropped: Optional[Dict[str, int]], matches: List[Any], files_searched: int, seen_handles: set,
    unread: set, index_drives: Any,
) -> Tuple[bool, bool, bool, int]:
    from ouroboros.code_search_rg import MAX_FILE_SIZE_BYTES, MAX_SEARCH_FILES_SCANNED, matches_include

    if str(search_root) in seen_handles or os.path.isfile(search_root):
        return False, False, False, files_searched  # its container or loose copy is the one searched
    found = _packed_under(search_root, unread, index_drives, deadline=deadline)
    if _artifact_path_parts(search_root) is not None:
        # One task: a limit cuts its names in their order, wherever each was found; the index's own are listed last.
        found = sorted(found, key=lambda hit: hit[1])
    for vpath, _, size, read in found:
        if deadline is not None and time.monotonic() > deadline:
            break
        if files_searched >= MAX_SEARCH_FILES_SCANNED:
            return False, True, False, files_searched
        if str(vpath) in seen_handles or os.path.exists(vpath) or not matches_include(vpath.name, include):
            continue
        seen_handles.add(str(vpath))
        try:
            if not _call_path_allowed(path_allowed, vpath, size):
                continue
            if size > MAX_FILE_SIZE_BYTES:
                if dropped is not None:
                    dropped["oversized"] = int(dropped.get("oversized") or 0) + 1
                continue
            raw = read()
        except Exception:
            if dropped is not None:
                dropped["read_error"] = int(dropped.get("read_error") or 0) + 1
            continue
        files_searched += 1
        if _scan_virtual_bytes(vpath, raw, pattern, max_results, matches):
            return True, False, False, files_searched
    return False, False, deadline is not None and time.monotonic() > deadline, files_searched


def search_virtual_sources(
    search_root: pathlib.Path, query: str,
    *, regex: bool, include: str = "", max_results: int = 200,
    path_allowed: Any = None, deadline: Optional[float] = None,
    dropped: Optional[Dict[str, int]] = None, skip_existing: bool = False, index_drives: Any = (), unlisted: Any = (),
) -> Tuple[List[Any], bool, bool, bool, int]:
    """Search virtual sources (``sources.sqlite`` + packed checkpoints) without extracting files to disk.
    ``skip_existing``: the files under ``search_root`` are walked beside this search. ``unlisted``: the folders that
    walk could not list and has counted. ``index_drives``: as in ``_packed_under``."""
    from ouroboros.store_access import acquisition_until

    seen_handles: set = set()
    unread: set = set()  # each, met by one look or by both, hides what lies beneath it, never a match already held
    matches, truncated, file_capped, deadline_hit, files_searched = search_container_sources(
        search_root, query, regex=regex, include=include, max_results=max_results, path_allowed=path_allowed,
        deadline=deadline, dropped=dropped, skip_existing=skip_existing, seen_handles=seen_handles, unread=unread,
    )
    if not (truncated or file_capped or deadline_hit or len(matches) >= max_results):
        pattern = re.compile(query if regex else re.escape(query))
        # No index wait outlasts the deadline.
        with acquisition_until(deadline) if deadline is not None else contextlib.nullcontext():
            truncated, file_capped, deadline_hit, files_searched = _search_pack_archives(
                search_root, pattern, include=include, max_results=max_results, path_allowed=path_allowed,
                deadline=deadline, dropped=dropped, matches=matches, files_searched=files_searched,
                seen_handles=seen_handles, unread=unread, index_drives=index_drives,
            )
    counted = {pathlib.Path(os.path.realpath(folder)) for folder in unlisted} if unread else set()
    for path in unread if dropped is not None else ():
        if path.name.endswith(".members.json"):
            reason = "unlisted_archives"  # archives, not files: how many checkpoints each one holds is unknown
        elif counted & {(real := pathlib.Path(os.path.realpath(path))), *real.parents}:
            continue  # the walk of the files on disk was refused this very folder or one above it
        else:
            reason = "unlisted_directories"
        dropped[reason] = int(dropped.get(reason) or 0) + 1
    return matches, truncated, file_capped, deadline_hit, files_searched


def has_virtual_source(path: pathlib.Path, *, index_drives: Any = (), deadline: Optional[float] = None) -> bool:
    """Whether ``path`` names a directory or file inside ``sources.sqlite`` or the packs, or a call card that moved, or may name one: what this look
    could not read, or had no time for, is for the search to tell, never an absence. ``index_drives``: as in ``_packed_under``."""
    from ouroboros.store_access import acquisition_until

    parsed = _artifact_path_parts(path)
    if not (parsed or ("observability", "calls") in (path.parts[-4:-2], path.parts[-3:-1])):
        return False
    unread: set = set()
    with acquisition_until(deadline) if deadline is not None else contextlib.nullcontext():
        try:
            held = dict(virtual_entries_at(path.parent if parsed[2] else path, include_packs=False)) if parsed else {}
            if (path.name in held if parsed and parsed[2] else held) or any(
                    True for _ in _packed_under(path, unread, index_drives, deadline=deadline)):
                return True
        except (OSError, ValueError):
            return True
    return bool(unread) or deadline is not None and time.monotonic() > deadline


def merge_virtual_search(
    rg_result: Any, search_root: pathlib.Path, query: str, *, regex: bool, include: str = "", max_results: int = 200,
    path_allowed: Any = None, deadline: Optional[float] = None, dropped: Optional[Dict[str, int]] = None,
    logical_root: Optional[pathlib.Path] = None, index_drives: Any = (),
) -> Any:
    """Append virtual source search hits into an ``RgSearchResult`` without disk extraction (the containers are
    found at ``logical_root`` when given, the hits reported under ``search_root``)."""
    if rg_result.truncated or len(rg_result.matches) >= max_results:
        return rg_result._replace(truncated=True)  # no result budget remains for virtual sources
    remaining = max(0, max_results - len(rg_result.matches))
    v_matches, v_trunc, v_capped, v_dead, v_files = search_virtual_sources(
        logical_root or search_root, query, regex=regex, include=include, max_results=remaining, path_allowed=path_allowed,
        deadline=deadline, dropped=dropped, skip_existing=True, index_drives=index_drives, unlisted=rg_result.unlisted,
    )
    v_matches = _physical_matches(v_matches, logical_root, search_root)
    selected = (rg_result.files_selected or 0) + v_files if rg_result.files_selected is not None or v_files else None
    return rg_result._replace(  # what cut or failed the ripgrep part stays said
        matches=[*rg_result.matches, *v_matches], truncated=v_trunc, deadline_hit=rg_result.deadline_hit or v_dead,
        files_selected=selected, python_regex_files=v_files if regex else 0, virtual_file_capped=v_capped)


def append_fallback_virtual_matches(
    matches: List[str], search_root: pathlib.Path, root_path: pathlib.Path, display_fn: Callable[[str], str], query: str,
    *, regex: bool, include: str, max_results: int, path_allowed: Any, deadline: Optional[float],
    dropped: Optional[Dict[str, int]], logical_root: Optional[pathlib.Path] = None, index_drives: Any = (),
    unlisted: Any = (),
) -> Tuple[int, bool, bool, bool]:
    """Append formatted virtual hits to fallback ``search_code`` output; return ``(files, trunc, capped, dead)``."""
    v_matches, v_trunc, v_capped, v_dead, v_files = search_virtual_sources(
        logical_root or search_root, query, regex=regex, include=include, max_results=max(0, max_results - len(matches)),
        path_allowed=path_allowed, deadline=deadline, dropped=dropped, skip_existing=True, index_drives=index_drives,
        unlisted=unlisted,
    )
    for m in _physical_matches(v_matches, logical_root, search_root):
        matches.append(f"{display_fn(m.path.relative_to(root_path).as_posix())}:{m.line}: {m.text}")
    return v_files, v_trunc, v_capped, v_dead
