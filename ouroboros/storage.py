"""Dashboard -> Storage: one complete count of every place Ouroboros owns, in a child, saved.

A *place* is a root Ouroboros owns (``PLACES``: the data folder's parts, the engine home inside
it, the configured working-copy, project and Deliverables roots, the installed program); a
*group* is one of the five bar segments a place belongs to. The count is one complete streaming
metadata walk of every place, with no time, entry or depth bound, run only when the owner asks
(``POST /api/storage/measure``) in a supervised child process at low CPU and disk priority
(``python -m ouroboros.storage``), with progress and Stop (``cancel`` kills the child). Only a
walk of every place that ended by itself writes ``state/storage_measurement.json`` (the latest and
the previous finished count, so the gauge can show growth); a count cancelled, failed or killed
before that never touches it. ``StorageCount`` is the server's owner: it spawns the child through
the maintenance-job seam, streams its lines, loads the saved file and re-reads it when its identity
changes, and never walks on a server thread. ``gateway.storage`` mounts the routes.

Before the places, the child takes a first look (``GLANCE_PHASE``): each place walked on its own for one short turn,
a linked file counted in every place that holds it, nothing shared with the count, so its results are what they were
without it; a place whose turn ends first gives what it read as a floor (``partial``), none when it read nothing, and
a place whose folder another place holds gets no size, never zero. The server keeps a running count's look and
finished places (``StorageCounter``; for the next server, ``ATTEMPT_FILE``, a file no walk counts) until its places
stand in the saved count; one that ends first leaves them beside the saved count it followed, never summed or resumed.

The same count sizes the folders deleted Projects left behind (``storage_deleted``): one inside a
place as the place's walk passes through it, one outside every place afterwards, each saved as it
ends, so Stop keeps the finished places and what it did not reach reads ``not_measured``.

The walk reads directory entries and ``lstat`` sizes, and no file contents except each task container's
(``source_handles/sources.sqlite``) source table, one read-only open per container: the count's write
amplification, the bytes the kept sources amount to against the bytes the container files take. Depth-first, it
keeps open only the folders on its current path; a link or junction is never counted and never
followed (directory-relative no-follow opens where the platform has them, a by-path recheck just
before each listing elsewhere); a vanished entry is empty; an unreadable entry adds one to
``unreadable`` and the walk goes on, so a finished count with unreadable items is still the
headline. Bytes are allocated (``st_blocks``) where the platform reports them, logical otherwise
(``basis`` says which; both are recorded); a multiply linked file counts once by its
``(device, inode)`` identity, which Windows listings lack, so there every linked file is asked
by path (the honest total is the point; the cost is time inside a low-priority child). Every
root's path and identity are collected first and a walk skips a folder that is another place's root by either, even
one created while the count runs, so the places sum to the headline whatever the roots nest like. Pacing is physical:
one millisecond of sleep per 512 ``stat`` calls. A descriptor limit a very deep tree exhausts makes that subtree
unreadable, counted as such; the walk goes on.

``--size-paths`` sizes only the directories named on stdin with the same walker (Temporary space's
optional Count sizes, ``storage_free``): one JSON string per line in, one JSON line per path out, so
the pipe carries ASCII whatever the platform's code page; nothing saved.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import logging
import os
import pathlib
import shutil
import sqlite3
import stat
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Set, Tuple

from ouroboros.task_source_store import SOURCE_CONTAINER_NAME, list_sources
from ouroboros.utils import atomic_write_json, read_json_dict, utc_now_iso

try:  # Python 3.11+
    from typing import NotRequired, TypedDict  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - CI supports Python 3.10.
    from typing_extensions import NotRequired, TypedDict  # type: ignore[assignment]

from ouroboros.storage_deleted import FolderMark, OpenMarks, StorageDeletedProjects, marks_below, outside_order, read_folders, saved_folders  # their owner
from ouroboros.storage_free import StorageFree, generation_closed  # the tray's envelope (contract schema); the generation door
from ouroboros.storage_removers import StorageRemover  # each place's removers, homed with their reader

log = logging.getLogger(__name__)

PURPOSE = "storage"  # the custody purpose and the module the child runs
SCHEMA_VERSION = 1
MEASUREMENT_FILE = pathlib.Path("state") / "storage_measurement.json"
ENGINE_DIR = "claudexor"  # the owned engine home's name (claudexor_daemon.owned_config_dir)
GROUPS: Tuple[str, ...] = ("records", "engine", "work", "temporary", "other")
# (id, group, data-relative roots or a config getter name): walk order and list order.
PLACES: Tuple[Tuple[str, str, Any], ...] = (
    ("model_calls", "records", (("observability",),)),
    ("engine", "engine", ((ENGINE_DIR,),)),
    ("task_results", "work", (("task_results",),)),
    ("archives", "work", (("archive",),)),
    ("memory_skills", "work", (("memory",), ("projects",), ("skills",), ("state", "skills"))),
    ("project_folders", "work", "get_subagent_projects_root"),
    ("deliverables", "work", "get_deliverables_root"),
    ("opened_files", "work", (("opened_files",),)),  # desktop_files: chat documents opened in other programs
    ("work_folders", "temporary", (("task_drives",), ("state", "headless_tasks"))),
    ("working_copies", "temporary", "get_subagent_worktree_root"),
    ("session_scratch", "temporary", "ouroboros.session_scratch.recorded_scratch_roots"),  # the folders its records name
    ("app_state", "other", (("state",),)),
    ("data_other", "other", ((),)),
    ("program", "other", "REPO_DIR"),
)
_LARGEST_PARTS = 8
# Parts the client reads by name whatever their rank (the engine's three-part line): always listed.
_NAMED_PARTS: Dict[str, Tuple[str, ...]] = {"engine": ("projects", "profiles")}
_PACE_EVERY = 512  # stat calls between one-millisecond sleeps: pacing one disk, not judgment
_PROGRESS_SEC = 0.25
OUTSIDE_PHASE = "deleted_projects"  # a running count's ``place`` while it walks folders no place holds
GLANCE_PHASE = "first_look"  # a running count's ``place`` while it looks at each place on its own (``current``)
ATTEMPT_FILE = pathlib.Path("state") / "storage_attempt.json"  # the server's alone (``StorageCounter``); never counted
# The first look's one turn per place, in seconds: small places answer within it, a large one shows what it read by
# then and costs the count only this, never a second walk of what the count reads; judgment, not a measured threshold.
_GLANCE_TURN = 0.5

# Directory-relative opening that never follows a link; without it the walk falls back to a
# by-path check just before each listing.
_RELATIVE = bool(getattr(os, "O_NOFOLLOW", 0) and getattr(os, "O_DIRECTORY", 0)
                 and {os.open, os.stat} <= os.supports_dir_fd and os.scandir in os.supports_fd)


class StoragePart(TypedDict):
    """One depth-1 entry of a place's roots (files directly in a root form the part ``(files)``)."""

    name: str
    bytes: int
    files: int


class StorageRest(TypedDict):
    """The parts beyond the largest eight, summed; a place's named parts (``_NAMED_PARTS``) are
    listed whatever their rank, never summed here."""

    count: int
    bytes: int


class StoragePlace(TypedDict):
    """One counted place; ``bytes`` is None when none of its present roots could be listed."""

    id: str  # an id of PLACES
    group: str  # one of GROUPS
    roots: List[str]
    present: bool
    same_volume: bool  # on the data folder's disk.
    bytes: Optional[int]
    logical_bytes: int
    files: int
    unreadable: int  # entries or folders that could not be read; the walk went on.
    parts: List[StoragePart]
    rest: StorageRest
    growth_bytes: NotRequired[Optional[int]]  # against the previous finished count, when both have it
    growth_flag: NotRequired[Literal["unreadable"]]  # either count had unreadable items here
    undecided: NotRequired[str]  # why its default folder cannot be chosen (launch_roots): unknown, never empty


class StorageVolume(TypedDict):
    """Free and total space of the data folder's volume, never a machine total."""

    free_bytes: Optional[int]
    total_bytes: Optional[int]
    observed_at: str


class StorageCount(TypedDict):
    """The last finished count (the saved ``latest``) with growth against the one before it."""

    started_at: str
    finished_at: str
    duration_seconds: float
    io_priority: str  # the disk priority the count child ran at.
    basis: Literal["allocated", "logical"]  # what `bytes` counts.
    bytes: int
    logical_bytes: int
    files: int
    unreadable: int
    volume: StorageVolume  # as observed when the count finished.
    places: List[StoragePlace]
    growth_bytes: NotRequired[Optional[int]]
    growth_since: NotRequired[str]
    growth_flag: NotRequired[Literal["unreadable"]]
    deleted_projects: NotRequired["StorageDeletedProjects"]  # absent on a count saved before it existed: not counted, never none
    write_amplification: NotRequired[Optional["StorageWriteAmplification"]]  # None: no container was measured


class StorageMeasured(TypedDict):
    """A place a running or unfinished count has measured: ``bytes`` in the count's ``basis``, a floor when ``partial``
    or ``unreadable`` is above zero. A place whose roots could not be listed at all has no row: unknown, never zero."""

    name: str  # the place id
    bytes: int
    files: int
    unreadable: int
    partial: NotRequired[Literal[True]]  # a first look its turn ended: what it read by then


class StorageCounting(TypedDict):
    """A running count: where it is (no ``place`` before the look, between it and the places, and after them); ``done``
    lists only finished places with a known size. In ``OUTSIDE_PHASE`` ``current`` names the Project; ``bytes`` and
    ``files`` count those folders alone. In ``GLANCE_PHASE`` ``current`` is the place looked at, nothing counted yet."""

    started_at: str
    place: str
    current: str
    places_done: int
    places_total: int
    bytes: int
    files: int
    done: List[StorageMeasured]
    # The first look, in the order places finished it: each place on its own, so a file linked from another place counts
    # in both and a row is not that place's share of the count, which gives each linked file to its first place. Rows
    # do not add up to anything; never a ``done`` row. A place the count then cannot read at all loses its row.
    glance: List[StorageMeasured]
    basis: NotRequired[Literal["allocated", "logical"]]  # what row bytes count; from the child's first line
    kept: NotRequired[Literal[False]]  # the disk refused its rows (``ATTEMPT_FILE``): a restart loses them


class StorageAttempt(TypedDict):
    """The first look and finished places of a count that ended before its places were saved (Stop, a failure, a
    restart), as ``StorageCounting`` had them, while the saved count is the one it followed. Never a total."""

    started_at: str  # the count's start, as its owner admitted it and the saved count would record it
    basis: Literal["allocated", "logical"]
    glance: List[StorageMeasured]
    done: List[StorageMeasured]
    kept: NotRequired[Literal[False]]  # as ``StorageCounting``'s: only on the server that holds the rows


class StorageWriteAmplification(TypedDict):
    """A stock the count measured, not a running total of writes: the bytes the kept (not retired) sources of the
    task containers it read amount to, the bytes those container files take on disk, their ratio, and how many
    containers were read. A container the count could not read is left out and counted as unreadable."""

    logical_bytes: int
    stored_bytes: int
    ratio: float  # stored / logical
    containers: int


class StorageError(TypedDict):
    at: str
    message: str
    stopped: bool  # the owner stopped it (``cancel``), as opposed to a failure


class StorageResponse(TypedDict):
    """``GET /api/storage``; the measure, cancel and free POSTs answer it too (``started`` on measure
    and free, ``reason`` when a free run did not start). ``count`` is omitted when
    ``?count=<finished_at>`` names the latest finished count; ``free`` is ``storage_free``'s tray."""

    count: NotRequired[Optional[StorageCount]]
    counting: Optional[StorageCounting]
    error: Optional[StorageError]  # the last count's end; the saved count stays.
    attempt: Optional[StorageAttempt]  # None while a count runs (``counting`` says it) or none followed the saved one
    volume: StorageVolume  # fresh at this read.
    retention_days: int
    free: "StorageFree"
    removers: Dict[str, List["StorageRemover"]]  # place id -> its removers, read on every answer (``storage_removers``)
    opened_files: bool  # files opened from chat stand now, in no count yet perhaps (``desktop_files``)
    write_amplification: NotRequired[Optional[StorageWriteAmplification]]  # None: no count measured it
    crossed: NotRequired[Literal[True]]  # a count was admitted while this was read: no count's state here, read again
    started: NotRequired[bool]
    reason: NotRequired[str]  # why a free count or run did not start: preview_outdated | busy | start_failed | unknown_group | unknown_item | not_offered | nothing_selected | selection_conflict | loss_not_accepted | view_changed.


class StorageUnavailable(Exception):
    """A count that could not run; its text is shown to the owner."""


# ---- the walk -------------------------------------------------------------------------------

def _directory_flags(follow: bool = False) -> int:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    return flags if follow else flags | getattr(os, "O_NOFOLLOW", 0)


def _close(fd: Optional[int]) -> None:
    if fd is not None:
        with contextlib.suppress(OSError):
            os.close(fd)


def _is_reparse(info: os.stat_result) -> bool:
    """A symlink or Windows junction/reparse point is never traversed."""
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0)
                                             & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _listing_stat(entry: os.DirEntry, directory_fd: Optional[int]) -> os.stat_result:
    """An entry's own metadata, relative to its open parent where the platform allows."""
    if directory_fd is not None:
        return os.stat(entry.name, dir_fd=directory_fd, follow_symlinks=False)
    return entry.stat(follow_symlinks=False)


def _path_stat(path: str) -> os.stat_result:
    """A by-path ``lstat``: Windows listings carry no inode or link count, the file itself does."""
    return os.lstat(path)


def allocated_bytes(info: os.stat_result) -> Optional[int]:
    """Disk allocation reported by this stat, including zero, or None if unavailable."""
    blocks = getattr(info, "st_blocks", None)
    return None if blocks is None else int(blocks) * 512


def _identity(path: str) -> Optional[Tuple[int, int]]:
    """A directory's ``(device, inode)``, following links (roots are resolved first); None when
    the path is absent, not a directory, or the platform reports no identity."""
    try:
        info = os.stat(path)
    except (OSError, ValueError):
        return None
    return (info.st_dev, info.st_ino) if stat.S_ISDIR(info.st_mode) and info.st_ino else None


def _open_root(base: str, parts: Tuple[str, ...]) -> Tuple[str, Optional[int]]:
    """Open one root: BASE (a resolved configured root, followed) then each PART relative to it,
    never through a link: (``"open"`` | ``"absent"`` | ``"error"``, descriptor)."""
    path, fd = base, None
    try:
        if _RELATIVE:
            fd = os.open(base, _directory_flags(follow=True))
        elif not os.path.isdir(base):
            return ("absent" if not os.path.lexists(base) else "error"), None
        for part in parts:
            path = os.path.join(path, part)
            if fd is not None:
                child = os.open(part, _directory_flags(), dir_fd=fd)
                _close(fd)
                fd = child
            else:
                info = _path_stat(path)
                if _is_reparse(info) or not stat.S_ISDIR(info.st_mode):
                    return "error", None
    except FileNotFoundError:
        _close(fd)
        return "absent", None
    except OSError:  # a link, a file or a refusal where a folder should be
        _close(fd)
        return "error", None
    return "open", fd


class _Spent(Exception):
    """A first-look walk reached its ``until``. Not an ``OSError``, so the walk stops at once, closing what it holds,
    instead of counting an unreadable entry; ``_walk_roots`` then answers what it read, with ``_Walk.spent`` set."""


class _Walk:
    """What one count shares across its places: linked-file identities, the pacing counter and the progress clock.
    ``skip`` maps the identities of the places' root folders to their places and ``reserved`` their configured paths,
    so a folder created at one while the count runs is that place's too; a walk passes over every one not ``place``'s,
    whose walk this is, and over ``own``, the file the server rewrites while the count runs (``ATTEMPT_FILE``), and
    its atomic write's copies. ``marks`` holds the registered folders to attribute bytes to; ``sources``, when given,
    sums the task containers the walk passes (``_count_container``); ``until``, when given, is the clock reading from
    which the walk stops before its next root or entry (the first look's turn), setting ``spent``."""

    def __init__(self, skip: Optional[Dict[Tuple[int, int], str]] = None, reserved: Optional[Dict[str, str]] = None,
                 own: str = "", *, seen: Optional[Set[Tuple[int, int]]] = None, until: Optional[float] = None,
                 marks: Optional[Dict[Tuple[int, int], FolderMark]] = None, place: Optional[str] = None,
                 progress: Optional[Callable[[str, int, int], None]] = None, sources: Optional[List[int]] = None,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                 checkpoint: Optional[Callable[[], None]] = None) -> None:
        self.skip = skip or {}
        self.reserved = reserved or {}
        self.own = own
        self.copies = (os.path.join(os.path.dirname(own), f".{os.path.basename(own)}.tmp."),) if own else ()
        self.marks = marks or {}
        self.place = place
        self.sources = sources
        self.seen: Set[Tuple[int, int]] = set() if seen is None else seen
        self.stats = 0
        self.until = until
        self.spent = False
        self._progress = progress
        self._checkpoint = checkpoint
        self._clock, self._sleep = clock, sleep
        self._reported = clock()

    def paced(self) -> None:
        if self._checkpoint is not None:
            self._checkpoint()
        self.stats += 1
        if self.stats % _PACE_EVERY == 0:
            self._sleep(0.001)
        if self.until is not None and self._clock() >= self.until:
            self.spent = True
            raise _Spent

    def tick(self, current: str, counted: int, files: int) -> None:
        if self._progress is not None and self._clock() - self._reported >= _PROGRESS_SEC:
            self._reported = self._clock()
            self._progress(current, counted, files)


def _walk_roots(roots: List[Tuple[str, Tuple[str, ...]]], walk: _Walk, named: Tuple[str, ...] = ()) -> Dict[str, Any]:
    """Count every ROOT (``(base, parts)``) completely: allocated and logical bytes, files,
    unreadable entries, and the depth-1 parts (the largest eight, plus NAMED ones whatever their
    rank). A root the platform cannot list at all leaves the place unknown (``bytes`` None) rather
    than zero; an absent root is a truthful empty."""
    counted = logical = files = unreadable = 0
    present = listed = False
    parts: Dict[str, List[int]] = {}
    prefixed = len(roots) > 1
    # Depth-first: only the folders on the current path are open, each as (path, own descriptor
    # or None, its listing, level, the depth-1 part it belongs to, the marks it counts toward).
    frames: List[Tuple[str, Optional[int], Any, int, str, OpenMarks]] = []

    def unread(marks: OpenMarks) -> None:
        nonlocal unreadable
        unreadable += 1
        for mark, _part in marks:
            mark.unreadable += 1

    def enter(path: str, fd: Optional[int], level: int, part: str, marks: OpenMarks) -> None:
        nonlocal listed
        try:
            if fd is None:  # the by-path fallback re-checks the folder just before listing it
                info = _path_stat(path)
                if _is_reparse(info) or not stat.S_ISDIR(info.st_mode):
                    unread(marks)  # it changed into a link or a file while counting
                    return
            listing = os.scandir(fd if fd is not None else path)
        except FileNotFoundError:
            _close(fd)  # removed while counting: it holds nothing now
            return
        except OSError:
            _close(fd)
            unread(marks)
            return
        listed = True
        for mark, _part in marks:
            mark.listed = True
        frames.append((path, fd, listing, level, part, marks))

    def leave() -> None:
        _path, fd, listing, _level, _part, _marks = frames.pop()
        listing.close()
        _close(fd)

    def account(part: str, size: int) -> None:
        total = parts.setdefault(part, [0, 0])
        total[0] += size
        total[1] += 1

    try:
        for base, rel in roots:
            walk.paced()  # a root's open is paced too, and a turn ends between roots: an empty one costs only its open
            status, fd = _open_root(base, rel)
            if status == "absent":
                continue
            present = True
            if status != "open":
                unreadable += 1
                continue
            root_path = os.path.join(base, *rel)
            root_name = ("/".join(rel) if rel else os.path.basename(base.rstrip(os.sep))) if prefixed else ""
            enter(root_path, fd, 0, "", marks_below((), "", walk.marks.get(_identity(root_path)), walk.place))
            while frames:
                directory, directory_fd, listing, level, part, marks = frames[-1]
                try:
                    entry = next(listing)
                except (StopIteration, FileNotFoundError):
                    leave()
                    continue
                except OSError:
                    unread(marks)
                    leave()
                    continue
                child = os.path.join(directory, entry.name)
                try:
                    walk.paced()  # before the stat, so a refused one, too, ends a turn spent
                    info = _listing_stat(entry, directory_fd)
                    if _is_reparse(info):
                        continue  # a link is never counted and its target never walked
                    if stat.S_ISDIR(info.st_mode):
                        if not info.st_ino:  # a Windows listing has no identity: ask the folder itself
                            info = _path_stat(child)
                            if _is_reparse(info) or not stat.S_ISDIR(info.st_mode):
                                unread(marks)  # it changed into a link or a file while counting
                                continue
                        identity = (info.st_dev, info.st_ino)
                        holder = walk.skip.get(identity) or walk.reserved.get(os.path.normcase(child))
                        if holder not in (None, walk.place):  # another place's root: counted there
                            for mark, _part in marks:
                                mark.holds.add(holder)
                            continue
                        name = part if level else (f"{root_name}/{entry.name}" if root_name else entry.name)
                        below = marks_below(marks, entry.name, walk.marks.get(identity), walk.place)
                        child_fd = (os.open(entry.name, _directory_flags(), dir_fd=directory_fd)
                                    if directory_fd is not None else None)
                        enter(child, child_fd, level + 1, name, below)
                        continue
                    if not stat.S_ISREG(info.st_mode) or child == walk.own or child.startswith(walk.copies):
                        continue  # what the count's owner writes while it runs is never part of what it measures
                    if info.st_nlink != 1 and not info.st_ino:
                        # Windows listings carry no link count or inode: ask the file itself.
                        info = _path_stat(child)
                        if not stat.S_ISREG(info.st_mode) or _is_reparse(info):
                            continue
                    if info.st_nlink > 1 and info.st_ino:
                        identity = (info.st_dev, info.st_ino)
                        if identity in walk.seen:
                            continue  # a hard link already counted in this walk
                        walk.seen.add(identity)
                    size = allocated_bytes(info)
                    size = info.st_size if size is None else size
                    counted += size
                    logical += info.st_size
                    files += 1
                    account(part if level else (f"{root_name}/(files)" if root_name else "(files)"), size)
                    for mark, mark_part in marks:
                        mark.add(mark_part or "(files)", size)
                    if (walk.sources is not None and entry.name == SOURCE_CONTAINER_NAME
                            and os.path.basename(directory) == "source_handles"):
                        _count_container(walk.sources, child, info.st_size)
                except FileNotFoundError:
                    continue  # removed while counting: it holds nothing now
                except OSError:
                    unread(marks)  # includes a folder swapped for a link before it opened
                walk.tick(part, counted, files)
    except _Spent:
        pass  # the first look's turn is over: what it read stands, ``walk.spent`` says it is a floor
    finally:
        while frames:
            leave()
    ranked = sorted(parts.items(), key=lambda item: (-item[1][0], item[0]))
    shown = ranked[:_LARGEST_PARTS] + [item for item in ranked[_LARGEST_PARTS:] if item[0] in named]
    rest = [item for item in ranked[_LARGEST_PARTS:] if item[0] not in named]
    return {
        "present": present,
        "bytes": None if present and unreadable and not listed else counted,
        "logical_bytes": logical,
        "files": files,
        "unreadable": unreadable,
        "parts": [{"name": name, "bytes": total[0], "files": total[1]} for name, total in shown],
        "rest": {"count": len(rest), "bytes": sum(total[0] for _name, total in rest)},
    }


# ---- the count ------------------------------------------------------------------------------

def place_roots(data_root: Any) -> List[Dict[str, Any]]:
    """The place table resolved for DATA_ROOT: ``{"id", "group", "roots": [(base, parts)]}`` in
    walk order; configured roots come from ``config`` getters, never from the client. A default
    work root that cannot be chosen carries the refusal as ``undecided`` and no root to walk."""
    from ouroboros import config
    from ouroboros.launch_roots import WorkRootUnavailable

    data = os.path.realpath(os.fspath(data_root))
    rows = []
    for place_id, group, spec in PLACES:
        undecided = ""
        if isinstance(spec, str) and "." in spec:  # a lister of the roots its records name (session_scratch)
            module, function = spec.rsplit(".", 1)
            roots = [(path, ()) for path in getattr(importlib.import_module(module), function)(data)]
        elif isinstance(spec, str):
            configured = getattr(config, spec)
            try:
                configured = configured() if callable(configured) else configured
            except WorkRootUnavailable as refusal:  # counted as unknown, never guessed
                configured, undecided = None, str(refusal)
            roots = [(os.path.realpath(os.fspath(configured)), ())] if configured else []
        else:
            roots = [(data, tuple(parts)) for parts in spec]
        rows.append({"id": place_id, "group": group, "roots": roots, **({"undecided": undecided} if undecided else {})})
    return rows


def _volume(path: Any) -> StorageVolume:
    try:
        usage = shutil.disk_usage(os.fspath(path))
        free, total = usage.free, usage.total
    except OSError:
        free = total = None
    return {"free_bytes": free, "total_bytes": total, "observed_at": utc_now_iso()}


def _opened_now(data_root: Any) -> bool:
    """Whether files opened from chat stand now; a place that cannot be looked into has none to show."""
    try:
        return bool(os.listdir(pathlib.Path(data_root, "opened_files")))
    except OSError:
        return False


def measure(data_root: Any, *, places: Optional[List[Dict[str, Any]]] = None, io_priority: str = "unchanged",
            progress: Optional[Callable[[Dict[str, Any]], None]] = None, keep: Callable[[StorageCount], None] = lambda _record: None,
            started_at: Optional[str] = None,
            clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> StorageCount:
    """The first look, then one complete count of every place, then of the deleted Projects' folders no place holds
    (module docstring); the record ``save_count`` keeps. PROGRESS, when given, receives a ``StorageCounting``-shaped
    dict as each place is entered, in the look too, at most every 250 ms within one and once all are done; KEEP the
    record as it stands once the places are done and after each outside folder; STARTED_AT is the count's start as its
    owner admitted it (now, when not given)."""
    root = os.path.realpath(os.fspath(data_root))
    if not os.path.isdir(root):
        raise StorageUnavailable("The data folder could not be found.")
    table = places if places is not None else place_roots(root)
    own = os.path.join(root, *ATTEMPT_FILE.parts)  # the server's file of this count (``_Walk``): never counted
    began, started_at = clock(), started_at or utc_now_iso()
    try:
        volume_device = os.stat(root).st_dev
        basis: Literal["allocated", "logical"] = "allocated" if allocated_bytes(os.stat(root)) is not None else "logical"
    except OSError:
        volume_device, basis = None, "logical"
    # Every root's path and identity first: a walk skips a folder another place owns, and a root an earlier place
    # already names or holds (two places resolving to one folder) is walked once, by that place.
    claimed: Dict[Tuple[int, int], str] = {}
    reserved: Dict[str, str] = {}  # every root's path, present or not
    resolved: List[Tuple[Dict[str, Any], List[Tuple[str, Tuple[str, ...]]]]] = []
    aliased: Set[str] = set()  # places a root of which is another place's folder: no first look of their own
    for row in table:
        roots: List[Tuple[str, Tuple[str, ...]]] = []
        for base, parts in row["roots"]:
            path = os.path.join(base, *parts)
            identity = _identity(path)
            holder = reserved.get(os.path.normcase(path)) or (claimed.get(identity) if identity is not None else None)
            if holder is not None:  # named or held already: walked once, by the place that came first
                if holder != row["id"]:
                    aliased.add(row["id"])
                continue
            reserved[os.path.normcase(path)] = row["id"]
            if identity is not None:
                claimed[identity] = row["id"]
            roots.append((base, parts))
        resolved.append((row, roots))
    done: List[StorageMeasured] = []
    glance: List[StorageMeasured] = []
    totals = [0, 0]  # bytes and files of the finished places

    def report(place_id: str, base: List[int], named: str = "") -> Callable[[str, int, int], None]:
        def send(current: str, counted: int, files: int) -> None:
            if progress is not None:
                progress({"started_at": started_at, "place": place_id, "current": named or current,
                          "places_done": len(results), "places_total": len(table), "bytes": base[0] + counted,
                          "files": base[1] + files, "done": list(done), "glance": list(glance), "basis": basis})
        return send

    results: List[StoragePlace] = []
    # The first look (module docstring): the count's nesting, but its own linked-file set, no marks and no containers.
    for row, roots in resolved:
        if row["id"] in aliased or row.get("undecided"):  # one another place holds, or none chosen: unknown, never zero
            continue
        report(GLANCE_PHASE, [0, 0], row["id"])("", 0, 0)  # named before its first listing
        look = _Walk(claimed, reserved, own, place=row["id"], until=clock() + _GLANCE_TURN, clock=clock, sleep=sleep)
        alone = _walk_roots(roots, look)
        if alone["bytes"] is not None and (alone["files"] or not look.spent):  # a turn that read nothing: no size
            glance.append({"name": row["id"], "bytes": alone["bytes"], "files": alone["files"],
                           "unreadable": alone["unreadable"], **({"partial": True} if look.spent else {})})
    # After the look, which uses no marks, and its rows, the last place's too: the registry stats every registered
    # folder once, so a mount that hangs on `stat` delays the places, not the look; walk order (``outside_order``,
    # below) cannot spare the count that.
    report("", [0, 0])("", 0, 0)
    deleted_state, no_folder, folders = read_folders(root, volume_device)
    marks = {mark.identity: mark for mark in folders if mark.identity is not None}
    seen: Set[Tuple[int, int]] = set()  # linked files count once across the whole count
    sources = [0, 0, 0]  # the task containers the places hold: kept source bytes, container file bytes, containers
    for row, roots in resolved:
        send = report(row["id"], totals)
        send("", 0, 0)  # named before its first listing, with the places finished so far
        walk = _Walk(claimed, reserved, own, seen=seen, marks=marks, place=row["id"], progress=send, sources=sources,
                     clock=clock, sleep=sleep)
        counted = _walk_roots(roots, walk, _NAMED_PARTS.get(row["id"], ()))
        same_volume = all(_same_device(os.path.join(base, *parts), volume_device) for base, parts in roots)
        place: StoragePlace = {"id": row["id"], "group": row["group"],
                               "roots": [os.path.join(base, *parts) for base, parts in roots],
                               "same_volume": same_volume, **counted}
        if row.get("undecided"):  # a root that could not be chosen: one unread item of unknown size
            place.update(present=True, bytes=None, unreadable=place["unreadable"] + 1, undecided=row["undecided"])
        results.append(place)
        if place["bytes"] is not None:
            done.append({"name": row["id"], "bytes": place["bytes"], "files": place["files"],
                         "unreadable": place["unreadable"]})
        else:  # unknown to the count, as the saved count will say: an earlier look is no size of it now
            glance[:] = [looked for looked in glance if looked["name"] != row["id"]]
        totals[0] += counted["bytes"] or 0
        totals[1] += counted["files"]
    report("", totals)("", 0, 0)  # every place's row, the last's too, before a save the disk may refuse

    def record() -> StorageCount:
        return {
            "started_at": started_at,
            "finished_at": utc_now_iso(),
            "duration_seconds": round(max(0.0, clock() - began), 2),
            "io_priority": io_priority,
            "basis": basis,
            "bytes": totals[0],
            "logical_bytes": sum(place["logical_bytes"] for place in results),
            "files": totals[1],
            "unreadable": sum(place["unreadable"] for place in results),
            "volume": _volume(root),
            "places": results,
            "deleted_projects": saved_folders(deleted_state, no_folder, folders),
            "write_amplification": ({"logical_bytes": sources[0], "stored_bytes": sources[1],
                                     "ratio": round(sources[1] / sources[0], 4), "containers": sources[2]}
                                    if sources[0] > 0 else None),
        }

    outside = outside_order([mark for mark in folders if mark.state == "not_measured" and not mark.reached])
    if outside:
        keep(record())  # the places stand whatever an outside folder does next
    so_far = [0, 0]  # what the outside walks counted, each folder once (an inner one is in its outer walk): never in the headline
    for mark in outside:
        if not mark.reached:
            send = report(OUTSIDE_PHASE, so_far, mark.projects[0]["name"])
            send("", 0, 0)  # said before its first listing: a disk that hangs there is named on screen
            walked = _walk_roots([(mark.path, ())], _Walk(claimed, reserved, seen=seen, marks=marks, progress=send,
                                                            clock=clock, sleep=sleep))
            so_far[0] += walked["bytes"] or 0
            so_far[1] += walked["files"]
            mark.reached = True
            keep(record())
    return record()


def _same_device(path: str, device: Optional[int]) -> bool:
    try:
        return device is None or os.stat(path).st_dev == device
    except OSError:
        return True  # absent: nothing to be elsewhere


def size_paths(paths: List[str], *, progress: Optional[Callable[[Dict[str, Any]], None]] = None,
               each: Optional[Callable[[Dict[str, Any]], None]] = None,
               clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
               checkpoint: Optional[Callable[[], None]] = None) -> List[Dict[str, Any]]:
    """Size each directory in PATHS on its own (a link counted once inside one folder, never
    across folders, so an item's size is what that folder occupies). EACH receives every result
    as it is known; PROGRESS a ``{done, total, bytes}`` dict at most every 250 ms. CHECKPOINT runs
    before each root open or entry stat, independently of progress."""
    sizes: List[Dict[str, Any]] = []
    total_bytes = 0
    for index, path in enumerate(paths):
        def send(_current: str, counted: int, _files: int, index=index) -> None:
            if progress is not None:
                progress({"done": index, "total": len(paths), "bytes": total_bytes + counted})
        walk = _Walk(progress=send, clock=clock, sleep=sleep, checkpoint=checkpoint)
        counted = _walk_roots([(os.path.realpath(path), ())], walk)
        row = {"path": path, "bytes": counted["bytes"], "files": counted["files"], "unreadable": counted["unreadable"]}
        total_bytes += counted["bytes"] or 0
        sizes.append(row)
        if each is not None:
            each(row)
    return sizes


# ---- the saved file -------------------------------------------------------------------------

_REQUIRED = {"started_at": str, "finished_at": str, "bytes": int, "files": int, "unreadable": int, "places": list}


def load_saved(data_root: Any) -> Optional[Dict[str, Any]]:
    """The saved file when it is this schema and carries a finished count; else None ("no count
    yet", never zero): absent, unreadable, foreign or malformed alike."""
    raw = read_json_dict(pathlib.Path(data_root) / MEASUREMENT_FILE)
    if not raw or raw.get("_schema_version") != SCHEMA_VERSION:
        return None
    latest = raw.get("latest")
    if not isinstance(latest, dict) or any(not isinstance(latest.get(key), kind) or isinstance(latest.get(key), bool)
                                           for key, kind in _REQUIRED.items()):
        return None
    if not all(isinstance(place, dict) and isinstance(place.get("id"), str) for place in latest["places"]):
        return None
    previous = raw.get("previous")
    if not _is_summary(previous):
        previous = None  # a malformed summary loses growth, never the count or the reader
    return {"latest": latest, "previous": previous}


def _is_summary(value: Any) -> bool:
    """The shape ``_summary`` writes: the only ``previous`` ``with_growth`` and the mind's fact read."""
    if not isinstance(value, dict) or any(not isinstance(value.get(key), kind) or isinstance(value.get(key), bool)
                                          for key, kind in _REQUIRED.items() if key != "started_at"):
        return False
    return all(isinstance(place, dict) and isinstance(place.get("id"), str) for place in value["places"])


def _summary(latest: Dict[str, Any]) -> Dict[str, Any]:
    return {"finished_at": latest["finished_at"], "basis": latest.get("basis"), "bytes": latest["bytes"],
            "files": latest["files"], "unreadable": latest["unreadable"],
            "places": [{"id": place["id"], "bytes": place.get("bytes"), "unreadable": place.get("unreadable", 0)}
                       for place in latest["places"]]}


def save_count(data_root: Any, latest: StorageCount) -> None:
    """Keep LATEST as the saved count and the count it replaces as ``previous`` (the last two
    finished counts; only a finished walk calls this, from the child). The same count saved
    again (its ``started_at``, as its outside folders end) replaces itself and keeps ``previous``."""
    saved = load_saved(data_root)
    same = saved is not None and saved["latest"]["started_at"] == latest["started_at"]
    atomic_write_json(pathlib.Path(data_root) / MEASUREMENT_FILE, {
        "_schema_version": SCHEMA_VERSION, "latest": latest,
        "previous": saved["previous"] if same else _summary(saved["latest"]) if saved else None,
    })


def _sizes(rows: Any) -> List[StorageMeasured]:
    """The ``StorageMeasured`` rows in ROWS; a row that is not a size is left out."""
    facts = ("bytes", "files", "unreadable")
    return [{"name": row["name"], **{fact: row[fact] for fact in facts},  # type: ignore[misc]
             **({"partial": True} if row.get("partial") is True else {})}
            for row in (rows if isinstance(rows, list) else [])
            if isinstance(row, dict) and isinstance(row.get("name"), str)
            and all(type(row.get(fact)) is int and row[fact] >= 0 for fact in facts)]


def _attempt(source: Dict[str, Any]) -> Optional[StorageAttempt]:
    """SOURCE's rows under its start and basis, a running count's or a kept file's; None without a row."""
    if not isinstance(source.get("started_at"), str) or source.get("basis") not in ("allocated", "logical"):
        return None
    attempt: StorageAttempt = {"started_at": source["started_at"], "basis": source["basis"],
                               "glance": _sizes(source.get("glance")), "done": _sizes(source.get("done"))}
    return attempt if attempt["glance"] or attempt["done"] else None


def load_attempt(data_root: Any, latest: Optional[Dict[str, Any]]) -> Optional[StorageAttempt]:
    """The rows a server kept for an unfinished count (``ATTEMPT_FILE``) while LATEST, the saved count, is the one it
    followed (``after``: its ``started_at``, null for none; an identity, never a clock order); else None."""
    raw = read_json_dict(pathlib.Path(data_root) / ATTEMPT_FILE) or {}
    followed = "after" in raw and raw["after"] == (latest.get("started_at") if latest else None)
    return _attempt(raw) if followed and raw.get("_schema_version") == SCHEMA_VERSION else None


def _growth(now: Any, then: Any) -> Optional[int]:
    return now - then if isinstance(now, int) and isinstance(then, int) else None


def with_growth(latest: Dict[str, Any], previous: Optional[Dict[str, Any]]) -> StorageCount:
    """LATEST with ``growth_bytes``/``growth_since`` against PREVIOUS on the total and on each place both counts hold,
    flagged when either had unreadable items there; none unless both name one ``basis`` (an old summary names none)."""
    count = {**latest, "places": [dict(place) for place in latest["places"]]}
    if (not previous or not isinstance(previous.get("finished_at"), str)
            or not previous.get("basis") or previous["basis"] != latest.get("basis")):
        return count  # type: ignore[return-value]
    count["growth_bytes"] = _growth(latest.get("bytes"), previous.get("bytes"))
    count["growth_since"] = previous["finished_at"]
    if latest.get("unreadable") or previous.get("unreadable"):
        count["growth_flag"] = "unreadable"
    before = {place.get("id"): place for place in previous.get("places") or [] if isinstance(place, dict)}
    for place in count["places"]:
        then = before.get(place["id"])
        if then is None:
            continue
        place["growth_bytes"] = _growth(place.get("bytes"), then.get("bytes"))
        if place.get("unreadable") or then.get("unreadable"):
            place["growth_flag"] = "unreadable"
    return count  # type: ignore[return-value]


# ---- the server half ------------------------------------------------------------------------

def write_amplification(count: Optional[Dict[str, Any]]) -> Optional[StorageWriteAmplification]:
    """The write amplification a saved COUNT measured, no walk and no container read; ``None`` when there is no
    count, it measured no container, or its figure cannot be read as numbers (an unknown is never zero)."""
    try:
        measured = (count or {}).get("write_amplification")
        if not isinstance(measured, dict) or int(measured["logical_bytes"]) <= 0:
            return None
        logical, stored = int(measured["logical_bytes"]), int(measured["stored_bytes"])
        return {"logical_bytes": logical, "stored_bytes": stored, "ratio": round(stored / logical, 4),
                "containers": int(measured["containers"])}
    except (TypeError, ValueError, KeyError):
        return None


def _count_container(sources: List[int], path: str, stored: int) -> None:
    """Add the task container at PATH (STORED bytes on disk) to the count's SOURCES: the sizes of its kept sources,
    read in one read-only open. A container that cannot be read raises ``OSError``: the walk counts it unreadable."""
    try:
        rows = list_sources(None, os.path.basename(os.path.dirname(os.path.dirname(path))), container_path=path)
    except (sqlite3.Error, ValueError) as exc:
        raise OSError(f"task container unreadable: {exc}") from exc
    sources[0] += sum(int(row["size"]) for row in rows)
    sources[1] += stored
    sources[2] += 1


class StorageCounter:
    """The server's count owner (module docstring): one child at a time, progress streamed from its stdout, the saved
    file read when its identity changes, an unfinished count's rows (``_run``), Stop and the exit census."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._cancel = False
        self._process = None
        self._thread: Optional[threading.Thread] = None
        self._counting: Optional[StorageCounting] = None
        self._error: Optional[StorageError] = None
        self._attempt: Optional[StorageAttempt] = None
        self._counted_here = False  # True from its first count: ``_attempt`` answers, not the last server's file
        self._refused = False  # the disk refused the rows this server shows (``_run``): they answer ``kept: false``
        self._saved: Tuple[Any, Optional[Dict[str, Any]]] = (None, None)  # the file's identity and what it held

    def saved(self, data_root: Any) -> Optional[Dict[str, Any]]:
        """The saved file, re-read only when its path or identity changed (one ``stat``). No lock: neither Stop nor a
        count's end waits for a slow disk, and the pair is replaced whole, so a reader sees one file's."""
        path = pathlib.Path(data_root) / MEASUREMENT_FILE
        try:
            info = path.stat()
            key = (str(path), info.st_mtime_ns, info.st_size)
        except OSError:
            key = (str(path), None, None)
        known, saved = self._saved
        if key != known:
            saved = load_saved(data_root) if key[1] is not None else None
            self._saved = (key, saved)
        return saved

    def projection(self, data_root: Any, *, count_token: Optional[str] = None,
                   free: Optional[Any] = None) -> StorageResponse:
        """Passive: the saved count with growth, the running count, the last error, an unfinished count's rows, fresh
        free space, the free-space tray (``free``: a ``storage_free.FreeSpace``, the module's own by default) and each
        place's removers; ``count_token`` equal to the latest ``finished_at`` omits the unchanged count. The state comes
        before the saved file, which a count it shows ended has written: no answer pairs that end with an older one. A
        count admitted while it reads replaces that state and owns the rows' file: the answer then carries no count's
        state and says ``crossed``, so a page keeps what it shows and reads again."""
        from ouroboros import storage_free, storage_removers

        with self._lock:
            counting = dict(self._counting) if self._counting else None
            error = dict(self._error) if self._error else None
            attempt: Optional[Dict[str, Any]] = dict(self._attempt) if self._attempt else None
            counted_here, refused, admitted = self._counted_here, self._refused, self._thread
        saved = self.saved(data_root)
        latest = with_growth(saved["latest"], saved["previous"]) if saved else None
        if not counted_here:  # no count here yet: what the last server kept
            attempt = load_attempt(data_root, saved["latest"] if saved else None)  # type: ignore[assignment]
        shown = counting or attempt
        if refused and shown:
            shown["kept"] = False
        response: StorageResponse = {  # type: ignore[typeddict-item]
            "counting": counting, "error": error, "volume": _volume(data_root), "attempt": attempt,
            "retention_days": _retention_days(), "free": (free or storage_free.free).projection(data_root),
            "removers": storage_removers.place_removers(data_root, recent=True),  # 1 s polls share one engine read
            "opened_files": _opened_now(data_root),
            "write_amplification": write_amplification(saved["latest"] if saved else None),
        }
        with self._lock:  # after the last read, a slow one too: each admission is its own thread (``start``)
            if self._thread is not admitted:
                response.update({"counting": None, "error": None, "attempt": None, "crossed": True})
        if not (latest and count_token and count_token == latest["finished_at"]):
            response["count"] = latest
        return response

    def start(self, data_root: Any, repo_dir: Any) -> bool:
        """Start one count unless one runs, Stop came or the generation closed; False: joined the running one or refused."""
        with self._lock:
            if self._stopped.is_set() or generation_closed() or (self._thread is not None and self._thread.is_alive()):
                return False
            self._thread = threading.Thread(target=self._run, args=(pathlib.Path(data_root), pathlib.Path(repo_dir)),
                                            name="storage-count", daemon=True)  # first: the exit census names it from here
            self._cancel = False
            self._error = None
            self._counting = {"started_at": utc_now_iso(), "place": "", "current": "", "places_done": 0,
                              "places_total": len(PLACES), "bytes": 0, "files": 0, "done": [], "glance": []}
            try:
                self._thread.start()
            except RuntimeError:
                self._counting, self._thread = None, None
                self._error = {"at": utc_now_iso(), "message": "The count could not be started.", "stopped": False}
                return False
            self._attempt, self._counted_here, self._refused = None, True, False  # its rows replace any kept before
        return True

    def cancel(self) -> bool:
        """Signal the running child to die at once, reading no disk; False when nothing runs. The count ends when the
        child exits, which a call blocked on a hung disk delays until the system returns it; the saved count stays."""
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                return False
            self._cancel = True
            process = self._process
        self._signal(process)
        return True

    def stop(self) -> None:
        self._stopped.set()  # without the lock: Panic waits for no other holder of it
        self._signal(self._process)  # the run thread publishes its child, then rechecks Stop

    def live_children(self) -> list:
        """Exit census after Stop: an admitted count (its thread not started yet) or an unfinished spawn until its owner returns."""
        process, thread = self._process, self._thread
        if process is not None and process.poll() is None:
            return [process]
        return [thread] if thread is not None and (thread.is_alive() or thread.ident is None) else []

    @staticmethod
    def _signal(process) -> None:
        if process is not None:  # not published yet, or already reaped
            with contextlib.suppress(OSError):
                process.kill()  # its own process group: the signal reaches only our child

    def _run(self, data_root: pathlib.Path, repo_dir: pathlib.Path) -> None:
        from ouroboros.startup_historical_audit import read_job_lines, spawn_maintenance_job

        started = time.monotonic()
        final: Dict[str, Any] = {}
        exit_code: Optional[int] = None
        failure = ""
        started_at = (self._counting or {}).get("started_at") or utc_now_iso()  # set before this thread ran (``start``)
        saved = self.saved(data_root)
        after = saved["latest"]["started_at"] if saved else None  # the saved count this one follows
        held: List[Any] = [()]  # what ATTEMPT_FILE holds of this count: not known yet

        def keep(attempt: Optional[StorageAttempt]) -> None:
            """ATTEMPT on disk for the next server (``load_attempt``), or no file, whenever the file holds other rows: a
            refused write removes the older rows if the disk lets it (else a restart shows the last rows it took) and
            is tried again with each line and at the end; until one takes, the rows shown here say ``kept: false``."""
            try:
                if attempt is not None and attempt != held[0]:
                    atomic_write_json(data_root / ATTEMPT_FILE, {"_schema_version": SCHEMA_VERSION, **attempt,
                                                                 "after": after})
                elif attempt is None and held[0] is not None:
                    (data_root / ATTEMPT_FILE).unlink(missing_ok=True)
                held[0] = attempt
            except OSError:
                if not self._refused:  # logged once, not on every line refused again
                    log.warning("Storage: an unfinished count's sizes could not be kept on disk", exc_info=True)
                with contextlib.suppress(OSError):
                    (data_root / ATTEMPT_FILE).unlink(missing_ok=True)
                    held[0] = None
            with self._lock:
                self._refused = attempt is not None and attempt != held[0]

        keep(None)  # the last unfinished count's rows end as this one starts

        def on_line(raw: bytes) -> None:
            try:
                line = json.loads(raw)
            except ValueError:
                return
            if not isinstance(line, dict):
                return
            if line.get("event") == "progress":
                with self._lock:
                    if self._counting is None:
                        return
                    self._counting = {**self._counting, **{key: line[key] for key in StorageCounting.__annotations__
                                                           if key in line and key not in ("started_at", "kept")}}
                    attempt = _attempt(self._counting)  # type: ignore[arg-type]
                keep(attempt)  # on disk as the rows change: a server that stops or dies meanwhile leaves them
            elif "status" in line:
                final.update(line)

        try:
            if not self._stopped.is_set():  # admitted as Stop landed: spawn nothing after it
                process = spawn_maintenance_job(data_root, repo_dir, PURPOSE, args=("--started-at", started_at))
                self._process = process  # no lock: Stop and Cancel set their flag, then read this; the check below reads theirs
                if self._cancel or self._stopped.is_set():
                    self._signal(process)
                exit_code = read_job_lines(process, on_line, self._signal)
        except Exception as exc:
            failure = type(exc).__name__
            log.warning("Storage count could not run", exc_info=True)
        finally:
            with self._lock:
                self._process = None
        if final.get("status") == "finished":
            phase, error = "finished", None
        elif self._cancel or self._stopped.is_set():
            phase, error = "stopped", {"at": utc_now_iso(), "message": "Stopped before it finished.", "stopped": True}
        else:
            message = str(final.get("message") or "") if final.get("status") == "failed" else ""
            phase, error = "failed", {"at": utc_now_iso(), "stopped": False,
                                      "message": message or "The count ended without a result."}
        saved = self.saved(data_root)
        settled = final.get("status") == "finished" or bool(saved and saved["latest"]["started_at"] == started_at)
        with self._lock:  # its rows stay here whether or not the disk took them, until a count replaces them
            attempt = None if settled else _attempt(self._counting or {})  # type: ignore[arg-type]
            self._counting, self._error, self._attempt = None, error, attempt
        keep(attempt)  # once its places stand in the saved count, nothing of it stays beside them
        self._record(data_root, phase, exit_code, time.monotonic() - started, final, failure)

    @staticmethod
    def _record(data_root: pathlib.Path, phase: str, exit_code: Optional[int], seconds: float,
                final: Dict[str, Any], failure: str) -> None:
        from ouroboros.store import supervisor_row

        facts: Dict[str, Any] = {"phase": phase, "exit_code": exit_code, "duration_seconds": round(seconds, 2)}
        for key in ("bytes", "files", "unreadable", "io_priority"):
            if key in final:
                facts[key] = final[key]
        if failure:
            facts["exception_class"] = failure
        supervisor_row(data_root, "storage_count", facts)


def _retention_days() -> int:
    from ouroboros.retention import get_gc_retention_days

    return get_gc_retention_days()


count = StorageCounter()


# ---- the child half -------------------------------------------------------------------------

def utility_io(*, thread: bool = False) -> Optional[Callable[[], None]]:
    """macOS: the disk policy of this process, or with THREAD of the calling thread alone, becomes
    IOPOL_UTILITY and it never materializes dataless (cloud-evicted) files, so a mass read or rewrite
    never starves the Mac's foreground IO. Returns what puts back the two policies it replaced, None when
    nothing took; a no-op elsewhere. The count child keeps the process scope for its life; the
    ``record_compression`` job takes the thread scope around its own run and restores it after."""
    if sys.platform != "darwin":
        return None
    try:
        import ctypes

        # <sys/resource.h>: IOPOL_UTILITY is 4 (5 is IOPOL_STANDARD; a thread's 0 is "as its process").
        IOPOL_TYPE_DISK, IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES = 0, 3
        IOPOL_UTILITY, IOPOL_MATERIALIZE_DATALESS_FILES_OFF = 4, 1
        scope = 1 if thread else 0  # IOPOL_SCOPE_THREAD, IOPOL_SCOPE_PROCESS
        libc = ctypes.CDLL(None, use_errno=True)
        kinds = (IOPOL_TYPE_DISK, IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES)
        replaced = [(kind, libc.getiopolicy_np(kind, scope)) for kind in kinds]
        if libc.setiopolicy_np(IOPOL_TYPE_DISK, scope, IOPOL_UTILITY) != 0:
            return None
        libc.setiopolicy_np(IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES, scope, IOPOL_MATERIALIZE_DATALESS_FILES_OFF)
    except (OSError, AttributeError, ValueError):
        log.debug("Utility disk policy unchanged", exc_info=True)
        return None

    def restore() -> None:
        for kind, policy in replaced:
            if policy >= 0:
                libc.setiopolicy_np(kind, scope, policy)

    return restore


def _lower_io_priority() -> str:
    """Best-effort disk priority of this count child; the policy applied, ``unchanged`` when none
    took. Function-local platform calls under ``sys.platform`` guards (DEVELOPMENT 10)."""
    try:
        if sys.platform == "darwin":
            if utility_io() is not None:
                return "utility"
        elif sys.platform.startswith("linux"):
            import ctypes
            import platform

            number = {"x86_64": 251, "aarch64": 30}.get(platform.machine())
            if number is not None:
                libc = ctypes.CDLL(None, use_errno=True)
                # ioprio_set(IOPRIO_WHO_PROCESS, this process, IOPRIO_CLASS_BE << 13 | lowest level)
                if libc.syscall(number, 1, 0, (2 << 13) | 7) == 0:
                    return "best-effort-low"
        elif sys.platform == "win32":
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            if kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00100000):  # PROCESS_MODE_BACKGROUND_BEGIN
                return "background"
    except (OSError, AttributeError, ValueError):
        log.debug("Storage count disk priority unchanged", exc_info=True)
    return "unchanged"


def _emit(line: Dict[str, Any]) -> None:
    print(json.dumps(line, separators=(",", ":")), flush=True)


def _sized_path(line: str) -> Optional[str]:
    """One ``--size-paths`` request line: a JSON string (ASCII on the pipe, so the platform's
    stdin code page cannot garble a path); anything else is ignored."""
    try:
        path = json.loads(line) if line.strip() else None
    except ValueError:
        return None
    return path if isinstance(path, str) and path else None


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--custody-session", default="")
    parser.add_argument("--size-paths", action="store_true",
                        help="size only the directories named one per line on stdin; save nothing")
    parser.add_argument("--started-at", default="", help="the count's start as its owner admitted it")
    args = parser.parse_args(argv)
    root = pathlib.Path(args.data_root).resolve()
    os.environ["OUROBOROS_DATA_DIR"] = str(root)
    # Roots are bound before importing readers that capture config globals.
    from ouroboros.maintenance import _lower_priority
    from ouroboros.process_custody import adopt_session_id, start_parent_lifeline

    adopt_session_id(args.custody_session)
    start_parent_lifeline(label=PURPOSE)
    _lower_priority()
    io_priority = _lower_io_priority()
    try:
        if args.size_paths:
            paths = [path for path in map(_sized_path, sys.stdin) if path is not None]
            size_paths(paths, progress=lambda facts: _emit({"event": "progress", **facts}),
                       each=lambda row: _emit({"event": "size", **row}))
            _emit({"status": "finished", "io_priority": io_priority, "paths": len(paths)})
            return 0
        def keep(record: StorageCount) -> None:
            try:
                save_count(root, record)
            except OSError as exc:
                raise StorageUnavailable(f"The count could not be saved: {type(exc).__name__}.") from exc

        latest = measure(root, io_priority=io_priority, keep=keep, started_at=args.started_at or None,
                         progress=lambda facts: _emit({"event": "progress", **facts}))
        keep(latest)
        _emit({"status": "finished", "finished_at": latest["finished_at"], "bytes": latest["bytes"],
               "files": latest["files"], "unreadable": latest["unreadable"],
               "duration_seconds": latest["duration_seconds"], "io_priority": io_priority})
        return 0
    except StorageUnavailable as exc:
        _emit({"status": "failed", "message": str(exc)})
    except Exception as exc:
        log.warning("Storage count failed", exc_info=True)
        _emit({"status": "failed", "message": f"The count failed: {type(exc).__name__}."})
    return 1


__all__ = [
    "ATTEMPT_FILE",
    "ENGINE_DIR",
    "GLANCE_PHASE",
    "GROUPS",
    "MEASUREMENT_FILE",
    "PLACES",
    "StorageAttempt",
    "StorageCount",
    "StorageCounter",
    "StorageCounting",
    "StorageError",
    "StorageMeasured",
    "StoragePart",
    "StoragePlace",
    "StorageResponse",
    "StorageRest",
    "StorageUnavailable",
    "StorageVolume",
    "allocated_bytes",
    "count",
    "load_attempt",
    "load_saved",
    "measure",
    "place_roots",
    "save_count",
    "size_paths",
    "with_growth",
]


if __name__ == "__main__":
    sys.exit(main())
