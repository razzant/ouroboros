"""Passive reads of the private-copy records, for what must write nothing (the Free preview, the keep's
inventory, a registration question, whether a folder physically is a copy): no event row, no rename.
What a record is stays the owner's (``subagent_worktrees._parse_record``); a retirer keeps the writing
owner's ``_records``, which also reports. The legacy whole-file registry is the startup import's alone
(``import_legacy_registry``): this reader never parses it and only says that one still awaits that
import (``import_pending``)."""

from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Literal, Optional, Tuple

from ouroboros import subagent_worktrees as sw


@dataclass(frozen=True)
class RecordsRead:
    rows: Tuple[Dict[str, Any], ...] = ()
    unreadable: FrozenSet[str] = frozenset()  # record file names that exist and could not be read
    unlistable: bool = False  # the records folder could not be listed: any folder may have a record
    import_pending: bool = False  # the legacy registry awaits the startup import: it may name a folder no record does


def read_records(data_dir: Optional[Any] = None, *, checkpoint: Any = None) -> RecordsRead:
    """Every copy record as it stands, the unreadable ones named, without one write."""
    directory, pending = sw._records_dir(data_dir), sw._legacy_registry_path(data_dir).is_file()
    try:
        names = os.listdir(directory)
    except FileNotFoundError:
        names = []
    except OSError:
        return RecordsRead(unlistable=True, import_pending=pending)
    rows, unreadable = [], set()
    for name in sorted(names):
        if checkpoint is not None:
            checkpoint()
        if name.endswith(".json") and not name.startswith("."):
            try:
                row = sw._parse_record(directory / name)
            except (OSError, ValueError):
                unreadable.add(name)
                continue
            if row is not None:
                rows.append(row)
    return RecordsRead(tuple(rows), frozenset(unreadable), False, pending)


def records_naming(folders: Iterable[Any], data_dir: Optional[Any] = None, *,
                   matches: Optional[Callable[[Any, str], bool]] = None) -> RecordsRead:
    """The current records whose copy IS one of ``folders``, whatever spelling either was written in (case,
    Unicode form, an earlier root's alias). One listing; a file is read only when its stem is a folder's own
    name (``sw._safe_name``, case-folded: a filter, never identity), and its row stays only when
    physical identity proves that folder is the copy. Local readers use ``samefile``; mapped Project callers
    supply held identities. ``unreadable`` names the files the filter let through
    whose record or copy could not be read: their copy is unknown and tied to no folder."""
    directory, pending = sw._records_dir(data_dir), sw._legacy_registry_path(data_dir).is_file()
    by_stem: Dict[str, List[str]] = {}
    for folder in map(str, folders):
        if Path(folder).name:
            by_stem.setdefault(sw._safe_name(Path(folder).name).casefold(), []).append(folder)
    try:
        names = os.listdir(directory)
    except FileNotFoundError:
        names = []
    except OSError:
        return RecordsRead(unlistable=True, import_pending=pending)
    rows, unreadable = [], set()
    same = matches or _same
    for name in sorted(name for name in names if _stem(name) in by_stem):
        try:
            row = sw._parse_record(directory / name)
            if row is not None and any(same(row["path"], folder) for folder in by_stem[_stem(name)]):
                rows.append(row)
        except (OSError, ValueError):
            unreadable.add(name)
    return RecordsRead(tuple(rows), frozenset(unreadable), False, pending)


def _stem(name: str) -> str:
    """A record file's case-folded folder-name stem (``<stem>-<sha12>.json``), else ""."""
    stem, dash, digest = name[:-5].rpartition("-")
    return stem.casefold() if name.endswith(".json") and not name.startswith(".") and dash and len(digest) == 12 else ""


def _same(copy: Any, folder: str) -> bool:
    """Whether the recorded ``copy`` is ``folder`` on disk; a path that names nothing is not it, other errors raise."""
    try:
        return os.path.samefile(str(copy), folder)
    except (FileNotFoundError, NotADirectoryError):
        return False


def mapped_project_match(folder: Path, observed: Optional[os.stat_result]) -> Callable[[Any, str], bool]:
    """Compare one Project's directory and its ancestors to recorded paths without following work links."""
    from ouroboros import work_domain
    from ouroboros.confined_files import confined_directory

    @lru_cache(maxsize=None)  # private to this lookup
    def identity(path: Path) -> Optional[tuple[int, int]]:
        if ".." not in path.parts:  # do not erase an untraversable component before an ascent
            path = Path(work_domain.work_spelling(path) or path)
        try:
            path = work_domain.project_path(path)
        except work_domain.WorkDomainRefused:
            # A copy can have an older spelling outside today's policy; only a no-follow walk can prove it.
            pass
        try:
            if observed is not None and path == folder:
                info = observed
            else:
                with confined_directory(path.anchor, path.parts[1:], search_only=True) as held:
                    info = os.fstat(held.handle)
        except (FileNotFoundError, NotADirectoryError):
            return None
        return (info.st_dev, info.st_ino) if info.st_ino else None

    def matches(copy: Any, candidate: str) -> bool:
        selected = identity(Path(candidate))
        return selected is not None and selected == identity(Path(str(copy)).absolute())

    return matches


def _copy_owner(name: str) -> str:
    """The owner task a copies-root folder name carries (``dlg_<task>_<snapshot>``, ``body_<task>``, a task id)."""
    for prefix in ("dlg_", "dlgp_"):
        if name.startswith(prefix):
            return name[len(prefix):].rsplit("_", 1)[0]
    return name[len("body_"):] if name.startswith("body_") else name


_COPY_NAME = re.compile(r"dlgp?_.+_[0-9a-f]{16}|body_[0-9a-f]{16}")  # a prefix and an id minted here: no one else's name
_ID_NAME = re.compile(r"[0-9a-f]{8}(?:[0-9a-f]{8})?")  # a minted task id; a dated folder (20240115, 1feb2024) reads the same


def _marked(path: Path) -> bool:
    """Whether a maker left its mark there: a plain file, no link followed."""
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def made_here(entry: Path, data_dir: Any) -> Optional[Tuple[int, int]]:
    """The identity of a folder of the copies' root that Ouroboros made, else ``None``. The owner may point that root at
    a folder with work of their own, so a missing record does not say whose a folder is; a sign has to. A test run and an
    environment carry their maker's mark; a copy, or its environment, lies in the copies folder, has a record (an
    unreadable one too) or a name only copies bear. A bare task id needs more: for a helper's copy that task's stored
    result naming this very copy, for a body copy (``body_<id>``) that task being known here, for either the branch it
    was made on. A removal asks again and compares: the folder it was shown, not another one under its name."""
    from ouroboros.body_candidate import BRANCH_PREFIX
    from ouroboros.task_results import load_task_results
    from ouroboros.test_environment import SCRATCH_MARKER
    from ouroboros.test_evidence import EVIDENCE_RUN_MARKER
    from ouroboros.unindexed import COPIES
    from ouroboros.worktree_removal import _worktree_field, worktree_admin_path

    name = entry.name.removesuffix(".env")
    task = name.removeprefix("body_")
    try:
        info = entry.lstat()
        if entry.name.startswith(".") or not stat.S_ISDIR(info.st_mode):
            return None
        seen = info.st_dev, info.st_ino
        if entry.parent.name == ".test-evidence":
            return seen if _marked(entry / EVIDENCE_RUN_MARKER) else None
        if (entry.parent.name == COPIES or _COPY_NAME.fullmatch(name) or name != entry.name and _marked(entry / SCRATCH_MARKER)
                or os.path.lexists(sw._record_file(entry, data_dir, canonical=True))):
            return seen
        if not _ID_NAME.fullmatch(task):
            return None
        row = load_task_results(data_dir, [task]).get(task)
        made = (row or {}).get("task_constraint")
        if row is not None and (name != task or isinstance(made, dict) and made.get("surface") == "self_worktree"
                                and Path(str(made.get("write_root"))) == entry.with_name(name)):
            return seen
        branch = _worktree_field(worktree_admin_path(entry) / "HEAD")
        made_on = f"ref: refs/heads/{sw._BRANCH_PREFIX if name == task else BRANCH_PREFIX}{task}"
        return seen if branch == made_on or name != task and branch.startswith(made_on + "-") else None  # a body's: -2, -3
    except (OSError, ValueError):
        return None


def record_at(path: Any, data_dir: Optional[Any] = None, *, canonical: bool = False) -> Optional[Dict[str, Any]]:
    """The record of the copy at ``path`` as it stands: its own file, else ``None``. An unreadable own file
    raises ``ValueError`` or ``OSError``. A caller supplying held, canonical spelling can avoid reopening it."""
    return sw._parse_record(sw._record_file(path, data_dir, canonical=canonical))


def checkout_registration(path: Any, data_dir: Optional[Any] = None, *, canonical: bool = False
                          ) -> Literal["registered", "absent", "unknown"]:
    """Whether the copy at ``path`` has a record, by its own record file: ``unknown`` when that file
    exists but cannot be read, never ``absent``."""
    if not str(path or "").strip():
        return "absent"
    try:
        return "registered" if record_at(path, data_dir, canonical=canonical) is not None else "absent"
    except (OSError, ValueError):
        return "unknown"
