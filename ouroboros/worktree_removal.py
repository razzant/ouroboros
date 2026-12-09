"""Failure evidence for checkout removal, with retries per process or changed directory.

The registry keeps the first failure stamp and root identity. Only this process's
observed failures suppress another attempt: a deep lock release need not change
the root's stat, so a new process must try again. No timer or shared retry counter.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros.utils import utc_now_iso

_failed_here: Dict[str, tuple] = {}


def _identity(row: Dict[str, Any]) -> Optional[List[int]]:
    try:
        seen = Path(row.get("path") or "").lstat()
    except FileNotFoundError:
        return []
    except OSError:
        return None
    return [seen.st_dev, seen.st_ino, seen.st_mtime_ns, seen.st_ctime_ns]


def unchanged(row: Dict[str, Any]) -> bool:
    if "removal_failed_identity" not in row:
        return False
    identity = _identity(row)
    return row["removal_failed_identity"] == identity and _failed_here.get(str(row.get("path") or "")) == (
        os.getpid(), identity)  # a fork must retry too, even if it inherited the map


def record_failure(row: Dict[str, Any]) -> Dict[str, Any]:
    """Remember an actual failed attempt; return its durable evidence for the registry owner."""
    identity = _identity(row)
    _failed_here[str(row.get("path") or "")] = (os.getpid(), identity)
    return {**row, "removal_failed": row.get("removal_failed") or utc_now_iso(),
            "removal_failed_identity": identity}


def retired(row: Dict[str, Any], data_root: Any) -> None:
    """A retired checkout no longer needs process-local retry evidence, and the bytecode its sources left under the
    data root's prefix is owed to retirement now (``maintenance_retirement``)."""
    from ouroboros.maintenance_retirement import artifact_changed

    _failed_here.pop(str(row.get("path") or ""), None)
    artifact_changed(data_root, immediate=True)


def is_initializing_worktree_lock(worktree: Path, stderr: str = "") -> bool:
    """True only when a worktree's Git lock reason is strictly ``initializing``."""
    git_entry = Path(worktree) / ".git"
    try:
        if git_entry.is_file() and not git_entry.is_symlink():
            first = git_entry.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
            if first.lower().startswith("gitdir:"):
                raw = first.split(":", 1)[1].strip()
                gd = Path(raw)
                gd = gd if gd.is_absolute() else (Path(worktree) / gd)
                locked = gd / "locked"
                if locked.is_file() and not locked.is_symlink():
                    return locked.read_text(encoding="utf-8", errors="replace").strip().lower() == "initializing"
    except (OSError, IndexError):
        pass
    return any(line.strip().lower() == "lock reason: initializing" for line in (stderr or "").splitlines())


def remove_worktree(worktree: Path, *, cwd: Any = None, git: Optional[Callable[..., Tuple]] = None,
                    timeout: float = 30) -> Tuple[int, str]:
    """``git worktree remove --force <worktree>`` through ``git`` (the caller's Git: ``git(*args)`` answers
    ``(code, ..., error text)``), else plain ``git`` in ``cwd`` bounded at ``timeout`` seconds. A worktree Git refuses
    to remove because its lock still reads ``initializing`` (an interrupted ``git worktree add``) is removed with
    ``--force --force``, after one ``git worktree unlock`` when that still fails. Returns the last attempt's code and
    error text."""
    def run(*args: str) -> Tuple[int, str]:
        if git is not None:
            code, *_, error = git(*args)
            return code, error
        done = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
        return done.returncode, done.stderr

    code, error = run("worktree", "remove", "--force", str(worktree))
    if code and is_initializing_worktree_lock(worktree, error):
        code, error = run("worktree", "remove", "--force", "--force", str(worktree))
        if code:
            run("worktree", "unlock", str(worktree))
            code, error = run("worktree", "remove", "--force", "--force", str(worktree))
    return code, error
