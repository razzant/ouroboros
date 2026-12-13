"""Exact Git worktree removal and checkout failure evidence, with retries on a changed root or process.

The registry keeps the first failure stamp and root identity. Only this process's
observed failures suppress another attempt: a deep lock release need not change
the root's stat, so a new process must try again. No timer or shared retry counter.
"""
from __future__ import annotations

import contextlib
import os
import stat
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def _worktree_field(path: Path) -> str:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("not a regular Git metadata file")
    with path.open("rb") as stream:
        raw = stream.read(4097)
    if len(raw) > 4096 or b"\0" in raw:
        raise ValueError("invalid Git metadata field")
    return os.fsdecode(raw.removesuffix(b"\n"))


def worktree_gitdir(path: Path) -> Path:
    prefix, _, name = _worktree_field(path / ".git").partition(" ")
    if prefix != "gitdir:" or not name:
        raise ValueError("invalid worktree gitfile")
    return path / name


def _repo_git(repo: Path):
    from ouroboros.git_observation import host_git_env

    def run(args: List[str], timeout: Optional[float] = 30) -> Tuple[int, str, str]:
        res = subprocess.run(["git", *args], cwd=str(repo), env=host_git_env(), capture_output=True, timeout=timeout)
        return res.returncode, os.fsdecode(res.stdout), os.fsdecode(res.stderr)
    return run


def _entry_mode(path: Path) -> Optional[int]:
    with contextlib.suppress(FileNotFoundError):
        return path.lstat().st_mode
    return None


def _legacy_worktree(registry: Path, worktree: Path, matches) -> Tuple[str, str, str | None]:
    # Old porcelain cannot frame arbitrary path bytes and may omit locks entirely.
    registry_mode = _entry_mode(registry)
    if registry_mode is not None and not stat.S_ISDIR(registry_mode):
        return "unknown", "", ""
    found = None
    for admin in registry.iterdir() if registry_mode is not None else ():
        if not stat.S_ISDIR(admin.lstat().st_mode):
            return "unknown", "", ""
        link = Path(_worktree_field(admin / "gitdir"))
        if not link.is_absolute() or link.name != ".git":
            return "unknown", "", ""
        if matches(str(link.parent)):
            if found:
                return "unknown", "", ""
            found = admin, link.parent
    if not found:
        return ("not listed" if _entry_mode(worktree / ".git") is None else "unknown"), "", ""
    admin, path = found
    # A vanished folder has only Git's backlink. A present folder must point back to the same admin entry.
    mode = _entry_mode(path)
    if mode is not None and (not stat.S_ISDIR(mode) or worktree_gitdir(path).resolve(strict=True) != admin.resolve()):
        return "unknown", "", ""
    lock = admin / "locked"
    return "registered", str(path), (_worktree_field(lock) or None) if _entry_mode(lock) is not None else ""


def listed_worktree(repo: Path, worktree: Path, *, git=None) -> Tuple[str, str, str | None]:
    """Read (state, Git's path spelling, lock reason); None means locked without a reason. Only a rejected ``-z`` falls back."""
    run = git or _repo_git(repo)
    want = os.fspath(worktree)
    real = os.path.normcase(os.path.realpath(want))
    leaves = {os.path.basename(want.rstrip("/\\")).lower(), os.path.basename(real).lower()}

    def matches(path):
        if os.path.basename(path.rstrip("/\\")).lower() in leaves:
            with contextlib.suppress(OSError):
                return os.path.normcase(os.path.realpath(path)) == real or os.path.samefile(path, want)
        return path == want

    try:
        rc, out, err = run(["worktree", "list", "--porcelain", "-z"], 30)
        if rc == 0 and out.endswith("\0\0"):
            for row in out[:-2].split("\0\0"):
                first, *fields = row.split("\0")
                if not first.startswith("worktree "):
                    return "unknown", "", ""
                if matches(path := first[len("worktree "):]):
                    reason = next((field.partition(" ")[2] or None for field in fields
                                   if field == "locked" or field.startswith("locked ")), "")
                    return "registered", path, reason
            return "not listed", "", ""
        if (rc == 129 and not out and err.split("\n", 1)[0].rstrip("\r") == "error: unknown switch `z'"
                and (registry := repo_worktrees_registry(repo, git=run))):
            return _legacy_worktree(registry, Path(worktree), matches)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        pass
    return "unknown", "", ""


def remove_worktree_registration(repo: Path, worktree: Path, *, git=None,
                                 override_initializing: bool = False, timeout: float = 30) -> str:
    """Remove one registration; double-force an exact ``initializing`` lock only with proven ownership and writer exit."""
    run = git or _repo_git(repo)

    def attempt(target: str, *, extra_force: bool = False) -> str:
        force = ["--force", "--force"] if extra_force else ["--force"]
        rc, _out, err = run(["worktree", "remove", *force, target], timeout)
        if rc < 0:
            raise subprocess.SubprocessError((err or "").strip() or f"git worktree remove ended by signal {-rc}")
        return "" if rc == 0 else ((err or "").strip() or "git worktree remove failed")

    want = os.fspath(worktree)
    try:
        if not (why := attempt(want)):
            return ""
        state, path, reason = listed_worktree(repo, worktree, git=run)
        if state != "registered":
            return "" if state == "not listed" else "Git could not list its worktrees"
        if override_initializing and reason == "initializing":
            return attempt(path, extra_force=True)
        return attempt(path) if path != want else why
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return f"{type(exc).__name__}: {exc}"


def repo_worktrees_registry(repo: Path, *, git=None) -> Optional[Path]:
    with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
        rc, raw, _err = (git or _repo_git(repo))(["rev-parse", "--git-path", "worktrees"], 15)
        path = Path(raw.removesuffix("\r\n").removesuffix("\n"))
        if rc == 0 and path.name == "worktrees":
            return (Path(repo) / path.parent).resolve(strict=True) / path.name
    return None
