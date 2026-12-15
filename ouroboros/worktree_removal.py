"""Exact Git worktree removal and checkout failure evidence, with retries on a changed root or process.

The registry keeps the first failure stamp and root identity. Only this process's
observed failures suppress another attempt: a deep lock release need not change
the root's stat, so a new process must try again. No timer or shared retry counter.
"""
from __future__ import annotations

import contextlib
import errno
import os
import posixpath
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


def _worktree_field(path: Path, *, work: bool = False) -> str:
    """A Git metadata file's text; ``work``: a work-domain file, read only through its confined reader."""
    if work:
        from ouroboros import work_domain

        try:
            raw = work_domain.read_bytes(path, limit=4097, strict=True)
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EINVAL, errno.EISDIR):
                raise ValueError("not a regular Git metadata file") from exc
            raise
    else:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("not a regular Git metadata file")
        with path.open("rb") as stream:
            raw = stream.read(4097)
    if len(raw) > 4096 or b"\0" in raw:
        raise ValueError("invalid Git metadata field")
    return os.fsdecode(raw.removesuffix(b"\n"))


def worktree_gitdir(path: Path, *, work: bool = False) -> Path:
    prefix, _, name = _worktree_field(path / ".git", work=work).partition(" ")
    if prefix != "gitdir:" or not name:
        raise ValueError("invalid worktree gitfile")
    return path / name


def worktree_admin_path(worktree: Path, *, work: bool = False) -> Path:
    """Compare a forward pointer by its registry's address without ever following its final admin entry."""
    from ouroboros import work_domain

    admin = worktree_gitdir(worktree, work=work)
    spelling = work_domain.work_spelling(admin.parent)
    if not admin.name or admin.name == ".." or bool(spelling) != work:
        raise ValueError(f"Git worktree admin directory is outside its registry: {worktree}")
    return (Path(spelling) if work else admin.parent.resolve(strict=False)) / admin.name


def directory_identity(path: Path) -> list:
    """Name a directory and its filesystem identity, not a possibly retired referring checkout. A work-domain one
    keeps its spelling and is measured through the confined descent: the service never resolves it."""
    from ouroboros import work_domain

    if spelling := work_domain.work_spelling(path):
        resolved, info = spelling, work_domain.lstat(spelling)
    else:
        resolved = path.resolve(strict=True)
        info = resolved.stat()
    if not stat.S_ISDIR(info.st_mode) or not info.st_ino:
        raise ValueError(f"directory identity unavailable: {resolved}")
    return [str(resolved), info.st_dev, info.st_ino]


def _registry_entries(registry: Path, work: bool) -> List[Tuple[Path, str]]:
    """A ``worktrees`` folder's ``(entry, kind)``, a link named and never followed; none while it does not exist."""
    from ouroboros import work_domain

    try:
        if work:
            return [(registry / name, kind) for name, kind in work_domain.entries(registry)]
        found = []
        for entry in sorted(registry.iterdir()):
            with contextlib.suppress(FileNotFoundError):  # gone meanwhile
                mode = entry.lstat().st_mode
                found.append((entry, "link" if stat.S_ISLNK(mode) else "dir" if stat.S_ISDIR(mode) else "file"))
        return found
    except FileNotFoundError:
        return []


def worktree_registration_identity(common: Path, worktree: Path) -> list:
    """Bind a signed-off preparation to its exact admin entry, even before Git writes the forward link or after Git
    removed the entry a stale one names. An entry Git itself never lists (a file such as ``.DS_Store``, a folder
    without a readable ``gitdir``) is skipped; a link there, or a ``gitdir`` that is a link, a special file or too long
    to read, is evidence this cannot read and raises. A work-domain repository is read through the confined descent
    and compared by spelling, which needs the container to spell both as the service does (else it raises)."""
    from ouroboros import work_domain

    work = bool(work_domain.work_spelling(common))
    if work != work_domain.is_work(worktree) or (
            work and not (work_domain.identity(common) and work_domain.identity(worktree))):
        raise ValueError(f"Git in the work domain names this registration at another address: {worktree}")

    def spelled(path: Path) -> Path:  # as the repository's own domain names it: the service never resolves a work path
        return Path(posixpath.normpath(os.fspath(path))) if work else path.resolve(strict=False)

    def backlink(admin: Path) -> Optional[Path]:  # None: no gitdir Git can read, so Git lists this entry nowhere
        link = admin / "gitdir"
        if admin.parent != registry or (work != work_domain.is_work(link)) or (work and not work_domain.identity(link)):
            raise ValueError(f"Git worktree admin directory is outside its registry: {worktree}")
        try:
            if not stat.S_ISDIR(work_domain.lstat(admin).st_mode):
                raise ValueError(f"Git worktree entry {admin.name} is not a directory: {worktree}")
            if stat.S_ISDIR(work_domain.lstat(link).st_mode):
                return None
        except FileNotFoundError:
            return None
        return spelled(admin / _worktree_field(link, work=work))

    registry = spelled(common / "worktrees")
    if work != work_domain.is_work(registry) or (work and not work_domain.identity(registry)):
        raise ValueError(f"Git worktree registry is outside its domain: {worktree}")
    spelling = work_domain.work_spelling(worktree)
    expected = Path(posixpath.join(spelling, ".git")) if spelling else worktree.resolve(strict=False) / ".git"
    try:
        admin = worktree_admin_path(worktree, work=work)
        target = backlink(admin)
    except FileNotFoundError:  # no forward link yet
        admin, target = None, None
    if target is None:
        matches = []
        for entry, kind in _registry_entries(registry, work):
            if kind == "link":
                raise ValueError(f"Git worktree entry {entry.name} is a link this cannot read: {worktree}")
            if kind == "dir" and backlink(entry) == expected:
                matches.append(entry)
        if not matches:
            return []
        if len(matches) != 1:
            raise ValueError(f"ambiguous Git worktree registration: {worktree}")
        admin, target = matches[0], expected
    if target != expected:
        raise ValueError(f"Git worktree links do not agree: {worktree}")
    return directory_identity(admin)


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


def listed_worktree(repo: Path, worktree: Path, *, git=None, literal: bool = False) -> Tuple[str, str, str | None]:
    """Read (state, Git's path spelling, lock reason); None means locked without a reason. Only a rejected ``-z`` falls
    back. ``literal``: Git ran in the work domain, so its paths match only as spelled and an old porcelain is unknown;
    this host's metadata never answers for them."""
    run = git or _repo_git(repo)
    want = os.fspath(worktree)
    real = want if literal else os.path.normcase(os.path.realpath(want))
    leaves = {os.path.basename(want.rstrip("/\\")).lower(), os.path.basename(real).lower()}

    def matches(path):
        if not literal and os.path.basename(path.rstrip("/\\")).lower() in leaves:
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
        if (not literal and rc == 129 and not out and err.split("\n", 1)[0].rstrip("\r") == "error: unknown switch `z'"
                and (registry := repo_worktrees_registry(repo, git=run))):
            return _legacy_worktree(registry, Path(worktree), matches)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        pass
    return "unknown", "", ""


def remove_worktree_registration(repo: Path, worktree: Path, *, git=None, override_initializing: bool = False,
                                 timeout: float = 30, literal: bool = False) -> str:
    """Remove one registration; double-force an exact ``initializing`` lock only with proven ownership and writer exit.
    ``literal`` reads Git's list as ``listed_worktree`` does for a work-domain repository."""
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
        state, path, reason = listed_worktree(repo, worktree, git=run, literal=literal)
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
