"""A new checkout starts as a clone of a ready one (macOS), so nobody waits for thousands of small writes.

Git writes a checkout file by file: on a busy Mac a repository of eight thousand files took every helper and every
reviewer minutes. ``clonefile(2)`` copies a whole folder in one call and shares its blocks. So the host keeps one ready
copy of a repository beside the helpers' copies (``copies.noindex/.ready/<id>/``), has Git bring it to the tree a new
checkout wants, which writes only what differs, and clones its top entries into that checkout.

It is a head start, never a proof: the checkout's own Git then reads every cloned file back, by content, and removes
what is not the tree's; the caller's command follows as always and writes whatever that reading did not confirm, or
everything where no ready copy could be used. Times are the ready copy's, and an access list the copies' folder passes
on reaches the top entries alone. No agent is told of the folder, and Git does not know it as a worktree.

Nothing can interrupt the clone of one folder: 17 to 23 s were seen for one, three clones at once on a busy disk. The
helper lane makes it inside the server, which cannot exit before it returns.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import re
import subprocess
import time
import unicodedata
import uuid
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Sequence, Tuple

from ouroboros import work_domain
from ouroboros.artifact_storage import _clonefile
from ouroboros.force_remove import force_rmtree
from ouroboros.platform_layer import IS_MACOS, file_lock_exclusive_nb, file_lock_shared, file_unlock
from ouroboros.unindexed import COPIES
from ouroboros.utils import atomic_write_json, read_json_strict

log = logging.getLogger(__name__)

READY = ".ready"  # under ``copies.noindex``, whose readers skip dot names
# A ready copy's folder: the lock, the record of its one good folder, and ``<nonce>/`` with ``files/`` and ``index``.
_LOCK, _CURRENT = "lock", "current"
_POLL_SEC = 0.2
_clone = partial(_clonefile, flags=1)  # CLONE_NOFOLLOW, <sys/clonefile.h>: a link is cloned as itself; False where refused
# Our additional commands run none of the repository's hooks, and the ready copy's index stays one plain file.
_PLAIN = [word for setting in ("hooksPath=", "fsmonitor=false", "splitIndex=false", "untrackedCache=false")
          for word in ("-c", f"core.{setting}")]
_SHAPING = ("autocrlf", "eol", "symlinks", "ignorecase", "precomposeunicode")  # what changes the written files
# Set at all, these leave the writing to Git: a file it lacks is fetched, and whoever waits for our lock would wait for
# the remote too; or the attributes come from a tree of their own.
_BARS = r"extensions\.partialclone|remote\..*\.promisor|attr\.tree"
_SETTINGS = rf"^(core\.({'|'.join(_SHAPING)}|filemode|sparsecheckout)|filter\..*|{_BARS})$"
Stop = Optional[Callable[[], Any]]  # the caller's stop reader; True ends the work


def start_from_ready(checkout: Any, git: Optional[Callable[..., subprocess.CompletedProcess]] = None,
                     env: Optional[Dict[str, str]] = None, *, tree: str = "HEAD", stop: Stop = None) -> bool:
    """Fill ``checkout``, a new linked worktree that holds nothing but its ``.git``, with the files of ``tree`` and an
    index Git reads as clean. False: nothing of this is in it, and the caller's command does everything.

    ``git(args, env=, timeout=, stop=)`` is the caller's own Git in ``checkout``: so one configuration names the ready
    copy, writes it and reads it back. Without it ``checkout`` is a helper's: its Git is theirs, and the ready copy lies
    under the root it was made in. A trouble of its own is logged, never raised. What does go up is a Stop that ``stop``
    heard, and a Git at work in the checkout whose end nobody saw, because no second writer may start beside it."""
    from ouroboros.launch_roots import BASIS_ENV
    from ouroboros.subagent_worktrees import _git_env, _host_env, _resolve_root
    from ouroboros.tools.shell_process import CommandStopped

    checkout = Path(checkout)
    if (not IS_MACOS or BASIS_ENV not in os.environ  # no server stands behind a review script: nobody would retire it
            or work_domain.is_work(checkout) or os.listdir(checkout) != [".git"]):
        return False
    copies = None
    if git is None:
        copies = checkout.parent if checkout.parent.name == COPIES else checkout.parent / COPIES
        git, env = (lambda args, *, env, **_: _git_env(checkout, *args, env=env, check=False)), _host_env()

    # Named, and not left to the repository: its ``core.worktree`` can lead a linked checkout's Git to another folder.
    here = [*_PLAIN, f"--work-tree={checkout}"]

    def ask(*args: str, ok: Sequence[int] = (0,), within: Dict[str, str] = env) -> bytes:
        ended = git([*here, *args], env=within, timeout=None, stop=stop)
        if ended.returncode not in ok:
            raise OSError(f"git {args[0]} exited {ended.returncode}: {(ended.stderr or b'').decode('utf-8', 'replace').strip()}")
        return ended.stdout or b""

    def write(folder: Path) -> None:
        from ouroboros.review_copy_write import _parallel

        ask(f"--work-tree={folder / 'files'}", "read-tree", "--reset", "-u", "--no-recurse-submodules", "--no-sparse-checkout",
            wanted, within={**_parallel(git, env, stop)[0], "GIT_INDEX_FILE": str(folder / "index")})

    index = None
    try:
        if (found := _ready_home(checkout, ask, tree, copies or _resolve_root() / COPIES)) is None:
            return False
        home, wanted, common, index = found
        for writes_left in (2, 1, 0):  # between our write and our clone a neighbour can bring it to another tree
            if _clone_into(checkout, home, wanted, stop):
                break
            if not writes_left:
                return False
            _bring(home, wanted, common, write, stop)
        ask("read-tree", wanted)
        ask("update-index", "-q", "--refresh")
        # Names as the disk spells them, or Git takes some of the tree's own for others and removes them.
        ask("-c", "core.precomposeunicode=false", "-c", "core.ignorecase=false", "clean", "-ffdxq")
        return True
    except CommandStopped:
        raise
    except Exception as exc:
        if os.listdir(checkout) != [".git"]:
            if isinstance(exc, subprocess.SubprocessError) and getattr(exc, "tree_ended", None) is not True:
                raise
            _empty(checkout, index)
        log.warning("%s starts without a ready copy", checkout, exc_info=True)
        return False


def _ready_home(checkout: Path, ask: Callable[..., bytes], tree: str, copies: Path) -> Optional[Tuple[Path, str, str, Path]]:
    """The ready copy ``checkout`` can start from: its folder, the tree's own id, the repository's common Git folder and
    the checkout's index file. None where Git has to write the files itself: no folder to gain by, a submodule's folder
    (it stays empty, which nothing here would check), a sparse checkout or a partial clone, modes Git is told not to
    trust, two names that a volume can take for one (which file stands there is up to the order of writing), a file that
    a configured filter program writes (it can put the folder's own path into it), or a volume that makes no clones.

    All that shapes the written files names the folder: Git rewrites only files whose content changed in the
    repository, so one folder for two line-ending rules would keep the old form of all the others, unseen."""
    try:  # a file each, or none where it is switched off (1)
        attributes = [path for name in ("GIT_ATTR_GLOBAL", "GIT_ATTR_SYSTEM")
                      for path in os.fsdecode(ask("var", name, ok=(0, 1))).split("\n")[:-1]]
    except OSError:  # a Git before 2.42 does not say which attribute files it reads
        return None
    rows = [row.partition(b"\t") for row in ask("ls-tree", "-r", "-z", tree).split(b"\0") if row]
    if (not any(b"/" in path for _, _, path in rows) or any(entry.startswith(b"160000 ") for entry, _, _ in rows)
            or len({unicodedata.normalize("NFC", os.fsdecode(path)).casefold() for _, _, path in rows}) < len(rows)):
        return None
    settings = dict(row.partition(b"\n")[::2] for row in ask(
        "config", "-z", "--get-regexp", _SETTINGS, ok=(0, 1)).split(b"\0") if row)
    if (settings.get(b"core.sparsecheckout", b"no").lower() not in (b"false", b"no", b"off", b"0")
            or settings.get(b"core.filemode", b"yes").lower() not in (b"true", b"yes", b"on", b"1")
            or any(re.fullmatch(_BARS.encode(), name) for name in settings)):
        return None
    drivers = {os.fsdecode(name[len(b"filter."):].rpartition(b".")[0]) for name in settings if name.startswith(b"filter.")}
    if drivers and ask(f"--attr-source={tree}", "ls-files", "-z", f"--with-tree={tree}", "--",
                       *(f":(attr:filter={name})" for name in sorted(drivers))):
        return None
    common, index, own_attributes, form, wanted, _ = os.fsdecode(ask(
        "rev-parse", "--path-format=absolute", "--git-common-dir", "--git-path", "index", "--git-path", "info/attributes",
        "--show-object-format", f"{tree}^{{tree}}")).split("\n")
    if os.path.lexists(index) or os.path.lexists(index + ".lock"):  # another Git has been here, or still is
        return None
    shape = (os.path.realpath(common), form, checkout.stat().st_mode, [settings.get(b"core." + name.encode()) for name in _SHAPING],
             [(entry, path) for entry, _, path in rows if path.rpartition(b"/")[2] == b".gitattributes"],
             [(checkout / path).read_bytes() if (checkout / path).exists() else b"" for path in (own_attributes, *attributes)])
    home = copies / READY / hashlib.sha256(ascii(shape).encode()).hexdigest()[:20]
    home.mkdir(parents=True, exist_ok=True)
    probe = home / f"probe-{uuid.uuid4().hex[:12]}"
    if not _clone(checkout / ".git", probe):  # another volume, or one without clones: known before anything is written
        return None
    probe.unlink()
    return home, wanted, common, Path(index)


def _clone_into(checkout: Path, home: Path, tree: str, stop: Stop) -> bool:
    """Clone the ready copy into ``checkout``; False while it holds another tree or an unfinished write."""
    with _locked(home, shared=True, stop=stop):
        now = _record(home)
        if now.get("tree") != tree:
            return False
        for entry in sorted((home / now["folder"] / "files").iterdir()):
            _hear(stop)
            if not _clone(entry, checkout / entry.name):
                raise OSError(f"{entry.name} could not be cloned")
        os.utime(home / _LOCK)  # its last use, by which it is retired
        return True


def _bring(home: Path, tree: str, common: str, write: Callable[[Path], None], stop: Stop) -> None:
    """Have ``write`` bring the ready copy to ``tree``, with nobody reading. A folder whose last write did not finish is
    never gone on with (its Git can have outlived us, and its index is locked): a new one is begun."""
    given_up = None
    try:
        with _locked(home, shared=False, stop=stop):
            now = _record(home)
            if now.get("tree") == tree:
                return
            folder = home / (now["folder"] if now.get("tree") else uuid.uuid4().hex[:12])
            (folder / "files").mkdir(parents=True, exist_ok=True)
            begun = {"folder": folder.name, "common": common}
            atomic_write_json(home / _CURRENT, begun)
            given_up = folder
            write(folder)
            atomic_write_json(home / _CURRENT, {**begun, "tree": tree})
    except OSError:  # Git ended and said no: nobody goes on with this folder, and a full disk needs its room now
        if given_up is not None:
            force_rmtree(given_up)
        raise


def _record(home: Path) -> Dict[str, Any]:
    """What ``current`` says. Absent, damaged and naming a folder that is gone alike, it names no finished one, and the
    next writer begins one."""
    try:
        now = read_json_strict(home / _CURRENT) or {}
        return now if (home / now["folder"] / "files").is_dir() else {}
    except (OSError, KeyError):
        return {}


@contextlib.contextmanager
def _locked(home: Path, *, shared: bool, stop: Stop = None, wait: bool = True) -> Iterator[None]:
    """One ready copy's lock: shared by those who clone, alone for the writer and the remover. Whoever finds it taken
    waits, because only a finished folder may be cloned and writing beside the holder would cost no less; ``stop`` is
    heard meanwhile. ``wait`` off: ``BlockingIOError``. The remover takes the whole folder away under the lock, so one
    whose file no longer stands at its path is asked for again."""
    def taken() -> bool:
        try:
            file_lock_shared(fd, blocking=False) if shared else file_lock_exclusive_nb(fd)
        except BlockingIOError:
            if not wait:
                raise
            return False
        return True

    while True:
        home.mkdir(parents=True, exist_ok=True)
        fd = os.open(home / _LOCK, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            while not taken():
                _hear(stop)
                time.sleep(_POLL_SEC)
            if os.path.lexists(home / _LOCK) and os.path.samestat(os.fstat(fd), os.stat(home / _LOCK)):
                yield
                return
        finally:
            file_unlock(fd)  # not left to the close: a process forked meanwhile would keep it
            os.close(fd)


def _hear(stop: Stop) -> None:
    """Leave as a stopped Git does once ``stop`` says so. Nothing of ours runs at such a moment, and it says that
    (``tree_ended``): a shared checkout whose writer's end is unknown is held until another boot."""
    if stop is not None and stop():
        from ouroboros.tools.shell_process import CommandStopped

        stopped = CommandStopped(["clonefile"], "", "", exit_observed=True)
        stopped.tree_ended = True
        raise stopped


def _empty(checkout: Path, index: Path) -> None:
    """Take back what was cloned and the index beside it, a lock its ended Git left included."""
    for entry in checkout.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            force_rmtree(entry)
        elif entry.name != ".git":
            entry.unlink()
    for path in (index, index.with_name(index.name + ".lock")):
        path.unlink(missing_ok=True)


def retire_ready_copies(data_root: Any, *, stop: Stop = None) -> Tuple[int, Dict[str, str]]:
    """The copy-retirement pass's step: remove each ready copy that no copy of its repository stands beside any more or
    that nobody used for the shared retention term, and the unfinished folders of the others. The whole is taken out of
    reach by a rename under its lock, so whoever waits for it begins a new one and the deletion holds nobody up; what a
    pass cut short leaves goes at the next. Returns how many folders went and why each other ready copy stayed."""
    from ouroboros.launch_roots import WorkRootUnavailable
    from ouroboros.retention import age_cutoff, get_gc_retention_days
    from ouroboros.subagent_worktrees import _resolve_root

    removed, kept = 0, {}
    try:
        copies = _resolve_root()
    except WorkRootUnavailable:  # an undecided default root holds no copy
        return removed, kept
    ours = [folder for folder in (copies, Path(data_root) / "state" / "review_checkouts") if folder.is_dir()]
    cutoff = age_cutoff(get_gc_retention_days())
    for home in sorted(entry for entry in (copies / COPIES / READY).glob("*") if entry.is_dir()):
        if stop is not None and stop():
            break
        doomed = [home]  # its name has a second part: a pass that did not end took it away
        try:
            if not home.suffix:
                with _locked(home, shared=False, wait=False):
                    now = _record(home)
                    if (home / _LOCK).stat().st_mtime < cutoff or not _copy_stands(now.get("common"), ours):
                        doomed = [home.rename(home.with_name(f"{home.name}.{uuid.uuid4().hex[:12]}"))]
                    else:
                        kept[str(home)], finished = "copy_source_in_use", now["folder"] if now.get("tree") else ""
                        doomed = [entry for entry in home.iterdir() if entry.is_dir() and entry.name != finished]
        except OSError as exc:
            kept[str(home)], doomed = "busy" if isinstance(exc, BlockingIOError) else "removal_failed", []
        for folder in doomed:
            if stop is not None and stop():
                break
            force_rmtree(folder)
            if folder.exists():
                kept[str(folder)] = "removal_failed"
            else:
                removed += 1
    return removed, kept


def _copy_stands(common: Optional[str], ours: Sequence[Path]) -> bool:
    """Whether the repository still lists a checkout that stands under one of ``ours``: the same folder, because Git can
    spell the letters of its name otherwise than the path that made it."""
    from ouroboros.worktree_removal import _worktree_field

    for link in Path(common).glob("worktrees/*/gitdir") if common else ():
        with contextlib.suppress(OSError, ValueError):
            copy = (link.parent / _worktree_field(link)).resolve(strict=True)
            if any(above.samefile(folder) for above in copy.parents for folder in ours):
                return True
    return False
