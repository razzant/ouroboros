"""The Git locks an ended command leaves behind (issue #5879).

Git creates its lock files for its own work — ``objects/maintenance.lock`` while its upkeep runs,
``<name>.lock`` beside a ref it updates, and the rest of the transaction — and removes them when
that work ends. A command the app ends (its time limit, Stop) is killed with its whole process
tree, so those removals never happen, and Git has no stale check for them: an abandoned
``objects/maintenance.lock`` silences the repository's automatic upkeep for good, without a word,
and an abandoned ref lock makes that ref unwritable ("cannot lock ref ... File exists") and, on
Git before 2.53, refuses ``git gc`` as a whole.

Only the app knows that the command it ended is gone, so only the app can take such a file away
safely, and only right after it ended the command. This module does that, conservatively, for the
locks whose staying is permanent harm:

* A lock that already stood when the command started is never touched: it belongs to a process
  that was already running (a live writer finishes its own write), or was abandoned before this
  command — not this command's to remove. An ``index.lock`` belongs to whichever process holds it
  and its age proves nothing (``tests/test_git_lock_owners.py``); ``index.lock`` and ``config.lock``
  are not among the swept kinds at all.
* A lock that appeared while the command ran belongs to the command the app just ended: it goes
  only after the whole process tree is measured gone, and never while another live tracked Git
  command could hold a lock in the same store: a sibling the app tagged with the folder it runs
  in is matched on its resolved stores, and one no path tagged is read from its own argv, since
  the store it runs in cannot then be proven different.

What stays undistinguishable: a Git process outside the app's tracking taking a lock in the same
store while the ended command runs. Removing such a lock fails that process's own next write step
with Git's own error — no corruption — which is the lesser harm beside a lock that stays for good.
"""

from __future__ import annotations

import logging
import os
import pathlib
from typing import Any, Dict, Iterator, List, Optional

log = logging.getLogger(__name__)

_GIT_DIR_FLAG = "--git-dir"
_GIT_DIR_FILE = "gitdir:"


def _found_at(cwd: pathlib.Path) -> Optional[pathlib.Path]:
    """The store a command running in ``cwd`` uses: ``.git`` — a directory, or a file naming one (a
    worktree's or a submodule's admin directory) — or a bare store in the folder itself. The
    command's own folder, and never the folders above it: the app's Git commands run in the store
    they are named or given, and its environment ceilings Git's own search above a boundary.
    ``None`` when no store is there: the command runs outside one, and has no store's locks to
    leave behind."""
    dot = cwd / ".git"
    if dot.is_dir():
        return dot
    if dot.is_file():
        return _gitdir_file_target(dot)
    if (cwd / "objects").is_dir() and (cwd / "refs").is_dir():
        return cwd  # a bare store: the update probe's, a mirror's
    return None


def _gitdir_file_target(dot: pathlib.Path) -> Optional[pathlib.Path]:
    """The store a ``.git`` file names (``gitdir: <path>``, relative to the folder holding it)."""
    try:
        text = dot.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not text.startswith(_GIT_DIR_FILE):
        return None
    named = text[len(_GIT_DIR_FILE) :].strip()
    if not named:
        return None
    path = pathlib.Path(named)
    return path if path.is_absolute() else dot.parent / path


def _named_store(cmd: List[str], cwd: pathlib.Path, env: Optional[Dict[str, str]]) -> Optional[pathlib.Path]:
    """The store the command itself names, ahead of the folder it runs in: ``--git-dir`` (joined or
    split) on the command line — the probe's store, a pinned store — then ``GIT_DIR`` in the
    environment the command runs with."""
    for position, arg in enumerate(cmd):
        if not isinstance(arg, str):
            continue
        if arg == "--":
            break  # past the separator every word is a pathspec: a literal ``--git-dir=...`` there names no store
        if arg.startswith(_GIT_DIR_FLAG + "="):
            named = arg[len(_GIT_DIR_FLAG) + 1 :]
        elif arg == _GIT_DIR_FLAG and position + 1 < len(cmd) and isinstance(cmd[position + 1], str):
            named = cmd[position + 1]
        else:
            continue
        path = pathlib.Path(named)
        return path if path.is_absolute() else cwd / path
    if env and env.get("GIT_DIR"):
        path = pathlib.Path(env["GIT_DIR"])
        return path if path.is_absolute() else cwd / path
    return None


def _with_common(store: pathlib.Path) -> List[pathlib.Path]:
    """A worktree's or submodule's admin directory shares its refs with the store its ``commondir``
    names, while its own HEAD and reflogs stay in the admin directory: both are swept."""
    stores = [store]
    marker = store / "commondir"
    if marker.is_file():
        try:
            named = marker.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            named = ""
        if named:
            common = pathlib.Path(named)
            common = common if common.is_absolute() else store / common
            try:
                common = common.resolve()  # the named path carries its ``..`` steps: one store, one name
            except OSError:
                common = None
            if common is not None and common.is_dir() and common not in stores:
                stores.append(common)
    return stores


def _stores(cmd: List[str], cwd: pathlib.Path, env: Optional[Dict[str, str]]) -> List[pathlib.Path]:
    """Every store directory whose locks the command could leave: the one it names, else the one it
    runs in. ``[]`` when no store can be named."""
    named = _named_store(cmd, cwd, env)
    store = named if named is not None else _found_at(cwd)
    if store is None:
        return []
    try:
        store = store.resolve()
    except OSError:
        return []
    return _with_common(store)


def _lock_files(store: pathlib.Path) -> Iterator[pathlib.Path]:
    """Every Git lock file this sweep can take away in one store: the upkeep lock, and the ref
    transaction's own — a loose ref, the packed-ref list, HEAD, the reflogs. ``index.lock`` and
    ``config.lock`` are not among them: an ``index.lock`` belongs to whichever process holds it and
    its age proves nothing, and the body's own upkeep names an abandoned ``config.lock`` without
    removing it (``tests/test_body_git_store.py``)."""
    yield store / "objects" / "maintenance.lock"
    yield store / "packed-refs.lock"
    yield store / "HEAD.lock"
    for folder in (store / "refs", store / "logs"):
        if folder.is_dir():
            for path in folder.rglob("*.lock"):
                if path.is_file():
                    yield path


def snapshot(cmd: List[str], cwd: Any, env: Optional[Dict[str, str]] = None) -> Optional[frozenset]:
    """The lock files that already stand in the store the command names, before it starts: what an
    ended command may not take away. ``None`` when no store can be named — there is nothing here
    for the command to leave behind, and nothing to sweep. A store that cannot be read remembers
    nothing: the bookkeeping never breaks the command it precedes."""
    try:
        stores = _stores(cmd, pathlib.Path(cwd), env)
        if not stores:
            return None
        return frozenset(path for store in stores for path in _lock_files(store) if path.exists())
    except Exception:
        return None


def remove_ended(
    cmd: List[str], cwd: Any, env: Optional[Dict[str, str]], before: frozenset, *, exclude: Any = None
) -> List[pathlib.Path]:
    """Take away the locks the ended command left: every one that did not already stand when the
    command started (``before``) and still stands now that its whole tree is measured gone. A lock
    in ``before`` is never touched — a live writer's finishes its own write — and nothing goes while
    another live tracked Git command could hold a lock in the same store: the app cannot say which
    of its locks are the ended command's. Returns what was removed."""
    try:
        stores = _stores(cmd, pathlib.Path(cwd), env)
    except OSError:
        return []
    if not stores or _another_live_git(stores, exclude=exclude):
        return []
    removed: List[pathlib.Path] = []
    for store in stores:
        for path in _lock_files(store):
            if path in before or not path.exists():
                continue
            try:
                path.unlink()
            except FileNotFoundError:
                continue  # its owner finished between the look and the removal: nothing is left to take
            except OSError:
                log.warning("An ended Git command's lock could not be removed: %s", path, exc_info=True)
                continue
            removed.append(path)
    return removed


def _another_live_git(stores: List[pathlib.Path], *, exclude: Any) -> bool:
    """Whether another live tracked Git command could hold a lock in one of ``stores``.

    A child the app tagged with the folder its Git command runs in (``_ouroboros_git_cwd``, set by
    the tracked Git runner and the detached-HEAD writer) is matched on its resolved store set — a
    linked worktree shares the store its ``commondir`` names even though its folder differs. A
    child no path tagged is read from its own argv instead: a command that could be a Git
    invocation blocks, because the store it runs in cannot be proven different from the ended
    command's. Both readings err the same way — skipping leaves a lock behind, never removes one
    a live holder keeps."""
    from ouroboros.tools import shell_process

    def key(path: Any) -> Optional[str]:
        try:
            return os.path.normcase(os.path.realpath(str(path)))
        except (OSError, ValueError):
            return None

    ours = {place for place in map(key, stores) if place}
    handles: List[Any] = []
    while True:  # the registry is published without a lock; a racing add or discard may interrupt the copy
        try:
            handles = list(shell_process._active_subprocesses)
            break
        except RuntimeError:
            continue
    for handle in handles:
        if handle is exclude:
            continue
        try:
            if handle.poll() is not None:
                continue
        except Exception:
            continue
        named = getattr(handle, "_ouroboros_git_cwd", None)
        if named is None:
            if _could_be_git(handle):
                return True
            continue
        try:
            theirs = _stores(list(getattr(handle, "args", None) or []), pathlib.Path(named), None)
        except Exception:
            return True  # the sibling's store cannot be read: conservative
        if not theirs:
            return True  # a tagged sibling is the app's own Git command in that folder; a store that
            # no longer resolves means the folder moved under it — conservative
        if any(place in ours for place in map(key, theirs)):
            return True
    return False


def _could_be_git(handle: Any) -> bool:
    """Whether a tracked handle's command could be a Git invocation: its own argv — a list, or the
    one string a shell was started with — word by word, a shell payload splitting on its own
    spacing. A handle whose shape says nothing about its command counts too. The false alarm's
    direction is skipping the sweep, which leaves a lock behind, never removing one a live holder
    keeps."""
    args = getattr(handle, "args", None)
    if args is None:
        return True
    words: List[str] = []
    for token in args if isinstance(args, (list, tuple)) else [args]:
        words.extend(str(token).split())
    return any(_is_git_word(word) for word in words)


def _is_git_word(word: str) -> bool:
    """Whether one argv word is the Git executable itself, by its name however it is written: a
    path to it, a bare ``git`` on the PATH, ``git.exe`` on Windows."""
    name = pathlib.PurePath(word.strip("'\"").replace("\\", "/")).name.lower()
    return name in ("git", "git.exe")
