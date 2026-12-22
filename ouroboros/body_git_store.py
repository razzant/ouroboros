"""The managed checkout's own Git store: kept whole and collected (maintenance job ``body_git``).

The serving checkout and every copy of the body (a linked worktree) share one object store, and what is no longer
pinned there is left to ``git gc`` (``subagent_worktrees``). Two ordinary events end that for good, without a word:

- A filtered fetch anywhere in the body or a copy (``git fetch --filter=blob:none <url>``) marks the whole
  repository a partial clone. A look-up of a commit it does not hold, at once a "no" in a whole repository, then
  downloads that commit's entire history, and Git 2.48+ writes the local history once more beside it
  (``index-pack``, ``repack_local_links``).
- Git's automatic upkeep, killed with the command that started it (a time limit, Stop), leaves
  ``objects/maintenance.lock``. Git has no stale check for that lock and never runs its upkeep there again.

So a pass does two things. It makes a marked store whole: the objects Git's own reachability walk finds missing are
brought from the remote that promised them, and only when none is missing does the mark go, since ``git gc`` in an
unmarked store fails on the first one. Then ``git gc --auto`` runs in the foreground of this child: its own lock
(``gc.pid``) has a stale check, and when to pack, what to prune and how long an unreachable object lives stay Git's
rules and the repository's configuration. Should it fail in an unmarked store because an object in use is missing (a
mark taken off by hand, a filtered fetch that landed late), the app's update source is asked for it and Git runs again.

An object nothing refers to may stay incomplete; an explicit fetch of such a commit brings the rest. A store whose
objects cannot be brought keeps its mark, is still collected, and its row says so (Storage, beside the program).

Only a checkout the app manages (``ouroboros-managed.json``) is looked at: a developer's own clone, partial by choice
or not, is theirs. The job has a lane of its own: a first pass over a neglected store reads all of it. A stop ends
this child, not the Git it started, which finishes on its own while its lock keeps a second one away; the update door
ends both, and the next pass starts over.
"""
from __future__ import annotations

import contextlib
import os
import pathlib
import re
from typing import Any, Callable, Dict, Iterable, List, Tuple

from ouroboros import maintenance_jobs

NAME = "body_git"
# Git's own thresholds for ``gc --auto`` (gc.autoPackLimit; gc.auto spread over the 256 fan-out folders). They say when
# this job looks closer; Git then decides by the repository's configuration.
PACKS, LOOSE_IN_ONE_FOLDER = 50, 27
_MARK = re.compile(rb"^[ \t]*(?:promisor|partialclone(?:filter)?)[ \t]*(?:=|$)", re.IGNORECASE | re.MULTILINE)
_MARK_KEYS = r"^(remote\..*\.(promisor|partialclonefilter)|extensions\.partialclone|core\.partialclonefilter)$"
# What ``git repack -a`` itself walks; linked worktrees' HEADs and indexes are part of it.
_WALK = ("rev-list", "--objects", "--all", "--reflog", "--indexed-objects", "--missing=print", "--quiet")


def child_env() -> Dict[str, str]:
    """What Git reads from the server's environment and the maintenance child's short list leaves out: the chosen
    executable with the paths a bundled one needs, the person's Git settings, a proxy, certificates, the SSH agent."""
    from ouroboros.git_selection import SELECTED_GIT_ENV, without_repository_overrides

    return {name: value for name, value in without_repository_overrides(os.environ).items()
            if name in (SELECTED_GIT_ENV, "SSH_AUTH_SOCK", "XDG_CONFIG_HOME") or name.startswith(("GIT_", "SSL_CERT_"))
            or name.upper().endswith("_PROXY")}


class GitRefused(RuntimeError):
    """Git could not read this store or its configuration; the pass ends there and its row says why."""


def _managed() -> Tuple[pathlib.Path, Dict[str, Any]]:
    """The serving checkout and the app's record of managing it (``{}``: not ours to keep up)."""
    from supervisor.git_ops import _read_managed_repo_meta, current_repo_dir

    return pathlib.Path(current_repo_dir()), _read_managed_repo_meta()


def _seen(repo: pathlib.Path) -> Dict[str, Any]:
    """What a look reads, no process started: the packs no ``.keep`` holds, one fan-out folder's loose objects, the mark."""
    git = repo / ".git"
    names = os.listdir(git / "objects" / "pack")
    kept = {name[:-5] for name in names if name.endswith(".keep")}
    try:
        loose = len(os.listdir(git / "objects" / "17"))
    except FileNotFoundError:
        loose = 0
    return {"packs": sum(name.endswith(".pack") and name[:-5] not in kept for name in names), "loose": loose,
            "marked": bool(_MARK.search((git / "config").read_bytes()))}


def backlog(root: Any) -> bool:
    """The physical fact before the row (``maintenance.FACT_FIRST``): a store at rest opens no store of ours."""
    repo, record = _managed()
    if not record:
        return False
    seen = _seen(repo)
    return seen["marked"] or seen["packs"] > PACKS or seen["loose"] > LOOSE_IN_ONE_FOLDER


def due(root: pathlib.Path, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """A mark, or more than Git's thresholds since what the last pass left. After a failed pass a mark waits for new
    packs (a store that gains none is not growing, and neither the walk nor the repack is free), never for a clock."""
    if not backlog(root):
        return False
    seen, left = _seen(_managed()[0]), row.get("left") or {}
    if seen["marked"] and (row.get("state") != "failed" or seen["packs"] != left.get("packs")):
        return True

    def came(what: str) -> int:  # fewer than the pass left: someone collected since, so all of them are new
        last = left.get(what, 0)
        return seen[what] - (last if last <= seen[what] else 0)
    return came("packs") > PACKS or came("loose") > LOOSE_IN_ONE_FOLDER


def run(root: pathlib.Path, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    repo, record = _managed()
    before = _seen(repo)["packs"]
    try:
        problem = _end_promise(repo)
        error = _collect(repo)
        if error and not problem and (missing := _missing(repo)):
            problem = _bring(repo, missing, [str(record.get("managed_remote_url") or "")])
            error = problem or _collect(repo)
        problem = problem or error
    except GitRefused as exc:
        problem = str(exc)
    left = _seen(repo)  # a failed pass records it too: what it left is what the next one waits past
    state, released = "failed" if problem else "done", max(0, before - left["packs"])
    maintenance_jobs.record(root, NAME, state=state, left=left, **maintenance_jobs.pass_report(
        released, (), [problem] if problem else ()))
    return {"state": state, "items": released}


def _git(repo: pathlib.Path, *args: str) -> Tuple[int, str, str]:
    """One local Git process without a time limit of its own; it never asks the network for an object."""
    from ouroboros.git_observation import host_git_env, local_git_objects
    from supervisor.git_ops import _run_git_process_bounded

    with local_git_objects():
        env = host_git_env()
    code, out, error = _run_git_process_bounded(["git", *args], timeout=None, cwd=repo, env=env)
    return code, out, str(error or "").strip()


def _collect(repo: pathlib.Path) -> str:
    """``git gc --auto``, after the packs a killed repack had finished but not put in place: Git names them by its
    process (``.tmp-<pid>-pack-*``) and never removes another's, though each can be a whole copy of the store."""
    from ouroboros.platform_layer import pid_provably_gone

    for left in (repo / ".git" / "objects" / "pack").glob(".tmp-*-pack*"):
        pid = left.name.split("-")[1]
        if pid.isdigit() and pid_provably_gone(int(pid)):
            with contextlib.suppress(OSError):
                left.unlink()
    code, _, error = _git(repo, "-c", "gc.autoDetach=false", "gc", "--auto", "--quiet")
    return f"git gc: {error[-300:] or code}" if code else ""


def _missing(repo: pathlib.Path) -> List[str]:
    """The objects in use this store does not hold."""
    code, out, error = _git(repo, *_WALK)
    if code:
        raise GitRefused(f"the reachability walk did not finish: {error[-300:] or code}")
    return [line[1:] for line in out.splitlines() if line.startswith("?")]


def _bring(repo: pathlib.Path, missing: List[str], remotes: Iterable[str]) -> str:
    """Ask REMOTES for exactly these objects, as Git itself does for one it lacks (no history is negotiated), whole and
    without a filter, which would mark the store again; "" once none is missing. The answer names no remote: its
    address may carry a credential."""
    from supervisor.update_source import _git_network_bounded

    for remote in filter(None, remotes):
        if not missing:
            break
        code, _, _ = _git_network_bounded(
            ["fetch", "--quiet", "--no-filter", "--no-tags", "--refmap=", "--no-write-fetch-head", "--recurse-submodules=no",
             "--stdin", "--", remote], cwd=repo, config=("fetch.negotiationAlgorithm=noop", "maintenance.auto=false"),
            input_data="".join(f"{name}\n" for name in missing).encode("ascii"))
        if code == 0:
            missing = _missing(repo)
    return f"{len(missing)} objects in use are missing and no remote gave them, first {missing[0]}" if missing else ""


def _end_promise(repo: pathlib.Path) -> str:
    """Make a marked store whole and take the mark off; why it stays, or "" for a store without one."""
    code, out, error = _git(repo, "config", "--local", "-z", "--get-regexp", _MARK_KEYS)
    if code not in (0, 1):
        raise GitRefused(f"the repository's configuration was not read: {error[-300:]}")
    marks = [entry.split("\n", 1) for entry in out.split("\0") if "\n" in entry]
    notes = list((repo / ".git" / "objects" / "pack").glob("*.promisor"))  # not those of a fetch that lands meanwhile
    if marks:
        # Each of these keys alone makes Git fetch what it lacks: a remote's names it in the key, the old form in its value.
        remotes = dict.fromkeys(key.split(".", 1)[1].rpartition(".")[0] if key.startswith("remote.") else value
                                for key, value in marks if key != "core.partialclonefilter")
        if problem := _bring(repo, _missing(repo), remotes):
            return problem
        for key in dict.fromkeys(key for key, _ in marks):
            if _git(repo, "config", "--local", "--unset-all", key)[0]:
                return "the repository's configuration could not be written"
    # Without a mark these notes mean nothing, and each later repack would keep a second full pack for them.
    for note in notes:
        with contextlib.suppress(OSError):
            note.unlink()
    return ""
