"""The managed checkout's own Git store: kept whole and collected (maintenance job ``body_git``).

The serving checkout and every copy of the body (a linked worktree) share one object store, and what is no longer
pinned there is left to ``git gc`` (``subagent_worktrees``). Two ordinary events end that for good, without a word:

- A filtered fetch anywhere in the body or a copy (``git fetch --filter=blob:none <url>``) marks the whole
  repository a partial clone. A look-up of a commit it does not hold, at once a "no" in a whole repository, then
  downloads that commit's entire history, and Git 2.48+ writes the local history once more beside it
  (``index-pack``, ``repack_local_links``).
- Git's automatic upkeep, killed with the command that started it (a time limit, Stop), leaves
  ``objects/maintenance.lock``. Git has no stale check for that lock and never runs its upkeep there again.

Copies outside read this store too: ``git clone --shared`` makes a repository that holds no objects of its own, and the
lender is not told. What only such a copy uses, no name here holds, so Git's two-week clock would take it and leave the
copy broken without a word. No object goes by that clock (``gc.pruneExpire=never`` in the repository's own configuration,
since any Git command may start the upkeep), unless the person set a term there. What no name holds is packed apart and
goes by hand: ``git gc --prune=<date>``, once no copy names this store in its ``objects/info/alternates``.

So a pass does two things. First ``git gc --auto`` in the foreground of this child: its own lock (``gc.pid``) has a stale
check, and when to pack stays Git's rule and the repository's configuration. In a marked store no term counts: Git leaves
what a filtered commit names out of its packs, held or not, and would drop it as the remote's promise although it is in
use. Two things a killed Git command leaves would end every collection: a lock on one ref, on which Git before 2.53 gives
up (it runs again without its steps on refs and reflogs, and the row names the lock, which stays: nobody knows its owner
is gone), and a list of packs (``multi-pack-index``, a cache) that names a half-removed one (it goes first).

Git writes the new packs whole before the old ones go. Without that much room it would fill the disk and leave it full:
the pack an ended or failed command was writing (``tmp_pack_*``) stays, up to the size of the store, and Git's own sweep
goes by the same clock. So a collection starts only with about the room it needs, a pass that had none comes back once
there is (a marked store is completed meanwhile), and such a file goes once nobody has written it for an hour.

Then a marked store is made whole: what any commit it holds needs and it lacks is brought from the remotes that promised
it, and the mark goes once nothing is missing but what nothing in use needs and no remote that answers has. In that
order, since ``git gc`` in an unmarked store fails on the first missing object, and a commit that lost its promise
could not be read: not even an explicit fetch brings the rest once a ref names it. What wakes a pass is a pack such a
fetch brought (it has a ``.promisor`` note), not the words in the configuration: Git writes those before the transfer,
and taken off meanwhile they would leave the task that fetches without its files. What a fetch still under way leaves
behind is completed by the next pass, from the app's update source. So is an unmarked store in which the collection
failed on a missing object (a mark taken off by hand). After objects came Git decides about a collection once more.

A store that cannot be completed keeps its mark, is still packed, and its row says so (Storage, beside the program).
Only a checkout the app manages (``ouroboros-managed.json``) is looked at: a developer's own clone, partial by choice
or not, is theirs. The job has a lane of its own: a first pass over a neglected store reads all of it. A stop ends
this child, not the Git it started, which finishes on its own while its lock keeps a second one away; the update door
asks both to end, and the next pass starts over.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import pathlib
import re
import shutil
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

from ouroboros import maintenance_jobs, store

NAME = "body_git"
# Git's own thresholds for ``gc --auto`` (gc.autoPackLimit; gc.auto spread over the 256 fan-out folders). They say when
# this job looks closer; Git then decides by the repository's configuration.
PACKS, LOOSE_IN_ONE_FOLDER = 50, 27
_GC = re.compile(r"^\s*\[gc\](.*?)(?=^\s*\[|\Z)", re.IGNORECASE | re.MULTILINE | re.DOTALL)  # a section of the configuration
_TERM = re.compile(r"^\s*pruneexpire\s*=([^#;\r\n]+)", re.IGNORECASE | re.MULTILINE)  # not ``worktreePruneExpire``
_ABANDONED_SEC = 3600.0  # nobody writes it any more (a physical bound, as for the product's other leftovers)
_ROW_SEC = 600.0  # hours of work: its row waits this long while others write the store
_INDEX_ROW = 40  # bytes an object takes in a pack's index, reverse index and list of ages
_WORDS = 300  # of the reasons Git gave, kept on the row: the last ones, where it stopped
_MARK_KEYS = r"^(remote\..*\.(promisor|partialclonefilter)|extensions\.partialclone|core\.partialclonefilter)$"


def child_env() -> Dict[str, str]:
    """What Git reads from the server's environment and the maintenance child's short list leaves out: the chosen
    executable with the paths a bundled one needs, the person's Git settings, a proxy, certificates, the SSH agent.
    With the installation's marker, by which Panic finds the Git this child started."""
    from ouroboros.git_selection import SELECTED_GIT_ENV, without_repository_overrides
    from ouroboros.process_census import installation_scope_entries

    named = (SELECTED_GIT_ENV, "SSH_AUTH_SOCK", "XDG_CONFIG_HOME", "CURL_CA_BUNDLE", "PROGRAMDATA", "APPDATA", "LOCALAPPDATA")
    return {**{name: value for name, value in without_repository_overrides(os.environ).items()
               if name.upper() in named or name.startswith(("GIT_", "SSL_CERT_")) or name.upper().endswith("_PROXY")},
            **installation_scope_entries()}


class GitRefused(RuntimeError):
    """Git could not read this store or its configuration; the pass ends there and its row says why."""


def _managed() -> Tuple[pathlib.Path, Dict[str, Any]]:
    """The serving checkout and the app's record of managing it (``{}``: not ours to keep up)."""
    from supervisor.git_ops import _read_managed_repo_meta, current_repo_dir

    return pathlib.Path(current_repo_dir()), _read_managed_repo_meta()


def _pressing() -> Dict[str, Any]:
    """What a look sees of a managed store with a mark, a leftover, a clock or more than Git's thresholds; ``{}`` for any
    other."""
    repo, record = _managed()
    seen = _seen(repo) if record else {}
    return seen if seen and (seen["marked"] or seen["expires"] or seen["abandoned"] or _crowded(seen)) else {}


def term(git_dir: Any) -> str:
    """How long Git keeps an object no name holds, as this repository's own configuration says; "" where it does not, and
    for one in the work domain, whose files the service never opens."""
    from ouroboros import work_domain

    if work_domain.is_work(git_dir):
        return ""
    try:
        text = (pathlib.Path(git_dir) / "config").read_text(encoding="utf-8", errors="replace")
    except OSError:  # Git looks once more before the term is written, and says why when it cannot
        return ""
    found = [value for section in _GC.findall(text) for value in _TERM.findall(section)]
    return found[-1].strip(' \t"').lower() if found else ""


def _crowded(seen: Dict[str, Any]) -> bool:
    return seen["packs"] > PACKS or seen["loose"] > LOOSE_IN_ONE_FOLDER


def _packs(repo: pathlib.Path) -> pathlib.Path:
    return repo / ".git" / "objects" / "pack"


def _seen(repo: pathlib.Path) -> Dict[str, Any]:
    """What a look reads, no process started: how many packs no ``.keep`` holds and which they are (a digest of their
    names), one fan-out folder's loose objects, whether a filtered fetch has landed (``marked``), whether Git's clock still
    runs here (``expires``: this repository's configuration names no term), and the files ended commands left half
    written (``abandoned``)."""
    names = os.listdir(_packs(repo))

    def untouched(name: str) -> bool:
        try:
            return time.time() - (_packs(repo) / name).stat().st_mtime > _ABANDONED_SEC
        except FileNotFoundError:
            return False
    kept = {name[:-5] for name in names if name.endswith(".keep")}
    packs = sorted(name for name in names if name.endswith(".pack") and name[:-5] not in kept)
    try:
        loose = len(os.listdir(repo / ".git" / "objects" / "17"))
    except FileNotFoundError:
        loose = 0
    return {"packs": len(packs), "which": hashlib.sha256("".join(packs).encode("utf-8")).hexdigest()[:16], "loose": loose,
            "marked": any(name.startswith("pack-") and name.endswith(".promisor") for name in names),
            "expires": not term(repo / ".git"),
            "abandoned": sorted(name for name in names if name.startswith("tmp_") and untouched(name))}


def backlog(root: Any) -> bool:
    """The physical fact before the row (``maintenance.FACT_FIRST``): a store at rest opens no store of ours."""
    return bool(_pressing())


def due(root: pathlib.Path, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """What a pass is for (``_owed``), or a leftover the last one did not meet."""
    seen = _pressing()
    left_over = seen.get("abandoned") or []
    return bool(seen) and (left_over not in ([], (row.get("left") or {}).get("abandoned")) or _owed(seen, row))


def _owed(seen: Dict[str, Any], row: Dict[str, Any]) -> bool:
    """A mark, Git's clock, or more than Git's thresholds since what the last pass left. A mark after a failed pass, and a
    clock the last pass could not stop, wait for other packs (a store that gains none is not growing, and neither the
    walk nor the repack is free), never for a time; a collection that had no room waits for the room."""
    left = row.get("left") or {}
    if left.get("needs") and shutil.disk_usage(_managed()[0]).free > left["needs"]:
        return True
    others = seen["which"] != left.get("which")
    if seen["marked"] and (others or row.get("state") != "failed") or seen["expires"] and (others or not left.get("expires")):
        return True

    def came(what: str) -> int:  # fewer than the pass left: someone collected since, so all of them are new
        last = left.get(what, 0)
        return seen[what] - (last if last <= seen[what] else 0)
    return came("packs") > PACKS or came("loose") > LOOSE_IN_ONE_FOLDER


def run(root: pathlib.Path, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    """One pass, at the child's low priority but not at macOS's utility disk tier: beside other work that tier read a
    hundredth as much, and a pass that is ended starts over."""
    from supervisor.git_ops_updates import managed_update_remote_url

    repo, record = _managed()
    before, incomplete, row = _seen(repo)["packs"], "", maintenance_jobs.job(root, NAME) or {}
    clock = _stop_clock(repo)
    expires = _seen(repo)["expires"]
    _sweep(repo)
    # Only the clock or a leftover woke it: a collection that failed is not tried again, unless the last pass failed on
    # the clock and this one did not.
    if not _owed(_seen(repo), row) and (clock or not (row.get("left") or {}).get("expires")):
        state = row.get("state") or "done"
        maintenance_jobs.record(root, NAME, state=state, left={**(row.get("left") or {}), "abandoned": _seen(repo)["abandoned"]})
        return {"state": state, "items": 0}
    collected, refused, needs = _collect(repo)  # first: completing reads every pack, and most of a marked store's are repeats
    if not (collected or needs) or _seen(repo)["marked"]:
        try:
            brought, incomplete = _complete(repo, managed_update_remote_url(record))
        except GitRefused as exc:
            brought, incomplete = False, str(exc)
        if brought:  # what it lacked may be why Git refused, and what came may crowd it: Git decides again
            collected, refused, needs = _collect(repo)
    _sweep(repo)  # again: what a pass ended by an update was writing may be an hour old by now
    left = {**_seen(repo), "expires": expires, "needs": needs}  # a term taken away meanwhile wakes the next pass
    problems = [problem for problem in (clock, incomplete, refused) if problem]
    state = "done" if collected and not (clock or incomplete) else "failed"
    released = max(0, before - left["packs"])
    until = time.monotonic() + _ROW_SEC
    while True:
        try:  # what a failed pass left is recorded too: the next one waits past it
            maintenance_jobs.record(root, NAME, state=state, left=left, **maintenance_jobs.pass_report(released, (), problems))
            return {"state": state, "items": released}
        except store.StoreBusy as exc:
            if exc.reason != "contention" or time.monotonic() > until or should_stop():
                raise
            time.sleep(1.0)


def _stop_clock(repo: pathlib.Path) -> str:
    """Write the term where the repository's own configuration names none; "" once none runs, else why one still does."""
    if not _seen(repo)["expires"] or not _git(repo, "config", "--local", "--get", "gc.pruneExpire")[0]:
        return ""
    code, _, said = _git(repo, "config", "--local", "gc.pruneExpire", "never")
    return f"old history can still go by Git's clock: {said}" if code else ""


def _pinned(repo: pathlib.Path) -> str:
    """This store and no other: in a damaged checkout Git would otherwise go on to the repository around it."""
    return f"--git-dir={repo / '.git'}"


def _git(repo: pathlib.Path, *args: str, stdin: str = "") -> Tuple[int, str, str]:
    """One local Git process without a time limit of its own; it never asks the network for an object. Returns its code,
    its output and the last reasons it gave, without the credential an address in them may carry."""
    from ouroboros.git_observation import host_git_env, local_git_objects
    from supervisor.git_ops import _run_git_process_bounded

    with local_git_objects():
        env = host_git_env()
    code, out, error = _run_git_process_bounded(
        ["git", _pinned(repo), *args], timeout=None, cwd=repo, env=env, text=False, input_data=stdin.encode("utf-8"))
    said = re.sub(r"://[^/\s@]+@", "://***@", error.decode("utf-8", "replace").strip())
    reasons = "\n".join(line for line in said.splitlines() if line.startswith(("error:", "fatal:")))
    return code, out.decode("utf-8", "surrogateescape"), (reasons or said)[-_WORDS:] or f"exit {code}"


def _remove(path: pathlib.Path) -> bool:
    """Git leaves its packs and their notes read-only, which Windows takes for a refusal."""
    from ouroboros.force_remove import force_remove_child

    with contextlib.suppress(OSError):
        force_remove_child(path, remove=os.unlink)
    return not path.exists()


def _sweep(repo: pathlib.Path) -> None:
    """Take away what ended Git commands left in the packs' folder: the pack one was writing, and the packs a repack had
    finished but not put in place (``.tmp-<pid>-pack-*``; Git never removes another process's)."""
    from ouroboros.platform_layer import pid_provably_gone

    for name in _seen(repo)["abandoned"]:
        _remove(_packs(repo) / name)
    for left in _packs(repo).glob(".tmp-*-pack*"):
        pid = left.name.split("-")[1]
        if pid.isdigit() and pid_provably_gone(int(pid)):
            _remove(left)


def _writes(repo: pathlib.Path) -> int:
    """About how many bytes ``git gc --auto`` writes before anything goes: over too many packs every object once, at the
    size it has now and with its rows in the new indexes, over too many loose objects alone only those, else nothing."""
    seen = _seen(repo)
    if seen["packs"] > PACKS:
        code, out, _ = _git(repo, "cat-file", "--batch-all-objects", "--unordered", "--batch-check=%(objectsize:disk)")
        return 0 if code else sum(int(size) + _INDEX_ROW for size in out.split())
    loose = re.search(r"^size: (\d+)$", _git(repo, "count-objects", "-v")[1], re.MULTILINE) if _crowded(seen) else None
    return (int(loose[1]) + 1) * 1024 if loose else 0  # Git rounds it down


def _collect(repo: pathlib.Path) -> Tuple[bool, str, int]:
    """``git gc --auto``: whether it collected, what it refused, and the bytes it was not started for want of."""
    writes, free = _writes(repo), shutil.disk_usage(repo).free
    if writes and writes >= free:
        return False, (f"not collected: that writes about {writes / 1e9:.1f} GB before the old packs go, "
                       f"and {free / 1e9:.1f} GB are free"), writes
    if any(not pack.with_suffix(".idx").exists() for pack in _packs(repo).glob("pack-*.pack")):
        # A killed removal takes a pack's index first. While the multi-pack-index, a cache, names such a pack, every
        # repack fails on it at its end.
        _remove(_packs(repo) / "multi-pack-index")
    seen = _seen(repo)  # marked: a file in use can go, only promised; a clock that could not be stopped: a copy's can
    keep = ("-c", "gc.pruneExpire=never") if seen["marked"] or seen["expires"] else ()
    # What no name holds goes into a pack, Git's own default since 2.41, and not into a file per object.
    collect = (*keep, "-c", "gc.cruftPacks=true", "-c", "gc.autoDetach=false", "gc", "--auto", "--quiet")
    lock = ""
    code, _, said = _git(repo, *collect)
    if code and re.search(r"^fatal: failed to run (reflog|pack-refs)", said, re.MULTILINE):  # nothing was packed
        lock = said
        code, _, said = _git(repo, "-c", "gc.packRefs=false", "-c", "gc.reflogExpire=never",
                             "-c", "gc.reflogExpireUnreachable=never", *collect)
    unwritten = re.search(r"(tmp_\w+)' write error", said) if code else None
    if unwritten:  # Git names the file it could not write on: no pack, and it may have filled the disk
        _remove(_packs(repo) / unwritten[1])
    if lock:
        said = lock + (f"\nand without its steps on refs: {said}" if code else "")
    return not code, f"git gc: {said}" if code or lock else "", 0


def _missing(repo: pathlib.Path, *, every: bool) -> List[str]:
    """What this store lacks of all that is in use: what its refs, reflogs and the HEADs and indexes of its worktrees
    need, the walk of ``git gc``. EVERY adds each commit it holds: a task may turn to one it looked up a minute ago."""
    commits = ""
    if every:
        code, out, said = _git(repo, "cat-file", "--batch-all-objects", "--unordered", "--batch-check=%(objecttype) %(objectname)")
        if code:
            raise GitRefused(f"the objects were not listed: {said}")
        commits = "".join(f"{line[7:]}\n" for line in out.splitlines() if line.startswith("commit "))
    code, out, said = _git(repo, "rev-list", "--objects", "--all", "--reflog", "--indexed-objects", "--missing=print",
                           "--quiet", "--stdin", stdin=commits)
    if code:
        raise GitRefused(f"the reachability walk did not finish: {said}")
    return [line[1:] for line in out.splitlines() if line.startswith("?")]


def _marks(repo: pathlib.Path) -> Dict[str, str]:
    """The keys in the repository's configuration that alone make Git fetch what it lacks, each with the remote it names:
    a remote's own keys in their name, the old extension in its value, the old filter none."""
    code, out, said = _git(repo, "config", "--local", "-z", "--get-regexp", _MARK_KEYS)
    if code not in (0, 1):
        raise GitRefused(f"the repository's configuration was not read: {said}")
    entries = [entry.partition("\n")[::2] for entry in out.split("\0") if entry]
    return {key: key.split(".", 1)[1].rpartition(".")[0] if key.startswith("remote.") else
            value if key.startswith("extensions.") else "" for key, value in entries}


def _not_brought(repo: pathlib.Path, names: List[str], remotes: List[Tuple[str, str]]) -> Iterator[Tuple[str, bool]]:
    """Ask the remotes for exactly these objects, in Git's own form for one it lacks (no history is negotiated). Yields
    each object none of them brought, and whether any of them answered that it does not have it. A server refuses a whole
    request over the first object it does not have, and names it: the others are then asked for that one, and all that
    answered for the rest. No ref changes, whatever ``fetch.prune`` or a refspec in the person's configuration says."""
    from supervisor.update_source import _git_network_bounded

    def lacks(wanted: List[str], remote: str, form: str) -> Optional[str]:
        """The object this remote does not have, "" when all of them came, ``None`` when it gave no answer."""
        code, _, said = _git_network_bounded(
            [_pinned(repo), "fetch", "--quiet", form, "--no-tags", "--no-prune", "--no-prune-tags", "--refmap=",
             "--no-write-fetch-head", "--recurse-submodules=no", "--stdin", "--", remote],
            cwd=repo, config=("fetch.negotiationAlgorithm=noop", "maintenance.auto=false"),
            input_data="".join(f"{name}\n" for name in wanted).encode("ascii"))
        named = re.search(r"not our ref ([0-9a-f]+)", said)
        return "" if code == 0 else named[1] if named and named[1] in wanted else None

    left = list(names)
    while left:
        answers: Dict[Tuple[str, str], Optional[str]] = {}
        for remote in remotes:
            answers[remote] = lacks(left, *remote)
            if answers[remote] == "":
                return
        remotes = [remote for remote, answer in answers.items() if answer]
        one = answers[remotes[0]] if remotes else left[0]
        if not any(answers[remote] != one and lacks([one], *remote) == "" for remote in remotes):
            yield one, bool(remotes)
        left.remove(one)


def _complete(repo: pathlib.Path, source: str) -> Tuple[bool, str]:
    """Bring what the store lacks and take its mark off: whether anything came, and "" for a whole, unmarked store, else
    why it is not one. The answer names no remote: its address may carry a credential."""
    asked: Set[str] = set()
    lost: Set[str] = set()  # nothing in use needs these and no remote has them: they hold no mark
    every = False  # what is in use first: one of those nobody brings keeps the mark, and the rest need not be asked for
    while True:  # a commit or folder brought shows what it needs in turn, and a task may fetch from a new address
        notes, marks = set(_packs(repo).glob("pack-*.promisor")), _marks(repo)
        missing = [name for name in _missing(repo, every=every) if name not in lost]
        if not missing and every and notes == set(_packs(repo).glob("pack-*.promisor")):  # else a fetch landed meanwhile
            break
        # Read again: what the walk saw may have come from an address new since. The update source last, without a filter,
        # which would mark the store again. Only the very same address is not asked twice: another way to the same
        # repository (HTTPS beside SSH) may be the one that works here.
        promised = dict.fromkeys(_marks(repo).values())
        remotes = [(name, "--filter=blob:none") for name in promised if name]
        if source not in promised:
            remotes.append((source, "--no-filter"))
        said_to_have_come = [(name, False) for name in missing[:1] if asked.issuperset(missing)]
        for name, nobody_has in said_to_have_come or _not_brought(repo, missing, remotes):
            if not (every and nobody_has):
                return False, f"of {len(missing)} missing objects {name} could not be brought"
            lost.add(name)
        asked.update(missing)
        every = every or not missing
    needed = _missing(repo, every=False) if lost else []  # a task may have turned to one of the lost since
    if needed:
        return False, f"of {len(needed)} missing objects {needed[0]} could not be brought"
    for key in marks:
        if _git(repo, "config", "--local", "--unset-all", key)[0] not in (0, 5):  # 5: there is no such key
            return False, "the repository's configuration could not be written"
    # Without a mark a note means nothing, and each repack would keep a second full pack for it.
    kept = [note.name for note in notes if not _remove(note)]
    return bool(asked - lost), f"a pack's note could not be removed: {kept[0]}" if kept else ""
