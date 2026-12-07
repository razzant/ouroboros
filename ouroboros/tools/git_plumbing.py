"""Low-level git plumbing shared by the git tool owners.

Runtime-mode projection, git error sanitisation, staging hygiene, the
cross-process git lock, and resolved-binding path projections live here.
The ``ouroboros/tools/git.py`` facade re-exports these definitions. Shared
helpers are read through the call-time handle ``_git()`` so the facade binding
stays the one tests monkeypatch.
"""

from __future__ import annotations

import hashlib
import logging
import os
import pathlib
import re
import subprocess

from ouroboros import work_domain
from ouroboros.tools import patch_staging
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from ouroboros.tools.registry import ToolContext
from ouroboros.tool_access import ResolvedResourceBinding
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

def _git():
    """The parent module, read at call time.

    The parent owns the rebindable module state and the members tests
    monkeypatch there; reading them through the module at each call keeps
    one binding, where a from-import would freeze the value this leaf saw
    at import time.
    """
    from ouroboros.tools import git

    return git


def _current_runtime_mode() -> str:
    try:
        return _git().get_runtime_mode()
    except Exception:
        return "advanced"


def _protected_paths_block_message(paths, *, runtime_mode: str, action: str) -> str:
    rendered = _git().format_protected_paths(paths)
    return (
        f"⚠️ CORE_PROTECTION_BLOCKED: runtime_mode={runtime_mode!r} refuses "
        f"to {action} protected Ouroboros core/contract/release path(s): {rendered}. "
        "Use runtime_mode='pro' or 'cyber_pro' and pass the normal panel review before "
        "committing protected surfaces."
    )


def _sanitize_git_error(msg: str) -> str:
    return re.sub(r"(https?://)([^@\s]+@)", r"\1<redacted>@", msg)


def _publish_git_error(ctx: ToolContext, text: str) -> str:
    """Publish one structurally known Git terminal without changing public text."""
    return _publish_tool_result(
        ctx,
        ToolResult(status="ok", code="GIT_ERROR", text=text),
    )


_BINARY_EXTENSIONS = frozenset({
    ".so", ".dylib", ".dll", ".a", ".lib", ".o", ".obj",
    ".pyc", ".pyo", ".whl", ".egg",
})


def _ensure_gitignore(repo_dir) -> None:
    gi = pathlib.Path(repo_dir) / ".gitignore"
    if not gi.exists():
        _git().write_text(gi, "__pycache__/\n*.pyc\n*.pyo\n*.so\n*.dylib\n*.dll\n"
                       "*.dist-info/\nbase_library.zip\n.DS_Store\n")  # atomic (G)


def _staged_index(repo_dir) -> Dict[str, str]:
    """Every index path that differs from HEAD, rename sides apart, with its status letter. Names are read as bytes
    and decoded as ``_status_rows`` decodes them, so a name with a carriage return or invalid UTF-8 stays the name
    ``git add`` and ``--index-info`` take (text mode would turn its CR into LF and miss the staged entry, #3544)."""
    from ouroboros.git_observation import host_git_env

    proc = work_domain.run(["git", "--no-optional-locks", "diff", "--cached", "--no-renames", "--name-status", "-z"],
                           cwd=str(repo_dir), capture_output=True, env=host_git_env())
    if proc.returncode:
        raise RuntimeError(patch_staging._git_failure(proc))
    fields = proc.stdout.split(b"\0")
    return {name.decode("utf-8", "surrogateescape"): status.decode("ascii", "replace")
            for status, name in zip(fields[0::2], fields[1::2])}


WHOLE_INDEX = "whole index"  # ``_staged_selection`` after a managed merge's whole-tree ``git add -A``


class OwnStaging(NamedTuple):
    """What one call staged (``_stage_own``): the HEAD it staged over, the review record of this task's still-open wave
    whose staging it carries ("" when none), and each index path it changed as ``(orig, held, after)`` records of
    ``patch_staging.index_entries`` (None: no entry): before this task staged the path, what that open wave holds
    there, and what this call left."""
    head: str
    record_id: str
    entries: Dict[str, tuple]


def _head_identity(repo) -> str:
    """HEAD's commit, "" on an unborn branch; raises when Git cannot say."""
    from ouroboros.git_observation import host_git_env

    proc = work_domain.run(["git", "rev-parse", "-q", "--verify", "HEAD^{commit}"], cwd=str(repo), capture_output=True,
                           text=True, env=host_git_env())
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"HEAD is unreadable: {(proc.stderr or '').strip() or proc.returncode}")
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _top(repo) -> Tuple[pathlib.Path, str]:
    """Where status rows, index entries and ``--index-info`` all name a path alike: the working tree's top, joined
    as ``git_vcs_ops`` acts on status rows (``--show-cdup`` under REPO, resolved in REPO's domain, never here), and
    REPO's prefix there, which turns a name relative to REPO into the top's."""
    from ouroboros.git_observation import host_git_env

    proc = work_domain.run(["git", "rev-parse", "--show-cdup", "--show-prefix"], cwd=str(repo), capture_output=True,
                           text=True, env=host_git_env())
    if proc.returncode:
        raise RuntimeError(f"the working tree's top is unreadable: {(proc.stderr or '').strip() or proc.returncode}")
    cdup, prefix = (proc.stdout.split("\n") + ["", ""])[:2]
    return pathlib.Path(repo) / cdup, prefix


def _status_rows(top, names: Optional[List[str]]) -> List[Tuple[str, str]]:
    """The ``git status`` rows ``(XY, path)`` of NAMES (literal, from TOP; None: the whole tree), untracked files one by
    one; it writes no index (``--no-optional-locks``). Names follow the repository's own precomposition, as its
    ``git add`` stores them."""
    from ouroboros.git_observation import host_git_env

    proc = work_domain.run(["git", "--no-optional-locks", "--literal-pathspecs", "status", "--porcelain=v1", "-z",
                            "--untracked-files=all", "--no-renames", "--", *(names or [])], cwd=str(top),
                           capture_output=True, env=host_git_env())
    if proc.returncode:
        raise RuntimeError(patch_staging._git_failure(proc))
    return [(row[:2].decode("ascii", "replace"), row[3:].decode("utf-8", "surrogateescape").rstrip("/"))
            for row in proc.stdout.split(b"\0") if len(row) > 3]


_FLAGGED = {"+skip-worktree", "+assume-unchanged"}


def _kept_conflicts(top, held, own, names, gone) -> set:
    """Of NAMES (to add) and GONE (to remove), those that would take an entry the index keeps (#3544): ``git add``
    replaces a file by a directory's files at its name and the reverse. Kept: in HELD, or flagged skip-worktree or
    assume-unchanged and not this call's OWN. Read from the index: ancestors by exact name, entries below a name."""
    names, below = sorted(names), {}
    above = {str(q) for p in names for q in pathlib.PurePosixPath(p).parents if str(q) != "."}
    for at in range(0, len(names), 200):  # argv batches, as ``patch_staging.index_entries`` reads
        for row in work_domain.run(["git", "-c", "core.precomposeunicode=false", "--literal-pathspecs", "ls-files",
                                    "-v", "-z", "--", *names[at:at + 200]], cwd=str(top), capture_output=True,
                                   check=True).stdout.split(b"\0"):
            tag, _, path = row.decode("utf-8", "surrogateescape").partition(" ")
            if path:
                below[path] = {"+assume-unchanged"} if tag.islower() else {"+skip-worktree"} if tag == "S" else set()
    found = {p: set(r) for p, r in patch_staging.index_entries(top, sorted(above | set(gone))).items()} | below
    kept = {p for p, flags in found.items() if p in held or (flags & _FLAGGED and p not in own)}
    return {p for p in names if kept & {str(q) for q in pathlib.PurePosixPath(p).parents}
            or any(k.startswith(p + "/") for k in kept)} | (set(gone) & kept)


def _index_neighbours(top, names) -> set:
    """The index entries (literal, from TOP) above or below NAMES, their own entries apart: the ones an entry written
    at a name would displace, since Git replaces a file by a directory's files at its name and the reverse. Ancestors
    by exact name, entries below a name by ``ls-files``; raises when the index cannot be read."""
    from ouroboros.git_observation import host_git_env

    names = sorted(names)
    found = set(patch_staging.index_entries(top, sorted(
        {str(q) for p in names for q in pathlib.PurePosixPath(p).parents if str(q) != "."})))
    for at in range(0, len(names), 200):  # argv batches, as ``patch_staging.index_entries`` reads
        found |= {row.decode("utf-8", "surrogateescape") for row in work_domain.run(
            ["git", "-c", "core.precomposeunicode=false", "--no-optional-locks", "--literal-pathspecs", "ls-files",
             "-z", "--", *names[at:at + 200]], cwd=str(top), capture_output=True, env=host_git_env(),
            check=True).stdout.split(b"\0") if row}
    return found - set(names)


def _wave_owns_staging(ctx: ToolContext, record_id: str) -> str:
    """What review RECORD_ID, this task's wave that left ``_own_staging_tail``, still owns of it, by the review state's
    rows under the Git lock: "open" while a row keeps custody (a late_wait: its staging is carried on and may be
    restaged), "closed" only when its one row settled uncollected as a handed-back outcome (``reviewed`` in
    ``review_only``, no custody: its staging is the index's, undone only by that wave's exact collection), else ""
    (a collected, other terminal, unknown or unreadable wave proves nothing: equal bytes are a hand's)."""
    if not record_id:
        return ""
    try:
        from ouroboros.review_state import _attempt_has_active_review_custody, load_state

        task = str(getattr(ctx, "task_id", "") or "")
        rows = [row for row in load_state(pathlib.Path(ctx.drive_root)).attempts
                if row.review_record_id == record_id and str(row.task_id or "") == task]
    except Exception:
        log.warning("review state unreadable: the carried staging of %s is not adopted", record_id, exc_info=True)
        return ""
    if any(map(_attempt_has_active_review_custody, rows)):
        return "open"
    return "closed" if len(rows) == 1 and (rows[0].status, rows[0].phase) == ("reviewed", "review_only") else ""


def _stage_own(ctx: ToolContext, paths: Optional[List[str]], staged: Dict[str, str], gone: List[str], *,
               exact: bool) -> None:
    """Stage this call's candidate without displacing a choice the index already holds (#3544), recording in
    ``ctx._staged_selection`` exactly what changed. A managed merge stages its whole resolved tree. Otherwise only
    paths whose working file differs from the index are added (an omitted selection leaves built binaries out);
    an entry already staged, unmerged, intent-to-add, skip-worktree or assume-unchanged stays as it is, except a
    selected staged deletion recreated on disk (#2417), a release carrier this call's sync rewrote, and this
    task's own staging carried from its wave still in its late_wait (``ctx._own_staging_tail``, same HEAD, unchanged
    since). A closed uncollected wave's tail stays on ``ctx`` for ``_unstage_candidate``, never restaged: a new
    subject sees its bytes as the index's choice. Git cannot tell a hand's restore and re-add of the same bytes and
    flags from the carried staging. An ``exact`` rejoin (resumed, or a collected peer whose subject did not move)
    syncs and adds nothing. Git runs from the working tree's top (``_top``) on names relative to it."""
    repo = pathlib.Path(ctx.repo_dir)
    if paths is None and _git()._authorized_managed_update_resolver(ctx):
        ctx._staged_selection = WHOLE_INDEX
        if not exact:
            from ouroboros.commit_admission import auto_sync_release_metadata_if_needed

            auto_sync_release_metadata_if_needed(ctx, repo, pathlib.Path(ctx.drive_root), None)
            _ensure_gitignore(ctx.repo_dir)
            _git().run_cmd(["git", "add", "-A"], cwd=ctx.repo_dir)
        return
    (top, prefix), head = _top(repo), _head_identity(repo)
    tail, adopted = getattr(ctx, "_own_staging_tail", None), {}
    owns = _wave_owns_staging(ctx, tail.record_id) if tail is not None and tail.head == head and tail.entries else ""
    if owns == "open":
        now = patch_staging.index_entries(top, sorted(tail.entries))
        adopted = {p: (orig, held) for p, (orig, held, _after) in tail.entries.items() if now.get(p) == held}
    record_id, closed = tail.record_id if adopted else "", tail if owns == "closed" else None
    if exact:
        ctx._staged_selection, ctx._own_staging_tail = OwnStaging(head, record_id, {
            p: (orig, held, held) for p, (orig, held) in adopted.items()}), closed
        return
    from ouroboros.commit_admission import _version_sync_due, auto_sync_release_metadata_if_needed
    from ouroboros.tools.release_sync import CARRIER_SPAN_PATHS

    carrier_paths = sorted(prefix + p for p in CARRIER_SPAN_PATHS)
    carriers = patch_staging.index_entries(top, carrier_paths)  # before the sync's own add
    if _version_sync_due(repo, paths) and (clash := _kept_conflicts(  # its native add would take them: refused first
            top, set(staged) - set(adopted), set(adopted), carrier_paths, [])):
        from ouroboros.tools.release_sync import sync_release_metadata

        if clash := sorted(clash & {prefix + p for p in sync_release_metadata(str(repo), write=False)}):
            raise RuntimeError(f"the release sync would stage {', '.join(clash)} over an entry the index keeps above "
                               "or below that name (Git replaces a file by a directory's files and the reverse); "
                               "nothing was synced or staged. Commit, unstage or rename that entry, then retry.")
    synced = [prefix + p for p in auto_sync_release_metadata_if_needed(ctx, repo, pathlib.Path(ctx.drive_root), paths)
              or []]
    if paths is None:
        _ensure_gitignore(ctx.repo_dir)
    recreated = {prefix + p for p in paths or [] if staged.get(prefix + p) == "D" and work_domain.lexists(repo / p)}
    named = None if paths is None else [prefix + p for p in paths if p not in gone]
    rows = [] if named == [] else _status_rows(top, named)
    keep = (set(staged) - set(adopted) - set(synced) - recreated) | {p for xy, p in rows if xy == " A"}
    names = {p for xy, p in rows if xy[1] != " " and p not in keep}
    if paths is None:
        names = {p for p in names if pathlib.PurePosixPath(p).suffix.lower() not in _git()._BINARY_EXTENSIONS}
    else:  # a named path in no row is unchanged, ignored or missing: Git's add answers; a flagged entry stays
        listed = {str(q) for _xy, p in rows for q in (pathlib.PurePosixPath(p), *pathlib.PurePosixPath(p).parents)}
        rowless = [p for p in named if p not in listed]
        flags = patch_staging.index_entries(top, rowless) if rowless else {}
        names |= {p for p in rowless if not {"+skip-worktree", "+assume-unchanged"} & set(flags.get(p, ()))}
    gone = [prefix + p for p in gone]
    taken = _kept_conflicts(top, keep, set(adopted) | set(synced) | recreated, names, gone)
    gone, names = [p for p in gone if p not in taken], sorted((names - taken) | set(synced))
    watched = sorted(set(names) | set(gone) | set(synced) | set(adopted))
    before = {**patch_staging.index_entries(top, watched), **{p: carriers.get(p) for p in synced if p in carrier_paths}}
    failure = None
    try:
        for args, group in ((["--literal-pathspecs", "add", "--pathspec-from-file=-", "--pathspec-file-nul"], names),
                            (["-c", "core.precomposeunicode=false", "update-index", "-z", "--force-remove", "--stdin"],
                             gone)):  # exact entries, never pathspecs: nothing below a gone one is added
            if group and (proc := patch_staging._git_paths(top, args, group)).returncode:
                raise RuntimeError(patch_staging._git_failure(proc))
    except Exception as exc:  # the record still names what did change, for the exit to undo
        failure = exc
    after = patch_staging.index_entries(top, watched)
    entries = {p: (before.get(p), before.get(p), after.get(p)) for p in watched if before.get(p) != after.get(p)}
    entries.update({p: (orig, held, after.get(p)) for p, (orig, held) in adopted.items()})
    ctx._staged_selection, ctx._own_staging_tail = OwnStaging(head, record_id, entries), closed
    if failure is not None:
        raise failure


def _unstage_candidate(ctx: ToolContext, *, collected_wave: bool = False) -> str:
    """Undo exactly this call's staging (``ctx._staged_selection``). After a managed whole-tree add the whole index
    is reset by path (``:/`` names it from any directory), which keeps a staged merge's MERGE_HEAD, MERGE_MODE and
    MERGE_MSG. An own record returns each entry it changed that still holds what this call left to its state
    before this task staged it, or, while the task's other wave that staged it stays open (its record is not the
    one this call settled), to that wave's staging, carried on. A closed wave's tail returns to HEAD only on its
    proven $0 collection (``collected_wave``: its record settled by the ledger, no author continuation); a hand that
    restaged the same bytes and flags is then undone too, which Git cannot tell apart; that collection spends the
    tail before any Git step, so whatever follows a shown outcome never clears a later hand's staging. The working
    file is never written or staged (``--refresh`` may stat it). Nothing once HEAD moved (returned as a note naming
    both), nothing a later hand changed, no earlier entry over one staged since above or below its name (the rest is
    undone, the skipped ones named in the note), and best effort: separate Git steps, never a compare-and-swap. Raises
    with what a reread shows when Git refuses (a foreign ``index.lock`` stays), or that it is unconfirmed when unread."""
    record, note, tail = getattr(ctx, "_staged_selection", None), "", getattr(ctx, "_own_staging_tail", None)
    current, same = str(getattr(ctx, "_current_review_record_id", "") or ""), None
    gathered = (collected_wave and isinstance(record, OwnStaging) and tail is not None and tail.head == record.head
                and bool(current) and tail.record_id == current and getattr(ctx, "_author_commit_source", None) is None)
    if gathered:  # one right per collection: spent before Git is asked anything
        ctx._own_staging_tail = None
    if isinstance(record, OwnStaging) and (record.entries or gathered):
        collected = bool(record.record_id) and record.record_id == current
        entries = {**({p: (orig, orig, held) for p, (orig, held, _a) in tail.entries.items()} if gathered else {}),
                   **record.entries}  # a collected tail's entry returns to HEAD (``orig``) either way
        try:  # nothing is undone from an unread HEAD or index
            if same := _head_identity(ctx.repo_dir) == record.head:
                top = _top(ctx.repo_dir)[0]
                now = patch_staging.index_entries(top, sorted(entries))
        except Exception as exc:
            raise RuntimeError(f"Reading Git before undoing this call's staging failed ({exc}); what the index holds "
                               f"of {', '.join(sorted(entries))} is unconfirmed.") from exc
    if record == WHOLE_INDEX:
        _git().run_cmd(["git", "reset", "-q", "HEAD", "--", ":/"], cwd=ctx.repo_dir)
    elif same:
        still = {p for p, (_o, _h, after) in entries.items() if now.get(p) == after}
        ours = {p: target for p in still if (target := entries[p][0 if collected else 1]) != entries[p][2]}
        skipped, restoring = {}, [p for p, e in ours.items() if e]
        try:  # never restore over an entry staged since above or below that name; the rest is undone
            foreign = _index_neighbours(top, restoring) - set(ours) if restoring else set()
        except Exception as exc:
            raise RuntimeError(f"Reading Git before undoing this call's staging failed ({exc}); what the index holds "
                               f"of {', '.join(sorted(entries))} is unconfirmed.") from exc
        for p in restoring:
            if ks := sorted(k for k in foreign if k.startswith(p + "/") or pathlib.PurePosixPath(p).is_relative_to(k)):
                skipped[p] = ks
                del ours[p]
        if skipped:
            note = ("this call's staging of " + "; ".join(f"{p} was left as it is: its earlier entry would displace "
                    f"{', '.join(ks)}, staged above or below that name since (Git replaces a file by a directory's "
                    "files at its name and the reverse)" for p, ks in sorted(skipped.items()))
                    + "; the rest of its staging was undone. Compare them before staging again.")
        if problem := patch_staging.restore_index(top, sorted(ours), {p: e for p, e in ours.items() if e}):
            try:  # only what a reread shows: Git may have written some of its steps
                now = patch_staging.index_entries(top, sorted(ours))
                stay = [p for p in sorted(ours) if now.get(p) == entries[p][2]]
                part = [p for p in sorted(ours) if now.get(p) not in (ours[p], entries[p][2])]
                seen = "; ".join(([f"the index still holds the staging of {', '.join(stay)}"] if stay else [])
                                 + ([f"{', '.join(part)} only partly returned to its earlier entry"] if part else [])
                                 ) or "a reread shows its earlier entries"
            except Exception as exc:
                seen = f"rereading the index failed ({exc}); what it holds of {', '.join(sorted(ours))} is unconfirmed"
            raise RuntimeError(f"Git refused to undo this call's staging ({problem}); {seen}; no lock was removed or "
                               "worked around.")
        kept = {p: (orig, held, held) for p, (orig, held, _after) in record.entries.items()
                if p in still and not collected and held != orig and p not in skipped}
        ctx._own_staging_tail = OwnStaging(record.head, record.record_id, kept) if kept else None if gathered else tail
    elif same is False and (left := [f"{who} {', '.join(names)}" for who, names in (
            ("its staging of", sorted(p for p, (_o, held, after) in record.entries.items() if after != held)),
            ("the collected review's staging of", sorted(tail.entries) if gathered else ())) if names]):
        note = (f"HEAD moved during this call, so {' and '.join(left)} was left in the index as it is; compare it "
                "with the new HEAD before staging again.")
    ctx._staged_selection = None
    return note


def _settle_own_staging(ctx: ToolContext, *, retain: bool, collected_wave: bool = False) -> str:
    """A call's end for its own staging: beside its still-open wave (``retain``) it stays and is carried to this
    task's next call, otherwise ``_unstage_candidate`` undoes it (``collected_wave``: and the closed wave this call
    collected). Returns what it did not undo and why, else ""; a refused undo is never retried by a later exit."""
    record = getattr(ctx, "_staged_selection", None)
    if not retain:
        try:
            return _git()._unstage_candidate(ctx, collected_wave=collected_wave) or ""
        except Exception as exc:
            log.warning("this call's own staging could not be undone: %s", exc)
            ctx._staged_selection = None
            return str(exc)
    if isinstance(record, OwnStaging) and record.entries:
        ctx._own_staging_tail = OwnStaging(record.head, str(getattr(ctx, "_current_review_record_id", "") or
                                                            record.record_id),
                                           {p: (orig, after, after) for p, (orig, _held, after) in record.entries.items()})
    ctx._staged_selection = None
    return ""


class GitLock(NamedTuple):
    """A held working-tree git lock: its file and the descriptor that keeps the kernel hold until release."""
    path: pathlib.Path
    fd: int


def _git_lock_path(ctx: ToolContext, repo_dir: Any = None) -> pathlib.Path:
    """One lock per working tree's own git directory (a linked worktree has its own): copies of the body never
    wait for each other, while one tree's index and HEAD stay serialized (audit of early stops, 06.11)."""
    repo = pathlib.Path(repo_dir or ctx.repo_dir)
    try:
        from ouroboros.work_domain import run

        git_dir = run(["git", "rev-parse", "--absolute-git-dir"], cwd=str(repo), capture_output=True,
                      text=True, timeout=30, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        git_dir = ""  # not a work tree: its own path keys the lock
    key = hashlib.sha256(os.path.realpath(git_dir or str(repo)).encode("utf-8")).hexdigest()[:16]
    return ctx.drive_path("locks") / f"git-{key}.lock"


def _git_lock_holder(lock_path: pathlib.Path) -> str:
    try:
        fields = dict(item.split("=", 1) for item in lock_path.read_text(encoding="utf-8").split() if "=" in item)
    except (OSError, ValueError):
        return "holder unknown"
    return f"task {fields.get('task', '?')}, pid {fields.get('pid', '?')}, since {fields.get('locked_at', '?')}"


def _acquire_git_lock(ctx: ToolContext, timeout_sec: int = 120, *, repo_dir: Any = None) -> GitLock:
    """Hold this working tree's git lock until ``_release_git_lock``: the descriptor keeps its kernel hold and
    its pid names a live owner, so a waiter never evicts a live holder, only a dead one (owner-aware stale)."""
    lock_path = _git_lock_path(ctx, repo_dir)
    fd = _git().acquire_exclusive_file_lock(
        lock_path,
        timeout_sec=float(timeout_sec),
        stale_sec=600.0,
        metadata=f"pid={os.getpid()} task={getattr(ctx, 'task_id', '') or '-'} locked_at={utc_now_iso()}\n",
        poll_sec=0.5,
        owner_aware_stale=True,
    )
    if fd is not None:
        return GitLock(lock_path, fd)
    raise TimeoutError(f"Git lock not acquired within {timeout_sec}s: this working tree is busy with another git step "
                       f"({_git_lock_holder(lock_path)}); nothing was staged, reviewed or committed by this call. "
                       f"Retry the same call after that step ends. Lock: {lock_path}")


def _release_git_lock(lock: Any) -> None:
    if isinstance(lock, GitLock):
        from ouroboros.platform_layer import release_exclusive_file_lock
        release_exclusive_file_lock(lock.path, lock.fd)
    elif lock is not None:  # a path-only lock of an older caller
        _git().unlink_lockfile(lock)


def _binding_repo_rel(binding: ResolvedResourceBinding) -> str:
    return binding.target_path.relative_to(binding.base_path).as_posix()


def _binding_targets_system_repo(ctx: ToolContext, binding: ResolvedResourceBinding) -> bool:
    return binding.base_path.resolve(strict=False) == _git().system_repo_dir_for(ctx).resolve(strict=False)


def network_git_bounded(args: List[str], *, cwd: Any) -> Tuple[int, str, str]:
    """``update_source._git_network_bounded`` (its bounds, environment and timeout reply) for a service repository;
    a work repository's remote, credentials and ssh are the work domain's own, so there it runs as the work domain."""
    from ouroboros import work_domain
    from supervisor.update_source import FETCH_TIMEOUT_RC, _git_network_bounded

    if not work_domain.is_work(cwd):
        return _git_network_bounded(args, cwd=cwd)
    from ouroboros.update_channels import get_managed_update_fetch_timeout_sec

    limit = float(get_managed_update_fetch_timeout_sec())
    try:
        done = work_domain.run(["git", "-c", "http.lowSpeedLimit=1024", "-c", "http.lowSpeedTime=30", *args],
                               cwd=str(cwd), capture_output=True, text=True, errors="replace", timeout=limit,
                               env={**os.environ, "LC_ALL": "C", "LANG": "C", "GIT_TERMINAL_PROMPT": "0"})
    except subprocess.TimeoutExpired:
        return FETCH_TIMEOUT_RC, "", f"git {' '.join(args[:2])} exceeded {limit:.0f}s and was terminated"
    return done.returncode, (done.stdout or "").strip(), (done.stderr or "").strip()
