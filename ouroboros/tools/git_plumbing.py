"""Low-level git plumbing shared by the git tool owners.

Runtime-mode projection, git error sanitisation, staging hygiene, the
cross-process git lock, and resolved-binding path projections live here.
The ``ouroboros/tools/git.py`` facade re-exports these definitions. Shared
helpers are read through the call-time handle ``_git()`` so the facade binding
stays the one tests monkeypatch.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import re
import stat
import subprocess
import time
import unicodedata
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from ouroboros import work_domain
from ouroboros.tool_access import ResolvedResourceBinding
from ouroboros.tools import kept_staging, patch_staging
from ouroboros.tools.registry import ToolContext
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result
from ouroboros.utils import path_for_prose, utc_now_iso

log = logging.getLogger(__name__)

def _git():
    """Read facade-owned state and test bindings at call time, not at import."""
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
    if not work_domain.lexists(gi):
        top, prefix = _top(repo_dir)
        if patch_staging.index_entries(top, [prefix + ".gitignore"]):
            return  # a worktree deletion of a tracked file is not a missing default
        _git().write_text(gi, "__pycache__/\n*.pyc\n*.pyo\n*.so\n*.dylib\n*.dll\n"
                       "*.dist-info/\nbase_library.zip\n.DS_Store\n")  # atomic (G)


def _staged_index(repo_dir) -> Dict[str, str]:
    """Every index path that differs from HEAD, rename sides apart, with its status letter. Names are read as bytes
    and decoded as ``_status_rows`` decodes them, so a name with a carriage return or invalid UTF-8 stays the name
    ``git add`` and ``--index-info`` take (text mode would turn its CR into LF and miss the staged entry, #3544). A
    staged gitlink is listed even where ``submodule.<name>.ignore=all`` would hide it from a plain diff (#5180)."""
    from ouroboros.git_observation import host_git_env

    proc = work_domain.run(["git", "--no-optional-locks", "diff", "--cached", "--no-renames", "--name-status", "-z",
                            "--ignore-submodules=none"],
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
    there, and what this call left. ``over_staged`` names the paths ``stage_working_files`` took over an entry the
    index already held outside this task's own carried staging (#5180): an exit returns them to that entry, and a later
    call keeps them unless it repeats the flag."""
    head: str
    record_id: str
    entries: Dict[str, tuple]
    over_staged: frozenset = frozenset()
    kept: frozenset = frozenset()  # the refs keeping the earlier entries this staging displaced (``kept_staging``)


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


def _status_rows(top, names: Optional[List[str]], *, exact: bool = False) -> List[Tuple[str, str]]:
    """The ``git status`` rows ``(XY, path)`` of NAMES (literal, from TOP; None: the whole tree), untracked files one by
    one; it writes no index (``--no-optional-locks``). Names follow the repository's own precomposition, as its
    ``git add`` stores a new file, except that a file the index holds under its decomposed name is that entry's own
    row, never an untracked precomposed twin (macOS). EXACT reads every name as the index and the disk spell it
    (``core.precomposeunicode=false``, as ``patch_staging.index_entries``). A submodule's moved commit is a row even
    where ``submodule.<name>.ignore=all`` would hide it."""
    from ouroboros.git_observation import host_git_env

    proc = work_domain.run(["git", *(["-c", "core.precomposeunicode=false"] if exact else []), "--no-optional-locks",
                            "--literal-pathspecs", "status", "--porcelain=v1", "-z", "--untracked-files=all",
                            "--no-renames", "--ignore-submodules=none", "--", *(names or [])], cwd=str(top),
                           capture_output=True, env=host_git_env())
    if proc.returncode:
        raise RuntimeError(patch_staging._git_failure(proc))
    rows = [(row[:2].decode("ascii", "replace"), row[3:].decode("utf-8", "surrogateescape").rstrip("/"))
            for row in proc.stdout.split(b"\0") if len(row) > 3]
    twins = {d: p for xy, p in rows if xy == "??" and (d := unicodedata.normalize("NFD", p)) != p}
    if exact or not twins:
        return rows
    indexed = {d for d in patch_staging.index_entries(top, sorted(twins)) if _same_file(top, d, twins[d])}
    return rows if not indexed else [row for row in rows if not (
        row[0] == "??" and unicodedata.normalize("NFD", row[1]) in indexed)] + _status_rows(top, sorted(indexed), exact=True)


def _same_file(top, one: str, other: str) -> bool:
    """Whether two names under TOP reach one file (a normalization-insensitive file system), never on a failed read."""
    try:
        first, second = work_domain.lstat(top / one), work_domain.lstat(top / other)
    except OSError:
        return False
    return (first.st_dev, first.st_ino) == (second.st_dev, second.st_ino)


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


def _unstaged_drift(top, staged: Dict[str, str], names) -> set:
    """Of NAMES (index paths staged against HEAD, literal from TOP), those whose staged entry is not what the working
    tree holds, so the review and the commit of the index would take other bytes than the files (#5180): a working
    file that differs from its entry or is gone (a submodule only when its commit moved) and a staged deletion whose
    name holds an untracked file again. Content decides (``git_observation.numstat_paths`` confirms a binary row by
    its bytes: a touched, byte-identical file is no difference). Unmerged entries are Git's to refuse; skip-worktree
    and assume-unchanged entries are not compared (Git compares them not), nor an ignored file left by ``git rm
    --cached`` or a directory at a deleted name. Names are read and matched as the index spells them (bytes, and
    ``core.precomposeunicode=false``: a decomposed name is no other file); it writes no index."""
    from ouroboros.git_observation import _pathspec_batches, host_git_env, numstat_paths

    def git(args) -> bytes:
        proc = work_domain.run(args, cwd=str(top), capture_output=True, env=host_git_env())
        if proc.returncode:
            raise RuntimeError(patch_staging._git_failure(proc))
        return proc.stdout

    names = sorted(p for p in names if staged.get(p) != "U")
    probe, found = ["git", "-c", "core.precomposeunicode=false", "--no-optional-locks", "diff", "--no-renames",
                    "--numstat", "-z", "--ignore-submodules=dirty", "--"], set()
    for batch in _pathspec_batches(probe, names) if names else ():  # ``:(literal)`` names within the argv budget
        found.update(numstat_paths(git([*probe, *batch]), [*probe, *batch], git))
    if deleted := [p for p in names if staged.get(p) == "D"]:
        found |= {p for xy, p in _status_rows(top, deleted, exact=True) if xy == "??"}
    return found & set(names)


def prepared_index_drift(ctx, selected) -> set:
    """Compare only the prepared paths, including selected edits that returned their index entry to HEAD."""
    from ouroboros.tools.release_sync import CARRIER_SPAN_PATHS

    repo = pathlib.Path(ctx.repo_dir)
    top, prefix = _top(repo)
    staged = _staged_index(repo)
    drift = _unstaged_drift(top, staged, selected)
    if prefix + "VERSION" in selected:
        drift -= _version_only(top, repo, prefix, drift & {prefix + p for p in CARRIER_SPAN_PATHS})
    return drift


def _named(paths) -> str:
    """PATHS as prose: a byte name or one with a control character as the exact literal ``path_for_prose`` gives it."""
    return ", ".join(map(path_for_prose, paths))


def unstaged_drift_note(repo, selected) -> str:
    """One sentence naming the staged paths of SELECTED (index paths: what a continuation of the read-back's review
    selects with paths omitted) whose working files differ from the index now (``_unstaged_drift``), else "" (also
    when Git cannot say): what the read-back of a reference shows beside its outcome. A read-back is of the reviewed
    record, whether or not the index still holds those bytes (``_read_only_why`` says that apart), so this sentence
    claims nothing about which the review read."""
    try:
        staged, top = _staged_index(repo), _top(pathlib.Path(repo))[0]
        drift = sorted(_unstaged_drift(top, staged, set(staged) & set(selected)))
    except Exception:
        log.debug("unstaged drift unreadable", exc_info=True)
        return ""
    return (f"Note: the working files of {_named(drift)} differ from what the index stages now; this read-back is of the "
            "reviewed record, not of those working files." if drift else "")


_LAND_WORKING_FILES = ("To land the working files as they are now, continue with this review_reference and an "
                       "author_disposition and repeat stage_working_files=true: it stages the files as they are at that "
                       "call, so an edit made after this review would land unreviewed.")


def unstaged_edits_sentence(ctx: ToolContext, *, settled: bool) -> str:
    """Explain which bytes the wave took and which staging this handback can restore, before the undo runs."""
    drift, outside = getattr(ctx, "_index_drift", None) or [], getattr(ctx, "_index_outside", None) or []
    forced_set = set(getattr(ctx, "_index_forced", None) or ())
    forced = [p for p in drift if p in forced_set]
    record, tail = getattr(ctx, "_staged_selection", None), getattr(ctx, "_own_staging_tail", None)
    current = str(getattr(ctx, "_current_review_record_id", "") or "")
    gathered = (settled and isinstance(record, OwnStaging) and tail is not None and tail.head == record.head
                and bool(current) and tail.record_id == current and getattr(ctx, "_author_commit_source", None) is None)
    returning, carried = set(), set()  # what this handback undoes, and which of it stood over an earlier staged version
    if settled and isinstance(record, OwnStaging):
        try:  # nothing is undone once HEAD moved (``_unstage_candidate`` says so); an unreadable HEAD proves nothing
            same_head = _head_identity(ctx.repo_dir) == record.head
        except Exception:
            same_head = False
        if same_head:
            collected = bool(record.record_id) and record.record_id == current  # what each entry returns to
            mine = {p for p, e in record.entries.items() if (e[0] if collected else e[1]) != e[2]}
            gathered_paths = {p for p, (orig, held, _after) in tail.entries.items() if orig != held} if gathered else set()
            returning = mine | gathered_paths
            carried = ((set(record.over_staged) & mine) if collected else set()) - forced_set  # the collected wave's alone
            carried |= (set(tail.over_staged) & gathered_paths) if gathered else set()
    differ = [p for p in drift if p not in forced_set and p not in returning]
    returned = [p for p in drift if p not in forced_set and p in returning and p not in carried]
    clauses = [
        (f"stage_working_files staged the working files of {_named(forced)} for this review over their earlier staged "
         "entries" + ("; this handback undoes that staging where an entry still holds it, returning the version staged "
                      "before"
                      if settled else
                      "; that staging stays for this wave's free rejoin, and repeating "
                      "stage_working_files=true takes the working files as they are at that call")
         ) if forced else "",
        (f"the working files of {_named(differ)} differ from what the index stages, so this outcome is of those staged "
         "bytes"
         ) if differ else "",
        (f"this handback returns the staging this task's earlier wave left for {_named(sorted(carried))} to the version "
         "each held before it, where the entry still is what that wave staged; working files that differ from that "
         "version are no longer staged") if carried else "",
        (f"this handback returns the staging of {_named(returned)} to what the index held before it, so a continuation "
         "without stage_working_files now stages their current working files, which this review did not read")
        if returned else "",
        f"the selected changes to {_named(outside)} are not staged" if outside else ""]
    if settled and (forced or differ or carried):
        clauses.append(_LAND_WORKING_FILES)
    return "; ".join(clause for clause in clauses if clause)


# The per-call attributes ``git_review_cycle._reset_commit_review_state`` assigns: a ``commit_reviewed`` call
# resets them itself; ``review_change._wave_context`` saves and restores every one of them around a wave.
COMMIT_REVIEW_CALL_FIELDS = (
    "last_push_succeeded", "_review_advisory", "_last_triad_models", "_last_scope_model", "_last_triad_raw_results",
    "_last_review_critical_findings", "_last_review_block_reason", "_review_override_this_call",
    "_last_review_advisory_findings", "_last_scope_raw_result", "_last_review_structured", "_review_degraded_reasons",
    "_current_review_tool_name", "_current_review_retry_key", "_current_review_record_id", "_review_reconcile_only",
    "_review_resume_pending", "_pending_review_attempt", "_review_open_peers", "_review_cyber_pending", "_review_moved_peer",
    "_review_frozen_rows", "_last_review_slot_executions", "_review_custody_lost", "_current_review_attempt_number",
    "_collect_commit_source", "_collect_commit_observed_fingerprint", "_review_collected_peer", "_review_continuation_seats",
    "_author_commit_source", "_author_commit_scope", "_author_commit_source_root", "_author_commit_decision", "_author_commit_record",
    "_commit_review_status", "_commit_preflight", "_commit_panel_buys_wave", "_commit_review_panel", "_preflight_execution", "_review_since",
    "_commit_attribution", "_tests_gate_outcome", "_commit_review_frames", "_review_dispute_input", "_review_detached_operations",
    "_staged_selection", "_staging_left", "_stage_working_files", "_index_drift", "_index_outside", "_index_forced", "_unstaged_edits_held",
)


def _wave_owns_staging(ctx: ToolContext, record_id: str) -> str:
    """The unspent right of this task's wave in this checkout: open custody, exact closed collection, or none."""
    if not record_id:
        return ""
    try:
        from ouroboros.review_state import _attempt_has_active_review_custody, load_state, make_repo_key

        task, checkout = str(getattr(ctx, "task_id", "") or ""), make_repo_key(pathlib.Path(ctx.repo_dir))
        rows = [row for row in load_state(pathlib.Path(ctx.drive_root)).attempts
                if (row.review_record_id, row.task_id, row.repo_key) == (record_id, task, checkout)]
    except Exception:
        log.warning("review state unreadable: the carried staging of %s is not adopted", record_id, exc_info=True)
        return ""
    if any(row.staging_handback_consumed for row in rows):
        return ""
    if any(map(_attempt_has_active_review_custody, rows)):
        return "open"
    return "closed" if len(rows) == 1 and (rows[0].status, rows[0].phase) == ("reviewed", "review_only") else ""


def _carried_file(ctx: ToolContext) -> Tuple[Optional[pathlib.Path], str]:
    """Where this task's drive keeps, for this checkout (its key), the staging the task carries beside a wave
    (``_own_staging_tail``), so a worker started again returns it as the one that staged it would; no path when the
    context names no task (nothing durable is shared between contexts) or no checkout."""
    digest, key = kept_staging.checkout_slot(ctx)
    try:
        return (ctx.task_drive_root() / "carried_staging" / f"{digest}.json", key) if digest else (None, "")
    except Exception:
        return None, ""


def _keep_carried(ctx: ToolContext, tail: Optional[OwnStaging]) -> str:
    """Make the task drive hold TAIL, the staging this worker carries on in this checkout after a call (none: no
    record); "" or what failed. Called where a call's staging ends, so a restarted worker carries what this one would."""
    path, key = _carried_file(ctx)
    if path is None:
        return ""
    try:
        if tail is None:
            path.unlink(missing_ok=True)
            return ""
        from ouroboros.utils import write_text_atomic

        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, json.dumps({
            "task_id": str(getattr(ctx, "task_id", "") or ""), "checkout": key, "head": tail.head,
            "record_id": tail.record_id, "entries": tail.entries, "over_staged": sorted(tail.over_staged),
            "kept": sorted(tail.kept)}))
        return ""
    except Exception as exc:
        log.warning("the task drive's record of the staging carried in %s was not updated", key, exc_info=True)
        return (f"the task's drive could not record the staging this call leaves ({exc}); a restarted worker "
                + (f"cannot return {', '.join(sorted(tail.entries))} to its earlier entry." if tail is not None else
                   "can return an earlier record only if its attempt still owns that staging.")
                + (f" Git keeps the earlier staged entries: {'; '.join(map(kept_staging.hint, sorted(tail.kept)))}."
                   if tail is not None and tail.kept else ""))


def _carried_staging(ctx: ToolContext) -> Optional[OwnStaging]:
    """The staging an earlier worker of this task left beside a wave in this checkout (``_keep_carried``), carried on
    this context as its own; read once per context (``_stage_own`` marks it), None when there is none. Nothing is
    guessed in place of a record: one that cannot be read now stops the call before anything is staged (raises, and
    the next call reads it again), and a malformed one, of which nothing can be returned, is set aside and kept."""
    if getattr(ctx, "_own_staging_read", False):
        return None
    path, key = _carried_file(ctx)
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["task_id"], data["checkout"]) != (str(getattr(ctx, "task_id", "") or ""), key):
            raise ValueError("a record of another task or checkout")
        record = lambda r: None if r is None else tuple(map(str, r))  # noqa: E731
        entries = {str(p): tuple(map(record, rows)) for p, rows in data["entries"].items()}
        if not all(len(rows) == 3 for rows in entries.values()):
            raise ValueError("an entry is not (earlier, held, left)")
        tail = OwnStaging(str(data["head"]), str(data["record_id"]), entries, frozenset(map(str, data["over_staged"])),
                          frozenset(map(str, data.get("kept") or ())))
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise RuntimeError(f"the task drive's record of the staging this task carries in this checkout cannot be read "
                           f"now ({exc}), so nothing was staged; retry the call") from exc
    except (ValueError, KeyError, TypeError, AttributeError):
        try:
            os.replace(path, path.with_suffix(".unreadable"))
        except OSError as exc:
            raise RuntimeError(f"the task drive's record of the staging this task carries in this checkout is "
                               f"malformed and could not be set aside ({exc}), so nothing was staged") from exc
        log.warning("the carried staging record %s was malformed; it is kept as %s and nothing of it is returned",
                    path, path.with_suffix(".unreadable"), exc_info=True)
        return None
    ctx._own_staging_tail = tail
    return tail


class StagingHandbackUnavailable(RuntimeError):
    """The existing attempt could not confirm its one-way staging handback."""


def _spend_carried(ctx: ToolContext, record_id: str) -> bool:
    """Claim the one terminal undo on the exact attempt before Git. Removing the carried file is only cleanup."""
    from ouroboros.review_state import ReviewStateMutation, make_repo_key, update_state

    task, checkout = str(ctx.task_id), make_repo_key(pathlib.Path(ctx.repo_dir))

    def spend(state):
        rows = [row for row in state.attempts
                if (row.review_record_id, row.task_id, row.repo_key) == (record_id, task, checkout)]
        if not rows:
            raise StagingHandbackUnavailable(f"No matching attempt could confirm the staging handback for {record_id}")
        if any(row.staging_handback_consumed for row in rows):
            return ReviewStateMutation(False, changed=False)
        for row in rows:
            row.staging_handback_consumed = True
        return ReviewStateMutation(True, changed=True)

    try:
        return update_state(pathlib.Path(ctx.drive_root), spend)
    except (OSError, ValueError) as exc:
        raise StagingHandbackUnavailable(f"Could not confirm the staging handback for {record_id}: {exc}") from exc


def _stage_own(ctx: ToolContext, paths: Optional[List[str]], staged: Dict[str, str], gone: List[str], *,
               exact: bool) -> None:
    """Record one selection from the worktree top (DEVELOPMENT 08). An exact rejoin stages nothing.

    Adopt unchanged entries only from this task's open wave at the same HEAD. A closed wave gets one handback
    on collection, never restaging. A forced replacement of manual staging stays until explicitly taken again.
    Check drift and keep originals in Git before any write, including sync. Version-only drift on kept carriers
    and synced carriers on unflagged continuations take just the version projection. The flag takes differing
    entries and exact reviewed deletions despite binary filters, never a kept neighbour. Remove missing entries
    and those replaced by plain directories by exact name, never by pathspec."""
    repo = pathlib.Path(ctx.repo_dir)
    ctx._unstaged_edits_held, ctx._index_forced = False, []  # this call's, whichever way it returns
    if paths is None and _git()._authorized_managed_update_resolver(ctx):
        ctx._staged_selection = WHOLE_INDEX
        if not exact:
            from ouroboros.commit_admission import auto_sync_release_metadata_if_needed

            auto_sync_release_metadata_if_needed(ctx, repo, pathlib.Path(ctx.drive_root), None)
            _ensure_gitignore(ctx.repo_dir)
            _git().run_cmd(["git", "add", "-A"], cwd=ctx.repo_dir)
        return
    from ouroboros.commit_admission import _version_sync_due
    from ouroboros.tools.release_sync import CARRIER_SPAN_PATHS

    (top, prefix), head = _top(repo), _head_identity(repo)
    first_look = not getattr(ctx, "_own_staging_read", False)
    tail, adopted = getattr(ctx, "_own_staging_tail", None) or _carried_staging(ctx), {}  # a restarted worker's too
    ctx._own_staging_read = True  # from here this context's own record is the task's (``_keep_carried`` mirrors it)
    owns = _wave_owns_staging(ctx, tail.record_id) if tail is not None and tail.head == head and tail.entries else ""
    if first_look:  # once per worker: what an earlier one replaced and did not return (a restart, a refused undo)
        try:
            ctx._kept_unresolved = kept_staging.unresolved(ctx, top, head, tail if owns else None)
        except Exception:
            log.warning("this task's kept staging refs could not be read", exc_info=True)
    if owns == "open":
        now = patch_staging.index_entries(top, sorted(tail.entries))
        adopted = {p: (orig, held) for p, (orig, held, _after) in tail.entries.items() if now.get(p) == held}
    record_id, closed = tail.record_id if adopted else "", tail if owns == "closed" else None
    recreated = {prefix + p for p in paths or [] if staged.get(prefix + p) == "D" and work_domain.lexists(repo / p)}
    binary = lambda p: pathlib.PurePosixPath(p).suffix.lower() in _git()._BINARY_EXTENSIONS  # noqa: E731
    named = None if paths is None else [prefix + p for p in paths if p not in gone]
    kept_own = {p for p in adopted if exact or (binary(p) if named is None else p not in named)}  # not re-added
    carrier_paths = sorted(prefix + p for p in CARRIER_SPAN_PATHS)
    due = not exact and _version_sync_due(repo, paths)
    flag = getattr(ctx, "_stage_working_files", False) is True
    continuation = getattr(ctx, "_author_commit_source", None) is not None
    carried_flagged = {p for p in adopted if p in tail.over_staged}  # what that wave forced over a staged version
    try:
        gone_now = flag or not continuation  # the working state is this call's: the exact entries the flag may remove
        drift = _unstaged_drift(top, staged, (set(staged) - set(adopted) - recreated - ({prefix + p for p in gone} if gone_now else set()))
                                | kept_own | carried_flagged)
        versioned = _version_only(top, repo, prefix, drift & set(carrier_paths)) if due else set()
        drift -= versioned
    except Exception:
        if not exact:
            raise
        drift, versioned = set(), set()  # a rejoin never depends on this note
    ctx._index_drift, ctx._index_outside = sorted(drift), []

    def chosen(p: str, replaced: set) -> bool:  # below an entry of REPLACED now a directory: only where named itself
        return named is None or p in named or not replaced & {str(q) for q in pathlib.PurePosixPath(p).parents}

    if exact or (drift and not flag):  # a continuation without the flag is refused like a new wave (#5180)
        ctx._unstaged_edits_held = not exact  # nothing synced or staged: the cycle refuses or only collects
        if ctx._unstaged_edits_held and named != []:  # the selection's other unstaged changes: outside the subject too
            ctx._index_outside = sorted(p for xy, p in _status_rows(top, named) if xy[1] != " " and p not in staged
                                        and chosen(p, drift) and not (named is None and binary(p)))
        ctx._staged_selection, ctx._own_staging_tail = OwnStaging(head, record_id, {
            p: (orig, held, held) for p, (orig, held) in adopted.items()}, frozenset(carried_flagged),
            tail.kept if adopted else frozenset()), closed
        return
    from ouroboros.tools.review_collection import _directories_without_entry

    forced = (drift | {prefix + p for p in gone}) if flag else set()  # the flag honours a reviewed deletion too
    preserved = carried_flagged - forced  # what an unflagged continuation keeps as the source wave left it
    folded = set(_directories_without_entry(top, sorted(forced))) if forced else set()
    if forced and (clash := _kept_conflicts(top, set(staged) - set(adopted) - forced - recreated,
                                            set(adopted) | forced | recreated, forced - folded, sorted(folded))):
        raise RuntimeError(f"stage_working_files would stage {_named(sorted(clash))} over an entry the index keeps "
                           "above or below that name (Git replaces a file by a directory's files and the reverse); "
                           "nothing was synced or staged. Commit, unstage or rename that entry, then retry.")
    from ouroboros.commit_admission import auto_sync_release_metadata_if_needed

    # Kept carriers take only the version projection: the sync's whole-file add would take their working edits.
    projected = versioned & set(carrier_paths) if due else set()
    first = set(carrier_paths) | forced | set(adopted)
    carriers = patch_staging.index_entries(top, sorted(first))  # before the sync's own add: what an exit returns to
    if due and (clash := _kept_conflicts(  # its native add would take them, a forced entry too: refused first
            top, set(staged) - set(adopted), set(adopted), carrier_paths, [])):
        from ouroboros.tools.release_sync import sync_release_metadata

        if clash := sorted(clash & {prefix + p for p in sync_release_metadata(str(repo), write=False)}):
            raise RuntimeError(f"the release sync would stage {', '.join(clash)} over an entry the index keeps above "
                               "or below that name (Git replaces a file by a directory's files and the reverse); "
                               "nothing was synced or staged. Commit, unstage or rename that entry, then retry.")
    # The first index write is the sync's own add: what it or this call may replace, HEAD not holding it, is kept first.
    originals = {p: carriers.get(p) for p in (forced | (set(carrier_paths) if due else set())) - set(adopted)
                 if staged.get(p)} | dict.fromkeys(recreated - set(adopted))  # a recreated staged deletion: re-added
    kept = kept_staging.keep(ctx, top, originals) | (tail.kept if adopted else frozenset())
    synced = [prefix + p for p in auto_sync_release_metadata_if_needed(ctx, repo, pathlib.Path(ctx.drive_root), paths)
              or []]
    if paths is None and prefix + ".gitignore" not in staged:  # a staged choice of it, its absence too, stays
        _ensure_gitignore(ctx.repo_dir)
    rows = [] if named == [] else _status_rows(top, named)
    keep = ((set(staged) - set(adopted) - set(synced) - recreated - forced) | {p for xy, p in rows if xy == " A"}
            | preserved)
    names = {p for xy, p in rows if xy[1] != " " and p not in keep and p not in folded and p not in projected}
    if paths is None:
        names = {p for p in names if not binary(p)}
    else:  # a named path in no row is unchanged, ignored or missing: Git's add answers; a flagged entry stays
        listed = {str(q) for _xy, p in rows for q in (pathlib.PurePosixPath(p), *pathlib.PurePosixPath(p).parents)}
        rowless = [p for p in named if p not in listed]
        flags = patch_staging.index_entries(top, rowless) if rowless else {}
        names |= {p for p in rowless if not {"+skip-worktree", "+assume-unchanged"} & set(flags.get(p, ()))
                  and p not in preserved}
    names |= forced - folded  # the author's choice of the working state, past the binary filter (a submodule by its commit)
    names = {p for p in names if chosen(p, folded)}  # a forced entry now a directory: removed, contents only if named
    # A name with no file of its own (missing, or beyond a symbolic link, whose pathspec ``git add`` refuses): its
    # exact entry goes, never a pathspec.
    absent = [p for p in names if patch_staging.beyond_symlink(top, p) or not work_domain.lexists(top / p)]
    removed = set(patch_staging.index_entries(top, absent)) if absent else set()
    names -= removed
    gone = [prefix + p for p in gone] + sorted((folded | removed) - {prefix + p for p in gone})
    taken = _kept_conflicts(top, keep, set(adopted) | set(synced) | recreated | forced, names, gone)
    gone, names = [p for p in gone if p not in taken], sorted((names - taken) | set(synced))
    watched = sorted(set(names) | set(gone) | set(synced) | set(adopted) | forced | projected)
    before = {**patch_staging.index_entries(top, watched), **{p: carriers.get(p) for p in watched if p in first}}
    # Git 2.54+ can silently skip an indexed submodule set to ignore=all. Force only the selected gitlinks.
    gitlinks = {p for p in names if before.get(p) and before[p][0].startswith("160000 ")}
    add = ["--literal-pathspecs", "add", "--pathspec-from-file=-", "--pathspec-file-nul"]
    failure = None
    try:
        for args, group in ((add, [p for p in names if p not in gitlinks]), ([*add, "--update", "--force"], sorted(gitlinks)),
                            (["-c", "core.precomposeunicode=false", "update-index", "-z", "--force-remove", "--stdin"],
                             gone)):  # exact entries, never pathspecs: nothing below a gone one is added
            if group and (proc := patch_staging._git_paths(top, args, group)).returncode:
                raise RuntimeError(patch_staging._git_failure(proc))
        if projected or (due and continuation and not flag):  # a continuation never takes a carrier's working edits
            _project_staged(top, repo, prefix, sorted(projected | ((set(synced) - forced) if continuation and not flag
                                                                   else set())), {p: carriers.get(p) for p in projected})
    except Exception as exc:  # the record still names what did change, for the exit to undo
        failure = exc
    after = patch_staging.index_entries(top, watched)
    ctx._index_forced = sorted(p for p in forced if before.get(p) != after.get(p))
    entries = {p: (before.get(p), before.get(p), after.get(p)) for p in watched if before.get(p) != after.get(p)}
    entries.update({p: (orig, held_, after.get(p)) for p, (orig, held_) in adopted.items()})
    over = frozenset(p for p in forced if p in set(staged) - set(adopted)) | carried_flagged  # flagged over staging
    try:  # best effort: a failed read keeps every ref, never a second failure after staging
        held = {**patch_staging.index_entries(top, sorted(originals)), **after} if kept else {}
        unchanged = {kept_staging.name(kept_staging.prefix(ctx), p, r) for p, r in originals.items()
                     if held.get(p) == r} & kept
    except Exception:
        unchanged = set()
    kept_staging.release(top, unchanged)  # the index still holds those entries
    ctx._staged_selection, ctx._own_staging_tail = OwnStaging(head, record_id, entries, over, kept - unchanged), closed
    if failure is not None:
        raise failure


def _blob_text(top, record) -> Optional[str]:
    """The UTF-8 text of an index record's blob (``patch_staging.index_entries``), None for no regular-file entry or
    other bytes."""
    if not record or len(record) < 1 or not record[0].startswith("100"):
        return None
    from ouroboros.git_observation import host_git_env

    proc = work_domain.run(["git", "cat-file", "blob", record[0].split()[1]], cwd=str(top), capture_output=True,
                           env=host_git_env())
    if proc.returncode:
        raise RuntimeError(patch_staging._git_failure(proc))
    try:
        return proc.stdout.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _synced_texts(repo, prefix: str, texts: Dict[str, str], version: str = "") -> Dict[str, str]:
    """TEXTS (carrier path from the top -> text) as REPO's release sync would write them (VERSION: VERSION's text,
    else the working file's), read only (``release_sync.sync_release_metadata(texts=...)``)."""
    from ouroboros.tools.release_sync import sync_release_metadata

    own = {p[len(prefix):]: text for p, text in texts.items()}
    sync_release_metadata(str(repo), texts=own, version=version)
    return {prefix + p: text for p, text in own.items()}


def _version_only(top, repo, prefix: str, carriers: set) -> set:
    """Of CARRIERS (staged carrier entries whose working files differ), those the due release sync makes equal: Git
    would stage the working file as a regular file of the staged entry's mode (``core.filemode``) whose clean,
    normalized text projects to the staged text's projection, so the difference is the version projection itself (a
    wave that synced the file and returned its staging leaves exactly that). A link or a file beyond one, another mode,
    a clean conversion other than Git's own line-ending one (checked by blob id), unreadable or other bytes: not equal.
    It writes no object."""
    if not carriers:
        return set()
    from ouroboros.git_observation import host_git_env

    def blob(*args: str, data: bytes) -> bytes:  # ``hash-object`` without -w: the id only
        return work_domain.run(["git", "hash-object", *args, "--stdin"], cwd=str(top), input=data, capture_output=True,
                               env=host_git_env(), check=True).stdout.strip()

    filemode = work_domain.run(["git", "config", "--type=bool", "--get", "core.filemode"], cwd=str(top),
                               capture_output=True, env=host_git_env()).stdout.strip() != b"false"  # unset: true
    entries, found = patch_staging.index_entries(top, sorted(carriers)), set()
    for p in sorted(carriers):
        try:
            record, info = entries.get(p), work_domain.lstat(top / p)
            if (not record or not stat.S_ISREG(info.st_mode) or patch_staging.beyond_symlink(top, p) or filemode
                    and record[0].split()[0] != ("100755" if info.st_mode & stat.S_IXUSR else "100644")):
                continue
            raw = (top / p).read_bytes()
            clean = blob(f"--path={p}", data=raw)  # what ``git add`` would stage
            text = next(t for t in (raw, raw.replace(b"\r\n", b"\n")) if blob("--no-filters", data=t) == clean)
            staged_text = _blob_text(top, record)
            if staged_text is not None and _synced_texts(repo, prefix, {p: staged_text}) == _synced_texts(
                    repo, prefix, {p: text.decode("utf-8")}):
                found.add(p)
        except (OSError, StopIteration, UnicodeDecodeError, ValueError, RuntimeError, subprocess.CalledProcessError):
            continue
    return found


def _project_staged(top, repo, prefix: str, carriers: List[str], kept: Dict[str, Any]) -> None:
    """Write into the index each of CARRIERS projected to the staged VERSION: a KEPT one (path -> its index record
    before this call) from that staged version, so its working edits stay unstaged (one with no entry stays deleted,
    one with no readable text stays as it was), any other from what the index holds now; the mode stays. Without a
    staged VERSION text only the kept ones are restored."""
    from ouroboros.git_observation import host_git_env

    def git(*args: str, stdin: bytes = b"") -> str:
        return work_domain.run(["git", "-c", "core.precomposeunicode=false", *args], cwd=str(top), input=stdin,
                               capture_output=True, env=host_git_env(), check=True).stdout.decode("ascii").strip()

    version = _blob_text(top, patch_staging.index_entries(top, [prefix + "VERSION"]).get(prefix + "VERSION"))
    now = patch_staging.index_entries(top, carriers)
    for p in carriers:
        record = kept[p] if p in kept else now.get(p)
        if not record:
            if p in kept:
                git("update-index", "--force-remove", "--", p)
            continue
        mode, sha = record[0].split()[:2]
        text = _blob_text(top, record) if version is not None else None
        if text is not None and (target := _synced_texts(repo, prefix, {p: text}, version)[p]) != text:
            sha = git("hash-object", "-w", "--stdin", stdin=target.encode("utf-8"))
        elif p not in kept:
            continue
        git("update-index", "--cacheinfo", f"{mode},{sha},{p}")


def unstaged_edits_refusal(ctx: ToolContext, commit_message: str, commit_start: float, *,
                           review_only: bool = False) -> Dict[str, Any]:
    """The $0 refusal of a call over staged entries whose working files differ (``_stage_own`` held the call): a new
    wave, or an author continuation that would land those staged bytes while its tests read the working files.
    Recorded as a blocked preflight attempt, nothing synced, staged, tested or bought; an open wave keeps its rows.
    It names the selection's other unstaged changes too, and a way this caller can take: ``stage_working_files``
    for a commit (a continuation: that flag, or working files that match the staged versions first), staging by hand
    for a ``review_only`` cycle, which has no such argument."""
    outside = getattr(ctx, "_index_outside", None) or []
    continuation = getattr(ctx, "_author_commit_source", None) is not None
    left_out = (f" The selected changes to {_named(outside)} are not staged either, so "
                + ("this commit would leave them out too." if continuation else
                   "that review would leave them out too.") if outside else "")
    way = ("To review the working files, stage them yourself (git add exactly these paths"
           + (" and those selected changes" if outside else "") + ") and run the review again"
           if review_only else
           "To review and commit the working files, repeat this call with stage_working_files=true: it stages exactly "
           "these paths from the working tree, deletions included, in place of their staged versions for this review "
           "alone (a settled handback restores the earlier versions where the index still allows it)" + (
               ", and stages the selection's other changes as an ordinary call stages them" if outside else ""))
    if continuation and not review_only:
        way = ("To commit the working files, repeat this call with stage_working_files=true: it stages exactly these "
               "paths from the working tree, deletions included, in place of their staged versions for this call "
               "alone" + (", and stages the selection's other changes as an ordinary call stages them" if outside else "")
               + ". To commit the staged versions instead, make the working files match them first (keep a copy of "
               "the newer edits, deletions included, and restore it after), then repeat this call without the flag")
    message = (f"⚠️ GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED: the index already stages {_named(ctx._index_drift)}, and the "
               "working files differ from those staged entries, so " + (
                   "this continuation would commit those staged bytes while its pre-commit tests read the working "
                   "files, not the committed versions."
                   if continuation else
                   "a review would read the staged bytes and the commit would land them, not these edits.")
               + f"{left_out} Nothing was synced, staged, tested or reviewed and no review was bought; the index and "
               f"files are unchanged. {way}." + (
                   "" if continuation and not review_only else
                   " To keep the staged version, make the working files match it first."))
    ctx._review_reconcile_only = False
    if not getattr(ctx, "_review_resume_pending", False):
        _git()._record_commit_attempt(ctx, commit_message, "blocked", block_reason="unstaged_worktree_edits",
                                      block_details=message, duration_sec=time.time() - commit_start,
                                      phase="preflight")
    return {"status": "blocked", "block_reason": "unstaged_worktree_edits", "message": _publish_tool_result(
        ctx, ToolResult(status="blocked", code="LEGACY_BLOCKED", text=message))}


def _unstage_candidate(ctx: ToolContext, *, collected_wave: bool = False) -> str:
    """Undo this call's staging while it still matches. A whole-tree path reset preserves merge metadata.

    Default to each entry's held version, which may belong to a different open wave. Only an exact collection of this
    task's wave may return its original entry, spending that right before Git (even if the bytes were restaged by hand,
    which Git cannot distinguish). Never touch working files, follow a moved HEAD, or displace a later neighbour.
    Separate Git operations are best effort, not compare-and-swap; a refused or unreadable undo says what remains."""
    record, note, tail = getattr(ctx, "_staged_selection", None), "", getattr(ctx, "_own_staging_tail", None)
    current, same, refs = str(getattr(ctx, "_current_review_record_id", "") or ""), None, frozenset()
    gathered = (collected_wave and isinstance(record, OwnStaging) and tail is not None and tail.head == record.head
                and bool(current) and tail.record_id == current and getattr(ctx, "_author_commit_source", None) is None)
    collected = isinstance(record, OwnStaging) and bool(record.record_id) and record.record_id == current
    if gathered or collected:
        if not _spend_carried(ctx, current):
            gathered = collected = False  # still undo changes from this call, never return the earlier wave twice
        ctx._own_staging_tail = None  # after the attempt write, not on an uncertain claim
    if isinstance(record, OwnStaging) and (record.entries or gathered):
        entries = {**({p: (orig, orig, held) for p, (orig, held, _a) in tail.entries.items()} if gathered else {}),
                   **record.entries}  # a collected tail's entry returns to what preceded the task's staging (``orig``)
        try:  # nothing is undone from an unread HEAD or index
            if same := _head_identity(ctx.repo_dir) == record.head:
                top = _top(ctx.repo_dir)[0]
                now = patch_staging.index_entries(top, sorted(entries))
        except Exception as exc:
            raise RuntimeError(f"Reading Git before undoing this call's staging failed ({exc}); what the index holds "
                               f"of {', '.join(sorted(entries))} is unconfirmed.") from exc
        refs = record.kept | (tail.kept if gathered else frozenset())  # the earlier entries Git keeps (``kept_staging``)

    def kept_of(paths) -> str:  # where Git keeps the earlier entries of PATHS this undo did not return: never replayed
        try:
            return kept_staging.note(ctx, top if same else _top(ctx.repo_dir)[0], {p: entries[p][0] for p in paths}) if refs else ""
        except Exception:
            return ""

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
            where = kept_of(sorted(ours))
            raise RuntimeError(f"Git refused to undo this call's staging ({problem}); {seen}; no lock was removed or "
                               "worked around." + (f" {where[0].upper()}{where[1:]}." if where else ""))
        returned = {kept_staging.name(kept_staging.prefix(ctx), p, ours[p]) for p in ours} & refs if refs else set()
        kept_staging.release(top, returned)  # the index holds those entries again
        if where := kept_of(sorted(p for p in entries if (p not in still or p in skipped) and now.get(p) != entries[p][0])):
            note = f"{note} {where[0].upper()}{where[1:]}; the index holds something else there now.".strip()
        kept = {p: (orig, held, held) for p, (orig, held, _after) in record.entries.items()
                if p in still and not collected and held != orig and p not in skipped}
        ctx._own_staging_tail = (OwnStaging(record.head, record.record_id, kept, record.over_staged & set(kept),
                                            record.kept - returned) if kept else None if gathered else tail)
    elif same is False and (left := [f"{who} {', '.join(names)}" for who, names in (
            ("its staging of", sorted(p for p, (orig, held, after) in record.entries.items()
                                     if (orig if collected else held) != after)),
            ("the collected review's staging of", sorted(tail.entries) if gathered else ())) if names]):
        note = (f"HEAD moved during this call, so {' and '.join(left)} was left in the index as it is; compare it "
                "with the new HEAD before staging again." + (f" {where[0].upper()}{where[1:]}." if (
                    where := kept_of(sorted(entries))) else ""))
    ctx._staged_selection = None
    if isinstance(record, OwnStaging) and (unkept := _keep_carried(ctx, getattr(ctx, "_own_staging_tail", None))):
        note = f"{note} {unkept}".strip()
    return note


def _settle_own_staging(ctx: ToolContext, *, retain: bool, collected_wave: bool = False) -> str:
    """A call's end for its own staging: beside its still-open wave (``retain``) it stays and is carried to this
    task's next call, otherwise ``_unstage_candidate`` undoes it (``collected_wave``: and the closed wave this call
    collected). Either way the task's drive then holds what is carried (``_keep_carried``), for a restarted worker.
    Returns what it did not undo and why, else ""; a refused undo is never retried by a later exit."""
    record = getattr(ctx, "_staged_selection", None)
    earlier = ""
    if record is not None:
        earlier = "; ".join(getattr(ctx, "_kept_unresolved", {}).values())  # an earlier worker's refs (``_stage_own``)
        ctx._kept_unresolved = {}
    if not retain:
        try:
            left = _git()._unstage_candidate(ctx, collected_wave=collected_wave) or ""
        except Exception as exc:
            log.warning("this call's own staging could not be undone: %s", exc)
            ctx._staged_selection = None
            if collected_wave and isinstance(exc, StagingHandbackUnavailable):
                raise  # a final collection would falsely say that no later call can undo the original staging
            left = str(exc)
        return "; ".join(part for part in (left, earlier) if part)
    dropped = ""
    if isinstance(record, OwnStaging) and record.entries:
        prior = getattr(ctx, "_own_staging_tail", None)
        ctx._own_staging_tail = OwnStaging(record.head, str(getattr(ctx, "_current_review_record_id", "") or
                                                            record.record_id),
                                           {p: (orig, after, after) for p, (orig, _held, after) in record.entries.items()},
                                           record.over_staged, record.kept)
        if prior is not None and prior.kept - record.kept:  # a closed wave's staging no exact collection returns now
            try:
                dropped = kept_staging.note(ctx, _top(ctx.repo_dir)[0], {p: orig for p, (orig, _h, _a) in prior.entries.items()
                                                                  if p not in record.entries})
            except Exception:
                dropped = ""
    ctx._staged_selection = None
    unkept = _keep_carried(ctx, getattr(ctx, "_own_staging_tail", None)) if isinstance(record, OwnStaging) else ""
    return "; ".join(part for part in (unkept, dropped, earlier) if part)


def finish_kept_staging(ctx, selection, *, fingerprint="", confirmed=False) -> str:
    """Dispose only known refs replaced by the verified landing; name any the call cannot release."""
    if not isinstance(selection, OwnStaging):
        return ""
    tail = kept_staging.landing_tail(ctx, selection.head, fingerprint)
    left, failure, cleanup = selection.kept | (tail.kept if tail else frozenset()), "", ""
    claims = {record.record_id for record in (selection, tail) if record and record.record_id}
    if confirmed and (left or claims):
        try:
            for record_id in sorted(claims):
                _spend_carried(ctx, record_id)
            if left:
                superseded = left & kept_staging.superseded_refs(ctx, selection, tail)
                if not (failure := kept_staging.release(_top(ctx.repo_dir)[0], superseded)):
                    left -= superseded
                    if notices := getattr(ctx, "_kept_unresolved", None):
                        for ref in superseded:
                            notices.pop(ref, None)
        except Exception as exc:
            failure = str(exc)
        if not (failure or left) and claims and getattr(ctx, "_own_staging_tail", None) is tail:
            ctx._own_staging_tail = None
            cleanup = _keep_carried(ctx, None)
    warning = (f"Git keeps the earlier staged entries{f' (cleanup unconfirmed: {failure})' if failure else ''}: "
               + "; ".join(map(kept_staging.hint, sorted(left))) + ".") if left else failure
    return " ".join(filter(None, (warning, cleanup)))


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
