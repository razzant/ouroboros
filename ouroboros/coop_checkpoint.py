"""Commits what helpers left uncommitted in a folder the host made, once the task tree is quiet.

When the ROOT of a task tree finalizes, any DIRTY host-minted genesis/coop tree its
children built in gets a local checkpoint commit, so cooperative work becomes durable
git history instead of an uncommitted pile a later crash/cleanup could lose.

Boundaries (BIBLE "Leaking secrets: nowhere" + owner-folder ownership):
- ONLY trees under the subagent-projects root (host-minted); an owner-attached folder
  is NEVER auto-committed. A folder a Project holds as attached (its ``working_dir``,
  the registry read strictly) is never auto-committed even when it lies under that
  root (#6668 defect 1), and an unreadable registry — an owner that cannot be read —
  commits nothing (fail-closed).
- Credential policy is shared with workspace capture; PEM observations remain
  advisory in effective Cyber mode and otherwise cause disclosed unstaging.
- Skipped while the tree still has live tasks; fail-soft per root; never raises.
"""
from __future__ import annotations

import pathlib
import subprocess
from typing import Any, Dict, List, Sequence

from ouroboros.workspace_patch_rules import _sensitive_untracked_reason
from ouroboros.workspace_patch_capture import pem_capture_refusal

def _run_git(cmd: Sequence[str], cwd: pathlib.Path, *, names: str | None = None) -> "subprocess.CompletedProcess[str]":
    """Bounded git call returning the full CompletedProcess (checkpoint-commit path), with file ``names`` on its input.
    Bytes on the pipe: a text pipe turns a carriage return in a file's name into a line feed.
    A timeout/spawn failure returns a synthetic rc=124 result — callers treat any
    non-zero rc as a fail-soft skip, so this never raises."""
    from ouroboros.git_observation import host_git_env
    try:
        done = subprocess.run(list(cmd), cwd=str(cwd), input=None if names is None else names.encode("utf-8", "surrogateescape"),
                              capture_output=True, timeout=60, env=host_git_env())
        return subprocess.CompletedProcess(done.args, done.returncode, *(
            raw.decode("utf-8", "surrogateescape") for raw in (done.stdout, done.stderr)))
    except Exception as exc:  # noqa: BLE001 — includes TimeoutExpired
        return subprocess.CompletedProcess(list(cmd), 124, stdout="", stderr=f"{type(exc).__name__}: {exc}")


_INTERRUPTED_GIT_MARKERS = {
    "MERGE_HEAD": "merge_in_progress",
    "CHERRY_PICK_HEAD": "cherry_pick_in_progress",
    "REVERT_HEAD": "revert_in_progress",
    "rebase-merge": "rebase_in_progress",
    "rebase-apply": "rebase_in_progress",
}


def _interrupted_git_operation(root: pathlib.Path) -> str:
    """Name the git operation ``root`` is halfway through, or "" when none is.

    A merge, rebase, cherry-pick or revert in flight is a state its owner is
    mid-way through, not an uncommitted pile: `git add -A` + commit consumes
    MERGE_HEAD and bakes a half-resolved tree into history as a checkpoint.
    The git dir is asked of git rather than assumed to be ``root/.git`` — a
    coop tree can be a worktree whose ``.git`` is a file."""
    probe = _run_git(["git", "rev-parse", "--absolute-git-dir"], root)
    git_dir = pathlib.Path((probe.stdout or "").strip()) if probe.returncode == 0 else root / ".git"
    for marker, operation in _INTERRUPTED_GIT_MARKERS.items():
        if (git_dir / marker).exists():
            return operation
    return ""


def _folder_held_attached(rows: Sequence[Dict[str, Any]], candidate: pathlib.Path) -> bool:
    """True when a Project holds ``candidate`` as its attached folder — its own
    ``working_dir``, or a folder above it (#6668 defect 1): the owner's territory,
    whose history the checkpoint never commits, even when the folder lies under
    the subagent-projects root and a child was granted write to it. ``rows`` is
    the caller's strict registry read; ``folder_owner`` matches the folder against
    every attached ``working_dir``. An address that cannot be matched is held:
    the checkpoint fails closed over a folder whose owner it cannot read."""
    from ouroboros import project_facts

    try:
        owner = project_facts.folder_owner(rows, str(candidate))
    except Exception:  # noqa: BLE001 — an unreadable address owns the doubt, never the commit
        return True
    return owner["status"] != "no_match"


def _task_tree_coop_roots(drive_root: pathlib.Path, root_task_id: str) -> List[pathlib.Path]:
    """Unique host-minted genesis/coop tree roots this task tree's children were
    GRANTED WRITE to - read from the children's durable results (the constraint's
    ``write_root`` under the subagent-projects root). NEVER an owner-attached
    folder: only paths inside ``get_subagent_projects_root()`` qualify (the
    checkpoint-commit boundary), AND no Project holds the folder (or one above
    it) as attached (#6668 defect 1): a repository the owner attached that
    happens to live under the root got the owner's half-done edits and staging
    committed by ``git add -A``. The registry is read strictly once per call;
    when the owner of the folder cannot be read, nothing qualifies.

    A child qualifies a tree only through mutative authority: a readonly child
    carries a ``workspace_root`` too, and qualifying on it made a read-only
    research task auto-commit a pre-existing dirty tree it never wrote to
    (observed live 2026-08-30) - misattributed provenance over the owner's own
    uncommitted work. Bare ``workspace_root`` therefore never qualifies, and a
    readonly-mode child never qualifies regardless of fields."""
    from ouroboros.config import get_subagent_projects_root
    from ouroboros.headless import task_is_readonly_subagent
    from ouroboros.launch_roots import WorkRootUnavailable
    from ouroboros.project_folders import FolderQuery, folder_candidates
    from ouroboros.task_status import find_child_tasks
    from ouroboros.tool_access import path_is_relative_to

    out: List[pathlib.Path] = []
    try:
        projects_root = pathlib.Path(get_subagent_projects_root()).expanduser().resolve(strict=False)
    except WorkRootUnavailable:  # an undecided default root qualifies no tree for a commit
        return out
    try:
        children = find_child_tasks(
            pathlib.Path(drive_root), parent_task_id=str(root_task_id), root_task_id=str(root_task_id)
        )
    except Exception:
        return out
    registry_rows: List[Dict[str, Any]] | None = None  # the strict read, once, on the first candidate
    for child in children:
        if task_is_readonly_subagent(child):
            continue
        constraint = child.get("task_constraint") if isinstance(child.get("task_constraint"), dict) else {}
        text = str(constraint.get("write_root") or "").strip()
        if not text:
            continue
        try:
            candidate = pathlib.Path(text).expanduser().resolve(strict=False)
        except (OSError, ValueError):
            continue
        if not path_is_relative_to(candidate, projects_root):
            continue
        if registry_rows is None:
            try:
                registry_rows, _present = folder_candidates(
                    drive_root, FolderQuery(str(projects_root), include_closed=True))
            except Exception:  # noqa: BLE001 — #6668 defect 1: the owner of the folder
                # cannot be read, so no tree is proven host-minted: fail closed,
                # commit nothing rather than gamble the owner's unfinished edits.
                return out
        if _folder_held_attached(registry_rows, candidate):
            continue
        if candidate not in out and (candidate / ".git").exists():
            out.append(candidate)
    return out


def checkpoint_commit_coop_roots(
    drive_root: pathlib.Path,
    root_task_id: str,
    *,
    title: str = "",
    has_live_tree_tasks: bool = False,
) -> List[Dict[str, Any]]:
    """v6.58.0 (2.4B) — host checkpoint-commit of DIRTY genesis/coop roots when the
    ROOT task finalizes, so cooperative work is never left as an uncommitted pile a
    later crash/cleanup could lose. Boundaries:

    - ONLY host-minted genesis/coop trees (under the subagent-projects root); an
      owner-attached folder is NEVER auto-committed (the owner owns its history):
      a folder a Project holds as attached is skipped even under that root, and
      an unreadable registry commits nothing (#6668 defect 1).
    - Skipped entirely while the tree still has live tasks (a racing child could be
      mid-write); children are terminal by root finalization in the normal flow.
    - Existing credential policy applies; the same PEM observer used by capture
      records its original finding. Effective Cyber makes that finding advisory,
      while ordinary modes keep disclosed unstaging.
    - Skipped for a root whose owner is mid merge/rebase/cherry-pick/revert; the
      receipt names the operation (`skipped`) instead of committing their state.
    - Fail-soft per root (index.lock, git errors → logged skip; never raises).

    Returns receipts {root, committed, sha?, skipped_sensitive[], skipped?, error?}.
    """
    receipts: List[Dict[str, Any]] = []
    if has_live_tree_tasks:
        return receipts
    for root in _task_tree_coop_roots(drive_root, root_task_id):
        receipt: Dict[str, Any] = {"root": str(root), "committed": False, "skipped_sensitive": []}
        try:
            status = _run_git(["git", "status", "--porcelain"], root)
            if status.returncode != 0:
                receipt["error"] = (status.stderr or status.stdout or "git status failed").strip()[:300]
                receipts.append(receipt)
                continue
            if not (status.stdout or "").strip():
                receipts.append(receipt)  # clean tree — nothing to checkpoint
                continue
            interrupted = _interrupted_git_operation(root)
            if interrupted:
                # Someone else is mid-operation in this tree. Staging it would
                # consume their MERGE_HEAD and commit a half-resolved state (a
                # live root lost its merge and its conflict markers this way).
                receipt["skipped"] = interrupted
                receipts.append(receipt)
                continue
            # Stage everything EXCEPT credential-shaped files (disclosed skip).
            add = _run_git(["git", "add", "-A"], root)
            if add.returncode != 0:
                receipt["error"] = (add.stderr or add.stdout or "git add failed").strip()[:300]
                receipts.append(receipt)
                continue
            # Exact names (``-z``: Git quotes one that is not plain ASCII), and no commit unless every one is out.
            step = _run_git(["git", "diff", "--cached", "--name-only", "-z"], root)
            withheld = [] if step.returncode else [{"path": rel, "reason": reason} for rel in step.stdout.split("\0") if rel and (
                reason := _sensitive_untracked_reason(rel) or pem_capture_refusal(
                    root, rel, warnings=receipt.setdefault("capture_warnings", [])))]
            if withheld:  # no revision named: before a first commit, or beside a file called HEAD, Git refuses the word
                step = _run_git(["git", "--literal-pathspecs", "reset", "-q", "--pathspec-from-file=-", "--pathspec-file-nul"],
                                root, names="\0".join(row["path"] for row in withheld))
            if step.returncode != 0:
                receipt["error"] = (step.stderr or step.stdout or "credential files could not be left out").strip()[:300]
                receipts.append(receipt)
                continue
            receipt["skipped_sensitive"] = withheld
            label = f" — {title.strip()}" if str(title or "").strip() else ""
            commit = _run_git(
                [
                    "git", "-c", "user.name=Ouroboros", "-c", "user.email=ouroboros@local",
                    "commit", "-m", f"ouroboros: checkpoint after task {root_task_id}{label}",
                ],
                root,
            )
            if commit.returncode == 0:
                head = _run_git(["git", "rev-parse", "HEAD"], root)
                receipt["committed"] = True
                receipt["sha"] = (head.stdout or "").strip()[:40]
            else:
                # "nothing (added) to commit" after sensitive-only unstage is a benign no-op.
                detail = (commit.stderr or commit.stdout or "").strip()
                if not any(said in detail.lower() for said in ("nothing to commit", "nothing added to commit")):
                    receipt["error"] = detail[:300]
        except Exception as exc:  # noqa: BLE001 — checkpoint is best-effort by design
            receipt["error"] = f"{type(exc).__name__}: {exc}"
        receipts.append(receipt)
    return receipts
