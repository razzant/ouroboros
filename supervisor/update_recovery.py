"""Exact owner Restore/promotion and the projections of an observed update recovery."""

from __future__ import annotations

import hashlib
import json
import os
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
import subprocess
from threading import Event
from time import monotonic
from typing import Any, Callable, Dict, Literal, Optional, Tuple

from ouroboros.git_observation import local_git_objects, merge_head_record


ABANDON_INTENT_CLEANUP = "replace_abandon_intent_cleanup_failed"
ASSISTED_AWAITS_DISPATCH = "assisted_awaits_dispatch"
_ASSISTED_AUTHORITY_FIELDS = (
    "task_id",
    "pre_update_sha",
    "pre_update_branch",
    "base_sha",
    "target_sha",
    "target_ref",
    "update_channel",
    "local_snapshot",
)


def assisted_authority_fingerprint(tx: Dict[str, Any]) -> str:
    """Bind resolver privilege to the immutable task metadata created by the host."""
    payload = {key: str(tx.get(key) or "") for key in _ASSISTED_AUTHORITY_FIELDS}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def assisted_hold_identity(tx: Dict[str, Any]) -> tuple[str, str, str]:
    from supervisor import git_ops as _g

    repo = str(_g.current_repo_dir())
    return (repo, str(tx.get("attempt_id") or ""), assisted_authority_fingerprint(tx)) if tx else (repo, "", "")


@dataclass
class AssistedAdmission:
    """Server-only proof, stored on its captured lifespan, never used by a worker."""

    body_stop: Event | None
    pid: int
    proof: tuple[str, str, str] | None = None


@dataclass
class AssistedBoot:
    """One detached finalizer's read of a waiting resolver, revalidated under the Update lock."""

    body_stop: Event
    stopping: Callable[[], bool]
    dispatch_ready: Callable[[], bool]
    expected: tuple[str, str, str] | None = None
    needs_slot: bool = False
    slot_deadline: float | None = None

    def defer(self, tx: dict, *, needs_slot: bool = False) -> dict:
        self.expected, self.needs_slot = assisted_hold_identity(tx), needs_slot
        return {"finalized": False, "reason": ASSISTED_AWAITS_DISPATCH}

    def matches(self, tx: dict) -> bool:
        from supervisor.update_merge import _ASSISTED_PHASES

        return tx.get("phase") in _ASSISTED_PHASES and assisted_hold_identity(tx) == self.expected

    def dispatch_status(self, needs_slot: bool) -> Literal["waiting", "ready", "slot_expired"]:
        """Wait without a clock for dispatch; only its missing project slot has a deadline."""
        if not self.dispatch_ready():
            return "waiting"
        if not needs_slot or resolver_slot_ready():
            return "ready"
        now = monotonic()
        if self.slot_deadline is None:
            from supervisor.worker_pool_lifecycle import WORKER_READY_CEILING_SEC

            self.slot_deadline = now + WORKER_READY_CEILING_SEC
        return "slot_expired" if now >= self.slot_deadline else "waiting"


assisted_boot: ContextVar[AssistedBoot | None] = ContextVar("assisted_boot", default=None)


def startup_provider_configured() -> bool | None:
    """Read the local startup prerequisite, not provider health. Unreadable settings stay unknown."""
    from ouroboros.config import load_settings
    from ouroboros.server_runtime import has_startup_ready_provider

    try:
        return has_startup_ready_provider(load_settings(strict=True))
    except (OSError, ValueError, RuntimeError):
        return None


def assisted_dispatch_refusal() -> str:
    """Say what is needed when Apply cannot hand a conflict to the resolver."""
    configured = startup_provider_configured()
    if configured is False:
        return "Set up a model provider in Settings, then try the update again. No merge was applied."
    if configured is None:
        return "Ouroboros could not read its model provider settings. No merge was applied."
    return ("Assisted update can start once Ouroboros has finished starting and restored its saved "
            "task queue; no merge was applied.")


def resolver_slot_ready() -> bool:
    from supervisor import workers
    from supervisor.worker_pool_lifecycle import is_project_slot, worker_ready

    return any(is_project_slot(slot) and worker_ready(slot) for slot in workers.WORKERS.copy().values())


def assisted_writer_gate_reason_from_metadata(
    task_metadata: Optional[Dict[str, Any]],
) -> str:
    managed = (
        task_metadata.get("managed_update")
        if isinstance(task_metadata, dict)
        else None
    )
    fingerprint = (
        str(managed.get("authority_fingerprint") or "")
        if isinstance(managed, dict)
        else ""
    )
    return f"managed_update:assisted:{fingerprint}" if fingerprint else ""


def deferred_resolver_changed(boot: AssistedBoot) -> bool:
    """Poll only the held transaction and its resolver's Stop; never run checkout recovery on a poll."""
    from supervisor import git_ops as _g, update_merge as recovery

    try:
        status, tx = recovery.read_update_tx_strict()
        if status == "absent" or (status == "valid" and not boot.matches(tx)):
            return True
        return status == "valid" and assisted_owner_control(_g.DRIVE_ROOT, str(tx.get("task_id") or "")) == "stop"
    except (OSError, ValueError, RuntimeError):
        return False  # unknown may not turn a wait into a new attempt or a rollback


class ProjectionInventoryUnavailable(ValueError):
    """Carrier projection could not observe conflicts; recovery must not roll back on this proof gap."""


def carrier_projection_inventory(git, cwd, *, recovering):
    """Keep the initial apply's result protocol, distinguish unknown only for recovery."""
    try:
        rc, paths, error = git(["git", "diff", "--name-only", "--diff-filter=U"], cwd=cwd)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        if not recovering:
            raise
        raise ProjectionInventoryUnavailable(str(exc)) from exc
    if rc and recovering:
        raise ProjectionInventoryUnavailable(error or f"Git exited {rc}")
    return rc, paths, error


def observed(tx: Dict[str, Any], outcome: str) -> Dict[str, Any]:
    """Name the transaction and commit boot processed; the observation never authorizes a checkout."""
    commit = tx.get("merge_commit") if outcome == "applied" else tx.get("pre_update_sha")
    return {"observed": {"outcome": outcome, "attempt_id": str(tx.get("attempt_id") or ""),
                         "commit": str(commit or "")}}


def rollback_incomplete(tx: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    """Report an unfinished rollback without naming any checkout; recovery detail stays unchanged."""
    if result.get("rolled_back") is not False or "observed" in result:
        return result
    return {**result, "observed": {"outcome": "failed", "attempt_id": str(tx.get("attempt_id") or ""),
                                   "reason": "rollback_incomplete"}}


def cleanup_observed(tx: Dict[str, Any]) -> Dict[str, Any]:
    """Recover only meanings the completed branch already established before cleanup failed."""
    restore = tx.get("stash_restore") or {}
    context = restore.get("context")
    if context == "boot_restore_resume":
        # The restore owner preserves its one interrupted marker under this edge.
        context = ((restore.get("evidence") or {}).get("interrupted") or {}).get("context")
    if context == "boot_finalize":
        return observed(tx, "applied")
    if context == "boot_stash_recovery":
        return observed(tx, "not_applied")
    reason = tx.get("gate_blocked_reason")
    if reason == "rollback_restart_pending":
        return observed(tx, tx.get("rollback_outcome") or "rolled_back")
    if reason in ("replace_abandon_tx_cleanup_failed", ABANDON_INTENT_CLEANUP):
        return observed(tx, "not_applied")
    if reason == "stash_marker_cleanup_failed" and tx.get("gate_blocked_from_phase") == "pending_boot_smoke":
        return observed(tx, "applied")
    return {}


def assisted_owner_control(drive_root, task_id: str) -> str:
    """Read only this resolver's Stop and Pause before boot spends or discards its work."""
    from ouroboros.owner_pause import fence_closed, owner_stopped, read_fence
    from ouroboros.task_results import load_task_result
    from supervisor.ended_work_helpers import restore_custody_owns

    if not task_id:
        return ""
    if restore_custody_owns(drive_root, task_id) or owner_stopped(load_task_result(drive_root, task_id, strict=True)):
        return "stop"
    return "pause" if fence_closed(read_fence(drive_root, task_id)) else ""


@local_git_objects()
def assisted_head_state(tx: Dict[str, Any]) -> str:
    """Classify HEAD: known merge, original base, other descendant, or unknown."""
    from supervisor import git_ops as _g

    pre = str(tx.get("pre_update_sha") or "")
    target_sha = str(tx.get("target_sha") or "")
    merge_commit = str(tx.get("merge_commit") or "")
    rc_h, head, _he = _g.rescue_git_capture(["git", "rev-parse", "--verify", "HEAD"])
    if rc_h != 0 or not head:
        return "unknown"
    if head == merge_commit:
        return "committed"
    if pre and head == pre:
        return "in_progress"
    if merge_commit:
        rc = _g.rescue_git_capture(["git", "merge-base", "--is-ancestor", merge_commit, "HEAD"])[0]
        if rc != 1:
            return "committed" if rc == 0 else "unknown"
    if pre and target_sha:
        rc_p, parents, _pe = _g.rescue_git_capture(["git", "rev-list", "--parents", "-n", "1", "HEAD"])
        descends = _g.rescue_git_capture(["git", "merge-base", "--is-ancestor", pre, "HEAD"])[0] == 0
        if rc_p == 0 and parents.split()[:1] == [head] and descends:
            return "committed" if target_sha in parents.split()[1:] else "diverged"
    return "unknown"


@local_git_objects()
def assisted_boot_merge_head() -> str:
    from ouroboros.update_channels import get_rescue_git_timeout_sec
    from supervisor import git_ops as _g

    repo = _g.current_repo_dir()
    rc, path, _ = _g._run_git_process_bounded(["git", "rev-parse", "--git-path", "MERGE_HEAD"],
        cwd=repo, env=_g.host_git_env(), text=False, timeout=get_rescue_git_timeout_sec())
    if rc:
        raise ValueError(f"Git could not locate MERGE_HEAD (exit {rc})")
    return merge_head_record(repo, path)


@local_git_objects()
def observe_assisted_checkout(tx: Dict[str, Any]) -> tuple[str, str, list[str]]:
    """Read the checkout before an automatic reset, stash restore or resolver admission."""
    from supervisor import git_ops as _g, update_merge as recovery

    git = _g.rescue_git_capture
    state = recovery._assisted_head_state(tx)
    if state == "unknown":
        raise ValueError("Git could not verify HEAD for this update")
    snapshot = str(tx.get("local_snapshot") or "")
    materializing = tx.get("phase") == "materializing_assisted" or tx.get("assisted_recovery_hold") == "projection_pending"
    if state == "diverged" and materializing and snapshot and snapshot != tx.get("pre_update_sha"):
        rc, head, _ = git(["git", "rev-parse", "--verify", "HEAD"])
        if rc or not head:
            raise ValueError("Git could not verify the materialization base")
        if head == snapshot:
            state = "interrupted"
    merge_head = recovery._assisted_boot_merge_head()
    if merge_head and (merge_head != tx.get("target_sha") or state not in {"in_progress", "interrupted"}
                       or git(["git", "rev-parse", "--verify", "MERGE_HEAD^{commit}"])[:2] != (0, merge_head)):
        raise ValueError("Git could not verify MERGE_HEAD for this update")
    branch = tx.get("pre_update_branch") or (_g.BRANCH_DEV if state == "diverged" or tx.get("stash_sha") else "")
    if branch and git(["git", "rev-parse", "--abbrev-ref", "HEAD"])[:2] != (0, branch):
        raise ValueError("Git could not confirm the update's original branch")
    if git(["git", "status", "--porcelain"])[0] or (conflicts := recovery.live_unmerged_paths()) is None:
        raise ValueError("Git could not read the worktree status or unresolved paths")
    return state, merge_head, conflicts


@local_git_objects()
def reestablish_merge_head(tx: Dict[str, Any]) -> None:
    """Repair only the missing marker left by older pathless unstaging; current unstaging preserves it."""
    from supervisor import git_ops as _g, git_ops_updates

    target = str(tx.get("target_sha") or "")
    marker = _g._git_dir() / "MERGE_HEAD"
    if not target or os.path.lexists(marker) or git_ops_updates.boot_checkout_refusal(_g.current_repo_dir()):
        return
    try:
        branch, git = str(tx.get("pre_update_branch") or _g.BRANCH_DEV), _g.rescue_git_capture
        if (git(["git", "rev-parse", "--abbrev-ref", "HEAD"])[:2] != (0, branch)
                or git(["git", "rev-parse", "--verify", "HEAD"])[:2] != (0, tx.get("pre_update_sha"))
                or git(["git", "rev-parse", "--verify", f"{target}^{{commit}}"])[:2] != (0, target)):
            return
        with marker.open("xb") as stream:  # another merge's marker may have appeared after the reads
            stream.write((target + "\n").encode("utf-8"))
    except FileExistsError:
        return
    except OSError:
        _g.log.warning("reestablish_merge_head failed", exc_info=True)


def boot_outcome_notice(result: Dict[str, Any]) -> Dict[str, Any]:
    """Say the observed outcome and verified stash status, keeping raw details off the lead.

    A deferred rollback only recorded its switch. A kept stash (Q1=C) adds its exact command;
    an incomplete restore stays the next start's to finish, and sends nobody to Git by hand.
    """
    from ouroboros.host_notice import fields

    outcome = str((result.get("observed") or {}).get("outcome") or "")
    if result.get("rollback_deferred") is True:
        lead, code = "The last update will be rolled back as the app restarts", "managed_update_rollback_recorded"
    elif result.get("rolled_back") is True or outcome == "rolled_back":
        lead, code = "The last update was rolled back", "managed_update_rolled_back"
    elif outcome == "not_applied":
        lead, code = "The last update was not applied", "managed_update_not_applied"
    elif result.get("finalized") is True and outcome in ("", "applied"):
        lead, code = "The update is in place", "managed_update_finalized"
    else:
        lead, code = "The last update did not finish cleanly", "managed_update_unfinished"
    status = str(result.get("stash_restore_status") or "")
    tail = {"restored": ", and your local changes were put back.", "": ".", "not_needed": ".",
            "preserved": "; Git kept your local changes aside, so they are not lost."}.get(
        status, "; your local changes have not been put back yet.")
    command = str(result.get("stash_command") or "") if status == "preserved" else ""
    step = ("inspect_then_restore_kept_changes" if result.get("stash_interrupted") else "restore_kept_changes") if command else ""
    return {"text": lead + tail, "progress_meta": fields(code, step=step, details=str(result.get("stash_note") or ""),
                                                         instruction=command)}


def rollback_to_version(tag_or_sha: str, reason: str = "manual_rollback") -> Tuple[bool, str]:
    """Restore one exact commit after pinning committed and dirty local state.

    A refusal during preparation says ``before_tree_effects`` on the tuple outcome.
    Git's refusal to lock its sole reset carries the same fact on ``IndexLockRefusal``.
    """
    from ouroboros.store_switch import UnappliedCheckout
    from supervisor import git_ops as _g

    # Ref preservation and rescue copy evidence, but cannot replace working
    # source. Only the reset below enters the uncertain tree-effect boundary.
    try:
        rc, target_sha, error = _g.git_capture(["git", "rev-parse", "--verify", f"{tag_or_sha}^{{commit}}"])
        if rc != 0:
            return UnappliedCheckout(False, f"Cannot resolve {tag_or_sha}: {error}")
        keep_ok, keep_branch = _g.preserve_local_ref_branch("HEAD", prefix="rollback-keep")
        if not keep_ok:
            return UnappliedCheckout(False, f"Could not preserve current HEAD before rollback: {keep_branch}")
        repo_state = _g._collect_repo_sync_state()
        rescue = _g._create_rescue_snapshot(branch=repo_state.get("current_branch", "unknown"),
                                           reason=reason, repo_state=repo_state)
        if rescue.get("diff_error"):
            return UnappliedCheckout(False, "Rescue snapshot could not capture tracked changes; checkout was left "
                                           f"unchanged: {rescue['diff_error']}")
        if incomplete := _g._rescue_untracked_incomplete(rescue):
            return UnappliedCheckout(False, f"Untracked-file rescue was incomplete; checkout was left unchanged: {incomplete}")
        cmd = ["git", "reset", "--hard", target_sha]
        _g._guard_live_repo_destructive_git(cmd)
    except Exception as exc:
        _g.log.warning("Rollback preparation failed", exc_info=True)
        return UnappliedCheckout(False, f"Rollback preparation failed; checkout was left unchanged: {exc}")
    except BaseException as exc:
        exc.before_tree_effects = True
        raise
    rc, out, error = _g.git_capture(cmd, repair_index=False)
    if rc != 0:
        from supervisor.git_ops_reset import IndexLockRefusal, _index_lock_refused

        if not _index_lock_refused(cmd, subprocess.CompletedProcess(cmd, rc, out, error)):
            return False, f"git reset failed: {error}"  # it may have moved the tree: the caller stays fenced
        refusal = IndexLockRefusal(rc, cmd, output=out, stderr=error)
        refusal.before_tree_effects = True  # this reset is the only tree command; Git died taking its lock
        _g.append_jsonl(_g.DRIVE_ROOT / "logs" / "supervisor.jsonl", {
            "ts": _g.utc_now_iso(), "type": "checkout_step_failed", "reason": reason, "target": tag_or_sha,
            "cmd": " ".join(cmd), "returncode": rc, "stderr": error, "keep_branch": keep_branch,
            "rescue_path": rescue.get("path")})
        raise refusal
    from supervisor.git_ops_reset import _record_checkout_facts

    state = {"current_sha": target_sha.strip()}
    _record_checkout_facts(state)

    _g.append_jsonl(
        _g.DRIVE_ROOT / "logs" / "supervisor.jsonl",
        {
            "ts": _g.utc_now_iso(),
            "type": "manual_rollback",
            "target": tag_or_sha,
            "reason": reason,
            "new_sha": state["current_sha"],
            "keep_branch": keep_branch,
            "remote_pushed": False,
            "branch": repo_state.get("current_branch") or _g.BRANCH_DEV,
        },
    )
    return True, (
        f"Rolled back to {tag_or_sha} ({state['current_sha'][:8]}). "
        f"Previous HEAD is preserved on {keep_branch}. Nothing was pushed."
    )


def promote_branch_exact(
    source_branch: str,
    stable_branch: str,
    *,
    push_remote: bool = False,
    remote_name: str = "origin",
    repo_dir: Optional[str] = None,
    expected_source_sha: str = "",
) -> Tuple[bool, Dict[str, Any]]:
    """Move local/optional remote stable refs to one captured source SHA.

    ``repo_dir`` scopes the ref operations to the caller's repository (the
    events handler passes its ctx.REPO_DIR); by default the supervisor's own
    checkout is used. The remote push always targets the supervisor checkout's
    remotes, so it is honestly skipped for a non-default ``repo_dir``, and only a
    personal code copy receives it (``publication_refusal``). Evolution supplies
    the reviewed source SHA and refuses if the branch capture no longer matches."""
    from supervisor import git_ops as _g
    from supervisor.git_ops_remotes import publication_choice, push_approved

    repo = Path(repo_dir) if repo_dir else _g.current_repo_dir()
    if reason := _g._update_checkout.boot_checkout_refusal(repo):
        return False, {"error": reason, "reason": "git_checkout_unverified"}

    def _capture(cmd: list) -> Tuple[int, str, str]:
        rc, out, err = _g._run_git_process_bounded(cmd, cwd=repo, env=_g.host_git_env(), timeout=None)
        return rc, out.strip(), err.strip()

    scoped_elsewhere = os.path.realpath(repo) != os.path.realpath(_g.current_repo_dir())
    publish = push_remote and not scoped_elsewhere and _g._has_remote(remote_name)
    if publish:
        target, refusal = publication_choice(remote_name)

    rc, source_sha, error = _capture(
        ["git", "rev-parse", "--verify", f"{source_branch}^{{commit}}"]
    )
    if rc != 0 or not source_sha:
        return False, {"error": error or f"cannot resolve {source_branch}"}
    if expected_source_sha and source_sha != expected_source_sha:
        return False, {"error": "The development branch no longer matches the reviewed commit receipt."}
    rc, _out, error = _capture(
        ["git", "branch", "-f", stable_branch, source_sha]
    )
    if rc != 0:
        return False, {"error": error or f"cannot update {stable_branch}"}
    rc, landed_sha, error = _capture(
        ["git", "rev-parse", "--verify", f"{stable_branch}^{{commit}}"]
    )
    if rc != 0 or landed_sha != source_sha:
        return False, {"error": f"{stable_branch} did not land on captured SHA {source_sha}"}

    result: Dict[str, Any] = {
        "sha": source_sha,
        "source_branch": source_branch,
        "stable_branch": stable_branch,
        "remote_pushed": False,
    }
    if publish:
        if refusal:
            result["remote_skipped"] = refusal
            return True, result
        rc, _out, error = push_approved(target,
            ["push", "--no-follow-tags", remote_name, f"{source_sha}:refs/heads/{stable_branch}"]
        )
        if rc == 0:
            result["remote_pushed"] = True
        else:
            result["remote_error"] = error or f"push to {remote_name} failed"
    return True, result


def recovery_git_log() -> tuple[int, dict]:
    """Read the current checkout's recovery list, never a parent or redirected repository."""
    from supervisor import git_ops as _g

    if reason := _g._update_checkout.boot_checkout_refusal(_g.current_repo_dir()):
        return 409, {"error": reason, "reason": "git_checkout_unverified"}
    with local_git_objects():
        commits = _g.list_commits(max_count=30)
        tags = _g.list_versions(max_count=20)
        rc, branch, _ = _g.git_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])
        rc2, sha, _ = _g.git_capture(["git", "rev-parse", "--short", "HEAD"])
    return 200, {"commits": commits, "tags": tags, "branch": branch if rc == 0 else "unknown", "sha": sha if rc2 == 0 else ""}
