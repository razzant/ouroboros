"""Checkout/reset admission, dependency sync and safe restart, split out of
``supervisor/git_ops.py`` (module-size discipline, v7 G1 split).

Owns the destructive tree movement and its admission gate: the resilient
checkout/reset runner, the unsynced-policy block/rescue rules, the runtime
dependency sync, the import smoke and the dev-then-stable safe restart. The
parent keeps the rebindable module state (``init`` REBINDS REPO_DIR/BRANCH_*
and friends), the capture plumbing and the marker/meta probes, and re-exports
every name here, so ``supervisor.git_ops`` stays the one public surface.
Parent members and rebindable globals are read through the call-time handle
``_go()`` — never a from-import, which would freeze the binding this module
saw at import time.
"""

from __future__ import annotations

import datetime
import functools
import logging
import os
import pathlib
import re
import subprocess
import sys
import time
import uuid
from contextlib import suppress
from importlib.util import MAGIC_NUMBER
from stat import FILE_ATTRIBUTE_REPARSE_POINT, S_ISDIR, S_ISREG
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from ouroboros.deployment_policy import body_owner, body_replacement_refusal, body_status
from ouroboros.git_observation import TargetReadError, local_git_objects, read_target_files


def _go():
    """Read the parent's rebindable state and monkeypatchable helpers at call time."""
    from supervisor import git_ops

    return git_ops


# The parent's logger name is pinned so moved log records keep their `%(name)s`
# in server.log/stdout — the same logger object the parent binds.
log = logging.getLogger("supervisor.git_ops")


def _compute_ref_ahead_count(ref: str, target_ref: str) -> Tuple[bool, int, str]:
    """Return whether *ref* is ahead of *target_ref*, failing closed on errors."""
    if not ref or not target_ref:
        return False, 0, "missing ref for ahead comparison"
    rc, counts, err = _go().git_capture([
        "git", "rev-list", "--left-right", "--count", f"{ref}...{target_ref}",
    ])
    if rc != 0:
        return False, 0, err or f"git rev-list failed for {ref}...{target_ref}"
    try:
        ahead, _behind = (int(part) for part in counts.split())
    except Exception:
        return False, 0, f"could not parse ahead/behind counts: {counts!r}"
    return True, ahead, ""


def _ref_points_at_ref(left_ref: str, right_ref: str) -> bool:
    left_ref = str(left_ref or "").strip()
    right_ref = str(right_ref or "").strip()
    if not left_ref or not right_ref:
        return False
    rc_left, left_sha, _ = _go().git_capture(["git", "rev-parse", "--verify", left_ref])
    if rc_left != 0 or not left_sha:
        return False
    rc_right, right_sha, _ = _go().git_capture(["git", "rev-parse", "--verify", right_ref])
    return rc_right == 0 and bool(right_sha) and left_sha.strip() == right_sha.strip()


def preserve_local_ref_branch(ref: str = "HEAD", prefix: str = "local-keep") -> Tuple[bool, str]:
    """Create a local branch pointing at *ref* before replacing it."""
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    branch_name = f"{prefix}-{now}-{uuid.uuid4().hex[:6]}"
    rc, _out, err = _go().git_capture(["git", "branch", branch_name, ref])
    if rc != 0:
        return False, err or f"failed to create {branch_name}"
    return True, branch_name


def _preserve_branch_for_official_reset(
    branch: str,
    target_ref: str,
    update_intent: Dict[str, Any],
) -> Tuple[bool, str]:
    """Ensure local commits survive an explicit official update reset."""
    count_ok, ahead, count_error = _go()._compute_ref_ahead_count(branch, target_ref)
    if not count_ok:
        return False, f"Could not compare {branch} with update target {target_ref}: {count_error}"
    if ahead <= 0:
        return True, ""
    existing = str(update_intent.get("keep_branch") or "").strip()
    if existing and _go()._ref_points_at_ref(existing, branch):
        return True, existing
    return _go().preserve_local_ref_branch(branch)


class IndexLockRefusal(subprocess.CalledProcessError):
    """Every attempt of a ``git reset``/``git checkout`` died taking this checkout's ``index.lock``.

    Both take that lock before writing the index, the tree or a ref, so the command
    itself changed nothing. ``before_tree_effects`` is its raiser's fact that no earlier
    tree step of the same call ran (``checkout_and_reset``; Restore's single reset).
    """
    before_tree_effects = False


_LOCK_REFUSAL = re.compile(r"fatal: Unable to create '(.+)': File exists\.")


def effective_index_path(*, bounded: bool = False) -> pathlib.Path:
    """Ask Git, including linked worktrees and an inherited GIT_INDEX_FILE."""
    capture = _go().rescue_git_capture if bounded else _go().git_capture
    rc, path, error = capture(["git", "rev-parse", "--path-format=absolute", "--git-path", "index"])
    if rc != 0:
        raise RuntimeError(error or "Git could not locate its index")
    if len(path.splitlines()) == 1 and pathlib.Path(path).is_absolute():
        return pathlib.Path(path)
    # Git < 2.31 echoes the unknown --path-format flag and still exits zero.
    # Resolve the per-worktree Git directory, retaining alternate-index semantics.
    alternate = os.environ.get("GIT_INDEX_FILE")
    if alternate:
        index = pathlib.Path(alternate)
    else:
        rc, git_dir, error = capture(["git", "rev-parse", "--git-dir"])
        if rc != 0 or len(git_dir.splitlines()) != 1:
            raise RuntimeError(error or "Git could not locate its directory")
        index = pathlib.Path(git_dir) / "index"
    return (_go().current_repo_dir() / index).absolute()


def observe_index_lock() -> dict:
    """An observation only: existence never establishes ownership or removal authority."""
    path = pathlib.Path(str(effective_index_path()) + ".lock")
    try:
        stat = path.lstat()
    except FileNotFoundError:
        return {"path": str(path), "exists": False}
    return {"path": str(path), "exists": True, "inode": stat.st_ino, "size": stat.st_size}


def _index_lock_refused(cmd, result, *, bounded: bool = False) -> bool:
    """This attempt died acquiring this checkout's index lock (C-locale Git, first stderr line)."""
    if result.returncode != 128 or [str(part) for part in cmd[:2]] not in (["git", "reset"], ["git", "checkout"]):
        return False
    stderr = result.stderr.decode("utf-8", "replace") if isinstance(result.stderr, bytes) else str(result.stderr or "")
    match = _LOCK_REFUSAL.fullmatch((stderr.splitlines() or [""])[0].strip())
    try:
        return bool(match) and pathlib.Path(match[1]).resolve() == pathlib.Path(str(effective_index_path(bounded=bounded)) + ".lock").resolve()
    except (OSError, RuntimeError):
        return False


def _run_git_resilient(cmd, **kwargs):
    """Run a destructive-checkout git command with index-repair retries.

    The raise is an ``IndexLockRefusal`` only when every attempt died acquiring the
    index lock and no repair ran between them; anything else is a plain refusal.
    """
    check = bool(kwargs.pop("check", False))
    kwargs.setdefault("env", {**os.environ, "LC_ALL": "C", "LANG": "C", "LANGUAGE": "C"})
    _go()._guard_live_repo_destructive_git(list(cmd))
    kwargs.setdefault("capture_output", True)
    if kwargs.setdefault("text", True):
        kwargs.setdefault("errors", "backslashreplace")  # clean can print native non-UTF-8 names.
    lock_refused = True
    for attempt in range(5):
        result = subprocess.run(cmd, **kwargs)
        if result.returncode == 0:
            return result
        lock_refused = lock_refused and _index_lock_refused(cmd, result)
        if _go()._maybe_repair_git_index(result.stderr):
            lock_refused = False
            time.sleep(0.2)
            continue
        if not check:
            return result
        if attempt == 4:
            refusal = IndexLockRefusal if lock_refused else subprocess.CalledProcessError
            raise refusal(result.returncode, cmd, output=result.stdout, stderr=result.stderr)
        time.sleep(1)
    return subprocess.run(cmd, check=check, **kwargs)


def _tree_step(done: List[str], cmd: List[str]) -> None:
    """One tree-mutating ``checkout_and_reset`` command; ``done`` lists those already applied."""
    try:
        _go()._run_git_resilient(cmd, cwd=str(_go().REPO_DIR), check=True)
    except IndexLockRefusal as exc:
        exc.before_tree_effects = not done
        raise
    done.append(" ".join(cmd))


def _admission_gate_for_unsynced_tree(
    branch: str, reason: str, policy: str, update_intent_target: str, *, target: str = "HEAD",
) -> Optional[Tuple[bool, str]]:
    """Apply unsynced_policy's block/rescue rules for checkout_and_reset.

    ``target`` is the exact commit the tree moves to (``HEAD`` when it stays): it decides which Git-ignored
    files the move puts at risk. Returns ``(False, msg)`` when the reset must stop here, or ``None`` to proceed.
    """
    from supervisor.git_ops_rescue import ignored_transition_refusal

    repo_state = _go()._collect_repo_sync_state()
    dirty_lines = list(repo_state.get("dirty_lines") or [])
    unpushed_lines = list(repo_state.get("unpushed_lines") or [])
    unpushed_needs_rescue = bool(update_intent_target and unpushed_lines)

    def record(event: str, **facts: Any) -> None:
        """Every event of this gate carries the state it read; ``facts`` are its own."""
        _go().append_jsonl(_go().DRIVE_ROOT / "logs" / "supervisor.jsonl", {
            "ts": _go().utc_now_iso(),
            "type": event,
            "target_branch": branch, "reason": reason, "policy": policy,
            "current_branch": repo_state.get("current_branch"),
            "dirty_count": len(dirty_lines),
            "unpushed_count": len(unpushed_lines),
            "dirty_preview": dirty_lines[:20],
            "unpushed_preview": unpushed_lines[:20],
            "warnings": list(repo_state.get("warnings") or []),
            **facts,
        })

    # A failed status read or an unconsulted MERGE_HEAD used to read as a clean
    # tree; force the same rescue/block branch a dirty tree takes, matching the
    # fail-closed read already used for the managed-update rollback path.
    status_unreadable = any(
        str(w).startswith("status_error:") for w in (repo_state.get("warnings") or [])
    )
    merge_in_progress = False
    merge_head_unreadable = False
    # Keep the process-free path for normal clones.  Linked worktrees use a
    # .git pointer file, so ask Git for the worktree-specific admin path there.
    git_dir = _go()._git_dir()
    merge_head_path = git_dir / "MERGE_HEAD"
    if git_dir.is_file():
        rc_path, merge_head_rel, _path_err = _go().rescue_git_capture(
            ["git", "rev-parse", "--git-path", "MERGE_HEAD"]
        )
        if rc_path == 0 and merge_head_rel:
            merge_head_path = _go().REPO_DIR / merge_head_rel
        else:
            merge_head_unreadable = True

    # A present file whose content is not a SHA is unreadable, not absent, per
    # the issue's fix direction.
    if merge_head_path.is_file():
        try:
            merge_head_content = merge_head_path.read_text(encoding="utf-8").strip()
        except Exception:
            merge_head_content = ""
        if re.fullmatch(r"[0-9a-fA-F]{7,64}", merge_head_content):
            merge_in_progress = True
        else:
            merge_head_unreadable = True

    local_dirty = bool(dirty_lines or status_unreadable or merge_in_progress or merge_head_unreadable)
    stops = bool(local_dirty or unpushed_needs_rescue) and policy in {"block", "rescue_and_block"}
    # A stopping gate checks only the rescue copy; "block" neither copies nor moves files.
    checked = None if stops else target
    try:
        at_risk = (ignored_transition_refusal(checked, local_dirty=local_dirty)
                   if not stops or policy == "rescue_and_block" else "")
    except Exception as exc:  # a raise here would read as an unproven checkout and start Replace's rollback
        at_risk = f"the check failed: {exc!r}"
    if at_risk:
        record("reset_blocked_ignored_files", target=checked or "HEAD", detail=at_risk)
        return False, ("Reset blocked (ignored files) because Git-ignored files could not be kept safe: "
                       f"{at_risk.rstrip('.')}. Local files were left untouched.")

    if local_dirty or unpushed_needs_rescue:
        bits: List[str] = []
        if unpushed_lines and (dirty_lines or unpushed_needs_rescue):
            bits.append(f"unpushed={len(unpushed_lines)}")
        if dirty_lines:
            bits.append(f"dirty={len(dirty_lines)}")
        if status_unreadable:
            bits.append("status_unreadable")
        if merge_in_progress:
            bits.append("merge_in_progress")
        if merge_head_unreadable:
            bits.append("merge_head_unreadable")
        detail = ", ".join(bits) if bits else "unsynced"
        rescue_info: Dict[str, Any] = {}
        if policy in {"rescue_and_block", "rescue_and_reset"}:
            try:
                rescue_info = _go()._create_rescue_snapshot(
                    branch=branch, reason=reason, repo_state=repo_state)
            except Exception as e:
                rescue_info = {"error": repr(e)}
            if policy == "rescue_and_reset" and rescue_info.get("error"):
                msg = (
                    f"Reset blocked ({detail}) because rescue snapshot failed: "
                    f"{rescue_info.get('error')}. Local changes were left untouched."
                )
                record("reset_blocked_rescue_failed", rescue=rescue_info, incomplete_reason="snapshot_error")
                return False, msg
            if policy == "rescue_and_reset" and rescue_info.get("diff_error"):
                msg = (
                    f"Reset blocked ({detail}) because rescue diff capture failed: "
                    f"{rescue_info.get('diff_error')}. Local changes were left untouched."
                )
                record("reset_blocked_rescue_incomplete", rescue=rescue_info, incomplete_reason="diff_error")
                return False, msg
            untracked_rescue_error = _go()._rescue_untracked_incomplete(rescue_info)
            if policy == "rescue_and_reset" and untracked_rescue_error:
                msg = (
                    f"Reset blocked ({detail}) because untracked-file rescue was incomplete: "
                    f"{untracked_rescue_error}. Local changes were left untouched."
                )
                record("reset_blocked_rescue_incomplete", rescue=rescue_info,
                       incomplete_reason="untracked_rescue", incomplete_detail=untracked_rescue_error)
                return False, msg
        rescue_suffix = ""
        rescue_path = str(rescue_info.get("path") or "").strip()
        if rescue_path:
            rescue_suffix = f" Rescue saved to {rescue_path}."
        elif policy in {"rescue_and_block", "rescue_and_reset"} and rescue_info.get("error"):
            rescue_suffix = f" Rescue failed: {rescue_info.get('error')}."

        if stops:
            msg = f"Reset blocked ({detail}) to protect local changes.{rescue_suffix}"
            record("reset_blocked_unsynced_state", rescue=rescue_info)
            return False, msg

        record("reset_unsynced_rescued_then_reset", rescue=rescue_info)
    return None


class _SkippedReplay(NamedTuple):
    """Check the unchanged tree without authorizing a fallback to a different checkout."""

    ok: bool
    message: str
    before_tree_effects = True


def _skip_replay(reason: str, detail: str) -> Tuple[bool, str]:
    from ouroboros.store_switch import UnappliedCheckout

    message = f"Managed update replay skipped. {detail}"
    log.warning("%s", message)
    if reason == "bootstrap":
        return _SkippedReplay(True, message)
    return UnappliedCheckout(False, message)


_RESTART_REQUESTS = {"owner_restart", "agent_restart_request"}


@local_git_objects()
def _unarmed_replace(reason: str, branch: str) -> Optional[Tuple[bool, str]]:
    """After replay or busy cleanup the transaction can outlive its Git intent. Never reset it again."""
    if reason not in _RESTART_REQUESTS:
        return None
    from ouroboros.installation_stop import confirm_absent
    from ouroboros.store_switch import read_switch_intent, refused_switch, target_readers
    from supervisor.update_merge import read_update_tx_strict

    status, tx = read_update_tx_strict()
    root = _go().current_drive_root()
    try:
        if status == "absent" or (status == "valid" and tx.get("strategy") != "replace"):
            pending = read_switch_intent(root, strict=True)
            if pending is None or pending.get("door") != "update_replace":
                return None
        elif status == "valid" and tx.get("phase") == "pending_boot_smoke" and tx.get("pre_restart_smoke") == "passed":
            confirm_absent(_go()._update_intent_marker_path())  # the ordinary reader also hides damaged files
            target = tx.get("target_sha")
            if not refused_switch(root, "update_replace", tx.get("attempt_id"), target):
                readers = target_readers(root, _go().REPO_DIR, target, replace=True)
                if readers.constitution:
                    return _replay_handoff(root, reason, tx, readers, branch, head=None)
    except InterruptedError:
        raise
    except (OSError, RecursionError) as exc:
        return _skip_replay(reason, f"Could not verify the managed update intent: {exc}")
    return _skip_replay(reason, "Could not confirm the managed update intent.")


@local_git_objects()
def _landed_replace(reason: str, tx: dict, branch: str, target: str) -> Tuple[bool, str]:
    """Check the tree Replace already installed, even if boot has consumed its Git intent."""
    from ouroboros.update_channels import get_rescue_git_timeout_sec
    from supervisor.update_merge import _assisted_boot_merge_head

    base, dirty, attempt = tx.get("pre_update_sha"), tx.get("pre_update_dirty_count"), tx.get("attempt_id")
    if not (tx.get("phase") == "pending_boot_smoke" and tx.get("pre_restart_smoke") == "passed"
            and tx.get("target_sha") == tx.get("merge_commit") == target and tx.get("pre_update_branch") == branch
            and isinstance(attempt, str) and attempt.isalnum()
            and isinstance(base, str) and re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", base)
            and (base != target or (type(dirty) is int and dirty > 0))):
        return _skip_replay(reason, "Could not confirm the completed replacement.")
    capture = functools.partial(_go().git_capture, timeout=get_rescue_git_timeout_sec(), require_settled=True)
    try:
        if (capture(["git", "symbolic-ref", "-q", "HEAD"])[:2] == (0, f"refs/heads/{branch}")
                and capture(["git", "rev-parse", "--verify", "HEAD"])[:2] == (0, target)
                and capture(["git", "status", "--porcelain"])[:2] == (0, "")
                and _assisted_boot_merge_head() == ""):
            return _SkippedReplay(True, f"Replacement {target[:12]} already landed.")
    except (ValueError, subprocess.SubprocessError) as exc:
        return _skip_replay(reason, f"Could not verify the replacement checkout: {exc}")
    return _skip_replay(reason, f"Could not confirm a clean checkout of {target[:12]} on {branch}.")


def _replay_handoff(root: pathlib.Path, reason: str, tx: dict, readers, branch: str,
                    head: str | None) -> Optional[Tuple[bool, str]]:
    """Only the original door can hand stores to an older body. Restart now may still take it to exit."""
    from ouroboros.store_switch import defers_switch, read_switch_intent

    sha, attempt = readers.sha, tx.get("attempt_id")
    if readers.reset_refusal:
        return _skip_replay(reason, readers.reset_refusal)
    pending = read_switch_intent(root, strict=True)
    if defers_switch(readers.needs):
        if (reason == "owner_restart" and tx.get("strategy") == "replace" and tx["phase"] == "pending_boot_smoke"
                and tx.get("pre_restart_smoke") == "pending" and head and head == tx.get("pre_update_sha")
                and attempt and pending and pending.get("door") == "update_replace"
                and pending.get("attempt_id") == attempt and pending.get("target_sha") == sha):
            return _SkippedReplay(True, f"The store switch will apply {sha[:12]} at restart exit.")
        return _skip_replay(reason, f"Only the store switch can apply {sha[:12]}.")
    if pending is not None:
        return _skip_replay(reason, "A store switch is still pending.")
    if reason in _RESTART_REQUESTS and tx.get("strategy") == "replace":
        if head is None or head == sha:  # no armed intent, or the target is already checked out
            return _landed_replace(reason, tx, branch, sha)
        if not head or head != tx.get("pre_update_sha") or tx.get("pre_restart_smoke") == "passed":
            return _skip_replay(reason, "Could not confirm the original replacement checkout.")
    if readers.bindings_out:
        if head == sha:  # the original door already moved the checkout and owns its export
            return _SkippedReplay(True, f"Replacement {sha[:12]} already landed.")
        return _skip_replay(reason, f"Replace must export the task bindings before applying {sha[:12]}.")
    return None


def _drop_stale_bytecode(repo: pathlib.Path, before: str, after: str) -> None:
    """Delete this interpreter's in-repo caches of the ``.py`` files that differ between ``before`` and ``after``:
    only ``__pycache__/<stem>.<cache_tag>[.opt-N].pyc`` beside its source, a regular file under real folders (no
    link or junction) that begins with this interpreter's 16-byte header. Any other file or folder there stays."""
    from ouroboros.git_observation import local_git_objects, nul_git_rows
    from ouroboros.update_channels import get_rescue_git_timeout_sec
    from supervisor.git_ops_rescue import _transition_parts

    def plain(path: pathlib.Path, kind) -> bool:  # the entry itself, never a link or junction it would follow
        info = path.lstat()
        return bool(kind(info.st_mode)) and not getattr(info, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT

    tag = sys.implementation.cache_tag
    with local_git_objects():
        env = _go().host_git_env()
    rc, changed, err = _go()._run_git_process_bounded(
        ["git", "diff-tree", "-r", "-z", "--name-only", "--no-renames", before, after, "--"],
        timeout=get_rescue_git_timeout_sec(), cwd=repo, env=env, text=False)
    if rc:
        raise RuntimeError(f"git diff-tree exited {rc}: {err.decode('utf-8', 'replace').strip()}")
    for raw in nul_git_rows(changed) if tag else ():
        if not raw.endswith(b".py"):
            continue
        try:
            *folders, source = _transition_parts(raw)
            cache = repo.joinpath(*folders, "__pycache__")
            if not all(plain(folder, S_ISDIR) for folder in (cache, *cache.parents[:len(folders)])):
                continue
        except (OSError, ValueError):  # a folder that is gone, or a name this host does not address as itself
            continue
        for optimization in ("", ".opt-1", ".opt-2"):
            compiled = cache / f"{source[:-3]}.{tag}{optimization}.pyc"
            with suppress(OSError):
                if plain(compiled, S_ISREG):
                    with compiled.open("rb") as handle:
                        header = handle.read(16)
                    if len(header) == 16 and header[:4] == MAGIC_NUMBER:
                        compiled.unlink()


def _checkout_recovery_branch(branch: str, sha: str, before_head: str, policy: str) -> Optional[Tuple[bool, str]]:
    """Check both tips before each attempt. Git can still resolve the name after our last read."""
    from ouroboros.git_observation import local_git_objects
    from ouroboros.store_switch import UnappliedCheckout, rev_parse
    from ouroboros.update_channels import get_rescue_git_timeout_sec

    repo, ref = _go().REPO_DIR, f"refs/heads/{branch}"
    steps = [["git", "reset", "--hard", "HEAD"], ["git", "clean", "-fd"]] if policy == "rescue_and_reset" else []
    # Let Git enforce worktree ownership. Never force the branch back to the inspected SHA.
    steps.append(["git", "checkout", "--no-guess", "--no-overwrite-ignore", branch, "--"])
    timeout = get_rescue_git_timeout_sec()
    with local_git_objects():
        for position, cmd in enumerate(steps):
            for attempt in range(5):
                if not before_head or rev_parse(repo, "HEAD") != before_head or rev_parse(repo, ref) != sha:
                    message = f"Could not confirm HEAD and the recovery point {branch} before git {cmd[1]}."
                    return (False, message) if position else UnappliedCheckout(False, message)
                _go()._guard_live_repo_destructive_git(cmd)
                try:
                    rc, out, err = _go().git_capture(cmd, timeout=timeout, require_settled=True)
                except (subprocess.SubprocessError, UnicodeError) as exc:
                    return False, f"Recovery git {cmd[1]} outcome unconfirmed: {exc}"
                if not rc:
                    break
                if not _index_lock_refused(cmd, subprocess.CompletedProcess(cmd, rc, out, err), bounded=True):
                    raise subprocess.CalledProcessError(rc, cmd, output=out, stderr=err)
                if attempt == 4:
                    refusal = IndexLockRefusal(rc, cmd, output=out, stderr=err)
                    refusal.before_tree_effects = not position
                    raise refusal
                time.sleep(1)
        if (_go().rescue_git_capture(["git", "symbolic-ref", "-q", "HEAD"])[:2] != (0, ref)
                or _go().rescue_git_capture(["git", "status", "--porcelain", "--untracked-files=no"])[:2] != (0, "")
                or rev_parse(repo, "HEAD") != sha):
            return False, f"Could not confirm checkout of the recovery point {branch} at {sha[:12]}."
    return None


def checkout_and_reset(branch: str, reason: str = "unspecified",
                       unsynced_policy: str = "ignore", *, recovery_sha: str = "",
                       verified_replace_sha: str = "") -> Tuple[bool, str]:
    from ouroboros.store_switch import UnappliedCheckout, refused_switch, target_readers

    if refusal := body_replacement_refusal():  # the administrator's tree: no fetch, checkout, reset, clean or record
        return UnappliedCheckout(False, refusal)
    if _go()._update_checkout.colab_checkout_kind(_go().current_repo_dir()) == "foreign":
        return UnappliedCheckout(False, _go()._update_checkout.FOREIGN_COLAB_CHECKOUT)
    if refusal := _go()._update_checkout.boot_checkout_refusal(_go().current_repo_dir()):
        return UnappliedCheckout(False, refusal)
    receipt = _bootstrap_receipt()
    if not recovery_sha and reason == "bootstrap" and receipt and receipt.get("branch") == branch:
        if receipt == _bootstrap_snapshot():
            _record_checkout_facts({"current_branch": branch, "current_sha": receipt["head"]},
                                   invalidate_bootstrap=False)
            return True, "unchanged bootstrap"
    _forget_bootstrap_receipt()
    managed_meta = _go()._read_managed_repo_meta()
    fetch_remote = target_ref = ""
    pin_bundle_sha = _go()._pin_to_bundle_sha_on_bootstrap(reason, managed_meta)
    update_intent = _go()._read_update_intent()
    if update_intent and reason in _RESTART_REQUESTS and not recovery_sha:
        with local_git_objects():
            rc_head, before_head, _ = _go().rescue_git_capture(["git", "rev-parse", "HEAD"])
    else:
        rc_head, before_head, _ = _go().git_capture(["git", "rev-parse", "HEAD"])
    update_intent_target = intent_keep_branch = ""
    if not recovery_sha and managed_meta and not pin_bundle_sha and update_intent:
        intent_branch = str(update_intent.get("branch") or _go().BRANCH_DEV)
        intent_sha = str(update_intent.get("target_sha") or "").strip()
        if intent_branch == branch:
            from supervisor.update_merge import read_update_tx_strict

            tx_status, update_tx = read_update_tx_strict()
            tx_phase = str(update_tx.get("phase") or "")
            valid = bool(
                intent_sha and tx_status == "valid"
                and tx_phase in {"applying_replace", "pending_boot_smoke"}
                and str(update_tx.get("target_sha") or "").strip() == intent_sha
                and str(update_tx.get("pre_update_branch") or _go().BRANCH_DEV) == branch
            )
            if valid and reason == "ui_update_apply":
                # The exit seam proved this exact commit before exporting. Standalone Apply checks it here.
                try:
                    valid = verified_replace_sha == intent_sha or bool(
                        read_target_files(_go().REPO_DIR, intent_sha, ("BIBLE.md",))["BIBLE.md"])
                except TargetReadError as exc:
                    return UnappliedCheckout(False, f"Could not verify BIBLE.md at {intent_sha[:12]}: {exc}")
            elif valid:
                # The finalizer settles this attempt at its pinned base. Never move that base first,
                # even if the Git object that caused the refusal is readable again.
                root = _go().current_drive_root()
                try:
                    if refused_switch(root, "update_replace", update_tx.get("attempt_id"), intent_sha):
                        return _skip_replay(reason, f"The switch to {intent_sha[:12]} was refused.")
                    readers = target_readers(root, _go().REPO_DIR, intent_sha, replace=True)
                    valid = readers.constitution
                    head = "" if rc_head else before_head
                    if valid and (held := _replay_handoff(root, reason, update_tx, readers, branch, head)):
                        return held
                except InterruptedError:
                    raise
                except (OSError, RecursionError) as exc:
                    return _skip_replay(reason, f"Could not verify {intent_sha[:12]}: {exc}")
            if not valid:
                cleared = _go()._clear_update_intent()
                _go().append_jsonl(
                    _go().DRIVE_ROOT / "logs" / "supervisor.jsonl",
                    {
                        "ts": _go().utc_now_iso(),
                        "type": "managed_update_intent_invalid",
                        "target_branch": branch,
                        "target_sha": intent_sha,
                        "tx_status": tx_status,
                        "tx_phase": tx_phase,
                        "tx_target_sha": str(update_tx.get("target_sha") or ""),
                        "cleared": cleared,
                    },
                )
                detail = intent_sha[:12] if intent_sha else "missing SHA"
                return UnappliedCheckout(False,
                    f"Managed update intent is invalid ({detail}); checkout was left unchanged. "
                    + ("The marker was cleared." if cleared else "The marker could not be cleared.")
                )
            update_intent_target = target_ref = intent_sha
            intent_keep_branch = str(update_intent.get("keep_branch") or "").strip()
    if verified_replace_sha and target_ref != verified_replace_sha:
        return UnappliedCheckout(False, "The managed update intent changed after the store export.")
    if not recovery_sha and not update_intent_target and (outcome := _unarmed_replace(reason, branch)):
        return outcome
    if not recovery_sha and not managed_meta and not pin_bundle_sha and _go()._has_remote("origin"):
        fetch_remote = "origin"

    if fetch_remote:
        rc, _, err = _go()._git_network_bounded(["fetch", fetch_remote])
        if rc != 0:
            msg = f"git fetch {fetch_remote} failed: {err or 'unknown error'}"
            _go().append_jsonl(
                _go().DRIVE_ROOT / "logs" / "supervisor.jsonl",
                {
                    "ts": _go().utc_now_iso(),
                    "type": "reset_fetch_failed",
                    "target_branch": branch, "reason": reason, "error": msg,
                    "remote": fetch_remote,
                    "continuing_local_reset": True,
                },
            )
            log.warning("%s; continuing with local reset for branch %s", msg, branch)

    policy = str(unsynced_policy or "ignore").strip().lower()
    if policy not in {"ignore", "block", "rescue_and_block", "rescue_and_reset"}:
        policy = "ignore"

    resolved = target_ref  # the one lookup of the commit the tree moves to; empty: the branch is created at HEAD
    if not target_ref:
        # The ref `git checkout <branch>` takes, so a same-named tag cannot pick the commit examined here.
        # Only Git's silent "no such ref" proves the branch absent; any other answer stops before the tree.
        rc_branch, resolved, branch_err = _go().rescue_git_capture(
            ["git", "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}^{{commit}}"])
        if not (rc_branch == 0 and resolved) and (rc_branch, resolved, branch_err) != (1, "", ""):
            return UnappliedCheckout(False, f"Could not look up branch {branch} ({branch_err or f'exit {rc_branch}'}); "
                                            "checkout was left unchanged.")
    if recovery_sha and resolved != recovery_sha:
        return UnappliedCheckout(False, f"The recovery point {branch} changed before checkout.")
    if policy != "ignore":
        admission_result = _go()._admission_gate_for_unsynced_tree(
            branch, reason, policy, update_intent_target,
            target=resolved if resolved and resolved != before_head else "HEAD")
        if admission_result is not None:
            return UnappliedCheckout(*admission_result)  # the pre-tree gate returns only refusals

    from ouroboros.gateway.history_reader import reader

    # A clean same-tree bootstrap may bind a branch but cannot replace the reader's imports.
    same_boot_head = reason == "bootstrap" and not rc_head and bool(resolved) and resolved == before_head
    boot_status = _go().git_capture(["git", "status", "--porcelain"])[:2] if same_boot_head else None
    same_boot_tree = boot_status == (0, "")
    if (boot_status and not boot_status[0] and not same_boot_tree and policy == "rescue_and_reset"
            and not (pin_bundle_sha or update_intent or target_ref or fetch_remote)):
        from supervisor.update_candidate import _git_run
        from supervisor.update_recovery import inert_bootstrap_checkout

        same_boot_tree = inert_bootstrap_checkout(_git_run, _go().current_repo_dir(), branch, before_head)
    if not same_boot_tree and (blocked := reader.retire_for_checkout(_go().current_drive_root())):
        return UnappliedCheckout(False, blocked)
    done: List[str] = []  # tree-mutating commands completed by this call (`_tree_step`)
    if recovery_sha:
        failure = _checkout_recovery_branch(branch, recovery_sha, before_head if not rc_head else "", policy)
        if failure is not None:
            return failure
    elif target_ref:
        if update_intent_target:
            preserve_ok, preserve_msg = _go()._preserve_branch_for_official_reset(
                branch, target_ref, update_intent,
            )
            if not preserve_ok:
                return UnappliedCheckout(False, f"Could not preserve local branch before official update: {preserve_msg}")
            if preserve_msg and preserve_msg != intent_keep_branch:
                _go().append_jsonl(
                    _go().DRIVE_ROOT / "logs" / "supervisor.jsonl",
                    {
                        "ts": _go().utc_now_iso(),
                        "type": "ui_update_preserved_late_head",
                        "target_branch": branch,
                        "reason": reason,
                        "target_ref": target_ref,
                        "keep_branch": preserve_msg,
                    },
                )
            _tree_step(done, ["git", "reset", "--hard", "HEAD"])
            _tree_step(done, ["git", "clean", "-fd"])
        _tree_step(done, ["git", "checkout", "-B", branch, target_ref])
        if update_intent_target:
            _tree_step(done, ["git", "reset", "--hard", target_ref])
        _tree_step(done, ["git", "clean", "-fd"])
    elif not resolved:
        _tree_step(done, ["git", "reset", "--hard", "HEAD"])
        _tree_step(done, ["git", "clean", "-fd"])
        # §6 (same detached-HEAD class as BUG1): `-b` with check=False silently swallowed a
        # "branch already exists" error and proceeded with HEAD possibly detached/wrong;
        # `-B` force-creates the branch at HEAD and check=True raises a real failure.
        _tree_step(done, ["git", "checkout", "-B", branch])
    else:
        if policy == "rescue_and_reset":
            _tree_step(done, ["git", "reset", "--hard", "HEAD"])
            _tree_step(done, ["git", "clean", "-fd"])
        _tree_step(done, ["git", "checkout", branch])
        _tree_step(done, ["git", "reset", "--hard", "HEAD"])
        if policy == "rescue_and_reset":
            _tree_step(done, ["git", "clean", "-fd"])

    st = {"current_branch": branch, "current_sha": recovery_sha or subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(_go().REPO_DIR),
        capture_output=True, text=True, check=True,
    ).stdout.strip()}
    if before_head and st["current_sha"] != before_head:
        try:  # best effort: a cache not proven stale stays, and the checkout stands either way
            _drop_stale_bytecode(_go().REPO_DIR, before_head, st["current_sha"])
        except Exception:
            log.warning("Bytecode compiled from %s was kept after the checkout", before_head[:12], exc_info=True)
    _record_checkout_facts(st)
    if update_intent_target and st["current_sha"] != update_intent_target:
        return False, f"Update intent checkout landed on {st['current_sha']} but expected {update_intent_target}"
    if pin_bundle_sha:
        _go()._clear_bootstrap_pin_marker()
    if update_intent_target and str(reason or "") != "ui_update_apply":
        _go()._clear_update_intent()
    return True, "ok"


def _dependency_install_plan(repo_dir: pathlib.Path) -> Tuple[List[str], str, pathlib.Path]:
    """``(command, source, lock path)`` of the one runtime-dependency install for ``repo_dir``."""
    from ouroboros.platform_layer import pip_install_target_args

    req_path = repo_dir / "requirements-runtime.lock"
    if not req_path.exists():
        # Preserve upgrades from managed repositories created before uv locks.
        req_path = repo_dir / "requirements.txt"
    # The sixth and last pip call site. On a packaged install `sys.executable` IS the
    # bundled interpreter, so an unflagged install wrote into the signed bundle.
    cmd: List[str] = [sys.executable, "-m", "pip", "install", "-q",
                      *pip_install_target_args(sys.executable)]
    if req_path.exists():
        return cmd + ["-r", str(req_path)], f"requirements:{req_path}", req_path
    return cmd + ["openai>=1.0.0", "requests"], "fallback:minimal", req_path


def runtime_dependency_command(repo_dir: pathlib.Path) -> Optional[List[str]]:
    """The same install command for a body switch that runs with no launcher; ``None`` where
    this chokepoint installs nothing (``_installs_nothing``)."""
    return None if _installs_nothing() else _dependency_install_plan(pathlib.Path(repo_dir))[0]


def _installs_nothing() -> str:
    """Why the one install chokepoint every caller reaches (bootstrap, managed update pre-restart, the reset fallbacks)
    installs nothing here, else ``""``: a frozen bundle's packages are bundled, a managed deployment's interpreter is
    its administrator's, an installed package's its installer's, and a verification run (tests/conftest.py's marker, re-injected into every scrubbed child
    environment by ouroboros/test_environment.py) never mutates the interpreter, or fixture venv, it verifies."""
    if getattr(sys, 'frozen', False):
        return "frozen:bundled"
    if owner := body_owner():
        return owner
    return "pytest:suppressed" if os.environ.get("OUROBOROS_PYTEST_ACTIVE") == "1" else ""


def sync_runtime_dependencies(reason: str) -> Tuple[bool, str]:
    if skipped := _installs_nothing() or _foreign("Dependency sync"):  # this launch's interpreter and watermark
        log.info("Dependency sync installs nothing (%s; %s).", skipped, reason)
        return True, skipped

    cmd, source, req_path = _dependency_install_plan(_go().REPO_DIR)
    stop_by, exit_confirmed = None, False
    try:
        from ouroboros.startup_migrations import watermarks, stamp
        fingerprint = _dependency_fingerprint(req_path, cmd)
        try:
            synced = watermarks(_go().DRIVE_ROOT).get("dependencies")
        except ValueError:
            synced = None  # an unreadable watermark file means "not known synced": sync
        if synced == fingerprint:
            return True, "unchanged:" + source
        from ouroboros.platform_layer import subprocess_new_group_kwargs
        from ouroboros.process_containment import seconds_left
        from ouroboros.process_logging import relayed_child_output
        from ouroboros.tools.shell_process import _kill_process_group, contained_popen, retire_tracked, tracked_start

        with relayed_child_output() as output:
            with tracked_start() as publish:
                proc = publish(contained_popen(
                    subprocess.Popen, cmd, cwd=str(_go().REPO_DIR),
                    stdout=output, stderr=output, **subprocess_new_group_kwargs()
                ))
            try:
                returncode = proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                stop_by = time.monotonic() + 10
                _kill_process_group(proc, deadline=stop_by)
                with suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=seconds_left(stop_by))
                raise
            finally:
                exit_confirmed = retire_tracked(proc, deadline=stop_by)
        if returncode != 0:
            raise subprocess.CalledProcessError(returncode, cmd)
        try:
            stamp(_go().DRIVE_ROOT, dependencies=fingerprint)
        except Exception:
            log.warning("Dependency fingerprint not recorded; the next sync runs pip again", exc_info=True)
        _go().append_jsonl(
            _go().DRIVE_ROOT / "logs" / "supervisor.jsonl",
            {
                "ts": _go().utc_now_iso(),
                "type": "deps_sync_ok", "reason": reason, "source": source,
            },
        )
        return True, source
    except Exception as e:
        msg = repr(e)
        if stop_by is not None and not exit_confirmed:
            msg += "; dependency sync process tree exit unconfirmed"
        _go().append_jsonl(
            _go().DRIVE_ROOT / "logs" / "supervisor.jsonl",
            {
                "ts": _go().utc_now_iso(),
                "type": "deps_sync_error", "reason": reason, "source": source, "error": msg,
            },
        )
        return False, msg


def import_test() -> Dict[str, Any]:
    if getattr(sys, 'frozen', False):
        log.info("Skipping import_test in frozen (PyInstaller) mode — modules are bundled.")
        return {"ok": True, "skipped": "frozen"}

    before = _bootstrap_snapshot()
    if before and before == _bootstrap_receipt():  # this exact clean snapshot passed an earlier boot's smoke: record it
        _SMOKED["head"] = before["head"] if before["branch"] == _go().BRANCH_DEV and _go()._recovery_point_checkout() else ""
        return {"ok": True, "skipped": "unchanged_bootstrap"}
    _forget_bootstrap_receipt()
    _SMOKED.clear()
    head = _clean_dev_head()  # read before the smoke: a commit landing during it is not what passed
    r = subprocess.run(
        [sys.executable, "-c", "import ouroboros, ouroboros.agent; print('import_ok')"],
        cwd=str(_go().REPO_DIR),
        capture_output=True, text=True,
    )
    if r.returncode == 0 and head == _clean_dev_head():
        _SMOKED["head"] = head
    if r.returncode != 0:
        _forget_dependency_fingerprint()  # a broken environment is re-synced next time, never skipped
    elif before and before == _bootstrap_snapshot() and not _foreign("Bootstrap receipt"):
        from ouroboros.utils import atomic_write_json
        try:
            atomic_write_json(_bootstrap_receipt_path(), before)
        except OSError:
            log.warning("Bootstrap receipt not recorded; the next boot verifies again", exc_info=True)
    return {"ok": (r.returncode == 0), "stdout": r.stdout, "stderr": r.stderr,
            "returncode": r.returncode}


_SMOKED: Dict[str, str] = {}  # this generation's passing smoke of a clean managed dev checkout


def _clean_dev_head() -> str:
    """HEAD of a clean, boot-identified dev checkout, else ``""``: what a passing smoke proves for
    ``advance_recovery_point`` (an update being finalized, its receipt kept off, counts)."""
    if not _go()._recovery_point_checkout():
        return ""
    out = [_go().git_capture(["git", *args]) for args in (["rev-parse", "--abbrev-ref", "HEAD"], ["status", "--porcelain"],
                                                         ["rev-parse", "HEAD"])]
    clean = not any(rc for rc, _o, _e in out) and out[0][1].strip() == _go().BRANCH_DEV and not out[1][1].strip()
    return out[2][1].strip() if clean else ""


def advance_recovery_point(ready: bool, *, served_sha: str | None = None) -> str:
    """After a ready boot, ``update-ref`` the local recovery branch (never pushed; Save recovery point moves it at
    once) to the commit this process's smoke proved, never live HEAD; returns it, ``""`` when nothing moved."""
    head, ref = _SMOKED.get("head", ""), f"refs/heads/{_go().BRANCH_STABLE}"
    if not ready or not head or (served_sha is not None and served_sha != head):
        return ""
    if _go().git_capture(["git", "rev-parse", "--verify", "--quiet", ref])[1].strip() == head:
        return ""
    rc, _out, err = _go().git_capture(["git", "update-ref", ref, head])
    if rc != 0:
        log.warning("Recovery point not advanced to %s: %s", head[:12], err)
        return ""
    _go().append_jsonl(_go().current_drive_root() / "logs" / "supervisor.jsonl",
                       {"ts": _go().utc_now_iso(), "type": "recovery_point_advanced", "ref": ref, "to": head})
    return head


def _recovery_checkout(reason: str, handoff) -> Tuple[bool, str]:
    """The recovery point, checked out through the store-switch owner: a target that cannot read this
    installation's stores is never started automatically (a typed failure; the owner restores); one that can
    gets the stores handed off, then the branch is checked out as before (the dev branch is never rewritten)."""
    from ouroboros import store_switch

    repo, stable, why = _go().REPO_DIR, _go().BRANCH_STABLE, f"{reason}_fallback_stable"
    target = store_switch.rev_parse(repo, f"refs/heads/{stable}")
    if not target:
        return False, f"Could not resolve the local recovery branch {stable}. Checkout was left unchanged."
    root = _go().current_drive_root()
    try:
        readers = store_switch.target_readers(root, repo, target)
    except TargetReadError as exc:
        return False, f"Could not verify the recovery point {stable} ({target[:12]}): {exc}"
    if any(readers.needs.values()):
        _rc, dev_head, _ = _go().git_capture(["git", "rev-parse", "HEAD"])
        return False, (f"recovery_point_predates_stores: {_go().BRANCH_DEV} {dev_head.strip()[:12] or '?'} failed its "
                       f"import smoke and the recovery point {stable} ({target[:12]}) cannot read this "
                       "installation's stores, so it was not started; use Restore on the Updates page")
    ok, message, _deferred = store_switch.switch_or_reset(
        root, repo, target_sha=target, target_ref=stable, reason=why, door="safe_restart_fallback",
        reset=lambda: _checkout_outcome(stable, why, "rescue_and_reset", recovery_sha=target),
        handoff=handoff, readers=readers)
    return ok, message


def _forget_dependency_fingerprint() -> None:
    try:
        from ouroboros.startup_migrations import stamp
        if not _foreign("Dependency fingerprint reset"):
            stamp(_go().DRIVE_ROOT, dependencies=None)
    except Exception:
        log.warning("Dependency fingerprint not cleared after a failed import test", exc_info=True)


def _checkout_outcome(branch: str, reason: str, unsynced_policy: str, **options: str) -> Tuple[bool, str]:
    """Record the checkout refusal once, preserving Git's words and whether the tree was touched."""
    try:
        return _go().checkout_and_reset(branch, reason=reason, unsynced_policy=unsynced_policy, **options)
    except subprocess.CalledProcessError as exc:
        cmd, detail = refusal_parts(exc)
        _go().append_jsonl(
            _go().current_drive_root() / "logs" / "supervisor.jsonl",
            {"ts": _go().utc_now_iso(), "type": "checkout_step_failed", "reason": reason,
             "target_branch": branch, "cmd": cmd, "returncode": exc.returncode, "stderr": detail},
        )
        message = refusal_text(exc)
        if not getattr(exc, "before_tree_effects", False):
            return False, message
        from ouroboros.store_switch import UnappliedCheckout
        return UnappliedCheckout(False, message)


def _git_said(exc: subprocess.CalledProcessError) -> str:
    output = exc.stderr or exc.output or ""
    return output.decode("utf-8", "replace") if isinstance(output, bytes) else str(output)


def refusal_parts(exc: subprocess.CalledProcessError) -> Tuple[str, str]:
    """The refused command and Git's own stderr, each on one line."""
    cmd = " ".join(map(str, exc.cmd)) if isinstance(exc.cmd, (list, tuple)) else str(exc.cmd)
    return cmd, " ".join(_git_said(exc).split())


def refusal_text(exc: BaseException) -> str:
    """A checkout refusal: a headline line (the step, Git's own first line, what is known of the
    tree), then Git's whole output on the next line. Owner notices show the headline only."""
    if not isinstance(exc, subprocess.CalledProcessError):
        return str(exc)
    cmd, detail = refusal_parts(exc)
    first = next((" ".join(line.split()) for line in _git_said(exc).splitlines() if line.strip()), "no output")
    scope = ("no checkout step had changed the working tree" if getattr(exc, "before_tree_effects", False)
             else "earlier checkout steps may already have changed the working tree")
    return f"`{cmd}` failed (exit {exc.returncode}): {first}; {scope}.\nGit: {detail or 'no output'}"


def safe_restart(
    reason: str,
    unsynced_policy: str = "rescue_and_reset",
) -> Tuple[bool, str]:
    """Checkout dev, sync deps, import-test, else fall back to stable. ``git_ops._restart_keeps_checkout`` instead
    keeps the tree for source-mode Colab (``git_ops_updates.colab_checkout_kind``), a deployment policy, an installed package, disabled updates or
    an unmanaged checkout: deps sync (none under a policy or in a package), import test, a stale managed stamp cleared; a failure is told, never repaired
    with another tree. EVERY unrequested tree move comes here; Update / Rollback call ``checkout_and_reset``."""
    owner = body_owner()
    kept = _go()._restart_keeps_checkout(owner)
    if kept:
        if kept["event"] == "unmanaged_checkout_kept":
            if (outcome := _unarmed_replace(reason, _go().BRANCH_DEV)) and not outcome[0]:
                return outcome
        _go().append_jsonl(
            _go().current_drive_root() / "logs" / "supervisor.jsonl",
            {"ts": _go().utc_now_iso(), "type": kept["event"],
             "reason": reason, "target_branch": _go().BRANCH_DEV, **kept["receipt"]},
        )
        if "facts" in kept:  # the tree did not move: its observed-SHA stamp still describes it
            _record_checkout_facts(kept["facts"], invalidate_bootstrap=False, stamp_observed=False)
        deps_ok, deps_msg = _go().sync_runtime_dependencies(reason=reason)  # an owned body: installs nothing
        if not deps_ok:
            return False, f"Failed deps {kept['where']}: {deps_msg}; the checkout was left untouched."
        t = _go().import_test()
        if t["ok"]:
            return True, kept["ok"]
        if owner:  # an older recovery point is not the program its owner put here
            return False, (f"Import test failed (rc={t.get('returncode', -1)}); no other version or package was "
                           f"tried. {body_status()}")
        return False, f"Import test failed {kept['where']}{_go()._import_failure(t)}; the checkout was left untouched."

    checkout = _checkout_outcome(_go().BRANCH_DEV, reason, unsynced_policy)
    ok, err = checkout
    if not ok:
        return False, f"Failed checkout {_go().BRANCH_DEV}: {err}"

    deps_ok, deps_msg = _go().sync_runtime_dependencies(reason=reason)
    if not deps_ok:
        return False, f"Failed deps for {_go().BRANCH_DEV}: {deps_msg}"

    t = _go().import_test()
    if t["ok"]:
        return True, err if isinstance(checkout, _SkippedReplay) else f"OK: {_go().BRANCH_DEV}"

    _go().append_jsonl(_go().current_drive_root() / "logs" / "supervisor.jsonl",
                       {"ts": _go().utc_now_iso(), "type": "safe_restart_dev_import_failed",
                        "reason": reason, "branch": _go().BRANCH_DEV,
                        "stdout": t.get("stdout", ""), "stderr": t.get("stderr", ""),
                        "returncode": t.get("returncode", -1)})

    if isinstance(checkout, _SkippedReplay):
        return False, f"Import test failed on the unchanged checkout{_go()._import_failure(t)}. {err}"

    from ouroboros.store_switch import current_history_handoff

    handoff, restarting = current_history_handoff(), False
    try:
        ok_s, err_s = _recovery_checkout(reason, handoff)
        if not ok_s:
            return False, (err_s if err_s.startswith("recovery_point_predates_stores")
                           else f"Failed checkout {_go().BRANCH_STABLE}: {err_s}")
        deps_ok_s, deps_msg_s = _go().sync_runtime_dependencies(reason=f"{reason}_fallback_stable")
        if not deps_ok_s:
            return False, f"Failed deps for {_go().BRANCH_STABLE}: {deps_msg_s}"
        if _go().import_test()["ok"]:
            restarting = reason != "bootstrap"  # bootstrap continues in this same process
            return True, f"OK: fell back to {_go().BRANCH_STABLE}"
        return False, "Both branches failed import (dev and stable)"
    finally:
        if not restarting:
            handoff.resume_inline()


def _record_checkout_facts(facts: dict, *, invalidate_bootstrap: bool = True, stamp_observed: bool = True) -> None:
    """Field-update the checkout projection (#1307): never a stale whole-state write."""
    from supervisor import state as sup_state

    if _foreign("Checkout facts"):  # decided first: this launch's receipt, state and stamp stay as they are
        return
    drive = _go().current_drive_root()
    if invalidate_bootstrap:
        # Restore and managed rollback also reach this seam, including a reset
        # back to the same HEAD. They must never inherit an earlier smoke receipt.
        _forget_bootstrap_receipt()
    try:
        sup_state.update_state_for(drive, lambda live: live.update(facts), fallback=_go().update_state)
    except sup_state.StateUnavailable:
        log.warning("Checkout facts not recorded in state: runtime state unavailable", exc_info=True)
        return
    if not stamp_observed:
        return
    try:
        from ouroboros.startup_migrations import stamp
        stamp(drive, observed_state_sha=facts.get("current_sha"))
    except Exception:
        # Bookkeeping never fails a checkout: without the stamp the next start re-imports.
        log.warning("Observed checkout SHA not stamped; the next start re-imports the obligation sets", exc_info=True)


def _dependency_fingerprint(req_path, cmd):
    """Actual requirement bytes, install target/environment and interpreter. A packaged host
    (``OUROBOROS_BUNDLE_DIR`` with its bundle manifest) counts by content: paths inside the bundle are relative
    to it in every field and its identity (``_packaged_host``, app version, ``sys.version``) is hashed, so the
    same app moved, remounted or re-extracted keeps its receipt while another app or Python re-syncs; paths
    outside it (the userbase, a container's venv), flags and the requirements digest stay as they are."""
    import hashlib
    import json
    import site
    import sysconfig
    source = req_path.read_bytes() if req_path.exists() else b"openai>=1.0.0\nrequests"
    purelib = sysconfig.get_path("purelib")
    bundle = os.environ.get("OUROBOROS_BUNDLE_DIR", "").strip()
    host = _packaged_host(bundle, purelib) if bundle else {}

    def at(value):
        relative = _inside_bundle(value, bundle) if host else None
        return value if relative is None else "<bundle>/" + relative

    facts = {"requirements_sha256": hashlib.sha256(source).hexdigest(), "command": [at(part) for part in cmd],
             "interpreter": [at(sys.executable), sys.version, at(sys.prefix), at(sys.base_prefix)],
             "target": [at(site.getuserbase()), at(purelib)],
             "environment": {key: at(os.environ.get(key, "")) for key in
                             ("PYTHONUSERBASE", "PIP_TARGET", "PIP_PREFIX", "PIP_USER", "PIP_CONFIG_FILE", "VIRTUAL_ENV")}}
    if host:
        facts["host"] = {**host, "app_version": os.environ.get("OUROBOROS_APP_VERSION", "")}
    return hashlib.sha256(json.dumps(facts, sort_keys=True).encode("utf-8")).hexdigest()


def _inside_bundle(value, bundle):
    """``value``'s path relative to the bundle root when it is an absolute path inside it (lexically or
    resolved), else ``None``: flags, external destinations and other volumes stay as they are."""
    if not isinstance(value, str) or not os.path.isabs(value):
        return None
    for root, text in ((bundle, value), (os.path.realpath(bundle), os.path.realpath(value))):
        try:
            relative = os.path.relpath(os.path.abspath(text), os.path.abspath(root))
        except ValueError:  # another Windows drive
            continue
        if relative != os.pardir and not relative.startswith(os.pardir + os.sep):
            return relative.replace(os.sep, "/")
    return None


@functools.lru_cache(maxsize=None)
def _packaged_host(bundle, purelib):
    """The packaged host's identity, read once per process (``{}`` without a bundle manifest); distributions come from
    the bundle's own purelib folder names (``name-version.dist-info``), never a venv the sync itself writes."""
    import platform
    from ouroboros.utils import read_json_dict
    manifest = read_json_dict(pathlib.Path(bundle) / "repo_bundle_manifest.json") or {}
    if not manifest:
        return {}
    try:
        names = ([entry.rsplit(".", 1)[0] for entry in os.listdir(purelib) if entry.endswith((".dist-info", ".egg-info"))]
                 if _inside_bundle(purelib, bundle) is not None else [])
    except OSError:
        names = []
    return {"cache_tag": sys.implementation.cache_tag, "machine": platform.machine(),
            "source_sha": manifest.get("source_sha", ""), "bundle_sha256": manifest.get("bundle_sha256", ""),
            "distributions": sorted("==".join(name.rsplit("-", 1)) for name in names)}


def _bootstrap_receipt_path() -> pathlib.Path:
    return _go().DRIVE_ROOT / "state" / "git_bootstrap.json"


def _bootstrap_receipt() -> dict:
    """The receipt both boot shortcuts reuse; ``{}``, never opened, over another checkout's data root (#4696)."""
    if _foreign("Bootstrap receipt reuse"):
        return {}
    from ouroboros.utils import read_json_dict
    return read_json_dict(_bootstrap_receipt_path()) or {}


def _forget_bootstrap_receipt() -> None:
    # Invalidation must finish before a tree mutation can reuse the same HEAD.
    if not _foreign("Bootstrap receipt invalidation"):
        _bootstrap_receipt_path().unlink(missing_ok=True)


def _foreign(what: str) -> str:
    """``launch_roots.foreign_checkout`` for git_ops' own pair: ``what`` skips another checkout's data root (#4696)."""
    from ouroboros.launch_roots import foreign_checkout
    if why := foreign_checkout(_go().current_repo_dir(), _go().current_drive_root()):
        log.warning("%s skipped: %s", what, why)
    return why


def _bootstrap_snapshot() -> Optional[dict]:
    """Current clean checkout and dependency identity; unknown/active work is no proof.

    Transaction markers (including corrupt ones) force the ordinary bootstrap.
    Reads are addressed; no history or remote fetch participates in the proof.
    The receipt this snapshot is compared with is written only by a successful
    import smoke; a failed or interrupted smoke certifies no later boot.
    """
    import json
    from ouroboros.body_adoption import holds_checkout

    try:
        repo, drive = _go().REPO_DIR, _go().DRIVE_ROOT
        if (_go()._bootstrap_pin_marker_path().exists() or _go()._update_intent_marker_path().exists()
                or holds_checkout(drive, repo)):
            return None
        git_dir = _go()._git_dir()
        if not git_dir.exists():  # no checkout of its own: Git here could only answer for an enclosing one
            return None
        if git_dir.is_file():
            rc, path, _ = _go().git_capture(["git", "rev-parse", "--absolute-git-dir"])
            if rc or not path:
                return None
            git_dir = pathlib.Path(path.strip())
        if any((git_dir / name).exists() for name in _go()._bootstrap_git_markers()):
            return None
        campaign_path = drive / "state" / "evolution_campaign.json"
        if campaign_path.exists():
            campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
            tx = campaign.get("active_transaction")
            if campaign.get("status") in {"active", "paused"} and isinstance(tx, dict) and not tx.get("commit_sha"):
                return None
        rc, dirty, _ = _go().git_capture(["git", "status", "--porcelain"])
        if rc or dirty:
            return None
        rc, head, _ = _go().git_capture(["git", "rev-parse", "HEAD"])
        if rc or not head:
            return None
        rc, branch, _ = _go().git_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])
        if rc or not branch:
            return None
        cmd, _, requirements = _dependency_install_plan(repo)
        return {"schema_version": 1, "repo": str(repo.resolve()), "head": head.strip(),
                "branch": branch.strip(), "dependencies": _dependency_fingerprint(requirements, cmd)}
    except Exception:
        log.debug("Bootstrap identity unavailable; running the ordinary checks", exc_info=True)
        return None
