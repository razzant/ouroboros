"""Managed-update merge engine (P2): a REAL git 3-way merge in an isolated temp worktree,
the apply / rollback / smoke / finalize primitives, and a FAIL-CLOSED update lock.

Kept OUT of ``git_ops`` (module-size discipline) but depends on it for the live-repo git
helpers — referenced via the ``git_ops`` module object (``_g.X``) so a test that
monkeypatches ``git_ops.REPO_DIR`` / ``_managed_update_target`` / ``_git_dir`` /
``DRIVE_ROOT`` is followed by these primitives. Control plane: ``ouroboros.gateway.control``
orchestrates lock → kill workers → re-plan → rescue → tx marker → apply → smoke → restart.

Transaction marker fields: ``m0_tree`` is the mechanical-merge tree, the baseline an assisted
resolution is reviewed against; it is pinned when the merge is materialized and backfilled on
resume only while absent, else ``m0_missing_reason`` records the gap, and the commit gate checks
only that one of the two is present. ``tests_evidence`` is resolver-writable forensics that
survives phase writes. ``stash_sha`` / ``local_work_carrier`` name the stash holding the owner's
local work until it is restored; ``failed_update_ref`` is the branch that keeps a rolled-back attempt.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import ExitStack, contextmanager
from typing import Any, Dict, List, Optional, Tuple

from ouroboros.git_observation import local_git_objects
from ouroboros.utils import append_jsonl, utc_now_iso
from supervisor import git_ops as _g, git_ops_updates as _checkout
from supervisor.git_ops_updates import UPDATE_TX_MARKER_NAME as UPDATE_TX_MARKER_NAME
# Candidate primitives live in supervisor.update_candidate (module-size split);
# re-exported: every caller and test reaches them via this module (F401 intended).
from supervisor.update_candidate import (  # noqa: F401
    _MERGE_NEUTRAL_FLAGS, _git_run, _merge_head_sha, _preserve_failed_update_attempt,
    _rev_parse, existing_failed_update_ref, live_unmerged_paths, capture_update_step,
    UpdateTxCorrupt, managed_assisted_marker_check, managed_tests_evidence_covers,
    record_managed_tests_evidence,
    record_managed_tests_proof, update_tx_phase, update_tx_phase_or_keep,
    worktree_snapshot_tree,
    find_update_stash_sha, restore_stash_with_marker, restore_update_stash,
    stash_local_changes_for_update, lookup_update_stash, stash_recovery_command,
    destructive_apply_guard, project_version_carriers,
    quarantine_corrupt_update_tx_marker, StashRestoreResult,
    RESOLVER_POOL, ensure_assisted_resolver_ready, refuse_unready_boot_resolver, resolver_slot_owed,
)
# Re-export the planner, materializer and history comparison through the same facade.
from supervisor.update_merge_plan import (  # noqa: F401
    _build_clean_merge_commit, detect_duplicate_local_commits, materialize_assisted_merge_live, plan_managed_update_merge,
)
from supervisor.update_recovery import (
    ABANDON_INTENT_CLEANUP as _ABANDON_INTENT_CLEANUP, boot_outcome_notice as boot_outcome_notice,
    cleanup_observed as _cleanup_observed, observed as _observed, rollback_incomplete as _rollback_incomplete,
    ProjectionInventoryUnavailable, assisted_owner_control, assisted_start_count, observe_assisted_checkout as _observe_assisted_checkout,
    assisted_boot_merge_head as _assisted_boot_merge_head, assisted_head_state,
    assisted_authority_fingerprint as assisted_authority_fingerprint, assisted_hold_identity as _assisted_hold_identity,
    ASSISTED_AWAITS_DISPATCH, AssistedAdmission, assisted_boot, resolver_slot_ready,
    assisted_writer_gate_reason_from_metadata as assisted_writer_gate_reason_from_metadata,
    recorded_stash_note, reestablish_merge_head as reestablish_merge_head, stash_recovery_details, stash_restore_disclosure,
    boot_rollback_disclosure, saved_rollback_disclosure, with_rollback_disclosure,
)
_assisted_head_state = assisted_head_state  # checkout observation calls back through this facade

# Strict readers accept legacy unstamped/schema-1 transactions. Stash restoration
# and a rollback carrying stashed work need schema 2 BEFORE checking out old code:
# a legacy rollback can otherwise restore, clear its marker and reset the returned
# files on its own restart. Completed rollback hands schema 1's existing clear-only
# phase across that restart. Interrupted schema-2 recovery needs this reader or
# deliberate owner recovery; backward refusal is not automatic recovery.
UPDATE_TX_SCHEMA_VERSION = 2

# ``dict.get`` sentinel distinguishing a MISSING ``_schema_version`` key (the
# accepted pre-7.0 unstamped form) from an explicit stored ``null`` (corrupt).
_SCHEMA_STAMP_ABSENT = object()


def managed_update_constitution_present(ref: str = "HEAD") -> bool:
    """Whether *ref* keeps the non-empty regular BIBLE.md blob required by P4."""
    from supervisor.update_source import official_ref_has_constitution

    return official_ref_has_constitution(ref, repo_dir=_g.REPO_DIR)


def _update_tx_marker_path():
    return _g._git_dir() / UPDATE_TX_MARKER_NAME


def read_update_tx() -> Dict[str, Any]:
    from ouroboros.utils import read_json_dict
    if _checkout.colab_checkout_kind(_g.current_repo_dir()) == "foreign":
        return {}
    return read_json_dict(_update_tx_marker_path()) or {}


def write_update_tx(payload: Dict[str, Any]) -> None:
    from ouroboros.contracts.schema_versions import with_schema_version
    from ouroboros.utils import atomic_write_json

    protected_restore = payload.get("stash_restore") or (
        payload.get("phase") == "rolling_back" and payload.get("stash_sha")
    )
    with _g.bootstrap_transition_lock():
        if _checkout.colab_checkout_kind(_g.current_repo_dir()) == "foreign":
            raise RuntimeError(_checkout.FOREIGN_COLAB_CHECKOUT)
        atomic_write_json(
            _update_tx_marker_path(),
            with_schema_version(payload, 2 if protected_restore else 1),
            trailing_newline=True,
        )


def clear_update_tx() -> Optional[bool]:
    """Unlink the transaction marker, preserving busy versus cleanup failure.

    ``None`` means the transition lock was busy and the marker remains the
    authoritative recovery record. ``False`` means an actual unlink/read/write
    failure after the cleanup attempt; callers may then record the existing
    cleanup-failure phase.
    """
    from supervisor.git_ops import BootstrapTransitionBusy

    try:
        with _g.bootstrap_transition_lock():
            if _checkout.colab_checkout_kind(_g.current_repo_dir()) == "foreign":
                return False  # diagnostic copy; never consume it
            try:
                _update_tx_marker_path().unlink()
            except FileNotFoundError:
                return True
            return True
    except BootstrapTransitionBusy:
        _g.log.warning("Update transaction marker cleanup deferred: bootstrap transition is busy")
        return None
    except Exception:
        _g.log.warning("Failed to clear update tx marker", exc_info=True)
        return False


_ASSISTED_PHASES = ("materializing_assisted", "assisted_resolution", "committing_assisted")
GATE_BLOCKED_PHASE = "gate_blocked"
_UPDATE_LOCK_HELD = False
# The completion outcome is recorded and only the tx-marker unlink failed:
# recovery retries that cleanup and must never roll back. A
# separate phase — not a gate_blocked sub-kind — because gate_blocked's boot
# contract ("a refused merge: fresh rollback, never promotion") stays exact.
MARKER_CLEANUP_RETRY_PHASE = "marker_cleanup_retry"
_PRE_RESTART_SMOKE_PENDING = "pending"
_PRE_RESTART_SMOKE_PASSED = "passed"
_unrecorded_assisted_hold: tuple[str, str, str] | None = None
_server_assisted_authority: AssistedAdmission | None = None


def set_assisted_admission_generation(*, serving: bool, body_stop=None) -> None:
    """Before serving, require current resolver proof; workers keep their durable commit checks."""
    global _server_assisted_authority
    _server_assisted_authority = AssistedAdmission(body_stop, os.getpid()) if serving else None


def _assisted_boot_stopping() -> bool:
    boot, admission = assisted_boot.get(), _server_assisted_authority
    return boot is not None and (admission is None or admission.body_stop is not boot.body_stop or boot.stopping())


def _authorize_assisted_admission(tx: dict) -> None:
    admission = _server_assisted_authority
    if admission is not None and not _assisted_boot_stopping():
        admission.proof = _assisted_hold_identity(tx)  # a late write can only change its retired object


def assisted_task_metadata_authorizes(
    tx: Dict[str, Any], task_metadata: Optional[Dict[str, Any]]
) -> bool:
    authority = _server_assisted_authority  # a forked worker cannot inherit this server-only gate
    return bool(
        (authority is None or authority.pid != os.getpid() or (authority.proof == _assisted_hold_identity(tx)
         and (authority.body_stop is None or not authority.body_stop.is_set()) and authority is _server_assisted_authority))
        and not assisted_recovery_held(tx) and assisted_writer_gate_reason_from_metadata(task_metadata)
        == assisted_writer_gate_reason(tx)
    )


def assisted_recovery_held(tx: Dict[str, Any]) -> bool:
    """Boot could not authorize this recovery. This read runs no Git, including during admission."""
    return tx.get("phase") in _ASSISTED_PHASES and bool(tx.get("assisted_recovery_hold") or (
        _unrecorded_assisted_hold and _unrecorded_assisted_hold in (_assisted_hold_identity({}), _assisted_hold_identity(tx))))


def assisted_writer_gate_reason(tx: Dict[str, Any]) -> str:
    return f"managed_update:assisted:{assisted_authority_fingerprint(tx)}"


def release_assisted_writer_gate_after_task(
    task_metadata: Optional[Dict[str, Any]],
) -> bool:
    """Release the server latch after a worker cleared the durable tx on rollback."""
    reason = assisted_writer_gate_reason_from_metadata(task_metadata)
    if not reason:
        return False
    try:
        lock_fh = acquire_update_lock()
    except RuntimeError:
        return False
    try:
        if active_update_tx():
            return False
        from supervisor.workers import open_repo_writer_admission_after_update_abort

        return open_repo_writer_admission_after_update_abort(expected_reason=reason)
    finally:
        release_update_lock(lock_fh)


def mark_update_tx_gate_blocked(reason: str, detail: str = "", *, cleanup_only: bool = False) -> bool:
    """Re-phase a valid live tx to ``gate_blocked`` with full failure evidence.

    Boot's ``gate_blocked`` branch RETRIES the rollback (never a terminal stop),
    while the pre-gate phase comes OFF the marker: a refused merge left in
    ``committing_assisted`` reads to boot recovery as "died mid-commit" and gets
    promoted without the gate rerunning. Only a VALID live tx is re-marked
    (returns True): an absent marker would mint a permanent phantom transaction,
    and a corrupt one keeps its raw evidence for the owner (both return False)."""
    status, tx = read_update_tx_strict()
    if status != "valid":
        _log_supervisor({
            "type": "managed_update_gate_blocked_skipped",
            "reason": str(reason or "managed_update_gate_failed"),
            "marker_status": status,
        })
        return False
    tx.update({
        "gate_blocked_from_phase": str(tx.get("phase") or ""),
        "phase": MARKER_CLEANUP_RETRY_PHASE if cleanup_only else GATE_BLOCKED_PHASE,
        "gate_blocked_reason": str(reason or "managed_update_gate_failed"),
        "gate_blocked_detail": str(detail or ""),
        "gate_blocked_at": utc_now_iso(),
    })
    write_update_tx(tx)
    _log_supervisor({
        "type": "managed_update_gate_blocked",
        "reason": tx["gate_blocked_reason"],
        "detail": tx["gate_blocked_detail"],
    })
    return True


def read_update_tx_strict(*, distinguish_unreadable: bool = False) -> Tuple[str, Dict[str, Any]]:
    """Strict tx read for safety-critical gates (commit authorization, tx-active rejection):
    return ``(status, tx)`` where status is ``"absent"`` / ``"valid"`` / ``"corrupt"`` /
    ``"future"``. A marker that exists but is unreadable/invalid is ``corrupt`` — callers
    MUST fail closed rather than treat it as ``absent``. The locked boot retry asks to
    distinguish ``unreadable`` I/O from parsed corruption before quarantine.

    Schema admission (F14 N−1 shim): an UNSTAMPED marker — the key ABSENT —
    is the accepted pre-7.0 form and reads ``valid``: the boot finalizer must
    drive a transaction the N−1 updater recorded. An integer stamp above
    ``UPDATE_TX_SCHEMA_VERSION`` is ``future`` (recorded by a newer release;
    the raw tx is returned as evidence but no caller may interpret or
    overwrite it); ANY present non-integer stamp — an explicit ``null``
    included — is ``corrupt`` (no writer ever stamps ``null``, so it is a
    damaged stamp, not the legacy unstamped form)."""
    path = _update_tx_marker_path()
    if not path.is_file() or _checkout.colab_checkout_kind(_g.current_repo_dir()) == "foreign":
        return "absent", {}  # a foreign marker is not operational authority
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        return ("unreadable" if distinguish_unreadable else "corrupt"), {}
    except (ValueError, RecursionError):
        return "corrupt", {}
    if not isinstance(raw, dict) or not raw:
        return "corrupt", {}
    from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY

    stamp = raw.get(SCHEMA_VERSION_KEY, _SCHEMA_STAMP_ABSENT)
    if stamp is not _SCHEMA_STAMP_ABSENT:
        if isinstance(stamp, bool) or not isinstance(stamp, int) or stamp < 1:
            return "corrupt", {}
        if stamp > UPDATE_TX_SCHEMA_VERSION:
            return "future", raw
    return "valid", raw


def active_update_tx() -> Dict[str, Any]:
    """Return the active tx dict if a (valid, corrupt or future) marker is present, else
    ``{}``. A corrupt or future marker counts as ACTIVE (fail-closed) so a second apply
    cannot proceed over it."""
    status, tx = read_update_tx_strict()
    if status == "absent":
        return {}
    return tx or {"phase": "corrupt"}


def assisted_checkout_active() -> bool:
    """A boot may already have conflict markers or will re-materialize them."""
    status, tx = read_update_tx_strict()
    return status == "valid" and tx.get("phase") in _ASSISTED_PHASES


def authorized_assisted_task_strict(
    task_id: str, task_metadata: Optional[Dict[str, Any]] = None
) -> Tuple[str, Dict[str, Any]]:
    """Typed variant of ``authorized_assisted_task``: ``(marker_status, tx)``.

    ``marker_status`` is the raw ``read_update_tx_strict`` status, so a caller
    that must distinguish REAL marker corruption from an honest "not the
    resolver" (the authority predicate's loud A4 channel) can read it here.
    ``tx`` is non-empty only for the authorized resolver of a valid assisted
    tx — every authorization miss, corruption included, yields ``{}``."""
    status, tx = read_update_tx_strict()
    if status != "valid":
        return status, {}
    if str(tx.get("phase") or "") not in _ASSISTED_PHASES:
        return status, {}
    if str(tx.get("task_id") or "") != str(task_id or ""):
        return status, {}
    if not assisted_task_metadata_authorizes(tx, task_metadata):
        return status, {}
    return status, tx


def authorized_assisted_task(
    task_id: str, task_metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Return the active assisted tx only for its host-enqueued resolver task."""
    return authorized_assisted_task_strict(task_id, task_metadata)[1]


def assisted_resume_authorizes(task: Dict[str, Any], stored: Dict[str, Any]) -> bool:
    """Whether boot recovery's same-id resume is this restore-held resolver row's handoff authority.

    ``enqueue_assisted_resolution_task`` marks only a held row whose result it read as
    readable and non-terminal. Release re-reads both: a lost, unreadable, terminal or
    cancel-requested result, or another transaction, keeps the hold. This continues a
    possibly dispatched run; it never proves a first dispatch.
    """
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, STATUS_CANCEL_REQUESTED

    marker = task.get("_managed_update_resume")
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    managed = metadata.get("managed_update") if isinstance(metadata.get("managed_update"), dict) else {}
    return bool(isinstance(marker, dict) and marker.get("authority_fingerprint")
                and marker["authority_fingerprint"] == managed.get("authority_fingerprint")
                and stored and stored.get("status") not in _TRULY_TERMINAL_STATUSES | {STATUS_CANCEL_REQUESTED}
                and authorized_assisted_task(str(task.get("id") or ""), metadata))


def create_rescue_local_ref(local_snapshot: str) -> str:
    """Pin the given sha — the durable carrier of the owner's uncommitted+untracked work
    (the STASH commit since the stash-first order; the synthetic local snapshot on legacy
    transactions) — to a branch so a later rollback / git-gc can never lose it. Returns
    the branch name."""
    short = (local_snapshot or "")[:12]
    name = f"rescue-local-{short}"
    if local_snapshot:
        rc, _out, _err = _g.git_capture(["git", "branch", "-f", name, local_snapshot])
        if rc == 0 and _rev_parse(name) == local_snapshot:
            return name
    return ""


def acquire_update_lock(*, restart: bool = False):
    """Acquire the managed-update lock while serializing the ownership decision.

    The short bootstrap lock is released after the durable update lock is held; adoption authorization then
    probes the managed lock and cannot claim the checkout after this admission point. The long update operation
    keeps only ``managed_update.lock``. An ``authorized`` handoff holds nothing (``holds_checkout``): it refuses
    an update, never the ``restart`` that binds it or leaves it to the next boot (``_safe_restart_serialized``).
    """
    from ouroboros.platform_layer import file_lock_exclusive_nb
    from supervisor.git_ops import bootstrap_transition_lock

    transition = bootstrap_transition_lock()
    transition.__enter__()
    try:
        from ouroboros import body_adoption
        phase = body_adoption.read(_g.DRIVE_ROOT).get("phase")
        if phase in {"armed", "switching", "switched", "stuck"} or (phase == "authorized" and not restart):
            raise RuntimeError("body adoption owns the checkout")
        lock_dir = _g.DRIVE_ROOT / "locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        fh = (lock_dir / "managed_update.lock").open("a+")
        try:
            file_lock_exclusive_nb(fh.fileno())  # raises OSError if already held
        except OSError as exc:
            fh.close()
            raise RuntimeError("managed_update.lock is held by another update operation") from exc
        global _UPDATE_LOCK_HELD
        _UPDATE_LOCK_HELD = True
        transition.__exit__(None, None, None)
        return fh
    except Exception:
        transition.__exit__(*sys.exc_info())
        raise


def release_update_lock(fh) -> None:
    from ouroboros.platform_layer import file_unlock

    global _UPDATE_LOCK_HELD
    _UPDATE_LOCK_HELD = False
    try:
        file_unlock(fh.fileno())
    except Exception:
        pass
    try:
        fh.close()
    except Exception:
        pass


def managed_update_lock_held(data_dir: Optional[pathlib.Path] = None) -> bool:
    """Probe the managed-update lock without taking ownership or waiting."""
    from ouroboros.platform_layer import file_lock_exclusive_nb, file_unlock

    root = pathlib.Path(data_dir) if data_dir is not None else _g.DRIVE_ROOT
    if _UPDATE_LOCK_HELD and root.resolve(strict=False) == pathlib.Path(_g.DRIVE_ROOT).resolve(strict=False):
        return True
    path = root / "locks" / "managed_update.lock"
    if not path.exists():
        return False
    try:
        probe = path.open("a+")
    except OSError:
        return True
    try:
        try:
            file_lock_exclusive_nb(probe.fileno())
        except OSError:
            return True
        file_unlock(probe.fileno())
        return False
    finally:
        probe.close()


def apply_managed_merge_update(branch: str, merge_commit: str) -> Tuple[bool, str]:
    """Land a prepared merge commit on the LIVE repo. Caller MUST already hold the update
    lock, have stopped workers, written the rescue + tx markers, and stashed dirty local
    work (Q1=C: the stash — plus the rescue — carries it; committed history never does),
    so the worktree is reset away here. Returns (ok, message)."""
    if not merge_commit:
        return False, "no merge_commit to apply"
    for step, (cmd, failure) in enumerate((
        (["git", "reset", "--hard", "HEAD"], "reset before apply failed"),
        (["git", "clean", "-fd"], "clean before apply failed"),
        (["git", "checkout", "-B", branch, merge_commit], f"checkout -B {branch} {merge_commit[:12]} failed"),
        (["git", "reset", "--hard", merge_commit], f"reset --hard {merge_commit[:12]} failed"),
        (["git", "clean", "-fd"], "clean after apply failed"),
    )):
        rc, _out, error = capture_update_step(cmd, first=step == 0)
        if rc:
            return False, f"{failure}: {error}"
    return True, f"applied merge {merge_commit[:12]} to {branch}"


@contextmanager
def _before_rollback_tree_effects(proven: bool = True):
    """Retain the original failure and its phase at a preparation-only boundary."""
    try:
        yield
    except Exception as exc:
        if proven:
            exc.before_tree_effects = True
        raise


def rollback_managed_update(
    reason: str = "update_rollback", *, reopen_writer_admission: bool = True
) -> Tuple[bool, str]:
    """Roll a failed managed update back to the pre-update SHA in the tx marker. Preserves
    the failed candidate — an uncommitted resolution included — on the deterministic
    branch ``failed-update-<target12>`` for inspection and retry, hard-resets the branch
    to pre_update_sha and cleans unless that verified target already holds, and logs. Boot
    recovery retains a clear-only transaction until the restored process starts, protecting
    returned work from bootstrap reset; other callers clear it immediately. Does NOT push
    (manual Restore likewise stays local).

    Marker admission is STRICT (F14): a FUTURE-schema marker was recorded by a newer
    release — this code cannot interpret its semantics, so the rollback refuses typed
    BEFORE any marker write or destructive reset/checkout/clean (the raw marker stays
    byte-identical, left for the owner); a corrupt marker keeps its raw evidence and
    refuses on the missing pre_update_sha exactly as before."""
    from ouroboros.store_switch import UnappliedCheckout

    with _before_rollback_tree_effects():
        status, tx = read_update_tx_strict()
    if status == "future":
        return UnappliedCheckout(False, "update tx marker was recorded by a newer version of Ouroboros; "
                               "rollback refuses to interpret it — marker left untouched for the owner")
    pre = str(tx.get("pre_update_sha") or "")
    branch = str(tx.get("pre_update_branch") or _g.BRANCH_DEV)
    if not pre:
        return UnappliedCheckout(False, "no pre_update_sha in update tx marker")
    if detail := _checkout.boot_checkout_refusal(_g.current_repo_dir()):
        return UnappliedCheckout(False, f"Git could not verify the checkout for rollback: {detail}")
    # Read the write-ahead fact BEFORE phase writes or any reset. A restore
    # may have changed files even when its final marker never reached disk.
    if tx.get("stash_restore"):
        result = restore_stash_with_marker(tx, "rollback_resume")
        note = stash_recovery_details(tx, result.note)
        rc_h, head, _he = _g.git_capture(["git", "rev-parse", "--verify", "HEAD"])
        rc_b, current_branch, _be = _g.git_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])
        if rc_h != 0 or head != pre or rc_b != 0 or current_branch != branch:
            return False, "rollback left the current checkout unchanged after stash recovery; " + note
        if not _g._clear_update_intent():
            return False, "rollback could not clear update intent; " + note
        return _finish_rollback(tx, pre, branch, reason, result, reopen_writer_admission)
    # A first rollback's preparation cannot move the checkout. A resumed marker
    # may follow tree effects from an earlier attempt even if this call has run none.
    fresh_rollback = tx.get("phase") not in {"rolling_back", MARKER_CLEANUP_RETRY_PHASE} and not tx.get("stash_restored")
    with _before_rollback_tree_effects(fresh_rollback):
        tx["phase"] = "rolling_back"
        tx["rollback_reason"] = str(reason or "update_rollback")
        write_update_tx(tx)
        # Legacy stash_restored: if HEAD and branch match, skip reset and re-apply.
        resume_with_restored_work = False
        if tx.get("stash_restored"):
            rc_rh, resumed_head, _rhe = _g.git_capture(["git", "rev-parse", "--verify", "HEAD"])
            rc_rb, resumed_branch, _rbe = _g.git_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])
            resume_with_restored_work = (rc_rh == 0 and resumed_head == pre and rc_rb == 0 and resumed_branch == branch)
        # Disarm launcher replay before touching the tree; rolling_back can resume.
        if not _g._clear_update_intent():
            message = "rollback could not clear update intent before restoring the repository"
            return UnappliedCheckout(False, message) if fresh_rollback else (False, message)
    if resume_with_restored_work:
        return _finish_rollback(tx, pre, branch, reason, StashRestoreResult("restored"), reopen_writer_admission)

    def _fail(message: str, *, unapplied: bool = False) -> Tuple[bool, str]:
        # Drop the marker (best-effort) so a RETRY re-rescues the tree it actually finds.
        if tx.pop("rollback_rescue", None) is not None:
            try:
                write_update_tx(tx)
            except Exception:
                _g.log.warning("could not drop the stale rollback_rescue marker", exc_info=True)
        return UnappliedCheckout(False, message) if unapplied else (False, message)

    with _before_rollback_tree_effects(fresh_rollback):
        # The saved rescue and branch keep failed work; neither changes the tree.
        if not tx.get("rollback_rescue"):
            _g.rescue_into_tx(tx, key="rollback_rescue", reason=str(reason), context="rollback", writer=write_update_tx)
        if failed_ref := _preserve_failed_update_attempt(tx):
            tx["failed_update_ref"] = failed_ref
            write_update_tx(tx)
        # Skip tree commands only for the verified target, without an unfinished Git operation.
        in_place = not _rollback_target_unmet(pre, branch) and not any(
            (_g._git_dir() / name).exists()
            for name in ("CHERRY_PICK_HEAD", "REVERT_HEAD", "sequencer", "rebase-merge", "rebase-apply"))
    if not in_place:
        from ouroboros.gateway.history_reader import reader
        from supervisor.git_ops_reset import _index_lock_refused

        if blocked := reader.retire_for_checkout(_g.current_drive_root()):
            return _fail(blocked, unapplied=fresh_rollback)
        for step, (cmd, failure) in enumerate((
                (["git", "reset", "--hard", "HEAD"], "rollback reset failed before checkout"),
                (["git", "clean", "-fd"], "rollback clean failed before checkout"),
                (["git", "checkout", "-B", branch, pre], f"rollback checkout -B {branch} {pre[:12]} failed"),
                (["git", "reset", "--hard", pre], f"rollback reset --hard {pre[:12]} failed"),
                (["git", "clean", "-fd"], "rollback clean failed"))):
            rc, out, error = _g.git_capture(cmd)
            if rc != 0:
                unapplied = fresh_rollback and step == 0 and _index_lock_refused(
                    cmd, subprocess.CompletedProcess(cmd, rc, out, error))
                return _fail(f"{failure}: {error}", unapplied=unapplied)
        detail = _rollback_target_unmet(pre, branch)
        if detail:
            return _fail(f"rollback could not be verified: {detail}")
    result = restore_stash_with_marker(tx, "rollback")
    return _finish_rollback(tx, pre, branch, reason, result, reopen_writer_admission, in_place=in_place)


def _rollback_target_unmet(pre: str, branch: str) -> str:
    """Why the checkout is not the rollback target (``""`` when it is: HEAD at ``pre`` on ``branch``, clean
    tree and index, no merge in progress, constitution present)."""
    rc_h, head, head_error = _g.git_capture(["git", "rev-parse", "--verify", "HEAD"])
    rc_b, current, branch_error = _g.git_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    rc_s, status, status_error = _g.git_capture(["git", "status", "--porcelain"])
    if (rc_h != 0 or head != pre or rc_b != 0 or current != branch or rc_s != 0 or status.strip()
            or _merge_head_sha() or not managed_update_constitution_present("HEAD")):
        return head_error or branch_error or status_error or "rollback verification mismatch"
    return ""


def _finish_rollback(
    tx: Dict[str, Any], pre: str, branch: str, reason: str,
    result: StashRestoreResult, reopen_writer_admission: bool, *, in_place: bool = False,
) -> Tuple[bool, str]:
    """Finish the effect, retaining boot custody until the restored process starts.
    ``in_place``: the checkout was verified already at ``pre``; no rollback command rewrote it."""
    disclosure = stash_restore_disclosure(tx, result)
    stash_note = disclosure.pop("stash_note", "")
    held = recorded_stash_note(str(tx.get("stash_sha") or ""), stash_note)  # every failed exit: facts, no command
    if not result.complete:
        return False, held
    from supervisor.git_ops_reset import _record_checkout_facts

    # The next bootstrap preserves the handoff instead of checking out again.
    # Publish the verified checkout through the same owner as ordinary reset.
    _record_checkout_facts({"current_branch": branch, "current_sha": pre})
    # Keep the resolver's immutable release identity if a same-process handoff
    # fails after clearing the tx; its task_done hook can then retry that gate.
    gate_reason = (assisted_writer_gate_reason(tx) if reopen_writer_admission and tx.get("task_id")
                   else "managed_update:rollback")
    try:
        from supervisor.workers import handoff_repo_writer_admission

        # Only this process's matching Apply owns a return while its marker is being cleared.
        prior = (gate_reason if tx.get("task_id") else
                 "managed_update:replace_recovery" if tx.get("strategy") == "replace" else "managed_update:smart")
        handoff_repo_writer_admission(gate_reason, replacing=prior if reopen_writer_admission else "")
    except Exception:
        return False, "rollback restored the repository but could not close writer admission; " + held
    rescue = tx.get("rollback_rescue") if isinstance(tx.get("rollback_rescue"), dict) else {}
    tx["rollback_outcome"] = "not_applied" if in_place and (tx.get("git_failure") or {}).get("before_tree_effects") else "rolled_back"
    if not _log_supervisor(
        {"type": "managed_update_rolled_back", "reason": reason,
         "pre_update_sha": pre, "branch": branch, **({"checkout_already_restored": True} if in_place else {}),
         "stash_note": stash_note, "stash_restore_status": result.status,
         "error": str(tx.get("rollback_error") or ""),
         **(tx.get("git_failure") or {}),
         "outcome": tx["rollback_outcome"],
         **({"failed_update_ref": tx["failed_update_ref"]} if tx.get("failed_update_ref") else {}),
         **{f"rescue_{key}": rescue[key] for key in ("path", "ref", "ts") if rescue.get(key)},
         **({"rescue_error": tx["rollback_rescue_error"]} if tx.get("rollback_rescue_error") else {})},
    ):
        return False, "rollback completed but its recovery event could not be saved; " + held
    if not reopen_writer_admission:
        # The effect and its evidence are complete. Old readers know this phase
        # means ONLY unlink, and their bootstrap refuses to reset over it. Keep
        # the truthful legacy success flag/OID, never forge success for a handoff.
        handoff = {key: value for key, value in tx.items() if key != "stash_restore"}
        handoff.update(phase=MARKER_CLEANUP_RETRY_PHASE,
                       gate_blocked_reason="rollback_restart_pending",
                       gate_blocked_detail=held,
                       stash_restore_status=disclosure.get("stash_restore_status", ""))
        try:
            write_update_tx(handoff)
        except Exception:
            _g.log.warning("rollback restart handoff could not be saved", exc_info=True)
            return False, "rollback completed but its restart handoff could not be saved; " + held
    elif (cleared := clear_update_tx()) is not True:
        return False, ("rollback restored the repository but another bootstrap transition is active; "
                       "update marker remains; " + held) if cleared is None else (
                           "rollback restored the repository but could not clear update transaction; " + held)
    if reopen_writer_admission:
        try:
            from supervisor.workers import open_repo_writer_admission_after_update_abort

            if not open_repo_writer_admission_after_update_abort(expected_reason=gate_reason):
                return False, "rollback restored the repository; saved-work handoff remains held; " + held
        except Exception:
            _g.log.warning("rollback restored the repository but could not reopen writer admission", exc_info=True)
            return False, "rollback restored the repository but could not reopen writer admission; " + held
    message = (f"update not applied; checkout remains at {pre[:12]}" if in_place and
               (tx.get("git_failure") or {}).get("before_tree_effects") else f"rolled back to {pre[:12]}") + (
        "; the checkout already matched it and needed no reset/checkout" if in_place else "")
    if tx.get("failed_update_ref"):
        message += f"; the attempt is preserved on branch {tx['failed_update_ref']}"
    if stash_note:
        message += f"; {stash_note}"
    boot_rollback_disclosure.get({}).update(disclosure)  # read only by the boot finalizer
    return True, message


def enqueue_assisted_resolution_task(tx: Dict[str, Any]) -> Optional[str]:
    """Enqueue (front) the single authorized resolution task for an assisted merge and start a
    worker for it. Used by both the apply orchestration and boot recovery so the objective +
    structured metadata stay in one place. Returns the task id only while a queue row or the
    running resolver holds it; ``""`` is a refusal, ``None`` a confirmed owner Stop.

    A first admission (scheduled receipt, dispatch ``none``) needs positive proof: no durable
    result AND a transaction whose ``resolver_submitted_id`` (``""`` from the apply, written
    ahead of every first admission, reset when that admission is provably refused) never named
    this id. A READABLE non-terminal result is the managed resume of the same id as possibly
    dispatched; a restore-held queue row carries that authority to hold release
    (``assisted_resume_authorizes``). A result unreadable, or missing after that submission
    (deleted, or quarantined by a fail-soft reader) or on a transaction too old to say, is
    unknown dispatch: never replayed, whether a queue row already holds the id (it keeps the
    existing restore hold) or not; the transaction waits for the next boot."""
    from supervisor import workers
    from supervisor.queue import _queue_lock, enqueue_task, enqueue_with_admission_receipt
    from supervisor.update_merge_policy import assisted_objective

    task_id = str(tx.get("task_id") or "")
    prior_terminal_status = ""
    never_scheduled = False  # proven first admission of this id
    unknown = ""  # why this id may already have run: no receipt, no replay
    resumable = False  # a readable non-terminal result: the managed same-id resume
    if task_id and task_id not in workers.RUNNING:
        try:
            from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result

            # Strict: a fail-soft read quarantines a malformed prior, then reports absence.
            prior = load_task_result(_g.DRIVE_ROOT, task_id, strict=True) or {}
            submitted = tx.get("resolver_submitted_id")  # None: a transaction too old to say
            never_scheduled = not prior and submitted is not None and str(submitted) != task_id
            unknown = "task_result_missing" if not prior and not never_scheduled else ""
            if str(prior.get("status") or "") in _TRULY_TERMINAL_STATUSES:
                prior_terminal_status = str(prior.get("status") or "")
            resumable = bool(prior) and not prior_terminal_status
        except Exception:
            _g.log.warning("assisted resolver %s: prior result unreadable", task_id, exc_info=True)
            unknown = "task_result_unreadable"
    boot = assisted_boot.get()
    if _assisted_boot_stopping():
        return ""
    if prior_terminal_status:
        from ouroboros.owner_pause import owner_stopped

        if owner_stopped(prior):  # Stop may have landed since the boot's earlier authority read.
            return None
        # Boot-resume after a shutdown that already settled the recorded resolver
        # terminally (e.g. SIGTERM wrote a durable "cancelled"): re-enqueueing the OLD
        # id is dropped pre-assignment by ``_drop_cancelled_pending``, wedging the tx
        # with no resolver and no orphan watchdog (which only arms on task_done). Mint
        # a FRESH id; the ORIGINAL id — the root the paid-review-cycle ledger already
        # charged — is pinned once and threaded into the task metadata below.
        import uuid

        fresh_id = "update_assisted_merge_" + uuid.uuid4().hex[:8]
        tx.setdefault("original_root_task_id", task_id)
        tx["task_id"] = fresh_id
        write_update_tx(tx)
        never_scheduled = True
        _log_supervisor({"type": "managed_update_assisted_reenqueued_fresh", "task_old": task_id,
                         "task_new": fresh_id, "prior_status": prior_terminal_status})
        task_id = fresh_id
    task = {
        "id": task_id,
        "text": assisted_objective(tx),
        "type": "task",
        "chat_id": int(tx.get("owner_chat_id") or 0),
        "metadata": {
            # Root continuity for the paid-review-cycle ceiling (``commit_gate.resolve_root_task_id``
            # honors this key first): the resolver's own id, or after a fresh-id re-enqueue the
            # ORIGINAL id, so the money ceiling never resets across resume chains of one update.
            "root_task_id": str(tx.get("original_root_task_id") or task_id),
            # The staged merge sits in the system repository itself; a follow-up it schedules
            # keeps that resource instead of waiting as intent-unknown (#1799).
            "resource_intent": {"kind": "system_repo"},
            "managed_update": {
                "target_sha": str(tx.get("target_sha") or ""),
                "conflict_paths": list(tx.get("conflict_paths") or []),
                "local_snapshot": str(tx.get("local_snapshot") or ""),
                "authority_fingerprint": assisted_authority_fingerprint(tx),
            }
        },
    }
    try:
        if boot is None and not workers.ensure_worker_pool_started(allow_disabled_restart=True):
            _g.log.warning(
                "enqueue_assisted_resolution_task: worker pool remains explicitly disabled"
            )
            return ""
    except Exception:
        _g.log.warning("enqueue_assisted_resolution_task: worker pool start failed", exc_info=True)
        return ""
    refusal = ""
    with _queue_lock:
        if _assisted_boot_stopping() or (boot is not None and not resolver_slot_ready()):
            return ""
        pending = next((row for row in workers.PENDING if str(row.get("id") or "") == task_id), None)
        if pending is not None:
            # Older updater versions could persist this task without the host-bound
            # authorization metadata. Refresh the durable queue row from the active
            # transaction instead of leaving boot recovery permanently gated. A restored
            # row whose dispatch is unknown keeps (or takes) the restore hold: no replay.
            pending.update(task)
            pending.pop("_managed_update_resume", None)
            if unknown:
                if not pending.get("_project_admission_restore_hold"):  # a snapshot row carries None
                    pending["_project_admission_restore_hold"] = {
                        "reason": "project_routing_fence_lookup_failed",
                        "detail": "The resolver may already have run; automatic recovery is not authorized."}
                refusal = unknown
            elif resumable and pending.get("_project_admission_restore_hold"):
                # This boot's same-id resume rides the held row (never snapshotted): release
                # keeps its 'possible' fact and scope/Stop checks, and mints no receipt.
                pending["_managed_update_resume"] = {
                    "authority_fingerprint": task["metadata"]["managed_update"]["authority_fingerprint"]}
        elif task_id not in workers.RUNNING:
            # A first admission records its submission ahead in the transaction, then takes
            # the receipt hold release reads (a failed write keeps it receipt-less); a
            # readable existing result is resumed as possibly dispatched with no receipt.
            admitted: Any = {"_admission_blocked": unknown} if unknown else None
            if admitted is None and never_scheduled:
                try:
                    write_update_tx({**tx, "resolver_submitted_id": task_id})
                    tx["resolver_submitted_id"] = task_id
                except Exception:
                    _g.log.warning("assisted resolver %s: submission unrecorded", task_id, exc_info=True)
                    admitted = {"_admission_blocked": "update_tx_unwritable"}
                else:
                    admitted = enqueue_with_admission_receipt(task, receipt_required=False, front=True)
                    if isinstance(admitted, dict) and admitted.get("_admission_blocked"):
                        try:  # a proven refusal appended nothing: the id stays unsubmitted
                            write_update_tx({**tx, "resolver_submitted_id": ""})
                            tx["resolver_submitted_id"] = ""
                        except Exception:  # kept: the next attempt refuses it as unknown
                            _g.log.warning("assisted resolver %s: refusal unrecorded", task_id, exc_info=True)
            elif admitted is None:
                admitted = enqueue_task({**task, "admitted_dispatch": "possible"}, front=True)
            refusal = str(admitted.get("_admission_blocked") or "") if isinstance(admitted, dict) else "refused"
        if not refusal:
            _authorize_assisted_admission(tx)  # before the queue can hand off this exact task id
    if refusal:
        _log_supervisor({"type": "managed_update_assisted_resolver_unadmitted", "task_id": task_id, "reason": refusal})
        return ""
    return task_id


def _run_update_smoke(cmd: List[str], timeout_sec: float = 120.0) -> Dict[str, Any]:
    from ouroboros.platform_layer import subprocess_new_group_kwargs
    from ouroboros.process_containment import seconds_left
    from ouroboros.tools.shell_process import _kill_process_group, contained_popen, retire_tracked, tracked_start

    with tracked_start() as publish:
        proc = publish(contained_popen(
            subprocess.Popen, cmd,
            cwd=str(_g.REPO_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **subprocess_new_group_kwargs(),
        ))
    stop_by = None
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        stop_by = time.monotonic() + 10
        _kill_process_group(proc, deadline=stop_by)
        try:
            stdout, _ = proc.communicate(timeout=seconds_left(stop_by))
        except Exception:
            stdout = ""
    finally:
        settled = retire_tracked(proc, deadline=stop_by)
    if stop_by is not None:
        exit_fact = "process tree exit confirmed" if settled else "process tree exit unconfirmed"
        return {"ok": False, "stdout": stdout or "", "stderr": f"update smoke exceeded {timeout_sec:.0f}s; {exit_fact}",
                "returncode": 124}
    return {"ok": proc.returncode == 0, "stdout": stdout or "", "stderr": stderr or "", "returncode": proc.returncode}


# The real start of #6015 budgets about half a minute; the budget has headroom but stays
# bounded: a busy computer may legitimately outrun it, and a start that could not be
# completed never refuses an update.
_MERGED_START_WAIT_SEC = 45.0
_MERGED_START_POLL_SEC = 0.5
_MERGED_START_KILL_GRACE_SEC = 10.0


def _update_tx_holds_local_work() -> bool:
    """Whether the live update tx carries the owner's local work.

    The stash-first prologue records ``stash_sha`` / ``local_work_carrier`` only when dirty
    work was actually found, so this is exactly the "merged cleanly over local edits" case
    that no other start witnesses (#6015). An absent or unreadable marker holds nothing for
    the smoke's purposes: the real start is one more witness, never a new gate."""
    try:
        status, tx = read_update_tx_strict()
    except Exception:
        return False
    if status != "valid":
        return False
    return bool(str(tx.get("stash_sha") or "")) or str(tx.get("local_work_carrier") or "") == "stash"


def _update_merge_combines_local_commits() -> bool:
    """Whether the applied update merges the owner's local COMMITS with upstream changes.

    A clean working tree has nothing to stash, yet the local branch can still carry commits:
    a local commit changes a helper's signature while an upstream commit adds a call using
    the old signature, and Git merges them cleanly (#6015 with nothing to stash). The merged
    tree then combines BOTH sides, and compile+import cannot witness the interaction, so the
    real start is owed exactly as it is over stashed edits. A fast-forward (the local tip an
    ancestor of the target) carries only upstream work, and a replace lands exactly the
    official tree: neither combines local work with upstream work, and neither owes this
    start. An unverifiable comparison (no pins, a failed Git probe) owes nothing: the start
    stays exactly as wide as the evidence proves."""
    try:
        status, tx = read_update_tx_strict()
    except Exception:
        return False
    if status != "valid" or str(tx.get("strategy") or "") == "replace":
        return False
    base = str(tx.get("base_sha") or tx.get("pre_update_sha") or "")
    target = str(tx.get("target_sha") or "")
    if not base or not target:
        return False
    try:
        rc, _out, _err = _g.git_capture(["git", "merge-base", "--is-ancestor", base, target])
    except Exception:
        return False
    if rc not in (0, 1):
        return False
    return rc == 1  # the local tip is NOT an ancestor of the target: local commits ride the merge


def _update_tx_owes_real_start() -> bool:
    """Whether the live update tx owes the pre-restart smoke a real start of the merged
    server (#6015): the stash-first prologue carried the owner's dirty work, OR the merge
    combines the owner's local commits with upstream changes over a clean tree."""
    return _update_tx_holds_local_work() or _update_merge_combines_local_commits()


def _free_loopback_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _merged_start_healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as response:  # noqa: S310
            return response.status == 200
    except Exception:
        return False


def _isolated_merged_checkout(root: pathlib.Path) -> Tuple[Optional[pathlib.Path], str]:
    """A throwaway local clone of this checkout's HEAD for the probe to run from.

    The probe must not run from the live server's checkout: two servers on ONE checkout
    share more than files. The live update tx marker lives under the repo's .git, so a
    probe booted there reads the LIVE transaction and takes the update-recovery path over
    it — re-phasing the marker, spawning probes of its own, or resetting the live tree
    mid-apply. A local clone gives the probe the merged code with an ordinary .git of its
    own: every marker read under its .git finds nothing, and the probe writes no Git state
    back to the live repo. ``(None, reason)`` when HEAD or the clone cannot be made: a
    clone that cannot be made is no evidence against the merged code."""
    rc_h, head_sha, head_err = _g.git_capture(["git", "rev-parse", "HEAD"])
    if rc_h != 0 or not head_sha.strip():
        return None, f"no HEAD commit to start ({head_err or f'exit {rc_h}'})"
    clone_dir = root / "checkout"
    rc_c, clone_out, clone_err = _g.git_capture(["git", "clone", "-q", str(_g.REPO_DIR), str(clone_dir)])
    if rc_c != 0:
        return None, f"the isolated checkout failed ({clone_err or clone_out or f'exit {rc_c}'})"
    rc_k, _co, checkout_err = _g.git_capture(
        ["git", "-C", str(clone_dir), "checkout", "-q", "--detach", head_sha.strip()])
    if rc_k != 0:
        return None, f"the isolated checkout could not reach HEAD ({checkout_err or f'exit {rc_k}'})"
    return clone_dir, ""


def _merged_server_start_check(server_command: Optional[List[str]] = None) -> Dict[str, Any]:
    """Start the merged server for real, once, before the restart (#6015): an isolated
    data root, an isolated checkout of the merged tree, a free loopback port, and a wait
    for ``/api/health``.

    This is the only check that actually runs the merged tree's ``main()`` and early
    lifespan: an update that merged cleanly over local work has no other boot witness, and
    nothing after the restart rolls back a server that dies there. Only a start that began
    and exited before serving (an exception in ``main()`` or early lifespan) refuses the
    update. A start that could not be checked — no isolated checkout, no free port, a spawn
    this machine refused, a busy computer that cannot serve within the budget — keeps ``ok``
    True and records the fact under ``skipped``. ``server_command`` replaces the started
    target (tests stand in with their own script); the default is the isolated checkout's
    ``server.py``."""
    from ouroboros.platform_layer import subprocess_new_group_kwargs
    from ouroboros.process_containment import seconds_left
    from ouroboros.tools.shell_process import _kill_process_group, contained_popen, retire_tracked, tracked_start

    try:
        port = _free_loopback_port()
        service_port = _free_loopback_port()
    except OSError as exc:
        return {"ok": True, "skipped": f"merged start could not be checked: no free port ({exc})"}
    root = pathlib.Path(tempfile.mkdtemp(prefix="ouroboros-merged-start-"))
    data_dir = root / "data"
    (data_dir / "state").mkdir(parents=True)
    (root / "home").mkdir()
    log_path = root / "merged-start.log"
    checkout_dir, isolation_error = _isolated_merged_checkout(root)
    if checkout_dir is None:
        shutil.rmtree(root, ignore_errors=True)
        return {"ok": True, "skipped": f"merged start could not be checked: {isolation_error}"}
    # The check server is an isolated probe. It must not inherit the live installation's
    # OUROBOROS_PORT_FILE (the launcher sets it for the hosted root, and the probe would then
    # write its ephemeral port into the real state/server_port and leave a dead port there), nor
    # the launcher's stop-stdin watch (stdin is DEVNULL here, so an inherited
    # OUROBOROS_LAUNCHER_STOP_STDIN=1 reads an immediate EOF as "launcher gone" and stops the
    # probe for an environmental reason). OUROBOROS_REPO_DIR is pinned because server.py reads it
    # by subscript; the probe runs from the isolated clone of this checkout's HEAD, never from
    # the live server's own checkout (#6015 review).
    env = {key: value for key, value in os.environ.items() if key != "OUROBOROS_LAUNCHER_STOP_STDIN"}
    env.update({
        "HOME": str(root / "home"),
        "OUROBOROS_APP_ROOT": str(root / "app"),
        "OUROBOROS_DATA_DIR": str(data_dir),
        "OUROBOROS_SETTINGS_PATH": str(data_dir / "settings.json"),
        "OUROBOROS_PID_FILE": str(root / "merged-start.pid"),
        "OUROBOROS_PORT_FILE": str(root / "merged-start.port"),
        "OUROBOROS_REPO_DIR": str(checkout_dir),
        "OUROBOROS_SERVER_HOST": "127.0.0.1",
        "OUROBOROS_SERVER_PORT": str(port),
        "OUROBOROS_HOST_SERVICE_PORT": str(service_port),
    })
    if server_command is not None:
        command = list(server_command)
    else:
        executable = getattr(sys, "_base_executable", None) or sys.executable
        command = [executable, "server.py"]
        if sys.platform == "win32" and executable != sys.executable:
            # A Windows venv redirector has a different PID from the interpreter holding the lock.
            env["__PYVENV_LAUNCHER__"] = sys.executable
    proc = None
    outcome = "deadline"
    spawn_error = ""
    tail = ""
    try:
        try:
            with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
                with tracked_start() as publish:
                    proc = publish(contained_popen(
                        subprocess.Popen, command,
                        cwd=str(checkout_dir),
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                        **subprocess_new_group_kwargs(),
                    ))
            deadline = time.monotonic() + _MERGED_START_WAIT_SEC
            while True:
                if _merged_start_healthy(port):
                    outcome = "healthy"
                    break
                if proc.poll() is not None:
                    outcome = "exited"
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(_MERGED_START_POLL_SEC)
            try:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            except OSError:
                tail = ""
        except OSError as exc:  # a spawn this machine refused is no evidence against the merged code
            spawn_error = str(exc)
        except Exception as exc:  # the check harness itself failing is no evidence either: never refuse
            _g.log.warning("merged start check could not run", exc_info=True)
            spawn_error = f"{type(exc).__name__}: {exc}"
    finally:
        stop_by = None
        if proc is not None:
            if proc.poll() is None:
                stop_by = time.monotonic() + _MERGED_START_KILL_GRACE_SEC
                _kill_process_group(proc, deadline=stop_by)
                try:
                    proc.wait(timeout=seconds_left(stop_by))
                except Exception:
                    pass
            retire_tracked(proc, deadline=stop_by)
        shutil.rmtree(root, ignore_errors=True)
    if spawn_error:
        return {"ok": True, "skipped": f"merged start could not be checked: {spawn_error}"}
    if outcome == "healthy":
        return {"ok": True, "stdout": "", "stderr": "", "returncode": 0}
    if outcome == "exited":
        returncode = proc.returncode if proc is not None else 1
        if returncode != 0:
            return {"ok": False, "stdout": "",
                    "stderr": f"the merged server exited before serving (exit {returncode}): {tail}",
                    "returncode": returncode}
        return {"ok": True, "skipped": f"the merged server exited before serving (exit {returncode}); not refused"}
    return {"ok": True, "skipped": "the merged start did not finish within its budget; not refused"}


def update_restart_smoke() -> Dict[str, Any]:
    """Stronger pre-restart smoke than ``import_test`` for gating an update apply: no
    unmerged index, ``py_compile server.py``, and an import of the core boot surface.
    pytest is intentionally NOT in this blocking gate (bloat/risk in a live self-updater).

    When the merge holds local work (#6015) — stashed edits, or local commits merged cleanly
    with upstream changes over a clean tree — the smoke also makes one real start of the
    merged server before the restart: compile and import alone never run ``main()`` or the
    early lifespan, and nothing after the restart rolls back a server that dies there. A
    start that could not be checked never refuses the update."""
    if not managed_update_constitution_present("HEAD"):
        return {
            "ok": False,
            "stderr": "BIBLE.md is absent, empty, or not a regular file",
            "returncode": 1,
        }
    if getattr(sys, "frozen", False):
        return {"ok": True, "skipped": "frozen"}
    rc_u, unmerged, _ue = _g.git_capture(["git", "diff", "--name-only", "--diff-filter=U"])
    if rc_u != 0:
        return {"ok": False, "stderr": "could not inspect unmerged paths", "returncode": rc_u}
    if unmerged.strip():
        return {"ok": False, "stderr": f"unmerged paths remain: {unmerged}", "returncode": 1}
    deps_ok, deps_message = _g.sync_runtime_dependencies(reason="managed_update_pre_restart")
    if not deps_ok:
        return {"ok": False, "stderr": f"dependency sync failed: {deps_message}", "returncode": 1}
    compiled = _run_update_smoke([sys.executable, "-m", "py_compile", "server.py"])
    if not compiled["ok"]:
        return compiled
    result = _run_update_smoke(
        [sys.executable, "-c",
         "import server, ouroboros.gateway.router, supervisor.queue, "
         "supervisor.events, ouroboros.tools.registry; print('smoke_ok')"]
    )
    if not result.get("ok") or not _update_tx_owes_real_start():
        return result
    started = _merged_server_start_check()
    if not started.get("ok"):
        return started
    if started.get("skipped"):
        result = {**result, "skipped": started["skipped"]}
    return result


_ASSISTED_BOOT_ATTEMPT_CAP = 3


def external_host_restart_smoke() -> Dict[str, Any]:
    """Read the selected native host's installed artifact; never install it here."""
    hook = os.environ.get("OUROBOROS_EXTERNAL_HOST_UPDATE", "")
    if not hook:
        return {"ok": True, "skipped": "no_external_host"}
    return _run_update_smoke([sys.executable, hook, "--check"])


def _log_supervisor(payload: Dict[str, Any]) -> bool:
    try:
        return append_jsonl(_g.DRIVE_ROOT / "logs" / "supervisor.jsonl", {"ts": utc_now_iso(), **payload})
    except Exception:
        _g.log.warning("managed update event could not be saved", exc_info=True)
        return False


def _complete_stash_recovery(
    tx: Dict[str, Any], context: str, result: Dict[str, Any], event: Dict[str, Any],
) -> Dict[str, Any]:
    """The three boot completion paths share effect-checked cleanup; only its cleared exit offers a command."""
    restored = restore_stash_with_marker(tx, context)
    held = stash_restore_disclosure(tx, restored.as_recorded(str(tx.get("stash_sha") or "")))
    if not restored.complete:
        return {"finalized": False, "reason": "stash_recovery_incomplete", **held}
    cleared = clear_update_tx()
    if cleared is None:
        return {"finalized": False, "reason": "bootstrap transition busy; update marker retained", **held}
    if not cleared:
        mark_update_tx_gate_blocked("stash_marker_cleanup_failed", cleanup_only=True)
        return {"finalized": False, "reason": "could not clear update marker", **held}
    _log_supervisor({**event, **(disclosure := stash_restore_disclosure(tx, restored))})
    return {**result, **disclosure}


def rollback_managed_update_on_boot(reason: str) -> Tuple[bool, str]:
    """Keep a raised rollback attempt reportable without classifying unrelated boot failures.

    The caller already owns the strict transaction and update lock. No retry or new
    permission follows: even a failed intent write leaves its original marker intact.
    """
    try:
        return rollback_managed_update(reason, reopen_writer_admission=False)
    except Exception as exc:
        return _rollback_raised(exc)


def _rollback_raised(exc: Exception) -> Tuple[bool, str]:
    """A boot rollback door that raised: an unfinished rollback naming its cause."""
    from ouroboros.store_switch import UnappliedCheckout

    _g.log.warning("boot rollback failed", exc_info=True)
    message = f"rollback raised {type(exc).__name__}: {exc}"
    return UnappliedCheckout(False, message) if getattr(exc, "before_tree_effects", False) else (False, message)


def _boot_smoke_rollback(tx: Dict[str, Any], reason: str) -> Tuple[bool, str, Dict[str, Any]]:
    """The boot-smoke door: a pre-update tree WITHOUT the store is reached through the authority
    switch (intent now, export and reset at the restart exit the caller requests); one with it
    through today's restore. A second intent before the restart is a refusal, not a reset. The
    third item is the result's facts: ``rollback_deferred`` while only the intent is recorded."""
    pre = str(tx.get("pre_update_sha") or "")
    if not pre:
        return (*rollback_managed_update_on_boot(reason), {})  # its own typed refusal
    try:
        from ouroboros.store_switch import switch_or_reset

        ok, msg, _deferred = switch_or_reset(
            _g.DRIVE_ROOT, _g.REPO_DIR, target_sha=pre, target_ref=str(tx.get("pre_update_branch") or pre),
            reason=reason, door="boot_smoke_rollback",
            reset=lambda: rollback_managed_update_on_boot(reason))
    except RuntimeError as exc:
        return False, str(exc), {}  # the switch's own refusal, e.g. an intent already recorded
    except Exception as exc:  # the whole door, its Git probes and intent write included
        return (*_rollback_raised(exc), {})
    return ok, msg, ({"rollback_deferred": True} if _deferred else {})  # HEAD still holds the update


def _finalize_pending_boot_smoke(tx: Dict[str, Any], supervisor_ready: bool) -> Dict[str, Any]:
    """Health-check a committed-and-restarted update (auto_merge OR a committed assisted
    merge). Pre-restart smoke already ran inline; this is the post-boot backstop + boot-loop
    guard: clear on healthy boot, roll back to pre_update_sha on a genuine miss / brick-loop."""
    attempts = int(tx.get("boot_attempts") or 0) + 1
    merge_commit = str(tx.get("merge_commit") or "")
    rc_h, head, _he = _g.git_capture(["git", "rev-parse", "HEAD"])
    head_resolved = rc_h == 0 and bool(merge_commit)
    merge_in_head = head_resolved and (
        head == merge_commit
        or (tx.get("strategy") != "replace"  # a replace lands exactly; an older target is often HEAD's ancestor
            and _g.git_capture(["git", "merge-base", "--is-ancestor", merge_commit, "HEAD"])[0] == 0)
    )
    if (
        bool(supervisor_ready)
        and merge_in_head
        and str(tx.get("pre_restart_smoke") or "") == _PRE_RESTART_SMOKE_PENDING
    ):
        smoke = update_restart_smoke()
        if not smoke.get("ok"):
            ok, msg, door = _boot_smoke_rollback(tx, "recovered_pre_restart_smoke_failed")
            _log_supervisor({
                "type": "managed_update_recovered_smoke_failed",
                "ok": ok,
                "msg": msg,
                "smoke": smoke,
            })
            return {"finalized": False, "rolled_back": ok, "msg": msg, "stash_note": msg, "smoke": smoke, **door}
        tx["pre_restart_smoke"] = _PRE_RESTART_SMOKE_PASSED
        write_update_tx(tx)
    if bool(supervisor_ready) and merge_in_head:
        native_smoke = external_host_restart_smoke()
        if not native_smoke.get("ok"):
            ok, msg, door = _boot_smoke_rollback(tx, "external_host_post_boot_smoke_failed")
            _log_supervisor({"type": "managed_update_native_host_failed", "ok": ok,
                             "msg": msg, "smoke": native_smoke})
            return {"finalized": False, "rolled_back": ok, "msg": msg, "stash_note": msg, "smoke": native_smoke, **door}
        if not _g._clear_update_intent():
            mark_update_tx_gate_blocked("finalize_intent_cleanup_failed")
            return {"finalized": False, "reason": "could not clear update intent"}
        return _complete_stash_recovery(
            tx, "boot_finalize", {"finalized": True, **_observed(tx, "applied")},
            {"type": "managed_update_finalized", "head": head},
        )
    if (bool(supervisor_ready) and head_resolved and not merge_in_head) or attempts >= 2:
        ok, msg, door = _boot_smoke_rollback(tx, "post_boot_smoke_failed")
        _log_supervisor({"type": "managed_update_rollback_after_failed_boot",
                         "ok": ok, "msg": msg, "boot_attempts": attempts})
        return {"finalized": False, "rolled_back": ok, "msg": msg, "stash_note": msg, **door}
    tx["boot_attempts"] = attempts
    write_update_tx(tx)
    return {"finalized": False, "boot_attempts": attempts}


def _hold_assisted_boot(tx: Dict[str, Any], detail: str, *, record: bool = True, cause: str = "git_unverified",
                        identity: tuple[str, str, str] | None = None) -> Dict[str, Any]:
    global _unrecorded_assisted_hold
    if _assisted_boot_stopping():
        return {"finalized": False, "reason": "assisted_boot_stopped"}
    _unrecorded_assisted_hold = identity or _assisted_hold_identity(tx)
    if record:
        tx.setdefault("assisted_recovery_hold", cause)
        try:
            write_update_tx(tx)
        except (OSError, RuntimeError, ValueError):
            _g.log.warning("Could not persist the assisted recovery hold; keeping this process fenced", exc_info=True)
    _log_supervisor({"type": "managed_update_assisted_unknown_state", "cause": cause, "detail": detail})
    return {"finalized": False, "reason": "unknown_assisted_state", "msg": "Could not verify that update recovery can continue."}


@local_git_objects()
def _recover_assisted_on_boot(tx: Dict[str, Any], supervisor_ready: bool) -> Dict[str, Any]:
    """Classify before rolling back, abandoning or granting a new resolution attempt."""
    stopped = {"finalized": False, "reason": "assisted_boot_stopped"}
    boot = assisted_boot.get()
    try:
        state, merge_head, conflicts = _observe_assisted_checkout(tx)
        if _assisted_boot_stopping():
            return stopped
        postcommit = tx.get("postcommit_resume") if state == "committed" else None
        needs_resolution = state == "in_progress" or bool(postcommit)
        try:
            owner = assisted_owner_control(_g.DRIVE_ROOT, str(tx.get("task_id") or ""))
        except (OSError, ValueError, RuntimeError) as exc:
            # The providerless finalizer can arrive before the store publishes; try the same resolver after init.
            if boot is not None and needs_resolution and not boot.dispatch_ready():
                return boot.defer(tx)
            return _hold_assisted_boot(tx, str(exc) or type(exc).__name__, cause="resolver_authority_unavailable")
        rollback_owed = owner == "stop" or tx.get("assisted_recovery_hold") == "orphan_rollback_pending"
        if not rollback_owed and needs_resolution:
            if owner == "pause" and not merge_head and not postcommit:
                return _hold_assisted_boot(tx, "The paused resolver's merge marker is absent", record=False)
            needs_slot = bool(state == "in_progress" and merge_head and owner != "pause")
            if boot is not None:
                dispatch = boot.dispatch_status(needs_slot)
                if dispatch == "slot_expired":
                    return _hold_assisted_boot(tx, "No project worker became ready for the saved resolver",
                                               record=False, cause="resolver_slot_unavailable")
                if dispatch == "waiting":
                    return boot.defer(tx, needs_slot=needs_slot, quiz_admission=_server_assisted_authority if needs_slot else None)
            elif not (supervisor_ready or owner == "pause" or postcommit):
                return {"finalized": False, "reason": ASSISTED_AWAITS_DISPATCH}
        if _assisted_boot_stopping():
            return stopped
        if postcommit and not rollback_owed:
            # Pause keeps the exact commit and its unfinished gates; Resume rechecks the binding.
            binding = ((postcommit.get("post_fingerprint") or {}).get("binding") or {}) if isinstance(postcommit, dict) else {}
            sha = str(tx.get("merge_commit") or "")
            git = _g.rescue_git_capture
            if (not sha or git(["git", "rev-parse", "--verify", "HEAD"])[:2] != (0, sha)
                    or git(["git", "rev-parse", f"{sha}^{{tree}}"])[:2] != (0, binding.get("tree_sha"))):
                raise ValueError("Git could not verify the paused update commit")
            if _assisted_boot_stopping():
                return stopped
            _clear_assisted_hold(tx)
            _authorize_assisted_admission(tx)
            return {"finalized": False, "reason": "assisted_postcommit_paused"}
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        return _hold_assisted_boot(tx, str(exc) or type(exc).__name__)
    if rollback_owed and state != "diverged":
        ok, msg = rollback_managed_update_on_boot("assisted_resolution_orphaned")
        return {"finalized": False, "rolled_back": ok, "msg": msg, "stash_note": msg}
    if state in {"interrupted", "committed"}:
        # Only pending_boot_smoke proves binding, post-commit tests and pre-restart smoke. Preserve
        # an unverified assisted commit on failed-update-* and roll back, like interrupted materialization.
        reason, event = (("assisted_materialization_interrupted", "managed_update_assisted_materialization_interrupted")
                         if state == "interrupted" else
                         ("assisted_commit_gates_interrupted", "managed_update_assisted_commit_unproven"))
        ok, msg = rollback_managed_update_on_boot(reason)
        _log_supervisor({"type": event, "ok": ok, "msg": msg})
        return {"finalized": False, "rolled_back": ok, "msg": msg, "stash_note": msg}
    if state == "diverged":
        # Keep the newer commit; restore the stash before clearing its only pointer.
        return _complete_stash_recovery(
            tx, "boot_diverged_abandon",
            {"finalized": False, "abandoned": True, "reason": "head_diverged"},
            {"type": "managed_update_assisted_abandoned_diverged"},
        )
    if state == "in_progress":
        attempts = assisted_start_count(tx, worktree_snapshot_tree("HEAD")[0])
        if owner != "pause" and attempts > _ASSISTED_BOOT_ATTEMPT_CAP:
            ok, msg = rollback_managed_update_on_boot("assisted_resolution_expired")
            _log_supervisor({"type": "managed_update_assisted_expired", "ok": ok, "msg": msg})
            return {"finalized": False, "rolled_back": ok, "msg": msg, "stash_note": msg}
        projecting = (tx.get("phase") == "materializing_assisted" or tx.get("assisted_recovery_hold") == "projection_pending")
        with ExitStack() as staging:  # queue-only proof lasts through publication of the new phase
            if projecting or not merge_head:
                from supervisor import workers

                gate = assisted_writer_gate_reason(tx)
                workers.close_repo_writer_admission(gate, boot_quiz_proof=(_server_assisted_authority, _assisted_hold_identity(tx)))
                staging.callback(workers.open_repo_writer_admission, expected_reason=gate)
            if merge_head:  # a valid marker can survive even when accepting "ours" left a clean status
                if refused := _backfill_assisted_on_boot(tx, conflicts, projecting):
                    return refused
            elif refused := _rematerialize_assisted_on_boot(tx):
                return refused
            if _assisted_boot_stopping():
                return stopped
            tx["phase"] = "assisted_resolution"
            if owner != "pause":
                tx["resolution_attempts"] = attempts
            _clear_assisted_hold(tx, write=True)
        if owner == "pause":
            _authorize_assisted_admission(tx)
            return {"finalized": False, "reason": "assisted_precommit_paused"}
        queued = enqueue_assisted_resolution_task(tx)
        if queued is None:
            ok, msg = rollback_managed_update_on_boot("assisted_resolution_orphaned")
            return {"finalized": False, "rolled_back": ok, "msg": msg, "stash_note": msg}
        resumed = bool(queued)  # unadmitted: tx waits for the next boot
        _log_supervisor({"type": "managed_update_assisted_resumed" if resumed else "managed_update_assisted_resume_unadmitted",
                         "resolution_attempts": attempts, "preserved_progress": bool(merge_head),
                         **({"progress_rescue_error": tx["progress_rescue_error"]} if tx.get("progress_rescue_error") else {})})
        return {"finalized": False, "resumed": resumed, "resolution_attempts": attempts}


def _clear_assisted_hold(tx: Dict[str, Any], *, write: bool = False) -> None:
    global _unrecorded_assisted_hold
    if _assisted_boot_stopping():
        return
    if tx.pop("assisted_recovery_hold", None) or write:
        write_update_tx(tx)
    if _unrecorded_assisted_hold in (_assisted_hold_identity({}), _assisted_hold_identity(tx)):
        _unrecorded_assisted_hold = None


def _backfill_assisted_on_boot(tx: dict, conflicts: list[str], projecting: bool) -> dict:
    if not projecting or (tx.get("m0_tree") and tx.get("assisted_recovery_hold") != "projection_pending"):
        tx["conflict_paths"] = conflicts
        if not tx.get("m0_tree"):  # resolver edits can no longer recreate the mechanical baseline
            tx.update(m0_tree="", m0_missing_reason="resumed_with_progress_before_m0_pin")
        return {}
    try:
        ok, _, error = project_version_carriers(str(tx.get("target_sha") or ""), recovering=True)
    except ProjectionInventoryUnavailable as exc:
        return _hold_assisted_boot(tx, f"Conflict inventory unavailable during VERSION projection: {exc}")
    if _assisted_boot_stopping():
        return {"finalized": False, "reason": "assisted_boot_stopped"}
    if not ok:
        rb_ok, rb_msg = rollback_managed_update_on_boot("backfill_projection_failed")
        _log_supervisor({"type": "managed_update_backfill_projection_failed", "error": error, "rollback": rb_msg})
        return {"finalized": False, "rolled_back": rb_ok, "msg": error, "stash_note": rb_msg}
    if (conflicts := live_unmerged_paths()) is None:  # projection can stage VERSION
        return _hold_assisted_boot(tx, "Git could not reread unresolved paths after projecting VERSION")
    tree, error = worktree_snapshot_tree("HEAD")
    tx.update(m0_tree=tree or "", conflict_paths=conflicts)
    if not tree:
        tx["m0_missing_reason"] = f"backfill_snapshot_failed: {error}"
    return {}


def _rematerialize_assisted_on_boot(tx: Dict[str, Any]) -> Dict[str, Any]:
    from supervisor.worker_chat_lane import preload_owner_control_path

    if refused := refuse_unready_boot_resolver():
        return refused
    preload_owner_control_path()
    stopped = {"finalized": False, "reason": "assisted_boot_stopped"}
    if _assisted_boot_stopping():
        return stopped
    # Keep the old M0 and its rescue pointer until the new baseline is actually captured.
    tx["assisted_recovery_hold"] = "projection_pending"
    try:
        write_update_tx(tx)  # the hold must survive interruption before touching the checkout
    except (OSError, ValueError, RuntimeError) as exc:
        return _hold_assisted_boot(tx, f"Could not retain the re-materialization hold: {exc}", record=False)
    _g.rescue_into_tx(tx, key="progress_rescue", reason="assisted_rematerialize",
                      context="rematerialize", writer=write_update_tx)
    if _assisted_boot_stopping():
        return stopped
    try:
        ok, msg, m0_tree = materialize_assisted_merge_live(
            str(tx.get("pre_update_branch") or _g.BRANCH_DEV), str(tx.get("local_snapshot") or ""),
            str(tx.get("target_sha") or ""), str(tx.get("pre_update_sha") or ""), recovering=True)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return _hold_assisted_boot(tx, f"Could not verify the re-staged merge: {exc}")
    if _assisted_boot_stopping():
        return stopped
    if not ok:
        rb_ok, rb_msg = rollback_managed_update_on_boot("assisted_rematerialize_failed")
        _log_supervisor({"type": "managed_update_assisted_rematerialize_failed",
                         "materialize_msg": msg, "rollback": rb_msg})
        return {"finalized": False, "rolled_back": rb_ok, "msg": msg, "stash_note": rb_msg}
    tx.update(m0_tree=m0_tree, assisted_recovery_hold="git_unverified")  # no need to project this merge again
    if (conflicts := live_unmerged_paths()) is None:
        return _hold_assisted_boot(tx, "Git could not read unresolved paths in the re-staged merge")
    tx["conflict_paths"] = conflicts
    return {}


def managed_assisted_tx_for(
    task_id: str, task_metadata: Optional[Dict[str, Any]] = None
) -> Tuple[Dict[str, Any], str]:
    """For ``commit_reviewed``: return ``(managed_tx, block_message)``. While a managed assisted
    tx is active, ONLY its authorized resolution task may commit. A CORRUPT marker blocks too
    (fail-closed). Returns ``(tx, "")`` for the authorized task, ``({}, msg)`` to block another
    task, ``({}, "")`` when no managed tx is active. Authorization requires the durable marker
    and the matching immutable fingerprint in host-enqueued task metadata."""
    status, tx = read_update_tx_strict()
    if status == "absent":
        return {}, ""
    if status == "valid" and str(tx.get("phase") or "") in _ASSISTED_PHASES:
        if (
            str(tx.get("task_id") or "") == str(task_id or "")
            and assisted_task_metadata_authorizes(tx, task_metadata)
        ):
            return tx, ""
    elif status == "valid" and str(tx.get("phase") or "") == GATE_BLOCKED_PHASE:
        return {}, (
            "⚠️ MANAGED_UPDATE_GATE_BLOCKED: the last update could not be verified or rolled "
            "back. Commits remain blocked until recovery completes."
        )
    elif status == "valid":
        return {}, (
            "⚠️ MANAGED_UPDATE_IN_PROGRESS: the managed update is awaiting verified recovery "
            "or a healthy restart; repository mutations remain blocked."
        )
    return {}, (
        "⚠️ MANAGED_UPDATE_IN_PROGRESS: a managed update merge is being resolved by another "
        "task (or the update tx is unreadable); commits are blocked until it completes or is "
        "rolled back."
    )


def managed_assisted_precommit_verify(tx: Dict[str, Any]) -> Tuple[bool, str]:
    """Verify the live merge state matches the tx before the reviewed commit: on the expected
    branch, MERGE_HEAD == tx.target_sha, HEAD == tx.pre_update_sha (the reviewed first parent)."""
    if detail := _checkout.boot_checkout_refusal(_g.current_repo_dir()):
        return False, f"⚠️ MANAGED_UPDATE_ERROR: could not verify Git checkout: {detail}"
    branch = str(tx.get("pre_update_branch") or _g.BRANCH_DEV)
    target = str(tx.get("target_sha") or "")
    pre = str(tx.get("pre_update_sha") or "")
    rc_b, cur, _e = _g.git_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    if rc_b != 0 or cur != branch:
        return False, f"⚠️ MANAGED_UPDATE_ERROR: on branch {cur!r}, expected {branch!r}"
    try:
        mh = _assisted_boot_merge_head()
    except (OSError, ValueError, subprocess.SubprocessError):
        return False, "⚠️ MANAGED_UPDATE_ERROR: could not verify MERGE_HEAD"
    if not target or target == pre or mh != target:
        return False, f"⚠️ MANAGED_UPDATE_ERROR: expected distinct merge parent {target[:12]}; MERGE_HEAD is {mh[:12] or 'absent'}"
    rc_h, head, _he = _g.git_capture(["git", "rev-parse", "--verify", "HEAD"])
    if rc_h != 0 or head != pre:
        return False, f"⚠️ MANAGED_UPDATE_ERROR: HEAD {head[:12]} != reviewed base {pre[:12]}"
    if (
        "local_work_carrier" in tx
        and not str(tx.get("m0_tree") or "")
        and not str(tx.get("m0_missing_reason") or "")
    ):
        # New-format tx (stash-first) must either carry the pinned mechanical
        # baseline or explicitly represent its absence — never silently lack it.
        return False, "⚠️ MANAGED_UPDATE_ERROR: tx carries neither m0_tree nor m0_missing_reason"
    bible = _g.REPO_DIR / "BIBLE.md"
    if bible.is_symlink() or not bible.is_file() or bible.stat().st_size <= 0:
        return False, "⚠️ MANAGED_UPDATE_ERROR: resolved tree does not preserve BIBLE.md"
    return True, ""


def restore_assisted_resolution_after_commit_error(tx: Dict[str, Any]) -> bool:
    """Return a failed native commit to its retryable phase when merge state is intact."""
    ok, _message = managed_assisted_precommit_verify(tx)
    status, current = read_update_tx_strict()
    if (
        not ok
        or status != "valid"
        or str(current.get("phase") or "") != "committing_assisted"
        or str(current.get("task_id") or "") != str(tx.get("task_id") or "")
    ):
        return False
    current["phase"] = "assisted_resolution"
    write_update_tx(current)
    return True


def managed_assisted_postcommit(tx: Dict[str, Any], commit_sha: str) -> Tuple[bool, str]:
    """After the reviewed 2-parent merge commit lands: record merge_commit + transition to
    ``pending_boot_smoke``, then run the pre-restart smoke INLINE (auto_merge parity). On smoke
    FAIL roll back to pre_update_sha (the agent's resolution survives on the deterministic
    ``failed-update-<target12>`` branch + the rescue snapshot). On PASS the agent calls
    ``request_restart`` and boot finalize verifies the healthy boot. Returns (ok, message)."""
    # Merge-write onto the FRESH durable tx (never the caller's pre-stage-cycle
    # snapshot): in-attempt keys like ``tests_evidence`` must survive this
    # phase transition — see ``update_tx_phase``. The commit already landed, so
    # a CORRUPT marker here skips the write loudly (F1) instead of aborting.
    tx = update_tx_phase_or_keep(tx, {
        "phase": "pending_boot_smoke",
        "merge_commit": commit_sha,
        "pre_restart_smoke": _PRE_RESTART_SMOKE_PENDING,
        "postcommit_resume": {},
    })
    smoke = update_restart_smoke()
    if smoke.get("ok"):
        tx = update_tx_phase_or_keep(tx, {"pre_restart_smoke": _PRE_RESTART_SMOKE_PASSED})
        return True, (
            "✅ Managed update committed as a reviewed 2-parent merge and passed the pre-restart "
            "smoke. Call `request_restart` now to finish landing the update."
        )
    ok, msg = rollback_managed_update("assisted_pre_restart_smoke_failed")
    # Preserve the FULL smoke trace durably (it explains why a self-modifying update rolled
    # back — never silently sliced); the chat message shows a head with an explicit omission note.
    _log_supervisor({
        "type": "managed_update_assisted_smoke_failed", "returncode": smoke.get("returncode"),
        "stdout": str(smoke.get("stdout") or ""), "stderr": str(smoke.get("stderr") or ""),
    })
    stderr = str(smoke.get("stderr") or "")
    shown = stderr if len(stderr) <= 400 else (
        stderr[:400] + f"… (+{len(stderr) - 400} more chars — full trace in data/logs/supervisor.jsonl)"
    )
    if not ok:
        mark_update_tx_gate_blocked("assisted_pre_restart_smoke_rollback_failed", msg)
        return False, (
            "⚠️ MANAGED_UPDATE_GATE_BLOCKED: the merged code failed the pre-restart smoke "
            f"({shown}), and rollback could not be verified ({msg}). Restart/recovery is required."
        )
    return False, (
        "⚠️ MANAGED_UPDATE_SMOKE_FAILED: the merged code failed the pre-restart smoke "
        f"({shown}). Rolled back to the prior version ({msg}). "
        "The resolved merge is preserved on the failed-update-* branch named in the "
        "rollback message for inspection and retry."
    )


def abort_orphaned_assisted_tx(
    task_id: str, task_metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Watchdog called when a task ENDS: if it was the authorized assisted-resolution task and
    the tx is still mid-resolution (the merge never committed — failed / cancelled / gave up),
    roll back to pre_update_sha so the live worktree AND the commit-exclusivity guard are freed
    immediately (no starvation until a restart). A task ending in the commit crash-window is
    rolled back too because its post-commit tests and smoke were never proven."""
    status, tx = read_update_tx_strict()
    if status != "valid" or tx.get("phase") not in _ASSISTED_PHASES:
        return {"acted": False}
    if str(tx.get("task_id") or "") != str(task_id or ""):
        return {"acted": False}
    if not assisted_task_metadata_authorizes(tx, task_metadata):
        return {"acted": False, "reason": "resolver authority mismatch"}
    try:
        lock_fh = acquire_update_lock()
    except RuntimeError:
        return {"acted": False, "reason": "lock held by an active apply"}
    try:
        s2, tx2 = read_update_tx_strict()  # re-read under the lock (it may have just committed)
        if s2 != "valid" or tx2.get("phase") not in _ASSISTED_PHASES:
            return {"acted": False}
        if str(tx2.get("task_id") or "") != str(task_id or ""):
            return {"acted": False}
        if not assisted_task_metadata_authorizes(tx2, task_metadata):
            return {"acted": False, "reason": "resolver authority mismatch"}
        if detail := _checkout.boot_checkout_refusal(_g.current_repo_dir()):
            return {"acted": False, **_hold_assisted_boot(tx2, detail, record=False)}
        try:
            owner = assisted_owner_control(_g.DRIVE_ROOT, task_id)
        except (OSError, ValueError, RuntimeError) as exc:
            _hold_assisted_boot(tx2, str(exc), cause="resolver_authority_unavailable")
            return {"acted": False, "reason": "resolver_authority_unavailable"}
        if owner == "pause":
            return {"acted": False, "reason": "resolver paused"}
        try:
            if tx2.get("stash_restored"):  # a legacy completed checkout needs no destructive Git
                if (_g.rescue_git_capture(["git", "rev-parse", "--verify", "HEAD"])[:2] != (0, tx2.get("pre_update_sha"))
                        or _g.rescue_git_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])[:2] != (0, tx2.get("pre_update_branch"))):
                    raise ValueError("Could not verify the checkout that already restored its stash")
            elif _observe_assisted_checkout(tx2)[0] == "diverged":
                raise ValueError("The assisted update's checkout has diverged")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            tx2["assisted_recovery_hold"] = "orphan_rollback_pending"
            return {"acted": False, **_hold_assisted_boot(tx2, str(exc))}
        ok, msg = rollback_managed_update("assisted_resolution_orphaned")
        _log_supervisor({"type": "managed_update_assisted_orphaned_rollback", "ok": ok, "msg": msg})
        try:
            from supervisor.workers import ensure_worker_pool_started

            if ok and not ensure_worker_pool_started(allow_disabled_restart=True):
                _g.log.warning(
                    "abort_orphaned_assisted_tx: worker pool remains explicitly disabled"
                )
        except Exception:
            _g.log.warning("abort_orphaned_assisted_tx: worker pool start failed", exc_info=True)
        return {"acted": True, "rolled_back": ok, "msg": msg, "stash_note": msg}
    finally:
        release_update_lock(lock_fh)


def abandon_unapplied_replace(tx: Dict[str, Any], **event: Any) -> Dict[str, Any]:
    """Keep rescue refs and disarm at the original HEAD, intent first. Boot retries only failed unlinks."""
    if not _g._clear_update_intent():
        mark_update_tx_gate_blocked(_ABANDON_INTENT_CLEANUP, cleanup_only=True)
        return {"finalized": False, "reason": "could not disarm replace replay"}
    if (cleared := clear_update_tx()) is None:
        return {"finalized": False, "reason": "bootstrap transition busy; replace marker retained"}
    if not cleared:
        mark_update_tx_gate_blocked("replace_abandon_tx_cleanup_failed", cleanup_only=True)
        return {"finalized": False, "reason": "could not clear replace transaction"}
    _log_supervisor({"type": "managed_update_replace_apply_abandoned", "head": tx["pre_update_sha"], **event})
    return {"finalized": False, "abandoned": True, "reason": "replace_not_applied", **_observed(tx, "not_applied")}


def settle_replace_refusal(tx: dict, *, before_tree_effects: bool, cause: str, detail: str,
                           git_failure: Optional[dict] = None) -> Optional[dict]:
    """Under the update lock disarm only this attempt at its pinned base. None leaves rollback in charge."""
    status, live = read_update_tx_strict()
    keys = ("attempt_id", "pre_update_sha", "pre_update_branch", "target_sha", "strategy", "phase")
    if status != "valid" or any(not tx.get(key) or live.get(key) != tx[key] for key in keys):
        return {"reason": "could not confirm the matching replacement transaction"} if before_tree_effects else None
    if git_failure is not None:
        live["git_failure"] = git_failure
        write_update_tx(live)
    if not before_tree_effects:
        return None
    # A dirty tree and index are expected; only verify the pinned branch and HEAD.
    if (_g.git_capture(["git", "rev-parse", "--verify", "HEAD"])[:2] != (0, live["pre_update_sha"])
            or _g.git_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])[:2] != (0, live["pre_update_branch"])):
        return {"reason": "could not confirm the replacement's original checkout"}
    event = {"cmd": git_failure["cmd"], "stderr": detail} if git_failure else {"detail": detail}
    return abandon_unapplied_replace(live, cause=cause, attempt_id=live["attempt_id"], **event)


def _recover_replace_on_boot(tx: Dict[str, Any], supervisor_ready: bool) -> Dict[str, Any]:
    """Resume the narrow crash window between replace rescue and pending smoke."""
    pre = str(tx.get("pre_update_sha") or "")
    target = str(tx.get("target_sha") or "")
    rc_h, head, _head_error = _g.git_capture(["git", "rev-parse", "--verify", "HEAD"])
    rc_s, dirty, _status_error = _g.git_capture(["git", "status", "--porcelain"])
    reason = "replace_apply_state_unreadable"
    if rc_h == rc_s == 0 and pre and target:
        if head == target and not dirty.strip():
            tx["phase"] = "pending_boot_smoke"
            write_update_tx(tx)
            _log_supervisor({"type": "managed_update_replace_apply_recovered", "head": head})
            return _finalize_pending_boot_smoke(tx, supervisor_ready)
        if head == pre:
            # No target checkout is visible. Disarm replay and leave the current tree alone;
            # the rescue already exists, but a crash before reset must not erase dirty work.
            return abandon_unapplied_replace(tx)
        reason = "replace_apply_interrupted"
    ok, msg = rollback_managed_update_on_boot(reason)
    return {"finalized": False, "rolled_back": ok, "msg": msg, "stash_note": msg}


def finalize_managed_update_on_boot(supervisor_ready: bool = True, *, boot_source: Optional[Tuple[pathlib.Path, str]] = None) -> Dict[str, Any]:
    """Finish boot recovery under one update lock, never raising.

    Rollback retains custody across re-exec: HEAD may equal the base while imports came from an assisted merge.
    The restored generation clears the handoff without resetting again. ``observed`` names the processed transaction
    and expected served SHA for attempt display and recovery-point corroboration; it never authorizes a checkout.
    """
    lock_fh = None
    try:
        try:
            lock_fh = acquire_update_lock()
        except (OSError, RuntimeError) as exc:
            if not _UPDATE_LOCK_HELD:
                _hold_assisted_boot({}, str(exc), record=False, cause="update_lock_unavailable")
            return {"finalized": False, "reason": "managed update lock unavailable"}
        if boot_source is not None and not _checkout.colab_boot_source_matches(*boot_source):
            _hold_assisted_boot({}, "The current Colab source did not match its launch witness", record=False)
            return {"finalized": False, "reason": "colab_boot_source_mismatch"}
        result = with_rollback_disclosure(lambda: _finalize_managed_update_locked(supervisor_ready))
        if result.get("finalized") or result.get("reason") == "no pending update":
            _clear_assisted_hold({})
        if boot_source is not None and supervisor_ready:
            _checkout.advance_colab_recovery_point(*boot_source, result)
        return result
    except Exception:
        _g.log.warning("finalize_managed_update_on_boot failed", exc_info=True)
        return {"finalized": False, "error": "exception"}
    finally:
        if lock_fh is not None:
            release_update_lock(lock_fh)


def _finalize_managed_update_locked(supervisor_ready: bool) -> Dict[str, Any]:
    """Dispatch the strict marker under the caller's existing update lock."""
    if _checkout.colab_checkout_kind(_g.current_repo_dir()) == "foreign":
        _hold_assisted_boot({}, _checkout.FOREIGN_COLAB_CHECKOUT, record=False)
        return {"finalized": False, "reason": "foreign_colab_checkout", "message": _checkout.FOREIGN_COLAB_CHECKOUT}
    status, tx = read_update_tx_strict()
    if status == "corrupt":
        status, tx = read_update_tx_strict(distinguish_unreadable=True)
    if (boot := assisted_boot.get()) is not None and boot.expected is not None:
        if status in {"corrupt", "unreadable"}:
            return _hold_assisted_boot({}, "Could not reread the saved update transaction", record=False,
                                       cause="resolver_transaction_unavailable", identity=boot.expected)
        if status != "valid" or not boot.matches(tx):
            return {"finalized": False, "reason": "deferred_assisted_transaction_changed"}
    if status == "absent":
        return {"finalized": False, "reason": "no pending update"}
    from ouroboros.deployment_policy import body_owner, body_replacement_refusal

    if refusal := body_replacement_refusal():  # neither finalized nor rolled back here: the body owner's tree
        return {"finalized": False, "reason": body_owner(), "message": refusal}
    if status == "unreadable":
        _log_supervisor({"type": "managed_update_tx_corrupt_on_boot", "unreadable": True})
        return {"finalized": False, "reason": "unreadable tx marker — left for owner (fail closed)"}
    if status == "future":
        # The newer body must find its marker byte-intact; this one cannot interpret its recovery.
        from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY

        _log_supervisor({
            "type": "managed_update_tx_future_schema_on_boot",
            "schema_version": tx.get(SCHEMA_VERSION_KEY),
            "phase": str(tx.get("phase") or ""),
        })
        return {"finalized": False,
                "reason": "update tx recorded by a newer version — left for owner"}
    if refusal := _checkout.boot_checkout_refusal(_g.current_repo_dir()):
        if status == "valid" and tx.get("phase") in _ASSISTED_PHASES:
            _hold_assisted_boot(tx, refusal, record=False)  # an unverified checkout cannot receive marker writes
        _log_supervisor({"type": "managed_update_boot_checkout_unverified", "detail": refusal})
        return {"finalized": False, "reason": "git_checkout_unverified", "msg": refusal}
    if status == "corrupt":
        return quarantine_corrupt_update_tx_marker()
    phase = str(tx.get("phase") or "")
    if tx.get("stash_restore") and phase != "rolling_back":
        # Restoration is the final repository operation in these phases.
        # Do not rerun smoke/merge recovery over already-restored or later
        # owner work. A usable store can finish the preservation handoff.
        return _complete_stash_recovery(
            tx, "boot_restore_resume",
            {"finalized": (tx.get("gate_blocked_from_phase") if phase == MARKER_CLEANUP_RETRY_PHASE
                           else phase) == "pending_boot_smoke",
             "reason": "resumed local work recovery", **_cleanup_observed(tx)},
            {"type": "managed_update_stash_recovered_on_boot"},
        )
    if phase == "stashing_local_work":
        # Nothing applied yet. Restore the stash even if the process died before writing its SHA.
        sha = str(tx.get("stash_sha") or "")
        if not sha:
            ok_lu, sha, _lu_error = lookup_update_stash(str(tx.get("attempt_id") or ""))
            if not ok_lu:
                # Unreadable stash storage is NOT "nothing was stashed":
                # clearing the tx here would drop the only durable pointer.
                _log_supervisor({"type": "managed_update_stash_recovery_unreadable"})
                return {"finalized": False,
                        "reason": "stash storage unreadable — recovery left for a later boot"}
        if sha:
            tx["stash_sha"] = sha
        return _complete_stash_recovery(
            tx, "boot_stash_recovery",
            {"finalized": False, "reason": "recovered pre-apply stash crash", **_observed(tx, "not_applied")},
            {"type": "managed_update_stash_recovered_on_boot"},
        )
    if phase in {"pending_boot_smoke", "applying_replace"} and tx.get("strategy") == "replace":
        from ouroboros.store_switch import read_switch_intent, refused_switch
        try:
            refused = refused_switch(_g.DRIVE_ROOT, "update_replace", tx.get("attempt_id"), tx.get("target_sha"))
            if not refused and read_switch_intent(_g.DRIVE_ROOT, strict=True) is not None:
                return {"finalized": False, "reason": "replacement switch still pending"}
        except (OSError, RecursionError) as exc:
            return {"finalized": False, "reason": "could not verify replacement refusal or intent", "msg": str(exc)}
        if refused:
            return settle_replace_refusal(tx, before_tree_effects=True, cause="switch_refused", detail="intent set aside unconsumed")
    if phase == "pending_boot_smoke":
        return _rollback_incomplete(tx, _finalize_pending_boot_smoke(tx, supervisor_ready))
    if phase == "applying_replace":
        return _rollback_incomplete(tx, _recover_replace_on_boot(tx, supervisor_ready))
    if phase == "rolling_back":
        ok, msg = rollback_managed_update_on_boot(str(tx.get("rollback_reason") or "boot_rollback_resume"))
        return _rollback_incomplete(tx, {"finalized": False, "rolled_back": ok, "msg": msg, "stash_note": msg})
    if phase in _ASSISTED_PHASES:
        if _assisted_boot_stopping():
            return {"finalized": False, "reason": "assisted_boot_stopped"}
        return _rollback_incomplete(tx, _recover_assisted_on_boot(tx, supervisor_ready))
    abandoned_replace = tx.get("gate_blocked_reason") == _ABANDON_INTENT_CLEANUP  # its intent may remain
    if phase == MARKER_CLEANUP_RETRY_PHASE or (phase == GATE_BLOCKED_PHASE and abandoned_replace):
        # This includes completed rollback crossing a process restart and a replace abandoned before
        # its tree (gate_blocked when 7.7 recorded it): bootstrap kept the files, so ONLY unlink
        # (that replace's intent first), never reset/reapply.
        saved = saved_rollback_disclosure(tx)
        cleared = clear_update_tx() if not abandoned_replace or _g._clear_update_intent() else False
        if cleared is True:
            _log_supervisor({"type": "managed_update_cleanup_retry_succeeded",
                             "reason": str(tx.get("gate_blocked_reason") or ""), "stash_note": "", **saved})
            # Only a completed rollback's handoff means this restored process is the previous version.
            return {"finalized": True, "reason": "marker cleanup retried", **saved, **_cleanup_observed(tx)}
        return {"finalized": False,
                "reason": "bootstrap transition busy; marker cleanup deferred" if cleared is None
                else "marker cleanup still failing", **saved}
    if phase == GATE_BLOCKED_PHASE:
        ok, msg = rollback_managed_update_on_boot(str(tx.get("gate_blocked_reason") or "boot_gate_recovery"))
        return _rollback_incomplete(tx, {"finalized": False, "rolled_back": ok, "msg": msg, "stash_note": msg})
    return {"finalized": False, "reason": f"unhandled phase {phase}"}
