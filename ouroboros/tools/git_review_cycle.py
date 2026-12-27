"""Commit staging, review, continuation and binding. ``tools.git`` re-exports
these functions; ``_git()`` preserves its patchable facade bindings, while
neutral plumbing imports bind their own owner."""

from __future__ import annotations

from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, append_published_text

import contextlib
import hashlib
import json
import logging
import pathlib
import subprocess
import time
from typing import Any, Dict, List, Optional

from ouroboros.tools.registry import ToolContext
from ouroboros.tools.git_plumbing import (_publish_git_error, _sanitize_git_error, _settle_own_staging, _stage_own,
                                          prepared_index_drift, unstaged_edits_refusal)
from ouroboros.tools.review_helpers import cyber_review_authority

# Keep the public facade's logger name in server/stdout records.
log = logging.getLogger("ouroboros.tools.git")


def _git():
    """Read the public facade at call time so monkeypatches keep one binding."""
    from ouroboros.tools import git

    return git


def _review_custody_pending(ctx: ToolContext, *, counted_only: bool = False) -> bool:
    """Retain physical custody, or judge only counted seats when deciding a hold."""
    triad = list(getattr(ctx, "_last_triad_raw_results", []) or [])
    scope_raw = getattr(ctx, "_last_scope_raw_result", {}) or {}
    scope_rows = list(scope_raw.get("raw_results") or [scope_raw]) if isinstance(scope_raw, dict) else []
    if counted_only:
        from ouroboros.review_ledger import build_rows, counted_pending

        structured = getattr(ctx, "_last_review_structured", {}) or {}
        rows = build_rows({"triad_raw": triad, "structured": structured})
        return counted_pending(rows if structured.get("rows") else [*rows, *scope_rows],
                               pending=bool(getattr(ctx, "_review_custody_lost", False)))
    if bool(getattr(ctx, "_review_custody_lost", False)):
        return True
    return any(row.get("late_result_pending") or row.get("operation_state") in {"in_flight", "custody_lost"}
               for row in [*triad, *scope_rows] if isinstance(row, dict))


def _release_review_evidence_if_settled(ctx: ToolContext) -> None:
    """The existing review-custody boundary owns temporary session-file lifetime."""
    from ouroboros.review_evidence import release_commit_review_session_view

    if not _review_custody_pending(ctx):
        release_commit_review_session_view(getattr(ctx, "_commit_review_evidence", None) or {})
        from ouroboros.review_frames import release_frames_session_view

        release_frames_session_view(getattr(ctx, "_commit_review_frames", None))  # the author's frames' project copies
        from ouroboros.tools.review_brief_coupling import release_wave_copies

        release_wave_copies((getattr(ctx, "_last_review_structured", {}) or {}).get("retrieving_manifests"))  # seats' copies


def _fingerprint_staged_diff(repo_dir: pathlib.Path) -> Dict[str, Any]:
    """Bind review to the exact commit material, not only a textual diff.

    ``git write-tree`` is the staged snapshot Git will commit. HEAD plus every
    MERGE_HEAD row is the exact parent vector. VERSION is read from the index,
    and a staged VERSION bump binds the expected release tag and any pre-existing
    tag target; a development marker (BIBLE P9) binds none. The existing durable
    fingerprint fields remain the review-state mechanism; only their input becomes
    complete. ``diff_sha256`` is the frozen
    subject's own patch identity (``review_subject.staged_patch``).
    """
    from ouroboros.tools.release_sync import is_development_marker
    from ouroboros.tools.review_subject import staged_patch

    try:
        patch, diff_sha256 = staged_patch(repo_dir)
        tree_sha = _git().run_cmd(["git", "write-tree"], cwd=repo_dir).strip()
        head_sha = _git().run_cmd(["git", "rev-parse", "HEAD^{commit}"], cwd=repo_dir).strip()
        merge_heads: list[str] = []
        git_path = _git().run_cmd(["git", "rev-parse", "--git-path", "MERGE_HEAD"], cwd=repo_dir).strip()
        merge_head_path = pathlib.Path(git_path)
        if not merge_head_path.is_absolute():
            merge_head_path = repo_dir / merge_head_path
        if merge_head_path.exists():
            for raw_sha in merge_head_path.read_text(encoding="utf-8").splitlines():
                raw_sha = raw_sha.strip()
                if not raw_sha:
                    continue
                resolved = _git().run_cmd(
                    ["git", "rev-parse", f"{raw_sha}^{{commit}}"], cwd=repo_dir
                ).strip()
                if resolved and resolved not in merge_heads and resolved != head_sha:
                    merge_heads.append(resolved)
        version_staged = bool(
            _git().run_cmd(
                ["git", "diff", "--cached", "--name-only", "--", "VERSION"],
                cwd=repo_dir,
            ).strip()
        )
        try:
            staged_version = _git().run_cmd(["git", "show", ":VERSION"], cwd=repo_dir).strip()
        except Exception:
            staged_version = ""
        if version_staged and not staged_version:
            raise RuntimeError("staged VERSION is missing or empty")
        expected_tag = f"v{staged_version}" if version_staged and not is_development_marker(staged_version) else ""
        existing_tag_target = ""
        if expected_tag:
            tag_probe = subprocess.run(
                ["git", "rev-parse", "-q", "--verify", f"refs/tags/{expected_tag}^{{commit}}"],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                timeout=10,
            )
            if tag_probe.returncode == 0:
                existing_tag_target = tag_probe.stdout.strip()
            elif tag_probe.returncode not in (1, 128):
                raise RuntimeError(
                    "could not verify expected tag target: "
                    + _sanitize_git_error(tag_probe.stderr.strip() or f"exit {tag_probe.returncode}")
                )
    except Exception as exc:
        return {
            "ok": False,
            "fingerprint": "",
            "status": "unavailable",
            "reason": f"git diff --cached failed: {_sanitize_git_error(str(exc))}",
        }

    binding = {
        "tree_sha": tree_sha,
        "parents": [head_sha, *merge_heads],
        "staged_version": staged_version,
        "version_staged": version_staged,
        "expected_tag": expected_tag,
        "existing_tag_target": existing_tag_target,
        "diff_sha256": diff_sha256,
    }
    return {
        "ok": True,
        "fingerprint": commit_binding_digest(binding),
        "status": "ok",
        "reason": "",
        "chars": len(patch.decode("utf-8", "replace").strip()),
        "binding": binding,
    }


def commit_binding_digest(binding: Dict[str, Any]) -> str:
    """Keep the digest's wire shape for both current and addressed historical bindings."""
    return hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()[:32]


def project_review_binding(before, after):
    """A matching observation keeps the collected wave's historical identity, without comparing unlike digests."""
    fresh = before.get("canonical_fingerprint")
    if fresh and after.get("ok") and after.get("fingerprint") == fresh:
        return {**after, "fingerprint": before["fingerprint"]}
    return after


def _review_binding_precondition_error(
    fingerprint: Dict[str, Any], *, require_release_tag: bool = True
) -> str:
    """Reject a staged release that would reuse an existing immutable tag."""
    binding = fingerprint.get("binding") if isinstance(fingerprint, dict) else None
    if not isinstance(binding, dict):
        return "⚠️ REVIEW_BINDING_BLOCKED: staged review binding is missing."
    expected_tag = str(binding.get("expected_tag") or "")
    existing_target = str(binding.get("existing_tag_target") or "")
    if require_release_tag and expected_tag and existing_target:
        return (
            f"⚠️ REVIEW_BINDING_BLOCKED: expected release tag {expected_tag} already "
            f"targets {existing_target}. Release tags are immutable; bump VERSION or "
            "verify/release a new patch version instead of retargeting the tag."
        )
    return ""


def _verify_reviewed_commit_binding(
    repo_dir: pathlib.Path,
    commit_sha: str,
    fingerprint: Dict[str, Any],
    *,
    verify_expected_tag: bool,
) -> tuple[bool, str]:
    """Verify the created commit/tag are exactly the material reviewed above."""
    binding = fingerprint.get("binding") if isinstance(fingerprint, dict) else None
    if not isinstance(binding, dict):
        return False, "review binding is missing"
    try:
        resolved_commit = _git().run_cmd(
            ["git", "rev-parse", f"{commit_sha}^{{commit}}"], cwd=repo_dir
        ).strip()
        current_head = _git().run_cmd(["git", "rev-parse", "HEAD^{commit}"], cwd=repo_dir).strip()
        actual_tree = _git().run_cmd(
            ["git", "rev-parse", f"{resolved_commit}^{{tree}}"], cwd=repo_dir
        ).strip()
        parent_line = _git().run_cmd(
            ["git", "rev-list", "--parents", "-n", "1", resolved_commit], cwd=repo_dir
        ).strip().split()
        actual_parents = parent_line[1:] if parent_line else []
        actual_version = _git().run_cmd(
            ["git", "show", f"{resolved_commit}:VERSION"], cwd=repo_dir
        ).strip()
    except Exception as exc:
        return False, _sanitize_git_error(str(exc))
    expected_tree = str(binding.get("tree_sha") or "")
    expected_parents = [str(value) for value in (binding.get("parents") or [])]
    expected_version = str(binding.get("staged_version") or "")
    if current_head != resolved_commit:
        return False, f"HEAD moved to {current_head}; created commit was {resolved_commit}"
    if actual_tree != expected_tree:
        return False, f"tree mismatch: reviewed={expected_tree}, committed={actual_tree}"
    if actual_parents != expected_parents:
        return False, f"parent mismatch: reviewed={expected_parents}, committed={actual_parents}"
    if actual_version != expected_version:
        return False, f"VERSION mismatch: reviewed={expected_version!r}, committed={actual_version!r}"
    expected_tag = str(binding.get("expected_tag") or "")
    if verify_expected_tag and expected_tag:
        try:
            tag_target = _git().run_cmd(
                ["git", "rev-parse", f"refs/tags/{expected_tag}^{{commit}}"], cwd=repo_dir
            ).strip()
        except Exception as exc:
            return False, f"expected tag {expected_tag} is unavailable: {_sanitize_git_error(str(exc))}"
        if tag_target != resolved_commit:
            return False, (
                f"tag mismatch: {expected_tag} targets {tag_target}, expected {resolved_commit}"
            )
    return True, ""


def _handle_revalidation_failure(*args, **kwargs):
    return _git().handle_revalidation_failure(
        *args,
        **kwargs,
        record_commit_attempt=_git()._record_commit_attempt,
    )


def _revalidation_outcome(ctx, commit_message, commit_start, before, after, *, worktree_changed=False):
    """Keep prepared and reviewed material bound through the same transition."""
    if not after.get("ok"):
        kind = "fingerprint_unavailable"
    elif worktree_changed or after.get("fingerprint") != before.get("fingerprint"):
        kind = "revalidation_failed"
    else:
        return None
    return {
        "status": "blocked", "block_reason": kind,
        "message": _git()._handle_revalidation_failure(
            ctx, commit_message, commit_start,
            pre_fingerprint=before, post_fingerprint=after, kind=kind,
        ),
        "pre_fingerprint": before, "post_fingerprint": after,
    }


def _publish_pending_review(ctx: ToolContext, message: str, custody_lost: bool) -> str:
    """Both pending handbacks preserve custody facts beside their returned text."""
    return _publish_tool_result(ctx, ToolResult(
        status="unavailable" if custody_lost else "ok",
        code="LEGACY_UNAVAILABLE" if custody_lost else "OK", text=message,
        meta={"review_pending": True, "review_custody_lost": custody_lost}))


def _finalize_pending_review(
    ctx: ToolContext,
    commit_message: str,
    commit_start: float,
    *,
    pre_fingerprint: Dict[str, Any],
    post_fingerprint: Dict[str, Any],
) -> Optional[str]:
    """Retain non-terminal custody and its exact index; no Git effect follows a pending wave."""
    if getattr(ctx, "_review_cyber_pending", "") and cyber_review_authority():
        # The pending row belongs to an earlier invocation, not this free continuation.
        return None
    custody_lost = bool(getattr(ctx, "_review_custody_lost", False))
    message = (
        "⚠️ REVIEW_CUSTODY_LOST: the paid review wave is still unresolved, but "
        "its exact process-local custody is unavailable. A second dispatch was "
        "not started; operator reconciliation is required."
        if custody_lost else
        "⚠️ REVIEW_PENDING: physical reviewer work remains in flight. Retry the "
        "same commit to reconcile that exact paid wave; no second dispatch is allowed."
    )
    post_value = str(post_fingerprint.get("fingerprint") or "")
    pre_value = str(pre_fingerprint.get("fingerprint") or "")
    fingerprint_status = (
        "matched" if post_value and post_value == pre_value
        else "mismatch" if post_value else "unavailable"
    )
    _git()._record_commit_attempt(
        ctx,
        commit_message,
        "reviewing",
        block_reason="review_custody_lost" if custody_lost else "review_late_result_pending",
        block_details=message,
        duration_sec=time.time() - commit_start,
        phase="late_wait",
        late_result_pending=True,
        pre_review_fingerprint=pre_value,
        post_review_fingerprint=post_value,
        fingerprint_status=fingerprint_status,
        triad_models=getattr(ctx, "_last_triad_models", []),
        scope_model=getattr(ctx, "_last_scope_model", ""),
        triad_raw_results=getattr(ctx, "_last_triad_raw_results", []),
        scope_raw_result=getattr(ctx, "_last_scope_raw_result", {}),
        degraded_reasons=list(getattr(ctx, "_review_degraded_reasons", []) or []),
        review_retry_key=str(getattr(ctx, "_current_review_retry_key", "") or ""),
    )
    from ouroboros.review_waiting import left_wake_message
    from ouroboros.tools.commit_gate import watch_left_commit_review
    from ouroboros.tools.review_change import left_wave_terms

    if watch_left_commit_review(ctx) and (event := left_wake_message(ctx, getattr(ctx, "_current_review_retry_key", ""))):
        message += f" {event}; {left_wave_terms(commit=True)}"
    # The index is part of this live wave's identity. Retain it for exact
    # reconciliation; rebuilding it from the worktree could review new bytes.
    from ouroboros.tools.review_collection import reference_for
    from ouroboros.review_ledger import ledger_root, load_record
    record = load_record(ledger_root(ctx), str(getattr(ctx, "_current_review_record_id", "") or ""))
    if record:
        message += "\n" + json.dumps({"review_reference": {**reference_for(record), "surface": "commit"}})
    return _publish_pending_review(ctx, message, custody_lost)


def _finalize_blocked_review(
    ctx: ToolContext,
    commit_message: str,
    commit_start: float,
    *,
    combined_msg: str,
    block_reason: str,
    combined_findings: List[Dict[str, Any]],
    pre_fingerprint: Dict[str, Any],
    post_fingerprint: Dict[str, Any],
    block_class: str = "",
    phase: str = "blocking_review",
) -> str:
    """Persist a genuine blocked review result (``phase=owner_control`` for the owner's stop), then unstage the diff."""
    _git()._record_commit_attempt(
        ctx,
        commit_message,
        "blocked",
        block_reason=block_reason,
        block_details=combined_msg,
        duration_sec=time.time() - commit_start,
        critical_findings=combined_findings,
        phase=phase,
        block_class=block_class,
        pre_review_fingerprint=pre_fingerprint.get("fingerprint", ""),
        post_review_fingerprint=post_fingerprint.get("fingerprint", ""),
        fingerprint_status="matched",
        triad_models=getattr(ctx, "_last_triad_models", []),
        scope_model=getattr(ctx, "_last_scope_model", ""),
        triad_raw_results=getattr(ctx, "_last_triad_raw_results", []),
        scope_raw_result=getattr(ctx, "_last_scope_raw_result", {}),
        degraded_reasons=list(getattr(ctx, "_review_degraded_reasons", []) or []),
    )
    if left := _settle_own_staging(ctx, retain=False):
        return f"{combined_msg}\n\n---\n⚠️ GIT_WARNING (reset): {_sanitize_git_error(left)}"
    return combined_msg

def _review_cycle_infra_failure(
    ctx: ToolContext,
    commit_message: str,
    commit_start: float,
    message: str,
) -> Dict[str, Any]:
    """Record and return one fail-closed stage-cycle infrastructure result."""
    if not (getattr(ctx, "_review_resume_pending", False) or getattr(ctx, "_review_collected_peer", None)
            or getattr(ctx, "_review_moved_peer", False)):
        _git()._record_commit_attempt(
            ctx,
            commit_message,
            "failed",
            block_reason="infra_failure",
            block_details=message,
            duration_sec=time.time() - commit_start,
        )
    return {"status": "failed", "message": message}


def _index_outside_selection(ctx: ToolContext, commit_message: str, commit_start: float, outside: List[str],
                             attribution: Optional[Dict[str, Any]], rejoin: bool) -> Dict[str, Any]:
    """Refuse an index that already stages paths outside the selection; nothing is synced or staged
    and the index keeps every entry. Task attribution labels each path; without it the paths are
    only outside the selected set."""
    labels = (("excluded_preexisting_dirty", "already changed when this task's baseline was captured"),
              ("uncertain", "attribution uncertain, not in paths"), ("candidates", "task-attributed, not in paths"))
    facts = ", ".join(outside) if attribution is None else "; ".join(f"{path} (" + next(
        (label for key, label in labels if path in (attribution.get(key) or [])), "not attributed to this task") + ")"
        for path in outside)
    message = ("⚠️ GIT_INDEX_OUTSIDE_SELECTION_BLOCKED: the index already stages path(s) outside the selected paths"
               + (" and this task's open-review candidates" if rejoin and attribution is not None else "")
               + f": {facts}. The review and the commit take the whole index, so they would land with it. Nothing "
               "was synced, staged or reviewed; the index and files are unchanged. Add the ones that belong to this "
               "commit to paths, or retry once the others are no longer staged.")
    if not (rejoin or getattr(ctx, "_review_moved_peer", False)):
        _git()._record_commit_attempt(ctx, commit_message, "blocked", block_reason="index_outside_selection",
                                      block_details=message, duration_sec=time.time() - commit_start, phase="preflight")
    return {"status": "blocked", "message": message, "block_reason": "index_outside_selection"}


def _stage_candidate_for_review(
    ctx: ToolContext,
    commit_message: str,
    commit_start: float,
    *,
    paths: Optional[List[str]],
    came_from_detached_checkout: bool,
    attribution: Optional[Dict[str, Any]] = None,
) -> tuple[List[str], Optional[List[str]], Optional[Dict[str, Any]]]:
    """Resolve literal selection and outside-index conflicts before sync or staging (DEVELOPMENT 08).

    An exact open-wave rejoin adds nothing and keeps its own composition under the lock. A moved peer lends no
    unnamed uncertain paths. ``_stage_own`` records what this call changed for its exits to undo."""
    resume, repo = bool(getattr(ctx, "_review_resume_pending", False)), pathlib.Path(ctx.repo_dir)
    rejoin = resume or getattr(ctx, "_review_collected_peer", None) is not None  # never a merely possible peer

    def fail(message: str) -> tuple:
        return [], None, _git()._review_cycle_infra_failure(ctx, commit_message, commit_start, message)

    def git_failure(label: str, exc: Exception) -> tuple:
        return fail(_publish_git_error(ctx, f"⚠️ GIT_ERROR ({label}): {_sanitize_git_error(str(exc))}"))

    staged: Dict[str, str] = {}
    gone: List[str] = []  # reviewed entries Git now stages as none (``replaced_by_directories``): only their removal
    if paths is not None:
        try:
            paths = [_git().safe_relpath(path) for path in paths if str(path).strip()]
        except ValueError as exc:
            return fail(f"⚠️ PATH_ERROR: {exc}")
        if not paths:
            return fail("⚠️ PATH_ERROR: paths names no file, so nothing was staged; name the files, or omit paths.")
        from ouroboros.tools.release_sync import CARRIER_SPAN_PATHS
        from ouroboros.tools.review_collection import moved_peer_refusal, replaced_by_directories

        try:
            staged, gone = _git()._staged_index(ctx.repo_dir), replaced_by_directories(ctx, paths)
        except Exception as exc:
            return git_failure("staged-status", exc)

        if getattr(ctx, "_review_moved_peer", False) and (refusal := moved_peer_refusal(attribution, staged)):
            return [], None, refusal
        allowed = set(paths) | (set(CARRIER_SPAN_PATHS) if "VERSION" in paths else set())
        if rejoin and attribution is not None:
            allowed |= set(attribution.get("candidates") or []) | set(attribution.get("uncertain") or [])
        if attribution is not None:
            # Carrier expansion never adopts foreign work or freshly unselected uncertainty.
            allowed -= set(attribution.get("excluded_preexisting_dirty") or [])
            if not rejoin:
                allowed -= set(attribution.get("uncertain") or []) - set(paths)
        if outside := sorted(set(staged) - allowed):
            return [], None, _index_outside_selection(ctx, commit_message, commit_start, outside, attribution, rejoin)
    try:
        from ouroboros.tools.review_collection import moved_peer_refusal, subject_moves

        staged = staged if paths is not None else _git()._staged_index(ctx.repo_dir)
        moved = rejoin and not resume and subject_moves(repo, paths if paths is not None else sorted(staged))
        if moved and (refusal := moved_peer_refusal(attribution, staged)):
            return [], None, refusal
        _stage_own(ctx, paths, staged, gone, exact=rejoin and not moved)
    except Exception as exc:
        return git_failure("add", exc)
    try:
        status = _git().run_cmd(["git", "status", "--porcelain", "--ignore-submodules=none"], cwd=ctx.repo_dir)
    except Exception as exc:
        return git_failure("status", exc)
    if not status.strip() and not (paths is None and not came_from_detached_checkout and _clean_assisted_merge(ctx, repo)):
        return fail(
            "⚠️ GIT_LOST_WORKTREE_ON_DETACHED_CHECKOUT_FAILED: working tree is clean "
            "after detached HEAD reconciliation. The detached commits may have been "
            "orphaned. Inspect `git reflog` and restore if needed."
            if came_from_detached_checkout else "⚠️ GIT_NO_CHANGES: nothing to commit.")
    try:
        # Re-read the resulting index through the same NUL-delimited owner, including both rename sides.
        classification_paths = list(_git()._staged_index(ctx.repo_dir))
    except Exception as exc:
        return git_failure("staged-status", exc)
    snapshot_paths = classification_paths or None
    if attribution is not None and isinstance(attribution.get("selection"), dict):
        # A rejoin keeps the earlier whole index; describe that subject, not the narrower automatic proposal.
        uncertain, selected = set(attribution.get("uncertain") or []), set(classification_paths)
        attribution["selection"] = {**attribution["selection"],
                                    "uncertain": sorted(uncertain & selected),
                                    "left_out": sorted(uncertain - selected)}
        ctx._commit_attribution = attribution["selection"]
    return classification_paths, snapshot_paths, None


def _clean_assisted_merge(ctx: ToolContext, repo: pathlib.Path) -> bool:
    """Keeping ours may change only the parent vector; ordinary empty staging still refuses."""
    from supervisor.git_ops import current_repo_dir
    from supervisor.update_merge import authorized_assisted_task, managed_assisted_precommit_verify

    tx = authorized_assisted_task(getattr(ctx, "task_id", ""), getattr(ctx, "task_metadata", None))
    return bool(tx and repo.resolve() == current_repo_dir().resolve() and managed_assisted_precommit_verify(tx)[0])


def _receptive_wave(ctx: ToolContext, wave: contextlib.ExitStack, *, review_only: bool, staged_binding=None) -> tuple:
    """Bind fresh waits to verified frozen bytes, and collecting waits to their original readers."""
    from ouroboros import review_pause
    from ouroboros.review_wave import producers_reading
    from ouroboros.tools.review_change_custody import recorded_reading_checkout
    from ouroboros.tools.review_subject import (
        ReviewSubjectSpec, StagedDiffUnavailable, StagedReviewBindingMismatch, freeze_subject, gate_reading_checkout,
        preparation_ended)

    binding = (None if review_only or _git()._authorized_managed_update_resolver(ctx)
               else review_pause.receptive_binding(ctx, state=getattr(ctx, "_review_wait_selection", None)))

    def retain(checkout):
        return (producers_reading(str(getattr(ctx, "task_id", "") or ""), str(checkout or ""))
                or ({"review_custody_pending": True} if _git()._review_custody_pending(ctx) else {}))

    if getattr(ctx, "_review_reconcile_only", False):
        # Observe the original assignment. The optional exit cleanup neither prepares nor rebinds it.
        attempt = getattr(ctx, "_pending_review_attempt", None)
        if checkout := recorded_reading_checkout(ctx, attempt):
            wave.enter_context(gate_reading_checkout(ctx, retry_key=attempt.review_retry_key, receptive=False,
                staged_binding=staged_binding, retained_checkout=checkout, retain=lambda: retain(checkout)))
        binding, unfrozen = review_pause.recorded_rejoin_binding(ctx, binding) if binding is not None else (None, "")
        wave.enter_context(review_pause.receptive_author(binding))
        return None, unfrozen

    subject, unfrozen = None, ""
    try:
        subject = wave.enter_context(gate_reading_checkout(
            ctx, retry_key=str(getattr(ctx, "_current_review_retry_key", "") or ""), receptive=binding is not None,
            staged_binding=staged_binding,
            retain=lambda: retain(getattr(subject, "checkout", ""))))
    except (StagedReviewBindingMismatch, *preparation_ended()):
        raise
    except Exception as exc:
        unfrozen = (f"receptive_wait_unavailable: the reviewed subject could not be frozen ({type(exc).__name__}: "
                    f"{exc}); this wave kept the synchronous wait on the live index")
    wave.enter_context(review_pause.receptive_author(binding if subject is not None else None))
    if subject is None and staged_binding is not None:
        spec = ReviewSubjectSpec("system_repo", str(ctx.repo_dir), "index", surface="commit_gate", layer="body")
        try:
            subject = freeze_subject(ctx, spec, staged_binding=staged_binding)
        except StagedReviewBindingMismatch:
            raise
        except (StagedDiffUnavailable, ValueError) as exc:  # the Git parent may be unreadable in this live fallback
            raise StagedReviewBindingMismatch(f"cannot freeze the synchronous review source: {exc}") from exc
    return subject, unfrozen


def _frozen_off_binding(ctx, commit_message, commit_start, detail, pre_fingerprint, *, goal, scope) -> Dict[str, Any]:
    """Refuse a missing or mismatched frozen subject before any seat."""
    b = pre_fingerprint["binding"]
    words = (f"⚠️ REVIEW_BLOCKED: The frozen review subject could not be bound to the index (tree {b['tree_sha'][:12]} "
             f"on {b['parents'][0][:12]}): {detail}. No panel request was sent and nothing was committed; "
             "check the staged files and retry.")
    return _record_binding_refusal(ctx, commit_message, commit_start, words, pre_fingerprint, goal=goal, scope=scope)


def unsent_preflight_interruption(ctx: ToolContext) -> tuple[str, str]:
    """A private copy's refusal belongs to its seat. Check the work at handoff, and again after slow revalidation:
    the turn's controls, the author's own send fence (including a Wrap up still awaiting its letter and Restart)
    and the time reserved for the final answer. The preflight seat's own window ends no other review."""
    from ouroboros.deadline_utils import review_deadline_reserve_exhausted
    from ouroboros.review_copy_write import TIME_WORDS
    from ouroboros.review_session_preparation import _review_author_stop
    from ouroboros.tools.review_checkout import checkout_watch

    watch = checkout_watch(ctx.drive_root, ctx.task_id, ctx)
    if watch.heard() and watch.cause in TIME_WORDS:
        return "deadline_reserve", f"REVIEW_STOPPED: {TIME_WORDS[watch.cause]} before the panel."
    if watch.ended or _review_author_stop(ctx) in ("stopped", "owner_restart", "panic"):
        return "owner_stopped", "REVIEW_STOPPED: this work was stopped before the panel."
    if review_deadline_reserve_exhausted(ctx) is not None:
        return "deadline_reserve", "REVIEW_STOPPED: only the time reserved for the final answer remains."
    return "", ""


def _begin_panel(ctx, commit_message, commit_start, pre_fingerprint):
    """A fresh panel may follow an unsent look, but revalidating files and recording the attempt can take the
    author's remaining time. Do not populate another checkout then. Collecting an existing wave needs no new start."""
    look = getattr(ctx, "_commit_preflight", None) or {}
    if look.get("reviewer") and look.get("status") == "not_performed" and not getattr(ctx, "_review_reconcile_only", False):
        reason, message = unsent_preflight_interruption(ctx)
        if message:
            _git()._record_commit_attempt(ctx, commit_message, "blocked", phase="preflight", late_result_pending=False,
                                          block_reason=reason, block_details=message, duration_sec=time.time() - commit_start,
                                          pre_review_fingerprint=pre_fingerprint.get("fingerprint", ""), fingerprint_status="pending")
            _release_review_evidence_if_settled(ctx)
            return {"status": "blocked", "message": message, "block_reason": reason}
    _git()._install_paid_dispatch_stamp(ctx, commit_message, commit_start, pre_fingerprint)
    return None


@contextlib.contextmanager
def _stopped_preparation_closes(ctx, commit_message, commit_start, pre_fingerprint):
    """A Stop, or the ended time, while a copy is written for the author's preflight or for the panel closes this unsent
    attempt: left open, it would refuse the same commit until it expires. An attempt being collected stays as it was."""
    from ouroboros.tools.review_checkout import CheckoutTimeOver, preparation_ended

    try:
        yield
    except preparation_ended() as exc:
        if not getattr(ctx, "_review_reconcile_only", False):
            _git()._record_commit_attempt(
                ctx, commit_message, "blocked", phase="preflight", late_result_pending=False,
                block_reason="deadline_reserve" if isinstance(exc, CheckoutTimeOver) else "owner_stopped",
                block_details=_unsent_stop_words(exc),
                pre_review_fingerprint=pre_fingerprint.get("fingerprint", ""), fingerprint_status="pending",
                duration_sec=time.time() - commit_start)
        raise


def _unsent_stop_words(exc: BaseException) -> str:
    from ouroboros.tools.review_checkout import CheckoutTimeOver

    why = str(exc) if isinstance(exc, CheckoutTimeOver) else "this work was stopped while the reviewed copy was being written"
    return f"⚠️ REVIEW_STOPPED: {why}. No panel request was sent and nothing was committed."


def _record_binding_refusal(ctx, commit_message, commit_start, words, pre_fingerprint, *, goal, scope):
    """Close only this unsent call; the historical attempt and its outcome keep their binding."""
    reason = "review_subject_binding_mismatch"
    record_id = settle_commit_review_ledger(ctx, commit_message, goal=goal, scope=scope, pre_fingerprint=pre_fingerprint,
                                            blocked=True, block_reason=reason, dispatch_refusal={"kind": reason, "message": words})
    _git()._record_commit_attempt(ctx, commit_message, "blocked", block_reason=reason, phase="preflight",
                                 block_details=words, fingerprint_status="invalid", late_result_pending=False,
                                 pre_review_fingerprint=pre_fingerprint.get("fingerprint", ""),
                                 duration_sec=time.time() - commit_start)
    return {"status": "blocked", "message": words, "block_reason": reason, "review_record_id": record_id,
            "pre_fingerprint": pre_fingerprint, "post_fingerprint": {}}


def _reset_commit_review_state(ctx, frames=None, stage_working_files=False):
    """One per-call reset for committing and review-only entry points; ``frames`` is this call's author frames
    exhibit, frozen at its intake (``review_frames.freeze_frames_manifest``); ``stage_working_files``: this call's choice."""
    ctx.last_push_succeeded = False
    ctx._review_advisory = []
    ctx._last_triad_models = []
    ctx._last_scope_model = ""
    ctx._last_triad_raw_results = []
    ctx._last_review_critical_findings = []
    ctx._last_review_block_reason = ctx._review_override_this_call = ""  # a decision this call met (review_overrides)
    ctx._last_review_advisory_findings = []
    ctx._last_scope_raw_result, ctx._last_review_structured = {}, {}
    ctx._review_degraded_reasons = []
    ctx._current_review_tool_name = "commit_reviewed"
    ctx._current_review_retry_key = ctx._current_review_record_id = ""
    ctx._review_resume_pending, ctx._pending_review_attempt = False, None
    ctx._review_open_peers, ctx._review_cyber_pending = [], ""
    ctx._review_reconcile_only = False
    ctx._review_frozen_rows = {}
    ctx._last_review_slot_executions = {}
    ctx._review_custody_lost = False
    ctx._current_review_attempt_number = None
    ctx._review_continuation_seats = frozenset()  # only the successor operations explicitly chosen in this call
    ctx._collect_commit_source = ctx._review_collected_peer = None  # the reference or exact peer this call collects
    ctx._collect_commit_observed_fingerprint = ""
    ctx._review_moved_peer = False
    ctx._author_commit_source = ctx._author_commit_scope = None  # the reference's reviewed subject (``author_scope``)
    ctx._author_commit_source_root = None
    ctx._author_commit_decision = None
    ctx._author_commit_record = None
    ctx._commit_review_status = "unknown"
    ctx._commit_preflight, ctx._commit_panel_buys_wave = None, False
    ctx._commit_review_panel = None
    ctx._preflight_execution, ctx._review_since, ctx._commit_attribution, ctx._tests_gate_outcome = None, "", None, None  # #5180: no gate ran yet
    ctx._commit_review_frames = dict(frames or {})  # THIS call's author frames, never a previous call's
    ctx._review_dispute_input = None  # this call's own prepared input (``review_history.prepare_history``)
    ctx._review_detached_operations = []  # what THIS call's author left (``review_pause.watch_left_review``)
    ctx._staged_selection = None  # what this call staged (``_stage_candidate_for_review``)
    ctx._staging_left = ""  # what an exit did not undo of it (``_settle_own_staging``)
    ctx._stage_working_files, ctx._index_drift = stage_working_files is True, []  # #5180, this call's
    ctx._index_outside, ctx._index_forced, ctx._unstaged_edits_held = [], [], False


from ouroboros.tools.commit_gate import _return_commit_feedback, settle_commit_review_ledger  # noqa: E402


def _run_reviewed_stage_cycle(
    ctx: ToolContext,
    commit_message: str,
    commit_start: float,
    *,
    paths: Optional[List[str]] = None,
    skip_advisory_review: bool = False,
    skip_advisory_pre_review: bool = False,
    skip_tests: bool = False,
    goal: str = "",
    scope: str = "",
    review_rebuttal: str = "",
    came_from_detached_checkout: bool = False,
    require_release_tag: bool = True,
    preflight_reviewer: str = "",
    panel: Any = None,
    review_only: bool = False,
    attribution: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The reviewed stage cycle under this commit's panel (``commit_gate.compose_commit_panel``):
    every pool reader of the cycle — the contract fingerprint, the paid roster, the wave's
    seat vectors, the record — sees the composed seats, exactly as a ``review_change`` wave
    runs under its own; ``None`` (and a panel that is the configured pool) reads the pool.
    ``review_only`` is the non-committing operator cycle, which never reaches Git. A copy whose time was over blocks
    the call; one that was stopped raises, for the turn itself ends there."""
    from ouroboros.tools.review_change import _panel_in_force
    from ouroboros.tools.review_checkout import CheckoutTimeOver, preparation_ended

    ctx._commit_review_panel = dict(panel.facts) if panel is not None else None
    try:
        with (_panel_in_force(panel) if panel is not None else contextlib.nullcontext()):
            return _reviewed_stage_cycle(
                ctx, commit_message, commit_start, paths=paths, skip_advisory_review=skip_advisory_review,
                skip_advisory_pre_review=skip_advisory_pre_review, skip_tests=skip_tests, goal=goal, scope=scope,
                review_rebuttal=review_rebuttal, came_from_detached_checkout=came_from_detached_checkout,
                require_release_tag=require_release_tag, preflight_reviewer=preflight_reviewer,
                review_only=review_only, attribution=attribution)
    except preparation_ended() as exc:
        ctx._review_reconcile_only = False  # as after any refusal before the panel
        _release_review_evidence_if_settled(ctx)
        if not isinstance(exc, CheckoutTimeOver):
            raise
        return {"status": "blocked", "message": _unsent_stop_words(exc), "block_reason": "deadline_reserve"}


def _reviewed_stage_cycle(
    ctx: ToolContext,
    commit_message: str,
    commit_start: float,
    *,
    paths: Optional[List[str]] = None,
    skip_advisory_review: bool = False,
    skip_advisory_pre_review: bool = False,
    skip_tests: bool = False,
    goal: str = "",
    scope: str = "",
    review_rebuttal: str = "",
    came_from_detached_checkout: bool = False,
    require_release_tag: bool = True,
    preflight_reviewer: str = "",
    review_only: bool = False,
    attribution: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    skip_advisory_pre_review = bool(skip_advisory_review or skip_advisory_pre_review)
    # Subject evidence and memo are scoped to this exact attempt.
    ctx._last_review_subject_trees = set()
    ctx._managed_review_subject_memo = {}
    ctx._commit_tests_this_call = "not run in this call"  # until this call's tests gate says otherwise
    classification_paths, snapshot_paths, stage_error = _git()._stage_candidate_for_review(
        ctx,
        commit_message,
        commit_start,
        paths=paths,
        came_from_detached_checkout=came_from_detached_checkout,
        attribution=attribution,
    )
    if stage_error is not None:
        return stage_error
    protected_staged_paths = _git().protected_paths_in(classification_paths)
    runtime_mode = _git()._current_runtime_mode()
    if (
        protected_staged_paths
        and not _git().mode_allows_protected_write(runtime_mode)
        and not _git()._authorized_managed_update_resolver(ctx)
    ):
        msg = _git()._protected_paths_block_message(
            protected_staged_paths,
            runtime_mode=runtime_mode,
            action="commit",
        )
        if not bool(getattr(ctx, "_review_resume_pending", False)):
            if left := _settle_own_staging(ctx, retain=False):
                msg += f"\n\n---\n⚠️ GIT_WARNING (reset): {_sanitize_git_error(left)}"
            _git()._record_commit_attempt(
                ctx, commit_message, "blocked", block_reason="core_protection_blocked", block_details=msg,
                duration_sec=time.time() - commit_start, critical_findings=[], phase="preflight")
        return {"status": "blocked", "message": msg, "block_reason": "core_protection_blocked"}
    pre_fingerprint = _git()._fingerprint_staged_diff(pathlib.Path(ctx.repo_dir))
    if not pre_fingerprint.get("ok"):
        if bool(getattr(ctx, "_review_resume_pending", False)):
            message = "⚠️ REVIEW_BINDING_UNAVAILABLE: cannot verify the exact pending review identity; no new dispatch was started."
        else:
            message = _git()._handle_revalidation_failure(
                ctx,
                commit_message,
                commit_start,
                pre_fingerprint=pre_fingerprint,
                kind="fingerprint_unavailable",
            )
        return {
            "status": "blocked",
            "message": message,
            "block_reason": "fingerprint_unavailable",
            "pre_fingerprint": pre_fingerprint,
            "post_fingerprint": {},
        }
    # Free-cycle identity runs before the preflight and any paid dispatch.
    author_source = getattr(ctx, "_author_commit_source", None)
    gate_outcome = None if author_source is not None else _git()._free_cycle_gate(
        ctx, commit_message, commit_start, pre_fingerprint=pre_fingerprint,
        review_rebuttal=review_rebuttal, goal=goal, scope=scope,
    )
    if gate_outcome is not None and "advisory_replay" not in gate_outcome:
        gate_outcome["message"] = _publish_tool_result(ctx, ToolResult(
            status="blocked", code="LEGACY_BLOCKED", text=gate_outcome["message"]))
        return gate_outcome
    advisory_replay: Optional[Dict[str, Any]] = gate_outcome
    held = getattr(ctx, "_unstaged_edits_held", False) and not getattr(ctx, "_review_reconcile_only", False)  # #5180
    if held and (advisory_replay or {}).get("replay_reason") != "review_pending":  # #5180: a paid wave is collected, none bought
        return unstaged_edits_refusal(ctx, commit_message, commit_start, review_only=review_only)
    if author_source is not None:
        from ouroboros.tools.commit_gate import bind_author_commit_candidate
        preflight = bind_author_commit_candidate(ctx, commit_message, pre_fingerprint)
        if preflight:
            from ouroboros.commit_admission import preflight_evidence_unavailable
            from ouroboros.tools.review import _handle_review_block_or_warning

            ctx._last_review_block_reason = "infra_failure" if preflight_evidence_unavailable(preflight) else "preflight"
            if not cyber_review_authority():  # outside Cyber Pro the continued candidate passes its deterministic checks
                return {"status": "blocked", "message": preflight, "block_reason": ctx._last_review_block_reason}
            _handle_review_block_or_warning(ctx, preflight, "")
        advisory_replay = {"advisory_replay": "Explicit current-author continuation; original reviewer facts retained.", "replay_reason": "author_finish"}
    # Only a call resuming its own open attempt continues that call, whose checks ran before its wave was sent;
    # a new call collecting the completed round's usable verdict at $0 (``_free_cycle_gate``) owes its own (#2410).
    resumes_open = bool(getattr(ctx, "_review_reconcile_only", False) and getattr(ctx, "_review_resume_pending", False))
    binding_error = _git()._review_binding_precondition_error(
        pre_fingerprint, require_release_tag=require_release_tag
    )
    if binding_error:
        if not resumes_open:
            _git()._record_commit_attempt(
                ctx,
                commit_message,
                "blocked",
                block_reason="review_binding_invalid",
                block_details=binding_error,
                duration_sec=time.time() - commit_start,
                phase="preflight",
                pre_review_fingerprint=pre_fingerprint.get("fingerprint", ""),
                fingerprint_status="invalid",
            )
        # Reconciliation is owned only by the exact commit-review dispatch
        # below.  This pre-dispatch refusal has no finally block to clear it.
        ctx._review_reconcile_only = False
        return {
            "status": "blocked",
            "message": binding_error,
            "block_reason": "review_binding_invalid",
            "pre_fingerprint": pre_fingerprint,
            "post_fingerprint": {},
        }
    from ouroboros.review_state import compute_snapshot_hash
    from ouroboros.tools.review_subject import StagedReviewBindingMismatch

    repo = pathlib.Path(ctx.repo_dir)
    selected = set(classification_paths) | set(getattr(getattr(ctx, "_staged_selection", None), "entries", ()))
    snapshot_paths = sorted(selected) or snapshot_paths
    collecting = bool(getattr(ctx, "_review_reconcile_only", False) or getattr(ctx, "_unstaged_edits_held", False))
    compare_worktree = bool(selected and not _git()._authorized_managed_update_resolver(ctx))
    check_worktree = compare_worktree and not collecting
    prepared_snapshot = "" if collecting else compute_snapshot_hash(repo, commit_message, paths=snapshot_paths)

    def revalidate(*, prepared=False):
        after = pre_fingerprint if prepared else project_review_binding(pre_fingerprint, _git()._fingerprint_staged_diff(repo))
        try:
            changed = (not prepared and not collecting
                       and compute_snapshot_hash(repo, commit_message, paths=snapshot_paths) != prepared_snapshot)
            changed = changed or (check_worktree and bool(prepared_index_drift(ctx, selected)))
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            after, changed = {**after, "ok": False, "reason": f"cannot compare selected working files: {exc}"}, False
        return _revalidation_outcome(ctx, commit_message, commit_start, pre_fingerprint, after, worktree_changed=changed)

    if check_worktree and (moved := revalidate(prepared=True)):
        return moved  # a save between staging and the initial snapshot is already too late for this candidate
    from ouroboros.review_evidence import capture_commit_review_evidence, pending_commit_review_evidence

    ctx._commit_review_evidence = (
        pending_commit_review_evidence(ctx) if getattr(ctx, "_review_reconcile_only", False)
        else capture_commit_review_evidence(ctx) if advisory_replay is None else {})
    if getattr(ctx, "_review_reconcile_only", False):  # the seats' frozen frames, never this call's manifest
        from ouroboros.review_frames import FRAMES_KEY
        ctx._commit_review_frames = pending_commit_review_evidence(ctx, FRAMES_KEY)
    if resumes_open:  # the seats' frozen exhibit, never this call's tests
        ctx._preflight_execution = pending_commit_review_evidence(ctx, "preflight_execution") or {"status": "unobserved"}
    preflight_gate_outcome = None
    if not resumes_open and not getattr(ctx, "_unstaged_edits_held", False):  # a held collection tests no working file it did not review
        ctx._commit_panel_buys_wave = advisory_replay is None and not getattr(ctx, "_review_reconcile_only", False)
        with _stopped_preparation_closes(ctx, commit_message, commit_start, pre_fingerprint):
            preflight_gate_outcome = _git()._preflight_and_tests_gate(
                ctx, commit_message, commit_start,
                classification_paths=classification_paths,
                preflight_reviewer=preflight_reviewer,  # held collection and exact open rejoin already skip this gate
                skip_advisory_pre_review=skip_advisory_pre_review,
                skip_tests=skip_tests,
                review_rebuttal=review_rebuttal,
                goal=goal, scope=scope, review_only=review_only,
                staged=pre_fingerprint,  # the exhibit relates recorded runs to its bound HEAD and tree
                before_look=revalidate, collected_look_paths=selected if collecting and compare_worktree else (),
            )
    preflight_gate_outcome = preflight_gate_outcome or (None if resumes_open else revalidate())
    if preflight_gate_outcome is not None:
        ctx._review_reconcile_only = False  # refused before collecting: leak no no-dispatch flag (as above)
        _release_review_evidence_if_settled(ctx)
        return preflight_gate_outcome
    _git()._record_commit_attempt(
        ctx, commit_message, "reviewing", duration_sec=time.time() - commit_start, phase="review",
        pre_review_fingerprint=pre_fingerprint.get("fingerprint", ""), fingerprint_status="pending",
        rebuttal_sha256=str(getattr(ctx, "_current_review_rebuttal_sha256", "") or ""),
        review_contract_fingerprint=str(getattr(ctx, "_current_review_contract_fingerprint", "") or ""),
        review_retry_key=str(getattr(ctx, "_current_review_retry_key", "") or ""),
        late_result_pending=bool(getattr(ctx, "_review_reconcile_only", False)),
    )

    if author_source is not None:
        review_err, scope_result, triad_block_reason, triad_advisory = None, None, "", []
        ctx._review_advisory.append("Explicit author continuation; no fresh reviewer approval was created.")
    elif advisory_replay is not None:
        review_err, scope_result, triad_block_reason, triad_advisory = None, None, "", []
        from ouroboros.tools.commit_gate import disclose_commit_review_replay
        disclose_commit_review_replay(ctx, advisory_replay)
    else:
        if stopped := _begin_panel(ctx, commit_message, commit_start, pre_fingerprint):
            return stopped
        try:
            with contextlib.ExitStack() as wave:
                with _stopped_preparation_closes(ctx, commit_message, commit_start, pre_fingerprint):
                    subject, unfrozen = _receptive_wave(ctx, wave, review_only=review_only, staged_binding=pre_fingerprint["binding"])
                review_err, scope_result, triad_block_reason, triad_advisory = _git()._run_parallel_review(
                    ctx, commit_message, goal=goal, scope=scope, review_rebuttal=review_rebuttal, subject=subject,
                    review_binding_fingerprint=str(pre_fingerprint.get("fingerprint") or ""))
            if unfrozen:
                ctx._review_degraded_reasons = [*(getattr(ctx, "_review_degraded_reasons", None) or []), unfrozen]
        except StagedReviewBindingMismatch as exc:
            return _frozen_off_binding(ctx, commit_message, commit_start, str(exc), pre_fingerprint, goal=goal, scope=scope)
        finally:
            _git()._reconcile_and_clear_review_roster(ctx)
            _release_review_evidence_if_settled(ctx)
    blocked, combined_msg, block_reason, combined_findings, scope_advisory = _git()._aggregate_review_verdict(
        review_err, scope_result, triad_block_reason, triad_advisory, ctx, commit_message, commit_start, ctx.repo_dir)
    if scope_advisory:
        advisory_list = getattr(ctx, "_review_advisory", None)
        if isinstance(advisory_list, list):
            advisory_list.extend(scope_advisory)
    settle_commit_review_ledger(ctx, commit_message, goal=goal, scope=scope, pre_fingerprint=pre_fingerprint,
                                blocked=blocked, block_reason=block_reason,
                                combined_findings=combined_findings, author_source=author_source, advisory_replay=advisory_replay)
    post_fingerprint = project_review_binding(pre_fingerprint, _git()._fingerprint_staged_diff(repo))
    # Committing calls return before Git; only Cyber Pro's review-only cycle can keep its material outcome here.
    hand_back_all = not review_only or not cyber_review_authority()
    if author_source is None and _git()._review_custody_pending(ctx, counted_only=True) and (pending_message := _git()._finalize_pending_review(
            ctx, commit_message, commit_start,
            pre_fingerprint=pre_fingerprint, post_fingerprint=post_fingerprint)):
        custody_lost = bool(getattr(ctx, "_review_custody_lost", False))
        if hand_back_all:
            feedback = _return_commit_feedback(ctx, commit_message, commit_start, pre_fingerprint, post_fingerprint, pending=True)
            feedback["message"] = _publish_pending_review(ctx, feedback["message"], custody_lost)
            return feedback
        return {
            "status": "blocked",
            "message": pending_message,
            "block_reason": "review_custody_lost" if custody_lost else "review_late_result_pending",
            "review_record_id": str(getattr(ctx, "_current_review_record_id", "") or ""),
            "pre_fingerprint": pre_fingerprint,
            "post_fingerprint": post_fingerprint,
        }
    revalidation = _revalidation_outcome(ctx, commit_message, commit_start, pre_fingerprint, post_fingerprint)
    if revalidation is not None:
        return revalidation
    _subject_mismatch = _git()._subject_binding_mismatch_outcome(
        ctx, commit_message, commit_start, pre_fingerprint, post_fingerprint
    )
    if _subject_mismatch is not None:
        return _subject_mismatch
    from ouroboros.review_custody import REVIEW_STOP_WORDS, review_stop_cause
    from ouroboros.deadline_utils import owner_deadline_exhausted_for_context

    material = (blocked or combined_findings or getattr(ctx, "_last_review_critical_findings", [])
                or getattr(ctx, "_last_review_advisory_findings", []) or scope_advisory
                or getattr(ctx, "_last_review_block_reason", "") or triad_block_reason
                or getattr(ctx, "_review_degraded_reasons", []) or advisory_replay is not None)
    stop = review_stop_cause(ctx) or ("owner_deadline" if owner_deadline_exhausted_for_context(ctx) else "")
    if stop:  # a stop of the work, not a review refusal: say what stopped it and keep what the review returned
        # No record id in the words: ``commit_gate.name_review_record`` appends it, and the stopped seats' offer, after.
        record = str(getattr(ctx, "_current_review_record_id", "") or "")
        blocked, block_reason, combined_msg = True, "owner_stopped", (
            f"⚠️ REVIEW_STOPPED: {REVIEW_STOP_WORDS[stop]}; this commit was not made."
            + (" The review's outcome is kept in its review record." if record else "")
            + (f"\n\nWhat the review returned:\n{combined_msg}" if combined_msg else ""))
    if (author_source is None and (not review_only or (hand_back_all and material))
            and block_reason != "owner_stopped"):
        return _return_commit_feedback(ctx, commit_message, commit_start, pre_fingerprint, post_fingerprint,
                                       reason=block_reason or triad_block_reason or getattr(ctx, "_last_review_block_reason", "") or "author_decision_required", findings=combined_findings or [
                *getattr(ctx, "_last_review_critical_findings", []),
                *(scope_result.critical_findings if scope_result is not None else [])])
    if blocked:  # only the owner's stop reaches here; the attempt keeps the dispatch's paid-cycle fact
        block_class = _git().classify_review_block(
            triad_blocked=bool(review_err),
            triad_block_reason=str(triad_block_reason or ""),
            scope_blocked=bool(scope_result is not None and getattr(scope_result, "blocked", False)),
            scope_raw_result=getattr(ctx, "_last_scope_raw_result", {}) or {},
        )
        blocked_message = _git()._finalize_blocked_review(
            ctx, commit_message, commit_start, combined_msg=combined_msg,
            block_reason=block_reason, combined_findings=combined_findings,
            pre_fingerprint=pre_fingerprint, post_fingerprint=post_fingerprint,
            block_class=block_class, phase="owner_control",
        )
        if block_reason == "owner_stopped":
            blocked_message = _publish_tool_result(ctx, ToolResult(
                status="blocked", code="LEGACY_BLOCKED", text=blocked_message))
        return {
            "status": "blocked", "message": blocked_message, "block_reason": block_reason,
            "review_record_id": str(getattr(ctx, "_current_review_record_id", "") or ""),
            "pre_fingerprint": pre_fingerprint,
            "post_fingerprint": post_fingerprint,
            "combined_findings": combined_findings,
        }
    ctx._commit_review_status = ("author_continued" if author_source is not None else
        "passed" if advisory_replay is None and not material and scope_result is not None
        and getattr(scope_result, "status", "") == "responded" and getattr(ctx, "_last_triad_raw_results", []) else "not_confirmed")
    return {
        "status": "passed", "message": "", "review_record_id": str(getattr(ctx, "_current_review_record_id", "") or ""),
        "pre_fingerprint": pre_fingerprint,
        "post_fingerprint": post_fingerprint,
    }


def _run_non_committing_review_cycle(
    ctx: ToolContext,
    commit_message: str,
    *,
    paths: Optional[List[str]] = None,
    skip_advisory_review: bool = False,
    skip_advisory_pre_review: bool = False,
    goal: str = "",
    scope: str = "",
    review_rebuttal: str = "",
    preflight_reviewer: str = "",
    reviewers: Optional[List[str]] = None,
    reason: str = "",
    frames: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The review-only cycle; ``frames``: the author's frames its caller froze at intake."""
    from ouroboros.tools.commit_gate import compose_commit_panel
    from ouroboros.tools.review_change import ReviewChangeArgumentError

    skip_advisory_pre_review = bool(skip_advisory_review or skip_advisory_pre_review)
    ctx.last_reviewed_commit_sha = ""
    _git()._reset_commit_review_state(ctx, frames)
    commit_start = time.time()
    if not commit_message.strip():
        return {"status": "failed", "message": _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text="⚠️ ERROR: commit_message must be non-empty."))}
    try:
        panel = compose_commit_panel(ctx, list(reviewers or []), str(reason or ""))
    except ReviewChangeArgumentError as exc:
        return {"status": "failed", "message": _publish_tool_result(ctx, ToolResult(
            status="error", code="TOOL_ARG_ERROR", text=f"⚠️ TOOL_ARG_ERROR: {exc} Nothing was staged, reviewed or recorded."))}
    ctx._current_review_commit_message = commit_message
    try:
        lock = _git()._acquire_git_lock(ctx)
    except Exception as exc:
        return {"status": "failed", "message": _publish_git_error(ctx, f"⚠️ GIT_ERROR (lock): {exc}")}

    try:
        if overlap_err := _git()._check_overlapping_review_attempt(ctx):
            _git()._record_commit_attempt(ctx, commit_message, "blocked", block_reason="overlap_guard",
                                          block_details=overlap_err, duration_sec=0.0, phase="preflight")
            return {"status": "blocked", "block_reason": "overlap_guard", "message": _publish_tool_result(
                ctx, ToolResult(status="blocked", code="LEGACY_BLOCKED", text=overlap_err))}
        outcome = _git()._run_reviewed_stage_cycle(
            ctx, commit_message, commit_start, paths=paths,
            skip_advisory_pre_review=skip_advisory_pre_review, goal=goal, scope=scope,
            review_rebuttal=review_rebuttal, preflight_reviewer=preflight_reviewer, panel=panel, review_only=True)
        if outcome.get("status") == "passed":
            pre_fingerprint = outcome.get("pre_fingerprint", {}) or {}
            post_fingerprint = outcome.get("post_fingerprint", {}) or {}
            _git()._record_commit_attempt(
                ctx,
                commit_message,
                "reviewed",
                duration_sec=time.time() - commit_start,
                phase="review_only",
                late_result_pending=_git()._review_custody_pending(ctx),
                pre_review_fingerprint=pre_fingerprint.get("fingerprint", ""),
                post_review_fingerprint=post_fingerprint.get("fingerprint", ""),
                fingerprint_status="matched",
                triad_models=getattr(ctx, "_last_triad_models", []),
                scope_model=getattr(ctx, "_last_scope_model", ""),
                triad_raw_results=getattr(ctx, "_last_triad_raw_results", []),
                scope_raw_result=getattr(ctx, "_last_scope_raw_result", {}),
                degraded_reasons=list(getattr(ctx, "_review_degraded_reasons", []) or []),
            )
            ctx._coupling_review_history = {}
            outcome["message"] = (
                "Cyber Pro: review-only operation completed; independent failures and pending work remain recorded. "
                if cyber_review_authority() else
                "Review-only cycle completed; failed or missing review remains recorded. "
                if "review_technical_failure_advisory" in (getattr(ctx, "_review_degraded_reasons", []) or [])
                else "Review-only cycle passed. "
            )  # its index sentence follows the cleanup below, as observed
        return outcome
    finally:
        custody = _git()._review_custody_pending(ctx)
        failure = _settle_own_staging(ctx, retain=custody or (  # nothing when nothing staged
            bool(getattr(ctx, "_review_resume_pending", False)) and (locals().get("outcome") or {}).get("status") != "passed"))
        failure, ctx._staging_left = failure or getattr(ctx, "_staging_left", ""), ""  # or what the preflight left
        unstage_warning = f"⚠️ GIT_WARNING (reset): {_sanitize_git_error(failure)}" if failure else ""
        _git()._release_git_lock(lock)
        if (locals().get("outcome") or {}).get("status") == "passed":
            outcome["message"] += ("Commit was not created; the index is retained while review custody is pending."
                                   if custody else "Commit was not created, and this call's staging was not all undone "
                                   "(see below)." if failure else "Commit was not created and this call's staging was "
                                   "undone.")
        if unstage_warning and 'outcome' in locals():
            outcome["message"] = (append_published_text(ctx, message, f"\n\n---\n{unstage_warning}")
                                  if (message := str(outcome.get("message") or "")) else unstage_warning)
