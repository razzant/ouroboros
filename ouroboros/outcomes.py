"""Judges a task's ending on separate axes, among them execution, artifacts, review and objective.

Lifecycle, execution health, artifacts, review, and objective evaluation are
separate axes. Tool errors remain evidence without degrading a delivered answer.
A settled result review of the delivered answer (a recorded task acceptance on
older records) or a qualified Advisory author completion establishes objective
success; neither final text nor absent tool errors can. Typed runtime evidence may conservatively
degrade an otherwise ``not_evaluated`` objective. An oversized ledger rides as
a stub whose ``summary`` is re-projected from the artifact file; the stub is
never a source for entries or axes.
"""

from __future__ import annotations

import copy
import json
import logging
import pathlib
from hashlib import sha256
from typing import Any, Dict, List, Optional

from ouroboros import _outcome_receipts
# Tool-call trace vocabulary + execution-axis classifier (leaf module). Re-exported
# here so `from ouroboros.outcomes import _classify_tool_errors/_POLICY_DENIAL_STATUSES/...`
# keeps resolving for every historical import site.
from ouroboros._outcome_tool_errors import (  # explicit re-exports, one statement
    HOST_INTERRUPTED as HOST_INTERRUPTED,
    _BLOCKING_TOOL_STATUSES as _BLOCKING_TOOL_STATUSES,
    _classify_tool_errors as _classify_tool_errors,
    _is_ignored_readonly_block as _is_ignored_readonly_block,
    _NON_EFFECT_OBSERVATION_STATUSES as _NON_EFFECT_OBSERVATION_STATUSES,
    _OK_TOOL_STATUSES as _OK_TOOL_STATUSES,
    _POLICY_DENIAL_STATUSES as _POLICY_DENIAL_STATUSES,
    _ROOT_WRITE_TOOLS as _ROOT_WRITE_TOOLS,
    SAFETY_HELD_STATUSES as SAFETY_HELD_STATUSES,
    SAFETY_OVERRIDE_FACT, safety_overridden as safety_overridden,
    _unresolved_tool_errors as _unresolved_tool_errors,
    WARN_SAFETY_OVERRIDDEN as WARN_SAFETY_OVERRIDDEN,
    warns_without_review as warns_without_review,
)
from ouroboros.headless import (
    ARTIFACT_STATUS_FAILED,
    ARTIFACT_STATUS_FINALIZING,
    ARTIFACT_STATUS_PENDING,
    ARTIFACT_STATUS_READY,
)
from ouroboros.outcome_receipt_store import (  # noqa: F401 - public compatibility re-exports
    append_verification_receipt,
    merge_verification_receipts,
    read_context_verification_receipts,
    read_verification_receipts,
    read_verification_receipts_from_roots,
    verification_receipts_path,
)
from ouroboros.task_results import (
    STATUS_CANCEL_REQUESTED,
    STATUS_REJECTED_DUPLICATE,
    legacy_plan_review_projection,
    validate_task_id,
)
from ouroboros.utils import atomic_write_json, utc_now_iso

log = logging.getLogger(__name__)


RESULT_SUCCEEDED = "succeeded"
RESULT_FAILED = "failed"
RESULT_INFRA_FAILED = "infra_failed"
RESULT_PARTIAL = "partial"

OBJECTIVE_NOT_EVALUATED = "not_evaluated"
OBJECTIVE_PASS = "pass"
OBJECTIVE_FAIL = "fail"
OBJECTIVE_DEGRADED = "degraded"

EXECUTION_OK = "ok"
EXECUTION_DEGRADED = "degraded"
EXECUTION_FAILED = "failed"
EXECUTION_INFRA_FAILED = "infra_failed"
EXECUTION_CANCELLED = "cancelled"
EXECUTION_INTERRUPTED = "interrupted"
# Forced finalization (deadline/budget/round limit) with a real extracted
# answer is an honest positive shelf, not a failure. The gate is DETERMINISTIC
# runtime facts only: a force-finalization reason code plus a non-empty,
# non-error final text — never prose classification (P5-safe, no whitewash).
EXECUTION_BEST_EFFORT = "best_effort"

OBJECTIVE_BEST_EFFORT = "best_effort"

# Reason codes whose forced finalization may yield a best-effort outcome.
# deadline_local is the loop-local sibling of finalization_grace (v6.33.0 WS2): a
# genuinely-extracted answer at a real deadline must land as best_effort, not an
# agent failure — same as the supervisor finalize_now path.
# provider_unavailable is deliberately NOT here (it was, until the slime-saga
# audit): a provider outage interrupts a task with the objective unmet, and the
# best-effort promotion turned that into "completed" — a lie that hid a real
# outage from the owner. The rail stamps infra_failed instead (loop.py
# _handle_provider_unavailable); salvage text still rides the result body.
# S3 (Q1/Q3=A, 2026-08-15): the typed rail for the owner's "Wrap up"
# graceful stop — one bounded tool-less finalization turn requested through the
# durable stop intent. Distinct from every deadline/budget truncation reason.
# Defined here, above its first consumer set (module-load order).
REASON_OWNER_REQUESTED_FINALIZATION = "owner_requested_finalization"
BEST_EFFORT_REASON_CODES = frozenset({
    "budget_exhausted",
    "round_limit",
    "finalization_grace",
    "deadline_local",
    "children_unabsorbed",  # Historical records only; reminders no longer force a terminal.
    # S3 (Q1/Q3=A, 2026-08-15): the owner asked the task to summarize and stop.
    # A successful owner-requested finalization is an honest best-effort
    # completion — NEVER recorded as the false ``acceptance_bypassed_deadline``
    # that reusing finalization_grace would persist (CF-02/REASON-001).
    REASON_OWNER_REQUESTED_FINALIZATION,
})

# Typed final-answer protocol marker (machine-readable deliverable payload,
# separate from reasoning prose). Since v6.60.0 the instruction to end a
# short-deliverable answer with this exact line comes from the per-task
# contract (answer_protocol="final_answer_line"), never from prompts/SYSTEM.md.
FINAL_ANSWER_MARKER = "FINAL ANSWER:"

OUTCOME_TIER_SOLVED = "solved"
OUTCOME_TIER_BEST_EFFORT = "best_effort"
OUTCOME_TIER_BLOCKED = "blocked_with_evidence"
_OUTCOME_TIERS = (OUTCOME_TIER_SOLVED, OUTCOME_TIER_BEST_EFFORT, OUTCOME_TIER_BLOCKED)

REASON_FINAL_MESSAGE = "final_message"
REASON_EMPTY_FINAL_TEXT = "empty_final_text"
REASON_PROVIDER_FAILURE = "provider_failure"
REASON_TASK_EXCEPTION = "task_exception"
REASON_DEEP_SELF_REVIEW_UNAVAILABLE = "deep_self_review_unavailable"
REASON_DEEP_SELF_REVIEW_ERROR = "deep_self_review_error"
REASON_TOOL_FAILURE = "tool_failure"
REASON_AUTHORING_HANDOVER_INCOMPLETE = "authoring_handover_incomplete"
REASON_DELIVERY_CONTROL_DEGRADED = "delivery_control_degraded"
REASON_CHILD_RESULTS_DEFERRED = "child_results_deferred"
# The reasons and statuses named "acceptance" below are the vocabulary of task-acceptance
# decisions stored before the result review replaced that machine. Nothing writes them
# now; old task cards (the cause sentences) and the objective reader still read them.
# HQ1 (2026-08-15): the owner-hurry acceptance-skip reason. A finite typed
# acceptance-decision reason ONLY — deliberately NOT a member of
# ACCEPTANCE_BYPASS_REASON_BY_RAIL (it is an owner-approved skip, not a forced
# rail), never a lifecycle status, commit-review reason, truncation reason, or
# BEST_EFFORT reason.
REASON_ACCEPTANCE_SKIPPED_OWNER_HURRY = "owner_hurry"
# Owner D10/D27 (2026-08-15): the shared review-cycle cap (``review_cycles.py``)
# spent under BLOCKING enforcement. One typed reason AND event name: a blocking
# result review that could buy no review of its result reads as it (an old
# acceptance decision carried it as its reason); plan review stamps it on the held
# wave/event. The host objective then terminalizes as BLOCKED
# (``blocked_with_evidence``) — never ``best_effort``.
REASON_REVIEW_CYCLES_EXHAUSTED = "review_cycles_exhausted"

# B2b: a BLOCKING plan review whose recorded wave proves its reviewer quorum is
# STRUCTURALLY unreachable (typed window-exhausted rows leave fewer live slots
# than the quorum). The gate releases finalization for an agent-CHOSEN honest
# blocked terminal — the review stays open, implementation stays held, and the
# objective terminalizes BLOCKED exactly like the spent-cap case above.
REASON_REVIEW_QUORUM_UNREACHABLE = "plan_review_quorum_unreachable"

# A-material (owner ratification 2026-08-30): the agent resubmitted the SAME paid
# acceptance identity, so a recorded verdict that was NOT a clean PASS was replayed
# for free; the objective terminalized BLOCKED like the spent-cap case above.
REASON_IDENTICAL_ACCEPTANCE_REFUSED = "identical_acceptance_refused"

# #1223: the host could not assemble the acceptance evidence LOCALLY, before any
# reviewer existed: the host's own failure, not a reviewer verdict. The decision's
# `acceptance_incident` carries the incident identity and the real host attempt count.
REASON_ACCEPTANCE_PREPARATION_FAILED = "acceptance_preparation_failed"

# The old decision reasons whose (finalized_unaccepted, reason) PAIR terminalizes the
# objective axis BLOCKED; ``_objective_axis`` reads them on stored review axes.
_ACCEPTANCE_BLOCKED_TERMINAL_REASONS = frozenset({
    REASON_REVIEW_CYCLES_EXHAUSTED,
    REASON_IDENTICAL_ACCEPTANCE_REFUSED,
    "author_stop",
})

# CLOSED mapping: forced-finalization rail (the loop's typed reason_code) -> the typed
# acceptance-bypass reason an old decision carries when a rail ended the task before an
# OWED panel ran (both deadline rails collapse to ONE reason). The cause sentences read
# it so a bypass and its rail are not said twice.
ACCEPTANCE_BYPASS_REASON_BY_RAIL = {
    "budget_exhausted": "acceptance_bypassed_budget_exhausted",
    "round_limit": "acceptance_bypassed_round_limit",
    "finalization_grace": "acceptance_bypassed_deadline",
    "deadline_local": "acceptance_bypassed_deadline",
    "provider_unavailable": "acceptance_bypassed_provider_unavailable",
    "context_overflow": "acceptance_bypassed_context_overflow",
    "children_unabsorbed": "acceptance_bypassed_children_unabsorbed",
    # The owner-stop rail bypasses an owed panel because the OWNER asked the
    # task to wrap up now — its own typed reason, never the deadline's (CF-02).
    REASON_OWNER_REQUESTED_FINALIZATION: "acceptance_bypassed_owner_requested_finalization",
}

# v6.78.0 (owner Q23=B): an old HOST acceptance decision carried one of three owner-facing
# states, each with a typed `reason` (`revision_requested` was the third). This is the HOST decision vocabulary only —
# the reviewer's own PASS|FAIL|DEGRADED verdict vocabulary is a different layer.
ACCEPTANCE_ACCEPTED = "accepted"
ACCEPTANCE_FINALIZED_UNACCEPTED = "finalized_unaccepted"

# When unresolved or cosmetic errors other than failed reads exist but no review of the result ran, the
# execution axis is OK yet "did it actually work?" was never judged: surface a
# structural warning so a default-`auto` overclaim isn't displayed as clean.
WARN_RESIDUAL_TOOL_ERRORS_WITHOUT_REVIEW = "residual_tool_errors_without_review"
# A turn produced reviewable effects and nothing examined the result after its last effect
# (``result_unexamined``): no executed check and no result review. A declaration that nothing
# is machine-checkable, a confirmed path and the write itself are statements, not an
# examination. A BINARY transparency flag that keeps the result solved (never a downgrade —
# anti-oscillation), shown in the details, never on the headline (owner, 9 Nov 2026).
WARN_RECEIPT_ABSENT = "receipt_absent"
# A failed check no later check of the same verification passed; ``verification_red`` beside it holds the fact.
WARN_VERIFICATION_RED = "verification_red_unreconciled"
# Finished direct children whose results carry no recorded decision (``child_result_dispositions.undecided``).
WARN_CHILDREN_UNDECIDED = "children_undecided"
# Facts for the owner's details that ask nothing of the owner: the headline stays Done (9 Nov 2026).
DETAIL_ONLY_WARNINGS = frozenset({WARN_RECEIPT_ABSENT, WARN_VERIFICATION_RED, WARN_CHILDREN_UNDECIDED})
# Receipt statuses that are not ledger failures: a pass, an observed artifact, an honest declaration.
_RECEIPT_GROUNDING_STATUSES = frozenset({"pass", "observed", "declared"})


def _terminal_zero_run_receipt_present(receipts: List[Dict[str, Any]]) -> bool:
    """True when the actor already made its terminal no-leaf decision.

    Such a receipt is intentionally not grounding, but the local-readonly actor
    also no longer exposes the general verification tool after this terminal
    choice.  Do not inject an impossible ``call verify_and_record`` reminder;
    the final outcome projection still discloses missing deliverable
    grounding independently.
    """
    from ouroboros.outcome_receipt_store import terminal_zero_run_receipt

    return any(terminal_zero_run_receipt(receipt) for receipt in receipts)

# Historical name of the RED-reconciling statuses; the SSOT now lives next to the
# reconciliation core it parameterizes (see `_outcome_receipts.RED_RECONCILING_STATUSES`).
_RECEIPT_RED_RECONCILING_STATUSES = _outcome_receipts.RED_RECONCILING_STATUSES
plan_review_awaiting = _outcome_receipts.plan_review_awaiting  # the task-row reader of `execution.plan_review`

# Ledger entry statuses that do NOT count as a failure for ``summary.has_failures``.
# SSOT: the receipt grounding statuses (pass/observed/declared) are folded in so a turn
# that grounded itself via a successful artifact_observation (``observed``) or an honest
# no_visible_machine_contract declaration (``declared``) is NOT mis-read as a ledger
# failure. A plain run-kind verify pass is already ``pass``.
_LEDGER_NON_FAILURE_STATUSES = (
    frozenset({"", "ok", RESULT_SUCCEEDED, "pass", OBJECTIVE_NOT_EVALUATED, "ignored"})
    | _RECEIPT_GROUNDING_STATUSES
    # refused_out_of_scope: an artifact_observation whose path is outside the observable
    # roots is a POLICY refusal (honest telemetry), NOT a verification failure (v6.57.0).
    | frozenset({"refused_out_of_scope"})
    # tool_reported_failure: the tool RAN and answered honestly ({"ok": false} — a
    # diagnostic reporting what it was called to find). A finding, not a failure.
    | frozenset({"tool_reported_failure"}) | _NON_EFFECT_OBSERVATION_STATUSES
    | SAFETY_HELD_STATUSES  # a call Safety held is no failure; its execution-axis record keeps it visible
    | _OK_TOOL_STATUSES  # a typed ok answer with its own bucket (autocorrected, undeclared-output note): listed, no failure
)


def _merge_objective_warning(objective: Dict[str, Any], code: str) -> None:
    """Add a structural objective warning WITHOUT clobbering an existing one.
    Warnings can co-occur (cosmetic residual + receipt_absent), so ``warning``
    (singular) stays the primary string for back-compat while ``warnings`` (list)
    accumulates every distinct code. Explicit merge semantics (no last-writer-wins)."""
    if not isinstance(objective, dict) or not code:
        return
    existing = objective.get("warnings")
    warnings = list(existing) if isinstance(existing, list) else []
    primary = objective.get("warning")
    if primary and primary not in warnings:
        warnings.append(primary)
    if code not in warnings:
        warnings.append(code)
    objective["warnings"] = warnings
    if not objective.get("warning"):
        objective["warning"] = code


def result_unexamined(llm_trace: Dict[str, Any]) -> bool:
    """Whether nothing examined this result since it last changed: the turn has reviewable effects and, after the
    last one that changed it (``_outcome_receipts.result_changes``), no check counted (``executed_check``: even a
    failed check, but not an explicitly unconfirmed run) and no result review was asked for (a call the ceiling or a
    continuation refused at $0 asks for nothing) or bound. A reviewed commit as the last effect passed its change
    review. The finish-door notice and the ``receipt_absent`` record read this one fact (P7; audit 11.11, item 18).
    Typed calls only, never message content (P5)."""
    calls = llm_trace.get("tool_calls") or []
    effects = _outcome_receipts.result_changes(calls, reviewable_effect_projection(llm_trace))
    if not effects:
        return False
    last = effects[-1]
    if last["tool"] in _EFFECT_COMMIT_TOOLS:
        return False
    for call in calls[last["index"] + 1:]:
        if not isinstance(call, dict) or call.get("is_error"):
            continue
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        if _outcome_receipts.executed_check(call):
            return False
        if call.get("tool") == "review_change" and str(args.get("subject") or "") == "result":
            meta = call.get("tool_result_meta") if isinstance(call.get("tool_result_meta"), dict) else {}
            receipt = meta.get("review_delivery") if isinstance(meta.get("review_delivery"), dict) else {}
            record_id = str(receipt.get("record_id") or "")
            run = next((row for row in llm_trace.get("review_runs") or [] if isinstance(row, dict)
                        and str(row.get("record_id") or "") == record_id), None) if record_id else None
            # A typed $0 refusal, or this call's exact run refused or superseded (#3304), examined nothing: the
            # bound-run check below decides. A call without typed linkage stays counted as asked for (legacy).
            if not (isinstance(meta.get("result_review_refusal"), dict)
                    or (run is not None and (run.get("aggregate") == "NOT_DISPATCHED"
                                             or run.get("superseded_by_revision")))):
                return False
    # Only a current bound review speaks for this result: every new delivery candidate supersedes the runs bound
    # so far (``review_result.supersede_result_runs``), a run of an earlier version stands beside the delivered
    # bytes as that version's, and a $0 refusal examined nothing.
    return not any(isinstance(run, dict) and run.get("surface") == "result" and not run.get("superseded_by_revision")
                   and not run.get("earlier_revision") and run.get("aggregate") != "NOT_DISPATCHED"
                   for run in llm_trace.get("review_runs") or [])


def apply_receipt_absent_flag(
    loop_outcome: Dict[str, Any], llm_trace: Dict[str, Any], drive_root: Any, task_id: str,
    *, receipts: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Run by the host AFTER ``derive_loop_outcome`` and BEFORE the verification ledger. Inject durable
    verify_and_record receipts into the trace so the ledger records them; then, on a clean turn (execution ok — NOT
    best_effort/degraded/failed), flag ``receipt_absent`` when nothing examined the result after it last changed
    (``result_unexamined``; never a turn without effects: plain prose can itself be the deliverable),
    ``verification_red_unreconciled`` with its fact ``verification_red`` (``_outcome_receipts.red_check_fact``) when a
    check failed and no later check of it passed, and ``children_undecided`` for finished direct children without a
    recorded decision. All are BINARY details that keep the result solved (never a downgrade — anti-oscillation) and
    never raise the headline (``DETAIL_ONLY_WARNINGS``). Applied before ``outcome_axes`` is normalized so the
    persisted axes and the ledger agree."""
    receipt_rows = (
        receipts if isinstance(receipts, list)
        else read_verification_receipts(drive_root, task_id)
    )
    if receipt_rows:
        llm_trace["verification_receipts"] = receipt_rows
    axes = loop_outcome.get("outcome_axes") if isinstance(loop_outcome.get("outcome_axes"), dict) else {}
    objective = axes.get("objective") if isinstance(axes.get("objective"), dict) else None
    execution = axes.get("execution") if isinstance(axes.get("execution"), dict) else {}
    if not isinstance(objective, dict) or str(execution.get("status") or "") != EXECUTION_OK:
        return
    if result_unexamined(llm_trace):
        _merge_objective_warning(objective, WARN_RECEIPT_ABSENT)
    red = _outcome_receipts.red_check_fact(receipt_rows)
    if red:  # the task row keeps the typed fact its sentence reads; the command stays in the receipt
        _merge_objective_warning(objective, WARN_VERIFICATION_RED)
        objective["verification_red"] = {key: value for key, value in red.items() if key != "check"}
    if (llm_trace.get("child_result_dispositions") or {}).get("undecided"):
        _merge_objective_warning(objective, WARN_CHILDREN_UNDECIDED)


def terminal_outcome_axes(
    *,
    lifecycle: str,
    execution: str,
    reason_code: str,
    review_trigger: str = "runtime_terminal",
) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "lifecycle": {"status": str(lifecycle or "")},
        "execution": {"status": str(execution or ""), "reason_code": str(reason_code or "")},
        "artifacts": {"status": "not_applicable"},
        "objective": {"status": OBJECTIVE_NOT_EVALUATED, "source": "none"},
        "review": {"status": "skipped", "trigger": str(review_trigger or "runtime_terminal")},
    }


def infra_failed_axes(reason_code: str, *, lifecycle: str = "failed", review_trigger: str = "runtime_reconciliation") -> Dict[str, Any]:
    return terminal_outcome_axes(
        lifecycle=lifecycle,
        execution=EXECUTION_INFRA_FAILED,
        reason_code=reason_code,
        review_trigger=review_trigger,
    )


# An undisposed own delegated run is a DEBT beside the cause, never the cause (#1583):
# the row keeps the reason and axes it earned, and the debt is its current
# ``delegated_runs_unreconciled`` list plus the reconciliation envelope, healed from the
# write side. Rows written earlier carry this code as their ``reason_code`` and objective
# warning; readers keep those bytes and look beneath them (``recorded_cause``).
WARN_DELEGATED_CUSTODY_UNRECONCILED = "delegated_custody_unreconciled"


def recorded_cause(result: Any) -> str:
    """A terminal row's own cause: its ``reason_code``, or beneath an older custody
    stamp the typed ``outcome_axes.execution.reason_code`` (``""`` when that is missing
    too: the cause is unrecorded, never guessed from prose)."""
    record = result if isinstance(result, dict) else {}
    reason = str(record.get("reason_code") or "")
    if reason != WARN_DELEGATED_CUSTODY_UNRECONCILED:
        return reason
    axes = record.get("outcome_axes") if isinstance(record.get("outcome_axes"), dict) else {}
    execution = axes.get("execution") if isinstance(axes.get("execution"), dict) else {}
    cause = str(execution.get("reason_code") or "")
    return "" if cause == WARN_DELEGATED_CUSTODY_UNRECONCILED else cause  # a read-back stamp is no cause


def current_custody_debt(*records: Any) -> Optional[list]:
    """The first ``delegated_runs_unreconciled`` list a record carries (a row before its
    event); ``None`` when none does: absence is not proof of reconciliation."""
    return next((record["delegated_runs_unreconciled"] for record in records if isinstance(record, dict)
                 and isinstance(record.get("delegated_runs_unreconciled"), list)), None)


def objective_warned(objective: Any, debt: Optional[list]) -> bool:
    """The headline's objective warning: a nonempty current debt list warns, and an older row's custody warning
    stops counting once that list is known empty; every other warning, and one beside an absent list, keep the stored
    word; a detail-only fact (``DETAIL_ONLY_WARNINGS``) asks nothing of the owner (9 Nov 2026). Twin:
    log_events.js ``objectiveWarned``."""
    objective = objective if isinstance(objective, dict) else {}
    if debt:
        return True
    warnings = objective.get("warnings") if isinstance(objective.get("warnings"), list) else []
    return any(code and code not in DETAIL_ONLY_WARNINGS
               and not (debt is not None and code == WARN_DELEGATED_CUSTODY_UNRECONCILED)
               for code in [objective.get("warning"), *warnings])

# Tools/roots whose successful use means the turn produced reviewable work.
_EFFECT_COMMIT_TOOLS = frozenset({"commit_reviewed", "vcs_commit_reviewed"})
# Exclusion model: only pure scratch is exempt; every other root is a real surface.
_SCRATCH_ROOTS = frozenset({"task_drive"})
_EFFECT_CODING_TOOLS = frozenset()
# Parent integration of a child's patch or nanny apply of a delegated diff stages a repo mutation.
_EFFECT_INTEGRATION_TOOLS = frozenset({"integrate_subagent_patch", "integrate_delegated_patch"})


def write_logical_root(args: Any, meta: Any) -> str:
    """Logical root a native write acted through: its typed receipt, else its call arg."""
    return str((meta.get("logical_root") if isinstance(meta, dict) else "")
               or (args.get("root") if isinstance(args, dict) else "") or "active_workspace")


def reviewable_effect_projection(llm_trace: Dict[str, Any], *, observed_only: bool = False) -> List[Dict[str, Any]]:
    """Return P3's structured effect signal for review and delivery binding.

    Reviewable effects are a successful repo commit; a successful write_file/
    edit_text/apply_patch/edit_batch to any non-scratch root; a successful
    tool that registered a canonical artifact; or typed file effects from an editor or integration even on error.
    Failed capture does not erase the write, nor does that write make the call successful. Pure scratch (root=task_drive)
    writes, ``completed_no_effect`` (e.g. same-byte writes), and custody decisions
    without a transfer (``target_files_changed=False``) do not count as file effects.
    Cognitive-memory tools are not file writers; light-mode generic cognitive writes
    are redirected. This signal uses runtime facts, never prose.
    ``observed_only`` keeps calls whose outcome the host recorded (the loop always
    stores a boolean ``is_error``; producer facts outrank legacy artifact metadata):
    arguments without a recorded result are an intention, not production.
    """
    effects: List[Dict[str, Any]] = []
    for index, call in enumerate(llm_trace.get("tool_calls") or []):
        if not isinstance(call, dict):
            continue
        meta = call.get("tool_result_meta") if isinstance(call.get("tool_result_meta"), dict) else {}
        artifact = meta.get("artifact_registered") is True or (
            not {"artifact_registered", "target_files_changed"}.intersection(meta) and call.get("artifact_registered") is True)
        if observed_only and not (artifact or isinstance(call.get("is_error"), bool)):
            continue
        succeeded = not call.get("is_error") and str(call.get("status") or "ok") in _OK_TOOL_STATUSES
        tool = str(call.get("tool") or "")
        integration = tool in _EFFECT_INTEGRATION_TOOLS and meta.get("target_files_changed") is not False
        partial = tool in _ROOT_WRITE_TOOLS and bool(meta.get("changed_paths") or meta.get("changed_paths_omitted"))
        transferred = integration and meta.get("target_files_changed") is True
        if not (succeeded or artifact or partial or transferred) or (meta.get("operation_outcome") == "completed_no_effect" and not artifact):
            continue  # the producer proved this call changed nothing (a same-byte write): an outcome, no effect
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        is_effect = transferred or succeeded and (tool in _EFFECT_COMMIT_TOOLS or tool in _EFFECT_CODING_TOOLS or integration)
        if (succeeded or partial) and tool in _ROOT_WRITE_TOOLS and write_logical_root(args, meta) not in _SCRATCH_ROOTS:
            is_effect = True
        if is_effect or artifact:
            effects.append({
                "index": index,
                "tool": tool,
                "args": args,
                "status": str(call.get("status") or "ok"),
                "result": call.get("result"),
                "artifact_registered": artifact,
                **({"captured_as_found": True} if artifact and meta.get("captured_as_found") is True else {}),
            })
    return effects


def turn_has_reviewable_effects(llm_trace: Dict[str, Any], *, observed_only: bool = False) -> bool:
    """True when the shared structured projection contains a real effect."""
    return bool(reviewable_effect_projection(llm_trace, observed_only=observed_only))


def _extract_outcome_tiers(runs: List[Dict[str, Any]]) -> List[str]:
    """Collect per-actor outcome_tier classifications from review runs.

    On a quorum PASS run, only the actors that CONTRIBUTED the PASS lend their
    tier — a single dissenting/degraded slot's pessimistic tier must not poison a
    clean quorum through the objective axis (the same non-surrender rule the
    aggregate-signal quorum already follows). FAIL/DEGRADED runs stay conservative
    and count every parsed tier.
    """
    tiers: List[str] = []
    for run in runs:
        run_pass = str(run.get("aggregate_signal") or "").upper() == "PASS"
        for actor in run.get("actors") or []:
            if not isinstance(actor, dict):
                continue
            parsed = actor.get("parsed")
            if not isinstance(parsed, dict):
                continue
            if run_pass:
                # Prefer the substrate-recorded signal; fall back to the parsed
                # verdict/status so historical runs (pre-`signal` field) still
                # filter correctly.
                sig = str(actor.get("signal") or parsed.get("verdict") or parsed.get("status") or "").upper()
                if sig != "PASS":
                    continue
            tier = str(parsed.get("outcome_tier") or "").strip().lower()
            if tier in _OUTCOME_TIERS:
                tiers.append(tier)
    return tiers


def _aggregate_outcome_tier(tiers: List[str]) -> str:
    """Worst-tier-wins aggregation: blocked > best_effort > solved."""
    for tier in (OUTCOME_TIER_BLOCKED, OUTCOME_TIER_BEST_EFFORT):
        if tier in tiers:
            return tier
    return OUTCOME_TIER_SOLVED if tiers else ""


from ouroboros.review_projection import AWAITING_PROJECTION  # noqa: E402 - the one word for an answer that has not arrived
from ouroboros.review_projection import acceptance_decision_projection as _acceptance_decision_projection  # noqa: E402,F401


def _trace_mapping(llm_trace: Dict[str, Any], key: str) -> Dict[str, Any]:
    value = llm_trace.get(key)
    return value if isinstance(value, dict) else {}


def _review_axis(llm_trace: Dict[str, Any]) -> Dict[str, Any]:
    review_decision = _trace_mapping(llm_trace, "review_decision")
    acceptance_decision = _trace_mapping(llm_trace, "acceptance_decision")
    # The reconciliation helper retains stale failures conservatively while
    # preventing a superseded PASS from accepting an unbound candidate.
    selection = _outcome_receipts.select_current_review_runs(
        llm_trace.get("review_runs"),
        delivery_candidate=_trace_mapping(llm_trace, "delivery_candidate"),
    )
    runs = selection.current_runs
    if not runs:
        axis = {
            "status": "degraded" if selection.superseded_only_acceptance_gap else "skipped",
            "eligibility": str(review_decision.get("eligibility") or "not_eligible"),
            **({"mode": review_decision["mode"]} if review_decision.get("mode") else {}),
            "trigger": str(review_decision.get("trigger") or "not_evaluated"),
            "run_count": 0, **({"reason": str(review_decision["reason"])} if review_decision.get("reason") else {}),
        }
        if selection.superseded_only_acceptance_gap:
            axis["superseded_run_count"] = len(selection.all_runs)
            axis["superseded_aggregate_signals"] = selection.superseded_aggregate_signals
        if acceptance_decision:
            axis["acceptance_decision"] = _acceptance_decision_projection(acceptance_decision, str(review_decision.get("binding_hash") or ""))
        if obligations := [o for o in (llm_trace.get("acceptance_obligations") or []) if isinstance(o, dict)]:
            axis["acceptance_obligations"] = obligations[:20]
        return axis
    signals = [str(run.get("aggregate_signal") or "").upper() for run in runs]
    if "FAIL" in signals:
        status = "fail"
    elif all(run.get("pending_finish") for run in runs) and "PASS" not in signals:  # finished before any verdict
        status = AWAITING_PROJECTION
    elif "DEGRADED" in signals or any(bool(run.get("degraded")) for run in runs):
        # A panel that was only awaited holds no verdict yet: a gap, not a degraded review.
        status = AWAITING_PROJECTION if _outcome_receipts.review_runs_only_awaited(runs) else "degraded"
    elif "PASS" in signals:
        status = "pass"
    else:
        status = "degraded"
    axis = {
        "status": status,
        "eligibility": str(review_decision.get("eligibility") or "eligible"),
        **({"mode": review_decision["mode"]} if review_decision.get("mode") else {}),
        "trigger": str(review_decision.get("trigger") or "review_run"),
        "run_count": len(runs),
        "aggregate_signals": signals,
    }
    if all(run.get("surface") == "result" for run in runs):
        axis["source"] = "result_review"  # review_change(subject="result") bound to the delivered answer
        # The author's own acceptance counts only on a current run and for the exact subject it accepted: a
        # superseded run kept for its critique never carries its acceptance to another answer (owner, 8 Nov 2026).
        accepted = [run for run in runs if run.get("informed_finish") and not run.get("superseded_by_revision") and (
            not isinstance(run["informed_finish"], dict) or run["informed_finish"].get("subject_sha") == run.get("binding_hash"))]
        if accepted and (status != "pass" or any(run.get("earlier_revision") for run in accepted)):
            axis["author_finish"] = ("author_finish_pending" if status == AWAITING_PROJECTION else
                                     "previous_revision_accepted" if status == "pass" else "author_finish")
            axis["author_finish_over"] = _outcome_receipts.author_finish_over(accepted[0])
        late = next((run for run in accepted if run.get("pending_finish") or status == AWAITING_PROJECTION), None)
        if late is not None and status in {"pass", AWAITING_PROJECTION}:  # awaited, or running beside a received PASS:
            axis["pending_review"] = {"record_id": str(late.get("record_id") or ""),  # its late verdict's review
                                      "subject_sha": str(late.get("binding_hash") or "")}  # (``late_review_marks``)
        if any(run.get("enforcement") == "blocking" and run.get("dispatch_refusal") == REASON_REVIEW_CYCLES_EXHAUSTED
               for run in runs):
            axis["blocked_reason"] = REASON_REVIEW_CYCLES_EXHAUSTED  # no review of this result could be bought
        if axis.get("author_finish") or axis.get("blocked_reason"):
            # The task card's cause sentence reads the decision shape (project_dialogue / log_events twins).
            finish = (accepted[0]["informed_finish"] if accepted else None) if axis.get("author_finish") else None
            axis["acceptance_decision"] = {
                "status": ACCEPTANCE_ACCEPTED if axis.get("author_finish") == "previous_revision_accepted"
                else ACCEPTANCE_FINALIZED_UNACCEPTED, "source": "result_review",
                "reason": axis.get("author_finish") or REASON_REVIEW_CYCLES_EXHAUSTED,
                "enforcement": "advisory" if axis.get("author_finish") else "blocking",
                **({"author_disposition": {"action": "finish", "rationale": finish["rationale"]}}
                   if isinstance(finish, dict) and finish.get("rationale") else {})}
    tier = _aggregate_outcome_tier(_extract_outcome_tiers(runs))
    if tier and status != AWAITING_PROJECTION:  # a minority answer is not the panel's tier
        axis["outcome_tier"] = tier
    # Only applied host facts demote a valid non-clean PASS; legacy rows retain their projection.
    impacts = {str(run.get("enforcement_impact") or "") for run in runs
               if run.get("authority") == "host_root"}
    if impacts & {"degrades_completion", "requires_revision"}:
        axis["enforcement_impact"] = "degrades_completion"
    if acceptance_decision:
        axis["acceptance_decision"] = _acceptance_decision_projection(acceptance_decision, str(review_decision.get("binding_hash") or ""))
    _obligations = [o for o in (llm_trace.get("acceptance_obligations") or []) if isinstance(o, dict)]
    if _obligations:
        axis["acceptance_obligations"] = _obligations[:20]
    return axis


def _objective_axis(review: Dict[str, Any]) -> Dict[str, Any]:
    status = str(review.get("status") or "skipped")
    tier = str(review.get("outcome_tier") or "")
    if review.get("source") == "result_review" and review.get("author_finish"):
        # The author's own informed finish, not a grade: the host derives no tier from it.
        reason = review["author_finish"] if isinstance(review["author_finish"], str) else "author_finish"
        return {"status": OBJECTIVE_PASS, "source": "author_acceptance", "review_status": status, "reason": reason}
    if review.get("source") == "result_review" and review.get("blocked_reason"):
        # Blocking enforcement with no review of this result left to buy: never approved, never green.
        return {"status": OBJECTIVE_FAIL, "source": "result_review", "review_status": status,
                "outcome_tier": OUTCOME_TIER_BLOCKED, "reason": str(review["blocked_reason"])}
    decision = review.get("acceptance_decision") if isinstance(review.get("acceptance_decision"), dict) else {}
    _decision_reason = str(decision.get("reason") or "")
    from ouroboros.review_records import validate_author_disposition

    author = validate_author_disposition(decision.get("author_disposition"))
    local_failure = (decision.get("acceptance_incident") or {}).get("status") == "failed"
    if (not local_failure and _decision_reason == "author_finish" and author and author.get("enforcement") == "advisory"
            and author.get("action", "finish") == "finish"):
        # The author's own finish, not a grade: the host derives no tier from it.
        return {"status": OBJECTIVE_PASS, "source": "author_acceptance", "review_status": status, "reason": "author_finish"}
    if (
        str(decision.get("status") or "") == ACCEPTANCE_FINALIZED_UNACCEPTED
        and (_decision_reason in _ACCEPTANCE_BLOCKED_TERMINAL_REASONS
             or (decision.get("enforcement") == "blocking" and _decision_reason in {
                 "review_degraded", "infra_failure", REASON_ACCEPTANCE_PREPARATION_FAILED}))
    ):
        # D27: Required+Blocking acceptance whose shared cap is spent terminalizes
        # BLOCKED, whatever tier the last (failed) review proposed. A-material
        # (2026-08-30) adds the identical-paid-identity refusal on the same key:
        # the deliverable was never accepted and no further round will happen, so
        # the last review's proposed tier must not read as a green objective.
        return {
            "status": OBJECTIVE_FAIL,
            "source": "task_acceptance_review",
            "review_status": status,
            "outcome_tier": OUTCOME_TIER_BLOCKED,
            "reason": _decision_reason,
        }
    if tier:
        # Reviewer tiers are canonical: solved needs a clean PASS; a non-clean
        # PASS is best-effort, DEGRADED stays degraded, and FAIL blocks the claim.
        # Other tiers retain best_effort / blocked_with_evidence directly.
        if tier == OUTCOME_TIER_SOLVED and status == "pass":
            objective = (OBJECTIVE_BEST_EFFORT
                         if review.get("enforcement_impact") == "degrades_completion"
                         else OBJECTIVE_PASS)
        elif tier == OUTCOME_TIER_SOLVED and status == "fail":
            objective = OBJECTIVE_FAIL
        elif tier == OUTCOME_TIER_SOLVED:
            objective = OBJECTIVE_DEGRADED
        elif tier == OUTCOME_TIER_BEST_EFFORT:
            objective = OBJECTIVE_BEST_EFFORT
        else:
            objective = OBJECTIVE_FAIL
        return {
            "status": objective,
            "source": str(review.get("source") or "task_acceptance_review"),
            "review_status": status,
            "outcome_tier": tier,
        }
    if status == "pass":
        objective = OBJECTIVE_PASS
    elif status == "fail":
        objective = OBJECTIVE_FAIL
    elif status == "degraded":
        objective = OBJECTIVE_DEGRADED
    else:
        objective = OBJECTIVE_NOT_EVALUATED
    return {
        "status": objective,
        "source": str(review.get("source") or "task_acceptance_review") if objective != OBJECTIVE_NOT_EVALUATED else "none",
        "review_status": status,
    }


def selected_final_answer(text: str, trace: Dict[str, Any]) -> str:
    """The exact answer protocol selection shared by retention and final consumers. An answer that goes out although newer
    words overtook it (``delivery_candidate`` marks exactly these bytes) answers none of them: its own line is no result."""
    gone = _trace_mapping(trace, "delivery_candidate")
    unread = gone.get("overtaken") is True and gone.get("content_sha256") == sha256(str(text).encode("utf-8")).hexdigest()
    if not unread and any(line.strip().startswith(FINAL_ANSWER_MARKER) for line in str(text or "").splitlines()):
        return extract_final_answer(text)  # an explicit empty selection withdraws the old answer
    grounded_since = len(trace.get("tool_calls") or []) > int(trace.get("best_valid_final_answer_tools") or 0)
    return "" if grounded_since else str(trace.get("best_valid_final_answer") or "")


def extract_final_answer(text: str) -> str:
    """Extract the typed FINAL ANSWER payload from the final message.

    Protocol: the LAST line starting with the exact ``FINAL ANSWER:`` marker
    carries the machine-readable deliverable (separate from reasoning prose).
    Returns "" when the protocol is not used.

    Structural invariant: the snake_case outcome-tier identifiers
    (``best_effort``/``blocked_with_evidence``) are internal ledger vocabulary
    from the reviewers' outcome-tier contract, never a legitimate deliverable — a
    reviewed GAIA run shipped ``FINAL ANSWER: blocked_with_evidence`` verbatim
    after a review downgrade. Such an answer counts as missing so the
    marker nudge / salvage path can recover a real one. ``solved`` is NOT
    rejected: it is an ordinary English word that can be a real answer.
    """
    answer = ""
    for line in str(text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith(FINAL_ANSWER_MARKER):
            answer = stripped[len(FINAL_ANSWER_MARKER):].strip()
    if answer.strip().lower() in (OUTCOME_TIER_BEST_EFFORT, OUTCOME_TIER_BLOCKED):
        return ""
    return answer


def _merge_axis(default: Dict[str, Any], value: Any) -> Dict[str, Any]:
    merged = dict(default)
    if isinstance(value, dict):
        merged.update(value)
    return merged


def _advisory_procedural_refusal(axes: Dict[str, Any], result: Dict[str, Any]) -> bool:
    """A stored task-acceptance FAIL that was only the Advisory host declining a second panel.

    The record's own decision is ``identical_acceptance_refused`` under explicit
    ``advisory`` enforcement over a verdict that was not FAIL (``degraded``), and
    execution is ``ok`` with a nonempty retained answer, not a typed host notice.
    Execution alone proves no answer. Under Advisory that refusal is a
    warning, so ``normalize_outcome_axes`` reads the objective as ``best_effort``
    with the stored status beside it; the review, its verdict and the decision
    stay as recorded. Any other enforcement (missing included), reason, verdict
    or execution keeps the stored fail. Twin: ``log_events.advisoryProceduralRefusal``.
    """
    objective, review, execution = (axes.get(key) if isinstance(axes.get(key), dict) else {}
                                    for key in ("objective", "review", "execution"))
    decision = review.get("acceptance_decision") if isinstance(review.get("acceptance_decision"), dict) else {}
    signals = review.get("aggregate_signals") if isinstance(review.get("aggregate_signals"), list) else []
    answer = result.get("result")
    # Display views omit the body but carry this same existence fact from that row.
    ready = (isinstance(answer, str) and bool(answer)) if "result" in result else result.get("_result_text_present") is True
    return (ready
            and str(result.get("terminal_origin") or "") in {"", "model_final"}
            and execution.get("status") == EXECUTION_OK and objective.get("status") == OBJECTIVE_FAIL
            and objective.get("source") == "task_acceptance_review"
            and objective.get("reason") == decision.get("reason") == REASON_IDENTICAL_ACCEPTANCE_REFUSED
            and decision.get("status") == ACCEPTANCE_FINALIZED_UNACCEPTED and decision.get("enforcement") == "advisory"
            and review.get("status") == OBJECTIVE_DEGRADED and "FAIL" not in {str(s).upper() for s in signals})


def normalize_outcome_axes(result: Dict[str, Any]) -> Dict[str, Any]:
    """Return canonical axes for new and historical task result records (a work's own Safety override fact told)."""

    legacy = str(result.get("result_status") or "").strip().lower()
    reason = str(result.get("reason_code") or "").strip()
    status = str(result.get("status") or "").strip().lower()
    if legacy == RESULT_INFRA_FAILED:
        execution = EXECUTION_INFRA_FAILED
    elif legacy == RESULT_FAILED:
        execution = EXECUTION_FAILED
    elif legacy == RESULT_PARTIAL:
        execution = EXECUTION_DEGRADED
    elif legacy == EXECUTION_BEST_EFFORT:
        execution = EXECUTION_BEST_EFFORT
    elif legacy == RESULT_SUCCEEDED:
        execution = EXECUTION_OK
    elif legacy == EXECUTION_CANCELLED:
        execution = EXECUTION_CANCELLED
        reason = reason or EXECUTION_CANCELLED
    elif legacy == EXECUTION_INTERRUPTED:
        execution = EXECUTION_INTERRUPTED
        reason = reason or EXECUTION_INTERRUPTED
    elif legacy and legacy != RESULT_SUCCEEDED:
        execution = EXECUTION_DEGRADED
        reason = reason or f"unknown_legacy_status:{legacy}"
    else:
        execution = EXECUTION_OK
    if not legacy and status in {EXECUTION_CANCELLED, STATUS_CANCEL_REQUESTED}:
        execution = EXECUTION_CANCELLED
        reason = reason or status or EXECUTION_CANCELLED
    elif not legacy and status == EXECUTION_INTERRUPTED:
        execution = EXECUTION_INTERRUPTED
        reason = reason or EXECUTION_INTERRUPTED
    elif not legacy and status == STATUS_REJECTED_DUPLICATE:
        execution = EXECUTION_OK
        reason = reason or "scheduler_duplicate_rejection"
    elif not legacy and status == "failed":
        execution = EXECUTION_FAILED
        reason = reason or status
    if str(result.get("reason_code") or "").strip() == WARN_DELEGATED_CUSTODY_UNRECONCILED:
        reason = ""  # an older custody stamp names no execution cause (#1583): only a typed one stands
    artifact_bundle = result.get("artifact_bundle") if isinstance(result.get("artifact_bundle"), dict) else {}
    explicit_artifact_status = str(artifact_bundle.get("status") or result.get("artifact_status") or "").strip()
    artifact_status = explicit_artifact_status or "not_applicable"
    default_axes = {
        "schema_version": 1,
        "lifecycle": {"status": str(result.get("status") or "")},
        "execution": {"status": execution, "reason_code": reason},
        "artifacts": {"status": artifact_status},
        "objective": {"status": OBJECTIVE_NOT_EVALUATED, "source": "legacy_normalizer" if legacy else "none"},
        "review": {"status": "skipped", "trigger": "legacy" if legacy else "not_evaluated"},
    }
    if legacy and legacy not in {RESULT_SUCCEEDED, RESULT_FAILED, RESULT_INFRA_FAILED, RESULT_PARTIAL}:
        default_axes["execution"]["legacy_status"] = legacy
    axes = result.get("outcome_axes") if isinstance(result.get("outcome_axes"), dict) else {}
    if not axes:
        return default_axes
    normalized = {
        "schema_version": axes.get("schema_version") or 1,
        "lifecycle": _merge_axis(default_axes["lifecycle"], axes.get("lifecycle")),
        "execution": _merge_axis(default_axes["execution"], axes.get("execution")),
        "artifacts": _merge_axis(default_axes["artifacts"], axes.get("artifacts")),
        "objective": _merge_axis(default_axes["objective"], axes.get("objective")),
        "review": _merge_axis(default_axes["review"], axes.get("review")),
    }
    if result.get("status"):
        normalized["lifecycle"]["status"] = str(result.get("status") or "")
    if explicit_artifact_status:
        normalized["artifacts"]["status"] = explicit_artifact_status
    if _advisory_procedural_refusal(axes, result):
        normalized["objective"] = {**normalized["objective"], "status": OBJECTIVE_BEST_EFFORT,
                                   "ignored_status": OBJECTIVE_FAIL}
    objective = normalized.get("objective") if isinstance(normalized.get("objective"), dict) else {}
    objective_status = str(objective.get("status") or OBJECTIVE_NOT_EVALUATED)
    objective_source = str(objective.get("source") or "none")
    author_current = (objective_source == "author_acceptance"
                      and _objective_axis(normalized["review"]).get("source") == "author_acceptance")
    plan_blocked = (objective_status == OBJECTIVE_FAIL and objective_source in {
        "plan_review_cycles_exhausted", "plan_review_quorum_unreachable", "plan_review_author_stop"}
        and objective.get("reason") in {REASON_REVIEW_CYCLES_EXHAUSTED, REASON_REVIEW_QUORUM_UNREACHABLE, "author_stop"})
    stopped = objective_source == "task_completion" and (normalized["execution"].get("task_completion") or {}).get("action") == "stop"
    # ``task_acceptance_review`` names an objective a recorded task acceptance decided (older records);
    # ``result_review`` one a settled result review of the delivered answer decided.
    reviewed = objective_source in {"task_acceptance_review", "result_review"}
    if objective_status != OBJECTIVE_NOT_EVALUATED and not reviewed and not (author_current or plan_blocked or stopped):
        normalized["objective"] = {
            **objective,
            "status": OBJECTIVE_NOT_EVALUATED,
            "source": "none",
            "ignored_status": objective_status,
            "ignored_source": objective_source,
        }
    for key, value in axes.items():
        if key not in normalized:
            normalized[key] = value
    # Delivery/deferred-work states are no review verdict. Keep the warning when
    # normalization restores their objective to not_evaluated.
    if normalized["objective"].get("status") == OBJECTIVE_NOT_EVALUATED and warns_without_review(
        normalized["execution"].get("unresolved_tool_errors"), normalized["execution"].get("cosmetic_tool_errors"),
    ):
        _merge_objective_warning(normalized["objective"], WARN_RESIDUAL_TOOL_ERRORS_WITHOUT_REVIEW)
    _merge_objective_warning(normalized["objective"], WARN_SAFETY_OVERRIDDEN if result.get(SAFETY_OVERRIDE_FACT) is True else "")
    return normalized


def public_task_result(result: Dict[str, Any], *, include_outcome_axes: bool = True) -> Dict[str, Any]:
    """Project persisted/effective task results onto the public task-result contract."""

    if not isinstance(result, dict):
        return {}
    from ouroboros.artifacts import public_file_field
    public: Any = {}
    stack: List[tuple[Any, Any, Any]] = [(result, None, None)]
    while stack:
        value, parent, key = stack.pop()
        if isinstance(value, dict):
            clone = {
                item_key: item_value
                for item_key, item_value in value.items()
                if item_key not in {"result_status", "compat_result_status"}
                and (parent is not None or item_key not in {"swarm_fanouts", "swarm_fanout_basis", "swarm_fanout_rollup", "mermaid_repairs", "reply_waits"})
                and (parent is None or parent is not public.get("model_waits") or not item_key.startswith("_"))
            }
            if parent is None:
                public = clone
            else:
                parent[key] = clone
            for child_key, child_value in list(clone.items()):
                if isinstance(child_value, (dict, list)):
                    stack.append((public_file_field(child_key, child_value), clone, child_key))
        elif isinstance(value, list):
            clone = list(value)
            parent[key] = clone  # the root was validated as a dictionary
            for child_key, child_value in enumerate(clone):
                if isinstance(child_value, (dict, list)):
                    stack.append((child_value, clone, child_key))
    if isinstance(stop := public.get("current_stop"), dict) and stop:
        from ouroboros.work_stop import stop_for_reader
        public["current_stop"] = stop_for_reader(stop, task={}, reader_id="")
    # ABI-3 publishes no retired cost alias. The same normalizer as write_task_result resolves legacy pairs
    # (deprecated wins) under the current names only, leaving internal evidence blobs in their own schemas.
    from ouroboros.cost_projection import normalize_task_result_cost_planes

    public = normalize_task_result_cost_planes(public)
    if "review_projection" in public:
        from ouroboros.review_projection import saved_review_projection

        public["review_projection"] = saved_review_projection(public["review_projection"])
    from ouroboros.delegate_output import project_task_output_readers

    # A run folder an older receipt printed unnamed is evidence here as well; every ref keeps its stored readers.
    public = project_task_output_readers(public, readers=False)
    from ouroboros.history_retention import retention_summary
    from ouroboros.task_finalization import UNREGISTERED_FINAL_DELIVERY, terminal_host_notice_text

    if retention := retention_summary(result):
        public["history_retention"] = retention
    public.pop(UNREGISTERED_FINAL_DELIVERY, None)
    if notice := terminal_host_notice_text(public):
        public["terminal_host_notice"] = notice
    plan_state = public.get("plan_review_state")
    if isinstance(plan_state, dict) and plan_state.get("schema_version") == 1:
        plan_state["legacy_v1_projection"] = legacy_plan_review_projection(plan_state)
    from ouroboros.chat_uploads import public_quiz_copies

    public_quiz_copies(public)
    if include_outcome_axes:
        public["outcome_axes"] = normalize_outcome_axes(result)
        if isinstance(public.get("artifact_bundle"), dict) and public["artifact_bundle"].get("status"):
            public["artifact_status"] = public["outcome_axes"]["artifacts"]["status"]
    from ouroboros.terminal_projection import INTERNAL_RETRY_FIELDS, provider_completion_fields

    for field in INTERNAL_RETRY_FIELDS:
        public.pop(field, None)
    public.update(provider_completion_fields(public))
    return public


# INFRA-failure host-fallback text prefixes (prefix, failure kind, default reason_code), read only for untyped text.
_INFRA_TEXT_PREFIXES = (
    ("⚠️ Failed to get a response", "provider", REASON_PROVIDER_FAILURE),
    ("⚠️ All models are down", "provider", REASON_PROVIDER_FAILURE),
    ("⚠️ Error during processing:", "runtime", REASON_TASK_EXCEPTION),
    ("❌ Deep self-review unavailable:", "runtime", REASON_DEEP_SELF_REVIEW_UNAVAILABLE),
    ("⚠️ Deep self-review error:", "runtime", REASON_DEEP_SELF_REVIEW_ERROR),
    ("❌ Deep self-review failed:", "runtime", REASON_DEEP_SELF_REVIEW_ERROR),
)


def _apply_actor_first_terminal_projection(
    outcome: Dict[str, Any], usage: Dict[str, Any],
) -> Dict[str, Any]:
    """Overlay the configured actor's unresolved terminal fact on normal outcome truth."""
    actor = usage.get("actor_first_terminal")
    if not isinstance(actor, dict) or not actor:
        return outcome
    actor = dict(actor)
    axes = outcome.get("outcome_axes") if isinstance(outcome.get("outcome_axes"), dict) else {}
    execution = axes.get("execution") if isinstance(axes.get("execution"), dict) else {}
    if actor.get("reason") == "initial_execution_display_only":
        # A first-attempt witness does not move any axis of an established outcome.
        execution["actor_first_terminal"] = actor
        outcome["actor_first_terminal"] = actor
        return outcome
    if str(execution.get("status") or "") == EXECUTION_OK:
        actor_status = str(actor.get("status") or "unknown")
        if actor_status not in {"incomplete", "unknown"}:
            actor_status = "unknown"
        reason = f"configured_actor_{actor_status}"
        failure = {
            "kind": "configured_actor", "status": actor_status,
            "reason_code": reason, **actor,
        }
        execution.update({
            "status": EXECUTION_DEGRADED, "reason_code": reason,
            "failure": failure,
        })
        outcome.update({"finish_reason": reason, "reason_code": reason, "failure": failure})
    execution["actor_first_terminal"] = actor
    objective = axes.get("objective") if isinstance(axes.get("objective"), dict) else {}
    if objective.get("status") != OBJECTIVE_FAIL:
        objective.update({
            "status": OBJECTIVE_DEGRADED,
            "source": "configured_actor_terminal",
            "actor_status": str(actor.get("status") or "unknown"),
        })
    outcome["actor_first_terminal"] = actor
    return outcome


def _loop_usage_snapshot(usage: Dict[str, Any], resource_limit: Dict[str, Any]) -> Dict[str, Any]:
    """The loop-outcome's flat usage snapshot (module-size law extraction).
    ABI-3: the loop's own accounted cost rides the honest name — this
    sub-dict reaches the public task-result payload through ``loop_outcome``
    (stored legacy rows still resolve deprecated-wins at the projection
    boundary)."""
    return {
        "accounted_upper_bound_usd": (
            round(float(usage["cost"]), 6)
            if usage.get("cost") is not None else None
        ),
        "prompt_tokens": None if usage.get("loop_evidence_unavailable") else int(usage.get("prompt_tokens") or 0),
        "completion_tokens": None if usage.get("loop_evidence_unavailable") else int(usage.get("completion_tokens") or 0),
        "total_rounds": None if usage.get("loop_evidence_unavailable") else int(usage.get("rounds") or 0),
        **({"resource_limit": resource_limit} if resource_limit else {}),
    }


def derive_loop_outcome(final_text: str, usage: Dict[str, Any], llm_trace: Dict[str, Any]) -> Dict[str, Any]:
    """Return a typed LoopOutcome-compatible dict."""
    usage_status = str(usage.get("execution_status") or usage.get("result_status") or "").strip()
    usage_reason = str(usage.get("reason_code") or "").strip()
    resource_limit = dict(usage.get("resource_limit") or {}) if isinstance(usage.get("resource_limit"), dict) else {}
    text = str(final_text or "")
    failure: Dict[str, Any] | None = None
    execution_status = EXECUTION_OK
    reason_code = REASON_FINAL_MESSAGE
    tool_error_state = _classify_tool_errors(llm_trace)
    tool_errors = tool_error_state.get("unresolved") or []
    recovered_tool_errors = tool_error_state.get("recovered") or []
    cosmetic_tool_errors = tool_error_state.get("cosmetic") or []
    # A2: read-only access-policy blocks — recorded for forensics, never degrading
    # and (unlike cosmetic) never a residual-warning trigger.
    ignored_tool_errors = tool_error_state.get("ignored") or []
    # v6.57.0: unrecovered POLICY refusals (write/shell/integration `*_blocked`) —
    # telemetry only, never degrading and never a `tool_failure` headline.
    policy_denials = tool_error_state.get("policy_denials") or []
    delivery_candidate = _trace_mapping(llm_trace, "delivery_candidate")
    mutation_attribution = _trace_mapping(llm_trace, "mutation_attribution")
    disposition_projection = _trace_mapping(llm_trace, "child_result_dispositions")
    deferred_child_count = int(disposition_projection.get("deferred_count") or 0)
    degraded_reason = str(delivery_candidate.get("degraded_reason") or "")
    deferred_child_suffix = bool(deferred_child_count and degraded_reason == "host_child_status_suffix")
    # A provider-killed task can fail execution while the known deferral still limits the objective.
    forced_best_effort_with_deferred_child = deferred_child_count and (
        degraded_reason in BEST_EFFORT_REASON_CODES or degraded_reason == "provider_unavailable")
    verification_failures: List[Dict[str, Any]] = []
    for event in llm_trace.get("verification_events") or []:
        if not isinstance(event, dict):
            continue
        for service in event.get("services") or []:
            if not isinstance(service, dict):
                continue
            artifact_text = str(service.get("artifact_outputs") or "")
            if bool(service.get("artifact_output_failed")) or artifact_text.startswith("⚠️ ARTIFACT_OUTPUT_ERROR"):
                verification_failures.append({
                    "kind": str(event.get("kind") or "runtime_event"),
                    "service": service.get("name"),
                    "status": "artifact_output_error",
                    "reason": artifact_text[:500],
                })
    if usage_status == RESULT_INFRA_FAILED:
        execution_status = EXECUTION_INFRA_FAILED
        reason_code = usage_reason or REASON_PROVIDER_FAILURE
        # An internal lifecycle error is a RUNTIME failure — the same kind the
        # host-fallback prefix table below already assigns to this exact
        # terminal text; calling it a provider failure made the two paths of
        # this one function contradict each other.
        failure = {"kind": "runtime" if reason_code in {
            REASON_TASK_EXCEPTION, "context_overflow", "context_capacity", "required_reference_unavailable",
            REASON_DEEP_SELF_REVIEW_UNAVAILABLE, REASON_DEEP_SELF_REVIEW_ERROR,
        } else "provider", "reason_code": reason_code}
        # Forecasts use context_overflow; actual/legacy provider failures keep llm_api_error.
        # A waited-out outage or unknown outcome keeps its own terminal cause.
        if reason_code in {"llm_api_error", "context_overflow"} and str(usage.get("_last_llm_error_kind") or "") == "context_overflow":
            failure["error_kind"] = "context_overflow"
    elif (
        usage_status == RESULT_FAILED
        and usage_reason in BEST_EFFORT_REASON_CODES
        and bool(usage.get("_best_effort_extracted"))
        and (text.strip() or usage.get("wake_silent") is True)
    ):
        # Forced finalization (deadline grace / budget / round limit) that
        # actually EXTRACTED a model answer: honest best-effort, not failure.
        # Deterministic structural gate: forced reason code + the loop's typed
        # "model answer extracted" fact + non-empty text or the author's typed
        # silent selection (its words may be none). A model may begin
        # its answer with a warning or cross; typography is not provenance. Host
        # fallback strings (e.g. budget rejection notices) never set the
        # extraction fact and stay failed — no text-shape whitewashing.
        execution_status = EXECUTION_BEST_EFFORT
        reason_code = usage_reason
        failure = None
    elif usage_status == RESULT_FAILED:
        execution_status = EXECUTION_FAILED
        reason_code = usage_reason or REASON_EMPTY_FINAL_TEXT
        failure = {"kind": "agent", "reason_code": reason_code}
    elif usage_status == EXECUTION_CANCELLED:
        execution_status = EXECUTION_CANCELLED
        reason_code = usage_reason or EXECUTION_CANCELLED
        failure = None
    elif (
        (usage_status == EXECUTION_DEGRADED and usage_reason == REASON_AUTHORING_HANDOVER_INCOMPLETE)
        or bool(llm_trace.get("authoring_handover_incomplete"))
    ):
        execution_status = EXECUTION_DEGRADED
        reason_code = usage_reason or REASON_AUTHORING_HANDOVER_INCOMPLETE
        failure = {"kind": "authoring_handover", "reason_code": reason_code}
    elif not text.strip() and usage.get("presence_completion_outcome") not in {"silent", "tool_delivered"} \
            and not usage.get("wake_silent"):
        # A typed wake-silent finish is intentional, unlike an ordinary empty final.
        execution_status = EXECUTION_FAILED
        reason_code = REASON_EMPTY_FINAL_TEXT
        failure = {"kind": "agent", "reason_code": reason_code}
    elif not usage_status and usage.get("terminal_origin") != "model_final" and (_infra := next(
        (row for row in _INFRA_TEXT_PREFIXES if text.lstrip().startswith(row[0])), None,
    )) is not None:  # a producer that typed its status, or the model's own final answer, is never read from its words
        execution_status = EXECUTION_INFRA_FAILED
        reason_code = usage_reason or _infra[2]
        failure = {"kind": _infra[1], "reason_code": reason_code}
    elif delivery_candidate.get("degraded") and not deferred_child_suffix:
        execution_status = EXECUTION_DEGRADED
        reason_code = usage_reason or degraded_reason or REASON_DELIVERY_CONTROL_DEGRADED
        failure = {"kind": "finalization_control", "reason_code": reason_code}
    elif deferred_child_count:
        execution_status = EXECUTION_DEGRADED
        reason_code = usage_reason or REASON_CHILD_RESULTS_DEFERRED
        failure = {
            "kind": "child_result_disposition",
            "reason_code": reason_code,
            "deferred_count": deferred_child_count,
        }
    elif verification_failures:
        execution_status = EXECUTION_DEGRADED
        reason_code = usage_reason or REASON_TOOL_FAILURE
        failure = {
            "kind": "verification",
            "reason_code": reason_code,
            "verification_failures": verification_failures[:20],
        }
    review = _review_axis(llm_trace)
    if usage_reason in ACCEPTANCE_BYPASS_REASON_BY_RAIL:  # a rail ended the task before its delivery's review step
        review.update(trigger="forced_rail", rail=usage_reason)
    _merge_objective_warning(objective := _objective_axis(review), _outcome_receipts.required_not_sent(review))
    if disposition_projection.get("unavailable"):
        _merge_objective_warning(objective, "child_dispositions_unavailable")
    # The planning gate holds or releases the final answer; it names no objective of its
    # own (plans have no cycle cap, no quorum and no author stop: the stop path is the
    # task's). Its open objections and pending asks ride ``execution.plan_review`` below.
    plan_gate = _trace_mapping(llm_trace, "plan_gate") or _trace_mapping(llm_trace, "force_plan_decision")
    if deferred_child_count and objective.get("status") != OBJECTIVE_FAIL:
        objective.update({
            "status": OBJECTIVE_BEST_EFFORT,
            "source": "child_result_disposition",
            "deferred_count": deferred_child_count,
        })
    # A forced rail already owns the execution reason; its generic candidate
    # degradation must not erase the more specific deferred-child objective.
    # Invalid finalization controls remain degraded through the branch below.
    if (
        delivery_candidate.get("degraded")
        and not deferred_child_suffix
        and not forced_best_effort_with_deferred_child
        and objective.get("status") != OBJECTIVE_FAIL
        # Delivery warning and a verdict under _objective_axis's default reviewed
        # source are independent facts. _objective_axis already selected the bound,
        # non-superseded review; preserve that assessment without clearing delivery degradation.
        and objective.get("source") not in {"task_acceptance_review", "result_review"}
    ):
        objective.update({
            "status": OBJECTIVE_DEGRADED,
            "source": "delivery_finalization_control",
        })
    # Mutation attribution is evidence for the reviewing panels (attached to the
    # failure-evidence projection below), deliberately never a structural veto.
    # Unjudged objectives retain a structural tool-error warning, never an inferred
    # failure or an automatic review. Any recorded critic already judged its subject.
    if warns_without_review(cosmetic_tool_errors, tool_errors) and objective.get("status") == OBJECTIVE_NOT_EVALUATED:
        _merge_objective_warning(objective, WARN_RESIDUAL_TOOL_ERRORS_WITHOUT_REVIEW)
    if safety_overridden(llm_trace):  # whatever any review judged: the mind ran a call over a DANGEROUS reading
        _merge_objective_warning(objective, WARN_SAFETY_OVERRIDDEN)
    final_answer_payload = selected_final_answer(text, llm_trace)
    headline_reason = reason_code
    headline_failure = failure
    if (
        final_answer_payload
        and execution_status == EXECUTION_DEGRADED
        and reason_code == REASON_TOOL_FAILURE
        and text.strip()
        and not text.lstrip().startswith(("⚠️", "❌"))
    ):
        # Keep execution-health honest in outcome_axes.execution, but do not
        # headline a completed answer-bearing task as a top-level tool failure.
        headline_reason = REASON_FINAL_MESSAGE
        headline_failure = None
    completion = _trace_mapping(llm_trace, "task_completion")
    if completion.get("action") == "stop" and objective.get("reason") not in {"author_stop", REASON_REVIEW_CYCLES_EXHAUSTED}:
        objective.update(status=OBJECTIVE_FAIL, source="task_completion", reason="author_stop")
    outcome_axes = {
        "schema_version": 1,
        "lifecycle": {"status": "cancelled" if execution_status == EXECUTION_CANCELLED else "completed"},
        "execution": {
            "status": execution_status,
            **({"task_completion": completion} if completion else {}),
            "reason_code": reason_code,
            "failure": failure,
            **({"resource_limit": resource_limit} if resource_limit else {}),
            # The durable fact of a clean finish over a plan review only awaited (an unreadable record stays unknown).
            **({"plan_review": AWAITING_PROJECTION} if execution_status == EXECUTION_OK and plan_gate.get("review_only_awaited") is True and not plan_gate.get("unreadable") else ({"plan_review": plan_gate["plan_review_class"]} if plan_gate.get("plan_review_class") else {})),
            "recoveries": recovered_tool_errors[:20],
            "cosmetic_tool_errors": cosmetic_tool_errors[:20],
            "ignored_tool_errors": ignored_tool_errors[:20],
            "policy_denials": policy_denials[:20],
            "unresolved_tool_errors": tool_errors[:20],
            **({"mutation_attribution": mutation_attribution} if mutation_attribution else {}),
        },
        "artifacts": {"status": "not_applicable"},
        "objective": objective,
        "review": review,
    }
    outcome = {
        "schema_version": 3,
        "outcome_axes": outcome_axes,
        "review_eligibility": str(review.get("eligibility") or "not_eligible"),
        "review_trigger": str(review.get("trigger") or "not_evaluated"),
        "finish_reason": headline_reason,
        "reason_code": headline_reason,
        "final_text": text,
        # Answer precedence: the final text's explicit FINAL ANSWER marker > the latched
        # answer from an earlier round. The latch recovers a produced answer whenever the
        # final text LACKS a marker (whether empty OR marker-less prose — both lose the
        # structured deliverable a downstream extractor needs) AND no NEW tool work
        # happened since it was stamped. The tool-count guard is the key invariant: with
        # no new grounding, a later marker-less round is the model second-guessing its OWN
        # answer under review PRESSURE, which BIBLE Q7 says review must not let DOWNGRADE a
        # produced answer; new grounding (a higher tool count) instead invalidates the latch.
        "final_answer": final_answer_payload,
        # v6.60.0: keyed on the TYPED final_answer payload (extracted OR latch-recovered),
        # not a re-scan of the final text — a task whose earlier-round answer was latched
        # is not "missing" one; marker-free tasks (no answer_protocol) simply read True,
        # which downstream consumers must interpret via the contract, not as a failure.
        "final_answer_missing_sentinel": not final_answer_payload,
        "failure": headline_failure, "degraded": bool(delivery_candidate.get("degraded")), "degraded_reason": degraded_reason,
        "recoveries": recovered_tool_errors[:20],
        "usage": _loop_usage_snapshot(usage, resource_limit),
        "trace_refs": collect_trace_refs(usage, llm_trace),
    }
    return _apply_actor_first_terminal_projection(outcome, usage)


def collect_trace_refs(usage: Dict[str, Any], llm_trace: Dict[str, Any]) -> Dict[str, Any]:
    # Keep received responses, including incomplete ones with unavailable capture.
    # Sparse pre-response failures stay in usage/history and raw error events.
    # A forced rail's verdict and its reply's completion request are the trace's only record of why an answer
    # was not adopted; the trace itself is not stored, so they ride here (``loop_forced_finalization``).
    refs: Dict[str, Any] = {}
    execution_id = str(usage.get("execution_id") or "").strip()
    if execution_id:
        refs["execution_id"] = execution_id
    for key in ("timeout_repeat", "output_recovery", "forced_finalization", "forced_completion_request"):
        if isinstance(llm_trace.get(key), dict):
            refs[key] = copy.deepcopy(llm_trace[key])
    if unavailable := _trace_mapping(llm_trace, "child_result_dispositions").get("unavailable"):
        refs["child_result_dispositions"] = {"unavailable": copy.deepcopy(unavailable)}
    llm_refs = [
        {key: item.get(key) for key in (
            "llm_call_id", "execution_id", "round_id", "round", "request_ref",
            "response_ref", "model", "resolved_model", "provider",
            "reported_model", "use_local", "usable_solve_response", "manifest_ref",
        )}
        for item in usage.get("llm_call_refs") or []
        if isinstance(item, dict) and (not item.get("failure_code") or "response_ref" in item or "manifest_ref" in item)
    ]
    if llm_refs:
        refs["llm_call_refs"] = llm_refs
    tool_refs = []
    for item in llm_trace.get("tool_calls") or []:
        if isinstance(item, dict) and item.get("trace_ref"):
            trace = item.get("trace_ref") if isinstance(item.get("trace_ref"), dict) else {}
            for ref in (trace, *trace.get('script_refs', ())):
                tool_refs.append({key: ref.get(key) for key in (
                    "call_id", "manifest_ref", "redacted_projection_ref", "redaction")})
    if tool_refs:
        refs["tool_call_refs"] = tool_refs
    return refs


def artifact_bundle_from_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Return v2 ArtifactBundle while preserving old artifact fields."""
    existing_bundle = result.get("artifact_bundle") if isinstance(result.get("artifact_bundle"), dict) else {}
    artifacts = list(result.get("artifacts") or []) if isinstance(result.get("artifacts"), list) else []
    bundle_status = str(existing_bundle.get("status") or "").strip()
    old_status = str(result.get("artifact_status") or "").strip()
    axes = result.get("outcome_axes") if isinstance(result.get("outcome_axes"), dict) else {}
    artifact_axis = axes.get("artifacts") if isinstance(axes.get("artifacts"), dict) else {}
    axis_status = str(artifact_axis.get("status") or "").strip()
    explicit_status = bundle_status or old_status
    accepted_statuses = {
        ARTIFACT_STATUS_PENDING,
        ARTIFACT_STATUS_FINALIZING,
        ARTIFACT_STATUS_READY,
        ARTIFACT_STATUS_FAILED,
        "ready_with_changes",
        "ready_no_changes",
        "missing",
        "not_applicable",
    }
    status = explicit_status if explicit_status in accepted_statuses else (
        axis_status or (ARTIFACT_STATUS_READY if artifacts else "not_applicable")
    )
    records: List[Dict[str, Any]] = []
    for item in artifacts:
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "")
        explicit_status = str(item.get("status") or "").strip()
        if isinstance(item.get("released"), dict):
            artifact_status = "released"  # the owner released it in Storage (``payload_release``): neither ready nor missing
        elif item.get("release_pending"):
            artifact_status = "release_pending"
        elif item.get("release_unavailable"):
            artifact_status = "unavailable"
        elif item.get("copy_status") == "failed":
            artifact_status = "missing"
        elif explicit_status:
            artifact_status = explicit_status
        elif path and pathlib.Path(path).exists():
            artifact_status = ARTIFACT_STATUS_READY
        elif path:
            artifact_status = "missing"
        elif status in {ARTIFACT_STATUS_PENDING, ARTIFACT_STATUS_FINALIZING}:
            artifact_status = status
        else:
            artifact_status = ARTIFACT_STATUS_READY
        record = {
            "kind": str(item.get("kind") or ""),
            "name": str(item.get("name") or pathlib.Path(path).name),
            "path": path,
            "size": int(item.get("size") or 0),
            "sha256": str(item.get("sha256") or ""),
            "status": artifact_status,
            "errors": (list(item.get("errors") or []) if isinstance(item.get("errors"), list) else [])
                      + ([str(item["copy_error"])] if item.get("copy_error") else []),
        }
        records.append(record | ({"relpath": str(item["relpath"])} if item.get("relpath") else {})
                       | ({"released": item["released"]} if isinstance(item.get("released"), dict) else {}))
    current_records = [item for item in records if item["kind"] != "workspace_capture_history"]
    before_release = {(item.get("released") or {}).get("status_before") or item["status"] for item in current_records}
    if old_status == ARTIFACT_STATUS_FAILED or ARTIFACT_STATUS_FAILED in before_release:
        status = ARTIFACT_STATUS_FAILED
    elif status != ARTIFACT_STATUS_FAILED and "missing" in before_release:
        status = "missing"
    errors = []
    if result.get("artifact_error"):
        errors.append(str(result.get("artifact_error")))
    return {
        "schema_version": 1,
        "status": status,
        "artifacts": records,
        "errors": errors,
    }


def refresh_verification_ledger_artifacts(
    ledger: Dict[str, Any] | None,
    artifact_bundle: Dict[str, Any],
) -> Dict[str, Any] | None:
    """Return ``ledger`` with artifact status synchronized after finalization."""
    if not isinstance(ledger, dict):
        return ledger
    # A stub has no entries: rebuilding from it would mint a clean "0 failures" summary.
    if ledger.get("omitted_to_artifact"):
        return ledger
    entries = [
        item for item in (ledger.get("entries") or [])
        if not (isinstance(item, dict) and item.get("kind") == "artifact_bundle")
    ]
    artifact_status = str((artifact_bundle or {}).get("status") or "")
    if artifact_status in {ARTIFACT_STATUS_FAILED, ARTIFACT_STATUS_PENDING, ARTIFACT_STATUS_FINALIZING, "missing"}:
        entries.append({
            "kind": "artifact_bundle",
            "status": artifact_status,
            "errors": (artifact_bundle or {}).get("errors") or [],
        })
    updated = dict(ledger)
    updated["entries"] = entries
    axes = normalize_outcome_axes({"outcome_axes": updated.get("outcome_axes") if isinstance(updated.get("outcome_axes"), dict) else {}})
    if artifact_status:
        artifact_axis = dict(axes.get("artifacts") or {})
        artifact_axis["status"] = artifact_status
        axes["artifacts"] = artifact_axis
    updated["outcome_axes"] = axes
    updated["summary"] = _ledger_summary(entries)
    return updated


def _ledger_summary(entries: List[Any]) -> Dict[str, Any]:
    """Count every entry; host refusals and a control's interruptions are observations, including after refresh."""
    from ouroboros.tool_call_log import is_plain_step_refusal

    return {
        "entry_count": len(entries),
        "has_failures": any(
            str(item.get("status") or "").lower() not in _LEDGER_NON_FAILURE_STATUSES
            and not (str(item.get("kind") or "") == "task_contract" and str(item.get("status") or "").lower() in {"draft", "recorded"})
            and not (item.get("kind") == "tool_call" and (
                item.get("status") == HOST_INTERRUPTED or is_plain_step_refusal(item)))
            for item in entries
            if isinstance(item, dict)
        ),
    }


def build_verification_ledger(
    *,
    task: Dict[str, Any],
    loop_outcome: Dict[str, Any],
    llm_trace: Dict[str, Any],
    artifact_bundle: Dict[str, Any],
    review_evidence: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Build a task-scoped verification ledger from authoritative runtime facts."""
    entries: List[Dict[str, Any]] = []
    axes = loop_outcome.get("outcome_axes") if isinstance(loop_outcome.get("outcome_axes"), dict) else {}
    execution_axis = axes.get("execution") if isinstance(axes.get("execution"), dict) else {}
    if str(execution_axis.get("status") or "") not in {"", EXECUTION_OK}:
        entries.append({
            "kind": "loop_outcome",
            "status": execution_axis.get("status"),
            "reason_code": loop_outcome.get("reason_code"),
        })
    objective_axis = axes.get("objective") if isinstance(axes.get("objective"), dict) else {}
    entries.append({
        "kind": "objective_outcome",
        "status": objective_axis.get("status") or OBJECTIVE_NOT_EVALUATED,
        "source": objective_axis.get("source") or "none",
    })
    if isinstance(task.get("task_contract"), dict):
        contract = task.get("task_contract") or {}
        entries.append({
            "kind": "task_contract",
            "status": "recorded",
            "contract_status": str(contract.get("status") or "draft"),
            "objective": str(contract.get("objective") or ""),
            "expected_output": str(contract.get("expected_output") or ""),
        })
    from ouroboros.tool_call_log import has_refused_step

    for idx, call in enumerate(llm_trace.get("tool_calls") or [], start=1):
        if not isinstance(call, dict):
            continue
        if call.get('tool') == 'run_script' and (counts := call.get('script_tools')):
            # Keep failures caught by the program distinct from a failed command or check.
            failed = any(counts.get(k) for k in ('errors', 'client_errors', 'delivery_errors', 'channel_error', 'audit_gaps'))
            entries.append(dict(kind='script_reads', index=idx, status='error' if failed else 'observed', counts=counts))
        status = str(call.get("status") or ("error" if call.get("is_error") else "ok"))
        if call.get("is_error") or status not in {"ok", ""}:
            # A2: retain a read-only block but don't count it as failure, as on the execution axis.
            ignored = _is_ignored_readonly_block(str(call.get("tool") or ""), status)
            entry = {
                "kind": "tool_call",
                "index": idx,
                "tool": call.get("tool"),
                "status": "ignored" if ignored else status,
                "exit_code": call.get("exit_code"),
                "signal": call.get("signal"),
                "trace_ref": call.get("trace_ref"),
            }
            if ignored:
                entry["blocked_status"] = status
            entry.update({key: call[key] for key in ("control_reason", "invocation_not_started") if key in call})
            if has_refused_step(call):
                # Keep only the host's control facts, in their recorded shape for the same reader on refresh.
                meta = call["tool_result_meta"]
                entry["tool_result_meta"] = {k: meta[k] for k in ("refused_step", "control_reason") if k in meta}
            entries.append(entry)
    for recovery in execution_axis.get("recoveries") or []:
        if isinstance(recovery, dict):
            entries.append({
                "kind": "tool_recovery",
                "status": "ok",
                "tool": recovery.get("tool"),
                "recovered_status": recovery.get("status"),
                "recovered_by_call_index": recovery.get("recovered_by_call_index"),
            })
    for event in llm_trace.get("verification_events") or []:
        if isinstance(event, dict):
            entries.append({"kind": "runtime_event", **event})
    # FR3: _store_task_result injects host receipts. Only fields in the fixed projection survive.
    for receipt in llm_trace.get("verification_receipts") or []:
        if isinstance(receipt, dict):
            entries.append(_outcome_receipts.verification_receipt_ledger_row(receipt))
    # Agent-invoked child/self review remains in the raw trace for forensics but
    # is advisory evidence, never an objective or verification authority.
    _review_selection = _outcome_receipts.select_current_review_runs(
        llm_trace.get("review_runs"),
        delivery_candidate=_trace_mapping(llm_trace, "delivery_candidate"),
    )
    for run in _review_selection.all_runs:
        # Selection keeps sole stale failures fail-closed while old PASS is audit-only.
        status, superseded = _outcome_receipts.review_run_ledger_status(run, _review_selection)
        entries.append({
            "kind": "task_acceptance_review",
            "status": status,
            "aggregate_signal": run.get("aggregate_signal"),
            "degraded": run.get("degraded"),
            "superseded": superseded,
            "finding_count": len(run.get("parsed_findings") or []),
        })
    artifact_status = str(artifact_bundle.get("status") or "")
    if artifact_status in {ARTIFACT_STATUS_FAILED, ARTIFACT_STATUS_PENDING, ARTIFACT_STATUS_FINALIZING, "missing"}:
        entries.append({
            "kind": "artifact_bundle",
            "status": artifact_status,
            "errors": artifact_bundle.get("errors") or [],
        })
    review = review_evidence or {}
    for key in ("critical_findings", "advisory_findings"):
        items = review.get(key)
        if isinstance(items, list) and items:
            status = "failed" if key == "critical_findings" else "partial"
            entries.append({
                "kind": "review",
                "category": key,
                "status": status,
                "count": len(items),
                "items": items[:10],
                "omitted": max(0, len(items) - 10),
            })
    return {
        "schema_version": 2,
        "created_at": utc_now_iso(),
        "task_id": str(task.get("id") or task.get("task_id") or ""),
        "task_contract": task.get("task_contract") if isinstance(task.get("task_contract"), dict) else {},
        "outcome_axes": axes,
        "entries": entries,
        "summary": _ledger_summary(entries),
    }


def maybe_write_verification_artifact(
    drive_root: pathlib.Path,
    task_id: str,
    ledger: Dict[str, Any],
    *,
    threshold_chars: int = 12_000,
) -> Dict[str, Any]:
    """Inline small ledgers; write a large one as a task artifact: a dated capture finalization never rewrites."""
    raw = json.dumps(ledger, ensure_ascii=False, sort_keys=True, default=str)
    if len(raw) <= threshold_chars:
        return {"inline": ledger, "artifact": None}
    safe_task = validate_task_id(task_id)
    artifact_dir = pathlib.Path(drive_root) / "task_results" / "artifacts" / safe_task
    artifact_dir.mkdir(parents=True, exist_ok=True)
    path = artifact_dir / "verification_ledger.json"
    atomic_write_json(path, ledger, trailing_newline=True)
    data = path.read_bytes()
    return {
        "inline": {
            "schema_version": 1,
            "created_at": ledger.get("created_at"),
            "task_id": ledger.get("task_id"),
            "summary": ledger.get("summary") or {},
            "omitted_to_artifact": True,
        },
        "artifact": {
            "kind": "verification_ledger",
            "name": "verification_ledger.json",
            "path": str(path),
            "size": len(data),
            "sha256": sha256(data).hexdigest(),
            "status": ARTIFACT_STATUS_READY,
            "errors": [],
        },
    }


# What a reader shows beside the summary: the capture date (a published ledger file keeps those
# bytes) and, once the host recomputed the summary with current artifact status, when and from
# which complete file.
_LEDGER_VIEW_FACTS = ("created_at", "omitted_to_artifact", "summary_refreshed_at", "summary_source_sha256")


def verification_ledger_view(ledger: Any) -> Dict[str, Any]:
    """The bounded ledger projection of parent and list readers; {} without a ledger. A stub
    has no entries, so its summary is the count authority; for a full ledger the two agree."""
    if not isinstance(ledger, dict) or not ledger:
        return {}
    summary = ledger.get("summary") if isinstance(ledger.get("summary"), dict) else {}
    entries = ledger.get("entries")
    return {
        "schema_version": ledger.get("schema_version"),
        "summary": summary,
        "entry_count": summary.get("entry_count", len(entries) if isinstance(entries, list) else 0),
        **{key: ledger[key] for key in _LEDGER_VIEW_FACTS if ledger.get(key)},
    }
