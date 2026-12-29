"""Skill review — the lifecycle verb around ONE wave of the shared review mechanism.

``review_skill`` admits one skill payload: it loads and hashes the payload, runs the deterministic
preflight (a failure persists as ``pending``, non-executable outside Cyber Pro), refuses an
extension the PluginAPI admission cannot ever PASS, freezes the payload as the skill subject
(``tools/review_skill.skill_subject``) and hands it to ``review_change`` — the one wave: panel
composition by strictness, custody, the paid stamp, $0 reuse of an identical subject, a rejoin,
leaving on an addressed message, settlement and the ledger record (``surface="skill"``). The record
is projected into ``state/skills/<name>/review.json``, the gate's cache (``skill_loader``,
``skill_review_status.skill_review_gate``), and the grants follow. Tool registration lives in
``tools/skill_exec.py``; the Skills-page job and the post-review reconciliation (dependencies,
enablement, extension reload, update settlement) in ``skill_review_runner.py``.
"""

from __future__ import annotations

import json
import logging
import pathlib
from copy import copy
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

from ouroboros.config import get_auto_grant_enabled
from ouroboros.review_ledger import ledger_root
from ouroboros.review_price import skill_result_usage
from ouroboros.review_waiting import begin_review_wait, review_invocation
from ouroboros.skill_candidate import is_candidate_review
from ouroboros.skill_loader import (
    SkillReviewState,
    auto_grant_if_enabled,
    compute_content_hash,
    load_review_state,
    save_review_state,
)
from ouroboros.skill_review_output import render_skill_review_block  # noqa: F401 — the tool's rendering, imported from here
from ouroboros.skill_review_status import (  # noqa: F401 — the status vocabulary, imported from here
    STATUS_BLOCKERS,
    STATUS_CLEAN,
    STATUS_PENDING,
    STATUS_WARNINGS,
    review_status_grandfatherable,
)
from ouroboros.tool_access import (
    ResolvedResourceBinding,
    build_resolved_resource_binding,
    load_bound_skill,
)
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

SUBSTANTIVE_STATUSES = frozenset({STATUS_CLEAN, STATUS_WARNINGS, STATUS_BLOCKERS})
SKILL_REVIEW_REFERENCE_SCHEMA = {
    "type": "object", "required": ["content_hash"],
    "properties": {key: {"type": "string"} for key in ("record_id", "content_hash", "job_id")},
}
CANDIDATE_REVIEW_REFERENCE_SCHEMA = {
    **SKILL_REVIEW_REFERENCE_SCHEMA, "additionalProperties": False,
    "required": ["record_id", "content_hash"],
    "description": "Copy the returned candidate review reference. Optional job_id is for free readback only.",
}


def candidate_review_gap(record: dict | None) -> tuple[str, str]:
    """Qualify replacement evidence, separately from the panel verdict and reading diagnostics."""
    from ouroboros.review_ledger import row_verdict
    from ouroboros.skill_candidate import CANDIDATE_CONTRACT

    record = record or {}
    subject = (record.get("subject") or {}).get("candidate")
    if not isinstance(subject, dict) or subject.get("contract") != CANDIDATE_CONTRACT:
        return "candidate_review_mismatch", (
            "The review predates the current candidate brief; review the staged package again before activating.")
    independent = [] if (record.get("panel") or {}).get("main_self_review") is not False else [
        row for row in record.get("rows") or []
        if not row.get("additional") and row_verdict(row) in {"PASS", "FAIL"}]
    if (record.get("state") != "settled" or (record.get("verdict") or {}).get("aggregate") not in {"PASS", "FAIL"}
            or not independent):
        return "candidate_review_unavailable", "The candidate review has no settled independent verdict."
    skill = (record.get("brief") or {}).get("skill") or {}
    seats = (skill.get("delivery") or {}).get("seats") or {}
    for row in independent:
        delivery = seats.get(row.get("seat_id")) or {}
        if delivery.get("form") == "inline" or (
                delivery.get("form") == "sources" and delivery.get("retrieval_available") is True):
            return "", ""
    return "candidate_review_payload_unavailable", (
        "No responding independent reviewer was given the full skill brief's payload or a working retrieval path. "
        "The recorded verdict stands; review with a seat that can receive the package before activating.")


@dataclass
class SkillReviewOutcome:
    """Return payload from ``review_skill``: the gate's status for one content hash, the findings behind
    it, and the wave's facts (its ledger record, whether it was paid or reused, who sat)."""

    skill_name: str
    status: str  # "clean" | "warnings" | "blockers" | "pending"
    findings: List[Dict[str, Any]] = field(default_factory=list)
    reviewer_models: List[str] = field(default_factory=list)
    content_hash: str = ""
    prompt_chars: int = 0
    total_usd: Optional[float] = None  # the wave's complete bill; None while any part is unknown
    raw_result: str = ""
    raw_actor_records: List[Dict[str, Any]] = field(default_factory=list)
    advisory_result: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    auto_flow: bool = False
    # Bible P3: a single configured reviewer is honored on this executable TRUST
    # gate but the lost cross-model diversity is recorded loudly and durably.
    single_reviewer_no_diversity: bool = False
    requested_keys: List[str] = field(default_factory=list)
    auto_granted_keys: List[str] = field(default_factory=list)
    requested_permissions: List[str] = field(default_factory=list)
    auto_granted_permissions: List[str] = field(default_factory=list)
    review_profile: str = ""
    # The wave's facts: ``paid`` = a panel was physically dispatched for this outcome (the shared paid
    # stamp); ``record_id`` names its ledger record; ``reused`` = a settled record of the same subject
    # answered at $0; ``pending`` = still waiting for this record. A job can stop waiting for a
    # continuation while its start remains open in the ledger.
    paid: bool = False
    record_id: str = ""
    reused: bool = False
    pending: bool = False
    replayed_from_ts: str = ""
    rebuttal_sha256: str = ""
    # Foreground call outcome, not the skill's pending status.
    dispatch_refusal_code: str = ""
    dispatch_refusal_settings: str = ""
    panel: Dict[str, Any] = field(default_factory=dict)
    seats: List[Dict[str, Any]] = field(default_factory=list)
    governance: Dict[str, Any] = field(default_factory=dict)
    continuable_seats: List[Dict[str, Any]] = field(default_factory=list)  # the record's offer (``review_continuation``)
    total_tokens: Optional[int] = None
    progress: Dict[str, Any] = field(default_factory=dict)
    settlement: Any = field(default=None, repr=False, compare=False)  # originating worker only
    continuation_unavailable: List[Dict[str, Any]] = field(default_factory=list)
    # A continuation job's own successor operations (``None``: a whole wave); its job names only their executors.
    own_operations: Optional[List[str]] = None
    # For projection after the panel releases its lane, including a stopped seat's continuation.
    installed_subject: Optional[dict] = field(default=None, repr=False, compare=False)


def _apply_auto_grant_outcome(outcome: SkillReviewOutcome, skill: Any, auto_grant: Any) -> None:
    outcome.requested_keys = list(getattr(auto_grant, "requested_keys", []) or [])
    outcome.auto_granted_keys = list(getattr(auto_grant, "granted_keys", []) or [])
    outcome.requested_permissions = list(getattr(auto_grant, "requested_permissions", []) or [])
    outcome.auto_granted_permissions = list(getattr(auto_grant, "granted_permissions", []) or [])
    # Refresh the policy even on a reused record; explicit task-authorized toggles
    # follow their own lifecycle path rather than this automatic first enable.
    outcome.auto_flow = bool(getattr(skill, "is_self_authored", False) and get_auto_grant_enabled())


# --- Before the wave: the deterministic preflight and the PluginAPI admission ------------------

def _run_deterministic_preflight(
    ctx: Any,
    drive_root: pathlib.Path,
    skill: Any,
    content_hash: str,
    *,
    persist: bool,
    binding: ResolvedResourceBinding | None = None,
    staged: bool = False,
) -> Optional[SkillReviewOutcome]:
    """Run deterministic checks before spending panel review tokens.

    FAIL-CLOSED (ABI-1): an exception or unparseable output from the
    preflight machinery is a structural failure of the gate itself, never a
    silent pass — in the owner-attestation path this preflight is the ENTIRE
    replacement for the LLM review, so failing open there would mint trust
    from a broken gate.
    """
    preflight_raw = ""
    try:
        from ouroboros.tools.skill_preflight import _handle_skill_preflight
        preflight_raw = _handle_skill_preflight(
            ctx, skill=skill.name, _resolved_binding=binding, **({"_loaded": skill} if staged else {}),
        )
        preflight = json.loads(preflight_raw)
    except Exception as exc:
        # Infrastructure failure of the gate itself: fail closed WITHOUT
        # persisting — a transient breakage must not clobber live review state
        # the way a genuine payload gate failure (below) deliberately does.
        return SkillReviewOutcome(
            skill_name=skill.name,
            status=STATUS_PENDING, total_usd=0.0, total_tokens=0,
            content_hash=content_hash,
            error=(
                "deterministic preflight infrastructure failure "
                f"(fail-closed, nothing persisted): {type(exc).__name__}: {exc}"
            ),
        )
    if not isinstance(preflight, dict):
        preflight = {"ok": False, "error": "deterministic preflight returned a non-object result (fail-closed)"}
    if preflight.get("ok", True):
        return None
    findings = [{
        "item": "skill_preflight",
        "verdict": "FAIL",
        "severity": "critical",
        "reason": json.dumps(preflight, ensure_ascii=False),
        "model": "deterministic_preflight",
    }]
    # A deterministic preflight failure is a structural fact, not an LLM verdict,
    # so it is persisted as PENDING (non-executable outside Cyber Pro, in every
    # readiness/execution caller) rather than BLOCKERS (which advisory
    # enforcement would let an operator override). The skill_preflight FAIL finding
    # still records exactly why, just like the other PENDING review-time failures.
    outcome = SkillReviewOutcome(
        skill_name=skill.name,
        status=STATUS_PENDING, total_usd=0.0, total_tokens=0,
        findings=findings,
        reviewer_models=["deterministic_preflight"],
        content_hash=content_hash,
        error="deterministic skill_preflight failed before LLM review; the review stays PENDING",
        raw_result=preflight_raw,
    )
    if persist:
        review_state = SkillReviewState(
            status=outcome.status,
            content_hash=content_hash,
            findings=findings,
            reviewer_models=outcome.reviewer_models,
            timestamp=utc_now_iso(),
            prompt_chars=0,
            cost_usd=0.0, total_tokens=0,
            raw_result=outcome.raw_result,
            raw_actor_records=[],
        )
        save_review_state(drive_root, skill.name, review_state)
        skill.review = review_state
        # Record what the skill requests (transparency in the review block) but
        # NEVER auto-grant a skill that FAILED the deterministic preflight gate
        # (invalid manifest, binary payload, path escape).
        from ouroboros.skill_loader import asked_keys, requested_skill_permissions

        manifest = getattr(skill, "manifest", None)
        outcome.requested_keys = asked_keys(manifest) if manifest else []
        outcome.requested_permissions = requested_skill_permissions(
            list(getattr(manifest, "permissions", []) or []), list(getattr(manifest, "subscribe_events", []) or []))
    return outcome


def run_acceptance_preflight(ctx: Any, drive_root: pathlib.Path, skill_name: str) -> Dict[str, Any]:
    """The deterministic floor for bytes a source's trust accepts without a review.

    Installers call it after landing a trusted release, inside their lifecycle job.
    A payload failure persists the ordinary PENDING preflight record for these bytes,
    which the gate honours before the install basis; an infrastructure failure persists
    nothing and returns ``ok: False`` so the installer keeps the release off.
    """
    from ouroboros.skill_loader import find_skill

    skill = find_skill(pathlib.Path(drive_root), skill_name)
    if skill is None or skill.load_error or not skill.content_hash:
        return {"ok": False, "error": getattr(skill, "load_error", "") or f"skill {skill_name!r} not found"}
    outcome = _run_deterministic_preflight(ctx, pathlib.Path(drive_root), skill, skill.content_hash, persist=True)
    if outcome is not None:
        return {"ok": False, "error": outcome.error, "content_hash": skill.content_hash}
    return {"ok": True, "content_hash": skill.content_hash}


def plugin_api_admission_refusal_outcome(skill: Any, drive_root: pathlib.Path, *, content_hash: str,
                                         admission_error: str, persist: bool) -> SkillReviewOutcome:
    """ABI-1: typed $0 refusal at NEW-PASS issuance for an inadmissible extension.

    The predicate (``extension_new_pass_admission_error``) is common to every
    PASS-minting path and lives OUTSIDE the deterministic preflight. Clobber
    guard: when the SAME bytes already hold a live executable verdict (the
    grandfather), nothing is persisted — a repeat review must never destroy
    the hash-bound PASS the grandfather construction depends on.
    """
    findings = [{"item": "plugin_api_admission", "verdict": "FAIL", "severity": "critical",
                 "reason": admission_error, "model": "plugin_api_admission"}]
    live = getattr(skill, "review", None)
    live_pass = bool(live is not None and not live.is_stale_for(content_hash) and review_status_grandfatherable(live.status))
    outcome = SkillReviewOutcome(
        skill_name=skill.name, status=STATUS_PENDING, findings=findings, reviewer_models=["plugin_api_admission"],
        content_hash=content_hash, total_usd=0.0, total_tokens=0,
        error="new review PASS refused (PluginAPI 2.0 admission): " + admission_error + (
            "; the existing hash-bound PASS for these bytes is preserved (grandfather) and nothing was persisted"
            if live_pass else ""))
    if persist and not live_pass:
        review_state = SkillReviewState(status=outcome.status, content_hash=content_hash, findings=findings,
                                        reviewer_models=outcome.reviewer_models, timestamp=utc_now_iso(),
                                        cost_usd=0.0, total_tokens=0)
        save_review_state(drive_root, skill.name, review_state)
        skill.review = review_state
    return outcome


def _admission_gate(skill: Any, drive_root: pathlib.Path, content_hash: str, persist: bool) -> Optional[SkillReviewOutcome]:
    """ABI-1 admission at NEW-PASS issuance, checked BEFORE a paid panel that could never mint a
    PASS for these bytes ($0 typed refusal; a settled record of the same subject still answers first)."""
    from ouroboros.contracts.plugin_api import extension_new_pass_admission_error

    admission_error = extension_new_pass_admission_error(skill.manifest)
    if not admission_error:
        return None
    return plugin_api_admission_refusal_outcome(skill, drive_root, content_hash=content_hash,
                                                admission_error=admission_error, persist=persist)


# --- The wave and its projection -----------------------------------------------------------------

def unsent_review_outcome(skill_name: str, error: str, *, content_hash: str = "", code: str = "") -> SkillReviewOutcome:
    return SkillReviewOutcome(skill_name=skill_name, status=STATUS_PENDING, content_hash=content_hash, error=error,
                              dispatch_refusal_code=code, total_usd=0.0, total_tokens=0)


def _compose(ctx: Any, reviewers: Any, reason: str) -> Tuple[Any, List[str], str]:
    """``(panel, reviewers, reason)`` of this call: the lifecycle job's panel (composed by its source, in
    force on the context); the request the job could NOT compose (``_skill_review_panel_request``), handed
    to the wave as it is — the wave collects an open paid wave of these bytes under its recorded panel or
    refuses the same way, typed and at $0; or, for a direct call, one composed here by strictness."""
    # The request is handed on as the caller wrote it: a value of the wrong type is the panel's own typed
    # REVIEW_PANEL_ARGUMENT refusal, never a string split into one-letter reviewer names.
    prior = getattr(ctx, "_skill_review_composed_panel", None)
    if prior is not None:
        return prior, _as_given(reviewers), reason
    from ouroboros.reviewer_slot_config import compose_review_panel

    request = getattr(ctx, "_skill_review_panel_request", None)
    if request:
        named, why = _as_given(request[0]), request[1]
        if not isinstance(named, list) or not isinstance(why, str):
            compose_review_panel(named, why, surface="skill")  # the panel's own typed REVIEW_PANEL_ARGUMENT
        return None, named, why

    return compose_review_panel(_as_given(reviewers), reason if reason is not None else "", surface="skill"), \
        _as_given(reviewers), reason


def _as_given(reviewers: Any) -> Any:
    """The reviewers argument as the caller gave it (a copy of a list or tuple; ``None`` → no names)."""
    if reviewers is None:
        return []
    return list(reviewers) if isinstance(reviewers, (list, tuple)) else reviewers


def skill_review_usage_root(ctx: Any, drive_root: Any) -> Any:
    from ouroboros.review_substrate import build_review_usage_scope

    return build_review_usage_scope(ctx, drive_root=drive_root).drive_root


def _outcome_from_result(skill: Any, subject: Any, result: Dict[str, Any], *, rebuttal_sha: str, usage_root: Any = None,
                         custody_root: Any = None) -> SkillReviewOutcome:
    """One wave result (``review_change.review_result``) → the gate's outcome (``tools/review_skill.outcome_status``)."""
    from ouroboros.tools.review_skill import (
        SKILL_ROOT_KIND, legacy_actor_records, outcome_status, reviewer_access_refusal, reviewer_models, seat_facts,
    )

    status, findings, error = outcome_status(result)
    refusal = result.get("dispatch_refusal") or {}
    delivery = subject.delivery or {}
    seats = seat_facts(result, delivery)
    pending = result.get("state") == "pending"
    progress = skill_result_usage(usage_root, skill.name, result, custody_root=custody_root)
    refusal_code, _, settings_page = reviewer_access_refusal(result)
    if refusal.get("kind") == "review_cycles_exhausted":
        refusal_code = "LEGACY_BLOCKED"
    prompt_chars = result.get("prompt_chars") or max((seat["brief_chars"] for seat in seats), default=0)
    continued = (result.get("continuation") or {}).get("continued")
    reviewed = result.get("subject") or {}
    return SkillReviewOutcome(
        installed_subject=reviewed if reviewed.get("root_kind") == SKILL_ROOT_KIND else None,
        skill_name=skill.name, status=status, findings=findings, reviewer_models=reviewer_models(result),
        content_hash=subject.tree_sha, prompt_chars=prompt_chars, total_usd=progress.get("total_usd"), progress=progress,
        total_tokens=progress.get("total_tokens"), raw_actor_records=legacy_actor_records(result), error=error,
        single_reviewer_no_diversity=int((result.get("panel") or {}).get("seats") or 0) < 2,
        paid=bool(result.get("paid", not result.get("reused") and not refusal)), record_id=str(result.get("record_id") or ""),
        reused=bool(result.get("reused")), pending=pending,
        replayed_from_ts=str(result.get("reused_ts") or ""), rebuttal_sha256=rebuttal_sha,
        dispatch_refusal_code=refusal_code, dispatch_refusal_settings=settings_page, settlement=result.get("settlement"),
        panel=dict(result.get("panel") or {}), seats=seats,
        governance=dict(delivery.get("governance") or {}),
        continuable_seats=list(result.get("continuable_seats") or []),
        continuation_unavailable=list(result.get("continuation_unavailable") or []),
        own_operations=None if continued is None else sorted({str(row.get("operation_id") or "") for row in continued} - {""}))


def review_skill(ctx: Any, skill_name: str, *, persist: bool = True, review_rebuttal: str = "",
                 _resolved_binding: ResolvedResourceBinding | None = None,
                 reviewers: Optional[List[str]] = None, reason: str = "", _candidate=None) -> SkillReviewOutcome:
    """Admit one skill payload: preflight, admission, then the one review wave; persist its projection."""
    from ouroboros.body_candidate import serving_repo_dir_for
    from ouroboros.reviewer_slot_config import PanelCompositionError
    from ouroboros.skill_loader import SkillPayloadUnreadable
    from ouroboros.skill_lifecycle_queue import lend_lifecycle_lane
    from ouroboros.tools.commit_gate import compute_rebuttal_sha256
    from ouroboros.tools.review_change import ReviewChangeArgumentError, run_review_change
    from ouroboros.tools.review_skill import skill_subject
    from ouroboros.usage_accounting import UsageScope, current_usage_scope, usage_scope

    binding = None
    if _candidate is not None:
        drive_root, skill, persist = _candidate.drive, _candidate.skill, False
    else:
        try:
            binding = _resolved_binding or build_resolved_resource_binding(
                ctx, root="skill_payload", operation="review", path=".", skill_name=skill_name)
        except Exception as exc:
            return unsent_review_outcome(skill_name, str(exc))
        drive_root = binding.state_drive_root
        skill = load_bound_skill(binding)
    if skill is None:
        return unsent_review_outcome(skill_name, f"Skill {skill_name!r} not found")
    if skill.load_error:
        return unsent_review_outcome(skill_name, f"Skill manifest could not be parsed: {skill.load_error}")
    try:
        content_hash = compute_content_hash(skill.skill_dir, manifest_entry=skill.manifest.entry,
                                            manifest_scripts=skill.manifest.scripts)
    except SkillPayloadUnreadable as exc:
        return unsent_review_outcome(skill.name, f"Skill payload {exc.relpath!r} is unreadable ({type(exc.err).__name__}: {exc.err}). "
                                    "Review refuses to emit a PASS over a partial hash — fix file permissions or remove "
                                    "the unreadable file and re-run.")
    try:
        panel, reviewers, reason = _compose(ctx, reviewers, reason)
    except PanelCompositionError as exc:
        return unsent_review_outcome(skill_name, str(exc), content_hash=content_hash, code="TOOL_ARG_ERROR")
    except ValueError as exc:  # an invalid pool is the wave's own typed configuration refusal
        return unsent_review_outcome(skill.name, f"invalid review pool configuration blocks skill review: {exc}", content_hash=content_hash)
    if _candidate is not None and panel is not None and panel.facts.get("main_self_review"):
        return unsent_review_outcome(skill_name, "A replacement review needs an independent reviewer.",
                                     content_hash=content_hash, code="TOOL_ARG_ERROR")
    preflight = _run_deterministic_preflight(ctx, drive_root, skill, content_hash, persist=persist, binding=binding,
                                           staged=_candidate is not None)
    try:
        current_hash = compute_content_hash(skill.skill_dir, manifest_entry=skill.manifest.entry,
                                            manifest_scripts=skill.manifest.scripts)
    except SkillPayloadUnreadable as exc:
        return unsent_review_outcome(skill.name, str(exc), content_hash=content_hash)
    if current_hash != content_hash:
        return unsent_review_outcome(skill.name, "Skill payload changed during deterministic preflight; review did not dispatch.",
                        content_hash=content_hash)
    if preflight is not None:
        return preflight
    admission = _admission_gate(skill, drive_root, content_hash, persist)
    if admission is not None:
        return admission
    try:
        subject = skill_subject(ctx, skill, content_hash, governance_root=serving_repo_dir_for(ctx),
                                drive_root=drive_root,
                                **({"candidate": _candidate} if _candidate is not None else {}))
        # The panel reads the frozen copy bound to content_hash and mutates no skill state, so other
        # lifecycle work runs meanwhile; the lane is back before anything below persists. Every send of the
        # wave names this skill (its attempt, its llm_usage row, a session seat's start custody a late
        # collection reads), as ``_usage_rows.REVIEW_CUSTODY_KEYS`` says; the caller's own scope stays.
        usage_root = skill_review_usage_root(ctx, drive_root)
        scope = replace(current_usage_scope() or UsageScope(), drive_root=usage_root, review_skill=skill.name)
        with lend_lifecycle_lane(), usage_scope(scope):
            result = run_review_change(ctx, subject="skill", reviewers=reviewers, reason=reason if reason is not None else "",
                                       review_rebuttal=str(review_rebuttal or ""), _frozen_skill=subject, _panel=panel)
    except ReviewChangeArgumentError as exc:
        return unsent_review_outcome(skill.name, str(exc), content_hash=content_hash, code="TOOL_ARG_ERROR")
    outcome = _outcome_from_result(skill, subject, result, usage_root=usage_root, custody_root=ledger_root(ctx),
                                   rebuttal_sha=str(compute_rebuttal_sha256(review_rebuttal) or ""))
    if not outcome.panel and panel is not None:
        outcome.panel = dict(panel.facts)
    if persist and not outcome.pending:
        _persist_projection(ctx, skill, drive_root, outcome)
    return outcome


_NOT_STARTED = "The continuation hasn’t started."
_UNCONFIRMED = "The continuation’s start is unconfirmed. The reviewer may still be working."
_PAGE_RETRY = " Choose Try again in Skills for the same files."
CONTINUATION_RETRY = _NOT_STARTED + _PAGE_RETRY


def _waiting_for_first_send(root, record) -> str:
    """Why the first send of every open choice needs an active retry or confirmation, if known."""
    from ouroboros import delegate_invocation as inv
    from ouroboros.delegate_engine_claims import _recorded_store, _tuple, first_handoff
    from ouroboros.review_continuation import current_decisions
    from ouroboros.review_dispatch import invocation_mismatch
    from ouroboros.review_ledger import seat_open

    choices = current_decisions(record)
    if not choices or record.get("state") != "pending" or len(choices) != sum(map(seat_open, record["rows"])):
        return ""
    unconfirmed = False
    try:
        starts = inv.snapshot(root, (choice["invocation_id"] for choice in choices.values()))
        for seat, choice in choices.items():
            key = choice["invocation_id"]
            start, bound = starts[key]
            if (not start or bound or start.get("state") != "pending" or start.get("resume_decisions")
                    or start.get("run_id") or inv.RECEIPT in start):
                return ""
            request = start.get("request") or {}
            expected = {"task_id": record["task_id"], "review_wave_id": record["review_wave_id"], "slot_id": seat,
                        "operation_id": choice["operation_id"], "surface": choice["surface"], "idempotency_key": key}
            if request.get(inv.MODE) is not True or invocation_mismatch(request, expected, {key}):
                return ""
            if first_handoff(start) and not start.get(inv.CLAIM_RETURNED):
                continue
            if start.get("handoff") != inv.HANDOFF_ENTERED or start.get(inv.CLAIM_RETURNED) is not True:
                return ""
            # A returned sender with a saved claim may have created a run. Only active recovery can decide.
            claim = start[inv.CLAIM]
            if claim is not None:
                if _tuple(claim) != claim or claim["store_id"] != _recorded_store(request):
                    return ""
                unconfirmed = True
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return ""  # Unreadable custody leaves the job with its waiter.
    if record["task_id"] == "api_skill_review":
        return _UNCONFIRMED + _PAGE_RETRY if unconfirmed else CONTINUATION_RETRY
    return (_UNCONFIRMED if unconfirmed else _NOT_STARTED) + (
        " Only the original task can retry this continuation. A manual check in Skills may start a new paid review.")


def await_skill_review_record(ctx: Any, outcome: SkillReviewOutcome, still_owned: Any) -> dict | None:
    """Read the wave without sending. Return None when only a new request can continue it."""
    import time
    from ouroboros import review_pause
    from ouroboros.review_ledger import ledger_root, load_record
    from ouroboros.review_state_custody import _known_wave_holders, wave_has_live_review_operation

    duty, notification = outcome.settlement or ({}, None)
    root = ledger_root(ctx)
    while still_owned():
        # The listener wakes us on settlement. Read ownership periodically so a superseded
        # job releases its worker even if the former seat keeps running.
        if notification is not None and not notification.wait(15):
            continue
        record = load_record(root, outcome.record_id) if outcome.record_id else None
        if not record:
            raise RuntimeError("The running review has no readable ledger record.")
        if record.get("state") == "settled":
            return record
        # A logical timeout can leave a wave without a foreground listener. Use its
        # retained operations, precisely as the after-end collector does, without a send.
        if not duty:
            raise RuntimeError("The paid review is recorded but its settlement custody is unavailable.")
        if review_pause._left_roster_settled(duty) and review_pause._settled_aggregate(duty):
            continue
        # Release only the idle job. The wave retains its exact starts, including any unresolved claims.
        if (reason := _waiting_for_first_send(root, record)) and not wave_has_live_review_operation(
                root, duty["retry_key"], holders=_known_wave_holders(duty["task_id"], record)):
            outcome.pending = False
            outcome.error = reason
            return None
        time.sleep(15)
    raise RuntimeError("The review job that owned these files has ended or was replaced.")


def project_settled_skill_review(ctx, skill, drive_root, record, pending, job_id):
    """Land the paid record under the same lifecycle guard as a synchronous verdict."""
    from types import SimpleNamespace
    from ouroboros.tools.review_change import review_result

    digest = (record.get("subject") or {}).get("tree_sha")
    if (is_candidate_review(record) or record.get("surface") != "skill" or (record.get("subject") or {}).get("skill") != skill.name
            or record.get("record_id") != pending.record_id or digest != pending.content_hash):
        raise RuntimeError("The settled record does not identify this job's skill and revision.")
    delivery = ((record.get("brief") or {}).get("skill") or {}).get("delivery") or {}
    result = review_result(record, reused=False)
    result["paid"] = pending.paid
    outcome = _outcome_from_result(skill, SimpleNamespace(tree_sha=digest, delivery=delivery), result,
                                   rebuttal_sha=pending.rebuttal_sha256, usage_root=skill_review_usage_root(ctx, drive_root),
                                   custody_root=ledger_root(ctx))
    outcome.own_operations = pending.own_operations  # the record carries every answer; the job keeps its own operations
    owner = copy(ctx)
    owner._skill_review_lifecycle_guard, owner._skill_review_lifecycle_job_id = True, job_id
    _persist_projection(owner, skill, drive_root, outcome)
    return outcome


def continue_skill_review(ctx: Any, skill_name: str, *, reference: Any, continue_seats: Any,
                          _resolved_binding: ResolvedResourceBinding | None = None) -> SkillReviewOutcome:
    """Continue chosen stopped seats of ONE recorded skill review and project that record like its own wave.

    The exact reference names the record and the content hash it reviewed; its frozen payload is collected,
    never today's bytes. Only this caller's own records qualify (a Skills-page review is ``api_skill_review``'s,
    a tool review its task's). A payload changed since gets the verdict on its record and no projection
    (``_persist_projection``), so nothing is accepted or enabled for bytes nobody reviewed."""
    from ouroboros.body_candidate import serving_repo_dir_for
    from ouroboros.review_continuation import ContinuationRefused
    from ouroboros.review_ledger import ledger_root, load_record
    from ouroboros.skill_lifecycle_queue import lend_lifecycle_lane
    from ouroboros.tools.review_change import ReviewChangeArgumentError
    from ouroboros.tools.review_collection import collect_change
    from ouroboros.tools.review_skill import skill_subject
    from ouroboros.usage_accounting import UsageScope, current_usage_scope, usage_scope

    reference = reference if isinstance(reference, dict) else {}
    content_hash, record_id = str(reference.get("content_hash") or ""), str(reference.get("record_id") or "")
    try:
        binding = _resolved_binding or build_resolved_resource_binding(
            ctx, root="skill_payload", operation="review", path=".", skill_name=skill_name)
        skill = load_bound_skill(binding)
        record = load_record(ledger_root(ctx), record_id) if record_id else None
        subject = (record or {}).get("subject") or {}
        if skill is None or not record or is_candidate_review(record) or record.get("surface") != "skill" or subject.get("skill") != skill.name \
                or not content_hash or subject.get("tree_sha") != content_hash:
            raise ValueError("review_reference does not name this skill's review record at that content hash")
        if record.get("task_id") != str(ctx.task_id):
            raise ValueError("review_reference does not name this author's review record")
    except (ValueError, LookupError, OSError, ReviewChangeArgumentError) as exc:
        return unsent_review_outcome(skill_name, str(exc), content_hash=content_hash, code="TOOL_ARG_ERROR")
    try:
        # The successor's stored assignment restores the original payer. Its new extraction
        # also needs the skill and purchased wave on the same usage ledger as the first send.
        usage_root = skill_review_usage_root(ctx, binding.state_drive_root)
        scope = replace(current_usage_scope() or UsageScope(), drive_root=usage_root,
                        review_skill=subject["skill"], review_wave_id=str(record.get("review_wave_id") or ""))
        with lend_lifecycle_lane(), usage_scope(scope):
            result = collect_change(ctx, {"record_id": record_id, "task_id": str(record.get("task_id") or ""),
                                          "surface": "skill"}, continue_seats, skill_lifecycle=True)
        frozen = skill_subject(ctx, skill, content_hash, drive_root=binding.state_drive_root,
                               governance_root=serving_repo_dir_for(ctx))
    except ContinuationRefused as exc:  # refused before any choice (the offer names the next one), or recorded unsent
        outcome = unsent_review_outcome(skill_name, f"{exc}. {exc.consequence()} continuable_seats: {json.dumps(exc.offers, sort_keys=True)}",
                                        content_hash=content_hash, code="TOOL_ERROR" if exc.recorded else "TOOL_ARG_ERROR")
        outcome.continuable_seats, outcome.continuation_unavailable = exc.offers, exc.unavailable
        return outcome
    except (ValueError, LookupError, OSError, ReviewChangeArgumentError) as exc:
        # Collection can fail after a successor was sent. Its usage awaits the receipt.
        return SkillReviewOutcome(skill_name=skill_name, status=STATUS_PENDING, content_hash=content_hash,
                                  error=str(exc), dispatch_refusal_code="TOOL_ARG_ERROR")
    outcome = _outcome_from_result(skill, frozen, result, rebuttal_sha="", custody_root=ledger_root(ctx),
                                   usage_root=skill_review_usage_root(ctx, binding.state_drive_root))
    outcome.installed_subject = subject  # the stopped seat reviewed the original inventory, not today's freeze
    if not outcome.pending:
        _persist_projection(ctx, skill, binding.state_drive_root, outcome)
    return outcome


def publish_skill_review_refusal(ctx: Any, code: str, text: str) -> str:
    from ouroboros.tools.tool_result import TOOL_CODE_SPECS, ToolResult, _publish_tool_result

    code = {"missing_credential": "SKILL_REVIEW_AUTH_REQUIRED", "payload_too_large": "LEGACY_UNAVAILABLE",
            "connection_unavailable": "SKILL_REVIEW_CONNECTION_UNAVAILABLE"}.get(code, code)
    return _publish_tool_result(ctx, ToolResult(status=TOOL_CODE_SPECS[code].status, code=code, text=text))


def _reviewed_inventory_hash(skill, subject):
    """A release hash alone misses changed executable bits, empty directories and install notes."""
    from ouroboros.skill_identity import is_per_install_note, payload_bucket
    from ouroboros.skill_review_packs import installed_review_digest

    bucket = payload_bucket(skill.skill_dir)
    if (subject.get("bucket") != bucket or not isinstance(subject.get("payload_layout"), dict)
            or not isinstance(subject.get("files"), dict)):
        return ""  # older records are readable, but lack the layout needed to replace a newer verdict
    notes = {path: digest for path, digest in subject["files"].items() if is_per_install_note(path, bucket)}
    return installed_review_digest(skill.skill_dir, skill, subject["payload_layout"], notes)


def _installed_review_files(ctx: Any, binding: ResolvedResourceBinding, digest: str, subject: dict) -> str:
    """Sample the current files once, after any collection ends, to annotate an already qualified record.
    The sample grants nothing on those files."""
    from ouroboros.skill_loader import SkillPayloadUnreadable
    from ouroboros.skill_payload_binding import MissingSkillPayload

    try:
        if binding.source == "review_history":
            binding = build_resolved_resource_binding(
                ctx, root="skill_payload", operation="review", path=".", skill_name=binding.skill_name)
        installed = load_bound_skill(binding)
        if installed is not None and installed.content_hash == digest:
            if "payload_layout" not in subject:
                return "The release hash matches; the earlier review did not record its layout."
            if _reviewed_inventory_hash(installed, subject) != digest:
                return "The installed files differ in layout, install notes or contents."
    except MissingSkillPayload:
        return "The skill is no longer installed."
    except (ValueError, OSError, SkillPayloadUnreadable):
        installed = None
    if installed is None or not installed.content_hash:
        return "The current files could not be compared."
    return "The installed files match." if installed.content_hash == digest else "The installed files differ."


def read_skill_review(ctx: Any, skill_name: str, reference: Any, *, binding: ResolvedResourceBinding,
                      rejoin: bool = False) -> str:
    """Read the exact wave, including after its files changed or were uninstalled, under the original
    reference's task authority. Never enter its lifecycle or wait for its reviewers (only ``rejoin`` waits). What an
    outstanding original operation's producer saved since is collected first, seat by seat."""
    from ouroboros.review_ledger import ledger_root, load_record, open_additional_seats
    from ouroboros.review_waiting import publish_delivery
    from ouroboros.skill_review_runner import read_review_job
    from ouroboros.tools.review_collection import continued_review_author
    from ouroboros.tools.review_skill import reviewer_access_refusal
    from ouroboros.tools.review_change import _result_with_stopped_offers, review_result
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    name = binding.skill_name
    ref = reference if isinstance(reference, dict) else {}
    digest = str(ref.get("content_hash") or "")
    record_id = str(ref.get("record_id") or "")
    job_id = str(ref.get("job_id") or "")
    job = read_review_job(binding.state_drive_root, name, job_id=job_id) if job_id else {}
    received = bool(job_id and job.get("job_id") == job_id and job.get("skill") == name and digest
                    and job.get("content_hash") == digest and continued_review_author(ctx, job.get("task_id"))
                    and (not record_id or record_id == job.get("record_id")))
    if received:
        record_id = str(job.get("record_id") or "")
        if not record_id and job.get("finished_at"):
            reason = job.get("terminal_reason") or job.get("status") or "result unavailable"
            details = json.dumps(job["findings"], ensure_ascii=False) if job.get("findings") else ""
            return (f"Recorded skill review job {job_id} read at $0 (skill {name!r}, content hash {digest[:12]}). "
                    f"{reason}" + (f"\nRecorded findings: {details}" if details else ""))
    try:
        record = load_record(ledger_root(ctx), record_id) if record_id else {}
    except ValueError:
        record = {}
    subject = (record or {}).get("subject") or {}
    if not record and received and job.get("status") == "running":
        return "The review is still running. Use the same review_reference to read its result at $0."
    # An original paid record also carries its job id (including records from before receipts).
    original_job = (((record or {}).get("brief") or {}).get("skill") or {}).get("job_id")
    own_record = bool(record and (not job_id or job_id == original_job or
                                  (received and record_id == job.get("record_id")))
                      and continued_review_author(ctx, record.get("task_id")))
    issued_reuse = received and job.get("reuse_recipient") == job.get("task_id")
    if (not record or record.get("surface") != "skill" or not (issued_reuse or own_record)
            or subject.get("skill") != name or not digest or subject.get("tree_sha") != digest):
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            f"The reference does not identify a readable review of {name!r} at this hash. Check its record_id and content_hash.")))
    saved = record
    candidate = is_candidate_review(record)
    if rejoin and own_record and record.get("state") == "pending":
        import os
        import time
        from ouroboros import review_pause
        from ouroboros.review_waiting import saved_selection, wake_reason
        from ouroboros.skill_review_runner import _running_job_interrupt_reason
        from ouroboros.store import StoreError
        from ouroboros.tools.review_collection import collect_wave, record_read, resolve_reference

        try:
            wave_ref = {"record_id": record_id}
            root, attempt, record = resolve_reference(ctx, wave_ref)
            live = read_review_job(binding.state_drive_root, name)
            if live.get("job_id") == job_id and live.get("pid") == os.getpid():
                if attempt is None:
                    result = record_read(ctx, record, wave_ref)
                else:
                    result = collect_wave(ctx, root, attempt, record, read_only=True, reissue=f"skill_review({name!r})")
                if result.get("durable") is not False:
                    record = load_record(ledger_root(ctx), record_id) or record
            else:
                # A seat in a different live process has no local future. Its owner publishes the answer.
                selection = saved_selection(ctx, record_id)
                while (record.get("state") == "pending" and live.get("job_id") == job_id
                       and live.get("status") == "running" and not _running_job_interrupt_reason(live)
                       and not wake_reason(ctx, selection)):
                    time.sleep(review_pause.DETACH_POLL_SEC)
                    record = load_record(ledger_root(ctx), record_id) or record
                    live = read_review_job(binding.state_drive_root, name)
                result = _result_with_stopped_offers(ctx, record, reused=True)
        except (ValueError, LookupError, OSError, StoreError) as exc:
            return _publish_tool_result(ctx, ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text=(
                f"The recorded review could not be joined: {exc}. Read it with review_reference="
                + json.dumps(ref, ensure_ascii=False))))
    elif not rejoin and (own_record or issued_reuse) and (record.get("state") == "pending" or open_additional_seats(record)):
        from ouroboros.store import StoreError
        from ouroboros.tools.review_collection import (
            _recorded_producers, _with_run_answers, attached_collection, record_read, resolve_reference, unwritten_collection,
        )
        from ouroboros.review_session_usage import with_open_gaps

        try:  # read-only and never joining a live seat (only ``rejoin`` waits): no send, continuation, setup or grant.
            # An issued reuse of another task's wave reads only that wave's verified original producers, never its row.
            wave_ref = {"record_id": record_id, "task_id": str(record.get("task_id") or ""), "surface": "skill"}
            root, attempt, _ = resolve_reference(ctx, wave_ref) if own_record else (None, None, None)
            if attempt is not None:
                # Both the author and its recorded Continue can attach to the saved attempt without waiting for a
                # live seat. A separately issued reuse receipt grants a record read only.
                record, gap, durable = _recorded_producers(ledger_root(ctx), record)
                result = (attached_collection(ctx, root, attempt, record) if durable else
                          {**review_result(record, reused=True), **unwritten_collection(gap)})
                if result.get("durable") is not False:
                    record = load_record(ledger_root(ctx), record_id) or record
                    read = _result_with_stopped_offers(ctx, record, reused=True)  # reload alone drops a seat's start gap
                    read["rows"] = with_open_gaps(read["rows"], result.get("rows") or [])
                    record, result = _with_run_answers(ctx, attempt, record, {
                        **read, **{key: result[key] for key in ("collection_gap", "attempt_row") if key in result}})
                    if gap and (record.get("state") == "pending" or open_additional_seats(record)):
                        result["collection_gap"] = "; ".join(filter(None, (
                            result.get("collection_gap"), gap + "; a later read of the same reference retries at $0")))
            else:  # no attempt row of its own: the record alone is read (no second resolve, no wait)
                result = record_read(ctx, record, {"record_id": record_id})
                if result.get("durable") is not False:
                    record = load_record(ledger_root(ctx), record_id) or record
        except (ValueError, LookupError, OSError, StoreError) as exc:  # a busy review-state lock is an OSError
            return _publish_tool_result(ctx, ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text=(
                f"The recorded review's original operations could not be collected now: {exc}. Nothing was sent; "
                "read it again with review_reference=" + json.dumps(ref, ensure_ascii=False))))
    else:  # a stopped seat is offered, checked on its roster, only to the task that can continue it
        result = _result_with_stopped_offers(ctx, record, reused=True)
    durable = result.get("durable") is not False
    bill_source = result if durable else review_result(saved, reused=True)
    progress = skill_result_usage(skill_review_usage_root(ctx, binding.state_drive_root), name, bill_source, custody_root=ledger_root(ctx))
    usd = progress.get("total_usd")
    result.update(total_tokens=progress.get("total_tokens"), wave_cost={"usd": progress.get("priced_usd") if usd is None else usd, "unknown": usd is None},
                  skill_review_reference={"record_id": record_id, "content_hash": digest,
                                          **({"job_id": job_id} if job_id else {})})
    if candidate:
        code, reason = candidate_review_gap(record)
        result["candidate_review_evidence"] = {"eligible": not code, **({"code": code, "message": reason} if code else {})}
    if progress and record.get("state") != "settled":
        result["progress"] = progress
    installed = ("Candidate review only; use a separate activation for an exact replacement." if candidate
                 else _installed_review_files(ctx, binding, digest, subject))
    code, reason, _ = reviewer_access_refusal(result)
    recovery = f" {reason}" if code else ""
    text = (f"Recorded skill review read at $0 (record {record_id}, skill {name!r}, content hash {digest[:12]}): "
            f"{result['state']}, {result.get('aggregate') or 'no verdict yet'}. {installed}{recovery}\n"
            + json.dumps(result, ensure_ascii=False, indent=2, default=str))
    if code:
        text = publish_skill_review_refusal(ctx, code, text)
    return publish_delivery(ctx, text, record, rendered_rows=result.get("rows") or []) if durable else text


def skill_review_reference_only(*, review_reference=None, continue_seats=None, author_disposition="",
                                author_rationale="", review_rebuttal=None, reviewers=None, reason=None,
                                candidate=None, **_args) -> bool:
    """Classify the call before either selecting files or reading a record."""
    from ouroboros.tools.tool_resolution import BindingRefused
    from ouroboros.tools.tool_result import ToolResult

    finishing = bool(str(author_disposition or "").strip() or str(author_rationale or "").strip())
    error = ""
    if candidate is not None and (review_reference is not None or continue_seats is not None or finishing):
        error = "Review a staged candidate separately. Read its review_reference without a candidate or author finish."
    elif (review_reference is not None or continue_seats is not None) and (
            review_rebuttal is not None or reviewers is not None or reason is not None):
        error = ("To read the recorded review at $0, pass review_reference alone with the skill name. "
                 "To request a new review with review_rebuttal, reviewers or reason, omit review_reference.")
    if error:
        raise BindingRefused(ToolResult(status="error", code="TOOL_ARG_ERROR", text=error))
    return review_reference is not None and continue_seats is None and not finishing


def bind_skill_review(ctx, args, *, bind):
    from ouroboros.skill_candidate import bind_candidate_source
    from ouroboros.skill_source_install import SkillInstallError
    from ouroboros.tools.tool_resolution import BindingRefused
    from ouroboros.tools.tool_result import ToolResult

    reference_only = skill_review_reference_only(**args)
    if "candidate" not in args:
        return bind(ctx, root="skill_payload", operation="review", path=".", skill_name=str(args.get("skill") or ""),
                    review_reference_only=reference_only)
    try:
        return bind_candidate_source(ctx, args["candidate"])
    except SkillInstallError as exc:
        code, status = ("ACCESS_BLOCKED", "blocked") if exc.code == "candidate_access" else ("TOOL_ARG_ERROR", "error")
        raise BindingRefused(ToolResult(status=status, code=code, text=f"{exc.code}: {exc}")) from exc


@review_invocation
def review_candidate_tool(ctx, name, candidate, *, source_binding=None, reviewers=None, reason="", review_rebuttal=""):
    """The detached review response contains a normal wave receipt and a replacement preview."""
    from ouroboros import review_pause
    from ouroboros.skill_candidate import prepare_candidate
    from ouroboros.skill_dependencies import manual_install_specs_for_skill, payload_declared_install_specs
    from ouroboros.skill_grant_follow import requested_skill_permissions
    from ouroboros.skill_loader import asked_keys
    from ouroboros.skill_source_install import SkillInstallError
    from ouroboros.tools.commit_gate import resolve_root_task_id

    try:
        with prepare_candidate(ctx, name, candidate, _source_binding=source_binding) as staged:
            root = resolve_root_task_id(ctx)
            if not root:
                raise SkillInstallError("candidate_access", "Candidate review requires a recorded root task.")
            ctx._skill_review_group_id = f"task:{root}:{name}"
            ctx._skill_review_source = "candidate"
            with review_pause.receptive_author(review_pause.receptive_binding(ctx, report_running=True)):
                outcome = review_skill(ctx, name, _candidate=staged, reviewers=reviewers, reason=reason or "",
                                       review_rebuttal=review_rebuttal)
            manifest = staged.skill.manifest
            manual, warnings = manual_install_specs_for_skill(staged.skill)
            preview = {"base_hash": staged.base_hash, "content_hash": staged.skill.content_hash, "bucket": staged.bucket,
                       "permissions": list(manifest.permissions or []),
                       "permission_grants_requested": requested_skill_permissions(manifest.permissions, manifest.subscribe_events),
                       "keys_requested": asked_keys(manifest),
                       "automatic_dependencies": payload_declared_install_specs(staged.skill),
                       "manual_dependencies": manual, "dependency_warnings": warnings,
                       # Even an identical release replaces the installation that owns form grants and dependencies.
                       "possible_grant_or_dependency_downtime": bool(staged.installed.enabled)}
    except SkillInstallError as exc:
        begin_review_wait(ctx)
        code = "ACCESS_BLOCKED" if exc.code == "candidate_access" else "TOOL_ARG_ERROR"
        return publish_skill_review_refusal(ctx, code, f"{exc.code}: {exc}")
    if not (ctx._left_review_wait or outcome.paid or outcome.reused):
        begin_review_wait(ctx)  # listening during preflight alone chose no wait
    text = render_skill_review_block(outcome, detached=True, ledger=ledger_root(ctx)) + (
        "\n\nThe installed skill was left in place. Replacement preview: " + json.dumps(preview, ensure_ascii=False, sort_keys=True))
    if outcome.record_id:
        from ouroboros.review_ledger import load_record
        from ouroboros.skill_review_history import candidate_review_reference

        ledger = ledger_root(ctx)
        try:
            record = load_record(ledger, outcome.record_id)
            if not record:
                raise ValueError("the wave has no durable record yet")
            reference = candidate_review_reference(ctx, ledger, record)
        except (OSError, ValueError) as exc:
            reference = None
            text += f"\n\nThe review reference could not be kept: {exc}."
        if reference:
            text += "\n\nReview reference: " + json.dumps(reference, sort_keys=True)
            text += "\nRead this review at $0 with the review_reference alone. "
            text += candidate_review_gap(record)[1] or (
                "To request replacement separately, call skill_update(mode='activate') with the same candidate and reference.")
    if outcome.dispatch_refusal_code:
        return publish_skill_review_refusal(ctx, outcome.dispatch_refusal_code, text)
    return text


def _persist_projection(ctx: Any, skill: Any, drive_root: pathlib.Path, outcome: SkillReviewOutcome) -> None:
    """The record's projection into ``review.json`` (the gate's cache) and the grants that follow.

    The wave ran with the lifecycle lane lent out, so the payload may have moved on (an update, an edit, an
    uninstall): the verdict lands only while the installed bytes are still the reviewed bytes, and only while
    the lifecycle job that owns this review still does. A wave without a verdict (quorum failed, not
    dispatched, not performed) never overwrites what already admits the same bytes: a substantive verdict,
    the owner's attestation, or an author acceptance bound to them."""
    from ouroboros.skill_loader import SkillPayloadUnreadable

    try:
        if outcome.installed_subject is not None:
            current_hash = _reviewed_inventory_hash(skill, outcome.installed_subject)
        else:  # activation checked the candidate's separate layout and ownership before this projection
            current_hash = compute_content_hash(skill.skill_dir, manifest_entry=skill.manifest.entry,
                                                manifest_scripts=skill.manifest.scripts)
    except (OSError, ValueError, SkillPayloadUnreadable):
        current_hash = ""
    if current_hash != outcome.content_hash:
        outcome.status = STATUS_PENDING
        outcome.error = ("review outcome was not persisted because the skill payload changed while the review ran; "
                         "review the current files and layout")
        return
    if getattr(ctx, "_skill_review_lifecycle_guard", False):
        from ouroboros.skill_review_runner import _can_persist_review_outcome

        if not _can_persist_review_outcome(drive_root, skill.name, outcome.content_hash,
                                           expected_job_id=str(getattr(ctx, "_skill_review_lifecycle_job_id", "") or "")):
            outcome.status = STATUS_PENDING
            outcome.error = ("review outcome was not persisted because the lifecycle job is already terminal or no "
                             "longer matches this content hash")
            return
    existing = load_review_state(drive_root, skill.name, skill_type=skill.manifest.type, skill_dir=skill.skill_dir)
    same_bytes = existing.content_hash == outcome.content_hash and existing.status in SUBSTANTIVE_STATUSES
    attested = same_bytes and existing.review_profile == "owner_attested"
    held = same_bytes and not attested
    # An author acceptance (Advisory finish) is bound to the bytes it accepted, not to the reviewer's hash.
    accepted = str((existing.author_disposition or {}).get("subject_hash") or "") == outcome.content_hash
    if outcome.status == STATUS_PENDING and (held or attested or accepted):
        # A wave that formed no verdict never erases what already admits these exact bytes: the owner's
        # Skip, the author's acceptance, or an earlier substantive verdict (opus R1-1). A substantive
        # outcome below still replaces each of them.
        stands = ("the owner's attestation" if attested else f"the earlier {existing.status} verdict" if held
                  else "the author's acceptance")
        outcome.error = (f"{outcome.error}; {stands} for these bytes stands"
                         + (f" (record {outcome.record_id} formed no verdict)" if outcome.record_id else "")).strip("; ")
        skill.review = existing
        return
    if outcome.reused and held and existing.record_id == outcome.record_id:
        skill.review = existing  # the same record is already projected: nothing to write
    else:
        state = SkillReviewState(
            status=outcome.status, content_hash=outcome.content_hash, findings=list(outcome.findings),
            reviewer_models=list(outcome.reviewer_models), timestamp=utc_now_iso(), prompt_chars=outcome.prompt_chars,
            cost_usd=outcome.total_usd, total_tokens=outcome.total_tokens, raw_result="", raw_actor_records=list(outcome.raw_actor_records),
            review_profile=outcome.review_profile, panel=dict(outcome.panel), record_id=outcome.record_id,
            governance=dict(outcome.governance), seats=list(outcome.seats))
        try:
            save_review_state(drive_root, skill.name, state)
        except OSError as exc:  # recoverable by record identity: the next call finds the settled record and re-projects
            log.warning("review.json of %s not written for record %s: %s", skill.name, outcome.record_id, exc)
            outcome.error = f"{outcome.error}; the projection into review.json failed ({exc}); record {outcome.record_id} stands".strip("; ")
            return
        skill.review = state
    from ouroboros.skill_grant_follow import finish_local_edit_grants

    try:
        finish_local_edit_grants(drive_root, skill)
        _apply_auto_grant_outcome(outcome, skill, auto_grant_if_enabled(drive_root, skill))
    except OSError as exc:  # the verdict is saved and stands; what it would have granted is asked for on the page
        outcome.error = f"{outcome.error}; the verdict is saved, but its grants could not be ({exc})".strip("; ")


__all__ = [
    "SkillReviewOutcome",
    "continue_skill_review",
    "render_skill_review_block",
    "review_skill",
    "run_acceptance_preflight",
]
