"""Delivery candidates and delivery control: child-result dispositions, the
delivery evidence state, the candidate binding, candidate publish/replace/degrade,
the delivery-control prompt cycle, the subagent handoff and the no-tool final
answer. Extracted from loop.py (v7 L-B split); loop.py re-exports every name.

Completion is an author act: ``finish_task`` (including focus
tasks) selects ``action=finish|stop`` with complete ``answer`` bytes or an
``answer_sha256`` naming the retained candidate or the latest whole held
response. Every held no-tool round appends the assistant row and a host row to
the transcript, where held bytes resolve from. A lineage that has not seen a
host control episode (``control_episode_seen``) stays a plain final. Facts Main
observed are frozen before its batch executes; only feedback positively exposed
in a returned request counts as seen."""

from __future__ import annotations

from ouroboros.loop_completion_schema import completion_schema as completion_schema, selected_completion_text as selected_completion_text
from ouroboros.loop_completion_schema import record_stopped_completion

import hashlib
import json
import logging
import pathlib
import queue
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple
from ouroboros import extension_late_result, working_checkpoint
from ouroboros.config import get_context_mode
from ouroboros.conversation_lease import follow_loop_admission
from ouroboros.delivery_facts import FACTS_NOTED_CONTROL, note_delivery_facts as _note_delivery_facts, settle_repair
from ouroboros.delivery_facts import accepted_completion, answer_quiet, noted, note_shown_review, private_control_body
from ouroboros.delivery_facts import forced_selection, retained_author, show_replaced_answer
from ouroboros.finalization_timing import finalization_child_scope
from ouroboros.loop_nudges import accept_handover_selection
from ouroboros.observability import timed_phase
from ouroboros.outcomes import reviewable_effect_projection
from ouroboros.task_finalization import schedule_report_ctx, set_terminal_host_notice, set_terminal_plan_review_open
from ouroboros.tools.registry import ToolRegistry
from ouroboros.task_carrier import execution_kind
from ouroboros.tools.service_stop import finalization_evidence
from ouroboros.utils import json_dumps_utf8


from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotation-only names; lazy under future annotations, never imported at runtime
    from ouroboros.loop_round_limits import _RoundLimitContext


log = logging.getLogger("ouroboros.loop")


def _loop():
    """Return the loop facade for call-time lookup.

    This keeps shared names patchable at their ``ouroboros.loop`` bindings.
    """
    from ouroboros import loop

    return loop


@dataclass
class DeliveryCandidate:
    """Loop-local complete answer retained across service/finalization rounds."""

    full_text: str
    content_sha256: str
    revision: int
    evidence_revision: int
    evidence_fingerprint: str
    acceptance_binding: Dict[str, Any]
    finalization_control: str = "candidate"
    degraded: bool = False
    degraded_reason: str = ""
    model_text: str = ""
    # Sticky loop-local provenance that this lineage has SEEN a host-issued
    # delivery-control episode (#447/issue-449): every replacement inherits it,
    # including ordinary improvements, so a later control-shaped
    # answer under a lost latch is still read as protocol rather than prose.
    control_episode_seen: bool = False
    effective_criteria: Any = None
    material_tool_indices: tuple[int, ...] = ()
    owner_source_sha256: str = ""
    quiet: bool = False  # bytes of a wake's silent selection: replaced, never published, by other prose

    def stale(self, evidence_revision: int, evidence_fingerprint: str) -> bool:
        """Whether this answer was bound to other evidence than ``(evidence_revision, evidence_fingerprint)``."""
        return (self.evidence_revision, self.evidence_fingerprint) != (evidence_revision, evidence_fingerprint)

    @property
    def owes_no_selection(self) -> bool:
        """Its next answer is fresh prose: a host-shown round (``FRESH_ANSWER_CONTROLS``) outside a control episode."""
        return self.finalization_control in FRESH_ANSWER_CONTROLS and not self.control_episode_seen


# Host continuations retain the answer and require an explicit next selection.
# These states retain the concrete action/handover reason, not another protocol.
_SKILL_ACTION_HOLD_CONTROL = "skill_action_or_revision_required"
_AUTHORING_HANDOVER_HOLD_CONTROL = "authoring_handover_recovery_required"
_DELIVERY_HOLD_CONTROLS = frozenset({
    _SKILL_ACTION_HOLD_CONTROL,
    _AUTHORING_HANDOVER_HOLD_CONTROL,
})
# After these host-shown rounds (an owner follow-up, one-shot finish facts: ``delivery_facts``) the answer is
# fresh, owing no selection.
FRESH_ANSWER_CONTROLS = frozenset({"owner_revision_required", FACTS_NOTED_CONTROL})
# The candidate degradations a normal exit derives from its own host suffixes (an unsettled child, an open plan).
_SUFFIX_MARKS = frozenset({"host_child_status_suffix", "plan_review_advisory"})
# Header of the host's own rendered control block; identifies the transcript's
# control history the way ``acceptance_observation`` marks the observation rows.
_DELIVERY_CONTROL_MARKER = "[DELIVERY_FINALIZATION_CONTROL]"
_PARTIAL_EVIDENCE_PREFIX = "partial:"


def _swarm_handoff_attempt(ctx: Any) -> Dict[str, Any]:
    attempt = getattr(ctx, "_swarm_handoff_attempt", None)
    return dict(attempt) if isinstance(attempt, dict) else {}


def _compute_subagent_handoff(tools: Any, drive_root: Any, task_id: str, content: Any) -> str:
    """C3.4 pre-finalization child absorption: build the bounded subagent-handoff
    reminder when a finished child's status/result changed since the last refresh, or
    a nonterminal child is unacknowledged in the final text. Returns "" when there is
    nothing to inject. Scans the SAME status root get_task_result uses
    (budget_drive_root, not the forked drive_root — else nested grandchildren in
    forked child drives are missed). Never raises."""
    if drive_root is None or not task_id:
        return ""
    try:
        from ouroboros.child_result_handoff import claim_changed_reminder, shown_child_readers
        from ouroboros.task_status import format_subagent_absorption_message

        metadata = getattr(tools._ctx, "task_metadata", {}) if isinstance(getattr(tools._ctx, "task_metadata", {}), dict) else {}
        status_drive_root = pathlib.Path(
            str(metadata.get("budget_drive_root") or getattr(tools._ctx, "budget_drive_root", "") or "")
            or drive_root
        )
        children = _loop()._load_direct_child_results(
            status_drive_root,
            task_id,
            str(metadata.get("root_task_id") or task_id),
        )
        # Exact-hash dispositions suppress the unchanged result only: if
        # status, result, trace, or artifact identity changes, the disposition
        # goes stale and this reminder re-opens without parsing prose.
        from ouroboros.loop_forced_finalization import HANDLED_CHILD_DISPOSITIONS

        children = [
            child for child in children
            if _loop()._child_disposition_state(child) not in HANDLED_CHILD_DISPOSITIONS
        ]
        if claim_changed_reminder(tools._ctx, children):
            _absorb_budget = 160_000 if str(get_context_mode()).lower() == "max" else 60_000
            return format_subagent_absorption_message(
                children, parent_task_id=task_id, budget_chars=_absorb_budget,
                shown_whole=shown_child_readers(tools._ctx),
            )
    except Exception:
        log.debug("Failed to build subagent handoff reminder", exc_info=True)
    return ""


def _unread_review_updates(tool_ctx: Any, messages: List[Dict[str, Any]], *, selected: bool) -> Tuple[list, bool]:
    """Review answers settled since the mind's last read: the queue its final call left (drained here) and, on a
    ``finish_task`` final, rows that call's tool boundary appended after it (a prose final read earlier rows)."""
    from ouroboros import review_history_view as history

    queued: list = []
    try:
        if getattr(tool_ctx, "_pending_review_context", None):
            queued = history.review_context_updates(tool_ctx, messages=messages)
            tool_ctx._pending_review_context = {}
    except Exception:  # an unreadable history delivers as before
        log.debug("Failed to read review updates before delivery", exc_info=True)
    last = max((index for index, row in enumerate(messages) if row.get("role") == "assistant"), default=-1)
    keys = (history.REVIEW_HISTORY_MESSAGE_KEY, history.REVIEW_CONTEXT_INDEX_KEY)
    return queued, selected and any(key in row for row in messages[last + 1:] for key in keys)


def _effective_delivery_criteria(tool_ctx: Any) -> Any:
    """The initial full requirements, then Main's explicit current criteria."""
    if (existing := getattr(tool_ctx, "_delivery_effective_criteria", None)) is not None:
        return existing
    from ouroboros.review_evidence_sections import _accept_task_contract

    return {"task_contract": _accept_task_contract(tool_ctx),
            "owner_requirements": getattr(tool_ctx, "_owner_directives", []) or []}


def delivery_subject_projection(
    tool_ctx: Any, llm_trace: Dict[str, Any], full_answer: Optional[str] = None,
) -> Dict[str, Any]:
    """Stable review meaning, separate from the complete forensic source packet."""
    candidate = getattr(tool_ctx, "_delivery_candidate", None)
    text = full_answer if full_answer is not None else getattr(candidate, "full_text", "")
    return {
        "candidate_sha256": hashlib.sha256(str(text).encode("utf-8")).hexdigest(),
        "effective_criteria": _effective_delivery_criteria(tool_ctx),
        "material_evidence_fingerprint": delivery_evidence_fingerprint(tool_ctx, llm_trace),
    }


def delivery_subject_hash(
    tool_ctx: Any, llm_trace: Dict[str, Any], full_answer: Optional[str] = None, *, expected_fingerprint: str = "",
) -> str:
    projection = delivery_subject_projection(tool_ctx, llm_trace, full_answer)
    if expected_fingerprint and expected_fingerprint != projection["material_evidence_fingerprint"]:
        return ""  # the strict sample did not describe the candidate's evidence
    return hashlib.sha256(json.dumps(
        projection, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str,
    ).encode("utf-8")).hexdigest()


def apply_delivery_subject_decision(
    tools: ToolRegistry, ctx: _RoundLimitContext, llm_trace: Dict[str, Any], subject: Dict[str, Any],
) -> tuple[bool, str]:
    """Acknowledge ingress separately from expiring reviews or rebinding the retained answer's material."""
    from ouroboros.loop_completion_schema import acceptance_subject_error
    from ouroboros.loop_messages import acknowledge_acceptance_observation
    from ouroboros.tools.review_result import supersede_result_runs

    observed = getattr(tools._ctx, "_acceptance_observation", {})
    count = min(len(llm_trace.get("tool_calls") or []), int(observed.get("tool_count") or 0))
    defaults = getattr(tools._ctx, "_delivery_material_tool_indices", ())
    if error := acceptance_subject_error(subject, count, defaults):
        return False, error
    source = subject["owner_source_sha256"]
    ack = acknowledge_acceptance_observation(tools._ctx, source)
    if not ack:
        # The typed cause and its facts; what Main does next is Main's decision.
        return False, f"{ack.cause} {json.dumps(ack.facts, ensure_ascii=False, sort_keys=True, default=str)}"
    prior_criteria = _effective_delivery_criteria(tools._ctx)  # the earlier review's selector, before this nomination
    if (renominate := len(subject) > 1):
        criteria = subject.get("effective_criteria", prior_criteria)
        tools._ctx._delivery_effective_criteria = json.loads(json.dumps(criteria, ensure_ascii=False, default=str))
        tools._ctx._delivery_material_tool_indices = tuple(sorted(set(subject.get("material_tool_indices", defaults))))
    revision, fingerprint = _loop()._delivery_evidence_state(tools, ctx, llm_trace)
    if isinstance(candidate := getattr(tools._ctx, "_delivery_candidate", None), DeliveryCandidate):
        # A changed selector is known even during a gap; material-only supersession (#3304) needs two complete reads.
        selector_changed = renominate and (json.dumps(tools._ctx._delivery_effective_criteria, sort_keys=True, default=str)
                                           != json.dumps(prior_criteria, sort_keys=True, default=str)
                                           or tools._ctx._delivery_material_tool_indices != tuple(defaults))
        previous = candidate.evidence_fingerprint
        partial = previous.startswith(_PARTIAL_EVIDENCE_PREFIX) or fingerprint.startswith(_PARTIAL_EVIDENCE_PREFIX)
        if selector_changed or (previous and fingerprint and previous != fingerprint and not partial):
            supersede_result_runs(llm_trace, f"subject-{fingerprint[:16]}")  # changed material is a new review subject (#3304)
        # A repeat cannot bridge a partial read in either direction. A wholly unreadable new sample still binds UNKNOWN.
        if not renominate or (partial and fingerprint and not selector_changed):
            return True, ""
        candidate.effective_criteria, candidate.material_tool_indices = tools._ctx._delivery_effective_criteria, tools._ctx._delivery_material_tool_indices
        candidate.owner_source_sha256 = source
        candidate.evidence_revision, candidate.evidence_fingerprint = revision, fingerprint
        # Main may keep the complete answer while nominating a new review subject.
        if candidate.finalization_control == "owner_revision_required" or candidate.finalization_control.startswith("effect_revision_required"):
            candidate.finalization_control = "awaiting_control"
        _publish_delivery_candidate(tools, candidate, llm_trace)
    return True, ""


def delivery_evidence_fingerprint(
    tool_ctx: Any, llm_trace: Dict[str, Any], *, task_id: str = "",
    status_root: Any = None, root_task_id: str = "", effective_criteria: Any = None, allow_partial: bool = False,
) -> str:
    """Hash only answer-invalidating facts; partial evidence with unread decisions cannot name a review subject."""
    from ouroboros.loop_forced_finalization import observed_child_disposition
    from ouroboros.outcomes import read_context_verification_receipts
    from ouroboros.tools.join_ledger import _child_result_sha256

    metadata = getattr(tool_ctx, "task_metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    task_id = str(task_id or getattr(tool_ctx, "task_id", "") or "")
    root_task_id = str(root_task_id or metadata.get("root_task_id") or task_id)
    status_root = status_root or metadata.get("budget_drive_root") or getattr(tool_ctx, "budget_drive_root", None) or getattr(tool_ctx, "drive_root", None)
    direct = _loop()._load_direct_child_results(pathlib.Path(status_root), task_id, root_task_id) if status_root and task_id else []
    children = [
        {
            "task_id": str(child.get("task_id") or child.get("id") or ""),
            "status": str(child.get("status") or ""),
            "sha256": _child_result_sha256(child),
            "disposition": observed_child_disposition(child),
        }
        for child in direct
    ]
    partial = any(child["disposition"] is None for child in children)
    if partial and not allow_partial:
        raise OSError("Child result dispositions could not be read")
    receipt_root = getattr(tool_ctx, "drive_root", None) or status_root
    evidence = {
        "effective_criteria": (effective_criteria if effective_criteria is not None
                               else _effective_delivery_criteria(tool_ctx)),
        "material_tool_results": [
            {"index": index, **{key: call.get(key) for key in (
                "tool", "args", "status", "is_error", "result", "result_ref", "artifact_registered",
            )}}
            for index, call in enumerate(llm_trace.get("tool_calls") or [])
            if isinstance(call, dict) and index in getattr(tool_ctx, "_delivery_material_tool_indices", ())
        ],
        "tool_effects": reviewable_effect_projection(llm_trace),
        # A plan_task call is not a filesystem effect, but what it wrote and asked
        # changes whether a pre-plan answer is grounded.
        "plan_review_receipts": [
            {"index": index, "result": call.get("result"),
             **{key.removeprefix("plan_"): call.get(key) for key in (
                 "plan_effect", "plan_revision", "plan_open_objections", "plan_pending_asks")}}
            for index, call in enumerate(llm_trace.get("tool_calls") or [])
            if isinstance(call, dict) and call.get("plan_effect")
        ],
        "children": children,
        "verification_receipts": read_context_verification_receipts(
            tool_ctx, task_id, fallback_root=receipt_root,
        ),
        # Bind teardown's outputs and failures, which can arise outside a tool call,
        # so result review cannot judge the pre-teardown state.
        "service_finalization": finalization_evidence(llm_trace),
    }
    return (_PARTIAL_EVIDENCE_PREFIX if partial else "") + hashlib.sha256(json_dumps_utf8(
        evidence,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")).hexdigest()

def observed_delivery_evidence(tool_ctx: Any, llm_trace: Dict[str, Any], **bounds: Any) -> str:
    """Compare available facts without raising after retention; a gap grants no currency, total failure is ``""``."""
    try:
        return delivery_evidence_fingerprint(tool_ctx, llm_trace, allow_partial=True, **bounds)
    except Exception:
        log.debug("delivery evidence fingerprint unavailable; typed unknown", exc_info=True)
        return ""

def _delivery_evidence_state(tools: ToolRegistry, ctx: _RoundLimitContext, llm_trace: Dict[str, Any]) -> tuple[int, str]:
    """Return this comparison's fingerprint; only complete evidence advances the shared generation.
    A partial digest still detects changes to known facts. An outage alone is not a new generation (#1224)."""
    revision = int(getattr(tools._ctx, "_delivery_evidence_revision", 0) or 0)
    fingerprint = observed_delivery_evidence(
        tools._ctx, llm_trace, task_id=ctx.task_id, root_task_id=ctx.root_task_id,
        status_root=ctx.status_drive_root or ctx.drive_root or pathlib.Path(ctx.drive_logs).parent,
    )
    if (fingerprint and not fingerprint.startswith(_PARTIAL_EVIDENCE_PREFIX)
            and fingerprint != getattr(tools._ctx, "_delivery_evidence_fingerprint", "")):
        revision += 1
        tools._ctx._delivery_evidence_fingerprint = fingerprint
        tools._ctx._delivery_evidence_revision = revision
    return revision, fingerprint


def _unaccepted_delivery_binding(
    tools: ToolRegistry,
    candidate_hash: str,
) -> Dict[str, Any]:
    fence_value = str(
        getattr(tools._ctx, "_task_acceptance_sealed_fence_token", "")
        or "unsealed"
    )
    return {
        "candidate_sha256": candidate_hash,
        "evidence_revision": int(getattr(tools._ctx, "_delivery_evidence_revision", 0) or 0),
        "acceptance_status": "unaccepted",
        "authoritative": False,
        "panel_id": "",
        "binding_hash": "",
        "fence_hash": hashlib.sha256(fence_value.encode("utf-8")).hexdigest(),
    }


def _publish_delivery_candidate(
    tools: ToolRegistry,
    candidate: DeliveryCandidate,
    llm_trace: Dict[str, Any],
) -> None:
    """Publish subject/control facts; the complete answer remains loop-local."""
    from ouroboros.observability import redact_projection

    current = (int(getattr(tools._ctx, "_delivery_evidence_revision", 0) or 0),
               str(getattr(tools._ctx, "_delivery_evidence_fingerprint", "") or ""))
    subject = ""  # empty for unknown evidence or a subject the host could not compute
    if candidate.evidence_fingerprint:
        try:
            subject = delivery_subject_hash(tools._ctx, llm_trace, candidate.full_text,
                                            expected_fingerprint=candidate.evidence_fingerprint)
        except Exception:  # the host's own subject computation failed: published as unavailable, never as approved
            log.debug("delivery subject unavailable for the retained answer", exc_info=True)
    evidence_current = bool(subject) and not candidate.stale(*current)
    binding = dict(candidate.acceptance_binding)
    if not evidence_current and binding.get("authoritative"):
        binding = _unaccepted_delivery_binding(tools, candidate.content_sha256)
    llm_trace["delivery_candidate"] = {
        "content_sha256": candidate.content_sha256,
        "revision": candidate.revision,
        "evidence_revision": candidate.evidence_revision,
        "evidence_fingerprint": candidate.evidence_fingerprint,
        "evidence_current": evidence_current,
        "acceptance_binding": binding,
        "finalization_control": candidate.finalization_control,
        "control_episode_seen": candidate.control_episode_seen,
        "degraded": candidate.degraded,
        "degraded_reason": candidate.degraded_reason,
        "effective_criteria": redact_projection(candidate.effective_criteria).value,
        "material_tool_indices": list(candidate.material_tool_indices),
        "owner_source_sha256": candidate.owner_source_sha256,
        "owner_source_current": not _loop()._owner_generation_changed(tools._ctx),
        "subject_sha256": subject,
        **({} if subject else {"evidence_status": "unavailable"}),
    }


def _replace_delivery_candidate(
    tools: ToolRegistry,
    ctx: _RoundLimitContext,
    llm_trace: Dict[str, Any],
    full_text: str,
    *,
    control: str,
    model_text: Optional[str] = None,
    quiet: bool = False,
) -> DeliveryCandidate:
    # Selection, review and delivery hash the answer's own bytes. Redact only in derived logs and UI.
    model_text = full_text if model_text is None else model_text
    previous_candidate = getattr(tools._ctx, "_delivery_candidate", None)
    from ouroboros.loop_messages import acknowledge_acceptance_observation, owner_source_sha256

    observed = getattr(tools._ctx, "_acceptance_observation", {})
    if previous_candidate is None and observed.get("owner_source_sha256"):
        acknowledge_acceptance_observation(tools._ctx, observed["owner_source_sha256"])
    if getattr(tools._ctx, "_delivery_effective_criteria", None) is None:
        tools._ctx._delivery_effective_criteria = json.loads(json.dumps(
            _effective_delivery_criteria(tools._ctx), ensure_ascii=False, default=str,
        ))
    if (isinstance(previous_candidate, DeliveryCandidate) and previous_candidate.full_text == full_text
            # An unchanged repeat under the same (known or UNKNOWN) evidence stays that candidate.
            and _current_delivery_candidate(ctx, llm_trace) is previous_candidate):
        previous_candidate.finalization_control = control
        retained_author(tools._ctx, previous_candidate, fresh=control == "candidate", quiet=quiet)
        tools._ctx._delivery_control_required = False
        _publish_delivery_candidate(tools, previous_candidate, llm_trace)
        return previous_candidate
    # Retention never waits on the evidence read (#1224): unknown evidence keeps the answer.
    evidence_revision, evidence_fingerprint = _loop()._delivery_evidence_state(tools, ctx, llm_trace)
    content_hash = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
    revision = int(getattr(tools._ctx, "_delivery_candidate_revision", 0) or 0) + 1
    tools._ctx._delivery_candidate_revision = revision
    candidate = DeliveryCandidate(
        full_text=full_text,
        content_sha256=content_hash,
        revision=revision,
        evidence_revision=evidence_revision,
        evidence_fingerprint=evidence_fingerprint,
        acceptance_binding=_unaccepted_delivery_binding(tools, content_hash),
        finalization_control=control,
        model_text=model_text,
        control_episode_seen=bool(
            getattr(previous_candidate, "control_episode_seen", False)
        ),
        effective_criteria=tools._ctx._delivery_effective_criteria,
        material_tool_indices=tuple(getattr(tools._ctx, "_delivery_material_tool_indices", ())),
        # The source snapshot is not an acknowledgment. Legacy/direct callers
        # still need to distinguish a changed corpus from a current candidate.
        owner_source_sha256=str(getattr(tools._ctx, "_acceptance_ack_source_sha256", "") or owner_source_sha256(tools._ctx)),
    )
    tools._ctx._delivery_candidate = candidate
    retained_author(tools._ctx, candidate, fresh=control == "candidate", quiet=quiet)
    tools._ctx._delivery_control_required = False
    from ouroboros.tools.review_result import supersede_result_runs

    supersede_result_runs(llm_trace, f"candidate-{revision}")  # forced rails replace here too
    _publish_delivery_candidate(tools, candidate, llm_trace)
    return candidate


def _ensure_explicit_acceptance_binding(candidate: DeliveryCandidate) -> None:
    """Keep an exact historical binding, or state explicitly that none exists."""

    binding = dict(candidate.acceptance_binding or {})
    if binding.get("authoritative") is not True:
        binding.update({
            "acceptance_status": "unaccepted",
            "authoritative": False,
            "panel_id": "",
            "binding_hash": "",
        })
        binding.pop("review_evidence_revision", None)
    candidate.acceptance_binding = binding


def _forced_unaccepted_binding(
    tools: ToolRegistry,
    candidate: DeliveryCandidate,
    reason_code: str,
) -> Dict[str, Any]:
    """Bind a newly generated forced answer without borrowing an older verdict."""
    return {
        **_unaccepted_delivery_binding(tools, candidate.content_sha256),
        "degraded": True,
        "degraded_reason": reason_code,
    }


def _live_delivery_candidate(ctx: _RoundLimitContext) -> Optional[DeliveryCandidate]:
    tools = getattr(ctx, "tools", None)
    if tools is not None:
        candidate = getattr(tools._ctx, "_delivery_candidate", None)
        if isinstance(candidate, DeliveryCandidate):
            return candidate
    candidate = getattr(ctx, "delivery_candidate", None)
    return candidate if isinstance(candidate, DeliveryCandidate) else None


def _current_delivery_candidate(
    ctx: Optional[_RoundLimitContext],
    llm_trace: Dict[str, Any],
) -> Optional[DeliveryCandidate]:
    """Return a retained answer only after checking live answer-invalidating evidence."""

    candidate = _live_delivery_candidate(ctx)
    if candidate is None or getattr(ctx, "tools", None) is None or _loop()._owner_generation_changed(ctx.tools._ctx):
        return None
    evidence_revision, evidence_fingerprint = _loop()._delivery_evidence_state(
        ctx.tools, ctx, llm_trace,
    )
    return None if candidate.stale(evidence_revision, evidence_fingerprint) else candidate


def _degrade_retained_delivery_candidate(
    ctx: _RoundLimitContext,
    llm_trace: Dict[str, Any],
    candidate: DeliveryCandidate,
    *,
    control: str,
    reason_code: str,
) -> DeliveryCandidate:
    """Publish a current unchanged candidate while preserving its exact verdict binding."""

    candidate.degraded = True
    candidate.degraded_reason = reason_code
    candidate.finalization_control = control
    _ensure_explicit_acceptance_binding(candidate)
    tools = getattr(ctx, "tools", None)
    if tools is not None:
        _publish_delivery_candidate(tools, candidate, llm_trace)
    ctx.delivery_candidate = candidate
    return candidate


def _merge_finalization_trace(
    llm_trace: Dict[str, Any],
    returned_trace: Any,
) -> Dict[str, Any]:
    """Merge a forced-path trace without duplicating the live trace object."""

    if not isinstance(returned_trace, dict) or returned_trace is llm_trace:
        return llm_trace
    for key, value in returned_trace.items():
        if isinstance(value, list) and isinstance(llm_trace.get(key), list):
            for item in value:
                if item not in llm_trace[key]:
                    llm_trace[key].append(item)
        elif isinstance(value, dict) and isinstance(llm_trace.get(key), dict):
            llm_trace[key].update(value)
        else:
            llm_trace[key] = value
    return llm_trace


def _delivery_control_prompt(candidate: DeliveryCandidate, *, pending_review_choice: bool = False) -> str:
    """Selection is an author act, never a classifier over prose or its length."""
    return ("[DELIVERY_FINALIZATION_CONTROL]\n[SYSTEM NOTICE] The complete answer is retained as "
            + candidate.content_sha256 + ". Continue useful work or use the available completion tool "
            "to select complete answer bytes or this answer_sha256. action=finish delivers the selection unless "
            "the host holds it; action=stop with a rationale records unfinished work without cancelling children. "
            "Interim prose is activity, not a new completion selection."
            + (" Pending critics: choose pending_review=wait (default) or finish where permitted."
               if pending_review_choice else ""))


def hold_completion_response(content: Any, tools: ToolRegistry, ctx: Any, trace: dict,
                             *, response_start: int | None = None, selected: bool = False) -> None:
    """Keep each complete model row followed by host input, even on unchanged facts."""
    raw = _loop()._extract_plain_text_from_content(content)
    candidate = getattr(tools._ctx, "_delivery_candidate", None)
    private = private_control_body(tools, raw)
    row = {"role": "assistant", "content": raw}
    # Older gates may already have recorded this response before their host notice.
    # Never deduplicate against an earlier model round with identical answer bytes.
    recorded = row in ctx.messages[response_start:] if response_start is not None else ctx.messages[-1:] == [row]
    if not recorded:
        ctx.messages.append(row)
    tools._ctx._completion_held_sha256 = "" if private else hashlib.sha256(raw.encode("utf-8")).hexdigest()
    door = completion_schema(tools, getattr(ctx, "tool_schemas", None))
    notice = ("[SYSTEM NOTICE] " + ("Selected completion was held. Use " if selected else "No completion selection was made. Use ") + door +
              " to finish or stop, or continue work. Retained answer_sha256=" +
              str(getattr(candidate, "content_sha256", "")))
    if not private:
        notice += "; latest whole held response answer_sha256=" + tools._ctx._completion_held_sha256
    ctx.messages.append({"role": "user", "content": notice + "."})
    tools._ctx._completion_pair_appended = True
    tools._ctx._completion_pair_private = private
    if candidate is not None:
        candidate.control_episode_seen = True
        tools._ctx._delivery_control_required = True
        _publish_delivery_candidate(tools, candidate, trace)


def observe_completion_hold(tools: ToolRegistry, ctx: Any, origin: str, reason: str, subreason: str = "") -> None:
    """One diagnostic ``completion_held`` checkpoint, written by the branch that held a completion.

    ``origin`` is ``selection``, ``prose`` or ``resume``; ``reason``/``subreason`` are that
    branch's typed codes. The row names this attempt, execution and round and the candidate
    retained now (hash and revision, or null), never response or owner text, in the canonical
    events log that outlives a split execution drive. It decides nothing: a failure is only logged."""
    try:
        from ouroboros.preflight_receipts import canonical_data_root

        candidate = getattr(tools._ctx, "_delivery_candidate", None)
        retained = isinstance(candidate, DeliveryCandidate)
        root = canonical_data_root(tools._ctx)
        _loop()._emit_checkpoint_event(
            getattr(ctx, "event_queue", None), str(getattr(ctx, "task_id", "") or ""),
            root / "logs" if root is not None else getattr(ctx, "drive_logs", None),
            {"checkpoint_kind": "completion_held", "task_attempt": getattr(tools._ctx, "task_attempt", None),
             "execution_id": (getattr(ctx, "accumulated_usage", None) or {}).get("execution_id"),
             "round": getattr(ctx, "round_idx", None), "origin": origin, "reason": reason,
             "subreason": subreason or None, "answer_sha256": candidate.content_sha256 if retained else None,
             "candidate_revision": candidate.revision if retained else None})
    except Exception:
        log.warning("Completion hold of %s was not observed", getattr(ctx, "task_id", ""), exc_info=True)


def _hold_cause(tool_ctx: Any) -> str:
    """The typed cause a nudge or result review named for the hold it just made, read once."""
    cause, tool_ctx._completion_hold_cause = str(getattr(tool_ctx, "_completion_hold_cause", "") or ""), ""
    return cause


def completion_observation(ctx: Any, trace: dict) -> dict:
    """Freeze facts Main observed, before any sibling of its response executes: only what selection reads.
    Delivery evidence is read fresh by the delivery that needs it (``_delivery_evidence_state``)."""
    import copy
    from ouroboros.loop_messages import owner_source_sha256
    return {"subject": copy.deepcopy(getattr(ctx, "_acceptance_observation", {})),
            "model": (getattr(ctx, "_completion_observation", None) or {}).get("model"),  # until another reply answers
            "tool_count": len(trace.get("tool_calls") or []),
            "owner_source_sha256": owner_source_sha256(ctx),
            "owner_row_count": len(getattr(ctx, "_owner_directives", None) or ())}


def forced_completion_selection(parsed: Any, malformed: bool, candidate: Any, *, tool_ctx: Any = None,
                                envelope_keys: Tuple[str, ...] = (), messages: list | None = None,
                                held_sha256: str = "") -> tuple[dict | None, str | None, str]:
    """One forced completion request, from a native ``finish_task`` call or its serialized text:
    ``(request, selected text, "")`` or ``(None, None, error)``. Pure: finish_task's own contract
    (``completion_request``), the same byte selection and the silence rule of
    ``consume_completion_request``; nothing is staged, executed or acknowledged here."""
    from ouroboros.loop_messages import OWNER_REPLY_OWED_REFUSAL, owner_reply_owed
    from ouroboros.place_reply import _focus_turn, records_only_now
    from ouroboros.tools.control_runtime import completion_request

    if malformed or not isinstance(parsed, dict) or getattr(parsed, "duplicate_keys", set()):
        return None, None, "invalid_completion_request: one exact JSON object of finish_task arguments"
    request, error = completion_request(tool_ctx, {key: value for key, value in parsed.items() if key not in envelope_keys})
    if error:
        return None, None, "invalid_completion_request: " + error
    from ouroboros.loop_completion_schema import completion_offer_selection
    if (offer := completion_offer_selection(tool_ctx, request)) is not None:
        text, error = offer
        if not error:
            request["_requires_offered_source"] = True
    else:
        text, error = selected_completion_text(request, candidate, messages or [], held_sha256)
    if not error and tool_ctx is not None and (request.get("wake_silent") or (  # R3: silence, or a focus's record
            records_only_now(tool_ctx) and _focus_turn(getattr(tool_ctx, "task_metadata", None)))) and owner_reply_owed(tool_ctx):
        error = OWNER_REPLY_OWED_REFUSAL
    return (None, None, error) if error else (request, text, "")


def forced_completion_call(response_meta: dict, tool_schemas: Any) -> tuple[dict | None, str]:
    """A forced reply's one ``finish_task`` call (``{name, arguments}``) when that call offered the tool and the
    response is complete apart from it and a provider length cut (``forced_response_is_incomplete``), else
    ``None`` with why a present completion stays unadopted; nothing executes either way. The call, never its
    arguments, marks adoption: absent, malformed or cut arguments are a refused request, not a missing one."""
    from ouroboros.loop_llm_call import forced_response_is_incomplete

    calls = response_meta.get("reply_calls") or []
    names = [call.get("name") for call in calls]
    if "finish_task" not in names:
        return None, ""
    if names != ["finish_task"]:
        return None, "completion_beside_other_calls"
    if not any((schema.get("function") or {}).get("name") == "finish_task"
               for schema in tool_schemas or [] if isinstance(schema, dict)):
        return None, "completion_tool_not_offered"
    if forced_response_is_incomplete(response_meta, completion_request=True):
        return None, "completion_response_incomplete"
    return calls[0], ""


def record_forced_completion(trace: dict, tool_ctx: Any, response_meta: dict, *, native: Any,
                             unadopted: str) -> dict | None:
    """Type on the trace how a forced reply's completion request fared (``forced_completion_request``,
    beside the actual ``tool_call_count`` and the provider's length cut, ``response_cut``); return the request
    when it selected the bytes. A request in a reply that could not be adopted (the native reason, or one
    contained beside foreign calls) is not_adopted."""
    from ouroboros.loop_llm_call import forced_response_cut

    verdict = getattr(tool_ctx, "_forced_completion", None)
    if not unadopted and not isinstance(verdict, dict):
        return None
    blocked = unadopted or verdict.get("unadopted", "")
    reason, cut = blocked or verdict["error"], forced_response_cut(response_meta)
    ignored = None if reason else (verdict.get("request") or {}).get("ignored")
    trace["forced_completion_request"] = {
        "form": "native" if native is not None or unadopted else "text",
        "status": "not_adopted" if blocked else "refused" if reason else "selected",
        "tool_call_count": response_meta.get("tool_call_count"), **({"reason": reason} if reason else {}),
        **({"ignored": ignored} if ignored else {}), **({"response_cut": cut} if cut else {})}
    return None if reason else verdict["request"]


def carry_forced_selection(tool_ctx: Any, request: dict | None, candidate: Any, *, retained: bool = False) -> None:
    """A selected forced request's silence and its words' writers travel with its bytes (``forced_selection``).
    Fresh forced prose leaves no older selection or writer, even when it repeats the same bytes."""
    if candidate is not None:
        forced_selection(tool_ctx, request, candidate, retained=retained)
    if tool_ctx is not None:
        tool_ctx._completion_selected = request


def consume_completion_request(tools: ToolRegistry, ctx: Any, trace: dict, content: Any = None, *,
                               emit_progress=None) -> bool:
    """Resolve one staged author act after the full batch, using its original observation."""
    from ouroboros.tool_capabilities import completion_observation_calls
    from ouroboros.loop_messages import OWNER_REPLY_OWED_REFUSAL, owner_reply_owed, owner_source_sha256
    tool_ctx = tools._ctx
    request = getattr(tool_ctx, "_completion_request", None)
    if not isinstance(request, dict) or (request.get("reply_later") and content is None):
        return False
    if request.get("reply_later"):
        request = {**request, "answer": _loop()._extract_plain_text_from_content(content), "reply_later": False}
    observation = request.get("observation") or {}
    candidate = getattr(tool_ctx, "_delivery_candidate", None)
    calls = (trace.get("tool_calls") or [])[int(observation.get("tool_count") or 0):]
    from ouroboros.loop_completion_schema import completion_offer_selection, legacy_selection_error, offer_refused_answer
    offered = completion_offer_selection(tool_ctx, request)
    text, error = offered if offered is not None else selected_completion_text(
        request, candidate, ctx.messages, getattr(tool_ctx, "_completion_held_sha256", ""))
    error = legacy_selection_error(tool_ctx, request, text, calls) or error
    from ouroboros.place_reply import _focus_turn, records_only_now, riding_sends
    if ((request.get("wake_silent") or (records_only_now(tool_ctx) and _focus_turn(getattr(tool_ctx, "task_metadata", None))))
            and owner_reply_owed(tool_ctx)):  # R3: an explicit silence, or a focus's records-only finish
        if not (getattr(tool_ctx, "_schedule_door", None) and request.get("source") == "presence_finish"
                and tools.get_schema_by_name("send_user_message") is None):
            error = OWNER_REPLY_OWED_REFUSAL
    conflict = getattr(tool_ctx, "_completion_conflict", False)
    if conflict:
        error = "contradictory_completion_requests: select again after reading the completed batch"
    legacy_batch = conflict is None and schedule_report_ctx(tool_ctx)
    if conflict is None and any(call.get("tool") == "finish_task" or (legacy_batch and call.get("tool") == "presence_finish")
                                for call in calls if call.get("is_error")):
        # A legacy failed sibling may have contradicted the request or failed argument validation.
        error = ("completion_conflict_unknown: whether a failed completion request of this batch contradicted "
                 "this one is UNKNOWN (not recorded); select again after reading the completed batch")
    owner_changed = observation.get("owner_source_sha256") != owner_source_sha256(tool_ctx)
    offer_for_owner_change = bool(owner_changed and observation.get("owner_source_sha256")
                                  and error in {"", OWNER_REPLY_OWED_REFUSAL})
    if owner_changed:
        error = "owner_input_changed: consider the new owner input before selecting completion"
    unseen = completion_observation_calls(calls)
    riding = riding_sends(tool_ctx, calls)  # a queued send into the turn's own conversation rides with its finish
    tool_ctx._completion_riding_send, unseen = bool(riding), [call for call in unseen if call not in riding]
    subject, applied = request.get("acceptance_subject"), None
    if not error and subject is not None:
        previous = getattr(tool_ctx, "_acceptance_observation", {})
        tool_ctx._acceptance_observation = observation.get("subject", {})
        try:
            applied, error = apply_delivery_subject_decision(tools, ctx, trace, subject)
        finally:
            tool_ctx._acceptance_observation = previous
    if text is not None and not error:
        from ouroboros.delivery_facts import select_answer
        candidate = select_answer(tools, ctx, trace, text, request, emit_progress, draft=offered is not None)
        _loop()._latch_final_answer_marker(trace, "" if candidate.quiet else text)  # quiet words latch no fallback
    if not error and request["action"] == "finish" and unseen:
        error = "unobserved_tool_results: read the completed results before finishing: " + ", ".join(str(c.get("tool")) for c in unseen)
    tool_ctx._completion_request, tool_ctx._completion_conflict = None, False
    if error:
        reported = {k: v for k, v in request.items() if k not in {"_answer_route", "_drafted_by"}}
        trace.setdefault("completion_refusals", []).append({"reason": error, "request": reported})
        offer = offer_refused_answer(tool_ctx, request, text, error, conflict,
                                     source_moved=offer_for_owner_change and not unseen,
                                     subject_refused=applied is False and not unseen)
        ctx.messages.append({"role": "user", "content": "[SYSTEM NOTICE] Completion held: " + error + offer})
        if candidate is not None:
            _loop()._arm_delivery_control(tools, ctx, trace)
        _void_presence_completion(tool_ctx, ctx.messages)
        # A subject refusal is host prose; an acknowledgement outcome keeps its own durable row.
        observe_completion_hold(tools, ctx, "selection", "selection_refused",
                                "acceptance_subject" if applied is False else error.split(":", 1)[0])
        return False
    trace.pop("task_completion", None)
    tool_ctx._completion_selected, tool_ctx._completion_offered = request, None  # an accepted selection ends an offer
    if isinstance(getattr(tool_ctx, "_presence_completion", None), dict):
        tool_ctx._presence_completion["message"] = text
        tool_ctx._presence_forced_declaration = {"status": "missing", "reason": "completion has not passed the common finalization gates"}
    tool_ctx._acceptance_pending_review_choice = request.get("pending_review", "wait")
    return True


def _delivery_replace_required(candidate: DeliveryCandidate) -> bool:
    """Return whether a typed full replacement is mandatory for this control round."""
    return candidate.finalization_control.startswith(("effect_revision_required", "skill_revision_required"))


def _arm_delivery_control(
    tools: ToolRegistry,
    ctx: _RoundLimitContext,
    llm_trace: Dict[str, Any],
    *,
    control: str = "awaiting_control",
    skip_if_unchanged: bool = False,
) -> None:
    candidate = getattr(tools._ctx, "_delivery_candidate", None)
    if not isinstance(candidate, DeliveryCandidate):
        return
    _loop()._delivery_evidence_state(tools, ctx, llm_trace)
    candidate.finalization_control = control
    tools._ctx._delivery_control_required = True
    from ouroboros.tools.review_result import pending_review_choice_offered

    control_prompt = _delivery_control_prompt(
        candidate, pending_review_choice=pending_review_choice_offered(tools._ctx))
    # ``skip_if_unchanged`` is a repeated re-offer of the selection contract:
    # unchanged facts render identical bytes, so the
    # transcript's control history is not repeated, the way
    # ``prepare_acceptance_observation`` skips an unchanged observation. Every
    # other caller arms because something changed and always appends. ``slot``
    # keeps an already-sent tail row byte-frozen rather than rewritten (#906).
    latest = next((row for row in reversed(ctx.messages)
                   if _DELIVERY_CONTROL_MARKER in str(row.get("content") or "")), None)
    if not (skip_if_unchanged and latest is not None
            and control_prompt in str(latest.get("content") or "")):
        _loop()._append_or_merge_user_message(ctx.messages, control_prompt, slot=tools._ctx)
    candidate.control_episode_seen = True
    completion_schema(tools, getattr(ctx, "tool_schemas", None))
    from ouroboros.loop_messages import capture_acceptance_observation, acceptance_observation_prompt

    observed = capture_acceptance_observation(tools._ctx, llm_trace, getattr(ctx, "incoming_messages", None))
    if prompt := acceptance_observation_prompt(tools._ctx, observed):
        _loop()._append_or_merge_user_message(ctx.messages, prompt, slot=tools._ctx)
    _publish_delivery_candidate(tools, candidate, llm_trace)


def _hold_delivery_for_skill_action(
    tools: ToolRegistry,
    llm_trace: Dict[str, Any],
    *,
    control: str = _SKILL_ACTION_HOLD_CONTROL,
) -> None:
    """Retain the answer while an unresolved action gate requires a tool call.

    ``control`` names the open gate; it must stay within
    ``_DELIVERY_HOLD_CONTROLS`` so both hold readers recognize the state.
    """

    candidate = getattr(tools._ctx, "_delivery_candidate", None)
    if not isinstance(candidate, DeliveryCandidate):
        return
    candidate.finalization_control = control
    tools._ctx._delivery_control_required = True
    candidate.control_episode_seen = True
    _publish_delivery_candidate(tools, candidate, llm_trace)


class _ParsedObject(dict):
    """A parsed JSON object that remembers which of its keys were duplicated, and whether one of its
    own pairs, a repeated key's included, is the ``delivery_control`` key or an ``action`` of exactly
    finish/stop (``control_pair``)."""

    duplicate_keys: set
    has_duplicate_keys: bool
    control_pair: bool


def _parse_pairs(raw: str) -> Tuple[Any, bool]:
    """One linear JSON parse whose objects are ``_ParsedObject``: ``(payload, any key duplicated)``,
    ``(None, False)`` when the body is not JSON."""

    has_duplicate_keys = False

    def _unique_object(pairs: List[Tuple[str, Any]]) -> "_ParsedObject":
        nonlocal has_duplicate_keys
        result = _ParsedObject()
        result.duplicate_keys = set()
        result.control_pair = False
        for key, value in pairs:
            if key in result:
                result.duplicate_keys.add(key)
                has_duplicate_keys = True
            result[key] = value
            result.control_pair = result.control_pair or key == "delivery_control" or (
                key == "action" and value in ("finish", "stop"))
        return result

    try:
        return json.loads(raw, object_pairs_hook=_unique_object), has_duplicate_keys
    except (TypeError, ValueError, json.JSONDecodeError, RecursionError):
        # RecursionError: a degenerate deeply-nested blob (repetition-loop
        # model output) must classify as not-a-control, not crash the round.
        return None, False


def _parse_delivery_control_object(
    raw: str,
) -> tuple[Optional[Dict[str, Any]], bool]:
    """Parse a body while rejecting duplicates in a control envelope.

    The boolean preserves top-level protocol intent when duplicate keys made a
    recognizable control envelope invalid. Per-object metadata supports the
    stronger armed/action rails; an aggregate duplicate marker restores the
    forced armed malformed-body rule without widening history-gated parsing.
    """

    payload, has_duplicate_keys = _parse_pairs(raw)
    if not isinstance(payload, dict):
        return None, False
    payload.has_duplicate_keys = has_duplicate_keys
    duplicate_keys = getattr(payload, "duplicate_keys", set())
    if duplicate_keys:
        if "delivery_control" in payload:
            return None, True
        # Keep per-object duplicate metadata for stronger control rails while
        # stopping _parse_delivery_control_body from rescanning this whole body.
        return payload, False
    return payload if has_duplicate_keys else dict(payload), False


def _classify_parsed_delivery_control(
    parsed: Optional[Dict[str, Any]],
    duplicate_protocol_key: bool,
    embedded: bool, *, envelope_keys: Tuple[str, ...] = (),
) -> Tuple[str, str, str]:
    """Return ``(kind, replacement, error)``; ``envelope_keys`` are members an armed caller reads itself."""

    exact_error = "control must be one exact JSON object"
    if embedded:
        # A trailing prose-embedded object is a protocol ATTEMPT, never a valid
        # control: honoring it would leak the raw object or drop the prose half.
        return "embedded", "", exact_error
    if duplicate_protocol_key:
        return "invalid", "", exact_error
    if (
        isinstance(parsed, dict)
        and "full_answer" in getattr(parsed, "duplicate_keys", set())
    ):
        # Without a top-level verb this is not historical protocol, but an
        # already armed/action rail must retain the base malformed-control rule.
        return "rail_invalid", "", exact_error
    if not isinstance(parsed, dict) or "delivery_control" not in parsed:
        return "none", "", exact_error
    selected = str(parsed.get("delivery_control") or "")
    if "pending_review" in parsed and str(parsed.get("pending_review") or "").strip().lower() not in {"wait", "finish"}:
        return "invalid", "", 'pending_review must be "wait" or "finish"'
    keys = set(parsed) - {"acceptance_subject", "pending_review", *envelope_keys}
    if selected == "keep" and keys == {"delivery_control"}:
        return "keep", "", ""
    if selected == "replace" and keys == {"delivery_control", "full_answer"}:
        replacement = parsed.get("full_answer")
        if isinstance(replacement, str) and replacement.strip():
            return "replace", replacement, ""
        return "invalid", "", "replace requires a non-empty complete full_answer"
    return "invalid", "", exact_error


def _resolve_forced_delivery_control_body(
    raw: str,
    candidate: Optional[DeliveryCandidate],
    *,
    armed: bool, envelope_keys: Tuple[str, ...] = (), messages: list | None = None, held_sha256: str = "",
    tool_ctx: Any = None, native: bool = False,
) -> Tuple[str, bool, bool, bool, bool]:
    """Return text plus retained/degraded/consumed/replaced facts. ``native`` marks ``raw`` as the
    arguments of the reply's one ``finish_task`` call: a completion request whatever its shape, as is a body read with
    the ``relay_replies`` envelope (the offered relay return: refused without its action, never prose).
    With ``tool_ctx`` the request's verdict is left on ``tool_ctx._forced_completion``."""

    if not isinstance(candidate, DeliveryCandidate):
        candidate = None
    parsed, duplicate_protocol_key, embedded_protocol = _parse_delivery_control_body(raw if isinstance(raw, str) else "")
    if native or isinstance(parsed, dict) and ("action" in parsed or "relay_replies" in envelope_keys):
        request, text, error = forced_completion_selection(
            parsed, duplicate_protocol_key or embedded_protocol, candidate, tool_ctx=tool_ctx,
            envelope_keys=envelope_keys, messages=messages, held_sha256=held_sha256)
        if tool_ctx is not None:
            tool_ctx._forced_completion = {"request": request, "error": error}
        if error:
            return candidate.full_text if candidate else "", candidate is not None, True, True, False
        retained = (candidate is not None and not request.get("_requires_offered_source")
                    and request.get("answer_sha256") == candidate.content_sha256)
        return text, retained, False, True, not retained
    control_kind, replacement, _error = _classify_parsed_delivery_control(
        parsed, duplicate_protocol_key, embedded_protocol, envelope_keys=envelope_keys,
    )
    historical = bool(
        not armed
        and candidate is not None
        and candidate.control_episode_seen
        and control_kind in {"keep", "replace", "invalid", "embedded"}
    )
    if not armed and not historical:
        return raw, False, False, False, False
    if control_kind in {"keep", "replace", "invalid", "embedded"}:
        # Read old protocol privately; it no longer selects bytes or authorizes delivery.
        return (candidate.full_text if candidate else "", candidate is not None,
                candidate is None or control_kind in {"invalid", "embedded"}, True, False)
    from ouroboros.observability import strip_protocol_fence

    protocol_intent = (
        control_kind != "none"
        or (parsed is None and strip_protocol_fence(raw).startswith("{"))
        or bool(getattr(parsed, "has_duplicate_keys", False))
        or bool(envelope_keys and isinstance(parsed, dict) and set(parsed).intersection(envelope_keys))
    )
    if not protocol_intent:
        # Ordinary prose under an armed latch stands (a control object quoted
        # MID-prose is the disclosed residual).
        return raw, False, False, True, False
    retained = candidate is not None
    return candidate.full_text if retained else "", retained, True, True, False


def _array_wrapped_control(body: str) -> bool:
    """Whether a whole-body JSON array holds a control envelope as a DIRECT element: an object one of
    whose own pairs is the ``delivery_control`` key or an ``action`` of exactly finish/stop, so a
    repeated key cannot hide the verb. Never unwrapped or executed; nested data, strings quoting an
    envelope and other verbs stay ordinary JSON."""
    payload = _parse_pairs(body)[0] if body.startswith("[") else None
    return isinstance(payload, list) and any(getattr(item, "control_pair", False) for item in payload)


def _parse_delivery_control_body(
    raw: str,
) -> Tuple[Optional[Dict[str, Any]], bool, bool]:
    """Normalize a response body and locate its delivery-control object.

    Returns ``(parsed, duplicate_protocol_key, embedded)``. Normalization
    strips one whole-body markdown fence (shared with
    ``observability._is_delivery_control_payload``). ``embedded`` is True only
    when a protocol object sits in a container other than the one exact
    object: a balanced trailing JSON object carrying the ``delivery_control``
    key at the very END of surrounding prose, or a direct element of a
    whole-body JSON array (``_array_wrapped_control``) — a protocol attempt,
    never a valid control. A control object quoted MID-prose is NOT matched and
    stays prose (disclosed residual)."""
    from ouroboros.observability import strip_protocol_fence

    body = strip_protocol_fence(raw)
    parsed, duplicate_protocol_key = _parse_delivery_control_object(body)
    if duplicate_protocol_key or isinstance(parsed, dict):
        return parsed, duplicate_protocol_key, False
    if _array_wrapped_control(body):
        return None, False, True
    # Trailing scan: ONE O(n) string-aware pass over the body (fenced and
    # double-fenced tails peeled, duplicate keys flagged, RecursionError
    # degraded, bounded line-anchor retries after an unbalanced prose brace
    # or quote). The extractor is key-agnostic; the protocol judgment stays
    # HERE: only a trailing object carrying `delivery_control` at its top
    # level (or a duplicated protocol key) is an embedded protocol attempt.
    from ouroboros.utils import extract_trailing_json_object

    _prefix, tail_parsed, tail_duplicate = extract_trailing_json_object(
        body, duplicate_flag_keys=("delivery_control", "full_answer"),
    )
    if tail_duplicate:
        return None, True, True
    if isinstance(tail_parsed, dict) and "delivery_control" in tail_parsed:
        return tail_parsed, False, True
    return None, False, False


def selection_required(tools: ToolRegistry) -> bool:
    """New prose now owes an explicit selection: ``_resolve_delivery_control`` holds it instead of keeping it."""
    candidate = getattr(tools._ctx, "_delivery_candidate", None)
    return candidate is not None and bool(
        getattr(tools._ctx, "_delivery_control_required", False) or candidate.control_episode_seen
        or candidate.finalization_control in _DELIVERY_HOLD_CONTROLS or _delivery_replace_required(candidate))


def _resolve_delivery_control(content: Any, tools: ToolRegistry, ctx: Any, llm_trace: dict) -> tuple[str, str]:
    candidate = getattr(tools._ctx, "_delivery_candidate", None)
    raw = _loop()._extract_plain_text_from_content(content)
    if candidate is None:
        return "fresh", raw
    if not selection_required(tools):
        if candidate.finalization_control == "owner_revision_required":
            from ouroboros.loop_messages import acknowledge_acceptance_observation
            observed = getattr(tools._ctx, "_acceptance_observation", {})
            if observed.get("owner_source_sha256"):
                acknowledge_acceptance_observation(tools._ctx, observed["owner_source_sha256"])
        return "fresh", raw
    hold_completion_response(content, tools, ctx, llm_trace)
    return "retry", candidate.full_text


def _compose_delivery_suffix(full_text: str, suffix: str) -> str:
    """Join host-authored fallback text and its notice, without model authorship."""
    text, note = str(full_text or ""), str(suffix or "")
    return text if not note or text.endswith(note) else text + note


def _plan_review_only_awaited(llm_trace: Dict[str, Any]) -> bool:
    """The projected gate decision's typed fact: the open plan wave was merely awaited.

    The finalization notice and this fact read the SAME decision, so an only-awaited
    wave keeps its loud notice and is a gap, never a degradation of the task."""
    plan_gate = llm_trace.get("plan_gate", llm_trace.get("force_plan_decision"))
    return isinstance(plan_gate, dict) and plan_gate.get("review_only_awaited") is True


@timed_phase("admission_seal")
def _seal_admission_before_delivery(tools: ToolRegistry, limit_ctx: Any, llm_trace: Dict[str, Any]) -> bool:
    """Seal root admission at an author stop, right before delivery; False holds the answer.

    Only owner facts revise: a generation mismatch (also one seen locally while the transport
    was silent) or pending owner mail. A begin ``refused`` because the root is already ``sealed``
    is the worker's own lost ack; a pooled attempt refused ``stale_attempt`` lost its queue
    ownership and never publishes. Any other refusal, like ``unknown``, is the host's own state:
    delivered with ``admission_released=False`` (``supervisor_ack_unavailable`` keeps the cause)."""
    tool_ctx = tools._ctx
    from ouroboros.task_results import resolve_ctx_lineage
    if not resolve_ctx_lineage(tool_ctx, limit_ctx.task_id)["is_root_task"]:
        return True  # Local child completion has no authority to seal its parent's root.
    opened, _token = _loop()._begin_task_acceptance_fence(tool_ctx, limit_ctx.task_id)
    answer = opened and _loop()._end_task_acceptance_fence(tool_ctx, outcome="author_stop")
    own_seal = (opened.status, opened.reason) == ("refused", "sealed")
    if own_seal:
        answer = _loop()._end_task_acceptance_fence(tool_ctx, outcome="author_stop")
        own_seal = bool(answer)
    from ouroboros.loop_messages import _pending_owner_input_kinds

    # The wait for a silent supervisor is long enough for the owner to write: their mail is durable
    # before any generation moves, so the local mailbox is read once more before a gap delivers.
    superseded = answer.reason == "stale_attempt" and execution_kind(tool_ctx) == "pooled"  # lost its queue ownership
    gap = not answer and not own_seal and not superseded and not _pending_owner_input_kinds(tool_ctx)  # owner facts revise
    if getattr(tool_ctx, "_task_acceptance_fence_generation_mismatch", False) or not (answer or own_seal or gap):
        _loop()._release_for_owner_followup(tool_ctx, llm_trace)
        admission_lock = getattr(tool_ctx, "owner_message_admission_lock", None)
        admission_agent = getattr(tool_ctx, "owner_message_admission_agent", None)
        if admission_lock is not None and admission_agent is not None:
            with admission_lock:
                admission_agent._accepting_owner_messages = True
                follow_loop_admission(tool_ctx, True)
        _loop()._arm_delivery_control(tools, limit_ctx, llm_trace, control="owner_revision_required")
        return False
    if not answer and not own_seal:
        llm_trace.setdefault("review_decision", {})["admission_released"] = False
    return True


def _void_presence_completion(tool_ctx: Any, messages: list) -> None:
    completion = getattr(tool_ctx, "_presence_completion", None)
    if isinstance(completion, dict):
        from ouroboros.presence_context import presence_finish_not_accepted_note
        messages.append({"role": "user", "content": presence_finish_not_accepted_note(tool_ctx, completion)})
        tool_ctx._presence_completion, tool_ctx._presence_completion_accepted = None, False


def owed_repair(state: dict, candidate: Optional[DeliveryCandidate]) -> Optional[dict]:
    """A restored owed diagram repair (``mermaid_repair.pending_locator``): its writer's, for the offer it names."""
    locator, held = state["delivery"].get("_delivery_repair"), state["delivery"].get("_completion_held_sha256")
    own = isinstance(locator, dict) and candidate is not None and locator.get("task_id") == state.get("task_id")
    return locator if own and locator.get("sha256") == (held if locator.get("held") else candidate.content_sha256) else None


def resume_delivery_candidate(tools: ToolRegistry, working: dict, schemas: list) -> bool:
    """Restore completion tools and identify an interrupted finalization boundary."""
    ctx = tools._ctx
    candidate = getattr(ctx, "_delivery_candidate", None)
    if candidate is not None and getattr(ctx, "_delivery_repair", None) is not None:  # its repair's row shows first
        settle_repair(tools)  # what that row left, read once; unreadable, the first round reads it (nothing is sent)
    at_candidate = bool(working and candidate and (
        (working.get("working") or {}).get("boundary") == "candidate"
        or (working.get("resume_point") or {}).get("phase") == "candidate"
    ))
    new_id = working and working.get("task_id") != ctx.task_id
    if at_candidate and new_id and not candidate.quiet and not candidate.control_episode_seen:
        # The candidate save precedes the first reminder. Only this source execution's last
        # handover can owe a choice; trace also contains earlier executions' history.
        rows = (working.get("usage") or {}).get("authoring_handovers") or []
        selected = (working.get("delivery") or {}).get("_completion_selected") or {}
        if selected.get("action") == "stop" or (rows and rows[-1].get("status") in {"pending", "incomplete"}):
            hold_completion_response(candidate.full_text, tools, ctx, ctx._execution_trace)
    if getattr(ctx, "_delivery_control_required", False):
        completion_schema(tools, schemas)
        if new_id and candidate and not candidate.quiet:
            return False  # A new ID keeps the held candidate but must make its own selection.
    return at_candidate


def _prepare_delivery_candidate(content: Any, tools: ToolRegistry, limit_ctx: Any, llm_trace: dict,
                                *, explicit: bool, resumed: bool, repair_step: Optional[str] = None,
                                kept: bool = False) -> tuple[bool, Any]:
    """Select/save prose before gates; recovery, and a ``kept`` answer as its diagram repair left it, retain their old
    evidence binding. With ``repair_step`` it is ready only once saved, its repair row named (``pending_locator``)."""
    control = "retained" if resumed else "fresh"
    if not (resumed or explicit):
        control, content = _loop()._resolve_delivery_control(content, tools, limit_ctx, llm_trace)
    if control == "retry":
        return False, content
    _loop()._project_child_result_dispositions(limit_ctx, llm_trace)
    held = getattr(tools._ctx, "_delivery_candidate", None)
    quiet_held = not explicit and getattr(held, "quiet", False)  # replaced even by empty prose, never published
    quiet = answer_quiet(tools, explicit=explicit)  # read before this answer replaces the one it may inherit from
    if resumed and quiet_held:
        return False, content  # a quiet selection lost with its execution id is chosen again
    fresh = control == "fresh" and (explicit or str(content or "").strip() or quiet_held)
    same = kept and isinstance(held, DeliveryCandidate) and held.full_text == str(content or "")
    candidate = held if not fresh or (explicit and held is not None) or same else _replace_delivery_candidate(
        tools, limit_ctx, llm_trace, str(content or ""), control="candidate", quiet=quiet)
    if isinstance(candidate, DeliveryCandidate):
        if fresh:
            from ouroboros.mermaid_repair import pending_locator
            candidate.finalization_control = "candidate"
            tools._ctx._delivery_repair = pending_locator(tools._ctx, repair_step, candidate.content_sha256)
        candidate.quiet = quiet
        content = candidate.full_text
    saved = (fresh or resumed) and working_checkpoint.save_or_log(limit_ctx, "candidate")  # survives an interruption
    if repair_step is not None and not saved:  # no diagram repair waits on an unsaved answer
        tools._ctx._delivery_repair = None
        return False, content
    return True, content


def _restored_riding_send(ctx: Any, trace: Dict[str, Any]) -> bool | None:
    """Read the restored selection's batch; an unknown past send is not a new one."""
    from ouroboros.place_reply import restored_riding_send
    selected = getattr(ctx, "_completion_selected", None)
    if not isinstance(selected, dict):
        return False
    calls = (trace.get("tool_calls") or [])[int((selected.get("observation") or {}).get("tool_count") or 0):]
    return restored_riding_send(ctx, calls)


def _no_tool_final_answer(
    content: Any,
    limit_ctx: _RoundLimitContext,
    llm_trace: Dict[str, Any],
    tools: ToolRegistry,
    incoming_messages: queue.Queue,
    owner_msg_seen: set,
    emit_progress: Callable[[str], None],
    *, explicit_candidate: bool = False, resume_candidate: bool = False, kept_candidate: bool = False,
) -> Optional[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """Run the no-tool finalization gates; ``None`` requests another model round."""
    messages = limit_ctx.messages
    from ouroboros.loop_forced_finalization import child_disposition_notice
    from ouroboros.loop_messages import transcript_growth_signature, work_reply_finish_hold
    before, response_start = transcript_growth_signature(messages), len(messages)
    origin = "resume" if resume_candidate else "selection" if explicit_candidate else "prose"
    # A tool-less response carries nothing that rides. A restored answer whose checkpoint predates its saved send fact
    # reads it again from its restored trace: a recorded send still rides once; otherwise a records-only place returns
    # its note once.
    if origin == "prose":
        tools._ctx._completion_riding_send = False
    elif origin == "resume" and getattr(tools._ctx, "_completion_riding_send", None) is None:
        tools._ctx._completion_riding_send = _restored_riding_send(tools._ctx, llm_trace)

    def held(reason: str, subreason: str = ""):
        if transcript_growth_signature(messages) != before:
            _void_presence_completion(tools._ctx, messages)
        observe_completion_hold(tools, limit_ctx, origin, reason, subreason)
        return None
    # Each wait-free segment reads its children once; they may advance between segments (services stop, review, drain).
    with finalization_child_scope():
        prior = getattr(tools._ctx, "_delivery_candidate", None)
        was_noted = noted(prior)
        ready, content = _prepare_delivery_candidate(content, tools, limit_ctx, llm_trace, explicit=explicit_candidate,
                                                     resumed=resume_candidate, kept=kept_candidate)
        if not ready and resume_candidate:
            return held("quiet_selection_lost")
        if ready:
            show_replaced_answer(prior, was_noted, getattr(tools._ctx, "_delivery_candidate", None), emit_progress,
                                 llm_trace)

        stopping = ready and (getattr(tools._ctx, "_completion_selected", None) or {}).get("action") == "stop"
        if not stopping:
            if ready and work_reply_finish_hold(tools, messages, str(content or "")):  # an open Reply is answered first
                return held("work_reply_open")
            if ready and _loop()._enforce_plan_gate(
                str(content or ""), messages, tools, llm_trace, emit_progress,
            ):
                return held("plan_gate")
            handoff_msg = _loop()._compute_subagent_handoff(tools, limit_ctx.drive_root, limit_ctx.task_id, content)
            if handoff_msg:  # the pre-delivery notice rides the same door: one door, one return
                notice = _loop()._claim_pre_delivery_notice(tools, limit_ctx.drive_root, limit_ctx.task_id, llm_trace)
                if ready and content and content.strip():
                    messages.append({"role": "assistant", "content": content})
                from ouroboros.child_result_handoff import CHILD_HANDOFF_KIND, stage_whole_children
                gap = child_disposition_notice(llm_trace, limit_ctx.task_id)
                _loop()._append_or_merge_user_message(messages, f"[SYSTEM REMINDER]\n{handoff_msg}"
                                                      + "".join(f"\n\n{line}" for line in (gap, notice) if line),
                                                      slot=tools._ctx, kind=CHILD_HANDOFF_KIND)
                stage_whole_children(tools._ctx, getattr(handoff_msg, "complete_children", ()), messages[-1:])
                note = "Subagent handoff status refreshed before final response." + (
                    " Pre-delivery facts shown with it." if notice else "")
                if not getattr(tools._ctx, "_nanny_route_dispatched", False):  # no nanny line in the owner's chat
                    emit_progress(note)
                llm_trace["reasoning_notes"].append(note)
                _note_delivery_facts(tools, limit_ctx, llm_trace)
                return held("subagent_handoff", (_hold_cause(tools._ctx) or "pre_delivery_notice") if notice else "")
            if not ready:  # child news is delivered even while selection remains owed
                return held("selection_required")
            from ouroboros.owner_hurry import latched
            # The mind reads its review before it decides (owner 11.10); the rows themselves are the news.
            review_rows, review_present = ([], False) if resume_candidate or latched(tools._ctx) else (
                _unread_review_updates(tools._ctx, messages, selected=explicit_candidate))
            if review_rows or review_present:
                if content and content.strip() and not explicit_candidate:  # a selection is already its own row
                    messages.append({"role": "assistant", "content": content})
                messages.extend(review_rows)
                emit_progress("Review answers that arrived before delivery were shown first.")
                _loop()._arm_delivery_control(tools, limit_ctx, llm_trace)
                tools._ctx._completion_pair_appended = bool(explicit_candidate)
                return held("review_update")
            if _loop()._maybe_inject_finalization_nudges(
                tools, limit_ctx.drive_root, limit_ctx.task_id, llm_trace, content, messages, emit_progress,
                **({"restored": True} if resume_candidate else {}),
            ):
                cause = _hold_cause(tools._ctx)
                if cause == "skill_not_finalized":
                    _hold_delivery_for_skill_action(tools, llm_trace)
                elif cause == "authoring_handover":
                    _hold_delivery_for_skill_action(tools, llm_trace, control=_AUTHORING_HANDOVER_HOLD_CONTROL)
                elif cause in ("pre_delivery_notice", "red_check_notice"):
                    _note_delivery_facts(tools, limit_ctx, llm_trace)
                else:
                    _loop()._arm_delivery_control(tools, limit_ctx, llm_trace)
                return held("finalization_nudge", cause)

    # Declared service outputs and teardown failures are evidence of the result:
    # finalize them before its review and, when that changes evidence,
    # require one replacement answer bound to the new revision (idempotent helper).
    service_exit_ctx = _loop()._LoopExitContext(
        tools=tools,
        drive_root=limit_ctx.drive_root,
        task_id=limit_ctx.task_id,
        event_queue=limit_ctx.event_queue,
        drive_logs=limit_ctx.drive_logs,
        accumulated_usage=limit_ctx.accumulated_usage,
        llm_trace=llm_trace,
    )
    services_finalized = _loop()._finalize_task_services(service_exit_ctx)
    with finalization_child_scope():  # the stopped services' facts, up to the result review
        if services_finalized and not stopping:
            evidence_revision, evidence_fingerprint = _loop()._delivery_evidence_state(tools, limit_ctx, llm_trace)
            candidate = getattr(tools._ctx, "_delivery_candidate", None)
            if (isinstance(candidate, DeliveryCandidate)
                    and candidate.stale(evidence_revision, evidence_fingerprint)):
                if content and str(content).strip():
                    messages.append({"role": "assistant", "content": str(content)})
                llm_trace["reasoning_notes"].append(
                    "Task services were finalized before delivery; the complete answer must bind the resulting evidence."
                )
                _loop()._disclose_service_finalization(limit_ctx, llm_trace)
                _loop()._arm_delivery_control(tools, limit_ctx, llm_trace)
                return held("service_evidence_changed")

        _loop()._project_child_result_dispositions(limit_ctx, llm_trace)
        # No plan gate decided a stop: its disclosure reads the plan now, never an earlier hold's view.
        plan_suffix = (_loop()._plan_gate_disclosure(tools._ctx, llm_trace, author_stop=True) if stopping
                       else _loop()._plan_gate_disclosure(tools._ctx, llm_trace))
        if isinstance(candidate := getattr(tools._ctx, "_delivery_candidate", None), DeliveryCandidate):
            content = candidate.full_text

    shown_review: list = []  # what was put before the mind: a hold that only waits is told from an outcome shown

    def _hold_for_review(text: str) -> None:
        shown_review.append(text)
        if content and str(content).strip():
            messages.append({"role": "assistant", "content": str(content)})
        _loop()._append_or_merge_user_message(messages, text)
        emit_progress("Result review outcome shown before delivery.")
        llm_trace["reasoning_notes"].append("Result review outcome shown before delivery.")

    from ouroboros.tools.review_result import record_review_decision, result_review_at_delivery

    if stopping:  # an explicit stop delivers unfinished work: no review is bought for it, and the record says why
        record_review_decision(llm_trace, "author_stop", ctx=tools._ctx)
    if not stopping and result_review_at_delivery(tools._ctx, content or "", llm_trace, _hold_for_review):
        cause = _hold_cause(tools._ctx)
        note_shown_review(tools, limit_ctx, llm_trace, shown_review)
        return held("result_review", cause)
    candidate = getattr(tools._ctx, "_delivery_candidate", None)

    # Close delivery under the same lock as routing, then drain once. A follow-up
    # either forces another round or is rejected after the fence, never stranded.
    admission_lock = getattr(tools._ctx, "owner_message_admission_lock", None)
    admission_agent = getattr(tools._ctx, "owner_message_admission_agent", None)

    def solving_again(release_seal: bool = False) -> None:
        """A hold after this close returns the author to its loop, whose mail it reads again: what it reads,
        it accepts, locally and in a remote Host's view, until its next final closes. An owner follow-up
        to a sealed task releases the seal first, under the same lock."""
        if admission_lock is not None and admission_agent is not None:
            with admission_lock:
                if release_seal:
                    _loop()._release_for_owner_followup(tools._ctx, llm_trace, admission_locked=True)
                if (getattr(admission_agent, "_busy", False)
                        and str(getattr(admission_agent, "_current_task_id", "") or "") == limit_ctx.task_id):
                    admission_agent._accepting_owner_messages = True
                    follow_loop_admission(tools._ctx, True)

    def mark_owner_revision(sealed: bool = False) -> None:  # the retained answer needs a revision round
        if isinstance(candidate, DeliveryCandidate):
            candidate.finalization_control = "owner_revision_required"
            tools._ctx._delivery_control_required = bool(candidate.control_episode_seen or sealed)
            if candidate.control_episode_seen or sealed:
                _loop()._arm_delivery_control(tools, limit_ctx, llm_trace, control="owner_revision_required")

    admitted = admission_lock is not None and admission_agent is not None

    def owner_input():  # close admission, drain once: False lets the answer go on, anything else is this exit's return
        before_directives = len(getattr(tools._ctx, "_owner_directives", []) or [])
        sealed = bool(getattr(tools._ctx, "_task_acceptance_sealed_fence_token", None))
        provisional_assistant = {"role": "assistant", "content": content} if content else None
        if provisional_assistant is not None:
            messages.append(provisional_assistant)
        with timed_phase("admission_wait") as acquired, admission_lock if admitted else nullcontext():
            acquired()
            with timed_phase("admission_close"):
                if admitted:
                    admission_agent._accepting_owner_messages = False
                    follow_loop_admission(tools._ctx, False)  # a remote Host's view closes before the drain reads
                post_controls = _loop()._drain_incoming_messages(
                    messages, incoming_messages, limit_ctx.drive_root, limit_ctx.task_id,
                    limit_ctx.event_queue, owner_msg_seen, owner_ctx=tools._ctx, defer_content_ack=True,
                )
        if len(getattr(tools._ctx, "_owner_directives", []) or []) > before_directives:
            solving_again(release_seal=sealed)
            if sealed:
                emit_progress("An owner follow-up reopened the sealed task; Main decides about the retained answer.")
            mark_owner_revision(sealed)
            return held("owner_followup")
        if post_controls.get("owner_carried_addressed"):  # my human's row for this work, read by no round yet:
            solving_again()  # one round reads it; corpus, acknowledgement hash and seal are untouched
            mark_owner_revision()
            return held("owner_followup", "owner_carried")
        if provisional_assistant is not None and messages[-1] is provisional_assistant:
            messages.pop()
        if post_controls.get("finalize_now"):
            text, usage, forced_trace = _loop()._maybe_early_finalize(limit_ctx, tools, post_controls)
            _merge_finalization_trace(llm_trace, forced_trace)
            return text, usage, llm_trace
        from supervisor.owner_stop import presence_stop_now
        if presence_stop_now(tools._ctx):  # Stop now met this Presence answer: kept on the row, never sent
            from ouroboros.loop_round_limits import _handle_direct_turn_hard_stop
            text, usage, forced_trace = _handle_direct_turn_hard_stop(limit_ctx)
            _merge_finalization_trace(llm_trace, forced_trace)
            return text, usage, llm_trace
        if post_controls.get("files_decided") or not stopping and (  # a stop waits for my human's files alone
                post_controls.get("agent_note") or extension_late_result.owed_letter(tools._ctx)):
            solving_again()  # context only; never release an owner seal or change the owner corpus
            return held("agent_note")
        from ouroboros.place_intake import reopen_for_place_mail
        if not stopping and reopen_for_place_mail(tools._ctx, post_controls):
            return held("place_mail")  # keep the answer; the accepted place context gets a model round
        return False

    if admitted and (out := owner_input()) is not False:
        return out

    if not stopping:  # a Pause is waited out before the fresh pass, so a warm wait never keeps an earlier child sample
        from ouroboros.delegate_resume import selected_answer_context
        selected, waited = selected_answer_context(limit_ctx)
        if waited and (out := owner_input()) is not False:  # my human may have written under the Pause
            return out
    # A separate fresh pass after projection, review, the drain and any Pause; its child evidence owns terminal facts.
    with finalization_child_scope():
        evidence_revision, evidence_fingerprint = _loop()._delivery_evidence_state(tools, limit_ctx, llm_trace)
        candidate = getattr(tools._ctx, "_delivery_candidate", None)
        if not stopping and isinstance(candidate, DeliveryCandidate) and candidate.stale(evidence_revision, evidence_fingerprint):
            incomplete = not evidence_fingerprint or evidence_fingerprint.startswith(_PARTIAL_EVIDENCE_PREFIX)
            if candidate.full_text:
                messages.append({"role": "assistant", "content": candidate.full_text})
            llm_trace["reasoning_notes"].append(
                "Delivery evidence cannot be fully verified; restate the complete answer with the gap."
                if incomplete else "Delivery evidence changed after the answer was retained; a complete replacement answer is required.")
            from ouroboros.delivery_facts import evidence_notice_control
            _loop()._arm_delivery_control(tools, limit_ctx, llm_trace,
                                          control=evidence_notice_control(evidence_revision, evidence_fingerprint))
            solving_again()
            return held("evidence_changed", "unverifiable" if incomplete else "")
        _loop()._project_child_result_dispositions(limit_ctx, llm_trace)
        orphan = _loop()._forced_orphan_note(limit_ctx, include_terminal=False)
        gap = child_disposition_notice(llm_trace, limit_ctx.task_id)
        if isinstance(candidate, DeliveryCandidate):
            _publish_delivery_candidate(tools, candidate, llm_trace)
            content = candidate.full_text
    from ouroboros.place_reply import accept_focus_completion, prepare_focus_reply, refusal_facts
    if stopping:
        request = tools._ctx._completion_selected
        record_stopped_completion(llm_trace, request, candidate)
        if not _seal_admission_before_delivery(tools, limit_ctx, llm_trace):
            return held("admission_seal")
    noted_before = getattr(tools._ctx, "_records_only_noted", False)
    allowed, refusal = prepare_focus_reply(tools._ctx, str(content or ""), quiet=bool(getattr(candidate, "quiet", False)))
    if not allowed:  # the flag returns with the host facts the mind decides on: destination, its own sends, silence
        note = getattr(tools._ctx, "_records_only_noted", False) and not noted_before
        # The words the note asks it to send, once: a selection is already its own row, and a drain's provisional row
        # stays when mail arrived after it (``owner_input``).
        kept = next((row for row in reversed(messages[response_start:]) if row.get("role") == "assistant"), {})
        if note and str(content or "").strip() and not explicit_candidate and kept.get("content") != content:
            messages.append({"role": "assistant", "content": content})
        messages.append({"role": "user", "content": refusal + refusal_facts(tools._ctx)})
        if note:
            _note_delivery_facts(tools, limit_ctx, llm_trace, line="")  # the record note is one-shot: the next answer stands
        else:
            _loop()._arm_delivery_control(tools, limit_ctx, llm_trace)
        solving_again()
        return held("focus_reply_refused")
    # Only the exit the focus door let through states its suffixes; every hold stamps nothing (#5749, #5754). The plan
    # flag types the clause the notice states, as the forced rails do (one degraded_reason slot cannot hold it beside
    # an unsettled child); the marks go on the live candidate and on the trace its fresh pass just published.
    set_terminal_plan_review_open(limit_ctx.accumulated_usage, plan_suffix)
    set_terminal_host_notice(limit_ctx.accumulated_usage, plan_suffix, orphan, gap)
    if isinstance(candidate, DeliveryCandidate) and (not candidate.degraded or candidate.degraded_reason in _SUFFIX_MARKS):
        mark = ("host_child_status_suffix" if orphan else  # other owners' degradation marks are preserved
                "plan_review_advisory" if plan_suffix and not _plan_review_only_awaited(llm_trace) else "")
        candidate.degraded, candidate.degraded_reason = bool(mark), mark
        llm_trace["delivery_candidate"].update(degraded=bool(mark), degraded_reason=mark)
    accept_focus_completion(tools._ctx, limit_ctx.accumulated_usage, _loop().TERMINAL_ORIGIN_MODEL_FINAL)
    if isinstance(letter := getattr(tools._ctx, "_letter_reply", None), dict):  # what this final gives a letter's sender
        limit_ctx.accumulated_usage.update(peer_reply=letter, terminal_origin=_loop().TERMINAL_ORIGIN_MODEL_FINAL)
    if getattr(candidate, "quiet", False) or getattr(tools._ctx, "_focus_record_only", False):  # a wake's silent or a focus's records-only finish
        limit_ctx.accumulated_usage.update(wake_silent=True, terminal_origin=_loop().TERMINAL_ORIGIN_MODEL_FINAL)
    accepted_completion(tools._ctx, limit_ctx.accumulated_usage)
    from ouroboros.swarm_receipt import retain_comparison
    retain_comparison(tools._ctx)
    accept_handover_selection(tools._ctx, llm_trace)
    tools._ctx._selected_answer_context = None if stopping else selected
    return _loop()._handle_text_response(str(content or ""), llm_trace, limit_ctx.accumulated_usage)


def finish_completed_stop(tools: ToolRegistry, ctx: Any, emit_progress: Any,
                          budget_remaining: float | None, ceiling: Any) -> Any:
    """Publish an already-authored stop without buying a wrap-up or parking for funds."""
    request = getattr(tools._ctx, "_completion_request", None)
    if not isinstance(request, dict) or not consume_completion_request(tools, ctx, ctx.llm_trace,
                                                                       emit_progress=emit_progress):
        return None
    if request.get("action") != "stop":
        return None
    controls = _loop()._drain_incoming_messages(ctx.messages, ctx.incoming_messages, ctx.drive_root,
        ctx.task_id, ctx.event_queue, ctx.owner_msg_seen, owner_ctx=tools._ctx, defer_content_ack=True)
    from ouroboros.loop_messages import owner_source_sha256
    from ouroboros.deadline_utils import dispatch_window_remaining_sec
    if request["observation"].get("owner_source_sha256") != owner_source_sha256(tools._ctx):
        tools._ctx._completion_selected = None
        _loop()._arm_delivery_control(tools, ctx, ctx.llm_trace, control="owner_revision_required")
        observe_completion_hold(tools, ctx, "selection", "owner_input_changed")
        return None
    if controls.get("owner_carried_addressed"):  # a carried row for this work: one round reads it; the hash stands
        tools._ctx._completion_selected = None
        observe_completion_hold(tools, ctx, "selection", "owner_carried")
        return None
    reason = str(controls.get("finalize_now") or "").splitlines()
    cause = reason[0].strip() if reason else ""
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN, presence_stop_now
    # Stop now (a direct turn's control, a Presence turn's open intent) keeps this stop, unsent, before
    # a hard rail below could publish it without the ordinary admission's read.
    if cause == REASON_OWNER_STOPPED_DIRECT_TURN or presence_stop_now(tools._ctx):
        from ouroboros.loop_round_limits import _handle_direct_turn_hard_stop
        return _handle_direct_turn_hard_stop(ctx)
    waiter = getattr(tools._ctx, "model_wait_context", None)
    hard = waiter.control_reason() if waiter is not None else ""
    if not cause and hard in {"absolute_ceiling", "execution_deadline"}:
        cause = "deadline_local" if hard == "execution_deadline" else "finalization_grace"
    remaining = dispatch_window_remaining_sec(deadline_ts=getattr(ctx, "deadline_ts", None))
    if not cause and remaining is not None and remaining <= 0:
        cause = "deadline_local"
    if not cause and ctx.max_rounds is not None and ctx.round_idx > ctx.max_rounds:
        cause = "round_limit"
    from ouroboros.loop_budget import authored_completion_budget_exhausted
    if not cause and authored_completion_budget_exhausted(ctx, budget_remaining, ceiling):
        cause = "budget_exhausted"
    if cause:
        _loop()._finalize_forced_services(ctx, ctx.llm_trace)
        ctx.accumulated_usage.update(execution_status="failed", reason_code=cause)
        return _loop()._forced_fallback_result(ctx, ctx.llm_trace, tools._ctx._delivery_candidate.full_text,
            cause, source="authored_stop_at_hard_rail")
    if controls.get("files_decided"):  # my human's files, decided by this drain and met by no rail: a round reads them
        from ouroboros.loop_completion_schema import hold_selection_for_context
        return hold_selection_for_context(tools, ctx, origin="selection")  # None, as every hold below
    result = _loop()._no_tool_final_answer(tools._ctx._delivery_candidate.full_text, ctx, ctx.llm_trace,
        tools, ctx.incoming_messages, ctx.owner_msg_seen, emit_progress, explicit_candidate=True)
    if result is None:  # held, as _finalize_loop_candidate's holds: only a later model round may select it again
        tools._ctx._completion_selected = tools._ctx._presence_completion = None
    return result
