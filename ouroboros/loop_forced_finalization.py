"""Forced finalization of a task that ran out of road: orphan notes, child claims
and the absorption gate, swarm-action enforcement,
forced services and owner-directive drain, the one forced model call, stale and
fallback candidates and the forced final answer.

A forced rail makes one model call on the task's own messages and tool schemas,
executes no general tool and buys no repair call: a sole ``finish_task`` call or
its JSON-text request (which may carry exact open ``work_reply`` returns: they go out
even when it selects a retained answer a late Reply made stale, never past a refused
request, a preamble or Stop) is resolved purely, and a provider length cut after a
whole request is disclosed beside it, not refused; a reply asking for any other tool
is a preamble and falls back to the retained or host text. A second call answers
only owner directives that arrived during the first. A configured API child's
standing timeout repeat (#1886) and a saved round still awaiting a usable answer buy no forced call.

Every rail records through ``_record_forced_finalization``; a rail runs no result
review (its outcome says what ended the task). A task's direct children and their
disposition state are read through ``tools/join_ledger``, the owner of child dispositions.
Extracted from loop.py (v7 L-B split); loop.py re-exports every name."""

from __future__ import annotations

import hashlib
import logging
import pathlib
import queue

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple
from ouroboros import delivery_seal
from ouroboros.attachment_access import answer_by_forced, observe_forced_answer
from ouroboros.chat_chain import written_out  # as the loop writes the short row ids of an ordinary answer out
from ouroboros.deadline_utils import owner_deadline_exhausted
from ouroboros.finalization_timing import finalization_child_scope
from ouroboros._usage_wait import receiver_abandonable
from ouroboros.loop_llm_call import (
    CODEX_CONTENT_POLICY_DENIED, HOST_DISPATCH_WITHHELD, TIMEOUT_REPEAT_KEY, forced_response_cut,
    forced_response_is_incomplete,
    forced_response_parts, timeout_repeat_blocked,
)
from ouroboros.llm_substitution import (
    UnrelievedOverflow, UnrepairedRequestParameter, recap_parameter_failure, recap_parameter_predicate,
)
from ouroboros.loop_nudges import accept_handover_selection, accept_preserved_handover_stop
from ouroboros.model_wait import ModelWaitInterrupted
from ouroboros.outcomes import REASON_DELIVERY_CONTROL_DEGRADED, REASON_OWNER_REQUESTED_FINALIZATION
from ouroboros.task_pacing import ForcedCandidateUnaffordable as ForcedCandidateUnaffordable
from ouroboros.task_finalization import (
    TERMINAL_ORIGIN_HOST_NOTICE, TERMINAL_ORIGIN_HOST_SALVAGE, TERMINAL_ORIGIN_MODEL_FINAL, schedule_report_ctx,
    set_terminal_host_notice, set_terminal_plan_review_open,
)
from ouroboros.tools.join_ledger import _child_disposition_state, _load_direct_child_results  # noqa: F401 -- loop re-exports both
from ouroboros.tools.join_ledger import _child_result_sha256
from ouroboros.tools.registry import ToolRegistry
from ouroboros.tools.service_stop import finalization_evidence
from ouroboros.transport_custody import legacy_resume_send, legacy_transport_round, round_provider_outcome_unknown
from ouroboros.usage_accounting import BillingAuthorityUnavailable, BudgetExceeded, ControlAuthorityUnavailable, PhysicalAttemptPreconditionFailed
from ouroboros.utils import json_dumps_utf8
from ouroboros.window_learning import forced_refresh_predicate

if TYPE_CHECKING:  # annotation-only names; lazy under future annotations, never imported at runtime
    from ouroboros.loop_delivery import DeliveryCandidate
    from ouroboros.loop_round_limits import _RoundLimitContext


log = logging.getLogger("ouroboros.loop")


def _loop():
    """Resolve shared names at call time so patches to the loop facade apply."""
    from ouroboros import loop

    return loop


def _direct_child_results(ctx: _RoundLimitContext) -> list[Dict[str, Any]]:
    """Read this node's direct children from the existing task-status authority."""

    if not getattr(ctx, "task_id", None):
        return []
    root = getattr(ctx, "status_drive_root", None) or getattr(ctx, "drive_root", None) or pathlib.Path(ctx.drive_logs).parent
    return _loop()._load_direct_child_results(pathlib.Path(root), ctx.task_id, str(getattr(ctx, "root_task_id", "") or ctx.task_id))


# Child states that need no further author disposition before this task finishes.
HANDLED_CHILD_DISPOSITIONS = frozenset({
    "integrated", "irrelevant", "deferred", "discarded", "cancelled",
})


def observed_child_disposition(child: dict) -> str | None:
    """A read gap proves neither no decision nor cancellation-based disposal."""
    return (None if child.get("child_result_disposition_read_status") == "unavailable"
            else _loop()._child_disposition_state(child))


def _project_child_result_dispositions(
    ctx: _RoundLimitContext,
    llm_trace: Dict[str, Any],
) -> None:
    """Expose a compact exact-hash projection for the outcome reducers."""

    try:
        from ouroboros.task_status import FINAL_STATUSES

        current, undecided, unavailable = [], [], []
        for child in _loop()._direct_child_results(ctx):
            task_id, disposition = str(child.get("task_id") or child.get("id") or ""), observed_child_disposition(child)
            if disposition is None:
                unavailable.append(task_id)
            elif not disposition and str(child.get("status") or "").strip().lower() in FINAL_STATUSES:
                undecided.append(task_id)  # finished, no decision: a detail
            elif disposition in {"integrated", "irrelevant", "deferred"}:
                current.append(dict(child_task_id=task_id, disposition=disposition, child_result_sha256=_child_result_sha256(child)))
        deferred = sum(row["disposition"] == "deferred" for row in current)
        llm_trace["child_result_dispositions"] = {
            "current": current, "deferred_count": deferred if deferred or not unavailable else None,
            "undecided": undecided[:20], **({"unavailable": unavailable} if unavailable else {}),
        }
    except Exception:
        llm_trace["child_result_dispositions"] = {"current": [], "deferred_count": None, "unavailable": True}


def child_disposition_notice(trace: dict, task_id: str) -> str:
    if not (unavailable := trace.get("child_result_dispositions", {}).get("unavailable")):
        return ""
    suffix = f": {', '.join(unavailable[:10])}" if isinstance(unavailable, list) else ""
    if isinstance(unavailable, list) and len(unavailable) > 10:
        suffix += (f' (+{len(unavailable) - 10} more; query_data(op="json", kind="task_result", '
                   f'ids=["{task_id}"], select="trace_refs.child_result_dispositions.unavailable"))')
    return f"⚠️ The host could not verify child result decisions{suffix}."


@finalization_child_scope()
def _record_forced_finalization(
    ctx: _RoundLimitContext,
    llm_trace: Dict[str, Any],
    *,
    reason_code: str,
    source: str,
    candidate: Optional[DeliveryCandidate],
) -> None:
    _loop()._project_child_result_dispositions(ctx, llm_trace)  # forced exit bypasses the normal gate; use this pass after refresh.
    if (gap := child_disposition_notice(llm_trace, ctx.task_id)) and gap not in (notice := str(ctx.accumulated_usage.get("terminal_host_notice") or "")):
        set_terminal_host_notice(ctx.accumulated_usage, notice, gap)
    # Shared terminal recorder for the model's forced answer and the no-spend fallback.
    ctx.accumulated_usage.setdefault("terminal_origin", TERMINAL_ORIGIN_HOST_NOTICE)
    for key in ("wake_summary", "wake_summary_own", "fold_read", "about_work_task_id", "settled_messages"):  # Only the accepting exit publishes the author's
        ctx.accumulated_usage.pop(key, None)  # sentence, with the attempt that staged it and what it folds into it.
    # Every rail returns this candidate's bytes. A wake's quiet selection stays
    # internal here too (the pipeline publishes only the host's outcome notice);
    # an ordinary replacement or the host's own fallback text is speech.
    tools = getattr(ctx, "tools", None)  # the task's facts live on its tool context, never on the round limits
    tools_ctx = getattr(tools, "_ctx", None)
    for _flag in ("owner_message_sent", "main_message_sent", "main_message_sent_latest"):  # as the accepting exit: a run that spoke is never quiet
        if getattr(tools_ctx, f"_{_flag}", False): ctx.accumulated_usage[_flag] = True
    if getattr(candidate, "quiet", False):
        ctx.accumulated_usage.update(wake_silent=True, terminal_origin=TERMINAL_ORIGIN_MODEL_FINAL)
    elif schedule_report_ctx(tools_ctx):
        ctx.accumulated_usage["wake_silent"] = True  # an older schedule's report is a record before selection too
    else:
        ctx.accumulated_usage.pop("wake_silent", None)
    binding = dict(candidate.acceptance_binding or {}) if candidate is not None else {}
    current_revision = int(getattr(tools_ctx, "_delivery_evidence_revision", 0) or 0)
    published = llm_trace.get("delivery_candidate") or {}
    llm_trace["forced_finalization"] = {
        "reason_code": reason_code,
        "source": source,
        "degraded": True,
        "candidate_sha256": candidate.content_sha256 if candidate is not None else "",
        "candidate_revision": candidate.revision if candidate is not None else None,
        "evidence_revision": candidate.evidence_revision if candidate is not None else None,
        "current_evidence_revision": current_revision,
        "evidence_current": bool(
            candidate is not None
            and published.get("evidence_current") is True and not (gap or binding.get("stale_evidence"))
            and published.get("revision") == candidate.revision
        ),
    }
    # A standing timeout repeat's facts ride every forced terminal, whichever rail ended the round.
    _project_timeout_repeat(ctx.accumulated_usage, llm_trace, str(ctx.task_id or ""))


def _project_timeout_repeat(usage: Dict[str, Any], llm_trace: Dict[str, Any], task_id: str) -> None:
    """A standing timeout record on a terminal (#1886): its typed facts in the trace (``trace_refs``)
    and the parent's notice beside the answer, inside the result identity. Idempotent."""
    if not isinstance(usage.get(TIMEOUT_REPEAT_KEY), dict):
        return
    llm_trace["timeout_repeat"] = dict(usage[TIMEOUT_REPEAT_KEY])
    notice, current = _timeout_repeat_notice(usage, task_id), str(usage.get("terminal_host_notice") or "")
    if notice not in current:
        set_terminal_host_notice(usage, current, notice)


def _timeout_repeat_notice(usage: Dict[str, Any], task_id: str) -> str:
    """Parent-facing facts over the first timeout and repeat's physical/call ids.
    Custody and response receipts distinguish failure from pre-send refusal.
    The result retains facts and exact sources after drive GC. No cost figures:
    late settlement changes neither this notice nor the child's result identity.
    """
    record = usage.get(TIMEOUT_REPEAT_KEY) or {}
    last = record.get("repeat") or usage.get("_last_llm_failure") or {}
    first, kind = record.get("first") or {}, str(usage.get("_last_llm_error_kind") or "")

    def refs(row: Dict[str, Any]) -> str:
        ids = [f"{label} {row[key]}" for key, label in (("physical_attempt_id", "attempt"), ("generation_id", "generation"))
               if row.get(key)]
        return f" ({', '.join(ids)})" if ids else ""

    same = bool(first.get("llm_call_id")) and last.get("llm_call_id") == first.get("llm_call_id")
    new = bool(last.get("llm_call_id")) and not same
    if record.get("state") == "dispatched":
        repeat = f"The one repeat has a dispatch record{refs(last)} but no confirmed provider outcome (UNKNOWN)."
    elif kind == "provider_outcome_unknown" or (new and (last.get("response_ref") or last.get("attempt_custody_state")
                                                       in ("dispatched", "unresolved", "settled"))):
        outcome = ("has no confirmed provider outcome" if kind == "provider_outcome_unknown"
                   else f"failed as {last.get('failure_code') or kind or 'an unrecorded class'}")
        repeat = f"It was repeated once on the same model; the repeat {outcome}{refs(last) if new else ''}."
    else:  # never dispatched: the loop ceiling, the deadline (its sleep or dispatch gate), a forced rail or a pre-send refusal
        from ouroboros.outcomes import BEST_EFFORT_REASON_CODES

        rail = str(usage.get("reason_code") or "")
        forced_rail = rail in BEST_EFFORT_REASON_CODES  # it ended the round before the repeat could go
        restored = record.get("recovered") and record.get("state") == "granted" and record.get("max_ask")
        cause = (last["error"] if last.get("failure_code") in {"timeout_repeat_changed", "work_finished"} else  # ``exact_repeat_admission``
                 "this call's retry budget was already spent" if record.get("budget_spent") else
                 "owner requested finalization" if rail == "owner_requested_finalization" else
                 "the task deadline left no room" if kind == "deadline_exhausted" or rail in {"deadline_local", "finalization_grace"}
                 or same and not (forced_rail or restored) else rail if forced_rail else
                 "it continued from its working checkpoint, where the Max it had asked for is prepared anew, so the "
                 "request that timed out cannot be resent" if restored else last.get("failure_code") or kind or "unrecorded")
        repeat = f"The one same-model repeat it earned was not sent ({cause})."
    code = first.get("status_code")
    status = f"status {code}" if isinstance(code, int) and code >= 400 else "typed as a timeout"
    return (f"Stream timeout: the provider ended this child's reply with an explicit timeout ({status}) after the "
            f"model had started answering{refs(first)}. {repeat} No further request or summary was sent. Partial "
            "output of these attempts was not adopted as an answer, and no partial tool call ran. Each attempt keeps "
            "its own cost record; retained failure facts and source refs: query_data(op=\"json\", kind=\"task_result\", "
            f"ids=[\"{task_id}\"], select=\"trace_refs\") (trace_refs.timeout_repeat). "
            "The parent task decides what follows.")


def _forced_orphan_note(ctx: _RoundLimitContext, *, include_terminal: bool = True) -> str:
    """List possibly orphaned child work from host facts, never inferred from prose.

    Ordinary finalization reports live children; on a forced rail a finished child's
    output may also have gone unseen. A terminal row already delivered to this chat
    is not repeated unless a claimed disposition failed to bind. For live children
    with unread decisions, report liveness and disclose the gap. Never raises."""
    try:
        from ouroboros.project_dialogue import canonical_task_summary_reached_chat
        from ouroboros.task_status import FINAL_STATUSES

        children = [(c, observed_child_disposition(c)) for c in _loop()._direct_child_results(ctx)]
        claimed = _loop()._claimed_child_dispositions(ctx) if any(state == "" for _, state in children) else {}
        # The chat this note is about to be read in. Every settled task has a
        # receipt, so only the receipt's own chat can say whether THIS reader
        # already saw the child's terminal row; without it the note stays whole.
        tools_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
        note_chat_id = getattr(tools_ctx, "current_chat_id", None)

        def _include_in_note(c: Dict[str, Any], state: str | None) -> bool:
            live = str(c.get("status") or "").strip().lower() not in FINAL_STATUSES
            if state is None:  # disclose observed liveness separately from the missing decision
                return live
            if state in HANDLED_CHILD_DISPOSITIONS or (
                canonical_task_summary_reached_chat(c, note_chat_id)
                and str(c.get("task_id") or c.get("id") or "") not in claimed
            ):
                # This reader already has the child's own terminal row, so it was
                # not orphaned SILENTLY and naming it here tells one event twice.
                # A durable fact of the child's, never a scan of chat text. The
                # claimed-but-unbound case stays: that row says the child
                # finished, never that the parent's disposition failed to bind.
                return False
            # completed children were already surfaced via the reminder
            return include_terminal or live

        unsettled = [(c, state) for c, state in children if _include_in_note(c, state)]
        deferred = [(c, state) for c, state in children if state == "deferred"]

        def _label(c: Dict[str, Any], state: str | None) -> str:
            tid = str(c.get("task_id") or c.get("id") or "?")
            st = str(c.get("status") or "unknown").strip().lower()
            held = st not in FINAL_STATUSES and (c.get("project_admission_hold") or
                                                (c.get("current_stop") or {}).get("state") == "held")
            lifecycle = f"{st}, held" if held else st
            # W2: a child whose latest decision row no longer binds the current
            # result was read and decided — say that, not "unread" (the row
            # exists, the binding did not). Only for children left UNDECIDED:
            # a carried disposition is no failed binding.
            if state is None:
                return f"{tid} [{lifecycle}; disposition unavailable]"
            claim = claimed.get(tid) if state == "" else None
            if claim is not None:
                disposition, row_sha = claim
                if _child_result_sha256(c) != row_sha:
                    detail = (
                        f"{disposition} recorded for an EARLIER result hash; the current "
                        "result is not bound — re-inspect and re-submit the current hash"
                    )
                else:
                    detail = (
                        f"{disposition} recorded for this exact result hash but not carried "
                        "by this round's disposition projection — re-submit to close it"
                    )
                return f"{tid} [{lifecycle}; {detail}]"
            terminal = str(c.get("child_status") or "").strip().lower()
            if terminal and terminal != st:
                return f"{tid} [{lifecycle}; terminal_result={terminal}]"
            return f"{tid} [{lifecycle}]"

        notes: list[str] = []
        if unsettled:
            listed = "; ".join(_label(c, state) for c, state in unsettled[:10])
            more = f" (+{len(unsettled) - 10} more)" if len(unsettled) > 10 else ""
            lead = "finalized under a hard limit with" if include_terminal else "finalized with"
            states = ("with unresolved or unavailable dispositions" if any(state is None for _, state in unsettled)
                      else "not explicitly absorbed or discarded")
            detail = ("unfinished children may be incomplete; finished ones (completed, failed or cancelled) may be UNREAD"
                      if include_terminal else "unfinished at finalization")
            notes.append(
                f"\n\n⚠️ NOTE: {lead} {len(unsettled)} child task(s) {states} — {detail}: {listed}{more}. "
                "Inspect with get_task_result(<id>) / peek_task(<id>)."
            )
        if deferred:
            listed = "; ".join(_label(c, state) for c, state in deferred[:10])
            more = f" (+{len(deferred) - 10} more)" if len(deferred) > 10 else ""
            notes.append(
                f"\n\n⚠️ DEFERRED CHILD RESULTS: {listed}{more}. These exact results were "
                "explicitly deferred, so this answer is degraded/best-effort rather than clean solved."
            )
        return "".join(notes)
    except Exception:
        return ""


def _claimed_child_dispositions(ctx: _RoundLimitContext) -> Dict[str, tuple]:
    """task_id -> (disposition, row_sha) from THIS parent's latest blackboard
    decision rows (W2). Consulted only for children the disposition projection
    left undecided: a row that exists but no longer binds is audit evidence of a
    claimed-but-failed disposition write, and the forced orphan note must say so
    instead of calling the child unread. Pure read, never raises."""
    try:
        from ouroboros.task_tree_ledger import CHILD_RESULT_DISPOSITION_TYPE, tree_ledger_rows

        status_root = (
            getattr(ctx, "status_drive_root", None)
            or getattr(ctx, "drive_root", None)
        )
        root_id = str(getattr(ctx, "root_task_id", "") or getattr(ctx, "task_id", "") or "")
        parent_id = str(getattr(ctx, "task_id", "") or "")
        if status_root is None or not root_id or not parent_id:
            return {}
        claims: Dict[str, tuple] = {}
        for row in tree_ledger_rows(root_id, data_root=pathlib.Path(status_root)):
            payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
            if (
                str(row.get("kind") or "") == "decision"
                and str(payload.get("type") or "") == CHILD_RESULT_DISPOSITION_TYPE
                and str(row.get("task_id") or "") == parent_id
                and str(payload.get("child_task_id") or "")
            ):
                # Later rows win: the ledger is append-only and the newest decision
                # is the one whose failure to bind is worth naming.
                claims[str(payload["child_task_id"])] = (
                    str(payload.get("disposition") or ""),
                    str(payload.get("child_result_sha256") or ""),
                )
        return claims
    except Exception:
        return {}


def _undecided_children_listing(children: list[Dict[str, Any]], *, whole: bool = False) -> str:
    """Display child identities; keep an earlier read gap whole in the retained prompt."""

    return "; ".join(
        f"{c.get('task_id') or c.get('id') or '?'} [{c.get('status') or 'unknown'}] "
        f"sha256={_child_result_sha256(c)}"
        for c in (children if whole else children[:10])
    )


def _enforce_plan_gate(
    content: str,
    messages: List[Dict[str, Any]],
    tools: ToolRegistry,
    llm_trace: Dict[str, Any],
    emit_progress: Callable[[str], None],
) -> bool:
    """Hold normal finalization while the plan record cannot be read (the one hold left).

    Every other gate transition reaches the mind by its own route and buys no round: each
    settled answer arrives as typed review history at the next tool boundary or round, or
    before delivery (``loop_delivery._unread_review_updates``), a rail release rides the
    forced prompt's typed facts, and objections and withdrawals are the mind's own
    ``plan_task`` results."""

    decision = _loop()._plan_gate_decision(tools._ctx, llm_trace)
    if decision.get("required"):
        llm_trace["plan_gate"] = decision
    else:  # the projection the outcome reads is THIS answer's gate: an earlier hold's never outlives it
        for stale in ("plan_gate", "force_plan_decision"):
            llm_trace.pop(stale, None)
    if decision.get("allow"):
        return False
    if content.strip():
        messages.append({"role": "assistant", "content": content})
    reminder = _loop()._plan_gate_reminder(decision)
    _loop()._append_or_merge_user_message(messages, reminder)
    llm_trace["reasoning_notes"].append(reminder)
    emit_progress("Plan-review action required before final response.")
    return True


_FORCED_BEST_EFFORT_TAIL = (
    "Produce your best final answer now from the verified work so far; clearly "
    "mark anything unverified or incomplete. An honest best-effort result is the "
    "expected outcome here, not a failure."
)


_FACTS_LEAD = (
    "Typed facts this task already records about this finalization. They stay recorded "
    "whether or not you mention them; your own answer is where they are said, in your own "
    "words — this block is data, not wording to reuse."
)


def _plan_gate_facts(decision: Dict[str, Any]) -> str:
    """One ``key=value`` line for an open plan-review gate, built from the decision
    dict's own typed fields (never ``plan_review_disclosure``'s owner-facing English:
    BIBLE P5/P6 — the host does not put a template in the mind's mouth).

    Only fields that do NOT depend on ``hard_rail`` are emitted, so the same line is
    true on the normal rail and on every forced rail."""
    if not decision.get("required"):
        return ""
    objections, pending = decision.get("open_objections") or [], decision.get("pending_asks") or []
    status = str(decision.get("status") or "")
    if not objections and not pending and status != "unreadable":
        return ""
    parts = ["plan_review_open=true", f"plan_gate_status={status}",
             f"plan_open_objections={len(objections)}", f"plan_pending_asks={len(pending)}"]
    if decision.get("decision_authority"):
        parts.append(f"decision_authority={decision['decision_authority']}")
    if decision.get("unreadable"):
        parts.append("plan_record_unreadable=true")
    return " ".join(parts)


def _forced_state_facts(ctx: _RoundLimitContext, llm_trace: Dict[str, Any], observed: str = "") -> str:
    """Hand the ONE forced model call the same limitations this rail will record beside
    its answer — as typed facts, not as the owner-facing notice.

    Never raises: a forced answer outranks its own annotation."""
    try:
        tools_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
        # The plan now (a projection an earlier held answer left may name an objection withdrawn since);
        # without a tool context to read it from, only that projection remains.
        projected = llm_trace.get("plan_gate", llm_trace.get("force_plan_decision"))
        decision = (_loop()._plan_gate_decision(tools_ctx, llm_trace) if tools_ctx is not None
                    else projected if isinstance(projected, dict) else {})
        lines = [line for line in (_plan_gate_facts(decision),) if line]
        try:
            children = [(c, observed_child_disposition(c)) for c in _loop()._direct_child_results(ctx)]
        except Exception:
            log.debug("Forced child listing unavailable", exc_info=True)
            lines.append("children_unavailable=true")
        else:
            for state, label in (("", "undecided"), ("deferred", "deferred"), (None, "disposition_unavailable")):
                if selected := [c for c, observed in children if observed == state]:
                    lines.append(f"children_{label}={len(selected)}: {_undecided_children_listing(selected, whole=state is None)}")
        candidate = _loop()._live_delivery_candidate(ctx)
        current = observed or str(getattr(tools_ctx, "_delivery_evidence_fingerprint", "") or "")
        if (candidate is not None and current and candidate.evidence_fingerprint
                and candidate.evidence_fingerprint != current):
            lines.append("retained_answer_differs_from_last_evidence_fingerprint=true")
        if not lines:
            return ""
        return "\n\n[TASK_STATE_FACTS]\n" + _FACTS_LEAD + "\n" + "\n".join(lines)
    except Exception:
        log.debug("Forced task-state facts unavailable", exc_info=True)
        return ""


def _plan_for_acting_route(plan: Any, ctx: _RoundLimitContext, effort: Optional[str] = None) -> bool:
    """Whether Main's plan names the forced call's role, model, locality, account and current API."""
    from ouroboros.compatible_profiles import forced_plan_account_matches
    from ouroboros.loop_routes import request_fit_current
    from ouroboros.model_slots import acting_model_role

    model, local = str(getattr(ctx, "active_model", "") or ""), bool(getattr(ctx, "active_use_local", False))
    owner = getattr(getattr(ctx, "tools", None), "_ctx", None)
    role = acting_model_role(owner, model_role=getattr(ctx, "model_role", ""))
    return (plan is not None and str(getattr(plan, "model", "") or "") == model
            and (str(getattr(plan, "provider", "") or "") == "local") == local
            and (not role or getattr(plan, "model_role", "") == role)
            and request_fit_current(plan, model, local, effort) and forced_plan_account_matches(plan, owner, ctx))


def _bind_forced_route(ctx: _RoundLimitContext) -> bool:
    """Fit the acting route before a forced candidate is priced or sent. A route a cold restore fitted for the next
    ordinary round (another model, role, locality or effort) is not consumed. On failure another route's plan stays
    unmeasured, and a matching one measures the acting effort (``_forced_physical_context``). True when fitted or made
    plain here: a pause saves the work's own tools, and work after an unsent candidate goes on in its own view (``own_view``)."""
    from ouroboros.loop_routes import ordinary_view
    from ouroboros.window_learning import overfills

    tools = getattr(ctx, "tools", None)
    tools_ctx = getattr(tools, "_ctx", None)
    plan = getattr(tools_ctx, "context_fit_plan", None)
    if restored := getattr(plan, "first_contact_normal", None) is not None:  # Wrap up before a hint's first send
        plan = ordinary_view(plan, tools_ctx, ctx.messages)  # is priced and sent plain: no gate here checks its scope
    mode = getattr(tools_ctx, "active_context_mode", None)
    if plan is None or _plan_for_acting_route(plan, ctx, ctx.active_effort) and not overfills(ctx, plan, mode):
        return restored
    try:
        from ouroboros.owner_wait import _conversation_account
        from ouroboros.task_pacing import forced_fit_binding

        role, account = forced_fit_binding(tools_ctx, ctx, plan)
        schemas = list(getattr(ctx, "tool_schemas", None) or [])
        _loop()._rebind_context_fit_plan(
            plan, tools, ctx.messages, model=ctx.active_model, use_local=ctx.active_use_local,
            tool_schemas=schemas, model_role=role, credential_profile_id=str(account) if account is not None else None,
            model_route=_conversation_account(tools_ctx, ctx.messages, role, account), route_is_preference=True,
            **({"load_window_binding": binding} if (binding := getattr(tools_ctx, "_restored_native_load_window", None)) else {}),
            start_mode=mode, reasoning_effort=ctx.active_effort, long_to_nano=True)
        ctx.own_view, ctx.tool_schemas = (plan, mode, own := getattr(ctx, "tool_schemas", None)), schemas or own  # priced and sent with the tools of its form
    except Exception:
        log.debug("Forced rail kept the restored plan of another route", exc_info=True)
        return restored
    return True


@finalization_child_scope()
def _prepare_forced_prompt(
    ctx: _RoundLimitContext, prompt: str, llm_trace: Dict[str, Any],
) -> str:
    _bind_forced_route(ctx)
    _loop()._drain_forced_owner_directives(ctx, llm_trace)
    evidence = _loop()._finalize_forced_services(ctx, llm_trace)
    tools_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    from ouroboros.context_view_facts import append_refused_sends

    append_refused_sends(ctx.accumulated_usage, ctx.messages)  # price the same host rows the final send keeps
    head = prompt + _loop()._forced_delegation_note(tools_ctx, llm_trace) + _forced_state_facts(ctx, llm_trace, evidence)
    presence = _presence_forced_contract(ctx, tools_ctx)
    return head + presence + _forced_completion_prompt(ctx, presence_armed=bool(presence))


def _deliver_forced_late_results(ctx: _RoundLimitContext, llm_trace: Dict[str, Any]) -> bool:
    """Locators of timed-out calls that settled since (``late_tool_results``) and an owed native task
    wait's result (``native_task_wait.deliver_owed``) join the forced candidate on the live transcript
    before it is priced and sealed: an authorized forced send is the task's next turn too. Rails that
    end without a send never call this; a budget candidate priced and then not sent leaves them in the
    transcript its pause or next ordinary round carries."""
    tools_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    if tools_ctx is not None:
        from ouroboros.late_tool_results import deliver_late_results
        from ouroboros.native_task_wait import deliver_owed

        return deliver_owed(ctx, last=True) | deliver_late_results(ctx.messages, tools_ctx, llm_trace, ctx.drive_logs,
                                                        _loop()._append_or_merge_user_message)
    return False


def _presence_forced_armed(tools_ctx: Any) -> bool:  # the host ceiling AND the Presence metadata
    contract = getattr(tools_ctx, "task_contract", None)
    metadata = getattr(tools_ctx, "task_metadata", None)
    if schedule_report_ctx(tools_ctx):
        return False  # a legacy schedule's report is a record, not a new forced Presence declaration
    return (isinstance(contract, dict) and isinstance(contract.get("capability_ceiling"), dict)
            and isinstance(metadata, dict) and isinstance(metadata.get("presence"), dict))


def _presence_forced_contract(ctx: _RoundLimitContext, tools_ctx: Any) -> str:
    """Arm a Presence task's ONE forced call to declare its outward delivery apart from its record.

    The forced answer is the internal record (owner, review, task result); what the
    conversation receives is only the nested ``presence_finish`` declaration. Until a
    valid declaration arrives with a model-final answer the arm stays ``missing``, so
    no untyped internal prose becomes Presence speech (owner Q4). Not a delivery receipt.
    Only a context whose final becomes a Presence result is armed: the host ceiling AND
    the Presence metadata the pipeline keys that result on. A delegated child inherits
    the ceiling with its contract, but it answers its parent, not a conversation.
    """
    if not _presence_forced_armed(tools_ctx):
        return ""
    tools_ctx._presence_forced_declaration = {"status": "missing", "reason": "no presence_finish declaration"}
    tools_ctx._presence_forced_pending = None
    from ouroboros.place_reply import final_followed, final_is_speech
    from ouroboros.presence_context import presence_send_facts
    from ouroboros.presence_continuation import _handoff_ref
    from ouroboros.tool_access import canonical_data_root

    try:
        # Receipts live on the canonical root; a forked execution drive holds none.
        sent = presence_send_facts(canonical_data_root(tools_ctx), ctx.task_id, tools_ctx.task_metadata["presence"])
    except Exception:
        sent = "unknown (receipts unreadable)"
    handoff = getattr(tools_ctx, "_swarm_handoff_attempt", None) if _handoff_ref(tools_ctx) else {}
    started = {"scheduled": " (it is scheduled)", "queued": " (it was queued)"}.get(str(handoff.get("status") or ""), " (none)")
    return (
        "\n\n[PRESENCE_DELIVERY]\n"
        + ("This task answers a Presence conversation. Your answer is its internal record for the "
           "owner and review; the people in the conversation receive only what you declare. Return "
           if final_followed(tools_ctx.task_metadata) else  # the same fact as the context and the send receipts
           "This task came from a Presence conversation. Your answer is its internal record for the owner and review; "
           "if a connector follows this work, the people in the conversation receive only what you declare, "
           "otherwise only what a connector tool sends. Return "
           if final_is_speech(tools_ctx.task_metadata) else
           "This task came from a Presence conversation, but no connector reads its final there. Your answer is "
           "its internal record for the owner and review; what you declare here is recorded, not sent by itself, "
           "and people receive only what a connector tool sends. Return ")
        + "exactly one JSON object and no other text: "
        '{"action":"finish","answer":"<complete internal record>",'
        '"presence_finish":{"outcome":"message","message":"<new text for the conversation>"}}'
        + (' (answer_sha256 instead of answer selects the exact retained record)'
           if _loop()._live_delivery_candidate(ctx) is not None else "")
        + ". Outcomes: message = new useful speech on their subject, an honest partial included; "
        "silent = nothing new needs saying; tool_delivered = the substantive result already reached "
        "them through a transport tool; deferred = acknowledge separate work you started"
        + started + ". Keep internal facts in answer; "
        "the host never forwards that record automatically. You decide what, if anything, to say "
        "in presence_finish.message, including relevant limitations. "
        "An early acknowledgement is not the promised result and an uncertain send may not have "
        "landed. Without a valid presence_finish nothing new is sent. Sends confirmed for this task "
        f"so far: {sent}."
    )


def _read_presence_declaration(tools_ctx: Any, extracted: str) -> None:
    """Record the nested ``presence_finish`` of an armed forced body without rewriting that body.

    The resolver keeps reading the original bytes (``envelope_keys`` admits this one
    key), so the parser's duplicate-key evidence still reaches every rail. A
    declaration is valid only in an envelope that repeats no key anywhere. Each read records its non-speaking verdict at once; a
    valid declaration speaks only once its answer becomes the model final.
    """
    from ouroboros.loop_delivery import _parse_delivery_control_object
    from ouroboros.observability import strip_protocol_fence
    from ouroboros.presence_continuation import _handoff_ref
    from ouroboros.tools.presence import PRESENCE_OUTCOMES

    tools_ctx._presence_forced_pending = None
    tools_ctx._presence_forced_declaration = {"status": "missing", "reason": "no presence_finish declaration"}
    parsed, duplicate = _parse_delivery_control_object(strip_protocol_fence(extracted))
    if not duplicate and (not isinstance(parsed, dict) or "presence_finish" not in parsed):
        return
    value = parsed.get("presence_finish") if isinstance(parsed, dict) else None
    reason = ""
    if duplicate or getattr(parsed, "has_duplicate_keys", False):
        reason = "the forced envelope repeats a key"
    elif not isinstance(value, dict) or not set(value) <= {"outcome", "message"} \
            or value.get("outcome") not in PRESENCE_OUTCOMES or not isinstance(value.get("message", ""), str):
        reason = "presence_finish must be one {outcome, message} object with a known outcome"
    else:
        outcome, message = value["outcome"], value.get("message", "").strip()
        if outcome == "message" and not message:
            reason = "message needs nonblank conversational text"
        elif outcome == "silent" and message:
            reason = "silent carries no text"
        elif outcome == "deferred" and not _handoff_ref(tools_ctx):
            reason = "deferred needs separate work you started, queued or scheduled"
    if reason:
        tools_ctx._presence_forced_declaration = {"status": "invalid", "reason": reason}
    else:
        tools_ctx._presence_forced_pending = {
            "status": "declared", "outcome": value["outcome"], "message": value.get("message", "").strip()}


def _forced_completion_prompt(ctx: _RoundLimitContext, *, presence_armed: bool = False) -> str:
    """The completion this one call may give. An armed [PRESENCE_DELIVERY] (``_presence_forced_contract``) is that
    call's whole completion contract: no generic one follows it."""
    from ouroboros.tools.control_runtime import forced_work_reply_prompt_clause

    tools_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    if tools_ctx is None or presence_armed:
        return ""
    candidate = getattr(tools_ctx, "_delivery_candidate", None)
    selector = ("{\"action\":\"finish\",\"answer_sha256\":\"" + candidate.content_sha256 + "\"} keeps the retained answer; "
                if candidate is not None else "")
    return "\n\n" + (
        "No tool runs at this boundary. Give the complete answer as prose, or one completion request alone: "
        "a finish_task call or the same request as one JSON object (" + selector + "answer carries complete "
        "bytes; stop also requires rationale naming unfinished work)." + forced_work_reply_prompt_clause(ctx.tools)
        + " A reply asking for any other tool is a preamble.")


def _finalize_forced_services(
    ctx: _RoundLimitContext,
    llm_trace: Dict[str, Any],
) -> str:
    """Finalize services and return the evidence observed for forced synthesis."""

    tools = getattr(ctx, "tools", None)
    if tools is None:
        return ""
    _loop()._finalize_task_services(_loop()._LoopExitContext(
        tools=tools,
        drive_root=getattr(ctx, "drive_root", None),
        task_id=ctx.task_id,
        event_queue=ctx.event_queue,
        drive_logs=ctx.drive_logs,
        accumulated_usage=ctx.accumulated_usage,
        llm_trace=llm_trace,
    ))
    _, evidence = _loop()._delivery_evidence_state(tools, ctx, llm_trace)
    _loop()._disclose_service_finalization(ctx, llm_trace)
    return evidence


def _service_finalization_projection(
    projection: List[Dict[str, Any]], *, drive_root: Any = None, task_id: str = "",
) -> List[Dict[str, Any]]:
    """Render a complete redacted display from the stable task-local service facts.

    Per-field summaries remain marked, but no whole service row may disappear.
    A complete log becomes this task's readable text source (``source_ref``) and
    replaces its tail. Existing context/packet delivery owns fitting.
    """
    if not projection:
        return []
    from ouroboros.observability import redact_projection
    from ouroboros.tools.services import retained_log_display

    shown = [{**row, "services": [retained_log_display(service, drive_root=drive_root, task_id=task_id)
                                  for service in row["services"]]} for row in projection]
    return redact_projection(shown).value


def _service_finalization_text(projection: List[Dict[str, Any]], *, drive_root: Any = None, task_id: str = "") -> str:
    shown = _service_finalization_projection(projection, drive_root=drive_root, task_id=task_id)
    return json_dumps_utf8(shown, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str) if shown else ""


def _disclose_service_finalization(ctx: _RoundLimitContext, llm_trace: Dict[str, Any]) -> None:
    """Show the author that projection once per change, on forced and ordinary rails.

    cleanup_pending/stop_error facts become readable; disclosure only, no veto.
    """
    # Identity belongs to the full stable projection, not its display: two
    # changes hidden by a compact tail can have identical visible bytes.
    if not (projection := finalization_evidence(llm_trace)):
        return
    payload = json_dumps_utf8(projection, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    if ctx.forced_service_evidence_fingerprint == fingerprint:
        return
    ctx.forced_service_evidence_fingerprint = fingerprint
    safe_payload = _service_finalization_text(
        projection, drive_root=getattr(ctx, "drive_root", None), task_id=str(getattr(ctx, "task_id", "") or ""))
    _loop()._append_or_merge_user_message(
        ctx.messages,
        "[SERVICE_FINALIZATION_EVIDENCE]\n"
        "Task services were finalized before completion. Incorporate this "
        f"evidence and disclose any failure honestly:\n{safe_payload}",
    )


def _close_forced_intake(ctx: _RoundLimitContext) -> None:
    """A committed forced rail is its loop's last read of place mail: close that intake before the rail's first
    drain, under the admission lock, as the ordinary final close does (``loop_delivery``). What landed before reaches
    the rail's one call; an arrival after is refused and takes the Host's ordinary route. The durable fact moves with
    it (``follow_loop_admission``, an owner turn's too); the local flag only in a Presence context, whose place door
    reads it (a direct turn's flag is its owner's route and Stop door, and a forced call may run long). Idempotent;
    nothing reopens it. A budget lookahead that only prices a wrap-up never calls this: healthy work keeps reading."""
    tools_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    lock = getattr(tools_ctx, "owner_message_admission_lock", None)
    agent = getattr(tools_ctx, "owner_message_admission_agent", None)
    metadata = getattr(tools_ctx, "task_metadata", None)
    if lock is None or agent is None or not isinstance(metadata, dict):
        return
    from ouroboros.conversation_lease import follow_loop_admission

    with lock:
        agent._accepting_owner_messages &= not isinstance(metadata.get("presence"), dict)  # a place door's flag only
        follow_loop_admission(tools_ctx, False)


def _drain_forced_owner_directives(
    ctx: _RoundLimitContext,
    llm_trace: Dict[str, Any],
) -> Any:
    """Drain typed owner input after a forced call and advance answer evidence; ``"carried"``: a carried row or my human's
    files decided now, no growth."""

    tools = getattr(ctx, "tools", None)
    if tools is None:
        return False
    incoming = ctx.incoming_messages
    if incoming is None:
        incoming = queue.Queue()
    seen = ctx.owner_msg_seen
    if not isinstance(seen, set):
        seen = set()
        ctx.owner_msg_seen = seen
    directives = getattr(tools._ctx, "_owner_directives", None)
    before = len(directives) if isinstance(directives, list) else 0
    controls = _loop()._drain_incoming_messages(
        ctx.messages,
        incoming,
        ctx.drive_root,
        ctx.task_id,
        ctx.event_queue,
        seen,
        owner_ctx=tools._ctx, defer_content_ack=True,
    )
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN

    reason = str(controls.get("finalize_now") or "").splitlines()
    if reason and reason[0].strip() == REASON_OWNER_STOPPED_DIRECT_TURN:
        ctx._forced_direct_stop_now = True
        for target_trace in (llm_trace, getattr(ctx, "llm_trace", None)):
            if isinstance(target_trace, dict):
                target_trace["_forced_direct_stop_now"] = True
    directives = getattr(tools._ctx, "_owner_directives", None)
    after = len(directives) if isinstance(directives, list) else 0
    if after <= before:
        return "carried" if controls.get("owner_carried_addressed") or controls.get("files_decided") else False
    if getattr(tools._ctx, "_task_acceptance_sealed_fence_token", None):
        delivery_seal._release_for_owner_followup(tools._ctx, llm_trace)
    _loop()._delivery_evidence_state(tools, ctx, llm_trace)
    return True


def _forced_physical_context(ctx: _RoundLimitContext, messages: List[Dict[str, Any]]) -> Any:
    """One fresh Main measurement of the final input, bound for a forced lookahead and its send.

    The transport finalizer sizes a rendered Nano's reply from the bound context, so the
    priced lookahead and the send it admits are measured ONCE and share the allowance
    (their clock-free identity still matches). None without a Main plan for the acting
    route (``_plan_for_acting_route``): the send then goes out under the caller's ceiling, as before. A local task's
    lookahead builds a remote candidate (disclosed): the equality promise is remote-only.
    """
    tools_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    plan = getattr(tools_ctx, "context_fit_plan", None)
    from ouroboros.transcript_prefix import forget_attempt_prefix, rewrite_epoch, with_attempt_prefix
    if not _plan_for_acting_route(plan, ctx):
        return forget_attempt_prefix(ctx)
    from ouroboros import task_pacing
    from ouroboros.context_anchor import main_input_anchor
    from ouroboros.context_fit import measure_main_fit
    from ouroboros.loop_model_call import _main_context_profile, _physical_context_for_fit, _remember_main_fit, priced_schemas
    from ouroboros.observability import new_execution_id

    mode = str(getattr(tools_ctx, "active_context_mode", "") or "")
    mode = mode if mode in {"max", "low", "nano"} else "max"
    round_id = f"{ctx.accumulated_usage.setdefault('execution_id', new_execution_id())}:round:{ctx.round_idx}"
    anchor, accepted = main_input_anchor(ctx.accumulated_usage, plan, rewrite_epoch=rewrite_epoch(tools_ctx))
    disposition = measure_main_fit(
        plan, messages, priced_schemas(ctx, task_pacing.priced_wrapup_options(ctx)["model_role"]),  # the send's
        profile=_main_context_profile(plan, mode),
        rendered_mode=mode, round_id=round_id, reasoning_effort=ctx.active_effort,
        anchor=anchor, accepted_input_tokens=accepted)
    _remember_main_fit(ctx, disposition)
    return with_attempt_prefix(_physical_context_for_fit(disposition, plan), ctx.accumulated_usage, ctx, messages)


@receiver_abandonable()
def _call_forced_model_once(
    ctx: _RoundLimitContext, *, initial_messages: Any = None, admitted_request: Any = None,
    admission: Optional[Dict[str, Any]] = None, parameter_predicate: Any = None, refresh_fit=None,
) -> str:
    from ouroboros.context_view_facts import append_refused_sends
    from ouroboros.loop_routes import final_send
    from ouroboros.subagent_bootstrap import is_configured_api_child
    from ouroboros.transcript_prefix import append_reasoning_retirement_fact, count_accepted_send

    if admitted_request is None and _loop()._retire_main_reasoning(ctx):
        append_reasoning_retirement_fact(ctx.accumulated_usage, getattr(ctx, "round_idx", None), ctx.messages)
    if admitted_request is None and initial_messages is None:
        append_refused_sends(ctx.accumulated_usage, ctx.messages)
    owner_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    if getattr(owner_ctx, "_late_report_ref", ""):  # machine consideration grants no alternate forced send
        return ""
    physical = getattr(owner_ctx, "_forced_physical_context", None) if admitted_request is not None else None
    if owner_ctx is not None:
        owner_ctx._forced_physical_context = owner_ctx._forced_attachment_access = None
    if physical is None:
        physical = _forced_physical_context(ctx, initial_messages if initial_messages is not None else ctx.messages)
    response_meta: Dict[str, Any] = {}
    from ouroboros.send_clock import main_clock_policy
    from ouroboros import task_pacing

    from ouroboros.capability_breakage import carried_once_dispatched
    from ouroboros.working_checkpoint import model_call_scope

    # The forced call owns the same write-ahead allowance as an ordinary round.
    # Named residual: reads refused-image memory, never recovers a first refusal.
    previous_call = ctx.accumulated_usage.get("_last_llm_call_meta")
    # Only the round-limit send decides a Max I asked back (final_send).
    from ouroboros.compatible_profiles import acting_forced_call_scope, clear_carried_excluded_pin, forced_acting_account_fn, forced_clear_deferred
    from ouroboros.local_role_order import walking_no_list
    with model_call_scope(ctx), carried_once_dispatched(ctx, messages=initial_messages), walking_no_list(), acting_forced_call_scope(ctx=ctx):
        final_msg, _final_cost = final_send(ctx, physical, lambda physical, **seam: _loop().call_llm_with_retry(
            ctx.llm,
            ctx.messages,
            ctx.active_model,
            getattr(ctx, "tool_schemas", None),
            ctx.active_effort,
            ctx.max_retries,
            ctx.drive_logs,
            ctx.task_id,
            ctx.round_idx,
            ctx.event_queue,
            ctx.accumulated_usage,
            ctx.task_type,
            use_local=ctx.active_use_local,
            deadline_ts=ctx.deadline_ts,
            response_meta_out=response_meta,
            transport_reserve_sec=0.0,
            allow_server_web_search=_loop()._server_web_allowed_by_task(owner_ctx),
            initial_messages=initial_messages,
            physical_context=physical,
            candidate_predicate=refresh_fit or task_pacing.forced_candidate_predicate(admitted_request, admission),
            **({"physical_fit_predicate": parameter_predicate} if parameter_predicate else {}),
            **task_pacing.wrapup_model_options(ctx),
            acting_account=forced_acting_account_fn(ctx),
            send_clock_policy=main_clock_policy(
                getattr(owner_ctx, "task_metadata", {}), task_type=str(getattr(ctx, "task_type", "") or "")),
            configured_api_child=is_configured_api_child(owner_ctx), helper_ctx=owner_ctx,  # a forced call is still that actor's call
            **seam))
    from ouroboros.loop_transport import emit_route_notice
    emit_route_notice(ctx.accumulated_usage, getattr(ctx, "emit_progress", None))  # its route's words, as a round's
    # The reply's calls as data for the one completion request this rail may read; none executes and
    # ``tool_call_count`` stays the provider's actual count.
    response_meta["reply_calls"] = [dict(name=str(f.get("name") or ""), arguments=f.get("arguments")) for f in (
        (call.get("function") or {}) for call in (final_msg or {}).get("tool_calls") or [] if isinstance(call, dict))]
    ctx.accumulated_usage["_forced_response_meta"] = response_meta
    if final_msg is not None:  # its own send's receipt now; only a reply the rail keeps publishes it
        from ouroboros.context_window import start_answer
        capture = _loop().last_physical_attempt_capture()
        response_meta["start_answer"] = start_answer(ctx.accumulated_usage, capture, ctx.round_idx)
        if owner_ctx is not None:  # the forced request is observed outside the ordinary round
            if not forced_clear_deferred(): clear_carried_excluded_pin(owner_ctx)
            from ouroboros.own_time_seed import spend_offer
            from ouroboros.primary_route_observation import own_call_record

            call = own_call_record(ctx.accumulated_usage, True, previous_call, None)
            response_meta["author_model"] = call.get("model") or ctx.active_model
            observe_forced_answer(owner_ctx, initial_messages if initial_messages is not None else ctx.messages,
                                  ctx.accumulated_usage, capture)
            count_accepted_send(owner_ctx, ctx.messages, getattr(ctx, "tool_schemas", None),
                                round_idx=ctx.round_idx, usage=ctx.accumulated_usage)
            spend_offer(owner_ctx, capture)
    return written_out(owner_ctx, str((final_msg or {}).get("content") or "").strip())


def _publish_model_forced_candidate(
    ctx: _RoundLimitContext,
    llm_trace: Dict[str, Any],
    full_text: str,
    reason_code: str,
    *,
    degraded_reason: str = "", retained_only: bool = False, quotes_prior: bool = False,
) -> Optional[DeliveryCandidate]:
    """Publish fresh text or preserve a current binding; a retained selector cannot replace it. ``quotes_prior``: the
    text holds the answer it replaces, so that one is not shown a second time."""

    from ouroboros.delivery_facts import noted, show_replaced_answer

    tools = getattr(ctx, "tools", None)
    if tools is None:
        return None
    current = _loop()._current_delivery_candidate(ctx, llm_trace)
    if current is not None and current.full_text == full_text:
        return _loop()._degrade_retained_delivery_candidate(
            ctx, llm_trace, current, control=f"forced_preserve:{reason_code}",
            reason_code=degraded_reason or reason_code,
        )
    if retained_only:
        return None
    prior = getattr(tools._ctx, "_delivery_candidate", None)  # an answer one-shot facts returned is shown, not lost
    was_noted = noted(prior)
    candidate = _loop()._replace_delivery_candidate(tools, ctx, llm_trace, full_text, control=f"forced_replace:{reason_code}")
    candidate.acceptance_binding = _loop()._forced_unaccepted_binding(tools, candidate, reason_code)
    candidate.degraded = True
    candidate.degraded_reason = degraded_reason or reason_code
    _loop()._publish_delivery_candidate(tools, candidate, llm_trace)
    ctx.delivery_candidate = candidate
    if getattr(ctx, "emit_progress", None) is not None and not quotes_prior:
        show_replaced_answer(prior, was_noted, candidate, ctx.emit_progress, llm_trace)
    return candidate


def _dispatch_forced_work_replies(
    tools: ToolRegistry, llm_trace: Dict[str, Any],
    work_replies: tuple[dict[str, str], list[dict]] | None, *, retained: bool,
) -> None:
    """For a retained answer, use the material match from its last publication."""
    if work_replies and (not retained or llm_trace["delivery_candidate"]["evidence_current"] is True):
        from ouroboros.tools.control_runtime import commit_forced_work_replies

        tools._ctx._forced_work_replies_pending = work_replies
        commit_forced_work_replies(tools, llm_trace)


_NOT_READ = "Newer words or files reached this work after this answer was written, and it has not read them."
UNREAD_WORDS = f"⚠️ {_NOT_READ} Ask again if the answer should take them in."


def _publish_stale_forced_candidate(
    ctx: _RoundLimitContext,
    llm_trace: Dict[str, Any],
    stale_candidate: DeliveryCandidate,
    reason_code: str,
    suffix: str,
    *, degraded_reason: str = "",
) -> Optional[DeliveryCandidate]:
    """Preserve old text beside the record it was prepared on, never as current."""
    from ouroboros.loop_delivery import _PARTIAL_EVIDENCE_PREFIX

    tools = getattr(ctx, "tools", None)
    if tools is None:
        return None
    candidate = _loop()._replace_delivery_candidate(
        tools,
        ctx,
        llm_trace,
        stale_candidate.full_text,
        control=f"forced_stale_preserve:{reason_code}",
    )
    # The early sample explains a change; the final publication checks the original binding.
    revision, fingerprint = candidate.evidence_revision, candidate.evidence_fingerprint
    complete = llm_trace["delivery_candidate"]["evidence_current"]
    # A host disclosure cannot make the preserved model text current, nor make a wake's internal words speech.
    for name in ("evidence_revision", "evidence_fingerprint", "owner_source_sha256", "quiet", "overtaken", "file_receipt"):
        setattr(candidate, name, getattr(stale_candidate, name))
    candidate.acceptance_binding = _loop()._forced_unaccepted_binding(
        tools, candidate, reason_code,
    )
    candidate.acceptance_binding.update({
        "evidence_revision": stale_candidate.evidence_revision,
        "current_evidence_revision": revision,
        "stale_evidence": True,
    })
    candidate.degraded = True
    candidate.degraded_reason = degraded_reason or reason_code
    _loop()._publish_delivery_candidate(tools, candidate, llm_trace)
    ctx.delivery_candidate = candidate
    published, earlier = llm_trace["delivery_candidate"], stale_candidate.evidence_fingerprint
    both_whole = complete and earlier and not earlier.startswith(_PARTIAL_EVIDENCE_PREFIX)  # only then a difference is a change
    cause = " ".join(part for part in (
        "" if published["owner_source_current"] else _NOT_READ,
        "" if published["evidence_current"] or both_whole and fingerprint == earlier else
        "A result, check or review this answer rests on changed after it was written." if both_whole else
        "Some of what this answer rests on could not be read, so a change in it may have gone unseen.") if part) or (
        "This answer was written at an earlier step of the work.")
    set_terminal_host_notice(ctx.accumulated_usage, suffix, f"⚠️ {cause} The answer may be out of date and was not checked again. "
                             "Ask for an updated answer.")
    return candidate


@finalization_child_scope()
def _forced_fallback_result(
    ctx: _RoundLimitContext,
    llm_trace: Dict[str, Any],
    fallback_text: str,
    reason_code: str,
    *,
    source: str = "host_fallback",
    retained_source: str = "",
    retained_control: str = "",
    candidate_reason: str = "",
    provider_terminal: bool = False,
    host_words: Optional[bool] = None,
    provider_notice: str = "",
    fresh: bool = False,
    work_replies: tuple[dict[str, str], list[dict]] | None = None,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Compose fallback. ``host_words`` is the caller's fact about ``fallback_text`` on the
    provider-death rail: the host's own notice (``host_notice``) or retained model bytes
    (``host_salvage``); ``None`` keeps the rail's previous provenance. ``fresh``: this rail's own new reply, or the value
    a program asked for. Under any other text, the host's own line, the kept answer that it does not replace is quoted
    (a notice with a record of its own stays exact).

    Every no-call exit is admitted here, so a rail stamps its own reason before calling:
    while Stop now holds an inline Presence turn (``presence_stop_now``), or a direct turn's reached
    this rail's own drain, any rail ends on the hard stop's terminal, its answer kept on the row, unsent.
    The hard stop and Wrap up compose here under the owner's own reason, not read again."""
    tool_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    from ouroboros.loop_completion_schema import RECOVERED_REVISION_NOTICE, ends_before_revision
    from ouroboros.loop_delivery import quoted_kept_answer
    from supervisor.owner_stop import presence_stop_now

    _close_forced_intake(ctx)  # a rail ending without its call reads nothing new either
    if reason_code != REASON_OWNER_REQUESTED_FINALIZATION and (
            presence_stop_now(tool_ctx) or getattr(ctx, "_forced_direct_stop_now", False)):
        from ouroboros.loop_round_limits import _handle_direct_turn_hard_stop

        return _handle_direct_turn_hard_stop(ctx)
    plan_suffix = (_loop()._plan_gate_disclosure(tool_ctx, llm_trace, forced_reason=reason_code)
                   if tool_ctx is not None else "")
    if not provider_notice and reason_code == "deadline_local" and legacy_transport_round(ctx.accumulated_usage) is not None:
        from ouroboros.loop_transport import provider_recovery_hint  # the deadline notice keeps the old outcome
        provider_notice = provider_recovery_hint(ctx.accumulated_usage)
    suffix = plan_suffix + _loop()._forced_orphan_note(ctx)
    # Every rail that DISCLOSES types the fact: a host-notice fallback used to state
    # the open review in prose while nothing typed carried it.
    set_terminal_plan_review_open(ctx.accumulated_usage, plan_suffix)
    set_terminal_host_notice(ctx.accumulated_usage, suffix, provider_notice)
    live_candidate = _loop()._live_delivery_candidate(ctx)
    host_line = not (fresh or host_words is False or fallback_text == (ctx.accumulated_usage.get("host_notice_row") or {}).get("record"))
    renewed = fresh and getattr(tool_ctx, "_restored_owner_revision", None) is not None  # a recovery episode's reply only
    fallback_is_retained_model_text = not renewed and live_candidate is not None and fallback_text == live_candidate.full_text
    candidate = _loop()._current_delivery_candidate(ctx, llm_trace)
    if candidate is not None:
        if candidate.overtaken:  # a row carried to this work moves no hash: its answer goes, and says so
            set_terminal_host_notice(ctx.accumulated_usage, suffix, provider_notice, UNREAD_WORDS)
        composed = (
            candidate.model_text or candidate.full_text if provider_terminal else
            candidate.full_text
        )
        ctx.accumulated_usage["terminal_origin"] = TERMINAL_ORIGIN_MODEL_FINAL
        replaced = composed != candidate.full_text
        if replaced:
            receipt = candidate.file_receipt
            candidate = _publish_model_forced_candidate(ctx, llm_trace, composed, reason_code,
                                                       degraded_reason=candidate_reason)
            if candidate is not None:
                candidate.file_receipt = receipt
        else:
            _loop()._degrade_retained_delivery_candidate(
                ctx,
                llm_trace,
                candidate,
                control=retained_control or f"forced_preserve:{reason_code}",
                reason_code=candidate_reason or reason_code,
            )
            if fallback_is_retained_model_text:
                _dispatch_forced_work_replies(ctx.tools, llm_trace, work_replies, retained=True)
        ctx.accumulated_usage["_best_effort_extracted"] = True
        _loop()._record_forced_finalization(
            ctx,
            llm_trace,
            reason_code=reason_code,
            source=(retained_source or "retained_candidate") + ("_with_host_suffix" if replaced else ""),
            candidate=candidate,
        )
        if not replaced:
            accept_preserved_handover_stop(tool_ctx, llm_trace)
        return (composed if replaced else candidate.full_text), ctx.accumulated_usage, llm_trace

    if not renewed and ends_before_revision(tool_ctx, live_candidate, reason_code, ctx.deadline_ts):
        draft = (getattr(tool_ctx, "_recovered_tool_draft", None)
                 if reason_code in {"deadline_local", "finalization_grace"} else None)
        fallback_text, fallback_is_retained_model_text, host_words = draft or RECOVERED_REVISION_NOTICE, False, not draft
        host_line = not draft
    elif fallback_is_retained_model_text and live_candidate is not None:
        candidate = _publish_stale_forced_candidate(
            ctx,
            llm_trace,
            live_candidate,
            reason_code,
            suffix, degraded_reason=candidate_reason,
        )
        if candidate is not None:
            if provider_terminal or host_words is not None:  # stale retained text is model bytes
                ctx.accumulated_usage["terminal_origin"] = TERMINAL_ORIGIN_HOST_SALVAGE
            ctx.accumulated_usage["_best_effort_extracted"] = True
            _loop()._record_forced_finalization(
                ctx,
                llm_trace,
                reason_code=reason_code,
                source=f"{source}_stale_evidence_resume_required",
                candidate=candidate,
            )
            return candidate.full_text, ctx.accumulated_usage, llm_trace

    # Model bytes stay exact but for short row ids, as in any answer; a host notice quoting a provider sanitized that
    # quote where it was composed (``loop_transport``).
    quoted = quoted_kept_answer(ctx) if host_line else ""
    fallback_text = written_out(tool_ctx, fallback_text) + quoted
    candidate = _publish_model_forced_candidate(ctx, llm_trace, fallback_text, reason_code, quotes_prior=bool(quoted))
    if fresh and host_words is None:
        answer_by_forced(tool_ctx, ctx.accumulated_usage, candidate)
    if fallback_is_retained_model_text:
        ctx.accumulated_usage["_best_effort_extracted"] = True
    if provider_terminal or host_words is not None:
        ctx.accumulated_usage["terminal_origin"] = (
            TERMINAL_ORIGIN_HOST_NOTICE if host_words else TERMINAL_ORIGIN_HOST_SALVAGE)
    _loop()._record_forced_finalization(
        ctx,
        llm_trace,
        reason_code=reason_code,
        source=source,
        candidate=candidate,
    )
    return fallback_text, ctx.accumulated_usage, llm_trace


def _resolve_forced_delivery_control(
    tools_ctx: Any, extracted: str, *, ctx: Optional[_RoundLimitContext] = None,
    llm_trace: Optional[Dict[str, Any]] = None, native_call: Optional[Dict[str, Any]] = None,
    foreign_calls: bool = False, response_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, bool, bool]:
    """Resolve forced control; returns text, degradation, retained, replaced. ``native_call`` is the reply's
    adopted ``finish_task`` call: its arguments, never the reply's text, are read as the request its text form
    would be (absent ones are a refused request); the verdict stays on ``tools_ctx._forced_completion``.
    Refused with no answer retained, it leaves the reply's own plain words, never a request in them.
    A request in the text is judged on the reply first, as ``forced_completion_call`` judges a native one: beside
    native calls (``foreign_calls``) or in a response not complete apart from it (``response_meta``) it is not
    adopted. A request that is not adopted or rejected consumes nothing (latch, input, binding, stop, silence); an
    adopted one has read what its call carried (``delivery_seal.acknowledge_shown_words``).
    ``relay_replies`` naming an offered relay (its id or its source row) is a request too: without its action it is
    refused, never prose; any other ``relay_replies`` field is the author's data."""
    from ouroboros.loop_delivery import _parse_delivery_control_body
    from ouroboros.tools.control_runtime import extract_forced_work_replies, open_work_reply_ids

    tools = getattr(ctx, "tools", None)  # ``forced_work_reply_prompt_clause`` offers these returns
    relays = getattr(getattr(tools, "_ctx", None), "_open_relays", None) or {}
    offered = {link for rid in open_work_reply_ids(tools) for link in (rid, relays[rid]["source"]["address"])}

    def requested(text: str) -> bool:
        parsed, _, _ = _parse_delivery_control_body(text)
        returns = parsed.get("relay_replies") if isinstance(parsed, dict) else None
        return isinstance(parsed, dict) and ("action" in parsed or isinstance(returns, dict) and bool(offered & set(returns)))

    if tools_ctx is not None:
        tools_ctx._forced_completion = None
        tools_ctx._forced_work_replies_pending = None
    arguments = (native_call or {}).get("arguments")
    body = extracted if native_call is None else (arguments if isinstance(arguments, str) else "")
    if tools_ctx is None or not (body or native_call is not None):
        return extracted, "", False, False
    candidate = getattr(tools_ctx, "_delivery_candidate", None)
    kept = isinstance(candidate, _loop().DeliveryCandidate)
    unadopted = "" if native_call is not None or not requested(body) else (
        "completion_beside_other_calls" if foreign_calls else "completion_response_incomplete"
        if forced_response_is_incomplete(response_meta, completion_request=True) else "")
    if unadopted:
        # Only classified (a pure parse), so the protocol attempt stays private and the retained answer stands.
        tools_ctx._forced_completion = {"request": None, "error": "", "unadopted": unadopted}
        return (candidate.full_text if kept else ""), REASON_DELIVERY_CONTROL_DEGRADED, kept, False
    presence_armed = (native_call is None and not foreign_calls
                      and isinstance(getattr(tools_ctx, "_presence_forced_declaration", None), dict))
    if presence_armed:
        _read_presence_declaration(tools_ctx, extracted)
    armed = presence_armed or bool(getattr(tools_ctx, "_delivery_control_required", False)) or (
        kept and _loop()._delivery_replace_required(candidate))
    if foreign_calls:  # its other text is only classified too; the response stays in its source
        resolved, retained, degraded, _consumed, _replaced = _loop()._resolve_forced_delivery_control_body(
            body, candidate, armed=armed, messages=getattr(ctx, "messages", None),
            held_sha256=getattr(tools_ctx, "_completion_held_sha256", ""))
        return resolved, REASON_DELIVERY_CONTROL_DEGRADED if degraded else "", retained, False
    envelope = ("presence_finish",) if presence_armed else (("relay_replies",) if native_call is None and requested(body) else ())
    resolved, retained, envelope_degraded, consumed, replaced = _loop()._resolve_forced_delivery_control_body(
        body, candidate, armed=armed, envelope_keys=envelope, messages=getattr(ctx, "messages", None),
        held_sha256=getattr(tools_ctx, "_completion_held_sha256", ""), tool_ctx=tools_ctx, native=native_call is not None)
    if native_call is not None and envelope_degraded and not kept and extracted and not requested(extracted):
        resolved = _loop()._resolve_forced_delivery_control_body(extracted, None, armed=armed)[0]
    consumed = consumed and not envelope_degraded  # a rejected envelope leaves the latch and every binding as they were
    request = (tools_ctx._forced_completion or {}).get("request")
    if consumed and isinstance(request, dict):
        delivery_seal.acknowledge_shown_words(tools_ctx, getattr(tools_ctx, "_completion_observation", None))
    if presence_armed and isinstance(tools_ctx._presence_forced_pending, dict):
        parsed, _, _ = _parse_delivery_control_body(extracted)
        if envelope_degraded or not (isinstance(parsed, dict) and parsed.get("action") in {"finish", "stop"}):
            # A declaration cannot speak unless its outer control positively chose the final record.
            tools_ctx._presence_forced_pending = None
            tools_ctx._presence_forced_declaration = {
                "status": "invalid", "reason": "the delivery-control envelope was rejected"}
    if consumed:
        tools_ctx._delivery_control_required = False
        if not presence_armed and native_call is None and isinstance(request, dict):
            tools_ctx._forced_work_replies_pending = extract_forced_work_replies(body)
    return resolved, REASON_DELIVERY_CONTROL_DEGRADED if envelope_degraded else "", retained, replaced


def _send_admitted_forced_candidate(
    ctx: _RoundLimitContext, initial_messages: Any, admitted_request: Any, reason_code: str,
    admission: Optional[Dict[str, Any]] = None,
) -> str:
    """If a wrap-up drifted from its pricing, send it once more unpredicated: the predicate refused the first
    reservation unpaid, before dispatch. Ending there once cost the owner three final answers in one night.
    The retained refusal names the candidate and the ledger prices the real send. An expired window or a fresh
    candidate whose own price no longer fits is not drift and cannot be retried here."""
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    try:
        return _loop()._call_forced_model_once(
            ctx, initial_messages=initial_messages, admitted_request=admitted_request, admission=admission)
    except (PhysicalDispatchInterrupted, ForcedCandidateUnaffordable):
        raise
    except PhysicalAttemptPreconditionFailed as refusal:
        log.warning("Admitted %s wrap-up candidate drifted from its pricing; sending it unpredicated", reason_code)
        _loop()._emit_checkpoint_event(ctx.event_queue, ctx.task_id, ctx.drive_logs, {
            "checkpoint_kind": "forced_candidate_drift",
            "reason_code": reason_code,
            "refused_attempt_id": str(getattr(refusal, "attempt_id", "") or ""),
            "admitted": {key: getattr(admitted_request, key, None) for key in (
                "model", "provider", "candidate_raw_sha256", "candidate_raw_size_bytes")},
        })
        return _loop()._call_forced_model_once(ctx)


def _timeout_repeat_final(
    ctx: _RoundLimitContext, llm_trace: Dict[str, Any], fallback_text: str, reason_code: str, provider_terminal: bool,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """A standing timeout repeat (#1886) ends this rail without a summary call: the rail keeps its
    reason, the parent that chose the actor gets the saved work and the repeat's facts."""
    timeout_repeat_blocked(ctx.accumulated_usage)  # a restored dispatch reads as UNKNOWN
    ctx.accumulated_usage.update(execution_status="failed", reason_code=reason_code)
    salvaged = "" if _loop()._live_delivery_candidate(ctx) is not None else _loop()._last_assistant_text(ctx.messages)
    return _loop()._forced_fallback_result(
        ctx, llm_trace, salvaged or fallback_text, reason_code,
        source=_loop().provider_no_call_source(ctx.accumulated_usage, False)[0],
        provider_terminal=provider_terminal, host_words=not salvaged)


def _forced_final_answer(
    ctx: _RoundLimitContext,
    *,
    prompt: str,
    fallback_text: str,
    reason_code: str,
    single_semantic_turn: bool = False,
    provider_terminal: bool = False,
    fallback_host_words: Optional[bool] = None,
    _prompt_prepared: bool = False,
    _initial_messages: Any = None,
    _admitted_request: Any = None,
    _admission: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Forced rail. ``_admission`` holds the balances the lookahead was admitted against;
    the fresh request is admitted against them again at its own price."""
    live_trace = getattr(ctx, "llm_trace", None)
    llm_trace = live_trace if isinstance(live_trace, dict) else {}
    _close_forced_intake(ctx)

    def without_a_reply(source: str) -> tuple:  # the rail's own line: its call gave nothing, or none can be made
        ctx.accumulated_usage.update(execution_status="failed", reason_code=reason_code)
        return _loop()._forced_fallback_result(ctx, llm_trace, fallback_text, reason_code, source=source,
                                               provider_terminal=provider_terminal, host_words=fallback_host_words)

    reprice, refresh_fit = False, None
    tools_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    from ouroboros.loop_round_limits import _handle_direct_turn_hard_stop
    if not _prompt_prepared:
        prompt = _loop()._prepare_forced_prompt(ctx, prompt, llm_trace)
    else:  # its lookahead drained before this rail was committed: what landed since joins the one call, priced
        from ouroboros.loop_messages import transcript_growth_signature

        grown = transcript_growth_signature(ctx.messages)
        _loop()._drain_forced_owner_directives(ctx, llm_trace)
        reprice = transcript_growth_signature(ctx.messages) != grown
    if bool(llm_trace.get("_forced_direct_stop_now") or getattr(ctx, "_forced_direct_stop_now", False)):
        if tools_ctx is not None:
            tools_ctx._forced_work_replies_pending = None
        return _handle_direct_turn_hard_stop(ctx)
    if owner_deadline_exhausted(deadline_ts=ctx.deadline_ts) or (
        reason_code == "finalization_grace" and getattr(tools_ctx, "_recovered_tool_draft", None)):
        ctx.accumulated_usage.update(execution_status="failed", reason_code=reason_code)
        return _loop()._forced_fallback_result(
            ctx, llm_trace, fallback_text, reason_code,
            source=f"{reason_code}_window_elapsed", host_words=fallback_host_words,
        )
    if TIMEOUT_REPEAT_KEY in ctx.accumulated_usage:  # owed or spent: no summary is bought for it
        return _timeout_repeat_final(ctx, llm_trace, fallback_text, reason_code, provider_terminal)
    if (legacy_resume_send(ctx.accumulated_usage, ctx.round_idx) is not None
            or legacy_transport_round(ctx.accumulated_usage) is not None):
        return without_a_reply("legacy_resume_no_recap")
    from ouroboros.loop_output_exhaustion import no_recap, finish
    if no_recap(ctx.accumulated_usage):
        return finish(ctx, reason=reason_code)
    from ouroboros.context_renewal import notes_as_input  # a resumed work's next request may be this one
    reprice = bool(tools_ctx is not None and notes_as_input(ctx)) or reprice  # an admitted copy is built anew
    _loop()._retire_main_reasoning(ctx)
    if _admitted_request is None:  # an admitted candidate was priced with them (``loop_budget``)
        _deliver_forced_late_results(ctx, llm_trace)
    _loop()._append_or_merge_user_message(ctx.messages, prompt)
    from ouroboros.transcript_prefix import append_reasoning_retirement_fact
    from supervisor.owner_stop import presence_stop_now
    append_reasoning_retirement_fact(ctx.accumulated_usage, getattr(ctx, "round_idx", None), ctx.messages)
    extracted, response_meta, attempt, route_wakes, refresh_late, stop_now = "", {}, 0, 0, False, False
    parameter_failure = recap_parameter_failure(ctx.accumulated_usage) if provider_terminal else {}
    from ouroboros.compatible_profiles import acting_forced_call_scope, clear_carried_excluded_pin, rebind_forced_on_wake
    from ouroboros.loop_delivery import completion_observation
    from ouroboros.route_choice import ROUTE_MOVED_WAKE
    while attempt < (1 if single_semantic_turn else 2):
        if _loop()._recap_uses_refused_key(ctx):
            return without_a_reply("same_route_refusal_no_resend")
        if tools_ctx is not None:  # what this request carries, before it is priced again or sent
            tools_ctx._completion_observation = completion_observation(tools_ctx, llm_trace)
        try:
            if (reprice or refresh_late and _deliver_forced_late_results(ctx, llm_trace)) and _admitted_request is not None:
                from ouroboros import task_pacing

                _admitted_request, _initial_messages = task_pacing.prepared_wrapup_candidate(
                    ctx, [dict(row) for row in ctx.messages],
                    allow_server_web_search=_loop()._server_web_allowed_by_task(tools_ctx))
                if _admission is not None and task_pacing.wrapup_reservation_fits(
                        request=_admitted_request, **_admission) is False:
                    raise ForcedCandidateUnaffordable("late input changed the admitted wrap-up price")
            refresh_late = reprice = False
            ctx.accumulated_usage.pop("_forced_response_meta", None)
            with acting_forced_call_scope(defer_clear=True, ctx=ctx):
                if attempt == 0 and _admitted_request is not None:
                    forced = _send_admitted_forced_candidate(ctx, _initial_messages, _admitted_request, reason_code, admission=_admission)
                elif (parameter_predicate := recap_parameter_predicate(parameter_failure, model=ctx.active_model, use_local=ctx.active_use_local)) or refresh_fit:
                    forced = _loop()._call_forced_model_once(ctx, parameter_predicate=parameter_predicate, refresh_fit=refresh_fit)
                else:
                    with _loop().final_request(reason_code):  # only the round limit's own request decides my Max ask
                        forced = _loop()._call_forced_model_once(ctx)
            extracted, response_meta = forced_response_parts(forced, ctx.accumulated_usage)
        except ModelWaitInterrupted as error:
            if error.control_reason == "forced_retry_after_held":
                return without_a_reply("forced_retry_after_held")
            controlled = _loop()._handle_model_wait_control(ctx, error)
            if controlled is not None:
                return controlled
            if error.control_reason in {ROUTE_MOVED_WAKE, "owner_model"}:
                route_wakes += 1
                if route_wakes > 2 or not rebind_forced_on_wake(ctx, tools_ctx, error, rebind_route_fn=_bind_forced_route):
                    return without_a_reply("forced_route_moved")
                reprice = True
            refresh_late = True
            continue
        except BudgetExceeded:
            _loop()._drain_forced_owner_directives(ctx, llm_trace)
            raise
        except (UnrepairedRequestParameter, UnrelievedOverflow) as refusal:
            _loop()._drain_forced_owner_directives(ctx, llm_trace)
            if not attempt:
                raise  # the provider-terminal caller retains the original failed round
            why = "The request still exceeds the model's context window."
            if isinstance(refusal, UnrepairedRequestParameter):
                ctx.accumulated_usage.update(_acting_route_failure=refusal.failure)
                why = "The provider rejected a request field."
            return _loop()._forced_fallback_result(
                ctx, llm_trace, f"⚠️ {why} Your directive is saved but remains unanswered.",
                reason_code, source="same_route_refusal_no_resend", provider_terminal=provider_terminal, host_words=True)
        except (BillingAuthorityUnavailable, ControlAuthorityUnavailable) as error:
            _loop()._drain_forced_owner_directives(ctx, llm_trace)
            if reason_code not in {"budget_exhausted", "owner_requested_finalization", "finalization_grace", "deadline_local"}:
                raise  # the real loop owns the exact authority pause / infrastructure exit
            # A selected money/Stop/deadline rail remains binding. An unavailable
            # wrap-up neither reopens it nor buys a retry for a late owner directive.
            ctx.accumulated_usage["forced_authority_unavailable"] = {"kind": error.kind, "cause": error.cause, "detail": str(error)}
            return without_a_reply("forced_authority_unavailable")
        except ForcedCandidateUnaffordable:
            _loop()._emit_checkpoint_event(ctx.event_queue, ctx.task_id, ctx.drive_logs, {
                "checkpoint_kind": "forced_candidate_unaffordable", "reason_code": reason_code})
            return without_a_reply("budget_wrapup_unaffordable")
        except Exception:
            log.warning("Failed to get final response after %s", reason_code, exc_info=True)
            extracted = ""
            response_meta = {}
        if TIMEOUT_REPEAT_KEY in ctx.accumulated_usage:  # this call's own timeout repeat did not answer either
            return _timeout_repeat_final(ctx, llm_trace, fallback_text, reason_code, provider_terminal)
        ctx.accumulated_usage["execution_status"] = "failed"
        ctx.accumulated_usage["reason_code"] = reason_code
        late = _loop()._drain_forced_owner_directives(ctx, llm_trace)
        failure_kind = str(ctx.accumulated_usage.get("_last_llm_error_kind") or "")
        unknown = round_provider_outcome_unknown(ctx.accumulated_usage)
        # Stop still wins. After a host veto, keep the drained directive without preparing another request.
        if (stop_now := presence_stop_now(tools_ctx) or bool(
                llm_trace.get("_forced_direct_stop_now") or getattr(ctx, "_forced_direct_stop_now", False))) or not late or (
                failure_kind == HOST_DISPATCH_WITHHELD and not unknown) or (
                late == "carried" and (single_semantic_turn or attempt == 1 or unknown
                                        or failure_kind in (CODEX_CONTENT_POLICY_DENIED, "content_filter"))):
            break
        if unknown:
            return _loop()._forced_fallback_result(
                ctx, llm_trace, "⚠️ Provider outcome unknown. Your directive is saved. Check the result before trying again.",
                reason_code, source="provider_outcome_unknown_no_resend", host_words=True)
        if _loop()._recap_uses_refused_key(ctx):
            return _loop()._forced_fallback_result(
                ctx, llm_trace, "OpenRouter reported a key spending limit. Your directive is saved but remains unanswered.",
                reason_code, source="same_route_refusal_no_resend", provider_terminal=provider_terminal, host_words=True)
        if single_semantic_turn or attempt == 1:
            return _loop()._forced_fallback_result(
                ctx, llm_trace, "⚠️ Your latest directive is saved but remains unanswered.",
                reason_code, source="late_owner_directive_requires_resume",
                provider_terminal=provider_terminal, host_words=True)
        parameter_failure = recap_parameter_failure(ctx.accumulated_usage) or parameter_failure
        refresh_fit = forced_refresh_predicate(ctx.accumulated_usage, _loop().last_physical_attempt_capture())
        _loop()._finalize_forced_services(ctx, llm_trace)
        _loop()._append_or_merge_user_message(
            ctx.messages,
            "[FORCED_OWNER_REFRESH] Answer all current directives and read the owner words above; ignore the stale draft."
            + _forced_completion_prompt(ctx, presence_armed=_presence_forced_armed(tools_ctx)),
        )
        refresh_late = True
        attempt += 1

    # Control resolution runs BEFORE the incomplete branch: a retained candidate
    # recovered from a control body must not be discarded as a truncated draft,
    # and a stale-evidence retention keeps its own reason (#447/issue-449).
    from ouroboros.context_window import publish_start_outcome
    from ouroboros.loop_completion_schema import record_stopped_completion
    from ouroboros.loop_delivery import carry_forced_selection, forced_completion_call, record_forced_completion, unread_by_last_call

    # An adopted native completion request (a reply complete apart from that one call and a provider length
    # cut) is not a tool request, and its serialized text form reads the response the same way; the actual
    # call count stays the response's. A reply with native calls none of which is adopted asks for tools: a
    # preamble whose text consumes nothing.
    native, unadopted = forced_completion_call(response_meta, getattr(ctx, "tool_schemas", None))
    foreign = native is None and bool(response_meta.get("reply_calls") or response_meta.get("tool_call_count"))
    worded = native is None and bool(extracted)
    extracted, control_degraded, retained, replaced = _resolve_forced_delivery_control(
        tools_ctx, extracted, ctx=ctx, llm_trace=llm_trace, native_call=native, foreign_calls=foreign,
        response_meta=response_meta)
    serialized = not foreign and isinstance(getattr(tools_ctx, "_forced_completion", None), dict)
    request = record_forced_completion(llm_trace, tools_ctx, response_meta, native=native, unadopted=unadopted)
    # Plain words beside a refused sole request (nothing retained) are a draft, as beside an unadopted call.
    incomplete = (native is not None and request is None and not retained and bool(extracted)) or worded and (
        foreign or forced_response_is_incomplete(response_meta, completion_request=serialized))
    silent = bool((request or {}).get("wake_silent"))  # a typed silent selection answers even without words
    current = _loop()._current_delivery_candidate(ctx, llm_trace, chosen=retained and request is not None)
    # A reply that still asks for a tool is a preamble on every rail, replace
    # control or not; other incompleteness may still be resolved by a replace.
    preamble = incomplete and (bool(response_meta.get("tool_call_count")) or current is not None or not replaced)
    stale_selection = retained and current is None
    usable = (extracted or silent) and not preamble  # a late Reply stales the retained answer, never words keyed to it
    keep_reply = usable and not stale_selection
    pending_replies = getattr(tools_ctx, "_forced_work_replies_pending", None)
    if tools_ctx is not None:
        tools_ctx._forced_work_replies_pending = None
    if not stop_now and preamble and not stale_selection:
        ended = _loop()._forced_fallback_result(
            ctx, llm_trace, extracted or fallback_text, reason_code,
            source="forced_model_incomplete", candidate_reason=control_degraded, fresh=bool(extracted),
            provider_terminal=provider_terminal, host_words=None if extracted else fallback_host_words)
        if late == "carried" and extracted and unread_by_last_call(ctx, llm_trace):
            set_terminal_host_notice(ctx.accumulated_usage, str(ctx.accumulated_usage.get("terminal_host_notice") or ""), UNREAD_WORDS)
        return ended
    if keep_reply and not retained and tools_ctx is not None:  # fresh words: they answer what their own call carried
        delivery_seal.acknowledge_shown_words(tools_ctx, getattr(tools_ctx, "_completion_observation", None))
    if keep_reply or stale_selection:
        with finalization_child_scope():
            candidate = (_publish_model_forced_candidate(ctx, llm_trace, extracted, reason_code,
                         degraded_reason=control_degraded, retained_only=retained) if keep_reply else None)
            if late == "carried":
                unread_by_last_call(ctx, llm_trace)
            if retained and candidate is None:
                if request is not None:
                    llm_trace["forced_completion_request"].update(status="refused", reason="stale_evidence")
                if not stop_now:
                    return _loop()._forced_fallback_result(ctx, llm_trace, extracted, reason_code,
                        source="model_control_retained", candidate_reason=control_degraded, provider_terminal=provider_terminal,
                        work_replies=pending_replies if usable and request is not None else None)
                request = None  # a hard Stop can keep the old text, not this selection's authorial flags
            if not retained and (request is None or "answer" in request):
                answer_by_forced(tools_ctx, ctx.accumulated_usage, candidate)
            if not stop_now:
                if request is not None and candidate is not None:
                    _dispatch_forced_work_replies(ctx.tools, llm_trace, pending_replies, retained=retained)
                ctx.accumulated_usage.update(_best_effort_extracted=True, terminal_origin=TERMINAL_ORIGIN_MODEL_FINAL)
                plan_suffix = (_loop()._plan_gate_disclosure(tools_ctx, llm_trace, forced_reason=reason_code)
                               if tools_ctx is not None else "")
                set_terminal_plan_review_open(ctx.accumulated_usage, plan_suffix)
                cut = forced_response_cut(response_meta) if isinstance(request, dict) else ""
                set_terminal_host_notice(ctx.accumulated_usage, plan_suffix, _loop()._forced_orphan_note(ctx), (
                    f"The provider cut this reply at its output limit ({cut}) after its completion request; anything "
                    "the model meant to add after that request is not here.") if cut else "",
                    UNREAD_WORDS if candidate is not None and candidate.overtaken else "")
                if isinstance(getattr(tools_ctx, "_presence_forced_pending", None), dict):
                    tools_ctx._presence_forced_declaration = tools_ctx._presence_forced_pending
            carry_forced_selection(tools_ctx, request, candidate, retained=retained)
            if candidate is not None and (author := response_meta.get("author_model")) and (
                    request or not (retained or incomplete or control_degraded)):
                from ouroboros.loop_model_call import observe_authoring_response
                clear_carried_excluded_pin(tools_ctx); observe_authoring_response(tools_ctx, author, forced=True)
                accept_handover_selection(tools_ctx, llm_trace, request or {}, forced_model=author)
                publish_start_outcome(None if stop_now else response_meta.get("start_answer"))
            if not stop_now:
                if control_degraded and request is None and candidate is not None:
                    llm_trace.setdefault("reasoning_notes", []).append(
                        "Forced finalization received an invalid delivery-control object; preserved the retained complete answer.")
                _loop()._record_forced_finalization(ctx, llm_trace, reason_code=reason_code, source="model", candidate=candidate)
    if stop_now:
        return _handle_direct_turn_hard_stop(ctx, candidate if keep_reply else None)
    if keep_reply:
        if isinstance(request, dict):  # this accepting exit publishes the author's sentence and comparison
            # through the ordinary transfer of the selection ``carry_forced_selection`` made: its gist and fold, with
            # this attempt as the writer of a sentence its call wrote, and the confirmed reply target, so a
            # deadline/budget wrap-up that accepted finish_task(about_work=…) never loses the addressee of its answer.
            from ouroboros.delivery_facts import accepted_completion
            if request.get("action") == "stop" and candidate is not None:
                record_stopped_completion(llm_trace, {**request, "source": "forced_completion"}, candidate)
            accepted_completion(tools_ctx, ctx.accumulated_usage)
            ctx.accumulated_usage.pop("settled_messages", None)  # my human can continue such an ending: it names none, as a stop
            from ouroboros.swarm_receipt import retain_comparison
            retain_comparison(tools_ctx)
        return candidate.full_text if candidate is not None else extracted, ctx.accumulated_usage, llm_trace
    from ouroboros.llm_claudexor import content_refusal_display, is_content_refusal_kind
    notice = "" if provider_terminal else (content_refusal_display(failure_kind) if is_content_refusal_kind(failure_kind) else "")
    source = "host_fallback"
    if failure_kind == HOST_DISPATCH_WITHHELD:
        source, _ = _loop().provider_no_call_source(ctx.accumulated_usage, False)
        if not provider_terminal:  # the provider-unavailable caller already projects its own notice
            notice = _loop()._provider_terminal_fallback_text(ctx.accumulated_usage, round_idx=ctx.round_idx,
                is_context_overflow=False, is_transport_wait=False, waited_sec=0.0, is_deadline_exhausted=False)
    return _loop()._forced_fallback_result(
        ctx, llm_trace, fallback_text, reason_code, source=source, provider_terminal=provider_terminal,
        host_words=fallback_host_words, provider_notice=notice)
