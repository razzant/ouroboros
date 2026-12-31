"""Provisional routes share one view boundary. Only an adopted trial owns the work's transcript."""

from __future__ import annotations

import copy
import math
from time import time
from typing import Any

from ouroboros.context_assembly_trace import carry_contributions, settle_copied_contributions
from ouroboros.failure_classification import retry_key
from ouroboros.loop_routes import working_messages_on_model_switch
from ouroboros.transcript_prefix import restore_view_stamps


def _adopt_fallback_route(ctx: Any, candidate: Any, messages: list, tool_schemas: list, mode: str) -> tuple:
    """An answered fallback adopts its sanitized transcript and its rows' notes, measured plan and priced schema list.

    The loop and discovery still hold the resident list by reference. The accepted call already recorded the
    measured facts; never replace them with a raw estimate or replay its reasoning to another family unsanitized."""
    from ouroboros.compatible_profiles import end_fallback_trial
    from ouroboros.context_renewal import retain_adopted_native_sources

    slot = candidate.tools._ctx
    retain_adopted_native_sources(messages, candidate.messages,
                              source_target=(getattr(slot, "drive_root", None), getattr(slot, "task_id", "")))
    ctx.active_model, ctx.active_use_local = candidate.active_model, candidate.active_use_local
    messages[:] = candidate.messages  # the selection's sent facts are history, distinct from the adopted route
    if tool_schemas is not None:
        tool_schemas[:] = candidate.tool_schemas
    plan = candidate.context_fit_plan
    settle_copied_contributions(slot, messages)
    slot.active_model, slot.active_use_local = candidate.active_model, candidate.active_use_local
    end_fallback_trial(slot, adopted=True)
    if plan is not None:
        slot.context_fit_plan, slot.messages, slot.active_context_mode = plan, messages, mode
        _adopt_view_facts(slot, plan, mode)
    return ctx.active_model, ctx.active_use_local, plan, mode


def _fallback_rows(source, model, slot=None):
    """Copy the acting frame; no route may inherit another trial's narrowing or its names, even in the same family (its notes: ``carry_contributions``)."""
    plan, messages, schemas, mode, acting, *stamps = source
    rows = working_messages_on_model_switch(messages, acting, model, trial=True)
    rows = copy.deepcopy(messages) if rows is messages else rows
    carry_contributions(slot, messages, rows)
    restore_view_stamps(slot, *stamps)
    return plan, rows, None if schemas is None else list(schemas), mode


def _adopt_view_facts(tool_ctx: Any, plan: Any, mode: str) -> None:
    """The view fact of the projection now sent: on the task context and in the task trace."""
    receipt = dict(getattr(plan.projection(mode), "memory_facts", None) or {})
    if not receipt:
        return
    from ouroboros.memory_floor import trace_facts
    from ouroboros.memory_inventory import VIEW_TRACE_KEY

    tool_ctx.memory_view_facts = trace_facts(receipt)
    trace = getattr(tool_ctx, "_execution_trace", None)
    if isinstance(trace, dict):
        trace[VIEW_TRACE_KEY] = dict(tool_ctx.memory_view_facts)


# A received overload may buy one change of order, never another model request of its own.
# The ticket and the pre-dispatch claim are distinct: a manual choice can cancel the first,
# but cannot settle the second. Both travel with the round's saved usage.
TICKET = "_overload_return"
CLAIM = "_overload_claim"
SETTING = "OUROBOROS_RETURN_AFTER_OVERLOAD"
POLICY = "_return_after_overload_enabled"


def enabled() -> bool:
    from ouroboros.config import runtime_setting
    return runtime_setting(SETTING, "").lower() in ("true", "1")


def on_adoption(slot, usage, failure, role, choice, answer, index, primary, answered):
    """Only a *received* typed refusal of the work's primary and an automatic answering spare qualify."""
    from ouroboros.lead_fact import attempt_source, is_integrating_focus
    from ouroboros.primary_route_observation import _request_binding

    if primary or attempt_source(choice) != "fallback":
        usage.pop(TICKET, None)
        return
    if not answered or not is_integrating_focus(slot) or getattr(slot, "route_wait_on_primary", False):
        return
    from ouroboros._usage_response import INTERMEDIATE_FINISH_REASONS, OUTPUT_LIMIT_FINISH_REASONS
    facts = getattr(slot, "_round_response_facts", None) or {}
    if (str(facts.get("finish_reason") or "").strip().lower() in INTERMEDIATE_FINISH_REASONS | OUTPUT_LIMIT_FINISH_REASONS
            or facts.get("later_output_limit") or facts.get("response_status") == "incomplete"):
        return
    target = getattr(slot, "primary_route", None) or {}
    spare = _request_binding(answer)
    if not spare or not role.startswith("fallback:"):
        return
    pending = usage.get(TICKET)
    if pending and not pending.get("spent"):  # B -> C inherits the clock, not a new delay
        pending.update(spare=spare, spare_role=role)
        return
    until = failure.get("retry_after_until_ts")
    if (failure.get("overload_without_work") and failure.get("failure_code") == "provider_transient"
            and failure.get("attempt_custody_state") == "settled" and failure.get("attempt_end_known") is not False
            and failure.get("failure_cause") == "overload" and failure.get("failure_generation") in ("unknown", "not_started")
            and failure.get("model_role") == target.get("role") and failure.get("round") == index
            and type(until) in (float, int) and math.isfinite(until) and until > 0 and usage.get(POLICY)
            and (requested := _request_binding(failure)) and retry_key(requested) != retry_key(spare)):
        usage[TICKET] = dict(primary=requested, role=target["role"], spare=spare, spare_role=role,
                             after=until, until=failure["retry_after_until_iso"], opened=index,
                             refusal=failure["llm_call_id"], owner=getattr(slot, "_owner_model_applied_id", None))


def return_hold(binding, recovery):
    """The ordinary walk still sees the primary (for loss ordering), but cannot re-dial it under an alias."""
    ticket = recovery.usage.get(TICKET)
    if ticket and retry_key(binding) == retry_key(ticket["primary"]):
        if ticket.get("spent") == recovery.round_idx:
            return "the automatic primary trial was already taken this round"
        if time() < ticket["after"]:
            return "the primary's Retry-After has not elapsed"
        if not ticket.get("spent") and ticket["opened"] == recovery.round_idx:
            return "the automatic return needs a fresh round"
    return ""


def holds_letter(call, letter):
    """Defer a live letter only if its pin would put the send back on the held primary."""
    if getattr(letter, "live_entry", None) is None:
        return False
    pin = letter.route.get("credential_profile_id")
    ticket = call.accumulated_usage.get(TICKET)
    return bool(pin and ticket and retry_key((call.active_model, call.active_use_local, pin)) == retry_key(ticket["primary"]))


def _bindings(call, ticket):
    from ouroboros.lead_fact import attempt_source, live_primary_candidate, named_route_binding
    from ouroboros.model_wait import current_model_wait
    from ouroboros.route_rules import keeps_local

    slot = call.tools._ctx
    primary = getattr(slot, "primary_route", None) or {}
    if (not call.accumulated_usage.get(POLICY) or primary.get("role") != ticket["role"] or not primary.get("model")
            or getattr(slot, "route_wait_on_primary", False) or getattr(slot, "exact_model_route", False)
            or getattr(slot, "_owner_model_applied_id", None) != ticket["owner"]
            or attempt_source(getattr(slot, "route_choice", None)) != "fallback"):
        return None
    overrides = getattr(current_model_wait(), "overrides", None)
    model, role, local, _ = live_primary_candidate(slot, dict(primary), overrides)
    target = named_route_binding(model, local, role, overrides=overrides, tool_ctx=slot)
    acting_role = getattr(call.context_fit_plan, "model_role", None) or getattr(slot, "_lead_role", "")
    spare = named_route_binding(call.active_model, call.active_use_local, acting_role, overrides=overrides, tool_ctx=slot)
    if (acting_role == ticket["spare_role"] and retry_key(spare) == retry_key(ticket["spare"])
            and retry_key(target) == retry_key(ticket["primary"]) and not keeps_local(slot, *target[:2])):
        return target
    return None


def try_return(call, episode, walk):
    """At the sealed ordinary round only. None means the acting route still has its ordinary turn."""
    from ouroboros.loop_llm_call import round_sent_before, TIMEOUT_REPEAT_KEY
    from ouroboros.loop_output_exhaustion import RECORD_KEYS
    from ouroboros.transport_custody import round_provider_outcome_unknown

    usage, slot = call.accumulated_usage, call.tools._ctx
    ticket = usage.get(TICKET)
    if not ticket or ticket.get("spent") == call.round_idx:
        return None
    if not (target := _bindings(call, ticket)) or (ticket.get("spent") and time() >= ticket["after"]):
        usage.pop(TICKET, None)
        return None
    if ticket.get("spent") or call.round_idx <= ticket["opened"]:
        return None
    ticket["opened"] = call.round_idx  # a redial, even after a yield, is not a fresh turn
    if (time() < ticket["after"] or episode is not None or round_sent_before(usage, call.round_idx)
            or round_provider_outcome_unknown(usage) or TIMEOUT_REPEAT_KEY in usage or any(k in usage for k in RECORD_KEYS)
            or getattr(slot, "_late_report_ref", None) or getattr(slot, "_primary_return_requested", None)):
        return None
    from ouroboros import routing_wait
    from ouroboros.project_placement import append_placement_notice
    routing_wait.append_routing_receipts(call)
    append_placement_notice(slot, call.messages)
    trial = PrimaryTrial(call, ticket, target)
    return walk(ctx=slot, returning=trial, **{key: getattr(call, key) for key in (
        "llm", "tools", "messages", "active_model", "active_use_local", "tool_schemas", "active_effort", "max_retries",
        "drive_logs", "task_id", "round_idx", "event_queue", "accumulated_usage", "task_type", "emit_progress",
        "context_fit_plan", "active_context_mode")})


class PrimaryTrial:
    """A trial has the normal route walk's fit and adoption but no failed predecessor or resource wait."""

    def __init__(self, call, ticket, target):
        self.acting, self.ticket, self.target = call, ticket, target
        self.spare = copy.copy(call.tools._ctx)  # pre-trial route, context plan, pending facts, and held view
        self.claimed = False
        self.partial = ""

    def __call__(self, reservation):
        from ouroboros import working_checkpoint
        from ouroboros.model_wait import ModelWaitInterrupted
        from ouroboros.route_choice import ROUTE_MOVED_WAKE
        from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed

        call = self.acting
        if self.claimed:
            raise PhysicalAttemptPreconditionFailed("primary trial already claimed", attempt_id=reservation.attempt_id)
        self.claimed = True
        call.accumulated_usage[CLAIM] = dict(task_id=call.task_id, attempt_id=reservation.attempt_id,
                                             ledger_root=str(reservation.drive_root), model=self.target[0])
        working_checkpoint.save_model_call(require_scope=True, acting_view=self.spare)
        check_owner(call.tools._ctx, self.ticket)
        if _bindings(call, self.ticket) != self.target or time() < self.ticket["after"]:
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=self.ticket["role"])

    def rejects(self, usage, msg, finish, later):
        from ouroboros._usage_response import OUTPUT_LIMIT_FINISH_REASONS, usage_reply_usability
        from ouroboros.loop_output_exhaustion import reply_cut

        if (reply_cut(finish, later, msg) or str(finish or "").strip().lower() in OUTPUT_LIMIT_FINISH_REASONS | {"incomplete"}
                or usage.get("response_status") == "incomplete" or usage_reply_usability(usage, msg) == "intermediate"):
            self.partial = "The primary's partial reply was not accepted. No tools were started."
            return True
        return usage_reply_usability(usage, msg) == "unusable"

    def record_partial(self):
        if not self.partial:
            return False  # use the existing refusal/empty-response classification
        usage = self.acting.accumulated_usage
        failure = usage["_last_llm_call_meta"]
        failure.update(failure_code="provider_incomplete_response", error="The primary trial reply was incomplete.")
        usage.update(_last_llm_failure=failure, _last_llm_error_kind=failure["failure_code"], _last_llm_error=failure["error"])
        return True

    def run(self, prepare, adopt, restore, recovery):
        from ouroboros.loop_output_exhaustion import trial_call
        from ouroboros.loop_routes import walk_fenced
        from ouroboros.loop_transport import append_unknown_recovery_input, fallback_chain_allowed
        from ouroboros.primary_route_observation import failed_attempt_facts, own_call_record, tell_failed_attempt

        call, ticket = self.acting, self.ticket
        usage, slot = call.accumulated_usage, call.tools._ctx
        if any(recovery.holds(self.target)) or recovery.denials:
            return None
        model, local, account = self.target
        trial = prepare(model, local, ticket["role"], True, "", checked=account)
        # A different pin of the same model is a different destination, too.
        for row in trial.messages:
            row.pop("nativeContinuation", None)
        ticket["spent"] = call.round_idx
        trial.attempt_cap, trial.overload_trial = 1, self
        trial.messages.append({"role": "user", "content": "[SYSTEM NOTICE]\n[Primary trial] The provider's Retry-After "
            "elapsed. This is the next real request, not a health check. Only a usable whole reply returns this work to its primary."})
        before = usage.get("_last_llm_call_meta")
        slot._pending_handover_reason = "overload_return"
        call.emit_progress(f"Retry-After elapsed. Trying the next request on {model}; {call.active_model} is still acting.")
        from ouroboros.utils import utc_now_iso
        original_turn = getattr(slot, "model_turn_state", None)
        if original_turn is not None:
            slot.model_turn_state = copy.copy(original_turn)
            slot.model_turn_state.envelope = None
            slot.model_turn_state.layouts = dict(original_turn.layouts)
        request = dict(requested_binding=self.target, reason="overload_return", refusal=ticket["refusal"],
                       retry_after_until_ts=ticket["after"], status="requested", at=utc_now_iso())
        slot._primary_return_requested = request
        try:
            msg, cost, mode = trial_call(trial, restore)
        except BaseException:
            slot.model_turn_state = original_turn
            raise
        finally:
            if getattr(slot, "_primary_return_requested", None) is request:
                slot._primary_return_requested = None
        if msg is not None:
            own = own_call_record(usage, True, before, None)
            call.active_model, call.active_use_local, call.context_fit_plan, mode = adopt(trial, mode, own, answered=True)
            return msg, cost, mode
        facts = failed_attempt_facts(usage, model, local)
        slot.model_turn_state = original_turn
        restore()
        slot._deferred_resource_refusal = None
        kind = str(usage.get("_last_llm_error_kind") or "")
        call.emit_progress(f"No usable primary answer ({kind or 'not sent'}). {call.active_model} remains selected.")
        if walk_fenced(slot, usage) or (kind == "provider_outcome_unknown" and not fallback_chain_allowed(
                slot, kind, None, usage, primary_acting=False)):
            return None, cost, call.active_context_mode
        failure = usage.get("_last_llm_failure") or {}
        if (until := failure.get("retry_after_until_ts")):
            ticket["after"] = until
        if kind == "provider_outcome_unknown":
            ticket["lost"] = (usage.get("_pending_transport_outcome") or {}).get("physical_attempt_id")
            append_unknown_recovery_input(call.messages, usage, dict(usage.get("_pending_transport_outcome") or {}),
                lead="The primary trial ended without a usable answer; the acting fallback continues.", continuation="configured_route")
        if self.partial:
            call.messages.append({"role": "user", "content": "[SYSTEM NOTICE]\n" + self.partial})
        else:
            tell_failed_attempt(call.messages, facts, call.active_model)
        check_owner(slot, ticket)
        return None


def check_owner(slot, ticket):
    from ouroboros import owner_model
    from ouroboros.model_wait import ModelWaitInterrupted

    control = owner_model.read_current(slot).get("owner_model") or {}
    if control.get("request_id") and control["request_id"] != getattr(slot, "_owner_model_applied_id", None):
        raise ModelWaitInterrupted("owner_model", role=ticket["role"])


def follow_claim(call):
    """The next physical reservation supersedes the saved primary claim, never an unrecorded attempt.

    Ordinary retries remain the transport's. Only the living receiver may continue after a loss;
    the checkpoint records whose request might have left if that receiver disappears.
    """
    usage = call.accumulated_usage
    ticket = usage.get(TICKET)
    if (not ticket or ticket.get("spent") != call.round_idx or call.overload_trial
            or call.physical_send_claim is not None):
        return

    def claim(reservation):
        from ouroboros import working_checkpoint

        usage[CLAIM] = dict(task_id=call.task_id, attempt_id=reservation.attempt_id,
                            ledger_root=str(reservation.drive_root), model=call.active_model)
        working_checkpoint.save_model_call(require_scope=True, model_call=call)
        check_owner(call.tools._ctx, ticket)

    call.physical_send_claim = claim


def exhausted_loss(limit, model, rows, waiter):
    """End a lost trial only if *all* its alternatives are held by final refusals.

    The spent primary cannot be dialled again. A transient failure of the acting spare
    or a further alternative must still get the usual paced recovery, not this terminal.
    """
    from ouroboros.failure_classification import RecoveryRoutes
    from ouroboros.loop_transport import _acting_binding
    from ouroboros.loop_routes import held_acting_key, walk_route_hold
    from ouroboros.primary_route_observation import _prepared_binding

    usage, index, slot = limit.accumulated_usage, limit.round_idx, limit.tools._ctx
    ticket = usage.get(TICKET) or {}
    pending = usage.get("_pending_transport_outcome") or {}
    if not (ticket.get("spent") == index and ticket.get("lost")
            and ticket["lost"] == pending.get("physical_attempt_id")):
        return False
    recovery = RecoveryRoutes(usage, index, llm=limit.llm)
    local = bool(getattr(slot, 'active_use_local', False))
    if not held_acting_key(usage, index, model, local, limit.llm) and not (
            (acting := _acting_binding(slot, model)) and recovery.holds(acting)[1]):
        return False
    for name, role, local, _ in rows:
        binding = _prepared_binding(slot, name, local, role, waiter)
        held = walk_route_hold(binding, recovery)
        if not held or held[0] == "retry_after":
            return False
    return True


def interrupted(usage):
    """An interrupted provisional send has no live receiver to vouch for a safe continuation."""
    import logging
    from ouroboros import usage_store

    claim = usage.get(CLAIM)
    if not claim:
        return False
    try:
        with usage_store.read(claim["ledger_root"], allow_stale=True) as txn:
            row = txn.attempt(claim["attempt_id"])
    except Exception:
        logging.getLogger(__name__).warning("Cannot confirm release of the interrupted primary trial", exc_info=True)
        row = None
    if row and row.get("task_id") == claim["task_id"] and row.get("state") == "released":
        usage.pop(CLAIM)
        return False
    usage.update(_last_llm_error_kind="provider_outcome_unknown", execution_status="infra_failed", reason_code="provider_unavailable")
    usage["_pending_transport_outcome"] = dict(physical_attempt_id=claim["attempt_id"], model=claim["model"],
                                                outcome="unknown", new_generation_forbidden=True)
    return True
