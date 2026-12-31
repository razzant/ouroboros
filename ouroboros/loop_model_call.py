"""Round dispatch, context measurement and recovery, fallback models and plan rebinding."""

from __future__ import annotations

from ouroboros.context_fit import _physical_context_for_fit, extract_plain_text_from_content
from ouroboros.context_measurement import main_context_profile as _main_context_profile, measure_main_context_view as _measure_main_context_view
from ouroboros.context_assembly_trace import bind_contribution_input, carry_contributions, settle_copied_contributions

import contextlib, copy, logging, math, pathlib, queue, sys, time
from datetime import datetime, timezone

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple
from ouroboros import task_pacing, routing_wait, density_identity, window_learning
from ouroboros import loop_output_exhaustion as output_recovery
from ouroboros.capability_breakage import carried_once_dispatched, hold_round_change
from ouroboros.context_anchor import (CONTEXT_REFUSAL_ROUND_KEY, _failed_capture_is_comparable, _refusal_target, _refusal_window, reply_ran_out,
                                      _refused_candidate, _restore_context_fit_usage, _snapshot_context_fit_usage,
                                      _strict_context_shrink_predicate, lapse_round_refusal, main_input_anchor,
                                      measured_units, own_size_refusal, record_input_anchor, refused_limit, sent_reply_tokens)
from ouroboros.context_budget import (  # one rung order; dispatch stays in this driver
    BOOK_YIELD_PASSES, MAIN_REPLY_RESERVE_TOKENS, READ_PASSES, REFUSAL_PASSES, REQUIRED_BOOK_UNFIT_KEY, WHOLE_CATEGORY)
from ouroboros.context_view_facts import FALLBACK_PRESEND_SIZE_KEY, FRESH_FACTS_KEY, SIZE_REFUSAL_KEY, remember_size_refusal
from ouroboros.extension_late_result import return_account, return_processing_options, take_letter_send
from ouroboros.llm import LLMClient
from ouroboros.model_slots import local_lane_label, send_processing_options, task_model_role
from ouroboros.loop_routes import fallback_candidates as _route_candidates, skipped_denial, working_messages_on_model_switch
from ouroboros.held_note_relay import revalidate_restored
from ouroboros.loop_llm_call import CODEX_CONTENT_POLICY_DENIED, HOST_DISPATCH_WITHHELD, REBOUND_SEND_KEY, REFUSED_CANDIDATE_KEY, TIMEOUT_REPEAT_KEY, RESTORED_UNKNOWN_ROUND_KEY, round_sent_before
from ouroboros.loop_round_limits import (_coarsen_memory_view, _measure_trial_candidate, _record_presend_fit_refusal,
                                         _run_emergency_address_pass, _shorten_book_map, book_yield_due, pre_admission_size_refusal, start_unread)
from ouroboros.observability import new_execution_id
from ouroboros.physical_attempt_context import shown_fields
from ouroboros.primary_route_observation import (
    _record_authoring_handover as _record_authoring_handover, failed_attempt_facts,
    observe_authoring_response, primary_departed_on_content_refusal, project_fallback_trial,
    tell_failed_attempt, tell_fallback_trial, unasked_refusal_row, update_primary_departure_cause, with_refusal_facts)
from ouroboros.tools.registry import ToolRegistry
from ouroboros.transcript_prefix import (count_processed_send, forget_attempt_prefix, remember_attempt_prefix,
                                         restore_view_stamps, rewrite_epoch, rewrite_view, view_stamps, with_attempt_prefix)
from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed, invalidate_task_cache_splits
from ouroboros.window_learning import (ASKED, NANO_STEP_KEY, bind_send, emit_physical_mode as _emit_physical_mode, fit_route_tool_ceiling as _fit_route_tool_ceiling,
                                       HEARD, holds_low_start, in_nano, in_walk, leave_nano, nano_follows, note_bound_route, note_nano, only_long, over_refused_limit, past_estimate, route_schema_trials,
                                       step_route, stopped_by_size, unbound_route, uncounted_after_refusal, within_preparation_limit)


log = logging.getLogger("ouroboros.loop")
RESOURCE_REFUSAL_KEY = "resource_refusal"
_ROUND_WAIT_KINDS = ("transport_unavailable", "provider_outcome_unknown")


def _loop():
    """Resolve the loop facade at call time so overrides at its public bindings still apply."""
    from ouroboros import loop

    return loop


def _adopt_fallback_route(ctx: Any, candidate: _RoundModelCallContext, messages: list, tool_schemas: list, mode: str) -> tuple:
    """An answered fallback adopts its sanitized transcript and its rows' notes, measured plan and priced schema list.

    The loop and discovery still hold the resident list by reference. The accepted call already recorded the
    measured facts; never replace them with a raw estimate or replay its reasoning to another family unsanitized."""
    from ouroboros.compatible_profiles import end_fallback_trial; from ouroboros.context_renewal import retain_adopted_native_sources

    slot = candidate.tools._ctx
    retain_adopted_native_sources(messages, candidate.messages,
                              source_target=(getattr(slot, "drive_root", None), getattr(slot, "task_id", "")))
    ctx.active_model, ctx.active_use_local = candidate.active_model, candidate.active_use_local
    messages[:] = candidate.messages  # the selection's sent facts are history, distinct from the adopted route
    if tool_schemas is not None:
        tool_schemas[:] = candidate.tool_schemas
    plan = candidate.context_fit_plan
    settle_copied_contributions(slot, messages)
    slot.active_model, slot.active_use_local = candidate.active_model, candidate.active_use_local; end_fallback_trial(slot, adopted=True)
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


def _run_cross_model_fallback_chain(
    *, llm, ctx, tools, messages, active_model, active_use_local, tool_schemas,
    active_effort, max_retries, drive_logs, task_id, round_idx, event_queue,
    accumulated_usage, task_type, emit_progress, context_fit_plan,
    active_context_mode, passive_move: bool = False,
) -> tuple:
    """Try configured alternatives before waiting. Recover an eligible unknown with facts only (a new, possibly
    charged generation). A readable accepted operation or spent deadline stops the walk. After a Codex denial
    only other routes may try and any unknown ends the round. Otherwise an unanswered outage or unknown keeps its wait."""
    from ouroboros.failure_classification import RecoveryRoutes, attempts_per_model, fallback_attempt_announcer
    from ouroboros.loop_transport import (append_unknown_recovery_input, fallback_last_attempt_words, fallback_reason_text,
                                          fallback_trial_evidence)
    from ouroboros.lead_fact import adopt_fallback, fallback_trial_choice, named_route_binding, prepare_primary_trial, prepared_attempt, refused_call_binding, walk_choice
    from ouroboros.compatible_profiles import end_fallback_trial; from ouroboros.model_wait import current_model_wait
    from ouroboros.route_health import API_KEY_WAIT_REASONS
    from ouroboros.transport_custody import mixed_call, received_terminal_failure, restorable_provider_failure, round_provider_outcome_unknown
    from ouroboros.loop_llm_call import RETRY_ATTEMPTS_SPENT_KEY, RETRY_WALL_EXHAUSTED_KEY
    from ouroboros.primary_route_observation import (_prepared_binding, failure_facts, fallback_adoption_text, fallback_route_words,
        own_call_record, route_facts_text, settle_unsent_walk, turn_reason)

    def _disclose_unknown(target: List[Dict[str, Any]], lead: str) -> None:
        # A NEW generation after an eligible unknown outcome names the unknown attempt it follows; each caller says what it sends.
        if accumulated_usage.get("_pending_transport_outcome") or str(accumulated_usage.get("_last_llm_error_kind") or "") == "provider_outcome_unknown":
            append_unknown_recovery_input(target, accumulated_usage, dict(accumulated_usage.get("_pending_transport_outcome") or {}),
                                          lead=lead, continuation="configured_route")

    def _asks_owner() -> bool:  # the eligible refusal still has to clear the walk's custody checks
        reason = deferred.fact.get("transport_reason", "") if deferred is not None else ""
        # A round that met a typed denial recovers none of its unknown attempts, so an earlier one holds back no quota card.
        return (not recovering_output and task_type != "presence" and deferred is not None and not _own_wait()
                and (reason not in API_KEY_WAIT_REASONS
                     or not round_provider_outcome_unknown(accumulated_usage)
                     or declined_in_round(accumulated_usage, round_idx)))

    def round_cause():
        kind = accumulated_usage.get("_last_llm_error_kind")
        return {"failure": skipped_denial(accumulated_usage, failure_facts(accumulated_usage)), "restored": {
            key: accumulated_usage.get(key) for key in ("_last_llm_error_kind", "reason_code",
                RETRY_WALL_EXHAUSTED_KEY, RETRY_ATTEMPTS_SPENT_KEY)},
            "size": accumulated_usage.get(SIZE_REFUSAL_KEY) if kind == "context_overflow" else None}

    held_choices = dict(waiter.overrides) if (waiter := current_model_wait()) is not None else {}  # the entries, not copies
    primary_context_usage = _snapshot_context_fit_usage(accumulated_usage)
    attempt_cap = attempts_per_model()
    entry_model, entry_kind = active_model, str(accumulated_usage.get("_last_llm_error_kind") or "")
    def _own_wait() -> bool:  # read at each use: the walk may meet the round's typed denial on the way (owner, 15.12)
        return entry_kind in _ROUND_WAIT_KINDS and not declined_in_round(accumulated_usage, round_idx)
    entry = round_cause()
    reached = entry_failure = entry["failure"]
    deciding = entry if entry_kind == "context_overflow" or restorable_provider_failure(entry_failure) else None
    if entry_kind == "context_overflow" and entry_failure:  # the round's verdict (a recognition at the seam), not the first filing
        entry_failure = {**entry_failure, "failure_code": entry_kind}
    facts = failed_attempt_facts(accumulated_usage, active_model, active_use_local)  # each candidate reads its own predecessor's
    slot, source = tools._ctx, (context_fit_plan, messages, tool_schemas, active_context_mode, active_model, view_stamps(tools._ctx))
    quota_held = [(slot._deferred_resource_refusal, None)] if getattr(slot, "_deferred_resource_refusal", None) else []
    slot._deferred_resource_refusal = None  # every kept refusal in walk order, each with the call that refused it
    accumulated_usage.pop(RESOURCE_REFUSAL_KEY, None)  # provisional until the walk knows which request ended it
    first_refusal, deferred, deferred_candidate = held_refusal(accumulated_usage, quota_held, waiter, round_idx)  # never an unrelated primary
    held_fields = ("_answer_binding", "_route_left_out_tool_names", "_route_left_out_tool_purposes", "_primary_view", "_pending_handover_reason", "route_choice")
    acting_fields = {key: getattr(slot, key, None) for key in held_fields}; acting_carried = dict(getattr(slot, "_carried_excluded_pins", None) or {})

    def restore_acting_view():
        slot.context_fit_plan, slot.messages, slot.active_context_mode = context_fit_plan, messages, active_context_mode
        slot.active_model, slot.active_use_local = active_model, active_use_local; end_fallback_trial(slot, acting_carried, adopted=False)
        for key in held_fields[:4] if getattr(slot, "_switch_role", None) else held_fields:  # a handed-over route keeps its choice and reason
            setattr(slot, key, acting_fields[key])
        if context_fit_plan is not None:
            _adopt_view_facts(slot, context_fit_plan, active_context_mode)
        _restore_context_fit_usage(accumulated_usage, primary_context_usage)
        settle_copied_contributions(slot)  # the failed trial's copies go; the restored rows kept their notes
        restore_view_stamps(slot, source[5])  # so do the names of its rewrites, before the claim below saves them
        output_recovery.trial_left()  # a trial's saved claim is replaced once by the view the walk returns to

    def prepare(model, use_local, role, is_primary, predecessor, *, checked, defer=True, rest=()):  # one account for its fit and its send
        checked, ptf = prepare_primary_trial(slot, role, model, use_local, is_primary, checked, waiter)
        basis, rows, schemas, mode, trial = *_fallback_rows(source, model, slot), None
        if is_primary is not None:
            tell_failed_attempt(rows, predecessor, fallback_route_words(slot, model, use_local, role, waiter, pin_note=True))
            trial = tell_fallback_trial(rows, tool_ctx=slot, model=model, use_local=use_local, role=role, waiter=waiter,
                held=held_choices.get(role), is_primary=is_primary, usage=accumulated_usage, round_idx=round_idx)
        plan, mode = _loop()._rebind_context_fit_plan(basis, tools, rows, model=model, use_local=use_local,
            start_mode=mode, tool_schemas=schemas, model_role=role, model_route={}, credential_profile_id=checked,
            publish=is_primary is None, long_to_nano=True)  # no round of its own to make room in: the form that holds this length
        if is_primary is None:  # an already acting route retries in its own canonical lists
            messages[:] = rows
            settle_copied_contributions(slot, messages)
            if tool_schemas is not None:
                tool_schemas[:] = schemas
            rows, schemas = messages, tool_schemas
        slot.context_fit_plan, slot.messages, slot.active_context_mode, slot._in_fallback_trial, slot._primary_trial_follows = plan, rows, mode, is_primary is not None, ptf
        return _loop()._RoundModelCallContext(llm=llm, messages=rows, tools=tools, context_fit_plan=plan,
            active_model=model, tool_schemas=schemas, active_effort=active_effort, max_retries=max_retries,
            drive_logs=drive_logs, task_id=task_id, round_idx=round_idx, event_queue=event_queue,
            accumulated_usage=accumulated_usage, task_type=task_type, active_use_local=use_local,
            active_context_mode=mode, drive_root=pathlib.Path(drive_logs).parent,
            attempt_cap=1 if recovering_output else attempt_cap, model_role=role, emit_progress=emit_progress,
            defer_resource_wait=defer, output_recovery_fallback=recovering_output,
            fallback_is_primary=is_primary, fallback_source=source if is_primary is not None else None,
            fallback_trial=trial, fallback_predecessor=predecessor, fallback_entry_failure=entry_failure,
            fallback_held_override=held_choices.get(role) if is_primary is not None else None,
            walk_rest=rest, walk_recovery=recovery, checked_account=checked)  # catalogue_optional reads the live leave at each send

    def adopt(call, mode, own_call, *, answered, fresh=True):
        shown = messages[0] if messages else None
        model, local, plan, mode = _adopt_fallback_route(ctx, call, messages, tool_schemas, mode)
        if plan is not None:
            publish_rebound_view(tools, plan, mode, messages, tool_schemas, source[3], shown)
        role = getattr(plan, "model_role", None) or call.model_role
        is_primary = call.fallback_is_primary
        entry_role = str(getattr(context_fit_plan, "model_role", "") or getattr(slot, "primary_route", {}).get("role", "") or "main")
        update_primary_departure_cause(
            accumulated_usage, slot, model=model, use_local=local, role=role,
            entry_model=entry_model, entry_use_local=active_use_local, entry_role=entry_role,
            entry_failure=entry_failure, round_idx=round_idx, answered=answered, waiter=waiter)
        slot._route_facts_pending = "" if is_primary else route_facts_text(slot, model=model, use_local=local, role=role,
            failed_model=entry_model, failure=entry_failure, waiter=waiter, usage=accumulated_usage,
            round_idx=round_idx, answered=answered, own_call=own_call)
        if not is_primary:
            slot.route_wait_on_primary = False
        adopt_fallback(slot, is_primary, entry_failure, role, fallback_trial_choice(slot, call, waiter))
        if not answered:
            count_processed_send(call, adopted=True)  # before the save: the checkpoint carries the base it departs from
        output_recovery.trial_left(adopted=True, answered=answered)  # a no-reply end is saved with the adopted route
        emit_progress(fallback_adoption_text(slot, model, local, role, waiter, accumulated_usage,
                                             answered=answered, own_call=own_call, fresh=fresh))
        return model, local, plan, mode

    rows = _route_candidates(tools._ctx, active_model, active_use_local, str(getattr(context_fit_plan, "model_role", "") or ""), waiter)
    recovery = RecoveryRoutes(accumulated_usage, round_idx, passive_move=passive_move, llm=llm)
    tried, skipped, recovering_output = [], [], output_recovery.ready_for_fallback(accumulated_usage)  # skips: this walk's
    previous_model, previous_use_local, kept = active_model, active_use_local, turn_reason(accumulated_usage)
    msg, adopted, fresh, restore_cause, skip, mixed = None, False, True, False, None, False
    for index, (fallback_model, fallback_role, fallback_use_local, is_primary) in enumerate(rows):
        binding = named_route_binding(fallback_model, fallback_use_local, fallback_role, overrides=waiter.overrides if waiter else None, tool_ctx=slot)
        if recovering_output and not output_recovery.fallback_untried(accumulated_usage, binding):
            continue  # an already-tried output-recovery route leaves the walk's facts as they were
        if (deadline := _loop()._task_deadline_epoch(tools)) and time.time() >= deadline:
            break
        asked = fallback_route_words(tools._ctx, fallback_model, fallback_use_local, fallback_role, waiter, pin_note=True)
        if held := walk_route_hold(binding := _prepared_binding(slot, fallback_model, fallback_use_local, fallback_role, waiter), recovery):  # as it is sent
            recovery.report_skip(binding, *held, lambda why: emit_progress(f"⚡ Fallback: the request to {asked} was not sent: {why}."))
            continue
        reason = str(accumulated_usage.get("_last_llm_error_kind") or "")
        previous = (f" after the request to {skipped[-1]['route']} {skip.get('ended') or 'was not sent.'}" if skip else
                    fallback_reason_text(accumulated_usage, previous_model, previous_use_local, entry=not tried, fresh=fresh))
        _disclose_unknown(messages, "The previous attempt ended without a usable answer; the host is trying a configured alternative.")
        rest = rows[index + 1:]
        from ouroboros.loop_routes import _route_follows as _real_rf
        nxt = sendable_routes(accumulated_usage, rest, waiter, round_idx, recovery, tool_ctx=slot)
        defer = (recovering_output or task_type == "presence" or _own_wait() or _asks_owner()
                 or (_route_follows(nxt, tool_ctx=slot) if _route_follows is _real_rf else _route_follows(nxt)))
        candidate_call = prepare(binding[0], binding[1], fallback_role, is_primary, facts, checked=binding[2], defer=defer, rest=rest)
        if recovering_output and not output_recovery.fallback_untried(accumulated_usage, output_recovery.binding(candidate_call)):
            restore_acting_view(); continue
        announce = fallback_attempt_announcer(
            emit_progress, f"⚡ Fallback: trying {asked}{' (primary)' if is_primary else ''}{previous}",
            task_id=task_id, round_idx=round_idx, model=fallback_model)
        setattr(candidate_call, "_on_presend_admit", announce)
        if (candidate_call.context_fit_plan is None
                or getattr(sys.modules.get("ouroboros.loop"), "_call_round_model", _call_round_model) is not _call_round_model):
            announce()
        tried.append(fallback_model)
        failure_before, meta_before = accumulated_usage.get("_last_llm_failure"), accumulated_usage.get("_last_llm_call_meta")
        before_size, first_ref = accumulated_usage.get(SIZE_REFUSAL_KEY), len(accumulated_usage.get("llm_call_refs", ()))
        before_capture = _loop().last_physical_attempt_capture()
        tools._ctx._pending_handover_reason = reason or "fallback"
        msg, _cost, candidate_mode = output_recovery.trial_call(candidate_call, restore_acting_view)
        if candidate_call.after_resource_wait:  # a new outcome need not carry another resource refusal
            quota_held.clear()
            first_refusal = deferred = deferred_candidate = deciding = None
        fresh = accumulated_usage.get("_last_llm_failure") is not failure_before  # a gate can keep the earlier attempt's row
        if msg is None:
            keep_refusal = bool(deciding and deciding["restored"]["_last_llm_error_kind"] in {"context_overflow", "bad_request"})
            restore_cause, skip, candidate_failure = fallback_trial_evidence(
                accumulated_usage, before_size, first_ref, before_capture, _loop().last_physical_attempt_capture(),
                fresh=fresh, keep_request_refusal=keep_refusal)
            # an unsent end over a sent earlier variant: no "was not sent", and no verdict over the routes that answered
            mixed = bool(not skip and fresh and not candidate_failure and any(map(mixed_call, accumulated_usage.get("llm_call_refs", ())[first_ref:])))
            if skip:
                skipped.append({**skip, "route": asked, "model": fallback_model})
            elif not mixed:
                reached = candidate_failure
                if candidate_failure:
                    announce()  # one-shot fallback when a stub transport bypasses physical_fit_predicate
            if not (mixed or skip and "words" in skip) or accumulated_usage.get("_last_llm_error_kind") == HOST_DISPATCH_WITHHELD:
                kept = turn_reason(accumulated_usage)  # a newer refusal of the host itself must stand too
            if withheld := accumulated_usage.get("_last_llm_route_withheld"):
                deciding = deciding and {**deciding, "withheld": withheld}
            elif fresh and not restore_cause and not mixed and (deciding is not None or restorable_provider_failure(failure_facts(accumulated_usage))):
                deciding = round_cause()
        else:
            announce()  # one-shot fallback when a stub transport answered without calling physical_fit_predicate
        previous_model, previous_use_local = candidate_call.active_model, candidate_call.active_use_local
        refusal, slot._deferred_resource_refusal = getattr(slot, "_deferred_resource_refusal", None), None
        if msg is None and not recovering_output and refusal:
            quota_held.append((refusal, candidate_call, refused_call_binding(refusal, candidate_call, fallback_role, waiter)))
        # A model that declined on another account has no wait to cure that; another model's eligible wait stays.
        first_refusal, deferred, deferred_candidate = held_refusal(accumulated_usage, quota_held, waiter, round_idx)
        if msg is not None or (not recovering_output and accumulated_usage.get("_last_llm_error_kind") == output_recovery.KIND
                               and not accumulated_usage.get("_pending_transport_outcome")):
            own_call = own_call_record(accumulated_usage, msg is not None, meta_before, failure_before)
            active_model, active_use_local, context_fit_plan, active_context_mode = adopt(
                candidate_call, candidate_mode, own_call, answered=msg is not None, fresh=fresh)
            adopted = True
            break
        facts = failed_attempt_facts(accumulated_usage, previous_model, previous_use_local, fresh=fresh)  # before its fit facts leave
        restore_acting_view()
        if _walk_fenced(tools._ctx, accumulated_usage) or (not recovering_output and str(
                accumulated_usage.get("_last_llm_error_kind") or "") == "llm_output_exhausted"):
            break  # an exhausted candidate replied unusably: its outcome is the round's, no further route is dialed
    if tried and not adopted:  # before any wait or re-aim
        route_name = local_lane_label(previous_model, previous_use_local)
        if skip:
            why = " because it did not fit that context window" if skip.get("size") else ""
            emit_progress(f"⚡ Fallback: the request to {route_name} {skip.get('ended') or f'was not sent{why}.'}")
        else:
            emit_progress(f"⚡ Fallback: the last attempt, on {route_name}"
                          f"{fallback_last_attempt_words(accumulated_usage, previous_model, fresh=fresh)}")
    elif not tried and (unasked := unasked_refusal_row(accumulated_usage, active_model, active_use_local)):
        emit_progress(unasked)  # every configured route was passed over: the refusal's own row, no attempt claimed
    settle_unsent_walk(accumulated_usage, kept, (skip or ({"words": ""} if mixed else None)) if msg is None and not adopted else None)
    fenced = msg is None and _walk_fenced(tools._ctx, accumulated_usage)
    if msg is None and tried and not fenced and str(accumulated_usage.get("_last_llm_error_kind") or "") != "llm_output_exhausted":
        accumulated_usage["_acting_route_failure"] = entry_failure  # its own failure decides its salvage; the last row stays the walk's
    terminal_deferral, kept_entry = (None if adopted else deferred or first_refusal), not adopted
    if msg is None and kept_entry and _asks_owner() and not fenced:
        slot._deferred_resource_refusal = deferred  # a Settings wake can leave the same key waiting
        resumed = ask_kept(deferred, quota_held, waiter, accumulated_usage, round_idx) or {}
        _disclose_unknown(messages, "The previous attempt ended without a usable answer; "
                                    "the host is preparing another request after the owner's answer.")
        # Rebind before measurement; the pre-wait account's capacity is not evidence for a new account.
        failed = deferred_candidate
        task = {"model_role": getattr(failed, "model_role", ""), "task_metadata": getattr(slot, "task_metadata", {})}
        role = task_model_role(task, context_fit_plan=context_fit_plan)
        override = waiter.overrides.get(role, {})
        model = resumed.get("model") or override.get("model") or getattr(failed, "active_model", active_model)
        local = resumed.get("use_local", override.get("use_local", getattr(failed, "active_use_local", active_use_local)))
        from ouroboros.llm_route_options import deferred_retry_account
        checked_pin = deferred_retry_account(task, context_fit_plan, waiter, resumed, slot, llm, model, local, role, recovery,
            choice=walk_choice(slot, waiter, role, getattr(failed, "fallback_is_primary", None), held_choices.get(role)))
        owner_switch(slot, accumulated_usage, role, waiter, held_choices.get(role))  # a Switch asks even a declined model
        slot._deferred_resource_refusal = None  # the answered wait and its refusal cannot describe the new send
        retry_call = prepare(model, local, role, getattr(failed, "fallback_is_primary", None), getattr(failed, "fallback_predecessor", {}),
            checked=checked_pin, defer=False)
        prepared_attempt(retry_call)
        slot._pending_handover_reason = "owner_wait"
        meta_before = accumulated_usage.get("_last_llm_call_meta")
        msg, _cost, retry_mode = output_recovery.trial_call(retry_call, restore_acting_view)
        answered = msg is not None
        exhausted = (accumulated_usage.get("_last_llm_error_kind") == output_recovery.KIND
                     and not accumulated_usage.get("_pending_transport_outcome"))
        if failed is not None and (answered or exhausted):
            own_call = own_call_record(accumulated_usage, answered, meta_before, None)
            active_model, active_use_local, context_fit_plan, active_context_mode = adopt(
                retry_call, retry_mode, own_call, answered=answered)
        elif failed is not None:
            restore_acting_view()
            from ouroboros.llm_substitution import received_parameter_refusal

            if (entry_failure.get("resource_refusal") or entry_kind in (CODEX_CONTENT_POLICY_DENIED, "content_filter") or received_parameter_refusal(entry_failure)
                    or received_parameter_refusal(failure_facts(accumulated_usage))):
                accumulated_usage["_acting_route_failure"] = entry_failure
        else:
            active_model, active_use_local = retry_call.active_model, retry_call.active_use_local
            context_fit_plan, active_context_mode = retry_call.context_fit_plan, retry_mode
        terminal_deferral = None if answered or exhausted else slot._deferred_resource_refusal
        kept_entry = failed is not None and not (answered or exhausted)
        restore_cause, skip, reached = False, None, failure_facts(accumulated_usage)  # the card superseded that walk's end
    if (msg is None and terminal_deferral is not None and not _own_wait()
            and accumulated_usage.get("_last_llm_error_kind") not in (CODEX_CONTENT_POLICY_DENIED, "content_filter", HOST_DISPATCH_WITHHELD)):
        accumulated_usage[RESOURCE_REFUSAL_KEY] = terminal_deferral.terminal(
            owner_wait="not_asked" if terminal_deferral is deferred and _asks_owner() else "not_allowed",
            fallbacks_tried=[model for model in tried if model not in {row["model"] for row in skipped}])  # not sent, not tried
        if unsent := [row for row in skipped if "words" in row]:
            accumulated_usage[FALLBACK_PRESEND_SIZE_KEY] = {"skipped": unsent, "trailing_skip": bool(skip)}
    if (msg is None and kept_entry and terminal_deferral is None and not recovering_output and not _walk_fenced(slot, accumulated_usage)
            and not accumulated_usage.get("_pending_transport_outcome")):
        if restore_cause and deciding is not None:
            accumulated_usage.update(deciding["restored"])
            accumulated_usage[FALLBACK_PRESEND_SIZE_KEY] = {key: deciding.get(key) for key in ("failure", "size", "withheld")}
        received = {"reached": reached} if received_terminal_failure(reached) else {}
        if skipped and (received or FALLBACK_PRESEND_SIZE_KEY in accumulated_usage or any("words" in row for row in skipped)):
            accumulated_usage.setdefault(FALLBACK_PRESEND_SIZE_KEY, {}).update(skipped=skipped, trailing_skip=bool(skip), **received)
        for key in (RETRY_WALL_EXHAUSTED_KEY, RETRY_ATTEMPTS_SPENT_KEY):
            if entry["restored"][key]:  # a recap would dial the still-acting route
                accumulated_usage[key] = True
    return msg, active_model, active_use_local, context_fit_plan, active_context_mode


def _recover_failed_round(limit_ctx: Any, tools: ToolRegistry, msg: Any, episode: Any, *,
                          context_fit_plan: Any, active_context_mode: str, emit_progress: Callable[..., None],
                          passive_move: bool = False) -> tuple:
    """The recovery order of one round's outcome.

    Each observed failure can use configured alternatives, including during an existing
    outage. That episode keeps its elapsed clock, backoff and prior custody; a failed
    alternative never resets those bounds. An acting primary's first lost answer opens its
    wait instead, so its own continuation precedes the walk (``fallback_chain_allowed``).
    Returns ``(msg, model, use_local, plan, mode, episode)``.
    """
    from ouroboros.model_wait import current_model_wait, deferred_owner_wait_allowed

    usage, ctx = limit_ctx.accumulated_usage, tools._ctx
    model, use_local = limit_ctx.active_model, limit_ctx.active_use_local
    walk_start = len(usage.get("llm_call_refs") or ())

    def reconcile(current: Any, *, before_walk: bool = False, after_walk: bool = False) -> Any:
        return _loop()._reconcile_transport_wait(
            current, ctx, msg_present=msg is not None, error_kind=str(usage.get("_last_llm_error_kind") or ""),
            drive_logs=limit_ctx.drive_logs, task_id=limit_ctx.task_id, model=model, emit_progress=emit_progress,
            by_configured_route=after_walk and msg is not None, round_idx=limit_ctx.round_idx, before_walk=before_walk,
            walk_start=walk_start if after_walk and walk else None)

    met_denial, fenced = declined_in_round(usage, limit_ctx.round_idx), bool(unknown_after_denial(usage, limit_ctx.round_idx))  # an unknown attempt beside the round's typed denial ends it before any route or card
    kind, pending = str(usage.get("_last_llm_error_kind") or ""), usage.get("_pending_transport_outcome")
    waiter = current_model_wait() if msg is None else None
    role = str(getattr(context_fit_plan, "model_role", "") or "")
    rows = _route_candidates(ctx, model, use_local, role, waiter) if msg is None else []
    deferred = getattr(ctx, "_deferred_resource_refusal", None)
    limit_ctx.step_ahead = msg is None and not fenced and stopped_by_size(limit_ctx, context_fit_plan, active_context_mode)
    walk = (msg is None and not fenced and not limit_ctx.step_ahead  # the acting model's own last step comes before any other model
            and (rows or (deferred is not None and deferred_owner_wait_allowed(waiter, deferred.fact)))
            and _loop()._fallback_chain_allowed(ctx, kind, episode, usage, primary_acting=not rows or not rows[0][3]))
    prior = episode if walk else None
    if episode is not None and (msg is not None or not met_denial):  # a denial round with no answer restores no wait
        episode = reconcile(episode, before_walk=bool(walk))
        if msg is not None:
            return msg, model, use_local, context_fit_plan, active_context_mode, episode
    if walk:
        _loop()._retire_main_reasoning(limit_ctx)  # count a held primary's change once, before trials copy its rows
        msg, model, use_local, context_fit_plan, active_context_mode = _loop()._run_cross_model_fallback_chain(
            llm=limit_ctx.llm, ctx=ctx, tools=tools, messages=limit_ctx.messages, active_model=model,
            active_use_local=use_local, tool_schemas=limit_ctx.tool_schemas, active_effort=limit_ctx.active_effort,
            max_retries=limit_ctx.max_retries, drive_logs=limit_ctx.drive_logs, task_id=limit_ctx.task_id,
            round_idx=limit_ctx.round_idx, event_queue=limit_ctx.event_queue, accumulated_usage=usage,
            task_type=limit_ctx.task_type, emit_progress=emit_progress, context_fit_plan=context_fit_plan,
            active_context_mode=active_context_mode, **({"passive_move": True} if passive_move else {}))
        outstanding = usage.get("_pending_transport_outcome") or pending
        exhausted = usage.get("_last_llm_error_kind") == "llm_output_exhausted"
        if (msg is None and not _walk_fenced(ctx, usage) and (outstanding or not exhausted)
                and (kind in _ROUND_WAIT_KINDS or usage.get("_pending_transport_outcome"))):
            # The round's own outage or unknown outcome owns its wait: a later candidate's
            # failure never re-aims it (nor the probe's expected route). A candidate that answered
            # but spent its reply allowance keeps that kind when no attempt is outstanding (the
            # loop's next round reads it); otherwise its host fact waits for the continuation.
            if exhausted:
                _loop()._append_or_merge_user_message(
                    limit_ctx.messages, _loop()._output_exhausted_notice(usage.get("_last_llm_output_exhausted")))
            usage["_last_llm_error_kind"] = "provider_outcome_unknown" if outstanding else kind
            if outstanding:
                usage["_pending_transport_outcome"] = outstanding
    elif msg is None and (unasked := unasked_refusal_row(usage, model, use_local)):  # no configured route is asked
        emit_progress(unasked)
    if limit_ctx.step_ahead:  # it goes out at once: nothing to wait for, and no end of the round yet
        return msg, model, use_local, context_fit_plan, active_context_mode, None
    if episode is None and prior is not None and not getattr(prior, "ended_detail", ""):
        episode = prior  # a different route can keep a temporarily displaced loss wait and its original bound
    withheld = msg is None and usage.get("_last_llm_error_kind") == HOST_DISPATCH_WITHHELD
    if withheld:
        for key in (CONTEXT_REFUSAL_ROUND_KEY, RESOURCE_REFUSAL_KEY, "_acting_route_failure"):
            usage.pop(key, None)  # older attempts stay recorded; their recovery rails cannot replace the current veto
    if msg is None and declined_in_round(usage, limit_ctx.round_idx):  # a walk may have met the denial itself
        fenced = bool(unknown_after_denial(usage, limit_ctx.round_idx))
        denial_round_end(usage, limit_ctx.round_idx, None if withheld else episode,
                         drive_logs=limit_ctx.drive_logs, task_id=limit_ctx.task_id, model=model,
                         held=not (fenced or withheld) and bool(usage.get(RESOURCE_REFUSAL_KEY) or getattr(ctx, "_deferred_resource_refusal", None)))
        if withheld and episode is not None:
            reconcile(episode)  # the veto closes it; give the round's own unknown attempt first claim on custody
        return msg, model, use_local, context_fit_plan, active_context_mode, None  # a denial never opens a new wait
    return msg, model, use_local, context_fit_plan, active_context_mode, reconcile(episode, after_walk=True)


from ouroboros.loop_routes import (_FirstContactHint, adopt_ordinary_first_contact, asked_max,  # noqa: E402
                                   catalogue_optional, first_contact_guard, first_contact_route, held_refusal, leave_max,
                                   owner_switch, priced_schemas, refit_unsent_api, _fallback_route_follows, _route_follows,
                                   ask_kept, denial_round_end, declined_in_round, sendable_routes, take_max, walk_route_hold,
                                   unknown_after_denial, walk_fenced)

_walk_fenced = walk_fenced  # the loop's historical name for ``loop_routes.walk_fenced``


def _route_now(plan: Any, tools: ToolRegistry, *, model: str, use_local: bool, model_role: str, model_route: Optional[Dict[str, Any]] = None,
               credential_profile_id: Optional[str] = None, preferred: bool = False, load: Optional[Dict[str, Any]] = None) -> Tuple[Dict, Any]:
    """The route a view is to go out on and what is known of its window now (a failed read is asked again after ten minutes)."""
    from ouroboros.capability_evidence import carried_model_route
    from ouroboros.context import _context_fit_route
    from ouroboros.context_fit import _failed_route_evidence
    from ouroboros.context_timing import timed
    from ouroboros.context_window import native_load_window_binding

    metadata = found if isinstance(found := getattr(tools._ctx, "task_metadata", None), dict) else {}
    task = {
        "model": model,
        "use_local_model": use_local,
        "task_metadata": metadata,
        "delegation_role": metadata.get("delegation_role"),
        "model_role": model_role,
        "model_route": model_route if model_route is not None else carried_model_route(plan, model),
        "credential_profile_id": credential_profile_id, **({"model_route_preferred": True} if preferred else {}),
    }
    task["load_window_binding"] = native_load_window_binding(plan) if load is None else load
    try:
        # The send itself still owns Ollama's version guard.
        return timed("rebind.route", _context_fit_route, task, allow_fetch=True)
    except Exception:
        log.debug("Route-switch capability probe failed; preserving unknown Max", exc_info=True)
        return _failed_route_evidence(task)


def _rebind_context_fit_plan(
    plan: Any,
    tools: ToolRegistry,
    messages: List[Dict[str, Any]],
    *,
    model: str,
    use_local: bool,
    preferred_mode: Optional[str] = None,  # the owner's mode; None keeps the plan's
    tool_schemas: List[Dict[str, Any]],
    model_role: str = "",
    model_route: Optional[Dict[str, Any]] = None,
    credential_profile_id: Optional[str] = None,
    # The task's mode: a route may lower it, a return to the primary resumes its held view, and a Nano my human did not
    # choose ends on the first route that holds this work's Low start (``holds_low_start``), the acting one included.
    start_mode: Optional[str] = None,
    route_is_preference: bool = False,  # ``model_route`` is the account a send will prefer (a restore), not one observed serving
    reasoning_effort: Optional[str] = None,  # the effort of the send this prepares; None: the acting one (``active_effort``)
    restoring_held: bool = False,
    publish: bool = True,
    schema_trials: Optional[Callable] = None,  # cold restore owns reconciliation and publication
    load_window_binding: Optional[Dict[str, Any]] = None,
    long_to_nano: bool = False,  # a wrap-up or a call inside the walk: this work's length alone may take it to Nano there, its tools with it
) -> Tuple[Any, str]:
    if plan is None or not all(
        hasattr(plan, name) for name in ("max_projection", "low_projection", "core_sha256")
    ):
        raise RuntimeError(
            "CONTEXT_FIT_REBUILD_FAILED: immutable context core is unavailable for route switch"
        )
    from ouroboros.primary_route_observation import form_replay, held_primary_view
    from ouroboros.capability_evidence import evidence_model_route
    from ouroboros.context_fit import (_route_calibration_ratio, estimate_context_prompt_tokens, main_output_reserve_tokens, own_count, resolved_api_surface)
    from ouroboros.context_window import resolve_window, route_window_kwargs

    role = model_role or getattr(plan, "model_role", "main")
    shown_mode = start_mode or getattr(plan, "initial_mode", None)
    previous = plan  # the plan acting until now: its model and provider, and the only count a rebind carries on
    plan, start_mode = held_primary_view(tools._ctx, plan, start_mode, model=model, use_local=use_local, role=role)
    route, evidence = _route_now(plan, tools, model=model, use_local=use_local, model_role=role, model_route=model_route,
                                 credential_profile_id=credential_profile_id, preferred=route_is_preference, load=load_window_binding)
    plan, start_mode = first_contact_route(plan, start_mode, route, tools._ctx, messages)  # an unsent start hint
    # Account/server changes have their own anchors and durable window observations.
    scope, tokenizer = route.get("window_observation_fp", evidence.route_fp), density_identity.route_scope(route, evidence)
    anchor, _accepted = main_input_anchor(getattr(tools._ctx, "_accumulated_usage", None), SimpleNamespace(
        model=str(route.get("model") or model), provider=str(route.get("provider") or ""), route_fp=scope, density_scope=tokenizer))
    preferred = preferred_mode or getattr(plan, "preferred_mode", "")
    preferred = preferred if preferred in {"low", "max", "nano"} else "max"
    output_reserve = main_output_reserve_tokens(use_local=bool(route.get("use_local", use_local)), evidence=evidence)
    bound = bool(scope) and (route.get("provider") != "claudexor" or bool((route.get("options") or {}).get("account_fingerprint")))
    window = resolve_window(evidence, output_reserve, bound=bound, observation_fp=scope, load=(route.get("_resolved_target") or {}).get("requested_load_window"))  # before density: it caps the key
    shape = {"provider": str(route.get("provider") or ""),  # the request as the next send shapes it, as a round measures it
             "reasoning_effort": str((getattr(tools._ctx, "active_effort", "") if reasoning_effort is None
                                      else reasoning_effort) or ""), "base_url": str(route.get("base_url") or ""),
             "api_surface": resolved_api_surface(route)}
    sample = previous.cold_sample if tokenizer == getattr(previous, "density_scope", "") else None

    def terms(mode):  # the tool list a view in ``mode`` carries on this route, and what its request weighs there
        trials = schema_trials or (None if route_is_preference and not long_to_nano else route_schema_trials(
            tools, messages, tool_schemas, shown_mode or mode, model, use_local, reselect=(
                (model, shape["provider"]) != (previous.model, previous.provider) or bool(shown_mode and shown_mode != mode))))
        schemas, note = trials(mode).price() if trials else (tool_schemas, [])
        fit_rows = [*messages, *note] if note else messages
        ratio, carried = 1.0, None
        if route_window_kwargs(evidence)["window_basis"] != "estimator":  # estimated windows already use fit units
            raw = estimate_context_prompt_tokens(plan.reproject_transcript(fit_rows, mode), schemas, **shape)
            ratio, carried = anchor.view_terms(raw) if anchor is not None else (_route_calibration_ratio(
                None, str(getattr(evidence, "route_fp", "") or ""), str(route.get("model") or model),  # canonical root
                min(raw, window.usable or math.inf), view_kind=plan.view_kind, sample=sample,
                effort=shape["reasoning_effort"], tokenizer=tokenizer), None)
        return trials, dict(ratio=ratio, output_reserve=output_reserve, tool_schemas=tool_schemas, reasoning_effort=shape["reasoning_effort"],
                            tool_frames=(lambda selected: trials(selected).price()) if trials else None), carried

    on_route = replace(
        plan, cold_sample=own_count(sample, getattr(evidence, "route_fp", ""), shape["reasoning_effort"]),
        preferred_mode=preferred,
        model=str(route.get("model") or model),
        provider=shape["provider"],
        route_api_surface=shape["api_surface"],
        start_reasoning_effort=shape["reasoning_effort"],
        route_fp=str(getattr(evidence, "route_fp", "") or ""),
        density_scope=tokenizer,
        status=str(getattr(evidence, "status", "") or ""),
        stale=bool(getattr(evidence, "stale", False)),
        model_role=role,
        requested_load_window=window.load,
        model_route=evidence_model_route(evidence, str(route.get("model") or model)) if route.get("provider") == "claudexor" else {},
        evidence_source=str(getattr(evidence, "source", "") or ""),
        **route_window_kwargs(evidence), window_record=window, window_tokens=window.total_equivalent,  # with its own frame
        window_witness_bound=bound, route_base_url=str(route.get("base_url") or ""), account_pin=str(route.get("account_pin") or ""), account_pin_bound=("account_pin" in route), account_pin_unverified=bool(route.get("account_pin_unverified", False)), account_pin_provisional=bool(route.get("account_pin_provisional", False)),
        low_start=None, low_room=None)  # this route's own answer
    step = (getattr(tools._ctx, "_accumulated_usage", None) or {}).get(NANO_STEP_KEY)  # a round's last step: its route goes to Nano by decision,
    to_nano, length = step_route(on_route) == step, long_to_nano or bool(step)  # any other bound to a Nano view there is asked beside this length
    walked, begin, held = long_to_nano and not route_is_preference, start_mode, None
    if start_mode == "nano" != preferred and not (long_to_nano or to_nano):  # where only its length is in the way: beside this transcript
        length, (trials, fitted, carried) = length or only_long(plan, on_route), terms("low")
        held = window.usable is not None and holds_low_start(  # a window nobody could read decides nothing: the work keeps its form
            on_route, window, window.total_equivalent, rows=messages if length else None, **fitted)
        begin, on_route = "low" if held else start_mode, replace(on_route, low_start=held)
    if not held:
        trials, fitted, carried = terms(start_mode or preferred)

    def fit(start=begin, **memory):  # the shown view kept while this route admits it (``WindowRecord.admitted``), else narrowed
        return on_route.reproject_for_route(
            window_tokens=window.total_equivalent, known_window=window.usable is not None, admitted=True, start_mode=start,
            measured_input_tokens=carried, input_anchor=anchor if carried is not None else None, current_messages=messages,
            room_if_narrowed=True, restoring_held=restoring_held, long_to_nano=long_to_nano, to_nano=to_nano, anew=bool(held),
            choose_level=form_replay(tools._ctx, plan) if route_is_preference or held else None,  # a restore, a return keep my forms
            unsent_start=start_unread(tools._ctx), **fitted, **memory)

    rebound = fit(telling_floor=True)
    mode = rebound.initial_mode
    if rebound.low_start and mode == "low":
        schemas, note = trials(mode).price() if trials else (tool_schemas, [])
        if _measure_main_context_view(rebound, [*rebound.reproject_transcript(messages, mode), *note], schemas, mode, shape["reasoning_effort"],
                                      "", getattr(tools._ctx, "_accumulated_usage", None)).get("predicted_capacity_miss"):
            rebound = replace(fit(mode, tellings_only=True, books_rung=begin == "max" and map_at_parts(rebound.projection(mode))),
                              low_start=True)  # too long for this route: its rows pay before my memory goes below a telling
    if mode == "nano" != preferred and (to_nano or window.usable is not None) and not walked:  # its next request is the acting route's: that one asks
        rebound = in_nano(rebound, window, fitted["ratio"], messages if length else None)
    shown = messages[0] if messages else None
    messages[:] = rebound.reproject_transcript(messages, mode)
    if trials and schema_trials is None:
        trials(mode).adopt(tools._ctx, tool_schemas, messages, by="route_rebind")
    if not publish and not route_is_preference:
        # A configured trial's physical prefix still needs its rewrite stamp; its view fact is adopted only on response.
        rewrite_view(tools._ctx, getattr(tools._ctx, "task_id", ""), "route_rebind", changed=messages[:1] != [shown])
    if publish:
        publish_rebound_view(tools, rebound, mode, messages, tool_schemas, start_mode, shown)
    return rebound, mode


def publish_rebound_view(tools, rebound, mode, messages, tool_schemas, start_mode, shown, *, kept=False):
    """Adopt and report the selected binding; a frozen continuation preview never reports here."""
    from ouroboros.context_fit import estimate_context_prompt_tokens

    tool_ctx = tools._ctx
    if not kept:  # an answered start that goes out again rewrote nothing (``start_lease``)
        rewrite_view(tool_ctx, getattr(tool_ctx, "task_id", ""), "route_rebind", changed=messages[:1] != [shown])
    tool_ctx.context_fit_plan, tool_ctx.messages, tool_ctx.active_context_mode = rebound, messages, mode
    _adopt_view_facts(tool_ctx, rebound, mode)
    try:
        event_queue, task_id = getattr(tool_ctx, "event_queue", None), str(getattr(tool_ctx, "task_id", "") or "")
        if mode != start_mode:  # a task that already ran in this mode was told so before
            _emit_physical_mode(event_queue, task_id, tool_ctx.drive_logs(), rebound, mode)
        _loop()._emit_checkpoint_event(event_queue, task_id, tool_ctx.drive_logs(), {
            "checkpoint_kind": "context_fit_route_rebound",
            "model": rebound.model,
            "route_fp": rebound.route_fp,
            "core_sha256": getattr(rebound.projection(mode), "drawn_from", rebound.core_sha256),
            "preferred_mode": rebound.preferred_mode,
            **shown_fields(mode),
            "evidence_status": rebound.status,
            "window_tokens": rebound.window_tokens,
            "known_window": bool(rebound.window_record and rebound.window_record.usable is not None),
            "projected_prompt_tokens": int(estimate_context_prompt_tokens(messages, tool_schemas,
                provider=rebound.provider, reasoning_effort=rebound.start_reasoning_effort,
                base_url=rebound.route_base_url, api_surface=getattr(rebound, "route_api_surface", ""))
                                           * rebound.projection(mode).calibration_ratio),
            "view_kept": messages[0] == shown,  # the system view sent before this rebind, byte for byte
        })
    except Exception:
        log.debug("Failed to emit route-switch context-fit checkpoint", exc_info=True)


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


@dataclass
class _RoundModelCallContext:
    llm: LLMClient
    messages: List[Dict[str, Any]]
    tools: ToolRegistry
    context_fit_plan: Any
    active_model: str
    tool_schemas: List[Dict[str, Any]]
    active_effort: str
    max_retries: int
    drive_logs: pathlib.Path
    task_id: str
    round_idx: int
    event_queue: Optional[queue.Queue]
    accumulated_usage: Dict[str, Any]
    task_type: str
    active_use_local: bool
    active_context_mode: str
    drive_root: Optional[pathlib.Path]
    attempt_cap: Optional[int] = None
    model_role: str = ""
    emit_progress: Optional[Callable[..., None]] = None  # run_llm_loop notifier accepts incident=; ToolContext ABI does not
    transport_continuation: Any = None  # live grant consumed by the first ordinary dispatch, not saved or inherited
    defer_resource_wait: Optional[bool] = None  # None: ordinary entry; the walk and its post-wait call choose explicitly.
    after_resource_wait: bool = False  # survives in-call refits, independent of the next send's failure class
    output_recovery_fallback: bool = False
    physical_send_claim: Optional[Callable[[Any], None]] = None
    fallback_is_primary: Optional[bool] = None  # None: this is not a provisional configured-route frame
    fallback_source: Optional[tuple] = None  # acting plan, rows, schemas, mode, model and view stamps, before the route walk
    fallback_trial: Optional[dict] = None  # this preparation's mutable row, only until its first admission
    fallback_predecessor: Optional[dict] = None
    fallback_entry_failure: Optional[dict] = None
    fallback_held_override: Any = None  # pre-card role override; a newer entry identity means this trial switched
    walk_rest: Optional[list] = None  # a walk's rows after this candidate (``loop_routes.catalogue_optional``)
    walk_recovery: Any = None  # ephemeral round-tail projection shared with the driver of that walk
    checked_account: Optional[str] = None  # the pin read for this call's send, by value ("" is Auto); a wait reads it again
    observed_send: Optional[tuple] = None  # (episode, role) of the granted send: its API connection is compared again as it leaves
    refused_density: Optional[float] = None  # the size refusal in recovery: its own density, until the recovery sends
    refusal_policy: Optional[Dict[str, int]] = None  # current pass's memory bound and source-view permissions
    unsent_max: Any = None  # my human's Max I asked back, prepared for this call and not yet sent (``loop_routes.UnsentMax``)
    refusal_view: Optional[tuple] = None  # baseline after any unsent local start steps, not the first offer
    past_estimate: Optional[str] = None  # the route whose provider was asked past this host's own size estimate: its word sizes the rest of the round


def _context_fit_round_id(ctx: _RoundModelCallContext) -> str:
    execution_id = str(ctx.accumulated_usage.setdefault("execution_id", new_execution_id()))
    return f"{execution_id}:round:{ctx.round_idx}"


def _remember_main_fit(ctx: _RoundModelCallContext, disposition: Any) -> None:
    measurement = disposition.measurement
    usage = ctx.accumulated_usage
    usage["_context_route_fp"] = measurement.route_fp
    usage["_context_prompt_estimate"] = measurement.estimated_input_tokens
    usage["_context_fit_mode"] = measurement.rendered_mode
    usage["_context_profile"] = measurement.profile
    usage["_context_measurement_basis"] = measurement.measurement_basis
    usage["_context_measurement_density"] = measurement.measurement_density
    usage["_context_raw_input_tokens"] = measurement.raw_input_tokens
    usage["_context_reply_allowance_tokens"] = measurement.reply_allowance_tokens
    usage["_context_response_reserve_tokens"] = measurement.response_reserve_tokens  # the reply floor fit counts
    usage["_context_target_total_tokens"] = measurement.target_total_tokens
    usage["_context_capacity_total_tokens"] = measurement.capacity_total_tokens
    usage["_context_target_deficit_tokens"] = measurement.target_deficit_tokens
    usage["_context_capacity_deficit_tokens"] = measurement.capacity_deficit_tokens
    usage["_context_reclaim_goal_tokens"] = measurement.reclaim_goal_tokens
    usage["_context_target_miss"] = disposition.action == "send_target_miss"
    usage["_context_automatic_pass_used"] = disposition.automatic_pass_used
    usage["_context_predicted_capacity_miss"] = disposition.predicted_capacity_miss
    for name in ("anchor_input_tokens", "anchor_round", "anchor_rewritten", "accepted_input_tokens", "window_reading_tokens", "window", "required_book_tokens", "target_input_tokens"):
        usage[f"_context_{name}"] = getattr(measurement, name)  # the estimate's provenance and the window floor
    remember_attempt_prefix(ctx)  # what this candidate does to its route's cached start, for its ledger row


def _measure_round_main_fit(
    ctx: _RoundModelCallContext,
    *,
    automatic_pass_used: bool,
) -> Any:
    if trial := getattr(ctx, "fallback_trial", None):
        from ouroboros.model_wait import current_model_wait
        ctx.fallback_trial = project_fallback_trial(
            ctx.messages, ctx.tool_schemas, trial,
            hide_wait=primary_departed_on_content_refusal(ctx.accumulated_usage, ctx.tools._ctx, current_model_wait()))
    plan = ctx.context_fit_plan
    if plan is None or str(ctx.active_model or "") != str(getattr(plan, "model", "") or ""):
        return forget_attempt_prefix(ctx)  # unmeasured: no fact, and no earlier candidate waits for this answer
    from ouroboros.context_fit import measure_main_fit

    rendered_mode = str(ctx.active_context_mode) if str(ctx.active_context_mode) in {"max", "low", "nano"} else "max"
    anchor, accepted = main_input_anchor(ctx.accumulated_usage, plan, rewrite_epoch=rewrite_epoch(ctx.tools._ctx))
    disposition = measure_main_fit(
        plan,
        ctx.messages,
        priced_schemas(ctx),  # as this call's send goes
        profile=_main_context_profile(plan, rendered_mode),
        rendered_mode=rendered_mode,
        round_id=_context_fit_round_id(ctx),
        automatic_pass_used=automatic_pass_used,
        reasoning_effort=ctx.active_effort,
        anchor=anchor,
        accepted_input_tokens=accepted, refused_density=getattr(ctx, "refused_density", None),
    )
    _remember_main_fit(ctx, disposition)
    return disposition


@contextlib.contextmanager
def _presend_context_fit(ctx: _RoundModelCallContext | None = None, admitted: Optional[Dict[str, int]] = None):
    """Use the final physical candidate for the existing strict-shrink recovery, without a paid send;
    ``admitted`` keeps each admitted candidate's estimator count by its bytes, an exact local one's too."""
    from ouroboros.llm_attempt import main_context_fit_refusal

    refused, unsent, admitted_any = None, False, False
    prior_capture = _loop().last_physical_attempt_capture()
    prior_refused = ctx.accumulated_usage.get(REFUSED_CANDIDATE_KEY) if ctx is not None else None

    def admit(request):
        nonlocal refused, admitted_any
        refused = main_context_fit_refusal(request)
        if (refused is not None and refused.get("cause") == "known_window_prediction"
                and getattr(ctx, "past_estimate", None) == getattr(getattr(request, "physical_context", None), "route_fp", "")):
            refused = None  # the send past this host's own estimate (``window_learning.past_estimate``) and the retries its refusal sized
        refused = refused or over_refused_limit(ctx, request)
        if refused is not None and uncounted_after_refusal(ctx, request):
            refused = None
        if refused is None:
            admitted_any = True
            if ctx is not None:
                (on_admit := getattr(ctx, "_on_presend_admit", None)) and on_admit()
                ctx.accumulated_usage.pop(FRESH_FACTS_KEY, None)
                if getattr(ctx, "fallback_trial", None) is not None:
                    ctx.fallback_trial = None  # the emitted projection now belongs to that request's history
            if admitted is not None and request.candidate_raw_sha256:
                admitted[request.candidate_raw_sha256] = int(request.prompt_tokens_bounded_estimate or 0)
        return refused is None

    try:
        with carried_once_dispatched(ctx, admitted):  # Main's held change row: told only once a request of this call is dispatched
            yield admit
    except PhysicalAttemptPreconditionFailed:
        unsent = True  # refused before dispatch: no admitted candidate carried a still-fresh facts row
        if refused is None or ctx is None:
            raise  # a failed strict-shrink or custody check is not a size prediction
        _record_presend_fit_refusal(ctx, refused)
    finally:  # any other end, a send past admission too, may have carried it (``loop_messages._unsent_facts_row``)
        if ctx is not None and not unsent and not pre_admission_size_refusal(
                ctx.accumulated_usage, prior_refused, prior_capture, _loop().last_physical_attempt_capture(), admitted=admitted_any):
            ctx.accumulated_usage.pop(FRESH_FACTS_KEY, None)


def _dispatch_round_model(
    ctx: _RoundModelCallContext,
    disposition: Any,
    *,
    attempt_cap: Optional[int],
    candidate_predicate: Optional[Callable[[Any], Any]] = None,
    max_tokens: Optional[int] = None,  # the strict-shrink retry's ceiling: the failed attempt's sent allowance
    carry_letter: bool = True, refitted_api: str = "",  # the target the first unsent candidate actually reached in preparation
    tell_changes: bool = True,  # False: a size retry carries the change its passes priced (``_recover_context_overflow``)
    first_attempt: int = 0,  # a refused attempt's replacement: that attempt's own place in its call, no new budget
    replacing_max: Any = None,  # the same call's observations and its Low-only notice, never its send authority
    start_captions: Optional[dict] = None,  # the same local start's image projections across pre-dispatch views
) -> Tuple[Any, float]:
    from ouroboros.model_wait import current_model_wait, deferred_owner_wait_allowed
    from ouroboros.loop_messages import _pending_owner_input_kinds, append_context_facts, seal_refused_retry
    from ouroboros.failure_classification import continuation_send_options, declared_wait_reason, unheld_letter
    from ouroboros.loop_transport import emit_model_substitution, emit_route_notice
    from ouroboros.route_choice import primary_wait_holds
    from ouroboros.send_clock import main_clock_policy
    from ouroboros.subagent_bootstrap import is_configured_api_child
    from ouroboros.transport_custody import round_provider_outcome_unknown

    (replacing_max[0].replacement_max.copy_low_reasoning if replacing_max else _loop()._retire_main_reasoning)(ctx)
    changed = tell_changes and hold_round_change(ctx)
    withdrawn = round_sent_before(ctx.accumulated_usage, ctx.round_idx) and revalidate_restored(ctx.tools._ctx, ctx.messages)  # a later send: the linked rows heard now
    if append_context_facts(ctx) or changed or withdrawn:
        disposition = _loop()._measure_round_main_fit(
            ctx, automatic_pass_used=bool(getattr(disposition, "automatic_pass_used", False)))
    seal_refused_retry(ctx, disposition)
    ctx.tools._ctx._transport_repeat_control_reason = ""

    waiter = current_model_wait()
    plan = getattr(ctx, "context_fit_plan", None) or getattr(ctx.tools._ctx, "context_fit_plan", None)
    if (bound := bind_send(ctx, plan)) is None: return None, 0.0
    role, account = bound
    if account is not None: ctx.checked_account = account  # a wait re-resolves it against the actual replacement
    restricted = bool(getattr(ctx.tools._ctx, "_late_report_ref", ""))
    letter = unheld_letter(ctx, role, take_letter_send(ctx, role=role, account=account)) if restricted or carry_letter else None
    defer_wait = getattr(ctx, "defer_resource_wait", None)
    round_entry = defer_wait is None
    if round_entry:
        ctx.accumulated_usage.pop(RESOURCE_REFUSAL_KEY, None)
    ctx.tools._ctx._deferred_resource_refusal = None
    previous_call, ctx.tools._ctx._usable_main_capture = ctx.accumulated_usage.get("_last_llm_call_meta"), None
    from ouroboros.loop_delivery import completion_observation
    trace = getattr(ctx.tools._ctx, "_execution_trace", None) or {}
    ctx.tools._ctx._completion_observation = completion_observation(ctx.tools._ctx, trace)

    from ouroboros.llm_local import StartViewYield, local_start_send
    result, admitted = (None, 0.0), {}
    captions = {} if start_captions is None else start_captions
    view_yield = deferral = None
    with (first_contact_guard(ctx, replacing=replacing_max) as hint, contextlib.ExitStack() as binding,
          _presend_context_fit(ctx, admitted) as admit,
          local_start_send(lambda: ctx.context_fit_plan if ctx.round_idx == 1 else None, lambda: ctx.messages, captions) as start_prices):
        if waiter is not None:
            access_wait = not (restricted or letter or ctx.output_recovery_fallback or round_provider_outcome_unknown(ctx.accumulated_usage))
            held_override = waiter.overrides.get(role)
            defer_allowed = waiter.waits_allowed and (candidate_predicate is None and getattr(ctx, "past_estimate", None) and nano_follows(
                ctx, plan, ctx.active_context_mode) or (_fallback_route_follows(ctx) if round_entry else defer_wait))  # the asked request alone: a smaller one follows
            deferral = binding.enter_context(waiter.defer_resource_wait(role, defer_allowed=defer_allowed))
            if round_entry:  # record a key limit before asking, even if Settings adds the first fallback during the wait
                deferral.defer_key_limit = (waiter.waits_allowed and access_wait and not getattr(ctx.tools._ctx, "route_wait_on_primary", False)
                    and not getattr(ctx.tools._ctx, "exact_model_route", False) and RESTORED_UNKNOWN_ROUND_KEY not in ctx.accumulated_usage)
            binding.enter_context(waiter.register_reprepare(
                role, lambda kwargs: _reprepare_waiting_main(ctx, kwargs, max_tokens, hint=hint, held_override=held_override,
                                                           round_deferral=deferral if round_entry else None), owner_model_wake=True,
                api_key_wait=access_wait and not getattr(ctx.tools._ctx, "exact_model_route", False),
                held_reason=(lambda error: declared_wait_reason(error) if primary_wait_holds(ctx.tools._ctx, role) else "") if access_wait else None))
        letter_skipped = False
        send_opts = continuation_send_options(
            ctx, role, return_account(ctx, account), ordinary=round_entry and attempt_cap is None and letter is None and not restricted)
        try:
            result = _loop().call_llm_with_retry(
                ctx.llm, ctx.messages, ctx.active_model, ctx.tool_schemas,
                ctx.active_effort, ctx.max_retries, ctx.drive_logs, ctx.task_id,
                ctx.round_idx, ctx.event_queue, ctx.accumulated_usage, ctx.task_type,
                use_local=ctx.active_use_local,
                deadline_ts=_loop()._task_deadline_epoch(ctx.tools),
                transport_reserve_sec=task_pacing.get_finalization_grace_sec(),
                attempt_cap=attempt_cap, first_attempt=first_attempt, round_entry=round_entry,
                owner_input_check=(lambda: sorted(_pending_owner_input_kinds(ctx.tools._ctx, ids=True))) if attempt_cap is None else None,
                allow_server_web_search=_loop()._server_web_allowed_by_task(ctx.tools._ctx),
                physical_context=(with_attempt_prefix(_physical_context_for_fit(disposition, plan), ctx.accumulated_usage) if disposition is not None else None),
                candidate_predicate=candidate_predicate, physical_fit_predicate=hint.for_low(hint(admit), hint.prior_max), model_role=role,
                **send_opts,
                **(return_processing_options(ctx) if restricted else send_processing_options(
                    getattr(ctx.tools._ctx, "task_metadata", {}), ctx.active_model, ctx.active_use_local, role,
                    overrides=waiter.overrides if waiter else None,
                    account=(send_opts["model_account_override"] if send_opts.get("model_account_override") is not None
                             else getattr(send_opts.get("continuation_retry"), "checked_account", None)))),
                # The loop's own active-turn slot: a reprepared send keeps this exact owner.
                model_turn_state=getattr(ctx.tools._ctx, "model_turn_state", None),
                send_clock_policy=main_clock_policy(
                    getattr(ctx.tools._ctx, "task_metadata", {}), task_type=ctx.task_type),
                configured_api_child=is_configured_api_child(ctx.tools._ctx), helper_ctx=ctx.tools._ctx,
                physical_send_claim=ctx.physical_send_claim, response_meta_out=output_recovery.response_facts(ctx.tools._ctx),
                max_tokens=int(max_tokens or getattr(getattr(disposition, "measurement", None), "raised_reply_tokens", 0) or MAIN_REPLY_RESERVE_TOKENS),
                **({"local_consideration": True} if restricted else {}),
                tools_optional=lambda: catalogue_optional(ctx),  # read at each physical attempt
                **({"letter_send": letter} if letter is not None else {}),
            )
        except PhysicalAttemptPreconditionFailed as exc:
            from ouroboros.usage_accounting import physical_attempt_capture_from_exception

            view_yield = exc if isinstance(exc, StartViewYield) else None
            denied = physical_attempt_capture_from_exception(exc)
            if not view_yield and (hint.api_moved or letter is None or restricted or (letter.claim is not None
                    and (getattr(denied, "state", None) != "released" or denied.attempt_id != letter.claim["attempt_id"]))):
                raise
            letter_skipped = True  # an unsent optional candidate may give way to an independently prepared plain request
            if view_yield:
                from ouroboros.context_input_selection import adopt_start_view
                adopt_start_view(ctx, view_yield)
    if deferral is not None and deferral.after_wait:
        ctx.after_resource_wait = True
    if view_yield:  # this offer did not reach the model; count its next form in the same attempt position
        return _dispatch_round_model(ctx, disposition, attempt_cap=attempt_cap, candidate_predicate=candidate_predicate,
            first_attempt=view_yield.attempt_position, max_tokens=max_tokens, carry_letter=False, tell_changes=False, start_captions=captions)
    if not letter_skipped:
        ctx.accumulated_usage.pop(REBOUND_SEND_KEY, None)
        emit_route_notice(ctx.accumulated_usage, getattr(ctx, "emit_progress", None))
    repeat = TIMEOUT_REPEAT_KEY in ctx.accumulated_usage
    if hint.rebound and repeat:
        # Restore the refused view, but this allowance can repeat only its original input.
        adopt_ordinary_first_contact(ctx, disposition)
    if (hint.api_moved or hint.rebound or letter_skipped) and not repeat:
        replacement = None
        if hint.api_moved:
            if refitted_api:
                raise hint.repeated_move(refitted_api, role=role, ordinary=round_entry and candidate_predicate is None)
            disposition = refit_unsent_api(ctx, disposition)
            if hint.left:  # the old shape never went: decide my ask on the refit, with its own tools and reserve
                disposition = take_max(ctx, disposition)
        elif letter_skipped and hint.left:
            disposition = take_max(ctx, _loop()._measure_round_main_fit(ctx, automatic_pass_used=False))
        elif hint.rebound or (letter_skipped and hint.refused):
            disposition = adopt_ordinary_first_contact(ctx, disposition)
            if hint.rebound and hint.replacement_max is not None:
                replacement = (hint, ctx.messages[-1])  # ``leave_max`` appended this replacement's own notice
        return _dispatch_round_model(ctx, disposition, attempt_cap=attempt_cap,
            first_attempt=hint.position if hint.api_moved or hint.rebound else first_attempt,
            candidate_predicate=candidate_predicate, max_tokens=max_tokens, carry_letter=False, tell_changes=tell_changes,
            refitted_api=hint.api_moved[1] if hint.api_moved else refitted_api,
            replacing_max=replacement)
    capture = _loop().last_physical_attempt_capture()  # the answer's own receipt, as ``send_clock`` reads it
    if result[0] is not None:  # an accepted request is this conversation's next size anchor: the bytes it answered
        for key in (CONTEXT_REFUSAL_ROUND_KEY, SIZE_REFUSAL_KEY, REQUIRED_BOOK_UNFIT_KEY):  # an answer ends the refusal
            ctx.accumulated_usage.pop(key, None)
        sent = admitted.get(capture.candidate_raw_sha256) if getattr(capture, "state", "") in {"settled", "dispatched"} else None
        ctx.context_fit_plan = record_input_anchor(
            ctx.accumulated_usage, ctx.context_fit_plan, round_idx=ctx.round_idx, rewrite_epoch=rewrite_epoch(ctx.tools._ctx),
            estimate_tokens=sent, candidate=capture, start_price=start_prices.get(getattr(capture, "candidate_raw_sha256", None)))
    else:  # the provider may still have read this input: then the next request departs from it, before a rebind moves a row
        count_processed_send(ctx)
    if deferral is not None and deferral.fact and result[0] is None:
        ctx.tools._ctx._deferred_resource_refusal = deferral
        if round_entry and not deferred_owner_wait_allowed(waiter, deferral.fact):
            ctx.accumulated_usage[RESOURCE_REFUSAL_KEY] = deferral.terminal(fallbacks_tried=[], owner_wait="not_allowed")
    from ouroboros.primary_route_observation import own_call_record, record_round_route_result
    call = own_call_record(ctx.accumulated_usage, True, previous_call, None) if result[0] is not None else {}
    if result[0] is not None:
        note_nano(ctx)
        author = call.get("model") or ctx.active_model
        observe_authoring_response(ctx.tools._ctx, author)
        ctx.tools._ctx._completion_observation["model"] = author
    record_round_route_result(ctx, role, accepted=result[0] is not None, own_call=call)
    if result[0] is None and (observed := unbound_route(ctx.tools._ctx, ctx.accumulated_usage, plan)):
        # An error may expose an Auto rotation after preparation. Withdraw the prior account's capacity before another
        # physical call is prepared; an answer's rotation waits for its own record (``loop._record_answered_request``).
        ctx.context_fit_plan, ctx.active_context_mode = _loop()._rebind_context_fit_plan(
            ctx.context_fit_plan, ctx.tools, ctx.messages, model=ctx.active_model,
            use_local=ctx.active_use_local, start_mode=ctx.active_context_mode,
            tool_schemas=ctx.tool_schemas, model_role=role, model_route=observed,
            credential_profile_id=window_learning.refusal_rebind_account(ctx, role, plan, account, send_opts, waiter),
            publish=getattr(ctx, "fallback_source", None) is None)
        ctx.tools._ctx.context_fit_plan, ctx.tools._ctx.active_context_mode = ctx.context_fit_plan, ctx.active_context_mode; note_bound_route(ctx.tools._ctx, ctx.accumulated_usage, ctx.context_fit_plan)
    emit_model_substitution(ctx.accumulated_usage, task_id=ctx.task_id,
                            emit_progress=getattr(ctx, "emit_progress", None))
    call = ctx.accumulated_usage.get("_last_llm_call_meta")
    execution_id = ctx.accumulated_usage.get("execution_id")
    if (result[0] is not None and isinstance(call, dict) and call is not previous_call
            and execution_id and call.get("execution_id") == execution_id
            and call.get("round_id") == f"{execution_id}:round:{ctx.round_idx}"
            and call.get("llm_call_id")):
        call["usable_solve_response"] = True
        if capture is not None and capture.physical_context is not None and capture.physical_context.round_id == call["round_id"]:
            ctx.tools._ctx._usable_main_capture = capture
    return result


def _reprepare_waiting_main(ctx: _RoundModelCallContext, kwargs: dict, max_tokens: Optional[int] = None, *,
                            hint: Optional[_FirstContactHint] = None, held_override: Any = None, round_deferral: Any = None):
    """Rebuild from the same immutable core; never replay completed tools/review, nor the last route's reply ask."""
    from ouroboros.failure_classification import replacement_account
    from ouroboros.lead_fact import prepared_attempt, standing_switch_choice
    from ouroboros.model_wait import PreparedModelCall, current_model_wait
    from ouroboros.usage_accounting import current_physical_attempt_predicate, bind_physical_attempt_context

    model, use_local, role = kwargs["model"], kwargs.get("use_local", False), kwargs["model_role"]
    slot, waiter = ctx.tools._ctx, current_model_wait()
    owner_switch(slot, ctx.accumulated_usage, role, waiter, held_override)
    choice = standing_switch_choice(ctx, role, waiter, held_override, (model, use_local))
    # One account for the fit, its uploads and the send; a route whose own Retry-After still runs ends this call here.
    if ((account := kwargs.get("model_account_override")) is None
            or "_model_observed_route" not in kwargs or getattr(account, "verified_retry", False)):  # an adapter's repair keeps the one its request named, unless a verified retry must revalidate
        kwargs["model_account_override"] = replacement_account(ctx, role, account, (model, use_local), choice=choice)
    leave_max(ctx)  # the call goes on: the new request starts from the Low fold and decides my ask again; a sent one stays told
    revalidate_restored(ctx.tools._ctx, (getattr(ctx, "fallback_source", None) or (None, ctx.messages))[1])  # after the wait: linked rows heard now
    previous = (str(ctx.active_model or ""), ctx.active_use_local)
    observed = kwargs.pop("_model_observed_route", None)
    native_reset = bool(observed and observed.pop("_native_reset", False))
    # Waiting kwargs can contain a caption/off projection. Keep the canonical
    # images, then build the newly selected route's physical view below.
    if getattr(ctx, "fallback_source", None) is not None:
        from ouroboros.primary_route_observation import fallback_route_words
        ctx.tools._ctx._in_fallback_trial = True
        plan, prepared, schemas, mode = _fallback_rows(ctx.fallback_source, model, ctx.tools._ctx)
        if schemas is not None:
            ctx.tool_schemas[:] = schemas
        ctx.context_fit_plan, ctx.active_context_mode = plan, mode
        tell_failed_attempt(prepared, ctx.fallback_predecessor, fallback_route_words(slot, model, use_local, role, waiter, pin_note=True))
        ctx.fallback_trial = tell_fallback_trial(prepared, tool_ctx=ctx.tools._ctx, model=model, use_local=use_local, role=role,
            waiter=waiter, held=getattr(ctx, "fallback_held_override", None), is_primary=ctx.fallback_is_primary,
            usage=ctx.accumulated_usage, round_idx=ctx.round_idx)
    else:
        prepared = working_messages_on_model_switch(
            ctx.messages, ctx.active_model, model,
            source_target=(getattr(slot, "drive_root", None), getattr(slot, "task_id", "")))
        carry_contributions(ctx.tools._ctx, ctx.messages, prepared, adopt=True)  # the acting rows' copies replace them
    if native_reset:
        from ouroboros.llm_messages import drop_source_native_messages, reset_native_messages

        next_prepared, changed = reset_native_messages(
            prepared, observed, source=observed.get("source"), model=observed.get("model"))
        if changed is not None and not changed:
            next_prepared, changed = drop_source_native_messages(
                prepared, source=str(observed.get("source") or ""))
        if changed is not None:
            prepared = next_prepared
    ctx.messages[:] = prepared
    ctx.context_fit_plan, ctx.active_context_mode = _loop()._rebind_context_fit_plan(
        ctx.context_fit_plan, ctx.tools, ctx.messages, model=model, use_local=use_local,
        start_mode=ctx.active_context_mode, tool_schemas=ctx.tool_schemas,
        model_role=role, model_route=observed or {}, long_to_nano=in_walk(ctx),
        credential_profile_id=kwargs.get("model_account_override"), publish=getattr(ctx, "fallback_source", None) is None)
    ctx.active_model, ctx.active_use_local, ctx.model_role = model, use_local, role; slot.context_fit_plan, slot.active_context_mode = ctx.context_fit_plan, ctx.active_context_mode
    if getattr(ctx, "fallback_source", None) is None: slot.active_model, slot.active_use_local = model, use_local
    prepared_attempt(ctx, choice)
    if "processing_preference" in kwargs and not getattr(ctx.tools._ctx, "_late_report_ref", ""):
        from ouroboros.model_slots import moved_send_processing_options
        kwargs.update(moved_send_processing_options(
            getattr(ctx.tools._ctx, "task_metadata", None), kwargs["processing_preference"], model, use_local, role,
            previous=previous, connection=kwargs.pop("processing_connection", None),
            overrides=waiter.overrides if waiter else None, account=kwargs.get("model_account_override")))
    if round_deferral is not None:
        round_deferral.defer_allowed = _fallback_route_follows(ctx)  # a Switch changes the next send's leave, not a spent walk
    _fit_route_tool_ceiling(ctx)  # an owner's switch may land on a route with a schema ceiling
    if model != previous[0]:
        ctx.tools._ctx._pending_handover_reason = "model_wait"
    _project_wake_input(ctx)
    from ouroboros.loop_messages import _unsent_facts_row, append_context_facts, seal_refused_retry
    from ouroboros.response_limits import preparation_limit

    # My ask is decided anew on this request before its reasoning is retired and its facts row written, so its system
    # row, both and the mode they state are the view it carries, as on a round's own call (``_call_round_model_once``).
    start, asked, fit = len(ctx.messages), asked_max(ctx), None
    if asked or preparation_limit(model, use_local):  # else this request is measured once, below
        fit = take_max(ctx, _loop()._measure_round_main_fit(ctx, automatic_pass_used=False))
    prior_max = next(reversed(hint.went.values()), None) if hint is not None else None
    early_low = prior_max if (prior_max is not None and prior_max.kept and ctx.active_context_mode == "low"
                              and (asked or prior_max.reprepared_low_rows)) else None
    if early_low is not None:  # retires its own copies, reported only once it goes (``UnsentMax.copy_low_reasoning``)
        early_low.reprepared_low_rows.extend(ctx.messages[start:])  # only a refusal notice from take_max
    fit = within_preparation_limit(ctx, fit)  # as on a round's own call: the route now taken may state no window
    (early_low.copy_low_reasoning if early_low is not None else _loop()._retire_main_reasoning)(ctx)
    old_at = _unsent_facts_row(ctx.messages, ctx.accumulated_usage, ctx.round_idx) if early_low is not None else None
    old_facts = ctx.messages[old_at] if old_at is not None else None
    if append_context_facts(ctx) and early_low is not None:
        at = _unsent_facts_row(ctx.messages, ctx.accumulated_usage, ctx.round_idx)
        if at is not None and ctx.messages[at] is not old_facts:
            early_low.reprepared_low_rows.append(ctx.messages[at])
    disposition = _loop()._measure_round_main_fit(ctx, automatic_pass_used=bool(getattr(fit, "automatic_pass_used", False)))
    seal_refused_retry(ctx, disposition)
    # The send's leave follows the route taken (a walk's candidate keeps its rest): the wire reads it after its waits
    kwargs.update(tools=ctx.tool_schemas, tools_optional=lambda: catalogue_optional(ctx), max_tokens=int(  # wait kwargs carried the previous candidate's schemas and ask
        max_tokens or getattr(getattr(disposition, "measurement", None), "raised_reply_tokens", 0) or MAIN_REPLY_RESERVE_TOKENS))
    from ouroboros.send_clock import MainSendClock
    from ouroboros.loop_llm_call import _main_schema_reader, _main_work_route_scope, _prepare_main_messages, note_main_reprepare
    kwargs.pop("schema_reader", None)  # the waiting route's reader belongs to its previous schemas
    if (reader := _main_schema_reader(ctx.tool_schemas, use_local=use_local)) is not None:
        kwargs["schema_reader"] = reader
    from ouroboros.route_rules import helper_send
    from ouroboros.transport_custody import physical_attempt_tracker, single_physical_send, standard_retry_sink, track_physical_attempts

    # Any vision work belongs to this actual reprepare, outside both the Main
    # fit probe and the failed attempt's physical precondition/measurement —
    # and outside Main's clock, send claim, Standard retry mark and the lead's recipient pin: a helper is not a Main request.
    with (bind_physical_attempt_context(None), MainSendClock(None).bound(), single_physical_send(None),
          track_physical_attempts(None), standard_retry_sink(None), helper_send()):
        kwargs["messages"] = _prepare_main_messages(
            ctx.messages, model=model, model_role=role,
            model_account_override=kwargs.get("model_account_override"),
            llm=ctx.llm, accumulated_usage=ctx.accumulated_usage,
            drive_root=ctx.drive_root or ctx.drive_logs.parent, task_id=ctx.task_id,
            event_queue=ctx.event_queue, use_local=use_local,
            task_attempt=ctx.accumulated_usage.get("_task_attempt"), round_idx=ctx.round_idx,
            deadline_ts=_loop()._task_deadline_epoch(ctx.tools), **({"local_consideration": True} if getattr(ctx.tools._ctx, "_late_report_ref", "") else {}),
        )
    if observe := getattr(physical_attempt_tracker(), "prepared_messages", None):
        observe(kwargs["messages"])
    from ouroboros.physical_attempt_context import rebind_queue_wait_admission
    rebind_queue_wait_admission(kwargs["messages"])  # a queue wait admits this request, not the one it replaced
    kwargs.update(task_pacing.main_loop_wire_options(
        model, use_local=use_local, allow_server_web_search=_loop()._server_web_allowed_by_task(ctx.tools._ctx),
        bypass_response_cache=bool(kwargs.get("bypass_response_cache"))))
    physical = with_attempt_prefix(_physical_context_for_fit(disposition, ctx.context_fit_plan), ctx.accumulated_usage) if disposition else None
    physical = bind_contribution_input(physical, kwargs, ctx.messages, ctx.tools._ctx) if physical is not None else None
    note_main_reprepare(ctx.accumulated_usage, physical, kwargs)
    predicate = hint.for_low(current_physical_attempt_predicate(), early_low) if hint is not None else current_physical_attempt_predicate()
    return PreparedModelCall(kwargs, physical, predicate, lambda: _main_work_route_scope(ctx.tools._ctx, model, use_local, role))


def map_at_parts(view: Any) -> bool:
    """Whether a projection carries the Body Map at its parts and addresses (its receipt, never the mode's name)."""
    from ouroboros.memory_floor import BOOK_MAPS

    return any(row.get("section_id") in BOOK_MAPS for row in (view.memory_facts or {}).get("host_sections_addressed") or ())


def _reproject_actual_overflow_low(ctx: _RoundModelCallContext, *, books_must_save: bool = False) -> None:
    """Size recovery's books rung: the Body Map at its parts and addresses, which is all that rung has to give since
    the books left every prompt (the tools stay). From Max that is the Low frame; a frame already below Max keeps its
    mode and takes the same step; a smaller physical frame may require Nano. A walk that neither stepped the Map nor
    left the request's own text smaller (the Map already stood at its parts, or this actor has no reader for its full
    text: the Low frame then only adds its note) changes and announces nothing; one that saved without the Map's
    step is named as memory shown coarser, never as the Map.

    Low keeps the refused Max view's memory level, never its unsent startup view (``select_mode``)."""
    if ctx.context_fit_plan is None or map_at_parts(ctx.context_fit_plan.projection(active := str(ctx.active_context_mode or "max"))):
        return
    plan, books_must_save = ctx.context_fit_plan, books_must_save and active == "max"  # the measured price check compares frames
    fit = _loop()._measure_round_main_fit(ctx, automatic_pass_used=True)
    window = fit.measurement.capacity_total_tokens
    trials = (route_schema_trials(ctx.tools, ctx.messages, ctx.tool_schemas, "max", plan.model, plan.provider == "local")
              if books_must_save and window is not None else None)
    rebound = plan.reproject_for_route(
        window_tokens=window or 0, known_window=window is not None,
        ratio=fit.measurement.measurement_density, output_reserve=int(plan.output_reserve_tokens),
        tool_schemas=ctx.tool_schemas, start_mode=active, current_messages=ctx.messages,
        select_mode="low" if active == "max" else active,
        tool_frames=(lambda selected: trials(selected).price()) if trials else None,
        measured_input_tokens=fit.measurement.reprojection_input_tokens, admitted=True, books_must_save=books_must_save,
        books_rung=True, input_anchor=getattr(fit.measurement, "reprojection_anchor", None),
        unsent_start=start_unread(ctx.tools._ctx, ctx.accumulated_usage), long_to_nano=in_walk(ctx),
        reasoning_effort=str(getattr(ctx, "active_effort", "") or ""))  # the shape the round measured
    before, after = plan.projection(active), rebound.projection(mode := rebound.initial_mode)
    stepped = map_at_parts(after)
    if not stepped and (after.system_content_json == before.system_content_json
                        or len(after.system_content_json) > len(before.system_content_json)):
        return  # nothing stepped and nothing got smaller: not a rewrite or a contribution from the books rung
    ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = rebound
    ctx.messages[:] = rebound.reproject_transcript(ctx.messages, mode)
    if trials:
        trials(mode).adopt(ctx.tools._ctx, ctx.tool_schemas, ctx.messages, by="low_retry")
    rewrite_view(ctx.tools._ctx, ctx.task_id, "low_retry")
    ctx.active_context_mode = ctx.tools._ctx.active_context_mode = mode
    ctx.tools._ctx.messages = ctx.messages
    _adopt_view_facts(ctx.tools._ctx, ctx.context_fit_plan, mode)
    _loop()._emit_checkpoint_event(ctx.event_queue, ctx.task_id, ctx.drive_logs, {
        "checkpoint_kind": "context_fit_low_retry" if stepped else "context_memory_coarsened",
        "round": ctx.round_idx,
        "route_fp": str(getattr(ctx.context_fit_plan, "route_fp", "") or ""),
        "preferred_mode": str(getattr(ctx.context_fit_plan, "preferred_mode", "") or ""),
        **shown_fields(mode),
        "owner_visible": True,
    })


def _emit_overflow_retry_skipped(ctx: _RoundModelCallContext, reason: str, *, rung: Optional[str] = None) -> None:
    from ouroboros.context_view_facts import emit_overflow_retry_skipped
    emit_overflow_retry_skipped(_loop()._emit_checkpoint_event, ctx, reason, rung=rung)


def _project_wake_input(ctx: _RoundModelCallContext, *, overflowed: bool = False) -> bool:
    """Deliver a wake's observation by its exact source when the whole one cannot fit.

    Re-decided at every round boundary until a response has consumed the wake
    input (``unconsumed_input``), on that round's actual request: tool-inclusive measurement (the tools
    and route of THIS call, so a grown tool set or a switched route is measured
    again), the answer reserve and one clock line against a KNOWN capacity.
    Unknown capacity sends the whole input, as any call does; a real provider
    overflow may apply the delivery (the bare ``pointer_text`` when bound) before consumption,
    as the one retry the strict-shrink predicate admits only when smaller. Once a
    response followed the input, the transcript is history and stays as sent.
    Only the delivered first user message changes; the task text, the owner
    corpus and the stored source keep the complete observation (``consciousness_wake``).
    """
    tool_ctx = ctx.tools._ctx
    meta = getattr(tool_ctx, "task_metadata", None)
    wake = meta.get("wake_observation") if isinstance(meta, dict) else None
    if not isinstance(wake, dict):
        return False
    from ouroboros.consciousness_authority import is_own_clock_wake
    from ouroboros.context_input_selection import (nano_wake_start_pointer, unconsumed_input, wake_deliveries,
                                                  wake_input_checkpoint, wake_projection_inputs, whole_wake_input)
    if (index := unconsumed_input(ctx.messages, ctx.context_fit_plan, ctx.accumulated_usage, tool_ctx)) is None:
        return False  # consumed history, never rewritten
    captured = getattr(tool_ctx, "_wake_input_delivery", None)
    if captured is None:
        current = ctx.messages[index]
        exact_start = nano_wake_start_pointer(current, ctx.context_fit_plan, wake) if is_own_clock_wake(meta) else None
        if exact_start is None and not wake.get("projection_text"):
            return False
        full = whole_wake_input(current, ctx.context_fit_plan, wake, exact_start=exact_start)
        # At the last Nano rescue the observation's own source may not have verified. Those forms may not
        # return just because their text is in metadata; the exact-input source remains independent of them.
        bound = wake if exact_start is None or wake_projection_inputs({"id": ctx.task_id, "metadata": meta}) else {}
        forms = wake_deliveries(bound, full, exact_start=exact_start)
        captured = tool_ctx._wake_input_delivery = (full, forms, exact_start)
    full, forms, exact_start = captured
    if exact_start is not None:
        # Before an answer, this work's attempts carry the opening. Unknown custody needs no paid repeat
        # or sent baseline, and transport recovery keeps the fact even after it clears the pending row.
        usage = ctx.accumulated_usage
        if (usage.get("_pending_transport_outcome") or (usage.get("transport_recovery") or {}).get("old_outcome") == "unknown"
                or not start_unread(tool_ctx, usage)):
            return False  # even a permitted new generation keeps the already attempted Nano opening
    if not forms:
        return False  # no bound form saves space
    from ouroboros.send_clock import main_clock_policy, render_clock_note
    from ouroboros.utils import estimate_tokens

    policy = main_clock_policy(meta, task_type=ctx.task_type)
    clock = estimate_tokens(render_clock_note(policy, datetime.now(timezone.utc))) if policy else 0

    def unfit(candidate: Dict[str, Any]) -> bool:  # THIS round's request carrying it exceeds a KNOWN capacity
        current, ctx.messages[index] = ctx.messages[index], candidate  # measurement never rewrites history
        try:
            disposition = _loop()._measure_round_main_fit(ctx, automatic_pass_used=False)
        finally:
            ctx.messages[index] = current
        measurement = disposition.measurement if disposition is not None else None
        return bool(measurement is not None and measurement.capacity_total_tokens is not None
                    and measurement.estimated_input_tokens + measurement.response_reserve_tokens + clock
                    > measurement.capacity_total_tokens)

    # The FULL input is measured first on each actual route, even after a pointer, and restored when it fits; else
    # the first bound form measured to fit, the bare pointer last, as at the start (``rescued_start``).
    projected = overflowed or unfit(full)
    delivery = forms[-1]  # a real overflow's one strict-shrink retry, and the last rescue: the smallest form
    if projected and not overflowed:
        delivery = next((form for form in forms[:-1] if not unfit(form)), delivery)
    desired = delivery if projected else full
    # Cross-family fallbacks copy the transcript, then restore it on failure.
    # Projection belongs to THESE bytes, never a flag on the shared tool context.
    if extract_plain_text_from_content(ctx.messages[index].get("content")) == extract_plain_text_from_content(desired.get("content")):
        return False
    ctx.messages[index] = delivery if projected else copy.deepcopy(full)
    invalidate_task_cache_splits(ctx.task_id)
    _loop().seal_task_transcript(ctx.messages)
    tool_ctx.messages = ctx.messages
    if not projected or delivery["content"] != exact_start:  # an exact-input pointer is not the observation's source
        _loop()._emit_checkpoint_event(ctx.event_queue, ctx.task_id, ctx.drive_logs, wake_input_checkpoint(
            wake, delivery["content"] if projected else None, round_idx=ctx.round_idx, after_overflow=overflowed))
    return True


def _call_round_model(ctx: _RoundModelCallContext) -> Tuple[Any, float, str]:
    from ouroboros.presence_continuation import covered_send  # only an answered send covers (``reply_anchor``)
    return covered_send(ctx.tools._ctx, lambda: output_recovery.call(ctx, _call_round_model_once))


def _call_round_model_once(ctx: _RoundModelCallContext) -> Tuple[Any, float, str]:
    """Measure, dispatch, and recover a provider refusal or known-window prediction of no result room."""
    from ouroboros.loop_llm_call import timeout_repeat_blocked
    if timeout_repeat_blocked(ctx.accumulated_usage):
        return None, None, ctx.active_context_mode
    selected = getattr(ctx.tools._ctx, "_authored_memory_plan", None)
    if (selected is not None and selected.core_sha256 == getattr(ctx.context_fit_plan, "core_sha256", None)
            and selected.route_fp == getattr(ctx.context_fit_plan, "route_fp", None)):
        ctx.context_fit_plan = selected
        ctx.tools._ctx._authored_memory_plan = None
    ctx.accumulated_usage.pop("_last_llm_failure", None)
    ctx.accumulated_usage.pop("_acting_route_failure", None)
    ctx.accumulated_usage.pop(FALLBACK_PRESEND_SIZE_KEY, None)
    ctx.refused_density = None  # every call measures ordinarily; only a size refusal inside it sets one
    from ouroboros.primary_route_observation import observe_primary_route
    observation = observe_primary_route(ctx)
    if observation:
        _loop()._append_or_merge_user_message(ctx.messages, observation)
    facts = getattr(ctx.tools._ctx, "_route_facts_pending", "")
    if ctx.defer_resource_wait is None and (facts := with_refusal_facts(ctx, facts)):  # first own round after a switch or a refusal
        ctx.tools._ctx._route_facts_pending = ""
        _loop()._append_or_merge_user_message(ctx.messages, facts)
    leave_nano(ctx)
    _fit_route_tool_ceiling(ctx)
    routing_wait.append_routing_receipts(ctx)
    from ouroboros.project_placement import append_placement_notice
    append_placement_notice(ctx.tools._ctx, ctx.messages)
    _project_wake_input(ctx)
    disposition = within_preparation_limit(ctx, take_max(ctx, _loop()._measure_round_main_fit(ctx, automatic_pass_used=False)))  # my ask, decided here
    ctx.refusal_view = ctx.active_context_mode, ctx.messages[0] if ctx.messages else None  # the view this round sends
    captions = {}
    msg, cost = _loop()._dispatch_round_model(ctx, disposition, attempt_cap=ctx.attempt_cap, start_captions=captions)
    if msg is None and (TIMEOUT_REPEAT_KEY in ctx.accumulated_usage
                        or ctx.accumulated_usage.get("_last_llm_error_kind") == HOST_DISPATCH_WITHHELD):
        return lapse_round_refusal(ctx, cost)  # neither an expended timeout repeat nor a host veto admits image/size retries
    from ouroboros.vision_routing import settle_round_images  # the capture is read right after the send
    retried = settle_round_images(ctx, msg, _loop().last_physical_attempt_capture())
    if retried is not None:
        msg, retry_cost = retried
        cost = float(cost or 0.0) + float(retry_cost or 0.0)
    refused = ctx.accumulated_usage.pop(REFUSED_CANDIDATE_KEY, None)  # includes a pre-send-refused image retry
    sized = msg is None and disposition is not None and own_size_refusal(  # the passes below recover it in place
        ctx, _loop().last_physical_attempt_capture(), disposition.measurement)
    if msg is not None or str(ctx.accumulated_usage.get("_last_llm_error_kind") or "") != "context_overflow":
        return (msg, cost, ctx.active_context_mode) if msg is not None else lapse_round_refusal(ctx, cost)
    ctx.accumulated_usage[CONTEXT_REFUSAL_ROUND_KEY] = ctx.round_idx  # this round's size refusal, passes or not

    # Snapshot immediately: a reclaim summarizer is itself physically receipted
    # and would otherwise replace the failed Main candidate in the ContextVar.
    # A refusal before dispatch left no capture: compare with the refused candidate, never an earlier round's.
    failed_capture, captions = ((_refused_candidate(refused), captions) if refused
                                else (_loop().last_physical_attempt_capture(), None))
    remember_size_refusal(ctx, failed_capture, measured=disposition is not None)  # whole, before any early return
    if disposition is None:
        return msg, cost, ctx.active_context_mode
    if isinstance(ctx.accumulated_usage.get(RESTORED_UNKNOWN_ROUND_KEY), dict):
        _emit_overflow_retry_skipped(ctx, "round_holds_unresolved_attempt")
        return msg, cost, ctx.active_context_mode
    if not refused:  # one that states its window in tokens teaches the route, after any refusal of the round (P1)
        window_learning.learn_window_from_refusal(ctx, _loop(), failed_capture, _context_fit_round_id(ctx))
    # The model-free change already made (the steps below) earns the first retry; memory keeps that view's unless refused.
    rebound = (ctx.active_context_mode, ctx.messages[0] if ctx.messages else None) != ctx.refusal_view
    from ouroboros.context_input_selection import exact_start_unread, project_start_input
    from ouroboros.context_sections import refresh_runtime_for_overflow
    from ouroboros.local_request_pages import ONE_NOTICE_STEP, paged_capture  # a paged copy: the one notice first
    from ouroboros.vision_routing import withhold_media_for_fit
    prepared = withhold_media_for_fit(ctx.accumulated_usage, refused) or (  # its originals explain it: same words, noted
                WAKE_DELIVERY_STEP if _project_wake_input(ctx, overflowed=True) else  # Astra r26: refresh, then move
                REFRESHED_INPUT_STEP if exact_start_unread(ctx) and refresh_runtime_for_overflow(ctx, only_if_smaller=False) else
                INPUT_POINTER_STEP if project_start_input(ctx) else REBOUND_VIEW_STEP if rebound else
                RESERVE_REPLY_STEP if sent_reply_tokens(failed_capture) > MAIN_REPLY_RESERVE_TOKENS else
                ONE_NOTICE_STEP if paged_capture(failed_capture) else "")
    return _recover_context_overflow(ctx, failed_capture, cost, prepared=prepared, sized=sized, start_captions=captions)


WAKE_DELIVERY_STEP = "wake_delivery"  # the change applied before the passes, when there was one
INPUT_POINTER_STEP = "input_pointer"  # or owner-Nano's exact input pointer beside a view its start counted exactly
REFRESHED_INPUT_STEP = "refreshed_input"  # or, before that pointer, its whole input beside the Runtime's fresh facts
REBOUND_VIEW_STEP = "rebound_view"  # or the view the refusal's route rebind narrowed
RESERVE_REPLY_STEP = "reserve_reply"  # or, its reply raised past the reserve (#4392), the same view at the reserve


def _recover_context_overflow(ctx: _RoundModelCallContext, failed_capture: Any, cost: float, *,
                              prepared: str = "", sized: bool = False, start_captions=None) -> Tuple[Any, float, str]:
    """Retry the prepared change, then the once-per-round refusal passes and handbook yields. A smaller
    refused candidate can now fit by withholding originals even if the initial text alone overfilled it.
    An exact-count-admitted unread start retries whole with fresh facts before its pointer takes its place."""
    from ouroboros.vision_routing import withhold_media_for_fit

    def _skipped(reason: str) -> Tuple[Any, float, str]:
        _emit_overflow_retry_skipped(ctx, reason)
        return None, cost, ctx.active_context_mode

    if not _failed_capture_is_comparable(failed_capture):
        return _skipped("failed_candidate_not_comparable")
    done = _loop()._context_overflow_retries(ctx.tools._ctx)
    changed = _loop()._context_overflow_retries(ctx.tools._ctx, "_context_overflow_changed")  # owner 2A reads the round
    if (fit := _loop()._measure_round_main_fit(ctx, automatic_pass_used=False)) is None:
        return None, cost, ctx.active_context_mode
    target, slack = _refusal_target(ctx, fit, failed_capture, rebound=prepared == REBOUND_VIEW_STEP)
    fit = (_loop()._measure_round_main_fit(ctx, automatic_pass_used=False) or fit) if ctx.refused_density else fit
    # A change known now is priced once in the refused line (#4207).
    if hold_round_change(ctx) and (told := _loop()._measure_round_main_fit(ctx, automatic_pass_used=False)):
        target, fit = None if target is None else target + told.measurement.estimated_input_tokens - fit.measurement.estimated_input_tokens, told
    refused_there = provider_started = getattr(failed_capture, "predicted_free_tokens", None) is None  # by the provider itself
    opened = failed_capture if provider_started else None  # the refusal the chosen reads opened on
    pending, passes = prepared, iter((("runtime_refresh",),) + REFUSAL_PASSES + BOOK_YIELD_PASSES)

    def taken(steps) -> bool:
        key = (fit.measurement.round_id, "+".join(steps))
        if key in done or steps in BOOK_YIELD_PASSES and not book_yield_due(ctx):
            return False
        done.add(key)
        numberless = (steps == REFUSAL_PASSES[0] and not getattr(failed_capture, "refused_before_dispatch", False)
                      and _refusal_window(ctx, fit, failed_capture, own=True)[0] is None)
        if not _apply_refusal_pass(ctx, steps, fit, target, slack, provider_started or cut and steps in READ_PASSES, cut=cut, numberless=numberless,
                                   earlier_change=not cut and fit.measurement.round_id in changed):
            return False
        changed.add(fit.measurement.round_id)
        return True

    while steps := (pending,) if pending else next(passes, ()) or past_estimate(ctx, failed_capture, fit, opened, done, changed):
        if steps == HEARD:
            provider_started, opened, passes = True, failed_capture, iter(READ_PASSES)
            continue
        ready, pending = bool(pending) or steps == ASKED, ""
        cut = target is not None and reply_ran_out(ctx, failed_capture)  # the same reply needs that room, or is cut again
        if steps == ("runtime_refresh",):
            from ouroboros.context_input_selection import project_start_input
            from ouroboros.context_sections import refresh_runtime_for_overflow
            if prepared == REFRESHED_INPUT_STEP:  # refreshed already; the whole input refused again: its pointer, before memory
                if not project_start_input(ctx):
                    continue
                steps = (INPUT_POINTER_STEP,)
            elif not refresh_runtime_for_overflow(ctx):
                continue
        elif not ready and not taken(steps):
            continue
        for joining in (READ_PASSES if steps in READ_PASSES else (*REFUSAL_PASSES, *READ_PASSES)) if cut else ():
            # Into this request, after any change made already, until that reply has its room or they are spent; my chosen reads
            # last, since the provider itself refused. What is then left is the slack, an estimate: no unread result pays for it.
            if (now := _loop()._measure_round_main_fit(ctx, automatic_pass_used=True)) is None:
                break
            target -= fit.measurement.estimated_input_tokens - now.measurement.estimated_input_tokens
            fit = now
            if target <= slack:
                break
            taken(joining)
        density, ctx.refused_density = ctx.refused_density, None
        if (fit := _loop()._measure_round_main_fit(ctx, automatic_pass_used=True)) is None:
            return None, cost, ctx.active_context_mode
        moved, asking = steps == (INPUT_POINTER_STEP,), steps == ASKED  # the work went to its source: the reply follows the view it left
        try:
            retry_msg, retry_cost = _loop()._dispatch_round_model(
                ctx, fit, attempt_cap=1 if refused_there else ctx.attempt_cap,  # the first request the provider sees is an ordinary one
                tell_changes=False, start_captions=start_captions,
                candidate_predicate=None if asking else _strict_context_shrink_predicate(failed_capture, moved=moved, exact=steps == (REFRESHED_INPUT_STEP,)),
                max_tokens=None if moved else min(int(getattr(failed_capture, "max_completion_tokens", 0) or 0) or MAIN_REPLY_RESERVE_TOKENS, MAIN_REPLY_RESERVE_TOKENS))
        except PhysicalAttemptPreconditionFailed:
            _emit_overflow_retry_skipped(ctx, "context_candidate_not_strictly_smaller", rung="+".join(steps))
            target, slack = measured_units(density, fit.measurement, target, slack)
            continue
        cost = float(cost or 0.0) + float(retry_cost or 0.0)
        if retry_msg is not None:
            return retry_msg, cost, ctx.active_context_mode
        capture = _loop().last_physical_attempt_capture()
        if getattr(capture, "refused_key", ""):
            return lapse_round_refusal(ctx, cost)  # Nano cannot repair a key limit. Keep the access wait.
        sized = own_size_refusal(ctx, capture, fit.measurement, sized)
        kind = ctx.accumulated_usage.get("_last_llm_error_kind")
        price = asking and (kind == "quota_exhausted" or getattr(ctx.tools._ctx, "_deferred_resource_refusal", None))
        if (kind == "request_too_large" or price) and nano_follows(ctx, ctx.context_fit_plan, ctx.active_context_mode):
            ctx.accumulated_usage["_last_llm_error_kind"] = "context_overflow"
            break  # Nano may fit the price of this request.
        if kind != "context_overflow":
            return lapse_round_refusal(ctx, cost)
        refused = ctx.accumulated_usage.get(REFUSED_CANDIDATE_KEY)
        failed_capture, start_captions = (_refused_candidate(refused), start_captions) if refused else (capture, None)
        remember_size_refusal(ctx, failed_capture, measured=True)
        if isinstance(ctx.accumulated_usage.get(RESTORED_UNKNOWN_ROUND_KEY), dict):
            return _skipped("round_holds_unresolved_attempt")
        ctx.accumulated_usage.pop(REFUSED_CANDIDATE_KEY, None)
        if not _failed_capture_is_comparable(failed_capture):
            return _skipped("failed_candidate_not_comparable")
        rebound = not refused and window_learning.learn_window_from_refusal(ctx, _loop(), failed_capture, _context_fit_round_id(ctx))
        if refused or getattr(failed_capture, "state", None) == "settled":
            pending = withhold_media_for_fit(ctx.accumulated_usage, refused)
        pending = pending or (REBOUND_VIEW_STEP if rebound else "")
        refused_there = refused_there or getattr(failed_capture, "predicted_free_tokens", None) is None
        if asking:  # the provider refused what only this host's estimate had: its word opens the reads, and judges their retries
            provider_started, opened, passes = refused_there, failed_capture, iter(READ_PASSES)
        fit, in_part = _loop()._measure_round_main_fit(ctx, automatic_pass_used=True) or fit, target is not None
        target, slack = _refusal_target(ctx, fit, failed_capture, rebound=rebound)
        fit = (_loop()._measure_round_main_fit(ctx, automatic_pass_used=True) or fit) if ctx.refused_density else fit
        if refused_limit(ctx) and (in_part or target is not None):  # Claude Code's: a sized pass takes in part, so the order starts over on the rest
            done.difference_update({(fit.measurement.round_id, "+".join(spent)) for spent in (*REFUSAL_PASSES, *READ_PASSES)})
            passes = iter((*REFUSAL_PASSES, *BOOK_YIELD_PASSES))
    return None, cost, ctx.active_context_mode


def _apply_refusal_pass(ctx: _RoundModelCallContext, steps: Tuple[str, ...], fit: Any, target: Optional[int],
                        slack: Optional[int] = None, refused: bool = False, *, earlier_change: bool = False,
                        numberless: bool = False, by: str = "refusal_pass", cut: bool = False) -> bool:
    """Apply a pass's steps in order until together they shed ``target``; True when the candidate changed.

    Each step is sized by what the earlier ones left: host copies that freed the room leave every body in place,
    bodies that paid the measured excess leave memory the slack (the owner's gradual order); an unknown target lets
    each step take its whole category, memory its slack first beside a known window. After a further refusal memory
    pays the rest before a just-chosen body, which goes last, only once the provider itself refused
    (``refused``): for the measured target left, or against an unknown one when nothing in the round changed
    (``earlier_change``, owner 2A), and once only reads are left (``READ_PASSES``) when no shown one yielded. No step pays
    for a directly required handbook (owner 1.11): an excess it alone explains, or an unknown one beside it, stops the
    pass; an unread start yields one map for it (owner 23.11, 1). A ``BOOK_YIELD_PASSES`` step changes nothing else.
    ``numberless``: the first pass holds memory at my tellings. ``cut``: a reply was cut off for want of room
    (``context_anchor.reply_ran_out``), and only that room is asked of a result nobody has read yet.
    ``by`` names its source views among this history's changes (``window_learning.within_preparation_limit`` its own).
    """
    changed, remaining, charged = False, target, 0  # below: a shown chosen read yields only to a provider
    ctx.refusal_policy = {"provider_refused": bool(refused), "tellings_only": numberless, "by": by, "cut": cut}
    ceiling = fit.measurement.estimated_input_tokens - target if target is not None else None
    for step in (*steps, "memory_rest") if "unseen_bodies" in steps else steps:  # memory before a chosen read (2A)
        if remaining is not None and remaining <= 0:
            break
        if getattr(ctx.context_fit_plan, "window_record", None) is not None or ctx.refusal_policy.get("facts_priced"):
            fit = _loop()._measure_round_main_fit(ctx, automatic_pass_used=True) or fit
        if not (step == "books" and ctx.active_context_mode == "max") and (book := getattr(fit.measurement, "required_book_tokens", 0) - charged):
            if remaining is None or remaining - (slack or 0) <= book:
                return changed or _shorten_book_map(ctx)
            remaining, charged = remaining - book, charged + book
        if ceiling is not None:
            ctx.refusal_policy["input_ceiling"] = ceiling + charged
        shed = _apply_refusal_step(ctx, step, fit, remaining, slack)
        if shed is not None:
            changed = True
            remaining = None if remaining is None else remaining - shed
    if cut:  # that room is a fact, the slack beside it an estimate: a chosen read yields to the first alone
        remaining -= slack or 0
    reads_left = steps == READ_PASSES[1]
    if refused and (not earlier_change if reads_left and not cut else (reads_left or "unseen_bodies" in steps) and (
            not (changed or earlier_change) if remaining is None else remaining > 0)):
        if ctx.refusal_policy.get("facts_priced"):
            fit = _loop()._measure_round_main_fit(ctx, automatic_pass_used=True) or fit
        changed |= _run_emergency_address_pass(ctx, fit, rung="chosen_bodies", goal_tokens=remaining).status == "applied"
    return changed


def _apply_refusal_step(ctx: _RoundModelCallContext, step: str, fit: Any, target: Optional[int],
                        slack: Optional[int] = None) -> Optional[int]:
    """Apply one step of a refusal pass to the live transcript: the tokens it shed, None when unchanged.

    Shown bodies pay the measured excess only, oldest first, a shown chosen read only after a provider's refusal
    (``refusal_policy``, ``context_source_view``): the work keeps its room (BIBLE P1). Unseen bodies pay what the
    pass still owes (all when unknown). The floor lowers memory's granularity for the rest and the slack, which
    only memory detail and ordinary host forms pay, a whole-or-outline section (``memory_floor``) only a measured
    excess: granularity changes, coverage stays (BIBLE P1). Unknown, it asks a known window's deficit, else that
    window's slack, else memory detail alone. A measured floor takes the Body Map's parts if tellings miss (from Max:
    the Low frame); the second pass's books rung remains for an unmeasured first pass, and memory's rest can then ask
    everything. A numberless refusal's floor (``refusal_policy``) holds memory at my tellings, the Map whole.
    A measured rest also bounds the retry, its facts row included, at the refused request's own line (#4207).
    """
    slack = _refusal_window(ctx, fit)[2] if slack is None else slack
    if step in ("host_copies", "bodies", "unseen_bodies"):
        goal = None if step == "host_copies" else target
        cut = step == "unseen_bodies" and (getattr(ctx, "refusal_policy", None) or {}).get("cut")
        if (step == "bodies" or cut) and target is not None and (goal := target - slack) <= 0:
            return None  # the measured excess is paid; memory pays the slack
        receipt = _run_emergency_address_pass(ctx, fit, rung=step, goal_tokens=goal)
        return max(0, int(receipt.reclaimed_tokens or 0)) if receipt.status == "applied" else None
    if step not in ("floor", "memory_rest", "books"):
        return None
    def shed_since_before() -> int:
        policy = getattr(ctx, "refusal_policy", None) or {}
        if target is not None and (ceiling := policy.get("input_ceiling")) is not None:
            after = _measure_trial_candidate(ctx, ctx.messages, refresh_facts=True)
            if after is None:
                return 0
            policy["facts_priced"] = True
            return target - (after.measurement.estimated_input_tokens - ceiling)
        after = _loop()._measure_round_main_fit(ctx, automatic_pass_used=True)
        return max(0, fit.measurement.estimated_input_tokens - after.measurement.estimated_input_tokens) if after else 0

    if step == "books":  # contributes only where the Map really stepped to its parts, in whatever frame
        held = (ctx.context_fit_plan, ctx.active_context_mode)
        _reproject_actual_overflow_low(ctx, books_must_save=target is not None)
        return shed_since_before() if (ctx.context_fit_plan, ctx.active_context_mode) != held else None
    # The rest of the measured excess with the slack (a slack-only ask outlines nothing), else a known window's
    # deficit with it, else its slack alone (a probe, not a measured density), else memory detail alone, or after
    # a further refusal everything memory can give.
    deficit = fit.measurement.capacity_deficit_tokens
    excess, asked = ((max(0, target - slack), min(slack, target)) if target else (deficit, slack) if deficit
                     else (WHOLE_CATEGORY, 0) if step == "memory_rest" else (0, slack or WHOLE_CATEGORY))
    order = {"telling_floor": True} if step == "floor" and target is not None else {"last_forms": True} if step == "memory_rest" and excess < WHOLE_CATEGORY else {}
    if step == "floor" and (getattr(ctx, "refusal_policy", None) or {}).get("tellings_only"):
        order = {"tellings_only": True}
    if target:  # the refusal measured this rest on its request, whose line then bounds the retry beside any window
        order["measured"] = True
    return shed_since_before() if _coarsen_memory_view(ctx, fit, saving=excess, slack=asked, **order) else None
