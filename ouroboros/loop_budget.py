"""Round and tree budgets, spending stops, forced exits and service cleanup for loop.py."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import pathlib
import queue

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple
from ouroboros import budget_pause
from ouroboros import task_pacing
from ouroboros.context_timing import measured_sections, section_spans, timed
from ouroboros.delivery_facts import release_candidate
from ouroboros.loop_transport import TransportWaitEpisode, park_transport_wait
from ouroboros.task_finalization import TERMINAL_ORIGIN_HOST_NOTICE, set_terminal_host_notice
from ouroboros.tools.registry import ToolRegistry
from ouroboros.tools.service_stop import service_identity_projection as _service_identity_projection
from ouroboros.context_fit import messages_carry_native_images
from ouroboros.transport_custody import RESTORED_UNKNOWN_ROUND_KEY, engine_hold, restored_loss_words, round_lost_answers
from ouroboros.usage_accounting import BillingAuthorityUnavailable, BudgetExceeded, ControlAuthorityUnavailable
from ouroboros.utils import json_dumps_utf8

if TYPE_CHECKING:  # annotation-only names; lazy under future annotations, never imported at runtime
    from ouroboros.loop_delivery import DeliveryCandidate
    from ouroboros.loop_round_limits import _RoundLimitContext


log = logging.getLogger("ouroboros.loop")


def _loop():
    """Read loop bindings at call time so tests can replace them on the parent module."""
    from ouroboros import loop

    return loop


def _server_web_allowed_by_task(ctx: Any) -> bool:
    """Whether the task's contract leaves the network to the main loop (native server-side search)."""
    contract = getattr(ctx, "task_contract", {}) if isinstance(getattr(ctx, "task_contract", {}), dict) else {}
    resources = contract.get("allowed_resources") if isinstance(contract.get("allowed_resources"), dict) else {}
    forbidden_names = {"web", "allow_web", "network", "allow_network", "internet", "external_network"}
    return not any(resources.get(name) is False for name in forbidden_names)


def _next_round_pays(ctx: Any) -> bool:
    """Whether the reached global limit stops this loop: owner 2A's one question (``usage_admission``) for the next
    round's own route, tier and server search against the LIVE limit on the task's payer root, so a limit raised
    mid-task lets it go on, read on the worker's thread; its every send still meets its reservation. A ledger it
    cannot read is no spent budget: the round goes on and that reservation decides."""
    from ouroboros.usage_admission import needs_paid_admission
    from ouroboros.usage_ledger import UsageAccountingError

    tool_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    route = (str(ctx.active_model or ""), bool(ctx.active_use_local),
             str(task_pacing.priced_wrapup_options(ctx).get("processing_preference") or ""),
             bool(getattr(ctx, "tool_schemas", None)) and _server_web_allowed_by_task(tool_ctx))
    root = getattr(tool_ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)
    try:
        return needs_paid_admission(route, root=root)
    except UsageAccountingError:
        log.warning("The total budget could not be read; the next round meets its reservation", exc_info=True)
        return False


def _strict_tree_settled_usd(tree_info: Any, ctx: Any, tool_ctx: Any) -> float:
    """Fresh, non-degraded tree known spend for a resumed wake (and its members); never falls back to own cost."""
    from ouroboros.usage_accounting import current_usage_scope

    scope = current_usage_scope()
    root_id = str((scope.root_task_id if scope is not None else "")
                  or getattr(tool_ctx, "root_task_id", "") or getattr(ctx, "task_id", "") or "")
    settled = tree_info.get("settled_usd") if isinstance(tree_info, dict) else None
    detail = ("unreadable" if not isinstance(tree_info, dict)
              else "integrity_degraded" if tree_info.get("integrity_degraded")
              else "settled_unknown" if (type(settled) not in (int, float)
                                         or not math.isfinite(float(settled)) or float(settled) < 0)
              else "")
    if detail:
        raise BillingAuthorityUnavailable(
            f"tree accounting unavailable ({detail}) for resumed wake {root_id}",
            kind="unreadable", cause="tree_accounting_unavailable", root_task_id=root_id,
        )
    return float(settled)


def _check_budget_limits(
    ctx: "_RoundLimitContext",
    budget_remaining_usd: Optional[float],
    cost_ceiling: Optional["task_pacing.CostCeiling"] = None,
) -> Optional[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """Budget decision after every unfinished spending round, tool and no-tool alike.

    ``ctx.budget_tail`` names the tail, and a cold Resume re-enters the tail
    recorded in ``resume_point.budget_tail``. Response handling anchors nanny
    requests before saving; only the tool tail arms tool controls. An
    accepted answer returns before this check, so it buys no extra paid final.
    """
    accumulated_usage = ctx.accumulated_usage
    blocked = lost_in_round(ctx) or held_in_round(ctx)
    raw_task_cost = accumulated_usage.get("cost")
    task_cost = float(raw_task_cost) if raw_task_cost is not None else None

    if budget_remaining_usd is not None and budget_remaining_usd <= 0 and _next_round_pays(ctx):
        from ouroboros.consciousness_hold import own_clock_spending_stop
        from ouroboros.host_notice import budget_spent, limit_word

        tool_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
        own_stop = own_clock_spending_stop(tool_ctx, budget_pause.RAIL_GLOBAL_EXHAUSTED, "global")
        spent = budget_spent(2 if own_stop else 1)
        finish_reason = spent["record"]
        accumulated_usage["execution_status"] = "cancelled" if own_stop else "failed"
        accumulated_usage["reason_code"] = "budget_exhausted"
        if own_stop:
            accumulated_usage["terminal_origin"] = TERMINAL_ORIGIN_HOST_NOTICE
        if ctx.round_idx <= 1 and not accumulated_usage.get("rounds") and not blocked:
            accumulated_usage["host_notice_row"] = spent
            trace = ctx.llm_trace if isinstance(ctx.llm_trace, dict) else {}
            suffix = _loop()._plan_gate_disclosure(tool_ctx, trace, forced_reason="budget_exhausted") if tool_ctx is not None else ""
            _loop()._record_forced_finalization(ctx, trace, reason_code="budget_exhausted",
                                                source="host_budget_rejection_before_work", candidate=None)
            return _loop()._compose_delivery_suffix(finish_reason, suffix), accumulated_usage, trace
        if not own_stop:  # After real work the exhaustion is an exact PAUSE (#1196), not a wrap-up call.
            budget_pause.request_pause(ctx, rail=budget_pause.RAIL_GLOBAL_EXHAUSTED, scope="global", reason_text=finish_reason)
        if own_stop or blocked:
            trace = ctx.llm_trace if isinstance(ctx.llm_trace, dict) else {}
            _loop()._finalize_forced_services(ctx, trace)
            return no_call_answer(ctx, trace, finish_reason, "budget_exhausted", source="budget_host_fallback",
                                  **({"host_words": True} if own_stop else {}))
        return _loop()._forced_final_answer(
            ctx, prompt=(f"[BUDGET LIMIT] {limit_word().capitalize()} exhausted. Produce your best final answer NOW "
                         "from the verified work so far; clearly mark anything unverified or incomplete. "
                         "An honest best-effort result is the expected outcome here."),
            fallback_text=finish_reason, reason_code="budget_exhausted")
    if cost_ceiling is None or cost_ceiling.state != task_pacing.COST_CEILING_ACTIVE:
        return None
    tool_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    # The prospective wrap-up probes are an explicit profile's authored margin. A
    # producer allowance stops when known spend reaches it, never one call early.
    authority = task_pacing.COST_STOP_EXPLICIT if tool_ctx is None else task_pacing.cost_stop_authority(tool_ctx)
    policy = None if tool_ctx is None else task_pacing.cost_stop_policy(tool_ctx)
    own_wake = bool(policy and policy.get("own_wake_allowance"))
    resumed_wake = bool(policy and policy.get("resumed_wake_allowance"))
    if resumed_wake:
        tree_info = _loop()._loop_tree_accounting(refresh=True, max_age_sec=0.0, strict=True)
        tree_cost: Optional[float] = _strict_tree_settled_usd(tree_info, ctx, tool_ctx)
    else:
        tree_info = _loop()._loop_tree_accounting(refresh=True, max_age_sec=_loop()._TREE_ACCOUNTING_MAX_STALE_SEC)
        tree_cost = tree_info.get("settled_usd") if isinstance(tree_info, dict) else None
    live_cap = tree_info.get("root_limit_usd") if isinstance(tree_info, dict) else None
    if live_cap is not None and (cost_ceiling.root_cap_usd is None
                                 or float(live_cap) != float(cost_ceiling.root_cap_usd)):
        # A mid-run amendment raised, or a late billing correction lowered, the effective
        # hard cap this loop started under (a correction shrinks it: sibling roots' spend
        # is part of the group figure); the authored early-stop point (ceiling_usd) keeps
        # its start-fixed value.
        cost_ceiling = task_pacing.CostCeiling(
            state=cost_ceiling.state, ceiling_usd=cost_ceiling.ceiling_usd, root_cap_usd=float(live_cap),
            planning_margin_usd=cost_ceiling.planning_margin_usd, basis=cost_ceiling.basis)
        if tool_ctx is not None:
            setattr(tool_ctx, "_cost_ceiling", cost_ceiling)  # later rounds read the refreshed cap
    # A tree-capped or own-clock wake ceiling is the ROOT's money (its fence covers the tree);
    # a global-share ceiling is global money.
    pause_scope = "root" if (cost_ceiling.root_cap_usd is not None or own_wake) else "global"
    deciding, spend_basis = task_pacing.resolve_deciding_spend(
        tree_cost_usd=tree_cost,
        task_cost_usd=task_cost,
        root_cap_usd=cost_ceiling.root_cap_usd,
    )
    ceiling_usd = cost_ceiling.ceiling_usd
    prompt_estimate = int(accumulated_usage.get("_context_prompt_estimate") or 0)
    global_remaining = _wrapup_global_remaining() if prompt_estimate > 0 and not ctx.active_use_local else None
    wrapup_fits = None
    # Owner Q10 (#1196): after an explicit Resume of a GRACEFUL pause the
    # last-fit rail no longer demands room for TWO reservations. The owner's
    # Resume spent exactly that early margin, so the one call that fits in the
    # already-authorized remainder is admitted instead of re-pausing on the
    # very number that paused the task; the ledger fence at the full cap still
    # arbitrates every send. A stop that needs no wrap-up room at all
    # (``wrapup_fits is False``) is unchanged.
    last_fit_relaxed = bool(getattr(tool_ctx, "_budget_resume_last_fit_relaxed", False))
    explicit = authority == task_pacing.COST_STOP_EXPLICIT
    continuation_view = None  # populated only when pricing temporarily replaces the pending ordinary fit
    if explicit and prompt_estimate > 0 and (
            global_remaining is not None or (cost_ceiling.root_cap_usd is not None and deciding is not None)):
        finish_reason = task_pacing.wrapup_last_fit_text(deciding, cost_ceiling, global_remaining)
        forced_prompt = f"[BUDGET LIMIT] {finish_reason} {_loop()._FORCED_BEST_EFFORT_TAIL}"
        request_args = dict(model=ctx.active_model, llm=ctx.llm, prompt_tokens=prompt_estimate,
                            use_local=ctx.active_use_local, screen=True,
                            processing_preference=task_pacing.priced_wrapup_options(ctx)["processing_preference"])
        balances = dict(root_cap_usd=cost_ceiling.root_cap_usd, deciding_usd=deciding,
                        global_remaining_usd=global_remaining)
        wrapup_args = dict(**request_args, **balances)
        wrapup_fits = task_pacing.wrapup_reservation_fits(**wrapup_args)
        two_fit = _second_reservation_fits(ctx, wrapup_args, wrapup_fits, relaxed=False)
        server_web = _loop()._server_web_allowed_by_task(getattr(getattr(ctx, "tools", None), "_ctx", None))
        if wrapup_fits is False or two_fit is False or (
            wrapup_fits is True and messages_carry_native_images(ctx.messages)
        ):
            # Pre-screen only: every proxy stop, and every image prompt the proxy
            # understates, is priced exactly on a COPY of the transcript (no
            # service finalization) before anything destructive happens.
            from ouroboros.loop_forced_finalization import _bind_forced_route

            probe_messages = [dict(message) for message in ctx.messages]
            _loop()._append_or_merge_user_message(probe_messages, forced_prompt)
            wrapup_fits, two_fit = _exact_reservations(ctx, probe_messages, balances, prompt_estimate,
                                                       last_fit_relaxed, server_web)
            pending_view = (getattr(tool_ctx, "context_fit_plan", None), getattr(tool_ctx, "active_context_mode", None))
            if (wrapup_fits is False or two_fit is False) and _bind_forced_route(ctx):
                continuation_view = pending_view
                # A cold tail's plan for the next ordinary round's route left that price unmeasured (a rendered
                # Nano's whole reply): the stop is priced again on the acting route's own fit; the switch stays.
                probe_messages = [dict(message) for message in ctx.messages]
                _loop()._append_or_merge_user_message(probe_messages, forced_prompt)
                wrapup_fits, two_fit = _exact_reservations(ctx, probe_messages, balances, prompt_estimate,
                                                           last_fit_relaxed, server_web)
        if wrapup_fits is False or two_fit is False:
            # The exact probe confirmed a stop: finalize services and prepare the
            # candidate that will be dispatched (forced augmentations included).
            trace = ctx.llm_trace if isinstance(ctx.llm_trace, dict) else {}
            tools_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
            presence_arm = (getattr(tools_ctx, "_presence_forced_declaration", None),
                            getattr(tools_ctx, "_presence_forced_pending", None))
            priced_prompt = _loop()._prepare_forced_prompt(ctx, forced_prompt, trace)
            from ouroboros.loop_forced_finalization import _deliver_forced_late_results

            _deliver_forced_late_results(ctx, trace)  # priced with the candidate, never added after
            prospective_messages = [dict(message) for message in ctx.messages]
            _loop()._append_or_merge_user_message(prospective_messages, priced_prompt)
            wrapup_request, send_messages = task_pacing.prepared_wrapup_candidate(
                ctx, prospective_messages, allow_server_web_search=server_web,
            )
            wrapup_args = dict(request=wrapup_request, **balances)
            wrapup_fits = task_pacing.wrapup_reservation_fits(**wrapup_args)
            if wrapup_fits is False:
                accumulated_usage["cost_stop_spend_basis"] = spend_basis
                accumulated_usage["cost_stop_rail"] = "wrapup_reservation_last_fit"
                budget_pause.request_pause(
                    ctx, rail=budget_pause.RAIL_WRAPUP_LAST_FIT, scope=pause_scope,
                    reason_text=task_pacing.wrapup_unaffordable_text(deciding, cost_ceiling, global_remaining),
                    context_view=continuation_view)
                return no_call_answer(
                    ctx, trace, task_pacing.wrapup_unaffordable_text(deciding, cost_ceiling, global_remaining),
                    "budget_exhausted", source="budget_wrapup_unaffordable",
                )
            if wrapup_fits is True and _second_reservation_fits(
                ctx, wrapup_args, wrapup_fits, relaxed=last_fit_relaxed,
            ) is False:
                accumulated_usage["cost_stop_spend_basis"] = spend_basis
                accumulated_usage["cost_stop_rail"] = "wrapup_reservation_last_fit"
                budget_pause.request_pause(ctx, rail=budget_pause.RAIL_WRAPUP_LAST_FIT,
                                           scope=pause_scope, reason_text=finish_reason, context_view=continuation_view)
                if blocked:
                    accumulated_usage.update(execution_status="failed", reason_code="budget_exhausted")
                    return no_call_answer(ctx, trace, finish_reason, "budget_exhausted", source="budget_host_fallback")
                return _loop()._forced_final_answer(
                    ctx, prompt=priced_prompt, _prompt_prepared=True,
                    fallback_text=finish_reason, reason_code="budget_exhausted",
                    _initial_messages=send_messages, _admitted_request=wrapup_request,
                    _admission=balances,  # the fresh send is admitted against these at its own price
                )
            # Repricing admitted ordinary work after all. No forced call is committed, so the
            # Presence arm the prepared prompt set is withdrawn: it would silence the ordinary reply.
            if tools_ctx is not None:
                tools_ctx._presence_forced_declaration, tools_ctx._presence_forced_pending = presence_arm
    if _ceiling_reached(deciding, ceiling_usd, authority):
        if spend_basis == task_pacing.SPEND_BASIS_TREE:
            spent_text = (
                f"Task tree spent ${deciding:.3f} (known spend, subagents included; "
                f"own calls ${task_cost:.3f})"
                if task_cost is not None
                else f"Task tree spent ${deciding:.3f} (known spend, subagents included)"
            )
        elif spend_basis == task_pacing.SPEND_BASIS_OWN_TREE_UNKNOWN:
            spent_text = (
                f"Task spent ${deciding:.3f} on its OWN calls (the tree's known total "
                "is unavailable right now, so subagent spend is not included — this is a "
                "lower bound)"
            )
        else:
            spent_text = f"Task spent ${deciding:.3f}"
        cap_text = (
            f"; the hard tree cap is ${cost_ceiling.root_cap_usd:.2f}"
            if cost_ceiling.root_cap_usd is not None else ""
        )
        finish_reason = (
            f"{spent_text}, {'over' if deciding > ceiling_usd else 'at'} the in-task cost ceiling ${ceiling_usd:.2f} "
            f"({cost_ceiling.basis or 'resolved at task start'}){cap_text}. Budget exhausted."
        )
        accumulated_usage["cost_stop_spend_basis"] = spend_basis
        from ouroboros.consciousness_hold import own_clock_spending_stop
        own_stop = own_clock_spending_stop(tool_ctx, budget_pause.RAIL_GRACEFUL_CEILING, pause_scope, cost_ceiling=cost_ceiling)
        if not own_stop:
            budget_pause.request_pause(ctx, rail=budget_pause.RAIL_GRACEFUL_CEILING,
                                       scope=pause_scope, reason_text=finish_reason, context_view=continuation_view)
        if own_stop or not explicit or blocked:
            accumulated_usage.update(execution_status="cancelled" if own_stop else "failed", reason_code="budget_exhausted")
            trace = ctx.llm_trace if isinstance(ctx.llm_trace, dict) else {}
            _loop()._finalize_forced_services(ctx, trace)
            return no_call_answer(ctx, trace, finish_reason, "budget_exhausted", source="budget_host_fallback",
                                  **({"host_words": True} if own_stop else {}))
        return _loop()._forced_final_answer(
            ctx,
            prompt=f"[BUDGET LIMIT] {finish_reason} {_loop()._FORCED_BEST_EFFORT_TAIL}",
            fallback_text=finish_reason,
            reason_code="budget_exhausted",
        )
    if own := getattr(ctx, "own_view", None):  # priced and never sent: the work goes on in its own view, with its own tools
        from ouroboros.loop_model_call import publish_rebound_view

        ctx.own_view, (plan, mode, ctx.tool_schemas) = None, own
        left, shown, ctx.messages[:] = tool_ctx.active_context_mode, ctx.messages[0], plan.reproject_transcript(ctx.messages, mode)
        publish_rebound_view(ctx.tools, plan, mode, ctx.messages, ctx.tool_schemas, left, shown)
    return None


def _exact_reservations(ctx: "_RoundLimitContext", probe_messages: list, balances: Dict[str, Any],
                        prompt_estimate: int, relaxed: bool, server_web: bool) -> Tuple[Optional[bool], Optional[bool]]:
    """``(fits, two_fit)``: the exact price of the request ``probe_messages`` (a copy) would send, against
    ``balances``, for one reservation and for two (``_second_reservation_fits``). Nothing is finalized or sent."""
    from ouroboros.loop_forced_finalization import _forced_physical_context
    from ouroboros.usage_accounting import bind_physical_attempt_context

    # Priced under the probe's own Main measurement: a rendered Nano reserves the reply
    # the window leaves, not the whole ceiling (which over-reserved a wrap-up that fits).
    with bind_physical_attempt_context(_forced_physical_context(ctx, probe_messages)):
        probe = task_pacing.prospective_wrapup_attempt_request(
            llm=ctx.llm, messages=probe_messages, model=ctx.active_model, task_id=ctx.task_id,
            reasoning_effort=ctx.active_effort, tools=ctx.tool_schemas,
            allow_server_web_search=server_web, prompt_tokens=prompt_estimate,
            use_local=ctx.active_use_local, **task_pacing.priced_wrapup_options(ctx),
        )
    wrapup_args = dict(request=probe, **balances, allow_ordinary_lookup=True)
    fits = task_pacing.wrapup_reservation_fits(**wrapup_args)
    return fits, _second_reservation_fits(ctx, wrapup_args, fits, relaxed=relaxed)


def _second_reservation_fits(ctx: "_RoundLimitContext", wrapup_args: Dict[str, Any],
                             wrapup_fits: Optional[bool], *, relaxed: bool) -> Optional[bool]:
    """The two-reservation (last-fit) probe, or ``None`` when it does not decide.

    Priced only while ONE reservation fits (otherwise the harder stop already
    decides). Under the Q10 relaxation the probe still runs, so the admitted
    early call is DISCLOSED on the usage record, but it no longer stops the
    task: the one affordable call is placed and the ledger fence keeps binding.
    """
    if wrapup_fits is not True:
        return None
    second = task_pacing.wrapup_reservation_fits(**wrapup_args, reservation_count=2)
    if relaxed and second is False:
        ctx.accumulated_usage["budget_resume_last_fit_admitted"] = {
            "round_idx": int(ctx.round_idx), "reservations_affordable": 1,
            "basis": "owner_resume_relaxed_last_fit"}
        return None
    return second


def _resolve_task_cost_ceiling(
    ctx: Any, budget_remaining_usd: Optional[float],
) -> "task_pacing.CostCeiling":
    """Return and retain the task's once-resolved cost stop."""
    disclosed = getattr(ctx, "_cost_ceiling", None)
    if isinstance(disclosed, task_pacing.CostCeiling):
        return disclosed
    resolved = task_pacing.resolve_task_cost_ceiling(ctx, budget_remaining_usd)
    setattr(ctx, "_cost_ceiling", resolved)
    return resolved


def _wrapup_global_remaining() -> Optional[float]:
    """Read one fresh wallet observation for this phase's candidate comparisons."""
    from ouroboros.usage_accounting import current_usage_scope, usage_projection

    scope = current_usage_scope()
    if scope is None or not scope.task_id:
        return None
    try:
        projection = usage_projection(scope.drive_root, global_limit_usd=scope.global_limit_usd,
                                      include_roots=False)
        if projection.get("integrity_degraded"):
            return None
        remaining = projection.get("remaining_known_usd")
        return None if remaining is None else float(remaining)
    except Exception:
        log.debug("Wrap-up global budget observation unavailable", exc_info=True)
        return None


_TREE_ACCOUNTING_MAX_STALE_SEC = 120.0


def _loop_tree_accounting(
    *, refresh: bool, max_age_sec: float = 30.0, strict: bool = False,
) -> Optional[Dict[str, Any]]:
    """Return nullable, bounded-stale spend for the current task's root tree.

    ``strict`` is the money reader's contract (``refresh_root_accounting``):
    one fresh successful observation or ``None``, never the display cache.
    """
    try:
        from ouroboros.usage_accounting import (
            current_usage_scope,
            last_root_accounting,
            refresh_root_accounting,
        )

        from ouroboros.usage_admission import accounting_key

        scope = current_usage_scope()
        if scope is None or not scope.root_task_id:
            return None
        key = accounting_key(scope)  # a Continue's successor paces on its whole-work GROUP
        if scope.billing_group_id:
            from ouroboros.usage_admission import task_money_snapshot
            return task_money_snapshot(scope.drive_root, {"id": scope.task_id}, scope.root_task_id,
                                       root_limit=scope.root_limit_usd)
        if refresh:
            return refresh_root_accounting(scope.drive_root, key, max_age_sec=max_age_sec, strict=strict)
        return last_root_accounting(key)
    except Exception:
        log.debug("Tree accounting telemetry unavailable", exc_info=True)
        return None


def _soft_land_exhausted_ceiling(
    limit_ctx: "_RoundLimitContext",
    cost_ceiling: "task_pacing.CostCeiling",
) -> Optional[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """Pause even before the first call so Resume can use the remaining allowance.
    Only actors without exact continuation can buy a final answer here."""
    if cost_ceiling.state != task_pacing.COST_CEILING_EXHAUSTED_SOFT_LAND:
        return None
    cap_text = f"${cost_ceiling.root_cap_usd:.2f}" if cost_ceiling.root_cap_usd is not None else "the per-task tree cap"
    margin_text = (f"${cost_ceiling.planning_margin_usd:.2f}" if cost_ceiling.planning_margin_usd is not None
                   else "the wrap-up planning margin")
    soft_land_reason = (
        f"Per-task tree cap {cap_text} leaves no working room above the "
        f"wrap-up planning margin ({margin_text}). Budget exhausted."
    )
    budget_pause.request_pause(limit_ctx, rail=budget_pause.RAIL_SOFT_LAND, scope="root",
                               reason_text=soft_land_reason)
    if held_in_round(limit_ctx):
        return finish_held_round(limit_ctx, soft_land_reason, "budget_exhausted", source="budget_host_fallback")
    trace = limit_ctx.llm_trace if isinstance(limit_ctx.llm_trace, dict) else {}
    priced_prompt = _loop()._prepare_forced_prompt(
        limit_ctx, f"[BUDGET LIMIT] {soft_land_reason} {_loop()._FORCED_BEST_EFFORT_TAIL}", trace,
    )
    from ouroboros.loop_forced_finalization import _deliver_forced_late_results

    _deliver_forced_late_results(limit_ctx, trace)  # priced with the candidate, never added after
    prospective = [dict(message) for message in limit_ctx.messages]
    _loop()._append_or_merge_user_message(prospective, priced_prompt)
    request, send_messages = task_pacing.prepared_wrapup_candidate(
        limit_ctx, prospective, allow_server_web_search=_loop()._server_web_allowed_by_task(
            getattr(getattr(limit_ctx, "tools", None), "_ctx", None)),
    )
    tree_info = _loop()._loop_tree_accounting(refresh=True, max_age_sec=0.0)
    deciding, spend_basis = task_pacing.resolve_deciding_spend(
        tree_cost_usd=tree_info.get("settled_usd") if isinstance(tree_info, dict) else None,
        task_cost_usd=float(limit_ctx.accumulated_usage.get("cost") or 0.0),
        root_cap_usd=cost_ceiling.root_cap_usd,
    )
    limit_ctx.accumulated_usage["cost_stop_spend_basis"] = spend_basis
    admission = dict(root_cap_usd=cost_ceiling.root_cap_usd, deciding_usd=deciding or 0.0,
                     global_remaining_usd=_wrapup_global_remaining() if not limit_ctx.active_use_local else None,
                     use_local=limit_ctx.active_use_local)
    if task_pacing.wrapup_reservation_fits(request=request, **admission, allow_ordinary_lookup=True) is False:
        limit_ctx.accumulated_usage["cost_stop_rail"] = "wrapup_reservation_last_fit"
        return _loop()._forced_fallback_result(
            limit_ctx, trace, soft_land_reason, "budget_exhausted",
            source="budget_wrapup_unaffordable",
        )
    return _loop()._forced_final_answer(
        limit_ctx, prompt=priced_prompt, _prompt_prepared=True,
        fallback_text=soft_land_reason, reason_code="budget_exhausted",
        _initial_messages=send_messages, _admitted_request=request, _admission=admission,
    )


@dataclass
class _LoopExitContext:
    tools: ToolRegistry
    drive_root: Optional[pathlib.Path]
    task_id: str
    event_queue: Optional[queue.Queue]
    drive_logs: pathlib.Path
    accumulated_usage: Dict[str, Any]
    llm_trace: Dict[str, Any]
    trace_ctx: Any = None
    previous_execution_trace: Any = None

    def attach_exception_evidence(self, exc: Exception) -> None:
        """Keep the original usage and trace on a lifecycle error. If attachment fails,
        the caller reports an unknown outcome and still sees the original exception."""
        try:
            setattr(exc, "_ouroboros_loop_usage", self.accumulated_usage)
            setattr(exc, "_ouroboros_loop_trace", self.llm_trace)
        except Exception:
            log.debug("Loop exception evidence could not be attached", exc_info=True)


def held_in_round(ctx: Any) -> bool:
    """An unreleased unsent request also bars an automatic recap, without claiming a lost answer."""
    return bool(engine_hold(getattr(ctx, "accumulated_usage", None) or {}, getattr(ctx, "round_idx", None)))


def finish_held_round(ctx: _RoundLimitContext, fallback: str, reason: str, *,
                      source: str = "deadline_host_fallback", control: str = "") -> tuple:
    """The limit ends the round. The open reservation only prevents buying a summary."""
    trace = ctx.llm_trace if isinstance(ctx.llm_trace, dict) else {}
    _loop()._finalize_forced_services(ctx, trace)
    ctx.accumulated_usage.update(execution_status="failed", reason_code=reason)
    candidate = _loop()._live_delivery_candidate(ctx)
    saved = candidate.full_text if candidate is not None else _loop()._last_assistant_text(ctx.messages)
    result = no_call_answer(ctx, trace, saved or fallback, reason,
                            source="held_saved_answer" if saved else source, host_words=not saved)
    if control and ctx.accumulated_usage.get("reason_code") == reason:  # an immediate Stop still wins
        result[2]["forced_finalization"]["control_reason"] = control
    return result


def lost_in_round(limit_ctx: Any) -> bool:
    """Whether this round lost an answer that nothing has replaced: a Wrap up or a deadline buys no recap over it. A
    saved legacy round keeps its own rails and its own fuller hint."""
    usage = getattr(limit_ctx, "accumulated_usage", None) or {}
    return RESTORED_UNKNOWN_ROUND_KEY not in usage and bool(round_lost_answers(usage, getattr(limit_ctx, "round_idx", None)))


def no_call_answer(limit_ctx: _RoundLimitContext, llm_trace: Dict[str, Any], text: str, reason_code: str,
                   **facts: Any) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """An ending that asks no model again. This round's lost answers and their unknown cost go beside its answer as a
    host notice: retained bytes and the host's own record stay exact. Chat never shows that field, so the host also
    says them once on the work's card, unless the ending's own words already do."""
    usage = limit_ctx.accumulated_usage
    lost = restored_loss_words(usage, limit_ctx.round_idx) if lost_in_round(limit_ctx) else ""
    result = _loop()._forced_fallback_result(limit_ctx, llm_trace, text, reason_code, provider_notice=lost, **facts)
    notice = str(usage.get("terminal_host_notice") or "")
    if lost.strip() not in f"{result[0]}\n{notice}":  # a stale answer's own notice replaced the one given here
        set_terminal_host_notice(usage, notice, lost)
    if lost and lost.strip() not in result[0] and limit_ctx.emit_progress is not None:
        limit_ctx.emit_progress(lost.strip())
    return result


def _handle_budget_exceeded(
    exc: BudgetExceeded,
    ctx: _LoopExitContext,
    *,
    limit_ctx: Optional[_RoundLimitContext] = None,
    episode: Optional[TransportWaitEpisode] = None,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Apply the physical-attempt dispatch rail without spending a wrap-up call."""
    from ouroboros.outcomes import selected_final_answer

    physical_calls: Optional[int] = None
    try:
        from ouroboros.usage_accounting import usage_breakdown

        budget_root = (
            getattr(ctx.tools._ctx, "budget_drive_root", None)
            or ctx.drive_root
            or getattr(ctx.tools._ctx, "drive_root", None)
        )
        if budget_root is not None:
            attempt_evidence = usage_breakdown(
                pathlib.Path(budget_root), task_id=str(ctx.task_id),
            )
            physical_calls = int(attempt_evidence.get("physical_calls") or 0)
            if attempt_evidence.get("integrity_degraded"):
                physical_calls = None
    except Exception:
        log.exception("Could not inspect task attempts after budget rail")
    from ouroboros.task_carrier import conversation_origin
    direct_chat = conversation_origin(ctx.tools._ctx)  # the owner's foreground turn, in whichever process
    replay_safe = physical_calls == 0 and not direct_chat
    scope = str(getattr(exc, "limit_scope", "global") or "global")
    resource_limit = {
        "status": "paused_before_dispatch" if replay_safe else "resource_limited",
        "scope": scope,
        "root_task_id": str(getattr(exc, "root_task_id", "") or ""),
        "physical_calls": physical_calls,
        "replay_safe": replay_safe,
        "auto_resume": False,
        "resume_policy": (
            "increase_or_reset_budget_then_retry"
            if direct_chat
            else ("manual_same_generation" if replay_safe else "cancel_or_new_run")
        ),
    }
    from ouroboros.consciousness_hold import own_clock_spending_stop
    own_stop = own_clock_spending_stop(ctx.tools._ctx, budget_pause.RAIL_DISPATCH_REFUSED, scope)
    if limit_ctx is not None:
        limit_ctx.tools, limit_ctx.llm_trace = ctx.tools, ctx.llm_trace
    with park_transport_wait(episode, limit_ctx, ctx.drive_logs, ctx.task_id, parks=not own_stop):
        if replay_safe and not own_stop:
            raise exc
        if limit_ctx is not None and not own_stop:
            budget_pause.request_pause(
                limit_ctx, rail=budget_pause.RAIL_DISPATCH_REFUSED, scope=scope,
                reason_text=str(exc), root_task_id=resource_limit["root_task_id"])
            resource_limit["exact_pause_unavailable"] = str(ctx.accumulated_usage.get("exact_pause_unavailable") or "")
    ctx.accumulated_usage["execution_status"] = "cancelled" if own_stop else "failed"
    ctx.accumulated_usage["reason_code"] = "budget_exhausted"
    ctx.accumulated_usage["resource_limit"] = resource_limit
    ctx.llm_trace["resource_limit"] = resource_limit
    _loop()._emit_checkpoint_event(ctx.event_queue, ctx.task_id, ctx.drive_logs, {
        "checkpoint_kind": "budget_scope_paused",
        **resource_limit,
    })
    if (
        scope == "root"
        and ctx.event_queue is not None
        and not direct_chat
        and not own_stop
    ):
        try:
            ctx.event_queue.put_nowait({
                "type": "budget_root_fence",
                "task_id": ctx.task_id,
                "root_task_id": resource_limit["root_task_id"],
                "resource_limit": resource_limit,
            })
        except Exception:
            log.error("Could not publish root budget fence for %s", ctx.task_id, exc_info=True)
    # A physical budget rail is terminal for this execution. Finalize task
    # services before testing or creating a DeliveryCandidate so no
    # pre-teardown answer is published on stale service/output evidence. The
    # outer cleanup repeats this helper only as an idempotent safety net.
    if limit_ctx is not None:
        _loop()._finalize_forced_services(limit_ctx, ctx.llm_trace)
    else:
        _loop()._finalize_task_services(ctx)
    candidate_seen: Optional[DeliveryCandidate] = None
    if limit_ctx is not None:
        # The exception can arrive after a substantive answer entered a service
        # re-loop. Re-read the live evidence now; the round-start snapshot alone
        # cannot prove that candidate is still current.
        candidate_seen = _loop()._live_delivery_candidate(limit_ctx)
        current_candidate = _loop()._current_delivery_candidate(limit_ctx, ctx.llm_trace)
        if current_candidate is not None:
            return no_call_answer(limit_ctx, ctx.llm_trace, current_candidate.full_text, "budget_exhausted",
                                  source="budget_host_fallback", retained_source="budget_preserve",
                                  retained_control="budget_preserve")
        if candidate_seen is not None:
            candidate_seen.degraded = True
            candidate_seen.degraded_reason = "budget_exhausted"
            candidate_seen.finalization_control = "budget_stale_rejected"
            _loop()._publish_delivery_candidate(ctx.tools, candidate_seen, ctx.llm_trace)
    if latched := selected_final_answer("", ctx.llm_trace).strip():
        ctx.accumulated_usage["_best_effort_extracted"] = True
        if limit_ctx is not None:
            return no_call_answer(limit_ctx, ctx.llm_trace, latched, "budget_exhausted", source="budget_latched_fallback", fresh=True)
        return latched, ctx.accumulated_usage, ctx.llm_trace
    from ouroboros.delivery_seal import words_overtook

    if candidate_seen is not None and not words_overtook(ctx.tools._ctx, candidate_seen):
        return no_call_answer(limit_ctx, ctx.llm_trace, candidate_seen.full_text, "budget_exhausted",
                              source="budget_stale_candidate_preserved")
    message = (
        "🚫 Model budget exhausted before another model dispatch. Increase or reset "
        "the global/root budget, then retry or resume the request. Starting a new run "
        "before changing the budget will hit the same limit."
        if direct_chat
        else (
            "🚫 Resource limit reached before another model dispatch. The task was not "
            "auto-resumed; cancel it or start a new run unless the recorded checkpoint "
            "is explicitly replay-safe."
        )
    )
    if limit_ctx is not None:
        return no_call_answer(limit_ctx, ctx.llm_trace, message, "budget_exhausted", source="budget_host_fallback",
                              **({"host_words": True} if own_stop else {}))
    if own_stop:
        ctx.accumulated_usage["terminal_origin"] = TERMINAL_ORIGIN_HOST_NOTICE
    return message, ctx.accumulated_usage, ctx.llm_trace


def _handle_authority_unavailable(
    exc: BillingAuthorityUnavailable | ControlAuthorityUnavailable,
    ctx: _LoopExitContext,
    *,
    limit_ctx: Optional[_RoundLimitContext] = None,
    episode: Optional[TransportWaitEpisode] = None,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """An authority that cannot be established is no money fact (owner 2026-10-14, ab53 = A).

    An unreadable billing authority or dispatch fence parks the SAME thought on the
    exact pause under reason ``authority``, member-only: its Resume rereads the original
    group and global authority strictly, and its sent runs are observed, never stopped
    (00a5 = A). That raises, so this returns only when no exact pause can be saved, or
    for a refused billing authority (missing lineage, foreign binding): then an
    infrastructure interruption keeps the saved work, with no root fence, budget advice
    or paid wrap-up, and never promises that waiting fixes it.
    """
    from ouroboros.pause_notices import authority_code, authority_interruption_notice

    billing = isinstance(exc, BillingAuthorityUnavailable)
    subject = "billing authority" if billing else "dispatch-fence authority"
    code = f"billing_authority_{exc.kind}" if billing else authority_code(exc.cause)  # a Safety record's own
    if limit_ctx is not None:
        limit_ctx.tools, limit_ctx.llm_trace = ctx.tools, ctx.llm_trace
    with park_transport_wait(episode, limit_ctx, ctx.drive_logs, ctx.task_id, detail=code, parks=exc.kind == "unreadable"):
        if exc.kind == "unreadable" and limit_ctx is not None:
            # The failed authority may name a billing group; the saved member keeps its own root lineage.
            budget_pause.request_pause(
                limit_ctx, rail=budget_pause.RAIL_BILLING_AUTHORITY if billing else budget_pause.RAIL_CONTROL_AUTHORITY,
                scope="task", reason_text=str(exc), cause=exc.cause)
    usage = ctx.accumulated_usage
    fact = {"kind": exc.kind, "cause": exc.cause, "root_task_id": getattr(exc, "root_task_id", ""), "detail": str(exc),
            "exact_pause_unavailable": str(usage.get("exact_pause_unavailable") or "")}
    if save_failure := usage.pop("pause_save_failure", None):
        fact["pause_save_failure"] = save_failure
    usage.update(execution_status="infra_failed", reason_code=code, billing_authority=fact)
    ctx.llm_trace["billing_authority"] = fact
    notice = authority_interruption_notice(fact, subject=subject, code=code)
    usage["host_notice_row"] = notice
    message = notice["record"]
    if limit_ctx is None:
        _loop()._finalize_task_services(ctx)
        return message, usage, ctx.llm_trace
    _loop()._finalize_forced_services(limit_ctx, ctx.llm_trace)
    return no_call_answer(limit_ctx, ctx.llm_trace, message, code, source="authority_host_notice")


def _cleanup_loop_resources(
    stateful_executor: Any,
    ctx: _LoopExitContext,
) -> None:
    """Release attempt-scoped executors, services, and delegated runs."""
    if ctx.trace_ctx is not None:  # its web_search's Standard retry sink (``run_llm_loop``) ends with the loop
        ctx.trace_ctx._execution_trace, ctx.trace_ctx._standard_retry_mark = ctx.previous_execution_trace, None
    # Caller release has already transferred any physical tail before this
    # logical exit. Prune only joined observations; old-attempt tails stay owned.
    try:
        budget_pause.forget_tool_scope(ctx.tools._ctx)
    except Exception:
        log.debug("Tool-future registry scope could not be dropped", exc_info=True)
    if stateful_executor:
        try:
            from ouroboros.tools.browser import cleanup_browser

            stateful_executor.submit(cleanup_browser, ctx.tools._ctx).result(timeout=5)
        except Exception:
            log.debug("Browser cleanup on executor thread failed or timed out", exc_info=True)
        try:
            stateful_executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            log.warning("Failed to shutdown stateful executor", exc_info=True)
    # Task-session MCP servers end with their loop on every exit, a cold pause included (the
    # early return below); a warm owner wait never leaves the loop. Never raises.
    from ouroboros.mcp_task_session import close_context_sessions
    close_context_sessions(ctx.tools._ctx)
    _loop()._finalize_task_services(ctx)
    # The full DeliveryCandidate is loop-local: only its compact
    # hash/revision projection remains in llm_trace after this cleanup. Clear
    # it after the idempotent teardown safety net so cleanup cannot erase the
    # only complete answer before service evidence lands.
    release_candidate(ctx.tools._ctx)
    if ctx.drive_root is None or not ctx.task_id:
        return
    if getattr(ctx.tools._ctx, "_budget_pausing", False):
        # The task is NOT terminal: its delegated runs stay under its custody
        # (observed and stop-requested on the durable pause row); the periodic
        # sweep keeps covering them. A terminal reconciliation here would
        # misstate a nonterminal task as ended.
        return
    try:
        from ouroboros.delegate_custody import custody_root, release_task_runs
        from ouroboros.delegate_custody_reconcile import attach_only_gateway

        # A delegated run is a resource this task HOLDS, like a service or
        # an executor: a terminalized parent leaving one running has a
        # mutating process nothing is watching. The durable reconciler still
        # covers a worker dying before here; this is the ordinary path. The
        # run is cancelled only behind a DELIBERATE owner terminal (B1-A); the
        # durable result is usually not written yet at this point, so a live
        # run is left to the next sweep, which re-reads it. Exit does not
        # admit: the transport attaches only (a dead daemon is never started
        # from a loop exit) and no pending invocation is replayed here.
        release_task_runs(custody_root(ctx.tools._ctx), ctx.task_id, gateway_factory=attach_only_gateway)
    except Exception:
        log.debug("Failed to release delegated runs for task %s", ctx.task_id, exc_info=True)


def _finalize_task_services(ctx: _LoopExitContext) -> bool:
    """Finalize newly observed task services and record answer-bound evidence.

    Returns True only when a new stopped/kept/error observation was added.  The
    same helper is safe both immediately before acceptance and from ``finally``.
    """

    if ctx.drive_root is None or not ctx.task_id:
        return False
    try:
        from ouroboros.tools.services import stop_task_services

        finalized = stop_task_services(ctx.tools._ctx)
        seen = getattr(ctx.tools._ctx, "_service_finalization_signatures", None)
        if not isinstance(seen, set):
            seen = set()
            ctx.tools._ctx._service_finalization_signatures = seen
        fresh = []
        for service in finalized:
            if not isinstance(service, dict):
                continue
            signature = hashlib.sha256(json_dumps_utf8(
                _service_identity_projection(service),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")).hexdigest()
            if signature in seen:
                continue
            seen.add(signature)
            fresh.append(service)
        # The producer tags every payload with its ``lifecycle`` (and corrects legacy
        # labels itself, ``services.stop_task_services``): teardown classifies by that
        # tag, not by the service payload's internal stop fields.
        stopped, kept, pending = [], [], []
        for service in fresh:
            lifecycle = str(service.get("lifecycle") or "")
            if lifecycle == "kept":
                kept.append(service)
            elif lifecycle == "cleanup_pending":
                pending.append(_service_identity_projection(service))
            else:
                stopped.append(service)
        for kind, services in (("services_stopped", stopped),
                               ("service_finalization_error", pending), ("services_kept", kept)):
            if not services:
                continue
            details = {"services": services}
            if kind == "service_finalization_error":
                details["error"] = "service cleanup was not confirmed"
            # Real launch receipts already reached the two checkpoints readers at the producer.
            if legacy := [service for service in services if not service.get("launch_id") or kind == "services_kept"]:
                _loop()._emit_checkpoint_event(ctx.event_queue, ctx.task_id, ctx.drive_logs, {
                    "checkpoint_kind": kind, "services": legacy,
                })
            ctx.llm_trace.setdefault("verification_events", []).append({"kind": kind, **details})
        return bool(fresh)
    except Exception as exc:
        log.debug("Failed to stop task services", exc_info=True)
        event = {
            "kind": "service_finalization_error",
            "services": [],
            "error": f"{type(exc).__name__}: {exc}",
        }
        signature = hashlib.sha256(json.dumps(
            event, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        seen = getattr(ctx.tools._ctx, "_service_finalization_signatures", None)
        if not isinstance(seen, set):
            seen = set()
            ctx.tools._ctx._service_finalization_signatures = seen
        if signature in seen:
            return False
        seen.add(signature)
        ctx.llm_trace.setdefault("verification_events", []).append(event)
        return True


def _finish_tool_round_budget(
    ctx: _RoundLimitContext, budget_remaining_usd: Optional[float],
    cost_ceiling: "task_pacing.CostCeiling", active_model: str,
    active_use_local: bool, active_effort: str, *, context_prepared: bool = False, ready_finish: bool = False,
) -> Optional[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """Complete the existing budget decision after warm or cold owner input.

    The batch's delegate requests were observed with its response, before any
    save or park, so a cold continuation owes only this decision: no old tool
    is executed and no nanny anchor is rebuilt here. ``context_prepared``: the loop already read the candidate's
    evidence for this tail. ``ready_finish``: a selected finish waits behind this call, so only money that is
    actually gone decides here; a prospective wrap-up margin buys nothing over ready work.
    """
    if not context_prepared:
        _loop()._prepare_post_tool_budget_context(
            ctx.tools, ctx, ctx.llm_trace, active_model, active_use_local, active_effort)
    if ready_finish and not authored_completion_budget_exhausted(ctx, budget_remaining_usd, cost_ceiling):
        return None
    result = _loop()._check_budget_limits(ctx, budget_remaining_usd, cost_ceiling=cost_ceiling)
    if result is None:
        return None
    text, usage, trace = result
    _loop()._merge_finalization_trace(ctx.llm_trace, trace)
    return text, usage, ctx.llm_trace


def _finish_no_tool_round_budget(
    ctx: _RoundLimitContext, budget_remaining_usd: Optional[float],
    cost_ceiling: "task_pacing.CostCeiling",
) -> Optional[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """The SAME budget decision after a no-tool round that did not finish.

    A round whose answer was not accepted continues to spend, whether or not it
    called tools — but only the tool tail ever reached `_check_budget_limits`,
    so a task that kept re-answering under review feedback could run past the
    ceiling untouched (#1223). This is the tool tail's own comparison and
    nothing else: no `_prepare_post_tool_budget_context`, whose delivery-control arming belongs
    to a tool batch's effects. The current delivery candidate is untouched, so a
    eligible budget exit checkpoints the answer the round produced. Its cold
    continuation must return to this tail without tool-only control arming.
    """
    ctx.budget_tail = "no_tool"
    result = _loop()._check_budget_limits(ctx, budget_remaining_usd, cost_ceiling=cost_ceiling)
    if result is None:
        return None
    text, usage, trace = result
    _loop()._merge_finalization_trace(ctx.llm_trace, trace)
    return text, usage, ctx.llm_trace


def _prepare_post_tool_budget_context(
    tools: ToolRegistry,
    limit_ctx: _RoundLimitContext,
    llm_trace: Dict[str, Any],
    active_model: str,
    active_use_local: bool,
    active_effort: str,
) -> None:
    """Refresh candidate evidence and the actual route before budget wrap-up.

    The evidence read is the typed one (`_delivery_evidence_state`): an
    unreadable fingerprint is UNKNOWN, so a retained answer is never lost here.
    """

    from ouroboros.delivery_facts import evidence_notice_control

    candidate = getattr(tools._ctx, "_delivery_candidate", None)
    if isinstance(candidate, _loop().DeliveryCandidate):
        hold_control = (
            candidate.finalization_control
            if candidate.finalization_control in _loop()._DELIVERY_HOLD_CONTROLS
            else ""
        )
        with measured_sections():  # the post-batch read rides the next round's receipt, beside a waiting start's
            evidence_revision, evidence_fingerprint = timed("delivery_evidence", _loop()._delivery_evidence_state,
                                                            tools, limit_ctx, llm_trace)
            read, start = section_spans(), getattr(tools._ctx, "_round_prologue", None) or {}
        tools._ctx._round_prologue = {kind: {**start.get(kind, {}), **{  # one receipt: each section's ms summed by name
            name: ms + start.get(kind, {}).get(name, 0) for name, ms in read[kind].items()}}
            for kind in ("sections_ms", "sections_cpu_ms")}
        if candidate.stale(evidence_revision, evidence_fingerprint) and not candidate.owes_no_selection and (
            candidate.finalization_control != evidence_notice_control(evidence_revision, evidence_fingerprint)
        ):  # fresh prose binds new evidence; an unchanged shown notice permits explicit reselection
            _loop()._arm_delivery_control(
                tools,
                limit_ctx,
                llm_trace,
                control="effect_revision_required",
            )
        elif hold_control == _loop()._SKILL_ACTION_HOLD_CONTROL:
            _loop()._arm_delivery_control(
                tools,
                limit_ctx,
                llm_trace,
                control="skill_revision_required",
            )
    # Cross-model fallback can adopt a different route during this round.
    limit_ctx.active_model = active_model
    limit_ctx.active_use_local = active_use_local
    limit_ctx.active_effort = active_effort


def _ceiling_reached(deciding: Optional[float], ceiling_usd: Optional[float], authority: str) -> bool:
    """A producer allowance is spent once known spend REACHES it, like every ledger limit; an explicit profile keeps
    its authored edge (strictly over its point). Unknown spend reaches nothing."""
    return deciding is not None and ceiling_usd is not None and (
        deciding >= ceiling_usd if authority == task_pacing.COST_STOP_PRODUCER else deciding > ceiling_usd)


def authored_completion_budget_exhausted(ctx: Any, budget_remaining: float | None, ceiling: Any) -> bool:
    """Only actual money exhaustion owns a no-spend stop; prospective reserves do not. A reached global
    limit owns it only on a route whose next round needs paid admission (``_next_round_pays``, the round
    gate's own rule); the root cap binds every route."""
    global_remaining = _wrapup_global_remaining()
    if ((budget_remaining is not None and budget_remaining <= 0)
            or (global_remaining is not None and global_remaining <= 0)) and _next_round_pays(ctx):
        return True  # the paid question is asked only once the limit is known reached: a funded loop reads no tariff
    tree = _loop()._loop_tree_accounting(refresh=True, max_age_sec=0.0)
    # The same snapshot's limit is the cap the next call is admitted against — a mid-run
    # work-cap amendment raises it past the start-cached number. The authored early-stop
    # ceiling is not consulted here: only the hard cap owns a no-spend stop's verdict.
    live_cap = tree.get("root_limit_usd") if isinstance(tree, dict) else None
    cap = float(live_cap) if live_cap is not None else getattr(ceiling, "root_cap_usd", None)
    if cap is None:
        return False
    deciding, basis = task_pacing.resolve_deciding_spend(tree_cost_usd=(tree or {}).get("settled_usd"),
        task_cost_usd=ctx.accumulated_usage.get("cost"), root_cap_usd=cap)
    if deciding is not None and deciding >= cap:
        ctx.accumulated_usage["cost_stop_spend_basis"] = basis
        return True
    return False
