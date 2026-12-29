"""A server's refusal that states its window becomes the route's window before the round retries.

The refused round's plan was sized without that window (unknown, or a larger one). The refusal's typed fact
(``size_refusal``, structured fields first) is written as the route's refusal observation in the one window store
(``context_window.record_observation``; its order of sources is unchanged), and the plan is rebound on the same
route, which re-reads that store and narrows the shown view the way a start with that window would (Nano for an
80k window). The round's size recovery then retries that view first (``REBOUND_VIEW_STEP``), in the same turn.

The observation is scoped like every other on this route (``context_window.observation_scope``): an
OpenAI-compatible route's scope is its provider, address and model, so every role and helper that sends to
that address with that model reads it, and no other route does. Claudexor rebinds on its own receipts and the
built-in local model refuses before sending with its own counts; neither comes here. A refusal naming no number,
or a number without units (Alibaba's "Range of input length should be [1, N]"), teaches no window here: the
existing passes size those. A route that states no window at all has its long requests folded to the limit it is
prepared within (``within_preparation_limit``).
Route schema trials also price a destination's permitted tool list and ceiling notice before selecting its view.

It also owns what a window means for the form a running work stands in: whether a route holds a Low start of it
(``holds_low_start``: only a route that does not may run it in Nano, unless my human chose Nano), when such a work is back in
Low (``leave_nano``, ``low_unasked``), what is left of a round a size estimate stopped (``past_estimate``),
and how a window's mode is told (the card's checkpoint, my human's one line per Nano period).
"""
from __future__ import annotations

import logging
import math
import pathlib
from dataclasses import dataclass, replace
from functools import cache
from typing import Any

from ouroboros.tool_policy import adopt_route_omissions, route_omitted_names, route_omitted_purposes

log = logging.getLogger(__name__)


@dataclass
class RouteSchemas:
    """One possible send list and its own ceiling notice; no trial mutates the task slot."""

    schemas: list
    notice: list
    left_out: tuple[str, ...] | None = None  # None preserves the state of an unchanged/frozen view.
    purposes_shown: dict[str, str] | None = None

    def price(self):
        return self.schemas, self.notice

    def adopt(self, slot, resident, messages, *, by):
        """The seam is named where the list will go out as neither the resident one would nor the last one sent did."""
        from ouroboros.transcript_prefix import TOOLS_DIGEST_ATTR, rewrite_view, same_tools, tools_digest

        changed = tools_digest(self.schemas) != tools_digest(resident) and not same_tools(
            getattr(slot, TOOLS_DIGEST_ATTR, None), self.schemas)
        resident[:] = self.schemas
        if changed:
            rewrite_view(slot, getattr(slot, "task_id", ""), by, scope="tools")
        if self.left_out is not None:
            adopt_route_omissions(slot, self.left_out, purposes=self.purposes_shown)
        messages.extend(self.notice)


def fit_route_schemas(tools, messages, schemas, model, limit, *, loaded, history, refreshed_full=False, selectors=None):
    from ouroboros.tool_policy import (fit_tool_schemas_to_limit, omission_rows_in_view, route_tool_limit_notice,
                                       route_tool_omission_purposes, usable_selectors)

    fitted, left_out = fit_tool_schemas_to_limit(schemas, limit, keep=loaded, protect=history)
    earlier, omitted = route_omitted_names(tools._ctx), set(left_out)
    notice, pending = [], set()
    if earlier:
        offered = {s["function"]["name"] for s in schemas}
        if returned := (earlier & offered) - omitted:
            # Price this fact with its actual send list. A previous return isn't this transition.
            notice.append({"role": "user", "content": "[SYSTEM NOTICE]\nBack in this request after the route's "
                           "tool schema limit left them out: " + ", ".join(sorted(returned)) + "."})
        if not refreshed_full:
            # An unconsidered tool (e.g. outside Nano) isn't necessarily gone from the catalog.
            pending = earlier - offered
    # Compare with the last adopted cut. A fresh catalog can change the shown purpose under a retained name.
    shown = None
    if left_out:
        current = route_tool_omission_purposes(left_out, schemas)
        remembered = route_omitted_purposes(tools._ctx)
        if omitted - earlier or any(remembered.get(name) != purpose for name, purpose in current.items()):
            usable = usable_selectors(tools, fitted) if selectors is None else selectors & {
                row["function"]["name"] for row in fitted}
            text = route_tool_limit_notice(model, limit, len(schemas), left_out, selectors=usable, schemas=schemas,
                                           purposes=current, in_view=omission_rows_in_view(left_out, current, messages))
            notice.append({"role": "user", "content": text})
            shown = current
    return RouteSchemas(fitted, notice, (*left_out, *sorted(pending)), shown)


def fresh_route_tool_frames(tools, rows, schemas, route, *, priced=None):
    """Preview the fresh text loop's cap over its captured catalogue; never enumerate again per mode."""
    from ouroboros.continuation_tools import history_tool_names
    from ouroboros.provider_models import tool_schema_limit
    from ouroboros.tool_policy import select_tool_schemas, usable_selectors

    model = route["model"]
    limit = tool_schema_limit(model, use_local=bool(route.get("use_local") or route.get("provider") == "local"))
    if tools is None or limit is None or len(schemas or ()) <= limit:
        return None
    history, selectors = history_tool_names(rows), usable_selectors(tools)

    @cache
    def select(nano):
        offered = select_tool_schemas(schemas, context_mode="nano" if nano else "max").schemas
        fitted, notice = fit_route_schemas(tools, rows, offered, model, limit, loaded=(), history=history, selectors=selectors).price()
        if priced is not None:
            priced[nano] = (tuple(row["function"]["name"] for row in fitted), tuple(row["content"] for row in notice))
        return fitted, notice

    return lambda mode: select(mode == "nano")


def route_schema_trials(tools, messages, resident, mode, model, use_local, *, reselect=False):
    """Resolve each tried mode from current authority and the destination's schema cap, once per selection.

    A full return rebuilds what Nano did not carry. Between full views, a route change fits the resident list
    and can restore known ceiling omissions, not replace a selected list with the entire registry.
    It rechecks an overflowing selection even after a roomy route cleared the last omissions.
    A same-route memory pass keeps its shown list except when trying Nano. An absent envelope stays absent.
    """
    if not resident:
        return None
    from ouroboros.continuation_tools import history_tool_names
    from ouroboros.provider_models import tool_schema_limit
    from ouroboros.tool_policy import initial_tool_schemas, nano_standing

    slot = tools._ctx
    history = history_tool_names(messages)
    loaded = set(getattr(slot, "_actor_loaded_tool_names", ()) or ())
    earlier, limit = route_omitted_names(slot), tool_schema_limit(model, use_local=use_local)
    resident_names = {s["function"]["name"] for s in resident}

    @cache
    def selected(nano):
        schemas = resident
        overflowing = limit is not None and len(resident) > limit
        missing_history = bool(history - resident_names)
        rebuild = (callable(getattr(tools, "schemas", None))
                   and ((reselect and (mode == "nano" or earlier or overflowing or missing_history))
                        or (nano and mode != "nano")))
        if rebuild:
            from ouroboros.tool_capabilities import MCP_GATEWAY_TOOL_NAME, TOOL_GATEWAY_NAME

            names = history | loaded | (resident_names if mode == "nano" else set())
            if not nano:
                names |= resident_names | earlier  # includes the permitted on-demand schemas already resident
            schemas = initial_tool_schemas(tools, context_mode="nano" if nano else "max",
                                           schema_names=sorted(names), standing=nano_standing(slot))
            if not nano and mode != "nano":
                migrating_legacy = MCP_GATEWAY_TOOL_NAME in resident_names and TOOL_GATEWAY_NAME not in resident_names
                keep_names = names | ({TOOL_GATEWAY_NAME} if migrating_legacy else set())
                schemas = [schema for schema in schemas if schema["function"]["name"] in keep_names]
            # Preserve exact historical wire rows (e.g. alias-hidden legacy ``call_mcp_tool``) still present
            # in ``resident`` so custom Chat replay never fails on failover.
            rebuilt_names = {s["function"]["name"] for s in schemas}
            for row in resident:
                rname = row["function"]["name"]
                if rname in history and rname not in rebuilt_names:
                    schemas.append(row)
                    rebuilt_names.add(rname)
        return fit_route_schemas(tools, messages, schemas, model, limit, loaded=loaded, history=history,
                                 refreshed_full=rebuild and not nano)

    return lambda target: selected(target == "nano")


def _work_room(record, total) -> int:
    """The room for the work beside a Low start in this window: the one eighth the passes of a wall give back."""
    from ouroboros.context_budget import RECLAIM_LOW_WATER_DIVISOR

    return math.ceil(min(record and record.boundary or total, total) / RECLAIM_LOW_WATER_DIVISOR)


def holds_low_start(plan, record, window_tokens, *, ratio, output_reserve, reasoning_effort="", rows=None, **tools) -> bool:
    """Whether this route's window holds a Low START of this work: its core, its assignment, Low's tools and my memory at the
    shortest forms it lawfully has, beside the whole reply reserve and one eighth of the window for the work (its required
    handbook too). One question for every focus and both ways: a running view goes to Nano only on a no, and a yes takes a
    work out of it. A route is asked once and a yes stands while it acts, so an estimate that moves by a hair at the edge
    turns no work back and forth. The fit itself answers, on the start's own rows and never on the transcript, so the answer
    is the same however long the work grew. ``rows``: the same question of this transcript, for a work only its length took
    to Nano. ``record``: the window's stated limits, else ``window_tokens`` is the frame."""
    from ouroboros.context_measurement import MinimumViewUnfit

    total = record.total_equivalent if record is not None else window_tokens
    start = replace(plan, low_projection=replace(plan.low_projection, continuation_messages_json=None))
    try:
        return start.reproject_for_route(
            window_tokens=total - _work_room(record, total) - math.ceil(plan.core.required_book_tokens() * ratio),
            known_window=True, ratio=ratio, output_reserve=output_reserve, start_mode="low", reasoning_effort=reasoning_effort,
            current_messages=rows, anew=True, **tools).initial_mode == "low"
    except MinimumViewUnfit:  # not even a Nano start
        return False


def _low_room(plan, record, ratio, rows=None) -> int:
    """Estimator tokens this window leaves a Low start beside the reply and its work (an unread one: 0), less ``rows``, a transcript there."""
    from ouroboros.context_measurement import estimate_context_prompt_tokens

    total = record.total_equivalent
    room = 0 if record.usable is None else total - plan.output_reserve_tokens - _work_room(record, total)
    return math.floor(room / max(ratio, 0.01)) - (estimate_context_prompt_tokens(list(rows[1:]), []) if rows else 0)


def in_nano(plan, record, ratio, rows=None):
    """``plan`` standing in a Nano nobody chose, with why and the room its route had for Low then: no Low start of this work
    goes in, or (``rows``) one does and only this transcript is too long for it."""
    return replace(plan, low_start=rows is not None, low_room=_low_room(plan, record, ratio, rows))


def asked_low(plan, asked, mode, record, ratio) -> dict:
    """What a fit leaves on its plan of the question it put to this route (``asked``, at most once): a yes, which stands while
    the route acts, or the no that took the running view to Nano, with the room Low had then. A no Low outlived decides
    nothing: its next wall asks anew, at the density the answers have proved by then."""
    if asked is None or not asked.cache_info().currsize or not asked() and mode != "nano":
        return {}
    return {"low_start": True} if asked() else {"low_start": False, "low_room": _low_room(plan, record, ratio) if record is not None else None}


def started_in_nano(record, reserve, ratio) -> dict:
    """A start the window took to Nano: Low did not go in there even without its room for work (``context_fit``)."""
    return {"low_start": False, "low_room": math.floor((record.total_equivalent - reserve) / max(ratio, 0.01))}


def only_long(shown, plan) -> bool:
    """``shown``, the plan of the view a work goes on from, stands in Nano for its length alone, on this very route."""
    return bool(shown.low_room is not None and shown.low_start and shown.route_fp == plan.route_fp)


def low_unasked(plan, usage, rows, read=lambda: False) -> bool:
    """Whether a Nano is to be asked about again: my human did not choose it, and nobody asked this route yet whether it holds
    a Low start of this work (a restart, an update), or it has more room for one than when it said no: its window is wider, its
    answers proved my text lighter than the estimate was, or the transcript that alone was in the way is shorter. A window
    nobody could read decides nothing until ``read`` says that it is known now."""
    from ouroboros.context_anchor import main_input_anchor
    from ouroboros.context_window import resolve_window

    if getattr(plan, "core", None) is None or plan.preferred_mode == "nano":
        return False
    anchor, _accepted = main_input_anchor(usage, plan)
    record = resolve_window(plan, plan.output_reserve_tokens, bound=plan.window_witness_bound)
    ratio = (1.0 if plan.window_basis == "estimator" else anchor.density if anchor is not None
             else plan.projection("nano").calibration_ratio)
    return read() if record.usable is None else (
        plan.low_room is None or _low_room(plan, record, ratio, rows if plan.low_start else None) > plan.low_room)


NANO_STEP_KEY = "_nano_step"  # the route whose last step this round took: in Nano, by decision


def step_route(plan) -> str:
    """The name of a route there: its model on this very account, for one model may have another window on each."""
    return str(getattr(plan, "route_fp", "") or getattr(plan, "model", ""))


def in_walk(ctx) -> bool:
    """Whether this call is one of the walk over the other models, or of the card after it. It has no round of its own to go again:
    the transcript's length decides its form as it is prepared, and the work's next request there is the first to ask for Low."""
    return getattr(ctx, "defer_resource_wait", None) is not None


def nano_follows(ctx, plan, mode) -> bool:
    """Whether the round's own request above Nano still has its last step ahead: the same request in Nano."""
    return (not in_walk(ctx) and "nano" not in (mode, getattr(plan, "preferred_mode", "nano"))
            and step_route(plan) != ctx.accumulated_usage.get(NANO_STEP_KEY))


def nano_room(record) -> int | None:
    """What this window admits beside Nano's reply (``WindowRecord.admitted``): more than in Low only where its total is known to
    hold the reply too. A total nobody proved charges Low no larger one, and an input limit none."""
    from ouroboros.context_budget import NANO_MIN_HEADROOM_TOKENS

    return replace(record, reserve=min(record.reserve, record.floor or NANO_MIN_HEADROOM_TOKENS)).admitted


def read_room(ctx, fit) -> int | None:
    """The input a read I chose must fit in alone to stay whole (None: an unknown window): beside the reply of the smallest form
    that may still follow, for a read Low cannot hold may stand whole in Nano."""
    measured, record = fit.measurement, getattr(fit.measurement, "window_record", None)
    if record is not None and nano_follows(ctx, ctx.context_fit_plan, ctx.active_context_mode):
        return nano_room(record)
    return None if measured.capacity_total_tokens is None else measured.capacity_total_tokens - measured.response_reserve_tokens


def stopped_by_size(ctx, plan, mode) -> bool:
    """Whether its size alone stopped the round's own request above Nano, so that its last step comes next: nothing is left
    unknown, and more is measured to be too much than a handbook this task requires, which is its owner's to resolve."""
    from ouroboros.transport_custody import RESTORED_UNKNOWN_ROUND_KEY

    usage = ctx.accumulated_usage
    excess, book = usage.get("_context_capacity_deficit_tokens") or 0, usage.get("_context_required_book_tokens") or 0
    return (usage.get("_last_llm_error_kind") == "context_overflow" and nano_follows(ctx, plan, mode)
            and not (usage.get("_pending_transport_outcome") or usage.get(RESTORED_UNKNOWN_ROUND_KEY))
            and (not book or excess > book))


def sent_as(ctx, tools, plan, *, prepared: bool = False) -> dict:
    """The role and the account a request of ``ctx`` goes out with, the one my human chose on a card included."""
    from ouroboros.compatible_profiles import resolve_carried_wrapup_account
    from ouroboros.model_slots import prepared_model_binding, task_model_binding
    from ouroboros.model_wait import current_model_wait

    waiter = current_model_wait()
    overrides = waiter.overrides if waiter else None
    bind = prepared_model_binding if prepared else task_model_binding
    role, account = bind({"model_role": getattr(ctx, "model_role", ""), "task_metadata": getattr(tools._ctx, "task_metadata", {})},
        context_fit_plan=plan, overrides=overrides, send_route=(ctx.active_model, ctx.active_use_local))
    if prepared:
        account = resolve_carried_wrapup_account(
            getattr(tools, "_ctx", None), role, (ctx.active_model, bool(ctx.active_use_local)), account, overrides)
    return {"model_role": role, "credential_profile_id": account}


def bind_send(ctx, plan) -> tuple[str, str | None] | None:
    """Strict send binding for ``_dispatch_round_model``. Records a pre-dispatch pin refusal as an unsent failure
    instead of letting ``ConnectionUnavailable`` escape the round as an unhandled exception."""
    from ouroboros.compatible_profiles import (
        _same_route_dest, carried_excluded_pin, carried_ignored_slot, carry_excluded_pin,
        exclusion_stands, merge_exclusions, pin_is_excluded, settings_pin, unsettled_provisional_pin,
    )
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_route_options import followed_route_moved, verified_retry_pin_stands
    from ouroboros.model_slots import route_binding, task_model_role
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, live_route_scope
    from ouroboros.supervisor_route import supervisor_binding

    task = {"model_role": getattr(ctx, "model_role", ""), "task_metadata": getattr(ctx.tools._ctx, "task_metadata", {})}
    overrides = getattr(current_model_wait(), "overrides", None) or {}
    checked, carried = getattr(ctx, "checked_account", None), None
    route = (ctx.active_model, bool(ctx.active_use_local))
    with live_route_scope():
        try:
            role = task_model_role(task, context_fit_plan=plan)
            overridden = role in overrides
            checked_prov = bool(getattr(checked, "unsettled_provisional", False))
            if not overridden:
                carried = carried_excluded_pin(ctx.tools._ctx, role, route)
                if (getattr(ctx, "transport_continuation", None) is None and checked is not None
                        and not checked_prov and not pin_is_excluded(role, route, checked)
                        and (verified_retry_pin_stands(checked, role)
                             or (getattr(checked, "settings_binding", None) is not None and exclusion_stands(checked, role)))):
                    return role, checked
                if (checked is None or checked_prov) and carried is not None and not pin_is_excluded(role, route, carried) and exclusion_stands(carried, role):
                    ctx.checked_account = carried
                    return role, carried
                if (prov := unsettled_provisional_pin(ctx.tools._ctx, role, route)) is not None:
                    ctx.checked_account = prov
                    return role, prov
                if checked_prov:
                    checked = ctx.checked_account = None
            active_ignored = merge_exclusions(
                getattr(checked, "ignored_slot", ()),
                () if overridden else merge_exclusions(getattr(carried, "ignored_slot", ()), carried_ignored_slot(ctx.tools._ctx, role)))
            bound = sent_as(ctx, ctx.tools, plan)
            role, account = bound["model_role"], bound["credential_profile_id"]
            cognitive, sup_role = supervisor_binding(task)
            inherited = bool(account is not None and not overridden and role == sup_role
                             and (cognitive or {}).get("follows_role"))
            if ((account is None or inherited) and getattr(ctx, "transport_continuation", None) is None
                    and getattr(checked, "verified_retry", False)):
                ctx.checked_account = None
                if role.startswith("fallback:") or followed_route_moved(ctx.tools._ctx, getattr(ctx, "llm", None), ignored_slot=active_ignored):
                    carry_excluded_pin(ctx.tools._ctx, role, route, checked)
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                if getattr(checked, "settings_binding", None) is None:
                    return role, str(checked)
                pin = account if inherited else route_binding(ctx.active_model, ctx.active_use_local, role)[2]
                if pin != str(checked) or pin_is_excluded(role, route, pin, active_ignored):
                    if not pin_is_excluded(role, route, checked, active_ignored):
                        carry_excluded_pin(ctx.tools._ctx, role, route, checked)
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                return role, settings_pin(pin, (ctx.active_model, bool(ctx.active_use_local), pin),
                                          restore_none=bool(getattr(checked, "restore_none", False)),
                                          ignored_slot=active_ignored)
            if inherited and checked is not None and str(account) != str(checked):
                ctx.checked_account = None
                carry_excluded_pin(ctx.tools._ctx, role, route, checked)
                if (episode := getattr(ctx, "transport_continuation", None)) is not None:
                    episode.continuation_granted = False
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            if followed_route_moved(ctx.tools._ctx, getattr(ctx, "llm", None), ignored_slot=active_ignored):
                episode = getattr(ctx, "transport_continuation", None)
                if episode is not None and getattr(episode, "probe_binding", None):
                    episode.continuation_granted = False
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                if ((account is None and getattr(checked or carried, "settings_binding", None) is not None)
                        or (inherited and (checked is not None or carried is not None))):
                    carry_excluded_pin(ctx.tools._ctx, role, route, checked or carried)
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                if account is None:
                    route_binding(ctx.active_model, ctx.active_use_local, role)
            if (account is None or inherited) and active_ignored:
                keep_checked = (checked is not None and not inherited and not pin_is_excluded(role, route, checked, active_ignored)
                                and getattr(checked, "settings_binding", None) is not None
                                and _same_route_dest(checked.settings_binding, route))
                pin = str(checked) if keep_checked else (account if inherited else route_binding(ctx.active_model, ctx.active_use_local, role)[2])
                if pin_is_excluded(role, route, pin, active_ignored):
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                src = checked if getattr(checked, "ignored_slot", ()) else carried
                wrapped = settings_pin(pin, (ctx.active_model, bool(ctx.active_use_local), pin),
                                       restore_none=True if src is None else bool(getattr(src, "restore_none", False)),
                                       ignored_slot=active_ignored)
                ctx.checked_account = wrapped
                carry_excluded_pin(ctx.tools._ctx, role, route, wrapped)
                return role, wrapped
            return role, account
        except ConnectionUnavailable as error:
            from ouroboros.loop_llm_call import _LlmErrorContext, _init_call_round_usage, _record_llm_call_error
            from ouroboros.model_wait import ModelWaitInterrupted
            from ouroboros.observability import new_call_id
            from ouroboros.primary_route_observation import record_round_route_result
            from ouroboros.subagent_bootstrap import is_configured_api_child

            role = task_model_role({"model_role": getattr(ctx, "model_role", ""),
                                    "task_metadata": getattr(ctx.tools._ctx, "task_metadata", {})}, context_fit_plan=plan)
            episode = getattr(ctx, "transport_continuation", None)
            if episode is not None and getattr(episode, "probe_binding", None):
                episode.continuation_granted = False
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role, cause=error) from error
            active_ignored = getattr(checked, "ignored_slot", ()) or getattr(carried, "ignored_slot", ())
            if followed_route_moved(ctx.tools._ctx, getattr(ctx, "llm", None), ignored_slot=active_ignored):
                carry_excluded_pin(ctx.tools._ctx, role, route, checked or carried)
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role, cause=error) from error
            round_entry = getattr(ctx, "defer_resource_wait", None) is None
            if round_entry:
                ctx.accumulated_usage.pop("resource_refusal", None)
            ctx.tools._ctx._deferred_resource_refusal = None
            ctx.tools._ctx._usable_main_capture = None
            execution_id, round_id = _init_call_round_usage(ctx.accumulated_usage, ctx.round_idx)
            _record_llm_call_error(error, _LlmErrorContext(
                task_id=ctx.task_id, task_type=ctx.task_type, execution_id=execution_id,
                round_id=round_id, llm_call_id=new_call_id("llm"), round_idx=ctx.round_idx,
                attempt=0, model=ctx.active_model, use_local=bool(ctx.active_use_local),
                request_ref={}, drive_logs=ctx.drive_logs, event_queue=ctx.event_queue,
                accumulated_usage=ctx.accumulated_usage,
                task_attempt=ctx.accumulated_usage.get("_task_attempt"),
                configured_api_child=is_configured_api_child(ctx.tools._ctx),
                model_role=role, round_entry=round_entry,
            ))
            record_round_route_result(ctx, role, accepted=False)
            return None


def last_step(limit_ctx, tools) -> bool:
    """A round its own size stopped above Nano goes again before any other model is asked (``limit_ctx.step_ahead``), as any
    request of it: in a fresh Low view that leaves my human's rows whole, else in Nano, by decision and not by an estimate
    (owner, 23.12.2026: no work ends or waits because Nano was passed over)."""
    from ouroboros import loop
    from ouroboros.context_anchor import CONTEXT_REFUSAL_ROUND_KEY
    from ouroboros.context_renewal import renew_after_refusal

    usage, slot, plan = limit_ctx.accumulated_usage, tools._ctx, tools._ctx.context_fit_plan
    if not getattr(limit_ctx, "step_ahead", False):
        return False
    if not renew_after_refusal(limit_ctx, tools, before_nano=True):
        usage[NANO_STEP_KEY] = step_route(plan)
        loop._rebind_context_fit_plan(plan, tools, limit_ctx.messages, model=limit_ctx.active_model, start_mode=slot.active_context_mode,
                                      use_local=limit_ctx.active_use_local, tool_schemas=limit_ctx.tool_schemas,
                                      **sent_as(limit_ctx, tools, plan, prepared=True))
        usage.pop(CONTEXT_REFUSAL_ROUND_KEY, None)  # only the new request's own refusal counts from here on
    slot._context_overflow_retries, slot._context_overflow_changed = set(), set()  # a pass belongs to the view it walked
    return True


def leave_nano(ctx) -> None:
    """The way out of a Nano my human did not choose, asked on the very request about to go, after this round's fold, on the
    route the work already acts on (another route's rebind asks it by itself), but never of a round's last step."""
    from ouroboros import loop
    from ouroboros.capability_evidence import is_known
    from ouroboros.loop_model_call import _route_now

    if ctx.active_context_mode != "nano" or in_walk(ctx) or step_route(plan := ctx.context_fit_plan) == ctx.accumulated_usage.get(NANO_STEP_KEY):
        return
    route = dict(model=ctx.active_model, use_local=ctx.active_use_local, **sent_as(ctx, ctx.tools, plan, prepared=True))
    if low_unasked(plan, ctx.accumulated_usage, ctx.messages, lambda: is_known(_route_now(plan, ctx.tools, **route)[1], require_fresh=True)):
        ctx.context_fit_plan, ctx.active_context_mode = loop._rebind_context_fit_plan(
            plan, ctx.tools, ctx.messages, start_mode="nano", tool_schemas=ctx.tool_schemas, **route)


ASKED, HEARD = ("past_estimate",), ("provider_refusal",)


def past_estimate(ctx, failed, fit, opened, *rounds) -> tuple:
    """The last step of a round whose passes are spent while reads I chose still stand, which this host's size estimate never
    cuts (BIBLE P1; owner 2A): the provider's own word. Where the estimate refused last, the request as it is, sent once
    (``ASKED``). An answer says the number was wrong; a refusal, that one's or one the passes met after the refusal they
    ``opened`` on (``HEARD``: nothing to ask), is the fact 2A asks for, of a request that carried all this round changed:
    ``rounds`` (its passes walked, its changes) forget it, and the steps of those reads open (``READ_PASSES``), once for each
    such refusal. Every retry is strictly smaller by a reading at least, so this ends with the last of them. After a
    refusal of Claude Code's a size its limit surely leaves out (``over_refused_limit``) is heard too. A single
    server nobody saw refuse a size is not asked (``openai-compatible`` without a native load): one that cuts its
    history in silence would answer a request it never read whole; nor is one asked to take a handbook this task
    requires where that alone is too much, which is its owner's to resolve (1.11.2026). An exact local count is that
    server's own refusal, which the ask does not pass (``loop_model_call._presend_context_fit``)."""
    from ouroboros.context_anchor import refused_limit
    from ouroboros.context_budget import REFUSED_RETRY_ROOM_TOKENS
    from ouroboros.context_compaction import context_units
    from ouroboros.context_source_view import chosen_read_units

    plan, measurement, forecast = ctx.context_fit_plan, fit.measurement, getattr(failed, "predicted_free_tokens", None) is not None
    limit = refused_limit(ctx, measurement.window_record) if forecast else 0
    heard = not forecast or 0 < limit < failed.estimated_input_tokens - REFUSED_RETRY_ROOM_TOKENS
    record = getattr(plan, "window_record", None)
    silent = (getattr(plan, "provider", "") == "openai-compatible" and getattr(record, "load", None) is None
              and getattr(getattr(record, "limiting", None), "source", "") != "refusal")
    if (failed is opened if heard else silent or ctx.past_estimate == measurement.route_fp) or (
            forecast and 0 < (measurement.capacity_deficit_tokens or 0) <= measurement.required_book_tokens) or not chosen_read_units(
            ctx.messages, context_units(ctx.messages, scope="tool"), density=measurement.measurement_density, usable_input=read_room(ctx, fit)):
        return ()
    for kept in rounds:
        kept.difference_update({key for key in kept if measurement.round_id in (key, key[0])})
    if heard:
        return HEARD
    ctx.past_estimate = measurement.route_fp
    return ASKED


def _chat_refusal(ctx, candidate, refusal=None):
    """Remember each route until a usable answer. A renewal can enter a new round before it gets one."""
    from ouroboros.context_anchor import sent_reply_tokens

    physical = getattr(candidate, "physical_context", None)
    if (not getattr(physical, "fit_scope", "") or candidate.candidate_measurement_kind != "canonical_json_v1"
            or not candidate.candidate_context_size_bytes or not candidate.prompt_tokens_bounded_estimate
            or candidate.prompt_tokens_exact is not None):
        return None
    generation = physical.round_id.partition(":round:")[0], ctx.accumulated_usage.get("rounds", 0)
    terms = (physical.route_fp, physical.fit_scope, candidate.submitted_processing_mode,
             physical.measurement_basis, physical.measurement_density)
    previous, routes = getattr(ctx.tools._ctx, "_refused_chat_inputs", (None, {}))
    if previous != generation:
        routes = {}
    if refusal and (size := refusal.overflow_input(sent_reply_tokens(candidate))):
        routes[terms] = (refusal.token_window, refusal.store_kind != "input", size, physical.window_boundary_tokens,
                         candidate.prompt_tokens_bounded_estimate, candidate.candidate_context_size_bytes)
        ctx.tools._ctx._refused_chat_inputs = generation, routes
    return routes.get(terms)


def forced_refresh_predicate(usage, candidate):
    """Carry only this final call's measured refusal to its refresh, even without a Main fit plan."""
    from ouroboros.llm_substitution import UnrelievedOverflow
    from ouroboros.size_refusal import for_usage

    call = usage.get("_last_llm_failure") or {}
    if (usage.get("_last_llm_error_kind") != "context_overflow" or getattr(candidate, "provider", "") != "openrouter"
            or not candidate.attempt_id or call.get("physical_attempt_id") != candidate.attempt_id):
        return None
    refusal = for_usage(usage)
    measured = refusal.overflow_input(candidate.max_completion_tokens)
    if not measured or not refusal.token_window:
        return None
    prior = (refusal.token_window, refusal.store_kind != "input", measured,
             getattr(candidate.physical_context, "window_boundary_tokens", None),
             candidate.prompt_tokens_bounded_estimate, candidate.candidate_context_size_bytes)

    def admit(request):
        if _still_too_large(request, prior):
            raise UnrelievedOverflow("The refreshed request still exceeds the provider's context window.")
        return True

    return admit


def _still_too_large(request, prior):
    """Compare the sealed input including notices, and the room beside the actual reply cap."""
    limit, total, measured, boundary, raw, size_bytes = prior
    if (request.candidate_context_size_bytes and size_bytes and request.candidate_context_size_bytes < size_bytes
            or request.prompt_tokens_bounded_estimate and request.prompt_tokens_bounded_estimate < raw):
        return None
    size = -(-measured * (request.prompt_tokens_bounded_estimate or raw) // raw) if raw else measured
    reply = request.max_completion_tokens
    available = limit - (reply if total else 0)
    if size <= available:
        return None
    physical = request.physical_context
    window = getattr(physical, "window_boundary_tokens", None) or 0
    if window > max(boundary or 0, limit):
        # A new total must hold this send's reply too. An input limit applies to the prompt alone.
        record = getattr(physical, "window_record", None)
        room = replace(record, reserve=reply).usable if record else window - reply
        if room is not None and size <= room:
            return None
    return size, max(raw - 1, available * raw // measured)


def over_refused_limit(ctx, request):
    """A forecast based on a provider's refusal, or None where the request goes out.

    A fresh view can shed rows yet grow on the wire once it carries the notices about them. Compare the final
    input including tools on both measures. Only where neither fell on the same terms does the refused count
    still apply. Claude Code's numberless refusal allows one round's room above its limit (``refused_limit``):
    the few requests it answered above that number were estimated within that room of it."""
    from ouroboros.context_anchor import refused_limit
    from ouroboros.context_budget import REFUSED_RETRY_ROOM_TOKENS
    from ouroboros.context_measurement import reclaim_low_water_margin
    from ouroboros.llm_attempt import main_context_response_reserve, refused_candidate_facts

    physical = getattr(request, "physical_context", None)
    planned = physical is not None and physical.route_fp == getattr(getattr(ctx, "context_fit_plan", None), "route_fp", None)
    if not planned:
        return None
    retry = {}
    if prior := _chat_refusal(ctx, request):
        limit, total = prior[:2]
        if not (excess := _still_too_large(request, prior)):
            return None
        # A renewal previews raw tokens. It can shrink the original input or fit beside this shorter reply.
        size, retry["retry_input_limit"] = excess
    else:
        limit, total = refused_limit(ctx, physical.window_record), False
        size = math.ceil(request.prompt_tokens_bounded_estimate * (physical.measurement_density or 1.0)) if limit else 0
        if not limit or size <= limit + REFUSED_RETRY_ROOM_TOKENS:
            return None
    reserve = main_context_response_reserve(request)
    room = limit - reserve if total else limit
    return refused_candidate_facts(
        request, capacity_total_tokens=room + reserve, response_reserve_tokens=reserve, free_tokens=room - size,
        cause="known_window_prediction", estimated_input_tokens=size, predicted_free_tokens=room - size,
        predicted_slack_tokens=reclaim_low_water_margin(None, limit), **retry)


def uncounted_after_refusal(ctx, request) -> bool:
    """No count supports this host's estimate of ``request`` (``cold_estimate``), and Claude Code refused its model in this
    round. Then the estimate holds nothing back, stated window or not: it can be half as much again as the refusal counted,
    each retry is smaller than the one before, and the provider's word costs one refusal at most."""
    from ouroboros.context_anchor import refused_limit

    physical = getattr(request, "physical_context", None)
    return ctx is not None and getattr(physical, "measurement_basis", "") == "cold_estimate" and refused_limit(ctx) > 0


def take_failed_route(error, usage, model) -> None:
    """The route and the limits a failed operation states, both of that one attempt: an earlier answer's limits are not its
    own. Its route may name no model: then it is the one it asked. One without a route leaves the last known one, which a
    return to the primary compares, and no limits."""
    if isinstance(route := getattr(error, "route", None), dict):
        usage["_model_route"] = {**route, "model": route.get("model") or str(model).partition("=")[2]}
    usage["_model_limits"] = ((getattr(error, "usage", None) or {}).get("claudexor") or {}).get("model_limits")


def unbound_route(slot, usage, plan):
    """The route an answer or an error names, where ``plan`` still has to be bound to it; else None. Claude Code names the
    plan's own route in other words (the model's full name, no account), so the two never compare equal: a plan once bound
    to an answer (``note_bound_route``) is bound again only when one states another route or other limits. One that states
    no limits says nothing new of them."""
    observed = usage.get("_model_route")
    if plan is None or not isinstance(observed, dict) or observed == getattr(plan, "model_route", {}):
        return None
    bound, stated = getattr(slot, "_answer_binding", None), _answer_binding(usage, plan)
    if bound and not usage.get("_model_limits"):
        stated = (stated[0], bound[1], *stated[2:])
    return None if bound == stated else observed


def note_bound_route(slot, usage, plan) -> None:
    """``plan`` was bound to that answer. Where the engine's catalogue could not be read for it (a failure, or an older
    window kept past one), nothing is remembered and the next answer binds again."""
    from ouroboros.capability_evidence import STATUS_FAILED

    unread = plan.status == STATUS_FAILED or plan.stale and plan.window_tokens
    slot._answer_binding = None if unread else _answer_binding(usage, plan)


def _answer_binding(usage, plan) -> tuple:
    limits = {**(usage.get("_model_limits") or {}), "firstInputTokens": None}  # that one is each input's own
    return dict(usage["_model_route"]), limits, getattr(plan, "model_route", None), getattr(plan, "route_fp", "")  # on its engine


def overfills(ctx, plan, mode) -> bool:
    """Whether the view a wrap-up is bound to overfills its known window above Nano: no pass shortens a forced send."""
    from ouroboros.context_measurement import measure_main_context_view

    return "nano" not in (mode, plan.preferred_mode) and bool(measure_main_context_view(
        plan, ctx.messages, ctx.tool_schemas or [], mode or "max", ctx.active_effort, "", getattr(ctx, "accumulated_usage", None)).get(
            "predicted_capacity_miss"))


def nano_notice(plan, task_id):
    """English and notice of a work a window keeps in Nano though my human chose another mode (owner, 23.12.2026)."""
    from ouroboros.host_notice import context_mode_term, phrase

    limit = getattr(plan.window_record, "boundary", None) or plan.window_tokens
    why = ("how large that window is could not be read yet" if not limit else "by the counts so far the work itself is too long for that"
           if plan.low_start else "by the counts so far what it starts with, your message included, leaves no room for the work there")
    template = ("Task {task_id} runs in {nano}, the reduced form, until the window of {model}" + (" ({window} tokens)" if limit else "")
                + " or a wider one holds it in {low}: " + why + ". Your setting stays {chosen}.")
    terms = {"nano": context_mode_term("nano"), "low": context_mode_term("low"), "chosen": context_mode_term(plan.preferred_mode)}
    return phrase("window_nano", template, terms=terms, task_id=task_id, model=plan.model, **({"window": f"{limit:,}"} if limit else {}),
                  **{slot: term["text"] for slot, term in terms.items()})


def note_nano(ctx) -> None:
    """After an answered request: my human's one line while a window keeps works of a chat in a Nano they did not choose. It
    goes where the work lives now, their Main, its Project's room or their own bound chat, else (another person's, a hidden room)
    to their primary chat. The shared file alone opens a period, with the first such answer on a model, and closes it, with any
    answer above Nano there; no Low period (``context_view_facts.low_start_episode``) closes it. A work told of its stretch once,
    by its line or an open period, is not told again; a line nobody queued is tried after the next answer. Never raises."""
    from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES
    from ouroboros.context_view_facts import LOW_START_EPISODE
    from ouroboros.preflight_receipts import canonical_data_root
    from ouroboros.utils import read_json_dict, update_json_locked, utc_now_iso

    plan, slot, nano = ctx.context_fit_plan, ctx.tools._ctx, ctx.active_context_mode == "nano"
    try:
        facts = plan.projection(ctx.active_context_mode).memory_facts or {} if getattr(plan, "core", None) is not None else {}
        slot._nano_told = getattr(slot, "_nano_told", "") if nano else ""
        if (not facts or plan.preferred_mode == "nano" or facts.get("role") in DELEGATED_FOCUS_ROLES or nano and (in_walk(ctx) or slot._nano_told == plan.model)
                or (root := canonical_data_root(slot)) is None):
            return
        path, model = pathlib.Path(root) / "state" / LOW_START_EPISODE, f"nano:{plan.model}:"
        if not nano and not any(name.startswith(model) for name in read_json_dict(path) or ()):
            return
        from ouroboros.dialogue_evidence import own_room_chat
        from ouroboros.projects_registry import project_of_room
        from ouroboros.tools.control_mind import _owner_main_chat
        from supervisor.schedule_notes import owner_chat_id
        from supervisor.terminal_delivery import ENQUEUE_UNAVAILABLE, enqueue_terminal_delivery_outcome

        chat = own_room_chat(slot, root)
        chat = chat if chat and (_owner_main_chat(root, chat) or project_of_room(root, chat)) else owner_chat_id(root)
        key = f"{model}{chat}"

        def periods(bits):  # None leaves the file as it is
            bits = {} if "since" in bits else bits  # the single episode written before periods: none open
            if not nano:
                return {name: bit for name, bit in bits.items() if name != key} if key in bits else None
            text, meta = nano_notice(plan, ctx.task_id)
            if key not in bits and enqueue_terminal_delivery_outcome(root, {
                    "type": "send_message", "chat_id": chat, "task_id": "", "text": text, "role": "system",
                    "system_type": "low_start_notice", "progress_meta": meta,
                    "delivery_id": f"nano:{plan.model}:{ctx.task_id}:{getattr(slot, 'task_attempt', None) or 1}:{ctx.round_idx}"},
                    event_queue=ctx.event_queue) == ENQUEUE_UNAVAILABLE:
                return None
            slot._nano_told = plan.model
            return None if key in bits else {**bits, key: {"since": utc_now_iso(), "task": ctx.task_id, "chat": chat}}
        update_json_locked(path, periods)
    except Exception:
        log.warning("The Nano line of task %s was not queued", getattr(ctx, "task_id", ""), exc_info=True)


def emit_physical_mode(event_queue: Any, task_id: str, drive_logs: Any, plan: Any, mode: str) -> None:
    """The known window lowered this plan's starting mode (no shorter view fit): one owner-visible checkpoint, with
    the recorded reason the Context capsule reads (``cause``: ``context_measurement.mode_cause``, never recomputed).

    The sent projection's own fact says so (``mode_switch``); a lower mode a task kept from before
    (task-local Low after an overflow, an earlier route's choice) is not this window's doing.
    """
    from ouroboros import loop
    from ouroboros.context_measurement import mode_cause
    from ouroboros.physical_attempt_context import shown_fields

    projection = plan.projection(mode) if hasattr(plan, "projection") else None
    switch = ((getattr(projection, "memory_facts", None) or {}).get("floor") or {}).get("mode_switch")
    if not switch or mode != str(getattr(plan, "initial_mode", "") or ""):
        return
    loop._emit_checkpoint_event(event_queue, task_id, drive_logs, {
        "checkpoint_kind": "context_fit_physical_mode",
        "route_fp": str(getattr(plan, "route_fp", "") or ""),
        "preferred_mode": str(switch.get("from") or ""),
        **shown_fields(mode),
        "cause": mode_cause(plan, mode),
        "window_tokens": int(getattr(plan, "window_tokens", 0) or 0),
        "owner_visible": True,
    })


def fit_route_tool_ceiling(ctx):
    """An ordinary round may receive an enlarged resident catalog from the preceding tool batch."""
    from ouroboros.provider_models import tool_schema_limit

    schemas, limit = ctx.tool_schemas, tool_schema_limit(ctx.active_model, use_local=ctx.active_use_local)
    if schemas is None:
        return False
    if limit is None or len(schemas) <= limit:
        # An authored Nano view can put a formerly displaced name back without overflowing.
        omitted = route_omitted_names(ctx.tools._ctx)
        if not omitted or not any(row["function"]["name"] in omitted for row in schemas):
            return False
    trial = route_schema_trials(ctx.tools, ctx.messages, schemas, ctx.active_context_mode,
                                ctx.active_model, ctx.active_use_local)(ctx.active_context_mode)
    trial.adopt(ctx.tools._ctx, schemas, ctx.messages, by="route_tool_ceiling")
    return True


def within_preparation_limit(ctx: Any, fit: Any) -> Any:
    """A request to a route that states no window, folded to its preparation limit before it is sent; its fit.

    A start is prepared within that limit already (``context_fit``); a restored or long-running conversation can still
    stand past it. The first pass of a size refusal (``REFUSAL_PASSES``) folds it, by that pass's own order and
    protections: superseded host rows, then tool bodies a reply was already shown, oldest first, then memory's detail.
    My human's words, chosen reads, results no reply was shown and required books stay. Whatever is left goes out as it
    is: before a refusal the limit stops nothing (after one: ``over_refused_limit``), it is recorded nowhere, and only the
    provider's own refusal starts the later passes."""
    from ouroboros.context_budget import RECLAIM_LOW_WATER_DIVISOR, REFUSAL_PASSES
    from ouroboros.loop_model_call import _apply_refusal_pass, _loop
    from ouroboros.response_limits import preparation_limit

    if fit is None or fit.measurement.capacity_total_tokens is not None:
        return fit
    plan, measured = ctx.context_fit_plan, fit.measurement  # the route this round was measured for
    limit = preparation_limit(plan.model, plan.provider == "local")
    if not limit:
        return fit
    excess, slack = measured.estimated_input_tokens + measured.response_reserve_tokens - limit, -(-limit // RECLAIM_LOW_WATER_DIVISOR)
    if excess <= 0 or not _apply_refusal_pass(ctx, REFUSAL_PASSES[0], fit, excess + slack, slack, by="preparation_limit"):
        return fit
    return _loop()._measure_round_main_fit(ctx, automatic_pass_used=True) or fit


def learn_window_from_refusal(ctx: Any, loop: Any, candidate=None, round_id: str = "") -> bool:
    """Record the refusal's window and rebind; a mode change may change schemas without changing the system row.

    ``ctx`` is the round's model-call context, ``loop`` the loop facade (``_rebind_context_fit_plan``)."""
    from ouroboros.context_window import _current_chat_refusal, observation_scope, observed_plan, planned_chat, record_refusal
    from ouroboros.size_refusal import for_usage, stamped

    usage, plan = ctx.accumulated_usage, ctx.context_fit_plan
    if stamped(usage) is None and not (usage.get("_last_llm_provider_answer") or {}).get("size"):
        return False  # legacy words size the ordinary passes, not this attempt's early rebind
    refusal = for_usage(usage)
    if (refusal is None or not refusal.token_window or plan is None or ctx.active_use_local
            or getattr(plan, "provider", "") == "claudexor" or not getattr(plan, "window_witness_bound", True)):
        return False
    if _current_chat_refusal(usage, candidate, round_id) == refusal:
        _chat_refusal(ctx, candidate, refusal)
    if refusal.store_kind == "unknown" or getattr(getattr(candidate, "physical_context", None), "filtered_pool", False):
        return False
    record = getattr(plan, "window_record", None)
    boundary = getattr(record, "boundary", None) if record is not None else None
    if boundary is not None and boundary <= refusal.token_window:
        return False  # the plan already stands at or under this window: the passes size what is left
    scope = observation_scope(plan)
    if not scope:
        return False
    if observed_plan(plan, usage, candidate) is None:
        return False  # the current round still reads the refusal, but the planned window cannot learn from this send
    recorded = (record_refusal(usage, plan, candidate=candidate, round_id=round_id) if candidate is not None
                else record_refusal(usage, plan))
    if not recorded and (planned_chat(candidate) or getattr(getattr(candidate, "physical_context", None), "fit_scope", "")):
        return False
    shown, mode = (ctx.messages[0] if ctx.messages else None), ctx.active_context_mode
    ctx.context_fit_plan, ctx.active_context_mode = loop._rebind_context_fit_plan(
        plan, ctx.tools, ctx.messages, model=ctx.active_model, use_local=ctx.active_use_local, start_mode=mode,
        tool_schemas=ctx.tool_schemas, model_role=ctx.model_role or getattr(plan, "model_role", "") or "main")
    return ctx.active_context_mode != mode or (bool(ctx.messages) and ctx.messages[0] != shown)
