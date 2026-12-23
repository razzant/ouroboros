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
existing passes size those.
Route schema trials also price a destination's permitted tool list and ceiling notice before selecting its view.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any

from ouroboros.tool_policy import adopt_route_omissions, route_omitted_names, route_omitted_purposes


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


def learn_window_from_refusal(ctx: Any, loop: Any, candidate=None, round_id: str = "") -> bool:
    """Record the refusal's window and rebind; a mode change may change schemas without changing the system row.

    ``ctx`` is the round's model-call context, ``loop`` the loop facade (``_rebind_context_fit_plan``)."""
    from ouroboros.context_window import observation_scope, observed_plan, planned_chat, record_refusal
    from ouroboros.size_refusal import for_usage, stamped

    usage, plan = ctx.accumulated_usage, ctx.context_fit_plan
    if stamped(usage) is None and not (usage.get("_last_llm_provider_answer") or {}).get("size"):
        return False  # legacy words size the ordinary passes, not this attempt's early rebind
    refusal = for_usage(usage)
    if (refusal is None or not refusal.token_window or refusal.store_kind == "unknown" or plan is None or ctx.active_use_local
            or getattr(plan, "provider", "") == "claudexor" or not getattr(plan, "window_witness_bound", True)):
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
    if planned_chat(candidate) and not recorded:
        return False
    shown, mode = (ctx.messages[0] if ctx.messages else None), ctx.active_context_mode
    ctx.context_fit_plan, ctx.active_context_mode = loop._rebind_context_fit_plan(
        plan, ctx.tools, ctx.messages, model=ctx.active_model, use_local=ctx.active_use_local, start_mode=mode,
        tool_schemas=ctx.tool_schemas, model_role=ctx.model_role or getattr(plan, "model_role", "") or "main")
    return ctx.active_context_mode != mode or (bool(ctx.messages) and ctx.messages[0] != shown)
