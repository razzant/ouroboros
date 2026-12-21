"""The work's acting lead, shared by the loop, the census and the routing manifest.

The loop records changes, never call attempts. A requested return keeps the prior
fallback fact until the primary accepts a reply. Readers add a follower's pending
route from the live settings view; they never relabel the call already in flight.
Only integrating foci publish here: delegated children, nannies and reviewers keep
their existing observations.
"""
from __future__ import annotations

import copy
import logging
from typing import Any, Mapping

from ouroboros import route_choice
from ouroboros.model_slots import MODEL_ROLE_SETTINGS, kept_route_binding, route_binding, task_model_binding
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)
MAX_CITED_CHARS = 1024  # a published copy; the durable primary keeps the entire verified span


def cited_fields(carrier: Any) -> dict:
    """One bounded provenance shape on the acting primary or the primary it left."""
    span = (carrier or {}).get("cited") if isinstance(carrier, Mapping) and carrier.get("source") in route_choice.CITED_LEAD_SOURCES else None
    return {"cited": {"text": span[:MAX_CITED_CHARS], "clipped": len(span) > MAX_CITED_CHARS}} if isinstance(span, str) and span else {}


def copied_fields(carrier: Any) -> dict:
    """The model a room started with, which its owner did not choose there: said on the fact as on its carrier."""
    return {"copied": True} if (isinstance(carrier, Mapping) and carrier.get("source") == "room"
                                and carrier.get("copied") is True) else {}


def primary_basis(ctx: Any) -> str:
    """Who chose the primary, independently of the route currently acting."""
    choice = route_choice.opening_choice(ctx)
    if role := route_choice.follows(choice):
        return role
    source = choice.get("source")
    if source in route_choice.LEAD_SOURCES:
        return source
    if source == "switch_model":
        return "mind"
    if source == "presence":
        # Non-Place Light Presence turns capture Light's model at start without live-following Light:
        # keep a distinct non-follower basis so project_lead never synthesizes a pending Light switch
        # and processing_fields stays aligned with the turn's actual model binding.
        return "presence"
    return str((getattr(ctx, "primary_route", None) or {}).get("role") or "main")


def is_integrating_focus(ctx: Any) -> bool:
    """Roots integrate; delegated children, nannies and reviewers retain their own scope."""
    metadata = getattr(ctx, "task_metadata", {}) or {}
    return not (metadata.get("delegation_role") == "subagent" or metadata.get("parent_task_id")
                or getattr(ctx, "parent_task_id", None) or metadata.get("review_role")
                or getattr(ctx, "_nanny_route_dispatched", False))


def lead_fact(ctx: Any, *, model: str | None = None, use_local: bool | None = None,
              role: str | None = None, accepted_primary: tuple | None = None, accepted_spare: tuple | None = None) -> dict:
    """Build one fact from the loop's route, retaining the departure's date and cause.

    Bindings include the account policy: a chain row on the same model but another
    account is still a departure. Role is published for that row, never its account.
    ``_lead_episode`` is one bounded observation, retained with the route checkpoint.
    """
    if not is_integrating_focus(ctx):
        return {}
    if held := getattr(ctx, "_lead_return_from", None):
        return copy.deepcopy(held)
    primary = getattr(ctx, "primary_route", None) or {}
    model = str(model if model is not None else getattr(ctx, "active_model", "") or "")
    if not model or not primary.get("model"):
        return {}
    local = bool(getattr(ctx, "active_use_local", False) if use_local is None else use_local)
    source = (getattr(ctx, "route_choice", None) or {}).get("source")
    role = role or (getattr(ctx, "_lead_role", None) if source == "fallback" else None) or task_model_binding({"task_metadata": getattr(ctx, "task_metadata", {})},
                                     context_fit_plan=getattr(ctx, "context_fit_plan", None))[0]
    overrides = getattr(getattr(ctx, "model_wait_context", None), "overrides", None)
    home = accepted_primary or kept_route_binding(primary["model"], bool(primary.get("use_local")), primary["role"]) or (
        primary["model"], bool(primary.get("use_local")), None)
    held_spare = (getattr(ctx, "route_choice", None) or {}).get("accepted_spare")
    acting = accepted_primary or accepted_spare or (tuple(held_spare) if held_spare else route_binding(model, local, role, overrides=overrides))
    basis = primary_basis(ctx)
    departed = acting != home
    fact = {"model": model, "use_local": local, "basis": basis}
    if source == "fallback" and departed:
        fact.update(basis="fallback", role=role)
    elif source == "switch_model":
        fact["basis"] = "mind"
    elif source == "wait_card":
        fact["basis"] = "owner"
    if departed:
        fact["primary"] = {"model": home[0], "use_local": home[1], "basis": basis}
    if basis in route_choice.CITED_LEAD_SOURCES and (departed or fact["basis"] == basis):
        (fact["primary"] if departed else fact).update(cited_fields((getattr(ctx, "task_metadata", None) or {}).get("lead")))
    if basis == "room" and (departed or fact["basis"] == basis):
        (fact["primary"] if departed else fact).update(copied_fields((getattr(ctx, "task_metadata", None) or {}).get("lead")))
    if source in {"fallback", "switch_model", "wait_card"} and departed:
        identity = [model, local, fact["basis"], role, list(acting)]
        episode = getattr(ctx, "_lead_episode", None) or {}
        if episode.get("identity") != identity:
            episode = {"identity": identity, "since": utc_now_iso(),
                       "cause": (source if source in {"switch_model", "wait_card"} else str(
                           getattr(ctx, "_lead_cause", "") or "configured fallback"))}
            ctx._lead_episode = episode
        fact.update(since=episode["since"], cause=episode["cause"])
    else:
        ctx._lead_episode = None
    return fact


def publish_lead(ctx: Any, **route: Any) -> None:
    """One text-free frame on each change; a failed enqueue stays owed next round."""
    fact = lead_fact(ctx, **route)
    request_id = getattr(ctx, "_owner_model_applied_id", None)
    if not fact or (fact == getattr(ctx, "_lead_last_sent", None)
                    and request_id == getattr(ctx, "_lead_last_request_id", None)):
        return
    bus = getattr(ctx, "event_queue", None)
    if bus is None:
        return
    try:
        bus.put({"type": "work_lead", "task_id": str(ctx.task_id),
                 "task_attempt": int(getattr(ctx, "task_attempt", 1) or 1), "lead": fact,
                 "lead_request_id": request_id})
    except Exception:
        log.warning("Could not publish the work's lead", exc_info=True)
        return
    ctx._lead_last_sent = copy.deepcopy(fact)
    ctx._lead_last_request_id = request_id  # an applied act retires the host projection's pending route


_NO_HELD_OVERRIDE = object()


def wait_card_switched(waiter: Any, role: str, held: Any) -> bool:
    """True when ``waiter.overrides[role]`` is a fresh entry distinct from ``held`` (Switch, not Retry)."""
    overrides = getattr(waiter, "overrides", None)
    entry = overrides.get(role) if isinstance(overrides, Mapping) else None
    return bool(entry) and entry is not held


def apply_wait_card_switch(ctx: Any, role: str, waiter: Any, held: Any) -> None:
    """Apply a new owner choice before preparing its send; Retry and credential wakes keep the hold."""
    if wait_card_switched(waiter, role, held):
        ctx.route_choice = route_choice.explicit("wait_card")
        if route_choice.primary_wait_holds(ctx, role):
            ctx.route_wait_on_primary = False


def fallback_trial_choice(ctx: Any, model_call: Any, waiter: Any = None) -> dict:
    """One route-choice resolution for a provisional fallback trial (checkpoint write and adoption).

    ``TaskModelWait.wait`` stores a fresh dict in ``overrides[role]`` on every Switch (even to the
    same binding) and leaves it untouched on Retry, so identity against ``fallback_held_override``
    separates this trial's Switch from Retry and earlier overrides.
    """
    if waiter is None:
        from ouroboros.model_wait import current_model_wait

        waiter = current_model_wait() or getattr(ctx, "model_wait_context", None)
    role = str(getattr(model_call, "model_role", "") or "")
    held = getattr(model_call, "fallback_held_override", _NO_HELD_OVERRIDE)
    if held is not _NO_HELD_OVERRIDE and wait_card_switched(waiter, role, held):
        return route_choice.explicit("wait_card")
    return route_choice.after_fallback(ctx, bool(getattr(model_call, "fallback_is_primary", False)))


class ReturnSource:
    """One provisional handover. The cold writer and live rollback use the same spare projection."""

    def __init__(self, limit, plan, mode):
        from ouroboros.context_anchor import _snapshot_context_fit_usage
        from ouroboros.tool_policy import route_omitted_names, route_omitted_purposes

        ctx = limit.tools._ctx
        self.trial = ctx.route_choice["overload_trial"]
        self.rows, self.schemas = list(limit.messages), list(limit.tool_schemas)
        self.plan, self.mode, self.model = plan, mode, limit.active_model
        self.names, self.purposes = route_omitted_names(ctx), dict(route_omitted_purposes(ctx))
        self.fit = _snapshot_context_fit_usage(limit.accumulated_usage)
        self.facts = getattr(ctx, "memory_view_facts", None)

    def restore(self, ctx, trace, usage, *, spent=False):
        from ouroboros.context_anchor import _restore_context_fit_usage
        from ouroboros.memory_inventory import VIEW_TRACE_KEY
        from ouroboros.tool_policy import adopt_route_omissions

        adopt_route_omissions(ctx, ())
        adopt_route_omissions(ctx, self.names, purposes=self.purposes)
        _restore_context_fit_usage(usage, self.fit)
        ctx.memory_view_facts = self.facts
        if self.facts is None:
            trace.pop(VIEW_TRACE_KEY, None)
        else:
            trace[VIEW_TRACE_KEY] = dict(self.facts)
        ctx.context_fit_plan, ctx.active_context_mode = self.plan, self.mode
        ctx.active_model, ctx.active_use_local = self.model, self.trial["spare"][1]
        ctx.active_role_override = ctx.active_model_override = ctx.active_use_local_override = None
        ctx._lead_return_from = ctx._pending_handover_reason = ctx._primary_return_requested = None
        ctx._lead_role = self.trial["spare_role"]
        ctx.route_choice = route_choice.explicit("fallback")
        ctx.route_choice["overload_trial" if spent else "overload_return"] = self.trial

    def checkpoint(self, ctx, trace, usage):
        # Select the plan before continuation_state captures its held notes, maps, lease and start.
        saved, trace = copy.copy(ctx), dict(trace)
        self.restore(saved, trace, usage, spent=bool(self.trial.get("spent")))
        saved.messages = self.rows
        return saved, self.rows, trace, self.schemas


def checkpoint_projection(state, ctx, call):
    """An ordinary fallback candidate's checkpoint, before the walk decides on adoption."""
    route = state["route"]
    role = call.model_role or state["context_model_role"]
    state.update(messages=list(call.messages), tool_schemas=list(call.tool_schemas or []), context_model_role=role)
    route.update(active_model=call.active_model, active_model_override=call.active_model,
                 active_use_local=call.active_use_local, active_use_local_override=call.active_use_local,
                 active_context_mode=call.active_context_mode, active_role_override=role)
    if (primary := getattr(call, "fallback_is_primary", None)) is not None:
        route.update(route_choice=fallback_trial_choice(ctx, call), _route_facts_pending="",
                     _lead_role=role, _lead_cause=fallback_cause(call.fallback_entry_failure or {}),
                     _lead_return_from=None, _lead_episode=None)
        if not primary:
            route["route_wait_on_primary"] = False


def fallback_cause(failure: Mapping) -> str:
    """Why a fallback took the work over: the failed call's class, or this computer's own refusal to send to a server
    engine nobody confirmed here. That one's class says only that the route was unavailable, though nothing was sent.
    An API key's own refusal, which that very attempt's answer proved (``model_wait_reason``), keeps the wait card's
    code instead (``api_key_auth``, ``api_key_billing``); a sign-in or quota class without that proof stays the class."""
    from ouroboros.remote_recipients import SEND_REFUSAL
    from ouroboros.route_health import API_KEY_WAIT_REASONS

    if failure.get("provider_code") == SEND_REFUSAL:
        return SEND_REFUSAL
    refusal = str(failure.get("resource_refusal") or "")
    return refusal if refusal in API_KEY_WAIT_REASONS else str(failure.get("failure_code") or "configured fallback")


def adopt_fallback(ctx: Any, is_primary: bool, failure: Mapping, role: str, choice: Mapping | None = None, *,
                   answer: dict | None = None) -> None:
    """Publish after adoption, never while the chain is merely trying a row; an owner's ``choice`` stays the owner's."""
    from ouroboros.primary_route_observation import carry_overload_return

    adopted = dict(choice) if choice else route_choice.after_fallback(ctx, is_primary)
    trial = (getattr(ctx, "route_choice", None) or {}).get("overload_trial") or {}
    if not is_primary and adopted.get("source") == "fallback" and is_integrating_focus(ctx):
        if answer:
            carry_overload_return(ctx, adopted, failure, role, answer)
        elif pending := (getattr(ctx, "route_choice", None) or {}).get("overload_return"):
            # Output recovery may adopt a spare with no usable answer. It inherits the exclusion, not a fresh grant.
            overrides = getattr(getattr(ctx, "model_wait_context", None), "overrides", None)
            spare = route_binding(ctx.active_model, ctx.active_use_local, role, overrides=overrides)
            adopted["overload_return"] = {**pending, "spare": list(spare), "spare_role": role, "awaiting_answer": True}
    ctx.route_choice = adopted
    ctx._lead_return_from = None
    ctx._lead_role = role
    ctx._lead_cause = fallback_cause(failure)
    accepted = getattr(ctx, "_accepted_route_binding", None) if trial.get("spent") and answer else None
    if accepted:
        adopted["accepted_spare"] = list(accepted)  # a live slot edit can change the next send, not the last reply
    publish_lead(ctx, role=role)


def requested_return(ctx: Any) -> None:
    # A cold worker has no publication cache, but its saved route dates the departure.
    previous = getattr(ctx, "_lead_last_sent", None) or lead_fact(ctx)
    if isinstance(previous, dict) and previous.get("basis") == "fallback":
        ctx._lead_return_from = copy.deepcopy(previous)


def accepted_return(ctx: Any, model: str, use_local: bool, role: str, binding: tuple, *, requested=None) -> None:
    if (getattr(ctx, "route_choice", None) or {}).pop("accepted_spare", None):
        publish_lead(ctx, model=model, use_local=use_local, role=role, accepted_spare=binding)
    primary = getattr(ctx, "primary_route", None) or {}
    overrides = getattr(getattr(ctx, "model_wait_context", None), "overrides", None)
    if (getattr(ctx, "_lead_return_from", None) and primary.get("model")
            and binding == (requested or kept_route_binding(primary["model"], bool(primary["use_local"]), primary["role"], overrides=overrides))):
        ctx._lead_return_from = None
        publish_lead(ctx, model=model, use_local=use_local, role=role, accepted_primary=requested)


def project_lead(fact: Any = None, task: Mapping | None = None, *, queued: bool = False) -> dict:
    """A display-only copy, plus the live route a follower will use next."""
    task = task or {}
    if queued:
        carrier = route_choice.lead_snapshot((task.get("metadata") or {}).get("lead"))
        if not carrier:
            return {}
        if carrier["source"] == "main":
            model, local = route_choice.following_route("main")
            return {"model": model, "use_local": local, "basis": "main"}
        return {"model": carrier["model"], "use_local": carrier["use_local"], "basis": carrier["source"],
                **cited_fields(carrier), **copied_fields(carrier)}
    if not isinstance(fact, dict) or not fact.get("model"):
        return {}
    result = copy.deepcopy(fact)
    result.pop("pending", None)
    basis = result.get("basis")
    control = task.get("owner_model") or {}
    pending_basis = None
    binding_changed = False
    if control.get("request_id") and control["request_id"] != task.get("_lead_request_id"):
        from ouroboros.owner_model import recorded_primary

        primary = recorded_primary(task)
        model, local = primary["model"], primary["use_local"]
        carrier = route_choice.lead_snapshot((task.get("metadata") or {}).get("lead"))
        action = control.get("action")
        # Set/follow/keep replace the primary and clear its wait override at handover. Return/wait only
        # retry it: an active override is not in this projection, so don't assert that account policy.
        if action in {"set", "keep", "follow"} and carrier:
            pending_basis = carrier["source"]
            acting_on_lead = (basis in route_choice.LEAD_SOURCES and basis != "mind"
                              and result.get("cause") != "wait_card")
            binding_changed = basis != "main" if pending_basis == "main" else not acting_on_lead
        moved = binding_changed or (model, local) != (result["model"], result["use_local"])
        if citation := cited_fields(carrier):
            result.pop("cited", None)
            # A fallback may be the primary's own model on another account: only an accepted reply ends it.
            if basis != "fallback" and not moved:
                result.pop("primary", None)
                result.update(basis=carrier["source"], **citation)
            else:
                result["primary"] = {"model": model, "use_local": local, "basis": carrier["source"], **citation}
    elif basis in MODEL_ROLE_SETTINGS and basis != "fallback":
        model, local = route_choice.following_route(basis)
        pending_basis = basis
    else:
        return result
    if model and (binding_changed or (model, local) != (result["model"], result["use_local"])):
        result["pending"] = {"model": model, "use_local": local}
        if pending_basis:
            result["pending"]["basis"] = pending_basis
    return result


def lead_fields(fact: Any = None, task: Mapping | None = None, *, queued: bool = False) -> dict:
    lead = project_lead(fact, task, queued=queued)
    return {"lead": lead} if lead else {}


def processing_fact(metadata: Any, last: Any = None, route: Any = None) -> dict:
    """The work's own tier as its card says it: the choice and who made it (``""``: the default resolution),
    and the newest receipt of its own calls when this host saw one, so a choice never reads as what ran.
    A tier confirmed for one destination is the work's own only for calls bound to it (``route``, as
    ``route_choice.task_processing`` reads it), and the fact says so (``bound``): its helpers and its calls elsewhere
    take the default. While its calls go to another model or profile, or the confirmation a destination without a
    named profile needs no longer stands, the card says no choice and names the tier as ``withheld``, so its words
    can say why those calls take the default. Its attempt and Standard retry are the census's, read from the work's
    stored row (``gateway.state``)."""
    carrier = route_choice.processing_snapshot(metadata.get(route_choice.PROCESSING_KEY)) if isinstance(metadata, Mapping) else None
    fact: dict = {"choice": carrier["tier"], "source": carrier["source"]} if carrier and carrier.get("tier") else {"choice": ""}
    if carrier and "route" in carrier:
        fact = ({**fact, "bound": True} if route_choice.task_processing(metadata, route)
                else {"choice": "", "withheld": carrier["tier"]})
    if receipt := receipt_fact(last):
        fact["last"] = receipt
    return fact


# What a call's processing receipt keeps for the card: what was asked, sent and seen, natively too (an older Codex
# may report a native mode the vocabulary folds into another one).
RECEIPT_FIELDS = ("requested", "submitted", "submittedNative", "observed", "observedNative", "reason")
# The work's own loop facts its ended card keeps (``task_finalization.model_execution_projection``), in its worker's
# usage only: the attempt whose Standard retry its provider answered (``llm_observability.standard_retry_marker``, also
# its once-only guard) and the newest receipt. The host's one fact is the stored row's
# (``terminal_projection.STANDARD_RETRY_FIELD``); no queue row copies it.
STANDARD_RETRY_KEY, PROCESSING_LAST_KEY = "_standard_retry_attempt", "_processing_last"


def receipt_fact(last: Any) -> dict:
    """A call's receipt as a card keeps it, once it observed a tier; else empty."""
    return {key: last.get(key) for key in RECEIPT_FIELDS if key in last} if isinstance(last, Mapping) and last.get("observed") else {}


def owner_only_execution(model_execution: Any) -> Any:
    """``model_execution`` as it leaves the owner's own history (a connector's payload, a Place's row): without
    ``standard_retry`` and ``processing``, every other key as it was."""
    if not isinstance(model_execution, dict) or not {"standard_retry", "processing"} & model_execution.keys():
        return model_execution
    return {key: value for key, value in model_execution.items() if key not in ("standard_retry", "processing")}


def _lead_primary_role(lead: Mapping | None, task: Mapping | None = None) -> str:
    """The primary route's binding role read from a published lead fact, or '' when absent.

    Avoids resolving a sparse conversation-lane seed (which omits ``model_role`` and ``lead``
    for Place focus wakes) to Main when the worker already published its real basis.
    """
    if not isinstance(lead, Mapping):
        return ""
    primary = lead.get("primary") if isinstance(lead.get("primary"), Mapping) else lead
    basis = str(primary.get("basis") or "").strip().lower()
    if basis in MODEL_ROLE_SETTINGS and basis != "fallback":
        return basis
    if basis in route_choice.LEAD_SOURCES and basis != "mind":
        # A wait-card Switch to the same route emits basis="owner" without an explicit work-owned lead;
        # keep the task's actual binding role unless an explicit non-Main lead carrier exists.
        if basis == "owner" and isinstance(task, Mapping) and not route_choice.task_lead(task.get("metadata")):
            return ""
        return route_choice.LEAD_ROLE
    return ""


def processing_fields(task: Mapping | None, lead: Mapping | None = None) -> dict:
    """The card's tier fact of a root (``/api/state`` only: the model's routing context does not carry it)."""
    task = task if isinstance(task, Mapping) else {}
    from ouroboros.model_slots import route_binding, task_model_binding, task_processing_preference

    task = dict(task)
    lead = lead or task.get("lead") or {}
    control = task.get("owner_model") or {}
    changing = bool(control.get("request_id") and control["request_id"] != task.get("_lead_request_id"))
    if changing and isinstance(lead, Mapping) and lead.get("model") and not isinstance(lead.get("pending"), Mapping):
        lead = project_lead(dict(lead), task) or lead
    # The destination these calls are bound to, as their sends bind it: the acting route, or the primary an accepted
    # act hands over to at the next step. Read only for a tier confirmed for one destination.
    shown = lead.get("pending") if changing and isinstance(lead.get("pending"), Mapping) else lead
    primary_role = _lead_primary_role(shown, task) if changing else _lead_primary_role(lead, task)
    if changing and not primary_role:
        # Return/Wait omit pending.basis; keep the known primary's role (or admitted metadata on early POST).
        primary_role = _lead_primary_role(lead, task)
    if lead.get("basis") == "fallback" and not changing:
        role = str(lead.get("role") or "")
    else:
        role = primary_role

    def acting():
        return route_binding(str(shown.get("model") or ""), bool(shown.get("use_local")), role or task_model_binding(task)[0])

    fact = processing_fact(task.get("metadata"), task.get("processing_last"), acting)
    fact["resolved"] = task_processing_preference(task, model_role=role, route=acting, primary_role=primary_role)
    return {"processing": fact}


def lead_processing_fields(fact: Any = None, task: Mapping | None = None, *, queued: bool = False) -> dict:
    """A census row's lead and, beside it, its tier: the card names a tier only beside its model, as ``works[]``
    publishes it; a row without a lead carries neither."""
    lead = lead_fields(fact, task, queued=queued)
    return {**lead, **processing_fields(task, lead["lead"])} if lead else {}


def chooser_words(basis: str, carrier: Any = None) -> str:
    words = {"room": "set by my human for this chat", "owner": "set by my human for this work",
            "owner_press": "selected by my human's press", "owner_words": "set by my human's words", "place": "set for this place",
            "circle": "inherited from this circle", "mind": "chosen by me",
            "fallback": "fallback from Settings"}.get(basis, "")
    if basis == "room" and copied_fields(carrier):
        words = "the initial model of this room; my human did not choose it here"
    cited = cited_fields(carrier).get("cited") if basis in route_choice.CITED_LEAD_SOURCES else None
    return words + (f": «{cited['text']}»" + (" [quote clipped]" if cited["clipped"] else "") if cited else "")


def model_fact_words(ctx: Any, model: str) -> str:
    from ouroboros.provider_models import parse_model_route
    from ouroboros.route_health import connection_display_for_route

    local = bool(getattr(ctx, "active_use_local", False)) if ctx is not None else False
    conn_suffix = ""
    if not local and parse_model_route(str(model or ""), use_local=False).connection:
        conn_disp = connection_display_for_route(str(model or ""), use_local=False)
        if conn_disp:
            conn_suffix = f" ({conn_disp})"
    if ctx is None or not is_integrating_focus(ctx):
        return f"model {model}{conn_suffix}"
    source = (getattr(ctx, "route_choice", None) or {}).get("source")
    basis = {"switch_model": "mind", "fallback": "fallback"}.get(source, primary_basis(ctx))
    words = chooser_words(basis, (getattr(ctx, "task_metadata", None) or {}).get("lead"))
    return f"model {model}{conn_suffix}" + (f" — {words}" if words else "")
