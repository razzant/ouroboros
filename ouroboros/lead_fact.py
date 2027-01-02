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

from ouroboros import room_choices, route_choice, route_rules
from ouroboros.model_slots import ACCELERATED_TIERS, MODEL_ROLE_SETTINGS, kept_route_binding, task_model_role
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)
MAX_CITED_CHARS = 1024  # a published copy; the durable primary keeps the entire verified span


def cited_fields(carrier: Any) -> dict:
    """One bounded provenance shape on the acting primary or the primary it left."""
    span = (carrier or {}).get("cited") if isinstance(carrier, Mapping) and carrier.get("source") in route_choice.CITED_LEAD_SOURCES else None
    return {"cited": {"text": span[:MAX_CITED_CHARS], "clipped": len(span) > MAX_CITED_CHARS}} if isinstance(span, str) and span else {}


def copied_fields(carrier: Any) -> dict:
    """What a primary's source alone does not say, on the fact as on its carrier: a room's model its owner did not choose
    there (``copied``), or the primary I chose myself in Cyber Pro (``own``), which my passing switch is not."""
    source = carrier.get("source") if isinstance(carrier, Mapping) else None
    return {"own": True} if source == "mind" else {"copied": True} if source == "room" and carrier.get("copied") is True else {}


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


def named_route_binding(model: str, use_local: bool, role: str, *, overrides: dict | None = None,
                        tool_ctx: Any = None) -> tuple[str, bool, str | None]:
    """``model_slots.route_binding`` to name or compare a route, honoring ``tool_ctx``'s frozen or inherited pin.
    Account ``None`` is a pin of another source: no account of this route, and not its Auto (``""``) either."""
    from ouroboros.compatible_profiles import (
        _same_route_dest, carried_excluded_pin, carried_fallback_route, carried_ignored_slot,
        exclusion_slots, followed_billing_role, route_choice_excluded, settings_pin, slot_is_excluded,
        standing_carried_pin,
    )
    from ouroboros.llm_route_options import slot_foreign_account

    chosen = (overrides or {}).get(role) or {}
    with route_choice.live_route_scope():
        if tool_ctx is not None and role not in (overrides or {}):
            if (carried := standing_carried_pin(tool_ctx, role, (model, use_local))) is not None:
                bound = kept_route_binding(model, use_local, role, overrides={role: {"model_account_override": carried}})
                return (bound[0], bound[1], carried) if bound else (str(model or ""), bool(use_local), carried)
            if role.startswith("fallback:") and (kept_fb := carried_fallback_route(tool_ctx, role, reconcile=False)) is not None:
                if any(item[0] == role and _same_route_dest((model, use_local), item[1:3])
                       for item in exclusion_slots(getattr(kept_fb[2], "ignored_slot", ()))):
                    return kept_fb
        name, local, account = kept_route_binding(model, use_local, role, overrides=overrides) or (
            str(chosen.get("model", model) or ""), bool(chosen.get("use_local", use_local)), None)
        if tool_ctx is not None:
            from ouroboros.llm_attempt import ConnectionUnavailable
            from ouroboros.model_slots import task_model_binding
            from ouroboros.provider_models import provider_for_model

            if provider_for_model(name, use_local=local) == "claudexor":
                try:
                    _, bound = task_model_binding(
                        {"model_role": role, "task_metadata": getattr(tool_ctx, "task_metadata", {})},
                        overrides=overrides, send_route=(name, local))
                except ConnectionUnavailable:
                    return name, local, None
                if bound is not None:
                    account = bound.strip()
                if account is not None and role not in (overrides or {}) and not role.startswith("fallback:"):
                    rc = getattr(tool_ctx, "route_choice", None)
                    followed = route_choice.follows(rc)
                    if not followed and isinstance(rc, Mapping) and rc.get("kind") == "explicit" and rc.get("source") in ("fallback", "switch_model", "wait_card"):
                        open_role = route_choice.follows(route_choice.opening_choice(tool_ctx))
                        prim_role = str((getattr(tool_ctx, "primary_route", None) or {}).get("role") or "")
                        if open_role and role in {open_role, prim_role, followed_billing_role(tool_ctx, open_role)}:
                            followed = open_role
                    # The refusal names a pin of another source this route would carry: with no pin of its
                    # own (Auto ``""``) there is none to refuse, and the route stays Auto for the walk's
                    # dedup (``fallback_candidates``) instead of a second ``None`` key beside ``""``.
                    if (followed and account and _configured_following_primary(followed) is not None
                            and not route_choice_excluded(tool_ctx, followed, reconcile=False)
                            and slot_foreign_account(followed, name, local)):
                        return name, local, None
        if (account is not None and tool_ctx is not None and role not in (overrides or {})
                and not getattr(account, "ignored_slot", ())
                and (role_ignored := carried_ignored_slot(tool_ctx, role, reconcile=False))):
            if slot_is_excluded(role, (name, local, str(account)), role_ignored):
                kept = carried_fallback_route(tool_ctx, role, reconcile=False)
                return kept if kept is not None else (name, local, None)
            prior = carried_excluded_pin(tool_ctx, role, (name, local), reconcile=False)
            account = settings_pin(account, (name, local, account),
                                   restore_none=True if prior is None else bool(getattr(prior, "restore_none", False)),
                                   ignored_slot=role_ignored)
    return name, local, account


def _configured_following_primary(open_role: str) -> tuple[str, bool] | None:
    """Live route for a Settings-following primary role when Settings exists or env explicitly configures it."""
    from ouroboros.config import runtime_setting

    if route_choice.route_settings_view() is not route_choice._ABSENT:
        return route_choice.following_route(open_role)
    if open_role != "main" and route_choice.model_role_slot_override({"model_role": open_role}) is not None:
        return route_choice.following_route(open_role)
    if str(runtime_setting("OUROBOROS_MODEL", "") or "").strip() or route_choice.box_checked(runtime_setting("USE_LOCAL_MAIN", ""), typed=True):
        return route_choice.following_route(open_role)
    return None


def live_primary_candidate(tool_ctx: Any, primary: dict, overrides: dict | None = None) -> tuple[str, str, bool, bool]:
    """Resolve the primary recovery candidate, refreshing a Settings-following primary when departed (e.g. fallback)."""
    from ouroboros.compatible_profiles import carried_fallback_route, route_choice_excluded

    prim_role = str(primary.get("role") or "")
    if prim_role not in (overrides or {}):
        if (kept_p := carried_fallback_route(tool_ctx, prim_role)) is not None:
            return kept_p[0], prim_role, kept_p[1], True
        rc = getattr(tool_ctx, "route_choice", None)
        if (isinstance(rc, Mapping) and rc.get("kind") == "explicit" and rc.get("source") in ("fallback", "switch_model", "wait_card")
                and (open_role := route_choice.follows(route_choice.opening_choice(tool_ctx)))
                and not route_choice_excluded(tool_ctx, open_role)):
            with route_choice.live_route_scope():
                if (live_p := _configured_following_primary(open_role)) is not None:
                    primary["model"], primary["use_local"] = live_p
                    return live_p[0], prim_role, live_p[1], True
    return primary["model"], prim_role, bool(primary["use_local"]), True


def prepare_primary_trial(slot: Any, role: str, model: str, use_local: bool, is_primary: Any,
                          checked: Any, waiter: Any) -> tuple[Any, tuple[str, tuple[str, bool]] | None]:
    """Attach followed-route provenance to a primary trial returning from an adopted fallback and reject stale targets."""
    if is_primary is not True or role in (getattr(waiter, "overrides", None) or {}):
        return checked, None
    open_role = route_choice.follows(route_choice.opening_choice(slot))
    if not open_role:
        return checked, None
    from ouroboros.compatible_profiles import (
        _SettingsBindingPin, _same_route_dest, carried_ignored_slot, exclusion_stands, merge_exclusions,
        route_choice_excluded, same_route_binding as same_binding, settings_pin, slot_is_excluded,
    )
    from ouroboros.llm_route_options import verified_retry_pin_stands
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.provider_models import provider_for_model

    route = (str(model or ""), bool(use_local))
    is_sub = provider_for_model(route[0], use_local=route[1]) == "claudexor"
    with route_choice.live_route_scope():
        live_p = _configured_following_primary(open_role)
        if live_p is None:
            default_p = route_choice.following_route(open_role)
            if _same_route_dest(default_p, route):
                live_p = default_p
            elif not is_sub:
                return checked, None
        if not route_choice_excluded(slot, open_role):
            if live_p is not None and not _same_route_dest(live_p, route):
                raise ModelWaitInterrupted(route_choice.ROUTE_MOVED_WAKE, role=role)
            if is_sub and checked is not None and not verified_retry_pin_stands(checked, role):
                live_b = kept_route_binding(*route, open_role)
                all_ig = merge_exclusions(getattr(checked, "ignored_slot", ()),
                                          carried_ignored_slot(slot, role, reconcile=False),
                                          carried_ignored_slot(slot, open_role, reconcile=False))
                if (live_b and not same_binding(live_b, (*route, str(checked)))
                        and not exclusion_stands(checked, open_role)
                        and not exclusion_stands(checked, role)
                        and not slot_is_excluded(open_role, live_b, all_ig)
                        and not slot_is_excluded(role, live_b, all_ig)):
                    raise ModelWaitInterrupted(route_choice.ROUTE_MOVED_WAKE, role=role)
    if is_sub and checked is not None and not isinstance(checked, _SettingsBindingPin):
        checked = settings_pin(str(checked), (*route, str(checked)), restore_none=True, acting_pin=True)
    return checked, (open_role, route)


def refused_call_binding(refusal: Any, candidate_call: Any, role: str, waiter: Any) -> tuple:
    """Capture the refused attempt's actual binding from retained call facts instead of rereading live Settings."""
    retained = getattr(refusal, "_retained", None)
    err = retained[1] if isinstance(retained, tuple) and len(retained) > 1 else None
    vals = retained[2] if isinstance(retained, tuple) and len(retained) > 2 and isinstance(retained[2], Mapping) else {}
    model = str(vals.get("model") or getattr(candidate_call, "active_model", "") or "")
    local = bool(vals.get("use_local", getattr(candidate_call, "active_use_local", False)))
    mrr = getattr(err, "model_role_route", None)
    if isinstance(mrr, Mapping) and "credential_profile_id" in mrr:
        return (str(mrr.get("model") or model), bool(mrr.get("use_local", local)), str(mrr.get("credential_profile_id") or ""))
    if isinstance(sb := getattr(err, "_settings_binding", None), tuple) and len(sb) == 3:
        return (str(sb[0] or model), bool(sb[1]), str(sb[2] or ""))
    if (ov := vals.get("model_account_override")) is not None:
        return (model, local, str(ov))
    if (chk := getattr(candidate_call, "checked_account", None)) is not None:
        return (model, local, str(chk))
    if (plan_pin := getattr(getattr(candidate_call, "context_fit_plan", None), "account_pin", None)) is not None:
        return (model, local, str(plan_pin))
    return kept_route_binding(model, local, role, overrides=waiter.overrides if waiter else None)


def _primary_trial_replaced(pair: tuple, waiter: Any) -> bool:
    """Whether a kept returning-primary refusal's followed Settings slot moved since the refusal."""
    if len(pair) < 3 or pair[1] is None or getattr(pair[1], "fallback_is_primary", False) is not True:
        return False
    role = str(pair[0].fact.get("role") or getattr(pair[1], "model_role", "") or "")
    if role in (getattr(waiter, "overrides", None) or {}):
        return False
    slot = getattr(waiter, "tool_context", None) or getattr(getattr(pair[1], "tools", None), "_ctx", None)
    open_role = route_choice.follows(route_choice.opening_choice(slot)) if slot is not None else ""
    if not open_role:
        return False
    from ouroboros.compatible_profiles import (
        _same_route_dest, carried_ignored_slot, merge_exclusions, route_choice_excluded,
        same_route_binding as same_binding, slot_is_excluded,
    )
    from ouroboros.provider_models import provider_for_model

    refused_b = pair[2]
    if not refused_b or route_choice_excluded(slot, open_role):
        return False
    live_p = _configured_following_primary(open_role)
    if live_p is None:
        return False
    live_b = kept_route_binding(*live_p, open_role)
    all_ig = merge_exclusions(carried_ignored_slot(slot, role, reconcile=False),
                              carried_ignored_slot(slot, open_role, reconcile=False))
    if live_b and (slot_is_excluded(open_role, live_b, all_ig) or slot_is_excluded(role, live_b, all_ig)):
        return False
    if not _same_route_dest(live_p, refused_b[:2]):
        return True
    return provider_for_model(str(refused_b[0] or ""), use_local=bool(refused_b[1])) == "claudexor" and bool(live_b) and not same_binding(live_b, refused_b)


def ask_kept_wait(deferred: Any, held: list, waiter: Any, slot_replaced_fn: Any) -> dict:
    """Run ``deferred.ask_owner`` with slot-replacement guards and followed-primary watch propagation."""
    from ouroboros.llm_route_options import verified_retry_pin_stands, verified_retry_stands
    from ouroboros.model_wait import ModelWaitInterrupted

    role = getattr(deferred, "role", "") or str((getattr(deferred, "fact", None) or {}).get("role") or "")
    retained = getattr(deferred, "_retained", None)
    prior = retained[2].get("model_account_override") if isinstance(retained, tuple) and len(retained) > 2 and isinstance(retained[2], dict) else None
    cause = retained[1] if isinstance(retained, tuple) and len(retained) > 1 else None
    pair = next((p for p in held if p[0] is deferred), None)
    cand = pair[1] if pair is not None and len(pair) > 1 else None

    def check(standing: bool) -> None:
        with route_choice.live_route_scope():
            if not standing and pair is not None and (slot_replaced_fn(pair, waiter) or _primary_trial_replaced(pair, waiter)):
                raise ModelWaitInterrupted(route_choice.ROUTE_MOVED_WAKE, role=role, cause=cause)

    check(verified_retry_pin_stands(prior, role))
    slot = getattr(waiter, "tool_context", None) or getattr(getattr(cand, "tools", None), "_ctx", None)
    arm_ptf = None
    if (cand is not None and getattr(cand, "fallback_is_primary", False) is True
            and role not in (getattr(waiter, "overrides", None) or {})
            and slot is not None and (open_role := route_choice.follows(route_choice.opening_choice(slot)))):
        arm_ptf = (open_role, (str(getattr(cand, "active_model", "") or ""), bool(getattr(cand, "active_use_local", False))))
    prev_ptf = getattr(slot, "_primary_trial_follows", None) if arm_ptf is not None else None
    if arm_ptf is not None:
        slot._primary_trial_follows = arm_ptf
    try:
        resumed = deferred.ask_owner(waiter)
    finally:
        if arm_ptf is not None and getattr(slot, "_primary_trial_follows", None) == arm_ptf:
            slot._primary_trial_follows = prev_ptf
    check(verified_retry_stands(resumed, role))
    return resumed


def same_route_binding(ours: tuple, our_role: str, theirs: tuple, their_role: str) -> bool:
    """Two named bindings match when equal and either carries a valid account (or both name the same role)."""
    return bool(ours and theirs) and ours == theirs and (ours[2] is not None or our_role == their_role)


def attempt_source(choice: Mapping | None) -> str:
    """A held attempt can change who chose the send without changing the work's routing policy."""
    return choice.get("attempt_source", choice.get("source", "")) if choice else ""


def _retry_target(fact: dict, model: str, local: bool, basis: str) -> None:
    """A choice of the same model can still stop following Main."""
    target = {"model": model, "use_local": local, "basis": basis}
    if all((fact.get("primary") or {}).get(key) == value for key, value in target.items()):
        fact.pop("retry_target", None)
    else:
        fact["retry_target"] = target


def primary_snapshot(ctx: Any, *, unknown: bool = False) -> dict:
    """The bounded fact to keep with a departure, before a later Set can replace its carrier."""
    primary = getattr(ctx, "primary_route", None) or {}
    if not primary.get("model"):
        return {}
    basis = "unknown" if unknown else primary_basis(ctx)
    carrier = (getattr(ctx, "task_metadata", None) or {}).get("lead")
    if not isinstance(carrier, Mapping) or carrier.get("source") != basis:
        carrier = None
    return {"model": primary["model"], "use_local": bool(primary.get("use_local")), "basis": basis,
            **cited_fields(carrier), **copied_fields(carrier)}


def _with_retry(ctx: Any, fact: dict) -> dict:
    """A held return keeps the acting fallback, but retries the current primary or its standing card."""
    from ouroboros.owner_model import primary_target

    if getattr(ctx, "primary_route", None):
        model, local, role = primary_target(ctx)
        choice = route_choice.opening_choice(ctx)
        basis = route_choice.follows(choice) or choice["source"]
        if _card_chose(getattr(ctx, "model_wait_context", None), role):
            basis = "wait_card"
        _retry_target(fact, model, local, basis)
    return fact


def lead_fact(ctx: Any, *, model: str | None = None, use_local: bool | None = None,
              role: str | None = None, replacing: bool = False) -> dict:
    """Build one fact from the loop's route, retaining the departure's date and cause.

    Bindings include the account policy: a chain row on the same model but another
    account is still a departure. Role is published for that row, never its account.
    ``_lead_episode`` is one bounded observation, retained with the route checkpoint.
    """
    if not is_integrating_focus(ctx):
        return {}
    if held := getattr(ctx, "_lead_return_from", None):
        ctx._lead_return_from = _with_retry(ctx, dict(held))
        return copy.deepcopy(ctx._lead_return_from)
    primary = getattr(ctx, "primary_route", None) or {}
    model = str(model if model is not None else getattr(ctx, "active_model", "") or "")
    if not model or not primary.get("model"):
        return {}
    local = bool(getattr(ctx, "active_use_local", False) if use_local is None else use_local)
    source = attempt_source(getattr(ctx, "route_choice", None))
    role = role or (getattr(ctx, "_lead_role", None) if source == "fallback" else None) or task_model_role(
        {"task_metadata": getattr(ctx, "task_metadata", {})}, context_fit_plan=getattr(ctx, "context_fit_plan", None))
    overrides = getattr(getattr(ctx, "model_wait_context", None), "overrides", None)
    home = named_route_binding(primary["model"], bool(primary.get("use_local")), primary["role"], tool_ctx=ctx)
    acting = named_route_binding(model, local, role, overrides=overrides, tool_ctx=ctx)
    # Moving a Settings slot onto a chain row cannot adopt it as the primary.
    departed = not same_route_binding(acting, role, home, primary["role"])
    automatic = source == "fallback" and (role.startswith("fallback:") or departed)
    fact = {"model": model, "use_local": local, "basis": primary_basis(ctx)}
    if automatic:
        fact.update(basis="fallback", role=role)
    elif source == "switch_model":
        fact["basis"] = "mind"
    elif source == "wait_card":
        fact.update(basis="owner", cause="wait_card")
    if not (automatic or departed):
        ctx._lead_episode = None
        return fact if source in _ATTEMPT_SOURCES else {**primary_snapshot(ctx), **fact}

    episode = getattr(ctx, "_lead_episode", None) or {}
    identity = [model, local, fact["basis"], role, list(acting)]
    # A legacy checkpoint can name the old route without its chooser. A newer
    # carrier available at launch says nothing about who chose that old route.
    saved = episode.get("primary") if episode.get("identity", identity)[:4] == identity[:4] else None
    fact["primary"] = copy.deepcopy(saved) or primary_snapshot(ctx, unknown=replacing)
    _with_retry(ctx, fact)
    if source not in _ATTEMPT_SOURCES:
        ctx._lead_episode = None
        return fact
    if episode.get("identity") != identity:
        cause = source if source != "fallback" else str(getattr(ctx, "_lead_cause", "") or "configured fallback")
        episode = {"identity": identity, "since": utc_now_iso(), "cause": cause}
    if not episode.get("primary"):
        ctx._lead_episode = {**episode, "primary": copy.deepcopy(fact["primary"])}
    fact.update(since=episode["since"], cause=episode["cause"])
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
        routed = getattr(ctx, "model_routing_result", None)  # the routing rules' decision (``route_rules``)
        bus.put({"type": "work_lead", "task_id": str(ctx.task_id),
                 "task_attempt": int(getattr(ctx, "task_attempt", 1) or 1), "lead": fact,
                 "lead_request_id": request_id, **({"model_routing_result": dict(routed)} if routed else {})})
    except Exception:
        log.warning("Could not publish the work's lead", exc_info=True)
        return
    ctx._lead_last_sent = copy.deepcopy(fact)
    ctx._lead_last_request_id = request_id  # an applied act retires the host projection's pending route


_NO_HELD_OVERRIDE = object()


def _waiter(ctx: Any) -> Any:
    from ouroboros.model_wait import current_model_wait

    return current_model_wait() or getattr(ctx, "model_wait_context", None)


def wait_card_switched(waiter: Any, role: str, held: Any) -> bool:
    """True when ``waiter.overrides[role]`` is a fresh entry distinct from ``held`` (Switch, not Retry)."""
    overrides = getattr(waiter, "overrides", None)
    entry = overrides.get(role) if isinstance(overrides, Mapping) else None
    return bool(entry) and entry is not held


def apply_wait_card_switch(ctx: Any, usage: dict, role: str, waiter: Any, held: Any) -> None:
    """Apply a new owner choice before preparing its send; Retry and credential wakes keep the hold."""
    if wait_card_switched(waiter, role, held):
        from ouroboros.llm_substitution import choose_again
        from ouroboros.provider_models import claudexor_route, parse_claudexor_model, parse_model_route

        entry = waiter.overrides[role]
        model = str(entry.get("model") or "").strip()
        route = parse_model_route(model, use_local=bool(entry.get("use_local")))
        if route.valid and route.kind == "claudexor":
            try:
                # Use the same key as resolve_target, including for the built-in engine written @default.
                key = claudexor_route(route.connection, *parse_claudexor_model(model))
            except ValueError:
                key = ""  # no matching send; route resolution reports the malformed id
            if key:
                choose_again(usage, key, str(entry.get("model_account_override") or ""))
        ctx.route_choice = route_choice.explicit("wait_card")
        ctx._primary_trial_follows = None
        if route_choice.primary_wait_holds(ctx, role):
            ctx.route_wait_on_primary = False
        if getattr(ctx, "_lead_return_from", None):
            publish_lead(ctx)  # the retry target changed even if preparation now meets Retry-After


def walk_choice(ctx: Any, waiter: Any, role: str, is_primary: bool | None, held: Any) -> dict:
    """A Switch chooses this attempt. A standing override still chooses the primary, while a later
    automatic selection of a fallback is the host's. An acting route's Retry keeps its choice."""
    if held is not _NO_HELD_OVERRIDE and wait_card_switched(waiter, role, held):
        return route_choice.explicit("wait_card")
    if is_primary is None:
        return getattr(ctx, "route_choice", None) or {}
    choice = route_choice.after_fallback(ctx, is_primary)
    if is_primary and _card_chose(waiter, role):
        # A follower must still see a later Settings move.
        choice["attempt_source" if route_choice.follows(choice) else "source"] = "wait_card"
    return choice


def fallback_trial_choice(ctx: Any, model_call: Any, waiter: Any = None) -> dict:
    """One choice for a trial's request, checkpoint and adoption.

    ``TaskModelWait.wait`` stores a fresh dict in ``overrides[role]`` on every Switch (even to the
    same binding) and leaves it untouched on Retry, so identity against ``fallback_held_override``
    separates this trial's Switch from Retry and earlier overrides.
    """
    waiter = _waiter(ctx) if waiter is None else waiter
    role = str(getattr(model_call, "model_role", "") or "")
    held = getattr(model_call, "fallback_held_override", _NO_HELD_OVERRIDE)
    return walk_choice(ctx, waiter, role, getattr(model_call, "fallback_is_primary", None), held)


def note_attempt(ctx: Any, role: str, choice: Mapping | None) -> None:
    """Adopt a prepared or explicitly held attempt; leave the routing policy in place."""
    if not choice:
        return
    prior = getattr(ctx, "route_choice", None) or {}
    source = attempt_source(choice)
    if source != attempt_source(prior):
        ctx.route_choice = {**prior, "attempt_source": source}
    ctx._lead_role = role


def prepared_attempt(call: Any, choice: Mapping | None = None) -> None:
    """The acting call has rebound. Trials publish at adoption and a held return still shows its fallback."""
    if getattr(call, "fallback_is_primary", None) is not None:
        return
    slot, role = call.tools._ctx, call.model_role
    note_attempt(slot, role, choice)
    if attempt_source(getattr(slot, "route_choice", None)) == "wait_card":
        publish_lead(slot, model=call.active_model, use_local=call.active_use_local, role=role)


def standing_switch_choice(call: Any, role: str, waiter: Any, held: Any, target: tuple) -> dict | None:
    """A standing card can replace an acting call at preparation without a new press.

    A trial already has its own chooser. An account refresh or a Retry on the same model
    leaves the acting chooser alone. Only a fresh Switch renews permissions.
    """
    if (held and getattr(call, "fallback_is_primary", None) is None
            and (getattr(waiter, "overrides", None) or {}).get(role) is held
            and target != (call.active_model, call.active_use_local)
            and target == (held.get("model"), bool(held.get("use_local")))):
        return route_choice.explicit("wait_card")
    return None


def hand_over_held(ctx: Any, role: str, binding: tuple, choice: Mapping | None) -> None:
    """Carry the delayed send's chooser through the interruption and any cold continuation.

    It has not answered. Keep the policy that controls Settings moves, inheritance and switch rights.
    """
    ctx.active_model_override, ctx.active_use_local_override = binding[:2]
    ctx._switch_role, ctx._pending_handover_reason = role, "model_wait"
    note_attempt(ctx, role, choice)
    if getattr(ctx, "_lead_return_from", None):
        publish_lead(ctx)  # a deferred card can hit the timer before apply_wait_card_switch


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


def adopt_fallback(ctx: Any, is_primary: bool, failure: Mapping, role: str, choice: Mapping | None = None) -> None:
    """Publish after adoption, never while the chain is merely trying a row; an owner's ``choice`` stays the owner's."""
    ctx.route_choice = dict(choice) if choice else walk_choice(ctx, _waiter(ctx), role, is_primary, _NO_HELD_OVERRIDE)
    if route_choice.follows(ctx.route_choice) and (act_m := str(getattr(ctx, "active_model", "") or "")):
        ctx._route_binding = (act_m, bool(getattr(ctx, "active_use_local", False)))
    ctx._lead_return_from = None
    ctx._lead_role = role
    ctx._lead_cause = fallback_cause(failure)
    if role.startswith("fallback:"):
        from ouroboros.compatible_profiles import remember_adopted_fallback_pin
        plan = getattr(ctx, "context_fit_plan", None)
        if (plan is not None and getattr(plan, "model_role", "") == role and hasattr(plan, "account_pin")
                and plan.account_pin is not None and not getattr(plan, "account_pin_unverified", False)
                and not getattr(plan, "account_pin_provisional", False)):
            remember_adopted_fallback_pin(ctx, role, (getattr(ctx, "active_model", ""), bool(getattr(ctx, "active_use_local", False))), str(plan.account_pin))
    publish_lead(ctx, role=role)


def requested_return(ctx: Any, *, replacing: bool = False) -> None:
    # A cold worker has no publication cache, but its saved route dates the departure.
    previous = (getattr(ctx, "_lead_return_from", None) or getattr(ctx, "_lead_last_sent", None)
                or lead_fact(ctx, replacing=replacing))
    if isinstance(previous, dict) and previous.get("basis") == "fallback":
        ctx._lead_return_from = _with_retry(ctx, copy.deepcopy(previous))


def accepted_return(ctx: Any, model: str, use_local: bool, role: str, binding: tuple) -> None:
    """A requested return awaits the primary. A Switch on the acting call can answer on the final step."""
    if getattr(ctx, "_lead_return_from", None):
        primary = getattr(ctx, "primary_route", None) or {}
        overrides = getattr(getattr(ctx, "model_wait_context", None), "overrides", None)
        if not primary.get("model") or not same_route_binding(binding, role, named_route_binding(
                primary["model"], bool(primary["use_local"]), primary["role"], overrides=overrides, tool_ctx=ctx), primary["role"]):
            return
        ctx._lead_return_from = None
    elif attempt_source(getattr(ctx, "route_choice", None)) != "wait_card":
        return
    publish_lead(ctx, model=model, use_local=use_local, role=role)


def _opening_lead(task: Mapping, *, queued: bool) -> dict:
    """The admitted choice before a live lead arrives; the ordinary carrier is only a fallback for undecided rules."""
    metadata = task.get("metadata") or {}
    it = route_rules.intent(metadata)
    carrier = route_choice.lead_snapshot(metadata.get(route_choice.LEAD_KEY))
    if not carrier:
        return {}
    if (it and it.get("revision") and not it.get("policy_absent") and not it.get("decided")
            and "carried" not in it and "halt" not in it
            and not any(task.get(key) for key in (route_rules.RESULT_KEY, route_rules.HALT_KEY, route_rules.MARK_KEY))
            and not (task.get("_presence_turn") or metadata.get("delegation_role") == "subagent")
            and carrier["source"] in {"main", "room"} and not route_rules.owner_act(task)
            and not (it.get("inherited") and carrier["source"] == "room" and not carrier.get("copied"))):
        return {"model": "", "use_local": False, "basis": route_rules.SOURCE}  # no route or locality yet
    if queued:
        if carrier["source"] == "main":
            model, local = route_choice.following_route("main")
            return {"model": model, "use_local": local, "basis": "main"}
        return {"model": carrier["model"], "use_local": carrier["use_local"], "basis": carrier["source"],
                **cited_fields(carrier), **copied_fields(carrier)}
    return {}


def project_lead(fact: Any = None, task: Mapping | None = None, *, queued: bool = False) -> dict:
    """A display-only copy, plus the live route a follower will use next."""
    task = task or {}
    if queued or not isinstance(fact, dict) or not fact.get("model"):
        return _opening_lead(task, queued=queued)
    result = copy.deepcopy(fact)
    result.pop("pending", None)
    basis = result.get("basis")
    control = task.get("owner_model") or {}
    pending = {}
    binding_changed = False
    if control.get("request_id") and control["request_id"] != task.get("_lead_request_id"):
        from ouroboros.owner_model import recorded_primary, replaces_primary

        primary = recorded_primary(task)
        model, local = primary["model"], primary["use_local"]
        carrier = route_choice.lead_snapshot((task.get("metadata") or {}).get("lead"))
        action = control.get("action")
        replacing = replaces_primary(control, task.get("_lead_request_id"))
        if replacing and carrier:
            # A Wait can carry an as-yet unapplied Set. The same name on the same
            # lead role may still change its chooser. A media extension keeps the act id.
            pending_basis = carrier["source"]
            pending = {"basis": pending_basis, **cited_fields(carrier)}
            if pending_basis == "mind":
                pending["own"] = True
            binding_changed = (basis != pending_basis or result.get("cause") == "wait_card"
                               or (basis == "mind" and not result.get("own")))
            previous = result.pop("retry_target", None)
            if basis == "fallback":
                _retry_target(result, model, local, pending_basis)
                if action in {"return", "wait"}:
                    # Repeating the same return on another account changes no visible choice.
                    binding_changed = (result.get("retry_target") != previous
                                       or pending.get("cited") != (result.get("primary") or {}).get("cited"))
        elif action in {"return", "wait"}:
            target = result.get("retry_target")
            followed = (target or result.get("primary") or {}).get("basis")
            if followed in MODEL_ROLE_SETTINGS:
                _retry_target(result, model, local, followed)
            elif target:  # A standing card choice, including an older one with no basis, is fixed.
                model, local = target["model"], target["use_local"]
        if not result.get("primary") and basis != "fallback" and (citation := cited_fields(carrier)):
            acting_on_lead = (basis in route_choice.LEAD_SOURCES and (basis != "mind" or result.get("own"))
                              and result.get("cause") != "wait_card")
            if (acting_on_lead or not action) and (model, local) == (result["model"], result["use_local"]):
                return {"model": model, "use_local": local, "basis": carrier["source"], **citation}
    elif basis == "fallback":
        retry = result.get("retry_target") or result.get("primary") or {}
        if (followed := retry.get("basis")) in MODEL_ROLE_SETTINGS:
            _retry_target(result, *route_choice.following_route(followed), followed)
        return result
    elif basis in MODEL_ROLE_SETTINGS and basis != "fallback":
        model, local = route_choice.following_route(basis)
        pending = {"basis": basis}
    else:
        return result
    if model and (binding_changed or (model, local) != (result["model"], result["use_local"])):
        result["pending"] = {"model": model, "use_local": local, **pending}
    return result


def lead_fields(fact: Any = None, task: Mapping | None = None, *, queued: bool = False) -> dict:
    lead = project_lead(fact, task, queued=queued)
    return {"lead": lead} if lead else {}


def running_route_inputs(meta: Mapping) -> dict:
    """Copy the worker's route facts under Q. Project them against live settings only after releasing it."""
    return {"lead": copy.deepcopy(meta.get("lead")), "_lead_request_id": meta.get("_lead_request_id"),
            "processing_last": receipt_fact(meta.get("processing_last"))}


def work_processing_target(lead: Mapping) -> room_choices.ProcessingTarget | None:
    """The exact destination shown by the card, or the explicit primary from a conditional request."""
    from ouroboros.provider_connections import settings_snapshot

    shown = lead.get("pending") or lead
    model, local = shown.get("model"), shown.get("use_local", False)
    if not model:
        return None
    target = room_choices.processing_target({"kind": "model", "model": model, "use_local": local})
    if not target.token or (target.fast_connection or target.recipient) and route_choice.witnessed_settings_snapshot() != settings_snapshot():
        return None
    return target


def current_processing_target(row: Mapping, meta: Mapping, queued: bool, primary: Mapping | None) -> str:
    """Recheck the displayed lead or the batch primary against live settings outside the queue lock."""
    with route_choice.live_route_scope():
        view = {**row, "_lead_request_id": meta.get("_lead_request_id")}
        target = work_processing_target(primary or project_lead(meta.get("lead"), view, queued=queued))
        return target.token if target else ""


def processing_fact(metadata: Any, last: Any = None, route: Any = None) -> dict:
    """Project only the choice that answers on this route. A separate receipt says what actually ran.
    Only Main chat's exact-destination confirmation has the narrower, root-only meaning of bound."""
    value = metadata.get(route_choice.PROCESSING_KEY) if isinstance(metadata, Mapping) else None
    carrier = route_choice.logical_processing(value)
    fact: dict = {"choice": ""}
    if tier := (carrier or {}).get("tier"):
        if route_choice.task_processing(metadata, route if route is not None else ()):
            fact.update(choice=tier, source=carrier["source"])
            if "route" in value:
                fact["bound"] = True
        else:
            fact["withheld"] = tier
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
    if basis in route_choice.LEAD_SOURCES and (basis != "mind" or primary.get("own") is True):
        # A wait-card Switch to the same route emits basis="owner" without an explicit work-owned lead;
        # keep the task's actual binding role unless an explicit non-Main lead carrier exists.
        if basis == "owner" and isinstance(task, Mapping) and not route_choice.task_lead(task.get("metadata")):
            return ""
        return route_choice.LEAD_ROLE
    return ""


def processing_fields(task: Mapping | None, lead: Mapping | None = None) -> dict:
    """The card's tier fact of a root (``/api/state`` only: the model's routing context does not carry it)."""
    task = task if isinstance(task, Mapping) else {}
    from ouroboros.model_slots import task_processing_preference

    task = dict(task)
    lead = lead or task.get("lead") or {}
    if lead.get("basis") == route_rules.SOURCE and lead.get("model") == "":
        # Preserve an independent tier choice and any receipt; no destination to resolve a tier against yet.
        fact = processing_fact(task.get("metadata"), task.get("processing_last"))
        return {"processing": fact}
    control = task.get("owner_model") or {}
    changing = bool(control.get("request_id") and control["request_id"] != task.get("_lead_request_id"))
    if changing and isinstance(lead, Mapping) and lead.get("model") and not isinstance(lead.get("pending"), Mapping):
        lead = project_lead(dict(lead), task) or lead
    # A handover can come from a card act or from a role the work still follows.
    shown = lead.get("pending") or lead
    primary_role = _lead_primary_role(shown, task)
    if changing and control.get("action") in {"return", "wait"}:
        # The retry belongs to the current primary, even when it has the name of the departed one.
        if route_choice.lead_snapshot((task.get("metadata") or {}).get("lead")):
            primary_role = task_model_role(task)
        elif not primary_role:
            primary_role = _lead_primary_role(lead, task)
    if lead.get("basis") == "fallback" and not changing:
        role = str(lead.get("role") or "")
    else:
        role = primary_role

    def acting():
        if not shown.get("model"):
            return ()
        return kept_route_binding(str(shown["model"]), bool(shown.get("use_local")), role or task_model_role(task))

    fact = processing_fact(task.get("metadata"), task.get("processing_last"), acting)
    fact["resolved"] = task_processing_preference(task, model_role=role, route=acting, primary_role=primary_role)
    return {"processing": fact}


def lead_processing_fields(fact: Any = None, task: Mapping | None = None, *, queued: bool = False) -> dict:
    """A census row's lead and, beside it, its tier: the card names a tier only beside its model, as ``works[]``
    publishes it; a row without a lead carries neither."""
    with route_choice.live_route_scope():
        lead = project_lead(fact, task, queued=queued)
        if not lead:
            return {}
        fields = processing_fields(task, lead)
        target = work_processing_target(lead)
        fields["processing"]["processing_target"] = target.token if target else ""
        return {"lead": lead, **fields}


# The tiers in the words the owner chose them by (the UI's Flex is the stored ``economy``).
PROCESSING_WORDS = {"standard": "Standard", "fast": "Fast", "economy": "Flex (economy)", "ultrafast": "Ultrafast",
                    "": "the default"}


def processing_fact_words(carrier: Mapping | None) -> str:
    """Tell the worker what was chosen, preserving any narrower Main chat authorization."""
    tier = (route_choice.logical_processing(carrier) or {}).get("tier", "")
    if tier in ACCELERATED_TIERS:
        place = carrier.get("chosen_on")
        scope = f"for {place[0]}'s connection" if place else "withheld until a connection is chosen"
        if "route" in carrier:
            scope = "only for its confirmed model and account"
        choice = f"This work keeps {PROCESSING_WORDS[tier]} {scope}"
    elif tier and carrier["source"] == "room":
        choice = f"This work returns to its room's processing tier of {PROCESSING_WORDS[tier]}"
    elif tier:
        choice = f"My human set this work's processing tier to {PROCESSING_WORDS[tier]}"
    else:
        choice = "My human returned this work's processing tier to the default"
    suffix = "." if tier in ACCELERATED_TIERS else " from its next call; the route and model are unchanged."
    return f"[ROUTE FACTS] {choice}{suffix}"


#: Acts that put a request on a route of its own; the primary's citation and marks never describe them.
_ATTEMPT_SOURCES = ("switch_model", "wait_card", "fallback")
#: What I cited for a choice I made on my human's word (``route_choice.CITED_LEAD_SOURCES``).
CITING = {"owner_words": "citing my human's words", "owner_press": "citing my human's press"}


def chooser_words(basis: str, carrier: Any = None) -> str:
    """Who chose a model, saying no more than its source proves: a room's saved model names nobody, and a choice made
    on my human's words or press is mine, with what I cited. A primary's basis, or an ``_ATTEMPT_SOURCES`` act."""
    if basis in CITING:
        cited = cited_fields(carrier).get("cited")
        return f"chosen by me, {CITING[basis]}" + (f": «{cited['text']}»" + (" [quote clipped]" if cited["clipped"] else "") if cited else "")
    if basis == "room" and copied_fields(carrier):
        return "the initial model of this room; my human did not choose it here"
    return {"room": "this chat's model when the work started", "owner": "chosen by my human on this work's card",
            "place": "set for this place", "circle": "inherited from this circle", "rules": "chosen by my human's routing rules",
            "mind": "chosen by me in Cyber Pro" if copied_fields(carrier) else "chosen by me", "switch_model": "chosen by me",
            "wait_card": "chosen by my human on the wait card", "fallback": "automatic fallback"}.get(basis, "")


def _card_chose(waiter: Any, role: Any) -> bool:
    """A wait card's Switch stands for ``role``: only an accepted one writes its entry, and Retry leaves it as it was."""
    return bool((getattr(waiter, "overrides", None) or {}).get(role))


def primary_words(ctx: Any, waiter: Any) -> str:
    """Who chose the primary as a request binds it: a wait card's standing choice for its role, else its own basis."""
    if _card_chose(waiter, (getattr(ctx, "primary_route", None) or {}).get("role")):
        return chooser_words("wait_card")
    return chooser_words(primary_basis(ctx), (getattr(ctx, "task_metadata", None) or {}).get("lead"))


def model_fact_words(ctx: Any, model: str, call: Any = None) -> str:
    """The model of the request being prepared and who chose it. ``call`` is that request's frame: a fallback's trial
    answers by the choice its checkpoint keeps and its adoption will publish (``fallback_trial_choice``), while the slot
    still tells the route it left. Nothing here publishes a trial or moves a route."""
    from ouroboros.provider_models import parse_model_route
    from ouroboros.route_health import connection_display_for_route

    local = bool(getattr(call, "active_use_local", getattr(ctx, "active_use_local", False)))
    conn_suffix = ""
    if not local and parse_model_route(str(model or ""), use_local=False).connection:
        conn_disp = connection_display_for_route(str(model or ""), use_local=False)
        if conn_disp:
            conn_suffix = f" ({conn_disp})"
    if ctx is None or not is_integrating_focus(ctx):
        return f"model {model}{conn_suffix}"
    waiter = _waiter(ctx)
    choice = (fallback_trial_choice(ctx, call, waiter) if getattr(call, "fallback_is_primary", None) is not None
              else getattr(ctx, "route_choice", None))
    source = attempt_source(choice)
    words = chooser_words(source) if source in _ATTEMPT_SOURCES else primary_words(ctx, waiter)
    return f"model {model}{conn_suffix}" + (f" — {words}" if words else "")
