"""Reply allowance at the final JSON candidate, with route-bound helper calibration.

Main carries its measured context; standalone chat helpers read cached route facts.
The pure Nano/Low/Max formula remains in context_budget.
"""
from __future__ import annotations

from collections.abc import Mapping
import contextlib
from contextvars import ContextVar
from typing import Any, Dict

#: ``(candidate, context)``: the helper context ``bound_reply_allowance`` priced for that exact candidate object.
_PRICED: ContextVar = ContextVar("helper_priced_candidate", default=(None, None))


def priced_for(candidate, context, *, source=None):
    """Bind ``context`` to ``candidate``, or carry the binding of ``source`` to it (none: unbound); returns ``candidate``."""
    bound, priced = _PRICED.get()
    if source is None:
        _PRICED.set((candidate, context))
    else:
        _PRICED.set((candidate, priced) if bound is source else (None, None))
    return candidate


def helper_context_for(target: Dict[str, Any], payload: Dict[str, Any]):
    """The helper context of this final candidate: the one already priced for it (read once), else one build."""
    bound, context = _PRICED.get()
    if bound is not payload:
        return _helper_attempt_context(target, payload)
    _PRICED.set((None, None))
    return context


def cached_helper_window(target: Dict[str, Any], *, publish: bool = True):
    """Confirmed cached window, its evidence, root, model and scope for a resolved helper target, or None.

    A connection's API is no part of its capability identity. Subscription dispatch and its account binding remain
    owned by the native lane. ``publish=False`` is a passive display of the window alone, without recording a new fact
    or looking up the output limit. Neither path fetches evidence over the network.
    """
    from dataclasses import replace

    from ouroboros import capability_evidence as ce
    from ouroboros.context_window import resolve_window, route_observation_scope

    provider = str(target.get("provider") or "")
    if target.get("settings_test") or provider in {"", "claudexor"}:
        return None
    # Production targets carry the original route from resolution. Literal legacy
    # targets keep only their own supplied identity; never reconstruct it or read Settings.
    identity = target.get("capability_route") or target
    model = str(identity.get("model") or target.get("requested_model") or target.get("resolved_model") or "")
    root = ce.canonical_evidence_root()
    route = dict(provider=provider, model=model, base_url=identity.get("base_url", ""), options={},
                 use_local=provider == "local")
    # Local dispatch already supplies its serving instance's count/window. Do not
    # query health from the finalizer: this path must never add a network request.
    if provider == "local":
        window = int(target.get("context_window_tokens") or 0) if target.get("context_window_confirmed") else 0
        evidence = ce.CapabilityEvidence(window, ce.STATUS_CONFIRMED if window else ce.STATUS_UNPROBEABLE,
            ce.SOURCE_LOCAL_HEALTH, ce.route_fingerprint(provider=provider, model=model, base_url=route["base_url"]),
            model, provider, ts=ce.utc_now_iso(), window_instance_id=str(target.get("window_instance_id") or ""))
    else:
        evidence = ce.probe(root, provider=provider, model=model, base_url=route["base_url"], allow_fetch=False,
                            include_response_limit=publish, target=target, api_key=target.get("api_key", ""))
    scope = route_observation_scope(route, None, target=target)
    record = resolve_window(evidence, 0, root=root, observation_fp=scope, publish=publish)
    # An accepted input is a lower bound, never proof of room for the reply.
    if record.input and record.input.source == "accepted":
        record = replace(record, input=None)
    return (record, evidence, root, model, scope) if record.usable is not None else None


def _helper_attempt_context(target: Dict[str, Any], payload: Dict[str, Any]):
    """Calibrate the helper view against the estimator of its physical body (``messages`` or Responses ``input``),
    never Main's view. Without inspectable rows or a known window the helper's context stays unbound."""
    from ouroboros import capability_evidence as ce
    from ouroboros.context_fit import bounded_prompt_tokens_for_payload, payload_prompt_rows
    from ouroboros.density_identity import target_scope
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    if payload_prompt_rows(payload) is None or (held := cached_helper_window(target)) is None:
        return None
    record, evidence, root, model, scope = held
    raw = bounded_prompt_tokens_for_payload(payload, 0)
    density, basis = ce.resolve_main_token_density(root, evidence.route_fp, model, estimate_tokens=raw,
                                                   view_kind="helper", tokenizer=target_scope(target))
    return PhysicalAttemptContext(profile="task_local_nano", rendered_mode="nano", measurement_basis=basis,
        route_fp=evidence.route_fp, round_id="", target_total_tokens=None, capacity_total_tokens=record.usable,
        context_target_miss=False, automatic_pass_used=False, measurement_density=density, view_kind="helper",
        window_witness_bound=True, window_observation_fp=scope, window_record=record)


def recipient_scope(target: Dict[str, Any]) -> str:
    """The opaque binding of the physical target a request resolved (``context_window.bound_target_scope``, as its
    window observations are scoped), "" where nothing binds it: no credential and no keyless route. The local runtime
    is keyless, as its route is, and bound by the endpoint it dispatches to (``local_dispatch_base_url``) and the server
    instance its window evidence already confirmed, if any: read, never asked over the network. A recipient a Max I ask
    back compares (``compact_context.bound_for``)."""
    from ouroboros.context_window import bound_target_scope

    try:
        local = {"keyless": True, "base_url": target.get("local_dispatch_base_url") or target.get("base_url", "")
                 } if target["provider"] == "local" else {}
        instance = str(target.get("window_instance_id") or "") if local and target.get("context_window_confirmed") else ""
        model = target.get("requested_model") or target.get("resolved_model") or target.get("usage_model") or ""
        return bound_target_scope({**target, **local}, f"{model}@{instance}" if instance else str(model))
    except Exception:  # an unreadable target binds nothing; the send itself is unchanged
        return ""


def main_wire_ceiling(requested: int, limit, context, target=None, payload=None, *, processing_mode=None,
                      input_counts=None, parameters=frozenset(), serving_window=None, endpoint_offer=None,
                      catalog=None) -> int:
    """What a Main candidate may ask for on this attempt (``context_budget.main_reply_ceiling``): the route's maximum
    lowers it, and it stays above the reserve only on this send's own proof (for the routing ``payload`` itself
    carries), the fresh route maximum and the context's typed total window, as ``main_reply_may_grow`` allows; past
    ``MAIN_REPLY_CEILING_TOKENS`` only to the owner's own maximum for it (``ResponseLimit.main_owner_maximum``). A
    ceiling carried from another route's proof (a rebuilt call) is held to this route's reserve here."""
    from ouroboros.context_budget import (MAIN_REPLY_CEILING_TOKENS, MAIN_REPLY_RESERVE_TOKENS, main_reply_ceiling,
                                          main_reply_may_grow, max_return_reply)
    from ouroboros.response_limits import _public_openrouter_target
    from ouroboros.transport_custody import sealed_provider_routing

    routing = (sealed_provider_routing(payload) or {}) if payload is not None else None
    may_grow = main_reply_may_grow(
        required_book_tokens=int(getattr(context, "required_book_tokens", 0) or 0),
        hinted_start=bool((getattr(context, "first_contact_plan", None) or ("", False))[1]),
        measurement_basis=str(getattr(context, "measurement_basis", "") or ""),
        nano=getattr(context, "rendered_mode", "") == "nano")
    total = getattr(getattr(context, "window_record", None), "total", None)
    owner_maximum = getattr(limit, "main_owner_maximum", lambda *_args, **_kwargs: 0)
    public = target and target.get("provider") == "openrouter" and _public_openrouter_target(target)
    owner = owner_maximum(target, routing, processing_mode=processing_mode, parameters=parameters,
                          **({"catalog": None} if public and (input_counts or endpoint_offer) else {}))
    if not owner:
        proven_max = (limit.proven_output_tokens(target, routing)
                      if hasattr(limit, "proven_output_tokens") else (limit.max_output_tokens if limit.proven(target, routing) else 0))
        cap_fn = limit.route_ceiling if hasattr(limit, "route_ceiling") else lambda req, *_a: limit.ceiling(req)
        reply = min(cap_fn(requested, target, routing), main_reply_ceiling(
            cap_fn(MAIN_REPLY_RESERVE_TOKENS, target, routing), proven_max if may_grow else 0, total is not None))
        return endpoint_offer(reply) if endpoint_offer else reply

    reply = min(requested, main_reply_ceiling(min(MAIN_REPLY_RESERVE_TOKENS, owner), owner if may_grow else 0,
                                              total is not None, owner=True))
    work = None
    if reply > MAIN_REPLY_CEILING_TOKENS:
        from ouroboros.usage_accounting import current_physical_attempt_predicate

        # A route's acknowledgement and a different recipient's total do not add up to proof.
        if not (scope := getattr(context, "window_observation_fp", "")) or scope != recipient_scope(target):
            reply = MAIN_REPLY_CEILING_TOKENS
        elif input_counts is not None and context.rendered_mode == "max":
            start = getattr(current_physical_attempt_predicate(), "start_room", None)
            work = start() if callable(start) else None
    if public and input_counts is not None:
        return _openrouter_wire_offer(reply, target, routing, context, input_counts(), work, endpoint_offer,
                                     processing_mode=processing_mode, parameters=parameters, catalog=catalog)
    if work is not None:
        reply = max_return_reply(reply, min(total.tokens, serving_window or total.tokens), input_counts()[1] + work)
    return endpoint_offer(reply) if endpoint_offer else reply


def _openrouter_wire_offer(reply, target, routing, context, counts, work, endpoint_offer, *,
                           processing_mode, parameters, catalog):
    from ouroboros.context_budget import max_return_reply
    from ouroboros.openrouter_serving_fit import reply_offer
    from ouroboros.pricing import _POOL_MODES
    from ouroboros.response_limits import _openrouter_offer_endpoints

    def room(cap, window, record=None):
        sized = _reply_in_window(cap, context, counts, window, record)
        return max_return_reply(sized, window, counts[1] + work) if work is not None else sized

    record = context.window_record
    total = record.total if record else None
    reply = room(reply, total.tokens if total else context.capacity_total_tokens, record)
    if endpoint_offer is not None:
        return endpoint_offer(reply, room=room)  # Keep the comparison's empty or no-fit sentinel.
    tier = str(processing_mode or "").strip().lower()
    endpoints = _openrouter_offer_endpoints(target, routing, processing_mode, parameters,
        **({"catalog": catalog} if catalog is not None else {}),
        prompt_tokens=counts[1] if _POOL_MODES.get(tier) == "economy" else 0)
    if endpoints is None:
        return reply
    return reply_offer(endpoints, counts[1], reply, room=room).wire


_BOUND = object()


def wire_reply_ceiling(requested: int, limit, target, routing, context: Any = _BOUND, *, endpoint_offer=None,
                       **offer) -> int:
    """The route bound ``llm_attempt.bound_reply_allowance`` puts on a reply sent with ``routing``: Main's
    ``main_wire_ceiling`` under its attempt ``context`` (by default the one bound now), a helper's route ceiling
    without one. A mind layer's pool check prices the reply by it (``openrouter_serving_fit.serving_shortfall``), so a
    preference the send can drop never keeps a pool whose own proof would cut what the owner's route sends."""
    if context is _BOUND:
        from ouroboros.usage_accounting import current_physical_attempt_context

        context = current_physical_attempt_context()
    if context is None:
        reply = limit.route_ceiling(requested, target, routing)
        return endpoint_offer(reply) if endpoint_offer else reply
    return main_wire_ceiling(requested, limit, context, target, {"extra_body": {"provider": routing}},
                             endpoint_offer=endpoint_offer, **offer)


def routing_input_counts(target, messages, tools, context: Any = _BOUND) -> tuple[int, int]:
    """One send's input as its reply allowance counts it (``window_reply_candidate``): the estimator's reading of its
    rows and tool schemas at the density its view measured, Main's under its attempt ``context`` (by default the one
    bound now), a helper's from its route's own witnesses (``_helper_attempt_context``, cached evidence only); a
    route without one counts the estimate itself."""
    if context is _BOUND:
        from ouroboros.usage_accounting import current_physical_attempt_context

        context = current_physical_attempt_context()
    payload = {"messages": messages, "tools": list(tools or [])}
    if context is None:
        context = _helper_attempt_context(target, payload)
    return wire_input_counts(payload, context)


def wire_input_counts(payload, context, *, raw=None) -> tuple[int, int]:
    """Raw and density-adjusted input for a physical payload, with the admission estimator."""
    import math

    from ouroboros.context_fit import bounded_prompt_tokens_for_payload

    if raw is None:
        raw = bounded_prompt_tokens_for_payload(payload, 0)
    return raw, math.ceil(raw * float(getattr(context, "measurement_density", None) or 1.0))


def _reply_in_window(reply, context, counts, window, record, *, exact=False, nano=None):
    """The same reply-room formula for a model and any smaller total its endpoints declare."""
    from ouroboros.context_budget import reply_allowance_tokens

    nano = context.rendered_mode == "nano" if nano is None else nano
    raw, counted = counts
    book = int(getattr(context, "required_book_tokens", 0) or 0) if nano else 0
    density = 1.0 if exact else float(getattr(context, "measurement_density", None) or 1.0)
    return reply_allowance_tokens(caller_max_tokens=reply, nano=nano, owner_nano=context.profile == "owner_nano",
        input_tokens=counted - book, raw_input_tokens=raw - book / density, window_tokens=window, exact=exact,
        window_record=record, cold_estimate=getattr(context, "measurement_basis", "") == "cold_estimate")


def window_reply_candidate(payload, field, context, window, measured, *, helper, nano=True, input_counts=None,
                           serving_window=None):
    """Price reply room in the complete candidate; only an exact Nano count can refuse.

    Helpers keep intact input on an estimated shortfall. In Nano a required handbook
    retains the reply allowance of the candidate without it; admission charges both.
    Low and Max (``nano=False``) price the whole input: their fit already kept the reply floor.
    """
    from ouroboros.context_budget import exact_reply_shortfall
    from ouroboros.request_wire_recovery import registered_source_payload

    exact = bool(measured)
    if exact:
        raw = input_tokens = int(measured["input_tokens"])
        window = measured.get("context_window") or window
    else:
        raw, input_tokens = input_counts() if input_counts is not None else wire_input_counts(
            registered_source_payload(payload) or payload, context)
    record = getattr(context, "window_record", None) if not exact and window == context.capacity_total_tokens else None
    if (helper and record and record.input and record.input.source == "refusal"
            and record.input.basis != "provider_stated" and not any(limit.kind == "input" for limit in record.declared)):
        # An inferred or older input refusal bounds this helper's budget but does not say the reply is outside.
        # Keep the conservative numeric allowance without promoting the estimate to a provider's total limit.
        record = None
    if not exact and serving_window:
        total = record.total.tokens if record and record.total else None
        if total is None or serving_window < total:
            # This limit is for pricing, not a replacement for the view's admission record.
            window, record = (serving_window if record else min(serving_window, window or serving_window)), None
    frame = dict(caller_max_tokens=int(payload[field]), nano=nano, input_tokens=input_tokens, window_tokens=window)
    if helper and not exact:
        reply_window = (record.total.tokens if record.total else None) if record else window
        if exact_reply_shortfall(**{**frame, "input_tokens": max(input_tokens, raw), "window_tokens": reply_window}):
            return payload, False, input_tokens, window
    candidate = {**payload, field: _reply_in_window(payload[field], context, (raw, input_tokens), window, record,
                                                   exact=exact, nano=nano)}
    return candidate, exact and nano and exact_reply_shortfall(**frame), input_tokens, window


# --- Carried-exclusion persistence and deferred wait-exit settlement (D02) ---

def serialize_carried_excluded_pins(ctx: Any, *, waiter: Any = None) -> dict:
    """Serialize active exclusions, unsettled waits, and handover destinations for checkpoints."""
    from collections.abc import Mapping
    from ouroboros import compatible_profiles as cp

    if ctx is None:
        return {}
    with cp._reconcile_lock(waiter if waiter is not None else ctx):
        out: dict[str, Any] = {}
        rprov: dict[str, list] = {}
        xprov: dict[str, list] = {}
        helper_pins: list[dict[str, Any]] = []
        table = cp._carried_table(ctx, waiter=waiter)
        for role, entry in list(table.items()):
            if str(role).startswith("trial:") or not isinstance(entry, tuple) or len(entry) != 2:
                continue
            ig = getattr(entry[1], "ignored_slot", ())
            if not cp.exclusion_slots(ig):
                continue
            route, pin = entry
            binding = getattr(pin, "settings_binding", None)
            item = {
                "route": [str(route[0] or ""), bool(route[1])],
                "pin": str(pin or ""),
                "settings_binding": (
                    [str(binding[0] or ""), bool(binding[1]), str(binding[2] or "")]
                    if binding is not None else None
                ),
                "restore_none": bool(getattr(pin, "restore_none", False)),
                "ignored_slot": cp._serialize_slot_list(ig),
            }
            if str(role).startswith("helper:"):
                helper_pins.append({**item, "role": str(role).split("|", 1)[0][7:], "prov": cp._ser_prov(ig)})
            else:
                out[str(role)] = item
                rprov[str(role)] = cp._ser_prov(ig)
        if helper_pins:
            out["__helper_pins__"] = helper_pins
        w, seen_w = (waiter if waiter is not None else cp._reconcile_waiter(ctx)), {}
        for bucket in (getattr(w, "_unsettled_wait_exits", None), getattr(ctx, "_unsettled_wait_exits", None)):
            if isinstance(bucket, Mapping):
                for wid, v in list(bucket.items()):
                    if isinstance(v, Mapping) and v.get("from_settings") and not v.get("_consumed"):
                        seen_w.setdefault(str(v.get("wait_id") or wid), dict(v))
        if seen_w:
            out["__unsettled_waits__"] = list(seen_w.values())
        if isinstance(hd_m := getattr(ctx, "_handover_dest", None), Mapping):
            w_roles = {str(v.get("role") or "") for v in seen_w.values()}
            act_r = (str(getattr(ctx, "active_model", "") or ""), bool(getattr(ctx, "active_use_local", False)))
            ser_hd = {}
            for r, v in hd_m.items():
                if not (isinstance(r, str) and r and isinstance(v, (list, tuple)) and len(v) >= 2
                        and isinstance(v[0], (list, tuple)) and len(v[0]) >= 2
                        and isinstance(v[1], (list, tuple)) and len(v[1]) >= 2):
                    continue
                if r in w_roles or cp._same_route_dest(v[0], act_r):
                    row_v: list[Any] = [[str(v[0][0] or ""), bool(v[0][1])], [str(v[1][0] or ""), bool(v[1][1])]]
                    if len(v) >= 3:
                        row_v.append(None if v[2] is None else str(v[2]))
                    ser_hd[r] = row_v
            if ser_hd:
                out["__handover_dest__"] = ser_hd
        ap = getattr(ctx, "_adopted_fallback_pin", None)
        if (isinstance(ap, tuple) and len(ap) == 3
                and cp.pin_is_excluded(ap[0], ap[1], ap[2], cp.carried_ignored_slot(ctx, ap[0], reconcile=False))):
            ap = None
        if not (isinstance(ap, tuple) and len(ap) == 3):
            role_a = str(getattr(ctx, "_lead_role", "") or getattr(ctx, "_restored_context_model_role", "")
                         or getattr(getattr(ctx, "context_fit_plan", None), "model_role", "") or "")
            act_r = (str(getattr(ctx, "active_model", "") or ""), bool(getattr(ctx, "active_use_local", False)))
            if (plan_pin := cp.adopted_fallback_pin(ctx, role_a, act_r, allow_trial=True)) is not None:
                ap = (role_a, act_r, plan_pin)
        if isinstance(ap, tuple) and len(ap) == 3:
            out["__adopted_pin__"] = [str(ap[0]), str(ap[1][0] or ""), bool(ap[1][1]), str(ap[2])]
        if isinstance(rex := getattr(ctx, "_carried_role_exclusions", None), Mapping):
            ser_rex, helper_ex = {}, []
            for k, v in list(rex.items()):
                if not v:
                    continue
                if str(k).startswith("helper:"):
                    helper_ex.append({"role": str(k)[7:], "slots": cp._serialize_slot_list(v), "prov": cp._ser_prov(v)})
                else:
                    ser_rex[str(k)] = cp._serialize_slot_list(v)
                    xprov[str(k)] = cp._ser_prov(v)
            if ser_rex:
                out["__role_exclusions__"] = ser_rex
            if helper_ex:
                out["__helper_exclusions__"] = helper_ex
        pitems = list(cp._pruned_map(ctx).values())
        wkeys = getattr(ctx, "_pruned_wait_keys", None) or set()
        if pitems:
            out["__pruned_exclusions__"] = cp._serialize_slot_list(tuple(s for s, _ in pitems))
        if pitems or wkeys or rprov or xprov:
            out["__pruned_meta__"] = {
                "gen": int(getattr(ctx, "_carried_gen", 0) or 0),
                **({"pg": [pg for _, pg in pitems]} if pitems else {}),
                **({"wkeys": [[list(wk), list(bk)] for wk, bk in sorted(wkeys)]} if wkeys else {}),
                **({"rprov": rprov} if rprov else {}),
                **({"xprov": xprov} if xprov else {}),
            }
        return out


def restore_carried_excluded_pins(ctx: Any, saved: Any, *, reconcile: bool = True, waiter: Any = None) -> None:
    """Restore persisted exclusions, handover destinations, and unsettled waits in phase order."""
    from collections.abc import Mapping
    from ouroboros import compatible_profiles as cp

    if ctx is None or not isinstance(saved, Mapping):
        return
    with cp._reconcile_lock(waiter if waiter is not None else ctx):
        if isinstance(ap := saved.get("__adopted_pin__"), (list, tuple)) and len(ap) == 4:
            ctx._adopted_fallback_pin = (str(ap[0]), (str(ap[1] or ""), bool(ap[2])), str(ap[3]))
        pmeta = saved.get("__pruned_meta__") if isinstance(saved.get("__pruned_meta__"), Mapping) else {}
        rprov = pmeta.get("rprov") if isinstance(pmeta.get("rprov"), Mapping) else {}
        xprov = pmeta.get("xprov") if isinstance(pmeta.get("xprov"), Mapping) else {}
        if isinstance(wkl := pmeta.get("wkeys"), list):
            wkeys = (ctx._pruned_wait_keys if isinstance(getattr(ctx, "_pruned_wait_keys", None), set)
                     else setattr(ctx, "_pruned_wait_keys", set()) or ctx._pruned_wait_keys)
            wkeys.update(
                ((str(it[0][0]), str(it[0][1])), (str(it[1][0]), bool(it[1][1]), str(it[1][2]), str(it[1][3])))
                for it in wkl
                if (isinstance(it, (list, tuple)) and len(it) >= 2
                    and isinstance(it[0], (list, tuple)) and len(it[0]) >= 2
                    and isinstance(it[1], (list, tuple)) and len(it[1]) >= 4)
            )
        if isinstance(raw_pruned := saved.get("__pruned_exclusions__"), list):
            pg_list = pmeta.get("pg") if isinstance(pmeta.get("pg"), list) else []
            for idx_p, raw_s in enumerate(raw_pruned):
                if (ps := cp._parse_slot(raw_s)) is not None:
                    cp._record_pruned_exclusions(ctx, (ps,), prune_gen=int(pg_list[idx_p]) if idx_p < len(pg_list) else None)
        if int(pmeta.get("gen") or 0) > getattr(ctx, "_carried_gen", 0):
            ctx._carried_gen = int(pmeta["gen"])
        if isinstance(rex := saved.get("__role_exclusions__"), Mapping):
            ex_map = (ctx._carried_role_exclusions if isinstance(getattr(ctx, "_carried_role_exclusions", None), dict)
                      else setattr(ctx, "_carried_role_exclusions", {}) or ctx._carried_role_exclusions)
            for r, raw_slots in rex.items():
                if deser := cp._filter_invalidated_exclusions(ctx, cp._deserialize_slot_list(raw_slots, xprov.get(str(r)))):
                    ex_map[str(r)] = cp.merge_exclusions(ex_map.get(str(r), ()), deser)
        # Phase 1: Restore all persisted acting pins and helper exclusions/pins (order-independent)
        for role, item in saved.items():
            if (not isinstance(role, str) or not role or role.startswith(("__", "helper:", "trial:"))
                    or not isinstance(item, Mapping)
                    or not isinstance(raw_route := item.get("route"), (list, tuple)) or len(raw_route) < 2):
                continue
            route, raw_binding = (str(raw_route[0] or ""), bool(raw_route[1])), item.get("settings_binding")
            binding = ((str(raw_binding[0] or ""), bool(raw_binding[1]), str(raw_binding[2] or ""))
                       if isinstance(raw_binding, (list, tuple)) and len(raw_binding) == 3 else None)
            if not (ignored := cp._filter_invalidated_exclusions(ctx, cp._deserialize_slot_list(item.get("ignored_slot"), rprov.get(role)))):
                continue
            cp.carry_excluded_pin(
                ctx, role, route,
                cp.settings_pin(str(item.get("pin") or ""), binding, verified_retry=True,
                                restore_none=bool(item.get("restore_none", False)), ignored_slot=ignored, unresolved_hold=False),
                acting=True,
            )
        tok = cp._HELPER_CALL_KEYS.set(None)
        try:
            if isinstance(hex_list := saved.get("__helper_exclusions__"), list):
                ex_map = (ctx._carried_role_exclusions if isinstance(getattr(ctx, "_carried_role_exclusions", None), dict)
                          else setattr(ctx, "_carried_role_exclusions", {}) or ctx._carried_role_exclusions)
                for entry in hex_list:
                    if not isinstance(entry, Mapping) or not (h_role := str(entry.get("role") or "")):
                        continue
                    if deser := cp._filter_invalidated_exclusions(ctx, cp._deserialize_slot_list(entry.get("slots"), entry.get("prov"))):
                        hp = cp._carried_key(h_role, helper=True)
                        cp._stamp_helper_slots(ctx, hp, hp, deser, "", restored=True)
                        ex_map[hp] = cp._stamp_slot_gen(cp.merge_exclusions(ex_map.get(hp, ()), deser), getattr(ctx, "_carried_gen", 0))
            if isinstance(hp_list := saved.get("__helper_pins__"), list):
                for item in hp_list:
                    if (not isinstance(item, Mapping) or not (h_role := str(item.get("role") or ""))
                            or not isinstance(raw_route := item.get("route"), (list, tuple)) or len(raw_route) < 2):
                        continue
                    route, raw_binding = (str(raw_route[0] or ""), bool(raw_route[1])), item.get("settings_binding")
                    binding = ((str(raw_binding[0] or ""), bool(raw_binding[1]), str(raw_binding[2] or ""))
                               if isinstance(raw_binding, (list, tuple)) and len(raw_binding) == 3 else None)
                    if not (ignored := cp._filter_invalidated_exclusions(ctx, cp._deserialize_slot_list(item.get("ignored_slot"), item.get("prov")))):
                        continue
                    cp.carry_excluded_pin(
                        ctx, h_role, route,
                        cp.settings_pin(str(item.get("pin") or ""), binding, verified_retry=True,
                                        restore_none=bool(item.get("restore_none", False)), ignored_slot=ignored,
                                        unresolved_hold=False, acting_pin=False),
                        acting=False, owner_id="", restored=True,
                    )
        finally:
            cp._HELPER_CALL_KEYS.reset(tok)
        if isinstance(hd_saved := saved.get("__handover_dest__"), Mapping):
            u_roles = {str(it.get("role") or "") for it in (saved.get("__unsettled_waits__") or ())
                       if isinstance(it, Mapping) and it.get("wait_id")}
            act_r = (str(getattr(ctx, "active_model", "") or ""), bool(getattr(ctx, "active_use_local", False)))
            hd_dst = (ctx._handover_dest if isinstance(getattr(ctx, "_handover_dest", None), dict)
                      else setattr(ctx, "_handover_dest", {}) or ctx._handover_dest)
            for r, raw_v in hd_saved.items():
                if not (isinstance(r, str) and r and isinstance(raw_v, (list, tuple)) and len(raw_v) >= 2
                        and isinstance(raw_v[0], (list, tuple)) and len(raw_v[0]) >= 2
                        and isinstance(raw_v[1], (list, tuple)) and len(raw_v[1]) >= 2):
                    continue
                orig_r, dest_r = (str(raw_v[0][0] or ""), bool(raw_v[0][1])), (str(raw_v[1][0] or ""), bool(raw_v[1][1]))
                if not orig_r[0] or not dest_r[0] or (r not in u_roles and not cp._same_route_dest(orig_r, act_r)):
                    continue
                cap_p = (None if raw_v[2] is None else str(raw_v[2])) if len(raw_v) >= 3 else None
                if cap_p is not None and cp.pin_is_excluded(r, dest_r, cap_p, cp.carried_ignored_slot(ctx, r, reconcile=False)):
                    cap_p = None
                hd_dst[r] = (orig_r, dest_r, cap_p) if len(raw_v) >= 3 else (orig_r, dest_r)
        # Phase 2 & 3: Stage all unsettled waits, then reconcile canonical state once
        if isinstance(unsettled_items := saved.get("__unsettled_waits__"), list) and unsettled_items:
            bucket = (ctx._unsettled_wait_exits if isinstance(getattr(ctx, "_unsettled_wait_exits", None), dict)
                      else setattr(ctx, "_unsettled_wait_exits", {}) or ctx._unsettled_wait_exits)
            for entry in unsettled_items:
                if isinstance(entry, Mapping) and entry.get("wait_id"):
                    bucket[str(entry["wait_id"])] = {
                        **dict(entry), "_restored": True,
                        **({"helper_call_id": ""} if not entry.get("round_wake", True) else {}),
                    }
            if reconcile:
                cp._reconcile_staged_unsettled(ctx, waiter=waiter)


def serialize_waiter_exclusions(waiter: Any) -> dict:
    from collections.abc import Mapping
    from ouroboros import compatible_profiles as cp

    if waiter is None:
        return {}
    with cp._reconcile_lock(waiter):
        if (ctx := getattr(waiter, "tool_context", None)) is not None:
            return serialize_carried_excluded_pins(ctx, waiter=waiter)
        out = dict(p) if isinstance(p := getattr(waiter, "_pending_carried_excluded_pins", None), Mapping) and p else {}
        seen_w = {str(v.get("wait_id") or i): dict(v) for i, v in enumerate(out.get("__unsettled_waits__") or ())
                  if isinstance(v, Mapping) and v.get("from_settings")}
        for wid, v in list((getattr(waiter, "_unsettled_wait_exits", None) or {}).items()):
            if isinstance(v, Mapping) and v.get("from_settings") and not v.get("_consumed"):
                seen_w.setdefault(str(v.get("wait_id") or wid), dict(v))
        return {**out, "__unsettled_waits__": list(seen_w.values())} if seen_w else out


def restore_waiter_exclusions(waiter: Any, saved: Any) -> None:
    from collections.abc import Mapping
    from ouroboros import compatible_profiles as cp

    if not isinstance(saved, Mapping) or not saved or waiter is None:
        return
    with cp._reconcile_lock(waiter):
        if (ctx := getattr(waiter, "tool_context", None)) is not None:
            restore_carried_excluded_pins(ctx, saved, waiter=waiter)
        else:
            waiter._pending_carried_excluded_pins = dict(saved)


def isolate_preview_exclusions(preview: Any, ctx: Any, state: Any) -> None:
    from collections.abc import Mapping
    from ouroboros import compatible_profiles as cp

    with cp._reconcile_lock(ctx):
        live_table = getattr(ctx, "_carried_excluded_pins", None)
        live_unsettled = getattr(ctx, "_unsettled_wait_exits", None)
        waiter = cp._reconcile_waiter(ctx)
        preview._carried_excluded_pins = dict(live_table) if isinstance(live_table, dict) else {}
        if isinstance(hd := getattr(ctx, "_handover_dest", None), dict):
            preview._handover_dest = dict(hd)
        if getattr(ctx, "_adopted_fallback_pin", None) is not None:
            preview._adopted_fallback_pin = ctx._adopted_fallback_pin
        preview._carried_role_exclusions = dict(rex) if isinstance(rex := getattr(ctx, "_carried_role_exclusions", None), dict) else {}
        preview._pruned_fallback_exclusions = dict(cp._pruned_map(ctx))
        preview._pruned_wait_keys = set(getattr(ctx, "_pruned_wait_keys", None) or ())
        preview._carried_key_gen = dict(kgen) if isinstance(kgen := getattr(ctx, "_carried_key_gen", None), dict) else {}
        preview._helper_slot_meta = ({k: (dict(v) if isinstance(v, dict) else v) for k, v in smeta.items()}
                                     if isinstance(smeta := getattr(ctx, "_helper_slot_meta", None), dict) else {})
        preview._unsettled_busy_entries = ({
            k: ([dict(it) if isinstance(it, Mapping) else it for it in v] if isinstance(v, list) else v)
            for k, v in ube.items()
        } if isinstance(ube := getattr(ctx, "_unsettled_busy_entries", None), dict) else {})
        preview._carried_gen = int(getattr(ctx, "_carried_gen", 0) or 0)
        w_unsettled = getattr(waiter, "_unsettled_wait_exits", None) if waiter is not None else None
        preview._unsettled_wait_exits = {
            k: (dict(v) if isinstance(v, Mapping) else v)
            for src in (w_unsettled, live_unsettled) if isinstance(src, dict) for k, v in src.items()
        }
        pending = (dict(p) if isinstance(p := (getattr(waiter, "_pending_carried_excluded_pins", None)
                                              if waiter is not None else None), Mapping) and p else None)
    if waiter is not None and callable(getattr(waiter, "read_rows", None)) and hasattr(preview, "model_wait_context"):
        preview.model_wait_context.read_rows = waiter.read_rows
    if pending:
        restore_carried_excluded_pins(preview, pending)
    restore_route_exclusions(preview, state)


def mark_consumed_unsettled_waits(ctx: Any, role: str = "", *, helper: bool = False, route: tuple | None = None,
                                  max_gen: int | None = None, owner_id: str = "", exclude_owners: Any = ()) -> None:
    from ouroboros import compatible_profiles as cp

    if ctx is None:
        return
    w = cp._reconcile_waiter(ctx)
    for bucket in (getattr(w, "_unsettled_wait_exits", None) if w is not None else None,
                   getattr(ctx, "_unsettled_wait_exits", None)):
        if not isinstance(bucket, dict):
            continue
        for wid, meta in list(bucket.items()):
            if not isinstance(meta, dict) or meta.get("_consumed") or bool(meta.get("round_wake", True)) == helper:
                continue
            if role and str(meta.get("role") or "") != role:
                continue
            if helper:
                if route is not None:
                    raw_r = meta.get("route") or ("", False)
                    if not cp._same_route_dest((str(raw_r[0] or ""), bool(raw_r[1])), route):
                        continue
                m_oid = str(meta.get("helper_call_id") or "")
                m_gen = 0 if meta.get("_restored") else int(meta.get("gen") or 0)
                if owner_id:
                    if m_oid != owner_id or (max_gen is not None and m_gen > max_gen):
                        continue
                elif max_gen is not None and (m_gen > max_gen or (m_oid and m_oid in exclude_owners)):
                    continue
            meta["_consumed"] = True
            cp._drop_busy_wait(w, wid)
            cp._drop_busy_wait(ctx, wid)


def restore_route_exclusions(ctx: Any, state: Any) -> None:
    from collections.abc import Mapping

    if ctx is None or not isinstance(state, Mapping):
        return
    saved_task, cur_task = str(state.get("task_id") or ""), str(getattr(ctx, "task_id", "") or "")
    if saved_task and cur_task and saved_task != cur_task:
        return
    if raw := (state.get("carried_excluded_pins") or (state.get("model_wait") or {}).get("carried_excluded_pins")):
        restore_carried_excluded_pins(ctx, raw)


def resolve_wait_exit(waiter: Any, wait_id: str, row: dict, role: str, from_settings: bool, kwargs: dict,
                      account_intent: str, ignored_slot: tuple, resolution: str, *, round_wake: bool) -> Any:
    """Capture canonical unapplied exclusions on wait exit; on persistent StoreBusy owe deferred settlement."""
    from collections.abc import Mapping
    import copy
    import pathlib
    import time
    import weakref
    from ouroboros import compatible_profiles as cp, custody_owed, llm_route_options
    from ouroboros.store import StoreBusy
    from ouroboros.utils import utc_now_iso

    local_excluded = (llm_route_options.reconcile_exclusion(role, row, ignored_slot)
                      if from_settings and resolution != "model_switched" else ())
    row.pop("_resolved_prior", None)
    prev = kwargs.get("model_account_override")
    root_str = str(getattr(waiter, "canonical_root", "") or getattr(waiter, "drive_root", "") or "")
    task_id = str(getattr(waiter, "task_id", "") or "")
    with cp._reconcile_lock(waiter):
        tctx_r = getattr(waiter, "tool_context", None)
        gen_r = (int(getattr(tctx_r, "_carried_gen", 0) or 0) + 1) if tctx_r is not None else 0
        if tctx_r is not None:
            tctx_r._carried_gen = gen_r
    unsettled_meta = {
        "wait_id": wait_id, "role": role,
        "route": [str(kwargs.get("model") or ""), bool(kwargs.get("use_local"))],
        "account_intent": str(account_intent or ""),
        "from_settings": bool(from_settings and resolution != "model_switched"),
        "restore_none": bool(prev is None or getattr(prev, "restore_none", False)),
        "resolution": resolution, "updated_at": "", "round_wake": bool(round_wake),
        "helper_call_id": (st["id"] if not round_wake and isinstance(st := cp._HELPER_CALL_KEYS.get(), Mapping) else ""),
        "gen": gen_r, "drive_root": root_str, "task_id": task_id,
    }
    if from_settings and resolution != "model_switched":
        if local_excluded:
            llm_route_options.carry_wait_exclusion(waiter, role, True, kwargs, account_intent, local_excluded, round_wake=round_wake)
        with waiter.lock:
            (waiter._unsettled_wait_exits if isinstance(getattr(waiter, "_unsettled_wait_exits", None), dict)
             else setattr(waiter, "_unsettled_wait_exits", {}) or waiter._unsettled_wait_exits)[wait_id] = unsettled_meta
    res, settled = None, False
    for attempt in range(5):
        try:
            res, settled = waiter._publish(row, resolution=resolution), True
            break
        except StoreBusy:
            if attempt < 4:
                time.sleep(0.01)
    if not settled:
        if from_settings and resolution != "model_switched":
            eff, busy = llm_route_options._effective_ignored_slot(waiter, wait_id, role, local_excluded, from_settings=True)
            if excluded := (local_excluded if busy else cp.merge_exclusions(eff, local_excluded)):
                llm_route_options.carry_wait_exclusion(waiter, role, True, kwargs, account_intent, excluded, round_wake=round_wake)
        waiter.quota_leave(wait_id, str(row.get("_slot_id") or ""))
        resolved_at = utc_now_iso()
        stopped_clock = {**waiter.quota_clock_snapshot(), "active": False}
        unsettled_meta["updated_at"] = resolved_at
        with waiter.lock:
            row["state"], row["resolution"], row["updated_at"] = "resolved", resolution, resolved_at
            unsettled = (waiter._unsettled_wait_exits if isinstance(getattr(waiter, "_unsettled_wait_exits", None), dict)
                         else setattr(waiter, "_unsettled_wait_exits", {}) or waiter._unsettled_wait_exits)
            unsettled[wait_id], min_rev = unsettled_meta, int(waiter.revision)
        attempt_v, owner_id_v, waiter_ref = getattr(waiter, "attempt", None), str(getattr(waiter, "owner_id", "") or ""), weakref.ref(waiter)
        route_kw = {
            "model": str(kwargs.get("model") or ""), "use_local": bool(kwargs.get("use_local")), "model_role": role,
            "model_account_override": (None if prev is None else cp.settings_pin(
                str(prev), getattr(prev, "settings_binding", None), restore_none=bool(getattr(prev, "restore_none", False)))),
        }
        pending_event: list[dict | None] = [None]
        settled_done = [False]
        captured: list[tuple[dict, tuple]] = []

        def _deliver_event(ev: dict) -> None:
            if (eq := getattr(waiter_ref(), "event_queue", None)) is not None:
                eq.put(ev)
            elif root_str:
                from ouroboros import dialogue_store
                dialogue_store.append_quietly(pathlib.Path(root_str), "progress", ev)

        def _mark_resolved(previous):
            prior, live_w = (previous or {}), waiter_ref()
            owns = (live_w._owns_wait(prior) if live_w is not None
                    else (prior.get("task_attempt") == attempt_v and str(prior.get("model_wait_owner_id") or "") == owner_id_v))
            if not prior or not owns or prior.get("state") != "waiting":
                return None
            late_ex = cp._row_unapplied_exclusion(role, prior, wait_id=wait_id) if from_settings and resolution != "model_switched" else ()
            captured.append((copy.deepcopy(prior), late_ex))
            rev_base = max(min_rev, int(prior.get("revision") or 0), int(getattr(live_w, "revision", 0) or 0) if live_w is not None else 0)
            value = {
                **prior, "state": "resolved", "resolution": resolution, "requires_owner_action": False,
                "updated_at": resolved_at, "revision": rev_base + 1,
                **({"_unapplied_exclusion": cp._serialize_slot_list(late_ex),
                    "_unapplied_exclusion_prov": cp._ser_prov(late_ex)} if late_ex else {}),
            }
            value.pop("pending_action", None)
            value.pop("_mail_write_unconfirmed", None)
            return value

        def _settle_canonical() -> None:
            if pending_event[0] is not None:
                _deliver_event(pending_event[0])
                pending_event[0] = None
                return
            if settled_done[0]:
                return
            captured.clear()
            pre_w = waiter_ref()
            if pre_w is not None:
                with cp._reconcile_lock(pre_w):
                    (pre_w._settling_wait_ids if isinstance(getattr(pre_w, "_settling_wait_ids", None), set)
                     else setattr(pre_w, "_settling_wait_ids", set()) or pre_w._settling_wait_ids).add(wait_id)
            try:
                if pre_w is not None:
                    stored = pre_w.mutate_row(wait_id, _mark_resolved)
                elif root_str and task_id:
                    from ouroboros.model_wait import mutate_wait
                    stored = mutate_wait(pathlib.Path(root_str), task_id, wait_id, _mark_resolved)
                else:
                    stored = None
                if (live_waiter := waiter_ref()) is not None:
                    tok = cp._HELPER_CALL_KEYS.set(None)
                    try:
                        with cp._reconcile_lock(live_waiter):
                            staged_m = ((getattr(live_waiter, "_unsettled_wait_exits", None) or {}).get(wait_id)
                                        or (getattr(getattr(live_waiter, "tool_context", None), "_unsettled_wait_exits", None) or {}).get(wait_id))
                            if isinstance(staged_m, Mapping) and not staged_m.get("_consumed"):
                                settled_ex = (captured[-1][1] if captured else (
                                    cp._row_unapplied_exclusion(role, stored, wait_id=wait_id)
                                    if from_settings and resolution != "model_switched" else ()))
                                if settled_ex:
                                    llm_route_options.carry_wait_exclusion(
                                        live_waiter, role, True, route_kw, account_intent, settled_ex,
                                        round_wake=round_wake, owner_id=unsettled_meta["helper_call_id"],
                                        fixed_gen=(gen_r if gen_r > 0 else None),
                                    )
                            with live_waiter.lock:
                                if isinstance(stored, Mapping) and int(stored.get("revision") or 0) > live_waiter.revision:
                                    live_waiter.revision = int(stored["revision"])
                                if isinstance(stored, Mapping) and wait_id in getattr(live_waiter, "waits", {}):
                                    live_waiter.waits[wait_id].update(stored)
                                (getattr(live_waiter, "_unsettled_wait_exits", None) or {}).pop(wait_id, None)
                                (getattr(getattr(live_waiter, "tool_context", None), "_unsettled_wait_exits", None) or {}).pop(wait_id, None)
                                cp._drop_busy_wait(live_waiter, wait_id)
                                cp._drop_busy_wait(getattr(live_waiter, "tool_context", None), wait_id)
                                (getattr(live_waiter, "_settling_wait_ids", None) or set()).discard(wait_id)
                                lctx = getattr(live_waiter, "tool_context", None)
                                if (lctx is not None and isinstance(hd_s := getattr(lctx, "_handover_dest", None), dict)
                                        and isinstance(hd_v := hd_s.get(role), tuple) and len(hd_v) >= 2
                                        and not cp._has_staged_unsettled_wait(lctx, role, waiter=live_waiter)
                                        and role not in (getattr(lctx, "_unsettled_busy_entries", None) or {})
                                        and not cp._same_route_dest((str(getattr(lctx, "active_model", "") or ""), bool(getattr(lctx, "active_use_local", False))), hd_v[0])):
                                    hd_s.pop(role, None)
                                clock = live_waiter.quota_clock_snapshot()
                                clock["revision"] = max(int(clock.get("revision") or 0), int((stored or {}).get("revision") or 0))
                    finally:
                        cp._HELPER_CALL_KEYS.reset(tok)
                else:
                    clock = {**stopped_clock, "revision": max(int(stopped_clock.get("revision") or 0), int((stored or {}).get("revision") or 0)),
                             "observed_at": time.time(), "active": False}
            finally:
                if (fin_w := waiter_ref() or pre_w) is not None:
                    with cp._reconcile_lock(fin_w):
                        (getattr(fin_w, "_settling_wait_ids", None) or set()).discard(wait_id)
            settled_done[0] = True
            if captured and isinstance(stored, Mapping):
                pending_event[0] = {
                    "type": "task_model_wait", "ts": utc_now_iso(), "task_id": task_id,
                    **{k: copy.deepcopy(v) for k, v in stored.items() if not k.startswith("_")},
                    "quota_clock": clock, "is_progress": False,
                }
                _deliver_event(pending_event[0])
                pending_event[0] = None

        custody_owed.owe(("model_wait_exit", root_str, task_id, wait_id), _settle_canonical, label=f"model_wait_exit:{wait_id}")
        return None
    prior = row.pop("_resolved_prior", None)
    with cp._reconcile_lock(waiter):
        staged_s = ((getattr(waiter, "_unsettled_wait_exits", None) or {}).get(wait_id)
                    or (getattr(getattr(waiter, "tool_context", None), "_unsettled_wait_exits", None) or {}).get(wait_id))
        if isinstance(staged_s, Mapping) and not staged_s.get("_consumed") and from_settings and resolution != "model_switched":
            if (canonical := (prior if isinstance(prior, Mapping) else (res if isinstance(res, Mapping) else None))) is not None:
                excluded = cp.merge_exclusions(cp._row_unapplied_exclusion(role, canonical, wait_id=wait_id), local_excluded)
            else:
                eff, busy = llm_route_options._effective_ignored_slot(waiter, wait_id, role, local_excluded, from_settings=True)
                excluded = local_excluded if busy else cp.merge_exclusions(eff, local_excluded)
            if excluded:
                llm_route_options.carry_wait_exclusion(
                    waiter, role, True, kwargs, account_intent, excluded,
                    round_wake=round_wake, fixed_gen=(gen_r if gen_r > 0 else None),
                )
        (getattr(waiter, "_unsettled_wait_exits", None) or {}).pop(wait_id, None)
        cp._drop_busy_wait(waiter, wait_id)
        cp._drop_busy_wait(getattr(waiter, "tool_context", None), wait_id)
    return res


def validate_wait_entry_fallback(waiter: Any, role: str, watched_role: str, kwargs: dict,
                                 watch_state: Mapping[str, Any], from_settings: bool,
                                 account_intent: str, ignored_slot: tuple, error: Exception, *,
                                 round_wake: bool, fresh: bool = False) -> None:
    """Abort a fallback or returning-primary wait before publishing a card if wait-entry already observed a move."""
    from ouroboros import compatible_profiles as cp, llm_route_options
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, live_route_scope, wait_watch_change

    if not watched_role.startswith("fallback:"):
        ctx_p = getattr(waiter, "tool_context", None)
        acting_p = cp.is_acting_round_call(role, round_wake=round_wake)
        check_ptf = (round_wake and from_settings and ctx_p is not None
                     and getattr(ctx_p, "_primary_trial_follows", None)
                     and watched_role not in (getattr(waiter, "overrides", None) or {}))
        if fresh or check_ptf:
            eff_ig = cp.merge_exclusions(
                ignored_slot, cp.carried_ignored_slot(ctx_p, watched_role, acting=acting_p, reconcile=False) if (from_settings and ctx_p is not None) else ())
            with live_route_scope():
                passive, rebind = wait_watch_change(waiter, watch_state, ignored_slot=eff_ig)
            if passive == ROUTE_MOVED_WAKE:
                if from_settings or eff_ig:
                    llm_route_options.carry_wait_exclusion(
                        waiter, role, from_settings, kwargs, account_intent, eff_ig,
                        round_wake=round_wake, watched_role=watched_role)
                exc = ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role, cause=error)
                if rebind is not None:
                    exc.helper_rebind = rebind
                raise exc
        return
    if (cp.is_acting_forced_call() or watched_role in (getattr(waiter, "overrides", None) or {})
            or not watched_role.partition(":")[2].isdigit()):
        return
    if (not fresh and not ignored_slot
            and getattr(kwargs.get("model_account_override"), "settings_binding", None) is None
            and getattr(error, "_settings_binding", None) is None
            and getattr(error, "model_role_route", None) is None):
        return
    with live_route_scope():
        row = llm_route_options._fallback_watch_row(watched_role, None if fresh else watch_state.get("fallback_entry"))
    ctx = getattr(waiter, "tool_context", None)
    acting = cp.is_acting_round_call(role, round_wake=round_wake)
    lock = cp._reconcile_lock(waiter if waiter is not None else ctx) if ctx is not None else contextlib.nullcontext()
    with lock:
        pruned_before = dict(cp._pruned_map(ctx)) if ctx is not None else {}
        if from_settings and ctx is not None:
            cp._carried_table(ctx, reconcile=False, waiter=waiter)
            cp._reconcile_staged_unsettled(ctx, waiter=waiter)
            ignored_slot = cp.merge_exclusions(
                ignored_slot, cp.carried_ignored_slot(ctx, watched_role, acting=acting, reconcile=False))
        newly_pruned = ctx is not None and cp._pruned_map(ctx) != pruned_before
        if fresh:
            with live_route_scope():
                if wait_watch_change(waiter, watch_state, ignored_slot=ignored_slot)[0] == ROUTE_MOVED_WAKE:
                    llm_route_options.carry_wait_exclusion(
                        waiter, role, from_settings, kwargs, account_intent, ignored_slot,
                        round_wake=round_wake, prune_row=row, watched_role=watched_role, reconcile=False)
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role, cause=error)
        if (cp.is_adopted_fallback(ctx, role, kwargs["model"], bool(kwargs.get("use_local")))
                and not newly_pruned
                and not llm_route_options._invalidated_fallback_exclusion(watched_role, row, ignored_slot)):
            return
        route_pair = (str(kwargs["model"] or ""), bool(kwargs.get("use_local")))
        if row is not None and (
                (cp._same_route_dest(row[0], route_pair) and (row[0][2] == account_intent if fresh else (not ignored_slot or row[0][2] == account_intent)))
                or llm_route_options._fallback_row_excluded(watched_role, row, ignored_slot)):
            return
        llm_route_options.carry_wait_exclusion(
            waiter, role, from_settings, kwargs, account_intent, ignored_slot,
            round_wake=round_wake, prune_row=row, watched_role=watched_role, reconcile=False)
        exc = ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role, cause=error)
        if not round_wake and row is not None:
            exc.helper_rebind = row[0]  # a helper's walk stays scoped: the waitable wrapper rebinds the call onto the moved slot
        raise exc


def capture_vision_slot_options(vlm_model: str, *, requested_model: str = "",
                                waiter: Any = None) -> dict[str, Any]:
    """Capture Vision's Settings slot provenance in the same ``live_route_scope`` as model selection."""
    from ouroboros.compatible_profiles import _rewrap_pin, _same_route_dest, settings_pin
    from ouroboros.llm_route_options import route_projection_pin
    from ouroboros.model_slots import kept_route_binding, route_binding
    from ouroboros.model_wait import current_model_wait
    from ouroboros.provider_models import provider_for_model
    from ouroboros.route_choice import _slot_role_binding

    if not vlm_model:
        return {}
    wait = waiter if waiter is not None else current_model_wait()
    if wait is not None and "vision" in (wait.overrides or {}):
        return {}
    explicit_req = bool(str(requested_model or "").strip())
    slot = _slot_role_binding("vision")
    from_vision_slot = (not explicit_req) and bool(slot and _same_route_dest(slot, (vlm_model, False)))
    follow = from_vision_slot
    base_opts: dict[str, Any] = {} if follow else {"follow_settings_slot": False}
    if provider_for_model(vlm_model, use_local=False) != "claudexor":
        if from_vision_slot:
            return {**base_opts, "model_account_override": settings_pin(
                "", (vlm_model, False, ""), restore_none=True, follow_settings=True, acting_pin=False)}
        return base_opts
    if not from_vision_slot and not kept_route_binding(vlm_model, False, "vision"):
        try:
            route_binding(vlm_model, False, "vision")
        except Exception as exc:
            if type(exc).__name__ != "ConnectionUnavailable":
                raise
            return {**base_opts, "model_account_override": settings_pin(
                "", (vlm_model, False, ""), restore_none=True, follow_settings=False, acting_pin=False,
                incompatible_reason=str(getattr(exc, "reason", "") or "account_pinned_on_another_engine"))}
        return base_opts
    if wait is not None:
        pin, origin = route_projection_pin(
            wait, "vision", vlm_model, False, None, round_wake=False, follow_settings=follow)
        if getattr(pin, "settings_binding", None) is not None or getattr(pin, "unsettled_provisional", False):
            if getattr(pin, "follow_settings", True) != follow:
                pin = _rewrap_pin(pin, getattr(pin, "ignored_slot", ()), follow=follow)
            return {**base_opts, "model_account_override": pin}
        return {**base_opts, "model_account_override": settings_pin(
            pin, origin or (slot if from_vision_slot else (vlm_model, False, str(pin or ""))),
            restore_none=True, follow_settings=follow, acting_pin=False)}
    bound = slot if from_vision_slot else kept_route_binding(vlm_model, False, "vision")
    if bound:
        return {**base_opts, "model_account_override": settings_pin(
            bound[2], bound, restore_none=True, follow_settings=follow, acting_pin=False)}
    return base_opts
