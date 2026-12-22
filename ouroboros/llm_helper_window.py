"""Reply allowance at the final JSON candidate, with route-bound helper calibration.

Main carries its measured context; standalone chat helpers read cached route facts.
The pure Nano/Low/Max formula remains in context_budget.
"""
from __future__ import annotations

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
