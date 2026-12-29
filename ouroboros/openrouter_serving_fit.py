"""How well one OpenRouter endpoint pool serves one send (#4951).

The send-time check behind ``openrouter_routing.compose_openrouter_routing_for_dispatch``: a mind layer's pool, read
from the cached endpoint catalogue the send's composition already holds, against the owner's route for the same
request (its counted input, the reply its send would carry, the fields it sends). OpenRouter filters endpoints by
context length and the requested reply before order and fallbacks (Probe P-R3) and, by default, routes a sent
``tools``, ``response_format`` or ``verbosity`` only to the endpoints that support it when some do; when none does,
the model still serves the request and drops the field (provider selection, "Parameter preferences"). Facts only:
nothing is fetched or ranked here, and an owner layer is never judged.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Set, Tuple

from ouroboros.openrouter_routing import admitted_endpoints

# OpenRouter's default parameter preferences: fields it routes only to endpoints that support them, when some do.
_PREFERRED_PARAMETERS = frozenset({"tools", "response_format", "verbosity"})
# The ordinary Chat fields present before any optional parameters or wire recovery (llm_openai_compatible).
ORDINARY_CHAT_PARAMETERS = frozenset({"reasoning", "max_tokens"})
_MATCHED_PARAMETERS = ORDINARY_CHAT_PARAMETERS | _PREFERRED_PARAMETERS | {"temperature", "tool_choice"}
ReplyFor = Callable[[Mapping[str, Any], int, Callable[..., int]], int]


class PoolReply(NamedTuple):
    fitted: int  # -1: no estimated fit; -2: known empty pool
    wire: int  # the fitted offer, or a best-effort send when none fits the estimate


def request_parameters(payload: Mapping[str, Any]) -> frozenset:
    """Fields ``require_parameters`` matches, from the Chat body and the SDK's extra body."""
    extra = payload.get("extra_body")
    return _MATCHED_PARAMETERS.intersection(payload.keys() | (extra.keys() if isinstance(extra, Mapping) else set()))


def preferred_endpoints(admitted: Mapping[str, Any], parameters: frozenset) -> Tuple[Dict[str, Any], Set[str], Set[str]]:
    """Where OpenRouter's default parameter preference routes one request among ``admitted`` endpoints.

    For each sent preferred field some endpoint lists in its catalogued ``supported_parameters``, only the endpoints
    that list it, or list nothing (unknown support), stay. Returns that pool, the fields it honours (an endpoint lists
    them) and the fields it provably drops (every endpoint states a list without them)."""
    pool, honours, drops = dict(admitted), set(), set()
    for name in sorted(_PREFERRED_PARAMETERS.intersection(parameters)):
        lists = {tag: listed for tag, row in pool.items()
                 if isinstance(listed := (getattr(row, "source", {}) or {}).get("supported_parameters"), list) and listed}
        if any(name in listed for listed in lists.values()):
            honours.add(name)
            pool = {tag: row for tag, row in pool.items() if tag not in lists or name in lists[tag]}
        elif pool and len(lists) == len(pool):
            drops.add(name)
    return pool, honours, drops


def offer_endpoints(catalog: Any, routing: Any, *, processing_mode: str, model: str,
                    parameters: frozenset, unproven: bool,
                    prompt_tokens: int = 0) -> Optional[Tuple[Dict[str, Any], Set[str], Set[str]]]:
    """The admitted tier and provider pool, with the request's own parameter preferences applied."""
    admitted = admitted_endpoints(catalog, routing, processing_mode=processing_mode, model=model,
                                  parameters=parameters, unproven=unproven, prompt_tokens=prompt_tokens)
    return None if admitted is None else preferred_endpoints(admitted, parameters)


def send_window_check(catalog: Any, model: str, request_input: Optional[Callable[[], int]], reply_tokens: int,
                      processing_mode: str, parameters: frozenset = frozenset(),
                      reply_for: Optional[ReplyFor] = None) -> Optional[Callable[..., tuple]]:
    """``serving_shortfall`` bound to one send: its input counted once (``request_input``, as the send's own reply
    allowance counts it: ``llm_helper_window.wire_input_counts``), and only when a candidate pool needs it. A
    projection without a request sends nothing: no check."""
    if request_input is None:
        return None
    counted = functools.cache(request_input)

    def check(routing: Mapping[str, Any], baseline: Mapping[str, Any]) -> tuple:
        return serving_shortfall(catalog, routing, baseline, counted, reply_tokens, reply_for=reply_for,
                                 processing_mode=processing_mode, model=model, parameters=parameters)
    return check


def comparison_fields(target, messages, tools, reply, parameters, *, counts=None):
    """Arguments for a routing comparison. A finalized Chat send supplies its one clocked wire count."""
    from ouroboros.llm_helper_window import routing_input_counts, wire_reply_ceiling
    from ouroboros.response_limits import response_limit_for_target

    if not messages:
        return {}
    counted = counts or functools.cache(lambda: routing_input_counts(target, messages, tools))
    limit = functools.cache(lambda: response_limit_for_target(target))
    return dict(request_input=lambda: counted()[1], reply_tokens=reply, request_parameters=parameters,
                reply_for=(lambda routing, _need, offer: wire_reply_ceiling(
                    reply, limit(), target, routing, input_counts=counted, endpoint_offer=offer)) if reply else None)


def dispatch_tariff(target, payload):
    """The one endpoint lookup already owed by a raised, explicitly tiered Chat reservation. Others stay cache-only here."""
    from ouroboros.context_budget import MAIN_REPLY_CEILING_TOKENS
    from ouroboros.usage_accounting import current_physical_attempt_context

    if (target.get("provider") != "openrouter" or type(payload.get("max_tokens")) is not int
            or payload["max_tokens"] <= MAIN_REPLY_CEILING_TOKENS or current_physical_attempt_context() is None):
        return None
    from ouroboros.llm_pricing import openrouter_endpoint_slug
    from ouroboros.pricing import _POOL_MODES, _read_endpoint_catalog
    from ouroboros.transport_custody import (carries_add_on_charge, carries_nontext_output,
                                            provider_reported_cost_only, submitted_processing_mode)

    model = str(target.get("usage_model") or target.get("resolved_model") or payload.get("model") or "")
    if (submitted_processing_mode(target, payload) not in _POOL_MODES or provider_reported_cost_only(target)
            or not openrouter_endpoint_slug(model) or carries_add_on_charge(payload) or carries_nontext_output(payload)):
        return None

    return _read_endpoint_catalog(model, allow_live_fetch=True)


def reply_offer(endpoints: Mapping[str, Any], need: int, reply: int, *,
                room: Optional[Callable[[int, int], int]] = None) -> PoolReply:
    """The largest sized reply that fits one endpoint by the request's input estimate.

    Main's explicit-max path supplies ``room``: cap first, then apply the mode's floor and slack. The
    raw remainder cannot lower that result into a fitted offer. If none fits, dispatch still tries the
    intact input at no more than Auto and the smallest sized allowance, so losing the last short
    endpoint to the estimate does not raise the reply. Without ``room``, keep the legacy capacity
    comparison (Auto and helpers), which does not set the wire allowance.
    """
    from ouroboros.context_budget import MAIN_REPLY_CEILING_TOKENS

    best = -1 if endpoints else -2
    fallback = min(reply, MAIN_REPLY_CEILING_TOKENS)
    for row in endpoints.values():
        source = getattr(row, "source", {}) or {}
        prompt, total, out = (source.get(key) if type(source.get(key)) is int and source[key] > 0 else 0
                              for key in ("max_prompt_tokens", "context_length", "max_completion_tokens"))
        cap = min(reply, out or reply, total or reply)
        remaining = total - need if total else cap
        if room is None:
            sized = min(cap, remaining)
        else:
            sized = room(cap, total) if total else cap
            fallback = min(fallback, sized)
        if (not prompt or need <= prompt) and (not total or 0 < remaining and sized <= remaining):
            best = max(best, sized)
    return PoolReply(best, best if best >= 0 else fallback)


def reask_has_room(target, payload, catalog, routing, size, reply) -> bool:
    """A provider name may select several endpoints. Every possible destination must hold this send."""
    from ouroboros.response_limits import _public_openrouter_target
    from ouroboros.transport_custody import submitted_processing_mode

    if not _public_openrouter_target(target) or not routing.get("only"):
        return False
    pool = offer_endpoints(catalog, routing, unproven=True, prompt_tokens=size,
                           model=str(target.get("usage_model") or target.get("resolved_model") or ""),
                           processing_mode=submitted_processing_mode(target, payload), parameters=request_parameters(payload))
    return bool(pool and pool[0]) and all(
        type(limit := (getattr(row, "source", {}) or {}).get("context_length")) is int and limit >= size + reply
        and reply_offer({tag: row}, size, reply).fitted >= reply for tag, row in pool[0].items())


def adds_room_after_refusal(target, payload, baseline, size, reply) -> bool:
    """Can dropping the mind's choice admit an endpoint that holds this measured request?"""
    from ouroboros.pricing import _read_endpoint_catalog
    from ouroboros.response_limits import _public_openrouter_target
    from ouroboros.transport_custody import sealed_provider_routing, submitted_processing_mode

    if not _public_openrouter_target(target):
        return False
    model = str(target.get("usage_model") or target.get("resolved_model") or "")
    catalog = _read_endpoint_catalog(model, allow_live_fetch=False)
    fields = dict(model=model, processing_mode=submitted_processing_mode(target, payload),
                  parameters=request_parameters(payload), prompt_tokens=size)
    owner = offer_endpoints(catalog, baseline, unproven=False, **fields)
    tried = offer_endpoints(catalog, sealed_provider_routing(payload), unproven=True, **fields)
    if not owner or not tried:
        return False
    # An undeclared window permits a first send, but proves no gain after a measured refusal.
    added = {tag: row for tag, row in owner[0].items() if tag not in tried[0]
             and type(window := (getattr(row, "source", {}) or {}).get("context_length")) is int and window > 0}
    return reply_offer(added, size, reply).fitted >= reply


def serving_shortfall(catalog: Any, routing: Any, baseline: Any, input_tokens: Callable[[], int], reply_tokens: int = 0,
                      *, reply_for: Optional[ReplyFor] = None, processing_mode: str = "",
                      model: str = "", parameters: frozenset = frozenset()) -> tuple:
    """Why the pool ``routing`` admits serves one request worse than ``baseline``'s (the same send without the mind's
    layer), as ``(code, message)``; ``("", "")`` when it serves it as well or nothing proves otherwise.

    Each pool is the endpoints its routing admits (``admitted_endpoints``: a ``require_parameters`` filter matches
    every sent field) where the parameter preference sends this request (``preferred_endpoints``). A field the
    baseline's pool takes and every endpoint of this pool lists without is ``parameter_ignored``. The reply compared
    is what each pool could carry for the same original request (``reply_for``,
    ``llm_helper_window.wire_reply_ceiling``). An endpoint serves when ``max_prompt_tokens`` holds the input,
    ``max_completion_tokens`` the reply and ``context_length`` both; an undeclared limit bounds nothing.
    A best-effort send proves no fit, but does not erase a known field loss or empty pool.
    Without an established nonempty baseline pool, there is nothing to compare."""
    def offer(endpoints: Mapping[str, Any], layers: Any, reply: int) -> int:
        need = int(input_tokens())

        def fitted(cap: int, *, room=None) -> int:
            return reply_offer(endpoints, need, cap, room=room).fitted

        return reply_for(layers, need, fitted) if reply_for else fitted(reply)

    # Only Flex's price eligibility depends on prompt length. A missing/partial catalog proves nothing.
    from ouroboros.pricing import PartialEndpointCatalog, _POOL_MODES

    if not catalog or isinstance(catalog, PartialEndpointCatalog):
        return "", ""
    prompt = int(input_tokens()) if _POOL_MODES.get(processing_mode.lower()) == "economy" else 0
    fields = dict(processing_mode=processing_mode, model=model, parameters=parameters, prompt_tokens=prompt)
    owner = offer_endpoints(catalog, baseline, unproven=False, **fields)
    mind = offer_endpoints(catalog, routing, unproven=True, **fields)
    if owner is None or mind is None or not owner[0]:
        return "", ""
    lost = sorted(owner[1] & mind[2])
    if lost:
        return "parameter_ignored", (
            f"no endpoint this pool admits takes the send's {', '.join(lost)}, which OpenRouter would then drop, "
            f"while the pool without the mind's choice has one that does")
    if not mind[0]:
        return "empty_provider_pool", ("the endpoint catalogue shows no endpoint this pool admits, while the pool "
                                       "without the mind's choice has some")
    requested = max(0, int(reply_tokens or 0))
    wanted = offer(owner[0], baseline, requested)
    if wanted < 0:
        return "", ""
    served = offer(mind[0], routing, requested)
    if served >= wanted:
        return "", ""
    return "pool_window_too_small", (
        f"this pool can carry {f'at most {served:,}' if served >= 0 else 'no'} reply tokens beside about "
        f"{int(input_tokens()):,} input tokens (its endpoints' room and this send's own bound), where the pool "
        f"without the mind's choice carries {wanted:,}")
