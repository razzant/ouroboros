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
from typing import Any, Callable, Dict, Mapping, Optional, Set, Tuple

from ouroboros.openrouter_routing import admitted_endpoints

# OpenRouter's default parameter preferences: fields it routes only to endpoints that support them, when some do.
_PREFERRED_PARAMETERS = frozenset({"tools", "response_format", "verbosity"})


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


def send_window_check(catalog: Any, model: str, request_input: Optional[Callable[[], int]], reply_tokens: int,
                      processing_mode: str, parameters: frozenset = frozenset(),
                      reply_for: Optional[Callable[[Mapping[str, Any]], int]] = None) -> Optional[Callable[..., tuple]]:
    """``serving_shortfall`` bound to one send: its input counted once (``request_input``, as the send's own reply
    allowance counts it: ``llm_helper_window.wire_input_tokens``), and only when a candidate pool needs it. A
    projection without a request sends nothing: no check."""
    if request_input is None:
        return None
    counted = functools.cache(request_input)

    def check(routing: Mapping[str, Any], baseline: Mapping[str, Any]) -> tuple:
        return serving_shortfall(catalog, routing, baseline, counted, reply_tokens, reply_for=reply_for,
                                 processing_mode=processing_mode, model=model, parameters=parameters)
    return check


def serving_shortfall(catalog: Any, routing: Any, baseline: Any, input_tokens: Callable[[], int], reply_tokens: int = 0,
                      *, reply_for: Optional[Callable[[Mapping[str, Any]], int]] = None, processing_mode: str = "",
                      model: str = "", parameters: frozenset = frozenset()) -> tuple:
    """Why the pool ``routing`` admits serves one request worse than ``baseline``'s (the same send without the mind's
    layer), as ``(code, message)``; ``("", "")`` when it serves it as well or nothing proves otherwise.

    Each pool is the endpoints its routing admits (``admitted_endpoints``: a ``require_parameters`` filter matches
    every sent field) where the parameter preference sends this request (``preferred_endpoints``). A field the
    baseline's pool takes and every endpoint of this pool lists without is ``parameter_ignored``. The reply compared
    is the one the baseline could carry beside this input: the bound the send puts on it for that routing
    (``reply_for``, ``llm_helper_window.wire_reply_ceiling``: an owner or catalogue cap, or Main's own proof, is the
    comparison), bounded by the room its endpoints declare. An endpoint serves when ``max_prompt_tokens`` holds the
    input, ``max_completion_tokens`` the reply and ``context_length`` both; an undeclared limit bounds nothing. An
    incomplete catalog, or a baseline that serves nothing either, keeps the pool."""
    def pool(layers: Any, unproven: bool):
        admitted = admitted_endpoints(catalog, layers, processing_mode=processing_mode, model=model,
                                      parameters=parameters, unproven=unproven)
        return None if admitted is None else preferred_endpoints(admitted, parameters)

    def offer(endpoints: Mapping[str, Any], layers: Any, reply: int) -> int:
        """The largest reply one of ``endpoints`` carries beside the input: -1 when none holds it, -2 without any."""
        if not endpoints:
            return -2
        if reply_for is not None:
            reply = min(reply, reply_for(layers))
        need, best = int(input_tokens()), -1
        for row in endpoints.values():
            source = getattr(row, "source", {}) or {}
            prompt, total, out = (source.get(key) if type(source.get(key)) is int and source[key] > 0 else 0
                                  for key in ("max_prompt_tokens", "context_length", "max_completion_tokens"))
            if (prompt and need > prompt) or (total and need >= total):
                continue  # this endpoint cannot hold the input
            best = max(best, min(reply, out or reply, total - need if total else reply))
        return best

    owner, mind = pool(baseline, False), pool(routing, True)
    if owner is None or mind is None:
        return "", ""
    wanted = offer(owner[0], baseline, max(0, int(reply_tokens or 0)))
    if wanted < 0:
        return "", ""
    lost = sorted(owner[1] & mind[2])
    if lost:
        return "parameter_ignored", (
            f"no endpoint this pool admits takes the send's {', '.join(lost)}, which OpenRouter would then drop, "
            f"while the pool without the mind's choice has one that does")
    served = offer(mind[0], routing, wanted)
    if served >= wanted:
        return "", ""
    if served == -2:
        return "empty_provider_pool", ("the endpoint catalogue shows no endpoint this pool admits, while the pool "
                                       "without the mind's choice has some")
    return "pool_window_too_small", (
        f"this pool can carry {f'at most {served:,}' if served >= 0 else 'no'} reply tokens beside about "
        f"{int(input_tokens()):,} input tokens (its endpoints' room and this send's own bound), where the pool "
        f"without the mind's choice carries {wanted:,}")
