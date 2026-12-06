"""A measured Main fit callback for tool-result delivery tests.

Mirrors the fields ``loop_model_call._measure_main_context_view`` returns for
one sealed candidate and measures the SAME way (``estimate_context_prompt_tokens``
over the complete candidate, calibrated by one density). ``accepted`` is always
``True`` on purpose, as in production: a delivery that read it as fit would be
wrong, and the tests prove it is derived from the bounds instead.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def measured_fit(*, window: Optional[int] = None, target: Optional[int] = None,
                 reserve: int = 0, density: float = 1.0, calls: Optional[List[Dict[str, Any]]] = None):
    """``fit_candidate(messages, schemas)`` bound to a route window / owner target."""
    from ouroboros.context_fit import estimate_context_prompt_tokens

    def fit(messages: list, schemas: list) -> Dict[str, Any]:
        import math

        raw = int(estimate_context_prompt_tokens(messages, schemas))
        measurement = {
            "estimated_input_tokens": int(math.ceil(raw * density)),
            "raw_input_tokens": raw,
            "response_reserve_tokens": int(reserve),
            "target_total_tokens": target,
            "capacity_total_tokens": window,
            "measurement_basis": "fresh_route_usage" if window else "cold_estimate",
            "measurement_density": float(density),
            "accepted": True,
            "strict_bound_proven": False,
        }
        if calls is not None:
            calls.append(measurement)
        return measurement

    return fit


def read_ceiling(read_file=True, bindings=(), roots=("artifact_store",)):
    """A synthetic Presence ceiling: ``read_file`` granted (with ``bindings``) or not, and read grants over ``roots``."""
    from ouroboros.presence_authority import (PresenceArgumentBinding, PresenceCapabilityCeiling, PresenceResourceGrant,
                                              PresenceToolGrant, presence_ceiling_payload)

    zero = "0" * 64
    provisional = PresenceCapabilityCeiling(
        skill_name="synthetic-presence", skill_content_hash=zero, profile_fingerprint=zero, state_fingerprint=zero,
        selection_fingerprint=zero, model_slot="main", inline_max_rounds=1,
        tool_grants=(PresenceToolGrant("read_file", tuple(PresenceArgumentBinding((key,), "static", static_value=value)
                                                          for key, value in bindings)),) if read_file else (),
        resource_grants=tuple(PresenceResourceGrant(root, ("read",), ".") for root in roots), digest=zero)
    return presence_ceiling_payload(provisional)


def read_menu_json(ctx, source, *, multipage=False):
    import hashlib
    import json
    import re

    from ouroboros.tools.registry_core import _presence_bound_args
    from ouroboros.tools.core_file_tools import _read_file

    args = dict(source["read"]["arguments"])
    pieces = []
    while True:
        effective, refusal = _presence_bound_args(ctx, "read_file", args)
        assert not refusal
        header, line = _read_file(ctx, **effective).split("\n", 1)
        prefix, tab, text = line.partition("\t")
        assert prefix.strip() == "1" and tab
        pieces.append(text.removesuffix("\n"))
        continuation = re.search(r"next start_char=(\d+)", header)
        if continuation is None:
            break
        cursor = int(continuation[1])
        assert cursor > args["start_char"]
        args["start_char"] = cursor
    raw = "".join(pieces)
    assert not multipage or len(pieces) > 1
    assert hashlib.sha256(raw.encode()).hexdigest() == source["sha256"]
    assert len(raw.encode()) == source["size"] and raw.splitlines() == [raw]
    return json.loads(raw)
