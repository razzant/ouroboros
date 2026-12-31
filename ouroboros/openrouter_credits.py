"""OpenRouter's own credit refusal names the reply the balance can afford (#5994).

Every Main request reserves the fixed ``MAIN_REPLY_RESERVE_TOKENS`` reply, and OpenRouter checks
the account balance against that ceiling, not against what a reply uses: a small balance cannot
buy even one message (402, "This request requires more credits, or fewer max_tokens. You
requested up to 65536 tokens, but can only afford N."). This module reads that one sentence and
plans the single lowered-cap retry the recovery ladder runs on it (``llm_fallback``): the same
request, same input, same dialect, with the reply cap the refusal itself names. The retry only
fires where the named ceiling is an ordinary reply (``AFFORDABLE_REPLY_FLOOR_TOKENS`` or more)
and strictly below what was sent, so a refusal without a number, the router's own key verdict
(``route_health.openrouter_key_limit``) or an in-flight pause never reaches it. A reply the
lowered cap cuts stays a cut: its length finish is disclosed by the existing cut machinery, and
the retry carries its smaller cap in the ladder's carried candidate, so the record says so too.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Mapping, Optional

# The least a lowered cap may buy and still be an ordinary reply (#5994): below it the balance
# cannot carry a message worth a second send, and topping up is the owner's act, not a cut reply's.
# Structural constant, not a setting: a disclosed design choice, change it here and only here.
AFFORDABLE_REPLY_FLOOR_TOKENS = 1_024

# The refusal's own two numbers, in its own order: what was asked and what the balance buys.
_REQUESTED_REPLY = re.compile(r"requested up to\s+([\d,]+)\s+tokens\b", re.I)
_AFFORDABLE_REPLY = re.compile(r"can only afford\s+([\d,]+)\b", re.I)

log = logging.getLogger("ouroboros.llm")  # the moved warnings keep the logger identity they were emitted under


def affordable_reply_cap(message: Any) -> Optional[int]:
    """The reply token count OpenRouter's 402 sentence says the balance can afford, or None.

    Both of its numbers must be present and the affordable one strictly below the requested one:
    a sentence that names only one of them, or none, teaches no ceiling."""
    text = str(message or "")
    requested = _REQUESTED_REPLY.search(text)
    affordable = _AFFORDABLE_REPLY.search(text)
    if not (requested and affordable):
        return None
    asked = int(requested.group(1).replace(",", ""))
    cap = int(affordable.group(1).replace(",", ""))
    return cap if 0 < cap < asked else None


def plan_affordable_reply_retry(
    target: Mapping[str, Any], sent: Optional[Dict[str, Any]], failure: BaseException,
) -> Optional[Dict[str, Any]]:
    """The one lowered-cap retry of an OpenRouter 402 that names what the balance can afford (#5994).

    ``sent`` is the physical copy the refused send carried; the retry keeps its exact input and
    wire dialect and only lowers the reply field(s) the refusal's own ceiling fits under. None
    unless this is OpenRouter's own money refusal (not its key verdict, a policy refusal, an
    in-flight pause or any other status), the sentence names an ordinary-reply ceiling, and the
    send actually asked above it. A repeated refusal only lowers further where its new number is
    strictly below the cap now carried, so the bounded ladder cannot loop on one balance."""
    from ouroboros._usage_response import provider_answer, refusal_failure_payload
    from ouroboros.llm_attempt import _is_provider_policy_refusal
    from ouroboros.route_health import openrouter_key_limit
    from ouroboros.transport_custody import ProviderNotDispatched, is_processing_refusal

    if str((target or {}).get("provider") or "").strip().lower() != "openrouter":
        return None
    if not isinstance(sent, dict) or getattr(failure, "stream_rejected", False):
        return None
    if (_is_provider_policy_refusal(failure) or isinstance(failure, ProviderNotDispatched)
            or is_processing_refusal(failure)):
        return None
    status = getattr(failure, "status_code", None)
    if status != 402:
        return None
    body = refusal_failure_payload(failure)
    error = body.get("error") if isinstance(body, dict) else None
    if openrouter_key_limit("openrouter", status, error):
        return None  # the router's own key verdict: no resend of this request lifts it
    answer = provider_answer(body)
    words = " ".join(text for _speaker, text, _history in answer.said if not _history) or str(failure)
    cap = affordable_reply_cap(words)
    if cap is None or cap < AFFORDABLE_REPLY_FLOOR_TOKENS:
        return None
    fields = tuple(field for field in ("max_completion_tokens", "max_tokens")
                   if type(sent.get(field)) is int and sent[field] > 0)
    if not fields or not any(sent[field] > cap for field in fields):
        return None

    def lower(payload: Dict[str, Any]) -> Dict[str, Any]:
        lowered = dict(payload)
        for field in fields:
            if type(lowered.get(field)) is int and lowered[field] > cap:
                lowered[field] = cap
        return lowered

    from ouroboros.request_wire_recovery import rebind_registered_source

    model = str((target or {}).get("usage_model") or (target or {}).get("resolved_model")
                or sent.get("model") or "(unknown model)")
    log.warning(
        "OpenRouter 402 names %s reply tokens the balance can afford (asked %s); re-sending %s once "
        "with that reply cap",
        f"{cap:,}", f"{max(sent[field] for field in fields):,}", model,
    )
    return rebind_registered_source(sent, lower, keep_projection=True) or lower(sent)
