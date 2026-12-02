"""Turn order a strict chat template accepts, on the person's own model.

Strict templates (old Mistral GGUF copies such as Mistral Small 3.2 at bartowski, the 2512 GGUFs of Ministral 3,
Devstral 2 and Small 4, Mistral Nemo; llama-cpp-python's ``Jinja2ChatFormatter`` running one) raise "conversation
roles must alternate" when Main sends two user turns in a row (its task, then the host clock line) or a user turn
right after tool results, and the server refuses the request before generation (400 or 500). Accepting templates
take the ordinary copy, which keeps its bytes. Nothing here reads a model's name or an error's prose (BIBLE P5): a
refusal before generation of a copy with that shape earns the same call ONE more send of the copy whose turns
alternate (``llm_messages.alternating_turns``), the host's own repair (``llm_attempt.grant_host_repair_send``); its
success is a verdict this process keeps for the route a bounded time (``alternating_route``), so the route's later
calls, their counts and their estimates build that copy at once. A second refusal teaches nothing and the first
error goes out as it would have, unless the alternating copy is past the window (``role_order_unlearned``). The
built-in model decides before sending, by its exact counts of both copies (``llm_local``). Council S4, three
rounds, 5 of 5 (01.12.2026).
"""

from __future__ import annotations

import time
from collections import OrderedDict
from threading import Lock
from typing import Any, Dict, NoReturn, Optional, Tuple

from ouroboros.llm_messages import ALTERNATING_TURNS_KEY, alternating_turns
from ouroboros.send_clock import alternating_layout

# The verdict lives as long as ``llm_ollama``'s "not Ollama" one, from the success that proved it and never renewed
# by use: a strict model swapped for an accepting one behind the same address is sent the ordinary copy again then.
_VERDICT_TTL_SEC = 600.0
_verdicts: "OrderedDict[Tuple[str, str, str, str], float]" = OrderedDict()  # route identity -> monotonic expiry
_verdicts_lock = Lock()
# No refusal of the template: auth, payment, a missing route, a timeout, a conflict, a size or rate limit, a gateway.
_NOT_TEMPLATE_REFUSALS = frozenset({401, 402, 403, 404, 408, 409, 413, 425, 429, 502, 503, 504})


def _identity(target: Dict[str, Any]) -> Tuple[str, str, str, str]:
    """``(provider, endpoint, resolved model, serving instance)``; a part the target does not know is ``""``."""
    from ouroboros.request_wire_contract import normalize_endpoint

    address = target.get("local_dispatch_base_url") or target.get("base_url")
    return (str(target.get("provider") or "").strip().lower(), normalize_endpoint(address) if address else "",
            str(target.get("resolved_model") or ""), str(target.get("window_instance_id") or ""))


def _same(known: Tuple[str, ...], asked: Tuple[str, ...]) -> bool:
    """One route, read by the parts both name (the estimator names provider and address only)."""
    return known[0] == asked[0] and all(not a or not b or a == b for a, b in zip(known[1:], asked[1:]))


def alternating_route(target: Dict[str, Any]) -> bool:
    """Whether this route's server refused the ordinary copy's turn order and took the alternating copy, within
    the verdict's lifetime."""
    asked, now = _identity(target), time.monotonic()
    with _verdicts_lock:
        return any(expiry > now and _same(known, asked) for known, expiry in _verdicts.items())


def remember_alternating(target: Dict[str, Any]) -> None:
    """Keep the verdict of a success of the alternating copy for this route; another instance's goes."""
    known = _identity(target)
    with _verdicts_lock:
        for other in [key for key in _verdicts if key[:3] == known[:3]]:
            _verdicts.pop(other)
        _verdicts[known] = time.monotonic() + _VERDICT_TTL_SEC
        while len(_verdicts) > 128:
            _verdicts.popitem(last=False)


def _states_size(error: BaseException) -> bool:
    """Whether the shared size recognition reads a window in ``error``: a size refusal, or a reply too large for
    the window (``size_refusal.from_exception``: vLLM's reply-alone sentence), each answered by a smaller request."""
    from ouroboros import size_refusal
    from ouroboros.llm_attempt import is_size_refusal

    return is_size_refusal(error, any_status=True) or size_refusal.from_exception(error) is not None


def refused_before_generation(error: BaseException) -> bool:
    """A server's refusal the template may have made, read from the error's typed facts and never its words: the
    server's own answer with an HTTP 4xx or 5xx no other cause names by its status, or a stream's own error frame
    before any output (``stream_receipt``). Never a size or reply-budget refusal, a policy or processing refusal, a
    timeout, an abandoned receiver, a stream that ended without its error frame or one whose answer began."""
    from ouroboros.llm_attempt import _is_provider_policy_refusal
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.transport_custody import is_processing_refusal

    if (_is_provider_policy_refusal(error) or is_processing_refusal(error) or _states_size(error)
            or getattr(error, "explicit_timeout", False) or getattr(error, "receiver_abandoned", False)):
        return False
    receipt = getattr(error, "stream_receipt", None)
    framed = isinstance(error, ProviderStreamError) and isinstance(receipt, dict) and receipt.get(
        "model_output_received") is False
    if getattr(error, "stream_incomplete", False) and not framed:
        return False
    status = getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)
    return type(status) is int and (framed and status == 200
                                    or 400 <= status < 600 and status not in _NOT_TEMPLATE_REFUSALS)


def role_order_refused(target: Dict[str, Any], sent: Any, error: BaseException) -> bool:
    """Whether ``error`` answers the ordinary copy ``sent`` (the physical body, clock line included) of a local
    route with a turn order the alternating copy changes, so ONE more send of that copy is due; that send is
    then claimed as the host's own repair, and False if the caller's bound has no send left for it."""
    from ouroboros.llm_attempt import grant_host_repair_send, physical_attempt_headroom
    from ouroboros.llm_openai_compatible import local_server_route

    messages = sent.get("messages") if isinstance(sent, dict) else None
    if (alternating_layout(target) or not local_server_route(target) or not isinstance(messages, list)
            or not refused_before_generation(error) or alternating_turns(messages)[0] is messages):
        return False
    grant_host_repair_send()
    headroom = physical_attempt_headroom()
    return headroom is None or headroom > 0


def role_order_retry(target: Dict[str, Any], sent: Any, candidate: Dict[str, Any],
                     error: BaseException) -> Optional[Dict[str, Any]]:
    """The alternating copy of the ladder's ``candidate`` for the one more send ``role_order_refused`` grants, its
    fact on the per-call target, else None. Built without this call's clock line: the send stamps a fresh one in
    its alternating place."""
    from ouroboros.send_clock import split_clock_note

    if not role_order_refused(target, sent, error):
        return None
    clock_free = split_clock_note(candidate)[1]
    messages, fact = alternating_turns(list(clock_free.get("messages") or []))
    target["wire_layout"] = {**(target.get("wire_layout") or {}), ALTERNATING_TURNS_KEY: fact}
    return {**clock_free, "messages": messages}


def role_order_unlearned(target: Dict[str, Any], first: BaseException, second: BaseException) -> NoReturn:
    """The alternating copy was refused too: no verdict, the target keeps no alternating fact, and the first
    refusal goes out as it would have, the second as its cause; unless the second states a size (the copy the
    template takes, or its reply, is past the window: ``_states_size``), the one fact a smaller request can answer,
    which then goes out itself."""
    layout = target.get("wire_layout")
    if isinstance(layout, dict):
        layout.pop(ALTERNATING_TURNS_KEY, None)
        if not layout:
            target.pop("wire_layout", None)
    if _states_size(second):
        raise second
    raise first from second


def alternating_sent(target: Dict[str, Any], refusal: BaseException, execute: Any) -> Any:
    """``execute()``'s send of the alternating copy, once: its success is the route's verdict; its refusal goes out
    as ``role_order_unlearned`` says. An accounting refusal (no send, a precondition) is its own."""
    from ouroboros.usage_accounting import UsageAccountingError

    try:
        response = execute()
    except UsageAccountingError:
        raise
    except Exception as second:
        role_order_unlearned(target, refusal, second)
    remember_alternating(target)
    return response


async def alternating_sent_async(target: Dict[str, Any], refusal: BaseException, execute: Any) -> Any:
    """``alternating_sent`` for a coroutine ``execute``."""
    from ouroboros.usage_accounting import UsageAccountingError

    try:
        response = await execute()
    except UsageAccountingError:
        raise
    except Exception as second:
        role_order_unlearned(target, refusal, second)
    remember_alternating(target)
    return response
