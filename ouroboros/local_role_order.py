"""Turn order a strict chat template accepts, on the person's own model.

Strict templates (old Mistral GGUF copies such as Mistral Small 3.2 at bartowski, the 2512 GGUFs of Ministral 3,
Devstral 2 and Small 4, Mistral Nemo; llama-cpp-python's ``Jinja2ChatFormatter`` running one) raise "conversation
roles must alternate" when Main sends two user turns in a row (its task, then the host clock line) or a user turn
right after tool results, and the server refuses the request before generation (400 or 500). Accepting templates
take the ordinary copy, which keeps its bytes. Nothing here reads a model's name or an error's prose (BIBLE P5): a
refusal before generation of a copy with that shape, read from its status, its structured error fields and the output
it carries (never usage that counts the prompt alone), earns the same call ONE more send of the copy whose turns
alternate (``llm_messages.alternating_turns``), the host's own repair (``llm_attempt.grant_host_repair_send``). A
second refusal teaches nothing and the first error goes out as it would have, an HTTP 200 error body naming no status
included, unless the alternating copy is past the window or its send began its answer: that send's own error then
goes out with its receipt (``role_order_unlearned``, ``body_refusal``). The built-in model decides before sending, by
its exact counts of both copies, made by one serving process (``llm_local``).

One small record per route remembers a success of the alternating copy, so a strict route's next calls send that
copy first (``alternating_route``, read by the three senders alone, never by an estimate or the history): its key is
the handler, the address and the route's exact model; its value ``(expiry, confirmed)``, ten minutes from the
confirmation, never renewed by use. A typed 4xx answered by the alternating copy, or the built-in model's two exact
counts, confirm at once; a 5xx or a stream's error frame (a runner's crash answers so too) leaves a provisional record,
read only where no repair send can follow (a one-send scope), and a second such pair confirms it. An accepted
ordinary send whose turns the alternation would change deletes it (``ordinary_accepted``). Council S4, five seats,
two rounds, 5 of 5 (04.12.2026).
"""

from __future__ import annotations

import time
from threading import Lock
from typing import Any, Dict, NoReturn, Optional, Tuple

from ouroboros.llm_messages import ALTERNATING_TURNS_KEY, alternating_turns
from ouroboros.send_clock import alternating_layout

_TERM_SEC = 600.0  # as ``llm_ollama``'s "not Ollama" verdict: a model swapped behind one address and name is sent
# the ordinary copy again at the latest one term after the confirmation
_records: Dict[Tuple[str, str, str], Tuple[float, bool]] = {}  # (handler, address, model) -> (expiry, confirmed)
_records_lock = Lock()
# No refusal of the template: auth, payment, a missing route or method, a proxy, a timeout, a conflict, a size, a
# media type, a rate limit, a server that implements no such request, a gateway.
_NOT_TEMPLATE_REFUSALS = frozenset({401, 402, 403, 404, 405, 407, 408, 409, 413, 415, 425, 429, 501, 502, 503, 504})
# Structured fields that name another cause, never prose: the reply budget a refusal names as its ``error.param``,
# and the documented types of a limit of the account or the server (``error.type`` or ``code``).
_REPLY_BUDGET_PARAMS = frozenset({"max_tokens", "max_completion_tokens", "max_output_tokens", "num_predict"})
_OTHER_CAUSE_TYPES = frozenset({"rate_limit_error", "rate_limit_exceeded", "insufficient_quota", "authentication_error",
                                "invalid_api_key", "permission_error", "billing_error", "model_not_found",
                                "not_found_error", "overloaded_error", "timeout_error"})


def _key(target: Dict[str, Any], handler: str) -> Optional[Tuple[str, str, str]]:
    """``(handler, normalized address, the route's exact model)``, each part named, else no key and no record."""
    from ouroboros.request_wire_contract import normalize_endpoint

    address = target.get("local_dispatch_base_url") or target.get("base_url")
    key = (handler, normalize_endpoint(address) if address else "", str(target.get("resolved_model") or ""))
    return key if all(key) else None


def _record(key: Optional[Tuple[str, str, str]]) -> Optional[bool]:
    """The live record's ``confirmed`` (an expired one goes), else None."""
    with _records_lock:
        expiry, confirmed = _records.get(key, (0.0, False))
        if expiry <= time.monotonic():
            _records.pop(key, None)
            return None
        return confirmed


def alternating_route(target: Dict[str, Any], handler: str) -> bool:
    """Whether this call's first copy is the alternating one: a confirmed record, or a provisional one where no repair
    send can follow (``transport_custody.single_physical_send_active``)."""
    from ouroboros.transport_custody import single_physical_send_active

    confirmed = _record(_key(target, handler))
    return bool(confirmed) or confirmed is not None and single_physical_send_active()


def remember_alternating(target: Dict[str, Any], handler: str, refusal: Optional[BaseException] = None) -> None:
    """A success of the alternating copy after ``refusal`` (None: the built-in model's two counts): a typed 4xx
    confirms at once; a 5xx or a stream's error frame leaves a provisional record, or confirms one already there."""
    from ouroboros.llm_stream import ProviderStreamError

    key, status = _key(target, handler), _status(refusal)
    definite = refusal is None or not isinstance(refusal, ProviderStreamError) and type(status) is int and status < 500
    if key is not None:
        with _records_lock:  # one step: a confirmed record is never made provisional and keeps its own term
            (expiry, confirmed), now = _records.get(key, (0.0, False)), time.monotonic()
            live = expiry > now
            for gone in [route for route, (end, _state) in _records.items() if end <= now]:  # expired routes go
                del _records[gone]
            if not (live and confirmed):
                _records[key] = (now + _TERM_SEC, definite or live)


def ordinary_accepted(target: Dict[str, Any], handler: str, sent: Any, response: Any) -> None:
    """An accepted ordinary send (``response`` no error body, no error finish) of turns the alternation would
    change: the server takes them, so the route's record goes. A copy already alternating proves nothing."""
    from ouroboros._usage_response import _plain, _response_failed

    rows = sent.get("messages") if isinstance(sent, dict) else None
    if ((key := _key(target, handler)) in _records and not alternating_layout(target) and isinstance(rows, list)
            and not _response_failed(_plain(response)) and alternating_turns(rows)[0] is not rows):
        with _records_lock:
            _records.pop(key, None)


def _status(error: Any) -> Any:
    return getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)


def _states_size(error: BaseException) -> bool:
    """Whether the shared size recognition reads a window in ``error``: a size refusal, or a reply too large for
    the window (``size_refusal.from_exception``: vLLM's reply-alone sentence), each answered by a smaller request."""
    from ouroboros import size_refusal
    from ouroboros.llm_attempt import is_size_refusal

    return is_size_refusal(error, any_status=True) or size_refusal.from_exception(error) is not None


def _output(body: Any) -> bool:
    """Whether a received body (an answer, an error body, a stream's frame) carries the model's output: text, a call
    or reasoning (``choices``, ``output``, ``content``, native Ollama's ``message``), a count of output above zero
    (completion or output tokens, native Ollama's ``eval_count``, reasoning at the top level or in either details
    mapping), a
    declared cost (one total, a BYOK part, or positive prices that disagree: ``_refusal_price``). Never usage that
    counts input alone: a template refuses after the server counted the prompt."""
    from ouroboros._usage_response import _OUTPUT_TOKEN_DETAIL_FIELDS, _refusal_price

    if not isinstance(body, dict):
        return False
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    counts = [usage.get("completion_tokens"), usage.get("output_tokens"), body.get("eval_count"),
              *(source.get("reasoning_tokens") for source in (usage, *map(usage.get, _OUTPUT_TOKEN_DETAIL_FIELDS))
                if isinstance(source, dict))]
    price = _refusal_price(usage, body.get("total_cost_usd"))
    said = [choice.get("message") or choice.get("delta") for choice in body.get("choices") or () if isinstance(choice, dict)]
    return (any(type(count) in (int, float) and count > 0 for count in counts) or bool(body.get("output") or body.get("content"))
            or any(isinstance(row, dict) and any(value for key, value in row.items() if key != "role")
                   for row in (*said, body.get("message"))) or bool(price.total or price.disagreement or any(price.byok_parts)))


def _generated(error: BaseException) -> bool:
    """Whether the refused attempt shows generation: the receipt's output facts, the stream's frames before its error,
    the received body or its error object (``_output``). Not ``_usage_response.refusal_conflicts``'s billing rules:
    a template refusal's capture is unresolved, its usage counts the prompt, and a stream frame names a code its HTTP
    200 does not, so they would hold every template refusal for work."""
    from ouroboros._usage_response import refusal_failure_payload

    receipt = getattr(error, "stream_receipt", None)
    receipt = receipt if isinstance(receipt, dict) else {}
    if receipt.get("model_output_received") or receipt.get("refusal_prior_work") or receipt.get("generation_conflict"):
        return True
    prior = getattr(error, "stream_prior_usage", None)
    body = refusal_failure_payload(error)
    inner = body.get("error") if isinstance(body, dict) else None
    frames = prior if prior is not None else ({"usage": getattr(error, "stream_usage", None)},)
    return any(_output(frame) for frame in (body, inner, *frames))


def _framed(error: BaseException) -> bool:
    """A stream's own error frame, before any output."""
    from ouroboros.llm_stream import ProviderStreamError

    receipt = getattr(error, "stream_receipt", None)
    return isinstance(error, ProviderStreamError) and isinstance(receipt, dict) and receipt.get(
        "model_output_received") is False


def _refused_without_output(error: BaseException) -> bool:
    """A refusal this send's own facts settle before any output: the server's status, or a stream's error frame
    before output, and nothing the attempt generated. Never an interrupted stream, a timeout, an abandoned receiver
    or an outcome unknown."""
    if (getattr(error, "explicit_timeout", False) or getattr(error, "receiver_abandoned", False)
            or getattr(error, "code", "") == "model_outcome_unknown" or _generated(error)):
        return False
    framed = _framed(error)
    if getattr(error, "stream_incomplete", False) and not framed:
        return False
    status = _status(error)  # an HTTP 200 whose body is an error (``body_refusal``) may name no status
    return type(status) is int and (framed or 400 <= status < 600) or getattr(error, "response_body_error", False)


def _other_cause(error: BaseException) -> bool:
    """Whether the error's structured fields name a cause the turn order is not: the reply budget (``error.param``),
    a typed limit of the account or server (``error.type``/``code``), or an inner status no template refusal has
    (``code``/``status_code``, a 429 inside an HTTP 400), in an HTTP 200 stream frame too."""
    from ouroboros._usage_response import refusal_failure_payload

    body = refusal_failure_payload(error)
    inner = body.get("error", body) if isinstance(body, dict) else None
    return isinstance(inner, dict) and (
        isinstance(inner.get("param"), str) and inner["param"] in _REPLY_BUDGET_PARAMS
        or any(isinstance(inner.get(key), str) and inner[key] in _OTHER_CAUSE_TYPES for key in ("type", "code"))
        or any(type(inner.get(key)) is int and inner[key] in _NOT_TEMPLATE_REFUSALS for key in ("code", "status_code")))


def refused_before_generation(error: BaseException) -> bool:
    """A server's refusal the template may have made, read from the error's typed facts and never its words: the
    server's own answer with an HTTP 4xx or 5xx no other cause names by its status or structured fields, or a
    stream's own error frame before any output (``stream_receipt``), with nothing generated. Never a size or
    reply-budget refusal, a policy, processing or typed rate refusal, a timeout, an abandoned receiver, a stream that
    ended without its error frame or one whose answer began."""
    from ouroboros.llm_attempt import _is_provider_policy_refusal
    from ouroboros.transport_custody import is_processing_refusal

    if (_is_provider_policy_refusal(error) or is_processing_refusal(error) or _states_size(error)
            or not _refused_without_output(error) or _other_cause(error)):
        return False
    status = _status(error)
    return _framed(error) and status == 200 or (type(status) is int and 400 <= status < 600
                                                and status not in _NOT_TEMPLATE_REFUSALS)


def role_order_refused(target: Dict[str, Any], sent: Any, error: BaseException) -> bool:
    """Whether ``error`` answers the ordinary copy ``sent`` (the physical body, clock line included) of a local
    route with a turn order the alternating copy changes, so ONE more send of that copy is due; that send is
    then claimed as the host's own repair, and False if the caller's bound has no send left for it. A strict
    one-send scope (``transport_custody.single_physical_send``: a letter, a timeout repeat, a Resume) gets none; its
    refusal is marked ``role_order_unrepaired``, so a letter's round goes on with the plain request
    (``loop_llm_call``)."""
    from ouroboros.llm_attempt import grant_host_repair_send, physical_attempt_headroom
    from ouroboros.llm_openai_compatible import local_server_route
    from ouroboros.transport_custody import single_physical_send_active

    messages = sent.get("messages") if isinstance(sent, dict) else None
    if (alternating_layout(target) or not local_server_route(target)
            or not isinstance(messages, list) or not refused_before_generation(error)
            or alternating_turns(messages)[0] is messages):
        return False
    if single_physical_send_active():
        error.role_order_unrepaired = True  # a one-send scope's refusal: a letter's plain request follows it
        return False
    grant_host_repair_send()
    headroom = physical_attempt_headroom()
    return headroom is None or headroom > 0


def role_order_retry(target: Dict[str, Any], sent: Any, candidate: Dict[str, Any],
                     error: BaseException) -> Optional[Dict[str, Any]]:
    """The alternating copy for the one more send ``role_order_refused`` grants, its fact on the per-call target,
    else None. Built from the refused send's registered wire source with the repairs already applied to it kept
    (``request_wire_recovery.rebind_registered_source``), else from the ladder's ``candidate``; joined at the stage
    a recorded route's send joins it (the send copy's rows), its line stamped as on a copy just built (``fresh_source``: the
    person's quote of a line stays text), which the send then refreshes."""
    from ouroboros.request_wire_recovery import rebind_registered_source
    from ouroboros.send_clock import split_clock_note, stamp_clock_note

    if not role_order_refused(target, sent, error):
        return None
    facts = []

    def alternate(payload: Dict[str, Any]) -> Dict[str, Any]:
        clock_free = split_clock_note(payload)[1]
        messages, fact = alternating_turns(list(clock_free.get("messages") or []))
        facts.append(fact)
        return stamp_clock_note({**clock_free, "messages": messages}, alternating=True, fresh_source=True)

    retry = rebind_registered_source(sent, alternate)
    retry = alternate(candidate) if retry is None else retry
    target["wire_layout"] = {**(target.get("wire_layout") or {}), ALTERNATING_TURNS_KEY: facts[-1]}
    return retry


def role_order_unlearned(target: Dict[str, Any], first: BaseException, second: BaseException) -> NoReturn:
    """The alternating copy's send failed: no record, the target keeps no alternating fact. The first refusal goes
    out as it would have, the second as its cause, only when the second is a refusal confirmed before generation;
    a second that states a size (the copy the template takes, or its reply, is past the window: ``_states_size``)
    goes out itself, the one fact a smaller request can answer, and so does one whose send began its answer, was
    interrupted or ended unknown: its own receipt then says what no same-request retry may repeat."""
    layout = target.get("wire_layout")
    if isinstance(layout, dict):
        layout.pop(ALTERNATING_TURNS_KEY, None)
        if not layout:
            target.pop("wire_layout", None)
    if _states_size(second) or not _refused_without_output(second):
        raise second
    raise first from second


def body_refusal(response: Any, error: Dict[str, Any]) -> BaseException:
    """An HTTP 200 whose body is an error (``error``, the provider body error) as the exception a refusal is, for
    ``role_order_unlearned``: the alternating copy's second refusal in another form, with that send's own receipt.
    A body that carries output goes out itself (``_generated``), typed as a verdict no same-request retry repeats."""
    from ouroboros._usage_response import _plain
    from ouroboros.usage_accounting import last_physical_attempt_capture

    refused = RuntimeError(str(error.get("message") or "The server answered with an error"))
    refused.status_code, refused.body = error.get("status_code", error.get("code")), _plain(response)
    refused.response, refused.response_body_error = response, True
    refused.physical_attempt_capture = last_physical_attempt_capture()  # the second send's, settled with this body
    refused.stream_rejected = _generated(refused)  # ``loop_llm_call.classify_llm_exception``: no same-request repeat
    return refused


def alternating_sent(target: Dict[str, Any], refusal: BaseException, execute: Any) -> Any:
    """``execute()``'s send of the alternating copy, once: its success is the route's record on native Ollama (``refusal``
    decides which: ``remember_alternating``); its failure goes out as ``role_order_unlearned`` says. An accounting refusal
    (no send, a precondition) is its own."""
    from ouroboros.usage_accounting import UsageAccountingError

    try:
        response = execute()
    except UsageAccountingError:
        raise
    except Exception as second:
        role_order_unlearned(target, refusal, second)
    remember_alternating(target, "ollama/chat", refusal)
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
    remember_alternating(target, "ollama/chat", refusal)
    return response
