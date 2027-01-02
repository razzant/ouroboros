"""Physical-attempt and processing-tier facts for a resolved target. The strict one-send scope also carries an
old round's explicit Resume claim: it is persisted before dispatch, reusable only on that attempt's release, and
cleared on a usable reply. A timeout repeat granted over my Max ask passes its wire only as the exact request that
timed out (``exact_repeat_admission``). Nothing here resolves a route or sends; sharing this code keeps llm_routing and llm_attempt from importing each other."""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass
import hashlib
import json
import logging
from typing import Any, Dict, Mapping

from ouroboros.openrouter_attribution import CONTEXT_COMPRESSION_OFF, is_public_openrouter_api
from ouroboros.zai_chat import captured_interrupted_batch_end, private_batch_diagnostic

log = logging.getLogger(__name__)
OPEN_ATTEMPT_STATES = frozenset({"reserved", "dispatched", "unresolved"})
_RELEASE_FIRST = {"route_moved", "owner_launch_authority_unavailable"}

# Two separate scopes carry a Main send's physical attempts. ``single_physical_send`` is the caller's strict one-send
# claim: ``claim(reservation)`` runs before dispatch; only an exact legacy auth no-start can re-enter its repair.
# ``track_physical_attempts`` keeps durable custody while retries stay with their owners (wire, image, context):
# ``tracker(reservation)`` before each dispatch, ``tracker.attempt_ended(capture, error)`` at its end. Both may bind one
# attempt at once; a tracker authorizes no retry.
_SINGLE_SEND = contextvars.ContextVar("single_physical_send", default=None)
_ATTEMPT_TRACKER = contextvars.ContextVar("physical_attempt_tracker", default=None)


@contextlib.contextmanager
def single_physical_send(claim):
    token = _SINGLE_SEND.set(claim)
    try:
        yield
    finally:
        _SINGLE_SEND.reset(token)


def single_send_claim() -> Any:
    return _SINGLE_SEND.get()


def single_physical_send_active() -> bool:
    return _SINGLE_SEND.get() is not None


@contextlib.contextmanager
def track_physical_attempts(tracker):
    token = _ATTEMPT_TRACKER.set(tracker)
    try:
        yield
    finally:
        _ATTEMPT_TRACKER.reset(token)


def physical_attempt_tracker() -> Any:
    return _ATTEMPT_TRACKER.get()


# A work's "Retried on Standard" mark has one source: the host's own Standard resend after a typed refusal before
# generation (``ProcessingNotStarted``), once its provider answered that send: its stream opened (``stream_answered``),
# its reply or refusal came (``provider_answered``) or Claudexor's engine said ``response_received``, whatever the body.
# Its sender marks the sends (``standard_retry_send``, or Claudexor's and web_search's ``_processing_submission``);
# only the solve send and its built-in web_search bind where the fact goes (``standard_retry_sink``), so Safety,
# reviews, a Vision caption and other nested calls never mark it, nor a one-send substitution.
_STANDARD_RETRY = contextvars.ContextVar("standard_retry_send", default=False)
_STANDARD_RETRY_SINK = contextvars.ContextVar("standard_retry_sink", default=None)


@contextlib.contextmanager
def standard_retry_send(active: bool = True):
    token = _STANDARD_RETRY.set(bool(active) or _STANDARD_RETRY.get())
    try:
        yield
    finally:
        _STANDARD_RETRY.reset(token)


@contextlib.contextmanager
def standard_retry_sink(sink):
    token = _STANDARD_RETRY_SINK.set(sink)
    try:
        yield
    finally:
        _STANDARD_RETRY_SINK.reset(token)


# The tier repair a refused, unsent Max was authorized for: the exact request (``processing_replacement_key``) it may go in.
PROCESSING_REPLACEMENT: contextvars.ContextVar[tuple | None] = contextvars.ContextVar(
    "claudexor_processing_replacement", default=None)


def processing_replacement_key(target: dict, payload: dict, role: str) -> tuple:
    account = payload["account"]
    return (target.get("connection") or "", payload["source"], payload["model"], role,
            account["mode"], account.get("profileId"), target.get("processing_preference"))


@contextlib.contextmanager
def replacing_processing_repair(key: tuple | None):
    """An unsent Max's authorized tier repair may go in its own Low replacement, not a later retry or role."""
    token = PROCESSING_REPLACEMENT.set(key)
    try:
        yield
    finally:
        PROCESSING_REPLACEMENT.reset(token)


def _http_answer(response: Any) -> bool | None:
    """Whether ``response`` is a real HTTP answer (an SDK's ``httpx`` or a lane's ``requests`` response with a valid
    status); None when it is no such response at all: a ``status_code`` without a response is not one."""
    import httpx
    import requests

    if isinstance(response, (httpx.Response, requests.Response)) and type(response.status_code) is int:
        return 100 <= response.status_code < 600
    return None


def http_response_on_chain(error: Any) -> bool:
    """A real HTTP answer on the error's chain, a refusal too."""
    seen: set[int] = set()
    while isinstance(error, BaseException) and id(error) not in seen:
        seen.add(id(error))
        if (answer := _http_answer(getattr(error, "response", None))) is not None:
            return answer
        error = error.__cause__
    return False


def answer_on_chain(error: Any) -> bool:
    """Typed proof on a failed send's chain that its provider answered it: its HTTP answer (a refusal too), the start
    of its stream or Claudexor's ``response_received``. A receipt is none: its ``observed`` may say unknown."""
    if not isinstance(error, BaseException):
        return False
    seen: set[int] = set()
    current: Any = error
    while isinstance(current, BaseException) and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "provider_response_received", False) is True:
            return True
        current = current.__cause__
    return http_response_on_chain(error) or stream_incomplete_on_chain(error)


def provider_answered(capture: Any, error: Any) -> bool:
    """Positive evidence that the provider answered this physical send: its response, an HTTP refusal too, or the
    start of its stream. A dispatch, a count, preparation, an unresolved timeout or a local deadline is not."""
    if capture is None or getattr(capture, "state", "") in {"reserved", "released"}:
        return False
    return error is None or answer_on_chain(error)


def stream_answered(stream: Any) -> Any:
    """``stream`` unchanged, once its consumer has it: a Standard retry whose stream opened on a real HTTP answer (a
    native ``requests`` response, an SDK stream's ``httpx`` one) is answered now, before its first delta and whatever
    ends it. A non-stream answer and an HTTP refusal are noted at the attempt's end (``report_attempt_end``)."""
    if _STANDARD_RETRY.get() and (_http_answer(stream) or _http_answer(getattr(stream, "response", None))):
        note_standard_retry_answer()
    return stream


def standard_retry_attempt() -> Any:
    """The work attempt a bound sink marks (its loop's ``_task_attempt``; a first stored 0 too), else None."""
    attempt = getattr(_STANDARD_RETRY_SINK.get(), "task_attempt", None)
    return attempt if type(attempt) is int and attempt >= 0 else None


def note_standard_retry_answer() -> None:
    """The provider answered this work's Standard retry: its bound sink records it once. Never raises."""
    if (sink := _STANDARD_RETRY_SINK.get()) is not None:
        try:
            sink()
        except Exception:
            log.debug("Could not record the Standard retry mark; the send goes on", exc_info=True)


def report_attempt_end(capture: Any, error: Any, response_payload: Any = None) -> None:
    """Report one attempt's end; a reserved capture without error is not an end.

    Its optional observer sees the already retained wire dict, before another send can replace this capture.
    Neither the existing tracker's claim nor the attempt's settlement depends on that observation.
    """
    if _STANDARD_RETRY.get() and provider_answered(capture, error):
        note_standard_retry_answer()  # also from the sender's own thread when its answer comes late (``model_send``)
    tracker = _ATTEMPT_TRACKER.get()
    if tracker is not None and (error is not None or capture.state != "reserved"):
        tracker.attempt_ended(capture, error)
        if isinstance(response_payload, dict) and (observe := getattr(tracker, "returned_body_refusal", None)) is not None:
            observe(capture, response_payload)


class ProviderNotDispatched(RuntimeError):
    """A transport owner's positive receipt that no provider request was dispatched.

    A local control-plane HTTP failure cannot mint this fact: an accepted
    remote operation may already have sent its provider request.
    """


def provider_unsent(error):
    """The engine may have accepted the request and confirmed that the provider never started."""
    return (isinstance(error, ProviderNotDispatched) and not getattr(error, "provider_response_received", False)
            and getattr(error, "code", "") != "model_outcome_unknown")


def _no_create(error):
    """Only a refusal before engine acceptance leaves the original admission unused."""
    return provider_unsent(error) and not (getattr(error, "operation_id", "") or getattr(error, "engine_accepted", False))


def _blocks_walk(provider, attempt_id, state):
    return provider == "claudexor" and bool(attempt_id) and (state in OPEN_ATTEMPT_STATES or state == "settled")


def engine_hold(usage: Mapping[str, Any], round_idx: int | None) -> dict:
    """The round's latest unsent Claudexor attempt whose release was not confirmed."""
    for row in round_call_tail(usage, round_idx):
        if (row.get("failure_code") != "provider_outcome_unknown"
                and (row.get("provider_not_dispatched") or row.get("operation_id") == "")
                and _blocks_walk(row.get("not_dispatched_provider"), row.get("physical_attempt_id"), row.get("attempt_custody_state"))):
            return row
    return {}


def remember_control_hold(error, usage, call_ids, model, use_local):
    """A task control bypasses provider error handling. Keep its unsent attempt in the same call history."""
    reason = getattr(error, "control_reason", "")
    if reason and reason not in _RELEASE_FIRST and unreleased_engine_attempt(error, controls=True):
        capture = error.physical_attempt_capture
        usage.setdefault("llm_call_refs", []).append({
            **call_ids, "model": model, "use_local": bool(use_local), "failure_code": "model_operation_interrupted",
            "provider_not_dispatched": True, "not_dispatched_provider": "claudexor",
            "operation_id": getattr(error, "operation_id", ""), "engine_accepted": bool(getattr(error, "operation_id", "")),
            "physical_attempt_id": capture.attempt_id, "attempt_custody_state": capture.state,
        })


def unreleased_engine_attempt(error, *, controls=False) -> bool:
    """Normally propagate task controls immediately, even with a hold."""
    from ouroboros.model_wait import ModelWaitInterrupted

    capture = getattr(error, "physical_attempt_capture", None)
    if not _blocks_walk(getattr(capture, "provider", ""), getattr(capture, "attempt_id", ""), getattr(capture, "state", "")):
        return False
    if not controls and (reason := getattr(error, "control_reason", "")) and reason not in _RELEASE_FIRST:
        return False
    if isinstance(error, ModelWaitInterrupted):
        previous = error.previous_error
        return capture.state == "reserved" or (provider_unsent(previous) and getattr(previous, "physical_attempt_capture", None) is capture)
    return provider_unsent(error)


class ProcessingNotStarted(RuntimeError):
    """The provider received this request and refused its tier before generation."""

    def __init__(self, error: BaseException, *, reason: str):
        super().__init__(str(error))
        self.processing_reason = reason
        for name in ("body", "code", "type", "status_code", "response", "stream_usage", "response_body_error",
                     "_chat_usage_receipt"):
            if hasattr(error, name):
                setattr(self, name, getattr(error, name))


class YieldedToOwnerTurn(RuntimeError):
    """The host closed this send's connection itself, to give a local engine to a turn the owner awaits
    (``model_concurrency``): sent, its work stopped at the model's next batch, no answer. A known outcome, never a
    provider failure, an unknown outcome or a control stop; the same prepared request goes again behind that turn.
    Raised without a cause: the cut send's own error (a stream cut after output among them) is not this outcome's
    fact, only its type name stays for diagnostics (``cut_error``)."""

    code = "yielded_to_owner_turn"

    def __init__(self, message: str = "", *, cut_error: str = ""):
        super().__init__(message)
        self.cut_error = cut_error


def is_processing_refusal(error: Any) -> bool:
    """Only the tier retry may handle these refusals, and only with proof of no work."""
    return isinstance(error, ProcessingNotStarted) or getattr(error, "processing_refusal_conflict", False)


# The httpx errors raised before any request byte can leave. ProxyError is tunnel establishment (CONNECT/SOCKS)
# failing before any provider request exists: pre-dispatch by construction, like connects.
CONNECT_PHASE = ("ConnectError", "ConnectTimeout", "PoolTimeout", "ProxyError")


def _connect_phase_types() -> tuple:
    try:
        import httpx
    except Exception:  # pragma: no cover - httpx ships with the runtime
        return ()
    return tuple(getattr(httpx, name) for name in CONNECT_PHASE)


def is_pre_dispatch_transport_failure(exc: BaseException) -> bool:
    """Return true only for exceptions raised before request bytes can be sent."""
    if is_processing_refusal(exc):
        return False
    if isinstance(exc, ProviderNotDispatched):
        return True
    if not (safe_types := _connect_phase_types()):  # pragma: no cover - httpx ships with the runtime
        return False
    seen: set[int] = set()
    current: BaseException | None = exc
    while isinstance(current, BaseException) and id(current) not in seen:
        seen.add(id(current))
        if is_processing_refusal(current):
            return False
        if isinstance(current, safe_types):
            return True
        # Only an explicit ``raise ... from ...`` chain carries transport
        # provenance.  Implicit ``__context__`` also links a later fallback
        # exception to the previous provider leg, which would misclassify a
        # dispatched read timeout as a pre-dispatch connect failure.
        current = current.__cause__
    try:
        import requests
        import urllib3

        if isinstance(exc, requests.exceptions.ConnectTimeout):
            return True
        if not isinstance(exc, requests.exceptions.ConnectionError):
            return False
        # requests.exceptions.ProxyError subclasses ConnectionError; both the
        # direct and the proxied connect failure arrive as MaxRetryError args.
        for value in getattr(exc, "args", ()):
            if isinstance(value, urllib3.exceptions.MaxRetryError):
                reason = getattr(value, "reason", None)
                if isinstance(reason, urllib3.exceptions.ConnectTimeoutError):
                    return True
                if isinstance(reason, urllib3.exceptions.ProxyError):
                    # An unreachable proxy is a pre-dispatch fact only with
                    # nested connect-time evidence (NewConnectionError is a
                    # ConnectTimeoutError subclass); a proxy HTTP response or
                    # a post-dispatch read failure never matches.
                    nested = getattr(reason, "original_error", None)
                    if isinstance(nested, (
                        urllib3.exceptions.ConnectTimeoutError,
                        urllib3.exceptions.NewConnectionError,
                    )):
                        return True
    except Exception:  # pragma: no cover - optional transport dependency
        pass
    return False


def _capture_on_chain(error: BaseException) -> Any:
    """Read the explicit chain, never the contextvar's possibly unrelated last capture."""
    seen: set = set()
    while isinstance(error, BaseException) and id(error) not in seen:
        if (capture := getattr(error, "physical_attempt_capture", None)) is not None:
            return capture
        seen.add(id(error))
        error = error.__cause__
    return None


def stream_incomplete_on_chain(error: BaseException, *, exclude_rejected: bool = False) -> bool:
    """Read the stream fact; terminal local rejection keeps its separate policy."""
    seen: set[int] = set()
    current: BaseException | None = error
    while isinstance(current, BaseException) and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "stream_incomplete", False):
            return not (exclude_rejected and getattr(current, "stream_rejected", False))
        current = current.__cause__
    return False


def connection_failed(error: BaseException | None) -> bool:
    """Whether the explicit chain holds a connection's own failure: its words are the library's (a proxy that refused
    the tunnel, the host's name), never the provider's."""
    import httpx
    import requests

    seen: set[int] = set()
    while isinstance(error, BaseException) and id(error) not in seen:
        if isinstance(error, (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ProxyError,
                              requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
            return True
        seen.add(id(error))
        error = error.__cause__
    return False


def stream_rejected_on_chain(error: BaseException) -> bool:
    """Whether the chain's stream fact is a terminal local rejection (``RejectedProviderStream``, a provider frame
    without a status): complete wire judged unusable, a known unsuccessful end, never an interruption."""
    return stream_incomplete_on_chain(error) and not stream_incomplete_on_chain(error, exclude_rejected=True)


def outcome_unknown_on_chain(error: BaseException) -> bool:
    """Whether the response is incomplete or has no terminal provider fact.

    Provider-independent: a generic API exception, or a wrapper whose explicit
    cause carries the capture, reads exactly like the typed Claudexor error.
    A received price can settle money while the response remains incomplete.
    """
    capture = _capture_on_chain(error)
    if (ended := captured_interrupted_batch_end(capture, error)) is not None:
        return not ended
    return (stream_incomplete_on_chain(error, exclude_rejected=True)
            or getattr(capture, "state", None) in {"dispatched", "unresolved"})


def attempt_end_known(capture: Any, error: BaseException | None) -> bool:
    """Whether an ended attempt can never answer later, so a further send cannot overlap it.

    It never left the host, its response came back (an unpriced one too: money is not the
    response), its provider or engine answered with a typed status before any model output,
    or its failure settled. No answer, a declared timeout, an abandoned receiver, a typed
    unknown outcome or a stream cut after output stay unknown. Never a retry decision.
    """
    if capture is None:
        return False
    if capture.state == "released" or error is None:
        return True
    if (ended := captured_interrupted_batch_end(capture, error)) is not None:
        return ended
    receipt = getattr(error, "stream_receipt", None)
    quiet = isinstance(receipt, dict) and receipt.get("model_output_received") is False
    if (getattr(error, "receiver_abandoned", False) or getattr(error, "explicit_timeout", False)
            or getattr(error, "code", "") == "model_outcome_unknown"
            or (stream_incomplete_on_chain(error, exclude_rejected=True) and not quiet)):
        return False
    status = capture.provider_status_code
    return capture.state == "settled" or (type(status) is int and status >= 400)


def lost_answer_on_chain(error: BaseException) -> bool:
    """A sent attempt with a cut stream or no known reply. A price alone cannot close a cut stream.

    Callers handle typed provider errors first: a numeric error frame can also mark a stream incomplete.
    """
    capture = _capture_on_chain(error)
    return (getattr(capture, "state", None) in {"dispatched", "settled", "unresolved"}
            and not stream_rejected_on_chain(error) and outcome_unknown_on_chain(error)
            and (stream_incomplete_on_chain(error)
                 or not (attempt_end_known(capture, error) or http_response_on_chain(error))))


_REFUSAL_STREAM_BINDING_CONFLICTS = ("generation_conflict", "generation_binding_error")


def returned_refusal_conflicts(capture: Any, body: Any, status: int | None) -> bool:
    """A terminal body cannot erase contrary work or framing in its own assembly receipt."""
    from ouroboros._usage_response import refusal_body_conflicts

    receipt = body.get("_stream_receipt") if isinstance(body, dict) else None
    if isinstance(receipt, dict) and (receipt.get("attempt_id") != getattr(capture, "attempt_id", "")
            or receipt.get("complete") is not True or receipt.get("model_output_received") is True
            or receipt.get("refusal_prior_work") or any(receipt.get(key) for key in _REFUSAL_STREAM_BINDING_CONFLICTS)):
        return True
    return refusal_body_conflicts(body, status, provider=getattr(capture, "provider", ""))


def stream_refusal_pre_output(capture: Any, error: Any, *, verdict_body: Any = None) -> bool:
    """A provider error frame and its attempt's receipt agree that no work began. Only the router re-ask passes
    a verdict body without its routing receipt; the original frame and all earlier work reports stay intact."""
    from ouroboros._usage_response import refusal_body_conflicts

    attempt_id, provider = getattr(capture, "attempt_id", ""), getattr(capture, "provider", "")
    receipt = getattr(error, "stream_receipt", None)
    return bool(attempt_id and isinstance(receipt, dict) and receipt.get("attempt_id") == attempt_id
                and receipt.get("model_output_received") is False and receipt.get("refusal_prior_work") is False
                and not any(receipt.get(key) for key in _REFUSAL_STREAM_BINDING_CONFLICTS)
                and not (getattr(error, "receiver_abandoned", False) or error.explicit_timeout or private_batch_diagnostic(error))
                and not refusal_body_conflicts(error.body if verdict_body is None else verdict_body,
                                               None if error.stream_rejected else error.status_code, provider=provider)
                and not any(refusal_body_conflicts(report, provider=provider) for report in error.stream_prior_usage or ()))


def quiet_stream_verdict(capture: Any, error: BaseException | None) -> bool:
    """The provider's own terminal stream frame without an HTTP-shaped status (its 200 sentinel), read before any
    model output of this very attempt: its request ended whatever its bill, which an unpriced frame leaves
    ``unresolved``. Only key recovery reads it (``SendRefusals``, ``confirmed_api_key_refusal``)."""
    receipt = getattr(error, "stream_receipt", None)
    return bool(capture is not None and capture.state in {"settled", "unresolved"}
                and getattr(error, "stream_rejected", False) is True and isinstance(receipt, dict)
                and receipt.get("attempt_id") == capture.attempt_id and receipt.get("model_output_received") is False
                and not (getattr(error, "receiver_abandoned", False) or getattr(error, "explicit_timeout", False)))


def _requests_transport_cause(exc: BaseException) -> Any:
    """The innermost typed transport failure inside a requests wrapper, or None.

    The Anthropic-native lane reads its body through requests, plain or streamed.
    The wrapper is ``ConnectionError`` while the request is in flight and when the
    body falls silent (``ReadTimeoutError``), and ``ChunkedEncodingError`` when
    urllib3 signals a ``ProtocolError`` while the BODY is being read.
    ``ChunkedEncodingError`` does NOT subclass ``ConnectionError`` (its MRO goes
    straight to ``RequestException``), so it has to be named here; it can only
    carry a body-read failure, so include it in diagnostic cause reporting.

    requests keeps the urllib3 error as the wrapper's first argument, urllib3
    keeps the socket's own error in the args of its ``ProtocolError`` and a
    wrapped failure as ``reason`` on ``MaxRetryError``; none of it is on the
    wrapper's ``__cause__``, and ``__context__`` may be an earlier failure
    already recovered from, so it is never read. The deepest match wins, so the
    durable cause type is the most specific fact (``ConnectionResetError`` over
    ``ProtocolError``, which alone may also mean malformed framing). A
    proxy-tunnel failure (a requests or urllib3 ``ProxyError`` anywhere on the
    walk) is not diagnosed as a lost provider response: the tunnel failed.
    The returned cause is evidence for reporting, not a decision to send again.
    """
    try:
        import requests
        import urllib3
    except Exception:  # pragma: no cover - optional transport dependency
        return None
    if not isinstance(exc, (
        requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError,
    )) or isinstance(
        exc, (requests.exceptions.Timeout, requests.exceptions.ProxyError),
    ):
        return None
    # ``http.client.RemoteDisconnected`` is a ``ConnectionResetError``.
    typed = (urllib3.exceptions.ProtocolError, urllib3.exceptions.ReadTimeoutError,
             ConnectionResetError, ConnectionAbortedError, BrokenPipeError)
    found = None
    pending = list(getattr(exc, "args", ()))
    while pending:
        value = pending.pop(0)
        if isinstance(value, (urllib3.exceptions.ProxyError, requests.exceptions.ProxyError)):
            return None
        if isinstance(value, typed):
            found = value
        if isinstance(value, BaseException):
            pending.extend((*getattr(value, "args", ()), getattr(value, "reason", None)))
    return found


# Keep the original checkpoint field and payload: the previous body uses both
# the identity and the original repeat metadata when it reads a saved round.
RESTORED_UNKNOWN_ROUND_KEY = "_transport_deaths"
LEGACY_RESUME_SEND_KEY = "_legacy_resume_send"


def legacy_transport_round(usage: Mapping[str, Any]) -> dict | None:
    """Read old evidence without interpreting its count/backoff as a new grant."""
    old = usage.get(RESTORED_UNKNOWN_ROUND_KEY)
    return old if isinstance(old, dict) else None


def round_provider_outcome_unknown(usage: Mapping[str, Any]) -> bool:
    """Read the round's terminal evidence, not eligibility for recovery."""
    return (legacy_transport_round(usage) is not None or bool(usage.get("_pending_transport_outcome"))
            or usage.get("_last_llm_error_kind") == "provider_outcome_unknown")


def round_call_tail(usage: Mapping[str, Any], round_idx: int | None):
    """Newest first, never reading the outcomes of earlier rounds or executions."""
    if round_idx is not None and (execution := usage.get("execution_id")):
        round_id = f"{execution}:round:{round_idx}"
        for row in reversed(usage.get("llm_call_refs") or ()):
            if row.get("round_id") != round_id:
                break
            yield row


def last_call_id(usage: Mapping[str, Any], round_idx: int | None) -> str:
    """The round's latest recorded call, whatever its end: a lap set after it is spent by the next one."""
    return str(next(round_call_tail(usage, round_idx), {}).get("llm_call_id") or "")


def lost_answer_id(row: Mapping[str, Any]) -> str:
    """An incomplete answer can have a settled price; a released call cannot lose an answer."""
    if (row.get("failure_code") == "provider_outcome_unknown" and row.get("attempt_custody_state") != "released"
            and (row.get("attempt_end_known") is not True or row.get("stream_incomplete") is True)):
        return row.get("physical_attempt_id") or ""
    return ""


def round_lost_answers(usage: Mapping[str, Any], round_idx: int | None, *, answered: bool = False) -> dict:
    """This round's unique, physically sent losses; a usable reply closes their retry scope."""
    lost = {}
    for row in round_call_tail(usage, round_idx):
        if row.get("usable_reply"):
            if not answered:
                break
            answered = False  # allow the very reply whose recovery is being reported
        if attempt := lost_answer_id(row):
            lost.setdefault(attempt, row)
    return lost


def restore_round_loss(usage: dict, round_idx: int | None, *, own_end: bool = False) -> int:
    """Count the round's losses and restore the newest one's outstanding custody at a no-answer terminal.

    ``own_end``: the round ends on its latest failure, not on a wait, a control or a host veto. A refusal received
    after the newest loss then keeps its own cause (its key, price or quota notice) beside the count."""
    lost = round_lost_answers(usage, round_idx)
    if lost and not usage.get("_pending_transport_outcome"):
        attempt, row = next(iter(lost.items()))
        latest = next((call for call in round_call_tail(usage, round_idx) if call.get("resource_refusal")
                       or call.get("failure_code") and not _unsent_call(call)), row)
        if own_end and latest is not row and (latest.get("resource_refusal") or received_terminal_failure(latest)):
            return len(lost)
        previous = (usage.get("transport_recovery") or {}).get("previous_attempt") or {}
        keys = ("round_id", "physical_attempt_id", "attempt_custody_state", "attempt_end_known", "operation_id",
                "model", "model_role", "use_local", "requested_profile", "connection_revision", "request_ref")
        usage["_pending_transport_outcome"] = {
            **{k: row[k] for k in keys if k in row}, "route": row.get("observed_route") or {}, "outcome": "unknown",
            **(previous if previous.get("physical_attempt_id") == attempt else {})}
    return len(lost)


def lost_answer_words(count: int) -> str:
    return f"{count} lost {'answer' if count == 1 else 'answers'}; unreported cost remains unknown."


def restored_loss_words(usage: dict, round_idx: int | None) -> str:
    """The line a Stop or a deadline adds to its own ending for this round's lost answers, their custody restored."""
    lost = restore_round_loss(usage, round_idx)
    return "\n" + lost_answer_words(lost) if lost else ""


def ended_provider_failure(failure: dict) -> bool:
    """Terminal wire evidence is independent of the attempt's accounting state; a received 408/504 is such an end,
    a local timeout is not."""
    state = failure.get("attempt_custody_state")
    return (state in {"settled", "unresolved", "dispatched"}
            and failure.get("attempt_end_known", state == "settled") is True and not failure.get("explicit_timeout"))


def received_terminal_failure(failure: dict) -> bool:
    """The wire gave a cause, even if its timeout frame does not prove the request ended."""
    return ended_provider_failure(failure) or failure.get("reported_stream_timeout") is True


def restorable_provider_failure(failure: dict) -> bool:
    """The existing recovery rail restores raised refusals; returned bodies add diagnosis, not recovery rights."""
    return not failure.get("reply_returned") and ended_provider_failure(failure)


def _unsent_call(row):
    """The call's final physical send never left; an earlier wire variant of it may have (``mixed_call``)."""
    return (row.get("attempt_custody_state") == "released" or row.get("size_refused_before_dispatch")
            or row.get("provider_not_dispatched"))


def mixed_call(row) -> bool:
    """An unsent end over a sent earlier variant of the same call: neither "$0" nor "was not sent" is true of it."""
    return bool(row.get("recovery_call_has_unreleased_attempt") and _unsent_call(row))


def sent_in_round(usage: Mapping[str, Any], round_idx: int | None) -> bool:
    """Whether some request of this round provably left, on any route; a row without custody proves nothing."""
    return any(row.get("recovery_call_has_unreleased_attempt")
               or (not _unsent_call(row) and row.get("attempt_custody_state") in {"dispatched", "settled", "unresolved"})
               for row in round_call_tail(usage, round_idx))


def restore_transport_round(usage: dict) -> None:
    """Keep the saved retry flag false for older readers after rollback."""
    if legacy_transport_round(usage) is not None:
        usage["_last_llm_retry_same_request"] = False


def arm_legacy_resume(usage: dict, task_id: str, round_idx: int, grant: Mapping[str, Any]) -> None:
    """Travel with the consumed grant, not with the historical counter."""
    old = legacy_transport_round(usage)
    round_id = f"{usage.get('execution_id')}:round:{round_idx}"
    grant_id = grant.get("grant_id")
    if (old and old.get("round_id") == round_id and grant_id and grant.get("authority") == "explicit_resume"
            and (legacy_resume_send(usage, round_idx) or {}).get("grant_id") != grant_id):
        usage[LEGACY_RESUME_SEND_KEY] = dict(task_id=task_id, round_idx=round_idx, round_id=round_id, grant_id=grant_id)


def legacy_resume_send(usage: Mapping[str, Any], round_idx: int) -> dict | None:
    """This round's Resume claim. A usable reply ends it with the old evidence (``loop_llm_call``), so the rest of the
    round (its tools, Wrap up, a delivery candidate) runs as any round does."""
    record = usage.get(LEGACY_RESUME_SEND_KEY)
    return record if isinstance(record, dict) and record.get("round_idx") == round_idx else None


def prepare_legacy_round(usage: dict, round_idx: int) -> None:
    if legacy_resume_send(usage, round_idx) is None:
        usage.pop(LEGACY_RESUME_SEND_KEY, None)
        old = legacy_transport_round(usage)
        if old is not None and old.get("round_id") != f"{usage.get('execution_id')}:round:{round_idx}":
            usage.pop(RESTORED_UNKNOWN_ROUND_KEY, None)


def legacy_resume_send_available(record: Mapping[str, Any], task_id: str, round_id: str) -> bool:
    """Only a positive release of this reservation proves another send is still owed."""
    if (record.get("task_id"), record.get("round_id")) != (task_id, round_id) or not record.get("grant_id"):
        return False
    if not (attempt_id := record.get("attempt_id")):
        return True
    from ouroboros import usage_store

    try:
        with usage_store.read(record["ledger_root"], allow_stale=True) as txn:
            row = txn.attempt(attempt_id)
    except Exception:
        log.warning("Legacy Resume cannot read release for its physical attempt %s", attempt_id, exc_info=True)
        return False
    return bool(row and row.get("task_id") == task_id and row.get("state") == "released")


def legacy_resume_held(usage: Mapping[str, Any], task_id: str, round_idx: int) -> bool:
    if (record := legacy_resume_send(usage, round_idx)) is not None:
        return not legacy_resume_send_available(record, task_id, f"{usage.get('execution_id')}:round:{round_idx}")
    return legacy_transport_round(usage) is not None


def claim_legacy_resume_send(record: dict, task_id: str, round_id: str, reservation: Any) -> None:
    from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed
    from ouroboros.working_checkpoint import save_model_call

    if not legacy_resume_send_available(record, task_id, round_id):
        raise PhysicalAttemptPreconditionFailed("legacy Resume send already claimed", attempt_id=reservation.attempt_id)
    record.update(attempt_id=reservation.attempt_id, ledger_root=str(reservation.drive_root))
    save_model_call(require_scope=True)  # after local admission; before mark_dispatched and wire send


@dataclass(frozen=True)
class LegacyResumeSend:
    """The restored round's write-ahead claim at the common dispatch boundary."""

    record: dict
    task_id: str
    round_id: str
    auth_reissue: bool = True
    prefer_alternating: bool = False  # explicit ordinary Resume only; no change to the claim or its recovery

    def __call__(self, reservation: Any) -> None:
        claim_legacy_resume_send(self.record, self.task_id, self.round_id, reservation)

    def owns_attempt(self, task_id: str, attempt_id: str, capture: Any) -> bool:
        return bool(attempt_id and task_id == self.task_id
                    and getattr(capture, "attempt_id", None) == self.record.get("attempt_id") == attempt_id)


# A round's timeout repeat ({"round_id", "first": the timed-out attempt's failure row, "budget_spent"}), written when
# it is planned or refused: while it stands the round makes no call but that repeat; only a usable response clears it.
TIMEOUT_REPEAT_KEY = "_llm_timeout_repeat"


def timeout_repeat_blocked(usage: Dict[str, Any]) -> bool:
    """A restored dispatch has no answer receipt; neither a new ID nor round renews it. A restored grant whose timed-out
    attempt carried my Max ask (``max_ask``) sends nothing either and stays as restored: a restore prepares that ask
    anew and keeps no exact bytes to resend. Other grants keep their repeat."""
    record = usage.get(TIMEOUT_REPEAT_KEY) or {}
    state = record.get("state")
    if state not in {"dispatched", "spent"} and not (state == "granted" and record.get("recovered") and record.get("max_ask")):
        return False
    failure = record.get("repeat") or (dict(record.get("first") or {}) if state == "granted" else {})
    if record["state"] == "dispatched":
        failure = {**failure, "failure_code": "provider_outcome_unknown",
                   "error": "Repeat dispatch was recorded; its provider outcome is UNKNOWN."}
        record["repeat"] = failure
    usage.update(execution_status="infra_failed", reason_code="provider_unavailable",
                 _last_llm_failure=failure, _last_llm_error_kind=failure.get("failure_code", "provider_unavailable"),
                 _last_llm_error=failure.get("error", ""))
    return True


def claim_timeout_repeat(usage: Dict[str, Any], call_ids: Dict[str, Any], reservation: Any) -> None:
    """Consume the grant before dispatch; the reservation is not a wire receipt."""
    from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed
    from ouroboros.working_checkpoint import save_model_call

    record = usage[TIMEOUT_REPEAT_KEY]
    if record.get("state") != "granted":
        raise PhysicalAttemptPreconditionFailed("timeout repeat already dispatched")
    record.update(state="dispatched", repeat={**call_ids, "physical_attempt_id": reservation.attempt_id,
                                              "attempt_custody_state": "reserved"})
    save_model_call()


# A same-model repeat granted over my Max ask (``TIMEOUT_REPEAT_KEY`` with ``max_ask``) pays for one
# exact resend: the candidate its seam admitted, rendered in Max, to the recipient its timed-out attempt was bound for.
REPEAT_CHANGED = "timeout_repeat_changed"  # the spent repeat's failure code where its seam refused anything else
WITHHELD_REPEAT = "it held rows of a linked conversation this work may not show now"  # ``withheld`` below


def exact_repeat_grant(asked: Any, sent: Any, attempt_id: Any) -> Dict[str, Any]:
    """A repeat over my Max ask binds the admitted digest and its timed-out attempt's recipient."""
    own = sent if attempt_id and getattr(sent, "attempt_id", None) == attempt_id else None
    return {"max_ask": asked, "recipient": _recipient_digest(own)} if asked else {}


def _recipient_digest(attempt: Any) -> str:
    """One digest of ``compact_context.bound_for`` (provider, model, account, opaque target binding); "" binds none."""
    from ouroboros.tools.compact_context import bound_for

    bound = bound_for(attempt)
    return hashlib.sha256(json.dumps(bound, separators=(",", ":")).encode("utf-8")).hexdigest() if bound else ""


def exact_repeat_admission(record: Any, then: Any = None, call_ids: Any = None, *, withheld: bool = False) -> Any:
    """The final wire copy's admission while ``record`` is a repeat granted over my Max ask: its request goes only as
    the candidate that timed out, rendered in Max, bound for the same recipient. Any other is never sent: the grant is
    spent and saved before the seam releases its reservation, and the refusal hands the round over
    (``helper_recovery.retry_handover``). ``withheld``: the repeat's own bytes hold a row of a linked conversation this work
    may not show now (``held_note_relay.revalidate_acting``); any granted repeat is refused so. ``then``, the
    caller's own admission, follows it; with no such grant it is returned as the whole admission, unchanged."""
    if not isinstance(record, dict) or not (record.get("max_ask") or withheld):
        return then

    def admit(request: Any, candidate: Any, reservation: Any) -> None:
        rendered = getattr(getattr(request, "physical_context", None), "rendered_mode", "")
        why = (WITHHELD_REPEAT if withheld else "it was no longer prepared in Max" if rendered != "max"
               else "its prepared request was no longer the one that timed out"
               if request.candidate_raw_sha256 != record["max_ask"]
               else "it was not bound for the recipient that timed out"
               if not record.get("recipient") or _recipient_digest(request) != record["recipient"] else "")
        if why:
            from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed
            from ouroboros.working_checkpoint import save_model_call

            record.update(state="spent", repeat={**(call_ids or {}), "physical_attempt_id": reservation.attempt_id,
                                                 "failure_code": REPEAT_CHANGED, "error": why})
            save_model_call()  # before the seam's release: no restart reads this grant as still open
            refusal = PhysicalAttemptPreconditionFailed(why, attempt_id=reservation.attempt_id)
            refusal.timeout_repeat_changed = True
            raise refusal
        if then is not None:
            then(request, candidate, reservation)

    return admit


def release_pre_dispatch_attempt(reservation: Any, exc: BaseException, *, expected_revision: int | None = None,
                                 expected_seq: int | None = None) -> str:
    """Release on typed no-dispatch proof. The state the row is in now: a lost CAS returns the other writer's;
    "" without the proof or after a failed write."""
    if not is_pre_dispatch_transport_failure(exc):
        return ""
    from ouroboros.usage_accounting import _transition

    try:
        row = _transition(
            reservation,
            "released",
            _allow_dispatched_release=True,
            _expected_revision=expected_revision,
            _expected_seq=expected_seq,
            reason=f"before_dispatch_failed:{type(exc).__name__}",
        )
    except Exception:
        log.exception("Failed to release pre-dispatch physical attempt")
        return ""
    return row["state"]


def _provider_error_type(error: BaseException, capture: Any) -> str:
    """The provider's own error type: an explicit ``type`` on the error or its causes (Claudexor's
    vendorCode), else the capture's value unless that is only an exception class name on the chain,
    which ``_provider_exception_facts`` substitutes for the classifier as provenance, not a vendor code."""
    names: set = set()
    seen: set = set()
    current: Any = error
    while isinstance(current, BaseException) and id(current) not in seen:
        seen.add(id(current))
        names.add(type(current).__name__)
        explicit = getattr(current, "type", None)
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        current = current.__cause__
    captured = str(getattr(capture, "provider_error_type", "") or "")
    return "" if captured in names else captured


def attempt_custody_event_fields(error: BaseException) -> dict:
    """Additive custody binding for durable error events (nanny-leaf S3).

    The physical-attempt capture already rides the exception; without these
    fields the durable ``llm_api_error`` row cannot be joined to the attempt
    ledger, and the transport class of a wrapped cause (ConnectError vs
    RemoteProtocolError) is unrecoverable after the fact. A failed stream adds
    its decoder's typed facts: generation id, whether model output had arrived,
    and an explicit provider timeout. Bounded type names and identifiers only —
    never raw cause text.
    """
    capture = _capture_on_chain(error)
    fields: dict = {}
    if capture is not None:
        fields["physical_attempt_id"] = str(getattr(capture, "attempt_id", "") or "")
        fields["attempt_custody_state"] = str(getattr(capture, "state", "") or "")
        fields["attempt_end_known"] = attempt_end_known(capture, error)
        if stream_incomplete_on_chain(error):
            fields["stream_incomplete"] = True
    if not private_batch_diagnostic(error) and (provider_error_type := _provider_error_type(error, capture)):
        fields["provider_error_type"] = provider_error_type
    receipt = getattr(error, "stream_receipt", None)
    receipt = receipt if isinstance(receipt, dict) else {}
    if isinstance(receipt.get("generation_id"), str) and receipt["generation_id"]:
        fields["generation_id"] = receipt["generation_id"]
    if receipt.get("model_output_received") is True:
        fields["model_output_received"] = True
    if getattr(error, "explicit_timeout", False) is True:
        fields["explicit_timeout"] = True
    # Walk explicit causes and the typed requests causes held in args/reason.
    seen = set()
    current: Any = error
    while isinstance(current, BaseException) and id(current) not in seen:
        seen.add(id(current))
        cause = _requests_transport_cause(current)
        module = type(current).__module__ or ""
        if cause is not None:
            fields["transport_cause_type"] = type(cause).__name__
            break
        if current is not error and (module.split(".")[0] in (
            "httpx", "httpcore", "requests", "urllib3", "ssl", "socket", "anyio",
        ) or (module == "builtins" and isinstance(current, (ConnectionError, TimeoutError)))):
            fields["transport_cause_type"] = type(current).__name__
            break
        current = current.__cause__
    return fields


def processing_transport_modes(target: Mapping[str, Any]) -> tuple[str, ...] | None:
    """Modes this adapter can transmit, not an entitlement of the selected model or key.

    Sources checked 2026-11-17: https://openrouter.ai/docs/guides/features/service-tiers
    lists ``service_tier=ultrafast`` on OpenRouter Chat; https://developers.openai.com/api/docs/guides/ultrafast-mode
    shows it on direct Responses HTTP. We do not send Ultra on direct Chat. Recheck the guide for the exact
    surface before widening it. Stale support can send a refused preference; stale absence can hide a usable tier.
    """
    from ouroboros.openai_responses import responses_route

    provider = target.get("provider")
    surface = target.get("api_surface")
    chat = surface in (None, "", "chat_completions", "chat.completions")
    if chat and provider in {"local", "deepseek", "minimax", "zai", "aimlapi", "cloudru", "gigachat", "openai-compatible"}:
        # These host adapters offer ordinary service without a native preference field.
        return ("standard",)
    if provider_reported_cost_only(target):
        return None
    if provider == "openrouter" and chat:
        return ("standard", "economy", "fast", "ultrafast")
    if provider == "openai":
        if responses_route(target):
            return ("standard", "economy", "fast", "ultrafast")
        if chat:
            return ("standard", "economy", "fast")
    if provider == "anthropic" and surface in (None, "", "messages"):
        return ("standard", "fast")
    return None


def provider_reported_cost_only(target: Mapping[str, Any]) -> bool:
    """A compatible endpoint does not share the public provider's tariff or prompt cache. AI/ML API has no tariff here:
    only an amount its reply reports prices it, so its error body with zero counts is no free rejection (07)."""
    provider = target.get("provider")
    if provider == "openrouter":
        return not is_public_openrouter_api(target.get("base_url"))
    public_base = {
        "openai": "https://api.openai.com/v1",
        "anthropic": "https://api.anthropic.com/v1", "cloudru": "https://foundation-models.api.cloud.ru/v1",
    }.get(provider)
    return provider in ("openai-compatible", "aimlapi") or (
        public_base is not None and str(target.get("base_url") or "").rstrip("/") != public_base)


# The OpenRouter ``provider`` fields the host itself sends as filters (``openrouter_chat_routing``:
# ``require_parameters``, its evidence in that docstring; ``allow_fallbacks``, ``_OR_PROVIDER_PRESETS``).
_FILTER_ROUTING = frozenset({"require_parameters", "allow_fallbacks"})


def routing_admits_any_endpoint(routing: Any, *, flex: bool = False) -> bool:
    """Whether an OpenRouter ``provider`` object may let a call be billed outside its tier pool
    (``pricing.processing_pool``), so only the model's whole endpoint list bounds it. No routing admits nothing; a
    filter only drops endpoints, except under Flex, where dropping every Flex endpoint may route the call normally.
    Any other field (an order, an only/ignore list, a sort or price rule) or an unreadable value may admit any."""
    if not routing:
        return False
    return not isinstance(routing, dict) or bool(set(routing) - _FILTER_ROUTING) or flex


def sealed_provider_routing(payload: Mapping[str, Any]) -> Any:
    """The ``provider`` routing object this exact candidate carries (``extra_body``, the SDK's carrier), else None."""
    extra = payload.get("extra_body")
    return extra["provider"] if isinstance(extra, dict) and "provider" in extra else payload.get("provider")


# Parts billed as text tokens: plain text, a refusal, and Messages' own tool calls and thinking.
_TEXT_CONTENT_TYPES = frozenset({"text", "input_text", "output_text", "refusal", "tool_use", "thinking",
                                 "redacted_thinking"})
_NESTED_TOOL_RESULT_TYPES = frozenset({"tool_result", "function_call_output"})
_NONTEXT_CONTENT_KEYS = frozenset({"image_url", "image", "input_audio", "audio", "video_url", "video", "file", "source"})


def _has_nontext_content(value: Any) -> bool:
    """Fail-closed check for any non-text media block inside message or tool-result content."""
    if not isinstance(value, list):
        return False
    for item in value:
        if isinstance(item, list):
            if _has_nontext_content(item):
                return True
            continue
        if not isinstance(item, Mapping):
            continue
        part_type = item.get("type")
        if part_type is not None:
            norm = str(part_type).strip().lower()
            if norm not in _TEXT_CONTENT_TYPES:
                if norm in _NESTED_TOOL_RESULT_TYPES and "content" in item:
                    if _has_nontext_content(item.get("content")):
                        return True
                    continue
                return True
        elif any(key in item for key in _NONTEXT_CONTENT_KEYS):
            return True
        if _has_nontext_content(item.get("content")):
            return True
    return False


def carries_nontext_output(payload: Mapping[str, Any]) -> bool:
    """Whether this candidate requests non-text output modalities (image/audio generation)."""
    extra = payload.get("extra_body") if isinstance(payload.get("extra_body"), Mapping) else {}
    for carrier in (payload, extra):
        if "modalities" in carrier and carrier["modalities"] is not None:
            modalities = carrier["modalities"]
            if not isinstance(modalities, (list, tuple)) or any(
                    not isinstance(mode, str) or mode.strip().lower() != "text" for mode in modalities):
                return True
        for key in ("audio", "image_config"):
            if key in carrier and carrier[key] is not None and carrier[key] is not False:
                return True
    return False


def carries_nontext_input(payload: Mapping[str, Any]) -> bool:
    """Whether this candidate carries non-text media input blocks (image/audio/video/file, an Ollama message's
    ``images``)."""
    extra = payload.get("extra_body") if isinstance(payload.get("extra_body"), Mapping) else {}
    for carrier in (payload, extra):
        for seq in (carrier.get("messages"), carrier.get("input")):
            if not isinstance(seq, list):
                continue
            for item in seq:
                if not isinstance(item, Mapping):
                    continue
                if (item.get("images") or _has_nontext_content(item.get("content"))
                        or _has_nontext_content(item.get("output"))):
                    return True
                item_type = str(item.get("type") or "").strip().lower()
                if item_type and item_type not in ("message", "function_call", "function_call_output", "reasoning",
                                                   "item_reference", *_TEXT_CONTENT_TYPES):
                    return True
    return False


def carries_nontext_modality(payload: Mapping[str, Any]) -> bool:
    """Whether this candidate carries non-text input blocks or requests non-text output modalities."""
    return carries_nontext_output(payload) or carries_nontext_input(payload)


def carries_add_on_charge(payload: Mapping[str, Any]) -> bool:
    """Whether this candidate asks an OpenRouter server-side add-on billed per use beside its tokens: a server tool
    (``openrouter:web_search``), a plugin, ``web_search_options`` (even ``{}``) or the ``:online`` model shortcut.
    No token tariff bounds that charge; reading one more carrier as an add-on only leaves a price unknown,
    never narrows a request."""
    extra = payload.get("extra_body") if isinstance(payload.get("extra_body"), Mapping) else {}
    for carrier in (payload, extra):
        plugins = carrier.get("plugins")
        if plugins and plugins != list(CONTEXT_COMPRESSION_OFF):
            return True
        if ("web_search_options" in carrier and carrier["web_search_options"] is not None
                and carrier["web_search_options"] is not False):
            return True
        tools = carrier.get("tools")
        if isinstance(tools, list) and any(
                isinstance(tool, Mapping) and str(tool.get("type") or "").startswith("openrouter:") for tool in tools):
            return True
    return str(payload.get("model") or "").endswith(":online")


def attempt_pricing_fields(target: dict, payload: dict) -> dict:
    """Price the final carrier as sent. Only a genuine omission on public OpenRouter selects the whole pool; a tier
    pool admits what this payload's own routing admits (a recovery rung's ``only`` included), never a later setting;
    an add-on charge or non-text modality leaves the price unknown. The owner's tariff for a route no catalog prices is
    pinned beside these facts (``manual_pricing.attempt_fields``), never changing them."""
    from ouroboros.manual_pricing import attempt_fields

    owned = attempt_fields(target, payload)
    if provider_reported_cost_only(target):
        return {"provider_reported_cost_only": True, **owned}
    if target.get("provider") == "cloudru":
        from ouroboros.llm_pricing import cloudru_attempt_catalog

        return {"cloudru_catalog": cloudru_attempt_catalog(target), "has_nontext_input": carries_nontext_modality(payload)}
    if target.get("provider") != "openrouter":
        return owned
    if carries_add_on_charge(payload) or carries_nontext_output(payload):
        return {"force_unknown_reservation": True, "unpriced_add_on": True}
    nontext = {"has_nontext_input": True} if carries_nontext_input(payload) else {}
    extra = payload.get("extra_body")
    carrier = extra if isinstance(extra, dict) and "service_tier" in extra else payload
    if "service_tier" not in carrier:
        return {**nontext, "estimate_ordinary_pool": True}
    if carrier["service_tier"] not in ("default", "flex", "priority", "ultrafast"):
        return {**nontext, "force_unknown_reservation": True}
    return {**nontext, "provider_routing_pinned": routing_admits_any_endpoint(
        sealed_provider_routing(payload), flex=carrier["service_tier"] == "flex")}


def submitted_processing_mode(target: Dict[str, Any], payload: Dict[str, Any]) -> str:
    """Read the actual native carrier, never infer execution from requested intent."""
    provider = target.get("provider")
    if provider in {"openai", "openrouter"}:
        extra = payload.get("extra_body")
        value = (extra["service_tier"] if isinstance(extra, dict) and "service_tier" in extra
                 else payload.get("service_tier"))
    elif provider == "anthropic":
        value = payload.get("speed")
    elif provider == "claudexor":
        options = payload.get("options") or {}
        value = options.get("processingPreference") or options.get("serviceTier")
    else:
        value = None
    return value if isinstance(value, str) else ""


def apply_processing_preference(target: Dict[str, Any], payload: Dict[str, Any]) -> None:
    """Project advisory intent before sealing the send copy; explicit native carriers win."""
    preference = target.get("processing_preference")
    if not preference:
        return
    provider = target.get("provider")
    if provider not in {"openai", "openrouter", "anthropic"}:
        if submitted_processing_mode(target, payload):
            target["processing_native_origin"] = "native_override"
        return
    field = "speed" if provider == "anthropic" else "service_tier"
    extra = payload.get("extra_body") if provider != "anthropic" else None
    if field in payload or (isinstance(extra, dict) and field in extra):
        target["processing_native_origin"] = "native_override"
        return
    modes = processing_transport_modes(target)
    # Messages has no synchronous economy speed; its existing advisory projection is ordinary.
    if provider == "anthropic" and preference == "economy":
        preference = "standard"
    if not modes or preference not in modes:
        return
    payload[field] = preference if provider == "anthropic" else {
        "standard": "default", "fast": "priority", "economy": "flex", "ultrafast": "ultrafast",
    }[preference]
    target["processing_native_origin"] = "preference"
