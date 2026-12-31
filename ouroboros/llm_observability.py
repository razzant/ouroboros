"""Model-call evidence and event transport, independent of admission and retry decisions.

The Main call publishes lifecycle and optional context through this existing observation
owner; the provider loop chooses what happened, never how the public event is shaped. A
round's ``llm_round`` also carries what the host did to prepare it (``round_window``).
"""

from __future__ import annotations

import base64
import contextlib
import copy
import hashlib
import pathlib
import logging
import queue
import threading
import time
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

from ouroboros.context_timing import STEPS as _STEPS, carry_spans, host_step, measured_sections, section_spans, timed
from ouroboros.observability import new_call_id, persist_call
from ouroboros.anthropic_native_custody import public_custody_projection
from ouroboros.utils import (
    append_jsonl, emit_cognitive_operation_event, emit_log_event,
    sanitize_tool_result_for_log, truncate_review_artifact, utc_now_iso,
)
from ouroboros.physical_attempt_context import attempt_fact


# Last call (``lead_fact.PROCESSING_LAST_KEY``): the newest processing receipt of the work's own Main calls, on its
# card while it runs (a terminal ``main_llm_call_state``'s ``processing_last``) and once it ended. A call its provider
# answered, usable or not, puts its own receipt there, or None when it has none: an older call's never speaks for it.
# A call nothing proves answered leaves the older one and sends no ``processing_last`` (``NO_NEW_ANSWER``).
NO_NEW_ANSWER = object()


def short_error_text(value: Any, limit: int = 220) -> str:
    """Redact and bound the public summary of a failed or empty Main call."""
    text = " ".join(sanitize_tool_result_for_log(str(value or "")).split()).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def chat_output_received(message: Any) -> bool:
    """Chat time-to-output counts typed content, reasoning or argument text, even in a rejected frame.

    Role, IDs and name-only call starts are not output. Neither are usage and keep-alives.
    """
    if not isinstance(message, dict):
        return False

    def has_text(node, keys):
        return isinstance(node, dict) and any(isinstance(text := node.get(key), str) and text.strip() for key in keys)

    details, calls = message.get("reasoning_details"), message.get("tool_calls")
    return (has_text(message, ("content", "reasoning", "reasoning_content"))
            or any(has_text(row, ("text", "summary", "data")) for row in (details if isinstance(details, list) else ()))
            or any(has_text(call.get(kind), ("arguments", "input"))
                   for call in (calls if isinstance(calls, list) else ()) if isinstance(call, dict)
                   for kind in ("function", "custom"))
            or has_text(message.get("function_call"), ("arguments", "input")))


def retain_stream(raw, partial, facts, error=None):
    """Keep exact wire and partial assembly private under this attempt."""
    from ouroboros import config
    from ouroboros.observability import write_blob
    from ouroboros.usage_accounting import current_usage_scope, current_physical_attempt_drive_root
    from ouroboros.zai_chat import private_batch_diagnostic

    scope = current_usage_scope()
    attempt_id = facts["attempt_id"]
    wire = raw if isinstance(raw, (bytes, bytearray)) else b"".join(raw)
    evidence = {"wire_base64": base64.b64encode(wire).decode("ascii"), "partial_assembly": partial, **facts}
    if "anomalies" in facts and private_batch_diagnostic(error):
        facts["anomalies"] = {**facts["anomalies"], "first": []}  # Descriptions may quote fields from the frame.
    try:
        if not attempt_id:
            raise RuntimeError("stream has no physical attempt identity")
        root = current_physical_attempt_drive_root() or (scope.drive_root if scope is not None else config.DATA_DIR)
        # Only a reference and structural facts, not the raw frames, enter the public projection.
        raw_ref = write_blob(root, evidence, kind="json", task_id=getattr(scope, "task_id", ""))
        retained = persist_call(root, task_id=str(getattr(scope, "task_id", "") or "llm"),
                                call_id=f"physical_{attempt_id}_stream", call_type="physical_stream",
                                payload={**facts, "private_wire_ref": raw_ref}, manifest=facts)
        facts["manifest_ref"] = retained["manifest_ref"]
    except Exception as retention_error:
        facts["retention_error"] = type(retention_error).__name__
        if error is not None:
            error.stream_evidence = evidence
    if error is not None:
        error.stream_receipt = facts
        error.stream_incomplete = True
    return facts


def emit_main_call_state(event_queue: Optional[queue.Queue], identity: Tuple[Any, ...],
                        phase: str, activity: Any = None, capture: Any = None, *,
                        dispatch_evidence: Any = None, unmeasured_state: str = "",
                        processing_last: Any = NO_NEW_ANSWER,
                        response_received_at: str | None = None) -> None:
    """Exact-call lifecycle and display observations; only terminal facts close the idle lease. Once this round's
    attempt is dispatched, its frames carry its context (``physical_attempt_context.attempt_fact`` of ``capture``),
    and a terminal frame the call's Last call, when its provider answered (``answered_receipt``, ``failed_call_last``).
    A returned response supplies its own receive time, independent of usability and of telemetry delivery.
    Event delivery failure cannot change the provider loop's send or retry decision."""
    task_id, task_attempt, llm_call_id, execution_id, round_id, call_attempt = identity
    terminal = phase in {"finished", "failed"}
    if terminal:
        timed("event_put", emit_cognitive_operation_event, event_queue, task_id=task_id, operation_id=llm_call_id,
              phase=phase, kind="llm", task_attempt=task_attempt, execution_id=execution_id, round_id=round_id)
    fact = attempt_fact(capture, str(round_id or ""))  # ``dispatched``: the ledger's own dispatch, while it waits
    if event_queue is None or (phase == "observed" and not isinstance(activity, dict)):
        return
    if phase == "dispatched" and not fact and not unmeasured_state:
        return
    try:
        timed("event_put", event_queue.put, {
            "type": "main_llm_call_state", "task_id": str(task_id or ""), "task_attempt": task_attempt,
            "ts": utc_now_iso(),
            "llm_call_id": str(llm_call_id or ""), "execution_id": str(execution_id or ""),
            "round_id": str(round_id or ""), "call_attempt": int(call_attempt), "phase": phase,
            **({"model_activity": activity} if phase == "observed" else {}),
            **({"dispatch_evidence": dispatch_evidence} if phase == "observed" and dispatch_evidence else {}),
            **({"context_attempt": fact} if fact else {}),
            **({"unmeasured_ledger_state": unmeasured_state} if unmeasured_state else {}),
            **({"processing_last": processing_last} if terminal and processing_last is not NO_NEW_ANSWER else {}),
            **({"response_received_at": response_received_at} if terminal and response_received_at is not None else {}),
        })
    except Exception:
        logging.getLogger(__name__).debug("Failed to emit main LLM call state event", exc_info=True)


def work_attempt(ctx: Any, task_id: Any) -> int | None:
    """The physical attempt of the work ``ctx`` runs (``source_task_attempt`` of its host-stamped owner): a first direct
    turn's 0, which its unset ``_attempt`` and queue 1 never give; ``None`` for no context or another work's."""
    if ctx is None or not task_id or str(getattr(ctx, "task_id", "") or "") != str(task_id):
        return None
    from ouroboros.task_carrier import execution_owner
    from ouroboros.terminal_time import source_task_attempt

    return source_task_attempt({"id": str(task_id), "_execution_owner": execution_owner(ctx) or None,
                                "_attempt": getattr(ctx, "task_attempt", None)})


def standard_retry_marker(usage: Dict[str, Any], event_queue: Optional[queue.Queue], task_id: str,
                          attempt: Any = None, *, drive_root: Any = None) -> Callable[[], None]:
    """One execution attempt's sink for ``transport_custody.note_standard_retry_answer``: once, the attempt whose
    Standard retry its provider answered (``lead_fact.STANDARD_RETRY_KEY``), first as its work's one host fact in its
    canonical store ``drive_root`` (``terminal_projection.mark_standard_retry``, an ended row too, so a lost frame loses
    no fact), then one ``processing_standard_retry`` frame: the host marks its live card, or repaints that attempt's
    ended one, the repaint a worker without the owner's bridge owes it. ``mark.resume()``: a saved attempt going on
    reads that fact back and says it again, so its card and its ending keep it. Its ``task_attempt`` (a first stored
    0 too) names that attempt in a Claudexor send's durable request record. ``attempt``: that physical attempt
    (``work_attempt``), else the loop's ``_task_attempt`` when it marks."""
    from ouroboros.lead_fact import STANDARD_RETRY_KEY

    bound, work = (attempt if type(attempt) is int and attempt >= 0 else None), str(task_id or "")

    def say(current: int) -> None:
        usage[STANDARD_RETRY_KEY] = current
        if event_queue is not None:
            event_queue.put({"type": "processing_standard_retry", "task_id": work, "task_attempt": current})

    def mark() -> None:
        current = usage.get("_task_attempt") if bound is None else bound
        if type(current) is not int or current < 0 or usage.get(STANDARD_RETRY_KEY) == current:
            return
        try:
            if drive_root is not None:
                from ouroboros.terminal_projection import mark_standard_retry

                mark_standard_retry(drive_root, work, current, by_frame=event_queue is not None)
        except Exception:  # its frame still says it, and the host's handler stores it
            logging.getLogger(__name__).warning("Standard retry mark of %s not stored here", work, exc_info=True)
        say(current)

    def resume() -> None:
        try:
            if bound is not None and drive_root is not None:
                from ouroboros.task_results import load_task_result
                from ouroboros.terminal_projection import STANDARD_RETRY_FIELD

                if (load_task_result(drive_root, work) or {}).get(STANDARD_RETRY_FIELD) == bound:
                    say(bound)
        except Exception:
            logging.getLogger(__name__).debug("Saved Standard retry mark of %s unreadable", work, exc_info=True)
    mark.task_attempt = usage.get("_task_attempt") if bound is None else bound  # type: ignore[attr-defined]
    mark.resume = resume  # type: ignore[attr-defined]
    return mark


def solve_send_mark(usage: Dict[str, Any], event_queue: Optional[queue.Queue], task_id: str, attempt: Any = None, *,
                    drive_root: Any = None):
    """Bind the attempt's sink around its solve send only (``transport_custody.standard_retry_sink``): that send's own
    Standard retry, its sender's late answer too, may mark it, first in its work's canonical store ``drive_root``;
    Safety, reviews and tools around it never inherit it."""
    from ouroboros.transport_custody import standard_retry_sink

    return standard_retry_sink(standard_retry_marker(usage, event_queue, task_id, attempt, drive_root=drive_root))


def emit_main_live_log(event_queue: Optional[queue.Queue], payload: Dict[str, Any], *, now: Callable[[], str]) -> None:
    """Send a Main round's live log frame with the caller's observation clock."""
    timed("event_put", emit_log_event, event_queue, {"ts": now(), **payload}, log_label="LLM live")


def emit_empty_response(
    event_type: str, *, event_queue: Optional[queue.Queue], drive_logs: pathlib.Path,
    base: Dict[str, Any], task_type: str, details: Dict[str, Any], now: Callable[[], str],
) -> None:
    """Emit the live log + durable event for an empty/incomplete LLM response.

    ``details`` carries the durable-event-only payload: content, tool_calls,
    request_ref, response_ref.
    """
    content = details.get("content")
    tool_calls = details.get("tool_calls")
    emit_main_live_log(event_queue, {"type": event_type, "task_type": task_type, **base}, now=now)
    append_jsonl(drive_logs / "events.jsonl", {
        "ts": now(), "type": event_type,
        **base,
        "raw_content": repr(content)[:500] if content else None,
        "raw_tool_calls": repr(tool_calls)[:500] if tool_calls else None,
        "request_ref": (details.get("request_ref") or {}).get("manifest_ref"),
        "response_ref": (details.get("response_ref") or {}).get("manifest_ref"),
    })


def emit_main_round_finished(
    event_queue: Optional[queue.Queue], drive_logs: pathlib.Path, facts: Dict[str, Any], live_identity: Dict[str, Any], *,
    usage: Dict[str, Any], message: Dict[str, Any], context_fit_fields: Dict[str, Any], rounds: int, now: Callable[[], str],
) -> None:
    """Compose the usable round's observation once; publish its bounded live projection and its durable record."""
    from ouroboros._usage_response import finish_reason_field
    from ouroboros.contracts.record_contract import RECORD_CONTRACT_VERSION
    from ouroboros.event_usage import event_token_counts
    from ouroboros.pricing import infer_model_category

    tool_calls, content = message.get("tool_calls"), message.get("content")
    ledger_ids = list(usage.get("ledger_attempt_ids") or [])  # the last one carried this response (#807)
    event = {
        "ts": now(), "type": "llm_round", "record_contract_version": RECORD_CONTRACT_VERSION,
        **{key: live_identity[key] for key in ("task_id", "execution_id", "round_id", "llm_call_id", "round", "model")},
        **facts, "source": "loop", "model_category": infer_model_category(live_identity["model"]),
        **{key: usage[key] for key in ("effort", "effort_resolution", "request_wire", "claudexor") if key in usage},
        **event_token_counts(usage),  # each count is reported, a reported 0, or null (#1578)
        **context_fit_fields, "ledger_attempt_ids": ledger_ids, "physical_attempt_id": ledger_ids[-1] if ledger_ids else None,
        **round_receipt(), **finish_reason_field(usage, message),  # preparation counted; recognised finish label (#3242)
    }
    emit_main_live_log(event_queue, {
        "type": "llm_round_finished", **live_identity,
        **{key: event[key] for key in (
            "record_contract_version", "reasoning_effort", "cost_usd", "prompt_tokens", "completion_tokens",
            "cached_tokens", "cache_write_tokens", "prompt_cache_ttl", "effort", "effort_resolution",
            "request_wire", "claudexor", "duration_ms",
        ) if key in event},
        "response_kind": "tool_calls" if tool_calls else "message",
        "tool_call_count": len(tool_calls) if isinstance(tool_calls, list) else 0, "rounds": rounds,
        "has_text": bool(content and str(content).strip()),
    }, now=now)
    append_jsonl(drive_logs / "events.jsonl", event)


_RUSAGE = ("ru_nvcsw", "ru_nivcsw", "ru_majflt", "ru_oublock")


def _rusage() -> Dict[str, int]:
    """The process's voluntary and involuntary context switches, major page faults and block writes so far: waiting,
    being preempted, paging, writing. Nothing where the platform keeps no such counters (Windows has no ``resource``)."""
    try:
        import resource
    except ImportError:
        return {}
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {name[3:]: int(getattr(usage, name)) for name in _RUSAGE}


def round_starts(slot: Any) -> None:
    """A round's preparation starts now, at a batch's end: the next ``round_window`` on ``slot`` times its first step,
    ``round_top`` (the loop's own work up to the model call), and its ``rusage`` from here."""
    slot._round_prep_since = (time.perf_counter(), time.thread_time(), threading.get_ident(), _rusage())


@contextlib.contextmanager
def round_window(slot: Any = None) -> Iterator[None]:
    """One round's model call as a ``context_timing`` window, receipted on its ``llm_round`` (``round_receipt``): the
    counted work, each marked section's wall time, the steps between ``host_step`` marks (``round_top`` from
    ``round_starts`` on ``slot``, used once) and the process's ``_rusage`` since the round's start. When that call
    fails the loop opens another, without ``slot``, around the recovery (a configured fallback, an owner-wait resend),
    whose answer carries the recovery's own facts. Facts for the log only: nothing reads them to decide."""
    since, prologue = getattr(slot, "_round_prep_since", None), getattr(slot, "_round_prologue", None)
    if since is not None:
        slot._round_prep_since = None
    if prologue is not None:  # measured before this window: a start (``loop``), a post-batch read (``loop_budget``)
        slot._round_prologue = None
    now = (time.perf_counter(), time.thread_time(), threading.get_ident())
    with measured_sections():
        carry_spans("prologue", prologue)
        token = _STEPS.set({"steps": {}, "mark": since[:3] if since else now, "rusage": since[3] if since else _rusage()})
        try:
            if since is not None:
                host_step("round_top")
            yield
        finally:
            _STEPS.reset(token)


def round_receipt() -> Dict[str, Any]:
    """``work`` and ``host_steps`` of the open round window for its ``llm_round``, or nothing outside one:
    ``steps`` as ``[wall ms, thread CPU ms or None]``, the sections' wall ms (``total``: the window so far) and ``rusage``.
    The line lands in an archive kept for good, so it holds about a kilobyte, one entry per name."""
    spans, state = section_spans(), _STEPS.get()
    if not spans or state is None:
        return {}
    rusage = _rusage()
    return {"work": spans["work"], "host_steps": {
        "steps": {name: [round(span[0] * 1000), None if span[1] is None else round(span[1] * 1000)]
                  for name, span in state["steps"].items()},
        "sections_ms": spans["sections_ms"],
        **({"rusage": {name: count - state["rusage"].get(name, count) for name, count in rusage.items()}}
           if rusage else {})}}


def retain_abandoned_response(request, response, capture) -> dict:
    """Keep a received physical response whose caller an owner Pause already released.

    Reuse private CAS and the ordinary call reader. This records the provider
    object (an SDK's or an HTTP response as its body), not a completed task/review verdict.
    Native transports continue to own any original wire-byte receipt separately.
    """
    from dataclasses import asdict
    from ouroboros._usage_response import _plain

    return persist_call(
        request.drive_root, task_id=request.task_id or "llm",
        call_id=f"physical_{capture.attempt_id}_response", call_type="physical_response",
        payload={"response": _plain(response), "physical_attempt_capture": asdict(capture)}, keep_raw=True,
        manifest={"attempt_id": capture.attempt_id, "model": capture.model,
                  "provider": capture.provider, "state": capture.state,
                  "status": "received", "control_reason": "owner_pause_abandoned"},
    )


class SendRefusals:
    """Observe each physical refusal before an inner retry can replace its capture. The caller's claim and end
    observer keep their existing contract. The receiver logs and queues the observed pairs at logical exit, handing
    the pair for its own error or returned body to that existing event. An abandoned send can only log. A new
    candidate consumes only the pairs carried by its prepared host rows and only at physical dispatch."""

    def __init__(self, claim: Any, drive_logs: Any, event_queue: Optional[queue.Queue], identity: Dict[str, Any],
                 usage: Optional[Dict[str, Any]] = None, *, continuation=None):
        self.claim, self.drive_logs, self.event_queue, self.identity = claim, drive_logs, event_queue, identity
        self.usage, self.continuation = usage, continuation
        self._lock = threading.Lock()
        self._returned: Dict[str, bool] = {}
        self._refused: Dict[str, Dict[str, Any]] = {}
        self._non_delivery: Dict[str, str] = {}
        self._released: set[str] = set()
        self._unended: set[str] = set()
        self._api_key_body = None
        self._seen: set = set()
        self._abandoned: set = set()
        self._prepared: set = set()
        self._delivered: Dict[str, list] = {}
        self._closed = False

    def __call__(self, reservation: Any) -> None:
        if self.claim is not None:
            self.claim(reservation)

    def prepared_messages(self, messages) -> None:
        """Capture only private identities from this send's prepared rows; the wire carries the usual text."""
        from ouroboros.context_view_facts import refused_sends_in_messages

        self._prepared = set()
        try:
            if self.usage:
                self._prepared = refused_sends_in_messages(self.usage, messages)
        except Exception:
            logging.getLogger(__name__).debug("Could not read prepared refused sends", exc_info=True)

    def dispatch_observer(self, identity: Tuple[Any, ...], seen: set, *, helper: bool = False):
        """Capture this send's attempt IDs and publish its dispatch facts in observation order. A helper's send inside
        the call (the image caption of a reprepared route) goes with this tracker unbound: ``seen`` keeps its ID for
        the call's resend decisions, and nothing else counts or publishes it as a send of Main's."""
        from ouroboros.transcript_prefix import count_dispatch
        from ouroboros.transport_custody import physical_attempt_tracker

        def observed(capture):
            seen.add(capture.attempt_id)
            if physical_attempt_tracker() is not self:
                return
            count_dispatch(self.usage, capture)  # before event delivery: only a sole send measures a history change
            # A route without a fit plan still has a ledger mark. Report it to the parent without inventing a context.
            state = capture.state if helper and capture.attempt_id and capture.physical_context is None else ""
            emit_main_call_state(self.event_queue, identity, "dispatched", capture=capture, unmeasured_state=state)
            self.dispatched(capture)

        return observed

    def dispatched(self, capture: Any) -> None:
        """Called by the physical observer after the ledger's mark, never by the pre-send claim."""
        from ouroboros.context_view_facts import consume_refused_sends

        if capture.state == "dispatched" and self._prepared and self._bound(capture):
            self._delivered[capture.attempt_id] = consume_refused_sends(self.usage, self._prepared)

    def _bound(self, capture: Any) -> str:
        from ouroboros.physical_attempt_context import OBSERVED

        own_round = getattr(getattr(capture, "physical_context", None), "round_id", "")
        if getattr(capture, "state", "") in OBSERVED and (not own_round or own_round == self.identity.get("round_id")):
            return str(capture.attempt_id or "")
        return ""

    def attempt_ended(self, capture: Any, error: Any) -> None:
        ended = getattr(self.claim, "attempt_ended", None)
        if ended is not None:
            ended(capture, error)
        try:
            self._observe(capture, error)
        except Exception:
            logging.getLogger(__name__).warning("Could not read a refused send's counts", exc_info=True)

    def has_unreleased_attempt(self, error: Any, observed: set) -> bool:
        """A released final repair says nothing about the call's other physical sends."""
        with self._lock:
            return not self._released.issuperset(observed) or not self._released.issuperset(
                getattr(error, "ledger_attempt_ids", ()) or ())

    def all_not_delivered(self, error: Any, observed: set, prior: Any) -> bool:
        """Require an operation-matched release for every ledger ID in this call, not just its last capture."""
        last = getattr(getattr(error, "physical_attempt_capture", None), "attempt_id", None)
        with self._lock:
            proofs = self._non_delivery
            return (last in proofs and proofs[last] == getattr(error, "operation_id", None)
                    and prior not in proofs and proofs.keys() == observed == set(getattr(error, "ledger_attempt_ids", ()) or ())
                    and len(set(proofs.values())) == len(proofs))

    def _observe(self, capture: Any, error: Any) -> None:
        from ouroboros.context_view_facts import REFUSED_SENDS_KEY
        from ouroboros.size_refusal import send_counts
        from ouroboros.transport_custody import YieldedToOwnerTurn, attempt_end_known, quiet_stream_verdict

        attempt_id = capture.attempt_id
        abandoned = getattr(error, "receiver_abandoned", False)
        with self._lock:
            delivered = self._delivered.pop(attempt_id, None)
            if capture.state == "released" and not abandoned:
                self._released.add(attempt_id)
            # Proven unsent, or cut for a turn the owner awaits with no answer: the notice goes with the next send.
            if (delivered and (capture.state == "released" or isinstance(error, YieldedToOwnerTurn))
                    and not self._closed and attempt_id not in self._abandoned):
                self.usage.setdefault(REFUSED_SENDS_KEY, [])[:0] = delivered
            if abandoned:
                self._abandoned.add(attempt_id)
                self._unended.add(attempt_id)
                self._non_delivery.pop(attempt_id, None)
                late = self._refused.pop(attempt_id, None)
            else:
                if not self._closed and attempt_id not in self._abandoned and (self._bound(capture) or capture.state == "released"):
                    self._returned[attempt_id] = error is None and capture.state != "released"
                    if not (attempt_end_known(capture, error) or quiet_stream_verdict(capture, error)):
                        self._unended.add(attempt_id)
                    operation = getattr(error, "non_delivery_operation", None)
                    if (capture.state == "released" and operation and operation == getattr(error, "operation_id", None)
                            and self.continuation is not None and self.continuation.matches(error, capture)):
                        self._non_delivery[attempt_id] = operation
                late = None
        if late:
            self._log(late, late=True)
        if not abandoned and isinstance(error, Exception) and self._bound(capture):
            self._record(send_counts(capture, error))

    def returned_body_refusal(self, capture: Any, payload: dict) -> None:
        """The wire dict paired by ``_account_response`` with its own capture, for both taken and abandoned sends."""
        from ouroboros.size_refusal import response_counts

        try:
            if self._bound(capture):
                self._record(response_counts(capture, payload))
                if "error" not in payload:
                    return
                from ouroboros.route_health import ApiKeyBodyRefusal

                if (refusal := ApiKeyBodyRefusal.from_received(capture, payload)) is not None:
                    with self._lock:
                        self._api_key_body = refusal
        except Exception:
            logging.getLogger(__name__).warning("Could not read a refused response's counts", exc_info=True)

    def api_key_refusal(self, *, error=None, usage=None):
        """Do not wait over an older unended operation, or bind an earlier returned body to a later failed send.
        A returned body can name a key refusal or a membership window, bound to the actual send's captured profile."""
        with self._lock:
            if self._unended:
                return None
            if error is not None:
                attempt_id = getattr(getattr(error, "physical_attempt_capture", None), "attempt_id", None)
                return error if error is self._api_key_body or self._returned.get(attempt_id) is False else None
            refusal = self._api_key_body
            ids = (usage or {}).get("ledger_attempt_ids") or ()
            if refusal is not None and ids and ids[-1] == refusal.physical_attempt_capture.attempt_id:
                refusal.ledger_attempt_ids = list(ids)
                body_error = usage.get("provider_error")
                return refusal.bind(isinstance(body_error, dict) and body_error.get("qwencloud") is True)

    def _record(self, counts: Optional[Dict[str, Any]]) -> None:
        if not counts:
            return
        attempt_id = counts["physical_attempt_id"]
        with self._lock:
            if attempt_id in self._seen:
                return
            self._seen.add(attempt_id)
            late = self._closed or attempt_id in self._abandoned
            if not late:
                self._refused[attempt_id] = counts
        if late:
            self._log(counts, late=True)

    def _returned_id(self, ledger_ids) -> Optional[str]:
        # The wire ladder can return a previous body after a later send raises. An id missing from this tracker
        # may have returned that body: do not assign it to the most recent ambient capture instead.
        for attempt_id in reversed(ledger_ids):
            if attempt_id in self._abandoned or attempt_id not in self._returned:
                break
            if self._returned[attempt_id]:
                return attempt_id
        return None

    def close(self, error: Any, usage: Dict[str, Any], *, refused_body_ids=()) -> Optional[Dict[str, Any]]:
        """Close the receiver; yield only the comparison its existing event can own, and tell every observed one."""
        from ouroboros.context_view_facts import REFUSED_SENDS_KEY
        from ouroboros.claudexor_model_source import REPLY_LOST
        from ouroboros.transport_custody import _capture_on_chain

        with self._lock:
            own = (self._returned_id(refused_body_ids) if error is None else
                   getattr(_capture_on_chain(error), "attempt_id", None))
            if hasattr(error, "deadline_attempt_capture"):  # a prior send's custody is not this deadline's answer
                own = None
            refused, self._refused, self._closed = self._refused, {}, True
        final = refused.pop(own, None) if own else None
        # A lost whole reply that was asked for again says nothing of its request's size; only one that ends the call does.
        refused = {at: row for at, row in refused.items() if row.get("notes") != [REPLY_LOST]}
        for counts in refused.values():
            self._log(counts)
        if told := [*refused.values(), *([final] if final else [])]:
            usage.setdefault(REFUSED_SENDS_KEY, []).extend(told)
        return final

    def _log(self, counts: Dict[str, Any], *, late: bool = False) -> None:
        """One refused send's own Logs row under its call's identity; the call's error row is never repeated here."""
        from ouroboros.utils import append_jsonl, emit_log_event, has_log_sink, utc_now_iso

        row = {"ts": utc_now_iso(), "type": "local_context_overflow" if counts["provider"] == "local" or counts["route_is_loopback"]
               else "remote_context_overflow", **self.identity, "physical_attempt_id": counts.get("physical_attempt_id"),
               "refused_send": counts, **({"settled_after_its_call": True} if late else {})}
        try:
            if not append_jsonl(pathlib.Path(self.drive_logs) / "events.jsonl", row) or not has_log_sink():
                emit_log_event(self.event_queue, row, log_label="Refused send")
        except Exception:
            logging.getLogger(__name__).warning("Could not log a refused send", exc_info=True)


def persist_observed_call(root: Any, *, payload: Any, writer: Any = None, **identity: Any) -> dict:
    """Best-effort public trace: opaque continuation never enters this projection.

    Failure to write observability cannot discard an already useful response or
    authorize another provider call. Private exact-byte transport custody uses
    persist_call directly and retains its own stronger acknowledgement contract.
    """
    try:
        return (writer or persist_call)(root, payload=public_custody_projection(payload), **identity)
    except Exception:
        logging.getLogger(__name__).warning("Failed to persist LLM observability payload", exc_info=True)
        return {}


def _root(drive_root: Any) -> pathlib.Path:
    try:
        return pathlib.Path(drive_root)
    except TypeError:
        return pathlib.Path("../data")


def _base_manifest(call_type: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "call_type": call_type,
        "model": kwargs.get("model"),
        "reasoning_effort": kwargs.get("reasoning_effort"),
        "max_tokens": kwargs.get("max_tokens"),
        "use_local": kwargs.get("use_local"),
    }


def chat_observed(
    llm: Any,
    *,
    drive_root: Any,
    task_id: str = "",
    call_type: str = "llm_call",
    **kwargs: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run ``llm.chat`` while preserving request/response/error payloads."""

    root = _root(drive_root)
    call_id = new_call_id(call_type)
    traced_kwargs = dict(kwargs)
    persist_observed_call(
        root,
        task_id=task_id or call_type,
        call_id=f"{call_id}_request",
        call_type=f"{call_type}_request",
        payload={"kwargs": traced_kwargs},
        manifest=_base_manifest(call_type, kwargs),
    )
    try:
        msg, usage = llm.chat(**kwargs, chat_conversation_id=call_id)
    except Exception as exc:
        safe = sanitize_tool_result_for_log(f"{type(exc).__name__}: {exc}")
        reply = getattr(exc, "reply_message", None)  # a non-result reply keeps its output and usage on record
        persist_observed_call(
            root,
            task_id=task_id or call_type,
            call_id=f"{call_id}_error",
            call_type=f"{call_type}_error",
            payload={"error": f"{type(exc).__name__}: {exc}", "kwargs": traced_kwargs,
                     **({"message": reply, "usage": getattr(exc, "usage", {})} if isinstance(reply, dict) else {})},
            manifest={**_base_manifest(call_type, kwargs), "status": "error", "error": safe},
        )
        raise
    try:
        from ouroboros.openai_chat_dispatch import CUSTOM_RECEIPTS_USAGE_KEY

        public_usage = dict(usage)
        public_usage.pop(CUSTOM_RECEIPTS_USAGE_KEY, None)
        persist_call(
            root,
            task_id=task_id or call_type,
            call_id=f"{call_id}_response",
            call_type=f"{call_type}_response",
            payload={
                "message": public_custody_projection(msg),
                "usage": public_usage,
            },
            manifest={**_base_manifest(call_type, kwargs), "status": "ok"},
        )
    except Exception:
        pass
    return msg, usage


# Preserve native retrieval evidence across calls; add_usage only folds numbers.
# Counts and capped URLs inform review, without retaining titles or snippets here.
_RETRIEVAL_URL_CAP = 20
_RETRIEVAL_URL_CHARS = 200


def fold_retrieval_usage(accumulated_usage: Dict[str, Any], usage: Dict[str, Any]) -> None:
    """Accumulate ONE call's native-retrieval facts onto the running usage dict.

    Bounding here is DISCLOSED, never silent (BIBLE P1), on the same three-part contract
    as ``_outcome_receipts.disclosed_list_projection``: bounded values, an exact
    ``urls_omitted`` count, and ``urls_identity_sha256`` over the FULL set — which the
    reviewer-facing projection in ``review_evidence`` then re-uses through that shared
    helper. This function cannot BE that helper: it is a streaming accumulator folded
    once per LLM call over a whole task, so it never holds the complete list the
    one-shot projection takes as input. What it can share, and does, is the per-string
    bound (the SSOT ``truncate_review_artifact``, so a clipped URL carries its own
    omission note instead of being silently shortened) and an O(1)-memory rolling chain
    hash standing in for the full-set hash."""
    sources = usage.get("web_search_sources")
    sources = [s for s in sources if isinstance(s, dict)] if isinstance(sources, list) else []
    server_tool_use = usage.get("server_tool_use") if isinstance(usage.get("server_tool_use"), dict) else {}
    try:
        requests = int(server_tool_use.get("web_search_requests") or 0)
    except (TypeError, ValueError):
        requests = 0
    if not requests and sources:
        requests = 1  # provider reported citations without a request counter
    if not requests and not sources:
        return
    record = accumulated_usage.get("retrieval")
    record = record if isinstance(record, dict) else {"web_search_requests": 0, "source_count": 0, "urls": []}
    record["web_search_requests"] = int(record.get("web_search_requests") or 0) + requests
    # Total fetched sources, so a `urls` list clipped at the cap stays disclosed.
    record["source_count"] = int(record.get("source_count") or 0) + len(sources)
    urls = record.get("urls")
    urls = list(urls) if isinstance(urls, list) else []
    # Dedup keys over the FULL RAW url, one per RETAINED entry (stays O(cap) memory).
    # Round 3: deduping on the RENDERED value silently lost evidence — two DISTINCT
    # long URLs sharing the retained prefix and length render byte-identically, so the
    # second was skipped while `urls_omitted` reported 0, i.e. a fetched URL vanished
    # from evidence promising an exact omission count (BIBLE P1). Raw keys make a
    # repeat a true repeat and every distinct URL either carried or counted.
    seen = record.get("urls_dedup_sha256")
    seen = list(seen) if isinstance(seen, list) else []
    omitted = int(record.get("urls_omitted") or 0)
    identity = str(record.get("urls_identity_sha256") or "")
    for source in sources:
        raw = str(source.get("url") or "").strip()
        if not raw:
            continue
        # Rolling chain hash over every fetched URL's RAW value (never the rendered one,
        # which two distinct URLs can share) in arrival order: an O(1)-memory
        # durable identity of the FULL set (recomputable from the per-call `llm_response`
        # observability payloads, which keep the raw `usage`), so the bounded list below
        # stays checkable against what the model actually fetched.
        identity = hashlib.sha256(f"{identity}\n{raw}".encode("utf-8")).hexdigest()
        key = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if key in seen:
            continue  # the SAME url fetched again, already carried in `urls`
        if len(urls) < _RETRIEVAL_URL_CAP:
            urls.append(truncate_review_artifact(raw, limit=_RETRIEVAL_URL_CHARS))
            seen.append(key)
        else:
            omitted += 1
    record["urls"] = urls
    record["urls_dedup_sha256"] = seen
    # Exact count of fetched URLs the capped list does NOT carry (repeats among the
    # omitted are counted each time — the identity hash covers the exact full sequence).
    record["urls_omitted"] = omitted
    record["urls_identity_sha256"] = identity
    accumulated_usage["retrieval"] = record


def _remember_llm_call(
    usage: Dict[str, Any], *, call_ids: Dict[str, Any], model: str, display_model: str, provider: str,
    request_ref: Dict[str, Any], response_ref: Dict[str, Any],
    reported_model: Any = None, use_local: Optional[bool] = None,
    requested_profile: Optional[str] = None, observed_route: Optional[Dict[str, Any]] = None,
    now: Any = utc_now_iso,
) -> None:
    call_meta = {
        "ts": now(), **call_ids,
        "model": model, "resolved_model": display_model, "provider": provider,
        "reported_model": reported_model.strip() if isinstance(reported_model, str) and reported_model.strip() else None,
        "use_local": use_local,
        "request_ref": request_ref.get("manifest_ref") if request_ref else None,
        "response_ref": response_ref.get("manifest_ref") if response_ref else None,
        "requested_profile": requested_profile, "observed_route": dict(observed_route or {}),
    }
    usage["_last_llm_call_meta"] = call_meta
    usage.setdefault("llm_call_refs", []).append(call_meta)


def answered_on_auto(work: Any, target: Dict[str, Any], role: Any) -> Dict[str, Any]:
    """The latest usable stateless Auto reply can suggest a profile, never a recipient identity.

    A Resume restores the call row. Compare the requested selector (aliases included), not the provider's
    model spelling. A repointed remote connection no longer names the engine that answered.
    """
    usage = getattr(work, "_accumulated_usage", None)
    call = usage.get("_last_llm_call_meta") if isinstance(usage, dict) else None
    route = call.get("observed_route") if isinstance(call, dict) else None
    task, selector = getattr(work, "task_id", ""), target.get("usage_model")
    engine = target.get("_density_engine") if target.get("connection") else "owned"
    if (not isinstance(route, dict) or not task or not role or not selector or not engine
            or call.get("stateless_auto") != [task, role, engine] or call.get("usable_reply") is not True
            or call.get("failure_code") or call.get("requested_profile") != "" or call.get("provider") != "claudexor"
            or call.get("resolved_model") != selector or route.get("source") != target.get("source")):
        return {}
    profile = route.get("credentialProfileId")
    return {"credentialProfileId": profile} if isinstance(profile, str) and profile.strip() else {}


def _without_working_fold_holds(messages: Any) -> Any:
    """Working native protections and source addresses are neither sent content nor exposure witnesses."""
    from ouroboros.context_budget import NATIVE_TOOL_FOLD_HOLD_KEY, NATIVE_VISIBLE_SOURCE_KEY

    hidden = {NATIVE_TOOL_FOLD_HOLD_KEY, NATIVE_VISIBLE_SOURCE_KEY}
    if not isinstance(messages, (list, tuple)):
        return messages
    return [{key: value for key, value in row.items() if key not in hidden}
            if isinstance(row, dict) and hidden.intersection(row) else row for row in messages]


def record_main_request(
    drive_root: pathlib.Path, *, task_id: str, llm_call_id: str,
    messages: Any, send_messages: Any, tools: Any, model: str, effort: str,
    max_tokens: int, use_local: bool, allow_server_web_search: bool,
    response_cache_bypass_requested: bool, accumulated_usage: Dict[str, Any],
    call_ids: Dict[str, Any], context_fit_event_fields: Dict[str, Any],
    persist: Any = persist_observed_call, writer: Any = persist_call, now: Any = utc_now_iso,
) -> Dict[str, Any]:
    """Persist the Main call's request projection and return its manifest reference. An attached original's bytes
    stay out of it: its reference text names the file and digest (``tools/vision_media.media_record_view``)."""
    from ouroboros.tools.vision_media import media_record_view

    return persist(
        drive_root, task_id=task_id, call_id=f"{llm_call_id}_request", call_type="llm_request",
        payload={
            "messages": _without_working_fold_holds(messages),
            "send_messages": _without_working_fold_holds(media_record_view(send_messages)),  # equal elements are stored once
            "tools": tools or [],
            "model": model,
            "reasoning_effort": effort,
            "max_tokens": max_tokens,  # the logical caller ceiling; the sent allowance is the physical candidate's
            "use_local": bool(use_local),
            "allow_server_web_search": bool(allow_server_web_search),
            "response_cache_bypass_requested": response_cache_bypass_requested,
        },
        manifest={
            "first_request_at": accumulated_usage.setdefault("first_request_at", now()),
            **call_ids,
            "model": model,
            "reasoning_effort": effort,
            "response_cache_bypass_requested": response_cache_bypass_requested,
            **context_fit_event_fields,
        },
        writer=writer,
    )


def answered_receipt(usage: Any) -> dict | None:
    """An answered Main call's Last call: its own receipt as its card reads it (``lead_fact.RECEIPT_FIELDS``), an
    unconfirmed one too, else None."""
    from ouroboros.lead_fact import RECEIPT_FIELDS

    receipt = usage.get("processing") if isinstance(usage, dict) else None
    return {key: copy.deepcopy(receipt[key]) for key in RECEIPT_FIELDS if key in receipt} if isinstance(receipt, dict) else None


def failed_call_last(error: BaseException, accumulated_usage: Dict[str, Any]) -> Any:
    """A failed Main call's Last call. Only typed proof that its provider answered puts that answer's receipt, or None,
    in the older one's place (``lead_fact.PROCESSING_LAST_KEY``): its HTTP answer, stream or engine answer on the
    chain (``transport_custody.answer_on_chain``), an unusable reply or a tier its receipt saw. A receipt that saw
    none proves nothing: else ``NO_NEW_ANSWER``, the older one stays. The newest carrier on the chain names it: its
    usage's receipt, else the one settlement normalized for that send, else the tier its Chat stream reported
    before it broke. The last is a display fact even when the bill remains unresolved."""
    from ouroboros._usage_response import UnusableReplyError, chat_usage_receipt, processing_receipt
    from ouroboros.lead_fact import PROCESSING_LAST_KEY
    from ouroboros.transport_custody import _capture_on_chain, answer_on_chain
    from ouroboros.usage_accounting import PhysicalAttemptCapture

    usage, replied, seen, current = None, False, set(), error
    capture = _capture_on_chain(error)
    sent, stated = getattr(capture, "attempt_id", None), ()
    while isinstance(current, BaseException) and id(current) not in seen:
        seen.add(id(current))
        replied = replied or isinstance(current, UnusableReplyError)
        own, settled = getattr(current, "usage", None), getattr(current, "settled_processing", None)
        exact = isinstance(settled, tuple) and len(settled) == 2 and bool(sent) and settled[0] == sent
        settled = settled[1] if exact else None
        if usage is None and (isinstance(own, dict) or isinstance(settled, dict)):
            kept = isinstance(own, dict) and isinstance(own.get("processing"), dict)
            usage = own if kept or not isinstance(settled, dict) else {"processing": settled}
        if sent and not stated and (stream := chat_usage_receipt(current)) and stream.attempt_id == sent:
            stated = stream.tiers.words()
        current = current.__cause__
    receipt = (usage or {}).get("processing")
    if not isinstance(receipt, dict) and stated and isinstance(capture, PhysicalAttemptCapture):
        receipt = processing_receipt(capture.provider, {}, requested=capture.processing_preference,
                                     submitted_native=capture.submitted_processing_mode, stated=stated)
        usage = {"processing": receipt}
    saw = isinstance(receipt, dict) and (receipt.get("observed") not in (None, "", "unknown") or bool(receipt.get("observedNative")))
    if not (saw or replied or answer_on_chain(error)):
        return NO_NEW_ANSWER
    accumulated_usage[PROCESSING_LAST_KEY] = receipt if isinstance(receipt, dict) else None
    return answered_receipt(usage)


def record_main_response(
    drive_root: pathlib.Path, *, task_id: str, llm_call_id: str,
    msg: Dict[str, Any], usage: Dict[str, Any], accumulated_usage: Dict[str, Any],
    call_ids: Dict[str, Any], model: str, display_model: str, provider: str,
    use_local: bool, request_ref: Dict[str, Any], physical: Any,
    host_route: Dict[str, Any], model_account_override: Optional[str],
    rejected_trial: bool = False, later_output_limit: str = "", ordinary_round: bool = False,
    persist: Any = persist_observed_call, writer: Any = persist_call, now: Any = utc_now_iso,
) -> Dict[str, Any]:
    """Persist the Main call's response projection and append its call metadata to ``accumulated_usage``, its
    processing receipt too (``lead_fact.PROCESSING_LAST_KEY``: the newest own one, an ended card's Details)."""
    from ouroboros.lead_fact import PROCESSING_LAST_KEY
    from ouroboros.model_slots import ACCELERATED_TIERS
    from ouroboros.transport_custody import attempt_end_known

    accumulated_usage[PROCESSING_LAST_KEY] = usage.get("processing")
    recipient = usage.pop("_media_recipient", None)  # whom a Claudexor reply's originals reached: this call's fact only
    from ouroboros._usage_response import OUTPUT_LIMIT_FINISH_REASONS, response_finish_reason
    # Forced closing may take one complete request at a cut; an ordinary turn starts none.
    cut_calls = ordinary_round and msg.get("tool_calls") and any(
        str(value or "").strip().lower() in OUTPUT_LIMIT_FINISH_REASONS
        for value in (response_finish_reason(usage, msg)[1], later_output_limit))
    response_ref = persist(
        drive_root,
        task_id=task_id,
        call_id=f"{llm_call_id}_response",
        call_type="llm_response",
        payload={
            "message": msg,
            "usage": usage,
        },
        manifest={
            "first_answer_at": accumulated_usage.setdefault("first_answer_at", now()),
            **({"rejected_trial": True} if rejected_trial else {}),
            **({"cut_calls_not_started": True} if cut_calls else {}),
            **call_ids,
            "model": model,
            "resolved_model": display_model,
            "provider": provider,
        },
        writer=writer,
    )
    attempt_id = (usage.get("ledger_attempt_ids") or [None])[-1]
    bound = physical is not None and physical.attempt_id == attempt_id
    wire: Dict[str, Any] = {"reply_returned": True}  # saving the artifact is not the observation
    source = usage.get("claudexor") or {}
    if source.get("stateless_completed") and not source.get("problem") and source.get("auto_engine"):
        wire["stateless_auto"] = [task_id, source.get("model_role"), source["auto_engine"]]
    if bound:
        wire.update(attempt_custody_state=physical.state, attempt_end_known=attempt_end_known(physical, None))
    if isinstance(body_error := usage.get("provider_error"), dict) and body_error:
        wire["provider_body_error"] = True
        code = body_error.get("code")
        typed = code if isinstance(code, str) and code else body_error.get("type")
        if isinstance(typed, str):
            wire["provider_code"] = typed.strip().lower()
        if type(code) is int:
            wire["provider_body_status_code"] = code  # the body's code, never the HTTP envelope's status
        if bound and body_error.get("kind") == "quota_exhausted" and getattr(physical, "refused_key", ""):
            wire["refused_key"] = physical.refused_key
        from ouroboros.provider_connections import connection_account_matches

        if bound and connection_account_matches(revision := getattr(physical, "connection_revision", ""), model, bool(use_local)):
            wire["refused_revision"] = revision  # a repaired key is another binding for this round's refusal hold
    _remember_llm_call(
        accumulated_usage,
        call_ids={
            **call_ids,
            "physical_attempt_id": attempt_id,
            "ledger_attempt_ids": list(usage.get("ledger_attempt_ids") or ()),  # its measurement reads them here
            **({
                "physical_model": physical.model,
                "physical_provider": physical.provider,
                "dispatch_account": getattr(physical.physical_context, "dispatch_account", ""),
                **({"processing_preference": physical.processing_preference}
                   if hasattr(physical, "processing_preference") else {}),
                **({"processing_account": payer}  # who paid for this acceleration: a letter's return asks only there
                   if getattr(physical, "processing_preference", "") in ACCELERATED_TIERS
                   and (payer := getattr(physical.physical_context, "processing_account", "")) else {}),
            } if bound and physical.state == "settled" else {}),
            **({"media_recipient": dict(recipient)}  # the settled physical reply's own receipt (``accepted_recipient``)
               if bound and physical.state == "settled" and isinstance(recipient, dict) and recipient.get("key") else {}),
            **wire,
        },
        model=model, display_model=display_model, provider=provider,
        request_ref=request_ref, response_ref=response_ref,
        reported_model=usage.get("reported_model", usage.get("resolved_model")), use_local=bool(use_local),
        requested_profile=(usage.get("claudexor") or {}).get(
            "requested_profile", host_route.get("credential_profile_id", model_account_override)
        ),
        observed_route=(usage.get("claudexor") or {}).get("route"),
        now=now,
    )
    return response_ref
