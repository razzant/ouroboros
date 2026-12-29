"""A configured API helper's next request after a loss or a provider timeout.

The parent chose this actor. A lost reply follows the loop's normal wait, an
explicit stream timeout after output earns at most one exact repeat (#1886).
Both check for a reader before a new send and once more if admission waited.
Neither check can take back a request already out or discard its reply.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ouroboros import working_checkpoint
from ouroboros.primary_route_observation import recorded_stream_403
from ouroboros.transport_custody import (
    TIMEOUT_REPEAT_KEY, ProviderNotDispatched, exact_repeat_grant, round_lost_answers, timeout_repeat_blocked,
)
from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed, last_physical_attempt_capture
from supervisor.ended_work_helpers import CLOSED_REASON, WORK_FINISHED, answer_has_no_taker

NO_READER = f"{CLOSED_REASON.capitalize()} and nothing waits for this answer, so no new request was started."


class HelperRetryClosed(PhysicalAttemptPreconditionFailed, ProviderNotDispatched):
    """The helper's work ended before its retry left."""


@dataclass
class _RetryAfterWait:
    ctx: Any
    prior: Any

    def for_send(self, sent):
        return _RetryAfterWait(self.ctx, self.prior.for_send(sent) if self.prior else None)

    def __call__(self):
        if self.prior:
            self.prior()
        if answer_has_no_taker(self.ctx):
            raise HelperRetryClosed(NO_READER)


def retry_admission(ctx, usage, round_idx, wire, queued):
    """Keep the caller's checks on the candidate and after a queue wait, including one after the ledger stamp."""
    if TIMEOUT_REPEAT_KEY not in usage and not round_lost_answers(usage, round_idx):
        return wire, queued

    def admit(request, candidate, reservation):
        if answer_has_no_taker(ctx):
            raise HelperRetryClosed(NO_READER, attempt_id=reservation.attempt_id)
        if wire is not None:
            wire(request, candidate, reservation)

    return admit, _RetryAfterWait(ctx, queued)


def _failure(usage: dict) -> dict:
    """This snapshot also reaches trace_refs, unlike the live retry row."""
    failure = usage.get("_last_llm_failure") or {}
    return dict(failure, provider_code="403") if recorded_stream_403(failure) else dict(failure)


def record_timeout(usage: dict, round_id: str, sent: Any, asked: dict, *, granted: bool) -> None:
    """Save the decision before sleeping so the parent hears of a repeat even if the deadline prevents it."""
    first = _failure(usage)
    attempt_id = first.get("physical_attempt_id")
    usage[TIMEOUT_REPEAT_KEY] = {
        "round_id": round_id, "first": first, "state": "granted" if granted else "spent", "budget_spent": not granted,
        **exact_repeat_grant(asked.get(attempt_id), sent, attempt_id),
    }
    working_checkpoint.save_model_call()


def record_failed_repeat(usage: dict) -> None:
    record = usage.get(TIMEOUT_REPEAT_KEY)
    if record is None:
        return
    failure = _failure(usage)
    repeat = {**record.get("repeat", {}), **failure}
    if "attempt_custody_state" not in failure:
        receipt = last_physical_attempt_capture()
        repeat["attempt_custody_state"] = (receipt.state if receipt is not None
                                            and receipt.attempt_id == repeat.get("physical_attempt_id") else None)
    record.update(state="spent", repeat=repeat)
    working_checkpoint.save_model_call()


def retry_handover(error: Exception, usage: dict, call_ids: dict, capture: Any):
    """End an unsent retry at the parent's decision. Other accounting errors keep their own handling."""
    if isinstance(error, HelperRetryClosed):
        usage["_transport_wait_closed"] = " " + str(error)
        if TIMEOUT_REPEAT_KEY in usage:
            usage[TIMEOUT_REPEAT_KEY].update(state="spent", repeat={
                **call_ids, "physical_attempt_id": getattr(capture, "attempt_id", error.attempt_id),
                "attempt_custody_state": getattr(capture, "state", ""),
                "failure_code": WORK_FINISHED, "error": str(error)})
            working_checkpoint.save_model_call()
        return None, None
    if getattr(error, "timeout_repeat_changed", False) and timeout_repeat_blocked(usage):
        return None, None
    raise error
