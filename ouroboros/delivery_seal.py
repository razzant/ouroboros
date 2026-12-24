"""The root admission seal: the queue-owned compare-and-seal a root takes at an author stop.

Sealing closes the root's admission — no new subtask under it, and an owner message
that arrived between "decided" and "delivered" is caught by generation instead of
being answered by an earlier decision (#406). The supervisor owns the record under
its queue lock; this module is the worker's side: its requests (begin, inspect, end),
the release when an owner follow-up reopens a sealed root, and the decision they serve,
whether an author stop may be delivered (``seal_author_stop``). It works on the task's
own context and trace; holding the answer back is the caller's act.

The mechanism was born as the task-acceptance fence. Its persisted names stay as
they were stored — ``acceptance_fences`` in the queue snapshot, the
``acceptance_fence`` event, ``state/acceptance_fence_acks/``, the ``*_acceptance_fence``
transport seam on the context and the ``_task_acceptance_*fence*`` context fields a
same-ID continuation carries — so this client keeps the begin/end names that match
them.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict

from ouroboros.conversation_lease import follow_loop_admission
from ouroboros.task_carrier import execution_kind

log = logging.getLogger("ouroboros.loop")


@dataclass(frozen=True)
class FenceOutcome:
    """Typed answer to one queue-fence request; truthy iff the supervisor said yes.

    ``refused``: it answered no (``reason``). ``unknown``: no answer arrived within
    ``waited_sec`` — a gap, never a refusal, a verdict or an owner message.
    """

    status: str = "ok"
    op: str = ""
    reason: str = ""
    waited_sec: float = 0.0

    def __bool__(self) -> bool:
        return self.status == "ok"


def _root_task_id(ctx: Any, task_id: str) -> str:
    meta = getattr(ctx, "task_metadata", {})
    meta = meta if isinstance(meta, dict) else {}
    return str(meta.get("root_task_id") or getattr(ctx, "root_task_id", "") or task_id)


def _settle_fence_outcome(ctx: Any, outcome: FenceOutcome) -> FenceOutcome:
    """Return the outcome; a refusal or a gap leaves ONE durable worker-side row."""
    if not outcome:
        from ouroboros import task_pacing
        from ouroboros.utils import append_jsonl, utc_now_iso

        task_id = str(getattr(ctx, "task_id", "") or "")
        try:
            append_jsonl(task_pacing.acceptance_timing_events_path(ctx), {
                "ts": utc_now_iso(), "type": "supervisor_ack_unavailable", "task_id": task_id,
                "root_task_id": _root_task_id(ctx, task_id), "op": outcome.op, "outcome": outcome.status,
                "reason": outcome.reason, "waited_sec": outcome.waited_sec,
            })
        except Exception:
            log.warning("supervisor_ack_unavailable row could not be written for %s", task_id, exc_info=True)
    return outcome


def _fence_request(ctx: Any, op: str, callback: Callable[..., Any], **kwargs: Any) -> tuple[FenceOutcome, Any]:
    """One request to the queue-owned fence: ok | refused(reason) | unknown(waited_sec)."""
    started = time.monotonic()
    try:
        response = callback(**kwargs)
        if not (isinstance(response, dict) and not response.get("ok", True)):
            return _settle_fence_outcome(ctx, FenceOutcome(op=op)), response
        outcome = FenceOutcome("refused", op, str(response.get("error") or response.get("status") or ""))
    except RuntimeError as exc:
        outcome = FenceOutcome("refused", op, str(exc))
    except Exception as exc:
        outcome = FenceOutcome("unknown", op, type(exc).__name__, round(time.monotonic() - started, 3))
    return _settle_fence_outcome(ctx, outcome), None


def _drop_fence_binding(ctx: Any) -> None:
    """The queue owns the fence; a token whose state is unproven is never retained."""
    ctx._task_acceptance_fence_token = None
    ctx._task_acceptance_fence_generation = None


def _begin_task_acceptance_fence(ctx: Any, task_id: str) -> tuple[FenceOutcome, Any]:
    """Optional seam implemented by the supervisor under its queue lock."""
    admission_lock = getattr(ctx, "owner_message_admission_lock", None)
    admission_agent = getattr(ctx, "owner_message_admission_agent", None)
    if admission_lock is not None and admission_agent is not None:
        with admission_lock:
            ctx._task_acceptance_owner_generation = int(getattr(admission_agent, "_owner_message_generation", 0) or 0)
    existing = getattr(ctx, "_task_acceptance_fence_token", None)
    inspect = getattr(ctx, "inspect_acceptance_fence", None)
    if existing is not None and not callable(inspect):
        return FenceOutcome(op="begin"), existing
    if existing is not None:
        outcome, refreshed = _fence_request(ctx, "inspect", inspect, token=str(existing))
        if outcome and isinstance(refreshed, dict):
            ctx._task_acceptance_fence_generation = int(refreshed.get("owner_message_generation") or 0)
        if outcome or outcome.status == "unknown":
            return outcome, existing  # no answer is a gap: the binding and its known generation stay
        _drop_fence_binding(ctx)  # refused: the row is gone — rebind through the idempotent begin
    callback = getattr(ctx, "begin_acceptance_fence", None)
    if not callable(callback):
        return FenceOutcome(op="begin"), None  # one-minor/direct-context compatibility
    outcome, response = _fence_request(
        ctx, "begin", callback, root_task_id=_root_task_id(ctx, task_id), task_id=str(task_id))
    answer = response if isinstance(response, dict) else {"token": response}
    if outcome and answer.get("token") in (None, False, ""):
        outcome = _settle_fence_outcome(ctx, FenceOutcome("refused", "begin", "no_token"))
    if not outcome:
        return outcome, None
    # Never None: ``end`` omits ``expected_generation`` for None, and a seal without the queue's
    # compare-and-seal is the blind seal (#406). A fresh fence starts at 0; a wrong 0 refuses.
    ctx._task_acceptance_fence_generation = int(answer.get("owner_message_generation") or 0)
    ctx._task_acceptance_fence_token = answer["token"]
    return outcome, answer["token"]


def _end_task_acceptance_fence(ctx: Any, *, outcome: str, admission_locked: bool = False) -> FenceOutcome:
    token = getattr(ctx, "_task_acceptance_fence_token", None)
    if token is None and str(outcome) in {"revision", "author_stop"}:
        token = getattr(ctx, "_task_acceptance_sealed_fence_token", None)
    callback = getattr(ctx, "end_acceptance_fence", None)
    admission_lock = getattr(ctx, "owner_message_admission_lock", None)
    admission_agent = getattr(ctx, "owner_message_admission_agent", None)
    acquired = False
    try:
        if admission_lock is not None and admission_agent is not None and not admission_locked:
            admission_lock.acquire()
            acquired = True
        expected_owner_generation = getattr(ctx, "_task_acceptance_owner_generation", None)
        from ouroboros.loop_messages import owner_source_sha256
        from ouroboros.loop_transport import _owner_signal_pending

        def owner_mail_pending() -> bool:
            return _owner_signal_pending(
                getattr(ctx, "_loop_incoming_messages", None), getattr(ctx, "drive_root", None),
                str(getattr(ctx, "task_id", "") or ""), getattr(ctx, "_loop_mailbox_seen_ids", None),
                getattr(ctx, "task_attempt", None) or 1, owner_authority_only=True,
            )

        acknowledged_source = getattr(ctx, "_acceptance_ack_source_sha256", "")
        generation_mismatch = bool(
            (acknowledged_source and (acknowledged_source != owner_source_sha256(ctx) or owner_mail_pending()))
            or (expected_owner_generation is not None and admission_agent is not None
                and int(getattr(admission_agent, "_owner_message_generation", 0) or 0) != int(expected_owner_generation))
        )
        effective_outcome = "revision" if generation_mismatch else str(outcome)
        if token is None or not callable(callback):
            ctx._task_acceptance_fence_generation_mismatch = generation_mismatch
            return FenceOutcome(op="end")
        expected_queue_generation = getattr(ctx, "_task_acceptance_fence_generation", None)
        if expected_queue_generation is None and token == getattr(ctx, "_task_acceptance_sealed_fence_token", None):
            expected_queue_generation = getattr(ctx, "_task_acceptance_sealed_fence_generation", None) or 0
        result, response = _fence_request(
            ctx, "end", callback, token=token, outcome=effective_outcome,
            **({} if expected_queue_generation is None else {"expected_generation": int(expected_queue_generation)}),
        )
        status = str(response.get("status") or "") if isinstance(response, dict) else ""
        generation_mismatch = generation_mismatch or bool(isinstance(response, dict) and response.get("generation_mismatch"))
        if result and status == "released" and effective_outcome != "revision" and not generation_mismatch:
            # Only ``sealed`` is a seal. An unexplained release may echo a lost ``released +
            # generation_mismatch`` answer: owner mail is durably written before the generation
            # moves, so the local mailbox decides here, never a blind seal.
            generation_mismatch = owner_mail_pending()
    finally:
        if acquired:
            admission_lock.release()
    _drop_fence_binding(ctx)  # also after a refusal or a gap: the next begin re-adopts or reopens
    ctx._task_acceptance_fence_generation_mismatch = generation_mismatch  # local owner facts stand whatever the queue answered
    if result:
        sealed = status == "sealed" or (not status and effective_outcome != "revision")
        ctx._task_acceptance_sealed_fence_token = token if sealed else None
        ctx._task_acceptance_sealed_fence_generation = expected_queue_generation if sealed else None
    return result


def _release_for_owner_followup(ctx: Any, llm_trace: Dict[str, Any], *, admission_locked: bool = False) -> FenceOutcome:
    """Reopen a sealed root for Main to consume new owner input; the selected completion is void."""
    llm_trace.pop("task_completion", None)
    released = _end_task_acceptance_fence(ctx, outcome="revision", admission_locked=admission_locked)
    ctx._task_acceptance_fence_generation_mismatch = False
    return released


def acknowledge_shown_words(ctx: Any, observation: Any) -> None:
    """An answer accepted now has read my human's words up to the version its own request carried: ``observation``, frozen
    before that request was sent (``loop_delivery.completion_observation``). The corpus as it stands at acceptance could
    count words no request has carried yet. The host knows this; the model is never asked to repeat it."""
    shown = observation.get("owner_source_sha256") if isinstance(observation, dict) else ""
    if shown:
        ctx._acceptance_ack_source_sha256 = str(shown)


def _owner_generation_changed(ctx: Any) -> bool:
    """Whether my human's words moved since the version the retained answer has read, or an open queue fence did; read
    without closing the seal. Words still unread are the drains' and the seal's to find."""
    from ouroboros.loop_messages import owner_source_sha256, queue_inspection_unknown

    known_source = (getattr(ctx, "_acceptance_ack_source_sha256", "")
                    or getattr(getattr(ctx, "_delivery_candidate", None), "owner_source_sha256", ""))
    if known_source and known_source != owner_source_sha256(ctx):
        return True
    expected_queue = getattr(ctx, "_task_acceptance_fence_generation", None)
    token = getattr(ctx, "_task_acceptance_fence_token", None)
    inspect = getattr(ctx, "inspect_acceptance_fence", None)
    if expected_queue is None or token is None or not callable(inspect):
        return False
    try:
        state = inspect(token=str(token))
        return bool(
            isinstance(state, dict)
            and int(state.get("owner_message_generation") or 0) != int(expected_queue)
        )
    except Exception as exc:
        # Unknown queue state is not evidence that a new message arrived; the
        # inspection failure is disclosed by the shared stamp.
        queue_inspection_unknown(ctx, exc)
        return False


def seal_author_stop(ctx: Any, task_id: str, llm_trace: Dict[str, Any]) -> bool:
    """Close the root's admission at an explicit author stop; True when its answer may be delivered.

    Asked once per ordinary delivery attempt of a root's stop; a forced stop never asks. Only owner
    facts revise: a generation mismatch (also one seen locally while the transport was silent) or
    pending owner mail. The selected completion is then void, the seal's release is requested and
    local intake reopens.

    A begin ``refused`` because the root is already ``sealed`` goes on to ``end``. That reaches the
    queue only with a retained token; without one it is ``ok`` locally, where owner facts can still
    revise. An ``end`` that lost both acknowledgements retains no new token, so a later release may
    have nothing to send and the root can stay ``sealed`` until ``task_done``.

    ``stale_attempt`` blocks delivery for ``pooled`` work: it lost queue ownership. The test is
    the recorded origin, regardless of which process carries the turn. For ``direct`` and ``presence``
    this refusal counts as a gap, like ``unknown``: absent owner changes, deliver with
    ``admission_released=False`` (``supervisor_ack_unavailable`` keeps the cause)."""
    from ouroboros.task_results import resolve_ctx_lineage

    if not resolve_ctx_lineage(ctx, task_id)["is_root_task"]:
        return True  # Local child completion has no authority to seal its parent's root.
    answer, _token = _begin_task_acceptance_fence(ctx, task_id)
    if answer or (answer.status, answer.reason) == ("refused", "sealed"):
        answer = _end_task_acceptance_fence(ctx, outcome="author_stop")
    from ouroboros.loop_messages import _pending_owner_input_kinds

    # The wait for a silent supervisor is long enough for the owner to write: their mail is durable
    # before any generation moves, so the local mailbox is read once more before a gap delivers.
    superseded = answer.reason == "stale_attempt" and execution_kind(ctx) == "pooled"
    gap = not answer and not superseded and not _pending_owner_input_kinds(ctx)
    if getattr(ctx, "_task_acceptance_fence_generation_mismatch", False) or not (answer or gap):
        _release_for_owner_followup(ctx, llm_trace)  # takes and frees the admission lock, which is not recursive
        admission_lock = getattr(ctx, "owner_message_admission_lock", None)
        admission_agent = getattr(ctx, "owner_message_admission_agent", None)
        if admission_lock is not None and admission_agent is not None:
            with admission_lock:
                admission_agent._accepting_owner_messages = True
                follow_loop_admission(ctx, True)
        return False
    if gap:
        llm_trace.setdefault("review_decision", {})["admission_released"] = False
    return True
