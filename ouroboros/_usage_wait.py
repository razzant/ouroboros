"""Caller-owned pre-send admission waits; no provider retry or task policy below.

Only positive lock contention can keep the same stack alive. Controls come
from the existing model-operation owner. Cleanup and post-response accounting
retain bounded acquisitions.
"""
from __future__ import annotations

import contextlib
import contextvars
import logging
import pathlib
import sys
import threading
import time
import uuid

from ouroboros.usage_ledger import UsageLockUnavailable, USAGE_LOCK_TIMEOUT_SEC

log = logging.getLogger(__name__)
_CLEANUP = contextvars.ContextVar("usage_cleanup", default=False)
# Acquisition slicing controls responsiveness, not lifetime or quota policy.
ACQUISITION_SLICE_SEC = 0.25
# Process-local ordering of wait entries.
# A prepared decision can expire even when both events share a clock tick.
_PRESEND_WAIT_GENERATION = 0
_PRESEND_WAIT_LOCK = threading.Lock()


def _note_presend_wait():
    """A real wait began: it expires prepared decisions process-wide and marks the logical call it holds up."""
    from ouroboros.physical_attempt_context import note_admission_wait

    global _PRESEND_WAIT_GENERATION
    with _PRESEND_WAIT_LOCK:
        _PRESEND_WAIT_GENERATION += 1
    note_admission_wait()


def presend_wait_generation() -> int:
    """Snapshot the entry order; a different generation invalidates a prepared decision."""
    with _PRESEND_WAIT_LOCK:
        return _PRESEND_WAIT_GENERATION


class _PresendWait:
    """One caller's local admission episode. Nothing here repeats a provider or tool body.

    A turn's origin sets no window of its own: its Stop, Pause, deadline and execution ceiling end the wait."""

    def __init__(self, check=True, *, before_task_start=False, controls=None):
        from ouroboros.model_wait import current_model_wait, dispatch_deadline_remaining_sec

        self.check = check
        self.before_task_start = before_task_start
        self.controls = controls  # a caller context whose bounds this wait's own control check reads
        self.owner = current_model_wait()
        self.owned = self.owner is not None or dispatch_deadline_remaining_sec() is not None
        self.started = time.monotonic()
        self.kind = None
        self.admitted_at = None

    def _check_wait_controls(self):
        from ouroboros.store import StoreBusy, admission_acquisition

        # Controls must be checked even while the storage they usually inspect is busy.
        # A positive local control wins; a transient probe gap retains this same wait.
        try:
            with admission_acquisition():
                if self.check:
                    _check()
                elif self.owner is not None:
                    from ouroboros.model_wait import dispatch_control_reason
                    reason = (dispatch_control_reason(self.owner, before_task_start=True) if self.before_task_start
                              else self.controls.copy().run(self.owner.control_reason) if self.controls is not None
                              else self.owner.control_reason())
                    if reason:
                        from ouroboros.llm_attempt import PhysicalDispatchInterrupted
                        raise PhysicalDispatchInterrupted(reason)
        except StoreBusy as busy:
            if busy.reason != "contention" or getattr(busy, "rollback_confirmed", None) is False:
                raise

    def delay(self, error):
        from ouroboros.store import StoreBusy
        from ouroboros.owner_pause import LaunchBusy
        contention = (isinstance(error, (StoreBusy, LaunchBusy)) and error.reason == "contention"
                      or isinstance(error, UsageLockUnavailable) and error.reason == "contention"
                      and getattr(error, "rollback_confirmed", False))
        if not contention or getattr(error, "rollback_confirmed", None) is False or _CLEANUP.get():
            raise error
        self._check_wait_controls()
        if not self.owned and time.monotonic() - self.started >= USAGE_LOCK_TIMEOUT_SEC:
            raise error
        kind = (error.wait_kind if isinstance(error, LaunchBusy) else
                "control_store_wait" if isinstance(error, StoreBusy) else "usage_lock_wait")
        if kind != self.kind:
            # Each cause gets a pair. The caller's clock and preparation generation span the whole wait.
            now = time.monotonic()
            if self.kind is None:
                _note_presend_wait()
            else:
                self.close(now)
            self.episode_started = now
            self.kind = kind
            self.episode_id = uuid.uuid4().hex
            _hold(self.owner, "entered", self.episode_started, self.episode_id, kind)
        return ACQUISITION_SLICE_SEC

    def close(self, ended_at=None):
        if self.kind:
            _hold(self.owner, "ended", self.episode_started, self.episode_id, self.kind, ended_at)


def retry_presend(function, *, check=True, before_task_start=False, controls=None, defer_wait_close=None):
    """Retry only a supplied unsent preparation/transaction AFTER it unwound its locks.

    The caller must keep invocation identity outside the callback and must stop using
    this helper once it has submitted an executor. In particular, never wrap send(),
    mark_dispatched's physical claim, or an arbitrary tool handler.
    ``before_task_start`` is a task's own unpaid preparation before its body runs (owner
    2026-10-21, A: an unstarted message waits for storage and starts once): Stop, Panic, deadlines
    and the execution ceiling end it, as they end every owned wait here. A readable accepted Pause
    ends preparation before the body, for its existing zero-dispatch park.
    ``controls``: the context whose bounds the waits' own control checks read (a nested start's caller); the
    function, its locks and this loop stay in the current one.
    ``defer_wait_close`` is the caller's effect-boundary ExitStack: capture elapsed wait here, but publish its paired
    end after the caller leaves that boundary. A synchronous diagnostic append cannot delay an admitted effect.
    """
    episode = _PresendWait(check, before_task_start=before_task_start, controls=controls)
    return _retry_presend(function, episode, defer_wait_close)


def _retry_presend(function, episode, defer_wait_close=None):
    from ouroboros.store import admission_acquisition
    from ouroboros import queue_observation

    try:
        while True:
            try:
                with admission_acquisition():
                    if episode.check:
                        _check()
                    elif episode.before_task_start and episode.kind and episode.owner is not None:
                        from ouroboros.model_wait import dispatch_control_reason
                        from ouroboros.llm_attempt import PhysicalDispatchInterrupted
                        if reason := dispatch_control_reason(episode.owner, before_task_start=True):
                            raise PhysicalDispatchInterrupted(reason)
                    return function()
            except Exception as exc:
                queue_observation._sleep(episode.delay(exc))  # transaction/launch lock have exited
    finally:
        if defer_wait_close is not None and episode.kind:
            defer_wait_close.callback(episode.close, time.monotonic())
        else:
            episode.close(episode.admitted_at)


def awaited_control_reason(*, poll=None):
    """``model_wait.pre_dispatch_control_reason`` of the running work, where nothing was sent and no lock is held: a store
    another writer holds this second is waited out, and Stop, Pause, deadlines or the caller's ``poll`` end the wait.
    A refusal would end the call, and a call made inside a tool (the Safety check of a message) ends its turn with it: a
    turn in an outside chat has no pause to come back from, so the person there would never hear back. A call that
    belongs to no work keeps the refusal: no control of its own could end its wait."""
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.model_wait import current_model_wait, pre_dispatch_control_reason
    from ouroboros.store import StoreBusy

    owner = current_model_wait()
    if owner is None:
        return pre_dispatch_control_reason(None, poll=poll)
    asked = getattr(poll, "_model_wait_original", poll)

    def look():
        try:
            return pre_dispatch_control_reason(owner, poll=poll, raise_busy=True)
        except StoreBusy:
            if asked is not None and (reason := asked()):
                return reason
            raise

    try:
        return retry_presend(look, check=False)
    except PhysicalDispatchInterrupted as ended:
        return ended.control_reason
    except StoreBusy:  # not another writer's hold
        return "owner_launch_authority_unavailable"


def _check() -> None:
    from ouroboros.llm_attempt import require_physical_dispatch_window

    require_physical_dispatch_window()


def _hold(owner, phase: str, started: float, episode_id: str, kind: str, ended_at=None) -> None:
    if owner is None:
        return
    try:
        from ouroboros.checkpoint_waits import WAIT_LABELS
        from ouroboros.loop_messages import _emit_checkpoint_event

        detail = WAIT_LABELS[kind][0 if phase == "entered" else 1]
        _emit_checkpoint_event(owner.event_queue, owner.task_id, pathlib.Path(owner.drive_root) / "logs", {
            "checkpoint_kind": kind, "owner_visible": True,
            "phase": phase, "episode_id": episode_id,
            "elapsed_sec": (time.monotonic() if ended_at is None else ended_at) - started,
            "detail": detail, "content": detail, "text": detail, "role": "system", "system_type": "task_checkpoint",
            **({"chat_id": owner.task["chat_id"]} if "chat_id" in owner.task else {}),
        })
    except Exception:
        log.debug("Could not disclose admission wait", exc_info=True)


def send_acquisition(check=None):
    """One probe inside retry_presend; only the caller sleeps, after accounting unwinds."""
    from ouroboros.model_wait import current_model_wait, dispatch_deadline_remaining_sec

    checked = current_model_wait() is not None or dispatch_deadline_remaining_sec() is not None

    @contextlib.contextmanager
    def acquire(root):
        from ouroboros import usage_accounting as ua
        if _CLEANUP.get():
            with ua._locked(root) as heartbeat:
                yield heartbeat
            return
        if checked:
            _check()
            if check:
                check()
        with ua._locked(root, timeout_sec=0) as heartbeat:
            if checked:
                _check()
            yield heartbeat  # the body rechecks its own scope's fence under this same hold
    return acquire


@contextlib.contextmanager
def bounded_cleanup():
    token = _CLEANUP.set(True)
    try:
        yield
    finally:
        _CLEANUP.reset(token)


def once_more(step):
    """Bookkeeping for a receipt or interrupted call, tried once more after a failure.
    ``step`` keeps the values already computed, and the row decides what
    the second try finds: a write that landed unseen returns as stored, a rolled-back one is written now, another
    receipt that won still refuses. The second failure is the caller's."""
    try:
        return step()
    except Exception as exc:
        log.warning("Failed to record model usage or interruption (%s), trying once more", type(exc).__name__)
        return step()


def transition_acquisition(state, check=None):
    return cleanup_acquisition if _CLEANUP.get() else send_acquisition(check) if state == "dispatched" else None


def cleanup_acquisition(root):
    from ouroboros import usage_accounting as ua

    return ua._locked(root, timeout_sec=ACQUISITION_SLICE_SEC)


# The main round's own answer wait (``receiver_abandonable``) re-reads its
# owner Pause fence at this interval: responsiveness, not a lifetime or bound.
ABANDON_POLL_SEC = 0.5
_ABANDONABLE = contextvars.ContextVar("model_receiver_abandonable", default=False)
# The futures of abandoned senders, until each settles.
_ABANDONED_SENDS: set = set()


@contextlib.contextmanager
def receiver_abandonable():
    """Mark an author model wait as one an owner Pause interrupts.

    Owner 2026-10-08 (quiz 9312a119, option 1): Pause interrupts the LOCAL wait
    for an already-sent answer and keeps the previous ready point. The loop's
    round, fallback, forced-final and compaction calls opt in; an unmarked
    tool or review-episode call keeps waiting as before.
    """
    token = _ABANDONABLE.set(True)
    try:
        yield
    finally:
        _ABANDONABLE.reset(token)


def _receiver_paused(reservation) -> bool:
    """The send's own task is under a closed owner fence it is not selected out of.

    Unreadable authority keeps waiting (the pre-existing behaviour); it never
    abandons a paid answer on a guess.
    """
    from ouroboros.owner_pause import _member_coordinates, fence_closed, read_fence

    root_drive, root_task_id, task_id = _member_coordinates(reservation.scope)
    if not root_drive or not root_task_id:
        return False
    try:
        fence = read_fence(root_drive, root_task_id)
    except Exception:
        return False
    return bool(fence_closed(fence) and task_id not in (fence.get("selected_members") or {}))


def model_send(reservation, send, *, settle_late=None):
    """One physical sender; its receiver may leave only through the handover below.

    The sender and the receiver race on ONE handover: either the receiver takes
    the answer (or error) and the caller settles it as before, or the receiver
    abandons first (owner Pause) and the SENDER settles whatever later arrives
    through ``settle_late`` — one accounting settlement and one retention
    disposition either way. Abandonment never claims the request unsent or
    cancelled remotely; the executor is not joined, so the caller unwinds at
    once while the sender keeps its reservation.
    """
    from concurrent.futures import ThreadPoolExecutor, wait
    from ouroboros.llm_attempt import _PhysicalSendNotStarted
    from ouroboros.owner_pause import submit_model

    abandonable = bool(_ABANDONABLE.get() and settle_late is not None)
    lock, handover = threading.Lock(), {"state": "waiting"}

    def sender_keeps() -> bool:
        with lock:
            if handover["state"] == "abandoned":
                return True
            handover["state"] = "taken"
            return False

    def owned():
        try:
            result = send()
        except BaseException as exc:
            if sender_keeps():
                handover["confirmed_send"] = settle_late(error=exc)
            raise
        if sender_keeps():
            handover["confirmed_send"] = settle_late(result=result)
        return result

    episode = _PresendWait()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-send")

    def submit(*args):
        # Capture admission under the lock; report only after release, excluding any slow unlink.
        episode.admitted_at = time.monotonic()
        return executor.submit(*args)

    abandoned = False
    try:
        future = _retry_presend(lambda: submit_model(reservation, submit, owned if abandonable else send), episode)
        if not abandonable:
            return future.result()
        while True:
            # Readiness is separate from retrieving the outcome: a provider's
            # own TimeoutError is an outcome, never another polling tick.
            if future.done() or wait((future,), timeout=ABANDON_POLL_SEC).done:
                return future.result()
            if not _receiver_paused(reservation):
                continue
            with lock:
                if handover["state"] != "waiting" or future.done():
                    continue  # completion/cancellation won: retrieve its outcome
                handover["state"] = "abandoned"
            abandoned = True
            # The process still owns this sender's paid settlement (idle retirement waits).
            _ABANDONED_SENDS.add(future)
            future.add_done_callback(_ABANDONED_SENDS.discard)
            raise _abandoned(reservation, future, handover)
    except _PhysicalSendNotStarted as error:
        if episode.admitted_at is None and reservation.provider == "claudexor":
            from ouroboros.credit_admission_evidence import HOST_REFUSAL

            setattr(error, HOST_REFUSAL, reservation.attempt_id)
            error.cancel_pending = False
        raise
    finally:
        executor.shutdown(wait=not abandoned)


def _retain_abandoned(request, reservation, response, capture) -> None:
    """Keep a paid answer its receiver left as evidence; nobody adopts it."""
    from dataclasses import replace
    from ouroboros._usage_settlement import ProviderJob, video_job_request
    from ouroboros.llm_observability import retain_abandoned_response
    from ouroboros.usage_accounting import UsageScope

    if isinstance(response, (ProviderJob, ProviderJob.Projection)) and video_job_request(request):
        # Recovery owns a separate submission record. Keep only the job's receipt here, never its inline clip or source body.
        payload = response.payload if isinstance(response, ProviderJob) else response
        response = {key: payload[key] for key in ("id", "status", "usage") if key in payload} if isinstance(payload, dict) else {}
    retain_abandoned_response(replace(request, drive_root=reservation.drive_root,
                                      task_id=(reservation.scope or UsageScope()).task_id or request.task_id),
                              response, capture)


def _confirmed_late_send(capture, error):
    """Positive sender evidence, independent of price; no inference from the local handoff alone."""
    from ouroboros.transport_custody import attempt_end_known, is_pre_dispatch_transport_failure

    if (capture is not None and capture.state not in {"released", "reserved"}
            and not (error is not None and is_pre_dispatch_transport_failure(error))
            and attempt_end_known(capture, error)):
        return capture.attempt_id


def late_settler(reservation, request, extractor, manifest_ref, capture, late_owner):
    """``model_send``'s ``settle_late``: the SENDER's settlement of an answer its receiver abandoned.

    The late answer or error goes through the SAME accounting and capture as a taken one (so a
    late proof that it never started publishes its release); a received answer is retained as
    evidence (never adopted); the transport's ``late_owner`` then acknowledges or closes it.
    """
    from ouroboros import usage_accounting as ua
    from ouroboros.physical_attempt_context import dispatched

    def settle_late(*, result=None, error=None):
        confirmed = None
        try:
            if error is not None:
                state = ua._terminalize_failed_attempt(reservation, error, request)
                ended = ua._record_attempt_capture(
                    reservation, request, state, candidate_manifest_ref=manifest_ref, exc=error)
            else:
                ua._account_response(reservation, request, result, extractor, manifest_ref)
                ended = ua.last_physical_attempt_capture() or capture
            confirmed = _confirmed_late_send(ended, error)
            if getattr(ended, "state", "") in {"settled", "unresolved"}:
                # The receiver recorded it as still dispatched, and the host's record of the work, whose call may be
                # closed, hears of this send from nobody else. A release has already published itself.
                dispatched(ended)
            if error is None:
                _retain_abandoned(request, reservation, result, ended)
        except Exception:
            log.exception("Late settlement or retention of abandoned attempt %s failed; inspect durable attempt state",
                          reservation.attempt_id)
        if late_owner is not None:
            try:
                late_owner(result, error)
            except Exception:
                log.exception("Late transport custody of abandoned attempt %s failed", reservation.attempt_id)
        return confirmed
    return settle_late


def _abandoned(reservation, sender, outcome):
    """Retire the exact receiver identity, then describe the interruption.

    The retired consumer can never accept this answer (``conflicting_writers``
    stops counting the in-flight attempt as a writer); the next send binds a
    fresh one. A failed retirement write keeps its positive witness (#1554).
    """
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait

    owner = current_model_wait()
    if owner is not None:
        owner.rotate_answer_consumer()
    error = ModelWaitInterrupted("owner_pause")
    error.receiver_abandoned = True
    error.model_sender_future = sender
    error.ledger_attempt_ids = [reservation.attempt_id]

    def after_confirmed_send(report):
        """Use the same sender's completion, even if it beat the receiver's unwind."""
        attempt_id = reservation.attempt_id

        def finished(_done):
            if outcome.get("confirmed_send") == attempt_id:
                report(attempt_id)

        sender.add_done_callback(finished)

    error.after_confirmed_send = after_confirmed_send
    return error


def late_transport_custody(transport):
    """``late_owner`` for a transport whose receiver may leave (owner Pause): its SENDER
    acknowledges a retained answer exactly as an adopted one would be (the answer itself
    is never adopted), then closes the transport."""
    def settle(_result, error):
        try:
            if error is None and getattr(transport, "response_ref", None):
                transport.acknowledge()
        finally:
            transport.close()
    return settle


def close_unless_abandoned(transport) -> None:
    """The receiver's ``finally``: close its transport unless THIS exit is its own
    abandonment, whose sender still polls the transport and closes it after settling."""
    if not getattr(sys.exc_info()[1], "receiver_abandoned", False):
        transport.close()


def close_after_model_send(transport) -> None:
    """A temporary HTTP client stays with its abandoned sender until settlement."""
    sender = getattr(sys.exc_info()[1], "model_sender_future", None)
    if sender is None:
        transport.close()
    else:
        sender.add_done_callback(lambda _done: transport.close())
