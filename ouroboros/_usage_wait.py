"""Caller-owned pre-send accounting waits; no provider retry or task policy below.

Only positive lock contention can keep the same stack alive. Controls come
from the existing model-operation owner. Cleanup and post-response accounting
retain bounded acquisitions. The async bridge joins its mutator on cancellation
so a returned reservation cannot race a successor or lose its local owner.
"""
from __future__ import annotations

import asyncio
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
_CANCEL = contextvars.ContextVar("usage_presend_cancel", default=None)
_CLEANUP = contextvars.ContextVar("usage_cleanup", default=False)
# Acquisition slicing controls responsiveness, not lifetime or quota policy.
ACQUISITION_SLICE_SEC = 0.25
# Process-local ordering of wait entries, including across the off-loop bridge.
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


def direct_accounting_wait_bound(owner):
    """A running direct turn's local accounting allowance, not a lifetime for its transport."""
    from ouroboros.config import get_task_idle_timeout_sec

    return float(get_task_idle_timeout_sec()) if owner is not None and owner.task.get("_is_direct_chat") else None


class _PresendWait:
    """One caller's local admission episode. Nothing here repeats a provider or tool body."""

    def __init__(self, check=True, *, before_task_start=False, controls=None, model_submission=False):
        from ouroboros.model_wait import current_model_wait, dispatch_deadline_remaining_sec

        self.check = check
        self.before_task_start = before_task_start
        self.controls = controls  # a caller context whose bounds this wait's own control check reads
        self.model_submission = model_submission
        self.owner = current_model_wait()
        self.owned = self.owner is not None or dispatch_deadline_remaining_sec() is not None
        self.interactive_bound = None if before_task_start else direct_accounting_wait_bound(self.owner)
        self.started = time.monotonic()
        self.episode_id = uuid.uuid4().hex
        self.entered = False

    def _require_interactive_time(self, elapsed, *, reentry=False):
        if self.interactive_bound is not None and elapsed >= self.interactive_bound:
            if reentry:
                self._check_wait_controls(reentry=True)
            from ouroboros.llm_attempt import PhysicalDispatchInterrupted, _PhysicalSendNotStarted

            # Only the local submission loop still owns a marked attempt whose sender has not been handed off.
            refusal = _PhysicalSendNotStarted if self.model_submission else PhysicalDispatchInterrupted
            raise refusal("accounting_wait_expired")

    def check_reentry(self):
        # A probe that would now succeed must not skip the bound crossed during the outside sleep.
        if self.entered and self.interactive_bound is not None:
            self._require_interactive_time(time.monotonic() - self.started, reentry=True)

    def _check_wait_controls(self, *, reentry=False):
        from ouroboros.store import StoreBusy, admission_acquisition

        # Controls must be checked even while the storage they usually inspect is busy.
        # A positive local control wins; a transient probe gap retains this same wait.
        try:
            with admission_acquisition():
                if reentry and caller_left():
                    raise asyncio.CancelledError()
                if self.check or (reentry and self.controls is None):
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
        elapsed = time.monotonic() - self.started
        self._require_interactive_time(elapsed)
        if not self.owned and elapsed >= USAGE_LOCK_TIMEOUT_SEC:
            raise error
        if not self.entered:
            self.entered = True
            _note_presend_wait()
            _hold(self.owner, "entered", self.started, self.episode_id)
        return ACQUISITION_SLICE_SEC

    def close(self, ended_at=None):
        if self.entered:
            _hold(self.owner, "ended", self.started, self.episode_id, **({} if ended_at is None else {"ended_at": ended_at}))


def retry_presend(function, *, check=True, before_task_start=False, controls=None, model_submission=False,
                  defer_wait_close=None):
    """Retry only a supplied unsent preparation/transaction AFTER it unwound its locks.

    The caller must keep invocation identity outside the callback and must stop using
    this helper once it has submitted an executor. In particular, never wrap send(),
    mark_dispatched's physical claim, or an arbitrary tool handler.
    ``before_task_start`` is a task's own unpaid preparation before its body runs (owner
    2026-10-21, A: an unstarted message waits for storage and starts once): no direct-turn
    idle window ends it; Stop, Panic, deadlines and the execution ceiling still do. A readable
    accepted Pause ends preparation before the body, for its existing zero-dispatch park.
    ``controls``: the context whose bounds the waits' own control checks read (a nested start's caller); the
    function, its locks and this loop stay in the current one.
    ``model_submission`` is only for handing a marked attempt to its executor; the wait's own expiry proves no handoff.
    ``defer_wait_close`` is the caller's effect-boundary ExitStack: capture elapsed wait here, but publish its paired
    end after the caller leaves that boundary. A synchronous diagnostic append cannot delay an admitted effect.
    """
    from ouroboros.store import admission_acquisition
    from ouroboros import queue_observation

    episode = _PresendWait(check, before_task_start=before_task_start, controls=controls,
                           model_submission=model_submission)
    try:
        while True:
            episode.check_reentry()
            try:
                with admission_acquisition():
                    if check:
                        _check()
                    elif before_task_start and episode.entered and episode.owner is not None:
                        from ouroboros.model_wait import dispatch_control_reason
                        from ouroboros.llm_attempt import PhysicalDispatchInterrupted
                        if reason := dispatch_control_reason(episode.owner, before_task_start=True):
                            raise PhysicalDispatchInterrupted(reason)
                    return function()
            except Exception as exc:
                queue_observation._sleep(episode.delay(exc))  # transaction/launch lock have exited
    finally:
        if defer_wait_close is not None and episode.entered:
            defer_wait_close.callback(episode.close, time.monotonic())
        else:
            episode.close()


async def retry_presend_async(function, *, check=True, model_submission=False):
    """A nonblocking local submission on THIS loop; only its outside wait yields."""
    from ouroboros.store import admission_acquisition

    episode = _PresendWait(check, model_submission=model_submission)
    try:
        while True:
            episode.check_reentry()
            try:
                with admission_acquisition():
                    if check:
                        _check()
                    return function()
            except Exception as exc:
                await asyncio.sleep(episode.delay(exc))
    finally:
        episode.close()


def caller_left() -> bool:
    """The caller a worker thread serves stopped awaiting it: ``_CANCEL``, set on that caller's cancellation by
    ``presend_off_loop`` and by ``LLMClient.chat_async``'s built-in model worker."""
    cancel = _CANCEL.get()
    return cancel is not None and cancel.is_set()


def _check() -> None:
    if caller_left():
        raise asyncio.CancelledError()
    from ouroboros.llm_attempt import require_physical_dispatch_window

    require_physical_dispatch_window()


def _hold(owner, phase: str, started: float, episode_id: str, *, ended_at=None) -> None:
    if owner is None:
        return
    try:
        from ouroboros.loop_messages import _emit_checkpoint_event

        detail = "Waiting for accounting access" if phase == "entered" else "Accounting wait ended"
        _emit_checkpoint_event(owner.event_queue, owner.task_id, pathlib.Path(owner.drive_root) / "logs", {
            "checkpoint_kind": "usage_lock_wait", "owner_visible": True,
            "phase": phase, "episode_id": episode_id,
            "elapsed_sec": (time.monotonic() if ended_at is None else ended_at) - started,
            "detail": detail, "content": detail, "text": detail, "role": "system", "system_type": "task_checkpoint",
            **({"chat_id": owner.task["chat_id"]} if "chat_id" in owner.task else {}),
        })
    except Exception:
        log.debug("Could not disclose accounting wait", exc_info=True)


def send_acquisition(check=None):
    """One probe inside retry_presend; only the caller sleeps, after accounting unwinds."""
    from ouroboros.model_wait import current_model_wait, dispatch_deadline_remaining_sec

    checked = (current_model_wait() is not None or dispatch_deadline_remaining_sec() is not None
               or _CANCEL.get() is not None)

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


def transition_acquisition(state, check=None):
    return cleanup_acquisition if _CLEANUP.get() else send_acquisition(check) if state == "dispatched" else None


def cleanup_acquisition(root):
    from ouroboros import usage_accounting as ua

    return ua._locked(root, timeout_sec=ACQUISITION_SLICE_SEC)


async def presend_off_loop(function, *args, on_cancel=None, **kwargs):
    """Copy ContextVars; cancel cooperatively and JOIN before unwinding custody."""
    from ouroboros import usage_accounting as ua

    def invoke():
        ua.adopt_physical_attempt_capture(None)
        result = function(*args, **kwargs)
        return result, ua.last_physical_attempt_capture()

    cancelled = threading.Event()
    token = _CANCEL.set(cancelled)
    try:
        future = asyncio.create_task(asyncio.to_thread(invoke))
    finally:
        _CANCEL.reset(token)
    try:
        result, capture = await asyncio.shield(future)
        if capture is not None:
            ua.adopt_physical_attempt_capture(capture)
        return result
    except asyncio.CancelledError:
        cancelled.set()
        # A second cancellation cannot abandon a mutator already holding money.
        while not future.done():
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError:
                continue
            except BaseException:
                break
        if not future.cancelled() and future.exception() is None and on_cancel:
            # A reservation may have committed just as cancellation arrived.
            # Cleanup itself is bounded and joined under the same rule.
            cleanup = asyncio.create_task(asyncio.to_thread(on_cancel, future.result()[0]))
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    continue
            failure = cleanup.result()
            capture = getattr(failure, "physical_attempt_capture", None)
            if capture is not None:
                ua.adopt_physical_attempt_capture(capture)
        raise


class PresendReadCancelled(asyncio.CancelledError):
    """Cancellation before the bound generation sender can run: at a read-only gate, or while its send waits in line
    for its slot (``presend_gate``); its ledger reason keeps this one name for both."""

    def __init__(self, attempt_id: str, *args):
        super().__init__(*args)
        self.attempt_id = attempt_id


@contextlib.contextmanager
def presend_gate():
    """Around an await that precedes the bound generation sender (a preparatory read, a wait in line for its slot):
    a cancellation there proves that sender was never called, so it rises as ``PresendReadCancelled`` naming the
    dispatched attempt, still a cancellation for its caller."""
    from ouroboros.usage_accounting import last_physical_attempt_capture

    capture = last_physical_attempt_capture()
    try:
        yield
    except asyncio.CancelledError as exc:
        if isinstance(exc, PresendReadCancelled) or capture is None or capture.state != "dispatched":
            raise
        raise PresendReadCancelled(capture.attempt_id, *exc.args) from exc


async def presend_read_off_loop(read):
    """Join a preparatory read; only such a gate can prove its next sender was never called."""
    with presend_gate():
        return await presend_off_loop(read)


async def postresponse_off_loop(function, *args, retain_on_cancel):
    """Join accounting, retain the received answer, then propagate cancellation.

    The response already exists: cancellation cannot cancel accounting or
    skip its unresolved fallback. It still forbids caller continuation. The
    existing private response store owns retention, not the cancelled stack.
    """
    from ouroboros import usage_accounting as ua

    def invoke():
        result = function(*args)
        return result, ua.last_physical_attempt_capture()

    future = asyncio.create_task(asyncio.to_thread(invoke))
    cancelled = None
    while True:
        try:
            response, capture = await asyncio.shield(future)
            break
        except asyncio.CancelledError as exc:
            if future.cancelled():
                raise  # Not a caller cancellation; no outcome to invent.
            cancelled = exc
    ua.adopt_physical_attempt_capture(capture)
    if cancelled is None:
        return response
    cancelled.physical_attempt_capture = capture
    cancelled.response = response
    retention = asyncio.create_task(asyncio.to_thread(retain_on_cancel, response, capture))
    while not retention.done():
        try:
            await asyncio.shield(retention)
        except asyncio.CancelledError:
            continue
        except Exception:
            break
    try:
        cancelled.response_manifest_ref = retention.result()["manifest_ref"]
    except Exception as exc:
        # Keep the exact object on the exception too; do not turn a failed
        # retention into success or authorize execution after Stop.
        cancelled.response_retention_error = type(exc).__name__
        log.exception("Failed to retain cancelled paid response")
    raise cancelled


# The main round's own answer wait (``receiver_abandonable``) re-reads its
# owner Pause fence at this interval: responsiveness, not a lifetime or bound.
ABANDON_POLL_SEC = 0.5
_ABANDONABLE = contextvars.ContextVar("model_receiver_abandonable", default=False)
# Abandoned senders (async tasks, sync futures) and their closes, until each settles.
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

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-send")
    abandoned = False
    try:
        future = retry_presend(lambda: submit_model(reservation, executor.submit, owned if abandonable else send),
                               model_submission=True)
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
    finally:
        executor.shutdown(wait=not abandoned)


def retain_unadopted(request, reservation, **facts):
    """The retention callback for a paid answer its receiver will not adopt (cancelled or abandoned)."""
    from dataclasses import replace
    from ouroboros._usage_settlement import ProviderJob, video_job_request
    from ouroboros.llm_observability import retain_cancelled_response
    from ouroboros.usage_accounting import UsageScope

    target = replace(request, drive_root=reservation.drive_root,
                     task_id=(reservation.scope or UsageScope()).task_id or request.task_id)

    def retain(response, capture):
        if isinstance(response, (ProviderJob, ProviderJob.Projection)) and video_job_request(request):
            # Recovery owns a separate submission record. Keep only the job's receipt here, never its inline clip or source body.
            payload = response.payload if isinstance(response, ProviderJob) else response
            response = {key: payload[key] for key in ("id", "status", "usage") if key in payload} if isinstance(payload, dict) else {}
        return retain_cancelled_response(target, response, capture, **facts)
    return retain


def _observe_late_outcome(capture) -> None:
    """Tell the sender's bound observer how an abandoned attempt ended: settled or unresolved is still a send, and the
    host's record of the work would otherwise never hear it. A release has already published itself."""
    from ouroboros.physical_attempt_context import dispatched

    if getattr(capture, "state", "") in {"settled", "unresolved"}:
        dispatched(capture)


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
    late proof that it never started publishes its release, like the async sender's); a received
    answer is retained as evidence (never adopted); the transport's ``late_owner`` then
    acknowledges or closes it. The receiver recorded the attempt as still dispatched, so a
    send's own outcome is published too (``_observe_late_outcome``), even after its call closed.
    """
    from ouroboros import usage_accounting as ua

    retain = retain_unadopted(request, reservation, control_reason="owner_pause_abandoned")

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
            _observe_late_outcome(ended)
            if error is None:
                retain(result, ended)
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


async def model_send_async(reservation, complete, *, retain_on_cancel, retain_on_abandon=None, late_owner=None):
    """Owner Pause hands settlement to the sender; caller cancellation joins it."""
    from ouroboros import usage_accounting as ua
    from ouroboros.owner_pause import submit_model

    outcome = {}
    async def invoke():
        outcome["entered"] = True
        try:
            outcome["response"] = await complete()
        except BaseException as exc:
            outcome["error"] = exc
        finally:
            outcome["capture"] = ua.last_physical_attempt_capture()
        # No await separates completion from its handover. Only the event loop
        # changes this state, so Pause cannot also take a completed outcome.
        if outcome.get("abandoned"):
            outcome["confirmed_send"] = _confirmed_late_send(outcome["capture"], outcome.get("error"))
            _observe_late_outcome(outcome.get("capture"))
            try:
                if "error" not in outcome:
                    await asyncio.to_thread(retain_on_abandon, outcome["response"], outcome["capture"])
            except Exception:
                log.exception("Failed to retain abandoned paid response")
            finally:
                if late_owner is not None:
                    try:
                        await asyncio.to_thread(late_owner, outcome.get("response"), outcome.get("error"))
                    except Exception:
                        log.exception("Failed to close abandoned model transport")
        else:
            outcome["taken"] = True
        return outcome.get("response")  # Preserve exception identity in outcome.

    try:
        future = await retry_presend_async(
            lambda: submit_model(reservation, lambda run, fn: run(asyncio.create_task, fn()), invoke),
            model_submission=True)
    except BaseException as exc:
        exc.model_sender_not_started = True
        raise
    try:
        if _ABANDONABLE.get() and retain_on_abandon is not None:
            while not future.done():
                done, _pending = await asyncio.wait((future,), timeout=ABANDON_POLL_SEC)
                if done:
                    break
                if not outcome.get("taken") and _receiver_paused(reservation):
                    outcome["abandoned"] = True
                    # asyncio keeps weak references to tasks. The sender owns
                    # its paid receipt even after this receiver has unwound.
                    _ABANDONED_SENDS.add(future)
                    future.add_done_callback(_ABANDONED_SENDS.discard)
                    raise _abandoned(reservation, future, outcome)
        response = await asyncio.shield(future)
        if "error" in outcome:
            raise outcome["error"]
        return response
    except asyncio.CancelledError as cancelled:
        future.cancel()
        while not future.done():
            try:
                await asyncio.shield(future)
            except BaseException:
                if future.done():
                    break
        if not outcome.get("entered"):
            cancelled.model_sender_cancelled_before_entry = True
            raise cancelled
        try:
            response = future.result()
            if "error" in outcome:
                raise outcome["error"]
        except BaseException:
            # Task boundaries may synthesize a fresh CancelledError. Keep the
            # caller's cancellation, carrying the exact joined paid outcome.
            error = outcome.get("error", cancelled)
            for field in ("response", "response_manifest_ref", "response_retention_error", "physical_attempt_capture"):
                if hasattr(error, field):
                    setattr(cancelled, field, getattr(error, field))
            raise cancelled from error
        capture = outcome.get("capture")
        # Completion won the cancellation race; its value is still a paid answer.
        cancelled.response, cancelled.physical_attempt_capture = response, capture
        retention = asyncio.create_task(asyncio.to_thread(retain_on_cancel, response, capture))
        while not retention.done():
            try:
                await asyncio.shield(retention)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        try:
            cancelled.response_manifest_ref = retention.result()["manifest_ref"]
        except Exception as exc:
            cancelled.response_retention_error = type(exc).__name__
            log.exception("Failed to retain cancelled paid response")
        raise cancelled
    finally:
        capture = outcome.get("capture")
        if capture is not None:
            ua.adopt_physical_attempt_capture(capture)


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


async def aclose_after_model_send(transport) -> None:
    """Async temporary-client custody follows the same exact sender future."""
    sender = getattr(sys.exc_info()[1], "model_sender_future", None)
    if sender is None:
        await transport.aclose()
        return

    def close(_done):
        task = asyncio.create_task(transport.aclose())
        _ABANDONED_SENDS.add(task)
        def finished(done):
            _ABANDONED_SENDS.discard(done)
            if not done.cancelled() and done.exception() is not None:
                log.error("Failed to close abandoned HTTP client", exc_info=done.exception())
        task.add_done_callback(finished)
    sender.add_done_callback(close)
