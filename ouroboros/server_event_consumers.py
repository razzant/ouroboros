"""Taken worker-event custody and the independent consumer of the process bus's telemetry lane."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Callable

from ouroboros.process_logging import RecordHandoff
from ouroboros.runtime_limits import SUPERVISOR_EVENT_TAKE_MAX_EVENTS

log = logging.getLogger(__name__)
_RELEASE_FAILURES_SEEN: set[str] = set()
_SERVED_FAILURES_SEEN: set[str] = set()
_STOP_LOG = RecordHandoff("supervisor-telemetry-stop")
_TELEMETRY_LOCK = threading.Lock()  # process-local binding and stop intent; never held across a bus RPC or handler
_TELEMETRY: _TelemetryConsumer | None = None
_TELEMETRY_STOP_MAX_SEC = 1.0  # at most one extra second, inside the existing ordinary stop grace
_READY_RETRY_SEC = 0.05
_READY_RETRY_WINDOW_SEC = 2.0  # only brief contention; ordered control still owes the frame


def rotate_worker_event_journals(drive_root: Any) -> None:
    """Rotate only the hot JSONL journals on each tick; dialogue lives in dialog.sqlite.

    The event archives serve custody folding, usage import, swarm rollup and worker boot checks.
    Bounded log and reflection readers use archive backfill.
    """
    from supervisor.state import rotate_jsonl_log_if_needed

    for stem in ("events", "tools", "supervisor", "task_reflections"):
        rotate_jsonl_log_if_needed(drive_root, f"{stem}.jsonl", stem)


def release_delivery(event_q: Any, evt: Any) -> None:
    """The consumer's per-send receipt, including the derived answer key until the last possible write.

    A plain queue or a broken proxy cannot acknowledge membership. The replay duty reads it as unknown;
    the original handler is never retried here. The control consumer calls this from its per-event finally.
    """
    from supervisor.event_observation import outstanding_answers_task

    delivery_id = str(evt.get("delivery_id") or "") if isinstance(evt, dict) else ""
    task_id = outstanding_answers_task(evt) if isinstance(evt, dict) else ""
    try:
        if delivery_id:
            event_q.release_delivery(delivery_id)
        if task_id:
            event_q.release_answers_delivery(task_id)
    except Exception as exc:
        failure_class = type(exc).__name__
        if failure_class not in _RELEASE_FAILURES_SEEN:
            _RELEASE_FAILURES_SEEN.add(failure_class)
            log.warning("Delivery membership release failed (%s); replay reads it as unknown",
                        failure_class, exc_info=True)


def restore_unserved(event_q: Any, first_seq: int, *, retry_first: bool = False) -> float | None:
    """Restore the taken suffix by its first seq; None means the bus could not confirm custody."""
    try:
        return event_q.restore_front(first_seq, retry_first=retry_first)
    except Exception:
        log.error("Could not return the unserved supervisor events from seq %d", first_seq, exc_info=True)
        return None


def note_served_prefix(event_q: Any, count: int | None) -> None:
    """The consumer's stall receipt that a taken batch's dispatched prefix published or
    withdrew its rows. A plain queue or a broken proxy cannot acknowledge the hold; the
    rows keep counting and the hold stays conservative, never longer than the batch it
    already owns."""
    if not count:
        return
    try:
        event_q.note_served_prefix(int(count))
    except Exception as exc:
        failure_class = type(exc).__name__
        if failure_class not in _SERVED_FAILURES_SEEN:
            _SERVED_FAILURES_SEEN.add(failure_class)
            log.warning("Progress-hold served receipt failed (%s); the row keeps counting",
                        failure_class, exc_info=True)


class _TelemetryConsumer:
    def __init__(self, event_q: Any, ctx: Any) -> None:
        self.event_q, self.ctx = event_q, ctx
        self.thread = threading.Thread(target=self._run, name="supervisor-telemetry", daemon=True)
        self.stop_by: float | None = None
        self.drained = False  # saw the empty batch that closes the manager's shutdown prefix
        self.failure = ""
        self.dispatch_incomplete = False  # dispatch itself raised; a normal handler's own outcome is its journal
        self.stop_reported = False

    def splitting(self) -> bool:
        """A live main loop must see loss of its companion; the supervisor already owns the Fault door."""
        if self.failure or not self.thread.is_alive():
            raise RuntimeError(f"Supervisor telemetry consumer ended: {self.failure or 'unexpected exit'}")
        return True

    def _leaving(self) -> bool:
        from ouroboros.server_control import panic_termination_requested

        stop_by = self.stop_by
        return panic_termination_requested() or (stop_by is not None and time.monotonic() >= stop_by)

    def _presence_retry_needed(self, frame: dict) -> bool:
        from supervisor.events import handle_presence_turn_initial

        try:
            return handle_presence_turn_initial(frame, self.ctx, ready_hint=True)
        except Exception:
            log.warning("Presence readiness hint failed; the ordered frame remains", exc_info=True)
            return False

    def _run(self) -> None:
        try:
            from ouroboros.store_bindings import one_read
            from supervisor import events, loop_load
            from supervisor.event_observation import PresenceReadyHint

            # At most one extra batch of hints, in retry order. A full buffer leaves the original
            # on control. Service a due slice alongside every normal batch, even under steady traffic.
            pending: deque[tuple[float, float, dict]] = deque()
            while not self._leaving():
                if self.stop_by is not None:
                    pending.clear()
                timeout = max(0.0, pending[0][0] - time.monotonic()) if pending else None
                batch = self.event_q.drain_telemetry(SUPERVISOR_EVENT_TAKE_MAX_EVENTS, timeout=timeout)
                taken_at = time.monotonic()
                if self._leaving():
                    return
                if not batch and timeout is None:  # a timed empty batch is not the Manager's shutdown cut
                    if self.stop_by is None:
                        raise RuntimeError("Telemetry wait returned empty without a shutdown request")
                    self.drained = not self.dispatch_incomplete
                    return
                for _ in range(len(pending)):
                    due, expires, frame = pending[0]
                    now = time.monotonic()
                    if now < due or self.stop_by is not None or self._leaving():
                        break
                    pending.popleft()
                    if now < expires and self._presence_retry_needed(frame):
                        pending.append((time.monotonic() + _READY_RETRY_SEC, expires, frame))
                with one_read():
                    for index, (evt, _put_at, waited) in enumerate(batch):
                        if self._leaving():
                            return
                        if isinstance(evt, PresenceReadyHint):
                            if self.stop_by is None and self._presence_retry_needed(evt.frame):
                                if len(pending) < SUPERVISOR_EVENT_TAKE_MAX_EVENTS:
                                    now = time.monotonic()
                                    pending.append((now + _READY_RETRY_SEC, now + _READY_RETRY_WINDOW_SEC, evt.frame))
                            continue  # the one real event is measured when control handles it
                        handler_at = time.monotonic()
                        with loop_load.CONSUMER.telemetry_handler(str(evt.get("type") or ""), handler_at,
                                                                  waited + handler_at - taken_at,
                                                                  len(batch) - index - 1):
                            try:
                                events.dispatch_event(evt, self.ctx)
                            except Exception:
                                # Dispatch normally journals handler failures. If it also fails, consume
                                # this event and proceed with the still-owned tail.
                                self.dispatch_incomplete = True
                                log.exception("Supervisor telemetry dispatch did not complete")
        except BaseException as exc:
            if not self._leaving():
                self.failure = type(exc).__name__
                log.exception("Supervisor telemetry consumer failed; its last drain is unconfirmed")

    def wake_for_stop(self) -> None:
        """Separate manager connection: the consumer's connection can already be inside its blocking read."""
        if not self._leaving():
            try:
                self.event_q.stop_telemetry()
            except Exception:
                log.exception("Could not close the supervisor telemetry prefix; drain is unconfirmed")


def start_telemetry(event_q: Any, ctx: Any, *, stopping: Callable[[], bool]) -> _TelemetryConsumer | None:
    """Bind to a serving bus, once. A supervisor revival on that bus changes the context, never the reader."""
    from ouroboros.display_projections import mark_budget_dirty

    global _TELEMETRY
    if not callable(getattr(event_q, "drain_telemetry", None)):
        return None
    with _TELEMETRY_LOCK:
        if stopping():
            return None
        prior = _TELEMETRY
        if prior is not None and prior.event_q is event_q:
            if prior.stop_by is not None:
                raise RuntimeError("This process's telemetry prefix was already closed")
            if prior.ctx is not ctx:
                prior.ctx = ctx
                mark_budget_dirty(ctx)  # an already-claimed usage handler can still mark the prior context
            return prior
        if prior is not None and prior.thread.is_alive():
            raise RuntimeError("A previous event bus still has a telemetry consumer")
        if not callable(getattr(event_q, "stop_telemetry", None)):
            raise RuntimeError("The event bus cannot wake its telemetry consumer on shutdown")
        worker = _TelemetryConsumer(event_q, ctx)
        worker.thread.start()
        _TELEMETRY = worker
        return worker


def telemetry_in_flight() -> bool:
    """Sample again at the final stop census: a reader can exit after its grace. Never join here."""
    worker = _TELEMETRY
    return worker is not None and worker.thread.is_alive()


def finish_telemetry(deadline: float | None) -> bool:
    """Stop after producer custody, before display/manager teardown. True only means no writer is left.

    The Manager snapshots its accepted telemetry prefix at the stop RPC; future puts do not extend it.
    A response, handler or wake hung past the grace leaves a named gap, never a replay or an exit veto.
    Subsequent callers cannot renew the wait. Panic neither requests a drain nor joins a reader.
    """
    from ouroboros.server_control import panic_termination_requested

    if panic_termination_requested():
        return False
    with _TELEMETRY_LOCK:
        worker = _TELEMETRY
        if worker is None:
            return True
        now = time.monotonic()
        first = worker.stop_by is None
        bound = min(deadline if deadline is not None else now, now + _TELEMETRY_STOP_MAX_SEC)
        worker.stop_by = bound if first else min(worker.stop_by, bound)
        bound = worker.stop_by
    if first and worker.thread.is_alive() and now < bound and not panic_termination_requested():
        try:
            threading.Thread(target=worker.wake_for_stop, name="supervisor-telemetry-wake", daemon=True).start()
        except RuntimeError:
            _STOP_LOG.log(log, logging.WARNING, "The supervisor telemetry stop signal could not start", exc_info=True)
    if not panic_termination_requested() and (wait := bound - time.monotonic()) > 0:
        worker.thread.join(timeout=wait)
    stopped = not worker.thread.is_alive()
    if not worker.drained and not panic_termination_requested():
        with _TELEMETRY_LOCK:
            report = not worker.stop_reported
            worker.stop_reported = True
        if report:
            cause = worker.failure or ("dispatch failed" if worker.dispatch_incomplete else "stop grace exhausted")
            _STOP_LOG.log(log, logging.WARNING, "Supervisor telemetry shutdown incomplete (%s); "
                          "unwritten telemetry may be lost", cause)
    return stopped
