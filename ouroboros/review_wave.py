"""One wave's author detach latch, physical-worker capacity and the collection of its seats.

Logical drains and free rejoins never own permits. The first observed detach is
shared even after the author consumes the mailbox event that caused it. A seat whose
answer arrived but could not be saved returns a pending row to its observers at once;
the answer stays held in this process under its operation id and only its save is
retried (#3139). A synchronous caller observes a wave without ever joining it.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import copy
import logging
import queue
import threading
import time
from contextlib import contextmanager

log = logging.getLogger(__name__)
# A held answer's own ended worker retries its save, doubling the wait up to the cap.
SAVE_RETRY_FIRST_SEC, SAVE_RETRY_MAX_SEC = 1.0, 60.0

_CURRENT = contextvars.ContextVar("review_wave", default=None)


class ReviewWave:
    def __init__(self, capacity=None):
        self.capacity = capacity
        self.running = 0
        self.entries = {}
        self.detached = False
        self.reason = ""
        self.operation = None
        self.continuation_wait = None
        self._receiving_continuations = False
        self.condition = threading.Condition(threading.RLock())

    @contextmanager
    def continuation_observation(self):
        """Keep one continuation's author wait until the fan-out returns.

        Another drain can arrive after that seat answered. It can observe the author's
        wait without entering that seat's execution, control or clock scope.
        """
        self._receiving_continuations = True
        try:
            yield
        finally:
            with self.condition:
                self._receiving_continuations = False
                held, self.continuation_wait = self.continuation_wait, None
            if held is not None:
                held.drain_returned()

    def keep_continuation_wait(self, operation):
        if getattr(operation, "continuation_author", None) is not None:
            with self.condition:
                if self._receiving_continuations and self.continuation_wait is None and operation.enter():
                    self.continuation_wait = operation

    @contextmanager
    def recorded_continuation_wait(self, request, custodian):
        """Observe an exact continued seat without joining its launch or clock scope.

        The collector passes its own live custodian, or None after proving a pending entered start.
        The fan-out retains one local wait; after detach the worker can keep it through settlement.
        """
        from ouroboros.model_wait import current_model_wait
        from ouroboros.review_operation import ReviewOperation
        from ouroboros.review_pause import author_drain

        parent = current_model_wait()
        with self.condition:
            if self._receiving_continuations and self.continuation_wait is None:
                if custodian is not None:
                    self.keep_continuation_wait(custodian)
                elif parent is not None and parent.task_id == request.task_id:
                    operation = ReviewOperation(parent=parent, request=request, task_id=parent.task_id,
                                                result_root=parent.canonical_root, wait_only=True)
                    self.keep_continuation_wait(operation)
                    operation.register()
            wait = self.continuation_wait
        with author_drain(parent, wait):
            yield

    def _inherit_detach(self, entry):
        entry.author_left_for = self.reason
        if self.reason:
            return
        from ouroboros.owner_pause import launch_lock
        from ouroboros.review_pause import hold_review_launch, operation_author_coordinates

        root, task, _ = operation_author_coordinates(self.operation)
        with launch_lock(root, task):
            hold_review_launch(entry)

    def register(self, entry):
        with self.condition:
            self.entries[id(entry)] = entry
            if self.detached:
                self._inherit_detach(entry)
            self.condition.notify_all()

    def observe_detach(self, operation, observer):
        with self.condition:
            operation = operation or self.continuation_wait
            if not self.detached and operation is not None and observer(operation, list(self.entries.values())):
                self.detached, self.operation = True, operation
                self.reason = next((getattr(entry, "author_left_for", "") for entry in self.entries.values()), "")
                self.condition.notify_all()
            return self.detached

    @contextmanager
    def worker(self, entry):
        """Hold capacity through durable settlement, including after author detach."""
        with self.condition:
            while self.capacity is not None and self.running >= self.capacity and not entry.pause_before_launch:
                self.condition.wait()
            admitted = not entry.pause_before_launch
            if admitted:
                self.running += 1
        try:
            yield admitted
        finally:
            with self.condition:
                # The physical worker has ended once its answer is saved or held for a save-only
                # retry; a held answer keeps its custody, never this wave's capacity.
                if admitted and (entry.event.is_set() or entry.returned.is_set()):
                    self.running -= 1
                self.condition.notify_all()

    def collect(self, request, slot_entries, slot_deadlines, immediate, result_queue, *, clock, operation, detaches):
        """Wait for the wave's started seats until each returns, its window ends, the caller's
        drain deadline passes or the author detaches; return ``(actors, detached)``."""
        from ouroboros import review_pause
        from ouroboros.deadline_utils import seconds_until
        from ouroboros.model_wait import current_model_wait

        actors = list(immediate.values())
        pending = set(slot_entries) - immediate.keys()
        drain_deadline = getattr(request, "drain_deadline", None)
        while pending and (drain_deadline is None or time.monotonic() < drain_deadline):
            calendar_remaining = seconds_until(getattr(request, "deadline_at", ""))
            wait_context = current_model_wait()
            waiting_slots = wait_context.waiting_slots() if wait_context is not None else set()
            for slot_id in pending:
                entry = slot_entries[slot_id]
                if not entry.waiting_for_capacity and entry.logical_deadline is not None:
                    slot_deadlines[slot_id] = entry.logical_deadline
            expired = {slot_id for slot_id in pending if not slot_entries[slot_id].waiting_for_capacity
                       and slot_deadlines[slot_id] <= clock(slot_id)}
            if calendar_remaining == 0.0:
                expired.update(pending & waiting_slots)
            pending.difference_update(expired)
            if not pending:
                break
            # Launched episodes finish; unsent preparation stays owned and cannot launch. A drain no author operation
            # owns (a recorded seat this call neither chose nor proved unsent) leaves with its wave, sending nothing new.
            if self.observe_detach(operation, detaches):
                return actors, True
            remaining = min(review_pause.DETACH_POLL_SEC if slot_entries[slot_id].waiting_for_capacity
                            else slot_deadlines[slot_id] - clock(slot_id) for slot_id in pending)
            if calendar_remaining is not None and pending & waiting_slots:
                remaining = min(remaining, calendar_remaining)
            if drain_deadline is not None:
                remaining = min(remaining, drain_deadline - time.monotonic())
            remaining = review_pause.drain_slice(remaining)  # the author's fence and the wave's detach, each slice
            try:
                # A slot can expire between the expiry check and the clock reread.
                actor = result_queue.get(timeout=max(0.0, remaining))
            except queue.Empty:
                continue
            if actor.slot_id in pending:
                actors.append(actor)
                pending.remove(actor.slot_id)
        return actors, False


    @staticmethod
    def release_roster(request, slots, slot_entries, returned, slot_deadlines, clock):
        """Register the WHOLE released roster under ONE lock hold before any released row is
        minted: a slot settling at once then finds the complete roster and cannot split the
        wave into two frames. A settled slot or one past its own window is not released."""
        from ouroboros.review_custody import RELEASED_UNRESOLVED, _ACTIVE_LOCK, _RELEASED_WAVES, _wave_key, released_slot_unresolved
        from ouroboros.review_records import actor_held_before_send

        released_ids = set()
        with _ACTIVE_LOCK:
            for slot in slots:
                slot_id = str(getattr(slot, "slot_id", "") or "")
                entry = slot_entries.get(slot_id)
                if (slot_id in returned or entry is None or entry.event.is_set()
                        or slot_deadlines.get(slot_id, 0.0) <= clock(slot_id)):
                    continue
                entry.released_early = True
                released_ids.add(slot_id)
            key, plan = _wave_key(request), getattr(request, "surface", "") == "plan_review"
            roster = _RELEASED_WAVES.get(key)
            if released_ids and roster is None:
                roster = _RELEASED_WAVES[key] = {"slots": {}, "total": len(slots)}
            if roster is None:
                return released_ids
            for sid in released_ids:
                roster["slots"].setdefault(sid, "")
                if plan:
                    _bind_released_plan_slot(roster, sid, slot_entries[sid].operation_id, worker_released=True)
            if plan:
                # A fast answer has no released callback; carry its evidence in the same wave, even when
                # every seat in this continuation's own subset already returned.
                for slot in slots:
                    sid = slot.slot_id
                    entry = slot_entries.get(sid)
                    actor = returned.get(sid) or (entry.actor if entry is not None and entry.event.is_set() else None)
                    if actor is not None and (actor.operation_state not in {"pending_dispatch", "in_flight"} or actor_held_before_send(actor)):
                        if sid in released_ids:  # the registered worker, not the barrier, will publish this seat
                            continue
                        _bind_released_plan_slot(roster, sid, actor.operation_id)
                        roster["slots"][sid] = RELEASED_UNRESOLVED if released_slot_unresolved(actor) else str(actor.status or "settled")
                        roster.setdefault("actors", {})[sid] = {"actor": copy.deepcopy(actor), "slot": slot}
        return released_ids


def _bind_released_plan_slot(roster, seat_id, operation_id, *, worker_released=False):
    """Bind under the release lock. A live worker supersedes a pre-send hold, not a real same-key outcome."""
    from ouroboros.review_records import actor_held_before_send

    operations = roster.setdefault("operations", {})
    actors = roster.get("actors") or {}
    if operations.get(seat_id) != operation_id or (
            worker_released and actor_held_before_send(actors.get(seat_id, {}).get("actor"))):
        operations[seat_id] = operation_id
        roster["slots"][seat_id] = ""
        actors.pop(seat_id, None)


@contextmanager
def review_wave_scope(capacity=None):
    wave = _CURRENT.get()
    if wave is None:
        wave = ReviewWave(capacity)
    elif capacity is not None and wave.capacity is None:
        wave.capacity = capacity
    token = _CURRENT.set(wave)
    try:
        yield wave
    finally:
        _CURRENT.reset(token)


def current_review_wave():
    return _CURRENT.get()


def pending_without_prompt(root, *, task_id, surface, row, retry_key, root_task_id, review_contract, nudge):
    """Before a prompt is durable, only the exact registered owner can attest pending custody."""
    from pathlib import Path
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK, _frozen_actor
    from ouroboros.review_dispatch import recorded_binding_conflicts, recorded_invocation_tokens, review_operation_binding

    binding = row.get("recovery_binding")
    if not isinstance(binding, dict) or not binding.get("request_key"):
        return None
    root = Path(root).absolute()
    with _ACTIVE_LOCK:
        live = _ACTIVE.get(str(binding["request_key"]))
        if live is None or live.operation_id != row.get("operation_id") or not live.assignment or live.event.is_set():
            return None
        if live.storage_root != root:
            return None
        request, slot = live.assignment
        actor = live.actor
        actor_tokens = recorded_invocation_tokens({"usage": actor.usage, "recovery_binding": actor.recovery_binding}) if actor else set()
        expected = review_operation_binding(request, slot, live.operation_id)
        if (not all(expected.get(key) for key in ("subject_hash", "review_contract", "roster_hash", "root_task_id"))
                or live.recovery_binding != expected or recorded_binding_conflicts(binding, expected)
                or (request.task_id, request.surface, request.retry_key) != (task_id, surface, retry_key)
                or slot.slot_id != str(row.get("slot_id") or row.get("slot") or "")
                or actor is not None and recorded_invocation_tokens(row) not in (set(), actor_tokens)
                or (root_task_id and expected["root_task_id"] != root_task_id)
                or (review_contract and expected["review_contract"] != review_contract)):
            return None
        if nudge and live.save_requested is not None:
            live.save_requested.set()
        return _frozen_actor(row, slot)  # no text exposed until the durable assignment is verified


def hold_unsaved_answer(entry, slot, actor, exc, *, save, publish, result_queue):
    """The worker returned but its answer's durable write failed: keep the answer under its
    operation id (the registry still names it, so no caller sends it again), never ready, and
    give the waiting observer a pending row now. Only the physical worker keeps the save closure."""
    from ouroboros.review_custody import _ACTIVE_LOCK

    requested = threading.Event()

    def retry():
        try:
            save()
        except Exception as again:
            entry.save_error = f"{type(again).__name__}: {again}"
            log.warning("Review %s answer still unsaved: %s", entry.operation_id, entry.save_error)
            return False
        publish(late=True)  # its observers already left with a pending row
        return True

    with _ACTIVE_LOCK:
        entry.actor, entry.save_requested = actor, requested
        entry.save_error = f"{type(exc).__name__}: {exc}"
    log.warning("Review %s answered but its outcome was not saved (%s); the answer is held for a save-only retry",
                entry.operation_id, entry.save_error)
    result_queue.put(relay_answer(entry, slot))
    entry.returned.set()
    return retry


def relay_answer(entry, slot, *, request_save=False):
    """Read a returned seat without filesystem I/O, including when its save is still in progress: a pending row
    then keeps the held answer's ids and its start's bare ``service_gap`` code, never the answer itself."""
    from ouroboros.review_operation import stamp_review_controller
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.review_custody import _ACTIVE_LOCK
    from ouroboros.review_session_usage import service_gap_delivery

    with _ACTIVE_LOCK:
        actor = entry.actor
        ready = entry.event.is_set()
        if request_save and entry.save_requested is not None:
            entry.save_requested.set()
    if ready:
        return copy.deepcopy(actor)
    actor = ReviewActorRecord(slot.slot_id, slot.model, "error", operation_id=entry.operation_id,
                              operation_state="in_flight", awaiting_since=entry.started_at, late_result_pending=True,
                              recovery_binding=dict(actor.recovery_binding or entry.recovery_binding),
                              prompt_ref=dict(actor.prompt_ref),
                              usage={**{key: actor.usage[key] for key in ("pending_invocation_id", "delegated_run_id")
                                        if actor.usage.get(key)},
                                     **service_gap_delivery(actor.usage.get("review_source_delivery"))},
                              error="The reviewer answered, but saving its answer failed. "
                                    "The answer stays in this process for a save-only retry. Collect the same review.")
    stamp_review_controller(actor, entry)
    return actor


def retry_unsaved_answer(entry, retry):
    """In the ended worker's own thread, retry a held save until it lands or this process ends:
    one thread per held answer, never one per observer's poll."""
    requested = entry.save_requested
    delay = SAVE_RETRY_FIRST_SEC
    # One early explicit nudge per interval; calls during an outstanding write
    # coalesce. After a failed early write the remaining interval still applies.
    while True:
        retry_at = time.monotonic() + delay
        requested.wait(delay)
        try:
            if retry():
                return
        finally:
            requested.clear()
        entry.event.wait(max(0.0, retry_at - time.monotonic()))
        delay = min(SAVE_RETRY_MAX_SEC, delay * 2)


class ReviewThreadUnstarted(RuntimeError):
    """The callable was prevented from running, even if its thread was scheduled."""


def worker_unstarted(entry, slot, retry_state, pending_attempts, usage_ctx, result_queue):
    """No local reader ran. A known external invocation retains its original address and unknown cost."""
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK
    from ouroboros.review_operation import release_review_operation, stamp_review_controller
    from ouroboros.review_records import ReviewActorRecord

    actor = ReviewActorRecord(
        slot.slot_id, slot.model, "error" if retry_state else "not_dispatched", operation_id=entry.operation_id,
        operation_state="in_flight" if retry_state else "not_dispatched", late_result_pending=bool(retry_state),
        error=("Could not start the local reader; the original external review remains pending." if retry_state
               else "Could not start the local review worker."), recovery_binding=dict(entry.recovery_binding),
        usage={key: retry_state[key] for key in ("pending_invocation_id", "delegated_run_id") if retry_state.get(key)},
    )
    if retry_state:
        actor.recovery_binding["pending_invocation_id"] = retry_state["pending_invocation_id"]
    stamp_review_controller(actor, entry)
    with _ACTIVE_LOCK:
        if _ACTIVE.get(entry.key) is entry:
            if retry_state:
                pending_attempts[entry.key] = retry_state
                usage_ctx._review_pending_invocations = pending_attempts
            _ACTIVE.pop(entry.key)
        entry.actor = actor
        entry.event.set()
        entry.returned.set()
    result_queue.put(actor)
    release_review_operation(entry)


def copy_review_context() -> contextvars.Context:
    """Keep the host's scope (usage, Settings, operator, deadlines, Pause and wave).
    Invocation-local receipts, admission and preparation callbacks belong to the caller.
    Reset only our copy, never a sidecar still in use by another tool.
    """
    from ouroboros.extension_late_result import _CALL_REF
    from ouroboros.model_wait import _REPREPARE
    from ouroboros.owner_pause import _ADMITTED, _CALL_END, _TOOL_OPERATION
    from ouroboros.place_guard import _OWNER_DM_CALL
    from ouroboros.presence_carrier import _CARRIER
    from ouroboros.tool_call_log import _ACTIVE_CALL
    from ouroboros.tools.tool_result import _TOOL_RESULT_STATE

    copied = contextvars.copy_context()
    for var in (_TOOL_OPERATION, _ADMITTED, _CALL_END, _ACTIVE_CALL, _TOOL_RESULT_STATE,
                _CALL_REF, _OWNER_DM_CALL, _REPREPARE, _CARRIER):
        if var in copied:
            copied.run(var.set, None)
    return copied


def start_observed(fn, *args, unstarted=None, name=None, done=None, report_uncaught: bool = False,
                   context: contextvars.Context | None = None):
    """Start ``fn(*args)`` in its own daemon thread under ``context`` (default: a copy of this
    context); return its future (``done``, when the caller already holds it to handle a start that
    raises).

    A caller waiting on the future never joins the thread: interrupted, it leaves at once while
    the producer goes on to settle into custody, and process exit does not wait for it either."""
    done = concurrent.futures.Future() if done is None else done

    def run():
        if not done.set_running_or_notify_cancel():
            return  # the submitter proved this callable cannot take custody
        try:
            result = fn(*args)
        except BaseException as exc:
            done.set_exception(exc)
            if report_uncaught:
                raise  # a detached worker has no Future reader; keep threading.excepthook's diagnostic
        else:
            done.set_result(result)

    try:
        run_context = copy_review_context() if context is None else context
        thread = threading.Thread(target=run_context.run, args=(run,), daemon=True,
                                  name=name or f"ouroboros-review-observed-{getattr(fn, '__name__', 'call')}")
        thread.start()
    except BaseException as exc:
        if done.cancel():
            if unstarted is not None:
                unstarted()
            if isinstance(exc, RuntimeError):
                raise ReviewThreadUnstarted(str(exc)) from exc
        elif isinstance(exc, RuntimeError):
            return done  # the target already claimed custody; drain its actual result
        raise  # e.g. owner interruption, even if its callable already took custody
    return done


def run_review_coroutine(coro, leave=None):
    """Run a review coroutine from synchronous code: its loop always runs in its own thread, and
    a failure of the started run is its result, never a reason to run it again. A caller leaving
    while the run still goes, from its start or its wait, calls ``leave(run)`` before its own
    unwinding and never joins; a run it can still cancel has sent nothing and never will."""
    run = concurrent.futures.Future()
    try:
        return start_observed(asyncio.run, coro, unstarted=coro.close, done=run).result()
    finally:
        if run.cancel():
            coro.close()
        elif leave is not None and not run.done():
            leave(run)


_DETACHED, _DETACHED_LOCK = {}, threading.Lock()


def review_task_context(ctx):
    """The attempt's own addresses, usable after its tool returns and its model wait closes."""
    from ouroboros.model_wait import current_model_wait
    from ouroboros.review_custody import _ACTIVE_LOCK
    from ouroboros.tools.tool_context import review_task
    from ouroboros.usage_admission import review_credit_cost_authority

    task = review_task(ctx)
    # Standalone review callers also own retries, even when they have no ToolContext.
    if not hasattr(task, "_task_reviews"):
        with _ACTIVE_LOCK:
            for name in ("_review_settled_attempts", "_review_pending_invocations"):
                table = getattr(ctx, name, None)
                if not isinstance(table, dict):
                    table = {}
                    setattr(ctx, name, table)
                setattr(task, name, table)
    task._review_author = getattr(ctx, "_review_author", None)
    parent = current_model_wait()
    task.model_wait_context = parent
    if task._review_author is None and parent is not None:
        owner = getattr(parent, "tool_context", None) or ctx
        metadata = getattr(owner, "task_metadata", None)
        task._review_author = (dict(metadata) if isinstance(metadata, dict) else None,
                               review_credit_cost_authority(owner, parent.task_id))
    return task


def review_call(ctx):
    """Start a wave before the first thread. Only this purchase's reservation and
    rejoin inputs travel beside the task. Its mutable outputs start empty.
    """
    if ctx is None:
        return None
    call = review_task_context(ctx)
    for name in ("_review_paid_stamp", "_review_pending_invocation_checkpoint", "_review_reserved_operations",
                 "_current_review_tool_name", "_current_review_contract_fingerprint", "_current_review_retry_key",
                 "_current_review_record_id", "_current_review_attempt_number",
                 "_review_reconcile_only", "_pending_review_attempt", "_review_frozen_rows", "_review_read_only",
                 "_review_continuation_seats", "_review_continuation_sends", "_review_receptive_continuation",
                 "_review_continuation_first_send_only", "_review_live_join_only"):
        if hasattr(ctx, name):
            setattr(call, name, getattr(ctx, name))
    from ouroboros.review_dispatch import ReviewPaidStamp
    stamp = getattr(call, "_review_paid_stamp", None)
    if isinstance(stamp, ReviewPaidStamp):
        stamp.reserve = None  # only synchronous preparation may reserve or withdraw the roster
    call._review_detached_operations = []
    call._last_review_slot_executions = {}
    call._review_custody_lost = False
    return call


def _receipt_identity(row):
    ref = row.get("response_ref") or {}
    return row.get("operation_id"), ref.get("call_id"), ref.get("manifest_ref")


def observe_review_execution(call, surface, slot, actor, record_id):
    """Bind a pending actor's execution before the panel compacts away its usage.

    A finished run can owe a read. A timeout can name that same run without
    seeing its receipt. Use the ledger collector's dispatch evidence on the
    returned actor, including when the worker published on another call.
    """
    from ouroboros.reviewer_slot_config import _LAST_EXECUTION_LOCK, collected_slot_execution

    if call is None or not actor.operation_id:
        return
    sid = slot.slot_id
    requested = {**vars(slot), "route": getattr(slot.route, "value", slot.route), "profile": slot.session_profile}
    observed = collected_slot_execution({"seat_id": sid, "requested": requested}, vars(actor),
                                        surface=surface, record_id=record_id).get(sid)
    if observed:
        with _LAST_EXECUTION_LOCK:
            rows = getattr(call, "_last_review_slot_executions", None) or {}
            # Preserve our own publication's timestamp for the later Settings binding.
            receipt = {**rows.get(sid, observed), "_returned_for": _receipt_identity(vars(actor))}
            call._last_review_slot_executions = {**rows, sid: receipt}


def returned_execution(call, actor):
    """A late publication alone cannot supply a drain that left before it."""
    from ouroboros.review_ledger import seat_open

    receipt = call._last_review_slot_executions.get(actor.get("slot_id"))
    if receipt and "_returned_for" in receipt:
        return receipt if receipt["_returned_for"] == _receipt_identity(actor) else None
    # Cold recovery can publish a terminal loss without calling the live drain observer.
    if not seat_open(actor) and (not actor.get("late_result_pending") or actor.get("operation_state") == "custody_lost"):
        return receipt
    return None


def return_review_call(ctx, call, actors):
    """Hand back only what the caller observed, once. A late seat still publishes
    to Settings and its own durable operation, never to the next gate on this ctx.
    """
    if ctx is None:
        return
    ctx._last_review_slot_executions = {
        actor["slot_id"]: {key: value for key, value in receipt.items() if key != "_returned_for"}
        for actor in actors if (receipt := returned_execution(call, actor))}
    ctx._review_custody_lost = call._review_custody_lost or bool(
        getattr(ctx, "_review_reconcile_only", False) and getattr(ctx, "_review_custody_lost", False))
    ctx._review_detached_operations = list(call._review_detached_operations)


def detach_review_call(call, task_id, checkout, run):
    """Keep the checkout until the interrupted run registers its readers or ends."""
    if not checkout:
        return
    reserved = getattr(call, "_review_reserved_operations", None) or {}
    names = sorted(str(op) for ops in reserved.values() if isinstance(ops, dict) for op in ops.values())
    key = object()
    with _DETACHED_LOCK:
        _DETACHED[key] = (task_id, checkout, names or ["detached_review_run"])

    def ended(_run):
        with _DETACHED_LOCK:
            _DETACHED.pop(key, None)
    run.add_done_callback(ended)


def producers_reading(task_id, checkout):
    """The exact checkout's registered seats, and its left callers' started runs, that may still read it."""
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK

    if not checkout:
        return {}
    # A left run registers its seats before it ends and unregisters itself: read it first, so a
    # run gone from here shows its still-active seats below.
    with _DETACHED_LOCK:
        seats = {name for owner, root, names in _DETACHED.values() if (owner, root) == (task_id, checkout)
                 for name in names}
    with _ACTIVE_LOCK:
        seats.update(entry.operation_id for entry in _ACTIVE.values()
                     if not entry.returned.is_set() and not entry.event.is_set() and entry.assignment
                     and (entry.assignment[0].task_id, entry.assignment[0].session_root) == (task_id, checkout))
    return {"producers_reading": sorted(seats)} if seats else {}
