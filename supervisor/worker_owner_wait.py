"""An owner wait or warm sleep keeps its process; its return continues there (the one return rule).

RUNNING and WORKERS keep the task's physical ownership while it waits: the park marks
the slot (``active_capacity`` False) and the waiting row does not act, so the owner's
cap and the child limit do not count it (``pool_admission.waits_on_its_process``). A
wake that asks to resume is granted on the same worker without a capacity condition
(pool-capacity D8): nothing is held idle, silenced or retired for it, and the overshoot
over the owner's cap shows in the pool's counts. The authority checks stay. The
ordinary supervisor assignment tick performs this; there is no second scheduler,
queue, or durable wait store.

Q spans memory only here: a park and a grant are decided under Q, written to the
task result outside it (``set_owner_wait``: the store is the restore authority
every reader takes the wait from, ``restart_retention``, ``queue_snapshot``,
``working_checkpoint.live_park``), then applied to memory under Q again after
revalidating the stack, and MARKED on the queue (``persist_queue_snapshot``),
never published under Q: the tick publishes the row. A crash between the store
commit and that publication restores from the store (kill-after-each-step:
``tests/test_queue_publication_revision.py``).

``grant_warm_returns`` persists on the admission lane under its claim, rolling
back if the stack changed before put; a busy store leaves that to the tick's retry.
Contention retries the same row under Stop/deadline/ceiling; pre-ACK sleep and the
native-restart interval fold once. Resume keeps the attempt and never replays it.
"""

from __future__ import annotations

import functools
import logging
import math
import time
import uuid
from typing import Any, Callable, Iterable

from ouroboros.owner_wait_store import (
    OwnerWaitSuperseded, after_grant, announce_wait_ended, correct_wake_reason, current_wait,
    defer_wait_write, retry_wait_writes, rollback_owed, set_owner_wait,
)
from ouroboros.store import acquisition_budget, StoreBusy
from supervisor.queue import _queue_lock
from supervisor.worker_pool_lifecycle import (
    _serialized_worker_lifecycle, is_worker_slot, project_fenced, retire_or_replace_worker, retire_quiescent_worker,
)

log = logging.getLogger(__name__)
_PENDING_PARK = "owner_wait_park_pending"


def _pool():
    from supervisor import workers
    return workers


def has_owner_wait_checkpoint(meta: dict, task_attempt: int) -> bool:
    """Whether this attempt saved work that an automatic retry would replay."""
    task = meta.get("task")
    wait = ((meta.get(_PENDING_PARK) or {}).get("event") or {}).get("checkpoint") or meta.get("owner_wait") or (
        task.get("_owner_wait_resume") if isinstance(task, dict) else None)
    return (isinstance(wait, dict) and wait.get("task_attempt") == task_attempt
            and bool(wait.get("source_ref")))


def waiting_on_owner(meta: dict, task_attempt: int) -> bool:
    """A current park request spares idle time before ACK too; refusal retains only custody."""
    pending = meta.get(_PENDING_PARK) or {}
    wait = (pending.get("event") or {}).get("checkpoint") if pending else meta.get("owner_wait")
    return (not pending.get("refused") and isinstance(wait, dict)
            and wait.get("task_attempt") == task_attempt
            and (bool(wait.get("source_ref")) if pending else wait.get("state") == "waiting"))


def child_resume_dispatch_matches(meta: dict, phase: str) -> bool:
    """The grantless app-stop door needs the issuing dispatch, not an active warm park.

    The warm-return producer keeps its ``resumed`` receipt on the running row.
    """
    wait = meta.get("owner_wait")
    return bool(phase and phase == meta.get("phase_generation")
                and (not wait or isinstance(wait, dict) and wait.get("state") == "resumed")
                and not waiting_on_owner(meta, meta.get("attempt", 1)))


def _park_clock(meta: dict, wait: dict, pending: dict) -> tuple[bool, Any, Any]:
    """Validate this worker's closed total and actual open interval; missing is not zero."""
    cold = (meta["task"].get("_budget_pause_resume") or {}).get("sleep_exclusion_since")
    sleeping = isinstance(wait.get("sleep"), dict) or wait.get("reason") == "owner_pause"
    paused, started = wait.get("budget_paused_sec"), wait.get("sleep_started_at") if sleeping else None
    if sleeping and started is None and wait.get("reason") == "owner_pause":
        from ouroboros.deadline_utils import parse_deadline_ts

        recorded = parse_deadline_ts((wait.get("owner_pause") or {}).get("parked_at"))
        started = recorded.timestamp() if recorded else None
    def number(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
    if (paused is not None or cold or sleeping or pending.get("clock_error")) and (
            not number(paused) or paused < float(meta.get("budget_paused_sec") or 0)):
        return False, None, None
    if (sleeping and (not number(started) or started <= 0)
            or cold and not pending.get("clock_projected") and meta.get("sleep_parked_at") != cold):
        return False, None, None
    return True, paused, started


def _command(worker: Any, task_id: str, wait: dict, phase: str, **extra: Any) -> None:
    worker.in_q.put({"type": "owner_wait", "task_id": task_id,
                     "task_attempt": wait["task_attempt"], "wait_id": wait["wait_id"],
                     "phase": phase, **extra})


def retry_pending_owner_waits(ctx: Any) -> None:
    """One nonblocking pass, including grants whose original stacks are no longer in RUNNING."""
    retry_wait_writes()
    with _queue_lock:
        pending = [(task_id, meta, meta[_PENDING_PARK]) for task_id, meta in ctx.RUNNING.items()
                   if meta.get(_PENDING_PARK) and not meta[_PENDING_PARK].get("refused")]
    for task_id, meta, request in pending:
        with _queue_lock:
            if ctx.RUNNING.get(task_id) is not meta or meta.get(_PENDING_PARK) is not request:
                continue
        handle_owner_wait(request["event"], ctx)


def _park_request_held(ctx: Any, task_id: str, meta: dict, worker: Any, attempt: int, pending: Any) -> bool:
    """Under Q: the park request the handler left Q with is still the one this stack owes."""
    return (ctx.RUNNING.get(task_id) is meta and ctx.WORKERS.get(worker.wid) is worker
            and meta.get(_PENDING_PARK) is pending and meta.get("worker_id") == worker.wid
            and meta.get("attempt") == attempt and worker.busy_task_id == task_id
            and not getattr(worker, "reaping", False))


def handle_owner_wait(event: dict, ctx: Any) -> None:
    """Acknowledge only the current physical attempt's durable park or wake.

    The park is decided under Q, written to the store outside it and applied under Q again
    (``_park_request_held`` revalidates the stack); the queue is marked, never published here.
    """
    from supervisor import queue
    from ouroboros.owner_quiz import matches_quiz_grant, quiz_grant
    from ouroboros.swarm_wait_facts import defer_sleep_wake

    task_id, wait_id = str(event.get("task_id") or ""), str(event.get("wait_id") or "")
    try:
        attempt, wid, pid = (int(event[key]) for key in ("task_attempt", "worker_id", "pid"))
    except (KeyError, TypeError, ValueError):
        return
    with _queue_lock:
        meta = ctx.RUNNING.get(task_id)
        worker = ctx.WORKERS.get(wid)
        if (not wait_id or type(event["task_attempt"]) is not int or not isinstance(meta, dict) or worker is None
                or meta.get("worker_id") != wid or meta.get("attempt") != attempt
                or worker.busy_task_id != task_id
                or (worker.proc.pid != pid and is_worker_slot(worker))  # an inline carrier has no pid of its own
                or getattr(worker, "reaping", False)):
            return
        current = meta.get("owner_wait") or {}
        # The worker may already be parking again. Its receipt for the previous
        # grant orders this task's answers and parks ahead of the deferred write.
        phase = event.get("phase")
        receipt = event if phase == "accepted" else event.get("received") if phase == "park" else None
        if current.get("task_attempt") == attempt and matches_quiz_grant(current, receipt):
            # Consume the token once in the queue mirror. The store keeps it to
            # pair this grant with the card even if the server ends meanwhile.
            meta["owner_wait"] = {key: value for key, value in current.items() if key != "resume_grant_id"}
            announce_wait_ended(ctx.DRIVE_ROOT, task_id, current["quiz_id"], int(meta["task"].get("chat_id") or 0),
                                ended_at=current["wait_ended_at"], receipt=quiz_grant(current, current["resume_grant_id"]),
                                quiz_ids=current.get("quiz_ids"))
        if phase == "refresh":
            if current.get("wait_id") != wait_id or current.get("state") != "resumed":
                return
            if (sleep_id := event.get("sleep_id")) and sleep_id == (current.get("sleep") or {}).get("sleep_id"):
                if event.get("woke_at") and event.get("woke_by"):
                    defer_sleep_wake(ctx.DRIVE_ROOT, task_id, sleep_id, event["woke_at"], event["woke_by"],
                                     recorded=event.get("recorded", False))
                return
            previous = str(event.get("previous") or "")
            reason = str(event.get("resume_reason") or "")
            if reason and reason != previous and current.get("resume_reason", "") == previous:
                meta["owner_wait"] = {**current, "resume_reason": reason}
                if not event.get("recorded"):
                    defer_wait_write(("reason", ctx.DRIVE_ROOT, task_id, wait_id), functools.partial(
                        correct_wake_reason, ctx.DRIVE_ROOT, task_id, wait_id, attempt, previous, reason))
            return
        if phase == "resume":
            if current.get("wait_id") == wait_id and current.get("state") == "waiting":
                meta["owner_wait_resume_requested"] = True
                reason = str(event.get("resume_reason") or "")
                if reason:
                    # Carried into the row the grant writes, so the projection
                    # can say a bound ended the wait. The notice itself is the
                    # worker's; this is the readable record beside it.
                    meta["owner_wait"] = {**current, "resume_reason": reason}
            return
        if phase != "park":
            return
        if current.get("wait_id") == wait_id and current.get("state") != "waiting":
            return
        wait = event.get("checkpoint")
        if (not isinstance(wait, dict) or wait.get("wait_id") != wait_id
                or wait.get("task_attempt") != attempt or not wait.get("source_ref")):
            return
        if current.get("wait_id") == wait_id and not getattr(worker, "active_capacity", True):
            _command(worker, task_id, current, "parked")
            return
        pending = meta.get(_PENDING_PARK)
        if pending and pending["event"].get("wait_id") != wait_id:
            return  # One physical stack can owe only its current park acknowledgement.
        if pending and pending.get("refused"):
            return  # The rejected checkpoint prevents replay; it is not another park attempt.
        if pending is None:
            pending = meta[_PENDING_PARK] = {"event": {**event, "checkpoint": dict(wait)}}
        wait = {**wait, "started_at": meta["started_at"], "state": "waiting"}
        resume = meta["task"].get("_budget_pause_resume") or {}
        cold_interval = resume.get("sleep_exclusion_since")
        valid_clock, paused, parked_at = _park_clock(meta, wait, pending)
        if not valid_clock:
            if not pending.get("clock_error"):
                log.warning("Owner wait clock unavailable or contradictory for %s; park retained", task_id)
                pending["clock_error"] = True
            return
        if paused is not None:
            # Current worker/source facts govern its LIVE clock even before the
            # park commits. Neither this projection nor its pending request lends capacity.
            meta["budget_paused_sec"] = float(paused)
            if parked_at is not None:
                meta["sleep_parked_at"] = parked_at
            elif cold_interval:
                meta.pop("sleep_parked_at", None)
            pending["clock_projected"] = True
        expected_wait_id, expected_state = current.get("wait_id"), current.get("state")
        root_id = str(meta["task"].get("root_task_id") or task_id)
    try:
        # Outside Q: the durable park. A contended write rolls back before the next tick. Never hold
        # Q or the event loop waiting for SQLite; the physical request stays owned (``_PENDING_PARK``).
        with acquisition_budget(0):
            written = None
            if pending.get("unconfirmed"):
                from ouroboros.owner_wait_restart import same_native_wait

                observed = current_wait(ctx.DRIVE_ROOT, task_id, attempt, wait)
                if same_native_wait(wait, observed) and observed.get("state") == "waiting":
                    written = observed
            if not written:
                # Recheck any RUNNING expectation in the write. A spent wait may have no mirror.
                written = set_owner_wait(ctx.DRIVE_ROOT, task_id, wait,
                                         expected_wait_id=expected_wait_id, expected_state=expected_state,
                                         expected_attempt=attempt)
    except Exception as exc:
        if isinstance(exc, StoreBusy) and exc.reason == "contention":
            if getattr(exc, "rollback_confirmed", None) is False:
                with _queue_lock:
                    pending["unconfirmed"] = True
            return
        with _queue_lock:
            if not _park_request_held(ctx, task_id, meta, worker, attempt, pending):
                return
            pending["refused"] = str(exc) or type(exc).__name__
            worker.active_capacity = True
            meta.pop("owner_wait", None)
            # The worker is still in this wait until it receives the refusal.
            # Keep its known clock/checkpoint facts, without a parked ACK or retry.
            _command(worker, task_id, wait, "refused", reason=str(exc))
        return
    with _queue_lock:
        if not _park_request_held(ctx, task_id, meta, worker, attempt, pending):
            # The park stands in the store (saved work a recovery reads); the stack it was for moved on.
            log.info("Owner wait park of %s written but its stack changed meanwhile; no acknowledgement", task_id)
            return
        if cold_interval:
            from supervisor.events_budget import finish_resume_clock

            # The committed park retires only the old clock marker. Explicit
            # Resume selection and the truthful new open interval stay intact.
            finish_resume_clock(meta, float(paused))
            if parked_at is not None:
                meta["sleep_parked_at"] = parked_at
        meta["owner_wait"] = written
        # A spent exact-budget carrier still on this row is retired by the
        # revocation seam's ``_owner_wait_resume`` branch when the restart
        # reads the durable grant as consumed (#1196, F3); it decides nothing
        # while the task stays RUNNING here.
        worker.active_capacity = False
        # A mark, not a barrier: the store's ``waiting`` row is the park's restore authority; the
        # tick publishes the row (a crash before it restores from the store all the same).
        queue.persist_queue_snapshot(reason="owner_wait_parked")
        if written.get("reason") == "owner_pause":  # it may be the tree's last member; no census follows a warm park
            from supervisor.owner_pause_control import mark_tree_changed

            mark_tree_changed(root_id)
        meta.pop(_PENDING_PARK, None)
        _command(worker, task_id, written, "parked")


def park_owed() -> bool:
    """Whether the store has yet to hold a helper's last word on its wait. Its park is being written, or a busy store
    sent it back to the tick's retry; or a Resume wrote its grant and has neither handed it over nor taken it back.
    Memory only. A park that was refused, or has no clock to be saved by, keeps no update waiting, nor does a Resume
    queued on the paused lane, for the first time or again: it will write nothing.

    An update ends no worker before this answers False. A writer of a wait that outlives its claim or its RUNNING
    row has to be counted here as well. A Resume's try is in ``_RESUMES_BEGUN`` until it is over; by then the rollback
    it could not write is kept in the store's own memory (``rollback_owed``), so no moment lies between the two."""
    pool = _pool()
    with _queue_lock:
        return bool(_RESUMES_BEGUN) or rollback_owed() or any(
            pending and not (pending.get("refused") or pending.get("clock_error"))
            and (worker := pool.WORKERS.get(meta.get("worker_id"))) is not None
            and _park_request_held(pool, task_id, meta, worker, meta.get("attempt"), pending)
            for task_id, meta in pool.RUNNING.items() for pending in (meta.get(_PENDING_PARK),))


def after_park_writes(stop: Callable[[], list[str] | None]) -> list[str]:
    """Ask an update's stop again once no park is owed: until then it answers None and has touched nothing.

    The wait holds no lock, so the write, the tick's retry after a busy store, the acknowledgement and a Resume that
    began go on beside it. It ends with the writer drain's bound or an accepted Panic, and the update is refused while
    every helper is still at work: ended now, one would go on from an older step and do again what it did before its
    wait.
    """
    from ouroboros.config import REPO_WRITER_DRAIN_SEC
    from ouroboros.server_control import panic_termination_requested

    until = time.monotonic() + REPO_WRITER_DRAIN_SEC

    def over() -> bool:
        return panic_termination_requested() or time.monotonic() >= until

    while (left := stop()) is None:
        while park_owed() and not over():
            time.sleep(0.02)
        if over():
            return ["owner_wait_handoff: a helper's wait was still being saved"]
    return left


def hand_off_late_waits(root: Any, preserved: Iterable[str] | None, return_id: str) -> set[str]:
    """The ids an update's stop preserves, once the waits saved behind its early selection of returns are settled.

    Every worker has ended and no row is settled yet, so the store holds each helper's last word, acknowledged or
    not. That wait takes the place of an older one or a working step this door named, and the attempt stays. It is
    handed off once the receipt holds its name (``waits_of_door`` adds those bound to a quiz). A busy store, an
    unverified name, an owner Pause or Panic leaves a sleep or Pause parked for Resume. A question or review stays
    in the store, where a return from an earlier working step cannot silently end it. Nothing here
    may fail the settlement that follows, or keep the pool's lock for a busy store or beside a Panic.
    Each wait goes to the queue marked: if this process lives on, no boot looks at it (``settle_update_waits``).
    """
    kept = set(preserved or ())
    if not return_id:
        return kept
    from ouroboros.owner_wait import prepare_owner_wait_handoffs
    from ouroboros.server_control import panic_termination_requested
    from supervisor.restart_returns import await_updates, record_named_returns
    from supervisor.update_quiz_turn import requires_quiz_reader

    waits, named = set(), set()
    with _queue_lock:
        late = {task_id: meta for task_id, meta in _pool().RUNNING.items()
                if waiting_on_owner(meta, meta.get("attempt", 1)) and not _handed_off(meta, return_id)}
    try:
        if late and not panic_termination_requested():
            with acquisition_budget(0):
                waits = prepare_owner_wait_handoffs(root, late, return_id, direct=())
                quiz_ids = {task_id for task_id in waits if requires_quiz_reader(late[task_id]["task"])}
                if waits and record_named_returns(
                        root, return_id, extension_only=True, quiz_ids=quiz_ids, task_ids=waits):
                    named = waits
    except Exception:
        log.warning("Waits saved while an update stopped work were not named for its return", exc_info=True)
    if waits and not named and not panic_termination_requested():
        # A failed extension may have had nothing to add. Only a freshly verified question or review can
        # use its existing name here. A sleep still needs the explicit handoff beside its live sessions.
        try:
            from ouroboros import delegate_restart_records as records
            from ouroboros.delegate_recovery import _preparing_here

            look = records.RestartLook(root)
            door = look.decision()
            if (door.get("transaction_id") == return_id and records.UPDATE_CONFIRMED in door
                    and _preparing_here(door) and not records.receiver_revoked()):
                existing = waits & look.names(door, "task_ids") & look.names(door, "return_ids")
                named = {tid for tid in existing if _handed_off(late[tid], return_id)
                         and not requires_quiz_reader(late[tid]["task"])
                         and late[tid]["task"]["_owner_wait_resume"]["reason"] in {"owner", "review"}}
        except Exception:
            log.warning("The update's earlier selection could not be verified", exc_info=True)
    kept = kept - late.keys() | named
    with _queue_lock:
        for task_id in late.keys() - named:
            late[task_id]["task"].pop("_owner_wait_resume", None)
        for task_id in kept:
            task = (_pool().RUNNING.get(task_id) or {}).get("task")
            wait = task.get("_owner_wait_resume") if isinstance(task, dict) else None
            if isinstance(wait, dict) and wait.get("restart_transaction_id") == return_id:
                task["_owner_wait_resume"] = {**wait, "awaits_update": return_id}
                await_updates([task])
    return kept


def _handed_off(meta: dict, return_id: str) -> bool:
    """This door already carries the row's current wait, so an ordinary stop reads nothing twice."""
    pending = meta.get(_PENDING_PARK)
    current = pending["event"]["checkpoint"] if pending else meta["owner_wait"]
    carried = meta["task"].get("_owner_wait_resume") or {}
    return (carried.get("wait_id"), carried.get("restart_transaction_id")) == (current.get("wait_id"), return_id)


def _returns_closed() -> bool:
    """Only readiness exhaustion spares conversation slots. A named restart or Panic owns both lanes."""
    from ouroboros.server_control import panic_termination_requested
    from supervisor import queue

    pool = _pool()
    return (pool._WORKER_POOL_DISABLED_REASON not in ("", "worker_readiness_exhausted")
            or bool(queue.RETURNS_NAMED) or panic_termination_requested())


def _resume_memory_allowed(task_id: str, meta: dict, worker: Any) -> bool:
    """Under Q, memory only: the same physical attempt, on a live worker, still allowed to write."""
    return (_pool().RUNNING.get(task_id) is meta and not worker.reaping
            and not _returns_closed() and not project_fenced(worker)
            and worker.busy_task_id == task_id and worker.proc.is_alive()
            and _pool().repo_writer_task_allowed(meta["task"]))


def _resume_authority_allowed(task_id: str, meta: dict) -> bool:
    """Outside Q: the durable authorities (cancellation intent, the owner Pause fence); unreadable refuses."""
    from ouroboros.cancel_intents import active_intents

    try:
        intent = active_intents(_pool().DRIVE_ROOT, strict=True).get(task_id) or {}
    except Exception:
        log.warning("Owner wait cannot read cancellation authority for %s", task_id, exc_info=True)
        return False
    if intent and intent.get("stop_policy") != "finalize_then_cancel":
        return False
    return _owner_pause_wake_still_authorized(task_id, meta)


def _owner_pause_wake_still_authorized(task_id: str, meta: dict) -> bool:
    """A warm owner-Pause park woken by the Resume needs that Resume still standing
    at the grant: a newer Pause of the root keeps the stack parked. A control
    wake (Stop, Panic, a deadline) ends the park whatever the fence says."""
    wait = meta.get("owner_wait") or {}
    if wait.get("reason") != "owner_pause" or wait.get("resume_reason") != "control:owner_resume":
        return True
    from types import SimpleNamespace
    from ouroboros.owner_pause import member_fence

    task = meta.get("task") or {}
    try:
        return not member_fence(SimpleNamespace(
            task_id=task_id, root_task_id=str(task.get("root_task_id") or task_id),
            budget_drive_root=task.get("budget_drive_root") or _pool().DRIVE_ROOT))
    except Exception:
        log.warning("Owner pause authority unreadable for %s; its warm park stays parked", task_id, exc_info=True)
        return False


# Memory only, on the RUNNING meta: a warm Resume whose durable grant runs on the admission lane.
_RESUME_CLAIM = "_resume_claim"
_RESUMES_BEGUN: set[str] = set()  # the claims whose try is under way: its grant may be in the store (``park_owed``)


def _grant_resume(task_id: str, meta: dict, worker: Any) -> bool:
    """Reserve the warm Resume under Q and persist it on the admission lane.

    Under Q only memory decides (the attempt, the worker) and the claim is taken; the lane reads
    the durable authorities, writes the wait ``resumed`` (a CAS on its id), re-takes Q, revalidates
    memory only, marks the queue and hands the worker its grant (``_resume_attempt``). A refusal or
    failure after the write rewrites ``waiting`` outside Q and restores the clock facts. True only on
    the historical inline path (no generation) once granted; on the lane this returns False and the
    claim keeps the next tick from granting twice until the grant lands or lapses.
    """
    from supervisor import workspace_preparation

    with _queue_lock:
        if meta.get(_RESUME_CLAIM) or not _resume_memory_allowed(task_id, meta, worker):
            return False
        generation = workspace_preparation.current_generation()
        token = uuid.uuid4().hex
        meta[_RESUME_CLAIM] = token
    if generation is None:
        try:
            with acquisition_budget(0):
                return _resume_attempt(task_id, meta, worker, token)
        finally:
            _release_resume(task_id, meta, token)
    if generation.launches_closed() or not generation.submit(
            functools.partial(_resume_job, task_id, meta, worker, token, generation),
            workspace_preparation.ADMISSION_LANE):
        _release_resume(task_id, meta, token)
    return False


def _resume_job(task_id: str, meta: dict, worker: Any, token: str, generation: Any) -> None:
    """One acquisition slice. Yield to other admissions while keeping the same claim."""
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from supervisor import workspace_preparation

    queued = False
    try:
        with acquisition_budget(ACQUISITION_SLICE_SEC):
            _resume_attempt(task_id, meta, worker, token, generation)
    except StoreBusy as exc:
        if not workspace_preparation.store_contention(exc):
            raise
        if not generation.launches_closed():
            with _queue_lock:
                _RESUMES_BEGUN.discard(token)  # this try is over; the claim waits in the lane for the next
            queued = generation.submit(functools.partial(_resume_job, task_id, meta, worker, token, generation),
                                       workspace_preparation.ADMISSION_LANE)
    except Exception:
        log.warning("Owner wait resume remains pending for %s", task_id, exc_info=True)
    finally:
        if not queued:
            _release_resume(task_id, meta, token)


def _release_resume(task_id: str, meta: dict, token: str) -> None:
    with _queue_lock:
        _RESUMES_BEGUN.discard(token)
        if meta.get(_RESUME_CLAIM) == token:
            meta.pop(_RESUME_CLAIM, None)


def _resume_claim_held(task_id: str, meta: dict, worker: Any, token: str) -> bool:
    return (meta.get(_RESUME_CLAIM) == token and _resume_memory_allowed(task_id, meta, worker)
            and _pool().WORKERS.get(worker.wid) is worker)


def _resume_attempt(task_id: str, meta: dict, worker: Any, token: str, generation: Any = None) -> bool:
    """One grant attempt: authorities and the durable ``resumed`` wait outside Q, then the put under Q.

    On the lane a closed generation refuses before the durable write; a grant written while it was
    open finishes its put on the same worker, whatever the pool holds (the one return rule). Where the
    put is refused, ``waiting`` goes back in one try, and a busy store leaves it to the tick's retry
    (``after_grant``). An update waits for it (``park_owed``): a stack still parked under a wait the
    store calls ``resumed`` would lose it to an older step. The second hold is memory only: the queue
    is marked (the store's ``resumed`` row is the grant's restore authority), never published here.
    """
    from supervisor import queue
    from supervisor.events_worker_reports import note_progress

    with _queue_lock:
        if not _resume_claim_held(task_id, meta, worker, token):
            return False
        _RESUMES_BEGUN.add(token)  # under the hold an update's stop asks in: it sees this one, or this one refuses
        wait = meta["owner_wait"]
        if wait.get("state") != "waiting" or wait.get("task_attempt") != meta.get("attempt"):
            return False
        cold_handoff = meta["task"].get("_owner_wait_resume")
        parked_at = meta.get("sleep_parked_at")
        prior_paused = float(meta.get("budget_paused_sec") or 0.0)
    if not _resume_authority_allowed(task_id, meta):
        return False
    if generation is not None and generation.launches_closed():
        return False  # a stopping generation writes no grant: the park stands as it is
    paused = prior_paused + (max(0.0, _pool().time.time() - float(parked_at))
                             if isinstance(parked_at, (int, float)) else 0.0)
    root, wait_id, attempt = _pool().DRIVE_ROOT, wait["wait_id"], wait["task_attempt"]
    reason = str(wait.get("resume_reason") or "")
    prior = {}

    def grant(current):
        if current.get("source_ref") != wait.get("source_ref"):
            raise OwnerWaitSuperseded("the parked source changed")
        # Keep settlement facts that reached the durable wait after its RUNNING copy.
        prior.update({k: current[k] for k in ("budget_paused_sec", "resume_reason") if k in current})
        return {**current, "state": "resumed", "resume_grant_id": token, "budget_paused_sec": paused,
                **({"resume_reason": reason} if reason else {})}

    def restore(current):
        if current.get("resume_grant_id") != token:
            raise OwnerWaitSuperseded("a newer grant owns this wait")
        for key in ("resume_grant_id", "budget_paused_sec", "resume_reason", "wait_ended_at"):
            current.pop(key, None)
        return {**current, **prior, "state": "waiting"}

    def compensate():
        set_owner_wait(root, task_id, restore, expected_wait_id=wait_id, expected_state="resumed",
                       expected_attempt=attempt)
        queue.persist_queue_snapshot(reason="owner_wait_grant_failed")

    granted = may_have_written = False
    try:
        try:
            resumed = set_owner_wait(root, task_id, grant, expected_wait_id=wait_id, expected_state="waiting",
                                     expected_attempt=attempt)
            may_have_written = True
        except StoreBusy as exc:
            if exc.reason != "contention" or getattr(exc, "rollback_confirmed", None) is not False:
                raise
            # No command has left. Only this claim's own commit can be delivered.
            may_have_written = True
            resumed = current_wait(root, task_id, attempt)
            if (resumed.get("resume_grant_id") != token or resumed.get("state") != "resumed"
                    or resumed.get("wait_id") != wait_id or resumed.get("source_ref") != wait.get("source_ref")):
                may_have_written = False
                return False
        if not _resume_authority_allowed(task_id, meta):
            return False
        with _queue_lock:
            live = meta.get("owner_wait") or {}
            if (not _resume_claim_held(task_id, meta, worker, token) or meta.get("attempt") != attempt
                    or live.get("wait_id") != wait_id or live.get("state") != "waiting"
                    or live.get("resume_reason", "") != reason):
                log.info("Owner wait resume of %s refused after its durable grant: the stack or its worker "
                         "changed; the park stands", task_id)
                return False
            worker.active_capacity = True
            meta["owner_wait"] = resumed
            meta["task"].pop("_owner_wait_resume", None)
            meta["budget_paused_sec"] = paused
            meta.pop("sleep_parked_at", None)
            try:
                queue.persist_queue_snapshot(reason="owner_wait_resumed")  # a mark: the tick publishes the row
                question = resumed.get("wait_ended_at") or (reason == "control:owner_pause" and resumed.get("quiz_id"))
                _command(worker, task_id, resumed, "resume_granted", **({"resume_reason": reason} if reason else {}),
                         **({"resume_grant_id": token} if question else {}))
            except Exception:
                worker.active_capacity = False
                if cold_handoff is not None:
                    meta["task"]["_owner_wait_resume"] = cold_handoff
                meta["owner_wait"] = live
                meta["budget_paused_sec"] = prior_paused
                if parked_at is not None:
                    meta["sleep_parked_at"] = parked_at
                raise
            granted = True
            meta.pop("owner_wait_resume_requested", None)
            # Date the handoff. Only the worker can confirm that it took the command.
            clock = _pool().time.time
            note_progress({"ts": clock()}, meta, clock=clock)
    except OwnerWaitSuperseded:
        return False
    except StoreBusy as exc:
        if not may_have_written or exc.reason != "contention":
            raise
        # The readback, not the original grant, was busy. Retire this claim:
        # its delayed compensation must never match a later grant.
        return False
    finally:
        if may_have_written and not granted:
            after_grant(("rollback", root, task_id, token), compensate)
    return True


@_serialized_worker_lifecycle
def grant_warm_returns() -> None:
    """Every authorized warm return continues on its own process (pool-capacity D8: the one return rule).

    A parked stack whose wake asked to resume is granted on its worker with no capacity condition:
    no idle process is held, silenced or retired for it, and the owner's cap does not stop it. The
    authorities stay: memory under Q (the same attempt on a live worker still allowed to write), the
    durable cancellation intent and owner Pause fence read off Q without waiting (a busy read grants
    nothing this tick), and ``_RESUME_CLAIM`` against a double return. A sleeper's process left
    without its task by a stop is retired through the quiescence probe, or forgotten when dead.
    """
    pool = _pool()
    with _queue_lock:
        if all(getattr(w, "active_capacity", True) for w in pool.WORKERS.values()) or _returns_closed():
            return
        left = [w for w in pool.WORKERS.values()
                if not getattr(w, "active_capacity", True) and w.busy_task_id is None and not project_fenced(w)]
    for worker in left:
        if not worker.proc.is_alive():
            try:
                retire_or_replace_worker(worker.wid, worker)
            except Exception:
                log.warning("Dead parked worker %s stays for the next tick", worker.wid, exc_info=True)
        else:
            retire_quiescent_worker(worker)
    with _queue_lock:
        waiting = [(tid, meta) for tid, meta in pool.RUNNING.items()
                   if meta.get("owner_wait_resume_requested") and not meta.get(_RESUME_CLAIM)]
    for task_id, meta in waiting:
        with _queue_lock:
            worker = pool.WORKERS.get(meta.get("worker_id"))
            if (worker is None or getattr(worker, "active_capacity", True)
                    or not _resume_memory_allowed(task_id, meta, worker)):
                continue
        try:
            _grant_resume(task_id, meta, worker)
        except Exception:
            log.warning("Owner wait resume remains pending for %s", task_id, exc_info=True)
