"""Generation startup and upkeep: custody, delegated runs, cancel intents, owed deliveries, orphaned results,
held Continues, owed checkpoint reads, post-task synthesis and subscription census. History-sized work runs
off-loop; delegated-snapshot GC fails closed on an unreadable log."""

from __future__ import annotations

import json
import logging
import os
import pathlib
import stat
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

from ouroboros.server_process import DATA_DIR, _exit_signalled, _restart_requested, _supervisor_stop, log
from ouroboros import custody_owed, display_projections, host_notice, owned_shutdown, server_control
from ouroboros.config import BODY_MAINTENANCE_INTERVAL_SEC
from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage as _reconcile_abandoned_usage
from ouroboros.utils import utc_now_iso
from supervisor import schedule_watch


def _installed_skill_names():
    """Disk-derived skill owners for companion reaping; unknown means KEEP.
    Reload timing and failed discovery must never mass-reap live companions."""
    try:
        from ouroboros.config import get_skills_repo_path
        from ouroboros.skill_loader import discover_skills

        names = {s.name for s in discover_skills(DATA_DIR, repo_path=get_skills_repo_path())}
        # An EMPTY result is None ("unknown"), NOT "everything uninstalled":
        # discover_skills returns [] when the skills dir is momentarily unavailable,
        # and an enforced reap over that would mass-kill live companions.
        return names or None
    except Exception:
        log.debug("Could not compute installed skill names for custody reaper", exc_info=True)
        return None


_LAST_CANCEL_INTENT_SWEEP = [0.0]
_CANCEL_INTENT_SWEEP_LOCK = threading.Lock()
_DELIVERY_SWEEP_LOCK = threading.Lock()
_DELIVERY_WAKE = threading.Event()
_QUESTION_SWEEP_LOCK = threading.Lock()
_PAUSE_NOTICE_SWEEP_LOCK = threading.Lock()
_USAGE_SWEEP_LOCK = threading.Lock()
_SYNTHESIS_SWEEP_LOCK = threading.Lock()
_WAL_CHECKPOINT_LOOK_LOCK = threading.Lock()  # the checkpoint lane's look (``store_checkpoint``)
_STAY_AWAKE_LOCK = threading.Lock()
_OWNER_PAUSE_SWEEP_LOCK = threading.Lock()
_CONTINUATION_SWEEP_LOCK = threading.Lock()
_ARCHIVE_RECOVERY_SWEEP_LOCK = threading.Lock()  # one pass across generations (``queue_snapshot.settle_archive_recovery``)
_COLD_CUSTODY_SWEEP_LOCK = threading.Lock()
_LAST_COLD_CUSTODY_SWEEP = [0.0]
_CUSTODY_SWEEP_LOCK = threading.Lock()
_RECONCILE_SWEEP_LOCK = threading.Lock()
_SCHEDULE_SWEEP_LOCK = threading.Lock()
_CENSUS_SWEEP_LOCK = threading.Lock()  # the subscription census duty (``subscription_census.dispatch``)
_COPY_RETIREMENT_LOCKS = {name: threading.Lock() for name in (  # by duty name; the last: owned engine registrations
    "copy-retirement", "review-copy-retirement", "registration-retirement")}
_LAST_COPY_RETIREMENT = dict.fromkeys(_COPY_RETIREMENT_LOCKS, 0.0)  # each retirement pass's last dispatch
CUSTODY_SWEEP_SEC = 600  # the custody block's and each retirement pass's cadence (each stamped at dispatch)
RECONCILE_SWEEP_SEC = 300  # the reconcile block's cadence (stamped when its pass ends, issue #1230)


def bind_body_lifespan(drive_root: Any, stop_event: Any, *, collection_ready=None):
    """Return this lifespan's idempotent post-publication starter.

    A previous lifespan keeps its physical jobs until they return. Only that
    actual completion admits a successor; neither a timeout nor a loop revival
    replaces its ownership. Waiting happens off the startup/control path.
    """
    from ouroboros.delegate_collection import start_body_runtime

    lock, handover = threading.Lock(), []

    def start():
        with lock:
            if stop_event.is_set() or handover:
                return
            runtime = start_body_runtime(drive_root, stop_event=stop_event, collection_ready=collection_ready)
            if runtime.active:
                return

            def after_close():
                runtime.close(wait=True)
                with lock:
                    handover.clear()
                    if not stop_event.is_set():
                        start_body_runtime(drive_root, stop_event=stop_event, collection_ready=collection_ready)

            thread = threading.Thread(target=after_close, name="body-lifespan-handover", daemon=True)
            handover.append(thread)
            try:
                thread.start()
            except BaseException:
                handover.clear()
                raise

    return start


def _reconcile_cold_custody(drive_root: Any, stop_event: Any = None, *, saved=()) -> set[str]:
    """Current identities only; requests remain discoverable without an event."""
    from ouroboros.sleep_custody import carrier_keeps_custody, reconcile
    from supervisor import queue
    from supervisor.active_activity import get_direct_activity_registry

    # Direct turns do not occupy RUNNING. Their registry identity is sufficient
    # to read the canonical exact pause, including while the actor is pausing.
    direct = []
    for activity in get_direct_activity_registry().actors():
        ctx = getattr(getattr(activity.actor, "tools", None), "_ctx", None)
        root = getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None) or drive_root
        direct.append({"id": activity.activity_id, "project_id": activity.project_id,
                       "budget_drive_root": str(root)})
    return reconcile(queue, direct=[*direct, *(task for task in saved if carrier_keeps_custody(task))],
                     stop_requested=lambda: _stop_requested(stop_event))


def _run_cold_custody(stop_event: Any, latch: Any) -> None:
    try:
        if not _stop_requested(stop_event):
            _reconcile_cold_custody(DATA_DIR, stop_event)
    except Exception:
        log.warning("Cold custody pass unavailable; existing ownership retained", exc_info=True)
    finally:
        latch.release()


def _run_census_duty(stop_event: Any, latch: Any) -> None:
    """One subscription census pass on this module's root (``subscription_census.duty_pass``; never raises)."""
    from ouroboros.subscription_census import duty_pass
    duty_pass(lambda: _stop_requested(stop_event), latch, root=DATA_DIR)


@contextmanager
def orphan_reconcile_write_guard(task_id: str, *, stop_event: Any = None):
    """Fence the orphan reconciler's writes against assignment (queue -> row lock order) in an open generation:
    the settlement probe must prove absence; a process with no supervisor (no-provider boot) dispatches nothing."""
    from supervisor import queue

    if queue.INITIALIZED:
        queue.task_settlement_liveness(task_id)  # Prepare durable reads before the mutation interlock.
    with queue._queue_lock:
        yield not _stop_requested(stop_event) and (not queue.INITIALIZED or queue.task_settlement_liveness(task_id) is False)


def queue_owned_task_ids() -> frozenset:
    """The ids the queue holds now (RUNNING, PENDING, a busy slot): ``orphan_reconcile_write_guard``
    refuses every one of them (``task_settlement_liveness`` is True), so the periodic orphan
    reconcile excludes them unread instead of projecting each to a write it would refuse."""
    from supervisor import queue, workers

    if not queue.INITIALIZED:
        return frozenset()  # no supervisor here: its guard refuses nothing
    with queue._queue_lock:
        return frozenset({*queue.RUNNING, *(str(task.get("id") or "") for task in queue.PENDING),
                          *(w.busy_task_id for w in workers.WORKERS.values() if w.busy_task_id)} - {""})


def _stop_requested(stop_event: Any = None) -> bool:
    """Closed generation, stop or restart: no mutation or daemon start afterward.
    The per-generation token also keeps an old off-loop pass from writing."""
    return bool(_restart_requested.is_set() or _supervisor_stop.is_set() or _exit_signalled.is_set()
                or (stop_event is not None and stop_event.is_set()))


def _serving_generation(stop_event: Any) -> bool:
    return not (_stop_requested(stop_event) or owned_shutdown.stop_begun() or server_control.panic_termination_requested())


def _live_task_ids() -> set:
    """Fresh in-memory owners for custody and cursor refresh, never result rows.
    Passed as a callable so consumers recheck after collecting candidates."""
    return _startup_live_task_ids(DATA_DIR)


def _run_terminal_duty(drive_root: pathlib.Path, step: str, latch: Any,
                       stop_event: Any = None) -> None:
    """Run one existing duty; unrelated recovery never waits for its completion."""
    try:
        if _stop_requested(stop_event):
            return
        if step == "cancel_intent_sweep":
            from supervisor.ended_work_helpers import close_abandoned_helpers
            from supervisor.task_lifecycle import _CANCEL_TERMINALIZED, sweep_cancel_intents
            outcomes = sweep_cancel_intents()
            custody = {tid: out for tid, out in outcomes.items() if out in _CANCEL_TERMINALIZED}
            if custody:  # claim/settle records, not these outcomes, prove durable intent settlement
                log.info("Cancel-intent watchdog custody outcomes: %s", custody)
            close_abandoned_helpers()  # discovery only, after the watchdog: the next sweep settles what it requests
        elif step == "terminal_delivery_replay":
            from ouroboros.dialogue_retry import drain, _requested
            from supervisor.events_chat_delivery import held_delivery_pass
            from supervisor.terminal_delivery import replay_pending_deliveries
            serving = lambda: _serving_generation(stop_event)  # noqa: E731
            continue_held = held_delivery_pass(drive_root, may_send=serving)
            _requested.clear()
            _DELIVERY_WAKE.clear()
            # Give each ready fence one early look, before the next retained write.
            # The last step is the one registry-wide replay; all four stop starting work at generation close.
            for run in (continue_held, lambda: drain(may_continue=serving, after_progress=continue_held),
                        custody_owed.drain, lambda: replay_pending_deliveries(drive_root, may_send=serving)):
                if not serving():
                    break
                run()
        elif step == "question_delivery_replay":
            import asyncio
            from ouroboros.gateway.task_decision import recover_question_deliveries
            asyncio.run(recover_question_deliveries(drive_root))
        elif step == "pause_notice_replay":
            from ouroboros.pause_notices import reconcile_pause_notices
            reconcile_pause_notices(drive_root, stop_requested=lambda: _stop_requested(stop_event))
        elif step == "abandoned_usage_reconciliation":
            _reconcile_abandoned_usage(drive_root)
        elif step == "owner_pause_settlement":
            from supervisor.owner_pause_control import settle_requested_owner_pauses
            settle_requested_owner_pauses(stop_requested=lambda: _stop_requested(stop_event))
        elif step == "held_continuation_recheck":
            from supervisor.continuation_admission import recheck_held_continuations
            released = recheck_held_continuations(stop_requested=lambda: _stop_requested(stop_event))
            if released:
                log.info("Held Continue re-check released: %s", released)
        elif step == "archive_recovery":
            from supervisor import queue
            from supervisor.queue_snapshot import settle_archive_recovery
            settle_archive_recovery(queue, stop_requested=lambda: _stop_requested(stop_event))
        elif step == "post_task_synthesis_recovery":
            from ouroboros.agent_task_pipeline import recover_pending_root_post_task_synthesis
            from ouroboros.config import REPO_DIR
            from supervisor import queue, workers
            recover_pending_root_post_task_synthesis(
                drive_root, REPO_DIR, startup=False, owner_liveness=queue.task_settlement_liveness,
                claim_guard=queue.task_settlement_interlock, stop_requested=lambda: _stop_requested(stop_event),
                event_queue=workers.get_event_q(create=False))
        elif step == "wal_checkpoint_look":  # the lane's own look reads the WAL logs' backlog (store_checkpoint)
            from ouroboros.maintenance import child
            child.request(lane="checkpoint")
        elif step == "stay_awake":
            from supervisor import unfinished_work
            unfinished_work.look(drive_root, lambda: _serving_generation(stop_event))
        elif step == "copy-retirement":  # in order; last, the engine's own pass as a row for the mind's fact
            for retire in (lambda: _prune_worktrees(stop_event), lambda: _prune_delegated_snapshots(stop_event),
                           _prune_engine_runtimes, lambda: _release_finished_scratch(stop_event), _record_engine_pass):
                if not _stop_requested(stop_event):
                    retire()
        elif step == "review-copy-retirement":  # ended tasks' review copies, a crashed process's orphans
            _prune_review_checkouts(stop_event=stop_event)
        elif step == "registration-retirement":  # reads each owned registration's history: nobody waits for it (#5845)
            from ouroboros.delegate_custody_reconcile import delegate_wait_custody, retire_registrations

            def look():  # the carriers before the live set, as the reconcile reads them: a task handed off between is seen
                protected = delegate_wait_custody(drive_root)[0] if _serving_generation(stop_event) else ()
                return (_live_task_ids(), protected) if _serving_generation(stop_event) else None

            retire_registrations(drive_root, look)
        else:
            raise ValueError(f"unknown terminal duty: {step}")
        _step_recovered(step)
    except Exception:
        _step_failed(step)
    finally:
        latch.release()


def _run_schedule_duty(stop_event: Any, latch: Any) -> None:
    """One automatic schedule pass (``queue_schedules.check_scheduled_tasks``) off the loop:
    discovery, preparation, billing and allowance reads wait here, never under Q, and its
    Q-held steps try each acquisition once. The generation token stops it mutating."""
    try:
        from supervisor.queue_schedules import automatic_acquisitions, check_scheduled_tasks

        with automatic_acquisitions():
            check_scheduled_tasks(stop=lambda: _stop_requested(stop_event))
        _step_recovered("schedule_admission")
    except Exception as exc:
        from supervisor.schedule_occurrence import contention

        if not contention(exc):  # a held table or store: the next tick's pass retries
            _step_failed("schedule_admission")
    finally:
        latch.release()


# Memory-only failure streaks per periodic step: WARNING with traceback on failures
# 1, 2, 4, 8, ...; DEBUG in between; one recovery INFO naming the streak.
_STEP_FAILURES: Dict[str, int] = {}


def _step_failed(step: str, message: str = "%s failed") -> None:
    streak = _STEP_FAILURES.get(step, 0) + 1
    _STEP_FAILURES[step] = streak
    level = logging.WARNING if streak & (streak - 1) == 0 else logging.DEBUG
    log.log(level, message + " (failure %d in a row)", step, streak, exc_info=True)


def _step_recovered(step: str) -> None:
    streak = _STEP_FAILURES.pop(step, 0)
    if streak:
        log.info("%s recovered after %d failure(s)", step, streak)


# Memory only: each latched off-loop pass's thread, start and stall-journal flag.
# After its own cadence from START, a held latch records host_duty_stall with the
# duty and current stack line; completion records host_duty_stall_end; the display-projection
# duty writes both, in order, and after its last pass a duty that ends writes its own (``display_projections``).
# Neither the loop deadline nor the previous completion marker measures this pass's duration.
_DUTIES: Dict[int, Dict[str, Any]] = {}


def _duty_busy(latch: Any, cadence_sec: float) -> None:
    duty = _DUTIES.get(id(latch))
    if duty is None or duty["alerted"] or time.time() - duty["since"] < cadence_sec:
        return
    from ouroboros.server_liveness import _loop_thread_stack

    flags: Dict[str, Any] = {}  # the stack at detection, read from memory: no disk on this loop
    display_projections.journal_duty_stall(duty, cadence_sec, _loop_thread_stack(duty["ident"], facts=flags), flags)


def _duty_ended(latch: Any, duty: Dict[str, Any]) -> None:
    """Close THIS pass's duty (the display projections' pass queued its closing row itself, still
    holding its latch). The pass released its latch before this runs, so the next pass may already
    have registered its own entry: that one is put back, never dropped (it holds the latch, so
    nothing registers again meanwhile)."""
    current = _DUTIES.pop(id(latch), None)
    if current is not None and current is not duty:
        _DUTIES.setdefault(id(latch), current)
    display_projections.journal_duty_stall_end(duty)


def _start_maintenance_thread(latch: Any, name: str, target: Any, args: tuple) -> bool:
    """Start one off-loop pass under a latch the CALLER already took without blocking
    (busy => that tick skipped, never queued); a start that fails releases it. The pass is
    watched as a duty (``_duty_busy`` / ``_duty_ended``)."""
    def run() -> None:
        duty["ident"] = thread.ident  # the pass names its own thread: no race with its end
        try:
            target(*args)
        finally:
            _duty_ended(latch, duty)

    duty: Dict[str, Any] = {"name": name, "ident": None, "since": time.time(), "alerted": False}
    _DUTIES[id(latch)] = duty
    try:
        thread = threading.Thread(target=run, name=name, daemon=True)
        thread.start()
        return True
    except Exception:
        _DUTIES.pop(id(latch), None)
        latch.release()
        log.warning("%s could not start", name, exc_info=True)
        return False


def _periodic_supervisor_maintenance(
    last_custody_reap: list, last_review_reconcile: list, *, stop_event: Any = None, ctx: Any = None,
) -> None:
    """Throttled upkeep on the supervisor tick, nothing history-sized inline (INV-24).
    A tick starts schedule admission and watch reads independently when due and the prior pass has ended
    (``schedule_time.pass_due``, ``schedule_watch.reads_due``); the 20 s cadence starts cancel, delivery,
    question, notice, usage and synthesis duties and the WAL checkpoint lane's look, plus the
    held-Continue re-check while a pending Continue waits under its writer hold and the archive
    recovery while a queued row's archive read is owed, and owes the
    owner-Pause look (started by the tick that finds it owed, or that a member transition marked); every 600 s
    the custody block (reaping, delegated runs, the engine's route-health facts) and, each on its own stamp and
    latch, the working copies' retirers, the review copies' retirer and the owned engine registrations'; every 300 s the reconcile
    block (zombie heal, the age-only retirers, drive settlement, then the maintenance dispatcher). The 20 s and
    600 s cadences stamp here before handing off; the reconcile pass stamps when it ENDS (issue #1230). A due cadence
    whose latch is still held journals the duty's stall once, with its thread's stack (``_duty_busy``).
    ``stop_event`` is the loop's per-generation token: the long passes stop mutating
    once it closes. History-sized work is the maintenance child's (``ouroboros/maintenance.py``):
    a process's first tick, or a job scheduled since (``owed``), reserves its slot here. Last, the
    display projections the loop's event context ``ctx`` marked, and the stall rows this tick queued,
    go to their duty (``dispatch_display_projections``), after the letters refused acts still owe
    their senders (``steering.return_letters``)."""
    if _stop_requested(stop_event):
        return
    now = time.time()
    from supervisor import queue, schedule_time
    from ouroboros.dialogue_retry import bind_wake

    bind_wake(_DELIVERY_WAKE.set)
    custody_owed.bind_wake(_DELIVERY_WAKE.set)
    if now - _LAST_CANCEL_INTENT_SWEEP[0] > BODY_MAINTENANCE_INTERVAL_SEC:
        # One existing cadence, independent single-flight operations: its stamp
        # advances on dispatch, never on a slow duty's completion.
        _LAST_CANCEL_INTENT_SWEEP[0] = now
        from supervisor.continuation_admission import held_continuation_predecessors
        # A writer hold installs no root fence: the held row itself is the cheap
        # scheduling hint, and the off-loop pass re-reads the queue under its lock.
        held = (host_duty("held_continuation_recheck"),) if held_continuation_predecessors(queue.PENDING) else ()
        from supervisor.queue_snapshot import archive_recovery_owed
        # Rolling-checkpoint reads PENDING still owes (a returned successor's exact digest, a settling pause): this cadence.
        owed = (host_duty("archive_recovery"),) if archive_recovery_owed(queue) else ()
        # A remote run's end has no transition: its tree is due on this cadence, not on every tick. A pass
        # still running is this cadence's look (never back to back): its stall is journaled like any duty's.
        from supervisor.owner_pause_control import request_settlement_look

        if _OWNER_PAUSE_SWEEP_LOCK.locked():
            _duty_busy(_OWNER_PAUSE_SWEEP_LOCK, BODY_MAINTENANCE_INTERVAL_SEC)
        else:
            request_settlement_look()
        for duty in (*TWENTY_SECOND_DUTIES, *held, *owed):  # the one 20 s group of HOST_DUTIES, dispatched together
            if duty.latch.acquire(blocking=False):
                _start_maintenance_thread(duty.latch, duty.name, duty.run,
                                          (pathlib.Path(DATA_DIR), duty.name, duty.latch, stop_event))
            else:
                _duty_busy(duty.latch, BODY_MAINTENANCE_INTERVAL_SEC)
    elif _DELIVERY_WAKE.is_set() and _DELIVERY_SWEEP_LOCK.acquire(blocking=False):
        _start_maintenance_thread(_DELIVERY_SWEEP_LOCK, "terminal_delivery_replay", _run_terminal_duty,
                                  (pathlib.Path(DATA_DIR), "terminal_delivery_replay", _DELIVERY_SWEEP_LOCK, stop_event))
    try:  # once a remote session holds a permission, it renews on its own light rhythm, never behind a transfer
        from ouroboros.remote_deadline import ensure_renewer
        ensure_renewer()  # a listing of the live records' index each tick, never the sessions' history
    except Exception:
        logging.getLogger(__name__).warning("Remote permission renewal could not start", exc_info=True)
    # The host accepts a saved cold request while its actor is still RUNNING;
    # waiting for the park event would make release and acceptance wait on each other.
    from supervisor.active_activity import get_direct_activity_registry
    has_actors = bool(queue.RUNNING or queue.PENDING or get_direct_activity_registry().actors())
    from ouroboros.delegate_feed import _TICK_SEC
    if (has_actors and now - _LAST_COLD_CUSTODY_SWEEP[0] >= _TICK_SEC
            and _COLD_CUSTODY_SWEEP_LOCK.acquire(blocking=False)):
        _LAST_COLD_CUSTODY_SWEEP[0] = now
        _start_maintenance_thread(_COLD_CUSTODY_SWEEP_LOCK, "cold-custody", _run_cold_custody,
                                  (stop_event, _COLD_CUSTODY_SWEEP_LOCK))
    from ouroboros.subscription_census import dispatch  # its own clock; running or direct actors, never a pending-only queue
    dispatch(now, bool(queue.RUNNING or get_direct_activity_registry().actors()), _CENSUS_SWEEP_LOCK, DATA_DIR,
             lambda: _start_maintenance_thread(_CENSUS_SWEEP_LOCK, "subscription-census", _run_census_duty,
                                               (stop_event, _CENSUS_SWEEP_LOCK)), _duty_busy)
    # A cheap scheduling hint. The off-loop owner re-reads the exact fences and reads
    # nothing for a tree at rest; a network stop must never run on the assignment tick.
    from supervisor.owner_pause_control import settlement_look_owed

    if settlement_look_owed(queue) and _OWNER_PAUSE_SWEEP_LOCK.acquire(blocking=False):
        latch = _OWNER_PAUSE_SWEEP_LOCK
        _start_maintenance_thread(latch, "owner_pause_settlement", _run_terminal_duty,
                                  (pathlib.Path(DATA_DIR), "owner_pause_settlement", latch, stop_event))
    latch = _CUSTODY_SWEEP_LOCK  # a pass releases THIS object, never a later generation's
    if now - last_custody_reap[0] > CUSTODY_SWEEP_SEC:
        if latch.acquire(blocking=False):
            last_custody_reap[0] = now
            _start_maintenance_thread(latch, "custody-maintenance", _run_periodic_custody_sweep,
                                      (stop_event, latch))
        else:
            _duty_busy(latch, CUSTODY_SWEEP_SEC)
    # Finished copies and registrations leave on their own stamps and latches, never behind the delegated reconcile, nor
    # helper copies behind review copies: each retirer reads custody fresh for what it judges and keeps what it cannot
    # prove, so a run the reconcile has not settled, or a start it has not bound, holds its copy until a later pass.
    for name, latch in _COPY_RETIREMENT_LOCKS.items():
        if now - _LAST_COPY_RETIREMENT[name] > CUSTODY_SWEEP_SEC:
            if latch.acquire(blocking=False):
                _LAST_COPY_RETIREMENT[name] = now
                _start_maintenance_thread(latch, name, _run_terminal_duty, (pathlib.Path(DATA_DIR), name, latch, stop_event))
            else:
                _duty_busy(latch, CUSTODY_SWEEP_SEC)
    latch = _RECONCILE_SWEEP_LOCK
    if now - last_review_reconcile[0] > RECONCILE_SWEEP_SEC:
        if not latch.acquire(blocking=False):
            _duty_busy(latch, RECONCILE_SWEEP_SEC)
        elif not _start_maintenance_thread(latch, "reconcile-maintenance", _run_periodic_reconcile_sweep,
                                           (last_review_reconcile, stop_event, latch)):
            last_review_reconcile[0] = time.time()  # a start that failed still waits out a cadence
    from ouroboros.maintenance import child as maintenance_child
    if maintenance_child.owed():  # a process's first look, or a job scheduled since: reserve the owed lanes only
        _tick_maintenance_child()
    for duty, due, stalled in (
            (HostDuty("schedule-admission", _SCHEDULE_SWEEP_LOCK, _run_schedule_duty),
             schedule_time.pass_due, BODY_MAINTENANCE_INTERVAL_SEC),
            (host_duty("schedule-watch"), schedule_watch.reads_due, CUSTODY_SWEEP_SEC)):
        if due(queue.DRIVE_ROOT, now):  # something new to decide, never merely per tick; a running pass skips this one
            if duty.latch.acquire(blocking=False):  # independent lanes: a long watch read never blocks admission
                _start_maintenance_thread(duty.latch, duty.name, duty.run, (stop_event, duty.latch))
            else:
                _duty_busy(duty.latch, stalled)
    if ctx is not None:  # a refused note or start goes back to its sender; with nothing owed this reads no store
        try:
            from supervisor.steering import return_letters
            return_letters(ctx)
        except Exception:
            logging.getLogger(__name__).warning("Refused notes and starts were not returned this tick", exc_info=True)
    dispatch_display_projections(ctx)


def dispatch_display_projections(ctx: Any = None) -> None:
    """Start the display-projection pass when it has work (``display_projections.dispatch``): its snapshot
    is taken on the calling thread, the loop's, at each tick's end (the exit's last pass: ``drain``); the
    pass finds its watchdog entry here to queue its own closing row before it releases its latch."""
    display_projections.dispatch(ctx, _start_maintenance_thread, _duty_busy, lambda latch: _DUTIES.get(id(latch)))


def _run_periodic_custody_sweep(stop_event: Any = None, latch: Any = None) -> None:
    """Keep slow hashing, reaping and reconciliation off the worker-ack thread (INV-B). The
    caller's nonblocking latch skips busy passes; ``finally`` releases that latch. Assignment
    stays concurrent: read candidates before live sets and recheck the generation before each
    mutation. Spawn only after releasing a failed-start latch, at most once per sweep."""
    try:
        try:
            if _stop_requested(stop_event):
                return
            from ouroboros.terminal_projection import reconcile_terminal_projections
            reconcile_terminal_projections(DATA_DIR)
        except Exception:
            log.warning("Terminal projection reconciliation deferred", exc_info=True)
        try:
            # Issue #844: release the owned-daemon start latch in ITS OWN try, ahead of the reap, so a
            # raising reap can never pin it; retry once, only when THIS sweep released a latch, on a
            # short-lived thread as warm_owned_daemon() does (DEVELOPMENT.md "Process Custody Rule").
            from ouroboros.claudexor_daemon import get_owned_daemon

            if _stop_requested(stop_event):
                return
            if get_owned_daemon().clear_start_failure_latch(cleared_by="supervisor_sweep"):
                threading.Thread(target=_retry_latched_daemon_start,
                                 name="owned-daemon-latch-retry", daemon=True).start()
        except Exception:
            log.debug("Owned daemon latch release failed", exc_info=True)
        # Each step under its own guard and named in its own row (unnamed at DEBUG, weeks of silent
        # non-reaping looked healthy): one that keeps raising never skips the others, and the delegated
        # reconcile below is its generation's only one (a boot runs none: ``_startup_custody_sweep``).
        def _reap() -> None:
            from ouroboros.claudexor_daemon import CUSTODY_PURPOSE
            from ouroboros.process_custody import reap_orphaned_processes

            reap_orphaned_processes(
                DATA_DIR, running_task_ids=_live_task_ids,
                live_owner_skills=_installed_skill_names(),
                retained_purposes={CUSTODY_PURPOSE},
            )

        def _settle_scopes() -> None:  # ended tasks' leftovers, on positive terminal evidence only (abrupt death)
            from ouroboros.process_scope import settle_task_scopes

            settle_task_scopes(DATA_DIR, _live_task_ids)

        def _route_health() -> None:
            from ouroboros.claudexor_exit_facts import refresh_route_health

            refresh_route_health()

        for step, run in (
            ("reap_orphaned_processes", _reap),
            ("settle_task_scopes", _settle_scopes),
            # A delegated Claudexor run is an orphan under exactly the same predicate: its owning task is
            # no longer running. It has no pid, so the process reaper cannot see it, yet it still spends.
            ("reconcile_delegated_runs", lambda: _reconcile_delegated_runs(_live_task_ids, stop_event=stop_event)),
            ("cursor_refresh_settled_terminals", lambda: _cursor_refresh_settled_terminals(_live_task_ids)),
            # The engine's per-route failure shares, after the runs above settled: attach-only, one row
            # when they changed, so the Runtime vitals and deep self-review read them without a UI poll.
            ("refresh_route_health", _route_health),
        ):
            if _stop_requested(stop_event):
                return
            try:
                if run() is not False:  # the cursor's planned store handoff neither fails nor recovers
                    _step_recovered(step)
            except Exception:
                _step_failed(step, "Periodic custody step %s failed")
    finally:
        (latch or _CUSTODY_SWEEP_LOCK).release()


def _retry_latched_daemon_start() -> None:
    """The one retry of a latched owned-daemon start (#844), by the sweep itself, on its own
    short-lived daemon thread and only after this sweep released the latch: one
    ``ensure_owned_gateway`` with ZERO admission and ZERO startup wait, so no loop thread ever
    holds a startup wait — the spawn happens, custody keeps the child, and ``daemon_starting``
    is the EXPECTED answer (the next ordinary caller joins or settles it). Any other typed
    refusal (a child that died at once has re-latched inside the manager) is a warning;
    nothing is raised into the loop or retried again; an opened gateway is closed at once."""
    from ouroboros.claudexor_daemon import ensure_owned_gateway
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        ensure_owned_gateway(admission_wait_sec=0, startup_wait_sec=0).close()
    except ClaudexorUnavailable as exc:
        if exc.code == "daemon_starting":
            log.info("Owned daemon retry after latch release is starting under custody: %s", exc)
        else:
            log.warning("Owned daemon retry after latch release refused (%s): %s", exc.code, exc)
    except Exception:
        log.warning("Owned daemon retry after latch release failed unexpectedly", exc_info=True)


def _reconcile_delegated_runs(running_task_ids: Any, *, stop_event: Any = None) -> None:
    """Reconcile orphans and observe delegates left by a returned wait in the off-loop periodic step. A boot
    runs none; its generation's first pass, due on the first tick, follows readiness. A failure of the pass reaches
    that step's guard (a named row and its streak); one task's terminal-result refresh stays best effort."""
    from ouroboros.claudexor_daemon import ensure_owned_gateway, read_owned_gateway
    from ouroboros.delegate_custody import reconcile_orphaned_runs
    from ouroboros.delegate_custody_reconcile import delegate_wait_custody, prepare_periodic_pause_claim_guard

    # Restart grace and Panic make this sweep attach-only before the stop events. Only the sweep replays ended
    # owners' starts; it observes live/paused owners. Recovery-only daemons wait for the next sweep (§9).
    running = lambda: _serving_generation(stop_event)  # noqa: E731
    outcomes = reconcile_orphaned_runs(
        DATA_DIR, running_task_ids=running_task_ids,
        gateway_factory=lambda: ensure_owned_gateway(admission_wait_sec=0) if running() else read_owned_gateway(),
        owner_wait_custody=lambda: delegate_wait_custody(DATA_DIR),
        replay_pending=running, observe_pending=running, attach_remote=running,
        pause_claim_guard=lambda task, tree, fence, member: prepare_periodic_pause_claim_guard(
            DATA_DIR, task, tree, fence, member, admitted=running),
    )
    if outcomes:
        log.info("Delegated-run reconciliation handled %d custody outcome(s): %s", len(outcomes), outcomes)
        # Refresh stale terminal disclosures (nanny-leaf S1); never cancel here.
        from ouroboros.delegate_terminal import refresh_terminal_reconciliation

        for tid in {str(o.get("task_id") or "") for o in outcomes
                    if o.get("task_id") and (o.get("settled") or str(
                        o.get("action") or "") in (
                            "absent", "cancelled", "invocation_retired", "invocation_closed"))}:
            try:
                refresh_terminal_reconciliation(DATA_DIR, tid)
            except Exception:
                log.debug("Sweep terminal-result refresh failed for %s", tid, exc_info=True)


def _startup_retired_settings_notice(settings: dict) -> None:
    """Tell the OWNER, in their chat, that retired keys in ``settings.json`` are NOT honored.

    ``config.normalize_settings_raw`` reports the loss on the module logger only, which an
    owner who never opens Logs does not see. ``config.retired_key_sets_seen`` supplies the keys;
    the log and chat share their words (``settings_defaults.retired_setting_keys_parts``). Dedupe:
    ``state.json:retired_settings_notified`` keyed by the exact retired-key set, so a
    restart or a supervisor revival never repeats it. Nothing is sent — and nothing
    marked — while no owner chat is bound: the notice waits for the first boot that has
    somewhere to deliver it. Which reviewers run is the review-pool migration's report
    (``_startup_review_pool_notice``), not this one's.
    """
    try:
        from ouroboros.config import retired_key_sets_seen
        from ouroboros.settings_defaults import retired_setting_keys_parts
        from supervisor.message_bus import send_with_budget
        from supervisor.state import load_state, update_state

        state = load_state()
        owner_chat = int(state.get("owner_chat_id") or 0)
        if not owner_chat:
            return
        notified = state.get("retired_settings_notified")
        notified = notified if isinstance(notified, dict) else {}
        for dropped in retired_key_sets_seen():
            marker = ",".join(dropped)
            if marker in notified:
                continue
            text, meta = host_notice.composed("retired_settings_keys", [{"template": "Settings:"}, *retired_setting_keys_parts(dropped)])
            send_with_budget(owner_chat, f"⚙️ {text}", role="system", system_type="retired_settings_notice", progress_meta=meta)
            update_state(lambda st, key=marker: _mark_retired_settings_notified(st, key))
    except Exception:
        log.debug("retired settings owner notice failed", exc_info=True)


def _mark_retired_settings_notified(st: dict, marker: str) -> None:
    """Stamp ``marker`` in the durable owner-notice ledger ``state.json:retired_settings_notified``."""
    seen = st.get("retired_settings_notified")
    seen = dict(seen) if isinstance(seen, dict) else {}
    seen[marker] = utc_now_iso()
    st["retired_settings_notified"] = seen


def environment_retired_review_keys(environ: Dict[str, str] | None = None) -> tuple[str, ...]:
    """The retired review keys the PROCESS ENVIRONMENT carries with a value: the review lanes
    (``OUROBOROS_REVIEWER_SLOTS``), the per-surface review efforts / deep-review model and the
    older reviewer comma-lists. No release reads them from the environment any more — the
    environment merge (``config.load_settings``) walks ``SETTINGS_DEFAULTS``, which retired
    them, and the pool migration reads the DOCUMENT — so an operator who still exports them
    (a Docker/Linux unit, a Colab cell) configures nothing (D1-V03): the install runs its own
    pool (the catalog in the document, else the factory rows)."""
    from ouroboros.settings_defaults import RETIRED_COMMA_LIST_SETTING_KEYS, REVIEW_POOL_MIGRATED_SETTING_KEYS

    env = os.environ if environ is None else environ
    return tuple(key for key in REVIEW_POOL_MIGRATED_SETTING_KEYS + RETIRED_COMMA_LIST_SETTING_KEYS
                 if str(env.get(key) or "").strip())


def environment_review_notice(keys: tuple[str, ...], *, said: bool = False):
    """The ONE sentence for review keys found in the environment; with ``said``: ``(text, notice)``, for the owner chat row."""
    plural = len(keys) != 1
    template = (
        "Settings: the process environment sets {keys}, which " + ("are" if plural else "is") + " no longer "
        "read: the review lanes and the reviewer lists became the review pool — the rows of the subagent "
        "catalog marked “Reviewer” (OUROBOROS_SUBAGENTS, Settings → Agents). "
        + ("Those values were" if plural else "That value was") + " not applied; the install's own pool runs. "
        "To configure the pool from the environment, set OUROBOROS_SUBAGENTS to a catalog with marked rows.")
    if said:
        text, said = host_notice.phrase("environment_review_keys", template, keys=", ".join(keys))
        return f"⚙️ {text}", said
    return "⚙️ " + template.format(keys=", ".join(keys))


def _startup_environment_review_notice() -> None:
    """Say ONCE, loudly, that review keys set in the environment are not read (D1-V03 / VD3-03):
    a WARNING on the server log at every boot, and the same sentence in the owner chat once per
    exact key set (durable: ``state.json:retired_settings_notified`` under an ``environment:``
    marker, the retired-settings notice's own ledger). Nothing is read from the environment
    into the pool here or anywhere: the fact is loud, the behaviour unchanged."""
    keys = environment_retired_review_keys()
    if not keys:
        return
    text = environment_review_notice(keys)
    log.warning(text)
    try:
        from supervisor.message_bus import send_with_budget
        from supervisor.state import load_state, update_state

        state = load_state()
        owner_chat = int(state.get("owner_chat_id") or 0)
        if not owner_chat:
            return
        marker = "environment:" + ",".join(keys)
        notified = state.get("retired_settings_notified")
        if marker in (notified if isinstance(notified, dict) else {}):
            return
        text, said = environment_review_notice(keys, said=True)
        send_with_budget(owner_chat, text, role="system", system_type="retired_settings_notice", progress_meta=said)
        update_state(lambda st: _mark_retired_settings_notified(st, marker))
    except Exception:
        log.debug("environment review keys owner notice failed", exc_info=True)


REVIEW_POOL_MIGRATION_STATE_KEY = "review_pool_migrations"  # ``review_pool_receipts.STATE_KEY``
REVIEW_POOL_NOTICE_TYPE = "review_pool_migration_notice"


def review_pool_migration_records(state: dict | None = None) -> dict:
    """The durable per-document migration records (``state.json:review_pool_migrations``):
    ``input_sha256 -> {ts, snapshot, trigger, outcome, error, reported}`` — the ledger
    ``review_pool_receipts`` keeps; this is the name the ``## Review`` block reads."""
    from ouroboros.review_pool_receipts import migration_records

    return migration_records(state)


def review_pool_migration_payload(settings: dict, *, document: dict | None = None) -> dict | None:
    """The review-pool payload's ``migration`` fact for this data root (``review_pool_receipts.migration_payload`` over
    the ledger plus the snapshot files no record names yet). ``settings`` is what RUNS; ``document`` (default ``settings``)
    is the settings document the receipt is judged against — the GET handler passes the document on disk (VD3-06)."""
    from ouroboros.review_pool_receipts import migration_payload

    return migration_payload(settings if document is None else document, DATA_DIR, review_pool_migration_records(), running=settings)


def _startup_review_pool_notice(settings: dict) -> None:
    """Tell the OWNER once about every review-lane -> review-pool migration recorded for this
    data root, from the DURABLE receipts — never from this process's memory alone.

    The migration itself is pure and runs at the read seam (``review_pool_migration.apply_at_read_seam``; an old
    document in ``config.normalize_settings_raw``, a never-configured one over the effective input) in any reader;
    the process that SAVES the migrated document writes its receipts before that write
    (``review_pool_receipts.persist_write_receipts`` from the persistence prologue and the Colab
    writer): the snapshot ``state/review_migrations/<ts>-slots-to-pool.json`` and the
    ``state.json`` record. This boot step first gives receipts, by the writer's rule, only to
    the migrations deciding the document on disk now (``persist_boot_receipts``: the N-1 document the boot read before
    any save; with no file or a never-configured one, what ``settings`` runs; never the factory rows of defaults read
    before the wizard saved its own catalog), then reconciles a record for every snapshot another process left without
    one (a Colab kernel, the launcher menu, the UI before this supervisor generation), and sends ONE English
    owner-chat message (``review_pool_migration.owner_message``) per record whose ``reported`` is still unset, once an
    owner chat is bound. A migration that could not finish is reported the same way (its snapshot carries the error;
    the lane keys stay in the document for the owner's catalog save). A no-op outcome (the catalog was already a pool)
    leaves no receipt: nothing changed. Each unreported record is judged against the document AS READ
    (``review_pool_receipts.document_as_read``: the file as the seam leaves it, no environment; no file or a
    never-configured one reads as ``settings``); ``settings`` is what RUNS (the environment merged over it). A record
    whose outcome no longer decides that document (the factory rows receipted at a file-less start before the wizard
    saved its own catalog) is closed as history without a message (``review_pool_receipts.close_as_history``), never
    delivered as if the owner's catalog were the environment's. Where the environment's catalog overrides the rows the
    raw stage minted for an old document without review settings of its own (``environment_overridable_keys``), the
    message names THAT pool — loudly empty when none of its rows is marked. A never-configured document whose process
    environment still carries the retired review keys is told those keys are no longer read
    (``environment_retired_review_keys``).
    """
    try:
        from ouroboros import config, review_pool_receipts as receipts
        from ouroboros.review_pool_migration import owner_message
        from supervisor.message_bus import send_with_budget
        from supervisor.state import load_state, update_state

        receipts.persist_boot_receipts(DATA_DIR, config.SETTINGS_PATH, settings)
        state = load_state()
        owner_chat = int(state.get("owner_chat_id") or 0)
        records = receipts.reconcile_records(DATA_DIR, state, update_state)
        if not owner_chat:
            return
        document = receipts.document_as_read(config.SETTINGS_PATH, settings)
        for digest, record in sorted(records.items(), key=lambda item: str(item[1].get("ts") or "")):
            if record.get("reported"):
                continue
            snapshot = receipts.load_snapshot(DATA_DIR, record)
            if snapshot is None:
                log.warning("review pool migration snapshot missing, owner not told: %s", record.get("snapshot"))
                continue
            outcome = receipts.outcome_from_snapshot(snapshot)
            snapshot_path = str(record.get("snapshot") or "")
            if receipts.close_as_history(outcome, document, update_state, digest, record):
                continue
            in_force = receipts.environment_catalog_in_force(outcome, document, settings)
            text, meta = (_environment_pool_message(snapshot_path, in_force) if in_force is not None else
                          owner_message(outcome, snapshot_path, environment_retired_keys=environment_retired_review_keys(), said=True))
            if not text:
                continue
            send_with_budget(owner_chat, text, role="system", system_type=REVIEW_POOL_NOTICE_TYPE,
                             **({"progress_meta": meta} if meta else {}))
            receipts.mark_reported(update_state, digest, record)
    except Exception:
        log.debug("review pool migration notice failed", exc_info=True)


def _environment_pool_message(snapshot_path: str, catalog_text: str) -> tuple[str, dict]:
    """One notice about the actual environment pool. Its raw rows, errors and paths are literal values."""
    from ouroboros import reviewer_slot_config as rs
    from ouroboros.review_pool_migration import ROLLBACK_SENTENCE

    where = ("Snapshot: {snapshot}. " + ROLLBACK_SENTENCE if snapshot_path
             else "No snapshot could be written, so there is no rollback source.")
    head = ("Review pool: the subagent catalog set in the environment (OUROBOROS_SUBAGENTS) is in force. "
            "This document had no review settings of its own (no authored review lanes, no saved subagent "
            "catalog), so the factory reviewer rows were prepared for it — but a catalog the environment "
            "carries is explicit configuration and runs instead; the factory rows do not.")
    state = rs.review_pool_state(catalog_text)
    values = {"snapshot": snapshot_path} if snapshot_path else {}
    if state["state"] == "error":
        body = "That catalog cannot be read ({error}): no review runs until it is repaired."
        values["error"] = state["error"]
    elif state["state"] == "empty":
        body = ("None of its rows is marked “Reviewer”, so the review pool is empty (pool_empty): the Main model "
                "reviews alone, one model with no second opinion.")
    else:
        rows = rs.review_pool_rows({"OUROBOROS_SUBAGENTS": catalog_text})
        body = "{n} reviewer rows, {models} distinct models: {rows}."
        values.update(n=len(rows), models=len({row.target_id for row in rows}),
                      rows="; ".join(f"{row.slot_id} ({row.target_id})" for row in rows))
    template = "\n".join([head, body, f"{where} Adjust in Settings → Agents or in the environment."])
    text, meta = host_notice.phrase("review_pool_environment", template, **values)
    return f"⚙️ {text}", meta


def _prune_event(event_type: str, keys: tuple, **reports: dict) -> None:
    """Emit when a report has evidence under ``keys``. GC no-ops stay silent;
    an observation report with measured journal sizes intentionally rows at boot."""
    from supervisor.state import append_jsonl

    if any(report.get(key) for report in reports.values() for key in keys):
        append_jsonl(DATA_DIR / "logs" / "events.jsonl",
                     {"ts": utc_now_iso(), "type": event_type, **reports})


# The server's retirer passes report one shape (``maintenance_jobs.pass_report``: released, typed holds,
# errors) and are recorded as their job row plus one event ONLY when the pass is evidence: something
# released, an error, or a hold set different from the row's (``maintenance_jobs.record_pass``). A pass
# that keeps everything it kept last time writes nothing; what it keeps is a fact Storage and the mind read.
# A pass that throws is a fact too: ``last_error`` on its row (``_retirer_threw``) until one returns.

def _retirer_threw(job: str, message: str, error: BaseException) -> None:
    log.debug(message, exc_info=True)
    from ouroboros import maintenance_jobs

    maintenance_jobs.record_threw(DATA_DIR, job, error)


def _prune_worktrees(stop_event: Any = None) -> None:
    """Subagent working copies past the GC retention, on the copy-retirement pass: a plain copy goes only
    when the supervisor's settlement probe proves its task not live (unknown keeps it); every copy kept
    is a typed hold (the pass's own reason per copy). A generation closed (``stop_event``) ends it between copies."""
    try:
        from ouroboros import maintenance_jobs, subagent_worktrees
        from supervisor.queue import task_settlement_liveness

        reasons: Dict[str, str] = {}
        report = subagent_worktrees.prune_orphans(live=task_settlement_liveness, reasons=reasons,
                                                  stop=lambda: _stop_requested(stop_event))
        holds = maintenance_jobs.Holds()
        for path, reason in sorted(reasons.items()):
            holds.note(reason, path)
        maintenance_jobs.record_pass(DATA_DIR, "copy_retirement", {**maintenance_jobs.pass_report(report.pop("removed"), holds),
                                                                   **report}, event="subagent_worktree_prune")  # kept; partial or rested
    except Exception as exc:
        _retirer_threw("copy_retirement", "Subagent worktree prune failed", exc)


def _prune_engine_runtimes() -> None:
    """Engine program copies in ``state/cx`` neither pinned nor serving (owner Q6 = A), on the copy-retirement pass."""
    try:
        from ouroboros import maintenance_jobs
        from ouroboros.claudexor_runtime_retention import prune_unpinned_runtimes

        maintenance_jobs.record_pass(DATA_DIR, "engine_runtime_prune", prune_unpinned_runtimes(), event="engine_runtime_prune")
    except Exception as exc:
        _retirer_threw("engine_runtime_prune", "Engine runtime prune failed", exc)


def _release_finished_scratch(stop_event: Any = None) -> None:
    """Session scratch of tasks proven over goes to the custody trash on the copy-retirement pass, not with the drive
    a retention term later (#2586); the maintenance child deletes it. Unknown liveness keeps it."""
    try:
        from ouroboros import maintenance_jobs
        from ouroboros.workspace_preflight import release_finished_scratch
        from supervisor.queue import task_settlement_liveness

        report = release_finished_scratch(DATA_DIR, task_settlement_liveness, stop=lambda: _stop_requested(stop_event))
        maintenance_jobs.record_pass(DATA_DIR, "session_scratch_release", report, event="session_scratch_release")
    except Exception as exc:
        _retirer_threw("session_scratch_release", "Session scratch release failed", exc)


def _record_engine_pass() -> None:
    """The engine's last retention pass, as its own record says, kept as a job row when it changed: the mind's
    Runtime fact reads the row, never the engine, while a turn is prepared (``storage_removers``)."""
    try:
        from ouroboros.storage_removers import record_engine_pass

        record_engine_pass(DATA_DIR)
    except Exception:
        log.debug("Engine retention record failed", exc_info=True)


from ouroboros.maintenance_retirement import prune_agent_media_uploads as prune_agent_media_uploads


# The server mirror of the durable startup_recovery gate; the child reads only the stored fact.
_STARTUP_RECOVERY_GAPS = [False]
# The full-text memory journals whose growth boot reports; the report never opens or rewrites them.
_OBSERVED_JOURNALS = ("memory/identity_journal.jsonl", "memory/world_journal.jsonl",
                      "memory/knowledge_history.jsonl", "memory/knowledge/patterns_history.jsonl")


def _memory_journal_sizes(root: pathlib.Path) -> Dict[str, Any]:
    """The ``memory_journal_observation`` report, from ``lstat`` alone. A missing journal is ``None``,
    not a measured zero; a non-regular entry or another ``OSError`` is ``None`` with an error."""
    sizes: Dict[str, Optional[int]] = {}
    errors: list = []
    for relative in _OBSERVED_JOURNALS:
        try:
            info = (root / relative).lstat()
            sizes[relative] = info.st_size if stat.S_ISREG(info.st_mode) else None
            if sizes[relative] is None:
                errors.append(f"{relative}: not_regular")
        except FileNotFoundError:
            sizes[relative] = None
        except OSError as exc:
            sizes[relative] = None
            errors.append(f"{relative}: {type(exc).__name__}")
    return {"errors": errors, "journal_bytes": sizes}


def _startup_prune_sweeps(*, preserve_task_sources=False, recovery_report=None, saved_queue_gap=""):
    """Boot's housekeeping: note whether recovery left a gap and what it left unresolved, reap the fallback
    scripts (only before intake, when none can be live) and observe the memory journals' sizes once per generation.
    History-sized retirers run in the maintenance child; queue-owned copies stay on the server's own retirement passes."""
    if saved_queue_gap:
        report = recovery_report or {}
        recovery_report = {**report, "errors": [f"Saved queue set aside: {saved_queue_gap}", *report.get("errors", [])]}
        preserve_task_sources = True  # a valid replacement does not establish the missing queue's ownership
    _STARTUP_RECOVERY_GAPS[0] = bool(preserve_task_sources and (
        recovery_report is None or recovery_report.get("errors") or "*" in recovery_report.get("unresolved", [])))
    from ouroboros.maintenance_retirement import record_startup
    record_startup(DATA_DIR, gaps=_STARTUP_RECOVERY_GAPS[0], report=recovery_report)
    if not preserve_task_sources:  # the atomic-temp walk is the maintenance child's temp_sweep job
        from ouroboros.temp_sweep import sweep_stale_temp_files
        sweep_stale_temp_files(DATA_DIR, atomic_temps=False)
    try:
        _prune_event("memory_journal_observation", ("journal_bytes", "errors"),
                     report=_memory_journal_sizes(DATA_DIR))
    except Exception:
        log.debug("Memory journal observation failed", exc_info=True)


def _run_reconcile_prunes(stop_event: Any = None):
    """Request a cheap child dispatch check; history-sized retirement lives there."""
    if not _stop_requested(stop_event):
        from ouroboros.maintenance import child
        child.request()


# Memory only: the views pass of the review checkout prune runs once per process, until done.
_REVIEW_VIEWS_OWED = [True]
_PROCESS_STARTED = time.time()


def _prune_review_checkouts(*, stop_event: Any = None) -> None:
    """Review checking copies live only as long as their review (owner 1A, 2026-10-12).
    Live ownership is asked again for every thread seat; when it cannot be read, nothing is
    removed. The views pass stays owed to later passes until one completes. A pass judges copies for half its cadence
    (its last copy and the lap's end take the rest) and the job row carries its place: a lap over hundreds of them
    outlives a server, and one that began again at the first name with every restart never reached the last."""
    try:
        from functools import partial

        from ouroboros import maintenance_jobs
        from ouroboros.review_checking_prune import prune_review_checkouts

        live = partial(_startup_live_task_ids, DATA_DIR, include_pending=True)
        live()
        row, began = maintenance_jobs.job(DATA_DIR, "review_checkout_prune") or {}, time.monotonic()
        place = {"cursor": str(row.get("cursor") or ""), "lap": row.get("lap") or []}
        report = prune_review_checkouts(
            DATA_DIR, live, views_since=_PROCESS_STARTED if _REVIEW_VIEWS_OWED[0] else None,
            stop=lambda: _stop_requested(stop_event), enough=lambda: time.monotonic() - began > CUSTODY_SWEEP_SEC / 2,
            after=place["cursor"], lap=place["lap"])
        if report.get("views_done"):
            _REVIEW_VIEWS_OWED[0] = False
        reached = {key: report.pop(key, value) for key, value in place.items()}
        if reached != place:  # also of a pass a Restart ends
            maintenance_jobs.record(DATA_DIR, "review_checkout_prune", **reached)
        released = int(report.get("released") or 0) + int(report.get("removed") or 0) + int(report.get("checkouts_removed") or 0)
        maintenance_jobs.record_pass(DATA_DIR, "review_checkout_prune", {**report, "released": released}, event="review_checkout_prune")
    except Exception as exc:
        _retirer_threw("review_checkout_prune", "Review checkout prune failed", exc)


def _cursor_refresh_settled_terminals(live_task_ids: Any = None) -> bool:
    """Cursor-driven pass: runs settled OUTSIDE a generation's reconcile outcomes (terminal-boundary
    settlements, earlier generations) never reappear in the orphan sweep, so their stored evidence
    would stay stale forever. Bounded to newly appended custody rows per tick; reads the same
    live-owner source as both custody surfaces (a still-billing owner defers the heal). Its first run is
    the first periodic pass, after the boot's D1a backfill (``_startup_custody_sweep``) kept its own
    ``boot_backfill`` attribution.
    A failure reaches the periodic step's guard (a named row and its streak); a planned store handoff
    (migration, retirement) returns False, neither failure nor recovery."""
    from ouroboros.delegate_terminal import refresh_recently_settled_terminals
    from ouroboros.store import StoreMigrating, StoreRetired

    try:
        refreshed = refresh_recently_settled_terminals(DATA_DIR, live_task_ids=live_task_ids, propagate_handoff=True)
    except (StoreMigrating, StoreRetired):
        return False
    if refreshed:
        log.info("Cursor refresh healed %d stale terminal result(s)", refreshed)
    return True


def _startup_custody_sweep() -> None:
    """Local custody repair, once per generation at supervisor startup, never waiting on an engine or SSH; delegated
    runs wait for the generation's first periodic pass, due on the first tick after readiness.

    Live owners can survive an in-process supervisor revival. The shared
    installation daemon and those owners keep their existing custody.
    """
    try:
        from ouroboros.claudexor_daemon import CUSTODY_PURPOSE
        from ouroboros.process_custody import reap_orphaned_processes

        reaped = reap_orphaned_processes(
            DATA_DIR, live_owner_skills=_installed_skill_names(),
            running_task_ids=_live_task_ids,
            retained_purposes={CUSTODY_PURPOSE},
        )
        if reaped:
            log.info("Process custody reaper killed %d orphaned process(es): %s", len(reaped), reaped)
    except Exception:
        log.debug("Process custody startup reap failed", exc_info=True)
    try:  # after the reaper: open local custody whose owner positively ended (never by generation alone)
        from ouroboros.local_custody_repair import reconcile_open_local_custody

        retired = reconcile_open_local_custody(DATA_DIR)
        if retired:
            from supervisor.state import append_jsonl

            log.info("Startup local custody retired %d ended owner row(s)", len(retired))
            append_jsonl(DATA_DIR / "logs" / "events.jsonl",
                         {"ts": utc_now_iso(), "type": "local_custody_retired", "phase": "startup", "retired": retired})
    except Exception:
        log.warning("Startup local custody reconcile failed; open custody stays held", exc_info=True)
    try:  # ended tasks' leftovers (abrupt death): settled on positive terminal evidence only
        from ouroboros.process_scope import settle_task_scopes
        settle_task_scopes(DATA_DIR, _live_task_ids)
    except Exception:
        log.debug("Task scope startup sweep failed", exc_info=True)
    try:  # prior-generation peer SSH masters (session-scoped): settle their identities too
        from ouroboros.peer_ssh import _settle_prior_generation_masters

        unsettled = _settle_prior_generation_masters(DATA_DIR)
        if unsettled:
            log.warning(
                "Startup custody sweep left prior-generation peer SSH masters alive: %s", unsettled)
    except Exception:
        log.debug("Prior-generation peer SSH startup settle failed", exc_info=True)
    try:
        # D1a boot backfill, ONCE per generation. A boot runs no orphan reconcile (it never waits on
        # an engine or on SSH): this generation's settlements are healed by the first periodic pass,
        # whose reconcile parks every closing receipt in ``delegated_runs`` for the cursor refresh run
        # right after it (``_cursor_refresh_settled_terminals``). A run settled in a PREVIOUS
        # generation never appears in any current pass's outcomes, so that refresh can never reach its
        # task's stored disclosure — the backfill joins from the stored terminal results instead and
        # heals every generation-crossing stale row, before ``startup:task_recovery`` publishes cards.
        from ouroboros.delegate_terminal import backfill_terminal_reconciliations

        refreshed = backfill_terminal_reconciliations(DATA_DIR)
        if refreshed:
            log.info("Boot custody backfill refreshed %d stored disclosure(s): %s",
                     len(refreshed), refreshed)
    except Exception:
        log.debug("Boot custody-disclosure backfill failed", exc_info=True)
    try:
        # Boot half of the durable terminal outbox: an answer that was registered
        # as owed but whose send never completed (crash between settle and send)
        # is re-enqueued exactly once — the delivered registry suppresses a copy
        # that actually landed.
        from supervisor.terminal_delivery import replay_pending_deliveries

        replay_pending_deliveries(DATA_DIR)
    except Exception:
        log.debug("Boot replay of pending terminal deliveries failed", exc_info=True)


def _prune_delegated_snapshots(stop_event: Any = None) -> None:
    """C1 delegated execution snapshots: GC cross-checked against custody. A snapshot
    stays while its run is open/undisposed OR a pending invocation names it. Closed
    snapshots go only once their owning task is proven terminal and not live (including
    lineage processes); a provisional snapshot can precede the start request. Custody
    is re-read before each removal. Fail-soft like every step of the copy-retirement pass.

    FAIL-CLOSED on an unreadable custody log (CR1-1): the keep-set replays the
    custody rows and ``_iter_rows`` swallows its own OSError, so an unreadable log
    would replay as "no open runs", empty the keep-set and destroy every live
    snapshot with the child's only copy of its work. GC deletes only over PROVEN
    settled && patch_disposed; an UNKNOWN custody state skips the prune, loudly. So does an
    owed obligations rebuild: a custody row that landed while its set could not be updated
    is missing from the set until the next start merges it."""
    try:
        from ouroboros import delegate_custody as _delegate_custody
        from ouroboros import subagent_worktrees as _snap_worktrees
        from supervisor.state import append_jsonl

        reason = "custody_log_unreadable" if _delegate_custody.custody_log_unreadable(DATA_DIR) else ""
        if reason:
            log.warning("Delegated snapshot prune SKIPPED (%s): open snapshots are unknowable (fail-closed)", reason)
            if not append_jsonl(DATA_DIR / "logs" / "events.jsonl", {
                "ts": utc_now_iso(),
                "type": "delegated_snapshot_prune_skipped",
                "reason": reason,
            }):
                # CR2-2: the log is unwritable too — the promised durable row
                # could not land. Escalate loudly; the skip itself already
                # protects the open snapshots, so this stays fail-soft.
                log.error(
                    "Delegated snapshot prune skip could NOT be recorded durably: "
                    "the delegated_snapshot_prune_skipped row was not written "
                    "(custody event log unwritable). Open snapshots remain "
                    "protected by the skip itself.")
            return
        snapshot_report = _snap_worktrees.prune_execution_snapshots(
            _delegate_custody.open_snapshot_ids(DATA_DIR), stop=lambda: _stop_requested(stop_event))
        from ouroboros.copy_environments import prune_environments
        from supervisor.queue import task_settlement_liveness

        _prune_event("copy_environment_prune", ("removed", "errors"), report=prune_environments(
            DATA_DIR, task_settlement_liveness, stop=lambda: _stop_requested(stop_event)))
        _prune_event("delegated_snapshot_prune", ("removed",), report=snapshot_report)
    except Exception:
        log.debug("Delegated execution snapshot prune failed", exc_info=True)


def _run_periodic_reconcile_sweep(marker: list, stop_event: Any = None, latch: Any = None) -> None:
    """Off-loop 300 s heal of addressed work (orphans, preparations, the project registry, review
    collection, late reviews) and the age-only retirers (``_run_reconcile_prunes``), then the
    drive-custody pass (bounded settlement under the queue lock), then the maintenance dispatcher
    (history-sized jobs run in its child, never here).
    The marker is stamped when the pass ENDS, before its latch opens; the 20 s cancel cadence
    never waits on any walk and a slow pass never restarts (issue #1230). The generation token
    is asked before every step and, by the mutation owners, again before each publication commits."""
    try:
        _periodic_zombie_reconcile(stop_event=stop_event)
        if not _stop_requested(stop_event):
            from supervisor.workspace_preparation import recover_interrupted_preparations
            recover_interrupted_preparations(DATA_DIR, stop=lambda: _stop_requested(stop_event))
        if not _stop_requested(stop_event):
            _run_reconcile_prunes(stop_event)
        if _stop_requested(stop_event):
            return
        from ouroboros.late_review_marks import replay_owed_late_reviews
        from ouroboros.review_operation import retire_dead_review_pointers_softly

        # This process's closed operations retry a failed final pointer; a dead controller's open one goes.
        retire_dead_review_pointers_softly(DATA_DIR, stop=lambda: _stop_requested(stop_event))
        replay_owed_late_reviews(DATA_DIR, stop=lambda: _stop_requested(stop_event))  # owed rows, then held paid waves
        if _stop_requested(stop_event):
            return
        try:
            _run_drive_custody_pass(stop_event)
        except Exception as exc:  # the drive retirer's own fact; the sweep step still records its failure
            _retirer_threw("drive_settlement", "Drive custody pass failed", exc)
            raise
        if not _stop_requested(stop_event):  # history-sized named jobs: the maintenance children, never here
            from ouroboros.maintenance import child
            child.request(retry=True)  # the lanes owe a look; trash retries unchanged entries atomically
            _tick_maintenance_child()
        _step_recovered("reconcile_sweep")
    except Exception:
        _step_failed("reconcile_sweep", "Periodic %s failed")
    finally:
        marker[0] = time.time()
        (latch or _RECONCILE_SWEEP_LOCK).release()


def _tick_maintenance_child() -> None:
    """The maintenance dispatcher: reserve each owed lane's child slot (``ouroboros/maintenance.py``); a lane's
    thread reads the job facts and spawns its child only when one is due. No argument: the supervisor's patched
    stand-ins and the cost contract call it bare, and a lane no producer asked for reserves no look."""
    from ouroboros.config import REPO_DIR
    from ouroboros.server_boot import maintenance_lanes

    maintenance_lanes().tick(pathlib.Path(DATA_DIR), pathlib.Path(REPO_DIR), owed_only=True)


class HostDuty(NamedTuple):
    """One recurring pass the supervisor tick starts off-loop: its journal name (``host_duty_stall``),
    the single-flight latch the tick takes before starting it (``None``: the pass keeps its own slot)
    and the function that runs ONE pass on the thread the tick starts. Its cadence is the due
    condition beside its start in ``_periodic_supervisor_maintenance``, never a number of its own."""
    name: str
    latch: Optional[threading.Lock]
    run: Callable[..., Any]


# The reconciled duty inventory (ARCHITECTURE §5 "Maintenance and custody", invariant 24): every
# recurring pass ``_periodic_supervisor_maintenance`` starts, with the latch it takes there; the
# 20 s group is dispatched from this table, the others keep their own due conditions above and
# are started under the latch named here. The delegated body's tick
# (``delegate_collection.BodyRuntime``, the lifespan's own thread) and ``maintenance.JOBS`` (the
# child's) are the two other recurring passes of a server process. tests/test_cost_contract.py B7
# drives each of the three families twice over a scale root and requires the second pass to rest;
# tests/test_duty_inventory.py fails when the tick starts a pass this table does not name, or a
# row here names a pass the tick never starts. The serving lifespan's own 6 h update-check
# thread (``server_boot.update_check_cadence``) is started outside this tick and carries its
# checks in ``tests/test_update_check_duty.py``.
HOST_DUTIES: Tuple[HostDuty, ...] = (
    HostDuty("cancel_intent_sweep", _CANCEL_INTENT_SWEEP_LOCK, _run_terminal_duty),
    HostDuty("terminal_delivery_replay", _DELIVERY_SWEEP_LOCK, _run_terminal_duty),
    HostDuty("question_delivery_replay", _QUESTION_SWEEP_LOCK, _run_terminal_duty),
    HostDuty("pause_notice_replay", _PAUSE_NOTICE_SWEEP_LOCK, _run_terminal_duty),
    HostDuty("abandoned_usage_reconciliation", _USAGE_SWEEP_LOCK, _run_terminal_duty),
    HostDuty("post_task_synthesis_recovery", _SYNTHESIS_SWEEP_LOCK, _run_terminal_duty),
    HostDuty("wal_checkpoint_look", _WAL_CHECKPOINT_LOOK_LOCK, _run_terminal_duty),
    HostDuty("stay_awake", _STAY_AWAKE_LOCK, _run_terminal_duty),
    HostDuty("held_continuation_recheck", _CONTINUATION_SWEEP_LOCK, _run_terminal_duty),
    HostDuty("archive_recovery", _ARCHIVE_RECOVERY_SWEEP_LOCK, _run_terminal_duty),
    HostDuty("owner_pause_settlement", _OWNER_PAUSE_SWEEP_LOCK, _run_terminal_duty),
    HostDuty("cold-custody", _COLD_CUSTODY_SWEEP_LOCK, _run_cold_custody),
    HostDuty("custody-maintenance", _CUSTODY_SWEEP_LOCK, _run_periodic_custody_sweep),
    HostDuty("reconcile-maintenance", _RECONCILE_SWEEP_LOCK, _run_periodic_reconcile_sweep),
    HostDuty("maintenance-child", None, _tick_maintenance_child),
    HostDuty("schedule-admission", _SCHEDULE_SWEEP_LOCK, _run_schedule_duty),
    HostDuty("subscription-census", _CENSUS_SWEEP_LOCK, _run_census_duty),
    HostDuty(display_projections.DUTY_NAME, display_projections.LATCH, display_projections.project),
    HostDuty("schedule-watch", schedule_watch.LATCH, schedule_watch.run_duty),
    *(HostDuty(name, latch, _run_terminal_duty) for name, latch in _COPY_RETIREMENT_LOCKS.items()),
)
TWENTY_SECOND_DUTIES = HOST_DUTIES[:8]  # the one cadence stamped by _LAST_CANCEL_INTENT_SWEEP


def host_duty(name: str) -> HostDuty:
    return next(duty for duty in HOST_DUTIES if duty.name == name)


SETTLEMENT_VERDICTS = "drive_settlement_verdicts"  # meta: each retained drive's verdict with its basis (task_custody)


def settlement_verdicts(root: pathlib.Path) -> Dict[str, Any]:
    """The retained drives' durable verdicts (``task_custody.rested_verdict``): decoded by a settlement lap
    that walks, never by a pass whose layouts rest."""
    from ouroboros import store

    with store.open_store(root, write=False) as txn:
        value = txn.meta(SETTLEMENT_VERDICTS)
    return {key: dict(item) for key, item in value.items() if isinstance(item, dict)} if isinstance(value, dict) else {}


def _young_counted(report: Dict[str, Any]) -> Dict[str, Any]:
    """A layout's prune report as the pass's event carries it: a copy with every field as returned, except that
    the drives still inside the retention term (the rule, not a hold) leave ``skipped`` for
    ``younger_than_retention_count``, so the row no longer grows with every young drive on every pass (#3237)."""
    out = {**report, "younger_than_retention_count": 0}
    if isinstance(report.get("skipped"), list):
        out["skipped"] = [item for item in report["skipped"] if item.get("reason") != "younger_than_retention"]
        out["younger_than_retention_count"] = len(report["skipped"]) - len(out["skipped"])
    return out


def _run_drive_custody_pass(stop_event: Any = None) -> None:
    """The settled canonical mailboxes the loop thread's seam left (unread inputs to carry),
    then settle terminal child and direct drives past retention (consider cancelled helpers early)
    through ``task_custody.settle_child_drive`` with the supervisor's probe and
    ownership interlock, at most ``DRIVE_SETTLEMENTS_PER_PASS`` attempts per layout and
    pass, continuing from the previous pass's cursor; crashed-settlement staging is swept
    first. Off the loop thread: each settlement may copy and hash a child store. It stays in
    the server: the queue lock and the liveness probe are this process's. The cursor and each
    layout's rest (``drive_pruning.layout_basis``: the layout directory, the terminal-write counter,
    the server generation, the retention setting, the release, plus the earliest retention instant
    of a drive left young) are the ``drive_settlement`` job row; the verdicts of retained drives are
    the ``drive_settlement_verdicts`` meta row, decoded only by a lap that walks. Both are written
    only when they move, so a restart neither restarts the lap nor re-hashes an unchanged retained
    drive, a layout whose inputs stand is not even listed, a task completing elsewhere costs one
    indexed read of the rows written terminal since, and a new drive its creator published
    (``drive_pruning.record_drive_arrival``) one look at that drive, its row forgotten here. A drive
    kept because its custody is not proven is material evidence in the event. The moved drives'
    deletion and the pending child-ref promotions are the maintenance child's jobs."""
    from ouroboros import maintenance_jobs, store
    from ouroboros.headless import (DRIVE_SETTLEMENTS_PER_PASS, HEADLESS_TASKS_DIR, TASK_DRIVES_DIR,
                                    prune_headless_task_drives, prune_task_drives)
    from ouroboros.owner_mailbox import sweep_settled_owner_mailboxes
    from supervisor.message_bus import try_get_bridge  # #5099: a receipt this sweep moves reaches open surfaces live
    from ouroboros.drive_pruning import forget_arrivals
    from ouroboros.task_custody import sweep_custody_leftovers
    from supervisor.queue import task_settlement_interlock, task_settlement_liveness

    def stop() -> bool:
        return _stop_requested(stop_event)

    root = pathlib.Path(DATA_DIR)
    sweep_custody_leftovers(root)
    # Canonical mailboxes the loop thread's seam left because unread rows carry inputs to
    # verify or copy: carried and unlinked here, off the loop thread; this process serves the queue, so its live bus
    # carries each receipt the sweep moves (a process without one passes none and stays durable only).
    mailboxes = sweep_settled_owner_mailboxes(root, stop=stop, bridge=try_get_bridge())
    row = maintenance_jobs.job(root, "drive_settlement") or {}
    cursors = {key: str(value or "") for key, value in (row.get("cursor") or {}).items()}
    rests = {key: dict(value) for key, value in (row.get("rest") or {}).items() if isinstance(value, dict)}
    before = json.dumps([cursors, rests], sort_keys=True)
    legacy = row.get("retained")  # an older body kept the verdicts on this row: they move to their own once
    loaded: Dict[str, Any] = {"map": dict(legacy), "before": ""} if isinstance(legacy, dict) else {}

    def rested() -> Dict[str, Any]:
        if "map" not in loaded:
            loaded["map"] = settlement_verdicts(root)
            loaded["before"] = json.dumps(loaded["map"], sort_keys=True)
        return loaded["map"]

    reports, looked = {}, {}
    layouts = (("headless", prune_headless_task_drives, HEADLESS_TASKS_DIR), ("direct", prune_task_drives, TASK_DRIVES_DIR))
    for key, prune, base in layouts:
        if stop():
            return
        reports[key] = prune(root, live=task_settlement_liveness, guard=lambda: task_settlement_interlock(stop=stop),
                             stop=stop, budget=DRIVE_SETTLEMENTS_PER_PASS, after=cursors.get(key, ""), rested=rested,
                             rest=rests.setdefault(key, {}))
        cursors[key] = str(reports[key].get("cursor") or "")
        looked[base.name] = list(reports[key].get("arrivals") or ())
    moved_map = "map" in loaded and json.dumps(loaded["map"], sort_keys=True) != loaded["before"]
    moved_row = json.dumps([cursors, rests], sort_keys=True) != before or "retained" in row
    if moved_map or moved_row or any(looked.values()):
        with store.open_store(root, write=True) as txn:  # one transaction: the lap's facts and its verdicts move together
            if moved_map:
                txn.set_meta(SETTLEMENT_VERDICTS, loaded["map"])
            if "retained" in row:
                maintenance_jobs.forget_in(txn, "drive_settlement", "retained")
            maintenance_jobs.record_in(txn, "drive_settlement", cursor=cursors, rest=rests)
            for base_name, task_ids in looked.items():
                forget_arrivals(txn, base_name, task_ids)  # the published drives this lap looked at
    # What the pass holds, as facts: every retained drive's durable verdict (the decoded map) and this pass's
    # transient and not-yet-terminal skips; the term's wait and a rested verdict are not holds. A pass that
    # decoded no verdicts (both layouts at rest, or nothing reached) and moved nothing writes nothing; one that
    # is evidence all the same reads the verdicts first, so what it reports holding is never a part of them.
    released = sum(len(report.get("pruned") or ()) for report in reports.values())
    errors = [f"{row.get('task_id')}: {row.get('error')}" for report in reports.values() for row in report.get("errors") or ()]
    if "map" in loaded or released or errors or mailboxes.get("removed") or "last_error" in row:
        holds = maintenance_jobs.Holds()
        for task_id, verdict in sorted(rested().items()):
            holds.note(verdict.get("reason") or "other", task_id)
        for report in reports.values():
            for skipped in report.get("skipped") or ():
                task_id = skipped.get("task_id")
                if task_id in loaded["map"]:
                    continue  # record_rest already put this drive in the durable map this pass
                if skipped.get("reason") not in ("younger_than_retention", "custody_unchanged"):
                    holds.note(skipped.get("reason"), task_id)
        maintenance_jobs.record_pass(root, "drive_settlement", {**maintenance_jobs.pass_report(released, holds, errors),
                                                                "headless": _young_counted(reports["headless"]),
                                                                "direct": _young_counted(reports["direct"]),
                                                                "mailboxes": mailboxes}, event="headless_task_drive_prune")


def _periodic_zombie_reconcile(*, stop_event: Any = None) -> None:
    """Heal zombie 'running' records on a supervisor cadence. A worker that died
    mid-review (crash / SIGKILL / manual stop) leaves ``review_job.json`` at running
    until the next boot reconcile (``GET /api/extensions`` is a passive read and
    heals nothing); the same death leaves the current task-store record at
    running. Both reconciles are liveness-gated (pid-dead / queue-empty + worker-boot
    evidence), so a live review or task is never touched. Off the loop thread, so
    ``stop_event`` (the generation token) is re-read before every step."""
    if _stop_requested(stop_event):
        return
    try:
        from ouroboros.skill_review_runner import reconcile_stale_review_jobs
        reconcile_stale_review_jobs(DATA_DIR)
    except Exception:
        log.debug("Periodic skill review-job reconcile failed", exc_info=True)
    if _stop_requested(stop_event):
        return
    try:
        from ouroboros.task_status import reconcile_orphaned_running_tasks

        expired_quizzes: list = []
        reconcile_orphaned_running_tasks(
            DATA_DIR, exclude_task_ids=queue_owned_task_ids(), expired_quizzes=expired_quizzes, boot=False,
            write_guard=lambda task_id: orphan_reconcile_write_guard(task_id, stop_event=stop_event),
        )
        _publish_expired_quiz_frames(expired_quizzes)
    except Exception:
        log.debug("Periodic orphaned running-task reconcile failed", exc_info=True)
    if _stop_requested(stop_event):
        return
    try:
        from ouroboros.projects_registry import reconcile_projects
        reconcile_projects(DATA_DIR)
    except Exception:
        log.debug("Project registry reconcile failed", exc_info=True)
    if not _stop_requested(stop_event):
        _resume_interrupted_project_deletions()


def _resume_interrupted_project_deletions() -> None:
    try:
        from supervisor.task_lifecycle import resume_project_deletions

        resume_project_deletions(DATA_DIR)
    except Exception:
        log.debug("Project deletion recovery failed", exc_info=True)


def _publish_expired_quiz_frames(expired: list) -> None:
    """Tell already-rendered cards that a healed terminal expired their question:
    the same frame the task-done seam sends, from the supervisor-side healer that
    writes terminals off that seam (the packaged shell, mini app and phone have no
    reload affordance). Fail-soft: the durable projection is right without it."""
    if not expired:
        return
    try:
        from supervisor.message_bus import get_bridge

        bridge = get_bridge()
        for task_id, quiz_id in expired:
            bridge.send_quiz_state(str(quiz_id), str(task_id), "expired_terminal")
    except Exception:
        log.debug("Expired-quiz frames after orphan reconcile were not sent", exc_info=True)


def _startup_live_task_ids(drive_root: pathlib.Path, *, include_pending: bool = False, saved=None) -> set[str]:
    """Existing queue/direct/post-task owners; recovery also preserves pending work."""
    from ouroboros.post_task_checkpoint import POST_TASK_SYNTHESIS_INFLIGHT, POST_TASK_SYNTHESIS_LOCK
    from supervisor import queue, workers
    from supervisor.active_activity import get_direct_activity_registry
    from ouroboros.sleep_custody import accepted_owner_ids

    with queue._queue_lock:
        ids = set(queue.RUNNING)
        if include_pending:
            ids.update(str(task.get("id") or "") for task in queue.PENDING)
        ids.update(w.busy_task_id for w in workers.WORKERS.values() if w.busy_task_id)
    ids.update(row["activity_id"] for row in get_direct_activity_registry().snapshot())
    ids.update(accepted_owner_ids(queue))
    root = str(pathlib.Path(drive_root).resolve(strict=False))
    with POST_TASK_SYNTHESIS_LOCK:
        ids.update(task_id for (path, task_id) in POST_TASK_SYNTHESIS_INFLIGHT if path == root)
    if include_pending:
        # No-provider startup has not restored PENDING. The saved continuation
        # remains owned by queue restore, never by file/post-task recovery.
        if saved is None:
            from ouroboros.task_status import _load_queue_snapshot

            snapshot = _load_queue_snapshot(pathlib.Path(drive_root))
            if snapshot.get("_snapshot_invalid"):
                raise ValueError("startup pending ownership is unreadable")
            saved = [row["task"] for row in snapshot.get("pending", [])
                     if isinstance(row, dict) and isinstance(row.get("task"), dict)]
        ids.update(str(task.get("id") or "") for task in saved if task.get("_owner_wait_resume"))
        ids.update(accepted_owner_ids(queue, direct=saved))
    return ids - {""}


def _startup_worker_pids(drive_root: pathlib.Path) -> set[int] | None:
    """Capture prior worker ownership from the process ledger before spawn.

    These observations only defer recovery; they grant no signal authority. An
    unconfirmed survivor or unreadable record never proves safe file capture.
    """
    from ouroboros.process_custody import _read_ledger_strict
    try:
        readable, entries = _read_ledger_strict(pathlib.Path(drive_root))
        if not readable:
            return None
        pids = {int(row["pid"]) for row in entries if str(row.get("purpose") or "").startswith("worker:")}
        return pids - {0, os.getpid()}
    except (OSError, ValueError, TypeError, KeyError):
        log.warning("Startup worker ownership is unreadable; file recovery is deferred", exc_info=True)
        return None


def _recover_terminal_task_files(drive_root: pathlib.Path, protected: set[str]) -> dict:
    from ouroboros.startup_task_files import recover_terminal_task_files
    return recover_terminal_task_files(drive_root, protected)


def _run_startup_task_recovery(
    drive_root: pathlib.Path, repo_dir: pathlib.Path, *, skip_live_data: bool,
    prior_worker_pids: set[int] | None = None,
    providerless_hold: Optional[Callable[[], bool]] = None,
) -> dict:
    """File recovery precedes the orphan reconcile and the caller's actual prune.

    Provider boot calls this from the supervisor, after process custody; the
    no-provider lifespan calls it without spawning anything. There is no racing
    lifespan recovery once a supervisor can run. Unknown/live prior ownership, or a
    saved queue the restore would not read as it is (``read_saved_queue``: unreadable,
    an absence not confirmed, damaged or newer) or whose restore raised, defers the
    destructive work, without waiting or resurrecting a model task.
    A completed pass then resumes the replies a restart left owed to linked
    Ouroboroses (``server_boot.resume_peer_replies``); a deferred one leaves them owed.
    """
    report = {"recovered": [], "unresolved": [], "protected": [], "errors": []}
    if skip_live_data:
        return report
    from ouroboros.platform_layer import pid_is_alive
    from ouroboros.store import StoreMigrating
    from ouroboros.store_switch import require_published

    def keep_owed_stops():
        if providerless_hold is not None and providerless_hold():
            from ouroboros.server_boot import start_held_boot_stops

            start_held_boot_stops(drive_root, providerless_hold)

    try:
        boot = require_published(drive_root) or {}  # published before any recovery write (P1)
    except StoreMigrating as exc:
        report["errors"].append("store_not_published")
        log.warning("Startup task recovery deferred: %s", exc)
        return report
    if prior_worker_pids is None or any(pid_is_alive(pid) for pid in prior_worker_pids):
        report["errors"].append("prior_worker_ownership_unconfirmed")
        log.warning("Startup file/task recovery deferred: prior worker ownership is unconfirmed")
        keep_owed_stops()
        return report
    report["prior_workers_ended"] = True  # the one positive answer; an early return above leaves it unknown
    try:
        from ouroboros.queue_observation import read_saved_queue
        from supervisor.queue_snapshot import _RESTORE_FAILED, QUEUE_SNAPSHOT_SCHEMA_VERSION
        found = read_saved_queue(drive_root, schema_version=QUEUE_SNAPSHOT_SCHEMA_VERSION, with_liveness=False)
        key = str(pathlib.Path(drive_root, "state", "queue_snapshot.json").absolute())
        if found.status not in {"ok", "missing"} or key in _RESTORE_FAILED:
            raise RuntimeError("saved task queue undecided")  # nothing is reconciled against a queue not read (#5136)
        saved = [row["task"] for row in found.document.get("pending", [])
                 if isinstance(row, dict) and isinstance(row.get("task"), dict)]
        _reconcile_cold_custody(drive_root, saved=saved)
        from supervisor.workspace_preparation import recover_interrupted_preparations
        preparations = recover_interrupted_preparations(drive_root, stop=_stop_requested)
        protected = _startup_live_task_ids(drive_root, include_pending=True, saved=saved)
    except Exception as exc:
        report["errors"].append(f"startup_ownership_unconfirmed: {type(exc).__name__}")
        log.warning("Startup task recovery deferred: live/pending ownership is unreadable", exc_info=True)
        keep_owed_stops()  # a providerless start has neither SavedQueueWait nor an immediate custody tick
        return report
    intent_errors = []
    try:  # its own step: an unsettled new-work intent is no reason to skip the file recovery below
        from ouroboros.gateway.routing_decision import reconcile_picker_intents  # also gives back their cards
        reconcile_picker_intents(drive_root, protected=protected)
    except Exception:
        intent_errors.append("promotion_intent_reconcile_failed")
        log.warning("Startup new-work intent reconciliation deferred", exc_info=True)
    report = {**_recover_terminal_task_files(drive_root, protected), "prior_workers_ended": True}
    report["unresolved"].extend(preparations["retained"] + preparations["uncertain"])
    report["errors"].extend(f"preparation:{item}" for item in preparations["errors"])
    report["errors"].extend(intent_errors)
    boot_report = boot.get("report") or {}
    if boot_report.get("cancel_latch_recheck_error"):
        report["errors"].append("cancel_latch_recheck_deferred")  # a new latch hold might not have been recorded
    if (boot_report.get("question_publications") or {}).get("error"):
        report["errors"].append("question_publications_deferred")  # a new question hold might not have committed
    excluded = protected | set(report["unresolved"])
    if report["errors"]:
        log.warning("Startup task file recovery has gaps: %s", report)
    if "*" in excluded:
        return report  # Directory enumeration could not identify the unsafe rows.
    try:
        from ouroboros.task_status import reconcile_orphaned_running_tasks

        expired_quizzes: list = []
        reconcile_orphaned_running_tasks(
            drive_root, exclude_task_ids=excluded, expired_quizzes=expired_quizzes,
            write_guard=orphan_reconcile_write_guard,
        )
        _publish_expired_quiz_frames(expired_quizzes)
    except Exception:
        report["errors"].append("orphan_recovery_failed")
        log.warning("Orphaned running-task reconciliation at startup failed", exc_info=True)
    try:
        from ouroboros.agent_task_pipeline import recover_pending_root_post_task_synthesis

        recover_pending_root_post_task_synthesis(drive_root, repo_dir, exclude_task_ids=excluded)
    except Exception:
        report["errors"].append("synthesis_recovery_failed")
        log.warning("Root post-task synthesis recovery at startup failed", exc_info=True)
    from ouroboros.startup_task_files import recheck_recovery_gaps
    recheck_recovery_gaps(drive_root, report, log=log)
    from ouroboros.server_boot import resume_peer_replies

    resume_peer_replies(drive_root)  # their producers are reconciled above
    return report
