"""Activity observations and explicit time bounds of running work.

A task is judged on its own progress AND on its subtree's - a coordinator whose
children are working is not idle - then against the idle window, its explicit
deadline and the execution ceiling (the narrower of the global ceiling and the task's
``execution_timeout_sec``). Unknown silence requests attention, never teardown.
Only explicit hard bounds enter the off-loop reaper under the queue lock.

An explicit calendar deadline also expires a never-started PENDING row (owner choice,
#939): the row is marked under Q and settled by the same reaper without a model start;
ordinary resource holds do not erase it. Stop, saved terminals, owner Pause and
unconfirmed continuations keep their custody. Queue age and the execution duration never create one.

The supervisor tick enters through ``enforce_due_task_timeouts``: a pass runs when a hard clock (a
deadline, a ceiling, a grace) falls due or the live membership changed, else on the body's own cadence,
which bounds how late silence attention and a changed setting are seen. Neither of those ends any work. One
pass indexes every tree's live members once (``_tree_activity``), never a scan per running row.
"""

from __future__ import annotations

import logging
import pathlib
import time
import uuid
from typing import Any, Dict, NamedTuple, Optional

from ouroboros.config import BODY_MAINTENANCE_INTERVAL_SEC
from ouroboros.deadline_utils import activity_clock
from supervisor.cognitive_operations import _active_operation_progressing
from ouroboros.model_wait import execution_elapsed_seconds, record_execution_close
from ouroboros.runtime_limits import resolve_task_execution_timeout_sec
from supervisor.task_model_wait import model_waiting
from supervisor.task_reaper import (
    resolve_grace_episode_for_spared_task as _resolve_grace_episode_for_spared_task,
)


def _queue():
    """The parent module, read at call time.

    The queue owns PENDING/RUNNING, the drive root, the liveness settings and
    the lock that guards them, and ``init``/``init_queue_refs`` REBIND those
    names. Reading them through the module is what keeps one binding: a
    from-import here would freeze the value this module saw at import time
    (the owner-approved D18/D33 mechanical exception).
    """
    from supervisor import queue

    return queue


log = logging.getLogger(__name__)

_PendingIdleInputs = set[str] | frozenset[str] | tuple[set[str], list[dict[str, Any]]] | None

# Reaper reservations for expired pending rows, keyed by row identity. The row's
# ``_terminalization_retry`` marker stays the durable custody; a lost reservation
# is re-made by the next timeout tick or assignment pass.
_pending_deadline_jobs: Dict[int, Dict[str, Any]] = {}

# The supervisor's timeout rails in priority order: the typed ``terminal_reason``
# the reaper stamps as the task_done ``reason_code`` and the ``task_incident`` key.
# ``project_dialogue.TASK_CAUSE_PHRASES`` carries one owner sentence per member;
# the code itself never reaches a chat.
REASON_ABSOLUTE_CEILING, REASON_DEADLINE, REASON_IDLE_TIMEOUT = TIMEOUT_TERMINAL_REASONS = (
    "absolute_ceiling", "deadline", "idle_timeout",
)


def _task_deadline_ts(task: Dict[str, Any], *, missing: float = 0.0) -> float:
    from ouroboros.deadline_utils import task_deadline

    deadline = task_deadline(task)
    return deadline.timestamp() if deadline is not None else missing


def _task_drive_for_task(task: Dict[str, Any], task_id: str, *, canonical: Any = None) -> pathlib.Path:
    """Active drive of a running task (child drive for forked/workspace tasks,
    canonical otherwise) — where its mailbox and observability actually live.
    Resolution mirrors forward_to_worker: task fields, then the result's typed
    drive columns (no body is decoded for one field). ``canonical``: the data root,
    for a reader in a process without the queue (a worker's focus)."""
    task = task if isinstance(task, dict) else {}
    root = pathlib.Path(canonical if canonical is not None else _queue().DRIVE_ROOT)
    child = str(task.get("child_drive_root") or task.get("drive_root") or "").strip()
    if not child:
        try:
            from ouroboros.task_store import task_drive_status
            child = task_drive_status(root, [str(task_id)]).get(str(task_id), ("", ""))[1]
        except Exception:
            child = ""
    return pathlib.Path(child) if child else root


# Memory only, read for one skip: the live membership the last pass finished over and the next
# instant any hard clock of it can fall due (never later than the body's cadence from that pass).
_clocks: Dict[str, Any] = {"due": 0.0, "members": None}


def _live_members() -> tuple:
    """Whether the live rows can have changed, without visiting one: no clock of a row nobody has judged yet
    is known. Every change of either queue marks it (``queue_publication.queue_revision``: one bump under Q),
    and the sizes also catch a row added or removed before its caller marked; a quiet tick reads four values."""
    from supervisor.queue_publication import queue_revision

    q = _queue()
    return (q.DRIVE_ROOT, queue_revision(), len(q.RUNNING), len(q.PENDING))


def enforce_due_task_timeouts(read_pending_events: Any) -> None:
    """The supervisor tick's entry: the full pass only when one of its decisions can have changed.

    Hard clocks are exact (``due``). Progress only postpones them, so an event needs no pass of its
    own; what an event can bring forward (a lease cut short, a call that ended) can only request
    attention, within the cadence. A clock set back is not trusted to mean "not yet".
    ``read_pending_events`` runs only when a pass does, using the same idle window as the locked consumer.
    """
    q = _queue()
    if not q.RUNNING and not q.PENDING:
        return
    now = time.time()
    if (_clocks["members"] == _live_members()
            and now < _clocks["due"] <= now + BODY_MAINTENANCE_INTERVAL_SEC):
        return
    idle_timeout = float(q.get_task_idle_timeout_sec())
    enforce_task_timeouts(pending_events=read_pending_events(max_age=idle_timeout), idle_timeout=idle_timeout)


def enforce_task_timeouts(*, pending_events: _PendingIdleInputs = frozenset(), idle_timeout: float | None = None) -> None:
    """Expire explicit pending calendar deadlines, then enforce running-task rails.

    Holds the queue lock for the whole pass: RUNNING pops and worker respawn
    decisions raced with HTTP cancel handlers (double respawn → orphaned
    worker; wrong-task dequeue). The RLock keeps nested respawn/assign calls
    re-entrant. The server supplies its pending event snapshot (None means
    unreadable) from outside Q. A set alone names lifecycle inputs. Dated progress
    is validated against RUNNING under Q. Neither class defers hard bounds.
    """
    # Avoid circular dependency during module load.
    from supervisor import workers

    if not _queue().RUNNING and not _queue().PENDING:
        return
    now, activity_at = activity_clock(time.time)
    st = _queue().load_state()
    owner_chat_id = int(st.get("owner_chat_id") or 0)

    with _queue()._queue_lock:
        due = _queue()._expire_pending_deadlines_locked(workers, now)
        if _queue().RUNNING:
            due = min(due, _queue()._enforce_task_timeouts_locked(workers, now, owner_chat_id, st,
                                                                  pending_events=pending_events, idle_timeout=idle_timeout,
                                                                  activity_at=activity_at))
        _clocks.update(due=due, members=_live_members())


def _pending_continuation(task: Dict[str, Any]) -> str:
    """The carrier the loop resumes (``task_admission.governing_continuation``), else an assisted update.

    An exact pause can retain an older working carrier after that recovery started."""
    from supervisor.task_admission import governing_continuation

    governing = governing_continuation(task)
    if governing:
        return {"owner_wait": "_owner_wait_resume", "exact_pause": "_budget_pause_resume",
                "working": "_working_recovery"}[governing]
    return "_managed_update_resume" if task.get("_managed_update_resume") is not None else ""


def _deadline_launch_claim(stored: dict) -> dict:
    return {key: stored[key] for key in ("task_id", "status", "task_attempt", "execution_owner",
                                        "admitted_dispatch", "admitted_dispatch_attempt") if key in stored}


def deadline_marker(task: dict) -> Optional[dict]:
    marker = task.get("_terminalization_retry")
    return marker if isinstance(marker, dict) and marker.get("trigger") == REASON_DEADLINE else None


def retry_assignment(task: dict) -> int | None:
    """The previous worker's assignment retained on a pooled same-id retry, even before its first save."""
    from ouroboros.terminal_time import execution_owner_attempt

    owner = task.get("_execution_owner")
    previous = execution_owner_attempt(task.get("id"), owner)
    if (previous and owner.get("kind") == "pooled" and task.get("admitted_dispatch") == "possible"
            and task.get("_attempt") == previous + 1):
        return previous
    return None


def retry_deadline(task: dict) -> bool:
    """The reaper owns a queued retry's expiry, whether or not launch preparation began.

    An ordinary shutdown hold would invalidate the continuation it must check.
    Leave existing stops and pauses in place. This marker never permits a start.
    """
    marker = deadline_marker(task)
    if not marker or marker.get("status") != "failed" or task.get("_budget_pause") or task.get("_seed_return"):
        return False
    selected = _pending_continuation(task)
    if selected:
        return selected == "_working_recovery" and bool(task[selected])
    return retry_assignment(task) is not None


def _retain_unsubmitted_deadline(task: dict, before: dict, *, unmirrored: bool = False) -> bool:
    """Under Q, from the launch owner before put or its witness after claim release.

    Preserve this working successor's known non-handoff on the existing retry
    marker. Its monotonic possible claim stays intact; another owner or source
    cannot inherit the fact. Unknown remote effects/cost are still unknown.
    With no RUNNING mirror, the reaper reads back the expected claim. If the
    write did not answer, only its unchanged predecessor can use the old grant.
    Lending to an existing deadline owner supplies evidence, not a new decision.
    """
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import execution_owner_record
    from supervisor import workers

    q, task_id = _queue(), str(task.get("id") or "")
    root = pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT)
    attempt = before["task_attempt"]
    marker = deadline_marker(task)
    if ((task.get("_terminalization_retry") and marker is None) or before["task_id"] != task_id
            or not before.get("dispatch_mark") or task.get("_attempt") != attempt
            or _pending_continuation(task) != "_working_recovery"
            or task.get("_working_recovery") != before["source"]):
        return False
    claimed = {**before["claim"], "admitted_dispatch": "possible", "admitted_dispatch_attempt": attempt}
    if unmirrored:
        data_root, claim = before["data_root"], claimed
    else:
        data_root = str(root.resolve())
        stored = load_task_result(root, task_id, strict=True) or {}
        if before.get("dispatch_mark") != stored.get("admitted_dispatch_mark"):
            return False
        claim = _deadline_launch_claim(stored)
        owner = execution_owner_record(root, task, "pooled")
        if claim not in (claimed, {**claimed, "status": "running", "task_attempt": attempt, "execution_owner": owner}):
            return False
    from supervisor.queue_publication import mark_dirty_locked

    proof = {"task_id": task_id, "task_attempt": attempt, "source": before["source"],
             "data_root": data_root, "claim": claim, "dispatch_mark": before["dispatch_mark"]}
    if unmirrored and "prior_mark" in before:
        proof["prior"] = {**before["claim"], "admitted_dispatch_mark": before["prior_mark"]}
    if marker is not None:
        if "unsubmitted_launch" in marker:
            return marker["unsubmitted_launch"] == proof
        marker["unsubmitted_launch"] = proof  # its queued job owns this exact marker
        mark_dirty_locked("pending_deadline_unsubmitted")
        return True
    retry = workers._make_terminalization_retry_task(
        task, task_id, status="failed", trigger=REASON_DEADLINE,
        reason="The explicit task deadline elapsed before worker dispatch.")
    retry["_terminalization_retry"]["unsubmitted_launch"] = proof
    from ouroboros.store import acquisition_budget

    # Proof of no put does not select a work item. A new expiry must pass the
    # same control and continuation checks as any other pending deadline.
    with acquisition_budget(0):
        if not pending_deadline_expirable(retry):
            return False
    task.update(retry)
    if unmirrored:  # the next timeout pass submits it after the slot is released
        mark_dirty_locked("pending_deadline_unsubmitted")
    else:
        q.persist_queue_snapshot(reason="pending_deadline_unsubmitted")
        _queue_pending_deadline(task)
    return True


def _yield_deadline_to_pause(task: dict, stored: dict) -> None:
    """Under Q, release a working recovery's uncommitted expiry to a newer park."""
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, STATUS_CANCEL_REQUESTED
    from ouroboros.work_stop import current_stop, deadline_yields_to_pause, pause_marker
    from supervisor.queue_publication import mark_dirty_locked

    if (not stored.get("status") or stored["status"] in _TRULY_TERMINAL_STATUSES | {STATUS_CANCEL_REQUESTED}
            or _pending_continuation(task) != "_working_recovery" or pause_marker(task).get("exact_continuation")):
        return  # already-written terminal delivery and other custodians keep their marker
    stop = current_stop(task, {"budget": _queue().BUDGET_ROOT_FENCES})
    if deadline_yields_to_pause(stop):
        task.pop("_terminalization_retry")
        mark_dirty_locked("pending_deadline_yielded_to_pause")


def pending_deadline_expirable(task: Dict[str, Any], *, strict: bool = False, why: Optional[list] = None) -> bool:
    """Expire ordinary waits and positively authorized, unstarted continuations.

    The selected continuation must retain its authority; historical carriers
    neither veto it nor grant a fallback. A caller-owned non-put marker binds
    only its own working claim. Pause, unknown facts and a source whose archive
    decision is still owed keep custody; the reaper reads source, claim and
    controls again before settlement. Close offers no park this would expire
    (``expired_park_close._reaper_expires``); ``strict`` lets that reader see an
    unanswered store instead of a refusal.
    ``why`` gets ``"possible_handoff"`` when this occurrence or its matching receipt records a possible handoff.
    A foreign receipt does not decide this row's deadline; the usual independent checks still govern it.
    """
    from types import SimpleNamespace
    from ouroboros.owner_pause import member_fence
    from ouroboros.task_results import load_task_result, _TRULY_TERMINAL_STATUSES, STATUS_CANCEL_REQUESTED
    from supervisor.events_budget import budget_hold_fact, budget_resume_dispatch_allowed
    from ouroboros.work_stop import continuation_refusal, current_stop

    if any(task.get(key) for key in (
        "_prior_terminal_unchecked", "_owner_hold", "_continuation_prepared", "_cancel_intent_authority_hold",
    )) or task.get("_owner_wait_resume") and not isinstance(task["_owner_wait_resume"], dict):
        return False
    pause, hold = task.get("_budget_pause"), budget_hold_fact(task)
    stop = current_stop(task, {"budget": _queue().BUDGET_ROOT_FENCES})
    if continuation_refusal(task) or stop.get("release") == "owner" or stop.get("cause") == "pause":
        return False
    project = task.get("_project_admission_restore_hold")
    if task.get("_budget_pause_hold") and not isinstance(task["_budget_pause_hold"], dict):
        return False
    if pause and (not isinstance(pause, dict) or pause.get("exact_continuation")
                  or pause.get("status") != "paused_before_dispatch"
                  or pause.get("replay_safe") is not True
                  or type(pause.get("physical_calls")) is not int or pause["physical_calls"] != 0):
        return False
    member_stop = current_stop(task)
    if hold is not None and (member_stop.get("cause") not in {"app_stop", "awaiting_selection"}
                             or member_stop.get("door_replaceable") or member_stop.get("release") != "resume"):
        return False
    if project and (not isinstance(project, dict) or project.get("reason") not in (
            "project_routing_fence_lookup_failed", "project_assignment_unproven", "deadline")):
        return False  # an unproven Project still expires; an unconfirmed dispatch keeps its custody
    q, task_id = _queue(), str(task.get("id") or "")
    root_id = str(task.get("root_task_id") or task_id)
    fence = q.BUDGET_ROOT_FENCES.get(root_id) or {}
    if not isinstance(fence, dict) or fence.get("cause") == "owner_pause":
        return False
    result_root = pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT)
    try:
        # The durable Pause precedes its queue latch; an unavailable root is not open.
        if member_fence(SimpleNamespace(task_id=task_id, root_task_id=root_id, budget_drive_root=result_root)):
            return False
        selected = _pending_continuation(task)
        marker = task.get("_terminalization_retry") or {}
        unsubmitted = marker.get("unsubmitted_launch")
        if selected or pause or hold is not None or project or fence or unsubmitted is not None:
            stored = load_task_result(result_root, task_id, strict=True) or {}
            if (stored.get("_owner_hold") or stored.get("admission_outcome") == "never_admitted"
                    or stored.get("status") in _TRULY_TERMINAL_STATUSES | {STATUS_CANCEL_REQUESTED}):
                return False
            matched_launch = False
            if unsubmitted is not None:
                if not (isinstance(unsubmitted, dict) and marker.get("trigger") == REASON_DEADLINE
                        and selected == "_working_recovery" and unsubmitted.get("task_id") == task_id
                        and stored.get("task_id") == task_id and type(task.get("_attempt")) is int
                        and type(unsubmitted.get("task_attempt")) is int
                        and task["_attempt"] == unsubmitted.get("task_attempt")
                        and unsubmitted.get("data_root") == str(result_root.resolve())
                        and unsubmitted.get("source") == task[selected]):
                    return False
                claim = _deadline_launch_claim(stored)
                mark = stored.get("admitted_dispatch_mark")
                matched_launch = (type(stored.get("admitted_dispatch_attempt")) is int
                                  and stored["admitted_dispatch_attempt"] == task["_attempt"]
                                  and unsubmitted.get("dispatch_mark", mark) == mark
                                  and unsubmitted.get("claim") == claim)
                if not matched_launch and unsubmitted.get("prior") != {**claim, "admitted_dispatch_mark": mark}:
                    return False
            if selected:
                from ouroboros.budget_pause import load_budget_pause
                from ouroboros.owner_wait import restore_owner_wait_allowed
                from supervisor.task_admission import _exact_resume_granted, _working_resume_granted, _working_source
                from supervisor.update_merge import assisted_resume_authorizes

                if hold is not None or not isinstance(task[selected], dict) or not task[selected]:
                    return False
                if selected == "_owner_wait_resume":
                    return restore_owner_wait_allowed(result_root, task, strict=True, expiring=True)
                if selected == "_budget_pause_resume":
                    if not (_exact_resume_granted(task, result_root) and budget_resume_dispatch_allowed(q, task)):
                        return False
                    source = load_budget_pause(SimpleNamespace(task_id=task_id, task_attempt=task.get("_attempt") or 1,
                        budget_drive_root=result_root, drive_root=result_root), task[selected])
                    return source["_pause_row"].get("source_ref") == task[selected].get("source_ref")
                if selected == "_working_recovery" and task[selected].get("pending_rolling_sha256"):
                    return False  # its archive duty still owes this source's decision: no payload read under Q, no launch
                if selected == "_working_recovery":
                    return (bool(_working_source(task, result_root)) if matched_launch
                            else _working_resume_granted(task, result_root, existing=stored))
                return assisted_resume_authorizes(task, stored)
            from supervisor.schedule_occurrence import _occurrence_of, first_dispatch_unsent, own_receipt

            occurrence = _occurrence_of(task) or {}
            if occurrence.get("dispatch") == "possible" or own_receipt(task, stored).get("dispatch") == "possible":
                if why is not None:
                    why.append("possible_handoff")
                return False  # a schedule's handoff may have happened: its custody ends it, never its deadline
            if (task.get("admitted_dispatch") == "none" and stored.get("status") == "scheduled"
                    and not stored.get("started_at") and stored.get("admitted_dispatch", "none") == "none"):
                return True
            if task.get("admitted_dispatch") == "none" and first_dispatch_unsent(task):
                return True  # an earlier launcher's Project mark; its receipt proves no handoff
            # With no carrier selected, Project release's exact planned grant (#1500) is the
            # other positive authority, only while its successor attempt was never claimed.
            from ouroboros.delegate_recovery import planned_handoff_resume_allowed

            attempt, marked = task.get("_attempt"), stored.get("admitted_dispatch_attempt")
            observed = stored.get("task_attempt")
            return (type(attempt) is int and type(marked) is int and 0 < marked < attempt
                    and ("task_attempt" not in stored or type(observed) is int and 0 < observed < attempt)
                    and planned_handoff_resume_allowed(q.DRIVE_ROOT, task))
        return True
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):  # a store that cannot answer (StoreError) is not open
        if strict:
            raise
        return False


def _expire_pending_deadlines_locked(workers: Any, now: float) -> float:
    """Hand rows whose explicit calendar deadline passed to non-dispatch custody (#939, owner A).

    Called under Q. Only an explicit ``deadline_at`` (or legacy submit-relative
    ``timeout_sec``) expires a queued row: queue age and ``execution_timeout_sec``
    never create one, and a row without a deadline waits as before. The existing
    ``_terminalization_retry`` marker carries the outcome; an earlier marker keeps
    its own outcome and owner. Settlement and publication run on the reaper.
    Returns the next instant a queued row's deadline falls due, never later than
    the body's cadence from ``now``.
    """
    from supervisor.worker_assignment import _LAUNCH_CLAIM, _lend_unsubmitted_deadline

    changed, expired = False, []
    next_due = now + BODY_MAINTENANCE_INTERVAL_SEC
    for task in _queue().PENDING:
        if not isinstance(task, dict):
            continue
        marker = task.get("_terminalization_retry")
        if marker:
            if isinstance(marker, dict) and marker.get("trigger") == REASON_DEADLINE:
                expired.append(task)
            continue
        deadline = _task_deadline_ts(task)
        if deadline > now:
            next_due = min(next_due, deadline)
        if not deadline or now < deadline:
            continue
        if not task.get(_LAUNCH_CLAIM) and _lend_unsubmitted_deadline(task):
            expired.append(task)
            continue  # a lost slot need not be replaced just to settle this deadline
        if not pending_deadline_expirable(task):
            from supervisor.expired_park_close import observe_due_child
            from supervisor.queue_transitions import budget_pause_fact

            # Unstarted work still expires here (#939); a park it keeps may be Close's: tell its direct parent.
            if task.get("parent_task_id") and budget_pause_fact(task, _queue().BUDGET_ROOT_FENCES):
                observe_due_child(_queue(), task)
            continue
        task.update(workers._make_terminalization_retry_task(
            task, str(task.get("id") or ""), status="failed", trigger=REASON_DEADLINE,
            reason="The explicit task deadline elapsed before worker dispatch.",
        ))
        expired.append(task)
        changed = True
    if changed:
        _queue().persist_queue_snapshot(reason="pending_deadline_expired")
    for task in expired:
        _queue_pending_deadline(task, listed=True)
    return next_due


def _queue_pending_deadline(task: Dict[str, Any], *, listed: bool = False) -> None:
    """Reserve one exact pending row on the existing reaper, once.

    ``listed``: this locked pass just read the row from PENDING, so a batch is not
    rescanned per row; the reaper still re-checks membership before settling."""
    q = _queue()
    with q._queue_lock:
        if task.get("_prior_terminal_unchecked") or id(task) in _pending_deadline_jobs or not (
                listed or any(row is task for row in q.PENDING)):
            return
        job = {"kind": "pending_deadline", "task_id": str(task.get("id") or ""), "task": task,
               "marker": task.get("_terminalization_retry"), "drive_root": q.DRIVE_ROOT}
        try:
            q._ensure_reaper_started()
            _pending_deadline_jobs[id(task)] = job
            q._reap_queue.put(job)
        except Exception:
            _pending_deadline_jobs.pop(id(task), None)
            log.warning("Pending deadline reaper submission deferred", exc_info=True)


def _reap_pending_deadline(job: Dict[str, Any]) -> None:
    """Reaper thread: settle off Q; remove only the captured row after durable publication."""
    q, task = _queue(), job["task"]
    try:
        with q._queue_lock:
            if (q.DRIVE_ROOT != job["drive_root"] or task.get("_terminalization_retry") is not job["marker"]
                    or not any(row is task for row in q.PENDING)):
                return
        settled = _settle_pending_deadline(task, event_already_published=bool(job["marker"].get("event_published")))
        with q._queue_lock:
            if settled and task.get("_terminalization_retry") is job["marker"]:
                q.PENDING[:] = [row for row in q.PENDING if row is not task]
                q.persist_queue_snapshot(reason="pending_deadline_settled")
    finally:
        with q._queue_lock:
            _pending_deadline_jobs.pop(id(task), None)


def _settle_pending_deadline(task: Dict[str, Any], *, event_already_published: bool = False) -> bool:
    """Write and deliver the deadline outcome without any model dispatch.

    A live owner, an active Stop (task or retry root) and an already saved
    terminal result each win; the row stays in custody on any failure.
    """
    from contextlib import nullcontext
    from ouroboros.cancel_intents import (
        _validated_retry_root_cancel_key, active_intents, cancellation_projection_lock,
    )
    from ouroboros.outcomes import EXECUTION_INFRA_FAILED, terminal_outcome_axes
    from ouroboros.owner_pause import launch_lock
    from ouroboros.store import acquisition_budget
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result, write_task_result
    from supervisor import workers
    from supervisor.worker_assignment import _LAUNCH_CLAIM, _direct_actor_still_registered

    q, task_id, marker = _queue(), str(task.get("id") or ""), task.get("_terminalization_retry")
    with q._queue_lock:
        if not task_id or task.get("_prior_terminal_unchecked") or task.get(_LAUNCH_CLAIM) or task_id in q.RUNNING or any(
                worker.busy_task_id == task_id for worker in workers.WORKERS.values()):
            return False
    if task.get("_is_direct_chat") and _direct_actor_still_registered(task_id):
        return False
    try:
        # Do not recreate a held row's lost receipt as fresh scheduled authority.
        if not pending_deadline_expirable(task):
            with q._queue_lock, acquisition_budget(0):
                if task.get("_terminalization_retry") is not marker or not any(row is task for row in q.PENDING):
                    return False
                existing = load_task_result(q.DRIVE_ROOT, task_id, strict=True) or {}
                if existing.get("status") not in _TRULY_TERMINAL_STATUSES:
                    _yield_deadline_to_pause(task, existing)
                    return False
        # The create-only seeding seam takes Q itself: do it before cancel authority (Q -> cancel order).
        q.ensure_control_task_result(task_id)
        workers._audit_delegate_terminal_custody(task_id, REASON_DEADLINE)
        try:
            cost_fields = q.reconstruct_task_cost(task_id, fields=True)
        except Exception:
            cost_fields = {"cost_accounting_status": "unavailable", "cost_final": False}
        # The durable outbox owes delivery before the terminal frame; a root reaches its
        # own lineage, a child its parent through the ordinary handoff.
        from supervisor.terminal_delivery import (
            build_unreviewed_salvage_event, deliver_miss_lane_outcome, deliver_unreviewed_salvage,
            register_pending_delivery, salvage_cancelled_output,
        )

        drive = _task_drive_for_task(task, task_id)
        salvage_root = str(task.get("delegation_role") or "") != "subagent"

        def owe_salvage(current: Dict[str, Any]) -> "Dict[str, Any] | None":
            """Register the deadline salvage answer as OWED; None when the registration failed."""
            text, path = salvage
            delivery = dict(outcome="", reason_code=REASON_DEADLINE, salvaged_text=text, preserved_path=path,
                            settled_status="failed",
                            unreconciled_runs=list(current.get("delegated_runs_unreconciled") or []))
            event = build_unreviewed_salvage_event(q.DRIVE_ROOT, {**task, **current}, task_id, **delivery)
            if event is not None and not register_pending_delivery(q.DRIVE_ROOT, event):
                return None
            return delivery

        delivery, salvage = None, ("", "")
        if salvage_root:  # the response-history read and copy run before Q; only the owed registration rides it
            salvage = tuple(salvage_cancelled_output(q.DRIVE_ROOT, drive, task_id)[1:])
        # A new Pause is durable before it latches under Q. Serialize a working
        # recovery's final decision with that writer, without waiting on the launch lock.
        launch = (launch_lock(pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT),
                              str(task.get("root_task_id") or task_id), wait=False)
                  if _pending_continuation(task) == "_working_recovery" else nullcontext())
        with q._queue_lock, launch, cancellation_projection_lock(q.DRIVE_ROOT):
            if task.get("_terminalization_retry") is not marker or not any(row is task for row in q.PENDING):
                return False
            # Custody ran off Q: a live owner may have appeared while it waited.
            if (task.get("_prior_terminal_unchecked") or task.get(_LAUNCH_CLAIM) or task_id in q.RUNNING
                    or any(worker.busy_task_id == task_id for worker in workers.WORKERS.values())
                    or task.get("_is_direct_chat") and _direct_actor_still_registered(task_id)):
                return False
            retry_root = _validated_retry_root_cancel_key(q.DRIVE_ROOT, task_id, task_hint=task)
            intents = active_intents(q.DRIVE_ROOT, strict=True, include_close=True)  # a pending Close keeps its row
            if task_id in intents or retry_root and retry_root in intents:
                return False
            stored = load_task_result(q.DRIVE_ROOT, task_id, strict=True) or {}
            if stored.get("status") not in _TRULY_TERMINAL_STATUSES:
                if not pending_deadline_expirable(task):  # Pause/authority can change while custody runs off Q.
                    _yield_deadline_to_pause(task, stored)
                    return False
                # Owe the salvage answer BEFORE the terminal row exists (owner Fork 2): a
                # settle landing between the write and the registration sees the debt and
                # never publishes a card without the answer. A refused registration keeps
                # the row in custody, exactly as the post-write refusal used to.
                if salvage_root:
                    delivery = owe_salvage(stored)
                    if delivery is None:
                        return False
                stored = write_task_result(
                    q.DRIVE_ROOT, task_id, "failed", strict_existing_dict=True, reason_code=REASON_DEADLINE,
                    outcome_axes=terminal_outcome_axes(
                        lifecycle="failed", execution=EXECUTION_INFRA_FAILED,
                        reason_code=REASON_DEADLINE, review_trigger="supervisor_terminal"),
                    result=str((marker or {}).get("reason") or "The explicit task deadline elapsed before worker dispatch."),
                    **cost_fields,
                )
        status = str(stored.get("status") or "")
        if status not in _TRULY_TERMINAL_STATUSES:
            return False
        if event_already_published:
            return True
        row = {**task, **stored}
        unreconciled = list(stored.get("delegated_runs_unreconciled") or [])
        if status == "failed" and stored.get("reason_code") == REASON_DEADLINE:
            if salvage_root:
                if delivery is None:  # the row was already terminal when custody caught up: owe its answer now
                    delivery = owe_salvage(stored)
                    if delivery is None:
                        return False
                deliver_unreviewed_salvage(q.DRIVE_ROOT, row, task_id, **delivery)
        elif not deliver_miss_lane_outcome(q.DRIVE_ROOT, drive, row, task_id, status,
                                           unreconciled_runs=unreconciled):
            return False
        return workers._emit_task_done_terminal(task, task_id, status, reason_code=str(stored.get("reason_code") or ""),
                                                cost_fields=cost_fields)
    except Exception:
        log.warning("Pending deadline custody deferred for %s", task_id, exc_info=True)
        return False


def persisted_parent_edges(drive_root: Any = None) -> Dict[str, str]:
    """``{task_id: parent_task_id}`` for every stored task row: the durable ancestry the live maps
    (PENDING/RUNNING) lose the moment a task ends. These are the same parent edges the custody
    cascade follows (``delegate_custody_current._cascade_members``: "including bridges whose tasks
    have finished"); they let an ancestry walk bridge an ended intermediate lead instead of ending
    at it (#6726). Read ONCE per walk, OUTSIDE the queue lock — never under it. An unreadable or
    absent store answers an empty map: the walks then see the live rows alone, exactly as before.
    """
    try:
        from ouroboros import store as _store

        root = drive_root if drive_root is not None else _queue().DRIVE_ROOT
        with _store.open_store(root, write=False) as txn:
            return {str(row[0]): str(row[1]) for row in txn.conn.execute(
                "SELECT task_id, parent_task_id FROM tasks "
                "WHERE parent_task_id IS NOT NULL AND parent_task_id<>''")}
    except Exception:
        log.debug("persisted parent edges unreadable; ancestry walks see the live rows alone", exc_info=True)
        return {}


def _ancestors(task: Any, edges: Optional[Dict[str, str]] = None) -> set:
    """Every id ``task`` is a descendant of. Cheap in-memory (no I/O): its root (covers the common
    root-orchestrator case even when an INTERMEDIATE parent has already left RUNNING — a grandchild
    whose parent finished is still a descendant of the root) and its parent_task_id chain through
    RUNNING metas (covers a mid-tree ancestor while the chain is intact). ``edges`` — a
    ``persisted_parent_edges`` map read before the lock — bridges the gap an ended intermediate
    lead leaves: the walk continues over the stored edge instead of ending at the finished parent
    (#6726).
    """
    found: set = set()
    if not isinstance(task, dict):
        return found
    root = str(task.get("root_task_id") or "")
    if root:
        found.add(root)
    cur = task
    hops = 0
    while isinstance(cur, dict) and hops < 25:
        pid = str(cur.get("parent_task_id") or "")
        if not pid:
            break
        found.add(pid)
        nxt = _queue().RUNNING.get(pid)
        if isinstance(nxt, dict) and isinstance(nxt.get("task"), dict):
            cur = nxt.get("task")
        elif edges is not None and edges.get(pid):
            cur = {"parent_task_id": edges[pid]}
        else:
            cur = None
        hops += 1
    return found


def _is_descendant_of(task: Dict[str, Any], ancestor_id: str, edges: Optional[Dict[str, str]] = None) -> bool:
    """True if `task` is in the subtree rooted at ancestor_id (``_ancestors``)."""
    return bool(ancestor_id) and ancestor_id in _ancestors(task, edges)


class TreeActivity(NamedTuple):
    """One pass's facts about each id's live descendants; built once, read per running row."""
    progress: Dict[str, float]  # the newest real progress among its RUNNING descendants
    queued: set  # ids with a PENDING descendant
    observing: set  # ids with a RUNNING descendant whose observation is still in the event queue


def _tree_activity(pending_events: Any = frozenset()) -> TreeActivity:
    """Walk RUNNING and PENDING once (NO I/O: a timeout pass runs under the queue lock)."""
    activity = TreeActivity({}, set(), set())
    for tid, meta in list(_queue().RUNNING.items()):
        if not isinstance(meta, dict):
            continue
        task = meta.get("task") if isinstance(meta.get("task"), dict) else {}
        # Real progress only (NOT the bare 30s liveness heartbeat): a child that merely
        # pings but makes no progress must not keep its ancestor alive.
        newest = float(meta.get("last_progress_at") or meta.get("started_at") or 0.0)
        observing = bool(pending_events) and tid in pending_events
        for ancestor in _ancestors(task) - {str(tid)}:
            if newest > activity.progress.get(ancestor, 0.0):
                activity.progress[ancestor] = newest
            if observing:
                activity.observing.add(ancestor)
    for task in list(_queue().PENDING):
        if isinstance(task, dict):
            activity.queued.update(_ancestors(task) - {str(task.get("id") or "")})
    return activity


def _subtree_progressing(task_id: str, now: float, idle_timeout: float) -> bool:
    """True if any RUNNING descendant of task_id made real progress within idle_timeout: keeps a
    productively-waiting orchestrator alive while its children work, instead of a flat wall-clock kill."""
    newest = _tree_activity().progress.get(task_id, 0.0) if task_id else 0.0
    return bool(newest) and (now - newest) < idle_timeout


def _has_pending_descendant(task_id: str) -> bool:
    """True if any PENDING (queued, not yet assigned) task is a descendant of task_id. A
    parent whose children are merely WAITING for worker capacity (saturation / a folder lane)
    is not idle/stuck — spare it (bounded by Stop, deadline, budget and any absolute ceiling) so it can integrate
    them once they run."""
    return bool(task_id) and task_id in _tree_activity().queued


def _enforce_task_timeouts_locked(
    workers: Any, now: float, owner_chat_id: int, st: Dict[str, Any], *,
    pending_events: _PendingIdleInputs = frozenset(), idle_timeout: float | None = None,
    activity_at: float | None = None,
) -> float:
    """One pass over RUNNING. Returns the next instant any hard clock of it can fall due: ``now``
    while a grace episode is open (its decisions stay per tick), else the nearest future deadline
    or ceiling, never later than the body's cadence from now."""
    # ONE typed owner-stop predicate before the generic idle/grace consumers (S3
    # §12.2 item 8): an OPEN owner-requested finalization intent suppresses the
    # ordinary spare-withdraw/second-grace path and silence attention only while
    # the task remains inside its independent explicit deadline and absolute safety ceiling. The
    # intent stays the one owner will and cancellation custody stays the killer;
    # a later graceful request can never extend either hard axis.
    from supervisor.owner_stop import running_owner_stop_tasks
    from supervisor.restart_retention import RETAINED_FOR_BOOT
    from supervisor.worker_owner_wait import waiting_on_owner

    owner_stop_held = running_owner_stop_tasks(
        _queue().DRIVE_ROOT, grace_sec=_queue().FINALIZATION_GRACE_SEC,
    )
    # The configured silence window itself (owner 30 Oct, A), deep review's included; in-flight model
    # calls, commands and waits hold their own typed leases below, so length alone is not silence.
    if idle_timeout is None:
        idle_timeout = float(_queue().get_task_idle_timeout_sec())
    global_ceiling = _queue().get_task_abs_ceiling_sec()
    if isinstance(pending_events, tuple):
        from supervisor.events_worker_reports import fresh_pending_activity

        lifecycle, progress = pending_events
        observed_at = now if activity_at is None else activity_at
        observing = lifecycle | fresh_pending_activity(progress, observed_at, idle_timeout, _queue().RUNNING)
    else:
        observing = pending_events
    activity = _tree_activity(observing)
    next_due = now + BODY_MAINTENANCE_INTERVAL_SEC
    for task_id, meta in list(_queue().RUNNING.items()):
        if not isinstance(meta, dict) or meta.get(RETAINED_FOR_BOOT):
            continue  # a stop already ended this attempt; its saved work belongs to the next boot
        task = meta.get("task") if isinstance(meta.get("task"), dict) else {}
        started_at = float(meta.get("started_at") or 0.0)
        if started_at <= 0:
            continue
        if meta.get("finalization_requested_at"):
            next_due = now  # an open grace: progress may withdraw it, its end submits the reap
        last_hb = float(meta.get("last_heartbeat_at") or started_at)
        # Execution time = wall clock minus quota waits minus the SEPARATE
        # budget-paused interval (#1196); started_at itself is never moved.
        runtime_sec = execution_elapsed_seconds(meta, now)
        hb_lag_sec = max(0.0, now - last_hb)
        hb_stale = hb_lag_sec >= _queue().HEARTBEAT_STALE_SEC
        _wid = meta.get("worker_id")
        worker_id = int(_wid) if _wid is not None else -1
        task_type = str(task.get("type") or "")
        _att = meta.get("attempt")
        if _att is None:
            _att = task.get("_attempt")
        attempt = int(_att) if _att is not None else 1

        deadline_ts = _queue()._task_deadline_ts(task)
        deadline_reached = bool(deadline_ts and now >= deadline_ts)

        abs_ceiling = resolve_task_execution_timeout_sec(  # None = no execution bound (#939)
            task, global_ceiling=global_ceiling)
        if deadline_ts > now:
            next_due = min(next_due, deadline_ts)
        if abs_ceiling is not None and runtime_sec < float(abs_ceiling):
            next_due = min(next_due, now + float(abs_ceiling) - runtime_sec)
        last_progress_at = float(meta.get("last_progress_at") or started_at)
        idle_sec = max(0.0, now - last_progress_at)
        newest_descendant = activity.progress.get(str(task_id), 0.0)
        subtree_progressing = bool(newest_descendant) and (now - newest_descendant) < idle_timeout
        own_progress = idle_sec < idle_timeout
        active_llm_call = meta.get("active_llm_call")
        llm_call_in_flight = isinstance(active_llm_call, dict) and active_llm_call.get("task_attempt") == attempt
        progressing = (own_progress or subtree_progressing or str(task_id) in activity.queued
                       or llm_call_in_flight
                       or model_waiting(meta) or waiting_on_owner(meta, attempt)
                       or _active_operation_progressing(meta, now))
        ceiling_reached = abs_ceiling is not None and runtime_sec >= float(abs_ceiling)
        if (ceiling_reached and not task.get("parent_task_id")
                and task_id == str(task.get("root_task_id") or task_id)):
            # A settled answer may still own post-task memory work in this
            # RUNNING worker. The solve ceiling cannot turn that work into a
            # failed answer; per-call, deadline and cancellation remain, and
            # silence only brings attention.
            from ouroboros.task_results import load_task_result
            from ouroboros.task_status import SETTLED_STATUSES

            try:
                # Solve settlement lives on the actor's own drive (a split root
                # settles there first; canonical copyback lags); the post-work
                # phase lives on the canonical checkpoint authority.
                settled = load_task_result(
                    _queue()._task_drive_for_task(task, str(task_id)), str(task_id)) or {}
                stored = load_task_result(_queue().DRIVE_ROOT, str(task_id)) or {}
            except Exception:
                settled, stored = {}, {}  # unreadable terminal proof never widens the ceiling
            checkpoint = stored.get("root_phase_checkpoint") or {}
            if (settled.get("status") in SETTLED_STATUSES and isinstance(checkpoint, dict)
                    and checkpoint.get("post_task_synthesis") == "running"):
                ceiling_reached = False

        if (
            str(task_id) in owner_stop_held
            and not deadline_reached
            and not ceiling_reached
        ):
            # The owner-stop episode replaces only the generic idle/grace
            # machinery.  Explicit task deadline and the absolute safety
            # ceiling remain independent hard axes and may never be extended
            # by a later graceful-stop request.
            continue

        if not ceiling_reached and not deadline_reached and (
                observing is None or str(task_id) in observing or str(task_id) in activity.observing):
            # Pending lifecycle or fresh pending progress can still change the decision. For progress,
            # the matched producer's actual ancestors come from RUNNING, not the frame's display address.
            # Do not date silence or withdraw a grace control on a stale mirror.
            continue

        # Hard axes (deadline_at, abs ceiling) stop the task regardless of activity; the
        # idle/subtree gate only spares a still-progressing task with NO explicit deadline —
        # an explicit/caller deadline is honored promptly, while no blanket wall-clock kills
        # a productively-waiting orchestrator.
        if not ceiling_reached and not deadline_reached and progressing:
            from supervisor.silence_attention import recovered

            recovered(_queue(), str(task_id), meta, now)
            # An outstanding episode outlives this reprieve or is withdrawn by it; the rule
            # (own progress answers the request, sparing only suspends its clock) lives with
            # the rest of the episode mechanics in task_reaper. The latch is checked here so
            # the drive resolution (which may read the result record) stays off the no-episode path.
            if meta.get("finalization_requested_at") and _resolve_grace_episode_for_spared_task(
                _queue()._task_drive_for_task(task, str(task_id)), str(task_id), meta,
                chat_id=_queue().coerce_chat_identity(task.get("chat_id"), int(owner_chat_id or 0)),
                own_progress=own_progress, now=now,
            ):
                _queue().RUNNING[task_id] = meta
            continue

        if not ceiling_reached and not deadline_reached:
            from supervisor.silence_attention import observe

            if meta.get("finalization_reason") in (REASON_ABSOLUTE_CEILING, REASON_DEADLINE):
                # The hard bound that opened this grace episode stopped holding (a lifted
                # lifetime, the root post-work exemption). Quiet is no stop condition, so its
                # finalize_now must not stay readable: the episode's owner withdraws it whole
                # or keeps the latch for the next tick. An owner-stop latch keeps its own
                # reason and owner; a spared task keeps the suspended clock above.
                from supervisor.task_reaper import withdraw_finalization_grace

                if withdraw_finalization_grace(
                    _queue()._task_drive_for_task(task, str(task_id)), str(task_id), meta,
                    chat_id=_queue().coerce_chat_identity(task.get("chat_id"), int(owner_chat_id or 0)),
                ):
                    _queue().RUNNING[task_id] = meta
            observe(_queue(), str(task_id), meta, now, idle_timeout)
            continue

        terminal_reason = REASON_ABSOLUTE_CEILING if ceiling_reached else REASON_DEADLINE
        finalization_requested_at = float(meta.get("finalization_requested_at") or 0.0)
        if finalization_requested_at <= 0 and _queue().FINALIZATION_GRACE_SEC > 0:
            next_due = now
            meta["finalization_requested_at"] = now
            meta["finalization_reason"] = terminal_reason
            # Keep the revocation address even if the write returns unconfirmed:
            # the worker may still find the full control in its mailbox.
            control_msg_id = uuid.uuid4().hex
            meta["finalization_control_msg_id"] = control_msg_id
            _queue()._request_finalization_grace(
                _queue()._task_drive_for_task(task, str(task_id)), str(task_id), terminal_reason,
                chat_id=_queue().coerce_chat_identity(task.get("chat_id"), int(owner_chat_id or 0)),
                stamp=int(now), control_msg_id=control_msg_id, task=task,
            )
            _queue().RUNNING[task_id] = meta
            continue
        if finalization_requested_at > 0 and now - finalization_requested_at < _queue().FINALIZATION_GRACE_SEC:
            continue

        # NOTE: "worker self-finalized at the timeout boundary" is handled by the reaper's
        # POST-KILL terminal re-check (kill+join FIRST, then honor an on-disk terminal
        # result, idempotent task_done). No short-circuit here: freeing the slot inline
        # would let assign_tasks reuse it mid-flight and could drop the terminal event.

        # Variant A: hand the ENTIRE teardown to the background reaper so the loop tick
        # stays fast and the terminal write happens only AFTER kill/join. Live-RUNNING
        # facts freeze HERE; neither hard bound requests a retry.
        # Linearize the timeout decision against cancellation before withdrawing
        # RUNNING.  When an intent already owns either this physical attempt or
        # its proven logical retry root, yield the whole rail: cancellation
        # custody remains the sole killer and preserves the owner's outcome and
        # reason instead of racing a generic timeout FAILED write.
        try:
            from ouroboros.cancel_intents import (
                _validated_retry_root_cancel_key,
                active_intents,
                cancellation_projection_lock,
            )

            with cancellation_projection_lock(_queue().DRIVE_ROOT):
                retry_root = _validated_retry_root_cancel_key(
                    _queue().DRIVE_ROOT, str(task_id), task_hint=task,
                )
                intents = active_intents(_queue().DRIVE_ROOT, strict=True)  # a pending Close is no Stop here
                cancel_target = next(
                    (
                        candidate
                        for candidate in dict.fromkeys((str(task_id), retry_root))
                        if candidate and candidate in intents
                    ),
                    "",
                )
                if cancel_target:
                    continue
        except Exception:
            # Preserve the prior absolute/deadline timeout behavior when
            # cancellation authority itself is damaged. Neither hard bound retries.
            log.error(
                "Task timeout could not prove cancel-intent authority for %s",
                task_id,
                exc_info=True,
            )
        if task_type == "evolution":
            from supervisor.evolution_lifecycle import update_evolution_transaction
            if not update_evolution_transaction(task_id, dispatch_status="reaping"):
                log.warning("Evolution timeout teardown deferred: reaping state was not durable for %s", task_id)
                continue
        current_worker = workers.WORKERS.get(worker_id)
        if current_worker is not None and current_worker.busy_task_id != task_id:
            continue  # A stale queue row cannot hand a newer worker to teardown.
        # The hard bound ends this attempt here: its #939 clock closes before the reaper's terminal.
        record_execution_close(_queue().DRIVE_ROOT, str(task_id), task, meta)
        _queue().RUNNING.pop(task_id, None)
        proc_handle = None
        captured_worker = None
        if worker_id in workers.WORKERS:
            w = workers.WORKERS[worker_id]
            captured_worker = w
            if w.busy_task_id == task_id:
                w.busy_task_id = None
            # Mark reaping under the lock so assign_tasks and the crash detector both skip
            # this slot until the reaper installs a fresh worker.
            w.reaping = True
            proc_handle = w.proc

        # Only independent hard bounds reach this memory-only reaper queue.
        # Confirmed-dead worker recovery retains its separate crash retry policy.
        _queue()._ensure_reaper_started()
        _queue()._reap_queue.put({
            "worker_id": worker_id,
            "worker": captured_worker,
            "drive_root": str(_queue().DRIVE_ROOT),
            "meta": meta,
            "proc": proc_handle,
            "task_id": str(task_id),
            "task": dict(task),
            "task_type": task_type,
            "terminal_reason": terminal_reason,
            "attempt": attempt,
            "owner_chat_id": owner_chat_id,
            "runtime_sec": runtime_sec,
            "hb_lag_sec": hb_lag_sec,
            "hb_stale": hb_stale,
            "deadline_reached": deadline_reached,
            "ceiling_reached": ceiling_reached,
            "incident_toast_once": f"{task_id}:{terminal_reason}:{int(finalization_requested_at or now)}",
        })
        _queue().persist_queue_snapshot(reason="task_timeout_reap_queued")
    return next_due
