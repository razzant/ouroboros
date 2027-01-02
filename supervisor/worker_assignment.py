"""Handing a pending task to a free worker, and refusing the ones that must not run.

Admission order is the queue's; what this adds is the per-task gates: a cancelled
pending row is settled rather than dispatched, an evolution task without live
campaign authority is cancelled rather than started, and a repo-writing task waits
while the writer gate is closed.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import logging
import pathlib
import time
import uuid
from contextlib import ExitStack, nullcontext
from typing import Any, Callable, Dict, Optional

from ouroboros.model_wait import budget_paused_seconds, native_sleep_started_at, settle_execution_carry
from ouroboros.task_carrier import EXECUTOR_WORKER, LANE_CONVERSATION, LANE_PROJECT
from ouroboros.usage_origin import payer_root
from supervisor.events_budget import budget_fence_selected, budget_hold_fact
from ouroboros.work_stop import archive_source_state, continuation_refusal
from supervisor.queue import _queue_lock
from supervisor.queue_snapshot import APP_STOP_RESUME_NOTICE
from supervisor.task_admission import ADMISSION_RECEIPT_HOLD


def _pool():
    """The parent module, read at call time.

    The pool owns the repo/drive roots, its size, the worker table and the shared
    PENDING/RUNNING refs, and ``init`` REBINDS them.
    Reading them through the module is what keeps one binding: a from-import
    here would freeze the value this module saw at import time (the
    owner-approved D18/D33 mechanical exception).
    """
    from supervisor import workers

    return workers


log = logging.getLogger(__name__)
_CONVERSATION_ONLY = object()


def _direct_actor_still_registered(task_id: str) -> bool:
    """Whether the in-process direct actor that paused ``task_id`` still holds its
    registry entry. A parked direct turn releases the entry as its last act; a
    grant dispatched before that would put a pooled worker beside a live actor
    under the SAME id (#1196). Unreadable registry state fences (never admits)."""
    try:
        from supervisor.active_activity import get_direct_activity_registry

        return get_direct_activity_registry().get(str(task_id or "")) is not None
    except Exception:
        log.debug("Direct activity registry unreadable during assignment", exc_info=True)
        return True


def _tick_parked_work(queue: Any) -> None:
    """Before assigning: grant cold model sleeps whose own selected source is ready (``supervisor/sleep_wake.py``;
    each grant persists its own snapshot, a failure keeps them asleep), re-check owner Pauses still waiting on sent work
    (``owner_pause_control.settle_requested_owner_pauses``, observe-only) and read unread admission receipts again."""
    # Repair a lost consumption notification from durable authority. Until
    # consumed, the live exclusion continues through capacity/persistence waits.
    from supervisor.events_budget import _handle_budget_pause

    with queue._queue_lock:
        consuming = [(task_id, meta.get("attempt"), dict(meta["task"]["_budget_pause_resume"]))
                     for task_id, meta in queue.RUNNING.items()
                     if meta.get("sleep_parked_at")
                     and ((meta.get("task") or {}).get("_budget_pause_resume") or {}).get("sleep_exclusion_since")]
    for task_id, attempt, resume in consuming:
        _handle_budget_pause({"phase": "consumed", "task_id": task_id,
            "task_attempt": attempt, "pause_id": resume.get("pause_id"),
            "grant_id": resume.get("grant_id")}, _pool())
    from supervisor.worker_owner_wait import retry_pending_owner_waits

    retry_pending_owner_waits(_pool())
    from supervisor.restart_returns import settle_update_waits

    settle_update_waits(queue)  # waits an update stopped: asks about their sessions and, where one can come, its word
    queue.release_read_receipts()  # a written receipt read back unknown: read again off Q, decided once under Q
    try:
        from supervisor.sleep_wake import wake_ready_sleepers

        wake_ready_sleepers(queue)
    except Exception:
        log.warning("Sleep-wake pass failed; sleepers keep sleeping", exc_info=True)
    try:
        from supervisor import month_return

        month_return.tick(queue)
    except Exception:
        log.warning("Works the monthly limit stopped keep waiting this pass", exc_info=True)
    # External stop/readback belongs to the generation's off-loop maintenance
    # owner. Assignment only advances source-backed sleep readiness here.


def _evolution_assignment_error(task: Dict[str, Any]) -> str:
    """Return the exact authority error for an evolution task about to run."""
    if str(task.get("type") or "") != "evolution":
        return ""
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    tx = metadata.get("evolution_transaction")
    tx = tx if isinstance(tx, dict) else {}
    task_id = str(task.get("id") or "")
    if str(tx.get("task_id") or "") != task_id:
        return "task_mismatch"
    from supervisor.evolution_lifecycle import check_evolution_authority

    try:
        authority = check_evolution_authority(
            campaign_id=str(tx.get("campaign_id") or ""),
            transaction_id=str(tx.get("transaction_id") or ""),
            task_id=task_id,
            require_uncommitted=True,
        )
    except Exception:
        log.warning("Evolution assignment authority check failed", exc_info=True)
        return "authority_check_failed"
    return "" if authority.get("ok") else str(authority.get("reason") or "unknown")


def _cancel_unauthorized_evolution(task: Dict[str, Any], reason: str) -> bool:
    """Terminally cancel a stale restored/retried evolution task."""
    task_id = str(task.get("id") or "")
    from ouroboros.task_results import STATUS_CANCELLED, write_task_result

    try:
        write_task_result(
            _pool().DRIVE_ROOT,
            task_id,
            STATUS_CANCELLED, _cancel_observed=True,
            reason_code="evolution_authority_missing",
            authority_reason=str(reason or "unknown"),
            metadata=task.get("metadata") if isinstance(task.get("metadata"), dict) else {},
            result=f"Evolution authority is no longer active ({reason or 'unknown'}).",
        )
    except Exception:
        log.debug("Failed to cancel unauthorized evolution task %s", task_id, exc_info=True)
        return False
    _pool()._emit_task_done_terminal(
        task, task_id, "cancelled", reason_code="evolution_authority_missing",
    )
    _pool().append_jsonl(
        _pool().DRIVE_ROOT / "logs" / "events.jsonl",
        {
            "ts": _pool().utc_now_iso(), "type": "evolution_assignment_rejected",
            "task_id": task_id, "reason": str(reason or "unknown"),
        },
    )
    return True


def _mirror_assigned_running_status(task: Dict[str, Any], *, defer: bool = False) -> Optional[Callable[[], None]]:
    """Stamp assignment intent; normally write the durable RUNNING mirror before dispatch.

    Assignment is the first host-visible execution fact, and it is one for a ROOT
    too: both orphan healers key on the STORED status, so a root that exists only
    in memory and the snapshot is a ghost a stale or absent snapshot leaves
    forever. Never raises: a task that runs without its mirror is better than an
    assignment tick that stops. A returned owner turn, which only the conversation
    lane's carrier takes (``_assign_returned_turns``), keeps its direct origin,
    stamped as an admission stamps it. An ordinary app-stop working successor
    can refuse its clock after the durable claim: return its write for after
    put instead. Its earlier possible-dispatch mark and drive custody still bind."""
    try:
        from ouroboros.task_results import STATUS_RUNNING, write_task_result
        from ouroboros.task_status import execution_owner_record
        from ouroboros.terminal_time import executor_fields
        from supervisor.conversation_lane import resumes_on_lane

        root = task.get("budget_drive_root") or _pool().DRIVE_ROOT
        origin = "presence" if task.get("_presence_turn") else "direct"
        task["_execution_owner"] = ({**execution_owner_record(root, task, origin), "lane": LANE_CONVERSATION,
                                     "executor": EXECUTOR_WORKER} if resumes_on_lane(task)
                                    else execution_owner_record(root, task, "pooled"))
        if not str(task.get("drive_root") or ""):
            return  # no fork mirror: the actual native start publishes RUNNING
        _is_subagent = str(task.get("delegation_role") or "") == "subagent"
        _mirror = {
            "execution_owner": task["_execution_owner"], "task_attempt": int(task.get("_attempt") or 0),
            "root_task_id": task.get("root_task_id"),
            "session_id": task.get("session_id"),
            "actor_id": task.get("actor_id"),
            "project_id": task.get("project_id"),
            "role": task.get("role"),
            "description": task.get("description"),
            "objective": task.get("objective") or task.get("description"),
        }
        if _is_subagent:
            from ouroboros.tools.control_delegation import stamp_task_assignment_depth
            from ouroboros.config import get_max_subagent_depth

            # Stamp the worker payload and canonical result from one
            # projection; the achieved depth is a delegation fact.
            _depth_fields = stamp_task_assignment_depth(
                task, max_depth=get_max_subagent_depth(),
            )
            _mirror.update(
                parent_task_id=task.get("parent_task_id"),
                delegation_role=task.get("delegation_role"),
                expected_output=task.get("expected_output"),
                constraints=task.get("constraints"),
                context=task.get("context"),
                memory_mode=task.get("memory_mode"),
                drive_root=task.get("drive_root"),
                child_drive_root=task.get("child_drive_root") or task.get("drive_root"),
                budget_drive_root=task.get("budget_drive_root"),
                task_constraint=task.get("task_constraint"),
                **_depth_fields,
                # INTENT ONLY. This mirror is written at ASSIGNMENT, one
                # step before the worker dispatches and resolves the
                # child; naming `effective_model_lane`/`model` here wrote
                # whatever the record happened to hold, which on a retry
                # is the PREVIOUS attempt's resolution and on a fresh
                # child is nothing at all.
                model_lane=task.get("model_lane"),
                requested_model_lane=task.get("requested_model_lane"),
                parent_model_lane=task.get("parent_model_lane"),
                requested_executor=task.get("requested_executor"),
                task_group_id=task.get("task_group_id"),
                task_group=task.get("task_group"),
                subagent_envelope=task.get("subagent_envelope"),
                configured_subagent=task.get("configured_subagent"),
                parent_cognitive_route=task.get("parent_cognitive_route"),
                metadata=task.get("metadata") if isinstance(task.get("metadata"), dict) else {},
            )
        else:
            # A root carries neither the delegation identity nor a child
            # drive. Writing None for what it lacks would ERASE what
            # admission recorded, because this write MERGES.
            _mirror["chat_id"] = task.get("chat_id")
        _mirror = {key: value for key, value in _mirror.items() if value is not None}
        def before_dispatch(current, fields):
            attempt = int(current.get("task_attempt") or 0)
            owner = current.get("execution_owner")
            same_start = (attempt == _mirror["task_attempt"] and current.get("status") == STATUS_RUNNING
                          and (not owner or owner == _mirror["execution_owner"]))
            if attempt > _mirror["task_attempt"] or same_start or (defer and attempt == _mirror["task_attempt"]):
                return None  # a worker/newer attempt already published; another owner is rebound
            return executor_fields(current, fields)

        def publish() -> None:
            try:
                write_task_result(
                    root, str(task.get("id") or ""), STATUS_RUNNING,
                    _field_projector=before_dispatch, strict_existing_dict=True, **_mirror,
                    result="Subagent assigned to a worker." if _is_subagent else "Assigned to a worker.",
                )
            except Exception:
                log.debug("Failed to mirror the running assigned status", exc_info=True)

        if defer:
            return publish
        publish()
    except Exception:
        log.debug("Failed to mirror the running assigned status", exc_info=True)
    return None


def _settled_running_task(task: Dict[str, Any], resume: Dict[str, Any], *, now=None) -> Dict[str, Any]:
    """Before put, choose the clock carry and retire the pre-dispatch hold fallback on the launched copy."""
    running = dict(task)
    running.pop(APP_STOP_RESUME_NOTICE, None)
    running.pop("_promotion_witness", None)  # process-local, retired by the pre-launch publication
    if isinstance(selection := running.get("_resume_selection"), dict) and "prior_app_stop" in selection:
        running["_resume_selection"] = {key: value for key, value in selection.items() if key != "prior_app_stop"}
    settle_execution_carry(running, origin_preserved=bool(resume.get("started_at")), now=now)
    return running


def _app_stop_working_hold(task):
    """The rollback record of an ordinary working selection, never a retained exact park."""
    from ouroboros.owner_wait import governing_continuation

    hold = (task.get("_resume_selection") or {}).get("prior_app_stop")
    return hold if isinstance(hold, dict) and governing_continuation(task) == "working" else None


def _refuse_app_stop_handoff(task, hold, refusal, *, dispatch_mark="") -> Optional[dict]:
    """Under the put's locks: retire its right, retain its mark and record any letter owed off Q."""
    from ouroboros.work_stop import APP_STOP_LIFETIME_DETAIL, SELECTION_KEY, declare_stop
    from supervisor.queue_publication import mark_dirty_locked
    from supervisor.queue_timeouts import deadline_marker

    witness = _unsent(task)
    before = (witness or {}).get("unsubmitted") or {}
    if refusal["error"] == "deadline_passed" and (_lend_unsubmitted_deadline(task)
            or deadline_marker(task) is not None or before.get("dispatch_mark")):
        return None  # expiry rechecks the selection and its no-put evidence; a new Pause can supersede it
    if witness is not None:
        _COMMITTED_UNSENT.pop(str(task.get("id") or ""), None)
    selection = task.pop(SELECTION_KEY, {})  # a refused choice is not a resumable interrupted selection
    requester = (selection.get("selected_by") or "") if refusal["error"] == "lifetime_exhausted" and dispatch_mark else ""
    detail = ("The task deadline passed before the saved helper reached a worker."
              if refusal["error"] == "deadline_passed" else APP_STOP_LIFETIME_DETAIL)
    restored = {**hold, "detail": detail, **({"_lifetime_before_put_mark": dispatch_mark} if requester else {})}
    kept = declare_stop(task, restored)
    notice = None
    if kept is restored and requester and requester != "owner":
        episode = hashlib.sha256(f"{task['id']}:{requester}:{dispatch_mark}".encode()).hexdigest()
        notice = task[APP_STOP_RESUME_NOTICE] = {"recipient": requester, "episode": episode}
    mark_dirty_locked("app_stop_resume_clock_refused")
    return notice


_resume_notice_jobs: set[int] = set()  # queued mailbox attempts, not part of the saved debt


def _append_app_stop_resume_notice(queue, task, notice) -> bool:
    """Once-only system letter to the physical selector, never a new response to its selection."""
    from ouroboros.owner_mailbox import mailbox_reader_live, write_task_message
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.task_store import task_drive_status
    from ouroboros.work_stop import APP_STOP_LIFETIME_DETAIL

    requester, episode = notice["recipient"], notice["episode"]
    with queue._queue_lock:
        actor = (queue.RUNNING.get(requester) or {}).get("task") or next(
            (row for row in queue.PENDING if row.get("id") == requester), {})
        home = actor.get("child_drive_root") or actor.get("drive_root")
    status, recorded_home = task_drive_status(queue.DRIVE_ROOT, [requester]).get(requester, ("", ""))
    if status in SETTLED_STATUSES:
        return True
    if not actor:  # a queue/record gap is not the end of this actor or permission to redirect
        return False
    drive = pathlib.Path(home or recorded_home or queue.DRIVE_ROOT)
    live = None

    def admit():
        nonlocal live
        live = mailbox_reader_live(queue.DRIVE_ROOT, drive, requester)
        return live is True

    task_id = task["id"]
    return write_task_message(drive, f"Resume of helper {task_id} refused: {APP_STOP_LIFETIME_DETAIL}",
                              requester, source_task_id=task_id, provenance="system", msg_id=episode, admit=admit,
                              work_attention={"kind": "child_resume_refused", "task_id": task_id,
                                              "waiting_for_task_id": task_id, "episode_id": episode,
                                              "error": "lifetime_exhausted"}) or live is False


def _tell_app_stop_lifetime_refused(queue, task, notice, *, queued=False) -> None:
    from ouroboros.store import acquisition_budget
    from supervisor.queue_publication import mark_dirty_locked

    done = False
    try:
        with queue._queue_lock:
            if task.get(APP_STOP_RESUME_NOTICE) is not notice or not any(row is task for row in queue.PENDING):
                return
        with acquisition_budget(0):  # a contended letter must not stall a new admission or a stop
            done = _append_app_stop_resume_notice(queue, task, notice)
    except Exception:
        log.debug("Late Resume refusal for %s still owes mail", task.get("id"), exc_info=True)
    finally:
        with queue._queue_lock:
            if queued:
                _resume_notice_jobs.discard(id(notice))
            if done and task.get(APP_STOP_RESUME_NOTICE) is notice:
                task.pop(APP_STOP_RESUME_NOTICE)
                mark_dirty_locked("app_stop_resume_notice_settled")


def retry_app_stop_resume_notices(queue, rows) -> None:
    """The parked-work pass dispatches its addressed mail debts, never _launch_attempt again."""
    from supervisor.workspace_preparation import ADMISSION_LANE, current_generation

    generation = current_generation()
    if generation is not None and generation.launches_closed():
        return
    with queue._queue_lock:
        debt = [(row, notice) for row in rows if not row.get(_LAUNCH_CLAIM)
                and isinstance(notice := row.get(APP_STOP_RESUME_NOTICE), dict)
                and notice.get("recipient") and notice.get("episode") and id(notice) not in _resume_notice_jobs]
        _resume_notice_jobs.update(id(notice) for _, notice in debt)
    for row, notice in debt:
        job = functools.partial(_tell_app_stop_lifetime_refused, queue, row, notice, queued=True)
        if generation is None:
            job()
        elif not generation.submit(job, ADMISSION_LANE):
            with queue._queue_lock:
                _resume_notice_jobs.discard(id(notice))


def _deadline_refuses_launch(queue, candidate, *, unsubmitted=None) -> bool:
    """#939: an explicit calendar deadline that passed before the physical handoff buys
    no worker start; an ordinary row moves to the reaper's non-dispatch custody instead.
    Rechecked at the handoff because the pass may wait on admission or persistence."""
    deadline = queue._task_deadline_ts(candidate)
    if not deadline or time.time() < deadline:
        return False
    from supervisor.queue_timeouts import pending_deadline_expirable, _retain_unsubmitted_deadline

    if _lend_unsubmitted_deadline(candidate):
        return True
    if (unsubmitted is not None and not unsubmitted.get("unmirrored")
            and _retain_unsubmitted_deadline(candidate, unsubmitted)):
        _COMMITTED_UNSENT.pop(str(candidate.get("id") or ""), None)
        return True
    if pending_deadline_expirable(candidate):
        queue._expire_pending_deadlines_locked(_pool(), time.time())
    return True  # unknown or protected custody never authorizes an expired handoff


# Memory only: launches whose dispatch marks this process wrote, or may have written, while
# the put was never entered (a later step failed or the commit's readback was unknown). The
# same queue row, attempt and marks re-read the result and may finish and put once in this
# generation, only after this commit's own marks read back; entering the put retires it, and
# so does its row leaving the queue. Until then budget and deadline stops read it as never
# dispatched (the deadline with its pre-commit claim). An unresolved one stays on its lane job and a
# process-ending stop waits for it (``workspace_preparation.pause_admission``); a crash, Panic, a stop
# that outwaits its bound, a refusal after the marks or an entered put leaves the durable ``possible``
# that restore and the occurrence reconcile never replay.
_COMMITTED_UNSENT: Dict[str, Dict[str, Any]] = {}


def _unsent(candidate) -> Optional[Dict[str, Any]]:
    """This exact queued row's witness (same row object and attempt), else None."""
    witness = _COMMITTED_UNSENT.get(str(candidate.get("id") or ""))
    return (witness if witness is not None and witness["row"] is candidate
            and witness["attempt"] == candidate.get("_attempt") else None)


def restart_holds_root(candidate: dict) -> bool:
    """Under Q, a committed launch still owed its put is already past the new-root gate."""
    from ouroboros.server_restart import agent_restart_root_hold

    return bool(agent_restart_root_hold(candidate) and _unsent(candidate) is None)


def pending_return_source(task: dict) -> dict | None:
    """Under Q, freeze just the dispatch evidence for checking a queued return outside Q.

    Resume can replace a hold or locator in place. A newer park supersedes any retained working source.
    """
    from ouroboros.work_stop import SELECTION_KEY, current_stop
    from supervisor.restart_retention import exact_pause_row, never_started
    from supervisor.task_admission import SEED_RETURN, governing_continuation

    carrier = governing_continuation(task)
    if exact_pause_row(task) or carrier in ("owner_wait", "exact_pause"):
        # A first park can shed the lane owner that distinguished physical attempt 0 from 1.
        if task.get("_attempt") != 1:
            return None
        keys = ("id", "_attempt", "_execution_owner", "_budget_pause", "_budget_pause_resume", "_owner_wait_resume")
        return copy.deepcopy({key: task[key] for key in keys if key in task})
    hold = task.get("_budget_pause_hold")
    saved_hold = hold and current_stop(task).get("cause") in {"app_stop", "panic"}
    paused = hold or task.get("_budget_pause") or SELECTION_KEY in task or task.get("budget_resumed_at")
    possible = task.get("admitted_dispatch") == "possible" or task.get("_is_direct_chat") and "admitted_dispatch" not in task
    if not (carrier or saved_hold or SEED_RETURN in task or possible and paused):
        return None
    keys = ("id", "_attempt", "_working_recovery", "_prior_terminal_unchecked", "_budget_pause_hold", "_budget_pause", SEED_RETURN,
            "original_task_id", "timeout_retry_from", "budget_drive_root", SELECTION_KEY, "budget_resumed_at",
            "_is_direct_chat", "_project_scope_none", "project_id", "_project_admission", "admitted_dispatch")
    saved = copy.deepcopy({key: task[key] for key in keys if key in task})
    saved["unstarted"] = (not carrier and SEED_RETURN not in task and never_started(task)
                          and not task.get("_budget_pause") and not task.get("_execution_owner"))
    return saved


def _forget_departed_launches(pending) -> None:
    """Under Q: a witness lives only while its own row is still queued."""
    live = {id(row) for row in pending}
    for task_id, witness in list(_COMMITTED_UNSENT.items()):
        if id(witness["row"]) not in live:
            _COMMITTED_UNSENT.pop(task_id, None)


def _commit_launch(queue, candidate, unsubmitted=None):
    """The durable steps before the put: the committed marks' projections; None when the launch is
    unresolved (an unknown commit or an unpersisted snapshot: this process retries it), False when refused.

    A locator snapshot first keeps the row restorable with its own dispatch fact.
    Then ONE task-result write carries the Project and schedule marks
    (``task_admission.commit_dispatch_marks``); a refusal or rolled-back write
    changes nothing, so every consumer still sees the same first dispatch. Only
    after the commit (or an unknown one) do memory and the snapshot say
    ``possible``; a later pass of the same process re-reads, rewrites under the
    same owners' predicates if the marks are absent, and continues. Legacy rows
    without a canonical mark keep the snapshot as their witness, and their prior
    value on failure. The occurrence row is marked last, just before the put
    (``_mark_launch_row``): until then the scheduler reads the pending launch as
    live and neither retires nor reclaims it.
    """
    from supervisor import schedule_occurrence as occurrences
    from supervisor.task_admission import commit_dispatch_marks, project_dispatch_projection

    if candidate.get("_owner_wait_resume"):
        from ouroboros.delegate_restart_records import receiver_revoked

        if receiver_revoked():
            return False  # an inline Restore displaced the boot that admitted this queued owner wait
    task_id = str(candidate.get("id") or "")
    witness = _unsent(candidate)
    if witness is None:
        _COMMITTED_UNSENT.pop(task_id, None)  # another row or attempt of this id never inherits it
        row = occurrences.occurrence_row(candidate) if occurrences._occurrence_of(candidate) else ""
        project = project_dispatch_projection(candidate)
        if unsubmitted is not None and project is not None:
            from supervisor.queue_timeouts import _deadline_launch_claim

            project_mark = project.project

            def capture_claim(current, incoming):
                fields = project_mark(current, incoming)
                if fields is not None:
                    unsubmitted.update(claim=_deadline_launch_claim(current),
                                       dispatch_mark=fields["admitted_dispatch_mark"])
                    if unsubmitted.get("unmirrored"):
                        unsubmitted["prior_mark"] = current.get("admitted_dispatch_mark")
                return fields

            project.project = capture_claim  # attested by the same transaction as the mark, not a second read
        projections = [p for p in (project,
                                   occurrences.dispatch_projection(candidate, row=row)) if p is not None]
        prior = candidate.get("admitted_dispatch")
        if not projections:
            candidate["admitted_dispatch"] = "possible"
            if queue.publish_queue_snapshot(reason="worker_launch_claimed") is not True:  # durable before the put
                candidate["admitted_dispatch"] = prior
                return None
            # Legacy snapshot evidence is not the commit of an addressed dispatch mark. A live retry
            # builds its projections again (placement can make it scoped); a closing generation cannot put it.
            return []
        if queue.publish_queue_snapshot(reason="worker_launch_locator") is not True:
            return None
        committed = commit_dispatch_marks(candidate, projections)
        if committed is False:
            return False
        candidate["admitted_dispatch"] = "possible"
        witness = _COMMITTED_UNSENT[task_id] = {"row": candidate, "attempt": candidate.get("_attempt"),
                                                "projections": projections, "unsubmitted": unsubmitted}
        if committed is None:  # it may have landed: never replayable, retried here before any put
            queue.publish_queue_snapshot(reason="worker_launch_unknown")
            return None
    else:
        from ouroboros.task_results import load_task_result

        stored = load_task_result(queue.DRIVE_ROOT, task_id, strict=True) or {}
        if not all(projection.verify(stored) for projection in witness["projections"]):
            recommitted = commit_dispatch_marks(candidate, witness["projections"])
            if recommitted is not True:  # refused now (terminal, Stop, owner hold) or unresolved: no put;
                return recommitted       # the row stays in custody
    if witness["unsubmitted"] is not None:
        witness["unsubmitted"].pop("prior_mark", None)  # a confirmed mark cannot fall back to its predecessor
    if queue.publish_queue_snapshot(reason="worker_launch_claimed") is not True:  # durable before the put
        return None
    return witness["projections"]


def _mark_launch_row(candidate, projections: list) -> bool:
    """The occurrence row's monotonic copy of the committed receipt mark, the last step before the put."""
    from supervisor import schedule_occurrence as occurrences

    schedule = next((p for p in projections if hasattr(p, "redispatch")), None)
    return schedule is None or occurrences.mark_occurrence_row(candidate, redispatch=schedule.redispatch)


# Memory only: the queue row's launch claim while its persistence runs on the admission lane. The
# claimed row is not chosen again and its worker is busy with it (``busy_task_id``) until the put or
# the release; nothing of it reaches the snapshot.
_LAUNCH_CLAIM = "_launch_claim"


def _claim_worker_launch(queue, candidate, worker, *, deferred: Optional[set] = None, off_q: Optional[ExitStack] = None):
    """Reserve the launch under Q, persist it on the admission lane, put after revalidation.

    Under Q (the caller holds it) only memory decides: the deadline, the placement lease (a moved
    row holds its new folder from here; its launch applies the move), the row's launch claim and the
    worker's slot (``busy_task_id``). The durable steps (the locator
    snapshot, ONE marks write, ``drive_started``, the RUNNING mirror: ``_launch_attempt``) run on
    the preparation generation's admission lane with its acquisition gate, never behind a copy;
    the lane then re-takes Q, revalidates memory only (the claim, the worker, fences, holds,
    deadline; a closed generation refused before the marks) and puts. None: reserved, the lane finishes it; False: refused, released; True: a
    host without a generation (the historical inline path) launched synchronously under Q with
    zero-wait acquisitions, contention joining ``deferred`` as residual demand. ``off_q`` takes inline notices
    to the caller's lock exit. A refusal after
    the marks committed keeps ``_COMMITTED_UNSENT``'s witness: the same row, attempt and marks
    finish and put once later; the put, not the marks, is the handoff (invariant 25).
    """
    from ouroboros.owner_pause import OwnerPauseRefused
    from ouroboros.project_placement import placement_blocked, readmit_placement
    from supervisor import workspace_preparation

    if placement_blocked(queue.DRIVE_ROOT, candidate):
        return False
    witness = _unsent(candidate)
    if (witness is None or witness["unsubmitted"] is None) and _deadline_refuses_launch(queue, candidate):
        return False
    generation = workspace_preparation.current_generation()
    try:
        if not readmit_placement(queue.DRIVE_ROOT, candidate, running=_started_projection(), pending=_pool().PENDING,
                                 apply=False):
            return False
        if generation is None:
            outcome = _launch_attempt(queue, candidate, worker, "", lane=False, off_q=off_q)
            if outcome is None and deferred is not None:  # unresolved: retried here, still demand
                deferred.add(str(candidate.get("id") or ""))
            return bool(outcome)
    except Exception as exc:
        from supervisor.schedule_occurrence import contention

        if contention(exc):
            if deferred is not None:
                deferred.add(str(candidate.get("id") or ""))
            log.info("Worker start of %s deferred: a schedule, control or store lock is busy", candidate.get("id"))
        elif not isinstance(exc, OwnerPauseRefused):
            log.exception("Scheduled worker start refused; authority or persistence unavailable")
        return False
    if generation.launches_closed():
        return False  # a stopping generation starts nothing more
    token = uuid.uuid4().hex
    candidate[_LAUNCH_CLAIM] = {"token": token, "wid": worker.wid, "lane": getattr(worker, "lane", LANE_PROJECT)}
    worker.busy_task_id = str(candidate.get("id") or "")
    if not generation.submit(functools.partial(_launch_job, queue, candidate, worker, token, generation),
                             workspace_preparation.ADMISSION_LANE):
        _release_launch(queue, candidate, worker, token)
        return False
    return None


def _launch_job(queue, candidate, worker, token: str, generation) -> None:
    """The admission-lane job of the reserving GENERATION: one attempt per acquisition slice until it
    put or was refused. A closing generation withdraws a launch that wrote no marks; one whose marks
    committed stays here, unresolved attempts included, until it is put or refused: a stop waits for
    this lane (``workspace_preparation.pause_admission``), and a launch released to a later assignment
    pass would be outside that wait. A refusal or an error after the marks still ends the job."""
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from supervisor import workspace_preparation
    from supervisor.schedule_occurrence import contention

    def attempt():
        return generation.wait_store(
            functools.partial(_launch_attempt, queue, candidate, worker, token, lane=True, generation=generation),
            controls=lambda: ({"detail": "generation closed"}
                              if generation.launches_closed() and _unsent(candidate) is None else None),
            busy=contention)

    outcome = False
    try:
        outcome = attempt()
        if outcome is None and _unsent(candidate) is not None:
            log.info("Worker start of %s committed but unresolved; retrying it on the admission lane",
                     candidate.get("id"))
        while outcome is None and _unsent(candidate) is not None:
            time.sleep(ACQUISITION_SLICE_SEC)
            outcome = attempt()
        if outcome is None:
            log.info("Worker start of %s unresolved; the next assignment pass retries it", candidate.get("id"))
    except workspace_preparation.PreparationStopped:
        log.info("Worker start of %s withdrawn: the supervisor generation is closing", candidate.get("id"))
    except Exception:
        log.exception("Scheduled worker start refused; authority or persistence unavailable")
    finally:
        if outcome is not True:
            _release_launch(queue, candidate, worker, token)


def _started_projection(beside=None) -> list:
    """Under Q: RUNNING plus launches reserved on the admission lane; caps and leases count both,
    as when the inline launch bound RUNNING before the next choice (a returned turn's, as its lane's row).
    ``beside``: a launch asking who else holds a folder, its own claim left out."""
    return list(_pool().RUNNING.values()) + [
        {"task": row, "lane": row[_LAUNCH_CLAIM].get("lane", LANE_PROJECT)}
        for row in _pool().PENDING if row.get(_LAUNCH_CLAIM) and row is not beside]


def _release_launch(queue, candidate, worker, token: str) -> None:
    """Under Q: release the row and slot only for this launch's exact claim.

    Entering put retires the claim, even if the put raises. A health job already
    holding the old slot may still replace it, but owns no released reservation.
    """
    from supervisor.queue_timeouts import deadline_marker

    with queue._queue_lock:
        if (candidate.get(_LAUNCH_CLAIM) or {}).get("token") != token:
            return
        if (_unsent(candidate) is not None and (deadline_marker(candidate) is not None
                or queue._task_deadline_ts(candidate, missing=float("inf")) <= time.time())
                and any(row is candidate for row in queue.PENDING)):
            _lend_unsubmitted_deadline(candidate)
        candidate.pop(_LAUNCH_CLAIM, None)
        if worker.busy_task_id == str(candidate.get("id") or ""):
            if getattr(worker, "reaping", False):
                worker.released_launch_task_id = worker.busy_task_id
            worker.busy_task_id = None


def _lend_unsubmitted_deadline(task) -> bool:
    """Under Q, lend the unsent, unmirrored witness at refusal/release or expiry of an unclaimed row."""
    from supervisor.queue_timeouts import _retain_unsubmitted_deadline

    witness = _unsent(task)
    before = None if witness is None else witness["unsubmitted"]
    if not before or not before.get("unmirrored"):
        return False
    if not _retain_unsubmitted_deadline(task, before, unmirrored=True):
        return False
    _COMMITTED_UNSENT.pop(str(task.get("id") or ""), None)
    return True


def _launch_claim_held(queue, candidate, worker, token: str) -> bool:
    """Under Q: the row is still queued with this claim and the slot is still this live, ready worker."""
    from supervisor.worker_pool_lifecycle import worker_ready

    return ((candidate.get(_LAUNCH_CLAIM) or {}).get("token") == token
            and any(row is candidate for row in _pool().PENDING)
            and _pool().WORKERS.get(worker.wid) is worker and worker.busy_task_id == str(candidate.get("id") or "")
            and worker_ready(worker) and getattr(worker, "active_capacity", True))


def _launch_attempt(queue, candidate, worker, token: str, *, lane: bool, generation=None,
                    off_q: Optional[ExitStack] = None) -> Optional[bool]:
    """One launch attempt: the schedule control, the durable steps under the root's launch lock,
    then the put under Q and the schedule's table hold. The chooser read the same gates with the same functions
    (``dispatch_choice``); these reads are the ones that authorize, each under its own owner's hold.

    No put before every durable step lands (``_commit_launch``, ``_mark_launch_row``). The start
    fence tries its table, control and store acquisitions once (``automatic_acquisitions``):
    contention, an unresolved commit or an unwritten row mark (None: still demand, this process
    retries it) ends the attempt with the same unsent row (the lane retries after a slice; the
    inline path defers to the next pass); False is a refusal. First it reads for itself who writes
    the folder it wants through a delegated run (``read_writers``): its place keeps other trees out by
    then, so whoever worked there before has left its runs in custody. Only then is a move applied
    (``readmit_placement``). On the lane the put follows a memory-only revalidation under Q. A closed
    reserving generation refuses before the marks; marks it committed while open finish their put.
    Once the put is entered the worker owns the task, even if the put raised: it is bound
    RUNNING/busy, so Stop, completion and worker health settle it before reuse.
    """
    import copy
    from types import SimpleNamespace
    from ouroboros.owner_pause import launch_admission
    from ouroboros.project_lease import (
        candidate_is_leasable, folder_file_ids, keep_file_ids, keep_spellings, lane_holders,
        read_spellings, read_writers, wants_folder,
    )
    from ouroboros.project_placement import execution_placement, placement_blocked, readmit_placement
    from supervisor.followup_policy import scheduled_start
    from supervisor.queue import bindings_before_q
    from supervisor.queue_schedules import automatic_acquisitions
    from supervisor.queue_timeouts import _pending_continuation, deadline_marker
    from supervisor.dispatch_choice import _app_stop_retry_selector, _root_resume, resume_admits, resume_read
    from supervisor.schedule_occurrence import contention

    witness = _unsent(candidate)
    with ExitStack() as after_launch, automatic_acquisitions():
        notices = after_launch if lane else off_q
        # The schedule owner's control (origin Stop, hold, binding) is read before any durable
        # step, under its own short table hold; the put re-reads it inside that hold below.
        with scheduled_start(queue.DRIVE_ROOT, candidate) as allowed:
            if not allowed:
                return False
        moved = "_placement_folder" in candidate  # as its claim judged it
        foldered = moved or wants_folder(candidate)
        # The chooser may have missed an alias on either side. The inline path still owns
        # Q from the decision and uses its off-lock observations.
        spelled = read_spellings(candidate) if lane and foldered else None
        file_ids = folder_file_ids(spelled) if spelled is not None else {}
        writers = read_writers(queue) if foldered else {}
        with bindings_before_q(queue.DRIVE_ROOT, fresh=lane) if moved else nullcontext(), queue._queue_lock:
            if (placement_blocked(queue.DRIVE_ROOT, candidate)
                    or lane and not _launch_claim_held(queue, candidate, worker, token)):
                return False
            if spelled is not None:
                keep_spellings(candidate, spelled)
                keep_file_ids(candidate, spelled, file_ids)
            beside, pending = _started_projection(beside=candidate), _pool().PENDING
            free = (readmit_placement(queue.DRIVE_ROOT, candidate, running=beside, pending=pending, writers=writers)
                    if moved else
                    not foldered or candidate_is_leasable(candidate, lane_holders(beside, pending, writers=writers)))
            if not free:
                return None if any(contention(reading["error"]) for reading in writers.values()) else False
            resume = _root_resume(queue, candidate)
        # The root's launch lock and its control reads (owner Pause, sleep grants) wait for nothing
        # and run OUTSIDE Q; Q-holders take this lock non-blocking, so the order never blocks.
        with launch_admission(SimpleNamespace(
                task_id=candidate.get("id"), root_task_id=candidate.get("root_task_id"),
                budget_drive_root=candidate.get("budget_drive_root") or queue.DRIVE_ROOT),
                root_resume=resume, wait=False):
            unsubmitted = None if witness is None else witness["unsubmitted"]
            with queue._queue_lock:
                if generation is not None and generation.launches_closed() and witness is None:
                    return False  # a stopping generation writes no marks: the row stays never-started
                if placement_blocked(queue.DRIVE_ROOT, candidate):
                    return False
                if unsubmitted is not None and _deadline_refuses_launch(
                        queue, candidate, unsubmitted=unsubmitted if "claim" in unsubmitted else None):
                    return False  # a committed, never-put launch expires on its own pre-commit claim
                app_stop_hold = _app_stop_working_hold(candidate)
                claim_source = (witness is None and queue._task_deadline_ts(candidate)
                                and _pending_continuation(candidate) == "_working_recovery")
            if claim_source:
                # Only the mark's projector can add the prior owner to this
                # source. A best-effort expiry read can fail before its write succeeds.
                root = pathlib.Path(candidate.get("budget_drive_root") or queue.DRIVE_ROOT).resolve()
                unsubmitted = copy.deepcopy({"task_id": candidate["id"], "task_attempt": candidate["_attempt"],
                    "source": candidate["_working_recovery"], "data_root": str(root),
                    "unmirrored": app_stop_hold is not None})
            from ouroboros.server_restart import agent_restart_boundary, agent_restart_holds

            if not agent_restart_boundary.acquire(blocking=False):
                return None  # the inline caller may own Q: never wait behind an off-lane commit
            try:
                if witness is None and agent_restart_holds(candidate):  # its store read inside the boundary, off Q
                    return False
                projections = _commit_launch(queue, candidate, unsubmitted)
            finally:
                agent_restart_boundary.release()
            if projections is None or projections is False:
                return projections  # unresolved (None) or refused (False): the same row stays queued
            if witness := _unsent(candidate):
                unsubmitted = witness["unsubmitted"]
            from ouroboros.obligations import drive_started
            phase_generation = uuid.uuid4().hex
            drive_started(_pool().DRIVE_ROOT, {**candidate, "_phase_generation": phase_generation})
            if app_stop_hold is None:
                _mirror_assigned_running_status(candidate)
                publish_mirror = None
                assignment_fields = {}
            else:
                prepared = dict(candidate)
                publish_mirror = _mirror_assigned_running_status(prepared, defer=True)
                assignment_fields = {key: value for key, value in prepared.items() if candidate.get(key) is not value}
            from ouroboros.project_lease import without_folder_observations
            from ouroboros.server_control import panic_termination_requested

            selector = _app_stop_retry_selector(candidate)
            selection = resume_read(queue, candidate) if lane and not selector else None
            with bindings_before_q(queue.DRIVE_ROOT, fresh=lane), ExitStack() as final_q:
                with scheduled_start(queue.DRIVE_ROOT, candidate) as allowed, ExitStack() as stop_guard:
                    if not allowed:
                        return False
                    if selector:
                        selection = resume_read(queue, candidate, cancel_guard=stop_guard)
                    # A Stop can already hold Q and be waiting on this projection. Never wait back.
                    if not queue._queue_lock.acquire(blocking=not selector):
                        return None
                    final_q.callback(queue._queue_lock.release)
                    if (placement_blocked(queue.DRIVE_ROOT, candidate)
                            or generation is not None and generation.launches_closed() and _unsent(candidate) is None
                            or _app_stop_working_hold(candidate) is not app_stop_hold
                            or _app_stop_retry_selector(candidate) != selector
                            or lane and not _launch_claim_held(queue, candidate, worker, token)):
                        return False
                    if app_stop_hold is not None and deadline_marker(candidate) is not None:
                        _refuse_app_stop_handoff(candidate, app_stop_hold, {"error": "deadline_passed"})
                        return False
                    holders = lane and wants_folder(candidate) and lane_holders(
                        _started_projection(beside=candidate), _pool().PENDING, writers=writers) or {}
                    if lane and (execution_placement(queue.DRIVE_ROOT, candidate) or _candidate_ineligible(
                            queue, candidate, float("inf"), list(_pool().RUNNING.values()), own_claim=token,
                            holders=holders)):
                        return False
                    if (lane or selector) and not resume_admits(queue, candidate, selection):
                        return False
                    if not selector and _deadline_refuses_launch(queue, candidate, unsubmitted=unsubmitted):
                        return False
                    if not _mark_launch_row(candidate, projections):
                        return None  # committed, row mark unwritten: the same process retries it
                    continuation = (candidate.get("_owner_wait_resume") or candidate.get("_budget_pause_resume")
                                    or candidate.get("_working_recovery") or {})
                    carry_at = time.time() if app_stop_hold is not None else None
                    launched = _settled_running_task({**candidate, **assignment_fields} if assignment_fields
                                                     else candidate, continuation, now=carry_at)
                    launched["_phase_generation"] = phase_generation  # same-ID Resume can reuse its attempt and worker
                    packet = without_folder_observations(launched)
                    packet.pop(_LAUNCH_CLAIM, None)
                    packet.pop("_placement_workspace_check", None)
                    if "released_hold" in (grant := packet.get("_budget_pause_resume") or {}):  # the queue's rollback
                        packet["_budget_pause_resume"] = {k: v for k, v in grant.items() if k != "released_hold"}
                    if selector and panic_termination_requested():
                        return False
                    if app_stop_hold is not None:
                        from supervisor.budget_resume_unstarted import _retry_clock_refusal

                        refusal = _retry_clock_refusal(candidate, now=time.time(), launched=packet)
                        if refusal:
                            mark = next((p.dispatch_mark for p in projections if hasattr(p, "dispatch_mark")), "")
                            notice = _refuse_app_stop_handoff(candidate, app_stop_hold, refusal, dispatch_mark=mark)
                            if notice and notices is not None:
                                notices.callback(_tell_app_stop_lifetime_refused, queue, candidate, notice)
                            return False
                    elif selector and queue._task_deadline_ts(candidate, missing=float("inf")) <= time.time():
                        return False  # an exact park keeps its separately checked, frozen execution clock
                    # The handoff boundary: from here this worker may hold the task.
                    _COMMITTED_UNSENT.pop(str(candidate.get("id") or ""), None)
                    worker.quiescence_token = ""
                    worker.quiescence_confirmed = False
                    launched["_execution_dispatched_at"] = packet["_execution_dispatched_at"] = time.time()
                    try:
                        worker.in_q.put(packet)
                    except Exception:
                        log.exception("Handoff of %s raised after entering the worker queue; it stays bound to "
                                      "worker %s until that worker reports or is reaped", candidate.get("id"),
                                      getattr(worker, "wid", "?"))
                candidate.pop("_execution_handoff_sec", None)
                candidate.update(launched)
                if lane:
                    candidate.pop(_LAUNCH_CLAIM, None)
                    _bind_running(queue, candidate, worker)
            if publish_mirror is not None:  # the put was entered, even if it raised
                from ouroboros.store import acquisition_budget

                with acquisition_budget(0):
                    publish_mirror()
            return True


def _bind_running(queue, task, worker) -> None:
    """Under Q, after the put: the row leaves PENDING, the worker and RUNNING own it, the snapshot says so.
    A conversation carrier's row takes the lane's facts (``conversation_lane.returned_row_facts``)."""
    from supervisor.conversation_lane import returned_row_facts

    _pool().PENDING[:] = [row for row in _pool().PENDING if row is not task]
    worker.busy_task_id = task["id"]
    now_ts = time.time()
    dispatched_at = task.pop("_execution_dispatched_at", now_ts)
    resume = task.get("_owner_wait_resume") or task.get("_budget_pause_resume") or task.get("_working_recovery") or {}
    sleeping = resume.get("sleep_exclusion_since") or native_sleep_started_at(task.get("_owner_wait_resume"))
    lane = returned_row_facts(task) if getattr(worker, "lane", LANE_PROJECT) == LANE_CONVERSATION else {}
    _pool().RUNNING[task["id"]] = {
        "task": _settled_running_task(task, resume), "worker_id": worker.wid,
        "started_at": float(resume.get("started_at") or dispatched_at), "last_heartbeat_at": now_ts,
        "last_progress_at": now_ts,
        **({"model_wait_quota_clock": dict(resume["model_wait_quota_clock"])}
           if resume.get("model_wait_quota_clock") else {}),
        # Separate paused-interval carrier (#1196): the original started_at is untouched;
        # lifetime rails subtract this. ONE reader for either handoff: a budget grant names it
        # ``paused_duration_sec``, an owner-wait restart ``budget_paused_sec``.
        "budget_paused_sec": budget_paused_seconds(resume),
        **({"sleep_parked_at": float(sleeping)} if sleeping is not None else {}),
        "soft_sent": False, "attempt": int(task.get("_attempt") or 1), **lane,
        "phase_generation": str(task.get("_phase_generation") or ""),
    }
    # A started task publishes no row: its own card says so (the agent's `task_started` live event).
    queue.persist_queue_snapshot(reason="assign_task")


def _foreign_roots_refused(candidate) -> bool:
    """A restored row whose stored roots name another install never launches here (an explicit move
    makes it ours); its own task row names the other install once, written on the admission lane."""
    from ouroboros.install_identity import foreign_task_refusal

    refusal = foreign_task_refusal(candidate)
    if refusal is None:
        candidate.pop("_foreign_root_disclosed", None)
        return False
    disclose_foreign_root(_pool().DRIVE_ROOT, candidate, refusal)
    return True


def disclose_foreign_root(root, candidate, refusal) -> None:
    """Boot and assignment share the one off-Q disclosure for a refused row."""
    if candidate.get("_foreign_root_disclosed") != str(refusal):
        candidate["_foreign_root_disclosed"] = str(refusal)
        from ouroboros.install_identity import disclose_foreign_task
        from supervisor import workspace_preparation

        generation = workspace_preparation.current_generation()
        if generation is not None and not generation.closed():
            generation.submit(functools.partial(disclose_foreign_task, root, str(candidate.get("id") or ""), refusal),
                              workspace_preparation.ADMISSION_LANE)


_PAID_AT_LIMIT: Dict[str, Optional[bool]] = {}  # this tick's off-Q answers by task id (``_price_queue_at_limit``)
# The (payer root, error type, a lock's reason, else the error's words) whose unanswered ledger the pass warned of: a
# lock by its kind, its words carrying the wait a busy store measured (``usage_store._typed``). Never evicted.
_UNANSWERED_LOGGED: set = set()


def _payer(row: Dict[str, Any]) -> pathlib.Path:
    """The ledger a queued row's money is decided on: its payer (``usage_origin.payer_root``: the row's, else its
    metadata's, as its worker reads it), else the pool's own root."""
    return pathlib.Path(payer_root(row, _pool().DRIVE_ROOT))


def _asked(row: Dict[str, Any], remaining: float) -> bool:
    """Whether this tick decides a queued row's money (``_price_queue_at_limit``): its payer is the pool's own root at
    this tick's reached limit (``remaining``) or another root, whose own read answers; unless another owner decides it:
    its pause, a hold (no second pause row over it; an admission's: no receipt), its owner wait (the checkpoint
    restores; the loop keeps its budget stop) or the owner's fresh input, its worker's start gate's
    (``usage_admission.start_gate_owns``)."""
    named, pool = payer_root(row), _pool().DRIVE_ROOT  # a funded tick asks nothing of a row its pool pays
    if remaining > 0 and (not named or str(named) == str(pool) or pathlib.Path(named) == pathlib.Path(pool)):
        return False  # (a path only for the pool's root named in another spelling)
    from ouroboros.usage_admission import start_gate_owns

    return not (row.get("_prior_terminal_unchecked") or isinstance(row.get("_budget_pause"), dict)
                or row.get("_owner_wait_resume") or start_gate_owns(row)
                or budget_hold_fact(row) is not None or continuation_refusal(row) or row.get(ADMISSION_RECEIPT_HOLD))


def _price_queue_at_limit(remaining: float) -> bool:
    """Off Q, once a tick: owner 2A's one question for every queued row this tick decides (``_asked``), on that row's
    own payer root: one ``usage_admission.global_limit_refusals`` per distinct root (``read="warm"``: no tariff is read
    on this thread), whose quick read answers a root with room with no tariff at all. Under Q the pause sweep and the
    chooser read only this map: a row it does not name, or whose tariff is being read, waits this tick. Another payer's
    ledger is read within the display wait, never the loop's exact deadline, and one that cannot answer leaves only its
    own rows waiting, warned of once per root and error in this process (``_UNANSWERED_LOGGED``), its repeats at
    debug. A row whose roots name another install is never priced: the chooser's ownership decision
    (``install_identity.foreign_task_refusal``) comes first, so no read touches that install's ledger, and the chooser
    refuses and names the row as before. False: the pool's own money read failed, and the tick stops as for an
    unavailable money authority."""
    from ouroboros.install_identity import foreign_task_refusal
    from ouroboros.runtime_limits import USAGE_DISPLAY_LOCK_TIMEOUT_SEC
    from ouroboros.usage_admission import global_limit_refusals

    _PAID_AT_LIMIT.clear()
    pool = pathlib.Path(_pool().DRIVE_ROOT)
    roots: Dict[pathlib.Path, Dict[str, Any]] = {}
    with _queue_lock:
        for row in _pool().PENDING:
            if _asked(row, remaining):
                roots.setdefault(_payer(row), {})[str(row.get("id") or "")] = dict(row)
    for root, rows in roots.items():
        rows = {key: row for key, row in rows.items() if foreign_task_refusal(row) is None}
        if not rows:
            continue  # no row to answer: no read
        try:
            _PAID_AT_LIMIT.update(global_limit_refusals(
                rows, root=root, read="warm", wait=None if root == pool else USAGE_DISPLAY_LOCK_TIMEOUT_SEC))
        except Exception as exc:
            if root == pool:
                log.error("Task assignment blocked: monetary authority unavailable", exc_info=True)
                return False
            seen = (str(root), type(exc).__name__, getattr(exc, "reason", None) or str(exc))
            (log.debug if seen in _UNANSWERED_LOGGED else log.warning)(
                "Queued rows paying from %s wait this tick: its ledger did not answer (%s)", root, exc)
            _UNANSWERED_LOGGED.add(seen)
    return True


def _candidate_ineligible(queue, candidate, remaining, running, *, selected=(), holders=None,
                          unresolved_invalid_id_set=(), own_claim: str = "", stat: bool = True, ancestry=None) -> bool:
    """The chooser's memory gates over one queued row, cheapest first, then the few stat reads a row they admitted
    pays (``stat``; the store gates are ``dispatch_choice``'s, read outside Q); also the launch's revalidation under Q
    (``own_claim``: the revalidating launch's own token, the one claim that does not exclude the row). Side-effect free
    except that a moved room's binding refreshes the row's room and folder and a foreign root is named once, off Q."""
    from ouroboros.project_lease import candidate_is_leasable, lane_holders, needs_turn_project
    from ouroboros.project_placement import placement_blocked, refresh_pending_placement
    from ouroboros.config import get_max_active_subagents_per_root
    from supervisor.conversation_lane import resumes_on_lane
    from supervisor.evolution_lifecycle import evolution_block_reason
    from supervisor.pool_admission import acting_children
    from supervisor.task_lifecycle import root_cancellation_fenced
    from supervisor.consciousness_carriers import autonomous_work_enabled

    task_id = str(candidate.get("id") or "")
    root_task_id = str(candidate.get("root_task_id") or "").strip()
    claim = candidate.get(_LAUNCH_CLAIM) or {}
    if (task_id in selected or task_id in _pool().STOP_OWED
            or placement_blocked(queue.DRIVE_ROOT, candidate)
            or candidate.get("_owner_hold") or candidate.get("_prior_terminal_unchecked")
            or candidate.get("_project_admission_restore_hold") or candidate.get(ADMISSION_RECEIPT_HOLD)
            or isinstance(expiry := candidate.get("_terminalization_retry"), dict) and expiry.get("unsubmitted_launch")
            or claim and claim.get("token") != own_claim
            or not own_claim and restart_holds_root(candidate)):
        return True
    if _pool()._invalid_depth_deferred(candidate, unresolved_invalid_id_set):
        return True
    if str(candidate.get("type") or "") == "evolution" and evolution_block_reason():
        return True  # it cannot run here: queued until its cancel is saved, or kept for its checkout
    from ouroboros.deployment_extensions import queue_held

    if queue_held():  # a deployment's hold: queued work waits for its required extensions; the carrier rechecks
        return True
    if (isinstance(candidate.get("_budget_pause"), dict) or budget_hold_fact(candidate) is not None
            or continuation_refusal(candidate) or archive_source_state(candidate)):
        # Durable #1196 hold: sibling unselected after root release, unrestorable continuation, failed grant
        # revocation or saved work its archive still owes or lost. Selection must be recorded before assignment.
        return True
    if (root_task_id in queue.BUDGET_ROOT_FENCES
            and not candidate.get("_owner_wait_resume")
            and not candidate.get("_budget_pause_resume")
            # One member explicitly selected against THIS fence is admitted; the latch stays up for the rest (Q9).
            and not budget_fence_selected(candidate, queue.BUDGET_ROOT_FENCES.get(root_task_id))):
        return True
    if (root_cancellation_fenced(candidate, root_task_id or task_id, ancestry)
            or _direct_actor_still_registered(task_id)):
        # A cancelled ancestor, or the direct actor that parked this id has not released its registry entry yet:
        # no second live actor for one id.
        return True
    if candidate.get("_presence_turn") and not claim and any(
            w.busy_task_id == task_id for w in _pool().WORKERS.values()):
        # The carrier that parked this Presence turn still holds its slot until its own settlement (#2566).
        return True
    if str(candidate.get("delegation_role") or "") == "subagent":  # the owner's number counts acting children
        limit = get_max_active_subagents_per_root()
        if (limit is not None and acting_children(root_task_id, running) >= limit
                and not _pool()._assignment_depth_reservation_admits(candidate, running)):
            return True
    if stat and (not refresh_pending_placement(_pool().DRIVE_ROOT, candidate, lane=True)
                 or needs_turn_project(candidate)):  # no detached worker may pick a new folder after the lane check
        return True
    if not resumes_on_lane(candidate):  # my human's returned turn takes no folder lane (its lane's carrier takes it)
        holders = holders if holders is not None else lane_holders(running, _pool().PENDING)
        if not candidate_is_leasable(candidate, holders):
            return True
    if not stat:
        return False
    if (_foreign_roots_refused(candidate) or not autonomous_work_enabled(candidate, _pool().DRIVE_ROOT)
            or not _pool().repo_writer_task_allowed(candidate)):
        return True
    # Owner 2A: $0 work keeps running at the limit; its every send still meets reserve_attempt. The tick's off-Q answer
    # on the row's own payer decides (``_price_queue_at_limit``): one it asks but does not name, or whose tariff is
    # being read, waits.
    return _asked(candidate, remaining) and _PAID_AT_LIMIT.get(task_id) is not False


def _assign_returned_turns(queue, remaining, unresolved_invalid_id_set) -> bool:
    """My human's returned turns take the conversation lane's idle carriers, never a project slot (#2870).

    The one predicate of queued work (``dispatch_choice.choose`` over this lane's rows: holds, money, Stop,
    placement, the launch's store gates, C2 and its repair), the launch and its revalidation, without what binds the
    project pool alone: its fence, the owner's cap and the folder lane. A dispatchable turn left without an idle
    carrier is the lane's to start one for. False: the chooser blocked. The caller holds no lock."""
    from supervisor.conversation_lane import note_returns_waiting, owner_turn, ready_idle_carrier
    from supervisor.dispatch_choice import choose

    waiting = set()

    def offer(task, off_q):
        carrier = ready_idle_carrier(for_owner=owner_turn(task))
        if carrier is None:
            waiting.add(str(task.get("id") or ""))
        elif _claim_worker_launch(queue, task, carrier, off_q=off_q) is True:
            _bind_running(queue, task, carrier)

    if choose(queue, remaining, unresolved_invalid_id_set, offer_turn=offer) is None:
        return False
    with _queue_lock:
        note_returns_waiting(len(waiting))
    return True


def assign_tasks() -> None:
    """Grant warm returns, assign returned turns and project work, then reconcile the eligible lanes."""
    from supervisor.conversation_lane import reconcile_without_project_assignment
    from supervisor.worker_owner_wait import grant_warm_returns
    from supervisor.worker_pool_lifecycle import _WORKER_LIFECYCLE_LOCK, reconcile_worker_capacity

    # The loop never waits behind an off-loop respawn or generation stop holding the lifecycle
    # serializer (teardowns kill and join outside it): the whole turn defers to the next tick, so
    # fresh work cannot overtake a Resume, and growth (below) is recomputed next tick the same way.
    if not _WORKER_LIFECYCLE_LOCK.acquire(blocking=False):
        return
    try:
        grant_warm_returns()
    finally:
        _WORKER_LIFECYCLE_LOCK.release()
    passed = _assign_before_capacity()
    if passed is None or not _WORKER_LIFECYCLE_LOCK.acquire(blocking=False):
        return
    try:
        if passed is _CONVERSATION_ONLY:
            reconcile_without_project_assignment()
        else:
            reconcile_worker_capacity(*passed)
    finally:
        _WORKER_LIFECYCLE_LOCK.release()


def _a_stop_ends_it(task: Dict[str, Any]) -> bool:
    """Whether a Stop owns a queued row's end: the row's own, or a cascade over the tree above it that has not reached the
    row yet (a Wrap up's too: it stops the helpers at once). Its custody saves what the work left, which nobody does
    after an end. A Stop that cannot be read now counts as one: the row waits for the next pass."""
    from ouroboros.cancel_intents import ancestor_stop_pending, read_active_intents, strict_parent_reader

    task_id, parent = str(task.get("id") or ""), str(task.get("parent_task_id") or "").strip()
    (intents, unseen), stored = read_active_intents(_pool().DRIVE_ROOT), strict_parent_reader(_pool().DRIVE_ROOT)
    try:
        return task_id in intents or task_id in _pool().STOP_OWED or ancestor_stop_pending(
            task_id, str(task.get("root_task_id") or task_id), intents, unseen,
            lambda above: parent if above == task_id else stored(above), wrap_up=True)
    except Exception:
        log.debug("Whether a Stop covers queued task %s cannot be read now", task_id, exc_info=True)
        return True


def _end_unless_stopped(task: Dict[str, Any], result_root: pathlib.Path, status: str, *,
                        _field_projector: Callable = lambda _current, end: end, **fields: Any) -> bool:
    """Write a queued row's end, and nothing where a Stop owns it. The look and the write hold the Stops' own lock, so
    none is accepted between them; a lock or a store that is busy raises and leaves the row to the next pass."""
    from ouroboros.cancel_intents import cancellation_projection_lock
    from ouroboros.store import acquisition_budget
    from ouroboros.task_results import write_task_result

    stopped = [True]

    def publish(write, *args, wait, **kwargs):
        with cancellation_projection_lock(_pool().DRIVE_ROOT, wait=False), acquisition_budget(0):
            stopped[0] = _a_stop_ends_it(task)
            return write(*args, **kwargs)

    write_task_result(result_root, str(task.get("id") or ""), status, _publication=publish,
                      _field_projector=lambda current, end: None if stopped[0] else _field_projector(current, end),
                      **fields)
    return not stopped[0]


def _assign_before_capacity():
    """Return None to stop the tick, _CONVERSATION_ONLY for the project fence, else the project pass."""
    from ouroboros.store_hot_facts import statuses_ahead
    from ouroboros.task_results import (STATUS_CANCELLED, STATUS_FAILED, STATUS_SCHEDULED,
                                        observed_cancel_axes, write_task_result)
    from supervisor import queue
    from supervisor.conversation_lane import note_returns_waiting, resumes_on_lane
    from supervisor.dispatch_choice import run_pass
    from supervisor.state import budget_remaining

    _tick_parked_work(queue)  # custody observation may wait on a remote operation
    st = _pool().load_state()  # the state file, and below the money projection, are read outside Q
    # The cancel hygiene's one statuses() SELECT is read here, before Q; rows queued since are read under it.
    with statuses_ahead(_pool().DRIVE_ROOT, [row.get("id") for row in list(_pool().PENDING)]), _queue_lock:
        # Custody wins; quarantine malformed depth before budget/lease filters. This queue
        # hygiene runs under a fenced pool too: only assignment and growth wait for Restart.
        if not _pool()._drop_cancelled_pending():
            log.error("Task assignment blocked: cancellation authority or custody state is indeterminate")
            queue.persist_queue_snapshot(reason="cancellation_authority_indeterminate")
            return None
        _pool()._retry_terminalization_pending_for_assignment(queue)
        from supervisor.task_admission import revalidate_project_holds
        revalidate_project_holds()
        _forget_departed_launches(_pool().PENDING)
        invalid_ids, unresolved_invalid_ids = _pool()._quarantine_invalid_pending_depths()
        unresolved_invalid_id_set = set(unresolved_invalid_ids)

        if invalid_ids:
            queue.persist_queue_snapshot(reason="invalid_task_depth")
        if unresolved_invalid_ids:
            log.error(
                "Invalid-depth rows deferred until terminal custody is available; continuing assignment for other tasks: %s",
                ", ".join(unresolved_invalid_ids),
            )

        fenced = bool(_pool()._WORKER_POOL_DISABLED_REASON)  # the project pool's fence, never the lane's
        if fenced and not any(resumes_on_lane(task) for task in _pool().PENDING):
            note_returns_waiting(0)
            return _CONVERSATION_ONLY
    try:  # every loop tick: ride the snapshot; a refusal re-reads exactly, reserve_attempt is the gate
        remaining = budget_remaining(st, strict=True, allow_stale=True)  # this tick refuses at zero
    except Exception:
        log.error("Task assignment blocked: monetary authority unavailable")
        return None
    if not _price_queue_at_limit(remaining):
        return None
    with _queue_lock:
        if any(answer is True for answer in _PAID_AT_LIMIT.values()):  # a payer's reached limit refuses a row
            planned = []
            for task in _pool().PENDING:
                if fenced and not resumes_on_lane(task) or _pool()._invalid_depth_deferred(task, unresolved_invalid_id_set):
                    continue  # (a fenced pool's own rows wait for Restart)
                task_id = str(task.get("id") or "")
                if not _asked(task, remaining) or _PAID_AT_LIMIT.get(task_id) is not True:
                    continue  # owner 2A: $0 work is neither paused nor stripped of its grant; undecided waits a tick
                if isinstance(task.get("_budget_pause_resume"), dict):
                    # Money vanished between the grant and this dispatch: the
                    # single-use grant returns to its exact pause, never to a
                    # pre-dispatch replay or a terminal.
                    from supervisor.queue_transitions import revoke_exact_budget_resume

                    revoke_exact_budget_resume(task, "budget_exhausted_before_dispatch")
                    queue.persist_queue_snapshot(reason="budget_exact_resume_revoked")
                    continue
                cost_fields = _pool().reconstruct_task_cost(task_id, fields=True, drive_root=_payer(task))
                if cost_fields.get("cost_accounting_status") != "available":
                    log.error("Budget pause blocked: task attempt history unavailable for %s", task_id)
                    return None
                from supervisor.restart_retention import returned_before_body
                from supervisor.restart_returns import its_places_alone

                returned = returned_before_body(task)
                if returned is None:
                    continue  # unreadable this once: it proves nothing, and the row waits for the next pass
                seed = bool(returned.get("seed_return"))  # D5: its given-back attempt never put
                retry_lineage = bool(
                    int(task.get("_attempt") or 1) > 1 and not seed
                    or task.get("original_task_id") or task.get("timeout_retry_from")
                )
                ends = its_places_alone(task, _pool().DRIVE_ROOT)  # nobody could press Resume there: it ends, as at its start
                replay_safe = not ends and (
                    (task.get("admitted_dispatch") == "none" or _unsent(task) is not None or seed  # never put here
                     or "dispatch_mark" in returned)  # or its one body called no model before the limit
                    and int(cost_fields.get("total_rounds") or 0) == 0
                    and not bool(cost_fields.get("ledger_integrity_degraded"))
                    and not retry_lineage
                )
                # Owner 4A: a row that already dispatched is HELD, nonterminal, when it carries saved work to
                # continue (its Resume and launch revalidate that source). Holding grants no replay: a row with
                # nothing saved keeps the honest terminal below.
                held = not ends and not replay_safe and "_working_recovery" in task
                pause = {
                    "status": "paused_before_dispatch" if replay_safe or held else "resource_limited",
                    "scope": "global",
                    "physical_calls": int(cost_fields.get("total_rounds") or 0),
                    "replay_safe": replay_safe,
                    **({"continuation": "working"} if held else {}),
                    "auto_resume": False,
                    "resume_policy": "manual_same_generation" if replay_safe or held else "cancel_or_new_run",
                    "paused_at": _pool().utc_now_iso(),
                }
                planned.append((task, pause, cost_fields))
            newly_paused, held_ids, terminal_ids = [], [], []
            for task, pause, cost_fields in planned:
                task_id = str(task.get("id") or "")
                result_root = _payer(task)
                try:
                    if pause["replay_safe"]:
                        task["_budget_pause"] = pause
                        newly_paused.append(task_id)
                        write_task_result(
                            result_root, task_id, STATUS_SCHEDULED,
                            reason_code="budget_exhausted", resource_limit=pause,
                        )
                    elif pause.get("continuation"):
                        task["_budget_pause"] = pause
                        held_ids.append(task_id)
                        write_task_result(
                            result_root, task_id, STATUS_SCHEDULED,
                            reason_code="budget_exhausted", resource_limit=pause,
                            result=("Budget limit reached after prior dispatch; the saved work is held and an "
                                    "explicit Resume continues the same task."),
                            **cost_fields,
                        )
                    elif _end_unless_stopped(
                            task, result_root, STATUS_FAILED, reason_code="budget_exhausted", resource_limit=pause,
                            result="Budget exhausted after prior dispatch; cancel or start a new run.", **cost_fields):
                        _pool()._emit_task_done_terminal(
                            task, task_id, "failed", reason_code="budget_exhausted",
                            cost_fields=cost_fields,
                        )
                        terminal_ids.append(task_id)
                except Exception:
                    log.error("Failed to project budget stop for %s", task_id, exc_info=True)
            if terminal_ids:
                terminal = set(terminal_ids)
                _pool().PENDING[:] = [task for task in _pool().PENDING if str(task.get("id") or "") not in terminal]
            if newly_paused or held_ids or terminal_ids:
                _pool().append_jsonl(
                    _pool().DRIVE_ROOT / "logs" / "events.jsonl",
                    {
                        "ts": _pool().utc_now_iso(),
                        "type": "budget_tasks_paused",
                        "scope": "global",
                        "task_ids": newly_paused + held_ids,
                        "held_saved_work_task_ids": held_ids,
                        "resource_limited_task_ids": terminal_ids,
                        "auto_resume": False,
                    },
                )
                if st.get("owner_chat_id"):
                    from ouroboros.host_notice import phrase
                    from supervisor.month_return import paused_words
                    text, said = phrase("dispatch_budget_pause", paused_words())
                    _pool().send_with_budget(
                        int(st["owner_chat_id"]), f"🚫 {text}", progress_meta=said,
                        role="system", system_type="budget_notice")
                queue.persist_queue_snapshot(reason="budget_paused_before_dispatch")
            # Selection still runs (and repairs stale grants); capacity upkeep stays possible at zero money.

        # Evolution is hard-blocked in light runtime mode and in an installed package here too: a restored or
        # pre-switch row never runs. It leaves the queue once its cancel is saved: until then no launch takes it
        # (``_candidate_ineligible``) and the next pass writes it again; a Stop on it ends it itself.
        # In a package that end is for a cycle that never started. One that ran or saved work is its checkout's: it
        # stays queued under its own id and that same gate until the checkout returns or a Stop ends it.
        from supervisor.evolution_lifecycle import evolution_block_reason, evolution_block_notice
        from supervisor.restart_retention import never_started
        evo_block = "" if fenced else evolution_block_reason()
        # An installed package's cause is its own sentence: no light-mode policy refused it.
        light = bool(evo_block) and evolution_block_notice()["notice"]["code"] == "evolution_light_mode"
        # Its own cause, never a budget pause the row still carries; its other axes stay.
        def light_mode_cancel(row, fields):
            return {**fields, "outcome_axes": observed_cancel_axes(
                row.get("outcome_axes"), status=STATUS_CANCELLED, reason_code=STATUS_CANCELLED,
                **({"cancel_policy_reason": "evolution_disabled_in_light_mode"} if light else {}))}
        kept_ids = set(unresolved_invalid_id_set)
        for task in list(_pool().PENDING) if evo_block else ():
            if str(task.get("type") or "") != "evolution" or _pool()._invalid_depth_deferred(task, kept_ids):
                continue
            task_id = str(task.get("id") or "").strip() or "<missing-task-id>"
            if not light and (int(task.get("_attempt") or 1) > 1 or not never_started(task)):
                kept_ids.add(task_id)  # a later attempt ran before, even if its launch came back
                continue
            try:
                if not _end_unless_stopped(task, _pool().DRIVE_ROOT, STATUS_CANCELLED, _cancel_observed=True,
                                           reason_code=STATUS_CANCELLED, _field_projector=light_mode_cancel,
                                           result="Evolution is off while Access is Light." if light
                                           else evo_block.removeprefix("🧬 ")):
                    kept_ids.add(task_id)
            except Exception:
                kept_ids.add(task_id)
                log.warning("Evolution task %s stays queued and unstarted: its cancel is not saved yet", task_id,
                            exc_info=True)
        if evo_block and _pool()._drop_assignable_evolution_tasks(kept_ids):
            if st.get("owner_chat_id"):
                _pool().send_with_budget(int(st["owner_chat_id"]), evo_block, progress_meta=evolution_block_notice(),
                                         role="system", system_type="evolution_notice")
            queue.persist_queue_snapshot(reason="evolution_blocked_light")

    if not _assign_returned_turns(queue, remaining, unresolved_invalid_id_set):
        return None
    return _CONVERSATION_ONLY if fenced else run_pass(queue, remaining, unresolved_invalid_id_set)
