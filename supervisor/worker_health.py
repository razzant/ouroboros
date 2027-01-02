"""Settles the task of a dead worker: takes its saved answer, repeats it once or ends it as
worker_crash_retry_exhausted.

Crash detection and the terminal a host-side teardown publishes.

Distinguishes a worker that died from one that is merely slow, respects the spawn
grace window so a booting pool is not read as dead, and publishes the task_done
the dying task can no longer publish for itself. Only a recorded stop terminalizes
a task; any unrecorded death, a signal's included, takes the one bounded retry from
saved state (``QUEUE_MAX_RETRIES``), then ``worker_crash_retry_exhausted``. There is
no crash-storm fence: a pool dying repeatedly costs each task its retry and nothing
else, readiness exhaustion also bounds failures to register a worker, and a lost event
bus ends the generation (``workers.EventBusLost``). Direct chat keeps its own lane.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import pathlib
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from ouroboros import _usage_open_sets, platform_layer, server_control, usage_store
from ouroboros.host_notice import fixed_source, notice
from ouroboros.model_wait import execution_close
from ouroboros.outcomes import (
    EXECUTION_FAILED,
    EXECUTION_INFRA_FAILED,
    terminal_outcome_axes,
)
from ouroboros.process_identity import different_birth, observe_process, same_birth
from ouroboros.store import narrow_busy_timeout
from ouroboros.usage_origin import payer_root
from ouroboros.utils import utc_now_iso
from supervisor.log_addressing import resolve_project_chat
from supervisor.program_turn import carry_note_binding, recover_note_binding
from supervisor.queue import _queue_lock
from supervisor.state import control_is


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


def terminal_task_metadata(task_metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Project ONLY lifecycle-relevant metadata onto a terminal task_done event.

    Terminal events reach chat logs and the UI, so arbitrary task metadata
    (workspace paths, secret-bearing fields) must not ride along. Exactly two
    consumers need fields here: the evolution campaign tally reads
    ``evolution_transaction``, and the assisted-merge watchdog / writer-gate
    release in events._handle_task_done reads ``managed_update`` (its
    authority_fingerprint) — a reaped resolver task would otherwise leave the
    update tx orphaned and the writer gate latched until restart."""
    meta = task_metadata if isinstance(task_metadata, dict) else {}
    out: Dict[str, Any] = {}
    for key in ("evolution_transaction", "managed_update"):
        value = meta.get(key)
        if isinstance(value, dict):
            out[key] = dict(value)
    return out


def _emit_task_done_terminal(
    task: Optional[Dict[str, Any]],
    task_id: str,
    status: str = "failed",
    *,
    reason_code: str = "",
    cost_fields: Optional[Dict[str, Any]] = None,
) -> bool:
    """Emit a task_done event so the UI resolves the live card when a task is
    torn down outside the normal completion path (an exhausted crash retry, a
    kill, a hard timeout). Without this the spinner spins forever on these paths.

    ``cost_fields`` is one whole ``reconstruct_task_cost(fields=True)`` projection,
    taken opaquely (as ``queue._emit_cancel_task_done`` already takes it) rather
    than re-declared field by field. Three times a key was added to that
    projection and a hand-maintained mirror here was missed; a signature that
    names no cost field cannot be missed again. Callers with no reconstructed
    cost pass nothing and the event says so instead of reporting zeros as fact."""
    if not task_id:
        return False
    try:
        chat_id = int((task or {}).get("chat_id") or 0)
    except (TypeError, ValueError):
        chat_id = 0
    status = status or "failed"
    # Caller reason_code wins; budget_exhausted -> EXECUTION_FAILED below, not infra-failure.
    reason_code = reason_code or ("worker_terminal_failure" if status == "failed" else status)
    task_metadata = (task or {}).get("metadata")
    task_metadata = task_metadata if isinstance(task_metadata, dict) else {}
    terminal_metadata = _pool().terminal_task_metadata(task_metadata)
    try:
        # Only the four keys whose EMISSION RULE differs are read by name: the
        # accounting verdict always rides, the two disclosure flags ride only
        # when they have something to disclose, and everything else rides only
        # when the accounting is available -- so an unavailable projection never
        # publishes its `None` placeholders as if they were measurements.
        projection: Dict[str, Any] = dict(cost_fields or {})
        emitted: Dict[str, Any] = {
            "cost_accounting_status": str(projection.pop("cost_accounting_status", "") or "unavailable"),
            "cost_final": bool(projection.pop("cost_final", False)),
        }
        accounting_error = projection.pop("cost_accounting_error", "")
        if accounting_error:
            emitted["cost_accounting_error"] = accounting_error
        if projection.pop("ledger_integrity_degraded", False):
            emitted["ledger_integrity_degraded"] = True
        if emitted["cost_accounting_status"] == "available":
            # Verbatim, unenumerated: cost_final's disclosed cause (non_final_rows)
            # rides here today for free, and so will the next field added upstream.
            emitted.update(projection)
        _pool().get_event_q().put({
            "type": "task_done",
            "task_id": str(task_id),
            "task_type": str((task or {}).get("type") or ""),
            "chat_id": chat_id,
            "status": status,
            "outcome_axes": terminal_outcome_axes(
                lifecycle=status,
                execution=(EXECUTION_FAILED if reason_code == "budget_exhausted" else EXECUTION_INFRA_FAILED) if status == "failed" else status,
                reason_code=reason_code,
                review_trigger="worker_terminal",
            ),
            "reason_code": reason_code,
            # The parent's idle check can see this frame after the child left the live queue.
            **_reaper().task_event_ancestry(task),
            "ts": utc_now_iso(),  # first publication; file recovery reuses this frame
            **({"metadata": terminal_metadata} if terminal_metadata else {}),
            **emitted,
        })
        return True
    except Exception:
        log.warning("Failed to emit terminal task_done for %s", task_id, exc_info=True)
        return False


def ensure_workers_healthy() -> None:
    """Reserve dead slots; the existing reaper owns file work and recovery."""
    from supervisor import queue
    from supervisor.task_reaper import retry_terminal_file_recoveries

    retry_terminal_file_recoveries()
    if _pool().disable_exhausted_worker_pool():
        return
    if (time.time() - _pool()._LAST_SPAWN_TIME) < _pool()._SPAWN_GRACE_SEC:
        return
    queue._ensure_reaper_started()
    # Do not read the membership halfway through a serialized spawn/retire.
    # Health intake retries next tick rather than waiting behind native teardown.
    from supervisor.worker_pool_lifecycle import _WORKER_LIFECYCLE_LOCK
    if not _WORKER_LIFECYCLE_LOCK.acquire(blocking=False):
        return
    try:
        with _queue_lock:
            _pool()._ensure_workers_healthy_locked(queue)
    finally:
        _WORKER_LIFECYCLE_LOCK.release()


# Per slot id: the dead process whose death this process journaled. While its replacement's spawn stays refused the
# reaper hands that slot back to every tick (``reaping`` cleared for recovery): one death is one row, not one a tick.
_DEATHS_RECORDED: Dict[int, Any] = {}
# Leave this exact dead slot available to Stop for one whole watchdog pass.
_STOP_HANDOFFS: Dict[int, dict] = {}


@contextmanager
def retry_stop_handoff_sweep(root: pathlib.Path):
    """Release only jobs the sweep could observe from its first intent read."""
    with _queue_lock:
        waiting = [(wid, job) for wid, job in _STOP_HANDOFFS.items() if job["drive_root"] == str(root)]
    try:
        yield
    finally:
        if waiting:
            with _queue_lock:
                for wid, job in waiting:
                    if _STOP_HANDOFFS.get(wid) is job:
                        _STOP_HANDOFFS.pop(wid)


def _ensure_workers_healthy_locked(queue: Any) -> tuple[List[int], bool]:
    """Capture exact task/slot ownership before handing off any dead worker.

    Every slot's death is recovered alike, project and conversation lane (owner
    decision 1A: the lane is outside every project fence). The second value is the
    retired pool-disable verdict, always False: no death fences the pool."""
    from supervisor.worker_pool_lifecycle import is_project_slot

    jobs = []
    for wid, w in list(_pool().WORKERS.items()):
        meta = _pool().RUNNING.get(w.busy_task_id) if w.busy_task_id else None
        if getattr(w, "reaping", False) or (
            isinstance(meta, dict) and isinstance(meta.get("_terminal_file_recovery"), dict)
        ):
            continue
        if w.proc.is_alive():
            continue
        handoff = _STOP_HANDOFFS.get(wid)
        if handoff:
            if _dead_job_is_current(handoff):
                continue
            _STOP_HANDOFFS.pop(wid)
        w.reaping = True
        task = dict(meta.get("task") or {}) if isinstance(meta, dict) else {}
        attempt = int((meta or {}).get("attempt") or task.get("_attempt") or 1)
        exitcode = w.proc.exitcode
        project = is_project_slot(w)
        recorded, _DEATHS_RECORDED[wid] = _DEATHS_RECORDED.get(wid) is w.proc, w.proc
        if not recorded:
            _pool().append_jsonl(_pool().DRIVE_ROOT / "logs" / "supervisor.jsonl", {
                "ts": _pool().utc_now_iso(), "type": "worker_dead_detected", "worker_id": wid,
                "exitcode": exitcode, "busy_task_id": w.busy_task_id,
                "task_type": task.get("type"), "task_description": str(task.get("description") or "")[:200],
                "uptime_sec": round(time.time() - meta["started_at"]) if meta and meta.get("started_at") else None,
                "attempt": (meta or {}).get("attempt"),
                "signal": -exitcode if isinstance(exitcode, int) and exitcode < 0 else None,
            })
        if task and project and not recorded:
            _pool().append_jsonl(_pool().DRIVE_ROOT / "logs" / "supervisor.jsonl", {
                "ts": _pool().utc_now_iso(), "type": "worker_crash_task_dump", "worker_id": wid,
                "task": task, "started_at": meta.get("started_at"),
                "last_heartbeat_at": meta.get("last_heartbeat_at"), "attempt": meta.get("attempt"),
            })
        jobs.append({
            "kind": "confirmed_dead_worker", "worker_id": wid, "worker": w,
            "task_id": str(w.busy_task_id or ""), "meta": meta, "task": task,
            "attempt": attempt, "exitcode": exitcode, "drive_root": str(_pool().DRIVE_ROOT),
            "observed_dead_at": time.time(),
        })
    for index, job in enumerate(jobs):
        try:
            queue._reap_queue.put(job)
        except Exception:
            # No handoff happened. Keep RUNNING intact for the next health tick.
            for unsent in jobs[index:]:
                worker = unsent.get("worker")
                if worker is not None and _pool().WORKERS.get(unsent["worker_id"]) is worker:
                    worker.reaping = False
            raise
    # Kept for private callers; every replacement is queued now.
    return [], False


def _dead_job_is_current(job: dict) -> bool:
    """Called under queue lock; a slot id alone never identifies a generation."""
    w, task_id, meta = job["worker"], job["task_id"], job["meta"]
    busy = str(w.busy_task_id or "")
    released_launch = not busy and meta is None and getattr(w, "released_launch_task_id", None) == task_id
    if (str(_pool().DRIVE_ROOT) != job["drive_root"]
            or _pool().WORKERS.get(job["worker_id"]) is not w
            or (busy != task_id and not released_launch) or w.proc.is_alive()):
        return False
    if released_launch:
        return True  # only the captured dead slot; the task may already be running elsewhere
    current = _pool().RUNNING.get(task_id) if task_id else None
    if current is not meta:
        return False
    if isinstance(meta, dict):
        task = meta.get("task") or {}
        return (not isinstance(meta.get("_terminal_file_recovery"), dict)
                and meta.get("worker_id", job["worker_id"]) == job["worker_id"]
                and int(meta.get("attempt") or task.get("_attempt") or 1) == job["attempt"]
                and int(task.get("_attempt") or 1) == int(job["task"].get("_attempt") or 1))
    return True


def _ending_left_the_dead_slot(job: dict) -> bool:
    """Called under queue lock for a job that is not current. The worker died after it had sent its result or its
    park, and that took the captured row while this job waited; it leaves a reaping slot, busy still, to the reaper (a
    timeout lets it go: that slot is its own job's). The work is not judged again: what the dead process itself still
    held is given back, and its slot replaced."""
    w, task_id = job["worker"], job["task_id"]
    return (str(_pool().DRIVE_ROOT) == job["drive_root"] and _pool().WORKERS.get(job["worker_id"]) is w
            and isinstance(job["meta"], dict) and bool(task_id) and str(w.busy_task_id or "") == task_id
            and task_id not in _pool().RUNNING and not w.proc.is_alive())


def _presence_successor_without_start(root: pathlib.Path, task: dict, task_id: str,
                                      current: Optional[dict]) -> Optional[tuple[str, dict]]:
    """The successor a dead carrier had claimed but never started, or None.

    A Presence carrier's slot keeps the event's original id, but ``run_presence_turn`` follows
    ``presence_retry_next`` and claims the successor before writing its ``running`` row. A death in
    that window leaves the predecessor's terminal refusal beside no successor row at all: the
    refusal is the previous attempt's, not the dead worker's result. Only a successor with no
    durable start (or a never-began placeholder) names that window; a successor that recorded a
    terminal, or any started row, keeps its own custody. An unreadable successor proves nothing
    and defers the job, as a predecessor's terminal never may be published over it.
    """
    from ouroboros.presence_runner import _successor_id
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result, presence_turn_never_began
    from supervisor.task_reaper import TerminalFileRecoveryPending

    if not isinstance(current, dict) or not (task.get("_presence_turn") or str(task.get("type") or "") == "presence"):
        return None
    if str(current.get("status") or "") != "failed" or str(current.get("reason_code") or "") != "resource_refusal_no_resend":
        return None
    current_id, row = task_id, current
    visited: set[str] = set()
    while True:
        next_id = str(row.get("presence_retry_next") or "")
        if not next_id:
            break
        if next_id in visited or next_id != _successor_id(current_id):
            return None  # a link the worker never could have claimed: leave the predecessor's custody alone
        visited.add(next_id)
        try:
            successor = load_task_result(root, next_id, strict=True)
        except (OSError, ValueError, RuntimeError) as exc:
            raise TerminalFileRecoveryPending("presence successor result is unreadable") from exc
        if not successor or presence_turn_never_began(successor):
            return next_id, successor or {}
        current_id, row = next_id, successor
    if str(row.get("status") or "") in _TRULY_TERMINAL_STATUSES:
        return None  # the successor recorded its own result before it died; that result stands
    return current_id, row


def _presence_successor_heard(root: pathlib.Path, task: dict, task_id: str, successor_id: str,
                              current: Optional[dict]) -> bool:
    """Whether this event was recorded as heard, so a successor with no start is a settled silence, not a loss.

    The heard fact lives on the captured arrival (the original id); the successor's own id is
    checked too, as a heard replay can name either. An unreadable dialogue store proves nothing:
    the job defers instead of counting a legitimate heard event as a worker death.
    """
    from ouroboros.place_arrivals import heard_replay
    from supervisor.task_reaper import TerminalFileRecoveryPending

    metadata = current.get("metadata") if isinstance(current, dict) and isinstance(current.get("metadata"), dict) else {}
    identity = str(metadata.get("presence_event_identity") or (task.get("metadata") or {}).get("presence_event_identity") or "")
    if not identity:
        return False
    try:
        return heard_replay(root, task_id, identity) is not None or heard_replay(root, successor_id, identity) is not None
    except Exception as exc:
        raise TerminalFileRecoveryPending("presence heard record is unreadable") from exc


def _recover_presence_successor_without_start(job: dict, queue: Any, root: pathlib.Path, task: dict,
                                              task_id: str, successor_id: str) -> None:
    """Crash policy for a carrier that died before its claimed successor's start.

    The predecessor's refusal and proof stay exactly as written: every durable write and the
    crash count belong to the successor, while the queue row (and its host waiter) stays under
    the slot's original id, whose next carrier resolves the successor again. Within the one
    retry the lane is re-admitted at its next attempt with the crash counted on the row; past
    it the successor terminalizes as a crash and the slot's task_done releases the conversation.
    """
    from ouroboros.model_wait import fold_running_clock, stamp_execution_handoff
    from supervisor.worker_owner_wait import has_owner_wait_checkpoint

    w, meta, wid, exitcode = job["worker"], job["meta"], job["worker_id"], job["exitcode"]
    attempt = int(task.get("_attempt") or job.get("attempt") or 1)
    parked, _budget_pausing = _complete_exact_budget_pause_after_death(job, root, task, task_id, attempt)
    if parked:
        return
    crashes = int(task.get("_worker_crashes") or 0) + 1
    replay_unsafe = not getattr(w, "active_capacity", True) or has_owner_wait_checkpoint(meta, attempt)
    cost_fields = functools.cache(lambda: _pool().reconstruct_task_cost(successor_id, fields=True))
    if crashes > _pool().QUEUE_MAX_RETRIES or replay_unsafe:
        closed = execution_close(task, meta, now=job.get("observed_dead_at"))
        reason_code = crash_terminal(root, task, successor_id, attempt, budget_pausing=False,
                                     replay_unsafe=replay_unsafe, exitcode=exitcode,
                                     cost_fields=cost_fields(), closed=closed)
        if reason_code:
            with _queue_lock:
                if _dead_job_is_current(job):
                    _pool().RUNNING.pop(task_id, None)
            _emit_task_done_terminal(task, task_id, "failed", reason_code=reason_code,
                                     cost_fields=cost_fields())
        return
    retry_task = dict(task)
    retry_task["_attempt"], retry_task["_worker_crashes"] = attempt + 1, crashes
    fold_running_clock(retry_task, meta)
    stamp_execution_handoff(retry_task, meta, now=job.get("observed_dead_at"))
    from ouroboros.delegate_recovery import prepare_worker_crash_handoff, veto_worker_retry_handoff

    recovery_handoff = prepare_worker_crash_handoff(root, retry_task, old_attempt=attempt,
                                                    new_attempt=attempt + 1, worker_id=wid,
                                                    exitcode=exitcode if isinstance(exitcode, int) else None)
    admitted = _readmit_crash_retry(job, queue, retry_task, attempt)
    if admitted is None:
        return
    if isinstance(admitted, dict) and admitted.get("lane") == "conversation":
        from supervisor.conversation_lane import dispatch_admitted_turn

        try:
            dispatch_admitted_turn(admitted)  # outside Q: the retry's barrier, then its carrier
        except Exception:
            log.warning("Lane retry of %s admitted; its carrier could not start now (the lane's next pass retries)",
                        task_id, exc_info=True)
    admission_block = str(admitted.get("_admission_blocked") or "") if isinstance(admitted, dict) else ""
    if admission_block:
        veto_worker_retry_handoff(root, successor_id, recovery_handoff, admission_block)
        reason_code = "worker_crash_retry_admission_blocked"
        try:
            from ouroboros.task_results import STATUS_FAILED, write_task_result

            write_task_result(root, successor_id, STATUS_FAILED,
                              result="Worker crashed and its retry was blocked by the active "
                                     f"{admission_block} admission fence.",
                              reason_code=reason_code,
                              outcome_axes=terminal_outcome_axes(
                                  lifecycle=STATUS_FAILED, execution=EXECUTION_INFRA_FAILED,
                                  reason_code=reason_code, review_trigger="worker_terminal"),
                              **cost_fields(), **execution_close(task, meta, now=job.get("observed_dead_at")))
        except Exception:
            log.debug("Failed to terminalize admission-blocked presence successor %s", successor_id, exc_info=True)
        with _queue_lock:
            if _dead_job_is_current(job):
                _pool().RUNNING.pop(task_id, None)
        _emit_task_done_terminal(task, task_id, "failed", reason_code=reason_code, cost_fields=cost_fields())


def recover_confirmed_dead_worker(job: dict) -> None:
    """Recover exact saved terminal bytes before applying the old crash policy.

    Saved terminal bytes, including the ``task_exception`` terminal a worker writes after
    ``handle_task`` failed, win over any death; a live exact pause re-parks. Unknown or
    incomplete publication raises ``TerminalFileRecoveryPending`` and the reaper keeps the
    job. Only confirmed absence reaches crash policy: an eligible death, a signal's included,
    retries within ``QUEUE_MAX_RETRIES`` keeping its cost and wait restrictions (a signal
    death releases its delegated runs instead of handing them off); an unconsumed budget
    continuation stays on its exact pause.
    """
    from ouroboros.headless import prepare_terminal_task_files, terminal_task_files_ready
    from ouroboros.task_results import load_task_result, _TRULY_TERMINAL_STATUSES
    from supervisor import queue
    from supervisor.task_reaper import (
        _finish_self_finalized_task, _respawn_after_reap, TerminalFileRecoveryPending,
    )

    with _queue_lock:
        ended = not _dead_job_is_current(job)
        if ended and not _ending_left_the_dead_slot(job):
            return
        w = job["worker"]
        task_id = job["task_id"] if ended or w.busy_task_id else ""  # a released reservation was never a Presence carrier
    task = job["task"]
    root = pathlib.Path(job["drive_root"])
    retry_prepared = "_prepared_scheduled_crash_retry" in job
    if not retry_prepared:
        _pool()._reconcile_confirmed_dead_review_owner(int(getattr(w.proc, "pid", 0) or 0))
    if task_id and not task:  # no row of its own: a moved Presence turn's carrier died holding its park (#2566)
        from ouroboros.presence_carrier import settle_ended_turn
        settle_ended_turn(task_id)  # its Host waiter, already answered from the queue's custody, settles now
    from ouroboros.conversation_lease import owner_conversation_key

    if not retry_prepared and not ended and task_id and isinstance(task, dict) and (
            task.get("_presence_turn") or owner_conversation_key(task)):
        try:  # the dead carrier was a Presence author or an owner turn's reader: its intake fact dies with it
            from ouroboros.conversation_lease import close_author_intake

            close_author_intake(root, task_id)
        except Exception:
            log.debug("author intake of %s not closed after its carrier died", task_id, exc_info=True)
    if task_id and task and not ended:
        if not retry_prepared:
            try:
                from ouroboros.tools.services import archive_task_service_logs
                archive_task_service_logs(root, task_id, task)
            except Exception:
                log.debug("Failed to archive service logs for task %s", task_id, exc_info=True)
        prepared = prepare_terminal_task_files(root, task)
        try:
            current = load_task_result(root, task_id, strict=True)
        except (OSError, ValueError, RuntimeError) as exc:
            raise TerminalFileRecoveryPending("CURRENT terminal result is unreadable") from exc
        ready = (isinstance(current, dict)
                 and str(current.get("status") or "") in _TRULY_TERMINAL_STATUSES
                 and terminal_task_files_ready(root, task, current))
        with _queue_lock:
            ended = not _dead_job_is_current(job)
            if ended and not _ending_left_the_dead_slot(job):
                return
            if not ended and not retry_prepared:
                _retire_dead_model_consumers(job)
        if ended:
            pass  # its own ending settled it meanwhile
        elif (successor := _presence_successor_without_start(root, task, task_id, current)) is not None \
                and not _presence_successor_heard(root, task, task_id, successor[0], current):
            # The dead worker was executing the claimed successor, not the predecessor whose
            # terminal this slot's id still names: count the loss against that attempt and
            # leave the predecessor's refusal (and its proof) exactly as written.
            _recover_presence_successor_without_start(job, queue, root, task, task_id, successor[0])
        elif ready:
            if notice_frame := prepared.get("resume_notice"):
                # The worker died before handing over either frame. The outbox already owns this send.
                try:
                    _pool().get_event_q().put({**notice_frame, "worker_id": job["worker_id"]})
                except Exception as exc:
                    raise TerminalFileRecoveryPending("Resume notice remains in the outbox") from exc
            _finish_self_finalized_task(
                queue, _pool(), task, task_id, str(task.get("type") or ""),
                str(current["status"]), current, terminal_task_metadata(task.get("metadata")),
                worker_id=job["worker_id"], files_prepared_attempt=job["attempt"],
            )
        elif prepared.get("terminal_source_present") is not False:
            # Actual source may exist only on child, or its read was unknown.
            # Retain this exact job/reservation for the ordinary health retry.
            raise TerminalFileRecoveryPending("terminal files are not yet publishable")
        else:
            from contextlib import nullcontext

            from ouroboros.working_checkpoint import defer_packed_parts
            from supervisor.conversation_lane import conversation_row

            with nullcontext() if conversation_row(job["meta"]) else defer_packed_parts():
                _recover_crashed_task_without_terminal(job, queue, current=current)
    if ended:
        if task.get("_presence_turn"):  # its park answers the Host waiter and leaves the place to the carrier's own end;
            from ouroboros.presence_carrier import settle_ended_turn  # a resumed turn waits until the slot lets it go

            settle_ended_turn(task_id, answered=True)
        with _queue_lock:
            _retire_dead_model_consumers(job)
            w.busy_task_id = None
    if not job.get("skip_respawn"):
        with _queue_lock:
            owned = (_pool().WORKERS.get(job["worker_id"]) is w
                     and str(_pool().DRIVE_ROOT) == job["drive_root"])
        if owned:
            _respawn_after_reap(queue, _pool(), job["worker_id"], expected_worker=w)


def _interrupted_attempts(txn, ended):
    """A round names its exact dispatch. A Vision child sends synchronously and owns its own answer."""
    children = {}
    for pid, task_id, attempt_id, tree in ended:
        if attempt_id:
            row = txn.attempt(attempt_id)
            if row and row.get("task_id") == task_id and row.get("local_answer_owner_pid") == pid:
                yield row
        children.update({child: (task_id, birth) for child, birth in tree.items() if child != pid})
    if not children:
        return
    # One indexed selection per payer, even when Restart stopped several trees. A PID alone is reusable.
    captured = txn.attempt_rows(
        f"{_usage_open_sets.OPEN} AND state='dispatched' AND local_answer_owner_pid IN (SELECT value FROM json_each(?))",
        (json.dumps(list(children)),), index="attempts_open")
    matches = {}
    for row in usage_store.decode_attempts(captured):
        pid = row["local_answer_owner_pid"]
        task_id, birth = children[pid]
        proof = row.get("local_answer_owner_proof")
        if (row.get("task_id") == task_id and isinstance(proof, dict) and proof.get("vision_child") is True
                and proof.get("pid") == pid and same_birth(proof.get("kernel_birth"), birth) is True):
            matches[pid] = row if pid not in matches else None  # ambiguous open sends prove no particular wait
    for pid, row in matches.items():
        if row:
            current, alive = observe_process(pid)
            if alive is False or different_birth(current, children[pid][1]):
                yield row


@contextmanager
def observe_stopping_calls(root, running, *, process=None):
    """Capture this stop's force signals. Only its caller can confirm the door and record a cause.

    These doors can end a worker before its sender writes anything. The retained process must go from
    live to confirmed dead across this stop. Never attribute earlier open bills, or infer a cause at boot.
    """
    # Panic can reach ordinary cancellation through consciousness.stop. It may also take over during a join.
    def skip():
        return server_control.panic_termination_requested() or _queue_lock._is_owned()

    waits, roots = {}, set()
    try:
        entries = () if skip() else dict(running or {}).items()
    except Exception:
        entries = ()
    for task_id, meta in entries:
        try:
            if skip():
                break
            proc = process
            if proc is None:  # Restart owns the pool. A single Stop or timeout already captured its process.
                slot = _pool().WORKERS.get(meta["worker_id"])
                if not slot or slot.busy_task_id != task_id or slot.reaping:
                    continue
                proc = slot.proc
            pid = proc.pid
            if type(pid) is int and pid > 0 and proc.is_alive():
                payer = pathlib.Path(payer_root(meta["task"], root))
                active, sent = meta.get("active_llm_call"), meta.get("context_attempt")
                attempt_id = None
                if (active and sent and sent.get("ledger_state") == "dispatched"
                        and active["task_attempt"] == meta["attempt"] and all(active[k] == sent[k] for k in (
                            "task_attempt", "llm_call_id", "execution_id", "round_id", "call_attempt"))):
                    attempt_id = sent["attempt_id"]
                waits.setdefault(payer, []).append((pid, proc, task_id, attempt_id))
                roots.add(pid)
        except Exception:
            log.debug("Could not identify a live model wait at stop", exc_info=True)

    def record(cause):
        for payer, calls in waits.items():
            try:
                if skip():
                    return
                # A crash during teardown, another caller's kill and a lost forkserver prove nothing.
                expected = 1 if platform_layer.IS_WINDOWS else -9
                ended = [(pid, tid, aid, tree) for pid, p, tid, aid in calls
                         if (tree := signals.get(pid)) and pid in tree and (aid or len(tree) > 1)
                         and p.pid == pid and p.exitcode == expected and not p.is_alive()]
                if not ended or skip():
                    continue
                with usage_store.hold(payer, timeout_sec=0, migrate=False) as txn:
                    # The normal writer grants its transaction a separate reader-drain allowance after BEGIN.
                    narrow_busy_timeout(txn.conn, 0)
                    for row in _interrupted_attempts(txn, ended):
                        if skip():
                            raise InterruptedError  # roll back the batch if Panic took over
                        txn.record_evidence(row["attempt_id"], {"interruption_cause": cause}, expected_revision=row["revision"])
                    if skip():
                        raise InterruptedError
            except InterruptedError:
                return
            except Exception:
                log.debug("Could not retain interrupted model wait (%s)", cause, exc_info=True)

    with platform_layer.capture_tree_signals(roots) as signals:
        yield record


def record_update_restart(*, planned_return=None):
    """Apply stopped its own pool earlier. An abort gives that batch back without any restart."""
    from supervisor import restart_retention

    batch = restart_retention._update_returns
    if not batch.get("quiesced") or batch.get("supervisor_pid") != os.getpid() or not batch.get("interrupted_calls"):
        return
    transaction, record = batch["interrupted_calls"]
    if transaction != _pool()._repo_writer_return_id:
        return
    if planned_return is not None:
        from ouroboros.server_restart import agent_restart_snapshot

        restart = agent_restart_snapshot()
        if (not planned_return or transaction != planned_return or restart.get("status") != "ready"
                or not batch.get("assisted_restart") or restart.get("request_id") != batch["assisted_restart"]):
            return
    elif batch.get("assisted_restart"):
        return
    batch.pop("interrupted_calls", None)
    record("app_restart")


def owe_worker_exit(worker: Any, root: Any = None) -> None:
    """Every confirmed exit door: the ended member's open claims and receivers retire, task or no task.

    The positive evidence is the joined retained Process (exit code read, not
    alive). The write is owed in memory and applied off the queue lock
    (``local_custody_repair.retire_exited_process``: never while a process that
    can be a successor of the same number and birth runs), across every task and
    attempt the process served, so an idle retirement leaves nothing behind.
    ``root`` names a task's own budget store when it is not the pool's.
    """
    proc = getattr(worker, "proc", None)
    pid = int(getattr(proc, "pid", 0) or 0)
    try:
        if not pid or proc.exitcode is None or proc.is_alive():
            return
    except Exception:
        return  # an unreadable Process proves nothing
    from ouroboros.local_custody_repair import retire_exited_process

    retire_exited_process(root or _pool().DRIVE_ROOT, pid=pid,
                          process_birth=str(getattr(worker, "process_birth", "") or ""),
                          kernel_birth=str(getattr(worker, "kernel_birth", "") or ""))


def retire_confirmed_worker_consumers(worker: Any, meta: dict | None) -> None:
    """Every confirmed kill/join door: owe the ended process's retirement, its task's store included.

    Call under the queue lock before removing the captured RUNNING/worker row.
    """
    task = meta.get("task") if isinstance(meta, dict) and isinstance(meta.get("task"), dict) else {}
    _retire_dead_model_consumers({"worker": worker, "task": task})


def _retire_dead_model_consumers(job: dict) -> None:
    """A queue-locked death door: owe the ended process's retirement, never write the store here.

    The joined retained Process is the proof (``owe_worker_exit``); the owed
    write retires every claim and receiver of that process off the queue lock,
    on the task's own budget store too when it is not the pool's. Unreadable
    or live evidence owes nothing; money and other custody are untouched.
    """
    owe_worker_exit(job["worker"])
    budget_root = (job.get("task") or {}).get("budget_drive_root")
    if budget_root and str(budget_root) != str(_pool().DRIVE_ROOT):
        owe_worker_exit(job["worker"], root=budget_root)


def _complete_exact_budget_pause_after_death(job: dict, root: pathlib.Path, task: dict, task_id: str,
                                             attempt: int) -> tuple[bool, bool]:
    """Worker death DURING durable budget pausing: finish the park, retry nothing.

    Returns ``(parked, fenced)`` from ONE read of the durable pause row:
    ``parked`` when the SAME task id was returned to its exact pause here, and
    ``fenced`` when pause/consumption evidence for THIS attempt (a live pause,
    a resumed row, a consumed grant — a ``pausing`` row without a source yet
    included) forbids the ordinary crash retry. Fail-closed: an UNREADABLE
    record cannot authorize a retry either.

    The pause row and its source were written before the worker unwound; the
    dead process took every local producer with it, so the durable rows are
    the complete view and the SAME task id returns to PENDING under its exact
    continuation (#1196). This is non-admission of the crash-retry path for
    exactly this window — a checkpointed task must never be replayed — not a
    general crash recovery: any other crash keeps its ordinary custody path.

    A worker that died holding an UNCONSUMED Resume grant belongs to the same
    window (#1196, F4): the grant was minted but nothing consumed it — the loop
    writes ``consumed_at`` before any new effect, and a refused continuation
    load (a source that went unreadable, a grant a newer writer superseded)
    kills the worker exactly here. The saved pause is not lost to a terminal
    crash: the grant this dead process can no longer consume is revoked under
    its own identity and the SAME task id is parked back on its exact pause for
    the owner to Resume again. A CONSUMED grant is never reopened — that task
    ran on, and ordinary crash custody may continue its NEW working source.
    ``budget_pause.death_returns_to_pause`` names this window for the worker,
    which leaves a ``handle_task`` exception inside it to this recovery.

    An unreadable current owner fence defers the park (``OwnerFenceUnknown``):
    the retained job replays it from a fresh read.
    """
    from ouroboros.budget_pause import (
        LIVE_PAUSE_STATES, STATE_RESUME_GRANTED, STATE_RESUMED, budget_pause_row,
    )
    from supervisor.events_budget import install_exact_budget_pause
    from supervisor.task_reaper import TerminalFileRecoveryPending

    result_root = pathlib.Path(task.get("budget_drive_root") or root)
    try:
        row = budget_pause_row(result_root, task_id)
    except Exception:
        return False, True
    state = str(row.get("state") or "") if row else ""
    grant = row.get("grant") if isinstance(row.get("grant"), dict) else {}
    fenced = bool(row and (state in LIVE_PAUSE_STATES or state == STATE_RESUMED or grant.get("consumed_at"))
                  and int(row.get("task_attempt") or 0) == int(attempt))
    if fenced and state in LIVE_PAUSE_STATES and not row.get("source_ref"):
        # Died while still settling, before its source existed: the same attempt's
        # working state completes the exact pause instead of a terminal (#1543).
        from ouroboros.store import StoreBusy
        from ouroboros.working_checkpoint import complete_pause_from_working
        stops: dict = {}  # the pause's stops are issued before its archive is read, and carried if it waits
        try:
            row = complete_pause_from_working(result_root, task_id, row, attempt,
                                              paused_at=job.get("observed_dead_at"), stops=stops) or row
        except (OSError, StoreBusy):
            # Its archive cannot answer now: this known attempt waits in PENDING as a settling pause, and the
            # archive recovery duty completes it under the observed clock (``restart_retention.settle_pause_sources``).
            return _settle_later(job, task, task_id, attempt, row, stops.get("external_runs")), fenced
        except Exception:
            log.warning("Source-less pause of %s could not be completed from its working state",
                        task_id, exc_info=True)
    if not (fenced and state in LIVE_PAUSE_STATES and row.get("source_ref")):
        return False, fenced
    source = "worker_death_during_pausing"
    with _queue_lock:
        if not _dead_job_is_current(job):
            return False, fenced
        if state == STATE_RESUME_GRANTED:
            if grant.get("consumed_at"):
                return False, fenced  # the loop consumed it and ran on: ordinary custody
            from supervisor.budget_resume import revoke_exact_budget_resume
            from ouroboros.work_stop import continuation_refusal, hold_fact
            from ouroboros.budget_pause import exact_pause_marker
            from supervisor.events_budget import BUDGET_HOLD_KEY

            task.setdefault("_budget_pause_resume", {
                "pause_id": row.get("pause_id"), "grant_id": grant.get("grant_id"),
                "pause": exact_pause_marker(row, default_root=str(task.get("root_task_id") or task_id)),
            })
            if not revoke_exact_budget_resume(task, "worker_death_before_consumption"):
                if continuation_refusal(task).get("grant_state") == "consumed":
                    return False, fenced  # a concurrent consumption keeps crash custody, never re-arms
                # Revocation failure is a nonterminal hold, never a crash retry
                # or terminal. Preserve exact source and grant identity even if
                # neither the result store nor the snapshot is writable.
                held = dict(task)
                carry_note_binding(job["meta"], attempt, held, job["meta"]["task"])
                held.setdefault("_budget_pause", exact_pause_marker(row, default_root=task_id))
                hold = continuation_refusal(held)
                if not hold:
                    from supervisor.events_budget import HOLD_REVOCATION_UNWRITTEN, hold_budget_row

                    hold = hold_budget_row(held, reason=HOLD_REVOCATION_UNWRITTEN,
                                          extra={"pause_id": row.get("pause_id"), "grant_id": grant.get("grant_id")})
                _pool().RUNNING.pop(task_id, None)
                if not any(item.get("id") == task_id for item in _pool().PENDING):
                    _pool().PENDING.append(held)
                from supervisor import queue

                queue.sort_pending()
                hold["snapshot_persisted"] = False
                try:
                    hold["snapshot_persisted"] = queue.publish_queue_snapshot(reason="dead_worker_budget_hold") is True  # barrier (LB)
                except Exception:
                    log.error("Budget hold snapshot failed for %s", task_id, exc_info=True)
                log.warning("Dead worker %s retained in nonterminal hold; snapshot persisted=%s",
                            task_id, hold["snapshot_persisted"])
                return True, fenced
            running = _pool().RUNNING.get(task_id)
            if isinstance(running, dict) and isinstance(running.get("task"), dict):
                running["task"].pop("_budget_pause_resume", None)
                if hold := hold_fact(task):  # the stop its unused grant had lifted returns with the pause
                    running["task"][BUDGET_HOLD_KEY] = hold
            source = "worker_death_before_grant_consumed"
        # install_exact_budget_pause takes its copy from RUNNING.
        carry_note_binding(job["meta"], attempt, job["meta"]["task"], task)
    try:
        install_exact_budget_pause(_pool(), task_id, {"pause_id": row.get("pause_id")},
                                   source=source, defer_unknown_owner_fence=True)
    except Exception:
        log.error("Exact budget pause of %s could not be completed after worker death; "
                  "leaving the row for the next reconciliation", task_id, exc_info=True)
        raise TerminalFileRecoveryPending("exact budget pause parking remains pending")
    return True, fenced


def _settle_later(job: dict, task: dict, task_id: str, attempt: int, pause: dict, external_runs: Any = None) -> bool:
    """Move a dead attempt's identity from RUNNING to an ordinary PENDING row under its request-only pause
    (``settling_row``): the process is gone, the pause is still being saved. Its record keeps the stops already
    issued and the acceptance fence's physical owner, read before the slot is released, as an exact park binds
    them, and the death's exit code and execution clock closed at it, with which a working state later proven lost
    ends as this reaper ends it (``crash_terminal``). False when this job no longer owns it."""
    from supervisor import queue
    from supervisor.events_budget import _parking_lock, acceptance_park_owner
    from supervisor.queue_publication import mark_dirty_locked
    from supervisor.queue_snapshot import _append_held_pending_row
    from supervisor.restart_retention import _latch_unseen_pause, pause_ids, settling_row, unseen_pause

    observed = float(job.get("observed_dead_at") or time.time())
    crash = {"exitcode": job.get("exitcode"), "closed": execution_close(task, job["meta"], now=observed)}
    with _parking_lock() as revoked:
        if not _dead_job_is_current(job):
            return False
        carry_note_binding(job["meta"], attempt, task, job["meta"]["task"])
        fence = queue.ACCEPTANCE_FENCES.get(str(pause.get("root_task_id") or task.get("root_task_id") or task_id))
        settling = settling_row(task, attempt, pause, pause_source="worker_death_during_pausing", observed_at=observed,
                                external_runs=external_runs, crash=crash,
                                acceptance_owner=acceptance_park_owner(fence or {}, job["worker"], task_id, attempt))
        if unseen_pause(settling, pause_ids(task)):
            _latch_unseen_pause(settling, revoked)  # its tree's latch, as a stop that pre-empts the park raises it
        _pool().RUNNING.pop(task_id, None)
        if getattr(job["worker"], "busy_task_id", None) == task_id:
            job["worker"].busy_task_id = None
        _append_held_pending_row(settling)
        mark_dirty_locked("archive_recovery")
    try:
        queue.publish_queue_snapshot(reason="archive_recovery")  # durable before this reaper moves on
    except Exception:
        log.warning("Settling pause of %s stays marked for the next publication", task_id, exc_info=True)
    return True


def _working_after_consumed_resume(root: Any, task_id: str, attempt: int, *,
                                   retain_unavailable: bool) -> tuple[dict, dict]:
    """Return the working locator and its spent pause together, or leave the pause fence in place.

    Consumption ends the pause's custody. Only the working state saved before consumption and
    at subsequent effect boundaries can take over; the old grant is never a retry source.
    """
    from ouroboros.budget_pause import STATE_RESUMED, budget_pause_row
    from ouroboros.evidence_packs import EvidenceUnavailable
    from ouroboros.working_checkpoint import InvalidWorkingCheckpoint, prepare_recovery
    from supervisor.task_reaper import TerminalFileRecoveryPending

    try:
        result_root = pathlib.Path(root)
        pause = budget_pause_row(result_root, task_id)
        if (pause.get("state") == STATE_RESUMED and (pause.get("grant") or {}).get("consumed_at")
                and int(pause.get("task_attempt") or 0) == attempt):
            working = prepare_recovery(result_root, task_id, from_attempt=attempt, cause="worker_crash",
                                       retain_unavailable=retain_unavailable)
            if working:
                return working, pause
    except EvidenceUnavailable as exc:  # held or awaiting the index rebuild: never a proven loss
        raise TerminalFileRecoveryPending(f"consumed Resume source cannot be located now ({exc.reason})") from exc
    except InvalidWorkingCheckpoint:
        log.warning("Consumed Resume checkpoint of %s is missing a part or is damaged", task_id, exc_info=True)
    except Exception as exc:
        raise TerminalFileRecoveryPending("consumed Resume working source could not be frozen") from exc
    return {}, {}


def crash_terminal(root: pathlib.Path, task: dict, task_id: str, attempt: int, *, budget_pausing: bool,
                   replay_unsafe: bool, exitcode: Any, cost_fields: dict, closed: dict, still: Any = None,
                   commit: Any = None) -> str:
    """The crash policy's terminal of an attempt nothing may retry: the reason and words its case names, one result,
    the toast and the delegated-run reconciliation; ``task_done`` stays with the caller, after its own withdrawal.
    This reaper decides it at the death; the archive recovery pass decides it later, for the pause such a death left
    settling, once it proves that working state lost (``restart_retention._end_lost_pause``). ``closed``
    (``execution_close`` at the observed death) keeps one clock; ``still(current)``, asked in the result transaction
    under ``commit`` (``write_task_result._publication``), lets the later one yield: ``""``, else the reason code."""
    from ouroboros.task_results import STATUS_FAILED, STATUS_RUNNING, write_task_result
    from supervisor.task_reaper import TerminalFileRecoveryPending

    if budget_pausing:
        reason_code = "worker_crash_budget_pausing"
        result_text = fixed_source(reason_code)
    elif replay_unsafe:
        reason_code = "worker_crash_owner_wait"
        result_text = fixed_source(reason_code)
    else:
        crashes = int(task.get("_worker_crashes") or 0) + 1
        log.warning("Task %s exceeded crash retry limit (%d/%d) — marking failed",
                    task_id, crashes, _pool().QUEUE_MAX_RETRIES)
        reason_code, result_text = "worker_crash_retry_exhausted", (
            f"❌ Task failed after {crashes} crash(es) (exit {exitcode}). "
            "Worker process died repeatedly — likely a platform-level issue. "
            "Please try again or use a different approach.")
    from ouroboros.task_carrier import admitted_opening

    landed = [still is None]

    def admitted(current: dict, incoming: dict) -> Optional[dict]:
        if still is not None:
            landed[0] = bool(still(current))
        # A direct owner turn its worker never ran in keeps its admitting row's ref: reading evidence, no Continue field.
        return admitted_opening(task, current, incoming) if landed[0] else None

    try:
        write_task_result(
            root, task_id, STATUS_FAILED, result=result_text, reason_code=reason_code,
            outcome_axes=terminal_outcome_axes(lifecycle=STATUS_FAILED, execution=EXECUTION_INFRA_FAILED,
                                               reason_code=reason_code, review_trigger="worker_terminal"),
            crash_signal=-exitcode if isinstance(exitcode, int) and exitcode < 0 else None,
            crash_exitcode=exitcode if isinstance(exitcode, int) else None,
            # The host reconciled a running attempt whose executor ended without its own terminal: a
            # Presence turn reads this as a settled loss (unknown outcome, retained), never a recorded answer.
            status_reconciled_from=STATUS_RUNNING, _field_projector=admitted,
            _publication=commit, **cost_fields, **closed)
    except Exception as exc:
        raise TerminalFileRecoveryPending("crash terminal result could not be stored") from exc
    if not landed[0]:
        return ""
    # The crash toast is a DIRECT send - nothing re-addresses it downstream - so
    # the task's durable project binding has to win here, or a task converted
    # into a project mid-run is told about its crash in the chat it was born in.
    chat_id = _pool().coerce_chat_identity(resolve_project_chat(
        _pool().DRIVE_ROOT, task_id, task.get("parent_task_id"), task.get("root_task_id")) or task.get("chat_id"), 0)
    # Message before task_done: otherwise the UI may close the card first.
    try:
        # A crash that exhausted its retries says so in words; its ids and exit code are the notice's details. Only that
        # ordinary crash offers a new try: past an owner-wait or budget checkpoint a repeat could redo completed actions.
        user_msg = result_text if replay_unsafe else fixed_source("worker_crash_retry_exhausted")
        incident_task_id = str(task_id or "")
        _pool().send_with_budget(chat_id, user_msg, is_progress=True, task_id=incident_task_id, progress_meta={
            "task_incident": reason_code, "toast_once": f"{incident_task_id}:{reason_code}:{attempt}",
            "notice": notice(reason_code, step="" if replay_unsafe else "try_again",
                             details=f"task {task_id}, {attempt} attempts, last exit code {exitcode}"),
        }, role="system", system_type="worker_failure")
    except Exception:
        log.debug("Failed to send failure message for %s", task_id, exc_info=True)
    from ouroboros.delegate_recovery import reconcile_unrecoverable_task
    reconcile_unrecoverable_task(root, task_id)
    return reason_code


def _retry_tree_owns_stop(root: pathlib.Path, task_id: str, current: Optional[dict]) -> bool:
    """The same admitted pair as guarded cancel publication, observed off Q."""
    from ouroboros.cancel_retry_lineage import CancelIntentLineageIndeterminate, retry_root_shape

    # Restored pending envelopes can omit both retry markers; read the already loaded CURRENT row.
    lineage = retry_root_shape(task_id, current or {})
    if not lineage["is_retry_root_attempt"]:
        return False
    from ouroboros.cancel_intents import (
        INTENT_CLAIMED, INTENT_REQUESTED, SCOPE_CASCADE, SCOPE_SINGLE, STOP_POLICY_IMMEDIATE,
        CancelIntentProjectionCorrupt, _LATCH_SOURCE, _covering_cascade, active_intents,
        conditional_park_close, stop_policy,
    )
    from ouroboros.store import StoreBusy, open_store

    try:
        intents = active_intents(root, strict=True, include_close=True)
    except CancelIntentProjectionCorrupt:
        return False  # no proven owner to yield to; the watchdog discloses the damage
    logical_id = lineage["root_task_id"]
    stop = intents.get(logical_id) or {}
    request_id = stop.get("request_id")
    if (stop.get("task_id") != logical_id or not request_id or conditional_park_close(stop)
            or stop.get("scope") != SCOPE_CASCADE or stop.get("state") not in (INTENT_REQUESTED, INTENT_CLAIMED)):
        return False
    exact = intents.get(task_id)
    if exact is not None and not (
        exact.get("task_id") == task_id and exact.get("source") == _LATCH_SOURCE
        and exact.get("request_id") and exact.get("cascade_latch") == request_id
        and exact.get("state") in (INTENT_REQUESTED, INTENT_CLAIMED) and exact.get("scope") == SCOPE_SINGLE
        and stop_policy(exact) == STOP_POLICY_IMMEDIATE and not conditional_park_close(exact)
    ):
        return False  # an independent Stop or Close is not this cascade's latch
    try:
        with open_store(root, write=False, wait_sec=0) as txn:
            return _covering_cascade(root, txn, task_id, intents, request_id)["task_id"] == logical_id
    except StoreBusy:
        return True  # a matching open request, with the pair temporarily unreadable
    except CancelIntentLineageIndeterminate as exc:
        return isinstance(exc.__cause__, StoreBusy)  # a broken or superseded pair never holds a crash


_OUTBOX_RETRY_SEC = 30.0  # how long one dead work's custody asks again for a registry the system does not open


def outbox_read(job: dict, root: pathlib.Path) -> Any:
    """The one read of the delivery registry a dead work is judged by, as ``registered_answer`` takes it; ``job`` keeps
    the time from look to look. A read refused just now decides nothing: the caller asks again. A registry that stays
    shut keeps neither the slot nor its person waiting: after ``_OUTBOX_RETRY_SEC`` it counts as unreadable, as a
    damaged one does at once."""
    from ouroboros.terminal_outbox import _read_registry
    from ouroboros.utils import JsonDamaged
    from supervisor.task_reaper import TerminalFileRecoveryPending

    try:
        document = _read_registry(root)
    except Exception as exc:
        failure = exc
        if (isinstance(exc, OSError) and not isinstance(exc, JsonDamaged)
                and time.monotonic() < job.setdefault("_outbox_retry_until", time.monotonic() + _OUTBOX_RETRY_SEC)):
            raise TerminalFileRecoveryPending("the delivery registry could not be read") from exc

        def unreadable():
            raise failure
        return unreadable
    job.pop("_outbox_retry_until", None)
    return lambda: document


def _recover_crashed_task_without_terminal(job: dict, queue: Any, *, current: Optional[dict] = None) -> None:
    """The previous crash outcome/retry policy, running on the existing reaper."""
    from supervisor.worker_owner_wait import has_owner_wait_checkpoint
    from supervisor.task_reaper import TerminalFileRecoveryPending

    w, task_id, task, meta = job["worker"], job["task_id"], job["task"], job["meta"]
    wid, exitcode = job["worker_id"], job["exitcode"]
    root = pathlib.Path(job["drive_root"])
    task_type = str(task.get("type") or "")
    # A signal death is an unrecorded death like any other: the same one retry from saved state
    # (D24: its delegated leaf settles as on abrupt loss, no handoff is reserved); only the retry
    # bound and replay-unsafe states are terminal. ``worker_crash_signal`` stays readable for old rows.
    crash_signal = -exitcode if isinstance(exitcode, int) and exitcode < 0 else None
    attempt = int(task.get("_attempt") or 1)
    crashes = int(task.get("_worker_crashes") or 0) + 1  # a return by a Restart or a Resume raises only the attempt
    # A `pausing` row without a checkpoint yet (death during the drain), or an
    # UNREADABLE pause record, fences the ordinary retry exactly like an
    # owner-wait checkpoint: completed work is never replayed (#1196).
    from supervisor.conversation_lane import conversation_row
    from ouroboros.terminal_time import captured_task_attempt

    pooled = not conversation_row(meta)
    # The first direct launch records physical attempt 0 for queue attempt 1.
    physical_attempt = captured_task_attempt(task, meta.get("attempt"))
    if not pooled and task.get("admission_author") and current and physical_attempt is not None:
        task = dict(task)
        recover_note_binding(task, current, attempt, physical_attempt=physical_attempt)
    parked, budget_pausing = _complete_exact_budget_pause_after_death(job, root, task, task_id, attempt)
    if parked:
        return
    # An answer the host already holds (owed, delivered, or unreadable evidence) is
    # never generated again: the dead attempt is finalized from the outbox's bytes
    # and published like a saved terminal, with the answer still replayed by the
    # outbox. Only a confirmed absence of any registered answer reaches crash policy.
    from supervisor.task_reaper import _adopt_held_answer

    registry_root = pathlib.Path(task.get("budget_drive_root") or root)
    registry = outbox_read(job, registry_root)
    adopted = _adopt_held_answer(
        job, task, attempt if physical_attempt is None else physical_attempt, "worker_crash", registry=registry)
    if adopted:
        with _queue_lock:
            if not _dead_job_is_current(job):
                return
        from supervisor.task_reaper import _finish_self_finalized_task

        _finish_self_finalized_task(
            queue, _pool(), task, task_id, task_type, str(adopted.get("status") or ""), adopted,
            terminal_task_metadata(task.get("metadata")), worker_id=wid,
        )
        return
    working, spent_pause = {}, {}
    if budget_pausing:
        working, spent_pause = _working_after_consumed_resume(
            task.get("budget_drive_root") or root, task_id, attempt, retain_unavailable=pooled)
        budget_pausing = not working
    replay_unsafe = (not getattr(w, "active_capacity", True)
                     or has_owner_wait_checkpoint(meta, attempt) or budget_pausing)
    # Reconstruct cost/rounds from the usage ledger once, only for a rollup or interruption written below (the
    # worker died pre-finalize, so the event would otherwise carry zeros): a prepared retry's passes write neither.
    r_cost_fields = functools.cache(lambda: _pool().reconstruct_task_cost(task_id, fields=True))
    retry_stop = _retry_tree_owns_stop(root, task_id, current)
    with _queue_lock:
        if not _dead_job_is_current(job):
            return
        if retry_stop:
            # A busy cancel write can leave this dead slot in RUNNING. Hand it back to the ordinary
            # Stop watchdog without letting the next health tick reserve it back.
            _STOP_HANDOFFS[wid] = job
            w.reaping = False
            job["skip_respawn"] = True
            return

    terminal_event = None
    if crashes > _pool().QUEUE_MAX_RETRIES or replay_unsafe:
        closed = execution_close(task, meta, now=job.get("observed_dead_at"))
        terminal_event = ("failed", crash_terminal(root, task, task_id, attempt, budget_pausing=budget_pausing,
                                                   replay_unsafe=replay_unsafe, exitcode=exitcode,
                                                   cost_fields=r_cost_fields(), closed=closed))
    elif task_type == "evolution" and not control_is(_pool().load_state(), "evolution_mode_enabled", True):
        # Evolution was stopped (or its control is unknown, #1307): do not resurrect
        # a dead evolution worker into another cycle (mirrors the hard-timeout gate
        # in queue.enforce_task_timeouts). A running task is never killed for this.
        try:
            from ouroboros.task_results import STATUS_CANCELLED, write_task_result
            write_task_result(
                root, task_id, STATUS_CANCELLED,
                result="Evolution worker died after the campaign was stopped; not retried.",
                reason_code="evolution_stopped_no_retry",
                outcome_axes=terminal_outcome_axes(lifecycle=STATUS_CANCELLED, execution="cancelled", reason_code="evolution_stopped_no_retry", review_trigger="worker_terminal"),
                **r_cost_fields(),
            )
        except Exception as exc:
            raise TerminalFileRecoveryPending("stopped evolution result could not be stored") from exc
        terminal_event = ("cancelled", "")
        from ouroboros.delegate_recovery import reconcile_unrecoverable_task
        reconcile_unrecoverable_task(root, task_id)
    else:
        prepared_retry = job.get("_prepared_scheduled_crash_retry")
        if prepared_retry is None:
            prior_task, task = task, dict(task)
            task["_attempt"], task["_worker_crashes"] = attempt + 1, crashes
            # The existing same-ID retry continues the saved work, not the original prompt.
            from ouroboros.working_checkpoint import attach_recovery
            if working:
                from ouroboros.work_stop import retain_consumed_selection
                retain_consumed_selection(task, spent_pause)
                task.pop("_budget_pause_resume", None)
                task.pop("_budget_pause", None)
                task["_working_recovery"] = working
            else:
                from ouroboros.evidence_packs import EvidenceUnavailable
                from ouroboros.store import StoreBusy

                try:
                    attach_recovery(pathlib.Path(task.get("budget_drive_root") or root), task,
                                    source_task_id=task_id, from_attempt=attempt, cause="worker_crash",
                                    prior_task=prior_task, defer_unavailable=True, retain_unavailable=pooled)
                except EvidenceUnavailable as exc:
                    raise TerminalFileRecoveryPending(f"working checkpoint cannot be located now ({exc.reason})") from exc
                except (OSError, StoreBusy) as exc:
                    raise TerminalFileRecoveryPending("working checkpoint could not be frozen") from exc
            if not task.get("_budget_pause"):
                from supervisor.park_confirmation import retire_park_ticket
                retire_park_ticket(task)
            from ouroboros.model_wait import fold_running_clock, stamp_execution_handoff

            fold_running_clock(task, meta)  # confirmed waits newer than the checkpoint (#939)
            stamp_execution_handoff(task, meta, now=job.get("observed_dead_at"))
            from ouroboros.delegate_recovery import prepare_worker_crash_handoff
            recovery_handoff = prepare_worker_crash_handoff(
                root, task, old_attempt=attempt, new_attempt=attempt + 1,
                worker_id=wid,
                exitcode=exitcode if isinstance(exitcode, int) else None,
            )
            from ouroboros.task_results import STATUS_INTERRUPTED, write_task_result
            if crash_signal is not None:
                # A signal death reserves no handoff: the dead attempt's open delegated runs end as an abrupt loss
                # (their owner attempt is gone), the retried attempt continues through continue_from. The verdict
                # passed is the status this caller writes next; review panels' runs stay theirs (#1006).
                try:
                    from ouroboros.delegate_custody_reconcile import attach_only_gateway, reconcile_task_runs
                    reconcile_task_runs(root, task_id, gateway_factory=attach_only_gateway,
                                        deliberate_terminal=STATUS_INTERRUPTED)
                except Exception:
                    log.warning("Signal death of %s: its delegated runs were not released; the sweep re-judges them",
                                task_id, exc_info=True)
            try:
                from ouroboros.task_carrier import admitted_opening

                write_task_result(  # a direct turn whose worker died before its own rows keeps its opening ref
                    root, task_id, STATUS_INTERRUPTED, _field_projector=lambda *row: admitted_opening(task, *row),
                    result=(f"Worker process died mid-task (attempt {attempt}"
                            f"{f', signal {crash_signal}' if crash_signal else ''}). Retrying."),
                    **r_cost_fields(),
                )
            except Exception:
                log.debug("Failed to write interrupted status for %s", task_id, exc_info=True)
            try:
                from ouroboros.owner_hurry import retry_reset

                retry_reset(
                    queue._task_drive_for_task(task, task_id),
                    root, task_id,
                    reason="worker_crash_requeue",
                )
            except Exception:
                log.debug("Crash-requeue retry reset failed for %s", task_id, exc_info=True)
        else:
            task, recovery_handoff = prepared_retry
        try:
            admitted = _readmit_crash_retry(job, queue, task, attempt)
        except TerminalFileRecoveryPending:
            # The reaper retains this exact job, not a second executor or a dispatch grant.
            job["_prepared_scheduled_crash_retry"] = (task, recovery_handoff)
            raise
        if admitted is None:
            return
        if isinstance(admitted, dict) and admitted.get("lane") == "conversation":
            from supervisor.conversation_lane import dispatch_admitted_turn

            try:
                dispatch_admitted_turn(admitted)  # outside Q: the retry's barrier, then its carrier
            except Exception:
                log.warning("Lane retry of %s admitted; its carrier could not start now (the lane's next pass retries)",
                            task_id, exc_info=True)
        admission_block = (
            str(admitted.get("_admission_blocked") or "")
            if isinstance(admitted, dict) else ""
        )
        if admission_block:
            from ouroboros.delegate_recovery import veto_worker_retry_handoff
            veto_worker_retry_handoff(
                root, task_id, recovery_handoff, admission_block,
            )
            reason_code = "worker_crash_retry_admission_blocked"
            try:
                from ouroboros.task_results import STATUS_FAILED, write_task_result
                write_task_result(
                    root,
                    task_id,
                    STATUS_FAILED,
                    result=(
                        "Worker crashed and its retry was blocked by the active "
                        f"{admission_block} admission fence."
                        # The Project's own refusals name what differs; a failed read's text may hold a path.
                        + (f" {admitted.get('_admission_detail')}" if admission_block in {
                            "project_routing_fence", "project_routing_fence_changed"} else "")
                    ),
                    reason_code=reason_code,
                    outcome_axes=terminal_outcome_axes(
                        lifecycle=STATUS_FAILED,
                        execution=EXECUTION_INFRA_FAILED,
                        reason_code=reason_code,
                        review_trigger="worker_terminal",
                    ),
                    **r_cost_fields(), **execution_close(task, meta, now=job.get("observed_dead_at")),
                )
            except Exception:
                log.debug(
                    "Failed to terminalize admission-blocked retry for %s",
                    task_id,
                    exc_info=True,
                )
            _pool()._emit_task_done_terminal(
                task,
                task_id,
                "failed",
                reason_code=reason_code,
                cost_fields=r_cost_fields(),
            )
    with _queue_lock:
        owned = _dead_job_is_current(job)
        if owned:
            _pool().RUNNING.pop(task_id)
    if terminal_event is not None and owned:
        # Host terminal publication follows withdrawal, as cancellation does.
        # Drain must not mistake it for a worker still preparing its files.
        _pool()._emit_task_done_terminal(
            task, task_id, terminal_event[0],
            reason_code=terminal_event[1], cost_fields=r_cost_fields(),
        )


def _readmit_crash_retry(job: dict, queue: Any, task: dict, attempt: int) -> Optional[dict]:
    """The crash retry's admission, one Q transaction; None when the job is no longer current (nothing touched).

    A conversation-lane turn returns to its lane (``conversation_lane.readmit_after_crash``): its recovery
    never waits on the project pool's capacity or crash fuse. Project work re-enters PENDING at the front,
    its billing binding read before Q.
    """
    from contextlib import nullcontext
    from ouroboros.project_placement import pending_placement, placement_blocked
    from supervisor.conversation_lane import conversation_row, readmit_after_crash
    from supervisor.queue_schedules import automatic_acquisitions
    from supervisor.queue_transitions import clear_acceptance_fence_for_attempt
    from supervisor.task_reaper import TerminalFileRecoveryPending

    w, task_id, meta = job["worker"], job["task_id"], job["meta"]
    lane_turn = conversation_row(meta)
    metadata = task.get("metadata")
    scheduled = not lane_turn and isinstance(metadata, dict) and bool(metadata.get("schedule_id"))
    # The Preparing tuple and scheduled enqueue stamp metadata in place. The dead actor and a prepared retry probe
    # must not share the new row's mutable metadata.
    candidate = {**task, "metadata": dict(metadata)} if isinstance(metadata, dict) and (lane_turn or scheduled) else task
    preparation = (queue.bindings_before_q(queue.DRIVE_ROOT, fresh=True) if lane_turn else
                   queue.prepared_root_billing(candidate))
    with preparation, _queue_lock:
        if not _dead_job_is_current(job):
            return None
        placement = {}
        if lane_turn:
            if placement_blocked(queue.DRIVE_ROOT, task):
                raise TerminalFileRecoveryPending("conversation crash retry placement changed")
            try:
                # Served by the enrolled off-Q observation. A later move either fences the put
                # or finds this exact retry in Preparing and places it before releasing the fence.
                placement = pending_placement(queue.DRIVE_ROOT, task)
            except (OSError, ValueError, RuntimeError) as exc:
                raise TerminalFileRecoveryPending("conversation crash retry placement is unreadable") from exc
            # A carrier can die after sending its binding but before recording its start.
            # Its frame may have reached this exact row since the reaper took its copy.
            if not placement:
                carry_note_binding(meta, attempt, candidate, meta["task"])
        # #1183: the dead attempt's own active fence must not refuse its retry.
        # An unknown pid proves no exact owner, so its fence stays.
        if isinstance(getattr(w.proc, "pid", None), int):
            clear_acceptance_fence_for_attempt(task_id, task_attempt=attempt, pid=w.proc.pid)
        _pool().RUNNING.pop(task_id)
        try:
            if lane_turn:
                return readmit_after_crash(candidate, meta, placement=placement)
            # The host's own readmission of this same row: its attested absence of a Project stays.
            with (automatic_acquisitions() if scheduled else nullcontext(),
                  queue.host_readmission(task_id, "crash_retry")):
                admitted = queue.enqueue_task(candidate, front=True)
            if (scheduled and isinstance(admitted, dict) and admitted.get("_admission_blocked")
                    and admitted.get("_admission_contention") is True
                    and admitted.get("_admission_never_admitted") is True):
                raise TerminalFileRecoveryPending("scheduled crash retry admission contended")
            return admitted
        except Exception:
            _pool().RUNNING[task_id] = meta
            raise


def _reaper():
    """Keep the pump and its facade patch points late-bound (queue imports it)."""
    from supervisor import task_reaper
    return task_reaper


def _submit_terminal_file_recovery(ctx: Any, task_id: str, meta: dict, state: dict) -> None:
    """Submit one attempt through the existing reaper; health retries a failed submission."""
    from supervisor import queue as q

    with q._queue_lock:
        if (ctx.RUNNING.get(task_id) is not meta
                or meta.get("_terminal_file_recovery") is not state
                or state["in_flight"] or state["event_sent"]):
            return
        state["in_flight"] = True
    try:
        q._ensure_reaper_started()
        q._reap_queue.put({"kind": "terminal_file_recovery", "ctx": ctx,
                           "task_id": task_id, "meta": meta, "state": state})
    except Exception:
        with q._queue_lock:
            state["in_flight"] = False
        log.warning("Terminal file recovery remains pending for %s", task_id, exc_info=True)


def enqueue_terminal_file_recovery(ctx: Any, evt: dict, task: dict) -> bool:
    """Retain a legacy/faulted completion in its existing RUNNING owner, off drain.

    The private in-memory latch is not persisted or a successful-save receipt.
    Child terminal bytes and existing pending refs remain restart authority.
    Repeated fault events only re-arm the existing health cadence, not a hot loop.
    """
    from supervisor import queue as q

    task_id = str(evt.get("task_id") or task.get("id") or "")
    with q._queue_lock:
        meta = ctx.RUNNING.get(task_id)
        if not isinstance(meta, dict):
            return False
        attempt = int(meta.get("attempt") or task.get("_attempt") or 1)
        stamp = evt.get("_files_prepared_attempt")
        if stamp is not None and stamp != attempt:
            return False
        state = meta.get("_terminal_file_recovery")
        if isinstance(state, dict):
            if state["attempt"] != attempt:
                return False
            # A returned frame reached drain but its CURRENT publication was
            # unreadable. Leave the next retry to health, not this event loop.
            if stamp is not None:
                state["event_sent"] = False
            return True
        state = {"attempt": attempt, "event": {**_reaper().task_event_ancestry(task), **evt}, "task": dict(task),
                 "in_flight": False, "event_sent": False}
        meta["_terminal_file_recovery"] = state
    _reaper()._submit_terminal_file_recovery(ctx, task_id, meta, state)
    return True


def retry_terminal_file_recoveries() -> None:
    """Revisit only explicitly retained completions on the ordinary health tick."""
    from supervisor import queue as q

    with q._queue_lock:
        pending = [(tid, meta, meta.get("_terminal_file_recovery"))
                   for tid, meta in _pool().RUNNING.items()
                   if isinstance(meta, dict) and isinstance(meta.get("_terminal_file_recovery"), dict)]
    _reaper()._retry_deferred_reap_jobs()
    for task_id, meta, state in pending:
        _reaper()._submit_terminal_file_recovery(_pool(), task_id, meta, state)


def _recover_terminal_files(job: dict) -> None:
    from ouroboros.headless import prepare_terminal_task_files, terminal_task_files_ready
    from ouroboros.task_results import load_task_result
    from supervisor import queue as q

    ctx, task_id, meta, state = (job[key] for key in ("ctx", "task_id", "meta", "state"))
    worker_id = meta.get("worker_id")
    task = state["task"]
    event = {**state["event"], "_files_prepared_attempt": state["attempt"]}
    proposal = event.pop("_resume_notice", None)

    def owns_job():
        return ctx.RUNNING.get(task_id) is meta and meta.get("_terminal_file_recovery") is state

    with q._queue_lock:
        if not owns_job() or state["event_sent"]:
            return
        if proposal:
            # Even the worker and attempt can be reused by a later Resume.
            handoff, resume, notice = proposal
            selected = task.get("_budget_pause_resume")
            if (handoff != task.get("_phase_generation") or event.get("execution_owner") != task.get("_execution_owner")
                    or selected and any(selected.get(k) != v for k, v in resume.items())):
                del meta["_terminal_file_recovery"]  # a stale frame cannot release a new launch
                return
        worker = ctx.WORKERS.get(worker_id)
    try:
        prepared = prepare_terminal_task_files(ctx.DRIVE_ROOT, task)
        current = load_task_result(ctx.DRIVE_ROOT, task_id, strict=True) or {}
        terminal = terminal_task_files_ready(ctx.DRIVE_ROOT, task, current)
        source_present = prepared.get("terminal_source_present")
        if not terminal and source_present is not False:
            # Preserve the existing durable-publication requirement. A disk
            # outage is retryable file custody, never a second model attempt.
            log.warning("Cannot publish terminal files for %s: %s", task_id, prepared.get("error") or "publication incomplete")
            return
        if proposal:
            pause = current.get("budget_pause") or {}
            grant = pause.get("grant") or {}
            with q._queue_lock:
                if not owns_job():
                    return
                repark = (not terminal and pause.get("state") == "paused" and grant.get("revoked_at")
                          and grant.get("grant_id") == resume["grant_id"] and pause.get("pause_id") == resume["pause_id"])
                if repark and meta["task"].get("_budget_pause_resume") is selected and selected:
                    meta["task"].pop("_budget_pause_resume")
            if repark:  # A lifecycle fault would end the saved pause.
                from supervisor.events_budget import install_exact_budget_pause

                install_exact_budget_pause(ctx, task_id, pause, source="terminal_file_recovery")
                return
            if terminal and (prepared.get("resume_notice") or {}).get("delivery_id") == notice["delivery_id"]:
                from ouroboros.observability import stamp_finalization_enqueue

                # The outbox owns retries. A retry of task_done carries only the same id.
                _pool().get_event_q().put(stamp_finalization_enqueue(notice))
                state["event"]["_child_answer_id"] = event["_child_answer_id"] = notice["delivery_id"]
        with q._queue_lock:
            if not owns_job():
                return
            if event.get("worker_id") is None and worker_id is not None:
                event["worker_id"] = worker_id
            if terminal:
                event["status"] = current["status"]
            # A real invalid terminal uses the existing lifecycle-fault path
            # on drain. An I/O failure above does not fabricate such a result.
            state["event_sent"] = True
            state["terminal_source_present"] = source_present
        try:
            _pool().get_event_q().put(event)
        except Exception:
            with q._queue_lock:
                state["event_sent"] = False
            raise
        if terminal and worker is not None and not worker.proc.is_alive():
            # Only the captured dead process can be replaced; a newer pool is
            # never touched by completion of an old file job.
            _reaper()._respawn_after_reap(q, _pool(), int(worker_id), expected_worker=worker)
    except Exception:
        log.warning("Terminal file recovery failed for %s", task_id, exc_info=True)
    finally:
        with q._queue_lock:
            state["in_flight"] = False
