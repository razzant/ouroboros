"""Off-loop worker custody keeps supervisor ticks responsive (<100ms).

One background reaper owns kill/join (up to ~5s), service-log archive and respawn outside Q.
The loop marks ``reaping`` to exclude assignment/crash detection and hands over a decided job. ``supervisor.queue`` re-exports ``_reap_queue``,
``_ensure_reaper_started`` and ``_reap_timed_out_task``.
"""

from __future__ import annotations

import logging
import pathlib
import queue as _stdqueue
import threading
import time
import uuid
from typing import Any, Dict, Optional

from ouroboros.outcomes import EXECUTION_INFRA_FAILED, terminal_outcome_axes
from ouroboros.task_carrier import admitted_opening
from ouroboros.utils import append_jsonl, utc_now_iso
from supervisor.events_chat_delivery import HOST_NARRATION
from supervisor.log_addressing import bound_project_chat_id as _bound_project_chat_id
from supervisor.message_bus import notification_chat_route, send_with_budget

log = logging.getLogger(__name__)

reap_queue: "_stdqueue.Queue[Dict[str, Any]]" = _stdqueue.Queue()
_reaper_thread: "Optional[threading.Thread]" = None
_reaper_start_lock = threading.Lock()
_deferred_reap_jobs: list[dict] = []


class TerminalFileRecoveryPending(RuntimeError):
    """The captured task still owns files; retry on health, never replay model work."""


def unsettled_end(job: dict, proc: Any, held: str, pending: str) -> TerminalFileRecoveryPending:
    """The one diagnosis of an end a retained reaper job cannot prove yet (a dead worker's Job, an idle or unready
    stop): each health replay raises it, loud only the first time (``quiet``), and ~30s into the hold (from the
    observed death, else the first replay) it is disclosed once, a warning and a ``worker_job_unsettled`` row."""
    from supervisor import queue as _q

    replay = job["_settle_replays"] = int(job.get("_settle_replays") or 0) + 1
    if not job.get("_unsettled_disclosed") and time.time() - float(
            job.get("observed_dead_at") or job.setdefault("_held_since", time.time())) >= 30:
        job["_unsettled_disclosed"] = True
        log.warning("Worker %s %s: held until its end is proven or a Restart ends it (task %s)", job.get("worker_id"),
                    held, job.get("task_id") or "-")
        try:
            append_jsonl(_q.DRIVE_ROOT / "logs" / "supervisor.jsonl", {
                "ts": utc_now_iso(), "type": "worker_job_unsettled", "kind": job.get("kind"),
                "worker_id": job.get("worker_id"), "pid": getattr(proc, "pid", None),
                "task_id": job.get("task_id") or "", "replays": replay})
        except Exception:
            log.debug("Reaper: failed to log worker_job_unsettled for worker %s", job.get("worker_id"), exc_info=True)
    error = TerminalFileRecoveryPending(pending)
    error.quiet = replay > 1
    return error


def _submit_terminal_file_recovery(ctx: Any, task_id: str, meta: dict, state: dict) -> None:
    from supervisor.worker_health import _submit_terminal_file_recovery as submit
    submit(ctx, task_id, meta, state)


def enqueue_terminal_file_recovery(ctx: Any, evt: dict, task: dict) -> bool:
    from supervisor.worker_health import enqueue_terminal_file_recovery as enqueue
    return enqueue(ctx, evt, task)


def retry_terminal_file_recoveries() -> None:
    from supervisor.worker_health import retry_terminal_file_recoveries as retry
    retry()


def _recover_terminal_files(job: dict) -> None:
    from supervisor.worker_health import _recover_terminal_files as recover
    recover(job)


def _retry_deferred_reap_jobs() -> None:
    """The pump re-submits its own deferred jobs on a health tick, one replay each (``_replaying``).
    A job stays retained, the custody Stop reaches, until a replay settles it; handed back under Q."""
    from supervisor import queue as q

    with q._queue_lock:
        due = [job for job in _deferred_reap_jobs if not job.get("_replaying")]
    try:
        if due:
            q._ensure_reaper_started()
        with q._queue_lock:  # a cancel write is wholly before or after this hand-back
            for job in due:
                if job.get("_replaying") or not any(kept is job for kept in _deferred_reap_jobs):
                    continue
                job["_replaying"] = True  # task custody stays visible to Stop throughout the replay
                try:
                    q._reap_queue.put(job)
                except Exception:
                    job.pop("_replaying", None)  # no handoff: the next health tick can retry
                    raise
    except Exception:
        log.warning("Deferred reaper work remains pending", exc_info=True)


def reaper_loop() -> None:
    from supervisor.queue import _queue_lock

    while True:
        try:
            job = reap_queue.get()
        except Exception:
            continue
        deferred = False
        try:
            if job.get("kind") == "pending_deadline":  # #939: an expired queued row, no worker
                from supervisor.queue_timeouts import _reap_pending_deadline
                _reap_pending_deadline(job)
            elif job.get("kind") == "terminal_file_recovery":
                _recover_terminal_files(job)
            elif job.get("kind") == "confirmed_dead_worker":
                from supervisor.worker_health import recover_confirmed_dead_worker
                recover_confirmed_dead_worker(job)
            elif job.get("kind") in ("idle_worker_retirement", "unready_worker_teardown"):
                from supervisor import worker_pool_lifecycle as lifecycle
                (lifecycle.reap_idle_worker if job["kind"] == "idle_worker_retirement" else lifecycle.finish_unready_teardown)(job)
            else:
                reap_timed_out_task(job)
        except Exception as exc:
            if isinstance(exc, TerminalFileRecoveryPending) or (job or {}).get("kind") in (
                    "idle_worker_retirement", "unready_worker_teardown"):
                deferred = True  # this pass must not consume a later health hand-back
                # Keep the same job/reservation until a health replay settles it.
                with _queue_lock:
                    if not job.pop("_replaying", None):
                        _deferred_reap_jobs.append(job)
                (log.debug if getattr(exc, "quiet", False) else log.warning)(
                    "Reaper custody pending for task %s, worker %s: %s", job.get("task_id"), job.get("worker_id"), exc,
                    exc_info=not isinstance(exc, TerminalFileRecoveryPending))
                continue
            log.error("Reaper failed for task %s", (job or {}).get("task_id"), exc_info=True)
            # Self-heal: an escape BEFORE the guarded teardown (top-of-function imports/extraction)
            # must not strand the slot at reaping=True (the crash detector skips reaping slots, so it
            # stays unrecoverable until restart). Clear reaping as step 5 does, and the task a timeout's
            # slot still names; never respawn: an early escape may have left the original worker alive.
            # That task and its row leave the slot only over proof its captured process ended
            # (``_exit_proven``, a gated one's whole Job too): unproven, the slot keeps both, as a wedge does.
            try:
                from supervisor import workers as _w_mod
                from supervisor.queue import _queue_lock as _ql
                from supervisor.worker_pool_lifecycle import settling

                _wid_raw = (job or {}).get("worker_id")
                if _wid_raw is not None:
                    with _ql:
                        _w = _w_mod.WORKERS.get(int(_wid_raw))
                        expected, row = (job or {}).get("worker"), (job or {}).get("meta")
                        bound = isinstance(row, dict) and getattr(_w, "detached_row", None) is row
                        held = bound and (settling(_w) or not _exit_proven((job or {}).get("proc")))
                        if _w is not None and (expected is None or _w is expected) and not held:
                            _w.reaping = False
                            if bound:
                                _w.busy_task_id, _w.detached_row = None, None
            except Exception:
                log.debug("Reaper: self-heal reaping-clear failed", exc_info=True)
        finally:
            with _queue_lock:  # a replay that did not defer again settled its retained job
                if not deferred and isinstance(job, dict) and job.pop("_replaying", None):
                    _deferred_reap_jobs[:] = [kept for kept in _deferred_reap_jobs if kept is not job]
            try:
                reap_queue.task_done()
            except Exception:
                pass


def ensure_reaper_started() -> None:
    """Start the reaper thread, or RESTART it if it ever died — otherwise a dead reaper
    would strand every ``reaping=True`` slot forever (assign skips it, no one respawns it)."""
    global _reaper_thread
    t = _reaper_thread
    if t is not None and t.is_alive():
        return
    with _reaper_start_lock:
        t = _reaper_thread
        if t is not None and t.is_alive():
            return
        if t is not None:
            log.warning("Task reaper thread had died; restarting it.")
        _reaper_thread = threading.Thread(target=reaper_loop, name="task-reaper", daemon=True)
        _reaper_thread.start()


def request_finalization_grace(
    task_drive: pathlib.Path, task_id: str, terminal_reason: str, *, chat_id: int, stamp: int,
    control_msg_id: str = "", toast_text: str = "", control_text: str = "",
    quiet: bool = False,
) -> str:
    """Ask a task to finalize cooperatively before the supervisor stops it.

    Both side effects of opening a grace window: the typed ``finalize_now``
    control on the task's ACTIVE drive (the one the loop drains — the child
    drive for forked/workspace tasks), which buys a tool-less final answer, and
    the owner-visible progress toast. Lives here with the rest of the
    supervisor's terminal-path mechanics so ``queue.py``'s enforce loop keeps
    only the DECISION.

    ``control_msg_id`` (S3, additive): the OWNER-STOP episode derives its
    control identity deterministically from the durable stop ``request_id``
    (§12.2 item 5) so a watchdog/restart replay appends the SAME id — the drain
    dedupes by msg_id, never a duplicate control. Absent = the generic timeout
    episode's fresh random id, byte-identical to the prior behavior.
    ``toast_text`` (additive) replaces the generic reached-terminal wording for
    an owner-requested episode.

    Returns the control's msg_id — the grace EPISODE's identity. The caller
    stores it next to the latch so ``withdraw_finalization_grace`` can retract
    exactly this episode; "" means no control is outstanding.
    """
    control_msg_id = str(control_msg_id or "") or uuid.uuid4().hex
    try:
        from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message
        if not write_owner_message(
            # ``control_text`` (additive) lets the owner-stop episode carry its
            # typed reason plus the bounded child projection in the control
            # payload while the short ``terminal_reason`` keeps naming the
            # toast/incident; absent = the reason itself, as before.
            task_drive, str(control_text or "") or terminal_reason, task_id,
            msg_id=control_msg_id, kind=KIND_FINALIZE_NOW,
        ):
            control_msg_id = ""
    except Exception:
        control_msg_id = ""
        log.debug("Failed to write finalize_now control for %s", task_id, exc_info=True)
    if quiet:
        # A cascade sweep speaks for the whole tree once; the per-task toast
        # would only decorate its summary.
        return control_msg_id
    try:
        from ouroboros.host_notice import notice
        from ouroboros.project_dialogue import TASK_CAUSE_PHRASES
        from supervisor import workers as _workers_mod
        cause = TASK_CAUSE_PHRASES.get(terminal_reason, "The task reached a limit")  # an unknown rail: its details
        _workers_mod.get_event_q().put({
            "type": "send_message",
            "chat_id": chat_id,
            "text": str(toast_text or "") or f"{cause}; it is wrapping up and stops after its grace window.",
            "role": "system", "system_type": "finalization_notice",
            "format": "markdown",
            "is_progress": True,
            "task_id": task_id,
            # Addressed to the task's card, authored by the supervisor: see
            # events.HOST_NARRATION. Without it this toast stamped the task's
            # last_progress_at and the next tick withdrew the episode it announced.
            HOST_NARRATION: True,
            # toast_tone=warning: a rail is a limit the task hit, not an error the owner must fix (TZ-2 C1).
            "progress_meta": {"task_incident": terminal_reason, "toast_tone": "warning",
                              "toast_once": f"{task_id}:{terminal_reason}:{stamp}",
                              "notice": notice("finalization_grace", details=f"task {task_id}, {terminal_reason}")},
            "ts": utc_now_iso(),
        })
    except Exception:
        log.debug("Failed to emit finalization grace warning for %s", task_id, exc_info=True)
    return control_msg_id


def withdraw_finalization_grace(
    task_drive: pathlib.Path, task_id: str, meta: Dict[str, Any], *, chat_id: int,
) -> bool:
    """Retract a grace window the supervisor no longer wants — the symmetric twin
    of ``request_finalization_grace``, and the ONLY correct way to end an episode.

    An episode is two things written together: the durable ``finalize_now``
    control in the task's mailbox and the ``finalization_requested_at`` latch in
    its RUNNING metadata. Retiring only the latch left the task holding a live
    kill order it would obey on its next drain — with no terminal condition
    pending and no kill coming — so this owns BOTH halves (plus the owner toast
    that promised a stop) and refuses to split them: if the control cannot be
    revoked, the latch stays and the caller retries on the next tick.

    Returns True when a whole episode was withdrawn.
    """
    if not float(meta.get("finalization_requested_at") or 0.0):
        return False
    control_msg_id = str(meta.get("finalization_control_msg_id") or "")
    if control_msg_id:
        revoked = False
        try:
            from ouroboros.owner_mailbox import revoke_owner_control
            revoked = revoke_owner_control(task_drive, task_id, control_msg_id)
        except Exception:
            log.debug("Failed to revoke finalize_now control for %s", task_id, exc_info=True)
        if not revoked:
            log.warning(
                "Could not revoke the finalize_now control for %s; keeping the grace latch "
                "so the episode stays whole (retried next tick).", task_id,
            )
            return False
    reason = str(meta.get("finalization_reason") or "the terminal condition")
    meta.pop("finalization_requested_at", None)
    meta.pop("finalization_reason", None)
    meta.pop("finalization_control_msg_id", None)
    try:
        # Plain progress, NOT a task_incident: the request's toast is styled as an
        # error in the UI, and its retraction is good news. It is emitted at most
        # once per episode, because the latch is already gone by here.
        from ouroboros.host_notice import notice
        from supervisor import workers as _workers_mod
        _workers_mod.get_event_q().put({
            "type": "send_message",
            "chat_id": chat_id,
            # Says what was DONE, not what the supervisor cannot know. The revocation
            # only reaches a reader that has not drained yet; whether this task had
            # already consumed the control is in-process state (`loop._owner_msg_seen`)
            # the supervisor cannot see, and claiming a cancelled stop after the task
            # took the order was a plain lie. Correcting the sentence, not adding an ack.
            "text": ("The stop request was withdrawn because its condition no longer applies; if the task "
                     "already read it, it may still wrap up."),
            "role": "system", "system_type": "finalization_notice",
            "format": "markdown",
            "is_progress": True,
            "task_id": task_id,
            HOST_NARRATION: True,
            "progress_meta": {"notice": notice("finalization_withdrawn", details=f"task {task_id}, {reason}")},
            "ts": utc_now_iso(),
        })
    except Exception:
        log.debug("Failed to emit finalization withdrawal for %s", task_id, exc_info=True)
    return True


def resolve_grace_episode_for_spared_task(
    task_drive: pathlib.Path, task_id: str, meta: Dict[str, Any], *,
    chat_id: int, own_progress: bool, now: float,
) -> bool:
    """What happens to an outstanding grace episode on a tick the task is NOT stopped.

    Two different reprieves reach this point and they are not the same answer:

    * The task made its OWN progress — that is the task answering the request, so the
      episode is withdrawn whole. A DESCENDANT's progress must not withdraw it: that
      spares the task deliberately but is not the task answering, and treating it as
      an answer re-armed the episode on every subtree flicker (one finalize_now and
      one owner toast per flicker, window never elapsing).
    * The task is merely SPARED. Sparing suspends the stop, so it suspends the window:
      the latch is the base of a clock measuring time the supervisor ACTUALLY intended
      to stop this task, not wall clock. A parent blocked in ``wait_tasks`` makes no
      own progress and drains no mailbox (drains happen at round boundaries), so a
      window that ran down while the subtree deliberately kept it alive killed it
      0.5s after its last child finished — zero usable grace, the finalize_now still
      unread, and a blind plan replay. The ask is NOT re-sent: one episode, one
      control, one toast. A withdrawal that could not be made durable lands here too
      and simply retries on the next tick.

    Returns True when the episode was withdrawn (the caller re-publishes the row).
    """
    if own_progress and withdraw_finalization_grace(
        task_drive, task_id, meta, chat_id=chat_id,
    ):
        return True
    meta["finalization_requested_at"] = now
    return False


def _kill_and_confirm_worker_dead(proc: Any, worker_id: int, task_id: str) -> bool:
    """Kill+join a timed-out worker (off the queue lock) and return True ONLY when it is PROVABLY
    dead. The Variant-A invariant gates the terminal write on the original being dead, so a
    final hard kill is attempted if the first did not confirm death, and an is_alive() that raises is
    treated as still-alive (fail-closed) — the caller then holds the slot (``_hold_wedged_worker``)."""
    from supervisor.worker_pool_lifecycle import join_worker, kill_worker_tree, stop_worker_job, worker_exited

    try:
        # Spare deliberately-kept services so a timeout kill leaves verifier-facing services alive;
        # they reparent to init and the custody reaper governs them (daemon roots are always spared).
        if proc is not None:
            if getattr(proc, "pid", None):
                stop_worker_job(proc) or kill_worker_tree(proc.pid, keep_services=True)
            elif proc.is_alive():
                proc.terminate()
            join_worker(proc, 5)
            if not worker_exited(proc) and getattr(proc, "pid", None):
                stop_worker_job(proc) or kill_worker_tree(proc.pid, keep_services=True)
                join_worker(proc, 2)
    except Exception:
        log.warning("Reaper: failed to terminate worker %d for task %s", worker_id, task_id, exc_info=True)

    if proc is None:
        return True
    try:
        if worker_exited(proc):
            return True
    except Exception:
        return False  # cannot confirm -> fail closed (treat as still alive)
    try:
        if getattr(proc, "pid", None):
            stop_worker_job(proc) or kill_worker_tree(proc.pid, keep_services=True)
        join_worker(proc, 2)
        return worker_exited(proc)
    except Exception:
        log.debug("Reaper: final hard-kill of worker %d failed for %s", worker_id, task_id, exc_info=True)
        return False


def _adopt_held_answer(q: Any, task: Dict[str, Any], task_id: str, attempt: int, cause: str) -> Dict[str, Any]:
    """The stored terminal row of an attempt finalized from its registered answer, else {}."""
    try:
        from ouroboros.working_checkpoint import adopt_registered_answer

        adopted = adopt_registered_answer(q.DRIVE_ROOT, task, task_id, attempt=attempt, cause=cause,
                                          registry_root=pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT))
    except Exception:
        log.error("Reaper: registered-answer finalization failed for %s", task_id, exc_info=True)
        return {}
    return dict(adopted) if adopted else {}


def _incident_chat_id(task: Any, owner_chat_id: int, ctx: Any = None) -> Optional[int]:
    """C4: an incident notice belongs to the TASK'S OWN chat, and a DURABLE project binding
    outranks even that (this send is DIRECT, so nothing re-addresses it downstream, while a
    task converted into a project mid-run keeps its origin chat on the row); the owner chat
    is only the absent-binding fallback (the same precedence queue.py uses for grace episodes).

    Routed through the ONE notification normalizer, so membership decides instead
    of truthiness: chat **0 is the Skill Review panel** and a task bound there
    keeps its incident there (the old `> 0` test both re-routed it to the owner
    AND then refused to send, because `if owner_chat_id:` drops 0 as well). A
    negative (A2A/internal) chat is suppressed and falls through to the owner
    fallback; ``None`` means there is no deliverable route at all."""
    row = task if isinstance(task, dict) else {}
    return notification_chat_route(
        _bound_project_chat_id(ctx, row.get("id"), row.get("parent_task_id"), row.get("root_task_id")) or None,
        row.get("chat_id"),
        # A 0/absent owner chat is "not configured", not the panel — only an explicit TASK binding routes to 0.
        owner_chat_id or None,
    )


def _stop_detail(ceiling_reached: bool, deadline_reached: bool) -> str:
    """The one human sentence for WHICH hard bound stopped a reaped task."""
    if ceiling_reached:
        return "Absolute ceiling reached; task stopped."
    if deadline_reached:
        return "Absolute deadline reached; task stopped."
    return "Task stopped."


def _hold_wedged_worker(task_id: str, task_type: str, worker_id: int, terminal_reason: str,
                        runtime_sec: float, notify_chat_id: Optional[int], task: Optional[dict] = None) -> None:
    """Strict fail-closed handling for a worker that would not confirm dead after repeated kills:
    persist a durable STATUS_RUNNING result so the task is reconcilable on the next generation (the
    custody reaper terminalizes the orphan after a worker_boot) instead of vanishing into limbo, then
    record a `task_reaper_wedged` event + an owner /restart hint. The caller leaves the slot
    reaping=True; this writes no terminal/retry/task_done and clears no flag, so it cannot race the
    still-live worker. The STATUS_RUNNING write is rank-2 (below the cancel-intent floor), so the
    monotonic merge guard drops it if the worker self-finalized a terminal/cancel result first. My human's
    direct turn (``task``) whose worker recorded nothing yet keeps its opening ref (``admitted_opening``) there,
    for the reap that settles it from that row alone. Never raises."""
    from supervisor import queue as _q

    try:
        from ouroboros.task_results import STATUS_RUNNING, write_task_result

        write_task_result(
            _q.DRIVE_ROOT, task_id, STATUS_RUNNING, _field_projector=lambda *row: admitted_opening(task or {}, *row),
            reason_code="reaper_wedged_worker_alive",
            result=(f"Timed-out worker for task {task_id} did not confirm dead after kill/join; slot "
                    "held reaping, task left running pending custody reap on the next generation."),
        )
    except Exception:
        log.debug("Reaper: failed to persist STATUS_RUNNING for wedged task %s", task_id, exc_info=True)
    log.error("Reaper: worker %d for task %s did NOT confirm dead after kill/join; holding the slot "
              "reaping (unavailable) and leaving the task RUNNING — no terminal/task_done/retry/respawn "
              "while the process may still be alive.", worker_id, task_id)
    try:
        append_jsonl(
            _q.DRIVE_ROOT / "logs" / "supervisor.jsonl",
            {
                "ts": utc_now_iso(), "type": "task_reaper_wedged",
                "task_id": task_id, "task_type": task_type, "worker_id": worker_id,
                "terminal_reason": terminal_reason, "runtime_sec": round(runtime_sec, 2),
            },
        )
    except Exception:
        log.debug("Reaper: failed to log task_reaper_wedged for %s", task_id, exc_info=True)
    if notify_chat_id is not None:
        try:
            from ouroboros.host_notice import notice

            send_with_budget(
                notify_chat_id,
                ("A timed-out worker did not stop after repeated kills; its task keeps running rather than race a "
                 "process that may still be alive, and its slot is held."),
                is_progress=True,
                task_id=task_id,
                progress_meta={
                    "task_incident": "task_reaper_wedged",
                    "toast_once": f"{task_id}:task_reaper_wedged:{worker_id}:{terminal_reason}",
                    "notice": notice("task_reaper_wedged", step="restart",
                                     details=f"task {task_id}, worker slot {worker_id}, {terminal_reason}"),
                },
                role="system", system_type="task_reaper_notice")
        except Exception:
            log.debug("Reaper: failed to send wedged owner notification for %s", task_id, exc_info=True)


def _emit_reap_task_done(
    workers_mod: Any, task: Dict[str, Any], task_id: str, task_type: str,
    terminal_reason: str, recon_fields: Dict[str, Any], terminal_metadata: Any,
) -> None:
    """The reap's terminal event — emitted AFTER the salvage delivery
    (AR2-5a): the salvage registers the owner's answer as OWED in the durable
    outbox first, so a crash between the two can no longer resolve the card
    while losing the answer. task_done itself is covered by the durable
    terminal result plus boot reconciliation. The timeout stamp selects the
    late checkpoint trigger; it grants no lineage or custody. Fail-soft."""
    try:
        done_chat_id = int(task.get("chat_id") or 0) if isinstance(task, dict) else 0
        workers_mod.get_event_q().put({
                "type": "task_done", "task_id": task_id, "task_type": task_type,
                "chat_id": done_chat_id, "status": "failed", "reason_code": terminal_reason,
                "outcome_axes": terminal_outcome_axes(lifecycle="failed", execution=EXECUTION_INFRA_FAILED, reason_code=terminal_reason, review_trigger="supervisor_terminal"),
                **recon_fields,
                "metadata": terminal_metadata,
                "_timeout_reap_finished": True,
        })
    except Exception:
        log.debug("Reaper: failed to emit task_done for %s", task_id, exc_info=True)


def _deliver_reap_salvage(
    _q: Any, task: Dict[str, Any], task_id: str, terminal_reason: str,
    unreconciled_runs: Optional[list] = None,
) -> None:
    """A2: a reap without a held answer delivers the salvaged answer through the
    shared durable outbox seam. Same seam, same dedupe as the cancel
    path; roots only, a child's result flows to its parent. Fail-soft.
    ``unreconciled_runs`` (GR5-2) rides the same message as the kill path's
    disclosure — a reap that left delegated runs open must say so."""
    if str(task.get("delegation_role") or "") == "subagent":
        return
    try:
        from ouroboros.observability import latest_llm_response_text, preserved_salvage_path
        from supervisor.terminal_delivery import deliver_unreviewed_salvage

        salvage_text = latest_llm_response_text(pathlib.Path(_q._task_drive_for_task(task, task_id)), task_id)
        deliver_unreviewed_salvage(
            pathlib.Path(_q.DRIVE_ROOT), task, task_id,
            # TZ-2 C1: the typed rail travels; the builder speaks the owner sentence
            # from the one cause table and keeps the code on the durable receipt.
            outcome="", reason_code=terminal_reason,
            salvaged_text=salvage_text,
            preserved_path=preserved_salvage_path(pathlib.Path(_q.DRIVE_ROOT), task_id),
            unreconciled_runs=list(unreconciled_runs or []),
        )
    except Exception:
        log.debug("Reaper: salvage delivery failed for %s", task_id, exc_info=True)


def _finish_self_finalized_task(
    _q: Any, workers_mod: Any, task: Dict[str, Any], task_id: str, task_type: str,
    self_status: str, _existing: Optional[Dict[str, Any]], terminal_metadata: Any,
    unreconciled_runs: Optional[list] = None, *, worker_id: Optional[int] = None,
    files_prepared_attempt: Optional[int] = None, timeout_reap_finished: bool = False,
) -> None:
    """Publish the task's own terminal and recover only unfinished artifacts.

    A matching preparation stamp means the file helper already completed this
    attempt; otherwise legacy callers may still owe pending/finalizing capture.
    CURRENT review, answer, and completed artifacts are never recaptured.
    Only the timeout reaper stamps its post-exit event for a detached child's checkpoint.
    """
    # Refresh only stale delegated-custody disclosures through their own writer.
    try:
        from ouroboros.delegate_terminal import refresh_terminal_reconciliation

        refresh_terminal_reconciliation(
            pathlib.Path(_q.DRIVE_ROOT), task_id, trigger="kill_path_clear",
        )
    except Exception:
        log.debug("Reaper: kill-path custody-disclosure refresh failed for %s",
                  task_id, exc_info=True)
    try:
        from ouroboros.headless import (
            ARTIFACT_STATUS_FINALIZING,
            ARTIFACT_STATUS_PENDING,
            finalize_task_artifacts,
            task_is_readonly_subagent,
        )

        _art = str((_existing or {}).get("artifact_status") or "").strip().lower()
        if (files_prepared_attempt is None
                and _art in {ARTIFACT_STATUS_PENDING, ARTIFACT_STATUS_FINALIZING}
                and not task_is_readonly_subagent(task)):
            finalize_task_artifacts(pathlib.Path(_q.DRIVE_ROOT), task)
    except Exception:
        log.debug("Reaper: artifact finalize for self-finalized %s failed", task_id, exc_info=True)

    # Owe the retained answer before task_done, through the same durable dedupe
    # as normal delivery; a missed worker frame must not lose the answer.
    try:
        from supervisor.terminal_delivery import deliver_miss_lane_outcome

        deliver_miss_lane_outcome(
            pathlib.Path(_q.DRIVE_ROOT),
            pathlib.Path(_q._task_drive_for_task(task, task_id)),
            # The durable row wins; the queue task row backfills routing
            # facts (chat/lineage/role) a sparse result may not carry.
            {**(task if isinstance(task, dict) else {}), **(_existing or {})},
            task_id, self_status,
            unreconciled_runs=list(unreconciled_runs or []),
        )
    except Exception:
        log.debug("Reaper: terminal delivery for self-finalized %s failed", task_id, exc_info=True)

    # A missed worker terminal still resolves its card through normal dispatch.
    try:
        done_chat_id = int(task.get("chat_id") or 0) if isinstance(task, dict) else 0
        workers_mod.get_event_q().put({
                "type": "task_done", "task_id": task_id, "task_type": task_type,
                "chat_id": done_chat_id, "status": self_status,
                "reason_code": str((_existing or {}).get("reason_code") or ""),
                "metadata": terminal_metadata,
                **({"_timeout_reap_finished": True} if timeout_reap_finished else {}),
                **({"worker_id": worker_id} if worker_id is not None else {}),
                **({"_files_prepared_attempt": files_prepared_attempt}
                   if files_prepared_attempt is not None else {}),
        })
    except Exception:
        log.debug("Reaper: failed to emit task_done for self-finalized %s", task_id, exc_info=True)
        if files_prepared_attempt is not None:
            raise TerminalFileRecoveryPending("saved terminal event was not delivered")


def _load_post_kill_terminal_result(
    q: Any, task: Dict[str, Any], task_id: str,
) -> tuple[str, Optional[Dict[str, Any]]]:
    """Read CURRENT, prepare only unfinished files; unknown source never permits replay."""
    from ouroboros.task_results import load_task_result
    from ouroboros.headless import prepare_terminal_task_files, terminal_task_files_ready

    try:
        existing = load_task_result(q.DRIVE_ROOT, task_id, strict=True) or {}
        if terminal_task_files_ready(q.DRIVE_ROOT, task, existing):
            return str(existing["status"]), existing
        prepared = prepare_terminal_task_files(pathlib.Path(q.DRIVE_ROOT), task)
        existing = load_task_result(q.DRIVE_ROOT, task_id, strict=True) or {}
    except Exception as exc:
        raise TerminalFileRecoveryPending("terminal publication read is unresolved") from exc
    if terminal_task_files_ready(q.DRIVE_ROOT, task, existing):
        return str(existing["status"]), existing
    if prepared.get("terminal_source_present") is not False:
        raise TerminalFileRecoveryPending("terminal files have not been published")
    return "", existing

# Per slot id: the respawn its spawn keeps refusing (the dead slot, since when, how often, the last cause). The
# health tick hands that slot back every tick while the refusal stands, so the refusal is logged with its traceback
# once per change of its cause and once when it ends, never once per tick: the log grows with change, not time.
_RESPAWN_REFUSALS: Dict[int, Dict[str, Any]] = {}


def _respawn_refused(worker_id: int, slot: Any, exc: BaseException) -> None:
    cause = f"{type(exc).__name__}: {exc}"
    refusal = _RESPAWN_REFUSALS.get(worker_id)
    if refusal is None or refusal["slot"] is not slot:  # a new dead slot opens its own episode
        refusal = _RESPAWN_REFUSALS[worker_id] = {"slot": slot, "since": time.time(), "refusals": 0, "cause": ""}
    refusal["refusals"] += 1
    if refusal["cause"] == cause:
        log.debug("Reaper: respawn of worker %d still refused (%s), refusal %d", worker_id, cause, refusal["refusals"])
        return
    refusal["cause"] = cause
    log.warning("Reaper: respawn failed for worker %d; clearing reaping for recovery (refusal %d of this slot: %s; "
                "the same refusal is logged again only when it ends)", worker_id, refusal["refusals"], cause,
                exc_info=True)


def _respawn_after_reap(
    q: Any, workers_mod: Any, worker_id: int, *, expected_worker: Any = None,
) -> None:
    """Reopen a reaped slot, leaving crash recovery available on failure (a refusal that stands is logged once per
    change of its cause and once when it ends: ``_RESPAWN_REFUSALS``)."""
    slot = None
    try:
        with q._queue_lock:
            slot = workers_mod.WORKERS.get(worker_id)
            if slot is None or (expected_worker is not None and slot is not expected_worker):
                return
        workers_mod.respawn_worker(worker_id, expected_worker=slot)
    except Exception as exc:
        _respawn_refused(worker_id, slot, exc)
        try:
            with q._queue_lock:
                worker = workers_mod.WORKERS.get(worker_id)
                if worker is not None and worker is slot:
                    worker.reaping = False
        except Exception:
            pass
    else:
        ended = _RESPAWN_REFUSALS.pop(worker_id, None)
        if ended is not None:
            log.info("Reaper: worker %d respawn refusals ended after %d refusal(s) over %.0fs (last: %s)", worker_id,
                     ended["refusals"], time.time() - ended["since"], ended["cause"])
    try:
        q.persist_queue_snapshot(reason="worker_respawn_after_reap")
    except Exception:
        log.debug("Reaper: failed to persist queue snapshot after respawn", exc_info=True)


def _timeout_job_is_current(job: dict, q: Any, workers: Any) -> bool:
    """The detached row is still this timeout's: same installation, its id neither queued again nor running as
    another attempt, and its captured slot, while still installed, busy with nothing else. Whoever retired that slot
    meanwhile (a stop of any platform, a warm return, a replacement) saw no row: the timeout settles it once its
    captured process is confirmed gone (``_kill_and_confirm_worker_dead``), never a later occupant's."""
    with q._queue_lock:
        worker = job.get("worker")
        live = q.RUNNING.get(job["task_id"])
        if str(q.DRIVE_ROOT) != job["drive_root"] or any(str(t.get("id")) == job["task_id"] for t in q.PENDING):
            return False
        if (worker is not None and workers.WORKERS.get(job.get("worker_id")) is worker
                and (worker.proc is not job.get("proc") or worker.busy_task_id not in (None, "", job["task_id"]))):
            return False
        return live is None or (live is job.get("meta") and int(live.get("attempt") or 1) == int(job.get("attempt") or 1))


def _exit_proven(proc: Any) -> bool:
    """A timeout's captured process (a gated one's whole Job too) is proven ended (``worker_exited``); an unknown read
    proves nothing. No process captured means nothing to prove."""
    from supervisor.worker_pool_lifecycle import worker_exited

    try:
        return proc is None or worker_exited(proc)
    except Exception:
        return False


def _release_timeout_slot(job: dict, q: Any) -> None:
    """Its captured process proven ended, the slot gives up the task and the row this timeout left it
    (``Worker.detached_row``); another binding of that slot is not this timeout's."""
    slot, row = job.get("worker"), job.get("meta")
    with q._queue_lock:
        if isinstance(row, dict) and getattr(slot, "detached_row", None) is row:
            slot.busy_task_id, slot.detached_row = None, None


def _recover_replaced_timeout_files(job: dict, q: Any, workers: Any) -> None:
    """File-only recovery for a dead original, with no authority over a new task/slot."""
    from ouroboros.headless import prepare_terminal_task_files
    from supervisor.worker_pool_lifecycle import worker_exited

    proc, task_id, task = job.get("proc"), job["task_id"], job["task"]
    if proc is not None and not worker_exited(proc):
        return  # A replacement is not proof the original (its whole Job, when gated) stopped writing.
    _release_timeout_slot(job, q)
    with q._queue_lock:
        same_root = str(q.DRIVE_ROOT) == job["drive_root"]
        if same_root and (task_id in q.RUNNING or any(str(t.get("id")) == task_id for t in q.PENDING)):
            return  # The same logical id belongs to another attempt now.
    if not same_root:
        prepare_terminal_task_files(pathlib.Path(job["drive_root"]), task)
        return  # Publication belongs to that installation's own event consumer.
    status, current = _load_post_kill_terminal_result(q, task, task_id)
    if status:
        _finish_self_finalized_task(
            q, workers, task, task_id, str(task.get("type") or ""), status, current,
            workers.terminal_task_metadata(task.get("metadata")),
            files_prepared_attempt=int(job.get("attempt") or 1), timeout_reap_finished=True,
        )


def reap_timed_out_task(job: Dict[str, Any]) -> None:
    """Kill off-loop and confirm death before publication; saved terminal wins.

    Only a hard bound (explicit deadline, absolute ceiling) queues this job, and it
    never retries: the dead attempt ends in its saved terminal, its held answer or
    Failed. Unfinished file publication retains this job for health retry without model
    replay. A replacement pool/task gets no teardown; old files remain recoverable.
    """
    from supervisor import queue as _q, workers as workers_mod

    worker_id = int(job.get("worker_id")) if job.get("worker_id") is not None else -1
    # Older in-process callers acquire this binding once, before any deferred replay.
    job.setdefault("worker", workers_mod.WORKERS.get(worker_id))
    job.setdefault("drive_root", str(_q.DRIVE_ROOT))
    if not _timeout_job_is_current(job, _q, workers_mod):
        _recover_replaced_timeout_files(job, _q, workers_mod)
        return
    proc = job.get("proc")
    task_id = str(job.get("task_id") or "")
    task = job.get("task") if isinstance(job.get("task"), dict) else {}
    task_metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    terminal_metadata = workers_mod.terminal_task_metadata(task_metadata)
    task_type = str(job.get("task_type") or "")
    terminal_reason = str(job.get("terminal_reason") or "idle_timeout")
    attempt = int(job.get("attempt") or 1)
    owner_chat_id = int(job.get("owner_chat_id") or 0)
    runtime_sec = float(job.get("runtime_sec") or 0.0)
    hb_lag_sec = float(job.get("hb_lag_sec") or 0.0)
    hb_stale = bool(job.get("hb_stale"))
    deadline_reached = bool(job.get("deadline_reached"))
    ceiling_reached = bool(job.get("ceiling_reached"))
    incident_toast_once = str(job.get("incident_toast_once") or f"{task_id}:{terminal_reason}:{attempt}")
    # An exited process is never signalled again: its PID may already be another process's; an unknown read leaves
    # the confirming kill to decide, failing closed.
    confirmed = _exit_proven(proc) or _kill_and_confirm_worker_dead(proc, worker_id, task_id)
    if confirmed:
        _release_timeout_slot(job, _q)
    if not _timeout_job_is_current(job, _q, workers_mod):
        _recover_replaced_timeout_files(job, _q, workers_mod)
        return
    if not confirmed:
        _hold_wedged_worker(task_id, task_type, worker_id, terminal_reason, runtime_sec,
                            _incident_chat_id(task, owner_chat_id, _q), task)
        return

    workers_mod._reconcile_confirmed_dead_review_owner(int(getattr(proc, "pid", 0) or 0))
    with _q._queue_lock:
        from supervisor.worker_health import _retire_dead_model_consumers
        _retire_dead_model_consumers(job)

    try:
        from ouroboros.tools.services import archive_task_service_logs

        archive_task_service_logs(pathlib.Path(_q.DRIVE_ROOT), task_id, task)
    except Exception:
        log.debug("Reaper: failed to archive service logs for %s", task_id, exc_info=True)

    # A killed worker cannot release its delegated runs. Reconcile and re-audit
    # through cancellation's existing owner before publishing its terminal.
    from supervisor.cancel_publication import _audit_delegated_runs_on_kill, _custody_disclosure_fields

    custody_audit = _audit_delegated_runs_on_kill(_q, task_id, trigger=f"reaper_{terminal_reason}")
    unreconciled = list(custody_audit.get("unreconciled") or [])

    from ouroboros.task_results import STATUS_FAILED, load_task_result, write_task_result

    # Confirmed-dead files precede publication. A hard bound stays terminal even over
    # a live pause of the dead attempt: there is no retry for that pause to hold.
    self_status, _existing = _load_post_kill_terminal_result(_q, task, task_id)
    if not _timeout_job_is_current(job, _q, workers_mod):
        _recover_replaced_timeout_files(job, _q, workers_mod)
        return

    if self_status:
        _finish_self_finalized_task(_q, workers_mod, task, task_id, task_type, self_status, _existing,
                                    terminal_metadata, unreconciled, worker_id=worker_id,
                                    files_prepared_attempt=attempt, timeout_reap_finished=True)
    else:
        from ouroboros.terminal_time import captured_task_attempt

        physical_attempt = captured_task_attempt(task, job.get("attempt"))
        # The outbox owns a held answer. Reuse it before considering any intermediate response.
        adopted_answer = _adopt_held_answer(
            _q, task, task_id, attempt if physical_attempt is None else physical_attempt, terminal_reason,
        )
        # 3. Reconstruct real cost/rounds from the usage ledger (the killed worker never
        #    finalized; the event would otherwise carry zeros and understate metrics).
        #    A failure here cannot abort teardown before the slot is respawned.
        try:
            recon_fields = _q.reconstruct_task_cost(task_id, fields=True)
        except Exception:
            log.error("Reaper: task cost authority failed for %s", task_id, exc_info=True)
            recon_fields = {"cost_accounting_status": "unavailable", "cost_final": False,
                            "cost_accounting_error": "ledger_unavailable"}

        # Preserve the last assistant text on the canonical drive before cleanup.
        salvage_note = ""
        try:
            from ouroboros.observability import salvaged_output_note
            if not adopted_answer:
                salvage_note = salvaged_output_note(
                    _q._task_drive_for_task(task, task_id), task_id,
                    preserve_root=pathlib.Path(_q.DRIVE_ROOT),
                )
        except Exception:
            log.debug("Reaper: failed to salvage last LLM response for %s", task_id, exc_info=True)

        # The shared attempt reset revokes the dead attempt's controls while preserving
        # exact owner text, and archives owner_hurry.
        try:
            from ouroboros.owner_hurry import retry_reset

            retry_reset(_q._task_drive_for_task(task, task_id), _q.DRIVE_ROOT, task_id,
                        reason=f"reaper_{terminal_reason}")
        except Exception:
            log.debug("Reaper: retry reset failed for killed task %s", task_id, exc_info=True)

        if not adopted_answer:
            try:
                write_task_result(
                    _q.DRIVE_ROOT, task_id,
                    STATUS_FAILED,
                    _field_projector=lambda current, incoming: admitted_opening(task, current, incoming),
                    reason_code=terminal_reason,
                    outcome_axes=terminal_outcome_axes(
                        lifecycle=STATUS_FAILED,
                        execution=EXECUTION_INFRA_FAILED,
                        reason_code=terminal_reason,
                        review_trigger="supervisor_terminal",
                    ),
                    # An empty current audit clears stale debt in the same write.
                    **_custody_disclosure_fields(custody_audit),
                    **recon_fields,
                    result=(
                        f"Task killed by {terminal_reason} after "
                        f"{int(runtime_sec)}s.{salvage_note}"
                    ),
                )
            except Exception:
                log.error(
                    "Reaper: failed to write terminal result for %s",
                    task_id,
                    exc_info=True,
                )

        if adopted_answer:
            # The adopted row publishes like any saved terminal; the outbox replays the answer.
            try:
                terminal_row = load_task_result(_q.DRIVE_ROOT, task_id) or {}
                _finish_self_finalized_task(
                    _q,
                    workers_mod,
                    task,
                    task_id,
                    task_type,
                    str(
                        terminal_row.get("status")
                        or adopted_answer.get("status")
                        or ""
                    ),
                    terminal_row,
                    terminal_metadata,
                    unreconciled,
                    timeout_reap_finished=True,
                )
            except Exception:
                log.warning(
                    "Reaper: held-answer terminal recovery failed for %s",
                    task_id,
                    exc_info=True,
                )

        try:
            append_jsonl(
                _q.DRIVE_ROOT / "logs" / "supervisor.jsonl",
                {
                    "ts": utc_now_iso(), "type": "task_terminal_timeout",
                    "task_id": task_id, "task_type": task_type, "reason": terminal_reason,
                    "worker_id": worker_id, "runtime_sec": round(runtime_sec, 2),
                    "heartbeat_lag_sec": round(hb_lag_sec, 2), "heartbeat_stale": hb_stale,
                    "attempt": attempt, "reaped_off_loop": True,
                    **({"adopted_answer_status": str(adopted_answer.get("status") or "")}
                       if adopted_answer else {}),
                },
            )
        except Exception:
            log.debug("Reaper: failed to log task_terminal_timeout for %s", task_id, exc_info=True)

        # Notification failures cannot hold the slot; route to its task's chat. An adopted
        # answer publishes as its own terminal and gets no stop notice.
        incident_chat_id = _incident_chat_id(task, owner_chat_id, _q)
        if incident_chat_id is not None and not adopted_answer:
            try:
                from ouroboros.host_notice import phrase
                from ouroboros.project_dialogue import TASK_CAUSE_PHRASES
                cause = TASK_CAUSE_PHRASES.get(terminal_reason, "")  # an unknown rail is named in the details only
                # The cause is one of a closed table of host phrases, so it stays in the template; the seconds do not.
                # #4074: this row leaves before any respawn attempt, and the slot may not be replaced, so it
                # states only what was observed — the cause, the seconds, the stop — never a restart.
                text, said = phrase("task_reaper_stopped", f"{cause + '; it' if cause else 'The task'} was stopped after "
                                    "{seconds} s.", seconds=int(runtime_sec), details=(
                                        f"task {task_id}, worker slot {worker_id}, {terminal_reason}. "
                                        + _stop_detail(ceiling_reached, deadline_reached)))
                send_with_budget(
                    incident_chat_id, text, is_progress=True, task_id=task_id,
                    progress_meta={"task_incident": "task_reaper_stopped", "toast_once": incident_toast_once,
                                   "notice": said["notice"]},
                    role="system", system_type="task_reaper_notice")
            except Exception:
                log.debug("Reaper: failed to send owner notification for %s", task_id, exc_info=True)

        if not adopted_answer:
            # AR2-5a ordering: salvage first (it registers the answer as OWED in
            # the durable outbox), only then task_done — see _emit_reap_task_done.
            _deliver_reap_salvage(_q, task, task_id, terminal_reason, unreconciled)
            _emit_reap_task_done(
                workers_mod, task, task_id, task_type, terminal_reason,
                recon_fields, terminal_metadata,
            )

    # Only the originally captured slot may be replaced.
    if job["worker"] is not None:
        _respawn_after_reap(_q, workers_mod, worker_id, expected_worker=job["worker"])
