"""Carries out a restart: the mind's own restart waits for running tasks, the owner's stops them at once.

Restart-adjacent helpers the composition root calls at shutdown time.

Manual and planned restarts share the live-task census, honest teardown reasons,
managed-update queue preservation, checkout serialization and event-bus shutdown.
The composition root binds the planned drain record to the performer that stops
its engine-pin daemon and requests exit.
"""

from __future__ import annotations

import os
import pathlib
import threading
import time
from typing import Any, Dict

# The engine-pin teardown's modules, bound while this generation's checkout is on disk: a restore lands an older tree
# before the restart, and a first import then would read it (``_stop_owned_daemon_for_new_pin``).
from ouroboros import (body_adoption, claudexor_daemon, claudexor_runtime, config, engine_pin_policy, host_notice, remote_engines,
                       server_control, store_switch)
from ouroboros.git_observation import TargetReadError, git_scan_env, git_scan_output, git_status_args, local_git_objects
from ouroboros.launch_roots import packaged_body
from ouroboros.server_process import (
    DATA_DIR, _owner_restart_requested, _request_restart_exit, _restart_requested, end_task_runs, log,
    restart_notice,
)
from ouroboros.store_switch import capture_history_handoff, restart_preflight
from ouroboros.tools.shell_process import exit_finalization
from ouroboros.utils import append_jsonl, utc_now_iso

_RESTARTABLE_UPDATE_PHASES = frozenset({"pending_boot_smoke", "applying_replace"})
_LAST_RETURNING: set = set()  # this process's Restart: the ids its transaction returns
_LAST_RETURN_TX: dict = {"id": ""}  # ...and the one transaction that names them
_OWNER_STOP_BEGAN = threading.Event()  # ...and that its own owned stop began (the pin check keeps its stop)

# The current agent's request, before its finalization starts the existing drain.
# Q owns this record. The boundary serializes acceptance with dispatch marks and
# direct start, never with the requester's remaining work or the drain.
_AGENT_RESTART: dict = {}
_AGENT_RESTART_REPLY: dict = {}
agent_restart_boundary = threading.RLock()


def agent_restart_pending() -> bool:
    return _AGENT_RESTART.get("status") in {"awaiting", "accepted", "ready"}


def agent_restart_draining() -> bool:
    """The physical restart: the requester finished and the bounded drain runs (``ready``), not a stored evolution event."""
    return _AGENT_RESTART.get("status") == "ready"


def note_started_restart_work(task: dict) -> None:
    """Under Q, at an owner door that admitted a turn while this request is pending: the turn joins the request's started
    work, so its own subagents are not held as new independent work (``agent_restart_holds``). The owner's dialogue never
    waits for another task's request; only the physical drain saves new text (BIBLE P5)."""
    if agent_restart_pending() and str(task.get("id") or ""):
        _AGENT_RESTART.setdefault("started", {})[str(task["id"])] = str(task.get("root_task_id") or task["id"])


def agent_restart_snapshot() -> dict:
    """Host ACK over the existing queue publication; never restored as admission authority."""
    return {key: _AGENT_RESTART[key] for key in
            ("request_id", "task_id", "task_attempt", "status", "reason", "refusal") if key in _AGENT_RESTART}


def agent_restart_root_hold(task: dict) -> bool | None:
    """Memory only. A helper or continuation needs the full check outside the queue lock."""
    if not agent_restart_pending():
        return False
    from ouroboros.owner_wait import governing_continuation

    if task.get("delegation_role") == "subagent" or governing_continuation(task):
        return None
    tid = str(task.get("id") or "")
    return (_AGENT_RESTART.get("started") or {}).get(tid) != str(task.get("root_task_id") or tid)


def agent_restart_holds(task: dict) -> bool:
    """Only a proven continuation or a chain of admitted parents in the same started tree may run.
    Caller-supplied retry/resume flags grant no exemption."""
    if (held := agent_restart_root_hold(task)) is not None:
        return held
    from ouroboros.store import acquisition_budget
    from ouroboros.task_results import load_task_result
    from supervisor import queue, task_admission

    allowed = _AGENT_RESTART.get("started") or {}
    if governing := task_admission.governing_continuation(task):
        try:
            with acquisition_budget(0):
                root_path = task.get("budget_drive_root") or queue.DRIVE_ROOT
                stored = load_task_result(root_path, task.get("id"), strict=True) or {}
                continuing = (task_admission._owner_wait_current(task, stored) if governing == "owner_wait"
                              else task_admission._exact_resume_granted(task, root_path, existing=stored)
                              if governing == "exact_pause" else task_admission._working_resume_granted(
                                  task, root_path, existing=stored))
            if continuing:
                return False  # the existing launch owners still validate control, source, custody and money
        except Exception:
            return True  # unreadable continuation authority cannot make new work eligible
    root = str(task.get("root_task_id") or task.get("id") or "")
    rows = {str(row.get("id") or ""): row for row in queue.PENDING}
    rows.update({tid: meta.get("task") or {} for tid, meta in queue.RUNNING.items()})
    seen = set()
    while task and (tid := str(task.get("id") or "")) not in seen:
        if allowed.get(tid) == root:
            return False
        seen.add(tid)
        parent = str(task.get("parent_task_id") or "")
        if (not parent or task.get("delegation_role") != "subagent"
                or str(task.get("root_task_id") or "") != root):
            break
        if allowed.get(parent) == root:
            return False
        task = rows.get(parent)
    return True


def release_agent_restart(request_id: str, reason: str) -> None:
    """Release this request alone; never reopen an Update/Stop/Panic admission owner."""
    from supervisor import queue

    with queue._queue_lock:
        if _AGENT_RESTART.get("request_id") == request_id and agent_restart_pending():
            _AGENT_RESTART.update(status="released", refusal=reason)
            queue.publish_queue_snapshot(reason="agent_restart_released")  # the receipt the requester polls


def defer_evolution_restart(tx: dict, *, terminal_retry=None, task_attempt=None) -> str:
    """Bind terminal persistence or its saved decision to the exact intent's existing tick."""
    from supervisor import queue

    with queue._queue_lock:
        if (not agent_restart_pending() or not _AGENT_RESTART.get("evolution_restart")
                or tx.get("task_id") != _AGENT_RESTART.get("task_id")
                or (task_attempt is not None and task_attempt != _AGENT_RESTART.get("task_attempt"))):
            return ""
        if _AGENT_RESTART.get("status") != "ready":
            if terminal_retry is not None:
                _AGENT_RESTART.setdefault("evolution_terminal", terminal_retry)
            else:
                _AGENT_RESTART["evolution_terminal"] = None  # saved cycle, not requester status, now owns the decision
                _AGENT_RESTART["ready_event"] = {
                    **{key: _AGENT_RESTART[key] for key in ("request_id", "task_id", "task_attempt", "reason")},
                    "phase": "ready", "evolution_restart": True, "evolution_transaction": dict(tx),
                }
        return _AGENT_RESTART["request_id"]


def _requester_failed(ctx) -> bool:
    """Only a known terminal failure of the exact requester releases its hold."""
    from ouroboros.cancel_intents import has_active_intent
    from ouroboros.store import acquisition_budget
    from ouroboros.task_results import load_task_result

    if not _AGENT_RESTART.get("task_id") or _AGENT_RESTART.get("evolution_restart"):
        # Evolution owns the decision from intent intake: a durable task failure
        # can precede its terminal event. Lifecycle still decides Stop and refusal.
        return False
    try:
        with acquisition_budget(0):
            if has_active_intent(ctx.DRIVE_ROOT, _AGENT_RESTART["task_id"], strict=True):
                return True
            row = load_task_result(ctx.DRIVE_ROOT, _AGENT_RESTART.get("task_id"), strict=True) or {}
        return (int(row.get("task_attempt") or 1) == _AGENT_RESTART.get("task_attempt")
                and row.get("status") in {"failed", "cancelled", "interrupted", "timeout", "error"})
    except Exception:
        return False  # silence, unreadable state and an absent result prove no failure


def _accept_agent_restart(ctx) -> bool:
    """Try acceptance without waiting behind a mark writer on the supervisor loop.

    Awaiting intent already holds unsent independent work. A mark in flight
    finishes first; the next tick accepts. The tool receives no success before
    the matching ACK is published. No diagnostic marker participates.
    """
    from supervisor import queue
    from supervisor.active_activity import get_direct_activity_registry

    if not agent_restart_boundary.acquire(blocking=False):
        return False
    try:
        if not queue._queue_lock.acquire(blocking=False):
            return False
        try:
            if _AGENT_RESTART.get("status") != "awaiting":
                return _AGENT_RESTART.get("status") in {"accepted", "ready"}
            tid, attempt = _AGENT_RESTART["task_id"], _AGENT_RESTART["task_attempt"]
            meta = queue.RUNNING.get(tid) or {}
            direct = get_direct_activity_registry().get(tid)
            context = getattr(getattr(getattr(direct, "actor", None), "tools", None), "_ctx", None)
            valid = ((meta and int(meta.get("attempt") or 1) == attempt)
                     or (direct is not None and getattr(context, "task_id", None) == tid
                         and int(getattr(context, "task_attempt", None) or 1) == attempt))
            if queue.RETURNS_NAMED or _restart_requested.is_set() or not valid:
                _AGENT_RESTART.update(status="refused", refusal="requester_not_active_or_intake_closed")
            else:
                # Merge: an owner turn admitted while awaiting may already have finished, its child still queued.
                _AGENT_RESTART.update(status="accepted",
                                      started={**(_AGENT_RESTART.get("started") or {}), **_started_restart_work()})
            queue.publish_queue_snapshot(reason="agent_restart_intent")  # the receipt the requester polls
            return _AGENT_RESTART.get("status") == "accepted"
        finally:
            queue._queue_lock.release()
    finally:
        agent_restart_boundary.release()


def _started_restart_work() -> dict:
    from supervisor import queue
    from supervisor.active_activity import get_direct_activity_registry
    from supervisor.worker_assignment import _unsent

    started = {key: str((value.get("task") or {}).get("root_task_id") or key)
               for key, value in queue.RUNNING.items()}
    started.update({entry.activity_id: entry.activity_id for entry in get_direct_activity_registry().actors()
                    if entry.execution is not None and entry.execution.phase not in {"accepted", "admitted"}})
    started.update({str(row["id"]): str(row.get("root_task_id") or row["id"])
                    for row in queue.PENDING if _unsent(row) is not None})
    return started


def _perform_owner_restart(ctx: Any, reply=None) -> tuple[bool, str]:
    """Run the owner restart operation with an optional transport notice."""
    from supervisor.update_quiz_turn import checkout_reads_quiz_interval
    with capture_history_handoff() as handoff:
        ok, restart_msg = _safe_restart_serialized(ctx.safe_restart, reason="owner_restart",
                                                   unsynced_policy="rescue_and_reset")
    if not ok:
        handoff.resume_inline()
        return False, restart_msg
    quiz_reader = checkout_reads_quiz_interval(DATA_DIR, getattr(ctx, "REPO_DIR", None))
    from supervisor.workspace_preparation import pause_admission, resume_admission

    # Before this Restart's own restrictions exist: a launch or Resume already writing its marks hands over
    # to the still-running pool, which the follow-up restriction below would refuse at its put.
    try:
        pause_admission()
        from supervisor.followup_policy import record_restart, restart_schedule_transaction
        from supervisor.restart_returns import prepare_forwarding_owner_restart
        with restart_schedule_transaction(DATA_DIR):  # before this door displaces it: what an unread queue is owed
            transaction = prepare_forwarding_owner_restart(DATA_DIR)
            _LAST_RETURN_TX.update(id=transaction["transaction_id"], quiz_reader=quiz_reader)
            _OWNER_STOP_BEGAN.set()
            try:
                record_restart(DATA_DIR, new=True)
            except Exception:
                log.exception("Restart episode awaits boot persistence")
    except Exception:
        resume_admission()
        handoff.resume_inline()
        log.warning("Failed to write owner restart transaction", exc_info=True)
        return False, "could not write restart state."
    except BaseException:
        handoff.resume_inline()
        raise
    # Everything reversible is behind us (checkout landed, restart
    # door durable): from here the restart always follows, and every
    # unconfirmed stop is a critical diagnostic, never a deferral.
    try:
        stopped_task_ids = _stop_owned_work(ctx)
    except Exception:
        # The stop may not veto. Continuing this generation instead would leave the durable
        # door above live under it (reviews read it as a stop, follow-ups as a
        # restart in progress): the restart follows, and the next start reconciles the rest.
        log.critical("Owner restart: stopping owned work raised; the restart proceeds and the next "
                     "generation reconciles the remainder", exc_info=True)
        stopped_task_ids = []  # unknown: the notice claims no stopped task
    except BaseException:
        from supervisor.queue import reopen_queue_returns

        _OWNER_STOP_BEGAN.clear()
        reopen_queue_returns("owner_restart")  # no exit follows here: this generation keeps admitting
        handoff.resume_inline()
        raise
    try:
        if reply is not None:
            # Say only what happened: with nothing owned the stop sentence
            # named a task that was never running; saved work returns after it.
            held = _owner_restart_held_count(ctx)
            returning = len(_LAST_RETURNING)
            parts = [{"template": "Stopping active task. New settings apply to the next message."
                      if stopped_task_ids else "New settings apply to the next message."}]
            if returning:
                parts.append({"template": ("{n} task" if returning == 1 else "{n} tasks") + " will continue after the restart.",
                              "values": {"n": returning}})
            if held:
                parts.append({"template": "{n} queued task held until you resume it." if held == 1 else
                              "{n} queued tasks held until you resume them.", "values": {"n": held}})
            notice, said = host_notice.composed("restart_work", parts)
            reply(notice, "", said)
    except Exception:
        log.warning("Failed to send owner restart stop notice; continuing restart", exc_info=True)
    _request_restart_exit(owner=True)
    return True, ""


def _owner_restart_held_count(ctx: Any) -> int:
    """How many queued rows the Restart holds for an explicit Resume."""
    from supervisor.restart_retention import restart_held

    try:
        return sum(1 for task in list(ctx.PENDING or []) if restart_held(task))
    except Exception:
        return 0


def _owned_live_task_ids(ctx: Any, *, saved_pauses: bool = False) -> list:
    """Every id this generation's cancel intent can address: pooled tasks,
    in-process direct/ephemeral activities and running post-task synthesis —
    minus every saved pause (``restart_retention``) unless ``saved_pauses``: a task whose checkpoint
    is already stored survives the Restart as the same paused task, and a
    cancel intent minted for it here would outrank that pause at restore. A correspondent's Presence turn
    is never the owner's to stop here (``restart_retention.presence_turn``): the stop's custody ends it."""
    from supervisor.restart_retention import census_without_saved_pauses, presence_turn

    from ouroboros.post_task_checkpoint import POST_TASK_SYNTHESIS_INFLIGHT, POST_TASK_SYNTHESIS_LOCK
    from supervisor.active_activity import get_direct_activity_registry

    task_ids = [tid for tid, meta in dict(ctx.RUNNING or {}).items()
                if not presence_turn(meta.get("task") if isinstance(meta, dict) else None, DATA_DIR)]
    task_ids.extend(str(row.get("activity_id") or "") for row in get_direct_activity_registry().snapshot()
                    if row.get("kind") != "presence")
    root = str(pathlib.Path(DATA_DIR).resolve(strict=False))
    with POST_TASK_SYNTHESIS_LOCK:
        task_ids.extend(task_id for (path, task_id) in POST_TASK_SYNTHESIS_INFLIGHT if path == root)
    task_ids = [tid for tid in dict.fromkeys(task_ids) if tid]
    return task_ids if saved_pauses else census_without_saved_pauses(task_ids, DATA_DIR)


def _stop_owned_work(ctx: Any) -> list:
    """Manual Restart after the checkout gate and durable door: stop once, never veto.

    Admission is paused. Return named saved work only with fresh exit acknowledgment; retain prior pauses and
    withheld quiz openings without minting cancel intent. Cancel other owned live work with its typed reason.
    Native handoff never lends a delegated run: both end-run paths attach only, and the shared engine is kept
    except for the next pin's separate rule. Unconfirmed custody stays for boot. Return the one cancel census."""
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.claudexor_daemon import read_owned_gateway
    from ouroboros.delegate_custody import reconcile_orphaned_runs
    from ouroboros.owned_shutdown import begin_owned_stop, stop_owned_work
    from supervisor.restart_retention import census_without_saved_pauses, presence_turn
    from supervisor.update_quiz_turn import requires_quiz_reader
    from supervisor.worker_health import observe_stopping_calls
    from supervisor.workers import direct_chat_turns

    _OWNER_STOP_BEGAN.set()  # owner Rollback/Apply Update also restart as the owner, but never get here
    begin_owned_stop(DATA_DIR, cause="owner_restart")  # the grace starts here; cause and every pending stop are recorded before its waits
    returning, owner_waits = _prepare_owner_restart_returns(ctx)
    _LAST_RETURNING.clear()  # what the owner's notice counts: their works, never a correspondent's turn
    _LAST_RETURNING.update(tid for tid in returning
                           if not presence_turn((dict(ctx.RUNNING or {}).get(tid) or {}).get("task"), DATA_DIR))
    # owner 2026-10-08 (quiz d2f7532b): this Restart returns saved work instead of stopping it
    census = _owned_live_task_ids(ctx, saved_pauses=True)  # the kept saved pauses too: their runs end below
    withheld = set()
    if _LAST_RETURN_TX.get("quiz_reader") is False:
        withheld = {tid for tid, meta in dict(ctx.RUNNING or {}).items()
                    if isinstance(meta, dict) and requires_quiz_reader(meta.get("task"))}
        withheld.update(task["id"] for task in direct_chat_turns() if requires_quiz_reader(task) and task.get("id"))
    stopped = [tid for tid in census_without_saved_pauses(census, DATA_DIR) if tid not in returning | withheld]
    for task_id in stopped:
        try:
            request_cancel(DATA_DIR, task_id, reason="Owner restart", source="owner_restart",
                           requested_by="owner", requested_stop_policy="immediate",
                           allow_settled_target=True)
        except Exception:
            log.warning("Owner restart: cancel intent for %s was not recorded", task_id, exc_info=True)
    try:
        with observe_stopping_calls(DATA_DIR, ctx.RUNNING) as interrupted:
            confirmed = ctx.kill_workers(
                force=True, terminal_status="cancelled", result_reason="Owner restart stopped this task before process restart.",
                reconcile_delegate_custody=False, stop_source="owner_restart",
                retain_saved_work=True, preserve_running_task_ids=owner_waits,
                **{"preserve_pending": True, **_managed_update_pending_kwargs()},
            )
    except Exception:
        log.critical("Owner restart: worker shutdown raised; the restart proceeds and the next "
                     "generation reconciles the remainder", exc_info=True)
    else:
        interrupted("app_restart")
        if confirmed is False:
            log.critical("Owner restart: worker shutdown is unconfirmed; the restart proceeds and "
                         "the next generation reconciles the remainder")
    end_task_runs(DATA_DIR, [*returning, *(task_id for task_id in census if task_id not in stopped)],
                  gateway_factory=read_owned_gateway)  # kept work continues; its runs end
    from supervisor.queue_snapshot import saved_queue_undecided
    try:  # attach only; no replay_pending: a Restart re-POSTs nothing, the next generation's sweep does. An
        # unread saved queue (#5136) names owners this census cannot: None (unknown) leaves their runs to that sweep
        reconcile_orphaned_runs(DATA_DIR, running_task_ids=None if saved_queue_undecided() else set(),
                                gateway_factory=read_owned_gateway, attach_remote=False)
    except Exception:
        log.warning("Owner restart: delegated-run cancellation did not complete; custody retained",
                    exc_info=True)
    stop_owned_work(DATA_DIR)  # unconfirmed records stay stamped for the next start; never a veto
    return stopped


def _prepare_owner_restart_returns(ctx: Any) -> tuple:
    """The owner's Restart returns active work (owner 2026-10-08, quiz d2f7532b).

    One restart transaction names it before anything stops: parked owner waits
    (cold handoffs), interrupted runs and direct turns with saved working
    state, and the formerly runnable queue. The launcher's exit-42
    acknowledgement makes it fresh; without that the next boot holds it all.
    Returns ``(returning_ids, owner_wait_ids)``; a failure returns nothing.
    """
    try:
        from ouroboros.owner_wait import prepare_owner_wait_handoffs
        from supervisor.queue import name_queue_returns
        from supervisor.restart_retention import prepare_restart_returns
        from supervisor.update_quiz_turn import requires_quiz_reader
        from supervisor.workers import direct_chat_turns

        transaction_id, quiz_reader = _LAST_RETURN_TX["id"], _LAST_RETURN_TX.get("quiz_reader")
        running, direct = dict(ctx.RUNNING or {}), direct_chat_turns()
        owner_waits = prepare_owner_wait_handoffs(DATA_DIR, {
            tid: meta for tid, meta in running.items() if quiz_reader is not False or not (
                isinstance(meta, dict) and requires_quiz_reader(meta.get("task")))
        }, transaction_id, include_sleep=False,
            direct=[task for task in direct if quiz_reader is not False or not requires_quiz_reader(task)])
        queued = name_queue_returns(None, "owner_restart")  # its own rows, under Q; nothing starts from here on
        returning = prepare_restart_returns(DATA_DIR, dict(ctx.RUNNING or {}), queued,  # what the waits' look let start too
                                            transaction_id=transaction_id, direct=direct, quiz_reader=quiz_reader,
                                            owner_wait_ids=owner_waits)
        _LAST_RETURN_TX["id"] = transaction_id
        return returning | owner_waits, owner_waits
    except Exception:
        log.warning("Owner restart: saved work returns were not prepared; the next boot holds them", exc_info=True)
        return set(), set()


def arm_owner_restart_transaction() -> str:
    """A direct re-exec after the owner's Restart carries ONLY the transaction this
    Restart prepared — never another door's (an aborted update's) still-active one."""
    from ouroboros.delegate_recovery import PLANNED_RESTART_TRANSACTION_ENV, arm_active_planned_restart_transaction

    os.environ.pop(PLANNED_RESTART_TRANSACTION_ENV, None)
    own = _LAST_RETURN_TX["id"]
    if own and arm_active_planned_restart_transaction(DATA_DIR) == own:
        return own
    os.environ.pop(PLANNED_RESTART_TRANSACTION_ENV, None)
    return ""


def _stop_owned_daemon(label: str) -> None:
    """The attested owned-daemon stop a planned restart's pin change makes; never a veto.

    An unconfirmed stop was already disclosed by ``stop_outcome`` (critical log
    plus the ``process_stop_unconfirmed`` supervisor row, custody retained); a
    raising stop gets the same row here, as Panic records it. Either way the
    restart proceeds and the next generation attaches to a still-live daemon.
    """
    try:
        outcome = claudexor_daemon.get_owned_daemon().stop_outcome()
    except Exception as exc:
        log.critical("%s: owned Claudexor stop raised %s; custody is unconfirmed", label, type(exc).__name__)
        try:
            append_jsonl(pathlib.Path(DATA_DIR) / "logs" / "supervisor.jsonl", {
                "ts": utc_now_iso(), "type": "process_stop_unconfirmed",
                "purpose": claudexor_daemon.CUSTODY_PURPOSE, "reason": f"stop raised {type(exc).__name__}",
            })
        except Exception:
            log.critical("%s: failed to record unconfirmed daemon stop", label)
    else:
        if outcome == "unconfirmed":  # stop_outcome already disclosed the remainder
            log.critical("%s: owned Claudexor stop unconfirmed; custody retained, the "
                         "restart proceeds and the next generation attaches to the live daemon", label)


def _stop_owned_daemon_for_new_pin() -> None:
    """A restart replaces an off-pin daemon, but never downgrades a newer one.

    Both teardown paths for self-restart, Update, Restore and manual Restart (owner 3A) compare the next
    generation's pin with the attach-only handshake. An unprovisioned home, unpublished or unreadable pin,
    unreachable, foreign or stopped daemon leave the handoff untouched. A lower release pin keeps the newer
    daemon serving because its data may already require that version. A later cold start may fail. Restore's
    wording goes to the log (Accounts carries it, 07-managed-update-rule), comparing pins alone if the engine
    cannot be asked. A wording failure changes no decision.

    Other version or build changes require an attested stop so the next generation starts the pinned engine.
    Its first custody pass and resumed parents close the ended runs as absent without inventing spend.
    """
    remote_engines.check_next_generation()  # connected computers first, before any engine or tunnel stops
    if server_control.panic_termination_requested() or not claudexor_daemon.owned_daemon_provisioned():
        return
    pin = serving = None
    try:
        with exit_finalization(), local_git_objects():  # Only the pin read, never the handshake or stop.
            pin = _next_generation_pin()
        if server_control.panic_termination_requested():
            return
        if pin is not None:
            with claudexor_daemon.read_owned_gateway() as gateway:
                serving = (gateway.engine_version, gateway.engine_build_sha)
    except Exception as exc:
        log.info("Planned restart keeps the owned Claudexor daemon: the engine pin comparison is "
                 "unavailable (%s)", exc)
    transition = engine_pin_policy.engine_pin_transition(pin, serving)
    try:
        current = claudexor_runtime.get_runtime_manager().pin if pin and not serving else None
        if said := engine_pin_policy.engine_pin_lines(transition, current_pin=current, subject="The next generation"):
            log.warning("Planned restart: %s", " ".join(said))
    except Exception:
        log.warning("Planned restart could not word the engine pin; its decision stands", exc_info=True)
    if transition["action"] != "replace" or server_control.panic_termination_requested():
        return
    log.warning("Planned restart stops the owned Claudexor daemon: engine %s (%s) is serving while the "
                "checkout pins %s (%s); the next generation starts the pinned engine and the runs "
                "in flight end with this one", serving[0] or "unknown", serving[1][:12] or "unknown",
                pin.version, pin.build_sha[:12])
    _stop_owned_daemon("Planned restart")


def _next_generation_pin():
    """A pending store switch selects its target after cleanup, ahead of any adoption.
    The landed pin applies only when no bound candidate changes it. A deleted or
    unreadable candidate pin leaves the comparison unavailable.
    """
    if packaged_body(config.REPO_DIR):  # a switch or adoption an earlier checkout left in this data moves no package
        return claudexor_runtime.load_runtime_pin()
    intent = store_switch.read_switch_intent(DATA_DIR)
    if intent is not None:
        return store_switch.next_engine_pin(config.REPO_DIR, intent["target_sha"])
    state, raw = body_adoption.candidate_file_state(DATA_DIR, "ouroboros/" + claudexor_runtime._PIN_FILENAME)
    if state in ("none", "untouched"):
        return claudexor_runtime.load_runtime_pin()
    if state == "changed" and raw is not None:
        return claudexor_runtime.load_runtime_pin(data=raw)
    raise TargetReadError("Could not establish the adoption candidate's engine pin")


def _live_running_task_ids(ctx: Any) -> list:
    """Fresh pooled work, pending physical launches, and native owners; scout waits have their own policy."""
    from ouroboros.deadline_utils import activity_now
    from supervisor import queue
    from supervisor.active_activity import get_direct_activity_registry, is_parked_direct_entry
    from supervisor.events_worker_reports import pending_fresh_heartbeats, pending_heartbeat_rows
    from supervisor.restart_retention import presence_turn

    beats = pending_heartbeat_rows(ctx)  # bus proxy: never under Q
    with queue._queue_lock:  # admission moves PENDING to RUNNING under the same lock
        snapshot = dict(ctx.RUNNING or {})
        admitted = [str(task["id"]) for task in queue.PENDING
                    if task.get("_launch_claim") and task.get("admitted_dispatch") == "possible"]
    fresh = pending_fresh_heartbeats(beats, activity_now(time.time), queue.HEARTBEAT_STALE_SEC, snapshot)
    live = []
    for tid, meta in snapshot.items():
        if not isinstance(meta, dict) or presence_turn(meta.get("task"), DATA_DIR):
            continue
        try:
            hb = float(meta.get("last_heartbeat_at") or 0.0)
        except (TypeError, ValueError):
            hb = 0.0
        if (hb and 0 <= activity_now(time.time) - hb < queue.HEARTBEAT_STALE_SEC) or str(tid) in fresh:
            live.append(str(tid))

    # A direct turn parked in a durable owner wait is carried by the restart's
    # owner-wait handoff, exactly as the update fence treats it (#2191).
    return list(dict.fromkeys(live + admitted + [
        entry.activity_id for entry in get_direct_activity_registry().actors()
        if not is_parked_direct_entry(entry) and entry.kind != "presence"
    ]))


def _managed_update_pending_kwargs() -> dict:
    """Preserve queued work while a durable tx or its pre-tx quiesce owns restart."""
    try:
        from ouroboros.delegate_recovery import has_planned_restart_handoffs

        if (
            has_planned_restart_handoffs(DATA_DIR)
            and _restart_requested.is_set()
            and not _owner_restart_requested.is_set()
        ):
            return {"preserve_pending": True}
        from supervisor.update_merge import active_update_tx

        if active_update_tx():
            return {"preserve_pending": True}
        from supervisor.workers import repo_writer_admission_closed, worker_pool_admission_state

        gate = repo_writer_admission_closed()
        disabled = str(worker_pool_admission_state().get("disabled_reason") or "")
        if gate.startswith("managed_update:") or disabled == "managed_update":
            return {"preserve_pending": True}
        return {}
    except Exception:
        return {"preserve_pending": True}


def _safe_restart_serialized(safe_restart_fn, *, reason: str, unsynced_policy: str):
    """Serialize restart with update apply. A checkout keeps its update markers in its own .git. If an administrator
    has since taken over, leave its intent untouched. A package has no checkout to reset."""
    from ouroboros.deployment_policy import MANAGED_BODY, body_owner, body_replacement_refusal
    from supervisor import git_ops
    from supervisor.update_merge import acquire_update_lock, read_update_tx_strict, release_update_lock

    if not body_replacement_refusal() and (refusal := git_ops._update_checkout.boot_checkout_refusal(git_ops.current_repo_dir())):
        return False, f"Restart was deferred; no work was stopped: {refusal}"
    try:
        lock_fh = acquire_update_lock(restart=True)
    except RuntimeError:
        return False, "Managed update is changing the checkout; restart was deferred."
    except OSError as exc:
        # No checkout or teardown ran. Errors from safe_restart_fn remain unknown effects.
        return False, f"Managed update lock could not be acquired; restart was deferred ({exc})."
    try:
        foreign = git_ops._update_checkout.colab_checkout_kind(git_ops.current_repo_dir()) == "foreign"
        status, tx = ("foreign", {}) if foreign else read_update_tx_strict()  # never clear the foreign marker
        if status in ("corrupt", "future"):
            detail = "is unreadable" if status == "corrupt" else "was recorded by a newer version"
            return False, f"Managed update state {detail}; restart was deferred."
        if status == "valid" and tx.get("stash_restore"):
            return False, (
                "Local changes are still being recovered. Quit and reopen the desktop app, "
                "or restart the server process for a web deployment. Restart was deferred "
                "to preserve the current files."
            )
        if status == "absent" and not body_replacement_refusal() and not git_ops._clear_update_intent():
            return False, (
                "An update intent marker with no update transaction could not be removed; "
                "restart was deferred rather than applying an orphaned update."
            )
        if status == "valid" and str(tx.get("phase") or "") not in _RESTARTABLE_UPDATE_PHASES:
            whose = " It began before this deployment was managed; its administrator resolves it." if body_owner() == MANAGED_BODY else ""
            return False, f"Managed update merge is still being resolved; restart was deferred.{whose}"
        outcome = safe_restart_fn(reason=reason, unsynced_policy=unsynced_policy)
        refusal = outcome[0] and restart_preflight(DATA_DIR, getattr(git_ops, "REPO_DIR", ""))  # S10a: before teardown
        return (False, refusal) if refusal else outcome
    finally:
        release_update_lock(lock_fh)


def _noticed_bootstrap(safe_restart_fn):
    """Bootstrap's ``safe_restart``: a failure after it RAN (a refused checkout step, dependency
    sync, the import test) is also told in the owner's chat as the message's headline line; the
    whole message, Git's output included, stays in the returned value, the log and supervisor.jsonl.
    A reset blocked to protect local changes is told as kept files, not as a failure; a start that
    fell back to the recovery point is told too (the working branch keeps the code that failed).
    ``_safe_restart_serialized``'s deliberate deferrals never call it and stay silent."""
    def run(**kwargs):
        ok, msg = safe_restart_fn(**kwargs)
        fell_back = ok and str(msg).startswith("OK: fell back to")
        if not ok or fell_back:
            headline = (str(msg).splitlines() or ["no detail"])[0]
            kept = headline.partition(": ")[2]  # after "Failed checkout <branch>"
            # One phrase; Git's headline (its commit, branch and blocked paths) is the notice's detail.
            try:
                from ouroboros.host_notice import fields, fixed_source
                from supervisor.message_bus import notification_chat_route, send_with_budget
                from supervisor.state import load_state

                owner_chat = notification_chat_route(load_state().get("owner_chat_id"))
                if owner_chat is not None:
                    text = fixed_source("startup_bootstrap", 2 if fell_back else int(kept.startswith("Reset blocked (")))
                    send_with_budget(owner_chat, text, role="system", system_type="startup_notice",
                                     progress_meta=fields("startup_bootstrap", details=headline))
            except Exception:
                log.warning("Bootstrap failure notice was not delivered", exc_info=True)
        return ok, msg
    return run


def _begin_task_teardown(restart_requested: bool) -> tuple[str, str]:
    """The planned restart and Quit start tearing tasks down: admission pauses first, so a launch or
    Resume already writing its marks hands over to the still-running pool (``pause_admission``);
    returns ``_shutdown_task_cleanup_args``."""
    from supervisor.workspace_preparation import pause_admission

    pause_admission()
    return _shutdown_task_cleanup_args(restart_requested)


def _shutdown_task_cleanup_args(restart_requested: bool, stop_source: str | None = None) -> tuple[str, str]:
    """Return ``(terminal_status, result_reason)`` for tasks torn down by a graceful server shutdown: a requested
    restart (exit 42), the application's Quit, the launcher's end or an external SIGTERM/SIGINT is not a worker
    death, so a still-running task is finalized as ``cancelled`` with a reason naming that stop (``stop_source``,
    default the live ingress ``server_process.server_stop_source``), not the stopped-worker text the pool writes
    for a death it recovers. Its callers pass ``stop_source="server_shutdown"``, the typed cause that makes it a
    technical interruption the owner may Continue; the text never changes that source.
    """
    if restart_requested:
        return "cancelled", ("Server restarted before this task finished; the task was "
                             "interrupted by the restart, not a worker crash.")
    if stop_source is None:
        from ouroboros.server_process import server_stop_source
        stop_source = server_stop_source()
    words = {"launcher_quit": "the application was quit", "launcher_gone": "the application that started it ended",
             "external_signal": "external stop/restart signal"}.get(stop_source, "the server stopped")
    return "cancelled", (f"Server shut down ({words}) before this task finished; "
                         "the task was interrupted, not a worker crash.")


def _shutdown_supervisor_event_bus() -> None:
    try:
        from supervisor.workers import shutdown_event_q

        shutdown_event_q()
    except Exception:
        pass


# Composition-root bindings stay explicit; the restart lifecycle lives here.
def _restart_current_process(server, host: str, port: int) -> None:
    # Every direct restart reaches this seam, including an assisted update whose
    # native waits were already moved to PENDING before its resolver ran.
    try:
        from ouroboros.delegate_recovery import PLANNED_RESTART_TRANSACTION_ENV, arm_active_planned_restart_transaction
        from supervisor.update_merge import read_update_tx_strict

        from ouroboros.server_control import _restart_stop_requested
        if _restart_stop_requested:
            server.os.environ.pop(PLANNED_RESTART_TRANSACTION_ENV, None)
        elif server.DATA_DIR == DATA_DIR and _OWNER_STOP_BEGAN.is_set():
            arm_owner_restart_transaction()  # only the work THIS owner Restart named returns
        elif getattr(server, "_planned_delegate_restart_transaction_id", ""):
            own = server._planned_delegate_restart_transaction_id
            if arm_active_planned_restart_transaction(server.DATA_DIR) != own:
                server.os.environ.pop(PLANNED_RESTART_TRANSACTION_ENV, None)
        else:
            status, tx = read_update_tx_strict()
            if status == "valid" and tx.get("phase") in _RESTARTABLE_UPDATE_PHASES:
                arm_active_planned_restart_transaction(server.DATA_DIR)
    except Exception:
        server.log.warning("Direct restart transaction could not be armed; continuation remains unconfirmed", exc_info=True)
    server._restart_current_process_impl(
        host, port, repo_dir=server.REPO_DIR, log=server.log,
        owner_initiated=server._owner_restart_requested.is_set(),
    )


def _handle_restart_in_supervisor(server, evt: Dict[str, Any], ctx: Any) -> None:
    """Handle agent restart request: drain live tasks across loop ticks, then
    graceful shutdown + exit(42). Never sleeps on the dispatch thread."""
    from supervisor import queue

    request_id = str(evt.get("request_id") or "")
    if evt.get("phase") == "intent":
        if not request_id or not evt.get("task_id") or type(evt.get("task_attempt")) is not int or evt["task_attempt"] < 1:
            return
        registered = False
        with queue._queue_lock:
            if _AGENT_RESTART.get("request_id") != request_id:
                if agent_restart_pending():
                    _AGENT_RESTART_REPLY.clear()
                    _AGENT_RESTART_REPLY.update(request_id=request_id, status="refused", refusal="restart_already_pending")
                    queue.publish_queue_snapshot(reason="agent_restart_refused")
                    return
                _AGENT_RESTART.clear()
                _AGENT_RESTART.update({**evt, "status": "awaiting", "started": {}})
                registered = True
        if registered:
            # Defect 4 of #6659: the verify record is the supervisor's to write, and only for a
            # request it has taken in — the request itself names the expected commit and branch
            # (``control_events.request_restart_intent``). A plain request refused behind a
            # pending Evolution restart therefore can never replace that claim before the
            # refusal lands. A record that cannot be persisted refuses the request instead of
            # letting the restart proceed without one.
            if not packaged_body() and str(evt.get("expected_sha") or "").strip():
                from supervisor.evolution_lifecycle import write_pending_restart_marker

                try:
                    write_pending_restart_marker(
                        ctx.DRIVE_ROOT,
                        expected_sha=str(evt.get("expected_sha") or "").strip(),
                        expected_branch=str(evt.get("expected_branch") or "").strip(),
                        reason=str(evt.get("reason") or ""),
                        evolution_claim=evt.get("evolution_claim") or None,
                    )
                except OSError:
                    with queue._queue_lock:
                        if (_AGENT_RESTART.get("request_id") == request_id
                                and _AGENT_RESTART.get("status") == "awaiting"):
                            _AGENT_RESTART.update(status="refused", refusal="restart_record_write_failed")
                            queue.publish_queue_snapshot(reason="agent_restart_refused")
                    return
        _accept_agent_restart(ctx)
        return
    if request_id:
        with queue._queue_lock:
            if (evt.get("phase") != "ready" or _AGENT_RESTART.get("request_id") != request_id or not agent_restart_pending()
                    or evt.get("task_id") != _AGENT_RESTART.get("task_id")
                    or evt.get("task_attempt") != _AGENT_RESTART.get("task_attempt")):
                return  # a failed/refused requester never revives its own or another intent
            if _requester_failed(ctx):
                release_agent_restart(request_id, "requester_failed")
                return
            _AGENT_RESTART["ready_event"] = dict(evt)
            if _AGENT_RESTART.get("status") == "awaiting":
                return
            if _AGENT_RESTART.get("status") == "ready":
                return  # repeated delivery never restarts the drain clock
            if "evolution_transaction" not in evt:
                _AGENT_RESTART["status"] = "ready"
    elif agent_restart_pending():
        # Evolution's supervisor-owned completion keeps its own receipt check;
        # it may finish only the intention of that exact requester.
        if str(evt.get("task_id") or "") != _AGENT_RESTART.get("task_id"):
            return
        return _handle_restart_in_supervisor(server, {**evt, "phase": "ready",
            "request_id": _AGENT_RESTART["request_id"], "task_attempt": _AGENT_RESTART["task_attempt"]}, ctx)
    else:
        # Supervisor-owned evolution/legacy completion already crossed finalization.
        with queue._queue_lock:
            _AGENT_RESTART.clear()
            _AGENT_RESTART.update(request_id=server.uuid.uuid4().hex, status="ready",
                                  reason=evt.get("reason"), started=_started_restart_work())
    if "evolution_transaction" in evt:
        from supervisor.evolution_lifecycle import request_evolution_restart

        tx = evt["evolution_transaction"]
        outcome = (request_evolution_restart(ctx.DRIVE_ROOT, tx, log=server.log, request=evt)
                   if tx.get("cycle_outcome") == "waiting_for_restart" and tx.get("restart_required")
                   and not tx.get("restart_verified") else "evolution_restart_not_required")
        if outcome not in {"requested", "unconfirmed"}:
            release_agent_restart(request_id, outcome)
        return  # preparation/delivery stays executable until this host consumes the exact ready event
    st = ctx.load_state()
    if st.get("owner_chat_id"):
        notice, said = restart_notice(ctx.REPO_DIR, ctx.DRIVE_ROOT, "restart_requested", "Restart requested by agent: {reason}",
                                     reason=evt.get("reason"))
        ctx.send_with_budget(int(st["owner_chat_id"]), notice, role="system", system_type="restart_notice",
                             progress_meta=said)
    from ouroboros.config import get_restart_drain_max_sec

    max_wait = get_restart_drain_max_sec()
    live = server._live_running_task_ids(ctx) if max_wait > 0 else []
    if live:
        # Defer: re-checked each tick by _check_pending_restart_drain so the
        # loop keeps draining events (heartbeats advance, RUNNING shrinks).
        server._pending_restart.clear()
        server._pending_restart.update({
            "request_id": _AGENT_RESTART.get("request_id"),
            "reason": str(evt.get("reason") or "agent_restart_request"),
            "deadline": server.time.time() + min(max_wait, 1800),
            "evolution_restart": bool(evt.get("evolution_restart")),
        })
        if st.get("owner_chat_id"):
            # The owner reads how many tasks it waits for; their ids belong to the log.
            log.info("Restart drain waits for %s", ", ".join(sorted(live)))
            body, said = host_notice.phrase("restart_drain", f"Restart drain: waiting up to {{max_wait}}s for {{n}} running task{'' if len(live) == 1 else 's'} to finish.",
                                           max_wait=max_wait, n=len(live))
            ctx.send_with_budget(int(st["owner_chat_id"]), f"⏳ {body}", role="system", system_type="restart_notice",
                                 progress_meta=said)
        return
    server._perform_supervisor_restart(
        ctx, restart_reason=str(evt.get("reason") or "agent_restart_request"),
        evolution_restart=bool(evt.get("evolution_restart")),
    )


def _check_pending_restart_drain(server, ctx: Any) -> bool:
    """Loop-tick hook: complete a deferred restart once tasks drain or the
    deadline passes (proceeds fail-closed). Returns True while STILL draining, so
    the loop can skip starting new work that the restart would immediately chop."""
    if agent_restart_pending():
        if terminal_retry := _AGENT_RESTART.get("evolution_terminal"):
            terminal_retry()
            if not agent_restart_pending():
                return False
        if _requester_failed(ctx):
            release_agent_restart(_AGENT_RESTART["request_id"], "requester_failed")
            if server._pending_restart.get("request_id") == _AGENT_RESTART["request_id"]:
                server._pending_restart.clear()
            return False
        if _AGENT_RESTART.get("status") == "awaiting":
            _accept_agent_restart(ctx)
        if _AGENT_RESTART.get("status") == "accepted" and _AGENT_RESTART.get("ready_event"):
            _handle_restart_in_supervisor(server, _AGENT_RESTART["ready_event"], ctx)
            return True
    if not server._pending_restart:
        return False
    live = server._live_running_task_ids(ctx)
    if live and server.time.time() < float(server._pending_restart.get("deadline") or 0.0):
        return True  # keep draining — events still flow each tick
    pending = dict(server._pending_restart)
    server._pending_restart.clear()
    server._perform_supervisor_restart(
        ctx, restart_reason=str(pending.get("reason") or "agent_restart_request"),
        evolution_restart=bool(pending.get("evolution_restart")),
    )
    # Still "quiescing" this tick: _perform_supervisor_restart sets up the exit (or fail-closed pauses) and returns to
    # the loop — the process exits on the next `while not _restart_requested` check. Returning True keeps the caller
    # from starting new enqueue/assign work on this final pre-exit tick.
    return True


def _perform_supervisor_restart(server,
    ctx: Any, *, restart_reason: str = "agent_restart_request",
    evolution_restart: bool = False,
) -> None:
    """Graceful shutdown + exit(42) (the post-drain tail; never sleeps)."""
    from supervisor.evolution_lifecycle import check_evolution_authority, note_package_restart

    st = ctx.load_state()
    claim = {}
    if evolution_restart and not packaged_body():
        marker = server.read_json_dict(server.pathlib.Path(ctx.DRIVE_ROOT) / "state/pending_restart_verify.json") or {}
        if marker.get("reason") == restart_reason:
            claim = marker.get("evolution_claim")
    claim = claim if isinstance(claim, dict) else {}
    if evolution_restart and not claim:
        release_agent_restart(str(_AGENT_RESTART.get("request_id") or ""), "evolution_receipt_missing")
        if st.get("owner_chat_id"):
            body, said = host_notice.phrase("restart_receipt_missing", "Restart cancelled: the exact evolution restart receipt is missing.")
            ctx.send_with_budget(int(st["owner_chat_id"]), f"🧬 {body}", role="system", system_type="restart_notice",
                                 progress_meta=said)
        return
    if claim:
        authority = check_evolution_authority(
            str(claim.get("campaign_id") or ""),
            str(claim.get("transaction_id") or ""),
            str(claim.get("task_id") or ""),
            commit_sha=str(claim.get("commit_sha") or ""),
        )
        if not authority.get("ok"):
            release_agent_restart(str(_AGENT_RESTART.get("request_id") or ""), "evolution_authority_changed")
            if st.get("owner_chat_id"):
                body, said = host_notice.phrase("restart_authority_changed", "Restart cancelled: evolution authority changed ({reason}).",
                                                reason=authority.get('reason') or 'unknown')
                ctx.send_with_budget(int(st["owner_chat_id"]), f"🧬 {body}", role="system", system_type="restart_notice",
                                     progress_meta=said)
            return
        expected_sha = str(claim.get("commit_sha") or "")
        try:
            # An observation, not a lock; an incomplete scan cannot prove cleanliness.
            env = git_scan_env()
            head_proc, status_proc = (server.subprocess.run(
                ["git", *args], cwd=str(ctx.REPO_DIR), check=False, capture_output=True, env=env,
            ) for args in (("rev-parse", "HEAD"), git_status_args()))
            head = (head_proc.stdout.decode("utf-8", "backslashreplace").strip()
                    if head_proc.returncode == 0 else "")
            out, _, warning = git_scan_output(status_proc.stdout, status_proc.stderr)
            clean = status_proc.returncode == 0 and not (out.strip() or warning)
        except Exception:
            head = ""
            clean = False
        # A candidate commit is claimed BEFORE its switch: the serving checkout is then at the adoption's base.
        serving_sha = server.body_adoption.authorized_base(ctx.DRIVE_ROOT, expected_sha, restart_reason) or expected_sha
        if not expected_sha or head != serving_sha or not clean:
            release_agent_restart(str(_AGENT_RESTART.get("request_id") or ""), "evolution_checkout_changed")
            if st.get("owner_chat_id"):
                body, said = host_notice.phrase("restart_checkout_changed", "Restart cancelled: the live checkout no longer matches the exact reviewed evolution commit.")
                ctx.send_with_budget(int(st["owner_chat_id"]), f"🧬 {body}", role="system", system_type="restart_notice",
                                     progress_meta=said)
            return
    restart = server.body_adoption.bind_restart(ctx.safe_restart, ctx.DRIVE_ROOT, restart_reason)
    with capture_history_handoff() as handoff:
        ok, msg = server._safe_restart_serialized(restart, reason="agent_restart_request",
                                                  unsynced_policy="rescue_and_block")
    if not ok:
        handoff.resume_inline()
        release_agent_restart(str(_AGENT_RESTART.get("request_id") or ""), "restart_refused")
        if evolution_restart:  # the campaign waits for its own restart; another work's says nothing of it
            try:
                from supervisor.evolution_lifecycle import disable_evolution_projection, pause_evolution_campaign

                disable_evolution_projection()
                pause_evolution_campaign("restart_refused", msg)
            except Exception:
                server.log.debug("Failed to pause evolution after its blocked restart", exc_info=True)
        if st.get("owner_chat_id"):
            body, said = host_notice.phrase("restart_skipped", "Restart skipped: {message}", message=msg)
            ctx.send_with_budget(int(st["owner_chat_id"]), f"⚠️ {body}", role="system", system_type="restart_notice",
                                 progress_meta=said)
        return
    try:
        _finish_supervisor_restart(server, ctx)
    except BaseException:
        from supervisor.queue import reopen_queue_returns

        reopen_queue_returns("planned_restart")  # no exit follows: this generation keeps admitting
        handoff.resume_inline()
        raise
    note_package_restart(ctx.DRIVE_ROOT, restart_reason)
    server._request_restart_exit()


def _finish_supervisor_restart(server, ctx):
    from supervisor.update_quiz_turn import planned_update_quiz_return
    from supervisor.worker_health import observe_stopping_calls, record_update_restart
    apply_return, quiz_reader = planned_update_quiz_return()
    cleanup_status, cleanup_reason = server._begin_task_teardown(restart_requested=True)
    server._planned_delegate_restart_transaction_id = ""
    planned_handoffs: set[str] = set()
    restart_transaction_id = apply_return or server.uuid.uuid4().hex
    named = ""  # the transaction this door named its returns into; a failed naming adds no late names either
    try:
        from ouroboros.delegate_recovery import prepare_planned_restart_handoffs
        from ouroboros.owner_wait import prepare_owner_wait_handoffs
        from supervisor.queue import name_queue_returns
        from supervisor.restart_retention import prepare_restart_returns
        from supervisor.workers import direct_chat_turns

        owner_waits = prepare_owner_wait_handoffs(ctx.DRIVE_ROOT, ctx.RUNNING, restart_transaction_id)
        planned_handoffs = prepare_planned_restart_handoffs(ctx.DRIVE_ROOT, ctx.RUNNING,
            restart_transaction_id=restart_transaction_id, additional_task_ids=owner_waits, reserve_only=True)
        cut = name_queue_returns(ctx.PENDING, "planned_restart", update_return_id=apply_return)
        prepare_restart_returns(ctx.DRIVE_ROOT, ctx.RUNNING, cut, transaction_id=restart_transaction_id, quiz_reader=quiz_reader,
                                direct=direct_chat_turns(), owner_wait_ids=owner_waits, delegate_ids=planned_handoffs)
        server._planned_delegate_restart_transaction_id = named = restart_transaction_id
    except Exception:
        planned_handoffs = set()  # a reservation does not stand without its published door
        server.log.debug("Planned self-restart delegate handoff preparation failed", exc_info=True)
    with observe_stopping_calls(ctx.DRIVE_ROOT, getattr(ctx, "RUNNING", None)) as interrupted:
        ctx.kill_workers(
            force=True, terminal_status=cleanup_status, result_reason=cleanup_reason, stop_source="server_shutdown",
            preserve_running_task_ids=planned_handoffs, retain_saved_work=True,
            **{"preserve_pending": True, **server._managed_update_pending_kwargs()})
    from supervisor.restart_retention import name_late_returns
    name_late_returns(ctx.DRIVE_ROOT, named)  # a helper started after naming returns with them (#3192)
    try:  # a field update: a stale snapshot never erases a control written meanwhile (#1307)
        ctx.update_state(lambda live: live.__setitem__("session_id", server.uuid.uuid4().hex))
    except Exception:
        server.log.warning("Restart session id not rotated: runtime state unavailable", exc_info=True)
    from supervisor.queue import publish_queue_snapshot

    if publish_queue_snapshot(reason="pre_restart_exit") is False:
        raise OSError("The final rollback-readable queue snapshot could not be saved")
    interrupted("app_restart")
    record_update_restart(planned_return=apply_return)
