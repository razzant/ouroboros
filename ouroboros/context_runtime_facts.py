"""The runtime section's FACT builders: what the host can honestly say it knows.

Extracted whole from ``context.py`` at its module ceiling (v7 leaf) so the
facts the runtime section renders keep one home: the project room a task sits in,
the budget rails it runs under, how the run learns the time (its capture instant
labels the Recent/Drive snapshots), the body's own dated facts (``vitals_fact``, beside
``storage_fact``), and the configured delegation route with its honestly-labeled historical
observations.
Each returns a plain projection and reads no context state, so nothing here can
change what the section MEANS — only what it reports. ``context`` re-exports the
start-of-task builders, so historical imports and monkeypatch targets keep working
unchanged; ``round_clock_fact`` is the per-round time segment of the facts line
(``loop_messages``), read from the same clock owners.
"""

from __future__ import annotations

import json
import logging
import pathlib
from typing import Any, Dict, Optional, Tuple

from ouroboros.task_pacing import in_task_cost_ceiling_disclosure as _in_task_cost_ceiling
from ouroboros.config import runtime_setting
from ouroboros.utils import one_line

log = logging.getLogger(__name__)


def schedule_store_fact(env: Any) -> Dict[str, Any]:
    """Observed schedule controls for context; an unreadable table is not empty."""
    from supervisor.followup_policy import observed_store
    from supervisor.queue import ScheduleStoreUnreadable, load_schedule_store

    root = getattr(env, "drive_root", None) or pathlib.Path(env.drive_path("state/scheduled_tasks.json")).parent.parent
    try:
        return observed_store(root, load_schedule_store(root))
    except ScheduleStoreUnreadable as exc:
        return {"unavailable": str(exc), "pointer": "manage_schedules(action='list')"}


def task_schedule_fact(task: Dict[str, Any]) -> Dict[str, Any]:
    """The admitted occurrence's original clock, even after its row advances.

    Lateness is for the mind to judge. A missing legacy date stays unknown;
    the schedule's next firing point cannot supply this occurrence's due time.
    ``watch``: what a watch had observed when it started this work, as labelled data.
    """
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    occurrence = metadata.get("schedule_occurrence")
    if not isinstance(occurrence, dict):
        return {}
    fact = {key: occurrence.get(key) for key in ("schedule_id", "due_at", "claimed_at")}
    if "previous" in occurrence:
        fact["previous"] = occurrence["previous"]
    if isinstance(watch := occurrence.get("watch"), dict):
        fact["watch"] = {key: value for key, value in watch.items() if key != "seq"}
    return {"schedule_occurrence": fact}


def task_execution_clock_fact(task: Dict[str, Any], ctx: Any) -> Dict[str, Any]:
    """Current finite execution-ceiling estimate, not a calendar deadline.

    Quota/budget pauses can move the estimate after this context is assembled;
    an unknown start or unlimited ceiling yields null instead of a false date.
    """
    import datetime
    import math
    import time
    from ouroboros.config import explicit_execution_timeout_sec, resolve_task_execution_timeout_sec
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.model_wait import current_model_wait, execution_elapsed_seconds

    raw = getattr(ctx, "task_started_at", None) or task.get("started_at")
    try:
        start = float(raw)
    except (TypeError, ValueError):
        parsed = parse_deadline_ts(raw)
        start = parsed.timestamp() if parsed is not None else 0.0
    ceiling = resolve_task_execution_timeout_sec(task)  # the narrower of explicit budget and global ceiling
    started = datetime.datetime.fromtimestamp(start, datetime.timezone.utc).isoformat() if start > 0 and math.isfinite(start) else None
    projected = None
    if started and ceiling is not None:
        now = time.time()
        owner = current_model_wait()
        elapsed = (owner.executed_seconds() if owner is not None and owner.task_id == str(task.get("id") or "")
                   else execution_elapsed_seconds({**task, "started_at": start}, now))
        try:
            projected = datetime.datetime.fromtimestamp(now + max(0.0, ceiling - elapsed),
                                                        datetime.timezone.utc).isoformat()
        except (OverflowError, ValueError, OSError):
            pass  # a finite duration need not fit the platform's calendar range: stays not_set
    # The same absolute_ceiling rail either way; the basis names which bound it is (#939).
    bound = "task execution budget" if ceiling is not None and ceiling == explicit_execution_timeout_sec(task) else "global ceiling"
    return {"started_at": started, "absolute_ceiling_at": projected,
            "absolute_ceiling_at_basis": (f"current estimate of the {bound}; quota or budget pauses may move it"
                                          if projected else "not_set")}


def _start_epoch(raw: Any) -> Optional[float]:
    import math
    from ouroboros.deadline_utils import parse_deadline_ts

    try:
        start = float(raw)
    except (TypeError, ValueError):
        parsed = parse_deadline_ts(raw)
        start = parsed.timestamp() if parsed is not None else 0.0
    return start if start > 0 and math.isfinite(start) else None


def round_clock_fact(ctx: Any, now: Optional[float] = None, *,
                     carried: Optional[Dict[str, str]] = None,
                     delta_state: Optional[Dict[str, Any]] = None) -> str:
    """The facts line's time segment, read from the Time clock owners (#1786) per round.

    Calendar time since this task's clock origin and execution time (the carried
    offset, quota waits, budget pauses and warm sleep excluded) are named apart; the
    execution limit names its basis; the calendar deadline stays its own axis; the
    host's conditional finalization reserve exists only for an explicit deadline or
    execution budget (``loop_round_limits._maybe_deadline_local_finalize``). A
    missing start is unknown, never zero; every value is as of the one sample
    instant, with the live wait owner's clock when it owns this task and otherwise
    the same carriers ``model_wait.execution_window_remaining_for_context`` reads.
    A turn that answers a person counts from their message, not from its own start
    (``_person_clock``), and names its working time only beside a limit that spends it.
    An owner turn in this process ends the segment with its own wait so far
    (``_owner_wait_fact``); a wake, a pooled task or a resume has none.
    """
    import datetime
    import time
    from ouroboros.config import explicit_execution_timeout_sec, resolve_task_execution_timeout_sec
    from ouroboros.context_budget import delta_segment, with_gloss
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.model_wait import budget_paused_seconds, current_model_wait, execution_elapsed_seconds
    from ouroboros.task_pacing import effective_finalization_reserve_sec, finalization_reserve_fact

    def stamp(epoch: float) -> str:
        return datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    now = time.time() if now is None else float(now)
    meta = getattr(ctx, "task_metadata", None)
    meta = meta if isinstance(meta, dict) else {}
    limit = resolve_task_execution_timeout_sec(meta)
    parts, executed, left = [f"time sampled {stamp(now)}"], None, None
    owner = getattr(ctx, "model_wait_context", None) or current_model_wait()
    start = _start_epoch(getattr(ctx, "task_started_at", None) or meta.get("started_at"))
    if owner is not None and owner.task_id == str(getattr(ctx, "task_id", "") or ""):
        executed, left = owner.executed_seconds(), owner.execution_window_remaining()
    elif start is not None:
        paused = getattr(ctx, "_budget_paused_sec", None)
        if paused is None:
            paused = budget_paused_seconds(getattr(ctx, "budget_pause_resume", None) or {})
        executed = execution_elapsed_seconds({**meta, "started_at": start, "budget_paused_sec": paused}, now)
        left = None if limit is None else max(0.0, limit - executed)
    if asked := _person_clock(ctx, meta, now, carried, delta_state):
        parts.append(asked)
    elif start is None:
        if carried is not None and delta_state is not None:
            delta_segment(parts, carried, delta_state, "clock_start", "wall elapsed unknown (no recorded start)")
        else:
            parts.append("wall elapsed unknown (no recorded start)")
    else:
        start_iso = stamp(start)
        if carried is not None and delta_state is not None and carried.get("clock_start") == start_iso:
            parts.append(f"wall {max(0.0, now - start) / 60:.1f} min")
        else:
            parts.append(f"wall {max(0.0, now - start) / 60:.1f} min since start {start_iso}")
            if delta_state is not None:
                delta_state["clock_start"] = start_iso
    if asked and limit is None:
        pass  # nothing here spends my working time, and beside the person's clock it only misleads
    elif executed is None:
        if carried is not None and delta_state is not None:
            delta_segment(parts, carried, delta_state, "clock_exec_state", "execution elapsed unknown")
        else:
            parts.append("execution elapsed unknown")
    else:
        if delta_state is not None and carried is not None and carried.get("clock_exec_state"):
            delta_state["clock_exec_state"] = ""
        parts.append(with_gloss(carried, delta_state, "clock_exec",
                                f"execution {executed / 60:.1f} min", " (quota waits and pauses excluded)"))
    if limit is None:
        if carried is not None and delta_state is not None:
            delta_segment(parts, carried, delta_state, "exec_limit", "no execution limit")
        else:
            parts.append("no execution limit")
    elif left is None:
        seg = f"execution limit {limit / 60:.1f} min, remaining unknown"
        if carried is not None and delta_state is not None:
            delta_segment(parts, carried, delta_state, "exec_limit", seg)
        else:
            parts.append(seg)
    else:
        if delta_state is not None and carried is not None and carried.get("exec_limit"):
            delta_state["exec_limit"] = ""
        basis = "task execution budget" if limit == explicit_execution_timeout_sec(meta) else "global execution ceiling"
        parts.append(f"{basis} {limit / 60:.1f} min, {left / 60:.1f} min left")
    deadline = parse_deadline_ts(meta.get("deadline_at"))
    bounds = [left] if left is not None and explicit_execution_timeout_sec(meta) is not None else []
    if deadline is not None:
        bounds.append(deadline.timestamp() - now)
        parts.append(f"deadline {stamp(deadline.timestamp())}, {(deadline.timestamp() - now) / 60:.1f} min left")
    if bounds:
        grace = effective_finalization_reserve_sec(ctx)
        nearest = min(bounds)
        head, gloss = finalization_reserve_fact(
            nearest, grace, at_iso=stamp(now + nearest - grace) if nearest > grace else None)
        parts.append(with_gloss(carried, delta_state, "clock_finalize", head, gloss))
    parts.extend(filter(None, [_owner_wait_fact(ctx)]))
    return "; ".join(parts)


def _person_clock(ctx: Any, meta: Dict[str, Any], now: float, carried: Optional[Dict[str, str]],
                  delta_state: Optional[Dict[str, Any]]) -> str:
    """The clock of a place's turn a person opened: how long ago they wrote (as the connector recorded it, by the
    arrival's own rule: a time later than its receipt is none), how long the message was on its way to me and whether
    this turn tried to write there. The date and the way are said once. "" for a program's message or a mere change,
    for any other work and for a message whose time nobody recorded. A fact without a threshold or advice: what the
    wait asks of me is my judgment."""
    from ouroboros.dialogue_provenance import AUTHOR_LABEL_MAX, MACHINE_ORIGIN
    from ouroboros.place_guard import message_calls
    from ouroboros.place_intake import observed_change
    from ouroboros.presence_history import instant

    presence = meta.get("presence") if meta.get("presence_event_identity") else None
    if not isinstance(presence, dict):
        return ""
    event = presence.get("event") or {}
    message, actor = event.get("message") or {}, (meta.get("focus") or {}).get("actor") or event.get("actor") or {}
    if actor.get("is_bot") or actor.get("origin") == MACHINE_ORIGIN or observed_change(message):
        return ""
    wrote, reached = instant(message.get("sent_at")), instant(presence.get("recorded_at"))
    if wrote and reached and wrote > reached:
        wrote = None
    since = wrote or reached
    if since is None:
        return ""

    def minutes(at: Any) -> str:
        return f"{max(0.0, now - at.timestamp()) / 60:.1f} min ago"

    # Their name is their own words: one quoted line, bounded, without control characters or the row's ``|``.
    names = (one_line(actor.get(key)).replace("|", "/") for key in ("display_name", "username", "platform_actor_id"))
    who = json.dumps(next(filter(None, names), "a person")[:AUTHOR_LABEL_MAX], ensure_ascii=False)
    calls, mine = message_calls(ctx, str(event.get("conversation_key") or "")), ""
    if getattr(ctx, "_message_address_unknown", False):
        calls = None  # some words left without naming a conversation: whether and when they landed here is not known
    if last := instant(calls[-1].get("at")) if calls else None:
        mine = f"; this turn last tried to write here {minutes(last)}"  # a call, not proof of delivery
    elif calls == [] and int(getattr(ctx, "task_attempt", None) or 1) == 1 and not getattr(ctx, "_restored_send_unknown", False):
        mine = "; no message from this turn here is on record yet"  # unsaid where one may have left unseen
    at = since.strftime("%Y-%m-%dT%H:%M:%SZ")
    head = f"opened by {who}, " + (f"who wrote {minutes(since)}" if wrote else f"whose message reached me {minutes(since)}")
    if carried is not None and delta_state is not None and carried.get("clock_start") == at:
        return head + mine
    if delta_state is not None:
        delta_state["clock_start"] = at
    way = f"{max(0.0, (reached - wrote).total_seconds()) / 60:.1f}" if wrote and reached else "0.0"
    once = (f"{at}; when it was written is unknown" if not wrote else
            f"{at}; it reached me {way} min after that" if way != "0.0" else at)
    return f"{head} ({once}){mine}"


def _owner_wait_fact(ctx: Any) -> str:
    """This turn's own wait, from the process-local registry (``TurnExecution.receipt``): when my human's
    message was accepted and how much later this request comes, so far, with the slowest phase; once
    dispatch evidence arrives, what was observed and on which basis. A resumed attempt's wait
    starts at its own entry, the message's acceptance named beside it. Elapsed only, never a
    dispatch that has not happened; "" for a turn nobody awaits or a process that serves none."""
    from supervisor.active_activity import turn_execution

    execution = turn_execution(str(getattr(ctx, "task_id", "") or ""))  # inline (registry) or carried
    if execution is None or not execution.owner_turn:
        return ""
    receipt = execution.receipt()
    slowest = (f"; slowest phase so far {receipt['slowest_phase']} {receipt['slowest_phase_sec']:.1f} s"
               if receipt.get("slowest_phase") else "")
    basis = receipt["dispatch"]
    origin = (f"my human's message accepted at {receipt['accepted_at']}" if receipt.get("accepted_at") else
              f"my resumed turn ({receipt['resumed']}) began at {receipt['entered_at']}, its message accepted at "
              f"{receipt.get('origin_accepted_at') or 'an unknown time'}" if receipt.get("resumed") else
              f"my turn began at {receipt['entered_at']} (acceptance stamp unknown)")
    if basis == "response_only":
        return f"{origin}; first response confirmed, send time unknown{slowest}"
    wait = receipt.get("owner_wait_sec", receipt.get("handler_wait_sec"))
    if basis == "not_observed":
        return f"{origin}; this request {wait:.1f} s later{slowest}"
    endpoint = "engine dispatch start observed" if basis == "engine_dispatch_observed" else "call started, send unobserved"
    return f"{origin}; {endpoint} {wait:.1f} s later{slowest}"


def _context_clock_note(task: Dict[str, Any]) -> str:
    """How this run learns the time: Main gets a clock line per request (``send_clock``)."""
    from ouroboros.send_clock import main_clock_policy

    meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    if task.get("delegation_role") and "delegation_role" not in meta:
        meta = {**meta, "delegation_role": task.get("delegation_role")}
    if main_clock_policy(meta, task_type=str(task.get("type") or "")) is None:
        return ("context_captured_at is when this context was built; it does not advance "
                "during this run.")
    return ("context_captured_at is when this context was built, not the current time. "
            "Each request ends with a host clock line.")


def snapshot_labelled(section: str, captured_at: str) -> str:
    """Label a captured Recent/Drive section with its capture time, below its heading.

    These sections are rendered once per run and stay byte-stable in the cached
    prefix; the label says so instead of refreshing them every round.
    """
    heading, sep, body = str(section or "").partition("\n")
    if not heading.startswith(("## Recent ", "## Drive state")) or not captured_at:
        return section
    label = (f"_Snapshot captured at {captured_at} when this context was built; "
             "not refreshed during this run._")
    return heading + "\n" + label + ((sep + body) if body else "")


def _running_pulse(rows: list, snapshot: dict) -> Optional[dict]:
    """Count only the generation-matched pulse (``task_model_wait.published_waits``), not the task's history
    of model waits. No certificate or old publisher: unknown, not a measured zero. Never export a task id."""
    from ouroboros.queue_observation import queue_stamp

    waits = queue_stamp(snapshot).get("row_waits")
    if waits is None:
        return None
    marked = awaiting = 0
    states: Dict[str, int] = {}
    for row in rows:
        report = waits.get(str(row.get("id") or ""))
        if not report or not (report["model_request"] or report["awaits"]):
            continue
        marked += 1
        awaiting += bool(report["awaits"])
        if request := report["model_request"]:
            state = request.get("state")
            if state not in ("active_call", "new_attempt", "connection_wait", "consent_wait"):
                state = "unknown"
            states[state] = states.get(state, 0) + 1
    pulse = {"rows_with_markers": marked,
             "source": "state/queue.alive row_waits matching the snapshot generation at ts; replaced on refresh"}
    if marked:
        pulse.update(model_request=states, in_slot_task_wait=awaiting,
                     note="Counts can overlap. Ordinary calls only for helpers; a call need not have been sent.")
    return pulse


def _queued_at(row: dict):
    """As in queue_snapshot._saved_pending_task: the outer stamp wins, even null. Never echo unparsed text."""
    from datetime import datetime, timezone
    from ouroboros.presence_history import instant

    stamp = row.get("queued_at", row["task"].get("queued_at"))
    if type(stamp) in (float, int) and stamp > 0:
        try:
            return datetime.fromtimestamp(stamp, timezone.utc)
        except (ValueError, OverflowError, OSError):
            return None
    return instant(stamp)


def _queue_context_fact(task: Dict[str, Any]) -> Dict[str, Any]:
    """One dated canonical-queue view, frozen with the task's ContextCore."""
    from ouroboros.config import DATA_DIR, MAX_ACTIVE_SUBAGENTS_HARD_CAP, get_max_active_subagents_per_root, get_max_workers
    from ouroboros.task_status import _load_queue_snapshot, queue_snapshot_observation

    root = pathlib.Path(task.get("budget_drive_root") or DATA_DIR)
    snapshot = _load_queue_snapshot(root)
    fact = {**queue_snapshot_observation(snapshot), "source_root": str(root),
            "max_workers": get_max_workers(),  # the owner's cap on acting tasks as configured here; None: no number
            "max_active_subagents_per_root": get_max_active_subagents_per_root()}  # the owner's number; None: none
    if snapshot.get("_snapshot_missing") or snapshot.get("_snapshot_invalid"):
        return {**fact, "note": "Queue observation unavailable; current capacity is unknown."}
    from ouroboros.project_admission import project_hold_fact
    from ouroboros.queue_observation import pool_observation_status
    from ouroboros.task_carrier import execution_kind
    from ouroboros.work_stop import continuation_refusal, current_stop

    def owner_rows(key):  # a correspondent's Presence turn is its place's, never counted as the owner's
        rows = snapshot.get(key)
        if isinstance(rows, list):
            return [row for row in rows if isinstance(row, dict) and execution_kind(row.get("task")) != "presence"]
        return None

    running, pending_rows = owner_rows("running"), owner_rows("pending")
    fact["running_count"] = len(running) if running is not None else None
    fact["pending_count"] = len(pending_rows) if pending_rows is not None else None
    if running:
        fact["running_pulse"] = _running_pulse(running, snapshot) if fact["freshness"] != "unknown" else None
    intent = snapshot.get("restart_intent")
    if isinstance(intent, dict) and intent.get("status") in {"awaiting", "accepted", "ready"}:
        # The host's restart request at this snapshot (``awaiting`` until its ACK; ``server_restart.agent_restart_snapshot``);
        # the reason is the requester's own words. Until its task finishes nothing restarts; ``ready`` is the bounded drain.
        fact["pending_restart"] = {
            "requested_by_task": intent.get("task_id"), "phase": "draining" if intent["status"] == "ready" else "requested",
            **({"requester_reason": intent["reason"]} if intent.get("reason") else {})}
    budget_fences = {str(fence.get("root_task_id") or ""): fence
                     for fence in snapshot.get("budget_root_fences") or ()
                     if isinstance(fence, dict)}
    # Compose the existing hold owners: current_stop, project admission, and continuation refusal.
    # A budget-pause marker without a known reason remains uncounted; no marker classifier lives here.
    observed_pending = pending_rows is not None
    stops = sleepers = helpers = lanes = other = dated = 0
    earliest = None
    for row in pending_rows or ():
        task_row = row.get("task")
        if not isinstance(task_row, dict):  # legacy projection without its task
            observed_pending = False
            break
        try:
            held = bool(current_stop(task_row, {"budget": budget_fences})
                        or project_hold_fact(task_row) or continuation_refusal(task_row))
            sleeping = (task_row.get("_budget_pause") or {}).get("reason") == "sleep"
        except Exception:
            observed_pending = False
            break
        stops += held
        sleepers += sleeping
        helpers += task_row.get("delegation_role") == "subagent"
        lanes += isinstance(wait := row.get("lane_wait"), dict) and wait.get("lane") == "folder"
        if not (held or sleeping):  # a sleeper can also be held; the remainder is not a forecast of dispatch
            other += 1
            if stamp := _queued_at(row):
                dated += 1
                if earliest is None or stamp < earliest:
                    earliest = stamp
    fact["pending_paused_or_held_count"] = stops if observed_pending else None
    fact["pending_paused_or_held_status"] = "observed" if observed_pending else "unknown"
    fact["pending_sleeping_count"] = sleepers if observed_pending else None
    if pending_rows and observed_pending:
        fact["pending_subagent_count"] = helpers
        fact["pending_reported_folder_wait_count"] = lanes
        fact["pending_without_reported_hold_or_sleep"] = {
            "rows": other, "known_queued_at": dated, "earliest_queued_at": earliest.isoformat() if earliest else None}
    observed = pool_observation_status(snapshot)
    fact["pool_observation_status"] = observed
    for key in ("max_workers", "worker_total", "busy_worker_count", "acting_worker_count", "parked_worker_count",
                "booting_count", "reaping_count", "retiring_count", "lane_carrier_total", "memory_admission"):
        # worker_total: project processes that exist (the pool grows on demand while memory admits); the
        # conversation lane's carriers are apart. A snapshot's max_workers is its writer's cap (null: none).
        fact["recorded_max_workers" if key == "max_workers" else key] = (
            snapshot.get(key) if observed == "observed" else None)
    if isinstance(fact["memory_admission"], dict):
        # Diagnostic macOS VM rates/compressor counts and the view job's measured size stay with operators in
        # queue_snapshot.json; the mind receives the admission fields (a copy: the loaded document is the reader cache's).
        fact["memory_admission"] = {name: value for name, value in fact["memory_admission"].items()
                                    if name not in ("vm_measurement", "view_job_bytes")}
    assignable = snapshot.get("assignable_idle_workers")
    if observed != "observed":
        fact["free_worker_slots"] = None
        fact["free_worker_slots_basis"] = "unknown_pool_observation"
    elif assignable is not None:
        fact["free_worker_slots"] = max(0, int(assignable))
        fact["free_worker_slots_basis"] = "recorded_assignable_idle_workers"
    elif "assignable_idle_workers" not in snapshot and fact["running_count"] is not None and fact["max_workers"]:
        # Only a snapshot from before the pool was published: a recorded null is unknown, never spare.
        fact["free_worker_slots"] = max(0, fact["max_workers"] - fact["running_count"]
                                          - int(fact["reaping_count"] or 0))
        fact["free_worker_slots_basis"] = "legacy_estimate_from_configured_limit"
    else:
        fact["free_worker_slots"] = None
        fact["free_worker_slots_basis"] = "unknown"
    fact["note"] = (
        "Snapshot at ts (unrefreshed during run; reserves no slots; stale/unknown proves no load). "
        "Owner caps (recorded_max_workers, max_active_subagents_per_root within "
        f"{MAX_ACTIVE_SUBAGENTS_HARD_CAP}; null=memory-bounded) count acting tasks only, not parked waiters "
        "or cold sleepers; pending_count includes held/sleeping rows; free_worker_slots is idle existing workers; "
        "memory_admission is supervisor's last machine reading."
    )
    return fact


def _project_room_fact(canonical_root: Any, repo_dir: Any, task: Dict[str, Any], ctx: Any) -> Optional[Dict[str, Any]]:
    """Report the tool context's room lens, or resolve it for a view without one."""
    pid = str(getattr(ctx, "project_id", "") or task.get("project_id") or "").strip()
    if not pid or str(task.get("workspace_root") or "").strip():
        return None
    from ouroboros.project_admission import admitted_folder
    from ouroboros.workspace_admission import room_chat_lens_dir, room_lens_applies

    def resolve(basis=None):
        return room_chat_lens_dir(canonical_root, pid, basis=basis, system_repo_dir=repo_dir)

    applies = room_lens_applies(task)
    basis = task.get("_project_admission") if applies else None
    if applies and ctx is not None:
        meta = getattr(ctx, "task_metadata", None) or {}
        folder, note = meta.get("_project_room_dir", ""), meta.get("_project_room_note", "")
    else:
        folder, note = resolve(basis)
    active, refused = applies and bool(folder), applies and bool(note) and not folder
    if not (folder or note) and admitted_folder(basis, pid) == "":
        folder, note = resolve()  # the current room folder is only for new promoted tasks
    if not (folder or note):
        return None
    fact = {"project_id": pid}
    if folder:
        fact["working_dir"] = folder
    if note:
        fact["working_dir_warning"] = note
        fact["rule"] = (
            ("This turn has no default folder. " if refused else "")
            + "Restore the configured folder or choose a usable one before relying on the room default. "
            "Use an allowed explicit root or cwd; pass workspace='none' for a folder-less task."
        )
    elif folder:
        fact["rule"] = (
            "This room's active_workspace is working_dir for file reads, writes and edits, the default shell cwd, "
            "VCS and selected delegation. The tools retain their own requirements and explicit task constraints. "
            "Ouroboros governance remains at system_repo; select that root explicitly to work on the body. "
            "Direct work and promotion are both available."
            if active else
            "This project has a working folder. Tasks promoted from this room run with it as their active "
            "workspace by default; pass workspace='none' to promote a folder-less task."
        )
    return fact


def _limit_month() -> str:
    """The month whose money the limit counts and the day it starts over, in its own zone: ``2026-12 until 2027-01-01
    +03:00``; ``""`` without a monthly limit."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from ouroboros.budget_period import month_bounds
    from ouroboros.settings_setup_contract import budget_month, monthly_budget

    if not ((month := budget_month()) and (monthly := monthly_budget())):
        return ""
    turns = datetime.fromtimestamp(month_bounds(month, monthly.zone)[1], ZoneInfo(monthly.zone)).isoformat()
    return f"{month} until {turns[:10]} {turns[19:]}"


def _runtime_budget_info(env: Any, task: Dict[str, Any], ctx: Any = None) -> Dict[str, Any]:
    """Start-of-task budget block: global projection + the STATIC per-task tree cap,
    written once at task start so the cached prefix stays byte-stable (DEVELOPMENT
    cache_friendliness item 24); live wallet and tree spend ride the per-round facts
    line (``loop_messages.context_facts_line``)."""
    try:
        from ouroboros.usage_accounting import usage_projection
        from ouroboros.settings_setup_contract import resolve_total_budget_usd

        total_usd, month = resolve_total_budget_usd(), _limit_month()
        budget_root = pathlib.Path(task.get("budget_drive_root") or env.drive_root)
        projection = usage_projection(budget_root, global_limit_usd=total_usd)
        # Known spend (confirmed + estimated) is what the limit decides on; open
        # holds ride beside it, never added in (#1487).
        spent_usd = float(projection.get("settled_usd") or 0.0)
        budget_info = {
            "status": "available" if total_usd is not None else "no_global_limit", "total_usd": total_usd,
            "spent_usd": spent_usd,
            # What the two sums above count; the cost ceiling's rule below defines known spend either way.
            **({"month": month} if month else {"spent_basis": "known_settled_incl_estimates"}),
            "remaining_usd": None if total_usd is None else max(0.0, total_usd - spent_usd),
            "reserved_usd": float(projection.get("reserved_usd") or 0.0),
            "unresolved_upper_bound_usd": float(projection.get("unresolved_upper_bound_usd") or 0.0),
            "unknown_unmetered": int(projection.get("unknown_unmetered") or 0),
        }
    except Exception:
        log.error("Budget authority unavailable for runtime context", exc_info=True)
        budget_info = {"status": "unavailable"}
    try:
        root_cap = float(runtime_setting("OUROBOROS_PER_TASK_COST_USD", "0") or 0)
    except (TypeError, ValueError):
        root_cap = 0.0
    money = _addressed_work_money(env, task, root_cap)
    effective_cap = None
    if isinstance(money, dict):
        cap_value = money.get("root_limit_usd")
        effective_cap = float(cap_value) if cap_value is not None else None
    if effective_cap is not None and effective_cap > 0:
        budget_info["per_task_tree_cap_usd"] = effective_cap
        budget_info["per_task_tree_cap_basis"] = "task_money_snapshot"
        # Spend and cap co-observed from ONE snapshot (P1): the allowance is GROUP-based —
        # sibling roots' known spend rides in it — so the group's known spend and this
        # tree's remaining room are rendered beside it, and the ROOT's own limit is
        # labelled when it binds this tree's own spend separately.
        group_spent = money.get("settled_usd")
        if group_spent is not None:
            budget_info["per_task_tree_group_spent_usd"] = float(group_spent)
        room = money.get("remaining_known_usd")
        if room is not None:
            budget_info["per_task_tree_room_usd"] = float(room)
        root_axis = money.get("root_axis") if isinstance(money.get("root_axis"), dict) else {}
        root_limit = root_axis.get("limit_usd")
        if root_limit is not None:
            budget_info["per_task_root_limit_usd"] = float(root_limit)
        budget_info["per_task_tree_cap_rule"] = (
            "Effective hard cap for THIS task's WHOLE tree (own calls + subagents): measures the "
            "whole billing GROUP's KNOWN spend (confirmed + estimated; open holds/late charges "
            "excluded; root limit binds when tighter; amendable via set_task_cost_cap). "
            "At a binding cap, continuable work pauses with its work saved; other actors end "
            "budget_exhausted with no paid recap; [CONTEXT_FACTS] reports live spend."
        )
    elif root_cap > 0:
        budget_info["per_task_tree_cap_default_usd"] = root_cap
        budget_info["per_task_tree_cap_rule"] = (
            f"OUROBOROS_PER_TASK_COST_USD (${root_cap:.2f}) is the DEFAULT cap for new works, not "
            "this task's measured limit (could not be read right now). The ledger still enforces the "
            "actual cap (continuable work pauses with its work saved; others end budget_exhausted "
            "with no paid recap); [CONTEXT_FACTS] reports live spend."
        )
    if ctx is not None:
        budget_info["in_task_cost_ceiling"] = _in_task_cost_ceiling(ctx, budget_info.get("remaining_usd"))
    return budget_info


def _addressed_work_money(env: Any, task: Dict[str, Any], default_cap: float) -> Optional[Dict[str, Any]]:
    """The addressed work's ONE money snapshot; the default setting is the root limit's
    fallback input, never shown as the work's measured limit (P1)."""
    root_id = str(task.get("root_task_id") or task.get("id") or "")
    if not root_id:
        return None
    try:
        from ouroboros.usage_admission import task_money_snapshot

        budget_root = pathlib.Path(task.get("budget_drive_root") or env.drive_root)
        return task_money_snapshot(budget_root, task, root_id,
                                   root_limit=(default_cap if default_cap > 0 else None))
    except Exception:
        log.debug("Addressed work money snapshot unavailable for runtime context", exc_info=True)
        return None


def disk_view(path: Any, *, observed_at: Optional[str] = None) -> Dict[str, Any]:
    """Free and total space of the disk holding ``path``, read now through the Storage page's own reader
    (``storage._volume``): exact bytes, the same decimal GB that page prints (``storage_format.js``), and when
    it was read. Empty when the volume cannot be read: unknown stays absent, never a zero."""
    from ouroboros import storage

    volume = storage._volume(path)
    free, total = volume.get("free_bytes"), volume.get("total_bytes")
    if free is None or total is None:
        return {}
    return {"free_bytes": free, "free_gb": round(free / 1e9, 1), "volume_total_bytes": total,
            "volume_total_gb": round(total / 1e9, 1), "disk_read_at": observed_at or volume.get("observed_at")}


def storage_fact(data_root: Any, *, observed_at: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """What the mind knows about its disk, as one compact fact, every turn: free and total space of the
    data folder's disk, read fresh with or without a count, in bytes and the Storage page's decimal GB with
    when it was read (``disk_view``) and the preceding dated reading (``previous_free``); what every retirer holds and why
    (``holds``: by remover, each class with its count, one example and since when, from the job rows the
    five retirer passes and the copy-retirement pass's engine record keep; never an engine call while a
    turn is prepared) and what the last pass of each released; the last finished storage count when there
    is one (when it was counted, what Ouroboros owns and how many items it could not read, the growth since
    the count before, flagged when either count had unreadable items, and the task containers' write amplification
    it measured); and one ``removers`` line only
    while a remover's last outcome is not clean (``storage_removers.not_ok``). None only when free space
    cannot be read, nothing holds, nothing was counted and every remover is clean (never a fake zero). No
    threshold, tier or warning stands in for judgment here: the mind reads the numbers and acts through
    ``free_storage`` or the owner's Storage page."""
    from ouroboros import storage, storage_removers

    fact: Dict[str, Any] = disk_view(data_root, observed_at=observed_at)
    removers = ""
    try:
        found = storage_removers.place_removers(data_root, engine=False)
        removers = "; ".join(storage_removers.not_ok(found))
        holds = storage_removers.holds_by_remover(found)
        if holds:
            fact["holds"] = holds
    except Exception:  # the readers already answer unknown; anything else is said, never a broken section
        log.debug("storage removers unreadable for the runtime fact", exc_info=True)
        removers = "the removers' facts could not be read"
    try:
        saved = storage.count.saved(data_root)
        count = storage.with_growth(saved["latest"], saved["previous"]) if saved else None
    except Exception:  # an unreadable or malformed file is no fact, never a broken Runtime section
        log.debug("storage count unreadable for the runtime fact", exc_info=True)
        count = None
    if count is not None:
        fact.update({
            "counted_at": count["finished_at"],
            "bytes": count["bytes"],
            "unreadable": count["unreadable"],  # items the count could not read: the headline excludes them
            "basis": count.get("basis"),
            "previous_at": count.get("growth_since"),
            "growth_bytes": count.get("growth_bytes"),
        })
        volume = count.get("volume")
        if (isinstance(volume, dict) and type(volume.get("free_bytes")) is int and isinstance(volume.get("observed_at"), str)
                and volume["observed_at"] and volume.get("total_bytes") == fact.get("volume_total_bytes")):
            fact["previous_free"] = {"free_bytes": volume["free_bytes"], "observed_at": volume["observed_at"]}
        if count.get("growth_flag"):
            fact["growth_flag"] = count["growth_flag"]  # either count had unreadable items: the growth is qualified
        if write_amp := storage.write_amplification(count):
            fact["write_amplification"] = write_amp  # the stock the count measured, not a running total of writes
    if removers:
        fact["removers"] = removers
    return fact or None


# The body's own facts: bounds here are transport and memory limits, never judgments. Each item is one
# short line of text (the Runtime section is indented JSON), kept small for small context windows: clocks
# are UTC HH:MM of observed_at's day (MM-DD HH:MM on another day), and no phrase carries a verdict.
_SUPERVISOR_TAIL_BYTES = 256_000  # the supervisor journal's bounded tail the body facts read
_OWNER_TURNS_SHOWN = 2  # receipts rendered per context; the ring keeps 100 and the journal every one
_STALL_ENDS = {"direct_turn_stall": "direct_turn_stall_end", "host_duty_stall": "host_duty_stall_end",
               "supervisor_loop_stall": "supervisor_loop_stall_end"}
_STALL_WORDS = {"direct_turn_stall": "turn", "host_duty_stall": "duty", "supervisor_loop_stall": "loop"}
_STALLS_KEY = "stalls, no end in window"
_ROUTES_SHOWN = 4  # failing routes rendered in the line; the row keeps every route
_CAUSE_CHARS = 80  # of a top cause's message in the line; the row keeps the engine's whole first line
_STORE_FILES = ("state/current.sqlite", "state/dialog.sqlite", "state/usage.sqlite")
_JOURNAL_MODES: Dict[str, str] = {}  # per process: each store file's header, read once
# The minimal working call: the kind requires op='jsonl', and these rows are the installation's journal,
# which a forked drive does not keep (plane='canonical' reads it from any focus).
VITALS_READER = "query_data(kind='supervisor_log', op='jsonl', plane='canonical')"
VITALS_NOTE = f"No verdict here, the weighing is mine; clocks UTC; rows: {VITALS_READER}"
WAL_GATE = ("WAL needs a SQLite with the WAL-reset fix (3.51.3+, or 3.50.7+ / 3.44.6+ within those series),"
            " enforced kernel locks and a local filesystem; an Update keeps this interpreter")


def _clock(stamp: Any, today: Any) -> str:
    """HH:MM of a UTC stamp, with its day (MM-DD) only when that is not observed_at's day."""
    text = str(stamp or "")
    if len(text) < 16:
        return text
    return text[11:16] if text[:10] == str(today or "")[:10] else f"{text[5:10]} {text[11:16]}"


def _sec(value: Any) -> str:
    return f"{value:.1f} s" if type(value) in (int, float) and 0 <= value < float("inf") else "unknown"


def _site(site: Any) -> str:
    text = str(site or "")
    return text.split(".", 1)[1] if text.startswith(("ouroboros.", "supervisor.")) else text


def _stall_key(row: Dict[str, Any]) -> tuple:
    return (str(row.get("execution_id") or ""), str(row.get("duty") or ""), str(row.get("phase") or ""))


def _supervisor_tail(root: pathlib.Path) -> Dict[str, Any]:
    """One pass over the journal's bounded tail: the newest boot and ``supervisor_load`` rows, the newest
    ``direct_turn`` receipts (a pooled worker has no ring), stall onsets whose end is not in the window
    (an onset's ``_end`` row with the same identity closes it; a closed episode's ``top_frames`` is kept
    by execution for the receipts). The tail is memoized on the file's identity
    (``jsonl_tail.cached_tail_objects``): the body fact and the load fact share one read per context build. An
    unreadable or absent journal is no fact: empty, never an error. The newest route-health row is not
    read here: its own file keeps it past this tail (``claudexor_exit_facts.latest_route_health``)."""
    from ouroboros.jsonl_tail import cached_tail_objects

    found: Dict[str, Any] = {"open": {}, "ended": {}, "turns": []}
    try:
        rows = cached_tail_objects(root / "logs" / "supervisor.jsonl", _SUPERVISOR_TAIL_BYTES)
    except Exception:
        log.debug("supervisor journal tail unreadable for the body fact", exc_info=True)
        return found
    for row in rows:
        kind = str(row.get("type") or "")
        if kind in ("launcher_start", "restart", "boot"):
            found["boot"] = row
        elif kind == "supervisor_load":
            found["load"] = row
        elif kind == "direct_turn":
            found["turns"] = [*found["turns"], row][-_OWNER_TURNS_SHOWN:]
        elif kind == "conversation_inline_executor":  # a turn that ran on a thread of the server (2A)
            found["inline"] = [*found.get("inline", []), row][-_OWNER_TURNS_SHOWN:]
        elif kind in _STALL_ENDS:
            found["open"][(kind, _stall_key(row))] = row
        elif kind in _STALL_ENDS.values():
            onset = kind[: -len("_end")]
            found["open"].pop((onset, _stall_key(row)), None)
            if onset == "direct_turn_stall" and row.get("execution_id"):
                found["ended"][str(row["execution_id"])] = row
    return found


def _owner_turn(row: Dict[str, Any], ended: Dict[str, Any], today: Any) -> str:
    """One receipt in one line: when, the chat, how long my human waited to my first request (the handler's own wait
    when the acceptance stamp was unknown; a resumed attempt's from its own entry), the slowest phase, the dispatch
    basis when it was not a seen send, the turn's transactions per store (r/w) and chronicle opens, the stall episode's
    top frame when its end row is still in the tail, and any journal write gap."""
    from ouroboros.update_generation_facts import receipt_owner_wait
    wait, entry = receipt_owner_wait(row), _sec(row.get("handler_wait_sec"))
    waited = (f"waited {_sec(wait)}" if wait is not None
              else f"resumed ({row['resumed']}) {entry} from its own entry, its message accepted "
                   f"{_clock(row.get('origin_accepted_at'), today) if row.get('origin_accepted_at') else 'at an unknown time'}"
              if row.get("resumed")
              else f"waited {entry} from entry (acceptance stamp unknown)")
    basis = row.get("dispatch")
    waited = "response confirmed, send time unknown" if basis == "response_only" else waited
    text = f"{_clock(row.get('ts'), today)} chat {row.get('chat_id')} {waited}"
    if row.get("slowest_phase"):
        text += f", slowest {row['slowest_phase']} {_sec(row.get('slowest_phase_sec'))}"
    if basis not in (None, "observed_send", "response_only"):
        text += f", {basis}"
    meter = row.get("meter") if isinstance(row.get("meter"), dict) else {}
    stores: Dict[str, str] = {}
    for key, value in meter.items():
        if key.endswith("_sec") or key.endswith(".sec"):
            continue
        kind, _dot, side = key.partition(".")
        stores[kind] = stores.get(kind, "") + (f" {value} locked" if side == "locked" else f" {value}{side[:1]}")
    if stores:
        text += "; txns " + " · ".join(f"{kind}{counts}" for kind, counts in stores.items())
    frames = (ended.get(str(row.get("execution_id") or "")) or {}).get("top_frames")
    if isinstance(frames, list) and frames and isinstance(frames[0], dict) and frames[0].get("frame"):
        text += f"; top {str(frames[0]['frame']).rsplit('/', 1)[-1]}"
    if row.get("journal") in {"unconfirmed", "not_written"}:
        text += "; journal write unconfirmed" if row["journal"] == "unconfirmed" else "; journal row not written"
    return text


def _stall(kind: str, row: Dict[str, Any], today: Any) -> str:
    where = " ".join(str(row[key]) for key in ("phase", "duty") if row.get(key))
    ident = str(row.get("task_id") or row.get("execution_id") or "")
    return " ".join(part for part in (_STALL_WORDS.get(kind, kind), ident, where, "since", _clock(row.get("ts"), today)) if part)


def _event_waits(row: Dict[str, Any], today: Any) -> str:
    """Observed waits to dequeue in the row's window and backlog at its stamp."""
    stamp = _clock(row.get("ts"), today)
    when = f"{stamp} UTC" if stamp else "unknown time"
    window = _sec(row.get("window_sec"))
    active = row.get("telemetry_active")
    in_flight = ""
    if isinstance(active, dict):
        tail = active.get("unserved")
        waiting = tail if type(tail) is int and tail >= 0 else "unknown"
        in_flight = (f"; telemetry batch: {active.get('kind') or 'unknown'} running for "
                     f"{_sec(active.get('elapsed_sec'))}, {waiting} more taken and waiting")
    lanes = row.get("lanes")
    if not isinstance(lanes, dict) or not lanes:
        return (f"{when}: max observed queue wait {_sec(row.get('max_event_lag_sec'))} ({window} window, all lanes); "
                f"per-lane waits and backlog unknown{in_flight}")
    parts = []
    # Older rows counted all progress in control. Don't invent a third measurement for them.
    for name in ("control", "progress", "telemetry"):
        if name == "progress" and name not in lanes:
            continue
        lane = lanes.get(name)
        lane = lane if isinstance(lane, dict) else {}
        depth = lane.get("depth")
        queued = depth if type(depth) is int and depth >= 0 else "unknown"
        oldest = f", oldest {_sec(lane.get('oldest_age_sec'))}" if queued != 0 else ""
        parts.append(f"{name} wait {_sec(lane.get('max_lag_sec'))}, queued {queued}{oldest}")
    return f"{when}: max observed queue waits ({window} window) and backlog at sample: " + "; ".join(parts) + in_flight


def _machine_sample(machine: Any) -> str:
    """Only numbers from the same journal sample. Neither a CPU quota nor a heartbeat."""
    if not isinstance(machine, dict):
        return ''

    def measured(value):
        return type(value) in (float, int) and 0 <= value < float('inf')

    load, cpus = machine.get('load_avg'), machine.get('cpus')
    averages = ('/'.join(map(str, load)) if isinstance(load, list) and len(load) == 3 and all(map(measured, load))
                else 'unknown')
    rate, elapsed = machine.get('server_cpu_percent'), machine.get('server_cpu_interval_sec')
    cpu = (f'{rate:.3g}% over {_sec(elapsed)} (100% = one core)' if measured(rate) and measured(elapsed) and elapsed > 0
           else 'unknown')
    count = cpus if type(cpus) is int and cpus > 0 else 'unknown'
    return f'; server CPU {cpu}; reported logical CPUs {count}, load avg 1/5/15m {averages}'


def _busy_minute(row: Dict[str, Any], today: Any) -> str:
    """Event waits and backlog, with hold counts and summed seconds by store/side, the longest hold's site and Q holds."""
    text = _event_waits(row, today) + _machine_sample(row.get('machine'))
    locks = row.get("store_locks")
    if isinstance(locks, dict) and locks and "error" not in locks:
        longest, parts = (0.0, "", ""), []
        for kind, sides in locks.items():
            if not isinstance(sides, dict):
                continue
            parts.append(f"{kind} " + " ".join(f"{side[:1]}{bucket.get('count')}/{float(bucket.get('total_sec') or 0.0):.1f} s"
                                               for side, bucket in sides.items() if isinstance(bucket, dict)))
            for bucket in sides.values():
                if isinstance(bucket, dict) and float(bucket.get("max_sec") or 0.0) >= longest[0] and bucket.get("max_site"):
                    longest = (float(bucket.get("max_sec") or 0.0), kind, _site(bucket["max_site"]))
        if parts:
            text += "; holds " + ", ".join(part + (f" ({longest[2]})" if part.startswith(longest[1] + " ") else "") for part in parts)
    queue = row.get("queue_lock")
    if isinstance(queue, dict) and queue.get("count"):
        text += f"; queue {queue.get('count')}/{float(queue.get('hold_total_sec') or 0.0):.1f} s"
    return text


def _carriers(row: Dict[str, Any], today: Any) -> str:
    """The conversation lane's carriers in the newest ``supervisor_load`` row (owner decision 4A: no number
    bounds them, the vitals show them): how many, how many idle, each one's last own RSS ("?" before its
    first turn's beat), the peak named as such. "" for a row without the section."""
    lane = row.get("conversation_lane")
    if not isinstance(lane, dict) or type(lane.get("carriers")) is not int:
        return ""
    text = f"{_clock(row.get('ts'), today)}: carriers {lane['carriers']}, idle {lane.get('idle')}"
    sizes = lane.get("rss_mib") if isinstance(lane.get("rss_mib"), list) else []
    if any(size is not None for size in sizes):
        text += "; rss " + " · ".join("?" if size is None else str(size) for size in sizes) + " MiB"
        text += " (peak)" if "peak" in (lane.get("rss_measure") or ()) else ""
    return text


def _route_health(row: Dict[str, Any], today: Any) -> str:
    """The newest ``claudexor_route_health`` row in one line: the engine's window and the routes it saw
    (a harness with its access profile), the routes with failed runs, most failed first, each as
    failed/runs with its top failure group, and the scan's own incompleteness. A window the engine
    counted without a run says so, with its scan's completeness. Counts only: no share, no threshold,
    no verdict. "" for a row without its routes (then no key, never "none failed" or "no engine runs")."""
    raw = row.get("routes")
    routes = [route for route in (raw if isinstance(raw, list) else [])
              if isinstance(route, dict) and type(route.get("runs")) is int and type(route.get("failed")) is int]
    if not isinstance(raw, list) or len(routes) != len(raw):
        return ""
    text = f"{_clock(row.get('generated_at') or row.get('ts'), today)}: {row.get('window_days')}-day window"
    if not routes:
        return text + ", no engine runs" + (", scan complete" if row.get("complete") is True else _scan_note(row))
    text += f", {len(routes)} routes, {sum(route['runs'] for route in routes)} engine runs"
    failing = sorted((route for route in routes if route["failed"] > 0),
                     key=lambda route: (-route["failed"], str(route.get("harness")), str(route.get("access"))))
    if not failing:
        return text + ", none failed" + _scan_note(row)
    parts = []
    for route in failing[:_ROUTES_SHOWN]:
        part = f"{route.get('harness')} {route.get('access')} {route['failed']}/{route['runs']}"
        top = next(iter(route.get("top_failures") or []), None)
        if isinstance(top, dict) and top.get("count") is not None:
            cause = str(top.get("message") or top.get("code") or "")[:_CAUSE_CHARS]
            part += f" ({top.get('category')}{': ' + cause if cause else ''} ×{top['count']})"
        parts.append(part)
    text += "; failed: " + ", ".join(parts)
    if len(failing) > _ROUTES_SHOWN:
        text += f", +{len(failing) - _ROUTES_SHOWN} more routes with failed runs"
    return text + _scan_note(row)


def _scan_note(row: Dict[str, Any]) -> str:
    return f"; scan incomplete ({row.get('incomplete_reason') or 'reason unknown'})" if row.get("complete") is False else ""


def _route_health_line(root: pathlib.Path, today: Any) -> str:
    """The newest route-health row from its own file (``claudexor_exit_facts.latest_route_health``, which
    its writer owns), rendered; "" without a row or for one this line cannot read, so a damaged file
    drops only its own key."""
    from ouroboros.claudexor_exit_facts import latest_route_health

    try:
        row = latest_route_health(root)
        return _route_health(row, today) if isinstance(row, dict) else ""
    except Exception:
        log.debug("route health fact unreadable for the body fact", exc_info=True)
        return ""


def _engine_pin_line() -> str:
    """Where this computer's engine stands after this version's pin went back below the release recorded as having
    served its data (``claudexor_served_runtime.engine_standing`` in ``engine_pin_policy.standing_lines``' words), from
    this installation's engine files alone: no engine call, no subprocess; "" otherwise or unreadable."""
    try:
        from ouroboros.claudexor_served_runtime import engine_standing
        from ouroboros.engine_pin_policy import standing_lines

        return " ".join(standing_lines(engine_standing()))
    except Exception:
        log.debug("engine pin fact unreadable for the body fact", exc_info=True)
        return ""


def _runtime_facts(root: pathlib.Path) -> Tuple[str, str]:
    """CPython and SQLite as this process runs them with each present store's journal as its header
    says (read once per process: a boot or a handoff is the only writer of that choice), and the WAL
    gate while a store runs a rollback journal ("" otherwise)."""
    import platform
    import sqlite3

    from ouroboros import store

    journal: Dict[str, str] = {}
    for rel in _STORE_FILES:
        path = root / rel
        key = str(path)
        try:
            if key not in _JOURNAL_MODES:
                if not path.is_file():
                    continue
                _JOURNAL_MODES[key] = "wal" if store.wal_file(path) else "rollback"
            journal[path.stem] = _JOURNAL_MODES[key]
        except Exception:
            log.debug("journal mode unreadable: %s", path, exc_info=True)
    runtime = f"python {platform.python_version()}, sqlite {sqlite3.sqlite_version}"
    if journal:
        runtime += ", journal " + ", ".join(f"{name}={mode}" for name, mode in journal.items())
    return runtime, WAL_GATE if "rollback" in journal.values() else ""


def _last_update(root: pathlib.Path) -> str:
    """The retained managed update in one line: outcome and target; for one that did not land its reason, what
    blocked it and the restart it still asks of this very server; the first model call's waits before
    and after (from acceptance where measured, and the handler's), RSS before and after (named peak when a
    side only knew its high-water mark), the duty overruns the newest side counted; "" without a retained attempt."""
    from ouroboros.gateway.update_progress import STATE_KEY, _generation
    from ouroboros.update_generation_facts import first_call_words, projection
    from ouroboros.utils import read_json_dict

    state = read_json_dict(root / "state" / "state.json") or {}
    facts = projection(state=state)
    if not isinstance(facts, dict):
        return ""
    sides = [(name, facts[name]) for name in ("before", "after") if isinstance(facts.get(name), dict)]
    text = f"{facts.get('outcome')} {str(facts.get('target_sha') or '')[:12]}"
    if facts.get("outcome") != "applied":
        record = state[STATE_KEY]
        blockers = record.get("blockers") or []  # the first five, as the panel's own notice shows them
        why = [" ".join(str(item).split()) for item in (record.get("reason") or record.get("error"), *blockers[:5]) if item]
        if len(blockers) > 5:
            why.append(f"{len(blockers) - 5} more")
        if record.get("restart_required") and record.get("generation") == _generation():
            why.append("needs a restart")
        if why:
            text += f" ({'; '.join(why)})"
    if not sides:
        return text
    text += ": first model call " + " → ".join(
        f"{name} {first_call_words(sample.get('direct_message_first_dispatch'))}" for name, sample in sides)
    if any(sample.get("rss_bytes") is not None for _n, sample in sides):
        text += "; rss " + " → ".join(f"{int(sample['rss_bytes']) // 1048576}" if sample.get("rss_bytes") is not None else "?"
                                      for _n, sample in sides) + " MiB"
        if any(sample.get("rss_measure") == "peak" for _n, sample in sides):
            text += " (peak)"
    overruns = next((sample["duty_overruns"] for _n, sample in reversed(sides) if sample.get("duty_overruns")), None)
    if overruns:
        text += "; duty overruns " + ", ".join(f"{name} {count}" for name, count in overruns.items())
    return text + "; record state/state.json managed_update_attempt"


def vitals_fact(data_root: Any, *, observed_at: str, captured_at: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The body's own dated facts beside ``storage``, one line each: the last owner turns from this serving
    process's receipt ring, or in a pooled worker from the journal's tail (wait, slowest phase, dispatch
    basis when unobserved, own transactions; the top frame of a stall episode whose end row is still in
    the tail), and stall onsets whose end was not observed in the bounded journal tail (never «current»).
    The last busy minute gives observed queue waits within its window and the backlog at its sample stamp,
    then lock hold counts and summed seconds per store and side, the longest hold's site, and queue-lock holds
    (never a percentage). The engine-and-pool row gives counts and durations and names an unobserved source;
    no daemon read. Its conversation lane gives the carrier count, idle count and each carrier's own last RSS.
    The engine's per-route failure shares come from the newest ``claudexor_route_health`` row in its own file,
    replaced by the custody sweep only on change: failed/runs and the top cause per route, most failed first,
    or a window without runs; no row, no key. ``_engine_pin_line`` shows where the engine stands below the
    release that served its data; otherwise no key. The runtime gives CPython, SQLite, journal per store and
    the WAL gate while a store runs a rollback journal. The retained update gives before/after; the boot row
    and a note naming the journal reader complete the observations.
    ``observed_at`` is the fact's own instant (the clocks' day). Print it only when it differs from
    ``captured_at``, the Runtime JSON's ``context_captured_at`` beside it (a stale snapshot), so the same
    instant is not printed twice. Every absent source omits its key except ``engine_pool`` and
    ``vendor_programs``, which name unobserved sources. Never raises."""
    import os

    root = pathlib.Path(data_root)
    fact: Dict[str, Any] = {} if observed_at == captured_at else {"observed_at": observed_at}
    try:
        tail = _supervisor_tail(root)
        if os.environ.get("OUROBOROS_IN_WORKER") == "1":  # no ring in a pooled worker: the journal's receipts
            turns, none = tail["turns"], "none in the journal's tail"
        else:
            from supervisor.active_activity import direct_turns

            turns, none = direct_turns(limit=_OWNER_TURNS_SHOWN), "none since this process started"
        if turns:
            fact["owner_turns"] = [_owner_turn(row, tail["ended"], observed_at) for row in turns]
        else:
            fact["owner_turns_note"] = none
        stalls = [_stall(kind, row, observed_at) for (kind, _key), row in tail["open"].items()]
        if stalls:
            fact[_STALLS_KEY] = stalls
        if isinstance(tail.get("load"), dict):
            fact["busy_minute"] = _busy_minute(tail["load"], observed_at)
            if carriers := _carriers(tail["load"], observed_at):
                fact["conversation_carriers"] = carriers
        try:
            from ouroboros.engine_facts import engine_pool_line
            fact["engine_pool"] = engine_pool_line(root)
        except Exception:
            log.debug("engine pool fact unavailable", exc_info=True)
            fact["engine_pool"] = "engine: not observed"
        from ouroboros.harness_program_facts import vendor_programs_line
        fact["vendor_programs"] = vendor_programs_line(root)
        if tail.get("inline"):
            # Owner decision 2A: the turns the body ran on a thread of the server instead of a carrier, newest
            # last — the degraded executor's reason (a refused spawn, a marker window) or a live call.
            fact["inline_executors"] = [
                f"{_clock(row.get('ts'), observed_at)} {row.get('executor')} turn {row.get('task_id')}"
                + (f" ({row.get('reason')})" if row.get("reason") else "") for row in tail["inline"]]
        routes = _route_health_line(root, observed_at)
        if routes:
            fact["route_health"] = routes
        engine = _engine_pin_line()
        if engine:
            fact["engine_pin"] = engine
        fact["runtime"], gate = _runtime_facts(root)
        if gate:
            fact["wal_gate"] = gate
        update = _last_update(root)
        if update:
            fact["last_update"] = update
        boot = tail.get("boot")
        if isinstance(boot, dict):
            fact["boot"] = (f"{_clock(boot.get('ts'), observed_at)} {boot.get('branch') or boot.get('git_branch')}@"
                            f"{str(boot.get('sha') or boot.get('git_sha') or '')[:12]}")
        fact["note"] = VITALS_NOTE
    except Exception:  # a fact about the body never breaks the Runtime section
        log.debug("vitals fact unavailable", exc_info=True)
        return None
    return fact


def body_facts(data_root: Any, *, observed_at: str) -> Dict[str, Any]:
    """The Runtime section's ``storage``, ``vitals`` and ``kept_services`` keys, each present only with its fact: one
    call site, ``context.build_runtime_section``. ``kept_services`` is what custody says runs now, never a task's
    ``services_kept`` history (``launch_custody.kept_services_fact``)."""
    from ouroboros.launch_custody import kept_services_fact

    facts = {"storage": storage_fact(data_root, observed_at=observed_at),
             "vitals": vitals_fact(data_root, observed_at=observed_at, captured_at=observed_at),
             "kept_services": kept_services_fact(data_root)}
    return {key: value for key, value in facts.items() if value is not None}


def vitals_line(fact: Optional[Dict[str, Any]]) -> str:
    """The same facts in one line (a deep self-review's inline rendering); "" for none."""
    if not isinstance(fact, dict):
        return ""
    parts = [f"body as of {fact['observed_at']}" if fact.get("observed_at") else "body"]
    for key in ("owner_turns", "owner_turns_note", _STALLS_KEY, "busy_minute", "engine_pool", "vendor_programs", "conversation_carriers",
                "inline_executors", "route_health", "engine_pin", "runtime", "wal_gate", "last_update", "boot"):
        value = fact.get(key)
        if isinstance(value, list) and value:
            parts.append(f"{key.replace('_', ' ')} " + " | ".join(str(item) for item in value))
        elif isinstance(value, str) and value:
            parts.append(f"{key.replace('_', ' ')} {value}")
    return "; ".join(parts)


def _delegation_capability_fact() -> Optional[Dict[str, Any]]:
    """Historical identities and readers; execution bodies are chosen reads."""
    try:
        from ouroboros.reviewer_slot_config import reviewer_slot_last_executions, LAST_EXECUTION_FILENAME
        from ouroboros.subagent_history import first_call_facts, recorded_handle, LAST_DELEGATION_FILENAME
        from ouroboros.subagents import subagent_last_delegation

        slots = reviewer_slot_last_executions()
        last = subagent_last_delegation() or {}
        if not slots and not last:
            return None
        records = last.get("latest_by_subagent")
        records = list(records.values()) if isinstance(records, dict) and records else ([last] if last else [])
        prices = first_call_facts()
        return {"note": "Historical observations, not live health; read the records for details.",
                "reviewer_slots_last": [{"slot": str(slot), "outcome": row.get("status", "unknown"),
                    "observed": row.get("ts")} for slot, row in sorted(slots.items()) if isinstance(row, dict)],
                "subagents_last_executions": [{"selected_subagent_id": recorded_handle(row),
                    "outcome": row.get("outcome", "unknown"), "observed": row.get("observed_at") or row.get("ts"),
                    **prices.get(str(row.get("selected_subagent_id") or ""), {}),
                    **{key: row[key] for key in ("task_id", "run_id", "attempt_id") if row.get(key)}}
                    for row in records if isinstance(row, dict)],
                "readers": [{"tool": "read_file", "arguments": {"root": "runtime_data", "path": "state/" + name}}
                            for name in (LAST_EXECUTION_FILENAME, LAST_DELEGATION_FILENAME)]}
    except Exception:
        log.debug("Failed to build delegation capability fact", exc_info=True)
        return None
