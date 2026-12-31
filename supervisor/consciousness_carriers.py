"""Tells the clock of background consciousness how a wake ended and lists the work the mind started on its own.

Own-clock custody and the wider autonomous census across turn carriers."""

import os

from ouroboros.consciousness_authority import is_own_clock_wake, is_own_work, work_kind


def queued_wakes(*, held_only: bool = False) -> list[str]:
    """Own-clock wakes the pool carries; ``held_only``: those in PENDING (paused, held, not yet dispatched)."""
    from supervisor import queue as q

    with q._queue_lock:
        tasks = [*q.PENDING, *([] if held_only else (meta.get("task") or {} for meta in q.RUNNING.values()))]
        return list(dict.fromkeys(str(task["id"]) for task in tasks if task.get("id")
                                 and is_own_clock_wake(task.get("metadata"))))


def is_autonomous_work(metadata) -> bool:
    """Work consciousness itself started, its tree included: the only work its switch stops.

    Unmarked work is checked at the consciousness Safety level, but it is not
    autonomous: Off must never stop system, owner or historical work.
    """
    return is_own_work(metadata)


def autonomous_tasks() -> list[str]:
    """All live autonomous pool members, including children and retained returns."""
    from supervisor import queue as q

    with q._queue_lock:
        tasks = [*q.PENDING, *(meta.get("task") or {} for meta in q.RUNNING.values())]
        return list(dict.fromkeys(str(task["id"]) for task in tasks if task.get("id")
                                 and is_autonomous_work(task.get("metadata"))))


def live_task_rows(task_ids) -> dict[str, dict]:
    """The pool's own rows of these live tasks, from memory: each one's ``title`` and ``metadata`` (what names them
    when the switch ends them); nothing is read from a store."""
    from supervisor import queue as q

    wanted = {str(task_id) for task_id in task_ids}
    with q._queue_lock:
        tasks = [*q.PENDING, *(meta.get("task") or {} for meta in q.RUNNING.values())]
        return {str(task["id"]): {"title": str(task.get("title") or task.get("suggested_name") or ""),
                                  "metadata": dict(task["metadata"]) if isinstance(task.get("metadata"), dict) else {}}
                for task in tasks if str(task.get("id") or "") in wanted}


def paused_tree_members(root_task_id: str, *, fence_id=None) -> list[tuple[str, str, str]]:
    """``(task_id, budget_drive_root, pause_id)`` of members parked at their graceful ceiling, from memory.

    An authority read supplies the current fence id; display may also describe legacy rows with no identity.
    """
    from ouroboros.budget_pause import RAIL_GRACEFUL_CEILING
    from supervisor import queue as q

    root = str(root_task_id or "")
    with q._queue_lock:
        return [(str(task["id"]), str(task.get("budget_drive_root") or ""), str((pause.get("checkpoint") or {}).get("pause_id") or ""))
                for task in q.PENDING if task.get("id") and str(task["id"]) != root
                and isinstance(pause := task.get("_budget_pause"), dict)
                and str(pause.get("root_task_id") or task.get("root_task_id") or "") == root
                and pause.get("rail") == RAIL_GRACEFUL_CEILING
                and (fence_id is None or fence_id and pause.get("fence_id") == fence_id)]


def _cited_quote(corpus, origin) -> str:
    """The span or label a run cited from my human (``cited``; older rows hold only the span as ``content``): their place
    words, or any word or press of theirs that a wake, a place's turn or own work cited for what it began (``origin``)."""
    woken = isinstance(origin, dict) and bool(origin.get("origin_wake_task_id"))
    return next((str(row.get("cited") or row.get("content") or "") for row in corpus or [] if isinstance(row, dict)
                 and row.get("basis") == "cited" and (woken or row.get("source") == "place_owner")), "")


def cited_owner_roots() -> list[tuple[str, str]]:
    """Live roots the switch does not stop because they run on my human's cited words: ``(task_id, quote)`` for every
    pending or running owner-kind task whose corpus holds such a cited row (``_cited_quote``)."""
    from supervisor import queue as q

    with q._queue_lock:
        tasks = [*q.PENDING, *(meta.get("task") or {} for meta in q.RUNNING.values())]
    found: dict[str, str] = {}
    for task in tasks:
        metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
        if not task.get("id") or work_kind(metadata) != "owner":
            continue
        quote = _cited_quote(metadata.get("owner_corpus"), metadata)
        if quote:
            found.setdefault(str(task["id"]), quote)
    return list(found.items())


def cited_owner_schedules(drive_root) -> list[tuple[str, str]]:
    """Enabled schedules and follow-ups the switch leaves firing because they run on my human's cited words:
    ``(schedule_id, quote)`` for every owner-kind record whose next occurrence carries such a row."""
    from ouroboros.consciousness_authority import schedule_owner_corpus
    from ouroboros.schedule_contract import words_came_with_text
    from supervisor.queue import list_scheduled_tasks
    from supervisor.schedule_view import finished

    found = []
    for record in list_scheduled_tasks(drive_root).get("tasks") or []:
        if not isinstance(record, dict) or not record.get("id") or record.get("enabled") is False or record.get("writer_kind") != "owner":
            continue
        if finished(record):
            continue
        quote = _cited_quote(schedule_owner_corpus(record), record.get("writer_origin")) if words_came_with_text(record) else ""
        if quote:
            found.append((str(record["id"]), quote))
    return found


def _local_clock():
    if os.environ.get("OUROBOROS_IN_WORKER") == "1":
        return None  # even a copied binding in a forked worker does not observe the live clock
    from supervisor.panic_choice import bound_clock

    return bound_clock()


def observed_stop_here(drive_root) -> bool | None:
    """The bound clock's local veto; None if this process cannot observe the clock."""
    clock = _local_clock()
    return clock.stopped_here(drive_root) if clock is not None else None


def observed_allowance(drive_root) -> dict | None:
    """The allowance window the bound clock shows a polled page now (``polled_allowance``); None as above."""
    clock = _local_clock()
    return clock.polled_allowance(drive_root) if clock is not None else None


def _stopped_here(drive_root) -> bool:
    return observed_stop_here(drive_root) is True


def own_time_observation(drive_root, *, projection=None) -> tuple[str, bool]:
    """(Passive clock state, confirmed saved On without a Stop in a non-worker).

    The saved control lets the SSH holder reconcile before the supervisor binds its clock. It is not live On.
    """
    from ouroboros.consciousness import panic_blocks_wake
    from supervisor.state import control_value, load_state_for

    try:
        if panic_blocks_wake(drive_root, strict=True):
            return "panic", False
        clock = _local_clock()
        if clock is not None and clock.stopped_here(drive_root):
            return "off", False
        snapshot = load_state_for(drive_root) if projection is None else projection
        known, value = control_value(snapshot, "bg_consciousness_enabled")
        if not known or not isinstance(value, bool):
            return "unknown", False
        if not value:
            return "off", False
        if os.environ.get("OUROBOROS_IN_WORKER") == "1":
            return "saved_on", False  # the worker cannot observe a Stop held only in the server
        return ("on" if clock is not None and clock.running_here(drive_root) else "unknown"), True
    except Exception:
        return "unknown", False  # a read failure is not a proven switch or a release from Panic


def observe_own_time(drive_root, *, projection=None) -> str:
    """Passive clock state for the schedule views and receipts; ``saved_on`` means only that the worker read On."""
    return own_time_observation(drive_root, projection=projection)[0]


def own_time_enabled(drive_root) -> bool:
    """Dispatch rechecks the installation's saved controls and any Stop local to this process."""
    from ouroboros.consciousness import panic_blocks_wake
    from supervisor.state import control_value, load_state_for

    if panic_blocks_wake(drive_root):
        return False
    known, value = control_value(load_state_for(drive_root), "bg_consciousness_enabled")
    return known and value is True and not _stopped_here(drive_root)


def autonomous_work_enabled(task: dict, drive_root) -> bool:
    """Recheck Off/Panic at selection and launch, including restored autonomous work."""
    return not is_autonomous_work(task.get("metadata") or {}) or own_time_enabled(drive_root)


def stop_pooled_wake(task_id: str) -> None:
    from ouroboros.cancel_intents import request_cancel, STOP_POLICY_FINALIZE
    from supervisor import queue as q
    from supervisor.owner_stop import kick_graceful_stop

    # The ordinary cancellation sweep owns the actual stop, including the
    # transition from inline park to a pooled attempt; a queued wake ends now.
    request_cancel(q.DRIVE_ROOT, task_id, reason="background_consciousness_stopped",
                   source="owner", requested_by="owner", scope="cascade",
                   requested_stop_policy=STOP_POLICY_FINALIZE)
    with q._queue_lock:
        queued = any(row.get("id") == task_id for row in q.PENDING)
    if queued:
        kick_graceful_stop(task_id)


def pooled_terminal_ok(result: dict):
    """A carried wake's recorded end as the clock reads it; None while nothing settled it (``interrupted``
    stays with its restore owner, a legacy in-process row that predates the carrier facts with the stack that
    ran it). Every lane carrier reports a wake's end only through this terminal, a worker and the disclosed
    degraded executor alike (one execution model): none calls the clock back.
    An early ``completed`` keeps its sticky lifecycle beside the fault's ``infra_failed`` axis."""
    from ouroboros.outcomes import EXECUTION_INFRA_FAILED, normalize_outcome_axes
    from ouroboros.task_carrier import carrier_executor, inline_execution
    from ouroboros.task_status import SETTLED_STATUSES

    status = result.get("status")
    if status not in SETTLED_STATUSES or (inline_execution(result) and not carrier_executor(result)):
        return None
    return status == "completed" and normalize_outcome_axes(result)["execution"]["status"] != EXECUTION_INFRA_FAILED


def finish_pooled_wake(ctx, task_id: str, result: dict, known: dict | None = None) -> None:
    """The detached attempt's end starts the ordinary next-wake interval. ``known``: the identity
    its RUNNING row or terminal event still carries when the durable result lost it."""
    known = known or {}
    clock = getattr(ctx, "consciousness", None)
    metadata = result.get("metadata") or known.get("metadata")
    ok = pooled_terminal_ok({**known, **result, "status": result.get("status")})
    if clock is not None and ok is not None and is_own_clock_wake(metadata):
        clock._wake_finished(task_id, ok, metadata=metadata, pooled=True)
