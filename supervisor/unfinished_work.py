"""When to ask this computer not to fall asleep (``ouroboros/stay_awake.py``): one look every 20 s at what is left.

While something acts the request stands on any power supply. What is left but comes by itself (a named hour, a limit's
reset, a model out of reach, a queued work about to start) holds it only on mains power (owner, 22.12.2026). What waits
for a person holds nothing. The app's list of works says the same of each work (``gateway/work_status.py``), but it runs
the whole census of the stores; this look reads the live rows it starts from, in memory, and the saved switch of
consciousness. Leaves alone count: a work asleep on its helpers holds nothing itself, its helper, its delegated session,
its review seat do.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

ACTS, COMES = "acts", "comes"
QUIET_LOOKS = 5  # 100 s: past the minute a wait's mark outlives its redial (``loop_transport``), whose answer may be coming
_quiet_looks = 0


def look(root: Any, serving: Callable[[], bool] = lambda: True) -> None:
    """One pass of the ``stay_awake`` duty. ``QUIET_LOOKS`` in a row let go: what just ended still delivers its answer or
    wakes who waited for it. A session nobody could observe now neither renews nor ends the request. ``serving``: a
    Panic, a Quit or a restart accepted during the look asks for nothing more."""
    global _quiet_looks
    from ouroboros import stay_awake

    if not stay_awake.supported():
        return
    left = unfinished(root)
    if left == COMES and stay_awake.on_mains() is not True:
        left = ""
    if left:
        _quiet_looks = 0
        if serving():
            stay_awake.hold()
    elif left is not None:
        _quiet_looks += 1
        if _quiet_looks >= QUIET_LOOKS:
            stay_awake.let_go()


def unfinished(root: Any) -> Optional[str]:
    """``ACTS``, ``COMES`` (all that is left comes by itself), "" (nothing is left, or a person must move it) or None
    (nothing is seen acting, but a held session does not answer its observer)."""
    from ouroboros import live_conversation, presence_runner
    from ouroboros.delegate_collection import body_runtime
    from ouroboros.delegate_feed import current_activity
    from ouroboros.work_stop import current_stop
    from supervisor import dispatch_choice, queue, workspace_preparation
    from supervisor.active_activity import get_direct_activity_registry
    from supervisor.consciousness_carriers import is_autonomous_work, own_time_enabled
    from supervisor.silence_attention import current_park

    turns = get_direct_activity_registry().actors()
    parked = [turn.parked_wait for turn in turns if turn.parked_wait is not None]
    threads = {turn.activity_id for turn in turns if turn.parked_wait is None} | {
        task_id for _root, task_id in presence_runner.snapshot_local_presence_tasks()}
    if live_conversation.calls_open() or workspace_preparation._LIVE:  # a helper's folder is being copied: no row acts yet
        return ACTS
    now, own = time.time(), own_time_enabled(root)  # what the mind began itself waits while consciousness is off
    with queue._queue_lock:
        fences = {"budget": queue.BUDGET_ROOT_FENCES}  # a Pause or a Stop: no hour starts what one holds
        rows = [left for meta in queue.RUNNING.values() if isinstance(meta, dict)
                and ((left := _running(meta, now)) == ACTS or not current_stop(meta.get("task"), fences))]
        if ACTS in rows or threads - queue.RUNNING.keys():  # a turn on a server thread is judged by its row, if it has one
            return ACTS
        queued = [task for task in queue.PENDING if not current_stop(task, fences)
                  and (own or not is_autonomous_work(task.get("metadata") or {}))]
        parked += [current_park({"task": task}) for task in queued]
        starts = dispatch_choice.startable(queued)  # an hour came and its worker still boots, or memory is short for it
    observer = body_runtime(root)
    sessions = [current_activity(root, fact["task_id"], fact["run_id"])
                for fact in (list(observer.observed.values()) if observer is not None else ())]
    if True in sessions:
        return ACTS
    if starts or COMES in rows or any(_ahead(park, now) for park in parked) or _named_hour(root, own, now):
        return COMES
    return None if None in sessions else ""


def _running(meta: dict, now: float) -> str:
    """What one RUNNING row leaves to do: its own work, else a review seat working beside or instead of its author."""
    from supervisor.pool_admission import waits_on_its_process
    from supervisor.silence_attention import current_park
    from supervisor.task_model_wait import connection_wait

    task = meta.get("task") or {}
    attempt = int(meta.get("attempt") or task.get("_attempt") or 1)
    waits = [row for row in (task.get("model_waits") or {}).values()
             if isinstance(row, dict) and row.get("state") == "waiting" and row.get("task_attempt") == attempt]
    unreached = connection_wait(meta, now)  # its own requests do not reach its model: it redials, or asks for a word
    if not unreached and not waits_on_its_process(meta, now) and all(row.get("review_operation") for row in waits):
        return ACTS
    seats = {(str(row.get("owner_id") or ""), str(row.get("slot_id") or ""))
             for row in (meta.get("active_operation_leases") or {}).values() if isinstance(row, dict)
             and row.get("kind") == "review" and float(row.get("until_ts") or 0) > now
             and row.get("task_attempt") in (None, attempt)}
    waiting = {(str(block.get("owner_id") or ""), str(block.get("slot_id") or ""))
               for row in waits if isinstance(block := row.get("review_operation"), dict)}
    park = current_park(meta)
    if seats - waiting or (park.get("sleep") or {}).get("services"):  # a service it awaits is its own process here
        return ACTS
    return COMES if (unreached == "connection_wait" or _ahead(park, now)
                     or any(not row.get("requires_owner_action") for row in waits)) else ""


def _ahead(park: dict, now: float) -> bool:
    """A parked work's own hour stands (a sleep's wake time, a question it asked to go on without), or passed so lately
    that its wake may still be on its way. A sleep that let the computer fall asleep until then counts as no hour."""
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.stay_awake import TERM_SEC

    sleep = park.get("sleep") or {}
    at = parse_deadline_ts(park.get("wait_deadline_at") or sleep.get("wake_at"))
    return at is not None and sleep.get("keep_awake") is not False and at.timestamp() > now - TERM_SEC


def _named_hour(root: Any, own: bool, now: float) -> bool:
    """A schedule's next hour, or the wake consciousness named itself (never its ordinary rhythm)."""
    from ouroboros.consciousness_clock import WAKE_TARGET_STATE_KEY, target_ts
    from supervisor.schedule_time import named_hour
    from supervisor.state import load_state

    wake = load_state().get(WAKE_TARGET_STATE_KEY) if own else None
    kept = isinstance(wake, dict) and wake.get("keep_awake") is not False
    return any(at is not None and at > now for at in (named_hour(root, own=own), target_ts(wake) if kept else None))
