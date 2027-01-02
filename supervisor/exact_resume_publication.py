"""Puts a granted return of paused work into the queue, or undoes it if it cannot be saved.

Install and undo exact Resume carriers, and project installed grants."""
from __future__ import annotations

import logging

from ouroboros.budget_pause import BUDGET_HOLD_KEY, STATE_PAUSED, STATE_PAUSING, STATE_RESUME_GRANTED, exact_pause_marker
from ouroboros.owner_pause import recovered_start_over_latch
from ouroboros.utils import utc_now_iso
from ouroboros.work_stop import (
    SELECTION_KEY, declare_stop, hold_fact, mark_provisional_warm_hold, provisional_warm_hold,
    reason_policy, retains_direct_wait, saved_warm_sleep, stop_record,
)

log = logging.getLogger(__name__)


def _same_wake_grant(pause, grant, handoff, attempt):
    # A money grant can already have lifted the tree's fence when the wake fails before its first mail drain.
    return (pause.get("reason") in ("sleep", "authority", "budget") and pause.get("task_attempt") == attempt
            and not grant.get("consumed_at") and grant.get("grant_id") and grant["grant_id"] == handoff.get("grant_id")
            and grant.get("generation") == handoff.get("grant_generation")
            and all(pause.get(key) == handoff.get(key) for key in ("pause_id", "pause_generation", "source_ref")))


def record_failed_wake_return(ctx):
    """Mark the failed read on its live grant. Only the supervisor can revoke it."""
    from ouroboros._usage_wait import retry_presend
    from ouroboros.budget_pause import budget_pause_row, set_budget_pause
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    def record():
        root = ctx.budget_drive_root or ctx.drive_root
        pause = budget_pause_row(root, ctx.task_id)
        grant = pause.get("grant") or {}
        if (pause.get("state") != STATE_RESUME_GRANTED or grant.get("revoked_at")
                or not _same_wake_grant(pause, grant, ctx.budget_pause_resume, ctx.task_attempt or 1)):
            return
        set_budget_pause(root, ctx.task_id, {**pause, "grant": {**grant, "return_refusal": "saved_work_unverified"}},
                         expected_request=pause, expected_state=STATE_RESUME_GRANTED, expected_grant_id=grant["grant_id"])

    try:
        retry_presend(record, check=False)  # reread after contention, under the same controls as the failed read
    except PhysicalDispatchInterrupted:
        raise
    except Exception:
        log.warning("Could not record the failed return of wake %s", ctx.task_id, exc_info=True)


def restore_failed_wake_return(task, handoff, row):
    """The worker can fail before RUNNING reaches disk. Recover its park even if revocation already landed."""
    grant = row.get("grant") or {}
    if (row.get("state") != STATE_PAUSED or not isinstance(grant, dict) or not grant.get("return_refusal")
            or not _same_wake_grant(row, grant, handoff, task.get("_attempt") or 1)):
        return False
    marker = exact_pause_marker(row, default_root=str(task.get("root_task_id") or task["id"]))
    if not marker.get("refusal"):
        return False
    task.update(_budget_pause=marker, _park_confirmation="restart_during_pausing",
                _park_confirmation_grant=grant["grant_id"])
    task.pop("_budget_pause_resume", None)
    return True


def apply_handoff(q, task, handoff, grant, prior_pause, lift, *, actor, observed_fence, park_rows=(), contract=None):
    """Under Q: install selection, lift its latch, and keep the synchronous publication undo.

    ``contract`` is the one its saved attempt's starts were bound by (``sleep_custody.recorded_authority``): the
    returned worker's next starts, and a later Resume, keep the same authority.

    The projection ticket leaves with its pause; undo restores both. Any outstanding Activity receipt belongs to
    the queue publication, independently of this task and its grant, and therefore rides the synchronous snapshot;
    so does the receipt of a park ``park_rows`` (read, recorded) confirm, or the notice of one it supersedes before
    its confirmation, whose ticket this grant retires."""
    from ouroboros.presence_carrier import lift_allowance
    from supervisor.events_budget import hold_root_resume_descendants
    from supervisor.park_confirmation import retire_park_ticket

    task_id = task["id"]
    root_id = str(task.get("root_task_id") or task_id)
    old_clock = task.get("budget_resumed_at")
    old_handoff = task.get("_budget_pause_resume")
    ticket = retire_park_ticket(task, *park_rows, grant_id=grant["grant_id"])  # first: it reads the park as it stood
    task.pop("_budget_pause", None)
    task["_budget_pause_resume"] = handoff
    task["budget_resumed_at"] = grant["granted_at"]
    lifted_from = lift_allowance(task, lift)
    authored = {"task_contract": task.get("task_contract")} if contract else {}
    if contract:
        task["task_contract"] = contract
    released_hold = task.pop(BUDGET_HOLD_KEY, None)
    if "released_hold" in grant:
        handoff["released_hold"] = grant["released_hold"]  # queue rollback if the store goes away before dispatch
    prior_selection = task.pop(SELECTION_KEY, None)
    owner_fence_id = grant.get("owner_pause_fence_id")
    fence = q.BUDGET_ROOT_FENCES.get(root_id)
    held, markers, rebound = [], {}, {}
    release = actor and isinstance(fence, dict) and (
        str(fence.get("fence_id") or "") == str(owner_fence_id or prior_pause.get("fence_id") or fence.get("fence_id"))
        or recovered_start_over_latch(observed_fence, fence))
    if release:
        q.BUDGET_ROOT_FENCES.pop(root_id)
        held, markers, rebound = hold_root_resume_descendants(q, root_id, fence, grant, actor_id=task_id)
    elif actor and owner_fence_id and fence is None:
        held, markers, rebound = hold_root_resume_descendants(
            q, root_id, {"fence_id": owner_fence_id, "cause": "owner_pause"}, grant, actor_id=task_id)

    def undo():  # only the synchronous barrier calls this, without ever releasing Q
        if old_handoff:
            task["_budget_pause_resume"] = old_handoff
        else:
            task.pop("_budget_pause_resume", None)
        task.update(lifted_from, **authored, **ticket, _budget_pause=prior_pause)
        if ticket.withdraw is not None:
            ticket.withdraw()  # the restored park is the writer's again: no supersession was published
        if old_clock is None:
            task.pop("budget_resumed_at", None)
        else:
            task["budget_resumed_at"] = old_clock
        if released_hold is not None:
            task[BUDGET_HOLD_KEY] = released_hold
        if prior_selection is not None:
            task[SELECTION_KEY] = prior_selection
        if release:
            q.BUDGET_ROOT_FENCES[root_id] = fence
        new_holds = set(held)
        for member in q.PENDING:
            member_id = str(member.get("id") or "")
            if member_id in new_holds:
                member.pop(BUDGET_HOLD_KEY, None)
                if member_id in markers:
                    member["_budget_pause"] = markers[member_id]
            elif member_id in rebound:
                member[BUDGET_HOLD_KEY] = rebound[member_id]

    return held, rebound, released_hold, undo


def restore_released_hold(task, handoff, grant, result_root, door=""):
    """A saved warm sleep needs Resume even if its conversion landed before the queue saved the hold.

    A grant can reach the store before its queue snapshot. Each keeps the stop that grant lifted. If we cannot
    read the grant, the handoff can restore its own stop but authorize nothing. A new Panic takes precedence,
    including when a failed update returns work in this process without a boot pass."""
    from supervisor.restart_retention import pause_ids

    if not saved_warm_sleep(task.get("_budget_pause") or {}):
        return
    pause_id = pause_ids(task)[0]
    # An older handoff beside an already parked checkpoint never supplies its rollback.
    provisional = grant is None and handoff.get("pause_id") in (None, "", pause_id)
    grant = handoff if provisional else grant or {}
    stop = None
    if (pause_id and grant.get("pause_id") == pause_id and grant.get("authority") == "explicit_resume"
            and not grant.get("consumed_at")):
        stop = grant.get("released_hold")
        if stop is None and handoff.get("pause_id") == pause_id and grant.get("grant_id") == handoff.get("grant_id"):
            stop = handoff.get("released_hold")  # an older grant saved it only in its own queue snapshot
    _restore_hold(task, stop, result_root, door, fallback=handoff if provisional else None)


def _restore_hold(task, stop, result_root, door="", *, fallback=None, verified_rollback=False):
    from ouroboros.store import acquisition_budget
    from supervisor import queue as q
    from supervisor.events_budget import HOLD_PANIC, project_hold_result
    from supervisor.restart_retention import HOLD_SAVED_SLEEP_RECOVERY, hold_after_stop, panic_recorded

    if panic_recorded(q.DRIVE_ROOT):
        door = HOLD_PANIC
    prior = hold_fact(task)
    with acquisition_budget(0):  # the queue owns the stop even when the card cannot be updated now
        if reason_policy(door)["cause"] == "panic":
            hold_after_stop(task, result_root, door, existing_result_only=True)
            return
        if verified_rollback and stop is None:
            # The next sleep was retained before its first Resume. It starts with its own ordinary stop.
            stop = stop_record(HOLD_SAVED_SLEEP_RECOVERY, held_at=utc_now_iso(),
                               binding={"root_task_id": task.get("root_task_id") or task["id"]})
        if not isinstance(stop, dict):
            hold_after_stop(task, result_root, door or HOLD_SAVED_SLEEP_RECOVERY, existing_result_only=True)
        elif stop != prior or verified_rollback:
            restored = declare_stop(task, stop, verified_rollback=verified_rollback)
            if restored is not prior and restored is hold_fact(task):
                project_hold_result(result_root, str(task["id"]), restored, existing_result_only=True)
        if fallback is not None and hold_fact(task) is not prior:
            mark_provisional_warm_hold(task, fallback)


def refreshed_marker(task, pause, row):
    """Only the fence spans pauses. Resolve a provisional stop before moving the locator."""
    root = str(pause.get("root_task_id") or task.get("root_task_id") or task["id"])
    marker = exact_pause_marker(row, default_root=root)
    if pause.get("fence_id"):
        marker["fence_id"] = pause["fence_id"]
    return marker


def _current_pause(task, row, previous, warm):
    """The same checkpoint needs its own grant proof. A later checkpoint has its own pause policy."""
    point = (task.get("_budget_pause") or {}).get("checkpoint") or {}
    generation = row.get("pause_generation")
    if not (isinstance(point, dict) and point.get("pause_id") and row.get("pause_id")
            and row.get("task_attempt") == point.get("task_attempt") == (task.get("_attempt") or 1)
            and row.get("source_ref") and row.get("exact_continuation") is True
            and type(generation) is int and type(point.get("pause_generation")) is int
            and point["pause_generation"] > 0):
        return False
    later = row["pause_id"] != point["pause_id"]
    if later:
        if generation <= point["pause_generation"] or reason_policy(str(row.get("reason")))["cause"] == "refusal":
            return False
        if not warm and row.get("reason") == "sleep":
            sleep = row.get("sleep")
            if not isinstance(sleep, dict) or sleep.get("mode") != "cold" or not sleep.get("sleep_id"):
                return False
    elif not warm or generation != point["pause_generation"] or row["source_ref"] != point.get("source_ref"):
        return False
    if previous is not None and (not isinstance(previous, dict) or any(
            previous.get(k) not in (None, point[k]) for k in ("pause_id", "pause_generation"))):
        return False
    if "grant" not in row:
        return ((previous is None or later) and not row.get("resume_generation")
                and (row.get("state") == STATE_PAUSED or not warm and row.get("state") == STATE_PAUSING))
    grant = row["grant"]
    if not isinstance(grant, dict):
        return False
    if not (row["pause_id"] == grant.get("pause_id") and generation == grant.get("pause_generation")
            and grant.get("grant_id") and grant.get("authority") and not grant.get("consumed_at")
            and row.get("state") == (STATE_PAUSED if grant.get("revoked_at") else STATE_RESUME_GRANTED)
            and type(grant.get("generation")) is int and grant["generation"] > 0
            and row.get("resume_generation") == grant["generation"]):
        return False
    if later and previous and grant["grant_id"] == previous.get("grant_id"):
        return False
    if not warm:
        return "released_hold" not in grant
    if grant.get("authority") != "explicit_resume":
        return False
    stop = grant.get("released_hold")
    if "released_hold" not in grant and previous and grant["grant_id"] == previous.get("grant_id"):
        stop = hold_fact(task)  # legacy grant, only its own handoff can supply the stop
    if not (isinstance(stop, dict) and retains_direct_wait(stop.get("reason")) and stop.get("held_at")
            and stop.get("root_task_id") == (task.get("root_task_id") or task["id"])):
        return False
    if previous is None or later:
        return True
    if not previous.get("grant_id"):  # an incomplete handoff can only confirm the same stop
        return stop == hold_fact(task)
    if type(previous.get("grant_generation")) is not int:
        return False
    if grant["grant_id"] == previous["grant_id"]:
        return grant["generation"] == previous["grant_generation"] and hold_fact(task) in (stop, previous.get("restart"))
    return grant["generation"] > previous["grant_generation"]


def recover_unpublished_hold(task, row, result_root):
    """Under Q, before granting again. A failed read at withdrawal may have left an older stop on this pause.
    True if this changed the stop. Before comparing Panic identities we have no row yet, so read without
    waiting and return None if the choice still cannot be checked."""
    from supervisor.queue_publication import mark_dirty_locked

    selecting = row is None
    if selecting:
        from ouroboros.budget_pause import budget_pause_row
        from ouroboros.store import acquisition_budget

        try:
            with acquisition_budget(0):
                row = budget_pause_row(result_root, task["id"])
        except (OSError, RuntimeError, ValueError, TypeError, LookupError):
            return None
    pause = task.get("_budget_pause") or {}
    if not isinstance(row, dict) or not row:
        return None
    before = hold_fact(task)
    pending, warm = provisional_warm_hold(task), saved_warm_sleep(row)
    if not (selecting or pending or warm and "grant" in row):
        return False
    previous = (pause.get("provisional_grant") or {}) if pending else None
    if not _current_pause(task, row, previous, warm):
        return None if pending or selecting else False
    if warm and (pending or "grant" in row):
        stop = row["grant"].get("released_hold", before) if "grant" in row else None
        _restore_hold(task, stop, result_root, verified_rollback=pending)
    if (selecting or pending or hold_fact(task) is not before) and row["pause_id"] != pause["checkpoint"]["pause_id"]:
        task["_budget_pause"] = refreshed_marker(task, pause, row)
        if pending and not warm:
            # Only the provisional rollback belonged to the old sleep. The new marker
            # decides whether a subsequent Restart can hold it (door_can_replace).
            task.pop(BUDGET_HOLD_KEY)
            if restart := previous.get("restart"):
                _restore_hold(task, restart, result_root)
    changed = hold_fact(task) is not before
    if changed or task.get("_budget_pause") is not pause:
        mark_dirty_locked("warm_resume_stop_restored")
    return changed


def report_resume(q, root, task, prior_owner, handoff, grant, automatic, after, event):
    """Project the installed grant's card, then journal ``event``.

    A manual Resume releases Q and the selection locks before reporting through ``after``, before its reply.
    Another grant can still contend for the same SQLite writer. A wake reports at once, already off Q."""

    def report():
        project_resume(root, task, prior_owner, handoff, grant, automatic)
        try:
            q.append_jsonl(q.DRIVE_ROOT / "logs" / "events.jsonl", event)
        except Exception:
            log.warning("Could not journal installed Resume for %s", task["id"], exc_info=True)

    if after is None:
        report()
    else:
        after.callback(report)


def project_resume(root, task, prior_owner, handoff, grant, automatic):
    """Project a queued grant only while its durable row still belongs to this Resume.

    The card lands off Q, so a revoked grant, a terminal row or an assignment's RUNNING mirror wins over it."""
    from ouroboros.task_results import STATUS_RUNNING, STATUS_SCHEDULED, _TRULY_TERMINAL_STATUSES, write_task_result

    def project(current, fields):
        pause = current.get("budget_pause") or {}
        if (current.get("status") in _TRULY_TERMINAL_STATUSES or pause.get("state") != STATE_RESUME_GRANTED
                or pause.get("pause_id") != grant["pause_id"]
                or (pause.get("grant") or {}).get("grant_id") != grant["grant_id"]):
            return None
        if current.get("status") == STATUS_RUNNING and task.get("_execution_owner") is not prior_owner:
            return None  # a wake's carrier or an assignment already took the turn
        return fields

    try:
        write_task_result(root, task["id"], STATUS_SCHEDULED, reason_code="", _field_projector=project,
                          resource_limit={**handoff["pause"], "status": "resume_granted", "resumed_at": grant["granted_at"],
                                          "grant_id": grant["grant_id"], "auto_resume": automatic})
    except Exception:
        log.warning("Failed to project installed Resume for %s", task["id"], exc_info=True)
