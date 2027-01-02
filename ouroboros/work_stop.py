"""Current stops and cause-free Q9 selections: pure record construction, plus the one
reading of a queue row's current control that the census and the mind's task readers share.

The queue owns publication; exact grants keep their single-use CAS. Only an unhanded app-stop choice or a saved
warm sleep's unused grant can keep a rollback record, never carried to the worker. A surviving selection classifies
no old stop.
Technical refusals and writer waits are separate from decisions.
The Resume door's latest answer is kept on the task's own record, bound to the control it
answered about (``resume_asked``): dated history, never a stop, a refusal point or a door.
"""

import hashlib
import json
import logging
import pathlib
from datetime import datetime, timezone
from typing import Any

from ouroboros.deadline_utils import task_deadline
from ouroboros.work_stop_view import PAUSE_DISPLAY_KEYS, refusal_view, stop_view

log = logging.getLogger(__name__)

SELECTION_KEY = "_resume_selection"
APP_STOP_LIFETIME_DETAIL = "The execution time limit was reached before the saved helper reached a worker."
# The accepted selection an application stop interrupted (``declare_stop``), kept in that stop's recovery custody
# and bound to its source: evidence that the work was resumed, never a dispatch carrier.
INTERRUPTED_SELECTION = "interrupted_selection"
SELECTION_BINDING = (
    "root_task_id", "root_resume_basis", "root_grant_id", "root_resume_generation",
    "fence_id", "root_fence_id", "grant_id", "grant_generation", "selection_door",
)
# What the root's accepted Resume rebinds in a member's own waiting records (``fence_id`` leaves with the lifted latch).
ROOT_BINDING = ("root_grant_id", "root_resume_generation", "root_resume_basis", "fence_id")

# The only translation from transport names to lifecycle policy.
STOP_REASONS = {
    "saved_work_hold": {"cause": "app_stop", "release": "resume", "ui_code": "saved_work_hold"},
    "owner_restart_hold": {"cause": "app_stop", "release": "resume", "ui_code": "owner_restart_hold", "door": "owner_restart"},
    "panic_hold": {"cause": "panic", "release": "owner", "ui_code": "panic_hold"},
    "saved_sleep_recovery": {"cause": "app_stop", "release": "resume", "ui_code": "saved_sleep_recovery",
                             "door_replaceable": True, "replaces_door": False},
    "unsaved_pause_intent": {"cause": "pause", "release": "resume", "ui_code": "owner_paused", "needs_source": True},
    "root_fence_lifted_pending_selection": {
        "cause": "awaiting_selection", "release": "resume", "ui_code": "root_fence_lifted_pending_selection"},
    "root_fence_member_pending_selection": {
        "cause": "awaiting_selection", "release": "resume", "ui_code": "root_fence_member_pending_selection"},
    "continuation_writer_unsettled": {"cause": "wait", "release": "none", "ui_code": "continuation_writer_unsettled",
                                      "wait_for": "continuation_writers", "door_replaceable": True},
    "owner": {"cause": "pause", "release": "resume", "ui_code": "owner_paused"},
    "budget": {"cause": "money", "release": "resume", "ui_code": "budget_paused"},
    "authority": {"cause": "authority", "release": "resume", "ui_code": "budget_paused"},
    "sleep": {"cause": "wait", "release": "none", "ui_code": "sleeping"},
}
# Evidence from checks which share the custody reason dispatch_outcome_unknown.
_REPLAY_TEXT = {
    "dispatch_unconfirmed": "An earlier assignment may already have reached a worker",
    "saved_work_unverified": "The saved work could not be verified for this attempt",
    "resume_evidence_unavailable": "The evidence for starting this attempt could not be verified",
    "saved_wait_unverified": "The saved wait could not be cleared to resume",
    "schedule_receipt_busy": "The scheduled run's record was busy",
    "schedule_receipt_unverified": "The record for this scheduled run could not be verified",
    "schedule_settled": "The scheduled run has already ended",
    "never_admitted": "The task was never admitted to run",
    "task_terminal": "The task has already ended",
    "cancel_requested": "Cancellation has been requested",
}
_WITHDRAWAL_TEXT = {
    "resume_grant_revocation_unwritten": "Withdrawal of the earlier Resume could not be recorded",
    "restart_revocation_unwritten": "The restart could not record withdrawal of the earlier Resume",
    "pause_record_unreadable_at_revoke": "The pause record could not be read when withdrawing Resume",
}
_REFUSAL_TEXT = {
    **_REPLAY_TEXT, **_WITHDRAWAL_TEXT,
    "continuation_publication_unconfirmed": "Continue has not been confirmed in the queue",
    "stale_queue_row_grant_consumed": "The earlier Resume was already used",
    "stale_resume_grant_superseded": "The earlier Resume no longer matches the current pause",
    "malformed_resume_identity": "The record does not identify which Resume was granted",
    "root_acceptance_fenced_at_restore": "The root work entered result review",
    "owner_held": "An owner hold is in effect",
    "pause_record_missing": "No current pause record was found",
    "pause_record_unreadable": "The pause record could not be read",
    "pause_source_missing": "The pause has no saved work to resume",
    "pause_source_unreadable": "The work saved at the pause could not be read",
    "pause_source_settling": "The pause is still being saved; Ouroboros finishes it by itself",
    "pause_identity_mismatch": "The saved pause belongs to a different pause request",
    "not_an_exact_pause": "The queue has no exact pause to restore",
    "owner_wait_source_unavailable": "The saved wait could not be restored",
    "invalid_acceptance_fence_snapshot": "The saved acceptance state could not be verified",
    "invalid_budget_fence_snapshot": "The saved budget hold could not be verified",
    "restore_failed": "Its saved state could not be restored",
}
# Product words shared by the owner's work projection and the mind's roster.
STOP_TEXT = {
    **_REFUSAL_TEXT,
    "archive_recovery": "Waiting for the saved work to be read from its archive",
    "paused_by_owner": "You paused it", "paused_by_mind": "Ouroboros paused it",
    "paused_unattributed": "", "saved_on_stop": "Saved when the app stopped",
    "after_restart": "Held after a restart", "after_panic": "Stopped by Panic",
    "spending_limit": "Spending limit reached", "technical_pause": "After a technical problem",
    "awaiting_selection": "Waiting for Ouroboros or you to resume it",
    "held": "Held",
    "start_unconfirmed": "Its last start is unconfirmed, or its saved work could not be read",
    "sleeping": "Sleeping until it is woken",
    "earlier_work_unconfirmed": "Continue starts when the earlier attempt's work is confirmed finished",
}
_CAUSE_CODES = {"pause": "paused_unattributed", "app_stop": "saved_on_stop", "panic": "after_panic",
                "money": "spending_limit", "authority": "technical_pause",
                "awaiting_selection": "awaiting_selection"}
_PAUSE_CAUSES = {"pause": "owner", "app_stop": "restart", "money": "budget", "authority": "authority"}


REFUSAL_FACTS = {
    "stale_queue_row_grant_consumed": {"grant_state": "consumed"},
    "stale_resume_grant_superseded": {"grant_state": "superseded"},
    "dispatch_outcome_unknown": {"dispatch_unknown": True},
}


def reason_policy(reason: str) -> dict:
    """Classify the existing vocabulary; an unknown name stays an unknown refusal."""
    if reason in STOP_REASONS:
        return dict(STOP_REASONS[reason])
    return {"cause": "refusal", "release": "resume", "ui_code": "restore_refused",
            **REFUSAL_FACTS.get(reason, {})}


def is_saved_work_hold(record: dict) -> bool:
    """The hold on saved work, regardless of which door controls Resume."""
    return record.get("reason") == "saved_work_hold"


def record_policy(record: dict | None) -> dict:
    record = record or {}
    if is_saved_work_hold(record) and record.get("door") == "panic":
        return reason_policy("panic_hold")  # a working restore encoded its origin separately
    policy = reason_policy(str(record.get("reason") or ""))
    if policy["cause"] == "panic":
        return policy  # old records must not weaken owner-only authority
    if policy["cause"] != "refusal":
        policy["release"] = record.get("release", policy["release"])
    return policy


def verified_release(hold: dict) -> str:
    """Read a saved release without changing the bytes its dispatch certificate covers.

    7.10 recorded release by reason alone. Only the Panic door of saved work
    can therefore carry an older, weaker spelling.
    """
    reason = hold.get("reason")
    policy = record_policy({"reason": reason, "door": hold.get("door")})
    release = hold.get("release", policy["release"])
    legacy = is_saved_work_hold(hold) and policy["cause"] == "panic" and release == "resume"
    if policy["cause"] == "refusal" or release != policy["release"] and not legacy:
        raise ValueError("invalid queue release rule")
    return policy["release"]


def _refusal_code(reason: str, basis: str | None = None) -> str:
    reason = reason.removeprefix("restore_refused:")
    if reason == "dispatch_outcome_unknown":
        return basis if isinstance(basis, str) and basis in _REPLAY_TEXT else "start_unconfirmed"
    if reason == "_owner_hold":
        return "owner_held"
    return reason if reason in _REFUSAL_TEXT else "held"


def hold_fact(task: dict | None) -> dict | None:
    """Current explicit stop or owned writer wait; never a technical refusal."""
    hold = task.get("_budget_pause_hold") if isinstance(task, dict) else None
    return hold if isinstance(hold, dict) and record_policy(hold)["cause"] != "refusal" else None


# A refusal may outlive the source that produced it. These carriers can own the row's
# decision in their own right; an archive refusal must not speak over them.
_ARCHIVE_DECISION_CARRIERS = (
    "_owner_hold", "_consciousness_continuation",
    "_budget_pause", "_budget_pause_resume", "_owner_wait_resume",
)


def archive_source_state(task: Any) -> str:
    """An owed source read or its settled refusal (a lost source, a frozen source refused by the read that verified
    it, or the refusal left after that source was relinquished), not a process or a release decision."""
    task = task if isinstance(task, dict) else {}
    pause, recovery = task.get("_budget_pause"), task.get("_working_recovery")
    pause = pause if isinstance(pause, dict) else {}
    recovery = recovery if isinstance(recovery, dict) else {}
    if pause.get("settling") or recovery.get("pending_rolling_sha256"):
        return "waiting"
    refused = (isinstance(recovery.get("refusal"), dict) and hold_fact(task) is None
               and not any(isinstance(task.get(key), dict) and task.get(key)
                           for key in _ARCHIVE_DECISION_CARRIERS))
    return "held" if pause.get("settled") or recovery.get("unavailable_rolling_sha256") or refused else ""


def _budget_pause_marker(queue_task: Any) -> bool:
    """A TYPED budget-pause marker on a PENDING row: exact (``exact_continuation`` is a bool)."""
    pause = queue_task.get("_budget_pause") if isinstance(queue_task, dict) else None
    return isinstance(pause, dict) and isinstance(pause.get("exact_continuation"), bool)


def archive_queue_decision(queue_task: Any, current_task: Any = None, *, fresh: bool = True,
                           current_status: str = "") -> str:
    """A fresh archive wait/hold, unless the result records that successor (or a later one) running.

    Admission records a *possible* dispatch before assignment. The dead predecessor's running mirror
    can still be there: require its attempt to have advanced as well. A settling Pause is not a successor.
    """
    state = archive_source_state(queue_task)
    if not state or not fresh:
        return ""
    if current_status == "running" and not pause_marker(queue_task) and isinstance(current_task, dict):
        target = queue_task.get("_attempt", queue_task.get("task_attempt"))
        started, marked = current_task.get("task_attempt"), current_task.get("admitted_dispatch_attempt")
        if all(type(n) is int for n in (target, started, marked)) and 0 < target <= started <= marked:
            return "dispatched"
    return state


def merge_queue_status(current_status: str, queue_status: str, queue_task: dict | None = None, *,
                       queue_fresh: bool = True, current_task: dict | None = None) -> str:
    """Merge a stored result's status with its queue row's current custody."""
    from ouroboros.task_results import STATUS_CANCEL_REQUESTED, STATUS_RUNNING, STATUS_SCHEDULED, _TRULY_TERMINAL_STATUSES

    current = str(current_status or "").lower()
    queued = str(queue_status or "").lower()
    if not queued or current in _TRULY_TERMINAL_STATUSES:
        return current
    if queued == STATUS_SCHEDULED and archive_source_state(queue_task):
        if current == STATUS_CANCEL_REQUESTED:
            return current
        decision = archive_queue_decision(queue_task, current_task, fresh=queue_fresh, current_status=current)
        if decision == "dispatched":
            return current
        if decision:
            return STATUS_SCHEDULED
        # A stale snapshot's locator is not the current waiting decision; fall through to the
        # ordinary requeue race, where a running mirror wins unless a typed pause marker holds it.
    if current == STATUS_RUNNING and queued == STATUS_SCHEDULED and not _budget_pause_marker(queue_task):
        if queue_fresh and current_task and queue_task and queue_task.get("_working_recovery"):
            held, started = queue_task.get("_attempt"), current_task.get("task_attempt")
            if (type(held) is int and type(started) is int and 0 < started < held
                    and current_stop(queue_task).get("door") == "app_stop"):
                return STATUS_SCHEDULED  # a positively held successor, not the predecessor's running replica
        # A PENDING row parked under a budget-pause marker is not running, whatever a stale mirror
        # says (#1196); an ordinary PENDING row beside a ``running`` mirror is the requeue race.
        return current
    return queued


def pause_marker(task: dict) -> dict:
    """A point's refusal alone is not evidence that its execution parked."""
    point = task.get("_budget_pause")
    return {key: value for key, value in point.items() if key != "refusal"} if isinstance(point, dict) else {}


def saved_warm_sleep(pause: dict) -> bool:
    """The retained warm sleep that needs an explicit choice after the application stops."""
    from ouroboros.budget_pause import RAIL_MODEL_SLEEP

    sleep = pause.get("sleep")
    return (pause.get("reason") == "sleep" and pause.get("rail") == RAIL_MODEL_SLEEP
            and pause.get("scope") == "task" and pause.get("exact_continuation") is True
            and pause.get("auto_resume") is False and isinstance(sleep, dict)
            and sleep.get("mode") == "warm" and bool(sleep.get("sleep_id")))


def retained_warm_sleep(pause: dict, wait: Any) -> bool:
    """That sleep beside the wait it was saved from: one write left both, for the same attempt and sleep."""
    return (saved_warm_sleep(pause) and isinstance(wait, dict) and wait.get("state") == "retained"
            and wait.get("reason") == "sleep" and bool(pause.get("retained_owner_wait_id"))
            and wait.get("wait_id") == pause["retained_owner_wait_id"]
            and wait.get("task_attempt") == pause.get("task_attempt")
            and (wait.get("sleep") or {}).get("sleep_id") == pause["sleep"]["sleep_id"])


def app_stop_child_hold(task: dict | None, root_id: str) -> bool:
    """Only this root's saved child work or retained warm sleep can take the app-stop selection path."""
    hold = hold_fact(task) or {}
    if not (task and task.get("id") and task["id"] != root_id and task.get("root_task_id") == root_id
            and hold.get("root_task_id") == root_id and record_policy(hold)["release"] == "resume"
            and not task.get("_owner_hold")):
        return False
    pause = pause_marker(task)
    if is_saved_work_hold(hold):
        return hold.get("door") == "app_stop" and not pause
    return (hold.get("reason") == "saved_sleep_recovery" and hold.get("door") in (None, "app_stop")
            and saved_warm_sleep(pause) and not continuation_refusal(task))


def retains_direct_wait(reason: str | None) -> bool:
    """Which existing stop can travel with a verified warm direct wait across a restart."""
    return reason in {"saved_sleep_recovery", "owner_restart_hold", "panic_hold"}


def deadline_yields_to_pause(stop: dict) -> bool:
    """A pending expiry yields to a Pause or its lifted fence, never to a member still under the fence."""
    return stop.get("cause") == "pause" or stop.get("reason") == "root_fence_lifted_pending_selection"


def current_stop(task: dict | None, fences: dict | None = None) -> dict:
    """Pure projection: installation, tree, member. Waiting is not a stop.

    ``fences`` contains an observed ``owner`` fence and the ``budget`` root map. No reads, clock decisions or
    copied causes. A tree overlay retains the member's independent release rule; releasing the tree cannot waive it.
    """
    task, fences = task if isinstance(task, dict) else {}, fences or {}
    hold = hold_fact(task)
    member = {**hold, **record_policy(hold), "scope": "member"} if hold else {}
    if member.get("cause") == "wait":
        member = {}
    if not member:
        pause = pause_marker(task)
        policy = reason_policy(str(pause.get("reason") or (
            "owner" if pause.get("cause") == "owner_pause" else
            "budget" if pause.get("exact_continuation") or pause.get("status") == "paused_before_dispatch" else "")))
        if policy["cause"] not in {"wait", "refusal"}:
            if policy["cause"] == "pause":
                policy = reason_policy("root_fence_member_pending_selection")
            member = {**pause, **policy, "scope": "member"}
    owner = fences.get("owner") or {}
    root_id = str(task.get("root_task_id") or task.get("id") or "")
    budget = (fences.get("budget") or {}).get(root_id) or {}
    tree = {}
    if owner.get("awaiting_selection"):
        member = member or {**reason_policy("root_fence_member_pending_selection"), "scope": "member",
                            **({"fence_id": owner["fence_id"]} if owner.get("fence_id") else {})}
    elif owner.get("state") in {"requested", "paused"}:
        tree = {**owner, **reason_policy("owner"), "scope": "tree"}
    elif budget.get("status") in {"active", "paused"}:
        from ouroboros.budget_pause import budget_fence_selected

        if not budget_fence_selected(task, budget):
            tree = {**budget, **reason_policy("owner" if budget.get("cause") == "owner_pause" else "budget"),
                    "scope": "tree"}
    if tree.get("cause") == "pause" and not hold and member.get("cause") == "awaiting_selection":
        member = {}  # its owner marker is this tree stop, not a second decision
    stop = {**tree, **({"member_stop": member} if member else {})} if tree else member
    installation = fences.get("installation")
    if installation:
        return {**installation, **({"member_stop": stop} if stop else {}), "scope": "installation"}
    return stop


def _unused_return_grant(pause: dict) -> dict:
    grant = pause.get("grant")
    if (not pause.get("pause_id") or not pause.get("task_attempt")
            or not isinstance(grant, dict) or not grant.get("grant_id") or grant.get("consumed_at")):
        return {}
    return grant


def failed_wake_return_grant(pause: dict) -> dict:
    """The worker records a failed read on its unused grant before the supervisor revokes it."""
    grant = _unused_return_grant(pause)
    return grant if grant.get("return_refusal") == "saved_work_unverified" else {}


def _manual_return_fields(pause: dict, cause: str) -> dict:
    """Only replace a wake's return policy. Money and a manual Safety pause keep their own cause."""
    from ouroboros.budget_pause import RESUME_POLICY
    from ouroboros.pause_notices import SAFETY_RECORD_UNWRITABLE

    if pause.get("reason") not in ("authority", "sleep") or pause.get("cause") == SAFETY_RECORD_UNWRITABLE:
        return {}
    return {"auto_resume": False, "resume_policy": RESUME_POLICY, "cause": cause}


def failed_wake_return_fields(pause: dict, *, stop: dict | None = None) -> dict:
    """A revoked grant carries the failed read. A failed withdrawal is known only from that grant's queue stop."""
    if pause.get("state") == "paused" and (grant := failed_wake_return_grant(pause)).get("revoked_at"):
        from supervisor.events_budget import HOLD_RESTORE_REFUSED_PREFIX

        cause = grant["return_refusal"]
        reason = HOLD_RESTORE_REFUSED_PREFIX + cause
    elif (isinstance(stop, dict) and stop.get("state") == "held"
          and not stop.get("queue_freshness") and str(stop.get("code")) in _WITHDRAWAL_TEXT
          and (grant := _unused_return_grant(pause)) and grant["grant_id"] == stop.get("grant_id")
          and ((pause.get("state") == "resume_granted" and not grant.get("revoked_at"))
               or (pause.get("state") == "paused" and grant.get("revoked_at")))):
        # Resume can retire the orphan before its replacement fails to publish, leaving the same queue refusal.
        cause = reason = stop["code"]
    else:
        return {}
    if not (fields := _manual_return_fields(pause, cause)):
        return {}
    return {**fields, "refusal": {"reason": reason, "pause_id": pause["pause_id"], "grant_id": grant["grant_id"],
                                  "task_attempt": pause["task_attempt"]}}


def _display_task(task: dict) -> dict:
    """Join the display snapshot's locator with its current durable point (public policy keys only)."""
    from ouroboros.budget_pause import saved_budget_pause
    source, pause = dict(task), saved_budget_pause(task)
    point = pause_marker(task)
    # Queue recovery owns this locator; do not blend in the durable request's older fields.
    # The activity and its second classifier must see the same marker, not two shapes of it.
    if point.get("settling") or point.get("settled"):
        return source
    if pause.get("state") in {"pausing", "paused", "resume_granted"}:
        slim = {key: pause[key] for key in PAUSE_DISPLAY_KEYS if key in pause}
        if not point:
            slim.update(failed_wake_return_fields(pause, stop=task.get("current_stop")))
        source["_budget_pause"] = {"reason": "budget", **slim, **(source.get("_budget_pause") or {})}
    return source


def stop_presentation(task: dict, fences: dict | None = None, *, root_actor: bool = False) -> dict:
    """The same closed stop, reason, author and release rule for every surface. No storage probes.

    ``root_actor`` is the caller's separately verified fact that this physical row is the logical root's
    current attempt (a timeout retry may act for its tree). It only substitutes for the row-id equality
    below; the fence and independent-stop checks still decide ownership."""
    from ouroboros.control_actor import pause_author

    task = _display_task(task)
    raw_stop = task.get("stop") if isinstance(task.get("stop"), dict) else current_stop(task, fences)
    raw_refusal = task.get("refusal") or continuation_refusal(task)
    point = pause_marker(task)
    archive = archive_source_state(task)
    hold = hold_fact(task)
    own_tree = False
    if archive and (point.get("settling") or point.get("settled")) and hold is None:
        # The activity may already carry the closed view; distinguish the queue locator from a separate stop.
        marker_stop = current_stop({"_budget_pause": point})
        marker_forms = (marker_stop, stop_view(marker_stop))
        if raw_stop.get("scope") == "member" and raw_stop in marker_forms:
            raw_stop = {}
        member = raw_stop.get("member_stop")
        cause = raw_stop.get("cause")
        # The owner press can be seen before its id has been copied onto the settling locator.
        own_tree = (raw_stop.get("scope") == "tree" and point.get("scope") == "root"
                    and cause in {"pause", "money"} and cause == record_policy(point)["cause"]
                    and (not member or member in marker_forms)
                    and (point.get("settling") or task.get("id") == point.get("root_task_id") or root_actor)
                    and (point["fence_id"] == raw_stop.get("fence_id") if point.get("fence_id")
                         else cause == "pause" and point.get("settling")))
    reading_archive = archive == "waiting" and hold is None and (not raw_stop or own_tree)
    if not raw_stop and not raw_refusal and point.get("reason") and record_policy(point)["cause"] == "refusal":
        raw_refusal = {key: point[key] for key in ("reason", "refusal_basis") if key in point}
    author, stop, refusal = pause_author(raw_stop), stop_view(raw_stop), refusal_view(raw_refusal)
    cause = raw_stop.get("cause")
    code = _CAUSE_CODES.get(cause, "held")
    if cause == "pause":
        code = {"owner": "paused_by_owner", "ouroboros": "paused_by_mind"}.get(author["actor"], code)
    elif cause == "app_stop" and raw_stop.get("door") == "owner_restart":
        code = "after_restart"
    elif cause == "refusal":
        code = _refusal_code(str(raw_stop.get("reason") or ""), raw_stop.get("refusal_basis"))
    wait = record_policy(hold) if not raw_stop else {}
    sleeping = not raw_stop and not refusal and record_policy(point or task.get("budget_pause")).get("cause") == "wait"
    failed_return = cause == "authority" and (
        refusal.get("reason") == "restore_refused:saved_work_unverified" or str(refusal.get("reason")) in _WITHDRAWAL_TEXT)
    if failed_return:
        stop["auto_resume"] = False  # older queue markers kept the policy beneath the refusal
    if not raw_stop or own_tree or failed_return:
        if reading_archive:
            code = "pause_source_settling" if point.get("settling") else "archive_recovery"
        elif wait.get("wait_for"):
            code = "earlier_work_unconfirmed"
        elif refusal:
            code = _refusal_code(str(refusal.get("reason") or ""), refusal.get("refusal_basis"))
        elif sleeping:
            code = "sleeping"
    # An interrupted, consumed handoff can still need addressed Resume even
    # though its stop was already released; the census names that existing door.
    needs_resume = refusal or task.get("can_resume")
    release = "none" if reading_archive else stop.get("release") or ("resume" if needs_resume else "none")
    if not reading_archive and release_refusal(stop, {"actor": "ouroboros"}):
        release = "owner" if release_refusal(stop, {"actor": "owner"}) is None else "none"
    text = STOP_TEXT[code]
    if code == "technical_pause":
        from ouroboros.pause_notices import authority_wait_text
        text = authority_wait_text((point or task.get("budget_pause") or {}).get("cause")) or text
    entry = {"code": code, "text": text}
    since = (author.get("at") or stop.get("held_at") or stop.get("requested_at") or stop.get("paused_at")
             or (hold_fact(task) or {}).get("held_at"))
    if since:
        entry["since"] = since
    if author.get("actor"):
        entry["by"] = author
    return {"stop": stop, "refusal": refusal, "reason": entry,
            "pause_cause": _PAUSE_CAUSES.get(cause, "sleep" if sleeping else "unknown"),
            "release": release, "resumable": release in {"resume", "owner"},
            "waiting": bool(reading_archive or not raw_stop and not needs_resume and (wait.get("wait_for") or sleeping))}


def activity_stop_view(row: dict, raw: dict | None = None) -> dict:
    """Census adapter, including the older phase/cause shape; translations live only here."""
    raw = raw or {}
    task = {**row, **raw, "id": row.get("activity_id") or row.get("id")}
    if "hold" in raw:
        task["_budget_pause_hold"] = raw["hold"]
    fences = dict(raw.get("fences") or {})
    # Older census consumers supply only pause_cause. A declared owner author
    # describes a tree fence, not an orphaned member marker (R3).
    if "stop" not in task and not task.get("_budget_pause"):
        cause = row.get("pause_cause")
        if cause == "owner":
            fences.setdefault("owner", {"state": "requested", "by": raw.get("pause_by") or {},
                                        "requested_at": (raw.get("pause_by") or {}).get("at")})
        elif cause in {"budget", "authority", "sleep"}:
            task["_budget_pause"] = {"reason": cause}
        elif cause == "restart" and not task.get("_budget_pause_hold"):
            task["_budget_pause_hold"] = {"reason": "owner_restart_hold"}
    view = stop_presentation(task, fences, root_actor=raw.get("archive_root_actor") is True)
    if view["reason"]["code"] == "technical_pause" and row.get("pause_reason") and not raw.get("_budget_pause"):
        view["reason"]["text"] = row["pause_reason"]
    return view


# --- One queue row's current control: the census and the mind's readers read it alike -------------

def owner_fence_state(drive_root: Any, row: dict, task_id: str) -> str:
    """The member's owner-Pause fence state (``requested``/``paused``/``unknown``/``""``)."""
    from types import SimpleNamespace

    from ouroboros.owner_pause import member_fence

    try:
        return str(member_fence(SimpleNamespace(
            task_id=task_id, root_task_id=str(row.get("root_task_id") or task_id),
            budget_drive_root=str(row.get("budget_drive_root") or drive_root))).get("state") or "")
    except Exception:
        return "unknown"


def row_pausing(drive_root: Any, row: dict, task_id: str) -> bool | None:
    """A task writing its exact budget pause (#1196): the durable ``budget_pause`` row is the only truth of
    that window; None means unreadable."""
    try:
        from ouroboros.budget_pause import STATE_PAUSING, budget_pause_row

        pause = budget_pause_row(pathlib.Path(row.get("budget_drive_root") or drive_root), task_id)
        if (pause and pause.get("state") == STATE_PAUSING
                and int(pause.get("task_attempt") or 0) == int(row.get("_attempt") or 1)):
            return True
        # The owner paused this task's tree: it is settling toward its boundary (its own sent work
        # stopping), not working (ouroboros/owner_pause.py).
        state = owner_fence_state(drive_root, row, task_id)
        return None if state == "unknown" else state == "requested"
    except Exception:
        return None


def interrupted_owner_resume(drive_root: Any, row: dict, task_id: str) -> bool | None:
    """A parked member whose owner Resume was consumed, then interrupted (#1716): not its owner's own
    Pause. ``None``: a fact it needs is unreadable, so the row is unknown, never quietly absent."""
    from ouroboros.owner_pause import interrupted_member_resume

    recovery, root_id = row.get("_working_recovery"), str(row.get("root_task_id") or task_id)
    if not isinstance(recovery, dict) or root_id == task_id:
        return False
    try:  # the attempt whose saved work resumes, exactly as the held selection reads it
        attempt = int(recovery.get("from_attempt") or 0)
    except (TypeError, ValueError):
        return None
    return interrupted_member_resume(pathlib.Path(row.get("budget_drive_root") or drive_root), root_id, task_id,
                                     attempt=attempt)


def parked_stop_view(drive_root: Any, row: dict, task_id: str, fence: dict, *, owner_resumed: bool = False) -> dict:
    """``stop_presentation`` of a parked row over its member fence, its tree's latch and its durable point."""
    from types import SimpleNamespace

    from ouroboros.budget_pause import budget_pause_row
    from ouroboros.owner_pause import member_fence, root_actor

    root = pathlib.Path(row.get("budget_drive_root") or drive_root)
    root_id = str(row.get("root_task_id") or task_id)
    owner = {} if owner_resumed else member_fence(SimpleNamespace(
        task_id=task_id, root_task_id=root_id, budget_drive_root=root))
    task = {**row, "id": task_id, "budget_pause": budget_pause_row(root, task_id)}
    point = pause_marker(task)
    # An archived root pause may belong to a timeout retry. The existing reciprocal-chain reader
    # answers False on an unreadable identity. This fact is for presentation, never for granting Resume.
    retry = bool(task_id != root_id and point.get("settled") and point.get("scope") == "root"
                 and root_actor(root, root_id, task_id))
    view = stop_presentation(task, {"owner": owner, "budget": {root_id: fence}}, root_actor=retry)
    if retry:
        view["archive_root_actor"] = True  # private census input for its second pass (classify_member)
    return view


def resume_handed_over(drive_root: Any, row: dict) -> bool:
    """A running attempt holding the owner's exact Resume it has not taken up yet: the same unconsumed, unrevoked
    grant on its row and its durable pause (``task_admission._exact_resume_granted``). Unreadable is False."""
    from supervisor.task_admission import _exact_resume_granted

    try:
        return _exact_resume_granted(row, drive_root)
    except Exception:
        return False


def queue_control(drive_root: Any, row: dict, fences: dict, *, running: bool = False) -> dict:
    """One queue row's current control: ``phase`` and, when a stop holds it, its ``view``.

    ``phase`` is ``queued`` (no stop: it dispatches when admitted), ``running``, ``preparing`` (running, its
    exact Resume not taken up yet: ``resume_handed_over``), ``budget_paused`` or
    ``budget_pausing`` (``view`` is the row's ``stop_presentation``), or ``unknown`` when a fact the
    reading needs cannot be read. The parked fact gates the view, so a durable point whose grant was
    already selected (``resume_granted``) never asks for another Resume. ``fences`` maps each root to
    its budget/owner latch as the caller observed the queue. Reads hot control facts (and a retried
    root's lineage), never task history.
    """
    task_id = str(row.get("id") or "")
    root_id = str(row.get("root_task_id") or task_id)
    pausing = row_pausing(drive_root, row, task_id)
    interrupted = False
    if pausing is not False:
        phase = "unknown" if pausing is None else "budget_pausing"
    elif running:  # its stack parked warm under a settled Pause, or it runs
        # The fence stays closed from an exact Resume's grant until the resumed attempt consumes it: an attempt holding
        # that grant prepares to continue (a moved Presence turn's carrier takes its conversation first), parked by
        # nothing and never asking for another Resume.
        phase = (("preparing" if resume_handed_over(drive_root, row) else "budget_paused")
                 if owner_fence_state(drive_root, row, task_id) == "paused" else "running")
    else:
        from supervisor.queue_transitions import budget_pause_fact

        # #322 (P1): a budget-paused member must not masquerade as "queued": nothing will dispatch
        # it until an explicit resume.
        phase = "budget_paused" if budget_pause_fact(row, fences) or archive_source_state(row) else "queued"
    if not running and phase in {"budget_paused", "budget_pausing"}:
        # An interrupted owner Resume leaves the member parked; only that existing Resume continues it.
        interrupted = interrupted_owner_resume(drive_root, row, task_id)
        phase = "unknown" if interrupted is None else "budget_paused" if interrupted else phase
    view = (parked_stop_view(drive_root, row, task_id, {} if interrupted else fences.get(root_id) or {},
                             owner_resumed=interrupted is True)
            if phase in {"budget_paused", "budget_pausing"} else {})
    return {"phase": phase, "view": view, "owner_resumed": interrupted is True}


def restored_row_class(drive_root: Any, row: dict, fences: dict) -> str:
    """What a restored queue row needs, read as the work projection reads it (``queue_control``): ``paused`` (an
    owner, money or authority pause stands), ``resume`` (another stop or a refusal holds it until a Resume),
    ``continues`` (only admission or a wait stands before it), ``not_starting`` (its Project hold promises no start:
    ``project_admission.HOLD_LABELS``, its host is retrying the write of its outcome, or it is an Evolution cycle that a
    Python package preserves but cannot resume; it needs the source checkout), ``expired``
    (stopped past its hard deadline: Resume refuses, Close or the deadline reaper ends it) or ``unknown`` (a fact it
    needs is unreadable, or the update that stopped its sleep has yet to be confirmed)."""
    from ouroboros.project_admission import HOLD_LABELS, project_hold_fact
    from supervisor.evolution_lifecycle import waits_for_checkout
    from supervisor.restart_returns import awaited_update

    control = queue_control(drive_root, row, fences)
    if control["phase"] == "unknown":
        return "unknown"
    if control["phase"] == "queued" or control["view"].get("waiting"):
        # Only the result write is retried, or no worker here takes it.
        if isinstance(row.get("_terminalization_retry"), dict) or waits_for_checkout(row):
            return "not_starting"
        if project_hold_fact(row).get("reason") in HOLD_LABELS:
            return "not_starting"
        return "unknown" if awaited_update(row) else "continues"
    cause = (control["view"].get("stop") or {}).get("cause")
    if (deadline := task_deadline(row)) is not None and deadline <= datetime.now(timezone.utc):
        return "expired"
    if cause in {"pause", "money", "authority"}:
        return "paused"
    return "not_starting" if waits_for_checkout(row) else "resume"


def restored_rows_text(drive_root: Any, pending: Any, fences: dict) -> str:
    """English wording of the restored-queue parts, independent of the installation language."""
    return " ".join(part["template"].format(**part["values"]) for part in restored_rows_parts(drive_root, pending, fences))


def restored_rows_parts(drive_root: Any, pending: Any, fences: dict) -> list[dict]:
    """What the rows of a restored queue need now, for the startup notice: ``Continuing by themselves: 2; waiting for
    Resume: 19; still paused: 5.`` Empty when there is no row, a row is ``unknown`` or the reading fails: the notice
    then keeps its count alone, never a guessed class. The rows' control facts are read as the work projection reads
    them, in one short transaction per store (``store_hot_facts.snapshot``): a store that cannot answer leaves its
    rows unknown without a wait per row, on the thread that starts the supervisor."""
    from ouroboros.store_hot_facts import snapshot

    try:
        rows, fences, requests = [row for row in list(pending or ()) if isinstance(row, dict)], dict(fences), []
        for row in rows:
            root, task_id = row.get("budget_drive_root") or drive_root, str(row.get("id") or "")
            root_id = str(row.get("root_task_id") or task_id)
            requests.extend(((drive_root, task_id), (root, task_id), (root, root_id)))
        with snapshot(requests):
            classes = [restored_row_class(drive_root, row, fences) for row in rows]
    except Exception:
        log.warning("Restored queue rows were not classified; the startup notice keeps its count alone", exc_info=True)
        return []
    if "unknown" in classes:
        return []
    words = {"continues": "continuing by themselves", "not_starting": "not starting by themselves",
             "resume": "waiting for Resume", "paused": "still paused", "expired": "deadline expired"}
    parts = []
    for key, label in words.items():
        if count := classes.count(key):
            parts.append({"template": (label if parts else label[0].upper() + label[1:]) + ": {n};",
                          "values": {"n": count}})
    if parts:
        parts[-1]["template"] = parts[-1]["template"][:-1] + "."
    return parts


# What makes a stop the same stop: its own records, never an amount, a result or a time read now. A stop declared anew
# records its occurrence, so two restarts with a release between them are two stops in the same words: a fence or pause
# its id, a saved or restart hold ``held_at`` (the door matrix keeps a standing hold's, ``declare_stop``), and a member's
# money marker, with neither, ``paused_at`` (``_identity_facts``; a settling fence restamps its own, so only there).
_IDENTITY_KEYS = ("cause", "scope", "ui_code", "reason", "release", "fence_id", "pause_id", "pause_generation",
                  "grant_id", "root_grant_id", "root_resume_generation", "held_at")


def _tree_basis(drive_root: Any, task: dict) -> dict | None:
    """The tree root's resume basis (``events_budget.resume_basis``), or None when it cannot be read."""
    from ouroboros.budget_pause import budget_pause_row
    from ouroboros.cancel_intents import _validated_single_cancel_target
    from ouroboros.owner_pause import read_fence
    from supervisor.events_budget import resume_basis

    root_id = str(task.get("root_task_id") or task.get("id") or "")
    root = pathlib.Path(task.get("budget_drive_root") or drive_root)
    try:
        actor = _validated_single_cancel_target(root, root_id)
        return resume_basis(actor, budget_pause_row(root, actor), read_fence(root, root_id))
    except Exception:
        return None


def _identity_facts(record: Any) -> dict:
    record = record if isinstance(record, dict) else {}
    facts = {key: record[key] for key in _IDENTITY_KEYS if record.get(key) not in (None, "")}
    if record.get("paused_at") and not facts.keys() & {"fence_id", "pause_id", "held_at"}:
        facts["paused_at"] = record["paused_at"]
    return facts


def _stop_identity(task: dict, stop: dict, tree: dict | None) -> str:
    """Changes with the attempt, the stop's records and the tree root's resume basis: a root resumed after a
    newer money Pause or owner Pause asks again for each child it selects (``hold_root_resume_descendants``).
    An unreadable basis is one stable ``unreadable`` token, said beside the stop (``resume_basis``): a
    deliberate wait on it stays, and the real basis, once read again, is new."""
    shape = {"task": str(task.get("id") or ""), "attempt": int(task.get("_attempt") or 1),
             "tree": tree if tree is not None else "unreadable", **_identity_facts(stop),
             "member": _identity_facts(stop.get("member_stop"))}
    return hashlib.sha256(json.dumps(shape, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def panic_hold_id(task: dict | None) -> str:
    """Address a queue member's particular Panic hold, never a hint from activity or history."""
    hold = hold_fact(task) or {}
    if not (task and task.get("id") and hold.get("held_at") and record_policy(hold)["cause"] == "panic"):
        return ""
    return _stop_identity(task, hold, None)


def task_current_stop(drive_root: Any, snapshot: dict, task_id: str) -> dict:
    """``current_stop`` beside a queued or parked task's status, read as the census reads its row.

    ``{}`` while nothing but capacity or admission stands before it, while it runs, or while it only waits
    (a sleep, earlier writers settling: waits are not stops). Otherwise ``state`` is ``held`` (a stop keeps
    it from running), ``pausing`` (a stop settles it while it still runs) or ``unknown`` (a fact the reading
    needs is unreadable: neither held nor runnable). ``release`` says who may release it: ``mind`` (a
    Resume request, which still checks money, Stop, time and the root's authority), ``owner`` or ``none``. The
    request door belongs to the reader (``stop_for_reader``). A stop read from a stale queue snapshot says
    so (``queue_freshness``) and offers no door: the row may already have changed. When the root's resume
    basis cannot be read, the stop stands as read and says so (``resume_basis: unreadable``): its identity
    then cannot tell a newer root Pause from the one already shown, until the basis reads again.
    """
    for lane in ("running", "pending"):
        outer = next((row for row in snapshot.get(lane) or () if isinstance(row, dict)
                      and str(row.get("id") or row.get("task_id") or "") == task_id), None)
        if outer is not None:
            break
    else:
        return {}
    running = lane == "running"
    task = {**(outer.get("task") if isinstance(outer.get("task"), dict) else {}), "id": task_id}
    if running:
        task["_attempt"] = int(outer.get("attempt") or task.get("_attempt") or 1)
    fences = {str(fence.get("root_task_id") or ""): fence for fence in snapshot.get("budget_root_fences") or ()
              if isinstance(fence, dict)}
    try:
        control = queue_control(drive_root, task, fences, running=running)
    except Exception:
        control = {"phase": "unknown", "view": {}}
    if control["phase"] == "unknown":
        shape = json.dumps({"task": task_id, "attempt": int(task.get("_attempt") or 1), "unknown": True})
        return {"state": "unknown", "reason": "control_unreadable",
                "identity": hashlib.sha256(shape.encode("utf-8")).hexdigest()[:16]}
    view = control["view"]
    if control["phase"] not in {"budget_paused", "budget_pausing"} or view.get("waiting"):
        return {}
    from ouroboros.task_status import queue_snapshot_observation
    from supervisor.owner_pause_control import warm_paused_member

    stop, reason = view.get("stop") or {}, view.get("reason") or {}
    live = running and control["phase"] == "budget_pausing" and not warm_paused_member(outer)
    tree = _tree_basis(drive_root, task)
    from ouroboros.parked_deadline import expired_park
    expired = not live and expired_park(task)  # warm or queued, bound or held: Resume refuses past it
    fresh = queue_snapshot_observation(snapshot)["fresh"]
    retry = (_app_stop_reader_dispatch(snapshot, task, tree)
             if fresh and not live and not expired and not running and stop.get("scope") == "member"
             and stop.get("cause") == "app_stop" else "")
    return {"state": "pausing" if live else "held",
            "cause": stop.get("cause") or ("refusal" if view.get("refusal") else "unknown"),
            "scope": stop.get("scope") or "member", "code": reason.get("code"), "text": reason.get("text"),
            **({"grant_id": view["refusal"]["grant_id"]} if reason.get("code") in _WITHDRAWAL_TEXT
               and view.get("refusal", {}).get("grant_id") else {}),
            "release": "owner" if view.get("release") == "owner" else "mind" if view.get("resumable") else "none",
            **({"deadline_expired": True, "release": "none"} if expired else {}),
            **{key: reason[key] for key in ("since", "by") if reason.get(key)},
            **({} if fresh else {"queue_freshness": "stale"}),
            **({} if tree is not None else {"resume_basis": "unreadable"}),
            **({"retry_request_dispatch": retry} if retry else {}),
            "identity": _stop_identity(task, stop, tree)}


def _app_stop_reader_dispatch(snapshot: dict, task: dict, tree: dict | None) -> str:
    """An observation key for the live root retry's wait hint; does not authorize a Resume."""
    actor, root_id = (tree or {}).get("actor_id"), task.get("root_task_id")
    if not actor or actor == root_id:
        return ""
    from ouroboros.conversation_lease import task_handoff
    from supervisor.worker_owner_wait import child_resume_dispatch_matches

    if not app_stop_child_hold(task, root_id):
        return ""
    meta = next((row for row in snapshot.get("running") or () if isinstance(row, dict) and row.get("id") == actor), {})
    phase = task_handoff(meta.get("task"))
    if not child_resume_dispatch_matches({**meta, "phase_generation": phase}, phase):
        return ""
    return _resume_reader_key(actor, phase)


def _resume_reader_key(task_id: str, phase: str) -> str:
    return hashlib.sha256(f"{task_id}:{phase}".encode()).hexdigest()[:16]


def door_holders(task: dict) -> set:
    """Who may request a member stop's release (``resume_child_task``): the task's root or direct parent (Q9)."""
    task_id = str(task.get("task_id") or task.get("id") or "")
    return {str(task.get(key) or "") for key in ("root_task_id", "parent_task_id")} - {"", task_id}


def stop_for_reader(stop: dict, task: dict, reader_id: str, *, reader_dispatch: dict | None = None) -> dict:
    """``current_stop`` as one reader may act on it: a held member stop the mind may release names its
    request door, ``resume_child_task``, for its parent/root or the root retry holding its dispatch copy
    after an app stop. The hint grants nothing; the supervisor rechecks the request."""
    if not isinstance(stop, dict) or not stop:
        return {}
    stop = dict(stop)
    retry_key = stop.pop("retry_request_dispatch", "")
    if (reader_id and stop.get("state") == "held" and stop.get("scope") == "member" and stop.get("release") == "mind"
            and not stop.get("queue_freshness")):
        if str(reader_id or "") in door_holders(task):
            return {**stop, "door": "resume_child_task"}
        from ouroboros.conversation_lease import task_handoff
        if (retry_key and (phase := task_handoff(reader_dispatch)) and reader_dispatch.get("id") == reader_id
                and retry_key == _resume_reader_key(reader_id, phase)):
            return {**stop, "door": "resume_child_task"}
    return stop


def release_refusal(stop: dict | None, actor: dict | None) -> dict | None:
    """Release permission, not readiness. An unbound call is not the owner's door; after Panic a mind's call passes
    only on my human's own action the host verified for it (``control_actor.panic_release``)."""
    from ouroboros.control_actor import panic_release_bound

    stop, actor = stop or {}, actor or {}
    if stop.get("release") == "owner" and actor.get("actor") != "owner" and not panic_release_bound():
        return {"ok": False, "error": "panic_requires_owner_resume"}
    if stop.get("release") == "none":
        return {"ok": False, "error": "stop_not_resumable"}
    return release_refusal(stop["member_stop"], actor) if stop.get("member_stop") else None


def provisional_warm_hold(task: dict | None) -> bool:
    """The current stop of a warm sleep whose withdrawn grant still needs verification."""
    pause = (task or {}).get("_budget_pause")
    return bool(isinstance(pause, dict) and (identity := pause.get("provisional_hold_id"))
                and saved_warm_sleep(pause) and (hold := hold_fact(task))
                and retains_direct_wait(hold.get("reason")) and identity == _stop_identity(task, hold, None))


def mark_provisional_warm_hold(task: dict, handoff: dict) -> None:
    """Bind an unread withdrawal to the stop the queue could restore, including a legacy fallback."""
    pause, hold = task["_budget_pause"], hold_fact(task)
    pause["provisional_hold_id"] = _stop_identity(task, hold, None)
    pause["provisional_grant"] = {k: handoff.get(k) for k in (
        "pause_id", "pause_generation", "grant_id", "grant_generation")}
    if not handoff.get("released_hold") and record_policy(hold).get("door") == "owner_restart":
        pause["provisional_grant"]["restart"] = hold  # legacy fallback from this boot


def door_can_replace(task: dict, reason: str) -> bool:
    """Panic and owner Restart hold automatically returning technical pauses and sleeps.
    Existing holds follow their door policy. Exact money and owner pauses keep their own rule.
    """
    prior = hold_fact(task)
    if prior:
        if reason_policy(reason)["cause"] == "panic" and provisional_warm_hold(task):
            return True  # a new Panic or the one proved by the saved grant outranks a provisional rollback
        return bool(record_policy(prior).get("door_replaceable")
                    and reason_policy(reason).get("replaces_door", True))
    if reason in {"owner_restart_hold", "panic_hold"} and (pause_marker(task) or {}).get("reason") == "authority":
        task = {k: v for k, v in task.items() if k != "_budget_pause"}
    return not current_stop(task)


def writer_wait(task: dict | None) -> bool:
    return record_policy(hold_fact(task)).get("wait_for") == "continuation_writers"


def held_for_release(task: dict | None) -> bool:
    """Its own explicit stop that only a Resume or the owner releases; never a wait or a refusal."""
    hold = hold_fact(task)
    policy = record_policy(hold)
    return bool(hold) and policy["cause"] != "wait" and policy["release"] in {"resume", "owner"}


_POINTS = ("_budget_pause", "_owner_wait_resume", "_working_recovery", "_budget_pause_resume", SELECTION_KEY)


def continuation_refusal(task: dict | None) -> dict:
    """Read a point's refusal, including the old shape until boot normalization."""
    task = task if isinstance(task, dict) else {}
    for key in _POINTS:
        point = task.get(key)
        if isinstance(point, dict) and isinstance(point.get("refusal"), dict):
            return point["refusal"]
    hold = task.get("_budget_pause_hold")
    if isinstance(hold, dict) and hold and record_policy(hold)["cause"] == "refusal":
        return {**hold, **record_policy(hold)}
    if task.get("_continuation_prepared"):
        return {"reason": "continuation_publication_unconfirmed"}
    if task.get("_owner_hold"):
        return {"reason": "_owner_hold"}
    return {}


def clear_refusal(task: dict) -> None:
    for key in _POINTS:
        point = task.get(key)
        if isinstance(point, dict) and "refusal" in point:
            task[key] = {k: v for k, v in point.items() if k != "refusal"}
            if not task[key]:
                task.pop(key)
    if isinstance(task.get("_budget_pause_hold"), dict) and hold_fact(task) is None:
        task.pop("_budget_pause_hold")


def selection_record(task: dict) -> dict:
    """Selection can release a hold, repair a point, or select an orphaned owner marker."""
    record = hold_fact(task) or continuation_refusal(task)
    if record:
        return record
    stop = current_stop(task)
    return stop if stop.get("cause") == "awaiting_selection" else {}


def refuse_continuation(task: dict, record: dict) -> dict:
    """Retain the refusal on existing custody, preserving any current decision.

    With no surviving source, the pause locator carries only the refusal's
    identities. That is not an exact pause and cannot re-arm a spent grant."""
    refusal = {**record, **REFUSAL_FACTS.get(record["reason"], {})}
    refusal.pop("release", None)
    for key in _POINTS[:3]:
        if isinstance(task.get(key), dict):
            task[key] = {**task[key], "refusal": refusal}
            if key == "_budget_pause" and refusal["reason"] in _WITHDRAWAL_TEXT:
                # Only a fresh Resume can retire the grant for which this queue row no longer has a handoff.
                task[key].update(_manual_return_fields(task[key], refusal["reason"]))
            break
    else:
        key = SELECTION_KEY if isinstance(task.get(SELECTION_KEY), dict) else "_budget_pause"
        task[key] = {**(task.get(key) or {}), "refusal": refusal}
    task.pop("_budget_pause_resume", None)  # the refused grant is not executable
    return refusal


def declare_stop(task: dict, record: dict, *, verified_rollback: bool = False) -> dict:
    """Write a decision or a point refusal. The door matrix protects confirmed stops.

    Explicit Pause releases its authorized prior decision under the queue lock.
    Other producers cannot silently erase it while publishing custody facts.
    An application stop keeps the selection it replaces in the recovery custody it
    holds (``interrupted_selection``); every other stop supersedes the one kept there.
    """
    policy = record_policy(record)
    if policy["cause"] == "refusal":
        return refuse_continuation(task, record)
    prior = hold_fact(task)
    door = policy["cause"] in {"app_stop", "panic"}
    pending = door and provisional_warm_hold(task)
    if pending and verified_rollback:
        # The verified grant owns the rollback. A Restart since withdrawal still applies, even
        # if the provisional stop was too strong for that Restart to replace at the time.
        restart = (task["_budget_pause"].get("provisional_grant") or {}).get("restart")
        if restart and policy["cause"] == "app_stop":
            record = restart
        if record == prior:
            record = prior
    else:
        if pending and policy.get("door") == "owner_restart":
            task["_budget_pause"].setdefault("provisional_grant", {}).setdefault("restart", record)
        if door and not door_can_replace(task, record["reason"]) or prior and not door:
            return prior or current_stop(task)
    task.pop("_budget_pause_resume", None)
    selection, recovery = task.pop(SELECTION_KEY, None), task.get("_working_recovery")
    if isinstance(recovery, dict) and (policy["cause"] == "app_stop" or is_saved_work_hold(record)):
        if isinstance(selection, dict) and recovery.get("source_task_id") == task.get("id"):
            task["_working_recovery"] = {**recovery, INTERRUPTED_SELECTION: {
                **selection, "source_task_id": recovery["source_task_id"], "from_attempt": recovery.get("from_attempt")}}
    elif isinstance(recovery, dict) and INTERRUPTED_SELECTION in recovery:
        task["_working_recovery"] = {key: value for key, value in recovery.items() if key != INTERRUPTED_SELECTION}
    task["_budget_pause_hold"] = record
    if pending and not verified_rollback and policy["cause"] == "app_stop":
        task["_budget_pause"]["provisional_hold_id"] = _stop_identity(task, record, None)
    elif isinstance(pause := task.get("_budget_pause"), dict) and "provisional_hold_id" in pause:
        task["_budget_pause"] = {k: v for k, v in pause.items() if k not in {"provisional_hold_id", "provisional_grant"}}
    return record


def interrupted_selection(task: dict | None) -> dict:
    """The selection an application stop interrupted (``declare_stop``) while the row's recovery custody still holds
    that same source, task and attempt; ``{}`` otherwise. History of a Resume, never a door or a dispatch carrier."""
    task = task if isinstance(task, dict) else {}
    recovery = task.get("_working_recovery") if isinstance(task.get("_working_recovery"), dict) else {}
    kept = recovery.get(INTERRUPTED_SELECTION)
    if not (isinstance(kept, dict) and kept.get("source_task_id") == recovery.get("source_task_id") == task.get("id")
            and kept.get("from_attempt") == recovery.get("from_attempt")):
        return {}
    return kept


def stop_record(reason: str, *, held_at: str, detail: str = "", by: dict | None = None,
                binding: dict | None = None) -> dict:
    """Build the current hold without conflating its name and the actor's text."""
    record = {**(binding or {}), "reason": reason}
    return {**record, "release": record_policy(record)["release"],
            "by": dict(by) if by else {"actor": "host", "task_id": "", "text": "", "at": held_at},
            "held_at": held_at, "detail": str(detail or "")[:300]}


def direct_selection(grant: dict) -> bool:
    """The direct Resume door, independent of its author. Older grants named the door in selected_by."""
    return grant.get("selection_door") == "direct" or grant.get("selected_by") == "owner"


def resume_selection(binding: dict, *, selected_by: str, selected_at: str, by: dict) -> dict:
    """Copy identities only. ``selected_by`` is the Q9 door, ``by`` its attribution."""
    return {**{key: binding[key] for key in SELECTION_BINDING if key in binding},
            "selected_by": selected_by, "selected_at": selected_at, "by": dict(by)}


def retain_consumed_selection(task: dict, pause_row: dict) -> bool:
    """Retire a matching spent handoff, keeping the root's selection, never its stop.

    Local lineage alone decides whether this row can lend: reciprocal retry
    authority is still read by dispatch. A member's spent handoff creates no
    replacement dispatch carrier. A current hold is never replaced.
    """
    from ouroboros.task_results import resolve_task_lineage

    handoff = task.get("_budget_pause_resume") if isinstance(task.get("_budget_pause_resume"), dict) else {}
    grant = pause_row.get("grant") if isinstance(pause_row.get("grant"), dict) else {}
    if not (handoff.get("authority") == "explicit_resume" and grant.get("authority") == "explicit_resume"
            and pause_row.get("state") == "resumed" and grant.get("consumed_at")
            and not grant.get("revoked_at") and grant.get("grant_id")
            and handoff.get("grant_id") == grant["grant_id"]
            and handoff.get("pause_id") == pause_row.get("pause_id")
            and handoff.get("source_ref") == pause_row.get("source_ref")
            and handoff.get("grant_generation") == grant.get("generation")
            and not isinstance(task.get("_budget_pause_hold"), dict)):
        return False
    lineage = resolve_task_lineage(task.get("id"), **{key: task.get(key) for key in (
        "metadata", "root_task_id", "parent_task_id", "delegation_role", "original_task_id", "timeout_retry_from")})
    if lineage["parent_task_id"] and lineage["root_task_id"] != lineage["task_id"]:
        task.pop(SELECTION_KEY, None)
        return False
    task[SELECTION_KEY] = resume_selection(
        {**grant, "root_task_id": str(task.get("root_task_id") or task.get("id") or ""),
         "grant_generation": int(grant["generation"]), "fence_id": str(grant.get("root_fence_id") or "")},
        selected_by=str(grant.get("selected_by") or "owner"),
        selected_at=str(grant.get("granted_at") or ""), by=grant.get("by") or {})
    return True


def tool_handoff_words(block: dict) -> str:
    """One held tool call in the owner's words (``tool_custody.tool_handoff_reason``); the web mirrors them."""
    tid, tool = block.get("task_id", ""), block.get("tool") or "tool"
    effects = " and ".join(block.get("effects") or ()) or "outside effect"
    verb = "are" if len(block.get("effects") or ()) > 1 else "is"
    return {"local_call_live": f"the {tool} call of task {tid} is in a live worker: still running, "
                               "or its finished result is not recorded yet",
            "local_completion_unknown": f"it is unknown whether the {tool} call of task {tid} finished: "
                                        "its worker cannot be proven ended",
            "owner_ended_effect_unknown": f"the {tool} call of task {tid} ended with its worker; "
                                          f"the outcome of its {effects} is unknown",
            "returned_effect_unconfirmed": f"the {tool} call of task {tid} returned; its {effects} "
                                           f"{verb} not confirmed"}.get(str(block.get("reason") or ""),
                                                                  f"a {tool} call of task {tid} is held")


def model_handoff_words(block: dict) -> str:
    """One held model answer receiver (``local_custody_repair.receiver_reason``); the web mirrors them."""
    tid = block.get("task_id", "")
    return {"local_call_live": f"a model answer for task {tid} is awaited by a live worker",
            "local_completion_unknown": f"it is unknown whether the model answer receiver of task {tid} ended: "
                                        "its worker cannot be proven ended"}.get(
                                            str(block.get("reason") or ""), "a model request has no recorded result")


def acceptable_unknown(blockers) -> list:
    """Offer a decision only when every blocker has an addressed, acceptable unknown outcome."""
    from ouroboros.local_custody_repair import ACCEPTABLE_UNKNOWN

    ids = []
    for b in blockers or ():
        if not isinstance(b, dict):
            return []
        if b.get("kind") == "delegated_run" and not b.get("run_id") and b.get("stop_outcome") == "pending_invocation_unbound":
            key = b.get("choice_id")
        elif b.get("kind") in {"tool_handoff", "model_handoff", "merge_operation"} and b.get("reason") in ACCEPTABLE_UNKNOWN:
            key = b.get("operation_id") or b.get("attempt_id") or b.get("receipt_id")
        else:
            return []
        if not key:
            return []
        ids.append(str(key))
    return list(dict.fromkeys(ids))


def unsafe_replay_response(observation: dict) -> dict:
    """Keep the no-replay action; a positively refused handoff can name its exact cause."""
    basis = observation.get("refusal_basis")
    error = basis if basis == "lifetime_exhausted" else observation["unsafe_error"]
    return {"ok": False, "error": error, "action": "cancel_or_new_run",
            **({"refusal_basis": basis} if basis else {})}


def _before_selection_wait(task: dict) -> dict:
    """A copy of the row without its wait for a Resume's choice (``awaiting_selection``): the Pause that wait replaced
    is its stop again. An accepted Resume, the row's own or its root's, puts that wait there."""
    row = dict(task)
    if record_policy(row.get("_budget_pause_hold"))["cause"] == "awaiting_selection":
        if marker := row.pop("_budget_pause_hold").get("replaced_fence_pause"):
            row.setdefault("_budget_pause", marker)
    return row


def same_selection(seen: Any, now: Any, selected_by: str) -> bool:
    """Whether two readings of a held row's authority (``events_budget._held_selection_authority``) name the same stop.
    A Pause counts by its presses, never by what it writes while it settles. A member's direct choice borrows nothing
    from its root and takes the root's grant as it stands when recorded, so what a root's Resume writes meanwhile is no
    change of it: the grant and its ``budget`` basis, the binding in the member's waiting records (a hold may get its
    first ``root_resume_basis`` then), the wait for a choice it leaves a member in place of the money latch it lifts.
    That latch may end, not give way to a new one; a newer owner Pause still shows in the live basis. A stop of the
    root's own work alone holds no member's direct choice, so it is not compared. A model's selection, the host's
    release and the root's own row compare whole."""
    from ouroboros.owner_pause import pause_identity

    direct = not selected_by and bool(seen and now) and not now["root_actor"]

    def latches(authority):  # another member parking under a standing latch only moves its date
        return {latch.get("fence_id") for latch in authority["fences"].values()}

    def compared(authority):
        if not authority:
            return authority
        authority = {**authority, "owner_fence": authority["owner_fence"] and pause_identity(authority["owner_fence"])}
        if not direct:
            return authority
        row = _before_selection_wait(authority["task"])
        for key in ("_budget_pause_hold", SELECTION_KEY, "_budget_pause_resume"):
            if isinstance(row.get(key), dict):
                row[key] = {name: fact for name, fact in row[key].items() if name not in ROOT_BINDING}
        return {**authority, "task": row, "fences": {}, "root_grant": {},
                "root_resume_basis": {**authority["root_resume_basis"], "budget": {}}}

    return compared(seen) == compared(now) and (not direct or latches(now) <= latches(seen))


RESUME_REFUSED_PREFIX = "Resume refused: "
_RESUME_CONTROL_WORDS = {
    "panic_requires_owner_resume": "Only the owner can release a Panic hold.",
    "installation_panic_pending": "Panic is still in effect for this installation. No work was resumed.",
    "panic_selection_changed": "The selected Panic hold changed or is no longer current. Read the list again.",
    "selection_owner_held": "A separate stop still holds this task. This selection does not release it.",
    "selection_authority_unavailable": "The current stop or permission to resume could not be verified. Try again later.",
    "selection_authority_changed": "This request could not be verified against the task's current state. "
                                   "Check the task again and use the options it shows now.",
    "task_not_pending": "it is not in the queue now. Check its current state, and use Continue if its card offers it.",
    "resume_already_granted": "it already has a Resume. Check its current state.",
    "task_not_budget_paused": "it has no pause that Resume can lift now. Check its current state.",
    "update_in_progress": "An update is in progress; press Resume after the restart.",
    "evolution_packaged_body": "This installation runs from a Python package, where Evolution cannot run. This cycle "
                               "stays saved. Start Ouroboros from its source checkout and press Resume there.",
    "root_still_paused": STOP_TEXT["awaiting_selection"] + ". If the main task is paused, use Resume on it first; "
                         "if it is already starting, try again once it works.",
    "root_resume_grant_missing": "The helper is still paused.",
    "child_resume_request_stale": "This Resume request is no longer current. The helper was not resumed.",
}
_RESUME_CONTROL_WORDS.update(  # one stop or Pause that could not be read, one that has changed since it was looked at
    dict.fromkeys(("selection_observation_unavailable", "owner_pause_custody_unreadable"),
                  _RESUME_CONTROL_WORDS["selection_authority_unavailable"])
    | dict.fromkeys(("selection_observation_required", "custody_observation_required"),
                    _RESUME_CONTROL_WORDS["selection_authority_changed"]))
_ROOT_RESUME_ACTION_TEXT = {
    "resume_root_first": " Use Resume on the main task first.",
    "resume_child_directly": " Use Resume on the helper's card if it is available.",
}


def fixed_resume_refusal_sources() -> frozenset[str]:
    """Closed text for the response and its history projection; never include per-attempt blockers or labels."""
    from ouroboros.pause_notices import AUTHORITY_WAIT_TEXTS, MONTH_REFUSAL_WORDS, RESUME_REFUSAL_WORDS

    sources = frozenset((*_RESUME_CONTROL_WORDS.values(), *RESUME_REFUSAL_WORDS.values(), *MONTH_REFUSAL_WORDS.values(),
                         *AUTHORITY_WAIT_TEXTS, *_REFUSAL_TEXT.values(), STOP_TEXT["held"],
                         STOP_TEXT["start_unconfirmed"], STOP_TEXT["awaiting_selection"], APP_STOP_LIFETIME_DETAIL,
                         *(_RESUME_CONTROL_WORDS["root_resume_grant_missing"] + suffix
                           for suffix in _ROOT_RESUME_ACTION_TEXT.values())))
    return sources.union(RESUME_REFUSED_PREFIX + text for text in sources)


def resume_outcome(outcome: dict) -> dict:
    """Ordinary words beside typed refusals, shared by HTTP and both mind doors; an accepted Resume also names
    the Project hold it leaves and the damaged records its Pause did not wait for (``membership_gaps``), and a
    Resume refused as not paused names the Project hold that keeps it queued instead."""
    from ouroboros.launch_custody import PROCESS_EXIT_UNCONFIRMED
    from ouroboros.project_admission import hold_after_resume

    hold = outcome.get("project_admission_hold")
    if held := hold_after_resume(hold):  # its words ride beside its label, said whole by every door
        outcome = {**outcome, "project_admission_hold": {**hold, "explanation": held.strip()}}
    if outcome.get("ok"):
        from ouroboros.pause_notices import gap_words
        words = held + gap_words(outcome.get("membership_gaps"))
        return {**outcome, "message": "Resume accepted." + words} if words else outcome
    if held and outcome.get("error") == "task_not_budget_paused":  # the code stays; the words name what holds it
        return {**outcome, "message": RESUME_REFUSED_PREFIX + _RESUME_CONTROL_WORDS[outcome["error"]] + held}
    if outcome.get("runs") and not outcome.get("blockers"):
        outcome = {**outcome, "blockers": [{"kind": "delegated_run", **run} for run in outcome["runs"]]}
    error = str(outcome.get("error") or "")
    from ouroboros.pause_notices import MONTH_REFUSAL_WORDS, RESUME_REFUSAL_WORDS, authority_wait_text
    from ouroboros.settings_setup_contract import budget_month
    phrases = {**_RESUME_CONTROL_WORDS, **RESUME_REFUSAL_WORDS, **(MONTH_REFUSAL_WORDS if budget_month() else {})}
    if error == outcome.get("refusal_basis") == "lifetime_exhausted":
        phrases[error] = APP_STOP_LIFETIME_DETAIL
    if error == "root_resume_grant_missing":
        phrases[error] += _ROOT_RESUME_ACTION_TEXT.get(outcome.get("action"), "")
    if error in {"billing_authority_unavailable", "billing_authority_unreadable", "control_authority_unreadable"} and (
            cause := authority_wait_text(outcome.get("cause"))):
        phrases[error] = cause
    refusal = _refusal_code(error, outcome.get("refusal_basis"))
    if refusal != "held" or error.startswith("restore_refused:"):
        phrases[error] = STOP_TEXT[refusal]
    words = []
    for block in outcome.get("blockers") or ():
        kind, tid = block.get("kind"), block.get("task_id", "")
        if kind == "delegated_run":
            run = block.get("run_id") or block.get("invocation_id") or ""
            words.append(f"delegated run {run} is running" if block.get("state") == "running" else
                         f"delegated run {run} ended and awaits collection" if block.get("state") == "terminal" else
                         f"start {run} of task {tid} has an unknown outcome and may still be working or spending money"
                         if block.get("choice_id") else "a delegated start has an unknown outcome (no run was recorded)"
                         if block.get("stop_outcome") == "pending_invocation_unbound" else
                         f"delegated run {run}: its stop is requested, not confirmed"
                         if block.get("state") == "stop_requested" else
                         f"delegated run {run}: its outcome is unknown")
            continue
        if kind in {"tool_handoff", "model_handoff"}:
            words.append(tool_handoff_words(block) if kind == "tool_handoff" else model_handoff_words(block))
            continue
        if kind == "merge_operation":  # ``merge_receipts.held_receipts``; the web mirrors these words
            words.append({"merge_effect_unknown": f"the outcome of a merge request of task {tid} is unknown",
                          "merge_queued": f"a merge of task {tid} is queued on GitHub"}.get(
                              str(block.get("reason") or ""), f"a merge of task {tid} is not settled"))
            continue
        words.append({"running_member": f"task {tid} is still running",
                      "dispatchable_member": f"task {tid} is queued to run",
                      "process_exit_unconfirmed": PROCESS_EXIT_UNCONFIRMED,
                      "process_custody_unreadable": "its custody record could not be read",
                      "owned_process": f"a process of task {tid} is still alive",
                      "workspace_executor": f"a workspace process of task {tid} is not settled"}.get(
                          kind, str(kind or "unknown").replace("_", " ")))
    accept = [] if outcome.get("selection_scope_mismatch") else acceptable_unknown(outcome.get("blockers"))
    return {**outcome, **({"acceptable_unknown": accept} if accept else {}), "message": RESUME_REFUSED_PREFIX + (
        "; ".join(dict.fromkeys(words)) if words else phrases.get(error, error.replace("_", " ")))}


# --- The task's latest Resume attempt: one dated answer on its own record (#2380, #2411) -------------------

ATTEMPT_KEY = "resume_attempt"
# Who asked, as the door bound it: the owner's own door (``control_actor.owner_door``), a mind's control call, or
# neither (the host's own release of a Continue's writer wait, ``continuation_admission.release_settled_continuations``,
# whose ``host_control`` unbinds both wherever a door's call reaches it).
ATTEMPT_ACTORS = ("owner", "ouroboros", "host")


def control_identity(view: Any, hold: Any = None) -> dict:
    """What makes the control holding a task the same one for every reader: the own records (``_IDENTITY_KEYS``, its
    occurrence among them) of its outermost current stop (``stop_presentation``'s ``view``), else of the wait or refusal
    its row keeps. Never an amount, a result or a time read now; ``{}`` names no control."""
    view = view if isinstance(view, dict) else {}
    stop = view.get("stop") if isinstance(view.get("stop"), dict) else {}
    if stop:
        return _identity_facts(stop)
    for record in (hold, view.get("refusal")):
        if isinstance(record, dict) and record:
            return _identity_facts({**record, **record_policy(record)})
    return {}


def _instant(value: Any) -> float | None:
    """Epoch seconds of an ISO instant (UTC when it names no zone) or of epoch seconds; None for anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)) or value == "":
        return None
    if not isinstance(value, str):
        return float(value)
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).timestamp()


def attempt_record(outcome: dict, *, at: str, answered_at: str, by: dict, control: dict, selected_by: str = "") -> dict:
    """One Resume attempt as a dated fact: when it was asked (``at``, its order) and answered, who asked, the control it
    answered about (``control_identity`` when it was asked) and the door's whole answer (``answer``) except the held
    calls an owner may go on past (``acceptable_unknown``, derived from its blockers): no later reader accepts them
    from history. It grants, refuses, holds and re-arms nothing."""
    return {"at": at, "answered_at": answered_at, "by": dict(by), "control": dict(control),
            "ok": bool(outcome.get("ok")), **({"selected_by": str(selected_by)} if selected_by else {}),
            "answer": {key: value for key, value in outcome.items() if key != "acceptable_unknown"}}


def resume_asked(q: Any, task_id: str, *, selected_by: str = "", request_id: str = "", asked: dict | None = None):
    """Before the Resume door acts: when it was asked and the control it answers about, read as the census reads the
    task (``queue_control`` over a copy of its queue row, else the tree's own Pause over its id). Returns the keeper
    of its answer: ``answered(outcome)`` keeps it as the task's latest attempt (``ATTEMPT_KEY``) and returns it unchanged,
    whatever happens. A child's request id, when present, correlates this answer only.

    A newer stop landing while the door works is another control, so this answer is never said beside it, nor beside an
    owner Pause none of the press's own readings (``asked``, ``owner_pause.asked_pause``; None: no press) holds. ``at``
    orders the attempts: an answer landing after a newer one's never replaces it. Who asked is what the call bound:
    a mind's ``mind_control``, else the owner's own door (``owner_door_bound``), else the host. Only an existing record
    changes, at the result root the door's own write uses, so an unknown id creates nothing; the host's re-check
    writes only a new refusal or the start that ends one. A failed write is logged, never retried and never a
    refusal. The owner's answer, and each the host keeps, also go whole to events.jsonl, as each mind door keeps its
    own there."""
    import copy

    from ouroboros.control_actor import control_actor, owner_door_bound
    from ouroboros.utils import utc_now_iso

    actor, at, task_id = control_actor(), utc_now_iso(), str(task_id or "")
    by = ({"actor": "ouroboros", "task_id": str(actor.get("task_id") or "")} if actor.get("actor") == "ouroboros"
          else {"actor": "owner"} if owner_door_bound() else {"actor": "host"})
    row, control = None, {}  # an unread control names none, so this answer is said beside none
    try:
        with q._queue_lock:
            row = next((dict(item) for item in q.PENDING if str(item.get("id") or "") == task_id), None)
            meta = q.RUNNING.get(task_id) if row is None else None
            if meta is not None:
                row = {**(meta.get("task") or {}), "_attempt": int(meta.get("attempt") or 1)}
            row, fences = copy.deepcopy(row), copy.deepcopy(dict(q.BUDGET_ROOT_FENCES))
        # Off the queue lock, exactly as the census reads its copies.
        view = (queue_control(q.DRIVE_ROOT, row, fences, running=meta is not None)["view"] if row is not None
                else parked_stop_view(q.DRIVE_ROOT, {"id": task_id}, task_id, fences.get(task_id) or {}))
        control = control_identity(view, (row or {}).get("_budget_pause_hold"))
        if asked is not None and control.get("cause") == "pause" and control.get("fence_id") not in {
                None, *(fence.get("fence_id") for fence in asked.values())}:
            control = {}
    except Exception:
        log.debug("The control a Resume of %s answers about was not read", task_id, exc_info=True)
    root = pathlib.Path((row or {}).get("budget_drive_root") or q.DRIVE_ROOT)

    def answered(outcome: dict) -> dict:
        record = attempt_record(outcome, at=at, answered_at=utc_now_iso(), by=by, control=control,
                                selected_by=selected_by)
        if request_id and selected_by:
            record["request_id"] = request_id  # observation of this request only, never authority
        written = _keep_attempt(root, task_id, record)
        if by["actor"] == "owner" or written and by["actor"] == "host":
            from ouroboros.utils import append_jsonl

            try:
                append_jsonl(pathlib.Path(q.DRIVE_ROOT) / "logs" / "events.jsonl",
                             {"ts": record["answered_at"], "type": "task_resume_outcome", "task_id": task_id,
                              "actor": by["actor"], "attempt_at": at, "control": control,
                              **({"selected_by": selected_by} if selected_by else {}), "outcome": outcome})
            except Exception:
                log.warning("The Resume answer for %s was not logged", task_id, exc_info=True)
        return outcome

    return answered


def read_resume_attempt(root: pathlib.Path, task_id: str) -> dict:
    """Read only one child's current answer, without materializing its result or walking history."""
    import json

    from ouroboros.store import open_store

    with open_store(root, write=False) as txn:
        row = txn.conn.execute("SELECT json_extract(body, ?) FROM task_bodies WHERE task_id=?",
                               (f"$.{ATTEMPT_KEY}", task_id)).fetchone()
    value = json.loads(row[0]) if row and isinstance(row[0], str) else None
    return value if isinstance(value, dict) else {}


def _child_resume_outcome_path(root: pathlib.Path, requester: str, request_id: str) -> pathlib.Path:
    from ouroboros.task_results import validate_task_id

    return root / "task_drives" / validate_task_id(requester) / "child_resume" / f"{validate_task_id(request_id)}.json"


def keep_child_resume_outcome(root: pathlib.Path, requester: str, task_id: str, request_id: str, outcome: dict) -> None:
    """Keep the exact answer outside the current-store lock; the requester consumes it separately."""
    from ouroboros.utils import atomic_write_json

    ok = outcome.get("ok")
    if not (requester and task_id and request_id):
        return
    error = outcome.get("error")
    record = {"request_id": request_id, "selected_by": requester, "target_task_id": task_id,
              "ok": ok if type(ok) is bool else None,
              "answer": {"error": error} if isinstance(error, str) else {}}
    try:
        path = _child_resume_outcome_path(root, requester, request_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, record, fsync=True)
    except (OSError, ValueError):
        log.warning("The child Resume answer %s for %s could not be retained", request_id, requester, exc_info=True)


def read_child_resume_outcome(root: pathlib.Path, requester: str, task_id: str, request_id: str) -> dict:
    """One original answer, never a projection of the child's current permissions or liveness."""
    import json

    try:
        record = json.loads(_child_resume_outcome_path(root, requester, request_id).read_text(encoding="utf-8"))
    except FileNotFoundError:
        record = read_resume_attempt(root, task_id)  # the latest answer is written only AFTER the file's one write attempt
        if type(record.get("ok")) is not bool:
            return {}
    else:
        if (not isinstance(record, dict) or record.get("target_task_id") != task_id or "ok" not in record
                or (record["ok"] is not None and type(record["ok"]) is not bool)):
            return {}
    if (record.get("request_id"), record.get("selected_by")) != (request_id, requester):
        return {}
    return record


def retire_child_resume_outcome(root: pathlib.Path, requester: str, request_id: str) -> None:
    _child_resume_outcome_path(root, requester, request_id).unlink(missing_ok=True)


def _keep_attempt(root: pathlib.Path, task_id: str, record: dict) -> bool:
    """Whether ``record`` was offered to the task's own record (a write that fails is logged and keeps nothing)."""
    from ouroboros.task_results import require_writable_task_result_schema, validate_task_id
    from ouroboros.task_store import patch_document

    order, offered = _instant(record["at"]), []

    def keep(current: dict):
        if not current:
            return None
        require_writable_task_result_schema(current)
        prior = current.get(ATTEMPT_KEY) if isinstance(current.get(ATTEMPT_KEY), dict) else {}
        prior_order = _instant(prior.get("at"))
        if order is None or (prior_order is not None and prior_order > order):
            return None
        if record["by"]["actor"] == "host" and (  # the host's re-check changes nothing the record says
                all(prior.get(key) == record.get(key) for key in ("by", "control", "ok", "selected_by", "answer"))
                or record["ok"] and (prior.get("by") or {}).get("actor") != "host"):
            return None
        offered.append(True)
        return {**current, ATTEMPT_KEY: record}

    try:
        patch_document(root, validate_task_id(task_id), keep)
    except Exception:
        log.warning("The Resume attempt of %s was not kept on its record", task_id, exc_info=True)
        return False
    return bool(offered)


def last_resume(attempt: Any, control: dict) -> dict:
    """A held task's stored latest Resume attempt while it answered about the control holding the task now (the same
    records, ``control_identity``): refused, its door's own words, when it was asked and who asked. History beside the
    reason, never a door or proof that a blocker still exists; an accepted attempt, one about another control (an
    older stop, or a newer one landing while the door worked) and a malformed record say nothing."""
    if (not isinstance(attempt, dict) or attempt.get("ok") is not False or not control
            or attempt.get("control") != control or _instant(attempt.get("at")) is None):
        return {}
    answer = attempt.get("answer") if isinstance(attempt.get("answer"), dict) else {}
    message = str(answer.get("message") or "")
    actor = str((attempt.get("by") if isinstance(attempt.get("by"), dict) else {}).get("actor") or "")
    if actor not in ATTEMPT_ACTORS:
        return {}
    return {"at": attempt["at"], "by": {"actor": actor},
            "error": str(answer.get("error") or ""),
            "text": message.removeprefix(RESUME_REFUSED_PREFIX)}
