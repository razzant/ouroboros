"""What a stop may retain: the ONE predicate every shutdown consumer shares.

Manual Restart, Panic, graceful shutdown and fault exits end the generation's
processes. The cancel census, ``kill_workers``, restore and grant revocation
must agree which pauses survive or a kill could end a task the census spared.

The durable pause row on the task result stays the authority (``budget_pause``
row, whatever its ``reason``). A hash-validated warm ``owner_wait`` sleep can
transfer to that owner atomically, marking its old wait ``retained``. This
adds no store or scheduler; quiz/review waits never transfer by analogy.

- ``saved``: a stored continuation source for the live attempt (``pausing``
  after quiescence, or ``paused``) and no active cancel intent — Stop wins.
- ``unused_grant``: a Resume grant the loop never consumed over such a source;
  the stop revokes it back to the pause (the next Resume mints a fresh one).
- ``request_only``: ``pausing`` without a source — pause INTENT that never
  reached its checkpoint. The stop interrupts it; it is never an exact Resume.
  When the dead attempt's own working state could complete it but its archive
  cannot answer now, that attempt waits in PENDING as a settling pause
  (``settling_row``) for the archive recovery duty.
- ``""``: anything else, including a consumed grant (running work) and an
  unreadable row (no pause is invented from an unknown).

The acknowledged restart transaction (owner S1, 2026-10-08) selects eligible work and runnable queue
rows for return. Other accepted rows are retained under ``owner_restart_hold``
on the existing non-dispatch carrier (``events_budget.BUDGET_HOLD_KEY``).
Quit and application crashes retain work for explicit Resume. Prior holds stay
held across every door; a restart does not grant new execution authority.
"""

from __future__ import annotations

import logging
import os
import pathlib
import time
from functools import partial
from typing import Any, Dict, Iterable, List, Optional

from ouroboros.utils import utc_now_iso
from supervisor.restart_returns import record_named_returns, waits_of_door

log = logging.getLogger(__name__)

RETAIN_SAVED = "saved"
RETAIN_UNUSED_GRANT = "unused_grant"
PAUSE_REQUEST_ONLY = "request_only"
RETAIN_SLEEP = "saved_sleep"
RETAIN_OWNER_PAUSE = "saved_owner_pause_park"
HOLD_SAVED_SLEEP_RECOVERY = "saved_sleep_recovery"
PAUSE_SOURCE_SETTLING = "pause_source_settling"
REFUSAL_UNSAID = "_archive_refusal_unsaid"  # the attempt and exact refusal still owed to its stored result


def exact_pause_row(task: Any) -> bool:
    """Whether a queue row carries an exact saved-pause locator, not an admission grant."""
    pause = task.get("_budget_pause") if isinstance(task, dict) else None
    # Marker writers stamp a boolean; a truthy string or malformed marker
    # keeps ordinary drain/parent-interrupted settlement.
    return isinstance(pause, dict) and pause.get("exact_continuation") is True


def conserve_unreadable_pending(task: dict, *, orphaned: bool = False) -> bool:
    """Keep saved holds, owed archive reads and unissued Continues blocked by the queue."""
    from ouroboros.project_admission import hold_unreadable_result
    from ouroboros.work_stop import archive_source_state, held_for_release, hold_fact
    from supervisor.continuation_admission import unissued_hint
    from supervisor.queue_transitions import budget_pause_fact

    recovery = task.get("_working_recovery")
    source = recovery.get("source_ref") if isinstance(recovery, dict) else None
    if (exact_pause_row(task) or hold_unreadable_result(task) or task.get("_owner_wait_resume")
            or (isinstance(recovery, dict) and (hold_fact(task) or {}).get("door") == "app_stop")):
        return True
    if budget_pause_fact(task) is not None:  # preparation, writer wait or Pause latch still bars dispatch
        try:
            return bool(unissued_hint(task))
        except (KeyError, TypeError, ValueError):
            pass  # another link or a possible dispatch proves nothing: the rules below decide
    return not orphaned and (archive_source_state(task) == "waiting" or held_for_release(task)
                             and (never_started(task) or isinstance(source, dict) and bool(source)))


def saved_sleep_hold_reason(result_root: Any, *, owner_restart: bool = False) -> str:
    """Live stop intent; boot passes its translated door explicitly."""
    from ouroboros.delegate_recovery import owner_restart_in_progress
    from supervisor.events_budget import HOLD_OWNER_RESTART, HOLD_PANIC

    if panic_recorded(result_root):
        return HOLD_PANIC
    if owner_restart or owner_restart_in_progress(result_root):
        return HOLD_OWNER_RESTART
    return HOLD_SAVED_SLEEP_RECOVERY


def panic_recorded(result_root: Any) -> bool:
    """Live emergency termination latch, not a historical installation input."""
    from ouroboros import server_control
    from ouroboros.config import DATA_DIR

    return pathlib.Path(result_root) == pathlib.Path(DATA_DIR) and server_control._restart_stop_requested


def pause_retention(result_root: Any, task_id: str, attempt: Optional[int] = None, *, strict: bool = False) -> str:
    """Classify ``task_id``'s durable pause row for a stop (see module docstring). ``strict``, for a
    caller that reads again later: a busy store raises instead of reading as no pause to keep."""
    return observe_pause_retention(result_root, task_id, attempt, strict=strict)[0]


def observe_pause_retention(result_root, task_id, attempt, *, strict=False, warm="") -> tuple[str, dict]:
    """Reuse a warm wait observed for this attempt; Stop still wins, and a strict busy read raises."""
    from ouroboros.budget_pause import STATE_PAUSED, STATE_PAUSING, STATE_RESUME_GRANTED, budget_pause_row
    from ouroboros.owner_wait import saved_sleep_checkpoint
    from ouroboros.store import StoreBusy

    root, tid = pathlib.Path(result_root), str(task_id)
    try:
        if not warm:
            wait, _ = saved_sleep_checkpoint(root, tid, attempt)
            warm = RETAIN_SLEEP if wait else RETAIN_OWNER_PAUSE if owner_pause_park(root, tid, attempt) else ""
        if warm:
            return (warm, {}) if not _cancel_intent_active(root, tid) else ("", {})
    except Exception as exc:
        if strict and isinstance(exc, StoreBusy):
            raise
        log.debug("Warm wait source unreadable for %s at a stop", tid, exc_info=True)
    try:
        row = budget_pause_row(root, tid)
    except Exception as exc:
        if strict and isinstance(exc, StoreBusy):
            raise
        log.debug("Pause row unreadable for %s at a stop", tid, exc_info=True)
        return "", {}
    if not row or attempt is not None and int(row.get("task_attempt") or 0) != int(attempt):
        return "", {}
    state = str(row.get("state") or "")
    if not row.get("source_ref"):
        return (PAUSE_REQUEST_ONLY, row) if state == STATE_PAUSING else ("", {})
    if _cancel_intent_active(root, tid):
        return "", {}
    if state in {STATE_PAUSING, STATE_PAUSED}:
        return RETAIN_SAVED, row
    grant = row.get("grant") if isinstance(row.get("grant"), dict) else {}
    return (RETAIN_UNUSED_GRANT, row) if state == STATE_RESUME_GRANTED and not grant.get("consumed_at") else ("", {})


def owner_pause_park(result_root: Any, task_id: str, attempt: Optional[int], *, stored=None) -> Dict[str, Any]:
    """A WARM owner-Pause park (its stack died with this stop): its exact wait row, else ``{}``."""
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result

    row = stored if stored is not None else (load_task_result(pathlib.Path(result_root), str(task_id), strict=True) or {})
    wait = row.get("owner_wait") if isinstance(row.get("owner_wait"), dict) else {}
    if (row.get("status") in _TRULY_TERMINAL_STATUSES or wait.get("state") != "waiting"
            or wait.get("reason") != "owner_pause" or not wait.get("source_ref")
            or (attempt is not None and int(wait.get("task_attempt") or 0) != int(attempt))):
        return {}
    return wait


def retain_owner_pause_park(root: pathlib.Path, task_id: str, attempt: int) -> Dict[str, Any]:
    """Move a warm owner-Pause park to the exact cold owner pause its tree's Resume reads.

    Its reviewers died with the process (their custody keeps what they had);
    the saved cognition is copied unchanged under the new pause identity and the
    Pause's fence still stands, so nothing returns until the owner's Resume.
    """
    import json
    import uuid

    from ouroboros.artifacts import read_actor_source_bytes, store_actor_source_bytes
    from ouroboros.budget_pause import (
        RAIL_OWNER_PAUSE, REASON_OWNER, STATE_PAUSED, budget_pause_row, episode_fields, set_budget_pause,
        task_owned_runs_open,
    )
    from ouroboros.deadline_utils import parse_deadline_ts

    wait = owner_pause_park(root, task_id, attempt)
    if not wait:
        raise ValueError("owner_pause_park_unavailable")
    state = json.loads(read_actor_source_bytes(root, task_id, wait["source_ref"]))
    pause_meta = wait.get("owner_pause") if isinstance(wait.get("owner_pause"), dict) else {}
    parked_at = parse_deadline_ts(pause_meta.get("parked_at") or wait.get("parked_at"))
    external = pause_meta.get("external_runs") if isinstance(pause_meta.get("external_runs"), dict) else {
        "runs": [], "custody_read": "failed", "error": "not_observed_at_warm_park"}
    old = budget_pause_row(root, task_id)
    pause_id = "owner-pause-" + uuid.uuid4().hex
    # Older parks did not record the phase; having answer bytes alone does not prove selection.
    point = (state.get("owner_pause") or {}).get("resume_point") or {
        "round_idx": int(state.get("round_idx") or 0), "phase": "boundary", "unanswered_tool_call_ids": [],
        "budget_tail": "tool", "abandoned_model_attempts": []}
    state = {**state, "pause_id": pause_id, "reason": REASON_OWNER, "rail": RAIL_OWNER_PAUSE, "scope": "root",
             "external_runs": external, "resume_point": point}
    source = store_actor_source_bytes(root, task_id, category="context_checkpoints",
        source_id="budget-pause-" + pause_id, data=json.dumps(state, ensure_ascii=False).encode(), extension="json")
    pause = {"pause_id": pause_id, "pause_generation": int(old.get("pause_generation") or 0) + 1,
             "task_attempt": attempt, "state": STATE_PAUSED, "reason": REASON_OWNER, "rail": RAIL_OWNER_PAUSE,
             "scope": "root", "root_task_id": str(pause_meta.get("root_task_id") or task_id), "source_ref": source,
             "retained_owner_wait_id": wait.get("wait_id"), "owner_fence_id": str(pause_meta.get("fence_id") or ""),
             "settlement": "external_writers_running" if task_owned_runs_open(external) else "settled",
             **episode_fields(pause_meta, external),  # the warm park's participants, partial if it kept no list
             "external_runs": external, "resume_point": point,
             "execution_drive_root": wait.get("execution_drive_root"), "started_at": wait.get("started_at"),
             # Keep the warm interval open through cold retention; Resume folds it once.
             "paused_at": wait.get("sleep_started_at") or (parked_at.timestamp() if parked_at else time.time()),
             "paused_duration_sec": float(wait.get("budget_paused_sec") or 0),
             "model_wait_quota_clock": wait.get("model_wait_quota_clock") or {},
             "is_direct_chat": wait.get("is_direct_chat") is True,
             "exact_continuation": True, "auto_resume": False, "replay_safe": False}
    return set_budget_pause(root, task_id, pause, expected_owner_wait=wait,
        expected_pause_id=str(old.get("pause_id") or ""), expected_state=str(old.get("state") or ""),
        expected_grant_id=str((old.get("grant") or {}).get("grant_id") or ""))


def _cancel_intent_active(result_root: Any, task_id: str) -> bool:
    """Only explicit cancellation owns a saved row; parked-helper closure and unreadable authority are not Stop."""
    try:
        from supervisor.ended_work_helpers import restore_custody_owns

        return restore_custody_owns(pathlib.Path(result_root), str(task_id))
    except Exception:
        log.warning("Cancel authority unreadable for %s at a stop; its saved pause is retained",
                    task_id, exc_info=True)
        return False


def census_without_saved_pauses(task_ids: Iterable[str], result_root: Any) -> List[str]:
    """The Restart cancel census minus every id whose pause is already saved.

    A pooled task whose checkpoint is stored but whose park event has not been
    processed yet, and a direct actor that has not released its registry entry,
    are both still "live" to the census; a cancel intent minted for them would
    outrank their saved pause at restore and cancel it.
    """
    return [task_id for task_id in task_ids
            if pause_retention(result_root, task_id) not in {RETAIN_SAVED, RETAIN_UNUSED_GRANT, RETAIN_SLEEP,
                                                             RETAIN_OWNER_PAUSE}]


def pause_ids(task: Dict[str, Any]) -> tuple:
    """The pause a queue row is parked under, and the one its grant handoff names."""
    marker, handoff = (task.get(key) if isinstance(task.get(key), dict) else {}
                       for key in ("_budget_pause", "_budget_pause_resume"))
    return str((marker.get("checkpoint") or {}).get("pause_id") or ""), str(handoff.get("pause_id") or "")


def unseen_pause(task: Dict[str, Any], before: tuple) -> bool:
    """Whether a stop or restore just parked this row under a pause the queue's fence
    map has not recorded (``before``: its ``pause_ids`` before its carriers changed):
    not the pause it was already parked under, and newer than the pause its grant
    named — or the ROOT's own unused grant back at its pause (that Resume had lifted
    the latch). A member's unused grant returns to the SAME pause: nothing new."""
    task_id = str(task.get("id") or "")
    pause_id, (parked_under, granted) = pause_ids(task)[0], before
    return bool(pause_id and pause_id != parked_under
                and (pause_id != granted or str(task.get("root_task_id") or task_id) == task_id))


def _latch_unseen_pause(task: Dict[str, Any], revoked=None) -> None:
    """A stop's half of the park event it pre-empted: the tree's monetary latch is
    raised now under the normal generation rule, so the final snapshot carries what
    restore trusts. An owner marker is left to its durable owner fence. Queue lock held."""
    from ouroboros.owner_pause import REASON_OWNER
    from supervisor import queue as q
    from supervisor.events_budget import _set_root_budget_pause_locked

    marker = task.get("_budget_pause") if isinstance(task.get("_budget_pause"), dict) else {}
    root_id = str(marker.get("root_task_id") or "")
    if marker.get("scope") == "root" and root_id and marker.get("reason") != REASON_OWNER:
        # An unused grant's old marker never replaces a newer current latch.
        pause = {**marker, "fence_id": None} if q.BUDGET_ROOT_FENCES.get(root_id) else marker
        marker["fence_id"] = _set_root_budget_pause_locked(root_id, pause, revoked=revoked)["fence_id"]


def park_saved_pause(task: Dict[str, Any], attempt: int, result_root: Any, *, pause_source: str,
                     sleep_hold_reason: str = HOLD_SAVED_SLEEP_RECOVERY, strict: bool = False,
                     observed: Optional[tuple[str, dict]] = None) -> Optional[Dict[str, Any]]:
    """Return ``task`` as a PENDING row under its exact pause marker, or ``None``.

    Shared by ``kill_workers`` (a RUNNING row whose checkpoint landed before its
    park event) and the snapshot restore (such a row found in the snapshot's
    running list). The final publication confirms a source-backed ``pausing`` row. An
    unused grant is revoked first, and a revocation that cannot be written
    keeps the row parked under a typed hold. Nothing here is a terminal.
    ``strict`` is ``pause_retention``'s; boot reuses a positive ``observed`` pause (no second
    classification), and a warm wait still transfers by CAS.
    """
    from ouroboros.budget_pause import (
        STATE_PAUSED, STATE_PAUSING, STATE_RESUME_GRANTED, exact_pause_marker, set_budget_pause,
    )
    from supervisor.events_budget import HOLD_RESTART_REVOCATION_UNWRITTEN, hold_budget_row
    from supervisor.exact_resume_publication import restore_released_hold

    task_id = str(task.get("id") or "")
    result_root = pathlib.Path(result_root)
    retention, pause = observed or observe_pause_retention(result_root, task_id, attempt, strict=strict)
    if retention not in {RETAIN_SAVED, RETAIN_UNUSED_GRANT, RETAIN_SLEEP, RETAIN_OWNER_PAUSE}:
        return None
    try:
        if retention == RETAIN_SLEEP:
            pause = retain_sleep_checkpoint(result_root, task_id, attempt,
                                            direct=bool(task.get("_is_direct_chat")))
        elif retention == RETAIN_OWNER_PAUSE:
            pause = retain_owner_pause_park(result_root, task_id, attempt)
    except Exception as exc:
        from ouroboros.store import StoreBusy
        if strict and isinstance(exc, StoreBusy):
            raise  # as in pause_retention: the late pass reads this row again at its next publication
        log.warning("Saved sleep retention could not be published for %s", task_id, exc_info=True)
        # Keep the validated locator for a later stop/restore retry. Never
        # terminalize a checkpoint merely because its conversion write failed.
        parked = dict(task)
        hold_after_stop(parked, result_root, sleep_hold_reason)
        return parked
    pause_id = str(pause.get("pause_id") or "")
    grant = pause.get("grant") if isinstance(pause.get("grant"), dict) else {}
    held_reason = ""
    if pause.get("state") == STATE_RESUME_GRANTED:
        if grant.get("revoked_at"):
            return None
        revoked = {**grant, "revoked_at": utc_now_iso(), "revoke_reason": "restart_before_consumption"}
        try:
            set_budget_pause(result_root, task_id, {**pause, "state": STATE_PAUSED, "grant": revoked},
                             expected_pause_id=pause_id, expected_state=STATE_RESUME_GRANTED,
                             expected_grant_id=str(grant.get("grant_id") or ""))
            pause = {**pause, "state": STATE_PAUSED, "grant": revoked}
        except Exception:
            log.warning("Stop could not revoke the unconsumed grant of %s; parked under a hold",
                        task_id, exc_info=True)
            held_reason = HOLD_RESTART_REVOCATION_UNWRITTEN
    parked = dict(task)
    if pause.get("state") == STATE_PAUSING and pause.get("settlement") != "external_writers_running":
        parked["_park_confirmation"] = pause.get("pause_source") or pause_source
        # A ticket minted now names the grant of the row it observed ("" for none), as a live ticket does: a grant
        # recorded later never becomes this park's identity (an older source-only ticket still reads the row's).
        parked["_park_confirmation_grant"] = str(grant.get("grant_id") or "")
    parked["_attempt"] = int(attempt)
    handoff = parked.pop("_budget_pause_resume", None) or {}
    parked.pop("_owner_wait_resume", None)
    parked["_budget_pause"] = exact_pause_marker(pause, default_root=str(task.get("root_task_id") or task_id))
    from ouroboros.model_detach import detached_fields
    parked.update(detached_fields(parked, pause))  # a detach a lane carrier saved rides the durable pause row
    from ouroboros.work_stop import reason_policy
    # A technical pause, like a cold sleep, keeps the owner's Restart or a Panic: the stop table says which doors replace.
    if pause.get("reason") == "authority" and reason_policy(sleep_hold_reason).get("replaces_door", True):
        hold_after_stop(parked, result_root, sleep_hold_reason)
    if held_reason:
        hold_budget_row(parked, reason=held_reason, result_root=result_root,
                        detail="a stop found an unconsumed Resume grant whose revocation could not be written",
                        extra={"pause_id": pause_id, "grant_id": str(grant.get("grant_id") or ""),
                               "root_task_id": str(task.get("root_task_id") or task_id)})
    restore_released_hold(parked, handoff, grant, result_root, sleep_hold_reason)
    return parked


def publish_pending_parks(q, reason, *, final=False):
    """Retry interrupted placements. Their queue marker is a hint. Only the exact durable row can confirm."""
    from supervisor.park_confirmation import ParkJournal, finish_exact_park, pending_membership, retry_park_activity
    from supervisor.queue_publication import pending_park_activity, queue_revision

    with q._queue_lock:
        revision = queue_revision()
        parked = [(task, task["_budget_pause"], task["_park_confirmation"]) for task in q.PENDING
                  if task.get("_park_confirmation") and task.get("_budget_pause")]
    if not (parked or pending_park_activity() or final):
        return False
    persisted = q.publish_queue_snapshot(reason=reason)
    if persisted:
        published = queue_revision()
        contains, journal = pending_membership(q), ParkJournal()
        retry_park_activity(q, journal)
        for task, marker, ticket in parked:
            finish_exact_park(q, task, marker, ticket, persisted=True, revision=revision, pending_members=contains,
                              journal=journal, reason=reason)
        if final:
            with q._queue_lock:
                settled = queue_revision() != published or any(
                    task.get("_park_confirmation") is not ticket for task, _marker, ticket in parked)
            if settled:  # the last export keeps what these retries changed, in the same process-ending form
                persisted = q.publish_queue_snapshot(reason=reason)
    return persisted if final else True


def settling_pause(task: Any) -> Dict[str, Any]:
    """The record of a known attempt whose pause source is still being saved (``settling_row``), else ``{}``."""
    marker = task.get("_budget_pause") if isinstance(task, dict) else None
    record = marker.get("settling") if isinstance(marker, dict) else None
    return record if isinstance(record, dict) else {}


def settling_row(task: Dict[str, Any], attempt: int, pause: Dict[str, Any], *, pause_source: str,
                 observed_at: float, sleep_hold_reason: str = HOLD_SAVED_SLEEP_RECOVERY,
                 external_runs: Any = None, acceptance_owner: Any = None, crash: Any = None) -> Dict[str, Any]:
    """The same attempt as an ordinary PENDING row under its request-only pause while the archive holding its
    working state cannot answer: never dispatched (any ``_budget_pause``), never granted (``pause_source_settling``),
    never a terminal but its worker death's (``crash``). Its record keeps its own reason and the clock the death was
    observed at; an older body reads the same row as a pause without its source and holds it
    (``budget_pause_restore_refusal``). It also keeps what the death already decided, for the completion to reuse: the
    stops issued under the pause's policy (``external_runs``, only re-read later), the acceptance fence's owner read
    before the slot was released (``acceptance_owner``) and a worker death's exit code and execution clock closed at
    it (``crash``), with which ``_end_lost_pause`` ends a working state proven lost as that death's reaper would."""
    from ouroboros.budget_pause import exact_pause_marker
    from ouroboros.model_detach import detached_fields
    from ouroboros.work_stop import refuse_continuation, stop_record

    row = dict(task)
    row["_attempt"] = int(attempt)
    row.pop("_budget_pause_resume", None)
    row.pop("_owner_wait_resume", None)
    record = stop_record(PAUSE_SOURCE_SETTLING, held_at=utc_now_iso(),
                         detail="the work saved before this pause is still being read from its archive",
                         binding={"pause_id": str(pause.get("pause_id") or ""), "task_attempt": int(attempt),
                                  "pause_source": pause_source, "observed_at": float(observed_at),
                                  "sleep_hold_reason": sleep_hold_reason,
                                  **({"external_runs": external_runs} if external_runs else {}),
                                  **({"acceptance_owner": acceptance_owner} if acceptance_owner else {}),
                                  **({"crash": crash} if crash else {})})
    marker = exact_pause_marker(pause, default_root=str(task.get("root_task_id") or task.get("id") or ""))
    row["_budget_pause"] = {**marker, "settling": record}
    refuse_continuation(row, record)
    row.update(detached_fields(row, pause))
    return row


def resettle_pause(task: Dict[str, Any], result_root: Any, unread: str = "") -> str:
    """At restore, the refusal of an exact-pause row whose source is missing (``pause_source_missing``) or whose record
    cannot answer now (``unread``: that refusal; nothing is read). Over the same request-only ``pausing`` pause of the
    same attempt with no Stop, ``""`` while it is still a settling pause: its own record returns (an older body's
    restore refusal over it was only that missing source), and a row with no decision of the archive recovery duty (one
    an older body produced) gets one under this boot's clock. A pause that duty proved lost (``settled``, this pause and
    attempt) is never owed again: ``""`` while the row still carries its refusal, also when a read cannot answer now,
    which proves nothing newer and leaves its owed result write owed; else that refusal again. Anything else, an
    unreadable pause row included, keeps the refusal it came with (``pause_source_missing``)."""
    from ouroboros.budget_pause import RESTORE_REFUSAL_SOURCE_MISSING, STATE_PAUSING, budget_pause_row
    from ouroboros.work_stop import continuation_refusal, refuse_continuation
    from supervisor.events_budget import HOLD_RESTORE_REFUSED_PREFIX

    marker = task.get("_budget_pause") if isinstance(task.get("_budget_pause"), dict) else {}
    checkpoint, settled = (marker.get(k) if isinstance(marker.get(k), dict) else {} for k in ("checkpoint", "settled"))
    task_id, attempt = str(task.get("id") or ""), int(task.get("_attempt") or 0)
    proven = str(settled.get("outcome") or RESTORE_REFUSAL_SOURCE_MISSING)
    owned = (settled.get("pause_id"), settled.get("task_attempt")) == (checkpoint.get("pause_id"), attempt)
    said = owned and continuation_refusal(task).get("reason") == HOLD_RESTORE_REFUSED_PREFIX + proven
    try:
        pause = {} if unread else budget_pause_row(pathlib.Path(result_root), task_id)
    except Exception:
        unread = RESTORE_REFUSAL_SOURCE_MISSING
    if unread:  # its decided loss keeps its word and its owed write (which a stored Stop, answer or park outranks)
        return "" if said and not _cancel_intent_active(result_root, task_id) else unread
    if (checkpoint.get("source_ref") or pause.get("state") != STATE_PAUSING or pause.get("source_ref")
            or not pause.get("pause_id") or pause.get("pause_id") != checkpoint.get("pause_id")
            or int(pause.get("task_attempt") or 0) != attempt or _cancel_intent_active(result_root, task_id)):
        return RESTORE_REFUSAL_SOURCE_MISSING
    if owned:
        return "" if said else proven
    record = settling_pause(task)
    if record.get("pause_id") != pause["pause_id"] or record.get("task_attempt") != attempt:
        record = settling_pause(settling_row(task, attempt, pause, pause_source="restart_during_pausing",
                                             observed_at=time.time()))
    task["_budget_pause"] = {**marker, "settling": record}
    refuse_continuation(task, record)
    return ""


def _bind_settled_park_locked(queue: Any, task: Dict[str, Any], record: Dict[str, Any], owner_park: bool,
                              owner_fence: Optional[str], revoked: list) -> None:
    """Q held: what a live park binds (``install_exact_budget_pause``), bound when the archive recovery duty parks a
    settling row: an owner's park raises its tree's latch under the owner fence read before Q, and the acceptance
    fence the death read keeps its continuation if that same fence still holds the same owner."""
    from supervisor.events_budget import bind_paused_continuation, latch_root_park_locked

    point = task["_budget_pause"]
    if owner_park:
        latch_root_park_locked(point, owner_fence, revoked=revoked)
    owner = record.get("acceptance_owner")
    fence = queue.ACCEPTANCE_FENCES.get(point["root_task_id"]) or {}
    if isinstance(owner, dict) and fence.get("pooled_owner") == owner.get("pooled_owner"):
        bind_paused_continuation(fence, str(task.get("id") or ""), owner, point["checkpoint"])


def _archive_result_commit(root: Any, write: Any, *args: Any, wait: bool = False, **kwargs: Any) -> Any:
    """Order just the result transaction with Stop, as the other conditional terminal writers do; never wait on Q."""
    from ouroboros.cancel_intents import cancellation_projection_lock
    from ouroboros.store import acquisition_budget

    with cancellation_projection_lock(root, wait=False), acquisition_budget(0):
        return write(*args, **kwargs)


def _project_refusal(queue: Any, task: Dict[str, Any], attempt: Any, refusal: Dict[str, Any], root: Any) -> None:
    """Outside Q: the point refusal an archive recovery pass left on this row, in its existing stored result
    (``project_hold_result``), only while the same row still carries that same record for the same attempt and no
    stronger stop; a terminal or Stop already stored outranks it. A result that cannot answer now keeps the row's
    ``REFUSAL_UNSAID`` mark, set with the decision, for the duty to retry just this write; any answer ends it."""
    from ouroboros.work_stop import continuation_refusal, hold_fact
    from supervisor.events_budget import project_hold_result
    from supervisor.queue_publication import mark_dirty_locked
    from supervisor.schedule_occurrence import unanswered_read

    task_id = str(task.get("id") or "")

    def still(stored: Dict[str, Any]) -> bool:  # inside the result transaction; do not reopen the result or archive
        prior = (task.get("_working_recovery") or {}).get("from_attempt") or attempt
        return (bool(refusal) and continuation_refusal(task) == refusal and hold_fact(task) is None and task.get("_attempt") == attempt
                and any(row is task for row in tuple(queue.PENDING)) and not _archive_owner(root, task_id, prior, stored))

    if unanswered_read(project_hold_result(root, task_id, refusal, existing_result_only=True, still=still,
                                           publication=partial(_archive_result_commit, root))):
        return
    owed = {"attempt": attempt, "refusal": refusal}
    if task.get(REFUSAL_UNSAID) == owed:  # never clear a newer decision in the same attempt
        with queue._queue_lock:
            if task.get(REFUSAL_UNSAID) == owed:
                task.pop(REFUSAL_UNSAID)
                mark_dirty_locked("archive_recovery")


def _unsettled(task: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of a settling row without its own record: the shape the ordinary park and restore refusal read."""
    marker = {key: value for key, value in task["_budget_pause"].items() if key != "settling"}
    if (marker.get("refusal") or {}).get("reason") == PAUSE_SOURCE_SETTLING:
        marker.pop("refusal")
    return {**task, "_budget_pause": marker}


def _end_lost_pause(queue: Any, task: Dict[str, Any], record: Dict[str, Any], root: pathlib.Path,
                    seed: Dict[str, Any], same: Any) -> str:
    """A worker death's settling pause whose working state this pass read as absent or damaged ends as that death's
    reaper ends it when the archive answers at once (``worker_health.crash_terminal``: the same reason, words and
    fields, the clock its record closed at the observed death): ``"ended"``. A stronger owner the records already name
    (``_archive_owner``: a terminal, a Stop, a registered answer, a saved park) keeps it, ``""``: the ordinary hold
    follows. Records that cannot answer, or a row that moved before the write, leave it ``"owed"``. The write lands
    only on the same row, record and pause (``seed``) with no settled status, Stop or registered answer, read inside
    the result transaction under the cancel projection lock that orders it against a new Stop, never waiting and
    without Q; Q only withdraws the row, and its ``task_done`` follows that withdrawal as the reaper's does."""
    from ouroboros.budget_pause import saved_budget_pause
    from ouroboros.store import acquisition_budget
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, STATUS_CANCEL_REQUESTED
    from ouroboros.working_checkpoint import final_answer_registered
    from supervisor import workers
    from supervisor.ended_work_helpers import restore_custody_owns
    from supervisor.queue_publication import mark_dirty_locked
    from supervisor.worker_health import crash_terminal

    task_id, attempt, crash = str(task.get("id") or ""), int(record.get("task_attempt") or 0), record["crash"]
    try:
        with acquisition_budget(0):  # as the freeze duty reads it: a busy store leaves the row owed, never waited on
            if _archive_owner(root, task_id, attempt):
                return ""
        cost = workers.reconstruct_task_cost(task_id, fields=True)
    except Exception:
        log.warning("The lost pause of %s cannot be decided now; it stays owed", task_id, exc_info=True)
        return "owed"
    identity, settled = ("pause_id", "task_attempt", "state", "source_ref", "pause_generation"), {
        *_TRULY_TERMINAL_STATUSES, STATUS_CANCEL_REQUESTED}

    def still(current: Dict[str, Any]) -> bool:  # inside the result transaction: never takes Q; lock-free reads
        pause = saved_budget_pause(current)
        wait = current.get("owner_wait")
        saved_wait = (isinstance(wait, dict) and wait.get("state") == "waiting" and wait.get("source_ref")
                      and int(wait.get("task_attempt") or 0) >= attempt)
        return (same() and current.get("status") not in settled and not saved_wait
                and all(pause.get(key) == seed.get(key) for key in identity)
                and not restore_custody_owns(root, task_id) and not final_answer_registered(root, task_id, strict=True))

    try:
        reason = crash_terminal(root, task, task_id, attempt, budget_pausing=True, replay_unsafe=True,
                                exitcode=crash.get("exitcode"), cost_fields=cost, closed=crash.get("closed") or {},
                                still=still, commit=partial(_archive_result_commit, root))
    except Exception:
        log.warning("The lost pause of %s could not be ended now; it stays owed", task_id, exc_info=True)
        reason = ""
    if not reason:
        return "owed"
    with queue._queue_lock:
        if owned := any(row is task for row in queue.PENDING):  # as the reaper's ``owned``: one withdrawal, one event
            queue.PENDING[:] = [row for row in queue.PENDING if row is not task]
            mark_dirty_locked("archive_recovery")
    if owned:
        workers._emit_task_done_terminal(task, task_id, "failed", reason_code=reason, cost_fields=cost)
    queue.append_jsonl(queue.DRIVE_ROOT / "logs" / "supervisor.jsonl", {
        "ts": utc_now_iso(), "type": "archive_recovery_pause_settled", "task_id": task_id,
        "pause_id": record.get("pause_id"), "pause_source": record.get("pause_source"),
        "observed_at": record.get("observed_at"), "outcome": reason})
    return "ended"


def settle_pause_sources(queue: Any, *, stop_requested: Any) -> None:
    """The settling half of the archive recovery duty, off the loop. Each settling row's same attempt completes its
    pause from its rolling working state under the observed clock and the stops its death already issued
    (``complete_pause_from_working``), is parked as a boot parks it (``park_saved_pause``), binds what a live park
    binds (``_bind_settled_park_locked``) and is confirmed by the publication (``publish_pending_parks``). A Stop
    decides first and reads nothing: its custody settles the row. A read the archive or the store cannot answer now
    waits for the next pass. A proven outcome without a source (damaged or absent working state, a pause that moved
    on, an ended task) drops the debt: a worker death's working state proven lost ends that attempt as its reaper
    would (``_end_lost_pause``); any other holds the row typed, as restore holds a pause without its source; the row
    keeps that decision for its pause and attempt (``settled``), so no later boot owes it again (``resettle_pause``),
    and its stored result says it outside Q (``_project_refusal``).
    Each outcome lands under Q only on the same row and record; a row whose other fields changed during the read (a
    Pause releasing its hold, any control) is parked from its fresh state by the next pass, which finds the source
    saved and reads nothing again: the row read before is never copied over it. Nothing here dispatches."""
    from ouroboros.budget_pause import (RESTORE_REFUSAL_RECORD_UNREADABLE, RESTORE_REFUSAL_SOURCE_MISSING,
                                        RESTORE_REFUSAL_SOURCE_UNREADABLE, STATE_PAUSING, BudgetPauseSuperseded,
                                        budget_pause_restore_refusal, budget_pause_row)
    from ouroboros.store import StoreBusy
    from ouroboros.task_custody import publication_fence
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, STATUS_CANCEL_REQUESTED, load_task_result
    from ouroboros.work_stop import continuation_refusal, hold_fact, refuse_continuation
    from ouroboros.working_checkpoint import InvalidWorkingCheckpoint, complete_pause_from_working
    from supervisor.events_budget import HOLD_RESTORE_REFUSED_PREFIX, _parking_lock, hold_budget_row
    from supervisor.queue_publication import mark_dirty_locked

    with queue._queue_lock:
        owed = [(task, record) for task in queue.PENDING if (record := settling_pause(task))]
    parks = 0
    for task, record in owed:
        if stop_requested():
            break
        task_id, attempt = str(task.get("id") or ""), int(record.get("task_attempt") or 0)
        root = pathlib.Path(task.get("budget_drive_root") or queue.DRIVE_ROOT)

        def same(task=task, record=record) -> bool:  # also asked inside a store transaction: never takes Q
            return (not stop_requested() and settling_pause(task) is record
                    and task.get("_attempt") == record.get("task_attempt")
                    and any(row is task for row in tuple(queue.PENDING)))

        def current(root=root, task_id=task_id, same=same) -> Dict[str, Any]:
            if not same() or _cancel_intent_active(root, task_id):
                return {}
            status = str((load_task_result(root, task_id, strict=True) or {}).get("status") or "")
            if status in _TRULY_TERMINAL_STATUSES or status == STATUS_CANCEL_REQUESTED:
                return {}
            return budget_pause_row(root, task_id)

        plain, parked, owner_park, owner_fence, lost = _unsettled(task), None, False, None, False
        try:
            if _cancel_intent_active(root, task_id):
                continue
            pause = budget_pause_row(root, task_id)
            if (pause.get("state") == STATE_PAUSING and not pause.get("source_ref")
                    and pause.get("pause_id") == record.get("pause_id") and int(pause.get("task_attempt") or 0) == attempt):
                with publication_fence(lambda same=same: not same()):  # the stops its death issued are only re-read
                    try:  # ``{}``: read, and this attempt has no working state; damaged raises: both prove it lost
                        lost = complete_pause_from_working(root, task_id, pause, attempt, current=current,
                                                           paused_at=record.get("observed_at"),
                                                           stops={"external_runs": record.get("external_runs")}) == {}
                    except InvalidWorkingCheckpoint:
                        lost = True
                        raise
            if not same():
                continue  # superseded, stopped or closed during the read: nothing more is read or written for it
            parked = park_saved_pause(plain, attempt, root, pause_source=str(record.get("pause_source") or ""),
                                      sleep_hold_reason=str(record.get("sleep_hold_reason") or HOLD_SAVED_SLEEP_RECOVERY),
                                      strict=True)
            refusal = "" if parked is not None else budget_pause_restore_refusal(root, plain)
            point = parked["_budget_pause"] if parked is not None else {}
            owner_park = point.get("scope") == "root" and point.get("reason") == "owner"
            if owner_park:  # read before Q, as a live park reads it
                from supervisor.events_budget import _owner_park_fence_id
                owner_fence = _owner_park_fence_id(root, point["root_task_id"])
        except (OSError, StoreBusy, BudgetPauseSuperseded):
            continue  # unanswered now, or the pause moved during the read: the next pass decides afresh
        except InvalidWorkingCheckpoint:
            log.warning("The working state of %s is damaged; its pause keeps no source", task_id, exc_info=True)
            refusal = RESTORE_REFUSAL_SOURCE_UNREADABLE
        except Exception:
            log.exception("Could not settle the pause of %s; it stays owed", task_id)
            continue
        if (lost and parked is None and isinstance(record.get("crash"), dict)
                and refusal in (RESTORE_REFUSAL_SOURCE_MISSING, RESTORE_REFUSAL_SOURCE_UNREADABLE)
                and _end_lost_pause(queue, task, record, root, pause, same)):
            continue  # ended as its worker death, or owed to the next pass; a stronger owner leaves it to the hold
        if parked is None and (not refusal or refusal == RESTORE_REFUSAL_RECORD_UNREADABLE
                               or _cancel_intent_active(root, task_id)):
            continue
        projected: Dict[str, Any] = {}
        with _parking_lock() as revoked:
            if not same():
                continue
            marker = _unsettled(task)["_budget_pause"]  # a newer refusal over the row keeps its word
            if parked is not None:
                if any(task.get(key) != plain.get(key) for key in {*task, *plain} - {"_budget_pause"}):
                    continue  # changed beside its pause during the read: the next pass parks the fresh row
                if task["_budget_pause"].get("fence_id"):  # the latch raised for this row stays its own
                    parked["_budget_pause"].setdefault("fence_id", task["_budget_pause"]["fence_id"])
                if isinstance(marker.get("refusal"), dict):
                    refuse_continuation(parked, marker["refusal"])
                task.clear()
                task.update(parked)
                _bind_settled_park_locked(queue, task, record, owner_park, owner_fence, revoked)
                parks += 1
            else:  # its decision on this pause and attempt stays with the row through every later load
                task["_budget_pause"] = {**marker, "settled": {
                    "pause_id": str(record.get("pause_id") or ""), "task_attempt": attempt, "outcome": refusal}}
                if not isinstance(marker.get("refusal"), dict):  # only its own decision reaches the result
                    hold_budget_row(task, reason=HOLD_RESTORE_REFUSED_PREFIX + refusal,
                                    detail="the pause could not be completed from the work saved before it",
                                    extra={"pause_id": str(record.get("pause_id") or ""),
                                           "root_task_id": str(task.get("root_task_id") or task_id)})
                    if hold_fact(task) is None:
                        projected = continuation_refusal(task)
                        task[REFUSAL_UNSAID] = {"attempt": attempt, "refusal": dict(projected)}
            mark_dirty_locked("archive_recovery")
        if projected:
            _project_refusal(queue, task, attempt, projected, root)
        if owner_park:  # its tree's census looks again now that this member is saved
            from supervisor.owner_pause_control import mark_tree_changed
            mark_tree_changed(str(task.get("root_task_id") or task_id))
        queue.append_jsonl(queue.DRIVE_ROOT / "logs" / "supervisor.jsonl", {
            "ts": utc_now_iso(), "type": "archive_recovery_pause_settled", "task_id": task_id,
            "pause_id": record.get("pause_id"), "pause_source": record.get("pause_source"),
            "observed_at": record.get("observed_at"), "outcome": "parked" if parked is not None else refusal})
    if parks:
        publish_pending_parks(queue, "archive_recovery")


def retain_sleep_checkpoint(root: pathlib.Path, task_id: str, attempt: int, *, direct: bool = False) -> Dict[str, Any]:
    """Move a validated warm sleep to the existing single-use exact pause owner.

    Conversion is CAS-bound to the full owner-wait row. The original source is
    retained; its cognition is copied unchanged with the new pause identity.
    """
    import json
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.owner_wait import saved_sleep_checkpoint
    from ouroboros.budget_pause import budget_pause_row, set_budget_pause, STATE_PAUSED, RAIL_MODEL_SLEEP

    wait, state = saved_sleep_checkpoint(root, task_id, attempt)
    if not wait:
        raise ValueError("saved_sleep_checkpoint_unavailable")
    old = budget_pause_row(root, task_id)
    pause_id = "sleep-" + wait["wait_id"]
    state = {**state, "pause_id": pause_id, "reason": "sleep", "rail": RAIL_MODEL_SLEEP, "scope": "task"}
    source = store_actor_source_bytes(root, task_id, category="context_checkpoints",
        source_id="budget-pause-" + pause_id, data=json.dumps(state, ensure_ascii=False).encode(), extension="json")
    pause = {"pause_id": pause_id, "pause_generation": int(old.get("pause_generation") or 0) + 1,
             "task_attempt": attempt, "state": STATE_PAUSED, "reason": "sleep", "rail": RAIL_MODEL_SLEEP,
             "scope": "task", "source_ref": source, "retained_owner_wait_id": wait["wait_id"],
             "sleep": {**wait["sleep"], "interaction_seen": state.get("sleep_interaction_seen") or {}},
             "sleep_seen": state.get("seen") or [],
             "execution_drive_root": wait.get("execution_drive_root"), "started_at": wait.get("started_at"),
             "paused_at": float(wait.get("sleep_started_at") or time.time()),
             "paused_duration_sec": float(wait.get("budget_paused_sec") or 0),
             "model_wait_quota_clock": wait.get("model_wait_quota_clock") or {},
             "is_direct_chat": direct,
             "exact_continuation": True, "auto_resume": False, "replay_safe": False}
    return set_budget_pause(root, task_id, pause, expected_owner_wait=wait,
        expected_pause_id=str(old.get("pause_id") or ""), expected_state=str(old.get("state") or ""),
        expected_grant_id=str((old.get("grant") or {}).get("grant_id") or ""))


def restart_held(task: Any) -> bool:
    """Whether this queued row carries an UNRELEASED owner-Restart hold."""
    from ouroboros.work_stop import current_stop

    return current_stop(task).get("door") == "owner_restart"


_DISPATCH_CARRIERS = ("_owner_wait_resume", "_budget_pause_resume", "_terminalization_retry")


def never_started(task: Any) -> bool:
    """A queued row that never dispatched: first attempt, no continuation carrier.

    Retry rows (a later attempt), owner-wait handoffs, exact pauses and grant
    carriers all describe work that already ran; they keep their own rules.
    """
    return bool(isinstance(task, dict) and str(task.get("id") or "") and task.get("admitted_dispatch") == "none"
                and not task.get("_working_recovery") and not any(task.get(key) for key in _DISPATCH_CARRIERS))


def hold_after_stop(task: Dict[str, Any], drive_root: Any, reason: str, *,
                    existing_result_only: bool = False) -> Dict[str, Any]:
    """Hold recovered sleep or an owner's stop, preserving stronger prior holds. ``existing_result_only`` projects the
    hold onto an existing card only: a row without one keeps its queue row as its only record."""
    from supervisor.events_budget import hold_budget_row
    from ouroboros.work_stop import door_can_replace, provisional_warm_hold

    if door_can_replace(task, reason) or provisional_warm_hold(task):
        hold_budget_row(task, reason=reason, detail="saved work held until an explicit Resume",
                        extra={"root_task_id": str(task.get("root_task_id") or task.get("id") or "")},
                        result_root=pathlib.Path(task.get("budget_drive_root") or drive_root),
                        existing_result_only=existing_result_only)
    return task


# --- the kill_workers consumers ------------------------------------------------------------
#
# ``kill_workers`` calls these under the queue lock AFTER every worker was
# signalled, so retention adds no prerequisite before a Panic's kill.

def park_saved_running_rows(running: Dict[str, Any], pending: List[Dict[str, Any]],
                            preserve: Iterable[str], drive_root: Any, *,
                            sleep_hold_reason: str = HOLD_SAVED_SLEEP_RECOVERY, revoked=None) -> List[str]:
    """Park saved pauses in PENDING before any stop can end them, even if the park event never arrived.
    Return their ids. Remaining RUNNING rows follow normal interruption rules."""
    preserved = set(preserve or ())
    parked_ids: List[str] = []
    for task_id, meta in list(running.items()):
        if task_id in preserved or not isinstance(meta, dict) or not isinstance(meta.get("task"), dict):
            continue
        task = meta["task"]
        before = pause_ids(task)
        parked = park_saved_pause(task, int(meta.get("attempt") or task.get("_attempt") or 1),
                                  pathlib.Path(task.get("budget_drive_root") or drive_root),
                                  pause_source="stopped_during_pausing", sleep_hold_reason=sleep_hold_reason)
        if parked is None:
            continue
        if unseen_pause(parked, before):
            _latch_unseen_pause(parked, revoked)
        running.pop(task_id, None)
        if not any(isinstance(row, dict) and str(row.get("id") or "") == str(task_id) for row in pending):
            pending.append(parked)
        parked_ids.append(str(task_id))
    return parked_ids


def retained_pending(task: Dict[str, Any], *, sleep_hold_reason: str = "", revoked=None) -> bool:
    """Keep pauses and earlier holds, revoking unused grants. A saved warm sleep always waits for Resume.
    Panic and owner Restart also hold cold sleeps and marker-less failed conversions."""
    from supervisor import queue as q
    from supervisor.exact_resume_publication import restore_released_hold

    if isinstance(task.get("_budget_pause_resume"), dict):
        from supervisor.budget_resume import revoke_exact_budget_resume

        before = pause_ids(task)
        revoke_exact_budget_resume(task, "restart_before_dispatch", door=sleep_hold_reason)
        if unseen_pause(task, before):
            _latch_unseen_pause(task, revoked)
    pause = task.get("_budget_pause")
    saved = isinstance(pause, dict) and pause.get("exact_continuation") is True
    from supervisor.events_budget import budget_hold_fact
    from ouroboros.work_stop import reason_policy, record_policy

    hold = budget_hold_fact(task)
    if sleep_hold_reason and ((saved and pause.get("reason") in {"sleep", "authority"}
                               and reason_policy(sleep_hold_reason).get("replaces_door", True))
                              or record_policy(hold).get("door_replaceable")):
        hold_after_stop(task, q.DRIVE_ROOT, sleep_hold_reason)
    elif saved and sleep_hold_reason and not hold:
        restore_released_hold(task, {}, {}, q.DRIVE_ROOT, sleep_hold_reason)
    if saved or isinstance(pause, dict) or hold is not None:
        return True
    if task.get("_working_recovery") or task.get("_owner_wait_resume"):
        return False  # this stop's return transaction still decides saved work/waits
    from supervisor.budget_resume import newer_continuation_basis

    try:
        return newer_continuation_basis(task, q.DRIVE_ROOT)
    except (OSError, ValueError, TypeError, RuntimeError):
        return True  # boot/tick must re-read unknown custody before deciding


def child_of_interrupted(task: Dict[str, Any], running_ids: Iterable[str], interrupted_roots: Iterable[str]) -> bool:
    """A never-started child whose parent (or root) this stop interrupts."""
    parent_id = str(task.get("parent_task_id") or "")
    return bool(parent_id and (parent_id in set(running_ids)
                               or str(task.get("root_task_id") or "") in set(interrupted_roots)))


def hold_never_started(task: Dict[str, Any], running_ids: Iterable[str], interrupted_roots: Iterable[str]) -> bool:
    """Retain queued work on owner Restart; unknown dispatch stays unresolved.

    The legacy entry-point name is shared with kill_workers. Missing evidence
    is held without cancellation or a fabricated ``admitted_dispatch=none``;
    only positively never-started rows get the selectable Restart hold.
    """
    from supervisor import queue as q
    from supervisor.events_budget import HOLD_OWNER_RESTART, hold_budget_row

    if any(task.get(key) for key in _DISPATCH_CARRIERS):
        return False
    if never_started(task):  # same id, no dispatch; a row under another typed hold keeps it and its release rule
        hold_after_stop(task, q.DRIVE_ROOT, HOLD_OWNER_RESTART)
    elif "admitted_dispatch" in task:
        return False  # recorded possible dispatch keeps the ordinary interruption path
    else:
        hold_budget_row(task, reason="dispatch_outcome_unknown",
                        extra={"refusal_basis": "dispatch_unconfirmed"},
                        detail="an assignment may have reached a worker; reconcile its receipt before resuming",
                        result_root=pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT))
    return True


def held_ids(pending: Iterable[Any]) -> List[str]:
    return [str(task.get("id") or "") for task in pending if restart_held(task)]


# --- saved work across a stop (owner 2026-10-08: quizzes d2f7532b, a524d73f, 62a41a04) ------
#
# A UI Restart, a planned restart and a managed update RETURN the work that was
# active or runnable — but only under the fresh restart transaction the door
# prepared and the launcher (or a direct exec successor) acknowledged: that
# transaction names every returning id. Every other stop — Quit, an external
# signal, an application crash, Panic, a restart whose exit was never
# acknowledged — keeps the same saved work HELD under ``saved_work_hold`` for an
# explicit Resume, at any age. Neither lifts an earlier Pause, Stop, budget,
# sleep or deadline hold; a row without saved work keeps its old path.

def presence_turn(task: Any, root: Any = None) -> bool:
    """A correspondent's Presence turn no door named: its place's, never the owner's saved work to hold, fence or
    stop. A returning door names every text turn (``prepare_restart_returns``) and boot continues it; without a name
    nobody in its place could press Resume (``restart_returns.ends_with_its_place``). One the owner moved to a Project
    as text (``presence_carrier.moved_text_turn``, its binding read under ``root``) is that Project's work (#2566)."""
    from ouroboros.presence_carrier import moved_text_turn
    from ouroboros.task_carrier import execution_kind

    if not (isinstance(task, dict) and execution_kind(task) == "presence"):
        return False
    root = root or task.get("drive_root") or task.get("budget_drive_root")
    return not (root and moved_text_turn(root, str(task.get("id") or task.get("task_id") or ""), task.get("metadata")))


def working_saved(root: Any, task_id: str, attempt: int, *, task: Optional[Dict[str, Any]] = None) -> bool:
    """Whether the attempt left a working checkpoint (a stat; validity is checked at freeze),
    or is parked on a question/review wait whose own source is this attempt's saved state."""
    from ouroboros.task_results import load_task_result
    from ouroboros.working_checkpoint import _carry_recovery, checkpoint_path

    try:
        if checkpoint_path(pathlib.Path(root), str(task_id), int(attempt)).is_file():
            return True
        if task and _carry_recovery(root, {**task, "_attempt": attempt}, task_id, task_id, attempt, "app_stop"):
            return True
        wait = (load_task_result(pathlib.Path(root), str(task_id), strict=True) or {}).get("owner_wait") or {}
        return bool(wait.get("state") == "waiting" and wait.get("reason") in {"owner", "review"}
                    and wait.get("source_ref") and int(wait.get("task_attempt") or 0) == int(attempt))
    except Exception:
        return False


def attach_preserved_successor_source(
    drive_root: Any, task_id: str, successor: Dict[str, Any], prior_task: Dict[str, Any], attempt: int,
) -> None:
    """Freeze a stopped successor's cognition, retaining a gap if freezing fails.

    Preserved successors bypass boot's RUNNING-row recovery. Native owner waits
    already carry their source and keep their attempt, so need no second freeze.
    """
    if isinstance(successor.get("_owner_wait_resume"), dict):
        return
    from ouroboros.working_checkpoint import attach_recovery

    root = pathlib.Path(prior_task.get("budget_drive_root") or drive_root)
    saved = working_saved(root, task_id, attempt, task=prior_task)
    if not attach_recovery(root, successor, source_task_id=task_id, from_attempt=attempt,
                           cause="restart", prior_task=prior_task, retain_unavailable=True) and saved:
        successor.setdefault("_working_recovery", {
            "source_task_id": task_id, "from_attempt": attempt, "cause": "restart"})


def _txn():
    from ouroboros import delegate_recovery as dr

    return dr


# A kept RUNNING row's attempt died with the stop; the next boot owns it. A managed
# update keeps this process ticking until its restart, so no timeout rail may reap,
# retry or ask that dead attempt to finalize in the meantime.
RETAINED_FOR_BOOT = "retained_for_boot"

# Process-local custody for an update that may abort without a boot. Keep the
# original process handles: a retained marker (or a later pool's exit census)
# does not prove these attempts dead. The ordinary snapshot remains durable owner.
_update_returns: Dict[str, Any] = {}


def capture_update_returns(drive_root: Any, running: Dict[str, Any], workers: Dict[int, Any], *,
                           return_ids: Iterable[str]) -> Dict[str, Any]:
    """Capture this update's attempts and pre-stop eligibility, before pool teardown."""
    global _update_returns
    if any(meta.get(RETAINED_FOR_BOOT) for meta in running.values() if isinstance(meta, dict)):
        raise RuntimeError("previous update return handoff is still unresolved")
    returning = set(return_ids)
    _update_returns = {"root": pathlib.Path(drive_root), "running": running, "quiesced": False,
        "supervisor_pid": os.getpid(),
        "rows": {task_id: {"meta": meta, "attempt": int(meta.get("attempt") or
                    (meta.get("task") or {}).get("_attempt") or 1),
                    "proc": getattr(workers.get(meta.get("worker_id")), "proc", None),
                    "returning": task_id in returning}
                 for task_id, meta in running.items() if isinstance(meta, dict)}}
    return _update_returns


def captured_worker_ended(meta, captured):
    """One exit proof for both the stopped worker's files and its return after an abort."""
    try:
        return (meta is captured["meta"] and int(meta.get("attempt") or (meta.get("task") or {}).get("_attempt") or 1)
                == captured["attempt"] and captured["proc"] is not None and captured["proc"].is_alive() is False)
    except Exception:
        return False


def recover_aborted_update(drive_root: Any, running: Dict[str, Any], pending: List[Dict[str, Any]]) -> bool:
    """Transfer only this process's quiesced update cohort to normal queue custody.

    Called with the queue lock, before opening writers; never by pool startup.
    This is explicit abort authority, not a fabricated launcher acknowledgement.
    A failed snapshot keeps the gate closed and the same successors for retry.
    """
    global _update_returns
    from supervisor import queue, task_dispatch
    from supervisor.events_budget import HOLD_SAVED_WORK, budget_hold_fact, hold_budget_row

    batch = _update_returns
    if batch and batch["supervisor_pid"] != os.getpid():
        # A forked resolver can clear its local latch, never its parent's queue.
        # The supervisor's task_done release performs the actual handoff.
        return True
    if batch.get("running") is not running or batch.get("root") != pathlib.Path(drive_root):
        # No captured authority may adopt a row retained by a different stop.
        return not any(meta.get(RETAINED_FOR_BOOT) for meta in running.values() if isinstance(meta, dict))
    if not batch["quiesced"]:
        return False
    for task_id, meta in running.items():
        if isinstance(meta, dict) and meta.get(RETAINED_FOR_BOOT) and (
                task_id not in batch["rows"] or meta is not batch["rows"][task_id]["meta"]):
            return False
    from supervisor.active_activity import get_direct_activity_registry

    live_direct = {str(entry.activity_id) for entry in get_direct_activity_registry().actors()}
    selected = {}
    for task_id, captured in batch["rows"].items():
        if task_id in live_direct:
            continue
        meta = running.get(task_id)
        if meta is not captured["meta"] or not meta.get(RETAINED_FOR_BOOT):
            continue
        if not captured_worker_ended(meta, captured):
            return False
        if any(task.get("id") == task_id for task in pending):
            return False  # ambiguous custody must not replace either row
        selected[task_id] = meta
    # A late exact Pause still wins, using the same park seam as shutdown.
    first_returned = len(pending)
    for task_id in park_saved_running_rows(selected, pending, (), drive_root):
        running.pop(task_id, None)
    door = "panic" if panic_recorded(drive_root) else "update_aborted"
    from supervisor.update_quiz_turn import requires_quiz_reader
    returning = [] if door == "panic" else [tid for tid, meta in selected.items()
        if batch["rows"][tid]["returning"] or requires_quiz_reader(meta["task"])]
    recovered = {task["id"]: task for task in recover_saved_running(
        selected.values(), drive_root, transaction={"return_ids": returning}, cause="update_aborted", stop_door=door)}
    for task_id, meta in selected.items():
        task = recovered.get(task_id)
        if task is None:
            # Never turn an unreadable source, Stop, or failed lineage into a
            # fresh prompt. Normal assignment settles Stop/terminal authority;
            # all other failures remain explicitly held with their old locator.
            task = dict(meta["task"])
            task["_attempt"] = batch["rows"][task_id]["attempt"] + 1
            task.setdefault("_working_recovery", {"source_task_id": task_id,
                "from_attempt": batch["rows"][task_id]["attempt"], "cause": "update_aborted"})
            if door == "panic" or budget_hold_fact(task) is None:
                # The stop matrix keeps stronger, independent holds intact.
                hold_budget_row(task, reason=HOLD_SAVED_WORK,
                    detail="update aborted; saved work recovery could not be verified",
                    extra={"door": door},
                    result_root=pathlib.Path(task.get("budget_drive_root") or drive_root), existing_result_only=True)
        # Reuse restore admission for the original scope, lineage, deadline and
        # exact next-attempt source; recovery itself grants none of those gates.
        task.setdefault("_project_admission_restore_hold", {
            "reason": "project_routing_fence_lookup_failed",
            "detail": "Saved work from the aborted update awaits original admission verification."})
        if prior := batch["rows"][task_id].get("_prior_terminal_unchecked"):
            task["_prior_terminal_unchecked"] = prior
        pending.append(task)
        running.pop(task_id, None)
        # #1183: this captured process is proven dead; its own active fence must not
        # cancel or refuse the successor that continues its work.
        from supervisor.queue_transitions import release_ended_attempt_fences_locked
        release_ended_attempt_fences_locked(queue.ACCEPTANCE_FENCES, task_id,
                                            task_attempt=batch["rows"][task_id]["attempt"],
                                            pid=getattr(batch["rows"][task_id]["proc"], "pid", None),
                                            paused_roots=queue.BUDGET_ROOT_FENCES)
    task_dispatch.restore_progress_ancestors(pending[first_returned:], pending,
        (row.get("task") for row in running.values() if isinstance(row, dict)))
    from ouroboros.presence_carrier import adopt_saved_records
    adopt_saved_records(pending[first_returned:], drive_root)
    # None: the saved queue this process never took into custody stays on disk as it is (durable).
    if queue.publish_queue_snapshot(reason="update_abort_handoff") is False:
        return False
    _update_returns = {}
    return True


def retain_saved_running(running: Dict[str, Any], preserve: Iterable[str], drive_root: Any, *,
                         pending=None, dead_workers=()) -> List[str]:
    """Keep saved work in RUNNING; an incompatible D5 seed needs the older reader's pending lane instead."""
    from ouroboros.presence_carrier import call_turn
    from supervisor.restart_returns import its_places_alone, queued_stopped_seed
    from supervisor.task_admission import SEED_RETURN, seed_returnable
    from supervisor.update_quiz_turn import QUIZ_READER, requires_quiz_reader
    kept, lineage, seeds, queue_seeds, preserved = [], {}, {}, {}, set(preserve or ())
    door = _txn().active_restart_transaction(drive_root)
    named = set(door.get("return_ids") or [])  # D5: decide on the dead attempt now; a later missing file proves nothing.
    for task_id, meta in dict(running or {}).items():
        task = meta.get("task") if isinstance(meta, dict) and isinstance(meta.get("task"), dict) else {}
        root = pathlib.Path(task.get("budget_drive_root") or drive_root)
        attempt = int(meta.get("attempt") or task.get("_attempt") or 1) if task else 0
        if (not task or task_id in preserved or _cancel_intent_active(root, task_id)
                or (task_id not in named or call_turn(task)) and its_places_alone(task, drive_root)):
            continue
        if not working_saved(root, task_id, attempt, task=task):
            held_seed = (door.get(QUIZ_READER) is False and _txn()._preparing_here(door)
                         and pending is not None and (meta.get("worker_id"), task_id) in dead_workers
                         and requires_quiz_reader(task) and not any(row.get("id") == task_id for row in pending))
            if not (task_id in named or held_seed) or not seed_returnable(root, task, attempt):
                continue
            seeds[str(task_id)] = {"source_task_id": str(task_id), "from_attempt": attempt}
            if held_seed:
                queue_seeds[str(task_id)] = queued_stopped_seed(task, meta, seeds[str(task_id)])
        kept.append(str(task_id))
        lineage[str(task_id)] = {str(task.get("parent_task_id") or ""), str(task.get("root_task_id") or "")}
    # Invariant 19: interrupt orphans, but keep children of a separately preserved question/review handoff.
    interrupted = {str(task_id) for task_id in running} - preserved
    while True:
        orphaned = [task_id for task_id in kept
                    if (lineage[task_id] - {"", task_id}) & (interrupted - set(kept))]
        if not orphaned:
            for task_id in kept:
                if task_id in queue_seeds:
                    # This generation can dispatch on abort; a successor needs its own name or Resume.
                    pending.append(queue_seeds[task_id])
                    running.pop(task_id)
                    continue
                running[task_id][RETAINED_FOR_BOOT] = True
                if task_id in seeds:
                    running[task_id]["task"][SEED_RETURN] = seeds[task_id]
            return kept
        kept = [task_id for task_id in kept if task_id not in orphaned]


def saved_step_refusal(task: Dict[str, Any], drive_root: Any, *, read=None) -> str:
    """Why a possible dispatch cannot return as the next attempt of this exact saved step."""
    from supervisor.task_admission import working_resume_refusal

    if not isinstance(task.get("_working_recovery"), dict):
        return "dispatch_unconfirmed"
    if read is not None:  # an unreadable proof for a selected return does not become a manual hold
        return _frozen_step_refusal(task, pathlib.Path(task.get("budget_drive_root") or drive_root), read=read)
    try:
        return working_resume_refusal(task, drive_root)
    except Exception:
        log.warning("Saved continuation of %s could not be proven", task.get("id"), exc_info=True)
        return "resume_evidence_unavailable"


def continues_saved_step(task: Dict[str, Any], drive_root: Any) -> bool:
    return not saved_step_refusal(task, drive_root)


def prepare_restart_returns(drive_root: Any, running: Dict[str, Any], pending: List[Dict[str, Any]], *,
                            transaction_id: str, direct: Iterable[Dict[str, Any]] = (),
                            owner_wait_ids: Iterable[str] = (), delegate_ids: Iterable[str] = (),
                            extension_only: bool = False, quiz_reader: bool | None = None) -> set:
    """Name eligible saved work, exact handoffs and runnable queue rows into this door's receipt.

    Both selections add names; only a proved exit lends them to boot. An unreadable receipt is never rewritten
    as a new one (#5136). A deferred quiz opening needs the receiver's interval reader, even when already active."""
    from ouroboros.delegate_recovery import planned_handoff_name
    from ouroboros.delegate_restart_records import RestartLook, pending_name, receiver_revoked
    from ouroboros.owner_wait import restore_owner_wait_allowed
    from ouroboros.presence_carrier import call_turn
    from ouroboros.work_stop import archive_source_state
    from ouroboros.working_checkpoint import live_park
    from supervisor.events_budget import budget_hold_fact
    from supervisor.task_admission import ADMISSION_RECEIPT_HOLD, seed_returnable
    from supervisor.update_quiz_turn import QUIZ_READER, requires_quiz_reader

    returns, kept = set(), {RETAIN_SAVED, RETAIN_UNUSED_GRANT, RETAIN_SLEEP, RETAIN_OWNER_PAUSE}
    revoked_at_selection = receiver_revoked()
    active = [(str(task_id), meta["task"], int(meta.get("attempt") or meta["task"].get("_attempt") or 1))
              for task_id, meta in dict(running or {}).items()
              if isinstance(meta, dict) and isinstance(meta.get("task"), dict) and meta["task"]]
    active += [(str(record.get("id") or ""), record, int(record.get("_attempt") or 1))
               for record in direct or () if isinstance(record, dict)]
    look = RestartLook(drive_root)
    reader = quiz_reader
    try:
        door = look.decision()
    except (OSError, ValueError):
        door, reader = {}, False  # no quiz compatibility from an unread receipt; the final writer rechecks
    same = door.get("transaction_id") == transaction_id
    if reader is None and same:
        reader = door.get(QUIZ_READER)
    quiz_ids = {tid for tid, task, _ in active if requires_quiz_reader(task)}
    blocked = quiz_ids if reader is False else set()
    owner_wait_ids = set(owner_wait_ids) - blocked | (waits_of_door(pending, transaction_id) if reader else set())
    for task_id, task, attempt in active:
        root = pathlib.Path(task.get("budget_drive_root") or drive_root)
        if not task_id or task_id in blocked or task_id in owner_wait_ids or call_turn(task):
            continue
        placed = presence_turn(task, drive_root)  # a wait begun since the look above: unnamed, nobody could release it
        try:
            # A native wait not prepared above stays held. An earlier checkpoint is not another way to name it.
            if not placed and live_park(root, task_id, attempt) == "owner_wait":
                continue
        except (OSError, ValueError, TypeError, RuntimeError):
            log.warning("Saved work of %s could not read its park for Restart", task_id, exc_info=True)
            continue
        # A correspondent's turn is named while it runs, whatever it has saved: a step it saves before the kill returns too.
        if ((placed or working_saved(root, task_id, attempt, task=task)
             or seed_returnable(root, task, attempt)) and pause_retention(root, task_id, attempt) not in kept):
            returns.add(task_id)
    queue_ids, pending_handoffs = set(), set()
    manual = same and door.get("door") == "owner_restart"
    for task in pending or ():
        # A row still held for its receipt is not yet accepted: its presence names nothing, and unnamed it is held
        # after the Restart like other undecided work; once its receipt lands the hold has ended.
        if (not isinstance(task, dict) or budget_hold_fact(task) is not None
                or isinstance(task.get("_budget_pause"), dict) or task.get("_owner_hold")
                or task.get(ADMISSION_RECEIPT_HOLD)):
            continue
        task_id = str(task.get("id") or "")
        root = pathlib.Path(task.get("budget_drive_root") or drive_root)
        if not task_id or _cancel_intent_active(root, task_id):
            continue
        if requires_quiz_reader(task):
            quiz_ids.add(task_id)
            if reader is False:  # unnamed at the receiver; this body can still run it on abort
                continue
        try:
            if (isinstance(wait := task.get("_owner_wait_resume"), dict) and wait.get("restart_transaction_id")
                    and not (manual and wait.get("reason") == "sleep")
                    and restore_owner_wait_allowed(drive_root, task, naming=True, boot_look=look)):
                pending_handoffs.add(pending_name(wait["restart_transaction_id"], task_id))
                queue_ids.add(task_id)
            if not manual and not never_started(task) and (named := planned_handoff_name(drive_root, task, pre_adopted=False, look=look)):
                pending_handoffs.add(named)
                queue_ids.add(task_id)
            # A successor still owed its exact digest's read waits named, as it was: no archive read, no new right.
            if (never_started(task) or returned_before_body(task) or archive_source_state(task) == "waiting"
                    or continues_saved_step(task, root)):
                queue_ids.add(task_id)
        except Exception:
            log.warning("Saved queued work of %s could not authorize a Restart return", task_id, exc_info=True)
    recorded = record_named_returns(drive_root, transaction_id, extension_only=extension_only, quiz_reader=quiz_reader,
                                    revoked_at_selection=revoked_at_selection,
                                    cut=pending, other_visible={task_id for task_id, *_ in active}, quiz_ids=quiz_ids,
                                    task_ids=returns | owner_wait_ids | (set(delegate_ids) - blocked),
                                    return_ids=returns, queue_ids=queue_ids,
                                    **({"pending_handoffs": pending_handoffs} if pending_handoffs else {}))
    return returns if recorded else set()


def name_late_returns(drive_root: Any, transaction_id: str, *, quiz_reader: bool | None = None) -> set:
    """Extend the still-prepared receipt after workers are down, using the remainder of the door's one wait."""
    from ouroboros.delegate_restart_records import receiver_revoked
    from supervisor import workers
    from supervisor.queue import QueueReturnCut, close_durable_admissions, settle_durable_admissions

    try:
        tx = _txn().active_restart_transaction(drive_root)
        if (tx.get("transaction_id"), tx.get("status")) != (transaction_id, "prepared") or not transaction_id:
            return set()
        # Publish reader proof BEFORE taking the cut. A durable receipt released after the cut can now extend it;
        # one released before the proof was published is already visible to the cut. Neither path enqueues again.
        if quiz_reader is not None and (receiver_revoked() or not record_named_returns(
                drive_root, transaction_id, extension_only=True, revoked_at_selection=False, quiz_reader=quiz_reader)):
            return set()
        decided = {str(tid) for key in ("task_ids", "return_ids", "queue_ids") for tid in tx.get(key) or []}
        settle_durable_admissions(late=True)
        with workers._queue_lock:  # memory only: the rows as the stop left them
            close_durable_admissions(update_return_id=transaction_id)
            late = {tid: meta for tid, meta in workers.RUNNING.items() if str(tid) not in decided}
            queued = QueueReturnCut((task for task in workers.PENDING if str((task or {}).get("id") or "") not in decided),
                                    visible=workers.PENDING)
        return prepare_restart_returns(drive_root, late, queued, transaction_id=transaction_id, extension_only=True)
    except Exception:
        log.warning("Naming late work into restart %s did not finish; some names may be saved", transaction_id,
                    exc_info=True)
        return set()


def _recovery_source(root: pathlib.Path, task: Dict[str, Any], attempt: int, cause: str, *, read=None) -> bool:
    """Attach the frozen working checkpoint, or a parked question/review wait's exact source."""
    from ouroboros.task_results import load_task_result
    from ouroboros.working_checkpoint import SOURCE_OWNER_WAIT, _read_once, attach_recovery, recorded_park

    task_id = str(task.get("id") or "")
    read = read or _read_once
    stored = read(load_task_result, root, task_id, strict=True) or {}
    if recorded_park(stored, attempt) == "owner_wait":
        wait = stored["owner_wait"]
        if wait.get("state") != "waiting" or wait.get("reason") not in {"owner", "review"} or \
                int(wait.get("task_attempt") or 0) != int(attempt):
            return False
        # The wait's OWN continuation source, named as such (never posing as a rolling state).
        task["_working_recovery"] = {"source_kind": SOURCE_OWNER_WAIT, "source_ref": wait["source_ref"],
                                     "wait_id": str(wait.get("wait_id") or ""), "source_task_id": task_id,
                                     "from_attempt": int(attempt), "boundary": f"{wait['reason']}_wait",
                                     "seq": 0, "saved_at": str(wait.get("parked_at") or ""), "cause": cause,
                                     "started_at": wait.get("started_at"),
                                     "model_wait_quota_clock": wait.get("model_wait_quota_clock") or {},
                                     "budget_paused_sec": float(wait.get("budget_paused_sec") or 0)}
        return bool(task["_working_recovery"]["wait_id"])
    return attach_recovery(root, task, source_task_id=task_id, from_attempt=attempt, cause=cause,
                           prior_task={**task, "_attempt": attempt}, retain_unavailable=True, read=read)


def _record_refused_returns(drive_root: Any, refused: Dict[str, str], cause: str) -> None:
    """A return the acknowledged transaction promised but restore could not honour, and why."""
    if not refused:
        return
    from ouroboros.utils import append_jsonl

    log.warning("Promised restart returns not recovered (%s): %s", cause, refused)
    try:
        append_jsonl(pathlib.Path(drive_root) / "logs" / "supervisor.jsonl",
                     {"ts": utc_now_iso(), "type": "restart_return_refused", "cause": cause, "refused": refused})
    except Exception:
        log.debug("restart_return_refused not recorded", exc_info=True)


_SCHEDULE_CONTROLS = ("_owner_hold", "_consciousness_continuation")  # what restore_verdict reads onto its probe
_STRONGER_CARRIERS = ("_budget_pause", "_budget_pause_resume", "_owner_wait_resume")  # a hold would drop these
# A change of any of these on the row voids the read; ``_resume_selection`` is compared, never a carrier.
_ARCHIVE_GUARDED = _SCHEDULE_CONTROLS + _STRONGER_CARRIERS + ("_budget_pause_hold", "_resume_selection")


def _archive_owner(root: pathlib.Path, task_id: str, prior: int, stored: Optional[Dict[str, Any]] = None) -> str:
    """The stronger owner the durable records already name for the dead attempt an owed rolling read continues:
    ``task_terminal``, ``cancel_requested`` (an accepted Stop, read as restore reads it; a closure that owns only a
    parked row is none), ``answer_registered``, ``saved_park`` or ``""``. Metadata only, never the archive; raises
    when they cannot answer now (an unreadable delivery registry or Stop authority proves no owner)."""
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, STATUS_CANCEL_REQUESTED, load_task_result
    from ouroboros.working_checkpoint import final_answer_registered, recorded_park
    from supervisor.ended_work_helpers import restore_custody_owns

    stored = stored if stored is not None else (load_task_result(root, task_id, strict=True) or {})
    status = stored.get("status") if stored.get("task_id") == task_id else None
    if status in _TRULY_TERMINAL_STATUSES:
        return "task_terminal"
    if status == STATUS_CANCEL_REQUESTED or restore_custody_owns(root, task_id):
        return "cancel_requested"
    if final_answer_registered(root, task_id, strict=True):
        return "answer_registered"
    return "saved_park" if recorded_park(stored, prior) else ""


def _frozen_step_refusal(task: Dict[str, Any], root: pathlib.Path, *, read=None) -> str:
    """``saved_step_refusal`` over a source the archive duty froze: the same proofs, but only bytes read as missing,
    corrupt or unverifiable answer ``saved_work_unverified``; any other failure raises and the duty asks again."""
    from ouroboros.evidence_packs import SidecarCorrupt
    from ouroboros.task_results import load_task_result
    from ouroboros.working_checkpoint import _read_once, recovery_source_for_task
    from supervisor.schedule_occurrence import unanswered_read
    from supervisor.task_admission import _working_attempt_refusal

    read = read or _read_once
    try:
        source = read(recovery_source_for_task, root, task)
    except (FileNotFoundError, SidecarCorrupt, ValueError, TypeError, KeyError) as exc:
        if unanswered_read(exc):  # e.g. a sidecar read that failed on a temporary OSError (its ``__cause__``)
            raise
        log.warning("Frozen source of %s cannot be verified", task.get("id"), exc_info=True)
        return "saved_work_unverified"
    if not source:
        return "saved_work_unverified"
    return _working_attempt_refusal(task, read(load_task_result, root, str(task.get("id") or ""), strict=True) or {}, source)


def freeze_pending_checkpoints(queue: Any, *, stop_requested: Any = None) -> None:
    """Resolve a boot-time rolling read the archive could not answer before it can authorize a launch: the queued
    half of the archive recovery duty (``queue_snapshot.settle_archive_recovery``), off the loop, never an
    assignment's. A stronger owner the records name (terminal, Stop, a registered answer, a saved park), read before
    the archive and again after each of its reads, ends the duty and leaves no source to replay; a park or return
    already chosen on the row keeps its own marker. Otherwise a successful freeze fixes the source on the row once; a
    dispatch decision that is read (its refusal included) ends the duty, and anything else keeps the digest (no
    launch), read again over that same source. A closed generation (``stop_requested``) reads and applies nothing.
    The refusal this duty decides itself reaches the row's stored result outside Q (``_project_refusal``); an
    owner the records name keeps its own writer."""
    from copy import deepcopy

    from ouroboros.store import acquisition_budget
    from ouroboros.task_custody import publication_fence
    from ouroboros.work_stop import continuation_refusal, hold_fact
    from ouroboros.working_checkpoint import InvalidWorkingCheckpoint, prepare_recovery
    from supervisor.events_budget import hold_budget_row
    from supervisor.queue_publication import mark_dirty_locked
    from supervisor.schedule_occurrence import restore_verdict, schedule_refusal_basis, unanswered_read

    with queue._queue_lock:
        held = [(task, source) for task in queue.PENDING
                if isinstance(source := task.get("_working_recovery"), dict)
                and source.get("pending_rolling_sha256") and not task.get("_terminalization_retry")]
    for task, source in held:
        if stop_requested is not None and stop_requested():
            return
        task_id, attempt = str(task.get("id") or ""), task.get("_attempt")
        prior = source.get("from_attempt")
        if (source.get("source_task_id") != task_id or type(prior) is not int or prior < 1
                or type(attempt) is not int or prior + 1 != attempt):
            continue  # a malformed marker cannot select bytes or launch
        root = pathlib.Path(task.get("budget_drive_root") or queue.DRIVE_ROOT)
        metadata = deepcopy(task.get("metadata"))
        guarded = {key: deepcopy(task.get(key)) for key in _ARCHIVE_GUARDED}
        probe = {**task, "metadata": metadata}
        refusal, decided, frozen, lost = "", False, {}, False

        def obsolete():
            return ((stop_requested is not None and stop_requested()) or task.get("_working_recovery") is not source
                    or task.get("_attempt") != attempt or task.get("metadata") != metadata
                    or any(task.get(key) != value for key, value in guarded.items())
                    or task.get("_terminalization_retry") or not any(row is task for row in tuple(queue.PENDING)))

        try:
            with acquisition_budget(0):
                owner = _archive_owner(root, task_id, prior)
        except Exception:
            log.debug("Owner of %s's saved work cannot be read now; the archive stays closed", task_id, exc_info=True)
            continue
        if not owner and not source.get("source_ref"):
            try:
                with acquisition_budget(0), publication_fence(obsolete):
                    frozen = prepare_recovery(root, task_id, from_attempt=prior, cause=str(source.get("cause") or ""),
                                              expected_sha256=source["pending_rolling_sha256"]) or {}
            except InvalidWorkingCheckpoint:
                log.warning("Held checkpoint of %s cannot be recovered", task_id, exc_info=True)
                lost = True
            except Exception as exc:  # a temporary failure writing the verified source included
                (log.debug if unanswered_read(exc) else log.exception)(
                    "Could not finish recovering %s; keeping its digest", task_id, exc_info=True)
                continue
            with queue._queue_lock:
                if obsolete():
                    continue  # a closed generation or a changed row reads nothing more
            try:  # the rolling bytes were read: the canonical owner may have moved meanwhile
                with acquisition_budget(0):
                    owner = _archive_owner(root, task_id, prior)
            except Exception:
                owner = None  # the records stopped answering: a fixed ref waits beside its digest
            if not owner and not frozen and (owner is None or not lost):
                continue  # nothing fixed yet; an empty freeze's owner is read first on the next pass
        elif not owner:
            frozen = {"source_ref": source["source_ref"]}
        if frozen and owner == "":
            probe["_working_recovery"] = {**{key: value for key, value in source.items()
                                             if key != "pending_rolling_sha256"}, "source_ref": frozen["source_ref"]}
            try:
                with acquisition_budget(0):
                    verdict = restore_verdict(probe, waits_on=unanswered_read)
                    if verdict != "busy":
                        answer = (_frozen_step_refusal(probe, root) if verdict in {"replay", "possible"}
                                  else schedule_refusal_basis(verdict))
                        if not (owner := _archive_owner(root, task_id, prior)):  # an answer registered meanwhile owns it
                            refusal, decided = answer, True
            except Exception as exc:  # no answer read: the same ref waits, never taken for a decision
                (log.debug if unanswered_read(exc) else log.exception)(
                    "The dispatch decision of %s waits beside its frozen source", task_id, exc_info=True)
        projected: Dict[str, Any] = {}
        with queue._queue_lock:
            if obsolete():
                continue
            kept = {key: value for key, value in source.items() if key not in {"pending_rolling_sha256", "source_ref"}}
            if owner:
                refusal = owner if owner in {"task_terminal", "cancel_requested"} else "saved_work_unverified"
            elif frozen:
                kept["source_ref"] = frozen["source_ref"]
                if not decided:
                    kept["pending_rolling_sha256"] = source["pending_rolling_sha256"]
                    if kept == source:
                        continue  # the same source, its decision still unanswered: nothing changes
            else:
                kept["unavailable_rolling_sha256"] = source["pending_rolling_sha256"]
                refusal = "saved_work_unverified"
                log.warning("Held checkpoint of %s is no longer available; a fresh dispatch is not authorized", task_id)
            task["_working_recovery"] = kept  # before a hold: its refusal rides this locator
            # A park or return already chosen on the row keeps its marker and grant (a hold would drop them).
            held = refusal and not any(task.get(key) for key in _STRONGER_CARRIERS)
            if held:
                hold_budget_row(task, reason="dispatch_outcome_unknown", extra={"refusal_basis": refusal},
                                detail=f"the interrupted attempt's work is already owned ({owner})" if owner else "")
            if decided:
                for key in _SCHEDULE_CONTROLS:
                    if probe.get(key):
                        task[key] = probe[key]
            if held and not owner and hold_fact(task) is None:  # its own decision, the point refusal it left
                projected = continuation_refusal(task)
                task[REFUSAL_UNSAID] = {"attempt": attempt, "refusal": dict(projected)}
            mark_dirty_locked("working_checkpoint_recovery")
        if projected:
            _project_refusal(queue, task, attempt, projected, root)


def recover_saved_running(rows: Iterable[Dict[str, Any]], drive_root: Any, *,
                          transaction: Dict[str, Any], cause: str, stop_door: Optional[str] = None,
                          waiting=None) -> List[Dict[str, Any]]:
    """Return saved attempts (including direct turns) by fresh selection, otherwise hold for Resume. A later stop
    can change the door alone. Stop, terminal, owed final or absent source keep the interrupted path, except D5.
    Retry reads off Q. A selected boot failure keeps the queue and receipt, others wait until ``patience_until``.
    Live Update abort has its own hold. Returned seeds wait for Resume."""
    from ouroboros.budget_pause import budget_pause_row
    from ouroboros.delegate_restart_records import UPDATE_CONFIRMED
    from ouroboros.model_detach import detached_fields
    from ouroboros.model_wait import fold_running_clock, stamp_execution_handoff
    from ouroboros.project_admission import returned_basis
    from ouroboros.task_carrier import owner_wait_surface
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, STATUS_CANCEL_REQUESTED, load_task_result
    from ouroboros.work_stop import retain_consumed_selection
    from ouroboros.working_checkpoint import SOURCE_OWNER_WAIT, _read_once, registered_answer
    from supervisor.ended_work_helpers import restore_custody_owns
    from supervisor.events_budget import HOLD_SAVED_WORK, _apply_consumed_resume, hold_budget_row
    from supervisor.restart_returns import RestoreStopped, its_places_alone, patience_until, return_read_gap, return_reader
    from supervisor.task_admission import SEED_RETURN, seed_returnable

    returning, until = set((transaction or {}).get("return_ids") or []), patience_until()
    rows = [row for row in rows or () if isinstance(row, dict)]
    candidates: List[tuple] = []
    refused: Dict[str, str] = {}  # why a row takes the ordinary interrupted path
    for row in rows:
        task = dict(row.get("task") or {})
        task_id = str(task.get("id") or "")
        attempt = int(row.get("attempt") or task.get("_attempt") or 1)
        root = pathlib.Path(task.get("budget_drive_root") or drive_root)
        auto = task_id in returning
        selected = auto and cause != "update_aborted"
        reader = None if cause == "update_aborted" else return_reader(waiting, task_id, 0.0 if selected else until)
        read = reader or _read_once
        try:
            stored = read(load_task_result, root, task_id, strict=True) or {}
            refused[task_id] = ("no_result" if not task_id or not stored
                                else "terminal" if stored.get("status") in _TRULY_TERMINAL_STATUSES
                                else "presence_turn" if not auto and (its_places_alone(task, drive_root)
                                                                      or its_places_alone(stored, drive_root))
                                else "stopped" if stored.get("status") == STATUS_CANCEL_REQUESTED or read(
                                    restore_custody_owns if selected else _cancel_intent_active, root, task_id) else "")
            if refused[task_id]:
                continue
            task.update(returned_basis(task, stored, attempt))  # #2725: a room basis its result holds, the row lacks
            source_cause = "restart" if selected else cause
            seed = task.pop(SEED_RETURN, None)  # the stop's own decision (``retain_saved_running``)
            if not _recovery_source(root, task, attempt, source_cause, read=read):
                if not ((auto or row.get("queue_return_door")) and isinstance(seed, dict)
                        and read(seed_returnable, root, task, attempt, strict=selected)):
                    basis = registered_answer(root, task_id).get("basis")  # the host holds its answer, or cannot tell
                    refused[task_id] = f"answer_{basis}" if basis else "no_usable_recovery_source"
                    continue
                task[SEED_RETURN] = {**seed, "cause": source_cause}
            elif (auto and (cause == "update_aborted" or UPDATE_CONFIRMED in transaction)
                    and (task.get("_working_recovery") or {}).get("source_kind") == SOURCE_OWNER_WAIT
                    and owner_wait_surface(task, stored)):
                # An update's earlier step cannot end a later wait whose native handoff was lost.
                auto = False
            pause = read(budget_pause_row, root, task_id) or {}
            if isinstance(task.get("_budget_pause_resume"), dict):
                _apply_consumed_resume(row, pause)  # fold a lost consumption notification from the same observation
            fold_running_clock(task, row)  # confirmed waits newer than the saved source (#939)
            stamp_execution_handoff(task, row)
            task.update(detached_fields(task, pause))  # the durable detach, if any
            if auto:
                retain_consumed_selection(task, pause if selected else stored.get("budget_pause") or {})
        except Exception as exc:
            if isinstance(exc, RestoreStopped) or selected and return_read_gap(exc):
                raise  # no ordinary running-row cancellation or receipt spend on an undecided return
            log.warning("Saved work of %s unreadable at restore; ordinary interrupted path", task_id, exc_info=True)
            refused[task_id] = "unreadable"
            continue
        candidates.append((task, attempt, root, auto))
    # Invariant 19: a child whose interrupted parent (or root) is NOT itself saved
    # keeps the ordinary interrupted-parent path; saved work never orphans it.
    interrupted = {str((row.get("task") or {}).get("id") or "") for row in rows}
    while True:
        kept = {str(task["id"]) for task, *_rest in candidates}
        orphaned = [item for item in candidates
                    if ({str(item[0].get("parent_task_id") or ""), str(item[0].get("root_task_id") or "")}
                        - {"", str(item[0]["id"])}) & (interrupted - kept)]
        if not orphaned:
            break
        refused.update((str(item[0]["id"]), "parent_interrupted") for item in orphaned)
        candidates = [item for item in candidates if item not in orphaned]
    promised = returning | set((transaction or {}).get("task_ids") or [])
    _record_refused_returns(drive_root, {tid: why for tid, why in refused.items()
                                         if why and tid in promised}, cause)
    recovered: List[Dict[str, Any]] = []
    for task, attempt, root, auto in candidates:
        task["_attempt"] = attempt + 1
        task.pop("_owner_wait_resume", None)
        task.pop("_budget_pause_resume", None)
        if not auto:
            # A late wait an abort holds under Q goes into the same synchronous queue publication.
            project = None if cause == "update_aborted" and task["id"] in returning else root
            hold_budget_row(task, reason=HOLD_SAVED_WORK, result_root=project,
                        detail=f"work saved before the application stopped ({cause}); continues after an explicit Resume",
                        extra={"root_task_id": str(task.get("root_task_id") or task["id"]), "door": stop_door or cause})
        recovered.append(task)
    for _task, _attempt, root, _auto in candidates:
        # The previous executor's host shutdown frame (if any) belongs to the
        # attempt that just died, not to this successor: revoke only host
        # frames, so an owner's Stop written meanwhile stays live (#6845).
        try:
            from supervisor.owner_stop import revoke_host_shutdown_controls

            revoke_host_shutdown_controls(root, str(_task.get("id") or ""))
        except Exception:
            log.debug("Host shutdown controls of recovered %s could not be revoked", _task.get("id"), exc_info=True)
    return recovered


def returned_before_body(task: Dict[str, Any], *, read=None) -> Optional[Dict[str, Any]]:
    """Pre-body proof, empty when unproven, None when unreadable: retain custody for recheck."""
    from supervisor.task_admission import prestart_returned_unsent

    try:
        return read(prestart_returned_unsent, task) if read else prestart_returned_unsent(task)
    except (OSError, ValueError, TypeError, RuntimeError):
        log.warning("Pre-body return of %s is unreadable; held", task.get("id"), exc_info=True)
        return None
