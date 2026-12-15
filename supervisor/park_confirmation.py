"""Confirm exact parks from their published locators; share zero-dispatch evidence and card writes."""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
import os
import pathlib
import re
import threading
import time
import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Dict

from ouroboros.budget_pause import (
    BudgetPauseSuperseded, STATE_PAUSED, STATE_PAUSING, STATE_RESUME_GRANTED, budget_pause_row, set_budget_pause,
)
from ouroboros.owner_pause import SETTLEMENT_EXTERNAL_RUNNING
from ouroboros.task_results import STATUS_SCHEDULED, _TRULY_TERMINAL_STATUSES, write_task_result
from ouroboros.utils import (
    _closed_segments, append_jsonl, assert_test_data_path, file_identity, jsonl_append_lock_path, utc_now_iso,
)
from ouroboros.work_stop import hold_fact, record_policy
from supervisor.log_addressing import address_task_event

log = logging.getLogger(__name__)
_finishing = set()
_synchronous = set()
_sending = set()
_claim_lock = threading.Lock()
#: The ticket fields a retirement removes together; the second is the grant a saved source-only ticket named.
_TICKET_KEYS = ("_park_confirmation", "_park_confirmation_grant")
_CONFIRMATION = ("state", "pause_source", "paused_confirmed_at")


def prestart_evidence(task: Dict[str, Any], pause: Dict[str, Any], attempt: int) -> bool:
    """A pre-start owner Pause's positive no-body evidence for this fresh attempt (live and restored)."""
    from ouroboros.owner_wait import fresh_input

    spent = pause.get("execution_consumed_sec")
    return not (attempt != 1 or pause.get("replay_safe") is not True or type(pause.get("physical_calls")) is not int
                or pause["physical_calls"] != 0
                or pause.get("task_attempt") != attempt
                or not pause.get("fence_id") or pause.get("cause") != "owner_pause"
                or type(spent) not in (int, float) or not math.isfinite(spent) or spent < 0
                or not fresh_input(task))


def zero_dispatch_evidence(task: dict, pause: dict, attempt: int) -> bool:
    """Prove either a pre-start owner Pause or a replay-safe budget park, never an exact pause."""
    from ouroboros.task_carrier import conversation_origin

    if pause.get("before_task_start") is True:
        return prestart_evidence(task, pause, attempt)
    return (pause.get("task_attempt") == attempt and pause.get("status") == "paused_before_dispatch"
            and pause.get("replay_safe") is True and type(pause.get("physical_calls")) is int
            and pause["physical_calls"] == 0 and pause.get("auto_resume") is False
            and not pause.get("exact_continuation") and not conversation_origin(task))


def record_zero_dispatch_park(drive_root: Any, task_id: str, pause: Dict[str, Any]) -> None:
    """Write the live or restored zero-dispatch park's durable card, logging write failures without raising."""
    from ouroboros.pause_notices import notice_fields
    from supervisor.budget_resume_unstarted import matches_prestart_dispatch

    prestart, episode_id = bool(pause.get("before_task_start")), uuid.uuid4().hex

    def project(current, incoming):
        if "admitted_dispatch_mark" in pause and not matches_prestart_dispatch(current, pause):
            return None  # a park cannot overwrite the card of a different handoff
        return {**incoming, **notice_fields(current, drive_root, task_id, episode_id, "owner" if prestart else "budget")}

    try:
        write_task_result(drive_root, task_id, STATUS_SCHEDULED, _field_projector=project,
            reason_code="owner_pause" if prestart else "budget_exhausted", resource_limit=pause,
            result=("Task paused before its body started; explicit resume or cancel required." if prestart else
                    "Task paused before its first model dispatch; explicit resume or cancel required."))
    except Exception:
        log.warning("Failed to persist budget pause for %s", task_id, exc_info=True)


class ParkTicket(dict):
    """A live ticket remembers its Activity attempt, publication proof and exact Presence receiver.
    These are process-local, never snapshot fields."""

    activity = None
    certified = False
    presence_reply = None
    presence_carrier_ended = False

    def bind_presence(self, root, task_id, carrier, *, event_identity=""):
        from ouroboros.presence_carrier import bind_parked_turn

        self.presence_reply = bind_parked_turn(root, task_id, carrier_ended=_exited(carrier), event_identity=event_identity)

    def attach_presence(self, ctx, meta, task_id, pause_id, *, ended_carrier=None):
        """Under Q, transfer the receiver to its live slot, or keep the holder's positive end until publication.
        An inline body can return before we take its row; no other slot's absence gives exit proof."""
        if self.presence_reply is None or meta is None:
            return
        self.presence_reply(pause_id=pause_id)
        if ended_carrier is not None:
            return  # bind the Stop recipient too, but keep the already-proved exit on its ticket
        wid = meta.get("worker_id")
        carrier = ctx.WORKERS.get(wid)
        if carrier is not None and carrier.busy_task_id == task_id:
            carrier._presence_park = (task_id, pause_id, self.presence_reply)
            self.presence_carrier_ended = _exited(carrier)
        elif carrier is None and wid is not None:
            self.presence_carrier_ended = getattr(meta.get("_returned_inline_presence"), "wid", None) == wid


class PrestartTicket(ParkTicket):
    """A moved Presence pre-start park has no pause row to confirm: this live ticket owes only its Host reply.
    Empty yet true, it rides the parked capture, but saves no source (``queue_publication._saved_ticket``). Pickling
    or freezing strips the live ticket; a shallow or deep copy keeps it, so rollback restores the same receiver."""

    def __bool__(self):
        return True

    def __reduce__(self):
        return dict, ()

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def _exited(carrier):
    """Positive exit proof of a slot's process (``worker_exited``); an absent or unreadable process proves nothing."""
    from supervisor.worker_pool_lifecycle import worker_exited

    try:
        return getattr(carrier, "proc", None) is not None and worker_exited(carrier.proc)
    except Exception:
        return False


def prestart_ticket(ctx, meta, ended_carrier, pause, task_id):
    """Bind this turn's Host before transfer. A live carrier must keep the same reply even if it dies afterward."""
    task = meta.get("task") if isinstance(meta, dict) else None
    if not (isinstance(task, dict) and task.get("_presence_turn") and pause.get("before_task_start")):
        return None
    ticket = PrestartTicket()
    ticket.bind_presence(task.get("budget_drive_root") or ctx.DRIVE_ROOT, task_id, ended_carrier,
                         event_identity=(task.get("metadata") or {}).get("presence_event_identity", ""))
    return ticket if ticket.presence_reply is not None else None


class _Retired(dict):
    """The fields a retirement removed; ``withdraw`` takes back a supersession it staged, for an undone grant."""

    withdraw = None


def _mismatch(row, point, grant_id):
    if any(row.get(key) != point.get(key) for key in ("pause_id", "pause_generation", "task_attempt", "source_ref")):
        return "pause_identity_changed"
    state = row.get("state")
    if state not in {STATE_PAUSING, STATE_PAUSED}:
        return state or "pause_record_missing"
    if str((row.get("grant") or {}).get("grant_id") or "") != grant_id:
        return "pause_grant_changed"
    return ""


def confirmed_during_resume_observation(root, before, after, *, selected_by):
    """Only the owner's ordinary Resume tolerates a writer taking this park's ticket off Q."""
    from ouroboros.control_actor import accepted_unknown, owner_door_bound
    from ouroboros.delegate_resume import names_start

    ticket = before.get("_park_confirmation")
    source = ticket.get("source") if isinstance(ticket, dict) else ticket
    if (not isinstance(source, str) or not source or any(key in after for key in _TICKET_KEYS)
            or not owner_door_bound() or selected_by or accepted_unknown() or names_start()):
        return False
    if {key: value for key, value in before.items() if key not in _TICKET_KEYS} != after:
        return False
    point = (before.get("_budget_pause") or {}).get("checkpoint")
    # A saved source-only ticket asserts the grant its snapshot kept beside it; an older one,
    # none: it can witness an ordinary park without a grant. Other selections keep their refusal.
    grant_id = ticket.get("grant_id") if isinstance(ticket, dict) else before.get("_park_confirmation_grant", "")
    if (not isinstance(point, dict) or not point.get("pause_id") or not point.get("source_ref")
            or not isinstance(grant_id, str)):
        return False
    try:
        row = budget_pause_row(root, before["id"])
    except Exception:
        return False  # a changed carrier is never accepted on an unreadable record
    return _confirmed(row) and not _mismatch(row, point, grant_id)


def _confirmed(row):
    return row.get("state") == STATE_PAUSED and bool(row.get("paused_confirmed_at") and row.get("pause_source"))


def record_resume_after_confirmation(root, task_id, before, row, record):
    """If the park CAS wins while Resume holds Q, retry only over that exact acknowledgement."""
    try:
        record()
    except BudgetPauseSuperseded:
        if before.get("state") != STATE_PAUSING:
            raise
        latest = budget_pause_row(root, task_id)
        if (not _confirmed(latest)
                or {k: v for k, v in latest.items() if k not in _CONFIRMATION}
                != {k: v for k, v in before.items() if k not in _CONFIRMATION}):
            raise
        row.update({k: latest[k] for k in _CONFIRMATION if k in latest})  # rollback restores the confirmed pause
        record()


def _park_mismatch(row, check, grant_id, legacy):
    """``_mismatch`` of a park and its own ticket. A later grant revoked before any start never ended a confirmed
    pause: a saved source-only ticket still names that one park and its event."""
    superseded = _mismatch(row, check, grant_id)
    later = row.get("grant") or {}
    if (legacy and superseded == "pause_grant_changed" and _confirmed(row) and later.get("revoked_at")
            and not later.get("consumed_at")):
        return ""
    return superseded


def _saved_grant(task, ticket, row):
    """The grant a source-only ticket names: the one its snapshot saved beside it, else (an older snapshot) the
    row's current grant, the only identity such a snapshot left. A live grant came after the park and names none."""
    saved = task.get("_park_confirmation_grant") if isinstance(ticket, str) else None
    if isinstance(saved, str):
        return saved
    return "" if row.get("state") == STATE_RESUME_GRANTED else str((row.get("grant") or {}).get("grant_id") or "")


def _grant_receipt(task, observed, recorded, grant_id):
    """The receipt a grant inherits with the ticket it retires: the writer's own, for a park whose event needs no
    further CAS (confirmed, or parked beside still-running sent work, which is never confirmed by its park).

    ``observed`` is the row the grant read, ``recorded`` the one it wrote its grant over (a confirmation that
    won meanwhile is merged there). Built as the writer builds it, so either staging is the same event; memory
    only (the Project binding is read where the event is written). A park the grant superseded before its
    confirmation inherits an addressed supersession notice instead, which names this very grant: the retired ticket
    leaves the writer nothing to finish. None for a probe, an incomplete seed or another park; a grant recorded and
    revoked while the ticket stayed took nothing and makes it no other park."""
    ticket, marker = task.get("_park_confirmation"), task.get("_budget_pause")
    row = {**observed, **{key: recorded[key] for key in _CONFIRMATION if key in recorded}}
    point = (marker.get("checkpoint") or {}) if isinstance(marker, dict) else {}
    confirmed = _confirmed(row)
    needs_no_cas = confirmed or row.get("settlement") == SETTLEMENT_EXTERNAL_RUNNING
    if not point.get("pause_id") or not (needs_no_cas or row.get("source_ref")):
        return None
    if isinstance(ticket, str) and ticket:
        view = {"source": ticket, "ts": utc_now_iso(), "grant_id": _saved_grant(task, ticket, row)}
        check = {**{key: row.get(key) for key in ("pause_generation", "task_attempt", "source_ref")}, **point}
    elif isinstance(ticket, dict) and isinstance(ticket.get("source"), str) and ticket["source"]:
        view, check = ticket, ticket.get("checkpoint", point)
    else:
        return None
    if _mismatch(row, check, str((row.get("grant") or {}).get("grant_id") or "")):
        return None
    superseded = "" if needs_no_cas else STATE_RESUME_GRANTED
    event = _park_event(task, marker, row, view, confirmed, superseded)
    if superseded:
        event["resume_grant_id"] = grant_id
    return address_task_event({task["id"]: {"task": task}}, None, event), _park_not_before(row, view)


def unconfirmed_park_grants(task, row, grant_id):
    """What the CAS that records a grant adds to the pause row when the grant takes a park not yet confirmed: its id.

    The exact rollback of that CAS writes the previous row back, so the id leaves with it and with nothing else: a
    revocation, a later grant or park and a confirmation all keep it. A saved notice proves that its Resume's snapshot
    was written; the id still here proves that this same Resume was not undone. Neither alone makes it accepted."""
    if not task.get("_park_confirmation") or _confirmed(row):
        return {}
    return {"unconfirmed_park_grants": [*(row.get("unconfirmed_park_grants") or ()), grant_id]}


def _undone_resume(event, row):
    """Whether the pause row refutes a Resume's notice that it took this park before its confirmation: the row is
    still about that pause and no longer names the notice's own grant. Whichever grant it names now, recorded, revoked
    or interrupted, says nothing about this one."""
    return (isinstance(event.get("resume_grant_id"), str) and row.get("pause_id") == event["pause_id"]
            and event["resume_grant_id"] not in (row.get("unconfirmed_park_grants") or ()))


def settle_rolled_back_notice(task, pause, row):
    """Before a new grant: drop the owed notice ``row`` refutes. The notices of one park share an event id, so a false
    one left here would stand in for the new Resume's own. Memory only, and never undone: whatever becomes of the new
    grant, that notice stays false."""
    from supervisor import queue as q
    from supervisor.queue_publication import complete_park_activity, pending_park_activity

    with q._queue_lock:
        if task.get("_budget_pause") is pause:  # a wake reads its row off Q: a Resume since then owns its own notice
            for receipt in pending_park_activity():
                if _undone_resume(receipt["event"], row):
                    complete_park_activity(receipt)


def rolled_back_supersession(root, event) -> bool | None:
    """Off Q, for a saved receipt: whether the pause row refutes it (``_undone_resume``). None means the read failed,
    not that a readable store found no matching pause."""
    if not isinstance(event.get("resume_grant_id"), str):
        return False  # the park's own event, or a notice no Resume staged
    from ouroboros.store import acquisition_budget

    try:
        with acquisition_budget(0):  # a busy row must not delay other Activity receipts in this pass
            row = budget_pause_row(root, event["task_id"])
    except Exception:
        log.debug("Saved park notice of %s awaits its pause row", event["task_id"], exc_info=True)
        return None
    return _undone_resume(event, row)


def retire_park_ticket(task, observed=None, recorded=None, *, grant_id=""):
    """Under Q, the one way a ticket leaves its task. A grant passes the row it read, the row it recorded its
    grant over and its id: when they confirm this ticket's park, its Activity receipt is staged in the same hold, so the
    publication that carries the retirement carries that debt too (staging is idempotent per event id; the
    journal check deduplicates a writer that got there first). Returns the removed fields for an undo; a
    supersession this call staged is withdrawn by that undo (the confirmed park's receipt stays, a fact either way)."""
    receipt = _grant_receipt(task, observed, recorded, grant_id) if observed is not None else None
    retired = _Retired((key, task.pop(key)) for key in _TICKET_KEYS if key in task)
    if receipt is not None:
        from supervisor.queue_publication import current_park_activity, stage_park_activity, withdraw_park_activity

        ticket = retired["_park_confirmation"]
        live = ticket if isinstance(ticket, ParkTicket) else None
        event = receipt[0]
        new = event["type"] == "budget_pause_park_superseded" and current_park_activity(event["event_id"]) is None
        previous = live.activity if live is not None else None
        staged = stage_park_activity(*receipt, ticket=live)
        if new:
            def withdraw():
                withdraw_park_activity(staged)
                if live is not None:
                    live.activity = previous
            retired.withdraw = withdraw
    return retired


@contextmanager
def synchronous_park(ticket, *, enabled):
    """The event handler owns this ticket until its synchronous barrier returns."""
    key = id(ticket)
    if enabled:
        with _claim_lock:
            _synchronous.add(key)
    try:
        yield
    finally:
        if enabled:
            with _claim_lock:
                _synchronous.remove(key)


def answer_presence_park(task, ticket):
    """Outside Q: only a capture of this ticket can answer, even if a newer transition has moved its row."""
    from supervisor import queue as q
    from supervisor.queue_publication import park_certified

    if (answer := getattr(ticket, "presence_reply", None)) is not None:
        with q._queue_lock:
            certified = park_certified(task, ticket)
        if not certified:
            return False
        if ticket.presence_carrier_ended:
            answer(ended=True)
        answer()
        ticket.presence_reply = None
    return True


def preserve_presence_park_before_resume(q, task):
    """Outside Q: let the park's publication owner answer before a Resume's capture can replace its pause marker."""
    with q._queue_lock:
        ticket = (task or {}).get("_park_confirmation")
    if getattr(ticket, "presence_reply", None) is None:
        return
    if not ticket.certified and not q.publish_queue_snapshot(reason="presence_park_before_resume"):
        return {"ok": False, "error": "snapshot_not_persisted"}
    if not answer_presence_park(task, ticket):  # a Stop or another row won before the barrier
        return {"ok": False, "error": "selection_authority_changed"}
    if isinstance(ticket, PrestartTicket):
        with q._queue_lock:
            if task.get("_park_confirmation") is ticket:
                retire_park_ticket(task)  # no pause CAS or Activity remains; remove before observing Resume authority


def finish_exact_park(ctx, task, marker, ticket, *, persisted, row=None, revision=None, pending_members=None,
                      journal=None, reason=""):
    """The tick, a synchronous caller and shutdown can meet at the same receipt. ``reason`` names the caller's
    publication, so a write this finish needs keeps a process-ending export's form."""
    key = id(task), id(marker)
    with _claim_lock:
        if key in _finishing or (row is None and id(ticket) in _synchronous):
            return False
        _finishing.add(key)
    try:
        return _finish(ctx, task, marker, ticket, persisted, row, revision, pending_members, journal, reason)
    finally:
        with _claim_lock:
            _finishing.remove(key)


def park_prestart_locked(ctx, task, pause, ticket, meta):
    """Under Q, in the transfer that parks a pre-start row: its marker and, for a ``prestart_ticket``, that ticket
    beside it with the queue marked dirty, as ``events_budget.install_exact_budget_pause`` places an exact park's, so
    every capture of the parked row carries its receiver. Returns the park's publication, to run off Q."""
    task["_budget_pause"] = marker = dict(pause)
    if ticket is not None:
        from supervisor.queue_publication import mark_dirty_locked

        task["_park_confirmation"] = ticket
        ticket.attach_presence(ctx, meta, task["id"], "before_task_start")
        mark_dirty_locked("budget_pause_before_dispatch")
    return lambda reason: _publish_prestart(ctx, task, marker, ticket, reason)


def _publish_prestart(ctx, task, marker, ticket, reason):
    """Off Q, after that transfer: the ordinary queue mark, or for a ticket the barrier whose certified capture answers
    its turn (a failed barrier leaves that to the writer's next certified capture). It attaches nothing."""
    if ticket is None:
        ctx.persist_queue_snapshot(reason=reason)
        return
    from supervisor import queue as q
    from supervisor.queue_publication import barrier_of

    finish_exact_park(ctx, task, marker, ticket, persisted=(barrier_of(ctx) or q.publish_queue_snapshot)(reason=reason))


def pending_membership(ctx):
    """One exact live-identity view per revision of a batch, consulted only under Q."""
    from supervisor.queue_publication import queue_revision

    indexed_revision, members = None, set()

    def contains(task):
        nonlocal indexed_revision, members
        revision = queue_revision()
        if indexed_revision != revision:
            indexed_revision, members = revision, {id(item) for item in ctx.PENDING}
        return id(task) in members

    return contains


def _finish(ctx, task, marker, ticket, persisted, row, revision, pending_members, journal, reason):
    """Acknowledge this published pause and grant. Result-store work runs outside Q."""
    from supervisor import queue as q
    from supervisor.queue_publication import _EXPORT_REASONS, _LOCATED_REASON

    task_id = task["id"]
    point = marker.get("checkpoint") or {}
    root = pathlib.Path(task.get("budget_drive_root") or ctx.DRIVE_ROOT)
    deferred = row is None
    saved_ticket = ticket

    def current_ticket():
        return task.get("_budget_pause") is marker and task.get("_park_confirmation") is saved_ticket

    if persisted:
        answer_presence_park(task, ticket)  # no card write, Activity append or task-result CAS first
    prestart = isinstance(ticket, PrestartTicket)  # no pause row: answering its turn is all it owes
    with q._queue_lock:
        if not current_ticket():
            return True
        from supervisor.queue_publication import queue_revision
        if revision != queue_revision() and not (pending_members or pending_membership(ctx))(task):
            return True
        if prestart and ticket.presence_reply is None:
            retire_park_ticket(task)
            return True
    if not persisted:
        log.error("%s park of %s is awaiting snapshot publication", "Pre-start" if prestart else "Exact", task_id)
        return False
    if prestart:
        return False  # the capture that carries it is still to land
    probe = isinstance(ticket, dict) and ticket.get("source") is None
    legacy = isinstance(ticket, str) or probe
    try:
        if legacy:
            from ouroboros.task_results import load_task_result
            from ouroboros.budget_pause import saved_budget_pause

            result = load_task_result(root, task_id, strict=True) or {}
            row = saved_budget_pause(result)
            grant_id = _saved_grant(task, saved_ticket, row)
            ticket = {"source": "restart_during_pausing" if probe else saved_ticket,
                      "ts": utc_now_iso(), "grant_id": grant_id}
        else:
            grant_id = ticket["grant_id"]
            if row is None:
                row = budget_pause_row(root, task_id)
        if not point.get("pause_id"):
            return False
        if not row.get("source_ref") and row.get("state") == STATE_PAUSING and row.get("pause_id") == point["pause_id"]:
            return False  # this pause's seed is not complete yet; a missing or foreign row is judged below
        # Early snapshots had only a source string. Match every locator fact they
        # carried; use the current grant only to compare-and-set this same pause.
        check = ({**{key: row.get(key) for key in ("pause_generation", "task_attempt", "source_ref")}, **point}
                 if legacy else ticket.get("checkpoint", point))
        superseded = _park_mismatch(row, check, grant_id, legacy)
        recovered = _confirmed(row)
        if legacy and not superseded:
            grant_id = str((row.get("grant") or {}).get("grant_id") or "")  # only the card follows the row's grant
        confirmed = recovered and not superseded
        unsettled = row.get("settlement") == SETTLEMENT_EXTERNAL_RUNNING
        projected = (result.get("resource_limit") or {}) if legacy else {}
        already_shown = (legacy and not superseded and result.get("status") == STATUS_SCHEDULED
                         and projected == marker and not hold_fact(task))
        if probe:
            with q._queue_lock:
                if not current_ticket():
                    return True
                if superseded or row.get("state") == STATE_PAUSED or unsettled:
                    # A probe establishes whether there was unfinished PAUSING.
                    # An old PAUSED row without a carried ticket provides no
                    # authority to synthesize confirmation effects on boot.
                    retire_park_ticket(task)
                    return True
                from supervisor.queue_publication import mark_dirty_locked

                saved_ticket = task["_park_confirmation"] = {**ticket, "checkpoint": check}
                mark_dirty_locked(_LOCATED_REASON)
            # A PAUSED row with no receipt is deliberately not replayed. Carry
            # the discovered receipt in a certified snapshot BEFORE its CAS; a
            # process-ending export keeps its rollback-readable form, also for a
            # writer the shutdown did not drain (``queue_publication._capture``).
            located = reason if reason in _EXPORT_REASONS else _LOCATED_REASON
            if not q.publish_queue_snapshot(reason=located):
                return False
        if not (superseded or confirmed or unsettled):
            updated = {**row, "state": STATE_PAUSED, "paused_confirmed_at": time.time(),
                       "pause_source": row.get("pause_source") or ticket["source"]}
            set_budget_pause(root, task_id, updated,
                             expected_pause_id=point["pause_id"], expected_state=(STATE_PAUSING, STATE_PAUSED),
                             expected_grant_id=grant_id)
            row, confirmed = updated, True
    except BudgetPauseSuperseded:
        try:
            superseded = _mismatch(budget_pause_row(root, task_id), check, grant_id)
        except Exception:
            log.warning("Could not reread published park for %s", task_id, exc_info=True)
            return False
        if not superseded:
            return False  # the winning confirmer claims the effects, or the next tick finishes them
    except Exception:
        log.warning("Published park of %s awaits its result store", task_id, exc_info=True)
        return False
    with q._queue_lock:
        if not current_ticket():
            return True
    if superseded == STATE_RESUME_GRANTED:
        # Re-take Q to pass the synchronous Resume barrier. Its failed snapshot
        # may have restored this very pause while the writer saw the saved grant.
        with q._queue_lock:
            if not current_ticket():
                return True
            if (task.get("_budget_pause_resume") or {}).get("pause_id") == point["pause_id"]:
                return False  # a provisional automatic wake still owns the decision
        try:
            superseded = _mismatch(budget_pause_row(root, task_id), check, grant_id)
        except Exception:
            log.warning("Could not reread park of %s after Resume", task_id, exc_info=True)
            return False
        if not superseded:
            return False  # the same park still needs its projection and notice
    with q._queue_lock:
        if not current_ticket():
            return True
        if superseded and (task.get("_budget_pause_resume") or {}).get("pause_id") == point["pause_id"]:
            return False
    # A completed park is a historical fact even if Resume wins the later
    # card projection. Admit its Activity receipt before displaying the card:
    # a grant carries that debt in its snapshot without retaining pause authority.
    # A Resume whose publication stood took the ticket in that same hold. A later grant met here beside the ticket was
    # never published (its process ended first, or its rollback could not be written), and a next press may have
    # revoked it since: what happened is the park itself.
    untaken = deferred and superseded in {STATE_RESUME_GRANTED, "pause_grant_changed"}
    event = _park_event(task, marker, row, ticket, confirmed or untaken and row.get("paused_confirmed_at"),
                        "" if untaken else superseded)
    address_task_event({task_id: {"task": task}}, ctx.DRIVE_ROOT, event)
    from supervisor.queue_publication import stage_park_activity

    with q._queue_lock:
        if not current_ticket():
            return True
        live_ticket = saved_ticket if isinstance(saved_ticket, ParkTicket) else None
        receipt = stage_park_activity(event, _park_not_before(row, ticket), ticket=live_ticket)
    projection = superseded
    if not (already_shown or superseded):
        projection = _project_park(root, task, marker, row, grant_id, unsettled, check)
    # A fresh ticket's first append needs no history. A restored ticket or a retry reads the journal.
    _send_activity(ctx, receipt, recover=live_ticket is None or recovered, journal=journal)
    if projection is None:
        return False  # the exact card still needs a retry, independently of Activity
    with q._queue_lock:
        if current_ticket():
            retire_park_ticket(task)
    if superseded or projection:
        return True
    if row.get("reason") == "owner":
        from supervisor.owner_pause_control import mark_tree_changed, refresh_owner_pause_tree
        (mark_tree_changed if deferred else refresh_owner_pause_tree)(str(task.get("root_task_id") or task_id))
    elif not deferred and confirmed and row.get("reason") == "authority" and row.get("cause"):
        from supervisor.sleep_wake import wake_ready_sleepers
        wake_ready_sleepers(q, only=task_id)
    return True


def _project_park(root, task, marker, row, grant_id, unsettled, point):
    from supervisor.state import reconstruct_task_cost

    task_id, changed = task["id"], "pause_identity_changed"

    def project_current(current, fields):
        nonlocal changed
        if current.get("status") in _TRULY_TERMINAL_STATUSES:
            raise BudgetPauseSuperseded("park superseded")
        if mismatch := _mismatch(current.get("budget_pause") or {}, point, grant_id):
            changed = mismatch
            raise BudgetPauseSuperseded("park superseded")
        current_limit = current.get("resource_limit") or {}
        if hold := hold_fact(task) or marker.get("refusal"):
            limit = {"status": "budget_hold", "auto_resume": False, "exact_continuation": False,
                     "resume_policy": "explicit_selection_same_seam", **hold}
            if current.get("status") == STATUS_SCHEDULED and current_limit == limit:
                return None  # the same live hold already owns the card
            return {**fields, "reason_code": record_policy(hold)["ui_code"], "result": hold.get("detail", ""),
                    "resource_limit": limit}
        if (current.get("status") == STATUS_SCHEDULED and current_limit == marker
                and current.get("reason_code") == fields["reason_code"]):
            return None
        return fields

    reason = str(row.get("reason") or "")
    cause = {"owner": "Pause", "sleep": "model sleep",
             "authority": str(row.get("cause") or row.get("rail") or "").replace("_", " ")}.get(reason, "budget")
    try:
        cost_fields = reconstruct_task_cost(task_id, fields=True, drive_root=root)
        write_task_result(
            root, task_id, STATUS_SCHEDULED, resource_limit=marker, _field_projector=project_current,
            reason_code={"owner": "owner_paused", "authority": "authority_paused", "sleep": "model_sleeping"}.get(reason, "budget_paused"),
            result=(f"Task {'sleeping' if reason == 'sleep' else 'paused exactly'} at a completed boundary ({cause})"
                    + ("; delegated work it had already sent is still running" if unsettled else "")
                    + ". Cumulative spend, rounds and execution time are retained; "
                    + ("the selected wake condition continues the same task." if reason == "sleep" else
                       "the same task returns when the authority is readable." if row.get("auto_resume") else
                       "an explicit Resume continues the same task.")),
            **{**cost_fields, "cost_final": False},
        )
    except BudgetPauseSuperseded:
        return changed
    except Exception:
        log.warning("Failed to persist exact park status for %s", task_id, exc_info=True)
        return None
    return ""


_PARK_TYPES = {"budget_scope_paused", "budget_pause_park_superseded"}
_ARCHIVE_STAMP = re.compile(r"events_(\d{8}T\d{6})(?:_\d+)?\.jsonl")


def _park_not_before(row, ticket):
    """Floor in the host's UTC clock, used only for finalized rotation names."""
    times = [row.get("paused_at")]
    grant = row.get("grant") or {}
    if ticket["grant_id"] and grant.get("grant_id") == ticket["grant_id"]:
        times.append(grant.get("granted_at_ts"))
    latest = max((v for v in times if type(v) in (int, float) and math.isfinite(v)), default=0)
    try:
        return dt.datetime.fromtimestamp(latest, tz=dt.timezone.utc).strftime("%Y%m%dT%H%M%S") if latest > 0 else ""
    except (OverflowError, ValueError, OSError):
        return ""  # no usable lower bound


def _prior_event_id(row, grant):
    return f"{row['type']}:{row['task_id']}:{row['pause_id']}:{grant}"


def _journal_keys(row):
    if not isinstance(row, dict) or row.get("type") not in _PARK_TYPES:
        return set()
    event_id = row.get("event_id")
    if isinstance(event_id, str) and event_id:
        return {event_id, ("prior_id", event_id, row.get("pause_source"))} if isinstance(row.get("pause_source"), str) else {event_id}
    parts = (row["type"], row.get("task_id"), row.get("pause_id"), row.get("pause_source"))
    if all(isinstance(part, str) and part for part in parts) and not row.get("park_grant_id"):
        return {("original_park", *parts)}
    return set()


def _matching_keys(event):
    keys = {event["event_id"]}
    source, grant = event.get("pause_source"), event.get("park_grant_id")
    if isinstance(source, str) and source and isinstance(grant, str):
        keys.add(("prior_id", _prior_event_id(event, grant), source))
        if not grant:  # a pre-grant row cannot acknowledge a repark of an already-issued grant
            keys.add(("original_park", event["type"], event["task_id"], event["pause_id"], source))
    return keys


class ParkJournal:
    """Recovery-only index, shared by a batch of certified park tickets, never under Q.

    Rotated segments are immutable and keyed by their physical revision. The
    live generation is append-only: read only the suffix on growth and keep an
    incomplete last line outside the indexed prefix. Replacements, truncation
    and same-size changes the file's revision shows restart that segment's
    scan, not the whole chain (on Windows a same-size edit shows by its write
    time alone). A closed segment's stat is a hint (``_closed_segments`` keeps
    the one of its name's first listing, which may predate a compression's
    replacement): the last hint given is remembered beside the revision
    indexed, either one returns the kept keys without an open, and any other
    is settled by the opened file's own ``fstat``: the indexed revision keeps
    its keys, only another one is scanned.
    """

    def __init__(self):
        self._segments = {}

    @staticmethod
    def _revision(stat):
        # One identity for a path read and a handle read of an untouched file: on Windows since Python 3.12 their
        # ``st_ctime`` differs (creation time by path, change time by handle).
        return file_identity(stat)

    @staticmethod
    def _scan(handle, offset, end, keys, *, archived=False):
        handle.seek(offset)
        while offset < end and (line := handle.readline(end - offset)):
            if not archived and not line.endswith(b"\n"):
                break
            offset += len(line)
            if b"budget_" not in line:
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            keys.update(_journal_keys(row))
        return offset

    def _keys(self, segment, *, live, stat=None):
        given = self._revision(segment.stat() if stat is None else stat)
        previous, offset, keys, hint = self._segments.get(segment, ((), 0, set(), ()))
        if given in (previous, hint):
            return keys
        with segment.open("rb") as handle:
            current = self._revision(os.fstat(handle.fileno()))
            if current != previous:
                if not (live and previous[:2] == current[:2] and previous[2] < current[2]):
                    offset, keys = 0, set()
                offset = self._scan(handle, offset, current[2], keys, archived=not live)
        self._segments[segment] = current, offset, keys, given
        return keys

    def contains(self, path, event, *, not_before=""):
        wanted = _matching_keys(event)
        try:
            keys = self._keys(path, live=True)
            scanned = self._segments[path][0]
            live = SimpleNamespace(st_dev=scanned[0], st_ino=scanned[1])
        except FileNotFoundError:
            keys, live = set(), None  # just rotated, or this profile has not written a log yet
        if wanted & keys:
            return True
        # Inspect the live generation first: a rotation racing with its read makes the old inode visible
        # either there (indexed above, while no append of this claimed event can reach it) or in this later
        # listing. The chain's shared listing is reused until a rotation moves the live inode or archive/.
        closed = _closed_segments(path, live, strict=True)
        for removed in self._segments.keys() - {*(segment for segment, _stat in closed), path}:
            del self._segments[removed]
        for segment, stat in reversed(closed):
            if not_before and (stamp := _ARCHIVE_STAMP.fullmatch(segment.name)) and stamp[1] < not_before:
                continue  # a known rotation before this pause/grant cannot hold its confirmation
            keys = self._keys(segment, live=False, stat=stat)
            if wanted & keys:
                return True
        return False


def _park_event(task, marker, row, ticket, confirmed, superseded):
    event = {
        "ts": ticket["ts"], "type": "budget_scope_paused", "task_id": task["id"],
        "task_type": task.get("type"), "pause_source": ticket["source"], "park_grant_id": ticket["grant_id"],
        "park_state": STATE_PAUSED if confirmed else STATE_PAUSING,
        **({"pause_reason": str(row["reason"])} if row.get("reason") in {"owner", "authority", "sleep"} else {}),
        **{key: value for key, value in marker.items() if key not in ("checkpoint", "refusal")},
        "pause_id": marker["checkpoint"]["pause_id"],
        "external_runs": [{k: run.get(k) for k in ("run_id", "state", "stop_outcome")}
                          for run in ((row.get("external_runs") or {}).get("runs") or []) if isinstance(run, dict)],
    }
    if superseded:
        event.update(type="budget_pause_park_superseded", park_state=superseded)
    elif hold := hold_fact(task) or marker.get("refusal"):
        event.update(status="budget_hold", auto_resume=False,
                     hold_reason=hold.get("reason"), resume_policy="explicit_selection_same_seam")
    event["event_id"] = f"{_prior_event_id(event, ticket['grant_id'])}:{ticket['source']}"
    return event


def _matches_torn_tail(path, event):
    """Under the shared append lock: parse the last object only when newline is missing."""
    try:
        handle = path.open("rb")
    except FileNotFoundError:
        return False
    with handle:
        end = handle.seek(0, os.SEEK_END)
        if not end:
            return False
        handle.seek(end - 1)
        if handle.read(1) == b"\n":
            return False
        chunks, offset = [], end
        while offset:
            start = max(0, offset - 4096)
            handle.seek(start)
            part = handle.read(offset - start)
            before, separator, tail = part.rpartition(b"\n")
            chunks.append(tail)
            if separator:
                break
            offset = start
    try:
        return bool(_journal_keys(json.loads(b"".join(reversed(chunks)))) & _matching_keys(event))
    except (ValueError, UnicodeError):
        return False


def _append_activity(path, event):
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    assert_test_data_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = jsonl_append_lock_path(path)
    fd = acquire_exclusive_file_lock(lock, timeout_sec=0, stale_sec=10, owner_aware_stale=True)
    if fd is None:
        return False   # the next publisher wake retries; the grant does not wait for the journal
    try:
        if _matches_torn_tail(path, event):
            with path.open("ab") as handle:
                handle.write(b"\n")  # the matching object is intact; complete it, do not duplicate it
            return True
        return append_jsonl(path, event, ensure_record_boundary=True, require_lock=True, lock_held=True, live=False)
    finally:
        release_exclusive_file_lock(lock, fd)


def _send_activity(ctx, receipt, *, recover, journal):
    from supervisor.queue_publication import complete_park_activity, current_park_activity, retain_park_activity

    event = receipt["event"]
    key = ctx.DRIVE_ROOT, event["event_id"]
    with _claim_lock:
        if key in _sending:
            return
        _sending.add(key)
        recover = recover or receipt.attempted
        receipt.attempted = True
    try:
        if receipt.needs_rollback_check:
            rolled_back = rolled_back_supersession(ctx.DRIVE_ROOT, event)
            if rolled_back is None:
                return  # leave the original receipt in the next snapshot; neither append nor retire it
            if rolled_back:
                complete_park_activity(receipt)
                return
            receipt.needs_rollback_check = False
        if current_park_activity(event["event_id"]) is not receipt:
            return  # checked after the read: a row that already carries a newer grant had this notice settled first
        path = ctx.DRIVE_ROOT / "logs" / "events.jsonl"
        if recover and (journal or ParkJournal()).contains(path, event, not_before=receipt["not_before"]):
            complete_park_activity(receipt)
            return
        # A receipt staged under Q carries its task's own address; the Project binding is read here, off Q.
        event = address_task_event({}, ctx.DRIVE_ROOT, dict(event))
        if _append_activity(path, event):
            complete_park_activity(receipt)
            # Both park types have exactly one live owner; no raw sink copy.
            bridge = getattr(ctx, "bridge", None)
            if bridge is None:
                from supervisor.message_bus import try_get_bridge
                bridge = try_get_bridge()
            if bridge is not None:
                bridge.push_log(event)
    except Exception:
        log.warning("Failed to journal or forward exact park of %s", event["task_id"], exc_info=True)
    finally:
        retain_park_activity(receipt)  # no-op if the append was acknowledged or a handoff captured it
        with _claim_lock:
            _sending.remove(key)


def retry_park_activity(ctx, journal):
    """Drain prior receipts even if the paused task has resumed or settled."""
    from supervisor.queue_publication import pending_park_activity

    for receipt in pending_park_activity():
        _send_activity(ctx, receipt, recover=True, journal=journal)
