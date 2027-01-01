"""The durable queue snapshot: what a restart finds and what it may restore.

The snapshot is published from the live PENDING/RUNNING rows and the acceptance fences
beside them (``supervisor/queue_publication.py``: captured under the queue lock, written
outside it), and restored only while PENDING is empty. Accepted work survives at any
age; only a fresh acknowledged Restart transaction returns it to ordinary admission.
Other application stops require explicit Resume. ``_PENDING_FIELDS`` names what a saved
PENDING row carries; the custody of the saved queue (``_keeps_saved_queue``) is decided here.
"""

from __future__ import annotations

import copy
import datetime
import json
import logging
import math
import pathlib
import threading
import time
from typing import Any, Callable, Optional

from ouroboros.utils import utc_now_iso
from supervisor.restart_returns import restore_prepared_stop, spend_queue_return, split_return_attempt, unread_work_words
from supervisor.work_stop_migration import normalize_for_restore
from supervisor.restart_retention import exact_pause_row as _exact_pause_row
from supervisor.task_admission import (
    SEED_RETURN,
    restore_terminalization_retry,
    restore_terminalization_retry_rows,
    restored_handoff_unproven,
)
from supervisor.ended_work_helpers import PRIOR_OWNER_UNCONFIRMED, cancelled_after_look
from supervisor.queue_transitions import clear_budget_root_fence_for_settled_tree, sweep_orphaned_budget_fences
from supervisor.task_lifecycle import restore_queue_fences, snapshot_acceptance_roots


def _queue():
    """Read the queue at call time. init and init_queue_refs rebind the maps,
    roots, settings and lock (the owner-approved D18/D33 mechanical exception)."""
    from supervisor import queue

    return queue


log = logging.getLogger(__name__)

# Snapshot paths whose saved queue this process took into custody: a ``restore_pending_from_snapshot``
# that read it and decided every row. Until then, or until it published one itself, its maps prove
# nothing about the saved queue on disk (#1952), whichever door publishes. ``_RESTORING`` names the
# thread reading one right now, or ``_OWED`` from the queue init of a boot whose restore has not run yet.
_RESTORED: set = set()
_RESTORING: dict = {}
_OWED = "owed"
# Snapshot paths this process may not replace until restore decides them (#5136), with the cause: e.g. unreadable
# queue (``unreadable``), unreadable restart proof (``restart_record``), damage under unconfirmed Emergency Stop
# (``damaged``), no verified copy (``unpreserved``), newer format (``newer``) or failed application (``apply``).
_RESTORE_FAILED: dict = {}
RESTORE_PUBLICATION = "restore_publication"  # completion of an applied restore whose first write had to wait
RESTORE_RETURN_BASIS = "restore_return_basis"  # this boot's exact decision, kept across its receipt write


def owe_restore(path: Any) -> None:
    """Queue init of a boot that restores, before it exposes the queue: until that restore runs, no row or control
    accepted meanwhile (an owner Pause of an ended root) decides the saved queue (#5136). Its restore clears it."""
    key = str(pathlib.Path(path).absolute())
    if key not in _RESTORED:
        _RESTORING.setdefault(key, _OWED)


def _keeps_saved_queue(path: Any, *held: Any, require_readable: bool = False, receipts: bool = False) -> bool:
    """Whether a publication from this process must leave the snapshot on disk as it is: another
    thread is restoring it now, or the process holds no work at all and neither restored nor
    published that snapshot, which still names pending or running rows (or, for ``receipts``, an
    unwritten park Activity receipt). That is the previous generation's saved queue (any publication
    during the boot: a stop, Update or Rollback, a boot without a provider); an empty or partial write
    would erase saved Pauses it carries, and Resume would then find nothing to resume."""
    if (decision := _saved_queue_decision(path)) is not None:
        return decision
    return not any(held) and snapshot_names_work(path, require_readable=require_readable, receipts=receipts)


def snapshot_names_work(path: Any, *, require_readable: bool = False, receipts: bool = False) -> bool:
    """The on-disk part of the custody decision, independent of the observer process. A snapshot that cannot be read
    is unknown, never empty: it raises for ``require_readable`` and is kept otherwise (#5136). The kept answer also
    covers what the boot restore would wait on or copy aside before replacing (``queue_observation``): an absence it
    cannot confirm and a document in no form a writer saved (``queue_form``). ``require_readable`` raises for both
    instead: its proof is a confirmed absence, or a document in a saved form with both lanes."""
    from ouroboros.queue_observation import expand_shared, queue_form

    try:
        saved = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        from ouroboros.installation_stop import confirm_absent
        try:
            confirm_absent(path)
        except OSError:
            if require_readable:
                raise
            return True
        return False
    except (OSError, ValueError):
        if require_readable:
            raise
        return True
    try:
        if problem := queue_form(saved):
            raise ValueError(problem)
        expand_shared(saved)  # an unanswered reference is ambiguous, never an unowned queue
    except ValueError:
        if require_readable:
            raise
        return True
    return bool(saved.get("pending") or saved.get("running") or (receipts and saved.get("park_activity")))


def _saved_queue_decision(path: Any) -> bool | None:
    key, publication = str(pathlib.Path(path).absolute()), _queue().QUEUE_PUBLICATION
    if _queue().PRIOR_DIRECT_ROOTS.get("retry_pausing_envelopes"):
        return True
    if _RESTORING.get(key, threading.get_ident()) != threading.get_ident() or key in _RESTORE_FAILED:
        return True
    if key in _RESTORED or (publication is not None and str(pathlib.Path(publication[0]).absolute()) == key):
        return False
    return None


def saved_queue_decision() -> bool | None:
    """Serving-process knowledge alone; None leaves the decision to the saved document."""
    return _saved_queue_decision(_queue().QUEUE_SNAPSHOT_PATH)


def saved_queue_unread() -> bool:
    """Whether a failure, not custody alone, keeps the saved queue undecided: this restore could not read the queue
    or restart record, keep or apply the queue, or still owes a saved pause retry."""
    return bool(_queue().PRIOR_DIRECT_ROOTS.get("retry_pausing_envelopes")) or (
        str(pathlib.Path(_queue().QUEUE_SNAPSHOT_PATH).absolute()) in _RESTORE_FAILED)


def restore_state(path=None) -> tuple:
    """In-memory restore facts used by publication and startup (#5136)."""
    key = str(pathlib.Path(path or _queue().QUEUE_SNAPSHOT_PATH).absolute())
    return key in _RESTORED, _RESTORING.get(key), _RESTORE_FAILED.get(key)


def saved_queue_undecided(path=None) -> bool:
    restored, restoring, failed = restore_state(path)
    return failed is not None or (restoring is not None and not restored)


def saved_return_unconfirmed(root: Any) -> bool:
    """A late envelope read may have finished without the applied queue and its exact return yet reaching disk."""
    q = _queue()
    handover = q.PRIOR_DIRECT_ROOTS.get(RESTORE_PUBLICATION)
    return bool(handover and handover[0] and pathlib.Path(root).absolute() == pathlib.Path(q.DRIVE_ROOT).absolute())


def saved_return_basis(root: Any) -> dict:
    q = _queue()
    if pathlib.Path(root).absolute() == pathlib.Path(q.DRIVE_ROOT).absolute():
        return q.PRIOR_DIRECT_ROOTS.get(RESTORE_RETURN_BASIS) or {}
    return {}


def return_selection_during_restore() -> bool:
    """Memory only, under Q with the cut: published rows can still owe the rest of their boot handover."""
    q = _queue()
    return (str(q.QUEUE_SNAPSHOT_PATH.absolute()) in _RESTORING or saved_queue_decision() is not False
            or saved_return_unconfirmed(q.DRIVE_ROOT))


def saved_queue_ready(*, publisher=None) -> bool:
    """A decided queue and a live assignment loop, not just init, restoration or providerless HTTP readiness."""
    from supervisor.queue_publication import tick_publisher_alive

    live = tick_publisher_alive() if publisher is None else tick_publisher_alive(publisher)
    return bool(_queue().INITIALIZED) and live and saved_queue_decision() is False


def saved_queue_unowned(*, require_readable: bool = False, receipts: bool = False) -> bool:
    """Whether the saved queue snapshot still names work this process has not taken into custody (no
    finished restore of it, no publication of its own). Readers proving absence require a readable
    snapshot or an observed missing file. Publication keeps its existing best-effort policy. ``receipts``:
    a caller about to publish a row of its own also keeps a snapshot whose only debt is park Activity
    (never live work: readiness and the other readers ask without it)."""
    return _keeps_saved_queue(_queue().QUEUE_SNAPSHOT_PATH, require_readable=require_readable, receipts=receipts)


def __getattr__(name: str):
    """The publication moved to its own owner (``supervisor/queue_publication.py``); callers that
    still address it through this module reach the same function, resolved at call time."""
    if name in {"persist_queue_snapshot", "publish_queue_snapshot"}:
        from supervisor import queue_publication

        return getattr(queue_publication, name)
    raise AttributeError(name)


# ABI 7.0 (Q8=B): stamp on write, not required on restore. The reader expands
# schema 2's document-local ``$shared`` references before restore.
QUEUE_SNAPSHOT_SCHEMA_VERSION = 2


def _kept_service_pids() -> "set[int]":
    """PIDs of deliberately-kept (session-scope) services to spare from a worker
    tree-kill on cancel/hard-timeout. Best-effort; never raises."""
    try:
        from ouroboros.process_custody import live_kept_service_pids
        return live_kept_service_pids(pathlib.Path(_queue().DRIVE_ROOT))
    except Exception:
        return set()


def _retained_daemon_pids() -> "set[int]":
    """PIDs of the installation's live daemon roots (``daemon``-scope custody rows,
    the shared Claudexor daemon among them) that EVERY worker tree-kill spares:
    their lifetime is the installation's, not the worker's. Best-effort; never raises."""
    try:
        from ouroboros.process_custody import live_daemon_root_pids
        from ouroboros.claudexor_daemon import CUSTODY_PURPOSE
        return live_daemon_root_pids(
            pathlib.Path(_queue().DRIVE_ROOT), retained_purposes={CUSTODY_PURPOSE},
        )
    except Exception:
        return set()


APP_STOP_RESUME_NOTICE = "_app_stop_resume_notice"  # addressed mail debt, never a stop or grant


def without_app_stop_resume_notice(row: dict | None) -> dict | None:
    """For control comparisons only: omit mail debt without changing the live row."""
    if isinstance(row, dict) and APP_STOP_RESUME_NOTICE in row:
        return {key: value for key, value in row.items() if key != APP_STOP_RESUME_NOTICE}
    return row


# Preserve routing, model intent, holds and exact continuation sources on restart.
_PENDING_FIELDS = (
    'id', 'type', 'chat_id', 'text',
    'priority', 'depth', 'description', 'objective',
    'title', 'suggested_name', 'expected_output', 'constraints', 'role',
    'context', 'parent_task_id', 'root_task_id', 'session_id',
    'actor_id', 'delegation_role', 'workspace_root', 'workspace_mode',
    'project_id', 'placement_applied_at', '_project_admission_restore_hold', 'focus', 'allowed_resources',
    'deadline_at', 'task_contract', '_owner_hold', '_consciousness_continuation',
    'model_lane', 'effective_model_lane', 'model',
    'use_local_model', 'effective_executor', 'tool_profile', 'executor_route',
    'reasoning_effort', 'effort_level', 'effort_requested', 'effort_source',
    'capability_delta', 'task_group_id', 'task_group', 'subagent_envelope',
    'configured_subagent', 'memory_mode', 'drive_root', 'parent_cognitive_route',
    'subagent_availability', 'child_drive_root', 'budget_drive_root', 'task_constraint', 'executor_ref',
    'predecessor_authority_source', 'metadata', 'origin_message_ref', 'origin_message_text', 'admission_author',
    '_skip_post_task_synthesis',
    'image_source_ref', 'image_mime', 'image_caption',
    'attachment_manifest', 'attachment_images', 'attachments',
    APP_STOP_RESUME_NOTICE, '_promotion_receipt',
    '_attempt', 'review_reason', 'review_source_task_id', 'reviewer', '_budget_pause', '_park_confirmation',
    'budget_resumed_at', '_terminalization_retry', '_cancel_intent_authority_hold', '_owner_wait_resume',
    '_budget_pause_resume', '_budget_pause_hold', '_resume_selection', '_continuation_prepared', '_admission_owner_token',
    '_is_direct_chat', '_presence_turn', 'source', 'detached_at', 'detached_by', '_placement_folder',
    '_conversation_prepare',  # a turn saved across Restart still owes its first step in the worker that runs it
)

def _saved_pending_task(row: dict) -> dict:
    """Restore an older row's carrier from its result (#2870). The outer queue time wins, even null (#1805).
    Keep text or a finite epoch (direct_pause.retain_direct_hold), leaving an unknown time unknown."""
    task = dict(row["task"])
    task.pop("_folder_wait", None)  # an older build's display note: a wait is computed now, never restored
    value = row["queued_at"] if "queued_at" in row else task.get("queued_at")
    known = (isinstance(value, str) and value.strip()) or (
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0)
    from supervisor.conversation_lane import saved_carrier
    return {**task, "queued_at": value if known else None, **saved_carrier(task, _queue().DRIVE_ROOT)}


def parse_iso_to_ts(iso_ts: str) -> Optional[float]:
    """Parse ISO timestamp to Unix time."""
    txt = str(iso_ts or "").strip()
    if not txt:
        return None
    try:
        return datetime.datetime.fromisoformat(txt.replace("Z", "+00:00")).timestamp()
    except Exception:
        log.debug("Failed to parse ISO timestamp: %s", txt, exc_info=True)
        return None


def _fence_snapshot_running_rows(rows: Any, *, restored_ids: "set[str]") -> "list[str]":
    """Fence every RUNNING row that survived the shutdown with a durable cancel intent.

    Restore is the last holder of the pre-restart running list, but it is NOT a
    terminal writer: minting the intent hands each row to the one settle owner,
    which claims it, kills a worker that outlived SIGTERM, reconciles, and only
    then writes the terminal with its own text — expiring an open quiz and
    closing the paired owner wait through the task-done seam. A second writer
    here would race that surviving worker; an intent cannot. An UNREADABLE
    cancel authority mints nothing: the unknown is disclosed, never fenced, and
    neither is a row with no durable result — custody would settle that intent as
    not_found and write nothing, leaving the boot notice naming a cancellation
    that never happens. Returns the fenced task ids.
    """
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.cancel_retry_lineage import discharged_retry_latch
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, STATUS_CANCEL_REQUESTED, load_task_result
    from supervisor.ended_work_helpers import restore_custody_owns

    fenced: list[str] = []
    unreadable: list[str] = []
    unrecorded: list[str] = []
    from supervisor.restart_retention import presence_turn

    for row in rows if isinstance(rows, list) else []:
        task_id = str(row.get("id") or "") if isinstance(row, dict) else ""
        if not task_id or task_id in restored_ids:
            continue
        try:
            stored = load_task_result(_queue().DRIVE_ROOT, task_id, strict=True) or {}
            if presence_turn(row.get("task"), _queue().DRIVE_ROOT) or presence_turn(stored, _queue().DRIVE_ROOT):
                continue  # a correspondent's turn: its place's recovery settles it (the Presence sweep), not a fence
            if not stored:
                # Admission writes the durable scheduled row (task_admission.py
                # :536-543), so even a failed RUNNING mirror leaves a readable
                # row this loop fences; reaching here means the admission record
                # is missing or was deleted, and custody cannot settle an id it
                # has no record of, so the row is logged and never fenced.
                unrecorded.append(task_id)
                continue
            status = str(stored.get("status") or "")
            if status in _TRULY_TERMINAL_STATUSES or status == STATUS_CANCEL_REQUESTED or discharged_retry_latch(stored):
                continue
            if restore_custody_owns(_queue().DRIVE_ROOT, task_id, running=True):
                continue  # cancellation custody already owns this row (a closure owns only a parked one)
            intent = request_cancel(
                _queue().DRIVE_ROOT, task_id,
                reason="server_shutdown", source="snapshot_restore",
            )
        except Exception:
            unreadable.append(task_id)
            log.warning("Snapshot restore left running row %s unfenced: its cancel "
                        "authority is unreadable", task_id, exc_info=True)
            continue
        if not intent.get("already_settled"):
            fenced.append(task_id)
    for kind, task_ids in (("queue_restore_running_fence_unreadable", unreadable),
                           ("queue_restore_running_row_without_result", unrecorded)):
        if task_ids:
            _queue().append_jsonl(
                _queue().DRIVE_ROOT / "logs" / "supervisor.jsonl",
                {"ts": utc_now_iso(), "type": kind, "task_ids": task_ids},
            )
    return fenced


def _owe_remote_stops(root) -> None:
    """A Panic boot's remote step: nothing without a remote engine connection or recorded remote work; else the owed
    stops are recorded durably, and a failure here is retried by boot's receipt step (``worker_chat_lane``)."""
    from ouroboros import remote_stops

    if not remote_stops.remote_configured(root):
        return
    try:
        from ouroboros.remote_stops import record_owed_stops

        record_owed_stops(root)
    except Exception:
        log.error("Panic's owed remote stops were not recorded at restore; boot's receipt step retries.", exc_info=True)


def _retain_snapshot_pending(snapshot_pending: list, running_rows: list, *, stale: bool, certified: bool = True,
                             direct_caught: "list[str]" = (), handoffs: Optional[dict] = None, door=None,
                             strict: bool = False, read_archive: bool = True, undecided: Optional[set] = None,
                             receipt: Optional[dict] = None, waiting=None, progress_context=()) -> tuple:
    """Restore saved attempts under the door that stopped them. The direct roster names non-pooled turns. Their
    result or indexed envelope supplies chat, lane, origin and attempt. Only a matching saved source lets a direct
    turn join the parked RUNNING rows (#1196); one whose records cannot be read joins ``undecided`` for the next boot.

    A grant that never reached the worker returns to the exact pause. A failed revocation
    leaves it held. A consumed grant names interrupted work for the running fence. Exact pauses
    survive the age of the snapshot. A missing or refused source keeps its locator under a hold.
    Apply Restart or Panic while its boot marker is still present, even if its last write failed.
    An uncertified writer wait may have been refused by that door and requires Resume.

    Owner-wait handoffs need an acknowledged return transaction. Project evidence can retain a
    hold at any age. Accepted or possibly dispatched work without proof of return waits for Resume.
    Return retained rows, unseen pauses, consumed ids and pre-park roots. An unseen root uses
    its prior selection to choose the latch generation. The caller's handoffs map identifies each
    recovered successor by the interrupted attempt that owned it (#1183). ``strict`` (the late
    pass) lets a busy pause read of a running row raise instead of leaving that row to the fence;
    ``read_archive`` False (that pass) leaves a request-only pause's working state to the archive recovery duty.
    ``door`` and ``receipt`` are the restore's one look (``delegate_recovery.boot_door``); a late pass keeps that
    decision. The ordinary admission checks still apply when the work is dispatched.
    """
    from ouroboros.budget_pause import (RESTORE_REFUSAL_RECORD_UNREADABLE, RESTORE_REFUSAL_SOURCE_MISSING,
                                        budget_pause_restore_refusal)
    from ouroboros.project_admission import host_unscoped
    from ouroboros.task_results import load_task_result
    from supervisor.budget_resume import resume_hold_requires_fence, revoke_exact_budget_resume
    from supervisor.direct_roots import caught_restore_rows
    from supervisor.queue_timeouts import retry_deadline
    from supervisor.events_budget import (HOLD_OWNER_RESTART, HOLD_PANIC, HOLD_RESTORE_REFUSED_PREFIX,
                                          budget_hold_fact, hold_budget_row, hold_restored_budget_pause)
    from supervisor.restart_returns import (ends_with_its_place, hold_stopped_queue, pending_boot_stop,
                                            require_return_read_answer, return_read_gap, return_reader, returned_wait_allowed)
    from supervisor.restart_retention import (hold_after_stop, never_started, park_saved_pause, pause_ids,
                                              recover_saved_running, resettle_pause, returned_before_body, retained_pending,
                                              saved_step_refusal, HOLD_SAVED_SLEEP_RECOVERY, unseen_pause)
    from supervisor.schedule_occurrence import (first_attempt, first_dispatch_unsent, restore_snapshot_dispatch,
                                                restore_verdict, schedule_refusal_basis)

    from ouroboros.work_stop import clear_refusal, continuation_refusal, current_stop, writer_wait

    from ouroboros.delegate_recovery import boot_door, restart_receipt
    from ouroboros.delegate_restart_records import receiver_revoked
    if door is None:
        door = boot_door(_queue().DRIVE_ROOT, receipt=(receipt := {}))
    elif receipt is None:
        receipt = restart_receipt(_queue().DRIVE_ROOT)
    owner_restart, panicked = door == "owner_restart", door == "panic"
    if panicked:  # before any work is restored: remote work owes its stop (``remote_stops``)
        _owe_remote_stops(_queue().DRIVE_ROOT)
    sleep_hold_reason = HOLD_PANIC if panicked else HOLD_OWNER_RESTART if owner_restart else HOLD_SAVED_SLEEP_RECOVERY
    transaction = {} if panicked or receiver_revoked() else receipt.get("returns") or {}
    returning_queue = set(transaction.get("queue_ids") or []) | set(transaction.get("return_ids") or [])

    def selected_reader(task_id):
        return return_reader(waiting, task_id) if task_id in returning_queue else None

    named_tasks = set(transaction.get("task_ids") or [])
    receipt["verified_wait_looks"] = verified_wait_looks = {}
    stop_door = door or "app_stop"
    running_tasks = [row.get("task") for row in running_rows if isinstance(row, dict)]
    prior_roots = {str(task["id"]): copy.deepcopy(task) for task in
                   snapshot_pending + running_tasks
                   if isinstance(task, dict) and task.get("id")
                   and str(task.get("root_task_id") or task["id"]) == str(task["id"])}
    unseen: set = set()
    for task in snapshot_pending:
        if isinstance(task.get("_budget_pause_resume"), dict):
            before = pause_ids(task)
            revoke_exact_budget_resume(task, "restart_before_dispatch", door=sleep_hold_reason)
            if unseen_pause(task, before):
                unseen.add(str(task.get("id") or ""))
    direct_rows, direct_saved, direct_wait_handoffs, warm_waits = caught_restore_rows(
        _queue().DRIVE_ROOT, direct_caught, transaction, owner_restart=owner_restart, undecided=undecided)
    before_park = {str(task.get("id") or ""): pause_ids(task) for task in running_tasks if isinstance(task, dict)}
    parked = _park_pausing_running_rows(running_rows + direct_rows + direct_saved, snapshot_pending,
        sleep_hold_reason=sleep_hold_reason, strict=strict, read_archive=read_archive, warm_waits=warm_waits)
    taken = {str(task.get("id") or "") for task in snapshot_pending + direct_wait_handoffs + parked}
    recovered = recover_saved_running(
        [row for row in running_rows + direct_saved if isinstance(row, dict)
         and not row.get("pausing_envelope") and str((row.get("task") or {}).get("id") or "") not in taken],
        _queue().DRIVE_ROOT, transaction=transaction, cause=stop_door, waiting=waiting)
    if handoffs is not None:
        handoffs.update({str(task["id"]): source["from_attempt"] for task in recovered
                         if isinstance(source := task.get("_working_recovery") or task.get(SEED_RETURN), dict)
                         and source.get("source_task_id") == task["id"] and source.get("from_attempt")})
    parked += recovered
    unseen.update(str(task.get("id") or "") for task in parked
                  if unseen_pause(task, before_park.get(str(task.get("id") or ""), ("", ""))))
    retained = []
    consumed: list = []
    for task in snapshot_pending + direct_wait_handoffs + parked:
        if ends_with_its_place(task, _queue().DRIVE_ROOT, returning_queue | named_tasks):
            continue
        if owner_restart and isinstance(wait := task.get("_owner_wait_resume"), dict):
            # The question can return through another Update; its pre-Restart runs did not come with it.
            task["_owner_wait_resume"] = {**wait, "without_delegates": True}
        try:
            if resume_hold_requires_fence(task, _queue().DRIVE_ROOT):
                consumed.append(str(task.get("id") or ""))
                continue
        except (OSError, ValueError, TypeError, RuntimeError):
            retained.append(task)  # unreadable continuation authority is not interrupted work
            continue
        wait, wait_allowed = task.get("_owner_wait_resume"), False
        manual_sleep = isinstance(wait, dict) and owner_restart and wait.get("reason") == "sleep"
        if wait and not manual_sleep:
            try:
                wait_allowed = not panicked and returned_wait_allowed(_queue().DRIVE_ROOT, task, receipt)
            except (OSError, ValueError, TypeError, RuntimeError) as exc:
                if strict and return_read_gap(exc):
                    raise  # no answer yet is no refusal: the next tick asks again
                retained.append(hold_restored_budget_pause(task, _queue().DRIVE_ROOT,
                    reason=HOLD_RESTORE_REFUSED_PREFIX + "owner_wait_source_unavailable", detail=str(exc),
                    wait_look=receipt.get("look")))
                continue  # unknown authority holds this row, not unrelated accepted work
            if wait_allowed:
                verified_wait_looks[id(task)] = receipt.get("look")  # the late hold may use only this off-Q look
        if task.get("_owner_wait_resume") and (
                task["_owner_wait_resume"].get("reason") == "owner_pause" or not wait_allowed):
            # Older stop doors stamped warm pauses as question handoffs. Their
            # own pause custody wins even if that transaction was acknowledged.
            before = pause_ids(task)
            paused = park_saved_pause(task, int(task.get("_attempt") or 1),
                pathlib.Path(task.get("budget_drive_root") or _queue().DRIVE_ROOT),
                pause_source="restart_owner_wait_handoff", sleep_hold_reason=sleep_hold_reason, strict=strict)
            if paused is not None:
                task = paused
                # Keep a returned sleep's read gap on the exact pause that replaced it.
                point = (paused.get("_budget_pause") or {}).get("checkpoint") or {}
                if (not wait.get("restart_transaction_id") and isinstance(wait.get("refusal"), dict)
                        and point.get("pause_id") == "sleep-" + str(wait.get("wait_id"))):
                    paused["_budget_pause"]["refusal"] = wait["refusal"]
                if unseen_pause(task, before):
                    unseen.add(str(task.get("id") or ""))
        if not panicked and retry_deadline(task):
            # Restart cannot reissue this row. Only the reaper checks its launch proof and current controls.
            retained.append(task)
            continue
        # Import opaque owner/cap carriers even for an exact saved Pause. Its
        # single-use Resume is a separate authority from ordinary queue replay.
        recovery = task.get("_working_recovery") or {}
        awaiting = isinstance(recovery, dict) and bool(recovery.get("pending_rolling_sha256"))
        read = selected_reader(str(task.get("id") or ""))
        schedule_first_attempt = first_attempt(task)
        # First occurrences already have tick readers; a successor still owed its digest has the archive duty.
        verdict, first_unsent = (restore_snapshot_dispatch(task, read=None if awaiting else read,
            waits_on=return_read_gap if awaiting or schedule_first_attempt else require_return_read_answer)
            if read else (restore_verdict(task), False))
        schedule_replay = verdict == "replay"
        if (schedule_replay and task.get("admitted_dispatch") == "possible"
                and (first_unsent if read else first_dispatch_unsent(task))):
            # Its receipt proves no first handoff: never started, under this stop's own rule.
            task["admitted_dispatch"] = "none"
            if continuation_refusal(task).get("dispatch_unknown"):
                clear_refusal(task)
        # Busy at boot proves neither way: this stop's rule for an unsent row, under Project
        # custody that re-reads the receipt each tick (``revalidate_project_holds``).
        recheck = (verdict == "busy" and task.get("admitted_dispatch") == "possible" and schedule_first_attempt
                   and budget_hold_fact(task) is None)
        if _exact_pause_row(task):
            refusal = budget_pause_restore_refusal(_queue().DRIVE_ROOT, task)
            if refusal in (RESTORE_REFUSAL_SOURCE_MISSING, RESTORE_REFUSAL_RECORD_UNREADABLE):  # a settling pause stays
                # owed; a proven loss keeps its word, also over a record that cannot answer now (read nothing more)
                refusal = resettle_pause(task, task.get("budget_drive_root") or _queue().DRIVE_ROOT,
                                         unread=refusal if refusal == RESTORE_REFUSAL_RECORD_UNREADABLE else "")
            retained.append(task if not refusal else hold_restored_budget_pause(
                task, _queue().DRIVE_ROOT, reason=HOLD_RESTORE_REFUSED_PREFIX + refusal))
            if task["_budget_pause"].get("reason") in {"sleep", "authority"}:
                retained_pending(task, sleep_hold_reason=sleep_hold_reason)  # an older snapshot can lack its hold
        elif task.get("_owner_wait_resume"):
            # An existing Project hold is custody; its revalidation reads the owner-wait authority.
            if not manual_sleep and (budget_hold_fact(task) or continuation_refusal(task) or wait_allowed):
                retained.append(task)
            else:  # a refused cold handoff keeps its exact wait source, held for Resume
                handoff = dict(task)
                handoff.pop("_owner_wait_resume", None)
                recovered_wait = recover_saved_running(
                    [{"task": handoff, "attempt": int(task.get("_attempt") or 1)}], _queue().DRIVE_ROOT,
                    transaction={}, cause=stop_door)
                if recovered_wait:
                    retained.extend(recovered_wait)
                else:
                    try:
                        current = (load_task_result(_queue().DRIVE_ROOT, str(task.get("id") or ""),
                                                    strict=True) or {}).get("owner_wait") or {}
                    except (OSError, ValueError, TypeError, RuntimeError):
                        current = None  # unreadable is not a closed or missing wait
                    if current is None or (current.get("state") == "waiting"
                            and current.get("wait_id") == task["_owner_wait_resume"].get("wait_id")):
                        retained.append(hold_restored_budget_pause(
                            task, _queue().DRIVE_ROOT, reason=HOLD_RESTORE_REFUSED_PREFIX + "owner_wait_source_unavailable",
                            detail="the saved wait could not be restored; its original handoff is retained, not replayed"))
        else:
            # Age or an unavailable receipt cannot erase accepted Project work;
            # assignment still requires positive original no-dispatch authority.
            project_hold, dispatch = task.get("_project_admission_restore_hold"), task.get("admitted_dispatch")
            returned = returned_before_body(task, read=read)  # a carrier's pre-body return, never launched since
            recheck = recheck or returned is None  # unknown keeps this stop's authority until a readable recheck
            if not project_hold and (task.get("project_id") or "_project_admission" in task) and (
                    stale or dispatch != "none" or not schedule_replay):
                project_hold = {"reason": "project_routing_fence_lookup_failed", "detail": (
                    "The saved task needs original Project and no-dispatch verification."
                    if isinstance(task.get("_project_admission"), dict) else
                    "The original Project basis has unknown historical identity; automatic recovery is not authorized.")}
            elif (not project_hold and host_unscoped(task) and not stale and dispatch != "none" and schedule_replay
                  and not returned and not awaiting):
                project_hold = {"reason": "project_routing_fence_lookup_failed",
                                "detail": "The task may already have reached a worker; automatic recovery is not authorized."}
            elif not project_hold and recheck:
                project_hold = {"reason": "project_routing_fence_lookup_failed", "detail": (
                    "The return receipt was unreadable at restore; recovery is checked when it is readable.")}
            saved_or_accepted = (never_started(task) or isinstance(task.get("_working_recovery"), dict)
                                 or isinstance(task.get(SEED_RETURN), dict) or returned and not project_hold)
            kept = pending_boot_stop(task) or retained_pending(task, sleep_hold_reason=sleep_hold_reason)
            saved_refusal = ""
            if panicked and not current_stop(task) or not certified and writer_wait(task):
                # This also covers a planned delegate return under Project custody:
                # its current stop must survive consumption of the installation input.
                row = hold_stopped_queue(dict(task), _queue().DRIVE_ROOT, stop_door, proof=returned,
                                         persist_result=returned is not None)
            elif kept:
                row = task
            elif read is not None and (saved_or_accepted and (schedule_replay or (
                    verdict == "possible" and (awaiting or not (saved_refusal := saved_step_refusal(
                        task, _queue().DRIVE_ROOT, read=read))))
                    or awaiting and verdict == "busy") or recheck):
                # The fresh Restart returns it, or its own saved step past a schedule's ``possible`` (#3192); a successor
                # still owed its digest keeps waiting through an unanswered receipt read: its archive duty decides.
                row = task
            elif owner_restart and (returned or returned is None):
                row = hold_stopped_queue(dict(task), _queue().DRIVE_ROOT, stop_door, proof=returned,
                                         persist_result=returned is not None)
            elif owner_restart and (never_started(task) and schedule_replay or recheck):
                # A saved row with no card (an admission whose receipt is unknown, saved unnamed) gets no new one:
                # a held queue row stays its only record, as every other door keeps it (``hold_stopped_queue``).
                row = hold_after_stop(dict(task), _queue().DRIVE_ROOT, HOLD_OWNER_RESTART, existing_result_only=True)
            elif (owner_restart and (not schedule_replay or not never_started(task))
                  or (dispatch == "possible" or verdict == "possible") and not project_hold and (
                      not schedule_replay or (saved_refusal := saved_step_refusal(task, _queue().DRIVE_ROOT)))):
                row = dict(task)  # a committed mark under a stale snapshot is held as visibly as its own
                if (not transaction and stop_door == "app_stop"
                        and saved_refusal in {"resume_evidence_unavailable", "saved_work_unverified"}):
                    # Keep the ordinary exit beside its refusal; Resume must verify the source and attempt again.
                    hold_stopped_queue(row, _queue().DRIVE_ROOT, stop_door, proof=returned)
                basis = saved_refusal or (schedule_refusal_basis(verdict) if not schedule_replay else "dispatch_unconfirmed")
                hold_budget_row(row, reason="dispatch_outcome_unknown", extra={"refusal_basis": basis},
                                result_root=_queue().DRIVE_ROOT)
            elif not project_hold and not schedule_replay:
                continue  # settled, contended or unprovable: the occurrence reconcile owns it
            elif saved_or_accepted or recheck:
                # Quit/crash retain ALL accepted work for explicit Resume (#1563), a saved step whose next attempt
                # never launched at any snapshot age. Project verification is independent: healing it cannot release
                # the owner's application-stop hold, even for a fresh snapshot.
                row = hold_stopped_queue(dict(task), _queue().DRIVE_ROOT, stop_door, proof=returned,
                                         persist_result=returned is not None)
            elif not project_hold and stale:
                continue  # no provable never-started fact: the old snapshot-age rule still decides
            else:
                row = task  # Project custody is retained, not replayed: terminal/cancel checks below still run
            retained.append({**row, "_project_admission_restore_hold": project_hold} if project_hold else row)
    if consumed:
        _queue().append_jsonl(
            _queue().DRIVE_ROOT / "logs" / "supervisor.jsonl",
            {"ts": utc_now_iso(), "type": "queue_restore_stale_consumed_grant_rows",
             "task_ids": consumed, "action": "fenced_as_running_work"},
        )
    from supervisor.restart_retention import _record_refused_returns

    kept_ids = {str(task.get("id") or "") for task in retained}
    _record_refused_returns(_queue().DRIVE_ROOT, {
        str(task["id"]): "planned_handoff_not_retained" for task in snapshot_pending
        if task.get("id") in named_tasks and task["id"] not in kept_ids}, stop_door)
    from ouroboros.presence_carrier import adopt_saved_records
    from supervisor.task_dispatch import restore_progress_ancestors

    restore_progress_ancestors(retained, progress_context, running_tasks, snapshot_pending, retained)
    adopt_saved_records(retained, _queue().DRIVE_ROOT, read_for=selected_reader, on_gap=require_return_read_answer)
    return retained, unseen, consumed, prior_roots


def _raise_parked_root_fences(retained: list, unseen: "set[str]" = frozenset(),
                              prior_roots: Optional[dict] = None) -> None:
    """Raise the root admission latches restore owes — AFTER the snapshot's fence
    map is restored, or the restore would erase it. That map stays the authority:
    an old marker cannot replace its latch. A pause it never recorded (``unseen``)
    follows the live generation rule using the root's pre-park selection. An
    owner marker raises its queue root's durable owner fence, never the identity it
    saved: released raises nothing (only the root's own Resume lifts it), closed
    raises the current fence; unreadable or absent authority keeps the map's latch,
    else the marker's."""
    if not retained:
        return
    from supervisor.events_budget import _set_root_budget_pause_locked
    from ouroboros.owner_pause import REASON_OWNER, fence_closed, read_fence

    with _queue()._queue_lock:
        for parked in retained:
            marker = parked.get("_budget_pause") if isinstance(parked.get("_budget_pause"), dict) else {}
            task_id = str(parked.get("id") or "")
            root_id = str(parked.get("root_task_id") or task_id)
            try:
                owner = read_fence(pathlib.Path(parked.get("budget_drive_root") or _queue().DRIVE_ROOT), root_id)
                latch = {"cause": "owner_pause", "fence_id": owner["fence_id"],
                         "paused_at": owner.get("requested_at")} if fence_closed(owner) else None
            except Exception:
                owner = latch = None
            root_scoped = str(marker.get("scope") or "") == "root"
            latch_root = root_id if marker.get("reason") == REASON_OWNER else str(marker.get("root_task_id") or "")
            if root_scoped and marker.get("reason") == REASON_OWNER and owner:
                if latch:
                    marker["fence_id"] = _set_root_budget_pause_locked(root_id, latch)["fence_id"]
            elif root_scoped and latch_root:
                current = _queue().BUDGET_ROOT_FENCES.get(latch_root)
                if task_id in unseen and marker.get("reason") != REASON_OWNER:
                    pause = {**marker, "fence_id": None} if current else marker
                    marker["fence_id"] = _set_root_budget_pause_locked(
                        latch_root, pause, prior_root=(prior_roots or {}).get(latch_root, {}))["fence_id"]
                elif current:
                    marker["fence_id"] = current["fence_id"]
                elif marker.get("reason") == REASON_OWNER or task_id in unseen:
                    if marker.get("reason") == REASON_OWNER:
                        log.warning("Owner fence of %s unknown at restore; %s keeps its saved latch", root_id, task_id)
                    marker["fence_id"] = _set_root_budget_pause_locked(latch_root, marker)["fence_id"]
            if task_id and root_id == task_id:
                # A crash after the eligible snapshot but before the final
                # durable Resume commit leaves this fence closed. Rebuild its
                # projection so explicit Resume can finish the same action.
                if owner is None:
                    log.warning("Owner fence unreadable at restore; launch stays refused for %s", task_id)
                elif latch and task_id not in _queue().BUDGET_ROOT_FENCES:
                    _set_root_budget_pause_locked(task_id, latch)


def _refuse_restore_invalid_fences(snapshot_pending: list, *, budget: bool = False) -> int:
    """Malformed fences never restore ordinary work. Invalid acceptance evidence
    cancels ordinary rows; invalid budget evidence leaves them unrestored.

    A saved EXACT budget pause is the exception (#1196): it is retained as a
    typed, non-dispatchable HOLD with its ORIGINAL ``_budget_pause`` locator
    (an earlier restore hold on the same row is kept), appended to PENDING
    directly, never cancelled — the owner's next Resume re-validates it. A
    pause whose durable result is already terminal is left alone. Returns the
    number of retained rows.
    """
    from ouroboros.task_results import (
        _TRULY_TERMINAL_STATUSES, STATUS_CANCELLED, load_task_result, task_result_ended, write_task_result,
    )
    from supervisor.events_budget import (
        HOLD_INVALID_ACCEPTANCE_FENCE_SNAPSHOT, HOLD_INVALID_BUDGET_FENCE_SNAPSHOT,
        hold_restored_budget_pause,
    )
    from ouroboros.work_stop import continuation_refusal
    from supervisor.restart_retention import retained_pending

    cancelled: list[str] = []
    retained: list[str] = []
    skipped_terminal: list[str] = []
    for task in snapshot_pending:
        task_id = str(task.get("id") or "")
        if not task_id:
            continue
        if task.get("_project_admission_restore_hold") or task.get("project_id"):
            # Broken restore evidence belongs to the continuation, not to the owner.
            held = {**task, "_project_admission_restore_hold": task.get("_project_admission_restore_hold") or {
                "reason": "project_routing_fence_lookup_failed", "detail": "Independent restore authority is invalid.",
            }}
            hold_restored_budget_pause(held, _queue().DRIVE_ROOT,
                reason=HOLD_INVALID_BUDGET_FENCE_SNAPSHOT if budget else HOLD_INVALID_ACCEPTANCE_FENCE_SNAPSHOT)
            with _queue()._queue_lock:
                _append_held_pending_row(held)
            retained.append(task_id)
            continue
        if not (_exact_pause_row(task) or retained_pending(task)):
            cancelled.append(task_id)
            continue
        try:
            stored = load_task_result(_queue().DRIVE_ROOT, task_id, strict=True) or {}
            if str(stored.get("status") or "") in _TRULY_TERMINAL_STATUSES:
                skipped_terminal.append(task_id)
                continue
        except Exception:
            log.debug("Result authority unreadable for paused row %s; retained held", task_id, exc_info=True)
        held = dict(task)
        if not continuation_refusal(held):
            held = hold_restored_budget_pause(
                held, _queue().DRIVE_ROOT, reason=(HOLD_INVALID_BUDGET_FENCE_SNAPSHOT if budget
                                                  else HOLD_INVALID_ACCEPTANCE_FENCE_SNAPSHOT),
                detail="the snapshot's fence evidence was malformed; the saved pause is "
                       "retained, not cancelled, until an explicit Resume re-validates it")
        with _queue()._queue_lock:
            _append_held_pending_row(held)
        retained.append(task_id)
    _queue().append_jsonl(
        _queue().DRIVE_ROOT / "logs" / "supervisor.jsonl",
        {"ts": utc_now_iso(), "type": ("queue_restore_invalid_budget_root_fences" if budget
                                      else "queue_restore_invalid_acceptance_fences"),
         "affected_task_ids": cancelled, "action": "fail_closed_no_restore",
         "retained_budget_paused_task_ids": retained, "skipped_terminal_task_ids": skipped_terminal},
    )
    try:
        for task in ([] if budget else snapshot_pending):
            task_id = str(task.get("id") or "")
            if task_id and task_id in cancelled and not task_result_ended(load_task_result(_queue().DRIVE_ROOT, task_id)):
                write_task_result(
                    _queue().DRIVE_ROOT, task_id, STATUS_CANCELLED, **cancelled_after_look(
                        _queue(), task, task_id,
                        result="Task was not restored because its acceptance-fence snapshot was invalid."),
                )
    except Exception:
        log.warning("Failed to terminalize tasks from invalid acceptance-fence snapshot", exc_info=True)
    return len(retained)


def _guard_split_return(task: dict) -> None:
    # Even a later Stop or Resume can reach this row before boot verifies the old
    # pool. Compare spellings here, physical identity off Q in _hold_split_returns.
    task.pop("_prior_terminal_unchecked", None)  # a previous queue cannot confirm this boot's check
    if split_return_attempt(task) is not None and str(task["drive_root"]) != str(_queue().DRIVE_ROOT):
        task["_prior_terminal_unchecked"] = PRIOR_OWNER_UNCONFIRMED


def _append_held_pending_row(task: dict, *, stopping=False) -> bool:
    """Keep one held row in PENDING with queue-order facts (lock held).
    Its queue time is the saved one; a row that kept none stays unknown (#1805)."""
    _guard_split_return(task)
    if stopping and not task.get("_prior_terminal_unchecked"):
        return False  # Only a possible split return needs its locator kept for Stop.
    if "_queue_seq" not in task:
        _queue().QUEUE_SEQ_COUNTER_REF["value"] += 1
        task["_queue_seq"] = _queue().QUEUE_SEQ_COUNTER_REF["value"]
    task.setdefault("queued_at", None)
    _queue().PENDING.append(task)
    _queue().sort_pending()
    return True


def _park_pausing_running_rows(running_rows: list, snapshot_pending: list, *,
                              sleep_hold_reason: str = "saved_sleep_recovery", strict: bool = False,
                              read_archive: bool = True, warm_waits: Optional[dict] = None) -> list:
    """A worker can save its continuation before the park event reaches the queue. Park
    that running attempt through the normal retention predicate. The restore barrier then
    confirms its exact id for Resume. An unused grant is revoked first and a failed revocation
    keeps the saved work under a hold. A consumed grant or explicit Stop keeps running custody.
    A row already present in PENDING has a custodian and needs no second placement.
    ``strict``: a busy pause read raises for the caller's retry. A request-only
    pause whose working state its archive cannot answer now (or, with ``read_archive`` False, is not
    read here) is that known attempt, retained as a settling row (``settling_row``). Either way its clock is this
    restore's observation of the dead attempts, taken before any archive read: a slow read adds no execution.
    ``warm_waits`` is this boot's prior observations, never a field read from the snapshot."""
    from ouroboros.store import StoreBusy
    from supervisor.restart_retention import PAUSE_REQUEST_ONLY, observe_pause_retention, park_saved_pause, settling_row

    pending_ids = {str(row.get("id") or "") for row in snapshot_pending if isinstance(row, dict)}
    parked: list = []
    observed = time.time()
    warm_waits = warm_waits or {}
    for row in running_rows if isinstance(running_rows, list) else []:
        if not isinstance(row, dict) or not isinstance(row.get("task"), dict):
            continue
        task = dict(row["task"])
        task_id = str(task.get("id") or "")
        if not task_id or task_id in pending_ids:
            continue
        attempt = int(row.get("attempt") or task.get("_attempt") or 1)
        result_root = pathlib.Path(task.get("budget_drive_root") or _queue().DRIVE_ROOT)
        warm = warm_waits.get((result_root, task_id, attempt), "")
        observed_pause = observe_pause_retention(result_root, task_id, attempt, strict=strict, warm=warm)
        retention, pause = observed_pause
        stops = {}
        try:
            if retention == PAUSE_REQUEST_ONLY:
                from ouroboros.cancel_intents import has_active_intent
                from ouroboros.working_checkpoint import complete_pause_from_working

                # This process is dead. Preserve its saved cognition under the same
                # pause; a working retry alone would leave the sleep launch fence shut.
                if not has_active_intent(result_root, task_id, strict=True):
                    if not read_archive:
                        raise BlockingIOError("a publication reads no archive")
                    complete_pause_from_working(result_root, task_id, pause, attempt, paused_at=observed, stops=stops)
        except (OSError, StoreBusy):
            if pause:
                parked.append(settling_row(task, attempt, pause, pause_source="restart_during_pausing",
                                           observed_at=observed, sleep_hold_reason=sleep_hold_reason,
                                           external_runs=stops.get("external_runs")))
                continue
            log.warning("Could not complete interrupted pause of %s from saved work", task_id, exc_info=True)
        except Exception:
            log.warning("Could not complete interrupted pause of %s from saved work", task_id, exc_info=True)
        parked_task = park_saved_pause(task, attempt, result_root, pause_source="restart_during_pausing",
                                       sleep_hold_reason=sleep_hold_reason, strict=strict,
                                       observed=observed_pause if warm or retention not in {"", PAUSE_REQUEST_ONLY} else None)
        if parked_task is not None:
            parked.append(parked_task)
    if parked:
        _queue().append_jsonl(
            _queue().DRIVE_ROOT / "logs" / "supervisor.jsonl",
            {"ts": utc_now_iso(), "type": "queue_restore_parked_budget_pauses",
             "task_ids": [str(task.get("id") or "") for task in parked]},
        )
    return parked


def _descends_from(task: Any, roots: "set[str]", pending_by_id: dict) -> bool:
    """Whether this row's lineage reaches ANY of ``roots``.

    The whole ancestry is walked, not just the immediate parent: a snapshot holds
    a tree, and a grandchild of an interrupted root is as unstartable as its
    child. ``root_task_id`` answers first because a deep row names its root
    directly; the parent chain is then followed through the snapshot's own rows,
    which is every ancestor a restore can resolve without reading disk.
    """
    if not roots or not isinstance(task, dict):
        return False
    if str(task.get("root_task_id") or "") in roots:
        return True
    current = task
    seen: set[str] = set()
    while isinstance(current, dict):
        parent_id = str(current.get("parent_task_id") or "")
        if not parent_id or parent_id in seen:
            return False
        if parent_id in roots:
            return True
        seen.add(parent_id)
        current = pending_by_id.get(parent_id)
    return False


def _interrupted_ancestors(fenced_running: "list[str]", snapshot_pending: list, *, unknown: set) -> "set[str]":
    """The ids whose interruption a restored PENDING child cannot survive.

    The rows this boot just fenced, plus the ancestors an EARLIER boot already
    handed to cancellation custody: a multi-boot stop settles the root first, so
    by the time the child is read again its parent is no longer a RUNNING row —
    only an active intent or a stored ``cancelled`` result with the shutdown
    cause proves what happened to it. Queued ancestors are read alike. ``unknown``
    collects unreadable, missing or never-admitted ones: a parent wrote its
    running result before spawning a child, so absence is never permission.
    """
    from ouroboros.cancel_intents import has_active_intent
    from ouroboros.task_results import STATUS_CANCELLED, load_task_result

    interrupted = set(fenced_running)
    candidates: set[str] = set()
    for task in snapshot_pending:
        if not isinstance(task, dict) or not str(task.get("parent_task_id") or ""):
            continue
        for key in ("parent_task_id", "root_task_id"):
            ancestor = str(task.get(key) or "")
            if ancestor and ancestor not in interrupted:
                candidates.add(ancestor)
    for ancestor in candidates:
        try:
            if has_active_intent(_queue().DRIVE_ROOT, ancestor, strict=True):
                interrupted.add(ancestor)
                continue
            stored = load_task_result(_queue().DRIVE_ROOT, ancestor, strict=True)
        except Exception:
            log.warning("Snapshot restore could not read ancestor %s", ancestor, exc_info=True)
            stored = None
        if not stored or stored.get("admission_outcome") == "never_admitted":
            unknown.add(ancestor)  # never a proven interruption: a scope-verifiable child waits
            continue
        origin = stored.get("cancel_origin")
        if (
            str(stored.get("status") or "") == STATUS_CANCELLED
            and isinstance(origin, dict)
            and str(origin.get("reason") or "") == "server_shutdown"
        ):
            interrupted.add(ancestor)
    return interrupted


def _record_queue_restore(
    *, restored: int = 0, skipped_terminal: int = 0,
    cancel_authority_holds: Optional[list] = None, blocked_admission: Optional[list] = None,
    invalid_task_depth: Optional[list] = None, terminalized_running: Optional[list] = None,
    pending_parent_interrupted: Optional[list] = None, direct_roots_incomplete: bool = False,
) -> None:
    """The one durable row a restore leaves: what it revived, what it left to
    cancellation custody, which surviving RUNNING rows it fenced, and which
    PENDING children it refused to start behind an interrupted parent. A stale
    snapshot with nothing to revive still records the fences it minted, and a
    direct-root roster that could not name its live turns is disclosed as the
    gap it is."""
    if not (restored or skipped_terminal or blocked_admission or terminalized_running
            or pending_parent_interrupted or direct_roots_incomplete):
        return
    _queue().append_jsonl(
        _queue().DRIVE_ROOT / "logs" / "supervisor.jsonl",
        {
            "ts": utc_now_iso(),
            "type": "queue_restored_from_snapshot",
            "restored_pending": restored,
            "skipped_terminal": skipped_terminal,
            "cancel_authority_holds": list(cancel_authority_holds or []),
            "blocked_admission": list(blocked_admission or []),
            "invalid_task_depth": list(invalid_task_depth or []),
            "terminalized_running": list(terminalized_running or []),
            "pending_parent_interrupted": list(pending_parent_interrupted or []),
            "direct_roots_incomplete": bool(direct_roots_incomplete),
        },
    )


def _release_successor_fences(raw_fences: Any, raw_budget: Any, pending: list, handoffs: dict) -> Any:
    """#1183: only a validated stopped-generation handoff releases a fence. ``handoffs``
    names the RUNNING rows of the previous generation that recovery turned into their
    successors (``recover_saved_running``: exact source task and attempt); that ended
    attempt's own active fence must not cancel the retained successor continuing its
    work. An attempt number alone proves nothing; malformed lists stay for the typed refusal."""
    if not isinstance(raw_fences, list) or not all(isinstance(row, dict) for row in raw_fences):
        return raw_fences
    from supervisor.queue_transitions import release_ended_attempt_fences_locked

    paused = ({str(row.get("root_task_id") or "") for row in raw_budget if isinstance(row, dict)}
              if isinstance(raw_budget, list) else set())
    fences = dict(enumerate(raw_fences))
    for task in pending:
        source = task.get("_working_recovery") if isinstance(task, dict) else None
        task_id = str(task.get("id") or "") if isinstance(task, dict) else ""
        if isinstance(source, dict) and task_id in handoffs and source.get("from_attempt") == handoffs[task_id]:
            release_ended_attempt_fences_locked(fences, task_id, task_attempt=int(handoffs[task_id]),
                                                paused_roots=paused)
    return list(fences.values())


def restore_pending_from_snapshot(
    max_age_sec: int = 900, *, terminalized: Optional[list] = None, waiting: Optional[Callable[[str, str], bool]] = None,
    stop_requested: Callable[[], bool] = lambda: False,
) -> Optional[int]:
    """Restore retained pending tasks from the queue snapshot.

    Return the PENDING count. ``terminalized`` collects RUNNING ids fenced with Stop.
    Publication keeps the saved queue throughout restore and after an undecided or
    interrupted read (``_keeps_saved_queue``, #5136). The boot's ``waiting(code, detail)`` returns
    whether to retry an undecided look, or confirms the warning before ``set_aside``.
    Check ``stop_requested`` after reads and before applying. Neither callback interrupts
    application. None means stopped before application or receipt spend. Without a wait,
    one look decides or keeps the snapshot (0). A waiting boot never retries failed
    application in this process. Remove the direct-roots fragment only after reading
    every caught turn, deciding the restore and saving the rows.
    """
    from ouroboros.installation_stop import hold_input

    hold_input(_queue().DRIVE_ROOT, None)  # only a restore that ends below names its Panic input (#5015)
    key = str(pathlib.Path(_queue().QUEUE_SNAPSHOT_PATH).absolute())
    if waiting is not None and _RESTORE_FAILED.get(key) == "apply":  # a boot never applies it twice in one process
        raise RuntimeError(f"The saved task queue could not be restored earlier in this process. {_RESTORE_REPAIR}")
    # A revival over a stop's undecided queue, or a boot's owed restore beside rows admitted meanwhile, still restores.
    if _queue().PENDING and key not in _RESTORE_FAILED and _RESTORING.get(key) != _OWED:
        return 0
    _queue().inherit_worker_pool()  # an explicit restore also takes custody after a standalone init
    _RESTORING[key] = threading.get_ident()
    try:
        restored = _restore_pending(key, max_age_sec, terminalized, waiting=waiting, stop_requested=stop_requested)
        if restored is None:
            return None
        from ouroboros.delegate_resume import restore_recovered_writer_hints
        try:
            restore_recovered_writer_hints(_queue().DRIVE_ROOT)
        except Exception:
            from supervisor.owner_pause_control import defer_failed_recovery_discovery
            defer_failed_recovery_discovery(_queue().DRIVE_ROOT)
            log.warning("Recovered writer fences unavailable during queue restore", exc_info=True)
        return restored
    finally:
        _RESTORING.pop(key, None)


def _absent_direct_ids(task_ids, pending, running):
    """An in-process supervisor revival can still see live direct turns. A stopped conversation-lane
    turn already has its RUNNING row (#2654). The orphan roster can name it again after the snapshot
    ages out. Two successors with that id would each lose admission to the other's custody."""
    from supervisor.active_activity import get_direct_activity_registry
    held = {row.get("activity_id") for row in get_direct_activity_registry().snapshot()}
    held.update(task.get("id") for task in pending)
    held.update(row.get("id") for row in running if isinstance(row, dict))
    return [tid for tid in task_ids if tid not in held]


def _saved_envelope_rows(pending, running):
    from ouroboros.store import acquisition_budget
    from ouroboros.store_hot_facts import pausing_envelopes
    with acquisition_budget(0):
        envelopes = pausing_envelopes(_queue().DRIVE_ROOT)
    return [{"id": tid, "task": envelopes[tid], "attempt": envelopes[tid]["_attempt"], "pausing_envelope": True}
            for tid in _absent_direct_ids(envelopes, pending, running)]


def retry_pausing_envelopes(q):
    """Complete the original boot decision before another publication replaces its snapshot. A busy read of a
    saved pause leaves the whole decision to the next publication: read as no pause, it would cancel that work.
    No archive is read here: a request-only pause it finds joins PENDING as a settling row (``settling_row``)."""
    retry = q.PRIOR_DIRECT_ROOTS.get("retry_pausing_envelopes")
    if retry is None:
        return True
    key = str(q.QUEUE_SNAPSHOT_PATH.absolute())
    if q._queue_lock._is_owned():
        return False
    with q._queue_lock:
        if key in _RESTORING or retry is not q.PRIOR_DIRECT_ROOTS.get("retry_pausing_envelopes"):
            return False
        _RESTORING[key] = threading.get_ident()
        pending = list(q.PENDING)
        running = [{"id": tid, "task": row.get("task") if isinstance(row, dict) else None}
                   for tid, row in q.RUNNING.items()]
    try:
        rows = _saved_envelope_rows(pending, running)
        if rows:
            from ouroboros.project_lease import spell_folders
            retained, unseen, _, prior = _retain_snapshot_pending([], rows, stale=True, door=retry["door"], strict=True,
                read_archive=False, receipt=retry.get("receipt"), progress_context=(*pending, *(r["task"] for r in running)))
            spell_folders(retained)  # off Q, before queueing: each row's folders as its volume spells them (#5153)
            fenced = _fence_snapshot_running_rows(rows, restored_ids={task["id"] for task in retained})
            roots, malformed, budget = retry["fences"]
            with q._queue_lock:
                live = {task["id"]: task for task in q.PENDING}
                retained = [task for task in retained if task["id"] not in live and task["id"] not in q.RUNNING]
                current, invalid = snapshot_acceptance_roots(list(q.ACCEPTANCE_FENCES.values()))
            lineage = {**live, **{task["id"]: task for task in retained}}
            _restore_retained(retained, lineage, fenced, (roots | current, malformed or invalid, budget), unseen, prior,
                             late=True, wait_looks=(retry.get("receipt") or {}).get("verified_wait_looks"))
        # The boot's orphan rule on the live queue: only a latch that boot left, still that very row, over a tree
        # with no PENDING or RUNNING member now (a finished task's check). A newer latch is the live queue's own.
        swept = [root for root, fence in retry.get("orphans", {}).items()
                 if clear_budget_root_fence_for_settled_tree({"id": root}, fence=fence)]
        if swept:
            q.append_jsonl(q.DRIVE_ROOT / "logs" / "supervisor.jsonl", {
                "ts": utc_now_iso(), "type": "budget_root_fence_orphan_swept", "root_task_ids": sorted(swept)})
        with q._queue_lock:
            from supervisor.queue_publication import mark_dirty_locked
            q.PRIOR_DIRECT_ROOTS.pop("retry_pausing_envelopes")
            mark_dirty_locked("queue_restored")
        return True
    except Exception:
        log.debug("Boot pause envelopes still unreadable", exc_info=True)
        return False
    finally:
        _RESTORING.pop(key, None)


def archive_recovery_owed(q) -> bool:
    """Memory alone: a settling pause, deferred checkpoint or split drive read, or an unwritten refusal."""
    from ouroboros.work_stop import archive_source_state
    from supervisor.restart_returns import split_check_owed
    from supervisor.restart_retention import REFUSAL_UNSAID

    return any(archive_source_state(task) == "waiting" or task.get(REFUSAL_UNSAID) or split_check_owed(task)
               for task in list(q.PENDING) if isinstance(task, dict))


def settle_archive_recovery(q, *, stop_requested) -> None:
    """Only this single-flight duty retries boot's deferred archive reads off Q, outside publication and assignment.
    First write any still-current refusal without reopening the archive. Then settle pauses, freeze successors'
    digests and check returned waits for an ending on their worker's drive. A generation stop ends the pass."""
    from supervisor.restart_returns import settle_update_waits
    from supervisor.restart_retention import (REFUSAL_UNSAID, _project_refusal, freeze_pending_checkpoints,
                                              settle_pause_sources)

    with q._queue_lock:
        unsaid = [(task, debt) for task in q.PENDING if isinstance(debt := task.get(REFUSAL_UNSAID), dict)]
    for task, debt in unsaid:
        if stop_requested():
            return
        _project_refusal(q, task, debt["attempt"], debt["refusal"], pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT))
    settle_pause_sources(q, stop_requested=stop_requested)
    if not stop_requested():
        freeze_pending_checkpoints(q, stop_requested=stop_requested)
    if not stop_requested():
        settle_update_waits(q, stop_requested=stop_requested)


def _publish_restored() -> Optional[bool]:
    """Write what the restore decided: True only once it is on disk, the one fact that lets the handover go."""
    from supervisor.restart_retention import publish_pending_parks
    with _queue()._queue_lock:
        for task in _queue().PENDING:
            if (task.get("_budget_pause") or {}).get("exact_continuation") and not task.get("_park_confirmation"):
                # Old snapshots can lack a receipt. A probe is never exported as one.
                task["_park_confirmation"] = {"source": None}
    return publish_pending_parks(_queue(), "queue_restored", final=True)


def _hand_over(direct_roots: dict, publish: bool, *, transaction=None, undecided=()) -> bool:
    """Confirm the applied queue independently of whether its old direct fragment can be removed (#5136)."""
    from supervisor.direct_roots import release_direct_roots

    q, fragment = _queue(), None if undecided else direct_roots.get("read")
    if q.PRIOR_DIRECT_ROOTS.get("retry_pausing_envelopes"):
        if transaction or fragment is not None:
            q.PRIOR_DIRECT_ROOTS[RESTORE_PUBLICATION] = (transaction or {}, fragment)
        return False  # the late reader does not publish: its next writer completes exactly this handover
    saved = not publish or _publish_restored() is True
    if saved and fragment is not None:
        release_direct_roots(q.DRIVE_ROOT, fragment)
    elif direct_roots.get("read") is not None:
        log.warning("Direct-roots fragment kept for the next boot: the restore's rows are not all on disk or read")
    return saved


_RESTORE_REPAIR = "If it fails again after Restart, update Ouroboros or restore the queue from a backup, keeping the current file."


def _rearm_confirmed_question_returns(rows: list) -> None:
    """Replay a confirmed question return the announcing process died before writing (#7087).

    ``recover_question_grant`` verifies the saved receipt against the wait and announces the end, but
    the card write is deferred and the receipt lives in memory only: a hold write that fails while the
    queue still retains the held successor, then a process loss before the retry, would erase the
    confirmed return and a late answer would reach the task without its assumption. The confirmation
    rides the successor's recovery locator; restore replays the announcement under the grant's own
    CAS, so a superseded, provisional or control-only row ends nothing. The hold is never touched."""
    from ouroboros.owner_wait_store import CONFIRMED_QUESTION_RETURN, announce_wait_ended

    for task in rows or ():
        if not isinstance(task, dict):
            continue
        recovery = task.get("_working_recovery")
        carried = recovery.get(CONFIRMED_QUESTION_RETURN) if isinstance(recovery, dict) else None
        if not isinstance(carried, dict):
            continue
        receipt = carried.get("receipt")
        if not (isinstance(receipt, dict) and receipt.get("resume_grant_id") and carried.get("ended_at")):
            continue  # an unshaped carry cannot prove a grant: it owes no announcement
        try:
            announce_wait_ended(
                task.get("budget_drive_root") or _queue().DRIVE_ROOT,
                str(task.get("id") or ""),
                str(carried.get("quiz_id") or ""),
                carried.get("chat_id") or 0,
                ended_at=str(carried.get("ended_at") or ""),
                receipt=receipt,
                quiz_ids=tuple(carried.get("quiz_ids") or ()),
                direct=True,
            )
        except Exception:
            log.warning("A confirmed question return of %s was not re-armed at restore",
                        task.get("id"), exc_info=True)


def _changed_since_copy(key: str, raw: bytes) -> str:
    try:
        return "" if pathlib.Path(key).read_bytes() == raw else "it changed"
    except OSError as exc:
        return type(exc).__name__


def _look(key: str, kept: list, stop_requested: Callable[[], bool]) -> tuple:
    """One look at the saved queue that changes nothing but a damaged file's kept copy: ``(snapshot, code, detail,
    normalized)``. A decided snapshot comes with ``read``, or with ``set_aside`` once a damaged file's exact bytes are
    kept beside it (its rows are gone); an undecided one is None with why: ``unreadable`` (a retry may read it),
    ``unpreserved`` (its copy failed), ``damaged`` (an Emergency Stop unreceived or unread keeps it as it is) or
    ``newer`` (also a later version's readable document this one fails to convert). A transient failure of the saved
    records an older format converts against is ``unreadable`` too, and so is a damaged file that changed once its
    copy was kept."""
    from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY
    from ouroboros.installation_stop import door_input
    from ouroboros.queue_observation import read_saved_queue, set_aside_damaged
    from ouroboros.store import StoreError

    root = _queue().DRIVE_ROOT
    found = read_saved_queue(root, schema_version=QUEUE_SNAPSHOT_SCHEMA_VERSION)
    if stop_requested():
        return None, "stopped", "", False
    if found.status == "damaged":
        if door_input(root) != {}:
            return None, "damaged", found.detail, False
        try:
            if kept and kept[0] == found.raw:
                name = kept[1]
                if (pathlib.Path(key).parent / name).read_bytes() != found.raw:
                    raise OSError("the kept copy no longer matches")
            else:
                name = set_aside_damaged(root, found.raw)
                kept[:] = [found.raw, name]  # warning or input contention must not make another copy of these bytes
                log.warning("Damaged queue snapshot kept as %s: %s", name, found.detail)
        except OSError as exc:
            return None, "unpreserved", f"{found.detail}; its copy failed: {type(exc).__name__}: {exc}", False
        if changed := _changed_since_copy(key, found.raw):
            return None, "unreadable", f"{found.detail}; {changed} once state/{name} was kept", False
        return {"_snapshot_invalid": True}, "set_aside", f"state/{name}; {found.detail}", False
    if found.status not in {"ok", "missing"}:
        return None, found.status, found.detail, False
    try:
        return found.document, "read", "", normalize_for_restore(found.document, root)
    except (OSError, StoreError) as exc:
        return None, "unreadable", f"saved task records: {type(exc).__name__}: {exc}", False
    except Exception as exc:  # a later version's document this one cannot convert waits for an Update
        if not (type(stamp := found.document.get(SCHEMA_VERSION_KEY)) is int and stamp > QUEUE_SNAPSHOT_SCHEMA_VERSION):
            raise
        return None, "newer", (f"state/queue_snapshot.json: {SCHEMA_VERSION_KEY} {stamp}, this version reads "
                               f"{QUEUE_SNAPSHOT_SCHEMA_VERSION}; {type(exc).__name__}"), False


def _restore_pending(key: str, max_age_sec: int, terminalized: Optional[list], *,
                     waiting: Optional[Callable[[str, str], bool]] = None,
                     stop_requested: Callable[[], bool] = lambda: False) -> Optional[int]:
    from ouroboros.delegate_recovery import boot_door
    from ouroboros.installation_stop import door_input, hold_input
    from ouroboros.queue_observation import queue_stamp
    from supervisor.queue_publication import restore_park_activity
    from supervisor.queue_return import before_restore, settle_return_holds, unselected

    try:
        root, kept = _queue().DRIVE_ROOT, []
        first_look = True
        while not stop_requested():  # a decided snapshot is applied once, never replaced by a retry of application
            if first_look:
                before_restore(root)
                first_look = False
            snap, code, detail, normalized = _look(key, kept, stop_requested)
            if code == "stopped" or stop_requested():
                snap = None
                break
            if snap is not None:  # its door, restart record and Panic input: one look, before what it decides (#5015)
                try:
                    door = boot_door(root, seen=(seen := []), receipt=(receipt := {}))
                except OSError as exc:  # an unread restriction is unknown: the restore waits, never restores without it
                    snap, code, detail = None, "restart_record", f"restart record: {type(exc).__name__}: {exc}"
                if stop_requested():
                    snap = None
                    break
            if snap is None:
                pass  # undecided: recorded below; the wait decides whether to look again
            elif code == "read":
                if waiting is not None and not waiting(code, detail):
                    snap = None
                break
            elif door == "panic":  # a Panic fact that arrived while the copy was kept
                code = "damaged"
            elif waiting is None or not waiting(code, detail):
                code = "unreported"  # the copy is kept; no replacement until Main has the warning
            elif changed := _changed_since_copy(key, kept[0]):
                code, detail = "unreadable", f"{detail}; {changed} before replacement"
            elif door_input(root) != {}:  # the strict append may have waited; a later input is not our receipt
                code = "damaged"
            else:
                break
            _RESTORE_FAILED[key] = code
            if waiting is None:
                log.warning("Queue snapshot kept undecided at restore (%s): %s", code, detail)
                return 0
            if not waiting(code, detail):
                return None
        else:
            snap = None
        if snap is None or stop_requested():  # the observer or the copy recheck may have blocked
            _RESTORE_FAILED[key] = "stopped"
            return None
        from ouroboros.delegate_recovery import owner_restart_held

        transaction = receipt["returns"]  # spent after the handover lands, also when a Panic door returned none of it
        if snap.get("queue_return"):
            receipt["returns"] = unselected(transaction, snap)
        _queue().PRIOR_DIRECT_ROOTS[RESTORE_RETURN_BASIS] = receipt["returns"] if door != "panic" else {}
        _RESTORE_FAILED.pop(key, None)

        activity_restored = restore_park_activity(snap.get("park_activity"))
        unread = bool(snap.get("_snapshot_invalid") or snap.get("_snapshot_missing"))
        ts = str(queue_stamp(snap, boot=True).get("ts") or "")
        ts_unix = _queue().parse_iso_to_ts(ts)
        # An exact pause or acknowledged wait survives even an absent or invalid stamp (#1196).
        if ts_unix is None and not unread and not snap.get("queue_return"):
            _queue().append_jsonl(
                _queue().DRIVE_ROOT / "logs" / "supervisor.jsonl",
                {"ts": utc_now_iso(), "type": "queue_restore_snapshot_timestamp_invalid",
                 "snapshot_ts": ts[:64], "action": "treated_as_stale"},
            )
        stale = ts_unix is None or (time.time() - ts_unix) > max_age_sec
        raw_fences = snap.get("acceptance_fences", [])
        raw_budget_fences = snap.get("budget_root_fences", [])
        snapshot_pending = [_saved_pending_task(row) for row in snap.get("pending", [])]
        running_rows = snap.get("running", [])  # the strict snapshot reader has checked both lanes
        # Settle even stale RUNNING and queue.init's direct roots together; park exact pauses by id (#1196).
        direct_roots = dict(_queue().PRIOR_DIRECT_ROOTS)
        held = seen[0] if seen else None  # the input this restore holds work by; a damaged one goes on under none
        try:
            envelopes = _saved_envelope_rows(snapshot_pending, running_rows)
        except Exception:
            _queue().PRIOR_DIRECT_ROOTS["retry_pausing_envelopes"] = {
                "door": door or "app_stop", "fences": (set(), False, False), "receipt": receipt}
            log.warning("Boot will retry the saved pause envelopes before replacing the snapshot", exc_info=True)
            envelopes = []
        running_rows = running_rows + envelopes
        direct_caught = _absent_direct_ids(direct_roots.get("task_ids") or [], snapshot_pending, running_rows)
        if unread and not direct_caught and not envelopes:  # caught direct roots survive a missing snapshot
            # Decided: a confirmed absence, or a damaged file whose bytes are kept (it is this process's to replace).
            _RESTORED.add(key)
            _hand_over(direct_roots, code == "set_aside")
            hold_input(_queue().DRIVE_ROOT, held)
            owner_restart_held(root, receipt["restriction"])
            return 0
        snapshot_pending, unseen_pauses, consumed_rows, prior_roots = _retain_snapshot_pending(  # #1183 handoffs
            snapshot_pending, running_rows, stale=stale, certified=ts_unix is not None, direct_caught=direct_caught,
            handoffs=(handoffs := {}), door=door, undecided=(undecided := set()), receipt=receipt, waiting=waiting)
        _rearm_confirmed_question_returns(snapshot_pending)  # #7087: the confirmed return the failed hold write never landed
        if snap.get("queue_return") or door:
            settle_return_holds(root, snap, snapshot_pending, door)
        from ouroboros.project_lease import spell_folders
        spell_folders(snapshot_pending)  # off Q, before queueing: each row's folders as its volume spells them (#5153)
        fenced_running = _fence_snapshot_running_rows(
            running_rows
            + [{"id": task_id} for task_id in direct_caught if task_id not in undecided]
            # A stale row whose grant was consumed names work that ran on: the
            # ordinary fence, never a re-armed pause (revoke_exact_budget_resume).
            + [{"id": task_id} for task_id in consumed_rows],
            restored_ids={str(task.get("id") or "") for task in snapshot_pending},
        )
        if terminalized is not None:
            terminalized.extend(fenced_running)
        snapshot_pending, pending_by_id, restored = restore_terminalization_retry_rows(
            snapshot_pending, pending=_queue().PENDING, running=_queue().RUNNING,
            queue_seq_counter_ref=_queue().QUEUE_SEQ_COUNTER_REF, sort_pending=_queue().sort_pending,
        )
        raw_fences = _release_successor_fences(raw_fences, raw_budget_fences, snapshot_pending, handoffs)
        with _queue()._queue_lock:  # a latch a control set since queue init is newer than the saved map (#5136)
            live = dict(_queue().BUDGET_ROOT_FENCES)
            fences = restore_queue_fences(raw_fences, raw_budget_fences)
            _queue().BUDGET_ROOT_FENCES.update(live)
        if retry := _queue().PRIOR_DIRECT_ROOTS.get("retry_pausing_envelopes"):
            retry["fences"] = fences
        restored, changed = _restore_retained(snapshot_pending, pending_by_id, fenced_running, fences,
            unseen_pauses, prior_roots, restored, direct_roots.get("incomplete", False),
            selected_running=handoffs.keys() & set(receipt["returns"].get("return_ids") or ()),
            wait_looks=receipt.get("verified_wait_looks"))
        from supervisor.worker_promotion import keep_dropped_starts
        keep_dropped_starts(_queue(), prior_roots)
        if not any(fences[1:]) and (snapshot_pending or restored or not stale):
            if retry:  # its late pass sweeps these very latches, once their trees are dead in the live queue
                retry["orphans"] = dict(_queue().BUDGET_ROOT_FENCES)
            else:
                sweep_orphaned_budget_fences(_queue().PENDING, _queue().BUDGET_ROOT_FENCES, _queue().DRIVE_ROOT)
        _RESTORED.add(key)  # read, kept aside or confirmed absent: decided, a revival owes no second restore
        if _hand_over(direct_roots, changed or normalized or activity_restored or code == "set_aside",
                      transaction=transaction, undecided=undecided):
            # A stop begun meanwhile may have named its list before these rows landed: its door carries this receipt,
            # unspent, which still names them (#5136).
            if not stop_requested() and not spend_queue_return(root, transaction, waiting):
                return None  # the queue is durable; a failed receipt write is not a second restore
        elif waiting is not None and restored and not retry and any(
                transaction.get(key) for key in ("task_ids", "return_ids", "queue_ids")):
            # Do not let named work run against an old queue that still owns its unspent return.
            raise OSError("The restored queue was not saved; its restart return remains unspent")
        hold_input(_queue().DRIVE_ROOT, held)
        owner_restart_held(root, receipt["restriction"])
        return restored
    except Exception as exc:
        _RESTORE_FAILED[key] = "apply"  # kept by every publication; a boot that waits fails its start (#5136)
        if stop_requested():
            return None
        log.warning("Failed to restore pending queue from snapshot", exc_info=True)
        if waiting is not None:
            raise RuntimeError(unread_work_words(exc) or
                               f"The saved task queue could not be restored ({type(exc).__name__}). {_RESTORE_REPAIR}") from exc
        return 0


def _restore_retained(snapshot_pending, pending_by_id, fenced_running, fences, unseen, prior,
                      restored=0, direct_incomplete=False, *, late=False, wait_looks=None, selected_running=()):
    """Admit retained work against the boot fences and current result and cancel custody, whenever its envelope arrives."""
    from ouroboros.budget_pause import RESTORE_REFUSAL_RECORD_UNREADABLE
    from ouroboros.cancel_retry_lineage import discharged_retry_latch
    from ouroboros.delegate_restart_records import receiver_revoked
    from supervisor.ended_work_helpers import restore_custody_owns
    from supervisor.restart_returns import (await_updates, hold_revoked_return, read_selected_return_result,
                                            return_read_gap, returned_ids)
    from ouroboros.work_stop import continuation_refusal
    from supervisor.events_budget import HOLD_RESTORE_REFUSED_PREFIX, HOLD_ROOT_ACCEPTANCE_FENCED, hold_restored_budget_pause
    from supervisor.program_turn import recover_note_binding
    from supervisor.restart_retention import conserve_unreadable_pending
    from ouroboros.task_results import (
        _TRULY_TERMINAL_STATUSES, STATUS_CANCEL_REQUESTED, STATUS_CANCELLED,
        load_task_result, task_result_ended, write_task_result,
    )

    await_updates(snapshot_pending)
    fenced_roots, malformed_fences, malformed_budget = fences
    if not malformed_budget:
        _raise_parked_root_fences(snapshot_pending, unseen, prior)
    if malformed_budget or malformed_fences:
        restored += _refuse_restore_invalid_fences(snapshot_pending, budget=malformed_budget)
        _record_queue_restore(restored=restored, terminalized_running=fenced_running,
                              direct_roots_incomplete=direct_incomplete)
        return restored, bool(restored)
    skipped_terminal, invalid_depth_restore = 0, []
    cancel_authority_holds: list[str] = []
    skipped_fenced, blocked_restore, orphan_children, lineage_unknown = [], [], [], set()
    acceptance_held: list[str] = []
    interrupted = _interrupted_ancestors(fenced_running, snapshot_pending, unknown=lineage_unknown)
    returned = returned_ids(saved_return_basis(_queue().DRIVE_ROOT))
    def retain_retry(task):
        restore_terminalization_retry(task, pending=_queue().PENDING, running=_queue().RUNNING,
                                     queue_seq_counter_ref=_queue().QUEUE_SEQ_COUNTER_REF, sort_pending=_queue().sort_pending)

    for task in snapshot_pending:
        task_id = str(task.get("id") or "")
        if not task_id or task.get("chat_id") in (None, ""):
            continue
        fenced = _descends_from(task, fenced_roots, pending_by_id)
        if fenced and _exact_pause_row(task):
            # #1196: an acceptance fence over the root cancels NOTHING that was
            # paused mid-run: retained under a typed hold, the ordinary revival
            # checks below still apply, and the row is appended directly.
            task = hold_restored_budget_pause(
                dict(task), _queue().DRIVE_ROOT, reason=HOLD_ROOT_ACCEPTANCE_FENCED,
                detail="the root entered acceptance review; the saved pause is retained, not cancelled")
            acceptance_held.append(task_id)
        elif fenced and task_result_ended(load_task_result(_queue().DRIVE_ROOT, task_id)):
            skipped_terminal += 1  # its own ending stands: no refusal is written over it
            continue
        elif fenced:
            skipped_fenced.append(task_id)
            try:
                stored = write_task_result(
                    _queue().DRIVE_ROOT, task_id, STATUS_CANCELLED, **cancelled_after_look(
                        _queue(), task, task_id,
                        result="Task was not restored after restart because its root had entered acceptance review."),
                )
                if not isinstance(stored, dict) or stored.get("status") != STATUS_CANCELLED:
                    raise RuntimeError("Acceptance cancellation was not confirmed")
            except Exception:
                log.warning("Failed to terminalize fenced snapshot task %s", task_id, exc_info=True)
                if task.get("project_id") or task.get("_project_admission_restore_hold"):
                    task["_terminalization_retry"] = {
                        "status": STATUS_CANCELLED, "trigger": "acceptance_fence",
                        "reason": "The root entered acceptance review; cancellation is pending.",
                        "reconcile_delegate_custody": False,
                    }
                    with _queue()._queue_lock:
                        _append_held_pending_row(task)
                    restored += 1
            continue
        # AR2-10 (§8-A1): restore and the intent check share the queue lock.
        with _queue()._queue_lock:
            if late and (task["id"] in _queue().RUNNING or any(row["id"] == task["id"] for row in _queue().PENDING)):
                continue  # a park or grant that arrived during the read already has custody
            cancel_authority_unreadable = False
            selected = task_id in selected_running and (
                task.get("_working_recovery") or task.get(SEED_RETURN) or {}).get("cause") == "restart"
            try:
                existing = (read_selected_return_result(load_task_result, _queue().DRIVE_ROOT, task_id) if selected
                            else load_task_result(_queue().DRIVE_ROOT, task_id, strict=True))
                existing_status = str(existing.get("status") or "") if existing else ""
            except Exception as exc:
                if selected and return_read_gap(exc):
                    raise  # the same queue and unspent receipt must survive a second inconclusive read
                if _exact_pause_row(task) or task.get("_owner_wait_resume"):
                    # Keep the original locator and any earlier hold. Resume re-reads authority.
                    if not continuation_refusal(task):
                        task = hold_restored_budget_pause(
                            dict(task), _queue().DRIVE_ROOT,
                            reason=HOLD_RESTORE_REFUSED_PREFIX + RESTORE_REFUSAL_RECORD_UNREADABLE,
                            wait_look=(wait_looks or {}).get(id(task)))
                    acceptance_held.append(task_id)
                    log.warning("Snapshot restore retained paused row %s under a hold: its "
                                "result authority is unreadable", task.get("id"), exc_info=True)
                if conserve_unreadable_pending(task, orphaned=bool(str(task.get("parent_task_id") or "")) and _descends_from(
                        task, interrupted | lineage_unknown, pending_by_id)):
                    # A pause, Project custody, unissued Continue or owed digest with intact lineage outlives the gap.
                    restore_prepared_stop(task, prior.get(task_id), None, _queue().BUDGET_ROOT_FENCES, read_error=exc)
                    _append_held_pending_row(task)
                    restored += 1
                    continue
                # Otherwise fail once writable rather than replay an unknown exact-id lifecycle.
                task["_terminalization_retry"] = {
                    "reason": "Pending task result authority is unreadable; dispatch is blocked.",
                    "status": "failed",
                    "trigger": "pending_result_authority",
                    "reconcile_delegate_custody": False,
                }
                retain_retry(task)
                skipped_terminal += 1
                log.debug("Snapshot restore result-authority check failed for %s", task.get("id"), exc_info=True)
                continue
            restore_prepared_stop(task, prior.get(task_id), existing, _queue().BUDGET_ROOT_FENCES)
            if task.get("suggested_name") and (existing or {}).get("suggested_name"):  # #2107: a lost frame left
                task["suggested_name"] = existing["suggested_name"]  # the saved copy older than its result's name
            if task.get("admission_author") and _exact_pause_row(task) and existing:
                recover_note_binding(task, existing, task.get("_attempt", 1))
            if (not _exact_pause_row(task) and not task.get("_owner_wait_resume")
                    and not task.get("_project_admission_restore_hold")
                    and restored_handoff_unproven(task, existing, ancestor_unknown=_descends_from(task, lineage_unknown, pending_by_id))):
                task["_project_admission_restore_hold"] = {
                    "reason": "project_routing_fence_lookup_failed",
                    "detail": "Original no-dispatch or parent evidence is unavailable; automatic recovery is not authorized.",
                }
            if not isinstance(task.get("_terminalization_retry"), dict):
                if (existing_status in _TRULY_TERMINAL_STATUSES or existing_status == STATUS_CANCEL_REQUESTED
                        or discharged_retry_latch(existing or {})):
                    skipped_terminal += 1
                    continue
                try:
                    stopping = restore_custody_owns(_queue().DRIVE_ROOT, task_id)
                except Exception:
                    # Assignment resolves this durable hold once it can read both authorities.
                    task = dict(task)
                    task["_cancel_intent_authority_hold"] = {
                        "reason": "Cancel-intent authority is unreadable; dispatch is blocked.",
                        "held_at": utc_now_iso(),
                    }
                    cancel_authority_unreadable = True
                    log.debug("Snapshot restore cancel-intent authority check failed for %s", task_id, exc_info=True)
                else:
                    if stopping:
                        if _append_held_pending_row(task, stopping=True):
                            restored += 1
                        else:
                            skipped_terminal += 1
                        continue
            if not cancel_authority_unreadable and str(task.get("parent_task_id") or "") and not _exact_pause_row(task) and _descends_from(
                task, interrupted, pending_by_id
            ):
                # #1104: as on planned shutdown, boot settles unowned children of interrupted parents
                # with ledger cost and task_done. Roots and exact mid-run pauses (#1196) are exempt.
                task = dict(task)
                task["_terminalization_retry"] = {
                    "reason": "Parent task was interrupted before this child started.",
                    "status": STATUS_CANCELLED,
                    "trigger": "pending_parent_interrupted",
                    "reconcile_delegate_custody": True,
                }
                retain_retry(task)
                orphan_children.append(task_id)
                skipped_terminal += 1
                continue
            if task_id in returned and receiver_revoked():
                hold_revoked_return(task, _queue().DRIVE_ROOT)
            if not cancel_authority_unreadable and (fenced or task.get("_project_admission_restore_hold")):
                # Proven revivable and unowned above. Both existing holds
                # retain custody; assignment revalidates Project evidence.
                _append_held_pending_row(task)
                restored += 1
                continue
            _guard_split_return(task)
            admitted = _queue().enqueue_task(task, restoring_snapshot=True)
            if isinstance(admitted, dict) and admitted.get("_admission_blocked"):
                _queue().restore_invalid_depth_admission(task, admitted, drive_root=_queue().DRIVE_ROOT, pending=_queue().PENDING, blocked=blocked_restore, terminalized=invalid_depth_restore, queue_seq_counter_ref=_queue().QUEUE_SEQ_COUNTER_REF)
                try:
                    _queue().sort_pending()
                except (TypeError, ValueError, OverflowError):
                    log.warning("Deferred snapshot sort failed; custody retained", exc_info=True)
                continue
            if cancel_authority_unreadable:
                cancel_authority_holds.append(task_id)
        restored += 1
    if skipped_fenced or acceptance_held:
        _queue().append_jsonl(
            _queue().DRIVE_ROOT / "logs" / "supervisor.jsonl",
            {
                "ts": utc_now_iso(),
                "type": "queue_restore_skipped_acceptance_fence",
                "task_ids": skipped_fenced,
                "held_budget_paused_task_ids": acceptance_held,
                "root_task_ids": sorted(fenced_roots),
            },
        )
    _record_queue_restore(
        restored=restored, skipped_terminal=skipped_terminal,
        cancel_authority_holds=cancel_authority_holds,
        blocked_admission=blocked_restore, invalid_task_depth=invalid_depth_restore,
        terminalized_running=fenced_running, pending_parent_interrupted=orphan_children,
        direct_roots_incomplete=direct_incomplete,
    )
    return restored, bool(restored or skipped_terminal or invalid_depth_restore or blocked_restore)
