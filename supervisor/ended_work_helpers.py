"""A paused or stranded sleeping helper closes with the work it helped (#3047, #4537; the owner's choices of 10 Nov and
8 Dec 2026).

When a root has truly ended, a child still parked for an explicit Resume has nobody left to resume it, yet its
Resume button would hold the work's card, room and Project at the owner's turn; a child asleep in its own cold sleep
that named nothing, set no clock and owns no run has nothing left that could wake it, and would keep its row, saved
state and workspace for good (``_stranded_sleeper``). ``close_abandoned_helpers`` finds exactly those rows and asks
for their closure through the one existing door: a durable cancel intent (``source="work_finished"``) that custody
settles. It runs inside the off-loop single-flight cancel-intent duty and keeps no state between passes.

Retained on any doubt, and for these on purpose: a live or unreadable root, a live retry of it, late work of the
root still open, a live member of its tree or one asleep that something can still wake (a clock, a named task, run,
service or reviewer, readiness, its own open run: the whole work stays live), a delegated run or unknown start in the
work that is no abandoned helper's own (the root's, a finished or kept member's), an owner's closed Pause or hold,
Panic, a dispatch of unknown outcome, or an accepted Resume, grant or selection, including the consumed Resume or
selection an application stop's hold interrupted. A warm sleeper is a running row and keeps its work live like any
(a disclosed residual: no live case of a warm helper stranded).
A technical restart or shutdown is not an ending: its helpers wait for the owner until that root's own Continue is
admitted. Continue cannot steer a predecessor's helpers, so nothing waits for any successor, whatever its state.

Only that watchdog-fed custody consumes the intent. The assignment pass leaves it, since rechecks and capture cannot run
under the queue lock. A live worker a Resume dispatched first withdraws it and keeps running; a row in no map goes to
the ordinary miss lane, so nothing is stranded. Every withdrawal reads the CURRENT intent under its lock: a Stop or
cascade that joined it made it an ordinary cancel, owed to a dispatched row as well. A restart is no custody either:
restore revives the parked row and fences a dispatched one like any other (``restore_custody_owns``).
``prepare_closure`` readies the settlement of the captured queue row for ``_finish_captured_pending``, which writes it.
The row never saw a kill, so the saved output and workspace patch are taken here, before the cancelled
write; a failure gives the row and the intent back to the watchdog. An ordinary Stop of a row that may have run owes the
same (``prepare_stop``) and lands even when the look at its folder failed. The pause a closure ended stays on the result
(``pause_at_close``). Discovery's verdict is rechecked after that work, and the records it rests on inside the cancelled
write's own transaction, so a Pause, grant, retry or a sleeper's recorded readiness landing first withdraws the closure. The helper's delegated runs are
stopped only after that write committed (``stop_closed_runs``) and before the intent settles: a restart in between
replays the open intent through the settled lane, which reconciles them behind the same durable verdict.

A running helper is never closed here. One whose model answer was lost asks ``answer_has_no_taker`` itself, before each
new paid request.
"""

from __future__ import annotations

import copy
import logging
import pathlib
import time
from typing import Any, Dict, List, Optional, Union

from ouroboros.cancel_intents import SCOPE_CASCADE

log = logging.getLogger(__name__)

WORK_FINISHED = "work_finished"
# The ``cancel_origin`` reason; its fixed label beside the phrase (``cancel_publication.CANCEL_SOURCE_LABELS``).
CLOSED_REASON = "the work it helped has ended"
_RESTART_REASON_CODES = frozenset({"orphaned_running_after_worker_restart", "interrupted_retry_lost"})
_LINEAGE_FIELDS = ("delegation_role", "parent_task_id", "root_task_id", "role", "chat_id")
_PAUSE_FIELDS = ("_budget_pause", "_budget_pause_hold", "_working_recovery", "_budget_pause_resume")
# A refusal offers Resume, but these say the row's dispatch or publication is unknown, or that the owner holds it.
_KEPT_REFUSALS = frozenset({"dispatch_outcome_unknown", "continuation_publication_unconfirmed", "_owner_hold"})
PRIOR_OWNER_UNCONFIRMED = "ownership_unconfirmed"  # only boot or Update may advance the in-memory gate to True


def closes_only_parked_row(intent: Optional[Dict[str, Any]]) -> bool:
    """Whether this intent is a closure: only custody's settlement of the still-queued row may consume it. A Stop
    (``followup_stop``) or a cascade that joined it made it an ordinary cancel, owed to a dispatched row as well."""
    intent = intent or {}
    return (str(intent.get("source") or "") == WORK_FINISHED and not intent.get("followup_stop")
            and str(intent.get("scope") or "") != SCOPE_CASCADE)


def withdraw_closure(root: Any, task_id: str, claim: Optional[Dict[str, Any]], detail: str) -> Optional[Dict[str, Any]]:
    """Withdraw a closure against the CURRENT intent row (``cancel_intents.withdraw_intent``): ``None`` once it is
    withdrawn or already gone; else the row a Stop or cascade joined, an ordinary cancel now. A row that is no longer
    ``claim`` (taken over) raises, and the caller gives its custody back."""
    from ouroboros.cancel_intents import withdraw_intent

    claim = claim or {}
    return withdraw_intent(root, task_id, withdrawable=closes_only_parked_row, detail=detail,
                           expected_generation=claim.get("generation"), request_id=str(claim.get("request_id") or ""))


def yield_to_dispatch(q: Any, task_id: str, intent: Dict[str, Any], worker: Any,
                      was_reaping: bool) -> Union[str, Dict[str, Any]]:
    """Custody holds the live worker a Resume dispatched before the closure: the closure is withdrawn and the worker
    keeps running. A Stop or cascade that joined it comes back as the current intent, for custody to carry out."""
    from supervisor.cancel_publication import CANCEL_FAILED, CANCEL_NOT_FOUND
    from supervisor.task_lifecycle import _release_intent_claim, _restore_custody

    try:
        current = withdraw_closure(q.DRIVE_ROOT, task_id, intent, "no longer parked")
    except Exception:
        log.warning("The closure of dispatched %s was not withdrawn; the watchdog retries", task_id, exc_info=True)
        _restore_custody(task_id, worker=worker, worker_reaping=was_reaping)
        _release_intent_claim(q, task_id, error="closure withdrawal unresolved", intent=intent)
        return CANCEL_FAILED
    if current is None:
        _restore_custody(task_id, worker=worker, worker_reaping=was_reaping)
        return CANCEL_NOT_FOUND
    return current


def restore_custody_owns(drive_root: Any, task_id: str, *, running: bool = False) -> bool:
    """Restore's "cancellation custody owns this row": every active intent but a closure, which owns only the settlement
    of a still-parked row. A saved parked row returns (the next pass rechecks and closes it); a running one, dispatched
    by a Resume, has its closure withdrawn and is fenced like any other. An unreadable authority raises."""
    from ouroboros.cancel_intents import active_intent, has_active_intent

    if not has_active_intent(drive_root, task_id, strict=True):  # the ordinary restore read, unchanged
        return False
    intent = active_intent(drive_root, task_id, strict=True) or {}  # only a row with an intent reads it whole
    if not closes_only_parked_row(intent):
        return True
    return running and withdraw_closure(drive_root, task_id, intent, "dispatched before a restart") is not None


def _queue():
    from supervisor import queue

    return queue


def stored_helper_lineage(result: Dict[str, Any]) -> Dict[str, Any]:
    """The lineage a closed helper's ``task_done`` reads from its own result: its queue row is already gone."""
    return {key: result[key] for key in _LINEAGE_FIELDS if result.get(key) not in (None, "")}


def _is_child(row: Dict[str, Any]) -> bool:
    from ouroboros.task_results import resolve_task_lineage

    lineage = resolve_task_lineage(str(row.get("id") or ""), metadata=row.get("metadata"), **{key: row.get(key) for key in (
        "root_task_id", "parent_task_id", "delegation_role", "original_task_id", "timeout_retry_from")})
    return bool(lineage["parent_task_id"]) and not lineage["is_root_task"]


def _parked_for_resume(row: Dict[str, Any], fences: Dict[str, Any]) -> bool:
    """A queued row whose only way on is an explicit Resume nobody has accepted; every unknown fact answers False."""
    from ouroboros.budget_pause import STATE_RESUME_GRANTED, budget_pause_row
    from ouroboros.parked_deadline import accepted_handoff
    from ouroboros.work_stop import queue_control

    q, task_id = _queue(), str(row.get("id") or "")
    if accepted_handoff(row):  # the one spent-versus-live grant reading, shared with the deadline's Close
        return False
    try:
        control = queue_control(q.DRIVE_ROOT, row, fences)
        view = control["view"]
        pause = budget_pause_row(pathlib.Path(row.get("budget_drive_root") or q.DRIVE_ROOT), task_id)
    except Exception:
        log.debug("The control over %s was not read; it stays", task_id, exc_info=True)
        return False
    return (control["phase"] == "budget_paused" and not control["owner_resumed"] and view.get("release") == "resume"
            and bool(view.get("resumable")) and not view.get("waiting")
            and str((view.get("refusal") or {}).get("reason") or "") not in _KEPT_REFUSALS
            and pause.get("state") != STATE_RESUME_GRANTED and not _resumed_when_stopped(row, pause))


def _resumed_when_stopped(row: Dict[str, Any], pause: Dict[str, Any]) -> bool:
    """An application stop interrupted explicitly resumed work, also after later recovery of that same task: the
    selection it replaced, kept in its recovery custody (``work_stop.interrupted_selection``), or the latest durable
    pause's consumed grant, which stop/recovery keeps while replacing the in-flight handoff. That accepted work is not
    abandoned on the second stop either; a new pause or stop supersedes both and ends this case."""
    from ouroboros.budget_pause import STATE_RESUMED
    from ouroboros.work_stop import hold_fact, interrupted_selection, record_policy

    source = row.get("_working_recovery") if isinstance(row.get("_working_recovery"), dict) else {}
    grant = pause.get("grant") if isinstance(pause.get("grant"), dict) else {}
    hold = hold_fact(row)
    if not (hold and record_policy(hold)["cause"] == "app_stop" and source.get("source_task_id") == row.get("id")):
        return False
    return bool(interrupted_selection(row) or (
        0 < int(pause.get("task_attempt") or 0) <= int(source.get("from_attempt") or 0)
        and pause.get("state") == STATE_RESUMED and grant.get("authority") == "explicit_resume"
        and grant.get("consumed_at") and not grant.get("revoked_at")))


# What can still end a sleep besides mail, owner words and its own questions: a sleep naming any of these is not stranded.
_SLEEP_SOURCES = ("tasks", "senders", "runs", "services", "reviewers", "reviewer_slots", "wake_at")


def _own_sleep(row: Dict[str, Any]) -> bool:
    """A queued child parked in its own model sleep that may name nothing able to end it: a candidate, read in full
    once its work has otherwise ended. Its queue row's copy of the selection (``budget_pause.exact_pause_marker``)
    only ever keeps a work live: one naming a task, run, service, reviewer or a clock never strands, so it is no
    candidate and keeps its work live with no read; a missing copy proves nothing, and the pause row decides."""
    pause = row.get("_budget_pause")
    if not (isinstance(pause, dict) and pause.get("reason") == "sleep" and _is_child(row)):
        return False
    sleep = pause.get("sleep")
    return not (isinstance(sleep, dict) and any(sleep.get(key) for key in _SLEEP_SOURCES))


def _stranded_sleeper(row: Dict[str, Any], fences: Dict[str, Any], work: List[tuple]) -> bool:
    """A queued child asleep in its own cold sleep that nothing left can wake: its saved selection (the pause row's)
    names no task, run, service or reviewer and no wake time; no readiness is recorded and the wake pass's own read
    finds none (``sleep_wake._readiness``) over a whole mailbox (a torn or failed read proves no emptiness); it owns no
    open delegated run or start of unknown outcome (``work``); and only the sleep holds it (no hold, refusal, owner
    Pause or accepted grant). Every unknown answers False."""
    from ouroboros.budget_pause import STATE_PAUSED, budget_pause_row
    from ouroboros.parked_deadline import accepted_handoff
    from ouroboros.work_stop import queue_control
    from supervisor.sleep_wake import _readiness

    q, task_id = _queue(), str(row.get("id") or "")
    if not _own_sleep(row) or accepted_handoff(row) or task_id in {owner for _tree, owner in work}:
        return False
    try:
        control = queue_control(q.DRIVE_ROOT, row, fences)
        view = control["view"]
        pause = budget_pause_row(pathlib.Path(row.get("budget_drive_root") or q.DRIVE_ROOT), task_id)
        sleep = pause.get("sleep") if isinstance(pause.get("sleep"), dict) else None
        mailbox: Dict[str, bool] = {}
        return bool(control["phase"] == "budget_paused" and not control["owner_resumed"] and not view.get("refusal")
                    and view.get("pause_cause") == "sleep" and pause.get("reason") == "sleep" and sleep is not None
                    and pause.get("state") == STATE_PAUSED and not pause.get("sleep_ready")
                    and not any(sleep.get(key) for key in _SLEEP_SOURCES)
                    and not _readiness(q, row, pause, mailbox_read=mailbox) and mailbox.get("complete") is True)
    except Exception:
        log.debug("The sleep of %s was not read; it stays", task_id, exc_info=True)
        return False


def _closable(row: Dict[str, Any], fences: Dict[str, Any], work: List[tuple]) -> bool:
    """The one verdict on an ended work's queued child: parked for a Resume nobody accepted, or stranded asleep."""
    return _parked_for_resume(row, fences) or _stranded_sleeper(row, fences, work)


def _fence_open(row: Dict[str, Any]) -> bool:
    from ouroboros.owner_pause import FENCE_RELEASED

    fence = row.get("owner_pause") or {}
    return isinstance(fence, dict) and (not fence or fence.get("state") == FENCE_RELEASED)


def _only_interrupted(row: Dict[str, Any]) -> bool:
    """A technical stop of the process, which says nothing about whether the work is over."""
    from ouroboros.outcomes import recorded_cause
    from ouroboros.owner_continue import TECHNICAL_CANCEL_SOURCES

    origin = row.get("cancel_origin") if isinstance(row.get("cancel_origin"), dict) else {}
    if origin:
        return str(origin.get("source") or "") in TECHNICAL_CANCEL_SOURCES or str(origin.get("reason") or "") == "server_shutdown"
    return recorded_cause(row) in _RESTART_REASON_CODES


def _records_say_ended(work: Dict[str, Any], leaf_id: str, leaf: Dict[str, Any]) -> bool:
    """What the root's and its retry leaf's own records say: settled with no newer attempt, both open to closure, no
    upkeep left, and after a technical stop its own Continue admitted (a bound claim may still fail, leaving these
    helpers the way on). Discovery reads them; the cancelled write reads them again in its own transaction."""
    from ouroboros.post_task_checkpoint import post_task_synthesis_is_open
    from ouroboros.task_status import SETTLED_STATUSES

    checkpoint = leaf.get("root_phase_checkpoint") if isinstance(leaf.get("root_phase_checkpoint"), dict) else {}
    if (str(leaf.get("status") or "") not in SETTLED_STATUSES or str(leaf.get("superseded_by") or "").strip()
            or str(leaf.get("retry_task_id") or leaf_id).strip() != leaf_id
            or not _fence_open(work) or not _fence_open(leaf)
            or post_task_synthesis_is_open(str(checkpoint.get("post_task_synthesis") or ""))):
        return False
    claim = leaf.get("continued_by") if isinstance(leaf.get("continued_by"), dict) else {}
    return not _only_interrupted(leaf) or claim.get("state") == "admitted"


def _work_ended(q: Any, root: pathlib.Path, root_id: str, pending_ids: set, reads: Any) -> bool:
    """Whether the work under ``root_id`` is over: its records say so and nothing of its own lives or is queued."""
    from ouroboros.cancel_intents import _validated_single_cancel_target
    from ouroboros.review_operation import task_has_live_review_operation

    leaf = _validated_single_cancel_target(root, root_id)
    return (_records_say_ended(reads.load(root_id) or {}, leaf, reads.load(leaf) or {}) and not {root_id, leaf} & pending_ids
            and not any(q.task_has_live_ownership(tid, ownership=reads) for tid in {root_id, leaf})
            and not task_has_live_review_operation(root, leaf, result_loader=reads.load))


def _waits_for_answer(root: pathlib.Path, row: dict, helper_id: str) -> bool:
    """A sleep still names the helper while its restart or Resume is queued or being taken up. RUNNING keeps
    receipts after wake, including the old selection on an explicit Resume. Only a matching consumption clears it."""
    from ouroboros.budget_pause import STATE_RESUMED, budget_pause_row
    from ouroboros.model_sleep import named_tasks
    from ouroboros.owner_wait import governing_continuation
    from ouroboros.owner_wait_restart import same_native_wait
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import pause_marker

    task, wait = row["task"], row.get("owner_wait") or {}
    if wait.get("state") != "resumed" and helper_id in named_tasks(wait.get("sleep")):
        return True
    if pause := pause_marker(task):
        return helper_id in named_tasks(pause.get("sleep"))
    carrier = governing_continuation(task)
    if carrier == "owner_wait":
        saved = task["_owner_wait_resume"]
        if helper_id not in named_tasks(saved.get("sleep")):
            return False
        current = (load_task_result(root, row["id"], strict=True) or {}).get("owner_wait") or {}
        return not (current.get("state") == "resumed" and same_native_wait(saved, current))
    if carrier == "exact_pause":
        handoff = task["_budget_pause_resume"]
        if helper_id not in named_tasks((handoff.get("pause") or {}).get("sleep")):
            return False
        current = budget_pause_row(pathlib.Path(task.get("budget_drive_root") or root), row["id"])
        grant = current.get("grant") or {}
        return not (current.get("state") == STATE_RESUMED and grant.get("consumed_at")
                    and current.get("pause_id") == handoff["pause_id"] and grant.get("grant_id") == handoff["grant_id"])
    return False


def _live_reader(root: pathlib.Path, helper_id: str, own: Dict[str, Any], closed: set, snapshot: Dict[str, Any]) -> bool:
    """Whether a live work may still read this helper of the ``closed`` one: a member of that tree, a work anywhere that
    waits for the helper by name, in its slot or asleep, one started from the closed work, a root of its room, or a
    schedule's run or its Continue (``_admitted_to_read``). A member that only repeats a lost request of its own reads
    nothing meanwhile, so two such helpers never hold each other, but it holds the helpers below it: it goes on once its
    answer comes."""
    from ouroboros.peer_roster import durable_descendant_of
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.task_store import task_facts

    members = task_facts(root, where=f"root_task_id IN ({','.join('?' * len(closed))})", params=[*closed])
    live, repeating = {task_id for task_id, fact in members.items() if fact["status"] not in SETTLED_STATUSES}, {helper_id}
    for row in [*(snapshot.get("running") or ()), *(snapshot.get("pending") or ())]:
        task_id, task = str(row.get("id") or ""), row.get("task") or {}
        if not task_id or not task or helper_id in (row.get("awaits") or ()):
            return True
        if task_id in closed or task.get("root_task_id") in closed:
            live.add(task_id)
            request = row.get("model_request") or {}
            if (task_id not in closed and request.get("lost_answers") and request.get("state") == "connection_wait"
                    and not durable_descendant_of(root, helper_id, own, task_id)):
                repeating.add(task_id)
            continue
        origin = task.get("metadata") or {}
        if (_waits_for_answer(root, row, helper_id)
                or {helper_id, *closed} & {origin.get("origin_task_id"), origin.get("origin_root_task_id")}
                or not task.get("parent_task_id") and task.get("chat_id") == own.get("chat_id")
                or _admitted_to_read(root, task_id, origin, {helper_id, *closed})):
            return True
    return bool(live - repeating)


def _admitted_to_read(root: pathlib.Path, task_id: str, origin: Dict[str, Any], wanted: set) -> bool:
    """Whether the assignment frozen when a schedule started this live work names one of ``wanted``. Its row may since have
    been edited or deleted, and the work reads what it was admitted with: a run has it in its own receipt, a Continue
    carries it by value (none, when no schedule started its work). One that cannot be read may name any."""
    from ouroboros.schedule_continuation import admission_basis, valid_basis
    from ouroboros.task_results import load_task_result

    frozen = []
    if origin.get("schedule_occurrence"):
        frozen.append(admission_basis(load_task_result(root, task_id, strict=True) or {}, task_id))
    if (continued := origin.get("continuation")) and (basis := continued["owner_sources"].get("schedule")) is not None:
        frozen.append(basis)
    return any(not valid_basis(basis) or any(name in f"{basis['objective']} {basis.get('context')}" for name in wanted)
               for basis in frozen)


_BOOKINGS: tuple = (None, ())  # the last whole read: (table, helper, closed work, the file's identity) and its answer


def _bookings(root: pathlib.Path, helper_id: str, closed: set) -> tuple:
    """``(still on, the tasks it started)`` for every schedule row the ``closed`` work booked or whose text names it or
    the helper. A retry reads the table again only once its file has changed. A confirmed absence is an empty table; one
    unreadable, or replaced under the read, raises: this look decides nothing."""
    global _BOOKINGS
    from supervisor.followup_policy import origin_of
    from supervisor.queue_schedules import _scheduled_tasks_path, load_schedule_store
    from supervisor.schedule_notes import is_note
    from supervisor.schedule_time import table_identity

    path = _scheduled_tasks_path(root)
    asked = (path, helper_id, frozenset(closed), table_identity(path))
    kept = _BOOKINGS
    if kept[0] == asked:
        return kept[1]
    found = []
    for record in load_schedule_store(root)["tasks"]:
        if is_note(record):  # the scheduler shows its fixed text without starting a task
            continue
        words = " ".join(str((record.get("task") or {}).get(key) or "") for key in ("text", "context"))
        if closed & {*origin_of(record).values()} or any(name in words for name in {helper_id, *closed}):
            started = {record.get("last_task_id"), (record.get("occurrence") or {}).get("task_id")}
            found.append((bool(record.get("enabled", True)), tuple(str(task_id) for task_id in started if task_id)))
    if table_identity(path) != asked[3]:
        raise OSError(f"{path} changed while it was read")
    if asked[3] is not None:  # an absence is confirmed anew each time
        _BOOKINGS = (asked, tuple(found))
    return tuple(found)


def _ended_line(root: pathlib.Path, task_id: str) -> Optional[tuple[set, dict]]:
    """The closed trees and last result of a work, including a schedule's run. Follow only an admitted Continue
    proved on both ends. A gap, cycle or competing retry leaves the line open."""
    from ouroboros.cancel_intents import _validated_single_cancel_target
    from ouroboros.question_answers import admitted_successor
    from ouroboros.task_results import load_task_result

    seen: set = set()
    while task_id and task_id not in seen:
        leaf_id = _validated_single_cancel_target(root, task_id)
        leaf = load_task_result(root, leaf_id, strict=True) or {}
        work = leaf if leaf_id == task_id else load_task_result(root, task_id, strict=True) or {}
        if leaf_id in seen or not work or not _records_say_ended(work, leaf_id, leaf):
            return None
        if leaf_id != task_id and "continued_by" in work:
            return None
        seen.update((task_id, leaf_id))
        if "continued_by" not in leaf:
            return seen, leaf
        task_id = admitted_successor(root, leaf_id)
    return None


def _deferred_now(root: pathlib.Path, root_id: str, own: Dict[str, Any]) -> bool:
    """Whether a deferral of the decision on this helper still stands: one was recorded, and its parent's latest decision
    on the helper's present result is no final one. A result that changed since is undecided again."""
    from ouroboros.task_status import effective_task_result
    from ouroboros.task_tree_ledger import CHILD_RESULT_DISPOSITION_TYPE, child_result_disposition_row, tree_ledger_rows
    from ouroboros.tools.join_ledger import _child_disposition_lineage, _child_result_sha256

    if not any(isinstance(note := row.get("payload"), dict) and note.get("type") == CHILD_RESULT_DISPOSITION_TYPE
               and note.get("child_task_id") == own["task_id"] and note.get("disposition") == "deferred"
               for row in tree_ledger_rows(root_id, data_root=root, strict=True)):
        return False
    result = effective_task_result(root, own)
    decided = child_result_disposition_row(*_child_disposition_lineage(result), _child_result_sha256(result),
                                           data_root=root, strict=True)
    return decided.get("payload", {}).get("disposition") not in ("integrated", "irrelevant")


def answer_has_no_taker(ctx: Any) -> bool:
    """Whether the work of this configured API helper has ended and nobody is left to read its answer.

    Its model wait asks after a lost answer, before each NEW paid request (``loop_transport``): a request already out is
    not touched and no cancel is written. Only recorded facts say so; a doubt or a read that was not whole answers False,
    and the helper goes on. The last author, following admitted Continues, finished the work in the ordinary way
    and no live work may read the helper (``_live_reader``). No follow-up the work booked, or that names it or the
    helper, is still on or has a started task still going
    (``_bookings``), no deferral of the decision on the helper's result stands (``_deferred_now``), and since that end
    nobody wrote to the helper or resumed it."""
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.owner_continue import _mail_rows, continuation_offer
    from ouroboros.peer_roster import durable_descendant_of
    from ouroboros.review_operation import task_has_live_review_operation
    from ouroboros.subagent_bootstrap import is_configured_api_child
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import SETTLED_STATUSES, _load_queue_snapshot, queue_snapshot_observation
    from ouroboros.task_store import task_facts
    from ouroboros.terminal_time import terminal_time_fact
    from ouroboros.tools.control_task_results import _status_root

    if not is_configured_api_child(ctx):
        return False
    try:
        helper_id, root = str(ctx.task_id), _status_root(ctx)
        root_id = str(ctx.task_metadata.get("root_task_id") or "")
        # The ordinary live root costs one indexed status read.
        if (not root_id or task_facts(root, where="task_id = ?", params=[root_id])
                .get(root_id, {}).get("status") not in SETTLED_STATUSES):
            return False
        line = _ended_line(root, root_id)
        if not line:
            return False
        closed, leaf = line
        if continuation_offer(leaf, leaf["task_id"])["refusal"] != "author_finished":
            return False
        own = load_task_result(root, helper_id, strict=True) or {}
        # The table before the queue: a start publishes its run before its row can be edited, so one of the two shows it.
        booked = _bookings(root, helper_id, closed)
        ended, snapshot = parse_deadline_ts(terminal_time_fact(leaf)["occurred_at"]), _load_queue_snapshot(root)
        if (own.get("root_task_id") != root_id or ended is None or not queue_snapshot_observation(snapshot)["fresh"]
                or any(task_has_live_review_operation(root, end) for end in closed)
                or not durable_descendant_of(root, helper_id, own, root_id)
                or _live_reader(root, helper_id, own, closed, snapshot)):
            return False
        if (any(on or not all(_ended_line(root, task_id) for task_id in started)
                for on, started in booked) or _deferred_now(root, root_id, own)):
            return False
        letters, whole, _exists = _mail_rows(pathlib.Path(ctx.drive_root), helper_id)
        grant = (own.get("budget_pause") or {}).get("grant") or {}
        since = [letter.get("ts") for letter in letters]
        since += [grant.get("granted_at")] if grant.get("authority") == "explicit_resume" else []
        return whole and not any((at := parse_deadline_ts(stamp)) is None or at >= ended for stamp in since)
    except Exception:
        log.debug("Who still reads the answer of %s was not established; it goes on", ctx.task_id, exc_info=True)
        return False


def _external_work(root: pathlib.Path) -> List[tuple]:
    """``(tree, owner)`` of every delegated run that may still be running (open, no terminal word from its engine)
    and every start of unknown outcome, from the live custody sets alone, whatever the history. The open starts are read
    first, so one that binds its run between the two reads is in the second; an unreadable set raises."""
    from ouroboros.delegate_custody_current import pending
    from ouroboros.delegate_custody_reconcile import open_runs, run_tree_id

    starts = [(str(record.get("root_task_id") or record.get("task_id") or ""), str(record.get("task_id") or ""))
              for record in pending(root)]
    return starts + [(run_tree_id(entry), str(entry.task_id or "")) for entry in open_runs(root) if not entry.terminal_state]


def _abandoned(rows: Dict[str, Dict[str, Any]], fences: Dict[str, Any], reads: Any, work: List[tuple],
               closable: Optional[List[str]] = None) -> Any:
    """Whether a task is one of this work's abandoned helpers: its queued child parked for an explicit Resume or stranded
    asleep (``_closable``; ``closable`` when already read), or a helper already closed with the work, whose runs that
    closure stopped. Each answer is read once."""
    seen = {task_id: task_id in closable for task_id in rows} if closable is not None else {}

    def abandoned(task_id: str) -> bool:
        if task_id not in seen:
            row = rows.get(task_id)
            if row is not None:
                seen[task_id] = _closable(row, fences, work)
            else:
                stored = reads.load(task_id) or {}
                origin = stored.get("cancel_origin") if isinstance(stored.get("cancel_origin"), dict) else {}
                seen[task_id] = stored.get("status") == "cancelled" and origin.get("source") == WORK_FINISHED
        return seen[task_id]

    return abandoned


def _helpers_alone(root_id: str, work: List[tuple], abandoned: Any) -> bool:
    """Whether every run and unknown start of the work under ``root_id`` (the cascade Stop's reach) is an abandoned
    helper's own, which its closure stops. Anyone else's, the root's or a finished member's, keeps them all."""
    owners = {owner for tree, owner in work if root_id in (tree, owner)}
    return not owners & {"", root_id} and all(abandoned(owner) for owner in owners)


def _queue_facts(q: Any) -> tuple:
    """``(fences, live roots, pending ids, held rows, sleeping helpers)`` of the queue as one observation; rows are
    copies. A helper asleep in its own model sleep keeps its work live only while something can wake it, which is read
    once that work has otherwise ended (``_sleep_keeps``); every other queued or waiting row keeps its root live."""
    from ouroboros.work_stop import record_policy
    from supervisor.queue_transitions import budget_pause_fact

    with q._queue_lock:
        rows = [dict(row) for row in q.PENDING if isinstance(row, dict)]  # read-only here, so the lock copies only the rows
        fences = copy.deepcopy(dict(q.BUDGET_ROOT_FENCES))
        live_roots = {str((meta.get("task") or {}).get("root_task_id") or tid) for tid, meta in q.RUNNING.items()
                      if isinstance(meta, dict)}
    held, sleepers = [], []
    for row in rows:
        pause = budget_pause_fact(row, fences)
        if _own_sleep(row):
            sleepers.append(row)
        elif pause is None or record_policy(pause)["cause"] == "wait":
            live_roots.add(str(row.get("root_task_id") or row.get("id") or ""))  # queued or waiting work is still live
        else:
            held.append(row)
    return fences, live_roots, {str(row.get("id") or "") for row in rows}, held, sleepers


def _sleep_keeps(root_id: str, sleepers: List[Dict[str, Any]], fences: Dict[str, Any], work: List[tuple],
                 excluding: str = "") -> bool:
    """Whether a helper of the work under ``root_id`` sleeps on something that can still wake it: then the whole work
    stays live, as a cold-sleeping member always kept it."""
    return any(not _stranded_sleeper(row, fences, work) for row in sleepers
               if str(row.get("root_task_id") or "") == root_id and str(row.get("id") or "") != excluding)


def close_abandoned_helpers() -> List[str]:
    """One discovery pass: mint the closure's intent for each abandoned helper; the watchdog settles it next tick."""
    from ouroboros.cancel_intents import SCOPE_SINGLE, request_cancel
    from supervisor.queue_snapshot import saved_queue_unowned
    from supervisor.restart_retention import panic_recorded
    from supervisor.task_ownership import TaskOwnershipRead

    q = _queue()
    root = pathlib.Path(q.DRIVE_ROOT)
    fences, live_roots, pending_ids, held, sleepers = _queue_facts(q)
    # An idle tick reads nothing from disk: this duty runs every tick, whatever the history's size.
    if not (sleepers or any(_is_child(row) for row in held)) or saved_queue_unowned() or panic_recorded(root):
        return []
    minted: List[str] = []
    reads, ended, rows, parked, asleep = TaskOwnershipRead(root), {}, {}, {}, {}  # one verdict per work, read once
    for row in held + sleepers:
        task_id, root_id = str(row.get("id") or ""), str(row.get("root_task_id") or "")
        try:
            # A root parked in this same pause rests without a read; its helpers' controls are read only once it ended.
            if not root_id or root_id == task_id or root_id in live_roots or root_id in pending_ids or not _is_child(row):
                continue
            if root_id not in ended:
                try:
                    ended[root_id] = _work_ended(q, root, root_id, pending_ids, reads)
                except Exception:
                    log.debug("The end of work %s was not established; its helpers stay", root_id, exc_info=True)
                    ended[root_id] = False
            if not ended[root_id]:
                continue
            rows.setdefault(root_id, {})[task_id] = row
            if _own_sleep(row):  # read with the work's delegated custody below, once its work ended
                asleep.setdefault(root_id, []).append(task_id)
            elif _parked_for_resume(row, fences):
                parked.setdefault(root_id, []).append(task_id)
        except Exception:
            log.warning("Closing the abandoned helper %s was not requested", task_id, exc_info=True)
    if not parked and not asleep:
        return minted
    try:
        work = _external_work(root)  # one read, shared by every ended work with a parked or sleeping helper
    except Exception:
        log.debug("Delegated custody was not read; every helper stays", exc_info=True)
        return minted
    for root_id in dict.fromkeys([*parked, *asleep]):
        helpers = [*parked.get(root_id, ()), *asleep.get(root_id, ())]
        try:
            if root_id in asleep and _sleep_keeps(root_id, sleepers, fences, work):
                continue  # a sleeper something can still wake keeps the whole work live
            if not _helpers_alone(root_id, work, _abandoned(rows[root_id], fences, reads, work, closable=helpers)):
                continue
        except Exception:
            log.debug("The delegated work of %s was not established; its helpers stay", root_id, exc_info=True)
            continue
        for task_id in helpers:
            try:
                intent = request_cancel(root, task_id, reason=CLOSED_REASON, source=WORK_FINISHED, scope=SCOPE_SINGLE)
                if not intent.get("already_requested") and not intent.get("already_settled"):
                    minted.append(task_id)
            except Exception:
                log.warning("Closing the abandoned helper %s was not requested", task_id, exc_info=True)
    return minted


def _still_abandoned(q: Any, root: pathlib.Path, task: Dict[str, Any]) -> bool:
    """Discovery's whole verdict over this one captured row, from current addressed reads; any doubt is False."""
    from supervisor.queue_snapshot import saved_queue_unowned
    from supervisor.restart_retention import panic_recorded
    from supervisor.task_ownership import TaskOwnershipRead

    root_id = str(task.get("root_task_id") or "")
    try:
        fences, live_roots, pending_ids, held, sleepers = _queue_facts(q)
        reads, task_id = TaskOwnershipRead(root), str(task.get("id") or "")
        if not (root_id and root_id not in live_roots and not saved_queue_unowned() and not panic_recorded(root)
                and _work_ended(q, root, root_id, pending_ids, reads)):
            return False
        work = _external_work(root)
        if not _closable(task, fences, work) or _sleep_keeps(root_id, sleepers, fences, work, excluding=task_id):
            return False
        rows = {str(row.get("id") or ""): row for row in held + sleepers
                if str(row.get("root_task_id") or "") == root_id and _is_child(row)}
        return _helpers_alone(root_id, work, _abandoned({**rows, task_id: task}, fences, reads, work))
    except Exception:
        log.debug("The closure of %s was not reconfirmed; it stays", task.get("id"), exc_info=True)
        return False


def _may_have_run(task: Dict[str, Any]) -> bool:
    """Whether this row owes a look at what its task left. A queue row proves the opposite (``never_started``); a stored
    result found without one (``cancel_publication._finalize_cancel_intent_on_miss``) only by carrying no trace of a
    start or a launch. Anything unproven owes the look, which itself says ``ready_no_changes`` of an untouched folder. A
    body that called no model (``restart_returns.returned_uncalled``) is no such proof: a session it sent left files."""
    from supervisor.restart_retention import never_started

    if "id" in task:
        return not never_started(task)
    return task.get("status") == "running" or any(
        task.get(key) for key in ("started_at", "execution_owner", "admitted_dispatch_attempt"))


_SESSION_END_POLLS = (1.0, 2.0, 4.0)  # the engine gives a stopped session a second to end, then kills its process


def sessions_ending(answer: Dict[str, Any]) -> bool:
    """Whether the engine took a Stop's order to end a session that has not ended yet (``terminal_reconcile_task``).
    Only that is worth a wait: a session that ended, was refused or cannot be reached is not."""
    from ouroboros.delegate_custody import CANCEL_REQUESTED

    return any(row.get("outcome") == CANCEL_REQUESTED for row in answer.get("outcomes") or ())


def _session_still_writes(root: pathlib.Path, task: Dict[str, Any], task_id: str, *, told: bool) -> bool:
    """Whether a session of this task may still write in its folder: a capture would read half of an edit. One that is
    ending (``told``, ``sessions_ending``) gets a few seconds while its engine says so: its last edits are the work."""
    from ouroboros.delegate_directory import live_direct_writers
    from ouroboros.delegate_terminal import terminal_reconcile_task
    from ouroboros.headless import _workspace_root_from_task

    folder = _workspace_root_from_task(task) if _may_have_run(task) else None
    for pause in _SESSION_END_POLLS if folder is not None and told else ():
        if not live_direct_writers(root, task_id, folder):
            return False
        time.sleep(pause)
        if not any(row.get("action") == "left_live" for row in terminal_reconcile_task(root, task_id, audit=False)["outcomes"]):
            break
    return folder is not None and bool(live_direct_writers(root, task_id, folder))


def _capture_workspace(q: Any, task: Dict[str, Any], task_id: str, *, running: bool = False) -> str:
    """The workspace patch of a task that ran, before its cancelled write; raises when the capture is unresolved.

    Where the end of a session in the task's own copy is not observed nothing is captured (``session_at_work``): the
    capture would only fail and record a debt, which no cancelled task ever pays (``_cancel_result_fields`` drops it). The
    copy's own pass saves its work and frees it. A body stopped at work (``running``) keeps its failed capture (A4)."""
    from ouroboros.delegate_directory import in_place_writers
    from ouroboros.headless import (
        _native_capture_blockers, _workspace_root_from_task, finalize_task_artifacts, task_is_readonly_subagent,
    )
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import ARTIFACT_TERMINAL_STATUSES

    if not _may_have_run(task) or _workspace_root_from_task(task) is None or task_is_readonly_subagent(task):
        return "never_started"
    root = pathlib.Path(q.DRIVE_ROOT)
    if not load_task_result(root, task_id, strict=True):
        return "owed_no_result"
    writers = {} if running else in_place_writers(root, {**task, "id": task_id})
    if writers and _native_capture_blockers(root, {**task, "task_id": task_id, "native_capture_pending": writers}):
        return "session_at_work"
    finalize_task_artifacts(root, {**task, "id": task_id})
    state = str((load_task_result(root, task_id, strict=True) or {}).get("artifact_status") or "").strip().lower()
    if state not in ARTIFACT_TERMINAL_STATUSES:
        raise RuntimeError(f"workspace capture left artifact status {state!r}")
    return "attempted"


def save_before_stop(q: Any, task: Dict[str, Any], task_id: str, *, running: bool = False,
                     told: bool = False) -> tuple[str, str, str, str]:
    """What a stopped task left, saved before its cancelled write wherever the Stop finds it: ``(note, text, path,
    captured)``. Its last text (a helper's parent reads it only on that row), then its folder's changes
    (``_capture_workspace``). The Stop lands whatever the look came to: a failed one leaves the capture's own recorded
    error, or ``attempted`` (files ``failed``, never ``missing``) without one. The body of a row whose capture is ready ran
    nothing since (``headless.reopen_capture_at_entry``), so no second look is taken; a body stopped at work always owes
    one (``running``).
    A Stop has told the task's own sessions to end first (``told``: one is ending); no folder is read while one of them
    still writes there."""
    from ouroboros.task_results import load_task_result
    from supervisor.cancel_publication import _salvage_cancelled_output

    saved = _salvage_cancelled_output(q, task, task_id)
    try:
        stored = {} if running else load_task_result(q.DRIVE_ROOT, task_id, strict=True) or {}
        if str(stored.get("artifact_status") or "").startswith("ready"):
            return (*saved, "attempted")
        if _session_still_writes(pathlib.Path(q.DRIVE_ROOT), task, task_id, told=told) and not running:
            return (*saved, "session_at_work")
        return (*saved, _capture_workspace(q, task, task_id, running=running))
    except Exception:
        log.warning("The folder of stopped task %s was not saved", task_id, exc_info=True)
        return (*saved, "attempted")


def cancelled_after_look(q: Any, task: Dict[str, Any], task_id: str, *, result: str) -> Dict[str, Any]:
    """The cancelled write's fields for a queued row its restore refuses."""
    from ouroboros.task_results import load_task_result
    from supervisor.cancel_publication import _cancel_result_fields

    note, _text, _path, captured = save_before_stop(q, task, task_id)  # a start asks no engine and waits for none
    return _cancel_result_fields(task, existing=load_task_result(q.DRIVE_ROOT, task_id) or {}, result=result + note,
                                 artifact_capture=captured)


def pending_working_return(task: dict) -> bool:
    """A queued successor can locate its own prior attempt even while it owes an ending. Compare drives off Q."""
    source = task.get("_working_recovery")
    if not isinstance(source, dict) or not task.get("drive_root"):
        return False
    from ouroboros.owner_wait import governing_continuation
    from supervisor.restart_retention import exact_pause_row

    return (governing_continuation(task) == "working" and not exact_pause_row(task)
            and source.get("continued_from_task_id", source.get("source_task_id")) == task["id"])


def recover_split_ending(root: pathlib.Path, task: dict, *, observed=None) -> Optional[dict]:
    """Boot and Stop after confirmed exit. Only the old handoff identifies the producer.
    Return None for verified absence and raise while the source or publication is uncertain."""
    from ouroboros import headless, store
    from ouroboros.install_identity import require_task_roots
    from ouroboros.startup_task_files import child_drive_absent
    from ouroboros.store_import import legacy_child_result_present
    from ouroboros.task_results import load_task_result, task_result_ended
    from ouroboros.task_status import NONTERMINAL_STATUSES
    from ouroboros.terminal_time import same_drive

    require_task_roots(task)
    tid = task["id"]
    if observed is None:
        with store.open_store(root, write=False) as txn:
            debt = txn.get_row("pending_drives", tid)
        current = load_task_result(root, tid, strict=True) or {}
    else:
        current, debt = observed  # Stop has already checked the card signature beside the handoff.
    if headless.terminal_task_files_ready(root, task, current):
        return current  # already adopted, even if the producer has since been retired
    child = headless._startup_child_drive(root, current, debt)
    if not current or not same_drive(task["drive_root"], child):
        raise ValueError("unconfirmed execution drive of saved work")
    if not task_result_ended(current):
        from ouroboros.history_retention import retire_displaced_split_ending

        canonical = root.resolve(strict=False)
        if child == canonical or child_drive_absent(root, child, tid):
            return None
        source = load_task_result(child, tid, strict=True)
        if source is None:
            if legacy_child_result_present(canonical, child, tid):
                raise ValueError("unverified legacy result on execution drive")
            return None
        if source["status"] in NONTERMINAL_STATUSES or retire_displaced_split_ending(root, child, task, current, source, debt):
            return None
    prepared = headless.prepare_terminal_task_files(
        root, {**task, "drive_root": str(child)}, startup_result=current, startup_debt=debt)
    if prepared["error"] or not headless.terminal_task_files_ready(root, task, prepared["result"]):
        raise RuntimeError(prepared["error"] or "terminal files still owed")
    return prepared["result"]


def _parked_ending(root: pathlib.Path, task: dict, task_id: str) -> Optional[dict]:
    """An ordinary park can supply its own dispatch to copy-back."""
    from ouroboros.headless import (
        _child_drive_from_task, _terminal_source_basis, prepare_terminal_task_files, terminal_source_present,
        terminal_task_files_ready,
    )
    from ouroboros.task_results import load_task_result

    stored = load_task_result(root, task_id, strict=True) or {}
    if terminal_task_files_ready(root, task, stored):
        return stored
    child = _child_drive_from_task(task)
    if child is None:
        return None
    source = load_task_result(child, task_id, strict=True)
    basis, claim = _terminal_source_basis(root, child, task, stored, source)
    if claim is None or not terminal_source_present(basis, source, root=root, task_id=task_id, producer=child):
        return None
    if prepare_terminal_task_files(root, task).get("terminal_source_present") is not True:
        raise RuntimeError("terminal file publication is unresolved")
    stored = load_task_result(root, task_id, strict=True) or {}
    if not terminal_task_files_ready(root, task, stored):
        # A confirmed end whose publication is busy must wait for the watchdog.
        raise RuntimeError("terminal file publication is still pending")
    return stored


def _ended_by_itself(q: Any, root: pathlib.Path, task: Dict[str, Any], task_id: str, cost_fields: Dict[str, Any],
                     settle: Any) -> str:
    """Keep the queue row's natural ending and publish its files before settling the request.
    Return "" if there is no ending, and raise while the verdict is unresolved."""
    from supervisor.cancel_publication import CANCEL_ALREADY_SETTLED, CANCEL_FAILED, with_terminal_parent

    if gate := task.get("_prior_terminal_unchecked"):
        # Capture took the successor out of PENDING. Check for other owners as
        # well as the previous worker whose exit only boot or update could prove.
        if gate is not True or q.task_settlement_liveness(task_id) is not False:
            raise RuntimeError("prior execution ownership unconfirmed")
        stored = recover_split_ending(root, task)
    else:
        stored = _parked_ending(root, task, task_id)
    if stored is None:
        return ""
    told = settle(str(stored["status"]))
    q._emit_cancel_task_done(with_terminal_parent(task, stored), task_id,
                             cost_fields=cost_fields, status=str(stored["status"]))
    q.persist_queue_snapshot(reason="cancel_pending")
    return CANCEL_ALREADY_SETTLED if told else CANCEL_FAILED


def prepare_stop(q: Any, task_id: str, task: Dict[str, Any], intent: Optional[Dict[str, Any]],
                 cost_fields: Dict[str, Any], *, settles: bool = True,
                 told: Optional[List[Dict[str, Any]]] = None) -> Union[str, Dict[str, Any]]:
    """What an ordinary Stop of a queued row owes before its one cancelled write, as a closure of the row does: its own
    ending stands (the verdict), else its saved text and its folder's changes are kept (``note``, ``captured``). A row
    that never ran (``ran``) owes nothing. ``settles`` False: a covering cascade settles its own claim."""
    from ouroboros.cancel_intents import claim_still_owned
    from ouroboros.delegate_terminal import terminal_reconcile_task
    from ouroboros.task_results import STATUS_CANCELLED
    from supervisor.cancel_publication import CANCEL_FAILED
    from supervisor.task_lifecycle import SETTLED_ALREADY, _release_intent_claim, _restore_custody, _settle_intent

    if not _may_have_run(task):
        return {"note": " It had not started.", "captured": "never_started", "ran": False}

    def settle(status: str) -> bool:
        if settles:
            _settle_intent(q, task_id, outcome=SETTLED_ALREADY, detail=status, intent=intent)
        return True

    error = "terminal file publication unresolved"
    try:
        if verdict := _ended_by_itself(q, pathlib.Path(q.DRIVE_ROOT), task, task_id, cost_fields, settle):
            return verdict
        # Its sessions end first, as a running task's do: one may be writing in this very folder. A Stop of the whole work
        # has told them already (``told``, the engine's answer for the tree).
        answer = {"outcomes": [row for row in told if row.get("task_id") == task_id]} if told is not None else (
            terminal_reconcile_task(pathlib.Path(q.DRIVE_ROOT), task_id, trigger="cancel_publication",
                                    deliberate_terminal=STATUS_CANCELLED, audit=False))
        note, _text, _path, captured = save_before_stop(q, task, task_id, told=sessions_ending(answer))
        error = "claim lost before terminal write"  # that look takes time
        if not (intent or {}).get("request_id") or claim_still_owned(pathlib.Path(q.DRIVE_ROOT), task_id, intent):
            return {"note": note, "captured": captured, "ran": True}
    except Exception:
        log.warning("Stopping parked %s did not finish; it stays queued", task_id, exc_info=True)
    _restore_custody(task_id, pending=task)
    _release_intent_claim(q, task_id, error=error, intent=intent)
    return CANCEL_FAILED


def prepare_closure(q: Any, task_id: str, task: Dict[str, Any], intent: Optional[Dict[str, Any]], awaiting: Any,
                    cost_fields: Dict[str, Any], *, exact: Any = None) -> Union[None, str, Dict[str, Any]]:
    """``None`` for any other cancel; this closure's verdict when it ended here; else what its one cancelled write adds,
    with the ``last_word`` that write must pass (``refused`` then says so)."""
    if exact is None and (not closes_only_parked_row(intent) or awaiting is not None):
        return None
    from ouroboros.budget_pause import STATE_PAUSED, STATE_RESUME_GRANTED
    from ouroboros.cancel_intents import _validated_single_cancel_target, claim_still_owned
    from supervisor.cancel_publication import (
        CANCEL_ALREADY_SETTLED,
        CANCEL_FAILED,
        CANCEL_NOT_FOUND,
        _salvage_cancelled_output,
    )
    from supervisor.task_lifecycle import SETTLED_ALREADY, _release_intent_claim, _restore_custody, _settle_intent

    root = pathlib.Path(q.DRIVE_ROOT)
    verify = exact["verify"] if exact is not None else lambda: _still_abandoned(q, root, task)

    def give_back(error: str) -> str:
        _restore_custody(task_id, pending=task)
        _release_intent_claim(q, task_id, error=error, intent=intent)
        return CANCEL_FAILED

    def withdraw() -> str:
        _restore_custody(task_id, pending=task)
        if exact is not None:
            return exact["withdraw"]()
        try:
            current = withdraw_closure(root, task_id, intent, "no longer abandoned")
        except Exception:
            log.debug("The closure of %s was not withdrawn; the watchdog retries", task_id, exc_info=True)
            current = {}
        if current is None:
            return CANCEL_NOT_FOUND
        return give_back("a Stop or cascade joined the closure" if current else "closure withdrawal unresolved")

    if not verify():  # a Resume, the work's Pause or retry, or a stop that is not ours got here first
        return withdraw()

    def settle(status: str) -> bool:
        # An exact park Close tells its requester before the intent retires; unconfirmed keeps the request,
        # whose replay reads the same kept result (``expired_park_close._kept_alone``).
        told = exact is None or exact.get("announce", lambda _outcome: True)(CANCEL_ALREADY_SETTLED)
        if told:
            _settle_intent(q, task_id, outcome=SETTLED_ALREADY, detail=status, intent=intent)
        return bool(told)

    try:
        if verdict := _ended_by_itself(q, root, task, task_id, cost_fields, settle):
            return verdict
        note, _text, _path = _salvage_cancelled_output(q, task, task_id)
        captured = _capture_workspace(q, task, task_id)
    except Exception:
        log.warning("Closing %s with its ended work did not finish; it stays parked", task_id, exc_info=True)
        return give_back("closure capture failed")
    if not verify():  # those captures take time
        return withdraw()
    if not claim_still_owned(root, task_id, intent or {}):
        return give_back("claim lost before terminal write")
    if exact is not None:
        return {"result": f"Closed: the deadline expired.{note}", "detail": "expired deadline closed",
                "last_word": exact["last_word"], "commit_guard": exact["commit_guard"],
                "refused": exact["refused"], "withdraw": withdraw,
                "lineage": stored_helper_lineage(task), "cancel_fields": {"artifact_capture": captured,
                    "pause_at_close": {**{key: task[key] for key in _PAUSE_FIELDS if isinstance(task.get(key), dict)},
                                       "deadline_close": exact["group"], "close_token": exact["token"]}}}
    root_id = str(task.get("root_task_id") or "")
    try:
        leaf_id = _validated_single_cancel_target(root, root_id)
    except Exception:
        log.debug("The retry leaf of %s was not established; %s stays", root_id, task_id, exc_info=True)
        return withdraw()
    refused: Dict[str, bool] = {}
    sleeping = _own_sleep(task)  # minted for a stranded sleeper; a helper parked for a Resume may have slept before

    def still_ended(txn: Any, current: Dict[str, Any], document: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Under the write lock: every Pause, grant, retry or recorded wake of a sleeper either committed before this read
        or comes after the closure. Only the sleep the closure was minted over can wake: an earlier, finished sleep of a
        helper parked for a Resume is no wake of it."""
        pause = current.get("budget_pause") if isinstance(current.get("budget_pause"), dict) else {}
        woke = sleeping and pause.get("reason") == "sleep" and (pause.get("sleep_ready") or pause.get("state") != STATE_PAUSED)
        if (pause.get("state") != STATE_RESUME_GRANTED and not woke
                and _records_say_ended(txn.load(root_id) or {}, leaf_id, txn.load(leaf_id) or {})):
            return document
        refused["refused"] = True
        return None

    return {"result": f"Closed: {CLOSED_REASON}.{note}", "detail": "closed with its ended work",
            "last_word": still_ended, "refused": refused, "withdraw": withdraw,
            "lineage": {key: task[key] for key in _LINEAGE_FIELDS if task.get(key) not in (None, "")},
            "cancel_fields": {"artifact_capture": captured,
                              "pause_at_close": {key: task[key] for key in _PAUSE_FIELDS if isinstance(task.get(key), dict)}}}


def stop_closed_runs(q: Any, task_id: str) -> None:
    """The closure's cancelled write committed: only now, behind that durable verdict, are the helper's delegated runs
    stopped (irreversible), and what stayed open is disclosed on the closed result. Neither step raises; the intent is
    settled after this, so a restart before it replays through the settled lane, which reconciles again. A Stop gave
    this order before its look too: by now the engine has had time to end those runs, or to come back."""
    from ouroboros.delegate_terminal import record_terminal_reconciliation
    from ouroboros.task_results import STATUS_CANCELLED
    from supervisor.cancel_publication import _audit_delegated_runs_on_kill

    audit = _audit_delegated_runs_on_kill(q, task_id, deliberate_terminal=STATUS_CANCELLED)
    record_terminal_reconciliation(pathlib.Path(q.DRIVE_ROOT), task_id, audit)
