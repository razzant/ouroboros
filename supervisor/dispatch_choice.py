"""Choosing queued work for free capacity with one predicate read in cost order.

A queued row starts only when every gate passes, and the chooser reads the launch's own gates with the launch's own
functions, so it never takes a row the launch would refuse (S01: a row the launch refused by its own facts was chosen
and refused about once a tick for days, three SQLite reads a look and forty looks a tick). Gates, cheapest first:

1. memory (``worker_assignment._candidate_ineligible``, under Q): new roots held by Restart, claims
   and holds, depth, the root's latch and cancellation fence, the direct actor and the Presence carrier,
   the per-root child limit and the one-writer lane, whose delegated writers are read off Q before the walk;
   its stat reads (a moved room's binding before the lane, a copied root's verdict, Off/Panic, the writer gate) and the
   paid route at the limit (the tick's answer, read off Q before it) only for a row every memory gate before them passed;
2. store (``_screen``, outside Q): Restart ancestry and continuation authority, an evolution's campaign authority, a saved-work
   successor's answer the outbox holds or cannot read (``working_checkpoint.final_answer_registered``, which its mark
   refuses too: chosen anyway, it would take the slot every pass), a schedule's control
   (``followup_policy.start_allowed``), the owner Pause and the row's own sleep (``owner_pause._validate_launch``),
   read in one short transaction per store per batch (``store_hot_facts.read_ahead``) beside the reads only schedules,
   evolution and a restart need; once a move, whether a moved row keeps its own resource
   (``project_placement.pending_resource``: the copy records), which gives its folder lane under Q in step 3; and how
   the row's folders are spelled and identified (``project_lease``), kept on it under Q in step 3 for its lane;
3. C2 (``events_budget.budget_resume_dispatch_allowed``), decided under Q from what step 2 read
   (``store_hot_facts.serving``, strict: nothing under Q opens the store).

C2 is also the chooser's repair of a superseded selection (#1196, Q9: it returns to its exact pause or to the root's
hold), so, as before, it is decided for every row the walk passes that carries a selection and is not otherwise held,
whatever a later gate says; the decision and its repair come from a full read outside Q (R3 item 17). A full read's
admission is kept while the in-memory identities it rested on stand (``_identity``: the row's carriers and stops, its
root's latch, the queue facts of its root and of the root's physical actor, that actor's direct turn and
``store_hot_facts.CONTROL_WRITES``), so an unchanged root is not read again; only an admission is kept.

Nothing here authorizes a start: the launch (``worker_assignment._launch_attempt``) takes the owner's launch lock, the
schedule's table hold and the restart boundary, reads again, and revalidates memory and C2 at the put. Only C2's
refusal at the put (``resume_admits``) forgets the chooser's kept admission, so the next pass can repair the
selection; the launch's other refusals keep it (``run_pass``).

``run_pass`` looks for work for idle workers and, if growth is possible, one more than the booting slots can take.
Only excess demand with no idle place calls for a machine reading (once, outside Q). Starts must fit both when
sized and when growth runs. With neither an idle place nor possible growth nothing is chosen: only who writes in the
folders its startable rows wait for is read again, for what the queue shows of them (``lane_waits``).
Both lanes walk in queue order (priority, then ``_queue_seq``). A refusal spends no slot. Contention preserves
the row's folder and child place for this walk only. C2's kept admissions leave with their row (``_forget``).

A walk reads one lane's rows (``lane``): the project pool's, or my human's returned turns, which the conversation
lane's carriers take with the same predicate (``conversation_lane.resumes_on_lane``,
``worker_assignment._assign_returned_turns``).

Cost (§10 invariant 24): memory holds take one walk. Store refusals widen the project walk geometrically:
O(log P) live queue projections for P consecutive refusals, including schedule contention for independent roots.
Only within one Q hold can a choice extend the projection. A superseded selection beyond the walk waits.
Cancel hygiene still reads statuses and intents.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros.task_carrier import LANE_CONVERSATION, LANE_PROJECT

log = logging.getLogger(__name__)

# Widen the memory walk after refusals. Speculative store reads stay in small batches.
_LOOKAHEAD = 16
_ADMITTED: Dict[str, Tuple[tuple, str]] = {}  # row id -> (identity, actor): C2 admitted it under this identity
_UNREAD_MOVES: Dict[str, Dict[str, Any]] = {}  # row id -> the move whose own resource failed to read: said once
_LANE_WAIT_ERRORS: set = set()  # each distinct failure to read or show who holds a lane, warned once
_CONTROL_KEYS = ("_attempt", "_budget_pause", "_budget_pause_resume", "_resume_selection", "_budget_pause_hold",
                 "_owner_hold", "_owner_wait_resume", "_working_recovery", "_continuation_prepared")


def _pool():
    from supervisor import workers

    return workers


def _assignment():
    from supervisor import worker_assignment

    return worker_assignment


def _warn_once(text: str, error: Exception) -> None:
    said = f"{type(error).__name__}: {error}"
    if said not in _LANE_WAIT_ERRORS:
        _LANE_WAIT_ERRORS.add(said)
        log.warning(text, said, exc_info=error)


def _tid(row: Dict[str, Any]) -> str:
    return str(row.get("id") or "")


def _root(row: Dict[str, Any]) -> str:
    return str(row.get("root_task_id") or row.get("id") or "")


def _drive(queue: Any, row: Dict[str, Any]) -> pathlib.Path:
    return pathlib.Path(row.get("budget_drive_root") or queue.DRIVE_ROOT)


def _carrier(row: Dict[str, Any]) -> bool:
    return isinstance(row.get("_budget_pause_resume"), dict) or isinstance(row.get("_resume_selection"), dict)


def _json(value: Any) -> str:
    return json.dumps(value, default=str, separators=(",", ":"))


def _controls(row: Dict[str, Any]) -> Dict[str, Any]:
    return {key: row[key] for key in _CONTROL_KEYS if key in row}


def _identity(queue: Any, row: Dict[str, Any], index: tuple, actor: str,
              memo: Optional[Dict[tuple, str]] = None) -> tuple:
    """Under Q: what C2's verdict for ``row`` rests on that this process sees without a read (``memo``: one pass's
    root parts, shared by the root's members)."""
    from ouroboros.store_hot_facts import CONTROL_WRITES

    root = _root(row)
    key = (root, actor)
    part = memo.get(key) if memo is not None else None
    if part is None:
        view = _narrow(queue, index, row, actor)
        named = [(id(item), _controls(item)) for item in [*view.PENDING, *(m["task"] for m in view.RUNNING.values())]]
        part = _json([queue.BUDGET_ROOT_FENCES.get(root), named,
                      bool(actor) and _pool().direct_chat_turn(actor) is not None])
        if memo is not None:
            memo[key] = part
    return id(row), _json(_controls(row)), part, CONTROL_WRITES[0]


def _index(queue: Any) -> tuple:
    """Under Q: queued rows and running metas by task id (built once a walk, only when a row carries a selection)."""
    pending: Dict[str, list] = {}
    running: Dict[str, dict] = {}
    for item in queue.PENDING:
        if isinstance(item, dict):
            pending.setdefault(_tid(item), []).append(item)
    for task_id, meta in queue.RUNNING.items():
        if isinstance(meta, dict) and isinstance(meta.get("task"), dict):
            running.setdefault(_tid(meta["task"]), {})[task_id] = meta
    return pending, running


def _narrow(queue: Any, index: tuple, row: Dict[str, Any], actor: str) -> SimpleNamespace:
    """Under Q: the queue as C2 reads it for ``row``: it looks only at the rows of the row's root and of the root's
    actor, so this view answers exactly as the whole queue would, without a pass over every queued row."""
    names, (pending, running) = dict.fromkeys((_root(row), actor)), index
    return SimpleNamespace(DRIVE_ROOT=queue.DRIVE_ROOT, BUDGET_ROOT_FENCES=queue.BUDGET_ROOT_FENCES,
                           PENDING=[item for name in names for item in pending.get(name, ())],
                           RUNNING={tid: meta for name in names for tid, meta in running.get(name, {}).items()})


def _kept(queue: Any, row: Dict[str, Any], index: tuple, memo: Dict[tuple, str]) -> bool:
    kept = _ADMITTED.get(_tid(row))
    return bool(kept and kept[0] == _identity(queue, row, index, kept[1], memo))


def _repairable(row: Dict[str, Any]) -> bool:
    """A selection C2 decides and, when superseded, repairs: no other hold owns the row (the chooser's condition)."""
    from supervisor.events_budget import budget_hold_fact
    from supervisor.task_admission import ADMISSION_RECEIPT_HOLD

    return bool(_carrier(row) and not row.get("_owner_hold") and not row.get("_project_admission_restore_hold")
                and not row.get(ADMISSION_RECEIPT_HOLD) and not row.get(_assignment()._LAUNCH_CLAIM)
                and not isinstance(row.get("_budget_pause"), dict) and budget_hold_fact(row) is None)


def _drives(queue: Any) -> Dict[str, Any]:
    """Outside Q, from copies: where each queued and running task keeps its money rows (C2 reads its actor's there)."""
    pending, running = list(queue.PENDING), list(queue.RUNNING.values())
    return {_tid(item): item.get("budget_drive_root")
            for item in [*pending, *(meta.get("task") or {} for meta in running if isinstance(meta, dict))]}


def _forget(pending: List[Dict[str, Any]]) -> None:
    """Under Q: a kept admission, and a move's unread resource once said, live only while their row is queued."""
    if _ADMITTED or _UNREAD_MOVES:
        live = {_tid(row) for row in pending}
        for memo in (_ADMITTED, _UNREAD_MOVES):
            for task_id in [task_id for task_id in list(memo) if task_id not in live]:
                memo.pop(task_id, None)


def _restart_holds(row: Dict[str, Any], held: Dict[int, bool]) -> bool:
    """Outside Q: whether the agent's pending Restart holds this row (a store read for a continuation; once a pass)."""
    from ouroboros.server_restart import agent_restart_holds, agent_restart_pending

    if id(row) not in held:
        held[id(row)] = bool(agent_restart_pending() and _assignment()._unsent(row) is None
                             and agent_restart_holds(row))
    return held[id(row)]


def _own_refusal(queue: Any, row: Dict[str, Any], held: Dict[int, bool]) -> str:
    """Outside Q: Restart, Evolution and saved-work refusals ("" when none)."""
    if _restart_holds(row, held):
        return "agent_restart"
    error = _pool()._evolution_assignment_error(row)  # "" for any other row, read only for an evolution
    if error:
        return "evolution_authority:" + error
    from ouroboros.owner_wait import governing_continuation

    if governing_continuation(row) == "working":  # a saved-work successor: the outbox its mark's write reads too
        from ouroboros.working_checkpoint import final_answer_registered

        if final_answer_registered(_drive(queue, row), _tid(row)):
            return "answer_registered"
    return ""


def _schedule_refusal(root, task, schedules):
    """Observe the table once per walk, outside Q. Only a change needs an audited, freshly locked refresh.
    A launch never uses this observation: it reads the table again before the marks and at the put."""
    from ouroboros.store import acquisition_budget
    from supervisor import followup_policy as policy
    from supervisor import queue_schedules as store
    from supervisor.schedule_occurrence import contention

    with store.automatic_acquisitions(), acquisition_budget(0):
        if not schedules:
            try:
                with store.schedule_table_transaction(root):
                    data = store.load_schedule_store(root)
            except Exception as exc:
                schedules["failure"] = "deferred" if contention(exc) else "unreadable"
                log.debug("Schedule table unavailable for this walk", exc_info=True)
                return schedules["failure"]
            schedules["rows"] = {r["id"]: r for r in reversed(data["tasks"]) if isinstance(r.get("id"), str)}
            schedules["data"] = data
        if "failure" in schedules:
            return schedules["failure"]
        row = schedules["rows"].get(str(task["metadata"]["schedule_id"]))
        view = policy.policy_view(root, schedules["data"], row) if row is not None else None
        if row is not None and policy.restriction_change(row, view)[1]:
            with policy.scheduled_start(root, task, screening=True) as allowed:
                return "" if allowed else "schedule_control"
        if not policy.start_allowed(root, task, row, view):
            return "schedule_control"
        if row is None:
            return ""
        # Probe the origin before reserving a worker. Launch takes the guard again for authority.
        with policy.control_guard(root, row):
            return ""


def _actor_reads(queue: Any, row: Dict[str, Any], drives: Dict[str, Any],
                 actors: Optional[Dict[tuple, str | None]] = None) -> Tuple[str | None, list]:
    """Outside Q: the physical actor of the row's root (its retry lineage: one body read a hop, once a batch per root
    through ``actors``) and the rows C2 reads for the row; ``drives`` is a copy of where tasks keep their money rows."""
    from ouroboros.cancel_intents import _validated_single_cancel_target

    drive, root = _drive(queue, row), _root(row)
    own = [(drive, _tid(row)), (drive, root)]  # its own pause and its tree's fence (a sleep-readiness grant)
    if root == _tid(row):
        return root, own
    key = (os.path.abspath(drive), root)
    if actors is None:
        actors = {}
    if key not in actors:
        actors[key] = None  # even if the read fails, do not repeat it for every selected child
        actors[key] = _validated_single_cancel_target(drive, root)
    actor = actors[key]
    if actor is None:
        return None, []
    drives_read = {drive, pathlib.Path(drives.get(actor) or drive)}
    selector = _app_stop_retry_selector(row)
    if selector and selector != actor:
        own.append((pathlib.Path(drives.get(selector) or drive), selector))
    return actor, own + [(where, name) for where in drives_read for name in (actor, root)]


def _app_stop_retry_selector(row: Dict[str, Any]) -> str:
    """Check Stop on the root actor of an app-stop choice, including a retained warm sleep's exact carrier."""
    from supervisor.events_budget import app_stop_sleep_selector

    handoff = row.get("_budget_pause_resume")
    if isinstance(handoff, dict):
        return app_stop_sleep_selector(row, handoff)
    selection = row.get("_resume_selection")
    if not isinstance(selection, dict):
        return ""
    selected_by = selection.get("selected_by")
    basis = selection.get("root_resume_basis")
    if selection.get("prior_app_stop") and isinstance(basis, dict):
        return str(basis.get("actor_id") or "")  # a grant can let a direct parent choose for this root
    if (isinstance(selected_by, str) and selected_by and selected_by != _tid(row)
            and selected_by != _root(row) and not selection.get("root_grant_id")
            and isinstance(basis, dict) and basis.get("actor_id") == selected_by):
        return selected_by
    return ""


def _retry_selection_unstopped(queue, row, actor, drives, facts, intents) -> Optional[bool]:
    """The chooser and put read Stop for the app-stop selection, even when the retry also borrowed a grant."""
    if not (selector := _app_stop_retry_selector(row)):
        return True
    if selector != actor and not (row.get("_resume_selection") or {}).get("prior_app_stop"):
        return False  # no zero-dispatch app-stop record to put back
    from ouroboros.cancel_intents import active_intents
    from ouroboros.store_hot_facts import controls, serving

    drive = _drive(queue, row)
    actor_drive = pathlib.Path(drives.get(actor) or drive)
    selector_drive = pathlib.Path(drives.get(selector) or drive)
    try:
        for where in dict.fromkeys((pathlib.Path(queue.DRIVE_ROOT), drive, actor_drive, selector_drive)):
            if where not in intents:
                intents[where] = active_intents(where, strict=True)
            if intents[where].keys() & {selector, actor, _root(row), _tid(row)}:
                return False
        with serving(facts, strict=True):
            status = controls(actor_drive, actor).get("status")
            earlier = controls(selector_drive, selector).get("status") if selector != actor else status
            child = controls(drive, _tid(row)).get("status")
        return not {status, earlier, child} & {"cancel_requested", "cancelled"} if status and earlier and child else None
    except Exception:
        log.debug("Stop authority of retry %s unreadable; its selection waits", actor, exc_info=True)
        return None


def _screen(queue: Any, rows: List[Dict[str, Any]], undecided: List[Dict[str, Any]],
            plans: Dict[int, Dict[str, Any]], schedules: dict, failed: dict) -> Dict[str, Any]:
    """Outside Q: each candidate's store gates, and the facts C2 is decided from under Q for every undecided row."""
    from ouroboros import store_hot_facts
    from ouroboros.owner_pause import OwnerPauseRefused, _validate_launch
    from ouroboros.project_lease import folder_file_ids, read_spellings
    from ouroboros.project_placement import keeps_own_resource, pending_resource, prepare_moved_workspace
    from ouroboros.store import acquisition_budget
    from supervisor.schedule_occurrence import contention

    refused, actors, requests, open_rows, held, selections = {}, {}, [], [], {}, {}
    drives: Optional[Dict[str, Any]] = None
    lineage: Dict[tuple, str | None] = {}
    selection_reads = {}
    for row in undecided:
        try:
            if _restart_holds(row, held):
                continue  # a row the pending Restart holds is neither decided nor repaired, as the chooser skipped it
            selections[id(row)] = row.get("_resume_selection")
            if failed and os.path.abspath(_drive(queue, row)) in failed:
                continue
            drives = _drives(queue) if drives is None else drives
            with acquisition_budget(0):
                actors[id(row)], wanted = _actor_reads(queue, row, drives, lineage)
            selection_reads[id(row)] = wanted
            requests += wanted
        except Exception as exc:
            if contention(exc):
                failed[os.path.abspath(_drive(queue, row))] = "deferred"
            log.debug("Retry lineage of %s unreadable; its selection waits this pass", row.get("id"), exc_info=True)
    for row in rows:
        try:
            reason = _own_refusal(queue, row, held)
            meta = row.get("metadata")
            if not reason and isinstance(meta, dict) and meta.get("schedule_id"):
                reason = _schedule_refusal(queue.DRIVE_ROOT, row, schedules)
        except Exception as exc:
            log.debug("Store gates of %s unreadable; it waits this pass", row.get("id"), exc_info=True)
            reason = "deferred" if contention(exc) else "unreadable"
        if reason:
            refused[id(row)] = reason
            if reason != "deferred":
                continue
        requests += [(_drive(queue, row), _root(row)), (_drive(queue, row), _tid(row))]
        open_rows.append(row)
    # Remember a failed store for this walk, but let each of its writers reach its own place in the queue.
    if failed:
        requests = [(drive, tid) for drive, tid in requests if os.path.abspath(drive) not in failed]
    with acquisition_budget(0):  # a contended store must not delay every other start on the supervisor thread
        facts = store_hot_facts.read_ahead(requests) if requests else {}
    for (root, _), fact in facts.items():
        if isinstance(fact, Exception) and root not in failed:
            failed[root] = "deferred" if contention(fact) else "unreadable"
    if failed:  # Unknown is neither a launch nor a stale grant to revoke.
        for row in open_rows:
            if reason := failed.get(os.path.abspath(_drive(queue, row))):
                refused[id(row)] = reason
        # The root actor can be in a different store. A launch-only batch has no selection reads to invalidate.
        for key, wanted in selection_reads.items():
            missing = {os.path.abspath(drive) for drive, _ in wanted} & failed.keys()
            if missing:
                actors.pop(key, None)
                if refused.get(key, "deferred") == "deferred":
                    refused[key] = "unreadable" if any(failed[path] == "unreadable" for path in missing) else "deferred"
        open_rows = [row for row in open_rows if refused.get(id(row)) != "unreadable"]
    intents: dict = {}
    retry_unstopped = {id(row): _retry_selection_unstopped(queue, row, actors[id(row)], drives, facts, intents)
                       for row in undecided if actors.get(id(row)) is not None}
    placements, workspace_checks = {}, {}
    for row in open_rows:  # a moved row's own resource: the copy records, read here and never under Q
        basis = pending_resource(row)
        if basis is not None:
            try:
                placements[id(row)] = (basis, *keeps_own_resource(_pool().DRIVE_ROOT, row))
                _UNREAD_MOVES.pop(_tid(row), None)
            except Exception:  # the row waits: its first failed read a move says why where an operator looks
                first = _UNREAD_MOVES.get(_tid(row)) != basis
                _UNREAD_MOVES[_tid(row)] = basis
                (log.warning if first else log.debug)("Own resource of moved %s unreadable; it waits until it reads",
                                                      row.get("id"), exc_info=True)
        if "_placement_folder" in row and (basis is None or id(row) in placements and not placements[id(row)][1]):
            if check := prepare_moved_workspace(queue.DRIVE_ROOT, row, repo_dir=_pool().REPO_DIR):
                workspace_checks[id(row)] = check
    spellings = {id(row): read_spellings(row) for row in open_rows}
    file_ids = folder_file_ids(name for spelled in spellings.values() for name in spelled)
    with store_hot_facts.serving(facts):
        for row in open_rows:
            if failed and os.path.abspath(_drive(queue, row)) in failed:
                continue
            source = SimpleNamespace(task_id=_tid(row), root_task_id=row.get("root_task_id"),
                                     budget_drive_root=row.get("budget_drive_root") or queue.DRIVE_ROOT)
            try:
                _validate_launch(source, plans[id(row)]["root_resume"])
            except Exception as exc:
                if contention(exc):
                    refused[id(row)] = "deferred"
                elif isinstance(exc, OwnerPauseRefused):
                    refused[id(row)] = f"owner_pause:{exc}"
                else:
                    log.debug("Launch fences of %s unreadable; it waits this pass", row.get("id"), exc_info=True)
                    refused[id(row)] = "unreadable"
    return {"refused": refused, "actors": actors, "facts": facts if undecided else {},
            "placements": placements, "spellings": spellings, "file_ids": file_ids, "workspace_checks": workspace_checks,
            "retry_unstopped": retry_unstopped, "selections": selections}


def _repair(queue: Any, row: Dict[str, Any], prior_app_stop: Optional[dict] = None) -> None:
    """Under Q after read-ahead: revoke the exact grant or put a non-dispatchable hold back on the row."""
    from ouroboros.work_stop import declare_stop
    from supervisor.events_budget import HOLD_ROOT_FENCE_LIFTED, hold_budget_row, project_hold_result

    if isinstance(row.get("_budget_pause_resume"), dict):
        from supervisor.budget_resume import revoke_exact_budget_resume

        revoke_exact_budget_resume(row, "root_resume_generation_stale")
    elif prior_app_stop is not None:
        row.pop("_resume_selection", None)
        if declare_stop(row, prior_app_stop) is prior_app_stop:
            project_hold_result(_drive(queue, row), _tid(row), prior_app_stop, existing_result_only=True)
    else:
        from ouroboros.task_results import resolve_task_lineage

        row.pop("_resume_selection", None)
        lineage = resolve_task_lineage(row.get("id"), **{key: row.get(key) for key in (
            "metadata", "root_task_id", "parent_task_id", "delegation_role", "original_task_id", "timeout_retry_from")})
        if not lineage["is_root_task"]:
            root_id = lineage["root_task_id"]
            latch = queue.BUDGET_ROOT_FENCES.get(root_id) or {}
            hold_budget_row(row, reason=HOLD_ROOT_FENCE_LIFTED, detail="root_resume_generation_stale",
                            extra={"root_task_id": root_id, "fence_id": str(latch.get("fence_id") or "")},
                            result_root=pathlib.Path(row.get("budget_drive_root") or _pool().DRIVE_ROOT))
    queue.persist_queue_snapshot(reason="stale_child_resume_held")


def _app_stop_recheck(queue, row, actor: str) -> Optional[dict]:
    """Under Q with read-ahead: only actor replacement can return a grantless choice to its former app stop."""
    from ouroboros.server_control import panic_termination_requested
    from ouroboros.work_stop import app_stop_child_hold, continuation_refusal
    from supervisor.events_budget import _root_control_holds, _root_resume_state

    selector = _app_stop_retry_selector(row)
    selection = row.get("_resume_selection") or {}
    hold = selection.get("prior_app_stop")
    if (not selector or selector != selection.get("selected_by") or selector == actor
            or not isinstance(hold, dict) or panic_termination_requested()
            or continuation_refusal(row)
            or not app_stop_child_hold({**row, "_budget_pause_hold": hold}, _root(row))):
        return None
    try:
        state = _root_resume_state(queue, _root(row), _drive(queue, row), actor_id=actor)
        if (state["task"] and not state["latch"] and not _root_control_holds(state)
                and state["basis"] == {**selection["root_resume_basis"], "actor_id": actor}):
            return hold
    except Exception:
        log.debug("Prior app-stop hold cannot be confirmed for %s", _tid(row), exc_info=True)
    return None


def _root_resume(queue: Any, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Under Q: the root resume the launch passes its fence check (``_launch_attempt``'s own rule)."""
    from supervisor.events_budget import budget_fence_selected

    # A monetary latch hands over only an explicit selection against it (an
    # owner-resumed cold sleeper must start), never sleep readiness.
    root = _root(row)
    latch, resume = queue.BUDGET_ROOT_FENCES.get(root) or {}, row.get("_budget_pause_resume")
    selected = bool(_tid(row) != root and isinstance(resume, dict)
                    and (latch.get("cause") == "owner_pause" or budget_fence_selected(row, latch))
                    and resume.get("root_fence_id") == latch.get("fence_id"))
    return resume if not latch or selected else None


class _Children:
    """Under one Q hold, with folder holders supplied separately, the gates need only this root's
    subagents. Keep the actual metas, including waiting parents, for acting and depth checks."""

    def __init__(self, running):
        self.by_root = {}
        for meta in running:
            self.add(meta)

    def add(self, meta):
        row = meta.get("task") if isinstance(meta, dict) else None
        if isinstance(row, dict) and row.get("delegation_role") == "subagent":
            self.by_root.setdefault(str(row.get("root_task_id") or "").strip(), []).append(meta)

    def of(self, row):
        return self.by_root.get(str(row.get("root_task_id") or "").strip(), ())


def _collect(queue: Any, remaining: float, invalid_ids: set, limit: int,
             unseen: set, carried: Any = (), lane: str = LANE_PROJECT) -> Optional[tuple]:
    """Under Q: up to ``limit`` rows of ``lane`` the memory gates (then their few stat reads) admit, in queue order,
    beside what runs and what an earlier batch chose for growth (``carried``), and every row of ``lane`` it passes
    whose selection C2 must decide. Only the screened choices in ``_decide`` can hold a folder or child place.
    None when a malformed depth could not be terminalized."""
    from ouroboros.project_lease import lane_holders
    from supervisor.conversation_lane import resumes_on_lane

    wa = _assignment()
    picked: List[Dict[str, Any]] = []
    undecided: List[Dict[str, Any]] = []
    plans: Dict[int, Dict[str, Any]] = {}
    with queue._queue_lock:
        started = wa._started_projection()
        running = started + [{"task": row, "lane": lane} for row in carried]
        children = _Children(running)
        chosen = {_tid(row) for row in carried}
        holders = lane_holders(running, _pool().PENDING) if lane == LANE_PROJECT else {}
        index, memo, ancestry = None, {}, {}
        for row in list(_pool().PENDING):
            if len(picked) >= limit:
                break
            if id(row) not in unseen:
                continue
            unseen.remove(id(row))
            if resumes_on_lane(row) != (lane == LANE_CONVERSATION):
                continue  # the other lane's row: its own walk decides and repairs it
            if _repairable(row):
                index = _index(queue) if index is None else index
                if _app_stop_retry_selector(row) or not _kept(queue, row, index, memo):
                    undecided.append(row)
            if wa._candidate_ineligible(queue, row, remaining, children.of(row), selected=chosen,
                                        holders=holders, unresolved_invalid_id_set=invalid_ids, ancestry=ancestry):
                continue
            depth_error = _pool()._normalize_pending_task_depth(row)
            if depth_error:
                if not _pool()._terminalize_invalid_pending_depth(row, depth_error):
                    log.error("Assignment blocked: invalid task depth could not be terminalized for %s", row.get("id"))
                    return None
                _pool().PENDING[:] = [item for item in _pool().PENDING if item is not row]
                ancestry.clear()
                queue.persist_queue_snapshot(reason="invalid_task_depth")
                continue
            plans[id(row)] = {"root_resume": _root_resume(queue, row)}
            picked.append(row)
            chosen.add(_tid(row))
    return picked, undecided, plans


def _observe_lanes(queue: Any, remaining: float, invalid_ids: set, *, place: bool = True) -> None:
    """Off Q, before the chooser considers folders and only while a pooled row could start: re-observe live folder IDs
    and, when such a row may want a folder, who may still write one through a delegated run (``read_writers``).
    Without a ``place``, refresh the first waiting folder's aliases for display without walking the rest."""
    from ouroboros.project_lease import (
        folder_file_ids, folders_to_refresh, keep_file_ids, may_want_folder, moved_turn_room, read_writers, wait_folders,
    )
    from supervisor.conversation_lane import resumes_on_lane
    from supervisor.schedule_occurrence import contention

    wa = _assignment()
    with queue._queue_lock:
        pending = _pool().PENDING
        started = wa._started_projection()
        observed = list(folders_to_refresh(started, pending)) if place else []
        ancestry, children = {}, _Children(started)
        ready = (row for row in pending
                 if (observed or may_want_folder(row)) and not resumes_on_lane(row)
                 and not wa._candidate_ineligible(queue, row, remaining, children.of(row), holders={}, stat=False,
                                                  ancestry=ancestry, unresolved_invalid_id_set=invalid_ids))
        first = next(ready, None)  # None: no pooled row here could start
        wanted = first is not None and (may_want_folder(first) or any(map(may_want_folder, ready)))
        if wanted and not place:
            observed.append((first, wait_folders(first) or (moved_turn_room(first),)))
    if first is None:
        return
    for reading in read_writers(queue, keep=True).values() if wanted else ():
        if reading["error"] is not None and not contention(reading["error"]):
            _warn_once("Delegated writers unreadable (%s); work that wants a folder waits", reading["error"])
    file_ids = folder_file_ids(name for _, folders in observed for name in folders)
    with queue._queue_lock:
        for row, folders in observed:
            keep_file_ids(row, folders, file_ids)  # lane readers select by the row's current folder, never an old name


def _folder_answers(row: Dict[str, Any]) -> bool:
    """Whether the folder ``row``'s lane reads (``project_lease.lane_wait``) still answers for the room memory admitted
    it to: no admitted room row, an intent that keeps its own folder, that room's recorded folder, or the serving
    checkout body work edits in place, which no room changes. A move gives a queued row its new room at once
    (``mark_task_project``) and its folder facts only at the chooser's next look."""
    from ouroboros.project_lease import lane_folder, moved_turn_room, same_folder, serving_body

    project = (row.get("_project_admission") or {}).get("project")
    intent = (row.get("metadata") or {}).get("resource_intent") if isinstance(row.get("metadata"), dict) else None
    folder = lane_folder(row) or moved_turn_room(row)
    return (not isinstance(project, dict) or isinstance(intent, dict) and intent.get("kind") == "explicit_resource"
            or folder == serving_body() or same_folder(row, folder, str(project.get("working_dir") or "").strip()))


def lane_waits() -> Dict[str, Dict[str, Any]]:
    """Under Q: each queued row another tree keeps out of its folder's lane now, by task id, as
    ``project_lease.lane_wait`` names the holder. Who holds a lane is what the walk counts before it picks
    (RUNNING with its carriers, plus launches claimed); a returned turn takes no lane, a folder is said only while
    it answers for the row's admitted room (``_folder_answers``), and only a row the chooser's own memory gates
    would otherwise admit waits for its lane (``_candidate_ineligible`` without lanes or stat reads). Memory only,
    save what that gate itself pays on every pass (a deployment's hold resolves its required extensions' paths): the
    queue snapshot and the status census publish it, nothing stores it on a task; a display fact, so a failure says
    none (warned once per distinct error), never raises."""
    from ouroboros.project_lease import folder_projects, lane_holders, lane_wait
    from supervisor import queue
    from supervisor.conversation_lane import resumes_on_lane

    try:
        wa = _assignment()
        started, pending = wa._started_projection(), list(_pool().PENDING)
        holders = lane_holders(started, pending)
        projects = folder_projects(started + pending) if holders else {}
        children = _Children(started)
        waits, ancestry = {}, {}
        for row in pending if holders else ():
            wait = {} if resumes_on_lane(row) else lane_wait(row, holders, projects)
            if wait and _folder_answers(row) and not wa._candidate_ineligible(
                    queue, row, float("inf"), children.of(row), holders={}, stat=False, ancestry=ancestry):
                waits[_tid(row)] = wait
        return waits
    except Exception as error:
        _warn_once("Lane waits unavailable (%s); queued rows say no wait", error)
        return {}


def startable(rows: List[Dict[str, Any]]) -> bool:
    """Under Q: whether the chooser's memory gates would take one of these queued rows now, had it a place and memory
    for it. A claimed row counts, its worker is starting."""
    from ouroboros.project_lease import lane_holders
    from supervisor import queue

    if not rows:
        return False
    wa = _assignment()
    running, started = list(_pool().RUNNING.values()), wa._started_projection()
    holders = lane_holders(started, _pool().PENDING)
    children = _Children(started)
    ancestry = {}

    def taken(row: Dict[str, Any]) -> bool:  # a claimed row as its own launch rechecks it: beside RUNNING, never beside itself
        token = (row.get(wa._LAUNCH_CLAIM) or {}).get("token") or ""
        return not wa._candidate_ineligible(queue, row, float("inf"), running if token else children.of(row),
                                            holders=None if token else holders, stat=False, own_claim=token,
                                            ancestry=ancestry)

    return any(taken(row) for row in rows)


def _decide(queue: Any, rows: List[Dict[str, Any]], undecided: List[Dict[str, Any]], screened: Dict[str, Any],
            remaining: float, invalid_ids: set, carried: list, *,
            lane: str = LANE_PROJECT, idle=(), off_q=None) -> tuple:
    """Under Q: C2 for every undecided row, from step 2's read (an admission kept, a superseded selection repaired
    after the read-ahead is left); then the candidates still queued, still admitted by memory, unrefused by step 2
    and admitted by C2. An evolution without its campaign authority is cancelled, as the chooser cancelled it. A moved
    row's own resource step 2 read gives its folder lane first (``settle_resource``); one still unread waits. Each
    row's folders as step 2 read them spelled are kept on it first (``project_lease.keep_spellings``).
    Offer each choice to an idle worker before considering the next. Return uncovered and contended work:
    both count against later writers and child limits, but only a successful claim spends an idle slot."""
    from ouroboros import store_hot_facts
    from ouroboros.project_lease import (
        add_chosen_root,
        keep_file_ids,
        keep_spellings,
        lane_holders,
        wants_folder,
    )
    from ouroboros.project_placement import pending_resource, settle_resource
    from supervisor.events_budget import budget_resume_dispatch_allowed

    wa = _assignment()
    live, stale = {id(item) for item in _pool().PENDING}, {}
    for row in rows:
        if id(row) in live and id(row) in screened.get("spellings", {}):
            spelled = screened["spellings"][id(row)]
            keep_spellings(row, spelled)
            keep_file_ids(row, spelled, screened["file_ids"])
            if check := screened["workspace_checks"].get(id(row)):
                row["_placement_workspace_check"] = check
            else:
                row.pop("_placement_workspace_check", None)
        if id(row) in live and id(row) in screened.get("placements", {}):
            settle_resource(row, *screened["placements"][id(row)])
    index = _index(queue) if undecided or any(_carrier(row) for row in rows) else ({}, {})
    memo: Dict[tuple, str] = {}
    with store_hot_facts.serving(screened["facts"], strict=True):
        for row in undecided:
            actor = screened["actors"].get(id(row))
            if id(row) not in live or not _repairable(row):
                continue  # gone or held since
            _ADMITTED.pop(_tid(row), None)
            if actor is None or row.get("_resume_selection") is not screened["selections"].get(id(row)):
                continue  # an unread actor or changed selection waits, without reusing the old verdict
            unstopped = screened["retry_unstopped"][id(row)]
            narrowed = _narrow(queue, index, row, actor)
            verdict = budget_resume_dispatch_allowed(narrowed, row, actor_id=actor) if unstopped is True else unstopped
            if verdict is True:
                _ADMITTED[_tid(row)] = (_identity(queue, row, index, actor, memo), actor)
            elif verdict is False:
                prior = _app_stop_recheck(narrowed, row, actor) if unstopped is True else None
                stale[id(row)] = (row, prior)
    for row, prior in stale.values():
        _repair(queue, row, prior)

    running = wa._started_projection() + [{"task": row, "lane": lane} for row in carried]
    children = _Children(running)
    chosen = {_tid(row) for row in carried}
    holders, ancestry, admitted, contended = None, {}, [], []
    for row in rows:
        reason = screened["refused"].get(id(row), "")
        if id(row) not in live or id(row) in stale:
            continue
        if reason and reason != "deferred" and not reason.startswith("evolution_authority:"):
            continue
        if holders is None and lane == LANE_PROJECT and wants_folder(row):
            rebuild_on = set()
            holders = lane_holders(running, _pool().PENDING, rebuild_on=rebuild_on)
        if wa._candidate_ineligible(queue, row, remaining, children.of(row), selected=chosen, ancestry=ancestry,
                                    holders=holders or {}, unresolved_invalid_id_set=invalid_ids, stat=False):
            continue
        if reason.startswith("evolution_authority:"):
            if _pool()._cancel_unauthorized_evolution(row, reason.split(":", 1)[1]):
                _pool().PENDING[:] = [item for item in _pool().PENDING if item is not row]
                ancestry.clear()
                holders = None
                queue.persist_queue_snapshot(reason="evolution_authority_rejected")
            continue
        if pending_resource(row) is not None:
            continue
        if reason == "deferred":
            contended.append(row)  # even an unread selection keeps its place, without permission to launch
        elif _carrier(row) and not _kept(queue, row, index, memo):
            continue
        elif idle:
            deferred = set()
            before = len(_pool().PENDING)
            outcome = wa._claim_worker_launch(queue, row, idle[0], deferred=deferred, off_q=off_q)
            if outcome is False:
                if len(_pool().PENDING) != before:
                    live = {id(item) for item in _pool().PENDING}
                    holders = None
                    ancestry.clear()
                if id(row) not in live or _tid(row) not in deferred:
                    continue  # refusal releases the place to the very next candidate
                contended.append(row)
            else:
                if outcome is True:  # inline put; otherwise the admission lane owns the claim
                    wa._bind_running(queue, row, idle[0])
                idle.pop(0)
            holders = None  # a launch can rebind the folder or remove the row from PENDING
        else:
            admitted.append(row)
        chosen.add(_tid(row))
        running.append({"task": row, "lane": lane})
        children.add(running[-1])
        if holders is not None and not add_chosen_root(holders, row, rebuild_on):
            holders = None
    return admitted, contended


def _screen_window(queue, collected, limit, unseen, schedules, failed, min_batches):
    """Stop at the first opening. If the decision rejects it (e.g. a deferred writer took its folder),
    double the minimum batches before the next cut, keeping individual reads small.
    Only the first batch supplies C2 facts and actors for the whole window. Later batches check launch
    gates alone and cannot overwrite that snapshot. An unread actor cannot be an opening."""
    rows, undecided, plans = collected
    size = max(limit, _LOOKAHEAD)
    if len(rows) <= size:
        return (rows, undecided, _screen(queue, rows, undecided, plans, schedules, failed)), min_batches
    screened, opening = {}, False
    for start in range(0, len(rows), size):
        batch = rows[start:start + size]
        part = _screen(queue, batch, [] if start else undecided, plans, schedules, failed)
        # A busy launch store cannot turn an unreadable selection in another store into demand.
        for key, reason in part["refused"].items():
            if reason == "deferred" and screened.get("refused", {}).get(key) == "unreadable":
                part["refused"][key] = "unreadable"
        for key, values in part.items():
            screened.setdefault(key, {}).update(values)
        end = start + size
        if end >= len(rows):
            break
        opening = opening or any(id(row) not in screened["refused"] and (
            id(row) not in screened["selections"] or screened["actors"].get(id(row)) is not None)
            for row in batch)
        if opening and end >= min_batches * size:
            # C2 already screened the tail's selections. An unreadable actor rules its row out
            # for this walk; recollection could see only its busy launch store and reserve a place.
            unseen.update(id(row) for row in rows[end:] if screened["refused"].get(id(row)) != "unreadable")
            rows = rows[:end]
            min_batches *= 2
            break
    return (rows, undecided, screened), min_batches


def choose(queue: Any, remaining: float, invalid_ids: Any = (), *, limit: int = 1,
           offer_turn: Callable | None = None) -> Optional[List[Dict[str, Any]]]:
    """Preview up to ``limit`` project rows, or offer returned turns under the same Q hold that revalidated them.
    Offer the first turn before screening the tail. None if malformed depth could not be terminalized."""
    from supervisor.conversation_lane import resumes_on_lane
    from supervisor.queue import bindings_before_q

    invalid_ids = set(invalid_ids)
    lane = LANE_CONVERSATION if offer_turn else LANE_PROJECT
    with queue._queue_lock:
        unseen = {id(row) for row in _pool().PENDING if not offer_turn or resumes_on_lane(row)}
    if not unseen:
        return []
    if offer_turn:
        limit = len(unseen)
    with bindings_before_q(_pool().DRIVE_ROOT):  # the choice's one read of the task bindings, before Q (its walk's
        # placement reads under Q and the revalidation are served from it)
        if lane == LANE_PROJECT:
            _observe_lanes(queue, remaining, invalid_ids)
        chosen, carried, schedules, failed = [], [], {}, {}
        width = 1 if offer_turn else limit
        min_batches = 1
        while unseen and len(chosen) < limit:
            collected = _collect(queue, remaining, invalid_ids, width, unseen, carried, lane)
            if collected is None:
                return None
            if not collected[0] and not collected[1]:
                break
            active, on_miss = _screen_window(queue, collected, limit - len(chosen), unseen, schedules, failed, min_batches)
            with ExitStack() as off_q, queue._queue_lock:
                ready, busy = _decide(queue, *active, remaining, invalid_ids, carried, lane=lane)
                if offer_turn:
                    for row in ready:
                        offer_turn(row, off_q)
                else:
                    carried.extend(ready + busy)
            chosen.extend(ready)
            min_batches = 1 if ready else on_miss
            width *= 2
        return chosen[:limit]


def _capacity(queue: Any, reading: Any) -> Tuple[list, int, int]:
    """Under Q: the idle project workers this pass may hand rows to (within the owner's cap on acting tasks, when one
    is set), the booting slots, and how many rows growth may carry: booting slots and new starts, only while starts >
    0. A probe asks about one new start. Admission already discounts idle slots and boots from the cap."""
    from supervisor.pool_admission import PROBE
    from supervisor.worker_pool_lifecycle import acting_room, admissible_starts, idle_project_slots, usable_booting

    idle, room = idle_project_slots(), acting_room()
    idle = idle if room is None else idle[:room]
    booting = usable_booting()
    starts = admissible_starts(PROBE if reading is None else reading)
    return idle, booting, booting + starts if starts else 0


def run_pass(queue: Any, remaining: float, invalid_ids: Any) -> Optional[Tuple[Callable[[], int], Any]]:
    """One assignment pass over free capacity: reuse every idle worker, count what growth may carry. Returns the demand
    ``reconcile_worker_capacity`` grows on (a callable it reads under Q) with the pass's reading of the machine (None
    when it read none), or None when the pass was blocked.

    The machine is read at most once a pass, outside Q, and only when the walk chose more work than the idle and
    booting processes carry (the probe row): a pass whose work fits reads nothing. The reading then sizes growth, and
    further batches collect what the starts it admitted may carry."""
    from supervisor import pool_admission
    from supervisor.worker_pool_lifecycle import admissible_starts

    wa = _assignment()
    invalid_ids = set(invalid_ids)
    reading = None
    with queue._queue_lock:
        idle, booting, growth_room = _capacity(queue, reading)
        unseen = {id(row) for row in _pool().PENDING}
        if place := bool(unseen and (idle or growth_room)):
            _forget(_pool().PENDING)
    if not place:  # nothing to reuse and nothing to start: no choice is made
        if unseen:
            _observe_lanes(queue, remaining, invalid_ids, place=False)
        return (lambda: 0), None
    from supervisor.queue import bindings_before_q

    with bindings_before_q(_pool().DRIVE_ROOT):  # the pass's one read of the task bindings, before Q, once it has
        # capacity: the walk's placement reads under Q, the decisions and the launches are served from it
        wanted: List[Dict[str, Any]] = []
        contended = []
        _observe_lanes(queue, remaining, invalid_ids)
        schedules, failed = {}, {}
        width, min_batches = 1, 1
        while True:
            with queue._queue_lock:
                idle, booting, growth_room = _capacity(queue, reading)
            if idle and wanted:  # a boot opened: offer it the earlier rows with all checks afresh
                unseen.update(map(id, wanted))
                wanted.clear()
            demand = len(wanted) + len(contended)
            if reading is None and not idle and growth_room and demand > booting:
                sample = pool_admission.read()
                with queue._queue_lock:
                    reading = replace(sample, initial_starts=admissible_starts(sample))
                continue
            limit = len(idle) + max(0, growth_room - demand)
            if not unseen or not limit:
                break
            carried = contended + wanted
            collected = _collect(queue, remaining, invalid_ids, max(limit, width), unseen, carried)
            if collected is None:
                return None
            if not collected[0] and not collected[1]:
                break
            active, on_miss = _screen_window(queue, collected, limit, unseen, schedules, failed, min_batches)
            with ExitStack() as off_q, queue._queue_lock:
                idle = [] if wanted else _capacity(queue, reading)[0]
                available = len(idle)
                ready, busy = _decide(queue, *active, remaining, invalid_ids, carried, idle=idle, off_q=off_q)
                contended.extend(busy)
                if growth_room:
                    wanted.extend(ready)
            min_batches = 1 if ready or len(idle) < available else on_miss
            width = 1 if ready else 2 * max(limit, width)

        # Contended claims retain ready workers. Extra rows seen by lookahead cannot buy capacity.
        capacity = len(idle) + growth_room
        wanted.extend(contended)

        def residual() -> int:
            """Under Q: the chosen rows no idle worker took that are still queued and unclaimed (growth's demand)."""
            live = {id(item) for item in _pool().PENDING}
            still_wanted = sum(1 for row in wanted if id(row) in live and not row.get(wa._LAUNCH_CLAIM)
                               and _pool().repo_writer_task_allowed(row))
            return min(still_wanted, capacity)

        return residual, reading


def resume_read(queue: Any, row: Dict[str, Any], *, cancel_guard=None) -> Optional[tuple]:
    """Read C2 for a put. The app-stop door holds the addressed Stop projections through the put, never waiting for Q."""
    from ouroboros import store_hot_facts

    if not _carrier(row):
        return None
    controls = _json(_controls(row)) if cancel_guard is not None else ""
    version = store_hot_facts.CONTROL_WRITES[0]
    drives = _drives(queue)
    if cancel_guard is not None:
        from ouroboros.store import acquisition_budget
        from supervisor.followup_policy import launch_cancel_guard

        selector = _app_stop_retry_selector(row)
        drive = _drive(queue, row)
        roots = {pathlib.Path(p).resolve() for p in (queue.DRIVE_ROOT, drive, drives.get(selector) or drive)}
        for root in sorted(roots):
            cancel_guard.enter_context(launch_cancel_guard(root))
        cancel_guard.enter_context(acquisition_budget(0))
    try:
        actor, requests = _actor_reads(queue, row, drives)
    except Exception:
        log.debug("Retry lineage of %s unreadable at the put", _root(row), exc_info=True)
        return None
    if actor is None or cancel_guard is not None and actor != selector:
        return None  # the chooser repairs the obsolete choice; a new actor needs its own selection
    facts = store_hot_facts.read_ahead(requests)
    return ((actor, facts, (controls, version) if cancel_guard is not None else None)
            if _retry_selection_unstopped(queue, row, actor, drives, facts, {}) is True else None)


def resume_admits(queue: Any, row: Dict[str, Any], read: Optional[tuple]) -> bool:
    """Under Q at the put: C2 from ``resume_read``'s facts; a row without a selection passes, one read without fails.
    A refusal forgets the chooser's kept admission: the put saw a write its identity cannot see (another process's),
    so the next pass decides C2 from a full read and repairs the selection instead of choosing it again."""
    from ouroboros import store_hot_facts
    from supervisor.events_budget import budget_resume_dispatch_allowed

    if not _carrier(row):
        return True
    admitted = False
    if read is not None and (read[2] is None or read[2] == (_json(_controls(row)), store_hot_facts.CONTROL_WRITES[0])):
        with store_hot_facts.serving(read[1], strict=True):
            admitted = budget_resume_dispatch_allowed(queue, row, actor_id=read[0]) is True
    if not admitted:
        _ADMITTED.pop(_tid(row), None)
    return admitted
