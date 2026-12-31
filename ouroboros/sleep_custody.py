"""External work retained by the body during one exact cold park: a model-chosen
sleep, or a technical park on an unreadable authority (reason ``authority``).

The existing pause document owns the request and receipt. The runtime accepts
exact run identities before the actor releases its process; its identity is
provenance, not a lease or a Resume grant. Discovery uses current actor/queue
carriers, never task history. Notifications are optional hints. A sleep binds
its sleep identity and may wake; an authority park binds by its pause identity
alone and returns once that authority reads again, or by an explicit Resume.
A started review panel's run keeps its own controller and is not transferred.
A warm sleep saved only as its worker stopped asked for no receipt: an explicit
Resume proves the runs it returns to (``observe_warm_return``).
"""
from __future__ import annotations

import copy
import logging
import pathlib
import time
from typing import Any

log = logging.getLogger(__name__)


RETAINED_REASONS = frozenset({"sleep", "authority"})


def _binding(task_id: str, row: dict) -> dict:
    binding = {"task_id": str(task_id), **{key: row.get(key) for key in (
        "pause_id", "pause_generation", "task_attempt", "source_ref", "root_task_id", "project_id")}}
    if row.get("reason") == "authority":
        return {**binding, "reason": "authority"}  # no sleep identity is invented
    return {**binding, "sleep_id": str((row.get("sleep") or {}).get("sleep_id") or "")}


def accepted_receipt(task_id: str, row: dict) -> dict:
    """Logical receipt only; callers separately check current controls/runtime."""
    receipt = row.get("external_custody") or {}
    binding = _binding(task_id, row)
    required = ("pause_id", "task_attempt", "source_ref") + (("sleep_id",) if row.get("reason") == "sleep" else ())
    if (row.get("reason") not in RETAINED_REASONS or row.get("state") not in {"pausing", "paused", "resume_granted"}
            or not isinstance(receipt, dict) or receipt.get("state") != "accepted" or receipt.get("binding") != binding
            or not all(binding.get(k) for k in required)):
        return {}
    return receipt


def transferable_pairs(root: Any, task_id: str, *, panel_keeps_reviews: bool = False) -> list[list[str]]:
    """The exact task's bound ordinary runs; unknown starts remain blockers. A sleep refuses
    to leave a panel run behind; an authority park leaves it with its panel's controller."""
    from ouroboros.delegate_custody_current import task_snapshot
    from ouroboros.delegate_registration_policy import review_owned_source

    view = task_snapshot(root, task_id)
    if view["pending"]:
        raise ValueError("unbound external invocation cannot transfer to cold custody")
    pairs = []
    for run in view["runs"].values():
        if run.settled or (panel_keeps_reviews and review_owned_source(run.source)):
            continue
        if not run.run_id or not run.invocation_id or review_owned_source(run.source):
            raise ValueError("external run has no transferable ordinary owner binding")
        pairs.append([str(run.run_id), str(run.invocation_id)])
    return sorted(pairs)


def custody_project(ctx: Any) -> str:
    """The Project a pause of this task records (``budget_pause``), which decides whether its accepted custody keeps
    the tree's folder lane (``request_fields``): the sleep's arming answer reads the same fact. An exact return
    with accepted folder custody may be speaking in a new room while it still executes in the old one."""
    return str(getattr(ctx, "_retained_execution_project_id", "") or getattr(ctx, "project_id", "")
               or (getattr(ctx, "task_metadata", None) or {}).get("project_id") or "")


def request_fields(ctx: Any, row: dict) -> dict:
    """Open custody of work with a Project keeps its tree's folder lane whatever a run may write
    (``project_lease.lane_holders``)."""
    from ouroboros.delegate_custody import custody_root

    pairs = transferable_pairs(custody_root(ctx), str(ctx.task_id), panel_keeps_reviews=row.get("reason") == "authority")
    if not pairs:
        return {}
    return {"state": "requested", "binding": _binding(str(ctx.task_id), row), "runs": pairs,
            "retains_project_lane": bool(row.get("project_id")), "requested_at": time.time()}


def seen_interactions(ctx: Any, pairs: Any = None) -> dict:
    """Notification exposure carried by the actor, never question consumption."""
    remembered = dict(getattr(ctx, "_sleep_interaction_seen", None) or {})
    # Old transcripts lacking this map may receive one extra notification;
    # a latest-run supervision ACK alone proves no question was in this view.
    ids = remembered if pairs is None else (run_id for run_id, _invocation_id in pairs)
    return {run_id: sorted(set(remembered.get(run_id) or ())) for run_id in ids}


def record_question_notice(ctx: Any, external: list) -> None:
    """Called only after this actor's question-source notice reaches its transcript."""
    seen = seen_interactions(ctx)
    for run in external:
        if not isinstance(run, dict):
            continue
        rid = str(run.get("run_id") or "")
        if rid and not run.get("review_owned") and run.get("interaction_source"):
            seen[rid] = sorted(set(seen.get(rid) or ()) | set(run.get("pending_interaction_ids") or ()))
    ctx._sleep_interaction_seen = seen


def _replace(root: Any, task_id: str, expected: dict, replacement: dict) -> dict:
    """One conditional writer for acceptance AND withdrawal; neither can win late."""
    from ouroboros.budget_pause import BudgetPauseSuperseded
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, require_writable_task_result_schema
    from ouroboros.task_store import patch_document

    def update(current):
        require_writable_task_result_schema(current)
        if current.get("status") in _TRULY_TERMINAL_STATUSES or current.get("budget_pause") != expected:
            raise BudgetPauseSuperseded("cold custody request changed")
        updated = {**current, "budget_pause": replacement}
        if replacement.get("state") == "abandoned":
            updated.pop("park_task", None)
        return updated

    patch_document(root, task_id, update)
    return replacement


def confirm_release(ctx: Any, prepared: dict, seed: dict, *, control: Any) -> dict | None:
    """Save, then wait for the body; awake return requires a proved withdrawal.

    Confirmation expiry is transport uncertainty, never proof the host died.
    A lost withdrawal keeps the interruptible hold and observes the winner.
    """
    from ouroboros.budget_pause import budget_pause_row, end_dispatch_fence, _HOLD_POLL_SEC
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.routing_wait import _confirm_wait_sec

    root, tid = pathlib.Path(ctx.budget_drive_root or ctx.drive_root), str(ctx.task_id)
    current = budget_pause_row(root, tid)
    if current == seed:
        current = _replace(root, tid, seed, prepared)
    deadline = time.monotonic() + _confirm_wait_sec(None)
    while True:
        reason = control(ctx)
        if reason:
            raise ModelWaitInterrupted(reason)
        current = budget_pause_row(root, tid)
        if _binding(tid, current) != _binding(tid, prepared):
            from ouroboros.budget_pause import BudgetPauseSuperseded
            raise BudgetPauseSuperseded("cold sleep source/attempt changed during transfer")
        if accepted_receipt(tid, current) and current.get("reason") == "authority":
            # A member-only technical park: its own producers already settled, and the
            # owner's Pause reaches these runs through the accepted receipt afterwards.
            return current
        if accepted_receipt(tid, current):
            from ouroboros.model_sleep import cold_blockers
            from ouroboros.owner_pause import member_fence
            fence = member_fence(ctx)
            if fence.get("state") == "unknown":
                time.sleep(_HOLD_POLL_SEC)
                continue
            if fence:
                try:
                    _replace(root, tid, current, {**current, "state": "abandoned",
                        "abandon_reason": "owner_pause_before_cold_release", "abandoned_at": time.time()})
                except Exception:
                    time.sleep(_HOLD_POLL_SEC)
                    continue
                end_dispatch_fence(tid)
                ctx._budget_pausing, ctx._model_sleep = False, None
                return None  # the independent owner fence remains closed
            blockers = cold_blockers(ctx, transferred=current["external_custody"]["runs"])
            if blockers:
                # Acceptance cannot certify a newly appeared local/unknown writer.
                from ouroboros.budget_pause import ColdSleepWritersUnsettled
                raise ColdSleepWritersUnsettled(f"cold release still has local custody: {blockers}")
            return current
        transfer = current.get("external_custody") or {}
        if transfer.get("state") == "refused" or time.monotonic() >= deadline:
            if current.get("state") == "pausing" and transfer.get("state") in {"requested", "refused"}:
                why = str(transfer.get("reason") or "cold_custody_confirmation_unconfirmed")
                try:
                    _replace(root, tid, current, {**current, "state": "abandoned", "abandon_reason": why,
                                                  "abandoned_at": time.time()})
                except Exception:
                    log.debug("Cold withdrawal unconfirmed; retain the hold", exc_info=True)
                else:
                    end_dispatch_fence(tid)
                    ctx._budget_pausing, ctx._model_sleep = False, None
                    return None
        time.sleep(_HOLD_POLL_SEC)


def _runtime(root: Any):
    from ouroboros.delegate_collection import body_runtime
    return body_runtime(root)


def accepted_owner_ids(q: Any = None, *, direct: Any = ()) -> set[str]:
    """Passive orphan exclusion from exact current carriers, cold or already granted; it authorizes nothing.

    A persisted accepted locator remains a keeper when a canonical read or the
    current runtime is unavailable. Rebinding and granting have their own strict
    reads; this frequent liveness reader neither writes nor opens transport.
    """
    if q is None:
        from supervisor import queue as q
    with q._queue_lock:
        tasks = [dict(t) for t in q.PENDING]
        tasks.extend(dict(meta.get("task") or {}) for meta in q.RUNNING.values())
    tasks.extend(dict(t) for t in direct if isinstance(t, dict))
    return {str(t["id"]) for t in tasks if t.get("id") and carrier_keeps_custody(t)}


def reconcile(q: Any = None, *, direct: Any = (), runtime: Any = None, stop_requested: Any = None) -> set[str]:
    """Off-loop acceptance/rebinding hook. Return exact retained semantic owners.

    Call on startup before orphan handling and on the body's ordinary pass.
    ``direct`` contains current direct actors' task records; RUNNING requests
    are discovered even before the park event exists or when its hint is lost.
    One read per addressed store selects the rows carrying a saved request or
    receipt, so a pass costs what those rows cost, not one read per live actor.
    """
    from ouroboros.budget_pause import BudgetPauseSuperseded
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.store_hot_facts import cold_custody_rows

    if q is None:
        from supervisor import queue as q
    with q._queue_lock:
        tasks = [dict(meta.get("task") or {}) for meta in q.RUNNING.values()]
        tasks.extend(dict(t) for t in q.PENDING if carrier_keeps_custody(t))
    tasks.extend(dict(t) for t in direct if isinstance(t, dict))
    # An unreadable current row must not turn an accepted parked owner into an
    # orphan. The canonical read still gates acceptance and every return grant.
    retained = {str(t["id"]) for t in tasks if t.get("id") and carrier_keeps_custody(t)}
    by_store: dict = {}
    for task in tasks:
        if task.get("id"):
            by_store.setdefault(pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT), set()).add(str(task["id"]))
    for root, ids in by_store.items():
        if stop_requested is not None and stop_requested():
            break
        try:
            rows = cold_custody_rows(root, ids)
        except Exception:
            log.warning("Cold custody observation unavailable for %s; no acceptance inferred", root, exc_info=True)
            continue
        for tid, row in rows.items():
            if stop_requested is not None and stop_requested():
                break
            try:
                transfer = row.get("external_custody") or {}
                accepted = accepted_receipt(tid, row)
                if not accepted and not (row.get("reason") in RETAINED_REASONS and row.get("state") == "pausing"
                                         and transfer.get("state") == "requested"):
                    continue
                if transfer.get("binding") != _binding(tid, row) or not row.get("source_ref"):
                    continue
                if accepted:
                    retained.add(tid)
                else:
                    read_actor_source_bytes(root, tid, row["source_ref"])
                owner = runtime if runtime is not None else _runtime(root)
                ready = owner is not None and owner.ensure_runs(transfer["runs"], task_id=tid)
                if accepted:
                    # An unavailable caretaker is not anonymous owner loss. Return
                    # separately requires current runtime responsibility.
                    retained.add(tid)
                    continue
                if stop_requested is not None and stop_requested():
                    continue
                if not ready:
                    _replace(root, tid, row, {**row, "external_custody": {
                        **transfer, "state": "refused", "reason": "body_custody_unavailable"}})
                    continue
                from ouroboros.owner_pause import member_fence
                from ouroboros.cancel_intents import cancel_pending
                from types import SimpleNamespace
                # Authority custody preserves already-admitted runs; it grants no execution.
                # The owner's fence still gates Resume and reaches these runs through this
                # receipt. Sleep retains its stricter execution-fence prerequisite.
                if cancel_pending(root, tid) or (row.get("reason") != "authority" and member_fence(
                        SimpleNamespace(task_id=tid, root_task_id=row.get("root_task_id") or tid,
                                        budget_drive_root=str(root)))):
                    continue
                receipt = {**transfer, "state": "accepted", "accepted_at": time.time(),
                           "runtime": owner.identity()}
                _replace(root, tid, row, {**row, "external_custody": receipt})
                retained.add(tid)
            except BudgetPauseSuperseded:
                continue
            except Exception:
                log.warning("Cold custody observation unavailable for %s; no acceptance inferred", tid, exc_info=True)
    return retained


def observe_return(root: Any, task_id: str, external: dict) -> dict:
    """Off-Q current physical responsibility for a logically accepted sleep."""
    from ouroboros.budget_pause import budget_pause_row

    row = budget_pause_row(root, task_id)
    receipt = accepted_receipt(task_id, row)
    if not receipt or external.get("custody_read") != "ok":
        return {}
    pairs = {tuple(pair) for pair in receipt["runs"]}
    panel_kept = row.get("reason") == "authority"  # a started panel's run is its controller's, not returned
    if any((str(run.get("run_id") or ""), str(run.get("invocation_id") or "")) not in pairs
           for run in external.get("runs") or [] if not (panel_kept and run.get("review_owned"))):
        return {}
    runtime = _runtime(root)
    if runtime is None or not runtime.ensure_runs(receipt["runs"], task_id=task_id):
        return {}
    return {"binding": receipt["binding"], "active": True, "runs": receipt["runs"]}


def _warm_binding(task_id: str, row: dict) -> dict:
    """What a warm sleep saved only as its worker stopped can prove: that save names no tree and no Project."""
    return {**_binding(task_id, {**row, "root_task_id": None, "project_id": None}), "warm": True}


def recorded_authority(root: Any, task: dict, result: dict) -> tuple[dict, str]:
    """The contract this attempt's worker bound its delegated starts by, and the digest each of those starts recorded.

    Only the worker prepares a turn's files, its opening words and a predecessor's authority: these come from the
    contract it saved at its start, when that record names this same attempt. Every permission, folder and limit stays
    the queued row's own, so a change of one of them since is another authority.
    """
    from types import SimpleNamespace

    from ouroboros.consciousness_authority import apply_consciousness_authority
    from ouroboros.contracts.task_contract import attach_task_contract
    from ouroboros.delegate_recovery import authority_fingerprint_from_context
    from ouroboros.presence_message_facts import with_told_objective
    from ouroboros.task_results import load_task_result

    author, task_id = attach_task_contract(apply_consciousness_authority(copy.deepcopy(task))), str(task["id"])
    drive = pathlib.Path(task.get("drive_root") or root)  # where its worker ran: the full record of its start is there
    record = result if drive == pathlib.Path(root) else load_task_result(drive, task_id, strict=True) or {}
    contract, prepared = author["task_contract"], record.get("task_contract")
    if isinstance(prepared, dict) and int(record.get("task_attempt") or 1) == int(task.get("_attempt") or 1):
        for key in ("objective", "attachment_manifest", "attachment_manifest_ref", "predecessor_authority"):
            contract.pop(key, None)
            if key in prepared:
                contract[key] = copy.deepcopy(prepared[key])
    with_told_objective(author)  # in place; an objective already told stays as it is
    told = {**author["metadata"], **{key: value for key, value in author.items() if value not in (None, "")}}
    return contract, authority_fingerprint_from_context(
        SimpleNamespace(task_id=task_id, drive_root=str(drive), task_metadata=told))


def observe_warm_return(root: Any, task: dict, external: dict, open_runs: Any) -> dict:
    """The same, for one explicit Resume of a warm sleep saved only as its worker stopped.

    No receipt names its runs, so each one this Resume found open (``open_runs``: the rows of that same read) must be
    this attempt's own, started or adopted by it under the authority its worker recorded. An unknown start, a standing
    fault such as a stop nobody confirmed, a panel's run or another authority returns none of them. A review that
    cannot change the work is left to its controller. My human's Restart and a Panic end delegated runs: they give
    none back live.
    """
    from ouroboros.budget_pause import saved_budget_pause
    from ouroboros.delegate_recovery import _read
    from ouroboros.external_runs import EXTERNAL_STOP_UNKNOWN
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import current_stop, retained_warm_sleep

    task_id, stop = str(task.get("id") or ""), current_stop(task)
    held = [run for run in external["runs"] if run["independent_review"] is not True]
    if not held or stop.get("cause") == "panic" or stop.get("door") == "owner_restart":
        return {}
    result = load_task_result(root, task_id, strict=True) or {}
    row = saved_budget_pause(result)
    if row.get("external_custody") or not retained_warm_sleep(row, result.get("owner_wait")):
        return {}
    attempt, handoff = int(row.get("task_attempt") or 1), _read(root, task_id)
    adopted = {name for holder in handoff.get("holders") or [] if holder.get("status") == "adopted"
               for name in (holder.get("run_id"), holder.get("pending_invocation_id"))
               if name} if int(handoff.get("new_attempt") or 0) == attempt else set()
    contract, authority = recorded_authority(root, task, result)
    bound = {(run.run_id, run.invocation_id): run for run in open_runs}
    for item in held:
        run = bound.get((item["run_id"], item["invocation_id"]))
        # A sweep that could not read its engine once says nothing about the run, and no later read clears that note.
        # It yields to a standing fault. An older build's note has no such mark: it may have replaced one.
        fault = {} if run is None else run.containment_fault
        if (run is None or run.review_owned or item["state"] == EXTERNAL_STOP_UNKNOWN
                or fault and (fault.get("reason"), fault.get("yields")) != ("reconcile_unreadable", True)
                or run.authority_fingerprint != authority
                or not (run.selected_subagent_id and run.config_fingerprint and run.work_order_fingerprint)
                or (int(run.request_event.get("task_attempt") or 1) != attempt
                    and adopted.isdisjoint((run.run_id, run.invocation_id)))):
            return {}
    pairs = [[item["run_id"], item["invocation_id"]] for item in held]
    runtime = _runtime(root)
    if runtime is None or not runtime.ensure_runs(pairs, task_id=task_id):
        return {}
    external["author_contract"] = contract  # this Resume's own fact, for its dispatch (``supervisor.budget_resume``)
    return {"binding": _warm_binding(task_id, row), "active": True, "runs": pairs}


def return_allowed(task_id: str, row: dict, external: dict) -> bool:
    from ouroboros.work_stop import saved_warm_sleep

    receipt, observed = accepted_receipt(task_id, row), external.get("body_custody") or {}
    if not row.get("external_custody") and saved_warm_sleep(row):  # only this Resume's own observation answers
        receipt = {"binding": _warm_binding(task_id, row), "runs": observed.get("runs") or []}
    proved = {tuple(pair) for pair in receipt.get("runs") or []}
    return bool(receipt and observed.get("active") and observed.get("binding") == receipt["binding"]
                and observed.get("runs") == receipt.get("runs") and external.get("custody_read") == "ok"
                and all((str(run.get("run_id") or ""), str(run.get("invocation_id") or "")) in proved
                        for run in external.get("runs") or []))


def carrier_receipt(task: dict) -> dict:
    """Pure queue projection, qualified when the exact pause is installed/restored."""
    marker = task.get("_budget_pause") or (task.get("_budget_pause_resume") or {}).get("pause") or {}
    checkpoint = marker.get("checkpoint") or {}
    row = {**checkpoint, "reason": marker.get("reason"), "state": "paused", "sleep": marker.get("sleep"),
           "root_task_id": marker.get("root_task_id"), "project_id": task.get("project_id") or "",
           "external_custody": marker.get("external_custody")}
    return accepted_receipt(str(task.get("id") or ""), row)


def carrier_keeps_custody(task: dict, *, project_lane: bool = False) -> bool:
    """Passive retention, not dispatch: a grant also carries its verified body observation of the exact pause.

    If its other copy of the receipt is unreadable, keep the owner and its current lane; never substitute this
    observation for the strict marker and durable grant checks that authorize an execution.
    """
    if receipt := carrier_receipt(task):
        return not project_lane or receipt.get("retains_project_lane") is True
    if project_lane and not task.get("project_id"):
        return False
    handoff = task.get("_budget_pause_resume") or {}
    marker = handoff.get("pause") or {}
    external = handoff.get("external_runs") or {}
    observed = external.get("body_custody") or {}
    tid = str(task.get("id") or "")
    row = {**handoff, "reason": marker.get("reason"), "sleep": marker.get("sleep"),
           "root_task_id": str(task.get("root_task_id") or tid), "project_id": task.get("project_id") or ""}
    binding, held = _binding(tid, row), observed.get("binding")
    return bool(tid and handoff.get("grant_id") and binding["pause_id"] and binding["source_ref"]
                and binding["task_attempt"] == task.get("_attempt") and binding["task_attempt"]
                and marker.get("reason") in RETAINED_REASONS and external.get("custody_read") == "ok"
                and observed.get("active") is True and observed.get("runs")
                and (held == binding or not project_lane and held == _warm_binding(tid, row)))


def returns_warm(task: dict) -> bool:
    """A granted warm return: its runs were proved against the work as it stopped, so until this execution ends no move
    replaces that work's folder or contract. It holds its lane as an ordinary sleeper does, without a receipt."""
    observed = ((task.get("_budget_pause_resume") or {}).get("external_runs") or {}).get("body_custody") or {}
    return (observed.get("binding") or {}).get("warm") is True and carrier_keeps_custody(task)


def remember_execution_project(ctx: Any, task: dict) -> None:
    """At worker context setup, pin only a proved retained scope; grant consumption clears its handoff, not its folder."""
    if task.get("_budget_pause_resume") and task.get("project_id") and carrier_receipt(task).get("retains_project_lane"):
        ctx._retained_execution_project_id = task["project_id"]
