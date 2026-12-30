"""Explicit Resume of an answered tree: release its stop, select no child implicitly."""

import copy
import pathlib
import time
import uuid

from ouroboros.control_actor import observed_control_stop, resume_author
from ouroboros.utils import utc_now_iso
from ouroboros.work_stop import release_refusal


def settle_resume_claims(root, tree, fence):
    """Off Q, an addressed owner Resume may settle returned claims of its own closed Pause.

    This is never a create, daemon launch, accepted-risk choice or change of fence. Recheck via
    custody and then let the existing Resume census and grant read the result themselves.
    """
    from contextlib import suppress

    from ouroboros.claudexor_daemon import read_owned_gateway
    from ouroboros.control_actor import owner_door_bound
    from ouroboros.delegate_custody import invocation_record
    from ouroboros.delegate_custody_current import tree_unbound_starts
    from ouroboros.delegate_engine_claims import opted_in, settle_saved
    from ouroboros.cancel_intents import cancel_pending
    from ouroboros.execution_domain import run_gateway
    from ouroboros.installation_stop import installation_panic
    from ouroboros.owner_pause import fence_closed, read_fence

    if not fence_closed(fence) or owner_door_bound().get("door") != "api_task_resume":
        return
    try:
        if installation_panic(root) or cancel_pending(root, tree, strict=True) or read_fence(root, tree) != fence:
            return
        keys = tree_unbound_starts(root, tree)
    except Exception:
        return  # The ordinary grant still performs its own typed custody read.
    for key in keys:
        with suppress(Exception):
            if installation_panic(root) or read_fence(root, tree) != fence:
                break
            row = invocation_record(root, key) or {}
            if ((row.get("root_task_id") or row.get("task_id")) != tree or not opted_in(row)
                    or row.get("state") != "pending" or cancel_pending(root, row["task_id"], strict=True)):
                continue
            with run_gateway(row, read_owned_gateway, attach=False) as gateway:
                gateway.handshake()
                settle_saved(root, gateway, {**row, "invocation_id": key}, resume_fence=fence)


def observe_resume_task_runs(root, task_id, *, task, tree, fence, **kwargs):
    from ouroboros.budget_pause import observe_task_runs
    from ouroboros.owner_pause import fence_closed
    from ouroboros.sleep_custody import observe_warm_return

    if task_id == tree:  # a child door is not a grant over its siblings
        settle_resume_claims(root, tree, fence)
    external = observe_task_runs(root, task_id, **kwargs)
    # A closed Pause waits for the runs it stopped; an automatic wake never comes through this door.
    if not fence_closed(fence) and (body := observe_warm_return(root, task, external)):
        external["body_custody"] = body
    return external


def resume_writers(q, tree, *, drive_root, owner_pause_fence_id, gaps, selected=None):
    from ouroboros.owner_pause import read_fence
    from supervisor.continuation_admission import action_writers

    fence = read_fence(drive_root, tree)
    if selected in (None, tree) and fence.get("fence_id") == owner_pause_fence_id:
        settle_resume_claims(drive_root, tree, fence)
    return action_writers(q, tree, drive_root=drive_root, owner_pause_fence_id=owner_pause_fence_id, gaps=gaps)


def resume_terminal_tree(task_id: str, *, gaps: list | None = None, asked: dict | None = None) -> dict | None:
    """``gaps`` receives the damaged rows this Resume's tree census ties to no tree; ``asked``: see ``later_pause``."""
    from ouroboros.delegate_resume import decisions_in_use, names_start
    from ouroboros.owner_pause import (
        FENCE_RELEASED, fence_closed, later_pause, launch_lock, read_fence, same_pause, set_fence_state)
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result
    from supervisor import queue as q
    from supervisor.budget_resume import _late_phase_refusal
    from supervisor.events_budget import _root_resume_state, hold_root_resume_descendants
    from supervisor.owner_pause_control import complete_owner_pause_latch, warm_paused_member

    root = pathlib.Path(q.DRIVE_ROOT)
    try:
        row = load_task_result(root, task_id, strict=True) or {}
        fence = read_fence(root, task_id) if row else {}
    except Exception:
        return {"ok": False, "error": "pause_record_unreadable"}
    if row.get("status") not in _TRULY_TERMINAL_STATUSES:
        return None
    with q._queue_lock:
        children = [task for task in [*q.PENDING, *(m.get("task") or {} for m in q.RUNNING.values())]
                    if str(task.get("root_task_id") or "") == task_id and task.get("id") != task_id]
    if not children:
        return None  # the existing late-phase door still owns review-only work
    if not fence_closed(fence):
        if names_start():
            return {"ok": False, "error": "selection_authority_changed"}
        if (fence.get("resume_grant") or {}).get("tree_only"):
            with q._queue_lock:
                latch = q.BUDGET_ROOT_FENCES.get(task_id)
                if not latch:
                    return {"ok": True, "task_id": task_id, "tree_only": True, "owner_pause_released": True}
                if latch.get("fence_id") != fence.get("fence_id"):
                    return {"ok": False, "error": "selection_authority_changed"}
            # Older builds could release this fence without publishing Q. Finish
            # that same tree Resume rather than acknowledging an unusable grant.
        else:
            return None
    if refusal := later_pause(asked, root, task_id, fence) or release_refusal(observed_control_stop(
            root, row, budget=q.BUDGET_ROOT_FENCES, owner=fence), resume_author()):
        return refusal
    if refusal := _late_phase_refusal(q, root, task_id, row, fence, gaps=gaps):
        return refusal
    with q._queue_lock:
        state = _root_resume_state(q, task_id, root)
        before = [(task, copy.deepcopy(task)) for task in q.PENDING
                  if str(task.get("root_task_id") or "") == task_id]
        prior_latch = copy.deepcopy(q.BUDGET_ROOT_FENCES.get(task_id))

        def rollback():
            for task, prior in before:
                task.clear()
                task.update(prior)
            if prior_latch is None:
                q.BUDGET_ROOT_FENCES.pop(task_id, None)
            else:
                q.BUDGET_ROOT_FENCES[task_id] = prior_latch

        grant = {"by": resume_author(), "grant_id": uuid.uuid4().hex, "granted_at": utc_now_iso(),
                 "granted_at_ts": time.time(), "authority": "explicit_resume", "selected_by": "owner",
                 "generation": int(fence.get("generation") or 0), "root_resume_basis": state["basis"],
                 "tree_only": True, **({"accepted_start_risks": risks} if (risks := decisions_in_use(task_id)) else {})}
        try:
            with launch_lock(root, task_id, wait=False):
                if not same_pause(fence, current := read_fence(root, task_id)):
                    return {"ok": False, "error": "selection_authority_changed"}
                complete_owner_pause_latch(task_id, fence)
                latch = q.BUDGET_ROOT_FENCES.pop(task_id, None) or {}
                held, _, _ = hold_root_resume_descendants(q, task_id, latch, grant, actor_id=task_id)
                # Like unstarted-root Resume, publish while launch authority is
                # still closed. A failed/raised Q write cannot release the tree.
                try:
                    persisted = q.publish_queue_snapshot(reason="owner_pause_tree_resumed")  # durable while launch authority is closed
                except Exception:
                    persisted = False
                if not persisted:
                    rollback()
                    return {"ok": False, "error": "snapshot_not_persisted"}
                try:
                    set_fence_state(root, task_id, fence_id=fence["fence_id"], state=FENCE_RELEASED,
                                    expected_state=current["state"], release_reason="owner_resume_tree", resume_grant=grant,
                                    warm_members=[tid for tid, meta in q.RUNNING.items() if warm_paused_member(meta)
                                                  and (meta.get("task") or {}).get("root_task_id") == task_id])
                except Exception:
                    rollback()
                    q.publish_queue_snapshot(reason="owner_pause_tree_resume_held")
                    raise
        except Exception as exc:
            rollback()
            return {"ok": False, "error": "grant_not_recorded", "detail": str(exc)[:200]}
    return {"ok": True, "task_id": task_id, "root_task_id": task_id, "tree_only": True,
            "owner_pause_released": True, "grant_id": grant["grant_id"], "held_siblings": held,
            "snapshot_persisted": bool(persisted)}
