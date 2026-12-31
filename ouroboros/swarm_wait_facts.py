"""Selected waits and actual returns, recorded at the wait owner's boundaries."""
from __future__ import annotations

import copy
import logging
import uuid

from ouroboros import store
from ouroboros.subagent_metrics import set_name
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)


def _refresh(root, task_id):
    from ouroboros.swarm_receipt import refresh_for_task
    refresh_for_task(root, task_id)


def _write(root, task_id, wait_id, fields, *, retry_busy=False, refresh=True):
    if not root or not task_id or not wait_id:
        return
    try:
        with store.open_store(root, write=True) as txn:
            name = set_name("swarm_waits", task_id)
            prior = txn.get_row(name, wait_id) or {"task_id": task_id, "wait_id": wait_id}
            if prior.get("woke_at"):
                return  # Replay cannot move an occurrence to collection time.
            txn.put_row(name, wait_id, {**prior, **fields})
        if refresh:
            _refresh(root, task_id)
        return True
    except Exception as exc:
        if retry_busy and isinstance(exc, store.StoreBusy) and exc.reason == "contention":
            raise
        log.debug("wait measurement unavailable", exc_info=True)


def sleep_started(ctx, started):
    chosen = getattr(ctx, "_model_sleep", None) or (getattr(ctx, "owner_wait_resume", None) or {}).get("sleep") or {}
    ctx._swarm_sleep_selection = copy.deepcopy(chosen)
    _write(getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None),
           str(getattr(ctx, "task_id", "") or ""), chosen.get("sleep_id"),
           {"selection": copy.deepcopy(chosen), "started_at": started, "kind": "sleep"}, refresh=False)


def defer_sleep_wake(root, task_id, sleep_id, woke_at, woke_by, *, recorded=False):
    """Retry a busy tree publication on the display pass without rewriting the wake."""
    from ouroboros.owner_wait_store import defer_wait_write
    from ouroboros.swarm_receipt import refresh_for_task

    def publish():
        nonlocal recorded
        if not recorded:
            _write(root, task_id, sleep_id, {"woke_at": woke_at, "woke_by": woke_by}, retry_busy=True, refresh=False)
            recorded = True
        refresh_for_task(root, task_id, retry_busy=True)

    key = ("sleep", root, task_id)
    defer_wait_write(key if recorded else (*key, sleep_id), publish)


def sleep_woke(ctx, outcome):
    if not outcome:
        return
    chosen = (getattr(ctx, "_swarm_sleep_selection", None) or getattr(ctx, "_model_sleep", None)
              or (getattr(ctx, "owner_wait_resume", None) or {}).get("sleep") or {})
    root = getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)
    task_id = str(getattr(ctx, "task_id", "") or "")
    report = getattr(ctx, "_sleep_return", None)
    ctx._sleep_return = None
    ctx._swarm_sleep_selection = None
    if root and task_id and (sleep_id := chosen.get("sleep_id")):
        fields = {"woke_at": utc_now_iso(), "woke_by": str(outcome)}
        try:
            with store.acquisition_budget(0):
                recorded = _write(root, task_id, sleep_id, fields, retry_busy=True, refresh=False)
        except store.StoreBusy:
            recorded = False
        if recorded is not None:
            if report:
                out_q, identity = report
                try:
                    out_q.put({**identity, "phase": "refresh", "sleep_id": sleep_id, "recorded": recorded, **fields})
                except Exception:
                    log.debug("sleep measurement delivery unconfirmed", exc_info=True)
            else:
                defer_sleep_wake(root, task_id, sleep_id, recorded=recorded, **fields)
    if root:
        from ouroboros.peer_channel_queue import wake_for_task_control
        wake_for_task_control(root, task_id=task_id)


def review_started(binding):
    if binding:
        binding.pop("waking_actor_id", None)
        binding.pop("_swarm_wait_outcome", None)
        binding["_swarm_wait_id"] = uuid.uuid4().hex
        binding["_swarm_wait_started"] = utc_now_iso()


def review_woke(binding, outcome="whole_panel_returned"):
    if binding:
        _write(binding.get("budget_drive_root") or binding.get("drive_root"), str(binding.get("task_id") or ""),
               binding.get("_swarm_wait_id"), {"kind": "review", "selection": copy.deepcopy(binding.get("selection") or {}),
               "started_at": binding.get("_swarm_wait_started"), "woke_at": utc_now_iso(), "woke_by": outcome,
               "waking_actor_id": binding.get("waking_actor_id")
                   if outcome == "review_result" or outcome.startswith(("task:", "run:")) else None})
