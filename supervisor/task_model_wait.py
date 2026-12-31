"""Supervisor projection of live model waits; the queue still owns task lifetime."""

from __future__ import annotations

import copy
import time
from typing import Any
from ouroboros.physical_attempt_context import OBSERVED, call_ledger_state
from ouroboros.model_wait import quota_waited_seconds  # noqa: F401 -- historical supervisor import surface


def model_waiting(meta: dict) -> bool:
    """A typed wait spares idle detection; auth still spends execution time."""
    task = meta.get("task") or {}
    attempt = int(meta.get("attempt") or task.get("_attempt") or 1)
    return any(isinstance(row, dict) and row.get("state") == "waiting"
               and row.get("task_attempt") == attempt
               for row in (task.get("model_waits") or {}).values())


def connection_wait(meta: dict, now: float | None = None) -> str:
    """The kind of this attempt's live wait to reach its own model (``loop_transport``): ``connection_wait``
    redials by itself, ``consent_wait`` needs the owner; "" for none."""
    now = time.time() if now is None else now
    attempt = int(meta.get("attempt") or (meta.get("task") or {}).get("_attempt") or 1)
    leases = meta.get("active_operation_leases")
    return next((row["kind"] for row in (list(leases.values()) if isinstance(leases, dict) else ())
                 if isinstance(row, dict) and row.get("kind") in ("connection_wait", "consent_wait")
                 and float(row.get("until_ts") or 0) > now and row.get("task_attempt") in (None, attempt)), "")


def model_request(meta: dict, now: float | None = None) -> dict:
    """Show a helper's active call even before a first wait. Only a matching ledger frame proves host dispatch.
    A wait's last outcome stays with its round, even if the lease expires during the next attempt.
    Its forecast holds only while waiting. Finished calls and other task attempts contribute no dispatch evidence.
    """
    task = meta.get("task") or {}
    attempt = int(meta.get("attempt") or task.get("_attempt") or 1)
    fact = meta.get("model_request")
    if not isinstance(fact, dict) or fact.get("task_attempt") != attempt:
        fact = {}
    history = {key: fact[key] for key in ("lost_answers", "last_ended_request", "cause", "since") if key in fact}
    call = meta.get("active_llm_call")
    if isinstance(call, dict) and call.get("task_attempt") == attempt and call.get("round_id"):
        from ouroboros.peer_roster import iso_from_epoch

        retry = call["round_id"] == fact.get("round_id")
        if not retry and not task.get("parent_task_id"):
            return {}  # only helpers publish ordinary calls in the queue
        state = call.get("unmeasured_ledger_state")
        if state not in ("dispatched", "released"):
            state = call_ledger_state(call, meta.get("context_attempt"))
        return {"state": "new_attempt" if retry else "active_call", **(history if retry else {}),
                "attempt_started_at": iso_from_epoch(call.get("started_at")),
                "ledger_state": state, "request_dispatched": None if state == "unobserved" else state in OBSERVED,
                **({"provider_receipt": "unconfirmed"} if state == "dispatched" else {})}
    if fact and (waiting := connection_wait(meta, now)):
        forecast = {key: fact[key] for key in ("waiting_for", "next_try_at", "wait_ends_at") if key in fact}
        return {"state": waiting, **history, **forecast}
    return {}


def published_waits(meta: dict, now: float | None = None) -> dict:
    """What a RUNNING row's certified pulse tells of its own model call or wait (``model_request``), and
    ``awaits``, the works its tools wait for in its slot."""
    now = time.time() if now is None else now
    leases = meta.get("active_operation_leases")
    awaits = sorted({str(task_id) for lease in (list(leases.values()) if isinstance(leases, dict) else ())
                     if isinstance(lease, dict) and float(lease.get("until_ts") or 0) > now
                     for task_id in lease.get("wait_for_tasks") or ()})
    return {"model_request": model_request(meta, now), "awaits": awaits}


def row_pulse(running: dict) -> dict:
    """Under Q: what moves with every call of a RUNNING row while its task stands still, its heartbeat and
    ``published_waits``. ``queue.alive`` carries it, so an ordinary call never rewrites the saved queue;
    ``queue_observation`` gives its readers both on the row."""
    rows = {task_id: meta if isinstance(meta, dict) else {} for task_id, meta in running.items()}
    return {"heartbeats": {task_id: meta.get("last_heartbeat_at") for task_id, meta in rows.items()},
            "row_waits": {task_id: facts for task_id, meta in rows.items() if any((facts := published_waits(meta)).values())}}


def handle_task_model_wait(event: dict, ctx: Any) -> None:
    """Apply a current-attempt, monotonic worker fact without minting a task."""
    from supervisor.queue import _queue_lock
    from supervisor.log_addressing import address_ctx_event

    task_id, wait_id = str(event.get("task_id") or ""), str(event.get("wait_id") or "")
    revision, attempt = event.get("revision"), event.get("task_attempt")
    if (not task_id or not wait_id or not isinstance(revision, int) or isinstance(revision, bool)
            or revision <= 0 or not isinstance(attempt, int) or isinstance(attempt, bool)
            or event.get("state") not in {"waiting", "resolved"}):
        return
    from ouroboros.deployment_policy import served_wait

    payload = served_wait(copy.deepcopy(event))  # as the decision door now answers, whenever the row was written
    row = {key: value for key, value in payload.items()
           if key not in {"type", "ts", "task_id", "quota_clock", "is_progress"}}
    operation_event = False
    with _queue_lock:
        meta = ctx.RUNNING.get(task_id)
        if isinstance(meta, dict):
            task = meta.get("task") or {}
            expected = int(meta.get("attempt") or task.get("_attempt") or 1)
            if attempt != expected:
                return
            waits = dict(task.get("model_waits") or {})
            previous = waits.get(wait_id) or {}
            if int(previous.get("revision") or 0) >= revision:
                return
            waits[wait_id] = row
            task["model_waits"] = waits
            # The row stays visible for any owner (an independent review operation
            # included); only the author's own owner moves the author's execution clock.
            # A reviewer's quota or result wait is never an author exclusion (#939).
            author_clock = payload.get("model_wait_owner_id", "") == str(task.get("model_wait_owner_id") or "")
            previous_clock = meta.get("model_wait_quota_clock") or {}
            clock = payload.get("quota_clock") or {}
            if author_clock and int(clock.get("revision") or 0) > int(previous_clock.get("revision") or 0):
                meta["model_wait_quota_clock"] = clock
        else:
            # A finished managed task cannot be resurrected by a late waiter.
            # Direct turns have no queue row and retain their own live owner.
            from supervisor.workers import direct_chat_turn

            if direct_chat_turn(task_id) is None:
                from ouroboros.post_task_checkpoint import post_task_model_wait

                owner = post_task_model_wait(ctx.DRIVE_ROOT, task_id)
                if owner is not None and payload.get("model_wait_owner_id", "") == owner.owner_id:
                    with owner.lock:
                        current = owner.waits.get(wait_id) or {}
                        if owner.closed or attempt != owner.attempt or current.get("revision") != revision:
                            return
                    payload["chat_id"] = owner.task.get("chat_id")
                elif isinstance(payload.get("review_operation"), dict):
                    operation_event = True
                else:
                    return
    if operation_event:
        # The author ended; its paid review operation may still be live. Proven
        # off the queue lock: it reads the canonical row and the controller process.
        from ouroboros.review_operation import review_operation_event_admitted

        if not review_operation_event_admitted(ctx.DRIVE_ROOT, payload):
            return
        payload["chat_id"] = payload["review_operation"].get("chat_id")
    address_ctx_event(ctx, payload)
    from ouroboros import dialogue_store

    dialogue_store.append_quietly(ctx.DRIVE_ROOT, "progress", payload)
    ctx.bridge.push_log(payload)


EVENT_HANDLERS = {"task_model_wait": handle_task_model_wait}
