"""Emitting one control event, and the last proven fact its tool may report.

A control tool states an intent; the supervisor decides. This module owns that
boundary: the serialization pre-check and the live queue with its deferred
``pending_events`` fallback. An act on ANOTHER work (a note, a start) is saved,
sent and answered at once as ``queued`` (``send_act``): its landing is told by a
later host row, its refusal by a letter to whoever asked. An act on this very
work (a move, a model switch, a restart) keeps one short look at its recorded
outcome, since the caller's next step depends on it. A tool never reports work
as started or words as delivered on the strength of having emitted an event.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
from pathlib import Path
from typing import Any, Callable, Dict

from ouroboros.runtime_limits import get_promote_confirm_wait_sec
from ouroboros.tool_capabilities import ROUTING_VERBS
from ouroboros.tools.registry import ToolContext
from ouroboros.utils import append_jsonl, utc_now_iso

log = logging.getLogger(__name__)


# Guards parent-side shared ctx state mutated during (possibly parallel)
# schedule_subagent emission within one tool-call round. Restart's send-once
# section also enters the deferred append below, so this lock must be reentrant.


_SCHEDULE_EMIT_LOCK = threading.RLock()


_PROMOTE_CONFIRM_TIMEOUT_SEC = get_promote_confirm_wait_sec()


_PROMOTE_CONFIRM_POLL_SEC = 0.05


# These operations must never be sent again after a possibly accepted put.
_NO_UNCERTAIN_RESEND = ("budget_resume_child", "free_storage", "free_storage_plan")


def request_restart_intent(ctx: ToolContext, reason: str, *, evolution: bool = False,
                           expected_sha: str = "", expected_branch: str = "",
                           evolution_claim: dict | None = None) -> dict:
    """Send once per requester attempt; an uncertain ACK never duplicates the request.

    ``expected_sha``/``expected_branch`` name the commit and branch the restart must verify, and
    ``evolution_claim`` the exact campaign claim behind it. The request carries them so the
    SUPERVISOR can write ``state/pending_restart_verify.json`` when it accepts (defect 4 of
    #6659): the tool never writes that record, so a plain request refused behind a pending
    Evolution restart can no longer replace Evolution's claim before the refusal lands."""
    import time
    import uuid

    from ouroboros.queue_observation import load_queue_document, queue_stamp
    from ouroboros.tool_access_paths import canonical_data_root

    task_id, attempt = str(ctx.task_id or ""), int(getattr(ctx, "task_attempt", None) or 1)
    with _SCHEDULE_EMIT_LOCK:  # the existing lock for parallel calls sharing one ToolContext
        request = getattr(ctx, "pending_restart_request", None)
        if not request or (request["task_id"], request["task_attempt"]) != (task_id, attempt):
            request = {"type": "restart_request", "phase": "intent", "request_id": uuid.uuid4().hex,
                       "task_id": task_id, "task_attempt": attempt, "reason": reason,
                       "evolution_restart": evolution, "ts": utc_now_iso(),
                       "expected_sha": str(expected_sha or "").strip(),
                       "expected_branch": str(expected_branch or "").strip(),
                       **({"evolution_claim": dict(evolution_claim)} if evolution_claim else {})}
            ctx.pending_restart_request = request
            request["transport"] = _emit_control_event(ctx, dict(request))
    deadline = time.monotonic() + (_PROMOTE_CONFIRM_TIMEOUT_SEC if request["transport"] == "live" else 0)
    while True:
        document = load_queue_document(canonical_data_root(ctx))
        if queue_stamp(document):
            for key in ("restart_reply", "restart_intent"):
                receipt = document.get(key) or {}
                if receipt.get("request_id") == request["request_id"] and receipt.get("status") != "awaiting":
                    return receipt
        if time.monotonic() >= deadline:
            return {"status": "unconfirmed", "request_id": request["request_id"]}
        time.sleep(_PROMOTE_CONFIRM_POLL_SEC)


def _emit_control_event(ctx: ToolContext, evt: Dict[str, Any]) -> str:
    """Emit live when possible; an ambiguous choice of exact effects is never deferred for resend."""
    def _mark_typed_routing_action() -> None:
        event_type = str(evt.get("type") or "")
        if not any(event_type in events for events in ROUTING_VERBS.values()):
            return
        # Keep a turn-local fact on the existing ToolContext so finalization can
        # expose the typed action on task_done. The supervisor receipt remains the
        # routing authority, while any non-empty final model prose is a separate
        # conversational answer and must stay durable across every transport.
        action = (
            "route_to_project"
            if event_type == "promote_chat_to_task" and bool(evt.get("routed_from_main"))
            else event_type
        )
        setattr(ctx, "_typed_routing_action_emitted", action)

    try:
        from multiprocessing.reduction import ForkingPickler

        ForkingPickler.dumps(dict(evt))
    except Exception as exc:
        log.warning("Control event is not multiprocessing-serializable", exc_info=True)
        try:
            root = Path(str(getattr(ctx, "budget_drive_root", "") or ctx.drive_root))
            append_jsonl(
                root / "logs" / "supervisor.jsonl",
                {
                    "ts": utc_now_iso(),
                    "type": "control_event_serialization_failed",
                    "event_type": str(evt.get("type") or ""),
                    "task_id": str(evt.get("task_id") or ""),
                    "routing_token": str(evt.get("routing_token") or ""),
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
        except Exception:
            log.debug("Failed to record control-event serialization failure", exc_info=True)
        return "serialization_failed"

    def _record_emitted(mode: str) -> None:
        if str(evt.get("type") or "") != "promote_chat_to_task":
            return
        try:
            root = Path(str(getattr(ctx, "budget_drive_root", "") or ctx.drive_root))
            append_jsonl(
                root / "logs" / "supervisor.jsonl",
                {
                    "ts": utc_now_iso(),
                    "type": "promote_chat_to_task_emitted",
                    "task_id": str(evt.get("task_id") or ""),
                    # The owner message this root came from: without it the durable
                    # ingress row cannot be joined to the message that caused it.
                    "client_message_id": str(evt.get("client_message_id") or ""),
                    "routing_token": str(evt.get("routing_token") or ""),
                    "transport_mode": mode,
                    "sender_pid": os.getpid(),
                },
            )
        except Exception:
            log.debug("Failed to record promote emission", exc_info=True)

    event_queue = getattr(ctx, "event_queue", None)
    if callable(put := getattr(event_queue, "put_nowait", None)):
        try:
            put(dict(evt))
            _mark_typed_routing_action()
            _record_emitted("live")
            return "live"
        except queue.Full:
            pass
        except Exception:
            if evt.get("type") in _NO_UNCERTAIN_RESEND:
                return "unconfirmed"  # the call may have reached the supervisor
            log.warning("Live control event emission failed; falling back to pending_events", exc_info=True)
    with _SCHEDULE_EMIT_LOCK:
        ctx.pending_events.append(evt)
    _mark_typed_routing_action()
    _record_emitted("deferred")
    return "deferred"


def emit_child_resume(ctx: ToolContext, event: dict) -> tuple[str, str]:
    """Name one original selection; normal rounds never wait for its answer."""
    import uuid
    from ouroboros.conversation_lease import task_handoff
    from ouroboros.task_carrier import reader_dispatch

    request_id = uuid.uuid4().hex
    event = {**event, "request_id": request_id}
    if phase := task_handoff(reader_dispatch(ctx)):
        event["requester_phase_generation"] = phase
    status = _emit_control_event(ctx, event)
    with _SCHEDULE_EMIT_LOCK:
        requests = getattr(ctx, "_child_resumes_before_sleep", None)
        if requests is None:
            requests = ctx._child_resumes_before_sleep = {}
        requests[request_id] = (event, status)
    return request_id, status


def child_resume_tree(ctx: ToolContext, drive_root: Path, requester: str) -> str:
    """The tool's eligible subtree; unproved retry lineage leaves the usual direct-child access."""
    from ouroboros.cancel_intents import _validated_single_cancel_target
    from ouroboros.task_results import resolve_ctx_lineage

    lineage = resolve_ctx_lineage(ctx, requester)
    root = lineage["root_task_id"]
    if lineage["is_retry_root_attempt"]:
        try:
            if requester == _validated_single_cancel_target(drive_root, root):
                return root
        except Exception:
            log.debug("Resume subtree could not be verified for %s", requester, exc_info=True)
    return requester


def drain_pending_events(ctx: ToolContext, submit: Callable[[dict], None]) -> None:
    """Warm park drains in order; a possibly sent choice cannot reach the final drain."""
    while ctx.pending_events:
        event = ctx.pending_events[0]
        try:
            submit(event)
        except queue.Full:
            raise  # proven unsent; keep the buffer as before
        except Exception:
            if event.get("type") in _NO_UNCERTAIN_RESEND:
                del ctx.pending_events[0]
            raise
        del ctx.pending_events[0]


def _submit_deferred_child_resume(ctx: ToolContext, event: dict, *, ending: bool) -> str:
    """Submit a proven-unsent buffer head at most once; never drain unrelated controls."""
    with _SCHEDULE_EMIT_LOCK:
        for index, entry in enumerate(ctx.pending_events):
            if entry is event:
                if index and not ending:
                    return "deferred"  # leave the choice for the ordinary FIFO drain
                del ctx.pending_events[index]
                break
        else:
            return "unconfirmed"  # another boundary may already have submitted it
    put = getattr(getattr(ctx, "event_queue", None), "put_nowait", None)
    if ending or not callable(put):
        return "not_submitted"
    try:
        put(dict(event))
        return "live"
    except queue.Full:
        return "not_submitted"
    except Exception:
        return "unconfirmed"


def child_resume_sleep_gaps(ctx: ToolContext) -> list[str]:
    """Before a voluntary cold park only: observe exact answers, not permission or liveness.

    Read the supervisor's answer to each original request. Never replay a
    possibly submitted request: missing evidence stays unknown. An awake
    return retains only unresolved requests, in this context, not a checkpoint.
    """
    import time

    from ouroboros.budget_pause import dispatch_fenced
    from ouroboros.config import CHILD_RESUME_CONFIRM_WAIT_SEC
    from ouroboros.store import acquisition_budget
    from ouroboros.tool_access_paths import canonical_data_root
    from ouroboros.work_stop import read_child_resume_outcome, retire_child_resume_outcome

    with _SCHEDULE_EMIT_LOCK:
        tracked = getattr(ctx, "_child_resumes_before_sleep", None)
        requests = dict(tracked or {})
    if not requests:
        return []
    root = canonical_data_root(ctx)
    waiter = getattr(ctx, "model_wait_context", None)

    def ending() -> bool:
        if dispatch_fenced(str(ctx.task_id)):
            return True
        try:
            with acquisition_budget(0):
                return bool(waiter is not None and (waiter.control_reason(strict_current=True)
                                                        or waiter.pre_dispatch_pause()))
        except Exception:
            return True  # the caller keeps its ordinary control rails; this park need not wait

    pending, retained, gaps = {}, {}, []
    stopped = ending()
    for request_id, (event, status) in requests.items():
        target = event["task_id"]
        if status == "deferred":
            status = _submit_deferred_child_resume(ctx, event, ending=stopped)
        if status == "deferred":
            retained[request_id] = (event, status)
            gaps.append(f"selection of {target} ({request_id}) is still queued behind earlier buffered events")
        elif status in {"not_submitted", "serialization_failed"}:
            gaps.append(f"selection of {target} ({request_id}) was not submitted")
        else:
            pending[request_id] = (event, status)

    deadline = time.monotonic() + CHILD_RESUME_CONFIRM_WAIT_SEC
    while pending and not stopped and not ending():
        for request_id, (event, _status) in list(pending.items()):
            target = event["task_id"]
            try:
                with acquisition_budget(0):
                    record = read_child_resume_outcome(root, str(ctx.task_id), target, request_id)
            except Exception:
                continue
            if not record:
                continue
            if record["ok"] is None:
                gaps.append(f"selection of {target} ({request_id}) is unconfirmed: the Resume transition raised "
                            "without a known outcome; it was not resent")
                retained[request_id] = pending.pop(request_id)
                continue
            if record["ok"] is False:
                answer = record.get("answer")
                code = answer.get("error") if isinstance(answer, dict) else None
                gaps.append(f"selection of {target} ({request_id}) was not granted: {code or 'reason unavailable'}")
            try:
                retire_child_resume_outcome(root, str(ctx.task_id), request_id)
            except OSError:
                log.warning("Consumed child Resume answer %s could not be retired", request_id, exc_info=True)
            del pending[request_id]
        remaining = deadline - time.monotonic()
        if not pending or remaining <= 0:
            break
        time.sleep(min(0.1, remaining))
    gaps.extend(f"selection of {event['task_id']} ({request_id}) is unconfirmed and may have been processed; it was not resent"
                for request_id, (event, _status) in pending.items())
    retained.update(pending)
    with _SCHEDULE_EMIT_LOCK:
        for request_id in requests:
            if request_id in retained:
                tracked[request_id] = retained[request_id]
            else:
                tracked.pop(request_id, None)
    return gaps


def _promotion_pool_disabled_from_snapshot(ctx: ToolContext) -> str:
    """Cheap early refusal for the known disabled-pool state (readiness exhaustion).

    The supervisor handler remains authoritative.  This projection only keeps
    source/project side effects from starting when the latest durable snapshot
    already says the executor pool was deliberately disabled.
    """
    try:
        from ouroboros.queue_observation import load_queue_document, pool_observation_status

        root = Path(str(getattr(ctx, "budget_drive_root", "") or ctx.drive_root))
        snapshot = load_queue_document(root)
        if snapshot.get("_snapshot_missing") or snapshot.get("_snapshot_invalid"):
            return ""
        if pool_observation_status(snapshot) == "unknown":
            # An unmeasured pool refuses, as its old zero-count form did (model_detach.pool_available too), under
            # its honest reason: a failed measurement is not the absence ``no_workers`` names.
            return "unknown"
        reason = str(snapshot.get("worker_pool_disabled_reason") or "")
        if reason:
            return reason
        # Availability as ``model_detach.pool_available`` reads it: any started process answers. The
        # project pool idles at zero slots after boot and after every quiet period (the lane's spare is
        # the one resident), and a promote is what makes it grow; only an empty table is absence.
        started = int(snapshot.get("worker_total") or 0) + int(snapshot.get("lane_carrier_total") or 0)
        if started <= 0:
            return "no_workers"
        return ""
    except Exception:
        return ""


def _routing_status_root(ctx: ToolContext) -> Path:
    return Path(str(getattr(ctx, "budget_drive_root", "") or ctx.drive_root))


def _remember_act(ctx: ToolContext, evt: Dict[str, Any], *, about_work: str = "", label: str = "",
                  letter: bool = False) -> None:
    """Keep the exact identity of an act whose outcome is still to come: a later round tells what became of it once
    (``routing_wait.append_sent_acts``), even for an act no owner message carries (an agent-steer id, a wake's start).
    A note keeps the room it keyed its receipt in, so that later read names one row. ``about_work``: the work a reply
    of this owner turn may name as the one it is about. ``letter``: its refusal comes back as a letter."""
    from ouroboros.routing_wait import relay_receipt_scope

    acts = getattr(ctx, "unconfirmed_routing_acts", None)
    if isinstance(acts, list):
        acts.append({
            "action": str(evt.get("type") or ""),
            "client_message_id": str(evt.get("client_message_id") or ""),
            "routing_token": str(evt.get("routing_token") or ""),
            "target": str(evt.get("task_id") or evt.get("target_task_id") or ""),
            **relay_receipt_scope(evt),
            **({"target_label": label} if label else {}),
            **({"about_work": about_work} if about_work else {}),
            **({"letter": True} if letter else {}),
        })


def _handed_to(ctx: ToolContext | None, work: str) -> bool:
    """Whether this owner turn sent WORK a note or started it: a reply about it is addressed there, landed or not."""
    from ouroboros.tools.control_routing import ISSUER_OWNER_TURN, _routing_issuer

    return (any(act.get("about_work") == work for act in getattr(ctx, "unconfirmed_routing_acts", None) or ())
            and _routing_issuer(ctx)["kind"] == ISSUER_OWNER_TURN)


# Where a refusal of a queued act finds its sender (``supervisor.steering``): one sentence, true of every sender.
RETURN_PROMISE = "If it is refused, that comes back here while this work runs, later to its room or its result."


def send_act(ctx: ToolContext, evt: Dict[str, Any], *, about_work: str = "", label: str = "") -> Dict[str, Any]:
    """Send one start or one note and answer its last proven fact at once: ``queued``, or ``rejected`` when it never
    left. It is saved before it is sent (a start in its own task record, a note as an owed row), so no restart loses
    it, and nothing here waits for the supervisor: a landed act is told once by a later round, a refused one by the
    letter that comes back to its sender (``supervisor.steering``)."""
    from ouroboros import obligations
    from ouroboros.promotion_intent import prepare_promotion_intent
    from ouroboros.tool_custody import forget_unemitted_control, record_control_handoff

    root, token = _routing_status_root(ctx), str(evt["routing_token"])
    start = evt["type"] == "promote_chat_to_task"
    try:
        if start:
            prepare_promotion_intent(root, evt)
        else:
            obligations.add(root, obligations.SENT_NOTES, token, {"event": evt})
    except Exception as exc:
        return {"status": "rejected", "reason": "intent_persist_failed",
                "detail": f"It could not be saved, so it was not sent: {type(exc).__name__}: {exc}"}
    record_control_handoff(evt)
    if _emit_control_event(ctx, evt) == "serialization_failed":
        forget_unemitted_control(evt)
        if not start:
            obligations.remove(root, obligations.SENT_NOTES, token)
        return {"status": "rejected", "reason": "event_serialization_failed", "detail": "The event was not emitted"}
    _remember_act(ctx, evt, about_work=about_work, label=label, letter=True)
    return {"status": "queued"}


def _emit_and_wait_for_routing(ctx: ToolContext, evt: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
    """Emit the placement of this very work and look once, shortly, for its recorded outcome."""
    from ouroboros.routing_wait import wait_for_routing_annotation
    from ouroboros.tool_custody import forget_unemitted_control, record_control_handoff

    record_control_handoff(evt)
    mode = _emit_control_event(ctx, evt)
    if mode == "serialization_failed":
        forget_unemitted_control(evt)
        return mode, {
            "status": "rejected",
            "reason": "event_serialization_failed",
            "detail": "The routing event was not emitted.",
        }
    receipt = wait_for_routing_annotation(
        _routing_status_root(ctx), str(evt.get("client_message_id") or ""), str(evt.get("routing_token") or ""),
        timeout_sec=_PROMOTE_CONFIRM_TIMEOUT_SEC if mode == "live" else 0.0, poll_sec=_PROMOTE_CONFIRM_POLL_SEC)
    if str(receipt.get("status") or "unconfirmed") == "unconfirmed":
        _remember_act(ctx, evt)  # it may still land, or already has: a later round tells it once
    return mode, receipt
