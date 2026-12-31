"""Dispatch worker EVENT_Q messages to supervisor handlers.

Dispatch is by ``EVENT_HANDLERS``. An event type with no registered handler is
not an error: the row is truncated and logged as ``unknown_worker_event``, so a
new worker event needs its handler registered here first;
``tests/test_worker_event_registry.py`` pins the registry by an AST scan of the
emitter call sites.

``_compose_subagent_text`` (re-exported from ``events_subagent_admission``)
writes the subagent task text frozen into the queued task at schedule time; its
``[WRITE SURFACE]`` block states where changes land, not how they are executed.
"""

from __future__ import annotations

import logging
import os  # noqa: F401
import subprocess  # noqa: F401
import threading  # noqa: F401
import time
from collections import deque  # noqa: F401
from typing import Any, Dict, Optional

from ouroboros.utils import append_jsonl, atomic_write_json, error_fields, truncate_for_log, utc_now_iso  # noqa: F401
from ouroboros.config import get_max_subagent_depth  # noqa: F401 -- facade name tests monkeypatch
from ouroboros.tool_capabilities import ACTING_SUBAGENT_MODE, LOCAL_READONLY_SUBAGENT_MODE  # noqa: F401
from ouroboros.contracts.task_constraint import VALID_WRITE_SURFACES  # noqa: F401
from ouroboros.task_results import (
    STATUS_SCHEDULED,  # noqa: F401 -- facade name tests read
    load_task_result,
)
from ouroboros.cost_projection import LIVE_ROOT_COSTS, carry_cost_meta, live_root_cost_projection, with_cost_aliases  # noqa: F401
from ouroboros.subagent_messages import subagent_message_meta  # noqa: F401
from ouroboros.physical_attempt_context import attempt_view, fold_attempt
from supervisor.cognitive_operations import EVENT_HANDLERS as _CEH, _handle_cognitive_operation  # noqa: F401
from supervisor.task_model_wait import EVENT_HANDLERS as _MWH
from supervisor.task_dispatch import (  # noqa: F401 -- facade name tests import
    build_scheduled_task_payload as _build_scheduled_task_payload,
)
from supervisor.log_addressing import (  # re-export: one events surface
    address_ctx_event as _address_ctx,  # noqa: F401
    address_task_event as _address_task_event,  # noqa: F401  (tests pin it here)
    bound_project_chat_id as _bound_project_chat_id,  # noqa: F401  (facade name; owner leaf is events_chat_delivery)
    make_server_log_sink,  # noqa: F401  (server.py installs it)
)

log = logging.getLogger(__name__)


# A progress frame's ``task_id`` is a ROUTING address — it says which live card the
# line lands on, NOT who wrote the line. The supervisor narrates a task's terminal
# path (grace requested, grace withdrawn) onto that task's own card, so those frames
# carry the task's id while the task itself did nothing. Host-authored frames set
# this key; ``_handle_send_message`` refuses to count them as the task's work.
# Without it the supervisor's own voice answers its own question — the grace toast
# stamped last_progress_at, the next 0.5s tick read the task as resumed, and the
# episode it had just opened was withdrawn before the worker could ever drain it.


def _routing_attachments(value: Any) -> Optional[list]:
    return [dict(item) for item in value if isinstance(item, dict)] if isinstance(value, list) else None


def _parent_delegation_budget(ctx: Any, parent_task_id: Any, drive_root: Any, *, strict: bool = False) -> Dict[str, Any]:
    """Read the parent's canonical budget for supervisor-side admission.

    ``{}`` is the omitted legacy budget. A ``strict`` caller freezing rights gets a
    durable read failure raised instead, so unreadable authority never reads as it.
    """
    parent = str(parent_task_id or "").strip()
    if not parent:
        return {}
    running = getattr(ctx, "RUNNING", {})
    if isinstance(running, dict):
        for meta in running.values():
            task = meta.get("task") if isinstance(meta, dict) else None
            if not isinstance(task, dict) or str(task.get("id") or "").strip() != parent:
                continue
            contract = task.get("task_contract")
            if isinstance(contract, dict) and isinstance(contract.get("delegation_budget"), dict):
                return contract["delegation_budget"]
    roots = [drive_root]
    canonical = getattr(ctx, "DRIVE_ROOT", "")
    if canonical and str(canonical) != str(drive_root):
        roots.append(canonical)
    for root in roots:
        try:
            row = load_task_result(root, parent, strict=strict)
        except Exception:
            if strict:
                raise
            row = None
        if isinstance(row, dict):
            contract = row.get("task_contract")
            if isinstance(contract, dict) and isinstance(contract.get("delegation_budget"), dict):
                return contract["delegation_budget"]
    return {}


# Durable terminal registry dedupes successful sends across restarts.


# In-flight latch for off-loop coop checkpoints: one commit run per root at a
# time. A re-trigger after completion is safe (the helper no-ops on a clean
# tree), so this is concurrency control, not a permanent phase marker. A
# trigger arriving WHILE a run is in flight cannot simply be dropped: the
# in-flight worker may have already sampled liveness and seen the (then-live)
# last child, so it will skip the commit — and the dropped trigger was the
# last one there is. Such triggers are remembered per root and replayed once
# after the latch clears; the replayed run revalidates liveness itself.


# Owner steering delivery (cancel-pending refusal + the steer_task handler)
# lives in supervisor/steering.py (module-size boundary for this pinned
# surface); imported back so the dispatch table and callers keep one name.
from supervisor.steering import (  # noqa: E402 -- intentional re-import
    _handle_message_undelivered,
    _handle_steer_task,
    _refuse_steering_while_cancelling,  # noqa: F401 -- re-exported for callers/tests
)


def _fold_context_attempt(direct: Any, meta: Any, fact: Dict[str, Any], active: bool) -> None:
    """One frame's attempt context into its work's record: the private newest-first attempts and, derived from them, the
    public ``context_attempt``. An outcome of an older attempt lands on it after its call closed (an owner Pause's sender
    settles late) and beside a newer call (``physical_attempt_context.fold_attempt``)."""
    held = (direct.context_attempts if direct is not None else meta.get("context_attempts")) or []
    folded = fold_attempt(held, fact, active=active)
    if folded is None:
        return
    if direct is not None:
        direct.context_attempts, direct.context_attempt = folded, attempt_view(folded)
    else:
        meta["context_attempts"], meta["context_attempt"] = folded, attempt_view(folded)


def _handle_work_lead(evt: Dict[str, Any], ctx: Any) -> None:
    """Fold this attempt's acting route beside its call facts, never onto an ended work."""
    task_id, fact = str(evt.get("task_id") or ""), evt.get("lead")
    if not task_id or not isinstance(fact, dict) or not fact.get("model"):
        return
    meta = (getattr(ctx, "RUNNING", None) or {}).get(task_id)
    direct = None
    if isinstance(meta, dict):
        task = meta.get("task") or {}
        attempt = meta.get("attempt") or task.get("_attempt") or 1
    else:
        from supervisor.active_activity import get_direct_activity_registry

        direct = get_direct_activity_registry().get(task_id)
        owner = getattr(getattr(getattr(direct, "actor", None), "tools", None), "_ctx", None)
        waiter = getattr(owner, "model_wait_context", None)
        if waiter is None or waiter.closed or waiter.task_id != task_id:
            return
        attempt = waiter.attempt
    if evt.get("task_attempt") != attempt:
        return
    routed = evt.get("model_routing_result")  # this attempt's routing decision rides its lead (``route_rules``)
    if direct is not None:
        direct.lead = dict(fact)
        if isinstance(routed, dict):
            direct.model_routing_result = dict(routed)
    else:
        meta["lead"] = dict(fact)
        meta["_lead_request_id"] = evt.get("lead_request_id")
        if isinstance(routed, dict):
            meta["model_routing_result"] = dict(routed)


def _record_turn_receipt(evt: Dict[str, Any], ctx: Any, phase: str, task_attempt: int, holder: Any) -> None:
    """An owner turn's receipt rides its first dispatch frame by value. It is journalled here whatever its holder
    says, as before, once per turn execution (``record_direct_turn``), a fast turn's whose holder is already gone
    included. It becomes the after-update facts' observation (memory only; the display-projection duty publishes it
    off this loop) only while it is this frame's own (its task, the basis this phase proves) and no live holder of the
    task names another attempt, physical handoff or turn execution: a superseded execution lends nothing, a gone
    turn's frame still counts. The receipt's ``execution_id`` is its
    turn's (``TurnExecution``), never the frame's call execution. Frames arrive on this server process's own bus
    (``workers.get_event_q``: a new server process makes a new one), so no earlier generation's frame reaches here."""
    from supervisor.active_activity import dispatch_basis, record_direct_turn

    receipt = evt["direct_turn"]
    census = dict(receipt.get("census") or {})
    for name, rows in (("running", getattr(ctx, "RUNNING", None)), ("pending", getattr(ctx, "PENDING", None))):
        if hasattr(rows, "__len__"):
            census[f"{name}_when_handled"] = len(rows)
    basis = dispatch_basis(phase, evt)
    current = bool(basis and receipt.get("dispatch") == basis and receipt.get("task_id") == evt.get("task_id"))
    if current and holder is not None:
        attempt, turn, generation = holder
        try:
            current = (int(attempt) == task_attempt and (not turn or turn == receipt.get("execution_id"))
                       and (not generation or generation == receipt.get("phase_generation")))
        except (TypeError, ValueError):
            current = False  # an unreadable live attempt proves nothing
    record_direct_turn({**receipt, "census": census}, drive_root=getattr(ctx, "DRIVE_ROOT", None), observe=current)


def _handle_main_llm_call_state(evt: Dict[str, Any], ctx: Any) -> None:
    task_id = str(evt.get("task_id") or "")
    phase = str(evt.get("phase") or "").strip().lower()
    llm_call_id = str(evt.get("llm_call_id") or "")
    execution_id = str(evt.get("execution_id") or "")
    round_id = str(evt.get("round_id") or "")
    if (
        not task_id
        or phase not in {"started", "dispatched", "observed", "finished", "failed"}
        or not llm_call_id
        or not execution_id
        or not round_id
    ):
        return
    try:
        task_attempt = int(evt["task_attempt"])
        call_attempt = int(evt["call_attempt"])
    except (KeyError, TypeError, ValueError):
        return
    if task_attempt < 1 or call_attempt < 1:
        return
    running = getattr(ctx, "RUNNING", None)
    meta = running.get(task_id) if isinstance(running, dict) else None
    direct = owner = None
    if not isinstance(meta, dict):
        from supervisor.active_activity import get_direct_activity_registry

        direct = get_direct_activity_registry().get(task_id)
        context = getattr(getattr(getattr(direct, "actor", None), "tools", None), "_ctx", None)
        owner = getattr(context, "model_wait_context", None)
        if owner is not None and (owner.closed or owner.task_id != task_id):
            owner = None
        # An entry whose model wait closed names no attempt; its turn execution still names itself.
        holder = None if direct is None else (owner.attempt if owner is not None else task_attempt,
                                              getattr(getattr(direct, "execution", None), "execution_id", ""), "")
        expected_attempt = getattr(owner, "attempt", None)
    else:
        task = meta.get("task") if isinstance(meta.get("task"), dict) else {}
        expected_attempt = meta.get("attempt") if meta.get("attempt") is not None else task.get("_attempt")
        holder = (expected_attempt, meta.get("turn_execution"), meta.get("phase_generation"))
    if isinstance(evt.get("direct_turn"), dict):
        _record_turn_receipt(evt, ctx, phase, task_attempt, holder)
    if not isinstance(meta, dict) and owner is None:
        return
    active = meta.get("active_llm_call") if isinstance(meta, dict) else direct.active_llm_call
    try:
        if int(expected_attempt) != task_attempt:
            return
    except (TypeError, ValueError):
        return
    identity = {
        "task_attempt": task_attempt,
        "llm_call_id": llm_call_id,
        "execution_id": execution_id,
        "round_id": round_id,
        "call_attempt": call_attempt,
    }
    if phase not in {"observed", "dispatched"}:
        # A call opened (its reservation is an open ledger row) or closed: the root's live cost figure is
        # read again by the next projection pass, so the card says "up to" while the call is in flight (RV_MAIN M7).
        root_id = (meta.get("task") or {}).get("root_task_id") if isinstance(meta, dict) else None
        LIVE_ROOT_COSTS.mark(getattr(ctx, "DRIVE_ROOT", None), root_id or evt.get("root_task_id") or task_id)
    in_call = isinstance(active, dict) and all(active.get(key) == value for key, value in identity.items())
    if phase != "started" and isinstance(fact := evt.get("context_attempt"), dict):
        _fold_context_attempt(direct, meta, {**fact, **identity}, in_call)
    if phase != "started" and not in_call:
        return  # a frame of a call that is not this task attempt's active one: only its attempt's context counted
    if phase == "dispatched":
        # An unmeasured helper send has no context_attempt. Its ledger mark belongs only to this matched call,
        # and the next physical variant of that call (measured or not) replaces it.
        if direct is None and task.get("parent_task_id"):
            meta["active_llm_call"] = {**active, "unmeasured_ledger_state": evt.get("unmeasured_ledger_state")}
        return
    if isinstance(meta, dict) and phase in {"finished", "failed"}:
        # The matched close carries the response clock even when the response cannot be used and telemetry is
        # waiting. An older successful close still proves a reply; a bare failed close proves no arrival.
        # The call identity above uses queue numbering (a first direct turn's physical attempt can be 0).
        source = evt.get("response_received_at", evt.get("ts") if phase == "finished" else None)
        note_progress({"ts": source}, meta, clock=time.time)
    if phase == "started":
        updated = {**identity, "started_at": time.time()}
    elif phase == "observed":
        activity = evt.get("model_activity")
        if not isinstance(activity, dict):
            return
        updated = {**active, "model_activity": {**activity, **identity}}
    else:
        updated = None
        # The work's Last call once its provider answered this call (``llm_observability.emit_main_call_state``): its
        # receipt, or None for an answer without one; a call nothing proves answered sends none and the older stays.
        # This control frame keeps its call's order, which a telemetry usage row never did. An inline turn publishes
        # no tier, so only a RUNNING row keeps it.
        if direct is None and "processing_last" in evt:
            from copy import deepcopy

            from ouroboros.lead_fact import RECEIPT_FIELDS

            last = evt["processing_last"]
            if isinstance(last, dict):  # the card keeps its own copy of what the call reported
                meta["processing_last"] = {key: deepcopy(last[key]) for key in RECEIPT_FIELDS if key in last}
            else:
                meta.pop("processing_last", None)
    if direct is not None:
        direct.active_llm_call = updated
        direct.phase = "working"  # starting a call proves no provider reasoning
    elif updated is not None:
        meta["active_llm_call"] = updated
    else:
        meta.pop("active_llm_call", None)


# v7next F1 (D08): moved spans live in their owner leaves; re-exported here
# so this facade stays the single import surface for callers and tests.
from supervisor.events_budget import (  # noqa: E402, F401 -- intentional public re-exports
    _handle_budget_pause,
    _handle_budget_resume_child,
    _handle_budget_root_fence,
    _handle_llm_usage,
    _handle_processing_standard_retry,
    _set_root_budget_pause_locked,
)
from supervisor.telemetry_events import (  # noqa: E402
    TELEMETRY_EVENT_HANDLERS as _TELEMETRY_EVENT_HANDLERS,
)
from supervisor.events_chat_delivery import (  # noqa: E402, F401 -- intentional public re-exports
    EVENT_HANDLERS as _CDE,
    HOST_NARRATION,
    RETRY_PROGRESS,
    _DELIVERED_MESSAGE_IDS,
    _handle_send_document,
    _handle_send_message,
    _handle_send_photo,
    _handle_send_video,
    _handle_typing_start,
    _register_delivered,
)
from supervisor.events_coop_checkpoint import (  # noqa: E402, F401 -- intentional public re-exports
    _COOP_CHECKPOINT_DROPPED,
    _COOP_CHECKPOINT_INFLIGHT,
    _COOP_CHECKPOINT_LOCK,
    _checkpoint_coop_roots_on_root_done,
    _maybe_checkpoint_coop_on_tree_quiescence,
    _spawn_coop_checkpoint,
)
from supervisor.events_evolution_done import (  # noqa: E402, F401 -- intentional public re-exports
    _handle_evolution_task_done,
)
from supervisor.events_project_routing import (  # noqa: E402, F401 -- intentional public re-exports
    _dispatch_ensure_project_scope,
    _emit_routing_receipt,
    _handle_ensure_project_scope,
    _handle_project_digest,
    _handle_promote_chat_to_task,
    _notify_host_initiated_refusal,
    _persist_promote_rejection,
    _prepare_promote_source_off_loop,
    _publish_routing_ack,
    _rollback_promoted_pending,
)
from supervisor.events_runtime_controls import (  # noqa: E402, F401 -- intentional public re-exports
    _handle_cancel_task,
    _handle_deep_self_review_request,
    _handle_free_storage,
    _handle_owner_message_injected,
    _handle_promote_to_stable,
    _handle_rollback_request,
    _handle_consciousness_wake_sooner,
    _handle_toggle_consciousness,
    _handle_toggle_evolution,
)
from supervisor.events_schedule_task import (  # noqa: E402, F401 -- intentional public re-exports
    VALID_SUBAGENT_MEMORY_MODES,
    _cleanup_rejected_worktree,
    _handle_schedule_task,
    _reject_schedule_task,
)
from supervisor.events_subagent_admission import (  # noqa: E402, F401 -- intentional public re-exports
    _GIT_UNBORN_HEAD,
    _active_subagent_count,
    _compose_subagent_text,
    _depth_reservation_admits,
    _external_workspace_head,
    _is_active_subagent_task,
    _iter_tree_subagent_tasks,
    _record_delegation_constraint,
    _resolve_subagent_constraint,
    _send_subagent_rejection,
    _subagent_cap_blocks,
    _subagent_rejection_meta,
    _subagent_scheduled_meta,
    _task_own_id,
    _validate_external_workspace,
)
from supervisor.events_task_done import (  # noqa: E402, F401 -- intentional public re-exports
    _PROVIDER_DEATH_NOTIFIED,
    _authoritative_terminal_cost,
    _finish_task_done_dispatch,
    _handle_task_done,
    _maybe_notify_provider_death,
    _resolve_lifecycle_fault,
    _task_done_durable_fault,
    _task_done_review_projection,
)
from supervisor.events_worker_reports import (  # noqa: E402, F401 -- intentional public re-exports
    _handle_acceptance_fence,
    _handle_chat_row_saved,
    _handle_log_event,
    _handle_mcp_call_answered,
    _handle_mcp_configuration_changed,
    _handle_mcp_signed_in,
    _handle_skill_lifecycle,
    _handle_task_dispatch_resolved,
    _handle_task_focus_updated,
    _handle_task_heartbeat,
    _handle_task_metrics,
    _handle_ui_i18n_updated,
    _handle_ui_preferences_changed,
    _handle_update_progress_changed,
    note_progress,
)
from supervisor.queue_transitions import (  # noqa: E402, F401 -- intentional public re-exports
    _close_campaign_after_owner_stop,
)
from supervisor.worker_owner_wait import handle_owner_wait  # noqa: E402
from supervisor.worker_pool_lifecycle import handle_worker_quiescent  # noqa: E402
from supervisor.conversation_lane import handle_direct_turn_bound, handle_direct_turn_phase, handle_task_named  # noqa: E402


def handle_presence_turn_initial(evt: Dict[str, Any], ctx: Any, *, ready_hint: bool = False) -> None:
    """A carrier published a continuing author's initial envelope (lazy: the dispatcher does not import Presence)."""
    from ouroboros.presence_carrier import handle_presence_turn_initial as handler

    handler(evt, ctx, ready_hint=ready_hint)


def handle_presence_turn_settled(evt: Dict[str, Any], ctx: Any) -> None:
    """A carrier's Presence turn ended: its Host waiter, row and slot are released (lazy, as above)."""
    from ouroboros.presence_carrier import handle_presence_turn_settled as handler

    handler(evt, ctx)

def _handle_peer_link_wake(evt: Dict[str, Any], ctx: Any) -> None:
    """Wake the server after a worker enqueue, exchange, task control, or link/place edit."""
    from ouroboros import peer_channel_queue

    root = str(evt.get("drive_root") or getattr(ctx, "DRIVE_ROOT", "") or "")
    if not root:
        return
    lid = str(evt.get("link_id") or "")
    if evt.get("reconcile_ssh") is True:
        from ouroboros import peer_ssh_manager

        # Retirement can wait for SSH to exit. It belongs to the server, not to its event-dispatch thread.
        target, args = (peer_ssh_manager.sync_link, (root, lid)) if lid else (peer_ssh_manager.sync_all, (root,))
        threading.Thread(target=target, args=args, name="peer-ssh-reconcile", daemon=True).start()
        return
    if lid:
        peer_channel_queue.trigger_link_flush(root, lid, external=True)
    else:
        peer_channel_queue.wake_for_task_control(root)


from supervisor.events_mind_controls import handle_mind_task_control

EVENT_HANDLERS = {
    "llm_usage": _handle_llm_usage,
    "owner_wait": handle_owner_wait,
    "worker_quiescent": handle_worker_quiescent,
    "peer_link_wake": _handle_peer_link_wake,
    # A conversation carrier's frames: its start phases for the census, its coined title.
    "direct_turn_phase": handle_direct_turn_phase,
    "direct_turn_bound": handle_direct_turn_bound,
    "task_named": handle_task_named,
    "presence_turn_initial": handle_presence_turn_initial,
    "presence_turn_settled": handle_presence_turn_settled,
    **_CEH,
    **_MWH,
    **_CDE,
    "main_llm_call_state": _handle_main_llm_call_state,
    "processing_standard_retry": _handle_processing_standard_retry,
    "work_lead": _handle_work_lead,
    "budget_pause": _handle_budget_pause,
    "budget_root_fence": _handle_budget_root_fence,
    "budget_resume_child": _handle_budget_resume_child,
    "mind_task_control": handle_mind_task_control,
    "task_heartbeat": _handle_task_heartbeat,
    "task_dispatch_resolved": _handle_task_dispatch_resolved,
    "task_focus_updated": _handle_task_focus_updated,
    "chat_row_saved": _handle_chat_row_saved,
    "ui_i18n_updated": _handle_ui_i18n_updated,
    "ui_preferences_changed": _handle_ui_preferences_changed,
    "mcp_signed_in": _handle_mcp_signed_in,
    "mcp_call_answered": _handle_mcp_call_answered,
    "update_progress_changed": _handle_update_progress_changed,
    "typing_start": _handle_typing_start,
    "send_message": _handle_send_message,
    "task_done": _handle_task_done,
    "task_metrics": _handle_task_metrics,
    "deep_self_review_request": _handle_deep_self_review_request,
    "promote_to_stable": _handle_promote_to_stable,
    "free_storage": _handle_free_storage,
    "free_storage_plan": _handle_free_storage,
    "rollback_request": _handle_rollback_request,
    # D06: the "schedule_task" key retired here had no producer anywhere in the
    # tree — it advertised a capability nothing could reach. The FUNCTION keeps
    # its name (its family and FUNCTION_DEBT key are pinned to it); only the
    # dead wire vocabulary is gone. supervisor/event_taxonomy.py declares the
    # pairing this closes.
    "schedule_subagent": _handle_schedule_task,
    "promote_chat_to_task": _handle_promote_chat_to_task,
    "ensure_project_scope": _dispatch_ensure_project_scope,
    "steer_task": _handle_steer_task,
    "message_undelivered": _handle_message_undelivered,
    "project_digest": _handle_project_digest,
    "cancel_task": _handle_cancel_task,
    "toggle_evolution": _handle_toggle_evolution,
    "consciousness_wake_sooner": _handle_consciousness_wake_sooner,
    "toggle_consciousness": _handle_toggle_consciousness,
    "owner_message_injected": _handle_owner_message_injected,
    "log_event": _handle_log_event,
    **_TELEMETRY_EVENT_HANDLERS,
    "skill_exec_finished": _handle_skill_lifecycle,
    "skill_exec_failed": _handle_skill_lifecycle,
    "acceptance_fence": _handle_acceptance_fence,
    "mcp_configuration_changed": _handle_mcp_configuration_changed,
}


def _event_shape(evt: Any) -> Dict[str, Any]:
    """A dropped frame's content-free facts: its body can hold a conversation's or owner's words."""
    if not isinstance(evt, dict):
        return {"value_type": type(evt).__name__}
    ids = {key: str(evt[key])[:128] for key in ("task_id", "parent_task_id", "root_task_id", "work_ref", "output_ref")
           if evt.get(key)}
    return {**ids, "event_keys": sorted(str(key)[:64] for key in evt)[:64],
            "value_chars": sum(len(value) for value in evt.values() if isinstance(value, str))}


def dispatch_event(evt: Dict[str, Any], ctx: Any, *, progress_writer=None, first_put: float | None = None) -> Any:
    """Dispatch one event; only a proven unsent progress row can ask for restoration."""
    if not isinstance(evt, dict):
        ctx.append_jsonl(
            ctx.DRIVE_ROOT / "logs" / "supervisor.jsonl",
            {
                "ts": utc_now_iso(),
                "type": "invalid_worker_event",
                "error": "event is not dict",
                **_event_shape(evt),
            },
        )
        return

    event_type = str(evt.get("type") or "").strip()
    if not event_type:
        ctx.append_jsonl(
            ctx.DRIVE_ROOT / "logs" / "supervisor.jsonl",
            {
                "ts": utc_now_iso(),
                "type": "invalid_worker_event",
                "error": "missing event.type",
                **_event_shape(evt),
            },
        )
        return

    handler = EVENT_HANDLERS.get(event_type)
    if handler is None:
        log.warning("No handler for worker event type %r — event dropped", event_type)
        ctx.append_jsonl(
            ctx.DRIVE_ROOT / "logs" / "supervisor.jsonl",
            {
                "ts": utc_now_iso(),
                "type": "unknown_worker_event",
                "event_type": event_type[:128],
                **_event_shape(evt),
            },
        )
        return

    try:
        if event_type == "send_message" and progress_writer is not None:
            from supervisor.event_observation import PROGRESS_LANE, event_lane, progress_lineage

            barrier = event_lane(evt) != PROGRESS_LANE
            if not barrier or evt.get("delivery_id"):
                outcome = handler(evt, ctx, progress_writer=progress_writer, first_put=None if barrier else first_put,
                                  progress_lineage=progress_lineage(evt, barrier=barrier))
            else:
                outcome = handler(evt, ctx)
        elif event_type == "task_done" and progress_writer is not None:
            outcome = handler(evt, ctx, progress_writer=progress_writer)
        else:
            outcome = handler(evt, ctx)
        if outcome is RETRY_PROGRESS:
            return RETRY_PROGRESS
    except Exception as e:
        # Surface the failure with a full traceback. Previously this only wrote a
        # repr(e) to supervisor.jsonl, so a crashing handler (e.g. an ImportError
        # in a task_done/heartbeat handler) was invisible and left the UI stuck.
        log.warning("Worker event handler %r failed: %s", event_type, e, exc_info=True)
        ctx.append_jsonl(
            ctx.DRIVE_ROOT / "logs" / "supervisor.jsonl",
            {
                "ts": utc_now_iso(),
                "type": "worker_event_handler_error",
                "event_type": event_type,
                **error_fields(e),
                **_event_shape(evt),  # the event's own task ids (content-free): the row stays attributable
            },
        )
