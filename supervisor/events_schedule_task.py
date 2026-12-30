"""The schedule_task admission gates and their refusals.

One owner for the facts the dispatch parent's schedule handler needs: the
chat-target gate, the depth and worker-pool gates, the active-child cap, the
composed queue payload, and every refusal path including worktree cleanup for
a rejected subagent. An acting child's workspace preparation runs these same
gates on a preparation lane (``supervisor/workspace_preparation.py``).
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Dict, Optional
from ouroboros.headless_status import ARTIFACT_STATUS_FAILED
from ouroboros.dialogue_provenance import PRESENCE_BINDING_AUTHORITY_KEY
from ouroboros.host_notice import phrase
from ouroboros.tool_capabilities import ACTING_SUBAGENT_MODE
from ouroboros.task_results import (
    STATUS_FAILED,
    new_task_id,
    write_task_result,
)
from ouroboros.utils import utc_now_iso
from supervisor.event_observation import PROGRESS_ANCESTORS_FIELD
from supervisor.events_subagent_admission import (
    _send_subagent_rejection,
)
from ouroboros.config import MAX_ACTIVE_SUBAGENTS_HARD_CAP
from ouroboros.config import get_max_active_subagents_per_root
from ouroboros.contracts.task_contract import build_task_contract
from ouroboros.contracts.task_contract import normalize_allowed_resources
from ouroboros.subagents import intended_lane as intended_subagent_lane, subagent_intent_fields
from ouroboros.task_results import STATUS_SCHEDULED
from ouroboros.tools.control_delegation import admitted_depth_cap
from ouroboros.tools.control_delegation import check_delegation_admission
from ouroboros.tools.control_delegation import durable_direct_child_count
from ouroboros.tools.control_delegation import stamp_depth_provenance
from supervisor.events_subagent_admission import _active_subagent_count
from supervisor.events_subagent_admission import _compose_subagent_text
from supervisor.events_subagent_admission import _named_notes_admission_refusal
from supervisor.events_subagent_admission import _record_delegation_constraint
from supervisor.events_subagent_admission import _resolve_subagent_constraint
from supervisor.events_subagent_admission import _subagent_cap_blocks
from supervisor.events_subagent_admission import _scheduled_notice, _subagent_scheduled_meta
from supervisor.log_addressing import bound_project_chat_id as _bound_project_chat_id
from supervisor.message_bus import coerce_chat_identity, notification_chat_route
from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID
from supervisor.task_dispatch import admitted_child_progress_ancestors, build_scheduled_task_payload as _build_scheduled_task_payload
import uuid
from types import SimpleNamespace

log = logging.getLogger(__name__)

# A control can arrive at the put or during a contended store wait. Both paths
# need the same owner sentence when the refusal itself could not be saved.
_UNRECORDED_ADMISSION = {
    "root_cancelled": "Subagent not scheduled: cancellation of its task tree has begun.",
    "root_owner_paused": "Subagent not scheduled: this task tree is paused.",
    "root_budget_fence": "Subagent not scheduled: the root budget is paused.",
    "preparation_marker_unwritable": "Subagent not scheduled: its admission boundary could not be recorded.",
    "preparation_interrupted_by_generation_exit": "Subagent not scheduled: workspace preparation stopped before admission.",
}


def _events():
    """The parent module, read at call time.

    The parent owns the rebindable module state and the members tests
    monkeypatch there; reading them through the module at each call keeps
    one binding, where a from-import would freeze the value this leaf saw
    at import time (the owner-approved D18/D33 mechanical exception).
    """
    from supervisor import events

    return events


VALID_SUBAGENT_MEMORY_MODES = frozenset({"forked", "empty"})


def _subagent_room_mode(ctx: Any, task: dict) -> tuple[str, Optional[tuple[str, str]]]:
    """A room removed during preparation retains the Project admission refusal."""
    from ouroboros.settings_integrity import live_subagents_mode

    try:
        return live_subagents_mode(task=task, drive_root=ctx.DRIVE_ROOT), None
    except ValueError as exc:
        if not task.get("project_id"):
            raise
        return "", ("project_routing_fence_lookup_failed",
                    f"Task not scheduled: Project state could not be checked: {exc}")


def _cleanup_rejected_worktree(tid: str, result_fields: Dict[str, Any], *, data_dir: Any = None) -> None:
    """Tear down a write surface provisioned for an acting subagent that is then
    rejected by a later gate, so rejected schedules never leak a worktree or an
    empty genesis project."""
    tc = result_fields.get("task_constraint") if isinstance(result_fields, dict) else None
    if not (isinstance(tc, dict) and tc.get("mode") == ACTING_SUBAGENT_MODE):
        return
    surface = str(tc.get("surface") or "")
    write_root = str(tc.get("write_root") or "").strip()
    if not write_root:
        return
    try:
        from ouroboros import genesis_project, subagent_worktrees

        if surface == "self_worktree":
            subagent_worktrees.remove_worktree(task_id=str(tid))
        elif surface == "genesis":
            genesis_project.remove_genesis_project(write_root, task_id=str(tid), data_dir=data_dir)
    except Exception:
        log.debug("Failed to clean up rejected acting write surface for %s", tid, exc_info=True)


def _reject_schedule_task(
    ctx: Any,
    *,
    tid: str,
    chat_id: int,
    delegation_role: str,
    parent_id: Any,
    root_task_id: str,
    role: str,
    result_fields: Dict[str, Any],
    detail: str,
    status: str = STATUS_FAILED,
    fallback: tuple[str, dict] = ("", {}),
    reason_code: Optional[str] = None,
    extra_fields: Optional[Dict[str, Any]] = None,
    persist_result: bool = True,
    preparation: Any = None,
) -> bool:
    """Clean up and notify a rejection, preserving an existing result when asked.

    A prepared child (``preparation``: its ``workspace_preparation`` claim) never
    crossed queue admission when refused here: its refusal is always attempted
    as the token-checked never-admitted receipt, which refuses to overwrite any
    row except the token's own request or unqueued receipt. Only after the receipt is
    that token's own copy disposed (then its child drive, both off the event
    loop); otherwise nothing is overwritten and the copy is freed only once
    another owner provably holds the row. A workspace child that never ran has
    no artifacts to finalize, so its artifact status is terminal (as the API
    refusal records it). Returns whether the refusal was durably confirmed.
    """
    log.warning("Rejecting scheduled task %s: %s", tid, detail)
    template, values = fallback
    notice_details = ""
    write_fields = {**result_fields, **(extra_fields or {})}
    if preparation is not None:
        write_fields.update(admission_outcome="never_admitted", artifact_status=ARTIFACT_STATUS_FAILED,
                            **preparation.refusal_fields())
        persist_result = True
    never_admitted = write_fields.get("admission_outcome") == "never_admitted"
    refusal_confirmed, stored = False, None
    if persist_result and not never_admitted:
        _cleanup_rejected_worktree(tid, result_fields, data_dir=getattr(ctx, "DRIVE_ROOT", None))
    if reason_code:
        write_fields["reason_code"] = reason_code
    if persist_result:
        try:
            from supervisor.task_admission import persist_never_admitted_refusal

            # ABI-3: a rejected schedule spent a confirmed zero — stamped
            # under the honest name (the retired alias is read-only).
            receipt = dict(result=detail, accounted_upper_bound_usd=0.0, **write_fields)
            if preparation is not None:
                # Rejoin only the chosen receipt. A closing generation must
                # still settle it; copy disposal and notice are not retried.
                stored = preparation.store_gate(functools.partial(
                    persist_never_admitted_refusal, ctx.DRIVE_ROOT, tid,
                    admission_token=preparation.token, **receipt), controls=False)
            else:
                write_refusal = persist_never_admitted_refusal if never_admitted else write_task_result
                stored = write_refusal(ctx.DRIVE_ROOT, tid, **({} if never_admitted else {"status": status}), **receipt)
            refusal_confirmed = True
        except Exception as exc:
            from supervisor.workspace_preparation import store_contention
            if preparation is not None and store_contention(exc):
                raise  # the same claim retains its refusal receipt and waits off Q
            log.warning("Failed to persist schedule rejection for %s", tid, exc_info=True)
            if preparation is not None:
                held = " Another owner now holds this request; nothing was overwritten."
                unrecorded = " The refusal was not recorded{}; recovery keeps the request."
                abandoned = preparation.abandon()
                notice_details = "" if abandoned else "scheduled_result_authority_unknown"
                if not template and not abandoned:
                    template, values = _UNRECORDED_ADMISSION.get(reason_code, ""), {}
                    if not template and preparation.crossed:
                        # The admission recheck can also return a dynamic reason (e.g. a project fence).
                        # Keep the evidence with the code, never in a generated translation key.
                        template, values = "Subagent not scheduled.", {}
                        notice_details = f"{detail}\n{notice_details}"
                if template:
                    template += held if abandoned else unrecorded.format("")
                else:  # pre-admission diagnostics with no owner sentence remain literal
                    detail += held if abandoned else unrecorded.format(f" ({notice_details})")
    if refusal_confirmed and never_admitted:
        if preparation is not None:
            preparation.after_refusal(functools.partial(_remove_refused_child_drive, ctx, tid))
        else:
            _cleanup_rejected_worktree(tid, result_fields, data_dir=getattr(ctx, "DRIVE_ROOT", None))
            _remove_refused_child_drive(ctx, tid)
    # A torn-down notification bus must not escape into the supervisor loop.
    try:
        if chat_id is not None:
            message, said = phrase("task_schedule_refused", template, details=notice_details, **values) if template else ("", {})
            if delegation_role == "subagent":
                # Keep the owner's sentence on the card, with a lost receipt's code in Details.
                recorded = stored if isinstance(stored, dict) else {}
                _send_subagent_rejection(
                    ctx,
                    chat_id,
                    tid=tid,
                    parent_id=parent_id,
                    root_task_id=root_task_id,
                    role=role,
                    status=status,
                    detail=message or detail, said=said,
                    # Selection and cognition carried by the request or its confirmed refusal receipt.
                    configured_subagent=result_fields.get("configured_subagent")
                    or recorded.get("configured_subagent"),
                    parent_cognitive_route=result_fields.get("parent_cognitive_route")
                    or recorded.get("parent_cognitive_route"),
                )
            elif message:
                ctx.send_with_budget(chat_id, f"⚠️ {message}", progress_meta=said,
                                     role="system", system_type="task_admission_notice")
    except Exception:
        log.warning("Failed to notify schedule rejection for %s", tid, exc_info=True)
    return refusal_confirmed


def _remove_refused_child_drive(ctx: Any, tid: str) -> None:
    try:
        from ouroboros.headless import remove_subagent_task_drive
        from supervisor.queue import task_settlement_interlock, task_settlement_liveness

        remove_subagent_task_drive(ctx.DRIVE_ROOT, tid, live=task_settlement_liveness,
                                   guard=task_settlement_interlock, admission_rollback=True)
    except Exception:
        log.warning("Refused child drive cleanup deferred for %s", tid, exc_info=True)


def _gate_view(ctx: Any, preparation: Any) -> Any:
    """The live maps on the event loop; off it, one copy taken under Q.

    A preparation runs this owner on its lane's thread while the loop and HTTP
    handlers mutate PENDING/RUNNING, so its gate reads never iterate the live
    maps; the final enqueue still revalidates under the same lock.
    """
    if preparation is None:
        return ctx
    from types import SimpleNamespace
    from supervisor import queue

    with queue._queue_lock:
        return SimpleNamespace(
            DRIVE_ROOT=getattr(ctx, "DRIVE_ROOT", ""),
            PENDING=list(getattr(ctx, "PENDING", queue.PENDING)),
            RUNNING=dict(getattr(ctx, "RUNNING", queue.RUNNING)),
            WORKERS=dict(getattr(ctx, "WORKERS", {}) or {}),
        )


def _direct_child_count(roots: list, parent_id: Any, tid: str, *, propagate_contention: bool = False) -> Optional[int]:
    """The supervisor's early count over every root: None when any root cannot prove it, which
    neither pre-check refuses; the interlocked re-check reads it again and defers contention."""
    counts = [durable_direct_child_count(root, parent_id, exclude_task_id=tid,
                                        propagate_contention=propagate_contention) for root in roots]
    return max(counts) if counts and all(count is not None for count in counts) else None


def _active_cap_state(root: str, parent: Any, pending: list, running: dict,
                      maximum: Optional[int]) -> tuple[bool, str]:
    """The soft queueing/depth reservation (only under the owner's number) and the hard refusal (always), shared by
    both checks."""
    blocked = _subagent_cap_blocks(root, parent, pending, running, maximum)
    if blocked and _active_subagent_count(root, pending, running) >= MAX_ACTIVE_SUBAGENTS_HARD_CAP:
        return True, ("Subagent rejected: hard active child limit "
                      f"({MAX_ACTIVE_SUBAGENTS_HARD_CAP}) exceeded for root_task_id={root}.")
    return blocked, ""


def _validated_event_executor_ref(evt: Dict[str, Any]) -> tuple[Dict[str, Any], str]:
    """Validate any carried executor_ref; a malformed or conflicting carrier refuses admission."""
    from ouroboros.workspace_executor_paths import extract_event_executor_ref

    try:
        return extract_event_executor_ref(evt), ""
    except ValueError as exc:
        return {}, f"Subagent rejected: invalid executor_ref: {exc}"


def _admit_event_executor_ref(
    evt: Dict[str, Any], ctx: Any, reject: Any, meta: Dict[str, Any],
) -> tuple[Dict[str, Any], bool]:
    """Validate event executor_ref before provisioning; reject never-admitted when malformed."""
    executor_ref, exec_err = _validated_event_executor_ref(evt)
    if not exec_err:
        return executor_ref, True
    reject(ctx, **meta, detail=exec_err, reason_code="invalid_executor_ref",
           extra_fields={"admission_outcome": "never_admitted"})
    return {}, False


def _resolve_admitted_subagent_constraint(
    ctx: Any, handle_out: Optional[Dict[str, Any]] = None, *, evt: Dict[str, Any], tid: str,
    requested_constraint: Any, workspace_root: str, workspace_mode: str, parent_id: Any,
    executor_ref: Dict[str, Any],
) -> tuple:
    """Guard Docker executor acting-surface coverage before and after constraint provisioning."""
    from ouroboros.tool_capabilities import LOCAL_READONLY_SUBAGENT_MODE
    from ouroboros.workspace_executor_paths import docker_acting_target_refusal, normalize_executor_ref

    readonly = {"mode": LOCAL_READONLY_SUBAGENT_MODE, "allow_enable": False, "allow_review": False}
    executor = normalize_executor_ref(executor_ref) if executor_ref else None
    if executor is not None and isinstance(requested_constraint, dict) and requested_constraint.get("mode") == ACTING_SUBAGENT_MODE:
        surface = str(requested_constraint.get("surface") or "").strip().lower()
        target = (str(requested_constraint.get("write_root") or workspace_root or "").strip()
                  if surface == "external_workspace" else "")
        if refusal := docker_acting_target_refusal(executor, surface=surface, write_root=target):
            return readonly, workspace_root, workspace_mode, f"Subagent rejected: {refusal}"
    constraint, resolved_ws, resolved_mode, reject_detail = _resolve_subagent_constraint(
        ctx, tid=tid, requested_constraint=requested_constraint, workspace_root=workspace_root,
        workspace_mode=workspace_mode, base_sha=str(evt.get("base_sha") or ""),
        parent_task_id=str(parent_id or ""), handle_out=handle_out)
    if not reject_detail and executor is not None and isinstance(constraint, dict) and constraint.get("mode") == ACTING_SUBAGENT_MODE:
        if refusal := docker_acting_target_refusal(
            executor, surface=str(constraint.get("surface") or ""),
            write_root=str(constraint.get("write_root") or resolved_ws or ""),
        ):
            _cleanup_rejected_worktree(tid, {"task_constraint": constraint}, data_dir=getattr(ctx, "DRIVE_ROOT", None))
            return readonly, workspace_root, workspace_mode, f"Subagent rejected: {refusal}"
    return constraint, resolved_ws, resolved_mode, reject_detail


def _admitted_child_project(evt: Dict[str, Any], ctx: Any, preparation: Any,
                            parent_id: Any) -> tuple[str, Optional[dict], Optional[tuple[str, str]], list, tuple[str, ...]]:
    """The room a requested child is admitted to with its basis, or the typed refusal ``(reason, detail)``, and
    the lineage rechecked at queue admission (``enqueue_task``'s ``_prepared_lineage``).

    Its producer prepared drive and inputs for the room its parent is in now: the room a binding of its lineage
    names, else the scope the parent runs in (``_child_project``). Any other room, or none where the parent has
    one, refuses it: a move since, an older producer or a request naming another. Once the parent left RUNNING its
    record, read strictly, names its room by a positive id (its own or its basis's) or, attested by its host
    (``host_unscoped``), none; a record that only lacks one proves no scope. A parent's basis is the child's only
    for the same room and only when admitted: a legacy stamp of an ancestor's recaptured room proves no admission
    for new work, and an absence it recorded is nothing to lend: what the registry says of that id is read anew (the
    parent's lease stays). The lineage is the parent's own: its confirmed retry, parent and root from its running row or
    stored record. Its actual ancestor IDs are returned separately for event ordering. Without a record
    only the parent id is known; an event's suggested root establishes no room. The saved row outranks the
    running row's top-level lineage, which after a Resume can carry client-written retry names."""
    from ouroboros.project_admission import (ProjectAdmissionError, child_project_lineage, host_unscoped,
                                         is_root_retry, lineage_project, merge_stored_lineage)
    from ouroboros.projects_registry import project_admission_view, validate_project_admission
    from ouroboros.task_results import load_task_result

    def gated(read: Any, *args: Any, **kwargs: Any) -> Any:  # a store read; on a preparation lane, through its gate
        call = functools.partial(read, ctx.DRIVE_ROOT, *args, **kwargs)
        return call() if preparation is None else preparation.store_gate(call)

    project_id = str(evt.get("project_id") or "").strip()
    running = getattr(ctx, "RUNNING", {})
    parent = (running.get(str(parent_id)) or {}).get("task") or {}
    lineage = [parent_id] if parent_id else []
    try:
        stored = gated(load_task_result, str(parent_id), strict=True) if parent_id else None
        if parent and is_root_retry(parent_id, parent):
            # The saved row outranks the running row's top-level lineage: after a Resume the running
            # row can carry client-written retry names the saved record does not have.
            facts = merge_stored_lineage(parent, stored) if stored else parent
            if stored and is_root_retry(parent_id, stored):
                # A saved root retry that names no predecessor itself leaves no authority for the
                # running row's copies; they are client-written and must not supply one.
                if not (stored.get("original_task_id") not in (None, "")
                        and stored.get("timeout_retry_from") not in (None, "")):
                    facts["original_task_id"] = ""
                    facts["timeout_retry_from"] = ""
                if stored.get("parent_task_id") in (None, ""):
                    facts["parent_task_id"] = ""
        else:
            facts = parent or stored or {}
        if is_root_retry(parent_id, facts):
            # A root retry has no physical parent, and its metadata may carry a client-written
            # parent/predecessor: the progress chain is just the physical parent itself.
            ancestors = (str(parent_id),)
        else:
            ancestors = admitted_child_progress_ancestors(parent_id, facts, running)
        lineage = child_project_lineage(parent_id, facts)
        bound = gated(lineage_project, lineage)
        basis = facts.get("_project_admission") if isinstance(facts.get("_project_admission"), dict) else {}
        # The parent's room now, as its producer read it: a binding of its lineage, else its own assigned one.
        current = bound or str(facts.get("project_id") or basis.get("project_id") or "").strip()
        if (current or parent or host_unscoped(facts)) and current != project_id:
            raise ProjectAdmissionError("project_routing_fence_changed", "The Project of this work changed while the "
                                        "subagent was prepared; scheduling it again prepares it for the current one.")
        if not project_id:
            return "", None, None, lineage, ancestors
        inherited = facts.get("_project_admission")  # a running row's, else the record a finished parent left
        if "_project_admission" in facts:
            validate_project_admission(inherited)
        if (isinstance(inherited, dict) and inherited.get("project_id") == project_id
                and not inherited.get("legacy_basis") and inherited["project"] is not None):
            return project_id, dict(inherited), None, lineage, ancestors
        return project_id, project_admission_view(ctx.DRIVE_ROOT, project_id, allow_unregistered=bound != project_id,
                                                  frozen=True), None, lineage, ancestors
    except (OSError, ValueError, RuntimeError) as exc:
        reason = exc.reason if isinstance(exc, ProjectAdmissionError) else "project_routing_fence_lookup_failed"
        words = str(exc) if reason == "project_routing_fence_changed" else f"Project state could not be checked: {exc}"
        return project_id, None, (reason, f"Task not scheduled: {words}"), lineage, ()


def _handle_schedule_task(evt: Dict[str, Any], ctx: Any, preparation: Any = None) -> None:
    """Admit one ``schedule_subagent`` request (the dispatcher's two-argument entry).

    On the event loop the entry only claims the request in memory and hands it to
    ``supervisor.workspace_preparation``, whose lane calls back with
    ``preparation`` (its claim) to run these same gates there; a host without a
    generation runs them inline. The gates compose the payload; its final
    admission (``_admit_scheduled_payload``) runs on the admission lane.
    """
    st = ctx.load_state()
    owner_chat_id = st.get("owner_chat_id")
    try:
        owner_chat_int = int(owner_chat_id or 0)
    except (TypeError, ValueError):
        owner_chat_int = 0
    # Membership, not truthiness (C4): an explicit 0 is the hidden partition the
    # producer stamped; only a MISSING id is absence and falls to the owner chat.
    chat_id = coerce_chat_identity(evt.get("chat_id"), owner_chat_int)
    tid = str(evt.get("task_id") or new_task_id())
    created_at = utc_now_iso() if not evt.get("task_id") else ""
    desc = str(evt.get("objective") or evt.get("description") or "").strip()
    expected_output = str(evt.get("expected_output") or "").strip()
    constraints = str(evt.get("constraints") or "").strip()
    role = str(evt.get("role") or "").strip()
    task_context = str(evt.get("context") or "").strip()
    parent_id = evt.get("parent_task_id")
    root_task_id = str(evt.get("root_task_id") or parent_id or tid)
    session_id = str(evt.get("session_id") or "")
    actor_id = str(evt.get("actor_id") or "ouroboros")
    delegation_role = str(evt.get("delegation_role") or "subagent")
    from supervisor import workspace_preparation
    admission_identity = dict(tid=tid, chat_id=chat_id, delegation_role=delegation_role,
                              parent_id=parent_id, root_task_id=root_task_id, role=role)
    if preparation is None and workspace_preparation.accept(evt, ctx, admission_identity):
        return
    reject = functools.partial(_reject_schedule_task, preparation=preparation)
    # Idempotency/ownership is checked before parsing for every scheduling role
    # so a malformed replay cannot terminalize an already-owned task id. Fresh
    # events still reach the typed depth rejection below before provisioning or
    # enqueue; events without an explicit id use the normal fresh-id path. A
    # storage gap here is the claim's lane's to retry; inline it propagates.
    from supervisor.task_admission import subagent_schedule_preflight
    preflight = functools.partial(subagent_schedule_preflight,
        ctx, evt, chat_id, delegation_role=delegation_role,
        admission_token=getattr(preparation, "token", ""), defer_contention=True,
    )
    if preflight() if preparation is None else preparation.store_gate(preflight):
        return
    from supervisor.task_admission import parse_schedule_task_depth

    parse_depth = functools.partial(parse_schedule_task_depth,
        ctx,
        evt,
        tid=tid,
        chat_id=chat_id,
        delegation_role=delegation_role,
        parent_id=parent_id,
        root_task_id=root_task_id,
        role=role,
        desc=desc,
        expected_output=expected_output,
        constraints=constraints,
        task_context=task_context,
        preparation=preparation, defer_contention=True,
    )
    depth, depth_rejected = parse_depth() if preparation is None else preparation.store_gate(parse_depth)
    if depth_rejected:
        return
    memory_mode = str(evt.get("memory_mode") or "").strip()
    drive_root = str(evt.get("drive_root") or "").strip()
    child_drive_root = str(evt.get("child_drive_root") or drive_root).strip()
    budget_drive_root = str(evt.get("budget_drive_root") or "").strip()
    root_cost_ceiling_usd = evt.get("root_cost_ceiling_usd")
    # Forward parent-requested intent; dispatch resolves it once.
    requested_model_lane = str(evt.get("requested_model_lane") or evt.get("model_lane") or "auto").strip() or "auto"
    parent_model_lane = str(evt.get("parent_model_lane") or "").strip()
    requested_executor = str(evt.get("requested_executor") or "").strip().lower() or "auto"
    intent = subagent_intent_fields(evt)
    intent.update(requested_model_lane=requested_model_lane, parent_model_lane=parent_model_lane,
                  requested_executor=requested_executor)
    # The event cannot supply the lane this admission has yet to verify.
    intent.pop("required_model_lane", None)
    task_group_id = str(evt.get("task_group_id") or "").strip()
    task_group = evt.get("task_group") if isinstance(evt.get("task_group"), dict) else {}
    subagent_envelope = evt.get("subagent_envelope") if isinstance(evt.get("subagent_envelope"), dict) else {}
    configured_subagent = evt.get("configured_subagent") if isinstance(evt.get("configured_subagent"), dict) else {}
    parent_cognitive_route = evt.get("parent_cognitive_route") if isinstance(evt.get("parent_cognitive_route"), dict) else {}
    task_constraint = evt.get("task_constraint") if isinstance(evt.get("task_constraint"), dict) else None
    required_capabilities = [
        str(item or "").strip().lower()
        for item in (evt.get("required_capabilities") if isinstance(evt.get("required_capabilities"), list) else [])
        if str(item or "").strip()
    ]
    workspace_root = str(evt.get("workspace_root") or "").strip()
    workspace_mode = str(evt.get("workspace_mode") or "").strip()
    project_id, project_basis, project_refusal, lineage, ancestors = _admitted_child_project(
        evt, ctx, preparation, parent_id)
    if project_refusal:
        reject(
            ctx, **admission_identity,
            result_fields={"project_id": project_id, "child_drive_root": child_drive_root,
                           "configured_subagent": configured_subagent,
                           "parent_cognitive_route": parent_cognitive_route},
            detail=project_refusal[1], reason_code=project_refusal[0],
            extra_fields={"admission_outcome": "never_admitted"})
        return
    executor_ref, exec_ok = _admit_event_executor_ref(evt, ctx, reject, {
        **admission_identity, "result_fields": {
            "child_drive_root": child_drive_root, "configured_subagent": configured_subagent,
            "parent_cognitive_route": parent_cognitive_route}})
    if not exec_ok:
        return
    acting_reject_detail = ""
    if delegation_role == "subagent":
        resolve = functools.partial(
            _resolve_admitted_subagent_constraint, ctx, evt=evt, tid=tid, requested_constraint=task_constraint,
            workspace_root=workspace_root, workspace_mode=workspace_mode, parent_id=parent_id, executor_ref=executor_ref)
        resolved = resolve() if preparation is None else preparation.prepare(resolve)
        if resolved is None:
            return  # a control, a closed generation or lost ownership already settled it
        task_constraint, workspace_root, workspace_mode, acting_reject_detail = resolved
    workspace_copy = {}
    if (not acting_reject_detail and isinstance(task_constraint, dict)
            and task_constraint.get("surface") == "self_worktree"):
        from ouroboros.workspace_copies import admitted_copy_metadata

        workspace_copy = admitted_copy_metadata(workspace_root)
    allowed_resources = normalize_allowed_resources(evt.get("allowed_resources") or {})
    task_contract = evt.get("task_contract") if isinstance(evt.get("task_contract"), dict) else build_task_contract({
        "id": tid,
        "type": "task",
        "description": desc,
        "objective": desc,
        "expected_output": expected_output,
        "constraints": constraints,
        "workspace_root": workspace_root,
        "workspace_mode": workspace_mode,
        "allowed_resources": allowed_resources,
        "parent_task_id": parent_id,
        "root_task_id": root_task_id,
        "session_id": session_id,
        "delegation_role": delegation_role,
    })
    if delegation_role == "subagent" and not acting_reject_detail:
        task_contract = {**task_contract, "workspace": {
            **task_contract.get("workspace", {}), "root": workspace_root, "mode": workspace_mode}}
    live_max_depth = _events().get_max_subagent_depth()
    max_depth = admitted_depth_cap(task_contract, live_max_depth)
    task_contract, depth_provenance = stamp_depth_provenance(
        task_contract,
        attempted_depth=depth,
        max_depth=max_depth,
    )
    result_fields = {
        **({"created_at": created_at} if created_at else {}),
        **({PROGRESS_ANCESTORS_FIELD: ancestors} if delegation_role == "subagent" and ancestors else {}),
        "parent_task_id": parent_id,
        "root_task_id": root_task_id,
        "session_id": session_id,
        "actor_id": actor_id,
        "delegation_role": delegation_role,
        "role": role,
        "description": desc,
        "objective": desc,
        "expected_output": expected_output,
        "constraints": constraints,
        "context": task_context,
        "workspace_root": workspace_root,
        "workspace_mode": workspace_mode, "project_id": project_id,
        "parent_workspace": evt.get("parent_workspace"), **({"executor_ref": executor_ref} if executor_ref else {}),
        **({"workspace_copy": workspace_copy} if workspace_copy else {}),
        **{key: evt[key] for key in ("directory_strategy", "scope_paths", "execution_timeout_sec") if key in evt},
        "allowed_resources": allowed_resources,
        "task_contract": task_contract,
        "depth_provenance": depth_provenance,
        "chat_id": chat_id,
        "memory_mode": memory_mode,
        "drive_root": drive_root,
        "child_drive_root": child_drive_root,
        "budget_drive_root": budget_drive_root,
        "root_cost_ceiling_usd": root_cost_ceiling_usd,
        "task_constraint": task_constraint,
        "required_capabilities": required_capabilities,
        "model_lane": requested_model_lane,
        **intent,
        "task_group_id": task_group_id,
        "task_group": task_group,
        "subagent_envelope": subagent_envelope,
        "configured_subagent": configured_subagent,
        "parent_cognitive_route": parent_cognitive_route,
    }
    view = _gate_view(ctx, preparation)
    parent_budget, count_roots, direct_child_count = {}, [], None
    if delegation_role == "subagent":
        parent_budget = _events()._parent_delegation_budget(
            view, parent_id, budget_drive_root or getattr(ctx, "DRIVE_ROOT", "")
        )
        count_roots = [budget_drive_root or getattr(ctx, "DRIVE_ROOT", "")]
        canonical_root = getattr(ctx, "DRIVE_ROOT", "")
        if canonical_root and str(canonical_root) != str(count_roots[0]):
            count_roots.append(canonical_root)
        direct_child_count = _direct_child_count(count_roots, parent_id, tid)
        room_mode, room_refusal = _subagent_room_mode(ctx, {
            "id": parent_id, "root_task_id": root_task_id, "project_id": project_id, "chat_id": chat_id,
            "metadata": {**(evt.get("origin_metadata") or {}),
                         **{key: evt[key] for key in (PRESENCE_BINDING_AUTHORITY_KEY,) if key in evt}}})
        if room_refusal:
            reject(ctx, tid=tid, chat_id=chat_id, delegation_role=delegation_role,
                   parent_id=parent_id, root_task_id=root_task_id, role=role, result_fields=result_fields,
                   reason_code=room_refusal[0], detail=room_refusal[1],
                   extra_fields={"admission_outcome": "never_admitted"})
            return
        rights = check_delegation_admission(
            parent_budget, room_mode=room_mode,
            direct_child_count=direct_child_count,
        )
        # An unknown count is the interlocked re-check's to decide (it defers contention).
        if not rights.ok and rights.reason_code != "delegation_rights_child_count_unknown":
            detail = f"Subagent rejected: {rights.reason_code}: {rights.detail}"
            result_fields["delegation_admission"] = {
                "status": "rejected",
                "reason_code": rights.reason_code,
                "direct_child_count": rights.direct_child_count,
            }
            reject(
                ctx,
                tid=tid,
                chat_id=chat_id,
                delegation_role=delegation_role,
                parent_id=parent_id,
                root_task_id=root_task_id,
                role=role,
                result_fields=result_fields,
                detail=detail,
                reason_code=rights.reason_code,
            )
            return
    if delegation_role == "subagent" and (not str(evt.get("objective") or "").strip() or not expected_output):
        detail = "Subagent rejected: schedule_subagent requires objective and expected_output."
        log.warning("Rejected subagent due to strict schedule_subagent schema violation: task_id=%s", tid)
        reject(
            ctx, tid=tid, chat_id=chat_id, delegation_role=delegation_role,
            parent_id=parent_id, root_task_id=root_task_id, role=role,
            result_fields={**result_fields, "objective": str(evt.get("objective") or "").strip()},
            detail=detail,
        )
        return

    if delegation_role == "subagent" and acting_reject_detail:
        log.warning("Acting subagent request rejected: task_id=%s detail=%s", tid, acting_reject_detail[:160])
        _record_delegation_constraint(
            root_task_id,
            task_id=tid,
            role=role,
            directive="block_surface",
            scope={"surface": str((task_constraint or {}).get("surface") or evt.get("write_surface") or "")},
            rationale=acting_reject_detail,
            advisory=True,
        )
        reject(
            ctx, tid=tid, chat_id=chat_id, delegation_role=delegation_role,
            parent_id=parent_id, root_task_id=root_task_id, role=role,
            result_fields=result_fields, detail=acting_reject_detail,
            reason_code=getattr(acting_reject_detail, "reason_code", None),  # only a refused folder's (WorkspaceRefusal)
        )
        return

    if delegation_role == "subagent" and (memory_mode not in VALID_SUBAGENT_MEMORY_MODES or not child_drive_root):
        detail = (
            "Subagent rejected: internal schedule_subagent events must use memory_mode=forked or empty "
            "and include a child_drive_root."
        )
        log.warning("Rejected subagent due to invalid child-drive contract: task_id=%s memory_mode=%s child_drive_root=%s", tid, memory_mode, child_drive_root)
        reject(
            ctx, tid=tid, chat_id=chat_id, delegation_role=delegation_role,
            parent_id=parent_id, root_task_id=root_task_id, role=role,
            result_fields=result_fields, detail=detail,
        )
        return

    # The lane an applicable, non-advisory require_lane constraint verified this
    # admission against (F9): stamped onto the child record so the dispatch-time
    # policy default cannot override the lane the gate just enforced.
    required_model_lane = ""
    reconciliation_inputs = None
    if delegation_role == "subagent":
        refusal = None
        try:
            from ouroboros.task_tree_ledger import open_delegation_constraints
            from ouroboros.tool_access import subagent_profile_satisfies
            from ouroboros.tools.control_delegation import effective_delegation_budget, profile_from_task_constraint

            constraint = task_constraint if isinstance(task_constraint, dict) else {}
            write_surface = str(constraint.get("surface") or "")
            _, missing_caps = subagent_profile_satisfies(
                profile_from_task_constraint(constraint), required_capabilities)
            try:
                # Missing capabilities already require rejection.
                constraints_for_tree = [] if missing_caps else open_delegation_constraints(root_task_id)
            except OSError:
                unreadable = ("Subagent not scheduled: could not read the ledger to check delegation limits. "
                              "Retry with a new request.")
                refusal = dict(reason_code="delegation_constraint_ledger_unreadable", detail=unreadable,
                               fallback=("Task {task_id} was not scheduled: the delegation-limit check "
                                         "could not read the coordination ledger.", {"task_id": tid}),
                               extra_fields={"admission_outcome": "never_admitted"})
            else:
                current_inputs = dict(
                    missing_capabilities=missing_caps, unresolved_constraints=constraints_for_tree,
                    write_surface=write_surface, role=role, requested_lane=requested_model_lane,
                    intended_lane=intended_subagent_lane(requested_model_lane, parent_model_lane),
                )
                decision = effective_delegation_budget(
                    task_contract.get("delegation_budget"), **current_inputs,
                    active_child_count=_active_subagent_count(root_task_id, getattr(view, "PENDING", []), getattr(view, "RUNNING", {})),
                )
                reconciliation_inputs = current_inputs
                if not decision.ok:
                    refusal = dict(reason_code=decision.reason_code,
                                   detail=f"Subagent rejected: {decision.reason_code}: {decision.detail}")
                elif decision.budget:
                    task_contract = {**task_contract, "delegation_budget": decision.budget}
                    result_fields["task_contract"] = task_contract
                required_model_lane = decision.required_lane
        except Exception:
            log.debug("Delegation reconciliation failed open for %s", tid, exc_info=True)
        if refusal:
            reject(ctx, **admission_identity, result_fields=result_fields, **refusal)
            return
    intent["required_model_lane"] = required_model_lane
    result_fields.update(intent)

    if depth > max_depth:
        detail = f"Subagent rejected: subtask depth limit ({max_depth}) exceeded."
        log.warning("Rejected task due to depth limit: depth=%d, desc=%s", depth, desc[:100])
        reject(
            ctx, tid=tid, chat_id=chat_id, delegation_role=delegation_role,
            parent_id=parent_id, root_task_id=root_task_id, role=role,
            result_fields=result_fields,
            detail=detail,
            fallback=("Task rejected: subtask depth limit ({limit}) exceeded.", {"limit": max_depth}),
        )
        return

    # Fail fast when the worker pool is disabled (readiness exhaustion put the
    # supervisor in direct-chat mode). Without this, the task is written as
    # 'scheduled' and enqueued but nothing can ever run it — a permanent "ghost"
    # the parent keeps polling. Give the parent a clear terminal signal instead
    # so it can do the work inline.
    if desc and not (getattr(view, "WORKERS", {}) or {}):
        reject(
            ctx, tid=tid, chat_id=chat_id, delegation_role=delegation_role,
            parent_id=parent_id, root_task_id=root_task_id, role=role,
            result_fields=result_fields,
            detail=(
                "Subagent not scheduled: the worker pool is currently unavailable "
                "(workers_unavailable), likely disabled after repeated worker crashes "
                "(direct-chat mode). It was NOT left scheduled — do the work inline "
                "yourself, or retry after /restart."
            ),
            reason_code="workers_unavailable",
            fallback=("Task {task_id} not scheduled: worker pool unavailable.", {"task_id": tid}),
        )
        return
    if not desc:
        return
    request = SimpleNamespace(
        evt=evt, tid=tid, chat_id=chat_id, desc=desc, expected_output=expected_output, constraints=constraints,
        role=role, task_context=task_context, parent_id=parent_id, root_task_id=root_task_id,
        session_id=session_id, actor_id=actor_id, delegation_role=delegation_role, memory_mode=memory_mode,
        drive_root=drive_root, child_drive_root=child_drive_root, budget_drive_root=budget_drive_root,
        root_cost_ceiling_usd=root_cost_ceiling_usd, task_constraint=task_constraint,
        workspace_root=workspace_root, workspace_mode=workspace_mode, workspace_copy=workspace_copy,
        allowed_resources=allowed_resources, task_contract=task_contract, depth=depth, max_depth=max_depth,
        result_fields=result_fields, intent=intent, requested_model_lane=requested_model_lane,
        task_group_id=task_group_id, task_group=task_group, subagent_envelope=subagent_envelope,
        configured_subagent=configured_subagent, parent_cognitive_route=parent_cognitive_route,
        required_capabilities=required_capabilities, project_id=project_id, project_basis=project_basis,
        prepared_lineage=lineage, parent_budget=parent_budget, count_roots=count_roots,
        direct_child_count=direct_child_count, reconciliation_inputs=reconciliation_inputs, reject=reject,
        executor_ref=executor_ref)
    step = functools.partial(_admit_scheduled_payload, ctx, preparation, request)
    if preparation is None:
        step()
    else:
        preparation.admit(step)


def _admitted_cognitive_route(ctx: Any, r: SimpleNamespace) -> Optional[dict]:
    """Reject a malformed new carrier through the ordinary admission rollback."""
    from ouroboros.subagent_runtime import SubagentSelectionError
    from ouroboros.supervisor_route import validate_cognitive_route

    try:
        return validate_cognitive_route(r.parent_cognitive_route)
    except SubagentSelectionError as exc:
        r.reject(ctx, tid=r.tid, chat_id=r.chat_id, delegation_role=r.delegation_role,
                 parent_id=r.parent_id, root_task_id=r.root_task_id, role=r.role,
                 result_fields=r.result_fields, detail=exc.detail, reason_code=exc.code)
        return None


def _admit_scheduled_payload(ctx: Any, preparation: Any, r: SimpleNamespace) -> None:
    """The composed request's final admission: the receipt-then-put interlock, its refusals, the
    scheduled notice and the snapshot. On a claim this runs on the admission lane."""
    from supervisor.queue import PENDING as QUEUE_PENDING, RUNNING as QUEUE_RUNNING
    from supervisor.task_admission import enqueue_subagent_with_scheduled_result, scheduled_admission_rejection

    cognitive_route = _admitted_cognitive_route(ctx, r)
    if cognitive_route is None:
        return
    tid, delegation_role, root_task_id, parent_id, role = r.tid, r.delegation_role, r.root_task_id, r.parent_id, r.role
    view = _gate_view(ctx, preparation)
    pending_ref = getattr(ctx, "PENDING", QUEUE_PENDING)  # the live list admission may roll back
    pending_view = getattr(view, "PENDING", pending_ref)
    running_view = getattr(view, "RUNNING", QUEUE_RUNNING)
    max_active = get_max_active_subagents_per_root()
    queued_behind_active_cap = False
    if delegation_role == "subagent":
        queued_behind_active_cap, detail = _active_cap_state(
            root_task_id, parent_id, pending_view, running_view, max_active)
        if detail:
            log.warning("Rejected subagent due to hard active child cap: root=%s desc=%s", root_task_id, r.desc[:100])
            r.reject(ctx, tid=tid, chat_id=r.chat_id, delegation_role=delegation_role, parent_id=parent_id,
                     root_task_id=root_task_id, role=role, result_fields=r.result_fields, detail=detail,
                     reason_code="active_subagent_hard_cap")
            return

    # Assignment, not admission, proves achieved depth.
    admitted_task_contract, admitted_depth_provenance = stamp_depth_provenance(
        r.task_contract, attempted_depth=r.depth, max_depth=r.max_depth, achieved_depth=None)
    evt = r.evt
    task = _build_scheduled_task_payload({
        "tid": tid, "chat_id": r.chat_id, "desc": r.desc, "expected_output": r.expected_output,
        "constraints": r.constraints, "role": role, "task_context": r.task_context, "depth": r.depth,
        "root_task_id": root_task_id, "session_id": r.session_id, "actor_id": r.actor_id,
        "delegation_role": delegation_role, "memory_mode": r.memory_mode, "drive_root": r.drive_root,
        "child_drive_root": r.child_drive_root, "budget_drive_root": r.budget_drive_root,
        "root_cost_ceiling_usd": r.root_cost_ceiling_usd, "task_constraint": r.task_constraint,
        "workspace_root": r.workspace_root, "workspace_mode": r.workspace_mode,
        "parent_workspace": evt.get("parent_workspace"),
        **({"executor_ref": r.executor_ref} if r.executor_ref else {}),
        **({"workspace_copy": r.workspace_copy} if r.workspace_copy else {}),
        **{key: evt[key] for key in ("directory_strategy", "scope_paths", "execution_timeout_sec") if key in evt},
        "project_id": r.project_id, "allowed_resources": r.allowed_resources,
        "task_contract": admitted_task_contract, "depth_provenance": admitted_depth_provenance,
        "required_capabilities": r.required_capabilities, "model_lane": r.requested_model_lane,
        **r.intent, "task_group_id": r.task_group_id, "task_group": r.task_group,
        "subagent_envelope": r.subagent_envelope, "configured_subagent": r.configured_subagent,
        "parent_cognitive_route": cognitive_route, "parent_id": parent_id,
        "origin_metadata": evt.get("origin_metadata"),
        **({"presence_binding_authority": evt["presence_binding_authority"]}
           if "presence_binding_authority" in evt else {}),
    })
    if delegation_role == "subagent" and (detail := _named_notes_admission_refusal(ctx, task)):
        r.reject(ctx, tid=tid, chat_id=r.chat_id, delegation_role=delegation_role, parent_id=parent_id,
                 root_task_id=root_task_id, role=role, result_fields=r.result_fields, detail=detail,
                 reason_code="knowledge_note_unresolved")
        return
    task["text"] = _compose_subagent_text(  # the first input names the notes only after that check
        r.desc, role=role, expected_output=r.expected_output, constraints=r.constraints, context=r.task_context,
        task_constraint=r.task_constraint, selected_inputs=r.intent.get("prepared_input_files"),
        named_notes=r.intent.get("knowledge_notes"), session=r.intent.get("requested_executor") == "harness",
        delegation_budget=admitted_task_contract.get("delegation_budget") if isinstance(admitted_task_contract, dict) else None,
    ) if delegation_role == "subagent" else r.desc
    if r.project_basis is not None:
        task["_project_admission"] = r.project_basis
    task["_prepared_lineage"] = [str(i) for i in r.prepared_lineage if i]  # under Q: refuses a move, keeps its room
    if ancestors := r.result_fields.get(PROGRESS_ANCESTORS_FIELD):
        task[PROGRESS_ANCESTORS_FIELD] = ancestors
    direct_child_count = r.direct_child_count
    scheduled_failure_reason = scheduled_failure_detail = ""
    persist_scheduled_failure = False
    if delegation_role == "subagent":
        from ouroboros.tools.control_delegation import effective_delegation_budget
        from supervisor import workspace_preparation

        room_mode = "auto"
        room_refusal = None

        def durable_child_count() -> Any:
            # Read on the lane, outside Q: the declared rights stay the same, current
            # counts cannot be borrowed from the pre-preparation queue snapshot.
            nonlocal direct_child_count, room_mode, room_refusal
            room_mode, room_refusal = _subagent_room_mode(ctx, task)
            if room_refusal:
                return direct_child_count
            direct_child_count = _direct_child_count(
                r.count_roots, parent_id, tid,
                propagate_contention=preparation is not None or not workspace_preparation._requests_preparation(evt))
            return direct_child_count

        def recheck_child_admission(count: Any) -> tuple[str, str]:
            # Under Q, memory only, with the count the lane read.
            nonlocal queued_behind_active_cap, max_active
            if room_refusal:
                return room_refusal
            rights = check_delegation_admission(r.parent_budget, direct_child_count=count, room_mode=room_mode)
            if not rights.ok:
                return rights.reason_code, f"Subagent rejected: {rights.reason_code}: {rights.detail}"
            running = getattr(ctx, "RUNNING", QUEUE_RUNNING)
            if r.reconciliation_inputs is not None:
                decision = effective_delegation_budget(
                    admitted_task_contract.get("delegation_budget", {}), **r.reconciliation_inputs,
                    active_child_count=_active_subagent_count(root_task_id, pending_ref, running))
                if not decision.ok:
                    return decision.reason_code, f"Subagent rejected: {decision.reason_code}: {decision.detail}"
            max_active = get_max_active_subagents_per_root()  # the notice and feed name the number that decided
            queued_behind_active_cap, detail = _active_cap_state(
                root_task_id, parent_id, pending_ref, running, max_active)
            return ("active_subagent_hard_cap" if detail else ""), detail

        (admitted, scheduled_failure_reason, scheduled_failure_detail, persist_scheduled_failure,
         ) = enqueue_subagent_with_scheduled_result(
            ctx, task, result_fields=r.result_fields, admitted_task_contract=admitted_task_contract,
            admitted_depth_provenance=admitted_depth_provenance, direct_child_count=direct_child_count,
            pending_ref=pending_ref, preparation=preparation, recheck_child_admission=recheck_child_admission,
            durable_child_count=durable_child_count,
            transition_id=evt.setdefault("_scheduled_transition_id", uuid.uuid4().hex),
        )
    else:
        admitted = ctx.enqueue_task(task)
    if isinstance(admitted, dict) and admitted.get("_admission_blocked"):
        r.reject(ctx, tid=tid, chat_id=r.chat_id, delegation_role=delegation_role, parent_id=parent_id,
                 root_task_id=root_task_id, role=role, result_fields=r.result_fields,
                 **scheduled_admission_rejection(admitted, project_id=r.project_id, root_task_id=root_task_id))
        return
    if isinstance(admitted, dict) and admitted.get("_admission_uncertain"):
        ctx.persist_queue_snapshot(reason="schedule_subagent_receipt_unconfirmed")
        log.warning("%s: %s", tid, admitted["_admission_uncertain"])
        return
    if scheduled_failure_reason:
        if scheduled_failure_reason == "scheduled_event_replay":
            if preparation is not None:
                preparation.abandon()  # another owner holds the row: free only this token's copy
            return
        r.result_fields["delegation_admission"] = {
            "status": "rejected", "reason_code": scheduled_failure_reason, "direct_child_count": direct_child_count,
        }
        r.reject(ctx, tid=tid, chat_id=r.chat_id, delegation_role=delegation_role, parent_id=parent_id,
                 root_task_id=root_task_id, role=role, result_fields=r.result_fields,
                 detail=scheduled_failure_detail, reason_code=scheduled_failure_reason,
                 persist_result=persist_scheduled_failure)
        ctx.persist_queue_snapshot(reason="schedule_subagent_receipt_rollback")
        return
    if delegation_role == "subagent" and queued_behind_active_cap:
        _record_delegation_constraint(
            root_task_id, task_id=tid, role=role, directive="cap_children",
            scope={"max_children": max_active},
            rationale=f"Queued behind active subagent cap {max_active}; wait for a slot before additional fan-out.",
            advisory=True,
        )
    if delegation_role != "subagent":
        r.result_fields["task_contract"] = admitted_task_contract
        r.result_fields["depth_provenance"] = admitted_depth_provenance
        try:
            write_task_result(ctx.DRIVE_ROOT, tid, STATUS_SCHEDULED, **r.result_fields,
                              result="Task accepted and scheduled.")
        except Exception:
            log.warning("Failed to persist scheduled task status for %s", tid, exc_info=True)
    progress_meta = {
        "root_task_id": root_task_id,
        "parent_task_id": parent_id,
        "delegation_role": delegation_role,
        "task_group_id": r.task_group_id,
        "required_capabilities": r.required_capabilities,
        "requested_model_lane": r.requested_model_lane,
        # v6.82 (P5): host-attested cancelability, ROOTS ONLY. Every task
        # admitted here is a supervisor-queue task the cancel endpoint can
        # reach, but the marker exists to gate the ROOT card's "Cancel run"
        # button — a subagent row must never carry it (its card is a child
        # card, and a lineage-less replay of a marked child row could mint a
        # root-shaped card with a live Cancel). Direct-chat turns never pass
        # through this path (or RUNNING).
        "cancelable": delegation_role != "subagent",
    }
    view = _gate_view(ctx, preparation)
    if delegation_role == "subagent":
        progress_meta.update(_subagent_scheduled_meta(
            tid=tid, role=role, task_constraint=r.task_constraint,
            task_group_id=r.task_group_id, requested_model_lane=r.requested_model_lane,
            active_subagent_count=_active_subagent_count(
                root_task_id, getattr(view, "PENDING", pending_ref), getattr(view, "RUNNING", running_view)),
            max_active_subagents=max_active, configured_subagent=r.configured_subagent,
        ))
        progress_meta["parent_cognitive_route"] = cognitive_route
        from ouroboros.supervisor_route import cognitive_route_provenance

        # The choice in the words dispatch tells the nanny, so the queued card and every later frame name it alike.
        if provenance := cognitive_route_provenance(cognitive_route):
            progress_meta["coordinator_provenance"] = provenance
        coordinator_model = cognitive_route.get("model")
        if isinstance(coordinator_model, str) and coordinator_model.strip():
            from ouroboros.subagent_runtime import cognitive_route_billing_basis

            # A queued card can name the stamped route's basis, but has no accepted call or amount.
            coordinator, billing = cognitive_route_billing_basis(
                coordinator_model, use_local=cognitive_route.get("use_local_model", False),
            )
            progress_meta.update(coordinator_route=coordinator, coordinator_billing=billing)
        if queued_behind_active_cap:
            progress_meta["queued_behind_active_cap"] = True
    else:
        progress_meta["task_event"] = "scheduled"
    from supervisor.worker_pool_lifecycle import acting_room

    saturated = acting_room(getattr(view, "WORKERS", {}) or {}, getattr(view, "RUNNING", {}) or {}) == 0
    if saturated:
        progress_meta["worker_saturation_warning"] = True  # the owner's cap counts acting tasks, not processes
    # A subagent's scheduled notice routes to its root project thread by lineage (C4.4); else its own chat, the hidden partition included (membership, not truthiness).
    _notice_chat = notification_chat_route(
        (_bound_project_chat_id(ctx, tid, parent_id, root_task_id) or None)
        if delegation_role == "subagent" else None,
        r.chat_id,
    )
    # A LIVE toast needs a chat a human reads. The hidden partition has none,
    # and a headless run's progress log is a benchmark trajectory input, so a
    # host toast there would be published as the agent's own narration. The
    # durable record still keeps the true address (row_chat_identity).
    if _notice_chat is not None and _notice_chat != HIDDEN_CHAT_ID:
        text, said = _scheduled_notice(tid, r.desc, role, delegation_role == "subagent", saturated,
                                       max_active if queued_behind_active_cap else None)
        progress_meta.update({"notice": said["notice"]})
        ctx.send_with_budget(
            _notice_chat, text, is_progress=True, task_id=tid, progress_meta=progress_meta,
            role="system", system_type="task_scheduled")
    ctx.persist_queue_snapshot(reason="schedule_subagent_event")
