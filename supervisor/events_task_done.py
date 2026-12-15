"""Resolution of a task's terminal event into durable truth and delivery.

Owns the authoritative terminal cost projection, the lifecycle-fault lane for a
terminal that arrived without a usable result, the durable-write fault lane,
and the single dispatch that delivers the final answer and releases the slot.
"""

from __future__ import annotations

import logging
import pathlib
from typing import Any, Dict

from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID
from ouroboros.cost_projection import carry_cost_meta, with_cost_aliases
from ouroboros.host_notice import phrase
from ouroboros.outcomes import (
    EXECUTION_DEGRADED,
    EXECUTION_INFRA_FAILED,
    infra_failed_axes,
    normalize_outcome_axes,
)
from ouroboros.post_task_checkpoint import post_task_synthesis_is_open
from ouroboros.project_completion_facts import recorded_task_name
from ouroboros.project_naming import summary_name_word
from ouroboros.subagent_messages import requested_executor_route, subagent_message_meta
from ouroboros.task_carrier import admitted_opening
from ouroboros.task_finalization import quiet_finish, schedule_report_fields, send_provider_death_notice, work_label
from ouroboros.task_results import (
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_REJECTED_DUPLICATE,
    load_task_result,
    resolve_task_lineage,
    write_task_result,
)
from ouroboros.unanswered_owner_mail import settle_unanswered_owner_words as settle_unanswered
from ouroboros.utils import append_jsonl, truncate_for_log, utc_now_iso
from supervisor.message_bus import notification_chat_route, row_chat_identity


def _events():
    """The parent module, read at call time.

    The parent owns the rebindable module state and the members tests
    monkeypatch there; reading them through the module at each call keeps
    one binding, where a from-import would freeze the value this leaf saw
    at import time (the owner-approved D18/D33 mechanical exception).
    """
    from supervisor import events

    return events


log = logging.getLogger(__name__)
_ANY_ROW = object()  # ``row`` unset: its caller read no RUNNING row, so the current one is released

# A configured actor that finished without its physical leaf: the lifecycle is
# `completed`, the execution axis is degraded. The axis is the SSOT
# (`outcomes._apply_actor_first_terminal_projection` stamps it from these same
# reason codes); the codes are carried here only so a terminal that reports the
# reason without axes still reads honestly.
_DEGRADED_TERMINAL_REASONS = frozenset({"configured_actor_incomplete", "configured_actor_unknown"})


def _finished_with_warnings(
    task_done_event: Dict[str, Any], result: Dict[str, Any] | None = None,
) -> bool:
    """True when a `completed` lifecycle actually ended with warnings.

    The chat line used to take its icon and verb from the lifecycle alone, so a
    child that never ran its leaf still read as "✅ … completed" while the web
    card showed a warning. Mirroring only the EXECUTION axis fixed half of that
    (#1087): a child degraded on its objective, its review or its artifacts — the
    other axes the card folds — still read as a clean completion. The shared
    normalized projection (`project_dialogue.outcome_phase`, the host twin of
    `taskOutcomeSeverity` that web/tests/fixtures/outcome_phase_parity.json pins)
    answers the whole question instead, over the result AND the event.

    PRECEDENCE IS THE CALLER'S: this only says "warnings", never which lifecycle
    word the row uses — a cancelled or failed child keeps its own status display.
    The axis/reason fallbacks below stay for a frame the shared projection cannot
    settle (an open post-task checkpoint reads as still working, not as an
    outcome), so a degraded frame never silently loses its warning.
    """
    from ouroboros.project_dialogue import outcome_phase

    record = result if isinstance(result, dict) else {}
    phase = outcome_phase(record, task_done_event)
    if phase == "warn":
        return True
    if phase in {"error", "cancelled"}:
        return False
    axes = task_done_event.get("outcome_axes")
    execution = axes.get("execution") if isinstance(axes, dict) else None
    if isinstance(execution, dict) and str(execution.get("status") or "") == EXECUTION_DEGRADED:
        return True
    return str(task_done_event.get("reason_code") or "") in _DEGRADED_TERMINAL_REASONS


def _completed_lifecycle_display(
    task_done_event: Dict[str, Any], result: Dict[str, Any] | None = None,
) -> str | None:
    """The verb for a `completed` lifecycle whose OUTCOME is not clean.

    #1087: the card and Telegram fold the axes into one phase; the chat line
    must speak the same word. A completed lifecycle can still end `error` (a
    failed review, objective or artifacts), and `_finished_with_warnings`
    deliberately answers False for that phase — so answering only "warnings"
    let such a child read "✅ … completed". Returns None for a clean outcome.
    Lifecycle-keyed fields (`subagent_event`, progress_meta `status`) are never
    touched: only what the human line SAYS follows the phase.
    """
    from ouroboros.project_dialogue import outcome_phase

    record = result if isinstance(result, dict) else {}
    phase = outcome_phase(record, task_done_event)
    if phase == "error":
        return "finished with a failed outcome"
    if phase == "cancelled":
        return "stopped"
    if _finished_with_warnings(task_done_event, record):
        return "finished with warnings"
    return None


def _terminal_cost_lineage(task_id: str, task: dict, result: dict, evt: dict) -> dict:
    """The result-derived scopes used by projection and its write-boundary check."""
    from ouroboros.task_results import resolve_task_lineage

    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    fields = {key: result.get(key) or task.get(key) or evt.get(key) for key in (
        "root_task_id", "parent_task_id", "delegation_role", "original_task_id", "timeout_retry_from",
    )}
    return resolve_task_lineage(task_id, metadata=metadata, **fields)



def _authoritative_terminal_cost(
    task_id: str, task: Dict[str, Any], result: Dict[str, Any], evt: Dict[str, Any], drive_root: pathlib.Path,
    *, breakdown: Dict[str, Any] | None = None, canonical_only: bool = False,
) -> Dict[str, Any]:
    """Project terminal cost; canonical_only forbids import/read fallback from a probe."""
    from ouroboros.cost_projection import (
        COST_SCOPE_ROOT_TREE,
        build_cost_presentation,
        honest_accounted_amount,
    )
    from supervisor.state import reconstruct_task_cost

    authority_root = pathlib.Path(task.get("budget_drive_root") or drive_root)
    if (breakdown is not None or canonical_only) and authority_root.resolve() != pathlib.Path(drive_root).resolve():
        if canonical_only:
            raise ValueError("Cost probe lost canonical monetary authority")
        breakdown = None  # A split/copyback task keeps its canonical monetary authority.
    if canonical_only and breakdown is None:
        raise ValueError("Cost probe requires a prefetched canonical breakdown")
    projection = reconstruct_task_cost(task_id, fields=True, drive_root=authority_root, custody_root=drive_root,
                                       **({"breakdown": breakdown} if breakdown is not None else {}))
    lineage = _terminal_cost_lineage(task_id, task, result, evt)
    is_root = bool(lineage["is_root_task"])
    if is_root and projection.get("cost_accounting_status") == "available":
        try:
            from ouroboros.usage_accounting import usage_breakdown

            root_id = str(lineage["root_task_id"] or task_id)
            if breakdown is None:
                subtree = usage_breakdown(authority_root, root_task_id=root_id, custody_root=drive_root, include_custody=True)
            else:
                from ouroboros._usage_rows import _breakdown_bucket, _with_integrity

                subtree = breakdown["by_root"].get(root_id)
                if subtree is None:
                    subtree = _with_integrity(_breakdown_bucket(()), bool(breakdown.get("integrity_degraded")))
            subtree_final = bool(subtree.get("cost_final"))
            subtree_amount = honest_accounted_amount(subtree)
            projection.update({
                "accounted_upper_bound_usd_with_children": (
                    round(subtree_amount, 6) if subtree_amount is not None else None
                ),
                "cost_with_children_partial": not subtree_final,
                "cost_final": bool(projection.get("cost_final") and subtree_final),
                # THIRD site of the same class: `non_final_rows` is `cost_final`'s
                # DISCLOSED CAUSE and rides with it by contract (task_results.py), but
                # the root branch narrowed `cost_final` against the SUBTREE and then
                # left the row count describing this task alone — so a root turned
                # non-final purely by a child's open row reported a cause of 0, a flag
                # no reader could reconstruct.
                "non_final_rows": int(subtree.get("non_final_rows") or 0),
                "cost_presentation": build_cost_presentation(subtree, scope=COST_SCOPE_ROOT_TREE),
                **({"cost_custody": subtree["cost_custody"]} if "cost_custody" in subtree else {}),
            })
        except Exception:
            log.error("Root subtree cost authority unavailable for %s", task_id, exc_info=True)
            projection.update({
                "cost_accounting_status": "unavailable", "cost_final": False,
                "cost_accounting_error": "ledger_unavailable",
                "accounted_upper_bound_usd": None,
                "accounted_upper_bound_usd_with_children": None,
                "cost_with_children_partial": True,
                "cost_presentation": None,
            })
    elif not is_root:
        from ouroboros.cost_projection import resolve_cost_pair

        present, rollup = resolve_cost_pair(
            result, "accounted_upper_bound_usd_with_children", "cost_usd_with_children")
        if not present:
            present, rollup = resolve_cost_pair(
                evt, "accounted_upper_bound_usd_with_children", "cost_usd_with_children")
        if present:
            projection["accounted_upper_bound_usd_with_children"] = rollup
            # A child pipeline mirrors its OWN bound into the rollup key (it never
            # walks descendants), so for a leaf that mirror carries no second
            # scope and the own facts stand. A child that ran descendants, or a
            # rollup that differs from the own bound, is a subtree without
            # same-scope row facts: an own carrier must not replace it.
            swarm = result.get("swarm_efficiency")
            fanned_out = isinstance(swarm, dict) and int(swarm.get("subagent_count") or 0) > 0
            own_bound = projection.get("accounted_upper_bound_usd")
            if fanned_out or (rollup is not None and rollup != own_bound):
                projection["cost_presentation"] = None
        projection["cost_with_children_partial"] = bool(
            result.get("cost_with_children_partial", evt.get("cost_with_children_partial", True))
        )
    checkpoint = result.get("root_phase_checkpoint")
    post_status = str(checkpoint.get("post_task_synthesis") or "") if isinstance(checkpoint, dict) else ""
    if is_root and post_task_synthesis_is_open(post_status):
        projection["cost_final"] = False
        projection["cost_with_children_partial"] = True
    # SSOT cost naming (C2/ABI-3): every branch above writes the honest names
    # directly (Ф3.1 fix-round: producers no longer touch the retired
    # spellings), and this outer seam stays as the idempotent invariant guard
    # — it re-normalizes amounts and would strip any retired key a future
    # mutation leaked. This is deliberately the LAST statement.
    return with_cost_aliases(projection)


def _terminal_cost_probe(
    drive_root: pathlib.Path, task_id: str, current: dict, *, store_failures: list | None = None,
) -> tuple[str, dict, tuple[bool, str] | None]:
    """Compare one owner's addressed task/root summaries with its stored cost."""
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros import usage_store
    from ouroboros._usage_rows import _with_integrity

    if current.get("status") not in SETTLED_STATUSES:
        return "ineligible", {}, None
    checkpoint = current.get("root_phase_checkpoint") or {}
    if post_task_synthesis_is_open(checkpoint.get("post_task_synthesis")):
        return "ineligible", {}, None
    lineage = _terminal_cost_lineage(task_id, current, current, {})
    scopes = bool(lineage["is_root_task"]), str(lineage["root_task_id"])
    authority = pathlib.Path(current.get("budget_drive_root") or drive_root).resolve()
    from ouroboros.delegate_custody_usage import cost_coverage, cost_snapshot, with_cost_coverage
    custody = cost_snapshot(authority, task_id="" if scopes[0] else task_id,
                            root_task_id=scopes[1] if scopes[0] else "", custody_root=drive_root,
                            store_failures=store_failures)
    degraded = usage_store.integrity_degraded(authority)
    with usage_store.read(authority) as txn:
        joined = cost_coverage(custody, txn, authority)
        breakdown = {"integrity_degraded": degraded,
                     "by_task": {task_id: with_cost_coverage(
                         _with_integrity(txn.bucket("task", task_id).render_breakdown(), degraded),
                         joined, task_id=task_id)},
                     "by_root": {scopes[1]: with_cost_coverage(
                         _with_integrity(txn.bucket("root", scopes[1]).render_breakdown(), degraded),
                         joined)}
                     if scopes[0] else {}}
    fields = _authoritative_terminal_cost(task_id, current, current, {}, authority,
                                          breakdown=breakdown, canonical_only=True)
    if fields.get("cost_accounting_status") != "available":
        return "unavailable", fields, scopes
    return ("equal" if all(current.get(key) == value for key, value in fields.items()
                           if key != "cost_custody" or key in current) else "differs"), fields, scopes


def _refresh_terminal_task_cost(
    drive_root: pathlib.Path, task_id: str, *, current: dict | None = None, store_failures: list | None = None,
) -> bool:
    """True once available coverage and money agree with the stored projection.

    An absent optional coverage carrier alone is no monetary change. Unknown
    coverage may be published, but cannot acknowledge cost-refresh debt.

    A caller can reuse its pass's result read. The field writer still merges
    with the latest row and rechecks terminal/post-task ownership.
    """
    from ouroboros.task_status import SETTLED_STATUSES

    if current is None:
        current = load_task_result(drive_root, task_id, strict=True) or {}
    diagnostics = {} if store_failures is None else {"store_failures": store_failures}
    outcome, fields, _ = _terminal_cost_probe(pathlib.Path(drive_root), task_id, current, **diagnostics)
    coverage_available = (fields.get("cost_custody") or {}).get("status", "available") == "available"
    if outcome == "equal":
        return coverage_available
    if outcome != "differs":
        return False

    def project(latest, patch):
        post = (latest.get("root_phase_checkpoint") or {}).get("post_task_synthesis")
        if latest.get("status") not in SETTLED_STATUSES or post_task_synthesis_is_open(post):
            raise ValueError("Cost refresh lost terminal task ownership")
        if (any(latest.get(key) != current.get(key) for key in
                ("budget_drive_root", "owner_pause", "review_operations"))
                or _terminal_cost_lineage(task_id, latest, latest, {}) != _terminal_cost_lineage(task_id, current, current, {})):
            raise ValueError("Cost refresh ownership or monetary scope changed")
        return {**patch, "status": latest["status"]}

    stored = write_task_result(
        drive_root, task_id, current["status"], strict_existing_dict=True,
        _field_projector=project, **fields,
    )
    event = {"type": "task_cost_finalized", "ts": utc_now_iso(), "task_id": task_id,
             "root_task_id": str(stored.get("root_task_id") or task_id), **carry_cost_meta(stored)}
    if append_jsonl(drive_root / "logs" / "events.jsonl", event):
        from supervisor.log_addressing import address_handler_push
        from supervisor.message_bus import try_get_bridge

        bridge = try_get_bridge()
        if bridge is not None:
            bridge.push_log(address_handler_push(drive_root, event))
    return coverage_available


def _task_done_review_projection(
    result: Dict[str, Any], event: Dict[str, Any],
) -> Dict[str, Any]:
    """Select the compact persisted reviewer view for one terminal event."""
    value = result.get("review_projection")
    if not isinstance(value, dict):
        value = event.get("review_projection")
    return value if isinstance(value, dict) and (value.get("panels") or value.get("gaps") or value.get("review_records_omitted")) else {}


# Single-shot registry for the provider-death owner notification. The old gate
# (`and task`, a live RUNNING row) also swallowed every reaper-delivered terminal:
# the reaper loop pops RUNNING before its task_done dispatches (regression tests:
# test_supervisor_reaper_notification.py). Process-local: after a restart the
# worst case is one repeated notification, never a lost one.
_PROVIDER_DEATH_NOTIFIED: set[str] = set()


def _maybe_notify_provider_death(
    ctx: Any,
    task_id: Any,
    task: Dict[str, Any],
    final_task_result: Dict[str, Any],
    task_done_event: Dict[str, Any],
) -> None:
    """Provider-death honesty (P1): tell the owner a root task terminalized by a
    provider outage was NOT completed — the historical shape was 95 minutes of
    silence behind a result claiming "completed". Runs AFTER the task-done
    bookkeeping (cleanup never depends on chat delivery) and registers the id in
    the single-shot registry only after a SUCCESSFUL send, so a raising send is
    retried by a later dispatch instead of being lost. Never raises."""
    if not (
        task_id
        and str(task_id) not in _events()._PROVIDER_DEATH_NOTIFIED
        and str(
            task.get("delegation_role") or final_task_result.get("delegation_role") or ""
        ) != "subagent"
        and str(task_done_event.get("reason_code") or "") == "provider_unavailable"
        and str(task_done_event.get("status") or "") == STATUS_FAILED
    ):
        return
    # Membership, not truthiness: an outage notice for a hidden-partition root
    # used to be dropped here, so the incident left no owner-visible trace at all.
    notify_chat = notification_chat_route(task_done_event.get("chat_id"))
    if notify_chat is None:
        return
    try:
        # Promise only what works: the resume endpoint serves budget-paused
        # PENDING tasks (task_lifecycle.resume_budget_paused_task), never a
        # failed terminal — "resume" here was a false owner promise.
        if not send_provider_death_notice(
            ctx, notify_chat, task_id, final_task_result,
        ):
            return
    except Exception:
        log.warning(
            "Provider-death owner notification failed for %s", task_id, exc_info=True,
        )
        return
    _events()._PROVIDER_DEATH_NOTIFIED.add(str(task_id))


def _terminal_notice_identity(task: dict, task_done_event: Dict[str, Any], task_id: str) -> Dict[str, Any]:
    """A child's terminal notice's identity beside its record's: the executor the delegation selected, so a card first
    met at its end names it too (absent, never ``{}``), and the physical attempt this end closes (its
    ``execution_owner``), so a card that missed a retry never keeps an earlier attempt's run report as its history."""
    facts: Dict[str, Any] = {}
    if selected := requested_executor_route(task):
        facts["requested_executor_route"] = selected
    owner = task_done_event.get("execution_owner")
    attempt = owner.get("task_attempt") if isinstance(owner, dict) and owner.get("task_id") == task_id else None
    if type(attempt) is int and attempt >= 0:
        facts["task_attempt"] = attempt
    return facts


def _stored_child(task_id: Any, result: Dict[str, Any]) -> bool:
    """Whether a stored result names a child, its legacy ``metadata`` lineage too, read as the task detail reads it."""
    lineage = resolve_task_lineage(task_id, metadata=result.get("metadata"), **{key: result.get(key) for key in (
        "root_task_id", "parent_task_id", "delegation_role", "original_task_id", "timeout_retry_from")})
    return lineage["delegation_role"] == "subagent" and not lineage["is_root_task"]


def _push_terminal_log(ctx: Any, event: dict, result: dict) -> None:
    from ouroboros.terminal_projection import live_terminal_event

    try:
        ctx.bridge.push_log(live_terminal_event(ctx.DRIVE_ROOT, event, result or {}))
    except Exception:
        log.warning("Failed to forward task_done to live logs (card may not finalize)", exc_info=True)


def _release_finished_row(evt: Dict[str, Any], ctx: Any, task_id: Any, *, row: Any, worker_id: Any,
                          parent_id: str, tree_root: str) -> bool:
    """Under Q only ``row`` (the entry check's; one another door moved, or a newer attempt, is that door's) leaves
    RUNNING, giving its parent time and freeing its slot, and its fences clear. A carrier settling since, a held
    word's ended again included, keeps it owed (``RELEASE_OWED``): a marker waits among its words until its end is
    proven (``_handle_task_done``). False then."""
    from ouroboros.presence_carrier import settle_ended_turn
    from supervisor.queue import _queue_lock, clear_acceptance_fence_for_root
    from supervisor.worker_health import RELEASE_OWED, held_word_carrier, hold_late_words

    key = str(task_id or "")
    if not key:
        return True
    with _queue_lock:
        current = ctx.RUNNING.get(key)
        if row is not _ANY_ROW and current is not row:
            log.info("Task %s's row moved on before its release: the door that moved it releases it", key)
            return True
        owed = {"worker_id": worker_id, "parent_id": parent_id, "tree_root": tree_root}
        ended_carrier = held_word_carrier(current, evt)
        if hold_late_words(ctx, evt if ended_carrier is not None else {**evt, "task_id": key, RELEASE_OWED: owed},
                           owed=owed):
            return False
        ctx.RUNNING.pop(key, None)
        try:  # its own fence, in this Q hold: a turn its Host waiter resends after Q opens a fresh one
            clear_acceptance_fence_for_root(key)
        except Exception:
            log.warning("Failed to clear terminal task acceptance fence for %s", key, exc_info=True)
        parent_meta = ctx.RUNNING.get(parent_id)  # a real child's result gives its parent time to integrate
        if isinstance(parent_meta, dict):
            parent_meta["last_progress_at"] = _events().time.time()
        slot = getattr(ctx, "WORKERS", {}).get(worker_id)  # `reaping`: mid-kill, its reaper or custody frees it
        if (slot is not None and (ended_carrier is None or slot is ended_carrier)
                and slot.busy_task_id == task_id and not getattr(slot, "reaping", False)):
            slot.busy_task_id = None
    if pause_id := evt.get("_cancelled_presence_pause"):
        settle_ended_turn(key, pause_id=pause_id)
    else:
        settle_ended_turn(key)  # standalone waits for its original terminal or carrier frame
    try:
        from supervisor.queue_transitions import clear_budget_root_fence_for_settled_tree

        clear_budget_root_fence_for_settled_tree({"id": key, "root_task_id": tree_root})
    except Exception:
        log.warning("Failed to release budget root fence for %s", key, exc_info=True)
    if tree_root:
        try:
            from supervisor.continuation_admission import release_settled_continuations
            from supervisor.owner_pause_control import mark_tree_changed, refresh_owner_pause_tree

            # A member finishing while its tree paused may be the last one the owner's Pause or a held Continue
            # waited for (the root's own terminal too); what it left running has no transition: the pass looks.
            mark_tree_changed(tree_root)
            refresh_owner_pause_tree(tree_root)
            release_settled_continuations(tree_root)
        except Exception:
            log.warning("Owner pause/continue settlement check failed for %s", tree_root, exc_info=True)
    return True


def _finish_task_done_dispatch(
    evt: Dict[str, Any],
    ctx: Any,
    *,
    task_id: Any,
    worker_id: Any,
    task: Dict[str, Any],
    final_task_result: Dict[str, Any],
    task_done_event: Dict[str, Any],
    row: Any = _ANY_ROW,  # the RUNNING row (or None) its handler read under Q at entry: the only one it may release
) -> None:
    """Notify lineage, release queue state, and preserve terminal compatibility."""

    from ouroboros.post_task_checkpoint import settle_terminal_projection
    from ouroboros.project_dialogue import append_terminal_task_projection
    from ouroboros.terminal_projection import provider_completion_fields
    from supervisor.ended_work_helpers import WORK_FINISHED, stored_helper_lineage

    # A helper closed with its ended work left the queue before this event: its card still needs the child's notice.
    if not task and (final_task_result.get("cancel_origin") or {}).get("source") == WORK_FINISHED:
        task = stored_helper_lineage(final_task_result)
    # Every terminal producer reaches the live card through here, so a Continue that ends before any
    # progress frame still names who asked for it; read from the records the admission was stored on.
    if "continue_requester" not in task_done_event:
        from ouroboros.subagent_messages import initiator_meta

        for record in (final_task_result, task, evt):
            if requester := initiator_meta(record).get("continue_requester"):
                task_done_event["continue_requester"] = requester
                break

    try:  # the durable terminal is established: its own clock settles whatever delivery does next
        from supervisor.consciousness_carriers import finish_pooled_wake

        finish_pooled_wake(ctx, str(task_id or ""), final_task_result, {"metadata": evt.get("metadata"), **task})
    except Exception:
        log.warning("Own-clock settlement failed for %s", task_id, exc_info=True)

    # This seam is shared by the normal task_done path AND the lifecycle-fault
    # resolver, so open owner-quiz/hurry projections settle on EVERY dispatched
    # terminal transition (ingress lazy-heal covers producers that bypass it,
    # e.g. orphaned-RUNNING reconciliation).
    try:
        from supervisor.queue_transitions import reconcile_terminal_task_projections

        reconcile_terminal_task_projections(ctx.DRIVE_ROOT, str(task_id))
    except Exception:
        log.debug("terminal projection reconcile failed for %s", task_id, exc_info=True)
    from ouroboros.peer_replies import deliver_owed  # work a peer turn handed off answers at its end

    deliver_owed(ctx.DRIVE_ROOT, str(task_id), record=final_task_result)

    append_terminal_task_projection(
        ctx.DRIVE_ROOT, str(task_id or ""), task, final_task_result, task_done_event,
    )

    # #1154: ONE continuation owns both halves of a root's owed terminal
    # projection — the canonical Project row and Main's single mirror. It defers
    # while post-task synthesis is still open, so the early answer stays in the
    # Project thread and Main hears once, after the run has really finished; the
    # post-task callback re-enters the same continuation. A run that owes nothing
    # (a child, or a root already settled) returns immediately.
    settle_terminal_projection(
        ctx.DRIVE_ROOT, str(task_id or ""), task=task,
        event={**(evt if isinstance(evt, dict) else {}), **task_done_event},
    )

    # A child that left RUNNING first (cancelled while queued, or popped by its cancel) has ``task`` {}: its stored
    # result names it, so its pushed frame still carries selection and evidence; only a RUNNING child's notice is sent.
    running_child = str(task.get("delegation_role") or "") == "subagent"
    if task_id and (running_child or _stored_child(task_id, final_task_result)):
        effective_result = final_task_result or load_task_result(ctx.DRIVE_ROOT, str(task_id or "")) or {}
        from supervisor.subagent_task_truth import enrich_task_done_event, terminal_executor_route

        _envelope = enrich_task_done_event(task_done_event, effective_result)
        # Membership, not truthiness (C4): chat 0 real, negative A2A.
        chat_id = notification_chat_route(
            _events()._bound_project_chat_id(
                ctx, task_id, task.get("parent_task_id"), task.get("root_task_id")
            ) or None,
            task.get("chat_id"),
        ) if running_child else None
        if chat_id is not None:
            status = str(
                effective_result.get("status")
                or evt.get("status")
                or STATUS_COMPLETED
            )
            status_display = {
                STATUS_COMPLETED: ("completed", "completed"),
                STATUS_FAILED: ("failed", "failed"),
                STATUS_REJECTED_DUPLICATE: ("rejected", "rejected"),
                STATUS_CANCELLED: (STATUS_CANCELLED, STATUS_CANCELLED),
                STATUS_INTERRUPTED: (STATUS_INTERRUPTED, STATUS_INTERRUPTED),
            }.get(status, (status or "done", status or "finished"))
            subagent_event, verb = status_display
            if status == STATUS_COMPLETED:
                # The verb only: `subagent_event` and progress_meta `status` stay the
                # lifecycle values every card and Telegram consumer keys on.
                verb = _completed_lifecycle_display(task_done_event, effective_result) or verb
            result_text = str(effective_result.get("result") or "")
            trace_text = str(effective_result.get("trace_summary") or "")
            constraint = effective_result.get("task_constraint")
            constraint = constraint if isinstance(constraint, dict) else {}
            # The seed keeps the frame's long-standing shape (the honest name
            # always present, null when unknown) even for a terminal event that
            # carried no cost field at all.
            _cost_meta = carry_cost_meta(
                {"accounted_upper_bound_usd": None, **task_done_event})
            role = str(task.get("role") or "").strip()
            role_suffix = f" ({role})" if role else ""
            progress_meta = subagent_message_meta(effective_result, task_id=str(task_id or ""))
            progress_meta.update({
                "subagent_event": subagent_event,
                "subagent_task_id": str(task_id or ""),
                "root_task_id": str(task.get("root_task_id") or ""),
                "parent_task_id": str(task.get("parent_task_id") or ""),
                "delegation_role": "subagent",
                "subagent_role": role,
                "write_surface": str(constraint.get("surface") or ""),
                "status": status,
                # C2/C12 (ABI-3): the honest cost names plus EVERY openness/
                # integrity marker accounting recorded. The VALUES come from the
                # cost SSOT (`_cost_meta` above) so a marker added there arrives
                # here too; the KEYS stay literal because a ChatOutbound frame's
                # key set must be statically checkable (tests/test_contracts.py)
                # — and `tests/test_cost_projection.py` fails if this literal
                # ever stops covering the SSOT.
                "accounted_upper_bound_usd": _cost_meta.get("accounted_upper_bound_usd"),
                "cost_with_children_partial": _cost_meta.get("cost_with_children_partial"),
                "unknown_unmetered": _cost_meta.get("unknown_unmetered"),
                "non_final_rows": _cost_meta.get("non_final_rows"),
                "reserved_usd": _cost_meta.get("reserved_usd"),
                "unresolved_upper_bound_usd": _cost_meta.get("unresolved_upper_bound_usd"),
                "ledger_integrity_degraded": _cost_meta.get("ledger_integrity_degraded"),
                # #498: the scoped carrier travels with the amount it explains.
                "cost_presentation": _cost_meta.get("cost_presentation"),
                "cost_custody": _cost_meta.get("cost_custody"),
                "cost_accounting_error": _cost_meta.get("cost_accounting_error"),
                "cost_accounting_status": str(
                    task_done_event.get("cost_accounting_status") or "unavailable"
                ),
                "cost_final": bool(task_done_event.get("cost_final", False)),
                "result": truncate_for_log(result_text, 4000),
                "result_truncated": len(result_text) > 4000,
                "trace_summary": truncate_for_log(trace_text, 4000),
                "trace_summary_truncated": len(trace_text) > 4000,
                "error": truncate_for_log(str(effective_result.get("error") or ""), 1000),
                "artifact_status": str(effective_result.get("artifact_status") or ""),
                # The terminal frame carries the route so the finished card's chip can be
                # rebuilt on replay, and the completion-seam EVIDENCE (below) so the chip
                # upgrades from the neutral "dispatched" decision to what actually ran.
                "executor_route": terminal_executor_route(effective_result),
                # The effort decision survives the terminal card and its replay (empty = unknown).
                "effort_level": str(effective_result.get("effort_level") or ""),
                "effort_requested": str(effective_result.get("effort_requested") or ""),
                "effort_source": str(effective_result.get("effort_source") or ""),
            })
            # The executor the delegation selected and the physical attempt this end closes (_terminal_notice_identity).
            for key, value in _terminal_notice_identity(task, task_done_event, str(task_id or "")).items():
                progress_meta.setdefault(key, value)
            if isinstance(_envelope.get("execution_evidence"), dict):
                progress_meta["execution_evidence"] = _envelope["execution_evidence"]
            if _envelope.get("actual_substrate"):
                progress_meta["actual_substrate"] = str(_envelope["actual_substrate"])
            if isinstance(task_done_event.get("outcome_axes"), dict):
                progress_meta["outcome_axes"] = task_done_event["outcome_axes"]
            if task_done_event.get("reason_code"):
                progress_meta["reason_code"] = str(task_done_event["reason_code"])
            incident = provider_completion_fields(effective_result).get("completion_notice", {}).get("provider_incident")
            if incident:
                progress_meta["completion_notice"] = {"provider_incident": incident}
            # The row's CURRENT custody debt, an explicit empty list included: a stored stamp must not read as live debt.
            for source in (effective_result, task_done_event):
                if isinstance(source.get("delegated_runs_unreconciled"), list):
                    progress_meta["delegated_runs_unreconciled"] = list(source["delegated_runs_unreconciled"])
                    break
            if "review_projection" in task_done_event:
                progress_meta["review_projection"] = task_done_event["review_projection"]
            if "model_execution" in task_done_event:
                progress_meta["model_execution"] = task_done_event["model_execution"]
            # Its id is a detail, never its words; its role is put back as written, never translated.
            text, said = phrase("subagent_finished", f"Subagent {verb} ({{role}})." if role_suffix else f"Subagent {verb}.",
                                details=f"task {task_id}", **({"role": role} if role_suffix else {}))
            progress_meta.update(said)
            ctx.send_with_budget(
                chat_id,
                text,
                is_progress=True,
                task_id=str(task_id or ""),
                progress_meta=progress_meta,
                role="system", system_type="subagent_terminal_notice")

    from ouroboros.obligations import drive_finished
    drive_finished(ctx.DRIVE_ROOT, {**task, "id": task_id}, final_task_result)
    from ouroboros.model_wait import record_execution_close
    from ouroboros.task_status import SETTLED_STATUSES

    if task_id and task_done_event.get("status") in SETTLED_STATUSES:  # #939: close its clock before the release
        record_execution_close(ctx.DRIVE_ROOT, str(task_id), task,
                               ctx.RUNNING.get(str(task_id)) if row is _ANY_ROW else row)
    # A pending-cancel or reaper task_done finds no row (`task` is {}): parent and tree come from event, then result.
    _release_finished_row(evt, ctx, task_id, row=row, worker_id=worker_id,
                          parent_id=str(task.get("parent_task_id") or final_task_result.get("parent_task_id") or ""),
                          tree_root=str(task.get("root_task_id") or task_done_event.get("root_task_id")
                                        or final_task_result.get("root_task_id") or ""))
    ctx.persist_queue_snapshot(reason="task_done")
    _push_terminal_log(ctx, task_done_event, final_task_result)

    _events()._maybe_notify_provider_death(ctx, task_id, task, final_task_result, task_done_event)
    try:
        from ouroboros.task_store import exists

        if not exists(ctx.DRIVE_ROOT, str(task_id or "")):
            write_task_result(
                ctx.DRIVE_ROOT,
                str(task_id or ""),
                STATUS_FAILED,
                reason_code="missing_task_result",
                # A direct owner turn whose row never landed keeps its opening ref (``task_carrier.admitted_opening``).
                _field_projector=lambda *row: admitted_opening(task or {}, *row),
                outcome_axes=infra_failed_axes(
                    "missing_task_result", review_trigger="supervisor_fallback"
                ),
                result="",
                **({
                    key: task_done_event[key]
                    for key in ("total_rounds", "prompt_tokens", "completion_tokens")
                    if key in task_done_event
                }),
                # C12: the accounting fields come from the cost SSOT, so a marker
                # added there (reserved/unresolved/ledger integrity) reaches this
                # fallback result too instead of being dropped by a stale list.
                **carry_cost_meta(task_done_event),
                ts=evt.get("ts", ""),
            )
    except Exception as exc:
        log.warning("Failed to store task result in events: %s", exc)
    if task_id:
        _settle_unanswered_owner_mail(ctx, task_id, task)


def _settle_unanswered_owner_mail(ctx: Any, task_id: Any, task: Dict[str, Any]) -> None:
    """Settle the ended turn's unanswered words, then its settled mailbox (the finish path's order). Both run where
    the turn's own ``send_message`` answers were already dispatched — this IS the lane's FIFO settlement, so the
    producer needs no liveness proof — but a send the lane put back for a busy room is still outstanding on the bus
    until its retry's dispatch returns: that one receipt stays owed here and a later pass writes it."""
    settle_unanswered(ctx.DRIVE_ROOT, str(task_id), bridge=getattr(ctx, "bridge", None), lane=True)  # #5099: FIFO
    try:
        from supervisor.terminal_delivery import cleanup_settled_owner_mailbox

        # The loop thread copies and hashes nothing: a mailbox with unread inputs to carry
        # waits for the off-loop mailbox sweep or the drive settlement. Its live bus reaches
        # the receipts the settlement moves; the sweeps after it have none.
        cleanup_settled_owner_mailbox(ctx.DRIVE_ROOT, str(task_id), task, carry_inputs=False,
                                      bridge=getattr(ctx, "bridge", None), lane=True)
    except Exception:
        log.warning("Failed to cleanup terminal owner mailbox for %s", task_id, exc_info=True)


def _resolve_lifecycle_fault(
    evt: Dict[str, Any], ctx: Any, evt_status: str, *, detail: str = "", row: Any = _ANY_ROW,
) -> None:
    """Give a refused ``task_done`` an OWNER, or the worker slot wedges.

    Refusing the publication is right — the incident published a cancel latch as
    a terminal — but a refusal alone leaves the task in RUNNING with its worker
    still marked busy and nothing scheduled to finish it. Two cases:

    - A durable cancel intent (or a legacy ``cancel_requested`` latch) exists:
      cancellation custody and the watchdog already own this task, so the row
      stays exactly where it is and they settle it honestly.
    - Nothing owns it: record the infrastructure failure and release the slot.
      An early terminal checkpoint keeps its sticky lifecycle and receives the
      failed execution axis; other stored axes and authored text stay intact.
      A CURRENT fully published result wins over a stale fault. Failed storage
      retains the existing file-recovery owner for the next health tick.

    ``detail`` overrides the default event-status wording — the durable-result
    fault (AR2-3) refuses an event whose OWN status looks settled.
    """
    task_id = str(evt.get("task_id") or "").strip()
    if not task_id:
        return
    try:
        from ouroboros.cancel_intents import cancel_pending

        if cancel_pending(ctx.DRIVE_ROOT, task_id):
            log.info(
                "task_done lifecycle fault for %s left to cancellation custody (cancel pending)",
                task_id,
            )
            return
    except Exception:
        log.debug("lifecycle-fault cancel-pending check failed for %s", task_id, exc_info=True)
    detail = detail or (
        f"Worker published a non-settled task_done ({evt_status!r}) and no cancellation "
        "owns this task; the supervisor terminalized it so the slot is not wedged."
    )
    # Capture the RUNNING row BEFORE the dispatch below pops it: it carries the
    # routing facts (chat/lineage/type) the terminal frame needs.
    task_row: Dict[str, Any] = {}
    try:
        running = getattr(ctx, "RUNNING", None)
        meta = (running.get(task_id) if isinstance(running, dict) else None) if row is _ANY_ROW else row
        if isinstance(meta, dict) and isinstance(meta.get("task"), dict):
            task_row = dict(meta["task"])
    except Exception:
        task_row = {}
    # A missing or unstarted result keeps what the host still knows of this attempt, for every reader.
    owner = task_row.get("_execution_owner") if isinstance(task_row.get("_execution_owner"), dict) else {}
    identity = task_row.get("metadata") or evt.get("metadata")
    known = {"metadata": identity if isinstance(identity, dict) else None, "execution_owner": owner,
             "task_attempt": owner.get("task_attempt")}
    # GR4-3: the synthetic terminal fires the SAME assisted-update hooks the
    # normal task_done path reaches — an orphaned managed-update transaction or
    # a held assisted writer gate would otherwise survive a lifecycle-fault
    # terminal until an unrelated task released them.
    try:
        event_metadata = evt.get("metadata")
        task_metadata = (
            task_row.get("metadata")
            if isinstance(task_row.get("metadata"), dict)
            else event_metadata if isinstance(event_metadata, dict) else None
        )
        from supervisor.update_merge import (
            abort_orphaned_assisted_tx,
            release_assisted_writer_gate_after_task,
        )

        abort_orphaned_assisted_tx(str(task_id), task_metadata)
        release_assisted_writer_gate_after_task(task_metadata)
    except Exception:
        log.debug("assisted-merge orphan watchdog failed (lifecycle fault)", exc_info=True)
    stored: Dict[str, Any] = {}
    try:
        from ouroboros.headless import terminal_task_files_ready
        from ouroboros.task_results import STATUS_FAILED, write_task_result
        from ouroboros.task_status import SETTLED_STATUSES

        def project_fault(current: Dict[str, Any], _incoming: Dict[str, Any]) -> Dict[str, Any]:
            bound = {**current, **task_row, "id": task_id}
            if terminal_task_files_ready(ctx.DRIVE_ROOT, bound, current):
                return {"status": current["status"]}  # A completed publication won this race.
            status = current.get("status") if current.get("status") in SETTLED_STATUSES else STATUS_FAILED
            axes = normalize_outcome_axes({**current, "status": status})
            axes["execution"] = {
                **axes["execution"], "status": EXECUTION_INFRA_FAILED,
                "reason_code": "task_done_lifecycle_fault",
            }
            return admitted_opening(task_row, current, {
                "status": status, "reason_code": "task_done_lifecycle_fault", "outcome_axes": axes,
                **({"result": detail} if not current.get("result") else {}),
                **{key: value for key, value in known.items() if value and not current.get(key)},
            })

        write_task_result(
            ctx.DRIVE_ROOT, task_id, STATUS_FAILED,
            _field_projector=project_fault, strict_existing_dict=True,
        )
        stored = load_task_result(ctx.DRIVE_ROOT, task_id, strict=True) or {}
        fault_written = (
            stored.get("reason_code") == "task_done_lifecycle_fault"
            and normalize_outcome_axes(stored)["execution"]["status"] == EXECUTION_INFRA_FAILED
        )
        if not fault_written and not terminal_task_files_ready(
            ctx.DRIVE_ROOT, {**stored, **task_row, "id": task_id}, stored,
        ):
            raise OSError("Lifecycle-fault publication did not settle canonical truth")
    except Exception:
        # Preserve unknown durable truth, with an actual retry owner on the
        # existing reaper/health cadence rather than an unowned busy slot.
        log.error(
            "Failed to terminalize lifecycle-fault task %s; retaining file recovery",
            task_id, exc_info=True,
        )
        from supervisor.task_reaper import enqueue_terminal_file_recovery

        enqueue_terminal_file_recovery(ctx, evt, task_row)
        return
    # GR3-6: the synthetic terminal goes through the NORMAL dispatch seam —
    # terminal UI frame, acceptance-fence clearing, campaign/project hooks,
    # RUNNING/slot bookkeeping, snapshot — instead of the old private partial
    # copy (RUNNING pop + slot clear only), which resolved nothing owner-visible.
    status = str(stored.get("status") or "failed")
    report = schedule_report_fields(stored)
    task_type = str(evt.get("task_type") or task_row.get("type") or "")
    task_done_event: Dict[str, Any] = {
        "ts": utc_now_iso(),
        "type": "task_done",
        "task_id": task_id,
        # #1578: the lineage this writer already holds, never reconstructed from history.
        **{key: str(stored.get(key) or task_row.get(key) or evt.get(key)) for key in ("root_task_id", "parent_task_id")
           if stored.get(key) or task_row.get(key) or evt.get(key)},
        "task_type": task_type,
        "chat_id": row_chat_identity(
            _events()._bound_project_chat_id(
                ctx, task_id, task_row.get("parent_task_id"), task_row.get("root_task_id")
            ) or None,
            evt.get("chat_id"), task_row.get("chat_id"), stored.get("chat_id"),
            default=HIDDEN_CHAT_ID,
        ),
        "status": status,
        "wake_silent": stored.get("wake_silent") is True, **report, **work_label(stored, task_row),
        **recorded_task_name(stored),
        **{key: stored[key] for key in ("wake_summary", "wake_summary_own", "fold_read", "read_spans", "schedule_name")
           if stored.get(key) and not (report and key.startswith("wake_summary"))},
        **({} if report else summary_name_word(stored)),
        "quiet_effective": quiet_finish(stored),
        "reason_code": str(stored.get("reason_code") or ""),
        "outcome_axes": normalize_outcome_axes(stored),
    }
    for key in ("review_projection", "review_status", "artifact_status", "artifact_bundle", "root_phase_checkpoint",
                "execution_owner", "_is_direct_chat", "finalization_recovery", "terminal_origin",
                "delegated_runs_unreconciled"):
        if key in stored:
            task_done_event[key] = stored[key]
    try:
        task_done_event.update(_events()._authoritative_terminal_cost(
            task_id, task_row, stored, evt, pathlib.Path(ctx.DRIVE_ROOT),
        ))
    except Exception:
        log.debug("lifecycle-fault cost projection failed for %s", task_id, exc_info=True)
    try:
        task_done_event["logged_at"] = utc_now_iso()  # the append observation; ts keeps completion time
        append_jsonl(ctx.DRIVE_ROOT / "logs" / "events.jsonl", task_done_event)
    except Exception:
        log.warning("Failed to log lifecycle-fault task_done to events.jsonl", exc_info=True)
    if task_type == "evolution":
        _events()._handle_evolution_task_done(
            ctx, evt=evt, task_id=task_id, task=task_row,
            task_done_event=task_done_event,
            outcome_axes=task_done_event.get("outcome_axes") or {},
            cost=task_done_event.get("accounted_upper_bound_usd"),
            rounds=task_done_event.get("total_rounds"),
        )
    # GR4-3: the cooperative-checkpoint hooks fire for the synthetic terminal
    # exactly as the normal path fires them — a lifecycle-fault root would
    # otherwise never checkpoint its coop tree, and a faulted last subagent
    # would never trigger the tree-quiescence checkpoint.
    try:
        if task_row and str(task_row.get("delegation_role") or "") != "subagent":
            _events()._checkpoint_coop_roots_on_root_done(ctx, task_row, task_id)
    except Exception:
        log.debug("coop root-done checkpoint failed (lifecycle fault)", exc_info=True)
    _events()._finish_task_done_dispatch(evt, ctx, task_id=task_id, worker_id=evt.get("worker_id"), task=task_row,
                                         final_task_result=stored, task_done_event=task_done_event, row=row)
    try:
        if task_row and str(task_row.get("delegation_role") or "") == "subagent":
            _events()._maybe_checkpoint_coop_on_tree_quiescence(ctx, task_row, task_id)
    except Exception:
        log.debug("coop quiescence checkpoint failed (lifecycle fault)", exc_info=True)


def _task_done_durable_fault(evt: Dict[str, Any], ctx: Any, task_id: Any, *, row: Any = _ANY_ROW) -> bool:
    """AR2-3 / GR2-3 (§8-A1): validate ``task_done`` through the DURABLE result.

    UNCONDITIONAL for every task_done: the durable post-copy-back
    result must be settled (or the formalized ``interrupted`` transient),
    regardless of what the event's own status field says. The original AR2-3
    check gated on a settled event CLAIM — and the PRIMARY producer
    (``agent_task_pipeline``) emits task_done with a blank status, so ordinary
    completions bypassed validation entirely; a blank-status event over a
    running/absent row sailed through to publication. A blank status is now
    validated exactly like a settled claim: the worker asserted "done" and the
    disk must agree. Refused + forensic row; the existing fault-resolution
    path decides slot fate. The exemption is an ``interrupted``
    event status (its owner is the snapshot restore/requeue path). Never
    raises.
    """
    try:
        if not task_id:
            return False
        meta = (ctx.RUNNING.get(str(task_id), {}) if row is _ANY_ROW else row) or {}  # the row its entry check read
        evt_status = str(evt.get("status") or "").strip().lower()
        from ouroboros.task_results import STATUS_INTERRUPTED
        from ouroboros.task_status import SETTLED_STATUSES

        if evt_status == STATUS_INTERRUPTED:
            return False  # formalized transient: the restore/requeue path owns the row
        if evt_status and evt_status not in SETTLED_STATUSES:
            return False  # non-settled claims were already refused at the gate
        try:
            durable_status = str(
                (load_task_result(ctx.DRIVE_ROOT, str(task_id), strict=True) or {}).get("status") or ""
            ).strip().lower()
        except Exception:
            from supervisor.task_reaper import enqueue_terminal_file_recovery

            enqueue_terminal_file_recovery(ctx, evt, meta.get("task") or {})
            log.warning("task_done durable validation read failed for %s", task_id, exc_info=True)
            return True
        recovery = meta.get("_terminal_file_recovery") or {}
        invalid_source = bool(recovery.get("event_sent")) and recovery.get("terminal_source_present") is False
        if not invalid_source and (durable_status in SETTLED_STATUSES or durable_status == STATUS_INTERRUPTED):
            return False
        if evt.get("_files_prepared_attempt") is not None and not recovery.get("event_sent"):
            from supervisor.task_reaper import enqueue_terminal_file_recovery

            if enqueue_terminal_file_recovery(ctx, evt, meta.get("task") or {}):
                return True
        log.error(
            "task_done for %s claims settled %r but the durable result is %r; "
            "refused (durable lifecycle fault)",
            task_id, evt_status or "(blank)", durable_status or "absent",
        )
        try:
            ctx.append_jsonl(
                ctx.DRIVE_ROOT / "logs" / "events.jsonl",
                {
                    "ts": utc_now_iso(),
                    "type": "task_done_invalid_status",
                    "task_id": str(task_id),
                    "status": evt_status,
                    "durable_status": durable_status,
                    "worker_id": evt.get("worker_id"),
                },
            )
        except Exception:
            log.debug("task_done_invalid_status record failed", exc_info=True)
        _events()._resolve_lifecycle_fault(
            evt, ctx, evt_status, row=row,
            detail=(
                "Worker published task_done without a settled execution source; "
                "the supervisor terminalized it so the slot is not wedged."
                if invalid_source else
                f"Worker published task_done claiming settled {evt_status or '(blank)'!r} "
                f"while the durable result is {durable_status or 'absent'!r} (not settled) "
                "and no cancellation owns this task; the supervisor terminalized it so the "
                "slot is not wedged."
            ),
        )
        return True
    except Exception:
        log.warning("task_done durable validation unavailable for %s", task_id, exc_info=True)
        return True


def _handle_task_done(evt: Dict[str, Any], ctx: Any) -> None:
    from supervisor.queue import _queue_lock
    from supervisor.worker_health import RELEASE_OWED, held_word_carrier, hold_late_words

    task_id = evt.get("task_id")
    with _queue_lock:  # a settling carrier's answer waits on its row for the door that proves that carrier's end
        if evt.get("_cancelled_presence_pause") and str(task_id) in ctx.RUNNING:
            return  # a terminal from a captured PENDING park does not own a RUNNING handoff
        if hold_late_words(ctx, evt):
            return
        row = ctx.RUNNING.get(str(task_id)) if task_id else None  # the row this answer may release, and no other
        ended_carrier = held_word_carrier(row, evt)
    if owed := evt.get(RELEASE_OWED):  # its dispatch ran once; only the release it owed waited for its carrier's end
        if ended_carrier is not None and _release_finished_row(evt, ctx, task_id, row=row, **owed):
            ctx.persist_queue_snapshot(reason="task_done")
            if isinstance(row.get("task"), dict) and str(row["task"].get("delegation_role") or "") == "subagent":
                _events()._maybe_checkpoint_coop_on_tree_quiescence(ctx, row["task"], str(task_id))
        return
    wid = evt.get("worker_id")
    meta = row if isinstance(row, dict) else {}
    task = meta.get("task") if isinstance(meta.get("task"), dict) else {}
    prepared_attempt = evt.get("_files_prepared_attempt")
    if prepared_attempt is not None and (
        type(prepared_attempt) is not int or prepared_attempt < 1
        or (meta and prepared_attempt != int(meta.get("attempt") or task.get("_attempt") or 1))
        or (meta.get("worker_id") is not None and wid != meta["worker_id"])
    ):
        log.warning("Ignoring terminal file preparation from a stale task/worker attempt: %s", task_id)
        return
    # Phase A1.7: ``task_done`` asserts a SETTLED outcome. A non-settled status
    # (the incident's shape: the cancel latch published as a terminal) is a
    # durable LIFECYCLE FAULT — recorded loudly, RUNNING/worker state NOT
    # released (the row stays visible for custody/watchdog to settle honestly),
    # never a crash. The deliberate exemption is ``interrupted`` — the
    # FORMALIZED transient the update/restart
    # teardown publishes for this generation (A1.11): its owner is the snapshot
    # restore/requeue path, and the effective-status orphan reconcile terminal-
    # izes a retry-less leftover, so it can never wedge the way the latch did.
    # The durable half of the same law (AR2-3) runs after the child copy-back:
    # a SETTLED event claim over a NON-settled durable row is refused too.
    _evt_status = str(evt.get("status") or "").strip().lower()
    if _evt_status:
        from ouroboros.task_results import STATUS_INTERRUPTED as _INTERRUPTED
        from ouroboros.task_status import SETTLED_STATUSES as _SETTLED

        if _evt_status not in _SETTLED and _evt_status != _INTERRUPTED:
            log.error(
                "task_done with non-settled status %r for %s refused (lifecycle fault)",
                _evt_status, evt.get("task_id"),
            )
            try:
                ctx.append_jsonl(
                    ctx.DRIVE_ROOT / "logs" / "events.jsonl",
                    {
                        "ts": utc_now_iso(),
                        "type": "task_done_invalid_status",
                        "task_id": str(evt.get("task_id") or ""),
                        "status": _evt_status,
                        "worker_id": evt.get("worker_id"),
                    },
                )
            except Exception:
                log.debug("task_done_invalid_status record failed", exc_info=True)
            _events()._resolve_lifecycle_fault(evt, ctx, _evt_status, row=row)
            return
    recovery = meta.get("_terminal_file_recovery") or {}
    from ouroboros.task_carrier import conversation_origin
    if task and not (conversation_origin(task) or _evt_status == STATUS_INTERRUPTED):  # a turn owes no files
        if prepared_attempt is None or (recovery and not recovery.get("event_sent")):
            from supervisor.task_reaper import enqueue_terminal_file_recovery

            if enqueue_terminal_file_recovery(ctx, evt, task):
                return
    event_metadata = evt.get("metadata")
    task_metadata = (
        task.get("metadata")
        if isinstance(task.get("metadata"), dict)
        else event_metadata if isinstance(event_metadata, dict) else None
    )
    if task_id:
        try:
            from supervisor.update_merge import (
                abort_orphaned_assisted_tx,
                release_assisted_writer_gate_after_task,
            )

            abort_orphaned_assisted_tx(str(task_id), task_metadata)
            release_assisted_writer_gate_after_task(task_metadata)
        except Exception:
            log.debug("assisted-merge orphan watchdog failed", exc_info=True)
    task_type = str(evt.get("task_type") or task.get("type") or "")

    final_task_result: Dict[str, Any] = {}
    if task_id:
        # Every real file operation has ended on its worker or reaper. The
        # internal stamp proves only that attempt; CURRENT disk is authority.
        if _events()._task_done_durable_fault(evt, ctx, task_id, row=row):
            return
        try:
            final_task_result = load_task_result(ctx.DRIVE_ROOT, str(task_id), strict=True) or {}
            if _evt_status != STATUS_INTERRUPTED:
                from ouroboros.headless import terminal_task_files_ready

                if not terminal_task_files_ready(
                    ctx.DRIVE_ROOT, {**final_task_result, **task, "id": str(task_id)}, final_task_result,
                ):
                    from supervisor.task_reaper import enqueue_terminal_file_recovery

                    if enqueue_terminal_file_recovery(ctx, evt, task):
                        return
        except Exception:
            from supervisor.task_reaper import enqueue_terminal_file_recovery

            enqueue_terminal_file_recovery(ctx, evt, task)
            return
        if task and str(task.get("delegation_role") or "") != "subagent":
            _events()._checkpoint_coop_roots_on_root_done(ctx, task, str(task_id))

    outcome_axes = normalize_outcome_axes({**evt, **(final_task_result if isinstance(final_task_result, dict) else {})})
    reason_code = final_task_result.get("reason_code") or evt.get("reason_code")
    artifact_bundle = final_task_result.get("artifact_bundle") if isinstance(final_task_result, dict) else None
    if not isinstance(artifact_bundle, dict):
        artifact_bundle = evt.get("artifact_bundle")
    artifact_status = (artifact_bundle.get("status") if isinstance(artifact_bundle, dict) else "") or final_task_result.get("artifact_status") or evt.get("artifact_status")
    terminal_cost = _events()._authoritative_terminal_cost(
        str(task_id or ""), task,
        final_task_result if isinstance(final_task_result, dict) else {}, evt,
        pathlib.Path(ctx.DRIVE_ROOT),
    )
    eff_cost = terminal_cost.get("accounted_upper_bound_usd")
    eff_rounds = terminal_cost.get("total_rounds")
    known_result = final_task_result if isinstance(final_task_result, dict) else {}
    report = schedule_report_fields(known_result)
    task_done_event = {
        "ts": evt.get("ts", utc_now_iso()),
        "type": "task_done",
        "task_id": task_id,
        # #1578: the lineage this writer already holds, never reconstructed from history.
        **{key: str(known_result.get(key) or (task or {}).get(key) or evt.get(key)) for key in (
            "root_task_id", "parent_task_id") if known_result.get(key) or (task or {}).get(key) or evt.get(key)},
        "task_type": task_type,
        "chat_id": row_chat_identity(
            _events()._bound_project_chat_id(
                ctx, task_id,
                (final_task_result.get("parent_task_id") if isinstance(final_task_result, dict) else "") or evt.get("parent_task_id"),
                (final_task_result.get("root_task_id") if isinstance(final_task_result, dict) else "") or evt.get("root_task_id"),
            ) or None,
            evt.get("chat_id"),
            (final_task_result.get("chat_id") if isinstance(final_task_result, dict) else None),
            default=HIDDEN_CHAT_ID,
        ),
        "status": str(final_task_result.get("status") or evt.get("status") or ""),
        "wake_silent": known_result.get("wake_silent") is True, **report, **work_label(known_result, task),
        **recorded_task_name(known_result),
        **{key: known_result[key] for key in ("wake_summary", "wake_summary_own", "fold_read", "read_spans", "schedule_name")
           if known_result.get(key) and not (report and key.startswith("wake_summary"))},
        **({} if report else summary_name_word(known_result)),
        "quiet_effective": quiet_finish(known_result),
        # The direct-turn fact rides the rebuilt terminal so the chat block keys
        # its chrome on host truth: the worker frame carries it, the durable
        # result carries it, and a reaper-delivered terminal reads the result.
        "_is_direct_chat": bool(evt.get("_is_direct_chat") or (
            isinstance(final_task_result, dict) and final_task_result.get("_is_direct_chat"))),
        "execution_owner": final_task_result.get("execution_owner") or evt.get("execution_owner") or {},
        "root_phase_checkpoint": final_task_result.get("root_phase_checkpoint") or {},
        "outcome_axes": outcome_axes,
        "reason_code": reason_code,
        "artifact_status": artifact_status,
        **terminal_cost,
    }
    if str(evt.get("typed_routing_action") or "").strip():
        task_done_event["typed_routing_action"] = str(evt.get("typed_routing_action") or "").strip()
    if isinstance(artifact_bundle, dict):
        task_done_event["artifact_bundle"] = artifact_bundle
    for name in ("cancel_origin", "finalization_recovery"):  # what the status fold reads beside the axes
        if isinstance(final_task_result.get(name), dict):
            task_done_event[name] = dict(final_task_result[name])
    if final_task_result.get("terminal_origin"):
        task_done_event["terminal_origin"] = str(final_task_result["terminal_origin"])
    if isinstance(final_task_result.get("delegated_runs_unreconciled"), list):  # the current debt, an explicit [] included
        task_done_event["delegated_runs_unreconciled"] = list(final_task_result["delegated_runs_unreconciled"])
    review_status = final_task_result.get("review_status") if isinstance(final_task_result, dict) else None
    if not isinstance(review_status, dict):
        review_status = evt.get("review_status")
    if isinstance(review_status, dict):
        task_done_event["review_status"] = review_status
    if review_projection := _events()._task_done_review_projection(final_task_result, evt):
        task_done_event["review_projection"] = review_projection
    model_execution = final_task_result.get("model_execution")  # its Standard retry too (``keep_standard_retry``)
    if isinstance(model_execution, dict):
        task_done_event["model_execution"] = model_execution
    try:
        task_done_event["logged_at"] = utc_now_iso()  # the append observation; ts keeps completion time
        append_jsonl(ctx.DRIVE_ROOT / "logs" / "events.jsonl", task_done_event)
    except Exception:
        log.warning("Failed to log task_done to events.jsonl", exc_info=True)

    if task_type == "evolution":
        _events()._handle_evolution_task_done(
            ctx,
            evt=evt,
            task_id=task_id,
            task=task,
            task_done_event=task_done_event,
            outcome_axes=outcome_axes,
            cost=eff_cost,
            rounds=eff_rounds,
        )

    _events()._finish_task_done_dispatch(evt, ctx, task_id=task_id, worker_id=wid, task=task,
                                         final_task_result=final_task_result, task_done_event=task_done_event, row=row)
    # Only after dispatch releases the child. A hard-timeout reaper released
    # its detached slot before publishing; the event selects this path, but
    # only its settled result can supply the missing child and tree identity.
    checkpoint_task = task
    if row is None and evt.get("_timeout_reap_finished") is True:
        from ouroboros.task_status import SETTLED_STATUSES

        if (known_result.get("status") in SETTLED_STATUSES
                and known_result.get("parent_task_id") and known_result.get("root_task_id")):
            checkpoint_task = known_result
    if task_id and str(checkpoint_task.get("delegation_role") or "") == "subagent":
        _events()._maybe_checkpoint_coop_on_tree_quiescence(ctx, checkpoint_task, str(task_id))
