"""Compact public projections for ``GET /api/tasks`` list rows and queue snapshots.

Full task envelopes live behind ``GET /api/tasks/{id}`` (``ouroboros tasks show``).
List rows summarize swarm receipts and omit trace carriers and peer-letter words
before the public deep copy, then compact other evidence and custody. Queue-only
reads skip task results.
"""
from __future__ import annotations

from typing import Any, Dict

from ouroboros.work_stop import failed_wake_return_fields
from ouroboros.work_stop_view import refusal_view, stop_view

# Neither carrier feeds a surviving public normalization (loop cost stays inside loop_outcome).
_TRACE_DETAIL_FIELDS = frozenset({"trace_refs", "loop_outcome"})

# Megabyte evidence/custody fields omitted from GET /api/tasks list rows (kept on GET /api/tasks/{id}).
# ``result``, ``artifacts`` metadata, and ``swarm_receipt`` summary stay on list rows (pinned by headless/swarm API tests).
LIST_ROW_DROPPED_FIELDS = frozenset({
    *_TRACE_DETAIL_FIELDS,
    "verification_ledger",
    "review_evidence",
    "subagent_envelope",
    "promotion_intent",
    "mutation_evidence",
    "plan_record",
    "held_owner_messages",
    "_update_quiz_post_answer",
    "work_order_room_words",
    "work_order_room_gaps",
    "governing_owner_words",
    "governing_owner_words_gaps",
    "governing_schedule_text",
    "park_task",
    "context",
    "continuation_narrative",
    "owner_mailbox",
    "resume_notice",
    "read_spans",
    "origin_message_text",
    "plan_review_state",
    "acceptance_debt",
    "review_status",
    "subagent_availability",
    "schedule_admission",
    "task_acceptance_review_accounting",
    "review_thread_releases",
    "delegated_result_taken",
    "payload_release",
    "trace_summary",
    "task_contract",
    "image_base64",
})

_BULK_METADATA_KEYS = frozenset({
    "task_contract",
    "main_routing_manifest",
    "governing_owner_words",
    "governing_owner_words_gaps",
    "governing_schedule_text",
    "work_order_room_words",
    "work_order_room_gaps",
    "routing_contract",
    "project_routing_manifest",
    "subagent_envelope",
    "owner_corpus",
    "origin_message_text",
    "wake_observation",
    "project_last_task_result",
    "current_chat",
    "workspace_preflight",
    "workspace_copy",
    "late_answer",
    "image_base64",
    "input_manifest",
    "chat_attachment_uploads",
})

# Operational keys needed by web/modules/activity.js, chat.js, work_status.js, and CLI on queue rows.
_QUEUE_TASK_KEYS = frozenset({
    "id", "type", "chat_id", "project_id", "root_task_id", "parent_task_id",
    "original_task_id", "timeout_retry_from", "delegation_role", "subagent_name",
    "_attempt", "depth", "priority", "started_at", "queued_at", "deadline_at",
    "_is_direct_chat", "_presence_turn", "_presence_run", "detached_at", "detached_by",
    "title", "suggested_name", "description", "objective", "text",
    "project_admission_hold", "can_resume", "cancelable",
    "lane_wait", "origin", "source",
})

_QUEUE_METADATA_KEYS = frozenset({
    "root_task_id", "parent_task_id", "original_task_id", "project_id",
    "timeout_retry_from", "delegation_role",
    "wake_cause", "origin", "source", "execution_transport",
})

_QUEUE_HOLD_KEYS = frozenset({
    "reason", "selected", "blockers", "door", "cause", "release", "ui_code",
    "held_at", "detail", "reason_text", "wait_for",
})


def _compact_metadata(meta: Any) -> Dict[str, Any]:
    if not isinstance(meta, dict):
        return {}
    out: Dict[str, Any] = {}
    for key, value in meta.items():
        if key in _BULK_METADATA_KEYS:
            continue
        if key == "continuation" and isinstance(value, dict):
            compact_cont = {k: v for k, v in value.items() if k not in {"owner_sources", "messages", "prompt"}}
            if compact_cont:
                out[key] = compact_cont
        else:
            out[key] = value
    return out


def _swarm_receipt_summary(receipt: Dict[str, Any], task_id: Any) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"summary_only": True}
    if isinstance(task_id, str) and task_id:
        summary["detail_task_id"] = task_id
    if (state := receipt.get("state")) in ("closed", "provisional"):
        summary["state"] = state
    if type(revision := receipt.get("revision")) is int and revision >= 0:
        summary["revision"] = revision
    if isinstance(coverage := receipt.get("coverage"), dict):
        measured: Dict[str, Any] = {}
        if (tree := coverage.get("tree")) in ("complete", "unknown"):
            measured["tree"] = tree
        if type(actors := coverage.get("actors_observed")) is int and actors >= 0:
            measured["actors_observed"] = actors
        if measured:
            summary["coverage"] = measured
    if isinstance(refused := receipt.get("refused_starts"), list):
        summary["refused_starts_count"] = len(refused)
    return summary


def _without_letter_words(fields: Dict[str, Any]) -> Dict[str, Any]:
    """A row or its metadata with each Reply on a peer-letter part as its stored, shallow reference.

    The part's whole words ride a turn's ``reply_reference`` and a session child's frozen
    ``work_order_reply_views``; the durable record and ``GET /api/tasks/{id}`` keep them.
    """
    reply, views = fields.get("reply_reference"), fields.get("work_order_reply_views")
    if not isinstance(reply, dict) and not isinstance(views, dict):
        return fields
    from ouroboros.chat_references import stored_reply
    from ouroboros.peer_letter_reply import is_key

    if isinstance(reply, dict) and is_key(reply.get("address")):
        fields = {**fields, "reply_reference": stored_reply(reply)}
    if isinstance(views, dict) and any(map(is_key, views)):
        fields = {**fields, "work_order_reply_views": {
            address: stored_reply(view) if is_key(address) else view for address, view in views.items()}}
    return fields


def _prepare_list_row(row: Dict[str, Any]) -> Dict[str, Any]:
    receipt, comparison = row.get("swarm_receipt"), row.get("swarm_comparison")
    out = dict(_without_letter_words(row))
    if isinstance(metadata := out.get("metadata"), dict):
        out["metadata"] = _without_letter_words(metadata)
    for key in _TRACE_DETAIL_FIELDS:
        out.pop(key, None)
    out.pop("swarm_comparison_omitted", None)  # this marker belongs to the projection
    if isinstance(receipt, dict):
        out["swarm_receipt"] = _swarm_receipt_summary(receipt, row.get("task_id"))
    elif receipt is not None:
        out.pop("swarm_receipt")  # a malformed value is no receipt
    if comparison is not None:
        out.pop("swarm_comparison")
        out["swarm_comparison_omitted"] = True  # the row's task_id opens the full text in detail
    return out


def project_task_pause(row: dict) -> dict:
    """Resolve the return for both task reads before the list drops the grant. Detail keeps its evidence."""
    pause = row.get("budget_pause")
    if isinstance(pause, dict) and (fields := failed_wake_return_fields(pause, stop=row.get("current_stop"))):
        return {**row, "budget_pause": {**pause, **fields}}
    return row


def compact_list_row(row: Dict[str, Any], *, project_public: bool = False) -> Dict[str, Any]:
    """Compact a task row; on HTTP reads use the shared public adapter before the remaining cuts."""
    row = _prepare_list_row(row)
    if project_public:
        from ouroboros.outcomes import public_task_result

        row = public_task_result(row)
    out: Dict[str, Any] = {}
    for key, value in project_task_pause(row).items():
        if key in LIST_ROW_DROPPED_FIELDS:
            continue
        if key == "metadata" and isinstance(value, dict):
            out[key] = _compact_metadata(value)
        elif key == "artifact_bundle" and isinstance(value, dict):
            out[key] = {"status": value["status"]} if "status" in value else {}
        elif key in ("budget_pause", "owner_pause", "stop") and isinstance(value, dict):
            out[key] = stop_view(value)
        elif key == "refusal" and isinstance(value, dict):
            out[key] = refusal_view(value)
        else:
            out[key] = value
    return out


def _compact_queue_task(task: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {key: task[key] for key in task if key in _QUEUE_TASK_KEYS}
    if isinstance(task.get("_budget_pause_hold"), dict):
        out["_budget_pause_hold"] = {k: v for k, v in task["_budget_pause_hold"].items() if k in _QUEUE_HOLD_KEYS}
    if isinstance(task.get("_budget_pause"), dict):
        out["_budget_pause"] = stop_view(task["_budget_pause"])
    if isinstance(task.get("metadata"), dict):
        meta = {k: task["metadata"][k] for k in task["metadata"] if k in _QUEUE_METADATA_KEYS}
        cont = task["metadata"].get("continuation")
        if isinstance(cont, dict):
            edges = {k: cont[k] for k in ("predecessor_task_id", "work_id", "work_name") if cont.get(k)}
            if edges:
                meta["continuation"] = edges
        if meta:
            out["metadata"] = meta
    return out


def compact_queue_snapshot(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Project operational queue rows for ``GET /api/tasks`` without raw megabyte task carriers."""
    from ouroboros.owner_quiz import wait_for_display

    out = dict(snapshot)
    for lane in ("running", "pending"):
        rows = out.get(lane)
        if not isinstance(rows, list):
            continue
        compact_rows = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            item = dict(row)
            if isinstance(wait := item.get("owner_wait"), dict):
                item["owner_wait"] = wait_for_display(wait, None)  # the queue alone has no card
            if isinstance(item.get("task"), dict):
                item["task"] = _compact_queue_task(item["task"])
            compact_rows.append(item)
        out[lane] = compact_rows
    if isinstance(out.get("budget_root_fences"), list):
        out["budget_root_fences"] = [
            ({**({"root_task_id": fence["root_task_id"]} if fence.get("root_task_id") else {}), **stop_view(fence)}
             if isinstance(fence, dict) else fence)
            for fence in out["budget_root_fences"]
        ]
    return out
