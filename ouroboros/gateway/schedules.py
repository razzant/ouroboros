"""Scheduled task HTTP surface."""

from __future__ import annotations

import asyncio

from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros.dialogue_provenance import PRESENCE_BINDING_AUTHORITY_KEY, PRESENCE_BINDING_RELATION_KEY
from ouroboros.gateway._helpers import (
    json_error, json_exception, request_drive_root, request_json_or, run_sync_to_completion,
)
from ouroboros.gateway.completion_gist import short_schedule_gists
from ouroboros.schedule_contract import (
    HOST_ATTESTED_TEMPLATE_FIELDS, RESERVED_TEMPLATE_FIELDS, WATCH_TRIGGER_KEYS, cron_error, normalize_until,
    owner_door_intent, schedule_id_error, timezone_error,
)


def _enabled_value(payload: dict) -> bool | str:
    if "enabled" not in payload:
        return True
    value = payload.get("enabled")
    if isinstance(value, bool):
        return value
    return "enabled must be a JSON boolean"


async def api_schedules_list(_request: Request) -> JSONResponse:
    return await asyncio.to_thread(_schedules_list, _request)


def _schedules_list(_request: Request) -> JSONResponse:
    try:
        from supervisor.queue import ScheduleStoreUnreadable, load_schedule_store, schedule_activity_projection

        try:
            store = load_schedule_store(request_drive_root(_request))
        except ScheduleStoreUnreadable as exc:
            # "No schedules" is a claim; an unparseable table means the state is
            # UNKNOWN, and the Activity section says so instead of showing empty.
            return json_error(str(exc), 503)
        from supervisor.followup_policy import observed_store
        from supervisor.schedule_watch import unread_since_boot

        view = observed_store(request_drive_root(_request), store)
        for row in view.get("tasks") or []:
            unread_since_boot(row)  # this process runs the watch reader, so only here is its boot known
        return JSONResponse(short_schedule_gists(schedule_activity_projection(view)))
    except Exception as exc:
        return json_exception(exc)


async def api_schedules_upsert(request: Request) -> JSONResponse:
    try:
        body = await request_json_or(request, {})
        if not isinstance(body, dict):
            return json_error("request body must be a JSON object", 400)
        if err := schedule_id_error(str(body.get("id") or "")):
            return json_error(err, 400)
        trigger = body.get("trigger") if isinstance(body.get("trigger"), dict) else {}
        trigger_type = str(trigger.get("type") or "cron")
        # Dropped in silence, each would leave a schedule its caller believes bounded (an omitted until keeps the end).
        if "until" in trigger:
            return json_error("until ends a cron schedule from beside trigger and not inside it; a watch ends at its "
                              "max_runs", 400)
        until = ""
        if "until" in body:
            if trigger_type in {"once", "watch"}:
                return json_error("until ends a recurring cron schedule; a one-time run has only its run_at, and a watch "
                                  "ends at its max_runs", 400)
            if not isinstance(body["until"], str):
                return json_error('until must be a string: an ISO 8601 instant with its UTC offset, or "" for no end; '
                                  "omit it to keep the current end", 400)
            try:
                until = normalize_until(body["until"])
            except ValueError as exc:
                return json_error(str(exc), 400)
        if trigger_type == "cron":
            expr = str(trigger.get("expr") or body.get("cron") or "").strip()
            if err := cron_error(expr):
                return json_error(err, 400)
            if "max_runs" in {*trigger, *body}:
                return json_error("a cron schedule has no max_runs (a watch does): end it with until, an ISO 8601 instant "
                                  "with its UTC offset, beside trigger", 400)
            trigger = {"type": "cron", "expr": expr}
        elif trigger_type == "once":
            # One-shot definitions use the same timestamp parser as task-authored
            # follow-ups; lifecycle controls use the dedicated action endpoint.
            from ouroboros.deadline_utils import parse_deadline_ts

            instant = parse_deadline_ts(str(trigger.get("run_at") or "").strip())
            if instant is None:
                return json_error("trigger.run_at must be a parseable ISO 8601 instant", 400)
            trigger = {"type": "once", "run_at": instant.isoformat()}
        elif trigger_type == "watch":
            # An existing watch's new label, rarer reads or fewer runs; the stored row alone holds its bound read, so
            # a new watch or anything more is refused under the write lock (schedule_watch.settle).
            trigger = {key: trigger[key] for key in WATCH_TRIGGER_KEYS if key in trigger}
        else:
            return json_error("trigger.type must be cron, once or watch", 400)
        task = body.get("task") if isinstance(body.get("task"), dict) else {}
        if reserved := RESERVED_TEMPLATE_FIELDS & task.keys():
            return json_error(f"scheduled task template contains host-owned fields: {', '.join(sorted(reserved))}", 400)
        if "metadata" in task and not isinstance(task.get("metadata"), dict):
            return json_error("scheduled task template metadata must be an object", 400)
        metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
        # The relation is this door's refusal, not a reserved template field: the host's own follow-ups keep it.
        if reserved := (RESERVED_TEMPLATE_FIELDS | {PRESENCE_BINDING_RELATION_KEY}) & metadata.keys():
            return json_error(f"scheduled task template metadata contains host-owned fields: {', '.join(sorted(reserved))}", 400)
        if str(task.get("type") or "task") != "task":
            return json_error("scheduled task templates must use type='task'", 400)
        if "priority" in task:
            try:
                int(task.get("priority"))
            except (TypeError, ValueError):
                return json_error("scheduled task priority must be an integer", 400)
        if err := timezone_error(str(body.get("timezone") or "")):
            return json_error(err, 400)
        default_task_text = None
        if not task:
            task = {"type": "task"}
            default_task_text = str(body.get("description") or body.get("name") or "Scheduled task")
        # This owner door creates Main self-work or the named room's default.
        # Existing followups retain their recorded explicit resource/none intent.
        task = {**task, "metadata": dict(task.get("metadata") or {})}
        # Who supplied the text, the words a run carried and a Presence carrier are the host's facts: a GET's copy (or
        # any caller's) is set aside here and named in the answer; the write derives them from the CURRENT row, so an
        # edit of a host-written Place follow-up keeps that follow-up's carrier and a new row gets none.
        host_facts = HOST_ATTESTED_TEMPLATE_FIELDS | {"presence", PRESENCE_BINDING_AUTHORITY_KEY}
        ignored = [f"task.metadata.{key}" for key in host_facts & task["metadata"].keys()]
        for key in host_facts:
            task["metadata"].pop(key, None)
        new_intent = owner_door_intent(task.get("project_id"))
        enabled = _enabled_value(body)
        if isinstance(enabled, str):
            return json_error(enabled, 400)
        # Only the fields the owner authors here. Provenance, run history and the
        # consumed receipt belong to the runtime and are merged from the CURRENT
        # row inside the write lock — reading them here would merge a snapshot
        # that is already stale.
        record = {
            "id": str(body.get("id") or "").strip(),
            "name": str(body.get("name") or body.get("id") or "scheduled-task").strip(),
            "description": str(body.get("description") or "").strip(),
            **({"enabled": enabled} if "enabled" in body else {}),
            "timezone": str(body.get("timezone") or "").strip(),
            **({"until": until} if "until" in body else {}),  # omitted keeps the row's end; blank is none
            "trigger": trigger,
            "task": task,
        }
        from supervisor.queue import ScheduleRefused, ScheduleStoreUnreadable, upsert_scheduled_task

        try:
            stored = await run_sync_to_completion(
                upsert_scheduled_task, record, drive_root=request_drive_root(request), actor="owner:gateway", writer_kind="owner",
                reason=str(body.get("reason") or "").strip(), new_resource_intent=new_intent,
                text_supplier={"kind": "schedule_api"}, default_task_text=default_task_text, enable_unbounded_by_default=True)
        except ScheduleRefused as refusal:
            # 409 when the write could not be made safely (audit or prior room check);
            # 400 when the request itself asks for something this door cannot do.
            conflict = refusal.status in {"audit_unavailable", "origin_unavailable", "schedule_changed"}
            audit = refusal.audit_receipt
            return json_error(refusal.message, 409 if conflict else 400,
                              **(audit if audit.get("operation_id") or audit.get("adopted") else {}))
        except ScheduleStoreUnreadable as exc:
            return json_error(str(exc), 409)
        from ouroboros.consciousness_authority import schedule_author
        from supervisor.schedule_view import schedule_display_definition

        ignored.extend(stored.pop("ignored_fields", []))
        stored = schedule_display_definition({**stored, "author": schedule_author(stored)})
        return JSONResponse({"ok": stored.get("audit") == "recorded", "schedule": stored,
                             **({"ignored_fields": sorted(ignored)} if ignored else {})})
    except Exception as exc:
        return json_exception(exc)


async def api_schedules_action(request: Request) -> JSONResponse:
    """Apply one named lifecycle action to an existing schedule.

    The owner surface names the ACTION it wants; nothing infers a command from a
    free-text reason. Both the Activity buttons and the agent tool land on the
    same audited seam in ``supervisor.queue_schedules``, so they cannot drift
    apart in what a disable, a delete or a restore actually means.
    """
    try:
        schedule_id = str(request.path_params.get("schedule_id") or "").strip()
        if err := schedule_id_error(schedule_id):
            return json_error(err, 400)
        body = await request_json_or(request, {})
        if not isinstance(body, dict):
            return json_error("request body must be a JSON object", 400)
        from supervisor.queue import SCHEDULE_ACTIONS, mutate_scheduled_task
        from supervisor.schedule_lifecycle import OWNER_ASSIGN_ACTION

        action = str(body.get("action") or "").strip().lower()
        allowed = SCHEDULE_ACTIONS | {OWNER_ASSIGN_ACTION}
        if action not in allowed:
            return json_error(f"action must be one of {sorted(allowed)}", 400)
        reason = str(body.get("reason") or "").strip()
        if not reason:
            return json_error("reason is required for a schedule lifecycle action", 400)
        if "until" in body:  # an action keeps the row's end; taken in silence, it would end nothing
            return json_error("until is set by POST /api/schedules; an action keeps the schedule's end, so give the end "
                              "there first, then restore", 400)
        history_only = body.get("history_only", False)
        relation = str(body.get("relation") or "")
        if not isinstance(history_only, bool) or (history_only and (action != "restore" or relation)):
            return json_error("history_only must be boolean; true requires restore without a relationship change", 400)
        return JSONResponse(mutate_scheduled_task(
            action, schedule_id, reason=reason, actor="owner:gateway", writer_kind="owner",
            drive_root=request_drive_root(request), expected_hold_id=str(body.get("expected_hold_id") or ""),
            relation=relation, owner_door=True, history_only=history_only,
            expected_assignment_revision=str(body.get("expected_assignment_revision") or ""),
        ))
    except Exception as exc:
        return json_exception(exc)


async def api_schedules_delete(request: Request) -> JSONResponse:
    try:
        schedule_id = str(request.path_params.get("schedule_id") or "").strip()
        if err := schedule_id_error(schedule_id):
            return json_error(err, 400)
        from supervisor.queue import mutate_scheduled_task

        return JSONResponse(mutate_scheduled_task(
            "delete", schedule_id, reason="owner deleted the schedule", actor="owner:gateway", writer_kind="owner",
            drive_root=request_drive_root(request),
        ))
    except Exception as exc:
        return json_exception(exc)
