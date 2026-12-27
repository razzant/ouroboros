"""POST /api/tasks/{task_id}/model: one owner act on a durable root's primary, or on its processing tier."""
from __future__ import annotations

import asyncio

from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros.gateway._helpers import json_error, json_exception, request_drive_root, request_json_or
from ouroboros.gateway.schema import validate_ingress
from ouroboros.gateway.work_contracts import TaskModelRequest
from ouroboros.owner_model import ModelActRefused, has_saved_receipt, request as request_model


async def api_task_model(request: Request) -> JSONResponse:
    from ouroboros import remote_recipients as recipients
    from ouroboros.composer_cognition import normalize_model_choice
    from ouroboros.task_results import validate_task_id

    try:
        task_id = validate_task_id(request.path_params.get("task_id"))
    except ValueError as exc:
        return json_error(str(exc), 400, reason_code="task_model_invalid")
    body = await request_json_or(request, {})
    errors = validate_ingress(body, TaskModelRequest)
    if isinstance(body, dict) and set(body) - {"request_id", "action", "model", "use_local", "processing",
                                               recipients.CONFIRMATION_FIELD}:
        errors.append("Unexpected fields in a model act")
    if errors:
        return json_error(errors[0], 400, task_id=task_id, reason_code="task_model_invalid")
    try:  # the owner's answer about a server engine rides beside the act, never in it
        answer = recipients.normalize_answer(body.get(recipients.CONFIRMATION_FIELD))
    except ValueError as exc:
        return json_error(str(exc), 400, task_id=task_id, reason_code="recipient_confirmation_invalid")
    body = {key: value for key, value in body.items() if key != recipients.CONFIRMATION_FIELD}
    if not body["request_id"].strip() or len(body["request_id"]) > 128:
        return json_error("A stable request_id of 1–128 characters is required", 400,
                          task_id=task_id, reason_code="request_id_required")
    if body["action"] != "set" and any(key in body for key in ("model", "use_local")):
        return json_error("Only set accepts model and use_local", 400, task_id=task_id, reason_code="task_model_invalid")
    if (body["action"] == "processing") != ("processing" in body):
        return json_error("Only processing, and always processing, names a tier", 400,
                          task_id=task_id, reason_code="task_model_invalid")
    try:
        if body["action"] == "set":
            chosen = normalize_model_choice({**body, "kind": "model"})
            body = {**body, "model": chosen["model"], "use_local": chosen["use_local"]}
        elif body["action"] == "processing":
            from ouroboros.model_slots import normalize_call_tier

            body = {**body, "processing": normalize_call_tier(body["processing"])}
    except ValueError as exc:
        return json_error(str(exc), 400, task_id=task_id, reason_code="task_model_invalid")
    try:
        if (body["action"] in {"set", "keep"}
                and not await asyncio.to_thread(has_saved_receipt, task_id, body["request_id"], root=request_drive_root(request))):
            recipient, expected = await asyncio.to_thread(_confirmed, request, task_id, body, answer)
            # The act carries the confirmed recipient; keep always pins the sampled fallback route.
            if recipient:
                body = {**body, "recipient": recipient}
                if answer and answer.get("media_scope") == "work":
                    body["_media_on_existing_model"] = True
            if expected is not None:
                body = {**body, "_expected_keep": expected}
        result = await asyncio.to_thread(request_model, task_id, body)
    except (recipients.RecipientsUnconfirmed, recipients.RecipientPreview) as exc:  # nothing accepted
        return json_error(str(exc), 409, task_id=task_id, reason_code=exc.code, recipients=exc.view)
    except ModelActRefused as exc:
        return json_error(str(exc), exc.status, task_id=task_id, reason_code=exc.code)
    except Exception as exc:
        return json_exception(exc, 503)
    return JSONResponse({key: value for key, value in result.items() if key != "decided_at"})  # the receipt's own time stays internal


def _confirmed(request: Request, task_id: str, body: dict, answer: dict | None) -> tuple[dict | None, tuple[str, bool] | None]:
    """This work's own model on a server engine: what its conversation would send there, shown and answered before
    the act is accepted (``remote_recipients.judge_work_switch``). What this work's own card or start stamp already
    confirmed for that very recipient is not asked again: its writer keeps it (``owner_model.admit``)."""
    from ouroboros import remote_recipients
    from ouroboros.gateway._helpers import request_drive_root
    from ouroboros.owner_model import eligibility
    from ouroboros.task_results import load_task_result
    from supervisor import queue as q

    with q._queue_lock:
        meta = q.RUNNING.get(task_id)
        live_task = meta.get("task") if isinstance(meta, dict) else None
        fact = (meta.get("lead") or {}) if isinstance(meta, dict) else {}
        if not isinstance(live_task, dict):
            live_task = next((row for row in q.PENDING if row.get("id") == task_id), None)
    if isinstance(live_task, dict) and eligibility(live_task):
        return None, None  # admit refuses with live_call_model_unsupported / not_a_root_task before asking consent
    expected = None
    if body["action"] == "keep":
        if fact.get("basis") != "fallback" or not fact.get("model"):
            # Carry the sampled absent-fallback state into locked admission so task_not_live / cancel_pending /
            # saved-receipt replay keep exact precedence while a primary->fallback race still refuses.
            return None, ("", False)
        model, use_local = str(fact["model"]), bool(fact.get("use_local", False))
        expected = (model, use_local)
    else:
        model, use_local = body["model"], body["use_local"]
    root = request_drive_root(request)
    task = load_task_result(root, task_id, strict=True)
    if task and eligibility(task):
        return None, None  # admit refuses with live_call_model_unsupported / not_a_root_task before asking consent
    row = task or {}
    category = str(row.get("usage_category") or (row.get("metadata") or {}).get("usage_category") or "")
    with remote_recipients.owner_answer(answer):
        found = remote_recipients.judge_work_switch("lead", model, use_local, root=root,
                                                    task_id=task_id, category=category, own=True, task=task)
    return found, expected
