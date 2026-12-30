"""POST /api/tasks/{task_id}/model: one owner act on a durable root's primary, or on its processing tier."""
from __future__ import annotations

import asyncio
import logging

from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros.gateway._helpers import json_error, request_drive_root, request_json_or
from ouroboros.gateway.schema import validate_ingress
from ouroboros.gateway.work_contracts import TaskFallbackCondition, TaskModelCondition, TaskModelRequest, WorkRetryRoute
from ouroboros.owner_model import ModelActRefused, has_saved_receipt, request as request_model
from ouroboros.settings_tier_boot import CODE as PROCESSING_PENDING, ProcessingUpdatePending


def _validate_conditions(body: dict) -> None:
    """Check the shape of a press or bulk request before looking up a receipt."""
    shown = body.get("if_fallback")
    if shown is not None:
        primary = shown.get("primary")
        if (body["action"] not in {"keep", "return", "wait"} or not shown["model"].strip()
                or set(shown) - TaskFallbackCondition.__annotations__.keys()
                or "role" in shown and not shown["role"].strip()
                or ("primary" in shown) != (body["action"] in {"return", "wait"})
                or primary and (set(primary) - WorkRetryRoute.__annotations__.keys() or not primary["model"].strip()
                                or "basis" in primary and not primary["basis"].strip())):
            raise ValueError("Expected the displayed fallback and, for Return or Wait, the primary to retry")
    expected = body.get("if_current")
    if expected is not None:
        if (body["action"] not in {"set", "follow", "processing"} or not expected["model"].strip()
                or expected["task_attempt"] is not None and expected["task_attempt"] < 0
                or (expected["source"] == "default") != (expected["tier"] == "")
                or any(value is not None and (not value.strip() or len(value) > 128)
                       for value in (expected["model_request_id"], expected["processing_request_id"]))):
            raise ValueError("Expected the work's current primary, attempt and recorded processing choice")
        place = expected.get("chosen_on")
        if place is not None and place != [] and not (
                len(place) == 2 and isinstance(place[0], str) and place[0].strip()
                and isinstance(place[1], bool)):
            raise ValueError("chosen_on must be null, [] or [model, use_local]")
    if "if_target" in body and (body["action"] != "processing" or not body["if_target"].strip()
                                or expected is not None and body["processing"] not in {"fast", "ultrafast"}):
        raise ValueError("if_target identifies the destination of a new processing choice")
    if "bind_existing" in body:
        from ouroboros.provider_models import parse_claudexor_model

        if (body["bind_existing"] is not True or body["action"] != "processing" or body["processing"] != "fast"
                or expected is None or "chosen_on" not in expected or expected["tier"] != "fast"
                or expected["source"] not in {"owner", "room"} or "restore_source" in body or "if_target" in body):
            raise ValueError("Binding requires a complete Fast choice on this computer's subscription")
        parse_claudexor_model(expected["model"])  # an Auto program alone does not identify a model
    if "restore_source" in body and (
            expected is None or body["action"] != "processing"
            or body["processing"] not in {"", "standard", "economy"}
            or (body["restore_source"] == "default") != (body["processing"] == "")):
        raise ValueError("Restore requires if_current and the prior Default, Standard or Economy with its source")


async def api_task_model(request: Request) -> JSONResponse:
    from ouroboros import remote_recipients as recipients
    from ouroboros.cancel_intents import CancelIntentProjectionCorrupt
    from ouroboros.composer_cognition import normalize_model_choice
    from ouroboros.store import StoreBusy
    from ouroboros.task_results import validate_task_id

    try:
        task_id = validate_task_id(request.path_params.get("task_id"))
    except ValueError as exc:
        return json_error(str(exc), 400, reason_code="task_model_invalid")
    body = await request_json_or(request, {})
    errors = validate_ingress(body, TaskModelRequest)
    if isinstance(body, dict) and set(body) - TaskModelRequest.__annotations__.keys():
        errors.append("Unexpected fields in a model act")
    if not errors and set(body.get("if_current", {})) - TaskModelCondition.__annotations__.keys():
        errors.append("Unexpected fields in the work condition")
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
        _validate_conditions(body)
        if body["action"] == "set":
            chosen = normalize_model_choice({**body, "kind": "model"})
            body = {**body, "model": chosen["model"], "use_local": chosen["use_local"]}
        elif body["action"] == "processing":
            from ouroboros.model_slots import normalize_call_tier

            body = {**body, "processing": normalize_call_tier(body["processing"])}
    except ValueError as exc:
        return json_error(str(exc), 400, task_id=task_id, reason_code="task_model_invalid")
    # A files toggle rides on set. Bind that intent before looking up a retry, without retaining consent data.
    if answer and answer.get("media_scope") == "work":
        if body["action"] != "set":
            return json_error("Only set can change file sharing.", 400, task_id=task_id, reason_code="task_model_invalid")
        body["_media_on_existing_model"] = True
    try:
        if (body["action"] in {"set", "keep"}
                and not await asyncio.to_thread(has_saved_receipt, task_id, body, root=request_drive_root(request))):
            recipient, expected = await asyncio.to_thread(_confirmed, request, task_id, body, answer)
            # The act carries the confirmed recipient; keep always pins the sampled fallback route.
            if recipient:
                body = {**body, "recipient": recipient}
            if expected is not None:
                body = {**body, "_expected_keep": expected}
        result = await asyncio.to_thread(request_model, task_id, body)
    except (recipients.RecipientsUnconfirmed, recipients.RecipientPreview) as exc:  # nothing accepted
        return json_error(str(exc), 409, task_id=task_id, reason_code=exc.code, recipients=exc.view)
    except ProcessingUpdatePending as exc:
        return json_error(str(exc), 409, task_id=task_id, reason_code=PROCESSING_PENDING, saved=False)
    except ModelActRefused as exc:
        return json_error(str(exc), exc.status, task_id=task_id, reason_code=exc.code,
                          **({"successor_task_id": exc.successor} if exc.successor else {}))
    except CancelIntentProjectionCorrupt:
        return json_error("The saved Stop requests could not be read. Repair the record before retrying.",
                          503, task_id=task_id, reason_code="cancel_intent_projection_corrupt")
    except Exception as exc:
        if isinstance(exc, StoreBusy) and exc.reason == "contention":
            busy = ModelActRefused("model_control_busy", 503)
            return json_error(str(busy), busy.status, task_id=task_id, reason_code=busy.code)
        logging.getLogger(__name__).exception("Could not confirm model control for task %s", task_id)
        return json_error("The saved choice could not be confirmed. Retry the same request.", 503,
                          task_id=task_id, reason_code="model_control_unavailable")
    return JSONResponse({key: value for key, value in result.items() if key not in {"decided_at", "_conditional"}})


def _confirmed(request: Request, task_id: str, body: dict, answer: dict | None) -> tuple[dict | None, tuple[str, bool] | None]:
    """This work's own model on a server engine: what its conversation would send there, shown and answered before
    the act is accepted (``remote_recipients.judge_work_switch``). What this work's own card or start stamp already
    confirmed for that very recipient is not asked again: its writer keeps it (``owner_model.admit``)."""
    from ouroboros import remote_recipients
    from ouroboros.gateway._helpers import request_drive_root
    from ouroboros.owner_model import eligibility, matches_fallback
    from ouroboros.task_results import load_task_result
    from supervisor import queue as q

    with q._queue_lock:
        meta = q.RUNNING.get(task_id)
        live_task = meta.get("task") if isinstance(meta, dict) else None
        lead = meta.get("lead") if isinstance(meta, dict) else None
        fact = dict(lead) if isinstance(lead, dict) else {}
        if not isinstance(live_task, dict):
            live_task = next((row for row in q.PENDING if row.get("id") == task_id), None)
    if not isinstance(live_task, dict) or eligibility(live_task):
        return None, None  # admit refuses with live_call_model_unsupported / not_a_root_task before asking consent
    expected = None
    if body["action"] == "keep":
        if not matches_fallback(fact, body):
            # Never preview a different recipient. Carry the mismatch into admission, where a concurrent
            # receipt wins and a new press still fails even if the displayed fallback has returned.
            return None, ("", False)
        model, use_local = str(fact["model"]), bool(fact.get("use_local", False))
        expected = (model, use_local)
    else:
        model, use_local = body["model"], body["use_local"]
    root = request_drive_root(request)
    task = load_task_result(root, task_id, strict=True)
    from supervisor.queue_transitions import settled_status_of
    if not task or eligibility(task) or settled_status_of(task):
        return None, None  # admit refuses with live_call_model_unsupported / not_a_root_task before asking consent
    row = task or {}
    category = str(row.get("usage_category") or (row.get("metadata") or {}).get("usage_category") or "")
    with remote_recipients.owner_answer(answer):
        found = remote_recipients.judge_work_switch("lead", model, use_local, root=root,
                                                    task_id=task_id, category=category, own=True, task=task)
    return found, expected
