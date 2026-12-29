"""``POST /api/tasks/{task_id}/continue`` — the owner's Continue of an interrupted or author-stopped root.

Owner Batch4 (1A). The body carries ONLY ``{"action_nonce"}``: a random id the
client keeps across retry and reload, so the same press always answers the
same admission (``supervisor/continuation_admission.py``); a new press is a
new nonce. A timeout on the client is never "not admitted" — it retries with
the same nonce. ``held`` can also reflect a newer Pause or Panic. Only
``blockers`` identify the wait for the earlier task's writers.

The admission takes the queue lock and writes durable records, so it runs off
the event loop (``run_sync_to_completion``): a disconnected request still
settles the one admission it started, and the same nonce rejoins it.
"""

from __future__ import annotations

from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros.gateway._helpers import json_error, json_exception, request_json_or, run_sync_to_completion
from ouroboros.task_results import validate_task_id
from ouroboros.utils import utc_now_iso

_NOT_FOUND = frozenset({"predecessor_missing"})
_UNAVAILABLE = frozenset({"predecessor_record_unreadable", "successor_record_unreadable",
                          "continuation_claim_unwritable", "queue_snapshot_persist_failed",
                          "continuation_unconfirmed", "task_id_lookup_failed", "queue_not_restored",
                          "continuation_drive_unavailable", "project_routing_fence_lookup_failed"})


def _declared_press(request: Request) -> dict:
    """Who the caller says pressed, read as a settings write declares it (``declared_settings_origin``): a recorded
    declaration that grants nothing and proves nobody. A request that declares no one stays ``{}``: unknown."""
    from ouroboros.control_actor import PAUSE_AUTHORS
    from ouroboros.gateway.owner_settings import declared_settings_origin

    origin = declared_settings_origin(request)
    if origin["actor"] not in PAUSE_AUTHORS:
        return {}
    return {"actor": origin["actor"], "declared": True, "surface": origin["surface"], "at": utc_now_iso(),
            **({"task_id": origin["actor_task_id"]} if origin.get("actor_task_id") else {})}


async def api_task_continue(request: Request) -> JSONResponse:
    try:
        task_id = validate_task_id(request.path_params.get("task_id"))
    except ValueError as exc:
        return json_error(str(exc), 400)
    body = await request_json_or(request, {})
    if not isinstance(body, dict) or any(key != "action_nonce" for key in body):
        return json_error("continue accepts only {\"action_nonce\"}", 400, task_id=task_id,
                          reason_code="unexpected_fields")
    if not isinstance(body.get("action_nonce"), str):
        return json_error("action_nonce must be a string", 400, task_id=task_id, reason_code="invalid_action_nonce")
    try:
        from supervisor.continuation_admission import admit_continuation

        result = await run_sync_to_completion(admit_continuation, task_id, declared_by=_declared_press(request),
                                              action_nonce=body["action_nonce"])
    except ValueError as exc:
        return json_error(str(exc), 400, task_id=task_id, reason_code="invalid_action_nonce")
    except Exception as exc:
        return json_exception(exc, 503)
    if result.get("ok"):
        return JSONResponse(result)
    error = str(result.get("error") or "continue_refused")
    status = 503 if result.get("unconfirmed") or error in _UNAVAILABLE else 404 if error in _NOT_FOUND else 409
    message = "continue unconfirmed" if result.get("unconfirmed") else "continue refused"
    return json_error(f"{message}: {error}", status, task_id=task_id, reason_code=error,
                      **{key: result[key] for key in ("successor_task_id", "cause", "gaps", "state", "action_nonce", "unconfirmed") if result.get(key)})
