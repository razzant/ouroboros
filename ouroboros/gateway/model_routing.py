"""Owner settings door for the routing profile and independent plugin model assignments."""

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ouroboros import remote_recipients, routing_policy
from ouroboros.gateway._helpers import request_json_or
from ouroboros.gateway.owner_settings import (
    SettingsChangedElsewhere, _owner_audit, _owner_update_settings, owner_write_guard,
    settings_document_mutation, unsaved_error,
)
from ouroboros.gateway.state_publication import settings_written


def model_routing_routes() -> list[Route]:
    return [Route("/api/model-routing", endpoint=api_model_routing, methods=["POST"])]


def result_view(*sources) -> dict | None:
    """Owner-facing opening selection for the addressed episode, excluding private settings and grants."""
    for source in sources:
        if not isinstance(source, dict):
            continue
        value = source.get("model_routing_result")
        if (isinstance(value, dict) and value.get("status") in ("selected", "default", "unavailable")
                and isinstance(value.get("model"), str) and isinstance(value.get("reason"), str)):
            return {key: value[key] for key in ("status", "model", "reason")}
    return None


@owner_write_guard
async def api_model_routing(request: Request) -> JSONResponse:
    from ouroboros.gateway.settings import _run_settings_writer

    return await _run_settings_writer(_save_model_routing, request, await request_json_or(request, {}))


def _save_model_routing(request: Request, body) -> JSONResponse:
    try:
        selection = routing_policy.save_request(body)
    except ValueError as exc:
        return unsaved_error(str(exc), 400, code="model_routing_invalid")
    answer = remote_recipients.current_answer()
    observed = routing_policy.subscription_observations(routing_policy.request_routes(selection))

    def transform(current):
        if selection["if_unchanged"] != routing_policy.settings_revision(current):
            raise SettingsChangedElsewhere("The routing profile changed. Reload it before saving.")
        return current

    def complete(document, prepared, connection_plan):
        with remote_recipients.owner_answer(answer):
            routing_policy.complete_save(document, prepared, connection_plan, selection, observed)

    transform.complete_routing = complete
    try:
        with settings_document_mutation(), remote_recipients.owner_answer(None):
            receipt = _owner_update_settings(transform, authored_keys=(routing_policy.SETTINGS_KEY,))
            if receipt:
                settings_written(request)  # A GET after this receipt must not reuse a pre-save flight.
            current = routing_policy.public_settings()
    except ValueError as exc:
        return unsaved_error(str(exc), 400, code="model_routing_invalid")
    if receipt:
        _owner_audit(request, "model_routing", {"revision": current["revision"], "policy": "policy" in selection,
                                                "tool_models": "tool_models" in selection})
    return JSONResponse({"model_routing": current}, headers={"Cache-Control": "no-store"})
