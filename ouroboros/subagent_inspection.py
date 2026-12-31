"""Inspect a configured actor from this task's settings, without starting it."""
from __future__ import annotations

import json

from ouroboros.claudexor_observations import quota_availability, resource_rows, subject_rows
from ouroboros.configured_subagents import roster_handles
from ouroboros.subagent_runtime import (
    SubagentSelectionError, runtime_subagent_settings, offered_subagents, resolve_configured_row,
)


def _passive_computer(name: str, settings) -> dict:
    """The last passive observation of computer ``name`` (``remote_engines.status``: no host is contacted)."""
    from ouroboros.remote_engines import status

    try:
        seen = next((row.get("observation") for row in status(settings) if row.get("name") == name), None)
    except Exception:  # an unread observation stays unknown, never this Mac's in its place
        seen = None
    return {"name": name, "observation": seen or {"state": "unknown"}}


def inspect_subagent(subagent_id: str, *, request_kind: str = "text", drive_root=None) -> dict:
    """Saved row intent and independently dated observations, never selection policy. ``start`` is what an ordinary
    start gets (``remote_placement.row_runs_on``); one on another computer reads none of this Mac's engine facts and
    polls nothing: its availability stays unknown beside that computer's last passive observation, and so does one
    whose placement cannot be read (``placement_unreadable``), with no computer's facts at all."""
    from ouroboros.gateway.claudexor_passive import _quota_payload
    from ouroboros.provider_models import claudexor_engine, parse_claudexor_model, provider_for_model
    from ouroboros.remote_placement import row_runs_on
    from ouroboros.route_spec import model_named_effort, route_spec_dict
    from ouroboros.utils import utc_now_iso

    if request_kind not in ("text", "image"):
        raise ValueError("request_kind must be text or image")
    settings = runtime_subagent_settings()
    resolution = offered_subagents(settings)
    if resolution.config is None:
        raise SubagentSelectionError("subagent_catalog_unavailable", "This task has no readable configured catalog")
    config = resolution.config
    row = resolve_configured_row(config, subagent_id, settings)
    route = row.route
    named_effort = model_named_effort(route)
    actor = {
        "subagent_id": roster_handles(config, settings)[row.subagent_id],
        "route": route_spec_dict(route, api_kind="api_model", pin_key="credential_profile_id"),
        "enabled": config.enabled and row.enabled,
        "catalog_enabled": config.enabled, "row_enabled": row.enabled,
        "access": row.access if route.is_session else None,
        "access_source": "configured_session" if route.is_session else "task_write_surface",
        "effort": named_effort or row.effort or "auto", "recommended_use": row.recommended_use,
        **({"effort_source": "model_name"} if named_effort else {}),
    }
    start = row_runs_on(row.subagent_id, route, settings, review=row.review_eligible)
    result = {"configured": actor, "start": start, "inspected_at": utc_now_iso(), "request_kind": request_kind,
              "availability": {"state": "unknown", "reason": "provider_observations_unavailable"},
              "execution_guaranteed": False}
    from ouroboros.config import DATA_DIR
    from ouroboros.subagent_metrics import read
    result["measurements"] = read(drive_root or DATA_DIR, row.subagent_id)
    if start.get("runs_on_by") == "placement_unreadable":  # where it starts is not known: no computer's quota answers
        result["availability"] = {"state": "unknown", "reason": "placement_unreadable"}
        return result
    # Placed there, or a route naming its engine: that computer's own facts or none, never this Mac's quota.
    if elsewhere := start.get("runs_on") or claudexor_engine(route.target_id):
        result["availability"] = {"state": "unknown", "reason": "remote_engine_unobserved"}
        result["computer"] = _passive_computer(elsewhere, settings)
        return result
    if route.is_session:
        # A work engine and the owned engine can have unrelated accounts with the same ID.
        # The passive reader below observes only the owned engine.
        from ouroboros import execution_domain
        from ouroboros.deployment_policy import DeploymentPolicyError

        try:
            owned = execution_domain.current() is None
        except DeploymentPolicyError:
            owned = False
        if not owned:
            result["availability"] = {"state": "unknown", "reason": "work_engine_unobserved"}
            return result
        harness, _, model = route.target_id.partition("=")
    elif (provider := provider_for_model(route.target_id)) == "claudexor":
        harness, model = parse_claudexor_model(route.target_id)
    else:
        if provider == "openrouter":
            from ouroboros.subagent_runtime import run_processing
            from ouroboros.supervisor_route import row_processing

            # Project this row before any work inheritance, with its own payer proof from the same read.
            actor["processing_on_route"] = run_processing({"route": actor["route"], **row_processing(row, settings)})
        return result
    model = model or None
    profile = "" if "row_account" in start else route.credential_profile_id  # another engine's pin names none here
    payload = _quota_payload(model=model, request_kind=request_kind)
    result["engine"] = {key: payload[key] for key in ("reads", "read_errors", "timings_ms")}
    result["engine"]["requested_scope"] = {"model": model, "requestKind": request_kind}
    if "availability_scope" in payload:
        result["engine"]["availability_scope"] = payload["availability_scope"]
    roster = payload.get("profiles", {})
    for source, target in (("quota", "snapshots"), ("quota_absences", "absences")):
        result["engine"][target] = subject_rows(payload.get(source), harness, profile)
    result["engine"]["resources"] = resource_rows(payload.get("resources"), harness, profile)
    result["engine"]["profiles"] = [wrapper for wrapper in roster.get("profiles", [])
        if wrapper.get("profile", {}).get("harness_id") == harness
        and (not profile or wrapper["profile"].get("profile_id") == profile)]
    envelope = {**result["engine"], "availability_scope": payload.get("availability_scope")}
    result["availability"] = quota_availability(
        envelope, harness, model=model, profile=profile, request_kind=request_kind)
    result["availability"]["scope"] = "quota_only"
    return result


def inspect_subagent_tool(ctx, subagent_id: str, request_kind: str = "text") -> str:
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    try:
        body = inspect_subagent(subagent_id, request_kind=request_kind,
                                drive_root=getattr(ctx, "budget_drive_root", None) or ctx.drive_root)
        result = ToolResult(status="ok", code="OK", text=json.dumps(body, ensure_ascii=False))
    except (ValueError, SubagentSelectionError) as exc:
        result = ToolResult(status="error", code="TOOL_ARG_ERROR", text=str(exc))
    return _publish_tool_result(ctx, result)
