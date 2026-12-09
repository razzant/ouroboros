"""Native inspection and maintenance tools over the same service as Accounts.

No installer, account action, arbitrary control path or private job ledger lives
here. A returned operation id is custody to inspect, never a completed update.
"""
from __future__ import annotations

import json

from ouroboros import harness_maintenance as service
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result


def _result(ctx, call):
    try:
        body = call()
        status, code = "ok", "OK"
    except (ClaudexorUnavailable, ValueError) as exc:
        http_status, body = service.maintenance_problem(exc)
        status, code = (("blocked", "ACCESS_BLOCKED") if http_status == 403 else
                        ("error", "TOOL_ARG_ERROR") if http_status == 400 else
                        ("unavailable", "CAPABILITY_UNAVAILABLE"))
    return _publish_tool_result(ctx, ToolResult(status=status, code=code,
                                text=json.dumps(body, ensure_ascii=False, allow_nan=False)))


def _inspect_harness(ctx: ToolContext, harnesses: list | None = None, operation_id: str = "",
                     fresh: bool = False, check_latest: bool = False) -> str:
    def inspect():
        if operation_id:
            if harnesses or fresh or check_latest:
                raise ValueError("An operation_id read cannot also inspect harness installations")
            return service.inspect_operation(operation_id, ctx=ctx)
        return service.inspect_harnesses(harnesses or [], fresh=fresh, check_latest=check_latest, ctx=ctx)
    return _result(ctx, inspect)


def _maintain_harness(ctx: ToolContext, action: str, harness: str = "", target: str = "latest",
                      version: str = "", request_id: str = "", operation_id: str = "") -> str:
    def maintain():
        if action == "cancel":
            return service.cancel_maintenance(operation_id, ctx=ctx)
        if action != "update" or not harness or operation_id:
            raise ValueError("Use update with a harness, or cancel with operation_id")
        if target not in {"latest", "version"}:
            raise ValueError("Unknown maintenance target")
        if (target == "version") != bool(version):
            raise ValueError("Supply version only for target='version'")
        requested = {"kind": target, **({"version": version} if version else {})}
        return service.start_maintenance({"harness": harness, "target": requested}, request_id, ctx=ctx)
    return _result(ctx, maintain)


def maintenance_tool_entries() -> list[ToolEntry]:
    return [
        ToolEntry("inspect_harness", {
            "name": "inspect_harness",
            "description": (
                "Read-only check of installed harness CLIs (versions, vendor latest with check_latest=true, available actions) "
                "or one retained maintenance operation (operation_id alone). Never starts engines/logins/models."
            ),
            "parameters": {"type": "object", "properties": {
                "harnesses": {"type": "array", "items": {"type": "string"}, "description": "Exact harness ids (omit for all)."},
                "operation_id": {"type": "string", "description": "Retained operation id (omit other selectors)."},
                "fresh": {"type": "boolean", "default": False},
                "check_latest": {"type": "boolean", "default": False},
            }, "additionalProperties": False},
        }, _inspect_harness),
        ToolEntry("maintain_harness", {
            "name": "maintain_harness",
            "description": (
                "Update/install (target='latest'|'version') or cancel an engine CLI maintenance operation (inspect_harness first; never touches accounts/logins). "
                "Updates modify files in place and require a stable request_id: reuse exact body+id after a lost reply, never mint a new id. "
                "Track completion via inspect_harness(operation_id=...)."
            ),
            "parameters": {"type": "object", "properties": {
                "action": {"type": "string", "enum": ["update", "cancel"]},
                "harness": {"type": "string", "description": "update: exact engine harness id."},
                "target": {"type": "string", "enum": ["latest", "version"], "default": "latest"},
                "version": {"type": "string", "description": "target=version: exact version to install."},
                "request_id": {"type": "string", "description": "update: stable id (<=256 printable ASCII; reuse with same body after lost reply)."},
                "operation_id": {"type": "string", "description": "cancel: operation id."},
            }, "required": ["action"], "additionalProperties": False},
        }, _maintain_harness),
    ]
