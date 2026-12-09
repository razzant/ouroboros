"""Tool arguments and responses for granting, attesting, toggling and deleting installed skills."""
from __future__ import annotations

import json
from typing import Any, Optional

from ouroboros.tools.registry import ToolContext


_TRUE_LITERALS = {"true", "yes", "on", "1"}
_FALSE_LITERALS = {"false", "no", "off", "0"}


def _coerce_bool_arg(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_LITERALS:
            return True
        if lowered in _FALSE_LITERALS:
            return False
    return None


def _handle_toggle_skill(
    ctx: ToolContext, skill: str = "", enabled: Any = None,
    expected_content_hash: str = "", owner_source: dict | None = None,
    **_kwargs: Any,
) -> str:
    skill_name = str(skill or "").strip()
    if not skill_name:
        return "⚠️ SKILL_TOGGLE_ERROR: 'skill' argument is required."
    if enabled is None:
        return "⚠️ SKILL_TOGGLE_ERROR: 'enabled' (true|false) is required."
    coerced = _coerce_bool_arg(enabled)
    if coerced is None:
        return (
            "⚠️ SKILL_TOGGLE_ERROR: 'enabled' must be a boolean or one of "
            f"{sorted(_TRUE_LITERALS | _FALSE_LITERALS)}. "
            f"Got {enabled!r} ({type(enabled).__name__})."
        )
    from ouroboros.skill_lifecycle_actions import run_skill_action

    payload = run_skill_action(
        ctx, skill_name, "enable" if coerced else "disable",
        expected_content_hash=expected_content_hash, owner_source=owner_source,
    )
    if payload.get("error"):
        return "⚠️ SKILL_TOGGLE_ERROR: " + json.dumps(payload, ensure_ascii=False)
    payload["message"] = f"Skill {skill_name!r} enabled={payload.get('enabled', False)}"
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _handle_skill_owner_action(
    ctx: ToolContext, skill: str, action: str, expected_content_hash: str,
    owner_source: dict, items: list[str] | None = None, preview: bool = False,
    settings_digest: str = "", confirm_other_servers: bool = False,
) -> str:
    """Carry expressed owner intent to its real effect without an HTTP self-call."""
    from ouroboros.skill_lifecycle_actions import preview_connect_mcp, run_skill_action

    if action not in {"grant", "attest", "delete", "connect_mcp"}:
        return "⚠️ SKILL_ACTION_BLOCKED: use toggle_skill for enable/disable."
    payload = preview_connect_mcp(ctx, skill, owner_source) if action == "connect_mcp" and preview is True else run_skill_action(
        ctx, skill, action, expected_content_hash=expected_content_hash, owner_source=owner_source, items=items,
        settings_digest=settings_digest, confirm_other_servers=confirm_other_servers is True,
    )
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    return "⚠️ SKILL_ACTION_BLOCKED: " + rendered if payload.get("error") else rendered

_TOGGLE_SCHEMA = {
    "name": "toggle_skill",
    "description": (
        "Enable or disable a skill (enabling requires permitted review_gate outside Cyber Pro + blocking grants, and auto-installs/repairs isolated dependencies). "
        "For selected-skill development, interpret actual owner authorization (Repair and run authorizes enabling; repair-and-review alone does not)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "skill": {"type": "string", "description": "Skill name."},
            "enabled": {"type": "boolean", "description": "True=enable, False=disable."},
            "expected_content_hash": {"type": "string", "description": "Optional exact selected payload hash."},
            "owner_source": {"type": "object", "description": "Owner source when enabling selected skill (omitted=task origin; same shape as skill_owner_action)."},
        },
        "required": ["skill", "enabled"],
    },
}


_OWNER_ACTION_SCHEMA = {
    "name": "skill_owner_action",
    "description": (
        "Apply an already-expressed owner instruction to one exact skill revision: grant manifest permissions/keys, attest (requires preflight), "
        "delete local external skill, or connect_mcp (preview=true first, then confirm with owner's answer as owner_source). "
        "Ordinary Repair never implies these; use toggle_skill for enable/disable."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "skill": {"type": "string"},
            "action": {"type": "string", "enum": ["grant", "attest", "delete", "connect_mcp"]},
            "expected_content_hash": {"type": "string", "description": "Current content hash from list_skills."},
            "items": {"type": "array", "items": {"type": "string"}, "description": "grant only: manifest key/permission names (never secret values)."},
            "preview": {"type": "boolean", "description": "connect_mcp: return preview without writing."},
            "settings_digest": {"type": "string", "description": "connect_mcp confirm: settings_digest from preview."},
            "confirm_other_servers": {"type": "boolean", "description": "connect_mcp confirm: owner accepted other_servers starting too."},
            "owner_source": {"type": "object", "description": "{kind:'chat',ref:{chat_id,client_message_id,ts,text_sha256}} | {kind:'quiz',task_id,quiz_id} (answered) | {kind:'mailbox',task_id,msg_id}."},
        },
        "required": ["skill", "action", "expected_content_hash", "owner_source"],
    },
}
