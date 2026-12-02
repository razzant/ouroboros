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
        "Enable or disable a skill. Disabled skills are excluded from "
        "skill_exec regardless of review status. Enabling requires the "
        "skill's review_gate to permit the current bytes (outside Cyber Pro: "
        "a current executable reviewer verdict or a qualified author "
        "acceptance of these exact bytes) and all blocking grants: host permissions, protected core keys "
        "and keys covered by the last grant decision. Pending custom keys are not supplied but do not block. "
        "Enabling installs or refreshes the declared isolated dependencies "
        "itself (a review is never needed for packages) and repairs an enabled skill whose packages broke. "
        "For selected-skill development, interpret the real owner request: "
        "Repair and run authorizes enabling and leaving the repaired skill running. "
        "The host resolves that task's original owner message when owner_source is omitted; "
        "automatic repair-and-review alone grants no enable authority."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "skill": {
                "type": "string",
                "description": "Skill name.",
            },
            "enabled": {
                "type": "boolean",
                "description": "True to enable, False to disable.",
            },
            "expected_content_hash": {"type": "string", "description": "Optional exact selected payload revision."},
            "owner_source": {"type": "object", "description": "Existing owner source when enabling a selected skill; omitted uses the task's actual owner origin. Use a newer message/quiz/mailbox reply after an intentional disable. Same shape as skill_owner_action."},
        },
        "required": ["skill", "enabled"],
    },
}


_OWNER_ACTION_SCHEMA = {
    "name": "skill_owner_action",
    "description": (
        "Carry an already expressed owner instruction to one exact skill revision: "
        "grant manifest-requested permissions/settings keys, perform eligible owner attestation, "
        "delete a local external skill, or connect_mcp: write the skill's declared MCP servers as Settings rows and "
        "turn MCP on, once the owner saw its preview (what will run, every other server it starts; usually a quiz) "
        "and answered: that answer is the confirm's owner_source. Ordinary Repair does not imply these actions. "
        "Interpret the referenced owner's actual words; do not invent a source or treat an ID "
        "as approval. Host validates source membership, caller and revision. Attestation covers any skill origin "
        "and requires deterministic preflight. "
        "Use toggle_skill for ordinary enable/disable."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "skill": {"type": "string"},
            "action": {"type": "string", "enum": ["grant", "attest", "delete", "connect_mcp"]},
            "expected_content_hash": {"type": "string", "description": "Current selected content hash from list_skills."},
            "items": {"type": "array", "items": {"type": "string"}, "description": "For grant only: exact manifest-requested key/permission names, never secret values."},
            "preview": {"type": "boolean", "description": "connect_mcp only: return the exact change and its disclosure; write nothing."},
            "settings_digest": {"type": "string", "description": "connect_mcp confirm: the settings_digest its preview returned."},
            "confirm_other_servers": {"type": "boolean", "description": "connect_mcp confirm: the owner accepted that the preview's other_servers start too."},
            "owner_source": {
                "type": "object",
                "description": (
                    "Existing source: {kind:'chat',ref:{chat_id,client_message_id,ts,text_sha256}}; "
                    "{kind:'quiz',task_id,quiz_id}; or {kind:'mailbox',task_id,msg_id}. "
                    "Quiz/mailbox must belong to this task; a quiz must already be answered."
                ),
            },
        },
        "required": ["skill", "action", "expected_content_hash", "owner_source"],
    },
}
