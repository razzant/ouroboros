"""Builds the task a worker receives from an admitted schedule_subagent request."""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, Iterable

from ouroboros.depth_evidence import parse_task_depth
from ouroboros.dialogue_provenance import PRESENCE_BINDING_AUTHORITY_KEY, presence_binding_authority_metadata
from ouroboros.runtime_limits import MAX_SUBAGENT_DEPTH_HARD_CAP
from ouroboros.subagents import subagent_intent_fields
from supervisor.event_observation import PROGRESS_ANCESTORS_FIELD, progress_ancestors


def admitted_child_progress_ancestors(parent_id: Any, parent: dict, running: dict) -> tuple[str, ...]:
    """Extend the parent's captured chain once at child admission, independent of room or retry aliases.

    Pre-upgrade parents can lack a chain. Follow their known parent edges in the live map, without
    searching PENDING or fetching extra history. Each event's existing direct parent/root still index.
    """
    def live_parent(task_id: str) -> dict:
        row = running.get(task_id)
        return row["task"] if isinstance(row, dict) and isinstance(row.get("task"), dict) else {}

    return _known_progress_ancestors(parent_id, parent, live_parent)


def _progress_parent_id(task: dict) -> str:
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    return str(task.get("parent_task_id") or metadata.get("parent_task_id") or "").strip()


def _known_progress_ancestors(parent_id: Any, parent: dict, lookup: Callable[[str], dict]) -> tuple[str, ...]:
    known: list[str] = []
    while (pid := str(parent_id or "").strip()) and pid not in known and len(known) < MAX_SUBAGENT_DEPTH_HARD_CAP:
        known.append(pid)
        if carried := progress_ancestors(parent):
            return tuple(dict.fromkeys((*known, *carried)))[:MAX_SUBAGENT_DEPTH_HARD_CAP]
        parent_id = _progress_parent_id(parent)
        parent = lookup(parent_id)
    return tuple(known)


def restore_progress_ancestors(tasks: Iterable[dict], *sources: Iterable[dict | None]) -> None:
    """Fill legacy order stamps from known queue rows before returning work; never infer parentage from a room or root."""
    missing = [(task, parent) for task in tasks if not progress_ancestors(task) and (parent := _progress_parent_id(task))]
    if not missing:
        return
    by_id = {task_id: row for rows in sources for row in rows
             if isinstance(row, dict) and (task_id := str(row.get("id") or "").strip())}

    def saved_parent(task_id: str) -> dict:
        return by_id.get(task_id, {})

    for task, parent in missing:
        known = _known_progress_ancestors(parent, saved_parent(parent), saved_parent)
        if len(known) > 1 and str(task.get("id") or "").strip() not in known:
            task[PROGRESS_ANCESTORS_FIELD] = known


def build_scheduled_task_payload(fields: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize an admitted schedule event into the worker payload shape."""

    tid = str(fields.get("tid") or "")
    chat_id = int(fields.get("chat_id") or 0)
    text = str(fields.get("text") or "")
    desc = str(fields.get("desc") or "")
    expected_output = str(fields.get("expected_output") or "")
    constraints = str(fields.get("constraints") or "")
    role = str(fields.get("role") or "")
    task_context = str(fields.get("task_context") or "")
    depth = parse_task_depth(fields.get("depth"), default=0)
    root_task_id = str(fields.get("root_task_id") or "")
    session_id = str(fields.get("session_id") or "")
    actor_id = str(fields.get("actor_id") or "")
    delegation_role = str(fields.get("delegation_role") or "")
    memory_mode = str(fields.get("memory_mode") or "")
    drive_root = str(fields.get("drive_root") or "")
    child_drive_root = str(fields.get("child_drive_root") or "")
    budget_drive_root = str(fields.get("budget_drive_root") or "")
    root_cost_ceiling_usd = fields.get("root_cost_ceiling_usd")
    task_constraint = fields.get("task_constraint") if isinstance(fields.get("task_constraint"), dict) else None
    required_capabilities = fields.get("required_capabilities") if isinstance(fields.get("required_capabilities"), list) else []
    workspace_root = str(fields.get("workspace_root") or "")
    workspace_mode = str(fields.get("workspace_mode") or "")
    project_id = str(fields.get("project_id") or "")
    allowed_resources = fields.get("allowed_resources") if isinstance(fields.get("allowed_resources"), dict) else {}
    task_contract = fields.get("task_contract") if isinstance(fields.get("task_contract"), dict) else {}
    depth_provenance = fields.get("depth_provenance") if isinstance(fields.get("depth_provenance"), dict) else {}
    parent_id = fields.get("parent_id")
    # Intent only; dispatch derives every effective lane/executor fact later.
    requested_model_lane = str(fields.get("requested_model_lane") or fields.get("model_lane") or "auto")
    intent = subagent_intent_fields(fields)
    intent.update(
        requested_model_lane=requested_model_lane,
        parent_model_lane=str(fields.get("parent_model_lane") or ""),
        required_model_lane=str(fields.get("required_model_lane") or ""),
        requested_executor=str(fields.get("requested_executor") or "").strip().lower() or "auto",
    )
    task_group_id = str(fields.get("task_group_id") or "")
    task_group = fields.get("task_group") if isinstance(fields.get("task_group"), dict) else {}
    subagent_envelope = fields.get("subagent_envelope") if isinstance(fields.get("subagent_envelope"), dict) else {}
    configured_subagent = fields.get("configured_subagent") if isinstance(fields.get("configured_subagent"), dict) else {}
    from ouroboros.supervisor_route import validate_cognitive_route
    parent_cognitive_route = validate_cognitive_route(fields.get("parent_cognitive_route"))
    # The inherited execution allowance (#939) rides with the other admission-time options.
    directory_options = {key: fields[key] for key in ("directory_strategy", "scope_paths", "execution_timeout_sec")
                         if key in fields}
    source_bindings = {key: copy.deepcopy(fields[key]) for key in ("parent_workspace", "workspace_copy")
                       if isinstance(fields.get(key), dict)}
    if "executor_ref" in fields and fields.get("executor_ref") not in (None, {}):
        from ouroboros.workspace_executor_paths import validate_raw_executor_ref

        source_bindings["executor_ref"] = validate_raw_executor_ref(fields["executor_ref"])
    # A child inherits its tree origin: a consciousness label, category and level, and the owner's words.
    origin_metadata = fields.get("origin_metadata") if isinstance(fields.get("origin_metadata"), dict) else {}
    # A child of a Presence-bound task inherits only the binding it acts for, never the speaker's
    # ``metadata.presence``; a malformed carrier stays a Presence one and narrows to nothing.
    carrier = ({PRESENCE_BINDING_AUTHORITY_KEY: fields[PRESENCE_BINDING_AUTHORITY_KEY]}
               if PRESENCE_BINDING_AUTHORITY_KEY in fields else {})
    binding_authority = presence_binding_authority_metadata(carrier, task_contract=task_contract)
    task: Dict[str, Any] = {
        "id": tid,
        "type": "task",
        "chat_id": chat_id,
        "text": text,
        "description": desc,
        "objective": desc,
        "expected_output": expected_output,
        "constraints": constraints,
        "role": role,
        "context": task_context,
        "depth": depth,
        "root_task_id": root_task_id,
        "session_id": session_id,
        "actor_id": actor_id,
        "delegation_role": delegation_role,
        "memory_mode": memory_mode,
        "drive_root": drive_root,
        "child_drive_root": child_drive_root,
        "budget_drive_root": budget_drive_root,
        "root_cost_ceiling_usd": root_cost_ceiling_usd,
        "task_constraint": task_constraint,
        "required_capabilities": required_capabilities,
        "workspace_root": workspace_root,
        "workspace_mode": workspace_mode,
        "project_id": project_id,
        "allowed_resources": allowed_resources,
        "task_contract": task_contract,
        "depth_provenance": depth_provenance,
        "model_lane": requested_model_lane,
        **intent,
        "task_group_id": task_group_id,
        "task_group": task_group,
        "subagent_envelope": subagent_envelope,
        "configured_subagent": configured_subagent,
        "parent_cognitive_route": parent_cognitive_route,
        **directory_options,
        **source_bindings,
        "metadata": {
            "resource_intent": copy.deepcopy(fields.get("resource_intent") or {}),
            "parent_task_id": parent_id,
            "root_task_id": root_task_id,
            "session_id": session_id,
            "actor_id": actor_id,
            "delegation_role": delegation_role,
            "role": role,
            "memory_mode": memory_mode,
            "task_constraint": task_constraint,
            "required_capabilities": required_capabilities,
            "child_drive_root": child_drive_root,
            "workspace_root": workspace_root,
            "workspace_mode": workspace_mode,
            "allowed_resources": allowed_resources,
            "task_contract": task_contract,
            "depth_provenance": depth_provenance,
            "model_lane": requested_model_lane,
            **intent,
            "task_group_id": task_group_id,
            "task_group": task_group,
            "subagent_envelope": subagent_envelope,
            "configured_subagent": configured_subagent,
            "parent_cognitive_route": parent_cognitive_route,
            **directory_options,
            **source_bindings,
            "root_cost_ceiling_usd": root_cost_ceiling_usd,
            **origin_metadata,
            **binding_authority,
        },
    }
    if not drive_root:
        task.pop("drive_root", None)
    if not budget_drive_root:
        task.pop("budget_drive_root", None)
    if task_constraint is None:
        task.pop("task_constraint", None)
        task["metadata"].pop("task_constraint", None)
    if not required_capabilities:
        task.pop("required_capabilities", None)
        task["metadata"].pop("required_capabilities", None)
    if parent_id:
        task["parent_task_id"] = parent_id
    if delegation_role != "subagent":
        # Generic/root schedule events do not have the subagent transition's
        # own exact-id preflight. Ask the queue to perform its strict lookup
        # under the queue lock before this payload can gain custody.
        task["_require_unique_task_id"] = True
    return task
