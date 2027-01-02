"""Headless task gateway endpoints."""

from __future__ import annotations

import asyncio
import functools
import logging
import pathlib
import shutil
import uuid
from typing import Any, Dict, List, Optional

from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros.gateway._helpers import (
    UTF8JSONResponse, coerce_int, json_error, json_exception, migrating_error, public_attachments, request_drive_root,
    request_json_or, request_repo_dir, run_sync_to_completion, stage_initial_task_attachments, task_time_limits,
)
from ouroboros.gateway.cost_breakdown import _task_cost_breakdown_view  # noqa: F401
from ouroboros.gateway.contracts import TaskCreateRequest
from ouroboros.gateway.completion_gist import short_gist
from ouroboros.gateway.schema import validate_ingress
from ouroboros.depth_evidence import parse_task_depth
from ouroboros.project_naming import admission_names
from ouroboros.schedule_contract import CARRIED_PLACE_CAPTURE_SHA
from ouroboros.settings_scales import requested_effort
from supervisor.log_addressing import ProjectThreadConflict, ingress_chat_id
# Re-exported SSE surface (split out by the 1600-line module gate): route
# wiring, the CLI, and long-standing monkeypatch pins address these names on
# gateway.tasks; task_events resolves its patched collaborators back through
# this namespace at call time (see task_events._tasks_namespace).
from ouroboros.gateway.task_events import (  # noqa: F401
    _TaskEventFollower,
    _read_live_jsonl_entries,
    api_task_events,
    iter_task_events,
)
# Re-exported hurry ingress (same module-size split as task_events): route
# wiring and tests address gateway.tasks.api_task_hurry.
from ouroboros.gateway.task_hurry import api_task_hurry  # noqa: F401
from ouroboros.gateway.task_pause import api_task_pause, owner_tree_control_routes  # noqa: F401 -- same split as hurry
from ouroboros.gateway.task_decision import api_decision_answer, question_response  # noqa: F401
from ouroboros.gateway.task_archive import (
    chat_media_identity, directory_archives, download_refusal, plain_segments, serve_directory_archive, serve_task_file,
    task_artifact_location, recorded_identity, serve_letter_words, serve_task_source, serve_wrap_up_document,
)
from ouroboros.confined_files import root_spellings
from ouroboros.task_custody import task_artifact_stores
from ouroboros.headless import (
    ARTIFACTS_DIR,
    ARTIFACT_STATUS_FAILED,
    ARTIFACT_STATUS_PENDING,
    HEADLESS_TASKS_DIR,
    prepare_task_drive,
    task_artifacts_dir,
    write_workspace_preflight_artifact,
)
from ouroboros.contracts.task_contract import (
    attach_task_contract,
    normalize_acceptance_claims,
    normalize_allowed_resources,
    normalize_answer_protocol,
    normalize_bool,
    normalize_disabled_tools,
    normalize_resource_policy,
)
from ouroboros.outcomes import public_task_result
from ouroboros import artifacts as artifact_store
from ouroboros.artifacts import render_attachment_lines as _render_attachment_lines  # noqa: F401 - the chat lanes read it here
from ouroboros.workspace_admission import compose_task_text as _compose_task_text
from ouroboros.store import StoreError, StoreMigrating
from ouroboros.task_results import (
    STATUS_FAILED,
    STATUS_SCHEDULED,
    load_task_result,
    new_task_id,
    validate_task_id,
    write_task_result,
)
from ouroboros.task_status import (
    _EventsTailIndex,
    effective_task_result,
    load_effective_task_result,
    observe_cancellation_target,
)
from ouroboros.utils import sanitize_tool_result_for_log, utc_now_iso
from ouroboros.tool_access import path_is_relative_to, paths_overlap_casefold
from ouroboros.workspace_preflight import (
    collect_workspace_preflight,
    summarize_workspace_preflight,
)
from ouroboros.workspace_executor import normalize_executor_ref


log = logging.getLogger(__name__)

_RESERVED_METADATA_KEYS = frozenset({
    "work_kind", "schedule_writer_kind", "wake_cause", "focus", "consciousness_cause", "origin_wake_task_id",
    "task_id", "lead", "processing", "started_recipient", "room_choice", "_attachment_route",
    "parent_task_id",
    "root_task_id",
    "session_id",
    "actor_id",
    "delegation_role",
    "drive_root",
    "child_drive_root",
    "headless_child_drive_root",
    "budget_drive_root",
    "task_constraint",
    "task_contract",
    "requested_executor_route",  # a helper's frozen selection (subagent_messages), never a root caller's claim
    "input_sources",
    "allowed_resources",
    "deadline_at",
    "executor_ref",
    "workspace_executor",
    "project_id",
    # Owner provenance (its recorded absence, a late answer's place relation) belongs to the host, never a caller.
    "origin_message_ref", "origin_message_text", "origin_message_snapshot", "reply_reference", "late_answer", "_update_quiz_opening_seq", "_update_quiz_mirrors",
    "origin_suppressed", "origin_message_absent", "presence_binding_relation", "presence", "presence_event_identity", CARRIED_PLACE_CAPTURE_SHA,
    # Who wrote the text, the words a tree carries and a control press: host attestations, never a caller's.
    "objective_author", "context_author", "owner_corpus", "ui_control", "declared_author", "admission_author",
    "governing_owner_words", "governing_owner_words_absent", "governing_schedule_text",
    # A linked Ouroboros's letter and its agent author: stamped by the letter door alone (gateway/peer_letters_api).
    "peer_letter", "letter_author",
    # A Continue's chain, held owner rows, billing group and API receipt are the host's records of a work; a request
    # body carries none (the door writes its own receipt top-level, the queue its own billing group).
    "continuation", "held_owner_messages", "billing_group", "api_admission",
})


def _cleanup_api_admission_attempt(
    drive_root: pathlib.Path,
    task_id: str,
    admission_token: str,
    child_drive: Optional[pathlib.Path] = None,
) -> None:
    """Clean a known pre-enqueue failure while its reservation excludes rivals."""
    from supervisor import queue

    with queue._queue_lock:
        if (queue.ADMISSION_RESERVATIONS.get(task_id) != admission_token
                or task_id in queue.RUNNING or any(row.get("id") == task_id for row in queue.PENDING)):
            return
        try:
            if load_task_result(drive_root, task_id, strict=True) is not None:
                return
        except Exception:
            return  # unreadable identity is not proof of our preparation ownership
    # Keep the reservation through cleanup, but not Q through drive preparation.
    # Even a raising prepare_task_drive may have created a partial owned drive.
    from ouroboros.headless import remove_subagent_task_drive
    try:
        remove_subagent_task_drive(drive_root, task_id, live=queue.task_settlement_liveness,
                                   guard=queue.task_settlement_interlock, admission_rollback=True)
    except Exception:
        log.warning("Failed to clean child drive for rejected task %s", task_id, exc_info=True)
    try:
        shutil.rmtree(task_artifacts_dir(drive_root, task_id, create=False), ignore_errors=True)
    except Exception:
        log.warning("Failed to clean admission artifacts for task %s", task_id, exc_info=True)
    queue.release_task_admission(task_id, admission_token)


def _external_subagent_label(body: Dict[str, Any], metadata: Dict[str, Any]) -> bool:
    return any(
        str(source.get("delegation_role") or "").strip().lower() == "subagent"
        for source in (body, metadata)
    )


def _fold_contract_policies(body: Dict[str, Any], raw_metadata: Dict[str, Any], metadata: Dict[str, Any]):
    """Normalize the declarative contract policies from the request body into task
    metadata (extracted from api_tasks_create for the function-size gate; pure).
    Returns (allowed_resources, resource_policy, disabled_tools, acceptance_claims,
    error) — error is non-empty for an invalid service_teardown."""
    allowed_resources = normalize_allowed_resources(body.get("allowed_resources") or raw_metadata.get("allowed_resources") or {})
    if allowed_resources:
        metadata["allowed_resources"] = allowed_resources
    resource_policy = normalize_resource_policy(body.get("resource_policy") or raw_metadata.get("resource_policy") or {})
    if resource_policy:
        metadata["resource_policy"] = resource_policy
    disabled_tools = normalize_disabled_tools(body.get("disabled_tools") or raw_metadata.get("disabled_tools") or [])
    if disabled_tools:
        metadata["disabled_tools"] = disabled_tools
    acceptance_claims = normalize_acceptance_claims(body.get("acceptance_claims") or raw_metadata.get("acceptance_claims") or [])
    if acceptance_claims:
        metadata["acceptance_claims"] = acceptance_claims
    # v6.60.0: adapter-declared answer protocol ("" | "final_answer_line") — flows into
    # the task contract (and to subagents via the normal contract inheritance).
    answer_protocol = normalize_answer_protocol(body.get("answer_protocol") or raw_metadata.get("answer_protocol"))
    if answer_protocol:
        metadata["answer_protocol"] = answer_protocol
    if normalize_bool(body.get("review_answer") or raw_metadata.get("review_answer")):
        metadata["review_answer"] = True  # task_contract.review_answer: Required reviews the whole final answer
    service_teardown = str(body.get("service_teardown") or raw_metadata.get("service_teardown") or "").strip().lower()
    if service_teardown:
        if service_teardown not in {"stop", "keep"}:
            return allowed_resources, resource_policy, disabled_tools, acceptance_claims, "service_teardown must be 'stop' or 'keep'"
        metadata["service_teardown"] = service_teardown
    return allowed_resources, resource_policy, disabled_tools, acceptance_claims, ""


def _admission_rejection_response(
    admitted: Any,
    *,
    drive_root: pathlib.Path,
    task_id: str,
    project_id: str,
    workspace_root: Optional[pathlib.Path],
    child_drive: Optional[pathlib.Path],
    status_code: int = 409,
    detail: str = "Task was not scheduled because its admission fence is closed.",
) -> Optional[JSONResponse]:
    """Terminalize a typed queue refusal so no scheduled phantom remains."""
    if not (isinstance(admitted, dict) and admitted.get("_admission_blocked")):
        return None
    reason_code = str(admitted.get("_admission_blocked") or "admission_fence")
    if reason_code.startswith("project_routing_fence"):
        from ouroboros.project_dialogue import routing_refusal_cause

        detail = routing_refusal_cause("promote_chat_to_task", "failed", reason_code) + "."
    if reason_code == "invalid_task_depth":
        detail, status_code = str(admitted.get("_admission_detail") or "Task was not scheduled: depth must be a non-negative integer."), 400
    if reason_code == "task_id_lookup_failed":
        return JSONResponse(
            {
                "error": "Task identity authority is unreadable; no existing bytes were changed.",
                "task_id": task_id,
                "status": "rejected",
                "admission": {"reason_code": reason_code},
            },
            status_code=409,
        )
    if reason_code in {"duplicate_task_id", "admission_reservation_lost", "admission_reservation_owned"}:
        return JSONResponse(
            {
                "error": "Task id is already owned by another admission attempt.",
                "task_id": task_id,
                "status": "rejected",
                "admission": {"reason_code": reason_code},
            },
            status_code=409,
        )
    admission = {
        "reason_code": reason_code,
        "detail": str(admitted.get("_admission_detail") or ""),
        "project_id": str(admitted.get("_project_id") or project_id),
        "project_lifecycle": str(admitted.get("_project_lifecycle") or ""),
        "acceptance_fence_token": str(admitted.get("_acceptance_fence_token") or ""),
        "acceptance_fence_status": str(admitted.get("_acceptance_fence_status") or ""),
    }
    from supervisor.task_admission import persist_never_admitted_refusal

    write_refusal = persist_never_admitted_refusal if admitted.get("_admission_never_admitted") else write_task_result
    write_refusal(
        drive_root,
        task_id,
        **({"admission_token": str(admitted.get("_admission_owner_token") or "")}
           if admitted.get("_admission_never_admitted") else {"status": STATUS_FAILED}),
        reason_code=reason_code,
        admission=admission,
        **({"admission_outcome": "never_admitted"} if admitted.get("_admission_never_admitted") else {}),
        artifact_status=ARTIFACT_STATUS_FAILED if workspace_root else "",
        result=detail,
        accounted_upper_bound_usd=0.0,
    )
    if child_drive is not None:
        from ouroboros.headless import remove_subagent_task_drive
        from supervisor.queue import task_settlement_interlock, task_settlement_liveness
        removed = remove_subagent_task_drive(drive_root, task_id, live=task_settlement_liveness,
                                             guard=task_settlement_interlock, admission_rollback=True)
        write_task_result(
            drive_root,
            task_id,
            STATUS_FAILED,
            admission_cleanup={"child_drive_removed": bool(removed)},
        )
    try:
        from ouroboros.owner_keep import gate

        with gate(drive_root, task_id, timeout_sec=0) as kept:  # the owner's keep holds a rejected task's artifacts too
            if not kept:
                shutil.rmtree(task_artifacts_dir(drive_root, task_id, create=False), ignore_errors=True)
    except Exception:
        log.warning("Failed to clean rejected task artifacts for %s", task_id, exc_info=True)
    return JSONResponse(
        {
            "error": detail,
            "task_id": task_id,
            "status": STATUS_FAILED,
            "admission": admission,
        },
        status_code=status_code,
    )


def _enqueue_api_task_durably(
    task: Dict[str, Any],
    *,
    drive_root: pathlib.Path,
    task_id: str,
    admission_token: str,
    result_fields: Dict[str, Any],
) -> Dict[str, Any]:
    """Enqueue under Q and confirm snapshot publication off Q before acknowledging admission.
    Under Q again, merge and verify the exact receipt, preserving other result
    fields and defaulting a missing status to ``scheduled``.
    Unconfirmed persistence retains the row, reservation and resources for restore.
    Once the receipt is verified, release the reservation and try to reopen only
    the closure seen at enqueue, off Q and regardless of the task's current status.
    """
    from ouroboros.task_results import reopen_admitted_project
    from supervisor import queue

    with queue.capture_admitted_closure(task) as admitted_closure, queue.prepared_root_billing(task), queue._queue_lock:
        admitted = queue.enqueue_task(task)
        if isinstance(admitted, dict) and admitted.get("_admission_blocked"):
            admitted.update(_admission_never_admitted=True, _admission_owner_token=admission_token)
            return admitted
    try:
        if queue.publish_queue_snapshot(reason="api_task_create") is not True:  # durable before 202, outside Q
            raise RuntimeError("Queue snapshot persistence was not confirmed")
        with queue._queue_lock:
            current = load_task_result(drive_root, task_id, strict=True) or {}
            # Another writer's word stands (a Stop's "cancelled" text, a launch's "assigned"): the receipt adds its
            # token and the admission facts the record has not got.
            receipt = {key: value for key, value in result_fields.items() if key == "api_admission" or key not in current}
            write_task_result(drive_root, task_id, str(current.get("status") or STATUS_SCHEDULED),
                              _admitted_closure=(), **receipt)
            stored = load_task_result(drive_root, task_id, strict=True) or {}
            if stored.get("api_admission") != result_fields["api_admission"]:
                raise RuntimeError("The exact API admission receipt was not persisted")
    except Exception as exc:
        # An observer may raise AFTER atomic replacement. Read the exact
        # token; unknown persistence retains the queue row and its resources.
        try:
            stored = load_task_result(drive_root, task_id, strict=True) or {}
        except Exception:
            stored = {}
        if stored.get("api_admission") != result_fields["api_admission"]:
            return {**admitted, "_admission_uncertain": str(exc)}
    queue.release_task_admission(task_id, admission_token)
    # The verified receipt confirms admission even between the dispatch mark and RUNNING.
    reopen_admitted_project(drive_root, stored.get("project_id"), task_id, admitted_closure)
    return admitted


def _complete_api_task_admission(
    task: Dict[str, Any],
    *,
    drive_root: pathlib.Path,
    task_id: str,
    admission_token: str,
    project_id: str,
    description: str,
    allowed_resources: Dict[str, Any],
    deadline_at: str,
    workspace_root: Optional[pathlib.Path],
    workspace_mode: str,
    memory_mode: str,
    child_drive: Optional[pathlib.Path],
    artifacts: List[Dict[str, Any]],
    metadata: Dict[str, Any],
) -> JSONResponse:
    """Publish one API admission; retain custody when persistence is unknown."""
    from ouroboros.model_wait import execution_opening

    result_fields = {
        **({"created_at": task["created_at"]} if task.get("created_at") else {}),
        **{key: task.get(key) for key in (
            "parent_task_id", "root_task_id", "session_id", "actor_id", "delegation_role", "depth",
            "chat_id", "title", "suggested_name", "context", "expected_output", "constraints",
            "task_contract", "workspace_root",
        )},
        "project_id": project_id,
        **{k: v for k, v in task.items() if k == "_project_admission"},
        "description": description,
        "allowed_resources": allowed_resources,
        "deadline_at": deadline_at,
        "workspace_mode": workspace_mode,
        "memory_mode": memory_mode,
        "child_drive_root": str(child_drive or ""),
        "budget_drive_root": str(drive_root) if child_drive is not None else "",
        "artifacts": artifacts,
        "artifact_status": ARTIFACT_STATUS_PENDING if workspace_root else "",
        "metadata": metadata,
        **{key: task[key] for key in ("attachment_manifest", "attachment_manifest_ref", "reasoning_effort",
                                      "execution_timeout_sec") if key in task},
        **execution_opening(task),  # #939: nothing of it ran yet; a Continue before its first start reads 0
        "api_admission": {"token": admission_token, "status": "accepted"},
        "result": "Task accepted and durably scheduled.",
    }
    try:
        admitted = _enqueue_api_task_durably(
            task,
            drive_root=drive_root,
            task_id=task_id,
            admission_token=admission_token,
            result_fields=result_fields,
        )
        if admitted.get("_admission_uncertain"):
            return JSONResponse({"task_id": task_id, "status": "unconfirmed",
                                 "error": "Task admission persistence is unconfirmed; its resources were retained.",
                                 "detail": admitted["_admission_uncertain"]}, status_code=503)
        rejection = _admission_rejection_response(
            admitted,
            drive_root=drive_root,
            task_id=task_id,
            project_id=project_id,
            workspace_root=workspace_root,
            child_drive=child_drive,
        )
        if rejection is not None:
            return rejection
    except Exception as exc:
        # The queue may already have been observed or persisted. No broad
        # rollback can prove non-execution here, and unreadable is not refusal.
        log.warning("API task admission settlement is unconfirmed for %s", task_id, exc_info=True)
        return JSONResponse({"task_id": task_id, "status": "unconfirmed",
                             "error": f"Task admission settlement is unconfirmed: {exc}"}, status_code=503)
    _broadcast_task_named(task_id, str(task.get("suggested_name") or ""))
    return JSONResponse({
        "ok": True,
        "task_id": task_id,
        "status": STATUS_SCHEDULED,
        **public_attachments(task),
    })


def _task_identity_occupied(drive_root: pathlib.Path, task_id: str) -> bool:
    """Whether a stored task-result row already owns *task_id*.

    ABI-2: identity collision is an AUTHORITY question, so the probe is the
    strict reader. The fail-soft default would QUARANTINE an inadmissible
    stored row as a side effect of this check and then report "no result",
    letting the endpoint reuse that row's task id; strict raises WITHOUT
    moving anything, and any stored row — admissible or not — keeps its
    identity occupied. A store that cannot answer is the same unknown.
    """
    try:
        return load_task_result(drive_root, task_id, strict=True) is not None
    except (ValueError, StoreError):
        return True


def _broadcast_task_named(task_id: str, suggested_name: str) -> None:
    """Publish an admitted run's name so its card is never born nameless.

    The live card takes its title from ``suggested_name``; without this frame a
    project-homed run would paint as its status phrase until the first history
    replay. WS only — never a chat.jsonl row — and the client buffers a name that
    arrives before the card exists, so ordering does not matter. Fail-soft: a
    missing bridge (CLI/test process) simply means no live viewer.
    """
    if not suggested_name:
        return
    try:
        from supervisor.message_bus import try_get_bridge

        bridge = try_get_bridge()
        if bridge is not None:
            bridge.broadcast(
                {"type": "task_named", "task_id": task_id, "suggested_name": suggested_name}
            )
    except Exception:
        log.debug("task_named broadcast failed for %s", task_id, exc_info=True)


async def api_tasks_create(request: Request) -> JSONResponse:
    """POST /api/tasks — enqueue a managed headless task."""

    body = await request_json_or(request, {})
    return await run_sync_to_completion(_create_task_from_body, request, body)


def _api_executor_metadata(body: dict, raw_metadata: dict, workspace_root: Optional[pathlib.Path],
                           repo_dir: pathlib.Path, drive_root: pathlib.Path) -> dict:
    """Validate executor scope before reservation or preparation effects."""
    if "executor_ref" in raw_metadata or "workspace_executor" in raw_metadata:
        raise ValueError("metadata.executor_ref/workspace_executor is reserved; pass executor_ref as a top-level task field")
    if "executor_ref" not in body:
        return {}
    raw = body["executor_ref"]
    if not isinstance(raw, dict) or not raw:
        raise ValueError("executor_ref must be a JSON object")
    if workspace_root is None:
        raise ValueError("executor_ref requires an external workspace_root")
    executor = normalize_executor_ref(raw)
    if executor is None:
        return {}
    for mapping in executor.mappings:
        for protected_root, label in ((repo_dir, "Ouroboros system repo"), (drive_root, "Ouroboros data drive")):
            if paths_overlap_casefold(mapping.host_path, protected_root):
                raise ValueError(f"executor_ref mapping must not overlap the {label}")
    if not any(path_is_relative_to(workspace_root, mapping.host_path) for mapping in executor.mappings):
        raise ValueError("executor_ref mappings must cover workspace_root")
    return {"executor_ref": {
        "type": executor.kind, "id": executor.executor_id, "network": executor.network,
        "workspace_host_path": str(executor.mappings[0].host_path),
        "workspace_backend_path": executor.mappings[0].backend_path,
        "container_name": executor.container_name,
        "path_mappings": [{"host_path": str(mapping.host_path), "backend_path": mapping.backend_path}
                          for mapping in executor.mappings],
    }}


def _create_task_from_body(request: Request, body: Any, *, host_facts: Optional[dict] = None) -> JSONResponse:
    """Settle the existing reservation, staging and durable admission as one unit. ``host_facts`` (the letter
    door's: its room ``chat_id`` and reserved ``metadata``) are facts no request body can carry."""
    if not isinstance(body, dict):
        return json_error("request body must be a JSON object", 400)
    if schema_errors := validate_ingress(body, TaskCreateRequest):  # executable gateway ABI (ABI-3, Q7=A): derived-schema ingress gate
        return json_error(f"invalid request body: {schema_errors[0]}", 400, schema_errors=schema_errors[:8])
    description = str(body.get("description") or "").strip()
    if not description:
        return json_error("description is required", 400)

    drive_root = request_drive_root(request)
    ready_error = _supervisor_ready_error(request) or migrating_error(drive_root)  # P1: 503 while the store imports
    if ready_error:
        return ready_error
    repo_dir = request_repo_dir(request)
    try:
        task_id = validate_task_id(body.get("task_id") or new_task_id())
        created_at = utc_now_iso() if not body.get("task_id") else ""
    except ValueError as exc:
        return json_error(str(exc), 400)
    if _task_identity_occupied(drive_root, task_id):
        return json_error(f"task_id already exists: {task_id}", 409)
    if (drive_root / HEADLESS_TASKS_DIR / task_id).exists() or (drive_root / ARTIFACTS_DIR / task_id).exists():
        return json_error(f"task_id already has headless state: {task_id}", 409)
    from ouroboros.work_domain import WorkDomainUnsettled

    try:
        workspace_root = _resolve_workspace_root(
            body.get("workspace_root"),
            system_repo_dir=repo_dir,
            drive_root=drive_root,
        )
    except ValueError as exc:
        return json_error(str(exc), 400)
    except WorkDomainUnsettled as exc:  # nothing is reserved yet: the folder's Git check may still run in the work
        return json_error(f"workspace_root could not be checked: {exc}", 503)
    workspace_mode = str(body.get("workspace_mode") or ("external" if workspace_root else "")).strip()
    memory_mode = str(body.get("memory_mode") or ("forked" if workspace_root else "shared")).strip().lower()
    if memory_mode not in {"forked", "empty", "shared"}:
        return json_error("memory_mode must be one of forked, empty, shared", 400)
    if workspace_root and memory_mode == "shared":
        return json_error("memory_mode=shared is not allowed for external workspaces; use forked or empty", 400)
    from ouroboros.project_facts import explicit_project_id_ok
    from ouroboros.projects_registry import project_scope_admission

    raw_project_id = str(body.get("project_id") or "")
    # Reject unsanitized ids: normalization would alias different memory stores.
    if raw_project_id and not explicit_project_id_ok(raw_project_id):
        return json_error("project_id must be filesystem-safe (alphanumeric/_/-/., no spaces or slashes)", 400)
    try:
        project_basis = project_scope_admission(
            drive_root, project_id=raw_project_id, workspace_root=str(workspace_root or ""))
    except (OSError, ValueError, RuntimeError) as exc:
        return json_error(f"Project state could not be checked: {exc}", 409,
                          reason_code="project_routing_fence_lookup_failed")
    _task_project_id = project_basis["project_id"]
    # Keep requested memory_mode; project-scoped shared memory runs on a forked
    # child data root, so post-task writes stay isolated even without a workspace.
    effective_drive_mode = "forked" if (_task_project_id and memory_mode == "shared") else memory_mode
    task_type = str(body.get("type") or "task")
    if task_type in {"evolution", "review", "deep_self_review"}:
        return json_error(
            f"task type {task_type!r} is internal-only and cannot be created via the task API "
            "(use /evolve or /review); evolution additionally requires advanced/pro/cyber_pro runtime mode",
            400,
        )
    if workspace_root and task_type != "task":
        return json_error("external workspace tasks must use type='task'", 400)
    try:
        chat_id = host_facts["chat_id"] if host_facts else ingress_chat_id(
            body.get("chat_id"), drive_root, _task_project_id, source=body.get("source"), project_basis=project_basis)
        depth = parse_task_depth(body.get("depth"), default=0)
    except ProjectThreadConflict as exc:
        return json_error(str(exc), 400)
    except (TypeError, ValueError) as exc:
        return json_error(
            "depth must be a non-negative integer"
            if str(getattr(exc, "code", "")) == "negative_task_depth"
            else "chat_id and depth must be integers",
            400,
        )

    raw_metadata = dict(body.get("metadata") or {}) if isinstance(body.get("metadata"), dict) else {}
    if "input_sources" in raw_metadata:
        return json_error(
            "metadata.input_sources is reserved; source selection is only supported by schedule_subagent",
            400, reason_code="input_source_selection_unsupported")
    if _external_subagent_label(body, raw_metadata):
        return json_error("delegation_role=subagent is only allowed through the internal schedule_subagent tool", 400)
    if str(body.get("parent_task_id") or "").strip() or str(body.get("root_task_id") or "").strip():
        return json_error("parent_task_id and root_task_id are internal lineage fields; external tasks must start as roots", 400)
    for _top_level_only in ("project_id", "title", "reasoning_effort", "execution_timeout_sec"):
        # Top-level fields; silently dropping one from metadata would let a caller
        # believe isolation, a name or a starting effort was accepted when it was not.
        if _top_level_only in raw_metadata:
            return json_error(f"{_top_level_only} must be a top-level field, not metadata", 400)
    try:  # an explicit starting effort; absent = the task type's configured effort
        effort = {"reasoning_effort": requested_effort(body["reasoning_effort"])} if "reasoning_effort" in body else {}
    except ValueError as exc:
        return json_error(str(exc), 400)
    metadata = {str(k): v for k, v in raw_metadata.items() if str(k) not in _RESERVED_METADATA_KEYS}
    metadata.update((host_facts or {}).get("metadata") or {})
    allowed_resources, resource_policy, disabled_tools, acceptance_claims, policy_error = (
        _fold_contract_policies(body, raw_metadata, metadata)
    )
    if policy_error:
        return json_error(policy_error, 400)
    try:
        metadata.update(_api_executor_metadata(body, raw_metadata, workspace_root, repo_dir, drive_root))
    except ValueError as exc:
        return json_error(str(exc), 400)
    try:
        time_limits = task_time_limits(body, raw_metadata)
    except ValueError as exc:
        return json_error(str(exc), 400)
    deadline_at = time_limits.pop("deadline_at")
    if deadline_at:
        metadata["deadline_at"] = deadline_at
    admission_token = uuid.uuid4().hex
    from supervisor.queue import reserve_task_admission

    reservation = reserve_task_admission(
        task_id,
        admission_token,
        require_worker_pool=True,
        drive_root=drive_root,
    )
    if reservation.get("status") != "reserved":
        reason = str(reservation.get("reason") or "admission_reservation_failed")
        status_code = 503 if reason.startswith("worker_pool_") else 409
        return json_error(
            f"task admission refused: {reason}",
            status_code,
            task_id=task_id,
            reason_code=reason,
            worker_pool_disabled_reason=str(
                reservation.get("worker_pool_disabled_reason") or ""
            ),
        )
    try:
        child_drive = prepare_task_drive(
            drive_root, task_id, effective_drive_mode, project_id=_task_project_id
        )
    except Exception as exc:
        _cleanup_api_admission_attempt(drive_root, task_id, admission_token)
        return json_exception(exc, 503)
    # v6.52.0 (P1): stage attachments into the SAME drive the task will read from at
    # runtime — the child drive when forked/empty, else the shared drive (matches the
    # task['drive_root'] set at the end of this handler). The returned manifest renders
    # READY read_file(root='artifact_store', ...) lines and feeds native image blocks.
    effective_drive = child_drive or drive_root
    try:
        attachment_manifest, attachment_error = stage_initial_task_attachments(
            effective_drive, task_id, _normalize_attachments(body.get("attachments")),
            # Partial staging is the DEFAULT (В25c); explicit false = atomic admission.
            allow_partial=body.get("allow_partial_attachments") is not False,
            room=(drive_root, (project_basis["project"] or {}).get("chat_id") or 1),
        )
    except Exception as exc:
        _cleanup_api_admission_attempt(drive_root, task_id, admission_token, child_drive)
        return json_exception(exc, 503)
    if attachment_error is not None:
        _cleanup_api_admission_attempt(drive_root, task_id, admission_token, child_drive)
        return attachment_error
    from ouroboros.artifacts import attachment_manifest_projection
    metadata.setdefault("session_id", str(body.get("session_id") or uuid.uuid4().hex))
    metadata.setdefault("actor_id", str(body.get("actor_id") or "cli")); metadata["work_kind"] = "owner"
    metadata.pop("subagents_mode", None)  # The queue stamps admission; an API caller supplies no prior host fact.
    metadata.setdefault("source", str(body.get("source") or "api_task"))
    # Owner Surface Fact: assembled at its PRODUCER. An external admission
    # carries no browser observables, and a caller-built descriptor must not
    # smuggle past the closed-key web normalizer (a fake received_at would
    # impersonate a host stamp) — the caller-declared channel IS the fact.
    metadata["client_surface"] = {"channel": str(metadata.get("source") or "api_task")}
    metadata["objective_author"] = {"kind": "task_api"}  # this door attests the request, never the caller's identity
    metadata.setdefault("delegation_role", "root")
    metadata.setdefault("task_id", task_id)
    metadata.setdefault("parent_task_id", "")
    metadata.setdefault("root_task_id", task_id)
    metadata["resource_intent"] = ({"kind": "explicit_resource", "root": str(workspace_root)} if workspace_root  # #1315
                                   else {"kind": "explicit_none", "project_id": _task_project_id} if _task_project_id else {"kind": "system_repo"})
    artifacts: List[Dict[str, Any]] = []
    workspace_preflight_summary: Dict[str, Any] = {}
    if workspace_root:
        metadata["workspace_root"] = str(workspace_root)
        report: Dict[str, Any] = {"workspace_root": str(workspace_root)}
        try:
            collect_workspace_preflight(workspace_root, report)
            artifacts.append(write_workspace_preflight_artifact(drive_root, task_id, report))
        except Exception as exc:  # what was measured stays, the starting commit above all: the work's patch needs it
            report["error"] = f"{type(exc).__name__}: {exc}"
        workspace_preflight_summary = metadata["workspace_preflight"] = summarize_workspace_preflight(report)

    try:
        attachment_authority = attachment_manifest_projection(effective_drive, task_id, attachment_manifest)
        task_text = _compose_task_text(
            description,
            workspace_root=workspace_root,
            workspace_mode=workspace_mode,
            memory_mode=memory_mode,
            workspace_preflight=workspace_preflight_summary,
            attachments=attachment_authority,
        )
    except Exception as exc:
        _cleanup_api_admission_attempt(
            drive_root, task_id, admission_token, child_drive
        )
        return json_exception(exc, 503)
    _title, _suggested_name = admission_names(body, description)
    task = {
        "id": task_id,
        **({"created_at": created_at} if created_at else {}),
        "type": task_type,
        "chat_id": chat_id,
        "title": _title, "suggested_name": _suggested_name,
        "text": task_text,
        "description": description,
        "context": str(body.get("context") or ""),
        "expected_output": str(body.get("expected_output") or ""),
        "constraints": str(body.get("constraints") or ""),
        "context_requires_self_body_docs": normalize_bool(body.get("context_requires_self_body_docs")),
        **effort,
        "allowed_resources": allowed_resources,
        "resource_policy": resource_policy,
        "disabled_tools": disabled_tools,
        "acceptance_claims": acceptance_claims,
        "deadline_at": deadline_at, **time_limits,  # execution_timeout_sec: top-level, never metadata
        "depth": depth,
        "parent_task_id": None,
        "root_task_id": task_id,
        "session_id": metadata["session_id"],
        "actor_id": metadata["actor_id"],
        "delegation_role": metadata["delegation_role"],
        "workspace_root": str(workspace_root) if workspace_root else "",
        "workspace_mode": workspace_mode,
        "memory_mode": memory_mode,
        "project_id": _task_project_id,
        **({"_project_admission": project_basis} if _task_project_id else {}),
        "metadata": metadata,
        # v6.52.0 (P1): the STAGED manifest (root/relpath/mime/is_image), not raw
        # host paths — relpaths resolve against task['drive_root'] at read time.
        "attachments": attachment_authority["attachment_manifest"],
        **attachment_authority,
        "attachment_images": [m for m in attachment_manifest
                              if str(m.get("status") or "staged") == "staged" and m.get("is_image")],
        # v6.52.0 (P1): record the effective drive (child when forked/empty, else the shared
        # drive) so build_user_content can resolve staged attachment IMAGES for EVERY task
        # shape — not just child-drive tasks. The child-drive block below re-affirms it.
        "drive_root": str(effective_drive),
        "_require_unique_task_id": True,
        "_require_worker_pool": True,
        "_admission_token": admission_token,
    }
    try:
        task = attach_task_contract(task)
    except Exception as exc:
        _cleanup_api_admission_attempt(drive_root, task_id, admission_token, child_drive)
        return json_exception(exc, 503)
    if child_drive is not None:
        task["child_drive_root"] = str(child_drive)
        task["budget_drive_root"] = str(drive_root)
        metadata["child_drive_root"] = str(child_drive)
        metadata["budget_drive_root"] = str(drive_root)
    return _complete_api_task_admission(
        task,
        drive_root=drive_root,
        task_id=task_id,
        admission_token=admission_token,
        project_id=_task_project_id,
        description=description,
        allowed_resources=allowed_resources,
        deadline_at=deadline_at,
        workspace_root=workspace_root,
        workspace_mode=workspace_mode,
        memory_mode=memory_mode,
        child_drive=child_drive,
        artifacts=artifacts,
        metadata=metadata,
    )


_TASKS_LIST_DEFAULT_LIMIT = 50
_TASKS_LIST_MAX_LIMIT = 500


def _compact_list_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Present one effective task result as a public list row."""
    from ouroboros.gateway.task_list_projection import compact_list_row

    return short_gist(compact_list_row(row, project_public=True))


def _tasks_list_payload(
    drive_root: pathlib.Path,
    wanted: set,
    limit: Optional[int],
    queue_only: bool,
) -> Dict[str, Any]:
    """Assemble the /api/tasks response off the event loop.

    Filtered requests overlay every uncertain row plus the newest matching
    stable rows by raw ts, then take the effective top N. Only the returned page
    pays the public deep clone. Unfiltered requests retain their raw-ts slice
    followed by effective sorting within it: a child can still move an older
    task outside that slice until copy-back rewrites its raw ts.
    """
    if queue_only:
        return {"tasks": [], "queue": _queue_snapshot(drive_root)}
    # One shared events-tail parse for every stale-running orphan check in this
    # request (lazy: zero reads when no running row consults it).
    events_index = _EventsTailIndex(drive_root)
    # List view is a status/cost projection: never materialize artifacts (no child
    # rebase copies, no artifact-dir scans, no disposition/sha claims) on a GET list.
    if wanted:
        from ouroboros.task_store import filtered_list_candidates
        rows: List[Dict[str, Any]] = []
        for stored in filtered_list_candidates(drive_root, wanted, limit):
            effective = (effective_task_result(
                drive_root, row, materialize_artifacts=False, _events_index=events_index,
            ) for row in stored)
            rows.extend(row for row in effective if str(row.get("status") or "").lower() in wanted)
            rows.sort(key=lambda item: str(item.get("ts") or ""), reverse=True)
            if limit is not None:
                del rows[limit:]
        return {"tasks": [_compact_list_row(row) for row in rows],
                "queue": _queue_snapshot(drive_root)}
    from ouroboros.task_store import documents_by_ids, newest_ids
    # The unfiltered list keeps the raw-``ts`` slice: the newest ``limit`` stored rows, read whole.
    ids = newest_ids(drive_root, limit)
    stored = documents_by_ids(drive_root, ids)
    rows = [_compact_list_row(effective_task_result(
        drive_root, stored[task_id], materialize_artifacts=False, _events_index=events_index,
    )) for task_id in ids if task_id in stored]
    # Re-sort the slice by effective ts: the child-drive merge may have replaced
    # ts, and the response order is the displayed order.
    rows.sort(key=lambda item: str(item.get("ts") or ""), reverse=True)
    return {"tasks": rows, "queue": _queue_snapshot(drive_root)}


async def api_tasks_list(request: Request) -> JSONResponse:
    """GET /api/tasks — compact list projection plus the queue snapshot.

    ``limit`` defaults to 50 and explicit positive values cap at 500 (both
    unchanged); ``limit=0`` returns ALL rows (new, v6.9x P2 — previously it
    coerced to 1). ``queue_only=1`` skips the task-results scan entirely and
    answers ``{tasks: [], queue}`` — the Activity dashboard consumes only the
    queue."""
    statuses = [
        item.strip()
        for item in str(request.query_params.get("status") or "").split(",")
        if item.strip()
    ]
    raw_limit = coerce_int(request.query_params.get("limit"), _TASKS_LIST_DEFAULT_LIMIT)
    limit = None if raw_limit == 0 else max(1, min(raw_limit, _TASKS_LIST_MAX_LIMIT))
    queue_only = str(request.query_params.get("queue_only") or "").strip().lower() in {"1", "true", "yes"}
    drive_root = request_drive_root(request)
    wanted = {status.lower() for status in statuses}
    try:
        payload = await asyncio.to_thread(_tasks_list_payload, drive_root, wanted, limit, queue_only)
    except StoreMigrating:
        return json_error("the task store is importing; retry shortly", 503, reason_code="migrating")
    except StoreError:
        return json_error("task results are unavailable", 503)
    return UTF8JSONResponse(payload)


def _plan_objections_view(drive_root: pathlib.Path, task_id: str, result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The host's objection fold for the task detail: which objections stand (an imported
    earlier-schema finding included, with ``holds`` / ``not_adjudicated``) and every withdrawal,
    from ``plan_record.read_view`` over the record and the one legacy loader. The panel renders
    this and re-derives nothing (one owner of the standing rule). ``None`` when the task never
    planned; an unreadable record or earlier state is named, never shown as "no objection"."""
    from ouroboros import plan_record

    try:
        record = plan_record.validate_record(result.get(plan_record.PLAN_RECORD_KEY))
    except plan_record.PlanRecordInvalid as exc:
        return {"unreadable": f"{type(exc).__name__}: {exc}"}
    legacy, legacy_error = plan_record.legacy_facts(drive_root, task_id)
    if not plan_record.engaged(record) and not legacy.get("engaged"):
        return None
    view = plan_record.read_view(record, legacy)
    out: Dict[str, Any] = {"open_objections": view["open_objections"], "withdrawn": view["withdrawn"],
                           "legacy_engaged": bool(legacy.get("engaged"))}
    if legacy_error:
        out["legacy_unreadable"] = legacy_error
    return out


async def api_task_get(request: Request) -> JSONResponse:
    return await run_sync_to_completion(_task_get_response, request)


def _task_get_response(request: Request) -> JSONResponse:
    """Project the complete detail and ledger view off the HTTP loop (a pure read)."""
    try:
        task_id = validate_task_id(request.path_params.get("task_id"))
    except ValueError as exc:
        return json_error(str(exc), 400)
    drive_root = request_drive_root(request)
    if (wait := getattr(request, "query_params", {}).get("review_wait")) is not None:
        from ouroboros.gateway.task_model_wait import review_wait_view

        try:
            wait_id = validate_task_id(wait)
        except ValueError as exc:
            return json_error(str(exc), 400)
        return UTF8JSONResponse({"review_wait": review_wait_view(drive_root, task_id, wait_id)},
                                headers={"Cache-Control": "no-store"})
    if (quiz_id := getattr(request, "query_params", {}).get("quiz_id")) is not None:
        return question_response(drive_root, task_id, quiz_id)
    try:
        data = load_effective_task_result(drive_root, task_id)
        if not data:
            from ouroboros.task_store import exists
            if not exists(drive_root, task_id):
                return json_error("task not found", 404)
    except StoreMigrating:
        return json_error("the task store is importing; retry shortly", 503, reason_code="migrating")
    except StoreError:
        data = None  # the store cannot answer for this id: unavailable, not absent
    if not data:
        return json_error("task result is unavailable", 503)
    from ouroboros.dialogue_provenance import presence_task_binding
    from ouroboros.gateway.model_routing import result_view
    from ouroboros.gateway.task_list_projection import project_task_pause
    from ouroboros.project_completion_facts import detail_ending_facts, recorded_attempt

    payload = short_gist(project_task_pause(public_task_result(data)))
    payload.update(detail_ending_facts(drive_root, task_id, data, payload))  # held: finalizing; else the current delivery
    payload.pop("model_routing_result", None)  # the generic open result cannot publish this owner's routing details
    if not (data.get("_presence_turn") or presence_task_binding(data)) and (routed := result_view(data)):
        payload["model_routing_result"] = routed
    if "review_projection" in payload:  # a record the ledger settled after the task saved its card reads current
        from ouroboros.review_projection import current_ledger_panels
        payload["review_projection"] = current_ledger_panels(payload["review_projection"], drive_root, task_id)
    from ouroboros.gateway.main_decisions import effective_question_rooms
    payload["question_rooms"] = effective_question_rooms(drive_root, task_id, data, payload.get("owner_quiz"))
    from ouroboros.owner_continue import continuation_offer  # Batch4: a Continue, or its accepted successor
    payload["continuation_offer"] = continuation_offer(data, task_id)
    from ouroboros.subagent_messages import copied_final_delivery_id, place_origin, requested_executor_route
    from ouroboros.task_results import resolve_task_lineage

    # A child's missed terminal frame names its frozen selection, as history does, and the own final its result repeats, not
    # cached display copies. The role reads top-level first, then legacy ``metadata``; a root has neither, whatever it carries.
    payload.pop("requested_executor_route", None)
    payload.pop("copied_final_delivery_id", None)
    lineage = resolve_task_lineage(task_id, metadata=data.get("metadata"), delegation_role=data.get("delegation_role"))
    if lineage["delegation_role"] == "subagent":  # no root has this role (``resolve_task_lineage``)
        if selected := requested_executor_route(data):
            payload["requested_executor_route"] = selected
        if copied := copied_final_delivery_id(task_id, attempt := recorded_attempt(data), data):
            payload.update(task_attempt=attempt, copied_final_delivery_id=copied)
    if origin := place_origin(data["metadata"] if isinstance(data.get("metadata"), dict) else {}):
        payload["place_origin"] = origin
    objections = _plan_objections_view(drive_root, task_id, data)  # the host's fold; the browser never re-derives it
    if objections is not None:
        payload["plan_objections"] = objections
    if isinstance(payload.get("artifacts"), list):  # what ``?archive=<dir>`` would stream now, per top-level dir
        payload["artifact_archives"] = directory_archives(task_artifact_stores(drive_root, task_id),
                                                          payload["artifacts"], anchor=drive_root)
    from ouroboros.owner_stop_receipt import wrap_up_document_view  # named only: written on ``?wrap_up=``
    if document := wrap_up_document_view(data):
        payload["wrap_up_document"] = document
    breakdown_view = _task_cost_breakdown_view(drive_root, data)
    if breakdown_view is not None:
        payload["cost_breakdown"] = breakdown_view
    return UTF8JSONResponse(payload)


def api_task_artifact(request: Request):
    """Serve one task file read-only from its canonical or OWN child store (``task_archive``): a bare
    name selects only a top-level file (several nested matches: 409 ``artifact_name_ambiguous`` naming
    their ``relpaths``), ``?relpath=a/b/{name}`` is exact, ``?archive=<dir>`` with ``{name}`` =
    ``<basename>.zip`` streams a recorded directory, ``?wrap_up=<Stop request>`` writes the detail's
    ``wrap_up_document`` on read, ``?letter=<letter id>`` a letter's whole words (``serve_letter_words``); a file's
    bytes leave only through ``serve_task_file``."""
    try:
        task_id = validate_task_id(request.path_params.get("task_id"))
    except ValueError as exc:
        return json_error(str(exc), 400)
    name = str(request.path_params.get("name") or "")
    if plain_segments(name) != [name]:
        return json_error("artifact name must be a simple filename", 400)
    source, relpath = request.query_params.get("source"), request.query_params.get("relpath")
    if source and not plain_segments(source):
        return json_error("task source is unavailable or does not match its recorded identity", 404)
    if relpath is not None and (source or plain_segments(relpath)[-1:] != [name]):
        return json_error("relpath must be store-relative plain segments ending in the name, without source",
                          400, reason_code="artifact_relpath_invalid", task_id=task_id, artifact=name)
    drive_root = request_drive_root(request)
    # One selector per request: ``archive``, ``wrap_up`` and ``letter`` refuse each other and relpath/source.
    archive, stop, letter = (request.query_params.get(key) for key in ("archive", "wrap_up", "letter"))
    if letter is not None:
        return serve_letter_words(drive_root, task_id, name, letter, other_selectors=any(
            selector is not None for selector in (source, relpath, archive, stop)))
    if archive is not None:
        return serve_directory_archive(drive_root, task_id, name, archive, other_selectors=(
            source is not None or relpath is not None or stop is not None))
    if stop is not None:
        return serve_wrap_up_document(drive_root, task_id, name, stop,
                                      other_selectors=source is not None or relpath is not None)
    stores, spellings = task_artifact_stores(drive_root, task_id), root_spellings(drive_root)
    path = None if relpath is not None else artifact_store.resolve_chat_media_path(drive_root, task_id, name)
    if path is not None:  # content-addressed chat media: the canonical store, bytes that hash to the name
        media = task_artifact_location(stores[:1], path, spellings)
        return (serve_task_file(drive_root, stores[0], media[2], name, chat_media_identity(name), task_id=task_id)
                if media else json_error("artifact not found", 404, task_id=task_id, artifact=name))
    registered = artifact_store.registered_task_artifact(drive_root, task_id, name) if relpath in (None, name) else None
    # The immutable fast path can serve a running task. The byte reader checks its addressed
    # release state once after the confined open, even when this registration predates a move.
    fast = bool(not source and registered and registered.get("immutable")
                and (at := task_artifact_location(stores, registered.get("path"), spellings)) and at[2] == name
                and pathlib.Path(str(registered.get("path"))).exists())
    try:
        result = {} if fast else (load_effective_task_result(drive_root, task_id) or {})
    except (StoreError, OSError, ValueError) as exc:
        return json_error("task record unavailable", 503, reason_code="artifact_unavailable", cause=type(exc).__name__)
    if not result and not registered:
        return json_error("task not found", 404)
    if source:
        return serve_task_source(drive_root, stores, result, task_id, name, source)
    rows = [] if fast else [row for row in result.get("artifacts") or [] if isinstance(row, dict) and (
        relpath is not None or str(row.get("name") or pathlib.Path(str(row.get("path") or "")).name) == name)]
    located = [(at, order, row) for order, row in enumerate(rows + ([registered] if registered else []))
               if (at := task_artifact_location(stores, row.get("path"), spellings))]
    matches = [item for item in located if item[0][2] == (relpath or name)]
    nested = sorted({item[0][2] for item in located if "/" in item[0][2]})
    if relpath is None and not matches and len(nested) > 1:
        return json_error("artifact name matches several nested files; select one with ?relpath=", 409,
                          reason_code="artifact_name_ambiguous", task_id=task_id, artifact=name, relpaths=nested)
    if not matches:
        if refusal := download_refusal(drive_root, task_id, relpath or name):
            return refusal
        if relpath is None and any(at[2].rsplit("/", 1)[-1] != name for at, _order, _row in located):
            return json_error("artifact metadata path does not match requested name", 500)
        if (rows or registered) and not located and relpath is None:
            return json_error("artifact path is outside task artifact directory", 500)
        return json_error("artifact not found", 404, task_id=task_id, artifact=name)
    (index, _path, relative), _order, artifact = min(matches, key=lambda item: (item[0][0], item[1]))
    return serve_task_file(drive_root, stores[index], relative, name, recorded_identity(artifact), task_id=task_id,
                           mutable=not artifact.get("immutable"), head_only=request.method == "HEAD")


def _record_cascade_incident(task_id: str, kind: str, detail: str = "") -> None:
    """Durably record a cascade outcome the owner must be able to see.

    The client already holds ``ok:true`` and the card only resolves on a real
    ``task_done``, so a cascade that RAISED or that cancelled NOTHING is a silent
    lie unless it is recorded. Both land on the supervisor's own drive root (the
    same log every other cancel artifact uses) and are pushed to the live owner
    surfaces when a bridge exists.
    """
    # ONE event object for the durable row and the live frame: a second
    # timestamp would defeat the Logs panel's backfill/live dedupe key.
    incident = {"type": kind, "task_id": task_id}
    if detail:
        incident["error"] = sanitize_tool_result_for_log(detail)
    try:
        from ouroboros.utils import utc_now_iso

        incident = {"ts": utc_now_iso(), **incident}
        from supervisor import queue as supervisor_queue
        from supervisor.log_addressing import address_handler_push

        incident = address_handler_push(pathlib.Path(supervisor_queue.DRIVE_ROOT), incident)
    except Exception:
        log.debug("Failed to address cascade cancel incident for %s", task_id, exc_info=True)
    try:
        from supervisor import queue as supervisor_queue
        from ouroboros.utils import append_jsonl

        append_jsonl(
            pathlib.Path(supervisor_queue.DRIVE_ROOT) / "logs" / "supervisor.jsonl",
            incident,
        )
    except Exception:
        log.debug("Failed to persist cascade cancel incident for %s", task_id, exc_info=True)
    try:
        from supervisor.message_bus import try_get_bridge

        bridge = try_get_bridge()
        if bridge is not None:
            bridge.push_log(incident)
    except Exception:
        log.debug("Failed to surface cascade cancel incident for %s", task_id, exc_info=True)


def _run_cascade_cancel(task_id: str) -> bool:
    """Subtree cancel for the Host Service ``/chat/cancel`` path, AWAITED by its caller.

    Returns True when the subtree is settled — cancelled, or already terminal
    (the benign completion-wins race) — and False when the teardown failed or
    refused while the tree is STILL live, which the caller reports rather than
    answering ok:true for a cancellation that did not happen. Failures stay
    durable and owner-visible as incidents either way.
    """
    try:
        from supervisor.cancel_publication import CascadeObservation
        from supervisor.queue import CANCEL_CANCELLED, drive_cancel_intent_scope

        observed = CascadeObservation()
        if drive_cancel_intent_scope(task_id, observation=observed) != CANCEL_CANCELLED:
            # A cascade that cancelled nothing is only an incident when the subtree
            # is STILL live: the ordinary completion-wins race (the task reached
            # terminal between the pre-check and this call) is the benign case the
            # UI already handles, and reporting it would train the owner to ignore
            # the real "refused to cancel" signal.
            from supervisor.queue import task_subtree_is_live

            if task_subtree_is_live(task_id):
                if observed.episode is None:
                    _record_cascade_incident(task_id, "task_cancel_cascade_noop")
                return False
        return True
    except Exception as exc:
        log.warning("Cascade cancel failed for %s", task_id, exc_info=True)
        _record_cascade_incident(task_id, "task_cancel_cascade_error", repr(exc))
        return False


def _record_stop(task_id: str, *, cascade: bool, stop_action_id: str, source: str = "",
                 request_origin: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Record a hard Stop's durable intent before anything is torn down. ``source`` and ``request_origin`` name an
    ingress that is not the app's Stop (a linked Ouroboros cancelling its letter); absent, it is the app's.

    No liveness probe precedes it: a live, queued, or persisted but never
    admitted target gets its intent first, so an admission racing the click is
    never torn down without its watchdog-replayable fence. A settled target
    mints nothing (completion wins) unless live ownership remains — stored
    completion can precede the worker's exit, and a settled root can still
    coordinate live descendants — so ownership is asked only once the request
    found the target settled, and the intent is then requested with
    ``allow_settled_target``. A cascade needs a recorded tree: over an id with
    no durable row it is minted only while something of it is live, because
    the cascade postcondition would settle that phantom tree as cancelled.
    Returns the intent, or None when there is nothing to stop.
    """
    from supervisor.queue import DRIVE_ROOT, task_has_live_ownership, task_subtree_is_live
    from supervisor.task_lifecycle import early_split_stop

    from ouroboros.cancel_intents import SCOPE_CASCADE, STOP_POLICY_IMMEDIATE, request_cancel

    def still_owned() -> bool:
        return task_has_live_ownership(task_id) or (cascade and task_subtree_is_live(task_id))

    if cascade:
        from supervisor.cancel_publication import live_presence_row

        row = load_task_result(DRIVE_ROOT, task_id, strict=True)
        # A Presence row is its runner's: only a turn the shared owner still holds takes the Stop (#2012), or one
        # whose saved work the queue keeps (a moved turn's restart return, #2566); unconfirmed custody is retried.
        if live_presence_row(row) and not task_has_live_ownership(task_id):
            from ouroboros.presence_recovery import CUSTODY_QUEUED, CUSTODY_UNKNOWN, queue_custody

            custody = queue_custody(DRIVE_ROOT, task_id, row)
            if custody == CUSTODY_UNKNOWN:
                raise OSError("Presence queue custody is unreadable; Stop intent not recorded")
            if custody != CUSTODY_QUEUED:
                return None
        elif not row and not still_owned():
            return None
    source = source or ("http_cascade" if cascade else "http_single")
    record = functools.partial(
        request_cancel, DRIVE_ROOT, task_id, source=source, stop_action_id=stop_action_id,
        observation=observe_cancellation_target(
            DRIVE_ROOT, task_id, request_origin=request_origin or {"kind": "http_client", "source": source}),
        # §13.1: an omitted/empty-body or explicit-immediate request IS the
        # immediate policy — it monotonically HARDENS a pending graceful
        # intent (Stop-now during the wait) and mints a legacy row otherwise.
        requested_stop_policy=STOP_POLICY_IMMEDIATE,
        **({"scope": SCOPE_CASCADE} if cascade else {"split_wait": functools.partial(early_split_stop, DRIVE_ROOT)}),
    )
    intent = record(allow_settled_target=False)
    if intent.get("already_settled") and still_owned():
        intent = record(allow_settled_target=True)
    return None if intent.get("already_settled") else intent


def _drive_stop(task_id: str, intent: Dict[str, Any], *, cascade: bool) -> JSONResponse:
    """Drive a recorded hard Stop through its canonical owner, then answer.

    ``drive_cancel_intent_scope`` re-reads the durable scope right before the
    teardown, so an intent already widened to a cascade runs as one whatever
    this request's body said; kills and joins run off the event loop and
    outside the queue lock, and a large tree makes the caller wait for the
    kills it asked for. Cancelled answers 200 with the legacy envelope;
    nothing to cancel — completion won, or an unknown id settled ``not_found``
    without a task row — is the legacy 404. Any other outcome is judged by the
    durable intent alone: still open (busy store, unknown ownership, a refused
    or failed teardown, an unmet cascade postcondition) answers 202
    ``cancel_state: "pending"``, which the cancel-intent watchdog settles and
    task detail shows meanwhile; closed by a concurrent settle, 404. A cascade
    that raised or has no explanation from this pass is also an owner-visible incident.
    """
    from supervisor.queue import (CANCEL_ALREADY_SETTLED, CANCEL_CANCELLED, CANCEL_NOT_FOUND, DRIVE_ROOT,
                                  drive_cancel_intent_scope, publish_queue_snapshot)
    from supervisor.cancel_publication import CascadeObservation

    from ouroboros.cancel_intents import SCOPE_CASCADE, active_intent, stop_policy

    target = str(intent.get("task_id") or task_id)
    cascade = cascade or str(intent.get("scope") or "") == SCOPE_CASCADE
    echo = {"cascade": True} if cascade else {}
    observed = CascadeObservation()
    try:
        first = {"first_split": intent} if intent.get("split_wait_pool") is not None else {}
        outcome = drive_cancel_intent_scope(target, observation=observed, **first)
    except Exception as exc:
        log.warning("Stop teardown for %s raised; its intent stays open", target, exc_info=True)
        if cascade:
            _record_cascade_incident(target, "task_cancel_cascade_error", repr(exc))
        outcome = ""
    publish_queue_snapshot(reason="stop_answered")  # Activity reads the queue once, on any answer, ahead of the tick
    if outcome == CANCEL_CANCELLED:
        return JSONResponse({"ok": True, "task_id": task_id, **echo})
    if outcome not in (CANCEL_ALREADY_SETTLED, CANCEL_NOT_FOUND):
        diagnosed = False
        try:
            pending = active_intent(DRIVE_ROOT, target, strict=True)
            # The receipt uses the latest durable row; whether this pass had a diagnosed wait is its own fact.
            diagnosed = bool(pending) and observed.accounts_for(pending)
        except Exception:
            pending = intent  # recorded; an unreadable projection proves no settle
        if pending:
            if cascade and outcome and not diagnosed:
                _record_cascade_incident(target, "task_cancel_cascade_noop")
            return JSONResponse({
                "ok": True, "task_id": task_id, "cancel_state": "pending",
                "stop_policy": stop_policy(pending),
                "request_id": str(pending.get("request_id") or ""),
                "reason_code": "teardown_unconfirmed", **echo,
            }, status_code=202)
    return json_error("task not found or not active", 404, task_id=task_id)


async def _graceful_stop_acknowledgement(task_id: str, *, cascade: bool, stop_action_id: str = "") -> JSONResponse:
    """S3 graceful ingress: durable finalize intent + IMMEDIATE pending ack.

    The socket is NOT held for the (up to) 120-second episode (§12.2 item 2):
    the durable intent is the whole owner will, one orchestration pass is
    kicked off a background thread (the ~20s intent sweep is the crash-safe
    watchdog replay), and the caller gets the typed pending acknowledgement.
    Stop-now stays available throughout and HARDENS the same intent.
    """
    from supervisor.followup_policy import StopActionConflict

    from supervisor.queue import (
        DRIVE_ROOT as _drive_root,
        task_has_live_ownership as _live_ownership,
        task_subtree_is_live as _live_check,
    )

    from ouroboros.cancel_intents import (
        CancelIntentProjectionCorrupt,
        SCOPE_CASCADE,
        STOP_POLICY_FINALIZE,
        request_cancel,
        stop_policy,
    )

    live_own = await asyncio.to_thread(_live_ownership, task_id)
    if not live_own and not await asyncio.to_thread(_live_check, task_id):
        return json_error("task not found or not active", 404, task_id=task_id)
    observation = await asyncio.to_thread(observe_cancellation_target, _drive_root, task_id, request_origin={"kind": "http_client", "source": "http_graceful"})
    try:
        intent = await asyncio.to_thread(functools.partial(
            request_cancel, _drive_root, task_id,
            reason="owner requested finalize-then-stop",
            source="http_graceful", requested_by="owner",
            observation=observation,
            stop_action_id=stop_action_id,
            requested_stop_policy=STOP_POLICY_FINALIZE,
            allow_settled_target=bool(cascade or live_own),
            **({"scope": SCOPE_CASCADE} if cascade else {}),
        ))
    except StopActionConflict as exc:
        return json_error(str(exc), 409, task_id=task_id, reason_code="stop_action_conflict")
    except CancelIntentProjectionCorrupt:
        return json_error(
            "the cancel-intent projection is corrupt; nothing was requested",
            503, task_id=task_id, reason_code="cancel_intent_projection_corrupt",
        )
    except Exception:
        return json_error(
            "durable stop intent could not be recorded; nothing was requested — retry",
            503, task_id=task_id, reason_code="cancel_intent_write_failed",
        )
    if intent.get("already_settled"):
        return json_error("task not found or not active", 404, task_id=task_id)
    from supervisor.owner_stop import kick_graceful_stop

    kick_graceful_stop(str(intent.get("task_id") or task_id))
    return JSONResponse(
        {
            "ok": True,
            "task_id": task_id,
            "cancel_state": "pending",
            # The EFFECTIVE policy: a graceful request over an already-hard
            # intent never softens it, and the answer says so.
            "stop_policy": stop_policy(intent),
            **({"cascade": True} if cascade else {}),
        },
        status_code=202,
    )


async def api_task_cancel(request: Request) -> JSONResponse:
    try:
        task_id = validate_task_id(request.path_params.get("task_id"))
    except ValueError as exc:
        return json_error(str(exc), 400)
    # Optional cascade cancels the snapshotted live subtree before hard reply.
    # Absent/empty body keeps legacy single-task behavior. Present malformed or
    # non-object JSON must refuse, never silently narrow a cascade to its root.
    raw_body = (await request.body()) or b""
    if raw_body.strip():
        body = await request_json_or(request, None)
        if not isinstance(body, dict):
            return json_error("request body must be a JSON object", 400, task_id=task_id)
    else:
        body = {}
    # STRICT boolean (DEVELOPMENT.md): a string "false" must never select the
    # destructive subtree path, and a non-boolean value is a client error rather
    # than a silent single-task cancel.
    raw_cascade = body.get("cascade")
    if raw_cascade is not None and not isinstance(raw_cascade, bool):
        return json_error("cascade must be a boolean", 400, task_id=task_id)
    cascade = raw_cascade is True
    # S3 (Q1): the OPTIONAL terminalization policy — an INDEPENDENT axis from
    # cascade (§13.1). Absent/empty stays today's immediate hard cancellation,
    # byte-identical for every existing caller (benchmarks post empty bodies).
    raw_policy = body.get("stop_policy")
    if raw_policy is not None and not isinstance(raw_policy, str):
        return json_error("stop_policy must be a string", 400, task_id=task_id)
    stop_policy_value = str(raw_policy or "").strip()
    if stop_policy_value not in {"", "immediate", "finalize_then_cancel", "close_expired"}:
        return json_error(
            "stop_policy must be 'immediate', 'finalize_then_cancel', or 'close_expired'",
            400, task_id=task_id,
        )
    action_id = body.get("stop_action_id", "")
    if not isinstance(action_id, str) or len(action_id) > 200:
        return json_error("stop_action_id must be a string of at most 200 characters", 400, task_id=task_id)
    if migrating := await run_sync_to_completion(migrating_error, request_drive_root(request)):
        return migrating  # P1: Cancel writes the result's custody; 503 while the boot import owns the store
    if stop_policy_value == "close_expired":
        # The mandatory policy discriminator is rejected by older bodies, never an ordinary Stop.
        if set(body) != {"stop_policy", "close_expired"}:
            return json_error("Close takes only the exact expired park offer", 400, task_id=task_id)
        from ouroboros.gateway.task_close import close_expired_response
        return await asyncio.to_thread(close_expired_response, task_id, body["close_expired"])
    if "close_expired" in body:
        return json_error("Close needs stop_policy='close_expired'", 400, task_id=task_id)
    if stop_policy_value == "finalize_then_cancel":
        # Graceful ingress: immediate typed pending acknowledgement; the hard
        # Stop below records its intent first and answers once it was driven.
        return await _graceful_stop_acknowledgement(task_id, cascade=cascade, stop_action_id=action_id)
    from supervisor.followup_policy import StopActionConflict

    from ouroboros.cancel_intents import CancelIntentProjectionCorrupt

    try:
        intent = await asyncio.to_thread(functools.partial(
            _record_stop, task_id, cascade=cascade, stop_action_id=action_id,
        ))
    except StopActionConflict:
        return json_error("stop_action_id reused with a different action", 409,
                          task_id=task_id, reason_code="stop_action_conflict")
    except CancelIntentProjectionCorrupt:
        # GR4-8: honest wording — "retry" cannot succeed while the file is
        # malformed. The corrupt state/cancel_intents.json was PRESERVED
        # (never overwritten) and a projection_corrupt_refused forensic row
        # was recorded in logs/supervisor.jsonl.
        log.error("HTTP cancel refused for %s: intent projection corrupt", task_id)
        return json_error(
            "the cancel-intent projection (state/cancel_intents.json) is corrupt; "
            "nothing was cancelled and retrying cannot succeed until the file is "
            "repaired — the malformed file was preserved (no overwrite) and a "
            "projection_corrupt_refused forensic row was recorded in "
            "logs/supervisor.jsonl",
            503, task_id=task_id, reason_code="cancel_intent_projection_corrupt",
        )
    except Exception:
        # Nothing was recorded, so nothing was torn down: no teardown without
        # the watchdog-replayable fence.
        log.warning("HTTP cancel-intent write failed for %s; cancel refused", task_id, exc_info=True)
        return json_error(
            "durable cancel intent could not be recorded; nothing was cancelled — retry",
            503, task_id=task_id, reason_code="cancel_intent_write_failed",
        )
    if intent is None:
        return json_error("task not found or not active", 404, task_id=task_id)
    return await asyncio.to_thread(functools.partial(_drive_stop, task_id, intent, cascade=cascade))


# The supervisor's own structural refusals of this attempt (#3891): a store/authority it could not read or write
# now. HTTP marks them 503 + resume_refused so a reader says the real reason (work_stop.resume_outcome), never
# "no answer"; a record may already have been written, so this is not proof the disk is unchanged.
RESUME_STRUCTURAL_REFUSALS = frozenset({
    "snapshot_not_persisted", "grant_not_recorded", "sleep_retention_unwritable",
    "pause_record_unreadable", "owner_pause_custody_unreadable", "owner_pause_fence_unwritable",
    "accounting_unavailable", "root_accounting_unavailable",
    "cancellation_authority_unavailable", "monetary_authority_unavailable", "selection_authority_unavailable",
    "selection_observation_unavailable", "control_authority_unreadable"})


async def api_task_resume(request: Request) -> JSONResponse:
    """Explicit owner Resume of a saved budget, owner or technical pause.

    A replay-safe zero-dispatch row is released; an exact mid-run continuation
    (#1196) receives ONE single-use grant and continues under the same task id.
    Every refusal is typed: money still exhausted, a live cancel intent, a
    passed deadline, an exhausted finite lifetime, a root that is itself still
    paused, or a missing/unreadable checkpoint all leave the task paused. A row
    HELD beside its pause (an unrestorable source at restart, an unwritten
    revocation, an acceptance fence at restore) is granted by the same call once
    its durable authority validates again; a fence-lifted zero-dispatch sibling
    is released by this same call as an explicit selection. A paused direct
    owner-chat turn is resumed here too, under its own task id. A held Continue
    whose earlier attempt's writers all still run returns to its writer wait
    (``held``, ``blockers``) and starts by itself once they settle. The optional
    body (``TaskResumeRequest``) names held calls whose outcome is unknown that
    the owner goes on past (a refusal's ``acceptable_unknown``), never re-run.
    This door binds itself (``control_actor.owner_door``): only its Resume moves a
    moved Presence turn off its producer allowance (owner, 2026-11-02, #2566).
    """
    try:
        task_id = validate_task_id(request.path_params.get("task_id"))
    except ValueError as exc:
        return json_error(str(exc), 400)
    body = await request_json_or(request, {})
    named = body.get("accept_unknown", []) if isinstance(body, dict) else None
    expected_panic = body.get("expected_panic_hold_id") if isinstance(body, dict) else None
    if (not isinstance(named, list) or set(body) - {"accept_unknown", "reason", "expected_panic_hold_id"}
            or not all(isinstance(value, str) for value in named)):
        return json_error("Unexpected Resume fields or invalid accept_unknown.", 400, task_id=task_id,
                          reason_code="unexpected_fields")
    if "expected_panic_hold_id" in body and (set(body) != {"expected_panic_hold_id"}
                                             or not isinstance(expected_panic, str) or not expected_panic.strip()):
        return json_error("A Panic selection requires only its current hold ID.", 400, task_id=task_id,
                          reason_code="invalid_panic_selection")
    if isinstance(body, dict) and "reason" in body and not isinstance(body["reason"], str):
        return json_error("Resume reason must be a string.", 400, task_id=task_id, reason_code="invalid_reason_type")
    if any(value.startswith("delegate_start:") for value in named) and not (
            isinstance(body.get("reason"), str) and body["reason"].strip()):
        return json_error("Give a reason for accepting the delegated start risk.", 400, task_id=task_id,
                          reason_code="missing_resume_reason")
    def resume() -> Dict[str, Any]:
        from ouroboros.control_actor import accepting_unknown, owner_door
        from supervisor.queue import resume_budget_paused_task

        # Bound on the worker thread itself: the grant decisions read these where the call runs.
        with owner_door("api_task_resume"), accepting_unknown(named, str(body.get("reason") or "")):
            return (resume_budget_paused_task(task_id, expected_panic_hold_id=expected_panic) if expected_panic
                    else resume_budget_paused_task(task_id))

    try:
        result = await asyncio.to_thread(resume)  # its writes wait on Q and the disk, never on the web loop
    except Exception as exc:
        return json_exception(exc, 503)
    if result.get("ok"):
        return JSONResponse(result)
    error = str(result.get("error") or "")
    if error == "billing_authority_unavailable":
        message = ("This task's billing lineage does not authorize a return; repair it or cancel the task."
                   if result.get("billing_authority") == "refused" else
                   "This task's billing conditions still could not be read. You can try Resume again later.")
        return json_error(message + " The task stays paused; budget exhaustion was not established.", 409,
                          code=error, reason_code=result.get("cause", ""), task_id=task_id,
                          **({"action": result["action"]} if result.get("action") else {}))
    # Only a task the queue does not hold is Not Found; every other answer is a typed refusal of a task that
    # exists (Panic's owner-only hold, an unresumable stop, a selection still to observe, money, custody...).
    payload = {"error": error or "resume_outcome_unknown", "task_id": task_id,
               **{k: result[k] for k in ("action", "blockers", "message", "refusal_basis", "project_admission_hold",
                                         "acceptable_unknown", "accepted_start_risks") if result.get(k)}}
    if not error:  # an undefined outcome is unknown, never a confirmed refusal (#3891)
        return JSONResponse({**payload, "reason_code": "resume_outcome_unknown"}, status_code=503)
    if error in RESUME_STRUCTURAL_REFUSALS:  # the supervisor refused this attempt; say its own words, marked
        return JSONResponse({**payload, "resume_refused": True}, status_code=503)
    return JSONResponse(payload, status_code=404 if error in {"task_not_pending", "missing_task_id"} else 409)


# The task-event SSE endpoint and its follower live in gateway/task_events.py
# (split by the 1600-line module gate). Re-exported at the top of this module
# so route wiring, the CLI, and monkeypatch pins keep addressing gateway.tasks.


def _resolve_workspace_root(
    value: Any,
    *,
    system_repo_dir: pathlib.Path,
    drive_root: pathlib.Path,
) -> Optional[pathlib.Path]:
    """Delegates to the admission SSOT (v6.58.0): the gateway and the promote path
    validate a workspace root through ONE function (workspace_admission), so the two
    surfaces can never drift. WorkspaceRootError subclasses ValueError, so existing
    `except ValueError` call sites keep working unchanged."""
    from ouroboros.workspace_admission import validate_workspace_root

    return validate_workspace_root(value, system_repo_dir=system_repo_dir, drive_root=drive_root)


def _normalize_attachments(value: Any) -> List[Dict[str, str]]:
    if not value:
        return []
    if not isinstance(value, list):
        return []
    out: List[Dict[str, str]] = []
    for item in value:
        if isinstance(item, dict):
            path = str(item.get("path") or "").strip()
            label = str(
                item.get("label") or item.get("display_name") or pathlib.Path(path).name
            ).strip()
        else:
            path = str(item or "").strip()
            label = pathlib.Path(path).name
        # Preserve one row per declaration, including an empty/invalid path.
        # ``stage_task_attachments`` owns the typed rejection reason.
        out.append({"path": path, "label": label})
    return out


def _queue_snapshot(drive_root: pathlib.Path) -> Dict[str, Any]:
    from ouroboros.gateway.task_list_projection import compact_queue_snapshot
    from ouroboros.queue_observation import load_queue_document
    try:
        from ouroboros.project_admission import project_hold_fact
        from ouroboros.project_naming import derived_run_name
        snapshot = load_queue_document(drive_root)
        snapshot.pop("_queue_alive", None)
        for row in [*snapshot.get("pending", []), *snapshot.get("running", [])]:
            task = row.get("task")
            if isinstance(task, dict):
                task["project_admission_hold"] = project_hold_fact(task)
                # Activity names the run as its card does, never by its whole order.
                if name := derived_run_name(task):
                    task["suggested_name"] = name
        return compact_queue_snapshot(snapshot)
    except Exception:
        return {}


def _supervisor_ready_error(request: Request) -> Optional[JSONResponse]:
    state = getattr(request.app, "state", None)
    ready_event = getattr(state, "supervisor_ready_event", None) if state is not None else None
    if ready_event is not None and not ready_event.is_set():
        return json_error("supervisor is still starting", 503)
    try:
        from supervisor.workers import worker_pool_admission_state

        pool_state = worker_pool_admission_state()
        if ready_event is not None and not pool_state["available"]:
            return json_error(
                "supervisor worker pool is unavailable",
                503,
                reason_code="worker_pool_unavailable",
                worker_pool_disabled_reason=str(pool_state.get("disabled_reason") or ""),
            )
    except Exception as exc:
        if ready_event is not None:
            return json_error(
                "supervisor worker-pool state is unavailable",
                503,
                reason_code="worker_pool_state_unavailable",
                detail=f"{type(exc).__name__}: {exc}",
            )
    return None


__all__ = [
    "api_task_artifact",
    "api_task_cancel",
    "api_decision_answer",
    "api_task_hurry", "api_task_pause", "owner_tree_control_routes",
    "api_task_resume",
    "api_task_events",
    "api_task_get",
    "api_tasks_create",
    "api_tasks_list",
    "iter_task_events",
]
