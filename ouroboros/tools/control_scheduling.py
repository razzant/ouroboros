"""Scheduling one live subagent: what the parent asked for, and nothing else.

The request is assembled here — constraint selection for a read-only or acting
child, the child's drive, its narrowed contract and delegation budget, the
requested-status envelope persisted before emission — and then emitted. The
lane, the model, the effort, the route and the effective executor are resolved
once at dispatch, not here, so a queued child's record never names a resolution
nobody has made yet. What comes back to the parent is the request plus the
schedule-time facts it cannot see for itself: engine and pool counts, the child's
predicted authority, and any host-minted shared cooperative tree.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from ouroboros.artifacts import attachment_manifest_projection, resolve_attachment_manifest
from ouroboros.config import get_max_subagent_depth
from ouroboros.consciousness_authority import consciousness_origin_metadata
from ouroboros.depth_evidence import parse_task_depth
from ouroboros.dialogue_provenance import (
    PRESENCE_BINDING_AUTHORITY_KEY,
    presence_binding_authority_metadata,
    presence_caller_binding,
)
from ouroboros.contracts.task_contract import (
    build_task_contract,
    effective_acceptance_claims,
    normalize_allowed_resources,
)
from ouroboros.delegate_shared import refusal_host_code
from ouroboros.headless import prepare_task_drive, task_state_dir
from ouroboros.owner_words import governing_words_for_schedule
from ouroboros.subagent_history import snapshot_handle
from ouroboros.subagent_runtime import (
    SubagentSelectionError,
    _require_room_subagents,
    runtime_subagent_settings,
    select_subagent_snapshot,
)
from ouroboros.subagent_work_order import (FORM_AUTHORSHIP_FACT, ORIGINAL_INPUTS_FACT, TYPED_STAMPS_FACT, WORK_ORDER_PROJECTION,
                                          declared_words_fact)
from ouroboros.subagents import build_subagent_envelope
from ouroboros.task_results import STATUS_REQUESTED, new_task_id, write_task_result
from ouroboros.tool_capabilities import ACTING_SUBAGENT_MODE, LOCAL_READONLY_SUBAGENT_MODE
from ouroboros.tools.control_delegation import (
    admitted_depth_cap,
    child_budget_for_schedule,
    normalize_required_capabilities,
    profile_from_task_constraint,
    record_depth_limit_refusal,
    resolve_cooperative_write_root,
    schedule_delegation_refusal,
)
from ouroboros.tools.control_events import _SCHEDULE_EMIT_LOCK, _emit_control_event
from ouroboros.tools.control_subagent_spec import (
    _INTERNAL_SCHEDULE_OPTIONS,
    SCHEDULE_REFUSAL,
    _validated_schedule_fields,
    one_refusal,
    readonly_placement_refusal,
    schedule_subagent_param_names,
)
from ouroboros.tool_access import canonical_data_root, folderless_scratch_dir
from ouroboros.tools.registry import ToolContext, active_repo_dir_for, system_repo_dir_for
from ouroboros.utils import append_jsonl, utc_now_iso
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result


def _publish_scheduling_refusal(ctx: Any, status: str, code: str, text: str, *, reason: str = "") -> str:
    """Publish one scheduling refusal at the branch that composed it (D02).

    The validator helpers stay pure functions with no invocation to publish
    into; the single caller that turns a refusal into the result of a call
    publishes it here, with the code the one adapter already assigns.
    """
    return _publish_tool_result(ctx, ToolResult(
        status=status, code=code, text=text, meta={"reason": reason} if reason else {}))

log = logging.getLogger(__name__)


def _ctl():
    """The parent module, read at call time.

    The parent owns the rebindable module state and the members tests
    monkeypatch there; reading them through the module at each call keeps
    one binding, where a from-import would freeze the value this leaf saw
    at import time (the owner-approved D18/D33 mechanical exception).
    """
    from ouroboros.tools import control

    return control


def _record_scheduled_subagent(ctx: ToolContext, record: Dict[str, Any]) -> None:
    """Append a scheduled-subagent record to ctx under the emit lock.

    The read-copy-append-setattr of ``_last_scheduled_subagents`` is a lost-update
    race when a burst of schedule_subagent calls is emitted in parallel; the lock
    serializes it. (list.append is atomic under the GIL, but the surrounding RMW
    is not.)
    """
    with _SCHEDULE_EMIT_LOCK:
        scheduled_records = list(getattr(ctx, "_last_scheduled_subagents", []) or [])
        scheduled_records.append(record)
        setattr(ctx, "_last_scheduled_subagents", scheduled_records)


def _emit_swarm_fanout(
    ctx: ToolContext,
    *,
    parent_task_id: str,
    root_task_id: str,
    depth: int,
    task_group_id: str,
    task_ids: List[str],
    role: str,
    requested_model_lane: str,
    objective: str,
    emitted_live: bool,
) -> None:
    """Emit one durable swarm_fanout telemetry event per fan-out emission.

    The name avoids task_/llm_/tool_ prefixes and the event sets no
    delegation_role/subagent_task_id, so the Logs UI never renders a phantom
    child card or folds it into a grouped-task lane (web/modules/log_events.js).
    fanout_interval_sec reuses ``_last_fanout_ts`` under the emit lock (no new
    persistent state).
    """
    now = time.time()
    with _SCHEDULE_EMIT_LOCK:
        prev = float(getattr(ctx, "_last_fanout_ts", 0.0) or 0.0)
        fanout_interval = round(now - prev, 3) if prev > 0 else None
        setattr(ctx, "_last_fanout_ts", now)
    evt = {
        "event_id": "swarm:" + uuid.uuid4().hex,
        "ts": utc_now_iso(),
        "type": "swarm_fanout",
        "task_id": parent_task_id,
        "parent_task_id": parent_task_id,
        "root_task_id": root_task_id,
        "depth": depth,
        "task_group_id": task_group_id,
        "requested_count": len(task_ids),
        "task_ids": task_ids,
        "role": role,
        # The REQUEST. What the children actually ran on is a per-child DISPATCH
        # fact and lives on each child's own record — a fan-out event written before
        # any child started cannot know it, and `effective_model_lanes` used to
        # claim it anyway.
        "requested_model_lane": requested_model_lane,
        "slot_count": len(task_ids),
        "objective_preview": objective[:200],
        "emitted_live": bool(emitted_live),
        "fanout_interval_sec": fanout_interval,
    }
    try:
        from ouroboros.swarm_rollup import record_swarm_fanout
        record_swarm_fanout(ctx.drive_logs().parent, evt)
    except LookupError:
        pass  # Unbound/legacy emitters have no task row; retain their diagnostic event below.
    except Exception:
        log.debug("Failed to retain swarm_fanout telemetry", exc_info=True)
    try:
        append_jsonl(ctx.drive_logs() / "events.jsonl", evt)
    except Exception:
        log.debug("Failed to publish swarm_fanout diagnostic event", exc_info=True)


def _capability_mismatch_message(selected_profile: str, missing_caps: Any) -> str:
    """v6.57.0 (1.6): name the CORRECT spawn so the parent fixes a capability mismatch
    in one move instead of burning a round guessing (the prober-without-shell incidents).
    shell/write/edit/service/vcs need an ACTING child (a write_surface); a read-only child
    has no shell and no writable roots."""
    if set(missing_caps) & {"shell", "write", "edit", "service", "vcs"}:
        hint = (
            "These need an ACTING child: pass write_surface (self_worktree for a throwaway "
            "checkout to run shell/build in; external_workspace for the shared project tree; "
            "genesis for a from-scratch project). A read-only child has no shell/writable roots."
        )
    else:
        hint = (
            "Adjust the child's profile/lane so the declared capabilities are available, "
            "or drop capabilities the child does not actually need."
        )
    return (
        "⚠️ SUBAGENT_CAPABILITY_MISMATCH: selected child profile "
        f"{selected_profile!r} cannot satisfy required_capabilities={missing_caps}. " + hint
    )


def _schedule_commitment(ctx: ToolContext, route_kind: str, emission: Dict[str, Any]) -> str:
    if route_kind == "api_model":
        return "ordinary recursive API actor"
    from ouroboros.subagent_runtime import cognitive_route_billing_basis, current_cognitive_route_and_billing
    from ouroboros.supervisor_route import cognitive_route_provenance

    nanny_spec = emission.get("parent_cognitive_route")
    if isinstance(nanny_spec, dict) and str(nanny_spec.get("model") or "").strip():
        nanny_route, nanny_billing = cognitive_route_billing_basis(
            str(nanny_spec.get("model") or ""),
            use_local=bool(nanny_spec.get("use_local_model")),
            ctx=ctx,
        )
    else:
        nanny_route, nanny_billing = current_cognitive_route_and_billing(
            getattr(ctx, "task_metadata", None), ctx=ctx,
        )
    provenance = cognitive_route_provenance(nanny_spec)
    return (
        f"recursive nanny on {nanny_route} (bills as {nanny_billing})"
        + (f", {provenance}" if provenance else "") + "; "
        "exact route/work-order authority is frozen before its first model call"
    )


def _finalize_schedule_emission(ctx: ToolContext, emission: Dict[str, Any]) -> str:
    """Record the scheduled wave, emit swarm_fanout telemetry, and build the
    tool-result string. Extracted from _schedule_task to keep that function
    within the per-function size budget (P7). The emission facts ride ONE spec
    dict — the same idiom as ``_validated_schedule_fields`` — keeping the
    signature inside the <8-parameter contract. Keys: ``task_ids``,
    ``requested_model_lane``, ``objective``, ``role``, ``depth``,
    ``parent_task_id``, ``root_task_id``, ``emitted_modes``, plus optional
    ``write_surface`` and ``write_root`` (the resolved root and who chose it).

    It reports the REQUEST and nothing else, as one receipt (``_schedule_receipt_facts``). Until v6.87.28 it
    also printed an `effective_lane=` and a `CAPABILITY_DELTA` line, both produced by resolving the child inside
    the scheduling call — an answer about live availability, given before the child was queued, let alone
    started. The reduction now reaches the parent where it can act on it: in `[SUBTASK_OUTCOME]`, when it reads
    the answer and decides how far to trust it."""
    task_ids = list(emission.get("task_ids") or [])
    requested_model_lane = str(emission.get("requested_model_lane") or "")
    objective = str(emission.get("objective") or "")
    role = str(emission.get("role") or "")
    depth = int(emission.get("depth") or 0)
    parent_task_id = str(emission.get("parent_task_id") or "")
    root_task_id = str(emission.get("root_task_id") or "")
    emitted_modes = list(emission.get("emitted_modes") or [])
    configured = emission.get("configured_subagent") if isinstance(
        emission.get("configured_subagent"), dict
    ) else {}
    # Model-facing name: the snapshot's own handle; the stored key stays in durable records.
    selected_name = snapshot_handle(configured) if configured else ""
    selected_route = configured.get("route") if isinstance(configured.get("route"), dict) else {}
    route_kind = str(selected_route.get("kind") or "")
    legacy_selection = bool(emission.get("legacy_selection"))
    worker_note = " (live queue emission requested)" if any(m == "live" for m in emitted_modes) else ""
    try:
        _record_scheduled_subagent(ctx, {
            "task_ids": task_ids,
            "requested_model_lane": requested_model_lane,
            "objective": objective,
            "role": role,
        })
    except Exception:
        pass
    try:
        _emit_swarm_fanout(
            ctx,
            parent_task_id=parent_task_id,
            root_task_id=root_task_id,
            depth=depth,
            task_group_id="",
            task_ids=task_ids,
            role=role,
            requested_model_lane=requested_model_lane,
            objective=objective,
            emitted_live=any(m == "live" for m in emitted_modes),
        )
    except Exception:
        pass
    try:
        from ouroboros.engine_facts import engine_pool_line
        pool_note = "\n" + engine_pool_line(getattr(ctx, "budget_drive_root", None) or ctx.drive_root)
    except Exception:
        pool_note = ""
    commitment = _schedule_commitment(ctx, route_kind, emission)
    legacy_note = (
        "\nDEPRECATED_LEGACY_SELECTOR: deterministically mapped to this exact configured row; "
        "future calls must pass subagent_id."
        if legacy_selection else ""
    )
    from ouroboros.helper_receipt import build, render
    from ouroboros.memory_floor import story_tokens_held  # D07->D03 is lazy-only
    from ouroboros.section_floor import kept_view

    from ouroboros.tools.control_route_options import child_serving_note

    ro_note = child_serving_note(configured)
    plan = getattr(ctx, "context_fit_plan", None)
    held = story_tokens_held(plan, getattr(ctx, "active_context_mode", None))
    facts = _schedule_receipt_facts(emission, route_kind, selected_name, held=held, kept=kept_view(plan)[1] is not None)
    return (
        f"Subagent request queued {task_ids[0]}: {objective} "
        f"(subagent_id={selected_name}, route={route_kind}, {commitment})"
        f"{worker_note}{pool_note}{legacy_note}\n{render(build(facts))}"
        f"{_effort_request_note(configured, str(emission.get('requested_effort') or ''), getattr(ctx, 'task_metadata', None), emission.get('persistent'))}"
        f"{ro_note}"
        f"{emission.get('held_note') or ''}"
        + "".join(f"\n{note}" for note in emission.get("knowledge_notes_feedback") or ())
    )


def _schedule_receipt_facts(emission: Dict[str, Any], route_kind: str, selected_name: str, *,
                            held: Optional[int] = None, kept: bool = False) -> Dict[str, Any]:
    """What a scheduled child will receive, as the request and the copies retained before queueing state it
    (``helper_receipt``). The tool profile is the child's predicted AUTHORITY (v6.57.0, 1.6: a prober child hit
    workspace_blocked because neither side knew shell was off); it carries no lane, which is not resolved yet.
    A session leaf's access, folder and reading are decided at its first start, so they are said as requested.
    The write root is a SCHEDULE-TIME fact (the caller's, the host-minted shared coop tree or the parent
    workspace; a self_worktree or genesis root is provisioned at admission): withholding it forced every wave to
    rediscover its own tree (the submarine waves' 'user_files path blocked' loop). ``held``: my story's tokens as
    the view I hold now draws it (0 none, None unknown; ``memory_floor.story_tokens_held``), which the memory view's
    line names beside the story the child starts with, as the level its intent carries says (``story_floor``);
    ``kept``: the start in my view was kept from before a sleep, so that level is my memory's fit now."""
    from ouroboros.helper_receipt import REQUESTED, inline_path
    from ouroboros.tool_access import predicted_subagent_profile, summarize_subagent_profile

    write_surface = str(emission.get("write_surface") or "")
    write_root, write_source = emission.get("write_root") or ("", "")
    session = route_kind == "agent_session"
    selected = emission.get("input_files")
    facts: Dict[str, Any] = {"inputs": selected, "owner_words": emission.get("owner_task") or {}, "session": session}
    if selected:
        from ouroboros.delegate_readonly_inputs import retained_input_map

        facts["inputs_map"] = f"read_file(path={json.dumps(str(retained_input_map(selected[0])))})"
    try:
        profile = summarize_subagent_profile(predicted_subagent_profile(write_surface=write_surface), receipt=True)
    except Exception:
        profile = "not predicted"
    if write_surface in {"self_worktree", "genesis"}:
        facts["write_root"] = f"provisioned for this child at admission ({write_surface})"
    elif write_surface:
        facts["write_root"] = f"{write_root} ({write_source})" + (
            " — children write there (write_surface=external_workspace), you read it via "
            f"root=subagent_projects, path={Path(write_root).name!r}/…" if write_source == "host-minted coop tree" else "")
    requested = emission.get("requested_access")
    if not session:
        facts["access"] = [("access", profile, False)]  # the host's own policy for a native child, known now
        if requested is not None:
            facts["access_ignored"] = (requested, selected_name)
        if str(emission.get("workspace_root") or "").strip():
            facts["folder"] = f"workspace_root={inline_path(str(emission['workspace_root']))}"
    else:
        from ouroboros.subagents import delegated_run_shape

        row_access = str((emission.get("configured_subagent") or {}).get("access") or "workspace_write")
        shape = delegated_run_shape(bool(write_surface), row_access, emission.get("delegated_mode"))
        # The requested shape only: an Observe or Presence ceiling may still lower it at the start.
        leaf = shape.access + (f", mode {shape.mode}" if shape.mode != "agent" else "")
        facts["access"] = [("supervisor access", profile + " (supervisor read roots are not a leaf-access guarantee, "
                            "native/nanny tools are not automatically leaf session tools)", False),
                           ("session access", leaf, None)]
        if requested not in (None, "inherit", row_access):
            facts["access_lowering"] = (requested, row_access)
    if session and not write_surface:
        workspace = str(emission.get("workspace_root") or "").strip()
        # Folderless as its start makes it (``folderless_scratch_dir``): a place's child has no scratch of its own
        # whatever its intent says, so its selection stays outside and no lineage copy is promised.
        folderless = ((emission.get("resource_intent") or {}).get("kind") == "explicit_none"
                      and not emission.get("place_bound"))
        facts["folder"] = (f"workspace_root={inline_path(workspace)}, one directory" if workspace else
                           ("none, folderless " + ("selected files" if selected else "task/artifact lineage"))
                           if folderless else "inherited repository/folder")
        facts["folder"] += " (scope or checking copy: known after start)"
        facts["inputs_outside"] = 0 if folderless else len(selected or ())
        facts["inputs_note"] = ("Prompt-only paths are not prepared"
                                + (". Selected input_files replace automatic folderless lineage copies" if selected and folderless else ""))
    if emission.get("knowledge_notes") is not None:
        facts["knowledge_notes"] = {"named": emission["knowledge_notes"], "session": session}
    contract = (emission.get("owner_task") or {}).get("task_contract") or {}
    facts["memory_view"] = {"view": emission.get("memory_view"), "role": "nanny" if session else "child",
                            "session_leaf": session, "held": held, "floor": bool(emission.get("story_floor")), "kept": kept,
                            "declared": contract.get("input_sources") == "declared"}
    asked = [str(emission.get(key) or "") for key in ("objective", "expected_output", "context", "constraints")]
    facts["assignment"] = (f"{sum(map(len, asked))} chars given (objective, output, context, constraints)", REQUESTED)
    return facts


def _effort_request_note(configured: Dict[str, Any], requested: str, task_metadata: Any = None,
                         persistent: Any = None) -> str:
    """What the parent can be told about its effort request BEFORE dispatch decides: the
    request itself and, when the selected row is pinned or model-named, that outside Cyber
    Pro the row's level stands (the dispatched level reaches the parent in the outcome).
    For Persistent, state which runs carry the choice in place of an effort level."""
    if persistent is not None:
        return ("\neffort: Persistent, as my human's words chose: this work order's first assignment run and its "
                "continuations run in that mode, or not at all where the engine cannot serve it; later fresh starts "
                "run at ordinary effort and say so")
    if not requested:
        return ""
    from ouroboros.route_spec import RouteSpec, model_named_effort

    route = configured.get("route") if isinstance(configured.get("route"), dict) else {}
    named = model_named_effort(RouteSpec(str(route.get("kind") or "api_model"), str(route.get("target_id") or "")))
    pin = str(configured.get("effort") or "")
    if named:
        return f"\neffort requested: {requested}; the row's model name carries {named}, which stands in every mode"
    if not pin:
        return f"\neffort requested: {requested} (decided at dispatch inside my human's range)"
    from ouroboros.runtime_mode_policy import effort_range_binds

    # The parent's effective mode (a consciousness-origin tree's cap included), as dispatch reads it.
    if not effort_range_binds(task_metadata if isinstance(task_metadata, dict) else None):
        return f"\neffort requested: {requested} (Cyber Pro: it outranks my human's pin {pin})"
    return f"\neffort requested: {requested}; my human pinned the row at {pin}, which stands outside Cyber Pro"


def _build_acting_constraint(
    *,
    write_surface: str,
    write_root: str,
    protected_paths_grant: bool,
    external_tool_grants: Any,
    parent_workspace_root: str,
    ctx: Any = None,
):
    """Validate a mutative-subagent request; return its constraint dict, or an
    error string for the LLM (which can then fall back to a read-only subagent).

    The toggle/surface checks here give the caller immediate feedback. The
    supervisor is the authoritative gate and provisions the self_worktree
    (filling write_root/base_sha) before the child runs.

    ``ctx`` is the invocation this refusal belongs to, so the denial is published
    by the branch that made it rather than re-read from the bytes it printed. It
    is optional because the selector is also called directly, outside a tool
    invocation, where there is nothing to publish to.
    """
    from ouroboros.config import get_allow_mutative_subagents
    from ouroboros.contracts.task_constraint import VALID_WRITE_SURFACES

    if write_surface not in VALID_WRITE_SURFACES:
        allowed = ", ".join(sorted(VALID_WRITE_SURFACES))
        return (
            "⚠️ TOOL_ARG_ERROR (schedule_subagent): write_surface must be one of "
            f"{allowed} (or omit it for a read-only subagent)."
        )
    from ouroboros.consciousness_authority import task_mode_capped_light
    from ouroboros.workspace_copies import workspace_copy_source_is_system

    system_copy = write_surface == "self_worktree" and (
        not parent_workspace_root or workspace_copy_source_is_system(ctx, parent_workspace_root))
    # The inherited light cap excludes own-body mutation, including through copies.
    if system_copy and task_mode_capped_light(getattr(ctx, "task_metadata", None)):
        return _publish_tool_result(ctx, ToolResult(
            status="blocked", code="ACCESS_BLOCKED",
            text=(
                "⚠️ MUTATIVE_SUBAGENTS_DISABLED: this task's tree runs under a light cap (a "
                "consciousness Act/Observe tree), so a self_worktree child (a checkout of the live "
                "body) is never admitted for it — in any runtime mode, whatever the owner's toggle. "
                "Schedule a read-only subagent (omit write_surface) or use an external surface."
            ),
        ))
    if not get_allow_mutative_subagents(write_surface, source_is_system_repo=system_copy):
        return _publish_tool_result(ctx, ToolResult(
            status="blocked", code="ACCESS_BLOCKED",
            text=(
            "⚠️ MUTATIVE_SUBAGENTS_DISABLED: acting children with "
            f"write_surface={write_surface!r} are disabled here. "
            "OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS is the master gate: an explicit owner "
            "true/false applies to every surface; when it is empty the runtime mode "
            "decides — advanced/pro allow every surface, light allows the external "
            "build surfaces (external_workspace, genesis — they write outside the "
            "Ouroboros runtime, including isolated copies of foreign projects) and keeps "
            "own-body copies off. Schedule a read-only subagent (omit write_surface), use an external "
            "surface, or have the owner enable the toggle."
            ),
        ))
    grants: List[str] = []
    if isinstance(external_tool_grants, (list, tuple)):
        grants = [str(g).strip() for g in external_tool_grants if str(g).strip()]
    resolved_write_root = str(write_root or "").strip()
    if write_surface == "external_workspace" and not resolved_write_root:
        resolved_write_root = str(parent_workspace_root or "").strip()
    if write_surface == "external_workspace" and not resolved_write_root:
        return (
            "⚠️ TOOL_ARG_ERROR (schedule_subagent): write_surface=external_workspace "
            "requires write_root (the external project directory) or a parent workspace."
        )
    return {
        "mode": ACTING_SUBAGENT_MODE,
        "surface": write_surface,
        "write_root": resolved_write_root,
        "protected_paths_grant": protected_paths_grant,
        "external_tool_grants": grants,
        "parent_only_commit": True,
        "return_kind": "workspace_patch",
        "allow_enable": False,
        "allow_review": False,
    }


def delegation_may_mutate(requested: bool, caller_profile: str) -> bool:
    """Whether a scheduler may pass a MUTATING delegation budget to its child.

    ``child_budget_for_schedule`` narrows against the parent's RECORDED budget;
    this asks what the parent's profile actually is. A read-only subagent may
    delegate descendants — that is how recursive research works — but a legacy
    contract that still carries the mutative flag cannot hand it down.
    """
    return bool(requested) and str(caller_profile or "") != LOCAL_READONLY_SUBAGENT_MODE


def _select_subagent_constraint(write_surface, write_root, protected_paths_grant, external_tool_grants, parent_workspace_root, caller_readonly=False, ctx=None):
    """Read-only default (no surface), a validated acting constraint, or an error string."""
    if not write_surface or str(write_surface).strip().lower() == "read_only":
        # `read_only` is the explicit, provider-safe alias for the omit-surface
        # read-only path (the handler also normalizes it; this guard keeps the selector
        # correct for any direct caller and matches the schema enum) — never acting.
        return {"mode": LOCAL_READONLY_SUBAGENT_MODE, "allow_enable": False, "allow_review": False}
    if caller_readonly:
        # A read-only subagent may delegate read-only children only — never spawn an acting one.
        return _publish_tool_result(ctx, ToolResult(
            status="blocked", code="ACCESS_BLOCKED",
            text=(
            "⚠️ MUTATIVE_SUBAGENTS_DISABLED: a read-only subagent cannot spawn a mutative (acting) "
            "child. Only the root agent, workspace tasks, or acting subagents may pass write_surface; "
            "schedule a read-only child instead."
            ),
        ))
    return _build_acting_constraint(
        write_surface=write_surface,
        write_root=write_root,
        protected_paths_grant=protected_paths_grant,
        external_tool_grants=external_tool_grants,
        parent_workspace_root=parent_workspace_root,
        ctx=ctx,
    )


def _schedule_parent_chat(ctx: Any) -> Any:
    """The scheduling parent's own chat, or None when it genuinely has none.

    Coercing a missing chat to 0 here would hand the consumer an explicit
    hidden-partition address the parent never had, and the consumer's fallback
    (owner chat) is the honest answer for a task with no address at all.
    """
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID
    from supervisor.message_bus import coerce_chat_identity

    value = getattr(ctx, "current_chat_id", None)
    return None if value is None else coerce_chat_identity(value, HIDDEN_CHAT_ID)


def _populate_subagent_event_extras(
    evt: Dict[str, Any], *, current_chat_id: Any, child_drive: Any, workspace_root: str,
    workspace_mode: str, executor_ref: Any, context: str, parent_task_id: str,
) -> None:
    """Add the optional fields of a schedule_subagent event in place (extracted from
    _schedule_task to keep it under the method gate; pure field assignment)."""
    # Membership, not truthiness (C4): 0 is the hidden partition — a real
    # address the consumer must not re-route — so only absence stays absent.
    if current_chat_id is not None:
        evt["chat_id"] = current_chat_id
    if child_drive is not None:
        evt["drive_root"] = str(child_drive)
        evt["child_drive_root"] = str(child_drive)
    if workspace_root:
        evt["workspace_root"] = workspace_root
    if workspace_mode:
        evt["workspace_mode"] = workspace_mode
    if executor_ref:
        evt["executor_ref"] = executor_ref
        evt["metadata"] = {**(evt.get("metadata") if isinstance(evt.get("metadata"), dict) else {}), "executor_ref": executor_ref}
    if context:
        evt["context"] = context
    if parent_task_id:
        evt["parent_task_id"] = parent_task_id


_REQUEST_ORIGIN: Dict[str, Any] = {}


def _request_origin(ctx: ToolContext) -> Dict[str, Any]:
    """The REQUESTED row's producer and the process owning the bus its event rides (the supervisor
    itself for an in-server turn, else this worker's parent), measured once per process. Recovery
    refuses a request no claim ever marked only once both provably ended
    (``supervisor/workspace_preparation._request_ended``); while either lives the event may arrive."""
    import os
    from ouroboros.platform_layer import process_start_time
    from supervisor import queue

    host_is_self = bool(getattr(queue, "INITIALIZED", False) or getattr(ctx, "is_direct_chat", False))
    key = (os.getpid(), host_is_self)
    if _REQUEST_ORIGIN.get("key") != key:
        host = os.getpid() if host_is_self else os.getppid()
        facts = {"pid": os.getpid(), "birth": process_start_time(os.getpid()),
                 "host_pid": host, "host_birth": process_start_time(host)}
        _REQUEST_ORIGIN.clear()
        _REQUEST_ORIGIN.update(key=key, facts=facts)
    return dict(_REQUEST_ORIGIN["facts"])


def _child_project(ctx: ToolContext, metadata: Dict[str, Any], current_task_id: str,
                   status_drive_root: Path) -> tuple[str, str, Any]:
    """The room a child scheduled now belongs to, read before its supervisor's cognition, drive and inputs are
    prepared, with the delegating work as judged in that one room (``cognitive_parent_context(room=…)``: a call's
    supervisor takes this room's model, so a move mid-assignment never splits the two; admission refuses a move since).

    A move binds the moved root alone, and a running worker keeps the room it started in
    (``ctx.project_id``): the room the lineage's nearest binding names now wins, else that
    scope. An unreadable or damaged binding refuses this call before anything is prepared."""
    from ouroboros.project_admission import lineage_project
    from ouroboros.supervisor_route import cognitive_parent_context

    lineage = [current_task_id, *(metadata.get(key) for key in (
        "original_task_id", "timeout_retry_from", "parent_task_id", "root_task_id"))]
    try:
        bound = lineage_project(status_drive_root, lineage)
    except Exception as exc:  # the store's typed errors and a damaged row alike: not an unbound lineage
        return "", _publish_scheduling_refusal(
            ctx, "unavailable", "TOOL_ADMISSION_UNAVAILABLE",
            f"⚠️ TOOL_ADMISSION_UNAVAILABLE: this task's Project could not be read ({type(exc).__name__}: {exc}). "
            "The subagent was not scheduled; nothing was prepared for it.",
            reason="project_routing_fence_lookup_failed"), ctx
    room = bound or str(getattr(ctx, "project_id", "") or "").strip()
    return room, "", cognitive_parent_context(ctx, room=room)


def _prepare_child_drive(tid, status_drive_root, memory_mode, parent_project_id):
    """Prepare the forked/empty child drive. On failure clean up the drive + the
    task-state dir and return ``(None, error_string)``; otherwise ``(drive, "")``.
    (Extracted from _schedule_task to keep it under the method gate.)"""
    if memory_mode not in {"forked", "empty"}:
        return None, ""
    try:
        return prepare_task_drive(status_drive_root, tid, memory_mode, project_id=parent_project_id), ""
    except Exception as exc:
        shutil.rmtree(task_state_dir(status_drive_root, tid), ignore_errors=True)
        log.warning("Failed to prepare child drive for subtask %s", tid, exc_info=True)
        return None, f"⚠️ SUBTASK_DRIVE_ERROR: failed to prepare {memory_mode} child drive: {exc}"


def _earliest_deadline_at(requested: str, inherited: str) -> str:
    """The tighter of two ISO deadlines (either may be empty/unparseable)."""
    from ouroboros.deadline_utils import parse_deadline_ts

    stamps = {text: parse_deadline_ts(text) for text in (requested, inherited) if text}
    usable = {text: ts for text, ts in stamps.items() if ts is not None}
    if not usable:
        return requested or inherited
    return min(usable, key=lambda text: usable[text])


def _build_child_subagent_contract(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Build a delegated child's task contract from a single spec mapping (extracted
    from _schedule_task to keep it under the method size gate; one dict param to stay
    within the parameter-count discipline; pure construction)."""
    from ouroboros.main_context_authority import project_helper_predecessor_authority

    parent_contract = spec.get("parent_contract")
    input_source_fields = {}
    if isinstance(parent_contract, dict) and "input_sources" in parent_contract:
        input_source_fields["input_sources"] = parent_contract["input_sources"]
    if "input_sources" in spec:
        input_source_fields["input_sources"] = spec["input_sources"]
    if (isinstance(parent_contract, dict) and parent_contract.get("input_sources") == "declared"
            and input_source_fields.get("input_sources") != "declared"):
        raise ValueError("input_sources=shared cannot widen an inherited declared selection")
    if input_source_fields.get("input_sources") == "declared":
        # Prior-case notes are not declared inputs; the predecessor is projected
        # after the parent spread below, preserving its lineage read source.
        parent_contract = {
            key: value for key, value in (parent_contract or {}).items()
            if key not in {"notes", "review_notes"}
        }
        input_source_fields["context"] = str(spec.get("context") or "")
    objective = spec.get("objective", "")
    expected_output = spec.get("expected_output", "")
    constraints = spec.get("constraints", "")
    delegation_budget = spec.get("child_delegation_budget")
    narrowed_deadline_at = _earliest_deadline_at(
        str(spec.get("deadline_at") or ""),
        str(parent_contract.get("deadline_at") or "") if isinstance(parent_contract, dict) else "",
    )
    # The child's claims come from the parent's EXPLICIT acceptance_claims param —
    # its ingress — through the one effective-claims seam; there is no plan wave at
    # dispatch. Re-stated below even when EMPTY: omitted means the child has none,
    # never "inherit the parent's" (the deadline_at spread lesson).
    child_claims, _claims_source = effective_acceptance_claims(
        {"acceptance_claims": spec.get("acceptance_claims")}
    )
    return build_task_contract({
        "id": spec.get("tid"),
        "type": "task",
        "description": objective,
        "objective": objective,
        "expected_output": expected_output,
        "constraints": constraints,
        "workspace_root": spec.get("workspace_root", ""),
        "workspace_mode": spec.get("workspace_mode", ""),
        "project_id": spec.get("parent_project_id", ""),
        "allowed_resources": spec.get("allowed_resources"),
        # A caller may bind the child to an EARLIER deadline than the parent's when the
        # parent can only consume the child's handoff inside a narrower window (planning
        # scouts). Never LATER: the earliest of the two wins, so a requested deadline can
        # only tighten the inherited one.
        "deadline_at": narrowed_deadline_at,
        "parent_task_id": spec.get("parent_task_id", ""),
        "root_task_id": spec.get("root_task_id"),
        "session_id": spec.get("session_id", ""),
        "delegation_role": "subagent",
        "metadata": {
            "task_contract": {
                **parent_contract,
                "source": "parent_delegation",
                "objective": objective,
                "expected_output": expected_output,
                "constraints": constraints,
                "workspace": {"root": spec.get("workspace_root", ""), "mode": spec.get("workspace_mode", "")},
                "workspace_root": spec.get("workspace_root", ""),
                "workspace_mode": spec.get("workspace_mode", ""),
                # The spread above hands the child EVERY parent field, and this merged
                # mapping outranks the task-level keys in build_task_contract. Any field we
                # deliberately narrow must therefore be re-stated after it, or the parent's
                # value silently wins back — which is exactly what used to happen to a
                # requested child deadline whenever the parent carried one of its own.
                "deadline_at": narrowed_deadline_at,
                "predecessor_authority": project_helper_predecessor_authority(
                    parent_contract.get("predecessor_authority"),
                    declared=input_source_fields.get("input_sources") == "declared"),
                "delegation_budget": delegation_budget,
                "resource_policy": spec.get("resource_policy", parent_contract.get("resource_policy", {})),
                "attachment_manifest": spec.get("attachment_manifest") or [],
                "attachment_manifest_ref": spec.get("attachment_manifest_ref"),
                "inherited_attachment_paths": spec.get("inherited_attachment_paths"),
                # Same lesson for the criteria carriers, re-stated even when EMPTY:
                # without these, the parent's claims/criteria leak into every child and
                # child verify receipts would "support" claims the child never owned.
                "acceptance_claims": child_claims,
                "success_criteria": [],
                # A direct handbook answer, true or false, is the parent's own: no child inherits it.
                "context_requires_development": None,
                **input_source_fields,
            } if isinstance(parent_contract, dict) else {
                "delegation_budget": delegation_budget,
                "resource_policy": spec.get("resource_policy", {}),
                "acceptance_claims": child_claims,
                "attachment_manifest": spec.get("attachment_manifest") or [],
                "attachment_manifest_ref": spec.get("attachment_manifest_ref"),
                "inherited_attachment_paths": spec.get("inherited_attachment_paths"),
                **input_source_fields,
            },
        },
    })


def _resolve_executor_ref(ctx: Any) -> dict:
    """The child's validated workspace executor reference (docker/host), or {} when absent."""
    from ouroboros.workspace_executor_paths import validate_raw_executor_ref

    accessor = getattr(ctx, "workspace_executor_ref", None)
    if callable(accessor):
        raw = accessor()
    elif getattr(ctx, "executor_ref", None) not in (None, {}):
        raw = getattr(ctx, "executor_ref")
    else:
        meta = getattr(ctx, "task_metadata", None)
        raw = meta.get("executor_ref") if isinstance(meta, dict) else None
    return validate_raw_executor_ref(raw)


def _inherited_workspace_from_active_repo(
    ctx: ToolContext, workspace_root: str, workspace_mode: str
) -> tuple[str, str]:
    """Inherit an external active workspace for readonly children when metadata is absent."""
    if workspace_root:
        return workspace_root, workspace_mode
    try:  # a folderless parent's scratch is a default cwd, never an inherited workspace (#1315)
        active = active_repo_dir_for(ctx).resolve(strict=False)
        system = system_repo_dir_for(ctx).resolve(strict=False)
        if active != system and folderless_scratch_dir(ctx) is None:
            return str(active), workspace_mode or "external"
    except Exception:
        pass
    return workspace_root, workspace_mode


def _mapped_param_write_root(ctx: Any, params: Dict[str, Any]) -> str:
    """Map an optional Docker backend write_root spelling for pre-constraint checks."""
    raw = str(params.get("write_root") or "").strip()
    if not raw:
        return ""
    try:
        from ouroboros.workspace_executor import executor_ref_from_ctx
        from ouroboros.workspace_executor_paths import map_executor_backend_folder

        return map_executor_backend_folder(executor_ref_from_ctx(ctx), raw)
    except Exception:
        return raw


def _child_workspace(ctx, metadata, params):
    """Bind the parent's observed source before selecting the child's start."""
    workspace_root = str(getattr(ctx, "workspace_root", "") or metadata.get("workspace_root") or "").strip()
    workspace_mode = str(getattr(ctx, "workspace_mode", "") or metadata.get("workspace_mode") or "").strip()
    from ouroboros import body_candidate
    from ouroboros.workspace_copies import same_directory

    own_body_copy = str(params.get("write_surface") or "").strip().lower() == "self_worktree"
    if body_candidate.is_bound(ctx) and (not workspace_root or (own_body_copy and same_directory(
            workspace_root, body_candidate.serving_repo_dir_for(ctx)))):
        # The parent authors a body candidate: its child reads and copies THAT, and an
        # acting child's patch therefore returns into it, never into the serving tree.
        workspace_root, workspace_mode = str(body_candidate.descriptor(ctx)["path"]), "self_worktree"
    from ouroboros.tool_access_reads import admit_child_start_folder, capture_parent_workspace
    parent_workspace = capture_parent_workspace(ctx)
    workspace_root, workspace_mode = _inherited_workspace_from_active_repo(ctx, workspace_root, workspace_mode)
    selected_folder = str(params.get("workspace_root") or "").strip()
    if selected_folder:
        try:
            from ouroboros.workspace_executor import executor_ref_from_ctx
            from ouroboros.workspace_executor_paths import map_executor_backend_folder

            selected_folder = map_executor_backend_folder(executor_ref_from_ctx(ctx), selected_folder)
            selected_path = Path(selected_folder).expanduser()
            if not selected_path.is_absolute() and (not parent_workspace["root"]
                    or parent_workspace.get("availability") == "unavailable"):
                raise ValueError("relative workspace_root needs an available parent folder; name an absolute readable folder")
            selected_path = selected_path if selected_path.is_absolute() else Path(parent_workspace["root"]) / selected_path
            if (own_body_copy and body_candidate.is_bound(ctx)
                    and same_directory(selected_path, body_candidate.serving_repo_dir_for(ctx))):
                selected_path = Path(body_candidate.descriptor(ctx)["path"])
            workspace_root = admit_child_start_folder(ctx, selected_path, params)
            workspace_mode = "read_only"
        except (OSError, ValueError, RuntimeError) as exc:
            return workspace_root, workspace_mode, parent_workspace, f"⚠️ TOOL_ARG_ERROR (schedule_subagent): {exc}"
    return workspace_root, workspace_mode, parent_workspace, ""


def child_copies_serving_body(ctx, params) -> bool:
    """Whether a self_worktree child scheduled now copies the serving checkout: this
    selection names it, or names nothing and the supervisor copies the system repository.
    The body-candidate seam asks before scheduling, so such a child copies the candidate.
    A named selection is pinned to the checkout it resolved to here: binding moves the
    parent folder a relative spelling (``../repo``) is read from, not the selected source."""
    from ouroboros.body_candidate import serving_repo_dir_for
    from ouroboros.workspace_copies import same_directory

    metadata = getattr(ctx, "task_metadata", None)
    source, _mode, _parent, error = _child_workspace(ctx, metadata if isinstance(metadata, dict) else {}, params)
    copies = not error and (not source or same_directory(source, serving_repo_dir_for(ctx)))
    if copies and str(params.get("workspace_root") or "").strip():
        params["workspace_root"] = source
    return copies


_EXECUTION_SPENT = ("⚠️ TASK_LIFETIME_EXHAUSTED (schedule_subagent): this task's execution budget is spent; "
                    "no child was scheduled. Finalize with what you have.")


def _inherited_execution_allowance(ctx: ToolContext) -> Any:
    """#939: a child of an explicitly bounded task gets the parent's remaining execution
    allowance as its own budget (its queue wait excluded), never a fresh one."""
    from ouroboros.model_wait import explicit_execution_window_remaining

    return explicit_execution_window_remaining(ctx)


def _schedule_resource_intent(ctx: ToolContext, metadata: Dict[str, Any], workspace_root: str,
                              parent_workspace: Optional[dict] = None, project_id: str = "") -> Dict[str, Any]:
    """Resolve the requested child's resource scope once, before its requested row is persisted. A folder given is
    the child's own choice; a real folderless scratch (``folderless_scratch_dir``, which a place's own work never
    has) makes the child folderless. Otherwise work acting for a place (its turn, root, follow-up or helper;
    ``presence_caller_binding``) writes no intent of its own beyond an explicit one it carries (a folder, none or
    the system repository): its child keeps the place's binding, capabilities and default, never an inherited room
    default or a system repository nothing chose, wherever its parent's room has moved. For other work an inherited
    room default names the child's own room (``project_id``, ``_child_project``) or none; a child inheriting the
    folder of a parent at work in the system repository by default (``capture_parent_workspace``) keeps it by name,
    since a move of its room since admits the child there, whose own default would be its scratch."""
    if workspace_root:
        return {"kind": "explicit_resource", "root": workspace_root}
    if folderless_scratch_dir(ctx) is not None:
        return {"kind": "explicit_none"}
    inherited = dict(metadata.get("resource_intent") or {})
    if presence_caller_binding(ctx) is not None:  # an explicit choice it carries, of any kind but a room default
        return inherited if inherited.get("kind") in {"explicit_resource", "explicit_none", "system_repo"} else {}
    if inherited.get("kind") == "room_default" and inherited.get("project_id") != project_id:
        inherited = {"kind": "room_default", "project_id": project_id} if project_id else {}
    return inherited or ({"kind": "system_repo"} if (parent_workspace or {}).get("source") == "system_repo" else {})


def _route_refusal(fields: Dict[str, Any], route: Dict[str, Any], access: str | None) -> tuple[str, str]:
    """Report all incompatibilities known only after row selection; a single problem keeps its own code."""
    if route.get("kind") == "agent_session":
        return (readonly_placement_refusal(fields, "access='readonly'") if access == "readonly" else ""), ""
    found = [(code, problem) for wanted, code, problem in (
        (fields.get("delegated_mode"), "delegated_mode_unsupported",
         "mode requires an agent_session row; API children keep their ordinary task execution."),
        ("attachment_paths" in fields or "attachment_import" in fields, "attachment_paths_unsupported",
         "engine document attachment needs an agent_session row; API children read inherited inputs through "
         "read_file(root='artifact_store'). Omit attachment_paths."),
        (fields.get("directory_strategy") == "copy" or fields.get("workspace") == "in_place", "",
         "directory_strategy=copy is unsupported for native/API children, which use shared files directly; select an "
         "agent_session actor for copy or workspace=in_place."),
    ) if wanted]
    if len(found) == 1:
        code, problem = found[0]
        return (f"⚠️ {code}: {problem}" if code else SCHEDULE_REFUSAL + problem), code
    return (one_refusal([f"{code}: {problem}" if code else problem for code, problem in found]) if found else "",
            ",".join(code for code, _problem in found if code))


def _apply_route_checks(ctx: ToolContext, fields: Dict[str, Any], configured_subagent: Dict[str, Any]):
    """Check the selected row and caller options; return any refusal with its domain reason and host class."""
    from ouroboros.persistent_reasoning import scheduled_row_refusal

    route = configured_subagent.get("route") if isinstance(configured_subagent.get("route"), dict) else {}
    route_refusal, route_reason = scheduled_row_refusal(fields, configured_subagent)
    if route_refusal:
        return route, configured_subagent, route_refusal, route_reason, refusal_host_code(route_reason)
    route_refusal, route_reason = _route_refusal(fields, route, configured_subagent.get("access"))
    if route_refusal:
        return route, configured_subagent, route_refusal, route_reason, "TOOL_ARG_ERROR"
    if "route_options" in fields:
        from ouroboros.tools.control_route_options import attach_subagent_route_options

        configured_subagent, ro_err = attach_subagent_route_options(ctx, fields, route, configured_subagent)
        if ro_err:
            return route, configured_subagent, ro_err, "invalid_route_options", "TOOL_ARG_ERROR"
    return route, configured_subagent, "", "", ""


def _story_floor_intent(ctx: ToolContext, fields: Dict[str, Any], *, session: bool) -> Dict[str, Any]:
    """``{"story_floor": …}``: the level I hold my story at now, the start of a default API child (owner, 6 Dec
    2026; ``memory_floor.story_floor_of``), decided here alone: the schedule receipt reads what this carried. Nothing for
    a session row's nanny (its view holds no story), a declared child (no story) or a ``memory_view`` the view takes
    that names the story (true starts it whole, false leaves it out), nor where I hold my story whole: that child's own
    start fits it, as before. A ``memory_view`` the view refuses leaves the child its role default (``view_spec_for_task``),
    whose story starts at my level as a default child's does."""
    from ouroboros.memory_view import _explicit_problem  # D07->D03 is lazy-only

    view = fields.get("memory_view")
    named = isinstance(view, dict) and "story" in view and not _explicit_problem(view)  # my own choice of its story
    if session or named or fields.get("input_sources") == "declared":
        return {}
    from ouroboros.memory_floor import story_floor_of  # D07->D03 is lazy-only

    floor = story_floor_of(getattr(ctx, "context_fit_plan", None), getattr(ctx, "active_context_mode", None))
    return {"story_floor": floor} if floor else {}


def _attachment_copy_origin(ctx: ToolContext, *, session: bool) -> dict:
    """Freeze the copy decision before staging. The first live room view can already contain later mail."""
    from ouroboros.owner_words import FIELD, ROOM_FIELD

    words = governing_words_for_schedule(ctx, session=True)
    words["inherited_attachment_rows"] = sorted({
        row["row_sha256"] for key in (FIELD, ROOM_FIELD) for row in words.get(key, ())
        if row.get("attachments") and row.get("row_sha256")
    })
    if not session:
        words.pop(ROOM_FIELD, None)  # API helpers still read their own room at start
    return words


def _scheduled_owner_origin(ctx: ToolContext, child_contract: Dict[str, Any], *, session: bool, words=None) -> Dict[str, Any]:
    """Carry the governing words and freeze visible Reply sources for a session order separately."""
    origin = {
        **(words if words is not None else governing_words_for_schedule(ctx, session=session)),
        **declared_words_fact(child_contract),
        TYPED_STAMPS_FACT: True,
        FORM_AUTHORSHIP_FACT: True,
        WORK_ORDER_PROJECTION: True,
    }
    if session:
        from ouroboros.reply_source import capture_work_order_reply_views, held_reply_roots
        from ouroboros.subagent_work_order import work_order_owner_rows

        if carried := work_order_owner_rows({**origin, "task_contract": child_contract}):
            origin.update(capture_work_order_reply_views(carried[0], canonical_data_root(ctx), held_reply_roots(ctx)))
    return origin


def _schedule_task(ctx: ToolContext, internal: Dict[str, Any] | None = None, /, **params: Any) -> str:
    allowed_params = schedule_subagent_param_names() | HIDDEN_LEGACY_SCHEDULE_PARAMS
    unsupported = sorted(str(key) for key in params if key not in allowed_params)
    internal = dict(internal or {})
    if set(internal) - _INTERNAL_SCHEDULE_OPTIONS:
        raise TypeError(f"_schedule_task: unknown internal scheduling option(s): "
                        f"{sorted(set(internal) - _INTERNAL_SCHEDULE_OPTIONS)}")
    fields, arg_error = _validated_schedule_fields(params, ctx=ctx, unsupported=unsupported)
    if arg_error:
        return _publish_scheduling_refusal(
            ctx, "error", "TOOL_ARG_ERROR", arg_error, reason=fields.get("reason", ""))
    objective = fields["objective"]
    expected_output = fields["expected_output"]
    role = fields["role"]
    context = fields["context"]
    constraints = fields["constraints"]
    memory_mode = fields["memory_mode"]
    metadata = getattr(ctx, "task_metadata", {}) if isinstance(getattr(ctx, "task_metadata", {}), dict) else {}
    execution_left = _inherited_execution_allowance(ctx)
    if execution_left is not None and execution_left <= 0:
        return _publish_scheduling_refusal(ctx, "error", "TOOL_ERROR", _EXECUTION_SPENT, reason="task_lifetime_exhausted")
    current_task_id = str(getattr(ctx, "task_id", "") or "")
    budget_drive_root = str(metadata.get("budget_drive_root") or getattr(ctx, "budget_drive_root", "") or ctx.drive_root)
    status_drive_root = Path(budget_drive_root)
    parent_project_id, refusal, acting = _child_project(ctx, metadata, current_task_id, status_drive_root)
    if refusal:
        return refusal
    try:
        from ouroboros.supervisor_route import capture_cognitive_route, work_effort, work_tier

        _require_room_subagents()
        settings = runtime_subagent_settings(settings_reader=_ctl().load_settings)
        configured_subagent, legacy_selection = select_subagent_snapshot(
            settings, work_tier=work_tier(acting, settings),
            subagent_id=str(params.get("subagent_id") or ""), access=params.get("access"),
            legacy_model_lane=params.get("model_lane"),
            legacy_executor=params.get("executor"),
            legacy_model_lane_supplied="model_lane" in params,
            legacy_executor_supplied="executor" in params,
        )
        from ouroboros.delegate_start_claims import computer_candidate, confirm_computer

        try:
            configured_subagent, computer_label = computer_candidate(ctx, configured_subagent, params)
        except ValueError as exc:
            return _computer_schedule_refusal(ctx, exc)
        parent_cognitive_route = capture_cognitive_route(
            acting, configured_subagent, settings, **({"supervisor": params["supervisor"]} if "supervisor" in params else {}))
        if level := work_effort(acting):  # an Auto leaf's start at dispatch, whichever supervisor cognition it gets
            configured_subagent = {**configured_subagent, "work_effort": level}
    except SubagentSelectionError as exc:
        return _publish_scheduling_refusal(ctx, "error", "TOOL_ARG_ERROR", f"⚠️ {exc.code}: {exc.detail}", reason=exc.code)
    route, configured_subagent, route_refusal, route_reason, route_code = _apply_route_checks(ctx, fields, configured_subagent)
    if route_refusal:
        return _publish_scheduling_refusal(ctx, "error", route_code, route_refusal, reason=route_reason)
    requested_model_lane = "auto"  # bounded historical projection only
    requested_executor = "harness" if route.get("kind") == "agent_session" else "native"
    current_depth, depth_error = _context_task_depth(ctx)
    if depth_error:
        return f"⚠️ TOOL_ERROR (schedule_subagent): invalid_task_depth: {depth_error}"
    new_depth = current_depth + 1
    parent_contract = fields["parent_contract"]
    max_depth = admitted_depth_cap(parent_contract, get_max_subagent_depth())
    if new_depth > max_depth:
        return record_depth_limit_refusal(
            ctx, fields, params, configured_subagent,
            current_depth=current_depth, new_depth=new_depth, max_depth=max_depth,
        )

    parent_task_id = str(current_task_id or metadata.get("parent_task_id") or "").strip()
    root_task_id_seed = str(metadata.get("root_task_id") or current_task_id or "").strip()
    session_id = str(metadata.get("session_id") or "")
    # Absence stays absence: this stamps the child's address, and 0 is a real
    # destination now rather than a synonym for "unset".
    current_chat_id = _schedule_parent_chat(ctx)
    # Only the root authors this fact; a legacy child's local fallback is not it.
    root_cost_ceiling_usd = (getattr(getattr(ctx, "_cost_ceiling", None), "ceiling_usd", None)
                            if root_task_id_seed == current_task_id else metadata.get("root_cost_ceiling_usd"))
    if refusal := schedule_delegation_refusal(parent_contract, status_drive_root, parent_task_id):
        return refusal
    workspace_root, workspace_mode, parent_workspace, folder_error = _child_workspace(ctx, metadata, params)
    if folder_error:
        return folder_error
    try:
        write_root = _mapped_param_write_root(ctx, params) if computer_label else ""
        choice = confirm_computer(ctx, configured_subagent, computer_label, door="schedule_subagent", args=params,
                                  geometry=(workspace_root, workspace_mode, str(Path(write_root).resolve()) if write_root else ""))
    except ValueError as exc:
        return _computer_schedule_refusal(ctx, exc)
    tid = new_task_id()
    requested_surface = str(params.get("write_surface") or "").strip().lower()
    # The explicit read-only alias selects the same authority as omission.
    if requested_surface == "read_only":
        requested_surface = ""
    from ouroboros.delegate_directory import git_directory_options_refusal
    if requested_surface and (error := git_directory_options_refusal(
            _mapped_param_write_root(ctx, params) or workspace_root or system_repo_dir_for(ctx),
            fields.get("directory_strategy"), fields.get("scope_paths"),
            git_workspace=requested_surface in {"self_worktree", "genesis"})):
        return _publish_scheduling_refusal(ctx, "error", "TOOL_ARG_ERROR", f"⚠️ TOOL_ARG_ERROR (schedule_subagent): {error}")
    if requested_surface:
        from ouroboros.presence_authority import presence_ceiling_allows_delegated_surface

        if not presence_ceiling_allows_delegated_surface(ctx, requested_surface, workspace_root):
            return (
                "⚠️ PRESENCE_DELEGATION_BLOCKED: mutative delegation requires an exact "
                "selected write root for this surface in the inherited capability ceiling."
            )
    resource_intent = _schedule_resource_intent(ctx, metadata, workspace_root, parent_workspace, parent_project_id)
    session = requested_executor == "harness"
    named = (fields, (tid, status_drive_root, resource_intent), session)
    effective_write_root, caller_profile, task_constraint = _child_constraint(
        ctx, params, requested_surface, (workspace_root, workspace_mode), metadata, named)
    if isinstance(task_constraint, str):
        return task_constraint
    from ouroboros.tool_access import subagent_profile_satisfies

    required_caps, cap_error = normalize_required_capabilities(params.get("required_capabilities"))
    if cap_error:
        return _publish_scheduling_refusal(ctx, "error", "TOOL_ARG_ERROR", f"⚠️ TOOL_ARG_ERROR (schedule_subagent): {cap_error}")
    selected_profile = profile_from_task_constraint(task_constraint)
    ok, missing_caps = subagent_profile_satisfies(selected_profile, required_caps)
    if not ok:
        # An argument error: both inputs and the remedy are THIS call's arguments.
        return _publish_scheduling_refusal(ctx, "error", "TOOL_ARG_ERROR", _capability_mismatch_message(selected_profile, missing_caps))
    allowed_resources = normalize_allowed_resources(
        (parent_contract.get("allowed_resources") if isinstance(parent_contract, dict) else {})
        or metadata.get("allowed_resources")
        or {}
    )
    executor_ref = _resolve_executor_ref(ctx)
    # Dispatch resolves the exact actor later; scheduling records requested intent.
    created_at = utc_now_iso()
    root_task_id = root_task_id_seed or tid
    child_drive, _drive_err = _prepare_child_drive(
        tid, status_drive_root, memory_mode, parent_project_id)
    if _drive_err:
        return _publish_scheduling_refusal(ctx, "error", "TOOL_ERROR", _drive_err)
    child_attachment_authority, attachment_error = ({"attachment_manifest": []}, "")
    inherited_paths = fields.get("inherited_attachment_paths")
    words = _attachment_copy_origin(ctx, session=session) if inherited_paths is not None else None
    input_error = _prepare_child_input_files(ctx, fields, tid, workspace_root, child_drive, resource_intent,
                                            parent_project_id)
    if not input_error and inherited_paths != [] and (fields.get("input_sources") != "declared" or fields.get("attachment_paths")):
        child_attachment_authority, attachment_error = _materialize_child_attachment_manifest(
            parent_contract, child_drive or status_drive_root, tid, owner_drive=Path(ctx.drive_root),
            owner_task_id=parent_task_id, custody_drive=canonical_data_root(ctx), selected=fields.get("attachment_paths"),
            declared=fields.get("input_sources") == "declared", inherited_paths=inherited_paths)
    if attachment_error or input_error:
        shutil.rmtree(task_state_dir(status_drive_root, tid), ignore_errors=True)
        return f"⚠️ SUBTASK_ATTACHMENT_ERROR: {attachment_error}" if attachment_error else input_error

    # C3.1: propagate and narrow the parent's typed delegation intent.
    child_delegation_budget = child_budget_for_schedule(
        parent_contract,
        current_depth=current_depth, new_depth=new_depth, max_depth=max_depth,
        may_mutate=delegation_may_mutate(fields["may_mutate"], caller_profile), may_fan_out=params.get("may_fan_out", True),
        max_children=params.get("max_children", 0),
        intent_note=params.get("delegation_intent", ""),
        requested_depth=params.get("requested_depth", 0),
    )
    child_contract = _build_child_subagent_contract({
        "tid": tid, "objective": objective, "expected_output": expected_output, "constraints": constraints,
        "workspace_root": workspace_root, "workspace_mode": workspace_mode, "parent_project_id": parent_project_id,
        "allowed_resources": allowed_resources, "parent_contract": parent_contract,
        "parent_task_id": parent_task_id, "root_task_id": root_task_id, "session_id": session_id,
        "child_delegation_budget": child_delegation_budget, "deadline_at": str(fields["deadline_at"] or ""),
        "acceptance_claims": fields["acceptance_claims"], "resource_policy": fields["resource_policy"],
        "context": context,
        "inherited_attachment_paths": inherited_paths,
        **({"input_sources": fields["input_sources"]} if "input_sources" in fields else {}),
        **child_attachment_authority,
    })
    # Requested-status carries intent; derived dispatch fields stay empty until dispatch.
    envelope = build_subagent_envelope(
        task_id=tid, parent_task_id=parent_task_id, root_task_id=root_task_id,
        depth=new_depth, role=role, requested_lane=requested_model_lane, executor=requested_executor,
        status=STATUS_REQUESTED,
    )
    intent_fields = {
        "model_lane": requested_model_lane,
        "requested_model_lane": requested_model_lane,
        "parent_model_lane": str(metadata.get("effective_model_lane") or ""),
        "requested_executor": requested_executor,
        # The parent's effort REQUEST (``""`` = none); dispatch decides the level inside the
        # owner's range and records the fact beside it (``SubagentDispatch.effort_fact``).
        "requested_effort": fields["requested_effort"],
        "configured_subagent": configured_subagent,
        "parent_cognitive_route": parent_cognitive_route,
        **{key: fields[key] for key in ("directory_strategy", "scope_paths", "delegated_mode", "workspace",
                                        "attachment_paths", "attachment_import", "document_import_intent",
                                        "prepared_input_files", "memory_view", "knowledge_notes", "persistent") if key in fields},
        **_story_floor_intent(ctx, fields, session=session),
        **({ORIGINAL_INPUTS_FACT: True} if fields.get("prepared_input_files") else {}),
        "resource_intent": resource_intent,
    }
    owner_origin = _scheduled_owner_origin(ctx, child_contract, session=session, words=words)
    from ouroboros.held_notes import carried_situation  # my situation names, by value, where the install records claims

    held_origin, held_note = carried_situation(ctx, canonical_data_root(ctx), declared=bool(declared_words_fact(child_contract)))
    child_facts = {
        **({"execution_timeout_sec": execution_left} if execution_left is not None else {}),
        "objective": objective,
        "expected_output": expected_output,
        "constraints": constraints,
        "role": role,
        "root_task_id": root_task_id,
        "session_id": session_id,
        "actor_id": f"subagent:{role}",
        "delegation_role": "subagent",
        "memory_mode": memory_mode,
        "project_id": parent_project_id,
        "budget_drive_root": budget_drive_root,
        "root_cost_ceiling_usd": root_cost_ceiling_usd,
        "task_constraint": task_constraint,
        "parent_workspace": parent_workspace,
        "task_contract": child_contract,
        "allowed_resources": allowed_resources,
        "required_capabilities": required_caps,
        **intent_fields,
        **owner_origin,
        "subagent_envelope": envelope,
    }
    evt = {
        **child_facts,
        "type": "schedule_subagent",
        "description": objective,
        "task_id": tid,
        "depth": new_depth,
        "ts": utc_now_iso(),
        "write_surface": requested_surface,
        "resource_intent": resource_intent,
        "origin_metadata": {**consciousness_origin_metadata({**metadata, "task_id": str(getattr(ctx, "task_id", "") or "")}), **owner_origin, **held_origin,
                            **({"evolution_root_task_id": metadata.get("evolution_root_task_id") or root_task_id}
                               if metadata.get("evolution_root_task_id") or metadata.get("evolution_transaction") else {})},  # tree origin: consciousness label/level + owner words
        **presence_binding_authority_metadata(metadata, task_contract=getattr(ctx, "task_contract", None)),  # never speaker
    }
    _populate_subagent_event_extras(
        evt, current_chat_id=current_chat_id, child_drive=child_drive,
        workspace_root=workspace_root, workspace_mode=workspace_mode,
        executor_ref=executor_ref, context=context, parent_task_id=parent_task_id,
    )
    if choice and (refusal := _consume_child_computer(ctx, choice, tid, child_drive)):
        return refusal
    try:
        write_task_result(
            status_drive_root,
            tid,
            STATUS_REQUESTED,
            created_at=created_at,
            requested_by=_request_origin(ctx),
            parent_task_id=parent_task_id or None,
            description=objective,
            context=context,
            workspace_root=workspace_root,
            workspace_mode=workspace_mode,
            executor_ref=executor_ref,
            chat_id=current_chat_id,
            drive_root=str(child_drive) if child_drive is not None else "",
            child_drive_root=str(child_drive) if child_drive is not None else "",
            **child_facts,
            # the call's access request, kept for its result's receipt line, outside its work order and event
            requested_access=params.get("access"),
            result="Subagent request queued. Awaiting supervisor acceptance.",
        )
    except Exception:
        log.warning("Failed to persist requested task status for %s", tid, exc_info=True)
        try:
            from ouroboros.task_store import delete_document
            delete_document(status_drive_root, tid)
        except Exception:
            pass
        if child_drive is not None:
            shutil.rmtree(child_drive, ignore_errors=True)
        return _publish_scheduling_refusal(ctx, "error", "TOOL_ERROR", f"⚠️ SUBTASK_STATUS_ERROR: failed to persist requested status for {tid}; subagent was not scheduled.")

    return _finalize_schedule_emission(ctx, {
        **intent_fields,  # as the child carries them, the level of my story among them: what the receipt reads
        "task_ids": [tid],
        "objective": objective,
        "role": role,
        "depth": new_depth,
        "parent_task_id": parent_task_id,
        "root_task_id": root_task_id_seed or current_task_id,
        "emitted_modes": [_emit_control_event(ctx, evt)],
        "write_surface": requested_surface,
        **{"workspace_root": workspace_root, "workspace_mode": workspace_mode,
           "place_bound": PRESENCE_BINDING_AUTHORITY_KEY in evt},
        "legacy_selection": legacy_selection,
        "requested_access": params.get("access"),
        "input_files": fields.get("prepared_input_files"), "held_note": held_note,
        "owner_task": {**owner_origin, "task_contract": child_contract},
        "knowledge_notes_feedback": fields.get("knowledge_notes_feedback"),
        **{"expected_output": expected_output, "context": context, "constraints": constraints},
        "write_root": (task_constraint.get("write_root") or "", "caller" if str(params.get("write_root") or "").strip()
                       else "host-minted coop tree" if str(effective_write_root or "").strip() else "parent workspace"),
    })


def _computer_schedule_refusal(ctx, exc):
    code = getattr(exc, "code", "computer_invalid")
    return _publish_scheduling_refusal(ctx, "error", "TOOL_ARG_ERROR", f"⚠️ {code}: {exc}", reason=code)


def _consume_child_computer(ctx, choice, tid, child_drive):
    from ouroboros.delegate_start_claims import ComputerRefusal

    try:
        choice.consume(tid)
    except ComputerRefusal as exc:
        if child_drive is not None:  # only this provisional child; no requested status or event was written
            shutil.rmtree(child_drive, ignore_errors=True)
        return _computer_schedule_refusal(ctx, exc)
    return ""


def _child_constraint(ctx, params, requested_surface, workspace, metadata, named):
    """The child's write root, the caller's profile and the child's constraint, or a refusal in its place, once the
    child's named notes are checked where its folder exists now (``_prepare_child_named_notes``).

    FR2: a flat parent requesting external_workspace with no write_root builds cooperatively in ONE host-minted
    shared tree. The caller's own check of the notes comes first, so a refused choice creates no tree; the child's
    check in a fresh tree comes before the tree is registered (``ensure_cooperative_shared_root``)."""
    fields, child, session = named
    workspace_root, workspace_mode = workspace
    from ouroboros.workspace_executor_paths import (
        docker_acting_target_refusal,
        map_executor_backend_folder,
        normalize_executor_ref,
    )

    try:
        raw_executor = _resolve_executor_ref(ctx)
        executor = normalize_executor_ref(raw_executor) if raw_executor else None
        mapped_write_root = map_executor_backend_folder(executor, params.get("write_root", ""))
    except Exception as exc:
        return "", "", _publish_scheduling_refusal(
            ctx, "error", "TOOL_ERROR",
            f"⚠️ TOOL_ERROR (schedule_subagent): invalid executor_ref or write_root: {exc}",
            reason="invalid_executor_ref",
        )
    if requested_surface:
        candidate_root = (mapped_write_root or workspace_root) if requested_surface == "external_workspace" else ""
        if refusal := docker_acting_target_refusal(executor, surface=requested_surface, write_root=candidate_root):
            return "", "", _publish_scheduling_refusal(
                ctx, "error", "TOOL_ARG_ERROR",
                f"⚠️ TOOL_ARG_ERROR (schedule_subagent): {refusal}",
                reason="executor_surface_unmapped",
            )
    in_tree = {}  # the constraint a shared tree's own check settled, so it is not checked twice

    def constraint(root, readonly=False):
        return _select_subagent_constraint(
            requested_surface, root, params.get("protected_paths_grant", False), params.get("external_tool_grants"),
            workspace_root, caller_readonly=readonly, ctx=ctx)

    def checked(selected):
        return selected if isinstance(selected, str) else _prepare_child_named_notes(
            ctx, fields, child, (workspace_root, workspace_mode, selected), session=session) or selected

    def admit(root):  # under the shared tree's lock: "" asks before any tree exists, a root asks in it
        if not root:
            return _prepare_child_named_notes(ctx, fields, child, None, session=session)
        in_tree["constraint"] = selected = checked(constraint(root))
        return selected if isinstance(selected, str) else ""

    root, profile, error = resolve_cooperative_write_root(
        ctx, requested_surface, mapped_write_root, workspace_root, metadata,
        admit=admit if "named_note_selection" in fields else None)
    if error or "constraint" in in_tree:
        return root, profile, error or in_tree["constraint"]
    return root, profile, checked(constraint(root, profile == "local_readonly_subagent"))


def _prepare_child_named_notes(ctx, fields, child, geometry, *, session):
    """Bind only addresses at scheduling; "" or the published refusal.

    Checked here: the caller's read of each whole current note (for a session, its hand-on too) and, given
    ``geometry`` (root, mode, constraint) of a folder that exists now, the child's. An isolated copy or a new
    repository exists only at admission, which checks the child there
    (``events_subagent_admission._named_notes_admission_refusal``); a session's start checks its worker again."""
    from ouroboros.delegate_readonly_inputs import receiving_reader
    from ouroboros.subagent_work_order import NamedNoteError, resolve_named_notes

    if "named_note_selection" not in fields:
        return ""
    selection = fields["named_note_selection"]
    child_task_id, status_drive_root, resource_intent = child
    root, mode, constraint = geometry or ("", "", {})
    try:
        if constraint.get("surface") == "external_workspace":  # the shared folder it writes, resolved
            root, mode = str(Path(constraint["write_root"]).expanduser()), "external_workspace"
        recipient = receiving_reader(ctx, fields["resource_policy"], workspace_root=root, workspace_mode=mode,
                                     task_constraint=constraint, child_task_id=child_task_id, resource_intent=resource_intent,
                                     child_drive=task_state_dir(status_drive_root, child_task_id) / "data") if (
            selection[0] and geometry and constraint.get("surface") not in {"self_worktree", "genesis"}) else None
    except (OSError, ValueError, RuntimeError) as exc:
        return _publish_scheduling_refusal(ctx, "error", "TOOL_ARG_ERROR", one_refusal([
            f"knowledge_note_unresolved: the child's reader could not be bound ({type(exc).__name__}). The child was not queued"
        ]), reason="knowledge_note_unresolved")
    try:  # each check gets its own copy of the argument notes: a shared tree's two checks say a repeat once
        fields["knowledge_notes"], fields["knowledge_notes_feedback"] = resolve_named_notes(
            ctx, (selection[0], list(selection[1])), recipient=recipient, session=session)
    except NamedNoteError as exc:
        text = one_refusal([f"{exc.code}: {exc.detail}. The child was not queued"])
        return _publish_scheduling_refusal(ctx, "error", "TOOL_ARG_ERROR", text, reason=exc.code)
    return ""


def _prepare_child_input_files(ctx: ToolContext, fields: Dict[str, Any], child_task_id: str,
                               workspace_root: str, child_drive: Optional[Path], resource_intent: Dict[str, Any],
                               project_id: str) -> str:
    """Check and retain the child's ``input_files`` before it is queued; "" or the published refusal.

    The caller's read authority and the child's read-only limits under its own resource
    policy must both admit each file; the receipt rides ``fields['prepared_input_files']``."""
    if fields.get("input_files") is None:
        return ""
    from ouroboros.delegate_readonly_inputs import InputSelectionError, schedule_selected_inputs
    from ouroboros.delegate_shared import refusal_host_code
    from ouroboros.tools.tool_result import TOOL_CODE_SPECS

    try:
        fields["prepared_input_files"] = schedule_selected_inputs(
            ctx, fields["input_files"], child_task_id, fields.get("resource_policy"),
            workspace_root=workspace_root, child_drive=child_drive,
            resource_intent=resource_intent, project_id=project_id) if fields["input_files"] else []
        return ""
    except InputSelectionError as exc:
        text, reason = (f"⚠️ {exc.code}: {exc.detail} The child was not queued. "
                        f"input_files: {json.dumps(exc.results, ensure_ascii=False)}"), exc.code
    except (OSError, ValueError) as exc:
        text, reason = f"⚠️ input_files_unavailable: {type(exc).__name__}: {exc} The child was not queued.", "input_files_unavailable"
    code = refusal_host_code(reason)
    return _publish_scheduling_refusal(ctx, TOOL_CODE_SPECS[code].status, code, text, reason=reason)


def _context_task_depth(ctx: ToolContext) -> tuple[int, str]:
    try:
        return parse_task_depth(getattr(ctx, "task_depth", 0), default=0), ""
    except (TypeError, ValueError) as exc:
        return 0, str(exc)


def _materialize_child_attachment_manifest(
    parent_contract: Dict[str, Any], target_root: Path, task_id: str,
    *, owner_drive: Optional[Path] = None, owner_task_id: str = "", custody_drive: Optional[Path] = None,
    selected: Optional[list] = None, declared: bool = False, inherited_paths: Optional[list] = None,
) -> tuple[dict, str]:
    """Copy inherited task inputs into the child's own artifact store.

    ``selected`` (``attachment_paths``) must name staged, non-image inputs of the owner; a
    ``declared`` child receives only those, its declared material (the caller copies nothing
    for a declared child without a selection). Each copy carries the owner's ready document
    imports (``engine_imports``), so the child reuses those resourceIds.
    """

    from ouroboros.artifacts import materialize_inherited_attachment_manifest, remove_staged_attachments
    from ouroboros.delegate_documents import DocumentSelectionError, carry_owner_receipts, retained_inputs, select_inputs

    copied = []
    try:
        if parent_contract.get("attachment_manifest_ref") and (owner_drive is None or not owner_task_id):
            return {}, "attachment manifest source owner is unavailable"
        if inherited_paths is not None:
            inherited = select_inputs(retained_inputs(owner_drive, owner_task_id, parent_contract),
                                      inherited_paths, allow_images=True)
        else:
            inherited = resolve_attachment_manifest(owner_drive, owner_task_id, parent_contract)
            if owner_drive is not None and owner_task_id:
                from ouroboros.owner_mailbox import owner_attachment_manifest

                inherited.extend(owner_attachment_manifest(owner_drive, owner_task_id))
        if selected:
            chosen = {row["relpath"] for row in select_inputs(inherited, selected)}
            if declared:
                inherited = [row for row in inherited if row.get("status") == "staged" and row.get("relpath") in chosen]
        if custody_drive is not None and owner_task_id:
            carry_owner_receipts(custody_drive, owner_task_id, inherited)
        copied, error = materialize_inherited_attachment_manifest(inherited, target_root, task_id)
        if error:
            return {}, error
        required_paths = set(inherited_paths or ()) | set(selected or ())
        if missing := required_paths - {row["relpath"] for row in copied if row.get("status") == "staged"}:
            raise ValueError(f"selected attachment paths changed during copying: {sorted(missing)!r}")
        return attachment_manifest_projection(target_root, task_id, copied), ""
    except DocumentSelectionError as exc:
        return {}, f"{exc.code}: {exc.detail}"
    except (OSError, ValueError, TypeError) as exc:
        remove_staged_attachments(copied)
        return {}, f"{type(exc).__name__}: {exc}"


def maybe_emit_delegated_run_fanout(ctx: ToolContext, *, run_id: str, route_id: str,
                                    objective: str, durable: bool) -> None:
    """swarm_fanout for a delegated harness run, only under host-attested Swarm intent.

    A root records its room choice at admission as the typed metadata fact
    ``subagents_mode == "swarm"`` — the gate reads exactly that admission fact,
    never keywords or prompt text (P5). Only such a hosting task folds its
    delegate_start into swarm telemetry; an ordinary delegated run on a task that
    never asked for a swarm emits nothing. The event reuses the exact existing
    ``swarm_fanout`` wave shape (``requested_count=1``, ``role="delegated_run"``,
    requested lane = the selected session route) and means STARTED/REQUESTED, not
    completed. An uncustodied start (``durable=False``) is not attested and emits
    nothing. Telemetry must never break a start that already succeeded, so
    failures stay logged, never raised.
    """
    metadata = getattr(ctx, "task_metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    if not durable or metadata.get("subagents_mode") != "swarm":
        return
    task_id = str(getattr(ctx, "task_id", "") or "")
    try:
        depth = int(getattr(ctx, "task_depth", 0) or 0) + 1
    except (TypeError, ValueError):
        depth = 1
    try:
        _emit_swarm_fanout(
            ctx,
            parent_task_id=task_id,
            root_task_id=str(metadata.get("root_task_id") or task_id),
            depth=depth,
            task_group_id="",
            task_ids=[str(run_id or "")],
            role="delegated_run",
            requested_model_lane=str(route_id or ""),
            objective=str(objective or ""),
            emitted_live=True,
        )
    except Exception:
        log.debug("Failed to emit delegated-run swarm_fanout telemetry", exc_info=True)


# ``title`` is no former field: it reaches the handler so its one refusal can name the call that works.
HIDDEN_LEGACY_SCHEDULE_PARAMS: frozenset[str] = frozenset({"model_lane", "executor", "title"})
