"""Nanny tools: run a subagent's cognition on an already-paid subscription session.

An ordinary nanny supervises independently custodied subscription leaves. Starts,
waits, cancellation, live interactions and terminal plan answers share this tool
family. Host-derived authority and explicit per-capture integration stay separate
from the harness's claims; a plan may implement only by its recorded starter.

Custody: the daemon token never leaves ``gateways.claudexor``; nothing here puts it in
a ToolContext, a child environment, or a harness sandbox. WHICH run belongs to WHICH
task is decided by ``ouroboros.delegate_custody`` against the durable event log, not by
a dict this process happens to still hold.
"""

from __future__ import annotations

from contextlib import ExitStack

from ouroboros.owner_pause import run_operation, OwnerPauseRefused
from ouroboros.delegate_resume import BUSY as START_BUSY, UNREADABLE as START_UNREADABLE, checked_start, close_sent_refusal, close_unsent_start, StartHeld

import datetime as _dt
import functools
import json
import logging
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, NamedTuple

from ouroboros import delegate_custody as custody
from ouroboros import delegate_progress as progress
from ouroboros.delegate_custody import RunCustody as _RunCustody
from ouroboros.configured_subagents import SESSION_ACCESS_PROFILES, SESSION_ACCESS_LOWERING
from ouroboros.tool_capabilities import tool_result_limit
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.tool_result import ToolResult, _replace_tool_result
from ouroboros.subagent_work_order import (  # noqa: F401 - compatibility re-export
    assignment_instructions as _assignment_instructions,
    host_instructions as _host_instructions,
    session_design_navigation,
    start_assignment, start_owner_evidence,
)
from ouroboros.subagent_work_order import (
    bind_continuation_memory, in_place_scratch, knowledge_notes_parameter, prepare_start_prompt, session_host, session_service_directories,
)
from ouroboros.delegate_source_coverage import (
    add_terminal_source_verification,  # noqa: F401  (leaf reads it through _delegate() at call time)
    prepare_work_order_start_binding,
    record_started_custody,
)
from ouroboros.delegate_reply import REPLY_TO_SCHEMA
from ouroboros.subagent_route_health import check_start_route
from ouroboros.delegate_supervision import delegate_wait_entry as _delegate_wait_entry
from ouroboros.delegate_start_instructions import (
    start_copy_binding,
)
from ouroboros.subagent_runtime import (  # noqa: F401 - shared primitive re-export
    delegate_start_entry as _delegate_start_entry,
    exact_start,
)
from ouroboros.remote_placement import computer_request_parameters
from ouroboros.subagent_runtime import prepare_delegate_start_actor
from ouroboros.subagent_history import session_request_facts
# Re-exports (F401): clusters the size gate moved into their own modules stay importable on THIS surface as the
# same objects (`_READ_COVERAGE` and `_REPORTED_INTERACTIONS` included): sibling code, the wait loop, the tests,
# monkeypatch targets and the convergence census name them here. An extracted module never imports this facade
# back, so the refusal/emit/ownership helpers live in the neutral leaf `delegate_shared` (delegate_interactions
# needs them), and `_fail` is imported only from there, never from `delegate_integration` (which imports it too).
from ouroboros.delegate_output import (  # noqa: F401 - the staged-output and read-receipt cluster
    _ARTIFACT_SUBDIR,
    _BULK_FIELDS,
    _PAYLOAD_ENVELOPE_HEADROOM,
    _PREVIEW_PREFIX_SLACK,
    _PREVIEW_STEPS,
    _READ_COVERAGE,
    _READ_COVERAGE_MAX_KEYS,
    _STRUCTURED_FIELDS,
    _covered_whole,
    _preview_payload,
    _resolve_full_primary_output,
    _safe_run_filename,
    _stage_full_output,
    acknowledge_staged_output_read,
)
from ouroboros.delegate_interactions import (  # noqa: F401 - the interactive-question cluster (waiting_on_user, delegate_answer)
    _ANSWER_NOTES,
    _REPORTED_INTERACTIONS,
    _answer_delivery_unknown,
    _bounded_interactions,
    _delegate_answer,
    _delegate_message,
    _interactions_are_news,
    _normalized_answers,
    _waiting_on_user_payload,
)
from ouroboros.deadline_utils import deadline_expired
from ouroboros.delegate_directory import (
    blocked_geometry_refusal, directory_execution_refusal, git_start_geometry_refusal, in_place_refusal,
    in_place_start, is_in_place_run, prepare_directory_execution, snapshot_checkout, started_receipt)
from ouroboros.delegate_accepted import APART, apart_note, custody_lead, ended_note, held_apart, recorded_end
from ouroboros.delegate_engine_claims import claim_error_facts, ordinary_sender, start_claim_policy
from ouroboros.delegate_registration_policy import confirm_registration, minted_root, resolve_for_start, retire_unstarted
from ouroboros.delegate_start_claims import PENDING_START_RETRY as _RETRY_HINT, claim_refusal_fields, use_delegate_computer
from ouroboros.delegate_workspace_hold import start_workspace
from ouroboros.delegate_documents import NO_DOCUMENTS, attach_selected_documents, attachment_parameters
from ouroboros.delegate_git_range import STAGED_INDEX
from ouroboros.delegate_readonly_inputs import NO_INPUTS, input_files_parameter, replayed_lineage, start_inputs
from ouroboros.helper_receipt import (
    build as build_receipt, recorded_beside, render as render_receipt, service_gap_fact, start_facts)
from ouroboros.delegate_shared import (  # noqa: F401
    _emit,
    _fail,
    _owned_run,
    delegate_result,
    publish_delegate_result,
    refusal_host_code,
)
from ouroboros.engine_facts import engine_pool_line
from ouroboros.delegate_continuation import NO_CONTINUATION, continuation_floors, floor_refusal, payload_predecessor, start_binding
from ouroboros.delegate_pending import RETRY_INPUTS_UNVERIFIED, start_input_handoff
from ouroboros.delegate_start_claims import claimed_start_request
from ouroboros.persistent_reasoning import persistent_parameter, sent_fact, start_request
# The C1 integration seam: mutation authority, execution snapshots, retry binding, terminal patch capture.
from ouroboros.tools.delegate_integration import (  # noqa: F401
    _CAPTURE_DELEGATED_SNAPSHOT,
    _capture_block,
    _capture_terminal_patch,
    _mutation_authority,
    _payload_mutation_authority,
    _payload_selector_refusal,
    _provision_payload_snapshot,
    _provision_snapshot,
    _resolve_retry_invocation,
    _resolved,
    _retry_binding_refusal,
    _snapshot_facts,
    _validated_invocation,
    accepted_refused_start,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ouroboros.subagents import DelegatedRunShape, DelegationRoute

log = logging.getLogger(__name__)

_TERMINAL_STATES = custody.TERMINAL_STATES

# The containment verifiers (`ouroboros/delegate_containment.py`), re-exported like the clusters above.
from ouroboros.delegate_containment import (  # noqa: E402
    _ACCESS_UNVERIFIED,  # noqa: F401  (re-export: tests address it through this module)
    _Breach,
    _home_isolation_breach,  # noqa: F401  (leaf reads it through _delegate() at call time)
    _widened_access,  # noqa: F401  (leaf reads it through _delegate() at call time)
    home_nested_under_operator_home,  # noqa: F401  (leaf reads it through _delegate() at call time)
)
from ouroboros.delegate_containment import granted_shape, halt_breached  # noqa: E402
# Claudexor's own schema bound on maxSeconds (packages/schema/src/control.ts).
_CLAUDEXOR_MAX_SECONDS = 604_800

# The process-local memo of the durable custody rows (the authority lives in the module
# above); re-bound here because sibling code and tests name it on this surface.
_CUSTODY = custody._CUSTODY


def _held_start(code, invocation_id, beside):
    """Custody held the handoff: busy or unreadable sent nothing; a changed record is read, not replayed. Each
    leaves the start pending, so each repeats the preparation it recorded as failed (``beside``)."""
    pending = {"pending_invocation_id": invocation_id, **service_gap_fact(beside)}
    if code == RETRY_INPUTS_UNVERIFIED:
        return _fail("delegate_start", code, "Nothing was re-sent: the recorded linked inputs are not proven current. "
                     "The original invocation stays pending; retry_of can still look it up.", **pending)
    if code in {START_BUSY, START_UNREADABLE}:
        return _fail("delegate_start", code, "Nothing was sent; the request stays pending.", retry_hint=_RETRY_HINT, **pending)
    return _fail("delegate_start", code, "Start custody changed before submission. Read the recorded invocation.", **pending)


def _derive_authority(ctx: ToolContext, access: str = "workspace_write") -> "DelegatedRunShape":
    """Derive the run shape from the task's own authority — one question, asked here.

    Mutating eligibility is host-derived; the model may only lower the captured
    native profile. Ouroboros asks for an access PROFILE and lets
    Claudexor pick the mechanism (fs sandbox, tool allowlist, ...) — no harness branch.

    The SHAPE belongs to ``subagents.delegated_run_shape``. An acting child or an
    ordinary root with a selected external workspace/room holds write authority
    there; ``_mutation_authority`` validates that same physical target. Without
    that authority the captured access still runs, as an evidence-only
    investigation in a private copy (#1609). Observe and a Presence ceiling keep
    their read-only research.
    """
    from ouroboros.subagents import delegated_run_shape
    from ouroboros.tool_access import _TOP_LEVEL_PRINCIPAL_PROFILES, active_tool_profile, project_room_lens_dir
    from ouroboros.consciousness_authority import is_observe_origin
    from ouroboros.presence_authority import presence_ceiling_allows_delegated_surface, presence_ceiling_from_context

    profile = active_tool_profile(ctx)
    if is_observe_origin(getattr(ctx, "task_metadata", {})):
        # Observe can use the delegated harness for research, but never turns it
        # into an in-place writer merely because the caller omitted/raised access.
        return delegated_run_shape(False, "readonly")
    mutating = profile in ("acting_subagent", "external_workspace_task") or (
        profile in _TOP_LEVEL_PRINCIPAL_PROFILES and project_room_lens_dir(ctx) is not None
    )
    if mutating:
        constraint = getattr(ctx, "task_constraint", None)
        surface = str(getattr(constraint, "surface", "") or "external_workspace")
        mutating = presence_ceiling_allows_delegated_surface(ctx, surface)
    presence_bound = presence_ceiling_from_context(ctx) is not None
    return delegated_run_shape(mutating, "readonly" if not mutating and presence_bound else access)


def _presence_delegate_read_refusal(ctx: ToolContext) -> Optional[ToolResult]:
    from ouroboros.presence_authority import presence_ceiling_allows_delegated_read

    if presence_ceiling_allows_delegated_read(ctx):
        return None
    return _fail(
        "delegate_start",
        "presence_delegate_read_root_unselected",
        "This Presence profile did not select whole-root read access for the active repository, "
        "so a delegated harness cannot honestly be started inside that broader read surface.",
    )


# -- tools --------------------------------------------------------------------


def _start_request(ctx: ToolContext, route: "DelegationRoute", authority: "DelegatedRunShape",
                   root: str, text: str, seconds: int, instructions: str, execution_root: str = "",
                   *, directory_options: Optional[Dict[str, Any]] = None,
                   continuation: Optional[Dict[str, Any]] = None, ephemeral: bool = False,
                   service_roots: Tuple[str, ...] = ()) -> Dict[str, Any]:
    """The POST body for one delegated run, built from the derived SHAPE (its ONE author:
    the shape decides the mode and the delegated marker; nothing here re-derives them).

    ``seconds`` and ``instructions`` arrive PRE-BUILT: a transport retry must present a
    byte-identical body for the engine's replay match, so the caller decides whether to
    recompute or replay them (the retry path replays the stored canonical body verbatim).
    ``continuation`` carries the engine's ``continueFrom`` (+ ``continueCarrier``) keys;
    ``service_roots`` the negotiated ``auxiliaryWritableRoots`` grant (``session_service_directories``).
    """
    target = route.resolved_target()  # ABI-4: one typed read; strings only at the wire
    request: Dict[str, Any] = {
        "prompt": text,
        # The compiled instructions disclose requested isolation, never claim confinement.
        "instructions": instructions,
        # Engine `auto` can fall back to a paid key invisibly; request the claimed substrate.
        "authPreference": "subscription",
        # The run shape follows the derived authority: one predicate decides what this child may do.
        "mode": authority.mode,
        "scope": {"kind": "project", "root": root, **({"ephemeral": True} if ephemeral else {})},
        # Pin via one-element `harnesses` pool (`primaryHarness` only fronts the auto-pool):
        # the child rides THIS route or the start refuses typed.
        "harnesses": [target.provider_route],
        "primaryHarness": target.provider_route,
        "access": authority.access,
    }
    if authority.isolation:
        # `delegated` rides WITH the isolation, from the same record, because they
        # are the same decision: `live` is in-place, and in place is exactly where
        # Claudexor would otherwise hand the harness the operator's real `$HOME`
        # — daemon control token included. Sending one without the other is the
        # containment hole, so neither is assembled separately.
        request["execution"] = {"isolation": authority.isolation, "delegated": authority.delegated,
                                **({"workspaceRoot": execution_root} if execution_root else {})}
    if directory_options:
        request.setdefault("execution", {}).update(directory_options)
    if service_roots and request.get("execution"):  # a grant only ever extends an existing live execution
        request["execution"]["auxiliaryWritableRoots"] = list(service_roots)
    # credentialProfileId is the account pin (D-U5), reviewer-slot wire contract; strict
    # (D-U6). In the stored canonical body, so a retry_of replay stays byte-identical. A
    # level the model slug encodes is the route's identity: no different effort rides beside it.
    from ouroboros.route_spec import session_model_named_effort

    effort = session_model_named_effort(target.provider_route, target.model_id) or target.effort
    for key, value in (("model", target.model_id), ("effort", effort), ("credentialProfileId", target.credential_ref)):
        if value:
            request[key] = value
    if seconds:
        request["maxSeconds"] = seconds
    request.update(continuation or {})
    return request


def _prompt_cache_ttl_request(request, route, catalog, drive, continuation_token):
    """Negotiate against this start's admitted catalog; a continuation carries its run's lifetime."""
    from ouroboros.delegate_custody_current import run as current_custody_run
    from ouroboros.effort_evidence import session_prompt_cache_ttl_request

    return session_prompt_cache_ttl_request(
        request, route_id=route.route_id, capabilities=catalog,
        continuation_from=current_custody_run(drive, continuation_token) if continuation_token else None)


def _processing_start_request(request, actor, catalog, route):
    """Carry only captured actor intent supported by this start's admitted catalog."""
    start_request(request, actor)  # its reasoning mode passed check_start_route before preparation
    preference = str(actor.get("processing_preference") or "")
    if not preference:
        return request, {"requested": ""} if "processing_preference" in actor else {}
    row = next((item for item in (catalog or {}).get("harnesses") or []
                if isinstance(item, dict) and item.get("id") == route.route_id), {})
    if preference in (row.get("processingPreferences") or []):
        request["processingPreference"] = preference
    return request, {"requested": preference, "submitted": request.get("processingPreference"),
                     "observed": "unknown", "source": "host_request",
                     "reason": "submitted" if "processingPreference" in request else "processing_not_submitted"}


def _start_argument_refusal(ctx: ToolContext, text: str, selector_root: str, retry_of: str,
                            bucket: Any, skill_name: Any, continue_from: str,
                            continue_carrier: Any = None, mode=None, override_plan_readiness=None):
    """``(continuation_token, payload_predecessor, refusal)``: argument and selector checks before
    the daemon is touched, in their historical order. Each is a definite no-run: an
    empty prompt (a continuation may carry none: the engine resumes the stopped work
    and the host states the facts), a malformed exact-resource selector, a deadline
    already behind the nanny (``definitely_unrun`` = the producer's own no-run
    verdict, P2), and the continuation selector shapes one call cannot combine: a
    retry replays an old key byte-identically while a continuation is a NEW
    intention over a finished run, and a skill-payload selector run keeps its own
    target semantics."""
    if mode not in (None, "ask", "plan", "agent") or (override_plan_readiness is not None and type(override_plan_readiness) is not bool):
        return "", None, _fail("delegate_start", "mode_invalid", "mode must be ask, plan or agent; override_plan_readiness must be boolean.", definitely_unrun=True)
    if retry_of and (mode is not None or override_plan_readiness is not None):
        return "", None, _fail("delegate_start", "retry_selector_conflict", "Replay the recorded mode and readiness choice; omit overrides.", definitely_unrun=True)
    if override_plan_readiness is not None and (mode != "agent" or not continue_from):
        return "", None, _fail("delegate_start", "plan_override_conflict", "override_plan_readiness requires continue_from and mode=agent.", definitely_unrun=True)
    if not text.strip() and not (continue_from or retry_of):
        return "", None, _fail("delegate_start", "empty_prompt", "prompt is required")
    if continue_carrier is not None and (not continue_from or continue_carrier not in ("auto", "packet")):
        return "", None, _fail("delegate_start", "continuation_carrier_invalid",
                         "continue_carrier is 'auto' or 'packet' and applies only with continue_from.",
                         definitely_unrun=True)
    refusal = _payload_selector_refusal(selector_root, retry_of, bucket, skill_name)
    if refusal:
        return "", None, refusal
    if deadline_expired(ctx):
        return "", None, _fail(
            "delegate_start", "task_deadline_expired",
            "This task's deadline has already passed, so a delegated run started now "
            "would outlive it by design. Finalize with what you have — do not start "
            "new work a deadline has already closed.", definitely_unrun=True,
        )
    if continue_from and retry_of:
        return continue_from, None, _fail("delegate_start", "continuation_selector_conflict",
                            "continue_from starts a NEW run bound to a finished predecessor; retry_of replays a "
                            "pending invocation. Supply one of them.", definitely_unrun=True)
    prior, refusal = payload_predecessor(ctx, custody.custody_root(ctx), continue_from, selector_root, bucket, skill_name) if continue_from else (None, None)
    return continue_from, prior, refusal


def _start_actor_binding(ctx, drive, retry_token, continuation_token, text, canonical, source_request):
    """Select the actor against the exact source/authority binding used for custody and retry."""
    recovering = bool(retry_token)
    source_binding = prepare_work_order_start_binding(
        ctx, drive, retry_token, canonical, text,
        source_request,
    )
    work_order_source_request = source_binding["request"]
    work_order_fingerprint = source_binding["fingerprint"]
    actor, actor_refusal = prepare_delegate_start_actor(
        ctx, drive, recovering=recovering, invocation_id=retry_token, continuing=continuation_token,
        work_order_fingerprint=work_order_fingerprint, authority_fingerprint=source_binding["authority_fingerprint"],
    )
    if actor_refusal:
        return actor, {}, actor_refusal
    actor_facts = {key: str(actor.get(key) or "") for key in (
        "selected_subagent_id", "config_fingerprint", "work_order_fingerprint", "authority_fingerprint")}
    actor_facts.update(work_order_coverage=source_binding["coverage"], work_order_source_request=work_order_source_request)
    return actor, actor_facts, None


def _start_authority(ctx, drive, actor, prior, selector_root, bucket, skill_name, resolved):
    """Bind the payload's authority or derive the task's ceiling from the selected row and Presence."""
    access = actor.get("access", "workspace_write")
    if selector_root := ("skill_payload" if prior else selector_root):
        return (selector_root, *_payload_mutation_authority(ctx, drive, bucket, skill_name, resolved, access, prior=prior))
    return selector_root, _derive_authority(ctx, access), None, _presence_delegate_read_refusal(ctx)


def _start_target(ctx, drive, actor, ceiling, payload_auth, token, mode, canonical):
    """Shape the run under its ceiling and bind the target and continuation floors before reaching the engine.

    The caller returns a continuation refusal immediately; a fresh start reports a target refusal only after
    checking its route. Plan threads retain the write ceiling in their binding while the turn reads only.
    """
    from ouroboros.subagents import delegated_run_shape

    authority = ceiling if mode is None else delegated_run_shape(not ceiling.investigation, ceiling.access, mode)
    preparation = ceiling if authority.mode == "plan" else authority
    record, refusal = (payload_auth, None) if payload_auth is not None else _mutation_authority(ctx, preparation)
    if token and not refusal:
        _prior, _facts, code, detail = continuation_floors(
            ctx, drive, token, actor=actor, route=actor["route"], authority=authority, requested_mode=mode,
            target_root=str(record.get("target_root") or ""), canonical_work_order_fingerprint=canonical)
        refusal = floor_refusal(ctx, token, code, detail) if code else None
    return authority, preparation, record, refusal


def _delegate_start(ctx: ToolContext, prompt: str, max_seconds: Optional[int] = None,
                    retry_of: Optional[str] = None, root: Optional[str] = None,
                    bucket: Optional[str] = None, skill_name: Optional[str] = None,
                    directory_strategy: Optional[str] = None, scope_paths: Optional[list] = None,
                    continue_from: Optional[str] = None, continue_carrier: Optional[str] = None,
                    workspace: Optional[str] = None, _resolved_binding: Any = None,
                    _canonical_work_order_fingerprint: str = "", _work_order_source_request: Any = None,
                    _coordination_context: str = "", _initial_bootstrap: bool = False, _after_initial_refusal: str = "",
                    mode: Optional[str] = None, override_plan_readiness: Optional[bool] = None, _plan_answers: Any = None,
                    attachment_paths: Optional[list] = None, _document_intent: str = "", _document_first_start: bool = False,
                    input_files: Optional[list] = None, _prepared_inputs: Optional[list] = None, _named_notes: tuple = ("", None)) -> ToolResult:
    from ouroboros.execution_domain import start_engine
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.subagents import delegated_execution_workspace_root, resolve_subagent_executor
    from ouroboros.delegate_plan import bind_start, plan_facts
    text = str(prompt or "")
    selector_root = str(root or "").strip()
    retry_token = retry_of or ""  # selectors reached this transport via exact_start
    continuation_token, prior, argument_refusal = _start_argument_refusal(
        ctx, text, selector_root, retry_token, bucket, skill_name, continue_from or "", continue_carrier, mode, override_plan_readiness)
    if argument_refusal:
        return _replace_tool_result(argument_refusal, meta_updates={"operation_outcome": "completed_no_effect"})
    recovering, seconds_basis = bool(retry_token), ""
    if not recovering:
        # Decided BEFORE the daemon is touched: a spent lifetime or a sub-second
        # deadline is a definite no-run, and the basis rides both custody rows.
        bound = bounded_max_seconds(ctx, max_seconds)
        if bound.refusal_code:
            return _fail("delegate_start", bound.refusal_code, bound.refusal_detail, definitely_unrun=True)
        seconds, seconds_basis = bound.seconds, bound.basis
    drive = custody.custody_root(ctx)
    owned_project_id, project_persistent, readonly_root, registration_resolution = "", False, "", None
    invocation_id = snapshot_id = baseline_sha = target_root = authority_source = key = ""
    binding_fingerprint, held, beside, service, request_body = "", None, {}, None, None
    mode_fact: Dict[str, Any] = {}
    processing_info: Dict[str, Any] = {}
    linked_sources, replay_evidence = {}, None
    resource_ref, directory_options, continuation, documents, inputs = {}, {}, NO_CONTINUATION, NO_DOCUMENTS, NO_INPUTS
    if recovering:  # the owned recorded request is validated before any fingerprint (#1614)
        binding, refusal = _resolve_retry_invocation(
            ctx, drive, retry_token, text, max_seconds=max_seconds, geometry=(directory_strategy, scope_paths))
        if refusal:
            return refusal
        text = text or binding.request_body["prompt"]  # omitted or '' replays the recorded prompt
    actor, actor_facts, actor_refusal = _start_actor_binding(
        ctx, drive, retry_token, continuation_token, text,
        _canonical_work_order_fingerprint, _work_order_source_request)
    if actor_refusal:
        return actor_refusal
    if recovering:
        (request_body, route, authority, root, key, project_id, owned_project_id,
         project_persistent, seconds, snapshot_id, target_root, baseline_sha,
         authority_source, resource_ref, processing_info, binding_fingerprint,
         seconds_basis, continuation, ttl_info, retained_inputs, row_processing, beside, mode_fact, used_workspace, replay_evidence) = binding
        invocation_id, inputs = retry_token, inputs._replace(selected=retained_inputs)
    else:
        route, row_processing = actor["route"], actor.get("row_processing")  # the row's own tier: custody, never the request
        selector_root, authority, payload_auth, refusal = _start_authority(
            ctx, drive, actor, prior, selector_root, bucket, skill_name, _resolved_binding)
        if refusal:
            return refusal
    if refusal := (blocked_geometry_refusal(ctx, authority, selector_root, directory_strategy, scope_paths,
                                            mode=mode, continuing=bool(continuation_token), workspace=workspace)
                   or in_place_refusal(authority, selector_root, workspace, mode, directory_strategy, scope_paths)):
        return refusal
    if not recovering:
        ceiling_authority = authority
        authority, preparation, record_auth, target_refusal = _start_target(
            ctx, drive, actor, ceiling_authority, payload_auth, continuation_token, mode, _canonical_work_order_fingerprint)
        if continuation_token and target_refusal:
            return target_refusal
        payload_skill = (payload_auth or {}).get("resource_ref", {}).get("skill_name", "") if ceiling_authority.access != "readonly" and authority.mode != "ask" else ""
    start_attempted, requested = recovering, False  # Recovery may already own a physical run.
    registry_preparation = ExitStack()
    try:  # a retry or continuation keeps its recorded engine; a fresh start the domain's (``execution_domain``)
        engine, gateway = start_engine(drive, retry_token, continuation_token, route, **({"placement": actor["placement"]} if "placement" in actor else {}))
    except ClaudexorUnavailable as exc:
        resolution = resolve_subagent_executor("harness", route=route, unavailable_reason=exc.code)
        return _fail("delegate_start", exc.code, str(exc), executor=resolution.executor,
                     **({"pending_invocation_id": invocation_id, "retry_hint": _RETRY_HINT, **service_gap_fact(beside)} if recovering else {"definitely_unrun": True} if exc.code == "computer_recipient_changed" else {}))
    history_facts = session_request_facts(
        request_body if recovering else {"model": route.model, "credentialProfileId": route.profile_id,
                                        "effort": route.effort, "access": authority.access},
        selected_subagent_id=actor_facts["selected_subagent_id"], task_id=str(getattr(ctx, "task_id", "") or ""),
        route=route.route_id, processing=processing_info if recovering else {"requested": actor.get("processing_preference")},
        row_effort=None if recovering else actor.get("row_effort"), row_processing=row_processing)
    try:
        refusal, catalog = check_start_route(ctx, gateway, route, authority, retry_token, beside, actor=actor, request=request_body)
        if refusal:
            return refusal
        snapshot, snap_error = None, None
        if not recovering:
            if target_refusal:
                return target_refusal
            run_binding = ""
            invocation_id = custody.new_invocation_id()
            root = record_auth["target_root"]
            if continuation_token:  # gated from durable custody, before any snapshot exists
                continuation, binding_error = start_binding(
                    ctx, drive, continuation_token, gateway=gateway, actor=actor, route=route, authority=authority,
                    target_root=str(record_auth.get("target_root") or ""), invocation_id=invocation_id, text=text,
                    coordination_context=_coordination_context, carrier=continue_carrier, source_binding=actor_facts,
                    canonical_work_order_fingerprint=str(_canonical_work_order_fingerprint or ""), requested_mode=mode,
                    override_plan_readiness=override_plan_readiness, plan_answers=_plan_answers)
                if refusal := binding_error or (continuation.snapshot and git_start_geometry_refusal(
                        ctx, root, directory_strategy, scope_paths, git_workspace=True)):
                    return refusal
            start_prompt, assignment, start_rows = start_assignment(ctx, text, actor, actor_facts, continuation.owner_rows if continuation_token else None)
            instructions = _host_instructions(
                authority, assignment, payload_skill=payload_skill, coordination_context="" if continuation_token else _coordination_context)
            inputs, refusal = start_inputs(ctx, authority, invocation_id, input_files, _prepared_inputs, continuation.folder, actor=actor, scope_paths=scope_paths if directory_strategy != "direct" else None)
            if refusal:
                return refusal
            readonly_root, root, instructions = inputs.scope_root, inputs.scope_root or root, instructions + inputs.instruction
            if preparation.access in SESSION_ACCESS_PROFILES or continuation.snapshot:
                target_root = record_auth["target_root"]
                authority_source = record_auth["source"]
                if workspace == "in_place":
                    snapshot, snap_error, resource_ref, run_binding, service = in_place_start(continuation.snapshot, target_root, in_place_scratch(ctx, gateway, route, authority, invocation_id, target_root))
                elif continuation.snapshot:
                    snapshot = continuation.snapshot
                elif authority_source == "skill_payload":
                    snapshot, snap_error = _provision_payload_snapshot(
                        ctx, drive, record_auth, invocation_id)
                elif (readonly_root and authority.investigation and continuation.folder is None
                      or not (checkout := snapshot_checkout(ctx, target_root, preparation))):
                    try:
                        authority, directory_options, resource_ref = prepare_directory_execution(
                            ctx, gateway, target_root, authority, directory_strategy, scope_paths, inputs)
                    except ValueError as exc:
                        return directory_execution_refusal(exc, ctx=ctx)
                else:
                    if refusal := git_start_geometry_refusal(ctx, checkout, directory_strategy, scope_paths):
                        return refusal
                    snapshot, snap_error = _provision_snapshot(ctx, drive, checkout, invocation_id, start=target_root)
                if snap_error:
                    _settle_refused_provision(ctx, gateway, snap_error, invocation_id, history_facts)
                    return snap_error
                if snapshot is not None:
                    snapshot_id, baseline_sha, root = snapshot.snapshot_id, snapshot.baseline_sha, snapshot.path
                    resource_ref = dict(continuation.facts.get("resource_ref") or record_auth.get("resource_ref") or {})
            elif payload_auth is not None:
                target_root, authority_source, resource_ref = record_auth["target_root"], "readonly", record_auth["resource_ref"]
            if authority.mode == "plan":
                target_root, authority_source = record_auth["target_root"], "readonly"
            execution_root = (root if directory_options.get("isolation") == "live" else "") if directory_options else delegated_execution_workspace_root(gateway, authority, root)
            scope_root = (readonly_root or target_root) if execution_root or directory_options or (snapshot and authority.mode == "plan") else root
            sticky = authority.mode == "plan" or bool(continuation.custody.get("thread_id"))  # a thread's turn carries no grant
            service = service or session_service_directories(  # one preparation per start: an in-place one is made above
                ctx, gateway, route, authority, snapshot=snapshot, payload=authority_source == "skill_payload", execution_root=execution_root or root, thread=sticky)
            beside = recorded_beside({**(actor.get("effort_fact") or {}),
                                      "named_notes": _named_notes[1], "service_gap": service.limitation})
            binding_fingerprint, run_binding = start_copy_binding(authority, execution_root or root, target_root, snapshot, directory_options,
                                                                  resource_ref, payload=authority_source == "skill_payload", service=service,
                                                                  gateway=gateway) or (binding_fingerprint, run_binding)
            instructions += run_binding  # and the same text in a continuation's prompt, which a resumed session reads (#2513)
            # The one workspace fact its preparation, claim, retry and readers share: the body's execution folder, else
            # the recorded execution root, else its thread's folder: a continued thread's own record, a new plan's
            # in-place scope root (body, access and route unchanged).
            thread_folder = ((continuation.folder or "") if continuation.custody.get("thread_id") else scope_root) if sticky else ""
            used_workspace = start_workspace({"execution": {"workspaceRoot": execution_root}},
                                             root if snapshot_id or resource_ref.get("strategy") in ("direct", "in_place") else "",
                                             thread_folder)
            if refusal := use_delegate_computer(actor, invocation_id, snapshot_id):
                return refusal
            project_id, owned_project_id, project_persistent, ephemeral, registration_resolution = resolve_for_start(
                drive, gateway, scope_root, execution_root, authority.access,
                minted=bool(readonly_root) or minted_root(scope_root, drive), thread=sticky,
                persistent=bool(directory_options or is_in_place_run({"resource_ref": resource_ref})),
                task_id=str(getattr(ctx, "task_id", "") or ""), invocation_id=invocation_id, preparation=registry_preparation,
                used_workspace=used_workspace)
            if authority.access == "full":
                gateway.ensure_full_access(scope_root)
            documents = attach_selected_documents(ctx, gateway, route.route_id, attachment_paths, _document_intent, _document_first_start)
            from ouroboros.held_note_sources import session_selection

            memory = session_selection(ctx)  # one final read after preparation, never on retry_of
            references, host_sources = session_host(ctx, gateway, inputs, target_root=record_auth["target_root"], source_root=root, snapshot=snapshot, reference=resource_ref,
                                                    payload_skill=payload_skill, service=service, start_owner_rows=None if continuation_token else start_rows, named_notes="" if continuation_token else _named_notes[0],
                                                    prompt_heads=continuation.heads, selection=memory)
            instructions += references
            held = getattr(ctx, "_session_held_heads", None)  # a continuation's prompt prints them, after its instructions are whole
            prompt = start_prompt
            if continuation.facts:
                # One-shot continueFrom may add packet framing outside the catalog's ordinary ASK budget, and
                # a carrier preference is not proof of retained rows. Plan continuations aren't ASK turns.
                continuation = bind_continuation_memory(ctx, drive, continuation, authority, run_binding,
                    execution_root or scope_root, inputs.selection_note, _named_notes[0], memory, linked_sources)
                prompt = continuation.prompt
            request_body = _start_request(ctx, route, authority, scope_root, prompt,
                                          seconds, instructions, execution_root, continuation=continuation.request, ephemeral=ephemeral, service_roots=service.roots,
                                          directory_options=directory_options)
            request_body, processing_info = _processing_start_request({**request_body, **documents.request, **host_sources}, actor, catalog, route)
            if not continuation.facts:
                prepare_start_prompt(ctx, request_body, gateway, selection=memory, bindings=linked_sources)
            if sticky:  # typed checks under the project lock, released before the thread creation below
                confirm_registration(drive, gateway, {"project_id": project_id, "request": request_body, "invocation_id": invocation_id,
                                                      "registration_workspace": used_workspace}, registration_resolution)
            # Once thread creation can be in flight, a lost reply keeps its cleanup with the sweep.
            project_persistent = project_persistent or sticky
            continuation = bind_start(gateway, request_body, route, invocation_id, continuation, authority,
                                      ceiling_authority, actor_facts, target_root, root if snapshot else "")
            ttl_info = _prompt_cache_ttl_request(request_body, route, catalog, drive, continuation_token)
            history_facts["access"] = request_body["access"]
            key = custody.idempotency_key(getattr(ctx, "task_id", ""), route.route_id,
                                          authority.access, authority.mode, authority.isolation,
                                          root, request_body["prompt"], request_body["instructions"])
            mode_fact = sent_fact(request_body, actor)
        lineage = meta if isinstance(meta := getattr(ctx, "task_metadata", None), dict) else {}
        snapshot_facts = dict(snapshot_id=snapshot_id, baseline_sha=baseline_sha, target_root=target_root,
                              authority_source=authority_source, resource_ref=resource_ref,
                              execution_binding_fingerprint=binding_fingerprint, **continuation.custody, **engine)
        claim_mode, claimed = start_claim_policy(gateway, first=not recovering)
        with ordinary_sender(drive, invocation_id, str(ctx.task_id), claim_mode) as (sender, claim_fields):
            requested, claim_refusal = claimed_start_request(
                drive, actor_ctx=ctx, initial_bootstrap=_initial_bootstrap and not recovering,
                after_initial_refusal=_after_initial_refusal if not recovering else "",
                serving_store_id=str(getattr(gateway, "store_identity", "") or ""), gateway=gateway,
                registration_resolution=registration_resolution, first_start=not recovering,  # a replay keeps its record
                run_id="", task_id=str(getattr(ctx, "task_id", "") or ""),
                idempotency_key=key, invocation_id=invocation_id,  # claimed_start_request records store observations, not admission
                max_seconds=seconds, max_seconds_basis=seconds_basis, request=request_body, project_id=project_id,
                project_owned=bool(owned_project_id), project_persistent=project_persistent, route=route.route_id,
                root_task_id=str(lineage.get("root_task_id") or ""), parent_task_id=str(lineage.get("parent_task_id") or ""),
                **snapshot_facts, **claim_fields,
                execution_root=(root if snapshot_id or resource_ref.get("strategy") in ("direct", "in_place") else ""),
                registration_workspace=used_workspace or "",  # "" (an older retried row): derived from body and root
                **actor_facts,  # Recovery proves the original actor and compiled brief before adoption.
                **({"independent_start": True} if not (recovering or continuation_token or actor.get("compiled_work_order"))
                   and isinstance(getattr(ctx, "_configured_actor_bootstrap", None), dict) else {}),
                processing=processing_info, **({"row_processing": row_processing} if isinstance(row_processing, str) else {}), **mode_fact,
                prompt_cache_ttl=ttl_info, **documents.custody, **inputs.custody, **({"held_heads": held} if held else {}), **beside,
                **({"linked_source_bindings": linked_sources} if linked_sources else {}),
                **start_owner_evidence(None if recovering else continuation.owner_rows if continuation_token else start_rows))
            registry_preparation.close()  # A landed START_REQUESTED takes over the preparation's hold.
            if not requested or claim_refusal:
                reason, detail, facts = claim_refusal_fields(claim_refusal, invocation_id if recovering else "", beside)
                if reason == "registration_replaced":
                    owned_project_id = ""  # the old id no longer names this folder
                settlement = _retire_orphaned_registration(
                    ctx, gateway, owned_project_id, project_persistent=project_persistent, history_facts=history_facts,
                    definite_refusal=not recovering, resolution=registration_resolution, reason=reason,
                    invocation_id=invocation_id, snapshot_id="" if recovering else snapshot_id)
                return _fail("delegate_start", reason, detail, **facts, **settlement)
            def submit():
                nonlocal start_attempted
                hook = start_input_handoff(ctx, gateway, invocation_id, recovering, replay_evidence, held, linked_sources)
                start_attempted = True  # The durable request is not physical submission.
                remote_retry = recovering and getattr(gateway, "stages_workspace", False)
                return gateway.start_run(request_body, idempotency_key=invocation_id, **(
                    {"recovering": True} if remote_retry else {}), **({"before_post": hook} if hook else {}))
            handle = run_operation(ctx, checked_start(drive, str(ctx.task_id), invocation_id, submit, first=not recovering,
                                                       claimed=claimed, history=history_facts, ordinary=sender))
        run_id = str(handle.get("runId") or handle.get("jobId") or "")
        if not run_id:
            return _fail("delegate_start", "queued_without_run_id",
                         f"Claudexor returned a queued handle without a run id: {handle!r}",
                         pending_invocation_id=invocation_id, retry_hint=_RETRY_HINT,
                         **service_gap_fact(beside),
                         **_retire_orphaned_registration(ctx, gateway, owned_project_id, project_persistent=project_persistent, history_facts=history_facts,
                             definite_refusal=False, reason="queued_without_run_id", invocation_id=invocation_id))
    except BaseException as exc:
        registry_preparation.close()
        if isinstance(exc, StartHeld) and not (getattr(exc, "claim_create_error", None) or getattr(exc, "engine_claim", "") == "unsent"):
            return _held_start(str(exc), invocation_id, beside)
        return _settle_failed_start(
            ctx, gateway, exc, recovering=recovering, start_attempted=start_attempted, requested=requested,
            invocation_id=invocation_id, owned_project_id=owned_project_id, project_persistent=project_persistent,
            history_facts=history_facts, registration_resolution=registration_resolution, snapshot_id=snapshot_id,
            request_body=request_body, engine=engine, idempotency_key=key, drive=drive, authority=authority,
            inputs=inputs, beside={**beside, **mode_fact})  # a lookup binding need not carry the original request row
    finally:
        gateway.close()
    # The id custody holds (a read's earlier binding keeps its name); a row that did not land is started_uncustodied.
    adopted: Dict[str, Any] = {}  # what that decision read of a binding it adopted, compared with this receipt below
    run_id, durable = record_started_custody(
        drive, run_id, ctx, route, authority,
        key=key, access=authority.access, root=root, seconds=seconds,
        invocation_id=invocation_id, project_id=project_id, daemon_store_id=custody.admitted_store_id(handle),
        observed_state=str(handle.get("state") or ""),
        project_owned=bool(owned_project_id), project_persistent=project_persistent,
        **actor_facts, **{k: v for k, v in snapshot_facts.items() if k not in plan_facts(snapshot_facts)},
        plan_facts=plan_facts(snapshot_facts), processing=processing_info, prompt_cache_ttl=ttl_info,
        capture_mode=("engine_directory" if resource_ref.get("workspace_kind") == "directory" else
                      _CAPTURE_DELEGATED_SNAPSHOT if snapshot_id else resource_ref.get("strategy", "")),
        max_seconds_basis=seconds_basis, row_effort=None if recovering else actor.get("row_effort"),
        row_processing=row_processing, held_out=adopted, beside=beside, **mode_fact,
    )
    from ouroboros.tools.control import maybe_emit_delegated_run_fanout
    maybe_emit_delegated_run_fanout(ctx, run_id=run_id, route_id=route.route_id, objective=text, durable=durable)
    return _started_payload(handle, run_id, route, authority.access, authority, root,
                            durable=durable, recovering=recovering, invocation_id=invocation_id,
                            snapshot_id=snapshot_id, target_root=target_root, baseline_sha=baseline_sha,
                            resource_ref=resource_ref, processing=processing_info, prompt_cache_ttl=ttl_info, **mode_fact,
                            continuation=continuation.facts, plan=plan_facts(continuation.custody),
                            max_seconds=seconds, max_seconds_basis=seconds_basis,
                            engine_version=str(getattr(gateway, "engine_version", "") or ""),
                            snapshot_facts=_snapshot_facts(snapshot), documents=documents.facts, input_files=inputs.selected,
                            effort_fact=({} if recovering else actor.get("effort_fact")), receipt=start_facts(request_body, _start_lineage(request_body, invocation_id, authority, inputs, recovering), beside),
                            held=adopted, keyed=not getattr(gateway, "stages_workspace", False))


def _start_lineage(request: Any, invocation_id: str, authority: "DelegatedRunShape", inputs: Any, recovering: bool) -> Any:
    """The automatic lineage fact this start may state: its copies' count, else, for a replay, ``NO_RECORD`` only
    where its own recorded request was prepared for copies (``replayed_lineage``)."""
    return inputs.lineage or (replayed_lineage(request, invocation_id, authority.investigation, inputs.selected)
                              if recovering else None)


def _started_payload(handle: Dict[str, Any], run_id: str, route: Any, access: str,
                     authority: "DelegatedRunShape", root: str, *, durable: bool,
                     recovering: bool, invocation_id: str, snapshot_id: str, target_root: str,
                     baseline_sha: str, engine_version: str = "", resource_ref=None, processing=None,
                     prompt_cache_ttl=None, persistent=None, continuation=None, max_seconds: int = 0, max_seconds_basis: str = "",
                     snapshot_facts=None, effort_fact=None, plan=None, documents=None, input_files=None,
                     receipt=None, held=None, keyed=True) -> ToolResult:
    """The one author of delegate_start's started result (note + payload).

    An undurable custody row is the loudest fact and goes first: a nanny that walks away from an uncustodied MUTATING
    run leaves a live shell in its own worktree that nothing outside this process can name. What a binding custody
    already held (``held``) adds comes next and rides the payload: the end recorded for this receipt's own command,
    or, where it is not shown to be that command, both apart (``held_apart``, ``keyed``). The rest of the note is the
    receipt of what reached the run (``helper_receipt``), from the same facts the payload keys carry plus ``receipt``
    (what this start measured: the text sent, the automatic lineage copies, my human's rows the host carried). Applied
    access is not known until ``delegate_wait`` reads the run's own artifacts.
    """
    ended = held_apart(held or {}, handle, keyed=keyed) or recorded_end(held or {}, held)
    note = custody_lead(durable, held, run_id)  # an adopted binding with no readable row promises no local address
    facts = dict(receipt or {})
    facts["access"] = [("access", authority.access + (
        " (scoped HOME selects native state and credentials, not filesystem confinement)"
        if authority.isolation == "live" else ""), None)]
    if snapshot_id and authority.investigation:  # nothing from its copy can land: no write root, this fact instead
        facts["access"].append(("investigation", "evidence-only investigation in a private copy (execution_root) of "
                                "authority_target_root: its captured changes are kept as evidence and never applied "
                                "(integrate_delegated_patch refuses), and the host's instructions forbid commits", False))
    elif snapshot_id and access != "readonly":  # a plan turn keeps its snapshot for its continuation, writes nothing
        facts["write_root"] = ("private snapshot (execution_root) of authority_target_root: only a diff captured at "
                               "terminal can land there, through integrate_delegated_patch, and the host's instructions "
                               "forbid commits")
    if input_files is not None:
        facts.update(inputs=input_files, inputs_when="prepared before sending", inputs_outside=sum(
            1 for row in input_files if isinstance(row, dict) and row.get("carrier") == "outside_scope_path"))
    rendered = ended_note(ended, run_id) + render_receipt(build_receipt(facts))  # a folder start's note keeps it too
    note += rendered
    payload = {
        "status": "started" if durable else "started_uncustodied",
        "run_id": run_id,
        "run_dir": None if "bound_elsewhere" in ended else handle.get("runDir"),  # never another command's
        "engine_version": engine_version,
        "route": route.route_id,
        "model": route.model,
        "effort": route.effort,
        # The effort decision beside the level sent (``settings_scales.choose_effort``).
        **({"effort_requested": str(effort_fact.get("requested") or ""),
            "effort_source": str(effort_fact.get("source") or "")} if effort_fact else {}),
        "access": access,
        "mode": authority.mode,
        "isolation": authority.isolation or "envelope",
        "idempotent_recovery": recovering,
        # ASKED, not applied. The proof arrives with the run's own artifacts and is
        # relayed by delegate_wait; saying "isolated" here would be the exact claim
        # this whole verification exists to stop anyone from making.
        "scoped_home_requested": authority.delegated,
        "root": root,
        "custody_durable": durable,
        "invocation_id": str(invocation_id or ""),
        # The cap and HOW it was decided (#1196): only a `requested` cap's expiry
        # is a finite-leaf expiry a later continue_from may follow.
        "max_seconds": int(max_seconds or 0),
        "max_seconds_basis": str(max_seconds_basis or ""),
        "note": note, **ended,
        **(plan or {}),
    }
    if not durable:
        payload["pending_invocation_id"] = str(invocation_id or "")
    # Optional receipts expose the captured processing, continuation and snapshot
    # facts; copy the continuation binding before publishing it to the nanny.
    for key, value in (("processing", processing), ("prompt_cache_ttl", prompt_cache_ttl), ("persistent", persistent),
                       ("continuation", dict(continuation or {})), ("snapshot", snapshot_facts), ("documents", documents),
                       ("named_notes", facts.get("knowledge_notes")), ("service_gap", facts.get("service_gap")),
                       ("persistent_replacement", facts.get("persistent_replacement")), ("input_files", input_files)):
        if value or (key == "input_files" and value is not None):
            payload[key] = value
    if snapshot_id:
        # The C1 binding, stated where the nanny can read it: the run edits the
        # EXECUTION snapshot; the authority target receives nothing until apply.
        payload["workspace"] = "copy"
        payload["execution_root"] = root
        payload["authority_target_root"] = target_root
        payload["baseline_id"] = baseline_sha
        if not (snapshot_facts or {}).get("reused_from_run"):  # a reused snapshot's manifest is its first run's
            payload["baseline_manifest_read"] = {"root": "artifact_store", "path": f"delegated_runs/{snapshot_id}/baseline_manifest.json"}
    if isinstance(resource_ref, dict) and (resource_ref.get("workspace_kind") == "directory"
                                           or is_in_place_run({"resource_ref": resource_ref})):
        started_receipt(payload, resource_ref, target_root, durable=durable, investigation=authority.investigation,
                        receipt=rendered)
    return delegate_result(payload)


def _settle_refused_provision(ctx: ToolContext, gateway: Any, refusal: ToolResult,
                              invocation_id: str, history_facts: Optional[dict]) -> None:
    """A pre-POST provisioning refusal (no start row, no run) still settles its
    invocation durably (START_FAILED), so the refusal exists outside this process —
    the incident's bootstrap refusals left no row at all (#1241)."""
    from ouroboros.delegate_shared import delegate_payload
    from ouroboros.subagent_bootstrap import refusal_facts

    payload = delegate_payload(refusal)
    _retire_orphaned_registration(
        ctx, gateway, "", definite_refusal=True, invocation_id=invocation_id,
        reason=str(payload.get("reason") or "execution_snapshot_failed"),
        history_facts={**(history_facts or {}), **refusal_facts(payload),
                       "detail": str(payload.get("detail") or "")})


def _retire_orphaned_registration(ctx: ToolContext, gateway: Any, project_id: str, *,
                                  definite_refusal: bool, reason: str,
                                  project_persistent: bool = False, resolution=None,
                                  invocation_id: str = "",
                                  snapshot_id: str = "", history_facts: Optional[dict] = None) -> Dict[str, Any]:
    """Retire a registration this start created but never bound to a run.

    Only a proven unsent start permits snapshot or registration retirement here (a sent
    continuation rejected pre-admission settles separately via
    ``settle_pre_admission_continuation_rejection``, retaining snapshots and owing any owned
    registration rather than treating sent as unsent). Any other answer to an entered POST (a 4xx
    too), a transport error or a 2xx handle with no run id means the POST's fate is unknown, and
    a run may well be live against this very registration. An unverified outcome is never
    grounds for destroying state — the durable row names the id either way, which is what
    the old code lacked. The caller supplies the verdict, so every failing start reaches
    this one path instead of one branch retiring and its twin abandoning.

    The row also settles the INVOCATION's fate: ``definite: true`` retires the logical
    invocation id (a definitely refused invocation must not be reused — the daemon may
    hold its key against a body a reconfigured route can no longer reproduce, which
    would 409 forever), while an unknown outcome leaves it pending so a transport retry
    presents the same key and lands on whatever the daemon really has. Written even
    with no registration to retire, because the invocation's fate is its own fact.
    A registration another start or run on its engine still uses stays, its retirement
    owed to the custody sweep (``delegate_registration_policy.retire_unstarted``).
    """
    if snapshot_id and definite_refusal and not any(  # a continuation's predecessor snapshot stays its run's
            run.snapshot_id == snapshot_id for run in custody.replay(custody.custody_root(ctx)).values()):
        # The C1 execution snapshot THIS attempt provisioned. Only a definite refusal
        # proves no run can be live against it; an unknown outcome keeps it — the
        # pending invocation names it durably; custody GC reconciles it once the owning task is proven over.
        try:
            from ouroboros.subagent_worktrees import remove_execution_snapshot

            remove_execution_snapshot(snapshot_id)
        except Exception:
            log.warning("Failed to retire delegated execution snapshot %s", snapshot_id,
                        exc_info=True)

    def publish(retired, kept, owed=None):
        return _emit(ctx, custody.START_FAILED, {"run_id": "", "project_id": project_id,
            "project_retired": retired, "reason": reason, "invocation_id": invocation_id,
            **({"project_retention_reason": kept} if kept else {}), "definite": bool(definite_refusal),
            **({"registration_owed": owed} if owed is not None else {}), **(history_facts or {})})

    retired, kept = False, ""
    if project_id and definite_refusal and not project_persistent:
        retired, kept = retire_unstarted(custody.custody_root(ctx), gateway, project_id, publish=publish, resolution=resolution,
                                         task_id=str(getattr(ctx, "task_id", "") or ""), invocation_id=invocation_id)
    elif project_id or invocation_id:
        publish(False, "")
    if not project_id:
        return {"project_retired": False}
    if project_persistent and definite_refusal:
        # #362: a definite refusal still never deletes the user's stable
        # project (the f9356572 skip) — but the invocation's fate row above
        # has landed, so the lane cannot livelock on a forever-pending id.
        return {"project_retired": False, "project_id": project_id,
                "project_retention_reason": "persistent_registration"}
    if kept:
        return {"project_retired": False, "project_id": project_id, "project_retention_reason": kept}
    if retired or definite_refusal:
        return {"project_retired": retired, "project_id": project_id}
    return {"project_retired": False, "project_id": project_id,
            "project_retention_reason": "start_outcome_unknown_run_may_exist"}


def _settle_failed_start(ctx: ToolContext, gateway: Any, exc: BaseException, *, recovering: bool,
                         start_attempted: bool, requested: bool, invocation_id: str, owned_project_id: str,
                         project_persistent: bool, history_facts: Optional[dict],
                         registration_resolution: Any, snapshot_id: str, request_body: Any = None,
                         engine: Optional[dict] = None, idempotency_key: str = "",
                         drive: Any = None, authority: Any = None, inputs: Any = None, beside: Any = None) -> ToolResult:
    """The settlement every start that fails between its route check and its POST reaches once: an entered POST its
    engine may have accepted (not ``remote_deadline.start_proven_unrun``) checks for an accepted run first
    (``accepted_refused_start``); a fresh ordinary continuation rejected pre-admission by a verified producer after
    same-store ``not_found`` settles durably as a sent pre-admission refusal (never ``START_UNSENT``, retaining
    snapshots and owing owned registrations); otherwise only a fresh start that never entered its POST closes as unsent
    and a remote one its engine refused before accepting anything as sent (``close_sent_refusal``), before retirement (a
    Resume decision keeps it lookup-only and unknown), while any other entered POST stays pending/unknown (#1241): a
    request row is not a POST, and a binding custody holds of it that nothing ties to this POST is named apart
    (``bound_elsewhere``). Typed failures answer with the refusal; anything else re-raises after cleanup."""
    from ouroboros.delegate_continuation import settle_pre_admission_continuation_rejection
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.remote_deadline import start_proven_unrun

    read_info: Dict[str, Any] = {}  # what the accepted-start read saw (``read_out``): a lookup, a binding elsewhere
    claim_fate = getattr(exc, "engine_claim", "")
    remote_definite = start_attempted and start_proven_unrun(exc, recovering=recovering,
                                                             staged=getattr(gateway, "stages_workspace", False))
    lookup_error = getattr(exc, "claim_create_error", exc)
    if (start_attempted and isinstance(lookup_error, ClaudexorUnavailable) and not remote_definite
            and drive is not None and inputs is not None and (accepted := accepted_refused_start(
                drive, gateway, invocation_id, lookup_error, request_body, inputs.selected,
                _start_lineage(request_body, invocation_id, authority, inputs, recovering), beside,
                read_out=read_info)) is not None):
        return accepted
    typed = isinstance(exc, (ClaudexorUnavailable, OwnerPauseRefused))
    code = getattr(exc, "code", str(exc)) if typed else f"pre_custody_exit_{type(exc).__name__}"
    if start_attempted and requested and not recovering and not claim_fate and isinstance(exc, ClaudexorUnavailable):
        meta = getattr(ctx, "task_metadata", None)
        settled = settle_pre_admission_continuation_rejection(
            custody.custody_root(ctx), task_id=str(getattr(ctx, "task_id", "") or ""),
            root_task_id=str(meta.get("root_task_id") or "") if isinstance(meta, dict) else "",
            invocation_id=invocation_id, gateway=gateway, exc=exc, accepted_read=read_info,
            request_body=request_body, idempotency_key=idempotency_key, engine=engine,
            owned_project_id=owned_project_id, project_persistent=project_persistent,
            registration_resolution=registration_resolution, history_facts=history_facts)
        if settled is not None:
            return _fail("delegate_start", code, str(exc), executor="blocked",
                         reset_at=getattr(exc, "reset_at", ""), **settled)
    claim_closed = claim_fate in ("refused", "unsent")
    definite = claim_closed or not start_attempted or remote_definite  # sent != unsent; a replay retains the earlier fate
    sent = bool(remote_definite) and not claim_fate and getattr(exc, "unsent", None) is not True
    if definite and requested and not claim_closed:  # its claim's receipt already closed it
        drive_root, member = custody.custody_root(ctx), str(ctx.task_id)
        definite = (close_sent_refusal(drive_root, member, invocation_id, code, history_facts) if sent
                    else close_unsent_start(drive_root, member, invocation_id, code))
    try:
        cleanup = ({} if claim_closed else _retire_orphaned_registration(
            ctx, gateway, owned_project_id, project_persistent=project_persistent,
            history_facts={**(history_facts or {}), **({"start_sent": True} if sent else {})},
            definite_refusal=definite, reason=code, resolution=registration_resolution,
            invocation_id="" if sent and definite and not owned_project_id else invocation_id,
            snapshot_id=("" if recovering else snapshot_id)))
    except Exception:
        log.warning("Start cleanup failed for %s", invocation_id, exc_info=True)
        cleanup = {"project_id": owned_project_id, "project_retired": False,
                   "project_retention_reason": "cleanup_unconfirmed"}
    if not typed:
        raise
    # Only the caller identifies a retry: unknown returns the original token; definite refusal retires it (a new
    # identity next). A definitely refused claim of the run's folder (its hold or registration) never prepared it.
    folder = definite and getattr(exc, "registration_claim_refused", False) is True
    fate = ({"definitely_unrun": True, **({"workspace_unprepared": True} if folder else {})} if definite else
            {"pending_invocation_id": invocation_id, "retry_hint": _RETRY_HINT, **{key: read_info[key] for key in APART if key in read_info},
             **service_gap_fact(beside)} if invocation_id else {})
    return _fail("delegate_start", code, " ".join(filter(None, (str(exc), apart_note(read_info)))), executor="blocked",
                 reset_at=getattr(exc, "reset_at", ""), **fate, **cleanup, **claim_error_facts(exc))


class MaxSecondsBound(NamedTuple):
    """One decided ``maxSeconds``: the seconds, HOW they were decided
    (``delegate_registration_policy.CAP_BASIS_*``), or the typed refusal."""

    seconds: int
    basis: str
    refusal_code: str = ""
    refusal_detail: str = ""


def bounded_max_seconds(ctx: ToolContext, requested: Optional[int]) -> MaxSecondsBound:
    """Narrow-only: the delegated run may never outlive the nanny's own deadline
    or its finite lifetime, and the decision is RECORDED beside the number.

    A caller must ask ``deadline_expired`` FIRST: an expired deadline cannot
    produce an honest bound at all. Less than one second of deadline or of
    lifetime is refused typed (``task_deadline_too_close`` /
    ``task_lifetime_exhausted``): ``int()`` would truncate it to 0, which the
    fallback branch read as "no bound" and answered with hours of delegated
    work. An explicit ask is ``requested`` unless the deadline, the lifetime or
    the engine's schema bound narrowed it (each named); an omitted ask derives
    from the tighter of deadline and lifetime, else no cap (``seconds`` 0).
    """
    from ouroboros.config import resolve_task_execution_timeout_sec
    from ouroboros.deadline_utils import deadline_remaining_sec, has_deadline
    from ouroboros.delegate_registration_policy import (
        CAP_BASIS_DEADLINE_DERIVED, CAP_BASIS_LIFETIME_DERIVED, CAP_BASIS_REQUESTED,
        CAP_BASIS_REQUESTED_CLAMPED_DEADLINE, CAP_BASIS_REQUESTED_CLAMPED_LIFETIME,
        CAP_BASIS_REQUESTED_CLAMPED_SCHEMA, CAP_BASIS_UNBOUNDED,
    )

    try:
        asked = max(0, int(requested)) if requested is not None else 0
    except (TypeError, ValueError):
        asked = 0
    deadline_left: Optional[float] = None
    if has_deadline(ctx):
        deadline_left = float(deadline_remaining_sec(ctx))
        if deadline_left < 1.0:
            return MaxSecondsBound(0, "", "task_deadline_too_close",
                                   "Less than one second of this task's deadline remains: no delegated run "
                                   "can be started under it. Finalize with what you have.")
    # Seconds of the task's FINITE execution bound still unspent (``None`` = unlimited):
    # the narrower of its API/CLI ``execution_timeout_sec`` and the global ceiling (#939).
    # Cumulative EXECUTION time decides, never a reset clock: the live model-wait
    # owner's window (offset plus elapsed minus the quota union minus the budget-paused
    # carrier) when this task's is bound, else the same arithmetic over the
    # original ``task_started_at`` and the paused carrier the resume handed over
    # (quota waits unknown here count as execution — the narrower direction).
    # No recorded start uses the operation-bounded ceiling; a failed clock read
    # is a typed unknown-lifetime refusal, never a fresh finite window.
    metadata = getattr(ctx, "task_metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    lifetime_left: Optional[float] = resolve_task_execution_timeout_sec(metadata)
    if lifetime_left is not None:
        try:
            from ouroboros.model_wait import current_model_wait, execution_elapsed_seconds

            waiter = current_model_wait()
            remaining = None
            if (waiter is not None
                    and str(getattr(waiter, "task_id", "") or "") == str(getattr(ctx, "task_id", "") or "")):
                remaining = waiter.execution_window_remaining()
            started = getattr(ctx, "task_started_at", None)
            if remaining is not None:
                lifetime_left = float(remaining)
            elif started:
                paused = getattr(ctx, "_budget_paused_sec", None)
                if paused is None:
                    paused = (getattr(ctx, "budget_pause_resume", None) or {}).get("paused_duration_sec")
                executed = execution_elapsed_seconds(
                    {"_execution_consumed_sec": metadata.get("_execution_consumed_sec"),
                     "started_at": float(started), "budget_paused_sec": float(paused or 0.0),
                     "model_wait_quota_clock": {}}, time.time())
                lifetime_left = max(0.0, float(lifetime_left) - executed)
            else:
                lifetime_left = float(lifetime_left)
        except Exception:
            return MaxSecondsBound(0, "", "task_lifetime_unknown",
                                   "This task's remaining finite lifetime could not be established; no delegated run started.")
    if lifetime_left is not None and lifetime_left < 1.0:
        return MaxSecondsBound(0, "", "task_lifetime_exhausted",
                               "This task's finite lifetime is spent (cumulative execution time, the "
                               "paused interval excluded): no delegated run can be started. Finalize.")
    if asked > 0:
        seconds, basis = asked, CAP_BASIS_REQUESTED
        if deadline_left is not None and int(deadline_left) < seconds:
            seconds, basis = int(deadline_left), CAP_BASIS_REQUESTED_CLAMPED_DEADLINE
        if lifetime_left is not None and int(lifetime_left) < seconds:
            seconds, basis = int(lifetime_left), CAP_BASIS_REQUESTED_CLAMPED_LIFETIME
        if seconds > _CLAUDEXOR_MAX_SECONDS:
            # Clamp HERE too, not only on the fallback below: `max_seconds` is a model-supplied
            # tool argument with no maximum in its schema (control.ts `.max(604_800)`).
            seconds, basis = _CLAUDEXOR_MAX_SECONDS, CAP_BASIS_REQUESTED_CLAMPED_SCHEMA
        return MaxSecondsBound(max(1, seconds), basis)
    candidates = []
    if deadline_left is not None:
        candidates.append((int(deadline_left), CAP_BASIS_DEADLINE_DERIVED))
    if lifetime_left is not None:
        candidates.append((int(lifetime_left), CAP_BASIS_LIFETIME_DERIVED))
    if candidates:
        seconds, basis = min(candidates, key=lambda item: item[0])
        return MaxSecondsBound(max(1, min(_CLAUDEXOR_MAX_SECONDS, seconds)), basis)
    # Neither a deadline nor a finite lifetime: no cap. `maxSeconds` is omitted, which the pinned
    # engine reads as its run clock off; Stop, money and custody (the start row plus reconciliation) remain.
    return MaxSecondsBound(0, CAP_BASIS_UNBOUNDED)


def _halt_breached_run(ctx: ToolContext, gateway: Any, entry: _RunCustody,
                       breach: _Breach) -> str:
    """Stop a run the engine did not contain as asked, and say exactly what failed.

    The stop and its incident are ``delegate_containment.halt_breached`` (the ONE cancel
    path and the fault writer the body's rights floor uses too); the sentence handed back
    to the agent is built from the outcome it returns. The ad-hoc cancel this replaced said
    "The run was cancelled" unconditionally, which ``record_containment_fault``'s own
    contract forbids: an incident must never surface "as a reassuring string in a tool
    result". An overpowered run that refused to stop was reported to the agent as stopped.
    """
    run_id = entry.run_id
    outcome = halt_breached(custody.custody_root(ctx), gateway, entry, breach)
    return _fail(
        "delegate_wait", breach.code,
        f"{breach.detail} {_CANCEL_NOTES.get(outcome, '')} Do not retry it: this is a "
        "containment fault in the transport or the engine, not a task failure — report "
        "it and continue within your own authority.",
        run_id=run_id, cancel_outcome=outcome, **breach.facts,
    ).text


def _shown_questions(ctx: ToolContext, run_id: str) -> Any:
    """The question ids this run's acknowledged wakes showed (its supervision record): what a process with no
    memory of the run, a cold sleep's new one, already showed. Unreadable is none: the question is shown again."""
    from ouroboros.delegate_supervision import _load_state

    try:
        return _load_state(ctx, run_id).get("interaction_acknowledged_ids") or ()
    except (OSError, ValueError):
        return ()


def _read_run(ctx: ToolContext, run_id: str, since_seq: Optional[int] = None, *, gateway: Any = None) -> str:
    """The one addressed read a ``delegate_wait`` wake makes of the run it speaks for
    (``delegate_supervision._publish``): its retained or newly collected terminal, a new
    question set whole, else its present state past the wake's cursor ``since_seq``.

    Borrow an already-open gateway or close our own. One deadline-bounded detail read, its rows' typed facts asked
    for where the catalog announces them (``progress.timeline_facts_request``); the body follows speech and enforces
    recorded grants. Rows without a grant use the live derivation here. An unanswered observation remains pending.
    """
    from ouroboros.deadline_utils import parse_deadline_ts, window_within_deadline
    from ouroboros.execution_domain import run_gateway, run_store_refusal
    from ouroboros.gateways.claudexor import (
        _READ_TIMEOUT_SEC,
        ClaudexorGateway,
        ClaudexorUnavailable,
        pending_interactions as _cx_pending,
    )
    from ouroboros.tools.delegate_terminal_evidence import retained_terminal_result

    rid = str(run_id or "").strip()
    if not rid:
        return _fail("delegate_wait", "missing_run_id", "run_id is required").text
    not_mine, entry = _owned_run(ctx, "delegate_wait", rid)
    if not_mine:
        from ouroboros.tools.delegate_terminal_evidence import retry_terminal_result
        return retry_terminal_result(ctx, rid, gateway=gateway).text
    if entry is None:
        return _fail("delegate_wait", "run_ownership_unknown", "custody unresolved", run_id=rid).text
    retained = retained_terminal_result(ctx, rid, retry_money=True)  # a letter's retained end is its card there
    from ouroboros.place_projection import observe_letter_run as card  # a letter's read is also its card (no-op otherwise)
    if retained is not None:
        return json.dumps(retained, ensure_ascii=False, indent=2)
    started = time.monotonic()

    def bound() -> float:
        return float(window_within_deadline(ctx, int(_READ_TIMEOUT_SEC)))

    borrowed = gateway is not None
    # The GRANTED shape replays from the durable custody row (R1 item 2): a top-level payload
    # delegation has no acting/workspace context to re-derive from. A lost or legacy custody
    # record (no recorded access) keeps the live derivation, so it cannot become a wider run.
    authority = granted_shape(entry) if entry.access else _derive_authority(ctx)
    try:
        if gateway is None:
            gateway = run_gateway(entry, ClaudexorGateway, timeout_sec=progress.poll_bound(bound()))  # its engine
        if not getattr(gateway, "engine_version", ""):
            gateway.handshake(timeout_sec=progress.poll_bound(bound()))
        if refusal := run_store_refusal(gateway, entry):
            raise refusal
        facts = progress.timeline_facts_request(gateway)
        detail = progress.bounded_poll(gateway, rid, bound(), timeline_facts=facts == "requested")
        summary = custody.summary_of(detail)
        state = str(summary.get("state") or "")
        card(ctx, entry, detail=detail)
        if getattr(entry, "resume_start_state", None) is not None:
            from ouroboros.delegate_resume import observe_bound_state, recovered_cancel_detail
            # A recovered start's first state is kept only from an answer proved to be its run in
            # its own store (``recovered_cancel_detail``): an unnamed answer, or one served by
            # another store, is not recognized, keeps ``unknown`` for a genuine later answer and
            # never becomes a completion. No extra read: the answer is already in hand.
            if not recovered_cancel_detail(gateway, entry, detail):
                return _fail("delegate_wait", "run_identity_mismatch",
                             "The answer does not prove this run in its own store.", run_id=rid).text
            if observe_bound_state(custody.custody_root(ctx), entry, state) is False:
                return _fail("delegate_wait", "custody_unavailable", "The observation could not be saved.", run_id=rid).text
        breach = None if entry.access else _containment_breach(detail, authority)
        if breach:
            return _halt_breached_run(ctx, gateway, entry, breach)
        if state in _TERMINAL_STATES:
            from ouroboros.tools.delegate_terminal_evidence import collect_and_deliver_terminal
            return json.dumps(collect_and_deliver_terminal(ctx, rid, detail, authority, entry, gateway),
                              ensure_ascii=False, indent=2)
        last_seq = int(detail.get("lastSeq") or 0)
        pending = _cx_pending(detail)
        if pending and _interactions_are_news(rid, pending, _shown_questions(ctx, rid)):
            # A question the model already saw (this process, or an acknowledged wake before a cold sleep) does not
            # return as news again: a nanny that escalated it sees it beside the run's state, not as a new ask.
            return _waiting_on_user_payload(ctx, rid, state, last_seq, pending,
                                            source_request=entry.work_order_source_request,
                                            source_verification=(custody.work_order_source_verification(entry)
                                                                 if entry.work_order_source_request else {}),
                                            detail=detail, facts=facts)
        # FACTS against premature cancels: how long the run has gone and its real cap, from the
        # durable start row; absent facts (an old row, an unknown run) stay null, never invented.
        started_ts, max_seconds = custody.run_timing(custody.custody_root(ctx), rid)
        started_at = parse_deadline_ts(started_ts)
        return json.dumps(progress.present_payload(
            run_id=rid, state=state, last_seq=last_seq, facts=facts, stage=progress.activity_source(ctx, rid),
            moved=since_seq is not None and last_seq > int(since_seq),
            elapsed_seconds=None if started_at is None else max(0, int(
                (_dt.datetime.now(tz=_dt.timezone.utc) - started_at).total_seconds())),
            max_seconds=max_seconds or None, source=progress.activity_source(ctx, rid, view=True),
            waiting_on_user=bool(summary.get("waitingOnUser")) or bool(pending),
            pending_interactions=_bounded_interactions(pending) if pending else None,
            detail=detail, budget=tool_result_limit("delegate_wait")), ensure_ascii=False, indent=2)
    except ClaudexorUnavailable as exc:
        from ouroboros.tools.delegate_terminal_evidence import retained_terminal_after_gap
        retained = retained_terminal_after_gap(ctx, rid, str(exc.code))
        if retained is not None:
            return json.dumps(retained, ensure_ascii=False, indent=2)
        if exc.observation_timeout:
            # The gateway's per-class reason, not the generic transport code: a read bound that
            # expired against a live daemon is a quiet hole and nothing more, while a socket that
            # carried no answer is the outage the owner is told about once per episode.
            return json.dumps({
                "status": "observation_pending", "run_id": rid,
                "reason": exc.observation_reason or exc.code, "detail": str(exc),
                "waited_sec": time.monotonic() - started, "answered": exc.observation_answered,
                "engine_pool": engine_pool_line(),
            })
        from ouroboros.delegate_collection import _peer_observation_lost, peer_link_loss
        if _peer_observation_lost(entry, exc):  # the body's own account of that loss (its recorded fault)
            return _fail("delegate_wait", "peer_observation_lost", run_id=rid, **peer_link_loss(exc)).text
        return _fail("delegate_wait", exc.code, str(exc), run_id=rid).text
    finally:
        if gateway is not None and not borrowed:
            gateway.close()


_CANCEL_NOTES = {
    custody.CANCEL_CONFIRMED: "VERIFIED terminal: the run has stopped. Partial artifacts are "
                              "preserved by Claudexor; a cancelled run has no verdict.",
    custody.CANCEL_REQUESTED: "The daemon ACCEPTED the cancel but the run is not terminal yet. "
                              "It is still running. Call delegate_wait to confirm it stops.",
    custody.CANCEL_FAILED: "The daemon REFUSED the cancel and the run is still live and still "
                           "mutating. Escalate — this is not a stopped run.",
    custody.CANCEL_CONTAINMENT_FAULT: "CONTAINMENT FAULT: the cancel could not be verified, so an "
                                      "overpowered mutating run MAY STILL BE LIVE. A durable "
                                      "incident was recorded and is surfaced as a critical health "
                                      "invariant until a terminal receipt clears it.",
}


def _delegate_cancel(ctx: ToolContext, run_id: str, reason: str = "") -> ToolResult:
    """Stop a delegated run. Destructive by nature — a cancelled reviewer has no verdict.

    Reports only what a terminal receipt proves. Saying "cancelled" over an unverified
    control is worse than saying nothing: it retires the operator's attention from a run
    that is still writing to a workspace.
    """
    from ouroboros.execution_domain import run_gateway
    from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable
    rid = str(run_id or "").strip()
    if not rid:
        return _fail("delegate_cancel", "missing_run_id", "run_id is required")
    not_mine, entry = _owned_run(ctx, "delegate_cancel", rid)
    if not_mine or entry is None:
        return not_mine or _fail("delegate_cancel", "run_ownership_unknown", "custody unresolved", run_id=rid)
    from ouroboros.delegate_custody_reconcile import note_remote_stop_intent
    intent = note_remote_stop_intent(entry)
    try:
        gateway = run_gateway(entry, ClaudexorGateway, attach=False)
        gateway.handshake()
    except ClaudexorUnavailable as exc:
        from ouroboros.delegate_collection import _peer_observation_lost, peer_link_loss
        if _peer_observation_lost(entry, exc):
            return _fail("delegate_cancel", exc.code, run_id=rid, run_may_still_be_live=True,
                         **peer_link_loss(exc, lost="Cancellation could not reach the linked Ouroboros"))
        return _fail("delegate_cancel", exc.code, str(exc), run_id=rid, **({"stop_intent": intent, "run_may_still_be_live": True} if intent else {}))
    try:
        result = custody.cancel_and_verify(custody.custody_root(ctx), gateway, entry, reason)
    finally:
        gateway.close()
    from ouroboros.place_projection import observe_letter_stop  # a letter's Stop is also its card (no-op otherwise)
    observe_letter_stop(ctx, entry, result)
    outcome = str(result["outcome"])
    payload = {
        "status": outcome,
        "run_id": rid,
        "run_may_still_be_live": outcome != custody.CANCEL_CONFIRMED,
        "accepted": result["accepted"],
        "control_status": result["control_status"],
        "state": result["state"],
        "fault_reason": result["fault_reason"],
        "detail": result["detail"],
        "note": _CANCEL_NOTES.get(outcome, ""),
    }
    if outcome in (custody.CANCEL_FAILED, custody.CANCEL_CONTAINMENT_FAULT):
        # The daemon REFUSED the stop, or the stop could not be verified: a call
        # that reports a run which may still be live and mutating is not a
        # successful call. `confirmed` and `requested` stay successful
        # observations — `requested` IS an accepted command, and `confirmed`
        # with accepted=false over an already settled/absent run is a
        # legitimate no-op, not a failure.
        payload.update(ok=False, host_code=refusal_host_code(outcome))
    return delegate_result(payload)


def _published_entry(core: Any) -> Any:
    """The family's five REGISTERED entries, wrapped in their one string boundary.
    Inside the family a result is a native ``ToolResult``; the handler ABI is
    still ``str``. Publication happens HERE, after every decorator the core ran
    (``exact_start``'s actor/source facts, the wake renderer's spill envelope),
    because the registry's equality gate accepts the published result only when
    its text IS the string the handler returned — an earlier publish inside a
    core is silently discarded. ``functools.wraps`` keeps the core's signature,
    which is what the registry binds arguments against.
    """
    @functools.wraps(core)
    def entry(ctx: ToolContext, *args: Any, **kwargs: Any) -> str:
        return publish_delegate_result(ctx, core(ctx, *args, **kwargs))

    return entry


def get_tools() -> List[ToolEntry]:
    from ouroboros.config import EFFORT_SCALE, get_task_abs_ceiling_sec
    from ouroboros.native_task_wait import SLEEP_MODE_WORDS, SLEEP_MODES

    return [
        ToolEntry("delegate_start", {
            "name": "delegate_start",
            "description": (
                "Start a configured session. schedule_subagent runs API actors or adds a nanny with its own view. "
                "Rounds send your whole view (round facts); time, quota, slots count. Subscription is requested; expired auth, "
                "paid routes or fallback may bill. delegate_wait terminal cost: zero, billed, estimated, undisclosed. "
                "Root/route never widen authority; access only narrows. Engine-scoped runs may not see owner sessions or relay to them. "
                "Read-only: answer; omit folder options. Git writers: no commits; PRIVATE SNAPSHOT unless workspace='in_place' "
                "(your write root). Folders: directory_strategy=direct (default; edits land there, no full rollback) "
                "or copy with nonempty scope_paths. No folder: scope_paths names staged paths or fresh outputs; copy source "
                f"files with input_files (pins git_range; {STAGED_INDEX} at either end). Read delegate_wait.workspace_capture "
                "(full manifest/bytes). Only integrate_delegated_patch applies copies; reject there too. "
                "Only a top-level task can edit one existing user-managed skill (root='skill_payload', bucket, skill_name) in a private snapshot. "
                "Apply updates live payload, stales review. New skills need a manifest. Seeded native: system repo; markerless: external. "
                "knowledge_notes sends whole notes by knowledge_read address, even declared. A scheduled first start uses saved notes by default. "
                "Continue/replace: reselect or send none; [] does not erase history. Unknown start: retry_of without selectors; look up or replay the saved request and receipt. "
                "Direct: subagent_id. Fresh direct start: persistent needs my human's verbatim opt-in. "
                "For Persistent, use one concrete Auto-effort model (ask/agent); omit effort. No fallback. "
                "New assignment: the host attempts a start before the first round; read its receipt. Restores follow the continuation receipt. "
                "New prompt, new run. Empty-prompt replacement needs verified terminal settlement or typed no-run proof. "
                "Continue: continue_from. run_id: delegate_wait/delegate_cancel. Verify output; host verification receipts are yours. "
                "Ordinary refusal: pick a configured alternative, wait, narrow or report blocked. "
                "No extra Claudexor review by default on 3.9.8+ (older/recovered runs may retain it; see engine_version). "
                "Engine review, execution, integration and Ouroboros review differ."
            ),
            "parameters": {
                "type": "object",
                "required": [],
                "properties": {
                "prompt": {"type": "string", "description":
                    "Direct start: a complete standalone task (why the work exists, decisions, material paths); "
                    "the session receives my human's words verbatim, marks, the knowledge outline and notes selected "
                    "with knowledge_notes. Shared input adds claimed and linked note heads, not the whole room. Each "
                    "new start or Continue can carry eligible linked sources' whole rows since their recorded link "
                    "positions, including other people's words as context; the input can grow and repeat. Only a fresh "
                    "ASK start checks a matching catalog text limit and refuses with ranges rather than cutting rows. "
                    "Otherwise the engine can refuse the complete input. The host binds the working directory; "
                    "a path here cannot move it. For another repository, schedule a child there. "
                    "Direct retry_of: omit or pass '' to replay the recorded request; other text must equal "
                    "the original call's. Configured-session retry/replacement: optional advisory coordination "
                    "only, never sent with retry_of; the host supplies the canonical work order."},
                "subagent_id": {"type": "string", "description":
                    "Exact agent_session id from Available subagents, required for direct starts including continue_from. "
                    "Omit for the configured snapshot and retry_of."},
                **computer_request_parameters(),
                "mode": {"type": "string", "enum": ["ask", "plan", "agent"], "description":
                    "Omit to follow access except on fresh assigned starts or when continuing Plan or assigned readonly Agent. "
                    "Ask/Plan are readonly. Plans return questions; clarify with plan, implement with explicit agent within the ceiling."},
                "override_plan_readiness": {"type": "boolean", "description":
                    "Explicitly implement despite open or unverified plan questions; only with continue_from and mode=agent. Recorded before send."},
                "access": {"type": "string", "enum": list(SESSION_ACCESS_LOWERING), "description":
                    "Lower native access. Omit to inherit the captured profile (full for new mutating sessions; ordinary "
                    "continue_from keeps narrower prior access). Plan implementation uses its recorded ceiling. Explicit readonly authority wins. Omit on retry_of."},
                "effort": {"type": "string", "enum": ["auto", *EFFORT_SCALE], "default": "auto", "description":
                    "Model-named effort wins. Otherwise Cyber Pro applies an explicit request as asked; other modes honor the "
                    "owner pin or clamp to helper bounds. auto/omitted keeps the pin or inherits the delegating work's level "
                    "within bounds. The receipt says so. Omit on retry_of."},
                "persistent": persistent_parameter(),
                "root": {"type": "string", "enum": ["active_workspace", "skill_payload"],
                    "default": "active_workspace", "description":
                    "active_workspace (default/omitted): ordinary delegation. skill_payload: one installed "
                    "user-managed payload you can already write, selected by bucket and skill_name."},
                "bucket": {"type": "string", "description":
                    "With root='skill_payload': the payload location "
                    "(external|clawhub|ouroboroshub|user_repo)."},
                "skill_name": {"type": "string", "description":
                    "With root='skill_payload': the exact skill name."},
                "workspace": {"type": "string", "enum": ["copy", "in_place"], "description":
                    "Git writers only. copy (default) gives the run a private copy whose diff you apply or reject. "
                    "in_place lets it work right in your own write root when that is safe, for example while you edit "
                    "nothing there yourself: its edits land at once, nothing is captured for apply or reject, undo is "
                    "through git, and two in-place writers in one folder mix their edits."},
                "directory_strategy": {"type": "string", "enum": ["direct", "copy"], "description":
                    "Folder writers: direct (default; scope optional) edits source without full rollback; copy needs nonempty scope_paths. "
                    "Investigations only copy. Omit geometry for read-only, Ask or Plan."},
                "scope_paths": {"type": "array", "items": {"type": "string"}, "description":
                    "Relative inputs or capture paths; future outputs allowed. ['.'] selects all; so do omission and [] for investigations. "
                    "Without nonempty input_files, a folderless copy can include eligible lineage. Direct capture needs a footprint to claim completeness."},
                "max_seconds": {"type": "integer", "description":
                    "Optional wall-clock ceiling, narrowed by the task deadline and remaining finite execution time; "
                    "omit for no extra ceiling. Reaching it can interrupt useful work; inspect without ending the "
                    "run via a delegate_wait checkpoint. Stop, money and custody stay separate."},
                "continue_from": {"type": "string", "description":
                    "Continue a terminal run worth keeping after cap, quota, crash/restart, cancel or input_required. "
                    "Use your run, a confirmed retry predecessor's, or the predecessor tree's in an owner-created Continue root. "
                    "Requires observed terminal (not settled money), no successor or ambiguous apply. Access never widens except for "
                    "plan implementation under the starter's recorded ceiling. A writer keeps its undisposed private snapshot as "
                    "one cumulative patch replacing the old capture. Payload target/baseline stay; omit selector or repeat exact bucket/name. "
                    "Reuses the session if possible, else briefs a new one with retained evidence; work may repeat. "
                    "Persistent keeps harness and model, even by packet; omit persistent and effort. "
                    "prompt: only new work/answers/corrections; may be empty. For resumable pool_exhausted or a limit with resetsAt, "
                    "await_messages(wake_at=resetsAt) first. Never with retry_of."},
                "continue_carrier": {"type": "string", "enum": ["auto", "packet"], "description":
                    "With continue_from: auto (default) reuses the session where possible; packet starts a new "
                    "session with retained evidence when the old session has gone astray. Omit for plan threads."},
                **attachment_parameters("On the scheduled work order's first start, omitted attachment_paths keep the parent's selection. Reselect for continuations and replacements. Omit both with retry_of."),
                **input_files_parameter("continue_from retains its own new selection; nothing is inherited. Omit with retry_of: its result returns the original receipt."),
                **knowledge_notes_parameter(
                    "Checked before sending. This start includes whole current notes, even with declared input. "
                    "The scheduled work order's first start defaults to its saved selection. Continuations and "
                    "replacements do not inherit it. [] selects none for this start; older text may remain in the "
                    "session. Omit with retry_of: it uses the recorded request and receipt, with no fresh read."),
                "retry_of": {"type": "string", "description":
                    "pending_invocation_id from unknown start (transport failure/lost response). Looks up the accepted run; "
                    "a Resume risk decision makes it lookup-only. Otherwise may replay original bytes under the same key. "
                    "Omit subagent_id or receive a typed conflict; omit persistent too. The recorded actor and arguments "
                    "stay fixed. Prompt is optional. A plain call starts a new invocation even with identical text."},
                },
            },
        }, _published_entry(_delegate_start_entry),
           timeout_sec=120),
        ToolEntry("delegate_wait", {
            "name": "delegate_wait",
            "description": (
                'Wait for ordinary delegated runs ending, asking a question or needing attention. Selecting any reviewer run '
                'refuses the entire wait and names its review surface. An existing terminal, new question or unacknowledged wake '
                'answers immediately. Mail ends the wait and arrives separately at the next request as its sender\'s row. '
                'Otherwise a sleep returns sleep_armed: it starts after this tool batch and yields acting capacity; with no '
                'sleep_mode your process is released after state/obligations save unless named live custody or a conversation '
                'turn keeps it warm. Explicit in_slot keeps the process and same-call result while yielding acting capacity; '
                'warm/cold choose the sleep mode (warm keeps your process, cold releases it). The body observes the runs; their '
                'progress streams to the human without waking you, and an unreachable daemon is told to the owner once per '
                'outage. A selected run\'s terminal, a new question from any run you own, addressed owner/task mail, a direct '
                'child\'s attention/terminal, a cancel, your deadline or the one-shot checkpoint wakes you, and this wait\'s '
                'result is then owed to your next model request: it arrives there as a host notice, with no further call. Each '
                'wake is delivered once and counts as shown only when shown whole. There is no wait window: a wait_sec an old '
                'transcript passes is accepted and sizes nothing. A live run\'s answered read, a question\'s too, adds '
                'observed_activity: its snapshot\'s tool rows and completed compactions, counted; typed where a catalog already '
                'read announces it, else typed_fields says why. No count means unreported; unshown rows are counted, whole at '
                'tool_rows_source, or a state says where. A checkpoint keeps its read\'s facts (observed_status) or refusal '
                'whole (inspection_checkpoint). Without a continuation owner an omitted or in_slot mode waits in-process on the '
                'same sources, and warm or cold answers only what is already there. Context-only place arrivals stay unread '
                'until a genuine wake. A host-confirmed retry successor may retrieve a predecessor\'s proven terminal result; '
                'live control stays with its starter. Usable terminal output returns before pending host capture/accounting; '
                'rereading it is immediate, not a wait for that preparation. A wake\'s leaf_live_input is the route\'s declared '
                "live-input capability ('unknown' when unread). A run that asks its user a question returns IMMEDIATELY as "
                "status='waiting_on_user' with the full question set (interaction/question ids ride WHOLE, never truncated): "
                'answer it with delegate_answer, or raise it with the escalate verb (parent-first) and keep waiting (a question '
                'with a timeout_at benign-declines at the engine timeout; timeout_at=null waits until answered); the payload\'s '
                'continuation=same_session fact means an answer (free_text included, e.g. a peer\'s original you relay) resumes '
                'THIS session, each resumed turn a paid round. async_questions_only=true marks questions that hold nothing: the '
                'agent keeps working, an answer reaches it as its next user message (delivered is that handoff, not proof it '
                'was read), and an unanswered one closes at its timeout_at with nothing sent; an input_required terminal names '
                'continuation=new_physical_run: answer it with delegate_start(subagent_id=..., continue_from=<run_id>, '
                'prompt=<the answers>). An unfinished terminal carries the engine\'s resumable block (cause, resetsAt, '
                'carriers) and one continuity line per continued try. A large terminal result is delivered as a bounded preview '
                'plus an artifact: read output_delivery and finish reading the artifact before you rely on it. A '
                'delegate_message receipt is reconciled HERE: timeline rows with its messageId (message.* receipts, or the '
                'harness status row reading delivered) carry its outcome.'
            ),
            "parameters": {"type": "object", "properties": {
                "run_id": {"type": "string", "description": "One run id; exclusive with runs."},
                "runs": {"type": "array", "items": {"type": "string"}, "description": "Ordinary run ids to supervise; wake on any. Exclusive with run_id."},
                "since_seq": {"type": "integer", "description": "Event cursor: advances past it are recorded as progress."},
                "checkpoint_after_sec": {"type": "integer", "description":
                    (
                        'One-shot future inspection with checkpoint_reason. An earlier wake consumes it. Omit both or use 0 '
                        'with empty reason for none.'
                    )},
                "checkpoint_reason": {"type": "string", "description":
                    "Why one proactive inspection is worth a model call. No repeating cadence."},
                "sleep_mode": {"type": "string", "enum": list(SLEEP_MODES), "description": (
                    "How to wait, as wait_task chooses. Omitted: your process is released once your state is saved, "
                    "unless live custody (named in the result) or a conversation turn keeps it; with no continuation "
                    "owner it waits in this call. " + SLEEP_MODE_WORDS + "What is already there answers at once.")},
            }},
        }, _published_entry(_delegate_wait_entry),  # no lifetime: no outer bound; the wait wakes on controls
           timeout_sec=None if (lifetime := get_task_abs_ceiling_sec()) is None else lifetime + 120),
        ToolEntry("delegate_cancel", {
            "name": "delegate_cancel",
            "description": (
                "Cancel a stuck or misdirected delegated run, never just to hurry it. Partial artifacts "
                "are retained, not a finished verdict/product. Only confirmed proves a terminal receipt; "
                "requested, failed and containment_fault_run_may_still_be_live may still be running. "
                "After verified settlement, preserve useful work with delegate_start(subagent_id=..., continue_from=<run_id>, "
                "prompt=<corrections>), following that tool's selection/authority rules. The engine reuses "
                "the session where possible, else retained evidence; some work may need repeating."
            ),
            "parameters": {"type": "object", "required": ["run_id"], "properties": {
                "run_id": {"type": "string", "description": "Run id from delegate_start."},
                "reason": {"type": "string", "description": "Why you are stopping it."},
            }},
        }, _published_entry(_delegate_cancel), timeout_sec=120),
        ToolEntry("delegate_answer", {
            "name": "delegate_answer",
            "description": (
                "Answer a delegated run's pending interactive question — the status='waiting_on_user' payload from "
                'delegate_wait names the interaction_id and its questions. For terminal plan artifacts omit interaction_id; '
                'this creates a new plan answer turn on the same thread. Only the task that started the run may answer. A '
                'disconnected linked Ouroboros refuses with channel_unavailable; nothing is sent or queued. Answer from held '
                'task context. For a question above your authority (spend, scope, external action), use escalate parent-first, '
                'keep waiting and relay the later mailbox reply here. At timeout_at an unanswered blocking question '
                'benign-declines and the run continues on stated assumptions. Null waits for an answer. '
                'async_questions_only=true, delivery=async: the agent works on. Delivered means handoff as its next user '
                'message; no proof of reading or confirmed source_response. Unanswered async questions close at timeout_at '
                'without sending. Typed outcomes: delivered; already_resolved (the run moved on — do not re-post); not_found; '
                'rejected (a definite engine refusal of these rows — HTTP 400/409/413/422 only — fix them); '
                'subscription_window_exhausted (a distinct outcome carrying reset_at — the answer did NOT land; retry the SAME '
                'answers after reset_at); delivery_unknown (transport died mid-answer — re-check with delegate_wait and NEVER '
                'post a different answer for the same interaction). A run on a route without a mid-run question channel that '
                'ENDS needing input (outcome_facts.reason=input_required) is answered with delegate_start(subagent_id=..., '
                'continue_from=<run_id>, prompt=<the answers>) — there is no rerun/decision verb, and custody stays with you. '
                'For an over-budget work order, pass the host-verified source_response envelope alongside the ordinary answer; '
                'the host checks its exact canonical range before recording coverage.'
            ),
            "parameters": {"type": "object",
                           "required": ["run_id", "answers"],
                           "properties": {
                "run_id": {"type": "string", "description": "Run id from delegate_start."},
                "interaction_id": {"type": "string", "description":
                    "The interaction being answered, from the waiting_on_user payload."},
                "answers": {"type": "array", "items": {"type": "object", "properties": {
                    "question_id": {"type": "string", "description":
                        "The question's id from the waiting_on_user payload."},
                    "selected_labels": {"type": "array", "items": {"type": "string"},
                                        "description": "Labels of the chosen option(s)."},
                    "free_text": {"type": "string", "description":
                        "Free-text answer; omit when options were selected."},
                }, "required": ["question_id"]}, "description":
                    "One row per question you are answering."},
                "reply_to": REPLY_TO_SCHEMA,
                "source_response": {"type": "object", "description":
                    "Only for a partial work-order run: exact canonical source range "
                    "receipt. The host verifies schema=1, kind=source_response, the "
                    "full brief SHA, canonical selector, and text at start_char:end_char "
                    "before delivering it."},
            }},
        }, _published_entry(_delegate_answer), timeout_sec=120),
        ToolEntry("delegate_message", {
            "name": "delegate_message",
            "description": (
                "Place one live message into a delegated run's RUNNING turn (a "
                "correction, a new fact, a redirection) without cancelling it. The starter, "
                "ancestors and same-tree tasks may send context; only the starter controls "
                "answers, cancellation, continuation and integration. The host stamps and "
                "retains the frame before sending; peer messages appear in its journal on "
                "the starter's next receipt, without an extra wake. Capability-gated, never by harness "
                "name: the route's catalog row declares liveInput (mid_turn / "
                "next_tool_boundary / none) and the engine must list the operation; "
                "otherwise the typed outcome is unsupported and nothing is sent. Typed "
                "outcomes mirror the engine: delivered (the harness consumed it in the "
                "live turn; obedience unproved); accepted (the acceptance boundary was "
                "observed; consumption unproved until a timeline row with this message_id reads outcome=delivered); "
                "rejected (an explicit refusal of THIS submission — see reason); "
                "not_active (no live target: terminal/settled run, turn gap, attempt "
                "mismatch, or a PENDING question — answer that with delegate_answer); "
                "unsupported; delivery_unknown (it MAY have landed); not_found. Every "
                "result returns message_id, the delivery identity: pass it back ONLY to "
                "retry the SAME text after delivery_unknown (the engine replays the "
                "stored receipt instead of delivering twice); after any other outcome a "
                "new message needs a NEW id (omit message_id). A message steers only the current "
                "attempt: the host never re-injects it (a continuation keeps it only as the engine's "
                "session history or evidence; my human's rows the host placed ride the next continuation under their own heading), and it "
                "is reconciled on the delegate_wait timeline (message.* rows)."
            ),
            "parameters": {"type": "object", "required": ["run_id", "text"], "properties": {
                "run_id": {"type": "string", "description": "Run id from delegate_start."},
                "text": {"type": "string", "description":
                    "The message, retained verbatim inside a host-stamped JSON frame "
                    "(non-empty; the engine bounds its length)."},
                "reply_to": REPLY_TO_SCHEMA,
                "message_id": {"type": "string", "description":
                    "ONLY the message_id a previous delivery_unknown result returned, to "
                    "replay that exact message under its original key. Omit for a new "
                    "message; never invent one."},
            }},
        }, _published_entry(_delegate_message), timeout_sec=120),
    ]


__all__ = ["get_tools"]


# v7next F2 (D07): moved spans live in their owner leaf; re-exported here
# so this facade stays the single import surface for callers and tests.
from ouroboros.tools.delegate_terminal_evidence import (  # noqa: E402, F401 -- intentional public re-exports
    _NESTED_HOME_NOTE,
    _NO_BOUNDARY_NOTE,
    _access_evidence,
    _containment_breach,
    _containment_evidence,
    _delivered_terminal_payload,
    _record_containment,
    _reported_cost,
    _terminal_payload,
)
