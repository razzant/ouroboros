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
from ouroboros.delegate_resume import BUSY as START_BUSY, UNREADABLE as START_UNREADABLE, checked_start, close_sent_refusal, close_unsent_start, StartHeld, unsent_proof

import datetime as _dt
import functools
import json
import logging
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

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
    in_own_copy, in_place_start, is_in_place_run, placed_workspace, prepare_directory_execution, run_folder_parameters, snapshot_checkout, started_receipt)
from ouroboros.delegate_accepted import APART, apart_note, custody_lead, ended_note, held_apart, recorded_end
from ouroboros.delegate_engine_claims import claim_error_facts, ordinary_sender, start_claim_policy
from ouroboros.delegate_registration_policy import confirm_registration, minted_root, resolve_for_start, retire_unstarted
from ouroboros.delegate_start_claims import PENDING_START_RETRY as _RETRY_HINT, claim_refusal_fields, use_delegate_computer
from ouroboros.delegate_workspace_hold import start_workspace
from ouroboros.delegate_documents import NO_DOCUMENTS, attach_selected_documents, attachment_parameters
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
from ouroboros.delegate_plan import bind_start, plan_facts, start_full_access, start_uses_thread
from ouroboros.delegate_pending import RETRY_INPUTS_UNVERIFIED, submit_start
from ouroboros.delegate_start_claims import (
    _CLAUDEXOR_MAX_SECONDS as _CLAUDEXOR_MAX_SECONDS, MaxSecondsBound as MaxSecondsBound,
    admit_fresh_credit_claim, bounded_max_seconds, claimed_start_request, freeze_start_cap, spent_work_refusal,
)
from ouroboros.persistent_reasoning import effort_parameter, persistent_parameter, sent_fact, start_request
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
    from ouroboros.tool_access_roots import RoomFolderUnavailable
    from ouroboros.consciousness_authority import is_observe_origin
    from ouroboros.presence_authority import presence_ceiling_allows_delegated_surface, presence_ceiling_from_context

    profile = active_tool_profile(ctx)
    if is_observe_origin(getattr(ctx, "task_metadata", {})):
        # Observe can use the delegated harness for research, but never turns it
        # into an in-place writer merely because the caller omitted/raised access.
        return delegated_run_shape(False, "readonly")
    mutating = profile in ("acting_subagent", "external_workspace_task")
    if not mutating and profile in _TOP_LEVEL_PRINCIPAL_PROFILES:
        try:
            mutating = project_room_lens_dir(ctx) is not None
        except RoomFolderUnavailable:
            pass  # A denied room grants no write target; it does not govern observation of an existing run.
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
    from ouroboros.route_spec import is_model_context_selector, session_model_named_effort
    harness, model = target.provider_route, target.model_id  # the harness this start names reads its model
    effort = session_model_named_effort(harness, model) or target.effort
    for key, value in (("model", model), ("effort", effort), ("credentialProfileId", target.credential_ref),
                       ("strictModel", is_model_context_selector(harness, model))):  # a chosen window, or no run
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


def _fresh_start_refusal(ctx: ToolContext, drive: Any, bound: MaxSecondsBound) -> Optional[ToolResult]:
    """What stops a fresh start before it prepares anything: a time bound out of range, the work's own spent limit."""
    if bound.refusal_code:
        return _fail("delegate_start", bound.refusal_code, bound.refusal_detail, definitely_unrun=True)
    if unread := spent_work_refusal(drive, str(ctx.task_id or "")):
        return _fail("delegate_start", unread.pop("reason"), unread.pop("detail"), **unread)
    return None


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
    text = str(prompt or "")
    selector_root = str(root or "").strip()
    retry_token = retry_of or ""  # selectors reached this transport via exact_start
    continuation_token, prior, argument_refusal = _start_argument_refusal(
        ctx, text, selector_root, retry_token, bucket, skill_name, continue_from or "", continue_carrier, mode, override_plan_readiness)
    if argument_refusal:
        return _replace_tool_result(argument_refusal, meta_updates={"operation_outcome": "completed_no_effect"})
    recovering, seconds_basis, bound_at = bool(retry_token), "", None  # a retry's first bound stays in its permission
    drive, bound = custody.custody_root(ctx), None if recovering else bounded_max_seconds(ctx, max_seconds)
    if bound and (refusal := _fresh_start_refusal(ctx, drive, bound)):
        return refusal
    owned_project_id, project_persistent, readonly_root, registration_resolution = "", False, "", None
    invocation_id = snapshot_id = baseline_sha = target_root = authority_source = key = ""
    binding_fingerprint, held, beside, service, request_body = "", None, {}, None, None
    mode_fact: Dict[str, Any] = {}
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
    start_attempted, requested, claimed = recovering, False, False  # Recovery may already own a physical run.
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
        snapshot, snap_error, own_copy = None, None, False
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
                if placed_workspace(ctx, workspace, drive, gateway, authority, target_root, directory_strategy, scope_paths, continuation_token) == "in_place":
                    snapshot, snap_error, resource_ref, run_binding, service = in_place_start(continuation.snapshot, target_root, in_place_scratch(ctx, gateway, route, authority, invocation_id, target_root), own_copy := in_own_copy(ctx, target_root))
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
            sticky = start_uses_thread(continuation, authority, directory_options)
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
            if authority.access == "full":  # a delegated run's own temporary scope is read, never granted
                start_full_access(gateway, drive, continuation, authority, scope_root, readonly_root, root if snapshot else "")
            documents = attach_selected_documents(ctx, gateway, route.route_id, attachment_paths, _document_intent, _document_first_start)
            from ouroboros.held_note_sources import session_selection

            memory = session_selection(ctx)  # one final read after preparation, never on retry_of
            references, host_sources = session_host(ctx, gateway, inputs, target_root=record_auth["target_root"], source_root=root, snapshot=snapshot, own_copy=own_copy, reference=resource_ref,
                                                    payload_skill=payload_skill, service=service, start_owner_rows=None if continuation_token else start_rows, named_notes="" if continuation_token else _named_notes[0],
                                                    prompt_heads=continuation.heads, selection=memory)
            instructions += references
            held = getattr(ctx, "_session_held_heads", None)  # a continuation's prompt prints them, after its instructions are whole
            if continuation.facts:
                # One-shot continueFrom may add packet framing outside the catalog's ordinary ASK budget, and
                # a carrier preference is not proof of retained rows. Plan continuations aren't ASK turns.
                continuation, instructions = bind_continuation_memory(ctx, drive, continuation, authority, run_binding, instructions,
                    execution_root or scope_root, inputs.selection_note, _named_notes[0], memory, linked_sources)
                start_prompt = continuation.prompt
            request_body = _start_request(ctx, route, authority, scope_root, start_prompt,
                                          0, instructions, execution_root, continuation=continuation.request, ephemeral=ephemeral, service_roots=service.roots,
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
            seconds, seconds_basis, bound_at = freeze_start_cap(ctx, gateway, request_body, max_seconds, bound)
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
                if not recovering and "creditApproval" in request_body:
                    admit_fresh_credit_claim(ctx, invocation_id, request_body, max_seconds, seconds, claimed=claimed)
                start_attempted = True  # The durable request is not physical submission.
                return submit_start(ctx, drive, gateway, invocation_id, request_body, recovering=recovering, bound_at=bound_at,
                    evidence=replay_evidence, held=held, linked=linked_sources, workspace=root if snapshot_id else "")
            handle = run_operation(ctx, checked_start(drive, str(ctx.task_id), invocation_id, submit, first=not recovering,
                                                       claimed=claimed, history=history_facts, ordinary=sender))
        run_id = str(handle.get("runId") or handle.get("jobId") or "")
        if not run_id:
            from ouroboros.delegate_invocation import QUEUED_WITHOUT_RUN_ID

            return _fail("delegate_start", QUEUED_WITHOUT_RUN_ID,
                         f"Claudexor returned a queued handle without a run id: {handle!r}",
                         pending_invocation_id=invocation_id, retry_hint=_RETRY_HINT,
                         **service_gap_fact(beside),
                         **_retire_orphaned_registration(ctx, gateway, owned_project_id, project_persistent=project_persistent, history_facts=history_facts,
                             definite_refusal=False, reason=QUEUED_WITHOUT_RUN_ID, invocation_id=invocation_id))
    except BaseException as exc:
        registry_preparation.close()
        # A refused legacy executor admission can close its own new, unsubmitted credit request.
        # Claim-mode exits keep their own durable disposition; a filled slot needs engine proof.
        preworker_credit_refusal = (isinstance(exc, StartHeld) and not claimed and not start_attempted and requested
            and str(exc) in {START_BUSY, START_UNREADABLE} and "creditApproval" in (request_body or {}))
        if isinstance(exc, StartHeld) and not (preworker_credit_refusal or getattr(exc, "claim_create_error", None)
                                               or getattr(exc, "engine_claim", "") == "unsent"):
            return _held_start(str(exc), invocation_id, beside)
        return _settle_failed_start(
            ctx, gateway, exc, recovering=recovering, start_attempted=start_attempted, requested=requested,
            invocation_id=invocation_id, owned_project_id=owned_project_id, project_persistent=project_persistent,
            history_facts=history_facts, registration_resolution=registration_resolution, snapshot_id=snapshot_id,
            request_body=request_body, engine=engine, idempotency_key=key, drive=drive, authority=authority,
            inputs=inputs, beside={**beside, **mode_fact}, preworker_credit_refusal=preworker_credit_refusal)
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
    or a 2xx handle with no run id too) or failure of it means the POST's fate is unknown,
    and a run may well be live against this very registration. An unverified outcome is never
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
    owed to the registration duty (``delegate_registration_policy.retire_unstarted``).
    Without an ``invocation_id`` the start's one closing row is on record already: none is
    written here, and the registration goes by the duty recorded when it was created.
    """
    from ouroboros.worktree_removal import runs_of_snapshot

    if snapshot_id and definite_refusal and not runs_of_snapshot(  # a continuation's predecessor snapshot stays its run's
            custody.custody_root(ctx), snapshot_id):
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
        retired, kept = retire_unstarted(custody.custody_root(ctx), gateway, project_id, resolution=resolution,
                                         publish=publish if invocation_id else None, invocation_id=invocation_id,
                                         task_id=str(getattr(ctx, "task_id", "") or ""))
    elif invocation_id:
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
                         drive: Any = None, authority: Any = None, inputs: Any = None, beside: Any = None,
                         preworker_credit_refusal: bool = False) -> ToolResult:
    """The settlement every start that fails between its route check and its POST reaches once: an entered POST no
    staging gateway or start claim settles itself checks for an accepted run first (``accepted_refused_start``); a
    fresh ordinary continuation rejected pre-admission by a verified producer after
    same-store ``not_found`` settles durably as a sent pre-admission refusal (never ``START_UNSENT``, retaining
    snapshots and owing owned registrations); otherwise only a fresh start whose command is proven unsent closes as
    unsent (once it entered its POST: ``remote_deadline.start_proven_unrun``) and a remote one its engine refused before
    accepting anything as sent (``close_sent_refusal``), before retirement (a Resume decision keeps it lookup-only and
    unknown), while any other entered POST stays pending/unknown (#1241): a request row is not a POST, and a binding
    custody holds of it that nothing ties to this POST is named apart (``bound_elsewhere``). Typed failures answer with
    the refusal; anything else re-raises after cleanup."""
    from ouroboros.delegate_continuation import settle_pre_admission_continuation_rejection
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.remote_deadline import start_proven_unrun

    read_info: Dict[str, Any] = {}  # what the accepted-start read saw (``read_out``): a lookup, a binding elsewhere
    claim_fate, staged = getattr(exc, "engine_claim", ""), getattr(gateway, "stages_workspace", False)
    unrun = start_attempted and start_proven_unrun(exc, recovering=recovering, staged=staged)
    lookup_error = getattr(exc, "claim_create_error", exc)
    if (start_attempted and isinstance(lookup_error, ClaudexorUnavailable) and not (unrun and (staged or claim_fate))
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
    definite = claim_closed or not start_attempted or unrun  # sent != unsent; a replay retains the earlier fate
    sent = bool(unrun) and not claim_fate and getattr(exc, "unsent", None) is not True
    proof = unsent_proof(exc) if unrun else {}
    if definite and requested and not claim_closed:  # its claim's receipt already closed it
        drive_root, member = custody.custody_root(ctx), str(ctx.task_id)
        definite = (close_sent_refusal(drive_root, member, invocation_id, code, history_facts) if sent
                    else close_unsent_start(drive_root, member, invocation_id, code, proof,
                                            {**(history_facts or {}), "project_id": owned_project_id}))
    if preworker_credit_refusal and not definite:
        return _held_start(code, invocation_id, beside)  # no cleanup until the unsent closure lands
    try:
        cleanup = ({} if claim_closed else _retire_orphaned_registration(
            ctx, gateway, owned_project_id, project_persistent=project_persistent,
            history_facts={**(history_facts or {}), **({"start_sent": True} if sent else {})},
            definite_refusal=definite, reason=code, resolution=registration_resolution,  # no id: its one row landed
            invocation_id="" if definite and (proof or sent and not owned_project_id) else invocation_id,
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
    detail = ("The start was refused before submission and its request was closed. A new invocation may be used."
              if preworker_credit_refusal else str(exc))
    return _fail("delegate_start", code, " ".join(filter(None, (detail, apart_note(read_info)))), executor="blocked",
                 reset_at=getattr(exc, "reset_at", ""), **fate, **cleanup, **claim_error_facts(exc))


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
    from ouroboros.config import get_task_abs_ceiling_sec
    from ouroboros.native_task_wait import SLEEP_MODE_WORDS, SLEEP_MODES

    return [
        ToolEntry("delegate_start", {
            "name": "delegate_start",
            "description": (
                "Start an agent session, a run of an outside coding agent such as Codex or Claude Code, and watch it myself. Each "
                "round of mine while it works sends my whole view; a helper that schedule_subagent starts on the same row "
                "watches with a view of its own. The run asks for my human's subscription, but expired sign-in, a paid route or "
                "a fallback may still cost money. Beside my prompt the host can send it, whole, what was said in conversations "
                "linked in this work's notes, other people's words included, at each start and Continue. Leaving them out of the "
                "prompt does not keep them in; schedule_subagent(input_sources='declared') does. "
                "Every call starts a new run, except with retry_of, for a start whose answer was "
                "lost. continue_from goes on with a run that has ended. If I am the nanny of an assignment, the host tried to "
                "start its run before my first round; the receipt is in my first request. "
                "In Git a run that writes works in a private copy: nothing reaches the files until I apply its changes with "
                "integrate_delegated_patch, or I reject them there. With workspace='in_place', the default in my own private copy, and in "
                "a folder without Git unless directory_strategy='copy', it edits the files themselves, and no call takes that back whole. "
                "A run that has ended is neither checked nor reviewed: what it says of its tests is its own word, and only a "
                "check of mine makes a receipt. It may have a home of its own and then neither sees nor reaches the chats that my "
                "human has open in that agent's app."
            ),
            "parameters": {
                "type": "object",
                "required": [],
                "properties": {
                "prompt": {"type": "string", "description":
                    "The whole task in words that stand alone: why the work exists, what is decided, which files matter. The "
                    "run does not see this conversation. The host adds my human's words verbatim, the marks in force, the "
                    "knowledge outline, the notes I name in knowledge_notes and, unless my own input is declared, the opening "
                    "texts of the notes held for this work and of those they link. It tells the run not to commit, push or "
                    "otherwise move Git history. "
                    "A path here moves nothing: the run works in my folder, and for another repository I schedule a helper there. "
                    "With continue_from: only what is new, or ''. "
                    "For the assignment of a nanny (no subagent_id): only advice beside the order that the host sends itself."},
                "subagent_id": {"type": "string", "description":
                    "The exact id of an Agent-session row in Available subagents. A start needs it, with continue_from too; a nanny "
                    "leaves it out for its own assignment, and retry_of takes none."},
                **computer_request_parameters(),
                "persistent": persistent_parameter(),
                "mode": {"type": "string", "enum": ["ask", "plan", "agent"], "description":
                    "ask answers and plan writes a plan, both only reading; agent does the work. Omitted: ask where its access is "
                    "readonly, else agent; an assignment keeps the mode it was given, and a plan run goes on as one. A plan can come "
                    "back with questions: continue it with plan to settle them, with agent to carry it out."},
                "override_plan_readiness": {"type": "boolean", "description":
                    "With continue_from and mode='agent': carry the plan out although questions are open or unverified."},
                "access": {"type": "string", "enum": list(SESSION_ACCESS_LOWERING), "description":
                    "Only lowers what the row and my own rights allow. Omitted: all that they allow; after continue_from the "
                    "earlier run's access if it is narrower, and for carrying out a plan the limit recorded with it."},
                "effort": effort_parameter("The receipt names the level used. Not with retry_of."),
                "root": {"type": "string", "enum": ["active_workspace", "skill_payload"],
                    "default": "active_workspace", "description":
                    "active_workspace (default): my own folder. skill_payload: one installed skill that I may write, named by "
                    "bucket and skill_name; only a top-level task can. The run works in a private copy. Applying it changes the "
                    "live skill, whose review then no longer counts."},
                "bucket": {"type": "string", "description":
                    "With root='skill_payload': external, clawhub, ouroboroshub or user_repo. A skill in native/ that did not "
                    "come with the program counts as external."},
                "skill_name": {"type": "string", "description":
                    "With root='skill_payload': the exact skill name."},
                **run_folder_parameters("For a run", waits="to be applied or rejected", without_right=(
                    " Where my task has no right to write, the run gets a copy all the same, of everything unless scope_paths "
                    "names less, kept as evidence.")),
                "max_seconds": {"type": "integer", "description":
                    "A time limit of the run's own, within my deadline and the time I have left. It cuts work off that is still "
                    "useful; checkpoint_after_sec of delegate_wait looks without ending anything. Omitted: none."},
                "continue_from": {"type": "string", "description":
                    "The id of an ended run whose work goes on, whatever ended it: success, a limit, a crash, a cancel or "
                    "input_required. It is mine, or of the attempt before a retry of this task, or of the work that my human's "
                    "Continue handed to me. The old session goes on where the engine can; otherwise a new one is briefed from what "
                    "was kept, so a step may be done twice. "
                    "A run that writes goes on in the earlier run's private copy if I have not decided on it, and its patch then "
                    "holds the changes of both. Access never widens, except to carry out a plan. After a spent limit it can go "
                    "on from resetsAt; await_messages(wake_at=...) sleeps until then. A skill, and Persistent, come from the "
                    "earlier run. Not with retry_of."},
                "continue_carrier": {"type": "string", "enum": ["auto", "packet"], "description":
                    "With continue_from. auto (default): the old session where possible. packet: a new session from the kept "
                    "evidence, when the old one has gone astray. A plan takes neither."},
                **attachment_parameters("The first start of a nanny's assignment keeps the files its parent chose. A continuation "
                                        "names its own. Not with retry_of."),
                **input_files_parameter("A continuation gets only what this call names. Not with retry_of."),
                **knowledge_notes_parameter(
                    "The first start of a nanny's assignment takes the notes its parent chose. A continuation gets only what this "
                    "call names, though its session may still hold older text. []: none. Not with retry_of."),
                "retry_of": {"type": "string", "description":
                    "The pending_invocation_id of a start whose answer was lost, given alone: the rest comes from the record, and "
                    "any other choice beside it is refused; only prompt may repeat the same words. The host looks for the run; where "
                    "that is safe, it may send the saved request once more under the same key, so one start never becomes two."},
                },
            },
        }, _published_entry(_delegate_start_entry),
           timeout_sec=120),
        ToolEntry("delegate_wait", {
            "name": "delegate_wait",
            "description": (
                "Sleep until a delegated run of mine needs me, without spending model rounds. What is already there answers at "
                "once: a run that has ended, a new question, an earlier wake I have not read. Otherwise the sleep begins after "
                "this batch of calls. I wake when a chosen run ends, when any of my runs asks something, on mail to me, when a "
                "direct helper ends or needs attention, at a cancel, at my deadline and at the checkpoint, if I set one; there is "
                "no other time limit. What woke me reaches my next request by itself, with no further call. Meanwhile the host "
                "watches the runs, shows my human their progress and tells them if the engine cannot be reached. A question I "
                "settle with delegate_answer or pass up with escalate. A run that belongs to a review is not waited for here. "
                "In an answer, a count missing from observed_activity was not reported and is not zero; leaf_live_input says "
                "when the route can take words in, not that the run is alive, and unknown there means not read."
            ),
            "parameters": {"type": "object", "properties": {
                "run_id": {"type": "string", "description": "One run id; not with runs. After a retry of this task, an ended run of the attempt before it too."},
                "runs": {"type": "array", "items": {"type": "string"}, "description": "Several run ids; the first that needs me ends the wait. Not with run_id."},
                "since_seq": {"type": "integer", "description": "last_seq of an earlier answer; only later events count as progress."},
                "checkpoint_after_sec": {"type": "integer", "description":
                    "Seconds until one look at a run that still works, with checkpoint_reason; any earlier wake uses it up. Omit both, or "
                    "0 with an empty reason, for none."},
                "checkpoint_reason": {"type": "string", "description":
                    "Why this one look is worth a model call. It does not repeat."},
                "sleep_mode": {"type": "string", "enum": list(SLEEP_MODES), "description": (
                    "Omitted: the process is released once my state is saved, unless something live keeps it (the answer names it); "
                    "a task that cannot be saved waits inside the call, and warm and cold are refused there. " + SLEEP_MODE_WORDS)},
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
