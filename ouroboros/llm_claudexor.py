"""Caller-owned physical accounting and engine continuation; private CAS precedes ACK.
Dispatch, turn-slot, pricing and engine-version semantics: ARCHITECTURE §6. A target's ``connection``
names the remote engine it runs on (``remote_engines``): the operation opens that engine, its request
manifest records the bound ``engine_ref`` before the create, and every rejoin or recovery reopens
the recorded engine only; a change of engine ends the live turn."""

from __future__ import annotations

import contextlib
import copy
from dataclasses import replace
import hashlib
import json
import re
import logging
import time
from typing import Any, Callable

from ouroboros import _usage_wait, claudexor_credit_dispatch, config, context_fit
from ouroboros.context_budget import ROW_ONLY_HOST_KEYS
from ouroboros._usage_response import ModelResponse, preserve_round_finish
from ouroboros.anthropic_native_custody import scrub_native_custody
from ouroboros.claudexor_daemon import ensure_owned_gateway, owned_engine_version, read_owned_gateway
from ouroboros.claudexor_model_source import (
    LOST_REPLY_WORDS, REPLY_LOST, SOURCE_ID, begun_reply, build_again, cache_choices, explain_unanswered, explain_unoffered,
    keep_within_reach, refuse_replaced_engine, refuse_unkept_choice, remember_boundary, remember_layout,
    replayable_continuation, reply_end, resend_lost_reply, system_placement, unavailable_words, with_cache_options)
from ouroboros.claudexor_model_recovery import (
    capture_flags, lookup_credit_operation, model_operation_usage as _usage, observed_model_result,
    operation_dispatch_facts, processing_failure as _processing_failure, result_rejection)
from ouroboros.credit_admission_evidence import FIELD as CREDIT_ADMISSIONS, from_dispatch
from ouroboros.deadline_utils import llm_transport_timeout_sec
from ouroboros.failure_classification import claudexor_no_model_work
from ouroboros.reasoning_artifacts import ECHO_OWNER_KEY
from ouroboros.reply_wait import engine_wait
from ouroboros.gateways.claudexor import ClaudexorUnavailable, engine_at_least, _READ_TIMEOUT_SEC
from ouroboros.gateways import claudexor_metadata
from ouroboros.gateways.claudexor_metadata import model_gateway, remembered_engine
from ouroboros.llm_claudexor_inputs import (
    InputRoute, ModelInputRefused, accepted_recipient, admit_inline_originals, bind_rebuilt, observe_route, repair_admitted_account, request_account,
    refused_input, require_model_inputs, revalidate_input_account, with_input_requirements)
from ouroboros.llm_attempt import (
    _PhysicalSendNotStarted, _attempt_request, _candidate_before_dispatch, effort_request_facts, physical_attempt_headroom)
from ouroboros.llm_capability_policy import (
    catalog_admits_model as catalog_admits_model, metadata_gateway, model_catalog as model_catalog,
    read_optional_operations, turn_engine_identity)
from ouroboros.send_clock import stamp_clock_note
from ouroboros.llm_substitution import (
    CONTINUATION_ENGINE_KEY, AccountRotation, CapabilityRetry, SubstitutionBudget,
    _redo_allowed as _redo_allowed, binds_continuations, capability_refusal_text, clear_avoided_profiles, first_refusal_stands,
    sought_continuation, substitution_fact)
from ouroboros._usage_wait import awaited_control_reason
from ouroboros.model_wait import (CALLER_BOUNDS, ModelWaitInterrupted, PreparedModelCall, accepted_operation_scope, current_model_wait,
                                  dispatch_deadline_remaining_sec, model_wait_reason, prepared_call_scope, propagate_model_control)
from ouroboros.observability import persist_call, update_call_manifest_metadata
from ouroboros.context_timing import host_step, mark, span_since, timed
from ouroboros.owner_pause import launch_admission, OwnerPauseRefused, model_handed_off
from ouroboros.transport_custody import (PROCESSING_REPLACEMENT, LegacyResumeSend, ProcessingNotStarted, ProviderNotDispatched,
                                         is_processing_refusal, note_standard_retry_answer, processing_replacement_key,
                                         replacing_processing_repair as replacing_processing_repair, single_physical_send_active,
                                         single_send_claim, standard_retry_attempt)
from ouroboros.physical_attempt_context import defer_api_review_paid_stamp, queue_wait_admission
from ouroboros.usage_accounting import (
    PhysicalAttemptCapture, PhysicalAttemptPreconditionFailed, PhysicalAttemptPreparationFailed,
    current_physical_attempt_context, current_usage_scope,
    execute_physical_attempt, last_physical_attempt_capture)
from ouroboros.utils import append_jsonl, sanitize_tool_result_for_log, utc_now_iso

log = logging.getLogger(__name__)
_PROCESSING_PREFERENCES: dict = {}  # each source's processingPreferences per exact engine build and source id


def serving_engine_version(engine: str = "") -> str:
    """The version a previous handshake proved for the engine a target names, no new I/O ("" unproven)."""
    if engine:
        from ouroboros import remote_engines

        return str((remote_engines.published(engine) or {}).get("engine_version") or "")
    return owned_engine_version()


def model_sources(*, processing_view: bool = False, engine: str = "") -> dict:
    """Expose declared model sources and their credential owners, without a routing table. The accounts view is
    optional: where it is not offered the legacy listing answers."""
    gateway = metadata_gateway(engine)
    try:
        if processing_view:
            try:
                from ouroboros.gateways.claudexor import account_catalog_supported
            except ImportError:
                pass  # An older host facade keeps its strict legacy request.
            else:
                if account_catalog_supported(read_optional_operations(gateway.operations), "/v2/model-sources"):
                    return gateway.list_model_sources(view="accounts")
        return gateway.list_model_sources()
    finally:
        gateway.close()


def prepare_processing_target(target: dict) -> dict:
    """Capture the source's advertised transport preference before building bytes, and the cache options of a Claude Code
    call beside it (``with_cache_options``).

    No model eligibility inference: this reads the existing model-source owner, only for explicit intent. A retained
    target is reused by every physical preparation of this logical call. The list is a static declaration of the
    engine build (``claudexor_run_events.declared_live_input`` keeps ``liveInput`` alike) that serves the target, This
    Mac's or a remote one (``claudexor_metadata.serving_build``): one a read found serves later calls on the build that
    answered it (the same before and after the read); a failed read, a missing list, an unknown build or one replaced
    during the read is asked again.
    """
    target = with_cache_options(target)
    if not target.get("processing_preference") or "processing_preferences" in target:
        return target
    connection = str(target.get("connection") or "")
    engine = claudexor_metadata.serving_build(connection)
    known = _PROCESSING_PREFERENCES.get((engine, target.get("source")))  # unknown: none
    if known is not None:
        return {**target, "processing_preferences": list(known)}
    prepared = {**target, "processing_preferences": []}
    try:
        sources = timed("claudexor.processing", model_sources, processing_view=True, engine=connection)
    except ClaudexorUnavailable:
        return prepared
    source = next((row for row in sources.get("sources", [])
                   if isinstance(row, dict) and row.get("id") == target.get("source")), {})
    preferences = source.get("processingPreferences")
    if isinstance(preferences, list):
        prepared["processing_preferences"] = [value for value in preferences if isinstance(value, str)]
        if engine and engine == claudexor_metadata.serving_build(connection):  # unchanged across this read
            _PROCESSING_PREFERENCES[(engine, target.get("source"))] = tuple(prepared["processing_preferences"])
    return prepared


class ClaudexorModelError(RuntimeError):
    """A model-operation fact with its exact role, route and recovery identity."""

    content_policy_denial = False  # Only finish may prove the received, settled denial.
    engine_content_refusal = False  # Only finish may prove a settled request-scoped content refusal.
    begun_reply = None  # ``claudexor_model_source.begun_reply``, read once from the result by finish

    def __init__(self, problem: dict, *, model_role: str = "", operation_id: str = "",
                 route: dict | None = None, unknown: bool = False, same_operation_recoverable: bool = False):
        self.problem = copy.deepcopy(problem)
        self.code = "model_outcome_unknown" if unknown else str(problem.get("code") or "model_operation_failed")
        super().__init__(f"{self.code}: {problem.get('message') or 'Model operation did not complete'}")
        self.body = {"code": self.code} if unknown else self.problem
        context = problem.get("context") or {}
        # Generic engine wrappers retain their custody identity; existing
        # provider-fact readers use type for the more specific vendor refusal.
        vendor_code = context.get("vendorCode")
        self.type = (vendor_code.strip() if not unknown and self.code in {"provider_failed", "invalid_request"}
                     and isinstance(vendor_code, str) else "")
        self.status_code = 0 if unknown else int(context.get("httpStatus") or 0)
        self.reset_at = str(context.get("resetsAt") or "")
        self.retryable = False if unknown else problem.get("retryable") is True
        from ouroboros.failure_classification import claudexor_error_fields
        self.failure, self.failure_cause, self.retry_after_sec, self.other_clean_accounts_available = (
            claudexor_error_fields(problem, unknown=unknown))
        if self.code == "response_rejected":
            # Reconstructed process-boundary errors retain the same local
            # rejection: no unknown outcome or same-request wire repair.
            self.stream_rejected = self.stream_incomplete = True
            self.retryable = False
        self.model_role, self.same_operation_recoverable = model_role, same_operation_recoverable  # the latter: a READ failure; rejoin, never regenerate
        self.operation_id = operation_id
        self.route = copy.deepcopy(route or {})

    @property
    def display_message(self) -> str:
        """Show typed provider details without changing exception classification text."""
        if self.content_policy_denial:
            return CODEX_CONTENT_POLICY_DISPLAY
        if self.engine_content_refusal:
            return CONTENT_REFUSAL_DISPLAY
        if self.code == "model_capability_refused":
            return sanitize_tool_result_for_log(capability_refusal_text(self.problem) or str(self))
        if self.code == "model_source_unavailable":  # the engine's words name its own settings, not where the owner acts
            return sanitize_tool_result_for_log(unavailable_words(self.route.get("source"), str(self), getattr(self, "presend_guidance", "")))
        context = self.problem.get("context") or {}
        fields = (("stage", "stage"), ("errorCode", "cause"), ("reason", "reason"))
        if self.code != "model_outcome_unknown":
            # The event field the code fills when it is this error's own type; otherwise named as reported.
            fields += (("vendorCode", "provider_error_type" if self.type else "vendor_code"), ("parameter", "parameter"))
        details = [
            f"{label}={value.strip()}"
            for key, label in fields
            if isinstance(value := context.get(key), str) and value.strip()
        ]
        if vendor_type := diagnostic_vendor_type(self):
            details.insert(0, f"{DIAGNOSTIC_VENDOR_TYPES[vendor_type]} diagnostic type={vendor_type}")
        # Details lead so a shortened Logs preview still names the refusal.
        return sanitize_tool_result_for_log("; ".join([", ".join(details), str(self)]) if details else str(self))


class ClaudexorModelNotDispatched(ClaudexorModelError, ProviderNotDispatched):
    """A failed prepare before create, or an engine receipt proving dispatch.state=not_started."""


class _ClaudexorProcessingRefused(ProcessingNotStarted, ClaudexorModelError):
    """The provider answered without starting generation; the attempt still ran."""

    def __init__(self, problem: dict, **identity):
        ClaudexorModelError.__init__(self, problem, **identity)
        self.processing_reason = problem["context"]["processingRefusal"]


def _note_limit_failure(problem: Any) -> None:
    from ouroboros.subscription_census import note_limit_failure

    note_limit_failure(problem.get("code") if isinstance(problem, dict) else None, problem)


# The daemon manager's own words before any model create, no refusal of an engine: it did not answer yet, a peer installs it.
DAEMON_UNANSWERED_CODES = frozenset({"daemon_unreachable", "daemon_not_answering", "daemon_starting",
                                     "daemon_descriptor_changed", "runtime_install_in_progress"})


def _reached_no_engine(error: ClaudexorModelError) -> bool:
    """Whether the request found no engine to take it: none answered, or the one there takes no new work."""
    return not error.operation_id and error.code in {*DAEMON_UNANSWERED_CODES, "daemon_stopping", "daemon_recovery_only"}


def daemon_not_delivered(failure: object) -> bool:
    """Whether a recorded failure row (``loop_llm_call``'s ``_last_llm_failure``) is a typed Claudexor prepare
    failure: the own daemon did not answer before create, so no operation exists and nothing was sent or charged.
    The model did not fail; its same-route repeats and wait-first gate (``loop_transport``) read this one fact."""
    return (isinstance(failure, dict) and failure.get("not_dispatched_provider") == "claudexor"
            and failure.get("operation_id") == "" and failure.get("provider_code") in DAEMON_UNANSWERED_CODES)


def presence_refusal_unstarted(error: Exception, round_idx: int) -> bool:
    """Positive no-generation receipt for ALL operations in one physical model call.

    Never fall back to the process-local last capture: it may belong to an
    earlier attempt. The caller separately accumulates this over fallback routes.
    """
    capture = getattr(error, "physical_attempt_capture", None)
    return (round_idx == 1 and isinstance(error, ClaudexorModelNotDispatched)
            and getattr(error, "presence_all_operations_not_started", False) is True
            and isinstance(capture, PhysicalAttemptCapture) and capture.state == "released")


def record_quota_refusal(previous, error, *, all_unstarted=None, preparation=None):
    """Keep only released, positively unstarted sends with a transport-owned quota cause."""
    capture = getattr(error, "physical_attempt_capture", None)
    if preparation is not None:
        current = preparation.physical_attempt_capture
        if capture is not None and getattr(capture, "attempt_id", None) != current.attempt_id:
            previous = None
        error.physical_attempt_capture = capture = current
    if all_unstarted is not None:
        released = isinstance(error, ClaudexorModelNotDispatched) and (
            capture.state if preparation is not None else getattr(capture, "state", None)) == "released"
        error.presence_all_operations_not_started = all_unstarted and released
    if (previous is not None and isinstance(error, ClaudexorModelNotDispatched)
            and model_wait_reason(error, caller_reason=False) == "quota"
            and getattr(error, "presence_all_operations_not_started", False) is True
            and (not error.operation_id or getattr(error, "dispatch_not_started", False) is True)
            and isinstance(capture, PhysicalAttemptCapture) and capture.state == "released" and capture.attempt_id):
        previous = (*previous, capture.attempt_id)
    else:
        previous = None
    error.unstarted_quota_attempt_ids = previous
    return previous


# Only ordinary members of harness-codex's response-diagnostics.ts vendorCodes (#3547).
# cyber_policy has its own refusal projection; unknown diagnostic strings can contain private text.
DIAGNOSTIC_VENDOR_TYPES = {
    "invalid_request": "The provider rejected the request format.",
    "invalid_request_error": "The provider rejected the request format.",
    "invalid_encrypted_content": "The provider rejected the encrypted content.",
    "invalid_value": "The provider rejected a value in the request.",
    "unsupported_parameter": "The provider does not support a requested parameter.",
    "invalid_token": "The provider rejected the access token.",
    "insufficient_quota": "The provider reported insufficient quota.",
    "quota_exceeded": "The provider reported that the quota was exceeded.",
    "usage_limit_reached": "The provider reported that its usage limit was reached.",
    "string_above_max_length": "The provider reported that a string exceeded its length limit.",
    "context_length_exceeded": "The provider reported that the request exceeded the context window.",
    "rate_limit_error": "The provider reported a rate limit.",
    "rate_limit_exceeded": "The provider reported a rate limit.",
    "model_not_found": "The provider could not find the requested model.",
    "model_not_supported": "The provider does not support the requested model.",
    "model_unavailable": "The provider reported that the requested model was unavailable.",
    "resource_unavailable": "The provider reported that a requested resource was unavailable.",
    "request_timeout": "The provider reported that the request timed out.",
    "server_error": "The provider reported a server error.",
    "server_is_overloaded": "The provider reported server overload.",
    "server_overloaded": "The provider reported server overload.",
    "overloaded_error": "The provider reported server overload.",
    "service_unavailable_error": "The provider reported server overload.",
}


def diagnostic_vendor_type(error: object) -> str:
    """A received error's ``diagnosticVendorType`` when it is a documented one (``DIAGNOSTIC_VENDOR_TYPES``), else ""."""
    problem = getattr(error, "problem", None)
    context = problem.get("context") if isinstance(problem, dict) else None
    value = context.get("diagnosticVendorType") if isinstance(context, dict) else None
    return (value if isinstance(value, str) and value in DIAGNOSTIC_VENDOR_TYPES
            and isinstance(error, ClaudexorModelError) and error.code != "model_outcome_unknown"
            and not error.content_policy_denial else "")


CODEX_CONTENT_POLICY_VENDOR_CODE = "cyber_policy"  # engine-owned typed vendor code
CODEX_CONTENT_POLICY_CODES = ("provider_failed", "provider_content_refused")
CODEX_CONTENT_POLICY_DENIED = "codex_content_policy_denied"
CODEX_CONTENT_POLICY_WORDS = "a Codex content-policy denial (the request was received and declined)"
CODEX_CONTENT_POLICY_DISPLAY = "A model declined this request under the Codex content policy."
CONTENT_REFUSAL_DISPLAY = "The provider's content filter stopped this request."
CONTENT_REFUSAL_KINDS = frozenset({CODEX_CONTENT_POLICY_DENIED, "content_filter"})


def is_content_refusal_kind(kind: Any) -> bool:
    """True for every settled or provider content-refusal failure_code across all harnesses."""
    return str(kind or "") in CONTENT_REFUSAL_KINDS


def content_refusal_display(kind: Any) -> str:
    """Neutral model-agnostic display sentence for a content refusal, keeping Codex wording for Codex cyber_policy."""
    return CODEX_CONTENT_POLICY_DISPLAY if str(kind or "") == CODEX_CONTENT_POLICY_DENIED else CONTENT_REFUSAL_DISPLAY


def _proved_codex_content_policy_denial(problem: Any, result: Any, detail: Any, capture: Any) -> bool:
    """Raw received shape only; absent or malformed metadata is ordinary. Read by finish."""
    if not (isinstance(problem, dict) and isinstance(result, dict) and isinstance(detail, dict)):
        return False
    context, dispatch, route = problem.get("context"), detail.get("dispatch"), result.get("route")
    sent = dispatch.get("route") if isinstance(dispatch, dict) else None
    return (problem.get("code") in CODEX_CONTENT_POLICY_CODES and problem.get("retryable") is False
            and isinstance(context, dict) and context.get("vendorCode") == CODEX_CONTENT_POLICY_VENDOR_CODE
            and result.get("outcome") == "failed" and isinstance(dispatch, dict) and dispatch.get("state") == "response_received"
            and isinstance(route, dict) and route.get("source") == "codex" and isinstance(sent, dict) and sent.get("source") == "codex"
            and getattr(capture, "state", None) == "settled")


def _proved_engine_content_refusal(problem: Any, result: Any, detail: Any, capture: Any) -> bool:
    """Settled request-scoped content refusal from any Claudexor harness (Claude, Codex, AGY, etc.)."""
    if _proved_codex_content_policy_denial(problem, result, detail, capture):
        return True
    if not (isinstance(problem, dict) and isinstance(result, dict) and isinstance(detail, dict)):
        return False
    context, dispatch = problem.get("context"), detail.get("dispatch")
    failure = context.get("failure") if isinstance(context, dict) else None
    return (problem.get("retryable") is False
            and isinstance(failure, dict) and failure.get("cause") == "content_refusal"
            and failure.get("scope") in (None, "request")
            and result.get("outcome") == "failed"
            and isinstance(dispatch, dict) and dispatch.get("state") == "response_received"
            and getattr(capture, "state", None) == "settled")


def codex_content_policy_denial(error: object) -> bool:
    """A settled typed Codex denial ends this model's request (no retry, no account penalty); the work walk goes on."""
    return isinstance(error, ClaudexorModelError) and error.content_policy_denial is True


def engine_content_refusal(error: object) -> bool:
    """A settled typed content refusal from any Claudexor engine ends this model's request with zero account penalty."""
    return isinstance(error, ClaudexorModelError) and (
        error.content_policy_denial is True or getattr(error, "engine_content_refusal", False) is True)


def _typed_denial(invocation: _ModelInvocation, result: dict) -> bool:
    """Read the same evidence at admission and finish, without inferring a reason from text."""
    return invocation.detail.get("state") != "cancelled" and _proved_codex_content_policy_denial(
        result.get("problem"), result, invocation.detail, invocation.capture)


def _typed_engine_content_refusal(invocation: _ModelInvocation, result: dict) -> bool:
    """Settled content-refusal proof across all Claudexor sources, preserving cancellation priority."""
    return invocation.detail.get("state") != "cancelled" and _proved_engine_content_refusal(
        result.get("problem"), result, invocation.detail, invocation.capture)


def _ends_on_content_denial(error: ClaudexorModelError, capability: CapabilityRetry) -> bool:
    """Keep any earlier correlated attempt ids before ending this model call."""
    if not engine_content_refusal(error):
        return False
    own = getattr(getattr(error, "physical_attempt_capture", None), "attempt_id", "")
    if capability.attempts:
        error.ledger_attempt_ids = list(dict.fromkeys([*capability.attempts, *([own] if own else [])]))
    return True


def propagate_model_error(error: Exception) -> None:
    """Preserve control/resource waits and unknown custody across helper fallbacks. A Stop or a Pause that ended a
    preparation is the same typed control as from the send; a helper's own spent window stays the helper's."""
    from ouroboros.transport_custody import outcome_unknown_on_chain

    if getattr(error, "control_reason", "") not in {"deadline", "execution_deadline"}:
        propagate_model_control(error)
    if isinstance(error, ModelWaitInterrupted) or (
            isinstance(error, ClaudexorModelError) and (
                error.code in {"model_outcome_unknown", "model_operation_interrupted"}
                or model_wait_reason(error) or outcome_unknown_on_chain(error))):
        raise error


class ModelTurnState:
    """One caller-owned slot holding the engine's current active-turn envelope.

    A reprepared send is the SAME logical turn, so the slot survives the
    existing deep copy of a call's keyword arguments by identity: the copy IS
    this object, which is what lets a quota wait, a connection rejoin or a
    context rebuild update the ORIGINAL owner instead of a fork. Beside it stand
    only where Claude Code's last answered request ended its repeated rows
    (``boundary``), the form its start took on each connection (``layouts``) and
    the work's own usage, which every saved state keeps and which names the round
    a request was asked twice in, for a lost reply (``RESENT_ROUND_KEY``) or for
    another model's answer (``REDONE_ROUND_KEY``) — no route comparison, no
    expiry, no history.
    """

    __slots__ = ("envelope", "engine", "identity", "boundary", "layouts", "usage")

    def __init__(self, envelope: dict | None = None, engine: str = ""):
        self.envelope = envelope
        self.engine = engine  # the engine the envelope belongs to ("" = owned)
        # That engine's full identity as the dispatch bound it (``turn_engine_identity``; "" = owned): a connection
        # name re-pointed at another address, home or store is another engine, and its token never goes there.
        self.identity = ""
        self.boundary = None  # (rows, their digest): ``claudexor_model_source.remember_boundary``
        self.layouts = {}  # connection -> "split" or "unsplit": ``claudexor_model_source.remember_layout``
        self.usage: dict = {}  # the loop's own (``run_llm_loop``): a Pause saves it and its Resume enters the same round

    def __deepcopy__(self, memo):
        return self

    def __repr__(self) -> str:
        # This reaches private call logs; the opaque value itself never does.
        return f"ModelTurnState(active={self.envelope is not None})"


def turn_state_for_route(slot: ModelTurnState | None, provider: str) -> ModelTurnState | None:
    """Keep the slot only while the dispatch stays on this transport.

    A send that leaves for a direct API or local route ends the active turn at
    the caller, and returning later starts a fresh one rather than reviving a
    token the engine no longer owns.
    """
    if slot is not None and str(provider or "") != "claudexor":
        slot.envelope = None
        return None
    return slot


# The round's own scratch on its target (as its requested effort is), never part of a send copy: the identity that issued
# the newest continuation its messages carry on the target's connection, proven before any upload whether or not the
# caller keeps a turn slot (a reviewer's tool rounds keep none: ``_ModelInvocation.bind_engine_identity``).
_CONTINUATION_ISSUER = "_continuation_issuer"


def bind_continuation_engine(message: Any, identity: str) -> None:
    """Record on a remote engine's answer the engine identity (``turn_engine_identity``) that issued its native
    continuation and the account its route names, so a conversation restored into a fresh turn slot stays bound to
    that engine as a live one is. The owned engine ("") records nothing."""
    native = message.get("nativeContinuation") if isinstance(message, dict) else None
    if identity and isinstance(native, dict) and isinstance(native.get("route"), dict):
        native["route"][CONTINUATION_ENGINE_KEY] = json.loads(identity)


def bind_turn_engine(slot: ModelTurnState | None, target: dict) -> None:
    """A dispatch on another engine than the slot's ends that turn: a token another engine holds is never sent here,
    and the slot then belongs to this engine (a route the owner switched, whose history the loop also leaves behind at
    its switch seam). Within one engine name the slot keeps the engine identity it first dispatched on: the gateway
    proves it before anything is uploaded (``_ModelInvocation.bind_engine_identity``)."""
    if slot is None:
        return
    engine = str(target.get("connection") or "")
    if getattr(slot, "engine", "") != engine:
        slot.envelope, slot.engine, slot.identity = None, engine, ""


def _requested_turn_state(slot: ModelTurnState | None, engine: str = "", source: str = "") -> tuple[bool, dict | None]:
    """(opted in, value to send) for one request, honoring the serving engine's schema floor. Claude Code has no active
    turn: another source's envelope is not sent there and leaves the slot with Claude Code's answer (``adopt_turn_state``)."""
    if slot is None or not engine_at_least(serving_engine_version(engine), config.CLAUDEXOR_MODEL_TURN_STATE_MIN_VERSION):
        return False, None
    return True, None if source == SOURCE_ID else copy.deepcopy(slot.envelope)


def adopt_turn_state(slot: ModelTurnState | None, payload: dict, result: dict) -> None:
    """Take the active-turn envelope from a DISPATCHED durable result.

    This seam adopts a new envelope only for a result the engine proved
    terminal on a request that ASKED about the turn. A legacy-shaped exchange —
    the shape the version floor sends whenever the serving engine is unproven —
    carries no ``nativeContinuation`` field either way, so its result is SILENCE
    about the turn, not a disclaimer that one ended: it leaves a live token
    exactly where it was (BIBLE P1). Within an opted-in request an absent result
    field leaves the turn with no state rather than inventing one, while a
    not-dispatched or unknown outcome never reaches here at all.
    """
    if slot is None or "nativeContinuation" not in payload:
        return
    envelope = result.get("nativeContinuation")
    slot.envelope = copy.deepcopy(envelope) if isinstance(envelope, dict) else None


def cache_key_for_model(model: str) -> str:
    """The Codex prompt-cache key every main-loop execution of this install shares.

    The Codex backend reuses a cached prefix across conversations only when both
    ``prompt_cache_key`` and the ``session_id`` header match (the adapter sets
    both from ``cacheKey``), and per-conversation turn states stay valid under a
    shared session (measured 2026-09-17). One key per data root and model
    therefore lets a new task, child or consciousness cycle be served the
    governance prefix it shares with its predecessors on its very first round,
    instead of paying it cold under a per-execution key — once ``_request`` has
    projected the declared prefix into its own input item. Empty for every other
    provider: API-compatible lanes keep their prefix-derived session identity.
    Re-measure cache reads and turn state across two conversations before changing the
    key's scope: a stale fact pays cold prefixes or breaks turn state.
    """
    from ouroboros.provider_models import provider_for_model

    if provider_for_model(model, use_local=False) != "claudexor":  # the key of a network send; a local one has none
        return ""
    label = re.sub(r"[^A-Za-z0-9._-]+", "-", str(model).rsplit("=", 1)[-1]).strip("-")[:40] or "model"
    digest = hashlib.sha256(f"{config.DATA_DIR}\0{model}".encode("utf-8")).hexdigest()[:16]
    return f"ouroboros-{label}-{digest}"


def _request(target: dict, messages: list, tools: list | None, parameters: dict) -> dict:
    from ouroboros.llm_messages import HOST_ONLY_MESSAGE_KEYS, _MessageShapingMixin, project_declared_system_prefix

    target["requested_reasoning_effort"] = parameters.get("reasoning_effort")
    for name in ("response_format", "allow_server_web_search", "bypass_response_cache"):
        if parameters.get(name) or (name == "response_format" and parameters.get(name) is not None):
            raise ClaudexorModelError({"code": "unsupported_parameter", "message": f"Claudexor model transport does not support {name}.",
                                       "context": {"parameter": name}}, model_role=parameters.get("model_role", ""))
    refuse_unkept_choice(parameters, tools, target["source"])
    # Only known host and foreign-provider metadata leave the send copy; native payloads and tool schemas go as given.
    # For every source; measured on Codex: a donor's cached prefix is shared only up to an input-item end (33,024 vs 213,888).
    slot = parameters.get("model_turn_state")
    if slot is not None and parameters.get("prospective"):
        slot = copy.copy(slot)  # a price sends nothing: the live turn keeps its engine and its token
    prepared = project_declared_system_prefix(target, scrub_native_custody(
        _MessageShapingMixin._normalize_system_message_placement(messages)), placement=system_placement(slot, target))
    options = cache_choices(target, prepared)  # from the marks the loop below takes off the send copy
    issued = ""  # the engine (identity) that issued this conversation's newest continuation on this connection
    for index, message in enumerate(prepared):
        native = replayable_continuation(message, target["source"], index)  # Claude Code replays no other route's turn
        issuer = native["route"].pop(CONTINUATION_ENGINE_KEY, None) if isinstance(native, dict) and isinstance(
            native.get("route"), dict) else None  # the host's own record never reaches an engine
        if isinstance(issuer, list) and issuer and issuer[0] == str(target.get("connection") or ""):
            issued = json.dumps(issuer)
        for name in (*HOST_ONLY_MESSAGE_KEYS, *ROW_ONLY_HOST_KEYS,  # the seal's row mark too
                     "reasoning", "reasoning_details", "reasoning_content", "response_id", "stop_reason"):
            message.pop(name, None)
        # A direct provider's refusal is assistant content, not routing metadata.
        # Preserve both text parts verbatim when a response carries both fields;
        # keep the original history untouched and translate only the send copy.
        refusal = message.pop("refusal", None)
        if refusal:
            if not isinstance(refusal, str):
                raise ClaudexorModelError({"code": "invalid_request", "message": "Assistant refusal must be text."})
            content = message.get("content")
            if not content:
                message["content"] = refusal
            else:
                parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
                message["content"] = [*parts, {"type": "text", "text": refusal}]
        content = message.get("content")
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict):
                for name in HOST_ONLY_MESSAGE_KEYS:
                    block.pop(name, None)
        if message.get("role") == "tool" and isinstance(content, list) and content and all(
            isinstance(block, dict) and block.get("type") == "text" for block in content
        ):
            message["content"] = context_fit.extract_plain_text_from_content(content)
    work = getattr(current_model_wait(), "tool_context", None)
    account = request_account(target, prepared, parameters, work=work)
    options.update({wire: parameters[key] for key, wire in (("reasoning_effort", "reasoningEffort"), ("temperature", "temperature"), ("cache_affinity", "cacheKey"), ("service_tier", "serviceTier")) if parameters.get(key) is not None and parameters.get(key) != ""})
    from ouroboros.compatible_profiles import reconcile_ultrafast_processing
    from ouroboros.route_spec import harness_model_named_effort
    if named_effort := harness_model_named_effort(target["source"], target["resolved_model"]):
        options["reasoningEffort"] = named_effort
    processing = reconcile_ultrafast_processing(target, parameters, account, work)
    if processing and processing in target.get("processing_preferences", []):
        options["processingPreference"] = processing
    # A copy rebuilt from an already stripped send copy (a substitution's re-request) keeps the round's issuer.
    target[_CONTINUATION_ISSUER] = issued or str(target.get(_CONTINUATION_ISSUER) or "")
    bind_turn_engine(slot, target)
    if slot is not None and issued and not getattr(slot, "identity", ""):
        # A slot that has not dispatched yet (a new loop: a cold restore's) belongs to the engine that issued this
        # conversation, so ``bind_engine_identity`` refuses another engine behind the same name before any upload.
        slot.identity = issued
    opted_in, turn_state = _requested_turn_state(slot, str(target.get("connection") or ""), target["source"])
    built = {"source": target["source"], "model": target["resolved_model"], "account": account,
            "messages": prepared, "tools": _wire_ordered_tools(tools),
            # Absent is the legacy stateless shape; explicit null opts into an
            # active turn that has no captured state yet.
            **({"nativeContinuation": turn_state} if opted_in else {}),
            "toolChoice": copy.deepcopy(parameters.get("tool_choice", "auto")), "options": options}
    keep_within_reach(slot, built)
    return with_input_requirements(built, target)


def _wire_ordered_tools(tools: list | None) -> list:
    """Copies of the schemas in name order, as the OpenAI-shaped transports send them (#3898).

    The registry's order moves when a skill reloads, an MCP server lists again or an extension is
    enabled; sorted, the same set always sends the same bytes. Nothing else of a schema changes,
    and the caller's list and objects are left as they were."""
    ordered = copy.deepcopy(tools or [])
    ordered.sort(key=lambda item: str(((item or {}).get("function") or {}).get("name") or ""))
    return ordered


def _engine_silent(error: ClaudexorUnavailable, engine: str) -> bool:
    """Whether the engine has not answered yet, against a refusal (a server ``engine``'s 503 is one). An answer that
    broke off after its headers is none yet, whichever success it announced."""
    cut_off = error.observation_timeout and not error.observation_answered
    return cut_off or error.status_code in ((0,) if engine else (0, 503)) and (
        error.observation_timeout  # the read bound spent
        or error.code in {*DAEMON_UNANSWERED_CODES, "daemon_recovery_only", "poll_wall_timeout"})


def _silent_to_the_end(error: ClaudexorUnavailable, engine: str) -> ClaudexorUnavailable:
    """What ends a call whose engine was silent (``_engine_silent``) for all its time: this computer's is the unanswered
    engine every later reader knows by its code, its own code kept in the words; a server ``engine``'s error stays."""
    return error if engine or error.code in DAEMON_UNANSWERED_CODES else ClaudexorUnavailable(
        "daemon_not_answering", f"{error.code}: {error}")


def observe_inline_inputs(route: InputRoute) -> tuple:
    """The send's metadata only (``observe_route``), before reading the originals competing for its decoded-byte budget,
    on the route's engine started and waited for as the send itself does (``_ModelInvocation.reach``). A refusal is the
    reader's; Stop, or an engine silent for the whole call, ends the send as at its own opening, within the same bounds
    of its caller: nothing is left out of it because its engine slept."""
    call = _ModelInvocation({"connection": route.connection}, {}, CALLER_BOUNDS.get())
    try:
        observed = call.reach(lambda operations, left: observe_route(call.gateway, operations, route, left, call.check_control))
        call.check_control()  # the last catalog read may have spent the window before the original is read
        return observed
    except ClaudexorUnavailable as error:
        call.check_control()  # expiry belongs to the caller even when the engine's own timeout coincides
        if not _engine_silent(error, route.connection):
            raise
        raise ClaudexorModelNotDispatched({"code": error.code, "message": str(error)}) from None
    finally:
        call.close()


class _ModelInvocation:
    """Custody of one temporary gateway and one caller-identified operation."""

    def __init__(self, target: dict, payload: dict, parameters: dict, *, included_only: bool = False):
        self.target, self.payload = target, payload
        standard = parameters.get("_processing_submission") == "standard"
        self.standard_retry = standard_retry_attempt() if standard else None
        self.model_turn_state = parameters.get("model_turn_state")
        self.role = str(parameters.get("model_role") or "")
        self.account_override = parameters.get("model_account_override")
        self.output_reserve = int(parameters.get("max_tokens") or 0)
        self.timeout = llm_transport_timeout_sec(parameters.get("timeout"))
        self.gateway = None
        self.operation_id = ""
        self.invocation_id = ""
        self.request_ref: dict = {}
        self.response_ref: dict = {}
        self.retained: dict = {}
        self.retention_error = ""
        self.root = config.DATA_DIR
        self.task_id = ""
        self.capture = None
        self.detail: dict = {}
        self.credit_observation: dict = {}
        self.poll_control = parameters.get("model_poll_control")
        self.operation_observer = parameters.get("model_operation_observer")
        self.last_observation: dict = {}
        self.request_manifest_ref: dict = {}
        self.create_attempted = False
        self.row_engine = None  # the engine build whose binding of its row this send rests on (``binds_row``)
        self.posted = False  # its create was handed to a gateway: from then on it may be accepted
        self.native_credit_boundary = payload.get("source") == "codex" and not (
            target.get("connection") or target.get("settings_test"))
        self.create_stamp = None
        self.create_options: dict = {}
        self.input_evidence: dict = {}  # populated by ``require_model_inputs``
        self.credit_operations: list | None = [] if self.native_credit_boundary and not included_only else None
        self.outage_episode = None

    def check_control(self, *, starting=False, before_create=False, before_upload=False):
        """The caller supplies deadline/cancel policy; this seam transports it. Once a create may have been
        accepted, a helper's send window no longer applies: only the caller's own deadlines and controls end it."""
        if not self.create_attempted and not model_handed_off(self.invocation_id):
            reason = awaited_control_reason(poll=self.poll_control)
        else:
            with accepted_operation_scope():
                reason = self.poll_control() if self.poll_control else None
                if not reason and (waiter := current_model_wait()) is not None:
                    reason = waiter.control_reason(strict_current=True) if before_create else waiter.control_reason()
        if not reason and not self.create_attempted:
            # The first create is this route's send, so a caller's bound holds up to it even with no wait owner to
            # read it. A repeated create only rejoins its idempotent operation; a running one is never cancelled.
            remaining = dispatch_deadline_remaining_sec()
            if remaining is not None and remaining <= 0:
                raise _PhysicalSendNotStarted("deadline")
        if not reason and not self.create_attempted:  # nothing created yet: this work's routing rules (``lead_send``)
            from ouroboros.route_rules import refuse_in_flight
            refuse_in_flight(lambda problem: self.bind_credit_error(ClaudexorModelNotDispatched(problem, model_role=self.role)))
        if not reason and starting:
            try:
                admission = (contextlib.nullcontext() if model_handed_off(self.invocation_id)
                             else launch_admission(current_usage_scope()))
                with admission:
                    self.create_attempted = True
            except OwnerPauseRefused as exc:
                reason = str(exc)  # prior create_attempted remains unknown, never unsent
        if not reason:
            if (before_upload or starting and not self.posted) and self.role in ("model_router", "plugin_tool"):
                if readmit := queue_wait_admission():
                    readmit()  # fresh plugin consent after discovery/launch admission, never on an operation rejoin
            return
        cancellation = "not_requested"
        if self.operation_id:
            try:
                self.gateway.cancel_model_operation(self.operation_id, reason_code="host_cancelled")
                cancellation = "requested"  # a POST never proves terminality
            except Exception:
                cancellation = "unconfirmed"
        problem = {"code": "model_operation_interrupted", "message": "The caller interrupted model-result waiting.",
                   "context": {"control_reason": reason, "cancellation": cancellation}}
        cls = ClaudexorModelError if self.create_attempted else ClaudexorModelNotDispatched
        error = cls(problem, model_role=self.role, operation_id=self.operation_id,
                    route=(self.detail.get("dispatch") or {}).get("route"))
        self.bind_credit_error(error)
        error.control_reason = reason
        if self.capture is not None:
            error.physical_attempt_capture = self.capture
        raise error from None

    def open(self, reservation) -> None:
        """Reach this call's engine, its recipient consented and its identity bound, before any byte of its request."""
        self.invocation_id = reservation.attempt_id
        self.root = reservation.drive_root
        scope = current_usage_scope()
        self.task_id = scope.task_id if scope else ""

        def admitted(operations: list, left: float) -> list:
            self.admit_role()  # what this call carries must be consented for the recipient reached
            self.input_evidence = require_model_inputs(self, operations, left)
            self.bind_engine_identity()  # the engine that proved the files is the one the turn is bound to and uploads to
            return operations

        try:
            operations = self.reach(admitted)
            self.create_options = capture_flags(operations)
            if self.credit_operations is not None:
                self.credit_operations = operations
        except ClaudexorUnavailable as error:
            problem = {"code": error.code, "message": str(error)}
            if isinstance(error, ModelInputRefused):
                problem["context"] = {"modelInput": error.reason}
            raise ClaudexorModelNotDispatched(problem, model_role=self.role) from None

    def reach(self, read: Callable[[list, float], Any]) -> Any:
        """``read(operations, remaining)`` on this call's engine, started if it is this computer's. An engine that starts
        or recovers is waited for in turns, so Stop is heard and the chat told why; it answers once ``read`` is done."""
        self.check_control()
        from ouroboros.model_concurrency import engine_wait_turn
        started, noted, last_error = time.monotonic(), None, None
        deadline, engine = started + self.timeout, str(self.target.get("connection") or "")

        def left() -> float:  # no read outlasts the caller's window either
            own, window = deadline - time.monotonic(), dispatch_deadline_remaining_sec()
            return own if window is None else min(own, window)

        while True:
            remaining = left()  # read first: a window that spent it is named by the check
            self.check_control()
            if remaining <= 0:
                raise _silent_to_the_end(last_error or ClaudexorUnavailable(
                    "daemon_not_answering", "Call deadline elapsed before model creation"), engine)
            turn, bound = min(remaining, config.CLAUDEXOR_STARTUP_WAIT_SEC), min(remaining, _READ_TIMEOUT_SEC)
            try:
                self.gateway = (timed("daemon.gateway", metadata_gateway, engine, timeout_sec=bound) if engine
                                else timed("daemon.gateway", model_gateway, lambda: ensure_owned_gateway(
                                    admission_wait_sec=min(turn, config.CLAUDEXOR_ADMISSION_WAIT_SEC),
                                    startup_wait_sec=turn)))
                remaining = left()
                self.check_control()
                if remaining <= 0:
                    raise ClaudexorUnavailable("daemon_not_answering", "Call deadline elapsed before model creation")
                operations = read_optional_operations(  # two optional evidence flags; refusals are handled below
                    lambda: timed("daemon.operations", self.gateway.operations, timeout_sec=min(remaining, bound)))
                self.check_control()
                result = read(operations, left())
                engine_wait(None)
                return result
            except ClaudexorUnavailable as error:
                if not _engine_silent(error, engine):
                    engine_wait(None)  # a refusal is its answer too
                    raise
                if left() <= 0:  # the caller may be done before this call's transport time
                    self.check_control()
                    raise _silent_to_the_end(error, engine) from None
                last_error, noted = error, engine_wait_turn(started, noted, error.code, engine)
                engine_wait(time.monotonic() - started, sent=False)
                self.close()
                time.sleep(min(config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC, max(0, left())))

    def binds_row(self, reservation) -> bool:
        """Whether the engine this very send reaches is known to dispatch it only to the account of the row it carries
        (``llm_substitution.binds_continuations``), asked once that engine is open and before the send is checked: to an
        engine not known to, it is a request that rests on no row. Its create stays there (``hold_row_engine``)."""
        self.open(reservation)
        reached = remembered_engine(self.gateway)
        self.row_engine = reached if binds_continuations(reached) else None
        return self.row_engine is not None

    def hold_row_engine(self) -> None:
        """Before each create of a send that rests on its row (``binds_row``): only that engine build creates it, as
        proven now for the gateway the create goes through (``remembered_engine``). Before any was handed over nothing
        was sent: a fresh attempt opens the engine anew. One handed over may be accepted, and only that build rejoins
        it: none proven yet is the same control outage, another build leaves the outcome unknown."""
        if self.row_engine is None or (reached := remembered_engine(self.gateway)) == self.row_engine:
            return
        if not self.posted:
            raise self.error({"code": "daemon_descriptor_changed",
                              "message": "The engine this send was checked on was replaced before its create."})
        if reached is None:
            raise ClaudexorUnavailable("daemon_unreachable", "No current normal handshake names the engine yet")
        raise self.error({"code": "model_engine_replaced", "message": "Another engine build stands where this operation "
                          "may have been created; it is not asked to create it."}, unknown=True, rejoinable=True)

    def prepare(self, reservation, *, canonical_bytes: bytes, sha256: str, size_bytes: int):
        if self.gateway is None:
            self.open(reservation)
        self.check_control(before_upload=True)  # also on an engine opened earlier (``binds_row``)
        try:
            admit_inline_originals(self)  # a server engine's media consent, read again right before the first byte
            revalidate_input_account(self.target, self.payload, self.role, self.account_override)
            refuse_replaced_engine(self.target, self.payload, self.gateway)
            self.request_ref = timed("daemon.upload", self.gateway.upload_model_request, canonical_bytes, sha256=sha256,
                                     size_bytes=size_bytes, idempotency_key=self.invocation_id)
            self.request_manifest_ref = persist_call(self.root, task_id=self.task_id, call_id=f"{self.invocation_id}_model_request",
                         call_type="llm_claudexor_request", payload=self.payload, keep_raw=True,
                         manifest={"invocation_id": self.invocation_id, "request_ref": self.request_ref,
                                   "model_role": self.role, **self.engine_binding(), **self.create_options,
                                   **self.input_evidence, **({} if self.standard_retry is None
                                      else {"standard_retry": self.standard_retry})})["manifest_ref"]
            host_step("daemon_upload")
        except ClaudexorUnavailable as error:
            raise ClaudexorModelNotDispatched({"code": error.code, "message": str(error)}, model_role=self.role) from None

    def admit_role(self) -> None:
        """On a server engine, what this call carries must be consented for the recipient its gateway actually reached
        (``remote_recipients.admit_send``), refused typed before upload. A confirmed placement also binds the engine."""
        from ouroboros.delegate_start_claims import check_computer_gateway, check_computer_model_gateway
        from ouroboros.remote_recipients import admit_send

        check_computer_model_gateway(self.gateway, self.role, current_model_wait())
        if "_processing_recipient" in self.target:
            check_computer_gateway(self.gateway, {"recipient_digest": self.target["_processing_recipient"]})
        admit_send(self.gateway, self.target, self.role, waiter=current_model_wait())

    def bind_engine_identity(self) -> None:
        """Bind the task's turn slot to the engine identity it first dispatches on, and keep it there. The same
        connection name re-pointed at another address, home or store is another engine: everything this conversation
        holds from the first (its native continuations, the account it prefers, its turn token) was issued there, so a
        later request of the task is refused before its upload, typed, and nothing reaches the other engine. A new task
        binds to the engine its connection names then; a restored conversation's fresh slot was already bound by
        ``_request`` to the engine its continuations name (``bind_continuation_engine``). The engine that issued the
        continuations a request carries (``_request`` records it on the round's target) is proven the same way with or
        without a slot: a caller that keeps none (a reviewer's tool rounds) uploads them to that engine only. Both
        compare the identity this gateway's handshake already proved; no further read is made. The owned engine's
        identity is "" as before, and an unstamped (legacy) conversation is sent as before."""
        slot = self.model_turn_state
        actual = turn_engine_identity(self.gateway)
        held = (getattr(slot, "identity", "") if slot is not None else "",
                str(self.target.get(_CONTINUATION_ISSUER) or ""))
        if any(identity and identity != actual for identity in held):
            raise ClaudexorUnavailable("model_turn_engine_changed", "This task's conversation runs on the engine its "
                                       "connection named when it began, and that connection now reaches another "
                                       "engine (another address, home or store); nothing was sent there. A new task "
                                       "starts on it; pointing the connection back resumes this one.")
        if slot is not None:
            slot.identity = actual

    def engine_binding(self) -> dict:
        """``{"engine_ref": ...}`` of a remote engine this operation is bound to; ``{}`` for the owned engine."""
        ref = getattr(self.gateway, "engine_ref", None)
        return {"engine_ref": dict(ref)} if isinstance(ref, dict) and ref.get("kind") == "remote" else {}

    def reopen(self):
        """This operation's own engine again (a rejoin never moves to another one)."""
        binding = self.engine_binding().get("engine_ref")
        if binding:
            from ouroboros.remote_engines import bound_gateway
            return bound_gateway(binding)
        return read_owned_gateway()

    def observe_operation(self, *, accepted: bool = False, phase: str = "") -> None:
        """Publish changed custody/activity facts, never account or provider content.

        Dispatch started precedes the engine's flush barrier: it proves neither
        delivered HTTP bytes nor provider reasoning. A control hole rejoins the
        same operation. Activity is presentation only, separate from custody.
        """
        evidence = {} if self.credit_observation else from_dispatch(self.detail, self.operation_id)
        if accepted or evidence:
            self.credit_observation.update(evidence)
            try:
                # Only this operational request manifest is updated. The
                # ledger's immutable physical-candidate manifest is untouched.
                self.update_request_metadata(operation_id=self.operation_id, **evidence)
            except Exception as error:
                self.request_manifest_ref = {}
                log.warning("Model custody checkpoint unavailable: %s", type(error).__name__)
        if self.operation_observer is not None:
            detail, dispatch = self.detail, (self.detail.get("dispatch") or {}).get("state")
            evidence = dispatch if self.operation_id and (
                (dispatch == "started" and not phase and detail.get("state") == "running")
                or (dispatch == "response_received" and phase in ("", "response_received"))
            ) else None
            if not phase:
                phase = ("preparing" if not self.operation_id else
                    "response_ready" if (detail.get("response") or {}).get("state") == "ready" else
                    "queued" if detail.get("state") == "queued" and "startedAt" in detail and detail["startedAt"] is None else
                    "dispatching" if detail.get("state") == "running" and dispatch == "not_started" else
                    "awaiting_response" if detail.get("state") == "running" and dispatch == "started" else "unknown")
            activity = {"phase": phase, "operation_id": self.operation_id, "invocation_id": self.invocation_id}
            admission = detail.get("admission") or {}
            blockers = admission.get("blockers") if isinstance(admission, dict) else None
            if phase == "queued" and isinstance(blockers, list):
                activity["blockers"] = [{"kind": row["kind"]} for row in blockers if isinstance(row, dict)
                    and row.get("kind") in {"global_limit", "class_limit", "thread_busy", "stopping"}]
            observation = {"operation_id": self.operation_id, "invocation_id": self.invocation_id,
                           "request_ref": copy.deepcopy(self.request_ref),
                           "request_manifest_ref": copy.deepcopy(self.request_manifest_ref), "model_activity": activity}
            if evidence:
                # Keep timing evidence out of the presentation phases. A response may arrive between polls;
                # the engine's start and response facts do not date provider delivery.
                observation["dispatch_evidence"] = evidence
            if observation == self.last_observation:
                return
            try:
                self.operation_observer(copy.deepcopy(observation))
                self.last_observation = observation
            except Exception as error:
                log.warning("Model custody observer unavailable: %s", type(error).__name__)

    def update_request_metadata(self, **metadata) -> None:
        self.request_manifest_ref = update_call_manifest_metadata(
            self.root, task_id=self.task_id, call_id=f"{self.invocation_id}_model_request", metadata=metadata)

    def error(self, problem: dict | None, detail: dict | None = None, *, unknown: bool = False,
              rejoinable: bool = False, result: dict | None = None):
        dispatch = (detail or {}).get("dispatch") or {}
        cls = ClaudexorModelError if unknown else ClaudexorModelNotDispatched
        if not unknown:  # an engine refusal on a limit asks the subscription census for a read
            _note_limit_failure(problem)
        error = cls(problem or {"code": "model_operation_failed", "message": "The engine returned no model result."}, model_role=self.role,
                   operation_id=self.operation_id, route=(result or {}).get("route") or dispatch.get("route") or {}, unknown=unknown,
                   same_operation_recoverable=rejoinable)
        if unknown and self.posted and "credit_approval" in self.create_options:
            error.new_generation_forbidden = True
        error.provider_response_received = dispatch.get("state") == "response_received"
        not_started = bool(self.operation_id and detail and detail.get("id") == self.operation_id
                           and detail.get("state") == "failed" and dispatch.get("state") == "not_started"
                           and (result is None or result.get("outcome") == "failed"))
        error.dispatch_not_started = not_started and dispatch.get("startedAt") is None
        error.refused_input = refused_input(problem, self.payload.get("messages"))
        account = self.payload.get("account") or {}
        error.requested_profile = account["profileId"] if account.get("mode") == "pin" else ""  # frozen even before finish()
        if not unknown and not_started and result is not None:
            if _proved_non_delivery(detail, result, self.payload, error.requested_profile):
                error.non_delivery_operation, error.non_delivery_pin = self.operation_id, error.requested_profile
        return self.bind_credit_error(explain_unoffered(error, self.payload.get("source"), self.engine_binding().get("engine_ref")))

    def receive(self) -> dict:
        from ouroboros.model_concurrency import model_call_slot
        with model_call_slot(self.target.get("usage_model", ""), route=self.target, check=self.check_control):
            return self._receive()

    def _receive(self) -> dict:
        outage_started = started_mono = silent_since = None
        while True:
            self.check_control()
            asked = time.monotonic()
            unbound = not self.operation_id
            lookup = unbound and self.posted and "credit_approval" in self.create_options
            try:
                if unbound:
                    self.observe_operation()
                    if self.credit_operations and not self.posted:
                        self.create_options.update(claudexor_credit_dispatch.freeze_raw_approval(self))
                    self.hold_row_engine()
                    options = {**{key: value for key, value in self.create_options.items() if value},
                               "idempotency_key": self.invocation_id}
                    if lookup:
                        self.check_control()
                        detail = lookup_credit_operation(self.gateway, self.request_ref,
                                                         timeout_sec=min(self.timeout, _READ_TIMEOUT_SEC), **options)
                    else:
                        claudexor_credit_dispatch.admit_raw_create(self)
                        self.posted = True
                        if started_mono is None:
                            started_mono = time.monotonic()
                        detail = timed("daemon.create", self.gateway.create_model_operation, self.request_ref, **options)
                        host_step("create_operation")
                    self.operation_id = detail["id"]
                else:
                    detail = self.gateway.get_model_operation(self.operation_id, timeout_sec=min(self.timeout, _READ_TIMEOUT_SEC))
                self.detail = detail
                self.observe_operation(accepted=unbound)
                dispatch_state = (detail.get("dispatch") or {}).get("state")
                if self.standard_retry is not None and dispatch_state == "response_received":
                    note_standard_retry_answer()  # the engine's typed answer on this very operation, whatever its body
                if self.outage_episode is not None:
                    self._control_outage(recovered=True)
                response, raw = detail.get("response") or {}, None
                finished = detail.get("state") not in {"queued", "running"}
                if finished and response.get("state") == "ready":
                    self.response_ref = response["ref"]
                    raw = self.gateway.get_model_result(self.operation_id, expected_ref=self.response_ref,
                                                        timeout_sec=min(self.timeout, _READ_TIMEOUT_SEC), raw_bytes=True)
                    received_mono = time.monotonic()
                if silent_since is not None:  # only now: a ready answer that cannot be read is still waited for
                    engine_wait(None)
                    silent_since = None
                if finished:
                    if raw is None:
                        raise self.error(detail.get("problem"), detail,
                                         unknown=(dispatch_state != "not_started" or _legacy_auth_reply_conflicts(detail)))
                    self.retain(raw)
                    self.observe_operation(phase="response_received")
                    result = json.loads(raw.decode("utf-8"))
                    if dispatch_state == "not_started":
                        if _legacy_auth_reply_conflicts(detail, result):
                            raise self.error(result.get("problem"), detail, unknown=True)
                        raise self.error(result.get("problem"), detail, result=result)
                    if result.get("outcome") == "unknown" or dispatch_state == "unknown":
                        error = explain_unanswered(self.error(result.get("problem"), detail, unknown=True), self.payload.get("source"), detail, result)
                        error._model_response = ModelResponse({}, self.invocation_id, {"outcome": "unknown"})
                        raise error
                    if dispatch_state != "response_received" or result.get("outcome") not in {"completed", "incomplete", "failed"}:
                        raise self.error({"code": "malformed_response", "message": "The engine did not prove a terminal provider response."}, detail, unknown=True)
                    return observed_model_result(result, self.invocation_id, detail.get("state"),
                                                 started_mono=started_mono, received_mono=received_mono)
                outage_started = None
            except ClaudexorUnavailable as error:
                if not self.operation_id and not lookup:
                    _note_limit_failure(getattr(error, "problem", None))
                    if error.code == "model_request_invalid":  # only create proves absence after its key check
                        raise self.error({"code": error.code, "message": str(error),
                                          "context": {"httpStatus": error.status_code}}) from None
                    if self.posted and "credit_approval" in self.create_options:
                        self.observe_operation(phase="rejoining")
                        continue  # Any subsequent POST is lookup only.
                transient = error.code == "daemon_unreachable" or 500 <= error.status_code < 600
                if lookup and not self.operation_id and (400 <= error.status_code < 500 or not transient):
                    self.check_control()
                    raise self.error({"code": error.code, "message": str(error)}, unknown=True) from None
                self.observe_operation(phase="rejoining")
                # A failed read after creation is never a provider connect failure.
                # Drop its causal HTTP chain at this boundary: even ConnectError
                # means only the local control read failed, not inference un-sent (a refused read, 404 too).
                silent_since = asked if silent_since is None else silent_since
                if self._control_outage(time.monotonic() - silent_since):
                    continue
                if not transient:
                    raise self.error({"code": error.code, "message": str(error)}, self.detail, unknown=True, rejoinable=self.create_attempted) from None
                outage_started = outage_started or time.monotonic()
                if time.monotonic() - outage_started >= self.timeout:
                    raise self.error({"code": "model_control_unreachable", "message": "Control connection lost; the same model operation may still finish."}, self.detail, unknown=True, rejoinable=True) from None
            time.sleep(min(config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC, self.timeout))

    def _control_outage(self, silent: float = 0.0, *, recovered: bool = False) -> bool:
        """Running turns keep the same accepted operation through control loss. ``silent``: how long the engine has given
        this call nothing it waits for, which outlasts the episode while the operation's state is read and its answer not."""
        from ouroboros.loop_transport import TransportWaitEpisode, emit_network_wait_event, managed_transport_continuation
        waiter = current_model_wait()
        ctx = getattr(waiter, "tool_context", None)
        if not managed_transport_continuation(ctx):
            return False
        if recovered:
            emit_network_wait_event(self.root / "logs", task_id=self.task_id, phase="recovered",
                elapsed_sec=self.outage_episode.waited_sec, redials=0, model=self.target["usage_model"],
                detail="same_model_operation_rejoined", outcome_custody={"operation_id": self.operation_id})
            self.outage_episode = None
            return True
        if self.outage_episode is None:
            self.outage_episode = TransportWaitEpisode(started_monotonic=time.monotonic())
        episode = self.outage_episode
        backoff = min(config.NETWORK_WAIT_BACKOFF_START_SEC * 2 ** min(episode.wait_iterations, 4),
                      config.NETWORK_WAIT_BACKOFF_MAX_SEC)
        emit_network_wait_event(self.root / "logs", task_id=self.task_id, phase="waiting",
            elapsed_sec=episode.waited_sec, redials=0, model=self.target["usage_model"],
            next_sleep_sec=backoff, detail="same_model_operation_pending",
            outcome_custody={"operation_id": self.operation_id, "invocation_id": self.invocation_id})
        engine_wait(silent, sent=self.posted or bool(self.operation_id))
        episode.wait_iterations += 1
        try:
            replacement = self.reopen()
        except ClaudexorUnavailable:
            replacement = None
        if replacement is not None:
            previous, self.gateway = self.gateway, replacement
            if previous is not None:
                previous.close()
        # Unlike an owner-mail peek, check_control's exception must propagate.
        deadline = time.monotonic() + backoff
        while time.monotonic() < deadline:
            self.check_control()
            time.sleep(min(config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC, max(0, deadline - time.monotonic())))
        return True

    def retain(self, raw: bytes) -> None:
        try:
            self.retained = persist_call(
                self.root, task_id=self.task_id, call_id=f"{self.invocation_id}_model_response",
                # A UTF-8 string in the existing JSON CAS is reversible to the
                # verified wire bytes, including whitespace and numeric spelling.
                call_type="llm_claudexor_response", payload={"result_json_utf8": raw.decode("utf-8")}, keep_raw=True,
                manifest={"operation_id": self.operation_id, "invocation_id": self.invocation_id,
                          "response_ref": self.response_ref, "model_role": self.role,
                          "operation_state": self.detail.get("state"),
                          "dispatch_state": (self.detail.get("dispatch") or {}).get("state"),
                          **self.credit_observation},
            )
        except Exception as error:
            # The caller keeps the useful result and the engine keeps its bytes.
            # Lack of local durable custody withholds ACK, never the paid answer.
            self.retention_error = type(error).__name__

    def bind_credit_error(self, error: ClaudexorModelError) -> ClaudexorModelError:
        if self.credit_observation:
            error.credit_invocation_id = self.invocation_id
            error.credit_observation = self.credit_observation
        return error

    def acknowledge(self) -> dict:
        custody = {"state": "pending", "operation_id": self.operation_id, "response_ref": self.response_ref,
                   "retained_manifest_ref": self.retained.get("manifest_ref")}
        if not self.retained:
            custody["reason"] = f"result_retention_failed:{self.retention_error}"
            return custody
        try:
            receipt = self.gateway.acknowledge_model_result(self.operation_id, self.response_ref["sha256"])
            custody["state"] = (receipt.get("response") or {}).get("state", "pending")
        except Exception as error:
            custody["reason"] = error.code if isinstance(error, ClaudexorUnavailable) else type(error).__name__
        return custody

    def extract_usage(self, result: dict) -> tuple[dict, float | None, bool]:
        usage, cost, final = _usage(result, effort_request_facts(self.target, self.payload))
        usage.update(self.credit_observation)
        # A received refusal still carries usage and price, but cannot teach
        # density. The engine owns substitution; matching route fields qualify
        # density only, and only for a reply this transport can return.
        if substitution_fact(result):
            usage["claudexor"] = {"served_other_model": True}
        elif result_rejection(result, self.detail.get("state")) is None and isinstance(result.get("route"), dict):
            from ouroboros.density_identity import engine_reply_facts
            usage.update(engine_reply_facts(result, self.target, getattr(self.gateway, "engine_ref", None)))
        if "processing" not in usage and self.target.get("processing_preference"):
            options = self.payload.get("options") or {}
            usage["processing"] = {
                "requested": self.target["processing_preference"],
                "submitted": options.get("processingPreference"),
                "submittedNative": options.get("serviceTier"), "observed": "unknown",
                "observedNative": [], "reason": ("processing_not_submitted"
                    if not options.get("processingPreference") and not options.get("serviceTier") else None),
                "source": "host_request",
            }
        return usage, cost, final

    def finish(self, result: dict) -> tuple[dict, dict]:
        usage, cost, final = self.extract_usage(result)
        # After the host's Standard retry of a refused tier the engine's receipt answers that
        # Standard request; this logical call still asked the work's tier, which its receipt keeps beside what was
        # sent and served (the physical attempt's own row keeps the engine's receipt).
        wanted, sent = self.target.get("processing_preference"), (self.payload.get("options") or {}).get("processingPreference")
        receipt = usage.get("processing")
        if isinstance(receipt, dict) and wanted and sent and sent != wanted and receipt.get("requested") != wanted:
            usage["processing"] = {**receipt, "requested": wanted, "reason": receipt.get("reason") or "submitted_mode_differs"}
        route = result.get("route") or {}
        usage.pop("wire_layout", None)  # host-owned: the projection fact of THIS call's target
        usage.update(provider="claudexor", resolved_model=self.target["usage_model"], cost=cost, cost_final=final,
                     cost_estimated=cost is not None and not final,
                     **({"wire_layout": dict(self.target["wire_layout"])} if isinstance(self.target.get("wire_layout"), dict) else {}),
                     claudexor={"operation_id": self.operation_id, "model_role": self.role,
                                "requested_profile": str((self.payload.get("account") or {}).get("profileId") or ""),
                                **({CREDIT_ADMISSIONS: copy.deepcopy(usage[CREDIT_ADMISSIONS])} if CREDIT_ADMISSIONS in usage else {}),
                                **operation_dispatch_facts(self.payload, self.detail, result),
                                "route": copy.deepcopy(route), "cost_evidence": copy.deepcopy(result.get("cost")),
                                "outcome": result.get("outcome"), "problem": copy.deepcopy(result.get("problem")),
                                "requested_options": copy.deepcopy(self.payload.get("options") or {}),
                                "applied_options": copy.deepcopy(result.get("appliedOptions")),
                                "applied_options_source": "provider_response",
                                "output_reserve_tokens": self.output_reserve, "output_cap_applied": False,
                                "result_custody": {"state": "pending", "operation_id": self.operation_id,
                                                   "response_ref": self.response_ref,
                                                   "retained_manifest_ref": self.retained.get("manifest_ref")}})
        try:
            self.check_control()
            usage["claudexor"]["result_custody"] = self.acknowledge()
            self.check_control()
        except ClaudexorModelError as error:
            # Control changes authority to continue, never ownership of the
            # already received result or its settled usage.
            error.usage = usage
            error.model_result = copy.deepcopy(dict(result))
            error.route = copy.deepcopy(route)
            raise
        rejection = result_rejection(result, self.detail.get("state"))
        if rejection == "operation":
            problem = ({"code": "model_operation_cancelled", "message": "The engine cancelled this model operation."}
                       if self.detail.get("state") == "cancelled" else result.get("problem") or {})
            identity = {"model_role": self.role, "operation_id": self.operation_id, "route": route}
            _note_limit_failure(problem)  # a provider limit asks the subscription census for a read
            if problem.get("code") == "processing_unavailable" and _proved_processing_refusal(result):
                error = _ClaudexorProcessingRefused(problem, **identity)
            else:
                # A cancelled operation ended by that alone, whatever body the engine still holds of it.
                begun = None if self.detail.get("state") == "cancelled" else begun_reply(result)
                if reply_end(begun) == REPLY_LOST:
                    problem = {**problem, "message": LOST_REPLY_WORDS.format(begun)}
                error = ClaudexorModelError(problem, **identity)
                error.begun_reply = begun
                if problem.get("code") == "processing_unavailable":
                    error.processing_refusal_conflict = True
                error.content_policy_denial = _typed_denial(self, result)
                error.engine_content_refusal = _typed_engine_content_refusal(self, result)
            error.physical_attempt_capture = self.capture
            error.usage = usage
            error.provider_response_received = (self.detail.get("dispatch") or {}).get("state") == "response_received"
            raise self.bind_credit_error(error)
        message = result.get("message")
        if rejection == "message":
            error = ClaudexorModelError(result.get("problem") or {
                "code": "response_rejected", "message": "The terminal provider response contained no usable model message."},
                model_role=self.role, operation_id=self.operation_id, route=route)
            error.stream_rejected = error.stream_incomplete = True
            error.physical_attempt_capture = self.capture
            error.usage = usage
            raise self.bind_credit_error(explain_unanswered(error, self.payload.get("source"), self.detail, result))
        if result.get("outcome") == "incomplete":
            problem = result.get("problem")
            context = problem.get("context") if isinstance(problem, dict) else None
            present = isinstance(context, dict) and "reason" in context
            reason = context.get("reason") if present else None
            # Preserve the existing admission label; only round telemetry reads the separate engine observation.
            usage["response_finish_reason"] = "length" if reason == "max_output_tokens" else "incomplete"
            preserve_round_finish(usage, message, present=present, value=reason)
        elif (result.get("outcome") == "completed" and result.get("nativeContinuation") is None
              and "nativeContinuation" not in message):
            usage["claudexor"]["stateless_completed"] = True  # no finish reason inferred
            if (self.payload.get("account") or {}).get("mode") == "auto" and result.get("modelMismatch") is None:
                from ouroboros.density_identity import remote_engine_scope
                usage["claudexor"]["auto_engine"] = remote_engine_scope(self.engine_binding().get("engine_ref")) if self.target.get("connection") else "owned"
        message = copy.deepcopy(message)
        message.pop(ECHO_OWNER_KEY, None)  # an engine reply cannot supply the host's Chat echo stamp
        bind_continuation_engine(message, turn_engine_identity(self.gateway))
        usage.update(accepted_recipient(self, result))  # whom this reply's originals reached (host-only)
        return message, usage

    def close(self):
        gateway, self.gateway = self.gateway, None
        if gateway is not None:
            gateway.close()


def _reset_native(payload: dict, error: ClaudexorModelNotDispatched, invocation: _ModelInvocation) -> dict | None:
    from ouroboros.llm_messages import reset_native_payload
    capture = getattr(error, "physical_attempt_capture", None)
    if error.code != "invalid_continuation" or getattr(capture, "state", None) != "released":
        return None
    updated_with_slot = reset_native_payload(
        payload, error.route, source=payload["source"], model=payload["model"],
        turn_state=getattr(invocation, "model_turn_state", None))
    if updated_with_slot is None:
        return None
    updated, changed, surface = updated_with_slot
    requested = payload.get("account") or {}
    append_jsonl(invocation.root / "logs" / "events.jsonl", {
        "ts": utc_now_iso(), "type": "native_continuation_reset", "task_id": invocation.task_id,
        "model_role": invocation.role, "operation_id": invocation.operation_id, "routes": changed,
        "requested_profile": str(requested.get("profileId") or requested.get("preferredProfileId") or ""),
        "observed_profile": str((error.route or {}).get("credentialProfileId") or ""),
        **({"surface": surface} if surface else {}),
    })
    return updated


def _accounted_request(invocation: _ModelInvocation):
    # Every invocation is a new host preparation: Main's clock line, kept by the idempotent upload/rejoin.
    if not invocation.payload.get("retryOfOperationId"):
        invocation.payload = stamp_clock_note(invocation.payload)
    # The engine relays to the vendor: its loopback address is not where the model runs (a not-started receipt is a remote-hop fact).
    from ouroboros.physical_attempt_context import with_dispatch_account
    account = invocation.payload.get("account") or {}
    request = timed("candidate.measure", _attempt_request, invocation.target, invocation.payload)
    pin = account.get("profileId") if account.get("mode") == "pin" else ""
    plain = replace(request, route_is_loopback=False,
                    force_unknown_reservation=True, max_completion_tokens=invocation.output_reserve,
                    physical_context=with_dispatch_account(request.physical_context, f"pin:{pin}" if pin else "auto"))
    # Neither names the account (a pinned profile may be signed in anew, Auto picks one as the send goes), nor do
    # ``preferredProfileId`` and the turn slot: only the row a Max seeks binds it, as these final messages carry it.
    row = sought_continuation(invocation.payload.get("messages"))
    request = replace(plain, physical_context=with_dispatch_account(plain.physical_context, "", row)) if row else plain
    before, handed = _candidate_before_dispatch(invocation.payload, request, prepare=invocation.prepare), mark()

    def reserved(reservation):  # the ledger reserved this attempt between the hand-over and this call
        span_since("candidate.reserve", handed)
        if row and not invocation.binds_row(reservation):
            # An engine not known to bind that row: the same bytes are checked, once, as the plain send they are.
            return _candidate_before_dispatch(invocation.payload, plain, prepare=invocation.prepare)(reservation)
        return before(reservation)
    return request, reserved


def _retry_preparation(target: dict, payload: dict, parameters: dict, error: ClaudexorModelError):
    """Rebind the caller's fit authority before preparing an authorized next attempt.

    The engine's new account receipt replaces provisional discovery. Pass the
    sanitized send copy to ordinary callers; Main re-applies an attested
    continuation reset to its canonical source before rebuilding its vision view.
    If the original preparation cannot be rebound, decline the optional repair;
    the caller keeps the exact provider refusal, not a task-control interruption.
    """
    values = {**parameters, "messages": payload["messages"], "tools": payload["tools"], "model": target["usage_model"], "use_local": False, **({"processing_preference": target["processing_preference"]} if "processing_preference" in target else {})}
    if (waiter := current_model_wait()) is None:
        return None if current_physical_attempt_context() is not None else values  # Bare helpers have no captured Main fit.
    values["_model_observed_route"] = {**error.route, "source": target["source"], "model": target["resolved_model"]}
    if error.code == "invalid_continuation" and getattr(getattr(error, "physical_attempt_capture", None), "state", None) == "released":
        values["_model_observed_route"]["_native_reset"] = True  # Only typed no-start reset authorizes Main to scrub.
    try:
        reprepared = waiter.reprepare(parameters.get("model_role", ""), values)
    except ModelWaitInterrupted as exc:
        if exc.control_reason != "model_wait_reprepare_required" or getattr(exc, "held_native_continuation", False): raise
        return None
    from ouroboros.llm_route_options import _same_route_dest
    dest = reprepared.kwargs if isinstance(reprepared, PreparedModelCall) else reprepared
    return reprepared if isinstance(dest, dict) and _same_route_dest((dest.get("model", ""), bool(dest.get("use_local"))), (target["usage_model"], False)) else None


def _legacy_auth_reply_conflicts(detail: dict, result: dict | None = None) -> bool:
    claim = single_send_claim()
    if not isinstance(claim, LegacyResumeSend) or not claim.auth_reissue:
        return False
    problem, stated = (result or {}).get("problem") or {}, detail.get("problem") or {}
    if "auth_changed" not in (problem.get("code"), stated.get("code")):
        return False
    started = ((p.get("context") or {}).get("generationStarted") for p in (problem, stated))
    return (detail.get("state") != "failed" or stated.get("code") not in (None, "auth_changed")
            or any(flag is not None and flag is not False for flag in started)
            or (result is not None and (result.get("outcome") != "failed" or problem.get("code") != "auth_changed"
                                        or result.get("nativeContinuation") is not None or not claudexor_no_model_work(result))))


def _proved_non_delivery(detail: dict, result: dict, request: dict, pin: str) -> bool:
    """A live retry needs consistent receipts, not a label or the accounting release alone.

    The caller binds the terminal not-started operation first. Its ``startedAt`` may date
    an upload; older engines need not carry ``requestDelivery`` beside the typed result.
    """
    if result.get("nativeContinuation") is not None or not claudexor_no_model_work(result):
        return False
    for problem, expected in ((detail.get("problem"), (None, "transport_not_delivered")),
                              (result.get("problem"), ("transport_not_delivered",))):
        if problem is None and None in expected:
            continue
        if not isinstance(problem, dict) or problem.get("code") not in expected:
            return False
        ctx = problem.get("context")
        if ctx is None:
            continue
        if not isinstance(ctx, dict) or (ctx.get("generationStarted") is not None and ctx["generationStarted"] is not False):
            return False
        delivery = ctx.get("requestDelivery")
        if delivery is not None and (not isinstance(delivery, dict) or delivery.get("state") != "not_delivered"
                or delivery.get("responseReceived") is not False or delivery.get("generationStarted", False) is not False):
            return False
    routes = (detail["dispatch"].get("route"), result.get("route"))
    if any(route is not None and not isinstance(route, dict) for route in routes):
        return False
    for field, wanted in (("source", request["source"]), ("model", request["model"]),
                          ("credentialProfileId", pin or None), ("accountFingerprint", None)):
        values = [route[field] for route in routes if route and route.get(field) is not None]
        if values and (any(not isinstance(value, str) or value != values[0] for value in values)
                       or (wanted is not None and wanted != values[0])):
            return False
    return True


def _proved_processing_refusal(result: dict) -> bool:
    """Trust the engine's typed proof only if its structured result agrees.

    Null usage/amounts are not contradictions, but also never supply a zero price.
    An acceptance, output or charge contradicts the claimed pre-generation refusal.
    """
    context = (result.get("problem") or {}).get("context") or {}
    processing = result.get("processing") or {}
    return (result.get("outcome") == "failed" and context.get("generationStarted") is False
            and context.get("processingFallback") == "standard"
            and context.get("processingRefusal") in {"capacity", "unsupported"}
            and claudexor_no_model_work(result)
            and (result.get("appliedOptions") or {}).get("serviceTier") is None
            and processing.get("observed") in {None, "unknown"} and not processing.get("observedNative"))


def _processing_repair(target: dict, payload: dict, parameters: dict, invocation: _ModelInvocation,
                       error: ClaudexorModelError, repaired: set) -> tuple[dict, dict, Any] | None:
    """One Standard send after settlement, with the same route and caller's bounds."""
    options = invocation.payload.get("options") or {}
    preference = options.get("processingPreference")
    processing = (getattr(error, "usage", None) or {}).get("processing") or {}
    if (not isinstance(error, _ClaudexorProcessingRefused)
            or getattr(invocation.capture, "state", None) != "settled"
            or "processing" in repaired or "standard" not in target.get("processing_preferences", [])
            or preference not in {"fast", "economy", "ultrafast"}
            or processing.get("submitted") not in {None, preference}
            or "serviceTier" in options or physical_attempt_headroom() == 0):
        return None
    repaired.add("processing")
    updated = {**payload, "options": {**options, "processingPreference": "standard"}}
    parameters = repair_admitted_account(target, {**parameters, "_processing_submission": "standard"})
    prepared = _retry_preparation(target, updated, parameters, error)
    return (updated, parameters, prepared) if prepared is not None else None


def _unstarted_repair(target: dict, payload: dict, parameters: dict, invocation: _ModelInvocation,
                      error: ClaudexorModelNotDispatched, repaired: set) -> tuple[dict, dict, Any] | None:
    """(payload, parameters, its prepared next attempt) for the one repair per cause a released not-started receipt
    permits; a preparation that refuses repairs nothing. ``auth_changed`` (the account's authentication changed before
    dispatch) sends the same request once more as a NEW operation on the same route, never a correlated retry,
    recorded once that attempt is prepared. A repaired cause refused again, an unknown outcome and every other code
    return None: the caller's refusal path."""
    capture = getattr(error, "physical_attempt_capture", None)
    claim = single_send_claim()
    # The engine's receipt that this invocation's own operation failed before any dispatch.
    error.no_start_operation = (invocation.operation_id if getattr(error, "dispatch_not_started", False)
                                and error.operation_id == invocation.operation_id else "")
    if claim is not None and not (
        isinstance(claim, LegacyResumeSend) and claim.auth_reissue and error.code == "auth_changed"
        and error.no_start_operation and claim.owns_attempt(invocation.task_id, invocation.invocation_id, capture)
    ):
        return None
    if claim is None and "native" not in repaired and (updated := _reset_native(payload, error, invocation)) is not None:
        cause, repair = "native", (updated, parameters)
    elif "auth" not in repaired and error.code == "auth_changed" and getattr(capture, "state", None) == "released":
        cause, repair = "auth", (payload, parameters)
    else:
        return None
    repaired.add(cause)
    prepared = _retry_preparation(target, *repair, error)
    if prepared is None:
        return None
    if cause == "auth":
        _note_reissued(invocation, error.code)
    return (*repair, prepared)


def _note_reissued(invocation: _ModelInvocation, cause: str) -> None:
    append_jsonl(invocation.root / "logs" / "events.jsonl", {"ts": utc_now_iso(), "type": "model_operation_reissued",
        "cause": cause, "task_id": invocation.task_id, "model_role": invocation.role, "operation_id": invocation.operation_id})


def chat_claudexor(target: dict, messages: list, tools: list | None, **parameters: Any) -> tuple[dict, dict]:
    """Released repairs and received tier refusals keep separate accounting."""
    given, began, target = target, time.monotonic(), prepare_processing_target(target)
    payload = _request(target, messages, tools, parameters)
    retry_preparation, repaired = None, set()
    if ((replacement := PROCESSING_REPLACEMENT.get()) is not None
            and getattr(current_physical_attempt_context(), "rendered_mode", None) == "low"):
        PROCESSING_REPLACEMENT.set(None)  # one use, even if the authorized route or configured preference changed
        if (not single_physical_send_active() and "standard" in target.get("processing_preferences", [])
                and "serviceTier" not in payload["options"]
                and replacement == processing_replacement_key(target, payload, str(parameters.get("model_role") or ""))):
            repaired.add("processing")
            payload["options"]["processingPreference"] = "standard"
            parameters = {**parameters, "_processing_submission": "standard"}
    substitution = SubstitutionBudget(ClaudexorModelError, parameters.get("model_turn_state"), str(target.get("usage_model") or ""))
    substitution.refuse_spent(str(parameters.get("model_role") or ""), payload["account"])
    rotation, capability = AccountRotation(), CapabilityRetry()
    all_operations_not_started = True
    quota_attempt_ids, asks_again = (), None
    for _preparation in range(7 + substitution.redos + rotation.CEILING):
        first, asks_again = asks_again, None  # the refusal whose very re-ask this pass sends, a repair's never
        invocation = _ModelInvocation(target, payload, parameters, included_only="included_only" in repaired)
        try:
            with prepared_call_scope(retry_preparation or {}) as prepared:
                if prepared:  # a rebuilt call reserves its own ask (``loop_model_call._reprepare_waiting_main``)
                    messages, invocation.target = bind_rebuilt(invocation, prepared)
                    target = invocation.target
                    if "processing_preference" in prepared:
                        from ouroboros.model_slots import processing_on_target
                        tier = processing_on_target(target, prepared["processing_preference"],
                                                    prepared.get("processing_connection"), host_target=target)
                        if tier != target.get("processing_preference"):
                            invocation.target = target = prepare_processing_target(
                                {**target, "processing_preference": tier})
                    invocation.payload = payload = _request(target, messages, prepared.get("tools"), prepared)
                    invocation.output_reserve, invocation.account_override = int(prepared.get("max_tokens") or invocation.output_reserve), prepared.get("model_account_override")
                request, before = _accounted_request(invocation)
                with defer_api_review_paid_stamp(invocation.native_credit_boundary) as invocation.create_stamp:
                    result = execute_physical_attempt(request, invocation.receive, extractor=invocation.extract_usage,
                        before_dispatch=before, late_owner=_usage_wait.late_transport_custody(invocation))
                all_operations_not_started = False  # even a discarded substituted response ran
                invocation.capture = last_physical_attempt_capture()
                if capability.original is not None:
                    substitution.redos = len(substitution.discarded)  # the correlated operation is the last send
                if not _processing_failure(result):
                    if not _typed_engine_content_refusal(invocation, result) and (asks_again := substitution.admit(invocation, result)):
                        retry_preparation, parameters, payload = rotation.reask(parameters, payload)
                        continue
                    adopt_turn_state((prepared or parameters).get("model_turn_state"), invocation.payload, result)
                    remember_boundary((prepared or parameters).get("model_turn_state"), invocation.payload, result)
                out = capability.disclose(rotation.disclose(substitution.disclose(invocation.finish(result))))
                remember_layout((prepared or parameters).get("model_turn_state"), target, result)  # nothing rejected it
                clear_avoided_profiles(target, parameters)
                return out
        except ClaudexorModelNotDispatched as error:
            if claudexor_credit_dispatch.reprepare_included_only(invocation, error, repaired):
                continue  # same prepared route, new attempt ID and ordinary admission
            quota_attempt_ids = record_quota_refusal(quota_attempt_ids, error, all_unstarted=all_operations_not_started)
            all_operations_not_started = error.presence_all_operations_not_started
            if invocation.response_ref:
                invocation.acknowledge()
            substitution.stands_over(_reached_no_engine(error))
            strict = single_physical_send_active()
            if not strict:
                updated = capability.refused(invocation, error)
                if updated is not None:
                    retry_preparation, payload, asks_again = None, updated, error
                    continue
                if capability.ends_chain(error):
                    raise
            repair = _unstarted_repair(target, payload, parameters, invocation, error, repaired)
            if repair is None:
                if not strict:
                    rotation.refused_call(target, parameters, invocation, error)  # an engine verdict is never re-asked
                raise
            payload, parameters, retry_preparation = repair
        except ClaudexorModelError as error:
            all_operations_not_started = False
            if (getattr(error, "new_generation_forbidden", False)
                    or _ends_on_content_denial(error, capability) or single_physical_send_active()):
                raise
            if is_processing_refusal(error):
                repair = None if capability.ends_chain(error) else _processing_repair(
                    target, payload, parameters, invocation, error, repaired)
                if repair is None:
                    raise
                payload, parameters, retry_preparation = repair
                continue
            updated = capability.refused(invocation, error)
            if updated is not None:
                retry_preparation, payload, asks_again = None, updated, error
                continue
            if capability.ends_chain(error):
                raise
            if resend_lost_reply(invocation, error, repaired):
                asks_again = error  # as it was sent: a rebuilt call's own fit and reply room stay with it
                parameters = {**parameters, "max_tokens": invocation.output_reserve}
                retry_preparation = replace(retry_preparation, kwargs={}) if isinstance(retry_preparation, PreparedModelCall) else None
                continue
            if not rotation.refused_call(target, parameters, invocation, error):
                raise
            asks_again = error
            retry_preparation, parameters, payload = rotation.reask(parameters, payload)
        except PhysicalAttemptPreparationFailed as error:
            capture = getattr(error, "physical_attempt_capture", None)
            if (isinstance(error, PhysicalAttemptPreconditionFailed) and "processing" in repaired
                    and getattr(capture, "state", None) == "released" and capture.attempt_id == error.attempt_id
                    and capture.submitted_processing_mode == "standard"):
                error.processing_replacement = processing_replacement_key(target, invocation.payload, invocation.role)
            cause = error.__cause__
            if isinstance(cause, ModelWaitInterrupted):
                if capture is not None and getattr(cause, "physical_attempt_capture", None) is None:
                    cause.physical_attempt_capture = capture
                raise cause from None
            if isinstance(cause, ClaudexorModelError):
                if capture is not None and getattr(cause, "physical_attempt_capture", None) is None:
                    cause.physical_attempt_capture = capture
                quota_attempt_ids = record_quota_refusal(quota_attempt_ids, cause, all_unstarted=all_operations_not_started, preparation=error)
                substitution.stands_over(_reached_no_engine(cause))
                asks_again, (target, payload, parameters) = cause, build_again(given, messages, tools, parameters, invocation.payload,
                    cause, began + invocation.timeout - time.monotonic(), later=bool(_preparation))  # or ends the call as ``cause``
                continue
            first_refusal_stands(first, error, capability)
            raise
        finally:
            _usage_wait.close_unless_abandoned(invocation)  # an owner Pause's abandoned wait: the sender closes it
    raise AssertionError("Unreachable model preparation loop")


def recover_model_attempt(drive_root, row: dict, *, gateway_factory=None):
    """Restart reconciliation of one model operation (``claudexor_model_recovery``), on this engine's owned reader."""
    from ouroboros.claudexor_model_recovery import recover_model_attempt as recover

    return recover(drive_root, row, gateway_factory=gateway_factory, owned=read_owned_gateway)
