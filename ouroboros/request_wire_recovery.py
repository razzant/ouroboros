"""Provider-neutral, same-route request-wire recovery driver.

This leaf owns request-shape adaptation, never provider/model/API choice. Learnable
actions stay pending until exact success; task-local degraded-rung repairs never persist.
Learned actions apply only to the current step's fields and dialect; inapplicable
actions are skipped whole, preserving other learned actions and reactive recovery.

Actions are ``set_value``, ``drop_field`` and ``replace_dialect``, at most
``_MAX_COMPOSED_ACTIONS`` per call. ``request_wire_refusal`` reads the refusal; this driver
judges it against the candidate actually sent. A positive enum bound to the effort field needs no
scalar echo: the retry value is the highest comparable lower tier, or the known minimum
when every advertised tier is higher; a requested ``none`` beside an advertised off or
unranked state stays a refusal. Negative quotes prescribe nothing, a value rejection never
drops its carrier, an effort repair never resends after work, an access answer, a disputed envelope or an
upstream quote refusing something else (``effort_resend_withheld``), and the mandatory-reasoning floor and the
unsupported-carrier drop remain. Only a finished reply the call can use (no output cut; the one-shot rule for a
tool-less call), bound to the exact settled physical capture, teaches
``state/request_wire_compatibility.json`` (entries expire after 14 days, so a server that stopped
refusing a field, such as a cache hint, regains it); unsettled attempts never teach. A returned
response discloses ``usage.request_wire`` after ``validate_wire_attempt_identity`` even when
monetary settlement failed; ``request_wire_history`` is a bounded, ordered disclosure, while
``usage_store.py`` / ``state/usage.sqlite`` owns money.

The host's optional temperature hint (``LLMClient`` ``default_temperature``) keeps its origin
on the route, never on the wire. After prior repairs decline, a complete allowed-temperature
statement (``request_wire_temperature``) excluding the hint, or an unreadable statement beside
recognized field-refusal evidence without recognized value evidence, may withdraw it.
A withdrawal stays for the call's later rungs; its exact-success record replays only on hints,
so an explicit value, equal or not, stays the caller's choice and a value refusal of it stays the
provider's error. A send with no bound candidate withdraws the same way and teaches nothing.
Omitting the field proves acceptance of the omission, not any numeric default.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import inspect
import re
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Sequence, Tuple

from ouroboros.openai_chat_custom import CustomToolProjectionError
from ouroboros.request_wire_prework import (
    diagnostic_field_path, raised_retry_conflicts, returned_retry_conflicts, string_refusal_path,
)
from ouroboros.request_wire_contract import (
    CACHE_HINT_FIELDS,
    HINT_WITHDRAWAL_REASON,
    MESSAGE_REASONING_CONTENT_FIELD,
    NESTED_REASONING_FIELD,
    NESTED_TEMPLATE_FIELD,
    OPTIONAL_REQUEST_FIELDS,
    OPTIONAL_SAMPLING_FIELDS,
    PendingWireAction,
    RequestWireProfile,
    apply_effort_action,
    build_request_wire_profile,
    commit_wire_compatibility,
    infer_tool_dialect,
    payload_effort,
    physical_candidate_sha256,
    read_wire_action_records,
    template_effort,
    wire_action_identity,
)
from ouroboros.request_wire_receipts import (
    WireAppliedAction,
    WireCandidateManifest,
    WireCandidateSpec,
    _drop_message_reasoning_content,
    _reseal_same_route,
    bind_wire_candidate,
    bind_wire_compatibility_receipt,
    cache_hint_address,
    cache_hint_holders,
    drop_cache_hint,
    message_reasoning_content_holders,
    observe_wire_semantics,
    rebind_clock_candidate,
    sealed_text_part,
)
from ouroboros.request_wire_refusal import (
    _PATH, EFFORT_VALUE_PATHS, UNKNOWN_FIELD, VALUE_REFUSAL_CODES, WireRejection, effort_aliases,
    effort_resend_withheld, field_text, is_effort_repair, read_wire_rejection,
)
from ouroboros.qwencloud import is_qwencloud_target
from ouroboros.request_wire_resolution import resolve_wire_actions
from ouroboros.request_wire_google import refused_tool_marker
from ouroboros.request_wire_temperature import allowed_temperatures
from ouroboros.usage_accounting import PhysicalAttemptCapture

_MAX_COMPOSED_ACTIONS = 8
_REQUEST_WIRE_HISTORY_MAX = 128
_VALUE_REJECTION_MARKERS = (
    "invalid value",
    "out of range",
    "must be between",
    "must be one of",
    "allowed values",
    "input should be",
)
_CAPABILITY_REJECTION_MARKERS = (
    "unsupported",
    "not supported",
    "unknown parameter",
    "unrecognized",
    "invalid parameter",
    "not permitted",
    "extra inputs",
    "requested parameter",
    "no endpoints found",
)
_MANDATORY_MARKERS = ("mandatory", "cannot be disabled", "must be enabled")
# A capability refusal whose object is the model's thinking refuses the standard effort field
# without naming it (Ollama maps reasoning_effort to think: '"<model>" does not support thinking').
_THINKING_REFUSAL = re.compile(r"\b(?:does not|doesn't|do not|don't)\s+support\s+(?:thinking|reasoning)\b"
                               r"|(?<![\w/.-])(?:thinking|reasoning)\s+(?:is\s+)?(?:not\s+supported|unsupported)\b")
# Carriers whose name is also a plain word, and how a refusal spells one as a field: quoted, by its path, or by the name
# the server behind a router gives it. "Temperature is not supported when reasoning is enabled" refuses the temperature.
_WORD_CARRIERS = ("reasoning", "thinking", NESTED_REASONING_FIELD)
_SPELLED_CARRIER = re.compile(
    r"([\"'`])(?:reasoning|thinking)\1|\b(?:reasoning|thinking)\.\w|reasoning_?effort|include_reasoning")
_NON_COMPATIBILITY_4XX = frozenset({401, 402, 403, 408, 409, 425, 429})
_NON_REASONING_OPTIONAL_FIELDS = tuple(
    field for field in OPTIONAL_REQUEST_FIELDS
    if field not in {"reasoning_effort", "reasoning", "output_config", "thinking"}
)
_HINT_WITHDRAWAL = {"kind": "drop_field", "fields": ["temperature"], "reason_code": HINT_WITHDRAWAL_REASON}
SchemaReader = Callable[[set[str]], Optional[set[str]]]
_WireShape = Tuple[Dict[str, Any], Mapping[str, Any], Optional[WireCandidateManifest]]  # physical, source, receipt


@dataclass(frozen=True)
class _RegisteredCandidate:
    candidate: WireCandidateManifest
    source_payload: Mapping[str, Any]
    target: Mapping[str, Any]


@dataclass(frozen=True)
class _WireCallState:
    active: bool = False
    registered: Tuple[_RegisteredCandidate, ...] = ()
    current: Optional[_RegisteredCandidate] = None
    settled: Optional[Tuple[_RegisteredCandidate, PhysicalAttemptCapture]] = None
    metadata_drop_fields: Tuple[str, ...] = ()
    disclosures: Tuple[Mapping[str, Any], ...] = ()
    physical_payload: Optional[Mapping[str, Any]] = None
    logical_payload_sha256: str = ""
    speculative_cache_drop: bool = False
    suppress_commit: bool = False
    bare_effort_retry: bool = False  # only the current call carries this allowance
    schema_reader: Optional[SchemaReader] = None


_WIRE_CALL_STATE: contextvars.ContextVar[_WireCallState] = contextvars.ContextVar(
    "ouroboros_request_wire_call_state", default=_WireCallState(),
)


@contextlib.contextmanager
def request_wire_call_scope(schema_reader: Optional[SchemaReader] = None) -> Iterator[None]:
    """Own one call's candidates and its explicit schema reader. A new call inherits neither."""
    token = _WIRE_CALL_STATE.set(_WireCallState(active=True, schema_reader=schema_reader))
    try:
        yield
    except Exception as error:
        capture = getattr(error, "physical_attempt_capture", None)
        if _WIRE_CALL_STATE.get().current and getattr(capture, "provider_status_code", None) in (400, 422):
            from ouroboros.size_refusal import request_parameter_refusal

            _, field = request_parameter_refusal(error)
            if field and (limit := output_limit_evidence(field, capture)):
                error.refused_output_limit = limit
        raise
    finally:
        _WIRE_CALL_STATE.reset(token)


def request_wire_scoped(function: Any = None, *, independent: bool = False) -> Any:
    """An entry may own a fresh call; otherwise transport wrappers share the caller's scope."""
    if function is None:
        return functools.partial(request_wire_scoped, independent=independent)
    if inspect.iscoroutinefunction(function):
        @functools.wraps(function)
        async def _async(*args: Any, **kwargs: Any) -> Any:
            if not independent and _WIRE_CALL_STATE.get().active:
                return await function(*args, **kwargs)
            with request_wire_call_scope():
                return await function(*args, **kwargs)
        return _async

    @functools.wraps(function)
    def _sync(*args: Any, **kwargs: Any) -> Any:
        if not independent and _WIRE_CALL_STATE.get().active:
            return function(*args, **kwargs)
        with request_wire_call_scope():
            return function(*args, **kwargs)
    return _sync


def current_wire_schema_reader() -> Optional[SchemaReader]:
    return _WIRE_CALL_STATE.get().schema_reader


def _safe_target(target: Mapping[str, Any]) -> Dict[str, Any]:
    keys = (
        "provider", "resolved_model", "usage_model", "base_url", "contract_headers", "processing_preference",
        "processing_native_origin", "requested_reasoning_effort", "temperature_hint", "openrouter_session_base",
        "profile", "requires_reasoning_echo", "effort_is_contracted",
    )
    return {key: copy.deepcopy(target.get(key)) for key in keys if target.get(key) is not None}


def resolve_temperature_hint(target: Dict[str, Any], temperature: Any, hint: Any) -> Any:
    """The temperature this route sends, marking a host hint's origin: an explicit value wins and
    carries no mark, and raw model operations defer to provider defaults."""
    if temperature is not None or hint is None or target.get("provider") == "claudexor":
        return temperature
    target["temperature_hint"] = hint
    return hint


def _carries_temperature_hint(target: Mapping[str, Any], payload: Mapping[str, Any]) -> bool:
    hint = target.get("temperature_hint")
    return hint is not None and payload.get("temperature") == hint


def register_wire_candidate(
    candidate: WireCandidateManifest,
    *,
    source_payload: Mapping[str, Any],
    target: Mapping[str, Any],
    logical_payload: Optional[Mapping[str, Any]] = None,
) -> None:
    """Register a factory-bound candidate (the Phase-2A custom seam)."""
    if not isinstance(candidate, WireCandidateManifest):
        raise TypeError("request-wire candidate must be factory-bound")
    if physical_candidate_sha256(candidate.physical_payload()) != candidate.candidate_sha256:
        raise ValueError("request-wire candidate payload changed before registration")
    registered = _RegisteredCandidate(
        candidate=candidate,
        source_payload=copy.deepcopy(dict(source_payload)),
        target=_safe_target(target),
    )
    state = _WIRE_CALL_STATE.get()
    kept = tuple(
        item for item in state.registered
        if item.candidate.candidate_sha256 != candidate.candidate_sha256
    )
    _WIRE_CALL_STATE.set(replace(
        state,
        registered=(*kept, registered),
        current=registered,
        settled=None,
        physical_payload=candidate.physical_payload(),
        logical_payload_sha256=physical_candidate_sha256(
            logical_payload if logical_payload is not None else source_payload),
    ))


def note_provider_metadata_drop_fields(fields: Sequence[str]) -> None:
    """Stage structured exact-route metadata as success-confirmed actions."""
    normalized = tuple(sorted({
        str(field).strip()
        for field in fields
        if str(field).strip() in {*OPTIONAL_REQUEST_FIELDS, NESTED_REASONING_FIELD}
    }))
    if not normalized:
        return
    state = _WIRE_CALL_STATE.get()
    if not state.active:
        return
    _WIRE_CALL_STATE.set(replace(
        state,
        metadata_drop_fields=tuple(sorted(set(state.metadata_drop_fields) | set(normalized))),
    ))


def _profile(
    target: Mapping[str, Any],
    payload: Mapping[str, Any],
    api_surface: str,
    *,
    value_field: str = "",
) -> RequestWireProfile:
    return build_request_wire_profile(
        target,
        payload,
        api_surface=api_surface,
        evidence_scope="value" if value_field else "capability",
        value_fields=(value_field,) if value_field else (),
    )


def _candidate_spec_for_action(
    payload: Mapping[str, Any],
    action: Mapping[str, Any],
) -> WireCandidateSpec:
    dialect = infer_tool_dialect(payload)
    effort = payload_effort(payload)
    if action.get("kind") == "replace_dialect":
        dialect = str(action.get("to") or dialect)
    elif action.get("kind") == "set_value":
        effort = apply_effort_action(effort, action)
    elif action.get("kind") == "drop_field":
        fields = set(action.get("fields") or ())
        # Dropping the carrier leaves what the rest states: a local server's template switch still says none, else the
        # provider's default. After an earlier dropped carrier a withdrawal composes, and so does the switch's own drop;
        # other carrier-less drops stay non-durable (``plan_nonlearning_optional_retry``).
        if fields & {
            "reasoning_effort", "reasoning", "thinking", "output_config", NESTED_REASONING_FIELD,
        } or (not effort and (action.get("reason_code") == HINT_WITHDRAWAL_REASON
                              or fields & {NESTED_TEMPLATE_FIELD, MESSAGE_REASONING_CONTENT_FIELD, *CACHE_HINT_FIELDS})):
            effort = ("" if NESTED_TEMPLATE_FIELD in fields else template_effort(payload)) or "provider_default"
    return WireCandidateSpec(
        dialect,
        effort,
        str(action.get("reason_code") or "provider_recovery_succeeded"),
    )


def _bind_with_applications(
    *,
    target: Mapping[str, Any],
    api_surface: str,
    source_payload: Mapping[str, Any],
    requested_effort: str,
    applications: Sequence[WireAppliedAction],
    fixed_spec: Optional[WireCandidateSpec] = None,
    fixed_ordinal: Optional[int] = None,
    bound_field_prefix: WireCandidateManifest | None = None,
) -> WireCandidateManifest:
    bind = functools.partial(bind_wire_candidate, target=target, api_surface=api_surface,
                             source_payload=source_payload, requested_effort=requested_effort)
    if fixed_spec is not None:
        effort = requested_effort
        dialect = fixed_spec.tool_dialect
        for item in applications:
            action = item.action
            if action.get("kind") == "set_value":
                effort = apply_effort_action(effort, action)
            elif action.get("kind") == "drop_field" and set(
                action.get("fields") or ()
            ) & {
                "reasoning_effort", "reasoning", "thinking", "output_config",
                NESTED_REASONING_FIELD,
            }:
                effort = "provider_default"
            elif action.get("kind") == "replace_dialect":
                dialect = str(action.get("to") or dialect)
        spec = WireCandidateSpec(
            dialect,
            effort,
            fixed_spec.reason_code,
            fixed_spec.task_local,
        )
        return bind(candidate_spec=spec, ladder_ordinal=fixed_ordinal or 1,
                    applied_actions=applications, bound_field_prefix=bound_field_prefix)
    if bound_field_prefix is not None:
        spec = _candidate_spec_for_action(bound_field_prefix.physical_payload(), applications[-1].action)
        return bind(candidate_spec=spec, ladder_ordinal=len(applications) + 1,
                    applied_actions=applications, bound_field_prefix=bound_field_prefix)
    candidate = bind(candidate_spec=WireCandidateSpec(infer_tool_dialect(source_payload), requested_effort,
                                                      "requested_wire_form"), ladder_ordinal=1)
    for index, item in enumerate(applications, start=1):
        spec = _candidate_spec_for_action(candidate.physical_payload(), item.action)
        candidate = bind(candidate_spec=spec, ladder_ordinal=index + 1, applied_actions=applications[:index])
    return candidate


def _first_durable_action(
    target: Mapping[str, Any],
    payload: Mapping[str, Any],
    api_surface: str,
    requested_effort: str,
    applications: Sequence[WireAppliedAction],
    *,
    allow_dialect: bool,
) -> Optional[WireAppliedAction]:
    seen = {
        (item.profile.fingerprint, wire_action_identity(item.action))
        for item in applications
    }
    for profile, action in _records_for_step(
        target, payload, api_surface, requested_effort,
    ):
        if not allow_dialect and action.get("kind") == "replace_dialect":
            continue
        if action.get("kind") == "drop_field" and not all(
            _field_is_present(payload, str(field))
            for field in action.get("fields") or ()
        ):
            continue
        if (
            action.get("kind") == "replace_dialect"
            and action.get("from") != infer_tool_dialect(payload)
        ):
            continue
        if action.get("reason_code") == HINT_WITHDRAWAL_REASON and not _carries_temperature_hint(target, payload):
            continue
        identity = (profile.fingerprint, wire_action_identity(action))
        if identity not in seen:
            return WireAppliedAction(profile, action, "durable")
    return None


def _direct_openai_tool_source(
    target: Mapping[str, Any], payload: Mapping[str, Any], api_surface: str,
) -> bool:
    """Direct OpenAI Chat's custom-tool rail; a connection on Responses sends its function tools as they are."""
    provider = str(target.get("provider") or "").strip().lower()
    return provider == "openai" and api_surface == "chat.completions" and infer_tool_dialect(payload) == "function" and (
        payload_effort(payload) not in {"", "none"}
    )


def _prepare_direct_rung_candidate(
    target: Mapping[str, Any],
    payload: Mapping[str, Any],
    api_surface: str,
    *,
    dialect: str,
    reason_code: str,
    ordinal: int,
) -> WireCandidateManifest:
    requested = payload_effort(payload)
    source = copy.deepcopy(dict(payload))
    applications: list[WireAppliedAction] = []
    spec = WireCandidateSpec(dialect, requested, reason_code)
    for _ in range(_MAX_COMPOSED_ACTIONS):
        candidate = _bind_with_applications(
            target=target,
            api_surface=api_surface,
            source_payload=source,
            requested_effort=requested,
            applications=applications,
            fixed_spec=spec,
            fixed_ordinal=ordinal,
        )
        addition = _first_durable_action(
            target,
            candidate.physical_payload(),
            api_surface,
            requested,
            applications,
            allow_dialect=False,
        )
        if addition is None:
            return candidate
        applications.append(addition)
    return _bind_with_applications(
        target=target,
        api_surface=api_surface,
        source_payload=source,
        requested_effort=requested,
        applications=applications,
        fixed_spec=spec,
        fixed_ordinal=ordinal,
    )

def _prepare_direct_openai_candidate(
    target: Mapping[str, Any], payload: Mapping[str, Any], api_surface: str,
) -> WireCandidateManifest:
    return _prepare_direct_rung_candidate(
        target, payload, api_surface,
        dialect="openai_chat_custom",
        reason_code="requested_wire_form", ordinal=1,
    )


def _records_for_step(
    target: Mapping[str, Any],
    payload: Mapping[str, Any],
    api_surface: str,
    requested_effort: str,
) -> Tuple[Tuple[RequestWireProfile, Mapping[str, Any]], ...]:
    profiles = [_profile(target, payload, api_surface)]
    carrier = profiles[0].reasoning_carrier
    value_path = {
        "reasoning_effort": "reasoning_effort",
        "reasoning": "reasoning.effort",
        NESTED_REASONING_FIELD: "extra_body.reasoning.effort",
        "anthropic.adaptive": "output_config.effort",
    }.get(carrier, "")
    if value_path:
        profiles.append(_profile(target, payload, api_surface, value_field=value_path))
    selected = []
    for profile in profiles:
        resolution = resolve_wire_actions(
            profile,
            requested_effort=payload_effort(payload) or requested_effort,
            records=(record for record in read_wire_action_records(profile)
                     if not _changes_contracted_effort(target, record.action)),
        )
        if resolution.effort_conflict:
            continue
        selected.extend((profile, action) for action in resolution.actions)
    return tuple(selected)


def _prepare_durable_candidate(
    target: Mapping[str, Any],
    payload: Mapping[str, Any],
    api_surface: str,
) -> Optional[WireCandidateManifest]:
    requested = payload_effort(payload)
    if not requested or infer_tool_dialect(payload) == "openai_chat_custom":
        return None
    source = copy.deepcopy(dict(payload))
    applications: list[WireAppliedAction] = []

    metadata_fields = tuple(
        field for field in _WIRE_CALL_STATE.get().metadata_drop_fields
        if field in source or field == NESTED_REASONING_FIELD
    )
    if metadata_fields:
        metadata = PendingWireAction(_profile(target, source, api_surface), {
            "kind": "drop_field",
            "fields": list(metadata_fields),
            "reason_code": "provider_metadata_constraint",
        })
        applications.append(WireAppliedAction.pending(metadata))

    for _ in range(_MAX_COMPOSED_ACTIONS - len(applications)):
        candidate = _bind_with_applications(
            target=target,
            api_surface=api_surface,
            source_payload=source,
            requested_effort=requested,
            applications=applications,
        )
        current = candidate.physical_payload()
        addition = _first_durable_action(
            target, current, api_surface, requested, applications,
            allow_dialect=True,
        )
        if addition is None:
            return candidate
        applications.append(addition)
    return _bind_with_applications(
        target=target,
        api_surface=api_surface,
        source_payload=source,
        requested_effort=requested,
        applications=applications,
    )


def refresh_wire_clock(payload: Dict[str, Any], *, api_surface: str, alternating: Any = False,
                       joined: bool = False) -> Dict[str, Any]:
    """Refresh a NEW physical candidate without losing its canonical recovery source.

    Recognition precedes stamping: a projected custom-tool payload is not the
    source from which its effort/dialect actions were derived. Stamp the bound
    physical body and source with the same line. Same invocation rejoins never
    enter this preparation seam. ``alternating``, ``joined``: the line's place in the copy a
    strict template accepts or at the end of a paged form's last message (``send_clock.stamp_clock_note``).
    """
    from ouroboros.send_clock import stamp_clock_note

    registered = _registered(physical_candidate_sha256(payload))
    if registered is None:
        return stamp_clock_note(payload, blocks=api_surface == "messages", alternating=alternating, joined=joined)
    refreshed, source = rebind_clock_candidate(registered.candidate, target=registered.target,
                                               source_payload=registered.source_payload, alternating=alternating,
                                               joined=joined)
    if refreshed is registered.candidate:
        return payload  # no Main policy, or the clock sample is byte-identical
    register_wire_candidate(refreshed, source_payload=source, target=registered.target)
    return refreshed.physical_payload()


def _registered(digest: str) -> Optional[_RegisteredCandidate]:
    return next((item for item in reversed(_WIRE_CALL_STATE.get().registered)
                 if item.candidate.candidate_sha256 == digest), None)


def _rebind(registered: _RegisteredCandidate, source: Mapping[str, Any]) -> WireCandidateManifest:
    """``registered``'s wire form bound again from ``source``: its candidate spec and the actions already applied."""
    prior = registered.candidate
    return bind_wire_candidate(
        target=registered.target, api_surface=prior.source_profile.api_surface,
        source_payload=source, candidate_spec=prior.candidate_spec,
        requested_effort=prior.requested_effort, ladder_ordinal=prior.ladder_ordinal,
        applied_actions=prior.applied_actions,
    )


def rebind_registered_source(payload: Mapping[str, Any], transform: Any, *, keep_projection=False) -> Optional[Dict[str, Any]]:
    """The registered wire form of ``payload`` bound again from ``transform(its source)``, the repairs already applied
    to it kept (``applied_actions``: a learned one is learned again on success), registered; None for a payload no
    registration holds (a carrierless send). Turn-order repair reprojects; projection-independent edits (reply ceiling
    or a rejected cache hint) reseal both twins without reading the tool catalogue again."""
    registered = _registered(physical_candidate_sha256(payload))
    if registered is None:
        return None
    source = transform(copy.deepcopy(dict(registered.source_payload)))
    rebound = (_reseal_same_route(registered.candidate, target=registered.target, previous_source=registered.source_payload,
                                  source=source, physical=transform(copy.deepcopy(dict(payload))))
               if keep_projection else _rebind(registered, source))
    register_wire_candidate(rebound, source_payload=source, target=registered.target)
    return rebound.physical_payload()


def prepare_wire_payload_for_send(
    target: Mapping[str, Any],
    payload: Mapping[str, Any],
    *,
    api_surface: str,
    logical_payload: Optional[Mapping[str, Any]] = None,
    reply_budget: Optional[Tuple[str, Callable[[_WireShape, Callable[[Dict[str, Any]], _WireShape]], _WireShape]]] = None,
) -> Dict[str, Any]:
    """Project without registering; a raised Main send may size or choose a reprojected source before sealing."""
    detached = copy.deepcopy(dict(payload))
    state = _WIRE_CALL_STATE.get()

    def project(source: Dict[str, Any]) -> _WireShape:
        candidate = _project_send(target, source, api_surface)
        if candidate is not None:
            return candidate.physical_payload(), source, candidate
        for key in state.metadata_drop_fields:
            if key in _NON_REASONING_OPTIONAL_FIELDS:
                source.pop(key, None)
        return source, source, None

    if existing := _registered(physical_candidate_sha256(detached)):
        candidate, detached, target = existing.candidate, existing.source_payload, existing.target
        prepared = candidate.physical_payload(), detached, candidate
    else:
        prepared = project(detached)
    field, size = reply_budget or ("", None)
    physical, detached, candidate = size(prepared, project) if size is not None else prepared
    if field and physical[field] != detached[field]:
        source = {**detached, field: physical[field]}
        if candidate is not None:
            candidate = _reseal_same_route(candidate, target=target, previous_source=detached,
                                           source=source, physical=physical)
        detached = source
    if candidate is None:
        # A carrierless send keeps exact physical/logical identity; optional field repairs teach nothing durable.
        _WIRE_CALL_STATE.set(replace(state, current=None, settled=None, physical_payload=copy.deepcopy(physical),
            logical_payload_sha256=physical_candidate_sha256(logical_payload if logical_payload is not None else payload)))
    else:
        register_wire_candidate(candidate, source_payload=detached, target=target, logical_payload=logical_payload)
    return physical


def _project_send(target, detached, api_surface):
    try:
        return (_prepare_direct_openai_candidate(target, detached, api_surface)
                if _direct_openai_tool_source(target, detached, api_surface)
                else _prepare_durable_candidate(target, detached, api_surface))
    except CustomToolProjectionError:
        # An unrepresentable catalog is a representation failure of the CUSTOM
        # rung, not a malformed payload: fall to the function dialect (the
        # canonical source form) so a registered candidate keeps state.current
        # set and every retry rung stays reachable (E4). The generic clause
        # below used to swallow this and send the raw payload with the ladder
        # severed. The fallback bind gets its own catch: a catalog broken enough
        # to also fail the FUNCTION bind (duplicate/unnamed tools) must degrade
        # to the raw-send path below, not escape as a local ValueError that
        # kills the call before anything reaches the provider.
        try:
            return _prepare_direct_rung_candidate(target, detached, api_surface, dialect="function",
                                                  reason_code="requested_wire_form", ordinal=1)
        except (TypeError, ValueError):
            return None
    except (TypeError, ValueError):
        return None


def current_wire_candidate() -> Optional[WireCandidateManifest]:
    current = _WIRE_CALL_STATE.get().current
    return current.candidate if current is not None else None


def output_limit_evidence(field: str, attempt: Any) -> dict:
    """Read the already-bound wire, not a requested cap, a stale candidate or a new route hash."""
    state = _WIRE_CALL_STATE.get()
    candidate = state.current.candidate if state.current else None
    if candidate is None or candidate.candidate_sha256 != getattr(attempt, "candidate_raw_sha256", None):
        return {}
    cap = (state.physical_payload or {}).get(field)
    if type(cap) is not int or cap <= 0 or cap != attempt.max_completion_tokens:
        return {}
    profile, context = candidate.accepted_profile, attempt.physical_context
    return {"attempt_id": getattr(attempt, "attempt_id", None), "field": field, "value": cap,
            "binding": [attempt.model, profile.provider, profile.model, profile.endpoint_sha256, profile.api_surface,
                        profile.contract_headers_sha256, profile.provider_routing_sha256,
                        getattr(context, "window_observation_fp", ""), getattr(context, "dispatch_account", "")]}


def registered_source_payload(payload: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """The canonical source a registered wire form was bound from; None for any other payload.

    A re-finalized wire form (a clock refresh, a same-invocation rejoin) is measured on
    that source so the reply allowance stays a function of the source bytes and the
    unchanged form keeps its registration (a projected dialect carries extra bytes).
    """
    registered = _registered(physical_candidate_sha256(payload))
    return registered.source_payload if registered is not None else None


def note_wire_send_succeeded(capture: Any, target: Optional[Dict[str, Any]] = None, *,
                             unpriced_add_on: bool = False, has_nontext_input: bool = False,
                             prompt_cache_ttl: Optional[str] = None) -> None:
    state = _WIRE_CALL_STATE.get()
    if not isinstance(capture, PhysicalAttemptCapture):
        return
    if target is not None:
        target["received_attempt_id"] = capture.attempt_id
        target["received_unpriced_add_on"] = unpriced_add_on
        target["received_has_nontext_input"] = bool(has_nontext_input)
        if prompt_cache_ttl is not None:
            target["received_prompt_cache_ttl"] = prompt_cache_ttl
    if state.current and capture.candidate_raw_sha256 == state.current.candidate.candidate_sha256:
        _WIRE_CALL_STATE.set(replace(state, settled=(state.current, capture)))


def note_wire_send_failed() -> None:
    state = _WIRE_CALL_STATE.get()
    _WIRE_CALL_STATE.set(replace(state, settled=None))


def _context_overflow_evidence(error: Any) -> bool:
    from ouroboros.llm_attempt import is_size_refusal  # the shared recognition; that module imports this one

    return isinstance(error, (BaseException, Mapping)) and is_size_refusal(error)


def _field_is_present(payload: Mapping[str, Any], field: str) -> bool:
    if field in CACHE_HINT_FIELDS:
        return bool(cache_hint_holders(payload, field))
    if field == MESSAGE_REASONING_CONTENT_FIELD:
        return bool(message_reasoning_content_holders(payload))
    if field not in (NESTED_REASONING_FIELD, NESTED_TEMPLATE_FIELD):
        return field in payload
    extra = payload.get("extra_body")
    return isinstance(extra, Mapping) and isinstance(extra.get(field.removeprefix("extra_body.")), Mapping)


def _error_tokens(message: str) -> frozenset[str]:
    normalized = "".join(
        character if character.isalnum() or character in {"_", "-"} else " "
        for character in str(message or "").lower()
    )
    return frozenset(normalized.split())


def _names_exact_scalar_value(message: str, value: Any) -> bool:
    if not isinstance(value, (str, int, float, bool)) or value == "":
        return False
    low = str(message or "").lower()
    rendered = str(value).lower()
    for label in ("value", "tier"):
        for marker in (
            f"{label} '{rendered}'",
            f'{label} "{rendered}"',
            f"{label} {rendered}",
        ):
            start = low.find(marker)
            if start < 0:
                continue
            end = start + len(marker)
            if end == len(low) or not (low[end].isalnum() or low[end] in "._-"):
                return True
    return False


def _names_exact_effort_value(message: str, effort: str) -> bool:
    return bool(effort and _names_exact_scalar_value(message, effort))


def _value_evidence(message: str) -> bool:
    tokens = _error_tokens(message)
    return bool(tokens.intersection({"value", "tier"})) or any(
        marker in message for marker in _VALUE_REJECTION_MARKERS
    )


def _value_implicated(evidence: WireRejection, low: str) -> bool:
    """Recognized value evidence: typed constraints, legacy wording markers and explicit value codes."""
    return bool(evidence.value_constraint or _value_evidence(low)
                or evidence.code in VALUE_REFUSAL_CODES)


def _field_drop(*fields: str) -> Dict[str, Any]:
    return {"kind": "drop_field", "fields": list(fields), "reason_code": "provider_unsupported_field"}


def _changes_contracted_effort(target, action) -> bool:
    return target.get("effort_is_contracted") is True and (
        action.get("field") == "effort" or "reasoning_effort" in action.get("fields", ()))


def _shape_refusal(evidence: WireRejection) -> bool:
    status = evidence.status
    return (status is not None and 400 <= status < 500 and status not in _NON_COMPATIBILITY_4XX
            and not evidence.non_compatibility)


def _unknown_field_path(message: str) -> str:
    """A decoder's refused field, including a scoped address, never its list of expected keys."""
    found = UNKNOWN_FIELD.search(message)
    return diagnostic_field_path(message[found.start():]) if found else ""


def _classify_action(
    registered: _RegisteredCandidate,
    *,
    evidence: WireRejection,
    payload: Optional[Mapping[str, Any]] = None,
) -> Optional[PendingWireAction]:
    if not _shape_refusal(evidence):
        return None
    low = evidence.message
    candidate = registered.candidate
    profile = candidate.accepted_profile
    payload = candidate.physical_payload() if payload is None else payload
    hint = (_named_cache_hint(payload, evidence, low, exact=registered.target.get("effort_is_contracted") is True)[0]
            or _named_message_reasoning_content(payload, evidence, low, provider=profile.provider))
    if hint:  # before every value guard: a refused part echoes its marker as the refused value
        return PendingWireAction(profile, _field_drop(hint))
    thinking_refused = (profile.reasoning_carrier == "reasoning_effort" and not evidence.param
                        and bool(_THINKING_REFUSAL.search(field_text(low, payload.get("model")))))
    unknown = _unknown_field_path(low)
    refused = evidence.param or unknown
    unknown_field = bool(unknown) and refused == unknown
    markers = (*_VALUE_REJECTION_MARKERS, *_CAPABILITY_REJECTION_MARKERS, *_MANDATORY_MARKERS)
    if not (evidence.value_constraint or thinking_refused or unknown_field or any(marker in low for marker in markers)):
        return None
    current_effort = payload_effort(payload)
    if _parameter_filter_refusal(evidence):
        # The typed refusal never falls through to the prose heuristics: the sampling knobs
        # go, or the provider's error stands.
        filtered = _parameter_filter_drop(payload, evidence)
        return PendingWireAction(profile, filtered) if filtered is not None else None
    # Rejecting the disabled carrier's native TYPE is not rejecting an effort
    # tier. Preserve the bounded omission repair without dropping a valid
    # carrier when only output_config.effort (or a scalar tier) was refused.
    if (profile.provider == "anthropic" and profile.reasoning_carrier == "anthropic.disabled"
            and evidence.param == "thinking.type" and evidence.allowed
            and "disabled" not in evidence.allowed
            and evidence.rejected_value in {None, "disabled"}):
        return PendingWireAction(profile, _field_drop("thinking"))
    error_tokens = _error_tokens(low)
    value_path = EFFORT_VALUE_PATHS.get(profile.reasoning_carrier, "")
    aliases = effort_aliases(value_path)
    effort_implicated = refused in aliases if refused else bool(
        aliases.intersection(_PATH.findall(field_text(low, payload.get("model")))))
    if effort_implicated and (evidence.enum_unread or (
            evidence.rejected_value is not None and evidence.rejected_value != current_effort)):
        return None
    named_effort_value = _names_exact_effort_value(low, current_effort)
    # serde's "expected one of" after an unknown field lists the fields it knows, not values of the refused one.
    value_implicated = not unknown_field and _value_implicated(evidence, low)
    if (
        profile.provider == "anthropic"
        and profile.reasoning_carrier == "anthropic.disabled"
        and effort_implicated
        and not value_implicated
        and not any(marker in low for marker in _MANDATORY_MARKERS)
    ):
        return PendingWireAction(profile, _field_drop("thinking"))
    if (
        effort_implicated
        and current_effort in {"none", "minimal"}
        and any(marker in low for marker in _MANDATORY_MARKERS)
        and not evidence.value_constraint
    ):
        return PendingWireAction(profile, {
            "kind": "set_value",
            "field": "effort",
            "mode": "floor",
            "from": current_effort,
            "to": "low",
            "reason_code": "provider_required_reasoning",
        })
    if effort_implicated and (named_effort_value or evidence.allowed):
        from ouroboros.config import effort_one_step_down, effort_rank
        if current_effort in evidence.allowed:
            return None  # This constraint does not reject the candidate's value.
        # Any positively advertised reasoning tier is comparable, minimal
        # included; "none" disables reasoning and unknown tokens have no rank.
        supported = [t for t in evidence.allowed if effort_rank(t) >= effort_rank("minimal")]
        if current_effort == "none" and len(supported) < len(evidence.allowed):
            return None  # an offered off or unranked state keeps a disabled request from turning reasoning on
        prescribed = [t for t in supported if effort_rank(t) < effort_rank(current_effort)]
        # A positive enum owns the minimum when every supported tier is higher;
        # mandatory wording alone retains the legacy low-floor behavior above.
        next_effort = (max(prescribed, key=effort_rank) if prescribed else
                       min(supported, key=effort_rank) if supported else
                       "" if evidence.allowed else effort_one_step_down(current_effort))
        # An unadvertised prose walk still stops at low.
        floor = "minimal" if supported else "low"
        if effort_rank(next_effort) >= effort_rank(floor) and next_effort != current_effort:
            exact_profile = _profile(
                registered.target,
                payload,
                profile.api_surface,
                value_field=value_path,
            ) if value_path else profile
            return PendingWireAction(exact_profile, {
                "kind": "set_value",
                "field": "effort",
                "mode": "exact",
                "from": current_effort,
                "to": next_effort,
                "reason_code": "provider_prescribed_value",
            })
        return None
    if effort_implicated and value_implicated:
        return None
    if effort_implicated and current_effort in error_tokens and "extra_forbidden" not in low:  # pydantic echoes inputs
        return None
    named = _optional_field_drops(payload, evidence, refused, value_implicated, thinking_refused=thinking_refused)
    if not named:
        if value_implicated and (refused in OPTIONAL_REQUEST_FIELDS or error_tokens.intersection(OPTIONAL_REQUEST_FIELDS)):
            return None  # A validation complaint about a value does not justify a speculative drop elsewhere.
        hint_free = _field_less_hint_drop(payload, evidence, low, provider=profile.provider)
        return PendingWireAction(profile, hint_free) if hint_free is not None else None
    return PendingWireAction(profile, _field_drop(*named))


def _optional_field_drops(payload, evidence, refused, value_implicated, *, carrierless=False, thinking_refused=False):
    """Name only carried fields. ``stream_options`` does not implicate ``stream``."""
    if value_implicated:
        return []
    low, named, another = evidence.message, [], False
    fields = field_text(low, payload.get("model"))
    candidates = (_NON_REASONING_OPTIONAL_FIELDS if carrierless else
                  (*OPTIONAL_REQUEST_FIELDS, NESTED_REASONING_FIELD, NESTED_TEMPLATE_FIELD))
    tokens = _error_tokens(low)
    for field in candidates:
        aliases = {field, field.replace(".", "_"), field.split(".")[-1]}
        if field in ("reasoning", NESTED_REASONING_FIELD):  # the tier's path, and a server's own name behind a router
            aliases |= {"reasoning.effort", "reasoning_effort", "include_reasoning", "reasoningeffort"}
        if refused:
            implicated = refused.removeprefix("body.") in aliases
        elif field in {"stream", "stream_options", "prompt_cache_key"} or carrierless:
            implicated = field in tokens or (field != "stream" and field.replace("_", ".") != field
                                             and field.replace("_", ".") in low)
        else:
            implicated = (any(re.search(rf"(?<![a-z0-9_]){re.escape(alias)}(?![a-z0-9_])", fields) for alias in aliases)
                          or field == "reasoning_effort" and thinking_refused)
        if not (implicated and _field_is_present(payload, field)):
            continue
        if field != NESTED_REASONING_FIELD and _names_exact_scalar_value(low, payload.get(field)):
            return []
        another = another or field not in _WORD_CARRIERS
        if field != "temperature" or _allowed_temperatures(evidence) is None:
            named.append(field)
    if another and not refused and not _SPELLED_CARRIER.search(fields):
        named = [field for field in named if field not in _WORD_CARRIERS]
    if "stream" in named and "stream_options" in payload and "stream_options" not in named:
        named.append("stream_options")
    return named


# Z.ai's only documented refusal naming a field (https://docs.z.ai/api-reference/api-code, 2026-12-22): code 1214,
# "Parameter `${field}` is invalid. ..." and no ``param``. 1210 names none and 1213 reports one missing.
_MESSAGE_ECHO_PATH = r"(?:messages(?:\[([0-9]+)\]|\.([0-9]+))\.)?reasoning_content"
_ZAI_REFUSED_ECHO = re.compile(r"\s*parameter\s+[`'\"]?(?:body\.)?" + _MESSAGE_ECHO_PATH + r"[`'\"]?\s+is\s+invalid\b")


def _named_message_reasoning_content(
    payload: Mapping[str, Any], evidence: WireRejection, low: str, *, provider: str = "",
) -> str:
    """Strict compatible refusal naming assistant ``reasoning_content``; ignores foreign fields & value errors.
    Direct Z.ai must name it as a field: typed, unknown or in its documented 1214, never by a mention."""
    if (provider not in {"openai-compatible", "zai"} or evidence.status not in {400, 422}
            or not _field_is_present(payload, MESSAGE_REASONING_CONTENT_FIELD)):
        return ""
    unknown, tp = UNKNOWN_FIELD.search(low), evidence.typed_param
    typed_path = re.fullmatch(_MESSAGE_ECHO_PATH, tp.removeprefix("body.") if provider == "zai" else tp) if tp else None
    valid_tp = typed_path is not None
    if (unknown and unknown.group(1) != "reasoning_content") or (tp and not valid_tp):
        return ""
    if provider == "zai":
        named_path = _ZAI_REFUSED_ECHO.match(low)
        stated = diagnostic_field_path(low.strip().removeprefix("error: ")).removeprefix("body.")
        stated_path = re.fullmatch(_MESSAGE_ECHO_PATH, stated)
        if stated.startswith(("messages.", "messages[")) and not stated_path:
            return ""  # An explicit location that is not this field cannot support an unindexed param.
        for path in filter(None, (named_path, typed_path, stated_path)):
            index = path.group(1) or path.group(2)
            if index is not None:
                holders = message_reasoning_content_holders(payload)
                if not any(str(i) == (index.lstrip("0") or "0") and any(row is item for item in holders)
                           for i, row in enumerate(payload["messages"])):
                    return ""
        if named_path and "1214" in {evidence.code, *evidence.current_codes}:
            return MESSAGE_REASONING_CONTENT_FIELD
    named = (valid_tp or (unknown is not None and unknown.group(1) == "reasoning_content")
             or (provider != "zai" and "reasoning_content" in _error_tokens(low)))
    if not named or (not unknown and not any(m in low for m in _HINT_REFUSAL_MARKERS)):
        return ""
    extra = "extra_forbidden" in low or "extra inputs" in low
    return MESSAGE_REASONING_CONTENT_FIELD if (unknown or not _value_implicated(evidence, low) or extra) else ""


# A refusal of a request field, said of a cache hint the message or its path names.
_HINT_REFUSAL_MARKERS = (*_CAPABILITY_REJECTION_MARKERS, *_VALUE_REJECTION_MARKERS, "unknown field", "extra_forbidden")
# A request-schema validator's own wording: with no field of ours named it may still mean a marker.
_SCHEMA_VALIDATION_MARKERS = ("extra inputs", "extra_forbidden", "input should be")
_TOOL_CACHE_HINT_MENTION = re.compile(r"\btools\W+(?:\d+\W+)?cache_control\b")


def _named_cache_hint(payload: Mapping[str, Any], evidence: WireRejection, low: str, *, exact=False) -> tuple[str, str]:
    """A refused cache field and its location; an exact repair ignores echoed input and suggested fields."""
    low = low.strip()
    low = re.split(r"['\"]input['\"]\s*:|\binput\s*:", low, maxsplit=1)[0] if exact else low
    if not any(marker in low for marker in _HINT_REFUSAL_MARKERS):
        return "", ""
    unknown = _unknown_field_path(low)
    extra = "extra_forbidden" in low or "extra inputs" in low
    stated = unknown or diagnostic_field_path(low)
    named = (evidence.typed_param or stated).removeprefix("body.")
    if named == "prompt_cache_key":
        refused = unknown == named if unknown else extra or not _value_implicated(evidence, low)
        return (named, "") if refused and named in payload else ("", "")
    field, at = cache_hint_address(named)
    if field:
        stated_hint = cache_hint_address(stated)
        if (stated == "ttl" or stated_hint == ("cache_control.ttl", at)
                or (not exact and not (unknown or evidence.value_constraint) and (extra or not stated_hint[0])
                    and "ttl" in _error_tokens(low))):
            field = "cache_control.ttl"
        if unknown and stated_hint != (field, at) and unknown not in {named.rsplit(".", 1)[-1], "ttl" if field.endswith(".ttl") else ""}:
            return "", ""
        # A learned tool-envelope refusal applies to the catalogue, not the validator's example index.
        if not exact and field == "tools.cache_control" and re.fullmatch(r"tools(?:\.-?[0-9]{1,9})?", at):
            at = "tools"
        return (field, at) if cache_hint_holders(payload, field, at=at) else ("", "")
    if exact or (evidence.typed_param or unknown) not in {"", "ttl"}:
        return "", ""
    named = f"{evidence.param} {low}"  # retain the older bound validator's family-level diagnostic
    if "cache_control" not in named:
        return "", ""
    tool_hint = _TOOL_CACHE_HINT_MENTION.search(named) is not None
    if tool_hint and not _field_is_present(payload, "tools.cache_control"):
        return "", ""
    for field, implicated in (
        ("cache_control.ttl", "ttl" in _error_tokens(named)),
        ("tools.cache_control", tool_hint),
        ("cache_control", True),
    ):
        if implicated and _field_is_present(payload, field):
            return field, ""
    return "", ""


def _field_less_hint_drop(
    payload: Mapping[str, Any], evidence: WireRejection, low: str, *, provider: str = "",
) -> Optional[Dict[str, Any]]:
    """One marker-free retry for a schema-validation refusal that names no field of ours while
    the request carries markers or assistant reasoning_content."""
    if evidence.status not in {400, 422} or not any(marker in low for marker in _SCHEMA_VALIDATION_MARKERS):
        return None
    _, at = cache_hint_address(evidence.typed_param or _unknown_field_path(low) or diagnostic_field_path(low.strip()))
    if at == "tools" or at.startswith("tools.") or _TOOL_CACHE_HINT_MENTION.search(low):
        return None  # Even a quoted tool cache path rules out a blind drop of message markers.
    if _field_is_present(payload, "cache_control") and (not evidence.typed_param or "content" in evidence.typed_param.split(".")):
        return _field_drop("cache_control")
    if (provider == "openai-compatible" and not evidence.typed_param and not UNKNOWN_FIELD.search(low)
            and not _value_implicated(evidence, low)
            and _field_is_present(payload, MESSAGE_REASONING_CONTENT_FIELD)):
        return _field_drop(MESSAGE_REASONING_CONTENT_FIELD)
    return None


def _parameter_filter_refusal(evidence: WireRejection) -> bool:
    """OpenRouter's field-less typed routing refusal: under ``provider.require_parameters``
    it routes only to endpoints that accept EVERY requested parameter; when none is left it
    answers HTTP 404 with the typed receipt ``error.metadata.failed_routing_step ==
    "Filter by Parameters"`` and names no field."""
    return evidence.status == 404 and evidence.routing_step == "filter by parameters" and not evidence.param


def _parameter_filter_drop(payload: Mapping[str, Any], evidence: WireRejection) -> Optional[Dict[str, Any]]:
    """The drop the field-less typed routing refusal prescribes, or None.

    The host sent the parameters, so the host knows which were optional HINTS: only the
    sampling knobs (``temperature``, ``top_p``, ``top_k``) go — the common case is a reasoning
    model whose endpoints take no ``temperature``. Reasoning, ``response_format`` and tools
    shape the answer and are never dropped on this refusal; when it persists once the knobs
    are gone the provider's typed error stands (an honest failure, nothing learned). A
    rejection that names its parameter keeps the exact field logic of the classifier.
    """
    if not _parameter_filter_refusal(evidence):
        return None
    sampling = [field for field in OPTIONAL_SAMPLING_FIELDS if _field_is_present(payload, field)]
    if not sampling:
        return None
    return _field_drop(*sampling)


def _allowed_temperatures(evidence: WireRejection) -> Optional[Tuple[Tuple[float, float], ...]]:
    return allowed_temperatures(evidence.message, evidence.typed_param, evidence.allowed_numbers)


def _refuses_hint(target: Mapping[str, Any], payload: Mapping[str, Any], evidence: WireRejection) -> bool:
    """Withdraw a carried hint excluded by a readable statement, or beside an unreadable statement classified
    as a field refusal. This classification uses the bound repair's legacy wording markers plus typed value
    constraints/codes, not arbitrary value language: ``invalid parameter: temperature can only be [0, 1; 0.2]``
    still counts as a field refusal without such evidence. Explicit values have no hint to withdraw.
    Carrierless legacy repair had weaker value guards; this hint path retains the bound repair's guards."""
    if (evidence.status not in {400, 422} or evidence.non_compatibility
            or not _carries_temperature_hint(target, payload)):
        return False
    spans = _allowed_temperatures(evidence)
    if spans == ():
        text = evidence.message.lower()
        named = evidence.param == "temperature" if evidence.param else "temperature" in text
        return (named and not _value_implicated(evidence, text)
                and any(marker in text for marker in _CAPABILITY_REJECTION_MARKERS))
    return bool(spans) and not any(low <= payload["temperature"] <= high for low, high in spans)


def _classify_hint_refusal(
    registered: _RegisteredCandidate,
    *,
    evidence: WireRejection,
) -> Optional[PendingWireAction]:
    """Withdraw the host's hint a validation refusal excludes (``_refuses_hint``)."""
    candidate = registered.candidate
    if not _refuses_hint(registered.target, candidate.physical_payload(), evidence):
        return None
    return PendingWireAction(candidate.accepted_profile, _HINT_WITHDRAWAL)


def _plan_retry(evidence: WireRejection, error: Any, *, envelope: Any = None, response_body: Any = None,
                prework_conflict: Optional[Callable[[], bool]] = None,
                classify: Any = _classify_action) -> Optional[Dict[str, Any]]:
    state = _WIRE_CALL_STATE.get()
    registered = state.current
    if registered is None:
        return None
    try:
        pending = classify(registered, evidence=evidence)
        if pending is None or _changes_contracted_effort(registered.target, pending.action):
            return None
        # Only a repair confined to effort can follow a prompt-only refusal or a clean quoted SSE error.
        if not is_effort_repair(pending.action, only=True) and prework_conflict is not None and prework_conflict():
            return None
        phys_cur = state.physical_payload or registered.candidate.physical_payload()
        profile = registered.candidate.accepted_profile
        existing = registered.candidate.applied_actions
        bare_retry = evidence.bare_effort_enum and pending.action.get("kind") == "set_value"
        if is_effort_repair(pending.action) and (
                state.bare_effort_retry or (bare_retry and any(
                    item.source == "pending" and is_effort_repair(item.action) for item in existing))
                or effort_resend_withheld(error, envelope, status=evidence.status, provider=profile.provider,
                    qwencloud=is_qwencloud_target(registered.target), evidence=evidence, sent=payload_effort(phys_cur),
                    value_path=EFFORT_VALUE_PATHS.get(profile.reasoning_carrier, ""), action=pending.action,
                    classify_quote=lambda inner: _classify_action(registered, evidence=inner, payload=phys_cur),
                    response_body=response_body)):
            return None  # only a received pre-work refusal; no chain of effort repairs through a bare list
        identity = (pending.profile.fingerprint, wire_action_identity(pending.action))
        if any((item.profile.fingerprint, wire_action_identity(item.action)) == identity for item in existing):
            return None
        # Track speculative blind cache_control drops so any subsequent repair never promotes
        # unattributed Round-1 cache speculation to durable storage while keeping disclosure honest.
        speculative_cache = (
            pending.action.get("fields") == ("cache_control",)
            and not _named_cache_hint(phys_cur, evidence, evidence.message,
                                      exact=registered.target.get("effort_is_contracted") is True)[0]
        )
        # Z.ai refuses the echoes of one history (its answer names no route rule), so the transcript adopts the omission
        # (``note_replay_omission``) and the route learns nothing.
        unlearned = state.speculative_cache_drop or (
            profile.provider == "zai" and MESSAGE_REASONING_CONTENT_FIELD in (pending.action.get("fields") or ()))
        applied = WireAppliedAction.reactive(pending, task_local=registered.candidate.task_local)
        applications = (*existing, applied)
        if len(applications) > _MAX_COMPOSED_ACTIONS:
            return None
        from ouroboros.openai_chat_dispatch import is_direct_openai_ladder_candidate

        direct_rung = is_direct_openai_ladder_candidate(registered.candidate)
        bound_field_prefix = (registered.candidate if registered.candidate.custom_catalog is not None
                              and pending.action.get("kind") in {"drop_field", "set_value"} else None)
        candidate = _bind_with_applications(
            target=registered.target,
            api_surface=registered.candidate.source_profile.api_surface,
            source_payload=registered.source_payload,
            requested_effort=registered.candidate.requested_effort,
            applications=applications,
            fixed_spec=(registered.candidate.candidate_spec if direct_rung else None),
            fixed_ordinal=(registered.candidate.ladder_ordinal if direct_rung else None),
            bound_field_prefix=bound_field_prefix,
        )
        register_wire_candidate(
            candidate,
            source_payload=registered.source_payload,
            target=registered.target,
        )
        if speculative_cache or unlearned or bare_retry:
            _WIRE_CALL_STATE.set(replace(
                _WIRE_CALL_STATE.get(),
                speculative_cache_drop=state.speculative_cache_drop or speculative_cache,
                suppress_commit=state.suppress_commit or unlearned,
                bare_effort_retry=state.bare_effort_retry or bare_retry,
            ))
        if template_effort(phys_cur) and (
                pending.action.get("kind") == "set_value"
                or {"reasoning_effort", NESTED_TEMPLATE_FIELD} & set(pending.action.get("fields") or ())):
            from ouroboros.llm_attempt import grant_host_repair_send

            grant_host_repair_send()  # none's local form is the host's: its repair costs a one-send caller no send
        return candidate.physical_payload()
    except (TypeError, ValueError):
        # CustomToolProjectionError (a ValueError) is included by DESIGN here,
        # unlike prepare_wire_payload_for_send: the closed action vocabulary
        # cannot mutate tools/messages/tool_choice, so a catalog that projected
        # at bind time projects deterministically on retry, and an
        # unrepresentable one can never succeed by retrying -- "no plan" is the
        # correct plan, and the original provider error stays visible upstream.
        return None


def _plan_direct_dialect_retry(evidence: WireRejection) -> Optional[Dict[str, Any]]:
    state = _WIRE_CALL_STATE.get()
    registered = state.current
    if registered is None:
        return None
    try:
        from ouroboros.openai_chat_dispatch import plan_direct_openai_dialect_candidate

        candidate = plan_direct_openai_dialect_candidate(
            target=registered.target,
            source_payload=registered.source_payload,
            current=registered.candidate,
            refusal=evidence,
        )
        if candidate is None:
            return None
        if registered.candidate.accepted_profile.tool_dialect == "openai_chat_custom":
            candidate = _prepare_direct_rung_candidate(
                registered.target,
                registered.source_payload,
                registered.candidate.source_profile.api_surface,
                dialect="function",
                reason_code="provider_rejected_tool_dialect",
                ordinal=2,
            )
        candidate = _keep_hint_withdrawn(candidate, registered)
        register_wire_candidate(
            candidate,
            source_payload=registered.source_payload,
            target=registered.target,
        )
        return candidate.physical_payload()
    except (TypeError, ValueError):
        # Includes CustomToolProjectionError on purpose -- see _plan_retry.
        return None


def _keep_hint_withdrawn(candidate: WireCandidateManifest, previous: _RegisteredCandidate) -> WireCandidateManifest:
    """A rung rebuilt from the canonical source must not restore a hint this call withdrew."""
    if ("temperature" not in candidate.physical_payload()
            or not any(item.action.get("reason_code") == HINT_WITHDRAWAL_REASON
                       for item in previous.candidate.applied_actions)):
        return candidate
    withdrawal = WireAppliedAction.reactive(
        PendingWireAction(candidate.accepted_profile, _HINT_WITHDRAWAL), task_local=candidate.task_local,
    )
    return _bind_with_applications(
        target=previous.target,
        api_surface=candidate.source_profile.api_surface,
        source_payload=previous.source_payload,
        requested_effort=candidate.requested_effort,
        applications=(*candidate.applied_actions, withdrawal),
        fixed_spec=candidate.candidate_spec,
        fixed_ordinal=candidate.ladder_ordinal,
    )


def _ordinary_prework_conflict(error: Any, status: Optional[int], envelope: Any = None, body: Any = None) -> bool:
    if isinstance(error, BaseException):
        return raised_retry_conflicts(error, status)
    from ouroboros._usage_response import _plain
    from ouroboros.usage_accounting import last_physical_attempt_capture

    received = _plain(error if envelope is None else envelope) if body is None else body
    return returned_retry_conflicts(received, envelope, last_physical_attempt_capture())


def plan_wire_retry_from_exception(exc: BaseException) -> Optional[Dict[str, Any]]:
    if _context_overflow_evidence(exc):
        return None
    capture = getattr(exc, "physical_attempt_capture", None)
    candidate = current_wire_candidate()
    if capture is not None and (candidate is None or getattr(capture, "candidate_raw_sha256", None) != candidate.candidate_sha256):
        return None
    evidence = read_wire_rejection(exc)
    return _plan_retry(evidence, exc, prework_conflict=lambda: _ordinary_prework_conflict(exc, evidence.status))


def plan_nonlearning_optional_retry(
    payload: Mapping[str, Any], *, error: Any, body_error: bool = False,
    target: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Repair named fields on the last carrierless body without teaching the route."""
    if not isinstance(error, Mapping if body_error else BaseException) or _context_overflow_evidence(error):
        return None
    evidence = read_wire_rejection(error)
    if not body_error and raised_retry_conflicts(error, evidence.status):
        return None
    return _nonlearning_optional_retry(payload, evidence, target)


def _nonlearning_optional_retry(payload, evidence, target):
    if payload_effort(payload) or not _shape_refusal(evidence):
        return None
    low = evidence.message
    hint, at = _named_cache_hint(payload, evidence, low, exact=True)
    if not hint and (at := sealed_text_part(payload, string_refusal_path(low, evidence.typed_param))):
        hint = "cache_control"  # a string-only content refusing the list a seal mark wrapped a tool result in
    if evidence.status in {400, 422} and hint in CACHE_HINT_FIELDS:
        repaired = copy.deepcopy(dict(payload))
        drop_cache_hint(repaired, hint, at=at, restore=True)
        return repaired
    provider = str((target or {}).get("provider") or "").strip().lower()
    if not (target or {}).get("requires_reasoning_echo") and (
            _named_message_reasoning_content(payload, evidence, low, provider=provider)
            or (_field_less_hint_drop(payload, evidence, low, provider=provider) or {}).get("fields") == [MESSAGE_REASONING_CONTENT_FIELD]):
        repaired = copy.deepcopy(dict(payload))
        _drop_message_reasoning_content(repaired)
        return repaired
    if hint == "prompt_cache_key":
        named = [hint]
    elif _parameter_filter_refusal(evidence):
        named = (_parameter_filter_drop(payload, evidence) or {}).get("fields", [])
    else:
        unknown = _unknown_field_path(low)
        refused = evidence.typed_param or unknown
        unknown_field = bool(unknown and refused == unknown)
        if not (unknown_field or any(m in low for m in _CAPABILITY_REJECTION_MARKERS)):
            return None
        stated = diagnostic_field_path(low.strip())
        if not refused and (cache_hint_address(stated)[0] or stated in _NON_REASONING_OPTIONAL_FIELDS):
            refused = stated
        # A named but absent optional field cannot implicate a later one in the diagnostic.
        named = _optional_field_drops(payload, evidence, refused, not unknown_field and _value_implicated(evidence, low),
                                      carrierless=True)
    return {key: copy.deepcopy(value) for key, value in payload.items() if key not in named} if named else None


def plan_wire_retry_from_body_error(error: Any, *, envelope: Any = None) -> Optional[Dict[str, Any]]:
    """Body-error parity; status-less and 5xx bodies never authorize recovery. ``envelope``: the returned response."""
    if not isinstance(error, Mapping):
        return None
    if _context_overflow_evidence(error):
        return None
    evidence = read_wire_rejection(error)
    return _plan_retry(evidence, error, envelope=envelope,
                       prework_conflict=lambda: _ordinary_prework_conflict(error, evidence.status, envelope))


def _processing_retry(payload: Mapping[str, Any], error: Any,
                      target: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """One ordinary-speed retry after a settled, typed no-start receipt."""
    from ouroboros.transport_custody import ProcessingNotStarted
    from ouroboros.request_wire_receipts import rebind_processing_candidate

    capture = getattr(error, "physical_attempt_capture", None)
    if not isinstance(error, ProcessingNotStarted) or getattr(capture, "state", None) != "settled":
        return None
    registered = _WIRE_CALL_STATE.get().current
    route = registered.target if registered is not None else target or {}
    provider, preference = route.get("provider"), route.get("processing_preference")
    if route.get("processing_native_origin") != "preference":
        return None
    current = registered.candidate.physical_payload() if registered is not None else copy.deepcopy(dict(payload))
    if getattr(capture, "candidate_raw_sha256", None) != physical_candidate_sha256(current):
        return None
    if provider in {"openai", "openrouter"}:
        field, standard = "service_tier", "default"
        allowed = {"fast": {"fast", "priority"}, "economy": {"flex"}, "ultrafast": {"ultrafast"}}.get(preference, set())
        # The SDK merges extra_body last. Its explicit override owns this send.
        if isinstance(current.get("extra_body"), dict) and "service_tier" in current["extra_body"]:
            return None
    elif provider == "anthropic":
        field, standard = "speed", "standard"
        allowed = {"fast"} if preference == "fast" else set()
    else:
        return None
    if current.get(field) not in allowed:
        return None
    if registered is None:
        current[field] = standard
        if provider == "openrouter" and field == "service_tier":
            from ouroboros.openrouter_attribution import seal_openrouter_session_id
            seal_openrouter_session_id(route, current)
        return current
    try:
        candidate, source, send_target = rebind_processing_candidate(
            registered.candidate, target=route, source_payload=registered.source_payload,
            field_name=field, standard_value=standard,
        )
    except (TypeError, ValueError):
        return None  # The original provider refusal remains the caller's fact.
    if candidate is None:
        return source
    register_wire_candidate(candidate, source_payload=source, target=send_target)
    return candidate.physical_payload()


def plan_next_wire_retry(
    payload: Mapping[str, Any],
    *,
    error: Any,
    body_error: bool = False,
    processing_only: bool = False,
    target: Optional[Mapping[str, Any]] = None,
    envelope: Any = None,
    response_body: Any = None,
    prework_conflict: Optional[Callable[[], bool]] = None,
) -> Optional[Dict[str, Any]]:
    """One exception/body entrypoint for the bounded wire ladder. Returned replies keep the original response and
    its body beside the error node. The driver may share its strict pre-work check with its preceding cache rung."""
    if getattr(error, "stream_incomplete", False) or getattr(error, "processing_refusal_conflict", False):
        return None
    state = _WIRE_CALL_STATE.get()
    registered, physical = state.current, state.physical_payload
    digest = physical_candidate_sha256(physical) if physical is not None else ""
    if physical is not None and physical_candidate_sha256(payload) not in {
        digest, state.logical_payload_sha256,
        physical_candidate_sha256(registered.source_payload) if registered is not None else "",
    }:
        return None  # Only inputs bound by this attempt's preparation seam may recover it.
    capture = getattr(error, "physical_attempt_capture", None)
    if capture is not None and (not digest or getattr(capture, "candidate_raw_sha256", None) != digest):
        return None
    current = physical if physical is not None else payload
    from ouroboros.transport_custody import is_processing_refusal
    if processing_only or is_processing_refusal(error):
        return _processing_retry(current, error, target)
    if (not body_error and registered is not None and registered.target.get("provider") == "openai-compatible"
            and registered.candidate.source_profile.api_surface == "chat.completions"
            and refused_tool_marker(error, current)):
        # Google's own refusal (#5269), direct or forwarded: the generic classifier does not read it.
        google = _plan_retry(read_wire_rejection(error), error, classify=lambda send, **_: PendingWireAction(
            send.candidate.accepted_profile, _field_drop("tools.cache_control")))
        if google is not None:
            return google
    if not isinstance(error, Mapping if body_error else BaseException):
        return None
    if _context_overflow_evidence(error):
        return None  # the size recovery's own; no other form of the same request is smaller
    evidence = read_wire_rejection(error, response_body=response_body)
    strict = prework_conflict or functools.cache(
        lambda: _ordinary_prework_conflict(error, evidence.status, envelope, response_body))
    planned = _plan_retry(evidence, error, envelope=envelope, response_body=response_body, prework_conflict=strict)
    if planned is not None:
        return planned
    shape = _shape_refusal(evidence)
    if (body_error or shape) and strict():
        return None
    planned = (_plan_direct_dialect_retry(evidence) if shape else None) or _plan_retry(
        evidence, error, envelope=envelope, classify=_classify_hint_refusal)
    if planned is not None:
        return planned
    repaired = _nonlearning_optional_retry(current, evidence, target)
    if repaired is None and registered is None and target is not None and _refuses_hint(target, current, evidence):
        return {key: copy.deepcopy(value) for key, value in current.items() if key != "temperature"}
    return repaired


def finalize_wire_response(
    normalized_response: Mapping[str, Any],
    normalized_usage: Dict[str, Any],
    *,
    custom_receipts: Sequence[Any] = (),
) -> None:
    """Disclose the physical candidate and commit only terminal semantic success."""
    state = _WIRE_CALL_STATE.get()
    settled = state.settled
    if settled is None:
        return
    registered, capture = settled
    candidate = registered.candidate
    try:
        from ouroboros.request_wire_attempt import WireUsageDisclosure

        disclosure = WireUsageDisclosure.from_candidate(candidate, capture).as_dict()
        existing = normalized_usage.get("request_wire")
        if isinstance(existing, Mapping) and dict(existing) != disclosure:
            raise ValueError("request-wire disclosure differs from settled candidate")
        normalized_usage["request_wire"] = disclosure
        disclosures = (*state.disclosures, copy.deepcopy(disclosure))
        state = replace(state, disclosures=disclosures, settled=None)
        _WIRE_CALL_STATE.set(state)
    except (TypeError, ValueError):
        _WIRE_CALL_STATE.set(replace(state, settled=None))
        return
    if state.suppress_commit or state.current is not registered or state.physical_payload is None:
        return  # disclosure survives; only the registered send's payload may teach
    from ouroboros import _usage_response as reply
    from ouroboros.llm_stream import LATER_OUTPUT_LIMIT_USAGE_KEY
    from ouroboros.loop_output_exhaustion import reply_cut

    usability = reply.usage_reply_usability(normalized_usage, normalized_response)
    _, finish = reply.response_finish_reason(normalized_usage, normalized_response)
    if (usability == "unusable" or reply.usage_reply_unfinished(normalized_usage)
            or str(finish or "").strip().lower() in reply.OUTPUT_LIMIT_FINISH_REASONS
            or reply_cut(finish, normalized_usage.get(LATER_OUTPUT_LIMIT_USAGE_KEY), normalized_response)
            or (not state.physical_payload.get("tools") and usability != "usable")):
        # A cut Main may still continue and a reply a tool-less call cannot use (``llm._one_shot_result``)
        # are disclosed above and prove no compatibility.
        return
    try:
        observation = observe_wire_semantics(
            candidate=candidate,
            normalized_response=normalized_response,
            normalized_usage=normalized_usage,
            custom_receipts=custom_receipts,
        )
        receipt = bind_wire_compatibility_receipt(
            candidate=candidate,
            physical_attempt=capture,
            semantic_observation=observation,
        )
        commit_wire_compatibility(receipt)
    except (TypeError, ValueError):
        return


def merge_request_wire_usage(total: Dict[str, Any], usage: Mapping[str, Any]) -> None:
    """Preserve exact per-attempt disclosures across nested usage aggregation."""
    incoming = []
    history = usage.get("request_wire_history")
    if isinstance(history, list):
        incoming.extend(item for item in history if isinstance(item, Mapping))
    current = usage.get("request_wire")
    if isinstance(current, Mapping):
        incoming.append(current)
    if not incoming:
        return
    existing = total.get("request_wire_history")
    merged = [dict(item) for item in existing] if isinstance(existing, list) else []
    identities = {
        (str(item.get("attempt_id") or ""), str(item.get("candidate_sha256") or ""))
        for item in merged
    }
    omitted = int(total.get("request_wire_history_omitted") or 0)
    try:
        omitted += max(0, int(usage.get("request_wire_history_omitted") or 0))
    except (TypeError, ValueError, OverflowError):
        pass
    for item in incoming:
        identity = (str(item.get("attempt_id") or ""), str(item.get("candidate_sha256") or ""))
        if identity in identities:
            continue
        if len(merged) < _REQUEST_WIRE_HISTORY_MAX:
            merged.append(copy.deepcopy(dict(item)))
            identities.add(identity)
        else:
            omitted += 1
    total["request_wire"] = copy.deepcopy(dict(incoming[-1]))
    total["request_wire_history"] = merged
    if omitted:
        total["request_wire_history_omitted"] = omitted


def request_wire_disclosures() -> Tuple[Dict[str, Any], ...]:
    return tuple(copy.deepcopy(dict(item)) for item in _WIRE_CALL_STATE.get().disclosures)
