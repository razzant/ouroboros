"""``usage_store`` owns money in ``state/usage.sqlite``. Each physical attempt's row and summaries move
atomically with the budget check. Events and state only project them; pricing and network I/O stay outside."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import logging
import os
import pathlib
import threading
import time
import uuid
from contextvars import ContextVar
from dataclasses import InitVar, asdict, dataclass, field, replace
from typing import Any, Callable, Dict, Iterator, Literal, Optional, Tuple, get_args

from ouroboros._usage_settlement import ProviderJob, failure_settlement_price, openrouter_free_rejection, openrouter_http_400, unresolved_fields
from ouroboros.manual_pricing import pinned_bound
from ouroboros.physical_attempt_context import PhysicalAttemptContext, dispatched as _observe_dispatched, waited_admission, with_dispatch_stamp
from ouroboros.pricing import (cloudru_cost, cloudru_request_tariff, estimate_cost_optional, ordinary_reservation_second_look,
                              pin_cloudru_request)
from ouroboros._usage_response import (
    _plain, _provider_exception_facts, chat_usage_fields,
    observed_processing_mode, physical_failure_evidence,
    physical_timing_fields, provider_cost_value, refusal_conflicts, refusal_failure_payload, usage_from_failure, usage_from_response,
)
from ouroboros.review_dispatch import invoke_bound_api_review_paid_stamp
from ouroboros.transport_custody import (
    ProcessingNotStarted, YieldedToOwnerTurn, _no_create, release_pre_dispatch_attempt, report_attempt_end, single_send_claim)
from ouroboros.usage_ledger import (  # noqa: F401 — re-exported substrate
    HTTP_REFUSED, QUARANTINE_REL, BillingAuthorityUnavailable, ControlAuthorityUnavailable, UsageAccountingError,
    UsageLedgerCorrupt, UsageLockUnavailable, _drive_root, _number,
)
from ouroboros import _usage_settlement, usage_store
from ouroboros.usage_origin import UsageScope
from ouroboros.usage_store import hold as _locked  # noqa: F401 — the money acquisition primitive
from ouroboros.zai_chat import interrupted_batch_end, private_batch_diagnostic
from ouroboros._usage_rows import (  # noqa: F401  (re-exported substrate vocabulary)
    BINDING_KEYS, REVIEW_ATTRIBUTION_KEYS, _summary, _with_integrity, projection_view)
from ouroboros.usage_days import month_money
log = logging.getLogger(__name__)
__all__ = (
    "AttemptRequest", "AttemptReservation", "BillingAuthorityUnavailable", "BudgetExceeded", "ControlAuthorityUnavailable", "PhysicalAttemptCapture",
    "PhysicalAttemptContext", "PhysicalAttemptLimitExceeded", "PhysicalAttemptPreconditionFailed",
    "PhysicalAttemptPreparationFailed", "ProviderJob",
    "PhysicalAttemptState", "PHYSICAL_ATTEMPT_STATES", "POSITIVE_PHYSICAL_ATTEMPT_STATES",
    "UsageAccountingError", "UsageLedgerCorrupt", "UsageScope", "capture_attempt_ids",
    "bind_physical_attempt_context", "current_physical_attempt_context",
    "current_physical_attempt_predicate", "current_usage_scope",
    "execute_physical_attempt",
    "last_physical_attempt_capture", "last_root_accounting", "physical_attempt_capture_from_exception",
    "mark_dispatched", "mark_unresolved", "paid_admission", "physical_attempt_limit",
    "record_subscription_session",
    "record_unmetered_external_dispatch", "refresh_root_accounting",
    "release_attempt", "reserve_attempt", "settle_attempt",
    "apply_provider_price_receipt", "bind_provider_generation",
    "usage_breakdown", "usage_from_response", "usage_projection", "usage_scope",
    "usage_writer_snapshot", "read_usage_records", "wait_cancellation_cause", "wait_finalization_cause",
    "review_wave_admission",
)
_CURRENT_SCOPE: ContextVar[Optional["UsageScope"]] = ContextVar("ouroboros_usage_scope", default=None)
_ATTEMPT_COLLECTOR: ContextVar[Optional[list[str]]] = ContextVar("ouroboros_usage_attempt_collector", default=None)
_PHYSICAL_LIMIT: ContextVar[Optional["_AttemptLimit"]] = ContextVar("ouroboros_physical_attempt_limit", default=None)
_PHYSICAL_CONTEXT: ContextVar[Optional["PhysicalAttemptContext"]] = ContextVar("ouroboros_physical_attempt_context", default=None)
_PHYSICAL_PREDICATE: ContextVar[Optional[Callable[["AttemptRequest"], Any]]] = ContextVar("ouroboros_physical_attempt_predicate", default=None)
_LAST_PHYSICAL_ATTEMPT: ContextVar[Optional["PhysicalAttemptCapture"]] = ContextVar("ouroboros_last_physical_attempt", default=None)
_PHYSICAL_DRIVE_ROOT: ContextVar[Optional[Tuple[str, pathlib.Path]]] = ContextVar("ouroboros_physical_drive_root", default=None)
_ROOT_ACCOUNTING_TELEMETRY: Dict[str, Dict[str, Any]] = {}
_ROOT_ACCOUNTING_TELEMETRY_LOCK = threading.Lock()
_ROOT_ACCOUNTING_TELEMETRY_CAP = 64
_ROOT_RESERVATIONS_KEPT = 8  # identities of the newest appended reservations per root
def _stash_root_accounting(
    root_task_id: str,
    spend: Any,
    root_limit_usd: Optional[float],
    reservation: Optional[Dict[str, Any]] = None,
    *,
    integrity_degraded: bool = False,
) -> None:
    """Refresh the process-local root snapshot from the rendered ``spend`` bucket.
    ``settled_usd`` is known spend; ``accounted_usd`` includes holds. Missing values
    stay unknown (``None``), never borrowed from the other field. Only a successful
    ``reserve_attempt`` supplies ``reservation``: the row it just appended (attempt
    id, task, category, review slot). Finding that identity confirms its reservation;
    refreshes, settlements and refused reservations add no identity."""
    root_task_id = str(root_task_id or "").strip()
    if not root_task_id:
        return
    if not isinstance(spend, dict):
        raise TypeError("root accounting snapshot needs a rendered money bucket")
    accounted_usd, settled_usd = _number(spend.get("accounted_usd")), _number(spend.get("settled_usd"))
    with _ROOT_ACCOUNTING_TELEMETRY_LOCK:
        if (
            root_task_id not in _ROOT_ACCOUNTING_TELEMETRY
            and len(_ROOT_ACCOUNTING_TELEMETRY) >= _ROOT_ACCOUNTING_TELEMETRY_CAP
        ):
            oldest = min(
                _ROOT_ACCOUNTING_TELEMETRY,
                key=lambda key: _ROOT_ACCOUNTING_TELEMETRY[key]["updated_monotonic"],
            )
            _ROOT_ACCOUNTING_TELEMETRY.pop(oldest, None)
        now = time.monotonic()
        kept = list((_ROOT_ACCOUNTING_TELEMETRY.get(root_task_id) or {}).get("reservations") or [])
        if reservation:
            kept = (kept + [{**reservation, "reserved_monotonic": now}])[-_ROOT_RESERVATIONS_KEPT:]
        _ROOT_ACCOUNTING_TELEMETRY[root_task_id] = {
            "settled_usd": None if settled_usd is None else float(settled_usd),
            "accounted_usd": None if accounted_usd is None else float(accounted_usd),
            "root_limit_usd": None if root_limit_usd is None else float(root_limit_usd),
            # The projection's own integrity verdict rides the snapshot (#1196): a
            # money decision (the exact-pause grant, the Q10 refresh) refuses a
            # degraded tree instead of reading its number as room.
            "integrity_degraded": bool(integrity_degraded),
            "updated_monotonic": now,
            "reservations": kept,
        }

def last_root_accounting(root_task_id: str) -> Optional[Dict[str, Any]]:
    """Newest process-local root snapshot: the KNOWN spend (``settled_usd``)
    limits decide on, the exposure including in-flight holds
    (``accounted_usd``), and the identities of the newest appended
    reservations (each with its own ``age_sec``)."""
    with _ROOT_ACCOUNTING_TELEMETRY_LOCK:
        entry = _ROOT_ACCOUNTING_TELEMETRY.get(str(root_task_id or "").strip())
        if entry is None:
            return None
        entry = dict(entry)
    now = time.monotonic()
    entry["age_sec"] = max(0.0, now - entry.pop("updated_monotonic"))
    reservations = []
    for row in (entry.get("reservations") or []):
        row = dict(row)
        row["age_sec"] = max(0.0, now - float(row.pop("reserved_monotonic", now)))
        reservations.append(row)
    entry["reservations"] = reservations
    return entry

def refresh_root_accounting(
    drive_root: pathlib.Path | str | None,
    root_task_id: str,
    *,
    max_age_sec: float = 0.0,
    strict: bool = False,
) -> Optional[Dict[str, Any]]:
    """Refresh a stale root snapshot; on failure return stale/None, never fake $0.

    A DISPLAY reader (``strict=False``) may take the age-bounded cache, or the last
    snapshot when the ledger cannot answer now. A MONEY reader (``strict=True``: the
    exact-pause grant, the Q10 threshold refresh) gets ONE fresh successful observation
    or ``None`` — a snapshot cached before a failed read is unknown spend, not room
    (#1196, the one place that rule lives); a success still refreshes the cache.
    """
    root_task_id = str(root_task_id or "").strip()
    if not root_task_id:
        return None
    cached = None if strict else last_root_accounting(root_task_id)
    if cached is not None and max_age_sec > 0 and cached["age_sec"] <= max_age_sec:
        return cached
    try:
        # A ``group:<id>`` key is the whole-work group's accounting (``usage_admission.accounting_key``).
        group = root_task_id[len("group:"):] if root_task_id.startswith("group:") else ""
        projection = usage_projection(drive_root, root_task_id="" if group else root_task_id, billing_group_id=group)
        _stash_root_accounting(
            root_task_id,
            projection,
            _number(projection.get("limit_usd")),
            integrity_degraded=bool(projection.get("integrity_degraded")),
        )
        return last_root_accounting(root_task_id)
    except Exception:
        log.debug("root accounting refresh failed for %s", root_task_id, exc_info=True)
        return cached

def _known_spend_text(summary: Dict[str, Any]) -> str:
    """A refusal's money: the known spend that decided it, what is not counted beside it, each by its name."""
    from ouroboros.cost_projection import uncounted_money_text

    beside = uncounted_money_text(summary, decimals=6)
    return f"known=${float(_number(summary.get('settled_usd')) or 0.0):.6f}" + (f" ({beside}; not counted as spending)" if beside else "")


class BudgetExceeded(UsageAccountingError):
    """Raised before dispatch when known spend has reached an applicable limit."""

    def __init__(self, message: str, *, limit_scope: str = "global", root_task_id: str = "") -> None:
        super().__init__(message)
        self.limit_scope = str(limit_scope or "global")
        self.root_task_id = str(root_task_id or "")


class DispatchFenced(BudgetExceeded):
    """Raised before a send while an exact-pause checkpoint is being written.

    The legacy subclass routes existing catchers; ``limit_scope="pausing"``
    names a dispatch fence, never evidence of budget exhaustion. No new send
    may outrun that checkpoint (#1196).
    """


class PhysicalAttemptLimitExceeded(UsageAccountingError):
    """Raised before a provider send would exceed the caller's actor-local rail."""


class PhysicalAttemptPreparationFailed(UsageAccountingError):
    """An inspectable candidate could not be persisted before dispatch."""

    def __init__(self, message: str, *, attempt_id: str = "") -> None:
        super().__init__(message)
        self.attempt_id = str(attempt_id or "")


class PhysicalAttemptPreconditionFailed(PhysicalAttemptPreparationFailed):
    """The host rejected an immutable final-candidate fact before dispatch."""
@dataclass
class _AttemptLimit:
    maximum: int
    used: int = 0
    claimed_ids: set[str] = field(default_factory=set)
    lock: threading.Lock = field(default_factory=threading.Lock)
@dataclass(frozen=True)
class AttemptRequest:
    model: str
    provider: str
    prompt_tokens_estimate: int = 0
    max_completion_tokens: int = 0
    reservation_usd: Optional[float] = None
    max_budget_usd: Optional[float] = None
    global_limit_usd: Optional[float] = None
    drive_root: pathlib.Path | str | None = None
    task_id: str = ""
    root_task_id: str = ""
    parent_task_id: str = ""
    category: str = ""
    source: str = ""
    root_limit_usd: Optional[float] = None  # the request's independent root-spend maximum
    force_unknown_reservation: bool = False
    # Applied payload TTL; empty construction sites fall back to the owner SSOT.
    prompt_cache_ttl: str = ""
    candidate_raw_sha256: Optional[str] = None
    candidate_raw_size_bytes: Optional[int] = None
    candidate_context_sha256: Optional[str] = None
    candidate_context_size_bytes: Optional[int] = None
    candidate_measurement_kind: Literal["canonical_json_v1", "opaque"] = "opaque"
    physical_context: Optional[PhysicalAttemptContext] = None
    route_is_loopback: bool = False  # base_url reaches localhost/127.0.0.1/::1
    density_scope: Optional[str] = None  # sealed tokenizer route, "" if unknown
    # Density uses a bounded image proxy. Reservation uses the raw-base64 estimate above.
    prompt_tokens_bounded_estimate: int = 0
    global_limit_source: str = ""
    global_limit_revision: Optional[str] = None
    processing_preference: str = ""
    submitted_processing_mode: str = ""
    processing_basis: Optional[Dict[str, Any]] = None
    # Digest without the Main clock line, when present. Never a row field.
    candidate_clock_free_sha256: Optional[str] = None
    # A local route: the other turn order's exact digest (``send_clock.alternating_form``, ``llm_ollama``).
    alternate_clock_free_sha256: Optional[str] = None
    effort: Optional[Dict[str, Any]] = None
    allow_live_fetch: bool = True
    require_fresh_pricing: bool = False  # a binding decision's quote: no catalog past its TTL prices it (unknown)
    provider_receipt_binding: Optional[Dict[str, str]] = None
    # The local serving tokenizer's observation of this candidate, never a density forecast.
    prompt_tokens_exact: Optional[int] = None
    context_window_tokens_exact: Optional[int] = None
    working_reserve_tokens: Optional[int] = None
    cost_evidence: Optional[Dict[str, Any]] = None
    provider_reported_cost_only: bool = False
    estimate_ordinary_pool: bool = False
    # Whether the candidate's own OpenRouter routing may admit endpoints outside its tier pool; None: no candidate.
    provider_routing_pinned: Optional[bool] = None
    unpriced_add_on: bool = False  # Token rates alone cannot price this sealed request.
    has_nontext_input: bool = False  # Sealed OpenRouter payload carries non-text input (checked against endpoint conditional_charges).
    opencode_go: bool = False  # the exact dispatched route, not a response-supplied billing claim
    candidate_image_digests: Optional[tuple[str, ...]] = None
    prompt_count_basis: str = "prompt"  # evaluated includes backend padding; empty skips calibration
    sealed_layout: Optional[Dict[str, Any]] = None  # the send copy's layout facts for the sealed manifest (``llm_attempt._SEALED_LAYOUT``)
    connection: str = ""
    connection_revision: str = ""
    connection_profile: str = ""  # process-local health evidence from the resolved send
    cloudru_catalog: Any = field(default=None, repr=False, compare=False)  # process-local, secret-free quote binding
    openrouter_catalog: Any = field(default=None, repr=False, compare=False)  # the raised candidate's quote binding
    reseal_ordinary_chat: bool = False  # its sender can adopt a quote learned in the cold second look
    def settlement_policy(self) -> dict:  # what its settlement reads: pricing flags, the owner's tariff it pinned
        flags = {k: True for k in ("provider_reported_cost_only", "unpriced_add_on", "has_nontext_input")
                 if getattr(self, k)}
        pin = (self.cost_evidence or {}).get("manual_tariff")  # ``manual_pricing.attempt_fields``
        return {**flags, **({"manual_tariff": copy.deepcopy(pin)} if pin is not None else {})}
@dataclass(frozen=True)
class AttemptReservation:
    attempt_id: str
    drive_root: pathlib.Path
    model: str
    provider: str
    reservation_upper_bound_usd: Optional[float]
    processing_preference: str = ""
    submitted_processing_mode: str = ""
    processing_basis: Optional[Dict[str, Any]] = None
    scope: Optional[UsageScope] = None
    provider_reported_cost_only: bool = False
    unpriced_add_on: bool = False
    has_nontext_input: bool = False
    opencode_go: bool = False
    connection: str = ""
    connection_revision: str = ""
    manual_tariff: Optional[Dict[str, Any]] = None
    cloudru_tariff: Optional[tuple] = None
    send_facts: Dict[str, Any] = field(default_factory=dict, compare=False, repr=False)  # ``net_transport.send_facts_scope``
PhysicalAttemptState = Literal["reserved", "released", "dispatched", "settled", "unresolved"]
PHYSICAL_ATTEMPT_STATES = frozenset(get_args(PhysicalAttemptState))
POSITIVE_PHYSICAL_ATTEMPT_STATES = frozenset({"settled", "dispatched", "unresolved"})
@dataclass(frozen=True)
class PhysicalAttemptCapture:
    attempt_id: str
    model: str
    provider: str
    state: PhysicalAttemptState
    candidate_measurement_kind: Literal["canonical_json_v1", "opaque"]
    max_completion_tokens: int = 0
    candidate_raw_sha256: Optional[str] = None
    candidate_raw_size_bytes: Optional[int] = None
    candidate_context_sha256: Optional[str] = None
    candidate_context_size_bytes: Optional[int] = None
    candidate_manifest_ref: Optional[Dict[str, Any]] = None
    physical_context: Optional[PhysicalAttemptContext] = None
    provider_status_code: Optional[int] = None
    provider_code: str = ""
    provider_error_type: str = ""
    provider_error: str = ""
    route_is_loopback: bool = False  # see AttemptRequest.route_is_loopback
    processing_preference: str = ""
    submitted_processing_mode: str = ""
    processing_basis: Optional[Dict[str, Any]] = None
    effort: Optional[Dict[str, Any]] = None
    prompt_tokens_bounded_estimate: int = 0  # fit-estimator count of these bytes; 0 unknown
    prompt_tokens_exact: Optional[int] = None  # same candidate's serving-tokenizer count; 0 is a count
    context_window_tokens_exact: Optional[int] = None
    provider_reported_cost_only: bool = False
    candidate_image_digests: Optional[tuple[str, ...]] = None
    api_surface: str = ""  # the dispatched request's receipt binding, not the fit plan
    settled_price: Optional[Dict[str, Any]] = None  # the amount a pinned tariff settled (``pinned_reply_price``)
    connection_revision: InitVar[str] = ""  # live refusal attribution even without a fit; never serialized
    connection_profile: InitVar[Optional[str]] = None  # same private capture; '' means ordinary, None unobserved
    density_scope: Optional[str] = None  # the answer's observed scope, never its prepared target
    refused_key: InitVar[str] = ""  # per-attempt OpenRouter payment refusal, independent of connection revisions

    def __post_init__(self, connection_revision: str, connection_profile: Optional[str], refused_key: str) -> None:
        object.__setattr__(self, "connection_revision", connection_revision)
        object.__setattr__(self, "connection_profile", connection_profile)
        object.__setattr__(self, "refused_key", refused_key)

@contextlib.contextmanager
def usage_scope(scope: UsageScope) -> Iterator[UsageScope]:
    """Bind task/root attribution for physical sends in this execution context."""
    token = _CURRENT_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _CURRENT_SCOPE.reset(token)


def current_usage_scope() -> Optional[UsageScope]:
    """Return the immutable scope bound to this execution context, if any."""
    return _CURRENT_SCOPE.get()


@contextlib.contextmanager
def bind_physical_attempt_context(
    context: Optional[PhysicalAttemptContext],
    candidate_predicate: Optional[Callable[[AttemptRequest], Any]] = None,
) -> Iterator[Optional[PhysicalAttemptContext]]:
    """Bind frozen Main metadata (None = no Main metadata) and/or a final-fact predicate."""
    if context is not None and not isinstance(context, PhysicalAttemptContext):
        raise TypeError("physical attempt context must be PhysicalAttemptContext")
    context_token = _PHYSICAL_CONTEXT.set(context)
    predicate_token = _PHYSICAL_PREDICATE.set(candidate_predicate)
    try:
        yield context
    finally:
        _PHYSICAL_PREDICATE.reset(predicate_token)
        _PHYSICAL_CONTEXT.reset(context_token)


def current_physical_attempt_context() -> Optional[PhysicalAttemptContext]:
    return _PHYSICAL_CONTEXT.get()


def current_physical_attempt_predicate() -> Optional[Callable[[AttemptRequest], Any]]:
    return _PHYSICAL_PREDICATE.get()
def last_physical_attempt_capture() -> Optional[PhysicalAttemptCapture]:
    return _LAST_PHYSICAL_ATTEMPT.get()


def current_physical_attempt_drive_root() -> Optional[pathlib.Path]:
    """Execution-local evidence root; not a serialized capture/IPC field."""
    bound, capture = _PHYSICAL_DRIVE_ROOT.get(), _LAST_PHYSICAL_ATTEMPT.get()
    return bound[1] if bound and capture and bound[0] == capture.attempt_id else None


def adopt_physical_attempt_capture(capture: Optional[PhysicalAttemptCapture]) -> None:
    """Project a worker thread's accounted receipt in its awaiting caller, clearing prior attribution on None.
    This does not reserve, settle or forgive an attempt."""
    if capture is not None and not isinstance(capture, PhysicalAttemptCapture):
        raise TypeError("Expected a physical attempt capture")
    _LAST_PHYSICAL_ATTEMPT.set(capture)


def physical_attempt_capture_from_exception(exc: BaseException) -> Optional[PhysicalAttemptCapture]:
    capture = getattr(exc, "physical_attempt_capture", None)
    return capture if isinstance(capture, PhysicalAttemptCapture) else last_physical_attempt_capture()
@contextlib.contextmanager
def capture_attempt_ids() -> Iterator[list[str]]:
    """Collect physical attempt ids for one compatibility ``llm_usage`` row."""
    bucket: list[str] = []
    token = _ATTEMPT_COLLECTOR.set(bucket)
    try:
        yield bucket
    except BaseException as exc:
        # An abandoned call names only what may still run (``_usage_wait``); all its attempts stand beside that one.
        named = "call_attempt_ids" if getattr(exc, "receiver_abandoned", False) else "ledger_attempt_ids"
        prior = [str(v) for v in (getattr(exc, named, None) or []) if v]
        try:
            setattr(exc, named, list(dict.fromkeys([*prior, *bucket])))
        except Exception: pass
        raise
    finally:
        _ATTEMPT_COLLECTOR.reset(token)
@contextlib.contextmanager
def physical_attempt_limit(maximum: int) -> Iterator[None]:
    """Bound physical provider sends in this actor context (a P3 packet reviewer's rail uses 2)."""
    state = _AttemptLimit(maximum=max(0, int(maximum)))
    token = _PHYSICAL_LIMIT.set(state)
    try:
        yield
    finally:
        _PHYSICAL_LIMIT.reset(token)
def _claim_physical_dispatch(attempt_id: str = "") -> None:
    state = _PHYSICAL_LIMIT.get()
    if state is None:
        return
    with state.lock:
        if state.used >= state.maximum:
            raise PhysicalAttemptLimitExceeded(f"physical attempt limit exhausted ({state.used}/{state.maximum})")
        state.used += 1
        if attempt_id:
            state.claimed_ids.add(attempt_id)


def _merge_scope(request: AttemptRequest) -> Tuple[AttemptRequest, UsageScope]:
    bound = _CURRENT_SCOPE.get() or UsageScope()
    task_id = str(request.task_id or bound.task_id or "")
    root_task_id = str(request.root_task_id or bound.root_task_id or task_id)
    same_root = root_task_id == str(bound.root_task_id or bound.task_id or "")
    limit_owner = request if request.global_limit_usd is not None else bound
    limit_source = limit_owner.global_limit_source or (
        "attempt_request" if limit_owner is request else "usage_scope"
    )
    scope = UsageScope(
        drive_root=request.drive_root or bound.drive_root,
        task_id=task_id,
        root_task_id=root_task_id,
        parent_task_id=str(request.parent_task_id or (bound.parent_task_id if same_root else "") or ""),
        category=str(request.category or bound.category or "task"),
        source=str(request.source or bound.source or "llm"),
        non_task_operation=bound.non_task_operation and same_root,
        consciousness_cause=bound.consciousness_cause if same_root else "",
        **{key: str(getattr(bound, key, "") or "") for key in REVIEW_ATTRIBUTION_KEYS},
        global_limit_usd=limit_owner.global_limit_usd,
        root_cost_ceiling_usd=bound.root_cost_ceiling_usd if same_root else None,
        global_limit_source=limit_source if limit_owner.global_limit_usd is not None else "",
        global_limit_revision=limit_owner.global_limit_revision if limit_owner.global_limit_usd is not None else None,
        **({key: getattr(bound, key) for key in BINDING_KEYS if key != "root_task_id"}
           if same_root else {}),
    )
    # Bare AttemptRequest is the ledger primitive; task consumers bind a UsageScope.
    # Only task-bound execution resolves durable lineage here (a synthetic raw
    # ledger request does not manufacture a task result).
    if not scope.non_task_operation and not scope.billing_group_id and bound.task_id and scope.root_task_id and scope.drive_root:
        from ouroboros.usage_admission import task_billing_fields

        scope = replace(scope, **task_billing_fields({"id": scope.task_id}, scope.root_task_id,
                                                    scope.root_limit_usd, scope.drive_root))
    # Bare ledger callers historically used the request's cap as the whole root binding.
    if (request.root_limit_usd is not None and not bound.task_id
            and scope.root_limit_usd is None and not scope.root_limit_source):
        scope = replace(scope, root_limit_usd=request.root_limit_usd, root_limit_source="attempt_request", root_limit_revision=None)
    if request.global_limit_usd is None and scope.global_limit_usd is not None:
        request = replace(request, global_limit_usd=scope.global_limit_usd,
                          global_limit_source=scope.global_limit_source,
                          global_limit_revision=scope.global_limit_revision)
    if not request.task_id and scope.task_id:
        # The reservation below keys the task's observed cache split off this id.
        request = replace(request, task_id=scope.task_id, root_task_id=scope.root_task_id)
    return request, scope
from ouroboros._usage_cache_splits import (  # noqa: F401,E402  (re-exported seam)
    invalidate_task_cache_splits, last_task_cache_split, reservation_cache_usage,
    reset_task_cache_splits as _reset_task_cache_splits, stash_task_cache_split)


def usage_projection(drive_root=None, *, root_task_id="", global_limit_usd=None,
                     include_roots=False, allow_stale=False, billing_group_id=""):
    """Current read-side projection from the store's summaries; the recorded
    rows retain historical caps. ``include_roots`` (an explicit request) adds
    the per-root map."""
    from ouroboros.usage_admission import current_usage_projection
    return current_usage_projection(drive_root, root_task_id=root_task_id, global_limit_usd=global_limit_usd,
        include_roots=include_roots, allow_stale=allow_stale, billing_group_id=billing_group_id)


def usage_breakdown(
    drive_root: pathlib.Path | str | None = None,
    *,
    root_task_id: str = "",
    task_id: str = "", allow_stale: bool = False, include_owners: bool = False,
    include_custody: bool = False, custody_root=None,
) -> Dict[str, Any]:
    """Physical-call/token/cost buckets of the global scope, one root or one
    task, read from the store's summaries in one transaction (an addressed
    root+task pair aggregates only its own rows). ``_ledger_high_water_seq`` is
    the ``[epoch, seq]`` publication marker of the SAME read. The global
    per-task/per-root maps enumerate every owner and are rendered only with
    ``include_owners``. ``allow_stale`` is a display read: after the short
    display wait it raises ``UsageLockUnavailable`` (unavailable, never zero).
    ``include_custody`` is for finality/display consumers only: observe execution
    coverage first, then join receipts and amounts in this same money read.
    Amount-only admission and pacing never read custody."""
    root = _drive_root(drive_root)
    from ouroboros._usage_rows import breakdown_read
    from ouroboros.delegate_custody_usage import cost_coverage, cost_snapshot, project_cost_breakdown
    custody = (cost_snapshot(root, task_id=task_id, root_task_id=root_task_id,
                             custody_root=custody_root, allow_stale=allow_stale)
               if include_custody and (task_id or root_task_id) else None)
    with usage_store.read(root, allow_stale=allow_stale) as txn:  # rows captured here, rendered after it closed
        render = breakdown_read(txn, root_task_id=root_task_id, task_id=task_id, include_owners=include_owners)
        marker, joined = txn.marker(), (cost_coverage(custody, txn, root) if custody is not None else None)
    result = render(usage_store.integrity_degraded(root))
    result["_ledger_high_water_seq"] = marker
    return project_cost_breakdown(result, joined) if joined is not None else result


def usage_writer_snapshot(
    drive_root: pathlib.Path | str | None = None, *, allow_stale: bool = False,
    limit_usd: Optional[float] = None, month: bool = False,
) -> Dict[str, Any]:
    """The compatibility writer's slim read: the global totals it persists, the
    publication marker, the OpenRouter provider bucket its drift check compares
    and the totals-only projection of the money the limit in force counts (under
    ``limit_usd``), all from ONE store read; for ``/api/state`` the ``month``'s
    facts too (``usage_days.month_of``), of the same reading of its days, so one body names one number."""
    root = _drive_root(drive_root)
    with usage_store.read(root, allow_stale=allow_stale) as txn:
        top, openrouter, marker = txn.bucket("global"), txn.bucket("provider", "openrouter"), txn.marker()
        degraded = usage_store.integrity_degraded(root)
        facts, money = month_money(txn) if month else ({}, None)
        projection = projection_view(txn, limit=limit_usd, degraded=degraded, money=money)
    provider = openrouter.render_breakdown() if openrouter.rows else None
    if provider is not None and degraded:
        _with_integrity(provider, True)
    return {
        **_with_integrity(top.render_breakdown(), degraded),
        "_ledger_high_water_seq": marker,
        "by_provider": {"openrouter": provider} if provider is not None else {},
        "_usage_projection": projection, **({"_month": facts} if month else {}),
    }


def read_usage_records(drive_root: pathlib.Path | str | None = None, *, final_only: bool = False) -> list:
    """Every attempt's current row, in write order. Explicit audits and the
    export only (the store keeps no superseded rows, so ``final_only`` is
    implied); ordinary readers use summaries and addressed rows."""
    del final_only
    return usage_store.read_usage_records(_drive_root(drive_root))


def _reservation_cost(request: AttemptRequest, *, allow_ordinary_lookup: bool = False, allow_stale_cloudru: bool = False) -> Optional[float]:
    explicit = request.max_budget_usd if request.max_budget_usd is not None else request.reservation_usd
    if explicit is not None:
        return _number(explicit)
    if request.force_unknown_reservation:
        return None
    provider = str(request.provider or "").strip().lower()
    if provider == "local":
        return 0.0
    # Money holds use the raw, base64-inclusive estimate, not the bounded density proxy (owner 3=A).
    prompt_tokens = max(0, int(request.prompt_tokens_estimate or 0))
    # Keep the measured 1.10 envelope for OpenAI-family chars/4 estimates.
    from ouroboros.provider_models import normalize_model_identity
    normalized_model = normalize_model_identity(str(request.model or "").lstrip("~"))
    if provider in {"openai", "openrouter"} and normalized_model.startswith("openai/"):
        prompt_tokens = (prompt_tokens * 11 + 9) // 10
    completion_tokens = max(0, int(request.max_completion_tokens or 0))
    if provider == "cloudru":
        return cloudru_cost(cloudru_request_tariff(request, allow_ordinary_lookup=allow_ordinary_lookup, allow_stale=allow_stale_cloudru),
                            prompt_tokens, completion_tokens, reservation_cache_usage(request, prompt_tokens), nontext=request.has_nontext_input)
    pricing_mode = "ordinary" if request.estimate_ordinary_pool else request.submitted_processing_mode
    # A compatible endpoint shares no public tariff: only the owner's tariff its candidate pinned can bound it.
    estimate = None if request.provider_reported_cost_only else estimate_cost_optional(
        request.model, prompt_tokens, completion_tokens,
        cache_usage=reservation_cache_usage(request, prompt_tokens),
        allow_live_fetch=request.allow_live_fetch and (not request.estimate_ordinary_pool or allow_ordinary_lookup),
        provider=request.provider, has_nontext_input=request.has_nontext_input,
        **({"processing_mode": pricing_mode} if pricing_mode else {}),
        **({"routing_pinned": request.provider_routing_pinned} if request.provider_routing_pinned is not None else {}),
        **({"require_fresh": True} if request.require_fresh_pricing else {}),
        **({"openrouter_catalog": request.openrouter_catalog} if request.openrouter_catalog is not None else {}),
    )
    return estimate if estimate is not None else pinned_bound(request.cost_evidence, prompt_tokens, completion_tokens)


def _global_limit(request: AttemptRequest) -> float:
    if request.global_limit_usd is not None:
        return max(0.0, float(request.global_limit_usd))
    from ouroboros.settings_setup_contract import resolve_total_budget_usd

    configured = resolve_total_budget_usd()
    return float("inf") if configured is None else max(0.0, configured)


_SUBSCRIPTION_OR_LOCAL = frozenset({"claudexor", "local"})  # the owned subscription engine, the local lane


def paid_admission(provider: Any, bound: Any, *, billed: bool = False) -> bool:
    """Whether one attempt needs PAID admission, the only kind a reached GLOBAL limit refuses
    (owner 2A, 04.11; BIBLE P8). A known positive price pays. A known $0 does not, nor does an
    unknown price on the subscription engine or the local lane (on every API provider it pays),
    unless that route's own receipts already carried cash (``billed``: refused from the next call,
    so a tariff that turns paid overshoots by one call). The ledger keeps an unknown price unknown."""
    if billed or bound is not None and float(bound) > 0:
        return True
    return bound is None and str(provider or "").strip().lower() not in _SUBSCRIPTION_OR_LOCAL


def _paid_at_limit(view: Any, provider: Any, bound: Any, model: Any) -> bool:
    """``paid_admission`` inside the money transaction; a route's evidence is its model summary's settled cash, read
    where it can decide: a known $0, or an unknown price on the subscription engine or the local lane."""
    free = (bound is None and str(provider or "").strip().lower() in _SUBSCRIPTION_OR_LOCAL
            or bound is not None and float(bound) <= 0)
    return paid_admission(provider, bound, billed=free and view.bucket("model", str(model or "")).cash[0] > 0)


def _check_dispatch_fences(scope: UsageScope, root: pathlib.Path) -> None:
    from ouroboros.budget_pause import budget_fence_selected, dispatch_fenced

    if dispatch_fenced(scope.task_id):
        # Process-local pause fence: no NEW send (loop, tool, reviewer, verdict
        # extraction) under a task that is writing its exact pause checkpoint.
        raise DispatchFenced(
            f"model dispatch fenced: task {scope.task_id} is entering an exact pause",
            limit_scope="pausing", root_task_id=scope.root_task_id)
    from ouroboros.queue_observation import dispatch_probe, valid_dispatch_facts

    root_task_id = str(scope.root_task_id or "").strip()
    snapshot_path = root / "state" / "queue_dispatch.json"
    if root_task_id and any((root / "state" / name).exists() for name in ("queue_dispatch.json", "queue_snapshot.json", "queue.alive")):
        snapshot = dispatch_probe(root)
        if snapshot is None:
            raise ControlAuthorityUnavailable(f"root budget fence authority unavailable: {snapshot_path}", cause="dispatch_fence_unreadable")
        if not valid_dispatch_facts(snapshot):
            raise ControlAuthorityUnavailable(f"invalid root budget fence authority: {snapshot_path}", cause="dispatch_fence_invalid")
        for row in snapshot["budget_root_fences"]:
            if (str(row.get("root_task_id") or "") != root_task_id or row.get("cause") == "owner_pause"
                    or str(row.get("status") or "") not in {"active", "paused"}):
                continue  # an owner Pause gates launches itself (owner_pause.py): never a money stop
            member = (snapshot.get("members") or {}).get(scope.task_id)
            selected = budget_fence_selected(member, row)
            if not selected:
                raise BudgetExceeded(
                    f"root model dispatch paused pending explicit resume for {scope.root_task_id}",
                    limit_scope="root",
                    root_task_id=scope.root_task_id,
                )


def reserve_attempt(request: AttemptRequest) -> AttemptReservation:
    """Atomically check global/root/group limits and record a ``reserved`` attempt whose row carries the applied global limit, its source and revision."""
    from ouroboros._usage_wait import retry_presend, send_acquisition

    request, scope = retry_presend(lambda: _merge_scope(request), check=False)
    root = _drive_root(scope.drive_root)

    _check_dispatch_fences(scope, root)
    acquire = send_acquisition(lambda: _check_dispatch_fences(scope, root))
    if admit := waited_admission():
        admit()  # before a tariff is read over the network, here and at the second look below
    request = pin_cloudru_request(request)  # price this candidate outside the money transaction
    bound, attempt_id = _reservation_cost(request), uuid.uuid4().hex

    def reserve():
        nonlocal scope
        _current_request, scope = _merge_scope(request)
        with acquire(root) as view:
            _check_dispatch_fences(scope, root)
            global_limit = _global_limit(request)
            # Owner 2A: the reached global limit refuses paid admission only (root/group still refuse all).
            if view.exceeds_limit(global_limit) and _paid_at_limit(view, request.provider, bound, request.model):
                raise BudgetExceeded(
                    f"global model budget exhausted: {_known_spend_text(view.summary())}, "
                    f"limit=${global_limit:.6f}",
                    limit_scope="global",
                    root_task_id=scope.root_task_id,
                )
            from ouroboros.usage_admission import raise_work_refusal, scope_group

            # Every rooted attempt refreshes the subtree telemetry, cap or not; the row keeps the original binding.
            root_limit, group_limit = raise_work_refusal(view, scope, request_root_limit=request.root_limit_usd)
            group_id, bound_group_limit = scope_group(scope)
            view.write(
                    {
                        "kind": "attempt",
                        "attempt_id": attempt_id,
                        "state": "reserved",
                        "model": str(request.model or ""),
                        "provider": str(request.provider or "unknown"),
                        **({"connection": request.connection} if request.connection else {}),
                        "reservation_upper_bound_usd": bound,
                        "pricing_known": bound is not None,
                        "reservation_basis": (
                            "opaque_unknown"
                            if request.force_unknown_reservation and bound is None
                            else "unknown_pricing" if bound is None
                            else "explicit_upper_bound" if request.max_budget_usd is not None else "linear_pricing"
                        ),
                        "task_id": scope.task_id,
                        "root_task_id": scope.root_task_id,
                        "parent_task_id": scope.parent_task_id,
                        "billing_group_id": group_id, "billing_group_limit_usd": bound_group_limit,
                        "billing_group_limit_source": scope.billing_group_limit_source,
                        "billing_group_limit_revision": scope.billing_group_limit_revision,
                        "category": scope.category,
                        **({"consciousness_cause": scope.consciousness_cause} if scope.consciousness_cause else {}),
                        **({"non_task_operation": True} if scope.non_task_operation else {}),
                        "source": scope.source,
                        **{key: str(getattr(scope, key, "") or "") for key in REVIEW_ATTRIBUTION_KEYS},
                        # The value checked above, including a resolver fallback, is
                        # the applied limit. A scope snapshot is not a held share.
                        "global_limit_usd": None if global_limit == float("inf") else global_limit,
                        "global_limit_unbounded": global_limit == float("inf"),
                        "global_limit_source": scope.global_limit_source or "settings_budget_resolver",
                        "global_limit_revision": scope.global_limit_revision,
                        "root_limit_usd": scope.root_limit_usd,
                        "root_limit_source": scope.root_limit_source, "root_limit_revision": scope.root_limit_revision,
                        "request_root_limit_usd": request.root_limit_usd,
                        "candidate_raw_sha256": request.candidate_raw_sha256,
                        "candidate_raw_size_bytes": request.candidate_raw_size_bytes,
                        "candidate_context_sha256": request.candidate_context_sha256,
                        "candidate_context_size_bytes": request.candidate_context_size_bytes,
                        "candidate_measurement_kind": request.candidate_measurement_kind,
                        "physical_context": asdict(request.physical_context) if request.physical_context else None,
                        **({"provider_receipt_binding": copy.deepcopy(request.provider_receipt_binding)}
                           if request.provider_receipt_binding else {}),
                        **({"cost_evidence": copy.deepcopy(request.cost_evidence)} if request.cost_evidence is not None else {}),
                        **request.settlement_policy(),
                        **({"effort": copy.deepcopy(request.effort)} if request.effort is not None else {}),
                        **({"processing_preference": request.processing_preference,
                            "submitted_processing_mode": request.submitted_processing_mode,
                            "processing_basis": copy.deepcopy(request.processing_basis)}
                           if request.processing_preference or request.submitted_processing_mode
                           or request.processing_basis else {}),
                    }
            )
            if group_id:
                _stash_root_accounting(f"group:{group_id}",
                                       view.summary(billing_group_id=group_id), group_limit)
            if scope.root_task_id:
                _stash_root_accounting(
                    scope.root_task_id,
                    view.summary(scope.root_task_id),
                    root_limit,
                    reservation={
                        "attempt_id": attempt_id, "task_id": scope.task_id,
                        "category": scope.category,
                        **({"consciousness_cause": scope.consciousness_cause} if scope.consciousness_cause else {}), "review_slot_id": scope.review_slot_id,
                    },
                )

    try:
        retry_presend(reserve, check=False)
    except BudgetExceeded as refused:
        # An unknown OpenRouter ordinary pool gets a cold read only at a reached limit (#5062).
        if refused.limit_scope != "global" or bound is not None or not (
                request.estimate_ordinary_pool and request.allow_live_fetch):
            raise
        if admit := waited_admission():
            admit()
        bound = _reservation_cost(ordinary_reservation_second_look(request), allow_ordinary_lookup=True)
        retry_presend(reserve, check=False)
    if (bucket := _ATTEMPT_COLLECTOR.get()) is not None:
        bucket.append(attempt_id)
    return AttemptReservation(attempt_id, root, request.model, request.provider, bound,
                              request.processing_preference, request.submitted_processing_mode,
                              copy.deepcopy(request.processing_basis), scope=scope, opencode_go=request.opencode_go,
                              connection=request.connection, connection_revision=request.connection_revision,
                              cloudru_tariff=(request.cost_evidence or {}).get("cloudru_tariff"), **request.settlement_policy())


def record_unmetered_external_dispatch(
    dispatch_id: str,
    *,
    drive_root: pathlib.Path | str | None = None,
    model: str = "",
    provider: str = "external",
    task_id: str = "",
    root_task_id: str = "",
    parent_task_id: str = "",
    category: str = "external",
    source: str = "external_skill",
    prompt_tokens: int = 0, completion_tokens: int = 0,
    non_task_operation: bool = False,
) -> str:
    """Idempotently record a dispatch bypassing core metering; a host call site binds ``non_task_operation``."""
    stable_id = str(dispatch_id or "").strip()
    if not stable_id:
        raise UsageAccountingError("external unmetered dispatch requires a stable dispatch_id")
    bound = _CURRENT_SCOPE.get() or UsageScope()
    root = _drive_root(drive_root or bound.drive_root)
    identity = hashlib.sha256(stable_id.encode("utf-8")).hexdigest()
    attempt_id = f"external-{identity[:24]}"
    from ouroboros.usage_admission import settlement_billing_fields

    real_task = str(task_id or bound.task_id or "")
    real_root = str(root_task_id or (bound.root_task_id if not task_id else "") or real_task)
    billing = {"billing_group_id": real_root} if non_task_operation else settlement_billing_fields(root, real_task, real_root)
    row = {
        "kind": "external_unmetered",
        "attempt_id": attempt_id,
        "state": "settled",
        "model": str(model or ""),
        "provider": str(provider or "external"),
        "cost_usd": None,
        "cost_final": False,
        "reservation_upper_bound_usd": None,
        "prompt_tokens": max(0, int(prompt_tokens or 0)),
        "completion_tokens": max(0, int(completion_tokens or 0)),
        "task_id": real_task,
        "root_task_id": real_root,
        **({"consciousness_cause": bound.consciousness_cause}
           if bound.consciousness_cause and real_root == (bound.root_task_id or bound.task_id) else {}),
        "parent_task_id": str(parent_task_id or bound.parent_task_id or ""),
        **{key: value for key, value in billing.items() if key.startswith("billing_group_")},
        "category": str(category or bound.category or "external"),
        "source": str(source or bound.source or "external_skill"),
        "external_dispatch_id_sha256": identity,
    }
    return _record_one_shot(root, row)


def _record_one_shot(root: pathlib.Path, row: Dict[str, Any]) -> str:
    """Idempotently record a one-shot row: an identical identity
    (``_usage_rows.one_shot_identity``) returns the stored attempt, a replay
    under a DIFFERENT identity is a conflict, never a silent overwrite."""
    with _locked(root) as txn:
        if txn.recorded_one_shot(row) is None:
            txn.write(row)
    return str(row["attempt_id"])


def record_subscription_session(
    session_id: str,
    *,
    drive_root: pathlib.Path | str | None = None,
    route: str,
    model: str = "",
    task_id: str = "",
    root_task_id: str = "",
    parent_task_id: str = "",
    category: str = "subagent",
    source: str = "delegated_subagent",
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    cached_tokens: int | None = None,
    reset_at: str = "",
    spend_usd: float | None = None,
    spend_estimated: bool = False, budget: Dict[str, Any] | None = None,
    credential_profile_id: str = "",
    access_profile: str = "",
    input_token_usage: Dict[str, Any] | None = None,
    review_skill: str = "", review_wave_id: str = "", review_slot_id: str = "",
    attempt_execution: Optional[list[Dict[str, Any]]] = None,
    effort_resolution: Optional[Dict[str, Any]] = None,
) -> str:
    """Record one idempotent session; model observation is not session identity.

    A later model disclosure replays the existing row byte-for-byte, without
    repricing or rewriting it. Custody carries the newly observed actor facts.

    ``input_token_usage`` is the harness's optional NORMALIZED input split
    (total, cache read, cache write). It is validated here, the one place that
    persists it, and it is deliberately outside the idempotent identity: an
    engine that starts reporting it must not rewrite or duplicate a row already
    settled without it. The input axes are that split, a direct call's meaning (unknown where it
    is); the harness's own counters, of differing meanings, stay in ``harness_tokens``.
    """
    stable_id, route_id = str(session_id or "").strip(), str(route or "").strip()
    if not stable_id or not route_id:
        raise UsageAccountingError("subscription session requires a stable session_id and route")
    bound = _CURRENT_SCOPE.get() or UsageScope()
    root = _drive_root(drive_root or bound.drive_root)
    from ouroboros.delegate_custody_usage import disclosed_cost, disclosed_input_split, session_attempt_id
    attempt_id = session_attempt_id(stable_id)
    from ouroboros.usage_admission import settlement_billing_fields

    # Explicit custody identities never inherit an unrelated caller's context.
    real_task = str(task_id or bound.task_id or "")
    real_root = str(root_task_id or (bound.root_task_id if not task_id else "") or real_task)
    billing = settlement_billing_fields(root, real_task, real_root)
    split = disclosed_input_split(input_token_usage) or {}  # empty: no complete split was reported
    cash = disclosed_cost({"spendUsd": spend_usd, "spendEstimated": spend_estimated}, attempt_execution=attempt_execution, budget=budget)
    cost, spend_estimated = cash["cost_usd"], cash["cost_estimated"]
    attribution = {"review_skill": review_skill, "review_wave_id": review_wave_id, "review_slot_id": review_slot_id}
    row = {
        "kind": "subscription_session",
        "attempt_id": attempt_id,
        "state": "settled",
        "model": str(model or ""),
        "provider": route_id,
        # None is undisclosed (``cost_unsettled``: not known plan work); zero is genuinely free; estimates are non-final.
        "cost_usd": None if cost is None else round(cost, 6),
        "cost_final": cash["cost_final"],
        "reservation_upper_bound_usd": None if cost is None or cash["cost_partial"] else round(cost, 6),
        **({"cost_partial": True, "cost_estimated": spend_estimated} if cash["cost_partial"] else {}),
        "pricing_known": cost is not None,
        **({"cost_unsettled": True} if "cost_unsettled" in cash else {}),
        **({"cost_invalid": True} if spend_usd is not None and provider_cost_value(spend_usd) is None else {}),
        "prompt_tokens": split.get("total_tokens"),
        "completion_tokens": None if completion_tokens is None else max(0, int(completion_tokens)),
        "cached_tokens": split.get("cache_read_tokens"),
        "cache_write_tokens": split.get("cache_write_tokens"),
        "harness_tokens": {name: None if value is None else max(0, int(value))
                           for name, value in (("prompt_tokens", prompt_tokens), ("cached_tokens", cached_tokens))},
        "task_id": real_task,
        "root_task_id": real_root,
        **({"consciousness_cause": bound.consciousness_cause}
           if bound.consciousness_cause and real_root == (bound.root_task_id or bound.task_id) else {}),
        "parent_task_id": str(parent_task_id or bound.parent_task_id or ""),
        **{key: value for key, value in billing.items() if key.startswith("billing_group_")},
        "category": str(category or bound.category or "subagent"),
        "source": str(source or bound.source or "delegated_subagent"),
        **{key: str(attribution[key] or getattr(bound, key, "") or "") for key in REVIEW_ATTRIBUTION_KEYS},
        "subscription_route": route_id,
        "subscription_reset_at": str(reset_at or ""),
        # Empty profile/access means the engine reported none.
        "credential_profile_id": str(credential_profile_id or ""),
        "access_profile": str(access_profile or ""),
        "session_id_sha256": hashlib.sha256(stable_id.encode("utf-8")).hexdigest(),
        "run_id": stable_id,
        **({"effort_resolution": copy.deepcopy(effort_resolution)} if isinstance(effort_resolution, dict) else {}),
        # Present only when the harness reported a complete, valid object.
        **({"input_token_usage": split} if split else {}),
        **({"attempt_execution": copy.deepcopy(attempt_execution)}
           if isinstance(attempt_execution, list) else {}),
        # CPL-5: sessions do not hand the host final wire bytes; disclose the
        # limit (design note §4, provider_side_transform) without a fake seal.
        "model_send_seal": "unobserved",
    }
    return _record_one_shot(root, row)
def _transition(reservation: AttemptReservation, state: str, **fields: Any) -> Dict[str, Any]:
    from ouroboros._usage_wait import once_more, retry_presend
    # The claim/consumer stay fixed; each retry reloads the same row with fresh field flags.
    transition = lambda: _transition_once(reservation, state, **fields)
    retry = state == "settled" or "_interruption" in fields
    return retry_presend(transition) if state == "dispatched" else once_more(transition) if retry else transition()


def _transition_once(reservation: AttemptReservation, state: str, **fields: Any) -> Dict[str, Any]:
    """Atomically check state, dispatch authority and money and apply deltas. A lost CAS returns the current row."""
    from ouroboros._usage_wait import transition_acquisition
    from ouroboros.usage_admission import row_accounting_stash
    from ouroboros.usage_ledger import is_abandoned_settlement, known_model_outcome

    def check_fences():
        _check_dispatch_fences(reservation.scope or current_usage_scope() or UsageScope(), reservation.drive_root)
    if state == "dispatched":
        check_fences()
    acquire = transition_acquisition(state, check_fences)
    with (acquire(reservation.drive_root) if acquire else _locked(reservation.drive_root)) as view:
        current = view.attempt(reservation.attempt_id)
        expected_seq = fields.pop("_expected_seq", None)
        expected_revision = fields.pop("_expected_revision", None)
        abandon_reason = fields.pop("_abandon_reason", "")
        if current is None:
            if abandon_reason:
                return {"state": "unknown"}
            raise UsageAccountingError(f"unknown usage attempt {reservation.attempt_id}")
        if evidence := fields.pop("_interruption", None):  # one transaction with unresolved, including its cancellation index
            if current["state"] != "dispatched":
                return current
            view.record_evidence(reservation.attempt_id, evidence, expected_revision=current["revision"])
            current = view.attempt(reservation.attempt_id)
        abandoned = is_abandoned_settlement(current)
        if ((expected_seq is not None and current.get("seq") != expected_seq)
                or (expected_revision is not None and current.get("revision") != expected_revision)
                or ((from_states := fields.pop("_from_states", None)) is not None and current["state"] not in from_states)
                or state == current["state"] == "released" or (state == "unresolved" and abandoned)):
            return copy.deepcopy(view.keep_model_response(current, fields))  # A lost write leaves only its known reply.
        if abandon_reason:
            if current["state"] == "released" or (current["state"] == "settled" and not abandoned):
                return copy.deepcopy(current)  # A real receipt that won the race remains authoritative.
            if current["state"] == "reserved":
                state, fields = "released", {"reason": abandon_reason}
            elif abandoned and fields.get("settle_reason") == "abandoned":
                return copy.deepcopy(current)
            else:
                fields["reason"] = abandon_reason
        if known_model_outcome(current) and not known_model_outcome(fields):
            fields.pop("model_response", None)  # A later unknown never displaces the reply already known.
        if state == "settled" and current["state"] == "settled" and not abandoned:
            untimed = reservation.provider == "claudexor" and "model_response" in fields and "duration_ms" not in current
            if all(current.get(k) == v or (untimed and k == "duration_ms") for k, v in fields.items()):
                return copy.deepcopy(current)  # Recovery may lack a timer; the first receipt stays intact.
            raise UsageAccountingError(f"conflicting usage settlement: {reservation.attempt_id}")
        if state == "settled" and (abandoned or current["state"] == "unresolved") and fields.get("settle_reason") != "abandoned":
            fields["settle_reason"] = "late_receipt"
        if (state == "settled" and current["state"] == "unresolved" and current.get("reason")
                and not current.get("unresolved_reason")):
            fields["unresolved_reason"] = current["reason"]  # either close, a late bill or abandonment, keeps the cause
        allow_release = bool(fields.pop("_allow_dispatched_release", False))
        if state == "released" and current.get("state") == "dispatched" and not allow_release:
            raise UsageAccountingError("dispatched attempts require a typed pre-dispatch release")
        if state == "dispatched":
            from ouroboros.llm_attempt import _PhysicalSendNotStarted
            scope = UsageScope(drive_root=reservation.drive_root,
                non_task_operation=current.get("non_task_operation") is True, **{key: current.get(key) for key in
                ("task_id", "root_task_id", "parent_task_id", "root_limit_usd", "root_limit_source", "root_limit_revision", "billing_group_id",
                 "billing_group_limit_usd", "billing_group_limit_source", "billing_group_limit_revision")})
            from ouroboros.owner_pause import member_fence
            if fence := member_fence(scope):
                raise _PhysicalSendNotStarted(str(fence.get("reason") or "owner_pause"))
            fields.update({key: getattr(scope, key) for key in ("root_limit_usd", "root_limit_source", "root_limit_revision",
                "billing_group_id", "billing_group_limit_usd", "billing_group_limit_source", "billing_group_limit_revision")})
            _check_dispatch_fences(scope, reservation.drive_root)
            global_limit = _global_limit(AttemptRequest(model=reservation.model, provider=reservation.provider,
                global_limit_usd=(current.get("global_limit_usd") if current.get("global_limit_source")
                                  not in {"", "settings_budget_resolver"} else None)))
            # The reservation's own predicate: known spend reached a limit since this attempt was reserved, so
            # nothing is sent (global: paid admission only; the root and the whole work: usage_admission).
            if view.exceeds_limit(global_limit) and _paid_at_limit(
                    view, current.get("provider"), current.get("reservation_upper_bound_usd"), current.get("model")):
                raise BudgetExceeded("global model budget changed before dispatch", limit_scope="global",
                                     root_task_id=scope.root_task_id)
            from ouroboros.usage_admission import raise_work_refusal

            # Explicit null is a current reservation with no separate request cap. For a legacy row
            # the stored root cap might itself be the request maximum; keep that bound at dispatch.
            raise_work_refusal(view, scope, dispatch=True, request_root_limit=current.get(
                "request_root_limit_usd", scope.root_limit_usd))
        replaced = {"seq", "ts", "revision", "pre_compaction_seq", "settle_reason", "reason"}
        if state == "settled":
            replaced.update(("effort", "effort_resolution", "processing", "speed", "service_tier", "cost_basis",
                             *(("cost_evidence",) if "cost_evidence" in fields else ())))  # A close keeps pre-send facts.
            if "effort" not in fields and isinstance(current.get("effort"), dict):  # Keep candidate facts, not older observations.
                fields["effort"] = {**current["effort"], "reported": None, "report_source": None}
        if fields.pop("_unbound_send_ended", False) and "physical_failure" not in current:
            from ouroboros.local_custody_repair import _unbound
            if _unbound(current):
                fields["local_response_ended"] = True
        row = {key: value for key, value in current.items() if key not in replaced}
        row.update(state=state, **fields)
        if state != "dispatched":
            row.update(reservation.send_facts)
        stash = row_accounting_stash(view, current)  # read now: a claim's zero-wait COMMIT ends its statements
        if state == "dispatched":
            from ouroboros.owner_pause import LaunchBusy, OwnerPauseRefused, launch_admission

            try:
                # Only the durable claim holds both locks; COMMIT cannot wait under Pause exclusion.
                with launch_admission(scope, wait=False):
                    appended = view.write(row, current)
                    view.commit(wait_sec=0)
            except OwnerPauseRefused as exc:
                if isinstance(exc, LaunchBusy) and exc.reason == "contention":
                    raise
                raise _PhysicalSendNotStarted(str(exc) or "owner_pause") from exc
        else:
            appended = view.write(row, current)
        stash()
        return copy.deepcopy(appended)


def mark_dispatched(
    reservation: AttemptReservation, *,
    candidate_manifest_ref: Optional[Dict[str, Any]] = None,
    local_answer_owner_pid: int = 0,
    task_receiver: bool = True,  # False: the sender reads its own answer (``answer_owner_fields``)
) -> Tuple[int, str]:
    invoke_bound_api_review_paid_stamp(fail_closed=True)
    try:
        _claim_physical_dispatch(reservation.attempt_id)
    except PhysicalAttemptLimitExceeded:
        from ouroboros._usage_wait import bounded_cleanup
        try:
            with bounded_cleanup():
                release_attempt(reservation, "physical_attempt_limit", candidate_manifest_ref=candidate_manifest_ref)
        except Exception:
            log.exception("Failed bounded release after physical attempt limit")
        raise
    fields = {"candidate_manifest_ref": candidate_manifest_ref} if candidate_manifest_ref else {}
    if local_answer_owner_pid:
        fields["local_answer_owner_pid"] = local_answer_owner_pid
        if local_answer_owner_pid == os.getpid():  # only the sender itself binds or proves anything
            from ouroboros.model_wait import answer_owner_fields
            fields.update(answer_owner_fields((reservation.scope or UsageScope()).task_id, task_receiver=task_receiver))
    row = _transition(reservation, "dispatched", launch_state="claimed", transport_outcome="unknown", **fields)
    invoke_bound_api_review_paid_stamp(fail_closed=False)
    return row["seq"], row["ts"]


def release_attempt(
    reservation: AttemptReservation, reason: str = "not_dispatched", *, candidate_manifest_ref=None,
    proven_unsent: bool = False, from_reserved: bool = False,
) -> str:
    return _transition(reservation, "released", reason=str(reason or "not_dispatched"), _allow_dispatched_release=proven_unsent,
                       _from_states={"reserved"} if from_reserved else None,
                       **({"candidate_manifest_ref": candidate_manifest_ref} if candidate_manifest_ref else {}))["state"]


def mark_unresolved(reservation: AttemptReservation, reason: str, *, token_source: Any = None,
                    response_provider: str = "", cost_invalid: bool = False, _response_end: dict | None = None) -> None:
    observed = {key: value for key, value in (("response_provider", response_provider), ("cost_invalid", cost_invalid)) if value}
    _transition(reservation, "unresolved", **dict(_response_end or {}, **unresolved_fields(reservation, reason, token_source), **observed))


def terminalize_abandoned_attempt(
    reservation: AttemptReservation,
    *,
    reason: str,
    expected_seq: Optional[int] = None,
    expected_revision: Optional[int] = None,
) -> str:
    """Close abandonment without pricing its bound. Preserve the tariff and any concurrent settlement.
    A late receipt can replace the nonfinal closure."""
    row = _transition(reservation, "settled", _abandon_reason=str(reason or "owner_task_terminal"),
                      _expected_seq=expected_seq, _expected_revision=expected_revision,
                      cost_usd=None, cost_final=False, settle_reason="abandoned")
    return str(row["state"])


def settle_attempt(
    reservation: AttemptReservation,
    usage: Optional[Dict[str, Any]] = None,
    *,
    cost_usd: Optional[float] = None,
    cost_final: bool = False,
    expected_revision: Optional[int] = None,
    estimate_cache_ttl: Optional[str] = None,
    token_source: Any = None,
    job_status: Optional[str] = None,
) -> Dict[str, Any]:  # the row as stored: a receipt that won the race stays the row
    fields = _settlement_fields(reservation, usage, cost_usd, cost_final,
                                estimate_cache_ttl=estimate_cache_ttl, token_source=token_source)
    if job_status is not None:
        fields.update(ProviderJob(token_source, job_status).terminal_fields(reservation))
    row = _transition(reservation, "settled", _expected_revision=expected_revision, **fields)
    if not reservation.provider_reported_cost_only:
        stash_task_cache_split(
            (_CURRENT_SCOPE.get() or UsageScope()).task_id, reservation.model,
            fields.get("cached_tokens"), provider=reservation.provider,
            ttl_seconds=3600.0 if fields["prompt_cache_ttl"] == "1h" else 300.0,
            processing_mode=observed_processing_mode(reservation.provider, fields),
        )
    return row


def apply_provider_price_receipt(drive_root, attempt_id: str, receipt: dict, *, expected_revision=None) -> dict:
    """Apply a provider-validated exact-attempt fact, preserving other observations.

    Provider leaves prove source bytes before calling this writer. Binding is opaque here: only its exact equality
    with the attempt's binding matters. Callers own live task/review custody checks; price evidence grants no right
    to take over an active send or continue its response. Final identity/price repeats are duplicates; a different
    final price conflicts. Stale nonfinal revisions never report an applied effect. No network runs here. The price
    settles money only: the receipt's ``prior`` keeps the send's own recorded outcome (an answer's settlement, or
    none), which ``route_inspection`` reads as that answer's.
    """
    from ouroboros.usage_ledger import provider_price_refinable
    from ouroboros._usage_money import amount

    root = _drive_root(drive_root)
    cost = provider_cost_value(receipt.get("cost_usd")) if isinstance(receipt, dict) else None
    if (cost is None or receipt.get("attempt_id") != attempt_id or not receipt.get("evidence_ref")
            or not isinstance(receipt.get("binding"), dict) or not receipt["binding"]):
        return {"status": "ineligible", "reason": "invalid_price_fact"}
    with _locked(root, migrate=False) as view:
        current = view.attempt(attempt_id)
        binding = (current or {}).get("provider_receipt_binding")
        if binding is None or receipt["binding"] != binding or receipt.get("provider") != current.get("provider"):
            return {"status": "ineligible", "reason": "binding_mismatch"}
        if current.get("cost_final") is True:
            return {"status": "duplicate" if amount(current.get("cost_usd")) == amount(cost) else "conflict", "row": current}
        if not provider_price_refinable(current) or (binding.get("api_surface") == "video_generation"
                and current.get("provider_job_status") not in ProviderJob.TERMINAL):
            return {"status": "ineligible", "reason": "attempt_state"}
        if expected_revision is not None and current["revision"] != expected_revision:
            return {"status": "stale", "row": current}
        row = {key: value for key, value in current.items() if key not in {"seq", "ts", "revision", "pre_compaction_seq"}}
        prior = {key: current.get(key) for key in ("state", "settle_reason")}
        row.update(state="settled", cost_usd=cost, cost_final=True, settle_reason="late_receipt",
                   provider_price_receipt={**copy.deepcopy(receipt), "prior": prior})
        stored = view.write(row, current)
        from ouroboros.usage_admission import row_accounting_stash

        row_accounting_stash(view, current)()
        return {"status": "applied", "row": stored}


def bind_provider_generation(generation_id: str, *, reservation: Optional[AttemptReservation] = None) -> None:
    """Compatibility entrypoint; the provider leaf owns generation grammar."""
    from ouroboros.openrouter_cost import bind_generation

    bind_generation(generation_id, reservation=reservation)


def _task_waiter(scope: Optional[UsageScope]):
    from ouroboros.model_wait import current_model_wait
    waiter = current_model_wait()
    return waiter if scope and scope.task_id and scope.task_id == getattr(waiter, "task_id", None) else None


def wait_cancellation_cause(scope: Optional[UsageScope]) -> str:
    """The Stop already observed by this task's waiter, also used before crossing Vision's IPC."""
    origin = getattr(_task_waiter(scope), "control_origin", None)
    return "app_restart" if isinstance(origin, dict) and origin.get("source") == "owner_restart" else "cancelled"


_WAIT_TIMEOUTS = ("deadline", "execution_deadline", "absolute_ceiling")


def wait_finalization_cause(scope: Optional[UsageScope]) -> str:
    """Only the typed cause selected by this task's waiter can accompany a finalize control."""
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    cause = getattr(_task_waiter(scope), "control_cause", "")
    return cause if cause in _WAIT_TIMEOUTS or cause == REASON_OWNER_REQUESTED_FINALIZATION else ""


def _interrupted_wait(reservation, exc):
    """Only the interrupted send's control, never a later look at the task's Stop or clock."""
    if getattr(exc, "code", "") != "model_operation_interrupted":
        return None
    reason = getattr(exc, "control_reason", None)
    if reason == "owner_restart":  # reviews and Vision children can report the source directly
        return "app_restart"
    if reason == "cancelled":
        return wait_cancellation_cause(reservation.scope)
    if reason == "finalize_requested":
        from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
        cause = getattr(exc, "control_cause", getattr(reason, "control_cause", None))
        reason = wait_finalization_cause(reservation.scope) if cause is None else cause
        if reason == REASON_OWNER_REQUESTED_FINALIZATION:
            return "cancelled"
    return "host_timeout" if reason in _WAIT_TIMEOUTS else None


def _retain_physical_failure(reservation, *, exc=None, response=None, request=None, handoff=None):
    """Failure source is durable before a caller can retry or replace its capture.
    With ``exc`` only once the answer path ended: ``ended_unbound_model_request`` reads that."""
    from ouroboros.credit_admission_evidence import failure_fields
    from ouroboros.openrouter_cost import generation_evidence, http_error_generations, unbound_response_generations

    payload = None
    try:
        payload = refusal_failure_payload(exc) if exc is not None else _plain(response)
        http_ids = () if _usage_settlement.video_job_request(request) else http_error_generations(request, exc, payload)
        if http_ids is None:
            try:
                # Cleanup workers clear ambient captures; bind the received ID, even on failure, to its own reservation.
                for generation_id in unbound_response_generations(exc, payload):
                    bind_provider_generation(generation_id, reservation=reservation)
            except Exception:
                log.exception("Failed to bind provider generation: %s", reservation.attempt_id)
        aid = reservation.attempt_id
        facts = physical_failure_evidence(reservation.drive_root, aid, payload=payload, exc=exc, response=response)
        evidence = failure_fields(exc, aid)
        if facts is not None:
            evidence["physical_failure"] = facts
            if hasattr(exc, "cancel_pending"):
                facts["cancel_pending"] = exc.cancel_pending
            if cause := _interrupted_wait(reservation, exc):
                evidence["interruption_cause"] = cause
                if "cancel_pending" in facts and handoff is not None and reservation.provider == "claudexor":
                    handoff["_interruption"] = evidence
                    return payload
            if openrouter_http_400(request, exc, payload):
                evidence["transport_outcome"] = HTTP_REFUSED
        if evidence:
            with _locked(reservation.drive_root) as view:
                row = view.attempt(aid)
                if facts is not None and http_ids:
                    evidence.update(generation_evidence(row, *http_ids))
                    binding = evidence.get("provider_receipt_binding", row.get("provider_receipt_binding") or {})
                    if binding.get("conflict"):
                        exc.http_generation_conflict = True
                view.record_evidence(aid, evidence, expected_revision=row["revision"])
        if exc is None:
            from ouroboros.route_health import observe_attempt_outcome
            observe_attempt_outcome(reservation, accepted=facts is None, payload=payload, facts=facts, connection_profile=getattr(request, "connection_profile", ""))
    except Exception:
        log.exception("Failed to retain physical failure evidence: %s", reservation.attempt_id)
    return payload


def _settlement_fields(reservation, usage, cost_usd, cost_final, *, estimate_cache_ttl=None, token_source=None) -> Dict[str, Any]:
    return _usage_settlement.settlement_fields(
        reservation, usage, cost_usd, cost_final, estimate_cost_optional=estimate_cost_optional,
        estimate_cache_ttl=estimate_cache_ttl, token_source=token_source)


def record_received_attempt(request: AttemptRequest, usage: Dict[str, Any], *, cost_usd=None, pending=False) -> AttemptReservation:
    """Record an already billed receipt; admission cannot veto past provider spend.

    Already-started work can remain dispatched until its final usage arrives.
    Receipts traverse the ordinary reducer without authorizing another send.
    """
    request, scope = _merge_scope(request)
    root = _drive_root(scope.drive_root)
    policy = request.settlement_policy()
    reservation = AttemptReservation(uuid.uuid4().hex, root, request.model, request.provider, None, scope=scope, **policy)
    fields = _settlement_fields(reservation, usage, cost_usd, False)
    row = {key: value for key, value in asdict(scope).items() if key != "drive_root"}
    row.update(**policy, kind="attempt", attempt_id=reservation.attempt_id, model=request.model, provider=request.provider,
               reservation_upper_bound_usd=None, pricing_known=False, reservation_basis="receipt_already_received",
               candidate_measurement_kind="opaque", cost_evidence=copy.deepcopy(request.cost_evidence or {}),
               physical_context=asdict(request.physical_context) if request.physical_context else None)
    from ouroboros._usage_wait import once_more
    def record():
        with _locked(root) as view:
            if (current := view.attempt(reservation.attempt_id)) is not None:
                return  # a first try that landed unseen
            for state in (("reserved", "dispatched") if pending else ("reserved", "dispatched", "settled")):
                current = view.write({**row, "state": state, **(fields if state == "settled" else {})}, current)
    once_more(record)
    if (collector := _ATTEMPT_COLLECTOR.get()) is not None:
        collector.append(reservation.attempt_id)
    return reservation


def _return_physical_claim(attempt_id: str) -> None:
    """Return exactly this actor's proven-unsent claim; paid stamps are separate."""
    state = _PHYSICAL_LIMIT.get()
    if state is not None:
        with state.lock:
            if attempt_id in state.claimed_ids:
                state.claimed_ids.remove(attempt_id)
                state.used -= 1


def _terminalize_failed_attempt(reservation: AttemptReservation, exc: BaseException,
                                request: Optional[AttemptRequest] = None, *, dispatch_seq: Optional[int] = None) -> str:
    """Route a raised provider send to its honest terminal ledger state. ``dispatch_seq``: the row a live sender
    dispatched, the only one its proof that nothing was sent may close; a late sender's (owner Pause) names none, so
    its proof still corrects an uncertain row."""
    if getattr(exc, "receiver_abandoned", False):  # owner Pause: the sender settles it late; still dispatched
        return "dispatched"
    if isinstance(exc, YieldedToOwnerTurn):  # cut by the host for a turn the owner awaits: known end, request goes again
        reservation.send_facts.pop("network_error", None)  # of the connection the host itself shut
        _transition(reservation, "settled", **_usage_settlement.yielded_settlement(reservation, exc))
        _return_physical_claim(reservation.attempt_id)
        _usage_settlement.log_yielded(reservation, exc, request)
        return "settled"
    if reservation.provider != "claudexor":  # its errors are those of the engine on this computer
        from ouroboros.net_transport import note_network_error
        note_network_error(reservation.send_facts, exc)
    if isinstance(exc, ProcessingNotStarted) and refusal_conflicts(exc):
        exc.processing_refusal_conflict = True
    if _usage_settlement.video_job_request(request):
        from ouroboros.video_order_receipts import settle_raised_create

        return settle_raised_create(reservation, exc, _transition, _settlement_fields, _return_physical_claim)
    unsent = release_pre_dispatch_attempt(reservation, exc, expected_seq=dispatch_seq)
    if unsent:
        if unsent == "released":
            _return_physical_claim(reservation.attempt_id)
            if reservation.provider != "claudexor" or not getattr(exc, "control_reason", ""):  # no second lock on Stop
                _retain_physical_failure(reservation, exc=exc, request=request)
        return unsent
    if reservation.provider == "claudexor" and _no_create(exc):
        _return_physical_claim(reservation.attempt_id)  # the ledger can remain open even though no request left
    handoff = {}
    payload = _retain_physical_failure(reservation, exc=exc, request=request, handoff=handoff)
    tier_conflict = getattr(exc, "processing_refusal_conflict", False)
    from ouroboros.route_health import observe_attempt_outcome
    observe_attempt_outcome(reservation, accepted=False, exc=exc, payload=payload, connection_profile=getattr(request, "connection_profile", ""))
    receipt = getattr(exc, "stream_receipt", None)
    if isinstance(receipt, dict) and receipt.get("attempt_id") not in (None, "", reservation.attempt_id):
        mark_unresolved(reservation, "Received stream evidence names another physical attempt")
        return "unresolved"
    provider = str(reservation.provider or "").strip().lower()
    stream_usage = getattr(exc, "stream_usage", None)
    usage, _, _ = usage_from_failure(payload, stream_usage, opencode_go=reservation.opencode_go, provider=provider,
                                     stream_meta=getattr(exc, "stream_meta", None))  # Counters and invalid facts, not authority to settle a price.
    priced = failure_settlement_price(exc, payload, provider, opencode_go=reservation.opencode_go, facts=usage)
    named = _usage_settlement.failure_upstream(exc, payload, provider)  # this attempt's own serving label, any outcome
    if isinstance(exc, ProcessingNotStarted) and not tier_conflict and not (reservation.opencode_go and priced):
        _transition(reservation, "settled", cost_usd=priced[1] if priced else None,
                    cost_final=priced is not None, settle_reason="processing_not_started", **named,
                    **chat_usage_fields(exc, reservation.attempt_id), **physical_timing_fields(exc, reservation.attempt_id))
        return "settled"
    if priced:
        # A reconciled provider bill settles, a reported zero included, even with work evidence.
        usage, cost, final = priced  # in the row, the reply's own label (``named``) outranks its usage report's
        settle_attempt(reservation, {**usage, **named}, cost_usd=cost, cost_final=final, token_source=exc)
        return "settled"
    if not tier_conflict and (reason := openrouter_free_rejection(reservation, request, exc, payload)):
        _transition(reservation, "settled", cost_usd=0.0, cost_final=True, settle_reason=reason,
                    **physical_timing_fields(exc, reservation.attempt_id))
        return "settled"
    interrupted = getattr(exc, "interrupted_tool_batch", False)
    unpriced = interrupted and interrupted_batch_end(exc, reservation.attempt_id)
    if not tier_conflict and not usage.get("_failure_price_disputed"):
        if not interrupted and isinstance(stream_usage, dict) and stream_usage and not any(
                isinstance(frame, dict) and frame.get("object") == "response" for frame in getattr(exc, "stream_prior_usage", None) or ()):
            _, _, billed = usage_from_response({"usage": stream_usage}, provider=provider, opencode_go=reservation.opencode_go)
            # An accepted AI/ML assembly may keep its counters after a failed close, but never a rejected price.
            unpriced = not billed or provider == "aimlapi" and isinstance(getattr(exc, "_assembled_chat_usage", None), dict)
        if unpriced:  # Estimates use the frame's own facts and its bound send's TTL; an empty TTL means unbound.
            settle_attempt(reservation, {**named, **usage}, cost_usd=None, cost_final=False, token_source=exc,
                           estimate_cache_ttl=_usage_settlement.frame_estimate_ttl(reservation, request, exc))
            return "settled"
    mark_unresolved(reservation, _usage_settlement.failure_description(exc), token_source=exc, **named,
                    cost_invalid=bool(usage.get("cost_invalid")) and (provider == "aimlapi" or interrupted or provider == "zai" and isinstance(receipt, dict)),
                    _response_end={"local_response_ended": True} if unpriced else handoff)
    return "unresolved"


def _record_attempt_capture(
    reservation: AttemptReservation, request: AttemptRequest, state: str, *,
    candidate_manifest_ref: Optional[Dict[str, Any]] = None, exc: Optional[BaseException] = None, response_payload: Any = None,
    settled_price: Optional[Dict[str, Any]] = None,
    density_scope: Optional[str] = None,
) -> PhysicalAttemptCapture:
    status, code, error_type, error = _provider_exception_facts(exc) if exc is not None else (None, "", "", "")
    private = private_batch_diagnostic(exc)
    refused_key = ""
    if request.provider_receipt_binding and state in ("settled", "unresolved") and not private:
        from ouroboros.route_health import refused_key_stamp
        refused_key = refused_key_stamp(request, reservation.attempt_id, status, exc, response_payload)
    capture = PhysicalAttemptCapture(
        attempt_id=reservation.attempt_id,
        model=reservation.model,
        provider=reservation.provider,
        api_surface=(request.provider_receipt_binding or {}).get("api_surface") or "",
        state=state,  # type: ignore[arg-type]
        candidate_measurement_kind=request.candidate_measurement_kind,
        max_completion_tokens=max(0, int(request.max_completion_tokens or 0)),
        candidate_raw_sha256=request.candidate_raw_sha256,
        candidate_image_digests=request.candidate_image_digests,
        candidate_raw_size_bytes=request.candidate_raw_size_bytes,
        candidate_context_sha256=request.candidate_context_sha256,
        candidate_context_size_bytes=request.candidate_context_size_bytes,
        candidate_manifest_ref=dict(candidate_manifest_ref) if candidate_manifest_ref else None,
        physical_context=request.physical_context,
        connection_revision=reservation.connection_revision,
        connection_profile=request.connection_profile if request.connection else None,
        refused_key=refused_key,
        provider_status_code=status,
        provider_code="" if private else code,
        provider_error_type="" if private else error_type,
        provider_error=private or error,
        route_is_loopback=bool(request.route_is_loopback),
        settled_price=settled_price,
        provider_reported_cost_only=request.provider_reported_cost_only,
        processing_preference=request.processing_preference,
        submitted_processing_mode=request.submitted_processing_mode,
        processing_basis=copy.deepcopy(request.processing_basis),
        effort=copy.deepcopy(request.effort),
        prompt_tokens_bounded_estimate=0 if request.prompt_tokens_exact is not None else max(0, int(request.prompt_tokens_bounded_estimate or 0)),
        density_scope=density_scope,
        prompt_tokens_exact=request.prompt_tokens_exact,
        context_window_tokens_exact=request.context_window_tokens_exact,
    )
    _LAST_PHYSICAL_ATTEMPT.set(capture)
    _PHYSICAL_DRIVE_ROOT.set((reservation.attempt_id, reservation.drive_root))
    if exc is not None:
        with contextlib.suppress(Exception):
            setattr(exc, "physical_attempt_capture", capture)
    if state == "released":
        _observe_dispatched(capture)
    report_attempt_end(capture, exc, response_payload)
    return capture


def _pre_dispatch_failure(
    reservation: AttemptReservation, request: AttemptRequest, exc: BaseException, *,
    candidate_manifest_ref: Optional[Dict[str, Any]] = None,
) -> BaseException:
    from ouroboros._usage_wait import bounded_cleanup
    from ouroboros.model_wait import ModelWaitInterrupted

    manifest_ref = getattr(exc, "candidate_manifest_ref", None) or candidate_manifest_ref
    capture_state = "reserved"
    # Only before send(): the local claim returns even when the ledger cannot record release (the bound stays held).
    _return_physical_claim(reservation.attempt_id)
    try:
        with bounded_cleanup():
            capture_state = release_attempt(reservation, f"before_dispatch_failed:{type(exc).__name__}",
                candidate_manifest_ref=manifest_ref, proven_unsent=True, from_reserved=reservation.provider == "claudexor")
    except Exception:
        log.exception("Failed to release pre-dispatch attempt: %s", reservation.attempt_id)
    failure = exc if isinstance(exc, (PhysicalAttemptPreparationFailed, PhysicalAttemptLimitExceeded, BudgetExceeded,
                                      BillingAuthorityUnavailable, ControlAuthorityUnavailable, ModelWaitInterrupted)) else PhysicalAttemptPreparationFailed(
        f"physical candidate preparation failed: {type(exc).__name__}: {exc}", attempt_id=reservation.attempt_id)
    _record_attempt_capture(reservation, request, capture_state, candidate_manifest_ref=manifest_ref, exc=failure)
    return failure


def execute_physical_attempt(
    request: AttemptRequest,
    send: Callable[[], Any],
    *, task_receiver: bool = True,
    extractor: Callable[[Any], Tuple[Dict[str, Any], Optional[float], bool]] = usage_from_response,
    before_dispatch: Optional[Callable[[AttemptReservation], Optional[Dict[str, Any]]]] = None,
    late_owner: Optional[Callable[[Any, Optional[BaseException]], None]] = None,
) -> Any:
    """Execute one provider send; a tool that reads its own response sets ``task_receiver=False``."""
    _LAST_PHYSICAL_ATTEMPT.set(None)
    reservation = reserve_attempt(request)
    manifest_ref = None
    try:
        manifest_ref = before_dispatch(reservation) if before_dispatch is not None else None
        if manifest_ref is not None and not isinstance(manifest_ref, dict):
            raise TypeError("before_dispatch must return a manifest ref object or None")
        prepared_capture = _record_attempt_capture(reservation, request, "reserved", candidate_manifest_ref=manifest_ref)
        if (claim := single_send_claim()) is not None:
            claim(reservation)
        dispatch_stamp = mark_dispatched(reservation, candidate_manifest_ref=manifest_ref,
                                         local_answer_owner_pid=os.getpid(), task_receiver=task_receiver)
        request = with_dispatch_stamp(request, dispatch_stamp)
        dispatch_capture = replace(prepared_capture, state="dispatched", physical_context=request.physical_context)
        _LAST_PHYSICAL_ATTEMPT.set(dispatch_capture)
    except BaseException as exc:
        failure = _pre_dispatch_failure(
            reservation, request, exc, candidate_manifest_ref=manifest_ref)
        if failure is exc:
            raise
        raise failure from exc
    _observe_dispatched(dispatch_capture)  # outside the pre-dispatch guard; it never raises
    try:
        from ouroboros._usage_wait import late_settler, model_send
        from ouroboros.net_transport import send_facts_scope
        with send_facts_scope(reservation.send_facts):
            response = model_send(reservation, send, settle_late=late_settler(
                reservation, request, extractor, manifest_ref, dispatch_capture, late_owner))
    except BaseException as exc:
        terminal_state = "dispatched"
        try:
            terminal_state = _terminalize_failed_attempt(reservation, exc, request, dispatch_seq=dispatch_stamp[0])
        except Exception:
            log.exception("Failed to mark provider attempt unresolved: %s", reservation.attempt_id)
        _record_attempt_capture(reservation, request, terminal_state, candidate_manifest_ref=manifest_ref, exc=exc)
        raise
    return _account_response(reservation, request, response, extractor, manifest_ref)


def _account_response(reservation, request, response, extractor, manifest_ref):
    """Complete received-response accounting once, preserving its open bound on failure."""
    job = response if isinstance(response, ProviderJob) else None
    response = job.payload if job else response
    payload = response if job else _retain_physical_failure(reservation, response=response, request=request)
    terminal_state, settled, density_scope, job_end = "settled", None, None, {}
    try:
        if job and (job_end := job.local_response_fields()).get("reason"):
            terminal_state = _transition(reservation, "unresolved", **job_end)["state"]
        else:
            usage, cost, final = _usage_settlement.received_usage(reservation, request, response, payload, extractor)
            if usage.pop("_failure_price_disputed", False) and cost is None:
                mark_unresolved(reservation, "Received failure does not establish a complete bill", token_source=response,
                                response_provider=usage.get("response_provider", "") if request.provider == "aimlapi" else "",
                                cost_invalid=request.provider == "aimlapi" and bool(usage.get("cost_invalid")), _response_end=job_end)
                terminal_state = "unresolved"
            else:
                settled = settle_attempt(reservation, usage, cost_usd=cost, cost_final=final, token_source=response,
                                         **({"job_status": job.status} if job else {}))
                from ouroboros.capability_evidence import observe_token_density
                density_scope = observe_token_density(request, usage, payload, drive_root_resolver=_drive_root)
    except Exception as exc:
        # Keep the bound open without losing any already validated local job-receipt evidence.
        log.exception("Failed to account paid provider response: %s", reservation.attempt_id)
        terminal_state = "dispatched"
        try:
            mark_unresolved(reservation, f"post_response_accounting_failed:{type(exc).__name__}", token_source=response,
                            _response_end=job_end)
            terminal_state = "unresolved"
        except Exception:
            log.exception("Failed to mark post-response accounting failure unresolved")
    _record_attempt_capture(
        reservation, request, terminal_state, candidate_manifest_ref=manifest_ref, response_payload=payload,
        density_scope=density_scope,
        settled_price=_usage_settlement.pinned_reply_price(settled))  # the reply shows the row, read no more
    return response


# Read-side admission projections over this ledger (the review wave's fit and the
# whole-work group axis) live in their own leaf; the historical binding stays here.
from ouroboros.usage_admission import review_wave_admission  # noqa: E402,F401 -- historical import surface
