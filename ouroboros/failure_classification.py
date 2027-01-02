"""Unified service failure facts, vendor Retry-After parsing, and fallback pacing helpers.

Single SSOT shared by Main (`loop_llm_call`, `loop_model_call`, `loop_transport`),
Safety (`safety`), and route observation (`primary_route_observation`). Reads
Claudexor's adapter-owned `problem.context.failure` when present and extracts
vendor `Retry-After` / `retry-after-ms` across all providers (Claudexor, OpenRouter,
OpenAI, Anthropic, QwenCloud, local HTTP 503). Carries round waits across Pause and tracks route holds.
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime as _dt
import functools
import itertools
from email.utils import parsedate_to_datetime
import math
import random
import re
import time
from typing import Any, Callable, Mapping, Optional, Tuple

from ouroboros.config import runtime_setting
from ouroboros.unsent_fallback_wait import CAUSE

# Physical upper bound for parsed vendor Retry-After values (1 year).
_MAX_RETRY_AFTER_SEC = 365.0 * 86_400.0
_MAX_RETRY_AFTER_MS = int(_MAX_RETRY_AFTER_SEC * 1000)
_NONNEG_NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")
_SIGNED_NUM_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
_ALPHA_RE = re.compile(r"[A-Za-z]")

# Closed Claudexor `ModelFailureCause` vocabulary (packages/schema/src/problem.ts).
CLAUDEXOR_FAILURE_CAUSES = frozenset({
    "overload",
    "server_error",
    "rate_limit",
    "quota",
    "auth",
    "billing",
    "capability",
    "content_refusal",
    "context_overflow",
    "bad_request",
    "transport_not_delivered",
    "transport_unknown",
    "unknown",
})

# Canonical overload wire codes normalized to `server_is_overloaded` at display boundaries.
OVERLOAD_WIRE_CODES = frozenset({
    "server_is_overloaded",
    "server_overloaded",
    "overloaded_error",
    "service_unavailable_error",
    "overload",
})


def _header_value(headers: Any, name: str) -> Optional[str]:
    if headers is None:
        return None
    want = name.lower()
    if isinstance(headers, Mapping):
        for k, v in headers.items():
            if str(k).lower() == want and v is not None:
                text = str(v).strip()
                if text:
                    return text
        return None
    getter = getattr(headers, "get", None)
    if callable(getter):
        raw = getter(name) or getter(want)
        if raw is not None:
            text = str(raw).strip()
            if text:
                return text
    return None


def parse_retry_after_header(headers: Any, *, now_ts: Optional[float] = None) -> Optional[float]:
    """Parse finite nonnegative seconds from `retry-after-ms` or `retry-after` headers.

    Rejects signed negative values (`-1`, `-60`) before HTTP-date parsing so no
    parser treats a negative number as a historical calendar date.
    """
    ms_raw = _header_value(headers, "retry-after-ms")
    if ms_raw and _NONNEG_NUM_RE.match(ms_raw):
        try:
            val = float(ms_raw) / 1000.0
        except OverflowError:
            return _MAX_RETRY_AFTER_SEC
        if math.isfinite(val) and val >= 0.0:
            return min(val, _MAX_RETRY_AFTER_SEC)

    raw = _header_value(headers, "retry-after")
    if not raw:
        return None
    if _NONNEG_NUM_RE.match(raw):
        try:
            val = float(raw)
        except OverflowError:
            return _MAX_RETRY_AFTER_SEC
        if math.isfinite(val) and val >= 0.0:
            return min(val, _MAX_RETRY_AFTER_SEC)
        return None
    if _SIGNED_NUM_RE.match(raw) or not _ALPHA_RE.search(raw):
        return None
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_dt.timezone.utc)
        now = time.time() if now_ts is None else float(now_ts)
        return min(max(0.0, dt.timestamp() - now), _MAX_RETRY_AFTER_SEC)
    except Exception:
        return None


def _ms_to_sec(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, int):
        if value < 0:
            return None
        if value >= _MAX_RETRY_AFTER_MS:
            return _MAX_RETRY_AFTER_SEC
        return float(value) / 1000.0
    if not math.isfinite(value) or value < 0.0:
        return None
    return min(float(value) / 1000.0, _MAX_RETRY_AFTER_SEC)


def _is_claudexor_error(exc: Any) -> bool:
    from ouroboros.llm_claudexor import ClaudexorModelError
    return isinstance(exc, ClaudexorModelError)


def _valid_failure_dict(raw: Any) -> dict:
    if not isinstance(raw, dict):
        return {}
    cause = raw.get("cause")
    return raw if isinstance(cause, str) and cause in CLAUDEXOR_FAILURE_CAUSES else {}


def claudexor_failure_fact(exc: Any) -> dict:
    """Return the validated `problem.context.failure` dict from a settled/known Claudexor error, else `{}`."""
    if not _is_claudexor_error(exc) or getattr(exc, "code", "") == "model_outcome_unknown":
        return {}
    direct = _valid_failure_dict(getattr(exc, "failure", None))
    if direct:
        return direct
    problem = getattr(exc, "problem", None)
    context = problem.get("context") if isinstance(problem, dict) else None
    return _valid_failure_dict(context.get("failure") if isinstance(context, dict) else None)


def claudexor_other_clean_accounts(exc: Any) -> Optional[bool]:
    """Return `otherCleanAccountsAvailable` boolean when asserted by a known Claudexor error, else None."""
    if not _is_claudexor_error(exc) or getattr(exc, "code", "") == "model_outcome_unknown":
        return None
    val = getattr(exc, "other_clean_accounts_available", None)
    if isinstance(val, bool):
        return val
    fact = claudexor_failure_fact(exc)
    raw = fact.get("otherCleanAccountsAvailable")
    return raw if isinstance(raw, bool) else None


def extract_retry_after_sec(exc: Any, *, now_ts: Optional[float] = None) -> Optional[float]:
    """Extract vendor `Retry-After` delay (seconds) across ALL providers:
    1. Known Claudexor `error.retry_after_sec` / `problem.context.failure.retryAfterMs` / `context.retryAfterMs`
    2. Direct exception `retry_after_sec` attribute (e.g. OllamaRouteUnsettledError)
    3. HTTP response headers (`response.headers` or `headers`) on OpenRouter/OpenAI/Anthropic/local errors.
    """
    if getattr(exc, "code", "") == "model_outcome_unknown":
        return None
    direct = getattr(exc, "retry_after_sec", None)
    if isinstance(direct, (int, float)) and not isinstance(direct, bool) and math.isfinite(direct) and direct >= 0.0:
        return min(float(direct), _MAX_RETRY_AFTER_SEC)

    if _is_claudexor_error(exc):
        fact = claudexor_failure_fact(exc)
        if (sec := _ms_to_sec(fact.get("retryAfterMs"))) is not None:
            return sec
        problem = getattr(exc, "problem", None)
        context = problem.get("context") if isinstance(problem, dict) else None
        if isinstance(context, dict) and (sec := _ms_to_sec(context.get("retryAfterMs"))) is not None:
            return sec

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else getattr(exc, "headers", None)
    if headers is not None:
        return parse_retry_after_header(headers, now_ts=now_ts)
    return None


def classify_claudexor_failure_fact(
    exc: Any,
    status_code: Optional[int],
) -> Optional[Tuple[str, bool, Optional[int], str, Optional[float], str]]:
    """Map Claudexor's typed `problem.context.failure` to `(kind, retry_same, status, provider_code, retry_after_sec, reset_at)`.
    Returns None when absent or `unknown`; `context_overflow` is enriched with `basis="typed"` and `said` in `loop_llm_call`."""
    fact = claudexor_failure_fact(exc)
    cause = str(fact.get("cause") or "")
    if not cause or cause == "unknown":
        return None
    wcode = str(getattr(exc, "code", "") or "")
    vtype = str(getattr(exc, "type", "") or "").lower()
    pcode = vtype or cause
    retry_after = extract_retry_after_sec(exc)
    reset_at = str(getattr(exc, "reset_at", "") or "")

    if cause == "content_refusal":
        from ouroboros.llm_claudexor import CODEX_CONTENT_POLICY_DENIED, codex_content_policy_denial
        if codex_content_policy_denial(exc):
            return (CODEX_CONTENT_POLICY_DENIED, False, status_code, wcode or "provider_content_refused", None, "")
        if fact.get("scope") in (None, "request") and not getattr(exc, "retryable", False):
            return ("content_filter", False, status_code, wcode or pcode, None, "")
        return None
    if cause in ("overload", "server_error", "rate_limit"):
        return ("provider_transient", True, status_code, pcode, retry_after, "")
    if cause == "quota":
        return ("subscription_window_exhausted", False, status_code, pcode, retry_after, reset_at)
    if cause == "auth":
        return ("auth_error", False, status_code, wcode or pcode, retry_after, reset_at)
    if cause == "billing":
        return ("quota_exhausted", False, status_code, pcode, None, "")
    if cause == "capability":
        return ("bad_request", False, status_code, wcode or pcode, None, "")
    if cause == "context_overflow":
        return ("context_overflow", False, status_code, vtype or "context_length_exceeded", None, "")
    if cause == "bad_request":
        return ("bad_request", False, status_code, wcode or pcode, None, "")
    if cause == "transport_not_delivered":
        return ("transport_unavailable", True, status_code, "transport_not_delivered", retry_after, "")
    if cause == "transport_unknown":
        return ("provider_outcome_unknown", False, status_code, "transport_unknown", None, "")
    return None


def jittered_backoff_sec(base_sec: float, *, cap_sec: Optional[float] = None) -> float:
    """Apply bounded +-25% jitter to blind exponential floor backoff, clamped to `cap_sec`."""
    if base_sec <= 0.0:
        return 0.0
    val = float(base_sec) * random.uniform(0.75, 1.25)
    if cap_sec is not None and cap_sec > 0.0:
        val = min(val, float(cap_sec))
    return round(val, 3)


def reopen_iso_from_retry_after(retry_after_sec: Optional[float], *, now_ts: Optional[float] = None) -> str:
    """UTC ISO-8601 reopen instant derived from a positive vendor retry-after delay, else ''."""
    if not isinstance(retry_after_sec, (int, float)) or isinstance(retry_after_sec, bool):
        return ""
    if not math.isfinite(retry_after_sec) or retry_after_sec <= 0.0:
        return ""
    now = time.time() if now_ts is None else float(now_ts)
    return _dt.datetime.fromtimestamp(now + float(retry_after_sec), _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def attempts_per_model() -> int:
    """Total attempt ceiling for a SINGLE fallback candidate (1..2). Preserves
    `OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL` after retiring `fallback_cooldown.py`."""
    try:
        return max(1, min(2, int(runtime_setting("OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL", "") or 1)))
    except (TypeError, ValueError):
        return 1


def fallback_attempt_announcer(emit_progress: Callable[..., None], text: str, *, task_id: str, round_idx: int, model: str, untold: str = ""):
    """One-shot warning-tone progress announcer fired once pre-send context-fit admits a fallback route."""
    incident = {
        "task_incident": "model_lane_attempt",
        "toast_once": f"{task_id}:model_lane_attempt:{round_idx}:{model}",
        "toast_tone": "warning",
    }

    def announce() -> None:
        if not announce.told:
            announce.told, announce.untold = True, ""
            emit_progress(text, incident=incident)

    announce.told, announce.untold = False, untold  # the specific reason in ``text``: until shown here, the walk's next row tells it
    return announce


def claudexor_error_fields(problem: dict, *, unknown: bool) -> Tuple[dict, str, Optional[float], Optional[bool]]:
    """Extract `(failure, failure_cause, retry_after_sec, other_clean_accounts_available)` from a problem."""
    if unknown or not isinstance(problem, dict):
        return {}, "", None, None
    context = problem.get("context") or {}
    raw_failure = _valid_failure_dict(context.get("failure") if isinstance(context, dict) else None)
    cause = str(raw_failure.get("cause") or "")
    retry_sec = _ms_to_sec(raw_failure.get("retryAfterMs", context.get("retryAfterMs") if isinstance(context, dict) else None))
    other = raw_failure.get("otherCleanAccountsAvailable")
    return dict(raw_failure), cause, retry_sec, other if isinstance(other, bool) else None


def claudexor_no_model_work(result: dict) -> bool:
    """A typed no-start receipt may omit usage and costs, but cannot contradict them or an answer."""
    from ouroboros._usage_response import provider_cost_value

    usage, cost = result.get("usage"), result.get("cost")
    return (result.get("message") is None and not result.get("modelMismatch")
            and (usage is None or (isinstance(usage, dict) and all(
                count is None or (type(count) is int and count == 0) for count in usage.values())))
            and (cost is None or (isinstance(cost, dict) and all(
                cost.get(key) is None or provider_cost_value(cost[key]) == 0
                for key in ("cashUsd", "estimatedUsd", "valuationUsd")))))


def format_wait_duration(seconds: float) -> str:
    sec = max(1, int(round(seconds)))
    return f"{sec / 60.0:.1f} min" if sec >= 120 else f"{sec}s"


_AVOID_PROFILES: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("claudexor_avoid_profiles", default=None)


@contextlib.contextmanager
def avoid_profiles_scope(round_id: str = ""):
    """Re-entrant round-scoped multi-key avoidance map keyed by `round_id`."""
    cur = _AVOID_PROFILES.get()
    if isinstance(cur, dict) and (not round_id or cur.get("__round_id__") == round_id):
        yield
        return
    token = _AVOID_PROFILES.set({"__round_id__": round_id} if round_id else {})
    try:
        yield
    finally:
        _AVOID_PROFILES.reset(token)


def avoid_profiles_scoped(fn):
    """Decorator entering a round-keyed avoidance scope for the decorated loop."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with avoid_profiles_scope():
            return fn(*args, **kwargs)
    return wrapped


def stamp_transport_wait_redial_flags(accumulated_usage: dict, transport_wait: Any, primary_refusal_kinds: Any) -> Any:
    """Keep the wait stamps; return the live lost-answer grant separately, never in checkpointed usage."""
    accumulated_usage["_transport_wait_redial"] = transport_wait is not None
    accumulated_usage["_transport_wait_refusal_redial"] = bool(
        transport_wait is not None and getattr(transport_wait, "wait_cause", "") in primary_refusal_kinds)
    accumulated_usage["_transport_wait_vendor_paced"] = bool(
        transport_wait is not None and getattr(transport_wait, "vendor_paced", False))
    if (getattr(transport_wait, "continuation_granted", False) is True
            and transport_wait.wait_cause == "provider_outcome_unknown"):
        return transport_wait
    return None


def _continuation_binding(model, local, pin):
    from ouroboros.provider_models import parse_model_route

    route = parse_model_route(model, use_local=False)
    return (route, pin) if local is False and route.kind == "claudexor" and route.valid else None


def continuation_send_options(call, role, account, *, ordinary):
    """Consume the grant at the first ordinary dispatch, before any fallback or replacement view can use it. The binding
    its probe observed is checked once, and that account goes to the send by value (empty Auto included): in the retry
    object where one follows, whose repeats read the call's own choice again, else in the options themselves. An API send
    reads its saved connection again after its preparation, so that check goes with the send, a letter's copy included
    (``unobserved_connection``). While a Retry-After of the round runs, every other send of the acting route, the plain
    request that replaces a letter too, settles its account as it starts (``acting_account``)."""
    from ouroboros.transport_custody import round_call_tail

    episode, call.transport_continuation = getattr(call, "transport_continuation", None), None
    options = {"model_account_override": account}
    if getattr(call, "defer_resource_wait", None) is not None:  # a walk's route or a kept refusal's retry, never the grant's
        options["model_account_override"] = account = replacement_account(call, role, account)
    elif (not getattr(call.tools._ctx, "_late_report_ref", "")  # a returned report has the one route it was asked on
            and any(map(retry_after_remaining, round_call_tail(call.accumulated_usage, call.round_idx)))):
        options["acting_account"] = functools.partial(acting_account, call)
    if episode is None:
        return options
    call.observed_send = (episode, role)
    if not ordinary:
        return options
    from ouroboros.compatible_profiles import carried_ignored_slot, live_slot_unusable, pin_is_excluded, standing_carried_pin
    from ouroboros.llm_route_options import followed_route_moved, settings_pin
    from ouroboros.model_slots import kept_route_binding; from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait; from ouroboros.route_choice import ROUTE_MOVED_WAKE, live_route_scope

    ctx, waiter = call.tools._ctx, current_model_wait()
    primary, overrides = getattr(ctx, "primary_route", None), (waiter.overrides if waiter is not None else None)
    with live_route_scope():  # one reading of Settings for the check and for the account it sends
        was_none = account is None
        if was_none and role not in (overrides or {}) and (carried := standing_carried_pin(ctx, role, (call.active_model, bool(call.active_use_local)))) is not None:
            account = carried
        binding = kept_route_binding(call.active_model, call.active_use_local, role, overrides={role: {"model_account_override": account}} if account is not None else None)
        if role not in (overrides or {}) and binding and (live_slot_unusable(ctx, role, binding, reconcile=False) if account is None else (getattr(account, "settings_binding", None) is not None and pin_is_excluded(role, binding[:2], account, carried_ignored_slot(ctx, role, reconcile=not was_none)))):
            episode.continuation_granted = False; raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        ignored = getattr(account, "ignored_slot", ()) or carried_ignored_slot(ctx, reconcile=False)
        if episode.probe_binding and (not binding or not same_retry_binding(episode.probe_binding, live_retry_binding(binding)) or followed_route_moved(ctx, getattr(call, "llm", None), ignored_slot=ignored, reconcile=False)):
            episode.continuation_granted = False
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)  # re-observe within the original episode
        if not binding or (key := _continuation_binding(*binding)) is None: return options
        recovery = None if getattr(ctx, "_late_report_ref", "") else getattr(call, "walk_recovery", None) or RecoveryRoutes(call.accumulated_usage, call.round_idx)
        if recovery is not None and recovery.holds(binding)[0]:
            episode.continuation_granted = False
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        bound_pin = account if account is not None else settings_pin(binding[2], (call.active_model, bool(call.active_use_local), binding[2]), acting_pin=True)
        if account is None: call.checked_account = bound_pin
        home_ovr = ({**(overrides or {}), role: {"model_account_override": h}} if primary and primary["role"] == role and role not in (overrides or {}) and (h := standing_carried_pin(ctx, role, (primary["model"], bool(primary["use_local"])), reconcile=False)) is not None else overrides)
        home = kept_route_binding(primary["model"], primary["use_local"], role, overrides=home_ovr) if primary and primary["role"] == role else ()
        if home and key == _continuation_binding(*home):
            options["continuation_retry"] = PrimaryContinuationRetry(
                episode, ctx, role, (*binding[:2], bound_pin), recovery=recovery)
        else:
            options["model_account_override"] = bound_pin  # None would ask the transport to resolve Settings again
    return options


def unobserved_connection(call: Any, request: Any) -> Optional[Exception]:
    """At the last check before the bytes leave: the control that gives the round back for a new probe when this granted
    API send would reach a connection saved after its own. A wait card's other route was never probed and goes at once.

    The request names the revision its target was read from. A built-in provider's can be keyed there otherwise than in
    the probe, so an unchanged live revision also proves there was no such save: a revision never repeats."""
    episode, role = getattr(call, "observed_send", None) or (None, "")
    probed = getattr(episode, "probe_binding", None) or ()
    if (not probed or not probed[3] or probed[3] == getattr(request, "connection_revision", "")
            or probed[0] != retry_route(call.active_model, call.active_use_local)):
        return None
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.route_choice import ROUTE_MOVED_WAKE

    if live_retry_binding(probed[:3]) == probed:
        return None
    episode.continuation_granted = False
    return ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)


def unheld_account(slot: Any, role: str, route: tuple, account: Optional[str], recovery: Any, *,
                   carry_pin: Any = None, choice: dict | None = None) -> Optional[str]:
    """The given account ("" is Auto) or the route's live pin. Under Retry-After hand the route and chooser to
    the round (slot None: already acting) to wait where words, Stop and Pause reach it (``interrupted_retry_after``)."""
    from ouroboros.compatible_profiles import carry_held_exclusion
    from ouroboros.lead_fact import hand_over_held
    from ouroboros.model_slots import kept_route_binding
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.route_choice import ROUTE_MOVED_WAKE

    binding = kept_route_binding(*route, role, overrides={role: {"model_account_override": account}})
    if recovery.holds(binding)[0]:
        if slot is not None:
            hand_over_held(slot, role, binding, choice)
            carry_held_exclusion(slot, role, binding, account, carry_pin)
        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
    return binding[2] if binding and account is None else account


PIN_MISMATCH_REASONS = frozenset({"account_pinned_on_another_source", "account_pinned_on_another_engine"})

def is_pin_mismatch(error: Any) -> bool:
    """Whether ``error`` is a pre-dispatch subscription pin mismatch (never a transport or connection outage)."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    return isinstance(error, ConnectionUnavailable) and getattr(error, "reason", "") in PIN_MISMATCH_REASONS

def raise_following_moved(error: Any, tool_ctx: Any, role: str, *, round_wake: bool = True) -> None:
    """Turn a pre-dispatch pin/connection refusal into ``ROUTE_MOVED_WAKE`` when the turn's followed slot moved."""
    from ouroboros.llm_attempt import ConnectionUnavailable; from ouroboros.llm_route_options import followed_route_moved; from ouroboros.model_wait import ModelWaitInterrupted; from ouroboros.route_choice import ROUTE_MOVED_WAKE
    if isinstance(error, ConnectionUnavailable) and round_wake and (getattr(error, "_following_moved", False) or followed_route_moved(tool_ctx)):
        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role, cause=error) from error

def acting_account(call: Any, model: str, use_local: bool, role: str, account: Optional[str]) -> Optional[str]:
    """``unheld_account`` of the acting route's own send, asked as each attempt starts."""
    from ouroboros.compatible_profiles import _record_recovery_scope, carry_excluded_pin, live_slot_unusable, settings_pin, standing_carried_pin
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait; from ouroboros.route_choice import ROUTE_MOVED_WAKE, live_route_scope
    recovery, overrides = RecoveryRoutes(call.accumulated_usage, call.round_idx), getattr(current_model_wait(), "overrides", None) or {}
    _record_recovery_scope(getattr(getattr(call, "tools", None), "_ctx", None), call.accumulated_usage, call.round_idx)
    with live_route_scope():
        if account is None and role not in overrides and (carried := standing_carried_pin(call.tools._ctx, role, (model, bool(use_local)))) is not None: account = carried
        try: pin = unheld_account(None, role, (model, use_local), account, recovery)
        except ModelWaitInterrupted: carry_excluded_pin(call.tools._ctx, role, (model, use_local), account); raise
        if account is None and pin is not None and role not in overrides and live_slot_unusable(call.tools._ctx, role, (model, bool(use_local), pin), reconcile=False): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
    if pin is None or _continuation_binding(model, bool(use_local), pin) is None:
        if pin is None and account is None and _continuation_binding(model, bool(use_local), "") is not None and recovery.has_route_hold((model, bool(use_local))): return settings_pin("", (model, bool(use_local), ""), unresolved_hold=True)
        return account
    if account is None: call.checked_account = pin = settings_pin(pin, (model, bool(use_local), pin), acting_pin=True)
    return pin

def unheld_letter(call: Any, role: str, letter: Any) -> Any:
    """The addressed letter this round may carry; held pins stay staged while their Retry-After runs."""
    from ouroboros.model_slots import kept_route_binding
    pin = letter.route.get("credential_profile_id") if getattr(letter, "live_entry", None) is not None else ""
    held = pin and RecoveryRoutes(call.accumulated_usage, call.round_idx).holds(kept_route_binding(
        call.active_model, call.active_use_local, role, overrides={role: {"model_account_override": pin}}))[0]
    return None if held else letter


def replacement_account(call: Any, role: str, account: Optional[str], route: tuple = (), *, choice: dict | None = None) -> Optional[str]:
    """Check the walk's pin or a wait's new ``route``. Re-read Settings pins after a wait, keep card and
    frozen actor pins by value. An API send names no account."""
    from ouroboros.compatible_profiles import _exclusion_role, _ignored_switch_stands, _reconcile_staged_unsettled, _record_recovery_scope, _slots_differ, adopted_fallback_pin, carried_ignored_slot, carry_excluded_pin, is_adopted_fallback, live_slot_unusable, merge_exclusions, pin_is_excluded
    from ouroboros.lead_fact import fallback_trial_choice
    from ouroboros.llm_route_options import check_fallback_slot, followed_route_moved, settings_pin, slot_foreign_account, verified_retry_pin_stands
    from ouroboros.model_slots import task_model_binding; from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, live_route_scope
    slot, checked, waiter = call.tools._ctx, getattr(call, "checked_account", None), current_model_wait()
    overridden, was_none = role in (getattr(waiter, "overrides", None) or {}), account is None
    _record_recovery_scope(slot, getattr(call, "accumulated_usage", None), getattr(call, "round_idx", None))
    from_settings_pin = getattr(account, "settings_binding", None) is not None
    source_pin = checked if was_none and checked is not None else account
    restore_none, follow_s, target = (was_none or bool(getattr(source_pin, "restore_none", False))), getattr(source_pin, "follow_settings", True), (route or (call.active_model, call.active_use_local))
    with live_route_scope():
        if not overridden: _reconcile_staged_unsettled(slot, waiter=waiter)
        ignored_slot = merge_exclusions(getattr(source_pin, "ignored_slot", ()), () if overridden else carried_ignored_slot(slot, role, reconcile=False))
        source_eff = (settings_pin(str(source_pin), getattr(source_pin, "settings_binding", None), verified_retry=bool(getattr(source_pin, "verified_retry", False)), restore_none=restore_none, ignored_slot=ignored_slot, follow_settings=follow_s, acting_pin=getattr(source_pin, "acting_pin", None))
                      if source_pin is not None and _slots_differ(ignored_slot, getattr(source_pin, "ignored_slot", ())) else source_pin)
        pin_ok = source_eff is not None and not pin_is_excluded(role, target, source_eff, ignored_slot)
        stale_verified, verified = False, (pin_ok and verified_retry_pin_stands(source_eff, role))
        excluded_stands = bool(pin_ok and ignored_slot and getattr(source_pin, "settings_binding", None) is not None and _ignored_switch_stands(_exclusion_role(ignored_slot, role), ignored_slot))
        if getattr(account, "verified_retry", False) and not verified:
            stale_verified, account = True, (None if from_settings_pin or role.startswith("fallback:") else str(account))
        if getattr(checked, "verified_retry", False) and not (not pin_is_excluded(role, target, checked, ignored_slot) and verified_retry_pin_stands(checked, role)):
            checked, call.checked_account, stale_verified = None, None, (stale_verified or was_none)
        if ((stale_verified and (role.startswith("fallback:") or followed_route_moved(slot, getattr(call, "llm", None), ignored_slot=ignored_slot, reconcile=False)))
                or (not verified and not excluded_stands and (from_settings_pin or getattr(checked, "settings_binding", None) is not None)
                    and followed_route_moved(slot, getattr(call, "llm", None), ignored_slot=ignored_slot, reconcile=False))):
            carry_excluded_pin(slot, role, target, source_eff); raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        if not verified and not excluded_stands and role.startswith("fallback:"):
            check_fallback_slot(slot, role, role, target[0], bool(target[1]), overrides=getattr(waiter, "overrides", None), ignored=ignored_slot, pin=source_eff, exact_binding=getattr(source_pin, "settings_binding", None), allow_excluded=False, round_wake=True)
        read_again = not verified and not excluded_stands and ((bool(route) and (account in (None, checked) or from_settings_pin)) or (stale_verified and account is None and checked is None))
        if excluded_stands and pin_ok: checked, account = (source_eff, None) if was_none else (checked, source_eff)
        if (stale_verified or (read_again and (ignored_slot or role.startswith("fallback:") or not follow_s))) and slot_foreign_account(_exclusion_role(ignored_slot, role), target[0], bool(target[1]), any_dest=not follow_s or is_adopted_fallback(slot, role, target[0], bool(target[1]))):
            keep = str(source_eff) if pin_ok else adopted_fallback_pin(slot, role, target)
            if keep is not None and not pin_is_excluded(role, target, keep, ignored_slot): checked, account, read_again = keep, None, False
        pin_unavailable = False
        if read_again:
            from ouroboros.llm_attempt import ConnectionUnavailable
            try: checked, account = None, task_model_binding({"model_role": role, "task_metadata": getattr(slot, "task_metadata", {})}, overrides=getattr(waiter, "overrides", None), send_route=target)[1]
            except ConnectionUnavailable as error:
                if route: raise_following_moved(error, slot, role, round_wake=True); raise
                pin_unavailable, checked, account = True, None, None
            except Exception as error: raise_following_moved(error, slot, role, round_wake=True); raise
        recovery = getattr(call, "walk_recovery", None) or RecoveryRoutes(call.accumulated_usage, call.round_idx)
        choice = fallback_trial_choice(slot, call, waiter) if getattr(call, "fallback_is_primary", None) is not None else choice
        pin = None if pin_unavailable else unheld_account(slot, role, target, checked if account is None else account, recovery, carry_pin=source_eff if pin_ok else None, choice=choice)
        if not overridden and pin is not None and (pin_is_excluded(role, target, pin, ignored_slot) or (account is None and checked is None and live_slot_unusable(slot, role, (target[0], bool(target[1]), pin), reconcile=False))):
            sub = source_eff if pin_ok else (a_pin if (a_pin := adopted_fallback_pin(slot, role, target)) is not None and not pin_is_excluded(role, target, a_pin, ignored_slot) else None)
            if sub is None: raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            pin = unheld_account(slot, role, target, sub, recovery, carry_pin=source_eff if pin_ok else None, choice=choice)
        if stale_verified and not route and pin is not None and (not pin_ok or pin != str(source_eff)):
            carry_excluded_pin(slot, role, target, source_eff); raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
    if pin is None or _continuation_binding(*target, pin) is None:
        if route: call.checked_account = None
        if pin is None and _continuation_binding(*target, "") is not None:
            has_hold = bool(getattr(recovery, "has_route_hold", None) and recovery.has_route_hold(target))
            if stale_verified and ignored_slot:
                if not pin_ok: raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                if not has_hold: return source_eff
                source_held = bool(recovery.holds((target[0], bool(target[1]), str(source_eff)))[0])
                return settings_pin(str(source_eff), getattr(source_pin, "settings_binding", None), verified_retry=not source_held, restore_none=restore_none, ignored_slot=ignored_slot, unresolved_hold=True, follow_settings=follow_s)
            if account is None and has_hold: return settings_pin("", (target[0], bool(target[1]), ""), unresolved_hold=True)
        return account
    keep_settings = was_none or from_settings_pin
    binding = (target[0], bool(target[1]), pin) if keep_settings else None
    keep_prov = bool(getattr(source_pin, "unsettled_provisional", False) and role in (getattr(slot, "_unsettled_busy_entries", None) or {}))
    stored = settings_pin(pin, binding, restore_none=restore_none, ignored_slot=ignored_slot, unsettled_provisional=keep_prov, follow_settings=follow_s, acting_pin=True) if keep_settings else str(pin)
    out = settings_pin(pin, binding, verified_retry=True, restore_none=restore_none, ignored_slot=ignored_slot, follow_settings=follow_s, acting_pin=True) if verified else stored
    if ignored_slot and keep_settings and (c_ig := getattr(carry_excluded_pin(slot, role, target, out), "ignored_slot", ())) and _slots_differ(c_ig, ignored_slot):
        stored = settings_pin(pin, binding, restore_none=restore_none, ignored_slot=c_ig, unsettled_provisional=keep_prov, follow_settings=follow_s, acting_pin=True); out = settings_pin(pin, binding, verified_retry=True, restore_none=restore_none, ignored_slot=c_ig, unsettled_provisional=keep_prov, follow_settings=follow_s, acting_pin=True) if verified else stored
    if route or verified: call.checked_account = stored if read_again or verified or from_settings_pin else None
    return out


class PrimaryContinuationRetry:
    """One call's bounded retry within an already-open wait, with no authority over its original unknown send."""

    def __init__(self, episode, ctx, role, binding, *, recovery=None):
        self.episode, self.ctx, self.role, self.recovery = episode, ctx, role, recovery
        self.binding, self.checked_account = _continuation_binding(*binding), binding[2]  # the first send's pin, or "" for Auto

    def _route_moved(self):
        from ouroboros.model_wait import ModelWaitInterrupted
        from ouroboros.route_choice import ROUTE_MOVED_WAKE

        error = ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=self.role)
        error.released_continuation_episode = self.episode
        return error

    def _check_hold(self, binding):
        if self.recovery is not None and self.recovery.holds(binding)[0]:
            from ouroboros.model_wait import ModelWaitInterrupted
            from ouroboros.route_choice import ROUTE_MOVED_WAKE
            self.episode.continuation_granted = False
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=self.role)

    def attempt_account(self, model, local, role, account):
        """The first send goes to the account its probe observed. A repeat checks the live binding once, then carries its
        pin (including empty Auto) by value to dispatch."""
        checked, self.checked_account = self.checked_account, None
        if checked is not None:
            self._check_hold((model, bool(local), str(checked)))
            return checked
        from ouroboros.compatible_profiles import standing_carried_pin
        from ouroboros.llm_attempt import ConnectionUnavailable
        from ouroboros.model_slots import kept_route_binding, task_model_binding
        from ouroboros.model_wait import current_model_wait
        from ouroboros.route_choice import following_moved, live_route_scope

        overrides = getattr(current_model_wait(), "overrides", None) or {}
        override = overrides.get(role) or {}
        with live_route_scope():
            if role != self.role or following_moved(self.ctx): raise self._route_moved()
            carried = None if role in overrides else standing_carried_pin(self.ctx, role, (model, local))
            if carried is not None: pin = carried
            else:
                try:
                    _, live_pin = task_model_binding({"model_role": role, "task_metadata": getattr(self.ctx, "task_metadata", {})},
                        context_fit_plan=getattr(self.ctx, "context_fit_plan", None), overrides=overrides, send_route=(model, local))
                except ConnectionUnavailable: raise self._route_moved()
                fallback_acct = None if getattr(account, "settings_binding", None) is not None else account
                pin = live_pin if live_pin is not None else override.get("model_account_override", fallback_acct)
            current = kept_route_binding(model, local, role, overrides={role: {"model_account_override": pin, **override}})
            if not current or _continuation_binding(*current) != self.binding: raise self._route_moved()
            self._check_hold(current)
        from ouroboros.compatible_profiles import carried_ignored_slot, merge_exclusions, settings_pin
        ignored = merge_exclusions(getattr(account, "ignored_slot", ()), () if role in overrides else carried_ignored_slot(self.ctx, role))
        return (settings_pin(current[2], (model, bool(local), current[2]), restore_none=bool(getattr(account, "restore_none", True)), ignored_slot=ignored, acting_pin=True)
                if pin is None else pin if carried is not None else current[2])

    def matches(self, error, capture=None):
        """The adapter's actual send, with the wait owner's projection too when it has returned."""
        route = getattr(error, "model_role_route", None)
        capture = capture or getattr(error, "physical_attempt_capture", None)
        return (self.binding is not None and getattr(capture, "provider", None) == "claudexor"
                and getattr(error, "model_role", None) == self.role
                and _continuation_binding(capture.model, False, getattr(error, "non_delivery_pin", None)) == self.binding
                and (route is None or (isinstance(route, dict) and route.get("role") == self.role
                     and _continuation_binding(route.get("model"), route.get("use_local"),
                                               route.get("credential_profile_id") or "") == self.binding)))

    def sleep(self, delay, deadline, wake, sleeper):
        from ouroboros.loop_transport import dispatch_window, transport_repeat_stop_requested
        from ouroboros.model_wait import ModelWaitInterrupted, OWNER_WORDS_WAITING, current_model_wait
        from ouroboros.route_choice import ROUTE_MOVED_WAKE, following_moved

        def control():
            owner = current_model_wait()
            return (((owner.control_reason() or owner.pre_dispatch_pause()) if owner is not None else None)
                    or (ROUTE_MOVED_WAKE if following_moved(self.ctx) else "")
                    or (OWNER_WORDS_WAITING if transport_repeat_stop_requested(self.ctx) else ""))

        if reason := control():
            raise self._route_moved() if reason == ROUTE_MOVED_WAKE else ModelWaitInterrupted(reason, role=self.role)
        left = dispatch_window(deadline)
        if self.episode.final_redial_done or (left is not None and left <= delay):
            return False
        slept = sleeper(delay, deadline, wake_check=lambda: bool(control()) or bool(wake and wake()))
        if reason := control():
            raise self._route_moved() if reason == ROUTE_MOVED_WAKE else ModelWaitInterrupted(reason, role=self.role)
        left = dispatch_window(deadline)
        return slept and (left is None or left > 0)


def sync_round_avoid_profiles(round_id: str) -> None:
    cur = _AVOID_PROFILES.get()
    if isinstance(cur, dict) and round_id and cur.get("__round_id__") != round_id:
        _AVOID_PROFILES.set({"__round_id__": round_id})


def should_avoid_failed_profile(
    target: dict,
    parameters: dict,
    error: Any,
    *,
    non_provider_failures: Any,
    per_subject_refusals: Any,
) -> str:
    """Return `profile_id` to avoid on Auto retry, or `''` to keep the current warm binding.

    Implements approved 1A: on typed overload/server_error, drops bound Auto preference ONLY
    when an affirmative clean sibling exists (`otherCleanAccountsAvailable is True`), keeping
    warm prefix & continuation when no sibling exists or sibling availability is unproven.
    Independently matches `route.model` or `context.requestedModel` against `resolved_model`.
    """
    route = getattr(error, "route", None) or {}
    problem = getattr(error, "problem", None)
    context = problem.get("context") if isinstance(problem, dict) else None
    requested_model = context.get("requestedModel") if isinstance(context, dict) else None
    resolved = target["resolved_model"]
    model_matches = resolved in (route.get("model"), requested_model)
    affinity = parameters.get("cache_affinity")
    profile_id = str(route.get("credentialProfileId") or "")
    if not affinity or not profile_id or route.get("source") != target["source"] or not model_matches:
        return ""
    fact = claudexor_failure_fact(error)
    cause = str(fact.get("cause") or "")
    if cause and cause != "unknown":
        if cause in {"overload", "server_error"}:
            return profile_id if claudexor_other_clean_accounts(error) is True else ""
        if cause in {"rate_limit", "quota", "auth", "capability"} or fact.get("scope") == "account":
            return profile_id
        return ""
    if ((getattr(error, "status_code", 0) == 0 and getattr(error, "code", "") not in non_provider_failures)
            or getattr(error, "code", "") in per_subject_refusals):
        return profile_id
    return ""


def is_claudexor_auto_binding(binding: tuple) -> bool:
    """True when `(model, use_local, account)` targets a Claudexor Auto subscription pool."""
    if len(binding) < 3 or binding[1] or str(binding[2] or "").strip():
        return False
    from ouroboros.provider_models import provider_for_model
    return provider_for_model(str(binding[0] or ""), use_local=False) == "claudexor"


class SafetyRateLimited(Exception):
    """Safety attempts hit a provider rate limit (infrastructure, not a verdict)."""

    def __init__(
        self,
        message: str,
        *,
        latched: bool = False,
        attempts: int = 2,
        retry_after_sec: Optional[float] = None,
        retry_after_skipped: bool = False,
        retry_end: str = "",
    ) -> None:
        super().__init__(message)
        self.latched = latched
        self.attempts = 0 if latched else attempts
        self.retry_after_sec = retry_after_sec
        self.retry_after_skipped = retry_after_skipped
        self.retry_end = retry_end


def safety_primary_storm_until(
    binding: tuple,
    global_until: float,
    last_marked: float,
    storms: dict,
    *,
    now: Optional[float] = None,
) -> float:
    """Binding-keyed storm lookup with Auto exemption, expired-entry pruning, and external-reset detection."""
    if is_claudexor_auto_binding(binding):
        return 0.0
    if global_until != last_marked:
        if global_until <= 0.0:
            storms.clear()
            return 0.0
        return float(global_until)
    now_ts = time.time() if now is None else float(now)
    until = float(storms.get(binding, 0.0))
    if until and until <= now_ts:
        storms.pop(binding, None)
        return 0.0
    return until


def safety_storm_window_sec(error: BaseException, default_sec: float) -> float:
    """Honor vendor `Retry-After` on a non-Auto safety storm latch (`0.0` = no latch, positive clamped 1..900s)."""
    retry_after = getattr(error, "retry_after_sec", None)
    if isinstance(retry_after, (int, float)) and not isinstance(retry_after, bool) and math.isfinite(retry_after):
        if retry_after <= 0.0:
            return 0.0
        return min(max(float(retry_after), 1.0), 900.0)
    return default_sec


def safety_mark_storm_entry(
    error: BaseException,
    binding: tuple,
    *,
    own: bool,
    fail_open: bool,
    default_sec: float,
    primary_storms: dict,
    chain_storms: dict,
    current_global_until: float,
    last_marked: float = 0.0,
    now: Optional[float] = None,
) -> Optional[float]:
    """Update binding-keyed storm map for a confirmed 2-attempt non-Auto 429 storm (or 1-attempt
    vendor Retry-After > 15s skip). Clears stale primary entries if the compatibility scalar was reset."""
    if (getattr(error, "attempts", 0) < 2 and not getattr(error, "retry_after_skipped", False)) or is_claudexor_auto_binding(binding):
        return None
    win = safety_storm_window_sec(error, default_sec)
    if win <= 0.0:
        return None
    now_ts = time.time() if now is None else float(now)
    until = now_ts + win
    if not own:
        chain_storms[binding] = until
        return None
    if fail_open:
        return None
    if current_global_until != last_marked and current_global_until <= 0.0:
        primary_storms.clear()
    for k in [k for k, v in primary_storms.items() if v <= now_ts]:
        primary_storms.pop(k, None)
    primary_storms[binding] = until
    return max(current_global_until, until)


def safety_rate_limit_backoff_delay(
    deadline: Optional[float],
    default_backoff_sec: float,
    retry_after_sec: Optional[float] = None,
    *,
    now: Optional[float] = None,
) -> Optional[float]:
    """Compute bounded delay before Safety's retry, or None to abort retry when vendor delay exceeds deadline/15s."""
    now_ts = time.time() if now is None else float(now)
    if retry_after_sec is not None and retry_after_sec >= 0.0:
        delay = float(retry_after_sec)
        if delay > 15.0 or (deadline is not None and now_ts + delay >= float(deadline)):
            return None
        return delay
    delay = default_backoff_sec
    if deadline is not None:
        delay = min(delay, max(0.0, float(deadline) - now_ts))
    return delay


def is_throughput_rate_limit(kind: str, status_code: Optional[int], safe_error: str, *, body_rate_limit_kind: str = "rate_limit") -> bool:
    """True only for provider throttling (429 or bare statusless throttling text), never plain 408/5xx."""
    if kind == body_rate_limit_kind:
        return True
    if kind != "provider_transient":
        return False
    from ouroboros.loop_llm_call import is_rate_limit_text
    return status_code == 429 or (status_code is None and is_rate_limit_text(safe_error))


def safety_rate_limited_shape_action(
    attempts: int, *, retry_after_skipped: bool = False, retry_end: str = "",
) -> Tuple[str, str]:
    """Return `(log_shape, durable_action)` for a rate-limited Safety block."""
    if not attempts:
        return "storm latch, no attempt", "blocked_unchecked_storm_latched"
    if retry_after_skipped:
        return "vendor Retry-After exceeds retry bound", "blocked_unchecked_vendor_retry_after"
    if attempts >= 2 or retry_end == "retried_binding":
        return "after one retry", "blocked_unchecked_after_retry"
    if retry_end == "attempt_limit":
        return "the check reached its attempt limit without retrying this route", "blocked_unchecked_attempt_limit"
    return "deadline expired before the retry", "blocked_unchecked_deadline_expired"


def safety_retry_backoff_step(
    ctx: Any,
    deadline: Optional[float],
    default_backoff_sec: float,
    last_retry_after: Optional[float],
    fallback_backoff_fn: Callable[[Any], None],
    *,
    now: float,
) -> Tuple[bool, bool]:
    """Run Safety's pre-retry backoff step. Returns `(should_continue, retry_after_skipped)`."""
    if last_retry_after is None:
        fallback_backoff_fn(ctx)
        return True, False
    delay = safety_rate_limit_backoff_delay(deadline, default_backoff_sec, last_retry_after, now=now)
    if delay is None:
        return False, last_retry_after > 15.0
    if delay > 0:
        time.sleep(delay)
    return True, False


def safety_claudexor_rate_limit_override(
    exc: Optional[BaseException], safe_error: str, *, is_auto: bool = True,
) -> Tuple[bool, Optional[str]]:
    """Inspect Claudexor `failure.cause` before legacy Safety 429 checks.
    Returns `(handled, reason_or_None)`: Auto overload -> `(True, None)` (fast sibling retry),
    rate_limit -> `(True, reason)` (even statusless SSE), else `(False, None)`."""
    if exc is None:
        return False, None
    cause = str(claudexor_failure_fact(exc).get("cause") or "")
    if cause == "overload" and is_auto:
        return True, None
    if cause == "rate_limit":
        return True, f"provider_transient: {safe_error}"[:300]
    return False, None


def stamp_failure_classification_fields(
    error: Any,
    classification: Any,
    failure: dict,
    accumulated_usage: dict,
) -> None:
    """Stamp typed Claudexor failure facts, vendor Retry-After epoch/ISO, and sibling flags on `failure` + usage."""
    cx_fact = claudexor_failure_fact(error)
    for fk, ck in (("failure_cause", "cause"), ("failure_scope", "scope"), ("failure_generation", "generation")):
        if isinstance(cx_fact.get(ck), str) and cx_fact[ck]:
            failure[fk] = cx_fact[ck]
    other_clean = claudexor_other_clean_accounts(error)
    if classification.retry_after_sec is not None:
        now_ep = time.time()
        failure["retry_after_sec"] = accumulated_usage["_last_llm_retry_after_sec"] = classification.retry_after_sec
        if classification.retry_after_sec > 0.0:
            failure["retry_after_until_ts"] = now_ep + float(classification.retry_after_sec)
            failure["retry_after_until_iso"] = reopen_iso_from_retry_after(classification.retry_after_sec, now_ts=now_ep)
    else:
        accumulated_usage.pop("_last_llm_retry_after_sec", None)
    if other_clean is not None:
        failure["other_clean_accounts_available"] = accumulated_usage["_last_llm_other_clean_accounts"] = other_clean
    else:
        accumulated_usage.pop("_last_llm_other_clean_accounts", None)


def safety_overload_fast_retry(exc: Optional[BaseException], *, binding: tuple) -> bool:
    """True when an Auto Safety call hit a Claudexor overload with a clean sibling likely available."""
    if exc is None or not is_claudexor_auto_binding(binding):
        return False
    fact = claudexor_failure_fact(exc)
    return str(fact.get("cause") or "") == "overload" and claudexor_other_clean_accounts(exc) is not False


def decide_inline_retry_backoff(
    *,
    attempt: int,
    round_id: str,
    max_retries: int,
    transient_budget: int,
    is_transient: bool,
    timed_out: bool,
    error_kind: str,
    accumulated_usage: dict,
    transient_cap_sec: float,
    subscription_window_kind: str,
    can_episode_wait: bool = True,
    is_pinned: bool = False,
    floor_backoff_fn: Optional[Callable[[int, bool], float]] = None,
) -> Tuple[Optional[float], int]:
    """Compute `(inline_retry_backoff_or_None, attempt_budget)` for the inline retry wall.

    Preserves per-class retry ceilings (`transient_budget` for transient errors, `max_retries`
    for generic retryable faults), immediate 0s sibling re-ask on Auto when another clean account
    exists, immediate handoff to fallback/TransportWaitEpisode when an eligible caller receives a
    long or sole-account vendor `Retry-After`, exact short vendor delays (including `0.0`), and
    capped +-25% jittered blind floor backoff.
    """
    budget = (min(transient_budget, attempt + 2) if timed_out else transient_budget if is_transient
              else min(max_retries, transient_budget))
    can_retry = (attempt < budget - 1 and not accumulated_usage.get("_last_llm_resource_refusal")
                 and error_kind != subscription_window_kind)
    if not can_retry:
        return None, budget
    retry_after = accumulated_usage.get("_last_llm_retry_after_sec")
    other_clean = accumulated_usage.get("_last_llm_other_clean_accounts")
    has_retry = isinstance(retry_after, (int, float)) and not isinstance(retry_after, bool) and math.isfinite(retry_after)
    if other_clean is True and not is_pinned:
        return 0.0, budget
    if has_retry:
        delay = float(retry_after)
        if delay <= 0.0:
            return 0.0, budget
        if can_episode_wait and (other_clean is False or delay > transient_cap_sec):
            return None, budget
        if delay > transient_cap_sec:
            return None, budget
        return delay, budget
    if floor_backoff_fn is not None:
        return float(floor_backoff_fn(attempt, is_transient)), budget
    cap = transient_cap_sec if is_transient else 30.0
    return jittered_backoff_sec(min(2.0 ** attempt * 4, cap), cap_sec=cap), budget


def wait_until_vendor_retry_after(
    episode: Any,
    *,
    note_interval: float,
    remaining_fn: Callable[[], Optional[float]],
    sleep_fn: Callable[[float], bool],
    on_slice: Callable[[float, Optional[float]], None],
    on_end: Callable[[str], bool],
    redial_at: Optional[float] = None,
    monotonic: Optional[Callable[[], float]] = None,
    now: Optional[float] = None,
) -> Optional[bool]:
    """Wait to the later of the retry clocks. Waking mail returns to the drain, not to dispatch."""
    targets = [value for value in (episode.vendor_retry_after_until, redial_at) if value is not None]
    if not targets:
        return None
    target = max(targets)
    clock = monotonic or time.monotonic
    now = clock() if now is None else now
    while True:
        remaining = remaining_fn()
        if remaining is not None and remaining <= 0:
            return on_end("deadline_exhausted")
        left = target - now
        if left <= 0:
            episode.redial_at = None
            episode.vendor_retry_after_until = None
            episode.redials += 1
            return True
        slice_sec = min(left, note_interval)
        if remaining is not None and remaining < slice_sec:
            slice_sec = remaining
        on_slice(min(left, remaining) if remaining is not None else left, remaining)
        if sleep_fn(slice_sec):
            return True
        now = max(now + slice_sec, clock())  # False from the sleeper means the whole slice elapsed


def _round_scope(limit: Any) -> str:
    return f"{limit.accumulated_usage.get('execution_id')}:round:{limit.round_idx}"


def save_round_wait(limit: Any, episode: Any) -> None:
    """The round's open wait beside its usage, for the exact Pause that may park it: its clocks travel as wall time.
    Without an open wait only the count of losses already dealt with stays, so none of them is paced again."""
    from ouroboros import loop_transport as waits
    from ouroboros.transport_custody import round_lost_answers

    usage = limit.accumulated_usage
    usage.pop("_round_wait", None)
    if episode is not None and not getattr(episode, "ended_detail", ""):
        episode.saved = usage["_round_wait"] = {**episode.carried(waits.time.monotonic(), time.time()), "round_id": _round_scope(limit)}
    elif lost := len(round_lost_answers(usage, limit.round_idx)):
        usage["_round_wait"] = {"round_id": _round_scope(limit), "noted_losses": lost}


def _binding_end(usage: dict, round_idx: int | None, live: tuple, *, after: str = "") -> str:
    """How this binding's newest request of the round ended, read back to the call ``after`` where one is named."""
    from ouroboros.transport_custody import round_call_tail

    rows = itertools.takewhile(lambda row: row.get("llm_call_id") != after, round_call_tail(usage, round_idx))
    return next((row.get("failure_code") or "" for row in rows if same_retry_binding(attempt_retry_binding(row), live)), "")


def _settle_answered_grant(episode: Any, usage: dict, round_idx: int | None, live: tuple) -> None:
    """A refusal received since the lap was armed answered its granted request: the wait goes on under that cause and
    owes no second probe. An older one says nothing of the loss after it, whose probe is owed again once its grant is gone."""
    from ouroboros.loop_transport import PRIMARY_REFUSAL_KINDS

    if (episode.wait_cause == "provider_outcome_unknown" and not usage.get("_pending_transport_outcome")
            and (code := _binding_end(usage, round_idx, live, after=episode.after_call)) in PRIMARY_REFUSAL_KINDS):
        episode.wait_cause, episode.continuation_granted, episode.note_due = code, False, True


def pace_round_loss(limit: Any, episode: Any) -> Any:
    """Give a lost answer its pause where a control cut the round before any timer could: a Pause during the walk, maybe
    before the round had a wait at all. The wait opens here, or its lap starts where a later call spent the last one, so
    the next request is paced and probed first. A closed wait is never reopened: what is still owed opens its own."""
    from ouroboros import loop_transport as waits
    from ouroboros.loop_llm_call import TIMEOUT_REPEAT_KEY
    from ouroboros.transport_custody import last_call_id, restore_round_loss, round_lost_answers

    usage, ctx, round_idx = limit.accumulated_usage, limit.tools._ctx, limit.round_idx
    if getattr(episode, "ended_detail", ""):
        episode = None
    lost, saved = len(round_lost_answers(usage, round_idx)), usage.get("_round_wait") or {}
    known = (episode.noted_losses if episode is not None else
             saved.get("noted_losses") or 0 if saved.get("round_id") == _round_scope(limit) else 0)
    spent = bool(episode is not None and lost and last_call_id(usage, round_idx) != episode.after_call
                 and not held_acting_refusal(episode, ctx, usage, limit.active_model, round_idx))
    if not (lost > known or spent) or TIMEOUT_REPEAT_KEY in usage or not waits.new_generation_after_unknown(ctx, usage):
        return episode
    now = waits.time.monotonic()
    if episode is None:
        episode = waits.TransportWaitEpisode(wait_cause="", started_monotonic=now)
        waits.emit_network_wait_event(limit.drive_logs, task_id=limit.task_id, phase="entered", elapsed_sec=0.0, redials=0,
                                      model=limit.active_model)
    if lost > known:
        restore_round_loss(usage, round_idx)
        episode.wait_cause, episode.inline, episode.continuation_granted = "provider_outcome_unknown", False, False
        episode.started_at, episode.outcome_custody = time.time(), dict(usage["_pending_transport_outcome"])
    else:  # before the new lap moves ``after_call`` past the request that spent the last one
        _settle_answered_grant(episode, usage, round_idx, live_retry_binding(waits._acting_binding(ctx, limit.active_model)))
    remaining = waits.dispatch_window(waits.task_deadline_epoch(limit.tools))
    waits._arm_redial(episode, usage, round_idx, (limit.active_model, bool(limit.active_use_local)), remaining, now=now)
    return episode


def carry_round_wait(limit: Any, episode: Any, pause: Mapping[str, Any]) -> Any:
    """Keep the round's open wait in the usage an exact Pause saves; give it back only to the very step that Pause parked.

    The paused time counts toward its timers. A lost answer the Pause met before any timer gets its pause here. Another
    round or execution, a crash checkpoint, a retained answer, an answered step, a denial round and a held old outcome
    restore none."""
    from ouroboros import loop_routes, loop_transport as waits
    from ouroboros.transport_custody import round_call_tail

    usage, round_idx, point = limit.accumulated_usage, limit.round_idx, pause.get("resume_point") or {}
    if (episode is None and point.get("budget_tail") == "no_tool" and not point.get("recovered_from_working")
            and not getattr(limit, "resume_candidate", False)
            and not next(round_call_tail(usage, round_idx), {}).get("usable_reply")
            and waits.new_generation_after_unknown(limit.tools._ctx, usage)
            and not loop_routes.declined_in_round(usage, round_idx)):
        saved = usage.get("_round_wait") or {}
        if resumed := saved.get("round_id") == _round_scope(limit) and "wait_cause" in saved:
            episode = waits.TransportWaitEpisode.resumed(saved, waits.time.monotonic(), time.time(),
                                                         waits.dispatch_window(waits.task_deadline_epoch(limit.tools)))
        episode = pace_round_loss(limit, episode)
        if resumed:
            waits.emit_network_wait_event(limit.drive_logs, task_id=limit.task_id, phase="continued", elapsed_sec=episode.waited_sec,
                                          redials=episode.redials, model=limit.active_model, detail="resumed_after_pause",
                                          outcome_custody=episode.outcome_custody)
    save_round_wait(limit, episode)
    return episode


# The drain's typed evidence that asks for the next request now: an ask of this very work (``asks_this_work``), my human's
# addressed reply, a place arrival that wakes it (a context-only one sets no key) and Hurry up. Other mail only drains.
_LAP_ENDING_CONTROLS = ("asks_this_work", "owner_carried_addressed", "place_event", "hurry")


def interrupted_retry_after(limit: Any, episode: Any, controls: Mapping[str, Any]) -> Any:
    """Honor the acting binding's Retry-After when a letter or a Resume cut its wait, whatever other route failed last.

    Read before any rail can end the round: a deadline near this wait buys no summary over it, and a Pause parks it. One
    of ``_LAP_ENDING_CONTROLS`` or a moved acting route ends the lap's own pause, never that clock. A denial round
    reopens no wait."""
    from ouroboros import loop_routes, loop_transport as waits
    from ouroboros.transport_custody import last_call_id, round_call_tail, round_lost_answers

    usage, ctx, model, round_idx = limit.accumulated_usage, limit.tools._ctx, limit.active_model, limit.round_idx
    if episode is None and (not next(round_call_tail(usage, round_idx), None) or loop_routes.declined_in_round(usage, round_idx)):
        return None  # an ordinary round's first entry has no wait to restore
    if getattr(episode, "wait_cause", "") == CAUSE: return episode  # its laps wait for unsent fallbacks, not for the model
    live, route = live_retry_binding(waits._acting_binding(ctx, model)), (model, bool(limit.active_use_local))
    delay, now, opened = binding_retry_after(usage, round_idx, live), waits.time.monotonic(), episode is None
    if opened:
        if not delay:
            return None
        episode = waits.TransportWaitEpisode(wait_cause="", started_monotonic=now, inline=True,
                                             noted_losses=len(round_lost_answers(usage, round_idx)),
                                             note_due=delay > waits._TRANSIENT_BACKOFF_CAP_SEC)  # longer than any lap: said
    else:
        _settle_answered_grant(episode, usage, round_idx, live)
    sync_vendor_timer(episode, live, delay, now)
    if episode.redial_at is None and delay:
        if episode.wait_cause != "provider_outcome_unknown":  # a lost answer still owes its probe
            code = _binding_end(usage, round_idx, live)
            episode.wait_cause = code if code in waits.PRIMARY_REFUSAL_KINDS else "provider_transient"
        episode.vendor_paced = usage["_transport_wait_vendor_paced"] = not waits.primary_refusal_wait(ctx, episode.wait_cause)
        episode.wait_iterations = max(episode.wait_iterations, 1)
        episode.pace(now, route, last_call_id(usage, round_idx))
    elif episode.redial_at is not None and (any(map(controls.get, _LAP_ENDING_CONTROLS))
                                            or episode.route and retry_key(episode.route) != retry_key(route)):
        episode.pace(now, route, episode.after_call)
    if opened:
        waits.emit_network_wait_event(limit.drive_logs, task_id=limit.task_id, phase="entered", elapsed_sec=0.0,
                                      redials=0, model=model, detail=episode.wait_cause)
    save_round_wait(limit, episode)
    return episode


def retry_route(model: Any, use_local: bool = False) -> str:
    """One spelling of the destination ``llm_routing.resolve_target`` gives this id: ``vendor/m`` and
    ``openrouter::vendor/m`` share one Retry-After. A named connection, the local lane and an unreadable id stay their own."""
    from ouroboros.provider_models import connection_id, normalize_anthropic_model_id, parse_model_route
    route = parse_model_route(model, use_local=bool(use_local))
    if route.local or not route.valid: return route.model if route.local else str(model or "").strip()
    parts = route.model.partition("=")[::2] if route.kind == "claudexor" and "=" in route.model else ()
    native = (normalize_anthropic_model_id(route.model) if route.kind == "anthropic"
              else "=".join(p.strip() for p in parts) if parts and all(p.strip() for p in parts) else route.model.strip())
    return f"{connection_id(route.kind, route.connection)}::{native}"


def retry_key(binding: tuple) -> tuple:
    """``(model, use_local, account pin)`` compared as destinations, not as spellings."""
    return (retry_route(*binding[:2]), *binding[1:]) if binding else ()


def attempt_retry_binding(failure: dict) -> tuple:
    """The recorded request (including Auto), never the account that happened to serve it."""
    return retry_key((failure.get("model"), bool(failure.get("use_local")), str(failure.get("requested_profile") or "").strip(),
                      failure.get("connection_revision") or failure.get("refused_revision") or ""))


def live_retry_binding(binding: tuple) -> tuple:
    from ouroboros.route_health import live_connection_revision_key

    return (*retry_key(binding), live_connection_revision_key(binding[0], use_local=binding[1])) if binding else ()


def same_retry_binding(recorded: tuple, live: tuple) -> bool:
    """A missing historical revision cannot prove a move; a known different one does."""
    old, new = next(iter(recorded[3:]), ""), next(iter(live[3:]), "")
    return bool(recorded and live and recorded[:3] == live[:3] and not (old and new and old != new))


def displaced_timer(episode: Any, live: tuple) -> bool:
    """The vendor clock belongs to a binding known to have moved: its pin, Auto or connection revision."""
    return bool(episode.vendor_binding and live and not same_retry_binding(episode.vendor_binding, live))


def sync_vendor_timer(episode: Any, live: tuple, delay: float, now: float) -> None:
    """Drop only a displaced vendor clock and grant, then keep the live binding's own; the round's loss pacing and
    elapsed window stay."""
    if displaced_timer(episode, live):
        episode.vendor_retry_after_until, episode.vendor_binding, episode.continuation_granted = None, (), False
    if delay:
        episode.vendor_binding = live
        episode.vendor_retry_after_until = max(episode.vendor_retry_after_until or 0.0, now + delay)


def _retry_after_deadline(failure: dict) -> float:
    until = failure.get("retry_after_until_ts")
    if (failure.get("failure_code") not in {"provider_transient", "rate_limit"}
            or type(until) not in (int, float) or not math.isfinite(until)
            or (failure.get("other_clean_accounts_available") is True and not failure.get("requested_profile"))):
        return 0.0
    return until


def _remaining(until: float) -> float:
    left = until - time.time()
    return min(left, _MAX_RETRY_AFTER_SEC) if left > 0.001 else 0.0


def retry_after_remaining(failure: dict) -> float:
    """The producer stamped this refusal's clock before an alternative could overwrite the last failure."""
    return _remaining(_retry_after_deadline(failure))


def running_delay_words(usage: dict, round_idx: int | None) -> str:
    """The provider's Retry-After that outlasted the round's own window: a new start before it ends meets it again."""
    from ouroboros.transport_custody import round_call_tail

    rows = [row for row in round_call_tail(usage, round_idx) if row.get("retry_after_until_iso") and retry_after_remaining(row)]
    row = max(rows, key=retry_after_remaining, default=None)
    return f" {row['model']} asked to wait until {row['retry_after_until_iso']}." if row else ""


def _delayed_refusals(usage: dict, round_idx: int | None, live: tuple):
    """``(delay, row)`` of this binding's refusals whose Retry-After still runs, newest first; a usable reply ends them."""
    from ouroboros.transport_custody import round_call_tail

    for row in round_call_tail(usage, round_idx) if live else ():
        if row.get("usable_reply"):
            return
        if (delay := retry_after_remaining(row)) and same_retry_binding(attempt_retry_binding(row), live):
            yield delay, row


def binding_retry_after(usage: dict, round_idx: int | None, live: tuple) -> float:
    """Remaining vendor delay for this binding, independent of the current failure or where mail woke it."""
    return max((delay for delay, _ in _delayed_refusals(usage, round_idx, live)), default=0.0)


def acting_vendor_delay(ctx: Any, kind: str, usage: dict, round_idx: int | None, live: tuple, *,
                        loss: bool, episode: Any, model: str) -> Optional[float]:
    """The acting refusal can hand a lap to the wait while its independent vendor clock is already spent.

    The positive delay is applicable only to the binding that received it. A displaced refusal may still leave
    the ordinary lap available; nothing transfers its minimum time to the new binding.
    """
    from ouroboros.loop_transport import PRIMARY_REFUSAL_KINDS, can_wait_out_refusal

    vendor = vendor_retry_after_wait(ctx, kind, usage, active_model=model)
    failure = usage.get("_acting_route_failure") or usage.get("_last_llm_failure") or {}
    if failure.get("model") and not same_retry_binding(attempt_retry_binding(failure), live):
        vendor = 0.0 if vendor is not None else None
    if vendor is None and loss and kind in PRIMARY_REFUSAL_KINDS and can_wait_out_refusal(ctx):
        if delay := binding_retry_after(usage, round_idx, live):
            return delay
        if failure.get("retry_after_handoff") or (episode and same_retry_binding(episode.vendor_binding, live)
                                                  and episode.vendor_retry_after_until is not None):
            return 0.0
    return vendor


def _settled_refusal(row: dict, *, include_access: bool = True) -> bool:
    """A received verdict on this very request or its key, raised or in a reply's body: asking again cannot change it
    before another loss. Quota, a rate limit, a server error, Auto with another clean account and an unsent row can.
    With ``include_access=False`` (passive route move in a denial round), access/key refusals stay retryable so a direct
    API's key/billing card remains reachable."""
    from ouroboros.transport_custody import _unsent_call, ended_provider_failure

    if _unsent_call(row) or not ended_provider_failure(row) or (
            row.get("other_clean_accounts_available") is True and not row.get("requested_profile")):
        return False
    kind, status = row.get("failure_code"), row.get("status_code") or row.get("provider_body_status_code")
    if not include_access and (kind == "auth_error" or status == 401 or row.get("resource_refusal")):
        return False
    return kind in {"bad_request", "auth_error", "content_filter"} or (
        kind in {"provider_error", "resource_unavailable", "provider_body_error"}
        and status in {400, 401, 403, 404, 405, 410, 415, 422})


class RecoveryRoutes:
    """One configured walk's projection of the round's call rows. Inspect the tail once, then only its appends.

    Fit, dispatch and catalogue lookahead use the same holds. The rows own the evidence; the current revision
    and clock are read at each decision, not frozen with the projection.
    """

    def __init__(self, usage: dict, round_idx: int | None, *, passive_move: bool = False, llm=None):
        from ouroboros.loop_routes import round_scan
        self.llm = llm
        self.usage, self.round_idx, self.passive_move = usage, round_idx, passive_move
        self.scope = f"{usage.get('execution_id')}:round:{round_idx}"
        self.cursor = None
        self.loss = ""
        self.refusals: dict = {}
        self.deadlines: dict = {}
        self.denials = round_scan(usage, round_idx)[1]

    def _refresh(self) -> None:
        from ouroboros.llm_claudexor import is_content_refusal_kind
        from ouroboros.loop_routes import model_identity
        from ouroboros.transport_custody import lost_answer_id, round_call_tail

        rows = self.usage.get("llm_call_refs") or ()
        new = (reversed(list(round_call_tail(self.usage, self.round_idx))) if self.cursor is None else rows[self.cursor:])
        self.cursor = len(rows)
        for row in new:
            if row.get("round_id") != self.scope:
                continue
            if row.get("usable_reply"):
                self.loss = ""
                self.refusals.clear()
                self.deadlines.clear()
            if attempt := lost_answer_id(row):
                if attempt != self.loss:
                    self.loss = attempt
                    self.refusals.clear()
            binding = attempt_retry_binding(row)
            if is_content_refusal_kind(row.get("failure_code")):
                self.denials[model_identity(*binding[:2])] = row
            if until := _retry_after_deadline(row):
                deadlines = self.deadlines.setdefault(binding[:3], {})
                deadlines[binding[3]] = max(until, deadlines.get(binding[3], 0.0))
            if (self.loss and _settled_refusal(row)) or (
                    self.passive_move and self.denials and _settled_refusal(row, include_access=False)):
                self.refusals.setdefault(binding[:3], {})[binding[3]] = row

    def has_route_hold(self, route: tuple) -> bool:
        self._refresh()
        target = retry_route(*route)
        return any(key[0] == target and any(_remaining(until) > 0 for until in times.values())
                   for key, times in self.deadlines.items())

    def holds(self, binding: tuple) -> tuple[float, dict]:
        from ouroboros.loop_routes import chosen_since

        self._refresh()
        deadlines, refusals = self.deadlines.get(retry_key(binding), {}), self.refusals.get(retry_key(binding), {})
        refusals = {revision: row for revision, row in refusals.items() if not chosen_since(self.usage, row)}
        if not (deadlines or refusals):
            return 0.0, {}
        revision = live_retry_binding(binding)[3]
        until = (max(deadlines.get(revision, 0.0), deadlines.get("", 0.0)) if revision else max(deadlines.values(), default=0.0))
        refused = (refusals.get(revision) or refusals.get("") if revision else next(iter(refusals.values()), None))
        return _remaining(until), refused or {}

    def report_skip(self, binding: tuple, cause: str, why: str, tell: Callable[[str], Any]) -> None:
        if cause == "policy" or not why:  # a wait that repeats only unsent requests passes an answered route in silence
            return tell(why) if why else None
        scope = [self.scope, self.loss]
        said = [mark for mark in self.usage.get("_fallback_holds_said") or () if mark[:2] == scope]
        if (mark := [*scope, *map(str, binding), cause]) not in said:
            tell(why)
            said.append(mark)
        self.usage["_fallback_holds_said"] = said


def held_acting_refusal(episode: Any, ctx: Any, usage: dict, model: str, round_idx: int, *, passive_move: bool = False) -> dict:
    """The recorded refusal that keeps the acting route out of the next request while configured alternatives are asked:
    an unchanged one after a wait's latest loss, or in a denial round, which opens no wait, one whose Retry-After runs
    (and after a passive route move in the same live round, an unchanged settled non-access refusal on this binding)."""
    from ouroboros.loop_routes import declined_in_round
    from ouroboros.loop_transport import _acting_binding

    binding = _acting_binding(ctx, model)
    if episode is not None:
        return RecoveryRoutes(usage, round_idx, passive_move=passive_move).holds(binding)[1]
    if not declined_in_round(usage, round_idx):
        return {}
    if delayed := next((row for _, row in _delayed_refusals(usage, round_idx, live_retry_binding(binding))), None):
        return delayed
    return RecoveryRoutes(usage, round_idx, passive_move=True).holds(binding)[1] if passive_move and binding else {}


def vendor_retry_after_wait(
    ctx: Any,
    error_kind: str,
    usage: Any,
    *,
    active_model: str = "",
) -> Optional[float]:
    """Return remaining positive vendor `Retry-After` wait seconds for the ACTING route's own
    transient refusal when the round should enter an interruptible `TransportWaitEpisode`, else None.

    Reads strictly from the acting route's own failure record (never a failed fallback candidate
    and never stale usage keys from an earlier round). Excludes exact-route actors and inline
    Presence, and avoids opening unbounded wait episodes on short non-sole-account delays.
    """
    from ouroboros.loop_transport import PRIMARY_REFUSAL_KINDS, can_wait_out_refusal

    if not isinstance(usage, dict) or not can_wait_out_refusal(ctx):
        return None
    acting = usage.get("_acting_route_failure")
    failure = acting if isinstance(acting, dict) else usage.get("_last_llm_failure")
    if not isinstance(failure, dict):
        return None
    local = failure.get("use_local")
    if active_model and failure.get("model") and retry_route(failure["model"], local) != retry_route(active_model, local):
        return None
    if failure.get("failure_code") not in PRIMARY_REFUSAL_KINDS:
        return None
    other_clean = failure.get("other_clean_accounts_available")
    is_pinned = bool(str(failure.get("requested_profile") or "").strip())
    if other_clean is True and not is_pinned:
        return None
    raw = failure.get("retry_after_sec")
    raw_sec = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw) else 0.0
    until_ts = failure.get("retry_after_until_ts")
    if isinstance(until_ts, (int, float)) and not isinstance(until_ts, bool) and math.isfinite(until_ts):
        remaining = float(until_ts) - time.time()
    else:
        from ouroboros.deadline_utils import parse_deadline_ts
        ts_dt = parse_deadline_ts(failure.get("ts"))
        remaining = (ts_dt.timestamp() + raw_sec - time.time()) if (ts_dt is not None and raw_sec > 0.0) else raw_sec
    if remaining <= 0.0:
        return None
    from ouroboros.runtime_limits import NETWORK_WAIT_BACKOFF_MAX_SEC
    cap = float(NETWORK_WAIT_BACKOFF_MAX_SEC)
    # Preserve eligibility when the original delay exceeded the inline cap even if a fallback consumed part of it.
    if other_clean is False or raw_sec > cap or remaining > cap or getattr(ctx, "route_wait_on_primary", False):
        return min(remaining, _MAX_RETRY_AFTER_SEC)
    return None


RETRYABLE_PROVIDER_MARKERS = (
    "rate limit", "rate_limit", "timeout", "temporarily", "server error", "502", "503", "504",
)
RATE_LIMIT_TEXT_MARKERS = (
    "rate limit", "rate_limit", "tokens per minute", "requests per minute", "token per minute", "request per minute",
)
# Short markers count only as whole tokens, so "1004290 tokens" or "req_1f429ab0" is not a rate limit.
RATE_LIMIT_TEXT_PATTERN = re.compile(r"(?<![a-z0-9])(?:429|tpm|rpm)(?![a-z0-9])")
# Second code is OpenRouter's 402 for money held by requests still in flight (limits page 13 Nov 2026): a pause.
RETRYABLE_PROVIDER_CODES = frozenset({"rate_limit_exceeded", "openrouter_in_flight_budget"})
RECEIVED_SERVER_CODES = frozenset({
    "server_is_overloaded", "server_overloaded", "overloaded_error", "service_unavailable_error", "server_error",
})
_GENERIC_BAD_REQUEST_WRAPPERS = frozenset({
    "badrequest", "badrequesterror", "invalidrequest", "invalidrequesterror", "error",
})


def is_rate_limit_text(text: str) -> bool:
    low = str(text or "").lower()
    return any(marker in low for marker in RATE_LIMIT_TEXT_MARKERS) or bool(RATE_LIMIT_TEXT_PATTERN.search(low))


def exception_status_code(exc: Exception) -> Optional[int]:
    for attr in ("status_code", "status", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdecimal():  # int() reads every decimal digit, no other
            return int(value)
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    if isinstance(value, int):
        return value
    capture = getattr(exc, "physical_attempt_capture", None)
    value = getattr(capture, "provider_status_code", None)
    return value if isinstance(value, int) else None


def confirmed_subscription_refusal(error: Exception, *, model: str = "", use_local: bool = False) -> bool:
    from ouroboros.kimi_code import confirmed_window_refusal
    from ouroboros.llm_claudexor import ClaudexorModelError

    capture = getattr(error, "physical_attempt_capture", None)
    if isinstance(error, ClaudexorModelError):
        return getattr(capture, "state", None) in {"released", "settled"}
    return confirmed_window_refusal(error, capture, model=model, use_local=use_local)


PRIMARY_ACCESS_WAIT_REASONS = {"auth_error": "auth", "quota_exhausted": "quota"}
# Why one route asked no further subscription account, for the person who reads its refusal. The codes are those of
# ``llm_substitution.AccountRotation``, whose event keeps them; the pool's own verdict has its own sentence.
ROTATION_STOP_WORDS = {
    "pinned_account": "it is pinned to one account",
    "refused_before_dispatch": "the engine refused before anything was sent",
    "outcome_not_settled": "the record of the refused request could not be completed",
    "generation_not_excluded": "the model may already have begun its answer, and asking again could do the work twice",
    "account_unobserved": "the engine did not say which account refused",
    "engine_reselected_refused_account": "the engine chose an account that had already refused",
    "rotation_ceiling": "too many accounts in a row had refused",
    "admitted_candidate": "only the request already checked could be sent, and another account would have changed it",
    "deadline_spent": "the time for this request was over",
    "send_budget_spent": "this request had no sends left",
}


def raised_refusal_conflicts(error: BaseException, status: Optional[int], *, payload: Any = None, provider: str = "") -> bool:
    """One work check on a raised wire refusal. Only router re-ask passes a body minus the routing receipt."""
    from ouroboros._usage_response import provider_cost_value, refusal_body_conflicts, refusal_failure_payload
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.transport_custody import _capture_on_chain, stream_refusal_pre_output

    if isinstance(error, ProviderStreamError):
        return not stream_refusal_pre_output(_capture_on_chain(error), error, verdict_body=payload)
    body = refusal_failure_payload(error) if payload is None else payload
    cost = getattr(getattr(error, "response", None), "total_cost_usd", None)
    return (bool(getattr(error, "refusal_envelope_conflict", False) or getattr(error, "model_output_received", False))
            or (cost is not None and provider_cost_value(cost) != 0)
            or refusal_body_conflicts(body, status, provider=provider or getattr(_capture_on_chain(error), "provider", "")))


def declared_wait_reason(error: Exception) -> str:
    """A declared primary Wait keeps legacy sign-in/quota classes, never a wire refusal contradicted by work."""
    from ouroboros.loop_llm_call import classify_llm_exception
    from ouroboros.route_health import connection_refusal_conflict

    reason = PRIMARY_ACCESS_WAIT_REASONS.get(classify_llm_exception(error).kind, "")
    if reason and connection_refusal_conflict(error, exception_status_code(error)):
        return ""
    return reason


def confirmed_api_key_refusal(error: Exception, *, model: str, use_local: bool) -> str:
    """A received API refusal proved before any work: read each usage report, not overwritten totals.

    A stream frame without an HTTP-shaped status is read by its own typed codes alone."""
    from ouroboros._usage_response import provider_answer, refusal_failure_payload
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.provider_models import normalize_model_identity, parse_model_route
    from ouroboros.route_health import ApiKeyBodyRefusal, api_key_refusal_reason
    from ouroboros.transport_custody import (ProviderNotDispatched, attempt_end_known, http_response_on_chain,
                                             stream_incomplete_on_chain)

    capture = getattr(error, "physical_attempt_capture", None)
    route, sent = parse_model_route(model, use_local=use_local), getattr(capture, "model", "")
    if (use_local or not route.valid or capture is None or not capture.attempt_id
            or capture.provider != route.kind or capture.state not in {"settled", "unresolved"}
            or route.connection != parse_model_route(sent, use_local=False).connection
            or normalize_model_identity(sent) != normalize_model_identity(model)
            or sent.strip().endswith(" (local)") != model.strip().endswith(" (local)")
            or isinstance(error, ProviderNotDispatched) or getattr(error, "processing_refusal_conflict", False)):
        return ""
    if isinstance(error, ApiKeyBodyRefusal):
        return error.reason  # the returned wire body paired with this capture by SendRefusals
    frame = isinstance(error, ProviderStreamError) and error.stream_rejected
    status = None if frame else capture.provider_status_code
    if not frame and not (type(status) is int and status >= 400 and attempt_end_known(capture, error)
            and (isinstance(error, ProviderStreamError) or not stream_incomplete_on_chain(error) and http_response_on_chain(error))):
        return ""
    payload = refusal_failure_payload(error)
    answer = provider_answer(payload)
    if not answer.walk_complete or raised_refusal_conflicts(error, status, payload=payload):
        return ""
    return api_key_refusal_reason(status, [capture.provider_code, capture.provider_error_type, *answer.own_codes()],
                                  provider=capture.provider, qwencloud=getattr(error, "qwencloud_attempt", False),
                                  answer=answer, kimi_kind=(getattr(error, "kimi_code_refusal", None) or ("",))[0])


def provider_code_kind(provider_code: str, non_retryable_markers: Mapping[str, Tuple[str, ...]]) -> str:
    """The kind a code names, by a marker that is the code or stands in it."""
    code = str(provider_code or "").strip().lower()
    if not code:
        return ""
    if code == "extra_forbidden":  # a validator's word for a request's unknown field, no refused key
        return "bad_request"
    for kind, markers in non_retryable_markers.items():
        if code == kind:
            return kind
        for marker in markers:
            normalized = str(marker).lower()
            if code == normalized or (not normalized.isdigit() and normalized in code):
                return kind
    return ""


def exception_provider_code(
    values: list[str],
    body_values: list[str],
    size_family: bool,
    *,
    structured_overflow_codes: Any,
    non_retryable_markers: Mapping[str, Tuple[str, ...]],
) -> str:
    """The failure's leading typed value: a size code inside the client family, a retryable code, else the first
    named code the classifier types."""
    def generic(value: str) -> bool:
        return value == "400" or value.lower().replace("_", "").replace("-", "").replace(" ", "") in _GENERIC_BAD_REQUEST_WRAPPERS

    for wanted in ((structured_overflow_codes,) if size_family else ()) + (RETRYABLE_PROVIDER_CODES,):
        for value in values:
            if value.lower() in wanted:
                return value
    for value in values:
        if not value.isdigit() and not generic(value) and provider_code_kind(value, non_retryable_markers):
            return value
    if body_values and all(generic(value) for value in body_values):
        return ""
    return values[0] if values else ""

