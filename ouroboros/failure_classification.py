"""Unified service failure facts, vendor Retry-After parsing, and fallback pacing helpers.

Single SSOT shared by Main (`loop_llm_call`, `loop_model_call`, `loop_transport`),
Safety (`safety`), and route observation (`primary_route_observation`). Reads
Claudexor's adapter-owned `problem.context.failure` when present and extracts
vendor `Retry-After` / `retry-after-ms` across all providers (Claudexor, OpenRouter,
OpenAI, Anthropic, local HTTP 503). Pure facts and physical pacing bounds — no
semantic heuristics or cooldown timers.
"""

from __future__ import annotations

import datetime as _dt
from email.utils import parsedate_to_datetime
import math
import random
import re
import time
from typing import Any, Callable, Mapping, Optional, Tuple

from ouroboros.config import runtime_setting

# Physical upper bound for parsed vendor Retry-After values (1 year).
_MAX_RETRY_AFTER_SEC = 365.0 * 86_400.0
# Physical upper clamp for one interruptible vendor Retry-After wait step (15 min).
MAX_VENDOR_WAIT_SEC = 15.0 * 60.0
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

# Display sentences for typed failure causes when legacy diagnosticVendorType is absent.
FAILURE_CAUSE_DISPLAY = {
    "overload": "The provider reported server overload.",
    "server_error": "The provider reported a server error.",
    "rate_limit": "The provider reported a rate limit.",
    "quota": "The provider reported that its usage limit was reached.",
    "auth": "The provider rejected the account credentials.",
    "billing": "The provider reported a billing limit.",
    "capability": "The selected account cannot serve the requested model.",
    "context_overflow": "The provider reported that the request exceeded the context window.",
}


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
        val = float(ms_raw) / 1000.0
        if math.isfinite(val) and val >= 0.0:
            return min(val, _MAX_RETRY_AFTER_SEC)

    raw = _header_value(headers, "retry-after")
    if not raw:
        return None
    if _NONNEG_NUM_RE.match(raw):
        val = float(raw)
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
    if not math.isfinite(value) or value < 0:
        return None
    return min(float(value) / 1000.0, _MAX_RETRY_AFTER_SEC)


def claudexor_failure_fact(exc: Any) -> dict:
    """Return the validated `problem.context.failure` dict from a Claudexor error, else `{}`."""
    direct = getattr(exc, "failure", None)
    if isinstance(direct, dict) and direct.get("cause") in CLAUDEXOR_FAILURE_CAUSES:
        return direct
    problem = getattr(exc, "problem", None)
    context = problem.get("context") if isinstance(problem, dict) else None
    failure = context.get("failure") if isinstance(context, dict) else None
    if isinstance(failure, dict) and failure.get("cause") in CLAUDEXOR_FAILURE_CAUSES:
        return failure
    return {}


def claudexor_other_clean_accounts(exc: Any) -> Optional[bool]:
    """Return `otherCleanAccountsAvailable` boolean when asserted by Claudexor, else None."""
    val = getattr(exc, "other_clean_accounts_available", None)
    if isinstance(val, bool):
        return val
    fact = claudexor_failure_fact(exc)
    raw = fact.get("otherCleanAccountsAvailable")
    return raw if isinstance(raw, bool) else None


def extract_retry_after_sec(exc: Any, *, now_ts: Optional[float] = None) -> Optional[float]:
    """Extract finite nonnegative vendor Retry-After seconds from any provider exception."""
    direct = getattr(exc, "retry_after_sec", None)
    if isinstance(direct, (int, float)) and not isinstance(direct, bool) and math.isfinite(direct) and direct >= 0:
        return min(float(direct), _MAX_RETRY_AFTER_SEC)
    fact = claudexor_failure_fact(exc)
    if (sec := _ms_to_sec(fact.get("retryAfterMs"))) is not None:
        return sec
    problem = getattr(exc, "problem", None)
    context = problem.get("context") if isinstance(problem, dict) else None
    if isinstance(context, dict) and (sec := _ms_to_sec(context.get("retryAfterMs"))) is not None:
        return sec
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else getattr(exc, "headers", None)
    return parse_retry_after_header(headers, now_ts=now_ts)


def classify_claudexor_failure_fact(
    exc: Any, status_code: Optional[int],
) -> Optional[Tuple[str, bool, Optional[int], str, Optional[float], str]]:
    """Classify a Claudexor error from its adapter-owned `problem.context.failure`.

    Returns `(kind, retry_same_request, status_code, provider_code, retry_after_sec, reset_at)`
    or `None` when the exception carries no typed failure fact (older/remote engine fallback).
    """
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
        return ("content_filter", False, status_code, wcode or pcode, None, "")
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


def jittered_backoff_sec(base_sec: float) -> float:
    """Apply bounded +-25% jitter to blind exponential floor backoff (never to vendor Retry-After)."""
    if base_sec <= 0.0:
        return 0.0
    return round(float(base_sec) * random.uniform(0.75, 1.25), 3)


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


def fallback_attempt_announcer(emit_progress: Callable[..., None], text: str, *, task_id: str, round_idx: int, model: str):
    """One-shot warning-tone progress announcer fired once pre-send context-fit admits a fallback route."""
    announced = [False]
    incident = {
        "task_incident": "model_lane_attempt",
        "toast_once": f"{task_id}:model_lane_attempt:{round_idx}:{model}",
        "toast_tone": "warning",
    }

    def announce() -> None:
        if not announced[0]:
            announced[0] = True
            emit_progress(text, incident=incident)

    return announce


def claudexor_error_fields(problem: dict, *, unknown: bool) -> Tuple[dict, str, Optional[float], Optional[bool]]:
    """Extract `(failure, failure_cause, retry_after_sec, other_clean_accounts_available)` from a problem."""
    if unknown or not isinstance(problem, dict):
        return {}, "", None, None
    context = problem.get("context") or {}
    raw_failure = context.get("failure") if isinstance(context, dict) and isinstance(context.get("failure"), dict) else {}
    cause = str(raw_failure.get("cause") or "")
    retry_sec = _ms_to_sec(raw_failure.get("retryAfterMs", context.get("retryAfterMs") if isinstance(context, dict) else None))
    other = raw_failure.get("otherCleanAccountsAvailable")
    return dict(raw_failure), cause, retry_sec, other if isinstance(other, bool) else None


def format_wait_duration(seconds: float) -> str:
    sec = max(1, int(round(seconds)))
    return f"{sec / 60.0:.1f} min" if sec >= 120 else f"{sec}s"


def should_avoid_failed_profile(
    target: dict,
    parameters: dict,
    error: Any,
    *,
    non_provider_failures: Any,
    per_subject_refusals: Any,
) -> str:
    """Return `profile_id` to add to round-scoped avoidance, or `''` to keep current binding.

    Implements approved 1A: preserves warm bound account when `otherCleanAccountsAvailable`
    is explicitly False on overload/server_error; matches `route.model` OR `context.requestedModel`.
    """
    fact = claudexor_failure_fact(error)
    cause = str(fact.get("cause") or "")
    if cause in {"overload", "server_error"} and claudexor_other_clean_accounts(error) is False:
        return ""
    route = getattr(error, "route", None) or {}
    problem = getattr(error, "problem", None)
    context = problem.get("context") if isinstance(problem, dict) else None
    err_model = route.get("model") or (context.get("requestedModel") if isinstance(context, dict) else None)
    affinity = parameters.get("cache_affinity")
    profile_id = str(route.get("credentialProfileId") or "")
    if (not affinity or not profile_id
            or (route.get("source"), err_model) != (target["source"], target["resolved_model"])):
        return ""
    if (cause in {"overload", "server_error", "rate_limit", "quota", "auth"}
            or (getattr(error, "status_code", 0) == 0 and getattr(error, "code", "") not in non_provider_failures)
            or getattr(error, "code", "") in per_subject_refusals):
        return profile_id
    return ""


def safety_primary_storm_until(binding: tuple, global_until: float, storms: Mapping[tuple, float]) -> float:
    """Binding-keyed storm lookup with Auto exemption and legacy `_SAFETY_STORM_UNTIL` test compat."""
    if global_until <= 0.0:
        return 0.0
    if global_until > 1e11:
        return global_until
    return 0.0 if is_claudexor_auto_binding(binding) else float(storms.get(binding, 0.0))


def is_claudexor_auto_binding(binding: tuple) -> bool:
    """True when `(model, use_local, account)` targets a Claudexor Auto subscription pool."""
    if len(binding) < 3 or binding[1] or str(binding[2] or "").strip():
        return False
    from ouroboros.provider_models import provider_for_model
    return provider_for_model(str(binding[0] or ""), use_local=False) == "claudexor"


def safety_storm_window_sec(error: BaseException, default_sec: float) -> float:
    """Honor vendor `Retry-After` on a non-Auto safety storm latch (bounded 1..300s)."""
    retry_after = getattr(error, "retry_after_sec", None)
    if isinstance(retry_after, (int, float)) and not isinstance(retry_after, bool) and retry_after > 0:
        return min(max(float(retry_after), 1.0), 300.0)
    return default_sec


def safety_overload_fast_retry(exc: Optional[BaseException]) -> bool:
    """True when a Safety call hit a Claudexor overload with a clean sibling likely available."""
    if exc is None:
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
    floor_backoff_fn: Optional[Callable[[int, bool], float]] = None,
) -> Tuple[Optional[float], int]:
    """Compute `(inline_retry_backoff_or_None, attempt_budget)` for the inline retry wall.

    Preserves monotonic per-round attempt budget, immediate 0s sibling re-ask when another
    clean subscription account exists, immediate handoff to fallback/TransportWaitEpisode when
    no clean sibling exists (or vendor delay exceeds inline cap), exact vendor `Retry-After`
    when short, and bounded +-25% jitter on blind floor backoff.
    """
    computed = (min(transient_budget, attempt + 2) if timed_out else transient_budget if is_transient
                else min(max_retries, transient_budget))
    prev = accumulated_usage.get("_round_retry_budget")
    budget = min(transient_budget, max(int(prev[1]), computed)) if (
        isinstance(prev, tuple) and prev[0] == round_id and not timed_out) else computed
    accumulated_usage["_round_retry_budget"] = (round_id, budget)
    can_retry = (attempt < budget - 1 and not accumulated_usage.get("_last_llm_resource_refusal")
                 and error_kind != subscription_window_kind)
    retry_after = accumulated_usage.get("_last_llm_retry_after_sec")
    other_clean = accumulated_usage.get("_last_llm_other_clean_accounts")
    if not can_retry:
        return None, budget
    if retry_after and (other_clean is False or (other_clean is not True and float(retry_after) > transient_cap_sec)):
        return None, budget
    if other_clean is True:
        return 0.0, budget
    if isinstance(retry_after, (int, float)) and retry_after > 0.0:
        return float(retry_after), budget
    if floor_backoff_fn is not None:
        return float(floor_backoff_fn(attempt, is_transient)), budget
    return jittered_backoff_sec(min(2.0 ** attempt * 4, transient_cap_sec if is_transient else 30.0)), budget


def wait_until_vendor_retry_after(
    episode: Any,
    *,
    note_interval: float,
    remaining_fn: Callable[[], Tuple[Optional[float], bool]],
    sleep_fn: Callable[[float], bool],
    on_slice: Callable[[float, Optional[float]], None],
    on_end: Callable[[str], bool],
) -> Optional[bool]:
    """Pace an active `TransportWaitEpisode` to `vendor_retry_after_until` in interruptible slices
    with zero early redials. Returns True to redial, False to end, or None if no vendor timer."""
    target = getattr(episode, "vendor_retry_after_until", None)
    if target is None:
        return None
    while True:
        remaining, bound_binds = remaining_fn()
        if remaining is not None and remaining <= 0:
            episode.vendor_retry_after_until = None
            return on_end("interactive_wait_window_exhausted" if bound_binds else "deadline_exhausted")
        vendor_left = target - time.monotonic()
        if vendor_left <= 0:
            episode.vendor_retry_after_until = None
            episode.redials += 1
            return True
        slice_sec = min(vendor_left, note_interval)
        if remaining is not None and remaining < slice_sec:
            slice_sec = max(0.0, remaining)
        on_slice(slice_sec, remaining)
        episode.wait_iterations += 1
        if sleep_fn(slice_sec):
            episode.vendor_retry_after_until = None
            return True


def vendor_retry_after_wait(ctx: Any, error_kind: str, usage: Any) -> Optional[float]:
    """Return clamped positive vendor Retry-After wait seconds when the round should enter
    an interruptible TransportWaitEpisode (1-account / no-fallback or declared primary wait),
    else None. Inline Presence and exact-route actors never block on a long episode wait."""
    if error_kind != "provider_transient" or not isinstance(usage, dict):
        return None
    if getattr(ctx, "exact_model_route", False):
        return None
    from ouroboros.loop_transport import inline_presence
    if inline_presence(ctx):
        return None
    if usage.get("_last_llm_other_clean_accounts") is True:
        return None
    raw = usage.get("_last_llm_retry_after_sec")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw) and raw > 0.0:
        return min(float(raw), MAX_VENDOR_WAIT_SEC)
    return None
