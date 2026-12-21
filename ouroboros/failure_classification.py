"""Unified service failure facts, vendor Retry-After parsing, and fallback pacing helpers.

Single SSOT shared by Main (`loop_llm_call`, `loop_model_call`, `loop_transport`),
Safety (`safety`), and route observation (`primary_route_observation`). Reads
Claudexor's adapter-owned `problem.context.failure` when present and extracts
vendor `Retry-After` / `retry-after-ms` across all providers (Claudexor, OpenRouter,
OpenAI, Anthropic, QwenCloud, local HTTP 503). Pure facts and physical pacing bounds.
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime as _dt
import functools
from email.utils import parsedate_to_datetime
import math
import random
import re
import time
from typing import Any, Callable, Mapping, Optional, Tuple

from ouroboros.config import runtime_setting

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
    """Consume the grant at the first ordinary dispatch, before any fallback or replacement view can use it."""
    episode, call.transport_continuation = getattr(call, "transport_continuation", None), None
    options = {"model_account_override": account}
    if episode is None or not ordinary:
        return options
    from ouroboros.model_slots import route_binding
    from ouroboros.model_wait import current_model_wait

    ctx, waiter = call.tools._ctx, current_model_wait()
    primary = getattr(ctx, "primary_route", None)
    overrides = waiter.overrides if waiter is not None else None
    actual = {role: {"model_account_override": account}} if account is not None else None
    binding = route_binding(call.active_model, call.active_use_local, role, overrides=actual)
    if (primary and primary["role"] == role and (key := _continuation_binding(*binding)) is not None
            and key == _continuation_binding(*route_binding(primary["model"], primary["use_local"], role, overrides=overrides))):
        options["continuation_retry"] = PrimaryContinuationRetry(episode, ctx, role, binding)
    return options


class PrimaryContinuationRetry:
    """One call's bounded retry within an already-open wait, with no authority over its original unknown send."""

    def __init__(self, episode, ctx, role, binding):
        self.episode, self.ctx, self.role = episode, ctx, role
        self.binding = _continuation_binding(*binding)

    def _route_moved(self):
        from ouroboros.model_wait import ModelWaitInterrupted
        from ouroboros.route_choice import ROUTE_MOVED_WAKE

        error = ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=self.role)
        error.released_continuation_episode = self.episode
        return error

    def repeat_account(self, model, local, role, account):
        """Check the live binding once, then carry its pin (including empty Auto) by value to dispatch."""
        from ouroboros.model_slots import route_binding
        from ouroboros.model_wait import current_model_wait
        from ouroboros.route_choice import following_moved, live_route_scope

        override = (getattr(current_model_wait(), "overrides", None) or {}).get(role) or {}
        with live_route_scope():
            if role != self.role or following_moved(self.ctx):
                raise self._route_moved()
            current = route_binding(model, local, role, overrides={role: {"model_account_override": account, **override}})
            if _continuation_binding(*current) != self.binding:
                raise self._route_moved()
        return current[2]  # None would ask the transport to resolve Settings again, after this check.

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
        from ouroboros.loop_transport import _episode_remaining_window, transport_repeat_stop_requested
        from ouroboros.model_wait import ModelWaitInterrupted, OWNER_WORDS_WAITING, current_model_wait
        from ouroboros.route_choice import ROUTE_MOVED_WAKE, following_moved

        def control():
            owner = current_model_wait()
            return (((owner.control_reason() or owner.pre_dispatch_pause()) if owner is not None else None)
                    or (ROUTE_MOVED_WAKE if following_moved(self.ctx) else "")
                    or (OWNER_WORDS_WAITING if transport_repeat_stop_requested(self.ctx) else ""))

        if reason := control():
            raise self._route_moved() if reason == ROUTE_MOVED_WAKE else ModelWaitInterrupted(reason, role=self.role)
        left, _ = _episode_remaining_window(deadline, self.episode)
        if self.episode.final_redial_done or (left is not None and left <= delay):
            return False
        slept = sleeper(delay, deadline, wake_check=lambda: bool(control()) or bool(wake and wake()))
        if reason := control():
            raise self._route_moved() if reason == ROUTE_MOVED_WAKE else ModelWaitInterrupted(reason, role=self.role)
        left, _ = _episode_remaining_window(deadline, self.episode)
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
    remaining_fn: Callable[[], Tuple[Optional[float], bool]],
    sleep_fn: Callable[[float], bool],
    on_slice: Callable[[float, Optional[float]], None],
    on_end: Callable[[str], bool],
    stop_check: Optional[Callable[[], bool]] = None,
) -> Optional[bool]:
    """Pace an active `TransportWaitEpisode` to `vendor_retry_after_until` in interruptible slices
    with zero early redials. Returns True to redial/drain, False to end, or None if no vendor timer."""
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
            if not (stop_check and stop_check()):
                episode.redials += 1
            return True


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
    if not isinstance(usage, dict):
        return None
    if getattr(ctx, "exact_model_route", False):
        return None
    from ouroboros.loop_transport import inline_presence
    if inline_presence(ctx):
        return None
    acting = usage.get("_acting_route_failure")
    failure = acting if isinstance(acting, dict) else usage.get("_last_llm_failure")
    if not isinstance(failure, dict):
        return None
    if active_model and failure.get("model") and failure.get("model") != active_model:
        return None
    if str(failure.get("failure_code") or "") != "provider_transient":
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
    from ouroboros.llm_claudexor import ClaudexorModelError

    capture = getattr(error, "physical_attempt_capture", None)
    if isinstance(error, ClaudexorModelError):
        return getattr(capture, "state", None) in {"released", "settled"}
    # A received 429 can end a membership request even with an unresolved bill.
    return bool(model and not use_local and getattr(capture, "state", None) in {"settled", "unresolved"}
                and capture.attempt_id and capture.provider == "openai-compatible" and capture.model == model
                and capture.provider_status_code == getattr(getattr(error, "response", None), "status_code", None) == 429
                and not (getattr(error, "stream_incomplete", False) or getattr(error, "receiver_abandoned", False))
                and (getattr(error, "kimi_code_refusal", None) or (None,))[0] == "subscription_window_exhausted"
                and not raised_refusal_conflicts(error, 429, provider=capture.provider))


PRIMARY_ACCESS_WAIT_REASONS = {"auth_error": "auth", "quota_exhausted": "quota"}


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
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.loop_llm_call import classify_llm_exception
    from ouroboros.transport_custody import http_response_on_chain

    reason = PRIMARY_ACCESS_WAIT_REASONS.get(classify_llm_exception(error).kind, "")
    if reason and (isinstance(error, ProviderStreamError) or http_response_on_chain(error)) and raised_refusal_conflicts(
            error, exception_status_code(error)):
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
    code = str(provider_code or "").strip().lower()
    if not code:
        return ""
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

