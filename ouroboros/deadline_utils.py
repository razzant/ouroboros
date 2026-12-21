"""Small shared helpers for deadline-aware task behavior."""

from __future__ import annotations

from datetime import datetime, timezone
import contextlib
import contextvars
import functools
import inspect
import logging
import math
import os
import time
from typing import Any, Callable, Optional

log = logging.getLogger(__name__)
_SYSTEM_TIME = time.time
_ACCEPTED_READ_CLOCK: contextvars.ContextVar[bool] = contextvars.ContextVar("caller_accepted_read_clock", default=False)


def caller_deadline_scoped(function):
    """Carry caller-owned absolute bounds through preparation and all recovery sends.

    ``caller_deadline_ts`` ends the caller's wait and bounds an accepted stream;
    ``caller_dispatch_deadline_ts``, a send gate (Main's reserve cutoff or a helper's
    send window), refuses new sends and narrows helper sockets while letting a two-clock
    Main send keep its accepted read horizon up to ``caller_deadline_ts``.
    """
    signature = inspect.signature(function)

    @contextlib.contextmanager
    def scope(args, kwargs):
        from ouroboros.model_wait import calendar_scope, execution_deadline_scope

        values = signature.bind(*args, **kwargs).arguments
        has_cal = values.get("caller_deadline_ts") is not None
        has_disp = values.get("caller_dispatch_deadline_ts") is not None
        with contextlib.ExitStack() as stack:
            if has_cal or has_disp:
                tok = _ACCEPTED_READ_CLOCK.set(has_cal and has_disp)
                stack.callback(_ACCEPTED_READ_CLOCK.reset, tok)
            execution = values.get("caller_execution_deadline")
            for key, dispatch_only in (("caller_deadline_ts", False), ("caller_dispatch_deadline_ts", True)):
                if values.get(key) is not None:
                    stack.enter_context(calendar_scope(datetime.fromtimestamp(
                        float(values[key]), timezone.utc).isoformat(), dispatch_only=dispatch_only))
            if execution is not None:
                stack.enter_context(execution_deadline_scope(float(execution)))
            yield

    if inspect.iscoroutinefunction(function):
        @functools.wraps(function)
        async def asynchronous(*args, **kwargs):
            with scope(args, kwargs):
                return await function(*args, **kwargs)
        return asynchronous

    @functools.wraps(function)
    def synchronous(*args, **kwargs):
        with scope(args, kwargs):
            return function(*args, **kwargs)
    return synchronous


def physical_dispatch_timeout(explicit: Any = None) -> Any:
    """Narrow every socket phase at dispatch, keeping unset transport defaults.

    Phase timeouts are not a total wall-clock bound. The existing caller retains
    custody if an already-dispatched request outlives its logical wait.
    """
    from ouroboros.llm_attempt import require_physical_dispatch_window
    from ouroboros.model_wait import accepted_operation_scope, dispatch_deadline_remaining_sec

    send_remaining = require_physical_dispatch_window()
    remaining = send_remaining
    if _ACCEPTED_READ_CLOCK.get():
        with accepted_operation_scope():
            remaining = dispatch_deadline_remaining_sec()
    if remaining is None:
        return explicit
    import httpx

    if isinstance(explicit, httpx.Timeout):
        def _bound_phase(phase: str, value: Any) -> Any:
            cap = remaining if phase == "read" or send_remaining is None else send_remaining
            return cap if value is None else min(value, cap)

        return httpx.Timeout(**{
            phase: _bound_phase(phase, value)
            for phase, value in explicit.as_dict().items()
        })
    return min(llm_transport_timeout_sec(explicit), remaining)


def main_deadline_kwargs(deadline_ts: Any, reserve_sec: Any, letter: Any = None) -> dict:
    """Two-clock Main LLM kwargs: ``caller_deadline_ts`` = hard deadline, ``caller_dispatch_deadline_ts`` = send gate."""
    out: dict[str, Any] = {"caller_deadline_ts": None if deadline_ts is None else float(deadline_ts)}
    bounds = []
    if deadline_ts is not None:
        bounds.append(float(deadline_ts) - float(reserve_sec or 0.0))
    if letter is not None:
        ld = letter.dispatch_deadline()
        if ld is not None:
            bounds.append(float(ld))
    if bounds:
        out["caller_dispatch_deadline_ts"] = min(bounds)
    return out


def caller_deadline_arguments(deadline_at: Any, execution_deadline: Any, *, reserve_sec: float = 0.0,
                              dispatch_only: bool = False) -> dict:
    """Project an existing caller's two clocks into the optional LLM arguments (a send window if ``dispatch_only``)."""
    deadline = parse_deadline_ts(deadline_at)
    values = {}
    if deadline is not None:
        values["caller_dispatch_deadline_ts" if dispatch_only else "caller_deadline_ts"] = (
            deadline.timestamp() - reserve_sec)
    if execution_deadline is not None:
        values["caller_execution_deadline"] = execution_deadline
    return values


def parse_deadline_ts(value: Any) -> Optional[datetime]:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        parsed = datetime.fromisoformat(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except Exception:
        return None


def naive_instant(raw: str) -> bool:
    """True when an ISO instant names no UTC offset: ``parse_deadline_ts`` reads such a time as UTC, so a caller
    that must not guess (``schedule_followup`` beside a zone, ``set_next_wakeup(at)``) refuses it."""
    try:
        return datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw).tzinfo is None
    except ValueError:
        return False


def task_deadline(task: dict, *, late_phase: bool = False) -> Optional[datetime]:
    """Hard calendar limit of the queue row, or of an answered root's late-phase Resume.

    The late-phase door historically gives the saved contract priority over ingress metadata.
    A malformed selected value is not permission to substitute a deadline from another carrier.
    """
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    contract = task.get("task_contract") if isinstance(task.get("task_contract"), dict) else {}
    if late_phase:
        return parse_deadline_ts(task.get("deadline_at") or contract.get("deadline_at") or metadata.get("deadline_at"))
    raw = (str(source.get("deadline_at") or "").strip() for source in (task, metadata, contract))
    return parse_deadline_ts(next((value for value in raw if value), ""))


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def activity_clock(clock: Callable[[], float]) -> tuple[float, float]:
    """Read one tick as ordinary seconds and as the latest activity stamp it can produce.

    time.time() rounds nanoseconds to float before division. UTC messages truncate to
    whole microseconds first. Either representation can be later on the very same tick.
    Keep deadlines on ordinary seconds and leave caller-supplied clocks exact.
    """
    if clock is not _SYSTEM_TIME:
        now = clock()
        return now, now
    ns = time.time_ns()
    seconds = float(ns) / 1e9
    return seconds, max(seconds, (ns // 1_000) / 1_000_000)


def activity_now(clock: Callable[[], float]) -> float:
    return activity_clock(clock)[1]


def span_text(seconds: float) -> str:
    """A span in words at one-minute granularity ("less than a minute" below it): ``ago_text``'s units, for a
    fact that lies ahead ("in 2 h 5 min") as well as one that passed."""
    seconds = max(0, int(seconds))
    if seconds >= 86400:
        return f"{seconds // 86400} d {(seconds % 86400) // 3600} h"
    if seconds < 3600:
        return f"{seconds // 60} min" if seconds >= 60 else "less than a minute"
    return f"{seconds // 3600} h {(seconds % 3600) // 60} min"


def ago_text(seconds: float) -> str:
    """Elapsed seconds in words for a dated fact, at one-minute granularity ("less than a minute ago" below it):
    the one formatter of the wake's lines and the round's own focus line."""
    return span_text(seconds) + " ago"


def utc_offset_text(when: datetime) -> str:
    """``UTC+03:00``: the offset an aware time is printed in, the form the host clock line uses."""
    offset = when.strftime("%z")
    return f"UTC{offset[:3]}:{offset[3:5]}"


def seconds_until(value: Any) -> Optional[float]:
    """Non-negative wall-clock seconds until an ISO instant; None when unparsable."""
    parsed = parse_deadline_ts(value)
    if parsed is None:
        return None
    return max(0.0, (parsed - utc_now()).total_seconds())


def deadline_remaining_sec(ctx: Any) -> float:
    meta = getattr(ctx, "task_metadata", {})
    if not isinstance(meta, dict):
        return 0.0
    deadline = parse_deadline_ts(meta.get("deadline_at"))
    return (deadline - utc_now()).total_seconds() if deadline is not None else 0.0


def has_deadline(ctx: Any) -> bool:
    """Whether a deadline EXISTS, which the remaining seconds alone cannot answer.

    ``deadline_remaining_sec`` returns 0.0 both for "no deadline set" and for one that
    expires exactly now, and goes negative once it is spent — so a caller deciding
    whether to bound itself has to ask this separately or it will read a spent deadline
    (negative) and a sub-second one (0.x truncated to 0) as "unbounded".
    """
    meta = getattr(ctx, "task_metadata", {})
    if not isinstance(meta, dict):
        return False
    return parse_deadline_ts(meta.get("deadline_at")) is not None


def window_within_deadline(ctx: Any, requested: int) -> int:
    """``requested`` seconds, narrowed so a held window cannot outlive the deadline.

    NARROW-ONLY, and keyed on EXISTENCE rather than sign: `int(remaining) > 0` let a
    wait hold its whole window past a deadline in two shapes — a sub-second remainder
    truncated to 0, and a spent deadline, whose remainder is negative. Only "no deadline
    set" takes the full ask; both spent shapes land on the floor. The finalization GRACE
    is subtracted for the reason the network tools subtract it: targeting the whole
    remaining deadline returns at the instant there is no time left to answer at all.
    """
    if not has_deadline(ctx):
        return max(1, int(requested))
    from ouroboros.task_pacing import effective_finalization_reserve_sec

    remaining = float(deadline_remaining_sec(ctx) or 0.0)
    return max(1, int(min(requested, remaining - float(effective_finalization_reserve_sec(ctx)))))


def deadline_clamped_timeout_sec(ctx: Any, base_timeout: Any) -> Any:
    """``min(base, remaining − finalization reserve)`` for a wait that must return before its task.

    ``remaining`` is the nearer explicit bound: ``deadline_at`` or the explicit execution window
    (#939); with neither, or one already elapsed (forced finalization owns that), ``base`` is
    returned unchanged. A ``None`` base (no window of its own) takes the clamped remainder. The
    clamp never floors PAST the reserve: inside it the wait gets 1 s, a fast typed failure, not a
    grace-eating floor (review round 1). The plain grace, not a profile's percentage reserve
    (v6.55.0): clamping out the last pct-of-total strands long tasks idle. One owner for the
    network tools' outer waits (``loop_tool_execution``) and any command resolution that adopts it.
    """
    try:
        remaining = deadline_remaining_sec(ctx)
        from ouroboros.model_wait import explicit_execution_window_remaining
        execution_left = explicit_execution_window_remaining(ctx)  # #939
        if execution_left is not None:
            remaining = min(remaining, execution_left) if remaining > 0 else execution_left
    except Exception:
        return base_timeout
    if remaining <= 0:
        return base_timeout
    try:
        from ouroboros.task_pacing import effective_finalization_reserve_sec

        reserve = effective_finalization_reserve_sec(ctx)
    except Exception:
        from ouroboros.config import get_finalization_grace_sec

        reserve = float(get_finalization_grace_sec())
    window = remaining - reserve
    if base_timeout is not None and window >= base_timeout:
        return base_timeout
    return int(max(1.0, window if base_timeout is None else min(float(base_timeout), window)))


def llm_transport_timeout_sec(explicit: Any = None) -> float:
    """Return the transport/dead-socket timeout for one LLM request.

    A caller may narrow this value explicitly.  The shared default is deliberately
    read from ``config.py`` and is never used as a logical cognition deadline.
    """
    try:
        requested = float(explicit)
    except (TypeError, ValueError):
        requested = 0.0
    if requested > 0:
        return requested
    from ouroboros.config import get_llm_transport_read_timeout_sec

    return float(get_llm_transport_read_timeout_sec())


def dispatch_window_remaining_sec(
    *,
    deadline_at: Any = None,
    deadline_ts: Any = None,
    reserve_sec: Any = 0.0,
) -> Optional[float]:
    """Return owner time available for a *new* physical dispatch.

    ``None`` means that no owner deadline is present.  ``0.0`` means the
    deadline or its finalization reserve is spent.  This is deliberately
    separate from :func:`transport_timeout_with_deadline`, whose positive
    floor keeps an already-admitted transport call bounded without pretending
    that a new call is still admissible.
    """
    remaining: Optional[float] = None
    try:
        if isinstance(deadline_ts, (int, float, str)) and not isinstance(deadline_ts, bool):
            candidate = float(deadline_ts) - time.time()
            if math.isfinite(candidate):
                remaining = candidate
    except (TypeError, ValueError, OverflowError):
        remaining = None
    if remaining is None:
        remaining = seconds_until(deadline_at)
    if remaining is None:
        return None
    try:
        reserve = max(0.0, float(reserve_sec or 0.0))
    except (TypeError, ValueError, OverflowError):
        reserve = 0.0
    return max(0.0, remaining - reserve)


def dispatch_window_end_ts(
    *, deadline_at: Any = None, deadline_ts: Any = None, reserve_sec: Any = 0.0,
) -> Optional[float]:
    """Where :func:`dispatch_window_remaining_sec`'s window ends, as an epoch instant read from no clock."""
    deadline: Optional[float] = None
    try:
        if isinstance(deadline_ts, (int, float, str)) and not isinstance(deadline_ts, bool):
            deadline = float(deadline_ts) if math.isfinite(float(deadline_ts)) else None
    except (TypeError, ValueError, OverflowError):
        deadline = None
    parsed = parse_deadline_ts(deadline_at) if deadline is None else None
    if parsed is not None:
        deadline = parsed.timestamp()
    if deadline is None:
        return None
    try:
        return deadline - max(0.0, float(reserve_sec or 0.0))
    except (TypeError, ValueError, OverflowError):
        return deadline


def owner_deadline_exhausted(
    *, deadline_at: Any = None, deadline_ts: Any = None, reserve_sec: Any = 0.0,
) -> bool:
    """Whether the owner window, optionally minus a settlement reserve, is spent."""
    remaining = dispatch_window_remaining_sec(
        deadline_at=deadline_at, deadline_ts=deadline_ts, reserve_sec=reserve_sec,
    )
    return remaining is not None and remaining <= 0


def owner_deadline_exhausted_for_context(ctx: Any, *, reserve_sec: Any = 0.0) -> bool:
    """Apply the same admission rule to a task context's ISO or epoch deadline."""
    metadata = getattr(ctx, "task_metadata", {})
    deadline_at = metadata.get("deadline_at") if isinstance(metadata, dict) else None
    return owner_deadline_exhausted(
        deadline_at=deadline_at, deadline_ts=getattr(ctx, "deadline_ts", None), reserve_sec=reserve_sec,
    )


def transport_timeout_with_deadline(
    explicit: Any = None,
    *,
    deadline_at: Any = None,
    deadline_ts: Any = None,
    reserve_sec: Any = 0.0,
) -> float:
    """Narrow a transport read/process timeout to the owner's remaining time.

    This is deliberately a transport bound, not a logical-operation deadline:
    absent an owner deadline it returns the configured dead-socket timeout, while
    an existing deadline can only shorten it. Numeric epoch deadlines are useful
    for in-process loop contexts; ISO deadlines remain the public task contract.
    """
    base = llm_transport_timeout_sec(explicit)
    remaining = dispatch_window_remaining_sec(
        deadline_at=deadline_at, deadline_ts=deadline_ts, reserve_sec=reserve_sec,
    )
    if remaining is None:
        return base
    return max(0.001, min(base, remaining))


def bounded_seconds(value: Any, *, default: float, maximum: float) -> int:
    """Encode a positive engine horizon without widening an exhausted one."""
    if value is None or (isinstance(value, str) and not value.strip()):
        raw = float(default)
    else:
        try:
            raw = float(value)
        except (TypeError, ValueError):
            raw = float(default)
    if not math.isfinite(raw):
        raw = float(default)
    if raw <= 0:
        return 1
    return max(1, min(math.ceil(raw), int(maximum)))


def logical_operation_timeout_sec(
    explicit: Any = None,
    *,
    deadline_at: Any = None,
    fallback: Any = None,
    reserve_sec: Any = 0.0,
) -> float:
    """Choose a logical operation wait without borrowing a socket timeout.

    An explicit slot/task value is the operation's requested window, but an
    existing owner deadline always narrows it.  Absent both, ``fallback`` is
    used (normally the transport bound only as a settlement wait, not as a
    cognition target).
    """
    # ``None``/blank means "use the route fallback"; an explicit zero is a
    # caller-owned one-second horizon, matching ``bounded_seconds``. Treating
    # both shapes as the same sentinel silently widened a zero slot to the
    # 2700-second transport fallback.
    explicit_set = not (
        explicit is None or (isinstance(explicit, str) and not explicit.strip())
    )
    try:
        requested = float(explicit) if explicit_set else 0.0
    except (TypeError, ValueError):
        explicit_set = False
        requested = 0.0
    if explicit_set and not math.isfinite(requested):
        explicit_set = False
    remaining = seconds_until(deadline_at)
    if remaining is not None:
        try:
            reserve = max(0.0, float(reserve_sec or 0.0))
        except (TypeError, ValueError):
            reserve = 0.0
        remaining = max(0.0, remaining - reserve)
        if remaining <= 0:
            return 0.0
        if explicit_set:
            requested = 1.0 if requested <= 0 else requested
            return min(requested, remaining)
        return remaining
    if explicit_set:
        return 1.0 if requested <= 0 else requested
    try:
        value = float(fallback)
    except (TypeError, ValueError):
        value = llm_transport_timeout_sec()
    return max(0.001, value)


def review_logical_fallback_timeout_sec() -> Optional[float]:
    """Return an explicit review-window override, else leave routing in charge."""
    raw = os.environ.get("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "")
    if not raw.strip():
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = 0.0
    if math.isfinite(value) and value > 0:
        return value
    log.warning(
        "Invalid or non-positive OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC=%r; "
        "using the route-owned logical fallback",
        raw,
    )
    return None


def task_execution_window_sec() -> Optional[float]:
    """Execution time an operation of the current task may still use: the bound task's
    remaining window (its explicit budget or the global lifetime, the narrower, pauses
    excluded), else the global lifetime; ``None`` when neither exists, never an invented one."""
    from ouroboros.config import get_task_abs_ceiling_sec
    from ouroboros.model_wait import current_model_wait

    owner = current_model_wait()
    remaining = owner.execution_window_remaining() if owner is not None else None
    if remaining is not None:
        return remaining
    lifetime = get_task_abs_ceiling_sec()
    return None if lifetime is None else float(lifetime)


def task_wall_origin(frame: Any) -> Optional[float]:
    """The wall origin of the task frame (#4917): a frozen review frame's ``started_wall``, else the task's
    ``task_started_at``. A continuation preserves the original start; a fresh pool worker shares the
    supervisor's dispatch timestamp. ``None`` means the frame has no recorded wall origin."""
    origin = getattr(frame, "started_wall", None)
    if origin is None:
        origin = getattr(getattr(frame, "tool_context", None), "task_started_at", None)
    valid = isinstance(origin, (int, float)) and not isinstance(origin, bool) and math.isfinite(origin) and origin > 0
    return float(origin) if valid else None


def execution_window_bounds(frame: Any, opened: float) -> tuple[Optional[float], Optional[float]]:
    """One read of a task frame's remaining execution seconds and its wall end for a remote START (#4917).

    The frame already charges carried execution and excludes recorded pauses. Place the reading at the earlier
    of ``opened`` (the caller's wall reading just before) and the frame's wall origin plus elapsed monotonic
    time. Suspend time skipped by the monotonic clock stays spent, as in the supervisor's wall accounting.
    With no recorded origin, use ``opened``; with no frame or no bound, return ``(None, None)``.
    """
    stamp = time.monotonic()  # before the remainder, so the projection cannot round time back into the window
    left = None if frame is None else frame.execution_window_remaining()
    if left is None:
        return None, None
    origin = task_wall_origin(frame)
    start = opened if origin is None else min(opened, origin + (stamp - frame.started_monotonic))
    return left, start + left


def task_execution_end_at(opened: float) -> Optional[float]:
    """The current task's wall end for a remote review START. A review operation uses its author's frame,
    including an unbounded author; without an author or bound, retain the global fallback from ``opened``."""
    from ouroboros.config import get_task_abs_ceiling_sec
    from ouroboros.model_wait import current_model_wait

    frame = current_model_wait()
    author = getattr(frame, "author_frame", None)
    _, end = execution_window_bounds(author or frame, opened)
    if end is None and author is None and (fallback := get_task_abs_ceiling_sec()) is not None:
        end = opened + fallback
    return end


def review_operation_timeout_sec(
    explicit: Any = None,
    *,
    retrieves: bool = False,
    deadline_at: Any = None,
    transport_timeout_sec: Any = None,
    reserve_sec: Any = 0.0,
) -> Optional[float]:
    """Resolve a review slot's logical window without turning transport into cognition policy.

    A packet row (``retrieves`` false, ``review_execution.delivery_retrieves``) is ONE physical
    request, which ends at its dead-socket bound, so that bound is its settlement fallback. A
    retrieving row (an agent session, a native episode) sends many requests, each keeping its
    own socket bound; its window is only what is true: an explicit window, the owner deadline
    less the reserve, the task's finite execution window. ``None`` = none exists; a session
    then sends no ``maxSeconds``.
    """
    requested = explicit
    if explicit is None or (isinstance(explicit, str) and not explicit.strip()):
        requested = review_logical_fallback_timeout_sec()
    if not retrieves:
        return logical_operation_timeout_sec(
            requested,
            deadline_at=deadline_at,
            fallback=llm_transport_timeout_sec(transport_timeout_sec),
            reserve_sec=reserve_sec,
        )
    # ``inf`` is the "no window" fallback of the shared parser, returned as ``None``.
    window = logical_operation_timeout_sec(requested, deadline_at=deadline_at, fallback=math.inf,
                                           reserve_sec=reserve_sec)
    execution = task_execution_window_sec()
    if execution is not None:
        window = min(window, execution)
    return None if math.isinf(window) else window


def main_transport_timeout_sec(
    model: str, deadline_ts: Optional[float], *, reserve_sec: Optional[float] = None, use_local: Optional[bool] = None,
) -> float:
    """Main's transport projection lives beside the corresponding review policy. ``use_local``: the lane the send takes."""
    from ouroboros.provider_models import provider_for_model

    # Preserve the native Anthropic default while narrowing every route to an
    # owner deadline. Other routes use the shared dead-socket bound; local models
    # receive the same explicit bound their client already supports.
    explicit = 120 if provider_for_model(model, use_local=use_local) == "anthropic" else None
    # ``None`` is the low-level raw-deadline contract. The production round
    # dispatcher passes the finalization reserve explicitly; keeping this
    # default raw prevents admission from accepting a call and then shrinking
    # its transport to the 0.001-second floor unexpectedly.
    return transport_timeout_with_deadline(
        explicit, deadline_ts=deadline_ts,
        reserve_sec=0.0 if reserve_sec is None else reserve_sec,
    )


def review_transport_timeout(model: Any, explicit: Any = None, deadline_at: Any = None,
                             use_local: Optional[bool] = None) -> Optional[float]:
    """Resolve one review route's physical timeout without hiding an owner deadline."""
    from ouroboros.config import get_finalization_grace_sec
    from ouroboros.provider_models import provider_for_model

    provider = provider_for_model(model, use_local=use_local)
    deadline = str(deadline_at or "").strip()
    if explicit is None and provider == "anthropic" and not deadline:
        return None
    native = 120 if provider == "anthropic" else None
    return transport_timeout_with_deadline(
        explicit if explicit is not None else native,
        deadline_at=deadline or None,
        reserve_sec=get_finalization_grace_sec(),
    )


def deadline_expired(ctx) -> bool:
    """True when the task HAS a deadline and it has already passed.

    The distinction ``deadline_remaining_sec`` alone cannot make: it answers
    0.0 both for "no deadline" and for "the deadline is behind us", and
    collapsing them let an EXPIRED nanny hand a fresh run the absolute task
    ceiling.
    """
    meta = getattr(ctx, "task_metadata", {})
    meta = meta if isinstance(meta, dict) else {}
    if parse_deadline_ts(meta.get("deadline_at")) is None:
        return False
    return deadline_remaining_sec(ctx) <= 0


def accepted_stream_window() -> tuple[Optional[float], Optional[str]]:
    """Pure in-memory ``(remaining_sec, expired_reason)`` for an already-accepted HTTP stream.

    Reads ``_CALENDAR`` (``caller_deadline_ts``) and the active ``ModelWaitOwner``'s task
    calendar deadline and execution ceiling, ignoring ``_DISPATCH`` and ``_LOGICAL`` (so
    helper send windows and logical review/tool waits keep late-result custody intact).
    """
    from ouroboros.model_wait import _CALENDAR, current_model_wait

    best: Optional[tuple[float, str]] = None

    def narrow(sec: Optional[float], reason: str) -> None:
        nonlocal best
        if sec is None:
            return
        clamped = max(0.0, float(sec))
        if best is None or clamped < best[0]:
            best = (clamped, reason)

    owner = current_model_wait()
    if owner is not None and owner.closed:
        return 0.0, "task_ended"
    deadlines: list[Any] = list(_CALENDAR.get())
    if owner is not None:
        metadata = getattr(owner.tool_context, "task_metadata", None)
        if not isinstance(metadata, dict):
            metadata = owner.task.get("metadata") or {}
        contract = owner.task.get("task_contract") or {}
        deadlines.extend((owner.task.get("deadline_at"), metadata.get("deadline_at"), contract.get("deadline_at")))
        if owner.owner_control is None:
            narrow(owner.execution_window_remaining(), "absolute_ceiling")
    for bound in deadlines:
        if bound:
            narrow(seconds_until(bound), "deadline")
    if best is None:
        return None, None
    return best[0], (best[1] if best[0] <= 0.0 else None)


def review_deadline_reserve_exhausted(ctx: Any) -> Optional[dict]:
    """Non-None when the task's remaining calendar/execution window is inside ``FINALIZATION_GRACE_SEC``."""
    from ouroboros.config import get_finalization_grace_sec
    from ouroboros.model_wait import current_model_wait, explicit_execution_window_remaining

    owner = current_model_wait()
    meta = getattr(ctx, "task_metadata", None)
    contract = getattr(ctx, "task_contract", None)
    raw_cal = (
        (meta.get("deadline_at") if isinstance(meta, dict) else None)
        or (contract.get("deadline_at") if isinstance(contract, dict) else None)
        or (owner.task.get("deadline_at") if owner is not None else None)
    )
    cal = seconds_until(raw_cal) if raw_cal else None
    exe = explicit_execution_window_remaining(ctx)
    bounds = [val for val in (cal, exe) if val is not None]
    if not bounds:
        return None
    remaining = min(bounds)
    reserve = float(get_finalization_grace_sec())
    if remaining > reserve:
        return None
    return {"remaining_sec": round(max(0.0, remaining), 3), "reserve_sec": reserve}


def arm_stream_watchdog(close_fn: Any) -> tuple[list[str], Any, Optional[str]]:
    """Arm a context-preserving sync stream timer; returns ``(interrupted_reasons, cancel_all, initial_reason)``."""
    import contextvars
    import threading

    interrupted: list[str] = []
    timers: list[threading.Timer] = []
    ctx = contextvars.copy_context()
    remaining, reason = accepted_stream_window()

    def _arm(wait_sec: float) -> None:
        def _cut() -> None:
            rem, why = ctx.run(accepted_stream_window)
            if not why and rem is not None and rem > 0:
                _arm(rem)
                return
            interrupted.append(why or "deadline")
            with contextlib.suppress(BaseException):
                close_fn()
        t = threading.Timer(max(0.001, wait_sec), _cut)
        t.daemon = True
        timers.append(t)
        t.start()

    if remaining is not None and not reason:
        _arm(remaining)
    return interrupted, (lambda: [t.cancel() for t in timers]), reason


async def next_stream_chunk_async(aiter: Any) -> tuple[bool, bytes]:
    """Read one async byte chunk under ``accepted_stream_window`` without cancelling on paused logical clocks."""
    import asyncio
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    remaining, reason = accepted_stream_window()
    if reason:
        raise PhysicalDispatchInterrupted(reason)
    if remaining is None:
        try:
            chunk = await aiter.__anext__()
        except StopAsyncIteration:
            return False, b""
    else:
        fut = asyncio.ensure_future(aiter.__anext__())
        try:
            while True:
                done_set, _ = await asyncio.wait({fut}, timeout=max(0.001, remaining))
                if done_set:
                    break
                remaining, reason = accepted_stream_window()
                if reason:
                    raise PhysicalDispatchInterrupted(reason)
                if remaining is None:
                    await asyncio.wait({fut})
                    break
            try:
                chunk = fut.result()
            except StopAsyncIteration:
                return False, b""
        except BaseException:
            if not fut.done():
                fut.cancel()
                with contextlib.suppress(BaseException):
                    await fut
            raise
    _rem, reason = accepted_stream_window()
    if reason:
        raise PhysicalDispatchInterrupted(reason)
    return True, chunk
