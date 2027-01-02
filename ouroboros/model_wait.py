"""Task-local model waits and role overrides. The task keeps its worker, writer lane, mailbox
and durable result. Resumed calls use LLMClient and its ledger. Auto rotation precedes configured
routes and the owner (a held primary can wait first). ResourceDeferral binds the question to the
refused send. Nothing sleeps to a reset. Inline Presence never waits for resources or the owner.

It also owns the one execution clock (#939) every finite execution bound reads:
the narrower of the global ceiling and a task's API/CLI ``execution_timeout_sec``
(``config.resolve_task_execution_timeout_sec``). Queue before the first dispatch,
the confirmed quota-wait union, budget/owner Pause and model sleep are excluded
(warm sleep live via ``TaskModelWait.sleep_started_monotonic``; a cold sleep and a
bounded task's exact Resume from grant to consumption via ``sleep_exclusion_since``);
tools and their result waits count, and calendar deadlines never move. A
continuation that preserves the original start already spans earlier attempts;
only a fresh-start successor carries their total as ``_execution_consumed_sec``,
decided once where assignment and the worker choose the origin
(``settle_execution_carry``). Recovery keeps confirmed quota facts newer than
its checkpoint (``fold_running_clock``), and only the author's own wait owner
moves the supervisor's RUNNING clock.
"""

from __future__ import annotations

import concurrent.futures, contextlib, contextvars, copy, functools, inspect, logging, math, pathlib, threading, time, uuid, weakref
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Iterator

from ouroboros.usage_accounting import (BillingAuthorityUnavailable, ControlAuthorityUnavailable,
                                       POSITIVE_PHYSICAL_ATTEMPT_STATES, current_usage_scope)
from ouroboros.reply_wait import ReplyWait
from ouroboros.task_store import patch_handoff, put_handoffs
from ouroboros.utils import utc_now_iso
# A granted same-request repeat yielded to unread owner words: the round start drains and rebuilds (``loop_llm_call``).
OWNER_WORDS_WAITING = "owner_words_waiting"
_SWITCH_PUBLISH_HOOK: contextvars.ContextVar[tuple[str, str, Callable[[dict], None]] | None] = contextvars.ContextVar("switch_publish_hook", default=None)
class ModelWaitInterrupted(RuntimeError):
    """A live model wait ended on the task's existing control/deadline rail."""
    code = "model_operation_interrupted"

    def __init__(self, reason: str, *, role: str = "", cause: Exception | None = None):
        super().__init__(f"Model wait interrupted: {reason}")
        self.control_reason = reason
        self.model_role = role
        self.previous_error = cause
        if cause is not None:
            for name in ("physical_attempt_capture", "ledger_attempt_ids", "model_result", "usage",
                         "model_role_route", "operation_id", "route", "stream_incomplete", "stream_rejected"):
                if hasattr(cause, name):
                    setattr(self, name, getattr(cause, name))


def pause_control_kind(error: BaseException | None) -> str:
    """A typed owner or control-authority park can keep a cut tool batch; a Stop cannot. A raw dispatch interruption
    reads as its typed form; an unreadable billing authority parks like an unreadable fence, a refused one ends."""
    if isinstance(error, ControlAuthorityUnavailable) or (
            isinstance(error, BillingAuthorityUnavailable) and error.kind == "unreadable"):
        return "authority"
    reason = str(getattr(error, "control_reason", "") or "") if getattr(error, "code", "") == ModelWaitInterrupted.code else ""
    if reason.partition(":")[0] in {"owner_pause_authority_unreadable", "owner_launch_authority_unavailable"}:
        return "authority"
    return "owner" if reason == "owner_pause" else ""


def propagate_model_control(error: Exception, *, role: str = "") -> None:
    """One typed host interruption, whether raised by the live wait or transport."""
    if isinstance(error, ModelWaitInterrupted): raise error
    if isinstance(cause := getattr(error, "__cause__", None), ModelWaitInterrupted):
        if getattr(cause, "physical_attempt_capture", None) is None and getattr(error, "physical_attempt_capture", None) is not None: cause.physical_attempt_capture = error.physical_attempt_capture
        raise cause
    if getattr(error, "code", "") == "model_operation_interrupted" and getattr(error, "control_reason", ""):
        raise ModelWaitInterrupted(error.control_reason, role=getattr(error, "model_role", "") or role, cause=error) from error


def typed_model_control(error: Any) -> Any:
    """``error`` as the loop's one typed host interruption when it carries one (``propagate_model_control``)."""
    try:
        propagate_model_control(error)
    except ModelWaitInterrupted as typed:
        return typed
    return error


def model_wait_reason(error: Exception, *, caller_reason: bool = True) -> str:
    """Wait admission: ``caller_reason=False`` reads transport codes only.

    A typed mixed pool means auth plus quota, excluding unknown readiness, disabled accounts and incompatibility.
    A generic pool needs a reported date to wait as unavailable; that date proves neither quota nor how long access is blocked.
    """
    from ouroboros.route_health import API_KEY_WAIT_REASONS

    authored = getattr(error, "task_resource_wait_reason", "")
    if authored in API_KEY_WAIT_REASONS or (caller_reason and authored in {"auth", "quota"}):
        return authored  # an attempt-bound API refusal also counts as a transport reason
    code = getattr(error, "code", "")
    if code in {"auth_required", "subscription_window_exhausted"}:
        return "auth" if code == "auth_required" else "quota"
    if (getattr(error, "kimi_code_refusal", None) or (None,))[0] == "subscription_window_exhausted":
        return "quota"
    if code == "connection_unavailable":  # the route's connection is gone or disabled: typed, $0, owner's call
        return "connection_unavailable"
    problem = getattr(error, "problem", None)
    context = problem.get("context") if isinstance(problem, dict) else None
    if code == "credential_pool_exhausted" and isinstance(context, dict):
        if context.get("poolCause") == "quota":
            return "quota"
        if context.get("poolCause") == "mixed":
            return "auth_quota"
    if code == "credential_pool_exhausted" and str(getattr(error, "reset_at", "") or "").strip():
        return "unavailable"
    return ""


def owner_wait_allowed(waiter: Any, transport_reason: str, *, caller_reason: str = "") -> bool:
    """Whether this refusal may open the owner's account-selection wait.

    Direct Presence turns and bounded program returns never open it. Work acting
    for a Place keeps the ordinary wait for auth, a lost connection, mixed or
    dated pools. Even a caller-only quota reason bars a Place wait; it stays
    separate from transport evidence for subscription Continue.
    """
    from ouroboros.route_health import API_KEY_BILLING

    return bool(getattr(waiter, "waits_allowed", False) and (
        (transport_reason or caller_reason) not in {"quota", API_KEY_BILLING} or not getattr(waiter, "place_bound", False)))


def deferred_owner_wait_allowed(waiter: Any, fact: dict) -> bool:
    return owner_wait_allowed(waiter, fact.get("transport_reason", ""), caller_reason=fact.get("reason", ""))


class RoundQuotaAttempt:
    """An unfinished send invalidates the round; a proven local Max rejection adds no quota attempt."""

    def __init__(self, usage, attempt, round_idx):
        previous = usage.get("_quota_round") or {}
        same = previous.get("attempt") == attempt and previous.get("round") == round_idx
        self.previous_ids = () if not same else (
            previous.get("attempt_ids") if type(previous.get("attempt")) is type(previous.get("round")) is int else None)
        self.seen = set()
        self.record = {"attempt": attempt, "round": round_idx, "attempt_ids": None}
        usage["_quota_round"] = self.record

    def refused(self, error, prior_id):
        from ouroboros.llm_attempt import released_local_max_refusal
        ids = getattr(error, "unstarted_quota_attempt_ids", None)
        last_id = getattr(getattr(error, "physical_attempt_capture", None), "attempt_id", None)
        if (self.previous_ids is not None and ids and last_id == ids[-1] and prior_id not in ids
                and set(self.previous_ids).isdisjoint(ids)
                and self.seen.issubset(ids) and set(getattr(error, "ledger_attempt_ids", ()) or ()).issubset(ids)
                and not getattr(error, "route_caution_used", None)):
            self.record["attempt_ids"] = (*self.previous_ids, *ids)
        elif released_local_max_refusal(error, prior_id, self.seen):
            self.record["attempt_ids"] = self.previous_ids


@dataclass
class PreparedModelCall:
    """One caller-reprepared send and its existing Main fit authority."""

    kwargs: dict
    physical_context: Any
    candidate_predicate: Any
    routing_scope: Callable[[], Any] = contextlib.nullcontext


@contextlib.contextmanager
def prepared_call_scope(preparation: dict | PreparedModelCall) -> Iterator[dict]:
    if isinstance(preparation, PreparedModelCall):
        from ouroboros.usage_accounting import bind_physical_attempt_context

        with bind_physical_attempt_context(preparation.physical_context, preparation.candidate_predicate), preparation.routing_scope():
            yield preparation.kwargs
    else:
        yield preparation


@dataclass
class _QuotaClock:
    """Union duration, not the sum of concurrent waits."""

    active: set[str] = field(default_factory=set)
    started: float | None = None
    elapsed: float = 0.0

    def enter(self, wait_id: str, now: float) -> None:
        if not self.active:
            self.started = now
        self.active.add(wait_id)

    def leave(self, wait_id: str, now: float) -> None:
        if wait_id not in self.active:
            return
        self.active.remove(wait_id)
        if not self.active and self.started is not None:
            self.elapsed += max(0.0, now - self.started)
            self.started = None

    def duration(self, now: float) -> float:
        return self.elapsed + (max(0.0, now - self.started) if self.started is not None else 0.0)


def quota_waited_seconds(meta: dict, now: float) -> float:
    """Read one union-clock snapshot, never sum the parallel waiting rows."""
    clock = meta.get("model_wait_quota_clock") or {}
    try:
        elapsed = float(clock.get("elapsed_sec") or 0.0)
        observed = float(clock.get("observed_at") or now)
        if not math.isfinite(elapsed) or not math.isfinite(observed):
            return 0.0
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, elapsed) + (max(0.0, now - observed) if clock.get("active") is True else 0.0)


def budget_paused_seconds(meta: dict) -> float:
    """The ONE budget-paused carrier (#1196), read from a RUNNING row, a resume
    handoff or a pause row alike: wall time a task spent PAUSED, which is not
    execution and is NOT part of the quota union (that clock stays its own)."""
    try:
        paused = float(meta.get("budget_paused_sec") or meta.get("paused_duration_sec") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, paused) if math.isfinite(paused) else 0.0


def execution_elapsed_seconds(meta: dict, now: float) -> float:
    """Execution time of one task: the carried pre-origin offset plus wall clock
    minus the quota-wait union minus the separate budget-paused interval.
    ``started_at`` is never moved, so every finite-lifetime consumer (supervisor
    timeouts, owner stop, the exact-pause grant, the live wait controls)
    subtracts the same carriers and adds the same offset."""
    offset = execution_consumed_seconds(meta)
    try:
        started = float(meta.get("started_at") or 0.0)
    except (TypeError, ValueError):
        return offset
    if started <= 0 or not math.isfinite(started):
        return offset
    sleeping = meta.get("sleep_parked_at")  # a warm sleep or owner Pause (worker_owner_wait)
    return offset + max(0.0, now - started - quota_waited_seconds(meta, now) - budget_paused_seconds(meta)
                        - (max(0.0, now - float(sleeping)) if isinstance(sleeping, (int, float)) else 0.0))


def execution_consumed_seconds(meta: dict) -> float:
    """Execution spent BEFORE this clock's origin (#939), never queue time.

    A fresh-origin successor or a pre-body Pause carries one (``settle_execution_carry``);
    a preserved original start already spans
    every earlier attempt, so its offset never grows. Reads a RUNNING row's
    ``task`` or a task row itself.
    """
    task = meta.get("task") if isinstance(meta.get("task"), dict) else meta
    try:
        value = float(task.get("_execution_consumed_sec") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, value) if math.isfinite(value) else 0.0


def closed_execution_total(meta: dict, now: float | None = None) -> float:
    """An ended attempt's total execution (#939) from its RUNNING row. A quota wait
    still open at the last observation stops there, never extended further:
    the raw clock facts are read, never a reader's derived ``execution_sec``."""
    clock = meta.get("model_wait_quota_clock")
    closed = {**meta, "model_wait_quota_clock": {**clock, "active": False}} if isinstance(clock, dict) else meta
    return execution_elapsed_seconds(closed, time.time() if now is None else now)


def stamp_execution_handoff(successor: dict, meta: dict | None, now: float | None = None) -> None:
    """Record an ended attempt's total execution on its successor (#939).

    At assignment, ``settle_execution_carry`` keeps this total: a preserved
    origin excludes the intervening queue via the existing paused carrier;
    a fresh origin carries the total as an offset (``closed_execution_total``).
    """
    from ouroboros.runtime_limits import explicit_execution_timeout_sec

    successor.pop("_execution_handoff_sec", None)
    if explicit_execution_timeout_sec(successor) is None or not isinstance(meta, dict) or not meta:
        return
    successor["_execution_handoff_sec"] = closed_execution_total(meta, now)


# The result-row fact a budgeted task's terminal writer leaves for the work's next Continue
# (``owner_continue.execution_carry``): ``{"sec": closed total, "attempt": the attempt it closed}``,
# ``attempt`` 0 when written at admission, before any attempt of this id (``execution_opening``). It holds only while it
# names the row's last started attempt (``task_attempt``): a later start that never closed is
# unknown, never this older total.
EXECUTION_CLOSE_KEY = "execution_consumed"


def execution_close(task: dict, meta: dict | None, now: float | None = None) -> dict:
    """``{EXECUTION_CLOSE_KEY: ...}`` for an ending attempt of a budgeted task, else ``{}``."""
    from ouroboros.runtime_limits import resolve_task_execution_timeout_sec
    from ouroboros.terminal_time import captured_task_attempt

    if not isinstance(meta, dict) or not meta:
        return {}
    effective = {**(meta.get("task") if isinstance(meta.get("task"), dict) else {}), **task}
    if not effective.get("_execution_owner") and isinstance(effective.get("execution_owner"), dict) and effective["execution_owner"]:
        effective["_execution_owner"] = effective["execution_owner"]
    if resolve_task_execution_timeout_sec(effective) is None:
        return {}
    attempt = captured_task_attempt(effective, meta.get("attempt"))
    if attempt is None:
        return {}
    return {EXECUTION_CLOSE_KEY: {"sec": closed_execution_total(meta, now), "attempt": attempt}}


def execution_opening(task: dict, consumed: float = 0.0) -> dict:
    """The attempt-0 close a budgeted row is admitted with, else ``{}``: what ran before any attempt of this id
    (nothing at the task door, the carried total for a Continue's successor). Every start stamps ``task_attempt``
    of at least 1, so it answers only for a row that never started."""
    from ouroboros.runtime_limits import explicit_execution_timeout_sec

    return {EXECUTION_CLOSE_KEY: {"sec": float(consumed), "attempt": 0}} if explicit_execution_timeout_sec(task) else {}


def record_execution_close(drive_root: Any, task_id: str, task: dict, meta: dict | None) -> None:
    """Write ``execution_close`` onto the task's EXISTING result before its RUNNING row is released.

    Never creates a row; a failed write leaves the total unknown to Continue, never a new quota."""
    fields = execution_close(task, meta)
    if not fields or not task_id:
        return
    from ouroboros.task_result_schema import require_writable_task_result_schema, stamp_task_result_schema
    from ouroboros.task_store import patch_document

    def update(current: dict) -> dict | None:
        if not current:
            return None
        require_writable_task_result_schema(current)
        return stamp_task_result_schema({**current, **fields})

    try:
        patch_document(pathlib.Path(task.get("budget_drive_root") or drive_root), str(task_id), update)
    except Exception:
        logging.getLogger(__name__).warning("Execution total of %s not recorded; its Continue reads it as unknown",
                                            task_id, exc_info=True)


def native_sleep_started_at(handoff: Any) -> float | None:
    """The selected native sleep's recorded open start; absent/invalid is unknown."""
    started = handoff.get("sleep_started_at") if isinstance(handoff, dict) and handoff.get("reason") == "sleep" else None
    return float(started) if (isinstance(started, (int, float)) and not isinstance(started, bool)
                             and math.isfinite(started) and started > 0) else None


def settle_execution_carry(task: dict, *, origin_preserved: bool, now: float | None = None) -> float:
    """Settle the ended total once at handoff, excluding queued time for #939."""
    handoff = task.pop("_execution_handoff_sec", None)
    if handoff is not None:
        total = execution_consumed_seconds({"_execution_consumed_sec": handoff})
        if not origin_preserved:
            task["_execution_consumed_sec"] = total
        else:
            from ouroboros.runtime_limits import explicit_execution_timeout_sec

            if explicit_execution_timeout_sec(task) is not None:
                key = next(key for key in ("_owner_wait_resume", "_budget_pause_resume", "_working_recovery")
                           if task.get(key))
                resume = dict(task[key])
                # A returning native sleep already owns the interval across stop/boot;
                # it cannot also become a closed queue exclusion at this assignment.
                sleeping = native_sleep_started_at(resume) if key == "_owner_wait_resume" else None
                queued = max(0.0, execution_elapsed_seconds(
                    {**resume, "task": task, "sleep_parked_at": sleeping}, time.time() if now is None else now) - total)
                resume["budget_paused_sec"] = budget_paused_seconds(resume) + queued
                task[key] = resume
    return execution_consumed_seconds(task)


def fold_running_clock(task: dict, meta: dict) -> None:
    """Keep exclusions confirmed after the saved checkpoint (#939).

    A working-recovery handoff carries the cognition checkpoint's clock; the
    supervisor's RUNNING row may hold a newer confirmed quota revision or paused
    carrier of the SAME clock (same attempt, or the same preserved origin).
    The newer fact wins, closed at its own observation; nothing is inferred.
    """
    handoff = task.get("_working_recovery")
    if not isinstance(handoff, dict) or not isinstance(meta, dict):
        return
    attempt = int(meta.get("attempt") or (meta.get("task") or {}).get("_attempt") or 1)
    try:
        same_origin = float(handoff.get("started_at") or 0.0) == float(meta.get("started_at") or -1.0)
    except (TypeError, ValueError):
        same_origin = False
    if int(handoff.get("from_attempt") or 0) != attempt and not same_origin:
        return
    clock, saved = meta.get("model_wait_quota_clock"), handoff.get("model_wait_quota_clock") or {}
    if isinstance(clock, dict) and int(clock.get("revision") or 0) > int(saved.get("revision") or 0):
        handoff["model_wait_quota_clock"] = {**clock, "active": False}
    if budget_paused_seconds({"budget_paused_sec": meta.get("budget_paused_sec")}) > budget_paused_seconds(handoff):
        handoff["budget_paused_sec"] = budget_paused_seconds({"budget_paused_sec": meta.get("budget_paused_sec")})


def adopt_handoff_clock(model_state: dict, handoff: Any) -> dict:
    """The worker side of ``fold_running_clock``: on a preserved origin, the handoff's newer
    folded facts outrank the checkpoint's own; a fresh origin keeps the checkpoint reset."""
    if not isinstance(handoff, dict) or not handoff.get("started_at"):
        return model_state
    state, newer = dict(model_state), handoff.get("model_wait_quota_clock")
    if isinstance(newer, dict) and int(newer.get("revision") or 0) > int((state.get("quota_clock") or {}).get("revision") or 0):
        state["quota_clock"] = dict(newer)
    if budget_paused_seconds(handoff) > budget_paused_seconds({"budget_paused_sec": state.get("budget_paused_sec")}):
        state["budget_paused_sec"] = budget_paused_seconds(handoff)
    return state


def explicit_execution_window_remaining(ctx: Any) -> float | None:
    """The remaining window only when the task carries an explicit execution budget, so
    pacing, finalize and tool clamps never invent one from the global ceiling alone."""
    from ouroboros.config import explicit_execution_timeout_sec

    meta = getattr(ctx, "task_metadata", None)
    if not isinstance(meta, dict) or explicit_execution_timeout_sec(meta) is None:
        return None
    return execution_window_remaining_for_context(ctx)


def execution_window_remaining_for_context(ctx: Any) -> float | None:
    """Remaining execution window: the bound live owner's clock, else the same
    arithmetic over the context's original start and carriers. ``None`` = no bound."""
    owner = getattr(ctx, "model_wait_context", None) or current_model_wait()
    if owner is not None and owner.task_id == str(getattr(ctx, "task_id", "") or ""):
        return owner.execution_window_remaining()
    from ouroboros.config import resolve_task_execution_timeout_sec

    meta = getattr(ctx, "task_metadata", None)
    meta = meta if isinstance(meta, dict) else {}
    ceiling = resolve_task_execution_timeout_sec(meta)
    if ceiling is None:
        return None
    paused = getattr(ctx, "_budget_paused_sec", None)
    if paused is None:
        paused = budget_paused_seconds(getattr(ctx, "budget_pause_resume", None) or {})
    elapsed = execution_elapsed_seconds({**meta, "started_at": getattr(ctx, "task_started_at", None),
                                         "budget_paused_sec": paused}, time.time())
    return max(0.0, ceiling - elapsed)


_CURRENT: contextvars.ContextVar[TaskModelWait | None] = contextvars.ContextVar(
    "ouroboros_model_wait", default=None)
_STRICT_CONTROL_PROBE = contextvars.ContextVar("strict_presend_control_probe", default=None)


def control_probe_requires_current() -> bool:
    """Only an unsent admission needs a temporary control-read gap to reach its wait owner."""
    return _STRICT_CONTROL_PROBE.get() is True


def control_probe_active() -> bool:
    return _STRICT_CONTROL_PROBE.get() is not None
_REPREPARE: contextvars.ContextVar[dict[str, tuple[Callable, bool, bool, Callable | None]] | None] = contextvars.ContextVar(
    "ouroboros_model_wait_reprepare", default=None)
_CALENDAR: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "ouroboros_model_wait_calendar", default=())
_LOGICAL: contextvars.ContextVar[tuple[tuple[float, str], ...]] = contextvars.ContextVar(
    "ouroboros_model_wait_logical", default=())
# A helper's send window: it refuses sends like a calendar bound, never the wait for an operation it admitted.
_DISPATCH: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "ouroboros_model_wait_dispatch", default=())
# The Stop and the time limit a call's caller set, for what its preparation asks an engine before a send exists.
CALLER_BOUNDS: contextvars.ContextVar[dict] = contextvars.ContextVar("ouroboros_model_wait_caller_bounds", default={})
# One call's own scope, like its physical capture: never copied into a helper's context.
_DEFERRED: contextvars.ContextVar[tuple["ResourceDeferral", ...]] = contextvars.ContextVar(
    "ouroboros_model_wait_deferred", default=())
# What one waitable call keeps from before a wait for after it, when no turn's usage does (``llm_substitution``).
WAITED_CALL: contextvars.ContextVar[dict | None] = contextvars.ContextVar("ouroboros_waited_call", default=None)


def copy_wait_context() -> contextvars.Context:
    """Carry wait ownership into an otherwise isolated worker's existing scope.

    Copying every ContextVar also transfers a previous physical capture and
    the parent's Main fit authority. Those belong to their original call.
    """
    from ouroboros.settings_integrity import copy_task_settings_context

    copied = contextvars.Context()
    copy_task_settings_context(copied)
    for variable in (_CURRENT, _REPREPARE, _CALENDAR, _DISPATCH, _LOGICAL):
        copied.run(variable.set, variable.get())
    return copied


def independent_turn_context() -> contextvars.Context:
    """The context an initiated independent turn starts from (#1536).

    Like ``copy_wait_context`` it starts empty: the initiating call's physical capture,
    usage scope, send clock, tool-result slot and billing frame stay with that call.
    Settings and explicit calendar deadlines carry; the initiating operation's own
    execution deadline, wait owner and re-preparation callbacks do not: the new turn's
    task frame installs its own controls, and a tool's call bound is not its lifetime.
    """
    from ouroboros.settings_integrity import copy_task_settings_context

    copied = contextvars.Context()
    copy_task_settings_context(copied)
    copied.run(_CALENDAR.set, _CALENDAR.get())
    return copied


@contextlib.contextmanager
def execution_deadline_scope(deadline: float, *, review_slot_id: str | None = None) -> Iterator[None]:
    """The inner waiter and its existing caller share one execution deadline."""
    scope = current_usage_scope()
    slot = review_slot_id if review_slot_id is not None else str(getattr(scope, "review_slot_id", "") or "")
    token = _LOGICAL.set((*_LOGICAL.get(), (deadline, slot)))
    try:
        yield
    finally:
        _LOGICAL.reset(token)


@contextlib.contextmanager
def calendar_scope(deadline_at: str, *, dispatch_only: bool = False) -> Iterator[None]:
    """Carry a narrower explicit caller deadline through its helper threads; ``dispatch_only`` marks a send window."""
    variable = _DISPATCH if dispatch_only else _CALENDAR
    token = variable.set((*variable.get(), deadline_at) if deadline_at else variable.get())
    try:
        yield
    finally:
        variable.reset(token)


@contextlib.contextmanager
def accepted_operation_scope() -> Iterator[None]:
    """Await an operation already admitted: every control still applies except the send windows that admitted it."""
    token = _DISPATCH.set(())
    try:
        yield
    finally:
        _DISPATCH.reset(token)


def dispatch_deadline_remaining_sec() -> float | None:
    """Read inherited calendar, send-window and quota-adjusted execution bounds, without a floor."""
    from ouroboros.deadline_utils import seconds_until

    remaining = [value for bound in (*_CALENDAR.get(), *_DISPATCH.get())
                 if (value := seconds_until(bound)) is not None]
    remaining.extend(max(0.0, deadline - monotonic_now(slot))
                     for deadline, slot in _LOGICAL.get())
    return min(remaining) if remaining else None


def owner_control_reason() -> str | None:
    """What refuses a send here beyond every window a caller imposed (its calendar, send and execution scopes):
    the owner's Stop, Pause and finalize request, its task's deadline and ceiling. Unreadable controls raise."""
    from ouroboros.owner_pause import model_handed_off

    tokens = [(variable, variable.set(())) for variable in (_CALENDAR, _DISPATCH, _LOGICAL)]
    try:
        return dispatch_control_reason(current_model_wait(), handed_off=model_handed_off())
    finally:
        for variable, token in reversed(tokens):
            variable.reset(token)


class ResourceDeferral:
    """Retain a refusal for the round's remaining routes or as evidence of a denied wait.

    After the walk the retained call owns the question; catalog checks do not generate.
    """

    def __init__(self, role: str, *, defer_allowed: bool = True):
        self.role, self.defer_allowed = role, defer_allowed
        self.defer_key_limit = defer_allowed
        self.fact: dict = {}
        self._retained: tuple | None = None
        self.after_wait = False  # a subsequent refusal belongs to the send that followed an in-call wait

    def retain(self, receiver: Any, error: Exception, values: dict) -> None:
        binding = (_REPREPARE.get() or {}).get(self.role)
        self._retained = (receiver, error, values, bool(binding and binding[2]))
        self.fact = {"reason": model_wait_reason(error), "role": self.role, "model": str(values.get("model") or ""),
                     "transport_reason": model_wait_reason(error, caller_reason=False),
                     "physical_attempt_id": getattr(getattr(error, "physical_attempt_capture", None), "attempt_id", None),
                     "reset_at": str(getattr(error, "reset_at", "") or ""),
                     "account_rotation": copy.deepcopy(getattr(error, "account_rotation", None))}

    def ask_owner(self, context: "TaskModelWait") -> dict:
        receiver, error, values, wakes = self._retained
        with context.register_reprepare(self.role, lambda kwargs: kwargs, owner_model_wake=wakes):
            return context.wait(receiver, error, values, after_fallback_walk=True)

    def terminal(self, *, fallbacks_tried: list, owner_wait: str) -> dict:
        """The typed temporary non-success when no route recovered it and no owner wait follows."""
        return {**self.fact, "fallbacks_tried": list(fallbacks_tried), "owner_wait": owner_wait, "temporary": True}


def _deferral(role: str) -> ResourceDeferral | None:
    return next((item for item in reversed(_DEFERRED.get()) if item.role == role), None)


def read_waits(root: Any, task_id: str) -> dict:
    from ouroboros.task_results import load_task_result
    return (load_task_result(root, task_id, strict=True) or {}).get("model_waits", {})


def mutate_wait(root: Any, task_id: str, wait_id: str, transform: Callable) -> dict:
    """Mutate one wait row of the task's ``model_waits`` projection (a row write, never the body)."""
    result: dict = {}

    def update(previous):
        if previous is not None and not isinstance(previous, dict):
            raise ValueError("model wait projection is malformed")
        next_row = transform(copy.deepcopy(previous))
        result.update(previous or {} if next_row is None else next_row)
        return next_row

    try:
        patch_handoff(pathlib.Path(root), task_id, "model_waits", wait_id, update)
    except LookupError as exc:
        raise ValueError("model wait requires its lifecycle owner's task result") from exc
    return result


def mutate_live_wait(owner: "TaskModelWait", wait_id: str, transform: Callable) -> dict:
    """Use the live owner's existing rows, retaining the wait loop's row identity."""
    with owner.lock:
        previous = owner.waits.get(wait_id)
        value = transform(copy.deepcopy(previous))
        if value is not None:
            row = owner.waits.setdefault(wait_id, {})
            row.clear()
            row.update(value)
        return copy.deepcopy(owner.waits.get(wait_id) or {})


class TaskModelWait:
    """One live task's shared wait controls; copied contexts share this object."""

    def __init__(self, *, task: dict, drive_root: Any, event_queue: Any,
                 worker_slot_held: bool, row_mutator: Callable | None = None,
                 rows_reader: Callable | None = None, owner_control: Callable | None = None):
        from ouroboros.platform_layer import process_start_time
        import os

        self.task = task
        self.drive_root = drive_root
        metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
        self.canonical_root = task.get("budget_drive_root") or metadata.get("budget_drive_root") or drive_root
        self.task_id = str(task.get("id") or "")
        self.attempt = int(task.get("_attempt") or 1)
        self.event_queue = event_queue
        self.worker_slot_held = worker_slot_held
        self.row_mutator, self.rows_reader, self.owner_control = row_mutator, rows_reader, owner_control
        self.owner_id = str(task.get("model_wait_owner_id") or "")
        self._tool_context = None
        self.lock = threading.RLock()
        self.clock_lock = threading.Lock()  # quota arithmetic only, inside ``lock``: a clock read awaits no row write
        self.closed = False
        self.answer_consumer_id = uuid.uuid4().hex
        self.answer_consumer_bound = False
        self.answer_owner_birth = process_start_time(os.getpid())  # outside the dispatch/launch locks
        self.overrides: dict[str, dict] = {}
        self.recipients: dict[str, dict] = {}  # a switch's server recipient the owner consented to, this work only
        self._override_revisions: dict[str, int] = {}
        self.waits: dict[str, dict] = {}
        self.clocks: dict[str, _QuotaClock] = {"": _QuotaClock()}
        self.started_monotonic = time.monotonic()
        # The SAME budget-paused carrier the queue puts on the RUNNING row
        # (#1196): a resumed task's finite lifetime excludes the paused wall
        # time while its original start stays where it was.
        self.budget_paused_sec = budget_paused_seconds(
            task.get("_budget_pause_resume") if isinstance(task.get("_budget_pause_resume"), dict) else {})
        self.revision = 0
        self.auto_continue: dict[str, bool] = {}
        self.seen_controls: set[str] = set()
        self.mailbox_stamp = None
        resume = task.get("_budget_pause_resume") or {}
        sleep_since = resume.get("sleep_exclusion_since") or native_sleep_started_at(task.get("_owner_wait_resume"))
        self.sleep_started_monotonic: float | None = (
            time.monotonic() - max(0.0, time.time() - float(sleep_since)) if sleep_since else None)
        # Public facts every new row of this owner carries (a review operation
        # names its exact controller); the waiting slot is stamped per row.
        self.row_facts: dict[str, dict] = {}
        self.reply_wait = ReplyWait(self)  # what the chat that asked was told of this work's waits, an outage's too

    def _set_tool_context(self, value: Any) -> None:
        self._tool_context = value
        if value is not None:
            try: value._owning_model_wait = weakref.ref(self)
            except Exception: pass

    tool_context = property(lambda self: self._tool_context, _set_tool_context)

    @property
    def waits_allowed(self) -> bool:
        """Whether this work has an owner-facing wait surface at all.

        Direct and moved Presence turns and bounded program returns do not; the
        reason-specific Place quota rule lives in ``owner_wait_allowed``.
        """
        from ouroboros.task_carrier import owner_wait_surface
        return owner_wait_surface(self.task)

    @property
    def place_bound(self) -> bool:
        """Whether this work acts for a Place, not the owner's own related work."""
        from ouroboros.dialogue_provenance import presence_task_binding

        return presence_task_binding(self.task) is not None

    def mutate_row(self, wait_id: str, transform: Callable) -> dict:
        if self.row_mutator is not None:
            return self.row_mutator(wait_id, transform)
        return mutate_wait(self.canonical_root, self.task_id, wait_id, transform)

    def read_rows(self) -> dict:
        return self.rows_reader() if self.rows_reader is not None else read_waits(self.canonical_root, self.task_id)

    def snapshot(self) -> dict:
        """Content-free live projection; internal controls never become UI state."""
        with self.lock:
            return {"model_wait_owner_id": self.owner_id,
                    **({"chat_id": self.task.get("chat_id")} if self.owner_id else {}), "model_waits": {
                key: {k: copy.deepcopy(v) for k, v in row.items() if not k.startswith("_")}
                for key, row in self.waits.items()}}

    def executed_seconds(self, *, now: float | None = None) -> float:
        """Live execution time: the carried pre-origin offset plus elapsed minus the
        quota union minus budget pause, minus a warm sleep or owner Pause
        (``model_sleep`` folds it into the paused carrier when the task runs again,
        so it is never subtracted twice)."""
        stamp = time.monotonic() if now is None else now
        sleeping = self.sleep_started_monotonic
        return execution_consumed_seconds(self.task) + max(
            0.0, stamp - self.started_monotonic - self.paused_seconds(now=stamp) - self.budget_paused_sec
            - (max(0.0, stamp - sleeping) if sleeping is not None else 0.0))

    def execution_window_remaining(self) -> float | None:
        """A custom live owner supplies its own clock and a task without an execution
        bound has none; None invents no deadline, and 0.0 means the window is spent."""
        if self.owner_control is not None:
            return None
        from ouroboros.config import resolve_task_execution_timeout_sec
        ceiling = resolve_task_execution_timeout_sec(self.task)
        if ceiling is None:
            return None
        return max(0.0, ceiling - self.executed_seconds())

    def quota_clock_snapshot(self) -> dict:
        """The same task-wide clock fact for live publication and continuation."""
        with self.lock:
            clock = self.clocks[""]
            return {"revision": self.revision, "elapsed_sec": clock.duration(time.monotonic()),
                    "observed_at": time.time(), "active": bool(clock.active)}

    def continuation_state(self) -> dict:
        """Keep completed-call choices, accrued quota time and the paused carrier.

        The budget-paused interval (#1196) rides EVERY same-ID continuation, not
        only a budget one: a task that was paused and later parks in an owner
        wait must resume on the same execution clock, or its planned restart
        would count the paused wall time as execution and shrink the finite
        lifetime it already spent (F5). Live waiters are never carried.
        """
        with self.lock:
            from ouroboros.compatible_profiles import serialize_waiter_exclusions
            return {"overrides": copy.deepcopy(self.overrides), "recipients": copy.deepcopy(self.recipients),
                    "auto_continue": dict(self.auto_continue), "budget_paused_sec": self.budget_paused_sec,
                    "quota_clock": {**self.quota_clock_snapshot(), "active": False},
                    **({"carried_excluded_pins": cep} if (cep := serialize_waiter_exclusions(self)) else {})}

    def restore_continuation(self, saved: dict, *, started_at: float | None,
                             budget_paused_sec: float | None = None) -> None:
        """Rebind one fresh task owner before Runtime context or new model work.

        ``started_at`` is the ORIGINAL start, so the restored wall clock also
        spans any budget pause; ``budget_paused_sec`` carries that interval
        separately (#1196) and is subtracted by every finite-lifetime read.
        ``None`` keeps whatever the task row already supplied.
        """
        from ouroboros.compatible_profiles import restore_waiter_exclusions
        from ouroboros.deployment_policy import managed_model_roles
        with self.lock:
            # A deployment's checker route is its policy's: a switch saved before it was managed never returns.
            self.overrides = {role: override for role, override in copy.deepcopy(saved.get("overrides") or {}).items() if role not in managed_model_roles()}
            self.recipients = {role: value for role, value in copy.deepcopy(saved.get("recipients") or {}).items() if role in self.overrides}
            self.auto_continue = dict(saved.get("auto_continue") or {}); restore_waiter_exclusions(self, saved.get("carried_excluded_pins"))
            clock = saved.get("quota_clock") or {}
            self.revision = int(clock.get("revision") or 0)
            self._override_revisions = {role: self.revision for role in self.overrides}
            elapsed = quota_waited_seconds({"model_wait_quota_clock": clock}, time.time())
            self.clocks = {"": _QuotaClock(elapsed=elapsed)}
            if budget_paused_sec is None:
                # The carrier the serializer saved: an owner-wait continuation of
                # a task that had been budget-paused keeps the SAME paused
                # interval across its planned restart (#1196, F5).
                budget_paused_sec = saved.get("budget_paused_sec")
            if budget_paused_sec is not None:
                self.budget_paused_sec = budget_paused_seconds(
                    {"budget_paused_sec": budget_paused_sec})
            if started_at:
                self.started_monotonic = time.monotonic() - max(0.0, time.time() - float(started_at))

    @contextlib.contextmanager
    def register_reprepare(self, role: str, callback: Callable[[dict], dict], *, api_key_wait: bool = False,
                           owner_model_wake: bool = False, held_reason: Callable[[Exception], str] | None = None) -> Iterator[None]:
        """Bind one caller's reprepare, its attempt-bound API key reading and a declared wait on the primary's own
        classes (``held_reason``: auth or quota no other reading proved). Only ordinary round calls opt into primary
        wakes. Nested helpers keep their waits."""
        bindings = dict(_REPREPARE.get() or {})
        bindings[role] = (callback, api_key_wait, owner_model_wake, held_reason)
        token = _REPREPARE.set(bindings)
        try:
            yield
        finally:
            _REPREPARE.reset(token)

    @contextlib.contextmanager
    def defer_resource_wait(self, role: str, *, defer_allowed: bool = True) -> Iterator[ResourceDeferral]:
        """Retain a disallowed refusal, or an allowed one behind the caller's remaining routes."""
        deferral = ResourceDeferral(role, defer_allowed=defer_allowed)
        token = _DEFERRED.set((*_DEFERRED.get(), deferral))
        try:
            yield deferral
        finally:
            _DEFERRED.reset(token)

    def paused_seconds(self, slot_id: str = "", *, now: float | None = None) -> float:
        with self.clock_lock:
            clock = self.clocks.get(slot_id)
            return clock.duration(time.monotonic() if now is None else now) if clock is not None else 0.0

    def quota_enter(self, wait_id: str, slot_id: str, *, now: float | None = None) -> None:
        with self.lock, self.clock_lock:
            stamp = time.monotonic() if now is None else now
            for key in dict.fromkeys(("", slot_id)):
                self.clocks.setdefault(key, _QuotaClock()).enter(wait_id, stamp)

    def quota_leave(self, wait_id: str, slot_id: str, *, now: float | None = None) -> None:
        with self.lock, self.clock_lock:
            stamp = time.monotonic() if now is None else now
            for key in dict.fromkeys(("", slot_id)):
                clock = self.clocks.get(key)
                if clock is not None:
                    clock.leave(wait_id, stamp)

    def reprepare(self, role: str, kwargs: dict) -> dict | PreparedModelCall:
        """A route change must rebind any already-prepared Main fit authority."""
        from ouroboros.llm_route_options import _helper_call_follows_settings, refresh_retry_kwargs
        binding = (_REPREPARE.get() or {}).get(role)
        if binding and binding[0] is not None:
            try:
                if not binding[2] and kwargs.get("follow_settings_slot", True) and getattr(kwargs.get("model_account_override"), "follow_settings", True) and _helper_call_follows_settings(self, role, round_wake=False):
                    kwargs = refresh_retry_kwargs(self, role, kwargs)
                return binding[0]({k: (v if k in ("_execution_ctx", "_turn_stop", "stop", "model_poll_control", "model_operation_observer", "model_turn_state", "schema_reader") else copy.deepcopy(v)) for k, v in kwargs.items()})
            except Exception as error:
                from ouroboros.failure_classification import raise_following_moved
                raise_following_moved(error, getattr(self, "tool_context", None), role, round_wake=bool(binding[2]))
                raise
        from ouroboros.usage_accounting import current_physical_attempt_context
        if current_physical_attempt_context() is not None:
            raise ModelWaitInterrupted("model_wait_reprepare_required", role=role)
        return refresh_retry_kwargs(self, role, kwargs) if (kwargs.get("follow_settings_slot", True) and getattr(kwargs.get("model_account_override"), "follow_settings", True)) else kwargs

    def control_reason(self, *, strict_current: bool = False) -> str | None:
        from ouroboros.store import acquisition_budget
        token = _STRICT_CONTROL_PROBE.set(strict_current)
        try:
            with acquisition_budget(0):
                return self._control_reason(strict_current=strict_current)
        finally:
            _STRICT_CONTROL_PROBE.reset(token)

    def _control_reason(self, *, strict_current: bool) -> str | None:
        """Existing task controls and explicit calendar bounds, never model prose."""
        from ouroboros.cancel_intents import immediate_stop
        from ouroboros.config import resolve_task_execution_timeout_sec
        from ouroboros.deadline_utils import seconds_until
        from ouroboros.owner_mailbox import model_wait_finalize_entries
        from ouroboros.store import StoreBusy

        if self.closed:
            return "task_ended"
        control_gap = None
        if self.owner_control is None:
            try:
                if (stop := immediate_stop(self.canonical_root, self.task_id)) is not None:
                    self.control_origin = stop  # the read Stop's source and policy: a Restart's is the host's
                    return "cancelled"
            except StoreBusy as exc:
                control_gap = exc  # No wait here; known Stop wins, then clocks, then an admission gap.
        metadata = getattr(self.tool_context, "task_metadata", None)
        if not isinstance(metadata, dict):
            metadata = self.task.get("metadata") or {}
        contract = self.task.get("task_contract") or {}
        deadlines = (*_CALENDAR.get(), *_DISPATCH.get(), self.task.get("deadline_at"), metadata.get("deadline_at"),
                     contract.get("deadline_at"))
        if any(seconds_until(value) == 0.0 for value in deadlines if value):
            return "deadline"
        if any(monotonic_now(slot) >= deadline for deadline, slot in _LOGICAL.get()):
            return "execution_deadline"
        if self.owner_control is not None:
            return self.owner_control()
        ceiling = resolve_task_execution_timeout_sec(self.task)  # None = unlimited; 0 = exhausted
        if ceiling is not None and self.executed_seconds() >= ceiling:
            return "absolute_ceiling"
        # The loop owns delivery: a private seen copy leaves it intact and excludes a drained or superseded stop.
        from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
        from supervisor.owner_stop import _owner_stop_control_is_current, host_stop_origin, host_stop_source

        seen = set(getattr(self.tool_context, "_loop_mailbox_seen_ids", ()) or ())
        for entry in model_wait_finalize_entries(self, seen):
            reason = str(entry.get("text") or "").splitlines()[0].strip()
            if reason != REASON_OWNER_REQUESTED_FINALIZATION or _owner_stop_control_is_current(
                    self.tool_context, self.canonical_root, self.task_id, entry.get("msg_id", "")):
                from supervisor.owner_stop import restart_return_named

                if host_stop_source(entry.get("text")) and restart_return_named(self.canonical_root, self.task_id):
                    # A shutdown request to the previous executor, not a Stop of
                    # this successor: the Restart already named it to return, so
                    # its pre-start check must not cancel it (#6845). An owner's
                    # durable Stop is checked above and still wins.
                    continue
                self.control_cause = reason  # its typed cause: my human's Wrap up or the host's ceiling or deadline
                self.control_origin = host_stop_origin(host_stop_source(entry.get("text")))  # a teardown's, else none
                return "finalize_requested"
        if strict_current and control_gap is not None:
            raise control_gap  # only after every control readable here: a busy store hides no local Stop
        return None

    def pre_dispatch_pause(self) -> str | None:
        """The owner's Pause over this task's tree, for a PRE-dispatch wait only.

        Never part of ``control_reason``: that reader also polls while a sent
        model operation's result is awaited, and an owner Pause lets sent work
        finish instead of cancelling it (``owner_pause``).
        """
        from ouroboros.owner_pause import RAIL_OWNER_PAUSE, member_fence

        source = self.tool_context or SimpleNamespace(
            task_id=self.task_id, root_task_id=str(self.task.get("root_task_id") or self.task_id),
            budget_drive_root=self.canonical_root)
        fence = member_fence(source)
        return str(fence.get("reason") or RAIL_OWNER_PAUSE) if fence else None

    def _owns_wait(self, row: dict) -> bool:
        return row.get("task_attempt") == self.attempt and str(row.get("model_wait_owner_id") or "") == self.owner_id

    def _publish(self, row: dict, *, applied_request_id: str = "", resolution: str = "",
                 passive_claim: dict | None = None) -> dict | None:
        """Publish once; a passive close (even with an empty claim) returns the canonical row if refused."""
        from ouroboros import compatible_profiles; from ouroboros.owner_mailbox import with_model_wait_letter_absence

        with self.lock:
            wait_id = row["wait_id"]
            snapshot = {key: value for key, value in row.items()
                        if key not in {"pending_action", "saved_request_id"} and not key.startswith("_")}
            snapshot.update(updated_at=utc_now_iso(),
                            **({"state": "resolved", "resolution": resolution} if resolution else {}))
            # A reset forecast alone cannot wake API access; a viable automatic route needs no owner.
            snapshot["requires_owner_action"] = bool(snapshot["state"] == "waiting" and (
                row.get("reason") == "auth" or row.get("auto_continue") is False
                or not row.get("source") or row.get("_unproven_account")))
            if applied_request_id:
                snapshot["applied_request_id"] = applied_request_id
            published, prior_snapshot = False, None

            def write(absent=False):
                def update(previous):
                    nonlocal published, prior_snapshot
                    prior = previous or {}
                    if prior and (not self._owns_wait(prior) or prior.get("state") != "waiting"):
                        return None
                    pending = prior.get("pending_action")
                    if applied_request_id and (pending or {}).get("request_id") != applied_request_id:
                        return None
                    if passive_claim is not None and (not prior or (pending and not (absent and pending == passive_claim
                                    and prior.get("_mail_write_unconfirmed") == pending["request_id"]))):
                        return None  # acceptance may have followed the last mail read
                    value = {**prior, **copy.deepcopy(snapshot), "revision": max(self.revision, prior.get("revision") or 0) + 1}
                    if resolution and not applied_request_id: prior_snapshot = compatible_profiles.stamp_resolved_exclusion(value, prior, str(prior.get("role") or row.get("role") or ""), resolution)
                    if applied_request_id or resolution:
                        value.pop("pending_action", None)
                        value.pop("_mail_write_unconfirmed", None)
                    published = True
                    return value

                return self.mutate_row(wait_id, update)

            stored = (with_model_wait_letter_absence(pathlib.Path(self.drive_root), self.task_id,
                        f"model_wait:{wait_id}:{passive_claim['request_id']}", write) if passive_claim else write())
            if not published:
                return stored
            self.revision = stored["revision"]
            if prior_snapshot is not None: row["_resolved_prior"] = prior_snapshot
            if resolution:
                self.quota_leave(wait_id, row.get("_slot_id", ""))
            for transient in ("pending_action", "_main_settings_save_request_id", "_main_settings_save_binding"):
                if transient not in stored:
                    row.pop(transient, None)
            row.update(stored)
            if wait_id in (getattr(self, "_tracking_publish_ids", None) or ()): self.__dict__.setdefault("_canonical_published_ids", set()).add(wait_id)
            if (hook := _SWITCH_PUBLISH_HOOK.get()) is not None and resolution == "model_switched" and stored.get("resolution") == "model_switched" and stored.get("wait_id") == hook[0] and applied_request_id and stored.get("applied_request_id") == applied_request_id == hook[1]: hook[2](stored)
            event = {"type": "task_model_wait", "ts": utc_now_iso(), "task_id": self.task_id,
                     **{key: copy.deepcopy(value) for key, value in row.items() if not key.startswith("_")},
                     "quota_clock": self.quota_clock_snapshot(), "is_progress": False}
        if self.event_queue is not None:
            self.event_queue.put(event)
        else:
            from ouroboros import dialogue_store

            dialogue_store.append_quietly(pathlib.Path(self.canonical_root), "progress", event)

    def _drain_controls(self) -> None:
        from ouroboros.llm_route_options import publish_unless_busy, read_canonical_rows
        from ouroboros.owner_mailbox import read_model_wait_letters

        with self.lock:
            seen = set(self.seen_controls)
            actions, stamp = read_model_wait_letters(pathlib.Path(self.drive_root), self.task_id,
                                                     self.mailbox_stamp, seen, self.attempt)
            stored, busy = read_canonical_rows(self) if actions else ({}, False)
            if busy:
                return
            for control in actions:
                action = dict(control)
                wait_id = str(action.pop("wait_id", ""))
                action.pop("task_attempt")
                row, canonical = self.waits.get(wait_id) or {}, stored.get(wait_id) or {}
                if (row.get("state") != "waiting" or canonical.get("state") != "waiting"
                        or not self._owns_wait(canonical) or canonical.get("pending_action") != action):
                    continue
                if action.get("action") == "auto_continue":
                    staged = dict(row, auto_continue=action["auto_continue"])
                    if publish_unless_busy(self._publish, staged, applied_request_id=action["request_id"])[1]:
                        return
                    row.update(staged)
                    row["_check_now"] = self.auto_continue[row["role"]] = action["auto_continue"]
                elif action.get("action") in {"switch", "retry"}:
                    row["_action"] = action
            if stamp is not None:
                self.seen_controls.update(seen)
                self.mailbox_stamp = stamp

    def waiting_slots(self) -> set[str]:
        with self.lock:
            return {str(row.get("_slot_id") or "") for row in self.waits.values() if row.get("state") == "waiting"}

    def author_call_awaited(self) -> bool:
        """The author's own call whose answer the owner awaits: a reviewer's or a review operation's is its panel's."""
        return bool(self.tool_context is not None and not self.row_facts
                    and not getattr(current_usage_scope(), "review_slot_id", "")
                    and owner_awaits_current_call(any_root=True))

    def wait(self, llm: Any, error: Exception, kwargs: dict, *, after_fallback_walk: bool = False) -> dict:
        """Hold this call's live stack; metadata checks never generate an answer."""
        from ouroboros import config, failure_classification, kimi_code, kimi_payg, llm_route_options, route_health
        from ouroboros.gateways.claudexor import ClaudexorUnavailable
        from ouroboros.model_slots import apply_wait_rebind
        from ouroboros.provider_connections import api_connection_for_model, model_connection_profile
        from ouroboros.provider_models import claudexor_engine_kwargs, parse_claudexor_model, parse_model_route
        from ouroboros.route_choice import CONNECTION_UPDATED_WAKE, ROUTE_MOVED_WAKE, wait_watch_entry

        role, binding = kwargs["model_role"], (_REPREPARE.get() or {}).get(kwargs["model_role"])
        owner_model_wake, acting_round = bool(binding and binding[2]), llm_route_options.is_acting_round_call(role)
        follow_settings = bool(kwargs.get("follow_settings_slot", True) and getattr(kwargs.get("model_account_override"), "follow_settings", True))
        watch_state = wait_watch_entry(self, role, kwargs["model"], bool(kwargs.get("use_local")), round_wake=acting_round,
                                       after_fallback_walk=after_fallback_walk, refused=error, follow_settings=follow_settings)
        conn_id = api_connection_for_model(kwargs["model"], bool(kwargs.get("use_local")))
        capture = getattr(error, "physical_attempt_capture", None)
        profile = getattr(capture, "connection_profile", None)
        if (profile is None or not conn_id or getattr(capture, "state", "") not in POSITIVE_PHYSICAL_ATTEMPT_STATES
                or parse_model_route(capture.model, use_local=False) != parse_model_route(kwargs["model"], use_local=False)):
            profile = model_connection_profile(kwargs["model"], use_local=bool(kwargs.get("use_local")))
        try:  # a call on the local runtime has no subscription access to observe, whatever its model text names
            source, native_model = parse_claudexor_model("" if kwargs.get("use_local") else kwargs["model"])
        except ValueError:
            source, native_model = "", kwargs["model"]  # no configured non-generating access observer
        engine = claudexor_engine_kwargs(kwargs["model"]) if source else {}
        route = getattr(error, "route", {}) or {}
        problem_context = (getattr(error, "problem", {}) or {}).get("context") or {}
        given = kwargs.get("model_account_override")
        inherited_role, from_settings, settings_origin = llm_route_options.wait_pin_origin(self, role, kwargs, error)
        watched_role, account_intent, ignored_slot = inherited_role or role, "", (getattr(given, "ignored_slot", ()) if from_settings else ())

        def pin_now() -> tuple:  # ``()``: saved since for another source, so no send of this call can go on it
            return llm_route_options.wait_poll_pin(watched_role, from_settings, kwargs["model"], bool(kwargs.get("use_local")), given, account_intent, ignored_slot, **({"adopted": True} if llm_route_options.is_adopted_fallback(self.tool_context, role, kwargs["model"], bool(kwargs.get("use_local"))) else {}))
        cx_usage = (getattr(error, "usage", None) or {}).get("claudexor") or {}
        sent_pin = cx_usage.get("requested_profile", getattr(error, "requested_profile", None))
        role_route = getattr(error, "model_role_route", None)
        account_intent = (str(sent_pin or "") if sent_pin is not None
                          else str(role_route.get("credential_profile_id") or "")
                          if isinstance(role_route, dict) and role_route.get("credential_profile_id") is not None
                          else str(given or "") if given is not None else (pin_now() or ("",))[0])
        if from_settings:
            llm_route_options.align_wait_watch_entry(watch_state, role, inherited_role or role, (kwargs["model"], bool(kwargs.get("use_local")), account_intent), settings_origin)
        llm_route_options.validate_wait_entry_fallback(self, role, watched_role, kwargs, watch_state, from_settings, account_intent, ignored_slot, error, round_wake=acting_round)
        slot_followed = llm_route_options.wait_slot_followed(self, role, kwargs["model"], bool(kwargs.get("use_local")), watch_state, settings_origin, round_wake=acting_round, follow_settings=follow_settings)
        wait_id = uuid.uuid4().hex
        slot_id = str(getattr(current_usage_scope(), "review_slot_id", "") or "")
        reason = model_wait_reason(error)
        api_reason = reason if reason in route_health.API_KEY_WAIT_REASONS else ""
        # For an observable route, admission alone cannot prove quota; direct routes keep their legacy clock.
        access_reason = model_wait_reason(error, caller_reason=False) if (
            source and (failure_classification.confirmed_subscription_refusal(error) or reason == "connection_unavailable")) else ""
        quota_wait = reason in {"quota", "auth_quota"} and (
            not source or access_reason in {"quota", "auth_quota"})
        row = {"wait_id": wait_id, "task_attempt": self.attempt, "role": role,
               "_slot_id": slot_id,
               "model": kwargs["model"], "source": source,
               **({"connection": conn_id} if conn_id else {}),
               **({"connection_profile": profile} if profile in {kimi_code.PROFILE, kimi_payg.PROFILE} else {}),
               **({"refusal_code": api_reason, "refusal_words": route_health.extract_provider_words(exc=error)} if api_reason else {"refusal_code": "subscription_window_exhausted"}
                   if profile == kimi_code.PROFILE and failure_classification.confirmed_subscription_refusal(
                       error, model=kwargs["model"], use_local=bool(kwargs.get("use_local"))) else {}),
               # The tier this call captured before waiting, which its continuation pays (the picker's catalog price).
               "processing_preference": str(kwargs.get("processing_preference") or ""),
               "credential_profile_id": "" if reason == "auth_quota" else str(route.get("credentialProfileId") or problem_context.get("credentialProfileId") or account_intent or ""),
               "credential_harness": "", "reason": {route_health.API_KEY_AUTH: "auth", route_health.API_KEY_BILLING: "unavailable"}.get(reason, reason),
               "reset_at": str(getattr(error, "reset_at", "") or ""),
               "auto_continue": bool(source) and self.auto_continue.get(role, True), "state": "waiting",
               **({"access_reason": access_reason} if source else {"availability_observation": "unavailable"}),
               "worker_slot_held": self.worker_slot_held, "started_at": utc_now_iso()}
        if self.owner_id: row["model_wait_owner_id"] = self.owner_id
        if source == "codex" and quota_wait and account_intent and not engine: row["pinned_credential_profile_id"] = account_intent
        row.update({key: {**copy.deepcopy(value), "slot_id": slot_id} for key, value in self.row_facts.items()})
        if getattr(error, "account_rotation", None): row["account_rotation"] = copy.deepcopy(error.account_rotation)
        # A vendor refusal with no reset evidence gives the engine no cooldown for that Auto account.
        unproven = str(route.get("credentialProfileId") or "") if (
            reason == "quota" and not account_intent and getattr(error, "status_code", 0)
            and getattr(capture, "state", None) == "settled"
            and not (problem_context.get("resetsAt") or problem_context.get("retryAfterMs"))) else ""
        row["_unproven_account"] = unproven
        with self.lock:
            self.waits[wait_id] = row
            if quota_wait: self.quota_enter(wait_id, slot_id)
        resolution, unconfirmed = "task_ended", {}
        backoff, next_check = float(config.NETWORK_WAIT_BACKOFF_START_SEC), 0.0
        awaited, callback = not api_reason and self.author_call_awaited(), kwargs.get("model_poll_control")

        def check_control() -> bool:
            nonlocal resolution
            control, busy = llm_route_options.poll_wait_control(self, role, error, owner_model_wake, callback)
            if control:
                resolution = control
                raise ModelWaitInterrupted(control, role=role, cause=error)
            return busy
        try:
            llm_route_options.publish_wait_entry(self, row, check_control, before_retry=lambda: llm_route_options.validate_wait_entry_fallback(self, role, watched_role, kwargs, watch_state, from_settings, account_intent, ignored_slot, error, round_wake=acting_round, fresh=True))  # its card first; retry StoreBusy without escaping task_ended
            if api_reason: route_health.announce_api_key_wait(self, error, kwargs["model"], api_reason)
            while True:
                if check_control(): time.sleep(config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC); continue
                self._drain_controls()
                if row.get("_action"):
                    applied, updated_kw, busy = (("", None, True) if check_control() else llm_route_options.apply_wait_action(
                        self, row, role, watched_role, from_settings, kwargs, account_intent, ignored_slot, error, slot_followed=slot_followed, watch_state=watch_state))
                    if updated_kw is not None: resolution = applied; return updated_kw
                    if busy: time.sleep(config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC)
                    continue
                passive, rebind, keep_verified, admitted_pin = *llm_route_options.wait_watch_with_save_guard(self, wait_id, role, watch_state, ignored_slot=ignored_slot, from_settings=from_settings), False, account_intent
                if (passive == CONNECTION_UPDATED_WAKE and getattr(capture, "refused_key", "")
                        and route_health.same_refused_key(capture.refused_key, capture.attempt_id, kwargs["model"], llm)):
                    passive = ""  # editing routing alone cannot repair this key
                now, next_check = time.monotonic(), (0.0 if row.pop("_check_now", False) else next_check)
                if not passive and source and now >= next_check:
                    try:
                        if not row["credential_harness"]:
                            sources = llm.claudexor_model_sources(**engine)
                            if harness := next((item.get("credentialHarness") for item in sources.get("sources", []) if item.get("id") == source), None):
                                row["credential_harness"] = str(harness)
                                if llm_route_options.publish_unless_busy(self._publish, row)[1]: row["credential_harness"] = ""
                        with self.lock: automatic = row["auto_continue"]
                        live = llm_route_options.select_poll_pin(self, wait_id, role, watched_role, from_settings, kwargs["model"], bool(kwargs.get("use_local")), given, account_intent, unconfirmed, ignored_slot) if automatic else None
                        if live is not None: unconfirmed, ignored_slot, live = live
                        if automatic and live:
                            from ouroboros.llm_claudexor import catalog_admits_model
                            live_pin = live[0]
                            catalog = llm.claudexor_model_catalog(source, live_pin or None, requested_model=native_model, **engine)
                            if (catalog.get("source") == source and (not live_pin or catalog.get("credentialProfileId") == live_pin)
                                    and not (unproven and not live_pin and catalog.get("credentialProfileId") == unproven) and catalog_admits_model(catalog, native_model)):
                                passive, rebind, unconfirmed, ignored_slot, keep_verified = llm_route_options.confirm_catalog_retry(self, wait_id, role, watch_state, watched_role, from_settings, kwargs["model"], bool(kwargs.get("use_local")), live_pin, account_intent=account_intent, unconfirmed=unconfirmed, ignored_slot=ignored_slot)
                                admitted_pin = live_pin
                    except ClaudexorUnavailable:
                        pass  # catalog absence is no failed generation or logout: the typed refusal stands
                    next_check, backoff = now + backoff, min(backoff * 2, config.NETWORK_WAIT_BACKOFF_MAX_SEC)
                if awaited: self.reply_wait.on_access(row, checked=not passive)  # also when the look ends this wait
                if passive:
                    if check_control(): time.sleep(config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC); continue
                    with self.lock:  # A sibling can apply Off while the catalog is in flight.
                        if passive == "resource_available" and not row["auto_continue"]: continue
                        clear_staged = llm_route_options.stage_passive_exit(self, wait_id, role, from_settings, kwargs, account_intent, passive, round_wake=acting_round)
                        current, busy = llm_route_options.publish_unless_busy(self._publish, row, resolution=passive, passive_claim=unconfirmed)
                        if busy or current is not None: clear_staged()
                    if not busy and current is None:
                        try:
                            resolution, excluded = passive, llm_route_options.reconcile_exclusion(role, row, ignored_slot)
                            if passive == ROUTE_MOVED_WAKE and rebind is None:
                                llm_route_options.carry_wait_exclusion(self, role, from_settings, kwargs, account_intent, excluded, round_wake=acting_round)
                                raise ModelWaitInterrupted(passive, role=role, cause=error)
                            if (passive == CONNECTION_UPDATED_WAKE and from_settings and slot_followed and not excluded
                                    and kwargs.get("processing_preference") == "fast" and kwargs.get("processing_connection")):
                                rebind = (kwargs["model"], False, account_intent)
                            if rebind is not None:
                                llm_route_options.carry_wait_exclusion(self, role, from_settings, {**kwargs, "model": rebind[0], "use_local": bool(rebind[1])}, str(rebind[2]), excluded, round_wake=acting_round)
                                return apply_wait_rebind(kwargs, rebind, ignored_slot=excluded)
                            keep_v = passive in {"resource_available", CONNECTION_UPDATED_WAKE} and (keep_verified or llm_route_options.keep_verified_retry(watched_role, kwargs["model"], bool(kwargs.get("use_local")), excluded))
                            return llm_route_options.finish_wait_retry(self, role, from_settings, kwargs, admitted_pin, keep_v, excluded, slot_followed, round_wake=acting_round)
                        finally: clear_staged()
                    if not busy:
                        if not self._owns_wait(current) or current.get("state") != "waiting": raise ModelWaitInterrupted("task_ended", role=role, cause=error)
                        next_unconfirmed, next_ignored, _ = llm_route_options.unconfirmed_switch_state(self, wait_id, role, unconfirmed, ignored_slot, current=current)
                        if next_unconfirmed != unconfirmed:
                            unconfirmed, ignored_slot, next_check = next_unconfirmed, next_ignored, (0.0 if passive == "resource_available" else next_check)
                            continue
                time.sleep(config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC)
        finally:
            self.reply_wait.left(wait_id)
            if row["state"] != "resolved" and llm_route_options.resolve_wait_exit(self, wait_id, row, role, from_settings, kwargs, account_intent, ignored_slot, resolution, round_wake=acting_round) is not None:
                self.quota_leave(wait_id, slot_id)  # custody was lost, but this call no longer waits
            if resolution in {"resource_available", "model_switched", "retry_requested",
                              ROUTE_MOVED_WAKE, CONNECTION_UPDATED_WAKE} and (
                    self.tool_context is not None or "review_operation" in self.row_facts):
                from ouroboros.model_sleep import announce_resumed

                # The call goes on: the author's own, or a reviewer's for the task its panel serves.
                announce_resumed(self.tool_context or SimpleNamespace(
                    event_queue=self.event_queue, task_id=self.task_id, current_chat_id=self.task.get("chat_id")))

    def bind_answer_consumer(self) -> dict:
        """Bind this local receiver before dispatch; birth absence grants no death recovery."""
        with self.lock:
            if self.closed:
                from ouroboros.llm_attempt import _PhysicalSendNotStarted
                raise _PhysicalSendNotStarted("cancelled")
            self.answer_consumer_bound = True
            from ouroboros.tool_custody import owner_proof
            return {"local_answer_consumer_id": self.answer_consumer_id,
                    "local_answer_task_attempt": self.attempt,
                    "local_answer_owner_birth": self.answer_owner_birth,
                    "local_answer_owner_proof": owner_proof()}

    def rotate_answer_consumer(self) -> None:
        """A warm return after this receiver abandoned a sent wait (owner Pause).

        The exact old consumer identity is retired positively and durably, and a
        fresh one is minted before the next send: an answer to the abandoned
        attempt can never be read as the new call's, and the custody census sees
        the new live call under its own identity. The scope stays open.
        """
        with self.lock:
            old, bound = self.answer_consumer_id, self.answer_consumer_bound
            self.answer_consumer_id = uuid.uuid4().hex
            self.answer_consumer_bound = False
        if bound:
            _retire_or_owe(self.canonical_root, self.task_id, {old: self.attempt})

    def close(self) -> None:
        from ouroboros.deadline_utils import task_wall_origin
        with self.lock:
            self.closed, bound = True, self.answer_consumer_bound
            self.started_wall = task_wall_origin(self)
            self.tool_context = self.reply_wait.emit_progress = None
        from ouroboros.budget_pause import forget_tool_scope
        # Native review scopes may never enter loop cleanup. Use THIS frozen
        # owner even when close is called under a different current context.
        forget_tool_scope(SimpleNamespace(drive_root=self.canonical_root, task_id=self.task_id),
                          attempt=self.attempt)
        from ouroboros import custody_owed
        if custody_owed.pending():
            custody_owed.drain()  # scope close: one bounded attempt for what this process owes
        if bound:
            _retire_or_owe(self.canonical_root, self.task_id, {self.answer_consumer_id: self.attempt})


def _retire_or_owe(root: Any, task_id: str, consumers: dict[str, int]) -> None:
    """Positive retirement of a receiver this live host closed: not terminal task status, PID absence or the
    pool's current assignment. Cash and remote custody stay. When that durable write fails, this process owes
    the SAME write and makes it later (``custody_owed``), never a second census or a PID test, instead of
    leaving the receiver open for a later inference."""
    from ouroboros import custody_owed

    def write():
        from ouroboros.store import acquisition_budget
        from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
        try:
            with acquisition_budget(ACQUISITION_SLICE_SEC):  # a driver's attempt never waits a full store budget
                retire_model_consumers(root, task_id, consumers)
        except ValueError as exc:
            if type(exc.__cause__) is not LookupError:  # only "the task's row is gone" is done
                raise
            logging.getLogger(__name__).warning("Owed receiver retirement dropped: task %s is gone", task_id)
    try:
        retire_model_consumers(root, task_id, consumers)
    except Exception:
        logging.getLogger(__name__).warning("Model consumer retirement owed for %s", task_id, exc_info=True)
        custody_owed.owe(("consumers", str(root), str(task_id), tuple(sorted(consumers))), write,
                         label=f"consumers:{task_id}")


def retire_model_consumers(root: Any, task_id: str, consumers: dict[str, int], *, record: dict | None = None) -> None:
    """Positive receiver retirement, from scope exit or exact confirmed-worker death.

    This existing result projection releases only local answer-writing custody.
    It changes no usage row, external process or delegated-run obligation.
    ``record`` adds facts to each row (an owner's or the mind's ``accepted`` decision). A
    retirement already recorded is kept: the first writer's facts stand, decided in the write.
    """
    try:  # one `retired_model_consumers` row per consumer, one transaction, never the body
        put_handoffs(pathlib.Path(root), task_id, "retired_model_consumers",
                     {consumer: {**(record or {}), "task_attempt": attempt, "retired_at": utc_now_iso()}
                      for consumer, attempt in consumers.items()}, only_absent=True)
    except LookupError as exc:
        raise ValueError("model consumer retirement requires its task result") from exc


@contextlib.contextmanager
def task_model_wait_scope(*, task: dict, drive_root: Any, event_queue: Any,
                          worker_slot_held: bool, **owner_hooks: Any) -> Iterator[TaskModelWait]:
    """The ordinary task frame owns this context, exactly as it owns UsageScope."""
    context = TaskModelWait(task=task, drive_root=drive_root, event_queue=event_queue,
                            worker_slot_held=worker_slot_held, **owner_hooks)
    token = _CURRENT.set(context)
    try:
        yield context
    finally:
        context.close()
        _CURRENT.reset(token)


def dispatch_control_reason(owner, *, handed_off=False, before_task_start=False):
    """Resolve readable controls before surfacing a storage gap; Pause applies only before handoff."""
    from ouroboros.owner_pause import RAIL_OWNER_PAUSE, scope_fence, read_fence, fence_closed
    from ouroboros.store import StoreBusy
    gap = None
    try:
        reason = owner.control_reason(strict_current=not handed_off) if owner is not None else None
    except StoreBusy as exc:
        reason, gap = None, exc
    if reason:
        return reason
    if handed_off:
        if gap is not None:
            raise gap
        return None
    try:
        if before_task_start and owner is not None:
            from ouroboros.owner_wait import governing_continuation
            if governing_continuation(owner.task):
                if gap is not None:
                    raise gap
                return None  # its existing grant consumer owns the saved fence
            # No lifecycle row is required yet; an existing fence still binds this input.
            meta = owner.task.get("metadata") or {}
            root_id = str(owner.task.get("root_task_id") or meta.get("root_task_id") or owner.task_id)
            fence = read_fence(owner.canonical_root, root_id)
            paused = fence_closed(fence) and owner.task_id not in (fence.get("selected_members") or {})
            if paused:
                owner.prestart_pause_fence = dict(fence)
        elif (paused := scope_fence()).get("state") == "unknown":
            return str(paused["reason"])  # an unreadable fence is no Pause; it names the gap, as budget_pause reads it
        if paused:
            return RAIL_OWNER_PAUSE
    except StoreBusy as exc:
        gap = gap or exc
    if gap is not None:
        raise gap
    return None


def pre_dispatch_control_reason(owner, *, poll=None, raise_busy=False) -> str | None:
    """Read launch authority before the soft send cutoff, keeping hard deadlines in force.

    An accounting wait that already handles contention can keep the original StoreBusy.
    """
    from ouroboros.store import StoreBusy
    poll = getattr(poll, "_model_wait_original", poll)  # the task controls are read once, strictly, below
    try:
        with accepted_operation_scope():
            return dispatch_control_reason(owner) or (poll() if poll is not None else None)
    except StoreBusy:
        if raise_busy:
            raise
        return "owner_launch_authority_unavailable"


def current_model_wait() -> TaskModelWait | None:
    return _CURRENT.get()


def answer_owner_fields(task_id: Any, *, task_receiver: bool = True) -> dict:
    """The SENDING process's answer custody at dispatch: its task's bound receiver, else no receiver and
    only its own death proof (``tool_custody.owner_proof``), which ``local_custody_repair`` may read.
    ``task_receiver=False``: a send whose own reader is not the task's model wait (a tool's stream) binds
    nothing, even inside that wait's copied context."""
    owner = current_model_wait()
    if task_receiver and owner is not None and owner.task_id == task_id:
        return owner.bind_answer_consumer()
    from ouroboros.tool_custody import owner_proof
    return {"local_answer_owner_proof": owner_proof()}


_AFTER_THE_REPLY = frozenset({"post_task", "consolidation"})  # the post-task worker's usage categories


def owner_awaits_current_call(*, any_root: bool = False) -> bool:
    """Whether this call prepares the reply of a direct turn the owner awaits (Main, a project room, a call): the model
    queue lets it ahead of waiting background calls (``model_concurrency``), that turn's own work after its answer among
    them. ``any_root``: work it promoted, continued or retried counts too, as for Telegram's typing; a helper never."""
    task = getattr(_CURRENT.get(), "task", None)
    if not isinstance(task, dict) or not (task.get("_is_direct_chat") or any_root and not task.get("parent_task_id")):
        return False
    from supervisor.active_activity import reply_expected
    return getattr(current_usage_scope(), "category", "") not in _AFTER_THE_REPLY and reply_expected(task)


@contextlib.contextmanager
def operation_wait_scope(owner: TaskModelWait) -> Iterator[TaskModelWait]:
    """Bind an already-paid operation's own wait owner for its caller and workers.

    The author's execution-lifetime scopes (a tool or call execution deadline,
    Main's re-preparation callbacks) are not the operation's and are cleared
    explicitly; explicit calendar deadlines stay. Clocks read under this scope
    are the operation's own union and per-slot quota clocks.
    """
    tokens = ((_CURRENT, _CURRENT.set(owner)), (_REPREPARE, _REPREPARE.set(None)), (_LOGICAL, _LOGICAL.set(())))
    try:
        yield owner
    finally:
        for variable, token in reversed(tokens):
            variable.reset(token)


def model_waitable(function: Callable | None = None, *, client_parameter: str = "self") -> Callable:
    """Catch resource refusals before helpers. Opting out (``wait_for_resources``) or deferring to the
    round (``defer_resource_wait``) preserves shared overrides, controls and custody."""
    if function is None:
        return functools.partial(model_waitable, client_parameter=client_parameter)
    from ouroboros.transport_custody import unreleased_engine_attempt
    signature = inspect.signature(function)

    def bind(args, kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = dict(bound.arguments)
        receiver = values.pop(client_parameter)
        for name, parameter in signature.parameters.items():
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                values.update(values.pop(name, {}))
        if "processing_preference" in signature.parameters:
            from ouroboros.model_slots import resolve_processing_preference

            # Capture once, including calls without a task. Only a followed slot can rebind after a wait.
            values["processing_preference"] = resolve_processing_preference(str(values.get("model_role") or ""),
                options=values if "processing_connection" in signature.parameters else None,
                override=values.get("processing_preference"), model=str(values.get("model") or ""), use_local=values.get("use_local", values.get("use_local_model")))
        return receiver, values

    def with_control(context, values):
        from ouroboros import custody_owed
        original = getattr(values.get("model_poll_control"), "_model_wait_original", values.get("model_poll_control"))
        def poll(): return context.control_reason() or (original() if original is not None else None) or (custody_owed.drain() and None if custody_owed.pending() else None)
        poll._model_wait_original = original
        return {**values, "model_poll_control": poll}

    def can_wait(context, receiver, error, values):
        """Wait here, or let a deferring round retain the refusal for its later routes."""
        if not (context and not context.closed and (role := values.get("model_role")) and values.get("wait_for_resources", True)):
            return False
        from ouroboros import failure_classification, route_health
        binding = (_REPREPARE.get() or {}).get(role)
        if held := (binding[3](error) if binding and binding[3] and not getattr(error, "task_resource_wait_reason", "") else ""):
            error.task_resource_wait_reason = held  # a declared wait on the primary keeps its sign-in or quota refusal
        if not ((reason := model_wait_reason(error)) and (held or reason in route_health.API_KEY_WAIT_REASONS
                or reason == "connection_unavailable" or failure_classification.confirmed_subscription_refusal(
                    error, model=values.get("model", ""), use_local=values.get("use_local", False)))):
            return False
        if getattr(current_usage_scope(), "review_skill", "") and reason in {"auth", "connection_unavailable"}:
            return False  # the skill seat keeps a sign-in or connection refusal; its lifecycle job never parks
        allowed = owner_wait_allowed(context, model_wait_reason(error, caller_reason=False), caller_reason=reason)
        if (deferral := _deferral(role)) is not None:
            key_limit = getattr(getattr(error, "physical_attempt_capture", None), "refused_key", "")
            if not allowed or (deferral.defer_key_limit if key_limit else deferral.defer_allowed):
                deferral.retain(receiver, error, values)
                return False
            deferral.after_wait = True
        return allowed

    def merged(result, attempts):
        result[1]["ledger_attempt_ids"] = list(dict.fromkeys([*attempts, *result[1].get("ledger_attempt_ids", [])]))
        return result
    def route_projection(context, values):
        from ouroboros.compatible_profiles import _slots_differ; from ouroboros.provider_models import provider_for_model
        from ouroboros.llm_route_options import is_acting_round_call, route_projection_pin, settings_pin
        role, prev, follow = str(values.get("model_role") or ""), values.get("model_account_override"), bool(values.get("follow_settings_slot", True) and getattr(values.get("model_account_override"), "follow_settings", True))
        pin, origin = route_projection_pin(context, role, values["model"], bool(values.get("use_local")), prev, round_wake=is_acting_round_call(role), follow_settings=follow)
        if getattr(prev, "unsettled_provisional", False) or getattr(pin, "unsettled_provisional", False) or (getattr(pin, "ignored_slot", ()) and _slots_differ(getattr(pin, "ignored_slot", ()), getattr(prev, "ignored_slot", ()))):
            if getattr(prev, "unsettled_provisional", False) and not getattr(pin, "unsettled_provisional", False) and getattr(pin, "settings_binding", None) is None and origin is not None:
                pin = settings_pin(pin, origin, restore_none=bool(getattr(prev, "restore_none", False)), ignored_slot=getattr(pin, "ignored_slot", ()) or getattr(prev, "ignored_slot", ()), follow_settings=follow, acting_pin=getattr(prev, "acting_pin", is_acting_round_call(role)))
            values = {**values, "model_account_override": pin}
        elif prev is None and origin is not None and (pin or provider_for_model(values["model"], use_local=bool(values.get("use_local"))) == "claudexor"):
            values = {**values, "model_account_override": settings_pin(pin, origin, restore_none=True, follow_settings=follow, acting_pin=is_acting_round_call(role))}
        elif getattr(prev, "verified_retry", False) and getattr(prev, "settings_binding", None) is not None and not getattr(pin, "verified_retry", False):
            values = {**values, "model_account_override": settings_pin(pin, origin or (values["model"], bool(values.get("use_local")), str(pin)), restore_none=bool(getattr(prev, "restore_none", False)), ignored_slot=getattr(prev, "ignored_slot", ()), follow_settings=follow, acting_pin=getattr(prev, "acting_pin", is_acting_round_call(role)))}
        tier = {k: values[k] for k in ("processing_preference", "processing_connection") if k in values and values[k] is not None} if role == "safety" else {}
        return values, {"role": role, "model": values["model"], "use_local": bool(values.get("use_local")), **tier, "credential_profile_id": str(pin)}, origin

    def begin_wait(context, receiver, error, values, route, origin, attempts, quota_ids):
        if attempts and not getattr(error, "receiver_abandoned", False):  # an abandoned call names only what may still run
            error.ledger_attempt_ids = list(dict.fromkeys([*attempts, *(getattr(error, "ledger_attempt_ids", None) or ())]))
        from ouroboros.llm_route_options import reconcile_route_pin
        route, origin = reconcile_route_pin(route, origin, error=error)
        if route is not None: error.model_role_route = route  # as sent, a control's interrupt too
        if origin is not None: error._settings_binding = origin
        if unreleased_engine_attempt(error): raise  # preserve this binding and earlier ledger ids, open no wait
        propagate_model_control(error)
        from ouroboros.failure_classification import is_pin_mismatch, raise_following_moved
        if route is None or is_pin_mismatch(error):
            from ouroboros.compatible_profiles import is_acting_round_call
            role = str(values.get("model_role") or "")
            raise_following_moved(error, getattr(context, "tool_context", None), role, round_wake=is_acting_round_call(role)); raise
        api_key_refusal(values, error=error)
        current_ids = getattr(error, "unstarted_quota_attempt_ids", None)
        error.unstarted_quota_attempt_ids = quota_ids = ((*quota_ids, *current_ids) if quota_ids is not None and current_ids else None)
        if not can_wait(context, receiver, error, values): raise
        last = getattr(getattr(error, "physical_attempt_capture", None), "attempt_id", "")
        attempts[:] = dict.fromkeys(filter(None, [*attempts, *(getattr(error, "ledger_attempt_ids", None) or ()), last]))
        return quota_ids

    def api_key_refusal(values, **outcome):
        from ouroboros import route_health, transport_custody
        binding = (_REPREPARE.get() or {}).get(values.get("model_role"))
        if binding and binding[1] and values.get("wait_for_resources", True) and not values.get("use_local", False):
            read = getattr(transport_custody.physical_attempt_tracker(), "api_key_refusal", None)
            if read and (error := read(**outcome)) is not None and (reason := route_health.received_resource_wait_reason(error, model=values["model"])):
                error.task_resource_wait_reason = reason
                return error

    @functools.wraps(function)
    def waitable(*args, **kwargs):
        receiver, values = bind(args, kwargs)
        from ouroboros import compatible_profiles
        if (context := current_model_wait()) is None:
            compatible_profiles.reject_incompatible_pin(values.get("model"), values.get("model_account_override"))
            return function(**{client_parameter: receiver, **values})
        from ouroboros._usage_wait import awaited_control_reason; from ouroboros.llm_route_options import finish_chat_route, helper_call_scope
        from ouroboros.model_slots import WaitTier
        with helper_call_scope(context, values):
            attempts, kept, quota_ids, preparation, held = [], {}, (), values, None
            role = str(values.get("model_role") or "")
            if (choice := context.overrides.get(role)) and any(values.get(k) != v for k, v in choice.items()):
                held = WaitTier(values)
                preparation = context.reprepare(role, held.on({**values, **choice}))
            while True:
                waited, route, origin = WAITED_CALL.set(kept), None, None
                try:
                    with prepared_call_scope(preparation) as values:
                        values = with_control(context, values)
                        values, route, origin = route_projection(context, values)
                        if control := (awaited_control_reason(poll=values["model_poll_control"]) or ("deadline" if dispatch_deadline_remaining_sec() == 0.0 else None)):
                            from ouroboros.llm_attempt import _PhysicalSendNotStarted
                            raise ModelWaitInterrupted(control, role=values["model_role"], cause=_PhysicalSendNotStarted(control))
                        result = function(**{client_parameter: receiver, **values})
                        if refusal := api_key_refusal(values, usage=result[1]): raise refusal
                        finish_chat_route(context, values, route, result[1])
                        return merged(result, attempts)
                except Exception as error:
                    rebound = None if unreleased_engine_attempt(error) else compatible_profiles.reprepare_helper_rebind(context, values, error, attempts)
                    if rebound is None:
                        quota_ids = begin_wait(context, receiver, error, values, route, origin, attempts, quota_ids)
                        captured = (held or WaitTier(values)).refused(error)
                        def _after_wait(refusal=error):
                            nonlocal held
                            resumed = context.wait(receiver, refusal, values)
                            held = captured if context.overrides.get(role) else None
                            return captured.on(resumed, passive=held is None)
                        try: values, preparation = compatible_profiles.reprepare_wait_call(context, _after_wait, error, attempts)
                        except ModelWaitInterrupted as interrupted:
                            rebound = None if unreleased_engine_attempt(interrupted) else compatible_profiles.reprepare_helper_rebind(context, values, interrupted, attempts)
                            if rebound is None: raise
                    if rebound is not None:
                        (values, preparation), held = rebound, None
                finally: WAITED_CALL.reset(waited)
    return waitable


def monotonic_now(review_slot_id: str | None = None) -> float:
    """Exclude confirmed quota waits for the review slot or whole task. Calendar deadlines use wall time."""
    now, context = time.monotonic(), current_model_wait()
    if context is None: return now
    scope = current_usage_scope()
    slot = review_slot_id if review_slot_id is not None else str(getattr(scope, "review_slot_id", "") or "")
    return now - context.paused_seconds(slot, now=now)


def future_result(future: Any, timeout: float | None) -> Any:
    """Keep the existing Future and its execution budget across a quota pause. ``None`` is
    no budget: a long-lived handler that observes its owner's controls is waited for itself."""
    if timeout is None or current_model_wait() is None: return future.result(timeout=timeout)
    deadline = monotonic_now() + timeout
    while True:
        remaining = max(0.0, deadline - monotonic_now())
        try:
            return future.result(timeout=remaining)
        except (TimeoutError, concurrent.futures.TimeoutError):
            if future.done() or monotonic_now() >= deadline: raise
