"""Exact mid-run budget pause and its owner-granted same-ID Resume (#1196).

A pooled task that meets ANY monetary rail after work has already been done
(global exhaustion, root fence, graceful in-task ceiling, last-fit wrap-up,
soft landing, a refused dispatch) no longer spends a wrap-up call and ends as
``failed/budget_exhausted``. It PAUSES instead:

1. ``pausing`` — a process-local dispatch fence closes for this task id:
   ``usage_accounting.reserve_attempt`` refuses every NEW physical send under
   the task's scope (the loop itself, tools, reviewers, verdict extraction),
   so nothing sent after this point can outrun the checkpoint. Already-sent
   local producers keep their durable identities; nothing is re-POSTed and
   nothing is extracted with a Light model on the way out. The fence does not
   reopen here: once it closes, the task is committed to pausing.
2. Quiescence HOLD — the task keeps its worker and stays NONTERMINAL in
   ``pausing`` until BOTH local producer families have settled: review
   attempts already sent, and tool futures that keep running after their
   logical timeout, including their late settlement callbacks. A producer
   still running, or a checkpoint write that fails, HOLDS the task under a
   typed ``hold_reason`` published to the owner — never a paid wrap-up call,
   never a terminal, never a claimed durable pause. Only the task's existing
   Stop/Panic/deadline/cancel controls end a hold without a pause.
3. External observation — every delegated run this task still holds is
   observed from the durable custody rows and, because pre-terminal
   subscription cost coverage is NOT provable, a stop is REQUESTED through the
   verified cancel seam (owner Q8). The typed outcome (requested / confirmed /
   failed / containment fault) is recorded per run; an unknown stop never
   licenses a second writer.
4. Checkpoint — the ONE loop serializer (``owner_wait.continuation_state``)
   captures the exact continuation plus a program counter: which tool calls of
   the last batch still have no result, so a resume executes only those and
   never replays a completed call.
5. Durable ``budget_pause`` row on the task result (state ``pausing``), THEN
   ``BudgetPauseRequested`` unwinds the loop nonterminally. The worker reports
   ``budget_pause`` with ``exact_continuation=True``; the supervisor moves the
   SAME task id back to PENDING under a ``_budget_pause`` marker (no worker,
   no slot), writes state ``paused``, and keeps it there across restarts
   without waking it (``budget_pause_restore_refusal``).

Resume is an explicit OWNER act (owner Q7/Q10): raising a budget wakes
nobody. ``queue_transitions.resume_budget_paused_task`` validates money,
Stop/cancel intent, the task deadline, the finite lifetime (with the paused
interval carried SEPARATELY — the original ``started_at`` is never moved and
the quota clock is never used as a pause clock) and the checkpoint source,
then mints ONE single-use ``grant``. The loop (``resume_paused_loop``)
rebinds the saved cognition, refreshes the planning threshold within the
money still authorized (Q10), discloses workspace drift and external custody,
saves that continuation as working state, and only then consumes the grant,
all before any new effect. Cancelled,
completed and otherwise-stopped members are never revived; a root's Resume
only makes its own budget-paused descendants ELIGIBLE — the model selects
each one explicitly through the same task control (Q9).

A direct turn's source-backed row keeps its parkable task envelope before the
executor leaves. Restore can recover it even if no queue snapshot saw it. Only a turn
with no task id or no durable root is excluded, and loudly
(``resource_limit.exact_pause_unavailable``).

Every refusal to restore, grant or dispatch is typed and RETAINS the pause:
source and revocation failures live on the continuation point, read through
``work_stop.continuation_refusal``. A lifted root fence leaves a sibling's
selection stop (``work_stop.hold_fact``), never cancellation or silent dispatch.
A grant is bound to ONE pause id
and ONE resume generation, so ``pauseA -> Resume -> pauseB -> restart`` can
never dispatch on the earlier grant. This module adds no scheduler, ledger or
recovery framework: it reuses the queue's ``_budget_pause`` carrier, the actor
source store, the task-result authority and the delegated custody rows that
already exist.
"""

from __future__ import annotations

import json
import logging
import math
import pathlib
import threading
import time
import uuid
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional

from ouroboros.pause_notices import COUNTERS_STAND, EFFECTS_STAND, FILES_MAY_DIFFER, TOOLS_ENDED, pause_hold_facts as _hold_row

log = logging.getLogger(__name__)

# Rails (which monetary stop produced the pause). GRACEFUL_RAILS are the
# planning stops an explicit Resume may refresh (Q10); the others are hard
# money and need an owner increase before any grant validates.
RAIL_GLOBAL_EXHAUSTED = "global_exhausted"
RAIL_DISPATCH_REFUSED = "dispatch_refused"
RAIL_GRACEFUL_CEILING = "graceful_ceiling"
RAIL_WRAPUP_LAST_FIT = "wrapup_last_fit"
RAIL_SOFT_LAND = "soft_land"
GRACEFUL_RAILS = frozenset({RAIL_GRACEFUL_CEILING, RAIL_WRAPUP_LAST_FIT, RAIL_SOFT_LAND})
# The owner's Pause of a whole tree (``owner_pause.py``) is not a monetary stop:
# it rides the SAME exact checkpoint, park and grant, under reason ``owner``, and never requests a stop of work already sent.
from ouroboros.owner_pause import RAIL_OWNER_PAUSE, REASON_OWNER  # noqa: E402
# The model's own COLD sleep (``model_sleep``) rides the same park too; only its
# selected sources, through the supervisor's sleep-wake policy, wake it.
RAIL_MODEL_SLEEP = "model_sleep"
REASON_SLEEP = "sleep"
# Unreadable billing/control authority is no money fact (owner 2026-10-14, ab53/00a5 = A): a member park, runs observed.
RAIL_BILLING_AUTHORITY, RAIL_CONTROL_AUTHORITY, REASON_AUTHORITY = "billing_authority_unreadable", "control_authority_unreadable", "authority"
RAILS = GRACEFUL_RAILS | {RAIL_GLOBAL_EXHAUSTED, RAIL_DISPATCH_REFUSED, RAIL_OWNER_PAUSE, RAIL_MODEL_SLEEP,
                          RAIL_BILLING_AUTHORITY, RAIL_CONTROL_AUTHORITY}
_RAIL_REASONS = {RAIL_OWNER_PAUSE: REASON_OWNER, RAIL_MODEL_SLEEP: REASON_SLEEP,
                 RAIL_BILLING_AUTHORITY: REASON_AUTHORITY, RAIL_CONTROL_AUTHORITY: REASON_AUTHORITY}

STATE_PAUSING = "pausing"
STATE_PAUSED = "paused"
STATE_RESUME_GRANTED = "resume_granted"
STATE_RESUMED = "resumed"
LIVE_PAUSE_STATES = frozenset({STATE_PAUSING, STATE_PAUSED, STATE_RESUME_GRANTED})

RESUME_POLICY = "owner_resume_same_id"
REASON_CODE, OWNER_REASON_CODE, AUTHORITY_REASON_CODE = "budget_paused", "owner_paused", "authority_paused"


class BudgetPauseRequested(Exception):
    """The pause record is durable; unwind the loop WITHOUT a terminal.

    Carries the durable pause row. The worker must not emit ``task_done`` or a
    Main final for this task; the supervisor owns the queue transition.
    """

    def __init__(self, pause: Dict[str, Any]) -> None:
        super().__init__(f"budget pause {pause.get('pause_id', '')} ({pause.get('rail', '')})")
        self.pause = dict(pause)


# --- process-local dispatch fence ------------------------------------------------

_FENCE_LOCK = threading.Lock()
_FENCED: set[str] = set()


def begin_dispatch_fence(task_id: str) -> None:
    """Close NEW physical sends for ``task_id`` in this process (idempotent)."""
    tid = str(task_id or "").strip()
    if not tid:
        return
    with _FENCE_LOCK:
        _FENCED.add(tid)


def end_dispatch_fence(task_id: str) -> None:
    with _FENCE_LOCK:
        _FENCED.discard(str(task_id or "").strip())


def dispatch_fenced(task_id: str) -> bool:
    """Whether a NEW send under ``task_id`` must be refused right now."""
    tid = str(task_id or "").strip()
    if not tid:
        return False
    with _FENCE_LOCK:
        return tid in _FENCED


# The real future and explicit callback holds own physical completion. Caller
# release transfers a tail before returning; attempt cleanup only prunes joined rows.
_TOOL_LOCK = threading.Lock()
_TOOL_FUTURES: Dict[str, Dict[str, Dict[str, Any]]] = {}


def tool_scope_key(ctx: Any, *, attempt: Optional[int] = None) -> str:
    """Canonical task ATTEMPT; an unbound call has no shared registry scope."""
    from ouroboros.owner_pause import _member_coordinates
    from ouroboros.model_wait import current_model_wait
    root, _tree, task = _member_coordinates(ctx)
    owner = current_model_wait()
    if attempt is None:
        attempt = owner.attempt if owner is not None and owner.task_id == task else getattr(ctx, "task_attempt", 1)
    return f"{pathlib.Path(root).resolve() if root else ''}|{task}|{int(attempt or 1)}" if task else ""


def _row_settled_locked(row: Dict[str, Any]) -> bool:
    # Future.result can precede passive done callbacks. Actual future completion
    # is sufficient only when every real callback/runner/caller hold is gone.
    future = row.get("future")
    done = row.get("done") or future is not None and future.done()
    return bool(done) and int(row.get("holds") or 0) <= 0


def _finish_tool_row(row: dict) -> None:
    with _TOOL_LOCK:
        if not _row_settled_locked(row):
            return
    outcome = row.get("outcome")
    if outcome is not None:
        from ouroboros.tool_custody import settle_invocation
        settle_invocation(outcome)
    with _TOOL_LOCK:
        if row.get("forgotten"):
            rows = _TOOL_FUTURES.get(row["scope"], {})
            if rows.get(row["operation_id"]) is row:
                rows.pop(row["operation_id"])
            if not rows:
                _TOOL_FUTURES.pop(row["scope"], None)
        row["settled"].set()


def _hold_tool_row(row: dict) -> Callable[[], None]:
    with _TOOL_LOCK:
        row["holds"] += 1
        row["settled"].clear()
    released = False
    def release():
        nonlocal released
        with _TOOL_LOCK:
            if released:
                return
            released = True
            row["holds"] -= 1
        _finish_tool_row(row)
    return release


def _new_tool_row(ctx: Any, operation_id: str, tool: str, *, outcome=None) -> dict:
    scope = tool_scope_key(ctx)
    row = {"operation_id": operation_id, "tool": tool, "future": None,
           "settled": threading.Event(), "holds": 0, "done": False,
           "scope": scope, "outcome": outcome}
    with _TOOL_LOCK:
        rows = _TOOL_FUTURES.setdefault(scope, {}) if scope else {}
        for op in [op for op, prior in rows.items() if prior["settled"].is_set()]:
            rows.pop(op, None)
        rows[operation_id] = row
    return row


def _bind_tool_future(row: dict, future: Any) -> None:
    with _TOOL_LOCK:
        row["future"] = future
    def done(_future):
        with _TOOL_LOCK:
            # Holds may outlive a completed tool. Its callbacks and traceback belong to the caller.
            row["done"], row["future"] = True, None
        _finish_tool_row(row)
    future.add_done_callback(done)


def _tool_owner_release(row: dict) -> Callable[[], None]:
    release = _hold_tool_row(row)
    released = False
    def finish():
        nonlocal released
        if released:
            return
        released = True
        with _TOOL_LOCK:
            future = row.get("future")
            joined = (row.get("done") or future is not None and future.done()) and row["holds"] == 1
        try:
            if not joined and row.get("outcome") is not None:
                from ouroboros.tool_custody import retain_invocation
                retain_invocation(row["outcome"])
        except Exception:
            log.warning("Tool tail could not transfer; its caller remains live until physical join", exc_info=True)
            release()
            # No logical timeout/control wait here: it would abandon this tail
            # again. Direct Stop remains cooperative; Panic/process exit is independent.
            try:
                if future is not None:  # else it already finished and only its holds remain
                    future.exception()  # physical join, without adopting its result or exception
            except Exception:  # a cancelled-before-entry Future has also finished
                pass
            _finish_tool_row(row)  # passive done callbacks need not have run
            row["settled"].wait()  # only actual callback/runner holds may remain
        finally:
            release()
    return finish


def register_tool_future(ctx: Any, operation_id: str, tool: str, future: Any) -> Callable[[], None]:
    """Observe a caller's real future, pinned until its handling/late hold ends."""
    if future is None or not operation_id or not str(getattr(ctx, "task_id", "") or ""):
        return lambda: None
    row = _new_tool_row(ctx, str(operation_id), str(tool))
    release = _tool_owner_release(row)
    _bind_tool_future(row, future)
    return release


def hold_tool_settlement(ctx: Any, operation_id: str) -> Callable[[], None]:
    """Pin real callback effects before attaching, while the caller still owns them."""
    with _TOOL_LOCK:
        row = _TOOL_FUTURES.get(tool_scope_key(ctx), {}).get(str(operation_id or ""))
    return _hold_tool_row(row) if row is not None else lambda: None


def forget_tool_scope(ctx: Any, *, attempt: Optional[int] = None) -> None:
    """Prune settled observations; a logical exit never erases a physical tail."""
    with _TOOL_LOCK:
        scope = tool_scope_key(ctx, attempt=attempt)
        rows = _TOOL_FUTURES.get(scope, {})
        for row in rows.values():
            row["forgotten"] = True
        for op in [op for op, row in rows.items() if row["settled"].is_set()]:
            rows.pop(op, None)
        if not rows:
            _TOOL_FUTURES.pop(scope, None)


def drain_local_tool_futures(ctx: Any, *, timeout_sec: float) -> Dict[str, Any]:
    """Observe this attempt's real futures and callback holds without settling them.

    A retained caller pin also stays unsettled until late ownership is decided.
    """
    with _TOOL_LOCK:
        rows = list(_TOOL_FUTURES.get(tool_scope_key(ctx), {}).values())
    deadline = time.monotonic() + max(0.0, float(timeout_sec or 0.0))
    settled: List[Dict[str, str]] = []
    unsettled: List[Dict[str, str]] = []
    for row in rows:
        fact = {"operation_id": row["operation_id"], "tool": row["tool"]}
        remaining = max(0.0, deadline - time.monotonic())
        if row["settled"].wait(remaining):
            settled.append(fact)
        else:
            unsettled.append({**fact, "state": "running"})
    return {"drained": not unsettled, "registry": "ok", "settled": settled, "unsettled": unsettled}


# --- program counter ---------------------------------------------------------------

def pending_tool_call_ids(messages: List[Dict[str, Any]]) -> List[str]:
    """Tool calls of the LAST assistant batch that have no recorded result.

    A missing result row is NOT proof the call never ran (a timeout or an
    exception after the effect, a parallel batch cut mid-way). These ids are
    therefore recorded as EXECUTION-UNKNOWN: a resume restores cognition only,
    never re-executes them, and says that of each.
    """
    last_assistant = None
    for index in range(len(messages) - 1, -1, -1):
        row = messages[index]
        if isinstance(row, dict) and row.get("role") == "assistant":
            last_assistant = index
            break
    if last_assistant is None:
        return []
    calls = messages[last_assistant].get("tool_calls") or []
    wanted = [str(call.get("id") or "") for call in calls if isinstance(call, dict) and call.get("id")]
    if not wanted:
        return []
    answered = {
        str(row.get("tool_call_id") or "")
        for row in messages[last_assistant + 1:]
        if isinstance(row, dict) and row.get("role") == "tool"
    }
    return [call_id for call_id in wanted if call_id not in answered]


# --- external custody (owner Q8): ``external_runs`` owns the one observer ------------

from ouroboros.external_runs import (  # noqa: E402,F401 -- the pause's historical import surface
    ANY_MAY_STILL_RUN, EXTERNAL_RUNNING, EXTERNAL_STOP_CONFIRMED, EXTERNAL_STOP_REQUESTED, EXTERNAL_STOP_UNKNOWN,
    STOP_POLICIES, STOP_POLICY_ALL, STOP_POLICY_OBSERVE, STOP_POLICY_TASK_OWNED,
    episode_fields, held_run_lines, observe_task_runs, owner_pause_runs, passed_reviews_notice, task_owned_runs_open,
)
from ouroboros.review_operation import drain_local_review_attempts  # noqa: E402


def local_producer_observation(ctx: Any, *, timeout_sec: float, spare_detached: bool = False) -> Dict[str, Any]:
    """Fence, then OBSERVE every local producer this task still owns.

    Review attempts retain their ``review_custody`` owners; tool futures retain
    their callback holds. This sends or settles nothing. Paid acceptance identity
    stays in the checkpoint, so Resume continues the same panel. While not
    ``quiescent`` the task stays fenced/nonterminal and keeps its native worker.
    """
    from ouroboros import custody_owed  # a write still owed is named, never certified; quiescence is physical
    review = drain_local_review_attempts(str(ctx.task_id), timeout_sec=timeout_sec, spare_detached=spare_detached)
    tool_futures = drain_local_tool_futures(ctx, timeout_sec=timeout_sec)
    return {
        "dispatch_fence": "closed", "review_attempts": review,
        "tool_futures": tool_futures,
        "quiescent": bool(review.get("drained")) and review.get("registry") == "ok"
                     and bool(tool_futures.get("drained")),
        "publication_pending": custody_owed.labels() if custody_owed.drain() else []}


# --- durable row --------------------------------------------------------------------

class BudgetPauseSuperseded(ValueError):
    """A compare-and-set lost: a newer pause, state, grant or wait owns the row."""


def set_budget_pause(root: Any, task_id: str, row: Dict[str, Any],
                     expected_pause_id: Optional[str] = None, *,
                     expected_state: Any = None,
                     expected_grant_id: Optional[str] = None,
                     expected_request: Optional[dict] = None,
                     expected_owner_wait: Optional[Dict[str, Any]] = None, row_update: Any = None) -> Dict[str, Any]:
    """CAS the pause; optional warm-sleep retention transfers its exact wait.

    ``expected_owner_wait`` matches the full wait, retaining it without moving its source. ``row_update`` shares the write.
    Pause, state, grant and request compare under lock; mismatch raises ``BudgetPauseSuperseded`` (#1196).
    ``None`` skips a comparison; an empty grant id means no grant. Direct ``park_task`` stays a sibling until resume or abandon."""
    from ouroboros.task_results import (
        _TRULY_TERMINAL_STATUSES, require_writable_task_result_schema, stamp_task_result_schema,
    )
    expected_states = ({expected_state} if isinstance(expected_state, str) else set(expected_state)
                       if expected_state is not None else None)
    pause_row = dict(row)
    park_task = pause_row.pop("park_task", None)

    def update(current: dict) -> dict:
        require_writable_task_result_schema(current)
        if not current.get("status") or current.get("task_id") != task_id:
            raise ValueError("budget pause requires its lifecycle owner's task result")
        if current.get("status") in _TRULY_TERMINAL_STATUSES:
            raise ValueError("a terminal task cannot be budget-paused")
        if expected_owner_wait is not None and current.get("owner_wait") != expected_owner_wait:
            raise BudgetPauseSuperseded("sleep checkpoint changed before retention")
        old = current.get("budget_pause") or {}
        if expected_request is not None and (current.get("status") == "cancel_requested" or
                any(old.get(k) != expected_request.get(k) for k in ("pause_id", "task_attempt", "state", "source_ref"))):
            raise BudgetPauseSuperseded("pause request changed during checkpoint recovery")
        if expected_pause_id is not None and str(old.get("pause_id") or "") != expected_pause_id:
            raise BudgetPauseSuperseded("budget pause identity changed")
        if expected_states is not None and str(old.get("state") or "") not in expected_states:
            raise BudgetPauseSuperseded(f"budget pause state changed: {old.get('state')!r} is not {sorted(expected_states)}")
        if expected_grant_id is not None and str((old.get("grant") or {}).get("grant_id") or "") != str(expected_grant_id):
            raise BudgetPauseSuperseded("budget pause grant changed")
        retained_wait = ({"owner_wait": {**expected_owner_wait, "state": "retained"}}
                         if expected_owner_wait is not None else {})
        from ouroboros.pause_notices import notice_fields
        notice = (notice_fields(current, root, task_id, str(pause_row.get("pause_id") or ""), str(pause_row.get("reason")), cause=pause_row.get("cause"))
                  if pause_row.get("state") == STATE_PAUSED and pause_row.get("reason") in {"budget", REASON_AUTHORITY}
                  and (old.get("state") != STATE_PAUSED or old.get("pause_id") != pause_row.get("pause_id")) else {})
        from ouroboros.model_detach import detached_fields
        park = {"park_task": park_task} if isinstance(park_task, dict) else {}
        updated = {**current, **retained_wait, **notice, **detached_fields(current, pause_row), **park, "budget_pause": dict(pause_row)}
        if pause_row.get("state") in {STATE_RESUMED, STATE_ABANDONED}:
            updated.pop("park_task", None)
        if expected_request is not None:
            from ouroboros.task_custody import fence_publication
            fence_publication()
        return stamp_task_result_schema(row_update(updated) if row_update else updated)

    from ouroboros.task_store import patch_document
    patch_document(root, task_id, update)
    if pause_row.get("state") == STATE_RESUMED:
        from ouroboros.peer_channel_queue import wake_for_task_control
        wake_for_task_control(root, task_id=task_id)
    return dict(pause_row)


def saved_budget_pause(result: dict) -> dict:
    """Recover the cause from a legacy host-issued message on its own rail."""
    pause = result.get("budget_pause")
    row = dict(pause) if isinstance(pause, dict) else {}
    text, rail = str(row.get("reason_text") or ""), row.get("rail")
    if row.get("reason") != REASON_AUTHORITY or row.get("cause"):
        return row
    cause = ""
    if rail == RAIL_CONTROL_AUTHORITY:
        if text.startswith("root budget fence authority unavailable: "):
            cause = "dispatch_fence_unreadable"
        elif text.startswith(("invalid root budget fence authority: ", "invalid root budget fence row: ")):
            cause = "dispatch_fence_invalid"
        elif text.startswith("control authority unreadable: "):
            saved = text.partition(": ")[2]
            if saved.partition(":")[0] in {"owner_pause_authority_unreadable", "owner_launch_authority_unavailable"}:
                cause = saved
    elif rail == RAIL_BILLING_AUTHORITY and text.startswith("billing group authority unavailable for root ") and text.endswith(")"):
        saved = text.partition(" (unreadable: ")[2][:-1]
        if saved.partition(":")[0] in {"read_failed", "malformed_binding", "start_custody_unreadable"}:
            cause = saved
    if cause:
        row.update(cause=cause, auto_resume=True, resume_policy="authority_readable")
    return row


def budget_pause_row(root: Any, task_id: str) -> Dict[str, Any]:
    from ouroboros.store_hot_facts import controls
    return saved_budget_pause(controls(root, str(task_id)))


def death_returns_to_pause(row: Dict[str, Any], attempt: Any) -> bool:
    """Worker health recovers this attempt's live unconsumed pause instead of completing the task."""
    grant = row.get("grant") if isinstance(row.get("grant"), dict) else {}
    return bool(str(row.get("state") or "") in LIVE_PAUSE_STATES
                and int(row["task_attempt"]) == int(attempt) and not grant.get("consumed_at"))


# --- the pause itself -----------------------------------------------------------------

# How often a HOLD re-reads the task's EXISTING controls and re-observes its
# producers. A poll interval, not a timeout and not a settings key: nothing
# ends because of it, and no clock of this module's own bounds the hold.
_HOLD_POLL_SEC = 0.5

HOLD_PRODUCERS_UNSETTLED = "local_producers_unsettled"
HOLD_PAUSE_RECORD_UNWRITABLE = "pause_record_unwritable"
HOLD_CHECKPOINT_UNWRITABLE = "continuation_source_unwritable"
HOLD_COLD_WRITERS_UNSETTLED = "cold_sleep_writers_unsettled"
# A Resume whose grant consumption could not be published: the grant and the
# checkpoint stay exactly as the durable row carries them; the task HOLDS.
HOLD_GRANT_CONSUMPTION_UNWRITABLE = "resume_grant_consumption_unwritable"
# A ``pausing`` row the task's own controls ended before it became a pause.
STATE_ABANDONED = "abandoned"


class ColdSleepWritersUnsettled(ValueError):
    """A fresh cold-sleep census still has writers; no source write failed."""


class ColdDetachBlocked(ValueError):
    """A background handoff's final census still finds work: it stays awake instead of holding."""


# The control families that end a HOLD, named exactly: owner Stop/cancel, Panic,
# an explicit deadline and the finite lifetime. A "finalize now" request or a
# closed wait is NEITHER a stop NOR a bound, and must not abort a pause the
# fence has already committed to — the checkpoint is what preserves that work.
_HOLD_ENDING_CONTROLS = frozenset(
    {"cancelled", "panic", "deadline", "execution_deadline", "absolute_ceiling"})


def _hold_control_reason(ctx: Any) -> str:
    """The task's EXISTING controls, read during a hold. This adds none of its own.

    A live model wait already owns Stop/Panic, cancel intent, owner deadlines
    and the finite lifetime; its reader answers first. The task's
    cancel intents are consulted either way, so a Stop
    still lands when no wait is bound or when the wait reports something else.
    """
    try:
        from ouroboros.model_wait import current_model_wait

        waiter = current_model_wait()
        if waiter is not None:
            reason = str(waiter.control_reason() or "")
            if reason in _HOLD_ENDING_CONTROLS:
                return reason
    except Exception:
        log.debug("Model-wait control reader unavailable during a budget pause hold", exc_info=True)
    try:
        root = pathlib.Path(getattr(ctx, "budget_drive_root", None) or ctx.drive_root)
        from ouroboros.cancel_intents import cancel_pending

        from ouroboros.store import acquisition_budget
        with acquisition_budget(0):
            if cancel_pending(root, str(ctx.task_id)):
                return "cancelled"
    except Exception:
        log.debug("Owner stop readers unavailable during a budget pause hold", exc_info=True)
    return ""


def _publish_hold(ctx: Any, row: Dict[str, Any]) -> None:
    """Announce one hold transition on the EXISTING worker->supervisor path.

    ``task_checkpoint`` is forwarded live and persisted to ``events.jsonl`` by
    the supervisor's nested log branch, so a retained hold reaches the owner as
    a fact instead of reading as a silent stall. Called on CHANGE only: a poll
    interval is not a ledger cadence.
    """
    try:
        from ouroboros.loop_messages import _emit_checkpoint_event

        task_id = str(ctx.task_id)
        _emit_checkpoint_event(
            getattr(ctx, "event_queue", None), task_id,
            pathlib.Path(ctx.drive_root) / "logs",
            {"checkpoint_kind": "budget_pause_hold", "owner_visible": True,
             "toast_once": f"{task_id}:budget-pause-hold:{row.get('hold_reason') or row.get('ended_by') or ''}",
             **row},
        )
    except Exception:
        log.debug("Budget pause hold could not be published for %s",
                  getattr(ctx, "task_id", ""), exc_info=True)


def _exact_continuation_row(limit_ctx: Any, ctx: Any, *, pause_id: str, rail: str, scope: str,
                            reason_text: str, root_task_id: str, fault: dict,
                            local: Dict[str, Any], context_view: tuple | None = None, delivery_candidate: bool = False) -> Dict[str, Any]:
    """Observe external custody, store the ONE continuation source, build the row."""
    from ouroboros.loop_output_exhaustion import pause_round
    from ouroboros.owner_wait import continuation_state, pause_resume_point, store_continuation_source
    from ouroboros.pause_notices import observe_pause_save

    if rail == RAIL_MODEL_SLEEP:  # its own work only: a sleep never fences or waits for its tree's members
        from ouroboros.model_detach import is_detach
        from ouroboros.model_sleep import cold_blockers

        if blockers := cold_blockers(ctx, allow_transfer=True):  # a handoff stays awake; a sleep holds
            raise (ColdDetachBlocked if is_detach(getattr(ctx, "_model_sleep", None)) else ColdSleepWritersUnsettled)(
                f"{HOLD_COLD_WRITERS_UNSETTLED}: {blockers}")
    # Owner Q8, loop side: resolve THIS context's custody root, then share the
    # one observer body with the grant. A root that cannot be resolved is the
    # same typed ``custody_read=failed`` fact as an unreadable store.
    root, read_error = "", ""
    try:
        from ouroboros import delegate_custody as custody

        root = custody.custody_root(ctx)
    except Exception as exc:
        log.warning("External custody root unresolvable at budget pause", exc_info=True)
        read_error = f"{type(exc).__name__}: {str(exc)[:200]}"
    owner = rail == RAIL_OWNER_PAUSE
    reason = _RAIL_REASONS.get(rail, "budget")
    # Owner 2026-10-07 fork 1 = A: the owner's Pause stops the task's own runs at
    # once (work retained by the engine) and lets its started critics finish; the
    # budget rail stops every run; a cold sleep and an authority pause observe only.
    policy = (STOP_POLICY_TASK_OWNED if owner else STOP_POLICY_ALL if reason == "budget"
              else STOP_POLICY_OBSERVE)
    external = observe_task_runs(root, str(ctx.task_id), reason="budget_pause_uncovered_cost",
                                 read_error=read_error, stop_policy=policy)
    messages = limit_ctx.messages
    trace = limit_ctx.llm_trace if isinstance(limit_ctx.llm_trace, dict) else {}
    point = pause_resume_point(limit_ctx, ctx, delivery_candidate=delivery_candidate)
    # The rail already stamped its terminal projection on the live usage, a hold leaves its
    # own transient row there, and the round's started stamp is a monotonic reading the pause
    # would stretch into the round's duration; none may travel into the resumed loop.
    usage_for_state = {key: value for key, value in limit_ctx.accumulated_usage.items()
                       if key not in ("execution_status", "reason_code",
                                      "_best_effort_extracted", "budget_pause_hold", "_llm_round_started")}
    state = {
        **continuation_state(ctx, messages, trace, usage_for_state, pause_round(limit_ctx),
                             list((getattr(limit_ctx, "own_view", None) or (limit_ctx.tool_schemas,))[-1] or []), set(limit_ctx.owner_msg_seen or ()), context_view=context_view),
        "pause_id": pause_id, "reason": reason, "rail": rail, "scope": scope,
        "resume_point": point, "external_runs": external, "local_producers": local,
    }
    with observe_pause_save(fault, "continuation_source_store"):
        source = store_continuation_source(ctx, state, "budget-pause-" + pause_id)
    cost_ceiling = getattr(ctx, "_cost_ceiling", None)
    physical_calls = None
    try:
        from ouroboros.usage_accounting import usage_breakdown

        budget_root = getattr(ctx, "budget_drive_root", None) or ctx.drive_root
        breakdown = usage_breakdown(pathlib.Path(budget_root), task_id=str(ctx.task_id))
        if not breakdown.get("integrity_degraded"):
            physical_calls = int(breakdown.get("physical_calls") or 0)
    except Exception:
        log.debug("Physical call count unavailable at budget pause", exc_info=True)
    settlement = {}
    if owner:
        # Never a false settlement: a checkpoint over the task's OWN runs still
        # running is an intermediate save; the settle tick re-observes until
        # every task-owned stop is confirmed (an unreadable custody store is
        # unsettled too). A started critic the Pause lets finish is not the
        # member's sent work: it is listed, never waited for.
        from ouroboros.owner_pause import SETTLEMENT_EXTERNAL_RUNNING, SETTLEMENT_SETTLED

        settlement = {"settlement": SETTLEMENT_EXTERNAL_RUNNING if task_owned_runs_open(external)
                      else SETTLEMENT_SETTLED, **episode_fields({}, external, starts=True),  # this Pause's participants
                      "owner_fence_id": str(getattr(ctx, "_owner_pause_fence_id", "") or "")}
    sleep = getattr(ctx, "_model_sleep", None) if reason == REASON_SLEEP else None
    if isinstance(sleep, dict):
        # What the supervisor's sleep-wake policy reads: the selected sources and
        # the mailbox ids this loop had already seen (never a second latch).
        settlement = {"sleep": dict(sleep), "sleep_seen": sorted(set(limit_ctx.owner_msg_seen or ()))}
    row = {
        "pause_id": pause_id, "state": STATE_PAUSING, "reason": reason,
        **settlement,
        "pause_generation": int(getattr(ctx, "_budget_pause_generation", 0) or 0),
        "rail": rail, "scope": str(scope or "global"),
        "root_task_id": root_task_id,
        "reason_text": str(reason_text or ""),
        "task_attempt": int(ctx.task_attempt or 1),
        "is_direct_chat": bool(getattr(ctx, "is_direct_chat", False)),
        "source_ref": source,
        "execution_drive_root": str(ctx.drive_root),
        "started_at": getattr(ctx, "task_started_at", None),
        "paused_at": time.time(),
        "paused_duration_sec": float(getattr(ctx, "_budget_paused_sec", 0.0) or 0.0),
        "resume_point": point,
        "cost_ceiling": asdict(cost_ceiling) if cost_ceiling is not None else None,
        "external_runs": external, "local_producers": local,
        "physical_calls": physical_calls,
        "exact_continuation": True, "replay_safe": False, "auto_resume": False,
        "resume_policy": RESUME_POLICY,
        "model_wait_quota_clock": (state.get("model_wait") or {}).get("quota_clock", {}),
    }
    if reason in (REASON_SLEEP, REASON_AUTHORITY):  # sent ordinary runs pass to the body's exact custody
        from ouroboros.sleep_custody import custody_project, request_fields, seen_interactions
        row["project_id"] = custody_project(ctx)
        try:
            transfer = request_fields(ctx, row)
        except ValueError as exc:  # an unbound or unknown sent run: ambiguous custody holds, never releases
            raise ColdSleepWritersUnsettled(f"{HOLD_COLD_WRITERS_UNSETTLED}: {exc}") from exc
        if transfer:
            row["external_custody"] = transfer
            if reason == REASON_SLEEP:  # what the sleep's notifications already exposed, never consumption
                row["sleep"] = {**row["sleep"], "interaction_seen": seen_interactions(ctx, transfer["runs"])}
    return row


def request_pause(limit_ctx: Any, *, rail: str, scope: str, reason_text: str,
                  root_task_id: str = "", context_view: tuple | None = None, cause: str = "",
                  delivery_candidate: bool = False, spare_detached_reviews: bool = False) -> None:
    """Fence, save and unwind only after producer quiescence and a stored source.

    Unsettled producers/ambiguous transfer retain the worker and typed pausing hold;
    no paid wrap-up or durable pause is invented. Stop/Panic/deadline/cancel end it.
    Ineligibility or a definite authority-rail save failure returns unavailable;
    other save failures hold. A background handoff whose final census finds work stays awake.
    """
    ctx = getattr(getattr(limit_ctx, "tools", None), "_ctx", None)
    if ctx is None or rail not in RAILS:
        return None
    # Missing owner/id/root is reported, not parked. Direct chat binds direct_owner_wait at the pooled seam;
    from ouroboros.presence_carrier import saves_exact_pause  # a moved Presence turn needs no callback (#2566)
    ineligible = ("no_continuation_owner" if not (callable(getattr(ctx, "owner_wait_callback", None))
                                                  or saves_exact_pause(ctx, rail))
                  else "no_task_id" if not str(getattr(ctx, "task_id", "") or "")
                  else "no_durable_root" if not (getattr(ctx, "budget_drive_root", None)
                                                 or getattr(ctx, "drive_root", None))
                  else "")
    usage, authority = limit_ctx.accumulated_usage, _RAIL_REASONS.get(rail) == REASON_AUTHORITY
    if ineligible:
        usage["exact_pause_unavailable"] = ineligible
        return None
    task_id = str(ctx.task_id)
    # ONE tree for the seed's launch lock and the durable row: an explicit root (a refused
    # dispatch's group) verbatim, else ``member_fence``'s (a ToolContext has no root field).
    from ouroboros.owner_pause import LaunchBusy, _member_coordinates

    root_task_id = str(root_task_id or _member_coordinates(ctx)[1] or task_id)
    begin_dispatch_fence(task_id)
    setattr(ctx, "_budget_pausing", True)
    pause_id = uuid.uuid4().hex
    root = pathlib.Path(ctx.budget_drive_root or ctx.drive_root)
    # Pool dispatch writes RUNNING; direct chat has a stub only with an origin ref.
    # Pause projects onto that row: merge-write an absent stub, never replace one.
    # Unknown is not absent. The seed below meets any remaining write/read fault;
    # it holds, or reports the authority rail unavailable, never inventing a pause.
    from ouroboros.task_results import STATUS_RUNNING, load_task_result, write_task_result

    try:
        pausable_row = bool(load_task_result(root, task_id, strict=False))
    except Exception:
        pausable_row = True
    if not pausable_row:
        try:
            chat_id = getattr(ctx, "current_chat_id", None)
            write_task_result(
                root, task_id, STATUS_RUNNING,
                **({"chat_id": int(chat_id)} if chat_id not in (None, "") else {}),
                _is_direct_chat=bool(getattr(ctx, "is_direct_chat", False)),
                result="Task is pausing; its exact continuation is being stored.",
            )
        except Exception:
            log.debug("Pausable result row for %s could not be written ahead of the seed", task_id, exc_info=True)
    # Grants/handoffs/revocations bind pause id AND monotonic generation, not an old pause.
    # An unreadable row yields provisional generation 1, not past-state evidence;
    # the seed write below still encounters that fault.
    try:
        generation = int(budget_pause_row(root, task_id).get("pause_generation") or 0) + 1
    except Exception:
        generation = 1
    setattr(ctx, "_budget_pause_generation", generation)
    # Durable "pausing" FIRST (before any wait), so a death while the task is
    # still settling meets the crash-retry fence instead of a replay.
    # Direct-turn ``park_task`` sits as a sibling field outside ``budget_pause`` so hot SQLite columns stay tiny.
    carrier = getattr(getattr(ctx, "model_wait_context", None), "task", None)
    park_task = (parkable_direct_task(carrier) if isinstance(carrier, dict)
                 and carrier.get("id") == task_id and (carrier.get("_is_direct_chat") or carrier.get("_presence_turn")) else None)
    from ouroboros.pause_notices import authority_envelope, observe_pause_save, pause_save_failure
    envelope = authority_envelope(cause) if cause and authority else {}  # a Safety record's waits for Resume
    seed = {"pause_id": pause_id, "state": STATE_PAUSING,
            "reason": _RAIL_REASONS.get(rail, "budget"), "rail": rail,
            "pause_generation": generation,
            "scope": str(scope or "global"), "task_attempt": int(ctx.task_attempt or 1),
            "source_ref": None, "started_at": getattr(ctx, "task_started_at", None),
            "pausing_since": time.time(), "exact_continuation": True,
            "replay_safe": False, "auto_resume": False, **envelope}
    seed_write = {**seed, "park_task": park_task}  # the one row every contended retry of the seed offers again
    hold: Dict[str, Any] = {}
    prepared: Optional[Dict[str, Any]] = None
    published, opened, interrupted = "", False, None
    from ouroboros.model_wait import ModelWaitInterrupted  # a typed transfer control ends the hold as itself, at once
    while True:
        fault, save_error = {}, None
        control = interrupted.control_reason if interrupted is not None else _hold_control_reason(ctx)
        if control:
            # The owner's own control, not a monetary decision. No durable pause
            # was reached, so the opened row is closed as abandoned (typed, never
            # silent) and the task leaves on its existing control rail. The fence
            # stays CLOSED: a stopped task does not buy a wrap-up call out of this path.
            try:
                current = budget_pause_row(root, task_id)
                if current.get("pause_id") == pause_id:
                    set_budget_pause(root, task_id, {**current, "state": STATE_ABANDONED,
                                                     "abandon_reason": f"hold_ended_by_control:{control}",
                                                     "abandon_detail": hold, "abandoned_at": time.time()},
                                     expected_pause_id=pause_id)
            except Exception:
                log.warning("Abandoned pausing row for %s could not be closed", task_id, exc_info=True)
            setattr(ctx, "_budget_pausing", False)
            usage["exact_pause_unavailable"] = "hold_ended_by_control"
            usage["budget_pause_hold"] = {**hold, "ended_by": control}
            _publish_hold(ctx, {"pause_id": pause_id, "rail": rail, "state": "hold_ended",
                                "hold_reason": str(hold.get("hold_reason") or ""),
                                "ended_by": control})
            raise interrupted or ModelWaitInterrupted(control)
        if not opened:
            try:
                from ouroboros.owner_pause import launch_lock

                # Close durable cold-tree admission before quiescence, releasing the lock before observation or wait.
                with launch_lock(root, root_task_id), observe_pause_save(fault, "pause_row_write"):
                    set_budget_pause(root, task_id, seed_write)
                opened = True
            except Exception as exc:
                save_error = exc
                hold = _hold_row(HOLD_PAUSE_RECORD_UNWRITABLE, exc=exc)
                hold["retryable_contention"] |= isinstance(exc, LaunchBusy) and exc.reason == "contention"
        if opened:
            try:
                local = local_producer_observation(ctx, timeout_sec=_HOLD_POLL_SEC, **(
                    {"spare_detached": True} if spare_detached_reviews else {}))
            except Exception as exc:
                # An observation that raised proves nothing about quiescence.
                local = {"quiescent": False, "observation_error": f"{type(exc).__name__}: {exc}"}
            if not local.get("quiescent"):
                # A snapshot prepared under an earlier quiescence is stale once a
                # producer is live again: the next quiescence re-observes custody.
                prepared = None
                hold = _hold_row(HOLD_PRODUCERS_UNSETTLED, detail=local)
            else:
                try:
                    if prepared is None:
                        prepared = _exact_continuation_row(
                            limit_ctx, ctx, pause_id=pause_id, rail=rail, scope=scope,
                            reason_text=reason_text, root_task_id=root_task_id, local=local, context_view=context_view,
                            delivery_candidate=delivery_candidate, fault=fault)
                        prepared.update(envelope)
                    # A publication that failed is retried with the SAME prepared
                    # snapshot: its custody stop requests and its stored source are
                    # one observation, not one per poll.
                    if prepared.get("external_custody"):
                        from ouroboros.sleep_custody import confirm_release
                        row = confirm_release(ctx, prepared, seed, control=_hold_control_reason)
                        if row is None:
                            usage.pop("budget_pause_hold", None)
                            if authority:  # withdrawn: no pause stands; the caller ends the work truthfully
                                return usage.update(exact_pause_unavailable="external_custody_unconfirmed")
                            limit_ctx.messages.append({"role": "user", "content": (
                                "[SYSTEM NOTICE]\nCold sleep was not taken: transfer was not confirmed or a Pause won. "
                                "The exact sleep request was withdrawn; your external work remains yours.")})
                            return
                    else:
                        with observe_pause_save(fault, "pause_row_publication"):
                            set_budget_pause(root, task_id, prepared, expected_pause_id=pause_id)
                        row = prepared
                    break
                except ColdDetachBlocked as exc:
                    try:
                        with observe_pause_save(fault, "pause_row_close"):
                            set_budget_pause(root, task_id, {**seed, "state": STATE_ABANDONED,
                                "abandon_reason": "cold_detach_blocked", "abandoned_at": time.time()},
                                expected_pause_id=pause_id, expected_state=STATE_PAUSING)
                    except Exception as write_error:
                        save_error = write_error
                        hold = _hold_row(HOLD_PAUSE_RECORD_UNWRITABLE, exc=write_error)
                    else:
                        end_dispatch_fence(task_id)
                        ctx._budget_pausing, ctx._model_sleep = False, None
                        usage.pop("budget_pause_hold", None)
                        limit_ctx.messages.append({"role": "user", "content": "[SYSTEM NOTICE]\nThe background "
                            f"handoff was not taken: {exc}. You stay awake."})
                        return
                except ColdSleepWritersUnsettled as exc:
                    hold = _hold_row(HOLD_COLD_WRITERS_UNSETTLED, exc=exc)
                except ModelWaitInterrupted as exc:  # the task's own control, raised during the transfer
                    interrupted = exc
                    continue
                except Exception as exc:  # a transfer already in flight is ambiguous custody: it holds
                    save_error = exc
                    hold = _hold_row(HOLD_COLD_WRITERS_UNSETTLED if (prepared or {}).get("external_custody")
                                     else HOLD_CHECKPOINT_UNWRITABLE, exc=exc)
        if (authority and hold.get("hold_reason") in {HOLD_PAUSE_RECORD_UNWRITABLE, HOLD_CHECKPOINT_UNWRITABLE}
                and not (hold.get("retryable_contention") and (not opened or prepared is not None))):
            # Only confirmed save contention retries the same seed/prepared row; other save failures end as infrastructure.
            failure = pause_save_failure(save_error, fault) if save_error is not None else {}
            try:
                if opened:  # the seed is closed typed, keeping any captured source; a broken store may refuse even that
                    set_budget_pause(root, task_id, {**seed, **({"source_ref": prepared.get("source_ref")} if prepared else {}),
                                     "state": STATE_ABANDONED, "abandoned_at": time.time(), "abandon_reason": hold["hold_reason"],
                                     **({"abandon_save_failure": failure} if failure else {})}, expected_pause_id=pause_id)
            except Exception:
                log.warning("Abandoned authority pause row for %s could not be closed", task_id, exc_info=True)
            end_dispatch_fence(task_id)
            ctx._budget_pausing, usage["exact_pause_unavailable"] = False, str(hold["hold_reason"])
            if failure:
                usage["pause_save_failure"] = failure
            return None
        usage["budget_pause_hold"] = dict(hold)
        if str(hold.get("hold_reason") or "") != published:
            # On CHANGE only: a poll interval is neither a log nor a ledger cadence.
            published = str(hold.get("hold_reason") or "")
            log.warning("Budget pause for %s is HELD (fenced, nonterminal): %s %s",
                        task_id, published, hold.get("error") or "")
            _publish_hold(ctx, {"pause_id": pause_id, "rail": rail,
                                "state": STATE_PAUSING, **hold})
        time.sleep(_HOLD_POLL_SEC)
    usage.pop("budget_pause_hold", None)
    usage["reason_code"] = AUTHORITY_REASON_CODE if authority else {
        RAIL_OWNER_PAUSE: OWNER_REASON_CODE, RAIL_MODEL_SLEEP: "model_sleeping"}.get(rail, REASON_CODE)
    usage["execution_status"] = "paused"
    usage["budget_pause"] = {key: row[key] for key in ("pause_id", "rail", "scope", "paused_at", "resume_point")}
    from ouroboros.working_checkpoint import flush_content_acks

    flush_content_acks(ctx)  # stored source + published row hold every drained content entry
    raise BudgetPauseRequested(row)


def enter_owner_pause(limit_ctx: Any, *, delivery_candidate: bool = False, allow_warm: bool = True) -> bool:
    """A member's safe boundary under its root's closed owner fence (``owner_pause``).

    No model round is bought. While reviewers this member already launched
    still run in this process (``review_pause.live_detached_operations``),
    it parks WARM (owner 2026-10-08, full variant): the same author stack and
    worker are retained through the owner-wait carrier with capacity lent, its
    exact continuation is saved, and the explicit Resume returns that same
    stack without waiting for the reviewers — re-parking under a newer Pause.
    Otherwise it enters the SAME exact cold pause the budget rails write,
    under the owner rail — its own runs stopped with their work retained, its
    reviewers' runs observed — and never returns when that pause is saved. A
    member that cannot save an exact pause (no continuation owner or durable
    root) HOLDS warm at this boundary instead, buying nothing, until the
    root's Resume releases the fence or its own Stop/Panic/deadline ends the
    hold. Returns only when the fence is open: True when this stack waited under it (a warm
    park or hold), so a caller holding an answer reads its mail again before the answer leaves.

    ``allow_warm=False`` (a member's retained answer at its first real handoff) skips the
    warm park even when it is available, its save sparing those live reviewers' attempts
    (never held for, never ended): a resumed stack could only re-emit the retained
    text, while the owner's words accepted under this pause must reach the model. The
    cold pause saves the exact continuation (resume_point phase "candidate"), and the ONE
    Resume re-enters the loop, where the ordinary owner-input check turns accepted words
    into a revision round — or, with none, delivers the saved candidate unchanged.
    """
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.owner_pause import wait_member_fence

    ctx, waited = getattr(getattr(limit_ctx, "tools", None), "_ctx", None), False
    while True:
        fence = wait_member_fence(ctx) if ctx is not None else {}
        if not fence:
            return waited
        if fence.get("state") == "unknown":
            raise ModelWaitInterrupted("owner_pause_authority_unreadable")
        setattr(ctx, "_owner_pause_fence_id", str(fence.get("fence_id") or ""))
        try:
            from ouroboros.presence_carrier import saves_exact_pause  # a moved Presence turn's qualified park (#2566)
            from ouroboros.review_pause import live_detached_operations
            detached = live_detached_operations(str(ctx.task_id))
        except Exception:
            log.debug("Live review operations unreadable at the owner pause boundary", exc_info=True)
            detached = []
        if not (allow_warm and detached
                and (callable(getattr(ctx, "owner_wait_callback", None)) or saves_exact_pause(ctx, RAIL_OWNER_PAUSE))):
            break
        from ouroboros.owner_wait import consume_warm_resume, park_owner_pause_warm

        outcome = park_owner_pause_warm(limit_ctx, ctx, fence=fence, detached=detached,
                                       delivery_candidate=delivery_candidate)
        if outcome != "control:owner_resume":
            raise ModelWaitInterrupted(outcome.split(":", 1)[-1] or "owner_pause")
        _hold_until(ctx, limit_ctx.accumulated_usage, "owner_pause_resume_unconsumed",
                    lambda: consume_warm_resume(ctx, limit_ctx.messages))
        waited = True
    # No root argument: ``request_pause`` names the tree the fence above was read from.
    request_pause(limit_ctx, rail=RAIL_OWNER_PAUSE, scope="root", delivery_candidate=delivery_candidate,
                  reason_text="This task tree was paused.", spare_detached_reviews=not allow_warm and bool(detached))
    usage = limit_ctx.accumulated_usage
    published = False
    while wait_member_fence(ctx):
        control = _hold_control_reason(ctx)
        if control:
            raise ModelWaitInterrupted(control)
        if not published:
            published = True
            usage["budget_pause_hold"] = _hold_row(
                "owner_pause_warm_hold", detail=None,
                exc=RuntimeError(str(usage.get("exact_pause_unavailable") or "exact_pause_unavailable")))
            _publish_hold(ctx, {"rail": RAIL_OWNER_PAUSE, "state": STATE_PAUSING,
                                **usage["budget_pause_hold"]})
        time.sleep(_HOLD_POLL_SEC)
    usage.pop("budget_pause_hold", None)
    return True


def _hold_until(ctx: Any, usage: Dict[str, Any], reason: str, attempt: Callable[[], Any], *,
                rail: str = RAIL_OWNER_PAUSE, state: str = STATE_PAUSING, owner_pause_context: Any = None) -> Any:
    """Retry one durable step as a visible typed HOLD; the task's own controls end it. A pre-send
    handoff passes its loop context: between retries the owner's Pause takes that boundary too."""
    published = ""
    while True:
        try:
            result = attempt()
            usage.pop("budget_pause_hold", None)
            return result
        except Exception as exc:
            usage["budget_pause_hold"] = hold = _hold_row(reason, exc=exc)
            if str(hold.get("error") or "") != published:
                published = str(hold.get("error") or "")
                _publish_hold(ctx, {"rail": rail, "state": state, **hold})
            if control := _hold_control_reason(ctx):
                from ouroboros.model_wait import ModelWaitInterrupted

                raise ModelWaitInterrupted(control) from exc
        if owner_pause_context is not None:  # outside the step's catch: an exact park unwinds, Resume retries
            enter_owner_pause(owner_pause_context)
        time.sleep(_HOLD_POLL_SEC)


from ouroboros.model_sleep import enter_cold_sleep  # noqa: E402, F401 -- existing public seam


# Fields of a direct turn's task record that never travel in its pause event:
# the inline image bytes live in the checkpointed transcript or a prestart source, and a
# multi-megabyte base64 blob has no business in the supervisor's event queue or
# the queue snapshot (which whitelists its own fields anyway).
_DIRECT_TASK_EVENT_OMITTED = frozenset({"image_base64"})


def parkable_direct_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """The direct turn's own task record, as the queue may park it (#1196).

    The event carries the record the SAME task id continues under: origin, chat,
    contract, metadata, workspace, attachments and the lane fact all ride it unchanged.
    """
    row = {key: value for key, value in task.items() if key not in _DIRECT_TASK_EVENT_OMITTED}
    row["_is_direct_chat"] = True
    row.setdefault("_attempt", int(task.get("_attempt") or 1))
    row.setdefault("depth", 0)
    return row


def prestart_pause_event(task: Dict[str, Any], error: BaseException, owner: Any) -> Optional[Dict[str, Any]]:
    """Positive no-body evidence for a fresh input; never reclassify a continuation or prior attempt."""
    from ouroboros.owner_wait import fresh_input

    if (not getattr(error, "before_task_start", False) or getattr(error, "control_reason", "") != RAIL_OWNER_PAUSE
            or not fresh_input(task)):
        return None
    task_id = str(task["id"])
    root_id = str(task.get("root_task_id") or (task.get("metadata") or {}).get("root_task_id") or task_id)
    if task.get("_is_direct_chat") and task.get("image_base64"):
        # No transcript checkpoint exists before the body. Keep the original
        # pixels under the existing durable source owner before omitting the
        # inline payload from the event and the queue's restart snapshot.
        import base64
        from ouroboros.artifacts import store_actor_source_bytes

        source = store_actor_source_bytes(owner.drive_root, task_id, category="context_checkpoints",
                                          source_id="inline-image", extension="image",
                                          data=base64.b64decode(task["image_base64"], validate=True))
        task = {**task, "drive_root": str(owner.drive_root), "image_source_ref": source}
    return {"type": "budget_pause", "task_id": task_id, "task_attempt": 1, "chat_id": task.get("chat_id"),
            "root_task_id": root_id, "resource_limit": {
                "before_task_start": True, "task_attempt": 1, "replay_safe": True, "physical_calls": 0,
                "execution_consumed_sec": owner.executed_seconds(),
                "scope": "root" if root_id == task_id else "subtree", "root_task_id": root_id,
                "reason": "owner", "cause": "owner_pause", "auto_resume": False,
                "fence_id": owner.prestart_pause_fence["fence_id"]},
            **({"_is_direct_chat": True, "task": parkable_direct_task(task)} if task.get("_is_direct_chat") else {})}


def pause_event(task: Dict[str, Any], pause: Dict[str, Any]) -> Dict[str, Any]:
    """The worker->supervisor ``budget_pause`` event for an exact continuation.

    A direct owner-chat turn's event additionally carries the turn's own task
    record (``task``) and the lane fact, because that turn was never in the
    queue's RUNNING table: the supervisor parks THAT record.
    """
    from ouroboros.utils import utc_now_iso

    task_id = str(task.get("id") or "")
    from ouroboros.model_detach import detached_fields
    task = {**task, **detached_fields(task, pause)}
    direct = bool(task.get("_is_direct_chat"))
    return {
        "type": "budget_pause",
        "task_id": task_id,
        "task_type": str(task.get("type") or "task"),
        "worker_id": task.get("worker_id"),
        "chat_id": task.get("chat_id"),
        "root_task_id": str(pause.get("root_task_id") or task.get("root_task_id") or task_id),
        "resource_limit": exact_pause_marker(pause, default_root=str(task.get("root_task_id") or task_id)),
        **({"_is_direct_chat": True, "task": parkable_direct_task(task)} if direct else {}),
        "ts": utc_now_iso(),
    }


STATUS_PAUSED_EXACT = "paused_exact_continuation"


def exact_pause_marker(row: Dict[str, Any], *, default_root: str = "") -> Dict[str, Any]:
    """Project the queue and worker locator from the durable pause."""
    return {
        "status": STATUS_PAUSED_EXACT,
        "scope": str(row.get("scope") or "global"),
        "root_task_id": str(row.get("root_task_id") or default_root or ""),
        "physical_calls": row.get("physical_calls"),
        "replay_safe": False,
        "exact_continuation": True,
        "auto_resume": bool(row.get("auto_resume")),
        "resume_policy": str(row.get("resume_policy") or RESUME_POLICY),
        "rail": str(row.get("rail") or ""),
        **({"cause": row["cause"]} if row.get("cause") else {}),
        "reason": str(row.get("reason") or "budget"),
        **({"settlement": row["settlement"]} if row.get("settlement") else {}),
        **({"sleep": row["sleep"]} if isinstance(row.get("sleep"), dict) else {}),
        **({"external_custody": row["external_custody"]} if row.get("external_custody") else {}),
        "paused_at": row.get("paused_at"),
        "checkpoint": {
            key: row.get(key) for key in (
                "pause_id", "pause_generation", "task_attempt", "source_ref", "execution_drive_root",
                "started_at", "paused_at", "paused_duration_sec", "resume_point",
                "model_wait_quota_clock", "external_runs", "rail", "scope", "reason_text",
            )
        },
    }


# --- the queue row's selection against a root latch (assignment AND reservation) ----------

BUDGET_HOLD_KEY = "_budget_pause_hold"
"""Historical name: the current explicit stop/writer wait, removed on release; never a selection."""


def budget_fence_selected(task: Any, fence: Any) -> bool:
    """A monetary latch selects one member against its current fence identity. An exact
    handoff takes precedence and requires an explicit grant. A pause, hold or stale
    handoff blocks selection. Consumption keeps later sends eligible. Dispatch rechecks
    the live root grant in events_budget.budget_resume_dispatch_allowed."""
    from ouroboros.work_stop import continuation_refusal, direct_selection, hold_fact

    fence_id = str((fence or {}).get("fence_id") or "") if isinstance(fence, dict) else ""
    if (not isinstance(task, dict) or not fence_id or isinstance(task.get("_budget_pause"), dict)
            or continuation_refusal(task) or task.get("_budget_pause_consumed") or hold_fact(task) is not None):
        return False
    handoff = task.get("_budget_pause_resume")
    if isinstance(handoff, dict):
        return bool(str(handoff.get("pause_id") or "").strip() and str(handoff.get("grant_id") or "").strip()
                    and handoff.get("authority") == "explicit_resume"
                    and str(handoff.get("root_fence_id") or "") == fence_id
                    and (direct_selection(handoff)
                         or str(handoff.get("root_grant_id") or "").strip()
                         and int(handoff.get("root_resume_generation") or 0) > 0))
    selection = task.get("_resume_selection")
    return bool(isinstance(selection, dict) and str(selection.get("fence_id") or "") == fence_id)


# --- resume (loop side) -----------------------------------------------------------------

def load_budget_pause(ctx: Any, handoff: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Consume this attempt's exact grant once. A missing source, mismatched identity or spent grant refuses."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result

    handoff = handoff or getattr(ctx, "budget_pause_resume", None)
    if not handoff:
        return {}
    root = pathlib.Path(ctx.budget_drive_root or ctx.drive_root)
    row = load_task_result(root, ctx.task_id, strict=True) or {}
    current = row.get("budget_pause") or {}
    grant = current.get("grant") or {}
    if (row.get("status") in _TRULY_TERMINAL_STATUSES
            or current.get("state") != STATE_RESUME_GRANTED
            or current.get("pause_id") != handoff.get("pause_id")
            or int(current.get("pause_generation") or 0) != int(handoff.get("pause_generation") or 0)
            or not grant.get("grant_id")
            or grant.get("grant_id") != handoff.get("grant_id")
            or int(grant.get("generation") or 0) != int(handoff.get("grant_generation") or grant.get("generation") or 0)
            or grant.get("consumed_at") or grant.get("revoked_at")):
        raise ValueError("budget pause continuation has no live single-use grant")
    state = json.loads(read_actor_source_bytes(root, ctx.task_id, current["source_ref"]))
    if (state.get("task_id") != ctx.task_id
            or state.get("pause_id") != current.get("pause_id")
            or int(state.get("task_attempt") or 0) != int(ctx.task_attempt or 1)):
        raise ValueError("budget pause continuation identity mismatch")
    return {**state, "_pause_row": dict(current)}


def _refresh_planning_threshold(ctx: Any, budget_remaining_usd: Optional[float],
                                usage: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Refresh an explicitly configured graceful-stop margin on explicit Resume.

    Only ``cost_hard_stop_pct`` advances, within authorized room, avoiding another
    pause at the same threshold. Hard tree/global caps stay; producer allowances
    are not this profile's refresh, and disabled/unknown ceilings never re-arm (owner Q10).
    Read the current wallet, cumulative tree spend and actual root cap strictly
    from the ledger (the owner may have raised it), own cost from restored usage.
    Unavailable wallet, degraded/stale tree or unknown spend refuses refresh:
    neither display cache nor dispatch-time budget_remaining_usd proves room.
    Return the disclosure, including the latter as observation only.
    """
    from ouroboros import task_pacing
    from ouroboros.loop_budget import _loop_tree_accounting, _wrapup_global_remaining

    old = getattr(ctx, "_cost_ceiling", None)
    if not isinstance(old, task_pacing.CostCeiling) or old.state not in {
            task_pacing.COST_CEILING_ACTIVE, task_pacing.COST_CEILING_EXHAUSTED_SOFT_LAND}:
        # Q10 keeps a disabled stop disarmed; its start cap may since have moved (an
        # amendment raises it, a late billing correction lowers it) — fresh either way,
        # the stop itself never re-arms.
        if isinstance(old, task_pacing.CostCeiling) and old.state == task_pacing.COST_CEILING_DISABLED:
            live = (_loop_tree_accounting(refresh=True, max_age_sec=0.0, strict=True) or {}).get("root_limit_usd")
            if live is not None and (old.root_cap_usd is None or float(live) != float(old.root_cap_usd)):
                ctx._cost_ceiling = task_pacing.CostCeiling(
                    state=old.state, ceiling_usd=old.ceiling_usd, root_cap_usd=float(live),
                    planning_margin_usd=old.planning_margin_usd, basis=old.basis)
        return {"refreshed": False, "reason": "no_ceiling",
                **({"ceiling_state": old.state, "ceiling_basis": old.basis}
                   if isinstance(old, task_pacing.CostCeiling) else {})}
    authority = task_pacing.cost_stop_authority(ctx)
    if authority != task_pacing.COST_STOP_EXPLICIT:
        # A producer allowance, or an inherited number whose author is unverified,
        # keeps its existing bound without a separate producer decision on this grant.
        reason = ("producer_allowance_not_expanded" if authority == task_pacing.COST_STOP_PRODUCER
                  else "policy_unverified_not_expanded")
        return {"refreshed": False, "reason": reason, "authority": authority, "ceiling_usd": old.ceiling_usd}
    try:
        fresh = _wrapup_global_remaining()
    except Exception:
        log.debug("Ledger wallet read failed at resume refresh", exc_info=True)
        fresh = None
    if fresh is None:
        return {"refreshed": False, "reason": "wallet_unavailable", "wallet_basis": "ledger_unavailable",
                "dispatch_time_remaining_usd": budget_remaining_usd}
    tree = _loop_tree_accounting(refresh=True, max_age_sec=0.0, strict=True)
    tree = tree if isinstance(tree, dict) else None
    tree_cap = tree.get("root_limit_usd") if tree else None
    tree_capped = old.root_cap_usd is not None or tree_cap is not None
    root_cap: Optional[float] = None
    root_cap_basis = "none"
    if tree_capped:
        if tree is None:
            return {"refreshed": False, "reason": "tree_spend_unavailable", "wallet_basis": "ledger_projection"}
        if tree.get("integrity_degraded"):
            return {"refreshed": False, "reason": "tree_accounting_degraded", "wallet_basis": "ledger_projection"}
        if tree.get("settled_usd") is None:
            return {"refreshed": False, "reason": "tree_spend_unknown", "wallet_basis": "ledger_projection"}
        if tree_cap is not None:
            root_cap, root_cap_basis = float(tree_cap), "root_accounting"
        else:
            root_cap, root_cap_basis = float(old.root_cap_usd), "start_of_task"
    usage = usage if isinstance(usage, dict) else (getattr(ctx, "_accumulated_usage", None) or {})
    task_cost = usage.get("cost")
    deciding, basis = task_pacing.resolve_deciding_spend(
        tree_cost_usd=tree.get("settled_usd") if tree else None,
        task_cost_usd=float(task_cost) if task_cost is not None else None,
        root_cap_usd=root_cap,
    )
    if deciding is None:
        return {"refreshed": False, "reason": "spend_unknown", "basis": basis, "wallet_basis": "ledger_projection"}
    spent = float(deciding)
    components: List[float] = []
    if root_cap is not None:
        components.append(root_cap - spent)
    if float(fresh) > 0:
        # The authored percentage: the task's own, or the root's it was resolved under;
        # amount basis — the share applies to the wallet observed at THIS Resume.
        profile = task_pacing.cost_stop_policy(ctx)["profile"]
        pct = max(0, min(100, int(profile.get("cost_hard_stop_pct") or 0)))
        if pct > 0:
            components.append(float(fresh) * pct / 100.0)
    room = min(components) if components else None
    if room is None or room <= 0:
        return {"refreshed": False, "reason": "no_authorized_room", "spent_usd": spent, "basis": basis,
                "wallet_basis": "ledger_projection", "global_remaining_usd": float(fresh),
                "root_cap_usd": root_cap, "root_cap_basis": root_cap_basis}
    refreshed = task_pacing.CostCeiling(
        state=task_pacing.COST_CEILING_ACTIVE, ceiling_usd=spent + room,
        root_cap_usd=root_cap, planning_margin_usd=old.planning_margin_usd,
        basis=f"owner_resume_refresh({old.basis or 'previous'})",
    )
    ctx._cost_ceiling = refreshed
    return {"refreshed": True, "previous_ceiling_usd": old.ceiling_usd,
            "ceiling_usd": refreshed.ceiling_usd, "spent_usd": spent, "basis": basis,
            "wallet_basis": "ledger_projection", "global_remaining_usd": float(fresh),
            "root_cap_usd": root_cap, "root_cap_basis": root_cap_basis}


def _reopen_owner_fence(ctx: Any, usage: Dict[str, Any], *, fence_id: str = "", grant_id: str = "") -> None:
    """Consume an explicit Resume's owner-fence authority where work starts.

    A root reopens its tree; an owner-selected child of a terminal root opens
    only its own member under that exact fence; a newer owner Pause's fence stays
    closed (``reopen_for_resume``). Failed publication HOLDS and retries; it
    never starts effects under missing authority.
    """
    from ouroboros.owner_pause import _member_coordinates, reopen_for_resume

    # The fence ``member_fence`` reads, not the member's own record.
    root_drive, root_id, _task_id = _member_coordinates(ctx)
    if root_id != str(ctx.task_id) and not fence_id:
        return
    _hold_until(ctx, usage, "owner_pause_fence_release_unwritable",
                lambda: reopen_for_resume(pathlib.Path(root_drive), root_id, str(ctx.task_id),
                                          fence_id=fence_id, grant_id=grant_id),
                state=STATE_RESUMED)


def _ceiling_words(refresh: Dict[str, Any]) -> str:
    """The disclosure's clause on this Resume's money, in amounts however small: the room the owner added and, when the
    total budget leaves less of it now, that observation beside it (never in the ceiling's place); else the current
    producer ceiling, which an earlier Resume may have moved from the one the wake started with."""
    from ouroboros.cost_projection import usd_text
    from ouroboros.host_notice import limit_word

    def amount(key: str) -> Optional[float]:
        value = refresh.get(key)
        return float(value) if type(value) in (int, float) and math.isfinite(value) else None

    room, now, ceiling = amount("additional_usd"), amount("available_now_usd"), amount("ceiling_usd")
    if room is not None:
        less = f" (the {limit_word()} leaves {usd_text(now)} of it now)" if now is not None and now < room else ""
        return f"; the owner granted {usd_text(room)} of additional known room for this wake{less}"
    if refresh.get("reason") == "producer_allowance_not_expanded" and ceiling is not None:
        return f"; the current {usd_text(ceiling)} producer ceiling still binds for this Resume"
    return ""


def _resume_disclosure(ctx: Any, row: Dict[str, Any], state: Dict[str, Any], grant: Dict[str, Any],
                       refresh: Dict[str, Any], messages: list) -> None:
    """The resumed model's first facts: UNKNOWN host rows and how it continued, or its wake."""
    fresh_observation = row.get("external_runs") if isinstance(row.get("external_runs"), dict) else None
    external_observation = fresh_observation if fresh_observation is not None else (
        state.get("external_runs") or {})
    external_basis = ("re-observed at this Resume" if fresh_observation is not None
                      else "as recorded at the pause, NOT re-observed")
    external = external_observation.get("runs") or []
    external_lines = held_run_lines(external_observation)
    if owner_runs := owner_pause_runs(ctx, row, external_observation):  # an owner Pause's participants (#1562)
        external_basis, external_lines = "its participants, read now", "\n" + owner_runs
    if grant.get("accepted_start_risks"):
        from ouroboros.delegate_resume import risk_words
        if risks := [words for decision in grant["accepted_start_risks"] if (words := risk_words(decision)) not in external_lines]:
            messages.append({"role": "user", "content": "[SYSTEM NOTICE]\n" + "\n".join(risks)})  # the list says the others
    pending = pending_tool_call_ids(messages)
    abandoned = [str(item) for item in ((row.get("resume_point") or {}).get("abandoned_model_attempts") or [])]
    from ouroboros import model_sleep  # its wake notice, and who granted any Resume

    if str(row.get("reason") or "") == REASON_SLEEP and not pending:
        ready, start = row.get("sleep_ready") or {}, grant["consumed_at"]  # it slept until ready; its turn came after
        slept = max(0.0, float(ready.get("observed_at") or start) - float(row.get("paused_at") or ready.get("observed_at") or start))
        messages.append(model_sleep.wake_notice({**(row.get("sleep") or {}), "mode": "cold"}, str(ready.get("reason") or ""), slept,
                        ctx=ctx, by=grant.get("by"), ready_at=ready.get("observed_at"), granted_at=grant.get("granted_at_ts"), started_at=start))
        if row.get("external_custody"):
            messages.append({"role": "user", "content": (
                "[SYSTEM NOTICE]\nThe body retained your exact external runs while you slept. "
                f"You remain their author and may inspect, answer, message or cancel them; {ANY_MAY_STILL_RUN}. "
                "Retained output is not consumed or accepted. Current observations: "
                + json.dumps(external, ensure_ascii=False))})
        model_sleep.append_question_notice(ctx, str(ready.get("reason") or ""), messages,
                                           shown=external if row.get("external_custody") else ())
        if owner_runs:  # the owner's Pause stopped or observed these runs while it slept
            messages.append({"role": "user", "content": "[SYSTEM NOTICE]\nWhile you slept the Pause stopped or observed "
                             "these delegated runs (current custody; engine facts are evidence, never a grant):\n" + owner_runs})
        elif not row.get("external_custody") and (passed := passed_reviews_notice(external_observation)):
            messages.append({"role": "user", "content": passed})
        return
    kind = {REASON_OWNER: "Pause", REASON_SLEEP: "sleep"}.get(row.get("reason"), "budget pause")
    if row.get("reason") == REASON_AUTHORITY:
        from ouroboros.pause_notices import authority_subject
        subject = authority_subject(row.get("cause"))
        detail = f"it could not read {subject}" if subject else str(row.get("reason_text") or "saved decision unreadable")
        kind = f"technical pause ({detail})"
    held = _ceiling_words(refresh)
    from ouroboros.working_checkpoint import close_unanswered_calls

    close_unanswered_calls(messages, kind)
    from ouroboros.owner_wait import owner_pause_resume_notice
    if row.get("retained_owner_wait_id") and state.get("owner_pause"):
        messages.append(owner_pause_resume_notice(ctx, state, "owner_input", cold=True))
    # Only an automatic return has its own words; a grant saved before grants named their authority was a Resume.
    resumed_by = {"authority_readable": "the saved check succeeded", "sleep_readiness": "its wake condition was met"}.get(
        grant.get("authority"), model_sleep.resumer_words(grant.get("by")) or "an explicit Resume")
    # A return that was not about money names a limit only where this Resume moved one.
    money = "" if row.get("reason") in {REASON_OWNER, REASON_AUTHORITY, REASON_SLEEP} and not refresh.get("refreshed") else (
        f"; rail: {row.get('rail')}; planning threshold "
        + ("refreshed to $%.2f" % refresh["ceiling_usd"] if refresh.get("refreshed") else f"not refreshed: {refresh.get('reason')}")
        + (f" ({refresh['ceiling_basis']})" if refresh.get("ceiling_basis") else ""))
    messages.append({"role": "user", "content": (
        f"[SYSTEM NOTICE]\nThis task continued from its {kind} after {resumed_by} (paused {ctx._budget_paused_sec:.0f}s{money}{held}). "
        f"{COUNTERS_STAND} {EFFECTS_STAND} {TOOLS_ENDED} {FILES_MAY_DIFFER} "
        f"Delegated runs this task holds ({external_basis}):{external_lines}\n"
        + (f"The last tool batch was interrupted: {len(pending)} call(s) have no recorded result (host rows above). "
           if pending else "")
        + (f"The Pause interrupted {len(abandoned)} model request(s) already sent ({', '.join(abandoned)}): "
           "the provider may still have finished and charged them; any late answer was recorded but NOT "
           "used, and its tools were not run. This round asks again from the saved point."
           if abandoned else ""))})


def resume_paused_loop(tools: Any, state: Dict[str, Any], messages: list, trace: dict,
                       usage: dict, seen: set, *, budget_remaining_usd: Optional[float]) -> tuple:
    """Restore the paused cognition, hand it over, consume the grant, disclose drift/custody.

    Returns ``(model, effort, use_local, mode, round_idx, plan)``. Cognition
    only: a tool call of the interrupted batch that has no recorded result is
    closed with a host row stating its execution is UNKNOWN — nothing is
    re-executed by the host.

    The pause retired this attempt's rolling checkpoint, and consumption ends the
    pause's own recovery ownership (``LIVE_PAUSE_STATES``). So every consumption
    attempt first writes the restored continuation — its disclosure, ceiling,
    clocks and receipt, computed once for that attempt — as the attempt's
    ``resumed`` working checkpoint: a stop before the consumption keeps the live
    pause, one after it this source, never an older saved locator (#1716).
    """
    from ouroboros.owner_wait import rebind_restored_route, restore_continuation_state
    from ouroboros.consciousness_allowance import RESUMED_ALLOWANCE_KEY
    from ouroboros.task_pacing import restore_cost_ceiling
    from ouroboros.transport_custody import arm_legacy_resume
    from ouroboros.working_checkpoint import HOLD_UNWRITABLE, save_resumed

    ctx = tools._ctx
    restore_continuation_state(tools, state, messages, trace, usage, seen)
    row = state.get("_pause_row") or {}
    root = pathlib.Path(ctx.budget_drive_root or ctx.drive_root)
    grant = dict(row.get("grant") or {})
    arm_legacy_resume(usage, str(ctx.task_id), int(state["round_idx"]), grant)
    # The start's own authority, never the saved number alone (#1128).
    renewed = grant.get(RESUMED_ALLOWANCE_KEY)
    ctx._cost_ceiling = restore_cost_ceiling(ctx, state.get("cost_ceiling"), producer_resume=renewed)
    refresh: Dict[str, Any] = {"refreshed": False, "reason": "not_a_money_rail" if row.get("reason") == REASON_AUTHORITY else "hard_rail"}
    graceful = str(row.get("rail") or "") in GRACEFUL_RAILS
    if renewed:
        refresh = {"refreshed": True, "reason": "own_wake_allowance", "ceiling_usd": ctx._cost_ceiling.ceiling_usd,
                   **{key: renewed[key] for key in ("additional_usd", "available_now_usd") if key in renewed}}
    elif graceful:
        refresh = _refresh_planning_threshold(ctx, budget_remaining_usd, usage)
    waiter = getattr(ctx, "model_wait_context", None)
    restored, published, exposure = len(messages), "", getattr(ctx, "_sleep_interaction_seen", None)
    attention = getattr(ctx, "_wait_attention_cursors", None)
    # Grant to consumption is still the sleep, or the bounded task's Pause (the grant's
    # live exclusion, #939): folded once below. Otherwise the legacy clock runs on.
    excluded = row.get("reason") == REASON_SLEEP or bool((getattr(ctx, "budget_pause_resume", None) or {})
                                                         .get("sleep_exclusion_since"))
    while True:
        grant["consumed_at"] = time.time()
        paused_sec = float(grant.get("paused_duration_sec") or row.get("paused_duration_sec") or 0.0)
        if excluded:
            paused_sec += max(0.0, grant["consumed_at"] - float(grant.get("granted_at_ts") or grant["consumed_at"]))
        consumed = {**row, "state": STATE_RESUMED, "grant": grant,
                    "resumed_at": grant["consumed_at"], "paused_duration_sec": paused_sec}
        # The handover and the consumption carry this attempt's fold; until the
        # consumption lands, the pause and its live exclusion still stand.
        live = (getattr(ctx, "_budget_paused_sec", None),
                *((waiter.budget_paused_sec, waiter.sleep_started_monotonic) if waiter else ()))
        ctx._budget_paused_sec = paused_sec
        if waiter is not None:
            with waiter.lock:
                waiter.budget_paused_sec = paused_sec
                waiter.sleep_started_monotonic = None
        usage["budget_pause_resume"] = {"pause_id": row.get("pause_id"), "grant_id": grant.get("grant_id"),
                                        "grant_generation": int(grant.get("generation") or 0),
                                        "paused_duration_sec": paused_sec, "threshold_refresh": refresh,
                                        "last_fit_relaxed": bool(graceful)}
        del messages[restored:]  # a retry discloses once, with its own numbers
        _resume_disclosure(ctx, row, state, grant, refresh, messages)
        hold_reason = HOLD_UNWRITABLE
        try:
            save_resumed(tools, state, messages, trace, usage, seen)
            hold_reason = HOLD_GRANT_CONSUMPTION_UNWRITABLE
            # Consume the exact live grant; revocation or supersession refuses this CAS.
            set_budget_pause(root, ctx.task_id, consumed,
                             expected_pause_id=str(row.get("pause_id") or ""),
                             expected_state=STATE_RESUME_GRANTED,
                             expected_grant_id=str(grant.get("grant_id") or ""),
                             row_update=(lambda current: {**current, RESUMED_ALLOWANCE_KEY: {
                                 k: v for k, v in renewed.items() if k != "available_now_usd"}}) if renewed else None)
            break
        except Exception as exc:
            ctx._budget_paused_sec, ctx._sleep_interaction_seen = live[0], exposure  # unshown with its disclosure
            ctx._wait_attention_cursors = attention
            if waiter is not None:
                with waiter.lock:
                    waiter.budget_paused_sec, waiter.sleep_started_monotonic = live[1:]
            # A handover or consumption that cannot be published is never a paid
            # terminal (#1196): the worker HOLDS, typed and nonterminal, retrying
            # both so the grant and checkpoint identities stay exactly as the
            # durable row carries them. A row the durable authority already
            # returned to a live pause (a revocation landed first) re-parks under
            # it: there is no grant to consume and nothing to run on.
            try:
                current = budget_pause_row(root, ctx.task_id)
            except Exception:
                current = {}
            if (current.get("pause_id") == row.get("pause_id")
                    and current.get("state") in {STATE_PAUSING, STATE_PAUSED}
                    and int(current.get("task_attempt") or 0) == int(ctx.task_attempt or 1)
                    and current.get("source_ref")):
                usage.pop("budget_pause_hold", None)
                raise BudgetPauseRequested(current) from exc
            hold = _hold_row(hold_reason, exc=exc)
            usage["budget_pause_hold"] = dict(hold)
            if str(hold.get("error") or "") != published:
                published = str(hold.get("error") or "")
                log.warning("Budget resume for %s is HELD (nonterminal): %s %s",
                            ctx.task_id, hold_reason, published)
                _publish_hold(ctx, {"pause_id": row.get("pause_id"), "rail": row.get("rail"),
                                    "state": STATE_RESUME_GRANTED, **hold})
            control = _hold_control_reason(ctx)
            if control:
                usage["exact_pause_unavailable"] = "hold_ended_by_control"
                usage["budget_pause_hold"] = {**hold, "ended_by": control}
                _publish_hold(ctx, {"pause_id": row.get("pause_id"), "rail": row.get("rail"),
                                    "state": "hold_ended", "hold_reason": hold["hold_reason"],
                                    "ended_by": control})
                from ouroboros.model_wait import ModelWaitInterrupted

                raise ModelWaitInterrupted(control) from exc
            time.sleep(_HOLD_POLL_SEC)
    usage.pop("budget_pause_hold", None)
    if str(row.get("reason") or "") == REASON_OWNER or grant.get("owner_pause_fence_id"):
        _reopen_owner_fence(ctx, usage, fence_id=str(grant.get("owner_pause_fence_id") or ""),
                            grant_id=str(grant.get("grant_id") or ""))
    if excluded and getattr(ctx, "event_queue", None) is not None:
        # The existing worker event channel, with durable identity revalidation.
        try:
            ctx.event_queue.put({"type": "budget_pause", "phase": "consumed",
                "task_id": str(ctx.task_id), "task_attempt": int(ctx.task_attempt or 1),
                "pause_id": row.get("pause_id"), "grant_id": grant.get("grant_id")})
        except Exception:
            log.warning("Resume consumption event unavailable; supervisor rereads the durable grant", exc_info=True)
    ctx.budget_pause_resume = None
    setattr(ctx, "_budget_pause_generation", int(row.get("pause_generation") or 0))
    end_dispatch_fence(str(ctx.task_id))
    # The pause is over: its quiescence rows are spent observations of a worker
    # that no longer exists, and the resumed attempt registers its own.
    forget_tool_scope(ctx)
    setattr(ctx, "_budget_pausing", False)
    # Owner Q10, the other half: the last-fit rail stops one reservation EARLY
    # (it wants room for two so a wrap-up call stays affordable). After an
    # explicit Resume of a graceful stop that early margin is exactly what the
    # owner spent, so the resumed task may place the one call that fits in the
    # already-authorized remainder; the ledger fence at the full cap still binds
    # every send. Hard rails keep both reservations.
    ctx._budget_resume_last_fit_relaxed = bool(graceful)
    ctx._abandoned_model_attempts = []
    plan, mode = rebind_restored_route(tools, state, messages)
    return (ctx.active_model, ctx.active_effort, ctx.active_use_local,
            mode, int(state["round_idx"]), plan)


# --- restore-after-restart gate (supervisor side) -------------------------------------------

RESTORE_REFUSAL_NOT_EXACT = "not_an_exact_pause"
RESTORE_REFUSAL_RECORD_UNREADABLE = "pause_record_unreadable"
RESTORE_REFUSAL_TASK_TERMINAL = "task_terminal"
RESTORE_REFUSAL_RECORD_MISSING = "pause_record_missing"
RESTORE_REFUSAL_IDENTITY_MISMATCH = "pause_identity_mismatch"
RESTORE_REFUSAL_SOURCE_MISSING = "pause_source_missing"
RESTORE_REFUSAL_SOURCE_UNREADABLE = "pause_source_unreadable"


def budget_pause_restore_refusal(root: Any, task: Dict[str, Any]) -> str:
    """Why a paused PENDING locator cannot be restored as dispatch-eligible; "" when it can.

    A paused row survives a restart and any snapshot age WITHOUT waking. The queue row is a locator: the task-result
    authority and a source that is there make it restorable; the Resume or wake that needs its bytes reads them whole
    and verifies them. Every refusal is a fact about that authority (unreadable, terminal, a different pause id, no
    source, one not where it was saved), never a cancellation or a reason to drop the row: the caller HOLDS it, typed
    and visible. Release authority belongs to current_stop at Resume; boot translates installation inputs into work
    stops. Neither makes a saved source unrestorable.
    """
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.evidence_packs import handle_info
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result

    pause = task.get("_budget_pause") if isinstance(task, dict) else None
    if not isinstance(pause, dict) or not pause.get("exact_continuation"):
        return RESTORE_REFUSAL_NOT_EXACT
    checkpoint = pause.get("checkpoint") if isinstance(pause.get("checkpoint"), dict) else {}
    root = pathlib.Path(task.get("budget_drive_root") or root)
    task_id = str(task.get("id") or "")
    try:
        row = load_task_result(root, task_id, strict=True) or {}
    except Exception:
        return RESTORE_REFUSAL_RECORD_UNREADABLE
    current = row.get("budget_pause") if isinstance(row.get("budget_pause"), dict) else {}
    if row.get("status") in _TRULY_TERMINAL_STATUSES:
        return RESTORE_REFUSAL_TASK_TERMINAL
    if not current or current.get("state") not in LIVE_PAUSE_STATES:
        return RESTORE_REFUSAL_RECORD_MISSING
    if current.get("pause_id") != checkpoint.get("pause_id"):
        return RESTORE_REFUSAL_IDENTITY_MISMATCH
    if not (ref := current.get("source_ref")):
        return RESTORE_REFUSAL_SOURCE_MISSING
    try:
        held = handle_info(root, task_id, ref["path"]) or {}
        if (held.get("size"), held.get("sha256")) != (ref["size"], ref["sha256"]):
            read_actor_source_bytes(root, task_id, ref)  # kept at another placement, or the reason it is not
    except Exception:
        return RESTORE_REFUSAL_SOURCE_UNREADABLE
    return ""
