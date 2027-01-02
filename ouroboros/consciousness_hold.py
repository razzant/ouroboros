"""What holds my own held wake, proven from its records, and how it is said: the cause (``hold_cause`` over its pause
row and ``held_wake_cause`` over its stores), the room a Resume would add (``_resume_room``) and the host's words for
it (``held_sentence``). Read-only; the clock's snapshot carries the result as ``live_wake_hold`` and
``consciousness_view.describe_consciousness_state`` says it."""

from datetime import datetime, timezone
import logging
import pathlib
from typing import Any

from ouroboros.pause_notices import SAFETY_RECORD_UNWRITABLE

log = logging.getLogger(__name__)


# A held wake the allowance it started with stopped: the owner's move (DESIGN "Status marks"), said in Costs too.
ALLOWANCE_HOLDS = frozenset({"allowance", "allowance_and_cap"})
_STAMPED_CAUSES = {"allowance": "allowance", "both": "allowance_and_cap", "per_task_cap": "per_task_cap"}
# What holds my own held wake and what follows, by the cause its records prove (``hold_cause``), for the held wake's
# block (DESIGN "Dashboard › Consciousness") and every /bg reply. The wake goes without its id and without a clock: the
# block names it with its start in the viewer's zone. It holds back only my next OWN wake (``tick`` answers
# ``wake_live``); wakes in places are separate, so no sentence says nothing wakes. ``{limit}``: the proven number.
_FREES = "Stop now ends it and frees the clock for its next check."
_NEXT_WAITS = "The next own wake waits until it ends."
HELD_WORDS = {
    "owner": ("Its own wake-up is paused; its card shows who paused it.",
              "The next own wake waits until it is resumed or stopped."),
    # The setting reaches only work that starts after it: this work's own cap is raised conversationally (pause_notices).
    "per_task_cap": ("Its own wake-up is paused at the per-task cost cap it started with{limit}.",
                     f"Changing the setting in Costs does not raise it: raise this work's cap in chat, then Resume. {_FREES}"),
    "launch_ceiling": ("Its own wake-up is paused at the spending limit it started with{limit}.",
                       f"Raising a limit alone resumes nothing; Resume checks what is left. {_FREES}"),
    # The pause keeps its rail until Resume, so the words say the past stop and stay true after a raise; whether the
    # total budget has room now is the client's line, from the budget the same state carries.
    "total_budget": ("Its own wake-up stopped when the total budget was spent.",
                     f"Raising Total budget alone resumes nothing. {_FREES}"),
    # The same cause while a monthly sum is the limit (``held_sentence``); the total may have stopped it before that.
    "monthly_limit": ("Its own wake-up stopped when the spending limit was reached.",
                      f"Raising the monthly limit alone resumes nothing. {_FREES}"),
    # A wake that limit stopped after it was set (the hold's ``returns_on``) needs nobody's press.
    "monthly_limit_returns": ("Its own wake-up stopped when the monthly limit was reached.",
                              f"It goes on by itself when the month starts over or you raise that limit above what is spent. {_FREES}"),
    "per_task_fence": ("Its own wake-up is paused at a spending limit of its own work; its card shows which.",
                       f"Resume once that limit has room. {_FREES}"),
    "sleep": ("Its own wake-up sleeps until what it waits for happens, then goes on by itself; its card shows what.",
              _NEXT_WAITS),
    "technical": ("Its own wake-up is paused: a record it needs could not be read; its card shows which.",
                  f"It goes on by itself once that record can be read. {_NEXT_WAITS}"),
    "technical_resume": ("Its own wake-up is paused: a record it needs could not be read; its card shows which.",
                         f"Resume continues it once that record can be read. {_FREES}"),
    SAFETY_RECORD_UNWRITABLE: ("Its own wake-up could not save a Safety objection.",
                              f"Use Resume to check again. {_FREES}"),
    # A stop of the app (owner Restart, saved work) or Panic held it in the queue: only a Resume lets it go on.
    "restart": ("Its own wake-up is held since Ouroboros stopped or restarted.", f"Resume continues it. {_FREES}"),
    "panic": ("Its own wake-up was stopped by Panic.", f"Resume continues it. {_FREES}"),
    "queued": ("Its own wake-up waits in the queue for a worker and starts by itself.", ""),
    "": ("Its own wake-up is paused or waiting in the queue; its card shows why.", _NEXT_WAITS),
}


def held_sentence(hold: Any) -> tuple:
    """``(detail, note)`` of my held own wake: what holds it, its proven cause (``hold_cause``) in ``HELD_WORDS``, and
    what follows from it. No clock: when room returns is Costs' forecast, in one zone."""
    hold = hold if isinstance(hold, dict) else {}
    cause, ceiling = hold.get("cause"), hold.get("ceiling_usd")
    from ouroboros.cost_projection import usd_text

    # The ceiling it stopped at, which an earlier Resume may have moved: said as the number it is, never "at start".
    facts = [usd_text(float(ceiling))] if type(ceiling) in (int, float) else []
    facts += ["the per-task cap too"] if cause == "allowance_and_cap" else []
    limit = f" ({', '.join(facts)})" if facts else ""
    if cause in ALLOWANCE_HOLDS:
        room = ("Raising the limit alone resumes nothing; Resume checks what is left now and, if there is room, "
                "continues this wake without resetting its spend." if "resume_additional_usd" in hold
                else "No spending estimate is available for Resume. Raising the limit alone resumes nothing.")
        return f"Its own wake-up stopped at its allowance{limit}.", f"{room} {_FREES}"
    from ouroboros.settings_setup_contract import budget_month

    if cause == "total_budget" and budget_month():
        cause = "monthly_limit_returns" if hold.get("returns_on") else "monthly_limit"
    detail, note = HELD_WORDS.get(cause) or HELD_WORDS[""]
    return detail.format(limit=limit), note


def queue_hold(row: Any, budget_fences: Any = None) -> str | None:
    """What the wake's own pool row holds it with, read from memory through the queue's own reading of a row
    (``work_stop.current_stop`` over the tree's budget latches, ``continuation_refusal``, ``task_deadline``), or None
    when the row is free to dispatch without anyone's move. A stop before dispatch says its own pause: an owner's
    Pause is ``owner``, a global one the total budget (``total_budget``; no store row records it). A stop of the app
    (owner Restart, saved work) is ``restart``, Panic ``panic``, an owner's unsaved Pause ``owner``; any other stop, a
    refusal (a consumed or superseded grant, an owner hold), a writer wait (the worker skips the row until an earlier
    attempt's writers settle) or a passed deadline proves no cause (``""``)."""
    from ouroboros.deadline_utils import task_deadline, utc_now
    from ouroboros.work_stop import continuation_refusal, current_stop, hold_fact, pause_marker, writer_wait

    row = row if isinstance(row, dict) else {}
    stop = current_stop(row, {"budget": budget_fences if isinstance(budget_fences, dict) else {}})
    if stop:
        pause = pause_marker(row) if stop.get("scope") == "member" and hold_fact(row) is None else {}
        if pause.get("status") in {"paused_before_dispatch", "resource_limited"}:
            return "owner" if pause.get("cause") == "owner_pause" else "total_budget" if pause.get("scope") == "global" else ""
        return {"app_stop": "restart", "panic": "panic", "pause": "owner"}.get(stop.get("cause"), "")
    if continuation_refusal(row) or writer_wait(row):
        return ""
    deadline = task_deadline(row)
    return "" if deadline is not None and deadline <= utc_now() else None


def queue_veto(row: Any, budget_fences: Any = None) -> bool:
    """Whether the queue row keeps its own self-waking pause from going on by itself: a stop other than that pause's
    own marker, a writer wait or a refusal, the row's own vetoes as the sleeper reads them
    (``supervisor.sleep_wake._vetoed``; its owner-pause fence, a store read, is not repeated here)."""
    from ouroboros.work_stop import continuation_refusal, current_stop, writer_wait

    row = row if isinstance(row, dict) else {}
    observed = ({k: v for k, v in row.items() if k != "_budget_pause"}
                if (row.get("_budget_pause") or {}).get("reason") == "authority" else row)
    fences = budget_fences if isinstance(budget_fences, dict) else {}
    return bool(current_stop(observed, {"budget": fences}) or writer_wait(row) or continuation_refusal(row))


def hold_cause(metadata: dict, own: dict, members=(), held: str | None = None, veto: bool = False,
               *, refusal: dict | None = None) -> dict:
    """``{"cause", "ceiling_usd"}``: what holds my own held wake, only as far as its records prove it (pure).

    ``own`` is the wake's pause row, ``members`` the pause rows of its paused tree members, ``held`` what its queue
    row holds it with (``queue_hold``; None: nothing), ``refusal`` the queue's refusal and ``veto`` any independent
    block on waking by itself (``queue_veto``). The wake paused at the
    carried ceiling (initial or renewed), or, child first, its tree's latch refused it while a member
    holding that inherited number paused at it: the launch stamp (``consciousness_wake.wake_task_metadata``) names
    ``allowance``, ``allowance_and_cap`` or ``per_task_cap``, and a record from before the stamp is only
    ``launch_ceiling``. Otherwise the pause's own reason or rail: ``owner``, ``sleep``, ``technical`` (a typed cause
    that continues by itself), ``technical_resume`` (an untyped pause or a failed return), ``safety_record_unwritable`` (manual
    Resume after a write failure), ``total_budget``,
    ``per_task_fence``; a queue veto takes a self-waking pause's promise (a stop of the app or Panic says itself, an
    owner's unsaved Pause ``owner``, anything else ``""``). With
    no live pause the queue row decides: its hold, else ``queued`` (none recorded, a Resume granted or consumed: it
    waits for a worker). ``""`` proves nothing: a money stop no limit explains (a lifted allowance), a refusal."""
    from ouroboros.budget_pause import (RAIL_DISPATCH_REFUSED, RAIL_GLOBAL_EXHAUSTED, REASON_AUTHORITY, REASON_OWNER,
                                        REASON_SLEEP, STATE_PAUSED, STATE_PAUSING)
    from ouroboros.consciousness_allowance import at_wake_ceiling
    from ouroboros.task_pacing import recorded_producer_ceiling
    from ouroboros.work_stop import failed_wake_return_fields

    metadata = metadata if isinstance(metadata, dict) else {}
    own = own if isinstance(own, dict) else {}
    if own.get("state") not in (STATE_PAUSED, STATE_PAUSING):
        return {"cause": "queued" if held is None else held, "ceiling_usd": None}
    reason, rail = own.get("reason"), own.get("rail")
    technical = "technical" if own.get("auto_resume") is True else (
        SAFETY_RECORD_UNWRITABLE if own.get("cause") == SAFETY_RECORD_UNWRITABLE else "technical_resume")
    other = {REASON_OWNER: "owner", REASON_SLEEP: "sleep", REASON_AUTHORITY: technical}.get(reason)
    if other in ("sleep", "technical"):
        failed = failed_wake_return_fields(own)
        if veto or (refusal and refusal != failed.get("refusal")):
            other = held if held in ("restart", "panic", "owner") else ""
        elif failed:
            other = "technical_resume"
    if other or reason != "budget":
        return {"cause": other or "", "ceiling_usd": None}
    lifted = isinstance(metadata.get("producer_allowance_lifted"), dict)
    ceiling = None if lifted else recorded_producer_ceiling({"metadata": metadata})
    refused_root = rail == RAIL_DISPATCH_REFUSED and own.get("scope") == "root"
    tree = refused_root and any(at_wake_ceiling(member, ceiling, "root_resolved_ceiling", legacy=True)
                                for member in members if isinstance(member, dict))
    if at_wake_ceiling(own, ceiling, "producer_allowance", legacy=True) or tree:
        return {"cause": _STAMPED_CAUSES.get(metadata.get("root_cost_ceiling_source"), "launch_ceiling"),
                "ceiling_usd": ceiling}
    if rail == RAIL_GLOBAL_EXHAUSTED or rail == RAIL_DISPATCH_REFUSED and not refused_root:
        return {"cause": "total_budget", "ceiling_usd": None}
    return {"cause": "per_task_fence" if refused_root else "", "ceiling_usd": None}


def _resume_room(drive_root, task_id: str, metadata: dict, own: dict) -> dict:
    """What an owner Resume of this stopped wake would add now, for display: the grant's own decision
    (``allowance_resume_decision``) read with ``allow_stale`` inside a short wait, never from a window another read took;
    an estimate that reserves and decides nothing. ``resume_additional_usd`` is the allowance's room under the tree's
    caps (0.0 when either has none, null when it cannot be read); ``resume_available_usd`` what the total budget leaves
    of it, named only when the decision names it. An empty total budget is a refusal of its own, not the allowance spent."""
    from ouroboros.consciousness_allowance import allowance_resume_decision
    from ouroboros.store import acquisition_budget

    try:
        with acquisition_budget(0.05):
            quote = allowance_resume_decision(drive_root, {"id": task_id, "metadata": metadata}, own, allow_stale=True)
    except Exception:
        log.debug("The room a Resume would add to wake %s could not be read", task_id, exc_info=True)
        quote = {}
    error = quote.get("error")
    if error in {"consciousness_allowance_exhausted", "root_hard_cap_exhausted",
                 "independent_cap_exhausted", "work_cap_export_unverified",
                 "work_cap_reconcile_pending"}:
        return {"resume_additional_usd": 0.0}
    if error == "budget_still_exhausted":
        return {"resume_additional_usd": None, "resume_available_usd": 0.0}
    additional, available = quote.get("additional_usd"), quote.get("available_now_usd")
    if error or type(additional) not in (int, float):
        return {"resume_additional_usd": None}
    return {"resume_additional_usd": float(additional),
            **({"resume_available_usd": float(available)} if type(available) in (int, float) else {})}


def held_wake_cause(drive_root, task_id: str, *, window=None) -> dict:
    """``hold_cause`` of my held own wake from its records: its pool row's metadata (memory), its pause row and, only
    when its tree's latch refused it, its paused members' rows (one compact hot-facts read each, no task body). An
    unreadable record proves nothing, and only what it would have proven is lost: a pause the hot facts name as the
    owner's, a sleep or a technical one stays that, and a money stop whose task record is unreadable falls back to the
    launch stamp. Its queue row is read under the queue lock (``queue_hold``). ``window`` (the display's own read,
    given only while consciousness is on) asks for the room a Resume would add now; the room is read afresh
    (``_resume_room``), never from that window. ``started_at`` (ISO) is the wake's own start as its pause row keeps it
    (a pause never moves it): its block names it in the viewer's clock; an unusable value drops only the time."""
    from ouroboros.budget_pause import RAIL_DISPATCH_REFUSED, budget_pause_row
    from ouroboros.consciousness_allowance import allowance_stopped, fenced_allowance_members, wake_ceiling_metadata
    from ouroboros.owner_pause import fence_closed
    from ouroboros.store import acquisition_budget
    from ouroboros.store_hot_facts import controls
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import continuation_refusal, pause_marker
    from supervisor import queue as q
    from supervisor.consciousness_carriers import paused_tree_members

    try:
        with q._queue_lock:  # the pool's own row: its metadata and what it holds the wake with, decided in place
            row = next((task for task in q.PENDING if str(task.get("id") or "") == task_id), None)
            # A row gone since the clock listed the wake held (dispatch or removal won between the two locks) proves
            # nothing: unknown, never a queue position, and no stored fact (an old pause, a fence) is read as its hold.
            if row is None:
                return {"cause": "", "ceiling_usd": None}
            row, metadata = dict(row), dict(row.get("metadata") or {})
            held = queue_hold(row, q.BUDGET_ROOT_FENCES)
            # Match the marker's refusal to the revoked grant outside the lock. Other vetoes still win.
            refusal = dict(continuation_refusal(row))
            observed = {**row, "_budget_pause": pause_marker(row)} if refusal else row
            veto = queue_veto(observed, q.BUDGET_ROOT_FENCES)
        facts = controls(drive_root, task_id)
        own = facts.get("budget_pause") or {}
        started = _start_of(own)
        fence = facts.get("owner_pause") or {}
        if fence_closed(fence) and task_id not in (fence.get("selected_members") or {}):
            return {"cause": "owner", "ceiling_usd": None, **started}
        witnesses = []
        members = []
        if own.get("rail") == RAIL_DISPATCH_REFUSED and own.get("scope") == "root":
            with q._queue_lock:
                latch = (q.BUDGET_ROOT_FENCES.get(task_id) or {}).copy()
            if latch and latch.get("cause") != "owner_pause":
                witnesses = list(fenced_allowance_members(drive_root, task_id, latch.get("fence_id") or ""))
            members = witnesses or [budget_pause_row(root or drive_root, member)
                                    for member, root, _ in paused_tree_members(task_id)]
    except Exception:
        log.debug("The pause of held wake %s is unreadable; its cause stays unknown", task_id, exc_info=True)
        return {"cause": "", "ceiling_usd": None}
    if own.get("reason") == "budget":  # only a money stop needs the record: the ceiling an earlier Resume may have moved
        try:
            with acquisition_budget(0.05):
                metadata = wake_ceiling_metadata(load_task_result(drive_root, task_id, strict=True) or {}) or metadata
        except Exception:
            log.debug("The task record of held wake %s is unreadable; its launch stamp stands", task_id, exc_info=True)
    result = {**hold_cause(metadata, own, members, held, veto, refusal=refusal), **started}
    if window is not None and allowance_stopped(metadata, own, witnesses):
        result.update(_resume_room(drive_root, task_id, metadata, own))
    if result["cause"] == "total_budget":
        from supervisor.month_return import returning

        if returns := returning([row]).get(task_id):  # the monthly limit stopped it: it goes on without a press
            result["returns_on"] = returns
    return result


def _start_of(own: dict) -> dict:
    """``{"started_at": ISO}`` of the wake's own start as its pause row keeps it, or nothing: an absent or unusable
    value costs only the time, never the cause it rides with."""
    value = own.get("started_at")
    if type(value) not in (int, float) or not value > 0:
        return {}
    try:
        return {"started_at": datetime.fromtimestamp(value, tz=timezone.utc).isoformat()}
    except (OverflowError, OSError, ValueError):
        return {}


def own_clock_spending_stop(tool_ctx: Any, rail: str, scope: str = "", *, cost_ceiling: Any = None) -> bool:
    """Whether an own-clock consciousness wake ends as ``Stopped`` on a spending limit instead of parking.

    Applies ONLY to the wake root itself on Total budget or rolling-24h consciousness allowance.
    Owner Pause, Restart, Panic, technical/authority pauses, model sleep, delegated children,
    lifted producer allowances, and lowered/standalone per-task cost caps keep parking as before (Q3=A).
    """
    from ouroboros.budget_pause import RAIL_DISPATCH_REFUSED, RAIL_GLOBAL_EXHAUSTED, RAIL_GRACEFUL_CEILING
    from ouroboros.consciousness_authority import is_own_clock_wake
    from ouroboros.task_pacing import COST_BASIS_POLICY_UNVERIFIED

    if tool_ctx is None:
        return False
    metadata = getattr(tool_ctx, "task_metadata", None)
    if not is_own_clock_wake(metadata):
        return False
    task_id = str(getattr(tool_ctx, "task_id", "") or "")
    root_id = str(getattr(tool_ctx, "root_task_id", "") or (metadata.get("root_task_id") if isinstance(metadata, dict) else "") or "")
    if root_id and task_id and root_id != task_id:
        return False
    if rail == RAIL_GLOBAL_EXHAUSTED or (rail == RAIL_DISPATCH_REFUSED and scope == "global"):
        return True
    if not isinstance(metadata, dict) or isinstance(metadata.get("producer_allowance_lifted"), dict):
        return False
    ceiling = cost_ceiling if cost_ceiling is not None else getattr(tool_ctx, "_cost_ceiling", None)
    if ceiling is not None and str(getattr(ceiling, "basis", None) or "").startswith(COST_BASIS_POLICY_UNVERIFIED):
        return False
    effective = metadata
    budget_root = getattr(tool_ctx, "budget_drive_root", None) or getattr(tool_ctx, "drive_root", None)
    if budget_root is None:
        try:
            from ouroboros.usage_accounting import current_usage_scope
            scope_obj = current_usage_scope()
            budget_root = getattr(scope_obj, "drive_root", None) if scope_obj is not None else None
        except Exception:
            budget_root = None
    if budget_root and task_id:
        try:
            from ouroboros.consciousness_allowance import wake_ceiling_metadata
            from ouroboros.task_results import load_task_result
            loaded = load_task_result(pathlib.Path(budget_root), task_id, strict=True)
            if isinstance(loaded, dict):
                effective = wake_ceiling_metadata(loaded) or metadata
        except Exception:
            log.debug("Could not read renewed ceiling metadata for wake %s; keeping pause", task_id, exc_info=True)
            return False
    source = str(effective.get("root_cost_ceiling_source") or "")
    if rail not in {RAIL_GRACEFUL_CEILING, RAIL_DISPATCH_REFUSED} or source not in {"allowance", "both"}:
        return False
    # A hard per-task cap lowered below the rolling allowance keeps its owner Resume door (Astra B2).
    if ceiling is not None:
        cap = getattr(ceiling, "root_cap_usd", None)
        allow = getattr(ceiling, "ceiling_usd", None)
        if isinstance(cap, (int, float)) and cap > 0 and isinstance(allow, (int, float)) and cap < allow:
            return False
    if rail == RAIL_DISPATCH_REFUSED and scope == "root":
        # A physical root-scope ledger refusal only fires on root_limit_usd (per-task cap), not on producer allowance.
        return False
    return True


def is_budget_stopped_wake(row: Any) -> bool:
    """True when an own-clock wake ended cleanly on a spending limit without parking in ``budget_pause``."""
    return (isinstance(row, dict)
            and str(row.get("reason_code") or "") == "budget_exhausted"
            and str(row.get("status") or "") in {"cancelled", "failed"})
