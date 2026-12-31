"""What the monthly limit stopped goes on by itself: when the month turns, and when the sum is raised.

Nothing is written when money stops a work. Each question is answered from the queue row itself, the saved monthly sum
and the last Panic. One list (``_stops``) says who goes on without a press, and the card, the count and the pass all read
it; its turn comes when its stop is over (``tick``): the month it belongs to has ended, or the sum was raised since.
Everything else waits for its own word: a Pause, a Stop, Panic, a restart's hold, a task's own cap, a stop from before
the sum was set or by the total budget.

The assignment pass presses the ordinary Resume door as the host, one work a pass, so each refusal of that door holds. One
that no clock heals leaves the work to a person: only that is written, on the pause itself, and it goes with the pause.
"""
from __future__ import annotations

import datetime as _dt
import logging
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from ouroboros.budget_pause import RAIL_DISPATCH_REFUSED, RAIL_GLOBAL_EXHAUSTED
from ouroboros.budget_period import month_bounds
from ouroboros.deadline_utils import parse_deadline_ts
from ouroboros.settings_setup_contract import budget_month, monthly_budget
from ouroboros.usage_origin import payer_root
from ouroboros.work_stop import continuation_refusal, current_stop

log = logging.getLogger(__name__)

# The owner's answer of 2026-12-26: works the month stopped go on also when he raises the sum in the middle of it.
# False leaves them to the first of the month and to Resume.
RAISE_RETURNS = True
MONTH_WORDS, RAISE_WORDS = "the monthly limit started over", "the monthly limit was raised"  # what the mind is told
_RETRY_SEC = 600.0  # between two tries of the pass over a refusal that ends by itself; nobody else is told of it
_TRIED: Dict[Tuple[str, float], float] = {}  # (task, its stop) -> when the door last refused it so, on the monotonic clock
_PERSON = "left_to_person"  # on the row's pause: the door's refusal that only a person can settle
# What ends by itself: a restart or an update, sent work that settles, a root or another change that comes first, a disk
# or a ledger that cannot be read or written now, a price still being read. Any other refusal is a person's turn.
_HEALS = frozenset({
    "restart_no_resume", "update_in_progress", "pause_source_settling", "external_runs_unsettled",
    "owner_pause_effects_unsettled", "predecessor_writers_unsettled", "root_still_paused", "selection_authority_changed",
    "budget_still_exhausted", "tariff_reading", "snapshot_not_persisted", "external_custody_unreadable",
    "owner_pause_custody_unreadable", "cancellation_authority_unavailable", "selection_authority_unavailable",
    "selection_observation_unavailable", "monetary_authority_unavailable", "root_accounting_unavailable",
})


def _instant(value: Any) -> Optional[float]:
    """A stop's time as its row holds it: seconds (an exact pause) or ISO text (a work that never started)."""
    if type(value) in (int, float):
        return float(value)
    moment = parse_deadline_ts(value)
    return None if moment is None else moment.timestamp()


def _stopped_at(task: Mapping[str, Any]) -> Optional[float]:
    """When the money all works share stopped this queue row; None for any other stop, or one without a time.

    Sleeps and an owner's Pause carry the scope ``global`` too, so the rail decides; a row that never started has none.
    """
    pause = task.get("_budget_pause")
    if (not isinstance(pause, dict) or pause.get("scope") != "global"
            or pause.get(_PERSON) or current_stop(dict(task)).get("cause") != "money" or continuation_refusal(dict(task))):
        return None
    if pause.get("exact_continuation") and pause.get("rail") not in {RAIL_GLOBAL_EXHAUSTED, RAIL_DISPATCH_REFUSED}:
        return None
    return _instant(pause.get("paused_at"))


def _tree(task: Mapping[str, Any]) -> str:
    return str(task.get("root_task_id") or task.get("id") or "")


def _stops(q: Any, rows: Iterable[Any]) -> List[Tuple[float, Dict[str, Any]]]:
    """``(when, row)`` of the works that go on by themselves; none while no month rules, while a Panic stands or while
    the last one is not known. A helper of a stopped root is one of them only with that root."""
    from ouroboros.installation_stop import installation_panic
    from ouroboros.parked_deadline import expired_park
    from supervisor.panic_choice import last_panic
    from supervisor.state import load_state

    monthly = monthly_budget()
    since = _instant(monthly.since) if monthly else None
    if since is None:
        return []
    paused = {str(task.get("id") or ""): task for task in rows
              if isinstance(task, dict) and isinstance(task.get("_budget_pause"), dict)}
    stops = {task_id: (at, task) for task_id, task in paused.items()
             if (at := _stopped_at(task)) is not None and at >= since and not expired_park(task)}
    if not stops or installation_panic(q.DRIVE_ROOT):
        return []
    try:
        panic = last_panic(load_state())
    except LookupError:
        return []
    # A Panic puts no hold over a work money had already stopped: only the times tell which came last.
    stops = {task_id: stop for task_id, stop in stops.items() if panic is None or stop[0] > panic / 1e9}
    return [stop for stop in stops.values() if (tree := _tree(stop[1])) in stops or tree not in paused
            or paused[tree]["_budget_pause"].get("reason") == "sleep"]


def _over(monthly: Any) -> Tuple[float, float, float]:
    """``(the first midnight of this month, the instant every earlier stop is over, the first of the next month)``."""
    turned, resets = month_bounds(budget_month(), monthly.zone)
    return turned, max(turned, _instant(monthly.raised_at) or 0.0) if RAISE_RETURNS else turned, resets


def _has_money(q: Any, task: Mapping[str, Any], spent: Dict[str, Optional[bool]], read: Callable[[str], Any]) -> bool:
    """Whether the payer of this work is known to have money: one question for each, an unanswered one is no money."""
    payer = str(payer_root(task, q.DRIVE_ROOT))
    if payer not in spent:
        try:
            spent[payer] = read(payer)
        except Exception:
            log.debug("The money of %s cannot be read now", payer, exc_info=True)
            spent[payer] = None
    return spent[payer] is False


def returning(rows: Iterable[Any], spent: Optional[Mapping[str, Optional[bool]]] = None) -> Dict[str, str]:
    """``{task id: when it goes on}`` of the queue rows that need nobody's press: the first of the next month, or, for a
    work whose stop is over and that has money again, the past instant it ended at. ``spent`` is what the caller has
    already read of a payer's limit; any other is read as a display reads."""
    from ouroboros.usage_admission import global_limit_reached
    from ouroboros.usage_store import published_display_reads
    from supervisor import queue as q

    if not (stops := _stops(q, rows)):
        return {}
    _turned, over, resets = _over(monthly_budget())
    ended, begins = (_dt.datetime.fromtimestamp(at, tz=_dt.timezone.utc).isoformat() for at in (over, resets))
    known = dict(spent or {})
    with published_display_reads():
        return {str(task.get("id") or ""): ended if at < over and _has_money(
            q, task, known, lambda payer: global_limit_reached(payer, display=True)) else begins for at, task in stops}


def told_when(rows: List[Dict[str, Any]], spent: Optional[Mapping[str, Optional[bool]]] = None) -> List[Dict[str, Any]]:
    """The census's copies of the queue rows, each work that will go on with its instant on its own pause
    (``returns_on``). Where that cannot be told, a card says what it says of any stopped work."""
    try:
        returns = returning(rows, spent)
    except Exception:
        log.warning("Whether stopped works go on by themselves could not be told", exc_info=True)
        return rows
    return [{**row, "_budget_pause": {**row["_budget_pause"], "returns_on": returns[str(row["id"])]}}
            if str(row.get("id") or "") in returns else row for row in rows]


def paused_words() -> str:
    """What Main is told when the limit pauses queued works before their first call."""
    if not budget_month():
        return ("Model budget reached. Queued tasks that need paid model calls are paused before dispatch; work whose next "
                "call can still run free continues. Raising the limit does not resume them automatically: Resume continues "
                "each one.")
    if RAISE_RETURNS:
        return ("The monthly limit is reached. Queued tasks that need paid model calls are paused before dispatch; work whose "
                "next call can still run free continues. The paused tasks go on by themselves when the month starts over or "
                "you raise the limit above what is spent.")
    return ("The monthly limit is reached. Queued tasks that need paid model calls are paused before dispatch; work whose "
            "next call can still run free continues. The paused tasks go on by themselves when the month starts over; after a "
            "raise of the limit, Resume continues each one.")


def tick(q: Any) -> Optional[Dict[str, Any]]:
    """Press Resume for the oldest work whose stop is over, at most one a pass; the door's answer, None without a press."""
    monthly = monthly_budget()
    if monthly is None:
        return None
    with q._queue_lock:
        rows = [dict(task) for task in q.PENDING if isinstance(task, dict) and isinstance(task.get("_budget_pause"), dict)]
    turned, over, _resets = _over(monthly)
    due = {(str(task.get("id") or ""), at): task for at, task in sorted(_stops(q, rows), key=lambda stop: stop[0]) if at < over}
    for gone in _TRIED.keys() - due.keys():
        del _TRIED[gone]
    stopped = {str(task.get("id") or "") for task in rows if task["_budget_pause"].get("reason") != "sleep"}
    spent: Dict[str, Optional[bool]] = {}
    for (task_id, at), task in due.items():
        tried, tree = _TRIED.get((task_id, at)), _tree(task)
        if tree != task_id and tree in stopped or tried is not None and time.monotonic() - tried < _RETRY_SEC:
            continue  # a helper follows its root
        answer = _press(q, task, tree, MONTH_WORDS if at < turned else RAISE_WORDS, spent)
        if answer is None:
            continue
        if not answer.get("ok"):
            log.info("The monthly limit no longer stops %s, but Resume refused it: %s", task_id, answer.get("error"))
            if answer.get("error") in _HEALS:
                _TRIED[task_id, at] = time.monotonic()
            else:
                _leave_to_person(q, task_id, at, str(answer.get("error") or "refused"))
        return answer
    return None


def _leave_to_person(q: Any, task_id: str, at: float, refusal: str) -> None:
    """This stop is off the list for good: its card asks for a person's Resume, after a restart as well."""
    with q._queue_lock:
        for row in q.PENDING:
            if str(row.get("id") or "") == task_id and _stopped_at(row) == at:
                row["_budget_pause"] = {**row["_budget_pause"], _PERSON: refusal}
    q.persist_queue_snapshot(reason="month_return_refused")


def still_due(q: Any, task: Mapping[str, Any]) -> bool:
    """The door's last question to the host's press, under Q: is this stop still over by the month that rules now?"""
    monthly = monthly_budget()
    return monthly is not None and any(row is task and at < _over(monthly)[1] for at, row in _stops(q, q.PENDING))


def _press(q: Any, task: Dict[str, Any], tree: str, words: str, spent: Dict[str, Optional[bool]]) -> Optional[Dict[str, Any]]:
    """The ordinary Resume door as the host; None where it must not be pressed now: no money, or a newer control."""
    from ouroboros.control_actor import host_control
    from ouroboros.owner_pause import asked_pause
    from ouroboros.usage_admission import global_limit_reached
    from supervisor.sleep_wake import _vetoed

    # A work that never started would go without money, stop again and say so in Main, every pass.
    if not _has_money(q, task, spent, global_limit_reached):
        return None
    try:
        # A press on a paused root lifts its Pause. This reading of it goes to the door, which refuses a later one.
        asked = asked_pause((task.get("budget_drive_root") or q.DRIVE_ROOT, payer_root(task, q.DRIVE_ROOT)), tree)
        if _vetoed(q, {key: value for key, value in task.items() if key != "_budget_pause"}):
            return None
    except Exception:
        log.debug("Whether %s may go on cannot be read now", task.get("id"), exc_info=True)
        return None
    try:
        with host_control(words):
            return q.resume_budget_paused_task(str(task.get("id") or ""), asked=asked)
    except Exception as exc:  # one work whose Resume breaks holds up neither the others nor every pass
        log.warning("Resume of %s failed", task.get("id"), exc_info=True)
        return {"ok": False, "error": type(exc).__name__}
