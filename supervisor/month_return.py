"""What the monthly limit stopped goes on by itself: when the month turns, and when the sum is raised.

Nothing is written when money stops a work. Each question is answered from the queue row itself, the saved monthly sum
and the last Panic: the shared money stopped this row (``_stopped_at``) after the sum was set and after the last Panic
(``returning``), and that stop is over (``tick``): the month it belongs to has ended, or the sum was raised since.
Everything else waits for its own word: a Pause, a Stop, Panic, a restart's hold, a task's own cap, a stop from before
the sum was set or by the total budget.

The assignment pass presses the ordinary Resume door as the host, one work a pass, so each refusal of that door holds.
"""
from __future__ import annotations

import datetime as _dt
import logging
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ouroboros.budget_pause import RAIL_DISPATCH_REFUSED, RAIL_GLOBAL_EXHAUSTED
from ouroboros.budget_period import month_bounds
from ouroboros.deadline_utils import parse_deadline_ts
from ouroboros.settings_setup_contract import budget_month, month_ends, monthly_budget
from ouroboros.usage_origin import payer_root
from ouroboros.work_stop import continuation_refusal, current_stop

log = logging.getLogger(__name__)

# The owner's answer of 2026-12-26: works the month stopped go on also when he raises the sum in the middle of it.
# False leaves them to the first of the month and to Resume.
RAISE_RETURNS = True
MONTH_WORDS, RAISE_WORDS = "the monthly limit started over", "the monthly limit was raised"  # what the mind is told
_RETRY_SEC = 600.0
_REFUSED: Dict[Tuple[str, float], float] = {}  # (task, its stop) the door refused here -> when, on the monotonic clock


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
            or current_stop(dict(task)).get("cause") != "money" or continuation_refusal(dict(task))):
        return None
    if pause.get("exact_continuation") and pause.get("rail") not in {RAIL_GLOBAL_EXHAUSTED, RAIL_DISPATCH_REFUSED}:
        return None
    return _instant(pause.get("paused_at"))


def _stops(rows: Iterable[Any]) -> List[Tuple[float, Dict[str, Any]]]:
    """``(when, row)`` of the works that will go on by themselves, oldest stop first; none while no month rules or while
    the last Panic is not known."""
    monthly = monthly_budget()
    since = _instant(monthly.since) if monthly else None
    if since is None:
        return []
    stops = [(at, task) for task in rows if isinstance(task, dict) and (at := _stopped_at(task)) is not None and at >= since]
    if stops:
        from supervisor.panic_choice import last_panic
        from supervisor.state import load_state

        try:
            panic = last_panic(load_state())
        except LookupError:
            return []
        # A Panic puts no hold over a work money had already stopped: only the times tell which came last.
        stops = [(at, task) for at, task in stops if panic is None or at > panic / 1e9]
    return sorted(stops, key=lambda stop: stop[0])


def _over(monthly: Any) -> Tuple[float, float]:
    """``(the first midnight of this month, the instant every earlier stop is over)``."""
    turned = month_bounds(budget_month(), monthly.zone)[0]
    return turned, max(turned, _instant(monthly.raised_at) or 0.0) if RAISE_RETURNS else turned


def _spent(q: Any, task: Mapping[str, Any], known: Dict[str, bool]) -> bool:
    """Whether the money this work needs is gone, one ledger read for each payer. An unreadable ledger raises."""
    from ouroboros.usage_admission import global_limit_reached

    payer = str(payer_root(task, q.DRIVE_ROOT))
    if payer not in known:
        known[payer] = global_limit_reached(payer)
    return known[payer]


def returning(rows: Iterable[Any]) -> Dict[str, str]:
    """``{task id: when it goes on}`` of the queue rows that need nobody's press: the first of the next month, or, for a
    work whose stop is over and that has money again, the past instant it ended at. One the door refused here is a
    person's turn like any other stopped work, until the door takes it."""
    from supervisor import queue as q

    stops = [(at, task) for at, task in _stops(rows) if (str(task.get("id") or ""), at) not in _REFUSED]
    if not stops:
        return {}
    over, resets, spent = _over(monthly_budget())[1], month_ends(), {}

    def when(at: float, task: Dict[str, Any]) -> str:
        try:
            due = at < over and not _spent(q, task, spent)
        except Exception:
            due = False  # with an unreadable ledger nothing starts; the next month is still true
        return _dt.datetime.fromtimestamp(over if due else resets, tz=_dt.timezone.utc).isoformat()

    return {str(task.get("id") or ""): when(at, task) for at, task in stops}


def told_when(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The census's copies of the queue rows, each work that will go on with its instant on its own pause
    (``returns_on``). Where that cannot be told, a card says what it says of any stopped work."""
    try:
        returns = returning(rows)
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
                "the limit is raised.")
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
    turned, over = _over(monthly)
    due = [(at, task) for at, task in _stops(rows) if at < over]
    for gone in _REFUSED.keys() - {(str(task.get("id") or ""), at) for at, task in due}:
        del _REFUSED[gone]
    stopped = {str(task.get("id") or "") for task in rows if task["_budget_pause"].get("reason") != "sleep"}
    spent: Dict[str, bool] = {}
    for at, task in due:
        task_id = str(task.get("id") or "")
        tree = str(task.get("root_task_id") or task_id)
        asked_before = _REFUSED.get((task_id, at))
        if tree != task_id and tree in stopped or asked_before is not None and time.monotonic() - asked_before < _RETRY_SEC:
            continue  # a helper follows its root
        answer = _press(q, task, tree, MONTH_WORDS if at < turned else RAISE_WORDS, spent)
        if answer is None:
            continue
        if answer.get("ok"):
            _REFUSED.pop((task_id, at), None)
        else:
            _REFUSED[task_id, at] = time.monotonic()
            log.info("The monthly limit no longer stops %s, but Resume refused it: %s", task_id, answer.get("error"))
        return answer
    return None


def _press(q: Any, task: Dict[str, Any], tree: str, words: str, spent: Dict[str, bool]) -> Optional[Dict[str, Any]]:
    """The ordinary Resume door as the host; None where it must not be pressed now: no money, or a newer control."""
    from ouroboros.control_actor import host_control
    from ouroboros.owner_pause import asked_pause
    from supervisor.sleep_wake import _vetoed

    try:
        if _spent(q, task, spent):  # a work that never started would go, stop again and say so in Main, every pass
            return None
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
