"""Schedule time facts for the task queue: cron and timezone parsing, due instants, and the
automatic pass's wake (``pass_due`` / ``note_pass``: when a pass has something new to decide)."""

from __future__ import annotations

import datetime
import logging
import os
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)


def timezone_for_schedule(record: Dict[str, Any]) -> datetime.tzinfo:
    raw = str(record.get("timezone") or "").strip()
    if raw:
        try:
            return ZoneInfo(raw)
        except Exception:
            log.warning("Invalid schedule timezone %r; falling back to local time", raw)
    # Blank timezone -> DST-aware system local zone (platform-layer SSOT).
    from ouroboros.platform_layer import local_zoneinfo

    return local_zoneinfo()


def parse_schedule_time(value: Any, tz: datetime.tzinfo) -> Optional[datetime.datetime]:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
        return (parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=tz)).astimezone(tz)
    except (ValueError, OverflowError):
        return None


def next_cron_time(expr: str, base: datetime.datetime) -> datetime.datetime:
    from croniter import croniter

    return croniter(str(expr or ""), base).get_next(datetime.datetime)


def once_due(trigger: Dict[str, Any], tz: datetime.tzinfo, now: datetime.datetime) -> tuple[bool, str]:
    """``(due, error)`` for a one-shot ``{"type": "once", "run_at": <ISO>}`` trigger.

    Fires at/after ``run_at`` (a past instant is due immediately); an unparseable or
    missing ``run_at`` is a typed record error, never a silent skip. Pure — the
    caller supplies the clock, so the selection logic is unit-testable."""
    run_at = parse_schedule_time((trigger or {}).get("run_at"), tz)
    if run_at is None:
        return False, "invalid or missing run_at for one-shot schedule"
    return now.timestamp() >= run_at.timestamp(), ""


def record_last_error(record: Dict[str, Any], message: str) -> bool:
    """Set ``record["last_error"]`` and report whether the value actually CHANGED.

    Write-churn guard: a permanently invalid record produces the identical error
    text on every scheduler tick — that is not a new fact and must not rewrite the
    whole table each tick."""
    edits = _last_error_edit(record, message)
    record.update(edits)
    return bool(edits)


def _last_error_edit(record, message):
    text = str(message)
    return {"last_error": text} if str(record.get("last_error") or "") != text else {}


def firing_point(record: Dict[str, Any], now_utc: datetime.datetime):
    """The current firing instant and timing edits, or None when there is nothing to do.

    Shared by the sweep's off-lock selection and the decision after in-pass row transitions.
    This reads no admission authority; a candidate still needs the live queue and controls.
    """
    from supervisor.schedule_occurrence import holding

    if record.get("delete_requested_at") or not record.get("enabled", True) or holding(record, now_utc):
        return None
    trigger = record.get("trigger") if isinstance(record.get("trigger"), dict) else {}
    kind = str(trigger.get("type") or "cron").strip().lower()
    tz = timezone_for_schedule(record)
    now = now_utc.astimezone(tz)
    due_at, error, edits = "", "", {}
    if kind == "once":
        if not record.get("completed_at"):  # Never re-fire a consumed receipt.
            due, error = once_due(trigger, tz, now)
            if due:
                due_at = str(trigger.get("run_at") or "")
    elif kind == "watch":  # an observed change not yet carried by an admitted run (supervisor.schedule_watch)
        from supervisor.schedule_watch import due_at as watch_due

        due_at = watch_due(record, now_utc)
    elif kind != "cron":
        error = f"unsupported trigger type: {kind}"
    elif not (expr := str(trigger.get("expr") or record.get("cron") or "").strip()):
        error = "missing cron expression"
    else:
        next_run = parse_schedule_time(record.get("next_run_at"), tz)
        if next_run is None:
            try:
                next_run = next_cron_time(expr, now - datetime.timedelta(minutes=1))
                edits["next_run_at"] = next_run.isoformat()
            except Exception as exc:
                next_run = None
                error = f"{type(exc).__name__}: {exc}"
        if next_run is not None and next_run.timestamp() <= now_utc.timestamp():
            due_at = next_run.isoformat()
    if error:
        edits.update(_last_error_edit(record, error))
    if edits or due_at or not str(record.get("id") or "").strip():
        return due_at, now, edits
    return None


def retention_time(record: Dict[str, Any]) -> Any:
    from supervisor.schedule_view import _is_consumed_once

    return record.get("delete_requested_at") or (record.get("completed_at") if _is_consumed_once(record) else "")


def prune_consumed_once_records(tasks: list, cutoff_epoch: float, *, work_settled=None) -> tuple[list, int]:
    """``(kept, pruned_count)`` — drop CONSUMED one-shot and watch records (``trigger.type``
    + ``enabled=False`` + ``completed_at``) whose completion is older than
    the unified GC retention cutoff (epoch seconds; ``retention.age_cutoff``). The
    caller's ``work_settled`` predicate keeps a consumed continuation as its
    task's binding/Restore row until that task settles (consumption alone is not
    settlement); an independent one is a durable receipt that ages out. ONLY these are pruned: a
    disabled CRON row is a standing schedule the owner may re-enable, and is kept
    even if it carries a stray ``completed_at``. ENABLED records are never pruned,
    nor one whose occurrence has not settled (#1315); an unparseable ``completed_at``
    is kept, conservatively."""
    kept, pruned = [], 0
    for record in tasks:
        if (isinstance(record, dict) and not record.get("enabled", True)
                and not record.get("delete_requested_at")
                and record.get("completed_at") and not isinstance(record.get("occurrence"), dict)):
            trigger = record.get("trigger") if isinstance(record.get("trigger"), dict) else {}
            if str(trigger.get("type") or "") in ("once", "watch"):  # a consumed watch is history too
                done = parse_schedule_time(record.get("completed_at"), datetime.timezone.utc)
                if done is not None and done.timestamp() < float(cutoff_epoch):
                    if work_settled is not None and not work_settled(record):
                        kept.append(record)
                        continue
                    pruned += 1
                    continue
        kept.append(record)
    return kept, pruned


def schedule_next_run(record: Dict[str, Any], *, base: Optional[datetime.datetime] = None) -> str:
    trigger = record.get("trigger") if isinstance(record.get("trigger"), dict) else {}
    if str(trigger.get("type") or "cron") != "cron":
        return ""
    expr = str(trigger.get("expr") or record.get("cron") or "").strip()
    if not expr:
        return ""
    tz = timezone_for_schedule(record)
    base_dt = base.astimezone(tz) if base is not None else datetime.datetime.now(tz)
    return next_cron_time(expr, base_dt).isoformat()


# ---------------------------------------------------------------------------
# The automatic pass's wake (cost law L9): when ``queue_schedules.check_scheduled_tasks`` has
# something new to decide. The supervisor tick used to start it on every tick (31 passes a
# minute on 01.11), each taking Q and the table's file lock and copying the table, though
# nothing it decides on had changed. A completed pass records, per data root, what it decided
# on (``note_pass``) and the tick asks ``pass_due`` before starting the next one:
#
# * a process with no completed pass passes first;
# * a write of the table by any writer in any process wakes it — the file identity the pass
#   recorded under its own table lock, so no write can land unseen between its decision and it;
# * the earliest FUTURE instant the pass left wakes it: a cron or one-shot occurrence, a hold's
#   ``retry_after``, a withdrawn or consumed row's retention cutoff;
# * only while rows wait on facts the table does not revise — an occurrence in flight, an open
#   or unobserved previous run, a follow-up's origin controls, a hold, a due row it could not
#   start, a removal its settlement still blocks — the existing maintenance cadence
#   (``BODY_MAINTENANCE_INTERVAL_SEC``) observes them, never a per-tick loop.
#
# An incomplete pass (contention, a stop, a raise) records nothing, so the next tick retries as
# before. Process memory only: the table and the queue stay the authorities.
# ---------------------------------------------------------------------------

_WAKES: Dict[str, Dict[str, Any]] = {}


def table_identity(path: Any) -> Any:
    """The table file's identity: every committed write replaces it (new inode, size, mtime)."""
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        return None
    except OSError:
        return object()  # unreadable: never equal, so the pass runs and reports it
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def pass_due(root: Any, now: float) -> bool:
    """Whether the automatic pass has anything new to decide for ``root`` at epoch ``now``."""
    from ouroboros.runtime_limits import BODY_MAINTENANCE_INTERVAL_SEC
    from supervisor.queue_schedules import _scheduled_tasks_path

    wake = _WAKES.get(str(root))
    if wake is None or table_identity(_scheduled_tasks_path(root)) != wake["identity"]:
        return True
    if wake["due_at"] is not None and now >= wake["due_at"]:
        return True
    return wake["observe"] and now >= wake["at"] + BODY_MAINTENANCE_INTERVAL_SEC


def keeps_awake(row: Dict[str, Any]) -> bool:
    """Whether this computer stays awake on mains power for the row's next hour: its author's choice, ``keep_awake``;
    None, unsaid: a one-time hour does, a recurring one does not. A row older than the choice has no such field and
    holds nothing: nobody decided. A watch has no hour."""
    trigger, chosen = row.get("trigger"), row.get("keep_awake")
    kind = str((trigger.get("type") if isinstance(trigger, dict) else "") or "cron").strip().lower()
    return "keep_awake" in row and kind in ("cron", "once") and (chosen if isinstance(chosen, bool) else kind == "once")


def named_hour(root: Any, *, own: bool) -> Optional[float]:
    """The nearest hour of an enabled schedule nothing holds that ``keeps_awake``, as the last pass read the table.
    ``own``: the mind's own schedules count too (they wait while consciousness is off)."""
    hours = (_WAKES.get(str(root)) or {}).get("hours") or {}
    return min((at for mine, at in hours.items() if at is not None and (own or not mine)), default=None)


def note_pass(root: Any, data: Dict[str, Any], identity: Any, retention_sec: float,
              now_utc: datetime.datetime, *, observe_legacy: bool = False) -> None:
    """Record, from the table a completed pass decided on, when the next one is due.

    Only FUTURE instants wake by time: a row already due that the pass could not start (its
    previous run still open, unknown queue state, a hold, a contended read) waits on other
    facts, which the observation cadence re-reads. Legacy unrun bindings (including a
    failed inventory of them) need the same cadence even on otherwise quiet disabled rows."""
    from ouroboros.consciousness_authority import schedule_requires_own_time
    from supervisor.followup_policy import relation_kind
    from supervisor.queue_schedules import _needs_outcome_scan
    from supervisor.schedule_lifecycle import needs_skill_adoption
    from supervisor.schedule_watch import due_at as watch_due, note as note_watch

    utc, instants, hours = datetime.timezone.utc, [], {False: [], True: []}
    retention = datetime.timedelta(seconds=retention_sec)
    observe = observe_legacy or bool(data.get("followup_restart"))
    for row in data.get("tasks") or []:
        if not isinstance(row, dict):
            continue
        hold = row.get("hold") if isinstance(row.get("hold"), dict) else {}
        withdrawn = retention_time(row)
        instants.append(parse_schedule_time(hold.get("retry_after"), utc) if hold else None)
        if withdrawn:
            at = parse_schedule_time(withdrawn, utc)
            instants.append(at + retention if at is not None else now_utc)
        observe = observe or bool(
            isinstance(row.get("occurrence"), dict) or row.get("previous_run_open") or hold
            or row.get("followup_hold") or row.get("followup_wait")
            or _needs_outcome_scan(row) or needs_skill_adoption(row)
            or (row.get("enabled", True) and not withdrawn and relation_kind(row) != "independent"))
        if withdrawn or not row.get("enabled", True) or isinstance(row.get("occurrence"), dict):
            continue
        trigger = row.get("trigger") if isinstance(row.get("trigger"), dict) else {}
        kind, tz = str(trigger.get("type") or "cron").strip().lower(), timezone_for_schedule(row)
        named = None
        if kind == "cron" and str(trigger.get("expr") or row.get("cron") or "").strip():
            named = parse_schedule_time(row.get("next_run_at"), tz) or now_utc
        elif kind == "once" and not row.get("completed_at"):
            named = parse_schedule_time(trigger.get("run_at"), tz)  # unreadable: its error is recorded
        elif kind == "watch" and (observed := watch_due(row, now_utc)):
            instants.append(parse_schedule_time(observed, utc))  # due now: the observation cadence retries it
        instants.append(named)
        if named is not None and keeps_awake(row) and not (hold or row.get("followup_hold") or row.get("followup_wait")):
            hours[schedule_requires_own_time(row)].append(named.timestamp())
    cutoff = now_utc.timestamp()
    due_times = [at.timestamp() for at in instants if at is not None]
    _WAKES[str(root)] = {"identity": identity, "at": cutoff,
                         "observe": observe or any(at <= cutoff for at in due_times),
                         "due_at": min((at for at in due_times if at > cutoff), default=None),
                         "hours": {own: min((at for at in named if at > cutoff), default=None) for own, named in hours.items()}}
    note_watch(root, data, identity, now_utc)  # the watch reader's wake from the same table
