"""Schedule time facts for the task queue: cron and timezone parsing, due instants, a recurring
schedule's end (``until``), and the automatic pass's wake (``pass_due`` / ``note_pass``: when a
pass has something new to decide)."""

from __future__ import annotations

import datetime
import logging
import os
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

_BOUNDED_CRON_ON_DISK = "bounded_cron"


def _schedule_table_trigger(data: Dict[str, Any], *, encoding: bool) -> Dict[str, Any]:
    rows = data.get("tasks")
    if not isinstance(rows, list):
        return data
    source, target = ("cron", _BOUNDED_CRON_ON_DISK) if encoding else (_BOUNDED_CRON_ON_DISK, "cron")
    changes = None
    for index, row in enumerate(rows):
        trigger = row.get("trigger") if isinstance(row, dict) else None
        if not isinstance(trigger, dict):
            continue
        if trigger.get("type") != source or (encoding and row.get("until", "") == ""):
            continue
        if changes is None:
            changes = list(rows)
        changes[index] = {**row, "trigger": {**trigger, "type": target}}
        if not encoding and row.get("until", "") == "":
            changes[index]["until"] = None  # damaged bounded row: keep it unavailable, never unbounded
    return {**data, "tasks": changes} if changes is not None else data


def encode_schedule_table(data: Dict[str, Any]) -> Dict[str, Any]:
    """Use a disk-only trigger kind so an older scheduler cannot treat an end as indefinite."""
    return _schedule_table_trigger(data, encoding=True)


def decode_schedule_table(data: Dict[str, Any]) -> Dict[str, Any]:
    """Restore the logical trigger before selecting work or comparing an occurrence's identity."""
    return _schedule_table_trigger(data, encoding=False)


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


# A recurring schedule's end: ``until`` beside ``timezone``, exclusive. It bounds ADMISSION only. Nothing new starts
# for a firing point or at a moment not before it, a late catch-up and an unstarted claim included; an occurrence
# accepted in time is republished, runs and settles as any other. The effect asks again as it lands: a run with its
# first receipt (``schedule_occurrence._write_receipt``), a note in ``schedule_notes.consume``. An enabled row with no
# run left retires like a fired one-shot; a switched-off one stays its owner's pause, and the end alone dates it.

def _normalize_end(raw: Any) -> str:
    from ouroboros.schedule_contract import normalize_until

    if raw is None:
        raise ValueError("until must be an ISO 8601 instant or absent, not None")
    return normalize_until(raw)


def recurrence_end(record: Dict[str, Any]) -> Optional[datetime.datetime]:
    """When a recurring schedule ends, or None without an end. A stored end that cannot be read raises ValueError: it
    is never taken for no end."""
    trigger = record.get("trigger") if isinstance(record.get("trigger"), dict) else {}
    raw = record.get("until", "")
    if raw == "" or str(trigger.get("type") or "cron").strip().lower() != "cron":
        return None
    until = _normalize_end(raw)
    return datetime.datetime.fromisoformat(until) if until else None


def recurrence_over(record: Dict[str, Any], now: Optional[datetime.datetime] = None,
                    due: Optional[datetime.datetime] = None) -> bool:
    """Whether a recurring schedule may start nothing new: its end came, the firing point ``due`` is not before it, or
    the stored end cannot be read."""
    try:
        end = recurrence_end(record)
    except ValueError:
        return True
    if end is None:
        return False
    moment = now or datetime.datetime.now(datetime.timezone.utc)
    return moment >= end or (due is not None and due >= end)


def _is_consumed_once(record: dict[str, Any]) -> bool:
    """A fired one-shot, exhausted watch or retired recurrence carries a durable completion receipt."""
    trigger = record.get("trigger") if isinstance(record.get("trigger"), dict) else {}
    return bool(record.get("completed_at")) and (
        str(trigger.get("type") or "") in ("once", "watch") or bool(record.get("until")))


def finished(record: dict[str, Any], now: datetime.datetime | None = None) -> bool:
    """History, recorded already or not: a recurring schedule whose end came starts nothing more."""
    return _is_consumed_once(record) or recurrence_over(record, now)


def _retired(record: Dict[str, Any], now: datetime.datetime) -> Dict[str, Any]:
    """The edits that make a recurring row history at its end, never a pause; what it waited for is over too."""
    return {"enabled": False, "completed_at": now.isoformat(), "next_run_at": "",
            **({"hold": None} if record.get("hold") else {})}


# ``enabled: false`` alone cannot say who switched a row off: a human, its end, or a withdrawal. A row that has or had
# an end therefore records an explicit pause in the private ``paused_at_retirement``: every later edit, a change of
# trigger kind included, keeps the row off until someone explicitly enables it, and an enabled row never carries it.
# Rows that never had an end carry no mark and keep their older rules.

def _had_end(record: Dict[str, Any]) -> bool:
    return record.get("until", "") != "" or bool(record.get("paused_at_retirement"))


def paused(record: Dict[str, Any]) -> bool:
    """Whether a human or an agent switched the row off, as opposed to its end, its last run or a withdrawal."""
    return bool(record.get("paused_at_retirement")) or not (
        record.get("enabled", True) or record.get("delete_requested_at") or _is_consumed_once(record))


def pause_schedule(record: Dict[str, Any]) -> None:
    """An explicit Disable, whether or not the row has already retired; its retirement receipt stays."""
    record["enabled"] = False
    if _had_end(record):
        record["paused_at_retirement"] = True


def restore_schedule(record: Dict[str, Any], *, now: Optional[datetime.datetime] = None) -> None:
    """An explicit Restore: it lifts a pause and a withdrawal. A row past its end only comes back as history, with the
    pause it had, or recorded as retired so that a later end still reopens it."""
    now = now if now is not None else datetime.datetime.now(datetime.timezone.utc)
    if not finished(record, now):
        record["enabled"] = True
        record.pop("paused_at_retirement", None)
    elif not paused(record) and not _is_consumed_once(record):
        record.update(_retired(record, now))
    for key in ("delete_requested_at", "delete_requested_by", "delete_reason"):
        record.pop(key, None)


def settle_switch(current: Optional[Dict[str, Any]], incoming: Dict[str, Any], edit: Dict[str, Any]) -> None:
    """Whether an edited row is on, judged on the CURRENT row under the write lock, once the edit's trigger, end and
    ``completed_at`` are settled. The edit's own ``enabled`` decides; without one a pause stays, a finished row the edit
    reopened starts again, and any other row stays as it was."""
    current, kept = current or {}, current is not None and paused(current)
    if "enabled" not in edit:
        reopened = _is_consumed_once(current) and not incoming.get("completed_at")
        incoming["enabled"] = not kept and (reopened or incoming.get("enabled", True))
    if incoming.get("delete_requested_at") or _is_consumed_once(incoming):
        incoming["enabled"] = False
    off = edit.get("enabled") is False or (kept and not incoming.get("enabled", True))
    if off and (_had_end(current) or _had_end(incoming)):
        incoming["paused_at_retirement"] = True
    else:
        incoming.pop("paused_at_retirement", None)


def advanced(record: Dict[str, Any], base: datetime.datetime, now: datetime.datetime) -> Dict[str, Any]:
    """The edits past an occurrence: the next point after ``base``, or retirement when its end leaves none. A row
    switched off meanwhile only takes the point: stamped complete, its pause would read as the end's own work, and a
    later end would undo it. An unreadable expression or end raises, and the row does not move."""
    trigger = record.get("trigger") if isinstance(record.get("trigger"), dict) else {}
    point = next_cron_time(str(trigger.get("expr") or record.get("cron") or ""), base)
    recurrence_end(record)  # raises when unreadable; ``recurrence_over`` alone would retire the row on it
    if record.get("enabled", True) and recurrence_over(record, now, point):
        return _retired(record, now)
    return {"next_run_at": point.isoformat()}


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
        try:
            recurrence_end(record)  # an unreadable end is an error here, neither no end nor a passed one
            if next_run is None:
                next_run = next_cron_time(expr, now - datetime.timedelta(minutes=1))
                edits["next_run_at"] = next_run.isoformat()
        except Exception as exc:
            next_run = None
            error = f"{type(exc).__name__}: {exc}"
        if next_run is not None and recurrence_over(record, now_utc, next_run):
            edits = _retired(record, now)
        elif next_run is not None and next_run.timestamp() <= now_utc.timestamp():
            due_at = next_run.isoformat()
    if error:
        edits.update(_last_error_edit(record, error))
    if edits or due_at or not str(record.get("id") or "").strip():
        return due_at, now, edits
    return None


def retention_time(record: Dict[str, Any]) -> Any:
    """When a row became, or will become, history and its retention starts: its withdrawal, its completion, or the end
    of a recurring row switched off before it; "" for a standing one, an unreadable end included."""
    if since := record.get("delete_requested_at") or (record.get("completed_at") if _is_consumed_once(record) else ""):
        return since
    try:
        end = None if record.get("enabled", True) else recurrence_end(record)
    except ValueError:
        end = None
    return end.isoformat() if end is not None else ""


def prune_consumed_once_records(tasks: list, cutoff_epoch: float, *, work_settled=None) -> tuple[list, int]:
    """``(kept, pruned_count)`` — drop CONSUMED records (``_is_consumed_once``: a one-shot, a watch or
    a recurring schedule retired at its end) whose completion is older than
    the unified GC retention cutoff (epoch seconds; ``retention.age_cutoff``), and a paused recurring
    schedule whose end is (``retention_time``). The
    caller's ``work_settled`` predicate keeps a consumed continuation as its
    task's binding/Restore row until that task settles (consumption alone is not
    settlement); an independent one is a durable receipt that ages out. ONLY these are pruned: a
    disabled CRON row without an end is a standing schedule the owner may re-enable, and is kept
    even if it carries a stray ``completed_at``. ENABLED records are never pruned,
    nor one whose occurrence has not settled (#1315); an unparseable ``completed_at`` or end
    is kept, conservatively."""
    kept, pruned = [], 0
    for record in tasks:
        since = None
        if (isinstance(record, dict) and not record.get("enabled", True)
                and not record.get("delete_requested_at") and not isinstance(record.get("occurrence"), dict)):
            since = parse_schedule_time(retention_time(record), datetime.timezone.utc)
        if (since is not None and since.timestamp() < float(cutoff_epoch)
                and (work_settled is None or work_settled(record))):
            pruned += 1
            continue
        kept.append(record)
    return kept, pruned


def schedule_next_run(record: Dict[str, Any], *, base: Optional[datetime.datetime] = None) -> str:
    """The next FUTURE cron point as text, or "": another trigger, a retired row, none left before its end."""
    trigger = record.get("trigger") if isinstance(record.get("trigger"), dict) else {}
    if str(trigger.get("type") or "cron") != "cron" or _is_consumed_once(record):
        return ""
    expr = str(trigger.get("expr") or record.get("cron") or "").strip()
    if not expr:
        return ""
    tz = timezone_for_schedule(record)
    base_dt = base.astimezone(tz) if base is not None else datetime.datetime.now(tz)
    point = next_cron_time(expr, base_dt)
    return "" if recurrence_over(record, base_dt, point) else point.isoformat()


def over_words(record: Dict[str, Any]) -> str:
    """Why a finished recurring or watch row starts nothing more and what lets it run again; "" for a one-shot."""
    from supervisor.schedule_watch import over as watch_over

    resume = ", then enable it to run again" if paused(record) else ", to run it again"
    return watch_over(record) or (
        f"this recurring schedule has finished at its end ({str(record['until'])[:80]}), and no other edit reopens it; "
        f"set a later end (until), or none{resume}" if record.get("until") else "")


def settle_trigger(current: Optional[Dict[str, Any]], incoming: Dict[str, Any], edit: Dict[str, Any],
                   private: Any = None, basis: Optional[str] = None) -> None:
    """What a trigger kind owns beside its times, judged on the CURRENT row under the write lock: a watch its bound
    read (``schedule_watch.settle``), a recurring schedule its end. ``edit`` holds only what the caller said.

    An edit that omits ``until`` keeps it and a blank one clears it; a change of trigger kind drops it with the
    recurrence it bounded, and refuses one said beside the new kind. A changed end reopens a row the old one retired;
    whether it is then on is ``settle_switch``'s. ``edited_next_run`` refuses an end that leaves no run, for a new row
    here, before anything is announced."""
    from supervisor.queue_schedules import ScheduleRefused
    from supervisor.schedule_watch import settle as settle_watch

    settle_watch(current, incoming, private, basis)
    kept, said = (current or {}).get("until", ""), edit.get("until")
    until = incoming.pop("until", "")
    trigger = incoming.get("trigger") if isinstance(incoming.get("trigger"), dict) else {}
    if str(trigger.get("type") or "cron") != "cron":
        if str(said or "").strip():
            raise ScheduleRefused("invalid_template", "until ends a recurring cron schedule; a one-time run has only its "
                                                      "run_at, and a watch ends at its max_runs")
        return
    try:
        until = _normalize_end(until)
    except ValueError as exc:
        raise ScheduleRefused("invalid_template", str(exc)) from None
    if until:
        incoming["until"] = until
    if until != kept:
        incoming.pop("completed_at", None)
    if until and current is None:
        incoming["next_run_at"] = edited_next_run({}, incoming)


def edit_time() -> datetime.datetime:
    """Sample the UTC wall clock once for the timing decisions of a schedule edit."""
    return datetime.datetime.now(datetime.timezone.utc)


def end_stands(current: Dict[str, Any], incoming: Dict[str, Any], *, now: datetime.datetime) -> bool:
    """The row is finished at an end this edit leaves as it is, so it stays history whatever else the edit changes: the
    same whether a pass has retired the row yet, and whether it was paused."""
    return bool(incoming.get("until")) and current.get("until", "") == incoming["until"] and finished(current, now)


def edited_next_run(current: Dict[str, Any], incoming: Dict[str, Any], *, now: datetime.datetime | None = None) -> str:
    """The next point of an edited row: the stored one, overdue or not, unless its timing changed or a changed end
    reopens it. Those start at the next FUTURE point, so what the old end excluded never runs late.

    Only a changed end reopens a finished row (``end_stands``): any other edit leaves it no point, or the stored one
    until the pass that retires it; the writers refuse one that would switch it on. A schedule with an end keeps a run
    before it, or the edit is refused; only a pause nobody re-timed keeps whatever point it stored."""
    from supervisor.queue_schedules import ScheduleRefused

    now, end = now if now is not None else edit_time(), incoming.get("until") or ""
    renewed = current.get("until", "") != end
    if end_stands(current, incoming, now=now):
        return str(incoming.get("next_run_at") or "") if incoming.get("enabled", True) else ""
    retimed = (any(current.get(key) != incoming.get(key) for key in ("trigger", "watch"))
               or str(current.get("timezone") or "") != str(incoming.get("timezone") or ""))
    point = (schedule_next_run(incoming, base=now) if retimed or (renewed and finished(current, now))
             else str(incoming.get("next_run_at") or ""))
    if not end or not (retimed or renewed or incoming.get("enabled", True)):
        return point
    point = point or schedule_next_run(incoming, base=now)
    if point and not recurrence_over(incoming, now, parse_schedule_time(point, timezone_for_schedule(incoming))):
        return point
    trigger = incoming["trigger"]
    following = next_cron_time(str(trigger.get("expr") or incoming.get("cron") or ""),
                               now.astimezone(timezone_for_schedule(incoming))).isoformat()
    raise ScheduleRefused("until_leaves_no_run", f"until={incoming['until']} " + (
        "has already come" if recurrence_over(incoming, now) else f"excludes the next run at {following}")
        + ", so no run is left to start. Give a later until; to stop a schedule, disable or delete it")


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
#   ``retry_after``, a recurring row's end, a withdrawn or consumed row's retention cutoff;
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

    utc, due_times, hours = datetime.timezone.utc, [], {False: [], True: []}
    cutoff = now_utc.timestamp()

    def remember(at, after=0):
        if at is not None:
            due_times.append(at.timestamp() + after)

    observe = observe_legacy or bool(data.get("followup_restart") or data.get("discarded_preparations"))
    for row in data.get("tasks") or []:
        if not isinstance(row, dict):
            continue
        hold = row.get("hold") if isinstance(row.get("hold"), dict) else {}
        withdrawn = retention_time(row)
        remember(parse_schedule_time(hold.get("retry_after"), utc))
        if withdrawn:
            at = parse_schedule_time(withdrawn, utc)
            due_times.append(at.timestamp() + retention_sec if at is not None else cutoff)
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
            remember(parse_schedule_time(row.get("until"), utc))  # what still waits at its end retires then
        elif kind == "once" and not row.get("completed_at"):
            named = parse_schedule_time(trigger.get("run_at"), tz)  # unreadable: its error is recorded
        elif kind == "watch" and (observed := watch_due(row, now_utc)):
            remember(parse_schedule_time(observed, utc))  # due now: the observation cadence retries it
        remember(named)
        if named is not None and keeps_awake(row) and not (hold or row.get("followup_hold") or row.get("followup_wait")):
            hours[schedule_requires_own_time(row)].append(named.timestamp())
    _WAKES[str(root)] = {"identity": identity, "at": cutoff,
                         "observe": observe or any(at <= cutoff for at in due_times),
                         "due_at": min((at for at in due_times if at > cutoff), default=None),
                         "hours": {own: min((at for at in named if at > cutoff), default=None) for own, named in hours.items()}}
    note_watch(root, data, identity, now_utc)  # the watch reader's wake from the same table
