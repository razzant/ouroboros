"""Pure schedule facts shared by Activity, model tools and the context digest."""

from __future__ import annotations

import datetime
import re
from typing import Any

from ouroboros.schedule_contract import (CORPUS_TEXT, NO_END, SHARED_SOURCE, SOURCE_RECIPIENT, assignment_destination,
                                         assignment_history_addresses, assignment_source_in_scope,
                                         without_schedule_facts, words_came_with_text)
from ouroboros.utils import strip_markdown
from supervisor.schedule_time import _is_consumed_once as _is_consumed_once  # compatible import
from supervisor.schedule_time import (finished, keeps_awake, parse_schedule_time, recurrence_end,
                                      timezone_for_schedule)
from supervisor.schedule_watch import public as without_watch_read, status as watch_status

_LEGACY_NAME = re.compile(r"^(Follow-up|Reminder) of task \S+$")
_UNREADABLE_END = "unreadable"  # a stored ``until`` the scheduler cannot read: neither an instant nor no end


def authored_name(record: dict[str, Any]) -> str:
    """The schedule's own name; "" for the host's placeholder (``Follow-up of task <id>``), which
    names no work: surfaces read the request's first line instead."""
    name = str(record.get("name") or "")
    return "" if _LEGACY_NAME.fullmatch(name) else name


def withdrawal_restorable(record: dict[str, Any], now: datetime.datetime | None = None) -> bool:
    """Cancel withdrawal, returning an ended bounded recurrence to history. Exact holds have their own action."""
    return bool(record.get("delete_requested_at") and not record.get("followup_hold")
                and (record.get("until") or not finished(record, now)))


def apply_own_time_observation(row: dict[str, Any], observation: str | None) -> None:
    """Project a wait separately from a worker's partial observation of the saved switch."""
    row.pop("own_time_wait", None)
    row.pop("own_time_observation", None)
    if observation == "saved_on":
        row["own_time_observation"] = observation
    elif observation in {"off", "panic", "unknown"}:
        row["own_time_wait"] = observation


def schedule_lifecycle_status(record: dict[str, Any], now: datetime.datetime | None = None) -> str:
    """The one lifecycle word every surface says about a row.

    ``consumed`` is retained history, never an active schedule, nor a pause that Restore could lift.
    ``delete_pending`` outranks them: a withdrawal stays visible through retention
    and until any work that needs its row has settled. A held or unreadable gate can be a wait;
    a worker's ``saved_on`` explains a read limit, not a hold or a dispatch guarantee.
    """
    if record.get("delete_requested_at"):
        return "delete_pending"
    if finished(record, now):
        return "consumed"
    if record.get("followup_hold"):
        return "held"
    if record.get("followup_wait"):
        return "waiting"
    if not record.get("enabled", True):
        return "disabled"
    earlier = (record.get("occurrence") or {}).get("task_id") and (record.get("hold") or {}).get("reason") == "own_time_off"
    return "waiting" if record.get("own_time_wait") or earlier else "active"


_WEEKDAYS = ("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")


def _listed(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _step(field: str, period: int) -> int:
    """N of a ``*/N`` field (N > 1) that divides ``period``, else 0: cron restarts the step every period, so any
    other N fires at uneven gaps."""
    n = int(field[2:]) if field.startswith("*/") and field[2:].isdigit() else 0
    return n if n > 1 and period % n == 0 else 0


def cadence_words(expr: str) -> str:
    """A cron expression in owner words for the shapes schedules take (daily or weekly at given times, every N
    minutes or hours), in the schedule's own zone; "" for any other shape, which a surface shows as written.
    Form only: five fields of digits, lists and steps; nothing about what the schedule does."""
    fields = str(expr or "").split()
    if len(fields) != 5 or fields[2:4] != ["*", "*"]:
        return ""
    minute, hour, weekday = fields[0], fields[1], fields[4]
    if _step(minute, 60) and hour == "*" and weekday == "*":
        return f"Every {_step(minute, 60)} minutes"
    if not minute.isdigit() or int(minute) > 59:
        return ""
    at_minute = f" at :{int(minute):02d}" if int(minute) else ""
    if hour in {"*", "*/1"} and weekday == "*":
        return f"Every hour{at_minute}"
    if _step(hour, 24) and weekday == "*":
        return f"Every {_step(hour, 24)} hours{at_minute}"
    hours = hour.split(",")
    if not all(part.isdigit() and int(part) < 24 for part in hours):
        return ""
    at = _listed([f"{int(part):02d}:{int(minute):02d}" for part in hours])
    if weekday == "*":
        return f"Daily at {at}"
    days = weekday.split(",")
    if all(part.isdigit() and int(part) <= 7 for part in days):
        return f"Every {_listed([_WEEKDAYS[int(part) % 7] for part in days])} at {at}"
    return ""


def decorate(row: dict[str, Any], now: datetime.datetime) -> dict[str, Any]:
    """Add display facts without changing the definition or reading task stores; a watch's private read stays out."""
    out = without_watch_read(row, now)
    note = row.get("kind") in {"notify", "note"}
    template = row.get("notification" if note else "task")
    template = template if isinstance(template, dict) else {}
    name = str(row.get("name") or "")
    objective = str(template.get("text") or template.get("description") or row.get("description") or "")
    # The first line that says something, in plain words (a name shows no markdown), and the whole of it: a surface
    # clamps it, and a slice would cut a word and repeat itself under the title.
    first_line = next((line.strip() for line in strip_markdown(objective).splitlines() if line.strip()), "")
    from ouroboros.consciousness_authority import schedule_author
    from ouroboros.stay_awake import supported

    out.update(display_name=name if authored_name(row) else first_line or name,
               kind="note" if note else "task", timezone=str(row.get("timezone") or ""),
               author=schedule_author(row),
               destination={"chat_id": template.get("chat_id"), "project_id": template.get("project_id")})
    trigger = row.get("trigger") if isinstance(row.get("trigger"), dict) else {}
    out.pop("cadence", None)
    out.pop("time_passed_on", None)
    if str(trigger.get("type") or "cron") == "cron" and (cadence := cadence_words(trigger.get("expr"))):
        out["cadence"] = cadence
    out.pop("until_unreadable", None)
    if told_end(row).get("until") == _UNREADABLE_END:
        out["until_unreadable"] = True
    out.pop("keeps_awake", None)
    if keeps_awake(row) and supported() and not row.get("hold"):  # a held run's hour is not waited for (``note_pass``)
        out["keeps_awake"] = True
    # A switched-off one-shot whose moment has passed: it fires again only if someone turns it back on.
    if str(trigger.get("type") or "") == "once" and not row.get("enabled", True) and not row.get("completed_at"):
        at = parse_schedule_time(trigger.get("run_at"), timezone_for_schedule(row))
        if at and at <= now:
            out["time_passed_on"] = at.isoformat()
    last_id = str(row.get("last_task_id") or "")
    cached = visible_last_outcome(row)
    observed = bool(last_id and cached.get("task_id") == last_id)
    if "last_outcome" in out:
        out["last_outcome"] = cached
    out.pop("outcome", None)
    if last_id:
        out["outcome"] = dict(cached) if observed else {"state": "pending_observation", "task_id": last_id}
    hold = row.get("hold") or {}
    out["waiting_detail"] = {"reason": str(hold.get("reason") or ""),
                             "detail": str(hold.get("detail") or ""),
                             "followup_wait": str(row.get("followup_wait") or "")}
    out.pop("withdrawal", None)
    if row.get("delete_requested_at"):
        work_in_flight = True if isinstance(row.get("occurrence"), dict) or row.get("previous_run_open") else (
            False if observed else None)
        out["withdrawal"] = {"at": row["delete_requested_at"], "by": row.get("delete_requested_by", ""),
                             "reason": row.get("delete_reason", ""), "work_in_flight": work_in_flight,
                             "restorable": withdrawal_restorable(row, now)}
        if row.get("until", "") != "" and finished(row, now):  # Restore then only returns it to history
            out["withdrawal"]["ended"] = True
    return out


def schedule_display_definition(record, *, agent_audience=None):
    """The owner's global view, or an agent's definition for its (recipient, installation) only; a watch without
    its private read, with ``watch_status``."""
    out = without_watch_read(record)
    out.pop("prior_owner_corpus", None)
    out.pop(CORPUS_TEXT, None)
    out.pop("paused_at_retirement", None)
    task = out.get("task")
    metadata = task.get("metadata") if isinstance(task, dict) else None
    corpus = metadata.get("owner_corpus") if isinstance(metadata, dict) else None
    if isinstance(corpus, list):
        if not words_came_with_text(record):  # the next occurrence reads this legacy corpus as history
            out["task"] = {**task, "metadata": {key: value for key, value in metadata.items() if key != "owner_corpus"}}
            return out
        note = record.get("kind") in {"note", "notify"}
        if agent_audience is not None and (note or any(
                isinstance(row, dict) and row.keys() & {SHARED_SOURCE, SOURCE_RECIPIENT} for row in corpus)):
            recipient, install = agent_audience
            destination = recipient if recipient == assignment_destination(record) else None
            addresses = assignment_history_addresses(record, corpus, destination, install)
            if note:
                from ouroboros.schedule_contract import assignment_history_refs

                corpus = [row for row in corpus if isinstance(row, dict)
                          and assignment_history_refs(row, {"destination": destination}, destination, install)]
            corpus = [row for row in corpus if not isinstance(row, dict)
                      or assignment_source_in_scope(row, addresses, destination, install)]
        out["task"] = {**task, "metadata": {**metadata, "owner_corpus": [
            {key: value for key, value in without_schedule_facts(row).items() if key != "relay_source_root"}
            if isinstance(row, dict) else row for row in corpus]}}
    return out


def visible_last_outcome(row):
    """An unclassified historical preview waits for its source read; state is still observed."""
    cached = dict(row.get("last_outcome") or {})
    if not isinstance(cached.get("report_only"), bool):
        cached.pop("chat_id", None)
        if "line" in cached:
            cached["line"] = ""
    return cached


def needs_outcome_scan(row: dict[str, Any]) -> bool:
    task_id = str(row.get("last_task_id") or "")
    if not task_id:
        return False
    previous = row.get("last_outcome")
    if not isinstance(previous, dict) or previous.get("task_id") != task_id:
        return True
    if isinstance(previous.get("report_only"), bool):
        return False
    return (bool(str(previous.get("line") or "").strip()) or previous.get("chat_id") is not None
            or (bool(row.get("enabled", True)) and not row.get("delete_requested_at"))
            or isinstance(row.get("occurrence"), dict))


def project_last_outcome(row, result):
    """Project a settled run's readable outcome, preserving already recorded words."""
    from ouroboros.delivery_facts import told_nobody
    from ouroboros.task_finalization import schedule_report_run, terminal_host_notice_text
    from ouroboros.terminal_time import terminal_time_fact

    task_id = str(row["last_task_id"])
    previous = row.get("last_outcome") if isinstance(row.get("last_outcome"), dict) else {}
    report_only, notice = schedule_report_run(result), terminal_host_notice_text(result)
    words = "" if report_only else str(result.get("wake_summary") or "").strip()
    # The host cause comes first, then the whole gist or last answer line. No quiet internal note.
    text = str(notice or ("" if words or result.get("wake_silent") is True
                          or report_only else result.get("result")) or "").strip()
    outcome = previous if previous.get("task_id") == task_id and not report_only else {
        "task_id": task_id, "state": result["status"],
        "quiet": not (result.get("owner_message_sent") or notice) if report_only else told_nobody(result),
        "notice": bool(notice), "ended_at": terminal_time_fact(result)["occurred_at"],
        "line": text.splitlines()[0 if notice else -1][:160] if text else words,
    }
    return {**outcome, "report_only": report_only, "chat_id": result.get("chat_id")}


def lifecycle_receipt_row(record: dict, *, agent: bool) -> dict:
    """Capture bounded model receipt facts under the write lock, apart from the audit projection."""
    from supervisor.queue_schedules import _audit_row

    row = _audit_row(record)
    if (watched := watch_status(record)) is not None:
        row["watch_status"] = watched  # as it stood under this write; the read itself stays private
    if not agent:
        return row
    note = record.get("kind") in ("note", "notify")
    row["kind"] = "note" if note else "task"
    raw = record.get("notification" if note else "task")
    template = raw if isinstance(raw, dict) else {}
    chat, project = template.get("chat_id"), template.get("project_id")
    chat_ok = (chat is None or type(chat) is int and -(2**63) <= chat < 2**63
               or isinstance(chat, str) and len(chat) <= 24 and re.fullmatch(r"-?[0-9]+", chat))
    if chat_ok and (project is None or isinstance(project, str) and len(project) <= 160):
        row["destination"] = {"chat_id": chat, "project_id": project}
    cached = record.get("last_outcome")
    cached = cached if isinstance(cached, dict) else {}
    last_id, state = str(record.get("last_task_id") or ""), cached.get("state")
    if last_id and cached.get("task_id") == last_id and isinstance(state, str) and 0 < len(state) <= 64:
        row["last_outcome"] = {"task_id": last_id, "state": state,
                               **{key: cached[key] for key in ("quiet", "notice") if type(cached.get(key)) is bool}}
        if (ended := cached.get("ended_at")) is None or isinstance(ended, str) and len(ended) <= 64:
            row["last_outcome"]["ended_at"] = ended
    if record.get("previous_run_open") is True:
        row["previous_run_open"] = True
    if isinstance(record.get("occurrence"), dict):
        row["occurrence"] = {}  # prove withdrawal still has work; do not carry the claim body
    return row


def _moment(value: Any, row: dict[str, Any]) -> str:
    """A stored instant with its offset, in the schedule's own zone; the stored text when it does not parse."""
    at = parse_schedule_time(value, timezone_for_schedule(row))
    return at.isoformat(timespec="seconds") if at is not None else str(value)[:64]


def told_end(row: dict[str, Any]) -> dict[str, str]:
    """A recurring row's end as a model is told it: its instant in the schedule's own zone, ``NO_END``, or
    ``unreadable`` as the scheduler reads it; nothing for a trigger that has no end of its own."""
    trigger = row.get("trigger") if isinstance(row.get("trigger"), dict) else {}
    if str(trigger.get("type") or "cron") != "cron":
        return {}
    try:
        end = recurrence_end(row)
    except ValueError:
        return {"until": _UNREADABLE_END}
    if end is None:
        return {"until": NO_END}
    at = parse_schedule_time(end.isoformat(), timezone_for_schedule(row))
    return {"until": (at or end).isoformat()}


def _entry(row: dict[str, Any], now: datetime.datetime) -> dict[str, Any]:
    view = decorate(row, now)
    trigger = row.get("trigger") or {}
    entry = {"id": row.get("id"), "name": view["display_name"][:96], "status": schedule_lifecycle_status(row, now),
             "timezone": view["timezone"] or "local", "next_run_at": row.get("next_run_at") or ""}
    once = trigger.get("type") == "once"
    if trigger.get("type") == "watch":  # what is read and how it stands; the read's arguments stay private
        facts = {**trigger, **view["watch_status"]}
        entry["watch"] = {key: facts[key] for key in ("tool", "mode", "label", "interval_minutes", "max_runs", "state",
                                                      "due_at", "runs", "reason") if key in facts}
    else:
        entry["run_at" if once else "cron"] = trigger.get("run_at" if once else "expr", "")
        if row.get("until", "") != "":
            entry.update(told_end(row))
    if row.get("last_run_at"):
        entry["last_run_at"] = _moment(row["last_run_at"], row)
    if view.get("outcome"):  # the last run's own outcome only: another run's cached one reads as pending observation
        entry["outcome"] = {key: view["outcome"][key] for key in ("state", "quiet") if key in view["outcome"]}
    elif not once and not row.get("last_run_at"):
        entry["outcome"] = {"state": "never_ran"}
    if isinstance(row.get("occurrence"), dict):  # admitted or claimed, not yet settled: the tool view's three facts
        entry["occurrence"] = {key: str(row["occurrence"].get(key) or "") for key in ("phase", "task_id", "due_at")}
    entry["author"] = view["author"]
    if row.get("requires_consciousness") is True:
        entry["requires_consciousness"] = True
    if row.get("own_time_observation") == "saved_on":
        entry["own_time_observation"] = "saved_on"
    waiting = view["waiting_detail"]
    reason = (waiting["reason"] or waiting["followup_wait"] or (row.get("followup_hold") or {}).get("reason")
              or (f"own_time_{row['own_time_wait']}" if row.get("own_time_wait") else ""))
    if reason:
        entry["waiting_reason"] = str(reason)[:160]
    hold = _held(row)  # since when and why its owed occurrence waits, whole (its writer bounds the detail); never its
    if hold.get("since"):  # retry time, which moves every pass
        entry["held_since"] = str(hold["since"])
    if hold.get("detail"):
        entry["held_detail"] = str(hold["detail"])
    if row.get("followup_hold"):
        entry["hold_persisted"] = row.get("hold_persisted", True)
    if row.get("previous_run_open"):
        entry["previous_run_open"] = row["previous_run_open"]
    if row.get("last_error"):
        entry["last_error"] = str(row["last_error"])[:160]
    if view.get("time_passed_on"):
        entry["time_passed_on"] = view["time_passed_on"]
    return entry


_OUTSTANDING = ("hold", "followup_hold", "followup_wait", "last_error", "previous_run_open")


def _held(row: dict[str, Any]) -> dict[str, Any]:
    """The row's occurrence ``hold`` (``schedule_occurrence.set_hold``): an owed occurrence that cannot start yet."""
    return row["hold"] if isinstance(row.get("hold"), dict) else {}


def _run_in_flight(row: dict[str, Any]) -> bool:
    """An occurrence not yet settled, or a last run whose outcome is not yet observed: the scheduler's settlement drops
    ``occurrence`` while that run may still go, and observes every row's last run, switched off or not."""
    last = str(row.get("last_task_id") or "")
    cached = row.get("last_outcome") if isinstance(row.get("last_outcome"), dict) else {}
    return isinstance(row.get("occurrence"), dict) or bool(last and cached.get("task_id") != last)


def digest(rows: list[dict[str, Any]], now: datetime.datetime) -> dict[str, Any]:
    """What starts by itself and what is owed, every such row by name; the rest is a count beside the reader.

    ``standing``: each cron or watch row that is on, with its last run. ``one_shots``: each one-time row that is on and
    has not fired, or is switched off with its moment still ahead, nearest first. ``attention``: each other row with an
    outstanding effect (``_OUTSTANDING``; a withdrawn one owes only a run still open), or switched off or withdrawn
    while a run of it goes on (``_run_in_flight``): owed work is never reduced to a count. Any other row switched off or
    withdrawn is counted, never in the way of a live one: it starts only if someone turns it on again. History is
    neither, and nothing to show is no digest."""
    groups: dict[str, list[dict[str, Any]]] = {"standing": [], "one_shots": [], "attention": []}
    switched_off = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        once, over = (row.get("trigger") or {}).get("type") == "once", finished(row, now)
        withdrawn = bool(row.get("delete_requested_at"))
        on = row.get("enabled", True) and not withdrawn and not over
        if on and not once:
            groups["standing"].append(row)
        elif any(row.get(key) for key in (("previous_run_open",) if withdrawn else _OUTSTANDING)) or (
                not on and (withdrawn or not over) and _run_in_flight(row)):
            groups["attention"].append(row)
        elif on or (once and not over and not withdrawn and (due := _due_once(row)) is not None and due > now):
            groups["one_shots"].append(row)
        elif not over:
            switched_off += 1
    groups["one_shots"].sort(key=lambda row: _due_once(row) or datetime.datetime.max.replace(tzinfo=datetime.timezone.utc))
    if not any(groups.values()) and not switched_off:
        return {}
    return {**{group: [_entry(row, now) for row in found] for group, found in groups.items()},
            "switched_off_count": switched_off, "pointer": "manage_schedules(action='list')"}


def _due_once(row: dict[str, Any]) -> datetime.datetime | None:
    """When a one-time row is due, in its own zone; None for an instant that cannot be read."""
    return parse_schedule_time(row["trigger"].get("run_at"), timezone_for_schedule(row))
