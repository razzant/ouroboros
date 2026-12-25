"""Notes: the mind's own words, shown to the owner at the time it chose.

``schedule_followup(notify=true)`` stores a ``kind: "notify"`` row in the ONE
schedule table (``queue_schedules.py``) holding the text the mind wrote and when
it wrote it. When the row is due, the scheduler tick consumes that occurrence in
the table — a one-shot is spent, a cron row moves to its next future point, so
any downtime gap collapses into one note, or the row retires without consuming a
new note at its end (``until``) — and, after the table lock is released,
this module puts the exact text in the owner's chat as one System row
(``system_type="reminder"``) signed with when it was written and when it was due.
No model call and no task: the next turn reads the row like any System row.

Consumed before shown: a failed table write shows nothing and the row stays due;
a show whose outcome is unknown is recorded on the row and never retried, so a
note can be lost once but is never shown twice.
"""

from __future__ import annotations

import datetime
import logging
import pathlib
from dataclasses import dataclass
from typing import Any, Dict, List

log = logging.getLogger(__name__)

NOTE_KIND = "notify"
_UNCONFIRMED = "delivery not confirmed"
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@dataclass(frozen=True)
class _Draft:
    row: Dict[str, Any]
    proposed: Dict[str, Any]
    due_at: str
    since: datetime.datetime
    before: datetime.datetime | None = None
    own: bool = False
    note: Dict[str, Any] | None = None


def is_note(record: Dict[str, Any]) -> bool:
    return str(record.get("kind") or "") == NOTE_KIND


def owner_chat_id(drive_root: Any) -> int:
    """The owner's primary chat (bound by the first owner message), else Main."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from supervisor.state import control_in_copy

    known, value = control_in_copy(pathlib.Path(drive_root) / "state" / "state.json", "owner_chat_id")
    try:
        chat_id = int(value) if known and value not in (None, "") else 0
    except (TypeError, ValueError):
        chat_id = 0
    return chat_id if chat_id > 0 else WEB_UI_CHAT_ID


def consume(row: Dict[str, Any], due_at: str, now: datetime.datetime, *, waiting: bool = False) -> _Draft | None:
    """Prepare one due row without exposing any of its edits to intervening table writes."""
    from ouroboros.consciousness_authority import schedule_requires_own_time
    from supervisor.schedule_time import _retired, advanced, parse_schedule_time, record_last_error, recurrence_end

    utc = datetime.timezone.utc
    since = now.astimezone(utc)
    due = parse_schedule_time(due_at, now.tzinfo)
    if due is None or due.astimezone(utc) > since:
        return None
    record = dict(row)
    notification = row.get("notification") if isinstance(row.get("notification"), dict) else {}
    text = str(notification.get("text") or "").strip()
    trigger = record.get("trigger") if isinstance(record.get("trigger"), dict) else {}
    once = str(trigger.get("type") or "cron").strip().lower() == "once"
    try:
        end = None if once else recurrence_end(row)
        if end is not None and since >= end:
            record.update(_retired(row, now))
            return _Draft(row, record, due_at, since)
        if waiting:
            return None
        if not text:
            raise ValueError("note has no text")
        if once:
            record.update(enabled=False, completed_at=now.isoformat(), next_run_at="")
        else:  # a row that cannot advance must not show again every pass
            record.update(advanced(record, now, now))
        following = parse_schedule_time(record.get("next_run_at"), utc)
        if record.get("next_run_at") and (following is None or following <= since):
            raise ValueError("next reminder is not in the future")
    except Exception as exc:
        record = dict(row)  # do not leak a partially computed successor
        error = f"{type(exc).__name__}: {exc}" if text else "note has no text"
        return _Draft(row, record, due_at, since) if record_last_error(record, error) else None
    # Consuming and confirming delivery are separate writes. A crash or a busy
    # editor must not turn an unknown outcome into a successful display.
    record.update(last_run_at=now.isoformat(), last_error=_UNCONFIRMED)
    # The signature names who wrote the words: the mind's own follow-up is Ouroboros;
    # a row from any other source keeps that source rather than borrowing the voice.
    source = str(record.get("source") or "")
    note = {"id": str(record.get("id") or ""), "text": text, "set_at": str(notification.get("set_at") or ""),
            "author": "Ouroboros" if source == "task_followup" else (source or "unknown source"),
            "scheduled_for": str(due_at or ""), "timezone": str(record.get("timezone") or ""),
            "consumed_at": record["last_run_at"]}
    before = min((point for point in (end, following) if point is not None), default=None)
    return _Draft(row, record, due_at, since, before, schedule_requires_own_time(row), note)


def write(path: pathlib.Path, data: Dict[str, Any], drafts: List[_Draft], clock, root: Any) -> None:
    """Keep proposal, acceptance and delivery separate; every rename attempt checks the prepared interval."""
    from ouroboros.utils import _atomic_overwrite, machine_json
    from supervisor.consciousness_carriers import own_time_enabled
    from supervisor.schedule_time import encode_schedule_table, timezone_for_schedule

    class Restage(Exception):
        pass

    def publish(replace, temp, dest):
        on = not requires_own or own_time_enabled(root)
        now = clock()
        if not on or (since is not None and now < since) or (before is not None and now >= before):
            raise Restage(now, on)
        replace(temp, dest)

    while True:
        proposed = {id(draft.row): draft.proposed for draft in drafts}
        table = {**data, "tasks": [proposed.get(id(row), row) for row in data["tasks"]]}
        since = max((draft.since for draft in drafts), default=None)
        before = min((draft.before for draft in drafts if draft.before is not None), default=None)
        requires_own = any(draft.own for draft in drafts)
        try:
            _atomic_overwrite(path, lambda tmp: tmp.write_bytes((machine_json(encode_schedule_table(table)) + "\n").encode("utf-8")),
                              publication=publish)
        except Restage as rejected:
            now, on = rejected.args
            refreshed = []
            for draft in drafts:
                waiting = draft.own and not on
                if waiting or now < draft.since or (draft.before is not None and now >= draft.before):
                    draft = consume(draft.row, draft.due_at, now.astimezone(timezone_for_schedule(draft.row)),
                                    waiting=waiting)
                if draft is not None:
                    refreshed.append(draft)
            drafts[:] = refreshed  # retain independent drafts and their original delivery order
            continue
        for draft in drafts:
            draft.row.update(draft.proposed)
        return


def _clock(moment: datetime.datetime) -> str:
    return f"{_MONTHS[moment.month - 1]} {moment.day} {moment:%H:%M}"


def _zone(moment: datetime.datetime) -> str:
    offset = moment.utcoffset()
    minutes = int(offset.total_seconds() // 60) if offset is not None else 0
    return "UTC" if not minutes else f"UTC{'+' if minutes > 0 else '-'}{abs(minutes) // 60}" + (
        f":{abs(minutes) % 60:02d}" if minutes % 60 else "")


def note_text(note: Dict[str, Any], delivered_at: str) -> str:
    """The row: a host-composed signature line, then the mind's words verbatim.

    Times are the schedule's zone (the server's when none is stored), named once
    as a UTC offset, or each with its own offset when a DST change lies between
    them. ``delivered`` appears whenever its minute is not the due minute (real
    instants, never wall-clock text), so a note held back by downtime shows both.
    """
    from supervisor.schedule_time import parse_schedule_time, timezone_for_schedule

    tz = timezone_for_schedule({"timezone": note.get("timezone")})
    written, due, delivered = (parse_schedule_time(raw, tz) for raw in (
        note.get("set_at", ""), note.get("scheduled_for", ""), delivered_at))
    if delivered and due and int(delivered.timestamp() // 60) == int(due.timestamp() // 60):
        delivered = None
    shown = [(label, moment) for label, moment in (("written", written), ("for", due), ("delivered", delivered))
             if moment]
    zones = {_zone(moment) for _label, moment in shown} or {_zone(datetime.datetime.now(tz))}
    each = len(zones) > 1
    parts = ["Reminder", str(note.get("author") or "Ouroboros"), *(
        f"{label} {_clock(moment)}" + (f" ({_zone(moment)})" if each else "") for label, moment in shown)]
    return f"{' · '.join(parts)}{'' if each else f' ({zones.pop()})'}\n{note['text']}"


def deliver(notes: List[Dict[str, Any]], drive_root: Any) -> None:
    """After the table lock: show each consumed note once; an unknown outcome is recorded, never retried."""
    if not notes:
        return
    from ouroboros.utils import utc_now_iso
    from supervisor.message_bus import send_with_budget

    chat_id, confirmed = owner_chat_id(drive_root), {}
    for note in notes:
        delivered_at = utc_now_iso()
        try:
            send_with_budget(
                chat_id, note_text(note, delivered_at), role="system", system_type="reminder",
                require_write=True, ensure_record_boundary=True,
                progress_meta={"source": note["author"], "set_at": note["set_at"],
                               "scheduled_for": note["scheduled_for"], "delivered_at": delivered_at},
            )
        except Exception:
            log.warning("Note %s was consumed but its delivery is not confirmed; not retried", note["id"], exc_info=True)
        else:
            confirmed[note["id"]] = note["consumed_at"]
    if confirmed:
        _record_confirmed(confirmed, drive_root)


def _record_confirmed(occurrences: dict[str, str], drive_root: Any) -> None:
    from supervisor.queue_schedules import (
        _SCHEDULE_LOCK_TIMEOUT_SEC, _write_scheduled_tasks, load_schedule_store, schedule_table_transaction,
    )

    try:
        # No queue lock here. A normal bounded wait is safe even for an
        # automatic caller; retrying speech is never part of this operation.
        with schedule_table_transaction(drive_root, timeout_sec=_SCHEDULE_LOCK_TIMEOUT_SEC):
            data = load_schedule_store(drive_root)
            changed = False
            for row in data.get("tasks") or []:
                consumed_at = occurrences.get(str(row.get("id") or ""))
                if (consumed_at and is_note(row) and row.get("last_run_at") == consumed_at
                        and row.get("last_error") == _UNCONFIRMED):
                    row["last_error"] = ""
                    changed = True
            if changed:
                _write_scheduled_tasks(data, drive_root)
    except Exception:
        log.warning("Note delivery confirmation could not be recorded for %s", sorted(occurrences), exc_info=True)
