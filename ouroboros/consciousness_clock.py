"""The own clock's two facts beside the alarm: a time the mind named for its next wake, and my human's last
reported time zone.

The named time is one overwritten state record (``WAKE_TARGET_STATE_KEY``) that ``set_next_wakeup(at=…)``
writes through ``store_choice``: the instant as given (ISO 8601 with an explicit UTC offset or ``Z``; ``named_time``
refuses a naive, unreadable or past one and never reads it as UTC), when it was stored, and the appointment that
stood then. ``seconds``, the rhythm, leaves it standing; a later ``at`` replaces it; nothing withdraws it. The alarm
(``consciousness.BackgroundConsciousness._next_delay``) lets it shorten a delay only while it lies strictly ahead,
never below MIN nor above MAX, when my human gave one, after a wake's end: a time beyond MAX is reached through
intermediate wakes. The
settlement of a wake appointed after it was stored consumes it once that wake ends at or after it, success or
failure (``consumed_by``), decided inside the settlement's own state write on the record it holds, so a newer ``at``
written meanwhile stays and sets the next wake. The wake that stood appointed before that time when it was stored,
pending or running, never consumes it (``_stood_before``): each named time is consumed by one wake that started with
it stored, and a passed one never adds a wake. With consciousness on and no wake running, a choice that comes sooner
than the pending appointment brings that one nearer (owner 23.12; ``BackgroundConsciousness.bring_nearer``), and none
moves it later. Turning consciousness on (``consciousness.start``) appoints the earliest of the next attempt Off left
(its appointment, or the retry a skip or refused admission moved it to), for a sleep the rhythm counted from On, and a
named time still ahead, no sooner than MIN after the last wake, boot or skip.

My human's last reported zone (``OWNER_ZONE_STATE_KEY``) comes from their own message reporting a valid IANA zone,
dated by that message's time, never over a later report. The display duty coalesces same-zone refreshes and retries
refused synchronous stamps; it does not re-accept their messages.

``own_clock_lines`` renders both for a wake with its appointment and the owner's bounds: facts with their meanings,
no instruction and no cause beyond them (P5). They are the "Own clock" standing section
(``consciousness_standing``) of every wake while either stands: ``consciousness._launch`` carries the alarm's
state with the applicable dated report the server's duty still holds.
"""

from __future__ import annotations

import datetime as _dt
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ouroboros.deadline_utils import naive_instant, parse_deadline_ts, span_text, utc_offset_text

# {at, stored_at, standing_appointment, keep_awake?: false}; one overwritten record
WAKE_TARGET_STATE_KEY = "consciousness_wake_target"
OWNER_ZONE_STATE_KEY = "owner_last_reported_zone"  # {zone, at, message}; overwritten by my human's zoned messages
_EXAMPLE = "2026-11-21T09:00:00+03:00"


def utc_text(ts: float) -> str:
    return _dt.datetime.fromtimestamp(float(ts), tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def interval_text(seconds: int) -> str:
    """An interval as stored, and as a person counts it: a slip of a unit shows at once."""
    return f"{seconds} s ({span_text(seconds)})"


def _seconds(value: Any) -> float:
    """A stored Unix time, 0.0 when absent or not one."""
    try:
        number = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) and number > 0 else 0.0


def named_time(raw: Any, *, now: float) -> Tuple[Optional[_dt.datetime], str]:
    """``(instant, "")`` for an ISO 8601 time with an explicit UTC offset or ``Z`` strictly after ``now``; else
    ``(None, why)``. A time without an offset is refused, never read as UTC as ``parse_deadline_ts`` would."""
    text = raw.strip() if isinstance(raw, str) else ""
    naive = bool(text) and naive_instant(text)
    instant = None if naive else parse_deadline_ts(text)
    if instant is None:
        problem = "carries no UTC offset" if naive else "is not an ISO 8601 time"
        return None, f"at={raw!r} {problem}; give the time with its offset, e.g. {_EXAMPLE}"
    if instant.timestamp() <= now:
        return None, f"at={raw!r} is not in the future (now {utc_text(now)})"
    return instant, ""


def target_ts(record: Any) -> Optional[float]:
    """The stored named time in Unix seconds; None when none stands."""
    instant = parse_deadline_ts(record.get("at")) if isinstance(record, dict) else None
    return instant.timestamp() if instant is not None else None


def consumed_by(record: Any, *, appointment_at: float, now: float) -> bool:
    """Whether the settlement at ``now`` of the wake appointed for ``appointment_at`` consumes the named time:
    that wake ends at or after it and is not the one that stood appointed when it was stored."""
    target = target_ts(record)
    return target is not None and now >= target and not _stood_before(record, appointment_at)


def _stood_before(record: Mapping[str, Any], appointment_at: Any) -> bool:
    """Whether the wake appointed for ``appointment_at`` already stood when the time was stored, ahead of that time."""
    standing = _seconds(record.get("standing_appointment"))
    return bool(standing) and standing == _seconds(appointment_at) and standing < (target_ts(record) or 0.0)


def store_choice(*, interval: Optional[int], at: str, target: Optional[_dt.datetime], now: float,
                 keep_awake: Any = None) -> Dict[str, Any]:
    """Store the rhythm and/or the named time in one state write and return what the receipt names: whether
    consciousness is known on, a running wake, the pending appointment, the next attempt the clock last stored and
    ``sooner``, the time this choice asks of a sleep under way when that lies further ahead (its clock decides). A
    named time still further ahead then stands (``kept``): the sooner wake comes before it, not in its place.
    Raises ``StateUnavailable`` when the choice was not written; when only the backup copy of this write's own save
    failed (``primary_written``) it stands, and ``unsaved`` is the receipt's note."""
    from ouroboros.consciousness import (APPOINTMENT_STATE_KEY, INTERVAL_STATE_KEY, LAST_WAKE_STATE_KEY, NEXT_WAKE_STATE_KEY,
                                         OWN_WAKE_STATE_KEY)
    from supervisor.state import StateUnavailable, control_value, update_state

    seen: Dict[str, Any] = {}

    def write(st: Dict[str, Any]) -> None:
        known, enabled = control_value(st, "bg_consciousness_enabled")
        on = known and enabled is True
        appointment, attempt = (_seconds(st.get(key)) if on else 0.0 for key in (APPOINTMENT_STATE_KEY, NEXT_WAKE_STATE_KEY))
        own = st.get(OWN_WAKE_STATE_KEY) if isinstance(st.get(OWN_WAKE_STATE_KEY), dict) else {}
        running = on and bool(own.get("task_id")) and not own.get("finished")
        asked = min(math.inf if interval is None else now + interval, math.inf if target is None else target.timestamp())
        asleep, prior = not running and appointment == attempt, st.get(WAKE_TARGET_STATE_KEY)
        sooner, named = asked if asleep and asked < appointment else 0.0, target_ts(prior) or 0.0
        kept = asleep and target is not None and asked == target.timestamp() <= appointment and named > asked
        replaced = prior["at"] if target is not None and not kept and now < named != target.timestamp() else ""
        if interval is not None:
            st[INTERVAL_STATE_KEY] = interval
        if target is not None and not kept:
            st[WAKE_TARGET_STATE_KEY] = {"at": at, "stored_at": utc_text(now), "standing_appointment": appointment or None,
                                         **({"keep_awake": False} if keep_awake is False else {})}
        seen.update(known=known, on=on, running=running, appointment=appointment, next_attempt=attempt, sooner=sooner,
                    kept=kept, replaced=replaced, after=_seconds(st.get(LAST_WAKE_STATE_KEY)), record=st.get(WAKE_TARGET_STATE_KEY))

    try:
        update_state(write)
    except StateUnavailable as exc:
        # ``seen`` is filled once the write ran, and only its final save follows: a restore of a missing primary
        # before it (``state._state_for_write``) can fail on its backup with nothing of this choice written.
        if not (exc.primary_written and seen):
            raise
        from ouroboros.consciousness import _BACKUP_UNSAVED  # the words Start and Stop say for the same partial write

        seen["unsaved"] = _BACKUP_UNSAVED.format(exc.reason)
    return seen


def _pending(seen: Dict[str, Any], low: int) -> str:
    """What the choice does to the wake-up already appointed: it comes sooner, or it keeps its time."""
    appointment, attempt = seen.get("appointment"), seen.get("next_attempt")
    if seen.get("running"):
        return " A wake-up is running: this applies from its end."
    if not appointment:
        return ""
    if seen.get("sooner"):
        return (f" The wake-up appointed for {utc_text(appointment)} is asked to come at {utc_text(seen['sooner'])} instead: no "
                f"sooner than MIN ({low} s) after the last wake-up, boot or skip; a wait for the spent allowance keeps its time.")
    if attempt and attempt != appointment:
        return (f" The wake-up appointed for {utc_text(appointment)} is tried again at {utc_text(attempt)}: a skip or refused "
                "admission set that time, and a choice does not move it.")
    return f" This does not move the wake-up appointed for {utc_text(appointment)}: a choice only brings one nearer."


def choice_receipt(seen: Dict[str, Any], *, interval: Optional[int], clamp_note: str, at: str,
                   target: Optional[_dt.datetime], low: int, high: Optional[int], now: float) -> str:
    """What the write set, and nothing the alarm will not do: the stored time, MIN and MAX, the pending appointment
    with what this choice asks of it (``_pending``). A named time sets a wake only while it is still ahead at a wake's
    end (``consciousness._next_delay``), so a time a wake-up outlives is said to add none."""
    known, on, record = seen.get("known"), seen.get("on"), seen.get("record")
    state = "off" if known else "unknown (runtime state is recovering)"
    if target is None:  # the rhythm alone: today's receipt, and the named time it leaves standing
        text = (f"OK: the wake-up interval is now {interval_text(interval)}{clamp_note}, from each wake-up's end to the next."
                f"{_pending(seen, low)}" if on else
                f"OK: consciousness is {state}; the next wake-up interval of {interval_text(interval)}{clamp_note} is stored "
                "for when it is enabled.")
        stored = target_ts(record)
        if stored is None:
            return text
        return text + (f" The named time {record['at']} still stands: from a wake-up's end the next one is appointed "
                       "at the earlier of the two while it is still ahead." if stored > now else
                       f" The named time {record['at']} has passed and adds no wake-up; a wake-up appointed after it "
                       "was stored removes it when it ends.")
    said_interval = f" The wake-up interval is now {interval_text(interval)}{clamp_note}." if interval is not None else ""
    if seen.get("kept"):
        return (f"OK.{_pending(seen, low)} The named time {record['at']} still stands: from that wake-up's end the next one is "
                f"appointed at the earlier of the interval and it, while it is still ahead.{said_interval}")
    text = f"OK: the named next wake-up time is now {at} ({target.strftime('%Y-%m-%dT%H:%M:%SZ')})."
    if seen.get("replaced"):
        text += f" It replaces the named time {seen['replaced']}, still ahead."
    text += _pending(seen, low) if on else f" Consciousness is {state}: it is stored for when it is enabled."
    text += (f" From a wake-up's end the next one is appointed at the earlier of the interval and this time while it "
             f"is still ahead, no sooner than MIN ({low} s)"
             + (" after that end: one a wake-up outlives adds none." if high is None else
                f" and no later than MAX ({high} s) after that end: a time beyond MAX is reached through intermediate "
                "wake-ups, and one a wake-up outlives adds none.")
             + " A wake-up appointed after it was stored that ends at or after it removes it; seconds leaves it standing, "
             "a later at replaces it.")
    return text + said_interval + awake_words(seen, at)


def awake_words(seen: Dict[str, Any], at: str) -> str:
    """What the receipt says of this computer until the time just named: kept awake while consciousness is on, unless the
    mind let it sleep."""
    from ouroboros.stay_awake import UNTIL_THEN, supported

    record = seen.get("record") or {}
    if not (at and record.get("at") == at and record.get("keep_awake") is not False and supported()):
        return ""
    return UNTIL_THEN if seen.get("on") else " Once it is on:" + UNTIL_THEN


def owner_zone_report(raw: Any, message: Any, at: str) -> Tuple[Optional[Dict[str, Any]], Optional[_dt.datetime]]:
    """Validate a reported IANA zone and date it by the original message reference, else by intake."""
    from ouroboros.client_surface import normalize_timezone_name

    zone = normalize_timezone_name(raw)
    if not zone:
        return None, None
    sent = parse_deadline_ts(message.get("ts")) if isinstance(message, dict) else None
    return ({"zone": zone, "at": str(message["ts"]) if sent is not None else at,
             **({"message": dict(message)} if isinstance(message, dict) else {})}, sent)


def reported_timezone(metadata: Any, accepted: Any) -> Any:
    """The accepted row's surface wins on same-id retries, even for an invalid or missing zone;
    a named external ingress row without any surface leaves the queued metadata's."""
    for source in (accepted, metadata):
        surface = source.get("client_surface") if isinstance(source, dict) else None
        if isinstance(surface, dict) and surface:
            return surface.get("timezone")
    return None


def zone_report_time(fact: Any) -> Optional[_dt.datetime]:
    return parse_deadline_ts(fact.get("at")) if isinstance(fact, dict) else None


def note_owner_zone(live: Dict[str, Any], report: Dict[str, Any], sent: Optional[_dt.datetime]) -> None:
    """Apply eligible evidence in message time (or its original intake time), with later intake breaking ties."""
    held = zone_report_time(live.get(OWNER_ZONE_STATE_KEY))
    incoming = sent or zone_report_time(report)
    if incoming is None or held is None or held <= incoming:
        live[OWNER_ZONE_STATE_KEY] = dict(report)


def _zone_name(fact: Any) -> str:
    from ouroboros.client_surface import normalize_timezone_name

    return normalize_timezone_name(fact.get("zone")) if isinstance(fact, dict) else ""


def _zone_line(fact: Any, *, now: float) -> str:
    from zoneinfo import ZoneInfo

    zone = _zone_name(fact)
    if not zone:
        return "- my human's last reported time zone: unknown"
    offset = utc_offset_text(_dt.datetime.fromtimestamp(now, ZoneInfo(zone)))
    reported = zone_report_time(fact)
    at = reported.strftime("%Y-%m-%dT%H:%M:%SZ") if reported is not None else str(fact.get("at"))
    return f"- my human's last reported time zone: {zone} ({offset} now), from their message at {at}"


def own_clock_lines(state: Mapping[str, Any], *, now: float, floor: int, ceiling: Optional[int]) -> List[str]:
    """The "Own clock" facts of a wake from the runtime state it was prepared with: the named time if one stands,
    how far ahead and whether this wake's end consumes it; this wake's appointment (the reason line says whether it
    came on time); the owner's MIN and MAX; my human's last reported zone with its UTC offset now."""
    from ouroboros.consciousness import APPOINTMENT_STATE_KEY

    appointment = _seconds(state.get(APPOINTMENT_STATE_KEY))
    record = state.get(WAKE_TARGET_STATE_KEY)
    target = target_ts(record)
    if target is None:
        lines = ["- named next wake-up time: none; the interval alone sets the next wake-up"]
    else:
        when = f"in {span_text(target - now)}" if target > now else f"passed {span_text(now - target)} ago"
        stood = _stood_before(record, appointment)
        lines = [f"- named next wake-up time: {record['at']}, {when}; the settlement of a wake-up appointed after it was "
                 "stored consumes it once that wake-up ends at or after it"
                 + ("; this wake was appointed before it was stored, so its end does not" if stood else "")]
    if appointment:
        lines.append(f"- this wake's appointment: {utc_text(appointment)} (whether it came on time: the reason line)")
    lines.append(f"- each next wake-up is appointed no sooner than MIN {floor} s after a wake-up ends (owner setting); my "
                 "human gave no longest wait" if ceiling is None else
                 f"- each next wake-up is appointed no sooner than MIN {floor} s and no later than MAX {ceiling} s after "
                 "a wake-up ends (owner settings); a named time beyond MAX is reached through intermediate wake-ups")
    lines.append(_zone_line(state.get(OWNER_ZONE_STATE_KEY), now=now))
    return lines


def has_own_clock_fact(state: Mapping[str, Any]) -> bool:
    """Whether ``own_clock_lines`` has a fact of its own to say: a named time stands (ahead or passed), or my human
    reported a zone. Its "none" and "unknown" lines, this wake's appointment (the reason line dates it) and the
    owner's MIN and MAX alone are not one, so a wake with neither shows no "Own clock" section."""
    return (target_ts(state.get(WAKE_TARGET_STATE_KEY)) is not None
            or bool(_zone_name(state.get(OWNER_ZONE_STATE_KEY))))
