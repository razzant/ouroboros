"""How the alarm keeps a named time (``set_next_wakeup(at)``, ``consciousness_clock``): the earlier of it and the
interval while it lies ahead, never sooner than MIN nor later than MAX after a wake's end, and consumed by the
settlement of a wake appointed after it was stored. The alarm's fixture and its other behaviour are
``test_consciousness.py``'s; the tool's arguments and receipts are pinned in ``test_consciousness_wake_lane.py``, the
facts' lines in ``test_consciousness_clock.py``."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from ouroboros import consciousness as clock_module
from ouroboros.consciousness import (
    APPOINTMENT_STATE_KEY, INTERVAL_STATE_KEY, LAST_WAKE_STATE_KEY, NEXT_WAKE_STATE_KEY, BackgroundConsciousness,
)
from ouroboros.consciousness_clock import WAKE_TARGET_STATE_KEY
from tests.test_consciousness import AVAILABLE, CEILING, DEFAULT, FLOOR, T0, _iso, _launched
from tests.test_consciousness import clock as clock  # the alarm over an in-memory state: the fixture these tests share


# --- a named time (set_next_wakeup(at), consciousness_clock) ------------------------


def _call_clock_tool(monkeypatch, *, now, at=None, seconds=None, alarm=None):
    """``set_next_wakeup`` as the mind calls it at ``now``: from inside a wake or from a Main turn. With ``alarm`` its
    event reaches the clock as the supervisor hands it over."""
    from ouroboros.tools import control_runtime
    from supervisor.events import EVENT_HANDLERS

    monkeypatch.setattr(clock_module.time, "time", lambda: now)
    ctx = SimpleNamespace(task_id="caller", pending_events=[])
    said = control_runtime._set_next_wakeup(ctx, seconds=seconds, at=None if at is None else _iso(at))
    for event in ctx.pending_events if alarm is not None else ():
        EVENT_HANDLERS[event["type"]](event, SimpleNamespace(consciousness=alarm))
    return said


def _wake(clock, monkeypatch, task_id, *, start, end, ok=True, seconds=None, at=None):
    """One own wake launched at ``start`` and settled at ``end``; it may call the tool in between."""
    clock.receipt["task_id"] = task_id
    finished = _launched(clock, now=start)
    if seconds is not None or at is not None:
        _call_clock_tool(monkeypatch, now=start + 10, seconds=seconds, at=at)
    monkeypatch.setattr(clock_module.time, "time", lambda: end)
    finished(task_id, ok)


def _named(at, *, standing=None):
    return {"at": _iso(at), "stored_at": _iso(at - 3600), "standing_appointment": standing}


def test_a_named_time_ahead_sets_the_next_wake_and_the_wake_it_appointed_consumes_it(clock, monkeypatch):
    start = T0 + FLOOR + 1
    target = start + 60 + 1800
    _wake(clock, monkeypatch, "wake0001", start=start, end=start + 60, at=target)
    assert clock.clock.next_wake_at == target, "the earlier of the interval (3300 s) and the named time"
    assert clock.store[WAKE_TARGET_STATE_KEY]["at"] == _iso(target), "a wake ending before it leaves it standing"
    _wake(clock, monkeypatch, "wake0002", start=target, end=target + 60)
    assert WAKE_TARGET_STATE_KEY not in clock.store and clock.clock.next_wake_at == target + 60 + DEFAULT
    # Never sooner than MIN after a wake's end, however close the named time.
    _wake(clock, monkeypatch, "wake0003", start=clock.clock.next_wake_at, end=clock.clock.next_wake_at + 60,
          at=clock.clock.next_wake_at + 300)
    assert clock.clock.next_wake_at - clock.store[LAST_WAKE_STATE_KEY] == FLOOR


def test_a_named_time_beyond_max_is_reached_through_intermediate_wakes_that_set_seconds(clock, monkeypatch):
    start = T0 + FLOOR + 1
    # More than MAX (14400 s) after the first wake's end: one default step (3300 s), then 1800 s steps of 60 s wakes.
    target = start + 60 + (DEFAULT + 60) + 7 * (1800 + 60) + 1200
    _wake(clock, monkeypatch, "wake0001", start=start, end=start + 60, at=target)
    starts, index = [], 1
    while WAKE_TARGET_STATE_KEY in clock.store:
        index += 1
        begin = clock.clock.next_wake_at
        assert FLOOR <= begin - clock.store[LAST_WAKE_STATE_KEY] <= CEILING and index < 30
        starts.append(begin)
        _wake(clock, monkeypatch, f"wake{index:04d}", start=begin, end=begin + 60, seconds=1800)  # the habitual call
    assert starts[-1] == target and all(begin < target for begin in starts[:-1]), "consumed by the wake it appointed"
    assert clock.store[INTERVAL_STATE_KEY] == 1800 and clock.clock.next_wake_at == target + 60 + 1800


@pytest.mark.parametrize("ok", [True, False])
def test_a_wake_appointed_after_the_time_consumes_it_at_its_end_success_or_failure(clock, monkeypatch, ok):
    start = T0 + FLOOR + 1
    target = start + 60 + 1500
    _wake(clock, monkeypatch, "wake0001", start=start, end=start + 60, at=target)
    _wake(clock, monkeypatch, "wake0002", start=target, end=target + 60, ok=ok)
    assert WAKE_TARGET_STATE_KEY not in clock.store
    assert clock.clock.next_wake_at == target + 60 + (DEFAULT if ok else DEFAULT * 2)


def test_a_wake_pending_when_the_time_was_stored_keeps_it_for_the_next(clock, monkeypatch):
    start = T0 + FLOOR + 1
    _wake(clock, monkeypatch, "wake0001", start=start, end=start + 60)
    pending = clock.clock.next_wake_at
    receipt = _call_clock_tool(monkeypatch, now=start + 120, at=pending + 600)  # a Main turn between the wakes
    assert f"does not move the wake-up appointed for {clock_module._iso(pending)[:19]}Z" in receipt
    assert clock.store[WAKE_TARGET_STATE_KEY]["standing_appointment"] == pending
    _wake(clock, monkeypatch, "wake0002", start=pending, end=pending + 900)  # it ran past the named time
    assert clock.store[WAKE_TARGET_STATE_KEY]["at"] == _iso(pending + 600), "the wake that stood appointed keeps it"
    assert clock.clock.next_wake_at == pending + 900 + DEFAULT, "a passed named time shortens nothing"
    _wake(clock, monkeypatch, "wake0003", start=clock.clock.next_wake_at, end=clock.clock.next_wake_at + 60)
    assert WAKE_TARGET_STATE_KEY not in clock.store


WEEK = 7 * 86400


@pytest.mark.parametrize("how", ["seconds", "at", "both"])
def test_a_sooner_choice_reaches_the_sleep_under_way_and_no_choice_moves_it_later(clock, monkeypatch, how):
    """Owner 23.12: asleep for a week, the mind may still wake sooner than it had appointed, when it is asked to or sees
    a reason; the sleep never grows, and the wake it brought nearer consumes the time it was named for."""
    monkeypatch.setenv("OUROBOROS_BG_WAKEUP_MAX", "")
    alarm, start = clock.clock, T0 + FLOOR + 1
    _wake(clock, monkeypatch, "wake0001", start=start, end=start + 60, seconds=WEEK)
    asleep, now = start + 60 + WEEK, start + 2 * 86400
    assert alarm.next_wake_at == asleep
    chosen = {"seconds": {"seconds": 3600}, "at": {"at": now + 3600}, "both": {"seconds": 7200, "at": now + 3600}}[how]
    said = _call_clock_tool(monkeypatch, now=now, alarm=alarm, **chosen)
    assert f"appointed for {_iso(asleep)[:19]}Z is asked to come at {_iso(now + 3600)[:19]}Z instead" in said
    assert alarm.next_wake_at == clock.store[NEXT_WAKE_STATE_KEY] == clock.store[APPOINTMENT_STATE_KEY] == now + 3600
    # A later choice sets what follows that wake and leaves the wake alone, handed to the clock or not.
    for later in [{"seconds": WEEK}] + [{"at": now + 7200}] * (how == "seconds"):
        said = _call_clock_tool(monkeypatch, now=now + 60, alarm=alarm, **later)
        assert "does not move the wake-up" in said and alarm.next_wake_at == now + 3600
    alarm.bring_nearer(now + 7200, after=start + 60)
    assert alarm.next_wake_at == now + 3600 and alarm.tick(now + 3599) == "not_due"
    _wake(clock, monkeypatch, "wake0002", start=now + 3600, end=now + 3660)
    if how == "seconds":
        assert alarm.next_wake_at == now + 7200 and WAKE_TARGET_STATE_KEY in clock.store
    else:  # the record the tool itself wrote: the wake it brought nearer consumes the time it was named for
        assert WAKE_TARGET_STATE_KEY not in clock.store and alarm.next_wake_at == now + 3660 + WEEK


def test_a_sooner_time_leaves_a_named_one_further_ahead_and_a_rhythm_chosen_while_off_counts_from_on(clock, monkeypatch):
    """Asleep until the Friday it named, asked on Tuesday for Wednesday: it wakes on both. And a shorter rhythm chosen
    while consciousness is off is not left waiting behind the long sleep Off froze."""
    monkeypatch.setenv("OUROBOROS_BG_WAKEUP_MAX", "")
    alarm, start = clock.clock, T0 + FLOOR + 1
    friday, wednesday = start + 60 + 4 * 86400, start + 60 + 2 * 86400
    _wake(clock, monkeypatch, "wake0001", start=start, end=start + 60, seconds=WEEK, at=friday)
    assert alarm.next_wake_at == friday
    said = _call_clock_tool(monkeypatch, now=start + 86400, at=wednesday, alarm=alarm)
    assert f"The named time {_iso(friday)} still stands" in said and alarm.next_wake_at == wednesday
    said = _call_clock_tool(monkeypatch, now=start + 86400 + 60, at=wednesday, alarm=alarm)  # the same request again
    assert "does not move the wake-up" in said and f"The named time {_iso(friday)} still stands" in said
    _wake(clock, monkeypatch, "wake0002", start=wednesday, end=wednesday + 60)
    assert alarm.next_wake_at == friday and clock.store[WAKE_TARGET_STATE_KEY]["at"] == _iso(friday)
    # One record holds one time: a call that takes the place of another still ahead says which it was.
    said = _call_clock_tool(monkeypatch, now=wednesday + 90, at=friday + 600, alarm=alarm)
    assert f"It replaces the named time {_iso(friday)}, still ahead." in said and alarm.next_wake_at == friday
    alarm.stop(source=clock_module.OWNER_STOP)
    _call_clock_tool(monkeypatch, now=wednesday + 3600, seconds=1800, alarm=alarm)
    alarm.start()
    assert alarm.next_wake_at == clock.store[NEXT_WAKE_STATE_KEY] == wednesday + 3600 + 1800


def test_a_sooner_choice_keeps_min_and_moves_no_wait_of_a_skip_nor_a_running_wake(clock, monkeypatch):
    monkeypatch.setenv("OUROBOROS_BG_WAKEUP_MAX", "")
    alarm, start = clock.clock, T0 + FLOOR + 1
    clock.receipt["task_id"] = "wake0001"
    finished = _launched(clock, now=start)
    said = _call_clock_tool(monkeypatch, now=start + 30, seconds=WEEK, at=start + 40, alarm=alarm)
    assert "A wake-up is running: this applies from its end" in said and alarm.next_wake_at <= start
    monkeypatch.setattr(clock_module.time, "time", lambda: start + 60)
    finished("wake0001", True)
    # Requests that arrive late: stored before this wake's end, which has read them, or once the appointment has come.
    alarm.bring_nearer(start + 7200, after=0.0)
    assert alarm.next_wake_at == start + 60 + WEEK
    monkeypatch.setattr(clock_module.time, "time", lambda: start + 60 + WEEK + 5)
    alarm.bring_nearer(start + 3600, after=start + 60)
    assert alarm.next_wake_at == alarm._appointment_at == start + 60 + WEEK, "the wake that has come keeps its appointment"
    _call_clock_tool(monkeypatch, now=start + 90, at=start + 120, alarm=alarm)
    assert alarm.next_wake_at == start + 60 + FLOOR, "no sooner than MIN after the last wake's end"
    # The allowance is spent when it comes: that wait is the window's, before and after Off and On.
    skipped, resets = start + 60 + FLOOR, start + 60 + FLOOR + 6 * 3600
    monkeypatch.setattr(clock_module, "allowance_window", lambda root, now=None, **_read: {
        **AVAILABLE, "status": "exhausted", "remaining_usd": 0.0, "resets_at": _iso(resets)})
    assert alarm.tick(skipped) == "skipped:allowance_exhausted"
    said = _call_clock_tool(monkeypatch, now=skipped + 60, seconds=1800, alarm=alarm)
    assert f"is tried again at {_iso(resets)[:19]}Z" in said and "a choice does not move it" in said
    assert alarm.next_wake_at == resets
    alarm.stop(source=clock_module.OWNER_STOP)
    clock.store.pop(WAKE_TARGET_STATE_KEY, None)
    alarm.start()
    said = _call_clock_tool(monkeypatch, now=skipped + 120, seconds=1800, alarm=alarm)
    assert "a wait for the spent allowance keeps its time" in said and alarm.next_wake_at == resets


def test_a_choice_just_after_a_boot_waits_for_min_and_a_stopped_clock_takes_none(clock, monkeypatch):
    monkeypatch.setenv("OUROBOROS_BG_WAKEUP_MAX", "")
    start = T0 + FLOOR + 1
    _wake(clock, monkeypatch, "wake0001", start=start, end=start + 60, seconds=WEEK)
    booted = start + 86400
    alarm = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7, now=booted)
    monkeypatch.setattr(clock_module.time, "time", lambda: booted + 5)
    alarm.stop(source=clock_module.OWNER_STOP)
    alarm.bring_nearer(booted + 60, after=start + 60)
    assert alarm.next_wake_at == start + 60 + WEEK
    alarm.start()
    _call_clock_tool(monkeypatch, now=booted + 10, at=booted + 60, alarm=alarm)
    assert alarm.next_wake_at == booted + FLOOR


def test_the_pending_time_named_again_is_consumed_by_the_wake_that_reaches_it(clock, monkeypatch):
    start = T0 + FLOOR + 1
    _wake(clock, monkeypatch, "wake0001", start=start, end=start + 60)
    pending = clock.clock.next_wake_at
    _call_clock_tool(monkeypatch, now=start + 120, at=pending, alarm=clock.clock)
    assert clock.clock.next_wake_at == pending and clock.store[WAKE_TARGET_STATE_KEY]["standing_appointment"] == pending
    _wake(clock, monkeypatch, "wake0002", start=pending, end=pending + 60)
    assert WAKE_TARGET_STATE_KEY not in clock.store


def test_a_refused_admission_retries_on_the_ordinary_path_shortened_only_by_a_time_ahead(clock):
    now = T0 + FLOOR + 1
    clock.store[WAKE_TARGET_STATE_KEY] = passed = _named(now - 60)
    clock.receipt.update({"admitted": False, "task_id": "", "reason": "budget_exhausted"})
    assert clock.clock.tick(now) == "rejected:budget_exhausted"
    assert clock.clock.next_wake_at == now + DEFAULT, "a passed named time never pins retries to MIN"
    assert clock.store[WAKE_TARGET_STATE_KEY] == passed, "a refusal never consumes it"
    clock.store[WAKE_TARGET_STATE_KEY], clock.clock._next_wake_at = _named(now + 1200), now
    assert clock.clock.tick(now) == "rejected:budget_exhausted" and clock.clock.next_wake_at == now + 1200


def test_after_a_failed_wake_a_named_time_still_fires_once_then_the_backoff_resumes(clock, monkeypatch):
    start = T0 + FLOOR + 1
    target = start + 60 + 2000
    _wake(clock, monkeypatch, "wake0001", start=start, end=start + 60, ok=False, at=target)
    assert clock.clock.next_wake_at == target, "earlier than the doubled interval (6600 s)"
    _wake(clock, monkeypatch, "wake0002", start=target, end=target + 60, ok=False)
    assert WAKE_TARGET_STATE_KEY not in clock.store and clock.clock.next_wake_at == target + 60 + DEFAULT * 4


@pytest.mark.parametrize("clock_busy", [False, True], ids=["clock-free", "clock-busy"])
@pytest.mark.parametrize("ahead", [7200, 1200])  # beyond the interval (3300 s) after the wake's end, and nearer
def test_a_newer_named_time_written_during_a_settlement_survives_and_sets_the_next_wake(
    clock, monkeypatch, ahead, clock_busy,
):
    """The settlement decides on the state its own write holds: a Main turn's ``at`` landing between the alarm's read
    and that write is kept (stored during this wake, not consumed by it) and is the one that sets the next wake."""
    from supervisor import state

    start = T0 + FLOOR + 1
    target = start + 60 + 1000
    _wake(clock, monkeypatch, "wake0001", start=start, end=start + 60, at=target)
    newer = _named(target + 60 + ahead, standing=target)
    settle_write = state.update_state
    held, release, during_write = threading.Event(), threading.Event(), []

    def hold_clock():
        with clock.clock._lock:
            held.set()
            release.wait(10)

    def racing(mutator, **kwargs):
        if mutator.__name__ != "settle":
            return settle_write(mutator, **kwargs)
        clock.store[WAKE_TARGET_STATE_KEY] = newer  # a Main turn's at lands between the read and the write
        if not clock_busy:
            return settle_write(mutator, **kwargs)
        holder = threading.Thread(target=hold_clock, daemon=True)
        holder.start()
        try:
            assert held.wait(5)
            persisted = settle_write(mutator, **kwargs)
            during_write.append((holder.is_alive(), clock.clock.next_wake_at, persisted[NEXT_WAKE_STATE_KEY]))
            return persisted
        finally:
            release.set()
            holder.join(10)

    monkeypatch.setattr(state, "update_state", racing)
    _wake(clock, monkeypatch, "wake0002", start=target, end=target + 60)
    expected = target + 60 + min(ahead, DEFAULT)
    if clock_busy:
        assert during_write == [(True, target + 60 + DEFAULT, expected)]  # the write completed while only memory lagged
    assert clock.store[WAKE_TARGET_STATE_KEY] == newer
    assert clock.clock.next_wake_at == clock.store[NEXT_WAKE_STATE_KEY] == clock.store[APPOINTMENT_STATE_KEY] == expected


def test_turning_consciousness_on_comes_first_at_a_time_named_while_it_was_off(clock, monkeypatch):
    """"Stored for when it is enabled": a named time still ahead comes before the appointment the stop left, never
    sooner than MIN after the last wake; one after that appointment leaves it, and its own wake consumes it."""
    start = T0 + FLOOR + 1
    _wake(clock, monkeypatch, "wake0001", start=start, end=start + 60)
    end, kept = start + 60, clock.clock.next_wake_at

    def turned_on(named):
        clock.clock.stop(source=clock_module.OWNER_STOP)  # the owner's door saves the stop the tool reads
        clock.clock._next_wake_at = kept  # the appointment the stop left, each time
        clock.store.pop(WAKE_TARGET_STATE_KEY, None)
        if named is not None:
            receipt = _call_clock_tool(monkeypatch, now=end + 60, at=named)
            assert "Consciousness is off: it is stored for when it is enabled." in receipt
        clock.clock.start()
        return clock.clock.next_wake_at

    for named, due in ((end + 1500, end + 1500), (kept + 600, kept), (end + 120, end + FLOOR), (None, kept)):
        assert turned_on(named) == clock.store[APPOINTMENT_STATE_KEY] == due, (named, due)
    turned_on(end + 1500)
    _wake(clock, monkeypatch, "wake0002", start=end + 1500, end=end + 1560)
    assert WAKE_TARGET_STATE_KEY not in clock.store, "the wake it appointed consumes it"


def test_turning_consciousness_on_keeps_min_after_the_last_skip(clock, monkeypatch):
    """The tool's contract: no wake-up starts sooner than MIN after the last wake-up, boot or skip. A skip (here an
    exhausted allowance waiting for its reset) floors a time named while off; one later than every floor keeps it."""
    start = T0 + FLOOR + 1
    _wake(clock, monkeypatch, "wake0001", start=start, end=start + 60)
    skipped = clock.clock.next_wake_at
    resets = skipped + 6 * 3600
    monkeypatch.setattr(clock_module, "allowance_window", lambda root, now=None, **_read: {
        **AVAILABLE, "status": "exhausted", "remaining_usd": 0.0, "resets_at": _iso(resets)})
    assert clock.clock.tick(skipped) == "skipped:allowance_exhausted" and clock.clock.next_wake_at == resets
    for named, due in ((skipped + 120, skipped + FLOOR), (skipped + FLOOR + 600, skipped + FLOOR + 600)):
        clock.clock.stop(source=clock_module.OWNER_STOP)
        clock.clock._next_wake_at = resets  # the attempt the skip stored, each time
        _call_clock_tool(monkeypatch, now=skipped + 60, at=named)
        clock.clock.start()
        assert clock.clock.next_wake_at == due, (named, due)


def test_a_restart_keeps_the_named_time_and_the_appointment_that_stood_when_it_was_stored(clock, monkeypatch):
    start = T0 + FLOOR + 1
    _wake(clock, monkeypatch, "wake0001", start=start, end=start + 60)
    pending = clock.clock.next_wake_at
    _call_clock_tool(monkeypatch, now=start + 120, at=pending + 600)
    alarm = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7, now=pending - 100)  # a new process
    assert alarm.next_wake_at == pending + 800, "the boot floor still holds"
    clock.receipt["task_id"] = "wake0002"
    assert alarm.tick(alarm.next_wake_at) == "launched"
    monkeypatch.setattr(clock_module.time, "time", lambda: pending + 860)
    clock.finish("wake0002", True, alarm=alarm)
    assert clock.store[WAKE_TARGET_STATE_KEY]["at"] == _iso(pending + 600), "it stood appointed before the restart"
    clock.receipt["task_id"] = "wake0003"
    assert alarm.tick(alarm.next_wake_at) == "launched"
    monkeypatch.setattr(clock_module.time, "time", lambda: alarm.next_wake_at + 60)
    clock.finish("wake0003", True, alarm=alarm)
    assert WAKE_TARGET_STATE_KEY not in clock.store


@pytest.mark.parametrize("stored", ["named", "zone", "neither"])
def test_a_launched_wake_shows_the_own_clock_of_the_state_it_was_admitted_with(clock, stored):
    """``_launch`` carries the named time and my human's zone as it read them, this wake's appointment and the
    owner's bounds; the carrier's message shows them as the "Own clock" section only while either fact stands."""
    from ouroboros.consciousness_clock import OWNER_ZONE_STATE_KEY

    now = T0 + FLOOR + 1
    facts = {"named": {WAKE_TARGET_STATE_KEY: _named(now + 1800)},
             "zone": {OWNER_ZONE_STATE_KEY: {"zone": "Europe/Moscow", "at": _iso(now - 600)}}, "neither": {}}[stored]
    clock.store.update(facts)
    assert clock.clock.tick(now) == "launched"
    launch = clock.launches[-1]
    assert launch["prepare"]["clock"] == {**facts, APPOINTMENT_STATE_KEY: 0.0, "floor": FLOOR, "ceiling": CEILING}
    projection = launch["task"]["metadata"]["wake_observation"]["projection_text"]
    for text in (launch["text"], projection):
        assert ("\nOwn clock (3):\n- named next wake-up time: " in text) is (stored != "neither")
        assert (f"- named next wake-up time: {_iso(now + 1800)}, in 30 min;" in text) is (stored == "named")
        assert ("- my human's last reported time zone: Europe/Moscow (UTC+03:00 now)" in text) is (stored == "zone")


@pytest.mark.parametrize("zone", ["Europe/Moscow", "Asia/Tokyo"], ids=["deferred-refresh", "refused-synchronous-change"])
def test_a_launched_wake_freezes_the_pending_dated_zone_report(clock, monkeypatch, zone):
    from ouroboros import display_projections
    from ouroboros.consciousness_clock import OWNER_ZONE_STATE_KEY
    from ouroboros.project_dialogue import build_owner_message_ref
    from supervisor.state import StateUnavailable

    now = T0 + FLOOR + 1
    old = {"zone": "Europe/Moscow", "at": _iso(now - 600)}
    clock.store.update(initialization_id="one", owner_id=7, owner_chat_id=7, **{OWNER_ZONE_STATE_KEY: old})
    attempted = []

    def update(_mutator):
        attempted.append(True)
        raise StateUnavailable("lock_timeout", "update")

    ctx = SimpleNamespace(DRIVE_ROOT=clock.root, update_state=update)
    monkeypatch.setattr(display_projections, "_CONTEXT", ctx)
    monkeypatch.setattr(display_projections, "_ACTIVITY", None)
    monkeypatch.setattr(display_projections, "_ACTIVITY_RETRY_AT", 0.0)
    monkeypatch.setattr(display_projections, "_CLOSED", threading.Event())
    ts = _iso(now - 60)
    original = build_owner_message_ref(chat_id=7, client_message_id="owner-fresh", ts=ts, text="hello")
    metadata = {"client_surface": {"timezone": zone}}
    display_projections.record_owner_activity(ctx, clock.store, _iso(now - 20), lambda _: pytest.fail("not binding"),
                                              ordinary=True, sender=None, owns_zone=True,
                                              metadata=metadata, accepted=None, message=original)
    assert attempted == ([True] if zone == "Asia/Tokyo" else [])
    assert clock.clock.tick(now) == "launched"
    launch = clock.launches[-1]
    assert clock.store[OWNER_ZONE_STATE_KEY] == old
    assert launch["prepare"]["clock"][OWNER_ZONE_STATE_KEY] == {"zone": zone, "at": ts, "message": original}
    rendered_at = ts[:19] + "Z"
    offset = "UTC+09:00" if zone == "Asia/Tokyo" else "UTC+03:00"
    assert f"{zone} ({offset} now), from their message at {rendered_at}" in launch["text"]
