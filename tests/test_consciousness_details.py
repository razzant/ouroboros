"""The Dashboard and state fallback share control truth and every clock status."""

import asyncio
import datetime as dt
import json
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from starlette.requests import Request

from ouroboros import consciousness_view as view, remote_engines
from ouroboros.consciousness import BackgroundConsciousness
from ouroboros.gateway.state import api_consciousness


NOW = dt.datetime(2027, 1, 15, 12, tzinfo=dt.timezone.utc).timestamp()


@pytest.mark.parametrize("facts,status", [
    ({}, "sleeping"),
    ({"live_wake_task_id": "own-1"}, "thinking"),
    ({"live_wake_task_id": "own-1", "live_wake_held": True}, "wake_paused"),
])
def test_primary_endpoint_and_state_fallback_share_status(monkeypatch, tmp_path, facts, status):
    import server
    from supervisor import state

    monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda: NOW))
    snapshot = {"enabled": True, "next_wake_at": "2027-01-15T12:30:00+00:00",
                "allowance_resets_at": "2027-01-15T18:00:00+00:00", "spent_24h_usd": 21.5,
                "daily_usd": 20, "unknown_unmetered": 2, "integrity_degraded": True,
                "places_brief": [{"place_id": "mail", "label": "Inbox"}], **facts}
    clock = object.__new__(BackgroundConsciousness)
    clock._drive_root = tmp_path
    monkeypatch.setattr(clock, "status_snapshot", lambda **_kw: dict(snapshot))
    monkeypatch.setattr(server, "_consciousness", clock)
    monkeypatch.setattr(server, "_supervisor_ready", SimpleNamespace(is_set=lambda: True))
    monkeypatch.setattr(state, "load_state", lambda: {"bg_consciousness_enabled": True})
    def wakes(root, places, *, live_wake_task_id, ids):
        assert live_wake_task_id == snapshot.get("live_wake_task_id", "")
        assert places == snapshot["places_brief"]
        assert ids == ["wake"]
        return [{"task_id": "wake"}]
    monkeypatch.setattr(view, "wake_ids", lambda *args: ["wake"])
    monkeypatch.setattr(view, "recent_wakes", wakes)
    response = asyncio.run(api_consciousness(Request({"type": "http", "query_string": b"", "app": server.app.app})))
    panel = json.loads(response.body)
    fallback = server.app.app.state.describe_bg_consciousness_state(True)
    assert panel["status"] == status and panel["detail"]
    assert {key: panel[key] for key in fallback} == fallback
    assert clock.details_snapshot(True) == panel
    assert "places" not in panel and panel["recent_wakes"] == [{"task_id": "wake"}]
    assert panel["recent_wakes_coverage"] == "Wakes that reached a model call in the last 48 h"
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(("deadline", "appointment", "wake", "held"), [
    ("2027-01-15T11:59:59Z", "", "", False),
    ("2027-01-15T12:00:00Z", "2027-01-15T11:30:00Z", "wake", False),
    ("2027-01-15T12:00:01Z", "2027-01-15T11:30:00Z", "wake", False),
    ("", "", "wake", True),
    ("invalid", "", "wake", True),
])
def test_due_headline_requires_a_past_attempt_without_a_live_wake(monkeypatch, wake, held, appointment, deadline):
    monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda: NOW))
    monkeypatch.setattr(view, "_DISPLAY_ZONE", dt.timezone.utc)
    facts = {"next_wake_at": deadline, "live_wake_task_id": wake,
             "live_wake_held": held, "appointment_at": appointment}
    result = view.describe_consciousness_state(facts, True)
    due = deadline in {"2027-01-15T11:59:59Z", "2027-01-15T12:00:00Z"}
    if wake:
        assert result["status"] == ("wake_paused" if held else "thinking")
        assert ":" not in result["detail"]
        if not held:
            assert result["detail"] == "Wake-up wake is running."
    elif due:
        assert result["status"] == "due"
        assert result["detail"] == f"Due{' since 11:30 (UTC+00:00)' if appointment else ''}; the wake-up has not started yet."
    else:
        assert result["status"] == "sleeping"
    assert {key: result[key] for key in facts} == facts


@pytest.mark.parametrize(("held", "enabled", "status"), [(False, None, "unknown"), (True, False, "disabled")])
def test_due_work_never_overrides_unknown_or_disabled_control(monkeypatch, enabled, status, held):
    monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda: NOW))
    result = view.describe_consciousness_state({"next_wake_at": "2027-01-15T11:59:59Z",
                                              "live_wake_task_id": "wake", "live_wake_held": held}, enabled)
    assert result["status"] == status


@pytest.mark.parametrize(("hour", "words", "outcome"), [
    (11, "due since 11:00", "skipped:allowance_unknown"),
    (11, "due since 11:00", "rejected:budget_exhausted"),
    (11, "due since 11:00", "pausing"),
    (11, "due since 11:00", "failed"),
    (13, "at 13:00", "skipped:allowance_exhausted"),
    (13, "at 13:00", "paused"),
    (13, "at 13:00", "unknown"),
])
def test_explained_outcomes_label_future_and_overdue_attempts(monkeypatch, outcome, hour, words):
    monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda: NOW))
    monkeypatch.setattr(view, "_DISPLAY_ZONE", dt.timezone.utc)
    result = view.describe_consciousness_state({"last_wake_outcome": outcome,
        "next_wake_at": f"2027-01-15T{hour}:00:00Z", "appointment_at": "2027-01-15T10:00:00Z"}, True)
    assert f"{words} (UTC+00:00)" in result["detail"] and "10:00" not in result["detail"]
    assert result["status"] not in {"due", "sleeping"}


@pytest.mark.parametrize("facts", [
    {}, {"live_wake_task_id": "own-7f3a"}, {"next_wake_at": "2027-01-15T11:00:00Z", "appointment_at": "2027-01-15T10:00:00Z"},
    *({"last_wake_outcome": outcome} for outcome in ("paused", "unknown", "failed", "rejected:busy", "stopped:budget")),
    {"last_wake_outcome": "stopped:budget", "allowance_status": "exhausted"},
    {"last_wake_outcome": "skipped:allowance_exhausted", "allowance_status": "exhausted", "spent_24h_usd": 3.2, "daily_usd": 3},
])
def test_a_sentence_with_a_time_an_amount_or_an_id_carries_its_template(monkeypatch, facts):
    """A page in another language translates the template; the finished sentence would be a new label at every wake."""
    monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda: NOW))
    monkeypatch.setattr(view, "_DISPLAY_ZONE", dt.timezone.utc)
    shown = view.describe_consciousness_state({"next_wake_at": "2027-01-15T13:00:00Z", **facts}, True)
    notice = shown["detail_notice"]
    assert not any(value in notice["template"] for value in notice["values"].values()) and notice["values"]
    assert notice["template"].format(**notice["values"]) == shown["detail"]


@pytest.mark.parametrize(("outcome", "status", "head"), [
    ("skipped:owner_chat_unknown", "owner_chat_unknown", "The owner chat could not be read"),
    ("skipped:allowance_unknown", "allowance_unknown", "The usage ledger could not be read"),
])
def test_an_unread_skip_keeps_its_error_a_value_beside_the_template(monkeypatch, outcome, status, head):
    monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda: NOW))
    monkeypatch.setattr(view, "_DISPLAY_ZONE", dt.timezone.utc)
    why, at = "Teapot ledger offline", "2027-01-15T13:00:00Z"
    clock = view._clock_of(at)
    facts = {"last_wake_outcome": outcome, "last_error": why, "next_wake_at": at}
    shown = view.describe_consciousness_state(facts, True)
    assert (shown["status"], shown["detail"]) == (status, f"{head} ({why}); retry at {clock}.")
    notice = shown["detail_notice"]
    assert notice["template"] == f"{head} ({{reason}}); retry at {{time}}." and why not in notice["template"]
    assert notice["values"] == {"reason": why, "time": clock}
    bare = view.describe_consciousness_state({**facts, "last_error": ""}, True)
    assert bare["detail"] == f"{head} (unknown error); retry at {clock}."
    assert "reason" not in bare["detail_notice"]["values"]


@pytest.mark.parametrize("phase", ["missing", "constructed", "ready", "failed"])
@pytest.mark.parametrize("enabled", [None, False, True])
def test_stored_control_and_unconstructed_clock_are_visible(monkeypatch, tmp_path, phase, enabled):
    import server
    from supervisor import state

    ready = phase == "ready"
    clock = object.__new__(BackgroundConsciousness)
    clock._drive_root = tmp_path
    observations, history_reads = [], []
    monkeypatch.setattr(clock, "status_snapshot", lambda **_kw: observations.append(1) or {"enabled": enabled is True})
    monkeypatch.setattr(view, "wake_ids", lambda *args: history_reads.append(1) or [])
    monkeypatch.setattr(view, "recent_wakes", lambda *args, **kw: [])
    monkeypatch.setattr(server, "_consciousness", None if phase == "missing" else clock)
    monkeypatch.setattr(server, "_supervisor_ready", SimpleNamespace(is_set=lambda: ready))
    monkeypatch.setattr(server, "_supervisor_error", "init failed" if phase == "failed" else None)
    monkeypatch.setattr(state, "load_state", lambda: {} if enabled is None else {"bg_consciousness_enabled": enabled})
    request = Request({"type": "http", "query_string": b"", "app": server.app.app})
    panel = json.loads(asyncio.run(api_consciousness(request)).body)
    compact = server.app.app.state.describe_bg_consciousness_state(enabled)
    on_status = {"missing": "starting", "constructed": "starting", "ready": "sleeping", "failed": "stopped"}
    assert panel["status"] == ("unknown" if enabled is None else on_status[phase] if enabled else "disabled")
    assert panel["enabled"] is (None if not ready and enabled is True else enabled)
    assert {key: panel[key] for key in compact} == compact
    assert observations == ([1, 1] if ready else []) and history_reads == ([1] if ready else [])
    if not ready and enabled is True:
        assert panel["saved_enabled"] is True and panel["position"] == view.SAVED_ON
        assert panel["detail"] == ("Cannot wake: Ouroboros did not finish starting. Restart Ouroboros."
                                   if phase == "failed" else "Waits for Ouroboros to finish starting.")
    assert "alarm clock" not in panel["detail"] and "supervisor" not in panel["detail"].lower()


@pytest.mark.parametrize("selected_count", [0, 49, 50])
def test_recent_wake_coverage_names_the_selection_cap_even_with_pruned_documents(monkeypatch, tmp_path, selected_count):
    from tests._wake_summary_shared import seed_wake

    document = seed_wake(tmp_path)
    ids = [document["task_id"], *[f"pruned-{i}" for i in range(selected_count - 1)]] if selected_count else []
    reads = []
    monkeypatch.setattr(view, "wake_ids", lambda *args: reads.append(args) or ids)
    clock = object.__new__(BackgroundConsciousness)
    clock._drive_root = tmp_path
    monkeypatch.setattr(clock, "status_snapshot", lambda: {"places_brief": []})
    panel = clock.details_snapshot(True)
    assert len(reads) == 1 and len(panel["recent_wakes"]) == bool(selected_count)
    expected = ("The latest 50 wakes" if selected_count == 50 else "Wakes") + " that reached a model call in the last 48 h"
    assert panel["recent_wakes_coverage"] == expected
    notice = panel["recent_wakes_coverage_notice"]
    assert notice["values"] == ({"count": "50"} if selected_count == 50 else {})
    assert notice["template"].format(**notice["values"]) == expected


@pytest.mark.parametrize("own,places", [(50, 0), (0, 50), (49, 1)])
def test_recent_wake_coverage_names_actual_shares_only_on_a_full_mixed_page(monkeypatch, tmp_path, own, places):
    wakes = [{"task_id": str(i), "cause": "own_clock" if i < own else "focus"} for i in range(own + places)]
    monkeypatch.setattr(view, "wake_ids", lambda *args: [wake["task_id"] for wake in wakes])
    monkeypatch.setattr(view, "recent_wakes", lambda *args, **kwargs: wakes)
    clock = object.__new__(BackgroundConsciousness)
    clock._drive_root = tmp_path
    monkeypatch.setattr(clock, "status_snapshot", lambda: {"places_brief": []})
    coverage = clock.details_snapshot(True)["recent_wakes_coverage"]
    if own + places < 50:
        assert coverage == "Wakes that reached a model call in the last 48 h"
    elif own and places:
        assert coverage == (f"The latest {own} of its own wakes and {places} wakes in places "
                            "that reached a model call in the last 48 h")
    else:
        assert coverage == "The latest 50 wakes that reached a model call in the last 48 h"


@pytest.mark.parametrize(("day", "words", "offset"), [
    (14, "Jan 14 10:00", 0),
    (15, "10:00", 3),
    (16, "Jan 16 10:00", 0),
])
def test_headlines_date_instants_outside_the_server_local_day(monkeypatch, offset, day, words):
    zone = dt.timezone(dt.timedelta(hours=offset))
    monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda: NOW))
    monkeypatch.setattr(view, "_DISPLAY_ZONE", zone)
    instant = dt.datetime(2027, 1, day, 10, tzinfo=zone).isoformat()
    marked = f"{words} (UTC+0{offset}:00)"
    assert view._clock_of(instant) == marked
    facts = {"next_wake_at": instant, "appointment_at": instant}
    shown = view.describe_consciousness_state(facts, True)
    assert shown["detail"] == (f"Sleeping until {marked}." if day == 16
                               else f"Due since {marked}; the wake-up has not started yet.")
    exhausted = view.describe_consciousness_state({**facts, "allowance_resets_at": instant,
                                                  "last_wake_outcome": "skipped:allowance_exhausted"}, True)
    assert f"next check {'at' if day == 16 else 'due since'} {marked}." in exhausted["detail"]


def test_the_sleeping_sentence_names_the_server_zone_it_prints_in(monkeypatch):
    """A UTC server's 06:30 is not the owner's morning: the sentence names the zone of the time it prints."""
    monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda: NOW))
    for hours, minutes, expected in ((5, 30, "18:30 (UTC+05:30)"), (-4, 0, "09:00 (UTC-04:00)"),
                                     (0, 0, "13:00 (UTC+00:00)")):
        zone = dt.timezone(dt.timedelta(hours=hours, minutes=minutes if hours >= 0 else -minutes))
        monkeypatch.setattr(view, "_DISPLAY_ZONE", zone)
        instant = (dt.datetime.fromtimestamp(NOW, zone) + dt.timedelta(hours=1)).isoformat()
        shown = view.describe_consciousness_state({"next_wake_at": instant, "appointment_at": instant}, True)
        assert shown["detail"] == f"Sleeping until {expected}."


def test_host_date_follows_local_midnight_not_the_utc_day(monkeypatch):
    monkeypatch.setattr(view, "_DISPLAY_ZONE", dt.timezone(dt.timedelta(hours=3)))
    monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda: dt.datetime(2027, 1, 15, 22, tzinfo=dt.timezone.utc).timestamp()))
    assert view._clock_of("2027-01-15T21:30:00Z") == "00:30 (UTC+03:00)"
    assert view._clock_of("2027-01-15T20:30:00Z") == "Jan 15 23:30 (UTC+03:00)"
    assert view._clock_of("") == "?"


def _epoch(text: str) -> float:
    return dt.datetime.fromisoformat(text).timestamp()


@pytest.mark.parametrize(("instant", "zone", "expected"), [
    ("2026-07-15T06:30:00+00:00", "Europe/Berlin", "08:30 (UTC+02:00)"),        # summer time
    ("2026-01-15T06:30:00+00:00", "Europe/Berlin", "07:30 (UTC+01:00)"),        # winter time
    ("2026-01-15T06:30:00+00:00", "Australia/Adelaide", "17:00 (UTC+10:30)"),  # a half-hour zone
    ("2026-07-15T06:30:00+00:00", "Australia/Adelaide", "16:00 (UTC+09:30)"),
])
def test_the_clock_names_the_zone_of_that_instant(monkeypatch, instant, zone, expected):
    monkeypatch.setattr(view, "_DISPLAY_ZONE", ZoneInfo(zone))
    monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda: _epoch(instant)))
    assert view.clock_at(_epoch(instant)) == remote_engines._clock(_epoch(instant)) == expected
    # the same instant through the status formatter carries it once
    assert expected in view._clock_of(instant)
    # A wake can be days away (#5918): an hour of another day names that day.
    monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda: _epoch(instant) - 3 * 86400))
    day = "Jul 15" if "-07-" in instant else "Jan 15"
    assert view.clock_at(_epoch(instant)) == remote_engines._clock(_epoch(instant)) == f"{day} {expected}"


def test_the_start_sentence_carries_the_zoned_clock(monkeypatch):
    monkeypatch.setattr(view, "_DISPLAY_ZONE", ZoneInfo("Europe/Berlin"))
    monkeypatch.setattr(view, "time", SimpleNamespace(time=lambda: _epoch("2026-07-15T05:30:00+00:00")))
    at = view.clock_at(_epoch("2026-07-15T06:30:00+00:00"))
    said = view.on_sentence(at, [], "act")
    assert "next wake at 08:30 (UTC+02:00)." in said
    # the reader is not left with a bare wall-clock time
    assert "next wake at 08:30." not in said
