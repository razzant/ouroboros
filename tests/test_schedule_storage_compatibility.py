"""A bounded cron's trigger discriminant belongs to the schedule file, not its public or live row."""

import datetime as dt
import json

import pytest

from supervisor import queue_schedules, schedule_time
from supervisor.schedule_occurrence import fingerprint
from tests._schedule_inputs import _clock, q as _q

q = _q


def test_schedule_storage_round_trip_preserves_unrelated_data_and_occurrence_basis():
    bounded = {"id": "bounded", "trigger": {"type": "cron", "expr": "*/5 * * * *"},
               "until": "2026-09-27T13:00:00+00:00", "next_run_at": "2026-09-27T12:05:00+00:00"}
    bound = fingerprint(bounded)
    bounded["occurrence"] = {"fingerprint": bound, "token": "run-id", "task_id": "same-work"}
    ordinary = [{"trigger": {"type": "cron", "expr": "*/5 * * * *"}},
                {"trigger": {"type": "cron"}, "until": ""},
                {"trigger": {"type": "once", "run_at": "2026-09-27T12:05:00+00:00"}},
                {"trigger": {"type": "watch"}}, {"trigger": {"type": "future_kind"}}, None]
    source = {"schema_version": 1, "followup_restart": {"control_id": "r"},
              "tasks": [bounded, *ordinary]}
    encoded = schedule_time.encode_schedule_table(source)
    changed, *rest = encoded["tasks"]
    assert changed == {**bounded, "trigger": {**bounded["trigger"], "type": "bounded_cron"}}
    assert changed["occurrence"] is bounded["occurrence"]
    assert bounded["trigger"]["type"] == "cron"
    assert all(written is original for written, original in zip(rest, ordinary, strict=True))
    assert encoded["followup_restart"] is source["followup_restart"]
    assert schedule_time.encode_schedule_table(encoded) is encoded
    decoded = schedule_time.decode_schedule_table(json.loads(json.dumps(encoded)))
    assert decoded == source
    assert fingerprint(decoded["tasks"][0]) == bound
    assert schedule_time.decode_schedule_table(source) is source


@pytest.mark.parametrize("until", [None, "", "bad date"])
def test_damaged_bounded_marker_cannot_become_unlimited(until):
    row = {"id": "bounded", "trigger": {"type": "bounded_cron", "expr": "* * * * *"}, "until": until}
    data = schedule_time.decode_schedule_table({"tasks": [row]})
    [record] = data["tasks"]
    assert record["trigger"]["type"] == "cron"
    assert schedule_time.recurrence_over(record)
    assert schedule_time.encode_schedule_table(data)["tasks"][0]["trigger"]["type"] == "bounded_cron"


def test_schedule_table_readers_decode_every_publication_including_reminder(q, monkeypatch):  # noqa: F811
    from supervisor import schedule_notes

    clock = _clock(monkeypatch)
    now = clock.instant
    bounded = {"id": "bounded", "kind": "notify", "timezone": "UTC", "enabled": True, "source": "owner",
               "followup_relation": {"kind": "independent"},
               "trigger": {"type": "cron", "expr": "*/5 * * * *"}, "notification": {"text": "Water the flowers"},
               "until": (now + dt.timedelta(hours=1)).isoformat(), "next_run_at": now.isoformat()}
    control = {"id": "ordinary", "trigger": {"type": "cron", "expr": "0 1 * * *"}, "enabled": False}
    data = {"schema_version": 1, "tasks": [bounded, control]}
    path = q.root / "state" / "scheduled_tasks.json"

    def assert_storage_and_projection():
        raw = json.loads(path.read_bytes())
        assert raw["tasks"][0]["trigger"]["type"] == "bounded_cron"
        assert raw["tasks"][1] == control
        for read in (queue_schedules.load_schedule_store, queue_schedules.list_scheduled_tasks):
            assert read(q.root) == schedule_time.decode_schedule_table(raw)
            assert fingerprint(read(q.root)["tasks"][0]) == fingerprint(bounded)

    queue_schedules._write_scheduled_tasks(data, q.root)
    assert_storage_and_projection()
    shown = []
    monkeypatch.setattr(schedule_notes, "deliver", lambda notes, root: shown.extend(notes))
    q.queue.check_scheduled_tasks()
    [notice] = shown
    assert notice["text"] == "Water the flowers"
    persisted = queue_schedules.load_schedule_store(q.root)["tasks"][0]
    assert persisted["last_run_at"] == now.isoformat()
    assert persisted["next_run_at"] == (now + dt.timedelta(minutes=5)).isoformat()
    assert_storage_and_projection()
