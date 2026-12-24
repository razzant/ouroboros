"""A recurring schedule's end (``until``): "a status report every five minutes for an hour" stops after the hour.

Driven through the real ``check_scheduled_tasks`` on an isolated table with one settable clock. The end is exclusive
and bounds ADMISSION: no firing point, late catch-up, unstarted claim or note is let through at or after it, while an
occurrence accepted in time is republished and settles as before. A row with no run left becomes history, and only a
changed end lets it run again.
"""
from __future__ import annotations

import datetime as dt
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros.schedule_contract import normalize_until
from ouroboros.task_results import load_task_result, write_task_result
from tests._schedule_inputs import _clock, _events, _gateway, _owner_root, _project, q as _q
from tests.test_schedule_watch import SPEC as WATCH, _change as _watch, _root as _asked, feed as _feed

q, feed = _q, _feed
START = dt.datetime(2026, 9, 27, 12, tzinfo=dt.timezone.utc)  # where ``_clock`` starts
END = START + dt.timedelta(hours=1)


@pytest.fixture
def clock(monkeypatch):
    fake = _clock(monkeypatch)
    start = fake.instant

    def at(minutes=0.0, **more):
        """Move the scheduler's clock to ``minutes`` after 12:00."""
        fake.instant = start + dt.timedelta(minutes=minutes, **more)
        return fake.instant

    return SimpleNamespace(at=at, now=lambda: fake.instant)


def _report(q, schedule_id="report", *, until=END, expr="*/5 * * * *", note=False, **fields):
    body = ({"kind": "notify", "notification": {"text": "Send the status report", "set_at": START.isoformat()}} if note
            else {"task": {"type": "task", "text": "Write the status report", "chat_id": 1,
                           "metadata": {"resource_intent": {"kind": "system_repo"}}}})
    return q.queue.upsert_scheduled_task(
        {"id": schedule_id, "name": "Status report", "enabled": True, "source": "task_followup", "timezone": "UTC",
         "trigger": {"type": "cron", "expr": expr}, **body,
         **({"until": until.isoformat() if isinstance(until, dt.datetime) else until} if until else {}), **fields},
        host_followup={"followup_origin": {"task_id": "t1", "root_task_id": "t1"},
                       "followup_relation": {"kind": "independent", "declared_by": "t1", "revision": "r1"}},
        writer_kind="owner")


def _row(q, schedule_id="report"):
    return next(row for row in q.queue.load_schedule_store(q.root)["tasks"] if row["id"] == schedule_id)


def _store(q, schedule_id="report", **fields):
    """The row as an earlier moment left it, written past the lifecycle's own rules."""
    from supervisor import queue_schedules

    data = q.queue.load_schedule_store(q.root)
    next(row for row in data["tasks"] if row["id"] == schedule_id).update(fields)
    queue_schedules._write_scheduled_tasks(data, q.root)


def _tick(q):
    q.queue.check_scheduled_tasks()
    return [task["metadata"]["schedule_occurrence"]["due_at"] for task in q.pending]


def _run_to_the_end(q):
    """Every queued run is handed to a worker, finishes and leaves the queue; the scheduler observes it."""
    from supervisor import schedule_occurrence as occurrences

    for task in q.pending:
        assert occurrences.record_dispatch_possible(task) is True
        write_task_result(q.root, task["id"], "completed", result="Report written.")
    q.pending.clear()
    q.queue.check_scheduled_tasks()


def _ended(row):
    return (row["enabled"], bool(row.get("completed_at")), row["next_run_at"], "occurrence" in row,
            bool(row.get("hold"))) == (False, True, "", False, False)


def _tools(tmp_path):
    from ouroboros.tools.followup import _handle_schedule_followup, _manage_schedules

    ctx = _owner_root(tmp_path, {"owner_ingress": True})
    ctx.current_chat_id, ctx.is_direct_chat = 1, True

    def create(**fields):
        return _handle_schedule_followup(ctx, **{"relation": "independent", "objective": "Write the status report",
                                                 "cron": "*/5 * * * *", "timezone": "UTC", **fields})

    def manage(action, **fields):
        return json.loads(_manage_schedules(ctx, action=action, **fields))

    return create, manage


def _notes(monkeypatch):
    from supervisor import schedule_notes

    shown = []
    monkeypatch.setattr(schedule_notes, "deliver", lambda notes, root: shown.extend(notes))
    return shown


def _patch(q, **patch):
    return q.queue.patch_scheduled_task("report", patch, reason="the human asked", actor="test", drive_root=q.root)


def _restore(q):
    return q.queue.mutate_scheduled_task("restore", "report", reason="turn it on", actor="test", drive_root=q.root)


# --- the scheduler ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("until", [END.isoformat(), None])
def test_a_report_every_five_minutes_for_an_hour_stops_after_the_hour(q, clock, tmp_path, until):
    create, manage = _tools(tmp_path)
    assert create(**({"until": until} if until else {})).startswith("FOLLOWUP_SCHEDULED")
    [made] = manage("list")["tasks"]
    started = []
    for minutes in range(5, 91, 5):
        clock.at(minutes)
        started += _tick(q)
        _run_to_the_end(q)
    offsets = [round((dt.datetime.fromisoformat(due) - START).total_seconds() / 60) for due in started]
    row = _row(q, made["id"])
    if until is None:  # an endless one goes on exactly as before
        assert offsets == list(range(5, 91, 5))
        assert row["enabled"] is True and not row.get("completed_at") and "until" not in row
        return
    assert offsets == list(range(5, 60, 5)), "13:00 itself is excluded"
    assert _ended(row) and row["until"] == until
    assert row["last_outcome"]["state"] == "completed", "the last accepted run finished as usual"
    assert manage("list")["tasks"][0]["status"] == "consumed"


@pytest.mark.parametrize(("now", "runs"), [
    ({"minutes": 59, "seconds": 59.999}, 1), ({"minutes": 60}, 0), ({"minutes": 60, "seconds": 1}, 0), ({"minutes": 300}, 0)])
@pytest.mark.parametrize("note", [False, True])
def test_one_late_catch_up_runs_before_the_end_and_none_from_it_on(q, clock, monkeypatch, now, runs, note):
    shown = _notes(monkeypatch)
    _report(q, note=note)
    clock.at(**now)  # the program was off since 12:00: eleven points were missed
    due = _tick(q)
    assert (len(shown) if note else len(due)) == runs
    assert q.pending == [] if note else not shown, "a note never starts a task"
    if runs and not note:
        task = q.pending[0]
        assert due == ["2026-09-27T12:05:00+00:00"], "the one overdue occurrence, never a burst"
        assert not task.get("deadline_at") and "until" not in json.dumps(task), "the end is no deadline of a run"
        _run_to_the_end(q)
    assert _ended(_row(q)), "no point is left before the end either way"
    assert not runs or _row(q)["last_run_at"]
    for minutes in (61, 65, 120):
        clock.at(minutes + (300 if now["minutes"] == 300 else 0))
        q.queue.check_scheduled_tasks()
    assert q.pending == [] and len(shown) == (runs if note else 0)


def test_a_point_at_the_end_is_excluded_even_while_the_clock_is_before_it(q, clock):
    _report(q)
    _store(q, next_run_at=END.isoformat())  # nothing eligible is left; the end itself is still ahead
    clock.at(59)
    assert _tick(q) == [] and _ended(_row(q))


@pytest.mark.parametrize("step", ["preparing", "under-the-locks"])
@pytest.mark.parametrize("late", [False, True])
def test_the_end_is_asked_again_when_an_unstarted_claim_is_admitted(q, clock, monkeypatch, step, late):
    from supervisor import queue_schedules, schedule_occurrence as occurrences

    _report(q)
    clock.at(56)
    arrive = {"minutes": 60} if late else {"minutes": 59, "seconds": 59}
    prepared_ids = []
    prepare = occurrences.prepare

    def prepare_task(claimed):
        prepared_ids.append(claimed["occurrence"]["task_id"])
        if step == "preparing":
            clock.at(**arrive)
        return prepare(claimed)

    monkeypatch.setattr(occurrences, "prepare", prepare_task)
    if step == "under-the-locks":
        waits = queue_schedules.own_time_waits

        def own_time_waits(*args, **kwargs):
            if "accepted_own" in kwargs:
                clock.at(**arrive)
            return waits(*args, **kwargs)

        monkeypatch.setattr(queue_schedules, "own_time_waits", own_time_waits)
    started = _tick(q)
    assert len(started) == (0 if late else 1)
    [tid] = prepared_ids
    if late:
        assert "occurrence" not in _row(q) and not load_task_result(q.root, tid, strict=True), "nothing was accepted"
        assert _tick(q) == [] and _ended(_row(q))


@pytest.mark.parametrize("cross_at", ["scheduled_start", "receipt", "in_time"])
def test_first_receipt_checks_the_clock_after_enqueue_and_in_its_transaction(q, clock, monkeypatch, tmp_path, cross_at):
    from ouroboros import store, task_custody
    from supervisor import followup_policy

    folder = tmp_path / "report-project"
    folder.mkdir()
    original = folder / "unrelated.txt"
    original.write_text("keep")
    room = _project(q, folder=folder)
    _report(q, task={"type": "task", "text": "Write a status report", "chat_id": room["chat_id"],
                     "project_id": "proj", "metadata": {"resource_intent": {"kind": "room_default"}}})
    clock.at(59, seconds=59, milliseconds=999)
    starts, receipts, released = [], [], []
    real_start, real_update, real_settle = followup_policy.scheduled_start, store.update_task, task_custody.settle_child_drive

    @contextmanager
    def scheduled_start(root, task):
        with real_start(root, task) as allowed:
            starts.append((task["id"], Path(task["drive_root"])))
            assert allowed and clock.now() < END and not q.pending
            if cross_at == "scheduled_start":
                clock.at(60)
            yield allowed

    def update_task(root, tid, mutate, **kw):
        if kw.get("last_word") is not None and starts and tid == starts[-1][0]:
            def after_merge(current):
                document = mutate(current)
                assert not current and document["schedule_admission"]["dispatch"] == "none"
                assert [task["id"] for task in q.pending] == [tid]
                receipts.append(tid)
                if cross_at == "receipt":
                    assert clock.now() < END
                    clock.at(60)
                return document

            return real_update(root, tid, after_merge, **kw)
        return real_update(root, tid, mutate, **kw)

    def settle(root, tid, drive, **kw):
        assert kw["admission_rollback"] is True and not q.queue._queue_lock._is_owned()
        assert not load_task_result(root, tid, strict=True) and "occurrence" not in _row(q)
        outcome = real_settle(root, tid, drive, **kw)
        released.append((tid, Path(drive), outcome["status"], outcome["reason"]))
        return outcome

    with monkeypatch.context() as patch:
        patch.setattr(followup_policy, "scheduled_start", scheduled_start)
        patch.setattr(store, "update_task", update_task)
        patch.setattr(task_custody, "settle_child_drive", settle)
        started = _tick(q)
    [(tid, drive)] = starts
    assert receipts == [tid]
    assert original.read_text() == "keep"
    if cross_at == "in_time":
        assert len(started) == 1 and not released and drive.is_dir()
        assert load_task_result(q.root, tid, strict=True)["schedule_admission"]["status"] == "accepted"
        return
    assert started == [] and not load_task_result(q.root, tid, strict=True) and not drive.exists()
    assert [entry[:3] for entry in released] == [(tid, drive, "removed")], released
    assert _tick(q) == [] and _ended(_row(q))


@pytest.mark.parametrize("lost", ["queue", "row", "row_then_paused"])
def test_an_occurrence_accepted_in_time_is_republished_after_the_end(q, clock, monkeypatch, lost):
    from supervisor import queue_schedules

    _report(q)
    clock.at(56)
    write, calls = queue_schedules._write_scheduled_tasks, []

    def second_write_fails(data, drive_root=None):
        calls.append(1)
        if len(calls) == 2:  # the admission's own write, after the claim's
            raise OSError("disk")
        return write(data, drive_root)

    with monkeypatch.context() as broken:
        if lost == "queue":  # the receipt and the row are saved, the queue snapshot is not
            broken.setattr(q.queue, "persist_queue_snapshot", lambda reason="": False)
        else:  # the receipt alone is saved: the row still says claimed
            broken.setattr(queue_schedules, "_write_scheduled_tasks", second_write_fails)
        q.queue.check_scheduled_tasks()
    held = _row(q)["occurrence"]
    assert q.pending == [] and held["phase"] == ("admitted" if lost == "queue" else "claimed")
    frozen = load_task_result(q.root, held["task_id"], strict=True)["schedule_admission"]["task"]
    if lost == "row_then_paused":
        assert q.queue.mutate_scheduled_task("disable", "report", reason="pause", actor="test", drive_root=q.root)["ok"]
    clock.at(80)
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    assert task["id"] == held["task_id"] and task["text"] == frozen["text"]
    _run_to_the_end(q)
    row = _row(q)
    assert row["last_task_id"] == held["task_id"]
    if lost == "row_then_paused":
        assert not row["enabled"] and not row.get("completed_at")
        assert _patch(q, until=(END + dt.timedelta(hours=1)).isoformat())["enabled"] is False
    else:
        assert _ended(row)
    q.queue.check_scheduled_tasks()
    assert q.pending == [], "history starts nothing new"


def test_a_claim_held_past_the_end_is_dropped_when_it_comes(q, clock, monkeypatch):
    from supervisor import schedule_occurrence as occurrences, schedule_time

    monkeypatch.setattr("ouroboros.config.get_bg_wakeup_min_sec", lambda: 3600)
    monkeypatch.setattr(occurrences, "prepare", lambda claimed: {
        **claimed, "hold": ("workspace_unusable", "the report's folder is missing")})
    _report(q)
    clock.at(50)
    assert _tick(q) == []
    q.queue.check_scheduled_tasks()  # re-observes its own write, then sleeps
    assert _row(q)["hold"]["retry_after"] == END.isoformat(), "an hour's wait is cut at the end"
    assert not schedule_time.pass_due(q.root, clock.at(50, seconds=5).timestamp())
    assert schedule_time.pass_due(q.root, clock.at(60).timestamp())
    assert _tick(q) == [] and _ended(_row(q))


def test_own_time_off_does_not_carry_a_due_run_past_the_end(q, clock, monkeypatch):
    from supervisor import queue_schedules, schedule_time

    switch = {"off": True}
    monkeypatch.setattr(queue_schedules, "own_time_waits", lambda *args, **kwargs: switch["off"])
    _report(q)
    clock.at(59, seconds=55)
    assert _tick(q) == [] and _row(q)["enabled"] is True and "occurrence" not in _row(q)
    assert not schedule_time.pass_due(q.root, clock.at(59, seconds=59).timestamp())
    assert schedule_time.pass_due(q.root, clock.at(60).timestamp()), "the end wakes the pass by itself"
    assert _tick(q) == [] and _ended(_row(q)), "retired while the switch is still off"
    switch["off"] = False
    clock.at(61)
    assert _tick(q) == []


def test_a_note_is_not_shown_when_the_end_comes_between_selection_and_consumption(q, clock, monkeypatch):
    from supervisor import queue_schedules

    shown, waits = _notes(monkeypatch), queue_schedules.own_time_waits

    def own_time_waits(record, root, reading=None, **kwargs):
        if reading is None:  # the note's own recheck, under its origin's controls
            clock.at(60)
        return waits(record, root, reading, **kwargs)

    _report(q, note=True)
    clock.at(56)
    monkeypatch.setattr(queue_schedules, "own_time_waits", own_time_waits)
    q.queue.check_scheduled_tasks()
    row = _row(q)
    assert shown == [] and _ended(row) and not row.get("last_run_at")


def test_a_finished_note_still_records_that_its_last_showing_landed(q, clock, monkeypatch):
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *args, **kwargs: None)
    _report(q, note=True)
    clock.at(56)
    q.queue.check_scheduled_tasks()
    row = _row(q)
    assert _ended(row) and row["last_run_at"] and row["last_error"] == ""


@pytest.mark.parametrize("until", ["2099-12-31T23:59:59Z", "9999-12-31T23:59:59Z"])
def test_a_distant_paused_end_cannot_lose_an_unrelated_one_shot_note(q, clock, monkeypatch, until):
    from supervisor import schedule_time

    shown = _notes(monkeypatch)
    _report(q, until=until)
    q.queue.mutate_scheduled_task("disable", "report", reason="pause", actor="test", drive_root=q.root)
    q.queue.upsert_scheduled_task({"id": "once", "name": "One reminder", "kind": "notify", "timezone": "UTC",
        "trigger": {"type": "once", "run_at": (START + dt.timedelta(minutes=5)).isoformat()},
        "notification": {"text": "Check the dashboard", "chat_id": 1, "set_at": START.isoformat()}}, writer_kind="owner")
    clock.at(5)
    assert _tick(q) == [] and len(shown) == 1
    assert _row(q, "once")["completed_at"] and not _row(q)["enabled"]
    assert schedule_time.pass_due(q.root, dt.datetime.max.replace(tzinfo=dt.timezone.utc).timestamp())
    assert _tick(q) == [] and len(shown) == 1


@pytest.mark.parametrize("stored", ["after lunch", False, None, 0, [], {}])
def test_an_unreadable_stored_end_stops_the_schedule_and_says_why(q, clock, stored):
    _report(q)
    _store(q, until=stored)
    clock.at(10)
    assert _tick(q) == []
    row = _row(q)
    assert "until must be an ISO 8601 instant" in row["last_error"] and str(stored) in row["last_error"]
    assert row["enabled"] is True and not row.get("completed_at"), "neither endless nor quietly finished"
    assert _patch(q, until=END.isoformat())["status"] == "updated"
    clock.at(15)
    assert _tick(q) == ["2026-09-27T12:15:00+00:00"]


def test_exclusive_end_compares_exact_instants_far_in_the_future():
    from supervisor.schedule_time import recurrence_over

    end = dt.datetime(9999, 1, 1, 13, 0, 0, 2, tzinfo=dt.timezone.utc)
    before = (end - dt.timedelta(microseconds=1)).astimezone(dt.timezone(dt.timedelta(hours=3)))
    row = {"until": end.isoformat(), "trigger": {"type": "cron", "expr": "* * * * *"}}
    assert not recurrence_over(row, before, before)
    assert recurrence_over(row, before, end) and recurrence_over(row, end, before)


def test_pending_discarded_preparation_keeps_the_existing_observation_cadence(q, clock):
    from ouroboros.runtime_limits import BODY_MAINTENANCE_INTERVAL_SEC
    from supervisor.schedule_time import note_pass, pass_due

    table = {"tasks": []}  # the absent schedule file has identity None
    now = clock.now().timestamp()
    next_observation = now + BODY_MAINTENANCE_INTERVAL_SEC
    note_pass(q.root, table, None, 60, clock.now())
    assert not pass_due(q.root, next_observation)
    note_pass(q.root, {**table, "discarded_preparations": {"example": {}}}, None, 60, clock.now())
    assert not pass_due(q.root, next_observation - 1)
    assert pass_due(q.root, next_observation)


def test_a_finished_series_leaves_the_table_only_after_retention(q, clock):
    from ouroboros.retention import get_gc_retention_days

    _report(q)
    _report(q, "paused")
    _report(q, "daily", until=None, expr="0 9 * * *")
    _store(q, "paused", enabled=False)
    _store(q, "daily", enabled=False, completed_at=START.isoformat())  # a legacy mark on a row that has no end
    clock.at(60)
    q.queue.check_scheduled_tasks()
    assert _ended(_row(q))
    days = get_gc_retention_days() * 24 * 60
    clock.at(days)
    q.queue.check_scheduled_tasks()
    assert _row(q)
    assert not _row(q, "paused").get("completed_at")
    clock.at(days + 61)
    q.queue.check_scheduled_tasks()
    assert [row["id"] for row in q.queue.load_schedule_store(q.root)["tasks"]] == ["daily"]


def test_rows_without_an_end_keep_their_claim_fingerprint():
    from supervisor.schedule_occurrence import fingerprint

    row = {"id": "daily", "name": "Status report", "enabled": True, "timezone": "UTC",
           "trigger": {"type": "cron", "expr": "0 9 * * *"}, "task": {"type": "task", "text": "Write the status report"}}
    stored = "46a88d38da15f900"  # the hash already stored on such rows' claims: it must not start to differ
    assert fingerprint(row) == fingerprint({**row, "until": ""}) == stored
    assert fingerprint({**row, "until": END.isoformat()}) != stored


# --- edits ------------------------------------------------------------------------------------------------------

def test_cadence_edit_uses_one_clock_at_the_exclusive_end(q, clock, monkeypatch):
    from supervisor import schedule_time

    before_end = clock.at(56)

    class StepAtEnd(schedule_time.datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            instant = next(samples, END)
            return instant.astimezone(tz) if tz else instant.replace(tzinfo=None)

    trigger = {"type": "cron", "expr": "*/10 * * * *"}  # first future point is the excluded 13:00
    outcomes = []
    for door in ("patch", "post"):
        clock.at(50)
        _report(q, schedule_id=door)
        before = _row(q, door)
        assert before["next_run_at"] == clock.at(55).isoformat()
        samples = iter((before_end,))  # a second read would cross the end
        with monkeypatch.context() as patch:
            patch.setattr(schedule_time.datetime, "datetime", StepAtEnd)
            if door == "patch":
                result = q.queue.patch_scheduled_task(door, {"trigger": trigger}, reason="retime", actor="test",
                                                      drive_root=q.root)["status"]
            else:
                result = _gateway(q.root).post("/api/schedules", json={"id": door, "name": "Status report",
                    "timezone": "UTC", "trigger": trigger}).status_code
        after = _row(q, door)
        outcomes.append((result, after["trigger"], after["next_run_at"], after == before))
    old = {"type": "cron", "expr": "*/5 * * * *"}
    assert outcomes == [(status, old, clock.now().isoformat(), True) for status in ("until_leaves_no_run", 400)]


def _finished(q, clock):
    _report(q)
    clock.at(60)
    q.queue.check_scheduled_tasks()
    assert _ended(_row(q))


@pytest.mark.parametrize(("until", "runs"), [(END + dt.timedelta(hours=1), 5), (None, 18)])
def test_a_later_end_or_none_reopens_a_finished_series_from_its_next_point(q, clock, until, runs):
    _finished(q, clock)
    clock.at(91)
    outcome = _patch(q, until=until.isoformat() if until else "")
    row = _row(q)
    assert outcome["status"] == "updated" and outcome["changed_fields"] == ["until"]
    assert row["enabled"] is True and "completed_at" not in row
    assert row["next_run_at"] == "2026-09-27T13:35:00+00:00", "nothing the old end excluded runs late"
    started = []
    for minutes in range(95, 181, 5):
        clock.at(minutes)
        started += _tick(q)
        _run_to_the_end(q)
    assert len(started) == runs, "14:00 itself is excluded too"


def test_an_unchanged_end_that_has_come_refuses_every_way_back(q, clock):
    _finished(q, clock)
    clock.at(70)
    before = _row(q)
    for refused in (_restore(q), _patch(q, trigger={"type": "cron", "expr": "*/2 * * * *"})):
        assert refused["ok"] is False and refused["changed"] is False and refused["status"] == "consumed_not_rearmed"
        assert "set a later end (until), or none" in refused["detail"]
    assert _patch(q, until=(END - dt.timedelta(minutes=1)).isoformat())["status"] == "until_leaves_no_run"
    assert _row(q) == before
    assert _patch(q, name="Status report, archived")["status"] == "updated"  # history keeps its label editable
    assert _patch(q, timezone="Europe/Berlin")["status"] == "updated"
    assert _ended(_row(q))


def test_a_series_retired_before_the_end_cannot_reopen_by_retiming(q, clock):
    _report(q)
    clock.at(56)
    assert _tick(q)
    _run_to_the_end(q)  # next point is 13:00, so it retires, already at 12:56
    original = _row(q)
    assert _ended(original) and clock.now() < END
    assert _patch(q, trigger={"type": "cron", "expr": "* * * * *"})["status"] == "consumed_not_rearmed"
    assert _patch(q, timezone="Europe/Berlin")["status"] == "updated"
    assert _ended(_row(q)) and _row(q)["completed_at"] == original["completed_at"]
    assert _restore(q)["status"] == "consumed_not_rearmed"


@pytest.mark.parametrize("door", ["disable", "post", "untouched"])
@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize("cadence", ["*/5 * * * *", "*/2 * * * *"])
def test_a_pause_received_after_retirement_survives_an_end_edit(q, clock, tmp_path, door, clear, cadence):
    _report(q)
    clock.at(55)
    assert _tick(q)
    _run_to_the_end(q)
    retired = _row(q)
    assert _ended(retired) and clock.now() < END
    if door == "disable":
        assert q.queue.mutate_scheduled_task("disable", "report", reason="pause", actor="test", drive_root=q.root)["ok"]
    elif door == "post":
        response = _gateway(q.root).post("/api/schedules", json={"id": "report", "name": "Status report", "enabled": False,
            "trigger": {"type": "cron", "expr": "*/5 * * * *"}, "timezone": "UTC"})
        assert response.status_code == 200, response.text
    assert _row(q)["completed_at"] == retired["completed_at"]
    assert ("then enable it" in _restore(q)["detail"]) is (door != "untouched")
    _, manage = _tools(tmp_path)
    result = manage("update", schedule_id="report", reason="retime", cron=cadence,
                    until="never" if clear else (END + dt.timedelta(hours=1)).isoformat())
    assert result["status"] == "updated", result
    edited = _row(q)
    assert edited["trigger"]["expr"] == cadence
    assert edited["enabled"] is (door == "untouched")
    assert not edited.get("completed_at") and edited["last_task_id"] == retired["last_task_id"]
    assert edited["last_outcome"] == retired["last_outcome"]
    clock.at(60)
    assert bool(_tick(q)) is (door == "untouched")


def test_bare_restore_of_finished_related_row_does_not_infer_a_hold_release(q, clock, monkeypatch):
    from supervisor import followup_policy

    _report(q)
    _store(q, followup_relation={"kind": "related", "revision": "test"})
    clock.at(61)
    original = _row(q)
    with monkeypatch.context() as patch:
        patch.setattr(followup_policy, "policy_view", lambda *_args: {"hold": {"hold_id": "inferred"}})
        patch.setattr(followup_policy, "restore_followup", lambda *_a, **_kw: pytest.fail("release was never asked for"))
        refused = _restore(q)
    assert refused["status"] == "consumed_not_rearmed" and not refused["changed"] and _row(q) == original


@pytest.mark.parametrize(("paused", "until"), [(True, ""), (True, "2026-09-27T14:00:00Z"), (False, "")])
def test_http_renewal_with_new_cadence_distinguishes_manual_pause_from_retirement(q, clock, paused, until):
    _finished(q, clock)
    client = _gateway(q.root)
    if paused:
        reply = client.post("/api/schedules/report/action", json={"action": "disable", "reason": "pause"})
        assert reply.json()["ok"], reply.text
    clock.at(61)
    edit = client.post("/api/schedules", json={"id": "report", "name": "Report", "until": until,
        "trigger": {"type": "cron", "expr": "*/2 * * * *"}, "timezone": "UTC"})
    assert edit.status_code == 200, edit.text
    row = _row(q)
    assert row["enabled"] is not paused and not row.get("completed_at")
    assert row["next_run_at"] == (END + dt.timedelta(minutes=2)).isoformat()
    clock.at(62)
    assert bool(_tick(q)) is not paused


def test_restoring_withdrawn_history_observes_a_new_origin_stop_before_cancelling_withdrawal(q, clock):
    from ouroboros.cancel_intents import request_cancel

    _report(q)
    write_task_result(q.root, "t1", "running", root_task_id="t1")
    _store(q, followup_relation={"kind": "related", "revision": "test"})
    assert q.queue.mutate_scheduled_task("delete", "report", reason="gone", actor="test", drive_root=q.root)["ok"]
    clock.at(61)
    stop = request_cancel(q.root, "t1", reason="Explicit Stop", source="http_single", requested_by="owner")
    before = _row(q)
    assert not before.get("followup_hold")
    refused = _restore(q)
    row = _row(q)
    assert refused["status"] == "hold_not_observed" and not refused["ok"]
    assert row["delete_requested_at"] == before["delete_requested_at"] and row["enabled"] is False
    assert row["followup_hold"]["controls"] == {"stop:t1": stop["followup_stop"]["control_id"]}


def test_a_paused_series_past_its_end_is_finished_not_paused(q, clock):
    from supervisor.schedule_view import schedule_lifecycle_status

    _report(q)
    clock.at(20)
    q.queue.mutate_scheduled_task("disable", "report", reason="pause", actor="test", drive_root=q.root)
    assert schedule_lifecycle_status(_row(q)) == "disabled"
    clock.at(61)
    q.queue.check_scheduled_tasks()
    row = _row(q)
    assert not row.get("completed_at") and schedule_lifecycle_status(row) == "consumed"
    refused = _restore(q)
    assert refused["status"] == "consumed_not_rearmed" and refused["changed"] is False
    # A later end keeps the pause its human chose; only their Restore starts it again, from the next point.
    assert _patch(q, until=(END + dt.timedelta(hours=1)).isoformat())["enabled"] is False
    clock.at(62)
    assert _tick(q) == []
    assert _restore(q)["status"] == "updated"
    assert _tick(q) == [] and _row(q)["next_run_at"] == "2026-09-27T13:05:00+00:00"
    clock.at(65)
    assert _tick(q) == ["2026-09-27T13:05:00+00:00"]


def test_restoring_a_withdrawn_series_past_its_end_brings_back_history(q, clock):
    from supervisor.queue_schedules import schedule_activity_projection, schedule_tool_projection

    _report(q)
    q.queue.mutate_scheduled_task("delete", "report", reason="gone", actor="test", drive_root=q.root)
    clock.at(61)
    renamed = _gateway(q.root).post("/api/schedules", json={
        "id": "report", "name": "Old report", "trigger": {"type": "cron", "expr": "*/5 * * * *"}, "timezone": "UTC"})
    assert renamed.status_code == 200 and renamed.json()["schedule"]["enabled"] is False, "an edit restores nothing"
    store = q.queue.load_schedule_store(q.root)
    [activity] = schedule_activity_projection(store)["tasks"]
    [tool] = schedule_tool_projection(store)["tasks"]
    assert activity["withdrawal"]["restorable"] and activity["restorable"] and tool["restorable"]
    assert not activity["active"] and activity["status"] == tool["status"] == "delete_pending"
    outcome = _restore(q)
    row = _row(q)
    assert outcome["status"] == "updated" and "delete_requested_at" not in row and row["enabled"] is False
    assert _tick(q) == []
    store = q.queue.load_schedule_store(q.root)
    assert all(project(store)["tasks"][0]["restorable"] is False
               for project in (schedule_activity_projection, schedule_tool_projection))


@pytest.mark.parametrize(("until", "arrive", "runs"), [
    (START + dt.timedelta(minutes=6), {"minutes": 5, "seconds": 30}, 1),
    (START + dt.timedelta(minutes=6), {"minutes": 6}, 0),
    (END + dt.timedelta(hours=1), {"minutes": 5, "seconds": 30}, 1),
])
def test_an_end_edited_under_an_unstarted_claim_is_the_one_that_counts(q, clock, monkeypatch, until, arrive, runs):
    from supervisor import schedule_occurrence as occurrences

    prepare = occurrences.prepare

    def prepare_then_edit(claimed):
        prepared = prepare(claimed)
        assert _patch(q, until=until.isoformat())["reconsidered_claim"] is True
        clock.at(**arrive)
        return prepared

    _report(q)
    clock.at(5)
    with monkeypatch.context() as patch:
        patch.setattr(occurrences, "prepare", prepare_then_edit)
        assert _tick(q) == [], "the claim was made under the earlier definition"
    assert "occurrence" not in _row(q)
    assert len(_tick(q)) == runs, "its due point is kept, and judged by the new end"
    assert _ended(_row(q)) is (runs == 0)


def test_shortening_a_live_series_keeps_its_overdue_run(q, clock):
    _report(q)
    clock.at(7)  # 12:05 is due and has not started
    assert _patch(q, until=(START + dt.timedelta(minutes=9)).isoformat())["next_run_at"] == "2026-09-27T12:05:00+00:00"
    assert _tick(q) == ["2026-09-27T12:05:00+00:00"]
    refused = _patch(q, until=(START + dt.timedelta(minutes=6)).isoformat())
    assert refused["status"] == "until_leaves_no_run" and "has already come" in refused["detail"]
    assert "disable or delete" in refused["detail"], "the way to stop a schedule at once is named"


@pytest.mark.parametrize(("fields", "status", "words"), [
    ({"until": START.isoformat()}, "until_leaves_no_run", "has already come"),
    ({"until": "2026-09-27T12:05:00+00:00"}, "until_leaves_no_run", "excludes the next run at 2026-09-27T12:05:00+00:00"),
    ({"until": "2026-09-27T13:00:00"}, "invalid_template", "with its UTC offset"),
    ({"until": "2026-09-28"}, "invalid_template", "with its UTC offset"),
    ({"until": 5}, "invalid_template", "with its UTC offset"),
    ({"trigger": {"type": "once", "run_at": "2030-01-01T00:00:00+00:00"}}, "invalid_template", "ends a recurring cron"),
])
def test_a_new_schedule_is_refused_an_end_that_cannot_be_meant(q, clock, fields, status, words):
    from supervisor.queue import ScheduleRefused

    with pytest.raises(ScheduleRefused) as refusal:
        _report(q, **fields)
    assert refusal.value.status == status and words in refusal.value.message
    assert not (q.root / "logs" / "events.jsonl").exists(), "refused before anything is announced"


def test_a_change_of_trigger_kind_drops_the_end(q, clock):
    _report(q)
    trigger = {"type": "once", "run_at": "2026-09-27T18:00:00+00:00"}
    refused = _patch(q, trigger=trigger, until=END.isoformat())
    assert refused["status"] == "invalid_template" and _row(q)["until"] == END.isoformat()
    outcome = _patch(q, trigger=trigger)
    assert outcome["status"] == "updated" and outcome["changed_fields"] == ["trigger", "until"]
    assert "until" not in _row(q)
    clock.at(361)
    assert len(_tick(q)) == 1, "the one-time run is not bounded by the series' old end"


# --- who switched it off ----------------------------------------------------------------------------------------

LATER, SOON = (END + dt.timedelta(hours=1)).isoformat(), (END + dt.timedelta(minutes=10)).isoformat()
SERIES = "*/5 * * * *"
PAUSES = ["before the end", "after it retired", "by a saved form", "from the start", "before it had an end"]


def _post(q, **fields):
    """The Schedules form's save; ``enabled`` is sent only when the test says it."""
    trigger = {"type": "once", "run_at": fields.pop("run_at")} if "run_at" in fields else {
        "type": "cron", "expr": fields.pop("cron", SERIES)}
    return _gateway(q.root).post("/api/schedules", json={"id": "report", "name": "Status report", "timezone": "UTC",
                                                         "trigger": trigger, **fields})


def _save(q, tmp_path, door, **fields):
    if door == "http":
        response = _post(q, **fields)
        assert response.status_code == 200, response.text
    else:
        fields = {**fields, **({"until": "never"} if fields.get("until") == "" else {})}
        answer = _tools(tmp_path)[1]("update", schedule_id="report", reason="the human asked", **fields)
        assert answer["status"] in {"updated", "unchanged"}, answer


def _switched_off(q, clock, how):
    """The report off at 13:01: paused by its human in one of the ways there are, or only retired at its end."""
    def disable():
        assert q.queue.mutate_scheduled_task("disable", "report", reason="pause", actor="test", drive_root=q.root)["ok"]

    _report(q, until=None if how == "before it had an end" else END, enabled=how != "from the start")
    if how in ("retired", "after it retired"):
        clock.at(56)
        assert _tick(q)
        _run_to_the_end(q)
        assert _ended(_row(q))
    if how == "by a saved form":
        assert _post(q, enabled=False).status_code == 200
    elif how not in ("retired", "from the start"):
        disable()
    if how == "before it had an end":
        assert _patch(q, until=END.isoformat())["status"] == "updated"
    clock.at(61)
    assert _row(q)["enabled"] is False


STEPS = {"later-end": [{"until": LATER}], "no-end": [{"until": ""}], "once": [{"run_at": SOON}],
         "once-bounded": [{"run_at": SOON}, {"cron": SERIES, "until": LATER}],
         "no-end-once": [{"until": ""}, {"run_at": SOON}], "once-endless": [{"run_at": SOON}, {"cron": SERIES}]}


@pytest.mark.parametrize("door", ["http", "tool"])
@pytest.mark.parametrize(("how", "steps"), [
    pytest.param(how, steps, id=f"{how}-{name}") for how in ["retired", *PAUSES] for name, steps in STEPS.items()
    if how in ("retired", "before the end", "after it retired") or name == "once-endless"])
def test_only_its_human_lifts_a_pause_and_an_end_alone_is_undone_by_a_new_time(q, clock, tmp_path, how, door, steps):
    _switched_off(q, clock, how)
    runs = how == "retired"
    for step in steps:
        for _save_and_the_same_save_again in range(2):
            _save(q, tmp_path, door, **step)
            row = _row(q)
            assert row["enabled"] is runs and not row.get("completed_at"), step
    _save(q, tmp_path, "tool", name="Renamed report")
    _save(q, tmp_path, "http", **steps[-1])  # the other door reads the same pause
    assert _row(q)["enabled"] is runs
    clock.at(70)
    assert bool(_tick(q)) is runs
    if not runs:
        assert _restore(q)["status"] == "updated"
        assert _row(q)["enabled"] is True and "paused_at_retirement" not in _row(q)
        assert len(_tick(q)) == 1


@pytest.mark.parametrize("step", [{"until": LATER}, {"until": ""}, {"run_at": SOON}])
@pytest.mark.parametrize("how", ["retired", *PAUSES])
def test_the_switch_said_beside_an_edit_decides_and_lasts(q, clock, tmp_path, how, step):
    _switched_off(q, clock, how)
    for said in (False, True):
        _save(q, tmp_path, "http", **step, enabled=said)
        for door in ("http", "tool"):
            _save(q, tmp_path, door, **step)
            assert _row(q)["enabled"] is said


@pytest.mark.parametrize("how", ["retired", *PAUSES])
def test_a_pause_survives_becoming_a_watch_and_coming_back(q, clock, tmp_path, feed, how):
    _switched_off(q, clock, how)
    runs = how == "retired"
    made = _watch(_asked(q), WATCH, "Follow Ann's letters", sid="report")
    assert made["ok"], made
    watch = _row(q)
    assert watch["trigger"]["type"] == "watch" and watch["enabled"] is runs and not watch.get("completed_at")
    form = _gateway(q.root).post("/api/schedules", json={"id": "report", "name": "Letters", "timezone": "UTC",
                                                         "trigger": {**watch["trigger"], "label": "Ann's letters"}})
    assert form.status_code == 200 and _row(q)["enabled"] is runs, form.text
    _store(q, enabled=False, completed_at=clock.now().isoformat())  # its source ended
    for door in ("http", "tool"):
        _save(q, tmp_path, door, cron=SERIES, until=LATER)
        assert _row(q)["enabled"] is runs and not _row(q).get("completed_at")


@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("swept", [False, True])
def test_a_series_past_its_end_is_edited_as_history_before_and_after_the_pass_that_retires_it(q, clock, swept, paused):
    from supervisor.schedule_view import schedule_lifecycle_status

    _report(q)
    if paused:
        q.queue.mutate_scheduled_task("disable", "report", reason="pause", actor="test", drive_root=q.root)
    clock.at(61)
    if swept:
        q.queue.check_scheduled_tasks()
    before = _row(q)
    for refused in (_patch(q, trigger={"type": "cron", "expr": "*/2 * * * *"}), _restore(q)):
        assert refused["status"] == "consumed_not_rearmed" and refused["changed"] is False
        assert ("then enable it" in refused["detail"]) is paused
    for fields in ({}, {"cron": "*/2 * * * *"}, {"until": END.isoformat()}):
        late = _post(q, enabled=True, **fields)
        assert late.status_code == 400 and "set a later end (until), or none" in late.json()["error"]
    assert _row(q) == before
    assert _patch(q, name="Archived")["status"] == _patch(q, timezone="Europe/Berlin")["status"] == "updated"
    for fields in ({"name": "Old report"}, {"cron": "*/2 * * * *"}):
        assert _post(q, **fields).status_code == 200
        assert schedule_lifecycle_status(_row(q)) == "consumed" and _row(q).get("completed_at") == before.get("completed_at")
    assert _tick(q) == [] and _row(q)["enabled"] is False
    assert _patch(q, until=LATER)["enabled"] is not paused


@pytest.mark.parametrize("paused", [False, True])
def test_a_withdrawal_past_the_end_is_not_taken_for_a_pause(q, clock, paused):
    _report(q)
    for action in (["disable"] if paused else []) + ["delete"]:
        assert q.queue.mutate_scheduled_task(action, "report", reason="asked", actor="test", drive_root=q.root)["ok"]
    clock.at(61)
    assert _restore(q)["status"] == "updated"
    assert _row(q)["enabled"] is False and _restore(q)["status"] == "consumed_not_rearmed"
    assert _patch(q, until=LATER)["enabled"] is not paused


@pytest.mark.parametrize("door", ["http", "tool"])
def test_a_schedule_that_never_had_an_end_keeps_its_older_rules(q, clock, tmp_path, door):
    _report(q, until=None, enabled=False)
    assert "paused_at_retirement" not in _row(q)
    _save(q, tmp_path, door, run_at=SOON)
    assert _row(q)["enabled"] is (door == "http"), "a saved form without enabled has always meant on"
    _store(q, enabled=False, completed_at=clock.now().isoformat())
    assert q.queue.mutate_scheduled_task("disable", "report", reason="off", actor="test", drive_root=q.root)["ok"]
    _save(q, tmp_path, door, run_at=LATER)  # a one-shot that fired runs again at its new instant
    assert _row(q)["enabled"] is True and not _row(q).get("completed_at")


def test_until_is_one_absolute_instant_or_nothing():
    assert normalize_until("2026-09-27T16:00:00+03:00") == normalize_until("2026-09-27T13:00:00Z") == END.isoformat()
    assert normalize_until("") == normalize_until(None) == normalize_until("  ") == ""


# --- what the views, tools, HTTP and the CLI say -----------------------------------------------------------------

def test_every_view_says_the_end_or_that_there_is_none(q, clock):
    from supervisor.queue_schedules import schedule_activity_projection, schedule_tool_projection
    from supervisor.schedule_view import digest

    _report(q, timezone="Europe/Moscow")
    _report(q, "daily", until=None, expr="0 9 * * *")
    q.queue.upsert_scheduled_task({"id": "single", "name": "One", "trigger": {
        "type": "once", "run_at": "2030-01-01T00:00:00+00:00"}, "task": {"type": "task", "text": "x"}})
    store = q.queue.load_schedule_store(q.root)
    told = {row["id"]: row.get("until") for row in schedule_tool_projection(store)["tasks"]}
    assert told == {"report": "2026-09-27T16:00:00+03:00", "daily": "never", "single": None}
    published = {row["id"]: row for row in schedule_activity_projection(store)["tasks"]}
    assert published["report"]["until"] == END.isoformat() and "until" not in published["daily"]
    entries = {entry["id"]: entry for entry in digest(store["tasks"], clock.now())["standing"]}
    assert entries["report"]["until"] == "2026-09-27T16:00:00+03:00" and "until" not in entries["daily"]
    clock.at(60)
    q.queue.check_scheduled_tasks()
    store = q.queue.load_schedule_store(q.root)
    [row] = [row for row in schedule_activity_projection(store)["tasks"] if row["id"] == "report"]
    assert (row["status"], row["consumed"], row["retained"], row["active"], row["restorable"]) == (
        "consumed", True, True, False, False)
    after = digest(store["tasks"], clock.now())
    assert [entry["id"] for entry in after["standing"]] == ["daily"] and not after["inactive_standing_count"]


def test_fractional_end_stays_exact_in_model_view_and_utc_in_audit(q, clock):
    from supervisor.queue_schedules import schedule_tool_projection

    end = END.replace(microsecond=125000)
    _report(q, until=end, timezone="Europe/Moscow")
    [row] = schedule_tool_projection(q.queue.load_schedule_store(q.root))["tasks"]
    outcome = [event for event in _events(q.root) if event.get("phase") == "outcome"][-1]
    assert row["until"] == "2026-09-27T16:00:00.125000+03:00"
    assert outcome["after"]["until"] == end.isoformat()


def test_an_expired_own_row_has_no_own_time_observation_before_its_sweep(q, clock, monkeypatch):
    from supervisor import consciousness_carriers, followup_policy

    _report(q)
    monkeypatch.setattr("ouroboros.consciousness_authority.schedule_requires_own_time", lambda row: True)
    observed = []
    monkeypatch.setattr(consciousness_carriers, "observe_own_time", lambda root: observed.append(root) or "saved_on")

    def view():
        return followup_policy.observed_store(q.root, q.queue.load_schedule_store(q.root))["tasks"][0]

    assert view()["own_time_observation"] == "saved_on" and observed == [q.root]
    clock.at(60)
    expired = view()
    assert expired["enabled"] and expired["requires_consciousness"]  # sweeper hasn't picked the row up yet
    assert "own_time_observation" not in expired and observed == [q.root]


def test_a_places_own_listing_says_the_end_and_drops_a_finished_series(q, clock):
    from ouroboros.presence_context import _own_promises_section

    event = {"provider": "demo", "account_id": "a", "actor_id": "u", "conversation_id": "c", "thread_id": "",
             "conversation_key": "demo:a:c", "source_event_id": "e1", "binding_id": "room"}
    task = {"type": "task", "text": "Write the status report", "chat_id": 1,
            "metadata": {"presence": {"binding_id": "room", "event": event}}}
    _report(q, task=task)
    _report(q, "daily", until=None, expr="0 9 * * *", task=task)
    said = _own_promises_section(q.root, {"binding_id": "room", "event": event}, "room")
    assert "cron */5 * * * * (UTC), until 2026-09-27T13:00:00+00:00; next" in said, said
    assert "cron 0 9 * * * (UTC), no end; next" in said
    clock.at(60)
    said = _own_promises_section(q.root, {"binding_id": "room", "event": event}, "room")
    assert "*/5" not in said and "0 9 * * *" in said


def test_the_http_door_sets_keeps_clears_and_refuses_an_end(q, clock):
    client = _gateway(q.root)
    body = {"id": "report", "name": "Status report", "trigger": {"type": "cron", "expr": "*/5 * * * *"}, "timezone": "UTC",
            "task": {"type": "task", "text": "Write the status report"}}

    def post(**fields):
        return client.post("/api/schedules", json={**body, **fields})

    assert post(until="2026-09-27T16:00:00+03:00").json()["schedule"]["until"] == END.isoformat()
    assert post(name="Renamed").json()["schedule"]["until"] == END.isoformat(), "omitted: kept"
    [listed] = client.get("/api/schedules").json()["tasks"]
    assert listed["until"] == END.isoformat() and listed["status"] == "active"
    assert "until" not in post(until="").json()["schedule"], "blank: no end"
    for fields, words in [
        ({"until": "2026-09-27T16:00:00"}, "with its UTC offset"), ({"until": "never"}, "with its UTC offset"),
        ({"until": START.isoformat()}, "has already come"),
        ({"max_runs": 12}, "end it with until"),
        ({"trigger": {**body["trigger"], "max_runs": 12}}, "end it with until"),
        ({"trigger": {**body["trigger"], "until": END.isoformat()}}, "beside trigger and not inside it"),
        ({"trigger": {"type": "once", "run_at": "2030-01-01T00:00:00+00:00"}, "until": END.isoformat()}, "ends a recurring cron"),
    ]:
        answer = post(**fields)
        assert answer.status_code == 400 and words in answer.json()["error"], fields
        assert "until" not in _row(q) and _row(q)["trigger"] == body["trigger"]
    # An edit prepared before the end, sent whole after it, revives nothing.
    stale = post(until=END.isoformat()).json()["schedule"]
    clock.at(60)
    q.queue.check_scheduled_tasks()
    clock.at(61)
    for late in (post(until=stale["until"], enabled=True), post(name="Late rename", enabled=True),
                 post(trigger={"type": "cron", "expr": "* * * * *"}, enabled=True)):
        assert late.status_code == 400 and "set a later end (until), or none" in late.json()["error"]
    assert _ended(_row(q))
    assert post(name="Archived report").json()["schedule"]["name"] == "Archived report"
    assert _ended(_row(q)), "a label edit leaves it history"
    renewed = post(until=(END + dt.timedelta(hours=1)).isoformat()).json()["schedule"]
    assert renewed["enabled"] is True and renewed["next_run_at"] == "2026-09-27T13:05:00+00:00"
    assert "until" not in post(id="plain").json()["schedule"], "endless create"


@pytest.mark.parametrize("notify", [False, True])
def test_the_tools_create_read_and_edit_an_end(q, clock, tmp_path, notify):
    create, manage = _tools(tmp_path)
    receipt = create(until="2026-09-27T16:00:00+03:00", notify=notify)
    assert receipt.startswith("FOLLOWUP_SCHEDULED") and "until 2026-09-27T13:00:00+00:00" in receipt and "no end" not in receipt
    [row] = manage("list")["tasks"]
    sid = row["id"]
    assert row["until"] == END.isoformat() and _row(q, sid)["until"] == END.isoformat()
    assert manage("get", schedule_id=sid)["schedule"]["until"] == END.isoformat()

    def update(**fields):
        return manage("update", schedule_id=sid, reason="the human asked", **fields)

    assert update(name="Report")["schedule"]["until"] == END.isoformat(), "blank or omitted: unchanged"
    cleared = update(until="never")
    assert cleared["changed_fields"] == ["until"] and cleared["schedule"]["until"] == "never" and "until" not in _row(q, sid)
    assert update(until="2026-09-27T14:00:00Z")["schedule"]["until"] == "2026-09-27T14:00:00+00:00"
    receipts = manage("disable", schedule_id=sid, reason="pause")
    assert receipts["schedule"]["until"] == "2026-09-27T14:00:00+00:00"
    clock.at(121)
    refused = manage("restore", schedule_id=sid, reason="go on")
    assert refused["status"] == "consumed_not_rearmed" and refused["changed"] is False


def test_the_creation_receipt_says_when_a_series_has_no_end(q, clock, tmp_path):
    create, manage = _tools(tmp_path)
    for fields in ({}, {"until": ""}, {"until": "never"}):
        receipt = create(**fields)
        assert "with no end (until sets one)" in receipt and "until someone stops it" in receipt
    assert [row["until"] for row in manage("list")["tasks"]] == ["never"] * 3


@pytest.mark.parametrize(("fields", "code"), [
    ({"until": "in an hour"}, "FOLLOWUP_UNTIL_INVALID"), ({"until": "2026-09-27T13:00:00"}, "FOLLOWUP_UNTIL_INVALID"),
    ({"until": "2026-09-27T12:00:00Z"}, "FOLLOWUP_UNTIL_INVALID"), ({"until": "2026-09-27T12:05:00Z"}, "FOLLOWUP_UNTIL_INVALID"),
    ({"until": "2026-09-27T13:00:00Z", "cron": "", "timezone": "", "run_at": "2030-01-01T00:00:00Z"}, "FOLLOWUP_UNTIL_NOT_RECURRING"),
])
def test_the_creation_tool_refuses_an_end_it_cannot_keep(q, clock, tmp_path, fields, code):
    create, manage = _tools(tmp_path)
    refused = create(**fields)
    assert code in refused and "Nothing was scheduled" in refused
    assert manage("list")["tasks"] == []


def test_the_update_tool_refuses_a_bad_end_and_changes_nothing(q, clock, tmp_path):
    from ouroboros.tools.followup import _manage_schedules

    create, manage = _tools(tmp_path)
    create(until="2026-09-27T13:00:00Z")
    [row] = manage("list")["tasks"]
    refused = _manage_schedules(_owner_root(tmp_path, {"owner_ingress": True}), action="update", schedule_id=row["id"],
                                reason="r", until="tomorrow")
    assert "FOLLOWUP_UNTIL_INVALID" in refused and "'never' removes the end" in refused and "Nothing changed" in refused
    assert manage("list")["tasks"] == [row]
