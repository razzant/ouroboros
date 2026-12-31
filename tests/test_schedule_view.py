"""Shared schedule projections read host facts; they never invent liveness."""
import copy
import datetime
import json

import pytest

from supervisor.queue_schedules import schedule_activity_projection, schedule_tool_projection
from supervisor.schedule_view import cadence_words, decorate, digest

NOW = datetime.datetime(2026, 10, 21, 12, tzinfo=datetime.timezone.utc)


def row(sid="s1", **kw):
    return {"id": sid, "name": "My promise", "trigger": {"type": "once", "run_at": "2099-01-01T00:00:00+00:00"},
            "task": {"text": "Check the report\nDetails", "chat_id": 42, "project_id": "project"}, **kw}


@pytest.mark.parametrize("name,expected", [
    ("Follow-up of task abc", "Check the report"), ("My report check", "My report check"), ("Follow-up of task abc extra", "Follow-up of task abc extra"),
])
def test_only_legacy_generated_names_are_displayed_as_the_objective(name, expected):
    original = row(name=name)
    before = copy.deepcopy(original)
    view = decorate(original, NOW)
    assert view["display_name"] == expected and view["name"] == name
    assert original == before
    # A blank zone stays blank for consumers that name it (Activity: the server zone).
    assert view["kind"] == "task" and view["timezone"] == ""
    assert view["destination"] == {"chat_id": 42, "project_id": "project"}
    assert "outcome" not in view and "previous_run_open" not in view


def test_note_name_uses_written_words_and_preserves_owner_names():
    note = row(name="Reminder of task abc", kind="notify", notification={"text": "n" * 120 + "\nMore"})
    # The owner surface gets the whole first line (its CSS clamps it); the model's page stays bounded.
    assert decorate(note, NOW)["display_name"] == "n" * 120
    assert schedule_activity_projection({"tasks": [note]})["tasks"][0]["display_name"] == "n" * 120
    assert schedule_tool_projection({"tasks": [note]})["tasks"][0]["display_name"] == "n" * 95 + "…"
    assert decorate(note, NOW)["kind"] == "note"
    assert decorate({**note, "name": ""}, NOW)["display_name"] == "n" * 120
    note["name"] = "Owner's name"
    assert decorate(note, NOW)["display_name"] == "Owner's name"


def test_a_generated_name_is_the_first_line_that_says_something_in_plain_words():
    blank_first = row(name="Follow-up of task abc", task={"text": "\n  \n**Buy** milk\nlater", "chat_id": 42})
    assert decorate(blank_first, NOW)["display_name"] == "Buy milk"
    # An authored name stays as written, markdown and all; only the request's own line is projected.
    assert decorate({**blank_first, "name": "**Mine**"}, NOW)["display_name"] == "**Mine**"


@pytest.mark.parametrize("expr,words", [
    ("0 9 * * *", "Daily at 09:00"), ("30 9,21 * * *", "Daily at 09:30 and 21:30"),
    ("0 11,15,19 * * *", "Daily at 11:00, 15:00 and 19:00"), ("0 11 * * 0", "Every Sunday at 11:00"),
    ("0 11 * * 3,7", "Every Wednesday and Sunday at 11:00"), ("*/15 * * * *", "Every 15 minutes"),
    ("15 */2 * * *", "Every 2 hours at :15"), ("0 */6 * * *", "Every 6 hours"), ("0 * * * *", "Every hour"),
    ("0 9 1 * *", ""), ("0 9 * * 1-5", ""), ("0 25 * * *", ""), ("*/1 * * * *", ""), ("@daily", ""), ("", ""),
    ("*/45 * * * *", ""), ("*/90 * * * *", ""), ("0 */5 * * *", ""), ("0 */7 * * *", ""),
])
def test_cadence_is_said_in_words_only_for_shapes_it_can_say_whole(expr, words):
    assert cadence_words(expr) == words
    view = decorate(row(trigger={"type": "cron", "expr": expr}), NOW)
    assert view.get("cadence", "") == words
    assert "cadence" not in decorate(row(), NOW), "a one-shot has a moment, not a cadence"


@pytest.mark.parametrize("matching", [True, False])
def test_cache_and_liveness_facts_are_distinct(matching):
    saved = {"task_id": "last" if matching else "older", "state": "completed", "quiet": True, "line": ""}
    original = row(last_task_id="last", last_outcome=saved)
    projected = decorate(original, NOW)
    assert projected["outcome"] == (saved if matching else {"task_id": "last", "state": "pending_observation"})
    assert "previous_run_open" not in projected
    original["previous_run_open"] = {"task_id": "last", "since": "earlier"}
    assert decorate(original, NOW)["previous_run_open"] == original["previous_run_open"]


@pytest.mark.parametrize("facts,expected", [
    ({}, None), ({"last_task_id": "last"}, None),
    ({"last_task_id": "last", "last_outcome": {"task_id": "older", "state": "completed"}}, None),
    ({"last_task_id": "last", "last_outcome": {"task_id": "last", "state": "completed"}}, False),
    ({"occurrence": {"phase": "claimed"}}, True),
])
def test_withdrawal_reports_only_known_work_facts(facts, expected):
    original = row(delete_requested_at="then", delete_requested_by="owner", delete_reason="finished", **facts)
    view = decorate(original, NOW)
    assert view["withdrawal"] == {"at": "then", "by": "owner", "reason": "finished",
                                  "work_in_flight": expected, "restorable": True}
    held = {**original, "followup_hold": {"hold_id": "h-1", "reason": "origin_stopped"}}
    assert decorate(held, NOW)["withdrawal"]["restorable"] is False  # only the exact release applies
    original["completed_at"] = "done"
    assert decorate(original, NOW)["withdrawal"]["restorable"] is False
    original.pop("delete_requested_at")
    assert "withdrawal" not in decorate(original, NOW)


def test_live_one_time_rows_stand_nearest_first_and_rows_that_start_nothing_are_only_counted():
    """What starts by itself and what is owed is named, whatever its age and number; a row switched off or withdrawn
    that owes nothing is a count beside the reader and never takes the place of a live promise."""
    dead = [row(f"dead-{n}", enabled=False, trigger={"type": "once", "run_at": "2026-09-26T06:00:00+00:00"})
            for n in range(9)]
    later = [row(f"day-{n:02}", trigger={"type": "once", "run_at": f"2026-11-{n:02}T09:00:00+03:00"}) for n in range(30, 0, -1)]
    rows = [*dead, row("failed", enabled=False, last_error="Scheduled task was not queued."),
            row("held", hold={"reason": "capacity", "detail": "Busy"}), row("waiting", followup_wait="origin_unavailable"),
            _cron("active"), _cron("paused", enabled=False), _cron("withdrawn", delete_requested_at="then"),
            row("taken-back", delete_requested_at="then"), row("history", completed_at="done", enabled=False),
            row("off-unreadable", enabled=False, trigger={"type": "once", "run_at": "someday"}),
            row("paused-ahead", enabled=False, trigger={"type": "once", "run_at": "2026-10-22T09:00:00+00:00"}),
            row("unreadable", trigger={"type": "once", "run_at": "someday"}), *later,
            row("naive", trigger={"type": "once", "run_at": "2026-11-02T06:00:00"}, timezone="Asia/Tokyo")]
    view = digest(rows, NOW)
    assert list(view) == ["standing", "one_shots", "attention", "switched_off_count", "pointer"]
    assert [entry["id"] for entry in view["standing"]] == ["active"]
    # Nearest first in each row's own zone: 06:00 of 2 November in Tokyo comes before 09:00 of it in Moscow.
    assert [entry["id"] for entry in view["one_shots"]] == ["paused-ahead", "day-01", "naive",
                                                            *(f"day-{n:02}" for n in range(2, 31)), "unreadable"]
    assert view["one_shots"][0]["status"] == "disabled", "switched off before its moment, it still stands and says so"
    assert [entry["id"] for entry in view["attention"]] == ["failed", "held", "waiting"]
    assert view["attention"][1]["waiting_reason"] == "capacity"
    assert view["switched_off_count"] == 9 + 4 and view["pointer"] == "manage_schedules(action='list')"
    assert "dead-" not in json.dumps(view) and "Check the report" not in json.dumps(view)


def test_a_held_occurrence_says_since_when_and_why():
    """A row whose due occurrence cannot start (``hold``) is owed work: its entry carries the hold's ``since`` and its
    whole detail (``held_since``, ``held_detail``), never ``retry_after``, which moves every pass."""
    why = "this schedule does not record which folder it runs in; " + "x" * 300
    hold = {"reason": "resource_intent_unknown", "detail": why, "since": "2026-10-01T08:00:00+00:00",
            "retry_after": "2026-10-21T12:01:00+00:00"}
    held = row("held", hold=dict(hold), occurrence={"phase": "claimed", "task_id": "t", "due_at": "then"})
    view = digest([held, row("waiting", followup_wait="origin_unavailable")], NOW)
    assert [entry["id"] for entry in view["attention"]] == ["held", "waiting"] and not view["one_shots"]
    entry = view["attention"][0]
    assert entry["waiting_reason"] == "resource_intent_unknown" and entry["held_since"] == hold["since"]
    assert entry["held_detail"] == why  # whole: a cut would need a mark and a reader
    assert "retry_after" not in json.dumps(view) and hold["retry_after"] not in json.dumps(view)
    # A standing row's held occurrence says the same; a row with nothing held carries neither.
    standing = digest([row("cron", trigger={"type": "cron", "expr": "0 9 * * *"}, hold=dict(hold))], NOW)["standing"][0]
    assert (standing["held_since"], standing["held_detail"]) == (hold["since"], why)
    assert not {"held_since", "held_detail"} & set(view["attention"][-1])


def _cron(sid, **kw):
    return row(sid, trigger={"type": "cron", "expr": "0 9 * * *"}, timezone="Europe/Moscow", **kw)


def test_every_enabled_standing_row_stands_with_its_last_run_and_only_that_runs_outcome():
    """Every enabled standing row stands, its last run printed with its offset in the schedule's own zone; the cached
    outcome only when it is that run's, else pending observation; never ran when no run is recorded."""
    done = {"task_id": "run-0", "state": "completed", "quiet": True, "line": "Private"}
    rows = [_cron(f"cron-{n}", last_run_at="2026-11-20T06:00:00.123456+00:00", last_task_id=f"run-{n}",
                  last_outcome={**done, "task_id": "run-0"}) for n in range(10)]
    rows += [_cron("naive", last_run_at="2026-11-20T09:00:00", last_task_id="mine", last_outcome={**done, "task_id": "mine"}),
             _cron("fresh"), _cron("note", kind="notify", notification={"text": "Note"}, last_run_at="2026-11-20T06:00:00+00:00")]
    rows += [row(f"once-{n}") for n in range(9)]
    view = digest(rows, NOW)
    standing = {entry["id"]: entry for entry in view["standing"]}
    assert list(standing) == [*(f"cron-{n}" for n in range(10)), "naive", "fresh", "note"]
    assert standing["cron-0"]["last_run_at"] == "2026-11-20T09:00:00+03:00"
    assert standing["cron-0"]["outcome"] == {"state": "completed", "quiet": True}
    assert all(standing[f"cron-{n}"]["outcome"] == {"state": "pending_observation"} for n in range(1, 10))
    assert standing["naive"]["last_run_at"] == "2026-11-20T09:00:00+03:00"  # a stored zone-less instant: the row's zone
    assert standing["fresh"]["outcome"] == {"state": "never_ran"} and "last_run_at" not in standing["fresh"]
    assert "outcome" not in standing["note"] and standing["note"]["last_run_at"] == "2026-11-20T09:00:00+03:00"
    assert len(view["one_shots"]) == 9 and view["switched_off_count"] == 0
    assert "never_ran" not in json.dumps(view["one_shots"]) and "Private" not in json.dumps(view)


@pytest.mark.parametrize("fact", [
    {"last_error": "bad time"}, {"followup_hold": {"hold_id": "h-1", "reason": "origin_stopped"}},
    {"hold": {"reason": "capacity"}}, {"followup_wait": "origin_unavailable"},
    {"previous_run_open": {"task_id": "last", "since": "then"}},
    {"occurrence": {"phase": "admitted", "task_id": "run", "due_at": "then", "token": "t"}},
    # Its occurrence settled, its run still going: the last run's outcome is not yet observed.
    {"last_task_id": "run", "last_outcome": {"task_id": "earlier", "state": "completed"}},
])
def test_a_switched_off_standing_row_with_an_outstanding_effect_stands_under_attention(fact):
    paused, withdrawn = _cron("paused", enabled=False, **fact), _cron("gone", enabled=False, delete_requested_at="then", **fact)
    view = digest([paused, withdrawn, _cron("idle", enabled=False)], NOW)
    # Its withdrawal settled the old error, hold or wait; only a run still going keeps a withdrawn row in view.
    runs = bool({"previous_run_open", "occurrence", "last_task_id"} & set(fact))
    assert [entry["id"] for entry in view["attention"]] == ["paused", *["gone"] * runs] and not view["standing"]
    assert view["switched_off_count"] == 2 - runs  # the one with nothing outstanding, and a settled withdrawal
    if "occurrence" in fact:
        assert view["attention"][0]["occurrence"] == {"phase": "admitted", "task_id": "run", "due_at": "then"}
    if "last_task_id" in fact:
        assert view["attention"][0]["outcome"] == {"state": "pending_observation"}
        observed = _cron("seen", enabled=False, last_task_id="run", last_outcome={"task_id": "run", "state": "failed"})
        assert digest([observed], NOW)["switched_off_count"] == 1, "its last run observed: nothing in flight"
    # A live one-shot stays among the live ones while only its run is in flight; switched off, it is attention too.
    group = "one_shots" if "occurrence" in fact or "last_task_id" in fact else "attention"
    assert [entry["id"] for entry in digest([row("once", **fact)], NOW)[group]] == ["once"]
    assert [entry["id"] for entry in digest([row("once", enabled=False, **fact)], NOW)["attention"]] == ["once"]
    for off in ({"delete_requested_at": "then"}, {"delete_requested_at": "then", "completed_at": "done"}):
        assert [entry["id"] for entry in digest([row("once", **off, **fact)], NOW).get("attention", [])] == ["once"] * runs


def test_nothing_to_show_is_no_digest():
    assert digest([], NOW) == {}
    assert digest([row("history", completed_at="done", enabled=False), "not a row"], NOW) == {}
    switched_off = digest([_cron("idle", enabled=False)], NOW)
    assert switched_off == {"standing": [], "one_shots": [], "attention": [], "switched_off_count": 1,
                            "pointer": "manage_schedules(action='list')"}


@pytest.mark.parametrize("at,enabled,marked", [
    ("2000-01-01T00:00:00+00:00", False, True), ("2099-01-01T00:00:00+00:00", False, False),
    ("2000-01-01T00:00:00+00:00", True, False),
])
def test_paused_past_due_one_shot_is_marked(at, enabled, marked):
    raw = row(enabled=enabled, trigger={"type": "once", "run_at": at})
    entry = digest([{**raw, "last_error": "not queued"}], NOW)["attention"][0]
    assert ("time_passed_on" in entry) is marked
    # Activity groups the same fact the model reads.
    assert ("time_passed_on" in decorate(raw, NOW)) is marked
    assert "time_passed_on" not in decorate({**raw, "completed_at": "done"}, NOW)


def test_attention_includes_wait_errors_unconfirmed_notes_and_previous_runs():
    rows = [row("wait", followup_wait="origin_unavailable"), row("error", last_error="bad time"),
            row("note", kind="notify", completed_at="done", last_error="delivery not confirmed"),
            row("open", previous_run_open={"task_id": "last", "since": "then"}, last_task_id="last"),
            row("quiet", hold={"reason": "capacity"}, last_task_id="last",
                last_outcome={"task_id": "last", "state": "completed", "quiet": True, "line": "Private"})]
    entries = digest(rows, NOW)["attention"]
    assert [entry["id"] for entry in entries] == ["wait", "error", "note", "open", "quiet"]
    assert entries[3]["outcome"] == {"state": "pending_observation"} and entries[3]["previous_run_open"]
    assert entries[4]["outcome"] == {"state": "completed", "quiet": True}
    assert "Private" not in json.dumps(entries)


def test_tool_and_activity_share_facts_and_bound_after_decoration():
    raw = row(name="Reminder of task abc", kind="notify", notification={"text": "Remember"},
              hold={"reason": "wait", "detail": "Detail"}, followup_wait="origin_unavailable")
    activity = schedule_activity_projection({"tasks": [raw]})["tasks"][0]
    tool = schedule_tool_projection({"tasks": [raw]})["tasks"][0]
    for key in ("display_name", "kind", "timezone", "destination", "waiting_detail"):
        assert activity[key] == tool[key]
    assert tool["objective_preview"] == "Remember"
    assert tool["waiting_detail"] == {"reason": "wait", "detail": "Detail", "followup_wait": "origin_unavailable"}
    large = row(destination={}, last_task_id="last", last_outcome={"task_id": "last", "state": "completed", "report_only": False, "line": "x" * 1800})
    page = schedule_tool_projection({"tasks": [large, large]}, result_limit=5000)
    assert len(page["tasks"]) == 1 and page["next_offset"] == 1
    assert len(json.dumps(page, ensure_ascii=False, separators=(",", ":"))) <= 4000


@pytest.mark.parametrize("consumed", [True, False])
def test_withdrawal_restore_labels_do_not_promise_to_rearm_consumed_history(consumed):
    raw = row(delete_requested_at="then", enabled=False, **({"completed_at": "done"} if consumed else {}))
    for projection in (schedule_activity_projection, schedule_tool_projection):
        view = projection({"tasks": [raw]})["tasks"][0]
        assert view["restorable"] is not consumed and view["withdrawal"]["restorable"] is not consumed
        assert view["status"] == "delete_pending" and view["retained"]


def test_public_views_never_carry_the_private_cleanup_addresses(tmp_path):
    """The table's discarded preparations are the host's rollback debt: no view shows them or changes shape for them."""
    from types import SimpleNamespace

    from ouroboros.gateway.schedules import _schedules_list
    from supervisor.queue_schedules import _write_scheduled_tasks, load_schedule_store

    tid, token = "a1" * 8, "b2" * 8
    plain = {"schema_version": 1, "tasks": [row(enabled=False)]}
    owed = {**copy.deepcopy(plain), "discarded_preparations": {tid: token}}

    def listed(store):
        _write_scheduled_tasks(copy.deepcopy(store), tmp_path)
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(drive_root=tmp_path)))
        response = _schedules_list(request)
        assert response.status_code == 200
        return json.loads(response.body)

    for view in (schedule_activity_projection, schedule_tool_projection, listed):
        shown = view(owed)
        assert shown.keys() == view(plain).keys() and {"schema_version", "tasks"} <= shown.keys()
        assert shown["tasks"] == view(plain)["tasks"] and len(shown["tasks"]) == 1
        assert not any(private in json.dumps(shown) for private in ("discarded_preparations", tid, token))
    listed(owed)
    assert load_schedule_store(tmp_path)["discarded_preparations"] == {tid: token}, "the table keeps its debt"
