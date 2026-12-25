"""The mind's own schedules wait while its own time is off, and every surface says whose they are (#4204, #4205).

A row positively recorded as the mind's own (a wake or place turn wrote it, declared or not) stays due and unconsumed
while the Consciousness switch is off or a Panic holds, then fires once; my human's rows, cited rows and rows that
record no writer are never held by the scheduler. The views read the same writer fact and switch the scheduler does.
"""

from __future__ import annotations

import json

import pytest

from tests.test_schedule_followup import _followup, _fresh_queue, _own_time, _owner_turn, _rows, _wake_turn

PAST = "2000-01-01T00:00:00+00:00"


@pytest.mark.parametrize("notify", [False, True])
def test_a_wake_written_one_shot_waits_unconsumed_while_off_and_fires_once_on(tmp_path, monkeypatch, notify):
    from supervisor import schedule_notes

    switch, shown = {"on": False}, []
    _own_time(monkeypatch, switch)
    monkeypatch.setattr(schedule_notes, "deliver", lambda notes, root: shown.extend(notes))
    root = tmp_path / "data"
    queue, pending = _fresh_queue(root)
    assert _followup(_wake_turn(tmp_path), notify=notify, run_at=PAST, objective="Look again").startswith(
        "FOLLOWUP_SCHEDULED")
    assert _followup(_owner_turn(tmp_path), notify=notify, run_at=PAST, objective="Theirs").startswith(
        "FOLLOWUP_SCHEDULED")
    own = next(sid for sid, row in _rows(root).items() if (row.get("notification") or row["task"])["text"] == "Look again")
    assert not _rows(root)[own]["writer_origin"].get("own_declared")  # written by a wake, not declared with mine
    for _ in range(2):
        queue.check_scheduled_tasks()
    kept = _rows(root)[own]
    assert kept["enabled"] is True and not kept.get("completed_at") and "occurrence" not in kept
    # my human's row beside it fires while Off, as before
    if notify:
        assert [note["text"] for note in shown] == ["Theirs"]
    else:
        assert [task["metadata"]["work_kind"] for task in pending] == ["owner"]
    switch["on"] = True
    for _ in range(2):
        queue.check_scheduled_tasks()
    fired = _rows(root)[own]
    assert fired["completed_at"] or fired.get("last_run_at")
    if notify:
        assert [note["text"] for note in shown] == ["Theirs", "Look again"]
    else:
        assert [task["metadata"]["work_kind"] for task in pending] == ["owner", "consciousness"]


@pytest.mark.parametrize("keep_last_editor", [True, False])
def test_ambiguous_legacy_notes_are_not_newly_held(tmp_path, monkeypatch, keep_last_editor):
    """Legacy had no distinction between the last editor and the assignment's writer."""
    from ouroboros.tools.followup import _manage_schedules
    from supervisor import queue_schedules, schedule_notes

    shown = []
    _own_time(monkeypatch, {"on": False})
    monkeypatch.setattr(schedule_notes, "deliver", lambda notes, root: shown.extend(notes))
    root = tmp_path / "data"
    queue, _pending = _fresh_queue(root)
    assert _followup(_wake_turn(tmp_path), notify=True, run_at=PAST, objective="Unmarked").startswith(
        "FOLLOWUP_SCHEDULED")
    with queue_schedules.schedule_transaction(root):
        data = queue_schedules.load_schedule_store(root)
        row = data["tasks"][0]
        row.pop("assignment_writer_recorded")
        editor = (row["writer_kind"], row["writer_origin"])
        if not keep_last_editor:
            row.pop("writer_kind")
            row.pop("writer_origin")
        queue_schedules._write_scheduled_tasks(data, root)
    [sid] = _rows(root)
    assert _view(root)[sid]["author"] == "unknown"
    update = json.loads(_manage_schedules(_owner_turn(tmp_path), action="update", schedule_id=sid,
                                         run_at="2000-01-02T00:00:00Z", reason="same assignment"))
    assert update["changed"] and "author_changed" not in update
    updated = _rows(root)[sid]
    assert "assignment_writer_recorded" not in updated
    assert (updated.get("writer_kind"), updated.get("writer_origin")) == (editor if keep_last_editor else (None, None))
    queue.check_scheduled_tasks()
    assert [note["text"] for note in shown] == ["Unmarked"]


def _view(root):
    from supervisor.followup_policy import observed_store
    from supervisor.queue_schedules import load_schedule_store, schedule_activity_projection

    return {row["id"]: row for row in schedule_activity_projection(observed_store(root, load_schedule_store(root)))["tasks"]}


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("notify", [False, True])
def test_owner_controls_own_schedule_then_takes_future_assignment(tmp_path, monkeypatch, legacy, notify):
    from supervisor import queue_schedules, schedule_notes
    from supervisor.consciousness_carriers import autonomous_work_enabled
    from tests.test_consciousness_schedule_gateway import _gateway

    switch, shown = {"on": False}, []
    _own_time(monkeypatch, switch)
    monkeypatch.setattr(schedule_notes, "deliver", lambda notes, root: shown.extend(notes))
    root = tmp_path / "data"
    queue, pending = _fresh_queue(root)
    assert _followup(_wake_turn(tmp_path), notify=notify, run_at=PAST, objective="My study").startswith(
        "FOLLOWUP_SCHEDULED")
    [sid] = _rows(root)
    if legacy:
        with queue_schedules.schedule_transaction(root):
            data = queue_schedules.load_schedule_store(root)
            data["tasks"][0].pop("assignment_writer_recorded")
            queue_schedules._write_scheduled_tasks(data, root)
    author = "unknown" if legacy else "own"
    original = _rows(root)[sid]
    client = _gateway(root)
    url = f"/api/schedules/{sid}/action"
    for action in ("disable", "restore", "delete", "restore"):
        assert client.post(url, json={"action": action, "reason": "Manage the schedule"}).json()["ok"]
        assert _view(root)[sid]["author"] == author
    assert _rows(root)[sid]["writer_origin"] == original["writer_origin"]
    if not notify:
        # The public form's full definition write re-times a task without adopting it.
        response = client.post("/api/schedules", json={**original,
                               "trigger": {"type": "once", "run_at": "2000-01-02T00:00:00Z"}})
        assert response.json()["ok"], response.text
        assert _view(root)[sid]["author"] == author
        old_task = queue_schedules._task_from_schedule(_rows(root)[sid], task_id="comparison")
        assert not autonomous_work_enabled(old_task, root)  # the worker's existing predicate, unchanged

    view = _view(root)[sid]
    assert view["requires_consciousness"] is (not notify or not legacy)
    queue.check_scheduled_tasks()
    if legacy and notify:
        assert [note["text"] for note in shown] == ["My study"]
        assert _rows(root)[sid]["completed_at"]
        return  # old notes had no worker gate and still fire; no future one-shot remains
    before = _rows(root)[sid]
    assert view["own_time_wait"] == "off" and not pending and not shown
    assert not before.get("completed_at") and not before.get("occurrence")
    assert client.post(url, json={"action": "make_owner", "reason": "Make future runs mine",
                                  "expected_assignment_revision": view["assignment_revision"]}).json()["ok"]
    after = _rows(root)[sid]
    for key in ("task", "trigger", "enabled", "followup_relation", "followup_origin", "followup_hold"):
        assert before.get(key) == after.get(key), key
    assert _view(root)[sid]["author"] == "owner" and "own_time_wait" not in _view(root)[sid]
    for _ in range(2):
        queue.check_scheduled_tasks()
    if notify:
        assert [note["text"] for note in shown] == ["My study"]
    else:
        [fired] = pending
        assert fired["metadata"]["work_kind"] == "owner" and autonomous_work_enabled(fired, root)


def test_the_schedules_view_names_the_author_and_the_own_time_wait_from_the_schedulers_facts(tmp_path, monkeypatch):
    from ouroboros.tools.followup import _manage_schedules

    switch = {"on": True}
    _own_time(monkeypatch, switch)
    root = tmp_path / "data"
    assert _followup(_wake_turn(tmp_path), cron="0 9 * * *", objective="Own study").startswith("FOLLOWUP_SCHEDULED")
    assert _followup(_owner_turn(tmp_path), cron="0 9 * * *", objective="Their report").startswith("FOLLOWUP_SCHEDULED")
    own = next(sid for sid, row in _rows(root).items() if row["task"]["text"] == "Own study")
    theirs = next(sid for sid in _rows(root) if sid != own)
    view = _view(root)
    assert (view[own]["author"], view[own]["status"]) == ("own", "active") and "own_time_wait" not in view[own]
    assert (view[theirs]["author"], view[theirs]["status"]) == ("owner", "active")
    switch["on"] = False
    view = _view(root)
    assert (view[own]["status"], view[own]["own_time_wait"], view[own]["active"]) == ("waiting", "off", False)
    assert view[theirs]["status"] == "active" and "own_time_wait" not in view[theirs]
    monkeypatch.setattr("ouroboros.consciousness.panic_blocks_wake", lambda root, **kw: True)
    assert _view(root)[own]["own_time_wait"] == "panic"
    monkeypatch.setattr("ouroboros.consciousness.panic_blocks_wake", lambda root, **kw: False)
    # the owner keeps every lifecycle action; a switched-off own row is simply disabled
    assert json.loads(_manage_schedules(_owner_turn(tmp_path), action="disable", schedule_id=own, reason="r"))["changed"]
    assert _view(root)[own]["status"] == "disabled" and "own_time_wait" not in _view(root)[own]
    # the model's list and the context digest read the same facts
    listed = json.loads(_manage_schedules(_wake_turn(tmp_path), action="list"))["tasks"]
    assert {row["id"]: row["author"] for row in listed} == {own: "own", theirs: "owner"}
    assert json.loads(_manage_schedules(_wake_turn(tmp_path), action="restore", schedule_id=own, reason="r"))["changed"]
    listed = {row["id"]: row for row in json.loads(_manage_schedules(_wake_turn(tmp_path), action="list"))["tasks"]}
    assert (listed[own]["status"], listed[own]["own_time_wait"]) == ("waiting", "off")
    assert listed[own]["requires_consciousness"] is True
    assert listed[theirs]["requires_consciousness"] is False
    from datetime import datetime, timezone

    from supervisor.followup_policy import observed_store
    from supervisor.queue_schedules import load_schedule_store
    from supervisor.schedule_view import digest

    entries = {e["id"]: e for e in digest(observed_store(root, load_schedule_store(root))["tasks"],
                                          datetime.now(timezone.utc))["standing"]}
    assert (entries[own]["status"], entries[own]["waiting_reason"], entries[own]["author"]) == (
        "waiting", "own_time_off", "own")
    assert entries[theirs]["status"] == "active" and "waiting_reason" not in entries[theirs]


@pytest.mark.parametrize("reading", [{}, {"bg_consciousness_enabled": "false"},
                                    {"bg_consciousness_enabled": False, "_state_read": {"quality": "unreadable"}}])
def test_a_missing_malformed_or_unreadable_switch_does_not_claim_on_or_off(tmp_path, monkeypatch, reading):
    from supervisor import state

    _own_time(monkeypatch, {"on": False})
    root = tmp_path / "data"
    assert _followup(_wake_turn(tmp_path), cron="0 9 * * *", objective="Own study").startswith("FOLLOWUP_SCHEDULED")
    [sid] = _rows(root)

    monkeypatch.setattr(state, "load_state", lambda: reading)
    view = _view(root)[sid]
    assert (view["status"], view["own_time_wait"], view["enabled"]) == ("waiting", "unknown", True)

    def unreadable(_root, **_kwargs):
        raise OSError("state unreadable")

    monkeypatch.setattr("ouroboros.consciousness.panic_blocks_wake", unreadable)
    monkeypatch.setattr(state, "load_state", lambda: {"bg_consciousness_enabled": True})
    assert _view(root)[sid]["own_time_wait"] == "unknown"


def test_accepted_legacy_gate_uses_the_frozen_declaration_and_new_claims_keep_their_gate(tmp_path, monkeypatch):
    from ouroboros.consciousness_authority import stamp_scheduled_work
    from supervisor.schedule_occurrence import _accepted_own, claim
    from supervisor.queue_schedules import own_time_waits

    root = tmp_path / "data"
    _own_time(monkeypatch, {"on": False})
    wake = _wake_turn(tmp_path)
    assert _followup(wake, objective="Own study").startswith("FOLLOWUP_SCHEDULED")
    assert _followup(wake, objective="Declared study", mine=True).startswith("FOLLOWUP_SCHEDULED")
    rows = {row["task"]["text"]: row for row in _rows(root).values()}
    implicit, declared = rows["Own study"], rows["Declared study"]
    implicit_task, declared_task = {"metadata": {}}, {"metadata": {}}
    stamp_scheduled_work(implicit_task, implicit, implicit["task"]["metadata"])
    stamp_scheduled_work(declared_task, declared, declared["task"]["metadata"])
    new_claim = claim(implicit, PAST)["occurrence"]
    assert own_time_waits(declared, root, accepted_own=_accepted_own(new_claim, implicit_task))
    assert own_time_waits(declared, root, accepted_own=_accepted_own({}, implicit_task))  # legacy worker gate
    assert own_time_waits(implicit, root, accepted_own=_accepted_own({}, declared_task))


def test_an_unreadable_receipt_cannot_put_a_panic_label_on_a_schedule(tmp_path, monkeypatch):
    from ouroboros import installation_stop
    from supervisor.consciousness_carriers import observe_own_time

    monkeypatch.setattr("ouroboros.server_control.panic_termination_requested", lambda: False)
    monkeypatch.setattr(installation_stop, "panic_input", lambda root: {"inode": 1})
    # A synthetic received-marker identity beside a not-yet-readable state fixture.
    assert installation_stop.installation_panic(tmp_path) is True  # admission still conservatively vetoes
    assert observe_own_time(tmp_path) == "unknown"  # the schedule display gives no active Panic claim


def test_worker_without_live_clock_reports_saved_on_without_vetoing_it(tmp_path, monkeypatch):
    from supervisor import panic_choice
    from supervisor.consciousness_carriers import own_time_enabled, observe_own_time

    switch = {"on": True}
    _own_time(monkeypatch, switch)
    monkeypatch.setenv("OUROBOROS_IN_WORKER", "1")

    def inherited_clock():
        pytest.fail("a worker binding cannot observe the supervisor's live clock")

    monkeypatch.setattr(panic_choice, "bound_clock", inherited_clock)
    assert observe_own_time(tmp_path) == "saved_on"
    assert own_time_enabled(tmp_path) is True  # admission still makes its independent server-side check
    switch["on"] = False
    assert observe_own_time(tmp_path) == "off"
    assert own_time_enabled(tmp_path) is False


def test_worker_schedule_views_keep_saved_on_and_wait_separate(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from ouroboros.tools.followup import _manage_schedules
    from supervisor import state
    from supervisor.followup_policy import observed_store
    from supervisor.schedule_view import digest

    _own_time(monkeypatch, {"on": True})
    monkeypatch.setenv("OUROBOROS_IN_WORKER", "1")
    wake, root = _wake_turn(tmp_path), tmp_path / "data"
    created = _followup(wake, cron="0 9 * * *", objective="Own study")
    live_words = "Consciousness is saved as on; its live state could not be confirmed."
    assert created.startswith("FOLLOWUP_SCHEDULED") and live_words in created
    assert "Future firings wait while Consciousness is off." in created
    [sid] = _rows(root)

    listed = json.loads(_manage_schedules(wake, action="list"))["tasks"][0]
    read = json.loads(_manage_schedules(wake, action="get", schedule_id=sid))["schedule"]
    edited = json.loads(_manage_schedules(wake, action="update", schedule_id=sid,
                                         name="Study plan", reason="Name the plan"))
    assert edited["ok"] and live_words in edited["argument_note"]
    disabled = json.loads(_manage_schedules(wake, action="disable", schedule_id=sid, reason="Pause reminders"))
    assert disabled["schedule"]["requires_consciousness"] is True
    assert "own_time_observation" not in disabled["schedule"]
    restored = json.loads(_manage_schedules(wake, action="restore", schedule_id=sid, reason="Enable reminders"))
    assert restored["ok"] and live_words in restored["note"]
    standing = digest(observed_store(root, {"tasks": list(_rows(root).values())})["tasks"],
                      datetime.now(timezone.utc))["standing"][0]
    for row in (listed, read, edited["schedule"], restored["schedule"], standing):
        assert (row["id"], row["status"], row["own_time_observation"]) == (sid, "active", "saved_on")
        assert row["requires_consciousness"] is True
        assert "own_time_wait" not in row and "waiting_reason" not in row

    monkeypatch.setattr(state, "load_state", lambda: {})
    unreadable = json.loads(_manage_schedules(wake, action="get", schedule_id=sid))["schedule"]
    assert (unreadable["status"], unreadable["own_time_wait"]) == ("waiting", "unknown")
    assert unreadable["requires_consciousness"] is True and "own_time_observation" not in unreadable


@pytest.mark.parametrize("notify", [False, True])
def test_write_receipts_on_distinguish_future_wait_from_legacy_authorship(tmp_path, monkeypatch, notify):
    from ouroboros.tools import followup
    from supervisor import queue_schedules

    future = "Future firings wait while Consciousness is off."
    switch = {"on": True}
    _own_time(monkeypatch, switch)
    root = tmp_path / "data"

    created = _followup(_wake_turn(tmp_path), notify=notify, objective="Own study")
    assert created.startswith("FOLLOWUP_SCHEDULED") and created.endswith(future)
    [sid] = _rows(root)
    owner = _owner_turn(tmp_path)
    retimed = json.loads(followup._manage_schedules(owner, action="update", schedule_id=sid,
                                                   reason="later", run_at="2031-01-01T00:00:00Z"))
    assert retimed["changed"] and retimed["argument_note"] == future
    assert "own_time_wait" not in retimed["schedule"]
    paused = json.loads(followup._manage_schedules(owner, action="disable", schedule_id=sid, reason="pause"))
    assert paused["changed"] and "note" not in paused

    with queue_schedules.schedule_transaction(root):
        data = queue_schedules.load_schedule_store(root)
        row = data["tasks"][0]
        row.pop("assignment_writer_recorded")  # retain the old editor's stamp, not assignment provenance
        queue_schedules._write_scheduled_tasks(data, root)

    # The compact receipt does not reread the definition to recover its dispatch predicate.
    restored = json.loads(followup._manage_schedules(owner, action="restore", schedule_id=sid, reason="back"))
    assert restored["ok"] and restored["changed"] and "requires_own_time" not in restored
    assert restored.get("note") == (None if notify else future)
    assert restored["schedule"]["author"] == "unknown"
    assert restored["schedule"].get("requires_consciousness", False) is (not notify)
    assert _view(root)[sid]["author"] == "unknown"
    assert "own_time_wait" not in _view(root)[sid]
    assert _view(root)[sid]["requires_consciousness"] is (not notify)

    refused = json.loads(followup._manage_schedules(owner, action="restore", schedule_id=sid, reason="old claim",
                                                   expected_hold_id="not-an-observed-hold"))
    assert not refused["ok"] and refused["status"] == "hold_not_observed" and "note" not in refused
    assert "this schedule has no hold" in refused["detail"]
    assert refused["schedule"].get("requires_consciousness", False) is (not notify)


def test_receipts_distinguish_panic_unreadable_switch_and_consumed_firing(tmp_path, monkeypatch):
    from ouroboros.tools.followup import _manage_schedules
    from supervisor import queue_schedules, state

    _own_time(monkeypatch, {"on": True})
    wake = _wake_turn(tmp_path)
    monkeypatch.setattr("ouroboros.consciousness.panic_blocks_wake", lambda root, **kw: True)
    panic = _followup(wake, objective="Study after Panic")
    assert panic.startswith("FOLLOWUP_SCHEDULED") and "waits while Panic holds" in panic
    assert "Consciousness is off;" not in panic and "could not be confirmed" not in panic

    monkeypatch.setattr("ouroboros.consciousness.panic_blocks_wake", lambda root, **kw: False)
    monkeypatch.setattr(state, "load_state", lambda: {})
    unknown = _followup(wake, objective="Study after unreadable switch")
    assert unknown.startswith("FOLLOWUP_SCHEDULED") and "Consciousness could not be confirmed" in unknown
    assert "Consciousness is off;" not in unknown and "waits while Panic holds" not in unknown

    root = tmp_path / "data"
    with queue_schedules.schedule_transaction(root):
        data = queue_schedules.load_schedule_store(root)
        row = next(row for row in data["tasks"] if row["task"]["text"] == "Study after Panic")
        row.update(completed_at=PAST, last_run_at=PAST, last_task_id="old-study")
        sid = row["id"]
        queue_schedules._write_scheduled_tasks(data, root)
    owner = _owner_turn(tmp_path)
    consumed = json.loads(_manage_schedules(owner, action="restore", schedule_id=sid, reason="old one-shot"))
    assert consumed["status"] == "consumed_not_rearmed" and not consumed["changed"] and "note" not in consumed
    assert consumed["schedule"]["last_run_at"] == PAST  # locked audit fact, not a claim about its cached outcome
    assert "outcome" not in consumed["schedule"]
    edited = json.loads(_manage_schedules(owner, action="update", schedule_id=sid, reason="rename", name="History"))
    assert edited["changed"] and "argument_note" not in edited


def test_legacy_task_and_note_share_an_unknown_author_but_differ_on_the_future_off_dependency(tmp_path, monkeypatch):
    """The compact list distinguishes the two Off rules even while both rows are active."""
    from ouroboros.tools.followup import _manage_schedules
    from supervisor import queue_schedules

    _own_time(monkeypatch, {"on": True})
    root = tmp_path / "data"
    _fresh_queue(root)
    assert _followup(_wake_turn(tmp_path), notify=False, run_at=PAST, objective="Old task").startswith(
        "FOLLOWUP_SCHEDULED")
    assert _followup(_wake_turn(tmp_path), notify=True, run_at=PAST, objective="Old note").startswith(
        "FOLLOWUP_SCHEDULED")
    with queue_schedules.schedule_transaction(root):
        data = queue_schedules.load_schedule_store(root)
        for row in data["tasks"]:
            row.pop("assignment_writer_recorded")  # legacy: no recorded assignment writer
        queue_schedules._write_scheduled_tasks(data, root)
    rows = _rows(root)
    task_id = next(sid for sid, row in rows.items()
                   if (row.get("notification") or row["task"])["text"] == "Old task")
    note_id = next(sid for sid, row in rows.items()
                   if (row.get("notification") or row["task"])["text"] == "Old note")
    listed = {row["id"]: row for row in
              json.loads(_manage_schedules(_wake_turn(tmp_path), action="list"))["tasks"]}
    assert listed[task_id]["author"] == listed[note_id]["author"] == "unknown"
    assert "own_time_wait" not in listed[task_id]
    assert "own_time_wait" not in listed[note_id]
    assert listed[task_id]["requires_consciousness"] is True
    assert listed[note_id]["requires_consciousness"] is False
    import datetime

    from supervisor.followup_policy import observed_store
    from supervisor.schedule_view import digest

    facts = digest(observed_store(root, queue_schedules.load_schedule_store(root))["tasks"],
                   datetime.datetime.now(datetime.timezone.utc))["one_shots"]
    by_id = {row["id"]: row for row in facts}
    assert by_id[task_id]["requires_consciousness"] is True and "waiting_reason" not in by_id[task_id]
    assert "requires_consciousness" not in by_id[note_id]


def test_public_definition_edit_keeps_legacy_execution_provenance(tmp_path, monkeypatch):
    from supervisor import queue_schedules
    from supervisor.consciousness_carriers import autonomous_work_enabled
    from tests.test_consciousness_schedule_gateway import _gateway

    _own_time(monkeypatch, {"on": False})
    root = tmp_path / "data"
    queue, pending = _fresh_queue(root)
    wake = _wake_turn(tmp_path)
    assert _followup(wake, run_at=PAST, objective="Old task").startswith("FOLLOWUP_SCHEDULED")
    with queue_schedules.schedule_transaction(root):
        data = queue_schedules.load_schedule_store(root)
        [row] = data["tasks"]
        row["task"]["metadata"].update(initiator="consciousness", usage_category="consciousness_task",
                                        consciousness_autonomy="observe")
        for key in ("writer_origin", "writer_kind", "assignment_writer_recorded"):
            row.pop(key)
        queue_schedules._write_scheduled_tasks(data, root)
    client = _gateway(root)
    payload = {"id": row["id"], "name": "Renamed", "trigger": row["trigger"], "task": {"text": "Old task"}}
    assert client.post("/api/schedules", json=payload).json()["ok"]
    updated = _rows(root)[row["id"]]
    assert updated.get("writer_origin") is None and _view(root)[row["id"]]["author"] == "unknown"
    fired = queue_schedules._task_from_schedule(updated)
    assert fired["metadata"]["consciousness_autonomy"] == "observe"
    assert fired["metadata"]["usage_category"] == "consciousness_task" and not autonomous_work_enabled(fired, root)
    queue.check_scheduled_tasks()
    assert pending == [] and _view(root)[row["id"]]["own_time_wait"] == "off"


@pytest.mark.parametrize("notify", [False, True])
def test_taking_assignment_uses_the_observed_definition(tmp_path, monkeypatch, notify):
    from ouroboros.tools.followup import _update_schedule
    from tests.test_consciousness_schedule_gateway import _gateway

    _own_time(monkeypatch, {"on": False})
    root = tmp_path / "data"
    _fresh_queue(root)
    wake = _wake_turn(tmp_path)
    assert _followup(wake, notify=notify, run_at="2099-01-01T12:00:00Z", objective="First").startswith("FOLLOWUP_SCHEDULED")
    [sid] = _rows(root)
    client = _gateway(root)
    [visible] = client.get("/api/schedules").json()["tasks"]
    url = f"/api/schedules/{sid}/action"
    action = {"action": "make_owner", "reason": "I took over that assignment"}
    assert json.loads(_update_schedule(wake, root, sid, "Refine", {"objective": "Second"}))["changed"]
    edited = _rows(root)[sid]
    for revision in ("", visible["assignment_revision"]):
        result = client.post(url, json={**action, "expected_assignment_revision": revision}).json()
        assert not result["changed"] and result["status"] == "assignment_changed"
        assert _rows(root)[sid] == edited
    current = _view(root)[sid]
    result = client.post(url, json={**action, "expected_assignment_revision": current["assignment_revision"]}).json()
    assert result["ok"] and _view(root)[sid]["author"] == "owner"
