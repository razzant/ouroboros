"""Notes (``kind: "notify"`` rows): the mind's own words, shown to the owner at their time.

The scheduler tick consumes a due note in its one table write and, after the lock,
``supervisor/schedule_notes.py`` puts the words in the owner's chat as one signed
``reminder`` System row through the existing ``send_with_budget`` seam: no model
call, no task. These tests pin the accepted contract (DESIGN "Chat authorship and
System rows"): consumed before shown, shown once, visible in history and in the next
turn's context, both times after downtime, and never a model task.
"""

from __future__ import annotations

from tests import _dialogue as dialogue_test

import asyncio
import json
import types

import pytest

ONCE_PAST = {"type": "once", "run_at": "2000-01-01T00:00:00+00:00"}


@pytest.fixture
def host(tmp_path, monkeypatch):
    """The real scheduler tick, message bus and durable chat log on a temp root."""
    from supervisor import message_bus, queue

    frames, published = [], []
    bridge = message_bus.LocalChatBridge({})
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 7})
    monkeypatch.setattr(message_bus, "publish_event", lambda topic, data: published.append((topic, data)))
    queue.init(tmp_path)
    pending: list = []
    queue.init_queue_refs(pending, {}, {"value": 0})
    return types.SimpleNamespace(root=tmp_path, queue=queue, pending=pending, frames=frames, published=published)


def _note(queue, schedule_id="note-1", *, text="Call mother", trigger=None, source="task_followup", **extra):
    record = {"id": schedule_id, "name": "Reminder of task t1", "description": text, "kind": "notify",
              "source": source, "enabled": True, "timezone": "", "trigger": trigger or dict(ONCE_PAST),
              "notification": {"text": text, "set_at": "1999-12-31T22:00:00+00:00"}, **extra}
    relation = {"kind": "independent", "declared_by": "t1", "revision": "r1"}
    return queue.upsert_scheduled_task(
        record, host_followup={"followup_origin": {"task_id": "t1", "root_task_id": "t1"}, "followup_relation": relation})


def _chat_rows(root):
    path = root / "logs" / "chat.jsonl"
    return dialogue_test.log_rows(path)


def _row(queue, root, schedule_id="note-1"):
    return next(r for r in queue.list_scheduled_tasks(root)["tasks"] if r["id"] == schedule_id)


def _sweep_clock(monkeypatch, initial):
    """Advance only scheduler time, not dialogue timestamps or the real lock implementation."""
    import datetime

    from supervisor import queue_schedules

    clock = [initial]
    monkeypatch.setattr(queue_schedules, "datetime", types.SimpleNamespace(
        datetime=types.SimpleNamespace(now=lambda tz: clock[0].astimezone(tz)), timezone=datetime.timezone))
    return clock


def test_a_due_note_is_one_signed_system_row_and_never_a_task(host):
    _note(host.queue)
    host.queue.check_scheduled_tasks()
    host.queue.check_scheduled_tasks()  # a consumed note is history: a repeated tick shows nothing new
    assert host.pending == [], "no task is admitted and so no model call is made"
    [row] = _chat_rows(host.root)
    assert (row["direction"], row["type"], row["chat_id"], row["task_id"]) == ("system", "reminder", 1, "")
    signature, body = row["text"].split("\n", 1)
    assert signature.startswith("Reminder · Ouroboros · written ") and " · for " in signature
    assert body == "Call mother", "the mind's words ride verbatim"
    [frame] = [f for f in host.frames if f.get("type") == "chat"]
    assert (frame["role"], frame["system_type"], frame["source"]) == ("system", "reminder", "Ouroboros")
    assert row["source"] == frame["source"]
    assert frame["set_at"] == "1999-12-31T22:00:00+00:00"
    assert frame["scheduled_for"] == ONCE_PAST["run_at"] and frame["delivered_at"]
    assert [topic for topic, _ in host.published] == ["chat.outbound"], "transports see it like any System row"
    done = _row(host.queue, host.root)
    assert done["enabled"] is False and done["completed_at"] and done["next_run_at"] == ""
    assert done["last_error"] == "" and not done.get("last_task_id") and "occurrence" not in done


def test_an_overdue_note_still_arrives_and_shows_both_times(host):
    _note(host.queue)  # due in 2000: the process was "off" for decades
    host.queue.check_scheduled_tasks()
    signature = _chat_rows(host.root)[0]["text"].split("\n", 1)[0]
    assert " · for Jan 1 " in signature and " · delivered " in signature, signature


def test_an_overdue_note_reaches_extension_subscribers_on_a_provider_boot(host, monkeypatch, request):
    """The first scheduler tick may consume an overdue note and the event bus keeps no
    history, so a provider boot attaches the extensions' subscriptions (Telegram's
    ``chat.outbound``) before it starts the supervisor. Real lifespan, scheduler tick,
    message bus and global event bus; the supervisor start runs that first tick to its
    end, the race's worst case (extension loading slower than supervisor init)."""
    import threading

    from starlette.testclient import TestClient

    import server as srv
    from ouroboros import event_bus, extension_loader
    from supervisor import message_bus
    from tests._shared import clean_extension_runtime_state
    from tests.test_extensions_api import _patch_lifespan_for_drive_root_test

    monkeypatch.setattr(message_bus, "publish_event", event_bus.publish_event)  # the real bus, not the capture
    _note(host.queue)
    monkeypatch.setattr(srv.app.app.state, "drive_root", host.root, raising=False)
    monkeypatch.setattr(srv.app.app.state, "repo_dir", host.root / "repo", raising=False)
    _patch_lifespan_for_drive_root_test(monkeypatch, srv, {}, request)
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _settings: True)
    monkeypatch.setattr(srv, "_boot_managed_update_tasks", lambda *_: None)
    monkeypatch.setattr(srv, "_open_dialogue", lambda *_a, **_k: None)  # this fixture's bus and bridge stay
    # The supervisor below runs only the first tick: no native event-bus manager for a transport it never uses.
    monkeypatch.setattr(srv.server_boot, "prepare_event_queue", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv.server_boot, "_head_start", None)
    delivered = []
    first_tick_finished = threading.Event()

    def reload_extensions(_root, _reader, *, repo_path=None):
        event_bus.get_global_event_bus().subscribe("telegram", event_bus.CHAT_OUTBOUND, delivered.append)
        return {}

    def start_supervisor(_settings):
        first_tick = threading.Thread(target=host.queue.check_scheduled_tasks)
        first_tick.start()
        first_tick.join(timeout=30)
        assert not first_tick.is_alive()
        first_tick_finished.set()
        return True

    monkeypatch.setattr(extension_loader, "reload_all", reload_extensions)
    monkeypatch.setattr(srv, "_start_supervisor_if_needed", start_supervisor)
    try:
        with TestClient(srv.app):
            # Store publication starts the supervisor off-loop. Keep this
            # generation alive until its real first scheduler tick has run.
            assert first_tick_finished.wait(30)
    finally:
        event_bus.init_global_event_bus()
        clean_extension_runtime_state()
    assert len(_chat_rows(host.root)) == 1 and _row(host.queue, host.root)["completed_at"]
    assert [event.get("system_type") for event in delivered] == ["reminder"], "the late subscriber missed the note"


def test_the_note_is_consumed_on_disk_before_it_is_shown_and_never_retried(host, monkeypatch):
    """A crash or an unknown write after consumption may lose one note; it can never show twice."""
    from supervisor import message_bus

    _note(host.queue)
    seen = []

    def crashing_send(*_args, **_kwargs):
        seen.append(_row(host.queue, host.root))  # what a restart would read at this instant
        raise RuntimeError("canonical message acceptance could not be persisted")

    monkeypatch.setattr(message_bus, "send_with_budget", crashing_send)
    host.queue.check_scheduled_tasks()
    host.queue.check_scheduled_tasks()
    assert len(seen) == 1 and seen[0]["completed_at"] and seen[0]["enabled"] is False
    assert _row(host.queue, host.root)["last_error"] == "delivery not confirmed"
    assert _chat_rows(host.root) == []


def test_an_unconfirmed_note_says_so_to_the_model_and_in_activity(host, monkeypatch):
    """The stored delivery error is on both schedule surfaces: the model's bounded
    ``manage_schedules`` list and the owner's Activity rows. Still never retried."""
    from ouroboros.tools.followup import _manage_schedules
    from supervisor import message_bus, queue_schedules

    def unconfirmed(*_args, **_kwargs):
        raise RuntimeError("canonical message acceptance could not be persisted")

    _note(host.queue)
    _note(host.queue, "note-2", trigger={"type": "once", "run_at": "2999-01-01T00:00:00+00:00"})
    monkeypatch.setattr(message_bus, "send_with_budget", unconfirmed)
    host.queue.check_scheduled_tasks()
    ctx = types.SimpleNamespace(task_metadata={}, drive_root=host.root, budget_drive_root=host.root, task_id="t")
    listed = {row["id"]: row for row in json.loads(_manage_schedules(ctx, action="list"))["tasks"]}
    assert (listed["note-1"]["status"], listed["note-1"]["last_error"]) == ("consumed", "delivery not confirmed")
    assert not listed["note-2"]["last_error"], "a row with no stored error says none"
    activity = queue_schedules.schedule_activity_projection(host.queue.list_scheduled_tasks(host.root))["tasks"]
    assert {row["id"]: row.get("last_error") for row in activity}["note-1"] == "delivery not confirmed"
    long_error = {"id": "x", "trigger": {"type": "cron", "expr": "0 9 * * *"}, "last_error": "E" * 500}
    assert len(queue_schedules.schedule_tool_projection({"tasks": [long_error]})["tasks"][0]["last_error"]) <= 96


def test_a_failed_table_write_shows_nothing_and_the_note_stays_due(host, monkeypatch):
    from supervisor import queue_schedules

    _note(host.queue)
    real_write = queue_schedules._write_scheduled_tasks

    def refuse(*_args, **_kwargs):
        raise OSError("scheduled task store write returned False")

    monkeypatch.setattr(queue_schedules, "_write_scheduled_tasks", refuse)
    with pytest.raises(OSError):
        host.queue.check_scheduled_tasks()
    assert _chat_rows(host.root) == [] and _row(host.queue, host.root)["enabled"] is True
    monkeypatch.setattr(queue_schedules, "_write_scheduled_tasks", real_write)
    host.queue.check_scheduled_tasks()
    assert len(_chat_rows(host.root)) == 1


def test_a_cron_note_collapses_missed_points_into_one_and_moves_on(host):
    from supervisor import queue_schedules

    _note(host.queue, trigger={"type": "cron", "expr": "0 9 * * *"})
    store = host.queue.load_schedule_store(host.root)
    store["tasks"][0]["next_run_at"] = "2000-01-01T09:00:00+00:00"  # every morning since 2000 was missed
    queue_schedules._write_scheduled_tasks(store, host.root)
    host.queue.check_scheduled_tasks()
    host.queue.check_scheduled_tasks()
    assert len(_chat_rows(host.root)) == 1
    row = _row(host.queue, host.root)
    assert row["enabled"] is True and not row.get("completed_at") and row["next_run_at"] > "2026"


@pytest.mark.parametrize(("shift", "can_show"), [
    ("successor", False), ("publish", False), ("refused_rename", False), ("deliver", True)])
def test_bounded_reminder_checks_end_at_its_first_table_publication(host, monkeypatch, shift, can_show):
    import datetime

    from ouroboros import utils
    from supervisor import queue_schedules as schedules, schedule_notes, schedule_time

    end = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=3)).replace(
        hour=12, minute=1, second=0, microsecond=1)
    due = end.replace(minute=0, microsecond=0)
    before = end - datetime.timedelta(microseconds=1)
    _note(host.queue, timezone="UTC", trigger={"type": "cron", "expr": "* * * * *"}, until=end.isoformat())
    _note(host.queue, "unrelated", text="Unrelated", trigger={"type": "once", "run_at": due.isoformat()})
    data = schedules.load_schedule_store(host.root)
    data["tasks"][0].update(next_run_at=due.isoformat(), last_run_at="2026-01-01T12:00:00+00:00",
                            last_error="delivery not confirmed")
    schedules._write_scheduled_tasks(data, host.root)
    clock = _sweep_clock(monkeypatch, before)
    advance, replace, deliver = schedule_time.advanced, utils.replace_atomic, schedule_notes.deliver
    crossed = []
    prior_run = data["tasks"][0]["last_run_at"]

    def cross_end(*, already_consumed=False):
        if crossed:
            return
        # Inspect the real persisted version before advancing, independent of the in-memory edits.
        assert (_row(host.queue, host.root)["last_run_at"] != prior_run) is already_consumed
        clock[0] = end
        crossed.append(shift)

    def compute_successor(*args, **kwargs):
        cross_end()
        return advance(*args, **kwargs)

    def publish_after_preparation(src, dst, **kwargs):
        if dst == schedules._scheduled_tasks_path(host.root):
            # A complete successor was staged, but it has not reached the canonical name.
            if json.loads(src.read_bytes())["tasks"][0]["last_run_at"] != prior_run:
                cross_end()
        return replace(src, dst, **kwargs)

    def deliver_later(*args, **kwargs):
        cross_end(already_consumed=True)
        return deliver(*args, **kwargs)

    renames, sleep = [], utils.time.sleep

    def refuse_first_rename(src, dst, **kwargs):
        if dst == schedules._scheduled_tasks_path(host.root) and not crossed:
            assert json.loads(src.read_bytes())["tasks"][0]["last_run_at"] != prior_run
            renames.append(clock[0])
            raise PermissionError("fixture: a reader holds the table open")
        return rename(src, dst, **kwargs)

    def back_off(seconds):
        if renames and not crossed:
            cross_end()  # the end comes while the refused rename waits for its next attempt
        return sleep(seconds)

    rename = utils.os.replace
    if shift == "successor":
        monkeypatch.setattr(schedule_time, "advanced", compute_successor)
    elif shift == "refused_rename":
        monkeypatch.setattr(utils.os, "replace", refuse_first_rename)
        monkeypatch.setattr(utils.time, "sleep", back_off)
    elif shift == "publish":
        monkeypatch.setattr(utils, "replace_atomic", publish_after_preparation)
    else:
        monkeypatch.setattr(schedule_notes, "deliver", deliver_later)
    host.queue.check_scheduled_tasks()
    host.queue.check_scheduled_tasks()

    saved = _row(host.queue, host.root)
    assert renames == ([before] if shift == "refused_rename" else [])
    assert crossed == [shift] and saved["enabled"] is False and saved["next_run_at"] == ""
    assert bool(saved["completed_at"]) and host.pending == []
    assert saved["last_run_at"] == (before.isoformat() if can_show else prior_run)
    assert saved["last_error"] == ("" if can_show else "delivery not confirmed")
    assert [row["text"].rsplit("\n", 1)[-1] for row in _chat_rows(host.root)] == (
        ["Call mother", "Unrelated"] if can_show else ["Unrelated"])
    assert [topic for topic, _ in host.published] == ["chat.outbound"] * (2 if can_show else 1)
    assert _row(host.queue, host.root, "unrelated")["completed_at"]


def _soon():
    """Minutes and seconds past a noon three days ahead: a new bounded row needs an end still to come."""
    import datetime

    noon = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=3)).replace(
        hour=12, minute=0, second=0, microsecond=0)
    return lambda minute, second=0: noon + datetime.timedelta(minutes=minute, seconds=second)


def _bounded_notes(host, end, due, rows):
    """Bounded cron notes already due at ``due``: ``{id: (cron, extra row facts)}``."""
    from supervisor import queue_schedules as schedules

    for sid, (expr, _facts) in rows.items():
        _note(host.queue, sid, text=sid, timezone="UTC", trigger={"type": "cron", "expr": expr}, until=end.isoformat())
    data = schedules.load_schedule_store(host.root)
    for row in data["tasks"]:
        row.update(next_run_at=due.isoformat(), **rows[row["id"]][1])
    schedules._write_scheduled_tasks(data, host.root)


def _before_table_publication(monkeypatch, root, act):
    """Run ``act`` once, with the consumptions staged beside the table and not yet in it."""
    from ouroboros import utils
    from supervisor import queue_schedules as schedules

    replace, acted = utils.replace_atomic, []

    def staged(src, dst, **kwargs):
        if dst == schedules._scheduled_tasks_path(root) and not acted:
            acted.append(json.loads(src.read_bytes()))
            act()
        return replace(src, dst, **kwargs)

    monkeypatch.setattr(utils, "replace_atomic", staged)
    return acted


def _shown(host):
    return [(row["text"].rsplit("\n", 1)[-1], frame["scheduled_for"]) for row, frame in zip(
        _chat_rows(host.root), [f for f in host.frames if f.get("system_type") == "reminder"], strict=True)]


@pytest.mark.parametrize("cross_end", [True, False], ids=["cutoff-during-validation", "accepted-control"])
def test_successor_validation_cannot_age_the_clock_at_rename(host, monkeypatch, cross_end):
    from ouroboros import utils
    from supervisor import queue_schedules as schedules, schedule_time

    at = _soon()
    due, prepared_at, end = at(0), at(0, 30), at(2, 30)
    _bounded_notes(host, end, due, {"bounded": ("* * * * *", {})})
    _note(host.queue, "ordinary", text="ordinary", trigger={"type": "once", "run_at": due.isoformat()})
    clock = _sweep_clock(monkeypatch, prepared_at)
    parse, replace = schedule_time.parse_schedule_time, utils.os.replace
    parsed_successor, first_acceptances = [], []

    def validate(raw, tz):
        # This draft's successor is not in the original table. Stall when the proposed successor
        # is first validated, before any rename can consume the original due point.
        if raw == at(1).isoformat() and not parsed_successor:
            assert not _row(host.queue, host.root, "bounded").get("last_run_at")
            parsed_successor.append(clock[0])
            if cross_end:
                clock[0] = end
        return parse(raw, tz)

    def observe_replace(src, dst):
        before, after = {}, {}
        if dst == schedules._scheduled_tasks_path(host.root):
            before = {r["id"]: r for r in json.loads(dst.read_bytes())["tasks"]}
            after = {r["id"]: r for r in json.loads(src.read_bytes())["tasks"]}
        landed_at = clock[0]
        replace(src, dst)
        first_acceptances.extend((sid, landed_at) for sid, row in after.items()
                                 if row.get("last_run_at") and not before[sid].get("last_run_at"))

    monkeypatch.setattr(schedule_time, "parse_schedule_time", validate)
    monkeypatch.setattr(utils.os, "replace", observe_replace)
    host.queue.check_scheduled_tasks()
    host.queue.check_scheduled_tasks()
    assert parsed_successor == [prepared_at]
    if cross_end:
        assert first_acceptances == [("ordinary", end)]
        assert _shown(host) == [("ordinary", due.isoformat())]
        assert _row(host.queue, host.root, "bounded")["enabled"] is False
    else:
        assert first_acceptances == [("bounded", prepared_at), ("ordinary", prepared_at)]
        assert _shown(host) == [(sid, due.isoformat()) for sid in ("bounded", "ordinary")]


@pytest.mark.parametrize("fail_final", [True, False], ids=["failed-final-write", "accepted-control"])
def test_due_one_shot_is_not_consumed_by_a_later_real_policy_write(host, monkeypatch, fail_final):
    from ouroboros import utils
    from supervisor import followup_policy, queue_schedules as schedules

    _note(host.queue, "ordinary", text="ordinary")
    _note(host.queue, "later", text="later")
    policy, replace = followup_policy.policy_view, utils.os.replace
    protection_reads, publications = [], []

    def late_wait(root, data, row, **kwargs):
        view = policy(root, data, row, **kwargs)
        if row["id"] == "later":
            protection_reads.append(1)
            if len(protection_reads) > 1:  # the initial scan saw both due; refresh persists this real change
                return {**view, "wait": "owner_restart_in_progress"}
        return view

    def selectively_refuse(src, dst):
        if dst != schedules._scheduled_tasks_path(host.root):
            return replace(src, dst)
        rows = {row["id"]: row for row in json.loads(src.read_bytes())["tasks"]}
        if publications and fail_final:
            raise OSError("fixture: final reminder publication failed")
        replace(src, dst)
        publications.append(rows)

    monkeypatch.setattr(followup_policy, "policy_view", late_wait)
    with monkeypatch.context() as writer:
        writer.setattr(utils.os, "replace", selectively_refuse)
        if fail_final:
            with pytest.raises(OSError, match="final reminder publication failed"):
                host.queue.check_scheduled_tasks()
        else:
            host.queue.check_scheduled_tasks()
    assert publications[0]["later"]["followup_wait"] == "owner_restart_in_progress"
    assert publications[0]["ordinary"]["enabled"] is True and not publications[0]["ordinary"].get("last_run_at")
    assert _shown(host) == ([] if fail_final else [("ordinary", ONCE_PAST["run_at"])])
    assert _row(host.queue, host.root, "ordinary")["enabled"] is fail_final
    host.queue.check_scheduled_tasks()
    host.queue.check_scheduled_tasks()
    assert _shown(host) == [("ordinary", ONCE_PAST["run_at"])]


def test_old_rollback_is_serviced_after_live_admission(host, monkeypatch):
    from supervisor import queue_schedules as schedules, schedule_occurrence as occurrences

    host.queue.upsert_scheduled_task({
        "id": "report", "name": "Report", "timezone": "UTC", "trigger": ONCE_PAST,
        "task": {"type": "task", "text": "Write a report", "chat_id": 1,
                 "metadata": {"resource_intent": {"kind": "system_repo"}}},
    }, writer_kind="owner")
    data = schedules.load_schedule_store(host.root)
    key = occurrences._DISCARDED_PREPARATIONS
    data[key] = {"a" * 16: "b" * 16}
    schedules._write_scheduled_tasks(data, host.root)
    order = []

    def observe_rollback(_root, table, **_kwargs):
        if table.get(key):
            assert table[key] == data[key]
            order.append([task["metadata"]["schedule_id"] for task in host.pending])

    monkeypatch.setattr(occurrences, "release_discarded_preparations", observe_rollback)
    host.queue.check_scheduled_tasks()
    assert order == [["report"]]


@pytest.mark.parametrize("step", ["forward", "backward"])
def test_a_clock_step_while_the_table_is_staged_moves_only_the_drafts_it_outdated(host, monkeypatch, step):
    """Forward past the staged next point, one note covers the gap; backward, the last run is not taken for the end."""
    at = _soon()
    staged_at, landed_at, following = {"forward": (at(0, 30), at(3, 10), at(4)),
                                       "backward": (at(9, 30), at(2, 10), at(3))}[step]
    _bounded_notes(host, at(10), at(0), {"minute": ("* * * * *", {}), "third": ("*/5 * * * *", {})})
    clock = _sweep_clock(monkeypatch, staged_at)
    acted = _before_table_publication(monkeypatch, host.root, lambda: clock.__setitem__(0, landed_at))
    host.queue.check_scheduled_tasks()
    [draft] = acted
    first = {row["id"]: row for row in draft["tasks"]}
    assert first["minute"]["last_run_at"] == staged_at.isoformat()
    assert first["minute"]["enabled"] is (step == "forward")  # backward: the staged row had used up its window
    host.queue.check_scheduled_tasks()  # the landed point is future: nothing more is due at this clock
    assert _shown(host) == [("minute", at(0).isoformat()), ("third", at(0).isoformat())]
    minute, third = _row(host.queue, host.root, "minute"), _row(host.queue, host.root, "third")
    assert minute["enabled"] is True and not minute.get("completed_at") and not minute["last_error"]
    assert (minute["next_run_at"], minute["last_run_at"]) == (following.isoformat(), landed_at.isoformat())
    # The neighbour's draft still held after the forward step and keeps its own consumption time.
    assert third["enabled"] is True and third["next_run_at"] == at(5).isoformat()
    assert third["last_run_at"] == (staged_at if step == "forward" else landed_at).isoformat()
    clock[0] = following
    host.queue.check_scheduled_tasks()
    assert _shown(host)[2:] == [("minute", following.isoformat())]


@pytest.mark.parametrize("off_at", ["publish", "deliver"])
def test_own_time_off_defers_only_the_minds_unpublished_bounded_notes(host, monkeypatch, off_at):
    from supervisor import consciousness_carriers, schedule_notes

    at = _soon()
    own = {"assignment_writer_recorded": True, "writer_kind": "consciousness",
           "writer_origin": {"work_kind": "consciousness", "initiator": "consciousness"}}
    owner = {"assignment_writer_recorded": True, "writer_kind": "owner", "writer_origin": {"work_kind": "owner"}}
    _bounded_notes(host, at(10), at(0), {"own-1": ("* * * * *", own), "owners": ("* * * * *", owner),
                                         "own-2": ("* * * * *", own)})
    stored = {sid: _row(host.queue, host.root, sid) for sid in ("own-1", "own-2")}
    clock, switch, reads = _sweep_clock(monkeypatch, at(0, 30)), {"on": True}, []

    def own_time(_root):
        if acted:  # an attempt to publish asks here; the clock it then reads is later than the answer
            reads.append(switch["on"])
            clock[0] = at(1, 5)
        return switch["on"]

    monkeypatch.setattr(consciousness_carriers, "own_time_enabled", own_time)
    deliver = schedule_notes.deliver
    acted = _before_table_publication(monkeypatch, host.root, lambda: switch.update(on=off_at != "publish"))

    def off_before_delivery(notes, root):
        switch["on"] = False
        return deliver(notes, root)

    if off_at == "deliver":
        monkeypatch.setattr(schedule_notes, "deliver", off_before_delivery)
    host.queue.check_scheduled_tasks()
    # One reading per attempt, however many own notes wait; an attempt without one does not ask.
    assert reads == ([False] if off_at == "publish" else [True, True])
    due = at(0).isoformat()
    assert _row(host.queue, host.root, "owners")["last_run_at"] == at(1, 5).isoformat()
    assert _row(host.queue, host.root, "owners")["next_run_at"] == at(2).isoformat()
    if off_at == "deliver":  # consumed while it was on: accepted, so it is shown
        assert _shown(host) == [("own-1", due), ("owners", due), ("own-2", due)]
        return
    assert _shown(host) == [("owners", due)]
    assert {sid: _row(host.queue, host.root, sid) for sid in stored} == stored, "still due, as it was stored"
    switch["on"] = True
    host.queue.check_scheduled_tasks()
    host.queue.check_scheduled_tasks()
    assert _shown(host) == [("owners", due), ("own-1", due), ("own-2", due)]


@pytest.mark.parametrize("fail_write", [False, True])
def test_bounded_note_draft_is_not_in_an_intervening_table_write(host, monkeypatch, fail_write):
    import datetime

    from ouroboros import utils
    from supervisor import followup_policy, queue_schedules as schedules

    end = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=3)).replace(
        hour=12, minute=1, second=0, microsecond=1)
    due = end.replace(minute=0, microsecond=0)
    _note(host.queue, timezone="UTC", trigger={"type": "cron", "expr": "* * * * *"}, until=end.isoformat())
    _note(host.queue, "unrelated", text="Unrelated", trigger=ONCE_PAST)
    host.queue.upsert_scheduled_task({
        "id": "report", "name": "Report", "timezone": "UTC", "trigger": ONCE_PAST,
        "task": {"type": "task", "text": "Write a report", "chat_id": 1,
                 "metadata": {"resource_intent": {"kind": "system_repo"}}},
    }, writer_kind="owner")
    data = schedules.load_schedule_store(host.root)
    data["tasks"][0]["next_run_at"] = due.isoformat()
    schedules._write_scheduled_tasks(data, host.root)
    clock = _sweep_clock(monkeypatch, end - datetime.timedelta(microseconds=1))
    refresh, replace = followup_policy.refresh_policy, utils.replace_atomic

    def refresh_and_write(root, data, record, **kwargs):
        view = refresh(root, data, record, **kwargs)
        # The unrelated note runs its second policy read after preparing note-1.
        if record["id"] == "unrelated" and clock[0] < end:
            schedules._write_scheduled_tasks(data, root)
            assert not _row(host.queue, host.root).get("last_run_at")
            clock[0] = end
        return view

    def fail_final_publish(src, dst, **kwargs):
        if dst == schedules._scheduled_tasks_path(host.root) and clock[0] == end:
            raise OSError("fixture: no final table publication")
        return replace(src, dst, **kwargs)

    monkeypatch.setattr(followup_policy, "refresh_policy", refresh_and_write)
    if fail_write:
        with monkeypatch.context() as writer:
            writer.setattr(utils, "replace_atomic", fail_final_publish)
            with pytest.raises(OSError, match="no final table publication"):
                host.queue.check_scheduled_tasks()
        assert _row(host.queue, host.root)["enabled"] is True
        assert not _chat_rows(host.root) and not host.published and host.pending == []
    host.queue.check_scheduled_tasks()
    host.queue.check_scheduled_tasks()
    assert not _row(host.queue, host.root).get("last_run_at")
    assert _row(host.queue, host.root)["enabled"] is False
    assert [f["scheduled_for"] for f in host.frames if f.get("system_type") == "reminder"] == [ONCE_PAST["run_at"]]
    [task] = host.pending
    assert task["metadata"]["schedule_id"] == "report"


@pytest.mark.parametrize(("zone", "shift_at", "due", "scan", "applied", "next_run"), [
    ("UTC", "q", "2026-12-13T12:00:00+00:00", "2026-12-13T12:00:59+00:00", "2026-12-13T12:01:02+00:00",
     "2026-12-13T12:02:00+00:00"),
    ("Europe/Berlin", "policy", "2026-03-29T01:59:00+01:00", "2026-03-29T00:59:59+00:00",
     "2026-03-29T01:00:02+00:00", "2026-03-29T03:01:00+02:00"),
], ids=["queue-wait", "policy-wait-across-dst"])
def test_cron_note_uses_consumption_time_without_hiding_neighbours(
        host, monkeypatch, zone, shift_at, due, scan, applied, next_run):
    import datetime
    from contextlib import contextmanager

    from supervisor import followup_policy, message_bus, queue_schedules as schedules, schedule_time

    scanned, consumed = map(datetime.datetime.fromisoformat, (scan, applied))
    neighbour = (scanned + datetime.timedelta(seconds=1)).isoformat()
    _note(host.queue, timezone=zone, trigger={"type": "cron", "expr": "* * * * *"})
    _note(host.queue, "note-2", trigger={"type": "once", "run_at": neighbour})
    data = schedules.load_schedule_store(host.root)
    data["tasks"][0]["next_run_at"] = due
    schedules._write_scheduled_tasks(data, host.root)
    clock = _sweep_clock(monkeypatch, scanned)
    transaction, refresh = schedules.schedule_transaction, followup_policy.refresh_policy
    send = message_bus.send_with_budget

    def lost_ack(*args, **kwargs):
        send(*args, **kwargs)
        raise OSError("fixture: delivery acknowledgement lost")  # no table rewrite to wake the skipped neighbour

    @contextmanager
    def wait_for_queue(*args, **kwargs):
        with transaction(*args, **kwargs):
            if shift_at == "q":
                clock[0] = consumed
            yield

    def wait_for_policy(*args, **kwargs):
        view = refresh(*args, **kwargs)
        if shift_at == "policy":
            clock[0] = consumed
        return view

    monkeypatch.setattr(schedules, "schedule_transaction", wait_for_queue)
    monkeypatch.setattr(followup_policy, "refresh_policy", wait_for_policy)
    monkeypatch.setattr(message_bus, "send_with_budget", lost_ack)
    host.queue.check_scheduled_tasks()
    assert [f["scheduled_for"] for f in host.frames if f.get("system_type") == "reminder"] == [due]
    saved = _row(host.queue, host.root)
    assert saved["next_run_at"] == next_run
    assert datetime.datetime.fromisoformat(saved["last_run_at"]) == consumed
    assert schedule_time.pass_due(host.root, consumed.timestamp()), "the skipped neighbour is due now, not in 20 seconds"
    host.queue.check_scheduled_tasks()
    assert [f["scheduled_for"] for f in host.frames if f.get("system_type") == "reminder"] == [due, neighbour]


def test_cron_note_stays_due_if_wall_clock_goes_back_before_consumption(host, monkeypatch):
    import datetime
    from contextlib import contextmanager

    from supervisor import queue_schedules as schedules, schedule_time

    due = datetime.datetime(2026, 12, 13, 12, tzinfo=datetime.timezone.utc)
    before = due - datetime.timedelta(seconds=1)
    _note(host.queue, timezone="UTC", trigger={"type": "cron", "expr": "* * * * *"})
    data = schedules.load_schedule_store(host.root)
    data["tasks"][0]["next_run_at"] = due.isoformat()
    schedules._write_scheduled_tasks(data, host.root)

    clock = _sweep_clock(monkeypatch, due + datetime.timedelta(seconds=2))
    transaction = schedules.schedule_transaction

    @contextmanager
    def clock_step(*args, **kwargs):
        with transaction(*args, **kwargs):
            clock[0] = before
            yield

    monkeypatch.setattr(schedules, "schedule_transaction", clock_step)
    host.queue.check_scheduled_tasks()
    assert not _chat_rows(host.root) and _row(host.queue, host.root)["next_run_at"] == due.isoformat()
    assert not schedule_time.pass_due(host.root, before.timestamp())
    assert schedule_time.pass_due(host.root, due.timestamp())
    monkeypatch.setattr(schedules, "schedule_transaction", transaction)
    clock[0] = due
    host.queue.check_scheduled_tasks()
    assert [f["scheduled_for"] for f in host.frames if f.get("system_type") == "reminder"] == [due.isoformat()]


def test_a_cron_note_that_cannot_advance_is_never_shown(host):
    from supervisor import queue_schedules

    _note(host.queue, trigger={"type": "cron", "expr": "0 9 * * *"})
    store = host.queue.load_schedule_store(host.root)
    store["tasks"][0].update(next_run_at="2000-01-01T09:00:00+00:00", trigger={"type": "cron", "expr": "not a cron"})
    queue_schedules._write_scheduled_tasks(store, host.root)
    host.queue.check_scheduled_tasks()
    host.queue.check_scheduled_tasks()
    assert _chat_rows(host.root) == []
    assert _row(host.queue, host.root)["last_error"]


def test_the_owner_governs_a_note_like_any_schedule(host):
    _note(host.queue)
    common = {"reason": "owner chose it in Activity", "actor": "owner:gateway", "drive_root": host.root}
    assert host.queue.mutate_scheduled_task("disable", "note-1", **common)["status"] == "updated"
    host.queue.check_scheduled_tasks()
    assert _chat_rows(host.root) == []
    assert host.queue.mutate_scheduled_task("restore", "note-1", **common)["status"] == "updated"
    host.queue.check_scheduled_tasks()
    assert len(_chat_rows(host.root)) == 1
    _note(host.queue, "note-2", trigger={"type": "once", "run_at": "2999-01-01T00:00:00+00:00"})
    outcome = host.queue.mutate_scheduled_task("delete", "note-2", **common)
    assert outcome["status"] == "withdrawn" and outcome["changed"] is True


def test_history_shows_the_row_and_only_live_frames_ring(host):
    """Reopening the chat replays the row through history, which never reaches the notifier
    (DEVELOPMENT "notifications ring for live events only"); the row itself stays visible."""
    from ouroboros.gateway.history import make_chat_history_endpoint

    _note(host.queue)
    host.queue.check_scheduled_tasks()
    endpoint = make_chat_history_endpoint(host.root)
    response = asyncio.run(endpoint(types.SimpleNamespace(query_params={"chat_id": "1"})))
    messages = json.loads(response.body)["messages"]
    [replayed] = [m for m in messages if m.get("system_type") == "reminder"]
    assert replayed["role"] == "system" and replayed["text"].endswith("\nCall mother")
    [row] = _chat_rows(host.root)
    [frame] = [f for f in host.frames if f.get("type") == "chat"]
    assert replayed["source"] == row["source"] == frame["source"] == "Ouroboros"
    assert replayed["text"] == row["text"] == frame["content"]
    assert replayed["ts"] == row["ts"] == frame["ts"]


def test_the_next_turn_reads_the_note_as_a_host_fact(host):
    from ouroboros.chat_chain import full_address, resolve_row
    from tests._memory_view_context import room_text

    _note(host.queue)
    host.queue.check_scheduled_tasks()
    rendered = room_text(host.root)  # the room of Main's next turn: a notice shows by its words
    [line] = [line for line in rendered.splitlines() if "Reminder · Ouroboros · written " in line]
    header, title = line.split("] ", 1)
    _when, author, ident = header.split("; ")
    assert author == "host", line  # host fact, never my speech
    row, _ = resolve_row(host.root, full_address(host.root, ident))
    assert row is not None and (row["direction"], row["type"], row["source"]) == ("system", "reminder", "Ouroboros")
    assert row["text"] == f"{title}\nCall mother" and "Call mother" in rendered


def test_a_note_never_becomes_a_model_task(host):
    stored = _note(host.queue)
    with pytest.raises(ValueError, match="note"):
        host.queue._task_from_schedule(stored)


def test_a_note_from_another_source_keeps_its_own_author(host):
    """The voice follows authorship: only the mind's own follow-up is signed Ouroboros."""
    _note(host.queue, source="owner")
    host.queue.check_scheduled_tasks()
    [row] = _chat_rows(host.root)
    assert row["text"].startswith("Reminder · owner · written ")
    [frame] = [f for f in host.frames if f.get("type") == "chat"]
    assert row["source"] == frame["source"] == "owner"


def test_note_label_reads_both_times_in_the_schedule_zone():
    from supervisor.schedule_notes import note_text

    note = {"text": "Call mother", "set_at": "2026-10-03T11:05:00+00:00",
            "scheduled_for": "2026-10-03T12:00:00+00:00", "timezone": "Europe/Moscow", "author": "Ouroboros"}
    assert note_text(note, "2026-10-03T12:00:20+00:00") == (
        "Reminder · Ouroboros · written Oct 3 14:05 · for Oct 3 15:00 (UTC+3)\nCall mother")
    assert note_text(note, "2026-10-04T06:12:00+00:00") == (
        "Reminder · Ouroboros · written Oct 3 14:05 · for Oct 3 15:00 · delivered Oct 4 09:12 (UTC+3)\nCall mother")
    assert note_text({**note, "set_at": "", "timezone": "UTC"}, "2026-10-03T12:00:00+00:00") == (
        "Reminder · Ouroboros · for Oct 3 12:00 (UTC)\nCall mother")


@pytest.mark.parametrize(("zone", "set_at", "due", "delivered", "label"), [
    # Clocks go back at 01:00Z: due 02:30 summer time, shown an hour later at 02:30 winter time.
    ("Europe/Berlin", "2026-10-24T10:00:00Z", "2026-10-25T00:30:00Z", "2026-10-25T01:30:00Z",
     "written Oct 24 12:00 (UTC+2) · for Oct 25 02:30 (UTC+2) · delivered Oct 25 02:30 (UTC+1)"),
    ("America/New_York", "2026-10-31T12:00:00-04:00", "2026-11-01T01:30:00-04:00", "2026-11-01T01:30:00-05:00",
     "written Oct 31 12:00 (UTC-4) · for Nov 1 01:30 (UTC-4) · delivered Nov 1 01:30 (UTC-5)"),
    # On time, but written before the change: each time keeps its own offset.
    ("Europe/Berlin", "2026-10-24T10:00:00Z", "2026-10-25T02:00:00Z", "2026-10-25T02:00:10Z",
     "written Oct 24 12:00 (UTC+2) · for Oct 25 03:00 (UTC+1)"),
])
def test_note_label_across_a_dst_change_compares_instants_and_names_each_offset(zone, set_at, due, delivered, label):
    from supervisor.schedule_notes import note_text

    note = {"text": "Call mother", "set_at": set_at, "scheduled_for": due, "timezone": zone, "author": "Ouroboros"}
    assert note_text(note, delivered) == f"Reminder · Ouroboros · {label}\nCall mother"


@pytest.mark.parametrize(("stored", "expected"), [
    ((True, 5_000_000_001), 5_000_000_001),  # a headless install's first owner transport
    ((True, None), 1), ((True, "x"), 1),
])
def test_notes_go_to_the_owner_chat_else_main(tmp_path, monkeypatch, stored, expected):
    from supervisor import schedule_notes, state

    monkeypatch.setattr(state, "control_in_copy", lambda _path, _key: stored)
    assert schedule_notes.owner_chat_id(tmp_path) == expected


def test_unconfirmed_note_keeps_outcome_while_another_schedule_is_edited(host, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from supervisor import message_bus, queue_schedules

    _note(host.queue)
    entered, release = Event(), Event()
    attempts = []

    def edit_other_row():
        with queue_schedules.schedule_table_transaction(host.root):
            data = queue_schedules.load_schedule_store(host.root)
            data["tasks"].append({"id": "other", "enabled": False, "name": "Changed by the owner"})
            queue_schedules._write_scheduled_tasks(data, host.root)
            entered.set()
            assert release.wait(5)

    with ThreadPoolExecutor(max_workers=1) as editor:
        future = None

        def unconfirmed(*_args, **_kwargs):
            nonlocal future
            attempts.append(1)
            future = editor.submit(edit_other_row)
            assert entered.wait(5)
            raise OSError("delivery acknowledgement not obtained")

        monkeypatch.setattr(message_bus, "send_with_budget", unconfirmed)
        try:
            with queue_schedules.automatic_acquisitions():
                host.queue.check_scheduled_tasks()
            rows = {row["id"]: row for row in queue_schedules.load_schedule_store(host.root)["tasks"]}
            assert rows["note-1"]["last_error"] == "delivery not confirmed"
            assert rows["other"]["name"] == "Changed by the owner"
        finally:
            release.set()
        assert future is not None
        future.result(timeout=5)
    host.queue.check_scheduled_tasks()
    assert attempts == [1]
