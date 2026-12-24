"""Asking the computer not to fall asleep: what counts as unfinished, when the request stands, and the request itself."""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import stay_awake
from supervisor import unfinished_work as rule
from tests._budget_pause_exact_helpers import _install_queue

NOW = time.time
SUPPORTED = stay_awake.supported  # every test finds it answering no (``tests/conftest.py``)


def _iso(seconds):
    return (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=seconds)).isoformat()


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A supervisor's live rows, with nothing else alive in the process."""
    from ouroboros import delegate_collection, live_conversation, presence_runner
    from supervisor import consciousness_carriers, schedule_time, workspace_preparation
    from supervisor import state as state_module
    from supervisor.active_activity import get_direct_activity_registry

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    registry, observer = get_direct_activity_registry(), SimpleNamespace(observed={})
    observer.observation = lambda run_id: observer.observed.get(run_id) or {}
    registry.clear()
    state = {}
    monkeypatch.setattr(delegate_collection, "body_runtime", lambda _root: observer)
    monkeypatch.setattr(live_conversation, "_active_hosts", set())
    monkeypatch.setattr(presence_runner, "_LIVE_PRESENCE_TASKS", set())
    monkeypatch.setattr(workspace_preparation, "_LIVE", {})
    monkeypatch.setattr(schedule_time, "_WAKES", {})
    monkeypatch.setattr(state_module, "load_state", lambda **_k: dict(state))
    monkeypatch.setattr(consciousness_carriers, "own_time_enabled", lambda _root: state.get("bg_consciousness_enabled") is True)
    monkeypatch.setattr(rule, "_quiet_looks", 0)
    yield SimpleNamespace(root=tmp_path, queue=queue, running=workers.RUNNING, pending=workers.PENDING, state=state,
                          registry=registry, observer=observer, live=live_conversation, presence=presence_runner,
                          copies=workspace_preparation, schedule_time=schedule_time)
    registry.clear()


def _run(host, task_id="t", *, waits=None, leases=None, park=None, **task):
    row = {"id": task_id, "root_task_id": task_id, **task}
    if waits:
        row["model_waits"] = {str(number): {"state": "waiting", "task_attempt": 1, **wait}
                              for number, wait in enumerate(waits)}
    host.running[task_id] = {"task": row, "attempt": 1, "active_operation_leases": {
        str(number): {"until_ts": NOW() + 60, "task_attempt": 1, **lease} for number, lease in enumerate(leases or ())},
        **({"owner_wait": {"state": "waiting", "task_attempt": 1, **park}} if park else {})}


def _seat(slot="1", **facts):
    return {"kind": "review", "owner_id": "panel", "slot_id": slot, **facts}


def _asleep(**chosen):
    return {"reason": "sleep", "sleep": {"mode": "warm", **chosen}}


QUESTION = {"reason": "owner"}
IN_SLOT = {"kind": "in_slot_wait"}
RESET = {"reset_at": "later"}
SEAT_RESET = {"review_operation": {"owner_id": "panel", "slot_id": "1"}}


def _scenes():
    """Read when the test runs: an hour counted at import is long gone late in a big session."""
    return {
        "a work that acts": (rule.ACTS, {}),
        "its question waits for a person": ("", {"park": QUESTION}),
        "a question it goes on without at an hour": (rule.COMES, {"park": {**QUESTION, "wait_deadline_at": _iso(3600)}}),
        "asleep until an hour it chose": (rule.COMES, {"park": _asleep(wake_at=_iso(7200))}),
        "an hour it let the computer sleep through": ("", {"park": {
            **_asleep(wake_at=(hour := _iso(7200)), keep_awake=False), "wait_deadline_at": hour}}),
        "that hour has just come": (rule.COMES, {"park": _asleep(wake_at=_iso(-30))}),
        "a long passed hour holds nothing": ("", {"park": _asleep(wake_at=_iso(-7200))}),
        "asleep on its helper alone": ("", {"park": _asleep(tasks=["kid"])}),
        "asleep on its own service": (rule.ACTS, {"park": _asleep(services=[{"name": "train"}])}),
        "a tool holds its slot for mail": ("", {"leases": [IN_SLOT, {"kind": "tool"}]}),
        "a review seat works while it waits": (rule.ACTS, {"leases": [IN_SLOT, _seat()]}),
        "its only seat waits for a limit": (rule.COMES, {"leases": [IN_SLOT, _seat()], "waits": [SEAT_RESET]}),
        "a second seat still works": (rule.ACTS, {"leases": [IN_SLOT, _seat(), _seat("2")], "waits": [SEAT_RESET]}),
        "it works beside a waiting seat": (rule.ACTS, {"leases": [_seat()], "waits": [SEAT_RESET]}),
        "its own model waits for a reset": (rule.COMES, {"waits": [RESET]}),
        "its requests do not reach its model": (rule.COMES, {"leases": [{"kind": "connection_wait"}]}),
        "a review seat works while it redials": (rule.ACTS, {"leases": [{"kind": "connection_wait"}, _seat()]}),
        "its send waits for a person's word": ("", {"leases": [{"kind": "consent_wait"}]}),
        "its model needs a person": ("", {"waits": [{**RESET, "requires_owner_action": True}]}),
        "an ended attempt's wait is history": (rule.ACTS, {"waits": [{**RESET, "task_attempt": 0}]}),
    }


@pytest.mark.parametrize("scene", _scenes())
def test_a_running_work_holds_the_computer_by_what_it_does_now(host, scene):
    expected, facts = _scenes()[scene]
    _run(host, **facts)
    assert rule.unfinished(host.root) == expected


def test_a_sleeper_is_carried_by_what_it_waits_for(host):
    """More than half of a week's sleeps waited for a helper on this same computer: "everything sleeps" is not idle."""
    _run(host, "root", park=_asleep(tasks=["kid"]))
    assert rule.unfinished(host.root) == ""
    _run(host, "kid", parent_task_id="root")
    assert rule.unfinished(host.root) == rule.ACTS
    del host.running["kid"]
    _run(host, "root", park=_asleep(runs=[{"run_id": "r"}]))
    fact = {"task_id": "root", "run_id": "r", "answered": True, "run_state": "running", "at": time.monotonic()}
    for facts, expected in ((fact, rule.ACTS), ({**fact, "run_state": "succeeded"}, ""), ({**fact, "answered": False}, None),
                            ({**fact, "at": time.monotonic() - 60}, None)):
        host.observer.observed["r"] = facts
        assert rule.unfinished(host.root) == expected, facts


def test_live_work_outside_the_queue_counts(host):
    assert rule.unfinished(host.root) == ""
    for holder in (host.live._active_hosts, host.presence._LIVE_PRESENCE_TASKS):
        holder.add(("root", "call"))
        assert rule.unfinished(host.root) == rule.ACTS
        holder.clear()
    host.copies._LIVE["token"] = object()
    assert rule.unfinished(host.root) == rule.ACTS
    host.copies._LIVE.clear()
    turn = host.registry.register("turn", 1)
    assert rule.unfinished(host.root) == rule.ACTS
    turn.parked_wait = {"reason": "owner"}
    assert rule.unfinished(host.root) == ""
    turn.parked_wait = {"reason": "sleep", "sleep": {"wake_at": _iso(600)}}
    assert rule.unfinished(host.root) == rule.COMES
    turn.parked_wait = None
    host.presence._LIVE_PRESENCE_TASKS.add(("root", "turn"))
    for kind, expected in (("tool", rule.ACTS), ("connection_wait", rule.COMES), ("consent_wait", "")):
        _run(host, "turn", leases=[{"kind": kind}])  # a turn on a server thread with a row is judged by the row
        assert rule.unfinished(host.root) == expected, kind


def test_a_saved_sleep_keeps_its_hour_unless_someone_stopped_it(host):
    task = {"id": "cold", "root_task_id": "cold", "_budget_pause": {"reason": "sleep", "sleep": {
        "mode": "cold", "wake_at": _iso(7200)}}}
    host.pending.append(task)
    assert rule.unfinished(host.root) == rule.COMES
    task["_budget_pause"]["sleep"]["keep_awake"] = False
    assert rule.unfinished(host.root) == "", "its author let the computer fall asleep until then"
    del task["_budget_pause"]["sleep"]["keep_awake"]
    _run(host, "warm", park=_asleep(wake_at=_iso(7200)))
    for root in ("cold", "warm"):
        host.queue.BUDGET_ROOT_FENCES[root] = {"cause": "owner_pause", "status": "paused", "fence_id": "f"}
    assert rule.unfinished(host.root) == ""
    del host.running["warm"]
    host.queue.BUDGET_ROOT_FENCES.clear()


def test_a_queued_work_about_to_start_is_awaited_and_a_held_one_is_not(host, monkeypatch):
    """At seven the one-time schedule is consumed and its work stands in the queue while a worker boots: the computer
    must not fall asleep between the two."""
    host.pending.append({"id": "queued", "root_task_id": "queued", "type": "task"})
    assert rule.unfinished(host.root) == rule.COMES
    host.pending[0]["_owner_hold"] = True
    assert rule.unfinished(host.root) == ""
    claim = {"_launch_claim": {"token": "its worker is starting"}}
    host.pending[0].update(claim)
    assert rule.unfinished(host.root) == "", "held after its worker was chosen"
    del host.pending[0]["_owner_hold"]
    assert rule.unfinished(host.root) == rule.COMES
    monkeypatch.setattr("ouroboros.config.get_max_active_subagents_per_root", lambda: 1)
    host.pending[:] = [{"id": "kid", "root_task_id": "dad", "type": "task", "delegation_role": "subagent", **claim}]
    assert rule.unfinished(host.root) == rule.COMES, "its own claim does not fill the owner's number"
    own = {"initiator": "consciousness", "work_kind": "consciousness"}
    host.pending[:] = [{"id": "own", "root_task_id": "own", "type": "task", "metadata": own}]
    assert rule.unfinished(host.root) == "", "consciousness is off: nothing starts the mind's own work"
    host.pending[0]["_budget_pause"] = {"wait_deadline_at": _iso(600)}
    assert rule.unfinished(host.root) == "", "nor at the hour its question named"
    host.state["bg_consciousness_enabled"] = True
    assert rule.unfinished(host.root) == rule.COMES
    del host.pending[0]["_budget_pause"]
    assert rule.unfinished(host.root) == rule.COMES


def test_named_hours_count_and_the_ordinary_rhythm_does_not(host):
    def table(*rows):
        host.schedule_time.note_pass(host.root, {"tasks": list(rows)}, None, 0.0,
                                     datetime.datetime.now(datetime.timezone.utc))
        return rule.unfinished(host.root)

    old = {"id": "o", "enabled": True, "trigger": {"type": "once", "run_at": _iso(3600)}}
    assert table(old) == "", "it stood before anyone could choose: nobody decided, nobody was told"
    once = {**old, "keep_awake": None}
    daily = {"id": "d", "enabled": True, "trigger": {"type": "cron", "expr": "0 8 * * *"}, "next_run_at": _iso(3600)}
    assert table(once) == rule.COMES
    assert table({**once, "keep_awake": False}) == "", "a distant note need not hold the computer for weeks"
    assert table(daily) == "", "a recurring run it slept through starts once when it wakes"
    daily["keep_awake"] = True  # Ouroboros judged that this hour matters to someone
    assert table(daily) == rule.COMES
    assert table({**once, "completed_at": _iso(-60)}) == table({**daily, "enabled": False}) == ""
    assert table({**daily, "hold": {"reason": "skill_missing"}}) == ""
    assert table({**once, "followup_wait": "origin_owner_paused"}) == "", "the owner would have to release it first"
    withdrawn = {**once, "enabled": False, "completed_at": _iso(-60)}
    assert table(withdrawn) == ""
    own = {**once, "assignment_writer_recorded": True, "writer_kind": "consciousness",
           "writer_origin": {"initiator": "consciousness", "work_kind": "consciousness"}}
    assert table(own) == "", "the mind's own schedule waits while consciousness is off"
    host.state["bg_consciousness_enabled"] = True
    assert table(own) == rule.COMES
    assert table() == ""
    host.state["consciousness_wake_target"] = {"at": _iso(3600), "keep_awake": False}
    assert rule.unfinished(host.root) == ""
    del host.state["consciousness_wake_target"]["keep_awake"]
    assert rule.unfinished(host.root) == rule.COMES
    host.state["bg_consciousness_enabled"] = False
    assert rule.unfinished(host.root) == ""


def test_the_mind_chooses_for_a_recurring_hour_and_may_change_its_mind(tmp_path, monkeypatch):
    """``keep_awake`` is the row's own fact: set and cleared by the mind, kept through the owner's edit, and no
    part of what the next run is."""
    from ouroboros.tools.followup import _manage_schedules
    from ouroboros.tools.followup_trigger import awake_words
    from tests.test_schedule_followup import _followup, _fresh_queue, _owner_turn, _rows

    monkeypatch.setattr(stay_awake, "supported", lambda: True)
    root = tmp_path / "data"
    queue, _pending = _fresh_queue(root)
    ctx = _owner_turn(tmp_path)
    plain = _followup(ctx, cron="0 8 * * *", objective="Send the briefing")
    assert "keep_awake=true keeps it awake" in plain, "the choice is named where it is made"
    chosen = _followup(ctx, cron="0 9 * * *", objective="Open the call", keep_awake=True)
    assert "never to fall asleep by itself: tell your human so" in chosen and "keep_awake=true" not in chosen
    launch = _followup(ctx, run_at="2099-01-01T00:00:00Z", objective="Launch")
    assert "until then; if that is long, tell your human so" in launch and "keep_awake=false lets it sleep" in launch
    assert "keep_awake=true" in _followup(ctx, run_at="2099-01-01T00:00:00Z", objective="A note", notify=True, keep_awake=False)
    said = {row["trigger"]["type"] + str(row["keep_awake"]) for row in _rows(root).values()}
    assert said == {"cronNone", "cronTrue", "onceNone", "onceFalse"}, "a new row had the choice, said or not"
    assert "not kept awake for it" in awake_words({"trigger": {"type": "watch"}, "keep_awake": True}), "asked for in vain, said so"
    with monkeypatch.context() as waits:  # the mind's own schedule: neither the run nor the computer before the switch
        waits.setattr("supervisor.consciousness_carriers.observe_own_time", lambda _root: "off")
        own = _followup(ctx, run_at="2099-01-01T00:00:00Z", objective="Look back at the year", mine=True)
    assert "Consciousness is off" in own and own.endswith(" Once it is on:" + stay_awake.UNTIL_THEN)
    with monkeypatch.context() as elsewhere:
        elsewhere.setattr(stay_awake, "supported", lambda: False)
        asked, plain, unasked = ({"trigger": {"type": kind}, "keep_awake": choice}
                                 for kind, choice in (("once", True), ("cron", None), ("once", None)))
        assert "keep_awake changes nothing" in awake_words(asked) and awake_words(plain) == awake_words(unasked) == ""
    [briefing] = [sid for sid, row in _rows(root).items() if (row.get("task") or {}).get("text") == "Send the briefing"]
    before = _rows(root)[briefing]

    def update(**fields):
        return json.loads(_manage_schedules(ctx, action="update", schedule_id=briefing, reason="as asked", **fields))

    assert update(keep_awake=True)["changed_fields"] == ["keep_awake"]
    after = _rows(root)[briefing]
    assert after["keep_awake"] is True and after["next_run_at"] == before["next_run_at"]
    [listed] = [row for row in json.loads(_manage_schedules(ctx, action="list"))["tasks"] if row["id"] == briefing]
    assert listed["keeps_awake"] is True
    held = {**after, "hold": {"reason": "project_folder_missing"}}
    shown = [row.get("keeps_awake") for row in queue.schedule_activity_projection({"tasks": [before, after, held]})["tasks"]]
    assert shown == [None, True, None], "the owner sees which schedule holds the computer"
    queue.upsert_scheduled_task({"id": briefing, "name": "Renamed", "enabled": True, "trigger": before["trigger"],
                                 "task": {"type": "task", "text": "Send the briefing"}}, drive_root=root, writer_kind="owner")
    assert _rows(root)[briefing]["keep_awake"] is True, "the owner's form does not offer the choice, so it keeps it"
    assert update(cron="30 8 * * *")["changed"] and _rows(root)[briefing]["keep_awake"] is True
    assert update(keep_awake=False)["changed_fields"] == ["keep_awake"] and _rows(root)[briefing]["keep_awake"] is False
    [unsaid] = [sid for sid, row in _rows(root).items() if (row.get("task") or {}).get("text") == "Launch"]
    for hour, held in (({"cron": "0 9 * * *"}, None), ({"run_at": "2099-02-01T00:00:00Z"}, True)):
        json.loads(_manage_schedules(ctx, action="update", schedule_id=unsaid, reason="as asked", **hour))
        [row] = [row for row in json.loads(_manage_schedules(ctx, action="list"))["tasks"] if row["id"] == unsaid]
        assert row.get("keeps_awake") is held, "unsaid, a changed kind of hour brings its own answer"


@pytest.mark.parametrize("tool", ["await_messages", "wait_task", "wait_tasks"])
def test_a_sleep_until_an_hour_keeps_the_computer_awake_unless_its_author_says_no(host, tmp_path, tool):
    """The choice stands where the hour is named; without an hour there is nothing to choose."""
    from ouroboros.tools import control_task_results as waits
    from tests.test_model_sleep import _ctx, _result

    _result(tmp_path, "kid")
    call = {"await_messages": waits._await_messages, "wait_task": lambda ctx, **args: waits._wait_for_task(ctx, "kid", **args),
            "wait_tasks": lambda ctx, **args: waits._wait_for_tasks(ctx, ["kid"], **args)}[tool]
    for chosen, expected in (({"timeout_sec": 7200}, rule.COMES), ({"wake_at": _iso(7200), "keep_awake": True}, rule.COMES),
                             ({"wake_after_sec": 7200, "keep_awake": False}, ""), ({"keep_awake": False}, "")):
        ctx = _ctx(tmp_path)
        assert json.loads(call(ctx, **chosen))["reason"] == "sleep_armed"
        assert ("keep_awake" in ctx._model_sleep) is (chosen.get("keep_awake") is False and "wake_after_sec" in chosen)
        _run(host, park={"reason": "sleep", "sleep": dict(ctx._model_sleep)})
        assert rule.unfinished(host.root) == expected, chosen


def test_the_wake_consciousness_names_itself_offers_the_same_choice(tmp_path, monkeypatch):
    from ouroboros.tools import control
    from supervisor import state

    for folder in ("state", "locks"):
        (tmp_path / folder).mkdir()
    state.init(tmp_path)
    state.save_state({"bg_consciousness_enabled": True})
    monkeypatch.setattr(stay_awake, "supported", lambda: True)
    ctx = SimpleNamespace(task_id="m1", pending_events=[], event_queue=None)

    def stored():
        return state.load_state()["consciousness_wake_target"].get("keep_awake")

    kept = control._set_next_wakeup(ctx, at="2099-01-01T09:00:00+03:00")
    assert kept.startswith("OK") and kept.endswith(stay_awake.UNTIL_THEN) and stored() is None
    appointed = datetime.datetime(2099, 1, 1, 6, tzinfo=datetime.timezone.utc).timestamp()
    state.update_state(lambda st: st.update({"consciousness_appointment_at": appointed, "consciousness_next_wake_at": appointed}))
    free = control._set_next_wakeup(ctx, at="2099-01-01T09:00:00+03:00", keep_awake=False)  # its human minded: the same hour again
    assert free.startswith("OK") and "asleep" not in free and stored() is False
    rhythm = control._set_next_wakeup(ctx, 1800)
    assert rhythm.startswith("OK") and "asleep" not in rhythm and stored() is False, "the interval holds no computer"
    monkeypatch.setattr(stay_awake, "supported", lambda: False)
    assert "asleep" not in control._set_next_wakeup(ctx, at="2099-01-02T09:00:00+03:00")
    state.update_state(lambda st: st.update({"bg_consciousness_enabled": False}))
    monkeypatch.setattr(stay_awake, "supported", lambda: True)
    assert " Once it is on: On mains power" in control._set_next_wakeup(ctx, at="2099-01-03T09:00:00+03:00")


def test_the_request_stands_on_battery_only_while_something_acts(host, monkeypatch):
    said, power = [], [False]
    monkeypatch.setattr(stay_awake, "supported", lambda: True)
    monkeypatch.setattr(stay_awake, "on_mains", lambda: power[0])
    monkeypatch.setattr(stay_awake, "hold", lambda: said.append("hold"))
    monkeypatch.setattr(stay_awake, "let_go", lambda: said.append("let go"))

    def looks(left, times=1):
        said.clear()
        monkeypatch.setattr(rule, "unfinished", lambda _root: left)
        for _ in range(times):
            rule.look(host.root)
        return list(said)

    assert looks(rule.ACTS) == ["hold"]
    assert looks("", rule.QUIET_LOOKS - 1) == []  # an answer may still be leaving, or coming to a request sent again
    assert looks("") == ["let go"]
    assert looks(rule.COMES, 2) == ["let go"] * 2  # an hour holds nothing on battery
    power[0] = None
    assert looks(rule.COMES) == ["let go"]  # nor on a supply nobody can name
    power[0] = True
    assert looks(rule.COMES) == ["hold"]
    assert looks(None, 5) == []  # a session nobody can observe neither renews nor ends it: the term does
    monkeypatch.setattr(stay_awake, "supported", lambda: False)
    assert looks(rule.ACTS) == []


@pytest.fixture
def system(monkeypatch):
    """The request without a system: what was asked and withdrawn, in order."""
    log = []

    def ask():
        number = sum(entry.startswith("ask") for entry in log) + 1
        log.append(f"ask {number}")
        return lambda: log.append(f"withdraw {number}")

    monkeypatch.setattr(stay_awake, "supported", lambda: True)
    monkeypatch.setattr(stay_awake, "_ask", ask)
    monkeypatch.setattr(stay_awake, "_held", None)
    yield log
    stay_awake.let_go()


def test_a_renewal_leaves_no_gap_and_a_forgotten_request_ends_by_itself(system, monkeypatch):
    stay_awake.hold()
    stay_awake.hold()
    assert system == ["ask 1"]
    monkeypatch.setattr(stay_awake, "_held", (time.monotonic() - stay_awake.TERM_SEC, stay_awake._held[1]))
    stay_awake.hold()
    assert system == ["ask 1", "ask 2", "withdraw 1"]
    stay_awake.let_go()
    stay_awake.let_go()
    assert system[3:] == ["withdraw 2"]
    monkeypatch.setattr(stay_awake, "TERM_SEC", 0.05)
    stay_awake.hold()
    deadline = time.monotonic() + 5
    while "withdraw 3" not in system and time.monotonic() < deadline:
        time.sleep(0.01)
    stay_awake.let_go()
    assert system[4:] == ["ask 3", "withdraw 3"]


def test_a_refusal_is_said_once_and_stops_nothing(monkeypatch, caplog):
    def refuse():
        raise OSError("no")

    monkeypatch.setattr(stay_awake, "_ask", refuse)
    monkeypatch.setattr(stay_awake, "_held", None)
    monkeypatch.setattr(stay_awake, "_refused", False)
    monkeypatch.setattr(stay_awake, "supported", lambda: False)
    stay_awake.hold()
    assert not caplog.records  # a server is not asked, so it refuses nothing
    monkeypatch.setattr(stay_awake, "supported", lambda: True)
    stay_awake.hold()
    stay_awake.hold()
    assert sum(record.levelname == "WARNING" for record in caplog.records) == 1
    assert stay_awake._held is None


@pytest.mark.skipif(sys.platform not in ("darwin", "win32"), reason="this system is asked only in a GNOME session")
def test_this_system_takes_and_forgets_the_request_by_name(monkeypatch):
    monkeypatch.setattr(stay_awake, "_held", None)
    monkeypatch.setattr(stay_awake, "supported", SUPPORTED)
    assert stay_awake.on_mains() in (True, False, None)

    def listed():  # this process's own: an Ouroboros at work on this Mac holds one of the same name
        said = subprocess.run(["pmset", "-g", "assertions"], capture_output=True, text=True, encoding="utf-8", timeout=30).stdout
        return any(f"pid {os.getpid()}(" in line and stay_awake.NAME in line for line in said.splitlines())

    stay_awake.hold()
    assert stay_awake._held is not None
    if sys.platform == "darwin":
        assert listed()
    stay_awake.let_go()
    if sys.platform == "darwin":
        assert not listed()


def test_only_a_gnome_session_is_asked_on_linux(monkeypatch, tmp_path):
    from ouroboros import platform_layer

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform_layer, "is_container_env", lambda: False)
    monkeypatch.setattr(stay_awake.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(stay_awake, "supported", SUPPORTED)
    for desktop, asked in (("ubuntu:GNOME", True), ("KDE", False), ("", False)):
        monkeypatch.setenv("XDG_CURRENT_DESKTOP", desktop)
        assert stay_awake.supported() is asked, desktop
        said = stay_awake.unattended_fact()
        assert ("Nothing keeps this computer awake" in said and "A server never sleeps" in said) is not asked
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "ubuntu:GNOME")
    monkeypatch.setattr(platform_layer, "is_container_env", lambda: True)
    assert not stay_awake.supported()
    assert "Nothing keeps the computer under this container awake" in stay_awake.unattended_fact()


BATTERY, ADAPTER, MOUSE = {"type": "Battery"}, {"type": "Mains"}, {"type": "Battery", "scope": "Device", "status": "Discharging"}
SUPPLIES = {
    "no battery at all": (True, {}),
    "a mouse's battery alone": (True, {"hid": MOUSE}),
    "plugged in and full": (True, {"BAT0": {**BATTERY, "status": "Full"}, "AC": {**ADAPTER, "online": "1"}}),
    "unplugged, and the battery does not say so": (False, {"BAT0": {**BATTERY, "status": "Unknown"}, "AC": {**ADAPTER, "online": "0"}}),
    "unplugged, with a phone on its port": (False, {"BAT0": {**BATTERY, "status": "Discharging"}, "AC": {**ADAPTER, "online": "0"},
                                                   "C1": {"type": "USB", "scope": "Device", "online": "1"}}),
    "one of two ports feeds it": (True, {"BAT0": BATTERY, "C1": {"type": "USB", "online": "0"}, "C2": {"type": "USB", "online": "2"}}),
    "no adapter listed, draining": (False, {"BAT0": {**BATTERY, "status": "Discharging"}}),
    "no adapter listed, charging": (True, {"BAT0": {**BATTERY, "status": "Charging"}}),
    "nothing says": (None, {"BAT0": {**BATTERY, "status": "Not charging"}}),
}


@pytest.mark.parametrize("scene", SUPPLIES)
def test_linux_mains_power_is_proven_never_assumed(monkeypatch, tmp_path, scene):
    expected, supplies = SUPPLIES[scene]
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(stay_awake, "_SUPPLIES", tmp_path / "supplies" if supplies else tmp_path / "absent")
    for name, facts in supplies.items():
        (tmp_path / "supplies" / name).mkdir(parents=True)
        for key, value in facts.items():
            (tmp_path / "supplies" / name / key).write_text(value + "\n", encoding="utf-8")
    assert stay_awake.on_mains() is expected


@pytest.mark.skipif(os.name == "nt", reason="a POSIX desktop's helper")
def test_a_gnome_session_that_refuses_costs_nothing_and_keeps_the_older_request(monkeypatch, tmp_path):
    """``gnome-session-inhibit`` starts its command only once the session agreed, so its exit alone would go unseen."""
    helper = tmp_path / "gnome-session-inhibit"
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(sys, "platform", "linux")
    started, popen = [], subprocess.Popen
    monkeypatch.setattr(stay_awake.subprocess, "Popen", lambda *a, **k: started.append(popen(*a, **k)) or started[-1])
    helper.write_text("#!/bin/sh\nexec cat\n", encoding="utf-8")
    helper.chmod(0o755)
    release = stay_awake._ask()
    assert started[0].poll() is None
    release()
    assert started[0].poll() == 0

    withdrawn = []
    monkeypatch.setattr(stay_awake, "supported", lambda: True)
    monkeypatch.setattr(stay_awake, "_refused", False)
    monkeypatch.setattr(stay_awake, "_held", (time.monotonic() - stay_awake.TERM_SEC, lambda: withdrawn.append(1)))
    helper.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    stay_awake.hold()
    assert started[1].poll() == 1 and stay_awake._refused and not withdrawn


@pytest.mark.parametrize("phase", [0, 7, 13, 19])
def test_two_dropped_requests_do_not_let_a_laptop_on_battery_go(host, monkeypatch, phase):
    """The mark of a wait outlives its last redial by a minute (``loop_transport``) while the model already answers."""
    from ouroboros.loop_transport import _TRANSIENT_BACKOFF_CAP_SEC

    said, start, clock = [], NOW(), [0.0]
    monkeypatch.setattr(stay_awake, "supported", lambda: True)
    monkeypatch.setattr(stay_awake, "on_mains", lambda: False)
    monkeypatch.setattr(stay_awake, "hold", lambda: said.append("hold"))
    monkeypatch.setattr(stay_awake, "let_go", lambda: said.append("let go"))
    monkeypatch.setattr(rule, "time", SimpleNamespace(time=lambda: start + clock[0]))
    _run(host, leases=[{"kind": "connection_wait", "until_ts": start + 4 + 8 + _TRANSIENT_BACKOFF_CAP_SEC}])
    for clock[0] in range(phase, 200, 20):
        rule.look(host.root)
    assert "let go" not in said and said[-1] == "hold"


def test_an_accepted_panic_or_quit_asks_for_nothing_more(host, monkeypatch):
    """Pressed while the duty looks: on a GNOME desktop a request is a helper process of its own."""
    from ouroboros import server_maintenance as sm

    said, pressed = [], []
    monkeypatch.setattr(stay_awake, "supported", lambda: True)
    monkeypatch.setattr(stay_awake, "hold", lambda: said.append("hold"))
    monkeypatch.setattr(sm.server_control, "panic_termination_requested", lambda: bool(pressed))
    _run(host)

    def duty():
        latch = threading.Lock()
        latch.acquire()
        sm._run_terminal_duty(host.root, "stay_awake", latch)
        return list(said)

    assert duty() == ["hold"]
    look = rule.unfinished
    monkeypatch.setattr(rule, "unfinished", lambda root: (pressed.append("panic"), look(root))[1])
    assert duty() == ["hold"], "accepted during the look"


def test_a_request_nothing_would_end_is_not_kept(monkeypatch):
    said = []
    monkeypatch.setattr(stay_awake, "supported", lambda: True)
    monkeypatch.setattr(stay_awake, "_held", None)
    monkeypatch.setattr(stay_awake, "_refused", True)
    monkeypatch.setattr(stay_awake, "_ask", lambda: lambda: said.append("withdrawn"))

    def no_thread(_timer):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Timer, "start", no_thread)
    stay_awake.hold()
    assert said == ["withdrawn"] and stay_awake._held is None


def test_the_mind_reads_what_unattended_work_meets_here(monkeypatch):
    monkeypatch.setattr(stay_awake, "supported", lambda: True)
    for power, word in ((True, "mains"), (False, "battery"), (None, "unknown")):
        monkeypatch.setattr(stay_awake, "on_mains", lambda power=power: power)
        said = stay_awake.unattended_fact()
        assert f"(now: {word})" in said and "closed lid" in said and "only with autostart on" in said


@pytest.mark.parametrize("handed", [False, True])
@pytest.mark.parametrize("ends", ["quit", "panic"])
def test_the_launcher_holds_through_a_restart_and_never_after_quit_or_panic(monkeypatch, handed, ends):
    """An idle computer past its own sleep time falls asleep the moment the old server's request ends with it."""
    import launcher
    from tests.test_launcher_generation_custody import Latch

    said, exits = [], [launcher.RESTART_EXIT_CODE, 0 if ends == "quit" else launcher.PANIC_EXIT_CODE]
    monkeypatch.setattr(launcher, "hold_computer_awake", lambda: said.append("hold"))
    monkeypatch.setattr(launcher, "_shutdown_event", Latch())
    monkeypatch.setattr(launcher, "_panic_exiting", threading.Event())

    class Server:
        pid = 1

        def wait(self):
            said.append("server ended")
            self.returncode = exits.pop(0)
            if not exits and ends == "quit":
                launcher._shutdown_event.set()

    def leave(*_a, **_k):
        raise SystemExit(0)

    for name, answer in {"_pre_generation_cleanup": None, "automatic_launch_allowed": True, "carried_panic_input": {},
                         "standing_panic": None, "_clear_port_file": True, "update_external_host": None,
                         "_await_generation_endpoint": None, "_retire_agent": None, "install_deps": True,
                         "sync_existing_repo_from_bundle": None, "launcher_sources_changed": False,
                         "_bootstrap_context": None}.items():
        monkeypatch.setattr(launcher, name, lambda *_a, _answer=answer, **_k: _answer)
    monkeypatch.setattr(launcher, "start_agent", lambda _port: said.append("server starts") or Server())
    monkeypatch.setattr(launcher, "_panic_exit", leave)
    monkeypatch.setattr(launcher.time, "sleep", lambda _sec: None)
    try:
        launcher.agent_lifecycle_loop(1, {} if handed else None)
    except SystemExit:
        assert ends == "panic"
    assert said == ["hold"] * handed + ["server starts", "server ended", "hold", "hold", "server starts", "server ended"]

    said.clear()  # a Panic or a Quit pressed while the restart reads Panic's input
    launcher._shutdown_event.clear()
    monkeypatch.setattr(launcher, "standing_panic", lambda *_a: launcher._shutdown_event.set())
    monkeypatch.setattr(launcher, "start_agent", lambda _port: None)
    monkeypatch.setattr(launcher, "stop_agent", lambda: None)
    launcher.agent_lifecycle_loop(1, {})
    assert said == []

    launcher._shutdown_event.clear()  # an old server nobody can confirm stopped: asked once, not at every retry
    retries = [[7], [7], [7]]

    def cleanup():
        if len(retries) == 1:
            launcher._shutdown_event.set()
        return retries.pop()

    monkeypatch.setattr(launcher, "standing_panic", lambda *_a: None)
    monkeypatch.setattr(launcher, "_pre_generation_cleanup", cleanup)
    launcher.agent_lifecycle_loop(1, {})
    assert said == ["hold"] and not retries
