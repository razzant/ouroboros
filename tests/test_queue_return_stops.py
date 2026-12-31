"""Return synthetic publications through the import and restore owners. No worker or live stop input."""
from __future__ import annotations

import json

import pytest

from ouroboros import delegate_recovery, store_switch, working_checkpoint
from ouroboros.artifacts import store_actor_source_bytes
from ouroboros.task_results import load_task_result
from ouroboros.work_stop import SELECTION_KEY, current_stop, hold_fact, record_policy, stop_record
from supervisor import queue_return, queue_snapshot, queue_transfer, work_stop_migration
from tests._budget_pause_exact_helpers import _install_queue
from tests._queue_transfer import (
    ALIVE, INTENT, SNAP, _pause, _pending, _read, _results, _save, _switch, _task, _write,
)
from tests._queue_transfer import boot as boot
from tests._queue_transfer import _restore
from tests._queue_transfer import profile as profile
from tests._queue_transfer import root as root


def _source(root, tid, **facts):
    payload = {"task_id": tid, "task_attempt": 1, "retained_work_dispatch_protocol": 1,
               "messages": [{"role": "tool", "content": "already done", "tool_call_id": "one"}], **facts}
    return store_actor_source_bytes(root, tid, category="context_checkpoints", source_id="point",
                                    data=json.dumps(payload).encode(), extension="json", loose=True)


def _wait(root, tid, reason):
    wait = {"wait_id": "wait-" + tid, "reason": reason, "quiz_id": "question" if reason == "owner" else "",
            "review_binding": "review-id" if reason == "review" else ""}
    if reason == "sleep":
        wait["sleep"] = {"sleep_id": "sleep-" + tid, "mode": "warm", "senders": []}
    return {**wait, "task_attempt": 1, "state": "waiting", "source_ref": _source(root, tid, **wait)}


def _returning(tid, wait):
    return _task(tid, admitted_dispatch="possible",
                 _owner_wait_resume={**wait, "restart_transaction_id": "update"})


def _running(*tasks):
    return [{"id": task["id"], "task": task, "attempt": 1} for task in tasks]


@pytest.mark.parametrize("reason", ["owner", "review", "sleep"])
def test_update_wait_is_held_at_its_own_source_without_replay(root, monkeypatch, reason):
    wait = _wait(root, "waiting", reason)
    task = _returning("waiting", wait)
    _save(root, task)
    with pytest.raises(ValueError, match="_owner_wait_resume"):
        queue_transfer.freeze(root, intent=INTENT)
    _switch(root, _task("saved"))
    _save(root, task)
    _results(root, waiting={"status": "running", "task_attempt": 1, "chat_id": 1, "owner_wait": wait})
    queue_return.before_restore(root)
    assert current_stop(_pending(root)["waiting"])["door"] == "app_stop"
    rows = _restore(root, monkeypatch, "", "saved", "waiting")
    held = rows["waiting"]
    assert not held.get("_owner_wait_resume") and not held.get("_budget_pause_resume")
    card = load_task_result(root, "waiting", strict=True)
    if reason == "sleep":
        assert held["_budget_pause"]["checkpoint"]["pause_id"] == "sleep-" + wait["wait_id"]
        assert card["owner_wait"]["state"] == "retained"
    else:
        assert held["_attempt"] == 2 and card["owner_wait"] == wait
        source = held["_working_recovery"]
        assert source["source_kind"] == working_checkpoint.SOURCE_OWNER_WAIT
        assert source["from_attempt"] == 1 and source["source_ref"] == wait["source_ref"]
        state = working_checkpoint.recovery_source_for_task(root, held)
        assert state["wait_id"] == wait["wait_id"] and state["messages"][0]["content"] == "already done"
        assert state["review_binding"] == wait["review_binding"] and state["quiz_id"] == wait["quiz_id"]


@pytest.mark.parametrize("change", [{"wait_id": "other"}, {"task_attempt": 2}, {"task_attempt": True},
                                    {"reason": "review"}, {"state": "resumed"}, {"source_ref": {}},
                                    {"source_ref": _pause("other")["source_ref"]}])
def test_stale_wait_cannot_borrow_a_different_checkpoint(root, change):
    packet = _switch(root, _task("saved"))
    wait = _wait(root, "waiting", "owner")
    _save(root, _returning("waiting", wait))
    _results(root, waiting={"task_attempt": 1, "owner_wait": {**wait, **change}})
    before = queue_transfer.read_inputs(root)
    with pytest.raises(ValueError, match="wait"):
        queue_return.before_restore(root)
    assert packet.exists() and queue_transfer.read_inputs(root) == before


@pytest.mark.parametrize("reason,gap", [
    pytest.param("owner", "owner_wait_source_unavailable", id="question-early"),
    pytest.param("review", "pause_record_unreadable", id="review-late"),
    pytest.param("sleep", "pause_record_unreadable", id="sleep-late"),
])
def test_wait_read_gap_survives_conversion_until_resume(root, monkeypatch, reason, gap):
    from ouroboros.work_stop import continuation_refusal, refuse_continuation
    from supervisor import dispatch_choice, queue, state

    _switch(root)
    wait = _wait(root, "job", reason)
    task = _returning("job", wait)
    refusal = refuse_continuation(task, stop_record(
        "restore_refused:" + gap, held_at="earlier", binding={"root_task_id": "job", "pause_id": ""}))
    _save(root, task)
    _results(root, job={"status": "running", "task_attempt": 1, "chat_id": 1, "owner_wait": wait})
    queue_return.before_restore(root)
    joined = _pending(root)["job"]
    assert continuation_refusal(joined) == refusal and not joined.get(SELECTION_KEY)
    assert "restart_transaction_id" not in (joined.get("_owner_wait_resume") or {})
    held = _restore(root, monkeypatch, "", "job")["job"]
    assert continuation_refusal(held) == refusal and not held.get("_owner_wait_resume")
    assert dispatch_choice.choose(queue, 5.0) == []
    if reason == "sleep":
        assert held["_budget_pause"]["checkpoint"]["pause_id"] == "sleep-" + wait["wait_id"]
        return
    source = held["_working_recovery"]
    assert source["wait_id"] == wait["wait_id"] and source["source_ref"] == wait["source_ref"]
    assert source["from_attempt"] == 1 and held["_attempt"] == 2
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    with monkeypatch.context() as unreadable:
        unreadable.setattr(working_checkpoint, "recovery_source_for_task", lambda *_: {})
        assert not queue.resume_budget_paused_task("job")["ok"]
    assert continuation_refusal(held) == refusal and current_stop(held)
    assert queue.resume_budget_paused_task("job")["ok"]
    assert not continuation_refusal(held) and not current_stop(held)
    assert working_checkpoint.recovery_source_for_task(root, held)["wait_id"] == wait["wait_id"]


def test_read_gap_cannot_hide_wait_drift_or_import_a_restart_choice(root):
    packet = _switch(root)
    wait = _wait(root, "job", "owner")
    task = _returning("job", wait)
    refusal = {"reason": "restore_refused:pause_record_unreadable"}
    handoff = {**task["_owner_wait_resume"], "refusal": refusal}
    _results(root, job={"status": "running", "task_attempt": 1, "owner_wait": wait})
    for change in ({"quiz_id": "other"}, {"wait_id": "other"}, {"task_attempt": True},
                   {"source_ref": _pause("job")["source_ref"]}, {"resume_only_from": wait},
                   {"resume_receiver": ["old"]}, {"awaits_update": "old"},
                   {"refusal": {**refusal, "restart_choice": wait}}, {"refusal": None},
                   {"refusal": {**refusal, "root_task_id": "other"}}, {"refusal": {"reason": "panic_hold"}}):
        _save(root, {**task, "_owner_wait_resume": {**handoff, **change}})
        before = queue_transfer.read_inputs(root)
        with pytest.raises(ValueError, match="wait"):
            queue_return.before_restore(root)
        assert packet.exists() and queue_transfer.read_inputs(root) == before


def test_legacy_conversion_joins_both_lanes_once_inside_import(root, boot, monkeypatch):
    packet = _switch(root, _task("saved"))
    step = _read(packet / "receipt")["step"]
    _save(root, _task("active"), running=_running(_task("parked")), legacy=True)
    basis = {"project_id": "room", "frozen": True,
             "project": {"id": "room", "chat_id": 12, "routing_generation": 3, "routing_incarnation": "original",
                         "working_dir": "", "lifecycle": "active"}}
    pause = {**_pause("missing"), "source_ref": _source(root, "missing", pause_id="p")}
    limit = {"status": "budget_hold", "reason": "saved_work_hold", "stop_cause": "panic",
             "held_at": "before", "selected": False}
    _results(root, saved={"budget_pause": _pause("saved")}, active={"budget_pause": _pause("active")},
             parked={"status": "running", "budget_pause": _pause("parked")},
             missing={"status": "interrupted", "project_id": "room", "chat_id": 12,
                      "_project_admission": basis, "budget_pause": pause, "task_attempt": 1},
             old={"status": "interrupted", "resource_limit": limit, "chat_id": 1},
             done={"status": "completed", "resource_limit": limit},
             cancelled={"status": "cancel_requested", "budget_pause": _pause("cancelled")})
    ghost, calls = work_stop_migration._ghost, []

    def observed(card):
        calls.append(card["task_id"])
        return ghost(card)

    monkeypatch.setattr(work_stop_migration, "_ghost", observed)
    with monkeypatch.context() as importing:
        ready = store_switch.wait_ready

        def no_wait(path, timeout=None):
            assert timeout == 0
            return ready(path, timeout)

        importing.setattr(store_switch, "wait_ready", no_wait)
        outcome, _ = boot()
    assert outcome["status"] == "published", outcome
    assert sorted(calls) == ["missing", "old"]
    archive = packet.with_name("queue_returned-" + step["sha256"])
    changes = _read(archive / "applied" / "plan")["work_stop_migration"]
    assert sorted(c["task_id"] for c in changes if c["action"] == "queue_locator_restored") == ["missing", "old"]
    rows = _pending(root)
    assert set(rows) == {"saved", "active", "missing", "old"}
    assert [row["id"] for row in queue_transfer.read_inputs(root).snapshot["running"]] == ["parked"]
    assert rows["missing"]["_project_admission"] == basis and rows["missing"]["chat_id"] == 12
    assert rows["missing"]["_budget_pause"]["checkpoint"]["source_ref"] == pause["source_ref"]
    assert rows["missing"].get("admitted_dispatch") != "none" and not rows["missing"].get(SELECTION_KEY)
    assert current_stop(rows["old"])["release"] == "owner"
    queue_return.before_restore(root)
    assert sorted(calls) == ["missing", "old"]


@pytest.mark.parametrize("extra", [
    {"budget_pause": {**_pause("missing"), "state": "resume_granted"}},
    {"budget_pause": {**_pause("missing"), "grant": {"grant_id": "ambiguous"}}},
    {"resource_limit": {"status": "budget_hold", "reason": "saved_work_hold", "selected": True}},
])
def test_missing_legacy_locator_never_supplies_a_grant(root, extra):
    packet = _switch(root, _task("saved"))
    _save(root, legacy=True)
    _results(root, missing={"status": "interrupted", **extra})
    before = queue_transfer.read_inputs(root)
    with pytest.raises(ValueError, match="grant"):
        queue_return.before_restore(root)
    assert packet.exists() and queue_transfer.read_inputs(root) == before


def test_stamped_publications_never_discover_unrelated_pauses(root, monkeypatch):
    _switch(root, _task("saved"))
    _save(root, _task("active"))
    _results(root, missing={"status": "interrupted", "budget_pause": _pause("missing")})
    monkeypatch.setattr(work_stop_migration, "normalize_snapshot", lambda *_: pytest.fail("already stamped"))
    queue_return.before_restore(root)
    assert set(_pending(root)) == {"saved", "active"}


@pytest.mark.parametrize("door,crash", [("owner_restart", False), ("panic", True)])
def test_boot_door_after_providerless_return_wins_for_both_writers_and_both_lanes(root, monkeypatch, door, crash):
    _switch(root, _task("saved"), legacy=True, running=_running(_task("first")))
    _save(root, _task("active"), running=_running(_task("second")))
    _write(root / "state" / ALIVE, {"generation": "snapshot", "heartbeats": {"second": None}})
    pause = {**_pause("second"), "source_ref": _source(root, "second", pause_id="p")}
    _results(root, saved={}, active={},
             first={"status": "running", "task_attempt": 1, "owner_wait": _wait(root, "first", "review")},
             second={"status": "running", "task_attempt": 1, "budget_pause": pause})
    if crash:
        def interrupted(*_):
            raise OSError("lost after readback")

        with monkeypatch.context() as fault:
            fault.setattr(queue_return, "_retire", interrupted)
            with pytest.raises(OSError, match="lost after readback"):
                queue_return.before_restore(root, importing=True)
    queue_return.before_restore(root, importing=True)
    joined = queue_transfer.read_inputs(root).snapshot
    assert all(not hold_fact(row["task"]) for row in joined["running"])
    assert all(current_stop(row["task"])["door"] == "app_stop" for row in joined["pending"])
    rows = _restore(root, monkeypatch, door, "saved", "active", "first", "second")
    assert rows["first"]["_working_recovery"]["wait_id"] == "wait-first"
    assert rows["second"]["_budget_pause"]["checkpoint"]["source_ref"] == pause["source_ref"]
    durable = _pending(root)
    for tid, task in rows.items():
        hold = hold_fact(task)
        assert hold == hold_fact(durable[tid])
        card = load_task_result(root, tid, strict=True)
        assert card["status"] == "scheduled"
        assert all(card["resource_limit"][key] == value for key, value in hold.items() if key != "queue_return")
        if door == "panic":
            assert record_policy(hold)["cause"] == "panic" and hold["release"] == "owner"
        else:
            assert current_stop(task)["door"] == "owner_restart"


def test_original_stop_survives_another_transfer_and_new_work_before_resume(root, monkeypatch):
    with monkeypatch.context() as origin:
        origin.setattr(queue_transfer, "_door", lambda *_: "panic")
        _switch(root, _task("saved"), running=_running(_task("running")), legacy=True)
    _save(root, _task("active"))
    queue_return.before_restore(root)
    # Another transfer, still without a provider. No ordinary restore has parked the running attempt.
    intent = {**INTENT, "requested_at": "2026-01-02T00:00:00+00:00"}
    state = root / "state"
    _write(state / "switch_intent.json", intent)
    _write(state / "switch_receipt.json", {"intent": intent, "steps": {}})
    queue_transfer.freeze(root, intent=intent)
    step = queue_transfer.isolate(root, intent=intent)
    _write(state / "switch_receipt.json", {"intent": intent, "steps": {"queue": step}})
    queue_transfer.validate(root, intent=intent, step=step)
    (state / "switch_intent.json").unlink()
    queue_transfer._COLD.clear()
    _save(root, _task("new"))
    _results(root, running={"status": "running", "task_attempt": 1, "owner_wait": _wait(root, "running", "owner")})
    queue_return.before_restore(root)
    rows = _restore(root, monkeypatch, "owner_restart", "saved", "active", "running", "new")
    assert current_stop(rows["saved"])["release"] == current_stop(rows["running"])["release"] == "owner"
    assert current_stop(rows["active"])["door"] == current_stop(rows["new"])["door"] == "owner_restart"
    assert record_policy(load_task_result(root, "running")["resource_limit"])["cause"] == "panic"


def test_later_boot_upgrades_only_unreleased_returns_after_ordinary_publication(root, monkeypatch):
    _switch(root, _task("saved"))
    _results(root, saved={}, ordinary={})
    queue_return.before_restore(root)
    with monkeypatch.context() as first:
        rows = _restore(root, first, "", "saved")
    ordinary = stop_record("saved_work_hold", held_at="previous", binding={"door": "app_stop"})
    _save(root, rows["saved"], _task("ordinary", _budget_pause_hold=ordinary))
    assert "queue_return" not in _read(root / "state" / SNAP)
    later = _restore(root, monkeypatch, "panic", "saved", "ordinary")
    assert current_stop(later["saved"])["release"] == "owner"
    assert hold_fact(later["ordinary"]) == ordinary


@pytest.mark.parametrize("source", ["flag", "bytes", "unknown"])
def test_import_observes_legacy_restart_without_consuming_it(root, monkeypatch, source):
    packet = _switch(root, _task("saved"))
    _save(root, _task("active"))
    original = queue_transfer.read_inputs(root)

    def inspect(path, reader):
        if path.name == delegate_recovery._LEGACY_RESTART_FLAG:
            return {"unknown": False, "flag": object()}.get(source)
        return (delegate_recovery._LEGACY_RESTART_BYTE.encode(), {"id": 5}) if source == "bytes" else None

    monkeypatch.setattr(delegate_recovery, "_legacy_look", inspect)
    monkeypatch.setattr(delegate_recovery, "import_legacy_restart", lambda *_a, **_k: pytest.fail("consumed"))
    if source == "unknown":
        with pytest.raises(ValueError, match="legacy"):
            queue_return.before_restore(root)
        assert packet.exists() and queue_transfer.read_inputs(root) == original
    else:
        queue_return.before_restore(root)
        assert [current_stop(t)["door"] for t in _pending(root).values()] == ["owner_restart"] * 2


def test_failed_projection_cannot_acknowledge_a_stronger_door(root, monkeypatch):
    from supervisor import events_budget

    _switch(root, _task("saved"))
    _results(root, saved={})
    queue_return.before_restore(root)
    before = queue_transfer.read_inputs(root)
    q, _, _ = _install_queue(root, monkeypatch)

    def stronger(_, *, seen, receipt):
        seen.append(None)
        receipt.update(returns={}, restriction={})
        return "owner_restart"

    monkeypatch.setattr(delegate_recovery, "boot_door", stronger)
    monkeypatch.setattr(events_budget, "project_hold_result", lambda *_a, **_k: OSError("busy"))
    monkeypatch.setattr(queue_snapshot, "spend_queue_return", lambda *_: pytest.fail("acknowledged"))
    monkeypatch.setattr(queue_snapshot, "_owe_remote_stops", lambda *_: None)
    assert q.restore_pending_from_snapshot() == 0
    assert not q.PENDING and queue_transfer.read_inputs(root) == before
