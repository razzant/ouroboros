"""The mind's Stop reaches what the owner's Stop reaches: whoever still works below the task it names.

``cancel_task`` runs in the worker, where the supervisor's queue maps are out of
reach. A settled root whose helpers still run answered "Nothing to cancel" there,
while the owner's door treated the same root as still owned and cascaded over it;
a running helper was stopped alone, and the helpers it had started worked and spent
on for a result nobody would read. The Stop asks for the whole tree now, as the
owner's does; for a settled target the queue snapshot twin
(``task_status.task_subtree_has_live_queue_rows``) proves the subtree live. The
supervisor's existing custody (the ``cancel_task`` control event, or the intent
sweep when that event is lost) stops the live members while a settled root's own
result stays. Observe and delegated narrowing, and "completion wins" for a tree
with nothing live, are unchanged.
"""
from __future__ import annotations

import os
import queue as std_queue
import time
from types import SimpleNamespace

import pytest

from ouroboros import cancel_intents as ci
from ouroboros.task_results import STATUS_CANCELLED, STATUS_COMPLETED, STATUS_RUNNING, load_task_result, write_task_result
from ouroboros.tools.join_ledger import _cancel_task
from ouroboros.utils import utc_now_iso
from tests._cancel_intents_shared import _LiveProc, _reap_spawned_live_procs, stub_worker_retirement  # noqa: F401
from tests._cancel_intents_shared import qenv as _qenv
from tests._shared import write_queue_document

# Requested by name as a test parameter: re-bound through a module attribute (F811 otherwise).
qenv = _qenv

ROOT, HELPER = "root-done", "helper-live"


def _snapshot(drive, *, pending=(), running=(), stale=False):
    write_queue_document(drive / "state" / "queue_snapshot.json", {
        "ts": "2000-01-01T00:00:00Z" if stale else utc_now_iso(),
        "running": list(running), "pending": list(pending)})


def _row(task_id, root_id):
    return {"id": task_id, "task": {"id": task_id, "root_task_id": root_id, "parent_task_id": root_id}}


def _caller(drive, **metadata):
    return SimpleNamespace(task_id="mind-task", drive_root=drive, pending_events=[], event_queue=std_queue.Queue(),
                           task_metadata={"root_task_id": "mind-task", "delegation_role": "root", **metadata})


def _settled_root_with_a_live_helper(drive):
    write_task_result(drive, ROOT, STATUS_COMPLETED, result="the release is out", root_task_id=ROOT, chat_id=0)
    write_task_result(drive, HELPER, "scheduled", root_task_id=ROOT, parent_task_id=ROOT, chat_id=0)
    _snapshot(drive, pending=[_row(HELPER, ROOT)])


def _emitted(monkeypatch):
    events = []
    monkeypatch.setattr("ouroboros.tools.control._emit_control_event", lambda _ctx, evt: events.append(evt) or "live")
    return events


@pytest.mark.skipif(os.name == "nt", reason="posix sleepers")
@pytest.mark.parametrize("who", ["its_parent", "my_human"])
def test_stopping_a_running_helper_stops_the_helpers_it_started(qenv, monkeypatch, who):
    """A stops B to stop spending. C and D, whom B had started, ran on to their own end, and the answer did not name
    them. My human reads of it in the chat only when the Stop was their own: a helper's end is its parent's business."""
    from supervisor import terminal_delivery
    from supervisor.events_runtime_controls import _drive_cancel_task_event

    stub_worker_retirement(qenv.q, qenv.workers, monkeypatch)
    ends, said = [], []
    monkeypatch.setattr(qenv.q, "_emit_cancel_task_done", lambda _task, tid, **_k: ends.append(tid))
    monkeypatch.setattr(terminal_delivery, "deliver_unreviewed_salvage", lambda _root, _task, tid, **_k: said.append(tid))
    write_task_result(qenv.drive, "work-a", STATUS_RUNNING, chat_id=5, root_task_id="work-a", delegation_role="root")
    procs = {}
    for wid, (tid, parent) in enumerate([("helper-b", "work-a"), ("helper-c", "helper-b"), ("helper-d", "helper-b")]):
        lineage = {"parent_task_id": parent, "root_task_id": "work-a", "delegation_role": "subagent", "chat_id": 5}
        procs[tid] = _LiveProc()
        qenv.workers.WORKERS[wid] = SimpleNamespace(wid=wid, proc=procs[tid], busy_task_id=tid, reaping=False)
        qenv.q.RUNNING[tid] = {"task": {"id": tid, **lineage}, "worker_id": wid}
        write_task_result(qenv.drive, tid, STATUS_RUNNING, result="working", **lineage)
    _snapshot(qenv.drive, running=[{"id": tid, "task": meta["task"]} for tid, meta in qenv.q.RUNNING.items()])

    if who == "its_parent":
        events = _emitted(monkeypatch)
        caller = _caller(qenv.drive, root_task_id="work-a")
        caller.task_id = "work-a"
        reply = _cancel_task(caller, "helper-b", reason="no longer needed")
        assert "helpers and external runs it started stop with it" in reply, reply
        _drive_cancel_task_event(events[0], SimpleNamespace())
    else:
        ci.request_cancel(qenv.drive, "helper-b", source="http_cascade", scope=ci.SCOPE_CASCADE)
        assert qenv.q.drive_cancel_intent_scope("helper-b") == qenv.tl.CANCEL_CANCELLED

    assert not any(proc.is_alive() for proc in procs.values())
    assert {tid: load_task_result(qenv.drive, tid)["status"] for tid in procs} == dict.fromkeys(procs, STATUS_CANCELLED)
    assert load_task_result(qenv.drive, "work-a")["status"] == STATUS_RUNNING
    assert sorted(ends) == sorted(procs) and not ci.active_intents(qenv.drive)
    assert said == ([] if who == "its_parent" else ["helper-b"])


@pytest.mark.parametrize("ran, by", [(False, "me"), (True, "me"), (True, "my_human")])
def test_a_queued_work_that_i_alone_stop_is_no_news_for_the_chat(qenv, monkeypatch, ran, by):
    from ouroboros import cancel_intents as ci
    from supervisor import terminal_delivery

    said = []
    monkeypatch.setattr(terminal_delivery, "deliver_unreviewed_salvage", lambda _root, _task, tid, **_k: said.append(tid))
    monkeypatch.setattr(qenv.q, "_emit_cancel_task_done", lambda *_a, **_k: None)
    _emitted(monkeypatch)
    write_task_result(qenv.drive, "work-q", "scheduled", chat_id=5, root_task_id="work-q", delegation_role="root",
                      **({"started_at": "2026-12-25T06:00:00+00:00"} if ran else {}))
    qenv.q.PENDING[:] = [{"id": "work-q", "chat_id": 5, "root_task_id": "work-q", "_attempt": 1,
                          "admitted_dispatch": "possible" if ran else "none"}]
    _snapshot(qenv.drive, pending=[{"id": "work-q", "task": qenv.q.PENDING[0]}])
    if by == "me":
        _cancel_task(_caller(qenv.drive), "work-q", reason="not needed")
    else:
        ci.request_cancel(qenv.drive, "work-q", source="http_cascade", requested_by="owner", scope=ci.SCOPE_CASCADE)
    assert qenv.q.drive_cancel_intent_scope("work-q") == qenv.tl.CANCEL_CANCELLED
    assert load_task_result(qenv.drive, "work-q")["status"] == STATUS_CANCELLED and qenv.q.PENDING == []
    assert said == ([] if by == "me" else ["work-q"])


@pytest.mark.parametrize("driver", ["control_event", "intent_sweep"])
def test_a_settled_roots_live_helper_is_stopped_by_the_supervisors_custody(qenv, monkeypatch, driver):
    _settled_root_with_a_live_helper(qenv.drive)
    events = _emitted(monkeypatch)
    # Worker-shaped: the supervisor maps hold nothing; only the durable snapshot is read.
    assert qenv.q.PENDING == [] and qenv.q.RUNNING == {}
    reply = _cancel_task(_caller(qenv.drive), ROOT, reason="the release is out")
    assert reply.startswith(f"Cancel requested: {ROOT}") and "helpers and external runs stop with it" in reply, reply
    intent = ci.active_intent(qenv.drive, ROOT)
    assert (intent["task_id"], intent["scope"], intent["source"]) == (ROOT, ci.SCOPE_CASCADE, "agent_tool")
    assert [(event["type"], event["task_id"]) for event in events] == [("cancel_task", ROOT)]

    # Supervisor side: the helper is live in its own maps; the root left them when it settled.
    qenv.q.PENDING[:] = [{"id": HELPER, "chat_id": 0, "root_task_id": ROOT, "parent_task_id": ROOT, "depth": 1}]
    monkeypatch.setattr(qenv.q, "_emit_cancel_task_done", lambda *_a, **_k: None)
    if driver == "control_event":
        from supervisor.events_runtime_controls import _drive_cancel_task_event

        _drive_cancel_task_event(events[0], SimpleNamespace())
    else:
        # The event was lost: the watchdog re-feeds the durable intent as the cascade it records.
        qenv.tl.sweep_cancel_intents(now=time.time() + 3600)
    assert qenv.q.PENDING == []
    assert load_task_result(qenv.drive, HELPER)["status"] == STATUS_CANCELLED
    root = load_task_result(qenv.drive, ROOT)
    assert (root["status"], root["result"]) == (STATUS_COMPLETED, "the release is out"), "completion wins"
    assert ci.active_intent(qenv.drive, ROOT) is None, "the cascade's postcondition settled it"


def test_a_settled_root_with_nothing_live_still_has_nothing_to_cancel(tmp_path, monkeypatch):
    write_task_result(tmp_path, ROOT, STATUS_COMPLETED, result="done", root_task_id=ROOT)
    # Its own past row and another tree's helper are not a live subtree of this root.
    _snapshot(tmp_path, pending=[_row("other-helper", "other-root")])
    events = _emitted(monkeypatch)
    reply = _cancel_task(_caller(tmp_path), ROOT)
    assert "Nothing to cancel" in reply and STATUS_COMPLETED in reply
    assert ci.active_intent(tmp_path, ROOT) is None and events == []


@pytest.mark.parametrize("metadata", [
    pytest.param({"tool_profile": "local_readonly_subagent"}, id="delegated"),
    pytest.param({"initiator": "consciousness", "consciousness_autonomy": "observe"}, id="observe"),
])
def test_restricted_callers_still_cannot_stop_another_roots_helpers(tmp_path, monkeypatch, metadata):
    _settled_root_with_a_live_helper(tmp_path)
    events = _emitted(monkeypatch)
    reply = _cancel_task(_caller(tmp_path, **metadata), ROOT)
    assert "is not a child of this task" in reply
    assert ci.active_intent(tmp_path, ROOT) is None and events == []


def test_the_snapshot_twin_reads_only_the_roots_other_members_and_fails_open(tmp_path):
    from ouroboros.task_status import task_subtree_has_live_queue_rows as live

    assert live(tmp_path, ROOT) is True, "a missing snapshot proves nothing"
    _snapshot(tmp_path, running=[_row(ROOT, ROOT)], pending=[_row("other-helper", "other-root")])
    assert live(tmp_path, ROOT) is False
    _snapshot(tmp_path, running=[_row(HELPER, ROOT)])
    assert live(tmp_path, ROOT) is True
    _snapshot(tmp_path, pending=[_row(HELPER, ROOT)])
    assert live(tmp_path, ROOT) is True
    grandchild = {"id": "helper-c", "task": {"id": "helper-c", "root_task_id": ROOT, "parent_task_id": HELPER}}
    _snapshot(tmp_path, running=[grandchild])
    assert live(tmp_path, HELPER) is True, "an ended helper's own helper names it as its parent, never as its root"
    assert live(tmp_path, "helper-c") is False
    _snapshot(tmp_path, stale=True)
    assert live(tmp_path, ROOT) is True, "a stale snapshot proves nothing"


def test_an_exact_retry_replays_the_stop_after_its_helpers_ended(tmp_path, monkeypatch):
    _settled_root_with_a_live_helper(tmp_path)
    _emitted(monkeypatch)
    first = _cancel_task(_caller(tmp_path), ROOT, stop_action_id="stop-release-helpers")
    assert first.startswith(f"Cancel requested: {ROOT}") and "helpers and external runs stop with it" in first
    _snapshot(tmp_path)  # the helpers ended before the uncertain answer was retried
    again = _cancel_task(_caller(tmp_path), ROOT, stop_action_id="stop-release-helpers")
    assert "STOP_ACTION_CONFLICT" not in again and "(same Stop action replayed)" in again, again
    assert ci.active_intent(tmp_path, ROOT)["scope"] == ci.SCOPE_CASCADE
