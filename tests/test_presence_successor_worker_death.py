"""A worker that dies before its claimed Presence successor's start (#6772).

The slot keeps the event's original id, but ``run_presence_turn`` claims the
``presence_retry_next`` successor before writing its ``running`` row. Recovery
reading the slot id then finds the predecessor's quota refusal and publishes it
as if the dead worker had produced it, so the one-retry crash limit never
applies. A successor with no durable start is the dead worker's loss; a
successor that recorded its own terminal, or an event recorded as heard, is
not.
"""

from __future__ import annotations

import queue as stdqueue
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from ouroboros.presence_carrier import presence_seed_task
from ouroboros.presence_runner import _successor_id
from ouroboros.task_results import load_task_result, write_task_result
from supervisor import conversation_lane, task_reaper, workers
from supervisor.worker_health import _presence_successor_without_start, recover_confirmed_dead_worker
from tests.conversation_carrier_support import isolate_lane_pool, lane_row
from tests.test_conversation_lane_presence import _payload
from tests.test_presence_runner import _admission, _event


def _setup(tmp_path, monkeypatch, *, attempt=1, crashes=0):
    """A dead conversation-lane carrier holding the original id, whose predecessor
    refusal already links to a successor with no row of its own."""
    isolate_lane_pool(monkeypatch, tmp_path, spares=1)
    event = _event()
    seed = presence_seed_task(admission=_admission(), event=event, skill_name="telegram-bot",
                              event_payload=_payload(event), staged_files=[], gate_wait=True)
    seed["_attempt"], seed["_worker_crashes"] = attempt, crashes
    original, successor = seed["id"], _successor_id(seed["id"])
    identity = seed["metadata"]["presence_event_identity"]
    proof = {"kind": "first_round_engine_not_started", "task_id": original, "event_identity": identity,
             "reset_at": (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()}
    write_task_result(tmp_path, original, "failed", metadata={**seed["metadata"], "presence_retry_proof": proof},
                      reason_code="resource_refusal_no_resend", result="private diagnostic",
                      presence_retry_next=successor)
    slot = lane_row(workers, seed, wid=97)
    meta = workers.RUNNING[original]
    slot.proc = SimpleNamespace(pid=4242, is_alive=lambda: False, exitcode=0)
    slot.reaping = True
    events, dispatched, respawned = stdqueue.Queue(), [], []
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda *_a: None)
    monkeypatch.setattr(task_reaper, "_respawn_after_reap", lambda *a, **k: respawned.append(a))
    monkeypatch.setattr(workers, "get_event_q", lambda *a, **k: events)
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr(workers, "reconstruct_task_cost",
                        lambda *a, **k: {"cost_accounting_status": "unavailable", "cost_final": False})
    monkeypatch.setattr(conversation_lane, "dispatch_admitted_turn", lambda admitted: dispatched.append(admitted))
    return SimpleNamespace(root=tmp_path, seed=seed, original=original, successor=successor, identity=identity,
                           proof=proof, slot=slot, meta=meta, events=events, dispatched=dispatched,
                           respawned=respawned)


def _recover(world, *, attempt=1):
    recover_confirmed_dead_worker({"kind": "confirmed_dead_worker", "worker_id": 97, "worker": world.slot,
                                   "task_id": world.original, "meta": world.meta, "task": dict(world.meta["task"]),
                                   "attempt": attempt, "exitcode": 0, "drive_root": str(world.root)})


def _drained(world):
    events = []
    while True:
        try:
            events.append(world.events.get_nowait())
        except stdqueue.Empty:
            return events


def _predecessor_unchanged(world):
    row = load_task_result(world.root, world.original)
    assert row["status"] == "failed" and row["reason_code"] == "resource_refusal_no_resend"
    assert row["presence_retry_next"] == world.successor
    assert row["metadata"]["presence_retry_proof"] == world.proof


def test_first_death_before_successor_start_requeues_and_keeps_predecessor(tmp_path, monkeypatch):
    world = _setup(tmp_path, monkeypatch)
    assert _presence_successor_without_start(world.root, world.seed, world.original,
                                             load_task_result(world.root, world.original)) == (world.successor, {})
    _recover(world)
    # The loss counts against the successor's attempt: the lane re-admits at
    # attempt 2 with one crash recorded, and nothing publishes the old refusal.
    retry = workers.RUNNING[world.original]
    assert retry is not world.meta and retry["attempt"] == 2
    assert retry["task"]["_attempt"] == 2 and retry["task"]["_worker_crashes"] == 1
    assert [admitted["task"]["_worker_crashes"] for admitted in world.dispatched] == [1]
    assert world.events.empty() and world.respawned
    assert load_task_result(world.root, world.successor) is None
    _predecessor_unchanged(world)


def test_second_death_before_successor_start_exhausts_on_successor_not_predecessor(tmp_path, monkeypatch):
    world = _setup(tmp_path, monkeypatch, attempt=2, crashes=1)
    _recover(world, attempt=2)
    # Past the one retry, the successor (never started) terminalizes as a crash;
    # the predecessor's refusal and proof survive, and the slot's task_done
    # releases the conversation instead of re-publishing the old refusal.
    successor = load_task_result(world.root, world.successor)
    assert successor["status"] == "failed" and successor["reason_code"] == "worker_crash_retry_exhausted"
    assert successor["status_reconciled_from"] == "running"
    assert world.original not in workers.RUNNING
    [done] = [event for event in _drained(world) if event.get("type") == "task_done"]
    assert done["task_id"] == world.original and done["reason_code"] == "worker_crash_retry_exhausted"
    assert world.dispatched == [] and world.respawned
    _predecessor_unchanged(world)


def test_successor_that_recorded_its_own_refusal_keeps_it(tmp_path, monkeypatch):
    world = _setup(tmp_path, monkeypatch)
    own_proof = {"kind": "first_round_engine_not_started", "task_id": world.successor,
                 "event_identity": world.identity,
                 "reset_at": (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()}
    write_task_result(world.root, world.successor, "failed",
                      metadata={**world.seed["metadata"], "presence_retry_proof": own_proof},
                      reason_code="resource_refusal_no_resend", result="successor's own diagnostic")
    assert _presence_successor_without_start(world.root, world.seed, world.original,
                                             load_task_result(world.root, world.original)) is None
    _recover(world)
    # Its own terminal stands: no crash requeue, no crash terminal over it.
    assert load_task_result(world.root, world.successor)["metadata"]["presence_retry_proof"] == own_proof
    assert workers.RUNNING[world.original] is world.meta and world.dispatched == []
    assert any(event.get("type") == "task_done" and event.get("task_id") == world.original
               for event in _drained(world))
    _predecessor_unchanged(world)


def test_successor_with_no_start_but_event_heard_is_not_a_crash(tmp_path, monkeypatch):
    world = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr("ouroboros.place_arrivals.heard_replay",
                        lambda root, task_id, identity, *a, **k: SimpleNamespace(task_id=task_id)
                        if task_id == world.original else None)
    _recover(world)
    # A heard event settles silently without a successor start: recovery
    # publishes the predecessor's existing custody, it does not count a death.
    assert world.dispatched == [] and workers.RUNNING[world.original] is world.meta
    assert any(event.get("type") == "task_done" for event in _drained(world))
    _predecessor_unchanged(world)
