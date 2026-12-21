"""Silence fixtures, and real child work answers its source's silence (no host role is minted)."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from ouroboros.task_results import write_task_result
from supervisor import queue, workers
from tests.test_silence_attention import attention as _attention, host as _host, observation

attention = _attention
host = _host


@pytest.fixture(autouse=True)
def no_external_effects(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("This test permits no network, subprocess or process signal")

    for path in ("socket.create_connection", "socket.socket.connect", "socket.socket.connect_ex",
                 "subprocess.Popen", "os.kill", "os.killpg"):
        monkeypatch.setattr(path, forbidden, raising=False)


def test_missing_platform_signal_symbol_is_still_forbidden(monkeypatch):
    import os

    monkeypatch.delattr(os, "killpg", raising=False)  # Windows has no such symbol.
    no_external_effects.__wrapped__(monkeypatch)
    with pytest.raises(AssertionError, match="no network, subprocess or process signal"):
        os.killpg(0, 0)


def _child(attention):
    """An ordinary helper of the silent root: real child work, not a host role."""
    attention.tick()
    attention.flush()
    return {"id": "child-work", "type": "task", "parent_task_id": "root", "root_task_id": "root",
            "delegation_role": "subagent", "chat_id": 7, "metadata": {}}


def _running(attention, task):
    if task in queue.PENDING:
        queue.PENDING.remove(task)
    attention.running[task["id"]] = {
        "task": task, "attempt": 1, "worker_id": 1,
        "started_at": 1000.0, "last_progress_at": 1000.0,
    }


def test_progress_after_clock_rollback_recovers_the_same_silence_episode(attention, monkeypatch):
    from supervisor import events_worker_reports

    def clock():
        return attention.clock[0]

    prior = clock() - 100
    assert events_worker_reports.note_progress({"ts": prior, "task_attempt": 1}, attention.meta, clock=clock) == prior
    attention.clock[0] += 1_000
    attention.tick()
    attention.flush()
    episode = observation(attention)
    assert episode["state"] == "pending_attention" and episode["last_progress_at"] == prior

    attention.clock[0] = prior - 600
    own_step = {"ts": clock() - 1, "task_attempt": 1}
    monkeypatch.setattr(events_worker_reports, "time", SimpleNamespace(time=clock))
    monkeypatch.setattr(events_worker_reports.LIVE_ROOT_COSTS, "fields", lambda *_a: {})
    events_worker_reports._beat({**own_step, "task_id": "root"}, _terminal_ctx(attention, []))
    assert attention.meta["last_heartbeat_at"] == own_step["ts"]
    assert events_worker_reports.note_progress({**own_step, "task_attempt": 2}, attention.meta, clock=clock) is None
    attention.tick()
    attention.flush()
    assert observation(attention)["state"] == "pending_attention"

    assert events_worker_reports.note_progress(own_step, attention.meta, clock=clock) == own_step["ts"]
    attention.tick()
    attention.flush()
    assert observation(attention)["episode_id"] == episode["episode_id"]
    assert observation(attention)["state"] == "progress_observed"
    assert observation(attention)["recovered_at"] == clock()


@pytest.mark.parametrize("retired", [True, False])
def test_child_settlement_rearms_source_for_real_work(attention, monkeypatch, retired):
    from supervisor.events_task_done import _handle_task_done
    from ouroboros.utils import append_jsonl

    child = _child(attention)
    episode = observation(attention)["episode_id"]
    _running(attention, child)
    source_time = attention.clock[0] - 10
    write_task_result(attention.root, child["id"], "completed", metadata=child["metadata"],
                      parent_task_id="root", root_task_id="root", delegation_role="subagent",
                      _terminal_observed=True,
                      _terminal_observed_at=datetime.fromtimestamp(source_time, timezone.utc).isoformat(),
                      result="Inspection finished; source custody remains.")
    if retired:
        attention.running.pop(child["id"])
    delivered = []
    ctx = SimpleNamespace(RUNNING=attention.running, WORKERS=workers.WORKERS, DRIVE_ROOT=attention.root,
                          append_jsonl=append_jsonl, send_with_budget=lambda *a, **k: True,
                          persist_queue_snapshot=queue.persist_queue_snapshot,
                          bridge=SimpleNamespace(push_log=delivered.append))
    monkeypatch.setattr("ouroboros.headless.terminal_task_files_ready", lambda *a, **k: True)
    _handle_task_done({"type": "task_done", "task_id": child["id"], "worker_id": 1,
                       "status": "completed", "task_type": "task", "_files_prepared_attempt": 1}, ctx)
    assert child["id"] not in attention.running
    assert any(row.get("type") == "task_done" and row["task_id"] == child["id"] for row in delivered)
    assert attention.meta["last_progress_at"] == source_time
    attention.tick()
    attention.flush()
    attention.clock[0] += 4000
    attention.tick()
    attention.flush()
    assert observation(attention)["episode_id"] != episode
    assert queue.PENDING == []


def test_pending_and_folded_child_activity_keep_their_own_progress(attention, monkeypatch):
    from supervisor import cognitive_operations, events_budget, events_worker_reports

    child = _child(attention)
    _running(attention, child)
    # No prior observation: the outstanding child's event must not hide new source silence.
    attention.meta.pop("silence_attention")
    source_time = attention.clock[0] - 10
    attention.bus.put({"type": "send_message", "task_id": child["id"], "chat_id": 7,
                       "text": "Inspection progress", "is_progress": True,
                       "ts": datetime.fromtimestamp(source_time, timezone.utc).isoformat()})
    attention.tick()
    assert not attention.meta.get("silence_attention")
    for module in (cognitive_operations, events_budget, events_worker_reports):  # the clocks that date a RUNNING row
        monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: attention.clock[0]))
    attention.drain()
    assert attention.running[child["id"]]["last_progress_at"] == source_time
    assert attention.meta["last_progress_at"] == 1000.0
    assert queue._subtree_progressing("root", attention.clock[0], 900) is True


@pytest.mark.parametrize("case", ["fresh", "old_attempt", "future_at_snapshot", "expired_at_decision"])
def test_due_tick_uses_the_bus_cut_before_rechecking_pending_child_progress(attention, monkeypatch, case):
    import time

    from supervisor import event_observation, queue_timeouts, silence_attention

    child = {"id": "child-work", "parent_task_id": "root", "root_task_id": "root", "chat_id": 7}
    _running(attention, child)
    attention.running[child["id"]]["attempt"] = 2
    # Silence becomes due during the trip to the bus, before any progress is served.
    attention.clock[0] = 1899.0
    reported = []
    monkeypatch.setattr(silence_attention, "observe", lambda _q, tid, *_args: reported.append(tid))
    monkeypatch.setattr(queue_timeouts, "_clocks", {"members": None, "due": 0.0})

    def bus_clock():
        assert attention.bus.mutex.locked()
        return attention.clock[0]

    monkeypatch.setattr(event_observation, "time", SimpleNamespace(time=bus_clock, monotonic=time.monotonic))
    reads = 0

    def pending(**window):
        nonlocal reads
        reads += 1
        attention.clock[0] = 1900.0
        source = 1901.0 if case == "future_at_snapshot" else 1900.0
        attention.bus.put({"type": "send_message", "task_id": child["id"], "is_progress": True,
                           "task_attempt": 1 if case == "old_attempt" else 2, "ts": source})
        snapshot = event_observation.pending_idle_observations(attention.bus, **window)
        attention.clock[0] = 2800.0 if case == "expired_at_decision" else 1901.0
        return snapshot

    queue_timeouts.enforce_due_task_timeouts(pending)
    assert reads == 1 and attention.bus.qsize() == 1
    assert attention.running[child["id"]]["last_progress_at"] == 1000.0
    assert set(reported) == (set() if case == "fresh" else {"root", child["id"]})


def test_off_queue_progress_landing_before_observe_measures_the_same_fresh_stamp(attention, monkeypatch):
    """llm_usage advances progress off the queue lock: when the fresh stamp lands between the
    timeout pass's idle read and observe, the window is measured against that same fresh stamp —
    no new episode opens for work that just progressed, and its open episode is answered."""
    from supervisor import silence_attention

    real_observe, landed = silence_attention.observe, {"advance": False}

    def interleaved(queue, task_id, meta, now, threshold):
        if landed["advance"]:
            meta["last_progress_at"] = now - 10.0  # the telemetry lane lands after the pass read its copy
        return real_observe(queue, task_id, meta, now, threshold)

    monkeypatch.setattr(silence_attention, "observe", interleaved)
    attention.clock[0] += 4000  # the stale stamp is far past the 900 s window: an episode opens
    attention.tick()
    attention.flush()
    episode = observation(attention)["episode_id"]
    assert observation(attention)["state"] == "pending_attention"

    landed["advance"] = True
    attention.clock[0] += 4000  # idle again on the stale copy; the fresh stamp lands before observe
    attention.tick()
    attention.flush()
    row = observation(attention)
    assert row["episode_id"] == episode and row["state"] == "progress_observed"
    assert attention.meta["last_progress_at"] == attention.clock[0] - 10.0


def _terminal_ctx(attention, delivered):
    from ouroboros.utils import append_jsonl

    return SimpleNamespace(RUNNING=attention.running, PENDING=queue.PENDING, WORKERS=workers.WORKERS,
                           DRIVE_ROOT=attention.root, append_jsonl=append_jsonl,
                           send_with_budget=lambda *a, **k: True,
                           persist_queue_snapshot=queue.persist_queue_snapshot,
                           bridge=SimpleNamespace(push_log=delivered.append))


def _publication_stamp(attention):
    return datetime.fromtimestamp(attention.clock[0], timezone.utc).isoformat()


def _journaled_terminals(attention, task_id):
    path = attention.root / "logs" / "events.jsonl"
    return [row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
            if row.get("type") == "task_done" and row.get("task_id") == task_id]


@pytest.mark.parametrize("producer", ["pending_deadline", "running_reap", "cancelled", "preparing_cancel"])
def test_withdrawn_child_terminal_protects_ancestors_during_inbox_pass(attention, monkeypatch, producer):
    from ouroboros import cancel_intents
    from ouroboros.server_liveness import drain_worker_events
    from ouroboros.task_results import load_task_result
    from ouroboros.terminal_time import terminal_time_fact
    from supervisor import cancel_publication, events, events_task_done, task_reaper, worker_health

    # The pre-start deadline withdraws PENDING after put; the running reap can publish
    # after RUNNING has gone. In either case the consumer cannot find the child there.
    middle = {"id": "middle", "parent_task_id": "root", "root_task_id": "root", "chat_id": 7,
              "delegation_role": "subagent"}
    child = {"id": "child-work", "type": "task", "chat_id": 7, "parent_task_id": "middle",
             "root_task_id": "root", "delegation_role": "subagent"}
    _running(attention, middle)
    write_task_result(attention.root, "middle", "running", parent_task_id="root",
                      root_task_id="root", delegation_role="subagent")
    published_at, epoch = _publication_stamp(attention), attention.clock[0]
    monkeypatch.setattr("ouroboros.task_results.utc_now_iso", lambda: published_at)
    preparing = producer == "preparing_cancel"
    cancelled = producer == "cancelled"
    status = "requested" if preparing else "cancelled" if cancelled else "failed"
    stored = write_task_result(attention.root, child["id"], status, _cancel_observed=cancelled,
                               **({"workspace_preparation": {"phase": "copying"}} if preparing else {}),
                               reason_code="cancelled" if cancelled else "" if preparing else "deadline",
                               parent_task_id="middle", root_task_id="root", delegation_role="subagent")
    monkeypatch.setitem(events.EVENT_HANDLERS, "noise", lambda *_args: None)
    attention.bus.put({"type": "noise", "task_id": "other"})
    for module in (worker_health, task_reaper):
        monkeypatch.setattr(module, "utc_now_iso", lambda: _publication_stamp(attention))
    if producer == "pending_deadline":
        queue.PENDING.append(child)
        assert worker_health._emit_task_done_terminal(child, child["id"], reason_code="deadline")
        queue.PENDING.remove(child)
    elif cancelled:
        sparse = {key: value for key, value in child.items() if key != "parent_task_id"}
        queue._emit_cancel_task_done(cancel_publication.with_terminal_parent(sparse, stored), child["id"])
    elif preparing:
        monkeypatch.setattr(cancel_publication, "utc_now_iso", lambda: _publication_stamp(attention))
        cancel_intents.request_cancel(attention.root, child["id"], reason="Stop during copy", source="test")
        assert queue.cancel_task_custody(child["id"]) == queue.CANCEL_CANCELLED
        result = load_task_result(attention.root, child["id"])
        assert result["status"] == "cancelled" and terminal_time_fact(result)["source"] == "unknown"
        assert result["workspace_preparation"]["phase"] == "copying"
    else:
        task_reaper._emit_reap_task_done(workers, child, child["id"], "task", "deadline", {}, {})
    ctx = _terminal_ctx(attention, delivered := [])
    monkeypatch.setattr("ouroboros.headless.terminal_task_files_ready", lambda *a, **k: True)
    monkeypatch.setattr(events_task_done, "utc_now_iso", lambda: _publication_stamp(attention))
    attention.clock[0] += 11

    liveness = [0.0, {}, 0.0, None]
    assert drain_worker_events(attention.bus, ctx, liveness, on_restart=lambda *_args: None,
                               inbox_pending=lambda: True)
    assert attention.bus.qsize() == 1 and not delivered
    assert child not in queue.PENDING and child["id"] not in attention.running
    attention.tick()
    attention.flush()
    assert not observation(attention)
    assert not (load_task_result(attention.root, "middle") or {}).get("silence_attention")

    if preparing:
        # A yielded control keeps its first publication stamp and original ingress sequence.
        [(frame, put_at, _, seq)] = attention.bus.drain(1)
        assert frame["ts"] == published_at
        attention.bus.restore_front(seq)
        [(returned, original_put_at, _, original_seq)] = attention.bus.drain(1)
        assert (returned, original_put_at, original_seq) == (frame, put_at, seq)
        attention.bus.restore_front(seq)
        # Re-entering custody over the committed result doesn't mint a new terminal frame or clock.
        assert queue.cancel_task_custody(child["id"]) == queue.CANCEL_ALREADY_SETTLED
        assert attention.bus.qsize() == 1

    drain_worker_events(attention.bus, ctx, liveness, on_restart=lambda *_args: None)
    [logged] = _journaled_terminals(attention, child["id"])
    assert logged["parent_task_id"] == "middle" and logged["root_task_id"] == "root"
    assert logged["ts"] == (_publication_stamp(attention) if cancelled else published_at)
    assert logged["logged_at"] == _publication_stamp(attention)
    assert attention.running["middle"]["last_progress_at"] == epoch
    assert any(row.get("type") == "task_done" and row["task_id"] == child["id"] for row in delivered)
    attention.clock[0] += 901
    attention.tick()
    attention.flush()
    assert observation(attention)["state"] == "pending_attention"
    assert (load_task_result(attention.root, "middle") or {})["silence_attention"]["state"] == "pending_attention"


def test_crash_terminal_file_recovery_keeps_first_publication_time(attention, monkeypatch):
    from ouroboros.server_liveness import drain_worker_events
    from supervisor import events_task_done, task_reaper, worker_health

    child = _child(attention)
    _running(attention, child)
    write_task_result(attention.root, child["id"], "failed", metadata=child["metadata"],
                      parent_task_id="root", root_task_id="root", delegation_role="subagent",
                      result="Worker crashed; its bounded retry was exhausted.")  # no terminal_time fact
    monkeypatch.setattr(worker_health, "utc_now_iso", lambda: _publication_stamp(attention))
    monkeypatch.setattr(events_task_done, "utc_now_iso", lambda: _publication_stamp(attention))
    monkeypatch.setattr("ouroboros.headless.prepare_terminal_task_files", lambda *_args: {"terminal_source_present": True})
    monkeypatch.setattr("ouroboros.headless.terminal_task_files_ready", lambda *_args: True)
    published_at, epoch = _publication_stamp(attention), attention.clock[0]
    assert worker_health._emit_task_done_terminal(child, child["id"], reason_code="worker_crash_retry_exhausted")
    ctx, liveness = _terminal_ctx(attention, delivered := []), [0.0, {}, 0.0, None]
    drain_worker_events(attention.bus, ctx, liveness, on_restart=lambda *_args: None)
    job = queue._reap_queue.get_nowait()
    assert job["kind"] == "terminal_file_recovery" and not delivered

    attention.clock[0] += 4000
    task_reaper._recover_terminal_files(job)
    drain_worker_events(attention.bus, ctx, liveness, on_restart=lambda *_args: None)
    [logged] = _journaled_terminals(attention, child["id"])
    assert logged["ts"] == published_at and logged["logged_at"] == _publication_stamp(attention)
    assert logged["parent_task_id"] == logged["root_task_id"] == "root"
    assert child["id"] not in attention.running
    assert attention.meta["last_progress_at"] == epoch
