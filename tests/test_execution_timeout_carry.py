"""#939/#1183: a crash retry's time carry and fence release through the real producers.

The worker-crash retry (``worker_health``) is driven by the real dead-worker job,
the real enqueue and the real ``assign_tasks``; the worker side builds its clock
from the row it was actually sent, through the real agent start seam. A preserved original start already spans the
dead attempt, so nothing is added again; a fresh start carries the ended total
once. The dead attempt's own acceptance fence never refuses its retry.

#3814: a dead attempt whose pause source or returned checkpoint lies in an archive that cannot answer now waits as an
ordinary PENDING row (a settling pause, a successor's exact digest). A boot reads an archive that answers at its own
load, outside Q; one it deferred, only the host's ``archive_recovery`` duty reads, off the loop, and no publication or
assignment reads either.
"""
from __future__ import annotations

import contextlib
import copy
import json
import threading
import time
from types import SimpleNamespace

from tests.worker_pool_support import affirm_ready

import pytest

from ouroboros.model_wait import execution_elapsed_seconds
from ouroboros.task_results import write_task_result
from tests._execution_clock_seams import capture_start
from tests.test_retained_work_recovery import _saved
from tests.test_worker_crash_retry import _isolate_worker_crash_state, _reserved_job  # noqa: F401



def _fake_clock(monkeypatch):
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    monkeypatch.setattr(time, "monotonic", lambda: clock[0] - 1_000_000)
    return clock


def _assign_one(workers, state, monkeypatch, wid=7):
    sent = []
    workers.WORKERS[wid] = affirm_ready(SimpleNamespace(wid=wid, busy_task_id=None, reaping=False,
                                           in_q=SimpleNamespace(put=lambda row: sent.append(copy.deepcopy(row)))))
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    monkeypatch.setattr(workers, "repo_writer_task_allowed", lambda task: True)  # no repository writer here
    import supervisor.queue as q

    monkeypatch.setattr(q, "persist_queue_snapshot", lambda **_k: True)  # the claim needs a confirmed snapshot
    workers.assign_tasks()
    return [row for row in sent if row.get("type") != "worker_quiescence"]


@pytest.mark.parametrize("bounded", [True, False], ids=["task-budget", "legacy-global"])
@pytest.mark.parametrize("queue_delay", [0, 600])
@pytest.mark.parametrize("saved_work", [True, False], ids=["preserved-origin", "fresh-start"])
def test_crash_retry_carries_execution_once_through_assignment(tmp_path, monkeypatch, saved_work, queue_delay, bounded):
    import supervisor.queue as q
    import supervisor.state as state
    import supervisor.workers as W
    from supervisor.worker_health import recover_confirmed_dead_worker

    clock = _fake_clock(monkeypatch)
    job, _events = _reserved_job(tmp_path, monkeypatch, exitcode=1, attempt=1)
    pending = []  # one fresh queue list shared by both modules, as init_queue_refs binds it in production
    monkeypatch.setattr(W, "PENDING", pending)
    monkeypatch.setattr(q, "PENDING", pending)
    task_id, meta = job["task_id"], job["meta"]
    for row in (job["task"], meta["task"]):
        if bounded:
            row["execution_timeout_sec"] = 900
    write_task_result(tmp_path, task_id, "running")
    if saved_work:
        _saved(tmp_path, task_id, 1)  # the cognition checkpoint's original start is now - 100
        meta["started_at"] = clock[0] - 100
    else:
        meta["started_at"] = clock[0] - 300
    # A confirmed quota wait the supervisor saw AFTER the checkpoint; still open at its last observation.
    meta["model_wait_quota_clock"] = {"revision": 4, "elapsed_sec": 40.0, "observed_at": clock[0] - 10, "active": True}
    monkeypatch.setattr(W, "reconstruct_task_cost", lambda *_a, **_k: {"cost_accounting_status": "available"})
    recover_confirmed_dead_worker(job)
    [retry] = [row for row in q.PENDING if row["id"] == task_id]
    ended_total = (100 if saved_work else 300) - 40
    if bounded:
        assert retry["_execution_handoff_sec"] == pytest.approx(ended_total)  # closed at the observation, not now
    else:
        assert "_execution_handoff_sec" not in retry
    assert retry.get("_execution_consumed_sec", 0) == 0
    if saved_work:
        clock_fact = retry["_working_recovery"]["model_wait_quota_clock"]
        assert clock_fact["revision"] == 4 and clock_fact["active"] is False
    clock[0] += queue_delay  # the retry waits for a worker
    sent = _assign_one(W, state, monkeypatch)
    assert [row["id"] for row in sent] == [task_id]
    running = W.RUNNING[task_id]
    assert "_execution_handoff_sec" not in running["task"]
    if saved_work:
        assert running["task"].get("_execution_consumed_sec", 0) == 0  # the original start spans attempt 1
        assert running["started_at"] == pytest.approx(retry["_working_recovery"]["started_at"])
    else:
        assert running["task"].get("_execution_consumed_sec", 0) == pytest.approx(ended_total if bounded else 0)
        assert running["started_at"] == clock[0]
    captured = capture_start(sent[0], tmp_path, monkeypatch)
    waiter = captured.waiter
    clock[0] += 10
    assert waiter.executed_seconds() == pytest.approx(execution_elapsed_seconds(running, clock[0]), abs=1e-6)
    expected = ended_total + 10 if bounded else (ended_total + queue_delay + 10 if saved_work else 10)
    assert execution_elapsed_seconds(running, clock[0]) == pytest.approx(expected)
    assert waiter.executed_seconds() == pytest.approx(expected)
    if saved_work and bounded:
        from ouroboros.working_checkpoint import load_recovery
        from ouroboros.owner_wait import restore_continuation_state

        ctx = captured.ctx
        saved = load_recovery(ctx)
        restore_continuation_state(SimpleNamespace(_ctx=ctx), saved, [], {}, {}, set())
        # A subsequent pause reads this carrier from the restored loop context.
        assert ctx._budget_paused_sec == pytest.approx(queue_delay)
        assert waiter.executed_seconds() == pytest.approx(expected)


def _packed_working_checkpoint(tmp_path, monkeypatch, *, pending_call=False):
    from ouroboros import evidence_packs as packs
    from ouroboros import working_checkpoint as wc
    from tests import _legacy_packs as legacy
    from tests.test_working_checkpoint_shared import _manifest, _state_fixture

    job, _events = _reserved_job(tmp_path, monkeypatch)
    task_id = job["task_id"]
    write_task_result(tmp_path, task_id, "running", task_attempt=1, admitted_dispatch_attempt=1)
    _, limit = _state_fixture(tmp_path, task_id, rounds=2)
    if pending_call:
        limit.messages.append({"role": "assistant", "content": None, "tool_calls": [{
            "id": "inflight", "type": "function", "function": {"name": "write_file", "arguments": "{}"},
        }]})
    assert wc.save_round(limit, "pre_effect" if pending_call else "post_batch")
    checkpoint = wc.checkpoint_path(tmp_path, task_id, 1)
    expected = wc.read_working(tmp_path, task_id, 1)[1]["messages"]
    legacy.as_an_earlier_body_wrote_it(tmp_path)  # only another task's pack can then hold the part
    part = _manifest(tmp_path, task_id)["shared_parts"][0]
    ref = {key: part[key] for key in ("sha256", "kind", "size")}
    raw = packs.blob_bytes(tmp_path, {**ref, "encoding": "gzip"})
    legacy.write_pack(tmp_path, "other-task", 1, [{**ref, "data": raw}])
    packs.ensure_index(tmp_path)
    (tmp_path / "observability" / "blobs" / f"{part['sha256']}.json.gz").unlink()
    assert wc.read_working(tmp_path, task_id, 1)[1]["messages"] == expected
    return job, checkpoint, expected


def _lose_other_tasks_pack(root):
    """Delete ``other-task.xz``, the only copy of the checkpoint's packed part: its working state is proven lost.

    An indexed member read keeps this process's forward cursor (``evidence_packs._reader``) open on its pack between
    lookups, and the fixture's own completed read left one here. Windows refuses to unlink a file a handle holds
    (WinError 32): with no read in flight, close just that reader, then delete the real file."""
    from ouroboros import evidence_packs as packs
    from tests._packed_read_probe import release_pack_readers

    directory = packs.packs_dir(root)
    assert release_pack_readers(directory) == 1  # this root's one pack, open since the fixture's read
    (directory / packs.pack_name("other-task", 1)).unlink()


UNAVAILABLE_REASON = {"busy": "busy", "rebuild": "damaged"}  # how ``_index_cannot_answer`` makes the read unknown


@contextlib.contextmanager
def _index_cannot_answer(root, how):
    """#3814: where a packed part lies cannot be learned now. ``busy``: the index lock is held past a zero wait;
    ``rebuild``: the index file is gone (reason ``damaged``) until the packing pass's builder rebuilds it on exit."""
    from ouroboros import evidence_packs as packs
    from ouroboros import store

    if how == "busy":
        with store.name_lock(root, packs.INDEX_LOCK_NAME, timeout_sec=0), store.acquisition_budget(0):
            yield
        return
    (packs.packs_dir(root) / packs.INDEX_NAME).unlink()
    with store.acquisition_budget(0):
        yield
    packs.ensure_index(root)  # the index builder, as the packing pass ran it


@pytest.mark.parametrize("index", ["readable", "busy", "rebuild"],
                         ids=["index-readable", "index-busy", "index-rebuild"])
def test_crash_retry_waits_for_a_checkpoint_part_in_another_tasks_pack(tmp_path, monkeypatch, index):
    from contextlib import nullcontext

    from ouroboros import evidence_packs as packs
    from ouroboros import store
    from ouroboros import working_checkpoint as wc
    from supervisor import queue, state, workers
    from supervisor.worker_health import recover_confirmed_dead_worker

    job, checkpoint, expected = _packed_working_checkpoint(tmp_path, monkeypatch)
    task_id = job["task_id"]
    rolling = checkpoint.read_bytes()

    index_busy = index != "readable"  # either reason: the index cannot answer now
    guard = _index_cannot_answer(tmp_path, index) if index_busy else nullcontext()
    monkeypatch.setattr("ouroboros.runtime_limits.get_max_workers", lambda: 1)
    with guard, store.acquisition_budget(0):
        if index_busy:
            with pytest.raises(packs.EvidenceUnavailable) as error:
                wc.read_working(tmp_path, task_id, 1)
            assert error.value.reason == UNAVAILABLE_REASON[index]
        recover_confirmed_dead_worker(job)
        workers.respawn_worker.assert_called_once_with(job["worker_id"], expected_worker=job["worker"])
        assert task_id not in workers.RUNNING
        [waiting] = queue.PENDING
        assert waiting["_working_recovery"]["pending_rolling_sha256"]
        assert waiting["_attempt"] == 2 and checkpoint.read_bytes() == rolling
        workers.WORKERS.clear()  # the normal respawn above is a fake in this fixture
        queue.enqueue_task({"id": "healthy", "type": "task", "chat_id": 1, "text": "go"})
        [healthy] = _assign_one(workers, state, monkeypatch)
        assert healthy["id"] == "healthy"
        workers.RUNNING.pop("healthy")
        workers.WORKERS.clear()
    _archive_recovery(queue)
    [task] = _assign_one(workers, state, monkeypatch, wid=7)
    assert (task["id"], task["_attempt"]) == (task_id, 2)
    source = wc.recovery_source_for_task(tmp_path, task)
    assert source["messages"] == expected


@pytest.mark.parametrize("outcome", ["available", "busy", "rebuild", "changed-wrapper", "lost-packed-part"])
def test_restart_return_keeps_its_exact_checkpoint_before_a_worker_gets_it(tmp_path, monkeypatch, outcome):
    from contextlib import nullcontext

    from ouroboros import store
    from ouroboros import working_checkpoint as wc
    from supervisor import queue, state, workers
    from supervisor.restart_retention import recover_saved_running

    job, checkpoint, expected = _packed_working_checkpoint(tmp_path, monkeypatch)
    task_id = job["task_id"]
    job["task"]["execution_timeout_sec"] = job["meta"]["task"]["execution_timeout_sec"] = 900
    job["meta"]["started_at"] = time.time() - 20
    queue.RUNNING.clear()  # absent after the restart; the snapshot still has job['meta']
    workers.WORKERS.clear()
    lock = (nullcontext() if outcome == "available"
            else _index_cannot_answer(tmp_path, "rebuild" if outcome == "rebuild" else "busy"))
    with lock, store.acquisition_budget(0):
        [row] = recover_saved_running([job["meta"]], tmp_path, transaction={"return_ids": [task_id]}, cause="restart")
        assert row["_attempt"] == 2 and row["_execution_handoff_sec"] >= 20
        queue.PENDING.append(row)
        if outcome != "available":
            digest = row["_working_recovery"]["pending_rolling_sha256"]
            _archive_recovery(queue)  # the index still cannot answer: the exact digest keeps waiting
            assert row["_working_recovery"]["pending_rolling_sha256"] == digest
            assert not _assign_one(workers, state, monkeypatch)
            assert queue.PENDING == [row]
            assert checkpoint.is_file()
    if outcome in {"changed-wrapper", "lost-packed-part"}:
        if outcome == "changed-wrapper":
            checkpoint.write_bytes(b"{")
        else:
            rolling = checkpoint.read_bytes()
            _lose_other_tasks_pack(tmp_path)
            assert checkpoint.read_bytes() == rolling
    if outcome != "available":
        assert not _assign_one(workers, state, monkeypatch)  # assignment reads no archive (#3814)
        _archive_recovery(queue)
    if outcome in {"changed-wrapper", "lost-packed-part"}:
        assert not _assign_one(workers, state, monkeypatch)
        assert queue.PENDING == [row]
        assert row["_working_recovery"].get("unavailable_rolling_sha256")
        from ouroboros.work_stop import continuation_refusal
        assert continuation_refusal(row)["refusal_basis"] == "saved_work_unverified"
        return
    [launched] = _assign_one(workers, state, monkeypatch)
    assert (launched["id"], launched["_attempt"]) == (task_id, 2)
    assert wc.recovery_source_for_task(tmp_path, launched)["messages"] == expected
    assert not _assign_one(workers, state, monkeypatch, wid=8)


@pytest.mark.parametrize("index", ["busy", "rebuild"])
def test_crash_during_pausing_keeps_the_unreadable_checkpoint_until_exact_park(tmp_path, monkeypatch, index):
    """#3814: a worker that dies while its pause is still pausing, its working state in a pack the index cannot place
    now, leaves the same attempt as an ordinary PENDING row settling under the observed death time: never dispatched
    or granted while other work launches. The archive recovery duty then parks that pause at that time."""
    from ouroboros import budget_pause
    from supervisor import queue, state, workers
    from supervisor.queue_snapshot import archive_recovery_owed
    from supervisor.restart_retention import settling_pause
    from supervisor.worker_health import recover_confirmed_dead_worker

    job, checkpoint, expected = _packed_working_checkpoint(tmp_path, monkeypatch)
    task_id = job["task_id"]
    budget_pause.set_budget_pause(tmp_path, task_id, {
        "pause_id": "exact-seed", "state": budget_pause.STATE_PAUSING, "reason": "budget",
        "task_attempt": 1, "source_ref": None,
    })
    def park_events():
        path = tmp_path / "logs" / "events.jsonl"
        if not path.exists():
            return []
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        return [row for row in rows if row.get("task_id") == task_id
                and row.get("type") in {"budget_scope_paused", "budget_pause_park_superseded"}]

    rolling = checkpoint.read_bytes()
    with _index_cannot_answer(tmp_path, index):
        recover_confirmed_dead_worker(job)
        workers.respawn_worker.assert_called_once_with(job["worker_id"], expected_worker=job["worker"])
        assert task_id not in workers.RUNNING
        [settling] = queue.PENDING
        record = settling_pause(settling)
        assert (settling["id"], settling["_attempt"]) == (task_id, 1)
        assert (record["pause_id"], record["task_attempt"], record["pause_source"], record["observed_at"]) == (
            "exact-seed", 1, "worker_death_during_pausing", job["observed_dead_at"])
        assert archive_recovery_owed(queue)
        assert queue.resume_budget_paused_task(task_id)["error"] == "pause_source_settling"
        workers.WORKERS.clear()
        monkeypatch.setattr("ouroboros.runtime_limits.get_max_workers", lambda: 1)
        queue.enqueue_task({"id": "healthy", "type": "task", "chat_id": 1, "text": "go"})
        [healthy] = _assign_one(workers, state, monkeypatch)
        assert healthy["id"] == "healthy"
        workers.RUNNING.pop("healthy")
        workers.WORKERS.clear()
        _archive_recovery(queue)  # the duty cannot read it either: the same row keeps its record
        assert queue.PENDING == [settling] and settling_pause(settling) is record
        assert budget_pause.budget_pause_row(tmp_path, task_id)["state"] == budget_pause.STATE_PAUSING
        assert checkpoint.read_bytes() == rolling
        assert "_park_confirmation" not in settling and not park_events()
    _archive_recovery(queue)  # parked and confirmed by the duty's own publication
    parked = budget_pause.budget_pause_row(tmp_path, task_id)
    assert (parked["state"], parked["pause_id"], parked["task_attempt"]) == (budget_pause.STATE_PAUSED, "exact-seed", 1)
    assert parked["paused_at"] == job["observed_dead_at"]
    assert queue.PENDING == [settling] and not settling_pause(settling) and not archive_recovery_owed(queue)
    [event] = park_events()
    assert (event["type"], event["pause_id"], event["park_state"], event["pause_source"]) == (
        "budget_scope_paused", "exact-seed", budget_pause.STATE_PAUSED, "worker_death_during_pausing")
    assert "_park_confirmation" not in settling
    _archive_recovery(queue)
    assert park_events() == [event]
    assert not _assign_one(workers, state, monkeypatch)
    assert queue.resume_budget_paused_task(task_id)["ok"] is True
    [launched] = _assign_one(workers, state, monkeypatch)
    assert (launched["id"], launched["_attempt"]) == (task_id, 1)
    saved = budget_pause.load_budget_pause(SimpleNamespace(
        task_id=task_id, task_attempt=1, drive_root=tmp_path, budget_drive_root=tmp_path,
        budget_pause_resume=launched["_budget_pause_resume"]))
    assert saved["messages"] == expected


def _observed_stops(monkeypatch, clock=None):
    """Each custody observation a pause completion makes: (its clock, the stops it was given, what it returned)."""
    from ouroboros import budget_pause as bp

    observe, seen = bp.observe_task_runs, []

    def observed(root, task_id, **kwargs):
        result = observe(root, task_id, **kwargs)
        if kwargs.get("reason") == "budget_pause_uncovered_cost":
            seen.append((clock[0] if clock else None, kwargs.get("stop_policy"), kwargs.get("prior"), result))
        return result

    monkeypatch.setattr(bp, "observe_task_runs", observed)
    return seen


def test_a_pause_left_settling_by_a_death_keeps_what_the_death_decided(tmp_path, monkeypatch):
    """#3814, the deferred completion against the immediate one: a worker that dies while its pause is pausing
    issues that pause's stops before its archive is read, and the settling row keeps them and the acceptance fence's
    owner its slot held. The duty re-reads only those stops (``prior``), parks at the death's clock and keeps the
    same fence's continuation on the exact pause it parked, as an immediate park keeps it."""
    from ouroboros import budget_pause as bp
    from supervisor import queue
    from supervisor.queue_snapshot import archive_recovery_owed
    from supervisor.restart_retention import settling_pause
    from supervisor.worker_health import recover_confirmed_dead_worker

    persist = queue.persist_queue_snapshot
    job, _checkpoint, _expected = _packed_working_checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(queue, "persist_queue_snapshot", persist)  # only a real publication confirms the park
    task_id = job["task_id"]
    bp.set_budget_pause(tmp_path, task_id, {
        "pause_id": "exact-seed", "state": bp.STATE_PAUSING, "reason": "budget", "task_attempt": 1, "source_ref": None})
    owner = {"task_attempt": 1, "pid": job["worker"].proc.pid}
    fence = {"token": "t", "root_task_id": task_id, "task_id": task_id, "status": "active",
             "owner_message_generation": 0, "pooled_owner": owner}
    monkeypatch.setattr(queue, "ACCEPTANCE_FENCES", {task_id: fence})
    seen = _observed_stops(monkeypatch)
    with _index_cannot_answer(tmp_path, "busy"):
        recover_confirmed_dead_worker(job)
    [row] = queue.PENDING
    record = settling_pause(row)
    [(_, policy, prior, issued)] = seen
    assert (policy, prior) == (bp.STOP_POLICY_ALL, None) and record["external_runs"] == issued
    assert record["acceptance_owner"] == {"pooled_owner": owner}  # read while the dead slot still held it
    assert queue.ACCEPTANCE_FENCES[task_id] is fence and "paused_continuation" not in fence
    _archive_recovery(queue)
    assert [(policy, prior) for _, policy, prior, _ in seen[1:]] == [(bp.STOP_POLICY_ALL, issued)]
    pause = bp.budget_pause_row(tmp_path, task_id)
    assert (pause["state"], pause["paused_at"]) == (bp.STATE_PAUSED, job["observed_dead_at"])
    assert not settling_pause(row) and not archive_recovery_owed(queue)
    point = row["_budget_pause"]["checkpoint"]
    assert (point["pause_id"], point["source_ref"]) == ("exact-seed", pause["source_ref"])
    assert fence["paused_continuation"] == {
        "pooled_owner": owner, **{key: point[key] for key in ("pause_id", "pause_generation", "source_ref")}}


def test_a_member_whose_pause_still_settles_keeps_the_owner_pause_requested(tmp_path, monkeypatch):
    """#3814, honest waiting: a tree member that died while its owner pause was pausing waits as a settling row and
    is not saved yet, so the owner's Pause stays requested and rests; the row's park moves the member signature that
    rest keeps, so the tree comes due again when the archive recovery duty parks it."""
    from ouroboros import budget_pause
    from supervisor import owner_pause_control as opc
    from supervisor.restart_retention import settling_row
    from tests._owner_pause_ended_helpers import _fence, _tail_tree

    queue, workers, _engine = _tail_tree(tmp_path, monkeypatch, tail=lambda _root: None)
    assert opc.request_owner_pause("root-1", request_id="press")["ok"]
    task = workers.RUNNING.pop("root-1")["task"]  # its worker died before the pause had its source
    queue.PENDING.append(settling_row(task, 1, {
        "pause_id": "owner-seed", "state": budget_pause.STATE_PAUSING, "reason": "owner", "scope": "root",
        "root_task_id": "root-1", "task_attempt": 1, "source_ref": None},
        pause_source="worker_death_during_pausing", observed_at=1.0))
    [row] = queue.PENDING
    assert opc.refresh_owner_pause_tree("root-1") == "requested"
    fence = _fence(tmp_path)
    assert fence["state"] == "requested"
    assert opc._AT_REST["root-1"] == (fence["fence_id"], opc._tree_signature([], [row], False))
    row["_budget_pause"] = {key: value for key, value in row["_budget_pause"].items()
                            if key not in {"settling", "refusal"}}  # as the duty's park leaves it
    assert opc._tree_signature([], [row], False) != opc._AT_REST["root-1"][1]


@pytest.mark.parametrize("outcome", ["available", "busy", "rebuild", "stop", "lost-part"])
def test_snapshot_restart_preserves_request_only_pause(tmp_path, monkeypatch, outcome):
    """#3814: a Restart returns a request-only pause whose working state lies in a pack. Readable, the boot parks it.
    Unanswerable (a held index, or one awaiting its rebuild), each boot restores the same ordinary settling PENDING row
    and record, never dispatched or granted, and the archive recovery duty parks it at the clock that boot observed.
    A Stop is ordinary custody's and the duty reads nothing for it; a working state proven lost ends the debt in a
    typed hold that keeps the row and its rolling bytes, and the row keeps that refusal through an ordinary save and
    load, also after an older body's own restore refusal, with no second archive read."""
    from tests._usage_store_testing import fresh_tariff_reads

    fresh_tariff_reads(monkeypatch)  # #5062: a door at the spent limit reads this test's own empty catalog

    from contextlib import nullcontext

    from ouroboros import budget_pause as bp
    from ouroboros import store
    from ouroboros import working_checkpoint as wc
    from ouroboros.cancel_intents import has_active_intent, request_cancel
    from ouroboros.delegate_recovery import restart_queue_source
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import continuation_refusal
    from supervisor import queue, state, workers
    from supervisor.events_budget import hold_restored_budget_pause
    from supervisor.queue_snapshot import archive_recovery_owed
    from supervisor.restart_retention import publish_pending_parks, settling_pause
    from tests.test_budget_pause_lineage_restore import _acknowledged_restart

    persist = queue.persist_queue_snapshot
    job, checkpoint, expected = _packed_working_checkpoint(tmp_path, monkeypatch, pending_call=True)
    monkeypatch.setattr(queue, "persist_queue_snapshot", persist)
    task_id = job["task_id"]
    job["meta"]["started_at"] = time.time() - 20
    bp.set_budget_pause(tmp_path, task_id, {
        "pause_id": "restart-seed", "state": bp.STATE_PAUSING, "reason": "budget",
        "task_attempt": 1, "source_ref": None,
    })
    _acknowledged_restart(queue, workers)
    assert task_id in restart_queue_source(tmp_path)["return_ids"]
    assert queue.publish_queue_snapshot("planned_restart")
    assert [row["id"] for row in json.loads(queue.QUEUE_SNAPSHOT_PATH.read_bytes())["running"]] == [task_id]
    busy = outcome != "available"  # the index cannot answer now, for either reason
    guard = _index_cannot_answer(tmp_path, "rebuild" if outcome == "rebuild" else "busy") if busy else nullcontext()
    record: dict = {}
    with guard, store.acquisition_budget(0):
        for _ in range(2 if busy else 1):  # a second boot restores the same row from the first one's publication
            queue.PENDING.clear()
            workers.RUNNING.clear()
            workers.WORKERS.clear()
            queue.init(tmp_path)
            assert queue.restore_pending_from_snapshot() == 1
            if not busy:
                break
            [row] = queue.PENDING
            record = record or settling_pause(row)
            assert (row["id"], row["_attempt"], settling_pause(row)) == (task_id, 1, record)
            assert (record["pause_id"], record["pause_source"]) == ("restart-seed", "restart_during_pausing")
            assert continuation_refusal(row)["reason"] == "pause_source_settling"
            saved = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_bytes())
            assert not saved["running"] and [item["id"] for item in saved["pending"]] == [task_id]
            assert saved["pending"][0]["task"]["_budget_pause"]["settling"] == record
            pause = bp.budget_pause_row(tmp_path, task_id)
            assert (pause["state"], pause["pause_id"], pause["task_attempt"], pause["source_ref"]) == (
                bp.STATE_PAUSING, "restart-seed", 1, None)
            assert queue.resume_budget_paused_task(task_id)["error"] == "pause_source_settling"
            with monkeypatch.context() as m:
                assert not _assign_one(workers, state, m)
            _archive_recovery(queue)  # the duty cannot read it either: the same row and record wait
            assert queue.PENDING == [row] and settling_pause(row) == record and archive_recovery_owed(queue)
            assert checkpoint.is_file()
    if outcome == "stop":  # ordinary custody: its intent, then its settlement; the duty reads nothing for it
        observed = _count_observations(monkeypatch)
        request_cancel(tmp_path, task_id, reason="owner_cancel", source="task_cancel")
        _archive_recovery(queue)
        assert observed == [] and queue.PENDING == [row] and settling_pause(row) == record
        assert queue.cancel_task_custody(task_id) == "cancelled"
        assert load_task_result(tmp_path, task_id)["status"] == "cancelled"
        assert not has_active_intent(tmp_path, task_id, strict=True)
        assert not queue.PENDING and not archive_recovery_owed(queue)
        assert not queue.resume_budget_paused_task(task_id)["ok"]
        assert not bp.budget_pause_row(tmp_path, task_id).get("source_ref")
        assert not _assign_one(workers, state, monkeypatch)
        return
    if outcome == "lost-part":  # the working state is proven gone: the debt ends, the row and its bytes stay
        rolling = checkpoint.read_bytes()
        _lose_other_tasks_pack(tmp_path)
        _archive_recovery(queue)
        assert queue.PENDING == [row] and not settling_pause(row) and not archive_recovery_owed(queue)
        assert continuation_refusal(row)["reason"] == "restore_refused:pause_source_unreadable"
        stored = load_task_result(tmp_path, task_id)  # that decision, outside Q, in the result the task already had
        assert (stored["status"], stored["reason_code"], stored["resource_limit"]["status"]) == (
            "scheduled", "restore_refused", "budget_hold")
        assert (stored["resource_limit"]["reason"], stored["resource_limit"]["pause_id"]) == (
            "restore_refused:pause_source_unreadable", "restart-seed")
        held = copy.deepcopy(row)
        _archive_recovery(queue)  # nothing is owed now: a second pass changes nothing
        assert row == held and load_task_result(tmp_path, task_id) == stored
        complete, reads = wc.complete_pause_from_working, []
        monkeypatch.setattr(wc, "complete_pause_from_working", lambda *a, **k: reads.append(a[1]) or complete(*a, **k))
        assert queue.publish_queue_snapshot("pause_source_unreadable")
        for older in (False, True):  # an ordinary save and load, then one after an older body's own restore refusal
            if older:
                hold_restored_budget_pause(row, tmp_path, reason="restore_refused:pause_source_missing")
                assert queue.publish_queue_snapshot("older_body_restore")
            queue.PENDING.clear()
            workers.RUNNING.clear()
            workers.WORKERS.clear()
            queue.init(tmp_path)
            assert queue.restore_pending_from_snapshot() == 1
            [row] = queue.PENDING
            assert continuation_refusal(row)["reason"] == "restore_refused:pause_source_unreadable"
            assert not settling_pause(row) and not archive_recovery_owed(queue)
            _archive_recovery(queue)
        assert reads == []  # the proven loss is never owed again: no second background read
        assert not queue.resume_budget_paused_task(task_id)["ok"]
        assert not _assign_one(workers, state, monkeypatch)
        assert checkpoint.read_bytes() == rolling and not bp.budget_pause_row(tmp_path, task_id)["source_ref"]
        lines = (tmp_path / "logs" / "supervisor.jsonl").read_text().splitlines()
        settled = [entry for entry in map(json.loads, lines) if entry.get("type") == "archive_recovery_pause_settled"]
        assert [(entry["task_id"], entry["outcome"]) for entry in settled] == [(task_id, "pause_source_unreadable")]
        return
    _archive_recovery(queue)  # the host's duty settles what a boot could not read (#3814)
    if busy:  # parked and confirmed by that pass itself, at the clock its boot observed
        pause = bp.budget_pause_row(tmp_path, task_id)
        assert (pause["state"], pause["paused_at"]) == (bp.STATE_PAUSED, record["observed_at"])
    publish_pending_parks(queue, "confirm_exact_park")  # the loop's own confirmation of a boot park
    [pending] = queue.PENDING
    assert pending["id"] == task_id and pending["_attempt"] == 1
    assert not settling_pause(pending) and not archive_recovery_owed(queue)
    pause = bp.budget_pause_row(tmp_path, task_id)
    assert pause["state"] == bp.STATE_PAUSED and pause["pause_id"] == "restart-seed"
    assert pause["source_ref"] and pause["replay_safe"] is False
    assert not _assign_one(workers, state, monkeypatch)
    assert queue.resume_budget_paused_task(task_id)["ok"]
    [launched] = _assign_one(workers, state, monkeypatch)
    assert (launched["id"], launched["_attempt"]) == (task_id, 1)
    saved = bp.load_budget_pause(SimpleNamespace(
        task_id=task_id, task_attempt=1, drive_root=tmp_path, budget_drive_root=tmp_path,
        budget_pause_resume=launched["_budget_pause_resume"]))
    assert saved["messages"] == expected
    assert saved["resume_point"]["unanswered_tool_call_ids"] == ["inflight"]
    assert wc.close_unanswered_calls(saved["messages"], "pause") == ["inflight"]
    assert "UNKNOWN" in saved["messages"][-1]["content"]
    assert not _assign_one(workers, state, monkeypatch, wid=8)


@pytest.mark.parametrize("fence", ["own_active", "legacy", "paused_root"])
def test_crash_retry_releases_only_the_dead_attempts_own_fence(tmp_path, monkeypatch, fence):
    import supervisor.queue as q
    import supervisor.workers as W
    from supervisor.worker_health import recover_confirmed_dead_worker

    job, _events = _reserved_job(tmp_path, monkeypatch, exitcode=1, attempt=1)
    task_id = job["task_id"]
    write_task_result(tmp_path, task_id, "running")
    owner = {"task_attempt": 1, "pid": job["worker"].proc.pid}
    row = {"token": "t", "root_task_id": task_id, "task_id": task_id, "status": "active",
           "owner_message_generation": 0, "pooled_owner": owner}
    if fence == "sealed":
        row["status"] = "sealed"
    elif fence == "other_attempt":
        row["pooled_owner"] = {"task_attempt": 5, "pid": owner["pid"]}
    elif fence == "legacy":
        row.pop("pooled_owner")
    elif fence == "paused_root":
        monkeypatch.setitem(q.BUDGET_ROOT_FENCES, task_id, {"status": "active", "fence_id": "f"})
    monkeypatch.setattr(q, "ACCEPTANCE_FENCES", {task_id: row})
    monkeypatch.setattr(W, "reconstruct_task_cost", lambda *_a, **_k: {"cost_accounting_status": "available"})
    recover_confirmed_dead_worker(job)
    retried = [r for r in q.PENDING if r["id"] == task_id]
    if fence == "own_active":
        assert q.ACCEPTANCE_FENCES == {}
        assert retried and not retried[0].get("_admission_blocked"), "the dead attempt's fence never blocks its retry"
    else:
        assert q.ACCEPTANCE_FENCES.get(task_id) == row  # live, sealed, foreign, legacy and paused controls stay


def test_a_boot_handoff_reads_raw_clock_facts_not_the_readers_derived_duration(tmp_path):
    """The SQL-era snapshot records raw clock facts; the boot reader derives ``execution_sec``
    at read time, extending a still-open quota wait across the downtime. The handoff closes
    that wait at its own last observation instead, so the downtime is never a regrant."""

    from ouroboros.model_wait import stamp_execution_handoff
    from ouroboros.queue_observation import load_queue_document

    now = time.time()
    (tmp_path / "state").mkdir(exist_ok=True)
    (tmp_path / "state" / "queue_snapshot.json").write_text(json.dumps({"running": [{
        "id": "bounded", "started_at": now - 1000, "task": {"id": "bounded", "execution_timeout_sec": 3600},
        "model_wait_quota_clock": {"active": True, "elapsed_sec": 100.0, "observed_at": now - 800}}]}))
    [row] = load_queue_document(tmp_path)["running"]
    assert row["execution_sec"] == pytest.approx(100, abs=2)  # the open wait read as lasting until boot
    successor = {"id": "bounded", "execution_timeout_sec": 3600}
    stamp_execution_handoff(successor, row, now=now)
    assert successor["_execution_handoff_sec"] == pytest.approx(900)  # closed at its observation, not regranted


@pytest.mark.parametrize("change", ["none", "damaged_source", "foreign_selected_grant"])
def test_saved_crash_retry_expires_in_queue_only_with_current_source(tmp_path, monkeypatch, change):
    import queue as stdqueue
    from supervisor import queue as q, workers as W, queue_timeouts
    from supervisor.worker_health import recover_confirmed_dead_worker
    from ouroboros.task_results import load_task_result

    job, _events = _reserved_job(tmp_path, monkeypatch, exitcode=1, attempt=1)
    task_id = job["task_id"]
    pending = []
    monkeypatch.setattr(W, "PENDING", pending)
    monkeypatch.setattr(q, "PENDING", pending)
    write_task_result(tmp_path, task_id, "running", task_attempt=1)
    _saved(tmp_path, task_id, 1)
    monkeypatch.setattr(W, "reconstruct_task_cost", lambda *_a, **_k: {"cost_accounting_status": "available"})
    monkeypatch.setattr(W, "respawn_worker", lambda wid, **_k: W.WORKERS.pop(wid, None))
    recover_confirmed_dead_worker(job)
    [task] = q.PENDING
    assert task["_working_recovery"]["from_attempt"] == 1
    task["deadline_at"] = "2000-01-01T00:00:00Z"
    jobs = stdqueue.Queue()
    monkeypatch.setattr(q, "_reap_queue", jobs)
    monkeypatch.setattr(queue_timeouts, "_pending_deadline_jobs", {})
    q.enforce_task_timeouts()
    assert task["_terminalization_retry"]["trigger"] == "deadline"
    if change == "damaged_source":
        task["_working_recovery"]["source_ref"]["sha256"] = "0" * 64
    elif change == "already_dispatched":
        write_task_result(tmp_path, task_id, "running", admitted_dispatch_attempt=2)
    elif change == "foreign_selected_grant":
        # The still-valid working source cannot bless an invalid selected Resume.
        task["_budget_pause_resume"] = {"grant_id": "foreign"}
    queue_timeouts._reap_pending_deadline(jobs.get_nowait())
    if change == "none":
        assert not q.PENDING and not q.RUNNING
        assert load_task_result(tmp_path, task_id)["reason_code"] == "deadline"
    else:
        assert q.PENDING == [task]
        assert load_task_result(tmp_path, task_id).get("reason_code") != "deadline"


@pytest.mark.parametrize(("fork_mirror", "change"), [
    pytest.param(False, "attempt", id='canonical-attempt'),
    pytest.param(False, "source", id='canonical-source'),
    pytest.param(False, "owner", id='canonical-owner'),
    pytest.param(False, "pause", id='canonical-pause'),
    pytest.param(False, "live", id='canonical-live'),
    pytest.param(True, "none", id='fork-mirror-none'),
    pytest.param(True, "snapshot_retry", id='fork-mirror-snapshot_retry'),
    pytest.param(True, "selected_source", id='fork-mirror-selected_source'),
    pytest.param(True, "claim_attempt", id='fork-mirror-claim_attempt'),
    pytest.param(True, "stop", id='fork-mirror-stop'),
    pytest.param(True, "completed", id='fork-mirror-completed'),
])
def test_deadline_crossing_after_recovery_claim_never_puts_the_worker_queue(tmp_path, monkeypatch, change, fork_mirror):
    import datetime
    from ouroboros.task_results import load_task_result
    from supervisor import queue as q, workers as W, state, worker_assignment, queue_timeouts
    from supervisor.worker_health import recover_confirmed_dead_worker
    from tests._restart_saved_work_helpers import prepare_split_drive, restore_ready_queue
    from tests.worker_pool_support import fixed_pool

    clock = _fake_clock(monkeypatch)
    fixed_pool(monkeypatch)
    persist = q.persist_queue_snapshot
    job, _ = _reserved_job(tmp_path, monkeypatch, exitcode=1, attempt=1)
    monkeypatch.setattr(q, "persist_queue_snapshot", persist)
    pending = []
    monkeypatch.setattr(W, "PENDING", pending)
    monkeypatch.setattr(q, "PENDING", pending)
    task_id = job["task_id"]
    write_task_result(tmp_path, task_id, "running", task_attempt=1)
    _saved(tmp_path, task_id, 1)
    monkeypatch.setattr(W, "respawn_worker", lambda wid, **_k: W.WORKERS.pop(wid, None))
    recover_confirmed_dead_worker(job)
    [task] = q.PENDING
    if fork_mirror:
        prepare_split_drive(tmp_path, task)
    monkeypatch.setattr(q, "reconstruct_task_cost", lambda *_a, **_k: {
        "cost_accounting_status": "unavailable", "cost_final": False})
    task["deadline_at"] = datetime.datetime.fromtimestamp(clock[0] + 30, datetime.timezone.utc).isoformat()
    mirror = worker_assignment._mirror_assigned_running_status

    def mirror_then_expire(row):
        mirror(row)
        clock[0] += 100

    monkeypatch.setattr(worker_assignment, "_mirror_assigned_running_status", mirror_then_expire)
    monkeypatch.setattr(queue_timeouts, "_pending_deadline_jobs", {})
    assert not _assign_real(W, state, monkeypatch)
    assert q.PENDING == [task] and not q.RUNNING
    assert W.WORKERS[7].busy_task_id is None
    claim = load_task_result(tmp_path, task_id)
    assert claim["admitted_dispatch"] == "possible" and claim["admitted_dispatch_attempt"] == 2
    if fork_mirror:
        assert (claim["status"], claim["task_attempt"]) == ("running", 2)
    # The caller owns a positive no-put fact; possible remains monotonic.
    assert task.get("_terminalization_retry", {}).get("trigger") == "deadline"
    if change != "none":
        assert q.persist_queue_snapshot(reason="test_process_retry")
        q.PENDING.clear()
        assert restore_ready_queue(q) == 1
        [task] = q.PENDING
        # Lose process-local reservations; retry through the existing consumer.
        monkeypatch.setattr(queue_timeouts, "_pending_deadline_jobs", {})
        assert queue_timeouts.pending_deadline_expirable(task)
    if change == "attempt":
        task["_attempt"] += 1
    elif change == "source":
        task["_working_recovery"]["source_ref"]["sha256"] = "0" * 64
    elif change == "selected_source":
        task["_budget_pause_resume"] = {"grant_id": "foreign"}
    elif change == "owner":
        write_task_result(tmp_path, task_id, claim["status"], execution_owner={
            "kind": "direct", "task_id": task_id, "task_attempt": 2, "data_root": str(tmp_path)})
    elif change == "claim_attempt":
        write_task_result(tmp_path, task_id, claim["status"], admitted_dispatch_attempt=3)
    elif change == "pause":
        from supervisor.owner_pause_control import request_owner_pause

        assert request_owner_pause(task_id, request_id="late-pause")["ok"]
    elif change == "stop":
        from ouroboros.cancel_intents import request_cancel

        request_cancel(tmp_path, task_id, source="test", reason="Stop before reaper")
    elif change == "live":
        W.RUNNING[task_id] = {"task": task}
    elif change == "completed":
        write_task_result(tmp_path, task_id, "completed", result="Saved answer")
    W._settle_terminalization_task(task, reason="deadline", status="failed", trigger="deadline")
    while not q._reap_queue.empty():
        queue_timeouts._reap_pending_deadline(q._reap_queue.get_nowait())
    result = load_task_result(tmp_path, task_id)
    if change in {"none", "snapshot_retry", "completed"}:
        assert not q.PENDING and not q.RUNNING
        if change == "completed":
            assert result["status"] == "completed" and result["result"] == "Saved answer"
        else:
            assert result["status"] == "failed" and result["reason_code"] == "deadline"
            assert result["cost_accounting_status"] == "unavailable" and result["cost_final"] is False
    else:
        assert q.PENDING == [task] and result.get("reason_code") != "deadline"
    assert result["admitted_dispatch"] == "possible"
    assert result["admitted_dispatch_attempt"] == (3 if change == "claim_attempt" else 2)


@pytest.mark.parametrize("index", ["busy", "rebuild"])
def test_a_pause_waiting_for_the_index_does_not_hold_other_work(tmp_path, monkeypatch, index):
    """A request-only pause deferred by an index that cannot answer now (held, or awaiting its rebuild) is the same
    ordinary settling PENDING row at every boot and in every published snapshot; a healthy task's launch, through
    its own durable publication, is not held."""
    from ouroboros import budget_pause as bp
    from supervisor import queue, state, workers
    from supervisor.restart_retention import settling_pause
    from tests.test_budget_pause_lineage_restore import _acknowledged_restart

    persist = queue.persist_queue_snapshot
    job, _checkpoint, _expected = _packed_working_checkpoint(tmp_path, monkeypatch, pending_call=True)
    monkeypatch.setattr(queue, "persist_queue_snapshot", persist)
    task_id = job["task_id"]
    bp.set_budget_pause(tmp_path, task_id, {
        "pause_id": "restart-seed", "state": bp.STATE_PAUSING, "reason": "budget",
        "task_attempt": 1, "source_ref": None,
    })
    _acknowledged_restart(queue, workers)
    assert queue.publish_queue_snapshot("planned_restart")
    assert [row["id"] for row in json.loads(queue.QUEUE_SNAPSHOT_PATH.read_bytes())["running"]] == [task_id]

    def saved():
        document = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_bytes())
        return {row["id"]: row["task"] for row in document["pending"]}, {row["id"] for row in document["running"]}

    record: dict = {}
    with _index_cannot_answer(tmp_path, index):
        for boot in range(2):  # a crash after the first boot's publication must still find the same row
            queue.PENDING.clear()
            workers.RUNNING.clear()
            workers.WORKERS.clear()
            queue.init(tmp_path)
            assert queue.restore_pending_from_snapshot() == 1
            [row] = queue.PENDING
            record = record or settling_pause(row)
            assert (row["id"], row["_attempt"], settling_pause(row)) == (task_id, 1, record)
            queue.enqueue_task({"id": f"healthy{boot}", "type": "task", "chat_id": 1, "text": "go"})
            [launched] = _assign_real(workers, state, monkeypatch)  # its launch claim publishes, never stubbed
            assert launched["id"] == f"healthy{boot}"
            pending, running = saved()
            assert set(pending) == {task_id} and pending[task_id]["_budget_pause"]["settling"] == record
            assert f"healthy{boot}" in running and task_id not in running
            pause = bp.budget_pause_row(tmp_path, task_id)
            assert (pause["state"], pause["pause_id"], pause["task_attempt"], pause["source_ref"]) == (
                bp.STATE_PAUSING, "restart-seed", 1, None)
            assert queue.resume_budget_paused_task(task_id)["error"] == "pause_source_settling"
    _archive_recovery(queue)
    pause = bp.budget_pause_row(tmp_path, task_id)
    assert pause["state"] == bp.STATE_PAUSED and pause["pause_id"] == "restart-seed" and pause["source_ref"]
    assert pause["paused_at"] == record["observed_at"]
    assert queue.PENDING == [row] and row["_attempt"] == 1 and not settling_pause(row)
    assert "settling" not in saved()[0][task_id]["_budget_pause"]


def _archive_recovery(queue, *, thread=False, stop=None):
    """One pass of the host's ``archive_recovery`` duty through its own inventory row and latch (#3814)."""
    from ouroboros import server_maintenance as sm

    duty = sm.host_duty("archive_recovery")
    assert duty.latch.acquire(blocking=False)
    args = (queue.DRIVE_ROOT, duty.name, duty.latch, stop or threading.Event())
    if thread:
        return threading.Thread(target=duty.run, args=args, name="archive-recovery-test", daemon=True)
    duty.run(*args)
    return None


@contextlib.contextmanager
def _gated_pack_reads(monkeypatch):
    """The normal pack reader after a successful index lookup: on the duty's thread it waits until released; a read
    on any other thread is recorded, as no publication or assignment reads the archive, nor a boot over a row deferred
    to the duty."""
    from ouroboros import evidence_packs as packs

    read = packs.member_bytes
    gate = SimpleNamespace(entered=threading.Event(), release=threading.Event(), duty=None, foreign=[])

    def member_bytes(*args, **kwargs):
        if threading.current_thread() is gate.duty:
            gate.entered.set()
            assert gate.release.wait(30), "the held pack read was never released"
        else:
            gate.foreign.append(threading.current_thread().name)
        return read(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(packs, "member_bytes", member_bytes)
        try:
            yield gate
        finally:
            gate.release.set()


def _count_observations(monkeypatch):
    from ouroboros import budget_pause as bp

    observe, seen = bp.observe_task_runs, []

    def counted(*args, **kwargs):
        seen.append(threading.current_thread().name)
        return observe(*args, **kwargs)

    monkeypatch.setattr(bp, "observe_task_runs", counted)
    return seen


def _assign_real(workers, state, monkeypatch, wid=7):
    """The real assignment, whose launch claim publishes the snapshot itself (never stubbed here)."""
    sent = []
    workers.WORKERS[wid] = affirm_ready(SimpleNamespace(
        wid=wid, busy_task_id=None, reaping=False,
        in_q=SimpleNamespace(put=lambda row: sent.append(copy.deepcopy(row)))))
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    monkeypatch.setattr(workers, "repo_writer_task_allowed", lambda task: True)
    workers.assign_tasks()
    return [row for row in sent if row.get("type") != "worker_quiescence"]


def _settling_pause(tmp_path, monkeypatch):
    """A request-only pause a Restart returned while its archive could not answer: the boot restores it as an ordinary
    settling PENDING row. Returns its id, that row and the exact messages of its checkpoint."""
    from ouroboros import budget_pause as bp
    from supervisor import queue, workers
    from tests.test_budget_pause_lineage_restore import _acknowledged_restart

    persist = queue.persist_queue_snapshot
    job, _checkpoint, expected = _packed_working_checkpoint(tmp_path, monkeypatch, pending_call=True)
    monkeypatch.setattr(queue, "persist_queue_snapshot", persist)
    task_id = job["task_id"]
    bp.set_budget_pause(tmp_path, task_id, {
        "pause_id": "restart-seed", "state": bp.STATE_PAUSING, "reason": "budget",
        "task_attempt": 1, "source_ref": None,
    })
    _acknowledged_restart(queue, workers)
    assert queue.publish_queue_snapshot("planned_restart")
    with _index_cannot_answer(tmp_path, "busy"):
        queue.PENDING.clear()
        workers.RUNNING.clear()
        workers.WORKERS.clear()
        queue.init(tmp_path)
        assert queue.restore_pending_from_snapshot() == 1
    [row] = queue.PENDING
    return task_id, row, expected


def test_a_same_process_re_init_keeps_the_settling_row_owed(tmp_path, monkeypatch):
    """A supervisor revived beside a live PENDING queue skips snapshot restore. The settling row is ordinary queue
    state: the same row keeps its own record, publishes with the queue and stays owed to the archive recovery duty,
    which then parks it at the clock its boot observed."""
    from ouroboros import budget_pause as bp
    from supervisor import queue
    from supervisor.queue_snapshot import archive_recovery_owed
    from supervisor.restart_retention import settling_pause

    task_id, row, _expected = _settling_pause(tmp_path, monkeypatch)
    record = settling_pause(row)
    queue.enqueue_task({"id": "healthy", "type": "task", "chat_id": 1, "text": "go"})
    queue.init(tmp_path)
    assert queue.restore_pending_from_snapshot() == 0
    assert any(item is row for item in queue.PENDING) and settling_pause(row) is record
    assert archive_recovery_owed(queue)
    assert queue.publish_queue_snapshot("after_reinit")
    saved = {item["id"]: item["task"] for item in json.loads(queue.QUEUE_SNAPSHOT_PATH.read_bytes())["pending"]}
    assert set(saved) == {task_id, "healthy"} and saved[task_id]["_budget_pause"]["settling"] == record
    _archive_recovery(queue)
    pause = bp.budget_pause_row(tmp_path, task_id)
    assert (pause["state"], pause["paused_at"]) == (bp.STATE_PAUSED, record["observed_at"])
    assert not settling_pause(row) and not archive_recovery_owed(queue)


def test_a_hold_released_during_the_settling_read_stays_released(tmp_path, monkeypatch):
    """#3814: the duty reads the working state outside Q. A control that changes the settling row beside its pause
    meanwhile (here an accepted Pause releasing the row's own hold under Q, as ``owner_pause_control`` does) keeps its
    word: the row read before is never copied over it, the debt waits, and the next pass parks the fresh row from the
    source saved by then, with no second read or observation; the publication carries no released hold."""
    from ouroboros import budget_pause as bp
    from ouroboros import working_checkpoint as wc
    from ouroboros.work_stop import stop_record
    from supervisor import queue
    from supervisor.queue_snapshot import archive_recovery_owed
    from supervisor.restart_retention import settling_pause

    task_id, row, _expected = _settling_pause(tmp_path, monkeypatch)
    record = settling_pause(row)
    row["_budget_pause_hold"] = stop_record("owner_restart_hold", held_at="2026-12-02T00:00:00+00:00")
    observed, complete = _count_observations(monkeypatch), wc.complete_pause_from_working

    def released_during_the_read(*args, **kwargs):
        with queue._queue_lock:
            row.pop("_budget_pause_hold", None)
        return complete(*args, **kwargs)

    monkeypatch.setattr(wc, "complete_pause_from_working", released_during_the_read)
    _archive_recovery(queue)
    assert settling_pause(row) is record and archive_recovery_owed(queue) and "_budget_pause_hold" not in row
    assert bp.budget_pause_row(tmp_path, task_id)["source_ref"] and len(observed) == 1
    _archive_recovery(queue)  # the source is saved now: this pass parks without reading it again
    pause = bp.budget_pause_row(tmp_path, task_id)
    assert (pause["state"], pause["paused_at"], len(observed)) == (bp.STATE_PAUSED, record["observed_at"], 1)
    assert not settling_pause(row) and "_budget_pause_hold" not in row and not archive_recovery_owed(queue)
    assert queue.publish_queue_snapshot("after_release")
    saved = {item["id"]: item["task"] for item in json.loads(queue.QUEUE_SNAPSHOT_PATH.read_bytes())["pending"]}
    assert saved[task_id]["_budget_pause_hold"] is None
    assert saved[task_id]["_budget_pause"]["checkpoint"]["pause_id"] == "restart-seed"


@pytest.mark.parametrize("control", ["second_boot", "stop", "closed_generation"])
def test_a_slow_successful_archive_read_holds_no_launch_and_decides_once(tmp_path, monkeypatch, control):
    """#3814: the host's archive recovery duty settles a settling request-only pause off the loop. While its
    successful pack read is held, a healthy task is enqueued, assigned and published through the real doors, a
    forced barrier publishes, the saved snapshot keeps the settling row with its record and no other thread reads the
    archive. A second boot from that snapshot restores the same row and record unread, and the old generation's late
    read attaches nothing; a successor's pass cannot start meanwhile (one latch). A Stop through its ordinary custody
    settles durably while the read is held, and a generation closed by this duty's own stop event decides nothing;
    after the release neither observes, completes, parks nor lets Resume in. The current duty then parks the same
    attempt under the same pause at the clock its boot observed, whose Resume restores the exact messages with the
    interrupted call UNKNOWN."""
    from ouroboros import budget_pause as bp
    from ouroboros import server_maintenance as sm
    from ouroboros import working_checkpoint as wc
    from ouroboros.cancel_intents import has_active_intent, request_cancel
    from ouroboros.task_results import load_task_result
    from supervisor import queue, queue_snapshot, state, workers
    from supervisor.restart_retention import settling_pause

    task_id, row, expected = _settling_pause(tmp_path, monkeypatch)
    record = settling_pause(row)
    observed = _count_observations(monkeypatch)
    generation = threading.Event()  # this duty's own stop event, as the tick passes it

    def saved_pending():
        return {item["id"]: item["task"] for item in json.loads(queue.QUEUE_SNAPSHOT_PATH.read_bytes())["pending"]}

    with _gated_pack_reads(monkeypatch) as gate:
        runner = _archive_recovery(queue, thread=True, stop=generation)
        gate.duty = runner
        runner.start()
        assert gate.entered.wait(30), "the duty's pack read never began"
        assert str(queue.QUEUE_SNAPSHOT_PATH.absolute()) not in queue_snapshot._RESTORING
        queue.enqueue_task({"id": "healthy", "type": "task", "chat_id": 1, "text": "go"})
        [launched] = _assign_real(workers, state, monkeypatch)
        assert launched["id"] == "healthy"
        assert queue.publish_queue_snapshot("startup")  # a forced synchronous barrier
        assert saved_pending()[task_id]["_budget_pause"]["settling"] == record
        assert not gate.foreign, gate.foreign  # no publication or assignment read the archive
        if control == "stop":  # the ordinary Stop: its intent, then its custody of the queued row, not the duty
            request_cancel(tmp_path, task_id, reason="owner_cancel", source="task_cancel")
            assert queue.cancel_task_custody(task_id) == "cancelled"
            assert load_task_result(tmp_path, task_id)["status"] == "cancelled"
            assert not has_active_intent(tmp_path, task_id, strict=True)
        elif control == "closed_generation":
            generation.set()
        else:
            queue.PENDING.clear()
            workers.RUNNING.clear()
            workers.WORKERS.clear()
            queue.init(tmp_path)
            assert queue.restore_pending_from_snapshot() == 1
            [row] = [item for item in queue.PENDING if item["id"] == task_id]
            assert settling_pause(row) == record  # the same attempt and record, restored unread
            assert not gate.foreign, gate.foreign
            assert not sm.host_duty("archive_recovery").latch.acquire(blocking=False)  # no successor pass now
        assert runner.is_alive() and not gate.release.is_set()  # all of the above while the read is held
        gate.release.set()
        runner.join(30)
        assert not runner.is_alive()
    pause = bp.budget_pause_row(tmp_path, task_id)
    assert (pause["state"], pause["pause_id"], pause["task_attempt"], pause["source_ref"]) == (
        bp.STATE_PAUSING, "restart-seed", 1, None)
    # Its death's stops were re-read before the held read (``prior``), as the immediate completion issues them;
    # no stale observation, completion or park after it.
    assert observed == [runner.name]
    if control == "stop":
        assert load_task_result(tmp_path, task_id)["status"] == "cancelled"
        assert queue.publish_queue_snapshot("after_stop")
        assert task_id not in saved_pending()
        assert all(item["id"] != task_id for item in queue.PENDING)
        assert not queue.resume_budget_paused_task(task_id)["ok"]
        return
    assert settling_pause(row) == record  # the superseded or closed generation left the debt where it was
    _archive_recovery(queue)
    assert len(observed) == 2
    pause = bp.budget_pause_row(tmp_path, task_id)
    assert (pause["state"], pause["pause_id"], pause["task_attempt"]) == (bp.STATE_PAUSED, "restart-seed", 1)
    assert pause["source_ref"] and pause["replay_safe"] is False and pause["paused_at"] == record["observed_at"]
    [pending] = [item for item in queue.PENDING if item["id"] == task_id]
    assert pending["_attempt"] == 1 and not settling_pause(pending)
    assert queue.resume_budget_paused_task(task_id)["ok"]
    [launched] = _assign_one(workers, state, monkeypatch)
    assert (launched["id"], launched["_attempt"]) == (task_id, 1)
    resumed = bp.load_budget_pause(SimpleNamespace(
        task_id=task_id, task_attempt=1, drive_root=tmp_path, budget_drive_root=tmp_path,
        budget_pause_resume=launched["_budget_pause_resume"]))
    assert resumed["messages"] == expected
    assert resumed["resume_point"]["unanswered_tool_call_ids"] == ["inflight"]
    assert wc.close_unanswered_calls(resumed["messages"], "pause") == ["inflight"]
    assert "UNKNOWN" in resumed["messages"][-1]["content"]
    assert not _assign_one(workers, state, monkeypatch, wid=8)


@pytest.mark.parametrize("receipt", ["matched", "foreign", "launched"])
def test_a_slow_successful_archive_read_holds_no_launch_for_a_returned_successor(tmp_path, monkeypatch, receipt):
    """#3814, the queued half: a Restart's successor whose rolling checkpoint the archive could not answer waits
    under its exact digest; assignment never reads it. While the duty's successful pack read is held, a healthy
    task is enqueued, assigned and published, and the snapshot keeps the waiting row with its digest; then the
    same attempt launches from exactly those bytes."""
    from ouroboros import working_checkpoint as wc
    from supervisor import queue, state, workers
    from tests.test_budget_pause_lineage_restore import _acknowledged_restart

    persist = queue.persist_queue_snapshot
    job, _checkpoint, expected = _packed_working_checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(queue, "persist_queue_snapshot", persist)
    task_id = job["task_id"]
    job["task"]["execution_timeout_sec"] = job["meta"]["task"]["execution_timeout_sec"] = 900
    job["meta"]["started_at"] = time.time() - 20
    from tests.test_restart_saved_work import _schedule_born
    _schedule_born(tmp_path, workers, task_id)
    _acknowledged_restart(queue, workers)
    assert queue.publish_queue_snapshot("planned_restart")
    queue.RUNNING.clear()
    workers.WORKERS.clear()
    monkeypatch.setattr("ouroboros.runtime_limits.get_max_workers", lambda: 1)
    queue.init(tmp_path)
    with _index_cannot_answer(tmp_path, "busy"):
        queue.restore_pending_from_snapshot()
    [row] = queue.PENDING
    digest = row["_working_recovery"]["pending_rolling_sha256"]
    from ouroboros import artifacts

    def full_disk(*args, **kwargs):
        raise OSError("fixture destination full")

    with monkeypatch.context() as patch:
        patch.setattr(artifacts, "store_actor_source_bytes", full_disk)
        _archive_recovery(queue)
    assert row["_working_recovery"]["pending_rolling_sha256"] == digest
    if receipt == "launched":
        write_task_result(tmp_path, task_id, "running", admitted_dispatch_attempt=2)
    elif receipt == "foreign":
        write_task_result(tmp_path, task_id, "running", schedule_admission={
            "token": "other", "schedule_id": "daily-review", "dispatch": "possible", "task": {"id": task_id}})
    with _gated_pack_reads(monkeypatch) as gate:
        runner = _archive_recovery(queue, thread=True)
        gate.duty = runner
        runner.start()
        assert gate.entered.wait(30), "the duty's pack read never began"
        queue.enqueue_task({"id": "healthy", "type": "task", "chat_id": 1, "text": "go"})
        [launched] = _assign_real(workers, state, monkeypatch)
        assert launched["id"] == "healthy"
        saved = {r["id"]: r for r in json.loads(queue.QUEUE_SNAPSHOT_PATH.read_bytes())["pending"]}
        assert saved[task_id]["task"]["_working_recovery"]["pending_rolling_sha256"] == digest
        assert not gate.foreign, gate.foreign
        gate.release.set()
        runner.join(30)
        assert not runner.is_alive()
    assert "pending_rolling_sha256" not in row["_working_recovery"] and row["_working_recovery"]["source_ref"]
    # The inert sink finished the healthy task. Its single place can now select the recovered one.
    workers.RUNNING.pop("healthy")
    workers.WORKERS.clear()
    if receipt != "matched":
        from ouroboros.work_stop import continuation_refusal
        assert not _assign_one(workers, state, monkeypatch, wid=8)
        assert continuation_refusal(row)["refusal_basis"] == (
            "dispatch_unconfirmed" if receipt == "launched" else "schedule_receipt_unverified")
        return
    [resumed] = _assign_one(workers, state, monkeypatch, wid=8)
    assert (resumed["id"], resumed["_attempt"]) == (task_id, 2)
    assert wc.recovery_source_for_task(tmp_path, resumed)["messages"] == expected


def test_a_second_planned_restart_names_a_successor_still_owed_its_digest(tmp_path, monkeypatch):
    """R5 (#3814): a planned Restart that comes while a returned successor still waits for its exact rolling digest
    names it among the work it returns, from the row alone (no archive read, no new right): the next boot, from an
    empty queue, restores exactly that waiting row with the same digest, and once the duty reads it the same attempt
    launches from those bytes."""
    from ouroboros import delegate_recovery
    from ouroboros import working_checkpoint as wc
    from ouroboros.delegate_restart_records import active_path
    from supervisor import queue, state, workers
    from tests.test_budget_pause_lineage_restore import _acknowledged_restart
    from tests.test_restart_saved_work import _schedule_born

    persist = queue.persist_queue_snapshot
    job, _checkpoint, expected = _packed_working_checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(queue, "persist_queue_snapshot", persist)
    task_id = job["task_id"]
    _schedule_born(tmp_path, workers, task_id)
    _acknowledged_restart(queue, workers)
    assert queue.publish_queue_snapshot("planned_restart")
    queue.RUNNING.clear()
    workers.WORKERS.clear()
    monkeypatch.setattr("ouroboros.runtime_limits.get_max_workers", lambda: 1)
    queue.init(tmp_path)
    with _index_cannot_answer(tmp_path, "busy"):
        queue.restore_pending_from_snapshot()
    [row] = queue.PENDING
    digest = row["_working_recovery"]["pending_rolling_sha256"]

    def no_payload(*_args, **_kwargs):
        raise AssertionError("a Restart's naming read the archive")

    with monkeypatch.context() as m:  # the second planned Restart, before the duty could read
        m.setattr(wc, "recovery_source_for_task", no_payload)
        m.setattr(wc, "load_recovery", no_payload)
        m.setattr(wc, "prepare_recovery", no_payload)
        _acknowledged_restart(queue, workers)
    active = json.loads(active_path(tmp_path).read_text(encoding="utf-8"))
    named = delegate_recovery._read_restart_transaction(tmp_path, active["transaction_id"])
    assert task_id in named["queue_ids"] and task_id not in named["return_ids"]
    assert queue.publish_queue_snapshot("planned_restart")
    queue.PENDING.clear()  # a new process: a queue left in memory would skip the restore under test
    workers.RUNNING.clear()
    workers.WORKERS.clear()
    queue.init(tmp_path)
    with _index_cannot_answer(tmp_path, "busy"):
        assert queue.restore_pending_from_snapshot() == 1
    [again] = queue.PENDING
    assert again is not row and (again["id"], again["_attempt"]) == (task_id, 2) and not again.get("_budget_pause_hold")
    assert again["_working_recovery"]["pending_rolling_sha256"] == digest and "source_ref" not in again["_working_recovery"]
    assert not _assign_one(workers, state, monkeypatch, wid=8), "a waiting digest launches nothing"
    workers.WORKERS.clear()
    _archive_recovery(queue)
    assert "pending_rolling_sha256" not in again["_working_recovery"] and again["_working_recovery"]["source_ref"]
    [resumed] = _assign_one(workers, state, monkeypatch, wid=8)
    assert (resumed["id"], resumed["_attempt"]) == (task_id, 2)
    assert wc.recovery_source_for_task(tmp_path, resumed)["messages"] == expected


@pytest.mark.parametrize("born", ["ordinary", "schedule"])
def test_a_second_restart_keeps_a_waiting_successor_whose_result_cannot_answer(tmp_path, monkeypatch, born):
    """R5 (#3814): at the boot after a second planned Restart the stored result of a successor still owed its digest
    cannot answer (a schedule-born row's dispatch receipt lives in it too). The same attempt comes back waiting under
    the same digest: never a failed terminalization, a hold or a release. The live pass keeps it alike; while its result
    or the delivery registry cannot answer, the duty reads no archive and decides nothing; once both answer, the same
    attempt launches from exactly those bytes."""
    from ouroboros import task_results
    from ouroboros import working_checkpoint as wc
    from ouroboros.work_stop import continuation_refusal
    from supervisor import queue, state, terminal_delivery, workers
    from tests.test_budget_pause_lineage_restore import _acknowledged_restart
    from tests.test_restart_saved_work import _schedule_born

    persist = queue.persist_queue_snapshot
    job, _checkpoint, expected = _packed_working_checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(queue, "persist_queue_snapshot", persist)
    task_id = job["task_id"]
    if born == "schedule":
        _schedule_born(tmp_path, workers, task_id)
    _acknowledged_restart(queue, workers)
    assert queue.publish_queue_snapshot("planned_restart")
    queue.RUNNING.clear()
    workers.WORKERS.clear()
    monkeypatch.setattr("ouroboros.runtime_limits.get_max_workers", lambda: 1)
    queue.init(tmp_path)
    with _index_cannot_answer(tmp_path, "busy"):
        queue.restore_pending_from_snapshot()
    [row] = queue.PENDING
    digest = row["_working_recovery"]["pending_rolling_sha256"]
    _acknowledged_restart(queue, workers)  # the second planned Restart names it from the row alone
    assert queue.publish_queue_snapshot("planned_restart")
    read = task_results.load_task_result

    def unanswered(root, tid, *args, **kwargs):  # the result, and the receipt in it, give no answer yet
        if str(tid) == task_id and kwargs.get("strict"):
            raise BlockingIOError("fixture: the task result cannot be read now")
        return read(root, tid, *args, **kwargs)

    queue.PENDING.clear()
    workers.RUNNING.clear()
    workers.WORKERS.clear()
    queue.init(tmp_path)
    with _index_cannot_answer(tmp_path, "busy"), monkeypatch.context() as m:
        m.setattr(task_results, "load_task_result", unanswered)
        assert queue.restore_pending_from_snapshot() == 1
    [again] = queue.PENDING
    assert again is not row and (again["id"], again["_attempt"]) == (task_id, 2)
    assert again["_working_recovery"]["pending_rolling_sha256"] == digest and "source_ref" not in again["_working_recovery"]
    assert not again.get("_terminalization_retry") and not continuation_refusal(again)
    with monkeypatch.context() as m:  # the live pass, while the stored status cannot answer either
        m.setattr("ouroboros.store_hot_facts.statuses",
                  lambda _root, ids, *_a, **_k: {tid: OSError("fixture: status unreadable") for tid in ids})
        assert not _assign_one(workers, state, m, wid=8)
    [kept] = queue.PENDING
    assert kept is again and not again.get("_terminalization_retry") and not continuation_refusal(again)
    workers.WORKERS.clear()
    archive_reads = []

    def no_archive(*args, **_kwargs):  # recorded: the duty logs and keeps waiting through any failed read
        archive_reads.append(args)
        raise AssertionError("the archive was read while the attempt's owner could not be read")

    for blind in ("result", "registry"):  # delivery unknown: no archive read, no decision, no new right
        with monkeypatch.context() as m:
            m.setattr(wc, "prepare_recovery", no_archive)
            if blind == "result":
                m.setattr(task_results, "load_task_result", unanswered)
            else:
                m.setattr(terminal_delivery, "terminal_answer_receipts", lambda *_a, **_k: {"registry": "unreadable"})
            _archive_recovery(queue)
        assert again["_working_recovery"]["pending_rolling_sha256"] == digest and not continuation_refusal(again)
    assert not archive_reads
    _archive_recovery(queue)
    assert "pending_rolling_sha256" not in again["_working_recovery"] and again["_working_recovery"]["source_ref"]
    [resumed] = _assign_one(workers, state, monkeypatch, wid=8)
    assert (resumed["id"], resumed["_attempt"]) == (task_id, 2)
    assert wc.recovery_source_for_task(tmp_path, resumed)["messages"] == expected


def test_an_unreadable_envelope_list_holds_until_discovery_then_keeps_the_known_pause_settling(tmp_path, monkeypatch):
    """#3814, strict and known together: while the list of the boot's saved envelopes cannot be read, the whole saved
    snapshot stays; the known request-only pause is already an ordinary settling PENDING row. Once the list reads, its
    discovery reads no archive and publishes that row with its record, until the archive recovery duty parks it at the
    clock its boot observed."""
    from ouroboros import budget_pause as bp
    from ouroboros import store, store_hot_facts
    from supervisor import queue, workers
    from supervisor.restart_retention import settling_pause
    from tests.test_budget_pause_lineage_restore import _acknowledged_restart

    persist = queue.persist_queue_snapshot
    job, _checkpoint, _expected = _packed_working_checkpoint(tmp_path, monkeypatch, pending_call=True)
    monkeypatch.setattr(queue, "persist_queue_snapshot", persist)
    task_id = job["task_id"]
    bp.set_budget_pause(tmp_path, task_id, {
        "pause_id": "restart-seed", "state": bp.STATE_PAUSING, "reason": "budget",
        "task_attempt": 1, "source_ref": None,
    })
    _acknowledged_restart(queue, workers)
    assert queue.publish_queue_snapshot("planned_restart")
    before = queue.QUEUE_SNAPSHOT_PATH.read_bytes()

    def busy(_root):
        raise store.StoreBusy("the envelope index is held at boot")

    with _index_cannot_answer(tmp_path, "busy"), monkeypatch.context() as m:
        m.setattr(store_hot_facts, "pausing_envelopes", busy)
        queue.PENDING.clear()
        workers.RUNNING.clear()
        workers.WORKERS.clear()
        queue.init(tmp_path)
        assert queue.restore_pending_from_snapshot() == 1
        [row] = queue.PENDING
        record = settling_pause(row)
        assert (row["id"], row["_attempt"], record["pause_source"]) == (task_id, 1, "restart_during_pausing")
        assert queue.publish_queue_snapshot("envelopes_unread") is False
        assert queue.QUEUE_SNAPSHOT_PATH.read_bytes() == before
    with _gated_pack_reads(monkeypatch) as gate:  # no thread is the duty's: any archive read is a publication's
        assert queue.publish_queue_snapshot("envelopes_read")
        assert not gate.foreign, gate.foreign
    saved = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_bytes())
    assert not saved["running"] and [item["id"] for item in saved["pending"]] == [task_id]
    assert saved["pending"][0]["task"]["_budget_pause"]["settling"] == record
    _archive_recovery(queue)
    pause = bp.budget_pause_row(tmp_path, task_id)
    assert (pause["state"], pause["pause_id"], pause["task_attempt"]) == (bp.STATE_PAUSED, "restart-seed", 1)
    assert pause["paused_at"] == record["observed_at"]
    assert queue.PENDING == [row] and not settling_pause(row)


def test_the_late_envelope_pass_reads_no_archive_for_a_request_only_pause(tmp_path, monkeypatch):
    """The late envelope pass runs inside a publication, which reads no archive: a request-only pause it meets becomes
    the same settling row a busy archive leaves, its durable pause and rolling bytes untouched (#3814)."""
    from ouroboros import budget_pause as bp
    from supervisor import queue_snapshot
    from supervisor.restart_retention import settling_pause

    job, checkpoint, _expected = _packed_working_checkpoint(tmp_path, monkeypatch)
    task_id = job["task_id"]
    bp.set_budget_pause(tmp_path, task_id, {
        "pause_id": "late-seed", "state": bp.STATE_PAUSING, "reason": "budget",
        "task_attempt": 1, "source_ref": None,
    })
    before, rolling = bp.budget_pause_row(tmp_path, task_id), checkpoint.read_bytes()
    with _gated_pack_reads(monkeypatch) as gate:
        [row] = queue_snapshot._park_pausing_running_rows(
            [{"id": task_id, "task": dict(job["task"]), "attempt": 1, "pausing_envelope": True}], [],
            strict=True, read_archive=False)
        assert not gate.foreign, gate.foreign
    record = settling_pause(row)
    assert (row["id"], row["_attempt"]) == (task_id, 1)
    assert (record["pause_id"], record["task_attempt"], record["pause_source"]) == (
        "late-seed", 1, "restart_during_pausing")
    assert bp.budget_pause_row(tmp_path, task_id) == before and checkpoint.read_bytes() == rolling


@pytest.mark.parametrize("index", ["readable", "busy"])
def test_a_boot_takes_its_pause_clock_and_stops_before_any_archive_read(tmp_path, monkeypatch, index):
    """#3814: a boot completing a request-only pause from the dead attempt's working state takes the pause's clock
    and issues its stops before the archive is read, so a slow read adds no execution and an unanswered one delays no
    stop. Readable, the pause completes at that clock with those stops; unanswered, the settling row keeps both."""
    from contextlib import nullcontext

    from ouroboros import budget_pause as bp
    from ouroboros import store
    from ouroboros import working_checkpoint as wc
    from ouroboros.task_results import load_task_result
    from supervisor import queue_snapshot
    from supervisor.restart_retention import settling_pause

    job, _checkpoint, _expected = _packed_working_checkpoint(tmp_path, monkeypatch)
    task_id = job["task_id"]
    bp.set_budget_pause(tmp_path, task_id, {
        "pause_id": "boot-seed", "state": bp.STATE_PAUSING, "reason": "budget", "task_attempt": 1, "source_ref": None})
    clock = _fake_clock(monkeypatch)
    restored_at, read = clock[0], wc._recovery_bytes
    seen = _observed_stops(monkeypatch, clock)

    def slow(*args, **kwargs):  # the archive answers late, or not at all
        clock[0] += 50
        return read(*args, **kwargs)

    monkeypatch.setattr(wc, "_recovery_bytes", slow)
    guard = _index_cannot_answer(tmp_path, "busy") if index == "busy" else nullcontext()
    with guard, store.acquisition_budget(0):
        [row] = queue_snapshot._park_pausing_running_rows(
            [{"id": task_id, "task": dict(job["task"]), "attempt": 1}], [], strict=True)
    [(at, policy, prior, issued)] = seen
    assert (at, policy, prior) == (restored_at, bp.STOP_POLICY_ALL, None)
    pause = load_task_result(tmp_path, task_id)["budget_pause"]
    if index == "busy":
        record = settling_pause(row)
        assert (record["observed_at"], record["external_runs"], pause["source_ref"]) == (restored_at, issued, None)
    else:
        assert not settling_pause(row) and pause["source_ref"]
        assert (pause["paused_at"], pause["external_runs"]) == (restored_at, issued)


def test_a_frozen_successor_source_is_fixed_once_while_its_dispatch_decision_waits(tmp_path, monkeypatch):
    """#3814, the successor half: the duty freezes a returned successor's exact rolling digest once, whatever its
    dispatch verdict. While that verdict cannot be read the row keeps waiting beside the frozen source, never launched,
    and a later pass reads no archive again; the decided verdict frees the same attempt over exactly those bytes."""
    from ouroboros import store
    from ouroboros import working_checkpoint as wc
    from ouroboros.work_stop import continuation_refusal
    from supervisor import queue, schedule_occurrence, workers
    from supervisor.queue_snapshot import archive_recovery_owed
    from supervisor.restart_retention import recover_saved_running

    job, _checkpoint, expected = _packed_working_checkpoint(tmp_path, monkeypatch)
    task_id = job["task_id"]
    job["task"]["execution_timeout_sec"] = job["meta"]["task"]["execution_timeout_sec"] = 900
    job["meta"]["started_at"] = time.time() - 20
    queue.RUNNING.clear()  # absent after the restart; the snapshot still has job['meta']
    workers.WORKERS.clear()
    with _index_cannot_answer(tmp_path, "busy"), store.acquisition_budget(0):
        [row] = recover_saved_running([job["meta"]], tmp_path, transaction={"return_ids": [task_id]}, cause="restart")
    digest = row["_working_recovery"]["pending_rolling_sha256"]
    queue.PENDING.append(row)
    prepare, freezes = wc.prepare_recovery, []

    def counted(*args, **kwargs):
        freezes.append(kwargs.get("expected_sha256"))
        return prepare(*args, **kwargs)

    monkeypatch.setattr(wc, "prepare_recovery", counted)
    with monkeypatch.context() as m:
        m.setattr(schedule_occurrence, "restore_verdict", lambda _task, **_k: "busy")  # the receipt cannot be read now
        _archive_recovery(queue)
        source = row["_working_recovery"]
        assert freezes == [digest] and source["pending_rolling_sha256"] == digest and source["source_ref"]
        assert archive_recovery_owed(queue) and not continuation_refusal(row)  # waiting, not refused
        _archive_recovery(queue)  # the verdict still waits: no second archive read, no rewrite
        assert freezes == [digest] and row["_working_recovery"] is source
    from ouroboros.evidence_packs import SidecarCorrupt

    def wrapped():  # a reader's refusal whose cause is the same temporary read failure (``read_sidecar``)
        try:
            raise BlockingIOError("fixture: the frozen source cannot be read now")
        except BlockingIOError as exc:
            raise SidecarCorrupt("fixture: unreadable sidecar") from exc

    for failure in (BlockingIOError("fixture: the frozen source cannot be read now"), None):
        with monkeypatch.context() as m:
            def unanswered(*_args, _failure=failure, **_kwargs):
                if _failure is None:
                    wrapped()
                raise _failure

            m.setattr(wc, "recovery_source_for_task", unanswered)  # the decision's own read gives no answer yet
            _archive_recovery(queue)
            assert freezes == [digest] and row["_working_recovery"] is source and archive_recovery_owed(queue)
    _archive_recovery(queue)
    assert "pending_rolling_sha256" not in row["_working_recovery"] and freezes == [digest]
    assert row["_working_recovery"] == {key: value for key, value in source.items() if key != "pending_rolling_sha256"}
    assert not archive_recovery_owed(queue) and not continuation_refusal(row) and "_budget_pause_hold" not in row
    assert queue.PENDING == [row] and (row["id"], row["_attempt"]) == (task_id, 2)
    assert wc.recovery_source_for_task(tmp_path, row)["messages"] == expected


def test_a_deadline_past_a_frozen_source_waits_for_its_owed_decision_then_expires_it(tmp_path, monkeypatch):
    """R5 (#3814): a pending deadline that elapsed while the frozen successor's dispatch decision is still owed reads no
    saved payload under Q and settles nothing: the duty keeps custody, no deadline is extended and nothing launches.
    Once the duty decided, the very next timeout pass expires the row and assignment gives it no work."""
    import queue as stdqueue

    from ouroboros import store
    from ouroboros import working_checkpoint as wc
    from supervisor import queue, queue_timeouts, schedule_occurrence, state, workers
    from supervisor.restart_retention import recover_saved_running

    job, _checkpoint, _expected = _packed_working_checkpoint(tmp_path, monkeypatch)
    task_id = job["task_id"]
    queue.RUNNING.clear()
    workers.WORKERS.clear()
    with _index_cannot_answer(tmp_path, "busy"), store.acquisition_budget(0):
        [row] = recover_saved_running([job["meta"]], tmp_path, transaction={"return_ids": [task_id]}, cause="restart")
    queue.PENDING.append(row)
    with monkeypatch.context() as m:
        m.setattr(schedule_occurrence, "restore_verdict", lambda _task, **_k: "busy")  # the receipt cannot be read now
        _archive_recovery(queue)
    source = row["_working_recovery"]
    assert source["source_ref"] and source["pending_rolling_sha256"]  # frozen, its decision still owed
    row["deadline_at"] = "2000-01-01T00:00:00Z"
    jobs = stdqueue.Queue()
    monkeypatch.setattr(queue, "_reap_queue", jobs)
    monkeypatch.setattr(queue_timeouts, "_pending_deadline_jobs", {})

    def no_payload(*_args, **_kwargs):
        raise AssertionError("the saved payload was read while its archive decision is owed")

    with monkeypatch.context() as m:
        m.setattr(wc, "recovery_source_for_task", no_payload)
        m.setattr(wc, "load_recovery", no_payload)
        assert not queue_timeouts.pending_deadline_expirable(row)
        queue.enforce_task_timeouts()
        assert not _assign_one(workers, state, monkeypatch)
    assert queue.PENDING == [row] and jobs.empty() and "_terminalization_retry" not in row
    assert row["_working_recovery"] is source and row["deadline_at"] == "2000-01-01T00:00:00Z"
    workers.WORKERS.clear()
    _archive_recovery(queue)  # the decision is read: the duty ends, and the deadline is due at once
    assert "pending_rolling_sha256" not in row["_working_recovery"]
    queue.enforce_task_timeouts()
    assert row["_terminalization_retry"]["trigger"] == "deadline" and not jobs.empty()
    assert not _assign_one(workers, state, monkeypatch), "no work after its deadline"


def _owed_rolling_successor(root, task_id):
    """``owed_archive_read`` (tests/_live_set.py) on its own root: correct old rolling bytes in the shared format (no
    dispatch protocol), a running result without an addressed dispatch mark, and the successor row owing that digest."""
    import gzip
    import hashlib

    from ouroboros import working_checkpoint as wc
    from ouroboros.shared_values import token

    write_task_result(root, task_id, "running", root_task_id=task_id)
    message = {"role": "user", "content": "the saved conversation part"}
    part = json.dumps(message).encode("utf-8")
    blob = root / "observability" / "blobs" / f"{hashlib.sha256(part).hexdigest()}.json.gz"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(gzip.compress(part))
    data = json.dumps({"format": wc.WORKING_SHARED_FORMAT, "state": {
        "task_id": task_id, "task_attempt": 1, "messages": [token(hashlib.sha256(part).hexdigest())],
        "working": {"boundary": "post_batch", "seq": 1, "saved_at": ""}}}).encode("utf-8")
    rolling = wc.checkpoint_path(root, task_id, 1, create=True)
    rolling.write_bytes(data)
    row = {"id": task_id, "type": "task", "chat_id": 1, "text": "returned", "root_task_id": task_id, "_attempt": 2,
           "_working_recovery": {"source_kind": "working", "source_task_id": task_id, "from_attempt": 1,
                                 "cause": "restart", "pending_rolling_sha256": hashlib.sha256(data).hexdigest()}}
    return row, rolling, data, message


@pytest.mark.parametrize("owner", ["none", "terminal", "saved-park", "chosen-park", "answer-after-freeze",
                                   "answer-during-read"])
def test_an_owed_archive_read_ends_on_its_read_outcome_and_the_next_pass_rests(tmp_path, monkeypatch, owner):
    """#3814, one pass of ``freeze_pending_checkpoints`` over an isolated queue. Old bytes without a dispatch mark
    freeze once into an exact source and the refusal read over it ends the duty: the outcome stays unknown, held.
    An owner the records name before the read, while it runs or after the ref was fixed ends the duty with no active
    ref; a park already chosen on the row keeps its marker. The rolling bytes never change; only the duty's own
    decision reaches the result the task already had (``_project_refusal``), an owner's result stays its writer's,
    and the next pass changes nothing."""
    from ouroboros import working_checkpoint as wc
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import continuation_refusal
    from supervisor import schedule_occurrence, terminal_delivery
    from supervisor.queue_snapshot import archive_recovery_owed
    from supervisor.restart_retention import freeze_pending_checkpoints

    from supervisor import queue_publication

    monkeypatch.setattr(queue_publication, "_STATE", dict(queue_publication._STATE))  # this pass's mark stays here
    task_id = "archive-owed"
    row, rolling, data, message = _owed_rolling_successor(tmp_path, task_id)
    digest = row["_working_recovery"]["pending_rolling_sha256"]
    q = SimpleNamespace(DRIVE_ROOT=tmp_path, _queue_lock=threading.RLock(), PENDING=[row])

    def answer():
        terminal_delivery.register_delivery(tmp_path, terminal_delivery.delivery_id_for(task_id, "the answer"))

    if owner == "terminal":
        write_task_result(tmp_path, task_id, "completed", result="done")
    elif owner in {"saved-park", "chosen-park"}:  # its saved state exists; the duty reads only the park's record
        ref = store_actor_source_bytes(tmp_path, task_id, category="context_checkpoints", source_id="owner-wait-w1",
                                       data=json.dumps({"task_id": task_id, "task_attempt": 1, "wait_id": "w1"})
                                       .encode("utf-8"), extension="json")
        write_task_result(tmp_path, task_id, "running", owner_wait={
            "wait_id": "w1", "state": "waiting", "task_attempt": 1, "source_ref": ref})
        if owner == "chosen-park":
            row["_owner_wait_resume"] = {"wait_id": "w1", "task_attempt": 1, "source_ref": ref}
    chosen = copy.deepcopy(row.get("_owner_wait_resume"))
    prepare, freezes = wc.prepare_recovery, []

    def counted(*args, **kwargs):
        freezes.append(kwargs.get("expected_sha256"))
        frozen = prepare(*args, **kwargs)
        if owner == "answer-during-read":
            answer()  # registered while the rolling bytes were read
        return frozen

    monkeypatch.setattr(wc, "prepare_recovery", counted)
    if owner == "answer-after-freeze":
        with monkeypatch.context() as m:
            m.setattr(schedule_occurrence, "restore_verdict", lambda _task, **_k: "busy")
            freeze_pending_checkpoints(q)
        assert row["_working_recovery"]["source_ref"] and row["_working_recovery"]["pending_rolling_sha256"] == digest
        answer()
    stored = load_task_result(tmp_path, task_id, strict=True)
    freeze_pending_checkpoints(q)
    decided, hold = row["_working_recovery"], continuation_refusal(row)
    assert q.PENDING == [row] and not archive_recovery_owed(q)
    assert not {"pending_rolling_sha256", "unavailable_rolling_sha256"} & decided.keys()
    result = load_task_result(tmp_path, task_id, strict=True)
    assert rolling.read_bytes() == data
    if owner == "none":
        assert freezes == [digest] and wc.recovery_source_for_task(tmp_path, row)["messages"] == [message]
        assert hold["refusal_basis"] == "resume_evidence_unavailable"  # read, and still unknown
        assert (result["status"], result["reason_code"], result["root_task_id"]) == (
            "scheduled", "restore_refused", stored["root_task_id"])  # the same decision, merged into that result
        assert {key: result["resource_limit"].get(key) for key in ("status", "reason", "refusal_basis")} == {
            "status": "budget_hold", "reason": "dispatch_outcome_unknown",
            "refusal_basis": "resume_evidence_unavailable"}
    else:
        assert result == stored  # an owner's result is its own writer's
        assert "source_ref" not in decided  # no active ref left to replay
        assert freezes == ([digest] if owner.startswith("answer") else [])  # never before an owner, never twice
        if owner == "chosen-park":
            assert row["_owner_wait_resume"] == chosen and "_budget_pause_hold" not in row
        else:
            assert hold["refusal_basis"] == ("task_terminal" if owner == "terminal" else "saved_work_unverified")
    before = copy.deepcopy(row)
    freeze_pending_checkpoints(q)  # the next pass rests
    assert row == before and row["_working_recovery"] is decided and len(freezes) <= 1
    assert load_task_result(tmp_path, task_id, strict=True) == result


def test_an_answer_registered_during_the_decision_read_keeps_the_attempt_held(tmp_path, monkeypatch):
    """R5 (#3814): the duty's last archive read, the frozen source its dispatch decision reads, can meet the answer the
    dead attempt actually returned, registered meanwhile. The owner read after that payload read ends the duty with
    no source to replay: the attempt that would otherwise launch stays held, nothing is sent again and the answer's
    result keeps its writer's word."""
    from ouroboros import store
    from ouroboros import working_checkpoint as wc
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import continuation_refusal
    from supervisor import queue, state, terminal_delivery, workers
    from supervisor.queue_snapshot import archive_recovery_owed
    from supervisor.restart_retention import REFUSAL_UNSAID, recover_saved_running

    job, _checkpoint, _expected = _packed_working_checkpoint(tmp_path, monkeypatch)
    task_id = job["task_id"]
    queue.RUNNING.clear()  # absent after the restart; the snapshot still has job['meta']
    workers.WORKERS.clear()
    with _index_cannot_answer(tmp_path, "busy"), store.acquisition_budget(0):
        [row] = recover_saved_running([job["meta"]], tmp_path, transaction={"return_ids": [task_id]}, cause="restart")
    queue.PENDING.append(row)
    stored, read = load_task_result(tmp_path, task_id, strict=True), wc.recovery_source_for_task

    def answered_during_the_read(*args, **kwargs):
        source = read(*args, **kwargs)
        terminal_delivery.register_delivery(tmp_path, terminal_delivery.delivery_id_for(task_id, "the answer"))
        return source

    with monkeypatch.context() as m:
        m.setattr(wc, "recovery_source_for_task", answered_during_the_read)
        _archive_recovery(queue)
    decided = row["_working_recovery"]
    assert not {"pending_rolling_sha256", "source_ref"} & decided.keys() and not archive_recovery_owed(queue)
    assert continuation_refusal(row)["refusal_basis"] == "saved_work_unverified" and REFUSAL_UNSAID not in row
    assert load_task_result(tmp_path, task_id, strict=True) == stored
    assert not _assign_one(workers, state, monkeypatch), "an answered attempt never launches again"


@pytest.mark.parametrize("later", ["none", "terminal", "resumed", "different_refusal"])
def test_a_busy_result_gets_the_duty_refusal_on_a_later_pass_without_a_new_read(tmp_path, monkeypatch, later):
    """R5 (#3814): the refusal a pass decided over a frozen source, when the stored result is busy at its write, stays
    owed on the row (``REFUSAL_UNSAID``) and keeps the duty due. The next pass writes exactly that undelivered
    projection and reads no archive; a terminal stored meanwhile keeps its word and a Resume that cleared the refusal
    leaves nothing to say: either way the debt ends."""
    from ouroboros import working_checkpoint as wc
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import clear_refusal, continuation_refusal, refuse_continuation
    from supervisor import queue_publication, restart_retention
    from supervisor.queue_snapshot import archive_recovery_owed, settle_archive_recovery
    from supervisor.restart_retention import REFUSAL_UNSAID, freeze_pending_checkpoints

    monkeypatch.setattr(queue_publication, "_STATE", dict(queue_publication._STATE))
    task_id = "archive-busy-result"
    row, _rolling, _data, _message = _owed_rolling_successor(tmp_path, task_id)
    q = SimpleNamespace(DRIVE_ROOT=tmp_path, _queue_lock=threading.RLock(), PENDING=[row])
    stored = load_task_result(tmp_path, task_id, strict=True)

    def busy(*_args, **_kwargs):
        error = TimeoutError("cancel-intent projection lock unavailable")
        error.reason = "contention"
        raise error

    with monkeypatch.context() as m:
        m.setattr(restart_retention, "_archive_result_commit", busy)
        freeze_pending_checkpoints(q)
    refusal = continuation_refusal(row)
    assert refusal["refusal_basis"] == "resume_evidence_unavailable" and row[REFUSAL_UNSAID] == {"attempt": 2, "refusal": refusal}
    assert load_task_result(tmp_path, task_id, strict=True) == stored and archive_recovery_owed(q)
    if later == "terminal":
        write_task_result(tmp_path, task_id, "completed", result="done")
    elif later == "resumed":
        clear_refusal(row)
    elif later == "different_refusal":
        refuse_continuation(row, {**refusal, "refusal_basis": "saved_work_unverified"})
    before = load_task_result(tmp_path, task_id, strict=True)

    def no_read(*_args, **_kwargs):
        raise AssertionError("the retry read the archive")

    for name in ("prepare_recovery", "recovery_source_for_task", "load_recovery"):
        monkeypatch.setattr(wc, name, no_read)
    settle_archive_recovery(q, stop_requested=lambda: False)
    result = load_task_result(tmp_path, task_id, strict=True)
    assert REFUSAL_UNSAID not in row and not archive_recovery_owed(q) and q.PENDING == [row]
    if later == "none":
        assert (result["status"], result["reason_code"]) == ("scheduled", "restore_refused")
        assert result["resource_limit"]["refusal_basis"] == "resume_evidence_unavailable"
    else:
        assert result == before  # a terminal keeps its word; a cleared refusal has nothing left to say


@pytest.mark.parametrize("later", ["none", "stop", "answer", "park"])
def test_a_refusal_still_owed_to_its_result_survives_an_ordinary_save_and_load(tmp_path, monkeypatch, later):
    """R5 (#3814): the write a pass owes to a busy result (``REFUSAL_UNSAID``: its attempt and exact refusal) travels
    with the row through an ordinary snapshot and restore, as the row's own decision does, and keeps the duty due.
    The next pass writes just that refusal without opening the archive. An unanswered ownership read keeps it owed;
    a Stop, answer or exact park that now owns the attempt keeps its own result instead."""
    from ouroboros import working_checkpoint as wc
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import continuation_refusal
    from supervisor import queue, restart_retention, terminal_delivery, workers
    from supervisor.queue_snapshot import archive_recovery_owed
    from supervisor.restart_retention import REFUSAL_UNSAID

    task_id, row, _expected = _settling_pause(tmp_path, monkeypatch)
    _lose_other_tasks_pack(tmp_path)  # its working state is proven lost
    stored = load_task_result(tmp_path, task_id, strict=True)

    def busy(*_args, **_kwargs):
        error = TimeoutError("cancel-intent projection lock unavailable")
        error.reason = "contention"
        raise error

    with monkeypatch.context() as m:
        m.setattr(restart_retention, "_archive_result_commit", busy)
        _archive_recovery(queue)
    refusal = continuation_refusal(row)
    assert refusal["reason"] == "restore_refused:pause_source_unreadable"
    assert row[REFUSAL_UNSAID] == {"attempt": 1, "refusal": refusal} and archive_recovery_owed(queue)
    assert load_task_result(tmp_path, task_id, strict=True) == stored
    assert queue.publish_queue_snapshot("refusal_unsaid")
    saved = {item["id"]: item["task"] for item in json.loads(queue.QUEUE_SNAPSHOT_PATH.read_bytes())["pending"]}
    assert saved[task_id].get(REFUSAL_UNSAID) == row[REFUSAL_UNSAID]
    queue.PENDING.clear()
    workers.RUNNING.clear()
    workers.WORKERS.clear()
    queue.init(tmp_path)
    assert queue.restore_pending_from_snapshot() == 1
    [again] = queue.PENDING
    assert again is not row and again[REFUSAL_UNSAID] == row[REFUSAL_UNSAID] and continuation_refusal(again) == refusal
    assert archive_recovery_owed(queue) and load_task_result(tmp_path, task_id, strict=True) == stored
    if later == "stop":
        request_cancel(tmp_path, task_id, source="test", reason="accepted Stop")
    elif later == "answer":
        terminal_delivery.register_delivery(tmp_path, terminal_delivery.delivery_id_for(task_id, "the answer"))
    elif later == "park":
        from ouroboros.artifacts import store_actor_source_bytes

        wait = {"wait_id": "later-wait", "task_id": task_id, "task_attempt": 1}
        ref = store_actor_source_bytes(tmp_path, task_id, category="context_checkpoints", source_id="owner-wait",
                                      data=json.dumps(wait).encode(), extension="json")
        write_task_result(tmp_path, task_id, "running", owner_wait={**wait, "state": "waiting", "source_ref": ref})
    before = load_task_result(tmp_path, task_id, strict=True)
    archive_reads = []

    def no_read(*args, **_kwargs):  # recorded: a pass may log a failed read and go on
        archive_reads.append(args)
        raise AssertionError("the owed write read the archive")

    for name in ("prepare_recovery", "recovery_source_for_task", "load_recovery", "complete_pause_from_working"):
        monkeypatch.setattr(wc, name, no_read)
    if later == "none":
        with monkeypatch.context() as m:
            m.setattr(terminal_delivery, "terminal_answer_receipts", lambda *_args, **_kw: {"registry": "unreadable"})
            _archive_recovery(queue)
        assert again.get(REFUSAL_UNSAID) == row[REFUSAL_UNSAID] and load_task_result(tmp_path, task_id, strict=True) == before
    _archive_recovery(queue)
    result = load_task_result(tmp_path, task_id, strict=True)
    assert not archive_reads
    assert REFUSAL_UNSAID not in again and not archive_recovery_owed(queue) and queue.PENDING == [again]
    if later == "none":
        assert (result["status"], result["reason_code"]) == ("scheduled", "restore_refused")
        assert result["resource_limit"]["reason"] == refusal["reason"]
    else:
        assert result == before  # a stronger owner registered since the decision: nothing was written over it


@pytest.mark.parametrize("change", ["none", "terminal", "accepted_stop", "newer_record", "other_attempt", "left_queue",
                                    "explicit_hold", "no_result"])
def test_an_archive_duty_refusal_reaches_only_its_rows_existing_result(tmp_path, change):
    """The writer half of the status contract (#3814): the point refusal an archive recovery pass decided on a row
    reaches that row's stored result outside Q through the hold projection (``project_hold_result``): ``scheduled``
    under the record's own policy, the result's other fields kept. Only while the same queued row still carries that
    same record for the same attempt and no explicit hold, read without Q: a stored terminal, a newer record, another
    attempt, a row gone from the queue or an explicit hold keep their word, no result is created, and the row itself
    is never touched."""
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import refuse_continuation, stop_record
    from supervisor.restart_retention import _project_refusal

    task_id = "held-row"
    row = {"id": task_id, "type": "task", "root_task_id": task_id, "_attempt": 2,
           "_working_recovery": {"source_kind": "working", "source_task_id": task_id, "from_attempt": 1}}
    refusal = refuse_continuation(row, stop_record("dispatch_outcome_unknown", held_at="2026-12-02T00:00:00+00:00",
                                                   binding={"refusal_basis": "saved_work_unverified"}))
    q = SimpleNamespace(PENDING=[row])  # no queue lock: the check never takes Q
    if change == "terminal":
        write_task_result(tmp_path, task_id, "completed", result="done")
    elif change != "no_result":
        write_task_result(tmp_path, task_id, "running", root_task_id=task_id, text="the saved request")
    if change == "newer_record":
        refuse_continuation(row, stop_record("dispatch_outcome_unknown", held_at="2026-12-02T00:00:01+00:00",
                                             binding={"refusal_basis": "resume_evidence_unavailable"}))
    elif change == "other_attempt":
        row["_attempt"] = 3
    elif change == "left_queue":
        q.PENDING.clear()
    elif change == "explicit_hold":
        row["_budget_pause_hold"] = stop_record("owner_restart_hold", held_at="2026-12-02T00:00:01+00:00")
    elif change == "accepted_stop":  # the accepted Stop lives in its own record before the queue removes the row
        from ouroboros.cancel_intents import request_cancel

        request_cancel(tmp_path, task_id, source="test", reason="accepted Stop")
    before, kept = load_task_result(tmp_path, task_id), copy.deepcopy(row)
    _project_refusal(q, row, 2, refusal, tmp_path)
    after = load_task_result(tmp_path, task_id)
    assert row == kept
    if change != "none":
        assert after == before
        return
    assert (after["status"], after["reason_code"], after["text"]) == ("scheduled", "restore_refused",
                                                                      "the saved request")
    assert {key: after["resource_limit"].get(key) for key in ("status", "reason", "refusal_basis", "dispatch_unknown")
            } == {"status": "budget_hold", "reason": "dispatch_outcome_unknown",
                  "refusal_basis": "saved_work_unverified", "dispatch_unknown": True}


@pytest.mark.parametrize("answer", ["owed", "delivered", "unreadable", "none"])
def test_an_answer_registered_during_the_launch_read_sends_no_second_attempt(tmp_path, monkeypatch, answer):
    """Assignment reads a returned successor's exact saved work (``_working_source``) right before
    its dispatch mark. The attempt it continues may register its answer during that read before its stored result
    records any end: the final path owes the answer before its terminal write. The mark's transaction and
    every readback read the outbox, so nothing is put, attempt 1's result and mark stand, and the row stays queued
    while an ordinary neighbour launches. An unreadable outbox proves no answer either way: the successor waits and
    launches once it reads again; with no answer it launches at once."""
    from ouroboros import store
    from ouroboros import working_checkpoint as wc
    from ouroboros.task_results import load_task_result
    from supervisor import queue, state, task_admission, terminal_delivery, workers
    from supervisor.restart_retention import recover_saved_running

    job, _checkpoint, expected = _packed_working_checkpoint(tmp_path, monkeypatch)
    task_id = job["task_id"]
    queue.RUNNING.clear()  # absent after the restart; the snapshot still has job['meta']
    workers.WORKERS.clear()
    with store.acquisition_budget(0):
        [row] = recover_saved_running([job["meta"]], tmp_path, transaction={"return_ids": [task_id]}, cause="restart")
    assert row["_attempt"] == 2
    queue.PENDING.append(row)
    stored, read, reads = load_task_result(tmp_path, task_id, strict=True), task_admission._working_source, []
    registry = tmp_path / "state" / "terminal_deliveries.json"
    assert stored["admitted_dispatch_attempt"] == 1

    def answered_during_the_read(task, drive_root):
        source = read(task, drive_root)
        if not reads and answer == "owed":  # the final path's own debt (``register_final_answer_owed``)
            assert terminal_delivery.register_pending_delivery(tmp_path, {
                "type": "send_message", "chat_id": 1, "task_id": task_id, "text": "the answer",
                "delivery_id": terminal_delivery.delivery_id_for(task_id, "the answer")})
        elif not reads and answer == "delivered":
            terminal_delivery.register_delivery(tmp_path, terminal_delivery.delivery_id_for(task_id, "the answer"))
        elif not reads and answer == "unreadable":
            registry.parent.mkdir(parents=True, exist_ok=True)
            registry.write_bytes(b"{")
        reads.append(task.get("_attempt"))
        return source

    with monkeypatch.context() as m:
        m.setattr(task_admission, "_working_source", answered_during_the_read)
        launched = _assign_one(workers, state, monkeypatch)
    assert reads and reads[0] == 2, "the decision read of this pass is the one the answer met"
    if answer == "none":
        assert [(item["id"], item["_attempt"]) for item in launched] == [(task_id, 2)]
        assert wc.recovery_source_for_task(tmp_path, launched[0])["messages"] == expected
    else:
        assert not launched and task_id not in workers.RUNNING and any(item is row for item in queue.PENDING)
        after = load_task_result(tmp_path, task_id, strict=True)
        assert after == stored and after["admitted_dispatch_attempt"] == 1  # nothing was marked for attempt 2
        workers.WORKERS.clear()  # its idle place serves the neighbour below
    queue.enqueue_task({"id": "healthy", "type": "task", "chat_id": 1, "text": "go"})
    [healthy] = _assign_one(workers, state, monkeypatch, wid=8)
    assert healthy["id"] == "healthy"
    workers.RUNNING.pop("healthy")
    if answer == "none":
        return
    workers.WORKERS.clear()
    assert load_task_result(tmp_path, task_id, strict=True) == stored
    if answer != "unreadable":
        assert not _assign_one(workers, state, monkeypatch, wid=9), "an answered attempt never launches again"
        assert load_task_result(tmp_path, task_id, strict=True) == stored
        return
    registry.unlink()  # the outbox answers again, and it holds no answer of this task
    [resumed] = _assign_one(workers, state, monkeypatch, wid=9)
    assert (resumed["id"], resumed["_attempt"]) == (task_id, 2)
    assert wc.recovery_source_for_task(tmp_path, resumed)["messages"] == expected
    assert load_task_result(tmp_path, task_id, strict=True)["admitted_dispatch_attempt"] == 2


@pytest.mark.parametrize("answer", ["unreadable", "owed"])
def test_a_successor_the_outbox_refuses_leaves_the_one_slot_to_its_neighbour_on_the_admission_lane(
        tmp_path, monkeypatch, answer):
    """A returned successor heads the queue, one worker is idle and a real preparation generation is open: the launch
    reserves on its admission lane, where the mark's write refuses a successor whose earlier attempt's answer the
    outbox holds or cannot read, after the pass already gave that row the slot. A chooser that asked only the launch
    took the same head row every pass, and the ordinary neighbour behind it never ran. The chooser reads the same
    outbox outside Q (``dispatch_choice._own_refusal``): the pass claims only the neighbour, which runs; the successor
    keeps its attempt, saved source and result. Nothing is kept: once the outbox reads again without an answer of this
    task, the successor launches on the lane with its exact saved messages; an owed answer keeps it from relaunching."""
    from ouroboros import store
    from ouroboros import working_checkpoint as wc
    from ouroboros.task_results import load_task_result
    from supervisor import queue, state, terminal_delivery, worker_assignment, workers
    from supervisor import workspace_preparation as prep
    from supervisor.restart_retention import recover_saved_running

    job, _checkpoint, expected = _packed_working_checkpoint(tmp_path, monkeypatch)
    task_id = job["task_id"]
    queue.RUNNING.clear()  # absent after the restart; the snapshot still has job['meta']
    workers.WORKERS.clear()
    with store.acquisition_budget(0):
        [row] = recover_saved_running([job["meta"]], tmp_path, transaction={"return_ids": [task_id]}, cause="restart")
    queue.PENDING.append(row)
    queue.enqueue_task({"id": "healthy", "type": "task", "chat_id": 1, "text": "go"})
    assert sorted(queue.PENDING, key=queue._queue_sort_key)[0] is row, "the successor heads the queue"
    registry = tmp_path / "state" / "terminal_deliveries.json"
    if answer == "owed":  # the final path's own debt (``register_final_answer_owed``)
        assert terminal_delivery.register_pending_delivery(tmp_path, {
            "type": "send_message", "chat_id": 1, "task_id": task_id, "text": "the answer",
            "delivery_id": terminal_delivery.delivery_id_for(task_id, "the answer")})
    else:
        registry.parent.mkdir(parents=True, exist_ok=True)
        registry.write_bytes(b"{")
    stored, source = load_task_result(tmp_path, task_id, strict=True), copy.deepcopy(row["_working_recovery"])
    claims, claim = [], worker_assignment._claim_worker_launch

    def claimed(queue_, candidate, *args, **kwargs):  # every row a pass reserves a slot for
        claims.append(candidate["id"])
        return claim(queue_, candidate, *args, **kwargs)

    monkeypatch.setattr(worker_assignment, "_claim_worker_launch", claimed)

    def one_slot_pass(wid):
        """One assignment pass over one idle worker; what it puts arrives from the lane."""
        sent = []
        workers.WORKERS.clear()
        workers.WORKERS[wid] = affirm_ready(SimpleNamespace(
            wid=wid, busy_task_id=None, reaping=False,
            in_q=SimpleNamespace(put=lambda item: sent.append(copy.deepcopy(item)))))
        claims.clear()
        workers.assign_tasks()
        assert generation.wait_idle(30), "the admission lane never settled"
        return [item for item in sent if item.get("type") != "worker_quiescence"]

    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    monkeypatch.setattr(workers, "repo_writer_task_allowed", lambda task: True)  # no repository writer here
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **_k: True)  # the claim needs a confirmed snapshot
    prep._reset_for_tests()
    generation = prep.start_generation()
    try:
        [healthy] = one_slot_pass(7)
        assert healthy["id"] == "healthy" and claims == ["healthy"], "the one slot reached the neighbour"
        assert "healthy" in workers.RUNNING and task_id not in workers.RUNNING
        assert any(item is row for item in queue.PENDING) and not row.get(worker_assignment._LAUNCH_CLAIM)
        assert (row["_attempt"], row["_working_recovery"]) == (2, source)
        assert load_task_result(tmp_path, task_id, strict=True) == stored  # no mark for attempt 2
        workers.RUNNING.pop("healthy")
        if answer == "owed":
            assert not one_slot_pass(8) and not claims, "an answered attempt never launches again"
            assert load_task_result(tmp_path, task_id, strict=True) == stored
            return
        registry.unlink()  # the outbox answers again, and it holds no answer of this task
        [resumed] = one_slot_pass(8)
    finally:
        prep.close_generation(generation)
        assert generation.wait_idle(30)
        prep._reset_for_tests()
    assert (resumed["id"], resumed["_attempt"], claims) == (task_id, 2, [task_id])
    assert wc.recovery_source_for_task(tmp_path, resumed)["messages"] == expected
    assert load_task_result(tmp_path, task_id, strict=True)["admitted_dispatch_attempt"] == 2


@pytest.mark.parametrize("later", ["none", "stop", "answer", "park"])
def test_a_decided_pause_loss_keeps_its_owed_write_over_an_unreadable_record_at_the_next_restart(
        tmp_path, monkeypatch, later):
    """A pass proved a settling pause's source lost (``settled``) while its stored result was busy,
    so its refusal is still owed to that result (``REFUSAL_UNSAID``). The next restart restores the empty queue from
    the snapshot while that stop record cannot answer. Its unreadable record proves nothing newer: the row keeps its
    own refusal and the owed write, nothing is published meanwhile, and once the record answers the duty writes just
    that refusal. A Stop, answer or exact park recorded after the restart still owns the result."""
    from ouroboros import store, task_results
    from ouroboros import working_checkpoint as wc
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import continuation_refusal, hold_fact
    from supervisor import queue, restart_retention, terminal_delivery, workers
    from supervisor.queue_snapshot import archive_recovery_owed
    from supervisor.restart_retention import REFUSAL_UNSAID

    task_id, row, _expected = _settling_pause(tmp_path, monkeypatch)
    _lose_other_tasks_pack(tmp_path)  # its working state is proven lost
    stored = load_task_result(tmp_path, task_id, strict=True)

    def busy(*_args, **_kwargs):
        error = TimeoutError("cancel-intent projection lock unavailable")
        error.reason = "contention"
        raise error

    with monkeypatch.context() as m:
        m.setattr(restart_retention, "_archive_result_commit", busy)
        _archive_recovery(queue)
    refusal = continuation_refusal(row)
    owed = {"attempt": 1, "refusal": refusal}
    assert refusal["reason"] == "restore_refused:pause_source_unreadable" and row[REFUSAL_UNSAID] == owed
    assert queue.publish_queue_snapshot("refusal_unsaid")
    queue.PENDING.clear()
    workers.RUNNING.clear()
    workers.WORKERS.clear()
    queue.init(tmp_path)
    document, misses = task_results.read_document, []

    def record_cannot_answer(root, tid, *args, **kwargs):  # the store, as a busy one answers this one record
        if str(tid) == task_id:
            misses.append(tid)
            raise store.StoreBusy("the task result store cannot answer now", reason="contention")
        return document(root, tid, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(task_results, "read_document", record_cannot_answer)
        assert queue.restore_pending_from_snapshot() == 1
    assert misses, "the restore met the unreadable record"
    [again] = queue.PENDING
    assert again is not row and again[REFUSAL_UNSAID] == owed and continuation_refusal(again) == refusal
    assert hold_fact(again) is None and again["_budget_pause"]["settled"] == row["_budget_pause"]["settled"]
    assert archive_recovery_owed(queue) and load_task_result(tmp_path, task_id, strict=True) == stored
    if later == "stop":
        request_cancel(tmp_path, task_id, source="test", reason="accepted Stop")
    elif later == "answer":
        terminal_delivery.register_delivery(tmp_path, terminal_delivery.delivery_id_for(task_id, "the answer"))
    elif later == "park":
        from ouroboros.artifacts import store_actor_source_bytes

        wait = {"wait_id": "later-wait", "task_id": task_id, "task_attempt": 1}
        ref = store_actor_source_bytes(tmp_path, task_id, category="context_checkpoints", source_id="owner-wait",
                                      data=json.dumps(wait).encode(), extension="json")
        write_task_result(tmp_path, task_id, "running", owner_wait={**wait, "state": "waiting", "source_ref": ref})
    before = load_task_result(tmp_path, task_id, strict=True)
    archive_reads = []

    def no_read(*args, **_kwargs):
        archive_reads.append(args)
        raise AssertionError("the owed write read the archive")

    for name in ("prepare_recovery", "recovery_source_for_task", "load_recovery", "complete_pause_from_working"):
        monkeypatch.setattr(wc, name, no_read)
    _archive_recovery(queue)
    result = load_task_result(tmp_path, task_id, strict=True)
    assert not archive_reads
    assert REFUSAL_UNSAID not in again and not archive_recovery_owed(queue) and queue.PENDING == [again]
    if later == "none":
        assert (result["status"], result["reason_code"]) == ("scheduled", "restore_refused")
        assert result["resource_limit"]["reason"] == refusal["reason"]  # the decided loss, not the unreadable record
    else:
        assert result == before  # a stronger owner recorded after the restart: nothing was written over it
