"""The queue side of a cancel intent: pending drop, snapshot restore, fail, steer.

Split out of ``tests/test_cancel_intents_phase_a.py`` by theme: the readers that consult
the intent projection before acting, the decisions they stamp, the write failures that
leave an intent open, the deference to a live claim owner, and the steering that is
refused while a cancel is active.

The v7next tip adds the upstream dispatch-authority family: assignment and the timeout
reaper block (retain, never clone) when the cancel authority cannot be read, and the
cancel-authority hold never releases a terminal row to dispatch.
"""

from __future__ import annotations
import json
import types
import pytest
from ouroboros import cancel_intents as ci
from ouroboros.terminal_time import terminal_time_fact
from ouroboros.task_results import (
    STATUS_CANCEL_REQUESTED,
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_RUNNING,
    load_task_result,
    write_task_result,
)

from tests._cancel_intents_shared import qenv as _qenv
from tests.worker_pool_support import affirm_ready

# The fixture is requested by name as a test parameter, so it is re-bound through a
# module attribute: a direct import of a name that reappears as a parameter is an F811
# redefinition under the CI ruff gate.
qenv = _qenv


def test_drop_cancelled_pending_consults_the_intent_projection(qenv, monkeypatch):
    from supervisor import workers

    emitted: list = []
    monkeypatch.setattr(workers, "_emit_task_done_terminal",
                        lambda task, tid, status, **kw: emitted.append((tid, status, kw)) or True)
    monkeypatch.setattr(workers, "PENDING", qenv.q.PENDING, raising=False)
    monkeypatch.setattr(workers, "DRIVE_ROOT", qenv.drive, raising=False)

    qenv.q.PENDING[:] = [
        {"id": "keepme", "chat_id": 1},
        {"id": "dropme", "chat_id": 1, "_attempt": 1, "admitted_dispatch": "none"},
    ]
    write_task_result(qenv.drive, "dropme", "scheduled")
    ci.request_cancel(qenv.drive, "dropme", reason="parent stopped the plan")

    workers._drop_cancelled_pending()

    assert [t["id"] for t in qenv.q.PENDING] == ["keepme"]
    stored = load_task_result(qenv.drive, "dropme")
    assert stored["status"] == STATUS_CANCELLED
    assert stored["result"] == "Cancelled before start."
    assert "cost_accounting_status" in stored  # reconstructed, not omitted
    assert terminal_time_fact(stored)["source"] == "supervisor_cancel"  # the supervisor dropped it and saw the end
    assert ci.active_intent(qenv.drive, "dropme") is None
    assert emitted and emitted[0][0] == "dropme" and emitted[0][1] == "cancelled"

def test_assignment_blocks_when_cancel_intent_projection_is_unreadable(
    tmp_path, monkeypatch,
):
    """A corrupt intent projection cannot be treated as an empty projection."""
    from supervisor import queue, state, workers

    delivered: list[dict] = []
    worker = affirm_ready(types.SimpleNamespace(
        wid=1,
        busy_task_id=None,
        reaping=False,
        in_q=types.SimpleNamespace(put=lambda task: delivered.append(dict(task))),
    ))
    task = {
        "id": "blocked-by-intent-corruption",
        "type": "task",
        "chat_id": 1,
        "depth": 0,
        "budget_drive_root": str(tmp_path),
    }
    pending = [task]
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "PENDING", pending)
    monkeypatch.setattr(workers, "RUNNING", {})
    monkeypatch.setattr(workers, "WORKERS", {1: worker})
    monkeypatch.setattr(workers, "load_state", lambda: {})
    monkeypatch.setattr(
        state,
        "budget_remaining",
        lambda *_args, **_kwargs: pytest.fail("budget must not run after authority failure"),
    )
    snapshots: list[str] = []
    monkeypatch.setattr(
        queue,
        "persist_queue_snapshot",
        lambda reason="": snapshots.append(reason) or True,
    )
    queue.BUDGET_ROOT_FENCES.clear()

    write_task_result(tmp_path, task["id"], "scheduled")
    projection = tmp_path / "state" / "cancel_intents.json"
    projection.parent.mkdir(parents=True, exist_ok=True)
    corrupt_bytes = b'{"intents": [broken'
    projection.write_bytes(corrupt_bytes)

    workers.assign_tasks()

    assert pending == [task]
    assert delivered == []
    assert worker.busy_task_id is None
    assert projection.read_bytes() == corrupt_bytes
    assert snapshots == ["cancellation_authority_indeterminate"]

def test_assignment_retains_pending_when_claim_authority_raises(qenv, monkeypatch):
    """Only an explicit claim refusal may yield custody to another owner."""
    from supervisor import state, workers

    task_id = "claim-authority-failure"
    pending = [{"id": task_id, "type": "task", "chat_id": 1, "depth": 0, "admitted_dispatch": "none"}]
    delivered: list[dict] = []
    worker = affirm_ready(types.SimpleNamespace(
        wid=1,
        busy_task_id=None,
        reaping=False,
        in_q=types.SimpleNamespace(put=lambda task: delivered.append(dict(task))),
    ))
    monkeypatch.setattr(workers, "DRIVE_ROOT", qenv.drive)
    monkeypatch.setattr(workers, "PENDING", pending)
    monkeypatch.setattr(workers, "RUNNING", {})
    monkeypatch.setattr(workers, "WORKERS", {1: worker})
    monkeypatch.setattr(workers, "load_state", lambda: {})
    monkeypatch.setattr(
        state,
        "budget_remaining",
        lambda *_args, **_kwargs: pytest.fail("budget must not run after claim failure"),
    )
    monkeypatch.setattr(
        ci,
        "claim_intent",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ci.CancelIntentProjectionCorrupt("projection changed during claim")
        ),
    )
    write_task_result(qenv.drive, task_id, "scheduled")
    ci.request_cancel(qenv.drive, task_id, reason="stop")

    workers.assign_tasks()

    assert [row["id"] for row in pending] == [task_id]
    assert delivered == []
    assert worker.busy_task_id is None
    assert load_task_result(qenv.drive, task_id)["status"] == "scheduled"
    assert ci.active_intent(qenv.drive, task_id)["state"] == ci.INTENT_REQUESTED

def test_timeout_reaper_does_not_clone_over_unreadable_cancel_authority(
    tmp_path, monkeypatch,
):
    """Every physical retry must prove that the old id has no cancel intent.

    Silence alone reaps nothing (#1376); the task's explicit deadline is the timeout."""
    import datetime as dt

    from supervisor import queue, workers

    now = 10_000.0
    task_id = "timeout-over-corrupt-intent-store"
    task = {"id": task_id, "type": "task", "chat_id": 0,
            "deadline_at": dt.datetime.fromtimestamp(now + 100.0, tz=dt.timezone.utc).isoformat()}
    meta = {
        "task": task,
        "started_at": now - 1000.0,
        "last_heartbeat_at": now - 1000.0,
        "last_progress_at": now - 1000.0,
        "attempt": 1,
        "worker_id": -1,
    }
    running = {task_id: meta}
    queue.init_queue_refs([], running, {"value": 0})
    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(queue, "FINALIZATION_GRACE_SEC", 0.0)
    monkeypatch.setattr(queue, "get_task_idle_timeout_sec", lambda: 60.0)
    monkeypatch.setattr(queue, "get_task_abs_ceiling_sec", lambda: 10_000_000.0)
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": True)
    jobs: list[dict] = []
    monkeypatch.setattr(queue, "_reap_queue", types.SimpleNamespace(put=jobs.append))
    monkeypatch.setattr(workers, "WORKERS", {})

    projection = tmp_path / "state" / "cancel_intents.json"
    projection.parent.mkdir(parents=True)
    projection.write_bytes(b'{"intents": [broken')

    queue._enforce_task_timeouts_locked(workers, now, 0, {})
    assert jobs == [] and task_id in running  # silent before its deadline: attention only
    assert meta["silence_attention"]["state"] == "pending_attention"

    queue._enforce_task_timeouts_locked(workers, now + 200.0, 0, {})

    assert len(jobs) == 1
    assert jobs[0]["task_id"] == task_id
    assert jobs[0]["terminal_reason"] == "deadline"
    assert not {"will_retry", "retry_task_id"} & set(jobs[0])  # a hard bound requests no retry
    assert task_id not in running

@pytest.mark.parametrize("intent", ["parked_close", "ordinary_stop"])
def test_a_pending_close_never_suspends_a_running_workers_hard_deadline(tmp_path, monkeypatch, intent):
    """#4123: a pending expired-park Close carries no authority over a running worker; only a Stop takes the rail."""
    import datetime as dt

    from supervisor import queue, workers

    now, task_id = 10_000.0, "running-past-its-deadline"
    task = {"id": task_id, "type": "task", "chat_id": 0,
            "deadline_at": dt.datetime.fromtimestamp(now + 100.0, tz=dt.timezone.utc).isoformat()}
    meta = {"task": task, "started_at": now - 1000.0, "last_heartbeat_at": now, "last_progress_at": now,
            "attempt": 1, "worker_id": -1}
    running = {task_id: meta}
    queue.init_queue_refs([], running, {"value": 0})
    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(queue, "FINALIZATION_GRACE_SEC", 0.0)
    monkeypatch.setattr(queue, "get_task_idle_timeout_sec", lambda: 60.0)
    monkeypatch.setattr(queue, "get_task_abs_ceiling_sec", lambda: 10_000_000.0)
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": True)
    jobs: list[dict] = []
    monkeypatch.setattr(queue, "_reap_queue", types.SimpleNamespace(put=jobs.append))  # a stub: no process stop
    monkeypatch.setattr(workers, "WORKERS", {})
    write_task_result(tmp_path, task_id, "running")
    if intent == "parked_close":
        ci.request_cancel(tmp_path, task_id, source=ci.PARKED_CLOSE_SOURCE, requested_by="parent",
                          parked_close={"requested_by": "parent", "token": "a" * 64})
    else:
        ci.request_cancel(tmp_path, task_id, reason="stop", source="agent_tool")

    queue._enforce_task_timeouts_locked(workers, now + 200.0, 0, {})

    if intent == "parked_close":
        assert [job["terminal_reason"] for job in jobs] == ["deadline"] and task_id not in running
    else:
        assert jobs == [] and task_id in running  # the Stop's custody stays the sole killer


def test_snapshot_restore_refuses_a_task_with_active_intent(qenv, monkeypatch):
    from ouroboros.utils import utc_now_iso

    ci.request_cancel(qenv.drive, "restoreme")
    snapshot = {
        "ts": utc_now_iso(),
        "pending": [{"task": {"id": "restoreme", "chat_id": 1, "type": "chat"}}],
        "running": [],
        "acceptance_fences": [],
        "budget_root_fences": [],
    }
    state_dir = qenv.drive / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "queue_snapshot.json").write_text(json.dumps(snapshot), encoding="utf-8")
    monkeypatch.setattr(qenv.q, "QUEUE_SNAPSHOT_PATH", state_dir / "queue_snapshot.json",
                        raising=False)

    restored = qenv.q.restore_pending_from_snapshot()

    assert restored == 0
    assert qenv.q.PENDING == []

def test_snapshot_restore_blocks_when_cancel_intent_projection_is_unreadable(
    tmp_path, monkeypatch,
):
    """Restart recovery must not resurrect a row over a corrupt intent store."""
    from ouroboros.utils import utc_now_iso
    from supervisor import queue

    pending: list[dict] = []
    running: dict = {}
    counter = {"value": 0}
    queue.init_queue_refs(pending, running, counter)
    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    snapshot_path = tmp_path / "state" / "queue_snapshot.json"
    monkeypatch.setattr(queue, "QUEUE_SNAPSHOT_PATH", snapshot_path)
    queue.ACCEPTANCE_FENCES.clear()
    queue.BUDGET_ROOT_FENCES.clear()
    queue.ADMISSION_RESERVATIONS.clear()

    task_id = "restore-over-corrupt-intent-store"
    write_task_result(tmp_path, task_id, "scheduled")
    projection = tmp_path / "state" / "cancel_intents.json"
    projection.parent.mkdir(parents=True, exist_ok=True)
    corrupt_bytes = b'{"intents": [broken'
    projection.write_bytes(corrupt_bytes)
    task = {
        "id": task_id,
        "type": "task",
        "chat_id": 1,
        "depth": 0,
        "budget_drive_root": str(tmp_path),
    }
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        json.dumps({
            "ts": utc_now_iso(),
            "pending": [{"id": task_id, "queue_seq": 1, "task": task}],
            "running": [],
            "acceptance_fences": [],
            "budget_root_fences": [],
        }),
        encoding="utf-8",
    )

    assert queue.restore_pending_from_snapshot() == 1
    assert [row["id"] for row in pending] == [task_id]
    assert "_terminalization_retry" not in pending[0]
    assert isinstance(pending[0].get("_cancel_intent_authority_hold"), dict)
    assert load_task_result(tmp_path, task_id)["status"] == "scheduled"
    assert projection.read_bytes() == corrupt_bytes
    persisted = json.loads(snapshot_path.read_text(encoding="utf-8"))
    persisted_task = persisted["pending"][0]["task"]
    assert isinstance(persisted_task.get("_cancel_intent_authority_hold"), dict)
    assert not isinstance(persisted_task.get("_terminalization_retry"), dict)

    # Repairing the projection releases this authority hold; it must not turn
    # the ordinary scheduled row into a synthetic terminal failure.
    from supervisor import state, workers

    delivered: list[dict] = []
    worker = affirm_ready(types.SimpleNamespace(
        wid=1,
        busy_task_id=None,
        reaping=False,
        in_q=types.SimpleNamespace(put=lambda row: delivered.append(dict(row))),
    ))
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "PENDING", pending)
    monkeypatch.setattr(workers, "RUNNING", running)
    monkeypatch.setattr(workers, "WORKERS", {1: worker})
    monkeypatch.setattr(workers, "load_state", lambda: {})
    monkeypatch.setattr(workers, "repo_writer_task_allowed", lambda _task: True)
    monkeypatch.setattr(state, "budget_remaining", lambda *_args, **_kwargs: 100.0)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": True)
    queue.BUDGET_ROOT_FENCES.clear()
    projection.unlink()

    workers.assign_tasks()

    assert pending == []
    assert [row["id"] for row in delivered] == [task_id]
    assert "_terminalization_retry" not in delivered[0]
    assert "_cancel_intent_authority_hold" not in delivered[0]
    assert load_task_result(tmp_path, task_id)["status"] == "scheduled"

def test_cancel_authority_hold_never_releases_a_terminal_row_to_dispatch(
    tmp_path, monkeypatch,
):
    """A repaired hold distinguishes ordinary resume from terminal cleanup."""
    from supervisor import queue, state, workers

    task_id = "terminal-under-authority-hold"
    task = {
        "id": task_id,
        "type": "task",
        "chat_id": 1,
        "depth": 0,
        "_cancel_intent_authority_hold": {
            "reason": "Cancel-intent authority is unreadable; dispatch is blocked.",
            "held_at": "2026-08-28T00:00:00+00:00",
        },
    }
    pending = [task]
    running: dict = {}
    delivered: list[dict] = []
    worker = affirm_ready(types.SimpleNamespace(
        wid=1,
        busy_task_id=None,
        reaping=False,
        in_q=types.SimpleNamespace(put=lambda row: delivered.append(dict(row))),
    ))
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "PENDING", pending)
    monkeypatch.setattr(workers, "RUNNING", running)
    monkeypatch.setattr(workers, "WORKERS", {1: worker})
    monkeypatch.setattr(workers, "load_state", lambda: {})
    monkeypatch.setattr(workers, "repo_writer_task_allowed", lambda _task: True)
    monkeypatch.setattr(state, "budget_remaining", lambda *_args, **_kwargs: 100.0)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": True)
    monkeypatch.setattr(
        workers,
        "_emit_task_done_terminal",
        lambda *_args, **_kwargs: pytest.fail("authority hold does not own terminal events"),
    )
    queue.BUDGET_ROOT_FENCES.clear()
    write_task_result(tmp_path, task_id, STATUS_CANCELLED, result="cancelled")

    workers.assign_tasks()

    assert pending == []
    assert delivered == []
    assert worker.busy_task_id is None
    assert load_task_result(tmp_path, task_id)["status"] == STATUS_CANCELLED

def test_preserve_pending_shutdown_keeps_cancel_authority_hold_nonterminal(
    qenv, monkeypatch,
):
    """A restart hold is queue custody, never a synthetic failed outcome."""
    from supervisor import queue, workers

    task_id = "held-through-planned-restart"
    held = {
        "id": task_id,
        "type": "task",
        "chat_id": 0,
        "depth": 0,
        "_cancel_intent_authority_hold": {
            "reason": "Cancel-intent authority is unreadable; dispatch is blocked.",
            "held_at": "2026-08-28T00:00:00+00:00",
        },
    }
    qenv.q.PENDING[:] = [held]
    monkeypatch.setattr(workers, "PENDING", qenv.q.PENDING, raising=False)
    monkeypatch.setattr(workers, "RUNNING", {}, raising=False)
    monkeypatch.setattr(workers, "WORKERS", {}, raising=False)
    monkeypatch.setattr(workers, "DRIVE_ROOT", qenv.drive, raising=False)
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "")
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": True)
    write_task_result(qenv.drive, task_id, "scheduled")

    assert workers.kill_workers(
        preserve_pending=True,
        reconcile_delegate_custody=False,
    ) is True

    assert qenv.q.PENDING == [held]
    assert "_terminalization_retry" not in qenv.q.PENDING[0]
    assert load_task_result(qenv.drive, task_id)["status"] == "scheduled"

def test_steering_is_refused_while_a_cancel_intent_is_active(tmp_path, monkeypatch):
    """A1.8: no NEW steering writes into a task whose cancellation is pending."""
    import supervisor.events as events_mod
    from ouroboros.owner_mailbox import drain_owner_entries
    from supervisor.events import _handle_steer_task

    ci.request_cancel(tmp_path, "steerme", reason="tearing down")
    receipts: list = []
    monkeypatch.setattr(  # no bridge hands an ACK over, so the receipt selects the System row
        events_mod, "_emit_routing_receipt",
        lambda ctx, evt, **kw: receipts.append(kw) or {"routing_notice_carrier": "system"},
    )
    sent: list = []
    ctx = types.SimpleNamespace(
        DRIVE_ROOT=tmp_path,
        RUNNING={"steerme": {"task": {"id": "steerme", "chat_id": 1}}},
        PENDING=[],
        get_chat_agent=lambda: None,
        send_with_budget=lambda *a, **k: sent.append((a, k)),
        persist_queue_snapshot=lambda **_kw: True,
    )
    _handle_steer_task(
        {"target_task_id": "steerme", "message": "new orders", "chat_id": 1}, ctx,
    )
    assert receipts and receipts[0]["status"] == "rejected"
    assert receipts[0]["reason"] == "cancel_pending"
    assert drain_owner_entries(tmp_path, "steerme") == []
    assert sent == [((1, "Task · Not delivered: that task is being stopped"), {
        "role": "system", "system_type": "steer_not_delivered", "task_id": "steerme",
        "progress_meta": {
            "routing_notice_carrier": "system", "reply_to": {},
            "notice": {"code": "routing_refusal", "template": "{title} · Not delivered: that task is being stopped",
                       "values": {"title": "Task"}},
        },
    })]


def test_drop_cancelled_pending_stamps_the_decision_and_honors_the_stored_status(
    qenv, monkeypatch,
):
    """A-F4: the pre-assignment drop follows custody's rules."""
    from supervisor import workers

    emitted: list = []
    monkeypatch.setattr(workers, "_emit_task_done_terminal",
                        lambda task, tid, status, **kw: emitted.append((tid, status)) or True)
    monkeypatch.setattr(workers, "PENDING", qenv.q.PENDING, raising=False)
    monkeypatch.setattr(workers, "DRIVE_ROOT", qenv.drive, raising=False)

    qenv.q.PENDING[:] = [
        {"id": "drop-decided", "chat_id": 1, "admitted_dispatch": "none"},
        {"id": "drop-completed", "chat_id": 1, "admitted_dispatch": "none"},
    ]
    write_task_result(qenv.drive, "drop-decided", "scheduled")
    ci.request_cancel(qenv.drive, "drop-decided", reason="parent stopped the plan",
                      requested_by="parent7")
    # This one finished on its own between the intent and the drop.
    write_task_result(qenv.drive, "drop-completed", "scheduled")
    ci.request_cancel(qenv.drive, "drop-completed")
    write_task_result(qenv.drive, "drop-completed", STATUS_COMPLETED, result="won the race")

    workers._drop_cancelled_pending()

    decided = load_task_result(qenv.drive, "drop-decided")
    assert decided["status"] == STATUS_CANCELLED
    assert decided["parent_decision"] == "cancelled"
    assert decided["parent_decision_reason"] == "parent stopped the plan"
    # Completion wins: the stored status is what the card resolves to.
    assert load_task_result(qenv.drive, "drop-completed")["status"] == STATUS_COMPLETED
    assert ("drop-completed", STATUS_COMPLETED) in emitted
    assert ("drop-decided", STATUS_CANCELLED) in emitted

def test_drop_cancelled_pending_retains_custody_until_task_done_is_published(
    qenv, monkeypatch,
):
    """A durable cancellation without task_done remains non-dispatchable."""
    from supervisor import workers

    emitted: list = []
    publish_results = iter([False, True])
    snapshots: list[str] = []

    def publish(_task, task_id, status, **_kwargs):
        emitted.append((task_id, status))
        return next(publish_results)

    monkeypatch.setattr(workers, "_emit_task_done_terminal", publish)
    monkeypatch.setattr(workers, "PENDING", qenv.q.PENDING, raising=False)
    monkeypatch.setattr(workers, "DRIVE_ROOT", qenv.drive, raising=False)
    monkeypatch.setattr(
        qenv.q,
        "persist_queue_snapshot",
        lambda reason="": snapshots.append(reason) or True,
    )
    qenv.q.PENDING[:] = [{"id": "drop-event-gap", "chat_id": 1, "depth": 0, "admitted_dispatch": "none"}]
    write_task_result(qenv.drive, "drop-event-gap", "scheduled")
    ci.request_cancel(
        qenv.drive,
        "drop-event-gap",
        reason="parent stopped the plan",
        requested_by="parent7",
    )

    workers._drop_cancelled_pending()

    assert [row["id"] for row in qenv.q.PENDING] == ["drop-event-gap"]
    retry = qenv.q.PENDING[0]["_terminalization_retry"]
    assert retry["status"] == STATUS_CANCELLED
    assert retry["trigger"] == "pending_cancel_event"
    assert retry["reconcile_delegate_custody"] is False
    assert snapshots == ["pending_terminal_event_retry"]
    stored = load_task_result(qenv.drive, "drop-event-gap")
    assert stored["status"] == STATUS_CANCELLED
    assert stored["parent_decision"] == "cancelled"
    assert ci.active_intent(qenv.drive, "drop-event-gap") is None

    assert workers._retry_terminalization_pending() == (["drop-event-gap"], [])
    assert qenv.q.PENDING == []
    assert emitted == [
        ("drop-event-gap", STATUS_CANCELLED),
        ("drop-event-gap", STATUS_CANCELLED),
    ]

def _repeat_pending_stop(drive, task_id):
    first = ci.active_intent(drive, task_id)
    second = ci.request_cancel(drive, task_id, source="http_single", stop_action_id="press-2")
    assert first["state"] == ci.INTENT_CLAIMED
    assert (second["request_id"], second["generation"]) == (first["request_id"], first["generation"])
    assert second["followup_stop"]["control_id"] != first["followup_stop"]["control_id"]
    return first, second


def _assert_pending_release_press(drive, task_id, presses, error):
    original, latest = presses
    rows = [json.loads(line) for line in (drive / "logs/supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    [released] = [row for row in rows if row.get("type") == "cancel_intent" and row.get("task_id") == task_id
                  and row.get("event") == "claim_released" and row.get("error") == error]
    assert (released["request_id"], released["control_id"]) == (
        original["request_id"], original["followup_stop"]["control_id"])
    assert ci.active_intent(drive, task_id)["followup_stop"] == latest["followup_stop"]


@pytest.mark.parametrize("settle_failure", ["returns_none", "raises"])
def test_drop_cancelled_pending_releases_a_failed_intent_claim(
    qenv, monkeypatch, settle_failure,
):
    """A failed intent settle cannot strand a claim while event custody retries."""
    from supervisor import workers

    emitted: list[tuple[str, str]] = []
    publish_results = iter([False, True])

    def publish(_task, task_id, status, **_kwargs):
        emitted.append((task_id, status))
        return next(publish_results)

    monkeypatch.setattr(workers, "_emit_task_done_terminal", publish)
    monkeypatch.setattr(workers, "PENDING", qenv.q.PENDING, raising=False)
    monkeypatch.setattr(workers, "DRIVE_ROOT", qenv.drive, raising=False)
    monkeypatch.setattr(
        qenv.q,
        "persist_queue_snapshot",
        lambda reason="": True,
    )

    task_id = "drop-settle-gap"
    presses = []

    def failed_settle(*_args, **_kwargs):
        presses.append(_repeat_pending_stop(qenv.drive, task_id))
        if settle_failure == "raises":
            raise OSError("intent projection temporarily unavailable")
        return None

    released: list[dict] = []
    real_release = ci.release_claim

    def release_claim(root, task_id, **kwargs):
        released.append({"task_id": task_id, **kwargs})
        return real_release(root, task_id, **kwargs)

    monkeypatch.setattr(ci, "settle_intent", failed_settle)
    monkeypatch.setattr(ci, "release_claim", release_claim)

    qenv.q.PENDING[:] = [{"id": task_id, "chat_id": 1, "depth": 0, "admitted_dispatch": "none"}]
    write_task_result(qenv.drive, task_id, "scheduled")
    ci.request_cancel(qenv.drive, task_id, source="http_single", stop_action_id="press-1")

    workers._drop_cancelled_pending()

    assert released and released[0]["task_id"] == task_id
    intent = ci.active_intent(qenv.drive, task_id)
    assert intent is not None
    assert intent["state"] == ci.INTENT_REQUESTED
    assert "claim_owner" not in intent
    assert intent["last_error"] == "pending-drop intent settlement failed"
    [overlap] = presses
    _assert_pending_release_press(qenv.drive, task_id, overlap, intent["last_error"])
    retry = qenv.q.PENDING[0]["_terminalization_retry"]
    assert retry["status"] == STATUS_CANCELLED
    assert retry["trigger"] == "pending_cancel_event"
    assert retry["reconcile_delegate_custody"] is False

    # The durable result/event retry is independent of the re-opened intent;
    # the watchdog can settle that intent on its next custody pass.
    assert workers._retry_terminalization_pending() == ([task_id], [])
    assert qenv.q.PENDING == []
    assert emitted == [(task_id, STATUS_CANCELLED), (task_id, STATUS_CANCELLED)]
    intent = ci.active_intent(qenv.drive, task_id)
    assert intent is not None and intent["state"] == ci.INTENT_REQUESTED

def test_drop_cancelled_pending_does_not_assume_settled_when_settle_helper_missing(
    qenv, monkeypatch,
):
    """A missing settle helper must retain the active claim for a later retry."""
    from supervisor import workers

    task_id = "drop-missing-settle"
    emitted: list[tuple[str, str]] = []
    monkeypatch.setattr(workers, "PENDING", qenv.q.PENDING, raising=False)
    monkeypatch.setattr(workers, "DRIVE_ROOT", qenv.drive, raising=False)
    monkeypatch.setattr(
        workers,
        "_emit_task_done_terminal",
        lambda _task, tid, status, **_kwargs: emitted.append((tid, status)) or True,
    )
    monkeypatch.setattr(qenv.q, "persist_queue_snapshot", lambda reason="": True)

    qenv.q.PENDING[:] = [{"id": task_id, "chat_id": 1, "depth": 0, "admitted_dispatch": "none"}]
    write_task_result(qenv.drive, task_id, "scheduled")
    ci.request_cancel(qenv.drive, task_id, source="http_single", stop_action_id="press-1")

    real_settle = ci.settle_intent
    real_release = ci.release_claim
    monkeypatch.setattr(ci, "settle_intent", None)
    monkeypatch.setattr(ci, "release_claim", lambda *_args, **_kwargs: False)

    workers._drop_cancelled_pending()

    assert [row["id"] for row in qenv.q.PENDING] == [task_id]
    retry = qenv.q.PENDING[0]["_terminalization_retry"]
    assert retry["trigger"] == "pending_cancel_intent"
    assert retry["event_published"] is True
    intent = ci.active_intent(qenv.drive, task_id)
    assert intent is not None and intent["state"] == ci.INTENT_CLAIMED
    assert emitted == [(task_id, STATUS_CANCELLED)]

    # Restore the real helpers: the retained claim and marker can now finish
    # without emitting a second terminal event.
    monkeypatch.setattr(ci, "settle_intent", real_settle)
    monkeypatch.setattr(ci, "release_claim", real_release)
    real_terminalize = workers._settle_terminalization_task
    presses = []

    def terminalize_after_second_press(*args, **kwargs):
        presses.append(_repeat_pending_stop(qenv.drive, task_id))
        return real_terminalize(*args, **kwargs)

    monkeypatch.setattr(workers, "_settle_terminalization_task", terminalize_after_second_press)
    assert workers._retry_terminalization_pending() == ([task_id], [])
    assert qenv.q.PENDING == []
    intent = ci.active_intent(qenv.drive, task_id)
    assert intent is not None and intent["state"] == ci.INTENT_REQUESTED
    assert emitted == [(task_id, STATUS_CANCELLED)]
    [overlap] = presses
    _assert_pending_release_press(qenv.drive, task_id, overlap, "terminalization retry completed")

def test_drop_cancelled_pending_leaves_the_intent_open_when_the_write_fails(
    qenv, monkeypatch,
):
    """A-F4: never publish a cancellation that is not on disk."""
    from supervisor import workers

    emitted: list = []
    monkeypatch.setattr(workers, "_emit_task_done_terminal",
                        lambda task, tid, status, **kw: emitted.append((tid, status)) or True)
    monkeypatch.setattr(workers, "PENDING", qenv.q.PENDING, raising=False)
    monkeypatch.setattr(workers, "DRIVE_ROOT", qenv.drive, raising=False)
    monkeypatch.setattr(
        "ouroboros.task_results.write_task_result",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")),
    )
    qenv.q.PENDING[:] = [{"id": "drop-nowrite", "chat_id": 1, "admitted_dispatch": "none"}]
    write_task_result(qenv.drive, "drop-nowrite", "scheduled")
    ci.request_cancel(qenv.drive, "drop-nowrite")

    workers._drop_cancelled_pending()

    assert qenv.q.PENDING == [], "it must not be assigned to a worker"
    assert emitted == [], "no task_done for a cancellation that never persisted"
    assert ci.active_intent(qenv.drive, "drop-nowrite") is not None

def test_steering_refusal_covers_the_legacy_latch_too(tmp_path, monkeypatch):
    """A-F19: a pre-migration wedged task must not accept new owner messages."""
    import supervisor.events as events_mod
    from ouroboros.owner_mailbox import drain_owner_entries
    from supervisor.events import _handle_steer_task

    write_task_result(tmp_path, "legacy-steer", STATUS_CANCEL_REQUESTED, result="wedged")
    receipts: list = []
    monkeypatch.setattr(events_mod, "_emit_routing_receipt",
                        lambda ctx, evt, **kw: receipts.append(kw) or {})
    sent: list = []
    ctx = types.SimpleNamespace(
        DRIVE_ROOT=tmp_path,
        RUNNING={"legacy-steer": {"task": {"id": "legacy-steer", "chat_id": 1}}},
        PENDING=[],
        get_chat_agent=lambda: None,
        send_with_budget=lambda *a, **k: sent.append(a),
        persist_queue_snapshot=lambda **_kw: True,
    )
    _handle_steer_task(
        {"target_task_id": "legacy-steer", "message": "new orders", "chat_id": 1}, ctx,
    )
    assert receipts and receipts[0]["reason"] == "cancel_pending"
    assert drain_owner_entries(tmp_path, "legacy-steer") == []


def test_drop_cancelled_pending_yields_to_a_live_claim_owner(qenv, monkeypatch):
    """AR2-2: the pre-assignment drop CLAIMS before it settles. A live custody's
    claim wins — assignment retains the authoritative pending row and aborts,
    then the claim owner captures/removes that same row."""
    from supervisor import workers

    emitted: list = []
    monkeypatch.setattr(workers, "_emit_task_done_terminal",
                        lambda task, tid, status, **kw: emitted.append((tid, status)) or True)
    monkeypatch.setattr(workers, "PENDING", qenv.q.PENDING, raising=False)
    monkeypatch.setattr(workers, "DRIVE_ROOT", qenv.drive, raising=False)
    qenv.q.PENDING[:] = [{"id": "drop-owned", "chat_id": 1, "admitted_dispatch": "none"}]
    write_task_result(qenv.drive, "drop-owned", "scheduled")
    ci.request_cancel(qenv.drive, "drop-owned")
    ci.claim_intent(qenv.drive, "drop-owned", owner="cancel_task_custody")  # live owner

    assert workers._drop_cancelled_pending() is False

    assert [row["id"] for row in qenv.q.PENDING] == ["drop-owned"]
    assert emitted == [], "the claim owner emits, not the drop"
    assert load_task_result(qenv.drive, "drop-owned")["status"] == "scheduled"
    intent = ci.active_intent(qenv.drive, "drop-owned")
    assert intent["state"] == ci.INTENT_CLAIMED
    assert intent["claim_owner"] == "cancel_task_custody"

    assert ci.release_claim(qenv.drive, "drop-owned", error="test owner resumes")
    assert qenv.tl.cancel_task_custody("drop-owned") == qenv.tl.CANCEL_CANCELLED
    assert qenv.q.PENDING == []

def test_drop_cancelled_pending_defers_when_intent_vanishes_before_settle(
    qenv, monkeypatch,
):
    """A changed claim aborts the whole assignment pass, not just the drop."""
    from supervisor import queue, state, workers

    task_id = "drop-intent-race"
    pending = [{"id": task_id, "type": "task", "chat_id": 1, "depth": 0, "admitted_dispatch": "none"}]
    delivered: list[dict] = []
    worker = affirm_ready(types.SimpleNamespace(
        wid=1,
        busy_task_id=None,
        reaping=False,
        in_q=types.SimpleNamespace(put=lambda task: delivered.append(dict(task))),
    ))
    monkeypatch.setattr(workers, "PENDING", pending, raising=False)
    monkeypatch.setattr(workers, "RUNNING", {}, raising=False)
    monkeypatch.setattr(workers, "WORKERS", {1: worker}, raising=False)
    monkeypatch.setattr(workers, "DRIVE_ROOT", qenv.drive, raising=False)
    monkeypatch.setattr(workers, "load_state", lambda: {})
    monkeypatch.setattr(
        state,
        "budget_remaining",
        lambda *_args, **_kwargs: pytest.fail(
            "budget must not run after cancellation custody changes"
        ),
    )
    snapshots: list[str] = []
    monkeypatch.setattr(
        queue,
        "persist_queue_snapshot",
        lambda reason="": snapshots.append(reason) or True,
    )
    queue.BUDGET_ROOT_FENCES.clear()
    write_task_result(qenv.drive, task_id, "scheduled")
    first = ci.request_cancel(qenv.drive, task_id, reason="old request")
    real_settle = ci.settle_intent

    def vanished_claim(root, tid, *, owner):
        assert owner == "pending_drop"
        real_settle(
            root, tid, outcome="cancelled",
            expected_generation=first["generation"], request_id=first["request_id"],
        )
        ci.request_cancel(root, tid, reason="new request", source="race")
        return None

    monkeypatch.setattr(ci, "claim_intent", vanished_claim)
    workers.assign_tasks()

    assert [row["id"] for row in pending] == [task_id]
    assert delivered == []
    assert worker.busy_task_id is None
    assert load_task_result(qenv.drive, task_id)["status"] == "scheduled"
    replacement = ci.active_intent(qenv.drive, task_id)
    assert replacement is not None
    assert replacement["state"] == ci.INTENT_REQUESTED
    assert replacement["reason"] == "new request"
    assert snapshots == ["cancellation_authority_indeterminate"]

def test_snapshot_restore_consults_the_intent_projection_under_the_queue_lock(
    qenv, monkeypatch,
):
    """AR2-10 (§8-A1): the projection read at restore holds the queue lock, so
    the "no active intent" view and the enqueue are one serialized step."""
    from ouroboros.utils import utc_now_iso

    consults: list = []

    def _spy(root, tid, *, strict=False):
        consults.append(qenv.q._queue_lock._is_owned())
        return True  # refusal path: no enqueue side effects in this harness

    monkeypatch.setattr("ouroboros.cancel_intents.has_active_intent", _spy)
    snapshot = {
        "ts": utc_now_iso(),
        "pending": [{"task": {"id": "locked-restore", "chat_id": 1, "type": "chat"}}],
        "running": [],
        "acceptance_fences": [],
        "budget_root_fences": [],
    }
    state_dir = qenv.drive / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "queue_snapshot.json").write_text(json.dumps(snapshot), encoding="utf-8")
    monkeypatch.setattr(qenv.q, "QUEUE_SNAPSHOT_PATH", state_dir / "queue_snapshot.json",
                        raising=False)

    assert qenv.q.restore_pending_from_snapshot() == 0
    assert qenv.q.PENDING == []
    assert consults == [True], "the intent consult must hold the queue lock"

def test_steer_refusal_removes_the_just_staged_attachments(tmp_path, monkeypatch):
    """GR2-9: a steering message refused by the transactional cancel re-check
    must not leave its just-staged input files in the dying task's store."""
    import supervisor.events as events_mod
    import supervisor.queue as queue_mod
    from supervisor.events import _handle_steer_task

    monkeypatch.setattr(queue_mod, "DRIVE_ROOT", tmp_path)
    write_task_result(tmp_path, "steer-stage", STATUS_RUNNING, result="working")
    source = tmp_path / "owner-input.txt"
    source.write_text("owner attachment", encoding="utf-8")

    # The up-front check passes (no cancel yet); the cancel ingress lands in the
    # window before the transactional re-check — exactly the staged-then-refused
    # shape the fix removes.
    checks = {"n": 0}
    real_pending = ci.cancel_pending

    def _racing_cancel_pending(root, tid):
        checks["n"] += 1
        if checks["n"] == 2 and tid == "steer-stage":
            ci.request_cancel(tmp_path, "steer-stage", reason="race")
        return real_pending(root, tid)

    monkeypatch.setattr("ouroboros.cancel_intents.cancel_pending", _racing_cancel_pending)
    receipts: list = []
    monkeypatch.setattr(events_mod, "_emit_routing_receipt",
                        lambda ctx, evt, **kw: receipts.append(kw) or {})
    ctx = types.SimpleNamespace(
        DRIVE_ROOT=tmp_path,
        RUNNING={"steer-stage": {"task": {"id": "steer-stage", "chat_id": 1}}},
        PENDING=[],
        get_chat_agent=lambda: None,
        send_with_budget=lambda *a, **k: None,
        persist_queue_snapshot=lambda **_kw: True,
    )
    _handle_steer_task(
        {"target_task_id": "steer-stage", "message": "new orders", "chat_id": 1,
         "attachment_uploads": [{"path": str(source), "label": "input"}]},
        ctx,
    )

    assert receipts and receipts[-1]["reason"] == "cancel_pending"
    from ouroboros.artifacts import task_artifact_dir_path

    attach_dir = task_artifact_dir_path(tmp_path, "steer-stage") / "attachments"
    staged = list(attach_dir.glob("*")) if attach_dir.exists() else []
    assert staged == [], f"staged inputs must be removed on refusal: {staged}"
    from ouroboros.owner_mailbox import drain_owner_entries

    assert drain_owner_entries(tmp_path, "steer-stage") == []



def _restart_snapshot(qenv, monkeypatch, *, running: list, pending: list = (), ts: str = ""):
    """Write a queue snapshot the way a shutdown left it and point restore at it."""
    from ouroboros.utils import utc_now_iso

    state_dir = qenv.drive / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "queue_snapshot.json"
    path.write_text(json.dumps({
        "ts": ts or utc_now_iso(),
        "pending": [{"task": task} for task in pending],
        "running": running,
        "acceptance_fences": [],
        "budget_root_fences": [],
    }), encoding="utf-8")
    monkeypatch.setattr(qenv.q, "QUEUE_SNAPSHOT_PATH", path, raising=False)
    return path


SERVER_STOPPED_CANCEL = "Task cancelled: the server stopped while this task was still running."


def _stop_as_saved_before_followup_controls(drive, task_id, intent):
    path = drive / "state" / "cancel_intents.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["intents"][task_id].pop("followup_stop") == intent["followup_stop"]
    path.write_text(json.dumps(stored), encoding="utf-8")


@pytest.fixture
def restart_cancel_queue(qenv, monkeypatch):
    """Start a new queue generation over this test's unchanged durable files."""
    from supervisor import queue_publication, queue_snapshot

    q = qenv.q
    for name, value in {"QUEUE_SNAPSHOT_PATH": qenv.drive / "state" / "queue_snapshot.json",
                        "INITIALIZED": False, "OWNER_PID": None, "QUEUE_PUBLICATION": None,
                        "PRIOR_DIRECT_ROOTS": {}, "BUDGET_ROOT_FENCES": {},
                        "FINALIZATION_GRACE_SEC": q.FINALIZATION_GRACE_SEC,
                        "ACCEPTANCE_FENCES": {}, "QUEUE_SEQ_COUNTER_REF": {"value": 0}}.items():
        monkeypatch.setattr(q, name, value)
    monkeypatch.setattr(q, "persist_queue_snapshot", queue_publication.persist_queue_snapshot)
    monkeypatch.setattr(queue_publication, "_STATE", dict(queue_publication._STATE))
    monkeypatch.setattr(queue_publication, "_WRITER", queue_publication._TickWriter())
    monkeypatch.setattr(queue_publication, "_PUBLISHER", None)
    monkeypatch.setattr(queue_snapshot, "_RESTORED", set())
    monkeypatch.setattr(queue_snapshot, "_RESTORING", {})
    monkeypatch.setattr(queue_snapshot, "_RESTORE_FAILED", {})

    def boot():
        q.PENDING.clear()
        q.RUNNING.clear()
        qenv.tl.CANCELLED_ROOT_FENCES.clear()
        queue_snapshot._RESTORED.clear()
        queue_snapshot._RESTORING.clear()
        queue_snapshot._RESTORE_FAILED.clear()
        q.init(qenv.drive, restore_owed=True)

    return boot


@pytest.fixture
def cancel_http(qenv):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.tasks import api_task_cancel

    app = Starlette(routes=[Route("/api/tasks/{task_id}/cancel", api_task_cancel, methods=["POST"])])
    app.state.drive_root = qenv.drive
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize("phase", ["before-restore", "during-restore", "restore-write-failed", "return-unconfirmed"])
def test_http_cascade_before_saved_queue_restore(qenv, monkeypatch, restart_cancel_queue, cancel_http, phase):
    from time import time

    q, drive, tid = qenv.q, qenv.drive, "saved-rowless-cascade"
    intent = ci.request_cancel(drive, tid, scope=ci.SCOPE_CASCADE, source="http_cascade", stop_action_id="one-press")
    _stop_as_saved_before_followup_controls(drive, tid, intent)
    path = _restart_snapshot(qenv, monkeypatch, running=[], pending=[{"id": tid, "type": "task", "chat_id": 0}])
    saved = path.read_bytes()
    restart_cancel_queue()

    def retry_stop(expected_bytes):
        response = cancel_http.post(f"/api/tasks/{tid}/cancel", json={"cascade": True, "stop_action_id": "one-press"})
        active = ci.active_intent(drive, tid, strict=True)
        assert active and active["request_id"] == intent["request_id"], "saved Stop retired before restore"
        assert response.status_code == 202, response.text
        assert response.json()["cancel_state"] == "pending"
        assert response.json()["request_id"] == intent["request_id"]
        assert path.read_bytes() == expected_bytes and not q.PENDING and not q.RUNNING

    if phase == "during-restore":
        observations = []

        def at_read(code, _detail):
            assert code == "read"
            retry_stop(saved)
            observations.append(code)
            return True

        assert q.restore_pending_from_snapshot(waiting=at_read) == 0
        assert observations == ["read"]
    elif phase == "restore-write-failed":
        write = q.atomic_write_text

        def refuse_snapshot(dest, data, **kwargs):
            return False if dest == path else write(dest, data, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(q, "atomic_write_text", refuse_snapshot)
            assert q.restore_pending_from_snapshot() == 0
            retry_stop(saved)
        restart_cancel_queue()  # the previous snapshot still carries the row
        assert q.restore_pending_from_snapshot() == 0
    elif phase == "return-unconfirmed":
        from supervisor import queue_publication, queue_snapshot

        assert q.restore_pending_from_snapshot() == 0 and q.QUEUE_PUBLICATION is not None
        # The saved queue is empty, but the writer still owes its restart return acknowledgement.
        transaction = {"transaction_id": "late-ack", "return_ids": [tid]}
        q.PRIOR_DIRECT_ROOTS[queue_snapshot.RESTORE_PUBLICATION] = (transaction, None)
        retry_stop(path.read_bytes())
        confirmed = []
        monkeypatch.setattr(queue_publication, "spend_queue_return",
                            lambda _root, txn, waiting: confirmed.append(txn) or True)
        assert q.publish_queue_snapshot(reason="complete_late_return") is True
        assert confirmed == [transaction] and not queue_snapshot.saved_return_unconfirmed(drive)
    else:
        retry_stop(saved)
        assert q.restore_pending_from_snapshot() == 0

    assert not q.PENDING and not q.RUNNING
    assert json.loads(path.read_bytes())["pending"] == []
    assert qenv.tl.sweep_cancel_intents(now=time() + 60) == {tid: q.CANCEL_CANCELLED}
    assert ci.active_intent(drive, tid, strict=True) is None
    restart_cancel_queue()
    assert q.restore_pending_from_snapshot() == 0
    assert not q.PENDING and not q.RUNNING and load_task_result(drive, tid, strict=True) is None
    assert qenv.tl.sweep_cancel_intents(now=time() + 60) == {}


def test_restore_crosses_missing_cascade_stop(qenv, monkeypatch, restart_cancel_queue, cancel_http):
    from time import time

    from supervisor import ended_work_helpers, queue_publication

    q, drive, tid = qenv.q, qenv.drive, "cascade-crosses-restore"
    intent = ci.request_cancel(drive, tid, scope=ci.SCOPE_CASCADE, source="http_cascade", stop_action_id="crossed")
    _stop_as_saved_before_followup_controls(drive, tid, intent)
    path = _restart_snapshot(qenv, monkeypatch, running=[], pending=[{"id": tid, "type": "task", "chat_id": 0}])
    restart_cancel_queue()
    blocks = queue_publication.saved_queue_blocks_absence
    custody_owns = ended_work_helpers.restore_custody_owns
    restored, faults = [], []

    def fail_once(root, task_id, **kwargs):
        if task_id == tid and not faults:
            faults.append(task_id)
            raise OSError("synthetic restore cancel-authority read failure")
        return custody_owns(root, task_id, **kwargs)

    def restore_before_observing_saved_queue():
        # On the old code this point was *after* the final PENDING scan.
        assert not q._queue_lock._is_owned() and not q.PENDING and not q.RUNNING
        restored.append(q.restore_pending_from_snapshot())
        return blocks()

    with monkeypatch.context() as gap:
        gap.setattr(ended_work_helpers, "restore_custody_owns", fail_once)
        gap.setattr(queue_publication, "saved_queue_blocks_absence", restore_before_observing_saved_queue)
        response = cancel_http.post(f"/api/tasks/{tid}/cancel", json={"cascade": True, "stop_action_id": "crossed"})
    assert restored == [1] and faults == [tid]
    assert q.QUEUE_PUBLICATION is not None and blocks() is False
    [pending] = q.PENDING
    assert pending["id"] == tid and pending["_cancel_intent_authority_hold"] and not q.RUNNING
    [saved] = json.loads(path.read_bytes())["pending"]
    assert saved["task"]["id"] == tid and saved["task"]["_cancel_intent_authority_hold"]
    active = ci.active_intent(drive, tid, strict=True)
    assert active and active["request_id"] == intent["request_id"], "restored row lost Stop"
    assert active["state"] == ci.INTENT_REQUESTED
    assert response.status_code == 202, response.text
    assert response.json()["request_id"] == intent["request_id"]
    assert load_task_result(drive, tid, strict=True) is None

    assert qenv.tl.sweep_cancel_intents(now=time() + 60) == {tid: q.CANCEL_CANCELLED}
    assert ci.active_intent(drive, tid, strict=True) is None
    restart_cancel_queue()
    assert q.restore_pending_from_snapshot() == 0 and not q.PENDING and not q.RUNNING
    assert load_task_result(drive, tid, strict=True)["status"] == STATUS_CANCELLED


def test_single_stop_before_saved_queue_restore(qenv, monkeypatch, restart_cancel_queue, cancel_http):
    from time import time

    q, drive, tid = qenv.q, qenv.drive, "saved-rowless-single"
    path = _restart_snapshot(qenv, monkeypatch, running=[], pending=[{"id": tid, "type": "task", "chat_id": 0}])
    original = path.read_bytes()
    restart_cancel_queue()
    payload = {"cascade": False, "stop_action_id": "single-press"}

    first = cancel_http.post(f"/api/tasks/{tid}/cancel", json=payload)
    intent = ci.active_intent(drive, tid, strict=True)
    assert intent is not None, "single Stop retired before restore"
    assert first.status_code == 202 and first.json()["cancel_state"] == "pending", first.text
    assert first.json()["request_id"] == intent["request_id"] and intent["state"] == ci.INTENT_REQUESTED
    assert path.read_bytes() == original and not q.PENDING and not q.RUNNING

    write = q.atomic_write_text

    def refuse_snapshot(dest, data, **kwargs):
        return False if dest == path else write(dest, data, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(q, "atomic_write_text", refuse_snapshot)
        assert q.restore_pending_from_snapshot() == 0
        repeated = cancel_http.post(f"/api/tasks/{tid}/cancel", json=payload)
    assert repeated.status_code == 202 and repeated.json()["request_id"] == intent["request_id"], repeated.text
    assert ci.active_intent(drive, tid, strict=True)["state"] == ci.INTENT_REQUESTED
    assert path.read_bytes() == original and not q.PENDING and not q.RUNNING

    restart_cancel_queue()
    assert q.restore_pending_from_snapshot() == 0 and not q.PENDING and not q.RUNNING
    assert json.loads(path.read_bytes())["pending"] == []
    settle = ci.settle_intent

    def refuse_settlement(root, task_id, **kwargs):
        if task_id == tid and kwargs["outcome"] == ci.SETTLED_NOT_FOUND:
            raise OSError("synthetic Stop settlement write refusal")
        return settle(root, task_id, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(ci, "settle_intent", refuse_settlement)
        assert qenv.tl.sweep_cancel_intents(now=time() + 60) == {tid: q.CANCEL_FAILED}
    active = ci.active_intent(drive, tid, strict=True)
    assert active["request_id"] == intent["request_id"] and active["state"] == ci.INTENT_REQUESTED
    assert qenv.tl.sweep_cancel_intents(now=time() + 60) == {tid: q.CANCEL_NOT_FOUND}
    assert ci.active_intent(drive, tid, strict=True) is None
    restart_cancel_queue()
    assert q.restore_pending_from_snapshot() == 0 and not q.PENDING and not q.RUNNING
    assert load_task_result(drive, tid, strict=True) is None


@pytest.fixture
def restore_at_rowless_stop_miss(qenv, monkeypatch, restart_cancel_queue):
    from supervisor import ended_work_helpers, queue_publication

    monkeypatch.setattr(qenv.workers, "get_event_q", lambda **_: types.SimpleNamespace(put=lambda _event: None))

    def arrange(tid, gap):
        q = qenv.q
        path = _restart_snapshot(qenv, monkeypatch, running=[], pending=[{"id": tid, "type": "task", "chat_id": 0}])
        restart_cancel_queue()
        owns = ended_work_helpers.restore_custody_owns
        blocks = queue_publication.saved_queue_blocks_absence
        refused, restored = [], []

        def refuse_once(root, task_id, **kwargs):
            if task_id == tid and not refused:
                refused.append(task_id)
                raise OSError("synthetic restore cancel-authority read failure")
            return owns(root, task_id, **kwargs)

        def restore_before_deciding():
            assert not q._queue_lock._is_owned() and not q.PENDING and not q.RUNNING
            restored.append(q.restore_pending_from_snapshot())
            return blocks()

        gap.setattr(ended_work_helpers, "restore_custody_owns", refuse_once)
        gap.setattr(queue_publication, "saved_queue_blocks_absence", restore_before_deciding)
        return path, restored, refused

    return arrange


def test_restore_competing_cascade_claim(qenv, monkeypatch, restart_cancel_queue, cancel_http,
                                         restore_at_rowless_stop_miss):
    from time import time

    from ouroboros import task_results
    from supervisor import terminal_delivery

    q, tl, drive, tid = qenv.q, qenv.tl, qenv.drive, "cascade-crosses-competing-claim"
    scan, write = tl.task_subtree_live_reason, task_results.write_task_result
    deliver = terminal_delivery.deliver_cascade_summary
    observations, summaries = [], []

    def scan_during_competing_claim(task_id, **kwargs):
        [before] = q.PENDING
        requested = ci.active_intent(drive, task_id, strict=True)
        scans = []

        def scan_then_refuse(root, target, status, **fields):
            if target == task_id and status == STATUS_CANCELLED:
                scans.append((list(q.PENDING), ci.active_intent(drive, target, strict=True), scan(task_id, **kwargs)))
                raise OSError("synthetic pending cancel write refusal")
            return write(root, target, status, **fields)

        # Run the real competing custody path to its write, observe the real live
        # maps there, then let its error unwind before this scan returns to the cascade.
        with monkeypatch.context() as fault:
            fault.setattr(task_results, "write_task_result", scan_then_refuse)
            outcome = q.cancel_task_custody(task_id, deliver=False, cascade_claim=requested)
        [after] = q.PENDING
        [observed] = scans
        observations.append((requested, before, outcome, after, observed))
        return observed[2]

    def record_summary(*args, **kwargs):
        summaries.append(kwargs["intent"]["generation"])
        return deliver(*args, **kwargs)

    with monkeypatch.context() as gap:
        path, restored, refused = restore_at_rowless_stop_miss(tid, gap)
        single = ci.request_cancel(drive, tid, source="http_single", stop_action_id="single")
        gap.setattr(tl, "task_subtree_live_reason", scan_during_competing_claim)
        gap.setattr(terminal_delivery, "deliver_cascade_summary", record_summary)
        response = cancel_http.post(f"/api/tasks/{tid}/cancel", json={"cascade": True, "stop_action_id": "widen"})

    [observation] = observations
    requested, before, outcome, after, (during, held, waiting) = observation
    assert restored == [1] and refused == [tid]
    assert before == after == q.PENDING[0] and after["_cancel_intent_authority_hold"] and not q.RUNNING
    assert during == [] and waiting == "" and outcome == q.CANCEL_FAILED
    assert requested["state"] == ci.INTENT_REQUESTED and requested["scope"] == ci.SCOPE_CASCADE
    assert held["state"] == ci.INTENT_CLAIMED and held["generation"] == requested["generation"] + 1
    assert requested["request_id"] == held["request_id"] == single["request_id"]
    active = ci.active_intent(drive, tid, strict=True)
    assert active and active["request_id"] == single["request_id"], "competing claimant lost Stop"
    assert active["state"] == ci.INTENT_REQUESTED and active["generation"] == held["generation"]
    assert active["last_error"] == "pending cancel persistence failed" and not summaries
    assert response.status_code == 202 and response.json()["cancel_state"] == "pending", response.text
    assert response.json()["request_id"] == single["request_id"]
    assert load_task_result(drive, tid, strict=True) is None

    assert tl.sweep_cancel_intents(now=time() + 60) == {tid: q.CANCEL_CANCELLED}
    assert ci.active_intent(drive, tid, strict=True) is None
    assert json.loads(path.read_bytes())["pending"] == []
    restart_cancel_queue()
    assert q.restore_pending_from_snapshot() == 0 and not q.PENDING and not q.RUNNING
    assert load_task_result(drive, tid, strict=True)["status"] == STATUS_CANCELLED
    assert tl.sweep_cancel_intents(now=time() + 60) == {}


def test_restore_crosses_missing_single_stop(qenv, monkeypatch, restart_cancel_queue, cancel_http,
                                             restore_at_rowless_stop_miss):
    from time import time

    q, drive, tid = qenv.q, qenv.drive, "single-crosses-restore"
    with monkeypatch.context() as gap:
        path, restored, refused = restore_at_rowless_stop_miss(tid, gap)
        response = cancel_http.post(f"/api/tasks/{tid}/cancel", json={"cascade": False, "stop_action_id": "single"})

    assert restored == [1] and refused == [tid]
    [pending] = q.PENDING
    assert pending["id"] == tid and pending["_cancel_intent_authority_hold"] and not q.RUNNING
    [saved] = json.loads(path.read_bytes())["pending"]
    assert saved["task"]["id"] == tid
    assert saved["task"]["_cancel_intent_authority_hold"] == pending["_cancel_intent_authority_hold"]
    active = ci.active_intent(drive, tid, strict=True)
    assert active and active["state"] == ci.INTENT_REQUESTED, "restored row lost single Stop"
    assert active["scope"] == ci.SCOPE_SINGLE
    assert response.status_code == 202 and response.json()["cancel_state"] == "pending", response.text
    assert response.json()["request_id"] == active["request_id"]
    assert load_task_result(drive, tid, strict=True) is None

    assert qenv.tl.sweep_cancel_intents(now=time() + 60) == {tid: q.CANCEL_CANCELLED}
    assert ci.active_intent(drive, tid, strict=True) is None
    restart_cancel_queue()
    assert q.restore_pending_from_snapshot() == 0 and not q.PENDING and not q.RUNNING
    assert load_task_result(drive, tid, strict=True)["status"] == STATUS_CANCELLED


@pytest.mark.parametrize("failure", ["false", "raises"])
def test_cascade_waits_for_chatless_handoff(qenv, monkeypatch, restart_cancel_queue, cancel_http, failure):
    from time import time

    from ouroboros import utils
    from supervisor.terminal_delivery import pending_deliveries

    q, drive, tid = qenv.q, qenv.drive, "rowless-chatless-cascade"
    intent = ci.request_cancel(drive, tid, scope=ci.SCOPE_CASCADE, source="http_cascade", stop_action_id="one-press")
    _stop_as_saved_before_followup_controls(drive, tid, intent)
    log = drive / "logs" / "supervisor.jsonl"
    append = utils.append_jsonl
    attempts = []

    def fail_handoff(path, row, **kwargs):
        if path == log and row.get("type") == "terminal_delivery_handoff" and row.get("task_id") == tid:
            attempts.append(row)
            if failure == "raises":
                raise OSError("synthetic handoff write refusal")
            return False
        return append(path, row, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(utils, "append_jsonl", fail_handoff)
        response = cancel_http.post(f"/api/tasks/{tid}/cancel", json={"cascade": True, "stop_action_id": "one-press"})
    active = ci.active_intent(drive, tid, strict=True)
    assert active and active["request_id"] == intent["request_id"], "Stop retired without handoff"
    assert response.status_code == 202, response.text
    assert response.json()["cancel_state"] == "pending"
    assert response.json()["request_id"] == intent["request_id"]
    assert len(attempts) == 1 and pending_deliveries(drive) == []

    restart_cancel_queue()
    assert q.restore_pending_from_snapshot() == 0
    assert ci.active_intent(drive, tid, strict=True)["request_id"] == intent["request_id"]
    assert qenv.tl.sweep_cancel_intents(now=time() + 60) == {tid: q.CANCEL_CANCELLED}
    assert ci.active_intent(drive, tid, strict=True) is None
    restart_cancel_queue()
    assert q.restore_pending_from_snapshot() == 0
    assert qenv.tl.sweep_cancel_intents(now=time() + 60) == {}
    relevant = [row for row in map(json.loads, log.read_text(encoding="utf-8").splitlines()) if row.get("task_id") == tid]
    handoff, = [i for i, row in enumerate(relevant) if row.get("type") == "terminal_delivery_handoff"]
    settled, = [i for i, row in enumerate(relevant) if row.get("type") == "cancel_intent" and row.get("event") == "settled"]
    assert handoff < settled and relevant[handoff]["reason"] == "no_lineage_chat"
    assert relevant[settled]["outcome"] == ci.SETTLED_NOT_FOUND
    assert not q.PENDING and not q.RUNNING and pending_deliveries(drive) == []


@pytest.mark.parametrize("legacy", [True, False], ids=["legacy", "explicit"])
def test_watchdog_settles_never_started_cascade_only_after_owing_summary(qenv, monkeypatch, restart_cancel_queue, legacy):
    from time import time

    from supervisor import terminal_delivery

    drive, task_id = qenv.drive, "unstarted-cascade"
    intent = ci.request_cancel(drive, task_id, scope=ci.SCOPE_CASCADE, source="http_cascade",
                               stop_action_id="one-press")
    if legacy:
        _stop_as_saved_before_followup_controls(drive, task_id, intent)
    _restart_snapshot(qenv, monkeypatch, running=[], pending=[{"id": task_id, "type": "task", "chat_id": 1}])
    restart_cancel_queue()
    assert qenv.q.restore_pending_from_snapshot() == 0
    assert qenv.q.PENDING == []

    deliveries = []
    deliver = terminal_delivery.deliver_cascade_summary

    def owe(root, tid, row, outcomes, *, intent, require_chatless_handoff=False):
        assert ci.active_intent(root, tid, strict=True)["request_id"] == intent["request_id"]
        assert outcomes[tid] == qenv.q.CANCEL_NOT_FOUND
        deliveries.append(intent["request_id"])
        return len(deliveries) > 1 and deliver(root, tid, row, outcomes, intent=intent,
                                              **({"require_chatless_handoff": True} if require_chatless_handoff else {}))

    monkeypatch.setattr(terminal_delivery, "deliver_cascade_summary", owe)
    assert qenv.tl.sweep_cancel_intents(now=time() + 60) == {task_id: qenv.q.CANCEL_FAILED}
    assert ci.active_intent(drive, task_id, strict=True)["state"] == ci.INTENT_REQUESTED
    assert qenv.tl.sweep_cancel_intents(now=time() + 60) == {task_id: qenv.q.CANCEL_CANCELLED}
    assert ci.active_intent(drive, task_id, strict=True) is None
    assert load_task_result(drive, task_id, strict=True) is None
    assert qenv.tl.sweep_cancel_intents(now=time() + 60) == {}
    assert deliveries == [intent["request_id"]] * 2
    rows = [json.loads(s) for s in (drive / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    relevant = [r for r in rows if r.get("task_id") == task_id]
    handoff, = [i for i, r in enumerate(relevant) if r.get("type") == "terminal_delivery_handoff"]
    settle, = [i for i, r in enumerate(relevant) if r.get("type") == "cancel_intent" and r.get("event") == "settled"]
    assert handoff < settle and relevant[settle]["outcome"] == ci.SETTLED_NOT_FOUND


def test_cascade_root_published_after_miss_is_not_retired_as_absent(qenv, monkeypatch):
    from supervisor import terminal_delivery

    drive, task_id = qenv.drive, "late-cascade-root"
    intent = ci.request_cancel(drive, task_id, scope=ci.SCOPE_CASCADE, source="http_cascade",
                               stop_action_id="one-press")

    def publish(*_args, **_kwargs):
        write_task_result(drive, task_id, STATUS_COMPLETED, result="winner")
        return True

    with monkeypatch.context() as gap:
        gap.setattr(terminal_delivery, "deliver_cascade_summary", publish)
        assert qenv.tl.cancel_task_by_id(task_id) is False
    winner = load_task_result(drive, task_id, strict=True)
    assert winner["status"] == STATUS_COMPLETED and winner["result"] == "winner"
    assert "followup_stop" not in winner
    assert ci.active_intent(drive, task_id, strict=True)["request_id"] == intent["request_id"]
    assert qenv.tl.cancel_task_by_id(task_id)
    assert ci.active_intent(drive, task_id, strict=True) is None
    assert load_task_result(drive, task_id, strict=True)["followup_stop"] == intent["followup_stop"]


def test_cascade_not_found_from_presence_miss_is_not_root_absence(qenv, monkeypatch):
    from ouroboros import presence_runner
    from ouroboros.task_status import execution_owner_record
    from supervisor import terminal_delivery

    drive, task_id = qenv.drive, "presence-root-at-custody-miss"
    intent = ci.request_cancel(drive, task_id, scope=ci.SCOPE_CASCADE, source="http_cascade",
                               stop_action_id="one-press")
    finish_miss = qenv.tl._finalize_cancel_intent_on_miss
    published = []

    def author_publishes_before_miss_recheck(q, tid, **kwargs):
        write_task_result(drive, tid, STATUS_RUNNING,
                          execution_owner=execution_owner_record(drive, {"id": tid}, "presence"))
        published.append(load_task_result(drive, tid, strict=True))
        return finish_miss(q, tid, **kwargs)

    monkeypatch.setattr(qenv.tl, "_finalize_cancel_intent_on_miss", author_publishes_before_miss_recheck)
    monkeypatch.setattr(presence_runner, "presence_execution_witness", lambda tid, **_: tid == task_id)
    monkeypatch.setattr(terminal_delivery, "deliver_cascade_summary",
                        lambda *_a, **_k: pytest.fail("the Presence author still owns the root"))
    assert qenv.tl.cancel_task_by_id(task_id) is False
    assert published == [load_task_result(drive, task_id, strict=True)]
    assert ci.active_intent(drive, task_id, strict=True)["request_id"] == intent["request_id"]


@pytest.mark.parametrize("legacy", [True, False], ids=["legacy", "explicit"])
def test_watchdog_retries_single_stop_after_busy_followup_transfer(qenv, monkeypatch, legacy):
    from time import time

    from ouroboros import store, task_store
    from supervisor import terminal_delivery

    drive, task_id = qenv.drive, "single-completed-before-custody"
    write_task_result(drive, task_id, "scheduled")
    intent = ci.request_cancel(drive, task_id, source="http_single", stop_action_id="one-press")
    write_task_result(drive, task_id, STATUS_COMPLETED, result="natural completion")
    before = load_task_result(drive, task_id, strict=True)
    if legacy:
        _stop_as_saved_before_followup_controls(drive, task_id, intent)
    monkeypatch.setattr(terminal_delivery, "deliver_miss_lane_outcome", lambda *_a, **_k: True)

    patch_document = task_store.patch_document
    claims = []

    def transfer_with_contention(root, tid, mutator, **kwargs):
        def maybe_busy(result):
            updated = mutator(result)
            if tid == task_id and updated and updated.get("followup_stop") != result.get("followup_stop"):
                claims.append(ci.active_intent(root, tid, strict=True))
                if len(claims) == 1:
                    raise store.StoreBusy("synthetic contention on the schedule control transfer")
            return updated

        return patch_document(root, tid, maybe_busy, **kwargs)

    monkeypatch.setattr(task_store, "patch_document", transfer_with_contention)
    assert qenv.tl.sweep_cancel_intents(now=time() + 60) == {task_id: qenv.q.CANCEL_ALREADY_SETTLED}
    retry = ci.active_intent(drive, task_id, strict=True)
    assert retry["state"] == ci.INTENT_REQUESTED and "claim_pid" not in retry
    assert (retry["request_id"], retry["generation"]) == (intent["request_id"], claims[0]["generation"])
    assert load_task_result(drive, task_id, strict=True) == before

    assert qenv.tl.sweep_cancel_intents(now=time() + 60) == {task_id: qenv.q.CANCEL_ALREADY_SETTLED}
    assert ci.active_intent(drive, task_id, strict=True) is None
    first, second = claims
    assert first["request_id"] == second["request_id"] == intent["request_id"]
    assert second["generation"] == first["generation"] + 1
    after = load_task_result(drive, task_id, strict=True)
    assert after["followup_stop"] == ({"control_id": intent["request_id"]} if legacy else intent["followup_stop"])
    assert (after["status"], after["result"]) == (before["status"], before["result"])


def test_snapshot_restore_fences_a_surviving_running_row_for_custody(qenv, monkeypatch):
    """Q11=A: work the window killed ends as Cancelled — through the ONE settle
    owner. Restore only mints the durable intent; the terminal write, the kill and
    the reconcile stay with cancellation custody a watchdog window later, and the
    card states the same fact the boot line states."""
    import time

    from supervisor import task_lifecycle

    write_task_result(qenv.drive, "interrupted-root", STATUS_RUNNING, chat_id=1)
    write_task_result(qenv.drive, "interrupted-child", STATUS_RUNNING, chat_id=1,
                      parent_task_id="interrupted-root", root_task_id="interrupted-root",
                      delegation_role="subagent")
    _restart_snapshot(qenv, monkeypatch, running=[
        {"id": "interrupted-root", "task": {"id": "interrupted-root", "chat_id": 1}},
        {"id": "interrupted-child", "task": {"id": "interrupted-child", "chat_id": 1,
                                             "delegation_role": "subagent",
                                             "parent_task_id": "interrupted-root"}},
    ])

    fenced: list = []
    assert qenv.q.restore_pending_from_snapshot(terminalized=fenced) == 0
    assert fenced == ["interrupted-root", "interrupted-child"]

    # Restore is NOT a terminal writer: the row is untouched, the intent is durable.
    assert load_task_result(qenv.drive, "interrupted-root")["status"] == STATUS_RUNNING
    intent = ci.active_intent(qenv.drive, "interrupted-root")
    assert intent and intent["reason"] == "server_shutdown"
    assert intent["source"] == "snapshot_restore"
    rows = [json.loads(line) for line in
            (qenv.drive / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    restore_rows = [row for row in rows if row["type"] == "queue_restored_from_snapshot"]
    assert restore_rows[-1]["terminalized_running"] == ["interrupted-root", "interrupted-child"]
    assert restore_rows[-1]["restored_pending"] == 0

    # A second boot before custody ran re-reads the same rows and mints nothing new.
    second: list = []
    assert qenv.q.restore_pending_from_snapshot(terminalized=second) == 0
    assert second == []
    assert ci.active_intent(qenv.drive, "interrupted-root")["request_id"] == intent["request_id"]

    # The existing watchdog half terminalizes them, and its text names the cause
    # the fence carried: a card that says "was neither queued nor running" would
    # contradict the very fact that minted the intent.
    outcomes = task_lifecycle.sweep_cancel_intents(now=time.time() + 60)
    assert outcomes == {"interrupted-root": "cancelled", "interrupted-child": "cancelled"}
    for task_id in ("interrupted-root", "interrupted-child"):
        settled = load_task_result(qenv.drive, task_id)
        assert settled["status"] == STATUS_CANCELLED
        assert settled["result"] == SERVER_STOPPED_CANCEL
        assert ci.active_intent(qenv.drive, task_id) is None


def test_snapshot_restore_leaves_owned_and_terminal_running_rows_alone(qenv, monkeypatch):
    """The fence is for rows nothing else owns: an active intent belongs to
    cancellation custody, and a task that finished stays finished."""
    write_task_result(qenv.drive, "already-owned", STATUS_RUNNING, chat_id=1)
    owned = ci.request_cancel(qenv.drive, "already-owned", reason="owner pressed Stop")
    write_task_result(qenv.drive, "finished", STATUS_COMPLETED, chat_id=1, result="done")
    write_task_result(qenv.drive, "revived", "scheduled", chat_id=1)
    _restart_snapshot(
        qenv, monkeypatch,
        running=[
            {"id": "already-owned", "task": {"id": "already-owned", "chat_id": 1}},
            {"id": "finished", "task": {"id": "finished", "chat_id": 1}},
        ],
        pending=[{"id": "revived", "chat_id": 1, "type": "chat"}],
    )

    fenced: list = []
    assert qenv.q.restore_pending_from_snapshot(terminalized=fenced) == 1
    assert fenced == []
    assert [task["id"] for task in qenv.q.PENDING] == ["revived"]
    assert ci.active_intent(qenv.drive, "already-owned")["request_id"] == owned["request_id"]
    assert ci.active_intent(qenv.drive, "already-owned")["reason"] == "owner pressed Stop"
    assert ci.active_intent(qenv.drive, "finished") is None
    assert load_task_result(qenv.drive, "finished")["status"] == STATUS_COMPLETED


def test_snapshot_restore_fence_expires_the_open_quiz_and_closes_the_owner_wait(qenv, monkeypatch):
    """A restart that kills a task with an open question reuses the EXISTING
    expiry state: no new 'lost to a restart' quiz state is invented."""
    import time

    from ouroboros import owner_quiz
    from supervisor import queue_transitions, task_lifecycle, workers

    events: list = []
    monkeypatch.setattr(workers, "get_event_q",
                        lambda: types.SimpleNamespace(put=events.append), raising=False)
    task_id = "asked-and-interrupted"
    write_task_result(qenv.drive, task_id, STATUS_RUNNING, chat_id=1)
    owner_quiz.record_asked(
        qenv.drive, task_id, quiz_id="q1", question="Which folder?",
        options=["A", "B"], wait_for_answer=True,
    )
    write_task_result(
        qenv.drive, task_id, STATUS_RUNNING,
        owner_wait={"state": "waiting", "quiz_id": "q1"},
    )
    _restart_snapshot(qenv, monkeypatch, running=[
        {"id": task_id, "owner_wait": {"state": "waiting"}, "task": {"id": task_id, "chat_id": 1}},
    ])

    fenced: list = []
    assert qenv.q.restore_pending_from_snapshot(terminalized=fenced) == 0
    assert fenced == [task_id]
    assert owner_quiz.quiz_states(qenv.drive, task_id)["q1"]["state"] == "open"

    assert task_lifecycle.sweep_cancel_intents(now=time.time() + 60)[task_id] == "cancelled"

    stored = load_task_result(qenv.drive, task_id)
    assert stored["status"] == STATUS_CANCELLED
    # The lost quiz carries its cause in the cancel text, which is why no new
    # "lost to a restart" quiz state exists.
    assert stored["result"] == SERVER_STOPPED_CANCEL
    # Custody publishes the terminal event; the supervisor's task-done seam
    # (events_task_done -> reconcile_terminal_task_projections) is what closes
    # the per-task owner-control projections, exactly as for any other terminal.
    done = [event for event in events if event["type"] == "task_done"]
    assert len(done) == 1 and done[0]["status"] == STATUS_CANCELLED
    queue_transitions.reconcile_terminal_task_projections(qenv.drive, task_id)

    assert owner_quiz.quiz_states(qenv.drive, task_id)["q1"]["state"] == "expired_terminal"
    assert load_task_result(qenv.drive, task_id)["owner_wait"]["state"] == "expired_terminal"
