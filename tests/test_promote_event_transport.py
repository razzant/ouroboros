"""Cross-process transport and durable admission regressions for chat promotion."""

from __future__ import annotations

import json
import multiprocessing as mp
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.test_swarm_host_admission import host  # noqa: F401
from tests._store_shared import result_signature, seed_result, unreadable_result




def _owner_stamp(client_message_id, text="owner text"):
    """The owner door's stamp on a direct turn (ref + retained text, written together
    at ingress): the one fact that makes it an owner turn."""
    from ouroboros.project_dialogue import build_owner_message_ref

    ref = build_owner_message_ref(
        chat_id=1, client_message_id=client_message_id, ts="2026-09-24T00:00:00+00:00", text=text,
    )
    return {"origin_message_ref": ref, "origin_message_text": text}


@pytest.fixture(autouse=True)
def _isolated_projects_root(tmp_path_factory, monkeypatch):
    """Q10=A auto-provisions a genesis workspace for file-less project promotes;
    keep it out of the real ~/Ouroboros/projects."""
    monkeypatch.setenv(
        "OUROBOROS_SUBAGENT_PROJECTS_ROOT",
        str(tmp_path_factory.mktemp("projects_root")),
    )


@pytest.fixture(autouse=True)
def _isolate_event_bus_shutdown_latch():
    """A prior TestClient lifespan must not leak its shutdown latch into tests."""
    import supervisor.workers as workers

    workers._EVENT_Q_SHUTDOWN = False
    try:
        yield
    finally:
        workers._EVENT_Q_SHUTDOWN = False


def _child_put(queue, payload):
    queue.put(payload)


def test_manager_event_bus_accepts_real_spawn_child_after_generation_setup(
    monkeypatch, tmp_path,
):
    import supervisor.workers as workers

    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "_CTX", None)
    monkeypatch.setattr(workers, "_EVENT_Q", None)
    monkeypatch.setattr(workers, "_EVENT_Q_MANAGER", None)
    monkeypatch.setattr(workers, "_EVENT_Q_GENERATION", "")
    monkeypatch.setattr(workers, "_EVENT_Q_SHUTDOWN", False)
    queue = workers.get_event_q()
    manager = workers._EVENT_Q_MANAGER
    ctx = mp.get_context(workers._WORKER_START_METHOD)
    child = ctx.Process(target=_child_put, args=(queue, {"type": "probe", "value": 7}))
    try:
        child.start()
        # A spawn child starts an interpreter and imports this module and the supervisor before it
        # puts: seconds on an idle machine, over ten on a loaded Windows runner. A transport bound only.
        child.join(60)
        assert child.exitcode == 0
        assert queue.get(timeout=2) == {"type": "probe", "value": 7}
        ledger = [
            json.loads(line)
            for line in (tmp_path / "state" / "process_ledger.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert ledger[-1]["pid"] == manager._process.pid
        assert ledger[-1]["purpose"] == "supervisor_event_queue_manager"
        assert ledger[-1]["scope"] == "session"
        assert ledger[-1]["pgid"] == 0
    finally:
        if child.is_alive():
            child.terminate()
            child.join(2)
        workers.shutdown_event_q()
        assert not manager._process.is_alive()


def test_concurrent_pool_start_cannot_orphan_a_generation(monkeypatch, tmp_path):
    import supervisor.workers as workers

    event_q = object()
    fake_ctx = MagicMock()
    fake_ctx.Queue.return_value = object()
    created = []

    def make_process(*_args, **_kwargs):
        proc = MagicMock(pid=1000 + len(created))
        created.append(proc)
        return proc

    fake_ctx.Process.side_effect = make_process
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "_CTX", fake_ctx)
    monkeypatch.setattr(workers.mp, "get_context", lambda _method: fake_ctx)
    monkeypatch.setattr(workers, "_EVENT_Q", event_q)
    monkeypatch.setattr(workers, "_EVENT_Q_GENERATION", "test-generation")
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "_record_worker_processes", lambda: None)
    monkeypatch.setattr(workers, "_verify_worker_sha_after_spawn", lambda *_args: None)
    barrier = threading.Barrier(2)

    def start():
        barrier.wait()
        try:
            workers.spawn_workers(1)
            return "started"
        except RuntimeError:
            return "refused"

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(start) for _ in range(2)]
        outcomes = sorted(future.result() for future in futures)
    assert outcomes == ["refused", "started"]
    assert len(created) == 1
    assert len(workers.WORKERS) == 1


def test_single_slot_respawn_starts_child_without_queue_lock(monkeypatch, tmp_path):
    import supervisor.workers as workers

    lock_was_free = []

    class ProbeProcess:
        pid = 4321
        daemon = False

        def start(self):
            def probe():
                with workers._queue_lock:
                    lock_was_free.append(True)

            thread = threading.Thread(target=probe)
            thread.start()
            thread.join(1)
            assert not thread.is_alive(), "proc.start() ran while queue lock was held"

        def is_alive(self):
            return True

    fake_ctx = MagicMock()
    fake_ctx.Queue.return_value = MagicMock()
    fake_ctx.Process.return_value = ProbeProcess()
    old = workers.Worker(
        wid=0,
        proc=MagicMock(pid=111, is_alive=MagicMock(return_value=False)),
        in_q=MagicMock(),
        busy_task_id=None,
        reaping=True,
    )
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "WORKERS", {0: old})
    monkeypatch.setattr(workers, "_get_ctx", lambda: fake_ctx)
    monkeypatch.setattr(workers, "get_event_q", lambda: object())
    monkeypatch.setattr(workers, "_record_worker_processes", lambda: None)
    # The readiness seam is stubbed: a fake pid must never reach the real teardown.
    handed = []
    monkeypatch.setattr(workers, "_verify_worker_sha_after_spawn", lambda slots, *_rest: handed.append(dict(slots)))

    assert workers.respawn_worker(0) is True
    assert lock_was_free == [True]
    assert workers.WORKERS[0] is not old
    # Installed unassignable: the readiness seam opens it once the child confirms ready.
    assert workers.WORKERS[0].reaping is True
    deadline = time.time() + 5
    while not handed and time.time() < deadline:
        time.sleep(0.01)
    assert handed == [{0: workers.WORKERS[0]}]


def test_worker_pool_respawn_reuses_process_event_bus_and_refuses_live_pool(monkeypatch, tmp_path):
    import supervisor.workers as workers

    event_q = object()
    fake_ctx = MagicMock()
    fake_ctx.Queue.side_effect = [object(), object()]
    processes = [MagicMock(pid=101), MagicMock(pid=102)]
    fake_ctx.Process.side_effect = processes
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "_CTX", fake_ctx)
    monkeypatch.setattr(workers.mp, "get_context", lambda _method: fake_ctx)
    monkeypatch.setattr(workers, "_EVENT_Q", event_q)
    monkeypatch.setattr(workers, "_EVENT_Q_GENERATION", "test-generation")
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "worker_readiness_exhausted")
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "_record_worker_processes", lambda: None)
    monkeypatch.setattr(workers.threading, "Thread", MagicMock())

    workers.spawn_workers(1)
    assert fake_ctx.Process.call_args_list[0].kwargs["args"][2] is event_q
    assert workers._EVENT_Q is event_q
    assert workers._WORKER_POOL_DISABLED_REASON == ""

    try:
        workers.spawn_workers(1)
    except RuntimeError as exc:
        assert "requires an empty pool" in str(exc)
    else:
        raise AssertionError("spawn_workers replaced a live pool")
    assert fake_ctx.Process.call_count == 1

    workers.WORKERS.clear()
    workers.spawn_workers(1)
    assert fake_ctx.Process.call_args_list[1].kwargs["args"][2] is event_q
    assert workers._EVENT_Q is event_q


def test_promote_rejects_before_side_effects_when_pool_disabled(tmp_path):
    from ouroboros.task_results import load_task_result
    from supervisor.events import _handle_promote_chat_to_task

    rows = []
    ctx = types.SimpleNamespace(
        DRIVE_ROOT=tmp_path,
        WORKERS={},
        PENDING=[],
        bridge=None,
        append_jsonl=lambda _path, row: rows.append(row),
        persist_queue_snapshot=lambda **_kwargs: True,
        enqueue_task=lambda _task: (_ for _ in ()).throw(AssertionError("must not enqueue")),
        load_state=lambda: {"owner_chat_id": 1},
    )

    outcome = _handle_promote_chat_to_task(
        {
            "type": "promote_chat_to_task",
            "task_id": "nowork01",
            "routing_token": "nowork-token",
            "objective": "Build it",
            "project_id": "must-not-exist",
            "project_name": "Must Not Exist",
            "chat_id": 1,
        },
        ctx,
    )

    assert outcome["reason"] == "worker_pool_unavailable"
    assert not (tmp_path / "state" / "projects.json").exists()
    stored = load_task_result(tmp_path, "nowork01")
    assert stored["status"] == "failed"
    assert stored["promotion_admission"]["status"] == "rejected"
    assert stored["promotion_admission"]["reason"] == "worker_pool_unavailable"
    assert any(row["type"] == "promote_chat_to_task_rejected" for row in rows)


def test_tool_snapshot_precheck_skips_source_side_effects(monkeypatch, tmp_path):
    from ouroboros.tools import control

    state = tmp_path / "state"
    state.mkdir(parents=True)
    (state / "queue_snapshot.json").write_text(
        json.dumps({"pending": [], "running": [], "worker_pool_disabled_reason": "worker_readiness_exhausted"}),
        encoding="utf-8",
    )
    ctx = types.SimpleNamespace(
        event_queue=None,
        pending_events=[],
        current_chat_id=1,
        drive_root=tmp_path,
    )
    out = control._start_task(
        ctx,
        "Build",
        title="Project build",
        project_name="Must Not Exist",
        source="/tmp/must-not-attach",
    )
    assert out.startswith("⚠️ PROMOTE_REJECTED:")
    assert "worker_readiness_exhausted" in out
    assert ctx.pending_events == []


def test_busy_or_reaping_workers_still_allow_queue_admission():
    from supervisor.workers import worker_pool_admission_state

    ctx = types.SimpleNamespace(
        WORKERS={0: types.SimpleNamespace(busy_task_id="other", reaping=True)},
    )
    assert worker_pool_admission_state(ctx)["available"] is True


def test_real_event_queue_reaches_dispatch_and_records_durable_admission(
    monkeypatch, tmp_path,
):
    import supervisor.workers as workers
    from ouroboros.task_results import load_task_result
    from ouroboros.tools import control
    from supervisor.events import _handle_promote_chat_to_task

    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    pending = []

    def enqueue(task):
        pending.append(dict(task))
        return task

    def persist_snapshot(**_kwargs):
        path = tmp_path / "state" / "queue_snapshot.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"pending": pending, "pending_count": len(pending)}),
            encoding="utf-8",
        )
        return True

    handler_ctx = types.SimpleNamespace(
        DRIVE_ROOT=tmp_path,
        WORKERS={0: types.SimpleNamespace(busy_task_id=None, reaping=False)},
        PENDING=pending,
        bridge=None,
        append_jsonl=lambda *_args, **_kwargs: None,
        persist_queue_snapshot=persist_snapshot,
        enqueue_task=enqueue,
        load_state=lambda: {"owner_chat_id": 1},
    )
    queue = mp.get_context("spawn").Queue()
    tool_ctx = types.SimpleNamespace(
        event_queue=queue,
        pending_events=[],
        current_chat_id=1,
        drive_root=tmp_path,
        task_metadata={},
    )
    try:
        result_text = control._start_task(tool_ctx, "Build the racer", title="Racer build")  # answered before it is handled
        event = queue.get(timeout=10)
        assert event["type"] == "promote_chat_to_task"
        outcome = _handle_promote_chat_to_task(event, handler_ctx)
        task_id = event["task_id"]
        assert outcome == {"status": "scheduled", "task_id": task_id}
        assert result_text.startswith(f"Queued to start: separate task {task_id}")
        assert "its whole assignment is saved" in result_text
        assert any(task["id"] == task_id for task in pending)
        snapshot = json.loads((tmp_path / "state" / "queue_snapshot.json").read_text())
        assert snapshot["pending_count"] == 1
        stored = load_task_result(tmp_path, task_id)
        assert stored["status"] == "scheduled"
        assert stored["promotion_admission"] == {
            "status": "scheduled",
            "routing_token": event["routing_token"],
            "confirmed_at": stored["promotion_admission"]["confirmed_at"],
            "queue_snapshot_persisted": True,
            "source_note": "",
            "reason": "",
            "routing_receipt_required": False,
            "routing_receipt_status": "not_applicable",
        }
    finally:
        queue.close()
        queue.cancel_join_thread()


def test_steer_tool_claims_no_delivery_before_the_mailbox_holds_it(
    monkeypatch, tmp_path,
):
    import supervisor.queue as supervisor_queue
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.tools import control
    from supervisor.events import _handle_steer_task

    monkeypatch.setattr(supervisor_queue, "DRIVE_ROOT", tmp_path)
    target = {"id": "target01", "chat_id": 1}
    queue = mp.get_context("spawn").Queue()
    tool_ctx = types.SimpleNamespace(
        event_queue=queue,
        pending_events=[],
        current_chat_id=1,
        drive_root=tmp_path,
        is_direct_chat=True,
        task_metadata={"client_message_id": "steer-owner-1",
                       # The turn's first act relays the owner's own bytes: the steer IS them.
                       **_owner_stamp("steer-owner-1", text="Use the new data")},
    )
    handler_ctx = types.SimpleNamespace(
        DRIVE_ROOT=tmp_path,
        RUNNING={},
        PENDING=[target],
        bridge=None,
        get_chat_agent=lambda: None,
        persist_queue_snapshot=lambda **_kwargs: True,
    )
    try:
        text = control._tell_task(tool_ctx, "target01", "Use the new data")
        event = queue.get(timeout=10)
        assert text.startswith("Queued for delivery to target01; relay_id=")
        assert not drain_owner_entries(tmp_path, "target01")
        _handle_steer_task(event, handler_ctx)
        assert [e["text"] for e in drain_owner_entries(tmp_path, "target01")] == ["Use the new data"]
    finally:
        queue.close()
        queue.cancel_join_thread()


def test_stale_live_transport_claims_only_that_the_start_is_queued(tmp_path):
    from ouroboros.task_results import STATUS_REQUESTED, load_task_result
    from ouroboros.tools import control

    stale_queue = mp.get_context("spawn").Queue()
    ctx = types.SimpleNamespace(
        event_queue=stale_queue,
        pending_events=[],
        current_chat_id=1,
        drive_root=tmp_path,
        task_metadata={},
    )
    try:
        out = control._start_task(ctx, "Never drained", title="Undrained promote")
        event = stale_queue.get(timeout=10)
        assert event["type"] == "promote_chat_to_task"
        assert out.startswith("Queued to start: separate task")
        assert "; its whole assignment is saved" in out
        # #1160: the id is durably PENDING, never scheduled - the emitted stub is
        # exactly the reconciliation read the refusal names, and it grants nothing.
        stored = load_task_result(tmp_path, event["task_id"])
        assert stored["status"] == STATUS_REQUESTED
        assert stored["promotion_admission"]["status"] == "emitted"
        assert stored["promotion_admission"]["routing_token"] == event["routing_token"]
    finally:
        stale_queue.close()
        stale_queue.cancel_join_thread()


def test_stale_task_result_and_receipt_cannot_confirm_new_admission_token(tmp_path):
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result
    from ouroboros.routing_wait import wait_for_promotion_admission

    old_token = "a" * 32
    new_token = "b" * 32
    write_task_result(
        tmp_path,
        "deadbeef",
        STATUS_SCHEDULED,
        promotion_admission={"status": "scheduled", "routing_token": old_token},
    )
    receipt = wait_for_promotion_admission(tmp_path, "deadbeef", new_token, timeout_sec=0.0)
    assert receipt == {
        "status": "unconfirmed",
        "reason": "confirmation_timeout",
        "waited_sec": receipt["waited_sec"],  # the wait it measured, not the configured bound
    } and isinstance(receipt["waited_sec"], float)


def test_unpicklable_control_event_fails_before_feeder_thread(tmp_path):
    from ouroboros.tools.control import _emit_control_event

    ctx = types.SimpleNamespace(
        event_queue=mp.get_context("spawn").Queue(),
        pending_events=[],
        drive_root=tmp_path,
    )
    try:
        mode = _emit_control_event(
            ctx,
            {"type": "promote_chat_to_task", "task_id": "pickle01", "bad": lambda: None},
        )
        assert mode == "serialization_failed"
        assert ctx.pending_events == []
        rows = [
            json.loads(line)
            for line in (tmp_path / "logs" / "supervisor.jsonl").read_text().splitlines()
        ]
        assert rows[-1]["type"] == "control_event_serialization_failed"
        assert rows[-1]["task_id"] == "pickle01"
    finally:
        ctx.event_queue.close()
        ctx.event_queue.cancel_join_thread()


def test_snapshot_persistence_failure_preserves_pending_and_inputs(host, monkeypatch, tmp_path):  # noqa: F811
    from ouroboros.projects_registry import create_project
    from ouroboros.task_results import load_task_result
    from supervisor import queue
    from supervisor.events import _handle_promote_chat_to_task

    create_project(host.root, "target")
    source = tmp_path / "input.txt"
    source.write_text("retain this input after ambiguous admission", encoding="utf-8")
    monkeypatch.setattr(host.ctx, "persist_queue_snapshot", lambda **_kwargs: False)
    outcome = _handle_promote_chat_to_task(
        {
            "type": "promote_chat_to_task",
            "task_id": "snapfail",
            "routing_token": "snapfail-token",
            "objective": "Build",
            "project_id": "target",
            "workspace": "none",
            "chat_id": 1,
            "attachment_uploads": [{"path": str(source)}],
        },
        host.ctx,
    )
    assert (outcome["status"], outcome["task_id"], outcome["reason"], bool(outcome.get("never_admitted"))) == (
        "unconfirmed", "snapfail", "queue_snapshot_persist_failed", False)
    [admitted] = host.pending
    assert (admitted["id"], admitted["root_task_id"], admitted["admitted_dispatch"]) == ("snapfail", "snapfail", "none")
    assert "snapfail" not in queue.ADMISSION_RESERVATIONS
    assert len(admitted["attachments"]) == 1
    staged = Path(admitted["attachments"][0]["abs_path"])
    assert staged != source and staged.read_bytes() == source.read_bytes()
    assert source.read_text(encoding="utf-8") == "retain this input after ambiguous admission"
    # No definite refusal receipt may be forged after the real queue accepted it.
    assert load_task_result(host.root, "snapfail") is None


def test_missing_snapshot_persister_fails_closed(monkeypatch, tmp_path):
    import supervisor.workers as workers

    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    pending = []
    ctx = types.SimpleNamespace(
        enqueue_task=lambda task: pending.append(dict(task)) or task,
        load_state=lambda: {"owner_chat_id": 1},
    )
    outcome = workers.promote_chat_to_task(
        {"task_id": "no-persister", "objective": "Build"},
        ctx,
    )
    assert outcome["status"] == "needs_manual_target"
    assert outcome["reason"] == "queue_snapshot_persist_unavailable"
    assert len(pending) == 1


def test_routing_receipt_failure_cannot_produce_positive_confirmation(
    monkeypatch, tmp_path,
):
    import supervisor.workers as workers
    from ouroboros.task_results import load_task_result
    from supervisor.events import _handle_promote_chat_to_task

    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(
        "ouroboros.project_dialogue.append_chat_annotation",
        lambda *_args, **_kwargs: False,
    )
    pending = []

    def enqueue(task):
        pending.append(dict(task))
        return task

    ctx = types.SimpleNamespace(
        DRIVE_ROOT=tmp_path,
        WORKERS={0: types.SimpleNamespace()},
        PENDING=pending,
        bridge=None,
        enqueue_task=enqueue,
        persist_queue_snapshot=lambda **_kwargs: True,
        load_state=lambda: {"owner_chat_id": 1},
        append_jsonl=lambda *_args, **_kwargs: None,
    )
    outcome = _handle_promote_chat_to_task(
        {
            "type": "promote_chat_to_task",
            "task_id": "receiptfail",
            "routing_token": "receiptfail-token",
            "objective": "Build",
            "client_message_id": "owner-receipt-fail",
            "chat_id": 1,
        },
        ctx,
    )
    assert outcome["reason"] == "routing_annotation_persist_failed"
    assert outcome["status"] == "unconfirmed"
    assert len(pending) == 1
    stored = load_task_result(tmp_path, "receiptfail")
    assert stored["promotion_admission"]["status"] == "unconfirmed"


def test_gateway_refuses_explicitly_disabled_pool_before_task_side_effects(
    monkeypatch, tmp_path,
):
    import supervisor.workers as workers
    from ouroboros.gateway.tasks import _supervisor_ready_error

    ready = threading.Event()
    ready.set()
    request = types.SimpleNamespace(
        app=types.SimpleNamespace(
            state=types.SimpleNamespace(supervisor_ready_event=ready),
        )
    )
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "worker_readiness_exhausted")
    response = _supervisor_ready_error(request)
    payload = json.loads(response.body)
    assert response.status_code == 503
    assert payload["reason_code"] == "worker_pool_unavailable"
    assert payload["worker_pool_disabled_reason"] == "worker_readiness_exhausted"
    assert not (tmp_path / "task_results").exists()


def test_admission_reservation_rejects_tokenless_competing_enqueue(
    monkeypatch, tmp_path,
):
    import supervisor.queue as supervisor_queue

    pending = []
    monkeypatch.setattr(supervisor_queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(supervisor_queue, "PENDING", pending)
    monkeypatch.setattr(supervisor_queue, "RUNNING", {})
    monkeypatch.setattr(supervisor_queue, "ADMISSION_RESERVATIONS", {})
    assert supervisor_queue.reserve_task_admission(
        "owned-task", "owner-token", drive_root=tmp_path
    )["status"] == "reserved"

    loser = supervisor_queue.enqueue_task({"id": "owned-task", "type": "task"})

    assert loser["_admission_blocked"] == "admission_reservation_owned"
    assert pending == []
    assert supervisor_queue.ADMISSION_RESERVATIONS == {
        "owned-task": "owner-token"
    }


def test_exact_id_ingress_fails_closed_on_unreadable_result(monkeypatch, tmp_path):
    """An exact id whose row the store cannot answer for is neither free nor a duplicate:
    every ingress door is told ``task_id_lookup_failed`` and the row is left as it is."""
    import supervisor.queue as supervisor_queue
    import supervisor.workers as workers

    seed_result(tmp_path, "malformed-id", {"task_id": "malformed-id", "status": "running"})
    original = result_signature(tmp_path, "malformed-id")
    unreadable = unreadable_result(monkeypatch, "malformed-id")
    monkeypatch.setattr(supervisor_queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(supervisor_queue, "PENDING", [])
    monkeypatch.setattr(supervisor_queue, "RUNNING", {})
    monkeypatch.setattr(supervisor_queue, "ADMISSION_RESERVATIONS", {})

    reservation = supervisor_queue.reserve_task_admission(
        "malformed-id", "reservation-token", drive_root=tmp_path,
    )
    queued = supervisor_queue.enqueue_task({
        "id": "malformed-id",
        "type": "task",
        "_require_unique_task_id": True,
    })
    duplicate_reason = workers._promote_duplicate_reason(
        "malformed-id", types.SimpleNamespace(
            DRIVE_ROOT=tmp_path, PENDING=[], RUNNING={},
        ), admission_token="",
    )

    assert reservation == {"status": "blocked", "reason": "task_id_lookup_failed"}
    assert queued["_admission_blocked"] == "task_id_lookup_failed"
    assert duplicate_reason == "task_id_lookup_failed"
    assert supervisor_queue.PENDING == []
    unreadable["on"] = False
    assert result_signature(tmp_path, "malformed-id") == original


def test_promote_lookup_failure_never_overwrites_exact_result(tmp_path):
    from supervisor.events import _persist_promote_rejection

    seed_result(tmp_path, "promote-corrupt", {"task_id": "promote-corrupt", "status": "running"})
    original = result_signature(tmp_path, "promote-corrupt")
    _persist_promote_rejection(
        types.SimpleNamespace(DRIVE_ROOT=tmp_path),
        {"task_id": "promote-corrupt", "routing_token": "token"},
        {"task_id": "promote-corrupt", "reason": "task_id_lookup_failed"},
    )
    assert result_signature(tmp_path, "promote-corrupt") == original  # the unreadable exact-id authority is preserved


def test_project_registry_lookup_failure_prevents_clone(monkeypatch, tmp_path):
    from ouroboros.promotion_source import resolve_promote_source

    monkeypatch.setattr(
        "ouroboros.projects_registry.project_admission_view",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("registry unreadable")),
    )
    monkeypatch.setattr(
        "ouroboros.project_sources.clone_project_repo",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("clone must not start")
        ),
    )
    ctx = types.SimpleNamespace(DRIVE_ROOT=tmp_path, REPO_DIR=tmp_path / "repo")

    folder, note, error, project_id, source_created = resolve_promote_source(
        ctx, "https://github.com/example/project.git", "project"
    )

    assert folder == ""
    assert note == ""
    assert error.startswith("project_lookup_failed: OSError: registry unreadable")
    assert project_id == "project"
    assert source_created is False


def test_a_sourced_start_keeps_the_typed_registration_refusal_and_its_prepared_folder(host, monkeypatch, tmp_path):  # noqa: F811
    """The name still matches at the precheck, then the real registration sees it change during preparation."""
    from ouroboros import project_sources, projects_registry as registry
    from ouroboros.routing_wait import wait_for_promotion_admission
    from supervisor import events_project_routing as routing, workers
    from tests._swarm_host import ImmediateThread

    registry.create_project(host.root, "garden", name="Garden")
    prepared = tmp_path / "prepared"

    def clone(*_args, **_kwargs):
        prepared.mkdir()
        (prepared / "README.md").write_text("kept clone", encoding="utf-8")
        registry.update_project(host.root, "garden", name="Orchard")
        return str(prepared), "", ""

    continuations = []
    monkeypatch.setattr(project_sources, "clone_project_repo", clone)
    monkeypatch.setattr(routing, "threading", types.SimpleNamespace(Thread=ImmediateThread))
    monkeypatch.setattr(workers, "get_event_q", lambda: types.SimpleNamespace(put=continuations.append))
    event = {"type": "promote_chat_to_task", "task_id": "source-task", "routing_token": "source-token", "chat_id": 1,
             "objective": "Inspect the garden", "project_id": "garden", "project_name": "Garden", "project_by_name": True,
             "source": "https://example.invalid/garden.git"}

    assert routing._handle_promote_chat_to_task(event, host.ctx)["status"] == "preparing"
    [continuation] = continuations
    result = routing._handle_promote_chat_to_task(continuation, host.ctx)
    settled = wait_for_promotion_admission(host.root, event["task_id"], event["routing_token"], timeout_sec=0)
    assert (result["status"], settled["status"], settled["reason"]) == (
        "needs_manual_target", "rejected", "project_routing_fence_changed")
    assert f"the prepared folder remains at {prepared}" in settled["detail"]
    assert not settled["effective_project_id"] and not host.pending
    assert (prepared / "README.md").read_text(encoding="utf-8") == "kept clone"
    project = registry.get_project(host.root, "garden")
    assert project["name"] == "Orchard" and not project.get("working_dir")


def test_duplicate_promote_uses_negative_annotation_without_overwriting_result(
    monkeypatch, tmp_path,
):
    import supervisor.queue as supervisor_queue
    import supervisor.workers as workers
    from ouroboros.task_results import STATUS_SCHEDULED, load_task_result, write_task_result
    from ouroboros.routing_wait import wait_for_promotion_admission
    from supervisor.events import _handle_promote_chat_to_task

    old_token = "old-token"
    new_token = "new-token"
    write_task_result(
        tmp_path,
        "duplicate-task",
        STATUS_SCHEDULED,
        promotion_admission={"status": "scheduled", "routing_token": old_token},
    )
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(supervisor_queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(supervisor_queue, "PENDING", [])
    monkeypatch.setattr(supervisor_queue, "RUNNING", {})
    monkeypatch.setattr(supervisor_queue, "ADMISSION_RESERVATIONS", {})
    rows = []
    ctx = types.SimpleNamespace(
        DRIVE_ROOT=tmp_path,
        WORKERS={0: types.SimpleNamespace()},
        bridge=None,
        append_jsonl=lambda _path, row: rows.append(row),
    )
    outcome = _handle_promote_chat_to_task(
        {
            "type": "promote_chat_to_task",
            "task_id": "duplicate-task",
            "routing_token": new_token,
            "objective": "Competing request",
            "chat_id": 1,
            "client_message_id": "duplicate-owner-message",
        },
        ctx,
    )

    assert outcome["reason"] == "duplicate_task_id"
    confirmation = wait_for_promotion_admission(
        tmp_path,
        "duplicate-task",
        new_token,
        client_message_id="duplicate-owner-message",
        timeout_sec=0.0,
    )
    assert confirmation["status"] == "needs_manual_target"
    assert confirmation["reason"] == "duplicate_task_id"
    assert load_task_result(tmp_path, "duplicate-task")["promotion_admission"] == {
        "status": "scheduled",
        "routing_token": old_token,
    }


def test_source_resolution_runs_off_supervisor_loop_and_continues_once(
    monkeypatch, tmp_path,
):
    import queue as thread_queue

    import supervisor.queue as supervisor_queue
    import supervisor.workers as workers
    from ouroboros.task_results import load_task_result
    from supervisor.events import _handle_promote_chat_to_task

    pending = []
    started = threading.Event()
    release = threading.Event()
    continuation_bus = thread_queue.Queue()

    seen_names = []

    def slow_resolve(_ctx, _source, project_id, *, project_name="", admission_basis_out=None, initial_choice=None,
                     by_name=False):
        seen_names.append((project_name, initial_choice, by_name))
        started.set()
        assert release.wait(2)
        return "", "source checked", "", project_id, False

    monkeypatch.setattr(
        "ouroboros.promotion_source.resolve_promote_source", slow_resolve
    )
    monkeypatch.setattr(workers, "get_event_q", lambda: continuation_bus)
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "WORKERS", {0: types.SimpleNamespace()})
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "")
    monkeypatch.setattr(supervisor_queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(supervisor_queue, "PENDING", pending)
    monkeypatch.setattr(supervisor_queue, "RUNNING", {})
    monkeypatch.setattr(supervisor_queue, "ADMISSION_RESERVATIONS", {})
    ctx = types.SimpleNamespace(
        DRIVE_ROOT=tmp_path,
        WORKERS={0: types.SimpleNamespace()},
        PENDING=pending,
        bridge=None,
        enqueue_task=supervisor_queue.enqueue_task,
        persist_queue_snapshot=lambda **_kwargs: True,
        load_state=lambda: {"owner_chat_id": 1},
        append_jsonl=lambda *_args, **_kwargs: None,
    )
    event = {
        "type": "promote_chat_to_task",
        "task_id": "source-task",
        "routing_token": "source-token",
        "objective": "Inspect source",
        "source": "https://github.com/example/project.git",
        "project_name": "Исходники проекта",
        "project_by_name": True,
        "metadata": {"room_choice": {"model_choice": {"kind": "model", "model": "vendor/one", "use_local": False}}},
        "chat_id": 1,
    }

    first = _handle_promote_chat_to_task(event, ctx)
    assert first == {"status": "preparing", "task_id": "source-task"}
    assert started.wait(0.5)
    assert pending == []
    duplicate = _handle_promote_chat_to_task(event, ctx)
    assert duplicate == {"status": "preparing", "task_id": "source-task"}

    release.set()
    continuation = continuation_bus.get(timeout=2)
    final = _handle_promote_chat_to_task(continuation, ctx)

    assert final["status"] == "scheduled"
    assert [row["id"] for row in pending] == ["source-task"]
    assert load_task_result(tmp_path, "source-task")["promotion_admission"][
        "routing_token"
    ] == "source-token"
    # The off-loop half registers the Project row first, so the model's display name, that it chose the id and
    # the room's first model have to reach it: the later create finds the row and changes nothing.
    assert seen_names == [("Исходники проекта", event["metadata"]["room_choice"], True)]
    assert "room_choice" not in pending[0].get("metadata", {}), "the room's, never the work's"
