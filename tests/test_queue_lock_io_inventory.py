"""Q spans memory only: no file or store I/O while the queue lock is owned, with a shrinking named inventory.

The structural twin of tests/test_executor_inventory.py for the queue lock (ARCHITECTURE §10 invariant 24). An
audit hook (``sys.addaudithook``: ``open``, ``os.rename``, ``os.remove``, ``os.mkdir``, ``sqlite3.connect``) sees every
such call in the process, and the store's transaction seams (``read_document``, ``patch_document``, ...: SQLite I/O
after a thread's first connection raises no audit event) are wrapped as ``store.read``/``store.write``; while a test
here arms them, a call made by a thread that owns Q is recorded against the site that took Q (``MeasuredRLock._site``:
the file and function, never the line) and the event. The drives below
run the real admissions, the owner wait's park and grant, the Continue, the API task and the Presence turn, and
the tick, with the tick publisher armed as in a live server (marks are marks, barriers publish). What is still
I/O under Q is named in ``ALLOWED`` with the reason it is still there, in both directions: a site seen that no row
names fails by name (a new barrier or store write under Q), and a row no drive sees any more fails too (shrink
the inventory). Import I/O (the body's own modules) and procfs reads (kernel facts) are not the class and are not counted.
"""

from __future__ import annotations

import os
import pathlib
import sys
import threading
from typing import Dict, Set, Tuple

import pytest

from supervisor import queue, queue_publication
from supervisor.loop_load import code_place
from tests._main_followup import main as main
from tests.test_conversation_lane_presence import lane as lane  # noqa: F401 -- fixture
from tests.test_owner_wait_pool import pool as pool  # noqa: F401 -- fixture
from tests.test_g1_followup_policy import register, _assignment_world

Site = Tuple[str, str]  # (the Q acquisition's "path in function", the audited event)

# ---- the inventory: what still touches the disk or the store while Q is owned, and why ------------------------------

ALLOWED: Dict[Site, str] = {
    # Exact manual Resume is a synchronous control barrier, not a background park acknowledgement.
    ("supervisor/queue_transitions.py in _resume_budget_paused_task", "store.read"):
        "manual Resume rereads the addressed task, stop, lineage and durable pause under Q before granting",
    ("supervisor/queue_transitions.py in _resume_budget_paused_task", "store.write"):
        "manual Resume's pause CAS records the exact grant before the installed snapshot; its card projects after Q",
    ("supervisor/queue_transitions.py in _resume_budget_paused_task", "open"):
        "manual Resume reads its source, fresh budget and controls and writes the queue documents",
    ("supervisor/queue_transitions.py in _resume_budget_paused_task", "os.mkdir"):
        "manual Resume's synchronous publication prepares its state directory",
    ("supervisor/queue_transitions.py in _resume_budget_paused_task", "os.remove"):
        "manual Resume removes the prior alive stamp before replacing the snapshot",
    ("supervisor/queue_transitions.py in _resume_budget_paused_task", "os.rename"):
        "manual Resume publishes queue companion documents and the next alive stamp",
    ("supervisor/queue_transitions.py in _resume_budget_paused_task", "os.rename:queue_snapshot.json"):
        "manual Resume atomically publishes the installed grant before returning success; Q stays held",
    ("ouroboros/gateway/tasks.py in _enqueue_api_task_durably", "store.write"):
        "the API admission's receipt itself, under the same hold (the launch and the Stop write under Q: one state)",
    ("ouroboros/gateway/tasks.py in _enqueue_api_task_durably", "store.read"):
        "the API admission's receipt merges over the record as the window left it (an assignment's running, a Stop's "
        "terminal): the read of that record and the readback of the exact receipt, under the second hold",
    ("supervisor/queue.py in enqueue_with_admission_receipt", "store.write"):
        "a host admission's scheduled receipt (task_admission._host_receipt), one short store transaction under the hold "
        "that finds its row still queued; a durable admission's queue barrier, and a restart list's wait for it, run "
        "between its two holds, outside Q (#2799). Project receipts carry the closure seen by the existing "
        "admission guard; their reopen writes off Q",
    ("supervisor/queue.py in enqueue_with_admission_receipt", "store.read"):
        "that receipt's readback when its write did not land or must not (unsaved, missed by a restart's list): one "
        "short read of that one card under the hold that decides its row, never a scan of other rows (#2799)",
    ("supervisor/task_admission.py in reserve_task_admission", "store.read"):
        "the reservation reads the task's stored record under its own hold (task_admission.py: not this item's file; "
        "the hunk that moves the read before the hold is in the journal)",
    # Drive settlement keeps its final ownership decision and rename under Q. Preparing trash, reading the
    # file-backed SQLite census and draining the pool happen before Q; timings distinguish preparation from the hold.
    ("supervisor/queue_transitions.py in task_settlement_interlock", "open"):
        "Phase B's census witness and hold rechecks and its custody and mail lock files",
    ("supervisor/queue_transitions.py in task_settlement_interlock", "os.mkdir"):
        "Phase B's custody and mail lock folders; trash is already prepared outside Q",
    ("supervisor/queue_transitions.py in task_settlement_interlock", "os.remove"):
        "Phase B releasing its custody and mail lock files",
    ("supervisor/queue_transitions.py in task_settlement_interlock", "os.rename"):
        "Phase B's move itself: the drive into the trash the maintenance child removes",
    ("supervisor/queue_transitions.py in task_settlement_interlock", "store.read"):
        "Phase B's occupant recheck of the stored record",
    # Scheduler effects (#3787), driven by _drive_schedule_tick; a quiet pass has its own zero-I/O test below.
    # The Q->sidecar order keeps live occurrence decisions and their commit together. This is not an allowance
    # for preparing every row under Q. The final publication barrier is distinct from table I/O.
    ("supervisor/queue_schedules.py in schedule_transaction", "open"):
        "the scheduler sweep's table-sidecar lock file, its decision re-read of scheduled_tasks.json, the "
        "intent-first audit, live control reads and addressed receipt rechecks, not off-Q body preparation",
    ("supervisor/queue_schedules.py in schedule_transaction", "os.mkdir"):
        "the same sweep creating the table sidecar's lock directory on a fresh root before it takes the lock",
    ("supervisor/queue_schedules.py in schedule_transaction", "os.remove"):
        "the same sweep releasing the audit append's lock file: the intent fence before a withdrawal is removed "
        "and the outcome disclosure after the durable table write",
    ("supervisor/queue_schedules.py in schedule_transaction", "os.rename"):
        "the same sweep's atomic replacement of scheduled_tasks.json committing the claims, outcome reconciliation "
        "and GC it decided under Q; the replacement cannot leave the sidecar without losing one-writer atomicity",
    ("supervisor/queue_schedules.py in schedule_transaction", "os.rename:queue_snapshot.json"):
        "the admitted batch's final queue barrier: the snapshot still supplies Restart with the queued row",
    ("supervisor/queue_schedules.py in schedule_transaction", "store.write"):
        "the occurrence admission's durable receipt (enqueue->receipt->admitted row) under the same Q+sidecar hold, "
        "so a worker never sees half an admission and a replay never meets a row without its receipt",
}

_EVENTS = frozenset({"open", "os.rename", "os.remove", "os.mkdir", "sqlite3.connect"})
#: The store's transaction seams: SQLite reads and writes after a thread's first connection raise no audit event, so
#: a read or write transaction entered while Q is owned is recorded as its own event (``store.read``/``store.write``).
_STORE_SEAMS = (("ouroboros.task_results", "read_document", "store.read"),
                ("ouroboros.task_results", "list_documents", "store.read"),
                ("ouroboros.task_store", "documents_by_ids", "store.read"),
                ("ouroboros.task_results", "patch_document", "store.write"),
                ("ouroboros.task_store", "patch_document", "store.write"),  # direct writers, e.g. the pause CAS
                ("ouroboros.store_bindings", "_current", "store.read:bindings_projection"),
                ("ouroboros.store_bindings", "_capture", "store.read:binding_keys"),
                ("ouroboros.store_bindings", "_read", "store.read:binding_selection"),
                ("ouroboros.store_bindings", "bind", "store.write"))
_CODE_SUFFIXES = (".py", ".pyc", ".pyi", ".so", ".dylib", ".pth", ".zip")
_INTERPRETER = tuple(pathlib.Path(p).resolve() for p in {sys.prefix, sys.base_prefix, sys.exec_prefix})
_STATE = {"armed": False, "seen": set(), "samples": {}, "hook": False}
_LOCK = threading.Lock()


def _is_code(path: str) -> bool:
    """A module's own import, or a procfs read (a kernel fact, memory-backed, never the disk): not the class."""
    text = str(path)
    if text.endswith(_CODE_SUFFIXES) or text.startswith("/proc/"):
        return True
    try:
        resolved = pathlib.Path(text).resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return any(prefix == resolved or prefix in resolved.parents for prefix in _INTERPRETER)


def _record(event: str, sample: str) -> None:
    """Under Q (the caller checked): the event against the function that took Q; the first sighting keeps its path
    and its stack, so a drift names what opened what from where."""
    import traceback

    site = queue._queue_lock._site
    place = code_place((site[0], site[2]) if site else None)
    if (place in {"supervisor/queue_schedules.py in schedule_transaction",
                  "supervisor/queue_transitions.py in _resume_budget_paused_task"}
            and event == "os.rename" and os.path.basename(sample) == "queue_snapshot.json"):
        event = "os.rename:queue_snapshot.json"
    key = (place, event)
    with _LOCK:
        if key not in _STATE["seen"]:
            _STATE["seen"].add(key)
            _STATE["samples"][key] = (sample, "".join(traceback.format_stack()[-12:-2]))


def _hook(event: str, args: tuple) -> None:
    if not _STATE["armed"] or event not in _EVENTS:
        return
    if not queue._queue_lock._is_owned():
        return
    if event == "open" and args and _is_code(os.fsdecode(args[0]) if not isinstance(args[0], int) else ""):
        return
    sample = os.fsdecode(args[1]) if event == "os.rename" and len(args) >= 2 else str(args[0]) if args else ""
    _record(event, sample)


@pytest.fixture
def store_seams(monkeypatch):
    """The store's read and write transactions entered under Q, recorded as events the audit hook cannot see."""
    import importlib

    for module_name, attr, event in _STORE_SEAMS:
        module = importlib.import_module(module_name)
        real = getattr(module, attr)

        def wrapped(*args, _real=real, _event=event, **kwargs):
            if _STATE["armed"] and queue._queue_lock._is_owned():
                _record(_event, f"{_real.__module__}.{_real.__name__}")
            return _real(*args, **kwargs)

        monkeypatch.setattr(module, attr, wrapped)


@pytest.fixture
def audited():
    """Arm the (process-lifetime) audit hook for one test; its findings, keyed as the inventory is."""
    if not _STATE["hook"]:
        sys.addaudithook(_hook)
        _STATE["hook"] = True
    _STATE["seen"] = set()
    _STATE["samples"] = {}
    _STATE["armed"] = True
    try:
        yield _STATE["seen"]
    finally:
        _STATE["armed"] = False


def _tick_armed():
    """The live server's shape: marks answer None (the tick publishes them), barriers publish at once."""
    queue_publication.tick_publisher_started()


# ---- the drives ------------------------------------------------------------------------------------------------------

def _drive_owner_wait(pool) -> None:
    from supervisor import worker_owner_wait, workers

    worker_owner_wait.handle_owner_wait(pool.event, workers)
    assert pool.original.in_q.get_nowait()["phase"] == "parked"
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume"}, workers)
    worker_owner_wait.grant_warm_returns()
    assert pool.original.in_q.get_nowait()["phase"] == "resume_granted"


def _drive_owner_turn(lane) -> None:
    from supervisor import worker_chat_lane, workers

    worker_chat_lane.handle_chat_direct(1, "hello", None, task_metadata={"client_message_id": "cm-audit"})
    meta = next(m for m in workers.RUNNING.values() if m.get("lane") == "conversation")
    assert meta["worker_id"] == lane.spare.wid, "the carrier took the turn"


def _drive_presence(lane, monkeypatch) -> None:
    from ouroboros import presence_admission, presence_runner
    from ouroboros.presence_carrier import dispatch_presence_turn
    from ouroboros.presence_runner import PresenceTurnExecutions
    from supervisor import workers
    from tests.test_conversation_lane_presence import _payload
    from tests.test_presence_runner import _admission, _event

    admission, event = _admission(), _event()
    monkeypatch.setattr(presence_admission, "admit_presence_turn", lambda **kw: admission)
    turn_id = presence_runner.presence_turn_task_id(admission.binding_id, event.source_event_id)
    registry = PresenceTurnExecutions()
    _execution, started = registry.start_or_dispatch(
        turn_id, identity="id-audit", reserve=lambda: True, release=lambda: None,
        dispatch=lambda execution: dispatch_presence_turn(
            execution, drive_root=lane.root, skill_name="telegram-bot", admission=admission, event=event,
            event_payload=_payload(event), staged_files=[], gate_wait=True))
    assert started and turn_id in workers.RUNNING


def _drive_continue(tmp_path, monkeypatch) -> None:
    from supervisor.continuation_admission import admit_continuation
    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_owner_continue import NONCE, _interrupted

    _install_queue(tmp_path, monkeypatch)
    _tick_armed()
    _interrupted(tmp_path)
    answer = admit_continuation("pred-1", action_nonce=NONCE)
    assert answer["ok"] is True, answer
    replay = admit_continuation("pred-1", action_nonce=NONCE)
    assert replay["ok"] and replay["replay"] and replay["successor_task_id"] == answer["successor_task_id"], replay


def _own_queue(data, monkeypatch) -> None:
    """A fresh live queue on ``data`` for one drive, its store created by one write outside Q: a live store exists
    before any admission, so the one-time costs of a fresh root (the kernel-lock probe, the import rename, this
    thread's first connection) are not the drive's."""
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result
    from supervisor import workers

    (data / "state").mkdir(parents=True)
    for module in (queue, workers):
        monkeypatch.setattr(module, "DRIVE_ROOT", data)
        monkeypatch.setattr(module, "PENDING", [])
        monkeypatch.setattr(module, "RUNNING", {})
    monkeypatch.setattr(queue, "QUEUE_SNAPSHOT_PATH", data / "state" / "queue_snapshot.json")
    monkeypatch.setattr(queue, "ADMISSION_RESERVATIONS", {})
    queue_publication.reset()
    _tick_armed()
    assert write_task_result(data, "warm", STATUS_SCHEDULED, description="warm")["status"] == STATUS_SCHEDULED


def _drive_restart_pending_admission(tmp_path, monkeypatch) -> None:
    """An admission while a restart is pending (``enqueue_task``'s own ``durable`` barrier, t2 §1.2 queue.py:519)."""
    from ouroboros import server_restart

    data = tmp_path / "data"
    _own_queue(data, monkeypatch)
    monkeypatch.setattr(server_restart, "agent_restart_pending", lambda: True)
    admitted = queue.enqueue_task({"id": "restart-audit", "type": "task", "chat_id": 0, "text": "audit", "metadata": {},
                                   "description": "audit"})
    assert not admitted.get("_admission_blocked"), admitted
    assert (data / "state" / "queue_snapshot.json").exists(), "durable before the reply"


def _drive_durable_host_admission(tmp_path, monkeypatch) -> None:
    """A host admission saved before its answer (#2799: a turn saved for Restart, the first meeting): the row is
    published between its two holds; under Q only its receipt's store write and, when that write does not land, that
    receipt's one readback (here read absent: the row is withdrawn and refused, never admitted)."""
    from supervisor import task_admission

    data = tmp_path / "data"
    _own_queue(data, monkeypatch)
    admitted = queue.enqueue_with_admission_receipt({"id": "host-audit", "type": "task", "chat_id": 0, "text": "audit",
                                                     "root_task_id": "host-audit", "metadata": {}}, durable=True)
    assert not admitted.get("_admission_blocked") and not admitted.get("_admission_uncertain"), admitted
    assert (data / "state" / "queue_snapshot.json").exists(), "saved before its receipt"
    monkeypatch.setattr(task_admission, "write_task_result", lambda *a, **k: None)  # a receipt write that lands nothing
    refused = queue.enqueue_with_admission_receipt({"id": "host-unwritten", "type": "task", "chat_id": 0, "text": "x",
                                                    "root_task_id": "host-unwritten", "metadata": {}}, durable=True)
    assert refused.get("_admission_blocked") == "scheduled_result_persist_failed", refused
    assert refused.get("_admission_never_admitted") and not any(row["id"] == "host-unwritten" for row in queue.PENDING)


def _drive_api_task(tmp_path, monkeypatch) -> None:
    from ouroboros.gateway.tasks import _enqueue_api_task_durably

    data = tmp_path / "data"
    _own_queue(data, monkeypatch)
    assert queue.reserve_task_admission("api-audit", "token-1", drive_root=data)["status"] == "reserved"
    task = {"id": "api-audit", "type": "task", "chat_id": 0, "text": "audit", "_admission_token": "token-1",
            "metadata": {}, "description": "audit"}
    admitted = _enqueue_api_task_durably(task, drive_root=data, task_id="api-audit", admission_token="token-1",
                                         result_fields={"description": "audit", "chat_id": 0, "metadata": {},
                                                        "api_admission": {"token": "token-1", "status": "accepted"},
                                                        "result": "accepted"})
    assert not admitted.get("_admission_blocked") and not admitted.get("_admission_uncertain"), admitted


def _drive_conversion(tmp_path, monkeypatch) -> None:
    """The owner's move of a queued work into a Project: placement binds off Q (``move_task_to_project``)."""
    from ouroboros.project_placement import move_task_to_project, placement_basis
    from supervisor import workers

    data = tmp_path / "data"
    _own_queue(data, monkeypatch)
    workers.PENDING.append({"id": "warm", "type": "task", "chat_id": 1, "text": "audit", "metadata": {}})
    outcome = move_task_to_project(data, "warm", "audit-room", origin={"absent": "mid_task_no_origin"},
                                   basis=placement_basis(data, "warm", "audit-room"), running=workers.RUNNING,
                                   pending=workers.PENDING, initiated_by="owner")
    assert outcome["status"] == "delivered", outcome


def _drive_tick() -> None:
    assert queue_publication.publish_queue_changes() in (True, None)


@pytest.mark.parametrize("door", ["button", "mind_event"])
def test_placement_and_neighbour_reopen_do_not_convoy_the_queue(lane, tmp_path, monkeypatch, door):
    """Pause a real placement inside the registry writer, then drive a closed neighbour's real API receipt."""
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from ouroboros import projects_registry as registry
    from ouroboros.gateway.projects import api_project_from_task
    from ouroboros.gateway.tasks import _enqueue_api_task_durably
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor import events, workers, workspace_preparation

    data = tmp_path / "data"
    _own_queue(data, monkeypatch)
    alpha = registry.create_project(data, "alpha")
    beta = registry.create_project(data, "beta")
    registry.update_project(data, "alpha", closed={"at": "2026-01-01T00:00:00Z", "by": "owner", "note": "A"})
    registry.update_project(data, "beta", closed={"at": "2026-01-01T00:00:00Z", "by": "owner", "note": "B"})
    write_task_result(data, "mover", "scheduled", chat_id=1, title="Mover")
    queue.PENDING.append({"id": "mover", "type": "task", "chat_id": 1, "text": "audit", "metadata": {}})
    assert queue.reserve_task_admission("neighbour", "request", drive_root=data)["status"] == "reserved"
    task = {"id": "neighbour", "type": "task", "chat_id": beta["chat_id"], "project_id": "beta", "text": "audit",
            "_admission_token": "request", "_project_admission": registry.project_admission_view(data, "beta"),
            "metadata": {}}
    fields = {"chat_id": beta["chat_id"], "project_id": "beta", "metadata": {}, "result": "accepted",
              "api_admission": {"token": "request", "status": "accepted"}}
    entered, unblock, reopen, activity = (threading.Event() for _ in range(4))
    real_save, real_update = registry._save, registry.update_project

    def save(root, document, *, cell=None):
        if cell is not None and cell[1] == "last_active_at" and document["projects"][cell[0]]["id"] == "alpha":
            activity.set()
            assert not queue._queue_lock._is_owned()
            entered.set()
            assert unblock.wait(8), "the test did not release the simulated writer"
        return real_save(root, document, cell=cell)

    def update(root, pid, **kwargs):
        if pid == "beta" and "closed" in kwargs:
            reopen.set()
            assert not queue._queue_lock._is_owned()
        return real_update(root, pid, **kwargs)

    monkeypatch.setattr(registry, "_save", save)
    monkeypatch.setattr(registry, "update_project", update)
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda _: None))
    generation = workspace_preparation.PreparationGeneration()
    monkeypatch.setattr(workspace_preparation, "current_generation", lambda: generation)
    ctx = SimpleNamespace(DRIVE_ROOT=data, RUNNING=workers.RUNNING, PENDING=workers.PENDING, append_jsonl=lambda *_: None)

    async def body():
        return {"task_id": "mover", "project_id": "alpha", "name": "Mover"}

    def move():
        if door == "button":
            request = SimpleNamespace(json=body, app=SimpleNamespace(state=SimpleNamespace(drive_root=data)))
            return asyncio.run(api_project_from_task(request))
        events.dispatch_event({"type": "ensure_project_scope", "task_id": "mover", "project_id": "alpha"}, ctx)
        return None

    with ThreadPoolExecutor(max_workers=2) as threads:
        a = threads.submit(move)
        try:
            assert entered.wait(3), "placement must reach the real registry writer"
            if door == "mind_event":
                assert a.result(1) is None, "worker event drain returned while Project I/O is outstanding"
            b = threads.submit(_enqueue_api_task_durably, task, drive_root=data, task_id="neighbour",
                               admission_token="request", result_fields=fields)
            assert reopen.wait(2), "neighbour committed its receipt and reached its reopen"
            assert not b.done(), "the registry writer, not the queue, still holds the neighbour's reopen"
            assert queue._queue_lock.acquire(blocking=False), "independent queue work must be able to take Q"
            try:
                assert any(row["id"] == "neighbour" for row in queue.PENDING)
            finally:
                queue._queue_lock.release()
            assert load_task_result(data, "neighbour")["api_admission"] == fields["api_admission"]
        finally:
            unblock.set()
        assert not b.result(5).get("_admission_uncertain")
        output = a.result(5)
        if door == "button":
            assert output.status_code == 200, output.body
        assert generation.wait_idle(5)
    assert activity.is_set(), "the real binding's activity stamp was attempted under the writer lock"
    assert registry.project_binding_for_task(data, "mover")["project_id"] == alpha["id"]
    assert "closed" not in registry.get_project(data, "beta")


@pytest.mark.parametrize("new_closure", [False, True])
def test_api_admission_reopens_only_the_closure_seen_before_its_receipt(lane, tmp_path, monkeypatch, new_closure):
    from ouroboros import projects_registry as registry, task_store
    from ouroboros.gateway import tasks

    data = tmp_path / "data"
    _own_queue(data, monkeypatch)
    room = registry.create_project(data, "room")
    closed = {"at": "2026-01-01T00:00:00Z", "by": "owner", "note": "Finished"}
    registry.update_project(data, "room", closed=closed)
    assert queue.reserve_task_admission("admission", "token", drive_root=data)["status"] == "reserved"
    task = {"id": "admission", "type": "task", "chat_id": room["chat_id"], "project_id": "room", "text": "new work",
            "_admission_token": "token", "_project_admission": registry.project_admission_view(data, "room")}
    fields = {"project_id": "room", "chat_id": room["chat_id"], "api_admission": {"token": "token", "status": "accepted"}}
    real_write = task_store.prepared_write

    def write(*args, **kwargs):
        stored = real_write(*args, **kwargs)
        if new_closure and stored.get("api_admission") == fields["api_admission"]:
            # After the actual commit, before write_task_result can inspect a display snapshot.
            registry.update_project(data, "room", closed=None)
            registry.update_project(data, "room", closed=closed)  # identical fields, a new closure epoch
        return stored

    monkeypatch.setattr(task_store, "prepared_write", write)
    assert not tasks._enqueue_api_task_durably(task, drive_root=data, task_id="admission",
                                                admission_token="token", result_fields=fields).get("_admission_uncertain")
    current = registry.get_project(data, "room", strict=True)
    assert current.get("closed") == (closed if new_closure else None)
    assert current.get("closures") == (2 if new_closure else 1)


@pytest.mark.parametrize(("mirror_first", "new_closure"), [(True, True), (False, False), (False, True)],
                         ids=["running-new-close", "marked-same-close", "marked-new-close"])
def test_api_receipt_in_the_dispatch_mark_window_reopens_only_its_captured_closure(
        tmp_path, monkeypatch, mirror_first, new_closure):
    from ouroboros import projects_registry as registry, task_results
    from ouroboros.gateway.tasks import _enqueue_api_task_durably
    from supervisor import task_admission, worker_assignment
    from tests.test_project_closure import CLOSED

    data = tmp_path / "data"
    _own_queue(data, monkeypatch)
    room = registry.create_project(data, "room")
    registry.update_project(data, "room", closed=CLOSED)
    assert queue.reserve_task_admission("early", "token", drive_root=data)["status"] == "reserved"
    task = {"id": "early", "type": "task", "chat_id": room["chat_id"], "project_id": room["id"], "text": "work",
            "drive_root": str(data), "_admission_token": "token", "_project_admission": registry.project_admission_view(data, "room")}
    fields = {"project_id": "room", "chat_id": room["chat_id"], "api_admission": {"token": "token", "status": "accepted"}}
    publish = queue.publish_queue_snapshot

    def barrier(reason=""):
        saved = publish(reason=reason)
        if reason == "api_task_create" and saved is True:
            [queued] = queue.PENDING
            if new_closure:
                registry.update_project(data, "room", closed=None)
                registry.update_project(data, "room", closed=CLOSED)
            assert task_admission.record_project_dispatch_possible(queued)
            marked = task_results.load_task_result(data, "early")
            assert marked["status"] == "requested" and marked["admitted_dispatch"] == "possible"
            assert "api_admission" not in marked
            if mirror_first:
                worker_assignment._mirror_assigned_running_status(queued)
                assert task_results.load_task_result(data, "early")["status"] == "running"
            assert registry.get_project(data, "room")["closed"] == CLOSED
        return saved

    monkeypatch.setattr(queue, "publish_queue_snapshot", barrier)
    admitted = _enqueue_api_task_durably(task, drive_root=data, task_id="early", admission_token="token", result_fields=fields)
    assert not admitted.get("_admission_uncertain"), admitted
    stored = task_results.load_task_result(data, "early")
    assert stored["api_admission"] == fields["api_admission"]
    assert stored["status"] == ("running" if mirror_first else "requested")
    current = registry.get_project(data, "room")
    assert current.get("closed") == (CLOSED if new_closure else None)
    assert current["closures"] == (2 if new_closure else 1)
    if not mirror_first:
        if not new_closure:  # a Close after successful admission still beats the delayed RUNNING mirror
            registry.update_project(data, "room", closed=CLOSED)
        worker_assignment._mirror_assigned_running_status(admitted)
        assert task_results.load_task_result(data, "early")["status"] == "running"
        current = registry.get_project(data, "room")
        assert current["closed"] == CLOSED and current["closures"] == 2


def _drive_schedule_tick(tmp_path, monkeypatch) -> None:
    """The real scheduler pass and its admission on a small synthetic table (#3787).

    ``_drive_tick`` only publishes queue marks; it never ran ``check_scheduled_tasks``, so the
    mixed Q+sidecar sweep (claim/receipt/GC/table-write) and the occurrence admission were absent
    from this inventory. A due independent one-shot fires once through the proven follow-up
    producer; beside it a settled run's outcome is reconciled and an aged withdrawal is collected
    — the three shapes the pass decides under Q. Setup writes the store outside Q; the pass itself
    takes Q then the table sidecar, exactly as the live supervisor's off-loop tick does. The world
    is built here, under the caller's scoped monkeypatch, so it leaks no queue global into a sibling
    drive when this runs inside the all-drives inventory.
    """
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result
    from supervisor import queue, queue_schedules as schedules
    from tests.test_schedule_followup import _ctx
    from tests.test_g1_followup_policy import ORIGIN, BINDING, DEADLINE

    tmp_path.mkdir(parents=True, exist_ok=True)
    ctx = _ctx(tmp_path)
    ctx.current_chat_id = 0
    ctx.task_metadata["resource_intent"] = {"kind": "system_repo"}
    root = ctx.drive_root
    queue.init(root)
    queue.init_queue_refs([], {}, {"value": 0})
    monkeypatch.setenv("TOTAL_BUDGET", "1000")
    write_task_result(root, ORIGIN, "running", root_task_id=ORIGIN, billing_group=BINDING, deadline_at=DEADLINE)
    world = (ctx, root, [])
    (_ctx, root, pending), _workers, _sent = _assignment_world(world, monkeypatch)
    scheduled = register(world, "independent")  # a due one-shot, run_at in the past
    write_task_result(root, "settled-run", STATUS_COMPLETED, result="done", chat_id=0)
    data = schedules.load_schedule_store(root)
    data["tasks"].extend([
        {"id": "settled-row", "name": "Settled synthetic", "timezone": "UTC", "enabled": False,
         "source": "owner", "followup_relation": {"kind": "independent", "revision": "r2"},
         "trigger": {"type": "cron", "expr": "0 0 * * *"}, "last_task_id": "settled-run",
         "task": {"type": "task", "text": "Settled", "chat_id": 0}},
        {"id": "withdrawn-old", "name": "Withdrawn synthetic", "timezone": "UTC", "enabled": False,
         "source": "owner", "followup_relation": {"kind": "independent", "revision": "r3"},
         "trigger": {"type": "once", "run_at": "2000-01-01T00:00:00Z"},
         "completed_at": "2000-01-01T00:00:01Z",
         "delete_requested_at": "2000-01-02T00:00:00Z", "delete_requested_by": "owner",
         "task": {"type": "task", "text": "Withdrawn", "chat_id": 0}},
    ])
    schedules._write_scheduled_tasks(data, root)  # setup outside Q
    _tick_armed()
    queue.check_scheduled_tasks()
    fired = [t for t in pending if (t.get("metadata") or {}).get("schedule_id") == scheduled["id"]]
    assert len(fired) == 1, "the due one-shot fires exactly once"
    rows = {r["id"]: r for r in schedules.load_schedule_store(root)["tasks"]}
    assert "withdrawn-old" not in rows, "the aged withdrawal is collected"
    assert rows["settled-row"].get("last_outcome", {}).get("task_id") == "settled-run"


def _drive_settlement(tmp_path) -> None:
    """A settled task's drive moves under Q (``task_settlement_interlock``, Phase B of ``settle_child_drive``)."""
    from ouroboros import task_custody
    from supervisor.queue_transitions import task_settlement_interlock
    from tests._child_drive_fixtures import TASK, _cancelled_with_capture, not_live

    tmp_path.mkdir(parents=True)
    data, drive, _record = _cancelled_with_capture(tmp_path)
    from ouroboros import task_source_store as tss

    tss.put_source(drive, TASK, "workspace_residual/q.json", b'{"q":1}', category="workspace_residual", source_id="q1")
    assert task_custody.settle_child_drive(data, TASK, drive, live=not_live,
                                           guard=task_settlement_interlock)["status"] == "removed"
    assert tss.get_source_bytes(data, TASK, "workspace_residual/q.json") == b'{"q":1}'


def test_drive_settlement_opens_zero_wait_write_barrier_before_move(tmp_path, monkeypatch):
    """Audit the direct barrier site as well as the ordinary inventory's read wrappers."""
    import contextlib

    from ouroboros import drive_use, store

    settlement = tmp_path / "settlement"
    data = (settlement / "data").resolve()
    layout = data / "state" / "headless_tasks"
    actual_open, actual_move = drive_use.open_store, os.replace
    steps = []

    @contextlib.contextmanager
    def open_store(root, **options):
        assert queue._queue_lock._is_owned() and root == data
        assert options == {"write": True, "wait_sec": 0, "barrier": True}
        assert store.bounded_wait(store.STORE_WAIT_SEC) == 0
        with actual_open(root, **options) as txn:
            steps.append("barrier")
            yield txn
        steps.append("released")

    def move(source, destination):
        if pathlib.Path(source).parent == layout:
            assert queue._queue_lock._is_owned() and steps == ["barrier"]
            steps.append("move")
        return actual_move(source, destination)

    monkeypatch.setattr(drive_use, "open_store", open_store)
    monkeypatch.setattr(os, "replace", move)
    _drive_settlement(settlement)
    assert steps == ["barrier", "move", "released"]


def test_quiet_schedule_pass_touches_no_files_or_store_under_q(tmp_path, monkeypatch, audited, store_seams):
    from supervisor import queue_schedules as schedules, schedule_time
    from tests.test_schedule_responsiveness import automatic_pass

    root = tmp_path / "quiet"
    _own_queue(root, monkeypatch)
    schedules._write_scheduled_tasks({"tasks": [
        {"id": str(i), "source": "owner", "timezone": "UTC", "enabled": True,
         "trigger": {"type": "once", "run_at": "2099-01-01T00:00:00Z"}} for i in range(40)]}, root)
    table = root / "state" / "scheduled_tasks.json"
    before = table.read_bytes()
    assert schedule_time.pass_due(root, 0)
    audited.clear()
    real_stat, table_stats = os.stat, []

    def stat(path, *args, **kwargs):
        if isinstance(path, (str, pathlib.Path)) and pathlib.Path(path) == table:
            table_stats.append(queue._queue_lock._is_owned())  # Python's audit hook does not report stat
        return real_stat(path, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "stat", stat)
        automatic_pass()
    assert table_stats and not any(table_stats)
    assert not audited, _STATE["samples"]
    assert table.read_bytes() == before and not queue.PENDING and not schedule_time.pass_due(root, 0)

    # Negative control: running the identical consumer inside the old outer Q really
    # exposes its file work to the hook. This is not an assertion about a function name.
    with queue._queue_lock:
        automatic_pass()
    assert any(event == "open" for _site, event in audited), _STATE["samples"]


# ---- the laws --------------------------------------------------------------------------------------------------------

def _unnamed_or_gone(seen: Set[Site]) -> Dict[str, list]:
    return {key: rows for key, rows in (("unnamed", sorted(seen - set(ALLOWED))), ("gone", sorted(set(ALLOWED) - seen)))
            if rows}


def test_no_io_under_q_beyond_the_named_inventory(lane, tmp_path, monkeypatch, audited, store_seams):
    """Every drive, one process: what touched the disk or the store while Q was owned is exactly the inventory.
    The controller identity is read once per process (``review_operation.controller_identity``: a ``ps`` on macOS,
    procfs on Linux) and here before the drives, as a live server has read it long before its first admission."""
    from ouroboros.review_operation import controller_identity

    controller_identity()
    _tick_armed()
    _drive_owner_wait(lane)
    _drive_owner_turn(lane)
    _drive_presence(lane, monkeypatch)
    _drive_tick()
    with monkeypatch.context() as scoped:
        _drive_continue(tmp_path / "continue", scoped)
    with monkeypatch.context() as scoped:
        _drive_api_task(tmp_path / "api", scoped)
    _drive_settlement(tmp_path / "settlement")
    with monkeypatch.context() as scoped:
        _drive_restart_pending_admission(tmp_path / "restart", scoped)
    with monkeypatch.context() as scoped:
        _drive_durable_host_admission(tmp_path / "host", scoped)
    with monkeypatch.context() as scoped:
        _drive_exact_pause_and_wake(tmp_path / "sleep", scoped)
    with monkeypatch.context() as scoped:
        _drive_park_and_manual_publication(tmp_path / "manual", scoped)
    with monkeypatch.context() as scoped:
        _drive_conversion(tmp_path / "conversion", scoped)
    with monkeypatch.context() as scoped:
        _drive_schedule_tick(tmp_path / "schedule", scoped)
    drift = _unnamed_or_gone(set(audited))
    for key in drift.get("unnamed", []):
        sample, stack = _STATE["samples"].get(key, ("", ""))
        print(f"I/O under Q: {key} {sample}\n{stack}")  # the failure names the path and the stack too
    assert not drift, drift


def test_a_main_follow_up_reaches_its_owner_turn_with_no_io_under_q(main, audited, store_seams):
    """Main's follow-up through the real intake: Q spans the row judged and its fences only; the mailbox reads, the
    mail lock's wait and the append run outside it, so the drive adds no site to the inventory."""
    from tests._main_followup import _delivered, _say, _turns

    _tick_armed()
    _say(main.bridge, main.ctx, "Send it to our chat", "cm-audit-first")
    (turn,) = _turns()
    _STATE["seen"].clear()  # the first turn's admission is _drive_owner_turn's; this drive is the follow-up
    _say(main.bridge, main.ctx, "This chat", "cm-audit-second")
    assert [ack["target"] for ack in _delivered(main.bridge, "cm-audit-second")] == [turn["task"]["id"]]
    unnamed = sorted(set(audited) - set(ALLOWED))
    for key in unnamed:
        sample, stack = _STATE["samples"].get(key, ("", ""))
        print(f"I/O under Q: {key} {sample}\n{stack}")
    assert not unnamed, unnamed


def test_the_hook_sees_io_under_q_and_names_the_site(audited):
    """Both directions of the guard itself: a write under Q is recorded against the function that took Q; the same
    write outside Q is not; a module's own import is not the class."""
    target = pathlib.Path(os.environ["OUROBOROS_DATA_DIR"]) / "audit-probe.txt"
    target.parent.mkdir(parents=True, exist_ok=True)

    def writes_under_q():
        with queue._queue_lock:
            target.write_text("under q", encoding="utf-8")
            os.rename(target, target.with_suffix(".moved"))
            import json  # noqa: F401 -- an import under Q is not the class
    writes_under_q()
    target.with_suffix(".moved").write_text("outside q", encoding="utf-8")
    seen = set(audited)
    assert ("tests/test_queue_lock_io_inventory.py in writes_under_q", "open") in seen
    assert ("tests/test_queue_lock_io_inventory.py in writes_under_q", "os.rename") in seen
    assert not any(site.startswith("tests/test_queue_lock_io_inventory.py in test_") for site, _event in seen)
    assert _unnamed_or_gone({("x in y", "open")}) == {"unnamed": [("x in y", "open")], "gone": sorted(ALLOWED)}


def test_a_store_transaction_under_q_is_seen_through_its_seam(audited, store_seams):
    """SQLite I/O raises no audit event once a thread is connected: the seam records the transaction instead."""
    from ouroboros.task_results import STATUS_SCHEDULED, load_task_result, write_task_result

    root = pathlib.Path(os.environ["OUROBOROS_DATA_DIR"]) / "seam-probe"
    write_task_result(root, "outside", STATUS_SCHEDULED, description="outside q")  # the store exists, this thread connected

    def writes_under_q():
        with queue._queue_lock:
            write_task_result(root, "under", STATUS_SCHEDULED, description="under q")
            assert load_task_result(root, "under")["description"] == "under q"
    writes_under_q()
    seen = set(audited)
    assert ("tests/test_queue_lock_io_inventory.py in writes_under_q", "store.write") in seen
    assert ("tests/test_queue_lock_io_inventory.py in writes_under_q", "store.read") in seen
    assert not any(site.startswith("tests/test_queue_lock_io_inventory.py in test_") for site, _event in seen)


def test_binding_projection_cache_hit_is_not_store_io(tmp_path, audited, store_seams):
    from ouroboros import store_bindings
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result

    root = tmp_path / "bindings-seam"
    write_task_result(root, "warm", STATUS_SCHEDULED, description="published store")
    current = store_bindings.projection(root)  # warm map and connection, outside Q

    def prepared_read():
        with queue.bindings_before_q(root), queue._queue_lock:
            assert store_bindings.projection(root) is current
            assert store_bindings.slim_rows(root, ["warm"]) == {}
            assert store_bindings.project_activity(root, ("unbound",)) == (set(), True)
            assert store_bindings.select_bindings(root, task_ids=["warm"]).task("warm") == (False, None)

    def ordinary_read():
        with queue._queue_lock:
            assert store_bindings.projection(root) is current  # same map, but rechecks SQLite revision
            assert store_bindings.slim_rows(root, ["warm"]) == {}
            assert store_bindings.project_activity(root, ("unbound",)) == (set(), True)
            assert store_bindings.select_bindings(root, task_ids=["warm"]).task("warm") == (False, None)

    prepared_read()
    ordinary_read()
    for event in ("store.read:bindings_projection", "store.read:binding_selection", "store.read:binding_keys"):
        assert ("tests/test_queue_lock_io_inventory.py in prepared_read", event) not in audited
        assert ("tests/test_queue_lock_io_inventory.py in ordinary_read", event) in audited


def test_every_row_names_a_reason():
    events = _EVENTS | {"os.rename:queue_snapshot.json"} | {event for _module, _attr, event in _STORE_SEAMS}
    for site, why in ALLOWED.items():
        assert site[1] in events and " in " in site[0] and why, site


def _drive_exact_pause_and_wake(tmp_path, monkeypatch):
    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_model_sleep import _cold_park, _mail, _result
    from supervisor.sleep_wake import wake_ready_sleepers

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    _tick_armed()
    _result(tmp_path, "peer")
    _cold_park(tmp_path, monkeypatch, workers, senders=["peer"], barrier=q.publish_queue_snapshot)
    _mail(tmp_path, "sleeper", "ready", sender="peer")
    assert wake_ready_sleepers(q)[0]["ok"]


def _drive_park_and_manual_publication(root, monkeypatch):
    """Drive the same worker park and real synchronous Resume on a healthy empty pool."""
    from ouroboros import budget_pause
    from ouroboros.control_actor import owner_door
    from supervisor import events_budget
    from tests._budget_pause_exact_helpers import _install_queue, _pause

    q, state, workers = _install_queue(root, monkeypatch)
    tid = "audit-park"
    _, _, pause = _pause(root, monkeypatch, task_id=tid)
    budget_pause.end_dispatch_fence(tid)
    workers.RUNNING[tid] = {"task": {"id": tid, "type": "task", "root_task_id": tid}, "attempt": 1}
    # Warm the real ledger as the server has, without replacing the trade-off at the Resume site.
    assert state.budget_remaining(q.load_state(), strict=True) > 0
    _tick_armed()
    queue_publication.start_queue_writer()
    try:
        events_budget.install_exact_budget_pause(workers, tid, budget_pause.exact_pause_marker(pause)["checkpoint"])
        queue_publication.publish_queue_changes()
        assert queue_publication.drain_writer() and budget_pause.budget_pause_row(root, tid)["state"] == "paused"
        with owner_door("api_task_resume"):
            answer = q.resume_budget_paused_task(tid)
        assert answer["ok"], answer
        grant = budget_pause.budget_pause_row(root, tid)
        assert grant["state"] == budget_pause.STATE_RESUME_GRANTED and grant["grant"]["grant_id"] == answer["grant_id"]
        assert not workers.WORKERS
    finally:
        queue_publication.stop_queue_writer()
