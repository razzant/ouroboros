"""Fixtures, stubs and live-process scaffolding shared by the cancel-intent suites.

Split out of ``tests/test_cancel_intents_phase_a.py`` when that module was divided by
theme; every definition is verbatim (tip bytes), so each sibling suite keeps the exact
semantics it was written against. ``_reap_spawned_live_procs`` is autouse, so importing
it into a test module re-applies it there — every module that spawns a ``_LiveProc``
must import it. ``_write_root_retry_pair`` joined the shared set on the v7next tip: the
upstream retry-race hardening reads it from both the mint suite and the custody suite.
"""

from __future__ import annotations
import os
import pathlib
import subprocess
import sys
import types
import pytest
from ouroboros.task_results import (
    write_task_result,
)


def settled_off_loop(drive, task_id: str, child) -> bool:
    """TZ-1 A: the cancel path deletes no execution drive. It stays for the off-loop settlement
    (``task_custody.settle_child_drive``, a cancelled subagent's at once), which removes it only
    with its custody proven; True when the drive was kept and that settlement then removed it."""
    from ouroboros.task_custody import settle_child_drive

    return child.is_dir() and settle_child_drive(drive, task_id, child, live=lambda _task: False)["status"] == "removed" \
        and not child.exists()


def stub_worker_retirement(queue, workers, monkeypatch):
    """Model the respawn boundary without launching a replacement worker in this test."""
    monkeypatch.setattr(queue, "INITIALIZED", True)
    monkeypatch.setattr(queue, "OWNER_PID", os.getpid())

    def retire(wid, *, expected_worker):
        with queue._queue_lock:
            if (workers.WORKERS.get(wid) is not expected_worker or expected_worker.proc.is_alive() is not False
                    or any(meta.get("worker_id") == wid for meta in queue.RUNNING.values())):
                return False
            del workers.WORKERS[wid]
            return True

    monkeypatch.setattr(workers, "respawn_worker", retire)
    return retire


def _write_root_retry_pair(tmp_path, old_id: str, new_id: str, *, new_status="scheduled"):
    write_task_result(
        tmp_path,
        old_id,
        "interrupted",
        root_task_id=old_id,
        delegation_role="root",
        superseded_by=new_id,
        retry_task_id=new_id,
    )
    write_task_result(
        tmp_path,
        new_id,
        new_status,
        root_task_id=old_id,
        parent_task_id="",
        delegation_role="root",
        supersedes_task_id=old_id,
        original_task_id=old_id,
        timeout_retry_from=old_id,
    )

@pytest.fixture()
def qenv(tmp_path, monkeypatch):
    import supervisor.queue as q
    from supervisor import task_lifecycle, workers

    monkeypatch.setattr(q, "DRIVE_ROOT", tmp_path)
    # A Stop miss also consults the saved queue and its restore handoff.
    monkeypatch.setattr(q, "QUEUE_SNAPSHOT_PATH", tmp_path / "state" / "queue_snapshot.json")
    monkeypatch.setattr(q, "QUEUE_PUBLICATION", None)
    monkeypatch.setattr(q, "PRIOR_DIRECT_ROOTS", {})
    monkeypatch.setattr(q, "PENDING", [])
    monkeypatch.setattr(q, "RUNNING", {}, raising=False)
    monkeypatch.setattr(workers, "WORKERS", {}, raising=False)
    monkeypatch.setattr(workers, "respawn_worker", lambda wid, **_kwargs: None, raising=False)
    monkeypatch.setattr(q, "persist_queue_snapshot", lambda reason="": None)
    monkeypatch.setattr(task_lifecycle, "CANCELLED_ROOT_FENCES", {}, raising=False)
    monkeypatch.setattr(task_lifecycle, "_ACTIVE_CASCADE_FENCES", {}, raising=False)
    return types.SimpleNamespace(q=q, tl=task_lifecycle, workers=workers, drive=tmp_path)

class _DeliveryMembership:
    """The delivery membership the real bus exposes (INTERFACES I1): every ``send_message``
    put with a delivery id is outstanding from the put until the consumer released it
    (``release_delivery``, the handler's ``finally``); ``put_unless_outstanding`` admits a
    replay copy only when no copy of that id is outstanding. Tests release explicitly."""

    def _count(self, evt) -> None:
        did = str(evt.get("delivery_id") or "") if isinstance(evt, dict) else ""
        if did and evt.get("type") == "send_message":
            self.outstanding[did] = self.outstanding.get(did, 0) + 1

    def put_unless_outstanding(self, evt) -> bool:
        did = str(evt.get("delivery_id") or "") if isinstance(evt, dict) else ""
        if did and self.outstanding.get(did):
            return False
        self.put(evt)
        return True

    def release_delivery(self, did) -> None:
        did = str(did or "")
        if self.outstanding.get(did):
            self.outstanding[did] -= 1
            if not self.outstanding[did]:
                del self.outstanding[did]

    def delivery_outstanding(self, did) -> bool:
        return bool(self.outstanding.get(str(did or "")))

    def release_all(self) -> None:
        self.outstanding.clear()


class _CaptureQueue(_DeliveryMembership):
    def __init__(self):
        self.events = []
        self.outstanding: dict = {}

    def put(self, evt):
        self.events.append(evt)
        self._count(evt)


class DeliveryBus(_DeliveryMembership, __import__("queue").Queue):
    """A real FIFO (``get_nowait`` drains) with the same delivery membership."""

    def __init__(self):
        super().__init__()
        self.outstanding: dict = {}

    def put(self, item, block=True, timeout=None):
        super().put(item, block, timeout)
        self._count(item)


def local_answer_host(root, monkeypatch):
    """Use the native sender and chat store with an isolated local bridge and an in-memory FIFO."""
    from collections import deque

    from ouroboros.utils import append_jsonl
    from supervisor import events_chat_delivery as sender, message_bus as bus

    queue, bridge, sent = DeliveryBus(), bus.LocalChatBridge({}), []
    bridge._broadcast_fn = sent.append
    monkeypatch.setattr("supervisor.workers.get_event_q", lambda *, create=True: queue)
    monkeypatch.setattr(bus, "DATA_DIR", root)
    monkeypatch.setattr(bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(bus, "load_state", lambda: {"session_id": "qualification", "owner_id": 7})
    monkeypatch.setattr(bus, "publish_event", lambda *_a, **_k: None)
    monkeypatch.setattr(sender, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    monkeypatch.setattr(sender, "_DEFERRED_DELIVERIES", set())
    return types.SimpleNamespace(DRIVE_ROOT=root, RUNNING={}, EVENT_Q=queue,
                                 append_jsonl=append_jsonl, send_with_budget=bus.send_with_budget), sent


class _LiveProc:
    """A REAL OS process behind the worker-proc surface custody expects.

    Each test owns its sleeper, so it runs in the xdist pass and marks nothing (an owned
    child is parallel-safe, CHECKLISTS Self-Check 18); every spawn is registered so the
    autouse reaper below terminates AND waits it even when the test fails before its own
    kill path runs — a leaked 120s sleeper must never outlive its test (GR2-10).
    """

    _SPAWNED: list = []

    def __init__(self):
        self._proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(120)"],
        )
        self.pid = self._proc.pid
        _LiveProc._SPAWNED.append(self._proc)

    def is_alive(self) -> bool:
        return self._proc.poll() is None

    @property
    def exitcode(self):
        """Mirror `multiprocessing.Process.exitcode`: None while alive, the code (negative signal) after.

        The pool's birth-gated death proof reads it, as real worker processes always have it.
        """
        return self._proc.poll()

    @property
    def sentinel(self):
        """Mirror `multiprocessing.Process.sentinel` on Windows: the starter's own handle, by which a stop proves the root."""
        return getattr(self._proc, "_handle", None)

    def join(self, timeout=None):
        try:
            self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass

    def terminate(self):
        self._proc.terminate()

    def kill(self):
        self._proc.kill()

@pytest.fixture(autouse=True)
def _reap_spawned_live_procs():
    """Terminate AND reap (wait) every _LiveProc spawned by a test (GR2-10)."""
    yield
    while _LiveProc._SPAWNED:
        proc = _LiveProc._SPAWNED.pop()
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            # poll() already reaped an exited child; nothing more owed.
        except Exception:
            pass

def _seed_llm_response(drive: pathlib.Path, task_id: str, text: str) -> None:
    from ouroboros import observability

    blob = observability.write_blob(drive, {"message": {"content": text}})
    observability.write_call_manifest(
        drive, task_id=task_id, call_id="llm_0001_response",
        manifest={"full_payload_ref": blob},
    )

def _live_split_drive_task(qenv, task_id: str) -> tuple[dict, pathlib.Path, _LiveProc]:
    from ouroboros.headless import HEADLESS_TASKS_DIR

    child_drive = qenv.drive / HEADLESS_TASKS_DIR / task_id / "data"
    child_drive.mkdir(parents=True)
    task = {
        "id": task_id,
        "chat_id": 5,
        "delegation_role": "subagent",
        "parent_task_id": "parent-e2e",
        "root_task_id": "parent-e2e",
        "child_drive_root": str(child_drive),
    }
    proc = _LiveProc()
    worker = types.SimpleNamespace(wid=0, proc=proc, busy_task_id=task_id, reaping=False)
    qenv.workers.WORKERS[0] = worker
    qenv.q.RUNNING[task_id] = {"task": task, "worker_id": 0}
    return task, child_drive, proc
