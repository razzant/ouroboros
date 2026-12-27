"""Explicit fake process readiness for assignment consumers, one free fake worker that keeps what it is sent, and a
parked fake worker's command reader (no product fallbacks)."""

import copy
import queue
from types import SimpleNamespace


def affirm_ready(worker):
    if not hasattr(worker, "proc"):
        # Above every platform's PID ceiling: a stray tree kill can never reach a real process.
        worker.proc = SimpleNamespace(pid=2147483200 + worker.wid, is_alive=lambda: True)
    worker.process_birth = "test-birth"
    worker.ready_identity = (worker.proc.pid, worker.process_birth)
    worker.reaping = getattr(worker, "reaping", False)
    worker.active_capacity = getattr(worker, "active_capacity", True)
    worker.readiness_exhausted = getattr(worker, "readiness_exhausted", False)
    worker.booting = False
    worker.retiring = False
    worker.quiescence_token = ""
    worker.quiescence_confirmed = False
    return worker


def double_tree_kill(monkeypatch, kill):
    """``kill(pid, **_)`` in place of the system call by which the real ``kill_worker_tree`` ends a worker, on either
    system: ``kill_pid_tree`` on POSIX, ``windows_end_tree`` on Windows."""
    from ouroboros import platform_layer

    monkeypatch.setattr(platform_layer, "kill_pid_tree", kill)
    monkeypatch.setattr(platform_layer, "windows_end_tree", lambda pid, _birth, _spared=(), **how: kill(pid, **how))


def fixed_pool(monkeypatch):
    """A fake pool of the slots a test installs, which never grows: no owner cap on acting tasks
    (dispatch uses every installed slot) and no new process admitted (``admissible_starts``)."""
    from supervisor import worker_pool_lifecycle

    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "")
    monkeypatch.setattr(worker_pool_lifecycle, "admissible_starts", lambda reading=None: 0)


def worker(_host, monkeypatch):
    """Slot 0 of a fake pool, free: the list it returns receives a copy of each task the pool sends it."""
    from supervisor import state, workers

    sent = []
    # These consumers finish each task on slot 0 before assigning the next one.
    # Keep demand reconciliation inside this fake pool: no new process starts.
    fixed_pool(monkeypatch)
    monkeypatch.setattr(workers, "get_event_q", lambda: SimpleNamespace(put=lambda _event: None))
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    workers.WORKERS[0] = affirm_ready(SimpleNamespace(wid=0, busy_task_id=None, reaping=False,
        in_q=SimpleNamespace(put=lambda row: sent.append(copy.deepcopy(row))
                             if row.get("type") != "worker_quiescence" else None)))
    return sent


class ParkedWorkerInbox:
    """What the real ``owner_wait.worker_owner_wait`` reads as its process's command queue: the slot's ``commands``
    (its ``in_q``) first. At the first empty poll ``arrive`` delivers what should wake the parked worker; at the next
    the worker must have asked to wake, and the pool's real grant is issued (``granted`` runs before it is read)."""

    def __init__(self, commands, task_id, meta, worker, *, arrive, granted=None, phases=None):
        self.commands, self.task_id, self.meta, self.worker = commands, task_id, meta, worker
        self.arrive, self.granted, self.arrived = arrive, granted, False
        self.phases = [] if phases is None else phases

    def get(self, timeout=None):
        from supervisor import worker_owner_wait

        if self.commands.empty():
            if not self.arrived:
                self.arrived = True
                self.arrive()
                raise queue.Empty
            assert self.meta.get("owner_wait_resume_requested"), "the arrival did not make the parked worker ask to wake"
            assert worker_owner_wait._grant_resume(self.task_id, self.meta, self.worker)
            if self.granted is not None:
                self.granted()
        command = self.commands.get_nowait()
        self.phases.append(command["phase"])
        return command
