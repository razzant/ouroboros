"""In-process worker recovery fixtures: pool events, a fake worker, and the real crash requeue."""

from types import SimpleNamespace
from unittest.mock import MagicMock


def _queued(task_id, **extra):
    """A pending queue row; a later attempt was admitted to dispatch before."""
    return {"admitted_dispatch": "possible" if extra.get("_attempt", 1) > 1 else "none", "id": task_id, "type": "task", "chat_id": 0, "_attempt": 1, "text": task_id, **extra}


def _pool_events(workers, monkeypatch):
    """The pool's bus as the list of what was put. The death door reads it off Q (``get_event_q(create=False)``):
    no word of a dead attempt is queued or handled on it (``delivery_outstanding``)."""
    events: list = []
    bus = SimpleNamespace(put=events.append, delivery_outstanding=lambda _delivery_id: False)
    monkeypatch.setattr(workers, "_EVENT_Q_SHUTDOWN", False, raising=False)
    monkeypatch.setattr(workers, "get_event_q", lambda **_kw: bus, raising=False)
    return events


def _make_worker(wid=0, alive=False, busy_task_id="abc123", exitcode=-11):
    proc = MagicMock()
    proc.is_alive.return_value = alive
    proc.exitcode = exitcode
    proc.pid = 12345
    w = MagicMock()
    w.wid = wid
    w.proc = proc
    w.busy_task_id = busy_task_id
    # Real Worker defaults reaping=False; without this the MagicMock auto-attr is truthy
    # and the new crash-detector reaping guard would skip the worker.
    w.reaping = False
    w.readiness_exhausted = False
    w.active_capacity = True
    return w


class _WorkerJobDouble:
    """A gated Windows worker's Job as the ownership seam reads it (``platform_process_target.WorkerJob``): it settles
    on its ``settles_on``-th ``settle`` (None: never); ``settled`` is that verdict, and nothing here is native. From its
    ``unknown_on``-th read a member none could hold leaves its end ``unknowable`` for good: it never settles. ``ending``
    records that its end was asked, as ``request`` sets it; ``request`` answers ``request_error`` (a refused end)."""

    def __init__(self, settles_on=None, panic_error="", unknown_on=None, request_error=""):
        self.settles_on, self.panic_error, self.panic_deferred = settles_on, panic_error, False
        self.requests, self.panics, self.settles, self.open = 0, 0, [], True
        self.unknown_on, self.unknowable, self.ending, self.request_error = unknown_on, False, False, request_error

    @property
    def settled(self):
        return not self.open

    def request(self):
        self.requests += 1
        self.ending = True
        return self.request_error

    def settle(self, timeout):
        self.settles.append(timeout)
        self.unknowable = self.unknowable or (self.unknown_on is not None and len(self.settles) >= self.unknown_on)
        if not self.unknowable and self.settles_on is not None and len(self.settles) >= self.settles_on:
            self.open = False
        return self.settled

    def panic_request(self):
        self.panics += 1
        return self.panic_error


def _crash(queue, workers, monkeypatch, task_id):
    """The worker running ``task_id`` dies before any terminal: the live same-id crash requeue
    (``worker_health``) runs on the real queue. Doubled: the dead process, cost reconstruction and
    the slot's respawn."""
    from supervisor import worker_health

    meta = workers.RUNNING[task_id]
    wid = int(meta["worker_id"])
    dead = _make_worker(wid=wid, busy_task_id=task_id, exitcode=1)
    dead.reaping = True
    workers.WORKERS[wid] = dead
    monkeypatch.setattr(workers, "QUEUE_MAX_RETRIES", 2)  # the configurable limit, wide enough for two losses
    monkeypatch.setattr(workers, "reconstruct_task_cost", lambda *_a, **_k: {})
    worker_health._recover_crashed_task_without_terminal(dict(
        worker=dead, task_id=task_id, task=meta["task"], meta=meta, worker_id=wid, exitcode=1,
        attempt=int(meta["attempt"]), phase_generation=meta.get("phase_generation"),
        drive_root=str(workers.DRIVE_ROOT)), queue)
    workers.WORKERS.pop(wid, None)
