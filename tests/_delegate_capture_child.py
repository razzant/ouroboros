"""Exercise maintenance's real addressed job with an in-process transport for barrier tests.

The native subprocess boundary has its own test. This transport lets recovery tests
control exact capture/Stop interleavings without a daemon or an unrelated history job.
``idle_maintenance_child`` is the dispatcher's other seam: stopped, for tests of other duties.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def capture_child(monkeypatch):
    from ouroboros import delegate_capture_job as job, delegate_collection as body, maintenance
    from ouroboros.tools import delegate_integration

    threads, errors = {}, []
    original, capture = job.request_or_result, delegate_integration.capture_terminal_patch_for_drive

    def with_transport(root, entry, **kwargs):
        runtime = body._RUNTIMES.get(str(root.resolve()))
        if (kwargs.get("publish") is False and entry.resource_ref.get("workspace_kind") == "directory"
                and runtime is not None and runtime.gateway_factory is not None):
            kwargs["gateway"] = runtime.gateway_factory()
        return capture(root, entry, **kwargs)

    def run(root, runtime):
        end = time.monotonic() + 15
        try:
            while job.due(root, {}, {}, True) and (runtime is None or runtime.active):
                maintenance.run_job(root, job.NAME, should_stop=lambda: runtime is not None and not runtime.active)
                if time.monotonic() >= end:
                    raise AssertionError("capture fixture did not release its result lock")
                time.sleep(.01)
        except BaseException as exc:
            errors.append(exc)

    def requested(root, entry, **kwargs):
        result = original(root, entry, **kwargs)
        if result.get("status") == "pending" and not (root in threads and threads[root].is_alive()):
            runtime = body._RUNTIMES.get(str(root.resolve()))
            thread = threads[root] = threading.Thread(target=run, args=(root, runtime))
            thread.start()
        return result

    def drain(root):
        thread = threads.pop(root, None)
        if thread is None:
            return False
        thread.join(20)
        assert not thread.is_alive()
        if errors:
            raise errors.pop(0)
        return True

    monkeypatch.setattr(maintenance.child, "request", lambda: None)
    monkeypatch.setattr(job, "request_or_result", requested)
    monkeypatch.setattr(delegate_integration, "capture_terminal_patch_for_drive", with_transport)
    yield SimpleNamespace(drain=drain, threads=threads)
    for root in list(threads):
        drain(root)
    assert not errors


def terminal(rid="run-one", text="complete answer", seq=4):
    return {"summary": {"runId": rid, "state": "succeeded", "spendUsd": 0.25,
        "spendEstimated": False, "effectiveAccess": "readonly"}, "lastSeq": seq,
        "primaryOutput": {"text": text, "bytes": len(text.encode()), "truncated": False}}


@pytest.fixture
def driven_runtime(tmp_path, monkeypatch, capture_child):
    """Keep the real driver parked while exercising its real tick and physical jobs on a controlled clock."""
    from ouroboros import delegate_collection as body

    entered = threading.Event()
    tick = body.BodyRuntime.tick

    def park(runtime):
        entered.set()
        assert runtime.stop.wait(60)

    monkeypatch.setattr(body.BodyRuntime, "tick", park)
    clock = [0.0]
    monkeypatch.setattr(body, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    class Gateway:
        def get_run(self, rid, **kwargs):
            return terminal(rid)

        def close(self):
            pass

    runtime = body.start_body_runtime(tmp_path, gateway_factory=Gateway)

    def step():
        tick(runtime)
        with runtime.lock:
            jobs = list(runtime.collections.values()) + list(runtime.reads.values())
        for job in jobs:
            job.result(timeout=30)
        if capture_child.drain(tmp_path):
            tick(runtime)  # server publishes the child's result under its fresh owner check
            for future in list(runtime.collections.values()):
                future.result(timeout=30)

    try:
        assert entered.wait(3)
        runtime._compact_wait = False  # past the first look: this engine is known to have no shared wait
        yield runtime, clock, step
    finally:
        runtime.close()
        runtime.thread.join(30)
        assert not runtime.thread.is_alive()


@pytest.fixture
def idle_maintenance_child(monkeypatch):
    """A stopped maintenance dispatcher, for a test that runs other duties through the real periodic tick.

    ``maintenance.child`` is one object per process and its state outlives the test that changed it: owed in every
    fresh worker and again by any ``request()``, stopped by a server shutdown (server.py, server_control.py). The first
    tick that finds it owed starts its dispatch thread, which reads the job facts of the test's root and, finding jobs
    due (a fresh root has four), spawns a real maintenance process against it; nothing in those tests stops or joins
    either, so which test pays for them depends on what ran before it, and on a slow host the thread outlives the
    thread-hygiene grace. A stopped child is never owed and starts nothing. Its tick, job facts and spawn are tested
    where they are the subject: tests/test_duty_inventory.py, test_maintenance_child.py, test_maintenance_discovery.py."""
    from ouroboros import maintenance

    idle = maintenance.MaintenanceChild()
    idle.stop()
    monkeypatch.setattr(maintenance, "child", idle)
    yield idle
