"""The real kill path, end to end: a live split-drive worker, killed and settled.

Split out of ``tests/test_cancel_intents_phase_a.py`` by theme: the agent-tool cancel
kills a live worker and settles with honest cost, a child that finishes first keeps its
completed result, and the owed answer is registered before the intent settles.
"""

from __future__ import annotations
import json
import os
import subprocess
import sys
import threading
import types
import pytest
from ouroboros import cancel_intents as ci
from ouroboros.task_results import (
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_RUNNING,
    load_task_result,
    write_task_result,
)

from tests._cancel_intents_shared import (
    _CaptureQueue, _LiveProc, _live_split_drive_task, _seed_llm_response, settled_off_loop, stub_worker_retirement,
)
from tests._cancel_intents_shared import (  # noqa: F401  (autouse fixture applies on import)
    _reap_spawned_live_procs,
)

from tests._cancel_intents_shared import qenv as _qenv

# The fixture is requested by name as a test parameter, so it is re-bound through a
# module attribute: a direct import of a name that reappears as a parameter is an F811
# redefinition under the CI ruff gate.
qenv = _qenv


def test_e2e_tool_cancel_kills_live_worker_and_settles_with_cost(qenv, monkeypatch):
    """tool cancel → durable intent → custody kills a LIVE worker process →
    post-kill copy runs → settled cancelled result with reconstructed cost and
    salvage → intent settled → typed task_done."""
    from ouroboros.task_custody import settle_child_drive
    from ouroboros.tools.join_ledger import _cancel_task

    stub_worker_retirement(qenv.q, qenv.workers, monkeypatch)
    task_id = "e2e-cancel"
    task, child_drive, proc = _live_split_drive_task(qenv, task_id)
    write_task_result(qenv.drive, "parent-e2e", STATUS_COMPLETED)
    write_task_result(qenv.drive, task_id, STATUS_RUNNING, result="working",
                      parent_task_id="parent-e2e", root_task_id="parent-e2e",
                      delegation_role="subagent")
    write_task_result(child_drive, task_id, STATUS_RUNNING, result="child mirror")
    _seed_llm_response(child_drive, task_id, "the partial answer so far")

    done_events: list = []
    monkeypatch.setattr(
        qenv.q, "_emit_cancel_task_done",
        lambda t, tid, cost_fields=None, status="cancelled": done_events.append(
            {"task_id": tid, "status": status, **(cost_fields or {})},
        ),
    )

    # Ingress through the TOOL (the one request_cancel seam).
    ctx = types.SimpleNamespace(
        task_depth=0, pending_events=[], event_queue=_CaptureQueue(),
        drive_root=qenv.drive, task_id="parent-e2e",
        task_metadata={"root_task_id": "parent-e2e"},
        is_direct_chat=False, is_workspace_mode=lambda: False,
    )
    assert "Cancel requested" in _cancel_task(ctx, task_id, reason="no longer needed")
    assert ci.active_intent(qenv.drive, task_id) is not None
    assert load_task_result(qenv.drive, task_id)["status"] == STATUS_RUNNING

    outcome = qenv.q.drive_cancel_intent_scope(task_id)

    assert outcome == qenv.tl.CANCEL_CANCELLED
    assert not proc.is_alive(), "custody must actually kill the live worker"
    stored = load_task_result(qenv.drive, task_id)
    assert stored["status"] == STATUS_CANCELLED
    assert "the partial answer so far" in stored["result"]  # salvage in the result
    assert stored["parent_decision"] == "cancelled"          # stamped at OUTCOME
    assert stored.get("cost_accounting_status") == "available"  # reconstructed
    assert ci.active_intent(qenv.drive, task_id) is None
    assert qenv.q.owns_live_queue(qenv.drive) and not qenv.workers.WORKERS
    retained = settle_child_drive(qenv.drive, task_id, child_drive, live=lambda _: False)
    assert retained["status"] == "retained" and retained["reason"] == "call_inventory_pending", retained
    assert child_drive.is_dir()
    # task_done carries the reconstructed accounting — never a fabricated final $0
    # (an empty ledger reconstructs to a CONFIRMED zero, which is fine).
    (done,) = done_events
    assert done["status"] == STATUS_CANCELLED
    assert done["cost_accounting_status"] == "available"
    from ouroboros.headless import retry_child_task_refs

    promoted = retry_child_task_refs(qenv.drive, child_drive, task_id)
    assert not promoted["child_ref_promotion"]["pending_refs"], promoted["child_ref_promotion"]
    assert settled_off_loop(qenv.drive, task_id, child_drive), "background retention releases the cancelled drive"


@pytest.mark.skipif(os.name == "nt", reason="native task marker and detached POSIX session")
def test_cancel_keeps_a_split_drive_until_its_detached_marked_process_exits(qenv, monkeypatch):
    from ouroboros import process_scope, task_custody
    from tests._launch_stop_shared import _marker_child

    task_id = "cancel-detached-marker"
    _task, drive, worker = _live_split_drive_task(qenv, task_id)
    write_task_result(qenv.drive, "parent-e2e", STATUS_COMPLETED)
    write_task_result(qenv.drive, task_id, STATUS_RUNNING, parent_task_id="parent-e2e",
                      root_task_id="parent-e2e", delegation_role="subagent", child_drive_root=str(drive))
    write_task_result(drive, task_id, STATUS_RUNNING)
    (drive / "still-in-use").write_bytes(b"own data")
    monkeypatch.setattr(qenv.q, "_emit_cancel_task_done", lambda *_a, **_kw: None)
    retire = stub_worker_retirement(qenv.q, qenv.workers, monkeypatch)
    slots = []
    monkeypatch.setattr(qenv.workers, "respawn_worker",
                        lambda wid, *, expected_worker: slots.append((wid, expected_worker)))

    cleanup_claimed, release = threading.Event(), threading.Event()
    original = process_scope.end_scope
    children = []
    try:
        detached = _marker_child(qenv.drive, task_id)
        children.append(detached)
        unrelated = _marker_child(qenv.drive, "independent-neighbor")
        children.append(unrelated)
        marker = process_scope.task_scope_record(qenv.drive, task_id)["marker"]
        assert os.getpgid(detached.pid) == detached.pid != worker.pid

        def settle_scope(**kwargs):
            if marker in kwargs.get("markers", ()):
                cleanup_claimed.set()
                assert release.wait(15)
            return original(**kwargs)

        monkeypatch.setattr(process_scope, "end_scope", settle_scope)
        ci.request_cancel(qenv.drive, task_id, reason="end test task")
        assert qenv.tl.cancel_task_custody(task_id) == qenv.tl.CANCEL_CANCELLED
        assert not worker.is_alive() and cleanup_claimed.wait(10)
        assert detached.poll() is None and unrelated.poll() is None
        outcome = task_custody.settle_child_drive(qenv.drive, task_id, drive, live=lambda _: False)
        assert outcome["reason"] == "related_work_active", outcome  # the queue still names the captured slot
        [(wid, slot)] = slots
        assert retire(wid, expected_worker=slot)  # only the exited fixture slot loses its queue claim
        outcome = task_custody.settle_child_drive(qenv.drive, task_id, drive, live=lambda _: False)
        assert outcome["reason"] == "task_process_exit_unconfirmed" and (drive / "still-in-use").is_file(), outcome

        release.set()
        process_scope.wait_for_cleanups()
        detached.wait(timeout=10)
        scope = load_task_result(qenv.drive, task_id)["process_scope"]
        assert detached.pid in scope["ended"] and scope["settled"]
        assert unrelated.poll() is None, "an independent process with another task marker is not a target"
        assert settled_off_loop(qenv.drive, task_id, drive)
    finally:
        release.set()
        for child in children:  # exact test-owned process handles, never a host sweep
            if child.poll() is None:
                child.kill()
            child.wait(timeout=10)
        process_scope.wait_for_cleanups()


def test_e2e_child_finishing_before_the_kill_keeps_its_completed_result(qenv, monkeypatch):
    """The race the incident erased: the child wrote its COMPLETED result on the
    split child drive before the kill — custody copies it back, publishes it,
    and the completed payload + artifacts + cost survive."""
    task_id = "e2e-race"
    task, child_drive, proc = _live_split_drive_task(qenv, task_id)
    write_task_result(qenv.drive, task_id, STATUS_RUNNING, result="working",
                      parent_task_id="parent-e2e", root_task_id="parent-e2e",
                      delegation_role="subagent")
    write_task_result(
        child_drive, task_id, STATUS_COMPLETED,
        result="the finished child answer",
        final_answer="the finished child answer",
        trace_summary="did the work",
        cost_usd=0.42, cost_final=True, cost_accounting_status="available",
    )

    done_events: list = []
    monkeypatch.setattr(
        qenv.q, "_emit_cancel_task_done",
        lambda t, tid, cost_fields=None, status="cancelled": done_events.append(
            {"task_id": tid, "status": status, **(cost_fields or {})},
        ),
    )
    ci.request_cancel(qenv.drive, task_id, reason="late cancel", requested_by="parent-e2e")

    outcome = qenv.tl.cancel_task_custody(task_id)

    assert outcome == qenv.tl.CANCEL_ALREADY_SETTLED
    assert not proc.is_alive()
    stored = load_task_result(qenv.drive, task_id)
    assert stored["status"] == STATUS_COMPLETED
    assert stored["result"] == "the finished child answer"
    assert stored["final_answer"] == "the finished child answer"
    # ABI-3 fix-round-2: persisted and relayed under the honest name only
    # (the child writer above used the legacy kwarg — honored, then stripped).
    assert stored["accounted_upper_bound_usd"] == 0.42
    assert "cost_usd" not in stored
    # Completion wins WITHOUT a parent_decision overwrite of the kept result.
    assert "parent_decision" not in stored
    assert ci.active_intent(qenv.drive, task_id) is None
    (done,) = done_events
    assert done["status"] == STATUS_COMPLETED
    assert done["accounted_upper_bound_usd"] == 0.42
    assert "cost_usd" not in done

def test_kill_path_registers_the_owed_answer_before_the_intent_settles(qenv, monkeypatch):
    """GR2-4 crash order: the owner's terminal answer is durably OWED before the
    intent settles — a crash between the two replays instead of losing both the
    watchdog trigger and the answer."""
    from supervisor import terminal_delivery as td

    order: list = []
    real_register = td.register_pending_delivery
    monkeypatch.setattr(
        "supervisor.terminal_delivery.register_pending_delivery",
        lambda root, evt: order.append(("owed", str(evt.get("task_id") or ""))) or real_register(root, evt),
    )
    real_settle = ci.settle_intent
    monkeypatch.setattr(
        "ouroboros.cancel_intents.settle_intent",
        lambda root, tid, **kw: order.append(("settle", tid)) or real_settle(root, tid, **kw),
    )
    monkeypatch.setattr(qenv.q, "_emit_cancel_task_done", lambda *_a, **_kw: None)

    task_id = "owed-order"
    task = {"id": task_id, "chat_id": 9}
    proc = _LiveProc()
    qenv.workers.WORKERS[0] = types.SimpleNamespace(
        wid=0, proc=proc, busy_task_id=task_id, reaping=False,
    )
    qenv.q.RUNNING[task_id] = {"task": task, "worker_id": 0}
    write_task_result(qenv.drive, task_id, STATUS_RUNNING, result="working", chat_id=9)
    _seed_llm_response(qenv.drive, task_id, "the salvaged partial answer")
    ci.request_cancel(qenv.drive, task_id, reason="stop")

    try:
        assert qenv.tl.cancel_task_custody(task_id) == qenv.tl.CANCEL_CANCELLED
    finally:
        proc.terminate()

    owed_at = order.index(("owed", task_id))
    settle_at = order.index(("settle", task_id))
    assert owed_at < settle_at, f"owed must precede the settle: {order}"
    owed_rows = td.pending_deliveries(qenv.drive)
    assert any(row.get("task_id") == task_id for row in owed_rows), (
        "the durable outbox holds the answer until a send confirms"
    )


@pytest.mark.skipif(os.name == "nt", reason="POSIX worker tree and inherited pipe witness")
def test_e2e_cancel_of_inflight_run_command_child_never_reads_as_tool_failure(
    qenv, monkeypatch, tmp_path,
):
    """T7 / Q2-2=A EXECUTED-path pin (triad round 1, G-B2): custody cancels a
    worker whose REAL in-flight run_command child (a live grandchild process)
    dies WITH the worker via kill_pid_tree, and the stored verdict's execution
    axis is ``cancelled`` — never a red ``tool_failure`` derived from the -9
    the child would have rendered. This executes the claim the outcomes-level
    pin (tests/test_observability_outcomes_v2.py) previously argued from code
    reading; while it stays green, the narrow active-cancel-intent classifier
    filter of Q2-2=A remains deliberately unimplemented.
    """
    import time

    from ouroboros.outcomes import normalize_outcome_axes

    task_id = "e2e-cancel-tree"
    ready = tmp_path / "child.ready"
    # Only the grandchild writes readiness. It holds the worker's stdout until exit and inherits a
    # private stdin lease: closing our end after a failure frees the child, without addressing any PID.
    tree = _LiveProc.__new__(_LiveProc)
    child = ("import pathlib, select, sys; pathlib.Path(sys.argv[1]).touch(); "
             "select.select([sys.stdin], [], [], 120); print('grandchild exited without cancellation', flush=True)")
    reader, lease = os.pipe()
    parent = None
    try:
        with os.fdopen(reader, "rb", buffering=0) as inherited:
            parent = tree._proc = subprocess.Popen([
                sys.executable, "-c", "import subprocess, sys; subprocess.run(sys.argv[1:])",
                sys.executable, "-c", child, str(ready),
            ], stdin=inherited, stdout=subprocess.PIPE)
        tree.pid = parent.pid
        deadline = time.monotonic() + 10
        while not ready.exists():
            assert time.monotonic() < deadline and parent.poll() is None, "grandchild did not start"
            time.sleep(0.02)
        assert parent.poll() is None and time.monotonic() < deadline
        qenv.workers.WORKERS[0] = types.SimpleNamespace(wid=0, proc=tree, busy_task_id=task_id, reaping=False)
        qenv.q.RUNNING[task_id] = {"task": {"id": task_id, "chat_id": 1}, "worker_id": 0}
        write_task_result(qenv.drive, task_id, STATUS_RUNNING, result="working")
        monkeypatch.setattr(qenv.q, "_emit_cancel_task_done", lambda *a, **kw: None)
        ci.request_cancel(qenv.drive, task_id, reason="operator stop")
        outcome = qenv.tl.cancel_task_custody(task_id)

        assert outcome == qenv.tl.CANCEL_CANCELLED
        assert not tree.is_alive(), "custody must kill the live worker"
        out, _ = parent.communicate(timeout=5)  # EOF while the lease is held: killing only the worker cannot pass
        assert out == b"", "the grandchild escaped cancellation and ended on its own"

        stored = load_task_result(qenv.drive, task_id)
        assert stored["status"] == STATUS_CANCELLED
        axes = normalize_outcome_axes(stored)
        assert axes["execution"]["status"] == "cancelled"
        assert "tool_failure" not in json.dumps(stored)
        assert ci.active_intent(qenv.drive, task_id) is None
    finally:
        os.close(lease)
        if parent is not None:
            if parent.poll() is None:
                parent.kill()  # the test's own waitable child, not a number read from a file
            parent.communicate(timeout=10)
