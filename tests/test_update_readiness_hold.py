"""The assisted resolver's readiness proof and the replacement of a child that never reported ready (#2988).

On the fixture system of ``tests/test_update_abort_retention.py``: the update doors, the pool's starts and its
lifecycle serializer are real; child processes and their ``worker_ready`` rows are simulated.
"""
from __future__ import annotations

import threading
from queue import Queue
from types import SimpleNamespace

import pytest

from tests.test_update_abort_retention import _assisted, _system


def _late_quiz_client(root, monkeypatch):
    """Publish two questions and bind the decision endpoint to a real local inbox."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway import task_decision
    from ouroboros.owner_quiz import reconcile_terminal, record_asked, record_publication
    from supervisor import message_bus, workers

    for quiz_id, question in (("q1", "Which database should the service use?"),
                              ("q2", "Should migrations run on deploy?")):
        record_asked(root, "task-1", quiz_id=quiz_id, question=question,
                     options=["Keep", "Change"], chat_id=1)
        record_publication(root, "task-1", quiz_id, 1)
    reconcile_terminal(root, "task-1")

    bridge = message_bus.LocalChatBridge()
    monkeypatch.setattr(message_bus, "DATA_DIR", root)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "s-1"})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_kw: None)
    monkeypatch.setattr(workers, "get_event_q", Queue)
    monkeypatch.setattr(task_decision, "request_drive_root", lambda _request: root)
    monkeypatch.setattr(task_decision, "_live_root_task", lambda _task_id, **_kw: (None, "task_not_live"))
    app = Starlette(routes=[Route("/api/decisions", task_decision.api_decision_answer, methods=["POST"])])
    return bridge, TestClient(app)


def _press_late_answer(client, quiz_id, request_id):
    response = client.post("/api/decisions", json={
        "request_id": request_id, "decision_id": f"quiz:task-1:{quiz_id}", "option_index": 1,
    })
    assert response.status_code == 200 and response.json()["forwarded"] is True, response.text


def _dequeued_turns(root, bridge):
    """Drain the real accepted inputs, stopping just before the direct lane door."""
    import server

    started = []
    state = {"owner_id": 1, "owner_chat_id": 1, "session_id": "s-1"}

    def update_state(fn):
        fn(state)
        return dict(state)

    ctx = SimpleNamespace(
        DRIVE_ROOT=root, PENDING=[], RUNNING={}, load_state=lambda: dict(state), update_state=update_state,
        handle_chat_direct=lambda *a, **kw: started.append((a, kw)), send_with_budget=lambda *_a, **_kw: None,
    )
    server._process_bridge_updates(bridge, 0, ctx, timeout=0)
    return started


def test_the_resolver_proof_waits_for_a_replacement_already_started_and_holds_the_window_for_any_later_one(
        tmp_path, monkeypatch):
    """#2988: the lane's spare dies before reporting ready, and the crash reaper's replacement is mid-start (its child
    runs, its slot not yet installed) when the apply flow reads its pool. The proof reads under the lifecycle
    serializer that start holds, so it waits for that child's own row instead of counting the dead spare out. From
    the proof on, while the transaction still materializes, the marker window refuses a later replacement before its
    child starts, until the update's gate reopens."""
    from ouroboros.utils import append_jsonl
    from supervisor import update_candidate, worker_chat_lane, worker_pool_lifecycle, worker_process

    started, proof_entered = threading.Event(), threading.Event()

    class Watched:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def acquire(self, *args, **kwargs):
            if started.is_set():
                proof_entered.set()
            return self.inner.acquire(*args, **kwargs)

        def __enter__(self):
            return self.acquire()

        def __exit__(self, *exc):
            self.inner.release()

    system = _system(tmp_path, monkeypatch)
    update_merge, tx, _metadata = _assisted(system, monkeypatch)
    tx["phase"] = "materializing_assisted"  # the apply flow's phase while its start proves readiness
    update_merge.write_update_tx(tx)
    unstarted = SimpleNamespace(Thread=lambda *_a, **_kw: SimpleNamespace(start=lambda: None))
    for module in (system.workers, worker_pool_lifecycle):  # the proof reads the rows itself; no watcher runs
        monkeypatch.setattr(module, "threading", unstarted)
    serializer = Watched(worker_pool_lifecycle._WORKER_LIFECYCLE_LOCK)
    monkeypatch.setattr(worker_pool_lifecycle, "_WORKER_LIFECYCLE_LOCK", serializer)
    spawn, children, reaped = worker_process.spawn_worker_process, [], []

    def spawn_spare_silently(ctx, wid, commands, events, repo, root, **told):
        children.append((wid, told))
        proc = spawn(ctx, wid, commands, events, repo, tmp_path / "unreported" if wid == 0 else root, **told)
        if len(children) == 3:  # the reaper's replacement: its slot is installed only once this returns
            started.set()
            assert proof_entered.wait(10)
        return proc

    monkeypatch.setattr(worker_process, "spawn_worker_process", spawn_spare_silently)
    clock, reaper = [0.0], []

    def sleep(seconds):
        clock[0] += seconds
        if len(reaper) == 0:  # the spare dies before its row; the crash reaper replaces it on its own thread
            spare = system.workers.WORKERS[0]
            spare.proc.terminate()
            reaper.append(threading.Thread(target=lambda: reaped.append(
                worker_pool_lifecycle.respawn_worker(0, expected_worker=spare)), name="reaper", daemon=True))
            reaper[0].start()
            assert started.wait(10)
        elif len(reaper) == 1:  # the proof found the installed replacement still importing: it reports now
            reaper.append(reaper[0].join(10))
            proc = system.workers.WORKERS[0].proc
            append_jsonl(tmp_path / "logs" / "events.jsonl", {
                "type": "worker_ready", "worker_id": 0, "pid": proc.pid,
                "process_birth": f"birth-{proc.pid}", "git_sha": "test-sha"})

    monkeypatch.setattr(update_candidate, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    try:
        proved = update_merge.ensure_assisted_resolver_ready("test-sha", timeout_sec=5)
    finally:
        proof_entered.set()
        if reaper:
            reaper[0].join(10)
    assert proved is True and reaped == [True] and len(reaper) == 2
    replacement = system.workers.WORKERS[0]
    assert children[2] == (0, {"preload_base": "test-sha"}) and replacement.proc.alive
    assert worker_chat_lane.marker_window_closed()  # the proof's hold: before #2988 this phase left it open
    replacement.proc.terminate()
    tx["phase"] = "rolling_back"  # a rollback's first write, under the same latch: the window stays shut
    update_merge.write_update_tx(tx)
    with pytest.raises(worker_pool_lifecycle.SpawnRefusedInMarkerWindow):
        worker_pool_lifecycle.respawn_worker(0, expected_worker=replacement)
    assert len(children) == 3  # refused before any child started
    assert update_merge.clear_update_tx() and system.workers.open_repo_writer_admission()  # the attempt unwound
    assert worker_pool_lifecycle.respawn_worker(0, expected_worker=replacement) and len(children) == 4


@pytest.mark.parametrize("boundary", ["apply_start", "apply_proof", "boot_proof"])
def test_update_readiness_spends_its_remaining_budget_on_the_lifecycle_lock(tmp_path, monkeypatch, boundary):
    from supervisor import update_candidate, worker_chat_lane, worker_pool_lifecycle

    system = _system(tmp_path, monkeypatch)
    _assisted(system, monkeypatch)
    real_lock = worker_pool_lifecycle._WORKER_LIFECYCLE_LOCK
    clock, attempts = [0.0], []

    class Contended:
        def acquire(self, *, timeout):
            attempts.append(timeout)
            if boundary == "apply_proof" and len(attempts) == 1:
                clock[0] = 0.25  # same deadline for startup admission and the next proof
                return real_lock.acquire(timeout=timeout)
            clock[0] += timeout
            return False

        def release(self):
            real_lock.release()

        def __enter__(self):  # the existing reentrant start, not the proof's acquisition
            return real_lock.__enter__()

        def __exit__(self, *exc):
            real_lock.__exit__(*exc)

    monkeypatch.setattr(worker_pool_lifecycle, "_WORKER_LIFECYCLE_LOCK", Contended())
    monkeypatch.setattr(update_candidate, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    if boundary == "boot_proof":
        assert update_candidate._boot_resolver_ready(1.0) is False
    else:
        assert update_candidate.ensure_assisted_resolver_ready("test-sha", timeout_sec=1.0) is False
    assert attempts == ([1.0, 0.75] if boundary == "apply_proof" else [1.0])
    assert len(system.processes) == (2 if boundary == "apply_proof" else 0)
    assert not real_lock._is_owned() and not worker_chat_lane._PROOF_HOLD[0]


def test_an_empty_boot_pool_cannot_prove_resolver_readiness(tmp_path, monkeypatch):
    from supervisor import update_candidate, worker_chat_lane

    system = _system(tmp_path, monkeypatch)
    _assisted(system, monkeypatch)
    monkeypatch.setattr(worker_chat_lane, "_PROOF_HOLD", [""])
    assert not system.workers.WORKERS
    assert not update_candidate._boot_resolver_ready(0.1)
    assert not worker_chat_lane._PROOF_HOLD[0]


def _bound(system) -> list:
    """The saved rows that belong to this Apply's cut; my human's other words are saved beside them, bound to none."""
    from supervisor import update_quiz_turn

    return [task for task in system.queue.PENDING if update_quiz_turn.WINDOW in (task.get("metadata") or {})]


@pytest.mark.parametrize("exit_from_wait", [
    "expired", "replaced", "stopped", "unknown-control", "recover-control", "recover-marker",
])
def test_boot_slot_wait_binds_only_the_verified_apply_late_answer(tmp_path, monkeypatch, exit_from_wait):
    """The bridge can already route a genuine answer while the detached finalizer awaits a project slot. Everything my
    human writes then is saved and nothing starts; only the answer proved to be this Apply's is bound to its cut."""
    from ouroboros import server_boot, server_restart
    from ouroboros.task_results import load_task_result
    from supervisor import git_ops, git_ops_updates, queue_publication, update_quiz_turn, update_recovery, worker_chat_lane
    from supervisor.worker_pool_lifecycle import WORKER_READY_CEILING_SEC

    system = _system(tmp_path, monkeypatch)
    update, tx, metadata = _assisted(system, monkeypatch)
    tx.update(attempt_id="exact-apply", resolver_submitted_id="", owner_chat_id=0)
    if exit_from_wait != "expired":
        tx["phase"] = "materializing_assisted"  # verified MERGE_HEAD, but projection has not run
    update.write_update_tx(tx)
    marker = update._update_tx_marker_path()
    merge_head = marker.with_name("MERGE_HEAD")
    merge_head.write_text(tx["target_sha"] + "\n", encoding="ascii")
    original = marker.read_bytes()
    recovering, fail_poll = exit_from_wait.startswith("recover-"), [False]

    def read_once_unavailable():
        if fail_poll[0]:
            fail_poll[0] = False
            raise OSError("saved resolver state temporarily unreadable")

    if exit_from_wait == "recover-control":
        read_control = update_recovery.assisted_owner_control
        monkeypatch.setattr(update_recovery, "assisted_owner_control",
                            lambda *a: read_once_unavailable() or read_control(*a))
    if exit_from_wait == "recover-marker":
        read_text = type(marker).read_text

        def read(path, *a, **kw):
            if path == marker:
                read_once_unavailable()
            return read_text(path, *a, **kw)

        monkeypatch.setattr(type(marker), "read_text", read)
    monkeypatch.setattr(git_ops_updates, "boot_checkout_refusal", lambda _repo: "")
    monkeypatch.setattr(update, "_observe_assisted_checkout", lambda row: ("in_progress", merge_head.read_text().strip(), []))
    monkeypatch.setattr(update, "_server_assisted_authority", None)
    monkeypatch.setattr(update, "_unrecorded_assisted_hold", None)
    monkeypatch.setattr(server_restart, "_AGENT_RESTART", {})
    monkeypatch.setattr(system.workers, "_repo_writer_return_id", "")
    monkeypatch.setattr(system.workers, "_repo_writer_boot_quiz_proof", None)
    system.workers.open_repo_writer_admission()  # only the durable gate, as on boot
    monkeypatch.setattr(queue_publication, "tick_publisher_alive", lambda publisher=None: True)
    monkeypatch.setattr(update_recovery, "startup_provider_configured", lambda: True)
    clock, notices, waits = [0.0], [], []
    monkeypatch.setattr(update_recovery, "monotonic", lambda: clock[0])
    monkeypatch.setattr(system.workers, "send_with_budget", lambda *a, **kw: notices.append(kw["system_type"]))
    if exit_from_wait == "expired":
        owner_control = update.assisted_owner_control

        def locked_recheck(*args):
            if waits:
                gate = system.workers.repo_writer_admission_fact(quiz=True)
                assert worker_chat_lane._recovered_assisted_quiz_window(gate, {})
            return owner_control(*args)

        monkeypatch.setattr(update, "assisted_owner_control", locked_recheck)
    if exit_from_wait == "unknown-control":
        def unreadable_control(*_args):
            raise OSError("resolver control unreadable")

        monkeypatch.setattr(update, "assisted_owner_control", unreadable_control)
    host = SimpleNamespace(_supervisor_thread=threading.current_thread(), _bootstrap_ok=True,
                           _supervisor_ready=threading.Event())
    if exit_from_wait != "unknown-control":
        host._supervisor_ready.set()  # provider and tick ready, but no project slot at all
    bridge, client = _late_quiz_client(tmp_path, monkeypatch)

    class Stop(threading.Event):
        def wait(self, _timeout=None):
            assert len(waits) < (3 if recovering else 1) and marker.read_bytes() == original
            waits.append(True)
            assert not update.managed_update_lock_held() and not update.authorized_assisted_task("resolver", metadata)
            assert not system.queue.PENDING and not system.queue.RUNNING and not system.processes
            if recovering and len(waits) < 3:
                gate = system.workers.repo_writer_admission_fact(quiz=True)
                assert gate[1] == "valid" and not fail_poll[0]
                # Intake itself can read the recovered marker, but only the next successful poll can republish proof.
                assert worker_chat_lane._recovered_assisted_quiz_window(gate, {}) == (len(waits) == 1)
                fail_poll[0] = len(waits) == 1
                return False
            with monkeypatch.context() as reading:
                reading.setattr(git_ops, "git_capture", lambda *a, **kw: pytest.fail("quiz routing read Git"))
                reading.setattr(git_ops, "rescue_git_capture", lambda *a, **kw: pytest.fail("quiz routing read Git"))
                assert worker_chat_lane.handle_chat_direct(1, "ordinary message") is None
                _press_late_answer(client, "q2", "stale-answer")
                [(args, kwargs)] = _dequeued_turns(tmp_path, bridge)
                status, row = update.read_update_tx_strict()
                with reading.context() as stale:
                    stale.setattr(update, "read_update_tx_strict", lambda: (status, {**row, "attempt_id": "other"}))
                    assert worker_chat_lane.handle_chat_direct(*args, **kwargs) is None
                assert len(system.queue.PENDING) == 2 and not _bound(system)
                if exit_from_wait == "stopped":
                    self.set()  # the same lifespan's now-stopped proof is not an admission
                _press_late_answer(client, "q1", "waiting-answer")
                [(args, kwargs)] = _dequeued_turns(tmp_path, bridge)
                assert worker_chat_lane.handle_chat_direct(*args, **kwargs) is None
                _press_late_answer(client, "q1", "waiting-answer")
                assert not _dequeued_turns(tmp_path, bridge)
            assert len(system.queue.PENDING) == 3 and notices == ["restart_notice"] * 3
            assert not any(system.workers.repo_writer_task_allowed(task) for task in system.queue.PENDING)
            if exit_from_wait in {"stopped", "unknown-control"}:
                assert not _bound(system)
                self.set()
            else:
                [seed] = _bound(system)
                assert seed["metadata"][update_quiz_turn.WINDOW] > 0
                assert seed["origin_message_ref"] == kwargs["task_metadata"]["origin_message_ref"]
                assert seed["metadata"]["late_answer"] == kwargs["task_metadata"]["late_answer"]
                assert load_task_result(tmp_path, seed["id"], strict=True)["status"] == "scheduled"
                assert not system.queue.RUNNING
            if exit_from_wait == "replaced":
                update.write_update_tx({**tx, "attempt_id": "other"})
            elif exit_from_wait == "expired":
                clock[0] += WORKER_READY_CEILING_SEC + 1
            elif recovering:
                self.set()
            return self.is_set()

    stop = Stop()
    update.set_assisted_admission_generation(serving=True, body_stop=stop)
    with client:
        result, _ = server_boot._finish_assisted_or_smoke(host, update.finalize_managed_update_on_boot,
                                                        True, stop, stop.is_set)
    assert len(waits) == (3 if recovering else 1) and update._server_assisted_authority.quiz_wait is None
    assert not system.queue.RUNNING and not system.processes
    if exit_from_wait in {"expired", "replaced"}:
        expected = "unknown_assisted_state" if exit_from_wait == "expired" else "deferred_assisted_transaction_changed"
        assert result["reason"] == expected
        assert len(_bound(system)) == 1 and not update.read_update_tx().get("resolution_attempts")
    elif recovering:
        assert result == {} and len(_bound(system)) == 1 and marker.read_bytes() == original
    else:
        assert result == {} and not _bound(system)
    assert len(system.queue.PENDING) == 3


@pytest.mark.parametrize("path", ["restage", "rollback", "phase-write", "version-backfill", "held-projection"])
def test_a_boot_resume_holds_the_window_from_its_proof_through_staging_or_its_rollback(tmp_path, monkeypatch, path):
    """#2988: a boot resumes a transaction that stopped while it still materialized, its lane's spare dead and not
    yet replaced. The proof passes as before (a stopped child imports nothing more); from it no replacement starts
    while the conflicts are written again and, when that fails, while the boot rollback restores the checkout (its
    durable phase moves on; the transaction is the same). Then the durable ``assisted_resolution`` keeps the window
    shut on its own, or the restored checkout opens it. In this same window, a recorded quiz answer is saved once
    for the eventual cut without starting the turn or borrowing a return ID; an ordinary message is only saved."""
    from ouroboros import server_restart
    from ouroboros.task_results import load_task_result
    from supervisor import git_ops, update_quiz_turn, worker_chat_lane, worker_pool_lifecycle

    system = _system(tmp_path, monkeypatch)
    update_merge, tx, _metadata = _assisted(system, monkeypatch)
    tx.update(phase="materializing_assisted", attempt_id="exact-apply", resolver_submitted_id="", owner_chat_id=0)
    backfill = path in {"version-backfill", "held-projection"}
    if path == "held-projection":
        tx.update(phase="assisted_resolution", assisted_recovery_hold="projection_pending")
    update_merge.write_update_tx(tx)
    monkeypatch.setattr(update_merge, "_server_assisted_authority", None)
    update_merge.set_assisted_admission_generation(serving=True, body_stop=threading.Event())
    monkeypatch.setattr(system.workers, "_repo_writer_boot_quiz_proof", None)
    monkeypatch.setattr(system.workers, "_repo_writer_return_id", "")
    monkeypatch.setattr(server_restart, "_AGENT_RESTART", {})
    system.workers.open_repo_writer_admission()  # a boot: the durable marker alone closes the gate
    system.workers.spawn_workers()  # the boot's start (server.py), before boot recovery
    spare = system.workers.WORKERS[0]
    spare.proc.terminate()  # the lane's spare died; nobody replaced it yet
    capture = git_ops.git_capture
    monkeypatch.setattr(git_ops, "git_capture", lambda command, **kw: (
        (0, "", "") if command == ["git", "status", "--porcelain"] else capture(command, **kw)))
    monkeypatch.setattr(update_merge, "_assisted_head_state", lambda _tx: "in_progress")
    monkeypatch.setattr(update_merge, "_assisted_boot_merge_head", lambda: "")  # the interrupted staging has no merge marker yet
    if backfill:
        # The checkout observer already confirmed this merge marker; no re-materialization is needed.
        monkeypatch.setattr(update_merge, "_observe_assisted_checkout", lambda _tx: ("in_progress", tx["target_sha"], []))
    monkeypatch.setattr(update_merge, "live_unmerged_paths", lambda: [])
    monkeypatch.setattr(worker_chat_lane, "preload_owner_control_path", lambda: None)
    monkeypatch.setattr(git_ops, "rescue_into_tx", lambda *_args, **_kw: {})
    started, refused = len(system.processes), []

    def refused_now():  # the tree changes now: the spare's replacement starts no child
        phase = update_merge.active_update_tx()["phase"]
        reads = []

        def unavailable():
            reads.append(phase)
            return "corrupt", {}

        with monkeypatch.context() as scope:
            scope.setattr(update_merge, "read_update_tx_strict", unavailable)
            with pytest.raises(worker_pool_lifecycle.SpawnRefusedInMarkerWindow):
                worker_pool_lifecycle.respawn_worker(0, expected_worker=spare)
        assert not reads  # contention or corruption reading the marker is irrelevant to the live hold
        refused.append((phase, len(system.processes)))

    clear_intent = git_ops._clear_update_intent  # the rollback's last step before it touches the tree
    monkeypatch.setattr(git_ops, "_clear_update_intent", lambda: refused_now() or clear_intent())

    def accept_while_waiting():
        authority = update_merge._server_assisted_authority
        assert authority.proof is None  # boot has not authorized the resolver's dispatch yet
        assert system.workers._repo_writer_return_id == ""
        notices = []
        with monkeypatch.context() as door:
            bridge, client = _late_quiz_client(tmp_path, door)
            door.setattr(system.workers, "send_with_budget", lambda *a, **k: notices.append(k["system_type"]))
            door.setattr(git_ops, "rescue_git_capture", lambda *a, **k: pytest.fail("quiz route probed Git"))
            door.setattr(git_ops, "git_capture", lambda *a, **k: pytest.fail("quiz route probed Git"))
            assert worker_chat_lane.handle_chat_direct(1, "ordinary message") is None
            assert [task["text"] for task in system.queue.PENDING] == ["ordinary message"]

            # Same resolver fingerprint, different Apply: neither the phase nor the gate prefix proves a match.
            with client:
                _press_late_answer(client, "q2", "other-apply")
                [(args, kwargs)] = _dequeued_turns(tmp_path, bridge)
                status, marker = update_merge.read_update_tx_strict()
                with door.context() as stale:
                    stale.setattr(update_merge, "read_update_tx_strict", lambda: (status, {**marker, "attempt_id": "other"}))
                    assert worker_chat_lane.handle_chat_direct(*args, **kwargs) is None
                assert len(system.queue.PENDING) == 2 and not _bound(system)

                _press_late_answer(client, "q1", "one-answer")
                [(args, kwargs)] = _dequeued_turns(tmp_path, bridge)
                assert worker_chat_lane.handle_chat_direct(*args, **kwargs) is None
                _press_late_answer(client, "q1", "one-answer")  # already accepted: must not open a second turn
                assert not _dequeued_turns(tmp_path, bridge)
        assert len(system.queue.PENDING) == 3 and notices == ["restart_notice"] * 3
        [seed] = _bound(system)
        assert seed["metadata"][update_quiz_turn.WINDOW] > 0
        assert seed["origin_message_ref"] == kwargs["task_metadata"]["origin_message_ref"]
        assert seed["metadata"]["late_answer"] == kwargs["task_metadata"]["late_answer"]
        assert load_task_result(tmp_path, seed["id"], strict=True)["status"] == "scheduled"
        assert not system.queue.RUNNING and len(system.processes) == started

    def during_staging(*_args, **_kwargs):
        assert not backfill
        refused_now()
        if path != "phase-write":
            accept_while_waiting()
        return (False, "the merge could not be staged", "") if path == "rollback" else (True, "", "m0")

    def during_projection(*_args, **_kwargs):
        assert backfill
        accept_while_waiting()
        return True, "", ""

    write = update_merge.write_update_tx
    transitions = []

    def during_phase_write(marker):
        # Only the phase change, not the later receipt of the resolver's submission in that phase.
        if marker.get("phase") == "assisted_resolution" and not marker.get("resolver_submitted_id"):
            assert update_merge.active_update_tx()["phase"] == "materializing_assisted"
            accept_while_waiting()
            transitions.append(marker["attempt_id"])
        return write(marker)

    monkeypatch.setattr(update_merge, "materialize_assisted_merge_live", during_staging)
    if backfill:
        monkeypatch.setattr(update_merge, "project_version_carriers", during_projection)
        monkeypatch.setattr(update_merge, "worktree_snapshot_tree", lambda *_a: ("m0", ""))
    if path == "phase-write":
        monkeypatch.setattr(update_merge, "write_update_tx", during_phase_write)
    result = update_merge._recover_assisted_on_boot(tx, True)
    assert transitions == (["exact-apply"] if path == "phase-write" else [])
    assert system.workers._repo_writer_boot_quiz_proof is None
    if path != "rollback":
        assert result["resumed"] is True and refused == ([] if backfill else [("materializing_assisted", started)])
        assert update_merge.active_update_tx()["phase"] == "assisted_resolution"
        assert system.workers.repo_writer_admission_closed() == "managed_update_tx:assisted_resolution"
        with pytest.raises(worker_pool_lifecycle.SpawnRefusedInMarkerWindow):  # the durable window, as before
            worker_pool_lifecycle.respawn_worker(0, expected_worker=spare)
        assert update_merge.clear_update_tx()  # the update is over
    else:
        assert result["rolled_back"] is True
        assert refused == [("materializing_assisted", started), ("rolling_back", started)]
        assert update_merge.active_update_tx()["phase"] == "marker_cleanup_retry"  # custody for the restart
    assert worker_pool_lifecycle.respawn_worker(0, expected_worker=spare) and len(system.processes) == started + 1
