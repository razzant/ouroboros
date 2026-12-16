"""The assisted resolver's readiness proof and the replacement of a child that never reported ready (#2988).

On the fixture system of ``tests/test_update_abort_retention.py``: the update doors, the pool's starts and its
lifecycle serializer are real; child processes and their ``worker_ready`` rows are simulated.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from tests.test_update_abort_retention import _assisted, _system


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


@pytest.mark.parametrize("staged", [True, False])
def test_a_boot_resume_holds_the_window_from_its_proof_through_staging_or_its_rollback(tmp_path, monkeypatch, staged):
    """#2988: a boot resumes a transaction that stopped while it still materialized, its lane's spare dead and not
    yet replaced. The proof passes as before (a stopped child imports nothing more); from it no replacement starts
    while the conflicts are written again and, when that fails, while the boot rollback restores the checkout (its
    durable phase moves on; the transaction is the same). Then the durable ``assisted_resolution`` keeps the window
    shut on its own, or the restored checkout opens it."""
    from supervisor import git_ops, worker_chat_lane, worker_pool_lifecycle

    system = _system(tmp_path, monkeypatch)
    update_merge, tx, _metadata = _assisted(system, monkeypatch)
    tx.update(phase="materializing_assisted", resolver_submitted_id="", owner_chat_id=0)
    update_merge.write_update_tx(tx)
    system.workers.open_repo_writer_admission()  # a boot: the durable marker alone closes the gate
    system.workers.spawn_workers()  # the boot's start (server.py), before boot recovery
    spare = system.workers.WORKERS[0]
    spare.proc.terminate()  # the lane's spare died; nobody replaced it yet
    capture = git_ops.git_capture
    monkeypatch.setattr(git_ops, "git_capture", lambda command, **kw: (
        (0, "", "") if command == ["git", "status", "--porcelain"] else capture(command, **kw)))
    monkeypatch.setattr(update_merge, "_assisted_head_state", lambda _tx: "in_progress")
    monkeypatch.setattr(update_merge, "_assisted_boot_merge_head", lambda: "")  # the interrupted staging has no merge marker yet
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
    monkeypatch.setattr(update_merge, "materialize_assisted_merge_live", lambda *_args, **_kwargs: refused_now() or (
        (True, "", "m0") if staged else (False, "the merge could not be staged", "")))
    result = update_merge._recover_assisted_on_boot(tx, True)
    if staged:
        assert result["resumed"] is True and refused == [("materializing_assisted", started)]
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
