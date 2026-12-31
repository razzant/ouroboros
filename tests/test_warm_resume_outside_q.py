"""A warm owner-wait Resume persists on the admission lane, outside Q: reserve, write, revalidate, grant.

The real pool fixture (``tests/test_owner_wait_pool.py``) with a real preparation generation. Both
directions: a contended grant retries at the lane without a storage acquisition under Q and lands
once when the store frees; a stack whose worker is gone between the durable write and the grant is
rolled back to ``waiting``; a refused authority writes nothing; and with nothing contending the same
tick grants at once. No grant waits for capacity: the return continues on its own process (D8).
"""
from __future__ import annotations

import contextlib
import threading
import time
import traceback
from types import SimpleNamespace

import pytest

from ouroboros import owner_wait_store, store
from ouroboros.task_results import load_task_result
from supervisor import queue, worker_owner_wait, workers
from supervisor import workspace_preparation as prep
from tests._store_journal_shared import use_journal
from tests.test_admission_contention import database_reader
from tests.test_owner_wait_pool import maintain_capacity, park, pool as pool
from tests.test_workspace_preparation import _WAIT_SEC

_REAL_THREAD = threading.Thread  # the pool fixture stubs the global Thread; the lane needs the real one


@pytest.fixture
def generation(monkeypatch):
    # Only the preparation owner's lane threads and the test's own database holder are real;
    # the pool's spawn stubs stay in place.
    import tests.test_admission_contention as holders

    real = SimpleNamespace(Thread=_REAL_THREAD, Lock=threading.Lock, Event=threading.Event,
                           Condition=threading.Condition, current_thread=threading.current_thread)
    monkeypatch.setattr(prep, "threading", real)
    monkeypatch.setattr(holders, "threading", real)
    prep._reset_for_tests()
    opened = prep.start_generation()
    try:
        yield opened
    finally:
        prep.close_generation(opened)
        assert opened.wait_idle(_WAIT_SEC)
        prep._reset_for_tests()


def wait_for(predicate, what):
    deadline = time.monotonic() + _WAIT_SEC
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


def store_opens_under_q(monkeypatch):
    seen = []
    real = store.connection

    @contextlib.contextmanager
    def connection(*args, **kwargs):
        if queue._queue_lock._is_owned():
            seen.append([frame.name for frame in traceback.extract_stack()][-8:])
        with real(*args, **kwargs) as conn:
            yield conn

    monkeypatch.setattr(store, "connection", connection)
    return seen


def request_resume(pool):
    park(pool)
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume"}, workers)


@pytest.mark.parametrize("journal", ["PERSIST", "WAL"])
def test_contended_grant_retries_at_the_lane_and_lands_once(pool, generation, monkeypatch, journal):
    use_journal(monkeypatch, journal)
    request_resume(pool)
    under_q = store_opens_under_q(monkeypatch)
    original = worker_owner_wait.set_owner_wait
    held, attempts, failures = [], [], []

    def resumed_write(root, task_id, wait, **kwargs):
        if kwargs.get("expected_state") != "waiting":
            return original(root, task_id, wait, **kwargs)
        attempts.append(threading.current_thread().name)
        if not held:
            held.append(stack.enter_context(database_reader(pool.root, write=journal == "WAL")))
        try:
            return original(root, task_id, wait, **kwargs)
        except store.StoreBusy as exc:
            failures.append(exc.reason)
            raise

    monkeypatch.setattr(worker_owner_wait, "set_owner_wait", resumed_write)
    with contextlib.ExitStack() as stack:
        maintain_capacity()  # reserves under Q and hands the grant to the admission lane
        wait_for(lambda: len(failures) >= 2, "the grant retried at the lane")
        assert set(attempts) == {prep.ADMISSION_LANE} and set(failures) == {"contention"}
        assert pool.meta.get("_resume_claim") and not pool.original.active_capacity
        assert pool.original.in_q.empty()
        another = threading.Event()
        assert generation.submit(another.set, prep.ADMISSION_LANE)
        assert another.wait(3), "a busy grant monopolized the only admission lane"
        maintain_capacity()  # a second tick finds the claim in flight: no second grant
        assert len(set(attempts)) == 1
        held[0]()
        assert generation.wait_idle(_WAIT_SEC)
    grant = pool.original.in_q.get_nowait()
    assert grant["phase"] == "resume_granted" and pool.original.in_q.empty()
    assert pool.original.active_capacity and "_resume_claim" not in pool.meta
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "resumed"
    assert "owner_wait_resume_requested" not in pool.meta and under_q == [], under_q
    maintain_capacity()  # granted once: nothing more to resume
    assert pool.original.in_q.empty() or pool.original.in_q.get_nowait()["type"] == "worker_quiescence"


def test_uncontended_grant_lands_in_the_same_tick_off_q(pool, generation, monkeypatch):
    request_resume(pool)
    under_q = store_opens_under_q(monkeypatch)
    maintain_capacity()
    assert generation.wait_idle(_WAIT_SEC)
    assert pool.original.in_q.get_nowait()["phase"] == "resume_granted" and pool.original.active_capacity
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "resumed"
    assert under_q == [], under_q


def test_worker_gone_between_the_durable_grant_and_the_put_rolls_the_wait_back(pool, generation, monkeypatch):
    request_resume(pool)
    original = worker_owner_wait.set_owner_wait
    written, proceed = threading.Event(), threading.Event()

    def resumed_write(root, task_id, wait, **kwargs):
        result = original(root, task_id, wait, **kwargs)
        if result.get("state") == "resumed":
            written.set()  # the grant is durable; the put has not happened
            assert proceed.wait(_WAIT_SEC)
        return result

    monkeypatch.setattr(worker_owner_wait, "set_owner_wait", resumed_write)
    maintain_capacity()
    assert written.wait(_WAIT_SEC)
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "resumed"
    with queue._queue_lock:
        pool.original.reaping = True  # the stack's worker died meanwhile: custody owns it now
    proceed.set()
    assert generation.wait_idle(_WAIT_SEC)
    assert pool.original.in_q.empty() and not pool.original.active_capacity
    assert pool.meta["owner_wait"]["state"] == "waiting" and "_resume_claim" not in pool.meta
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "waiting"  # rolled back outside Q
    assert pool.meta.get("owner_wait_resume_requested")  # the request stands for custody to settle


@pytest.mark.parametrize("ending", ["a busy store", "a broken disk", "too long", "Panic"])
def test_an_update_ends_nobody_before_a_refused_resume_has_its_park_back(pool, generation, monkeypatch, ending):
    """The put is refused after the durable grant, and ``waiting`` cannot go back at once: the lane leaves the rollback
    to the loop's tick. A stop now would find no saved wait and take an older step, so the update waits while the
    rollback is kept and while the tick, which took it out, is writing it, even once the row is gone. It waits for no
    other write kept there. A rollback that fails for good ends the wait too; the bound or Panic refuses the update
    without waiting for the writer."""
    from ouroboros import server_control

    request_resume(pool)
    original = worker_owner_wait.set_owner_wait
    taken, proceed, tries, beside = threading.Event(), threading.Event(), [], []

    def failure():
        return OSError("no such device") if ending == "a broken disk" else store.StoreBusy(
            "another writer", reason="contention")

    def write(root, task_id, wait, **kwargs):
        if kwargs["expected_state"] == "waiting":
            result = original(root, task_id, wait, **kwargs)
            with queue._queue_lock:
                pool.original.reaping = True  # the stack's worker died meanwhile
            return result
        tries.append(threading.current_thread().name)
        if len(tries) == 1:
            raise failure()
        taken.set()
        assert proceed.wait(_WAIT_SEC)
        if ending == "a broken disk":
            raise failure()
        return original(root, task_id, wait, **kwargs)

    def other_write():  # behind the rollback in the same pass, and a busy store keeps it after that pass
        beside.append(worker_owner_wait.park_owed())
        raise store.StoreBusy("another writer", reason="contention")

    monkeypatch.setattr(worker_owner_wait, "set_owner_wait", write)
    maintain_capacity()
    assert generation.wait_idle(_WAIT_SEC)
    [rollback] = owner_wait_store._pending
    assert rollback[0] == "rollback" and tries == [prep.ADMISSION_LANE]
    assert not worker_owner_wait._RESUMES_BEGUN and "_resume_claim" not in pool.meta
    workers.RUNNING.clear()  # nothing but the kept write knows of it now
    other = ("card", pool.root, "another-task", "quiz", "grant")
    owner_wait_store.defer_wait_write(other, other_write)

    def state():
        return load_task_result(pool.root, "owner")["owner_wait"]["state"]

    asked, polls, clock = [], [], [0.0]
    tick = _REAL_THREAD(target=worker_owner_wait.retry_pending_owner_waits, args=(workers,), daemon=True)

    def stop():
        asked.append((worker_owner_wait.park_owed(), state()))
        return None if asked[-1][0] else []

    def poll(_seconds):
        assert not queue._queue_lock._is_owned()
        polls.append(set(owner_wait_store._pending))
        if len(polls) == 1:
            tick.start()
            assert taken.wait(_WAIT_SEC)  # the tick holds the rollback, and its write is not over
        elif ending == "too long":
            clock[0] += 3600
        elif ending == "Panic":
            monkeypatch.setattr(server_control, "_restart_stop_requested", True)
        else:
            proceed.set()
            tick.join(_WAIT_SEC)

    monkeypatch.setattr(worker_owner_wait, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=poll))
    settled = "resumed" if ending == "a broken disk" else "waiting"
    try:
        answer = worker_owner_wait.after_park_writes(stop)
        assert polls == [{rollback, other}, set()]  # kept, then in the tick's hands alone
        if ending in ("too long", "Panic"):
            assert answer == ["owner_wait_handoff: a helper's wait was still being saved"]
            assert asked == [(True, "resumed")] and tick.is_alive() and worker_owner_wait.park_owed()
        else:
            assert answer == [] and asked == [(True, "resumed"), (False, settled)]
    finally:
        proceed.set()
        if tick.ident is not None:
            tick.join(_WAIT_SEC)
    assert not tick.is_alive() and len(tries) == 2 and state() == settled
    assert beside == [False] and set(owner_wait_store._pending) == {other} and not worker_owner_wait.park_owed()
    assert pool.original.in_q.empty()


def test_a_resume_sent_back_to_a_paused_lane_keeps_no_update_waiting(pool, generation, monkeypatch):
    """A busy store ends the try with nothing written. Its job waits in the lane for the next one, which a stop's pause
    refuses: queued again it owes no more than it did when it was first queued."""
    request_resume(pool)
    submit, queued, writing = generation.submit, [], []

    def observed_submit(job, lane):
        queued.append(worker_owner_wait.park_owed())
        if len(queued) == 2:
            generation.pause()  # the stop comes while the job waits its turn
        return submit(job, lane)

    def busy(*_args, **_kwargs):
        writing.append(worker_owner_wait.park_owed())
        raise store.StoreBusy("another writer", reason="contention")

    monkeypatch.setattr(generation, "submit", observed_submit)
    monkeypatch.setattr(worker_owner_wait, "set_owner_wait", busy)
    maintain_capacity()
    assert generation.wait_idle(_WAIT_SEC)
    assert queued == [False, False] and writing == [True]
    assert not worker_owner_wait.park_owed() and "_resume_claim" not in pool.meta
    assert pool.original.in_q.empty() and pool.meta.get("owner_wait_resume_requested")
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "waiting"


def test_refused_authority_writes_nothing(pool, generation, monkeypatch):
    from ouroboros.cancel_intents import request_cancel

    request_resume(pool)
    request_cancel(pool.root, "owner", reason="owner Stop", source="test")
    writes = []
    original = worker_owner_wait.set_owner_wait
    monkeypatch.setattr(worker_owner_wait, "set_owner_wait",
                        lambda root, task_id, wait, **kw: (writes.append(wait), original(root, task_id, wait, **kw))[1])
    maintain_capacity()
    assert generation.wait_idle(_WAIT_SEC)
    assert writes == [] and pool.original.in_q.empty() and not pool.original.active_capacity
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "waiting"


def second_parked_stack(pool):
    """A second warm park on its own slot, both asking to resume under the owner's cap of one acting task."""
    from ouroboros.task_results import write_task_result
    from tests.test_owner_wait_pool import InputQueue, Process
    from tests.worker_pool_support import affirm_ready

    second = workers.Worker(1, Process(43), InputQueue(), busy_task_id="owner-two")
    affirm_ready(second)
    workers.WORKERS[1] = second
    meta = {"task": {**pool.meta["task"], "id": "owner-two"}, "worker_id": 1,
            "attempt": 3, "started_at": pool.meta["started_at"], "last_heartbeat_at": 1}
    workers.RUNNING["owner-two"] = meta
    write_task_result(pool.root, "owner-two", "running", result="prepared", total_rounds=7)
    event = {**pool.event, "task_id": "owner-two", "worker_id": 1, "pid": 43,
             "wait_id": "wait-two", "checkpoint": {**pool.wait, "wait_id": "wait-two"}}
    worker_owner_wait.handle_owner_wait(event, workers)
    assert second.in_q.get_nowait()["phase"] == "parked"
    worker_owner_wait.handle_owner_wait({**pool.event, "phase": "resume"}, workers)
    worker_owner_wait.handle_owner_wait({**event, "phase": "resume"}, workers)
    return second, meta


@contextlib.contextmanager
def busy_lane(generation):
    entered, release = threading.Event(), threading.Event()

    def occupy():
        entered.set()
        assert release.wait(_WAIT_SEC)

    assert generation.submit(occupy, prep.ADMISSION_LANE) and entered.wait(_WAIT_SEC)
    try:
        yield
    finally:
        release.set()
    assert generation.wait_idle(_WAIT_SEC)


def test_two_warm_returns_past_the_cap_are_both_granted_on_their_own_processes(pool, generation):
    """The one return rule: under a cap of one acting task, two parked stacks asking to resume in one tick both take
    their claim and both are granted on their own workers when the lane frees; the overshoot is visible."""
    from supervisor.queue_publication import _pool_counts

    park(pool)
    second, second_meta = second_parked_stack(pool)
    with busy_lane(generation):
        worker_owner_wait.grant_warm_returns()  # both ask in one tick: neither waits for a slot
        assert all(m.get("_resume_claim") for m in (pool.meta, second_meta))
        assert not worker_owner_wait.park_owed()  # queued on the lane they have written nothing to wait for
    assert pool.original.active_capacity and second.active_capacity and not worker_owner_wait.park_owed()
    assert all(m["owner_wait"]["state"] == "resumed" for m in (pool.meta, second_meta))
    assert (_pool_counts()["max_workers"], _pool_counts()["acting_worker_count"]) == (1, 2)


def test_the_cap_lowered_between_the_grant_and_the_put_never_undoes_the_return(pool, generation, monkeypatch):
    request_resume(pool)
    original = worker_owner_wait.set_owner_wait

    def resumed_write(root, task_id, wait, **kwargs):
        result = original(root, task_id, wait, **kwargs)
        if result.get("state") == "resumed":  # durable grant written, put not yet entered
            monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "1")  # the owner set a cap meanwhile
        return result

    monkeypatch.setattr(worker_owner_wait, "set_owner_wait", resumed_write)
    maintain_capacity()
    assert generation.wait_idle(_WAIT_SEC)
    assert pool.original.in_q.get_nowait()["phase"] == "resume_granted" and pool.original.active_capacity
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "resumed"


def test_a_generation_closed_before_the_grant_writes_nothing(pool, generation, monkeypatch):
    """The stop arrives while the Resume waits on the lane: no durable grant, the park stands as it was."""
    request_resume(pool)
    entered, release = threading.Event(), threading.Event()

    def occupy():
        entered.set()
        assert release.wait(_WAIT_SEC)

    assert generation.submit(occupy, prep.ADMISSION_LANE) and entered.wait(_WAIT_SEC)
    writes = []
    original = worker_owner_wait.set_owner_wait
    monkeypatch.setattr(worker_owner_wait, "set_owner_wait",
                        lambda root, task_id, wait, **kwargs: writes.append(wait)
                        or original(root, task_id, wait, **kwargs))
    maintain_capacity()  # reserves the grant; its job waits behind the occupying one
    prep.close_generation(generation)
    release.set()
    assert generation.wait_idle(_WAIT_SEC)
    assert not writes and pool.original.in_q.empty()
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "waiting"
    assert pool.meta.get("owner_wait_resume_requested")


def test_a_grant_written_while_open_finishes_its_put_after_closure(pool, generation, monkeypatch):
    """Closure after the durable grant no longer refuses the put: a refusal there would rest on a
    single-shot rollback, while the stop's saved-work path owns a granted, running stack."""
    request_resume(pool)
    original = worker_owner_wait.set_owner_wait

    def resumed_write(root, task_id, wait, **kwargs):
        result = original(root, task_id, wait, **kwargs)
        if result.get("state") == "resumed":
            prep.close_generation(generation)
        return result

    monkeypatch.setattr(worker_owner_wait, "set_owner_wait", resumed_write)
    maintain_capacity()
    assert generation.wait_idle(_WAIT_SEC)
    assert not pool.original.in_q.empty() and pool.original.active_capacity
    assert pool.meta["owner_wait"]["state"] == "resumed"
    assert load_task_result(pool.root, "owner")["owner_wait"]["state"] == "resumed"
