"""Windows worker Jobs over doubles on any host: the worker ownership seam, a stop's carried unknown exit, the
Job's own retirement over a faked ABI, Panic's requests, the launch rule in and outside a gated worker and a kept
launch's own Job. Every native boundary is a fake; ``native_guard`` refuses any real one."""

from __future__ import annotations

import contextlib
import ctypes
import subprocess
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ouroboros import platform_layer
from ouroboros import platform_process_target as jobs
from supervisor import worker_pool_lifecycle as lifecycle
from supervisor import workers
from tests._worker_recovery_helpers import _WorkerJobDouble
from tests.test_launcher_handoff_stop import native_guard as native_guard


@pytest.fixture(autouse=True)
def _own_job_registries(monkeypatch):
    """Each test starts with this process's Job registries and the pool's carried exits empty, and leaves them
    as it found them: a Panic latch or an unsettled double never reaches another test."""
    for name in ("_PANIC", "_KEPT", "_ENTERED"):
        monkeypatch.setattr(jobs, name, [])
    for name in ("_UNSETTLED", "_LAUNCHES"):
        monkeypatch.setattr(jobs, name, {})
    monkeypatch.setattr(workers, "_UNCONFIRMED_EXITS", [])


class _Proc:
    """A worker Process as the seam reads it; a gated one carries its Job in ``__dict__``, as ``spawn_worker_process``
    sets it."""

    def __init__(self, pid, *, alive=False, job=None):
        self.pid, self.alive, self.exitcode, self.joins = pid, alive, None if alive else 1, []
        if job is not None:
            self._ouroboros_worker_job = job

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        self.joins.append(timeout)


def test_the_seam_asks_a_gated_workers_job_and_reads_its_exit_without_a_native_call():
    """Root death alone proves nothing for a gated worker: ``worker_exited`` stays False, reading no Job, until a
    ``join_worker`` (off the queue lock, and only once the root is gone) settles it. A worker with no Job, a mock
    included, leaves the caller its own tree kill."""
    job = _WorkerJobDouble(settles_on=2)
    gated, plain, double = _Proc(12, alive=True, job=job), _Proc(11), MagicMock()
    double.is_alive.return_value = False
    assert lifecycle.stop_worker_job(plain) is False and lifecycle.stop_worker_job(double) is False
    assert lifecycle.worker_exited(plain) and lifecycle.worker_exited(double)
    assert lifecycle.stop_worker_job(gated) is True and job.requests == 1
    lifecycle.join_worker(gated, 1.5)
    assert gated.joins == [1.5] and job.settles == [], "a live root's Job is not read"
    gated.alive = False
    assert not lifecycle.worker_exited(gated) and job.settles == [], "the root died; a member may still run"
    lifecycle.join_worker(gated, 0)
    assert job.settles == [0] and not lifecycle.worker_exited(gated)
    lifecycle.join_worker(gated, 2)
    assert len(job.settles) == 2 and 0 <= job.settles[1] <= 2 and lifecycle.worker_exited(gated)


@pytest.mark.parametrize("end", ["unknowable", "read-unknowable-first", "members-run-on"])
def test_a_job_whose_end_no_read_can_prove_is_told_once_then_asked_no_more(native_guard, caplog, end):
    """A Job a read found ``unknowable`` (sticky) can never prove its end, so each re-driven stop (a death door's
    replay, an unready or idle slot's teardown) would ask it in vain: the seam tells it once, asks it no more and
    keeps it held (``worker_exited`` False), never released. A read that found it so before any stop asked it still
    leaves the first stop its one ordinary request. The control: a Job whose members only run on is asked at every
    stop, tells nothing, and settles later."""
    job = _WorkerJobDouble(settles_on=4, unknown_on=None if end == "members-run-on" else 1)
    gated = _Proc(41, job=job)
    if end == "read-unknowable-first":  # another door's read, before any stop
        lifecycle.join_worker(gated, 0)
        assert job.unknowable and job.requests == 0
    with caplog.at_level("WARNING", logger=lifecycle.log.name):
        for _ in range(3):
            assert lifecycle.stop_worker_job(gated) is True
            lifecycle.join_worker(gated, 0)
    told = [record for record in caplog.records if "asked no more" in record.getMessage()]
    assert (job.requests, len(told)) == ((3, 0) if end == "members-run-on" else (1, 1))
    lifecycle.join_worker(gated, 0)
    assert lifecycle.worker_exited(gated) is (end == "members-run-on")
    assert len(job.settles) == 4 + (end == "read-unknowable-first")


def test_nothing_reuses_or_forgets_a_slot_before_its_dead_roots_job_settles(monkeypatch):
    job = _WorkerJobDouble()
    slot = workers.Worker(wid=3, proc=_Proc(33, job=job), in_q=None)
    monkeypatch.setattr(workers, "WORKERS", {3: slot})
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "")
    assert lifecycle.respawn_worker(3) is False and lifecycle.retire_worker(3, slot) is False
    assert workers.WORKERS == {3: slot} and job.settles == [], "decided under the queue lock, no native read"


def test_teardown_asks_a_gated_slots_job_and_reaches_the_patched_tree_kill_for_a_plain_double(monkeypatch):
    """``workers._tear_down_slots`` keeps its own ``kill_worker_tree`` binding, so a test's patch of it still
    catches every PID kill; a gated slot is never named by PID."""
    kills = []
    monkeypatch.setattr(workers, "kill_worker_tree", lambda pid, **kw: kills.append(("workers", pid)))
    monkeypatch.setattr(lifecycle, "kill_worker_tree", lambda pid, **kw: kills.append(("lifecycle", pid)))
    job = _WorkerJobDouble(settles_on=1)
    gated, plain = SimpleNamespace(wid=1, proc=_Proc(21, job=job)), SimpleNamespace(wid=2, proc=_Proc(22))
    workers._tear_down_slots([gated, plain])
    assert kills == [("workers", 22)]
    assert job.requests == 1 and len(job.settles) == 1 and lifecycle.worker_exited(gated.proc)


def test_a_stop_carries_an_unconfirmed_exit_into_the_next_stop_and_its_census(native_guard, tmp_path, monkeypatch):
    """Planned Restart stops the pool, then its emergency cleanup stops it again (``kill_workers`` twice). A gated
    worker whose Job had not settled at the first stop keeps its slot (held, ``stop_held``); the next stop asks that
    exact Job again and counts it, so body adoption never arms on an unknown the first round forgot, and releases
    the slot only once the Job settles. Only a Job is held: a root without one keeps its old control (its round's
    tree kills and census, its slot released) and no later stop names its PID, which may already belong to another
    process. Nothing reads a Job under the queue lock: each settle is a join's."""
    from supervisor import conversation_lane, queue

    (tmp_path / "logs").mkdir()
    (tmp_path / "state").mkdir()
    for name, value in (("DRIVE_ROOT", tmp_path), ("WORKERS", {}), ("RUNNING", {}), ("PENDING", []),
                        ("_LAST_WORKER_EXIT_CENSUS", None), ("_WORKER_POOL_DISABLED_REASON", "")):
        monkeypatch.setattr(workers, name, value)
    monkeypatch.setattr(queue, "RUNNING", workers.RUNNING)
    monkeypatch.setattr(queue, "PENDING", workers.PENDING)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **kw: True)
    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", conversation_lane._ARMED_TABLE)
    kills = []
    monkeypatch.setattr(workers, "kill_worker_tree", lambda pid, **kw: kills.append(pid))
    monkeypatch.setattr(lifecycle, "kill_worker_tree", lambda pid, **kw: kills.append(pid))
    job = _WorkerJobDouble()
    gated = workers.Worker(wid=1, proc=_Proc(21, job=job), in_q=None)  # its root died; a member still runs
    plain = workers.Worker(wid=2, proc=_Proc(22, alive=True), in_q=None)  # a stubborn root
    workers.WORKERS.update({1: gated, 2: plain})

    def stop():
        workers.kill_workers(archive_service_logs=False, reconcile_delegate_custody=False,
                             reconcile_review_custody=False)
        census = workers.last_worker_exit_census()
        return census["doomed"], census["dead"], census["unconfirmed"]

    assert stop() == ([21, 22], [], [21, 22])
    assert kills == [22, 22] and job.requests == 2 and len(job.settles) == 2
    assert list(workers.WORKERS) == [1] and workers.WORKERS[1] is gated and gated.stop_claimed, "only the Job's slot is held"
    assert workers._UNCONFIRMED_EXITS == [], "the stubborn root without a Job is released, not carried"
    job.settles_on = len(job.settles) + 1
    assert stop() == ([21], [21], [])
    assert kills == [22, 22], "no later stop names a PID"
    assert job.requests == 3 and job.settled and workers.WORKERS == {} and workers._UNCONFIRMED_EXITS == []
    assert stop() == ([], [], [])


@pytest.fixture
def job_abi(native_guard, monkeypatch):
    """``WorkerJob`` and the real ``job_members_running`` over ``platform_layer``'s Job ABI faked on any host,
    behind ``native_guard``. Each Job lists the ``members`` (pid -> waits after the terminate before its process
    signals; None: never) that still run, its list cut ``cut`` short of them at capacity; its accounting counts every
    member ever, ended ones too, and those running. OpenProcess refuses each PID of ``refused`` with its Win32 error,
    and such a member ends unseen at the terminate; a query whose class heads ``unread`` fails, once. ``events``
    records the calls in order."""

    class ProcessIdList(ctypes.Structure):  # the ABI layouts (``platform_win32_abi``) on any host
        _fields_ = [("NumberOfAssignedProcesses", ctypes.c_uint32), ("NumberOfProcessIdsInList", ctypes.c_uint32),
                    ("ProcessIdList", ctypes.c_size_t * 1024)]

    class Accounting(ctypes.Structure):
        _fields_ = [(name, ctypes.c_int64) for name in (
            "TotalUserTime", "TotalKernelTime", "ThisPeriodTotalUserTime", "ThisPeriodTotalKernelTime")] + [
            (name, ctypes.c_uint32) for name in (
                "TotalPageFaultCount", "TotalProcesses", "ActiveProcesses", "TotalTerminatedProcesses")]

    world = SimpleNamespace(members={7: 1}, refused={}, cut=0, unread=[], terminated=False, delist_on_stop=False,
                            error=0, events=[],
                            created=[])

    def running(pid):
        left = world.members[pid]
        return not world.terminated or (pid not in world.refused and (left is None or left > 0))

    def query(job, info_class, buffer, size, returned):
        world.events.append(("query", job, info_class))
        if world.unread[:1] == [info_class]:
            world.unread.pop(0)
            return False
        live = [] if world.delist_on_stop and world.terminated else [pid for pid in world.members if running(pid)]
        if info_class == 1:
            buffer._obj.TotalProcesses, buffer._obj.ActiveProcesses = len(world.members), len(live)
        else:
            listed = buffer._obj
            listed.NumberOfProcessIdsInList, listed.NumberOfAssignedProcesses = len(live), len(live) + world.cut
            for index, pid in enumerate(live):
                listed.ProcessIdList[index] = pid
        return True

    def open_process(access, inherit, pid):
        world.error = world.refused.get(pid, 0)
        world.events.append(("open", pid))
        return None if world.error else 1000 + pid

    def in_job(handle, job, member):
        member._obj.value = True
        return True

    def wait(handle, ms):
        pid = handle - 1000
        if world.terminated and world.members[pid] is not None:
            world.members[pid] -= 1
        world.events.append(("wait", pid))
        return 0x102 if running(pid) else 0

    def create(*, allow_breakaway=False, kill_on_close=True):
        world.created.append((500 + len(world.created), allow_breakaway))
        return world.created[-1][0]

    def terminate(job, exit_code=1):
        world.events.append(("terminate", job))
        world.terminated = True
        return ""

    monkeypatch.setattr(platform_layer, "create_kill_on_close_job", create)
    monkeypatch.setattr(platform_layer, "terminate_job", terminate)
    monkeypatch.setattr(platform_layer, "close_job", lambda job: world.events.append(("close", job)) or "")
    monkeypatch.setattr(platform_layer, "ctypes", SimpleNamespace(
        byref=ctypes.byref, sizeof=ctypes.sizeof, wintypes=SimpleNamespace(BOOL=ctypes.c_int),
        get_last_error=lambda: world.error), raising=False)
    monkeypatch.setattr(platform_layer, "_JOBOBJECT_BASIC_PROCESS_ID_LIST", ProcessIdList, raising=False)
    monkeypatch.setattr(platform_layer, "_JOBOBJECTINFOCLASS_PROCESS_ID_LIST", 3, raising=False)
    monkeypatch.setattr(platform_layer, "_JobAccounting", Accounting, raising=False)
    monkeypatch.setattr(platform_layer, "_kernel32", SimpleNamespace(
        QueryInformationJobObject=query, OpenProcess=open_process, IsProcessInJob=in_job, WaitForSingleObject=wait,
        CloseHandle=lambda handle: world.events.append(("release", handle)) or True), raising=False)
    return world


def test_a_worker_job_settles_once_every_held_member_signalled_then_closes_once(job_abi):
    """A worker's Job refuses breakaway, so nothing it starts leaves it. ``request`` takes its census before the
    terminate: the Job's accounting, then each listed member held. ``settle`` is one read inside its budget, True only
    once every held member has signalled, nothing is active and nothing joined since that census. It then releases
    the members and closes the Job, once: a settled Job makes no native call again, so its handle value is never used
    after it is free."""
    world = job_abi
    world.members = {7: 2}
    job = jobs.WorkerJob(None)
    assert world.created == [(500, False)] and jobs._UNSETTLED == {id(job): job}
    assert job.request() == ""
    assert world.events == [("query", 500, 1), ("query", 500, 3), ("open", 7), ("wait", 7), ("terminate", 500)]
    assert job.settle(0) is False and not job.settled, "its member still runs"
    assert job.settle(0) is True and job.settled and jobs._UNSETTLED == {}
    assert world.events[-3:] == [("query", 500, 1), ("release", 1007), ("close", 500)]
    calls = len(world.events)
    assert job.settle(0) and job.request() == "" and len(world.events) == calls


@pytest.mark.parametrize(("refused", "cut", "proven"), [
    ({8: 5}, 0, False),  # OpenProcess: ACCESS_DENIED before the terminate
    ({}, 1, False),  # the list was cut at its capacity: a member was never even named
    ({8: 87}, 0, True),  # control: 8 was already gone, nothing left to await
], ids=["member-unreadable", "list-cut-at-capacity", "gone"])
def test_a_job_with_a_member_no_read_could_hold_never_settles(job_abi, refused, cut, proven):
    """Unknown is sticky. Once the terminate has ended the unseen member, the next read alone would find an empty
    list and nothing active; it still proves nothing for a member none could hold, so repeated stops keep the gap
    (told once) and the Job is never closed."""
    world = job_abi
    world.members, world.refused, world.cut = {7: 1, 8: 1}, refused, cut
    job = jobs.WorkerJob(None)
    gap = job.request()
    assert ("unreadable before its terminate" in gap) is not proven and job.unknowable is (not proven)
    assert job.settle(0) is proven and job.request() == ""
    assert job.settle(0) is proven and job.settled is proven
    assert (("close", 500) in world.events) is proven and (jobs._UNSETTLED == {}) is proven


@pytest.mark.parametrize("born_late", [False, True], ids=["control", "born-after-the-census"])
@pytest.mark.parametrize("kind", ["worker", "kept", "launch"])
def test_a_process_born_after_a_stops_census_and_delisted_unseen_leaves_its_jobs_end_unknown(job_abi, monkeypatch,
                                                                                             kind, born_late):
    """A worker's, the kept services' or a kept launch's own Job (one witness). A member starts a process after the
    stop's census; the terminate ends it and it leaves the Job's list before any later read, so the held member's
    signal and a zero active count alone would settle the Job while that process may not have exited. The Job's
    total, read before the census's list, counts that birth: its end stays unknown for good, nothing released or
    closed, and a later stop cannot settle it. The control, without that birth, settles and closes."""
    world = job_abi
    world.members = {7: 1}
    terminate = platform_layer.terminate_job

    def racing(handle, exit_code=1):
        if born_late:
            world.members[8] = 0  # 7 started it after the census; this terminate ends it before any later read
        return terminate(handle, exit_code)

    monkeypatch.setattr(platform_layer, "terminate_job", racing)
    make = {"worker": lambda: jobs.WorkerJob(None), "kept": jobs.kept_job, "launch": lambda: jobs._JobWitness(510)}
    job = make[kind]()
    handle = job._handle
    assert job.request() == ""
    assert job.settle(0) is not born_late and job.unknowable is born_late
    assert ("open", 8) not in world.events and ("wait", 7) in world.events, "the birth was on no list a read held"
    assert (("release", 1007) in world.events, ("close", handle) in world.events) == (not born_late, not born_late)
    assert job.request() == "" and job.settle(0) is not born_late


@pytest.mark.parametrize("unread", ["count-after", "list-after", "count-at-census"])
def test_a_settling_read_that_fails_is_read_again_but_the_census_count_unread_is_lost(job_abi, unread):
    """After the census every member it listed is held and every later birth is in the Job's total, so a settling
    read failing after the terminate (the accounting, or the list) loses nothing: that read leaves the Job unsettled,
    never unknowable, and the next settles it. The census's own count, unread before the terminate, is lost for good:
    told at that request, whose terminate is still asked, and the Job never settles."""
    world = job_abi
    world.members = {7: 1}
    job = jobs.WorkerJob(None)
    lost = unread == "count-at-census"
    world.unread = [1] if lost else []
    assert job.request() == ("the Job's process count was unreadable before its terminate" if lost else "")
    assert ("terminate", 500) in world.events
    world.unread = {"count-after": [1], "list-after": [3]}.get(unread, [])
    assert job.settle(0) is False and job.unknowable is lost
    assert job.settle(0) is not lost and job.settled is not lost and world.unread == []


@pytest.mark.parametrize("unread", ["list", "wait"])
def test_repeating_a_worker_job_stop_keeps_its_census_and_retries_a_failed_read(job_abi, monkeypatch, unread):
    world = job_abi
    world.members = {7: 2}
    job = jobs.WorkerJob(None)
    assert job.request() == ""
    failed = []
    if unread == "list":
        world.unread = [3]
    else:
        kernel = platform_layer._kernel32
        wait = kernel.WaitForSingleObject

        def wait_once(handle, ms):
            if not failed:
                failed.append(handle)
                return 0xffffffff  # WAIT_FAILED once for the process the first census pinned
            return wait(handle, ms)

        monkeypatch.setattr(kernel, "WaitForSingleObject", wait_once)

    before = len(world.events)
    assert job.request() == "" and world.events[before:] == [("terminate", 500)]
    assert not job.settle(0) and not job.unknowable, "the refused read did not erase the first census"
    assert not world.unread and failed == ([1007] if unread == "wait" else [])
    assert not job.settle(0) and ("release", 1007) not in world.events, "the held process has not signalled"
    assert job.settle(0) and world.events[-3:] == [("query", 500, 1), ("release", 1007), ("close", 500)]


def test_a_live_jobs_read_holds_nothing_and_takes_no_census_so_a_birth_before_its_stop_is_no_gap(job_abi):
    """Activity's read of a running Job counts it once: no list, no handle held, no census. A process born after
    that read and before a stop is that stop's census's own, held and awaited with the rest, and the Job settles."""
    world = job_abi
    world.members = {7: 1}
    job = jobs.WorkerJob(None)
    assert job.members() == 1 and world.events == [("query", 500, 1)] and job._proof.held == {}
    world.members[8] = 1  # born naturally, before any stop
    assert job.request() == "" and set(job._proof.held) == {7, 8}
    assert job.settle(0) is True and ("close", 500) in world.events


def test_panic_asks_a_job_without_its_lock_and_never_closes_its_handle_after(job_abi):
    """Panic's request reads nothing (no census, list or count) and waits on no lock."""
    world = job_abi
    job = jobs.WorkerJob(None)
    answered = []
    with job._lock:  # an owner mid-read: Panic never waits on it
        asking = threading.Thread(target=lambda: answered.append(job.panic_request()))
        asking.start()
        asking.join(5)
    assert answered == [""] and world.events == [("terminate", 500)] and jobs._PANIC
    assert not job.settle(0) and not job.settled
    assert world.events == [("terminate", 500)], "Panic cannot make a post-terminate read into exit proof"


def test_panic_asks_every_unsettled_job_but_one_a_live_roots_backstop_owns(job_abi):
    world = job_abi
    dead_root, live_root, kept = jobs.WorkerJob(None), jobs.WorkerJob(None), jobs.kept_job()
    live_root.panic_deferred = True  # ``request_worker_stop``: its own backstop asks it after the owners' window
    assert jobs.panic_stop_worker_jobs() == {"requested": True, "scope": "worker_jobs", "jobs": 2}
    assert world.events == [("terminate", dead_root._handle), ("terminate", kept._handle)] == [
        ("terminate", 500), ("terminate", 502)], "the dead root's and the kept Job, never the live root's"
    assert world.created[2] == (502, False) and jobs.kept_job() is kept, "one kept Job, refusing breakaway"


def test_a_panic_that_found_no_job_still_latches_so_no_kept_job_is_created_after_it(job_abi, monkeypatch):
    """Panic before the generation's first kept start: it latches though no Job was there to ask, so a kept start
    after it finds no kept-services Job to be born in and is refused unborn; a settled one is never handed out."""
    world, births = job_abi, []
    monkeypatch.setattr(jobs, "_KeptPopen", lambda *args, **kwargs: births.append(args))
    assert jobs.panic_stop_worker_jobs() == {"requested": True, "scope": "worker_jobs", "jobs": 0} and jobs._PANIC
    with pytest.raises(OSError, match="can be created here") as caught:
        jobs.kept_popen(_MARKER)(["svc"])
    assert caught.value.process_not_started is True and births == [] and world.created == []
    jobs._KEPT.append(SimpleNamespace(settled=True))  # an Update's fence settled the generation's one before Panic
    assert jobs.kept_job() is None and jobs._KEPT == [] and world.created == []


def test_a_job_published_after_panics_latch_asks_its_own_end_at_its_creation(job_abi):
    """A gated spawn racing Panic can publish its Job after Panic's sweep read the registry: created after the latch, it
    asks its own end at once, wait-free, so the child at its gate is never released uncovered. The control: a Job
    created before the latch asks nothing at its creation; the sweep asks it, once."""
    world = job_abi
    before = jobs.WorkerJob(None)
    assert world.events == [], "no latch: its creation asks nothing"
    assert jobs.panic_stop_worker_jobs()["jobs"] == 1 and world.events == [("terminate", 500)]
    after = jobs.WorkerJob(None)
    assert world.events == [("terminate", 500), ("terminate", 501)] and jobs._UNSETTLED == {
        id(before): before, id(after): after}, "both unsettled until a read settles them"


def test_the_generations_own_stop_ends_its_kept_job_or_says_why_not(job_abi, monkeypatch):
    """While its end is unconfirmed the asked Job stays the generation's and no kept start is born (refused unborn);
    once it settles, a start whose fresh Job cannot be created is refused too, never given the settled one."""
    world = job_abi
    assert jobs.stop_kept_job(time.monotonic()) is None and world.created == [], "no kept Job: nothing to end"
    kept = jobs.kept_job()
    world.members = {9: None}  # a kept service that does not end
    own = SimpleNamespace(_generation_job=kept, _launch_job=SimpleNamespace(settle=lambda timeout: True))
    jobs._LAUNCHES.update(own=own, other=SimpleNamespace(_generation_job=None))
    assert jobs.stop_kept_job(time.monotonic()) == {
        "state": "unconfirmed", "error": "a member of the kept-services Job has not exited"}
    assert set(jobs._LAUNCHES) == {"own", "other"}, "an unconfirmed end forgets no launch"
    births = []
    monkeypatch.setattr(jobs, "_KeptPopen", lambda *args, **kwargs: births.append(args))
    assert kept.ending and jobs.kept_job() is kept and not kept.settled
    with pytest.raises(OSError, match="has not settled") as caught:
        jobs.kept_popen(_MARKER)(["svc"])
    assert caught.value.process_not_started is True and births == []
    world.members[9] = 0  # it ended
    assert jobs.stop_kept_job(time.monotonic()) is None and kept.settled and ("close", 500) in world.events
    assert jobs.held_launch("own") is own, "ending the generation cannot evict a launch's positive witness"
    create = platform_layer.create_kill_on_close_job
    monkeypatch.setattr(platform_layer, "create_kill_on_close_job", lambda **options: None)
    with pytest.raises(OSError, match="can be created here"):
        jobs.kept_popen(_MARKER)(["svc"])
    assert jobs.kept_job() is None and jobs._KEPT == [] and births == [], "never the settled one"
    monkeypatch.setattr(platform_layer, "create_kill_on_close_job", create)
    assert jobs.kept_job() is not kept and world.created[-1] == (501, False), "the next start gets a fresh one"


def test_a_failed_replacement_cannot_hide_an_older_launchs_exit_debt(job_abi, monkeypatch):
    job_abi.members.clear()  # the older generation's own Job is already empty; its retained launch proof is not
    group = jobs.kept_job()
    confirmed = [False]
    witness = SimpleNamespace(settle=lambda _: confirmed[0])
    jobs._LAUNCHES["older"] = SimpleNamespace(_generation_job=group, _launch_job=witness)
    assert group.settle(0.0)
    monkeypatch.setattr(platform_layer, "create_kill_on_close_job", lambda **_: None)
    assert jobs.kept_job() is None
    assert jobs.stop_kept_job(time.monotonic() + 1, within_deadline=True) == {
        "state": "unconfirmed", "error": "kept launch exit unconfirmed: older"}
    confirmed[0] = True
    assert jobs.stop_kept_job(time.monotonic() + 1, within_deadline=True) is None
    assert jobs.held_launch("older")._launch_job is witness, "the ledger publisher still owns the handoff"
    assert not any(event[0] == "terminate" for event in job_abi.events)


def test_an_updates_expired_census_does_not_signal_or_freeze_a_running_job(job_abi, monkeypatch):
    clock = [100.0]
    group = jobs.kept_job()
    witness = jobs._JobWitness(510, containing=group)
    monkeypatch.setattr(jobs, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    jobs._LAUNCHES["kept"] = SimpleNamespace(_generation_job=group, _launch_job=witness)
    hold = witness._hold

    def slow_census():
        result = hold()
        clock[0] += 1
        return result

    monkeypatch.setattr(witness, "_hold", slow_census)
    reply = jobs.stop_kept_job(101.0, within_deadline=True)
    assert reply["state"] == "unconfirmed" and not group.ending
    assert not any(event[0] == "terminate" for event in job_abi.events)
    assert witness._proof.total is None and not witness.unknowable
    assert jobs.stop_kept_job(110.0, within_deadline=True) is None


def test_panic_asks_a_gated_workers_exact_job_after_the_owners_window_and_its_root_only_on_refusal():
    """``request_worker_stop`` defers the Job to its backstop, whose request is the Job's (``scope`` job); a refused
    Job request falls back to the owned root handle. Closing the stop channel of an exited root keeps that
    backstop: the root's exit is not its Job's."""
    from supervisor import worker_process

    for refusal in ("", "TerminateJobObject returned false"):
        job, kills = _WorkerJobDouble(panic_error=refusal), []
        proc = _Proc(31, alive=True, job=job)
        proc._popen = SimpleNamespace(kill=lambda: kills.append(31))
        proc._ouroboros_stop_socket = SimpleNamespace(send=lambda data: None, close=lambda: None)
        reply = worker_process.request_worker_stop(proc)
        backstop = proc._ouroboros_stop_backstop
        proc.exitcode = 1
        worker_process.close_worker_stop_channel(proc)
        assert job.panic_deferred and proc._ouroboros_stop_backstop is backstop
        backstop.cancel()  # this test runs it now
        backstop.join(5)
        fired = job.panics
        backstop.function()
        assert job.panics == fired + 1
        if refusal:
            assert kills and reply["native_request"]["job_error"] == refusal and reply["native_request"]["requested"]
        else:
            assert kills == [] and reply["native_request"] == {"requested": True, "error": "", "scope": "job"}


_MARKER = "OURO_LAUNCH_SCOPE_" + "a" * 32  # a minted launch marker's grammar


def test_each_supervised_launch_takes_its_rule_in_and_outside_a_gated_worker(monkeypatch):
    """On Windows outside a worker (the server, an inline carrier's included) a kept service is born in the
    kept-services Job and its own. Inside a gated worker, whose strict Job ends all it starts, its server starts a kept
    service (with the start's durable receipt) and a daemon root is refused unborn. Any other launch, and every one on
    POSIX, keeps the plain Popen: inside a worker its Job already holds it."""
    from ouroboros import launch_custody, worker_starts

    monkeypatch.setattr(jobs, "kept_popen", lambda scope_marker: ("kept", scope_marker))
    monkeypatch.setattr(worker_starts, "server_popen", lambda *args: ("server", *args))
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    assert launch_custody.worker_job_popen("service:web", "session", _MARKER) is None
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    for purpose in ("service:web", "workspace_service:web"):
        assert launch_custody.worker_job_popen(purpose, "session", _MARKER) == ("kept", _MARKER)
    for purpose, scope in (("service:web", "task"), ("tool:run", "task"), ("claudexor_daemon", "daemon")):
        assert launch_custody.worker_job_popen(purpose, scope, _MARKER) is None
    monkeypatch.setattr(jobs, "_ENTERED", ["pipe"])  # ``enter_worker_job``: inside a gated worker
    receipt = object()
    assert launch_custody.worker_job_popen("service:web", "session", _MARKER, receipt) == (
        "server", "service:web", _MARKER, receipt)
    for purpose, scope in (("service:web", "task"), ("tool:run", "task"), ("", "task")):
        assert launch_custody.worker_job_popen(purpose, scope, _MARKER) is None, "its worker's Job holds it"
    refused = launch_custody.worker_job_popen("claudexor_daemon", "daemon")
    with pytest.raises(OSError, match="only its server starts one") as caught:
        refused(["engine"], creationflags=0)
    assert caught.value.process_not_started is True


@pytest.mark.parametrize("generation", ["absent", "asked-to-end"])
def test_an_inline_kept_start_without_a_live_kept_services_job_is_refused_unborn_never_born_plain(
        native_guard, monkeypatch, tmp_path, generation):
    """Outside a worker (the server, an inline carrier's included) a kept service start whose kept-services Job
    cannot be created, or whose asked one has not settled, is refused before any birth: its duty is discharged on
    that proof, no plain Popen runs in its place and no custody row is written."""
    from ouroboros import install_identity, owner_pause, process_custody, tool_custody

    births, confirmed = [], []

    def trap(name):
        def born(*args, **kwargs):
            births.append(name)
            raise AssertionError(f"{name} ran in place of a refused kept start")

        return born

    ended = SimpleNamespace(ending=True, settle=lambda timeout: False)
    # Its drive root's ownership is read on this host first: an install's first touch takes its file lock with this
    # host's own primitive, which the Windows faked below does not have; the refusal under test comes after it.
    install_identity.require_owned_root(tmp_path)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(jobs, "kept_job", lambda *, create=True: None if generation == "absent" else ended)
    monkeypatch.setattr(jobs, "_KeptPopen", trap("kept birth"))
    monkeypatch.setattr(subprocess, "Popen", trap("plain Popen"))
    monkeypatch.setattr(process_custody, "record_process", trap("custody row"))
    monkeypatch.setattr(owner_pause, "operation_start", lambda source=None, wait=True: contextlib.nullcontext())
    monkeypatch.setattr(tool_custody, "external_handoff", lambda kind: lambda: confirmed.append(kind))
    with pytest.raises(OSError, match="can be created here" if generation == "absent" else "has not settled") as caught:
        process_custody.spawn_supervised(["svc"], drive_root=tmp_path, purpose="service:web", scope="session",
                                         owner_task_id="task-a", scope_marker=_MARKER, cwd=str(tmp_path),
                                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    assert caught.value.process_not_started is True and births == [] and confirmed == ["supervised_process"]


class _End:
    """One end of a gated worker's private start pipe (``ctx.Pipe``) or emergency socket pair (``socket.socketpair``):
    what its gate was sent (``sent``) and how often it closed."""

    def __init__(self):
        self.closed, self.sent = 0, []

    def close(self):
        self.closed += 1

    def sendall(self, data):
        self.sent.append(data)


@pytest.mark.parametrize("lingers", [False, True], ids=["ends-at-its-kill", "outlives-its-kill"])
def test_a_refused_worker_job_admits_no_work_and_starts_no_child_per_tick(native_guard, monkeypatch, lingers):
    """A Windows spawn child waits at its gate (``worker_starts.worker_entry``). When its own Job is refused there,
    its own handle ends it, both ends of its start pipe close and every later spawn refuses before starting anything,
    so a health tick does not start a child (or a pipe) each time; a child lost at birth is no refusal. In no Job, a
    child still alive after that kill is carried (``_UNCONFIRMED_EXITS``) until that handle proves its end: no PID."""
    from multiprocessing.context import SpawnContext

    from ouroboros import worker_starts
    from supervisor import worker_process

    class Gate:  # a spawned child, still at its gate unless lost at birth
        pid, sentinel = 2147483301, 99

        def __init__(self, alive):
            self.alive, self.kills = alive, 0

        def start(self):
            pass

        def is_alive(self):
            return self.alive

        def kill(self):
            self.kills, self.alive = self.kills + 1, self.alive and lingers

        def join(self, timeout=None):
            pass

    class Spawn(SpawnContext):
        def __init__(self, alive):
            self.alive, self.started, self.pipes = alive, [], []

        def Pipe(self):  # noqa: N802 - the context's own name
            self.pipes.append((_End(), _End()))
            return self.pipes[-1]

        def Process(self, target, args):  # noqa: N802 - the context's own name
            assert args[2] is self.pipes[-1][1], "the child gets its own end of the start pipe"
            self.started.append((target, Gate(self.alive)))
            return self.started[-1][1]

    def refused(_process_handle):
        raise OSError(5, "Access is denied")

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(jobs, "WorkerJob", refused)
    monkeypatch.setattr(worker_process, "_JOB_REFUSED", [])
    with pytest.raises(OSError, match="Access is denied"):
        worker_process.spawn_worker_process(Spawn(alive=False), 0, None, None, "repo", "drive")
    assert worker_process._JOB_REFUSED == [], "a child lost at birth is no refusal"
    ctx = Spawn(alive=True)
    with pytest.raises(OSError, match="Access is denied"):
        worker_process.spawn_worker_process(ctx, 0, None, None, "repo", "drive")
    [(target, gate)] = ctx.started
    assert target is worker_starts.worker_entry and gate.kills == 1 and gate.alive is lingers, "asked at its gate"
    assert [slot.proc for slot in workers._UNCONFIRMED_EXITS] == ([gate] if lingers else [])
    if lingers:
        assert lifecycle.stop_worker_job(gate) is True and gate.kills == 1 and not lifecycle.worker_exited(gate)
    assert [(ends[0].closed, ends[1].closed) for ends in ctx.pipes] == [(1, 1)], "no end of its pipe stays open"
    with pytest.raises(OSError, match="this server's Windows worker Job was refused: OSError: .*Access is denied"):
        worker_process.spawn_worker_process(ctx, 1, None, None, "repo", "drive")
    assert len(ctx.started) == len(ctx.pipes) == 1, "no child or pipe per tick"


@pytest.mark.parametrize(("settles", "panic"), [(False, False), (True, False), (False, True)],
                         ids=["job-unconfirmed", "job-settled", "panic-latched-and-its-job-refuses-its-end"])
def test_a_gated_spawn_failing_after_its_job_holds_it_carries_the_child_while_that_job_is_unconfirmed(
        native_guard, monkeypatch, settles, panic):
    """A gated child its own Job already holds can still fail its start: its start channel's thread cannot start, or
    Panic latched before its gate opened (Panic may have read its children and Jobs before these were published), so
    its gate never opens and it runs nothing. The spawn asks that Job to end it, never its PID, and its own handle when
    the Job refuses its end (an API error), closes both ends of that channel, and while the Job stays unconfirmed the
    child holds no slot, so the stop and Update census carry it (``_UNCONFIRMED_EXITS``). It is no Job refusal; a
    settled Job is not carried. The control: without Panic its gate opens (its pid is sent) before the failure."""
    import socket
    from multiprocessing.context import SpawnContext

    from ouroboros import server_control, worker_starts
    from supervisor import worker_process

    refused = "[WinError 5] Access is denied" if panic else ""  # TerminateJobObject's API error
    job = _WorkerJobDouble(settles_on=1 if settles else None, request_error=refused)

    class Gate:  # a spawned child its own Job holds; it ends on that Job's request only when ``settles``
        pid, sentinel = 2147483300, 99

        def __init__(self):
            self.alive, self.kills = True, 0

        def start(self):
            pass

        def is_alive(self):
            return self.alive

        def kill(self):
            self.kills += 1

        def join(self, timeout=None):
            self.alive = self.alive and not (settles and job.requests)

    gate, ends, emergency, served = Gate(), (_End(), _End()), (_End(), _End()), []

    class Spawn(SpawnContext):
        def Pipe(self):  # noqa: N802 - the context's own name
            return ends

        def Process(self, target, args):  # noqa: N802 - the context's own name
            return gate

    def unserved(proc, conn):
        assert proc is gate and conn is ends[0]
        served.append(proc)
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(jobs, "WorkerJob", lambda _process_handle: job)
    monkeypatch.setattr(worker_starts, "serve", unserved)
    monkeypatch.setattr(worker_process, "_JOB_REFUSED", [])
    monkeypatch.setattr(socket, "socketpair", lambda: emergency)
    monkeypatch.setattr(server_control, "_restart_stop_requested", panic)
    with pytest.raises(OSError if panic else RuntimeError, match="never released" if panic else "can't start new"):
        worker_process.spawn_worker_process(Spawn(), 0, None, None, "repo", "drive")
    opened = [] if panic else [gate.pid.to_bytes(4, "little")]
    assert emergency[0].sent == opened and served == ([] if panic else [gate]), "after Panic its gate stays shut"
    assert job.requests == 1 and gate.kills == int(panic) and worker_process._JOB_REFUSED == []
    assert [end.closed for end in ends + emergency] == [1, 1, 1, 1], "no end of either channel stays open"
    assert [slot.proc for slot in workers._UNCONFIRMED_EXITS] == ([] if settles else [gate])


@pytest.fixture
def kept_launch(native_guard, monkeypatch):
    """A kept start's Win32 creation boundary (``_KeptPopen._execute_child``) without a real process or handle: the
    generation's kept-services Job is ``world.generation`` (handle 55), a launch's own Job is 66."""
    world = SimpleNamespace(events=[], launches=[], refuse=False, pipe_error=False,
                            generation=SimpleNamespace(_handle=55, _lock=threading.Lock(), ending=False))

    class Child(jobs._KeptPopen):
        def __init__(self, cmd, *, generation_job, launch="", creationflags=0):
            self._generation_job = generation_job
            self._ouroboros_launch, self._publication_pending = launch, True
            world.launches.append(launch)
            self._execute_child(cmd, None, None, True, (), "C:/workspace", {"EXAMPLE": "present"},
                                None, creationflags, False, 10, 11, 12, 13, -1, 13)

        def _filter_handle_list(self, handles):
            return sorted(set(handles))

        def _close_pipe_fds(self, *_args):
            world.events.append(("close-pipe-ends",))
            if world.pipe_error:
                raise OSError("pipe cleanup failed")

        def __del__(self):
            pass  # no real Popen finalizer may observe a fixture handle

    def create(executable, args, cwd, env, startup, handles, inherit, flags, job_list):
        assert (executable, args, cwd, env) == (None, "svc", "C:/workspace", {"EXAMPLE": "present"})
        assert (startup.dwFlags, startup.hStdInput, startup.hStdOutput, startup.hStdError) == (0x100, 10, 13, 13)
        assert inherit and handles == [10, 13]
        world.events.append(("create-in-jobs", flags, job_list))
        if world.refuse:
            raise OSError("job list refused")
        return SimpleNamespace(hProcess=77, hThread=78, dwProcessId=4242)

    def own_job(*, allow_breakaway=False, kill_on_close=True):
        world.events.append(("create-job", allow_breakaway, kill_on_close))
        return 66

    monkeypatch.setattr(jobs, "_KeptPopen", Child)
    monkeypatch.setattr(jobs, "_create_process_in_jobs", create)
    monkeypatch.setattr(jobs, "kept_job", lambda *, create=True: world.generation)
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(
        list2cmdline=subprocess.list2cmdline, STARTF_USESTDHANDLES=0x100, Handle=int,
        STARTUPINFO=lambda: SimpleNamespace(dwFlags=0, lpAttributeList={})))
    monkeypatch.setattr(platform_layer, "job_members_running", lambda job, held: False)  # only the birth ABI is tested
    monkeypatch.setattr(platform_layer, "job_process_counts", lambda job: (1, 0))
    monkeypatch.setattr(platform_layer, "subprocess_hidden_kwargs", lambda: {"creationflags": 0x08000000})
    monkeypatch.setattr(platform_layer, "create_kill_on_close_job", own_job)
    monkeypatch.setattr(platform_layer, "close_job", lambda job: world.events.append(("close-job", job)))
    monkeypatch.setattr(platform_layer, "terminate_job", lambda job: world.events.append(("stop-job", job)) or "")
    monkeypatch.setattr(platform_layer, "_kernel32", SimpleNamespace(
        CloseHandle=lambda handle: world.events.append(("close-thread", handle))),
        raising=False)
    return world


def test_a_kept_service_is_born_in_its_generations_job_and_its_own_neither_permitting_breakaway(kept_launch):
    """The server's kept start is born at CreateProcessW in the generation's kept-services Job, then its own (no
    kill-on-close, so one stop or a failed publication ends it alone), window hidden, no breakaway asked or
    permitted, held by its launch id."""
    from ouroboros.process_census import launch_id

    world = kept_launch
    proc = jobs.kept_popen(_MARKER)(["svc"], creationflags=0x200)
    assert (proc.pid, proc._handle, proc._ouroboros_job) == (4242, 77, 66)
    assert world.events == [("create-job", False, False), ("create-in-jobs", 0x200 | 0x08000000, (55, 66)),
                            ("close-thread", 78), ("close-pipe-ends",)]
    assert world.launches == [launch_id(_MARKER)] and world.launches[0]


@pytest.mark.parametrize("generation", ["absent", "asked-to-end", "settled-now"])
def test_a_kept_start_without_a_live_generation_job_is_refused_unborn_or_takes_a_fresh_one(kept_launch, monkeypatch,
                                                                                          generation):
    """No kept-services Job can be created here, or the one asked to end has not settled: refused unborn, nothing
    created and no plain start in its place. One that settles at this start is replaced by a fresh one."""
    world = kept_launch
    fresh = SimpleNamespace(_handle=56, _lock=threading.Lock(), ending=False)

    def settle(timeout):
        world.events.append(("settle", timeout))
        return generation == "settled-now"

    ended = SimpleNamespace(_handle=55, _lock=threading.Lock(), ending=True, settle=settle)
    answers = {"absent": [None], "asked-to-end": [ended], "settled-now": [ended, fresh]}[generation]
    monkeypatch.setattr(jobs, "kept_job", lambda *, create=True: answers.pop(0))
    if generation == "settled-now":
        proc = jobs.kept_popen(_MARKER)(["svc"])
        assert (proc.pid, proc._ouroboros_job) == (4242, 66) and answers == []
        assert world.events[:3] == [("settle", 0.0), ("create-job", False, False),
                                    ("create-in-jobs", 0x08000000, (56, 66))]
        return
    with pytest.raises(OSError, match="can be created here" if generation == "absent" else "has not settled") as caught:
        jobs.kept_popen(_MARKER)(["svc"])
    assert caught.value.process_not_started is True and answers == [] and world.launches == []
    assert world.events == ([] if generation == "absent" else [("settle", 0.0)])


@pytest.mark.parametrize("refused", [True, False], ids=["create-refused", "cleanup-after-birth"])
def test_a_kept_start_distinguishes_no_child_from_abort_after_create(kept_launch, refused):
    kept_launch.refuse, kept_launch.pipe_error = refused, not refused
    with pytest.raises(OSError, match="job list refused" if refused else "pipe cleanup failed") as caught:
        jobs.kept_popen(_MARKER)(["svc"])
    assert caught.value.process_not_started is refused
    assert sum(event[0] == "create-in-jobs" for event in kept_launch.events) == 1, "no fallback birth"
    assert (("stop-job", 66) in kept_launch.events) is (not refused)
    if refused:
        assert kept_launch.events[-1] == ("close-job", 66) and jobs._LAUNCHES == {}
    else:
        assert jobs.held_launch(kept_launch.launches[0])._ouroboros_job == 66
        assert ("close-job", 66) not in kept_launch.events, "a failed birth is retained until proved ended"


@pytest.mark.parametrize("why", ["generation-ended", "fenced-at-birth", "panic"])
def test_a_kept_start_after_its_generations_end_or_panic_never_runs_on(kept_launch, why):
    """An Update's fence or the generation's stop ended its kept-services Job, or asked it to end once this start had
    taken it (``WorkerJob.request``, under the lock its birth takes): nothing is created, unborn. Panic's request
    reached that Job before this birth: born, its own Job ends it at once, and it is not called unborn."""
    world = kept_launch
    if why == "panic":
        jobs._PANIC.append(True)
    elif why == "fenced-at-birth":
        @contextlib.contextmanager
        def requested():  # the fence's request ran between this start's check and its birth
            world.generation.ending = True
            yield

        world.generation._lock = requested()
    else:
        world.generation._handle = None
    with pytest.raises(OSError, match="Panic stopped" if why == "panic" else "kept-services Job has ended") as caught:
        jobs.kept_popen(_MARKER)(["svc"])
    assert caught.value.process_not_started is (why != "panic")
    assert sum(event[0] == "create-in-jobs" for event in world.events) == (why == "panic")
    assert (("stop-job", 66) in world.events) is (why == "panic")
    assert (("close-job", 66) in world.events) is (why != "panic")


@pytest.mark.parametrize("consume", ["acknowledged", "assignment_exited"])
def test_a_later_birth_never_preempts_the_stopped_launchs_witness(job_abi, monkeypatch, consume):
    """Even a durably settled launch may still owe the starting worker the exact exit proof."""
    from ouroboros.process_census import launch_id

    def popen_init(self, cmd, *, job):  # the Win32 creation boundary has its own test above
        self._child_created = False  # no Popen finalizer acts on this double
        self._launch_job = jobs._JobWitness(job)
        jobs._LAUNCHES[self._ouroboros_launch] = self

    monkeypatch.setattr(subprocess.Popen, "__init__", popen_init)
    a, b, lost = (launch_id("OURO_LAUNCH_SCOPE_" + letter * 32) for letter in "abc")
    first = jobs._KeptPopen(["a"], generation_job=None, launch=a, job=101)
    current = [True]
    first._consumer = lambda: current[0]
    job_abi.members = {}
    assert jobs.launch_members(a) == 0  # the wrapper and its entire Job ended naturally
    jobs.release_settled_launch(a, published=True)
    assert jobs.held_launch(a) is first, "a start still publishing cannot lose its witness"
    first._publication_pending = False
    jobs.release_settled_launch(a, published=True)
    peer = jobs._KeptPopen(["b"], generation_job=None, launch=b, job=102)
    assert jobs.stop_launch(a, 0.0) is True and jobs.stop_launch(lost, 0.0) is None
    assert jobs.held_launch(a) is first and jobs.held_launch(b) is peer
    assert not [event for event in job_abi.events if event[0] == "terminate"]
    if consume == "assignment_exited":
        current[0] = False
    else:
        first._consumer = None
    jobs.release_settled_launch(a)
    assert jobs._LAUNCHES == {b: peer}, "a new assignment keeps no historical launches"


@pytest.mark.parametrize("gap", ["none", "member-unreadable", "list-cut"])
def test_one_launch_witness_retains_members_and_gaps_across_stops(job_abi, gap):
    """A second stop or a zero native process count cannot erase an unknown member from the first census."""
    world = job_abi
    world.members = {9: 2, **({8: 1} if gap == "member-unreadable" else {})}
    world.cut = int(gap == "list-cut")
    world.refused = {8: 5} if gap == "member-unreadable" else {}
    witness = jobs._JobWitness(510)
    assert ("unreadable" in witness.request()) is (gap != "none")
    assert not witness.settle(0.0), "nonblocking stop window is exhausted before the held process signals"
    assert witness._proof.held[9] == 1009 and ("release", 1009) not in world.events
    world.cut = 0
    world.members[9] = 0
    assert jobs.job_process_counts(510)[1] == 0  # the holder must supply the missing proof, not the count
    assert witness.request() == ""
    assert witness.members() == (0 if gap == "none" else -1)
    assert witness.settled is (gap == "none")
    assert (world.events.count(("release", 1009)), world.events.count(("close", 510))) == (
        (1, 1) if gap == "none" else (0, 0))


@pytest.mark.parametrize("observe_first", ["activity", "sweep", "settle"])
def test_a_kept_job_cannot_confirm_natural_exit_after_an_unreadable_member_delists(
        job_abi, monkeypatch, tmp_path, observe_first):
    from ouroboros import launch_custody, owned_shutdown

    world = job_abi
    world.members, world.refused = {8: 1}, {8: 5}
    # Accounting no longer counts the exiting process as active, while the PID list still names it.
    monkeypatch.setattr(platform_layer, "job_process_counts", lambda handle: (1, 0))
    witness = jobs._JobWitness(510)
    row = {"pid": 8, "purpose": "service:web", "scope": "session", "scope_marker": _MARKER}
    launch = launch_custody.pc.custody_record_id(row)
    proc = SimpleNamespace(_launch_job=witness, _publication_pending=False, _settlement_published=False,
                           _kept_root=tmp_path, _kept_drive=tmp_path, _ouroboros_custody=row, _consumer=None)
    jobs._LAUNCHES[launch] = proc
    published = []
    monkeypatch.setattr(owned_shutdown, "installation_root", lambda _: tmp_path)
    monkeypatch.setattr(launch_custody, "read_custody", lambda *a, **kw: SimpleNamespace(rows=[], records=[]))
    monkeypatch.setattr(launch_custody.pc, "_read_ledger_strict", lambda _: (True, [row]))
    monkeypatch.setattr(launch_custody, "_publish_job_exit", lambda *args: published.append(args) or None)

    if observe_first == "activity":
        assert launch_custody.job_observations(tmp_path, {launch}) == {launch: "unknown"}
    elif observe_first == "sweep":
        launch_custody.retire_settled_jobs(tmp_path)
    else:
        assert not witness.settle(0)
    assert world.events == [("query", 510, 3), ("open", 8)]

    world.members.clear()  # delisted naturally, with no signalled handle to prove its exit
    launch_custody.retire_settled_jobs(tmp_path)
    assert launch_custody.job_observations(tmp_path, {launch}) == {launch: "unknown"}
    assert published == [] and jobs.held_launch(launch) is proc and not witness.settled
    assert not witness.ending and witness.unknowable
    assert witness.request() == "", "the first ordinary stop is still requested"
    assert world.events[-1] == ("terminate", 510) and not witness.settle(0)
    assert ("close", 510) not in world.events


@pytest.mark.parametrize("first", ["generation", "launch", "generation-with-no-prepin-budget"])
def test_an_enclosing_job_stop_never_publishes_a_delisted_launch_as_exited(job_abi, monkeypatch, tmp_path, first):
    """Run the real group stop, individual ledger stop and passive sweep. Both native Job lists/counts go empty
    at the first signal; the process handle is still unsignalled. K-first needs a J census *before* K's signal;
    J-first must keep its independent census even when K's late census finds nothing. An expired pre-pin budget
    must not let a later individual stop or passive sweep manufacture an exit receipt from the now-empty list.
    """
    from ouroboros import launch_custody, owned_shutdown

    world = job_abi
    world.members, world.delist_on_stop = {9: None}, True
    clock = [1.0]
    monkeypatch.setattr(jobs, "time", SimpleNamespace(monotonic=lambda: clock[0],
                                                     sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)))
    group = jobs.kept_job()
    witness = jobs._JobWitness(510, containing=group)
    assert witness._lock is group._lock, "a new J proof cannot interleave with K's first signal"
    row = {"pid": 9, "purpose": "service:web", "scope": "session", "scope_marker": _MARKER}
    launch = launch_custody.pc.custody_record_id(row)
    proc = SimpleNamespace(_generation_job=group, _launch_job=witness,
                           _publication_pending=False, _settlement_published=False,
                           _kept_root=tmp_path, _kept_drive=tmp_path, _ouroboros_custody=row, _consumer=None)
    proc.stop_launch = lambda timeout: jobs._KeptPopen.stop_launch(proc, timeout)
    jobs._LAUNCHES[launch] = proc
    published = []
    monkeypatch.setattr(owned_shutdown, "installation_root", lambda _: tmp_path)
    monkeypatch.setattr(launch_custody, "read_custody", lambda *a, **kw: SimpleNamespace(rows=[], records=[]))
    monkeypatch.setattr(launch_custody.pc, "_read_ledger_strict", lambda _: (True, [row]))
    monkeypatch.setattr(launch_custody.pc, "latest_launch_row", lambda _, entry: entry)
    monkeypatch.setattr(launch_custody, "_publish_job_exit",
                        lambda drive, entry, deadline: published.append(entry) or {**entry, "windows_job_settled": True})

    def stop_one():
        return launch_custody.stop_windows_kept(tmp_path, row, time.monotonic())

    if first == "launch":
        assert stop_one() is None and group.ending is False
    missed = first == "generation-with-no-prepin-budget"
    assert jobs.stop_kept_job(clock[0] if missed else clock[0] + 0.1)["state"] == "unconfirmed"
    first_signal = world.events.index(("terminate", 510 if first == "launch" else 500))
    assert (("query", 510, 3) in world.events[:first_signal]) is not missed
    assert group.settled is (first == "launch"), "K's late census can miss the member J is still awaiting"
    assert stop_one() is None
    launch_custody.retire_settled_jobs(tmp_path)
    assert published == []
    assert launch_custody.job_observations(tmp_path, {launch}) == {launch: "unknown" if missed else "live"}

    world.members[9] = 0  # this signals the held object, not merely the already empty Job list
    again = jobs.stop_kept_job(clock[0])
    assert group.settled and (again is not None) is missed
    result = stop_one()
    if missed:
        assert result is None and published == [] and witness.unknowable
        assert not any(event[:2] == ("query", 510) for event in world.events), "never certify with a late census"
    else:
        assert result["windows_job_settled"] is True and published == [row] and witness.settled


# --- a kept launch its crashed server left: settled only by its generation's proven end ------------------------------


def test_a_boot_count_is_read_only_on_windows_from_its_tick_count_never_the_wall_clock(monkeypatch):
    """``GetTickCount64`` (milliseconds since this boot, untouched by clock changes); off Windows nothing is read, and
    a failed read is no count."""
    reads = []
    monkeypatch.setattr(platform_layer, "_kernel32", SimpleNamespace(
        GetTickCount64=lambda: reads.append(1) or 123456), raising=False)
    monkeypatch.setattr(jobs, "sys", SimpleNamespace(platform="darwin"))
    assert jobs.uptime_ms() is None and reads == []
    monkeypatch.setattr(jobs, "sys", SimpleNamespace(platform="win32"))
    assert jobs.uptime_ms() == 123456 and reads == [1]
    monkeypatch.setattr(platform_layer, "_kernel32", SimpleNamespace(), raising=False)
    assert jobs.uptime_ms() is None


def test_a_kept_launch_born_here_records_its_servers_job_name_and_boot_count(monkeypatch, tmp_path):
    """Its durable row carries what its launcher named the Job holding this server and this boot's count at its
    birth; a launch this server does not hold, or a server no launcher named (direct or older), records only what
    it has. The row is written through the real ``record_process``; every identity read is a double."""
    from ouroboros import owned_shutdown, process_census, process_custody, process_identity
    from ouroboros.process_census import launch_id

    monkeypatch.setattr(process_custody, "process_group_id", lambda pid: 0)
    monkeypatch.setattr(process_custody, "process_fingerprint", lambda pid, cmd: {"cmd_sha256": "c"})
    monkeypatch.setattr(process_census, "birth_text", lambda pid: "b")
    monkeypatch.setattr(process_identity, "process_kernel_birth", lambda pid: "k")
    monkeypatch.setattr(owned_shutdown, "record_ledgered_process", lambda root, entry: True)
    monkeypatch.setattr(jobs, "_SERVER_JOB", "this-generation")
    monkeypatch.setattr(jobs, "uptime_ms", lambda: 4321)

    def recorded():
        row = process_custody.record_process(tmp_path, pid=4242, cmd=["svc"], purpose="service:web", scope="session",
                                             scope_marker=_MARKER)
        return {key: row[key] for key in ("server_job", "uptime_ms") if key in row}

    assert recorded() == {}, "a launch this server does not hold"
    jobs._LAUNCHES[launch_id(_MARKER)] = object()
    assert recorded() == {"server_job": "this-generation", "uptime_ms": 4321}
    monkeypatch.setattr(jobs, "_SERVER_JOB", "")
    monkeypatch.setattr(jobs, "uptime_ms", lambda: None)
    assert recorded() == {}


@pytest.mark.parametrize("facts, now, ended, counted", [
    ({"server_job": "retired"}, 9000, True, False),  # its launcher proved that server's Job empty
    ({"server_job": "another"}, 9000, False, False),  # a Job no retirement here proved
    ({"server_job": "another", "uptime_ms": 5000}, 4000, True, True),  # this boot began after its row
    ({"uptime_ms": 5000}, 5000, False, True),  # the same count: no new boot proven
    ({"uptime_ms": 5000}, 9000, False, True),
    ({"uptime_ms": 5000}, None, False, True),  # no count readable now
    ({"uptime_ms": True}, 0, False, False),  # not a count
    ({"uptime_ms": "5000"}, 0, False, False),
    ({}, 0, False, False),  # an older row: neither fact
])
def test_only_its_generations_proven_end_settles_a_kept_launch_no_server_holds(monkeypatch, facts, now, ended,
                                                                                counted):
    """A retirement the launcher proved and named to this server, or a boot count smaller than the one its row saved;
    nothing else (a PID, a session, a deadline) proves it, and no count is read for a row that saved none."""
    from ouroboros import launch_custody

    reads = []
    monkeypatch.setattr(jobs, "_ENDED_JOBS", frozenset({"retired"}))
    monkeypatch.setattr(jobs, "uptime_ms", lambda: reads.append(now) or now)
    assert launch_custody._generation_ended({"pid": 777, **facts}) is ended
    assert bool(reads) is counted


def _crashed_kept(monkeypatch, tmp_path, where, *, retired=False, rebooted=False):
    """A kept launch whose server crashed (door K): its row in its home drive's ledger (this installation's, or a
    fork's) and its record in the installation's ownership set, as ``record_process`` left them, held by no server
    here. ``retired``: its launcher proved that server's Job empty; ``rebooted``: this boot's count is below its
    row's. Real files under ``tmp_path``; no process is read or signalled (its PID may be anyone's here: a real Job,
    its crash and a reboot are the disposable Windows run's)."""
    from ouroboros import owned_shutdown, process_custody
    from ouroboros.utils import append_jsonl

    monkeypatch.setattr(process_custody, "IS_WINDOWS", True)
    monkeypatch.setattr(owned_shutdown, "installation_root", lambda _: tmp_path)
    monkeypatch.setattr(jobs, "_ENDED_JOBS", frozenset({"crashed" if retired else "older"}))
    monkeypatch.setattr(jobs, "uptime_ms", lambda: 4000 if rebooted else 9000)
    home = tmp_path if where == "local" else tmp_path / "state" / "headless_tasks" / "producer" / "data"
    process_custody.ledger_path(home).parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": "2026-12-01T00:00:00+00:00", "pid": 777, "pgid": 777, "purpose": "service:web", "scope": "session",
           "owner_task": "producer", "session_id": "crashed", "fingerprint": {}, "scope_marker": _MARKER,
           "kernel_birth": "", "server_job": "crashed", "uptime_ms": 5000}
    assert append_jsonl(process_custody.ledger_path(home), row)
    assert owned_shutdown.record_ledgered_process(home, row)
    return SimpleNamespace(home=home, row=row, launch=process_custody.custody_record_id(row))


def _named(tmp_path):
    from ouroboros import owned_shutdown

    return {record["record_id"] for record in owned_shutdown.owned_records(tmp_path, strict=True)}


def _settled(home):
    from ouroboros import process_custody

    return [row.get("windows_job_settled") for row in process_custody._read_ledger(home)]


@pytest.mark.parametrize("proof", ["retired", "rebooted", "none"])
@pytest.mark.parametrize("where", ["local", "forked"])
def test_a_crashed_servers_kept_launch_leaves_every_reader_only_by_its_generations_proven_end(
        native_guard, monkeypatch, tmp_path, where, proof):
    """Door K: a server crashed while its kept launch ran, and nothing here holds that launch or may signal its PID.
    The successor's boot sweep settles it by its generation's proven end alone: its proof goes to its own home's
    ledger, its record is forgotten there (a fork's too), and the readers (Activity, Stop, the candidate) and the
    Update fence let it go. With neither fact it stays named and unknown, and blocks the fence, as before."""
    from ouroboros import launch_custody, process_custody

    world = _crashed_kept(monkeypatch, tmp_path, where, retired=proof == "retired", rebooted=proof == "rebooted")
    proven = proof != "none"
    assert launch_custody.unsettled_rows(tmp_path, {"producer"}) == ([] if proven else [(world.row, "unknown")])

    process_custody.reap_orphaned_processes(tmp_path)  # the successor's boot sweep

    assert (world.launch in _named(tmp_path)) is not proven
    assert _settled(world.home) == ([None] if not proven else [] if where == "local" else [True])
    assert launch_custody.unsettled_rows(tmp_path, {"producer"}) == ([] if proven else [(world.row, "unknown")])
    assert launch_custody.quiesce_services(tmp_path, 0.0) == (
        (True, []) if proven else (False, [f"kept_service:{world.launch}"]))


@pytest.mark.parametrize("where", ["local", "forked"])
def test_the_fence_settles_a_crashed_generations_launch_and_keeps_its_proof_while_a_record_names_it(
        native_guard, monkeypatch, tmp_path, where):
    """An Update fence that meets such a launch before any sweep publishes its proof to its home's ledger and is not
    blocked. The proof stays there while the record still names the launch (were it compacted away and the record's
    forget then failed, the record's unsettled copy would be the launch's only row, unknown for ever); the next sweep
    forgets the record from its home, and only then is the proof compacted (a fork's ledger is not this sweep's)."""
    from ouroboros import launch_custody, process_custody

    world = _crashed_kept(monkeypatch, tmp_path, where, retired=True)
    assert launch_custody.quiesce_services(tmp_path, 0.0) == (True, [])
    assert _settled(world.home) == [True] and world.launch in _named(tmp_path)
    process_custody.reap_orphaned_processes(tmp_path)
    assert world.launch not in _named(tmp_path)
    assert _settled(world.home) == ([] if where == "local" else [True])
