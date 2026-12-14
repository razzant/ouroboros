"""Real Windows pool workers in their own Jobs, no model or live installation: a crashed worker's slot reopens
only once every process of its Job has signalled; a kept service a worker asks for through the real service door is
started by its server (``worker_starts``) in the kept-services Job and its own, past its worker's retirement until
the generation's own stop, and ends alone by its own Job once its leader is gone; a start the server does not assign
to that worker runs nothing; and Panic asks a worker's exact Job."""

import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path
from queue import Empty
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.skipif(sys.platform != "win32", reason="native Windows Jobs"),
              pytest.mark.usefixtures("isolated_worker_job_registries")]

_SYNCHRONIZE_QUERY = 0x101000


def _fixture_worker(wid, in_q, out_q, repo_dir, drive_root, custody_session_id, stop_socket, transport_no_proxy):
    """``worker_main`` whose task starts an ordinary child and its grandchild and, asked, a kept service through
    the real service door (its server starts it), then reports their PIDs, or the door's refusal, and returns to its
    loop."""
    from ouroboros import agent, extension_loader
    from ouroboros import platform_layer as platform
    from supervisor import worker_process

    agent.make_agent = lambda **_: SimpleNamespace()
    extension_loader.reload_all = lambda *_args, **_kwargs: None

    def work(_runner, task, *, out_q, drive_root, **_kwargs):
        lock_path = Path(drive_root) / "ordinary-grandchild.lock"
        lock_path.write_bytes(b"1")
        locker = ('import msvcrt,sys,time; f=open(sys.argv[1],"r+b"); '
                  'msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1); print("LOCKED",flush=True); time.sleep(60)')
        child = ('import subprocess,sys,time; '
                 'p=subprocess.Popen([sys.executable,"-c",sys.argv[1],sys.argv[2]], stdout=subprocess.PIPE, '
                 'creationflags=0x08000000); assert p.stdout.readline().strip()==b"LOCKED"; '
                 'print(p.pid,flush=True); time.sleep(60)')
        ordinary = subprocess.Popen([sys._base_executable, "-c", child, locker, str(lock_path)], stdout=subprocess.PIPE,
                                    **platform.subprocess_hidden_kwargs())
        with ordinary.stdout:
            grandchild = int(ordinary.stdout.readline())
        kept_pid, refusal = 0, ""
        if task["kept"]:
            from ouroboros import safety
            from ouroboros.tools import services
            from ouroboros.workspace_executor import service_execution_facts
            from tests._launch_stop_shared import _executor_ctx

            safety.check_safety = lambda *_args, **_kwargs: (True, "")
            root = Path(drive_root)
            (root / "system").mkdir(exist_ok=True)
            ctx, workspace = _executor_ctx(root)
            sleeper = [sys._base_executable, "-u", "-c", "import time;print('READY');time.sleep(60)"]
            raw = services._start_service(ctx, name="worker-job-test", cmd=sleeper, cwd=str(workspace),
                                          keep_alive=True, readiness={"log_contains": "READY", "timeout_sec": 5})
            if raw.startswith("⚠️"):
                refusal = raw
            else:
                result = json.loads(raw)
                assert result["ready"], result
                kept_pid = int(service_execution_facts(result["service_id"])["backend_pid"])
        out_q.put(("fixture", ordinary.pid, grandchild, kept_pid, refusal))

    worker_process.run_worker_task = work
    worker_process._log_worker_crash = lambda _wid, _drive, phase, error, trace: out_q.put(
        ("fixture_error", phase, str(error), trace))
    worker_process.worker_main(wid, in_q, out_q, repo_dir, drive_root, custody_session_id, stop_socket,
                               transport_no_proxy)


@pytest.fixture
def gated(tmp_path, monkeypatch):
    """``start(kept=...)`` spawns one real gated pool worker (``spawn_worker_process``) and runs its fixture task as
    the pool's assignment of that worker, which its server checks before it starts anything the worker asks for
    (``assigned=False``: none). Everything it started ends with the test; a Job handle its own settle did not close
    (Panic leaves it to this process's exit) is closed here, once, by its holder."""
    import _winapi

    from ouroboros import platform_layer as platform
    from ouroboros import platform_process_target as jobs
    from ouroboros import worker_starts
    from supervisor import worker_process, workers
    from tests._shared import stop_socket_sharer

    monkeypatch.setattr(worker_process, "worker_main", _fixture_worker)
    source = worker_starts._source

    def fixture_source(proc, task, generation):  # a raw fixture task: no owner Pause authority row to require
        found = source(proc, task, generation)
        found.task_lifecycle_bound = False
        return found

    monkeypatch.setattr(worker_starts, "_source", fixture_source)
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    ctx = mp.get_context("spawn")
    incoming, outgoing = ctx.Queue(), ctx.Queue()
    world = SimpleNamespace(proc=None, incoming=incoming, handles=[], jobs=[], refusal="")

    def start(*, kept, assigned=True):
        world.proc = proc = worker_process.spawn_worker_process(ctx, 0, incoming, outgoing, tmp_path, tmp_path)
        world.jobs = [(proc._ouroboros_worker_job, proc._ouroboros_worker_job._handle)]
        task = {"type": "fixture", "id": "exec-task", "_phase_generation": "g1", "kept": kept}  # its ctx's task
        monkeypatch.setattr(workers, "RUNNING", {task["id"]: {"worker_id": 0, "phase_generation": "g1", "task": task}}
                            if assigned else {})
        monkeypatch.setattr(workers, "WORKERS", {0: SimpleNamespace(proc=proc, busy_task_id=task["id"])})
        incoming.put(task)
        deadline, seen = time.monotonic() + 60, []
        while True:
            try:
                receipt = outgoing.get(timeout=max(0.1, deadline - time.monotonic()))
            except Empty:
                pytest.fail(f"worker returned no fixture receipt; saw {seen}, exit {proc.exitcode}")
            if isinstance(receipt, tuple) and receipt[:1] in (("fixture",), ("fixture_error",)):
                break
            seen.append(receipt)
        assert receipt[0] == "fixture", receipt
        if (kept_job := jobs.kept_job(create=False)) is not None:
            world.jobs.append((kept_job, kept_job._handle))
        for target in filter(None, receipt[1:4]):
            # Reported PIDs give observational handles only; no signal can use them, even after a test failure.
            world.handles.append(_winapi.OpenProcess(_SYNCHRONIZE_QUERY, False, target))
        world.refusal = receipt[4]
        return world

    world.start = start
    yield world
    proc = world.proc
    backstop = getattr(proc, "_ouroboros_stop_backstop", None)
    if backstop is not None and backstop.ident is not None:
        backstop.join()  # this owned request must finish before pytest restores the generation
    kept_job = jobs.kept_job(create=False)  # its server may have started one before a failed receipt
    if kept_job is not None and kept_job._handle is not None and all(job is not kept_job for job, _ in world.jobs):
        world.jobs.append((kept_job, kept_job._handle))
    for job, raw in world.jobs:
        if not job.settled:
            job.request()
            job.settle(5)
        if not job.settled or jobs._PANIC:  # still open: kill-on-close ends whatever it holds
            job._handle = None
            platform.close_job(raw)
    if proc is not None:
        if proc.is_alive():
            proc.kill()  # the fixture owns this multiprocessing Process and its exact handle
        proc.join(3)
        worker_process.close_worker_stop_channel(proc)
    for handle in world.handles:
        _winapi.CloseHandle(handle)
    for channel in (incoming, outgoing):
        channel.close()
        channel.cancel_join_thread()
    stop_socket_sharer()


def _waits(world):
    """A zero wait on each reported process: 0 signalled, 0x102 (WAIT_TIMEOUT) still running."""
    import _winapi

    return [_winapi.WaitForSingleObject(handle, 0) for handle in world.handles]


def _members(world, job):
    from ctypes import byref, wintypes

    from ouroboros import platform_layer as platform

    found = []
    for handle in world.handles:
        member = wintypes.BOOL()
        assert platform._kernel32.IsProcessInJob(handle, job._handle, byref(member))
        found.append(bool(member.value))
    return found


def _probe_fixture_lock(tmp_path):
    import msvcrt

    with (tmp_path / "ordinary-grandchild.lock").open("r+b") as file:
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


def test_a_crashed_workers_slot_reopens_only_once_every_process_of_its_job_has_signalled(gated, tmp_path,
                                                                                         monkeypatch):
    """The root alone dies; its child and grandchild still run. Recovery asks the exact Job and reads it once per
    health replay; the slot reopens only once its descendants signal and unlock the file. The kept service lives."""
    import _winapi

    from ouroboros import platform_process_target as jobs
    from supervisor import queue, worker_health, workers
    from supervisor.task_reaper import TerminalFileRecoveryPending
    from supervisor.worker_pool_lifecycle import worker_exited

    world = gated.start(kept=True)
    proc = world.proc
    assert _members(world, proc._ouroboros_worker_job) == [True, True, False]
    assert _members(world, jobs.kept_job(create=False)) == [False, False, True]
    proc.kill()
    proc.join(5)
    assert proc.exitcode is not None and _waits(world) == [_winapi.WAIT_TIMEOUT] * 3
    with pytest.raises(OSError):
        _probe_fixture_lock(tmp_path)
    assert not worker_exited(proc)
    slot = workers.Worker(wid=0, proc=proc, in_q=world.incoming, busy_task_id="", reaping=True)
    for name, value in (("DRIVE_ROOT", tmp_path), ("WORKERS", {0: slot}), ("RUNNING", {})):
        monkeypatch.setattr(workers, name, value)
    monkeypatch.setattr(queue, "RUNNING", workers.RUNNING)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **_kw: True)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda _pid: None)
    reopened = []
    def reopen(wid, **kwargs):
        _probe_fixture_lock(tmp_path)  # already free at the release, not only eventually after the test
        reopened.append((wid, kwargs, _waits(world)))

    monkeypatch.setattr(workers, "respawn_worker", reopen)
    job = {"kind": "confirmed_dead_worker", "worker_id": 0, "worker": slot, "task_id": "", "meta": None, "task": {},
           "attempt": 1, "exitcode": proc.exitcode, "drive_root": str(tmp_path), "observed_dead_at": time.time()}
    deadline = time.monotonic() + 10
    while not reopened and time.monotonic() < deadline:
        try:
            worker_health.recover_confirmed_dead_worker(job)
        except TerminalFileRecoveryPending:
            time.sleep(0.05)
    assert reopened == [(0, {"expected_worker": slot}, [_winapi.WAIT_OBJECT_0] * 2 + [_winapi.WAIT_TIMEOUT])]
    assert proc._ouroboros_worker_job.settled and worker_exited(proc)
    assert jobs.stop_kept_job(time.monotonic() + 5) is None
    assert _waits(world)[2] == _winapi.WAIT_OBJECT_0


def test_a_kept_service_outlives_its_workers_retirement_in_the_kept_job_until_the_generations_stop(gated,
                                                                                                    monkeypatch):
    """Started through the real service door inside a gated worker, a kept service is a member of the server's
    kept-services Job and of no worker's. The worker's idle retirement ends its own Job (child and grandchild have
    signalled when the slot is released) and spares the service; the generation's own stop ends it."""
    import _winapi

    from ouroboros import platform_process_target as jobs
    from supervisor import worker_pool_lifecycle as lifecycle
    from supervisor.task_reaper import TerminalFileRecoveryPending

    world = gated.start(kept=True)
    proc, kept = world.proc, jobs.kept_job(create=False)
    assert _members(world, proc._ouroboros_worker_job) == [True, True, False]
    assert _members(world, kept) == [False, False, True]
    world.incoming.put(None)
    proc.join(10)
    assert proc.exitcode == 0 and _waits(world) == [_winapi.WAIT_TIMEOUT] * 3
    slot = SimpleNamespace(wid=0, proc=proc, lane="conversation", process_birth="")
    monkeypatch.setattr(lifecycle, "_idle_retirement_current", lambda *_args: True)
    retired = []
    monkeypatch.setattr(lifecycle, "retire_or_replace_worker", lambda *args, **_kw: retired.append(
        (args, _waits(world))))
    episode = {"worker": slot, "first_stop": True, "token": "fixture"}
    deadline = time.monotonic() + 10
    while not retired and time.monotonic() < deadline:
        try:
            lifecycle.reap_idle_worker(episode)
        except TerminalFileRecoveryPending:
            time.sleep(0.05)
    assert retired == [((0, slot), [_winapi.WAIT_OBJECT_0, _winapi.WAIT_OBJECT_0, _winapi.WAIT_TIMEOUT])]
    assert jobs.stop_kept_job(time.monotonic() + 5) is None and kept.settled
    assert _waits(world)[2] == _winapi.WAIT_OBJECT_0, "the generation's own stop ended it"


def test_each_kept_launch_is_born_in_both_jobs_and_its_own_stop_spares_a_peer_after_its_leader_exits(monkeypatch):
    """In the server, ``kept_popen`` starts a kept service already inside the generation's kept-services Job when
    CreateProcessW returns, before Python holds the process, and in its own Job. Its leader gone, one launch's stop
    ends what its own Job still holds and leaves a peer launch running; the generation's own stop ends that one."""
    import _winapi
    from ctypes import byref, wintypes

    from ouroboros import platform_layer as platform
    from ouroboros import platform_process_target as jobs
    from ouroboros.process_census import LAUNCH_SCOPE_PREFIX

    create, born = platform._kernel32.CreateProcessW, []

    def observed(*args):
        ok, member = create(*args), wintypes.BOOL()
        generation = jobs.kept_job(create=False)._handle
        born.append(bool(ok and platform._kernel32.IsProcessInJob(args[-1]._obj.hProcess, generation, byref(member))
                         and member.value))
        return ok

    monkeypatch.setattr(platform._kernel32, "CreateProcessW", observed)
    leader = ('import subprocess,sys; print(subprocess.Popen([sys.executable,"-c","import time;time.sleep(60)"],'
              'creationflags=0x08000000).pid,flush=True)')
    handles = []
    try:
        for tag in "ab":
            proc = jobs.kept_popen(LAUNCH_SCOPE_PREFIX + tag * 32)([sys._base_executable, "-c", leader],
                                                                stdout=subprocess.PIPE)
            with proc.stdout:  # its grandchild's PID: an observational handle only
                handles.append(_winapi.OpenProcess(_SYNCHRONIZE_QUERY, False, int(proc.stdout.readline())))
            assert proc.wait(10) == 0 and jobs.launch_members(f"launch-{tag * 32}") == 1
        assert born == [True, True]
        a_id = f"launch-{'a' * 32}"
        assert jobs.stop_launch(a_id, 10) is True and jobs.launch_members(a_id) == 0
        assert jobs.stop_launch(a_id, 0) is True, "a second consumer still receives that exact settlement"
        assert _winapi.WaitForSingleObject(handles[0], 3000) == _winapi.WAIT_OBJECT_0
        assert _winapi.WaitForSingleObject(handles[1], 0) == _winapi.WAIT_TIMEOUT, "its peer still runs"
        assert jobs.stop_kept_job(time.monotonic() + 5) is None
        assert _winapi.WaitForSingleObject(handles[1], 3000) == _winapi.WAIT_OBJECT_0
    finally:
        jobs.stop_kept_job(time.monotonic() + 5)
        for handle in handles:
            _winapi.CloseHandle(handle)


def test_kept_popen_preserves_python_prefix_pipes_argv_cwd_and_unicode_env_after_create_refusal(tmp_path):
    """A refused creation (no such program) is told as never started; the same start then keeps Popen's argv
    quoting, pipes, cwd, Unicode environment and interpreter."""
    import os

    from ouroboros import platform_process_target as jobs
    from ouroboros.process_census import LAUNCH_SCOPE_PREFIX

    popen = jobs.kept_popen(LAUNCH_SCOPE_PREFIX + "c" * 32)
    try:
        with pytest.raises(FileNotFoundError) as refused:
            popen([str(tmp_path / "missing-service.exe")], stdout=subprocess.PIPE)
        assert refused.value.process_not_started is True
        env = {**os.environ, "OURO_TEST_UNICODE": "雪🐍"}
        code = ('import json,os,sys; print(json.dumps([sys.prefix,os.getcwd(),sys.argv[1],'
                'os.environ["OURO_TEST_UNICODE"],sys.stdin.read()])); print("stderr",file=sys.stderr)')
        proc = popen([sys.executable, "-c", code, 'a b"c\\'], cwd=tmp_path, env=env, close_fds=True, text=True,
                     encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = proc.communicate("stdin\n", timeout=15)
        assert proc.returncode == 0 and stderr == "stderr\n", stderr
        prefix, cwd, arg, value, data = json.loads(stdout)
        assert Path(prefix).samefile(sys.prefix) and Path(cwd).samefile(tmp_path)
        assert (arg, value, data) == ('a b"c\\', "雪🐍", "stdin\n")
    finally:
        jobs.stop_kept_job(time.monotonic() + 5)


def test_a_kept_start_its_server_does_not_assign_to_that_worker_starts_nothing(gated):
    """A gated worker's server starts a kept service only for that worker's current assignment: with none, the real
    service door reports the server's refusal, nothing is born (no kept-services Job exists) and the worker's own
    children remain in its own Job."""
    from ouroboros import platform_process_target as jobs

    world = gated.start(kept=True, assigned=False)
    assert "SERVICE_START_ERROR" in world.refusal and "current assignment" in world.refusal, world.refusal
    assert jobs.kept_job(create=False) is None
    assert _members(world, world.proc._ouroboros_worker_job) == [True, True]


def test_panic_asks_a_live_gated_workers_exact_job_after_its_owners_window(gated):
    """A worker's Panic request reaches its owners first; its backstop then asks the worker's exact Job (``scope``
    job), whose members end with the root. Panic latches, so that handle is left to this process's exit."""
    import _winapi

    from ouroboros import platform_layer as platform
    from ouroboros import platform_process_target as jobs

    world = gated.start(kept=False)
    proc = world.proc
    job = proc._ouroboros_worker_job
    assert _members(world, job) == [True, True]
    reply = platform.request_process_tree_kill(proc)
    assert reply["confirmation"] == "unconfirmed" and job.panic_deferred
    proc._ouroboros_stop_backstop.join(timeout=5)
    assert reply["native_request"] == {"requested": True, "error": "", "scope": "job"} and jobs._PANIC
    assert [_winapi.WaitForSingleObject(handle, 3000) for handle in world.handles] == [_winapi.WAIT_OBJECT_0] * 2
    proc.join(3)
    assert not proc.is_alive() and job.settle(3) and job.settled
