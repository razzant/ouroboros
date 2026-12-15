"""Real Windows pool workers in their own Jobs, no model or live installation: a crashed worker's slot reopens
only once every process of its Job has signalled; a kept service a worker asks for through the real service door is
started by its server (``worker_starts``) in the kept-services Job and its own, past its worker's retirement until
the generation's own stop, and ends alone by its own Job once its leader is gone; a start the server does not assign
to that worker runs nothing; and Panic asks a worker's exact Job."""

import json
import multiprocessing as mp
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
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


def _close_fixture_job(job):
    """Dispose an owned Job after the verdict, including handles real Panic leaves to process exit."""
    from ouroboros import platform_layer as platform
    from ouroboros import platform_process_target as jobs

    if job is not None and not job.settled:
        raw = job._handle
        job._close()
        if jobs._PANIC:
            assert not (error := platform.close_job(raw)), error


def _close_fixture_kept_jobs():
    from ouroboros import platform_process_target as jobs

    # Both registries were replaced by isolated_worker_job_registries. The outer Job kills on close;
    # the individual launch Jobs do not. Close the outer first even on a failed setup/assertion.
    with ExitStack() as cleanup:
        for _, proc in jobs.held_launches():
            if (handle := getattr(proc, "_handle", None)) is not None:
                cleanup.callback(handle.Close)
                cleanup.callback(proc.wait, timeout=5)
            cleanup.callback(_close_fixture_job, proc._launch_job)
        cleanup.callback(_close_fixture_job, jobs.kept_job(create=False))


@pytest.fixture
def gated(tmp_path, monkeypatch, isolated_worker_job_registries):
    """``start(kept=...)`` spawns one real gated pool worker (``spawn_worker_process``) and runs its fixture task as
    the pool's assignment of that worker, which its server checks before it starts anything the worker asks for
    (``assigned=False``: none). Everything it started ends with the test; a Job handle its own settle did not close
    (Panic leaves it to this process's exit) is closed here, once, by its holder."""
    import _winapi

    from ouroboros import worker_starts
    from supervisor import worker_process, workers
    from tests._shared import stop_socket_sharer

    monkeypatch.setattr(worker_process, "worker_main", _fixture_worker)
    source = worker_starts._source
    serve = worker_starts._serve
    start_pipe_closed = threading.Event()

    def fixture_source(proc, task, generation, *, author_id=None, channel_deadline=None):
        # A raw fixture task has no owner Pause authority row to require.
        found = source(proc, task, generation, author_id=author_id, channel_deadline=channel_deadline)
        found.task_lifecycle_bound = False
        return found

    def fixture_serve(proc, conn):
        try:
            serve(proc, conn)
        finally:
            start_pipe_closed.set()

    monkeypatch.setattr(worker_starts, "_source", fixture_source)
    monkeypatch.setattr(worker_starts, "_serve", fixture_serve)
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    ctx = mp.get_context("spawn")
    incoming, outgoing = ctx.Queue(), ctx.Queue()
    world = SimpleNamespace(proc=None, incoming=incoming, handles=[], refusal="")

    def start(*, kept, assigned=True):
        world.proc = proc = worker_process.spawn_worker_process(ctx, 0, incoming, outgoing, tmp_path, tmp_path)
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
        world.refusal = receipt[4]
        if kept and assigned:
            assert not world.refusal, world.refusal
            assert receipt[3] > 0, "assigned kept start returned no PID"
        for target in filter(None, receipt[1:4]):
            # Reported PIDs give observational handles only; no signal can use them, even after a test failure.
            world.handles.append(_winapi.OpenProcess(_SYNCHRONIZE_QUERY, False, target))
        return world

    with ExitStack() as cleanup:
        cleanup.callback(stop_socket_sharer)
        for channel in (incoming, outgoing):
            cleanup.callback(channel.cancel_join_thread)
            cleanup.callback(channel.close)
        cleanup.callback(_close_fixture_kept_jobs)
        world.start = start
        try:
            yield world
        finally:
            for handle in world.handles:
                cleanup.callback(_winapi.CloseHandle, handle)
            if (proc := world.proc) is not None:
                cleanup.callback(proc.close)
                cleanup.callback(worker_process.close_worker_stop_channel, proc)
                backstop = getattr(proc, "_ouroboros_stop_backstop", None)
                if backstop is not None and backstop.ident is not None:
                    backstop.join()  # finish that exact request before pytest restores the generation
                try:
                    _close_fixture_job(proc._ouroboros_worker_job)  # exact Job; closes even on failed proof
                finally:
                    if proc.is_alive():
                        proc.kill()  # the fixture owns this multiprocessing Process and its exact handle
                    proc.join(3)
                    assert not proc.is_alive(), "fixture worker must exit before its resources are released"
                    assert start_pipe_closed.wait(6), "fixture worker's server start pipe must close before teardown"


def _waits(world):
    """A zero wait on each reported process: 0 signalled, 0x102 (WAIT_TIMEOUT) still running."""
    import _winapi

    return [_winapi.WaitForSingleObject(handle, 0) for handle in world.handles]


def _in_job(handle, raw_job):
    from ctypes import byref, wintypes

    from ouroboros import platform_layer as platform

    member = wintypes.BOOL()
    assert platform._kernel32.IsProcessInJob(handle, raw_job, byref(member)), platform.ctypes.get_last_error()
    return bool(member.value)


def _members(world, job):
    return [_in_job(handle, job._handle) for handle in world.handles]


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


def test_each_kept_launch_is_born_in_both_jobs_and_its_own_stop_spares_a_peer_after_its_leader_exits(tmp_path, monkeypatch):
    """In the server, ``kept_popen`` starts a kept service already inside the generation's kept-services Job when
    CreateProcessW returns, before Python holds the process, and in its own Job. Its leader gone, one launch's stop
    ends what its own Job still holds and leaves a peer launch running; the generation's own stop ends that one."""
    import _winapi
    from ctypes import byref, wintypes

    from ouroboros import platform_layer as platform
    from ouroboros import platform_process_target as jobs
    from ouroboros.process_census import LAUNCH_SCOPE_PREFIX

    create, create_job = platform._kernel32.CreateProcessW, platform.create_kill_on_close_job
    inner, born = [], []

    def record_inner(**kwargs):
        handle = create_job(**kwargs)
        if kwargs.get("kill_on_close") is False:
            inner.append(handle)
        return handle

    def observed(*args):
        ok = create(*args)
        generation = jobs.kept_job(create=False)._handle
        birth = []
        for raw in (generation, inner[-1] if inner else None):
            member = wintypes.BOOL()
            birth.append(bool(ok and raw and platform._kernel32.IsProcessInJob(args[-1]._obj.hProcess, raw,
                                                                              byref(member)) and member.value))
        born.append(birth)  # only the caller asserts, once it owns the born process and both Jobs
        return ok

    monkeypatch.setattr(platform, "create_kill_on_close_job", record_inner)
    monkeypatch.setattr(platform._kernel32, "CreateProcessW", observed)
    # Gate the leader: observe exact membership before it exits. Use a base interpreter and private
    # child stdio so neither a redirector nor an inherited handshake pipe can stand in for the descendant.
    from tests.test_worker_emergency_exit import _KEPT_WHILE

    leader = ('import subprocess,sys; print(subprocess.Popen([sys._base_executable,"-c",*sys.argv[1:]],'
              'stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,'
              'creationflags=0x08000000).pid,flush=True); assert sys.stdin.buffer.read(1)==b"!"')
    handles, launch_jobs = [], []
    with ExitStack() as cleanup, ExitStack() as kept:
        kept.callback(_close_fixture_kept_jobs)
        for tag in "ab":
            launch_id = f"launch-{tag * 32}"
            marker = tmp_path / f"kept-{tag}.keep"
            marker.touch()
            kept.callback(marker.unlink, missing_ok=True)  # safe fallback even if a descendant escaped its Job
            proc = jobs.kept_popen(LAUNCH_SCOPE_PREFIX + tag * 32)([sys._base_executable, "-c", leader,
                                                                 _KEPT_WHILE, str(marker)],
                                                                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            generation, own = jobs.kept_job(create=False), proc._launch_job
            with proc.stdin, proc.stdout:
                line = proc.stdout.readline()
                assert line.strip().isdigit(), (tag, "no descendant PID from leader", line, proc.poll())
                handle = _winapi.OpenProcess(_SYNCHRONIZE_QUERY, False, int(line))
                cleanup.callback(_winapi.CloseHandle, handle)
                cleanup.callback(_assert_fixture_exit, handle, tag)
                handles.append(handle)
                launch_jobs.append(own)
                for name, witness in (("leader", proc._handle), ("descendant", handle)):
                    assert _winapi.WaitForSingleObject(witness, 0) == _winapi.WAIT_TIMEOUT, (tag, name)
                    assert _in_job(witness, generation._handle), (tag, name, "not in the generation Job")
                    assert _in_job(witness, own._handle), (tag, name, "not in its launch Job")
                proc.stdin.write(b"!")
            assert (code := proc.wait(10)) == 0, (tag, "leader exit code", code)
            assert _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT, (tag, "descendant exited early")
            # Read raw accounting before launch_members can settle and close the Job.
            counts = platform.job_process_counts(own._handle)
            total, active = counts if counts is not None else (-1, -1)
            assert (count := jobs.launch_members(launch_id)) == 1, f"WJ5361_COUNT:{tag}:{count}:{total}:{active}"
        assert born == [[True, True], [True, True]], ("birth membership: generation, own launch", born)
        assert inner == [own._handle for own in launch_jobs]
        assert not _in_job(handles[0], launch_jobs[1]._handle) and not _in_job(handles[1], launch_jobs[0]._handle)
        a_id = f"launch-{'a' * 32}"
        assert jobs.stop_launch(a_id, 10) is True
        assert _winapi.WaitForSingleObject(handles[0], 0) == _winapi.WAIT_OBJECT_0, "already ended at Stop return"
        assert jobs.launch_members(a_id) == 0 and launch_jobs[0].settled
        assert jobs.stop_launch(a_id, 0) is True, "a second consumer still receives that exact settlement"
        assert _winapi.WaitForSingleObject(handles[1], 0) == _winapi.WAIT_TIMEOUT, "its peer still runs"
        assert jobs.stop_kept_job(time.monotonic() + 5) is None
        assert _winapi.WaitForSingleObject(handles[1], 0) == _winapi.WAIT_OBJECT_0, "already ended at generation Stop"
        assert launch_jobs[1].settled and generation.settled


def _assert_fixture_exit(handle, tag):
    import _winapi

    assert _winapi.WaitForSingleObject(handle, 3000) == _winapi.WAIT_OBJECT_0, (tag, "fixture teardown")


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
        try:
            jobs.stop_kept_job(time.monotonic() + 5)
        finally:
            _close_fixture_kept_jobs()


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
    job). Independent handles confirm the effects; no settled Job verdict is published after Panic."""
    import _winapi

    from ouroboros import platform_layer as platform
    from ouroboros import platform_process_target as jobs

    world = gated.start(kept=False)
    proc = world.proc
    job = proc._ouroboros_worker_job
    handles = (proc.sentinel, *world.handles)  # root handle owned by Process, not rediscovered by PID
    assert len(handles) == 3
    assert [_in_job(handle, job._handle) for handle in handles] == [True] * 3
    assert [_winapi.WaitForSingleObject(handle, 0) for handle in handles] == [_winapi.WAIT_TIMEOUT] * 3
    started = time.monotonic()
    reply = platform.request_process_tree_kill(proc)
    assert time.monotonic() - started < .5
    assert reply["confirmation"] == "unconfirmed" and job.panic_deferred
    proc._ouroboros_stop_backstop.join(timeout=5)
    assert not proc._ouroboros_stop_backstop.is_alive()
    assert reply["native_request"] == {"requested": True, "error": "", "scope": "job"} and jobs._PANIC
    deadline = time.monotonic() + 3  # only this observer waits, never the request or its native backstop
    for name, handle in zip(("worker", "child", "grandchild"), handles):
        assert _winapi.WaitForSingleObject(handle, max(0, int((deadline - time.monotonic()) * 1000))) == (
            _winapi.WAIT_OBJECT_0), f"{name} did not signal after the exact Job request"
    counts = platform.job_process_counts(job._handle)
    while counts is not None and counts[1] and (remaining := deadline - time.monotonic()) > 0:
        time.sleep(min(.01, remaining))
        counts = platform.job_process_counts(job._handle)
    assert counts is not None and counts[1] == 0, ("Job must be observably empty for this control", counts)
    assert job.members() == -1
    assert not job.settle(0) and not job.settled
    assert reply["confirmation"] == "unconfirmed"
