"""Real Windows worker spawn and owned process settlement, no model or live installation."""

import json
import multiprocessing as mp
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="native Windows Jobs")


def _fixture_worker(wid, in_q, out_q, repo_dir, drive_root, custody_session_id, stop_socket, transport_no_proxy):
    from ouroboros import agent, extension_loader, platform_layer as platform
    from supervisor import worker_process

    agent.make_agent = lambda **_: SimpleNamespace()
    extension_loader.reload_all = lambda *_args, **_kwargs: None

    def work(_runner, task, *, out_q, drive_root, **_kwargs):
        out_q.put({"fixture_phase": "start"})
        child = ('import subprocess,sys,time; '
                 'p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(20)"], '
                 'creationflags=0x08000000);print(p.pid,flush=True);time.sleep(20)')
        ordinary = subprocess.Popen([sys._base_executable, "-c", child], stdout=subprocess.PIPE,
                                    **platform.subprocess_hidden_kwargs())
        with ordinary.stdout:
            grandchild = int(ordinary.stdout.readline())
        out_q.put({"fixture_phase": "ordinary_descendants_running"})
        sleeper = [sys._base_executable, "-u", "-c", "import time;print('READY');time.sleep(20)"]
        if task["stop"] == "idle_after_root_exit":
            from ouroboros import safety
            from ouroboros.tools import services
            from tests._launch_stop_shared import _executor_ctx

            safety.check_safety = lambda *_args, **_kwargs: (True, "")
            root = Path(drive_root)
            (root / "system").mkdir(exist_ok=True)
            ctx, workspace = _executor_ctx(root)
            result = json.loads(services._start_service(ctx, name="worker-job-test", cmd=sleeper,
                                cwd=str(workspace), keep_alive=True,
                                readiness={"log_contains": "READY", "timeout_sec": 3}))
            assert result["ready"], result
            from ouroboros.workspace_executor import service_execution_facts

            kept_pid = int(service_execution_facts(result["service_id"])["backend_pid"])
        else:
            # Worker Panic only; the installation-wide door stops owned detached launches separately.
            kept = subprocess.Popen(sleeper, stdout=subprocess.DEVNULL,
                                    **platform.merge_hidden_kwargs(platform.subprocess_new_group_kwargs(
                                        breakaway_from_job=True)))
            kept_pid = kept.pid
        out_q.put((ordinary.pid, grandchild, kept_pid))

    worker_process.run_worker_task = work
    worker_process._log_worker_crash = lambda _wid, _drive, phase, error, trace: out_q.put(
        ("fixture_error", phase, str(error), trace)
    )
    worker_process.worker_main(wid, in_q, out_q, repo_dir, drive_root, custody_session_id, stop_socket,
                               transport_no_proxy)


@pytest.mark.parametrize("stop", ["idle_after_root_exit", "panic_backstop"])
def test_windows_worker_job_settles_members_and_preserves_breakaway(tmp_path, monkeypatch, stop):
    import _winapi
    from ctypes import byref, wintypes

    from ouroboros import platform_layer as platform
    from ouroboros.platform_process_target import worker_job_empty
    from supervisor import worker_pool_lifecycle as lifecycle, worker_process
    from tests._shared import stop_socket_sharer

    monkeypatch.setattr(worker_process, "worker_main", _fixture_worker)
    ctx = mp.get_context("spawn")
    incoming, outgoing = ctx.Queue(), ctx.Queue()
    proc = worker_process.spawn_worker_process(ctx, 0, incoming, outgoing, tmp_path, tmp_path)
    job_handle = proc._ouroboros_worker_job
    handles = []
    try:
        incoming.put({"type": "fixture", "stop": stop})
        from queue import Empty

        phases = []
        try:
            while not isinstance(receipt := outgoing.get(timeout=8), tuple):
                if receipt.get("fixture_phase"):
                    phases.append(receipt["fixture_phase"])
        except Empty:
            pytest.fail(f"worker returned no fixture receipt; phases={phases}, exit={proc.exitcode}")
        assert receipt[0] != "fixture_error", receipt
        for i, pid in enumerate(receipt):
            handle = _winapi.OpenProcess(0x101001, False, pid)
            handles.append(handle)
            member = wintypes.BOOL()
            assert platform._kernel32.IsProcessInJob(handle, job_handle, byref(member))
            assert bool(member.value) is (i < 2)
        assert worker_job_empty(job_handle) is False
        if stop == "idle_after_root_exit":
            incoming.put(None)
            proc.join(4)
            assert proc.exitcode == 0
            assert worker_job_empty(job_handle) is False
            slot = SimpleNamespace(wid=0, proc=proc, lane="conversation", process_birth="")
            monkeypatch.setattr(lifecycle, "_idle_retirement_current", lambda *_: True)
            retired = []
            monkeypatch.setattr(lifecycle, "retire_or_replace_worker", lambda *args, **_: retired.append(args))
            episode = {"worker": slot, "first_stop": True}
            from supervisor.task_reaper import TerminalFileRecoveryPending
            for handle in handles[:2]:
                assert _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT
            try:
                lifecycle.reap_idle_worker(episode)
            except TerminalFileRecoveryPending:
                assert not retired
                for handle in handles[:2]:
                    assert _winapi.WaitForSingleObject(handle, 3000) == _winapi.WAIT_OBJECT_0
                lifecycle.reap_idle_worker(episode)
            assert retired == [(0, slot)]
        else:
            reply = platform.request_process_tree_kill(proc)
            assert reply["confirmation"] == "unconfirmed"
            proc._ouroboros_stop_backstop.join(timeout=3)
            assert reply["native_request"]["scope"] == "job"
        proc.join(3)
        assert not proc.is_alive()
        for handle in handles[:2]:
            assert _winapi.WaitForSingleObject(handle, 3000) == _winapi.WAIT_OBJECT_0
        assert worker_job_empty(job_handle) is True
        assert _winapi.WaitForSingleObject(handles[2], 0) == _winapi.WAIT_TIMEOUT
    finally:
        platform.terminate_job(job_handle)
        for handle in handles:
            if _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT:
                _winapi.TerminateProcess(handle, 1)
                _winapi.WaitForSingleObject(handle, 3000)
            _winapi.CloseHandle(handle)
        proc.join(3)
        worker_process.close_worker_stop_channel(proc)
        for channel in (incoming, outgoing):
            channel.close()
            channel.cancel_join_thread()
        stop_socket_sharer()
