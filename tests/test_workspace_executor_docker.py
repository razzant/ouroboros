"""The docker executor backend: paths, network fence, timeouts and stop failures.

Split verbatim out of ``tests/test_workspace_executor.py`` by theme. This module owns
the service handle a failed stop must preserve, the process-group stop the service shell
uses, the backend script path and backend-absolute write targets, the ``network=none``
enforced before exec and refused when the container already has a network, and the
backend process a timeout cleans up.

Runs in the xdist pass beside other files: its processes are owned children killed within the
test's own drive root and the per-worker registries are restored by
``_isolate_workspace_executor_globals`` (``tests/test_workspace_executor.py``), so it names no host resource.
"""

from __future__ import annotations

import re
import subprocess
from types import SimpleNamespace

import pytest

from ouroboros.tools.registry import ToolContext, ToolRegistry
from ouroboros.workspace_executor import execute, normalize_executor_ref

from tests._workspace_executor_shared import _init_repo, fake_docker_cli


def test_docker_executor_stop_failure_preserves_service_handle(tmp_path, monkeypatch):
    import ouroboros.workspace_executor as workspace_executor

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    ctx = ToolContext(
        repo_dir=tmp_path / "repo",
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="docker-stop",
        executor_ref={
            "type": "docker_exec",
            "id": "pb-container",
            "container_name": "pb-container",
            "network": "none",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    workspace_executor._SERVICES.clear()
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append([str(part) for part in cmd])
        if cmd[:3] == ["docker", "inspect", "-f"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="none\n", stderr="")
        if cmd[:2] == ["docker", "exec"] and "nohup" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 0, stdout="12345\n", stderr="")
        if cmd[:2] == ["docker", "exec"] and "kill -TERM" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="permission denied")
        if cmd[:2] == ["docker", "exec"] and "_ouroboros_proc_observe" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 0, stdout="running\n", stderr="")
        raise AssertionError(cmd)

    fake_docker_cli(monkeypatch, fake_run)
    workspace_executor.start_service(
        ctx,
        name="svc",
        cmd=["sleep", "30"],
        host_cwd=workspace,
        cwd_root="active_workspace",
        readiness={},
        outputs=[],
        before_outputs={},
    )
    failed = workspace_executor.stop_service(ctx, "svc")

    assert failed and failed["stop_failed"] is True
    assert "permission denied" in failed["stop_error"]
    assert workspace_executor.service_status(ctx, "svc") is not None


def test_docker_executor_service_shell_uses_process_group_stop():
    from ouroboros.workspace_executor import _docker_service_start_shell, _docker_service_stop_shell

    record = SimpleNamespace(cmd=["python3", "-c", "import time; time.sleep(30)"], backend_cwd="/workspace")

    start_shell = _docker_service_start_shell(record, "/tmp/ouroboros-service-test.log")
    stop_shell = _docker_service_stop_shell("12345")

    assert "setsid" in start_shell
    assert "sh -c 'exec python3" in start_shell
    assert "& echo $!" in start_shell
    assert "kill -TERM -$pid" in stop_shell
    assert "kill -KILL -$pid" in stop_shell


def test_docker_executor_run_script_uses_backend_script_path(tmp_path, monkeypatch):
    import ouroboros.safety as safety_mod
    import ouroboros.tools.shell as shell_mod

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr(safety_mod, "check_safety", lambda *a, **k: (True, ""))
    system_repo = tmp_path / "system"
    workspace = tmp_path / "workspace"
    data = tmp_path / "data"
    _init_repo(system_repo)
    _init_repo(workspace)
    data.mkdir()
    captured: dict[str, object] = {}

    def fake_execute(ctx, cmd, cwd, timeout_sec, env_overlay=None, stop=None, memory=False):
        backend = str(cmd[1])
        host = workspace / backend.removeprefix("/workspace/")
        assert host.name == "script.py"
        assert host.read_text() == "print('ok')"
        assert (host.parent / ".gitignore").read_text() == "*\n"
        captured["cmd"] = list(cmd)
        captured["cwd"] = str(cwd)
        captured["env_overlay"] = env_overlay
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="", backend_trace={"executor_id": "pb-container"}, args=list(cmd))

    monkeypatch.setattr(shell_mod, "executor_execute", fake_execute)
    ctx = ToolContext(
        repo_dir=system_repo,
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        executor_ref={
            "type": "docker_exec",
            "id": "pb-container",
            "container_name": "pb-container",
            "network": "none",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    registry = ToolRegistry(repo_dir=system_repo, drive_root=data)
    registry.set_context(ctx)

    result = registry.execute("run_script", {"script": "print('ok')", "interpreter": "python3"})

    assert "ok" in result
    assert captured["cmd"][1].startswith("/workspace/.ouroboros/tmp_scripts/script_")
    assert not str(captured["cmd"][1]).startswith(str(workspace))
    assert captured["env_overlay"] is None  # no node emergency → env untouched


def test_docker_executor_accepts_backend_absolute_write_targets_and_outputs(tmp_path, monkeypatch):
    import json
    import ouroboros.safety as safety_mod
    import ouroboros.tools.shell as shell_mod

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr(safety_mod, "check_safety", lambda *a, **k: (True, ""))
    system_repo = tmp_path / "system"
    workspace = tmp_path / "workspace"
    data = tmp_path / "data"
    _init_repo(system_repo)
    _init_repo(workspace)
    data.mkdir()
    captured: dict[str, object] = {}

    def fake_execute(ctx, cmd, cwd, timeout_sec, env_overlay=None, executor=None, stop=None, memory=False):
        assert executor.container_name == "pinned-container-id"
        captured["cmd"] = list(cmd)
        captured["env_overlay"] = env_overlay
        (workspace / "backend-output.txt").write_text("ok\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="wrote\n", stderr="", backend_trace={"executor_id": "pb-container"}, args=list(cmd))

    monkeypatch.setattr(shell_mod, "executor_execute", fake_execute)
    def probe(argv):
        if argv[0] == "inspect":
            return json.dumps({"id": "pinned-container-id", "running": True, "network": "none",
                               "mounts": [{"Type": "bind", "Source": str(workspace), "Destination": "/workspace"}]})
        assert argv[:2] == ["exec", "pinned-container-id"]
        return "/workspace/backend-output.txt\0"
    monkeypatch.setattr("ouroboros.workspace_executor_paths._docker_output_probe", probe)
    ctx = ToolContext(
        repo_dir=system_repo,
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="backend-output",
        executor_ref={
            "type": "docker_exec",
            "id": "pb-container",
            "container_name": "pb-container",
            "network": "none",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    registry = ToolRegistry(repo_dir=system_repo, drive_root=data)
    registry.set_context(ctx)

    result = registry.execute(
        "run_command",
        {
            "cmd": ["sh", "-c", "printf ok > /workspace/backend-output.txt"],
            "outputs": ["/workspace/backend-output.txt"],
        },
    )

    assert "WORKSPACE_SHELL_BLOCKED" not in result
    assert "ARTIFACT_OUTPUT_ERROR" not in result
    assert "backend-output.txt" in result
    assert captured["cmd"] == ["sh", "-c", "printf ok > /workspace/backend-output.txt"]
    assert captured["env_overlay"] is None  # no node emergency → env untouched


def test_docker_executor_enforces_network_none_before_exec(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ctx = ToolContext(
        repo_dir=tmp_path / "repo",
        drive_root=tmp_path / "data",
        workspace_root=workspace,
        workspace_mode="external",
        executor_ref={
            "type": "docker_exec",
            "id": "pb-container",
            "container_name": "pb-container",
            "network": "none",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append([str(part) for part in cmd])
        if cmd[:3] == ["docker", "inspect", "-f"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="none\n", stderr="")
        if cmd[:3] == ["docker", "exec", "--workdir"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")
        if cmd[:3] == ["docker", "exec", "pb-container"]:
            if cmd[-1].startswith("case "):
                return subprocess.CompletedProcess(cmd, 0, stdout="completed", stderr="")
            if cmd[-1].startswith("rm -f -- "):
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(cmd)

    fake_docker_cli(monkeypatch, fake_run)
    result = execute(ctx, ["echo", "ok"], workspace, 30)

    assert result.returncode == 0
    assert result.stdout == "ok\n"
    assert calls[0][:4] == ["docker", "inspect", "-f", "{{.HostConfig.NetworkMode}}"]
    assert calls[1][:4] == ["docker", "exec", "--workdir", "/workspace"]


def _timeout_docker_cli(monkeypatch, *, inspect_answers=True):
    """Observe each launch and stop; an empty cleanup answer leaves backend exit unconfirmed."""
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append([str(part) for part in cmd])
        if cmd[:3] == ["docker", "inspect", "-f"]:
            if not inspect_answers:
                raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))
            return subprocess.CompletedProcess(cmd, 0, stdout="none\n", stderr="")
        if cmd[:2] == ["docker", "exec"] and "kill -TERM -$pid" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(cmd)

    class FakePopen:
        pid = None
        returncode = None

        def __init__(self, cmd, **kwargs):
            calls.append([str(part) for part in cmd])
            self.args = cmd

        def communicate(self, timeout=None):
            raise subprocess.TimeoutExpired(self.args, timeout=timeout)

        def wait(self, timeout=None):
            self.returncode = -9
            return self.returncode

        def poll(self):
            return self.returncode

    stopped = []
    fake_docker_cli(monkeypatch, fake_run, docker_popen=FakePopen, on_docker_stop=stopped.append)
    return calls, stopped, FakePopen


def test_docker_executor_timeout_cleans_backend_process(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ctx = ToolContext(
        repo_dir=tmp_path / "repo",
        drive_root=tmp_path / "data",
        workspace_root=workspace,
        workspace_mode="external",
        executor_ref={
            "type": "docker_exec",
            "id": "pb-container",
            "container_name": "pb-container",
            "network": "none",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    calls, stopped, fake_process = _timeout_docker_cli(monkeypatch)
    with pytest.raises(subprocess.TimeoutExpired):
        execute(ctx, ["sleep", "30"], workspace, 1)

    proc, = stopped
    assert isinstance(proc, fake_process)
    assert any("cat /tmp/ouroboros-exec-" in call[-1] for call in calls if call[:2] == ["docker", "exec"])
    assert any("kill -TERM -$pid" in call[-1] for call in calls if call[:2] == ["docker", "exec"])


def test_docker_executor_rejects_network_none_when_container_has_network(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ref = normalize_executor_ref(
        {
            "type": "docker_exec",
            "container_name": "pb-container",
            "network": "none",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        }
    )
    assert ref is not None
    ctx = ToolContext(
        repo_dir=tmp_path / "repo",
        drive_root=tmp_path / "data",
        workspace_root=workspace,
        workspace_mode="external",
        executor_ref={
            "type": "docker_exec",
            "container_name": "pb-container",
            "network": "none",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="bridge\n", stderr="")

    fake_docker_cli(monkeypatch, fake_run)
    try:
        execute(ctx, ["echo", "ok"], workspace, 30)
    except RuntimeError as exc:
        assert "NetworkMode=none" in str(exc)
        assert exc.process_not_started is True  # the attached starts' own refusal: nothing was started
    else:  # pragma: no cover - kept explicit for failure readability
        raise AssertionError("docker network mismatch was not rejected")


@pytest.mark.parametrize("started", [False, True], ids=["network-check-unanswered", "started-check-timed-out"])
def test_verify_through_docker_records_a_timeout_only_for_a_check_that_started(tmp_path, monkeypatch, started):
    """``network: none`` is checked before the check starts. An unanswered ``docker inspect`` starts nothing: the
    verification is refused with no receipt, no process facts and nothing to stop. A check that started and outran its
    time is a FAIL receipt marked ``timed_out``, and its process facts carry no exit code. At the deadline the executor
    asks the backend to stop the group named by the check's own pidfile (one more ``docker exec``) and stops the docker
    CLI through its callback. The fake answers that request with an empty stdout, so the backend's exit stays
    unconfirmed."""
    from ouroboros.outcomes import read_verification_receipts
    from ouroboros.tools.process_facts import consume_last_process_facts
    from ouroboros.tools.verify import _verify_and_record

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    workspace, data, repo = tmp_path / "workspace", tmp_path / "data", tmp_path / "repo"
    for folder in (workspace, data, repo):
        folder.mkdir()
    ctx = ToolContext(repo_dir=repo, drive_root=data, workspace_root=workspace, workspace_mode="external",
                      task_id="docker-verify", executor_ref={
                          "type": "docker_exec", "id": "pb-container", "container_name": "pb-container",
                          "network": "none", "workspace_host_path": str(workspace), "workspace_backend_path": "/workspace"})
    calls, stopped, fake_process = _timeout_docker_cli(monkeypatch, inspect_answers=started)
    consume_last_process_facts()  # whatever an earlier call left on this thread
    text = str(_verify_and_record(ctx, contract_kind="explicit_command", check=["sleep", "30"], cwd=str(workspace)))
    facts = consume_last_process_facts()
    assert calls[0] == ["docker", "inspect", "-f", "{{.HostConfig.NetworkMode}}", "pb-container"]
    if not started:
        assert "could not be checked (TimeoutExpired)" in text and "The check was not run and no receipt was recorded" in text
        assert calls == calls[:1] and stopped == [] and facts is None and not list(data.rglob("verification_receipts.jsonl"))
        return
    row, = read_verification_receipts(data, "docker-verify")
    assert (row["status"], row["returncode"], row["matched"], row["timed_out"]) == ("fail", None, None, True)
    assert facts["timed_out"] is True and "exit_code" not in facts and "signal" not in facts
    assert "FAIL" in text and calls[1][:2] == ["docker", "exec"] and calls[1][calls[1].index("--workdir") + 1] == "/workspace"
    pidfile, = set(re.findall(r"/tmp/ouroboros-exec-[0-9a-f]{32}\.pid", calls[1][-1]))  # the started check's own group
    assert len(calls) == 3 and calls[2][:5] == ["docker", "exec", "pb-container", "sh", "-lc"]  # the one cleanup request
    assert "kill -TERM -$pid" in calls[2][-1] and pidfile in calls[2][-1]  # answered with "": the exit is unconfirmed
    assert [type(proc) for proc in stopped] == [fake_process]  # the docker CLI, stopped through the callback


def test_docker_executor_stop_success_without_terminal_kill_preserves_handle(tmp_path, monkeypatch):
    import ouroboros.workspace_executor as workspace_executor

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    ctx = ToolContext(
        repo_dir=tmp_path / "repo",
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="docker-stop-race",
        executor_ref={
            "type": "docker_exec",
            "id": "pb-container",
            "container_name": "pb-container",
            "network": "none",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    workspace_executor._SERVICES.clear()

    def fake_run(cmd, **kwargs):
        if cmd[:3] == ["docker", "inspect", "-f"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="none\n", stderr="")
        if cmd[:2] == ["docker", "exec"] and "nohup" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 0, stdout="12345\n", stderr="")
        if cmd[:2] == ["docker", "exec"] and "kill -TERM" in str(cmd[-1]):
            # The stop shell itself returned success, but the subsequent
            # process-group confirmation still observes a live backend.
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["docker", "exec"] and "_ouroboros_proc_observe" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 0, stdout="running\n", stderr="")
        raise AssertionError(cmd)

    fake_docker_cli(monkeypatch, fake_run)
    workspace_executor.start_service(
        ctx,
        name="svc",
        cmd=["sleep", "30"],
        host_cwd=workspace,
        cwd_root="active_workspace",
        readiness={},
        outputs=[],
        before_outputs={},
    )

    failed = workspace_executor.stop_service(ctx, "svc")

    assert failed and failed["stop_failed"] is True
    assert "process-group" in failed["stop_error"]
    assert workspace_executor.service_status(ctx, "svc") is not None


def test_docker_executor_stop_unknown_probe_preserves_handle(tmp_path, monkeypatch):
    import ouroboros.workspace_executor as workspace_executor

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    ctx = ToolContext(
        repo_dir=tmp_path / "repo",
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="docker-stop-unknown",
        executor_ref={
            "type": "docker_exec",
            "id": "pb-container",
            "container_name": "pb-container",
            "network": "none",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    workspace_executor._SERVICES.clear()

    def fake_run(cmd, **kwargs):
        if cmd[:3] == ["docker", "inspect", "-f"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="none\n", stderr="")
        if cmd[:2] == ["docker", "exec"] and "nohup" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 0, stdout="12345\n", stderr="")
        if cmd[:2] == ["docker", "exec"] and "kill -TERM" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["docker", "exec"] and "_ouroboros_proc_observe" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 7, stdout="", stderr="daemon unavailable")
        raise AssertionError(cmd)

    fake_docker_cli(monkeypatch, fake_run)
    workspace_executor.start_service(
        ctx,
        name="svc",
        cmd=["sleep", "30"],
        host_cwd=workspace,
        cwd_root="active_workspace",
        readiness={},
        outputs=[],
        before_outputs={},
    )

    failed = workspace_executor.stop_service(ctx, "svc")

    assert failed and failed["stop_failed"] is True
    assert "unknown" in failed["stop_error"]
    assert failed["state"] == "unknown"
    assert workspace_executor.service_status(ctx, "svc") is not None


def test_docker_executor_stop_state_exception_preserves_handle(tmp_path, monkeypatch):
    import ouroboros.workspace_executor as workspace_executor

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    ctx = ToolContext(
        repo_dir=tmp_path / "repo",
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="docker-stop-exception",
        executor_ref={
            "type": "docker_exec",
            "id": "pb-container",
            "container_name": "pb-container",
            "network": "none",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    workspace_executor._SERVICES.clear()

    def fake_run(cmd, **kwargs):
        if cmd[:3] == ["docker", "inspect", "-f"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="none\n", stderr="")
        if cmd[:2] == ["docker", "exec"] and "nohup" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 0, stdout="12345\n", stderr="")
        if cmd[:2] == ["docker", "exec"] and "kill -TERM" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(cmd)

    fake_docker_cli(monkeypatch, fake_run)
    monkeypatch.setattr(workspace_executor, "_service_state", lambda _record: (_ for _ in ()).throw(RuntimeError("probe boom")))
    workspace_executor.start_service(
        ctx,
        name="svc",
        cmd=["sleep", "30"],
        host_cwd=workspace,
        cwd_root="active_workspace",
        readiness={},
        outputs=[],
        before_outputs={},
    )

    failed = workspace_executor.stop_service(ctx, "svc")

    assert failed and failed["stop_failed"] is True
    assert failed["state"] == "unknown"
    assert workspace_executor.service_status(ctx, "svc") is not None


def test_docker_executor_global_cleanup_unknown_state_keeps_handle(tmp_path, monkeypatch):
    import ouroboros.workspace_executor as workspace_executor

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    ctx = ToolContext(
        repo_dir=tmp_path / "repo",
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="docker-cleanup-unknown",
        executor_ref={
            "type": "docker_exec",
            "id": "pb-container",
            "container_name": "pb-container",
            "network": "none",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    workspace_executor._SERVICES.clear()

    def fake_run(cmd, **kwargs):
        if cmd[:3] == ["docker", "inspect", "-f"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="none\n", stderr="")
        if cmd[:2] == ["docker", "exec"] and "nohup" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 0, stdout="12345\n", stderr="")
        if cmd[:2] == ["docker", "exec"] and "kill -TERM" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["docker", "exec"] and "_ouroboros_proc_observe" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 7, stdout="", stderr="daemon unavailable")
        raise AssertionError(cmd)

    fake_docker_cli(monkeypatch, fake_run)
    workspace_executor.start_service(
        ctx,
        name="svc",
        cmd=["sleep", "30"],
        host_cwd=workspace,
        cwd_root="active_workspace",
        readiness={},
        outputs=[],
        before_outputs={},
    )

    result = workspace_executor.kill_all_services(data)

    current = next(item for item in result if item.get("name") == "svc")
    assert current["cleanup_dispatched"] is False
    assert current["stop_failed"] is True
    assert current["state"] == "unknown"
    assert workspace_executor.service_status(ctx, "svc") is not None


def test_docker_durable_cleanup_keeps_record_until_kill_zero_terminal(tmp_path, monkeypatch):
    import ouroboros.workspace_executor as workspace_executor

    data = tmp_path / "data"
    data.mkdir()
    workspace_executor._SERVICES.clear()
    path = workspace_executor._register_process(
        data,
        {
            "record_type": "service",
            "executor_type": "docker_exec",
            "executor_id": "pb-container",
            "container_name": "pb-container",
            "backend_pid": "12345",
            "service_id": "task:durable",
            "task_id": "task",
            "name": "durable",
        },
    )
    assert path is not None

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["docker", "exec"] and "kill -TERM" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["docker", "exec"] and "_ouroboros_proc_observe" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 0, stdout="running\n", stderr="")
        raise AssertionError(cmd)

    fake_docker_cli(monkeypatch, fake_run)
    result = workspace_executor._kill_durable_service_records(data)

    assert result[0]["state"] == "cleanup_pending"
    assert result[0]["cleanup_dispatched"] is False
    assert path.exists()


def test_docker_durable_cleanup_keeps_record_on_unknown_kill_zero(tmp_path, monkeypatch):
    import ouroboros.workspace_executor as workspace_executor

    data = tmp_path / "data"
    data.mkdir()
    workspace_executor._SERVICES.clear()
    path = workspace_executor._register_process(
        data,
        {
            "record_type": "service",
            "executor_type": "docker_exec",
            "executor_id": "pb-container",
            "container_name": "pb-container",
            "backend_pid": "12345",
            "service_id": "task:durable-unknown",
            "task_id": "task",
            "name": "durable-unknown",
        },
    )
    assert path is not None

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["docker", "exec"] and "kill -TERM" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["docker", "exec"] and "_ouroboros_proc_observe" in str(cmd[-1]):
            return subprocess.CompletedProcess(cmd, 7, stdout="", stderr="daemon unavailable")
        raise AssertionError(cmd)

    fake_docker_cli(monkeypatch, fake_run)
    result = workspace_executor._kill_durable_service_records(data)

    assert result[0]["state"] == "cleanup_pending"
    assert result[0]["cleanup_dispatched"] is False
    assert path.exists()


def test_fake_docker_cli_leaves_other_subprocess_consumers_native(monkeypatch):
    import sys

    from ouroboros import platform_layer, workspace_executor
    from ouroboros.tools import shell_process

    native_run, native_popen = subprocess.run, subprocess.Popen
    inspect = ["docker", "inspect", "-f", "{{.HostConfig.NetworkMode}}", "test-box"]
    start = ["docker", "exec", "test-box", "test-command"]
    calls = []

    def docker(cmd, **kwargs):
        calls.append(cmd)
        if cmd == inspect:
            return subprocess.CompletedProcess(cmd, 0, "none\n", "")
        assert cmd == start
        return subprocess.CompletedProcess(cmd, 19, "from docker", "docker stderr")

    fake_docker_cli(monkeypatch, docker)
    assert platform_layer.subprocess.run is native_run
    assert shell_process.subprocess.Popen is native_popen
    workspace_executor._assert_docker_network_none("test-box")
    scripted = workspace_executor._submit_service_command(
        start, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert (scripted.returncode, scripted.stdout, scripted.stderr) == (19, "from docker", "docker stderr")

    cmd = [sys.executable, "-c", "import sys; print('local'); print('warning', file=sys.stderr); sys.exit(7)"]
    local = platform_layer._hidden_run(cmd, capture_output=True, text=True, timeout=5)
    assert (local.returncode, local.stdout, local.stderr) == (7, "local\n", "warning\n")
    assert calls == [inspect, start]


def test_scripted_docker_process_never_reaches_host_stop(monkeypatch):
    from ouroboros import workspace_executor

    host_stops = []
    # Install an inert recorder first: even a broken fixture cannot send an OS signal in this test.
    monkeypatch.setattr(workspace_executor, "kill_process_tree", host_stops.append)
    fake_docker_cli(monkeypatch, lambda args: subprocess.CompletedProcess(args, 0, "", ""))
    simulated = workspace_executor.subprocess.Popen(["docker", "version"])
    assert simulated.pid is None
    with pytest.raises(AssertionError, match="unexpected stop of a simulated Docker CLI"):
        workspace_executor.kill_process_tree(simulated)
    other = object()
    workspace_executor.kill_process_tree(other)
    assert host_stops == [other]


def test_service_submission_spawns_a_real_process_inside_the_pause_gate_and_waits_after(monkeypatch):
    """The genuine ``Popen`` path under the fake CLI: a real local process is
    submitted while the owner Pause gate is held and reaped once it is released."""
    import contextlib
    import sys

    import ouroboros.owner_pause as owner_pause
    import ouroboros.workspace_executor as workspace_executor

    held, events = [False], []
    real_start = owner_pause.operation_start

    @contextlib.contextmanager
    def observed_start(*args, **kwargs):
        with real_start(*args, **kwargs):
            held[0] = True
            try:
                yield
            finally:
                held[0] = False

    fake_docker_cli(monkeypatch, lambda cmd, **_: pytest.fail(f"unexpected Docker call {cmd}"))
    cli = workspace_executor.subprocess
    assert cli is not subprocess
    popen = cli.Popen

    def observed_popen(*args, **kwargs):
        events.append(("spawn", held[0]))
        proc = popen(*args, **kwargs)
        communicate = proc.communicate

        def observed_wait(*args, **kwargs):
            events.append(("wait", held[0]))
            return communicate(*args, **kwargs)

        proc.communicate = observed_wait
        return proc

    monkeypatch.setattr(owner_pause, "operation_start", observed_start)
    monkeypatch.setattr(cli, "Popen", observed_popen)
    completed = workspace_executor._submit_service_command(
        [sys.executable, "-c", "import sys; print('12345'); sys.stderr.write('warn'); sys.exit(3)"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )

    assert events == [("spawn", True), ("wait", False)]
    assert (completed.returncode, completed.stdout, completed.stderr) == (3, "12345\n", "warn")


def test_docker_service_start_refused_by_pause_during_preparation_sends_no_start(tmp_path, monkeypatch):
    """A Pause accepted while the backend is being checked refuses the submission:
    no ``docker exec`` start exists, no handle is kept and the call proves no effect."""
    import ouroboros.workspace_executor as workspace_executor
    from ouroboros import owner_pause
    from ouroboros.task_results import write_task_result

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    write_task_result(data, "root", "running", root_task_id="root")
    ctx = ToolContext(
        repo_dir=tmp_path / "repo",
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="root",
        executor_ref={
            "type": "docker_exec",
            "id": "pb-container",
            "container_name": "pb-container",
            "network": "none",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    ctx.root_task_id = "root"
    workspace_executor._SERVICES.clear()
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append([str(part) for part in cmd])
        if cmd[:3] == ["docker", "inspect", "-f"]:
            owner_pause.install_fence(data, "root", request_id="during-preparation")
            return subprocess.CompletedProcess(cmd, 0, stdout="none\n", stderr="")
        raise AssertionError(cmd)

    fake_docker_cli(monkeypatch, fake_run)
    with owner_pause.tool_handoff(ctx, "start_service") as outcome:
        with pytest.raises(owner_pause.OwnerPauseRefused, match="owner_pause"):
            workspace_executor.start_service(
                ctx,
                name="svc",
                cmd=["sleep", "30"],
                host_cwd=workspace,
                cwd_root="active_workspace",
                readiness={},
                outputs=[],
                before_outputs={},
            )

    assert [call[:2] for call in calls] == [["docker", "inspect"]]
    assert outcome["not_started"] is True
    assert workspace_executor.service_status(ctx, "svc") is None
