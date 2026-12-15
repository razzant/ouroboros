"""Executor-backed services: their lifecycle, their records and their teardown.

Split verbatim out of ``tests/test_workspace_executor.py`` by theme. This module owns
the private snapshot a local service hides, the restart after exit, the sanitized env
and redacted logs, the status and durable record that redact secret-like arguments, the
task and global cleanup they participate in, the keep-alive that survives task
teardown, the panic cleanup that kills durable foreground and service processes, and
the child-drive records a parent data root must scan.

Runs in the xdist pass beside other files: its processes are owned children killed within the
test's own drive root and the per-worker registries are restored by
``_isolate_workspace_executor_globals`` (``tests/test_workspace_executor.py``), so it names no host resource.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests import _readiness_growing_log_shared as growing_log
from tests import test_declared_output_early_answer as output_fixtures
from tests._workspace_executor_shared import _init_repo, fake_docker_cli

project = output_fixtures.project


@pytest.mark.parametrize(("other_worker", "executor_kind"), [(False, "local"), (True, None)])
def test_quiet_service_log_stays_while_owned_and_archives_after_exit(tmp_path, monkeypatch, executor_kind, other_worker):
    from ouroboros import workspace_executor as executor
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import services

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    workspace = tmp_path / "project"
    workspace.mkdir()
    release = workspace / "release"
    script = workspace / "quiet.py"
    script.write_text("import pathlib, sys, time\nprint('READY', flush=True)\n"
                      "while not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.02)\n"
                      "print('AFTER_RETENTION', flush=True)\n", encoding="utf-8")
    ctx = ToolContext(repo_dir=tmp_path / "system", drive_root=tmp_path / "data", task_id="quiet-task",
                      workspace_root=workspace, workspace_mode="external")
    if executor_kind:
        ctx.executor_ref = {"type": "local", "workspace_host_path": str(workspace),
                            "workspace_backend_path": "/workspace"}
    records, lock = (executor._SERVICES, executor._STATE_LOCK) if executor_kind else (services._SERVICES, services._LOCK)
    key, record = "quiet-task:quiet", None
    try:
        started = json.loads(services._start_service(ctx, name="quiet", cmd=[sys.executable, str(script), str(release)],
                             cwd=str(workspace), keep_alive=True, readiness={"log_contains": "READY", "timeout_sec": 15}))
        assert started["ready"] and started["state"] == "running"
        with lock:
            record = records[key]
            if other_worker:
                records.pop(key)  # maintenance sees durable custody, not this worker's local map
        proc = record.local_proc if executor_kind else record.proc
        path = Path(record.backend_log_path) if executor_kind else record.log_path
        write_task_result(ctx.drive_root, ctx.task_id, "completed")  # a kept service outlives its task
        old = time.time() - 30 * 86400
        os.utime(path, (old, old))
        report = services.prune_service_logs(ctx.drive_root, retention_days=7)
        assert path.is_file() and proc.poll() is None
        assert report["archived_files"] == report["deleted_files"] == 0
        release.touch()
        assert proc.wait(timeout=15) == 0
        assert "AFTER_RETENTION" in path.read_text()
        os.utime(path, (old, old))
        report = services.prune_service_logs(ctx.drive_root, retention_days=7)
        assert report["archived_files"] == report["deleted_files"] == 1 and not path.exists()
    finally:
        if record is not None:
            with lock:
                records[key] = record
        services._stop_service(ctx, "quiet")


@pytest.mark.parametrize(("secret_newline", "output_newline", "executor_kind"), [
    ("\n", None, None),
    ("\r\n", "\r\n", "local"),
])
def test_real_service_observes_exact_selected_env_and_cwd(tmp_path, monkeypatch, executor_kind, output_newline, secret_newline):
    import gzip
    from ouroboros.tools import services

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setenv("UNSELECTED_660_SECRET", "synthetic-host-only")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    workspace = tmp_path / "project with spaces"
    workspace.mkdir()
    cwd = workspace / "chosen cwd"
    cwd.mkdir()
    script = workspace / "observe.py"
    script.write_text('''import json, os, pathlib, sys, time
sys.stdout.reconfigure(newline=OUTPUT_NEWLINE)
observed = {"cwd": os.getcwd(), "token": os.environ["TOKEN"],
    "empty": os.environ["EMPTY"], "proxy": os.environ["HTTPS_PROXY"],
    "unselected": os.environ.get("UNSELECTED_660_SECRET")}
pathlib.Path("observed.json").write_text(json.dumps(observed))
print("TOKEN=" + os.environ["TOKEN"], flush=True)
print("READY", flush=True)
time.sleep(30)
'''.replace("OUTPUT_NEWLINE", repr(output_newline)), encoding="utf-8")
    env = {"TOKEN": 'synthetic-660-quote"\\tail' + secret_newline + 'private-fragment-660', "EMPTY": "",
           "HTTPS_PROXY": "http://synthetic-user:synthetic-pass@127.0.0.1:7777",
           "DEPLOYMENT_MODE": "running", "FIELD_NAME": "state"}
    monkeypatch.setattr(services, "load_settings", lambda: {"TEST_SERVICE_KEY": env["TOKEN"]})
    registry = ToolRegistry(repo_dir=tmp_path / "system", drive_root=tmp_path / "data")
    ctx = ToolContext(repo_dir=tmp_path / "system", drive_root=tmp_path / "data",
                      workspace_root=workspace, workspace_mode="external", task_id="selected-env")
    if executor_kind:
        ctx.executor_ref = {"type": "local", "workspace_host_path": str(workspace),
                            "workspace_backend_path": "/workspace"}
    registry.set_context(ctx)
    try:
        started = registry.execute("start_service", {"name": "selected", "cmd": [sys.executable, str(script)],
            "cwd": str(cwd), "env": {key: value for key, value in env.items() if key != "TOKEN"},
            "env_from_settings": {"TOKEN": "TEST_SERVICE_KEY"},
            "readiness": {"log_contains": "READY", "timeout_sec": 3}})
        assert json.loads(started)["ready"]
        assert json.loads(started)["state"] == "running"
        observed = json.loads((cwd / "observed.json").read_text())
        assert observed == {"cwd": str(cwd), "token": env["TOKEN"], "empty": "",
                            "proxy": env["HTTPS_PROXY"], "unselected": None}
        logs = registry.execute("service_logs", {"name": "selected"})
        status = registry.execute("service_status", {"name": "selected"})
        assert json.loads(status)["state"] == "running"
        assert env["TOKEN"] not in started + logs + status
        assert json.dumps(env["TOKEN"])[1:-1] not in logs
        assert "private-fragment-660" not in logs
        assert "***" in json.loads(logs)["tail"]
        if not executor_kind:
            ref = json.loads(logs)["full_log_ref"]
            assert env["TOKEN"] not in gzip.decompress(Path(ref["path"]).read_bytes()).decode()
    finally:
        stopped = json.loads(services._stop_service(ctx, "selected"))
    finalization = stopped["log_finalization"]
    assert finalization["deleted_live_log"] and not finalization["errors"]
    final = gzip.decompress(Path(finalization["full_log_ref"]["path"]).read_bytes()).decode()
    assert "private-fragment-660" not in final and "READY" in final
    assert services.prune_service_logs(ctx.drive_root, retention_days=0)["archived_files"] == 0


def test_service_baseline_preserves_allowed_values_without_inheriting_credentials(monkeypatch):
    from ouroboros.tools.services import _service_env
    from ouroboros.workspace_executor import _executor_service_env

    value = "https://synthetic-user:synthetic-password@127.0.0.1/modules"
    monkeypatch.setenv("NODE_PATH", value)
    monkeypatch.setenv("UNSELECTED_660_SECRET", "synthetic-host-only")
    # The login name is passed through (keychain/identity lookups key on it);
    # a secret-shaped name that merely starts the same way still is not.
    monkeypatch.setenv("USER", "synthetic-login")
    monkeypatch.setenv("LOGNAME", "synthetic-login")
    monkeypatch.setenv("USERNAME", "synthetic-login")
    monkeypatch.setenv("USER_API_TOKEN", "synthetic-host-only")
    for build in (_service_env, _executor_service_env):
        env = build()
        assert env["NODE_PATH"] == value
        assert env["USER"] == "synthetic-login"
        assert env["LOGNAME"] == "synthetic-login"
        assert env["USERNAME"] == "synthetic-login"
        assert "UNSELECTED_660_SECRET" not in env
        assert "USER_API_TOKEN" not in env


@pytest.mark.parametrize("invalid", [[], {"BAD=NAME": "x"}, {"KEY": "x\x00y"}])
def test_service_rejects_invalid_env_without_spawning(tmp_path, monkeypatch, invalid):
    from ouroboros.tools.services import _start_service
    monkeypatch.setattr("ouroboros.process_custody.spawn_supervised", lambda *a, **k: pytest.fail("must not spawn"))
    result = _start_service(ToolContext(repo_dir=tmp_path, drive_root=tmp_path), [sys.executable], env=invalid)
    assert "TOOL_ARG_ERROR" in result


def test_docker_service_only_forwards_selected_env_names(tmp_path, monkeypatch):
    import os
    from ouroboros import workspace_executor as executor

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path / "data", task_id="docker-env",
        executor_ref={"type": "docker_exec", "container_name": "controlled", "network": "host",
                      "workspace_host_path": str(workspace), "workspace_backend_path": "/project"})
    selected = {"TOKEN": "synthetic-660-docker", "PATH": "/backend/bin", "EMPTY": "",
                "DOCKER_HOST": "tcp://backend-only:1234"}
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout="123\n" if "nohup" in cmd[-1] else "running\n", stderr="")

    fake_docker_cli(monkeypatch, run)
    payload = executor.start_service(ctx, name="selected", cmd=["server"], host_cwd=workspace,
        cwd_root="active_workspace", readiness={"timeout_sec": 0}, outputs=[], before_outputs={},
        env=selected, env_overlay={"PATH": "/host-only/node", "HOST_ONLY": "never-forward"})
    cmd, kwargs = next(call for call in calls if "nohup" in call[0][-1])
    aliases = cmd[3:2 + 2 * len(selected):2]
    assert all(alias.startswith("OUROBOROS_SERVICE_ENV_") for alias in aliases)
    assert [kwargs["env"][alias] for alias in aliases] == list(selected.values())
    assert kwargs["env"]["PATH"] == os.environ["PATH"]
    assert kwargs["env"].get("DOCKER_HOST") == os.environ.get("DOCKER_HOST")
    assert "/host-only/node" not in str(kwargs) and "HOST_ONLY" not in cmd
    assert selected["TOKEN"] not in str(cmd) + json.dumps(payload)
    assert payload["backend_cwd"] == "/project"


def test_docker_environment_wrapper_preserves_values_in_real_shell(tmp_path):
    import os
    import shlex
    from ouroboros import workspace_executor as executor

    if os.name == "nt":
        pytest.skip("Docker backend shell is POSIX")
    aliases = {"TOKEN": "OUROBOROS_SERVICE_ENV_A", "odd.name": "OUROBOROS_SERVICE_ENV_B"}
    expected = {"TOKEN": 'synthetic-660-quote"\n$(not-a-command)', "odd.name": ""}
    record = SimpleNamespace(cmd=[sys.executable, "-c",
        "import os,json; print(json.dumps({key:os.environ.get(key) for key in ['TOKEN','odd.name','OUROBOROS_SERVICE_ENV_A','OUROBOROS_SERVICE_ENV_B']}))"],
        backend_cwd=str(tmp_path))
    shell = executor._docker_service_start_shell(record, str(tmp_path / "log"), aliases)
    # Exercise the exact payload executed by both setsid/non-setsid branches,
    # in a foreground owned child so this probe cannot leave a service behind.
    tokens = shlex.split(shell)
    command = tokens[tokens.index("-c") + 1]
    result = subprocess.run(["sh", "-c", command], cwd=tmp_path,
        env={**os.environ, **{aliases[key]: value for key, value in expected.items()}},
        capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    observed = json.loads(result.stdout)
    assert {key: observed[key] for key in expected} == expected
    assert observed["OUROBOROS_SERVICE_ENV_A"] is None and observed["OUROBOROS_SERVICE_ENV_B"] is None


def test_executor_local_service_lifecycle_hides_private_snapshot(tmp_path, monkeypatch):
    import ouroboros.safety as safety_mod
    import ouroboros.workspace_executor as workspace_executor

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr(safety_mod, "check_safety", lambda *a, **k: (True, ""))
    bootstrap_calls: list[str] = []
    monkeypatch.setattr(workspace_executor, "bootstrap_process_path", lambda: bootstrap_calls.append("bootstrap"))
    system_repo = tmp_path / "system"
    workspace = tmp_path / "workspace"
    data = tmp_path / "data"
    _init_repo(system_repo)
    _init_repo(workspace)
    data.mkdir()
    ctx = ToolContext(
        repo_dir=system_repo,
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="svc-test",
        executor_ref={
            "type": "local",
            "id": "local-service",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    registry = ToolRegistry(repo_dir=system_repo, drive_root=data)
    registry.set_context(ctx)

    started = json.loads(
        registry.execute(
            "start_service",
            {
                "name": "svc",
                "cmd": [
                    sys.executable,
                    "-c",
                    "import os,time; os.write(1, b'READY\\n' + b'x' * 25000); time.sleep(30)",
                ],
                "readiness": {"log_contains": "READY", "timeout_sec": 5},
            },
        )
    )
    status = json.loads(registry.execute("service_status", {"name": "svc"}))
    logs = json.loads(registry.execute("service_logs", {"name": "svc", "tail": 1000}))
    stopped_raw = registry.execute("stop_service", {"name": "svc"})
    stopped = json.loads(stopped_raw)

    assert started["ready"] is True
    assert started["ready_observed_at"]
    assert status["state"] == "running"
    assert "READY" not in logs["tail"]
    assert "x" in logs["tail"]
    assert stopped["state"] == "stopped"
    assert "_before_outputs" not in stopped_raw
    assert bootstrap_calls


def test_start_service_with_executor_ref_uses_local_for_unmapped_task_drive_cwd(tmp_path, monkeypatch):
    import ouroboros.safety as safety_mod
    from ouroboros.tool_access import resource_root_path

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr(safety_mod, "check_safety", lambda *a, **k: (True, ""))
    system_repo = tmp_path / "system"
    workspace = tmp_path / "workspace"
    data = tmp_path / "data"
    _init_repo(system_repo)
    _init_repo(workspace)
    data.mkdir()
    ctx = ToolContext(
        repo_dir=system_repo,
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="svc-task-drive",
        executor_ref={
            "type": "local",
            "id": "local-service",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    task_drive = resource_root_path(ctx, "task_drive")
    task_drive.mkdir(parents=True, exist_ok=True)
    registry = ToolRegistry(repo_dir=system_repo, drive_root=data)
    registry.set_context(ctx)

    started = json.loads(
        registry.execute(
            "start_service",
            {
                "name": "svc",
                "cmd": [sys.executable, "-c", "import time; print('READY', flush=True); time.sleep(30)"],
                "cwd": str(task_drive),
                "readiness": {"log_contains": "READY", "timeout_sec": 5},
            },
        )
    )
    status = json.loads(registry.execute("service_status", {"name": "svc"}))
    logs = json.loads(registry.execute("service_logs", {"name": "svc", "tail": 1000}))
    stopped = json.loads(registry.execute("stop_service", {"name": "svc"}))

    assert "executor" not in started
    assert started["cwd_root"] == "task_drive"
    assert status["state"] == "running"
    assert "READY" in logs["tail"]
    assert stopped["state"] == "exited"


def test_executor_local_service_can_restart_after_exit(tmp_path, monkeypatch):
    import ouroboros.safety as safety_mod

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr(safety_mod, "check_safety", lambda *a, **k: (True, ""))
    system_repo = tmp_path / "system"
    workspace = tmp_path / "workspace"
    data = tmp_path / "data"
    _init_repo(system_repo)
    _init_repo(workspace)
    data.mkdir()
    ctx = ToolContext(
        repo_dir=system_repo,
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="svc-restart",
        executor_ref={
            "type": "local",
            "id": "local-service",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    registry = ToolRegistry(repo_dir=system_repo, drive_root=data)
    registry.set_context(ctx)

    first = json.loads(registry.execute("start_service", {"name": "short", "cmd": [sys.executable, "-c", "print('one')"]}))
    import time

    time.sleep(0.5)
    second = json.loads(registry.execute("start_service", {"name": "short", "cmd": [sys.executable, "-c", "print('two')"]}))

    assert first["backend_pid"] != second["backend_pid"]
    assert second.get("note") != "already_running"
    records = list((data / "state" / "workspace_executor_processes").glob("*.json"))
    assert len(records) == 1
    durable = json.loads(records[0].read_text(encoding="utf-8"))
    assert str(durable["host_pid"]) == str(second["backend_pid"])
    assert str(durable["host_pid"]) != str(first["backend_pid"])


def test_executor_local_service_sanitizes_env_and_redacts_logs(tmp_path, monkeypatch):
    import ouroboros.safety as safety_mod

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-executor-service")
    monkeypatch.setattr(safety_mod, "check_safety", lambda *a, **k: (True, ""))
    system_repo = tmp_path / "system"
    workspace = tmp_path / "workspace"
    data = tmp_path / "data"
    _init_repo(system_repo)
    _init_repo(workspace)
    data.mkdir()
    ctx = ToolContext(
        repo_dir=system_repo,
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="svc-env",
        executor_ref={
            "type": "local",
            "id": "local-service",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    registry = ToolRegistry(repo_dir=system_repo, drive_root=data)
    registry.set_context(ctx)

    registry.execute(
        "start_service",
        {
            "name": "svc",
            "cmd": [
                sys.executable,
                "-c",
                "import os, time; print(os.environ.get('OPENROUTER_API_KEY','missing'), flush=True); time.sleep(30)",
            ],
            "readiness": {"log_contains": "missing", "timeout_sec": 5},
        },
    )
    logs = json.loads(registry.execute("service_logs", {"name": "svc", "tail": 1000}))
    registry.execute("stop_service", {"name": "svc"})

    assert "missing" in logs["tail"]
    assert "sk-secret-executor-service" not in logs["tail"]


def test_executor_service_status_and_durable_record_redact_secret_like_args(tmp_path, monkeypatch):
    import ouroboros.safety as safety_mod

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr(safety_mod, "check_safety", lambda *a, **k: (True, ""))
    system_repo = tmp_path / "system"
    workspace = tmp_path / "workspace"
    data = tmp_path / "data"
    _init_repo(system_repo)
    _init_repo(workspace)
    data.mkdir()
    secret = "OPENAI_API_KEY=sk-secretservicetraceabcdefghijk123456"
    ctx = ToolContext(
        repo_dir=system_repo,
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="svc-redact",
        executor_ref={
            "type": "local",
            "id": "local-service",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    registry = ToolRegistry(repo_dir=system_repo, drive_root=data)
    registry.set_context(ctx)

    registry.execute(
        "start_service",
        {
            "name": "svc",
            "cmd": [sys.executable, "-c", "import time; print('READY', flush=True); time.sleep(30)", secret],
            "readiness": {"log_contains": "READY", "timeout_sec": 5},
        },
    )
    try:
        status_raw = registry.execute("service_status", {"name": "svc"})
        records = list((data / "state" / "workspace_executor_processes").glob("*.json"))
        durable_text = "\n".join(path.read_text(encoding="utf-8") for path in records)
    finally:
        registry.execute("stop_service", {"name": "svc"})

    assert secret not in status_raw
    assert secret not in durable_text
    assert '"readiness"' not in durable_text
    assert "***REDACTED***" in status_raw
    assert "***REDACTED***" in durable_text


def test_executor_services_participate_in_task_and_global_cleanup(tmp_path, monkeypatch):
    import ouroboros.safety as safety_mod
    from ouroboros.tools.services import kill_all_services, stop_task_services
    import ouroboros.workspace_executor as workspace_executor

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr(safety_mod, "check_safety", lambda *a, **k: (True, ""))
    workspace_executor._SERVICES.clear()
    system_repo = tmp_path / "system"
    workspace = tmp_path / "workspace"
    data = tmp_path / "data"
    _init_repo(system_repo)
    _init_repo(workspace)
    data.mkdir()
    ctx = ToolContext(
        repo_dir=system_repo,
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="svc-cleanup",
        executor_ref={
            "type": "local",
            "id": "local-service",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    registry = ToolRegistry(repo_dir=system_repo, drive_root=data)
    registry.set_context(ctx)

    registry.execute("start_service", {"name": "tasksvc", "cmd": [sys.executable, "-c", "import time; time.sleep(30)"]})
    stopped = stop_task_services(ctx)
    assert any(item.get("name") == "tasksvc" for item in stopped)
    assert workspace_executor.service_status(ctx, "tasksvc") is None

    registry.execute("start_service", {"name": "globalsvc", "cmd": [sys.executable, "-c", "import time; time.sleep(30)"]})
    killed = kill_all_services(data)
    assert any(item.get("name") == "globalsvc" for item in killed)
    assert workspace_executor.service_status(ctx, "globalsvc") is None


@pytest.mark.parametrize("missing", [False, True])
def test_automatic_local_executor_stop_finalizes_declared_outputs(project, missing):
    from ouroboros import artifacts, loop_budget, workspace_executor
    from ouroboros.tools import services
    registry, workspace, _ = project
    ctx = registry._ctx
    ctx.executor_ref = {"type": "local", "workspace_host_path": str(workspace),
                        "workspace_backend_path": "/workspace"}
    started = registry.execute_result("start_service", {
        "name": "automatic-output", "outputs": ["answer.txt"],
        "cmd": [sys.executable, "-c", "from pathlib import Path; import time; "
                "Path('answer.txt').write_text('service-bytes'); print('READY', flush=True); time.sleep(60)"],
        "readiness": {"log_contains": "READY", "timeout_sec": 10},
    })
    assert started.status == "ok", started.text
    try:
        if missing:
            (workspace / "answer.txt").unlink()
        completion = SimpleNamespace(drive_root=ctx.drive_root, task_id=ctx.task_id, tools=registry,
                                     drive_logs=ctx.drive_logs(), event_queue=None, llm_trace={})
        assert loop_budget._finalize_task_services(completion)
        [event] = completion.llm_trace["verification_events"]
        assert event["kind"] == "services_stopped"
        stopped = event["services"]
        print(json.dumps(stopped))
        assert len(stopped) == 1 and stopped[0]["lifecycle"] == "stopped"
        assert stopped[0]["artifact_output_failed"] is missing
        assert not any(key.startswith("_") for key in stopped[0])
        assert workspace_executor.service_status(ctx, "automatic-output") is None
        assert not loop_budget._finalize_task_services(completion)
        records = artifacts.collect_task_artifact_records(ctx.drive_root, ctx.task_id, require_registered=True)
        if missing:
            assert "missing output" in stopped[0]["artifact_outputs"] and not records
        else:
            assert {row["kind"] for row in records} == {"process_output", "service_output_version"}
            assert all(Path(row["path"]).read_text() == "service-bytes" for row in records)
    finally:
        services._stop_service(ctx, "automatic-output")


def test_executor_keep_alive_service_survives_task_teardown(tmp_path, monkeypatch):
    import ouroboros.safety as safety_mod
    import ouroboros.workspace_executor as workspace_executor
    from ouroboros.tools.services import kill_all_services, stop_task_services

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr(safety_mod, "check_safety", lambda *a, **k: (True, ""))
    workspace_executor._SERVICES.clear()
    system_repo = tmp_path / "system"
    workspace = tmp_path / "workspace"
    data = tmp_path / "data"
    _init_repo(system_repo)
    _init_repo(workspace)
    data.mkdir()
    ctx = ToolContext(
        repo_dir=system_repo,
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="svc-keep",
        executor_ref={
            "type": "local",
            "id": "local-service",
            "workspace_host_path": str(workspace),
            "workspace_backend_path": "/workspace",
        },
    )
    registry = ToolRegistry(repo_dir=system_repo, drive_root=data)
    registry.set_context(ctx)

    registry.execute("start_service", {
        "name": "keptsvc",
        "cmd": [sys.executable, "-c", "import time; time.sleep(30)"],
        "keep_alive": True,
    })
    finalized = stop_task_services(ctx)
    assert finalized[0]["name"] == "keptsvc"
    assert finalized[0]["lifecycle"] == "kept"
    assert workspace_executor.service_status(ctx, "keptsvc") is not None

    killed = kill_all_services(data)
    assert any(item.get("name") == "keptsvc" for item in killed)
    assert workspace_executor.service_status(ctx, "keptsvc") is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX legacy executor records authorize measured process cleanup")
def test_executor_panic_cleanup_kills_durable_foreground_and_service_processes(tmp_path):
    import time
    import ouroboros.workspace_executor as workspace_executor
    from ouroboros.platform_layer import subprocess_new_group_kwargs

    data = tmp_path / "data"
    data.mkdir()
    foreground = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        **subprocess_new_group_kwargs(),
    )
    service = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        **subprocess_new_group_kwargs(),
    )
    try:
        workspace_executor._register_process(
            data,
            {
                "record_type": "foreground",
                "executor_type": "local",
                "executor_id": "local-foreground",
                "host_pid": foreground.pid,
            },
        )
        workspace_executor._register_process(
            data,
            {
                "record_type": "service",
                "service_id": "task:svc",
                "task_id": "task",
                "name": "svc",
                "executor_type": "local",
                "executor_id": "local-service",
                "host_pid": service.pid,
            },
        )

        killed_foreground = workspace_executor.kill_all_foreground(data, wait=False)
        killed_services = workspace_executor.kill_all_services(data, wait=False)

        deadline = time.time() + 15
        while time.time() < deadline and (foreground.poll() is None or service.poll() is None):
            time.sleep(0.05)
        assert foreground.poll() is not None
        assert service.poll() is not None
        assert any(item.get("executor_type") == "local" for item in killed_foreground)
        assert any(item.get("service_id") == "task:svc" for item in killed_services)
        assert not list((data / "state" / "workspace_executor_processes").glob("*.json"))
    finally:
        for proc in (foreground, service):
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)


@pytest.mark.skipif(os.name == "nt", reason="POSIX legacy executor records authorize measured process cleanup")
def test_executor_cleanup_scans_child_drive_records_from_parent_data_root(tmp_path):
    import time
    import ouroboros.workspace_executor as workspace_executor
    from ouroboros.platform_layer import subprocess_new_group_kwargs

    data = tmp_path / "data"
    child_data = data / "state" / "headless_tasks" / "task-1" / "data"
    child_data.mkdir(parents=True)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        **subprocess_new_group_kwargs(),
    )
    # kill_all_foreground's PID-reuse safety check compares the process command-sha recorded at
    # registration against the one it recomputes at kill time. Right after fork+exec the child's
    # command line may not yet be readable, so registering too eagerly makes the two shas diverge
    # and the kill is silently skipped (flaky). Wait until the command-sha is readable & stable.
    for _ in range(200):
        if workspace_executor._process_command_sha256(proc.pid):
            break
        time.sleep(0.02)
    try:
        workspace_executor._register_process(
            child_data,
            {
                "record_type": "foreground",
                "executor_type": "local",
                "executor_id": "child-local",
                "host_pid": proc.pid,
            },
        )
        killed = workspace_executor.kill_all_foreground(data, wait=False)
        deadline = time.time() + 15
        while time.time() < deadline and proc.poll() is None:
            time.sleep(0.05)
        assert proc.poll() is not None
        assert any(item.get("executor_type") == "local" for item in killed)
        assert not list((child_data / "state" / "workspace_executor_processes").glob("*.json"))
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


@pytest.mark.parametrize("wait", [False, True], ids=["panic-settle", "waited-cleanup"])
def test_windows_executor_cleanup_finds_child_drive_records_without_pid_stop(tmp_path, monkeypatch, wait):
    """A matching Windows birth allows reading a foreground row, not signalling it; the service needs proof too."""
    from ouroboros import platform_layer, process_identity, workspace_executor as executor
    from ouroboros.owned_shutdown import executor_record_paths

    data = tmp_path / "data"
    child_data = data / "state" / "headless_tasks" / "task-1" / "data"
    child_data.mkdir(parents=True)
    pid, birth = 2**31 - 1, "win-filetime:42"  # inert observation pair; nothing is started or opened by PID
    monkeypatch.setattr(executor, "IS_WINDOWS", True)
    monkeypatch.setattr(executor, "_process_command_sha256", lambda _: "")
    monkeypatch.setattr(process_identity, "process_kernel_birth", lambda actual: birth if actual == pid else None)
    monkeypatch.setattr(executor, "pid_provably_gone", lambda _: False)

    def cannot_signal(*_args, **_kwargs):
        pytest.fail("cleanup without a Job must not signal a Windows PID")

    monkeypatch.setattr(executor, "_kill_host_pid", cannot_signal)
    monkeypatch.setattr(executor, "kill_pid_tree", cannot_signal)
    monkeypatch.setattr(platform_layer, "kill_pid_tree", cannot_signal)
    facts = {"executor_type": "local", "host_pid": pid, "host_birth": birth}
    fg = executor._register_process(child_data, {**facts, "record_type": "foreground"})
    svc = executor._register_process(child_data, {**facts, "record_type": "service", "service_id": "task:svc",
                                                 "task_id": "task", "name": "svc"})
    (foreground,) = executor.kill_all_foreground(data, wait=wait)
    (service,) = executor.kill_all_services(data, wait=wait)
    assert foreground["id"] == fg.stem and service["service_id"] == "task:svc"
    for kind, path, receipt in (("foreground", fg, foreground), ("service", svc, service)):
        assert receipt["state"] == "cleanup_pending" and receipt["cleanup_dispatched"] is False, receipt
        assert path.is_file() and path in executor_record_paths(data, kind)

    # When the exact records' process is finally measured absent, their debt can settle without any signal.
    monkeypatch.setattr(executor, "pid_provably_gone", lambda actual: actual == pid)
    for results in (executor.kill_all_foreground(data), executor.kill_all_services(data)):
        (settled,) = results
        assert settled["state"] == "stopped" and settled["cleanup_dispatched"] is True, settled
    assert not fg.exists() and not svc.exists()


def test_executor_readiness_scans_before_large_log_suffix(tmp_path, monkeypatch):
    import ouroboros.workspace_executor as workspace_executor

    log_path = tmp_path / "executor-service.log"
    log_path.write_bytes(b"READY\n" + (b"x" * 25_000))
    record = SimpleNamespace(
        executor=SimpleNamespace(kind="local"),
        backend_log_path=str(log_path),
        local_proc=SimpleNamespace(poll=lambda: None),
        readiness={"log_contains": "READY", "timeout_sec": 1},
        ready_observed_at="",
        readiness_lock=threading.RLock(),
    )
    monkeypatch.setattr(workspace_executor.time, "sleep", lambda _: pytest.fail("marker already present"))

    workspace_executor._wait_readiness(record)

    assert record.ready_observed_at


@pytest.mark.parametrize(("option", "expected"), [({}, 5.0), ({"timeout_sec": 0}, 0.0)])
def test_executor_start_uses_the_validated_readiness_timeout(tmp_path, monkeypatch, option, expected):
    """The real tool forwarder supplies the same default as a native start; 0 still skips the wait."""
    from ouroboros import workspace_executor
    from ouroboros.tools import services

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **kw: (True, ""))
    workspace = tmp_path / "project"
    workspace.mkdir()
    ctx = ToolContext(repo_dir=tmp_path / "system", drive_root=tmp_path / "data", task_id="fake-start",
                      workspace_root=workspace, workspace_mode="external")
    ctx.executor_ref = {"type": "local", "workspace_host_path": str(workspace),
                        "workspace_backend_path": "/workspace"}
    log = tmp_path / "service.log"
    log.touch()
    ticks = [0.0]

    def poll_again(delay):
        ticks[0] += delay
        log.write_text("READY\n", encoding="utf-8")

    monkeypatch.setattr(workspace_executor, "time", SimpleNamespace(monotonic=lambda: ticks[0], sleep=poll_again))

    def synthetic_start(_ctx, *, readiness, **_kwargs):
        assert readiness == {"log_contains": "READY", "timeout_sec": expected}
        record = SimpleNamespace(executor=SimpleNamespace(kind="local"), backend_log_path=str(log),
            local_proc=SimpleNamespace(poll=lambda: None), readiness=readiness, ready_observed_at="",
            readiness_log_offset=0, readiness_log_carry=b"", readiness_log_identity=None,
            readiness_lock=threading.RLock())
        monkeypatch.setattr(workspace_executor, "_safe_service_state", lambda _: "running")
        workspace_executor._wait_readiness(record)
        return {"state": "running", "marker_seen": bool(record.ready_observed_at)}

    monkeypatch.setattr(services, "executor_start_service", synthetic_start)
    seen = json.loads(services._start_service(ctx, cmd=[sys.executable], name="fake",
                      cwd=str(workspace), readiness={"log_contains": "READY", **option}))
    assert seen["marker_seen"] is bool(expected)


def test_executor_local_readiness_scan_stops_at_the_bytes_present_at_entry(tmp_path, monkeypatch):
    """A local log that grows while it is read must not extend one readiness scan.

    The scan covers the bytes the log had when it entered, so the readiness
    lock is released instead of being held while the file's end keeps
    moving.  The cursor and the marker-boundary carry survive, so the
    marker split across that boundary is found by the next scan, exactly once.
    """
    import ouroboros.workspace_executor as workspace_executor

    log_path = growing_log.write_split_marker_log(tmp_path / "growing.log")
    record = SimpleNamespace(
        executor=SimpleNamespace(kind="local"),
        backend_log_path=str(log_path),
        readiness={"log_contains": "READY", "timeout_sec": 1},
        ready_observed_at="",
        readiness_log_offset=0,
        readiness_log_carry=b"",
        readiness_log_identity=None,
        readiness_lock=threading.RLock(),
    )

    growing_log.install_growing_log(monkeypatch, log_path)

    # the first scan sees only the bytes present when it entered
    assert workspace_executor._read_local_service_marker(record, log_path, "READY") is False
    assert record.readiness_log_offset == 128
    assert record.readiness_log_carry == b"xxRE"

    # the next scan resumes at that byte and the split marker is found once
    assert workspace_executor._read_local_service_marker(record, log_path, "READY") is True
    assert record.readiness_log_offset == 132


@pytest.mark.parametrize("observer", ["status", "logs"])
def test_executor_starter_accepts_another_readers_first_marker(tmp_path, monkeypatch, observer):
    from ouroboros import workspace_executor as executor

    log = tmp_path / "demo.log"
    log.write_bytes(b"boot\n")
    record = executor._ExecutorService(
        service_id="task:demo", task_id="task", name="demo",
        executor=SimpleNamespace(executor_id="local", kind="local", network="host"),
        cmd=["demo"], host_cwd=tmp_path, backend_cwd="/workspace", cwd_root="active_workspace",
        outputs=[], before_outputs={}, backend_log_path=str(log), local_proc=SimpleNamespace(poll=lambda: None),
        readiness={"log_contains": "READY", "timeout_sec": 20},
    )
    ctx = SimpleNamespace(task_id="task")
    monkeypatch.setitem(executor._SERVICES, record.service_id, record)
    seen = []

    def between_polls(_seconds):
        assert not seen, "starter waited again after the other observer consumed READY"
        assert record.readiness_log_offset == len(b"boot\n")
        with log.open("ab") as out:
            out.write(b"READY\n")
        payload = (executor.service_status(ctx, "demo") if observer == "status"
                   else executor.service_logs(ctx, "demo", 128))
        assert payload["state"] == "running" and payload["ready"]
        seen.append(payload["ready_observed_at"])
        monkeypatch.setattr(executor, "_read_local_service_marker",
                            lambda *args: pytest.fail("rescanned an already observed marker"))

    monkeypatch.setattr(executor.time, "sleep", between_polls)
    executor._wait_readiness(record)
    payload = executor._service_payload(record)
    assert seen == [payload["ready_observed_at"]] and seen[0]
    assert payload["state"] == "running" and payload["ready"]
    record.local_proc.poll = lambda: 0
    final = executor.service_status(ctx, "demo")
    assert (final["state"], final["ready"], final["ready_observed_at"]) == ("exited", False, seen[0])


def test_executor_terminal_payload_clears_readiness(tmp_path):
    import ouroboros.workspace_executor as workspace_executor

    record = SimpleNamespace(
        service_id="task:svc",
        name="svc",
        task_id="task",
        executor=SimpleNamespace(
            executor_id="local-service",
            kind="local",
            network="host",
        ),
        backend_pid="4321",
        backend_cwd="/workspace",
        host_cwd=tmp_path,
        cwd_root="active_workspace",
        cwd_base=str(tmp_path),
        cwd_source="active_workspace",
        skill_name="",
        cmd=["service"],
        outputs=[],
        keep_alive=False,
        backend_log_path=str(tmp_path / "service.log"),
        started_at=workspace_executor.time.time(),
        ready_observed_at="first-observation",
    )

    payload = workspace_executor._service_payload(record, state="exited")

    assert payload["state"] == "exited"
    assert payload["ready"] is False
    assert payload["ready_observed_at"] == "first-observation"


@pytest.mark.parametrize("unknown_from", ["service", "custody"])
def test_service_log_waits_for_unknown_writer_custody(tmp_path, monkeypatch, unknown_from):
    from ouroboros import body_candidate
    from ouroboros.tools import services

    path = tmp_path / "services" / "unknown-task" / "quiet.log"
    path.parent.mkdir(parents=True)
    path.write_text("kept until proven stopped\n")
    os.utime(path, (1, 1))
    monkeypatch.setattr(services, "service_execution_facts",
                        lambda _key: {"state": "unknown"} if unknown_from == "service" else None)
    monkeypatch.setattr(body_candidate, "live_lineage_processes",
                        lambda *_args: [-1] if unknown_from == "custody" else [])
    assert services.prune_service_logs(tmp_path, retention_days=0)["retained_files"] == 1 and path.exists()
    monkeypatch.setattr(services, "service_execution_facts", lambda _key: {"state": "exited"})
    monkeypatch.setattr(body_candidate, "live_lineage_processes", lambda *_args: [])
    assert services.prune_service_logs(tmp_path, retention_days=0)["archived_files"] == 1 and not path.exists()
