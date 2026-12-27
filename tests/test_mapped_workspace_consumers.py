"""Managed Projects keep the selected service address while Git speaks from the executor."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
from contextlib import contextmanager
from types import SimpleNamespace

import pytest


@pytest.fixture
def mapped(tmp_path, monkeypatch, request):
    from ouroboros import deployment_policy

    if os.name == "nt":
        pytest.skip("managed execution requires a POSIX host")
    repo, drive, host = (tmp_path.resolve() / name for name in ("repo", "data", "work"))
    for folder in (repo, drive, host):
        folder.mkdir()
    (drive / "state").mkdir()
    (drive / "state/state.json").write_text("{}", encoding="utf-8")
    policy = tmp_path / "policy.json"
    folder, mounts = host / "app", [(host, "/work")]
    if getattr(request, "param", None) == "overlap":
        folder, cover = host / "sub/app", host.parent / "cover"
        folder.parent.mkdir()
        cover.mkdir()
        mounts = [(host, "/workspace"), (host, "/src"), (cover, "/workspace/sub"), (folder, "/src/sub/app")]
    executor = {"type": "docker_exec", "container_name": "work", "path_mappings": [
        {"host_path": str(source), "backend_path": target} for source, target in mounts
    ]}
    if getattr(request, "param", None) == "network-none":
        executor["network"] = "none"
    policy.write_text(json.dumps({"version": 1, "execution": {"executor": executor}}), encoding="utf-8")
    monkeypatch.delenv(deployment_policy.GENERATION_ENV, raising=False)
    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)
    monkeypatch.setenv(deployment_policy.POLICY_ENV, str(policy))
    monkeypatch.setattr("ouroboros.config.DATA_DIR", drive)
    deployment_policy.reset_for_tests()
    yield SimpleNamespace(REPO_DIR=repo, DRIVE_ROOT=drive, folder=folder)
    deployment_policy.reset_for_tests()


@pytest.mark.parametrize("head_state", ["known", "stale", "plain", "unborn", "unreadable", "unsettled"])
def test_inherited_external_workspace_binds_executor_head(mapped, monkeypatch, head_state):
    from ouroboros import work_domain
    from ouroboros.tool_access_reads import capture_parent_workspace
    from ouroboros.tools.tool_context import ToolContext
    from supervisor.events_subagent_admission import _resolve_subagent_constraint

    folder = mapped.folder
    folder.mkdir()
    if head_state in {"known", "stale"}:
        # The executor confirms app as the worktree root even though discovery started at its parent .git.
        marker = folder.parent / ".git"
        marker.mkdir()
        (marker / "config").write_text("[core]\n\tworktree = ../app\n", encoding="utf-8")
        assert not (folder / ".git").exists()
    elif head_state != "plain":
        (folder / ".git").write_text("gitdir: /work/main/.git/worktrees/app\n", encoding="utf-8")
    calls, expected_head = [], "1" * 40
    geometry = ("env", "LC_ALL=C", "git", "rev-parse", "--is-bare-repository", "--show-toplevel")
    head = ("git", "rev-parse", "--verify", "HEAD^{commit}")

    def executor(argv, *, cwd=None, **_options):
        calls.append(tuple(argv))
        assert cwd == str(folder) or argv[0] == "head" and cwd is None
        if tuple(argv) == geometry:
            answer = ((128, b"", b"fatal: not a git repository (or any of the parent directories): .git\n")
                      if head_state == "plain" else (0, b"false\n/work/app\n", b""))
        elif tuple(argv) == head:
            answer = ((0, (expected_head + "\n").encode("ascii"), b"") if head_state in {"stale", "known", "unsettled"}
                      else (128, b"", b"fatal: Needed a single revision\n"))
        elif argv == ["git", "symbolic-ref", "--quiet", "HEAD"]:
            answer = (0, b"refs/heads/new\n", b"") if head_state == "unborn" else (1, b"", b"")
        elif argv == ["git", "show-ref", "--verify", "--quiet", "refs/heads/new"]:
            answer = (1, b"", b"")
        elif argv == ["git", "rev-parse", "--path-format=absolute", "--git-path", "logs/HEAD"]:
            answer = (0, b"/work/main/.git/worktrees/app/logs/HEAD\n", b"")
        elif argv == ["head", "-c", "1", "--", "/work/main/.git/worktrees/app/logs/HEAD"]:
            answer = (0, b"", b"")
        else:
            pytest.fail(f"Unexpected executor command: {argv}")
        result = subprocess.CompletedProcess(argv, *answer)
        result.backend_settled = head_state != "unsettled" or tuple(argv) != head
        result.cli_settled = True
        return result

    host_run = subprocess.run

    def guarded_run(argv, **kwargs):
        cwd = kwargs.get("cwd")
        if cwd and pathlib.Path(cwd).is_relative_to(folder.parent):
            pytest.fail(f"Service Git was called in the work domain: {argv}")
        return host_run(argv, **kwargs)

    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    monkeypatch.setattr(subprocess, "run", guarded_run)
    monkeypatch.setattr(work_domain, "run_in_work", executor)
    parent = ToolContext(repo_dir=mapped.REPO_DIR, drive_root=mapped.DRIVE_ROOT,
                         workspace_root=folder, workspace_mode="external")
    inherited = capture_parent_workspace(parent)
    result, root, mode, refusal = _resolve_subagent_constraint(
        mapped, tid="child", parent_task_id="parent", workspace_root=inherited["root"],
        workspace_mode=inherited["mode"], base_sha="0" * 40 if head_state == "stale" else "",
        requested_constraint={"mode": "acting_subagent", "surface": "external_workspace"},
    )
    assert root == str(folder)
    if head_state in {"stale", "unreadable", "unsettled"}:
        assert result["mode"] == "local_readonly_subagent" and mode == "external"
        expected_refusal = {"stale": "base_sha is stale", "unreadable": "HEAD is unavailable",
                            "unsettled": "external_workspace HEAD: WorkDomainUnsettled"}
        assert expected_refusal[head_state] in refusal
        if head_state == "unsettled":
            assert "exit of its container process group is unconfirmed; custody stays open" in refusal
    else:
        assert refusal == "" and result["mode"] == "acting_subagent" and mode == "external_workspace"
        assert result["write_root"] == str(folder)
        assert result["base_sha"] == {"plain": "", "unborn": "(unborn)", "known": expected_head}[head_state]
    assert calls == [geometry] if head_state == "plain" else calls[:2] == [geometry, head]
    if head_state in {"known", "stale", "unsettled"}:
        assert calls == [geometry, head]


@pytest.mark.parametrize("mapped", ["overlap"], indirect=True)
@pytest.mark.parametrize("reflog", ["empty", "missing", "nonempty", "unmapped", "malformed", "launch-error",
                                    "launch-refused", "other-missing", "unsettled"])
def test_mapped_child_observes_reflog_at_the_address_git_named(mapped, monkeypatch, reflog):
    from ouroboros import work_domain
    from supervisor.events_subagent_admission import _resolve_subagent_constraint

    folder = mapped.folder
    folder.mkdir()
    marker = folder.parent / ".git"
    marker.mkdir()
    (marker / "objects").mkdir()
    (marker / "refs").mkdir()
    (marker / "HEAD").write_bytes(b"ref: refs/heads/new\n")
    (marker / "config").write_bytes(b"[core]\n\tworktree = ../app\n")
    host_log = marker / "logs/HEAD"
    history = "/src/sub/.git/logs/HEAD"
    assert work_domain.exact_mapped_address(folder) == "/src/sub/app"
    assert work_domain.container_path(host_log) == "/workspace/sub/.git/logs/HEAD"
    with pytest.raises(work_domain.WorkDomainRefused, match="does not round-trip"):
        work_domain.mapped_host_path(history)

    reported = {"unmapped": history.replace("/src/", "/src-other/"),
                "malformed": history.replace("/sub/", "/sub/../sub/")}.get(reflog, history)
    commands = {
        ("env", "LC_ALL=C", "git", "rev-parse", "--is-bare-repository", "--show-toplevel"):
            (0, b"false\n/src/sub/app\n", b""),
        ("git", "rev-parse", "--verify", "HEAD^{commit}"): (128, b"", b"fatal: Needed a single revision\n"),
        ("git", "symbolic-ref", "--quiet", "HEAD"): (0, b"refs/heads/new\n", b""),
        ("git", "show-ref", "--verify", "--quiet", "refs/heads/new"): (1, b"", b""),
        ("git", "rev-parse", "--path-format=absolute", "--git-path", "logs/HEAD"):
            (0, os.fsencode(reported) + b"\n", b""),
    }
    read = ("head", "-c", "1", "--", history)
    calls = []

    def executor(argv, *, cwd=None, **options):
        command = tuple(argv)
        calls.append(command)
        if command in commands:
            assert cwd == str(folder)
            return subprocess.CompletedProcess(argv, *commands[command])
        assert command == read and cwd is None
        assert options == {"env": {"LC_ALL": "C", "QUOTING_STYLE": "literal"}, "timeout_sec": 5}
        if reflog == "launch-refused":
            refused = RuntimeError("the executor could not confirm its network policy")
            refused.process_not_started = True
            raise refused
        operand = history if reflog != "other-missing" else history + ".other"
        enoent = f"head: cannot open '{operand}' for reading: No such file or directory\n".encode()
        answers = {"empty": (0, b"", b""), "nonempty": (0, b"x", b""),
                   "launch-error": (127, b"", b"env: 'head': No such file or directory\n")}
        result = subprocess.CompletedProcess(argv, *answers.get(reflog, (1, b"", enoent)))
        result.backend_settled, result.cli_settled = True, reflog != "unsettled"
        return result

    def no_local_command(argv, **_options):
        pytest.fail(f"Service command was called for a mapped admission: {argv}")

    host_stat = pathlib.Path.stat

    def guarded_stat(path, **kwargs):
        assert path not in {host_log, pathlib.Path(history)}, "The service must not inspect the reflog"
        return host_stat(path, **kwargs)

    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    monkeypatch.setattr(subprocess, "run", no_local_command)
    monkeypatch.setattr(pathlib.Path, "stat", guarded_stat)
    monkeypatch.setattr(work_domain, "run_in_work", executor)
    result, root, mode, refusal = _resolve_subagent_constraint(
        mapped, tid="child", parent_task_id="parent", workspace_root=str(folder),
        workspace_mode="external", base_sha="",
        requested_constraint={"mode": "acting_subagent", "surface": "external_workspace"},
    )
    assert root == str(folder)
    assert calls == [*commands, *([read] if reported == history else [])]
    if reflog in {"empty", "missing"}:
        assert refusal == "" and result["mode"] == "acting_subagent" and mode == "external_workspace"
        assert result["write_root"] == str(folder) and result["base_sha"] == "(unborn)"
    else:
        assert result["mode"] == "local_readonly_subagent" and mode == "external"
        if reflog == "unsettled":
            assert f"WorkDomainUnsettled: the work domain's read of {history}:" in refusal
            assert "local CLI tree is unconfirmed; custody stays open" in refusal
        else:
            assert "HEAD is unavailable in the work domain" in refusal


@pytest.mark.parametrize("state", ["present", "missing", "replaced"])
def test_queued_workspace_and_its_child_capture_keep_the_admitted_address(mapped, monkeypatch, state):
    from ouroboros.agent import Env, OuroborosAgent
    from ouroboros.tools.control_scheduling import _child_workspace

    folder = mapped.folder
    if state == "present":
        folder.mkdir()
    elif state == "replaced":
        other = mapped.REPO_DIR.parent / "other"
        other.mkdir()
        folder.symlink_to(other, target_is_directory=True)
    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr(OuroborosAgent, "_capture_mutation_baseline", lambda *_args: None)
    monkeypatch.setattr("ouroboros.agent.build_llm_messages", lambda **_kwargs: ([], {}))
    agent = OuroborosAgent(Env(repo_dir=mapped.REPO_DIR, drive_root=mapped.DRIVE_ROOT))
    task = {"id": "mapped-task", "type": "task", "text": "Work in the selected folder.",
            "workspace_root": str(folder), "workspace_mode": "external"}
    if state == "missing":
        task["metadata"] = {"workspace_availability": {"state": "missing"}}
    ctx, _messages, _caps = agent._prepare_task_context(task, authority_refusal={})
    assert ctx.workspace_root == folder and ctx.active_repo_dir() == folder
    assert ctx.task_metadata["workspace_root"] == str(folder)
    root, mode, parent, refusal = _child_workspace(ctx, ctx.task_metadata, {"write_surface": "external_workspace"})
    assert (root, mode, refusal) == (str(folder), "external", "")
    assert parent == {"root": str(folder), "mode": "external", "source": "active_workspace"}


@pytest.mark.parametrize(("mapped", "state"), [(None, "intact"), ("overlap", "intact"), (None, "replaced"),
                                               (None, "missing")], indirect=["mapped"])
def test_a_bound_cwd_starts_in_the_admitted_folder_or_not_at_all(mapped, monkeypatch, state):
    """A queued task's command takes run_command's own binding and the executor to ``docker exec --workdir``. The
    Project folder keeps its admitted mapping there (the most specific one when mounts overlap), and so does its
    container address given as cwd. A folder a link replaced (its destination inside the same mapping) or removed
    after its cwd was bound starts neither a command nor a service, before any backend call; a new binding refuses
    the link at once and keeps an absent folder's address (#1799). A work folder outside the Project still starts."""
    from ouroboros import work_domain, workspace_executor
    from ouroboros.agent import Env, OuroborosAgent
    from ouroboros.tool_access import build_resolved_resource_binding
    from tests._workspace_executor_shared import fake_docker_cli

    folder = mapped.folder
    address = work_domain.exact_mapped_address(folder)
    assert address == ("/src/sub/app" if folder.parent.name == "sub" else "/work/app")
    folder.mkdir()
    calls = []

    def docker(cmd, *_args, **_kwargs):
        calls.append([str(part) for part in cmd])
        if cmd[:3] == ["docker", "exec", "--workdir"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")
        if cmd[:3] == ["docker", "exec", "work"] and cmd[-1].startswith("case "):
            return subprocess.CompletedProcess(cmd, 0, stdout="completed", stderr="")
        if cmd[:3] == ["docker", "exec", "work"] and cmd[-1].startswith("rm -f -- "):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(cmd)

    def launches():
        return [call[3:5] for call in calls if call[:3] == ["docker", "exec", "--workdir"]]

    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr(OuroborosAgent, "_capture_mutation_baseline", lambda *_args: None)
    monkeypatch.setattr("ouroboros.agent.build_llm_messages", lambda **_kwargs: ([], {}))
    agent = OuroborosAgent(Env(repo_dir=mapped.REPO_DIR, drive_root=mapped.DRIVE_ROOT))
    task = {"id": "mapped-command", "type": "task", "text": "Run a command in the selected folder.",
            "workspace_root": str(folder), "workspace_mode": "external"}
    ctx, _messages, _caps = agent._prepare_task_context(task, authority_refusal={})
    assert ctx.workspace_root == folder
    fake_docker_cli(monkeypatch, docker)
    binding = build_resolved_resource_binding(ctx, operation="shell", process_cwd="")
    assert (binding.root, binding.base_path, binding.target_path) == ("active_workspace", folder, folder)
    if state == "intact":
        alias = build_resolved_resource_binding(ctx, operation="shell", process_cwd=address)
        assert (alias.root, alias.target_path) == ("active_workspace", folder)
        for bound in (binding, alias):
            result = workspace_executor.execute(ctx, ["pwd"], bound.target_path, 30)
            assert result.returncode == 0 and result.stdout == "ok\n"
        assert launches() == [[address, "work"]] * 2
        return
    folder.rmdir()
    if state == "replaced":
        other = folder.parent / "other"  # the container would follow the link into /work/other
        other.mkdir()
        folder.symlink_to(other, target_is_directory=True)
        for cwd in ("", str(folder)):  # an explicit cwd inside it takes no other root either
            with pytest.raises(work_domain.WorkDomainRefused, match=r"is unusable \(not a directory\)"):
                build_resolved_resource_binding(ctx, operation="shell", process_cwd=cwd)
    else:
        assert build_resolved_resource_binding(ctx, operation="shell", process_cwd="").target_path == folder
    gap = "not a directory" if state == "replaced" else "missing"
    for start in (lambda: workspace_executor.execute(ctx, ["pwd"], binding.target_path, 30),
                  lambda: workspace_executor.start_service(
                      ctx, name="web", cmd=["true"], host_cwd=binding.target_path, cwd_root=binding.root,
                      readiness={}, outputs=[], before_outputs={})):
        with pytest.raises(work_domain.WorkDomainRefused, match=rf"is unusable \({gap}\)") as refused:
            start()
        assert refused.value.process_not_started and "nothing was started" in str(refused.value)
    assert calls == []
    assert build_resolved_resource_binding(ctx, operation="shell", process_cwd="task_drive").root == "task_drive"
    shared = folder.parent / "shared"
    shared.mkdir()
    result = workspace_executor.execute(ctx, ["pwd"], shared, 30)
    assert result.returncode == 0 and launches() == [["/work/shared", "work"]]


@pytest.mark.parametrize("consumer", ["shell", "service"])
def test_stale_bound_folder_is_refused_before_process_preflight(mapped, monkeypatch, consumer):
    from ouroboros.tool_access import build_resolved_resource_binding
    from ouroboros.tools import services, shell, shell_outputs
    from ouroboros.tools.tool_context import ToolContext

    folder = mapped.folder
    folder.mkdir()
    ctx = ToolContext(repo_dir=mapped.REPO_DIR, drive_root=mapped.DRIVE_ROOT,
                      workspace_root=folder, workspace_mode="external")
    binding = build_resolved_resource_binding(ctx, operation=consumer, process_cwd="")
    assert binding.target_path == folder
    other = folder.parent / "other"
    other.mkdir()
    folder.rmdir()
    folder.symlink_to(other, target_is_directory=True)

    def unexpected(*_args, **_kwargs):
        pytest.fail("Process preflight used the stale folder binding")

    if consumer == "shell":
        monkeypatch.setattr(shell, "_resolve_git_root", unexpected)
        text = shell._run_shell(ctx, ["pwd"], _resolved_binding=binding)
    else:
        monkeypatch.setattr(shell_outputs, "_prepare_declared_output_context", unexpected)
        text = services._start_service(ctx, ["true"], outputs=["report.txt"], _resolved_binding=binding)
    assert "SHELL_CWD_BLOCKED" in text
    assert f"the selected folder {folder} is unusable (not a directory)" in text


@pytest.mark.parametrize("mapped", ["network-none"], indirect=True)
@pytest.mark.parametrize("consumer", ["command", "service"])
@pytest.mark.parametrize("state", ["intact", "missing", "replaced", "other-cwd"])
def test_managed_launch_rechecks_selected_cwd_after_network_inspect(mapped, monkeypatch, consumer, state):
    from ouroboros import tool_custody, work_domain, workspace_executor
    from ouroboros.tools.tool_context import ToolContext
    from tests._workspace_executor_shared import fake_docker_cli

    folder, other = mapped.folder, mapped.folder.parent / "other"
    folder.mkdir()
    other.mkdir()
    cwd = other if state == "other-cwd" else folder
    address = work_domain.exact_mapped_address(cwd)
    ctx = ToolContext(repo_dir=mapped.REPO_DIR, drive_root=mapped.DRIVE_ROOT, task_id="network-check",
                      workspace_root=folder, workspace_mode="external")
    calls, confirmed = [], []
    inspect = ["docker", "inspect", "-f", "{{.HostConfig.NetworkMode}}", "work"]

    def docker(cmd, *_args, **_kwargs):
        calls.append(cmd)
        if cmd == inspect:
            assert folder.is_dir() and not folder.is_symlink()
            if state != "intact":
                folder.rmdir()
            if state == "replaced":
                folder.symlink_to(other, target_is_directory=True)
            return subprocess.CompletedProcess(cmd, 0, stdout="none\n", stderr="")
        if cmd[:5] == ["docker", "exec", "--workdir", address, "work"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")
        assert cmd[:3] == ["docker", "exec", "work"]
        if cmd[-1].startswith("case "):
            return subprocess.CompletedProcess(cmd, 0, stdout="completed", stderr="")
        if cmd[-1].startswith("rm -f -- "):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        assert f"cd {address} || exit $?; " in cmd[-1]
        return subprocess.CompletedProcess(cmd, 0, stdout="4321\n", stderr="")

    fake_docker_cli(monkeypatch, docker)
    monkeypatch.setattr(tool_custody, "external_handoff", lambda kind: lambda: confirmed.append(kind))
    monkeypatch.setattr(workspace_executor, "_SERVICES", {})
    monkeypatch.setattr(workspace_executor, "_service_state", lambda _record: "exited")

    def launch():
        if consumer == "command":
            return workspace_executor.execute(ctx, ["pwd"], cwd, 30)
        return workspace_executor.start_service(
            ctx, name="web", cmd=["true"], host_cwd=cwd, cwd_root="active_workspace",
            readiness={}, outputs=[], before_outputs={},
        )

    if state in {"missing", "replaced"}:
        gap = "missing" if state == "missing" else "not a directory"
        with pytest.raises(work_domain.WorkDomainRefused, match=rf"is unusable \({gap}\)") as refused:
            launch()
        assert refused.value.process_not_started
        assert calls == [inspect]
        assert confirmed == ["workspace_process" if consumer == "command" else "backend_service"]
        assert not workspace_executor._SERVICES
    else:
        result = launch()
        assert calls[0] == inspect and calls.count(inspect) == 1
        if consumer == "command":
            assert result.stdout == "ok\n" and result.backend_trace["cwd"] == address
            assert calls[1][:5] == ["docker", "exec", "--workdir", address, "work"]
        else:
            assert len(calls) == 2 and result["backend_cwd"] == address and result["backend_pid"] == "4321"


@pytest.mark.parametrize("mapped", [None, "network-none"], ids=["network-host", "network-none"], indirect=True)
@pytest.mark.parametrize("consumer", ["command", "service"])
@pytest.mark.parametrize("state", ["intact", "missing", "publication-fails"])
def test_managed_launch_rechecks_selected_cwd_on_presend_retry(mapped, monkeypatch, consumer, state):
    from ouroboros import _usage_wait, loop_messages, owner_pause, queue_observation, tool_custody, work_domain, workspace_executor
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.tools.tool_context import ToolContext
    from tests._workspace_executor_shared import fake_docker_cli

    folder = mapped.folder
    folder.mkdir()
    ctx = ToolContext(repo_dir=mapped.REPO_DIR, drive_root=mapped.DRIVE_ROOT, task_id="retry-cwd",
                      workspace_root=folder, workspace_mode="external")
    network = workspace_executor.executor_ref_from_ctx(ctx).network
    events, checkpoints = [], []
    clock = 100.0
    check = workspace_executor.refuse_unusable_launch_folder

    def observe_check(source, cwd):
        assert source is ctx and cwd == folder
        events.append("check")
        check(source, cwd)

    def handoff(kind):
        assert kind == ("workspace_process" if consumer == "command" else "backend_service")
        events.append("handoff")
        return lambda: events.append("confirmed")

    @contextmanager
    def launch_lock(_drive, _root, *, wait):
        assert not wait
        events.append("lock")
        if events.count("lock") == 1:
            raise owner_pause.LaunchBusy("contention")
        try:
            yield
        finally:
            events.append("released")

    def wait_for_lock(delay):
        nonlocal clock
        assert delay == _usage_wait.ACQUISITION_SLICE_SEC and "wait" not in events
        events.append("wait")
        clock = 101.0
        if state == "missing":
            folder.rmdir()

    def publish(event_queue, task_id, logs, data):
        checkpoints.append((event_queue, task_id, logs, data))
        events.append(data["phase"])
        if state == "publication-fails" and data["phase"] == "ended":
            raise OSError("checkpoint sink unavailable")

    def docker(cmd, *_args, **_kwargs):
        nonlocal clock
        if cmd[:3] == ["docker", "inspect", "-f"]:
            events.append("inspect")
            return subprocess.CompletedProcess(cmd, 0, "none\n", "")
        if cmd[:3] == ["docker", "exec", "work"] and cmd[-1].startswith(("case ", "rm -f -- ")):
            return subprocess.CompletedProcess(cmd, 0, "completed", "")
        if consumer == "command":
            assert cmd[:5] == ["docker", "exec", "--workdir", "/work/app", "work"]
        else:
            assert cmd[:3] == ["docker", "exec", "work"] and "cd /work/app || exit $?; " in cmd[-1]
        events.append("spawn")
        clock = 110.0
        return subprocess.CompletedProcess(cmd, 0, "4321\n", "")

    fake_docker_cli(monkeypatch, docker)
    monkeypatch.setattr(workspace_executor, "refuse_unusable_launch_folder", observe_check)
    monkeypatch.setattr(workspace_executor, "_SERVICES", {})
    monkeypatch.setattr(workspace_executor, "_service_state", lambda _record: "exited")
    monkeypatch.setattr(tool_custody, "external_handoff", handoff)
    monkeypatch.setattr(owner_pause, "launch_lock", launch_lock)
    monkeypatch.setattr(queue_observation, "_sleep", wait_for_lock)
    monkeypatch.setattr(_usage_wait, "time", SimpleNamespace(monotonic=lambda: clock))
    monkeypatch.setattr(loop_messages, "_emit_checkpoint_event", publish)

    def launch():
        if consumer == "command":
            return workspace_executor.execute(ctx, ["pwd"], folder, 30)
        return workspace_executor.start_service(ctx, name="web", cmd=["true"], host_cwd=folder,
                                                cwd_root="active_workspace", readiness={}, outputs=[], before_outputs={})

    expected = ["check", *(["inspect"] if network == "none" else []), "handoff", "check", "lock", "entered", "wait", "check"]
    with task_model_wait_scope(task={"id": ctx.task_id, "chat_id": 7}, drive_root=mapped.DRIVE_ROOT,
                               event_queue=None, worker_slot_held=False, owner_control=lambda: None):
        if state == "missing":
            with pytest.raises(work_domain.WorkDomainRefused, match=r"is unusable \(missing\)") as refused:
                launch()
            assert refused.value.process_not_started and not workspace_executor._SERVICES
            assert events == [*expected, "ended", "confirmed"]
        else:
            result = launch()
            assert (result.returncode if consumer == "command" else result["backend_pid"]) == (0 if consumer == "command" else "4321")
            assert events == [*expected, "lock", "spawn", "released", "ended", "confirmed"]

    entered, ended = (data for _, _, _, data in checkpoints)
    assert entered["episode_id"] == ended["episode_id"] and ended["elapsed_sec"] == 1.0
    for event_queue, task_id, logs, data in checkpoints:
        assert (event_queue, task_id, logs) == (None, ctx.task_id, mapped.DRIVE_ROOT / "logs")
        assert data["checkpoint_kind"] == "launch_lock_wait" and data["chat_id"] == 7
        assert data["owner_visible"] is True and data["system_type"] == "task_checkpoint"


def test_child_inherits_the_direct_chats_address_even_if_the_folder_changes(mapped):
    """A direct turn has a room address but no explicit task workspace. The child must receive that same address
    for its own admission, never the service-side destination of a link installed since the turn started."""
    from ouroboros.tools.control_scheduling import _child_workspace
    from ouroboros.tools.tool_context import ToolContext

    folder = mapped.folder
    folder.mkdir()
    meta = {"_project_room_dir": str(folder)}
    parent = ToolContext(repo_dir=mapped.REPO_DIR, system_repo_dir=mapped.REPO_DIR,
                         drive_root=mapped.DRIVE_ROOT, is_direct_chat=True, task_metadata=meta)
    assert parent.active_repo_dir() == folder
    folder.rmdir()
    folder.symlink_to(mapped.REPO_DIR, target_is_directory=True)
    root, mode, focus, refusal = _child_workspace(parent, meta, {})
    assert (root, mode, refusal) == (str(folder), "external", "")
    assert focus["source"] == "project_room" and focus["root"] == str(folder)


@pytest.mark.parametrize("state", ["present", "missing", "replaced"])
def test_project_room_fact_only_promises_availability_without_a_warning(mapped, state):
    from ouroboros.context_runtime_facts import _project_room_fact
    from ouroboros.projects_registry import create_project

    folder = mapped.folder
    folder.mkdir()
    assert create_project(mapped.DRIVE_ROOT, "room", name="Room", working_dir=str(folder))
    if state != "present":
        folder.rmdir()
    if state == "replaced":
        other = mapped.REPO_DIR.parent / "other"
        other.mkdir()
        folder.symlink_to(other, target_is_directory=True)
    fact = _project_room_fact(mapped.DRIVE_ROOT, mapped.REPO_DIR, {"project_id": "room", "_is_direct_chat": True}, None)
    assert fact["working_dir"] == str(folder)
    if state == "present":
        assert "Direct work and promotion are both available" in fact["rule"]
        assert "working_dir_warning" not in fact
    else:
        assert ("missing" if state == "missing" else "not a directory") in fact["working_dir_warning"]
        assert "Restore the configured folder" in fact["rule"]
        assert "both available" not in fact["rule"]
