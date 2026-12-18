"""Managed Projects keep the selected service address while Git speaks from the executor."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
from types import SimpleNamespace

import pytest


@pytest.fixture
def mapped(tmp_path, monkeypatch):
    from ouroboros import deployment_policy

    if os.name == "nt":
        pytest.skip("managed execution requires a POSIX host")
    repo, drive, host = (tmp_path.resolve() / name for name in ("repo", "data", "work"))
    for folder in (repo, drive, host):
        folder.mkdir()
    (drive / "state").mkdir()
    (drive / "state/state.json").write_text("{}", encoding="utf-8")
    policy = tmp_path / "policy.json"
    executor = {"type": "docker_exec", "container_name": "work", "path_mappings": [
        {"host_path": str(host), "backend_path": "/work"},
    ]}
    policy.write_text(json.dumps({"version": 1, "execution": {"executor": executor}}), encoding="utf-8")
    monkeypatch.delenv(deployment_policy.GENERATION_ENV, raising=False)
    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)
    monkeypatch.setenv(deployment_policy.POLICY_ENV, str(policy))
    monkeypatch.setattr("ouroboros.config.DATA_DIR", drive)
    deployment_policy.reset_for_tests()
    yield SimpleNamespace(REPO_DIR=repo, DRIVE_ROOT=drive, folder=host / "app")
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
    fact = _project_room_fact({"project_id": "room", "_is_direct_chat": True})
    assert fact["working_dir"] == str(folder)
    if state == "present":
        assert "Direct work and promotion are both available" in fact["rule"]
        assert "working_dir_warning" not in fact
    else:
        assert ("missing" if state == "missing" else "not a directory") in fact["working_dir_warning"]
        assert "Restore the configured folder" in fact["rule"]
        assert "both available" not in fact["rule"]
