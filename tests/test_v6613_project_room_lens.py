"""Project-room conversation tools share one selected physical target.

Native edits need no Git repository or promotion. Workspace tasks and children
keep their own bindings; missing room folders never select the system repo.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from ouroboros.tools.registry import ToolContext



def _room_ctx(tmp_path, *, direct=True, with_room=True, workspace=False):
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    (repo / "BIBLE.md").write_text("repo marker\n", encoding="utf-8")
    drive = tmp_path / "drive"
    drive.mkdir(exist_ok=True)
    room = tmp_path / "robot"
    room.mkdir(exist_ok=True)
    (room / "game.js").write_text("// game\n", encoding="utf-8")
    (room / "index.html").write_text("<html>robot</html>\n", encoding="utf-8")
    meta = {"_project_room_dir": str(room)} if with_room else {}
    ctx = ToolContext(
        repo_dir=repo,
        drive_root=drive,
        system_repo_dir=repo,
        workspace_root=(tmp_path / "ws") if workspace else None,
        workspace_mode="external" if workspace else "",
        task_metadata=meta,
        task_id="t-room",
        is_direct_chat=direct,
    )
    return ctx, room, repo


# --- writes: all ordinary tools share the room target ------------------------------


def test_unresolved_room_binding_is_a_tool_error_with_explicit_system_reads_available(tmp_path):
    from ouroboros.tools.registry import ToolRegistry

    ctx, _room, repo = _room_ctx(tmp_path, with_room=False)
    ctx.task_metadata["_project_room_note"] = "project registry cannot be read"
    registry = ToolRegistry(repo, ctx.drive_root)
    registry.set_context(ctx)
    for name, args in [
        ("read_file", {"path": "BIBLE.md"}),
        ("write_file", {"path": "notes.txt", "content": "should not land"}),
        ("run_command", {"cmd": ["pwd"]}),
    ]:
        result = registry.execute_result(name, args)
        assert result.status != "ok" and "project registry cannot be read" in result.text
    assert not (repo / "notes.txt").exists()
    assert "repo marker" in registry.execute("read_file", {"path": "BIBLE.md", "root": "system_repo"})


# --- affordance map + context fact: stated rule == actual surface ------------------


def test_room_chat_lens_dir_resolver(tmp_path):
    from ouroboros.projects_registry import create_project, update_project
    from ouroboros.workspace_admission import room_chat_lens_dir

    data = tmp_path / "data"
    data.mkdir()
    folder = tmp_path / "proj"
    folder.mkdir()
    create_project(data, "p1", name="P1", origin="owner_ui")

    assert room_chat_lens_dir(data, "p1") == ("", "")  # file-less: no lens, no note
    assert room_chat_lens_dir(data, "") == ("", "")
    assert room_chat_lens_dir(data, "ghost") == ("", "")

    update_project(data, "p1", working_dir=str(folder))
    resolved, note = room_chat_lens_dir(data, "p1")
    assert resolved == str(folder.resolve()) and note == ""

    update_project(data, "p1", working_dir=str(tmp_path / "vanished"))
    resolved2, note2 = room_chat_lens_dir(data, "p1")
    assert resolved2 == str(tmp_path / "vanished") and "unusable" in note2


def test_context_fact_matches_lens_state(tmp_path, monkeypatch):
    """The coherence invariant: the room fact's stated rule must match the actual
    tool surface — lens active ⇒ the rule says reads/shell resolve to the folder;
    lens unavailable (broken dir) ⇒ a loud warning rides the fact."""
    import ouroboros.config as config
    from ouroboros.context import build_runtime_section
    from ouroboros.projects_registry import create_project, update_project

    def project_room(rendered):
        payload = rendered.split("## Runtime context\n\n", 1)[1]
        runtime, _ = json.JSONDecoder().raw_decode(payload)
        return runtime["project_room"]

    tmp_path = tmp_path / "каталог"
    data = tmp_path / "data"
    (data / "state").mkdir(parents=True)
    monkeypatch.setattr(config, "DATA_DIR", data)
    folder = tmp_path / "proj"
    folder.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    create_project(data, "p1", name="P1", origin="owner_ui")
    update_project(data, "p1", working_dir=str(folder))

    env = SimpleNamespace(
        repo_dir=repo,
        drive_root=data,
        drive_path=lambda rel: data / rel,
    )
    task = {"id": "t1", "project_id": "p1", "_is_direct_chat": True}
    room = project_room(build_runtime_section(env, task))
    assert room["working_dir"] == str(folder.resolve())
    assert "active_workspace is working_dir" in room["rule"]

    # A task with its own execution drive reads the canonical registry for future promotions.
    fork = tmp_path / "fork"
    fork.mkdir()
    worker = SimpleNamespace(repo_dir=repo, drive_root=fork, drive_path=lambda rel: fork / rel)
    forked_task = {"id": "t2", "project_id": "p1", "budget_drive_root": str(data)}
    from_fork = project_room(build_runtime_section(worker, forked_task))
    assert "Tasks promoted from this room" in from_fork["rule"]
    assert "active_workspace is working_dir" not in from_fork["rule"]
    assert from_fork["working_dir"] == str(folder.resolve())

    vanished = tmp_path / "vanished"
    update_project(data, "p1", working_dir=str(vanished))
    for section in (build_runtime_section(env, task), build_runtime_section(worker, forked_task)):
        room = project_room(section)
        assert room["working_dir"] == str(vanished.resolve())
        assert "unusable" in room["working_dir_warning"]
        rule = room["rule"]
        assert "Restore the configured folder" in rule and "explicit root or cwd" in rule
        assert "Direct work and promotion" not in rule and "Tasks promoted from this room" not in rule


@pytest.mark.parametrize("which,side", [("drive", "inside"), ("drive", "around"),
                                        ("repo", "inside"), ("repo", "around")])
def test_carried_project_folder_is_checked_in_both_directions(tmp_path, monkeypatch, which, side):
    from ouroboros.workspace_admission import room_chat_lens_dir

    drive, repo = tmp_path / "state-host/drive", tmp_path / "body-host/repo"
    own = drive if which == "drive" else repo
    folder = own / "old-project" if side == "inside" else own.parent
    own.mkdir(parents=True)
    monkeypatch.setattr("ouroboros.config.REPO_DIR", repo)
    basis = {"project_id": "p1", "project": {"working_dir": str(folder)}}
    lens, note = room_chat_lens_dir(drive, "p1", basis=basis)
    assert lens == ""
    assert f"overlaps the Ouroboros {'data drive' if which == 'drive' else 'system repo'}" in note
    assert "Working folder…" in note


def test_legacy_protected_room_refuses_defaults_but_the_turn_and_explicit_roots_work(tmp_path, monkeypatch):
    from ouroboros import agent, context
    from ouroboros.projects_registry import create_project, get_reserved_project, update_project
    from tests._doc_context import _make_env_and_memory

    env, _memory = _make_env_and_memory(tmp_path.resolve())
    legacy = env.drive_root / "legacy-clone"
    legacy.mkdir()
    (legacy / "BIBLE.md").write_text("legacy marker", encoding="utf-8")
    create_project(env.drive_root, "p1", name="Project", origin="owner_ui")
    update_project(env.drive_root, "p1", working_dir=str(legacy))
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_kw: (True, ""))
    monkeypatch.setattr(agent.OuroborosAgent, "_log_worker_boot_once", lambda _self: None)

    captured = {}

    def capture(**kw):
        # Keep the real first-input builder (including the Health read before Runtime),
        # without needing model routing, fitting or a model call.
        core = context._capture_context_core(kw["env"], kw["memory"], kw["task"], None, kw["ctx"], connections=("", ""))
        part = next(section for section in core.dynamic_sections if section.section_id == "runtime")
        captured.update(json.JSONDecoder().raw_decode(part.full_text.split("\n\n", 1)[1])[0])
        return [], {}

    monkeypatch.setattr(agent, "build_llm_messages", capture)
    worker = agent.OuroborosAgent(env)
    task = {"id": "room-turn", "type": "task", "text": "Inspect the project", "project_id": "p1", "_is_direct_chat": True}
    worker._prepare_task_context(task)

    room = captured["project_room"]
    warning = room["working_dir_warning"]
    assert "Ouroboros data drive" in warning and "Working folder…" in warning
    assert "working_dir" not in room and "active_workspace" not in captured
    fs = captured["capabilities"]["filesystem"]
    assert fs["project_room_warning"] == warning
    assert "project_room_dir" not in fs and "default_root" not in fs and not fs["default_shell_cwd"]
    assert not fs["default_service_cwd"] and "active_workspace" not in fs["root_paths"]
    assert "system_repo" in fs["allowed_shell_cwd_roots"]

    read = worker.tools.execute_result("read_file", {"path": "BIBLE.md"})
    assert read.status != "ok" and warning in read.text
    command = [sys.executable, "-c", "import os; print(os.getcwd())"]
    for args in ({}, {"cwd": "."}, {"cwd": "nested"}):
        result = worker.tools.execute_result("run_command", {"cmd": command, **args})
        assert result.status != "ok" and warning in result.text
    read = worker.tools.execute_result("read_file", {"path": "BIBLE.md", "root": "system_repo"})
    assert read.status == "ok" and "# Principle 0: Agency" in read.text
    # A post-write check for workspace outputs must not turn a completed edit
    # into a failure or interrupt the second write to an independent resource.
    write = worker.tools.execute_result("write_file", {"root": "task_drive", "files": [
        {"path": name, "content": "first"} for name in ("one.txt", "two.txt")]})
    assert write.status == "ok", write.text
    edit = worker.tools.execute_result("edit_text", {"root": "task_drive", "path": "two.txt",
                                                       "old_str": "first", "new_str": "last"})
    assert edit.status == "ok", edit.text
    for path, expected in (("one.txt", "first"), ("two.txt", "last")):
        result = worker.tools.execute_result("read_file", {"path": path, "root": "task_drive"})
        assert result.status == "ok" and expected in result.text and not (legacy / path).exists()
    for cwd in ("system_repo", str(env.repo_dir)):
        result = worker.tools.execute_result("run_command", {"cmd": command, "cwd": cwd})
        assert result.status == "ok" and str(env.repo_dir) in result.text.splitlines()
    assert get_reserved_project(env.drive_root, "p1")["working_dir"] == str(legacy)
