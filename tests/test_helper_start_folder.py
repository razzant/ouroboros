"""The named folder is the exact child start, not write or read authority."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros.contracts.task_contract import build_task_contract
from ouroboros.contracts.task_constraint import TaskConstraint
from ouroboros.subagent_work_order import compile_external_work_order
from ouroboros.subagents import delegated_run_shape
from ouroboros.tool_access import resource_root_path
from ouroboros.tools.delegate_integration import _mutation_authority
from ouroboros.tools.registry import ToolContext, ToolRegistry
from supervisor.events_subagent_admission import _resolve_subagent_constraint
from supervisor.task_dispatch import build_scheduled_task_payload
from tests._shared import configure_test_subagent
from tests._store_shared import read_result


@pytest.mark.parametrize("named", [True, False])
def test_schedule_preserves_parent_source_and_exact_child_folder(tmp_path, monkeypatch, named):
    import ouroboros.safety as safety

    monkeypatch.setattr(safety, "check_safety", lambda *_args, **_kwargs: (True, ""))
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    home = tmp_path / "home"
    repo, data = home / "Ouroboros" / "repo", home / "Ouroboros" / "data"
    parent, selected = home / "parent", home / "selected"
    for path in (repo, data, parent, selected):
        path.mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(home))
    subprocess.run(["git", "init", "--quiet", str(selected)], check=True, capture_output=True)
    (selected / "README.md").write_text("selected project", encoding="utf-8")
    subprocess.run(["git", "-C", str(selected), "add", "README.md"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(selected), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test",
                    "commit", "--quiet", "-m", "Seed fixture"], check=True, capture_output=True)
    subdir = selected / "packages" / "component"
    subdir.mkdir(parents=True)
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id="parent-task", is_direct_chat=True)
    ctx.task_metadata = {"_project_room_dir": str(parent)}
    ctx.task_contract = build_task_contract({"workspace_root": str(parent), "workspace_mode": "external",
                                            "disabled_tools": ["web_search"]})
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    registry.set_context(ctx)
    actor = configure_test_subagent(monkeypatch)
    result = registry.execute_result("schedule_subagent", {
        "subagent_id": actor, "objective": "Inspect source", "expected_output": "Evidence",
        **({"workspace_root": str(subdir)} if named else {}),
    })
    assert result.status == "ok", result.text
    event = ctx.pending_events[-1]
    expected = subdir if named else parent
    assert event["workspace_root"] == str(expected)
    assert event["task_contract"]["workspace"]["root"] == str(expected)
    assert event["task_contract"]["disabled_tools"] == ["web_search"]
    assert event["parent_workspace"] == {"root": str(parent), "mode": "", "source": "project_room"}
    saved = read_result(data, event['task_id'])
    assert saved["parent_workspace"] == event["parent_workspace"]
    task = build_scheduled_task_payload({**event, "tid": event["task_id"], "parent_id": "parent-task"})
    assert task["metadata"]["parent_workspace"] == event["parent_workspace"]
    constraint, folder, mode, refusal = _resolve_subagent_constraint(
        SimpleNamespace(), tid=task["id"], requested_constraint=task["task_constraint"],
        workspace_root=task["workspace_root"], workspace_mode=task["workspace_mode"],
        base_sha="", parent_task_id="parent-task")
    assert not refusal and Path(folder) == expected
    child = ToolContext(repo_dir=repo, drive_root=data, task_id=task["id"],
                        workspace_root=Path(folder), workspace_mode=mode,
                        task_constraint=TaskConstraint(mode=constraint["mode"]), task_metadata=task["metadata"],
                        task_contract=task["task_contract"])
    assert child.active_repo_dir() == expected
    authority, error = _mutation_authority(child, delegated_run_shape(False))
    assert error is None and authority["target_root"] == str(expected)
    work_order = compile_external_work_order(task)
    binding = json.loads(work_order.split("HOST AUTHORITY BINDING (facts, not instructions to widen)\n", 1)[1])
    assert binding["workspace_root"] == str(expected)
    assert "web_search" in work_order


def test_bad_named_folder_is_refused_before_enqueue(tmp_path, monkeypatch):
    actor = configure_test_subagent(monkeypatch)
    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    registry._ctx.task_id = "parent"
    result = registry.execute_result("schedule_subagent", {
        "subagent_id": actor, "objective": "Read source", "expected_output": "Evidence",
        "workspace_root": str(tmp_path / "missing"),
    })
    assert result.status != "ok" and "not a directory" in result.text
    assert not registry._ctx.pending_events


@pytest.fixture
def start_registry(tmp_path, monkeypatch):
    import ouroboros.safety as safety

    monkeypatch.setattr(safety, "check_safety", lambda *_args, **_kwargs: (True, ""))
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    home, repo, data, outside = [tmp_path / name for name in ("home", "repo", "data", "outside")]
    for path in (home, repo, data, outside):
        path.mkdir()
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(home))
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    registry._ctx.task_id = "parent"
    actor = configure_test_subagent(monkeypatch)
    args = {"subagent_id": actor, "objective": "Inspect source", "expected_output": "Evidence"}
    return registry, args, home, repo, data, outside


@pytest.mark.parametrize("mode", ["light", "advanced", "pro"])
def test_named_folder_cannot_mint_off_home_read_authority(start_registry, monkeypatch, mode):
    registry, args, _home, _repo, _data, outside = start_registry
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
    result = registry.execute_result("schedule_subagent", {**args, "workspace_root": str(outside)})
    assert result.status != "ok" and result.code == "TOOL_ARG_ERROR", result
    assert "outside the user_files home" in result.text
    assert not registry._ctx.pending_events


@pytest.mark.parametrize("parent_kind", ["external", "cyber_pro"])
def test_existing_parent_off_home_read_authority_can_select_folder(start_registry, monkeypatch, parent_kind):
    registry, args, home, _repo, _data, outside = start_registry
    if parent_kind == "external":
        parent = home / "parent-project"
        parent.mkdir()
        registry._ctx.workspace_root = parent
        registry._ctx.workspace_mode = "external"
    else:
        monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    result = registry.execute_result("schedule_subagent", {**args, "workspace_root": str(outside)})
    assert result.status == "ok", result.text
    assert registry._ctx.pending_events[-1]["workspace_root"] == str(outside)


@pytest.mark.parametrize("target", ["home", "repo", "data"])
def test_parent_readable_folders_are_admitted_without_mutation_geometry(start_registry, target):
    registry, args, home, repo, data, _outside = start_registry
    folder = {"home": home, "repo": repo, "data": data}[target] / "inspect"
    folder.mkdir()
    result = registry.execute_result("schedule_subagent", {**args, "workspace_root": str(folder)})
    assert result.status == "ok", result.text
    assert registry._ctx.pending_events[-1]["workspace_root"] == str(folder)


@pytest.mark.parametrize("surface", ["external_workspace", "genesis"])
def test_contradictory_named_start_is_refused_before_enqueue(start_registry, surface):
    registry, args, home, _repo, _data, _outside = start_registry
    selected, other = home / "selected", home / "other"
    selected.mkdir()
    other.mkdir()
    options = {"write_surface": surface, "workspace_root": str(selected)}
    if surface != "genesis":
        options["write_root"] = str(other)
    result = registry.execute_result("schedule_subagent", {**args, **options})
    assert result.status != "ok" and result.code == "TOOL_ARG_ERROR", result
    assert ("genesis" if surface == "genesis" else "different folders") in result.text
    # The refusal names the one-argument fix, so the retry does not guess between the two folders.
    assert ("omit workspace_root" if surface == "genesis" else "omit one of them or pass the same folder") in result.text
    assert not registry._ctx.pending_events


def test_matching_named_start_and_write_root_preserve_existing_external_surface(start_registry):
    registry, args, home, _repo, _data, _outside = start_registry
    folder = home / "selected"
    folder.mkdir()
    result = registry.execute_result("schedule_subagent", {
        **args, "workspace_root": str(folder), "write_surface": "external_workspace", "write_root": str(folder),
    })
    assert result.status == "ok", result.text
    event = registry._ctx.pending_events[-1]
    assert event["task_constraint"]["mode"] == "acting_subagent"
    assert event["task_constraint"]["write_root"] == str(folder)


def test_a_relative_write_root_is_refused_before_enqueue_when_i_have_no_folder(start_registry, monkeypatch):
    registry, args, *_folders = start_registry
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    registry._ctx.is_direct_chat, registry._ctx.task_metadata = True, {"_project_room_note": "The folder is gone."}
    result = registry.execute_result("schedule_subagent", {
        **args, "write_surface": "external_workspace", "write_root": "italy"})
    assert result.code == "TOOL_ARG_ERROR" and "relative write_root needs an available parent folder" in result.text, result
    assert not registry._ctx.pending_events


@pytest.mark.parametrize("surface", ["external_workspace", "self_worktree"])
def test_a_writer_named_a_folder_inside_git_is_answered_by_the_call_and_every_lawful_start_still_starts(
        start_registry, monkeypatch, surface):
    """One helper per corner of my own Git folder was the week's usual refused start, and it came later, as a failed
    child each. The call answers now, with the folder that works, and schedules nothing. The worktree root, an ordinary
    folder (a relative name too), a reader in the same corner and a Git that cannot be asked now go on to admission."""
    from ouroboros import workspace_admission

    registry, args, home, _repo, _data, _outside = start_registry
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    root, plain = home / "shop", home / "trip"
    corner = root / "docs" / "api"
    corner.mkdir(parents=True)
    (plain / "italy").mkdir(parents=True)
    subprocess.run(["git", "init", "--quiet", str(root)], check=True, capture_output=True)
    registry._ctx.workspace_root, registry._ctx.workspace_mode = str(root), "external"
    key = "write_root" if surface == "external_workspace" else "workspace_root"

    def start(folder, **more):
        return registry.execute_result("schedule_subagent", {**args, "write_surface": surface, key: str(folder), **more})

    for named in (corner, "docs/api"):
        refused = start(named)
        assert refused.code == "TOOL_ARG_ERROR" and not registry._ctx.pending_events, refused
        assert f"{corner} lies inside the Git worktree {root}, so no writing child can take it and none was scheduled" in refused.text
        assert f"{key}={root}" in refused.text and "with the subfolder named in its objective" in refused.text
    assert start(root).status == "ok"
    if surface == "external_workspace":
        # Named twice, the corner is still answered once: the repair says what to do with the other argument.
        both = start(corner, workspace_root=str(corner))
        assert f"write_root={root}, workspace_root the same or omitted" in both.text, both.text
        assert start(root, workspace_root=str(root)).status == "ok"
        registry._ctx.workspace_root = str(plain)
        for named, more in (("italy", {}), ("italy", {"workspace_root": "italy"}), ("../trip/italy", {})):
            assert start(named, **more).status == "ok"  # a relative name is read from my own folder in both fields
            assert registry._ctx.pending_events[-1]["task_constraint"]["write_root"] == str(plain / "italy")
    else:  # a clone in my own task drive is a lawful copy source: its corner is answered like any other
        clone = resource_root_path(registry._ctx, "task_drive") / "clone"
        (clone / "docs").mkdir(parents=True)
        subprocess.run(["git", "init", "--quiet", str(clone)], check=True, capture_output=True)
        assert f"workspace_root={clone}," in start(clone / "docs").text and start(clone).status == "ok"
    for unused in ({}, {"write_root": "~no_such_user/x"}):  # a reader's write_root names nothing
        reader = registry.execute_result("schedule_subagent", {**args, "workspace_root": str(corner), **unused})
        assert reader.status == "ok" and registry._ctx.pending_events[-1]["workspace_root"] == str(corner), reader
    # My human's home under Git (dotfiles) holds Ouroboros too: its root is no folder a child can take, so it is not offered.
    subprocess.run(["git", "init", "--quiet", str(_repo.parent)], check=True, capture_output=True)
    alone = start(plain / "italy")
    assert alone.code == "TOOL_ARG_ERROR" and f"{key}={_repo.parent}" not in alone.text and "git init" in alone.text, alone.text
    # Unknown is not a refusal: admission asks again when the child starts.
    monkeypatch.setattr(workspace_admission.subprocess, "run",
                        lambda *_a, **_k: (_ for _ in ()).throw(subprocess.TimeoutExpired("git", 5)))
    assert start(corner).status == "ok"


@pytest.mark.parametrize("parent", ["with a folder", "without a folder"])
def test_an_omitted_write_root_is_the_folder_its_description_names(start_registry, monkeypatch, tmp_path, parent):
    """Omitted, a shared writer goes into the folder it starts in, else its parent's own; only a parent without a
    folder gets a new shared Git tree. The words a caller reads before the call say so."""
    from ouroboros.task_results import write_task_result

    registry, args, home, _repo, data, _outside = start_registry
    write_task_result(data, registry._ctx.task_id, "running", root_task_id=registry._ctx.task_id)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(tmp_path / "projects"))
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    folder = home / "room"
    folder.mkdir()
    if parent == "with a folder":
        registry._ctx.workspace_root, registry._ctx.workspace_mode = str(folder), "external"
    result = registry.execute_result("schedule_subagent", {**args, "write_surface": "external_workspace"})
    assert result.status == "ok", result.text
    written = Path(registry._ctx.pending_events[-1]["task_constraint"]["write_root"])
    if parent == "with a folder":
        assert written == folder and not (tmp_path / "projects").exists()
    else:
        assert (written / ".git").exists() and tmp_path / "projects" in written.parents
    said = registry.get_schema_by_name("schedule_subagent")["function"]["parameters"]["properties"]["write_root"]["description"]
    assert "Omitted: workspace_root, else my own folder, else the work's one Git tree, made once" in said


@pytest.mark.parametrize("surface", ["read_only", "self_worktree"])
def test_ignored_write_root_neither_refuses_nor_changes_named_start(start_registry, surface):
    registry, args, home, _repo, _data, _outside = start_registry
    folder = home / "selected"
    folder.mkdir()
    if surface == "self_worktree":
        subprocess.run(["git", "init", "--quiet", str(folder)], check=True, capture_output=True)
    result = registry.execute_result("schedule_subagent", {
        **args, "workspace_root": str(folder), "write_surface": surface,
        "write_root": str(home / "ignored-write-target"),
    })
    assert result.status == "ok", result.text
    assert registry._ctx.pending_events[-1]["workspace_root"] == str(folder)


@pytest.mark.parametrize("selection", ["omitted", "absolute", "relative"])
@pytest.mark.parametrize("known_address", [False, True])
def test_unavailable_project_focus_does_not_block_independent_helper(start_registry, selection, known_address):
    registry, args, home, repo, data, _outside = start_registry
    missing = home / "unavailable-project"
    folder = home / "available-project"
    folder.mkdir()
    ctx = registry._ctx
    ctx.is_direct_chat, ctx.project_id = True, "project-fixture"
    ctx.task_metadata = {"_project_room_note": "Selected project folder is unavailable"}
    if known_address:
        ctx.task_metadata["_project_room_dir"] = str(missing)
    options = ({"workspace_root": str(folder)} if selection == "absolute" else
               {"workspace_root": "relative"} if selection == "relative" else {})
    result = registry.execute_result("schedule_subagent", {**args, **options})
    if selection == "relative":
        assert result.code == "TOOL_ARG_ERROR" and "available parent folder" in result.text
        assert not ctx.pending_events
        return
    assert result.status == "ok", result.text
    event = ctx.pending_events[-1]
    assert event["parent_workspace"] == {
        "root": str(missing) if known_address else "", "mode": "", "source": "project_room",
        "availability": "unavailable", "detail": ctx.task_metadata["_project_room_note"],
    }
    assert event.get("workspace_root", "") == (str(folder) if selection == "absolute" else
                                               str(missing) if known_address else "")
    assert ctx.task_metadata["_project_room_note"] == "Selected project folder is unavailable"
    row = _admit_event(registry, data, repo)
    child = ToolContext(repo_dir=repo, drive_root=Path(row["drive_root"]), task_id=row["id"],
                        workspace_root=Path(row["workspace_root"]) if row["workspace_root"] else None,
                        workspace_mode=row["workspace_mode"], task_metadata=row["metadata"], project_id=row["project_id"],
                        task_constraint=TaskConstraint(mode="local_readonly_subagent"))
    assert child.active_repo_dir() != repo
    assert child.active_repo_dir() == (folder if selection == "absolute" else missing if known_address
                                       else Path(row["drive_root"]) / "task_drives" / row["id"])


def _admit_event(registry, data, repo):
    from tests.test_nested_rights_depth import _fake_ctx
    from supervisor.events import _handle_schedule_task

    queued = []
    supervisor = _fake_ctx(data, queued)
    supervisor.REPO_DIR = repo
    _handle_schedule_task(registry._ctx.pending_events[-1], supervisor)
    assert len(queued) == 1
    return queued[0]


@pytest.mark.parametrize("location", ["serving_checkout", "candidate_checkout", "sibling"])
def test_bound_candidate_in_refused_room_checks_cooperative_root_before_git(start_registry, monkeypatch, location):
    import time
    from ouroboros import body_candidate
    from ouroboros.task_results import write_task_result

    registry, args, home, repo, data, _outside = start_registry
    ctx = registry._ctx
    write_task_result(data, ctx.task_id, "running", root_task_id=ctx.task_id)
    ctx.is_direct_chat, ctx.project_id = True, "project-fixture"
    ctx.task_metadata = {"_project_room_note": "The project folder was refused"}
    candidate = home / "working-copies" / "body-candidate"
    candidate.mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(candidate.parent))
    monkeypatch.setattr(body_candidate, "_attribute_surface", lambda *a, **k: {})
    body_candidate.bind(ctx, {"candidate_id": "fixture", "path": str(candidate), "repo_dir": str(repo),
                             "used_at": time.time()})
    projects = {"serving_checkout": repo, "candidate_checkout": candidate,
                "sibling": repo.parent}[location] / "cooperative-projects"
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(projects))

    result = registry.execute_result("schedule_subagent", {**args, "write_surface": "external_workspace"})
    assert body_candidate.is_bound(ctx) and ctx.repo_dir == candidate
    if location != "sibling":
        assert not projects.exists(), list(projects.glob("**/*"))
        reason = "overlap" if location == "serving_checkout" else "working-copy location"
        assert result.status != "ok" and reason in result.text, result.text
        assert not ctx.pending_events
        return
    assert result.status == "ok", result.text
    row = _admit_event(registry, data, repo)
    shared = Path(row["workspace_root"])
    assert shared.parent == projects and (shared / ".git" / "HEAD").is_file()
    assert row["task_constraint"]["write_root"] == str(shared)


def test_refused_room_self_worktree_requires_an_explicit_source_in_pro(start_registry, monkeypatch):
    registry, args, home, repo, _, _ = start_registry
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    ctx = registry._ctx
    ctx.is_direct_chat, ctx.project_id = True, "project-fixture"
    ctx.task_metadata = {"_project_room_note": "The project folder was refused"}
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True, capture_output=True)
    args = {**args, "write_surface": "self_worktree"}

    result = registry.execute_result("schedule_subagent", args)
    assert result.code == "TOOL_ARG_ERROR" and "explicit absolute workspace_root" in result.text
    assert not ctx.pending_events

    selected = home / "external-checkout"
    selected.mkdir()
    subprocess.run(["git", "init", "--quiet", str(selected)], check=True, capture_output=True)
    result = registry.execute_result("schedule_subagent", {**args, "workspace_root": str(selected)})
    assert result.status == "ok", result.text
    assert ctx.pending_events[-1]["workspace_root"] == str(selected)


def test_refused_room_readonly_helper_can_stage_explicit_input(start_registry):
    registry, args, home, _, data, _ = start_registry
    ctx = registry._ctx
    ctx.is_direct_chat, ctx.project_id = True, "project-fixture"
    ctx.task_metadata = {"_project_room_note": "The project folder was refused"}
    selected = home / "external-folder"
    selected.mkdir()
    source = ctx.task_drive_root() / "brief.md"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("independent evidence", encoding="utf-8")

    result = registry.execute_result("schedule_subagent", {
        **args, "workspace_root": str(selected), "input_files": [{"root": "task_drive", "path": source.name}],
    })
    assert result.status == "ok", result.text
    event = ctx.pending_events[-1]
    assert event["workspace_root"] == str(selected)
    [prepared] = read_result(data, event["task_id"])["prepared_input_files"]
    assert prepared["status"] == "prepared"
    assert Path(prepared["local"]).read_bytes() == source.read_bytes()


def test_missing_inherited_readonly_folder_keeps_its_address_and_other_reads(start_registry):
    registry, args, home, repo, data, _outside = start_registry
    missing = home / "gone-project"
    registry._ctx.workspace_root, registry._ctx.workspace_mode = missing, "external"
    result = registry.execute_result("schedule_subagent", args)
    assert result.status == "ok", result.text
    row = _admit_event(registry, data, repo)
    child = ToolContext(repo_dir=repo, drive_root=data, task_id=row["id"], task_metadata=row["metadata"],
                        workspace_root=Path(row["workspace_root"]), workspace_mode=row["workspace_mode"],
                        task_constraint=TaskConstraint(mode="local_readonly_subagent"))
    registry.set_context(child)
    assert child.active_repo_dir() == missing and not missing.exists()
    (repo / "source.txt").write_text("OTHER AUTHORIZED ROOT", encoding="utf-8")
    assert "OTHER AUTHORIZED ROOT" in registry.execute("read_file", {"root": "system_repo", "path": "source.txt"})
    assert "OTHER AUTHORIZED ROOT" not in registry.execute("read_file", {"path": "source.txt"})
    for name, options in (("write_file", {"path": "source.txt", "content": "no"}),
                          ("run_command", {"command": "true"})):
        assert registry.execute_result(name, options).status != "ok"
    assert not missing.exists()


@pytest.mark.parametrize("named", [True, False])
def test_admitted_external_workspace_is_one_fact_in_contract_result_and_context(start_registry, named):
    from ouroboros.task_results import load_task_result

    registry, args, home, repo, data, _outside = start_registry
    parent, selected = home / "parent-project", home / "target-project"
    parent.mkdir()
    selected.mkdir()
    registry._ctx.workspace_root, registry._ctx.workspace_mode = parent, "external"
    result = registry.execute_result("schedule_subagent", {
        **args, "write_surface": "external_workspace", "write_root": str(selected),
        **({"workspace_root": str(selected)} if named else {}),
    })
    assert result.status == "ok", result.text
    row = _admit_event(registry, data, repo)
    expected = {"root": str(selected), "mode": "external_workspace"}
    assert {"root": row["workspace_root"], "mode": row["workspace_mode"]} == expected
    assert row["task_contract"]["workspace"] == expected
    assert row["metadata"]["task_contract"]["workspace"] == expected
    assert build_task_contract(row)["workspace"] == expected
    assert load_task_result(data, row["id"], strict=True)["task_contract"]["workspace"] == expected
    assert row["task_constraint"]["write_root"] == str(selected)
    ctx = ToolContext(repo_dir=repo, drive_root=data, workspace_root=Path(row["workspace_root"]),
                      workspace_mode=row["workspace_mode"], task_metadata=row["metadata"],
                      task_constraint=TaskConstraint(mode="acting_subagent", surface="external_workspace"))
    assert ctx.active_repo_dir() == selected


def test_a_read_only_child_still_selects_an_ordinary_folder_and_read_inputs(start_registry):
    """Its schema hides the write-side geometry (workspace, directory_strategy, scope_paths), never the
    read-side choices: a read-only parent still names the grandchild's start folder and its input files."""
    registry, args, home, _repo, data, _outside = start_registry
    registry._ctx.task_constraint = {"mode": "local_readonly_subagent"}
    props = next(tool for tool in registry.schemas()
                 if tool["function"]["name"] == "schedule_subagent")["function"]["parameters"]["properties"]
    assert {"workspace_root", "input_files"} <= set(props)
    assert not {"workspace", "directory_strategy", "scope_paths", "write_surface", "write_root"} & set(props)
    folder = home / "inspect"
    folder.mkdir()
    drive = data / "task_drives" / "parent"
    drive.mkdir(parents=True)
    (drive / "brief.md").write_text("parent brief\n", encoding="utf-8")
    result = registry.execute_result("schedule_subagent", {
        **args, "workspace_root": str(folder), "input_files": [{"root": "task_drive", "path": "brief.md"}]})
    assert result.status == "ok", result.text
    event = registry._ctx.pending_events[-1]
    assert event["workspace_root"] == str(folder)
    assert event["task_constraint"]["mode"] == "local_readonly_subagent"
    # The selected input reached the queued child: copied before queueing, the bytes the parent selected.
    [row] = read_result(data, event["task_id"])["prepared_input_files"]
    assert row["status"] == "prepared" and Path(row["local"]).read_text(encoding="utf-8") == "parent brief\n"
