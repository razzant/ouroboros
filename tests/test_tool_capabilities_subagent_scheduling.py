"""The subagent scheduling surface: schedule_subagent, wait_task, get_task_result.

Split verbatim out of ``tests/test_tool_capabilities.py`` by theme. This
module owns which control tools a scheduling principal sees and may call:
core membership, registry and schema visibility, the required-capability
fail-fast, the top-level control surface under workspace focus, executor-ref
inheritance, and the capability omission manifest.
"""
import re

import pytest

from tests._store_shared import read_result


# ---------------------------------------------------------------------------
# schedule_subagent core classification tests
# ---------------------------------------------------------------------------


def test_schedule_subagent_in_core():
    """schedule_subagent is core for first-class parallel delegation."""
    from ouroboros.tool_capabilities import CORE_TOOL_NAMES
    assert "schedule_subagent" in CORE_TOOL_NAMES


def test_wait_task_in_core():
    """wait_task/wait_tasks are core so delegated work can be joined."""
    from ouroboros.tool_capabilities import CORE_TOOL_NAMES
    assert "wait_task" in CORE_TOOL_NAMES
    assert "wait_tasks" in CORE_TOOL_NAMES


def test_get_task_result_in_core():
    """get_task_result is core so child handoffs can be read."""
    from ouroboros.tool_capabilities import CORE_TOOL_NAMES
    assert "get_task_result" in CORE_TOOL_NAMES


def test_schedule_subagent_available_in_registry():
    """schedule_subagent must still be registered."""
    from ouroboros.tools.registry import ToolRegistry
    import pathlib, tempfile
    tmp = pathlib.Path(tempfile.mkdtemp())
    registry = ToolRegistry(repo_dir=tmp, drive_root=tmp)
    all_names = {t["function"]["name"] for t in registry.schemas()}
    assert "schedule_subagent" in all_names, (
        "schedule_subagent must be discoverable via list_available_tools / enable_tools"
    )


def test_schedule_subagent_in_initial_schemas():
    """schedule_subagent appears in parent initial schemas as a core tool."""
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tool_policy import initial_tool_schemas
    import pathlib, tempfile
    tmp = pathlib.Path(tempfile.mkdtemp())
    registry = ToolRegistry(repo_dir=tmp, drive_root=tmp)
    all_names = {s["function"]["name"] for s in registry.schemas()}
    names = {s["function"]["name"] for s in initial_tool_schemas(registry)}
    assert "schedule_subagent" in names and "peek_task" in names
    assert {"peek_task", "cancel_task", "discard_child_result"} <= all_names
    schedule_schema = next(s for s in initial_tool_schemas(registry) if s["function"]["name"] == "schedule_subagent")
    props = schedule_schema["function"]["parameters"]["properties"]
    assert "required_capabilities" in props
    assert "shell" in props["required_capabilities"]["items"]["enum"]


def test_schedule_subagent_required_capabilities_fail_fast_for_readonly(tmp_path, monkeypatch):
    from ouroboros.tools.control import _schedule_task
    from ouroboros.tools.registry import ToolContext
    from tests._shared import configure_test_subagent

    subagent_id = configure_test_subagent(monkeypatch)

    ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    ctx.repo_dir.mkdir(parents=True)
    ctx.drive_root.mkdir(parents=True)
    result = _schedule_task(
        ctx,
        subagent_id=subagent_id,
        objective="Need git diff",
        expected_output="diff summary",
        required_capabilities=["shell", "vcs"],
        write_surface="read_only",
    )
    assert "SUBAGENT_CAPABILITY_MISMATCH" in result


def test_schedule_subagent_required_delegate_capability_is_satisfied_for_readonly(tmp_path, monkeypatch):
    from ouroboros.tools.control import _schedule_task
    from ouroboros.tools.registry import ToolContext
    from tests._shared import configure_test_subagent

    subagent_id = configure_test_subagent(monkeypatch)

    events = []
    ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    ctx.repo_dir.mkdir(parents=True)
    ctx.drive_root.mkdir(parents=True)
    ctx.pending_events = events
    ctx.task_id = "parent1"
    result = _schedule_task(
        ctx,
        subagent_id=subagent_id,
        objective="Delegate deeper readonly work",
        expected_output="child id",
        required_capabilities=["delegate"],
        write_surface="read_only",
    )
    assert "SUBAGENT_CAPABILITY_MISMATCH" not in result
    assert events and events[0]["type"] == "schedule_subagent"
    assert events[0]["required_capabilities"] == ["delegate"]


def test_schedule_subagent_required_vcs_capability_is_satisfied_for_readonly(tmp_path, monkeypatch):
    from ouroboros.tools.control import _schedule_task
    from ouroboros.tools.registry import ToolContext
    from tests._shared import configure_test_subagent

    subagent_id = configure_test_subagent(monkeypatch)

    events = []
    ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    ctx.repo_dir.mkdir(parents=True)
    ctx.drive_root.mkdir(parents=True)
    ctx.pending_events = events
    ctx.task_id = "parent1"
    result = _schedule_task(
        ctx,
        subagent_id=subagent_id,
        objective="Inspect git status in readonly child",
        expected_output="status summary",
        required_capabilities=["vcs"],
        write_surface="read_only",
    )
    assert "SUBAGENT_CAPABILITY_MISMATCH" not in result
    assert events and events[0]["required_capabilities"] == ["vcs"]


def test_local_readonly_subagent_initial_schemas_are_allowlisted(tmp_path):
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.tool_capabilities import LOCAL_READONLY_SUBAGENT_TOOL_NAMES
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.tools.registry import ToolContext, ToolRegistry
    from ouroboros.tools.tool_discovery import list_available_tools

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry.set_context(
        ToolContext(
            repo_dir=tmp_path,
            drive_root=tmp_path,
            task_constraint=TaskConstraint(mode="local_readonly_subagent", allow_enable=False),
        )
    )

    all_names = {s["function"]["name"] for s in registry.schemas()}
    names = {s["function"]["name"] for s in initial_tool_schemas(registry)}
    # A granted compat alias (and the legacy MCP-only gateway) stay callable but are advertised only through canonical names.
    aliases = {name for name in LOCAL_READONLY_SUBAGENT_TOOL_NAMES if registry._entries[name].alias_for}
    assert aliases == {"inspect_subagent", "ocr_pdf"}
    assert LOCAL_READONLY_SUBAGENT_TOOL_NAMES - aliases - {"call_mcp_tool"} <= all_names
    assert not aliases & all_names and {registry._entries[name].alias_for for name in aliases} <= all_names
    assert "enable_tools" in names and "call_tool" in names  # loads/shows permitted schemas only (#1860, #4736)
    assert "schedule_subagent" in names
    assert "verify_and_record" not in all_names
    assert "write_file" not in all_names
    assert "run_command" not in all_names
    assert "browse_page" in names
    assert "browser_action" in names
    schemas = {s["function"]["name"]: s["function"] for s in initial_tool_schemas(registry)}
    for tool_name in ("read_file", "list_files", "search_code"):
        root_enum = schemas[tool_name]["parameters"]["properties"]["root"]["enum"]
        assert "user_files" in root_enum
    # Owner T4=A (#1105): the Deliverables root is readable/searchable by a read-only child.
    assert set(schemas["search_code"]["parameters"]["properties"]["root"]["enum"]) == {
        "active_workspace", "system_repo", "skill_payload", "deliverables",
        "runtime_data", "task_drive", "artifact_store", "user_files", "subagent_projects",
    }
    action_schema = schemas["browser_action"]["parameters"]["properties"]["action"]
    assert "evaluate" not in action_schema["enum"]
    assert "send_photo" not in schemas["browse_page"]["description"]
    assert "analyze_screenshot" in schemas["browse_page"]["description"]
    assert schemas["browse_page"]["parameters"]["properties"]["engine"]["enum"] == ["chromium", "webkit"]
    assert "device" in schemas["browse_page"]["parameters"]["properties"]
    listed = list_available_tools(registry, registry._ctx, initial_tool_schemas(registry), namespace="builtin")
    assert set(re.findall(r"^- (\S+) \[not loaded\]", listed, re.MULTILINE)) == all_names - names


def test_workspace_parent_keeps_the_ordinary_top_level_control_surface(tmp_path, monkeypatch):
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.tools.registry import ToolContext, ToolRegistry
    import ouroboros.mcp_client as mcp_client

    system_repo = tmp_path / "system"
    workspace = tmp_path / "workspace"
    data = tmp_path / "data"
    for path in (system_repo, workspace, data):
        path.mkdir(parents=True)
    registry = ToolRegistry(repo_dir=system_repo, drive_root=data)
    registry.set_context(ToolContext(
        repo_dir=system_repo,
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
    ))

    monkeypatch.setattr(mcp_client, "ensure_configured_from_settings", lambda *args, **kwargs: None)
    monkeypatch.setattr(mcp_client, "get_manager", lambda: type("_M", (), {"list_tools_for_registry": lambda self: []})())
    names = {schema["function"]["name"] for schema in registry.schemas()}
    assert "call_tool" in {schema["function"]["name"] for schema in initial_tool_schemas(registry)}

    assert "plan_task" in names
    assert "review_change" in names  # a task's result is reviewed as review_change(subject="result")
    assert "commit_reviewed" in names
    assert "request_restart" in names

    registry.override_handler("review_change", lambda ctx=None, **_kwargs: "review-ok")
    registry.override_handler("commit_reviewed", lambda ctx=None, **_kwargs: "commit-ok")
    assert registry.execute("review_change", {"subject": "result"}) == "review-ok"
    assert registry.execute("commit_reviewed", {"commit_message": "system target"}) == "commit-ok"


def test_workspace_focus_does_not_turn_top_level_cancel_into_child_only(tmp_path, monkeypatch):
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.tools import join_ledger
    from ouroboros.tools.registry import ToolContext

    system, workspace, data = tmp_path / "system", tmp_path / "workspace", tmp_path / "data"
    for path in (system, workspace, data):
        path.mkdir()
    ctx = ToolContext(
        repo_dir=system,
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="parent",
    )
    monkeypatch.setattr(join_ledger, "_is_own_child", lambda *_a, **_k: False)
    # NB: no ``write_task_result`` patch — the cancel tool no longer writes a
    # status latch at all (phase A: it records a durable cancel INTENT), and the
    # symbol is not imported here any more, so patching it raised AttributeError.
    monkeypatch.setattr("ouroboros.tools.control._emit_control_event", lambda *_a, **_k: "live")

    assert join_ledger._cancel_task(ctx, "foreign-task").startswith("Cancel requested")

    ctx.task_constraint = TaskConstraint(mode="local_readonly_subagent", allow_enable=False)
    assert "may only cancel its own children" in join_ledger._cancel_task(ctx, "foreign-task")


def test_schedule_subagent_inherits_workspace_executor_ref(tmp_path, monkeypatch):
    from ouroboros.contracts.task_contract import build_task_contract
    from ouroboros.tools.registry import ToolContext, ToolRegistry
    from tests._shared import configure_test_subagent

    system_repo = tmp_path / "system"
    workspace = tmp_path / "workspace"
    data = tmp_path / "data"
    for path in (system_repo, workspace, data):
        path.mkdir(parents=True)
    task_contract = build_task_contract({
        "resource_policy": {
            "protected_artifacts": [
                {
                    "id": "reference",
                    "role": "black_box_reference",
                    "paths": ["/workspace/executable"],
                    "allow": ["execute"],
                }
            ]
        }
    })
    executor_ref = {
        "type": "docker_exec",
        "id": "pb-container",
        "container_name": "pb-container",
        "network": "none",
        "workspace_host_path": str(workspace),
        "workspace_backend_path": "/workspace",
    }
    registry = ToolRegistry(repo_dir=system_repo, drive_root=data)
    ctx = ToolContext(
        repo_dir=system_repo,
        drive_root=data,
        workspace_root=workspace,
        workspace_mode="external",
        task_id="parent-task",
        task_contract=task_contract,
        task_metadata={"task_contract": task_contract},
        executor_ref=executor_ref,
    )
    registry.set_context(ctx)
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    subagent_id = configure_test_subagent(monkeypatch)

    result = registry.execute(
        "schedule_subagent",
        {
            "subagent_id": subagent_id,
            "objective": "Inspect the workspace contract.",
            "expected_output": "A concise report.",
            "role": "auditor",
        },
    )

    assert "Subagent request queued" in result
    assert ctx.pending_events
    event = ctx.pending_events[0]
    assert event["executor_ref"] == executor_ref
    assert event["metadata"]["executor_ref"] == executor_ref
    child_id = event["task_id"]
    persisted = read_result(data, child_id)
    assert persisted["executor_ref"] == executor_ref
    assert persisted["task_contract"]["resource_policy"]["protected_artifacts"][0]["paths"] == ["/workspace/executable"]

    # End-to-end supervisor admission + queue snapshot parity: executor_ref survives into worker payload.
    from supervisor.events import _handle_schedule_task
    from supervisor.queue_snapshot import _PENDING_FIELDS
    from tests.test_nested_rights_depth import _fake_ctx

    queued = []
    supervisor = _fake_ctx(data, queued)
    supervisor.REPO_DIR = system_repo
    _handle_schedule_task(event, supervisor)
    assert len(queued) == 1
    admitted = queued[0]
    assert admitted["executor_ref"] == executor_ref
    assert admitted["metadata"]["executor_ref"] == executor_ref
    assert "executor_ref" in _PENDING_FIELDS and "metadata" in _PENDING_FIELDS
    snapshot_row = {k: admitted[k] for k in _PENDING_FIELDS if k in admitted}
    assert snapshot_row["executor_ref"] == executor_ref
    assert snapshot_row["metadata"]["executor_ref"] == executor_ref
    assert read_result(data, child_id)["executor_ref"] == executor_ref


def test_subagent_executor_ref_malformed_absent_backend_folders_and_docker_acting_surfaces(tmp_path, monkeypatch):
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.tools.registry import ToolContext, ToolRegistry
    from supervisor.events import _handle_schedule_task
    from supervisor.task_dispatch import build_scheduled_task_payload
    from tests._shared import configure_test_subagent
    from tests.test_nested_rights_depth import _fake_ctx

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    subagent_id = configure_test_subagent(monkeypatch)

    system_repo = tmp_path / "system"
    workspace = tmp_path / "workspace"
    subdir = workspace / "sub"
    outside = tmp_path / "outside"
    data = tmp_path / "data"
    for path in (system_repo, subdir, outside, data):
        path.mkdir(parents=True)
    (workspace / "parent_note.txt").write_text("from-parent", encoding="utf-8")
    (outside / "secret.txt").write_text("outside-secret", encoding="utf-8")

    executor_ref = {
        "type": "docker_exec",
        "id": "cg-box",
        "container_name": "cg-box",
        "network": "host",
        "workspace_host_path": str(workspace),
        "workspace_backend_path": "/workspace",
    }
    registry = ToolRegistry(repo_dir=system_repo, drive_root=data)
    ctx = ToolContext(
        repo_dir=system_repo, drive_root=data, workspace_root=workspace,
        workspace_mode="external", task_id="parent-docker", executor_ref=executor_ref,
    )
    registry.set_context(ctx)

    # 1. Backend /workspace and /workspace/sub spellings resolve cleanly (arvo:2828 fix).
    res_sub = registry.execute_result("schedule_subagent", {
        "subagent_id": subagent_id, "objective": "Inspect sub", "expected_output": "Notes",
        "workspace_root": "/workspace/sub",
    })
    assert res_sub.status == "ok", res_sub.text
    evt_sub = ctx.pending_events[-1]
    assert evt_sub["workspace_root"] == str(subdir.resolve(strict=False))
    queued = []
    supervisor = _fake_ctx(data, queued)
    supervisor.REPO_DIR = system_repo
    _handle_schedule_task(evt_sub, supervisor)
    assert len(queued) == 1
    child_row = queued[0]
    assert child_row["executor_ref"] == executor_ref
    # Subdir child under docker_exec can still read inherited parent host path (BackendPathNoMatch -> lineage).
    child_ctx = ToolContext(
        repo_dir=system_repo, drive_root=data, workspace_root=subdir, workspace_mode="read_only",
        task_id=child_row["id"], task_metadata=child_row["metadata"], executor_ref=child_row["executor_ref"],
        task_constraint=TaskConstraint(mode="local_readonly_subagent"),
    )
    registry.set_context(child_ctx)
    assert "from-parent" in registry.execute("read_file", {"root": "active_workspace", "path": str(workspace / "parent_note.txt")})
    trav_res = registry.execute_result("read_file", {"root": "active_workspace", "path": "/workspace/../outside/secret.txt"})
    assert trav_res.status != "ok"
    assert "outside-secret" not in trav_res.text
    assert "escapes" in trav_res.text.lower()

    # 1b. Overlapping POSIX host/backend prefix (e.g. host <tmp>/app/proj mounted at <tmp>/app) never double-maps.
    app_root = tmp_path / "app"
    if str(app_root).startswith("/"):
        app_proj = app_root / "proj"
        app_sub = app_proj / "sub"
        app_sub.mkdir(parents=True)
        overlap_ref = {
            "type": "docker_exec", "id": "overlap-box", "container_name": "overlap-box", "network": "host",
            "workspace_host_path": str(app_proj), "workspace_backend_path": str(app_root),
        }
        overlap_ctx = ToolContext(
            repo_dir=system_repo, drive_root=data, workspace_root=app_proj,
            workspace_mode="external", task_id="parent-overlap", executor_ref=overlap_ref,
        )
        registry.set_context(overlap_ctx)
        for spelling in (str(app_root / "sub"), str(app_proj / "sub")):
            res_ov = registry.execute_result("schedule_subagent", {
                "subagent_id": subagent_id, "objective": "Overlap", "expected_output": "Notes",
                "workspace_root": spelling,
            })
            assert res_ov.status == "ok", (spelling, res_ov.text)
            assert overlap_ctx.pending_events[-1]["workspace_root"] == str(app_sub.resolve(strict=False))

    # 2. Acting external_workspace inside mapped /workspace succeeds; unmapped surfaces refuse before provisioning,
    # even when a caller supplies a decoy write_root='/workspace' alongside self_worktree/genesis.
    registry.set_context(ctx)
    res_act_ok = registry.execute_result("schedule_subagent", {
        "subagent_id": subagent_id, "objective": "Edit mapped", "expected_output": "Patch",
        "write_surface": "external_workspace", "workspace_root": "/workspace", "write_root": "/workspace",
    })
    assert res_act_ok.status == "ok", res_act_ok.text
    assert ctx.pending_events[-1]["task_constraint"]["write_root"] == str(workspace.resolve(strict=False))

    for bad_args in (
        {"write_surface": "self_worktree"},
        {"write_surface": "self_worktree", "write_root": "/workspace"},
        {"write_surface": "genesis"},
        {"write_surface": "genesis", "write_root": "/workspace"},
        {"write_surface": "external_workspace", "write_root": str(outside)},
    ):
        res_bad = registry.execute_result("schedule_subagent", {
            "subagent_id": subagent_id, "objective": "Bad surface", "expected_output": "None", **bad_args,
        })
        assert res_bad.status != "ok", bad_args
        assert "Docker executor mappings" in res_bad.text

    # 3. Supervisor admission rejects malformed, conflicting, or unmapped-acting events (never falls back to host),
    # including a decoy write_root on self_worktree.
    bad_queued = []
    bad_sup = _fake_ctx(data, bad_queued)
    bad_sup.REPO_DIR = system_repo
    base_evt = dict(evt_sub)
    for bad_evt in (
        {**base_evt, "task_id": "bad-malformed", "executor_ref": {"type": "docker_exec"}, "metadata": {}},
        {**base_evt, "task_id": "bad-conflict", "executor_ref": executor_ref,
         "metadata": {"executor_ref": {**executor_ref, "container_name": "other-box"}}},
        {**base_evt, "task_id": "bad-self-wt", "write_surface": "self_worktree",
         "task_constraint": {"mode": "acting_subagent", "surface": "self_worktree", "write_root": ""}},
        {**base_evt, "task_id": "bad-self-wt-decoy", "write_surface": "self_worktree",
         "task_constraint": {"mode": "acting_subagent", "surface": "self_worktree", "write_root": str(workspace)}},
    ):
        _handle_schedule_task(bad_evt, bad_sup)
    assert bad_queued == []
    assert read_result(data, "bad-malformed")["reason_code"] == "invalid_executor_ref"
    assert read_result(data, "bad-conflict")["reason_code"] == "invalid_executor_ref"

    # 4. build_scheduled_task_payload preserves absent executor_ref as absent and refuses malformed.
    plain_task = build_scheduled_task_payload({"tid": "plain-1", "desc": "plain"})
    assert "executor_ref" not in plain_task and "executor_ref" not in plain_task["metadata"]
    with pytest.raises(ValueError):
        build_scheduled_task_payload({"tid": "bad-1", "desc": "bad", "executor_ref": {"type": "docker_exec"}})

    # 5. Without executor_ref, non-existent /workspace still refuses cleanly; failing accessor refuses too.
    plain_ctx = ToolContext(repo_dir=system_repo, drive_root=data, workspace_root=workspace, workspace_mode="external", task_id="plain-parent")
    registry.set_context(plain_ctx)
    res_no_ref = registry.execute_result("schedule_subagent", {
        "subagent_id": subagent_id, "objective": "No docker", "expected_output": "None", "workspace_root": "/nonexistent-docker-ws",
    })
    assert res_no_ref.status != "ok" and "not a directory" in res_no_ref.text
    monkeypatch.setattr(plain_ctx, "workspace_executor_ref", lambda: (_ for _ in ()).throw(RuntimeError("ref boom")))
    res_boom = registry.execute_result("schedule_subagent", {
        "subagent_id": subagent_id, "objective": "Boom", "expected_output": "None",
    })
    assert res_boom.status != "ok" and "ref boom" in res_boom.text


@pytest.mark.parametrize('broken', [False, True])
def test_capability_omission_manifest_surfaces_extension_discovery_failure(tmp_path, monkeypatch, broken):
    from ouroboros import extension_loader
    from ouroboros.tools import tool_discovery
    from ouroboros.tools.registry import ToolRegistry

    class BoomLock:
        def __enter__(self):
            raise RuntimeError("boom")

        def __exit__(self, exc_type, exc, tb):
            return False

    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    if broken:
        monkeypatch.setattr(extension_loader, "_lock", BoomLock())

    registry.schemas()
    monkeypatch.setattr(tool_discovery, "_registry", registry)  # never leak an unrestricted fallback into later tests
    text = tool_discovery._list_available_tools(registry._ctx)

    assert "Current callable catalog" in text
    assert ("boom" in text) is broken
    if broken:
        assert "CAPABILITY_OMISSION_MANIFEST" in text and "extensions" in text
