"""An upgraded registry enforces Observe on readmitted, pre-video task rows."""

from dataclasses import replace

import httpx
import pytest

from ouroboros import consciousness_authority as authority
from ouroboros.contracts.task_constraint import TaskConstraint
from ouroboros.contracts.task_contract import attach_task_contract
from ouroboros.task_results import write_task_result
from ouroboros.tool_policy import select_tool_schemas
from ouroboros.tools.control_scheduling import _build_child_subagent_contract
from ouroboros.tools.registry import ToolContext, ToolRegistry
from ouroboros.tools.tool_discovery import bind_resident_schemas
from ouroboros.tools.tool_result import ToolResult
from supervisor import queue, queue_snapshot
from tests._safety_fixtures import settings_install as install_fixture

settings_install = install_fixture


_VIDEO_CALLS = {
    "generate_video": {"prompt": "A paper boat", "model": "openrouter::fixture/video",
                       "duration": 5, "resolution": "720p", "aspect_ratio": "16:9"},
    "recover_video": {"request_id": "fixture"},
}
_METADATA_DISABLE = "query_code"
_CONTRACT_DISABLE = "list_image_models"


def _readmitted_task(level):
    old_list = [name for name in authority.disabled_tools_for(level) if name not in _VIDEO_CALLS]
    task = queue_snapshot._saved_pending_task({"task": {
        "id": "video-restore", "type": "task", "chat_id": 1, "text": "Saved work",
        "metadata": {"initiator": "consciousness", "consciousness_autonomy": level,
                     "disabled_tools": [*old_list, _METADATA_DISABLE]},
        "task_contract": {"disabled_tools": [*old_list, _CONTRACT_DISABLE]},
    }})
    # Both enqueue_task's readmission and the worker's context setup use this composition.
    return attach_task_contract(authority.apply_consciousness_authority(task))


@pytest.fixture
def registry(tmp_path, monkeypatch, settings_install):
    settings_install.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr(queue, "DRIVE_ROOT", settings_install.parent)
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda *a, **kw: pytest.fail("unexpected HTTP"))
    repo = tmp_path / "repo"
    repo.mkdir()
    drive = settings_install.parent
    write_task_result(drive, "video-restore", "running", chat_id=1)
    reg = ToolRegistry(repo, drive)
    reg.set_context(ToolContext(repo_dir=repo, drive_root=drive, task_id="video-restore"))
    for name in (*_VIDEO_CALLS, "list_video_models", _METADATA_DISABLE, _CONTRACT_DISABLE):
        reg.override_handler(name, lambda ctx, **kw: ToolResult(status="ok", code="OK", text="Fixture handler reached."))
    return reg


def test_restored_observe_blocks_current_video_tools_without_hiding_schemas(registry, monkeypatch):
    monkeypatch.setattr(authority, "get_consciousness_autonomy", lambda: authority.LEVEL_FULL)
    owner_schemas = registry.schemas()
    task = _readmitted_task(authority.LEVEL_OBSERVE)
    registry.set_context(replace(registry._ctx, task_metadata=task["metadata"], task_contract=task["task_contract"]))
    for source in (task["metadata"], task["task_contract"]):
        assert not _VIDEO_CALLS.keys() & set(source["disabled_tools"])

    assert registry.schemas() == owner_schemas
    assert all(registry.get_schema_by_name(name) for name in _VIDEO_CALLS)
    callable_names = {row["name"] for row in registry.callable_rows("builtin")}
    assert "list_video_models" in callable_names
    assert not callable_names & {*_VIDEO_CALLS, _METADATA_DISABLE, _CONTRACT_DISABLE}
    assert registry.execute_result("list_video_models", {}).code == "OK"

    standing = select_tool_schemas(owner_schemas, context_mode="max", standing_pins=())
    bind_resident_schemas(registry, list(standing.schemas), gateway=True)
    for name, args in _VIDEO_CALLS.items():
        assert registry.execute_result(name, args).code == "RESOURCE_CONSTRAINT_BLOCKED"
        nested = registry.execute_result("call_tool", {"name": name, "arguments": args})
        assert nested.code == "RESOURCE_CONSTRAINT_BLOCKED" and name in nested.text
    for name, args in ((_METADATA_DISABLE, {"op": "digest"}), (_CONTRACT_DISABLE, {})):
        assert registry.execute_result(name, args).code == "RESOURCE_CONSTRAINT_BLOCKED"


def test_restored_act_keeps_video_authority_under_its_recorded_level(registry, monkeypatch):
    monkeypatch.setattr(authority, "get_consciousness_autonomy", lambda: authority.LEVEL_OBSERVE)
    task = _readmitted_task(authority.LEVEL_ACT)
    registry.set_context(replace(registry._ctx, task_metadata=task["metadata"], task_contract=task["task_contract"]))
    for name, args in _VIDEO_CALLS.items():
        assert registry.execute_result(name, args).code == "OK"
    assert registry.execute_result(_CONTRACT_DISABLE, {}).code == "RESOURCE_CONSTRAINT_BLOCKED"


def test_observe_child_uses_inherited_level_and_retained_contract(registry):
    parent = _readmitted_task(authority.LEVEL_OBSERVE)
    # The scheduling event carries these two axes separately.
    contract = _build_child_subagent_contract({"parent_contract": parent["task_contract"]})
    metadata = authority.consciousness_origin_metadata(parent["metadata"])
    ctx = replace(registry._ctx, task_metadata=metadata, task_contract=contract,
                  task_constraint=TaskConstraint(mode="local_readonly_subagent", allow_enable=False))
    registry.set_context(ctx)
    assert not _VIDEO_CALLS.keys() & set(contract["disabled_tools"])
    assert registry.execute_result("list_video_models", {}).code == "OK"
    for name, args in _VIDEO_CALLS.items():
        # The Observe guard runs before the child's own profile restriction.
        assert registry.execute_result(name, args).code == "RESOURCE_CONSTRAINT_BLOCKED"
    assert registry.execute_result(_CONTRACT_DISABLE, {}).code == "RESOURCE_CONSTRAINT_BLOCKED"
