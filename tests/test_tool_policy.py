"""Tests for task-start tool visibility policy."""

import inspect
import pathlib
import re
import tempfile

import ouroboros.loop as loop_mod
from ouroboros.tool_capabilities import CORE_TOOL_NAMES
from ouroboros.tool_policy import initial_tool_schemas
from ouroboros.tools.registry import ToolRegistry
from ouroboros.tools.tool_discovery import list_available_tools


def _build_registry() -> ToolRegistry:
    tmp = pathlib.Path(tempfile.mkdtemp())
    return ToolRegistry(repo_dir=tmp, drive_root=tmp)


def test_core_surface_includes_user_message_and_gateway():
    assert "send_user_message" in CORE_TOOL_NAMES
    assert "call_tool" in CORE_TOOL_NAMES
    assert "send_photo" not in CORE_TOOL_NAMES  # cold built-in, callable via call_tool


def test_initial_tool_schemas_include_standing_and_meta_tools():
    registry = _build_registry()
    names = {schema["function"]["name"] for schema in initial_tool_schemas(registry)}
    all_names = {schema["function"]["name"] for schema in registry.schemas()}
    assert "send_user_message" in names
    assert "call_tool" in names
    assert "list_available_tools" in names
    assert "enable_tools" in names
    assert {"send_photo", "send_links"} <= all_names  # still permitted & callable via call_tool


def test_the_catalog_marks_every_standing_tool_loaded_and_every_cold_one_not():
    registry = _build_registry()
    started = initial_tool_schemas(registry)
    listed = list_available_tools(registry, registry._ctx, started, namespace="builtin")
    rows = {state: set(re.findall(rf"^- (\S+) \[{state}\]", listed, re.MULTILINE)) for state in ("loaded", "not loaded")}
    names = {schema["function"]["name"] for schema in started}
    assert rows == {"loaded": names, "not loaded": {s["function"]["name"] for s in registry.schemas()} - names}
    assert {"send_user_message", "read_file"} <= rows["loaded"]
    assert {"send_photo", "send_links", "plan_task"} <= rows["not loaded"]


def test_loop_bootstraps_from_tool_policy():
    source = inspect.getsource(loop_mod)
    assert "initial_tool_schemas(tools, context_mode=active_context_mode)" in source


def test_advisory_tools_are_callable_on_demand():
    """preflight_review and review_status are permitted catalog tools (on-demand via call_tool);
    the advisory_review compat alias is callable but never advertised."""
    registry = _build_registry()
    all_names = {schema["function"]["name"] for schema in registry.schemas()}
    assert "preflight_review" in all_names
    assert "advisory_review" not in all_names
    assert "review_status" in all_names


def test_heal_skill_tools_are_permitted_in_catalog():
    """skill_review and skill_preflight remain permitted in registry.schemas() (callable via call_tool)."""
    registry = _build_registry()
    all_names = {schema["function"]["name"] for schema in registry.schemas()}
    assert "skill_review" in all_names
    assert "skill_preflight" in all_names


def test_enable_tools_does_not_duplicate_active_tool_schemas():
    registry = _build_registry()
    tool_schemas = initial_tool_schemas(registry)
    registry._capability_omissions = [{"surface": "mcp", "reason": "resource_blocked", "resource": "network=false"}]
    messages = []
    # Voice-style binding (gateway=False) loads schemas into tool_schemas without duplicating.
    tool_schemas, _enabled_extra = loop_mod._setup_dynamic_tools(registry, tool_schemas, messages, gateway=False)
    assert any("[CAPABILITY_OMISSION_MANIFEST]" in str(message.get("content") or "") for message in messages)
    assert all(message.get("role") != "system" for message in messages)

    standing_result = registry.execute("enable_tools", {"tools": "read_file"})
    names_after_standing = [schema["function"]["name"] for schema in tool_schemas]
    assert names_after_standing.count("read_file") == 1
    assert "Already loaded: read_file" in standing_result

    extra_result = registry.execute("enable_tools", {"tools": "plan_task"})
    names_after_extra = [schema["function"]["name"] for schema in tool_schemas]
    assert names_after_extra.count("plan_task") == 1
    assert "Call schemas loaded" in extra_result

    extra_again_result = registry.execute("enable_tools", {"tools": "plan_task"})
    names_after_extra_again = [schema["function"]["name"] for schema in tool_schemas]
    assert names_after_extra_again.count("plan_task") == 1
    assert "Already loaded: plan_task" in extra_again_result


def test_nano_initial_view_uses_compact_schema_selection():
    registry = _build_registry()
    max_names = {schema["function"]["name"] for schema in initial_tool_schemas(registry)}
    nano_names = {
        schema["function"]["name"]
        for schema in initial_tool_schemas(registry, context_mode="nano")
    }
    assert nano_names
    assert nano_names <= max_names
    assert len(nano_names) < len(max_names)


def test_list_available_tools_marks_standing_loaded_and_cold_not_loaded():
    """#1262 + #4736: residency is an attribute of a row, never availability. Standing built-ins
    are [loaded] and cold built-ins are [not loaded] in Low/Max; voice enable_tools loads them."""
    registry = _build_registry()
    tool_schemas = initial_tool_schemas(registry)
    messages = []
    loop_mod._setup_dynamic_tools(registry, tool_schemas, messages, gateway=False)

    before = registry.execute("list_available_tools", {})
    assert "All tools are already" not in before
    assert "- builtin:" in before and "Built-in, loaded:" in before and "Built-in, not loaded:" in before
    assert "plan_task" in before and "read_file" in before
    assert "- plan_task [not loaded]: " in registry.execute("list_available_tools", {"namespace": "builtin"})
    assert "Call schemas loaded" in registry.execute("enable_tools", {"tools": "plan_task"})
    after = registry.execute("list_available_tools", {"namespace": "builtin"})
    assert "- plan_task [loaded]" in after
    assert [s["function"]["name"] for s in tool_schemas].count("plan_task") == 1


def test_live_extension_tools_default_on_demand_and_pin_via_setting(monkeypatch):
    from ouroboros import extension_loader

    registry = _build_registry()
    tool_name = extension_loader.extension_surface_name("weather", "forecast")
    with extension_loader._lock:
        extension_loader._tools[tool_name] = {
            "name": tool_name,
            "handler": lambda ctx: "ok",
            "description": "Forecast",
            "schema": {"type": "object", "properties": {}},
            "timeout_sec": 5,
            "skill": "weather",
        }
    monkeypatch.setattr(extension_loader, "is_extension_live", lambda *_a, **_k: True)
    try:
        started = initial_tool_schemas(registry)
        assert tool_name not in {schema["function"]["name"] for schema in started}
        assert f"- {tool_name} [not loaded]" in list_available_tools(registry, registry._ctx, started, "weather")
        monkeypatch.setenv("OUROBOROS_STANDING_TOOLS", "weather")
        pinned = initial_tool_schemas(registry)
        assert tool_name in {schema["function"]["name"] for schema in pinned}
        assert f"- {tool_name} [loaded]" in list_available_tools(registry, registry._ctx, pinned, "weather")
    finally:
        with extension_loader._lock:
            extension_loader._tools.pop(tool_name, None)


def test_list_skills_is_visible_in_catalog_for_repair(tmp_path):
    """Repair finds list_skills in the catalog (callable via call_tool)."""
    from ouroboros.tools.registry import ToolRegistry
    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    names = {schema.get("name") or schema.get("function", {}).get("name") for schema in registry.schemas()}
    assert "list_skills" in names
