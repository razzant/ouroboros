"""Invariants for unified tool schema residency, Block B capability map, and universal call_tool (#4736)."""

from __future__ import annotations

import json
from types import SimpleNamespace

from ouroboros.context_measurement import _frame_choices, tool_schema_tokens
from ouroboros.contracts.task_contract import TOOL_NAME_ALIASES, canonical_tool_name
from ouroboros.tool_capabilities import (
    CORE_TOOL_NAMES,
    NANO_STANDING_SEED,
    STANDARD_STANDING_SEED,
    requested_call_view,
)
from ouroboros.tool_connections import connection_views
from ouroboros.tool_policy import (
    NANO_RESIDENT_SCHEMA_TOKENS,
    STANDARD_STANDING_SCHEMA_TOKENS,
    initial_tool_schemas,
)
from ouroboros.tools.registry import ToolContext, ToolEntry, ToolRegistry
from ouroboros.tools.tool_discovery import (
    _GATEWAY_FORBIDDEN_TARGETS,
    bind_resident_schemas,
    resolve_gateway_call,
    unwrap_tool_call_function,
    with_gateway_schema,
)
from ouroboros.tools.tool_result import ToolResult


def _names(schemas):
    return [s["function"]["name"] for s in schemas]


def _make_registry(tmp_path) -> ToolRegistry:
    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir(exist_ok=True)
    data.mkdir(exist_ok=True)
    reg = ToolRegistry(repo_dir=repo, drive_root=data)
    reg.set_context(ToolContext(repo_dir=repo, drive_root=data))
    return reg


def test_standing_seeds_are_exact_valid_and_within_token_budgets(tmp_path):
    reg = _make_registry(tmp_path)
    visible = set(_names(reg.schemas()))

    assert len(NANO_STANDING_SEED) == 13
    assert len(STANDARD_STANDING_SEED) == 46
    assert len(set(NANO_STANDING_SEED)) == 13
    assert len(set(STANDARD_STANDING_SEED)) == 46
    assert set(NANO_STANDING_SEED) < set(STANDARD_STANDING_SEED) <= visible
    assert CORE_TOOL_NAMES == frozenset(STANDARD_STANDING_SEED)

    max_schemas = initial_tool_schemas(reg, context_mode="max")
    low_schemas = initial_tool_schemas(reg, context_mode="low")
    nano_schemas = initial_tool_schemas(reg, context_mode="nano")

    assert _names(max_schemas) == _names(low_schemas)
    assert len(max_schemas) == 46
    assert len(nano_schemas) == 13
    assert tool_schema_tokens(nano_schemas) <= NANO_RESIDENT_SCHEMA_TOKENS
    assert tool_schema_tokens(max_schemas) <= STANDARD_STANDING_SCHEMA_TOKENS


def test_new_builtin_tool_defaults_to_on_demand_mapped_in_block_b_and_callable(tmp_path):
    """Adding a brand-new built-in requires zero residency metadata: it defaults to on-demand,
    appears in Block B with its full multi-sentence description, and runs via call_tool."""
    reg = _make_registry(tmp_path)
    long_desc = (
        "Run a specialized probe across the workspace. "
        "Second sentence with crucial caveats that must never be clipped or dropped in Block B. "
        "Third sentence stating exact output semantics."
    )
    reg.register(ToolEntry(
        name="probe_new_builtin",
        schema={
            "name": "probe_new_builtin",
            "description": long_desc,
            "parameters": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
        },
        handler=lambda ctx, target="": f"probed:{target}",
        safety_policy="skip",
    ))

    resident = initial_tool_schemas(reg, context_mode="low")
    assert "probe_new_builtin" not in _names(resident)
    assert "call_tool" in _names(resident)

    full_map, nano_map = connection_views(reg, helper=False)
    assert f"- probe_new_builtin: {long_desc}" in full_map
    assert "probe_new_builtin" in nano_map

    bind_resident_schemas(reg, resident, gateway=True)
    res = reg.execute_result("call_tool", {"name": "probe_new_builtin", "arguments": {"target": "alpha"}})
    assert res.status == "ok" and res.text == "probed:alpha"


def test_legacy_call_mcp_tool_is_isolated_from_call_tool_and_presence_ceilings(tmp_path, monkeypatch):
    """call_mcp_tool is never an alias for call_tool: sealed MCP-only Presence ceilings cannot escalate
    into built-ins or extensions, and disabling call_mcp_tool also withholds call_tool."""
    from ouroboros import mcp_client

    assert "call_mcp_tool" not in TOOL_NAME_ALIASES
    assert canonical_tool_name("call_mcp_tool") == "call_mcp_tool"
    assert canonical_tool_name("call_tool") == "call_tool"

    reg = _make_registry(tmp_path)
    assert "call_mcp_tool" not in _names(reg.schemas())
    assert "call_tool" in _names(reg.schemas())

    # Sealed Presence ceiling granting ONLY call_mcp_tool + one MCP tool:
    from ouroboros.presence_authority import _digest
    sha = "a" * 64
    ceiling_doc = {
        "schema_version": 1,
        "skill_name": "demo_place",
        "skill_content_hash": sha,
        "profile_fingerprint": sha,
        "state_fingerprint": sha,
        "selection_fingerprint": sha,
        "runtime": {"model_slot": "main", "inline_max_rounds": 2},
        "tools": [
            {"name": "call_mcp_tool", "bindings": []},
            {"name": "mcp_demo__ping", "bindings": []},
        ],
        "resources": [],
    }
    ceiling_doc["digest"] = _digest(ceiling_doc)
    reg._ctx.task_contract = {"capability_ceiling": ceiling_doc}
    monkeypatch.setattr(mcp_client, "ensure_configured_from_settings", lambda **_kw: None)
    monkeypatch.setattr(mcp_client, "get_manager", lambda: SimpleNamespace(
        list_tools_for_registry=lambda: [{"name": "mcp_demo__ping", "server_id": "demo", "raw_name": "ping",
                                          "raw_description": "Ping.", "description": "Ping.",
                                          "schema": {"type": "object", "properties": {}}}],
        enabled_servers_without_tools=lambda: [],
        catalog_notices=lambda: [],
        server_facts=lambda: {"demo": {"name": "Demo", "schemas_at_start": False}},
        resolve_tool_name=lambda n: SimpleNamespace(status="callable"),
        tool_timeout_sec=lambda: 30,
    ))
    monkeypatch.setattr(mcp_client, "_call_mcp_tool_result",
                        lambda n, a, _c=None: ToolResult(status="ok", code="OK", text=f"pong:{n}"))
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **kw: (True, ""))

    visible = set(_names(reg.schemas()))
    assert "call_mcp_tool" in visible and "call_tool" not in visible
    bind_resident_schemas(reg, initial_tool_schemas(reg), gateway=True)
    # Escalation attempt to built-in via call_mcp_tool is strictly refused:
    denied_builtin = reg.execute_result("call_mcp_tool", {"name": "write_file", "arguments": {"path": "x", "content": "y"}})
    assert denied_builtin.code == "TOOL_ARG_ERROR"
    # Direct call_tool is blocked by ceiling:
    denied_door = reg.execute_result("call_tool", {"name": "write_file", "arguments": {}})
    assert "PRESENCE_CAPABILITY_BLOCKED" in denied_door.text
    # Permitted MCP tool still works via call_mcp_tool:
    ok_mcp = reg.execute_result("call_mcp_tool", {"name": "mcp_demo__ping", "arguments": {}})
    assert ok_mcp.text == "pong:mcp_demo__ping"

    # Disabling call_mcp_tool in a contract also withholds call_tool:
    reg2 = _make_registry(tmp_path)
    reg2._ctx.task_contract = {"disabled_tools": ["call_mcp_tool"]}
    assert "call_tool" not in _names(reg2.schemas())
    assert reg2.execute_result("call_tool", {"name": "list_skills", "arguments": {}}).code == "RESOURCE_CONSTRAINT_BLOCKED"


def test_outer_door_admission_and_forbidden_inner_targets(tmp_path):
    """resolve_gateway_call refuses unwrapping when the outer door is disabled, during late-report
    local-only mode, or when a custom validation receipt rejected the outer envelope; nested doors
    and floor/protocol tools are refused with no-effect TOOL_ARG_ERROR."""
    reg = _make_registry(tmp_path)
    resident = initial_tool_schemas(reg)
    bind_resident_schemas(reg, resident, gateway=True)

    # Disabled outer door must NOT unwrap:
    reg._ctx.task_contract = {"disabled_tools": ["call_tool"]}
    raw_call = {"id": "c1", "function": {"name": "call_tool", "arguments": json.dumps({"name": "list_skills", "arguments": {}})}}
    assert resolve_gateway_call(raw_call, tools=reg) is raw_call

    # Late-report local-finish restriction must NOT unwrap:
    reg._ctx.task_contract = {}
    reg._ctx._late_report_ref = "late-ref-1"
    assert resolve_gateway_call(raw_call, tools=reg) is raw_call
    reg._ctx._late_report_ref = ""

    # Rejected outer custom validation receipt must NOT unwrap:
    bad_receipt = SimpleNamespace(allows_execution=False)
    assert resolve_gateway_call(raw_call, tools=reg, validation_by_id={"c1": bad_receipt}) is raw_call

    # Valid call DOES unwrap:
    resolved = resolve_gateway_call(raw_call, tools=reg)
    assert resolved["function"]["name"] == "list_skills" and resolved["via"] == "call_tool"

    # Nested doors and floor/protocol tools are refused without unwrapping:
    for forbidden in sorted(_GATEWAY_FORBIDDEN_TARGETS):
        env = {"id": f"f-{forbidden}", "function": {"name": "call_tool", "arguments": json.dumps({"name": forbidden, "arguments": {}})}}
        assert resolve_gateway_call(env, tools=reg) is env
        res = reg.execute_result("call_tool", {"name": forbidden, "arguments": {}})
        assert res.code == "TOOL_ARG_ERROR" and "cannot invoke" in res.text


def test_block_b_main_and_consciousness_prefix_parity_and_extension_factoring(tmp_path, monkeypatch):
    """Block B is built strictly from registry.schemas() + install pins (never callable_rows),
    so Main and Consciousness Observe share byte-identical Block B (В31=B). Live extensions carry
    full descriptions with lossless shared_text factoring and default to on-demand."""
    from ouroboros import extension_loader

    reg = _make_registry(tmp_path)
    ext_a = extension_loader.extension_surface_name("desktop", "click")
    ext_b = extension_loader.extension_surface_name("desktop", "type_text")
    with extension_loader._lock:
        monkeypatch.setitem(extension_loader._tools, ext_a, {
            "name": ext_a, "handler": lambda ctx, x=0: str(x),
            "description": "Operates on the active desktop window. Click at coordinates (x, y). Never moves hardware mouse.",
            "schema": {"type": "object", "properties": {"x": {"type": "integer"}}},
            "timeout_sec": 5, "skill": "desktop",
        })
        monkeypatch.setitem(extension_loader._tools, ext_b, {
            "name": ext_b, "handler": lambda ctx, text="": text,
            "description": "Operates on the active desktop window. Type text into the focused input. Preserves Unicode. Never moves hardware mouse.",
            "schema": {"type": "object", "properties": {"text": {"type": "string"}}},
            "timeout_sec": 5, "skill": "desktop",
        })
    monkeypatch.setattr(extension_loader, "is_extension_live", lambda *_a, **_k: True)

    reg._ctx.task_id = "task-main"
    reg._ctx.task_metadata = {"initiator": "owner"}
    main_full, main_nano = connection_views(reg, helper=False)
    assert "Every tool description begins: Operates on the active desktop window." in main_full
    assert "Every tool description ends: Never moves hardware mouse." in main_full
    # Full remaining description preserved (both sentences for type_text, zero sentence-1 cut!):
    assert f"- {ext_b}: Type text into the focused input. Preserves Unicode." in main_full
    assert ext_a not in _names(initial_tool_schemas(reg, context_mode="low"))

    # Consciousness Observe has dispatch-only disabled_tools (write_file, run_command, etc.):
    # Block B MUST stay byte-identical to Main!
    reg._ctx.task_id = "task-wake"
    reg._ctx.task_metadata = {"initiator": "consciousness", "consciousness_level": "observe"}
    reg._ctx.task_contract = {"disabled_tools": ["write_file", "run_command", "enable_tools"]}
    wake_full, wake_nano = connection_views(reg, helper=False)
    assert wake_full == main_full
    assert wake_nano == main_nano


def test_text_enable_tools_is_readonly_even_for_standing_tools_and_extension_bad_kwargs_self_heal(tmp_path, monkeypatch):
    """In text loops, enable_tools shows full actor-projected schemas for cold AND standing tools
    without mutating tools[] or invalidating cache; bad extension kwargs return TOOL_ARG_ERROR
    and with_gateway_schema attaches the full schema."""
    from ouroboros import extension_loader, usage_accounting

    reg = _make_registry(tmp_path)
    ext = extension_loader.extension_surface_name("calc", "add")

    def add_handler(ctx, a: int, b: int) -> str:
        return str(a + b)

    with extension_loader._lock:
        monkeypatch.setitem(extension_loader._tools, ext, {
            "name": ext, "handler": add_handler, "wants_ctx": True,
            "description": "Add two integers.",
            "schema": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]},
            "timeout_sec": 5, "skill": "calc",
        })
    monkeypatch.setattr(extension_loader, "is_extension_live", lambda *_a, **_k: True)
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")

    invalidated = []
    monkeypatch.setattr(usage_accounting, "invalidate_task_cache_splits", lambda tid: invalidated.append(tid))

    resident = initial_tool_schemas(reg, context_mode="low")
    before_json = json.dumps(resident)
    bind_resident_schemas(reg, resident, gateway=True)

    # Cold built-in + skill + standing tool all return full schemas in text with zero tools[] mutation:
    out = reg.execute("enable_tools", {"tools": "commit_reviewed, calc, read_file"})
    assert "## commit_reviewed" in out and f"## {ext}" in out and "## read_file [already in tool list]" in out
    assert json.dumps(resident) == before_json
    assert invalidated == []

    # Bad kwargs on cold extension classify as TOOL_ARG_ERROR before handler runs, and self-heal with schema:
    bad = reg.execute_result("call_tool", {"name": ext, "arguments": {"wrong_param": 1}})
    assert bad.code == "TOOL_ARG_ERROR"
    assert not bad.meta.get("physical_dispatch")
    healed = with_gateway_schema(reg, ext, bad, via="call_tool")
    assert f"## {ext}" in healed.text and '"required": ["a", "b"]' in healed.text


def test_pre_pacing_and_all_post_hoc_transcript_readers_unwrap_call_tool(tmp_path):
    from ouroboros.context_compaction import _unit_from_slice
    from ouroboros.context_source_view import _unit_facts
    from ouroboros.loop_nudges import _batch_declaration, _recorded_call_arguments
    from ouroboros.mark_anchors import _carried
    from ouroboros.nanny_pacing import note_nanny_delegate_activity
    from ouroboros.tools.compact_context import _body_source

    # 1. Pre-pacing nanny baseline reset through call_tool(name="delegate_start", ...):
    ctx = SimpleNamespace(_nanny_route_dispatched=True, _request_wire_custom_receipts=())
    call = {"id": "d1", "function": {"name": "call_tool", "arguments": json.dumps(
        {"name": "delegate_start", "arguments": {"objective": "fix"}})}}
    note_nanny_delegate_activity(ctx, 4, {"cost": 1.25}, [call])
    assert ctx._nanny_delegate_baseline == {"round": 4, "cost": 1.25, "cost_round": 4}

    # 2. requested_call_view unwraps call_tool inner paging args:
    assert requested_call_view("call_tool", {"name": "chat_history", "arguments": {"limit": 50}}) == (None, None)
    assert requested_call_view("call_tool", {"name": "chat_history", "arguments": {}}) is None

    # 3. mark_anchors._carried unwraps call_tool(name="memory_mark", ...):
    messages = [
        {"role": "assistant", "tool_calls": [
            {"id": "m1", "function": {"name": "call_tool", "arguments": json.dumps(
                {"name": "memory_mark", "arguments": {"action": "release", "mark_id": "mk-1"}})}}
        ]},
        {"role": "tool", "tool_call_id": "m1", "content": json.dumps({"released_ids": ["mk-1"], "sequence": 7})},
    ]
    assert {"mk-1", 7} <= _carried(messages)

    # 4. loop_nudges argument recovery unwraps call_tool:
    commit_call = {"id": "g1", "function": {"name": "call_tool", "arguments": json.dumps(
        {"name": "commit_reviewed", "arguments": {"commit_message": "Ship fix"}})}}
    batch = {"role": "assistant", "tool_calls": [commit_call]}
    assert _batch_declaration(batch, "g1", "commit_reviewed") == {"commit_message": "Ship fix"}
    assert _recorded_call_arguments({"tool_call_id": "g1", "tool": "commit_reviewed", "args": {}}, [batch]) == {
        "commit_message": "Ship fix"}

    # 5. context_source_view._unit_facts & compact_context._body_source unwrap call_tool:
    unit = _unit_from_slice(messages, 0, 1, trace_refs_by_tool_call_id={})
    assert "memory_mark" in _unit_facts(messages, unit)
    assert "call_tool" not in _unit_facts(messages, unit)
    assert _body_source(messages, unit).startswith("tool memory_mark ")

    # 6. unwrap_tool_call_function leaves forbidden targets untouched:
    name, inner, _raw = unwrap_tool_call_function({"name": "call_tool", "arguments": json.dumps({"name": "finish_task", "arguments": {}})})
    assert name == "call_tool" and inner is None


def test_frame_choices_does_not_double_filter_already_selected_frames():
    """context_measurement._frame_choices wraps tool_frames/alternative via passthrough, never
    re-filtering an already-selected frame when call_tool is present."""
    preselected = [
        {"type": "function", "function": {"name": "call_tool", "description": "door", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "plan_task", "description": "cold", "parameters": {"type": "object"}}},
    ]
    tools_for, _limits = _frame_choices(
        preselected, resident=True, nano_base=None, low_tools=preselected, nano_tools=None,
        tool_frames=None, window_record=None, window_tokens=200_000, admitted=False,
        preferred="low", output_reserve=16_384, working_reserve_tokens=None,
    )
    assert _names(tools_for("low").schemas) == ["call_tool", "plan_task"]
