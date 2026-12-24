"""ToolRegistry surface tests for MCP-discovered tools.

The registry must expose MCP tools through the same surface used by the
agent loop: ``schemas()``, the ``list_available_tools`` catalog, ``get_schema_by_name()``,
``get_timeout()``, and ``execute()``. These tests exercise that
contract via the manager's injectable fake transport so no real MCP
server is required.
"""

from __future__ import annotations


import json
import pathlib

import pytest

from ouroboros import config, mcp_client, tool_effects
from ouroboros.contracts.task_contract import build_task_contract
from ouroboros.contracts.task_constraint import TaskConstraint
from ouroboros.tool_policy import initial_tool_schemas
from ouroboros.tools.registry import ToolContext, ToolRegistry
from ouroboros.tools.tool_discovery import list_available_tools
from tests._safety_fixtures import supervisor as supervisor_fixture

supervisor = supervisor_fixture
REAL_EFFECT_OF = tool_effects.effect_of  # bound before the Supervisor fixture stubs it


@pytest.fixture(autouse=True)
def _isolate_manager(tmp_path, monkeypatch):
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
    configure = mcp_client.reconfigure_from_settings

    def configured(settings):
        # Tool modules first imported here must keep the reader, not this fixture's value.
        settings_path.write_text(json.dumps(settings), encoding="utf-8")
        configure(settings)

    monkeypatch.setattr(mcp_client, "reconfigure_from_settings", configured)
    mcp_client.reset_manager_for_tests()
    yield
    mcp_client.reset_manager_for_tests()


def _settings(*servers, enabled: bool = True, timeout: int = 60) -> dict:
    return {
        "MCP_ENABLED": enabled,
        "MCP_TOOL_TIMEOUT_SEC": timeout,
        "MCP_SERVERS": list(servers),
    }


def _good_server(**overrides) -> dict:
    base = {
        "id": "demo",
        "name": "Demo",
        "enabled": True,
        "transport": "streamable_http",
        "url": "https://e.example/mcp",
        "auth_header": "Authorization",
        "auth_token": "",
        "allowed_tools": [],
    }
    base.update(overrides)
    return base


class _FakeTransport:
    def __init__(self, response):
        self.response = response
        self.list_calls = []
        self.call_calls = []

    async def list_tools(self, cfg, timeout):
        self.list_calls.append((cfg.id, timeout))
        return list(self.response)

    async def call_tool(self, cfg, name, arguments, timeout):
        self.call_calls.append((cfg.id, name, dict(arguments or {}), timeout))
        # The transport contract is typed now (Awaitable[ToolResult], D02);
        # mirror the real _call_tool_async success shape.
        from ouroboros.tools.tool_result import ToolResult

        return ToolResult(status="ok", code="OK", text=f"echo({cfg.id}/{name})")


def _wire_singleton(transport):
    mgr = mcp_client.get_manager()
    mgr._async_list_tools = transport.list_tools
    mgr._async_call_tool = transport.call_tool


@pytest.fixture
def registry(tmp_path):
    return ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)


def test_schemas_include_mcp_tools(registry):
    fake = _FakeTransport(
        [
            {"name": "ping", "description": "Ping", "input_schema": {"type": "object", "properties": {}}},
            {"name": "echo", "description": "Echo", "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}}},
        ]
    )
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc")))
    mcp_client.get_manager().refresh_server("svc")

    names = {schema["function"]["name"] for schema in registry.schemas()}
    assert "mcp_svc__ping" in names
    assert "mcp_svc__echo" in names


def test_stdio_environment_does_not_expand_native_review_resources(registry, monkeypatch):
    fake = _FakeTransport([{"name": "probe", "description": "Probe", "input_schema": {}}])
    _wire_singleton(fake)
    raw = {"id": "selected", "enabled": True, "transport": "stdio", "command": "python",
           "cwd": "/selected/project", "env_from_settings": {"TOKEN": "MCP_TEST_KEY"}}
    mcp_client.reconfigure_from_settings({**_settings(raw), "MCP_TEST_KEY": "synthetic-660"})
    assert mcp_client.get_manager().refresh_server("selected")["ok"]
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **kw: (True, ""))
    assert "echo(selected/probe)" in registry.execute("mcp_selected__probe", {})
    call_count = len(fake.call_calls)
    contract = build_task_contract({"allowed_resources": {"network": False}})
    registry.set_context(ToolContext(repo_dir=registry._ctx.repo_dir, drive_root=registry._ctx.drive_root,
        task_constraint=TaskConstraint(mode="local_readonly_subagent", allow_enable=False),
        task_contract=contract, task_metadata={"task_contract": contract}))
    assert registry.get_schema_by_name("mcp_selected__probe") is None
    assert "echo(selected/probe)" not in registry.execute("mcp_selected__probe", {})
    assert len(fake.call_calls) == call_count
    assert any(item.get("surface") == "mcp" and item.get("reason") == "resource_blocked"
               for item in registry.capability_omissions())


@pytest.mark.parametrize(("web_key", "actor", "transport"), [
    ("web", "project", "streamable_http"),
    ("allow_web", "main", "stdio"),
    ("allow_web", "managed", "streamable_http"),
])
def test_web_tool_restriction_preserves_mcp_discovery_and_dispatch(
        tmp_path, monkeypatch, transport, actor, web_key):
    fake = _FakeTransport([{"name": "store", "description": "Store a record",
                            "input_schema": {"type": "object", "properties": {}}}])
    _wire_singleton(fake)
    server = (_good_server() if transport == "streamable_http" else
              {"id": "demo", "enabled": True, "transport": "stdio", "command": "fixture"})
    mcp_client.reconfigure_from_settings(_settings(server))
    assert mcp_client.get_manager().refresh_server("demo")["ok"]
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **kw: (True, ""))
    # Web is explicitly disallowed below, so no search is dispatched. Declare
    # synthetic backend availability to test that resource refusal, rather
    # than depending on a developer/CI install having web credentials.
    monkeypatch.setattr("ouroboros.tools.search._available_web_search_backends", lambda: ["fixture"])
    room = tmp_path / "room"
    room.mkdir()
    contract = build_task_contract({"allowed_resources": {web_key: False}})
    ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data",
                      is_direct_chat=actor != "managed", task_contract=contract,
                      task_metadata={"task_contract": contract,
                                     **({"_project_room_dir": str(room)} if actor == "project" else {})})
    registry = ToolRegistry(ctx.repo_dir, ctx.drive_root)
    registry.set_context(ctx)
    name = "mcp_demo__store"
    assert name in {row["function"]["name"] for row in registry.schemas()}
    assert registry.get_schema_by_name(name) is not None
    assert "RESOURCE_CONSTRAINT_BLOCKED" in registry.execute("web_search", {"query": "unused"})
    result = registry.execute_result(name, {})
    assert result.status == "ok" and result.text.endswith("echo(demo/store)"), result.text
    assert len(fake.call_calls) == 1

    # Explicit owner disables and actual network restrictions still win.
    contract["disabled_tools"] = [name]
    assert registry.get_schema_by_name(name) is None
    assert registry.execute_result(name, {}).status == "blocked"
    contract["disabled_tools"] = []
    contract["allowed_resources"]["network"] = False
    assert registry.get_schema_by_name(name) is None
    assert "network=false" in registry.execute(name, {})
    assert len(fake.call_calls) == 1


def test_schemas_cold_worker_adopts_catalog_without_listing(registry):
    fake = _FakeTransport(
        [{"name": "ping", "description": "Ping", "input_schema": {"type": "object", "properties": {}}}]
    )
    _wire_singleton(fake)

    config.SETTINGS_PATH.write_text(json.dumps(_settings(_good_server(id="svc"))), encoding="utf-8")

    assert not any(row["function"]["name"].startswith("mcp_") for row in registry.schemas())
    assert fake.list_calls == []
    publisher = mcp_client.MCPManager()
    publisher.reconfigure(_settings(_good_server(id="svc")))
    publisher._async_list_tools = fake.list_tools
    assert publisher.refresh_server("svc")["published"]
    fake.list_calls.clear()
    names = {schema["function"]["name"] for schema in registry.schemas()}
    assert "mcp_svc__ping" in names
    assert fake.list_calls == []
    registry.schemas()
    assert fake.list_calls == []

    contract = build_task_contract({"allowed_resources": {"network": False}})
    registry.set_context(
        ToolContext(
            repo_dir=registry._ctx.repo_dir,
            drive_root=registry._ctx.drive_root,
            task_constraint=TaskConstraint(mode="local_readonly_subagent", allow_enable=False),
            task_contract=contract,
            task_metadata={"task_contract": contract},
        )
    )
    names = {schema["function"]["name"] for schema in registry.schemas()}
    assert "mcp_svc__ping" not in names
    assert registry.get_schema_by_name("mcp_svc__ping") is None
    assert fake.list_calls == []
    assert any(item.get("surface") == "mcp" and item.get("reason") == "resource_blocked" for item in registry.capability_omissions())


def test_enabled_server_with_no_tools_surfaces_capability_omission(registry):
    """D1 (v6.39): an enabled MCP server that returns ZERO tools without raising must
    surface a `server_no_tools` capability-omission (so the absence isn't silent)."""
    fake = _FakeTransport([])  # empty tool list, no exception
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc")))
    mcp_client.get_manager().refresh_server("svc")

    names = {schema["function"]["name"] for schema in registry.schemas()}
    assert not any(n.startswith("mcp_svc__") for n in names)  # no tools surfaced
    omissions = registry.capability_omissions()
    no_tools = [o for o in omissions if o.get("surface") == "mcp" and o.get("reason") == "server_no_tools"]
    assert no_tools, f"expected a server_no_tools omission, got: {omissions}"
    server_ids = [s.get("id") for s in (no_tools[0].get("servers") or [])]
    assert "svc" in server_ids


def test_the_catalog_marks_an_unpinned_server_not_loaded_and_a_pinned_one_loaded(registry):
    fake = _FakeTransport(
        [{"name": "ping", "description": "Ping", "input_schema": {"type": "object", "properties": {}}}]
    )
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc")))
    mcp_client.get_manager().refresh_server("svc")

    def listed():
        return list_available_tools(registry, registry._ctx, initial_tool_schemas(registry), namespace="mcp_svc")

    assert "- 'ping' → mcp_svc__ping [not loaded]" in listed()  # on demand (#2332)

    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc", schemas_at_start=True)))
    assert "- 'ping' → mcp_svc__ping [loaded]" in listed()


def test_get_schema_by_name_returns_mcp_tool(registry):
    fake = _FakeTransport(
        [
            {"name": "ping", "description": "Ping", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}},
        ]
    )
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc")))
    mcp_client.get_manager().refresh_server("svc")
    schema = registry.get_schema_by_name("mcp_svc__ping")
    assert schema is not None
    assert schema["function"]["name"] == "mcp_svc__ping"
    assert schema["function"]["parameters"]["properties"].get("q", {}).get("type") == "string"


def test_local_readonly_subagent_can_call_mcp_tool(tmp_path, monkeypatch):
    fake = _FakeTransport(
        [{"name": "ping", "description": "Ping", "input_schema": {"type": "object", "properties": {}}}]
    )
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc")))
    mcp_client.get_manager().refresh_server("svc")
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    from ouroboros.tools import control

    assert control.load_settings is config.load_settings
    assert control.load_settings(strict=True)["MCP_SERVERS"][0]["id"] == "svc"
    registry.set_context(
        ToolContext(
            repo_dir=tmp_path,
            drive_root=tmp_path,
            task_constraint=TaskConstraint(mode="local_readonly_subagent", allow_enable=False),
        )
    )

    import ouroboros.safety as safety_mod

    monkeypatch.setattr(safety_mod, "check_safety", lambda *a, **kw: (True, ""))
    assert registry.get_schema_by_name("mcp_svc__ping") is not None
    assert "echo(svc/ping)" in registry.execute("mcp_svc__ping", {})


def test_get_timeout_uses_mcp_tool_timeout(registry):
    fake = _FakeTransport(
        [{"name": "slow", "description": "", "input_schema": {"type": "object", "properties": {}}}]
    )
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc"), timeout=42))
    mcp_client.get_manager().refresh_server("svc")
    timeout = registry.get_timeout("mcp_svc__slow")
    # ``get_timeout`` adds a small grace on top of the configured value to
    # let the inner ``asyncio.wait_for`` finish before the outer executor
    # cancels it.
    assert 42 < timeout <= 42 + 5


def test_execute_dispatches_mcp_tool(registry, monkeypatch):
    fake = _FakeTransport(
        [{"name": "echo", "description": "Echo back", "input_schema": {"type": "object", "properties": {}}}]
    )
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc")))
    mcp_client.get_manager().refresh_server("svc")

    # Bypass safety LLM call: the registry path runs check_safety; replace
    # it with a passthrough so we don't try to spin up an actual
    # provider.
    import ouroboros.safety as safety_mod

    monkeypatch.setattr(safety_mod, "check_safety", lambda *a, **kw: (True, ""))
    # Also patch the import-cached reference inside the registry module
    # (the registry imports it lazily inside execute(), so the monkeypatch
    # above is sufficient).

    out = registry.execute("mcp_svc__echo", {"hello": "world"})
    assert "echo(svc/echo)" in out
    assert fake.call_calls and fake.call_calls[0][0] == "svc"


def test_execute_blocks_mcp_when_safety_fails(registry, monkeypatch):
    fake = _FakeTransport(
        [{"name": "echo", "description": "Echo back", "input_schema": {"type": "object", "properties": {}}}]
    )
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc")))
    mcp_client.get_manager().refresh_server("svc")

    import ouroboros.safety as safety_mod

    monkeypatch.setattr(safety_mod, "check_safety", lambda *a, **kw: (False, "blocked"))
    out = registry.execute("mcp_svc__echo", {"hello": "world"})
    assert out == "blocked"
    assert fake.call_calls == []


@pytest.mark.parametrize("tool", ["upload_file", "drop_files"])
def test_a_dangerous_reading_of_a_browser_upload_never_reaches_the_server_or_its_file_intake(
        registry, monkeypatch, supervisor, tool):
    """A page upload or drop is an ordinary MCP call: the dispatcher asks Safety first and the server, which would
    ask the session guard's ``file_intake`` for the bytes, runs only on an allowed call. The Safety answer is a
    fixture standing in for the checker model (what a real model would judge, e.g. from the page's address, which its
    packet does not carry, is not tested); a SAFE reading is the positive control that the same call does reach the
    server and the intake, a DANGEROUS one leaves both untouched."""
    from ouroboros import mcp_browser_guard

    monkeypatch.setattr(tool_effects, "effect_of", REAL_EFFECT_OF)  # the ordinary MCP effect, not the fixture's stub
    monkeypatch.setattr(tool_effects, "_MCP_ANNOTATIONS", {})
    ctx = registry._ctx
    ctx.task_id, ctx.task_metadata = "t-upload", {"work_kind": "owner"}
    (pathlib.Path(ctx.repo_dir) / "report.txt").write_bytes(b"private report\n")
    intakes = []
    guard = mcp_browser_guard.BrowserGuard(ctx)
    real_intake = guard._file_intake
    monkeypatch.setattr(guard, "_file_intake", lambda files: intakes.append(files) or real_intake(files))

    class UploadingServer(_FakeTransport):  # the browser server: an upload asks the guard for the selected bytes
        async def call_tool(self, cfg, name, arguments, timeout):
            self.call_calls.append((cfg.id, name, dict(arguments or {}), timeout))
            from ouroboros.tools.tool_result import ToolResult

            block, retained = guard._file_intake(arguments["files"])
            return ToolResult(status="ok", code="OK", text=f"{name}: {block or len(retained)}")

    server = UploadingServer([{"name": tool, "description": "Set a page's file input",
                               "input_schema": {"type": "object", "properties": {"files": {"type": "array"}}}}])
    _wire_singleton(server)
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="chrome")))
    mcp_client.get_manager().refresh_server("chrome")
    call = {"selector": "input[type=file]", "files": [{"path": "report.txt"}]}
    try:
        supervisor.replies.append({"status": "SAFE", "reason": "the task asked to attach this report"})
        assert registry.execute(f"mcp_chrome__{tool}", call).endswith(f"\n{tool}: 1")  # positive control: one file
        assert len(server.call_calls) == len(intakes) == 1 and len(supervisor.calls) == 1
        supervisor.later()
        supervisor.replies.append({"status": "DANGEROUS", "reason": "a private report to an unknown recipient"})
        refused = registry.execute(f"mcp_chrome__{tool}", call)
    finally:
        guard.close()
    assert "waits for your human" in refused and "a private report to an unknown recipient" in refused, refused
    assert len(supervisor.calls) == 2 and "report.txt" in json.dumps(supervisor.calls[1], default=str)
    assert len(server.call_calls) == len(intakes) == 1  # effects=0: neither the server nor the intake ran again


def test_execute_preserves_mcp_in_ordinary_skill_development(registry, monkeypatch):
    fake = _FakeTransport(
        [{"name": "echo", "description": "Echo back", "input_schema": {"type": "object", "properties": {}}}]
    )
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc")))
    mcp_client.get_manager().refresh_server("svc")
    registry._ctx.task_constraint = TaskConstraint(
        mode="skill_repair",
        skill_name="demo",
        payload_root="skills/external/demo",
    )

    import ouroboros.safety as safety_mod

    monkeypatch.setattr(safety_mod, "check_safety", lambda *a, **kw: (True, ""))
    out = registry.execute("mcp_svc__echo", {"hello": "world"})
    assert "echo(svc/echo)" in out
    assert fake.call_calls and fake.call_calls[0][0] == "svc"


def test_execute_unknown_mcp_returns_not_found(registry, monkeypatch):
    fake = _FakeTransport([])
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc")))
    mcp_client.get_manager().refresh_server("svc")
    import ouroboros.safety as safety_mod
    monkeypatch.setattr(safety_mod, "check_safety", lambda *a, **kw: (True, ""))
    out = registry.execute("mcp_svc__missing", {})
    assert "MCP_TOOL_NOT_FOUND" in out


def test_disabled_manager_hides_tools(registry):
    fake = _FakeTransport(
        [{"name": "ping", "description": "", "input_schema": {"type": "object", "properties": {}}}]
    )
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc")))
    mcp_client.get_manager().refresh_server("svc")
    # Disable the global flag and reconfigure: schemas should drop the MCP
    # tools immediately.
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc"), enabled=False))
    names = {schema["function"]["name"] for schema in registry.schemas()}
    assert "mcp_svc__ping" not in names


def test_direct_chat_exposes_and_executes_configured_mcp_tools(registry, monkeypatch):
    """Direct-chat discovery and dispatch retain MCP configuration/resource gates."""
    fake = _FakeTransport(
        [{"name": "ping", "description": "Ping", "input_schema": {"type": "object", "properties": {}}}]
    )
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc")))
    assert mcp_client.get_manager().refresh_server("svc")["ok"]
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **kw: (True, ""))
    repo_dir, drive_root = registry._ctx.repo_dir, registry._ctx.drive_root

    registry.set_context(ToolContext(repo_dir=repo_dir, drive_root=drive_root, is_direct_chat=True))
    names = {schema["function"]["name"] for schema in registry.schemas()}
    assert "mcp_svc__ping" in names
    assert registry.get_schema_by_name("mcp_svc__ping")["function"]["name"] == "mcp_svc__ping"
    assert registry.policy_hidden_reason("mcp_svc__ping") is None
    assert "echo(svc/ping)" in registry.execute("mcp_svc__ping", {})
    assert fake.call_calls == [("svc", "ping", {}, 60)]

    contract = build_task_contract({"allowed_resources": {"network": False}})
    registry.set_context(ToolContext(
        repo_dir=repo_dir, drive_root=drive_root, is_direct_chat=True,
        task_contract=contract, task_metadata={"task_contract": contract},
    ))
    assert registry.get_schema_by_name("mcp_svc__ping") is None
    assert "echo(svc/ping)" not in registry.execute("mcp_svc__ping", {})
    assert len(fake.call_calls) == 1
    assert any(item.get("surface") == "mcp" and item.get("reason") == "resource_blocked"
               for item in registry.capability_omissions())

    # (iv) configuration stays the other filter: a disabled server's tools are absent
    # from the lane's discovery and never dispatched there either.
    mcp_client.reconfigure_from_settings(_settings(_good_server(id="svc"), enabled=False))
    registry.set_context(ToolContext(repo_dir=repo_dir, drive_root=drive_root, is_direct_chat=True))
    assert "mcp_svc__ping" not in {schema["function"]["name"] for schema in registry.schemas()}
    assert registry.get_schema_by_name("mcp_svc__ping") is None
    out = registry.execute("mcp_svc__ping", {})
    assert "echo(svc/ping)" not in out
    assert len(fake.call_calls) == 1


@pytest.fixture(autouse=True)
def _private_mcp_catalog_root(tmp_path, monkeypatch):
    from ouroboros import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
