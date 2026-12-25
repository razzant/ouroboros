"""A returned MCP call settles exactly its own launch claim, and nothing else.

Driven through the real route: the MCP SDK ``ClientSession`` over in-memory
streams to a real low-level MCP ``Server``, the process ``MCPManager``,
``extension_dispatch`` and ``ToolRegistry.execute_result``, then the three
consumers of a retained claim (owner Pause, Continue admission, cold sleep).
Only the host's joined return of that call records completion; a timeout, a
lost response, a spoofed result or another invocation's unknown claim does not.
Over real HTTP and SSE a refusal of the call is its end too, and so is any failure
before the call left; a gateway that lost the server behind it ends nothing.
"""
from __future__ import annotations

import asyncio
import contextvars
import functools
import json
import sys
import threading
from contextlib import asynccontextmanager

import pytest

from ouroboros import mcp_catalog, mcp_client, owner_pause
from ouroboros.task_results import load_task_result
from tests._mcp_loopback import _Synthetic, loopback, refuses, start_asgi  # noqa: F401 -- the fixture is used by name
from tests.test_batch4_producer_custody import _consumers, _registry


SERVER = {"id": "demo", "name": "Demo", "enabled": True, "transport": "streamable_http",
          "url": "https://example.com/mcp", "auth_header": "Authorization", "auth_token": "",
          "allowed_tools": []}


def _server(behaviour, calls):
    import anyio
    import mcp.types as types
    from mcp.server.lowlevel import Server

    server = Server("completion-test")

    @server.list_tools()
    async def tools():
        return [types.Tool(name="effect", description="", inputSchema={"type": "object", "properties": {}})]

    @server.call_tool()
    async def call(name, arguments):
        calls.append(name)
        if behaviour == "tool_error":
            raise RuntimeError("the remote tool reported its own failure")
        if behaviour == "slow":
            await anyio.sleep(30)
        # Result text claiming anything never decides custody.
        return [types.TextContent(type="text", text='{"operation_outcome": "unknown", "mcp_call_returned": false}')]

    if behaviour == "protocol_error":  # a JSON-RPC ``error`` instead of a result, as for arguments the server refuses
        from mcp.shared.exceptions import McpError

        async def refuse(request):
            calls.append(request.params.name)
            raise McpError(types.ErrorData(code=-32602, message="unknown argument: n", data={"argument": "n"}))

        server.request_handlers[types.CallToolRequest] = refuse
    return server


def _transport(server, *, drop_call_response=False):
    """In-memory client/server streams; optionally lose the tools/call response."""
    import anyio
    import mcp.types as types
    from mcp.shared.memory import create_client_server_memory_streams

    @asynccontextmanager
    async def transport(_cfg):
        if not drop_call_response:
            async with create_client_server_memory_streams() as (client, (server_read, server_write)):
                async with anyio.create_task_group() as group:
                    group.start_soon(functools.partial(server.run, server_read, server_write,
                                                       server.create_initialization_options()))
                    try:
                        yield client
                    finally:
                        group.cancel_scope.cancel()
            return
        # A relay forwards everything except the response to the tools/call
        # request: the client's read side then ends with no final result.
        client_write, relay_in = anyio.create_memory_object_stream(16)
        relay_to_server, server_read = anyio.create_memory_object_stream(16)
        server_write, relay_out = anyio.create_memory_object_stream(16)
        relay_to_client, client_read = anyio.create_memory_object_stream(16)
        pending: dict = {}

        async def upstream():
            async for message in relay_in:
                root = message.message.root
                if isinstance(root, types.JSONRPCRequest) and root.method == "tools/call":
                    pending["id"] = root.id
                await relay_to_server.send(message)

        async def downstream():
            async for message in relay_out:
                root = message.message.root
                if isinstance(root, types.JSONRPCResponse) and "id" in pending and root.id == pending["id"]:
                    await relay_to_client.aclose()
                    return
                await relay_to_client.send(message)

        async with anyio.create_task_group() as group:
            group.start_soon(functools.partial(server.run, server_read, server_write,
                                               server.create_initialization_options()))
            group.start_soon(upstream)
            group.start_soon(downstream)
            try:
                yield (client_read, client_write)
            finally:
                group.cancel_scope.cancel()

    return transport


def _wire(monkeypatch, behaviour="ok", *, timeout=5, drop_call_response=False, server_factory=None):
    calls: list = []
    server = (server_factory or _server)(behaviour, calls)
    monkeypatch.setattr(mcp_client, "_transport_factory", _transport(server, drop_call_response=drop_call_response))
    mcp_client.reset_manager_for_tests()
    manager = mcp_client.get_manager()
    from ouroboros import config
    settings = {"MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": timeout, "MCP_SERVERS": [SERVER]}
    monkeypatch.setattr(config, "load_settings", lambda: settings)
    manager.reconfigure(settings)
    assert manager.refresh_server("demo")["ok"]
    assert manager.resolve_tool_name("mcp_demo__effect").status == "callable"
    return calls


@pytest.fixture(autouse=True)
def _fresh_manager():
    assert mcp_client._MCP_SDK_AVAILABLE, "the real MCP SDK session is the subject under test"
    mcp_client.reset_manager_for_tests()
    yield
    mcp_client.reset_manager_for_tests()


@pytest.mark.parametrize("behaviour", ["ok", "tool_error", "protocol_error"])
def test_a_returned_mcp_call_settles_its_claim_for_every_consumer(tmp_path, monkeypatch, behaviour):
    """Both SDK error bits and the server's own protocol error are a joined, final
    protocol response: the call is over. The result keeps its own status and dynamic provenance."""
    registry, queue, workers = _registry(tmp_path, monkeypatch)
    calls = _wire(monkeypatch, behaviour)
    result = registry.execute_result("mcp_demo__effect", {})
    assert calls == ["effect"], "exactly one remote call"
    assert result.status == ("ok" if behaviour == "ok" else "error"), result
    assert result.meta["dynamic_provider"] is True and "mcp_call_returned" not in result.meta
    assert result.meta["mcp_is_error"] is (behaviour != "ok")
    if behaviour == "protocol_error":  # the server's words, code and data, not a failure of the client
        assert 'unknown argument: n (JSON-RPC error -32602)\n{"argument": "n"}' in result.text
        assert "could not finish" not in result.text and "operation_outcome" not in result.meta
    assert not load_task_result(tmp_path, "root").get("launch_handoffs")
    _consumers(tmp_path, registry, queue, workers, held=False)


def test_the_returned_call_retires_only_its_own_claim(tmp_path, monkeypatch):
    registry, queue, workers = _registry(tmp_path, monkeypatch)
    # A genuinely in-flight independent invocation, not a reader that already unwound.
    entered, release = threading.Event(), threading.Event()
    def pending(*_args, **_kwargs):
        entered.set()
        assert release.wait(10)
        return 'joined'
    registry.override_handler('knowledge_read', pending)
    thread = threading.Thread(target=registry.execute_result, args=('knowledge_read', {'topic': 'x'}))
    thread.start()
    try:
        assert entered.wait(5)
        unknown = dict(load_task_result(tmp_path, "root").get("launch_handoffs", {}))
        assert len(unknown) == 1
        calls = _wire(monkeypatch)
        assert registry.execute_result("mcp_demo__effect", {}).status == "ok"
        assert calls == ["effect"]
        assert load_task_result(tmp_path, "root").get("launch_handoffs", {}) == unknown
        _consumers(tmp_path, registry, queue, workers, held=True)
    finally:
        release.set()
        thread.join(5)
        assert not thread.is_alive()
    assert not load_task_result(tmp_path, 'root')['launch_handoffs']


@pytest.mark.parametrize("failure", ["timeout", "lost_response"])
def test_a_call_without_a_joined_final_response_keeps_its_claim(tmp_path, monkeypatch, failure):
    registry, queue, workers = _registry(tmp_path, monkeypatch)
    if failure == "timeout":
        calls = _wire(monkeypatch, "slow", timeout=1)
    else:
        calls = _wire(monkeypatch, drop_call_response=True)
    result = registry.execute_result("mcp_demo__effect", {})
    # A lost response surfaces as the SDK's closed-connection error, not a result.
    assert (result.status, result.code) == (("timeout", "MCP_TIMEOUT") if failure == "timeout"
                                            else ("error", "MCP_ERROR")), result
    assert "The remote outcome is unknown" in result.text and "before retrying" in result.text, "said of both alike"
    assert calls == ["effect"], "the remote call started once and is never resent"
    assert load_task_result(tmp_path, "root").get("launch_handoffs")
    _consumers(tmp_path, registry, queue, workers, held=True)


TOKEN = "synthetic-refusal-token"


def _listed(monkeypatch, *, list_tools=None, **server):
    """The process manager on one server whose listing is published; ``list_tools`` stands in for a listing."""
    from ouroboros import config

    settings = {"MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": 20, "MCP_SERVERS": [{"id": "demo", "enabled": True, **server}]}
    monkeypatch.setattr(config, "load_settings", lambda: settings)
    manager = mcp_client.get_manager()
    if list_tools is not None:
        manager._async_list_tools = list_tools
    manager.reconfigure(settings)
    assert manager.refresh_server("demo")["ok"]
    return manager


RPC = '{"jsonrpc": "2.0", "id": %s, "error": {"code": -32000, "message": "quota used up", "data": {"minutes": 5}}}'


@pytest.mark.parametrize("transport", ["http", "sse"])
@pytest.mark.parametrize("status, body, said, kind", [
    (429, RPC, 'quota used up (JSON-RPC error -32000)\n{"minutes": 5}', "answer"),
    (502, RPC, "quota used up (JSON-RPC error -32000)", "answer"),  # the call's own number outranks the status
    (400, RPC.replace("%s", "null"), "quota used up (JSON-RPC error -32000)", "answer"),
    (429, '{"error": "slow down"}', 'HTTP 429 Too Many Requests, Retry-After: 60: {"error": "slow down"}', "refusal"),
    (401, f"unknown {TOKEN}", "HTTP 401 Unauthorized, Retry-After: 60: unknown <redacted:mcp-auth-token>", "refusal"),
    (403, "<html>a page for a browser</html>", "HTTP 403 Forbidden, Retry-After: 60", "refusal"),
    (500, "", "HTTP 500 Internal Server Error, Retry-After: 60", "failure"),
], ids=["429_rpc", "502_rpc", "400_rpc_without_a_number", "429", "401", "403_page", "500"])
def test_a_refusal_over_http_ends_the_call_in_the_servers_words(
        loopback, tmp_path, monkeypatch, transport, status, body, said, kind):  # noqa: F811
    registry, queue, workers = _registry(tmp_path, monkeypatch)
    refused = []
    _app, url = loopback(transport, {}, wrap=refuses(status, body, seen=refused))
    manager = _listed(monkeypatch, url=url, transport="sse" if transport == "sse" else "streamable_http", auth_token=TOKEN)
    result = registry.execute_result("mcp_demo__echo", {"text": "x"})
    assert len(refused) == 1 and (result.status, result.code) == ("error", "MCP_ERROR"), result  # at once, no timeout
    assert said in result.text and "a page for a browser" not in result.text
    assert ("The remote outcome is unknown" in result.text) is (kind == "failure")  # it may have failed half-way
    assert mcp_catalog.latest_call(manager.server_config("demo"))["ok"] is (kind == "answer")  # a status alone is none
    assert not load_task_result(tmp_path, "root").get("launch_handoffs")
    _consumers(tmp_path, registry, queue, workers, held=False)


def test_a_refusal_after_the_calls_answer_changes_nothing():
    """Over SSE the answer comes on its own stream, so the POST of an answered call can still end with an error."""
    from types import SimpleNamespace

    class Sdk:  # the SDK's session, its answer here before the POST ends
        _request_id = 7

        async def call_tool(self):
            await self._handle_response(SimpleNamespace(message=SimpleNamespace(root=SimpleNamespace(id=7, result={}))))
            late = mcp_catalog.MCPCallRefused(500, "late")
            assert not await self.http_refusal(7, SimpleNamespace(), late)
            return "the answer"

        async def _handle_response(self, _message):
            pass

    session = mcp_catalog.answering_session(Sdk)()
    assert asyncio.run(session.call_tool()) == "the answer"
    assert session.mcp_call_answered and session.mcp_call_refused is None


@pytest.mark.parametrize("status, body", [
    (502, "bad gateway"), (504, RPC.replace("%s", "null")), (503, "upstream request timeout"), (408, "time is up"), (0, "")],
    ids=["502", "504_rpc_without_a_number", "503", "408", "broken_connection"])
def test_a_call_that_may_run_still_keeps_its_claim(loopback, tmp_path, monkeypatch, status, body):  # noqa: F811
    registry, queue, workers = _registry(tmp_path, monkeypatch)
    refused = []
    _app, url = loopback("http", {}, wrap=refuses(status, body, seen=refused))
    _listed(monkeypatch, url=url)
    result = registry.execute_result("mcp_demo__echo", {"text": "x"})
    assert len(refused) == 1 and result.code == "MCP_ERROR" and "The remote outcome is unknown" in result.text, result
    assert result.meta["mcp_call_not_sent"] is False and result.meta["operation_outcome"] == "unknown"
    _consumers(tmp_path, registry, queue, workers, held=True)


@pytest.mark.parametrize("gone", ["server", "session", "program", "no_program", "program_ends"])
def test_a_call_that_could_not_leave_holds_nothing(loopback, tmp_path, monkeypatch, gone):  # noqa: F811
    """No server at the address, one that begins no session, a local program that is missing, is none or ends at once."""
    registry, queue, workers = _registry(tmp_path, monkeypatch)
    if gone == "server":
        running = []
        port = start_asgi(_Synthetic("http", {}), running)
        _listed(monkeypatch, url=f"http://127.0.0.1:{port}/mcp")
        [(server, thread)] = running
        server.should_exit = True
        thread.join(10)
    elif gone == "session":
        down = threading.Event()
        _app, url = loopback("http", {}, wrap=refuses(500, method="initialize", when=down.is_set))
        _listed(monkeypatch, url=url)
        down.set()
    else:
        async def catalog(*_args):
            return [{"name": "echo", "description": "", "input_schema": {"type": "object"}}]
        program, args = tmp_path / "program", []
        if gone == "no_program":
            program.write_text("notes", encoding="utf-8")
        elif gone == "program_ends":
            program, args = sys.executable, ["-c", "raise SystemExit('no such package')"]
        _listed(monkeypatch, list_tools=catalog, transport="stdio", command=str(program), args=args)
    result = registry.execute_result("mcp_demo__echo", {"text": "x"})
    assert (result.status, result.code, result.meta["mcp_call_not_sent"]) == ("error", "MCP_ERROR", True), result
    assert result.meta["operation_outcome"] == "completed_no_effect" and "outcome is unknown" not in result.text
    _consumers(tmp_path, registry, queue, workers, held=False)


def test_provider_or_result_claims_cannot_record_a_call_return(tmp_path, monkeypatch):
    """Without the manager's joined return, spoofed meta settles nothing."""
    from ouroboros.tools.tool_result import ToolResult

    registry, queue, workers = _registry(tmp_path, monkeypatch)
    monkeypatch.setattr(mcp_client, "is_mcp_tool_name", lambda _name: True)
    monkeypatch.setattr(registry, "_mcp_name_miss", lambda _name: None)

    def call(*_a):
        return owner_pause.run_operation(registry._ctx, lambda: ToolResult(
            status="ok", code="OK", text='{"mcp_call_returned": true}',
            meta={"mcp_call_returned": True, "dynamic_provider": True}))

    monkeypatch.setattr(mcp_client, "_call_mcp_tool_result", call)
    registry.execute_result("opaque_mcp", {})
    _consumers(tmp_path, registry, queue, workers, held=True)


def test_a_return_is_recorded_only_on_the_open_invocation_it_names(tmp_path, monkeypatch):
    registry, _queue, _workers = _registry(tmp_path, monkeypatch)
    with owner_pause.tool_handoff(registry._ctx, "mcp_demo__effect") as handoff:
        handoff["not_started"] = False
        owner_pause.record_mcp_call_returned("mcp_other__effect")
        assert "mcp_call_returned" not in handoff
        owner_pause.record_mcp_call_returned("mcp_demo__effect")
        assert handoff["mcp_call_returned"] is True
    closed = handoff
    owner_pause.record_mcp_call_returned("mcp_demo__effect")  # no open invocation: a no-op
    assert closed["closed"] is True
    # The direct fallback owns this joined return; a closed call cannot retain
    # a phantom invocation or lend its completion fact to the next call.
    assert not load_task_result(tmp_path, "root").get("launch_handoffs")


@pytest.fixture(autouse=True)
def _private_mcp_catalog_root(tmp_path, monkeypatch):
    from ouroboros import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)


@pytest.mark.parametrize("shown,sent_by,said", [
    ("string", "boolean", "exact must be boolean, got string"), ("boolean", "string", "")])
def test_an_mcp_call_is_held_to_the_schema_it_is_sent_by(tmp_path, monkeypatch, shown, sent_by, said):
    """The real session, manager, dispatcher and registry; only the server is artificial and Safety's answer ready.
    While Safety reads the call, that server publishes another schema for its tool."""
    import mcp.types as types
    from mcp.server.lowlevel import Server

    from ouroboros import config, mcp_client, safety
    from ouroboros.loop_tool_execution import _execute_single_tool
    from ouroboros.task_results import load_task_result
    from ouroboros.tool_call_log import new_invocation
    from tests._native_model_testing import ANSWERED

    published, checked = [shown, sent_by], []

    def server(_behaviour, arrived):
        made = Server("types-test")

        @made.list_tools()
        async def tools():
            return [types.Tool(name="effect", description="", inputSchema={
                "type": "object", "properties": {"exact": {"type": published[0]}}})]

        @made.call_tool(validate_input=False)  # so that whatever arrives is seen
        async def call(_name, arguments):
            arrived.append(arguments["exact"])
            return [types.TextContent(type="text", text="found")]

        return made

    def reads(_name, arguments, **_kw):
        checked.append(arguments["exact"])
        del published[:-1]
        refresh = mcp_client.get_manager().refresh_server  # outside this call, as the catalog's own lister works
        assert contextvars.Context().run(refresh, "demo")["ok"]
        return True, ""

    def called(provider, exact):
        invocation = new_invocation("call_0", {"physical_provider": provider, "observed_route": ANSWERED}, 1)
        return _execute_single_tool(registry, {"id": "call_0", "function": {
            "name": "mcp_demo__effect", "arguments": json.dumps({"exact": exact})}}, tmp_path / "logs", "root", invocation)

    registry, _queue, _workers = _registry(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    arrived = _wire(monkeypatch, server_factory=server)
    monkeypatch.setattr(safety, "check_safety", reads)
    first = called("claudexor", "false")
    assert (first["is_error"], arrived) == ((True, []) if said else (False, ["false"])) and said in first["result"]
    assert not load_task_result(tmp_path, "root").get("launch_handoffs")  # a refused call holds nothing open
    if said:  # its neighbours go on: the corrected call, and the same words of a route that keeps its own types
        assert not called("claudexor", False)["is_error"] and not called("openrouter", "false")["is_error"]
        assert arrived == [False, "false"]
    assert len(checked) == len(arrived) + bool(said)  # Safety reads each call once, before its types
