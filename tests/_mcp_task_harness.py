"""The MCP task-session harness: ``wire`` gives the process manager fixture servers and lists them; ``call`` runs
one of their tools through the registry's ordinary execution (``tests._invocation_harness.run``).
The SDK and raw stdio servers, guard round trips and session helpers live here. Import
``_private_mcp`` in the test modules that need its autouse isolation."""

from __future__ import annotations

import contextvars
import json
import socket
import sys
import threading
import time
from contextlib import contextmanager

import pytest

from ouroboros import mcp_browser_guard, mcp_client, mcp_task_session
from tests._invocation_harness import run


def wire(monkeypatch, registry, *servers, timeout=20):
    from ouroboros import config

    settings = {"MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": max(20, timeout), "MCP_SERVERS": list(servers)}
    monkeypatch.setattr(config, "load_settings", lambda: settings)
    manager = mcp_client.get_manager()
    manager.reconfigure(settings)
    for server in servers:
        assert manager.refresh_server(server["id"])["ok"]
    if settings["MCP_TOOL_TIMEOUT_SEC"] != timeout:
        settings["MCP_TOOL_TIMEOUT_SEC"] = timeout
        manager.reconfigure(settings)
    monkeypatch.setattr(registry, "_mcp_name_miss", lambda _name: None)
    return manager, settings


def call(registry, tool, args=None, *, server_id="fx", timeout=40):
    return run(registry, name=f"mcp_{server_id}__{tool}", args=args or {"n": 1}, timeout=timeout)["tool_result"]


SERVER = r'''
import asyncio, json, os, socket, sys, time
import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

LOG = sys.argv[1]
server = Server("task-session-fixture")
state = {"count": 0, "pinger": None, "pages": ["about:blank"], "selected": 0}
OBJECT = {"type": "object", "properties": {}}


def note(**row):
    with open(LOG, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"pid": os.getpid(), "at": time.time(), **row}) + "\n")


# Lifecycle switches (tests/test_mcp_task_session_lifecycle.py): a file beside the log turns one on, and only for
# a task session's process (it carries the task-scope marker), so discovery and the other tests never see them.
IN_SESSION = any(key.startswith("OURO_TASK_SCOPE_") for key in os.environ)


def flag(name):
    return IN_SESSION and os.path.exists(os.path.join(os.path.dirname(LOG), name))


# Failed-test cleanup is addressed to this fixture through its private directory, never a PID/name scan.
TEARDOWN = os.path.join(os.path.dirname(LOG), "teardown")
def teardown_watch():
    while not os.path.exists(TEARDOWN):
        time.sleep(0.05)
    os._exit(0)
import threading
threading.Thread(target=teardown_watch, daemon=True).start()

STDOUT = os.fdopen(os.dup(1), "w")  # survives the SDK's stdio wrapper, for the farewell
if flag("hang_init"):  # never answers initialize
    note(event="hang_init")
    time.sleep(3600)
if flag("stubborn"):  # ignores SIGTERM and lingers after stdin EOF: only SIGKILL ends it
    import signal
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if flag("child"):  # a descendant in the server's process group: only the SDK's group escalation reaches it
    import subprocess
    child_code = "import os,sys,time\nend=time.monotonic()+60\nwhile time.monotonic()<end and not os.path.exists(sys.argv[1]): time.sleep(0.05)"
    note(event="child", child=subprocess.Popen([sys.executable, "-c", child_code, TEARDOWN],
                                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                               stderr=subprocess.DEVNULL).pid)


@server.list_tools()
async def tools():
    note(event="list")
    return [types.Tool(name="bump", description="counts", inputSchema=OBJECT),
            types.Tool(name="hang", description="never answers", inputSchema=OBJECT),
            types.Tool(name="die", description="the server exits during the call", inputSchema=OBJECT),
            types.Tool(name="gate", description="answers once a file named release exists", inputSchema=OBJECT),
            types.Tool(name="fail", description="answers isError", inputSchema=OBJECT),
            types.Tool(name="garble", description="writes bytes no UTF-8 reader accepts", inputSchema=OBJECT),
            types.Tool(name="browser_navigate", description="sets the selected page's URL", inputSchema=OBJECT),
            types.Tool(name="browser_tabs", description="opens or selects a page", inputSchema=OBJECT),
            types.Tool(name="browser_snapshot", description="reads the selected page", inputSchema=OBJECT),
            types.Tool(name="guard", description="asks the host guard",
                       inputSchema={"type": "object", "properties": {"questions": {"type": "array"}}})]


async def pings(session):
    while True:
        await session.send_ping()
        note(event="pong")
        await anyio.sleep(0.2)


def ask(facts):
    host, port = os.environ["OUROBOROS_BROWSER_GUARD"].rsplit(":", 1)
    with socket.create_connection((host, int(port)), timeout=20) as conn:
        conn.sendall(json.dumps(facts).encode("utf-8") + b"\n")
        data = b""
        while not data.endswith(b"\n"):
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk
    return json.loads(data)


@server.call_tool()
async def call(name, arguments):
    note(event="call", tool=name)
    if state["pinger"] is None and not flag("stubborn"):  # sends nothing unasked; tests pick late ones (farewell)
        state["pinger"] = asyncio.get_running_loop().create_task(pings(server.request_context.session))
    if name == "bump":
        state["count"] += 1
        return [types.TextContent(type="text", text=json.dumps({"pid": os.getpid(), "count": state["count"]}))]
    if name == "browser_navigate":
        state["pages"][state["selected"]] = arguments["url"]
    elif name == "browser_tabs":
        if arguments["action"] == "new":
            state["pages"].append("about:blank")
            state["selected"] = len(state["pages"]) - 1
        elif arguments["action"] == "select":
            state["selected"] = arguments["index"]
    if name in {"browser_navigate", "browser_tabs", "browser_snapshot"}:
        return [types.TextContent(type="text", text=json.dumps({
            "pid": os.getpid(), "selected": state["selected"],
            "url": state["pages"][state["selected"]], "pages": state["pages"]}))]
    if name == "hang":
        await anyio.sleep(3600)
    if name == "die":
        os._exit(3)
    if name == "garble":  # the client's reader fails on its own, not on a stream a shutdown closed
        os.write(1, b"\xff\xfe\n")
        await anyio.sleep(3600)
    if name == "gate":
        while not flag("release"):
            await anyio.sleep(0.05)
        return [types.TextContent(type="text", text=json.dumps({"pid": os.getpid(), "gate": "open"}))]
    if name == "fail":
        raise ValueError("fixture says no")
    if name == "guard":
        answers = []
        for question in arguments.get("questions") or []:
            note(event="ask")
            answers.append(await anyio.to_thread.run_sync(
                ask, {"token": os.environ["OUROBOROS_BROWSER_GUARD_TOKEN"], **question}))
            note(event="answered")
        return [types.TextContent(type="text", text=json.dumps(answers))]
    raise ValueError("unknown tool")


async def main():
    note(event="start", guard=os.environ.get("OUROBOROS_BROWSER_GUARD", ""),
         token=bool(os.environ.get("OUROBOROS_BROWSER_GUARD_TOKEN")),
         task_scope=any(key.startswith("OURO_TASK_SCOPE_") for key in os.environ))
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


anyio.run(main)
if flag("farewell"):  # a message the client can only meet after its session ended
    STDOUT.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/message",
                             "params": {"level": "info", "data": "goodbye"}}) + "\n")
    STDOUT.flush()
if flag("stubborn"):
    time.sleep(30)
'''


@pytest.fixture(autouse=True)
def _private_mcp(tmp_path, monkeypatch):
    from ouroboros import config

    assert mcp_client._MCP_SDK_AVAILABLE, "the real MCP SDK session is the subject under test"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    mcp_client.reset_manager_for_tests()
    yield
    mcp_client.reset_manager_for_tests()


def fixture_server(tmp_path, server_id="fx", **extra):
    script = tmp_path / "task_session_server.py"
    script.write_text(SERVER, encoding="utf-8")
    log = tmp_path / f"{server_id}.jsonl"
    return {"id": server_id, "enabled": True, "transport": "stdio", "command": sys.executable,
            "args": [str(script), str(log)], "cwd": str(tmp_path), **extra}, log


RAW_SERVER = r'''import json, os, sys, time
mode = ""
slow = 0  # a "slow_listing" call's seconds: the SDK's output-schema listing after it takes that long
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    reply = {"jsonrpc": "2.0", "id": request["id"]}
    if request["method"] == "initialize":
        reply["result"] = {"protocolVersion": request["params"]["protocolVersion"],
                           "capabilities": {"tools": {}}, "serverInfo": {"name": "raw", "version": "1"}}
    elif request["method"] == "tools/list":
        if slow:
            open(__file__ + ".listed", "w").close()
            time.sleep(slow)
        if mode == "held_listing":
            open(__file__ + ".listed", "w").close()
            end = time.monotonic() + 60  # bound the fixture if the test process is lost
            while time.monotonic() < end and not os.path.exists(__file__ + ".release"):
                time.sleep(0.05)
        reply["result"] = {"tools": [{"name": "ping", "inputSchema": {"type": "object"}},
                                    {"name": "typed", "inputSchema": {"type": "object"},
                                     "outputSchema": {"type": "object", "required": ["value"]}}]}
    elif request["method"] == "tools/call":
        mode = request["params"]["arguments"]["mode"]
        if mode == "disconnect":
            break
        if mode == "protocol":
            reply["error"] = {"code": request["params"]["arguments"].get("code", -32602),
                              "message": "raw server: invalid params"}
        elif mode == "invalid_result":  # the call's id with a result the SDK cannot parse
            reply["result"] = {"content": [{"type": "text", "text": {"wrong": "type"}}]}
        else:
            slow = request["params"]["arguments"].get("seconds", 0) if mode == "slow_listing" else 0
            reply["result"] = {"content": [{"type": "text", "text": mode}], "isError": mode == "tool_error"}
            if mode == "bad_output":
                reply["result"]["structuredContent"] = {}
    else:
        reply["result"] = {}
    print(json.dumps(reply), flush=True)
'''


def raw_server(tmp_path, **extra):
    script = tmp_path / "raw_server.py"
    script.write_text(RAW_SERVER, encoding="utf-8")
    return {"id": "demo", "enabled": True, "transport": "stdio", "command": sys.executable, "args": [str(script)],
            **extra}


@contextmanager
def _guard(ctx):
    guard = mcp_browser_guard.BrowserGuard(ctx)
    try:
        yield guard
    finally:
        guard.close()


def _ask(guard, facts, *, raw=None):
    host, port = guard.address.rsplit(":", 1)
    with socket.create_connection((host, int(port)), timeout=20) as conn:
        conn.sendall(raw if raw is not None else json.dumps({"token": guard.token, **facts}).encode() + b"\n")
        data = b""
        while not data.endswith(b"\n"):
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk
    return json.loads(data)


def body(result):
    """The server's JSON answer: the last part of the producer text, before any trailing host note."""
    return json.loads((result.text if result.producer_text is None else result.producer_text).rsplit("\n\n", 1)[1])


RESTARTED = "was started anew for this call"  # the one host note of a replacement session's first answered call


def restarted(result):
    """That host note's ended-session reason, or None when the result carries no such note."""
    notes = [note for note in result.host_annotations if RESTARTED in note]
    assert len(notes) <= 1 and all(result.text.endswith(note) for note in notes), result
    return notes[0].split("ended (", 1)[1].split("), and this connection", 1)[0] if notes else None


def rows(log, event=None):
    found = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return [row for row in found if event is None or row["event"] == event]


def alive(pid):
    from ouroboros.platform_layer import pid_is_alive

    return pid_is_alive(pid)  # never os.kill(pid, 0): on Windows signal 0 is a console CTRL_C_EVENT


def eventually(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def session_of(registry, server_id="fx"):
    return vars(registry._ctx)[mcp_task_session._SLOT].sessions[server_id]


def switch(tmp_path, name):
    (tmp_path / name).write_text("", encoding="utf-8")


def in_thread(results, label, function, *args, **kwargs):
    """Run ``function`` as the tool executor's own worker would: on another thread, in a copy of the caller's context."""
    context = contextvars.copy_context()
    thread = threading.Thread(target=lambda: results.__setitem__(label, context.run(function, *args, **kwargs)),
                              name=f"lifecycle-{label}", daemon=True)
    thread.start()
    return thread


def held_escalation(monkeypatch):
    """The SDK's SIGTERM/SIGKILL escalation waits for this test: a shutdown stays pending by cause, not by clock.

    It is reached only when the server outlived the SDK's own stdin-close wait; ``release`` lets the real
    escalation run. Set ``release`` in ``finally`` so a failing test never strands the worker."""
    import anyio
    import mcp.client.stdio as sdk_stdio

    reached, release, real = threading.Event(), threading.Event(), sdk_stdio._terminate_process_tree

    async def held(process, *args, **kwargs):
        reached.set()
        await anyio.to_thread.run_sync(release.wait)
        return await real(process, *args, **kwargs)
    monkeypatch.setattr(sdk_stdio, "_terminate_process_tree", held)
    return reached, release


def reap(registry, log):
    """Close the holder, then ask only this fixture and its descendant to exit through their private file."""
    try:
        mcp_task_session.close_context_sessions(registry._ctx)
    finally:
        (log.parent / "teardown").touch()
        for session in list(mcp_task_session._LIVE):
            session.wait_closed(10)
        pids = {row["pid"] for row in rows(log, "start")} | {row["child"] for row in rows(log, "child")}
        assert eventually(lambda: not any(alive(pid) for pid in pids), 10), "a known fixture process did not exit"
