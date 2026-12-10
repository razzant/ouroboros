"""A task application's embedded binary resource reaches the task folder as exactly its returned bytes."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
from contextlib import asynccontextmanager, suppress

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.server.fastmcp import Context, FastMCP
from mcp.types import BlobResourceContents, EmbeddedResource, TextContent

from devtools.benchmarks.ple import policy
from devtools.benchmarks.ple.vendor import taskbridge

APP_URL = "http://127.0.0.1:8000/mcp"  # the application inside the task container; reached in process, never dialled
DATA = bytes(range(256)) * 10  # ordinary synthetic bytes: every byte value, CR and LF included
BLOB = base64.b64encode(DATA).decode()
NOTE = f"[PLE relay] The embedded resource above ({len(DATA)} bytes, sha256 {hashlib.sha256(DATA).hexdigest()})"
WAIT = 20
NAME = re.compile(r"/app/mcp-attachments/cad-[0-9a-f]{32}\.step")  # a name of the trial's own, never a counted one


def application(json_response: bool) -> FastMCP:
    app = FastMCP("cad", stateless_http=True, json_response=json_response)

    @app.tool(structured_output=False)
    async def export(ctx: Context):
        await ctx.info("exporting")  # its own event before the result in an event-stream reply
        return [TextContent(type="text", text="exported"), EmbeddedResource(type="resource", resource=(
            BlobResourceContents(uri="file:///srv/cad/out/bracket.step", mimeType="model/step", blob=BLOB)))]

    @app.tool(structured_output=False)
    def status():
        return "ready — 準備完了"

    return app


class Evaluator:
    """The evaluator's side of a trial: ``root`` is the task folder /app, and ``http`` reaches the application."""

    def __init__(self, root, app, refuse_writes, fail_reads=False):
        self.root, self.app, self.refuse_writes, self.fail_reads = root, app, refuse_writes, fail_reads
        self.log, self.replies, self.frames, self.pending = [], {}, asyncio.Queue(), set()

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.frames.get()

    async def send(self, frame):
        task = asyncio.create_task(self.answer(json.loads(frame)))  # never hold the kit's send lock
        self.pending.add(task)
        task.add_done_callback(self.pending.discard)

    async def answer(self, msg):
        result = {"ok": True}
        if msg["type"] == "http":
            body = base64.b64decode(msg["body_b64"])
            method = json.loads(body).get("method") if body else None
            self.log.append(("http", method))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app)) as client:
                reply = await client.request(msg["method"], msg["url"], headers=msg["headers"], content=body)
            self.replies[method] = reply.content
            result.update(status=reply.status_code, headers=dict(reply.headers),
                          body_b64=base64.b64encode(reply.content).decode())
        else:
            assert msg["path"].startswith("/app/") and ".." not in msg["path"]
            self.log.append((msg["type"] + ("+" if msg.get("append") else ""), msg["path"]))
            local = self.root / msg["path"][len("/app/"):]
            if msg["type"] == "read_file" and self.fail_reads:
                result = {"ok": False, "error": "the read failed"}  # what an evaluator fault looks like to the relay
            elif msg["type"] == "read_file":
                result = ({"ok": True, "content_b64": base64.b64encode(local.read_bytes()).decode(),
                           "size": local.stat().st_size} if local.is_file() else
                          {"ok": False, "error": f"{msg['path']} is not a regular file"})
            elif self.refuse_writes:
                result = {"ok": False, "error": "read-only file system"}
            else:
                local.parent.mkdir(parents=True, exist_ok=True)
                with local.open("ab" if msg["append"] else "wb") as out:
                    out.write(base64.b64decode(msg["content_b64"]))
                result["size"] = local.stat().st_size
        self.frames.put_nowait(json.dumps({"type": "result", "id": msg["id"], **result}))


class RecordedRelay(policy.Relay):
    """The PLE relay, keeping what it answered each MCP request with."""

    def __init__(self, session):
        super().__init__(session)
        self.answered = {}

    async def _mcp(self, method, rest, query, headers, body):
        answer = await super()._mcp(method, rest, query, headers, body)
        self.answered[json.loads(body).get("method") if body else None] = answer[2]
        return answer


@asynccontextmanager
async def trial(root, *, json_response=False, refuse_writes=False, fail_reads=False):
    app = application(json_response)
    evaluator = Evaluator(root, app.streamable_http_app(), refuse_writes, fail_reads)
    session = taskbridge.Session(evaluator, {"instruction": "fixture", "workdir": "/app",
                                             "mcp_servers": [{"name": "cad", "url": APP_URL}]})
    reader = asyncio.create_task(session._read())
    try:
        async with app.session_manager.run(), RecordedRelay(session) as relay:
            yield evaluator, relay
    finally:
        reader.cancel()
        with suppress(asyncio.CancelledError):
            await reader


async def call(relay, tool):
    """The runtime's own client path: the MCP SDK's streamable HTTP client and session, through the relay."""
    def direct(headers=None, timeout=None, auth=None):
        return httpx.AsyncClient(headers=headers, timeout=timeout, auth=auth, trust_env=False)

    async with streamablehttp_client(relay.mcp_url("cad"), httpx_client_factory=direct) as (read, write, _):
        async with ClientSession(read, write) as client:
            await client.initialize()
            return await client.call_tool(tool, {})


def _copied_to(note: str) -> str:
    """The container path a successful copy note names; it has to be a name of the trial's own."""
    prefix = f"{NOTE} is copied exactly into the task container: "
    assert note.startswith(prefix)
    copy = note[len(prefix):]
    assert NAME.fullmatch(copy), copy
    return copy


@pytest.mark.parametrize("json_response", [False, True], ids=["event-stream", "json"])
def test_embedded_blob_is_copied_exactly_to_a_name_of_the_trial(tmp_path, monkeypatch, json_response):
    monkeypatch.setattr(taskbridge, "WRITE_CHUNK", 1000)  # the kit's own chunk and acknowledgement loop, small file
    taken = tmp_path / "mcp-attachments" / "cad-1.step"
    taken.parent.mkdir()
    taken.write_bytes(b"the task's own file")

    async def run():
        async with trial(tmp_path, json_response=json_response) as (ev, relay):
            result = await call(relay, "export")
        assert not result.isError and [part.type for part in result.content] == ["text", "resource", "text"]
        assert result.content[0].text == "exported"
        resource = result.content[1].resource
        assert (str(resource.uri), resource.mimeType, resource.blob) == ("file:///srv/cad/out/bracket.step",
                                                                          "model/step", BLOB)
        copy = _copied_to(result.content[2].text)
        assert (tmp_path / copy[len("/app/"):]).read_bytes() == DATA
        assert taken.read_bytes() == b"the task's own file"
        assert [row for row in ev.log if row[0] != "http"] == [  # no read chose the name
            ("write_file", copy), ("write_file+", copy), ("write_file+", copy)]
        assert [method for kind, method in ev.log if kind == "http"].count("tools/call") == 1
        for method in ("initialize", "notifications/initialized", "tools/list"):
            assert relay.answered[method] == ev.replies[method]
        if not json_response:  # the log event stays byte for byte; only the result's event is rewritten
            log_event = ev.replies["tools/call"].split(b"\r\n\r\n")[0] + b"\r\n\r\n"
            assert b"notifications/message" in log_event
            assert relay.answered["tools/call"].startswith(log_event)

    asyncio.run(asyncio.wait_for(run(), WAIT))


@pytest.mark.parametrize("json_response", [False, True], ids=["event-stream", "json"])
def test_a_result_without_a_blob_passes_byte_for_byte(tmp_path, json_response):
    async def run():
        async with trial(tmp_path, json_response=json_response) as (ev, relay):
            result = await call(relay, "status")
        assert not result.isError and result.content == [TextContent(type="text", text="ready — 準備完了")]
        assert relay.answered == ev.replies and "tools/call" in ev.replies
        assert {kind for kind, _ in ev.log} == {"http"} and not any(tmp_path.iterdir())

    asyncio.run(asyncio.wait_for(run(), WAIT))


def test_a_refused_copy_is_named_and_the_completed_call_is_not_repeated(tmp_path):
    async def run():
        async with trial(tmp_path, refuse_writes=True) as (ev, relay):
            result = await call(relay, "export")
        assert not result.isError and [part.type for part in result.content] == ["text", "resource", "text"]
        note = result.content[2].text
        head = f"{NOTE} was not copied into the task container (task-side write not confirmed); "
        tail = " may hold an incomplete copy. The call itself completed: do not repeat it to obtain a copy."
        assert note.startswith(head) and note.endswith(tail) and NAME.fullmatch(note[len(head):-len(tail)])
        assert [method for kind, method in ev.log if kind == "http"].count("tools/call") == 1
        assert not any(tmp_path.iterdir())

    asyncio.run(asyncio.wait_for(run(), WAIT))


def test_a_failed_read_cannot_choose_a_name_that_holds_a_file(tmp_path, monkeypatch):
    """An evaluator that fails every read must not lead the relay to write over the task's own file."""
    monkeypatch.setattr(taskbridge, "WRITE_CHUNK", 1000)
    taken = tmp_path / "mcp-attachments" / "cad-1.step"
    taken.parent.mkdir()
    taken.write_bytes(b"the task's own file")

    async def run():
        async with trial(tmp_path, fail_reads=True) as (ev, relay):
            result = await call(relay, "export")
        assert not result.isError and [part.type for part in result.content] == ["text", "resource", "text"]
        assert taken.read_bytes() == b"the task's own file"  # the failed read must not have selected it
        copy = _copied_to(result.content[2].text)
        assert (tmp_path / copy[len("/app/"):]).read_bytes() == DATA
        assert [kind for kind, _ in ev.log if kind != "http"] == ["write_file", "write_file+", "write_file+"]

    asyncio.run(asyncio.wait_for(run(), WAIT))
