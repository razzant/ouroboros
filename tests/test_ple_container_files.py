"""The PLE relay keeps accepted file mutations in order even across a worker disconnect."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from contextlib import asynccontextmanager, suppress
from urllib.parse import urlsplit

import httpx
import pytest

from devtools.benchmarks.ple import policy
from devtools.benchmarks.ple.vendor import taskbridge

PATH = "/app/notes.txt"
WAIT = 20


class Evaluator:
    """A synthetic task file and the evaluator's result frames. An unanswered write keeps its real request id."""

    def __init__(self, data, hold=None):
        self.data, self.hold = data, hold
        self.log, self.frames = [], asyncio.Queue()
        self.held, self.arrived = None, asyncio.Event()

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.frames.get()

    async def send(self, frame):
        msg = json.loads(frame)
        assert msg["path"] == PATH
        self.log.append(msg["type"] + ("+" if msg.get("append") else ""))
        if self.log[-1] == self.hold:
            self.held, self.hold = msg, None
            self.arrived.set()
        else:
            self.answer(msg)
        # Do not wait here: doing so would serialize *all* requests in the kit's send lock.

    def answer(self, msg):
        if msg["type"] == "read_file":
            result = {"content_b64": base64.b64encode(self.data).decode()}
        else:
            assert msg["type"] == "write_file"
            data = base64.b64decode(msg["content_b64"])
            self.data = self.data + data if msg["append"] else data
            result = {}
        self.frames.put_nowait(json.dumps({"type": "result", "id": msg["id"], "ok": True,
                                          "size": len(self.data), **result}))


@asynccontextmanager
async def trial(data=b"alpha\nbeta\n", hold=None):
    evaluator = Evaluator(data, hold)
    session = taskbridge.Session(evaluator, {"instruction": "fixture", "workdir": "/app"})
    second = asyncio.Event()

    class ObservedRelay(policy.Relay):
        paths = []

        async def _route(self, *args):
            self.paths.append(args[1])
            if evaluator.arrived.is_set() and not second.is_set():
                # The first worker is already blocked at its held write, so this request is the next worker's own
                # entry into the relay. Observe it *after* its handler has run to the first await that blocks.
                asyncio.get_running_loop().call_soon(second.set)
            return await super()._route(*args)

    reader = asyncio.create_task(session._read())
    try:
        async with ObservedRelay(session) as relay, httpx.AsyncClient(trust_env=False, timeout=WAIT) as client:
            yield evaluator, relay, client, second
    finally:
        reader.cancel()
        with suppress(asyncio.CancelledError):
            await reader


async def stdio_edit(relay, old, new):
    row = policy.mcp_servers(relay)[0]
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "TEMP", "TMP", "TMPDIR") if k in os.environ}
    proc = await asyncio.create_subprocess_exec(row["command"], *row["args"], env={**env, **row["env"]},
                                                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "edit_file", "arguments": {
        "path": PATH, "old_text": old, "new_text": new}}}
    try:
        out, _ = await proc.communicate(json.dumps(request).encode() + b"\n")
        assert proc.returncode == 0
        return json.loads(out)["result"]
    finally:
        if proc.returncode is None:
            proc.kill()  # this fixture's own subprocess only, if the test is interrupted
            await proc.wait()


def test_two_stdio_workers_editing_different_parts_keep_both_edits():
    async def run():
        async with trial(hold="write_file") as (ev, relay, _, second):
            a = asyncio.create_task(stdio_edit(relay, "alpha", "ALPHA"))
            await ev.arrived.wait()
            b = asyncio.create_task(stdio_edit(relay, "beta", "BETA"))
            await second.wait()
            assert ev.log == ["read_file", "write_file"]
            ev.answer(ev.held)
            for result in await asyncio.gather(a, b):
                assert result == {"isError": False, "content": [{"type": "text", "text": f"replaced 1 occurrence(s) in {PATH}"}]}
            assert ev.log == ["read_file", "write_file", "read_file", "write_file"]
            assert ev.data == b"ALPHA\nBETA\n"
            # Each worker went through the adapter's own single-request entry point, not a read and a write.
            assert relay.paths == [f"/{relay.token}/edit_file"] * 2

    asyncio.run(asyncio.wait_for(run(), WAIT))


@pytest.mark.parametrize("following", ["write_file", "edit_file"])
def test_disconnected_writer_finishes_before_the_next_mutation(monkeypatch, following):
    monkeypatch.setattr(taskbridge, "WRITE_CHUNK", 8)  # same kit chunk/ack loop, small ordinary file

    async def run():
        async with trial(hold="write_file+") as (ev, relay, client, second):
            url = urlsplit(relay.url)
            _, writer = await asyncio.open_connection(url.hostname, url.port)
            try:
                body = json.dumps({"path": PATH, "content_b64": base64.b64encode(b"abcdefghEND").decode()}).encode()
                writer.write(f"POST {url.path}/write_file HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
                await writer.drain()
                await ev.arrived.wait()  # first chunk applied, second accepted but unacknowledged
            finally:
                writer.close()
                await writer.wait_closed()
            fields = ({"content_b64": base64.b64encode(b"new").decode()} if following == "write_file"
                      else {"old_text": "END", "new_text": "end"})
            later = asyncio.create_task(client.post(relay.url + "/" + following, json={"path": PATH, **fields}))
            await second.wait()
            assert ev.log == ["write_file", "write_file+"]
            ev.answer(ev.held)
            reply = (await later).json()
            assert reply == ({"ok": True, "size": 3} if following == "write_file" else {"ok": True, "replaced": 1})
            assert ev.data == (b"new" if following == "write_file" else b"abcdefghend")

    asyncio.run(asyncio.wait_for(run(), WAIT))


def test_ambiguous_edit_requires_replace_all_and_retains_utf8_bytes():
    async def run():
        async with trial("one, one\n".encode()) as (ev, relay, client, _):
            args = {"path": PATH, "old_text": "one", "new_text": "один"}
            url = relay.url + "/edit_file"
            assert not (await client.post(url, json=args)).json()["ok"]
            assert ev.data == b"one, one\n"
            assert (await client.post(url, json={**args, "replace_all": True})).json() == {"ok": True, "replaced": 2}
            assert ev.data == "один, один\n".encode()

    asyncio.run(asyncio.wait_for(run(), WAIT))
