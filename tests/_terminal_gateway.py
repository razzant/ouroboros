"""Small loopback gateway for the interactive CLI tests. No core, supervisor or provider.

See CLIENT_CONTRACT §§5–8, 15. The double owns its synthetic rows and records wire input;
its replies do not establish anything about an actual core or worker.
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import re
import select
import socket
import subprocess
import threading
import time
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from tests._shared import suite_python


class Gateway:
    profile = "synthetic-terminal-profile"

    def __init__(self):
        self.projects = []
        self.history = {}
        self.older = {}  # room -> consecutive older pages
        self.history_limits = []
        self.tasks = {}
        self.state = {"works": [], "rooms": {}, "current_questions": []}
        self.frames = []
        self.requests = []
        self.uploads = []
        self.replies = {}  # (method, path) -> (status, payload[, headers]), or a scripted callable
        self.keep = True
        self.echo = True
        self.panic_receipt = {"type": "panic_accepted", "persisted": True}
        self.history_release = threading.Event()
        self.history_release.set()
        self.sockets = set()
        self.connects = 0
        self.disconnects = 0
        self._position = 0

    def row(self, room, text, *, store=True, role="assistant", **fields):
        self._position += 1
        row = {"chat_id": room, "role": role, "text": text, "ts": "2026-12-15T10:00:00Z",
               "history_id": f"chat:{self._position}", "history_position": {"source": "chat", "offset": self._position},
               "is_progress": False, "system_type": "", "task_id": "", **fields}
        if store:
            self.history.setdefault(room, []).append(row)
        return row

    @staticmethod
    def live(row):
        frame = {key: value for key, value in row.items() if key not in {"text", "history_id", "history_position"}}
        return {**frame, "type": "chat", "content": row["text"], "stored_history_id": row["history_id"]}

    def quiz(self, task, quiz_id, question, *, secret=False, publish=False):
        block = {"quiz_id": quiz_id, "question": question, "options": [] if secret else ["Use two columns", "Use three"],
                 "state": "open"}
        if secret:
            block["secret_request"] = {"plugin_name": "Example integration",
                                       "fields": [{"id": "token", "setting_key": "EXAMPLE_TOKEN"}]}
        self.tasks[task] = {"task_id": task, "question_rooms": {quiz_id: {"state": "known", "chat_id": 1}},
                            "owner_quiz": {quiz_id: block}}
        if publish:
            self.push({"type": "quiz", "chat_id": 1, "task_id": task, **block})
        else:
            self.row(1, question, task_id=task, msg_type="quiz", system_type="quiz",
                     quiz={key: value for key, value in block.items() if key != "question"})
        return block

    async def _http(self, request: Request):
        method, path, query = request.method, request.url.path, request.query_params
        body = None
        if path == "/api/chat/upload":
            async with request.form() as form:
                upload = form.get("file")
                if not isinstance(upload, UploadFile):
                    return JSONResponse({"ok": False, "error": "No valid file field"}, status_code=400)
                body = dict(name=upload.filename, data=await upload.read(), mime=upload.content_type)
                self.uploads.append(body)
        elif method == "POST":
            body = await request.json()
        self.requests.append((method, f"{path}?{query}" if query else path, body))
        if override := self.replies.get((method, path)):
            reply = override(body) if callable(override) else override
            status, result, *headers = await reply if inspect.isawaitable(reply) else reply
            return JSONResponse(result, status_code=status, headers=headers[0] if headers else None)
        if path == "/api/chat/history":
            # The explicit gate lets the keyboard reach a blocked history read without sleeping in a test.
            while not self.history_release.is_set():
                await asyncio.sleep(0.02)
            room = int(query["chat_id"])
            history = list(self.history.get(room, ()))
            after = f"after-{len(history)}"
            mode = query.get("mode")
            pages = self.older.get(room, ())
            page = 0
            if mode == "after":
                history = history[int(query["cursor"].removeprefix("after-")):]
            elif mode == "older":
                cursors = [f"older-{room}-{i}" for i in range(len(pages))]
                if query["cursor"] not in cursors:
                    return JSONResponse({"messages": [], "has_more": True, "error": "history_cursor_invalid"}, 400)
                page = cursors.index(query["cursor"])
                history = pages[page]
                page += 1
            more = mode != "after" and page < len(pages)
            limits = [] if mode == "older" else self.history_limits
            return JSONResponse({"messages": history, "profile_scope": self.profile,
                                 "window": {"truncated_by": limits}, "has_more": more,
                                 "next_cursor": f"older-{room}-{page}" if more else None,
                                 **({"after_cursor": after} if mode != "older" and not limits else {})})
        if path == "/api/health":
            return JSONResponse({"status": "ok", "abi_version": "test-abi", "boot": {"phase": "ready"}})
        if path == "/api/projects/page":
            if body != {"mode": "cli", "limit": 30} or len(self.projects) > 30:
                return JSONResponse({"error": "Script this search or next page in replies."}, 400)
            return JSONResponse({"projects": self.projects, "basis": "message", "next_key": None, "complete": True,
                                 "total": len(self.projects), "remaining": 0, "catalog_revision": None,
                                 "profile_scope": self.profile})
        if path == "/api/projects":
            rows = [row for row in self.projects if query.get("chat_id", str(row["chat_id"])) == str(row["chat_id"])]
            return JSONResponse({"projects": rows, "complete": True, "profile_scope": self.profile})
        if path == "/api/state":
            return JSONResponse(self.state)
        if path == "/api/chat/upload":
            return JSONResponse({"ok": True, "filename": "saved-upload.txt", "display_name": body["name"],
                                 "mime": body["mime"]})
        if method == "GET" and (task := request.path_params.get("task_id")) in self.tasks:
            return JSONResponse(self.tasks[task])
        return JSONResponse({"error": "No such synthetic route or unscripted effect"}, 404)

    async def _ws(self, ws: WebSocket):
        await ws.accept()
        self.sockets.add(ws)
        self.connects += 1
        try:
            await ws.send_json({"type": "connection_profile", "profile_scope": self.profile})
            while True:
                frame = json.loads(await ws.receive_text())
                self.frames.append(frame)
                if frame["type"] == "chat" and self.keep:
                    room, cmid = frame["chat_id"], frame["client_message_id"]
                    row = next((r for r in self.history.get(room, ()) if r.get("client_message_id") == cmid), None)
                    if row is None:
                        row = self.row(room, frame["content"], role="user", client_message_id=cmid,
                                       ingress_accepted=True, ingress_dispatched=True)
                    if self.echo:
                        await ws.send_json(self.live(row))
                elif frame["type"] == "command" and frame.get("cmd") == "/panic" and self.panic_receipt is not None:
                    await ws.send_json(self.panic_receipt)
        except WebSocketDisconnect:
            pass
        finally:
            self.sockets.discard(ws)
            self.disconnects += 1

    def __enter__(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._sock.getsockname()[1]}"
        routes = [Route(path, self._http, methods=[method]) for method, path in (
            ("GET", "/api/health"), ("GET", "/api/state"), ("GET", "/api/chat/history"),
            ("GET", "/api/projects"), ("POST", "/api/projects/page"),
            ("GET", "/api/tasks/{task_id}"), ("POST", "/api/tasks/{task_id}/{action}"),
            ("POST", "/api/decisions"), ("POST", "/api/decisions/secret"), ("POST", "/api/command"),
            ("POST", "/api/chat/upload"),
        )]
        app = Starlette(routes=[*routes, WebSocketRoute("/ws", self._ws)])
        self._server = uvicorn.Server(uvicorn.Config(app, log_level="warning", log_config=None, lifespan="off",
                                                    ws="websockets-sansio", timeout_graceful_shutdown=2))
        self._thread = threading.Thread(target=self._serve, name="terminal-gateway", daemon=True)
        self._thread.start()
        try:
            self.wait_for(lambda: self._server.started)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _serve(self):
        async def run():
            self.loop = asyncio.get_running_loop()
            await self._server.serve(sockets=[self._sock])

        asyncio.run(run())

    def __exit__(self, *_exc):
        self.history_release.set()
        self._server.should_exit = True
        self._thread.join(10)
        self._sock.close()
        assert not self._thread.is_alive(), "synthetic gateway did not finish"

    async def _broadcast(self, frame):
        for ws in list(self.sockets):
            if frame is None:
                await ws.close(code=1012)
            else:
                await ws.send_json(frame)

    def push(self, frame):
        asyncio.run_coroutine_threadsafe(self._broadcast(frame), self.loop).result(timeout=5)

    def drop(self):
        asyncio.run_coroutine_threadsafe(self._broadcast(None), self.loop).result(timeout=5)

    def wait_for(self, predicate, *, timeout=8):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if found := predicate():
                return found
            time.sleep(0.02)
        raise AssertionError(f"Synthetic gateway: missing event; requests={self.requests!r}; frames={self.frames!r}")


@contextlib.asynccontextmanager
async def editor(gateway, opening="Open another Project"):
    """Drive the real editor and session with piped keys, not another process or a real core."""
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from ouroboros.cli_interactive import _session
    from ouroboros.cli_interactive_wire import Gateway as Client

    chunks = []

    class Output(DummyOutput):
        def write_raw(self, data):
            chunks.append(data)

        write = write_raw

    async def shown(words, repeat=1, *, after=0):
        async def wait():
            while True:
                tape, start = "".join(chunks), after
                for _ in range(repeat):
                    found = tape.find(words, start)
                    if found < 0:
                        break
                    start = found + len(words)
                else:
                    return start
                await asyncio.sleep(0.01)

        try:
            return await asyncio.wait_for(wait(), 5)
        except asyncio.TimeoutError:
            raise AssertionError(f"Missing {words!r}: {''.join(chunks)!r}") from None

    with create_pipe_input() as keys, create_app_session(input=keys, output=Output()):
        running = asyncio.create_task(_session(Client(gateway.url), ""))
        try:
            await shown(opening)
            yield keys.send_text, shown
            if not running.done():
                keys.send_text("\x03/exit\r")
            assert await asyncio.wait_for(running, 5) == 0
        finally:
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)


def cli_environment(root: Path, url: str):
    from ouroboros.test_environment import isolated_environment

    env = isolated_environment(root, root / "repo", source=os.environ)
    env.update(OUROBOROS_URL=url, PYTHONPATH=str(Path(__file__).resolve().parents[1]), PYTHONUTF8="1",
               TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="0", NO_COLOR="1")
    return env


_CONTROL = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|[\x00-\x08\x0e-\x1f]")


class Pty:
    """Drive one real CLI child; raw holds VT bytes and text is scrollback without controls (not a screen emulator)."""

    def __init__(self, root: Path, url: str, *, cols=100, rows=30, bare=False, plain_term=None):
        self.env = cli_environment(root, url)
        self._answer_cpr = plain_term is None
        if plain_term is not None:
            self.env["TERM"] = plain_term
            self.env.pop("NO_COLOR", None)  # The client must choose plain output on its own.
        # The child's environment has no user site (isolated_environment). Under a commit gate the managed
        # packages are this session's user site, which sys.executable would not give it.
        self.argv = [suite_python(), "-m", "ouroboros.cli"]
        if not bare:
            self.argv += ["--url", url, "interactive"]
        self.cwd, self.cols, self.rows = root, cols, rows
        self.raw = bytearray()
        self._cursor_requests = 0

    def __enter__(self):
        import fcntl
        import struct
        import termios

        self.master, slave = os.openpty()
        try:
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", self.rows, self.cols, 0, 0))
            self.proc = subprocess.Popen(self.argv, stdin=slave, stdout=slave, stderr=slave,
                                         env=self.env, cwd=self.cwd)
        except BaseException:
            os.close(self.master)
            raise
        finally:
            os.close(slave)
        return self

    def __exit__(self, *_exc):
        try:
            if self.proc.poll() is None:
                self.proc.kill()  # The exact CLI child this fixture owns, not the server or a process group.
                self.proc.wait(timeout=5)
        finally:
            os.close(self.master)

    @property
    def text(self):
        return _CONTROL.sub("", self.raw.decode("utf-8", errors="replace")).replace("\r", "")

    def _pump(self, wait):
        if select.select([self.master], [], [], wait)[0]:
            with contextlib.suppress(OSError):  # some PTYs report EIO at slave close
                self.raw += os.read(self.master, 65536)
                if not self._answer_cpr:
                    return
                requests = self.raw.count(b"\x1b[6n")
                for _ in range(requests - self._cursor_requests):
                    # A PTY doesn't answer DSR on its own. Return a cursor position so the renderer
                    # can paint its bottom toolbar, without buffering any user input.
                    os.write(self.master, f"\x1b[{self.rows};1R".encode("ascii"))
                self._cursor_requests = requests

    def expect(self, pattern, *, after=0, timeout=8):
        deadline = time.monotonic() + timeout
        while True:
            if (found := re.search(pattern, self.text[after:])) is not None:
                return after + found.end()
            if time.monotonic() >= deadline:
                raise AssertionError(f"No {pattern!r} after {after}; terminal returned {self.proc.poll()}:\n{self.text[-2500:]}")
            self._pump(0.05)

    def send(self, text):
        import termios

        # The toolkit briefly restores cooked mode around out-of-band output. A person
        # types at the returned prompt; don't let fixture scheduling turn CR into LF.
        deadline = time.monotonic() + 5
        while termios.tcgetattr(self.master)[3] & (termios.ICANON | termios.ECHO):
            assert self.proc.poll() is None and time.monotonic() < deadline, "terminal input did not become ready"
            self._pump(0.02)
        os.write(self.master, text.encode("utf-8"))

    def wait(self, *, timeout=8):
        deadline = time.monotonic() + timeout
        while self.proc.poll() is None and time.monotonic() < deadline:
            self._pump(0.05)
        self._pump(0.05)
        assert self.proc.poll() is not None, f"Terminal did not detach:\n{self.text[-2500:]}"
        return self.proc.returncode
