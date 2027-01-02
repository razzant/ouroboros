"""A machine that is not there: ``--provider stub`` runs a case's whole path without a virtual machine.

It answers the official OSWorld guest protocol on loopback, keeps every file and command it receives under the
case folder, and executes nothing. What it proves is plumbing: task setup, the injected content that really
left the official code, the step loop, the trace, the judge. A result obtained on it is never a benchmark
result, and the launcher marks it so.

Like ``official_entry.py`` this module runs in the official code's interpreter.
"""

from __future__ import annotations

import base64
import email
import email.policy
import io
import json
import pathlib
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

RECORD = pathlib.Path(".")  # the case's folder for what the machine received; the entry sets it

_WINDOWS = {1: ("desktop.Desktop", "Stub desktop"), 2: ("files.Files", "Files")}
_LISTING = base64.b64encode("".join(
    f"0x{number:08x}  0 {100 + number} 0 0 1920 1080 {app} stub {title}\n" for number, (app, title) in _WINDOWS.items()
).encode()).decode("ascii")
_SWITCH = "wmctrl -i -a 0x"
_TREE = ('<desktop-frame xmlns:attr="https://accessibility.ubuntu.example.org/ns/attributes" '
         'name="main" attr:toolkit="stub"/>')
_KEYS = "[k for k in "


class StubMachine:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.shown: list[str] = []
        self.front = 1
        self._lock = threading.Lock()
        RECORD.mkdir(parents=True, exist_ok=True)

    def record(self, what: str, **facts: Any) -> None:
        with self._lock, (RECORD / "received.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": time.time(), "what": what, **facts}, ensure_ascii=False) + "\n")

    def upload(self, path: str, data: bytes) -> None:
        self.files[path] = data
        kept = f"{sum(1 for _ in RECORD.glob('*-*')) + 1:03d}-{pathlib.PurePosixPath(path).name}"
        (RECORD / kept).write_bytes(data)
        self.record("upload", path=path, kept=kept, size=len(data))
        self.shown.append(f"file {path}")

    def run(self, command: Any) -> dict[str, Any]:
        """The reply of a machine where every program succeeds and prints only what a caller must read."""
        self.record("execute", command=command)
        text = command[-1] if isinstance(command, list) and command else str(command)
        output, before = "", self._front()
        if "pyautogui.size()" in text:
            output = "1920 1080\n"
        elif "unsupported_keys" in text and _KEYS in text:
            output = '{"unsupported_keys": []}\n'
        elif "wmctrl -lpxG" in text:
            output = f"{_LISTING}\n__ACTIVE__\n{before}\n"
        elif "__FRONT_AFTER__" in text:
            if _SWITCH in text:
                self.front = int(text.split(_SWITCH)[1][:8], 16)
            output = f"\n__FRONT_BEFORE__{before}\n\n__FRONT_AFTER__{self._front()}\n"
            self.shown.append("input received")
        elif "pyautogui.position()" in text:
            output = "pos Point(x=0, y=0)\n"
        return {"status": "success", "output": output, "error": "", "returncode": 0}

    def _front(self) -> str:
        title = base64.b64encode(_WINDOWS[self.front][1].encode()).decode("ascii")
        return f"{self.front}|{100 + self.front}|b64:{title}"

    def screenshot(self) -> bytes:
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (1920, 1080), (32, 44, 68))
        draw = ImageDraw.Draw(image)
        for line, text in enumerate(["Stub desktop: no applications run here", *self.shown[-30:]]):
            draw.text((60, 60 + 28 * line), text[:180], fill=(235, 235, 235))
        out = io.BytesIO()
        image.save(out, "PNG")
        return out.getvalue()


def _form(content_type: str, body: bytes) -> dict[str, bytes]:
    if "multipart/form-data" not in content_type:
        import urllib.parse

        return {key: values[0].encode() for key, values in urllib.parse.parse_qs(body.decode()).items()}
    message = email.message_from_bytes(b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body,
                                       policy=email.policy.HTTP)
    return {str(part.get_param("name", header="content-disposition")): part.get_payload(decode=True) or b""
            for part in message.iter_parts()}


def _handler(machine: StubMachine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            pass

        def _reply(self, body: Any, kind: str = "application/json", status: int = 200) -> None:
            data = body if isinstance(body, bytes) else body.encode() if isinstance(body,
                                                                                    str) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            answers = {"/screenshot": lambda: self._reply(machine.screenshot(), "image/png"),
                       "/accessibility": lambda: self._reply({"AT": _TREE}),
                       "/platform": lambda: self._reply("Linux", "text/plain"),
                       "/terminal": lambda: self._reply({"output": "", "status": "success"})}
            answers.get(self.path, lambda: self._reply("not found", "text/plain", 404))()

        def do_POST(self) -> None:  # noqa: N802
            body = self._body()
            if self.path in ("/execute", "/setup/execute"):
                self._reply(machine.run(json.loads(body)["command"]))
            elif self.path == "/setup/upload":
                form = _form(self.headers.get("Content-Type") or "", body)
                machine.upload(form["file_path"].decode(), form["file_data"])
                self._reply("File Uploaded", "text/plain")
            elif self.path == "/file":
                path = _form(self.headers.get("Content-Type") or "", body)["file_path"].decode()
                known = machine.files.get(path)
                self._reply(known if known is not None else "File not found", "application/octet-stream",
                            200 if known is not None else 404)
            elif self.path == "/screen_size":
                self._reply({"width": 1920, "height": 1080})
            elif self.path in ("/start_recording", "/end_recording"):
                self._reply(b"", "video/mp4")
            elif self.path.startswith("/setup/"):
                asked = json.loads(body or b"{}")
                machine.record(self.path[len("/setup/"):], **asked)
                machine.shown.append(f"{self.path[len('/setup/'):]} {json.dumps(asked, ensure_ascii=False)}")
                self._reply("ok", "text/plain")
            else:
                self._reply("not found", "text/plain", 404)

        def _body(self) -> bytes:
            if self.headers.get("Content-Length"):
                return self.rfile.read(int(self.headers["Content-Length"]))
            chunks = []  # the official uploader streams its form in chunks
            while (self.headers.get("Transfer-Encoding") or "").lower() == "chunked":
                size = int(self.rfile.readline().split(b";")[0], 16)
                chunks.append(self.rfile.read(size))
                self.rfile.readline()
                if size == 0:
                    break
            return b"".join(chunks)

    return Handler


class StubProvider:
    """The official ``Provider`` interface over one loopback server per start."""

    def __init__(self) -> None:
        self._server: ThreadingHTTPServer | None = None

    def start_emulator(self, _path: str, _headless: bool, _os_type: str) -> None:
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(StubMachine()))
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, args=(0.1,), daemon=True).start()

    def get_ip_address(self, _path: str) -> str:
        port = self._server.server_address[1] if self._server else 0
        return f"127.0.0.1:{port}:{port}:{port}:{port}"

    def revert_to_snapshot(self, path: str, _snapshot: str) -> str:
        self.stop_emulator(path)
        return path

    def save_state(self, _path: str, _snapshot: str) -> None:
        raise NotImplementedError("a stub has no state to save")

    def stop_emulator(self, _path: str) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class _Manager:
    def get_vm_path(self, _os_type: str, _region: str) -> str:
        return "stub"


def manager_and_provider(_provider_name: str, _region: str) -> tuple[_Manager, StubProvider]:
    """In place of ``desktop_env.providers.create_vm_manager_and_provider``.

    There is no browser either, so opening tabs is recorded instead of driven through Chrome's debugging port."""
    import requests
    from desktop_env.controllers.setup import SetupController

    def open_tabs(controller: Any, urls_to_open: list[str]) -> None:
        requests.post(controller.http_server + "/setup/chrome_open_tabs", json={"urls": urls_to_open})

    SetupController._chrome_open_tabs_setup = open_tabs
    return _Manager(), StubProvider()


def received(folder: pathlib.Path) -> list[dict[str, Any]]:
    """What a finished stub case kept, for a check or a test."""
    path = pathlib.Path(folder) / "received.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
