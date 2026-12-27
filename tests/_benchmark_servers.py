"""HTTP and process stand-ins for the benchmark adapters' server checks."""
from __future__ import annotations

import contextlib
import json
import os
import pathlib
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from devtools.benchmarks.common import run_profile as rp
from ouroboros.server_process import record_service_binding

MODEL = "openrouter::vendor/model-1"


def committed_template(tmp_path, monkeypatch, name):
    """A disposable HEAD so the tests also work while editing the real templates."""
    relative = pathlib.Path(name) / "settings_base.json"
    source = tmp_path / "devtools/benchmarks" / relative
    source.parent.mkdir(parents=True)
    source.write_bytes((pathlib.Path(rp.__file__).resolve().parents[1] / relative).read_bytes())
    for args in (["init", "-q"], ["add", "devtools"],
                 ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "seed"]):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    monkeypatch.setattr(rp, "__file__", str(tmp_path / "devtools/benchmarks/common/run_profile.py"))
    return source


@contextlib.contextmanager
def stub_server(routes: dict, *, redirect_to: str = ""):
    """A loopback HTTP server; ``routes`` maps a path to its JSON. Yields (address, requests seen)."""
    seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen.append(self.path)
            body = json.dumps(routes.get(self.path, {"error": "synthetic-secret"})).encode()
            self.send_response(302 if redirect_to else 200 if self.path in routes else 404)
            if redirect_to:
                self.send_header("Location", redirect_to + self.path)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def state_of(settings: dict) -> dict:
    """``/api/state`` of a ready server whose process runs on ``settings``."""
    return {"supervisor_ready": True, "workers_total": 1, "runtime_mode": settings["OUROBOROS_RUNTIME_MODE"],
            "context_mode": settings["OUROBOROS_CONTEXT_MODE"]}


def _serving(document: dict, **changes) -> dict:
    view = {**rp.expected_view(document), **changes}
    return {"/api/health": {"status": "ok", "runtime_version": "7.14.8-alpha.0"},
            "/api/state": state_of(view),
            "/api/settings": {k: v for k, v in view.items() if v is not ...}}


class OwnServer:
    """``IsolatedServer``'s surface over a loopback stub that serves the settings file it was given."""

    started: list["OwnServer"] = []
    served: dict = {}

    def __init__(self, clone, data_root, settings_path, *, settings_authoritative_env, stdio_path) -> None:
        self.data_root, self.settings_path, self.strict = data_root, settings_path, settings_authoritative_env
        self.document = json.loads(settings_path.read_text(encoding="utf-8"))
        self.attestation, self.stopped = {"ok": True, "runtime_version": "7.14.8"}, 0

    def start(self, ready_timeout):
        self._stub = stub_server(_serving(self.document, **self.served))
        self.base_url, self.seen = self._stub.__enter__()
        # The proof a real server publishes about itself, so the client side checks it for real.
        record_service_binding(self.data_root, "main", "127.0.0.1", int(self.base_url.rsplit(":", 1)[1]), pid=os.getpid())
        self.started.append(self)

    def stop(self):
        self.stopped += 1
        self._stub.__exit__(None, None, None)
        return []
