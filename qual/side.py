#!/usr/bin/env python3
"""One side of the Windows↔Linux qualification pair: a keyless Ouroboros server plus its stub model.

Runs on the Windows runner (``--role windows``) and inside the Linux QEMU guest (``--role linux``)
from a checkout of the branch under test. It reuses the repository's own keyless E2E stand
(``tests/system_e2e/harness.py``: ``ScriptedStubModel``, ``keyless_settings``, ``start_server``),
so the server, its letters door, its peer links and its SSH holder are the product's code paths;
only the model is scripted.

A small control API lets ``coordinator.py`` drive the scenario. It is TEST HARNESS ONLY:
- it binds 127.0.0.1 on Windows; in the guest it binds the guest interface that QEMU forwards
  to the runner's 127.0.0.1 only (``hostfwd=tcp:127.0.0.1:...``), never a public address;
- it carries synthetic data only and holds no credential;
- the product's channel never uses it (scenario 4 checks the product ports, not this one).

Endpoints (JSON in, JSON out):
  GET  /info                   data_dir, base_url, door facts, ssh pids, model-call count
  POST /api {method,path,payload,status}   the side's own owner API (status=true returns status+body)
  POST /script {name,args,repeat}          set the stub's script from qual/scripts.py (index reset)
  POST /submit {description}   start a root task, returns task_id once RUNNING
  POST /wait {task_id,timeout} wait for the terminal row and the durable result
  GET  /calls?since=N          model-call transcript texts after index N
  POST /write {relpath,text}   write a synthetic file under the side's data dir
  POST /stop, POST /start      stop / start the server process tree (same data dir)
  POST /door_probe {...}       raw HTTP through a channel socket/port with chosen headers (scenario 4)
  POST /quit                   stop everything and exit
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import socket
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = pathlib.Path(__file__).resolve().parent


class Side:
    def __init__(self, repo: pathlib.Path, root: pathlib.Path, role: str) -> None:
        sys.path.insert(0, str(repo))
        sys.path.insert(0, str(HERE))
        os.environ.setdefault("OUROBOROS_E2E_DEEP", "mock")
        from tests.system_e2e import harness  # noqa: E402 - the checkout under test

        import scripts  # noqa: E402

        self.h, self.scripts = harness, scripts
        self.repo, self.root, self.role = repo, root, role
        self.lock = threading.Lock()
        self.stub = harness.ScriptedStubModel()
        self.stub.__enter__()
        self.settings = harness.keyless_settings(self.stub, OUROBOROS_MAX_WORKERS=4)
        self.server = None
        self.start()

    # -- lifecycle -------------------------------------------------------------------------
    def start(self) -> dict:
        with self.lock:
            if self.server is None:
                self.server = self.h.start_server(self.repo, self.root, dict(self.settings), ready_timeout=600)
                if self.role == "linux":
                    self._install_remote_cli_wrapper()
            return {"base_url": self.server.base_url}

    def stop(self) -> dict:
        with self.lock:
            server, self.server = self.server, None
        leftovers = server.stop() if server is not None else []
        return {"stopped": server is not None, "leftovers": [str(x) for x in (leftovers or [])]}

    def _install_remote_cli_wrapper(self) -> None:
        """The Windows opener runs ``ouroboros link …`` here over SSH; PATH's first ``ouroboros`` must reach
        THIS server's data dir (``_remote_cli_cmd`` prefers ``$HOME/.local/bin``)."""
        bin_dir = pathlib.Path.home() / ".local" / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        wrapper = bin_dir / "ouroboros"
        exe = pathlib.Path(sys.executable).parent / "ouroboros"
        target = f'"{exe}"' if exe.exists() else f'"{sys.executable}" -m ouroboros.cli'
        wrapper.write_text("#!/bin/sh\n"
                           f'export OUROBOROS_DATA_DIR="{self.server.data_root}"\n'
                           f'cd "{self.repo}" && exec {target} "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)

    # -- facts ------------------------------------------------------------------------------
    def info(self) -> dict:
        from ouroboros import peer_channel

        server = self.server
        out = {"role": self.role, "up": server is not None, "calls": len(self.stub.calls), "pid": os.getpid()}
        if server is None:
            return out
        data = server.data_root
        out.update(base_url=server.base_url, data_dir=str(data), server_pid=getattr(server.proc, "pid", None))
        try:
            out["door_dir"] = str(peer_channel.resolve_door_dir(data))
        except Exception as exc:  # facts only; never fails /info
            out["door_dir"] = f"unreadable: {exc}"
        peer_dir = data / "state" / "peer"
        out["state_peer"] = sorted(p.name for p in peer_dir.iterdir()) if peer_dir.is_dir() else []
        return out

    def api(self, method: str, path: str, payload, want_status: bool) -> dict:
        base = self.server.base_url
        if want_status:
            return self.h._api_status(base, method, path, payload, timeout=180)
        return self.h._api(base, method, path, payload, timeout=180)

    def script(self, name: str, args: dict, repeat: int) -> dict:
        factory = self.scripts.FACTORIES[name]
        step = factory(self.h.body_text, **args)
        with self.stub._lock if hasattr(self.stub, "_lock") else self.lock:
            self.stub.script = [step] * max(1, int(repeat))
            self.stub._script_index = 0
        return {"script": name, "repeat": repeat}

    def submit(self, description: str) -> dict:
        return {"task_id": self.h.submit_running(self.server, description, timeout=180)}

    def wait(self, task_id: str, timeout: float) -> dict:
        row = self.server.wait_task(task_id, timeout=timeout)
        stored = {}
        try:
            from ouroboros.install_identity import acting_as

            with acting_as(self.server.data_root):
                stored = self.h.wait_durable_result(self.h.ArtifactOracle(self.server.data_root), task_id,
                                                    timeout=min(timeout, 120))
        except Exception as exc:
            stored = {"error": f"{type(exc).__name__}: {exc}"}
        return {"row": row, "stored": stored}

    def calls(self, since: int) -> dict:
        texts = [self.h.body_text(body) for _kind, body in list(self.stub.calls)[since:]]
        return {"count": len(self.stub.calls), "texts": texts}

    def write(self, relpath: str, text: str) -> dict:
        target = (self.server.data_root / relpath).resolve()
        if self.server.data_root.resolve() not in target.parents:
            raise ValueError("write stays under the data dir")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return {"path": str(target)}

    @staticmethod
    def door_probe(spec: dict) -> dict:
        """One raw HTTP/1.1 request through a TCP port or a Unix socket, headers exactly as given."""
        if spec.get("unix_glob"):  # the live -R listen path r-<link16>-<session12>.sock (newest)
            import glob

            found = sorted(glob.glob(spec["unix_glob"]), key=os.path.getmtime)
            if not found:
                return {"sent": False, "error": f"no socket matches {spec['unix_glob']}"}
            spec = {**spec, "unix": found[-1]}
        if spec.get("unix"):
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # Linux side only
            sock.settimeout(10)
            sock.connect(spec["unix"])
        else:
            sock = socket.create_connection(("127.0.0.1", int(spec["port"])), timeout=10)
        lines = [f"{spec.get('method', 'GET')} {spec['path']} HTTP/1.1"]
        lines += [f"{k}: {v}" for k, v in (spec.get("headers") or {"Host": "peer.localhost"}).items()]
        lines += ["Connection: close", "", ""]
        try:
            sock.sendall("\r\n".join(lines).encode("latin-1"))
            data = b""
            while len(data) < 65536:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
        except OSError as exc:
            return {"sent": True, "error": str(exc), "raw": "", "target": spec.get("unix") or spec.get("port")}
        finally:
            sock.close()
        head = data.split(b"\r\n", 1)[0].decode("latin-1", "replace")
        return {"status_line": head, "raw": data[:4000].decode("utf-8", "replace"),
                "target": spec.get("unix") or spec.get("port")}


def serve(side: Side, host: str, port: int) -> None:
    done = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):  # quiet; the coordinator keeps the record
            return

        def _reply(self, code: int, obj) -> None:
            raw = json.dumps(obj, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path == "/info":
                    return self._reply(200, side.info())
                if url.path == "/calls":
                    return self._reply(200, side.calls(int(parse_qs(url.query).get("since", ["0"])[0])))
                return self._reply(404, {"error": "unknown"})
            except Exception as exc:
                return self._reply(500, {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                body = self._body()
                if path == "/api":
                    return self._reply(200, side.api(body["method"], body["path"], body.get("payload"),
                                                     bool(body.get("status"))))
                if path == "/script":
                    return self._reply(200, side.script(body["name"], body.get("args") or {}, body.get("repeat", 40)))
                if path == "/submit":
                    return self._reply(200, side.submit(body["description"]))
                if path == "/wait":
                    return self._reply(200, side.wait(body["task_id"], float(body.get("timeout", 300))))
                if path == "/write":
                    return self._reply(200, side.write(body["relpath"], body["text"]))
                if path == "/stop":
                    return self._reply(200, side.stop())
                if path == "/start":
                    return self._reply(200, side.start())
                if path == "/door_probe":
                    return self._reply(200, side.door_probe(body))
                if path == "/quit":
                    self._reply(200, side.stop())
                    done.set()
                    return None
                return self._reply(404, {"error": "unknown"})
            except Exception as exc:
                return self._reply(500, {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})

    httpd = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=httpd.serve_forever, name="qual-ctl", daemon=True).start()
    print(json.dumps({"ready": True, "ctl": f"http://{host}:{port}", **side.info()}), flush=True)
    while not done.wait(1.0):
        pass
    httpd.shutdown()
    side.stub.__exit__(None, None, None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=("windows", "linux"), required=True)
    ap.add_argument("--repo", required=True, help="checkout of the branch under test (a git clone)")
    ap.add_argument("--root", required=True, help="fresh directory for this side's data")
    ap.add_argument("--ctl-host", default="127.0.0.1")
    ap.add_argument("--ctl-port", type=int, required=True)
    args = ap.parse_args()
    root = pathlib.Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    side = Side(pathlib.Path(args.repo).resolve(), root, args.role)
    print(f"side {args.role} server up in {time.monotonic() - started:.1f}s", file=sys.stderr, flush=True)
    serve(side, args.ctl_host, args.ctl_port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
