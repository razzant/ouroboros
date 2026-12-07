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
  POST /script {name,args,repeat} or {routes:[{tag,name,args}],repeat}   set the stub's script from qual/scripts.py
                                           (index reset); routes pick a script per turn by a tag in its user text
  POST /submit {description,timeout}  start a root task, returns task_id once RUNNING
  POST /wait {task_id,timeout} wait for the terminal row and the durable result; a row not ended in the window
                               comes back with its current state (``row.current``)
  GET  /calls?since=N          model-call transcript texts after index N
  POST /write {relpath,text}   write a synthetic file under the side's data dir
  POST /stop, POST /start      stop / start the server process tree (same data dir)
  POST /door_probe {...}       raw HTTP through a channel socket/port with chosen headers (scenario 4)
  POST /quit_graceful {timeout}  the product's own Quit: ``quit\n`` on the server's launcher stop pipe
  POST /wait_exit {timeout}    wait for the server to exit by itself (Panic), then reap what is left
  POST /quit                   stop everything and exit

Observability (run 1's side left no line at all and was gone when the job ended): the first line is printed
before any import of the checkout; the control API answers ``/info`` from the start with ``phase``, ``error``
and the tail of the server's own output (``server-stdio.log`` under ``--root``); a startup failure stays
readable there instead of ending the process; ``faulthandler`` writes native crashes and, while startup runs,
all thread stacks every ``--stack-every`` seconds to stderr. Run it with ``python -u``.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import time

_T0 = time.monotonic()


def say(message: str) -> None:
    """One timestamped line on stdout AND stderr (both are kept by the workflow), flushed at once."""
    line = f"[side {time.strftime('%H:%M:%S', time.gmtime())}Z +{time.monotonic() - _T0:.1f}s] {message}"
    for stream in (sys.stdout, sys.stderr):
        try:
            print(line, file=stream, flush=True)
        except (OSError, ValueError):
            pass


say(f"process up pid={os.getpid()} python={sys.executable} argv={sys.argv[1:]}")
faulthandler.enable(file=sys.stderr, all_threads=True)

import argparse  # noqa: E402 - after the first line on purpose
import json  # noqa: E402
import pathlib  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
from urllib.parse import parse_qs, urlparse  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent


class Side:
    def __init__(self, repo: pathlib.Path, root: pathlib.Path, role: str, ready_timeout: float = 900.0) -> None:
        self.repo, self.root, self.role, self.ready_timeout = repo, root, role, ready_timeout
        self.lock = threading.Lock()
        self.server = None
        self.stub = None
        self.phase, self.error = "created", ""
        self.stdio = root / "server-stdio.log"

    def set_phase(self, phase: str) -> None:
        self.phase = phase
        say(f"phase: {phase}")

    def boot(self) -> None:
        """Import the checkout, start the stub and the server; a failure is kept in ``error`` (``/info``)."""
        try:
            self.set_phase("importing the checkout's E2E stand")
            sys.path.insert(0, str(self.repo))
            sys.path.insert(0, str(HERE))
            os.environ.setdefault("OUROBOROS_E2E_DEEP", "mock")
            from tests.system_e2e import harness  # noqa: E402 - the checkout under test

            import scripts  # noqa: E402

            self.h, self.scripts = harness, scripts
            self.set_phase("starting the scripted stub model")
            self.stub = harness.ScriptedStubModel()
            self.stub.__enter__()
            self.settings = harness.keyless_settings(self.stub, OUROBOROS_MAX_WORKERS=4)
            self.set_phase(f"starting the server (its output: {self.stdio})")
            self.start()
            self.set_phase("up")
        except BaseException as exc:  # noqa: BLE001 - kept for /info and printed; the control API stays up
            self.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            self.set_phase("failed")
            say(f"boot failed: {self.error}")

    # -- lifecycle -------------------------------------------------------------------------
    def start(self) -> dict:
        with self.lock:
            if self.server is None:
                self.server = start_qual_server(self.h, self.repo, self.root, dict(self.settings), self.stdio,
                                                self.ready_timeout)
                if self.role == "linux":
                    self._install_remote_cli_wrapper()
                if self.phase == "stopped":
                    self.set_phase("up")
            return {"base_url": self.server.base_url}

    def quit_graceful(self, timeout: float) -> dict:
        """The product's Quit (launcher stop pipe); falls back to the harness stop when it does not exit."""
        with self.lock:
            server, self.server = self.server, None
        if server is None:
            return {"stopped": False}
        self.set_phase("stopped")
        return server.quit_graceful(timeout)

    def stop(self) -> dict:
        with self.lock:
            server, self.server = self.server, None
        if server is not None:
            self.set_phase("stopped")
        leftovers = server.stop() if server is not None else []
        return {"stopped": server is not None, "leftovers": [str(x) for x in (leftovers or [])]}

    def wait_exit(self, timeout: float) -> dict:
        """Wait for the server to end by itself, never signalling it (Panic ends with its own exit code after it
        persisted its flag and controls; run 4 killed it 0.3 s after /panic). Only then is the rest reaped."""
        server = self.server
        if server is None or getattr(server, "proc", None) is None:
            return {"exited": False, "rc": None, "why": "no server"}
        started = time.monotonic()
        try:
            rc = server.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"exited": False, "rc": None, "seconds": round(time.monotonic() - started, 1)}
        with self.lock:
            if self.server is server:
                self.server = None
        self.set_phase("stopped")
        leftovers = server.stop()  # the process is gone: this reaps restart successors and Job members only
        return {"exited": True, "rc": rc, "seconds": round(time.monotonic() - started, 1),
                "leftovers": [str(x) for x in (leftovers or [])]}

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
        server = self.server
        out = {"role": self.role, "up": server is not None, "phase": self.phase, "error": self.error,
               "calls": len(self.stub.calls) if self.stub is not None else 0, "pid": os.getpid(),
               "uptime_s": round(time.monotonic() - _T0, 1), "ready_timeout": self.ready_timeout,
               "server_output_tail": tail(self.stdio, 3000)}
        if server is None:  # before the checkout is importable too: /info never depends on it
            return out
        data = server.data_root
        out.update(base_url=server.base_url, data_dir=str(data), server_pid=getattr(server.proc, "pid", None))
        try:
            from ouroboros import peer_channel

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

    def script(self, name: str, args: dict, repeat: int, routes: list | None = None) -> dict:
        """One named script, or ``routes`` (``[{tag, name, args}]``): each turn goes to the script whose tag is in
        its user messages, so a script set for one task never answers another task's turns (run 4, S5)."""
        if routes:
            step = self.scripts.route([(str(r["tag"]), self.scripts.FACTORIES[r["name"]](
                self.h.body_text, **(r.get("args") or {}))) for r in routes])
            name = "route:" + ",".join(str(r["tag"]) for r in routes)
        else:
            step = self.scripts.FACTORIES[name](self.h.body_text, **args)
        with self.stub._lock if hasattr(self.stub, "_lock") else self.lock:
            self.stub.script = [step] * max(1, int(repeat))
            self.stub._script_index = 0
        return {"script": name, "repeat": repeat}

    def submit(self, description: str, timeout: float = 180) -> dict:
        return {"task_id": self.h.submit_running(self.server, description, timeout=timeout)}

    ENDED = ("completed", "failed", "cancelled", "rejected_duplicate")  # server_runner._FINAL_STATUSES
    DURABLE_TAIL_S = 30.0  # the durable read's floor once the row ended at the window's very end

    def wait(self, task_id: str, timeout: float) -> dict:
        """The terminal row, then the durable result, inside ``timeout`` plus at most ``DURABLE_TAIL_S``: the
        coordinator reads ``/wait`` with ``timeout`` + 120 s and always gets an answer. A task that did not end in the
        window comes back at once with its current row (``row.current``), never as the coordinator's socket timeout:
        run 7's s2 and s6 recorded only ``TimeoutError`` because the old durable wait added up to 600 s after it."""
        end = time.monotonic() + timeout
        row = self.server.wait_task(task_id, timeout=timeout)
        if str(row.get("status") or "") not in self.ENDED:
            try:
                current = self.h._api(self.server.base_url, "GET", f"/api/tasks/{task_id}", None, timeout=30)
            except Exception as exc:  # facts only
                current = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            text = json.dumps(current, default=str)
            return {"row": {**row, "current": current if len(text) <= 6000 else text[:6000]},
                    "stored": {"error": f"no terminal row within {timeout:.0f} s"}}
        stored = {}
        try:
            from ouroboros.install_identity import acting_as

            with acting_as(self.server.data_root):
                stored = self.h.wait_durable_result(self.h.ArtifactOracle(self.server.data_root), task_id,
                                                    timeout=min(600.0, max(self.DURABLE_TAIL_S, end - time.monotonic())))
        except Exception as exc:
            stored = {"error": f"{type(exc).__name__}: {exc}"}
        return {"row": row, "stored": stored}

    def calls(self, since: int) -> dict:
        """Texts of the stub calls after ``since``, per call the tool calls already in that conversation, and its last
        messages whole (``recent``: run 5's saved texts kept only head and tail, not the wake notice between them)."""
        bodies = [body for _kind, body in list(self.stub.calls)[since:]]
        return {"count": len(self.stub.calls), "texts": [self.h.body_text(b) for b in bodies],
                "tools": [[name for name, _ in self.scripts.own_calls(b)][-12:] for b in bodies],
                "recent": [self.scripts.recent_messages(b) for b in bodies]}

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


def tail(path: pathlib.Path, size: int) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - size))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


class QualServerMixin:
    """The checkout's keyless server, started with its output kept in a file and the launcher stop pipe open.

    ``quit\n`` on that pipe is the product's own ordinary Quit (``server_process``: ``OUROBOROS_LAUNCHER_STOP_STDIN``),
    so ``quit_graceful`` exercises the shutdown path (SSH holders stopped, then the door) that a process kill skips.
    On Windows the base interpreter runs the server, as the repository's UI fixture does: the venv launcher would own
    another PID and Job."""

    def start(self, ready_timeout: float = 600):
        from ouroboros.platform_layer import subprocess_new_group_kwargs

        self._patch_settings_ports()
        env = self._env()
        env["OUROBOROS_LAUNCHER_STOP_STDIN"] = "1"
        env["PYTHONUNBUFFERED"] = "1"  # its own lines reach server-stdio.log as they happen (survives a re-exec)
        python = sys.executable
        if os.name == "nt":
            python = str(getattr(sys, "_base_executable", sys.executable))
            site = pathlib.Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages"
            if site.is_dir():
                env["PYTHONPATH"] = os.pathsep.join([str(site), env.get("PYTHONPATH", "")])
        self.stdio_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.stdio_path, "ab") as sink:
            sink.write(f"=== qual server start {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
                       f"port {self.port} python {python} ===\n".encode("utf-8"))
            sink.flush()
            self.proc = subprocess.Popen([python, "server.py"], cwd=str(self.clone), env=env,
                                         stdin=subprocess.PIPE, stdout=sink, stderr=subprocess.STDOUT,
                                         **subprocess_new_group_kwargs())
        say(f"server pid {self.proc.pid} on {self.base_url}; waiting for readiness (<= {ready_timeout:.0f}s)")
        try:
            self._wait_ready(ready_timeout)
        except BaseException:
            self.stop()
            raise
        return self

    def quit_graceful(self, timeout: float) -> dict:
        started, proc = time.monotonic(), self.proc
        if proc is None or proc.poll() is not None:
            return {"stopped": False, "rc": None if proc is None else proc.returncode}
        try:
            proc.stdin.write(b"quit\n")
            proc.stdin.flush()
            proc.stdin.close()
        except OSError as exc:
            say(f"stop pipe write failed: {exc}")
        try:
            rc = proc.wait(timeout=timeout)
            return {"stopped": True, "graceful": True, "rc": rc, "seconds": round(time.monotonic() - started, 1)}
        except subprocess.TimeoutExpired:
            leftovers = self.stop()
            return {"stopped": True, "graceful": False, "rc": proc.poll(),
                    "leftovers": [str(x) for x in leftovers or []], "seconds": round(time.monotonic() - started, 1)}


def start_qual_server(h, repo: pathlib.Path, root: pathlib.Path, settings: dict, stdio: pathlib.Path,
                      ready_timeout: float):
    """``harness.start_server`` with the server's output kept (``stdio``) and the stop pipe open."""
    h.assert_settings_keyless(settings)
    settings = {"OUROBOROS_SUBAGENT_WORKTREE_ROOT": str(root / "worktrees"), **settings}
    data_root = root / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    settings_path = data_root / "settings.json"
    h.write_settings_file(settings_path, settings)
    cls = type("QualServer", (QualServerMixin, h.KeylessIsolatedServer), {})
    server = cls(repo, data_root, settings_path, stdio_path=stdio)
    server.start(ready_timeout=ready_timeout)
    return server


def serve(side: Side, host: str, port: int, stack_every: float) -> None:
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
                if side.phase != "up" and path not in ("/quit", "/start") and not (
                        side.phase == "stopped" and path in ("/script", "/door_probe")):
                    return self._reply(503, {"error": f"side not up (phase {side.phase})", "detail": side.error})
                if path == "/api":
                    return self._reply(200, side.api(body["method"], body["path"], body.get("payload"),
                                                     bool(body.get("status"))))
                if path == "/script":
                    return self._reply(200, side.script(body.get("name", ""), body.get("args") or {},
                                                        body.get("repeat", 40), body.get("routes")))
                if path == "/wait_exit":
                    return self._reply(200, side.wait_exit(float(body.get("timeout", 60))))
                if path == "/submit":
                    return self._reply(200, side.submit(body["description"], float(body.get("timeout", 180))))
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
                if path == "/quit_graceful":
                    return self._reply(200, side.quit_graceful(float(body.get("timeout", 120))))
                if path == "/quit":
                    self._reply(200, side.stop())
                    done.set()
                    return None
                return self._reply(404, {"error": "unknown"})
            except Exception as exc:
                return self._reply(500, {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})

    httpd = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=httpd.serve_forever, name="qual-ctl", daemon=True).start()
    say(f"control API on http://{host}:{port} (answers /info during startup)")
    if stack_every > 0:
        faulthandler.dump_traceback_later(stack_every, repeat=True, file=sys.stderr)
    side.boot()
    faulthandler.cancel_dump_traceback_later()
    say(json.dumps({"ready": side.phase == "up", "ctl": f"http://{host}:{port}", **side.info()}, default=str)[:4000])
    while not done.wait(1.0):
        pass
    httpd.shutdown()
    if side.stub is not None:
        side.stub.__exit__(None, None, None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=("windows", "linux"), required=True)
    ap.add_argument("--repo", required=True, help="checkout of the branch under test (a git clone)")
    ap.add_argument("--root", required=True, help="fresh directory for this side's data")
    ap.add_argument("--ctl-host", default="127.0.0.1")
    ap.add_argument("--ctl-port", type=int, required=True)
    ap.add_argument("--stack-every", type=float, default=300.0,
                    help="while starting, dump all thread stacks to stderr this often (0: never)")
    ap.add_argument("--ready-timeout", type=float, default=900.0,
                    help="seconds the server may take to answer (the TCG guest passes far more)")
    args = ap.parse_args()
    root = pathlib.Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    side = Side(pathlib.Path(args.repo).resolve(), root.resolve(), args.role, args.ready_timeout)
    serve(side, args.ctl_host, args.ctl_port, args.stack_every)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
