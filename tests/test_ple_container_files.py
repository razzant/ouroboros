"""Two native workers reach the PLE task container through separate stdio processes: their file edits must both land."""

from __future__ import annotations

import base64
import contextlib
import json
import select
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from devtools.benchmarks.ple import policy

fcntl = pytest.importorskip("fcntl", reason="the PLE container uses POSIX flock")

START = "alpha\nbeta\n"
PATH = "/app/notes.txt"
WAIT_SEC = 20  # one bound for every wait of a process answer or a request the relay holds


class Relay:
    """A stand-in for the kit's relay; hold a selected file response while the worker owns the mutation."""

    def __init__(self, content: str):
        self.files = {PATH: content.encode()}
        self.hold_route = None
        self.session = SimpleNamespace(workdir="/app", mcp_servers=[])
        self.log: list[tuple[str, str]] = []
        self.arrived, self.release = threading.Event(), threading.Event()
        relay = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                route = self.path.rsplit("/", 1)[-1]
                if route == "read_file":
                    data = relay.files[body["path"]]  # as they stand on arrival, whatever is written before the reply
                    relay.log.append(("read", ""))
                    reply = {"ok": True, "content_b64": base64.b64encode(data).decode(), "size": len(data)}
                else:
                    data = base64.b64decode(body["content_b64"])
                    relay.log.append(("write", data.decode()))
                    relay.files[body["path"]] = data
                    reply = {"ok": True, "size": len(data)}
                if route == relay.hold_route:
                    relay.arrived.set()
                    if not relay.release.wait(WAIT_SEC):
                        reply = {"ok": False, "error": "fixture wait expired"}
                raw = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/token"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def hold(self, helper: "Helper", old: str, new: str) -> None:
        """Starts a worker's edit and holds its read on the way back, so it stays inside the lock."""
        self.arrived.clear()
        self.hold_route = "read_file"
        helper.call_edit(old, new)
        assert self.arrived.wait(WAIT_SEC)
        self.hold_route = None

    def close(self) -> None:
        """Stops the stand-in relay and joins its thread: a thread left running is a red suite here."""
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    @property
    def text(self) -> str:
        return self.files[PATH].decode()


class Helper:
    """One stdio server process, started from its configured row as a native worker's tool call starts it."""

    def __init__(self, config: dict):
        self.proc = subprocess.Popen(
            [config["command"], *config["args"]], env=config["env"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        try:
            self.send({"jsonrpc": "2.0", "id": 0, "method": "ping"})
            assert self.reply()["result"] == {}  # the process is up before any race starts
        except BaseException:
            self.close()
            raise

    def send(self, message: dict) -> None:
        self.proc.stdin.write(json.dumps(message).encode() + b"\n")
        self.proc.stdin.flush()

    def call(self, tool: str, **arguments) -> None:
        self.send({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                   "params": {"name": tool, "arguments": arguments}})

    def call_edit(self, old: str, new: str) -> None:
        self.call("edit_file", path=PATH, old_text=old, new_text=new)

    def reply(self) -> dict:
        ready = select.select([self.proc.stdout], [], [], WAIT_SEC)[0]
        assert ready, "the stdio server did not answer in time"
        return json.loads(self.proc.stdout.readline())

    def result(self) -> dict:
        return self.reply()["result"]

    def close(self) -> None:
        self.proc.stdin.close()  # EOF ends the server's read loop
        try:
            self.proc.wait(timeout=WAIT_SEC)
        except subprocess.TimeoutExpired:
            self.proc.kill()  # only this handle's process
            self.proc.wait(timeout=WAIT_SEC)
        finally:
            self.proc.stdout.close()


@contextlib.contextmanager
def workers(*trials: Path):
    """Start the adapter's configured stdio command for each worker. Dispose of only these fixtures."""
    relay, helpers = Relay(START), []
    try:
        for trial in trials:
            trial.mkdir(exist_ok=True)
            config = policy.mcp_servers(relay, trial)[0]
            helpers.append(Helper(config))
        yield relay, helpers
    finally:
        relay.release.set()  # a request still held returns before its worker is asked to end
        for helper in helpers:
            helper.close()
        relay.close()


@pytest.mark.parametrize("operation", ["edit_file", "write_file"])
def test_trial_lock_is_held_during_the_relay_operation(tmp_path, operation):
    with workers(tmp_path) as (relay, (helper,)):
        if operation == "edit_file":
            relay.hold(helper, "alpha", "ALPHA")
        else:
            relay.hold_route = "write_file"
            helper.call(operation, path=PATH, content="new contents")
            assert relay.arrived.wait(WAIT_SEC)
        with (tmp_path / "container-files.lock").open("ab") as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        relay.release.set()
        assert not helper.result()["isError"]


def test_two_workers_editing_different_parts_keep_both_edits(tmp_path):
    with workers(tmp_path, tmp_path) as (relay, (first, second)):
        relay.hold(first, "alpha", "ALPHA")
        second.call_edit("beta", "BETA")
        relay.release.set()
        assert not any(helper.result()["isError"] for helper in (first, second))
        assert relay.text == "ALPHA\nBETA\n"


def test_write_file_takes_the_same_lock_as_edit_file(tmp_path):
    whole = "alpha\nbeta\ngamma\n"
    with workers(tmp_path, tmp_path) as (relay, (first, second)):
        relay.hold(first, "alpha", "ALPHA")
        second.call("write_file", path=PATH, content=whole)
        relay.release.set()
        assert not any(helper.result()["isError"] for helper in (first, second))
    # The edit holds the lock from its read to its write; the other process's write waits for both.
    assert relay.log == [("read", ""), ("write", "ALPHA\nbeta\n"), ("write", whole)]


def test_another_trial_does_not_wait_on_this_trials_edit(tmp_path):
    """Trials share no lock, so each edit lands on the bytes its worker read: the last write stands."""
    with workers(tmp_path / "one", tmp_path / "two") as (relay, (first, second)):
        relay.hold(first, "alpha", "ALPHA")
        second.call_edit("beta", "BETA")
        assert not second.result()["isError"]  # returned while the first trial's read is still held
        assert relay.log[1:] == [("read", ""), ("write", "alpha\nBETA\n")]
        relay.release.set()
        assert not first.result()["isError"]
        assert relay.text == "ALPHA\nbeta\n"
