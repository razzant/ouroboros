"""The guest half of an OSWorld 2.1 run: Ouroboros started and driven inside the task's own VM.

The host agent (``v2_official/ouroboros_agent.py``) runs these commands over SSH, with the interpreter of the
copy of this repository installed in the VM. A command reads one JSON object on stdin and prints one::

    python -m devtools.benchmarks.osworld.v2_guest start < request.json

A lost connection repeats a command, so every command is safe to repeat. One ``root`` is one server with its own
fresh data; each phase of a task gets its own. The server listens on 127.0.0.1 only. The model key arrives on stdin
and lives in the server's environment, where the measured agent's own commands inherit it; no file here holds it."""

from __future__ import annotations

import json
import os
import pathlib
import platform
import socket
import subprocess
import sys
import tarfile
import time
from typing import Any, Callable, Iterator, Mapping

from devtools.benchmarks.common import run_profile, server_runner
from devtools.benchmarks.common.result_index import runtime_terminal_disclosure
from ouroboros.budget_pause import LIVE_PAUSE_STATES
from ouroboros.install_identity import acting_as
from ouroboros.owner_pause import _resume_outstanding
from ouroboros.process_custody import spawn_supervised
from ouroboros.task_status import FINAL_STATUSES
from supervisor.state import ISOLATED_BENCHMARK_SENTINEL

SOURCE = pathlib.Path(__file__).resolve().parents[3]
IMAGE_RECORD = SOURCE.parent / "image.json"  # written by provision_v2_vm.sh
READY_SEC = 600  # server up, the driver's tools published: seconds on a warm disk, minutes while a new VM still loads its image
DECLARED_DOORS = {"web:mcp_servers"}  # the one route this method opens on purpose: the desktop driver
UNPRICED_IN_A_ROW = 3  # a stream can lose one bill; so many answers without one are a route that names no prices
MODEL_EVENTS = ("llm_round", "llm_api_error", "remote_context_overflow", "local_context_overflow")


class GuestError(RuntimeError):
    """A command that did not do what it was asked; ``kind`` becomes the attempt's error kind."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(SOURCE), *args], capture_output=True, text=True, check=True,
                          timeout=60).stdout.strip()


def _version(program: str) -> str:
    """The last word of ``<program> --version``; "" when this image has no such program."""
    try:
        return (subprocess.run([program, "--version"], capture_output=True, text=True, timeout=60).stdout.split() or [""])[-1]
    except OSError:
        return ""


def _call(root: pathlib.Path, method: str, path: str, body: Mapping[str, Any] | None = None) -> tuple[int, dict]:
    """The server's answer, a refusal included. No answer (or its own failure) is an error the host repeats."""
    address = json.loads((root / "server.json").read_text(encoding="utf-8"))["address"]
    reply = server_runner._api_status(address, method, path, None if body is None else dict(body), timeout=60)
    if not 0 < reply["status"] < 500:
        raise GuestError("server_unreachable", f"{method} {path}: {reply.get('error') or 'HTTP ' + str(reply['status'])}")
    return reply["status"], reply["body"]


def _done(kind: str, reply: tuple[int, dict]) -> dict:
    status, body = reply
    if not 200 <= status < 300:
        raise GuestError(kind, f"HTTP {status}: {str(body.get('error') or body)[:500]}")
    return body


def _free_ports(count: int) -> list[int]:
    held = [socket.socket() for _ in range(count)]
    try:
        for sock in held:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in held]
    finally:
        for sock in held:
            sock.close()


def facts(request: Mapping[str, Any]) -> dict:
    """What this image really holds, for the host to compare with what the launcher admitted and to keep on record."""
    record = json.loads(IMAGE_RECORD.read_text(encoding="utf-8")) if IMAGE_RECORD.is_file() else {}
    return {"source_commit": _git("rev-parse", "HEAD"), "source_clean": not _git("status", "--porcelain"),
            "python": platform.python_version(), "driver_version": _version(request["driver"]),
            "codex_version": _version(request["codex"]), "image": record}


def start(request: Mapping[str, Any]) -> dict:
    """A fresh server on the declared profile; ready only when it serves that profile and the driver's tools."""
    root = pathlib.Path(request["root"])
    settings = request["settings"]
    if not (root / "server.json").exists():  # a repeated call waits for the server the first one started
        try:
            _launch(root, settings, request["environment"], request["secrets"])
        except Exception as exc:  # repeating it would only hide this cause behind the half-made folder
            raise GuestError("server_start", f"{type(exc).__name__}: {exc}") from exc
    wanted = {row["id"].replace("-", "_") for row in settings.get("MCP_SERVERS") or []}
    deadline = time.monotonic() + READY_SEC
    while not _ready(root, wanted):
        if time.monotonic() >= deadline:
            tail = (root / "server.log").read_text(encoding="utf-8", errors="replace")[-1500:]
            raise GuestError("server_start", f"not ready within {READY_SEC} s: {tail}")
        time.sleep(0.5)
    seen = run_profile.observe_server(
        json.loads((root / "server.json").read_text(encoding="utf-8"))["address"], data_root=root / "data",
        expected=run_profile.expected_values(settings, request["secrets"]), no_web=request["withheld_tools"],
        chosen=[key for key in settings if not key.startswith("_")])
    seen["declared_web_routes"] = sorted(DECLARED_DOORS & set(seen["refuse"]))
    seen["refuse"] = sorted(set(seen["refuse"]) - DECLARED_DOORS)
    if seen["refuse"]:
        raise GuestError("server_profile", "the server does not serve the declared profile: " + ", ".join(seen["refuse"]))
    return {"server_observation": seen}


def _launch(root: pathlib.Path, settings: Mapping[str, Any], environment: Mapping[str, str],
            secrets: Mapping[str, str]) -> None:
    data, (port, host_service_port) = root / "data", _free_ports(2)
    run_profile.claim_data_root(data, fresh=True)
    (data / "logs").mkdir(exist_ok=True)
    (data / ISOLATED_BENCHMARK_SENTINEL).touch()  # one unrotated log per task, read by ``poll`` and ``collect``
    settings_path = run_profile.write_private_settings(data / "settings.json", settings)
    (root / "workspace").mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith("OUROBOROS_")}
    env.update(environment)
    env.update({
        "OUROBOROS_APP_ROOT": str(root), "OUROBOROS_REPO_DIR": str(SOURCE), "OUROBOROS_DATA_DIR": str(data),
        "OUROBOROS_SETTINGS_PATH": str(settings_path), "OUROBOROS_SERVER_HOST": "127.0.0.1",
        "OUROBOROS_SERVER_PORT": str(port), "OUROBOROS_HOST_SERVICE_PORT": str(host_service_port),
        "OUROBOROS_WORKER_START_METHOD": "spawn", "PYTHONUNBUFFERED": "1",
    })
    # The server outlives this SSH command. Its own startup sweep must never reap the server itself.
    custody = root / "custody"
    with (root / "server.log").open("wb") as log, acting_as(custody):
        spawn_supervised(
            [sys.executable, "server.py", "--host", "127.0.0.1", "--port", str(port)], cwd=SOURCE,
            drive_root=custody, purpose="osworld-guest-server", scope="session", env={**env, **secrets},
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    (root / "server.json").write_text(json.dumps({"address": f"http://127.0.0.1:{port}"}), encoding="utf-8")


def _ready(root: pathlib.Path, wanted: set[str]) -> bool:
    try:
        status, state = _call(root, "GET", "/api/state")
        if status != 200 or not server_runner.supervisor_state_is_ready(state):
            return False
        _status, mcp = _call(root, "GET", "/api/mcp/status")
    except GuestError:
        return False  # not listening yet
    return wanted <= {row["id"] for row in mcp.get("servers") or []
                      if row.get("complete") and not row.get("publication_error")}


def submit(request: Mapping[str, Any]) -> dict:
    """Admit the task once. Its id comes from the host, so a call repeated after a lost reply conflicts with itself."""
    root, body = pathlib.Path(request["root"]), request["body"]
    reply = _call(root, "POST", "/api/tasks", {**body, "workspace_root": str(root / "workspace")})
    if reply[0] != 409 or _call(root, "GET", f"/api/tasks/{body['task_id']}")[0] != 200:
        _done("task_submit", reply)
    return {"task_id": body["task_id"]}


def _model_events(log: pathlib.Path, task_id: str) -> Iterator[dict]:
    """The task's own model calls in one event log. Only LF separates its records: a text in them can hold U+2028."""
    if not log.is_file():
        return
    with log.open("rb") as lines:
        for line in lines:
            if not any(name.encode() in line for name in MODEL_EVENTS):
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue  # the line being written right now
            if row.get("task_id") == task_id and row.get("type") in MODEL_EVENTS:
                yield row


def _model_progress(data: pathlib.Path, task_id: str) -> dict[str, Any]:
    """Answered model rounds of a running task, how many had no price, whether the route still names prices, and whether
    the model service failed the latest call.

    A stream can end after the answer and before its bill, and a call that failed or was cut has none. The runtime holds
    its cap by the costs it knows, so such a call is noted and costs no attempt. Only a route that has stopped naming
    prices does: no cap can hold there. Only the runtime's event log knows this before the task ends; a task of its own
    data drive logs there."""
    rounds = missing = in_a_row = 0
    failing = unpriced = False
    for log in (data / "state" / "headless_tasks" / task_id / "data" / "logs" / "events.jsonl", data / "logs" / "events.jsonl"):
        for row in _model_events(log, task_id):
            # A prompt past the model's window is refused by the service too, but it is the task's own size.
            failing = row["type"] == "llm_api_error" and row.get("error_kind") != "context_overflow"
            if row["type"] == "llm_round":
                rounds += 1
                free = row.get("cost_usd") is None
                missing, in_a_row = missing + free, in_a_row + 1 if free else 0
                unpriced = unpriced or in_a_row == UNPRICED_IN_A_ROW  # whenever the host happens to look
        if rounds or failing:
            break
    return {"rounds": rounds, "missing_prices": missing, "unpriced": unpriced, "model_failing": failing}


def poll(request: Mapping[str, Any]) -> dict:
    """Where the task stands: ended or not, its model rounds so far, and whether it waits for a larger budget.

    ``ended`` also requires an empty queue: nothing of this server may still act when the VM is scored. The same record
    of a pause also holds the evaluation pause, the model's own sleep and technical waits: the host's clock bounds those."""
    root, task_id = pathlib.Path(request["root"]), request["task_id"]
    task = _done("task_read", _call(root, "GET", f"/api/tasks/{task_id}"))
    state = _done("task_read", _call(root, "GET", "/api/state"))
    park = task.get("budget_pause") or {}
    return {
        "ended": str(task.get("status")) in FINAL_STATUSES and not state["running_count"] and not state["pending_count"],
        **_model_progress(root / "data", task_id),
        "out_of_money": park.get("state") in LIVE_PAUSE_STATES and park.get("reason") == "budget",
    }


def pause(request: Mapping[str, Any]) -> dict:
    """Ask for a Pause of the whole task; asking again with the same id returns how far it is."""
    status, body = _call(pathlib.Path(request["root"]), "POST", f"/api/tasks/{request['task_id']}/pause",
                         {"request_id": request["request_id"]})
    if status in (404, 409):  # the task ended first: nothing is left to pause
        return {"state": "ended"}
    answer = _done("pause", (status, body))
    return {"state": answer["state"], "fence_id": answer["fence_id"]}


def resume(request: Mapping[str, Any]) -> dict:
    """Release only this checkpoint. A later sleep also accepts Resume, so inspect the fence BEFORE every send."""
    root, path = pathlib.Path(request["root"]), f"/api/tasks/{request['task_id']}"

    def released() -> bool:
        task = _done("task_read", _call(root, "GET", path))
        fence = task.get("owner_pause") or {}
        if not request["fence_id"] or fence.get("fence_id") != request["fence_id"]:
            raise GuestError("resume", "the task no longer names this checkpoint")
        return fence["state"] == "released" or _resume_outstanding(task, fence)

    if released():
        return {"state": "released"}
    reply = _call(root, "POST", f"{path}/resume", {})
    if reply[0] >= 300 and not released():
        kind = {"budget_still_exhausted": "budget_paused", "lifetime_exhausted": "task_timeout"}
        _done(kind.get(reply[1].get("error"), "resume"), reply)
    return {"state": "released"}


def cancel(request: Mapping[str, Any]) -> dict:
    """Stop the spending of an attempt the host has given up."""
    status, _body = _call(pathlib.Path(request["root"]), "POST", f"/api/tasks/{request['task_id']}/cancel", {})
    return {"status": status}


def result(request: Mapping[str, Any]) -> dict:
    """The task's own record, how it ended, and what it proves about the declared model and tools."""
    task = _done("task_read", _call(pathlib.Path(request["root"]), "GET", f"/api/tasks/{request['task_id']}"))
    return {"task": task, "terminal": runtime_terminal_disclosure(task),
            "receipt": run_profile.task_receipt(task, model=request["model"], withheld_tools=request["withheld_tools"],
                                                no_web=True)}


def collect(request: Mapping[str, Any]) -> dict:
    """Pack the run's own logs for the host, which takes the keys out: this VM is told no key it does not hold."""
    root, archive = pathlib.Path(request["root"]), pathlib.Path(request["root"]) / "logs.tar.gz"
    with tarfile.open(archive, mode="w:gz") as tar:
        for path in sorted({*root.glob("server.log"), *(root / "data").glob("logs/*.jsonl"),
                            *(root / "data").glob("state/headless_tasks/*/data/logs/*.jsonl")}):
            tar.add(path, arcname=str(path.relative_to(root)))
    return {"archive": str(archive)}


COMMANDS: dict[str, Callable[[Mapping[str, Any]], dict]] = {
    command.__name__: command for command in (facts, start, submit, poll, pause, resume, cancel, result, collect)}


def main() -> int:
    # The official proxy setup is for the task's browser and may reach this shell. The server is on this machine, and the
    # model is called directly, as from Codex's service.
    for name in [name for name in os.environ if name.lower().endswith("_proxy")]:
        del os.environ[name]
    try:
        reply = COMMANDS[sys.argv[1]](json.load(sys.stdin))
    except GuestError as exc:
        reply = {"error": {"kind": exc.kind, "message": str(exc)}}
    print(json.dumps(reply))
    return 1 if "error" in reply else 0


if __name__ == "__main__":
    sys.exit(main())
