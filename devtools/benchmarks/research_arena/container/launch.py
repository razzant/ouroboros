"""Give one piece of work to this folder's local Ouroboros server and write down what came of it.

Usage: ``python launch.py <folder>``. The folder holds ``request.json``. The first request starts a server
of its own. One that says ``keep`` leaves it running for the next and opens a Project on the work's folder,
as an owner does who means to write there again: later work on that folder joins it and sees what was said.
This program writes ``report.json`` after every step, so whoever ends it early still finds how far it came,
and ``result.json``, the task's own record. ``server.log`` and the server's data stay beside them.
"""

from __future__ import annotations

import json
import os
import pathlib
import secrets
import sys
import time
import urllib.parse

REPO = pathlib.Path(__file__).resolve().parent / "repo"
BOOT_SEC = 180  # a server that is not ready by then will not be
POLL_SEC = 2
CONFIRM_SEC = 30  # how long an admission whose reply was lost is looked up by its id
# The system's folders come before a work folder in the caller's PATH, whose files may carry any name.
SYSTEM_PATH = ("/usr/local/sbin", "/usr/local/bin", "/usr/sbin", "/usr/bin", "/sbin", "/bin")


class Report(dict):
    """What happened so far, on disk after every change."""

    def __init__(self, path: pathlib.Path) -> None:
        super().__init__(started_unix=time.time(), seconds={})
        self._path, self._began = path, time.monotonic()
        self.at("started")

    def at(self, step: str, **facts) -> None:
        self.update(facts, step=step)
        self["seconds"][step] = round(time.monotonic() - self._began, 1)
        write(self._path, self)


def write(path: pathlib.Path, value) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(partial, path)


def ordered_path(path: str) -> str:
    """``path`` with the system's folders first; no folder is added or lost."""
    given = [part for part in path.split(":") if part]
    return ":".join(dict.fromkeys([*(part for part in SYSTEM_PATH if part in given), *given]))


def alive(pid: int) -> bool:
    try:
        state = pathlib.Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return state.rsplit(")", 1)[-1].split()[0] not in ("Z", "X")


def start(folder: pathlib.Path, request: dict, report: Report):
    """A ready server that serves exactly the requested settings, or an exception."""
    import hashlib

    from devtools.benchmarks.common import run_profile, server_runner

    class Server(server_runner.IsolatedServer):
        def _env(self) -> dict:
            # The runner moves the owner's folders into its data root, to spare a shared computer. Here the
            # container is the owner's whole computer, so the product's own places in the home apply.
            return {key: value for key, value in super()._env().items()
                    if key not in ("OUROBOROS_USER_FILES_ROOT", "OUROBOROS_DELIVERABLES_ROOT")}

    settings, data = request["settings"], folder / "data"
    run_profile.claim_data_root(data, fresh=True)
    path = run_profile.write_private_settings(data / "settings.json", settings)
    if request["max_output_tokens"]:
        state_reply_limit(data, run_profile.expected_view(settings), request["max_output_tokens"])
    os.environ["PATH"] = ordered_path(os.environ.get("PATH", ""))
    server = Server(
        REPO, data, path, settings_authoritative_env=True,
        expected_settings_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), stdio_path=folder / "server.log")
    server.start(ready_timeout=BOOT_SEC)
    try:
        report.at("ready", runtime_version=server.attestation["runtime_version"],
                  runtime_commit=server.attestation["repo_head"])
        seen = run_profile.observe_server(
            server.base_url, expected=run_profile.expected_values(settings),
            chosen=[key for key in settings if not key.startswith("_")],
            data_root=data, no_web=request["withheld_tools"] if request["no_web"] else None)
        report.at("observed", observation=seen)
        if seen["refuse"]:
            raise RuntimeError("the server does not serve the requested settings: " + ", ".join(seen["refuse"]))
        if request["keep"]:
            open_project(server.base_url, request["task"]["workspace_root"])
            write(folder / "server.json", {"url": server.base_url, "pid": server.proc.pid})
    except BaseException:
        server.stop()
        raise
    return server


def state_reply_limit(data: pathlib.Path, settings: dict, tokens: int) -> None:
    """Save the model's longest reply as its owner would in Settings; a server that cannot ask for it assumes more."""
    from ouroboros.response_limits import dispatch_target, record_response_ack

    model = settings["OUROBOROS_MODEL"]
    target = dispatch_target(model, settings)
    route = target.get("capability_route") or {}
    record_response_ack(data, provider=str(route.get("provider") or target.get("provider") or ""),
                        model=str(route.get("model") or model), max_output_tokens=tokens,
                        base_url=str(route.get("dispatch_base_url") or target.get("base_url") or ""))


def open_project(url: str, workspace: str) -> None:
    from devtools.benchmarks.common.server_runner import _api_status

    reply = _api_status(url, "POST", "/api/projects", {"name": pathlib.Path(workspace).name, "path": workspace}, timeout=60)
    if reply["status"] != 200:
        raise RuntimeError(f"no Project on {workspace} ({reply['status']}): {json.dumps(reply['body'])[:500]}")


def task_path(task_id: str) -> str:
    return "/api/tasks/" + urllib.parse.quote(task_id, safe="")


def submit(url: str, body: dict) -> str:
    """Admit the work exactly once: its id is chosen here, so a lost reply is looked up and never sent again."""
    from devtools.benchmarks.common.server_runner import _api_status

    task_id = secrets.token_hex(8)
    reply = _api_status(url, "POST", "/api/tasks", {"task_id": task_id, **body}, timeout=60)
    if 200 <= reply["status"] < 300:
        return task_id
    if 400 <= reply["status"] < 500:
        raise RuntimeError(f"the server refused the task ({reply['status']}): {json.dumps(reply['body'])[:500]}")
    deadline = time.monotonic() + CONFIRM_SEC
    while time.monotonic() < deadline:
        if _api_status(url, "GET", task_path(task_id), timeout=15)["status"] == 200:
            return task_id
        time.sleep(1)
    raise RuntimeError("the server did not confirm the task")


def settled(url: str, pid: int, task_id: str, deadline: float) -> dict | None:
    """The task's final record; None when the time is up or the server is gone."""
    from devtools.benchmarks.common.server_runner import _api_status
    from ouroboros.task_status import FINAL_STATUSES

    while time.monotonic() < deadline:
        reply = _api_status(url, "GET", task_path(task_id), timeout=30)
        if reply["status"] == 200 and str(reply["body"].get("status") or "") in FINAL_STATUSES:
            return reply["body"]
        if reply["status"] == 0 and not alive(pid):
            return None
        time.sleep(POLL_SEC)
    return None


def spent(url: str) -> dict | None:
    """Tokens of the whole server so far by its own ledger; None when it cannot say."""
    from devtools.benchmarks.common.server_runner import _api_status

    reply = _api_status(url, "GET", "/api/cost-breakdown", timeout=15)
    body = reply["body"]
    if reply["status"] != 200 or not (body.get("accounting") or {}).get("available"):
        return None
    return {key: int(body.get(f"total_{key}") or 0) for key in ("prompt_tokens", "completion_tokens", "cached_tokens")}


def work(folder: pathlib.Path, request: dict, ends: float, url: str, pid: int, report: Report) -> int:
    from devtools.benchmarks.common.run_profile import task_receipt

    # The task is told when its time ends, early enough to finish by itself.
    left = int(ends - time.monotonic() - float(request["reserve_seconds"]))
    if left < 1:
        raise RuntimeError("no time is left for the task")
    body = {**request["task"], "timeout_sec": left}
    if request["withheld_tools"]:
        body["disabled_tools"] = request["withheld_tools"]
    if request["no_web"]:
        body["allowed_resources"] = {"web": False}
    task_id = submit(url, body)
    report.at("submitted", task_id=task_id, task_seconds=left)
    result = settled(url, pid, task_id, ends)
    if result is None:
        report.at("unfinished", server_alive=alive(pid))
        return 3
    write(folder / "result.json", result)
    report.at("finished", status=str(result.get("status") or ""), usage=spent(url),
              provider_failure=task_receipt(result).get("provider_failure"))
    return 0


def main(argv: list[str]) -> int:
    began = time.monotonic()
    sys.path.insert(0, str(REPO))
    folder = pathlib.Path(argv[0]).resolve()
    request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    (folder / "result.json").unlink(missing_ok=True)
    report = Report(folder / "report.json")
    server, code = None, 4
    try:
        if (folder / "server.json").exists():
            running = json.loads((folder / "server.json").read_text(encoding="utf-8"))
        else:
            server = start(folder, request, report)
            running = {"url": server.base_url, "pid": server.proc.pid}
        code = work(folder, request, began + float(request["seconds"]), running["url"], running["pid"], report)
    except Exception as exc:  # the report is where a failure is read; the exit status only says there was one
        report.at("failed", failed_after=report["step"], error=f"{type(exc).__name__}: {exc}"[:2000])
    finally:
        if server is not None and not (request["keep"] and (folder / "server.json").exists()):
            report.update(settled=report["step"])
            report.at("stopped", stop_unconfirmed=server.stop())
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
