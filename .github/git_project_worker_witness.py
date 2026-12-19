"""One-off Linux witness: a real Project-room turn starts a real pooled worker."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from websockets.sync.client import connect

from devtools.benchmarks.common.server_runner import _api
from tests._shared import live_worker_slots
from tests.system_e2e.harness import (
    LANE_MOCK, ArtifactOracle, ModelGate, ScriptedStubModel, keyless_settings,
    require_lane, stand_inputs, start_server, wait_durable_result, wait_until, ws_url,
)

URL = "https://fixture.invalid/git-worker-seed.git"
SEED = "fixture-seed.txt"
PROOF = "fixture-worker-proof.json"
LAUNCH = "FIXTURE_LAUNCH_GIT_WORKER:"
WORK = "FIXTURE_PROVE_GIT_WORKER:"
FINAL = "FIXTURE_GIT_WORKER_COMPLETE"
# Never pass a cwd in the tool call or let the command cd. The worker's resolved
# default is the thing under test. Only a relative write can satisfy the witness.
COMMAND = """\
import json, os, pathlib, subprocess, sys
cwd = pathlib.Path.cwd().resolve()
head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
parents = []
pid = os.getppid()
while pid > 1 and pid not in parents:
    parents.append(pid)
    try:
        line = next(s for s in pathlib.Path(f'/proc/{pid}/status').read_text(encoding='utf-8').splitlines()
                    if s.startswith('PPid:'))
    except (FileNotFoundError, PermissionError, StopIteration):
        break
    pid = int(line.split()[1])
proof = {'cwd': str(cwd), 'head': head, 'seed': pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'),
         'marker': sys.argv[3], 'command_pid': os.getpid(), 'parent_chain': parents}
with pathlib.Path(sys.argv[2]).open('x', encoding='utf-8') as f:
    json.dump(proof, f)
print(json.dumps(proof))
"""


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, timeout=20,
                          text=True, capture_output=True).stdout.strip()


def _role(body, tag):
    # Check the input heads, never markers embedded in a quoted room history.
    inputs = stand_inputs(body)
    for _, line in inputs:
        if line.startswith(WORK + tag + " "):
            return "worker"
    for _, line in inputs:
        if line.startswith(LAUNCH + tag + " "):
            return "room"
    return ""


class _Stub(ScriptedStubModel):
    def __init__(self, tags):
        self.gates = {tag: ModelGate(lambda body, t=tag: bool(body.get("tools"))
                                     and _role(body, t) == "worker", timeout=90) for tag in tags}
        super().__init__(gate=self._hold_worker, final_answer=FINAL, select_retained=True)
        self.served = set()

    def _hold_worker(self, body):
        for gate in self.gates.values():
            gate(body)

    def release_all(self):
        for gate in self.gates.values():
            gate.release.set()

    def _next_step(self, body):
        for tag in self.gates:
            role = _role(body, tag)
            if not role or (tag, role) in self.served:
                continue
            tool = "start_task" if role == "room" else "run_command"
            names = {row.get("function", {}).get("name") for row in body.get("tools", [])}
            if tool not in names:
                return {"final": f"Fixture missing tool: {tool}"}
            self.served.add((tag, role))
            if role == "room":
                return {"tool": tool, "arguments": {"title": f"Git worker witness {tag}",
                        "objective": f"{WORK}{tag} record the default working folder"}}
            return {"tool": tool, "arguments": {
                "cmd": [sys.executable, "-c", COMMAND, SEED, PROOF, tag], "timeout_sec": 20}}
        return None


def _folder(server, project):
    return _api(server.base_url, "GET", f"/api/projects/{project['id']}/folder")["folder"]


def _verify_worker(server, stub, project, folder, head, seed, tag):
    view = _folder(server, project)
    assert view["state"] == "usable" and Path(view["folder"]).resolve() == folder, view
    assert int(view["chat_id"]) == int(project["chat_id"]), view
    assert _git(folder, "rev-parse", "HEAD") == head
    assert not (folder / PROOF).exists()
    oracle = ArtifactOracle(server.data_root)
    objective = f"{WORK}{tag} record the default working folder"

    def promoted_row():
        for row in oracle.queue_snapshot().get("running", []):
            task = row.get("task") or {}
            if (task.get("objective") == objective and task.get("source") == "promote_chat_to_task"
                    and row.get("worker_id") is not None):
                return row
        return None

    gate = stub.gates[tag]
    with connect(ws_url(server), open_timeout=30, proxy=None) as ws:
        ws.send(json.dumps({"type": "chat", "content": f"{LAUNCH}{tag} start the separate work here",
                            "chat_id": project["chat_id"], "project_id": project["id"],
                            "client_message_id": f"fixture-git-worker-{tag}"}))
        try:
            if not gate.arrived.wait(180):
                queue = oracle.queue_snapshot()
                states = [name for name in ("pending", "running") for row in queue.get(name, [])
                          if (row.get("task") or {}).get("objective") == objective]
                pytest.fail(f"{tag}: no worker model call; steps={sorted(stub.served)}, queue={states}")
            row = wait_until(promoted_row, 30)
            assert row, "the held tool-bearing request has no promoted RUNNING row"
            tid, task = row["id"], row["task"]
            assert task["project_id"] == project["id"] and int(task["chat_id"]) == int(project["chat_id"]), task
            assert task["root_task_id"] == tid and not task.get("parent_task_id"), task
            assert Path(task["workspace_root"]).resolve() == folder, task
            owner = task.get("_execution_owner") or {}
            assert (owner.get("kind"), owner.get("lane"), owner.get("executor")) == ("pooled", "project", "worker"), owner
            assert not oracle.pending_rows(tid)
            pid = live_worker_slots(server.data_root).get(int(row["worker_id"]))
            assert pid and pid not in {os.getpid(), server.proc.pid}, (pid, server.proc.pid)
        finally:
            gate.release.set()

    stored = wait_durable_result(oracle, tid, timeout=180)
    assert stored["status"] == "completed" and FINAL in str(stored.get("result") or ""), stored
    assert stored["project_id"] == project["id"], stored
    body = oracle.task_drive(tid)
    received = [row["task"] for row in body.events("task_received") if row.get("task_id") == tid]
    assert len(received) == 1 and Path(received[0]["workspace_root"]).resolve() == folder, received
    calls = [r for r in body.tools_rows() if r.get("type") == "tool_call"
             and r.get("task_id") == tid and r.get("tool") == "run_command"]
    assert len(calls) == 1 and calls[0]["status"] == "ok" and calls[0]["exit_code"] == 0, calls
    record = json.loads((folder / PROOF).read_text(encoding="utf-8"))
    assert record["marker"] == tag and record["seed"] == seed, record
    assert Path(record["cwd"]).resolve() == folder and record["head"] == head, record
    assert pid in record["parent_chain"], (pid, record)
    assert not gate.timed_out and (tag, "room") in stub.served and (tag, "worker") in stub.served
    print(json.dumps({"case": tag, "project_id": project["id"], "task_id": tid,
                      "worker_pid": pid, "command_pid": record["command_pid"], "head": head,
                      "terminal_status": stored["status"], "cwd_matches": True,
                      "seed_matches": True, "worker_in_parent_chain": True, "wrote_proof": True}, sort_keys=True))


def _reattach_fixture(server, tmp_path, seed_repo, *, conflict_edit, replacement_edit):
    """Arrange a legacy conflicting row; the repair and next start use real doors."""
    from ouroboros.projects_registry import update_project

    project = _api(server.base_url, "POST", "/api/projects", {
        "id": "fixture-legacy-room", "name": "Fixture legacy room", "no_folder": True})["project"]
    conflict = server.data_root / "fixture-legacy-clone"
    replacement = tmp_path / "fixture-replacement"
    _git(tmp_path, "clone", "-q", seed_repo.as_uri(), str(conflict))
    _git(tmp_path, "clone", "-q", seed_repo.as_uri(), str(replacement))
    (conflict / SEED).write_text(conflict_edit, encoding="utf-8")
    (replacement / SEED).write_text(replacement_edit, encoding="utf-8")
    assert update_project(server.data_root, project["id"], working_dir=str(conflict), no_folder=None,
                          provenance="cloned", clone_url=URL)
    view = _folder(server, project)
    assert view["state"] == "unusable" and view["protected_overlap"], view
    chosen = _api(server.base_url, "POST", f"/api/projects/{project['id']}/folder", {
        "action": "choose", "expected": view["expected"], "path": str(replacement), "from_picker": True})
    assert chosen["receipt"]["project_id"] == project["id"] and chosen["receipt"]["recorded"], chosen
    return project, conflict, replacement


@pytest.fixture(scope="session")
def disposable_clone(request):
    require_lane(LANE_MOCK)
    assert sys.platform == "linux" and os.environ.get("GITHUB_ACTIONS") == "true", "disposable Ubuntu CI only"
    interfaces = {line.split(":", 1)[0].strip()
                  for line in Path("/proc/net/dev").read_text(encoding="ascii").splitlines()[2:]}
    assert interfaces == {"lo"}, f"run in a loopback-only network namespace (found {interfaces})"
    return request.getfixturevalue("e2e_clone")


@pytest.mark.integration
@pytest.mark.timeout(750, method="signal")
def test_git_project_first_worker_uses_room_folder(disposable_clone, tmp_path, monkeypatch):
    product = os.environ["QA_GIT_PROJECT_PRODUCT"]
    assert _git(disposable_clone, "rev-parse", "HEAD") == product
    seed_repo = tmp_path / "seed"
    seed_repo.mkdir()
    seed = "fixture committed seed\n"
    global_git = tmp_path / "gitconfig"
    # pytest supplies an isolated HOME; the server/worker inherit the disposable
    # Git config with a single valid HTTPS spelling rewritten to the file protocol.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_git))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    monkeypatch.setenv("OUROBOROS_DISABLE_MANAGED_UPDATES", "1")
    _git(seed_repo, "init", "-q")
    (seed_repo / SEED).write_text(seed, encoding="utf-8")
    _git(seed_repo, "add", SEED)
    _git(seed_repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@fixture.invalid",
         "-c", "commit.gpgSign=false", "commit", "-q", "-m", "Synthetic seed")
    head = _git(seed_repo, "rev-parse", "HEAD")
    _git(seed_repo, "config", "--global", f"url.{seed_repo.as_uri()}.insteadOf", URL)
    projects = tmp_path / "managed-projects"
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(projects))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "server" / "worktrees"))
    tags = ("new-clone", "reattached")
    with _Stub(tags) as stub:
        server = start_server(disposable_clone, tmp_path / "server", keyless_settings(
            stub, OUROBOROS_RUNTIME_MODE="pro", OUROBOROS_MAX_WORKERS=1,
            OUROBOROS_SUBAGENT_PROJECTS_ROOT=str(projects)), ready_timeout=150)
        try:
            assert server.attestation["repo_head"] == product and not server.attestation["overridden"]
            print(f"Worker witness server attested product {product}")
            project = _api(server.base_url, "POST", "/api/projects", {
                "id": "fixture-clone-room", "name": "Fixture clone room", "git_url": URL})["project"]
            assert project["provenance"] == "cloned" and project["clone_url"] == URL, project
            folder = (projects / project["id"]).resolve()
            assert Path(project["working_dir"]).resolve() == folder and folder != seed_repo
            assert not _git(folder, "status", "--porcelain")
            assert not ArtifactOracle(server.data_root).running_ids()
            _verify_worker(server, stub, project, folder, head, seed, tags[0])
            assert (seed_repo / SEED).read_text(encoding="utf-8") == seed and not (seed_repo / PROOF).exists()

            conflict_edit, replacement_edit = "fixture legacy unsaved\n", "fixture attached unsaved\n"
            legacy, conflict, replacement = _reattach_fixture(
                server, tmp_path, seed_repo, conflict_edit=conflict_edit, replacement_edit=replacement_edit)
            _verify_worker(server, stub, legacy, replacement.resolve(), head, replacement_edit, tags[1])
            assert (conflict / SEED).read_text(encoding="utf-8") == conflict_edit and not (conflict / PROOF).exists()
            assert _git(conflict, "rev-parse", "HEAD") == head
        finally:
            stub.release_all()
            server.stop()
        assert not server.stop_unconfirmed, server.stop_unconfirmed
