"""The configured non-acting child and engine double the investigation and remote folder-copy suites share.

Every start goes through the registered ``delegate_start`` handler with the configured session row; only the
engine is a double (``Engine``: route health, registration, start and one directory work product).
"""
from __future__ import annotations

import json
from hashlib import sha256

from ouroboros import delegate_custody as custody

ENGINE_VERSION = "3.25.1"  # carries workspaceRoot (3.8.1+) and scope.ephemeral (3.3.7+)
SAMPLE_MARKER = "sample-folder/marker.txt"
FUTURE_REPORT = "out/report.md"


def _sample_inputs(tmp_path):
    scratch, metadata = _folderless(tmp_path)
    (scratch / SAMPLE_MARKER).parent.mkdir()
    (scratch / SAMPLE_MARKER).write_bytes(b"marker from the original folder\r\n")
    (scratch / FUTURE_REPORT).parent.mkdir()
    return scratch, metadata


def _task_input(path):
    return {"root": "task_drive", "path": path}


def _configured_start(ctx, **placement):
    """Start or continue the assigned row through the tool, without an explicit row selector."""
    from ouroboros import subagent_runtime

    snapshot, _ = subagent_runtime.select_subagent_snapshot(
        subagent_runtime.runtime_subagent_settings(), subagent_id="checker")
    order = "Review the selected sample."
    ctx._configured_actor_bootstrap = {
        "selected_subagent_id": "checker", "snapshot": snapshot,
        "canonical_work_order": order, "work_order_fingerprint": sha256(order.encode()).hexdigest(), **placement,
    }
    handler = _start_handler()
    return lambda *, prompt="Check the sample.", **kw: json.loads(handler(ctx, prompt=prompt, **kw))


def _start_handler():
    from ouroboros.tools import delegate

    return next(tool.handler for tool in delegate.get_tools() if tool.name == "delegate_start")


def _assert_unstaged_refusal(result, scratch, originals, engine, path, *, detail="names an existing task-drive entry"):
    from ouroboros.delegate_readonly_inputs import CONTAINER

    assert result["status"] == "refused" and result["reason"] == "directory_execution_unavailable", result
    assert result["definitely_unrun"] is True and not result.get("run_id"), result
    assert path in result["detail"] and detail in result["detail"] and "input_files" in result["detail"], result
    assert _scratch_files(scratch) == originals
    assert not (scratch / CONTAINER).exists() and not engine.registered and not engine.starts


class Engine:
    """Route health, registration, start and one directory work product."""

    engine_version, engine_build_sha = ENGINE_VERSION, "build-1"

    def __init__(self):
        self.starts, self.grants, self.registered, self.decisions = [], [], [], []
        self.body = b"reproduced with the staged inputs\n"
        self.raw = b""

    def handshake(self, **_kw): return {}
    def agent_capabilities(self):
        return {"harnesses": [{"id": "some-route", "enabled": True, "status": "ok",
                               "accessProfilesSupported": ["readonly", "workspace_write", "full"]}],
                "mutability": {"workspaceKinds": ["git", "directory"]}, "runControlKeys": ["continueFrom"]}
    def quota_snapshots(self): return []
    def find_project_id(self, root): return "prj-1" if root in self.registered else ""
    def project_registration(self, root):
        created = not self.find_project_id(root)
        self.registered.append(root)
        return "prj-1", created
    def register_project(self, root): return self.project_registration(root)[0]
    def ensure_full_access(self, root): self.grants.append(root)
    def close(self): pass

    def start_run(self, request, *, idempotency_key=""):
        self.starts.append(request)
        state = {"kind": "file", "sha256": "sha256:" + sha256(self.body).hexdigest(), "sizeBytes": len(self.body),
                 "mode": 420, "artifactPath": "final/files/notes.txt"}
        self.raw = json.dumps({"version": 1, "sourceRoot": request["scope"]["root"], "executionRoot": "/engine/copy",
                               "isolation": "envelope", "scopePaths": ["."], "complete": True,
                               "entries": [{"path": ".review-evidence/notes.txt", "before": None, "after": state}]}).encode()
        return {"runId": f"inv-run-{len(self.starts)}", "runDir": "/engine/run"}

    def get_run(self, rid, **_kw):
        return {"summary": {"state": "succeeded", "effectiveAccess": self.starts[-1]["access"]},
                "workProduct": {"kind": "files", "files": {"manifest": "final/files/manifest.json"},
                                "meta": {"manifest_sha256": "sha256:" + sha256(self.raw).hexdigest(),
                                         "apply_state": "not_applied"}}}

    def stream_run_artifact(self, rid, path, sink, *, expected=None):
        body = self.raw if path.endswith("manifest.json") else self.body
        sink.write(body)
        return {"sha256": sha256(body).hexdigest(), "size": len(body)}

    def decide_run(self, rid, request, *, idempotency_key):
        self.decisions.append(request)
        return {"accepted": True, "status": "discarded"}


def _consumer(tmp_path, monkeypatch, access, *, workspace=None, metadata=None):
    """A non-acting child whose configured session row captured ``access``."""
    from ouroboros import claudexor_daemon
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.tools.registry import ToolContext

    data, system = tmp_path / "data", tmp_path / "system"
    data.mkdir(exist_ok=True)
    system.mkdir(exist_ok=True)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "snaps"))
    row = {"subagent_id": "checker", "name": "Checker", "recommended_use": "Investigation start roots",
           "access": access, "effort": "low", "route": {"kind": "agent_session", "target_id": "some-route=weak-model"}}
    monkeypatch.setattr("ouroboros.settings_integrity.runtime_catalog_settings", lambda *, settings_reader=None: {
        "OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": [row]})})
    engine = Engine()
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: engine)
    ctx = ToolContext(repo_dir=system, drive_root=data, task_constraint=TaskConstraint(mode="local_readonly_subagent"))
    if workspace is not None:
        ctx.workspace_root, ctx.workspace_mode = workspace, "external"
    ctx.task_id = "child"
    ctx.task_metadata = {"root_task_id": "parent", "parent_task_id": "parent", **(metadata or {})}
    from ouroboros.task_results import load_task_result, write_task_result
    if load_task_result(data, "parent") is None:  # the child's root exists before it delegates
        write_task_result(data, "parent", "running", root_task_id="parent")
    handler = _start_handler()
    custody._CUSTODY.clear()

    def start(*, prompt="Check the component", **kw):
        return json.loads(handler(ctx, prompt=prompt, subagent_id="checker", **kw))

    return ctx, engine, start


def _folderless(tmp_path):
    data = tmp_path / "data"
    parent, own = data / "task_drives" / "parent", data / "task_drives" / "child"
    parent.mkdir(parents=True)
    own.mkdir(parents=True)
    (parent / "brief.md").write_bytes(b"parent brief\n")  # these bytes on every platform
    (own / "notes.txt").write_bytes(b"own notes\n")
    return own, {"project_id": "prj-folderless"}


def _scratch_files(scratch):
    return {str(p.relative_to(scratch)): p.read_bytes() for p in sorted(scratch.rglob("*"))
            if p.is_file() and "delegated_readonly_inputs" not in p.relative_to(scratch).parts}
