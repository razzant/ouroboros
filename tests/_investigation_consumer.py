"""The configured non-acting child and engine double the investigation and remote folder-copy suites share.

Every start goes through the registered ``delegate_start`` handler with the configured session row; only the
engine is a double (``Engine``: route health, registration, start and one directory work product).
"""
from __future__ import annotations

import json
from hashlib import sha256

from ouroboros import delegate_custody as custody

ENGINE_VERSION = "3.25.1"  # carries workspaceRoot (3.8.1+) and scope.ephemeral (3.3.7+)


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
    def find_project_id(self, root): return ""
    def project_registration(self, root):
        self.registered.append(root)
        return "prj-1", True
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
    from ouroboros.tools import delegate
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
    handler = next(tool.handler for tool in delegate.get_tools() if tool.name == "delegate_start")
    custody._CUSTODY.clear()
    return ctx, engine, lambda **kw: json.loads(handler(ctx, prompt="Check the component", subagent_id="checker", **kw))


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
