"""Shared fixtures of a delegated session's start and its live door: ``_delegate_start`` against a stub engine and
the run's settlement (``_start``, ``_settle``), the message gateway that records every wire call (``_Stub``,
``_install``) and one open run with a durable start (``_open_run``)."""
from __future__ import annotations

import json
import queue

from ouroboros import delegate_custody as custody
from tests._delegated_transport_shared import _delegating_ctx

ROUTE = "some-route"
LIMIT = "subscription_window_exhausted"


def _start(tmp_path, monkeypatch, *, acting, run_id, prompt="finish the remaining work", start_kwargs=None,
           capabilities=("continueFrom",), engine_version="3.22.0", start_error=None, task_id=None, access=None,
           harness_row=None, prepare=None, lookup=None, staging=None):
    """Run _delegate_start against a stub engine; returns (last request, payload, ctx, calls).
    ``harness_row`` adds fields to the route's catalog row (a negotiated access-control grant);
    ``prepare`` shapes the starter's context before the start (what it holds of my human's words).
    ``staging``: a callable ``(recovering, before_post)`` makes the stub a stand-in for a staging remote engine: it runs
    after the start is requested and before the POST, as ``RemoteEngineGateway.start_run`` does between staging and
    its POST. A ``ClaudexorUnavailable`` it raises is marked ``unsent`` as that gateway's cleanup would
    (``remote_engines.start_run``; its real cleanup is tested in ``test_remote_start_outcome``)."""
    import ouroboros.tools.delegate as delegate
    from ouroboros.gateways import claudexor as gw

    calls = []

    class _Stub:
        def handshake(self, **_kw): return {}
        def agent_capabilities(self, **_kw):
            return {"runControlKeys": list(capabilities), "harnesses": [{
                "id": "some-route", "enabled": True, "status": "ok",
                "accessProfilesSupported": ["readonly", "workspace_write"], **(harness_row or {})}]}
        def quota_snapshots(self): return []
        def find_project_id(self, root): return "prj-existing"
        def register_project(self, root): return "prj-new"
        def remove_project(self, project_id): return {}
        def start_run(self, request, *, idempotency_key="", recovering=False, before_post=None):
            if staging is not None:
                try:
                    staging(recovering, before_post)
                except gw.ClaudexorUnavailable as exc:
                    exc.unsent = True
                    raise
            calls.append(request)
            if start_error is not None:
                raise start_error
            return {"runId": run_id, "runDir": f"/tmp/{run_id}"}
        def close(self): pass

    _Stub.engine_version = engine_version
    _Stub.stages_workspace = staging is not None
    if lookup is not None:
        _Stub.operations = lambda self: [{"method": "POST", "path": "/v2/runs/lookup"}]
        _Stub.lookup_run = staticmethod(lookup)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "some-route=weak-model:low")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "snap_root"))
    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: _Stub())
    delegate._CUSTODY.clear()
    ctx = _delegating_ctx(tmp_path, acting=acting, task_id=task_id or f"t-nanny-{'write' if acting else 'read'}")
    if prepare is not None:
        prepare(ctx)
    if access is None:
        result = delegate._delegate_start(ctx, prompt, **(start_kwargs or {}))
    else:
        from ouroboros import subagent_runtime, subagents
        from tests._delegated_transport_shared import _transport_snapshot

        monkeypatch.setattr(delegate, "prepare_delegate_start_actor", subagent_runtime.prepare_delegate_start_actor)
        result = subagent_runtime.exact_start(ctx, prompt, {
            "snapshot": _transport_snapshot(subagents.get_subagent_harness()),
            "access": access, **(start_kwargs or {})})
    payload = json.loads(result.text)
    delegate._CUSTODY.clear()
    return (calls[-1] if calls else None), payload, ctx, calls


def _settle(tmp_path, run_id, task_id, *, state="failed", reason=LIMIT):
    assert custody.emit(tmp_path, custody.SETTLED, {"run_id": run_id, "task_id": task_id, "route": ROUTE,
                                                    "state": state, "outcome_reason": reason})
    custody._CUSTODY.clear()


def _row(route_id="some-route", live_input="mid_turn"):
    row = {"id": route_id, "enabled": True, "accessProfilesSupported": ["readonly"]}
    if live_input is not None:
        row["liveInput"] = live_input
    return row


_OPS_WITH_ROUTE = [{"id": "run.message", "method": "POST", "path": "/v2/runs/:id/messages"}]


class _Stub:
    """The gateway as the verb sees it; every wire call is RECORDED."""

    engine_version = "3.16.0"

    def __init__(self, *, result=None, error=None, operations=None, harnesses=None,
                 capability_error=None):
        self.result = result
        self.error = error
        self.operations_rows = _OPS_WITH_ROUTE if operations is None else operations
        self.harnesses = [_row()] if harnesses is None else harnesses
        self.capability_error = capability_error
        self.posts = []
        self.reads = []

    def handshake(self, **_kw):
        return {}

    def operations(self, **_kw):
        self.reads.append("operations")
        if self.capability_error is not None:
            raise self.capability_error
        return list(self.operations_rows)

    def agent_capabilities(self, **_kw):
        self.reads.append("agent_capabilities")
        return {"harnesses": list(self.harnesses)}

    def send_run_message(self, rid, text, *, idempotency_key, expected_attempt_id="",
                         timeout_sec=None):
        self.posts.append({"run_id": rid, "text": text, "key": idempotency_key,
                           "timeout_sec": timeout_sec})
        if self.error is not None:
            raise self.error
        return dict(self.result)

    def close(self):
        pass


def _install(monkeypatch, stub):
    from ouroboros.gateways import claudexor as gw

    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: stub)
    return stub


def _ctx(tmp_path, task_id="t-nanny"):
    """A local read-only helper's tool context under ``tmp_path`` (its drive) with a repository and an event queue."""
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.tools.registry import ToolContext

    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path,
                      task_constraint=TaskConstraint(mode="local_readonly_subagent"))
    ctx.task_id = task_id
    ctx.event_queue = queue.Queue()
    return ctx


def _open_run(tmp_path, run_id, *, task_id="t-nanny", root_task_id="t-root", route_id="some-route", source=""):
    """One run with a durable start, open (the census reads the held rows, never the memo)."""
    from ouroboros import delegate_custody as custody

    entry = custody.RunCustody(run_id=run_id, task_id=task_id, route_id=route_id, model="m", root_task_id=root_task_id,
                               project_id="prj", project_owned=False, source=source)
    assert custody.record_started(tmp_path, entry, shape={
        "access": "readonly", "mode": "ask", "isolation": "", "delegated": False, "root": "/r",
        "max_seconds": 90, "max_seconds_basis": "requested"})
    custody._CUSTODY.clear()
    return entry


# --- a genuine top-level context whose configured session edits one exact skill payload, and its real registry ---


def _payload_ctx(tmp_path, monkeypatch):
    """A genuine TOP-LEVEL context (self_modification profile, no workspace)."""
    from ouroboros.tools.registry import ToolContext

    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "snaps"))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "some-route=weak-model:low")
    configured = {
        "enabled": True,
        "items": [{
            "subagent_id": "payload-session",
            "name": "Payload session",
            "recommended_use": "Edit an exact delegated skill payload.",
            "route": {
                "kind": "agent_session",
                "target_id": "some-route=weak-model",
                "credential_profile_id": "",
            },
            "effort": "low",
            "access": "workspace_write",
        }],
    }
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", json.dumps(configured))
    ctx = ToolContext(repo_dir=repo, drive_root=data)
    ctx.task_id = "t-payload"
    ctx.task_metadata = {"root_task_id": "t-payload"}
    from ouroboros.subagent_runtime import select_subagent_snapshot

    ctx._payload_subagent_snapshot = select_subagent_snapshot(
        {"OUROBOROS_SUBAGENTS": json.dumps(configured)},
        subagent_id="payload-session",
    )[0]
    return ctx


def _registry(tmp_path, monkeypatch, ctx):
    import ouroboros.claudexor_daemon as daemon
    import ouroboros.safety as safety
    from ouroboros.tools.registry import ToolRegistry

    def _no_gateway():
        raise AssertionError("a refused or recorded start must not reach the daemon")

    monkeypatch.setattr(safety, "check_safety", lambda *a, **k: (True, ""))
    monkeypatch.setattr(daemon, "ensure_owned_gateway", _no_gateway)
    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    registry.set_context(ctx)
    return registry
