"""A review seat's run as this host keeps it, and that run's engine as a pure collector meets it.

Shared by the collector's own tests and the planning organ's. The records are made by the real custody writers; the
engine is a double that names every call it gets and fails the test on one a pure collection never makes.
"""
from __future__ import annotations

import dataclasses
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody
from ouroboros.gateways.claudexor import ClaudexorUnavailable

RUN, TOKEN, STORE, COPY = "run-live", "inv-op-session", "synthetic-store", "/synthetic/copy"
KEPT = "The plan names no rollback step."
GONE = {"pid": 2_000_000_001, "session": "synthetic-gone"}


def _dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def exited_controller(monkeypatch):
    """Double only the OS's PID observation for fixture seats, leaving controller classification real."""
    from ouroboros import platform_layer

    probe = platform_layer.pid_provably_gone
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda pid: pid == GONE["pid"] or probe(pid))


def unanswered_open():
    return ClaudexorUnavailable("daemon_unreachable", "fixture", observation_timeout=True,
                                observation_reason="daemon_unreachable")


class ObservingGateway:
    """The owned daemon as the collector may see it: reads only."""

    engine_ref = None  # The owned engine carries no remote or work-engine binding.

    def __init__(self, detail, calls):
        self.detail, self.calls = detail, calls

    def get_run(self, run_id, *, timeout_sec=None):
        self.calls.append(("get_run", run_id))
        if isinstance(self.detail, Exception):
            raise self.detail
        return self.detail

    def get_run_artifact(self, run_id, path):
        self.calls.append(("artifact", path))
        return b""

    def close(self):
        self.calls.append(("close",))

    def __getattr__(self, name):
        pytest.fail(f"pure collection called gateway.{name}")


def kept_session_final(root, request, slot, operation, *, run_id=RUN, token=TOKEN, text=KEPT, store=STORE, observed=True,
                       body=None, start=None, started=None, shape=None, summary=None, primary=None):
    """A session seat's run as this host keeps it once it saw the run finish whole, by the real writers: START, STARTED
    and the retained terminal, in the shape and authority production grants such a seat. Each mapping changes facts of
    one of them (a terminal fact of None is absent). Returns the run's custody entry and that terminal."""
    from ouroboros import delegate_custody_current as current
    from ouroboros.delegate_collection import observe_run
    from ouroboros.delegate_registration_policy import INVESTIGATION_AUTHORITY
    from ouroboros.review_session_custody import bind_review_session_run
    from ouroboros.subagents import delegated_run_shape

    task, access = request.task_id, slot.session_access or "readonly"
    route, _, model = slot.session_target.partition("=")
    granted = delegated_run_shape(False, access)
    live = {"isolation": granted.isolation, "delegated": granted.delegated} if granted.investigation else {}
    seat = {"task_id": task, "root_task_id": task, "invocation_id": token, "idempotency_key": token, **(
        {"authority_source": INVESTIGATION_AUTHORITY, "execution_root": COPY, "target_root": str(root)} if live else {})}
    assert custody.record_start_requested(root, **{
        **seat, "run_id": "", "surface": request.surface, "slot_id": slot.slot_id, "operation_id": operation,
        "max_seconds": 0, "route": route, "project_id": "", "project_owned": False, "handshake_store_id": STORE,
        "store_identity_unproven": True, **(start or {}), "request": {
            "prompt": "the question", "harnesses": [route], "access": access, "mode": granted.mode,
            "scope": {"kind": "project", "root": str(root)},
            **({"execution": {**live, "workspaceRoot": COPY}} if live else {}), **(body or {})}})
    _entry, durable = bind_review_session_run(
        custody, root, None, {"runId": run_id, "storeId": store}, route=SimpleNamespace(route_id=route, model=model, effort=""),
        shape=dataclasses.replace(granted, **(shape or {})), seconds=0,
        coordinates={"root": str(root), "surface": request.surface, "slot_id": slot.slot_id}, **{
            **seat, "run_id": run_id, "source": "review_substrate", "category": f"{request.surface}_review",
            "review_slot_id": slot.slot_id, **(started or {})})
    assert durable
    kept = {"summary": {"runId": run_id, "state": "succeeded", "spendUsd": 0.25, "spendEstimated": False,
                        "effectiveAccess": access},
            "lastSeq": 4, "primaryOutput": {"text": text, "bytes": len(text.encode()), "truncated": False},
            "finalSummary": "The engine's own summary."}
    for part, change in (("summary", summary or {}), ("primaryOutput", primary or {})):
        kept[part] = {key: value for key, value in {**kept[part], **change}.items() if value is not None}
    assert not observed or observe_run(root, current.run(root, run_id), kept)
    return current.run(root, run_id), kept


def _engine(monkeypatch, door="opening", answer=None, store=STORE):
    """The run's own engine: ``answer`` (raised when it is a failure; by default nothing at all came back) at its
    ``opening`` or its ``run_read``. Returns every call made to it."""
    calls = []
    if answer is None:
        answer = unanswered_open()

    def handshake(*_args, **_kwargs):
        calls.append(("handshake",))
        if door == "opening":
            raise answer
        gateway = ObservingGateway(answer, calls)
        gateway.store_identity = store
        return gateway
    for name in ("claudexor_daemon.read_owned_gateway", "execution_domain.bound_gateway"):
        monkeypatch.setattr(f"ouroboros.{name}", handshake)
    return calls
