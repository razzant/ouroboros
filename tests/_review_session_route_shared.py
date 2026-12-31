"""Offline fixtures shared by the agent-session review-route suites.

Split out of ``tests/test_review_agent_session_route.py`` when that module was
divided by theme; the fixtures are verbatim (owner test rule: cheap, weak, no
live harness). A FakeGateway stands in for the Claudexor /v2 control plane with
the same semantics the real engine documents and a FakeLLM answers the one
sanctioned light-model extraction call. The autouse transport fixture rides
along so every sibling suite keeps patching the owned gateway it was written
against instead of silently reaching a real one.
"""

import json
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody
from ouroboros.gateways.claudexor import ClaudexorGateway
from ouroboros.owner_continue import binding_sha
from ouroboros.review_execution import (
    REVIEW_SESSION_ROUTE_ENV,
    ReviewRouteKind,
)
from ouroboros.review_substrate import (
    ReviewRequest,
    ReviewSlot,
)
from ouroboros.task_results import write_task_result
from ouroboros.task_store import patch_document
from tests._socket_seal import block_network_except_socketpair


@pytest.fixture(autouse=True)
def _owned_gateway_uses_each_test_transport(monkeypatch):
    from ouroboros import claudexor_daemon
    from ouroboros.gateways import claudexor as gateway_module

    monkeypatch.setattr(
        claudexor_daemon,
        "ensure_owned_gateway",
        lambda: gateway_module.ClaudexorGateway(),
    )

# ---------------------------------------------------------------------------
# Offline fixtures
# ---------------------------------------------------------------------------

def _terminal_detail(text, *, state="succeeded", conformance="", truncated=False,
                     path="", reported_bytes=None, model="fake-small"):
    summary = {
        "state": state,
        "model": model,
        "spendUsd": 0.0,
        "spendEstimated": False,
    }
    if conformance:
        summary["outputConformance"] = conformance
    primary = {"text": text, "truncated": truncated}
    if path:
        primary["path"] = path
    if reported_bytes is not None:
        primary["bytes"] = reported_bytes
    return {"summary": summary, "primaryOutput": primary, "lastSeq": 3}

class FakeGateway:
    """The /v2 surface the executor drives, with recorded evidence."""

    instances = []
    catalog_entry = {}
    manifest_capabilities = {}
    detail = {}
    # Optional scripted behaviors.
    start_error = None            # exception raised on the FIRST start only
    poll_error = None             # exception raised on the FIRST terminal read only
    artifact_bytes = None
    artifact_error = None
    nonterminal = False
    project_unregistered = False
    telemetry = None
    run_dir = None

    def __init__(self, *args, **kwargs):
        FakeGateway.instances.append(self)
        self.start_requests = []
        self.start_keys = []
        self.cancels = []
        self.artifact_gets = []
        self.health_asked = []
        self.run_gets = []
        self.project_lookups = []
        self.registrations = []
        self.removals = []
        self.engine_version = "3.3.7"

    @classmethod
    def reset(cls):
        # Faithful to the real /v2 split: the agent-capability catalog row
        # (CatalogHarness) carries NO transport flags — json_schema_output and
        # interactive live only on the /v2/harnesses row's manifest. A fixture
        # that invents a catalog flag would keep alive exactly the dead read
        # this suite exists to catch.
        cls.instances = []
        cls.catalog_entry = {
            "id": "fake-review", "enabled": True, "status": "ok",
            "accessProfilesSupported": ["readonly", "workspace_write"],
        }
        cls.manifest_capabilities = {"json_schema_output": True}
        cls.detail = _terminal_detail('{"findings": []}', conformance="passed")
        cls.start_error = None
        cls.poll_error = None
        cls.artifact_bytes = None
        cls.artifact_error = None
        cls.nonterminal = False
        cls.project_unregistered = False
        cls.telemetry = None
        cls.run_dir = None

    def handshake(self, **_kw):
        return {"compatible": True, "protocolMajor": 3, "engine": {"version": self.engine_version}}

    def agent_capabilities(self):
        return {"harnesses": [dict(FakeGateway.catalog_entry)]}

    def harnesses(self):
        return [{
            "id": FakeGateway.catalog_entry["id"],
            "status": FakeGateway.catalog_entry.get("status", "ok"),
            "manifest": {"capabilities": dict(FakeGateway.manifest_capabilities)},
        }]

    def quota_snapshots(self):
        return []

    def find_project_id(self, root):
        self.project_lookups.append(root)
        if root in self.registrations:  # what this engine registered it lists from then on
            return "proj-new"
        return "" if FakeGateway.project_unregistered else "proj-1"

    def register_project(self, root):
        self.registrations.append(root)
        return "proj-new"

    def remove_project(self, project_id):
        self.removals.append(project_id)
        return {"projectId": project_id, "registryRemoved": True}

    def start_run(self, request, *, idempotency_key=""):
        self.start_requests.append(dict(request))
        self.start_keys.append(str(idempotency_key))
        if FakeGateway.start_error is not None:
            exc = FakeGateway.start_error
            FakeGateway.start_error = None
            raise exc
        return {"runId": "run-1", "runDir": "/tmp/fake-run"}

    def get_run(self, run_id, **_kw):
        self.run_gets.append(run_id)
        if FakeGateway.poll_error is not None:
            exc = FakeGateway.poll_error
            FakeGateway.poll_error = None
            raise exc
        if FakeGateway.nonterminal:
            return {"summary": {"state": "running"}, "lastSeq": 1}
        detail = json.loads(json.dumps(FakeGateway.detail))
        if self.run_dir is not None:
            telemetry = FakeGateway.telemetry
            if telemetry is None:
                telemetry = {"run_id": run_id, "final_attempt_id": "a01", "attempts": [{
                    "attempt_id": "a01", "harness_id": "fake-review",
                    "observed_model": detail.get("summary", {}).get("model"), "profile_id": None,
                }]}
            final = self.run_dir / "final"
            final.mkdir(parents=True, exist_ok=True)
            # JSON is a YAML subset: same separate artifact as the real engine.
            (final / "telemetry.yaml").write_text(json.dumps(telemetry), encoding="utf-8")
            detail.setdefault("summary", {})["runDir"] = str(self.run_dir)
        return detail

    def get_run_artifact(self, run_id, path):
        self.artifact_gets.append((run_id, path))
        if FakeGateway.artifact_error is not None:
            raise FakeGateway.artifact_error
        return FakeGateway.artifact_bytes or b""

    def cancel_run(self, run_id, *, reason=""):
        self.cancels.append((run_id, reason))
        return {"accepted": True}

    def close(self):
        pass

class FakeLLM:
    """Answers only the light-model extraction call."""

    def __init__(self, reply="[]"):
        self.reply = reply
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return {"content": self.reply}, {"prompt_tokens": 5, "completion_tokens": 2, "cost": 0.0001}

@pytest.fixture()
def fake_route(monkeypatch, tmp_path):
    FakeGateway.reset()
    FakeGateway.run_dir = tmp_path / "review-run"
    monkeypatch.setattr("ouroboros.gateways.claudexor.ClaudexorGateway", FakeGateway)
    monkeypatch.setenv(REVIEW_SESSION_ROUTE_ENV, "fake-review=fake-small:low")
    # ABI-10: the phase-5 per-row route envs are retired and IGNORED; nothing
    # to clear — rows built from plain model lists are pinned api_chat.
    # Custody memoization is process-local; a stale entry from another test's
    # run-1 would confuse ownership replay.
    custody._CUSTODY.clear()
    return FakeGateway


@pytest.fixture
def sealed(monkeypatch):
    block_network_except_socketpair(monkeypatch, lambda *_a, **_kw: pytest.fail("unexpected network access"))


@pytest.fixture
def engine(monkeypatch, fake_route):
    """Count reads across headroom, the real input-limit projection and request preparation."""
    gateway = FakeGateway()
    gateway.engine_build_sha = "a" * 40
    gateway.ask_input_limits = ClaudexorGateway.ask_input_limits.__get__(gateway)
    gateway.catalog_reads = []
    gateway.tiers = ["standard", "economy", "fast"]
    gateway.catalog_entry.update(promptCacheTtls=["1h"], inputLimits=[{
        "scope": "turn_text", "unit": "unicode_scalars", "limit": 91_000, "source": "fixture",
        "verified_against": "engine v1", "askPromptBudget": {"shape": "ordinary_initial_attempt",
                                                           "engineOverheadMax": 1000}}])

    def capabilities():
        gateway.catalog_reads.append(True)
        return {"runControlKeys": ["strictModel", "promptCacheTtl"], "harnesses": [
            {"id": "other", "processingPreferences": ["standard", "economy", "fast"]},
            {**gateway.catalog_entry, "processingPreferences": gateway.tiers}]}

    gateway.agent_capabilities = capabilities
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "1h")
    monkeypatch.setattr("ouroboros.execution_domain.native_gateway", lambda **_kw: gateway)
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", lambda: gateway)
    return gateway


def _agent_request(**overrides):
    base = dict(
        surface="scope_review",
        goal="Review the staged change.",
        task_id="t-agent",
        call_type="scope_review",
        session_root="/tmp/fake-repo",
        session_task="Review the staged diff of this repository: run `git diff --cached`.",
    )
    base.update(overrides)
    return ReviewRequest(**base)

def _agent_slot(**overrides):
    base = dict(slot_id="scope_slot_1", model="api/model-a", timeout_sec=30,
                route=ReviewRouteKind.AGENT_SESSION)
    base.update(overrides)
    return ReviewSlot(**base)


def hold_first_observation(monkeypatch, *, timeout=10):
    """Hold the original run at its first read until the caller has seen a pending seat."""
    import threading
    from ouroboros import review_custody

    entered, release, settled = threading.Event(), threading.Event(), threading.Event()
    get_run, settle = FakeGateway.get_run, review_custody._settle_review_attempt

    def delayed(self, *args, **kwargs):
        entered.set()
        assert release.wait(timeout)
        return get_run(self, *args, **kwargs)

    def completed(*args, **kwargs):
        settle(*args, **kwargs)
        settled.set()

    # Let the real worker reach the first read. Only then expire the observer's
    # window, with the response still held until the caller sees the pending seat.
    clock = review_custody.monotonic_now
    window = 30.0

    def observer_now(slot):
        return clock(slot) + (window if entered.is_set() else 0.0)

    monkeypatch.setattr(FakeGateway, "get_run", delayed)
    monkeypatch.setattr(review_custody, "_settle_review_attempt", completed)
    monkeypatch.setattr(review_custody, "_logical_timeout", lambda *_: window)
    monkeypatch.setattr(review_custody, "monotonic_now", observer_now)
    return entered, release, settled


def elapse_during_review_preparation(monkeypatch, elapsed, *, opened=1000.0, slot_id=None):
    """Advance the first request's slot clock during preparation; leave other seats real if named."""
    from ouroboros import effort_evidence, model_wait, review_custody, review_execution, review_substrate

    now = [opened]
    real_now = model_wait.monotonic_now

    def slot_now(review_slot_id=None):
        if slot_id is None:
            return now[0]
        if review_slot_id is None:
            review_slot_id = getattr(model_wait.current_usage_scope(), "review_slot_id", "")
        return now[0] if review_slot_id == slot_id else real_now(review_slot_id)

    readers = (review_custody, review_execution)
    if slot_id is not None:
        readers += (model_wait, review_substrate)
    for reader in readers:
        monkeypatch.setattr(reader, "monotonic_now", slot_now)
    negotiate = effort_evidence.session_prompt_cache_ttl_request

    def timed(*args, **kwargs):
        facts = negotiate(*args, **kwargs)
        now[0] = opened + elapsed
        return facts

    monkeypatch.setattr(effort_evidence, "session_prompt_cache_ttl_request", timed)


def _run_session_directly(tmp_path, **overrides):
    """Call the shared session runner with explicit knobs (the B-class surface)."""
    from ouroboros.review_execution import (
        SessionInvocation, run_delegated_review_session,
    )

    invocation = dict(task_id="t-b", surface="scope_review", slot_id="scope_slot_1",
                      timeout_sec=30)
    kwargs = dict(prompt="review this", root="/tmp/fake-repo", custody_drive=tmp_path)
    for key in list(overrides):
        if key in ("task_id", "surface", "slot_id", "timeout_sec", "logical_key_extra",
                   "output_schema", "session_route", "instructions", "retry_state",
                   "operation_id", "pending_invocation_checkpoint"):
            invocation[key] = overrides.pop(key)
    kwargs.update(overrides)
    return run_delegated_review_session(invocation=SessionInvocation(**invocation), **kwargs)


def _record_pending_review_invocation(
    drive_root, *, invocation_id: str, task_id: str = "t-b", request=None, **facts,
):
    route_id = "fake-review"
    body = request or {
        "prompt": "review this",
        "instructions": "stored review instructions",
        "authPreference": "subscription",
        "mode": "ask",
        "access": "readonly",
        "scope": {"kind": "project", "root": "/tmp/fake-repo"},
        "harnesses": [route_id],
        "primaryHarness": route_id,
        "maxSeconds": 30,
        "model": "fake-small",
        "effort": "low",
    }
    assert custody.record_start_requested(
        drive_root, run_id="", task_id=task_id,
        idempotency_key="stored-logical-key", invocation_id=invocation_id,
        max_seconds=30, request=body, project_id="proj-owned",
        project_owned=True, route=route_id, surface="scope_review",
        slot_id="scope_slot_1", **facts,
    )


def _deciding_operation(**facts):
    """The bound review operation of a selected continuation: the deciding task owns its controls."""
    author = SimpleNamespace(task_id="deciding-task", root_task_id="deciding-task", drive_root=facts.pop("root"))
    return SimpleNamespace(continuation_author=author, continuation_pause_seen=facts.get("paused", False),
                           control_state=facts.get("state", ""),
                           control=lambda *, strict_current=False, propagate_busy=False: facts.get("control"))


SUCCESSOR = "synthetic-successor"


def _child(canonical, task):
    root = canonical / "state" / "headless_tasks" / task / "data"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _successor(a, canonical, predecessor, root, *, separate=True, link="valid", successor=SUCCESSOR):
    write_task_result(canonical, predecessor, "completed", chat_id=7)
    write_task_result(canonical, successor, "running", chat_id=7)
    binding = {"successor_task_id": successor}
    patch_document(canonical, successor, lambda row: {**row, "metadata": {**(row.get("metadata") or {}),
        "continuation": {"predecessor_task_id": predecessor}}})
    if link != "missing":
        patch_document(canonical, predecessor, lambda row: {**row, "continued_by": {
            "successor_task_id": successor, "binding": binding,
            "binding_sha256": binding_sha(binding) if link == "valid" else "tampered", "state": "admitted"}})
    a.ctx.task_id = successor
    a.ctx.drive_root = _child(canonical, successor) if separate else root
    return a.ctx.drive_root
