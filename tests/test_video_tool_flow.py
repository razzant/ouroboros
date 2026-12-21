"""Video tools through the real registry, executor and the task's own money and artifact files.

Invariant: a paid create that outlives its tool timeout stays findable by ``recover_video()`` and is collected by
GET from its own receipt, and each identical take is its own paid attempt (own id, own bill, own clip). Only the
provider is synthetic: an in-process OpenRouter ``/api/v1/videos`` peer behind httpx's transport, so no socket
opens and no credential or paid call exists. The handlers' own cases and the permission cases live elsewhere.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from ouroboros import loop_tool_execution as execution
from ouroboros import model_wait, usage_accounting, usage_store
from ouroboros.gateways import video_api
from ouroboros.task_pacing import effective_finalization_reserve_sec
from ouroboros.task_results import STATUS_RUNNING, write_task_result
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests._video_fixture import MP4

_BASE = "https://openrouter.ai/api/v1"
_CLAMP_SEC = 15  # the near-deadline bound a timed-out call meets: the real clamp, without its wall-clock wait
_ARGS = {"prompt": "a paper boat crosses a puddle", "model": "openrouter::google/veo-3.1",
         "duration": 4, "resolution": "720p", "aspect_ratio": "16:9", "wait_sec": 0}
_WIRE = {"model": "google/veo-3.1", "prompt": _ARGS["prompt"], "duration": 4,
         "resolution": "720p", "aspect_ratio": "16:9"}


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-secret")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *args, **kwargs: (True, ""))  # no paid Safety model
    monkeypatch.setattr(video_api, "env_proxies_configured", lambda: False, raising=False)  # the patched transport serves
    # A missed mock must not become a paid network call.
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda *args: pytest.fail("unexpected real HTTP"))


@pytest.fixture
def ctx(tmp_path):
    # An external workspace must not overlap the fixture repo or the drive: the registry refuses such a task.
    workspace, repo = tmp_path / "workspace", tmp_path / "repo"
    workspace.mkdir()
    repo.mkdir()
    return ToolContext(repo_dir=repo, drive_root=tmp_path / "drive", task_id="video-task",
                       workspace_root=workspace, workspace_mode="external")


class _Provider:
    """The OpenRouter video API as a peer behind the transport; every physical request is recorded.

    Take n is ``job_n`` with its own MP4 bytes and its own bill, so a take, its clip and its cost cannot be
    mistaken for another's. ``hold_create`` pauses the first POST inside the transport, as a slow provider does.
    """

    def __init__(self, hold_create=False, status_in_create=True):
        self.requests, self.bodies, self.jobs, self.hold_create = [], [], {}, hold_create
        self.status_in_create = status_in_create
        self.entered, self.release = threading.Event(), threading.Event()
        self.create_worker = None

    def send(self, request):
        assert request.url.host == "openrouter.ai" and "fixture-secret" in request.headers.get("authorization", ""), request.url
        self.requests.append((request.method, request.url.path, request.url.query.decode()))
        if request.method == "POST":
            self.bodies.append(json.loads(request.content))
            job, take = f"job_{len(self.bodies)}", len(self.bodies)
            tag = f"take-{take}".encode()
            self.jobs[job] = (MP4 + (8 + len(tag)).to_bytes(4, "big") + b"free" + tag, 0.25 * take)
            if self.hold_create and take == 1:
                self.create_worker = threading.current_thread()
                self.entered.set()
                assert self.release.wait(60), "test did not release its paused create"
            receipt = {"id": job, "polling_url": f"{_BASE}/videos/{job}"}
            if self.status_in_create:
                receipt["status"] = "pending"
            return httpx.Response(202, json=receipt)
        job, _, tail = request.url.path.removeprefix("/api/v1/videos/").partition("/")
        mp4, cost = self.jobs[job]
        if tail == "content":
            return httpx.Response(200, content=mp4, headers={"content-type": "video/mp4"})
        return httpx.Response(200, json={"id": job, "status": "completed",
                                         "unsigned_urls": [f"{_BASE}/videos/{job}/content?index=0"], "usage": {"cost": cost, "is_byok": False}})


def _serve(monkeypatch, provider):
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda _transport, request: provider.send(request))
    return provider


def _facts(result):
    text = result if isinstance(result, str) else (result.producer_text or result.text)
    return json.loads(text.strip().rsplit("\n", 1)[1])


def _ledger(root):
    return [(row["attempt_id"], row["revision"], row["state"]) for row in usage_accounting.read_usage_records(root)]


def _row(root, attempt_id):
    with usage_store.read(root) as txn:
        return txn.attempt(attempt_id)


def _timed_out_create(ctx, monkeypatch, provider, during):
    """generate_video through the real clamp, executor and wait owner. The caller's wait ends while the provider
    still holds the create; ``during`` looks at the world then, and the abandoned worker is joined before return."""
    from ouroboros import config

    write_task_result(ctx.drive_root, ctx.task_id, STATUS_RUNNING, chat_id=0)
    monkeypatch.setattr(config, "get_task_abs_ceiling_sec", lambda: 7200)
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    task = {"id": ctx.task_id}
    # Stay inside the integer clamp bucket even when two clock reads share a tick.
    deadline = datetime.now(timezone.utc) + timedelta(seconds=effective_finalization_reserve_sec(ctx) + _CLAMP_SEC + 0.5)
    ctx.task_metadata["deadline_at"] = task["deadline_at"] = deadline.isoformat()
    assert execution._get_tool_timeout(registry, "generate_video", dict(_ARGS)) == _CLAMP_SEC  # not the tool's own window
    call = {"id": "create", "function": {"name": "generate_video", "arguments": json.dumps(_ARGS)}}

    def expire(future, _timeout):  # the caller leaves once the worker is inside the held exchange
        assert provider.entered.wait(10), "the worker never reached the provider"
        assert not future.done(), "the create must still be held when the caller leaves"
        raise TimeoutError("injected expiry while the provider holds the create")

    started = time.monotonic()
    with model_wait.task_model_wait_scope(task=task, drive_root=ctx.drive_root, event_queue=None, worker_slot_held=False) as owner:
        try:
            with monkeypatch.context() as wait:
                wait.setattr(execution, "future_result", expire)
                result = execution._execute_with_timeout(registry, call, ctx.drive_root / "logs", _CLAMP_SEC, ctx.task_id)
            elapsed = time.monotonic() - started
            assert owner.control_reason() is None, "the tool's own bound must not end the task"
            seen = during(registry)
        finally:
            provider.release.set()
            if (worker := provider.create_worker) is not None:
                worker.join(30)
                assert not worker.is_alive(), "the held create's worker did not settle"
    ctx.task_metadata.pop("deadline_at")
    return registry, result, elapsed, seen


def _discover(registry, ctx, provider):
    """recover_video() without arguments through the real executor: it reads, and sends or settles nothing."""
    frozen = (len(provider.requests), _ledger(ctx.drive_root))
    call = {"id": "list", "function": {"name": "recover_video", "arguments": "{}"}}
    listed = execution._execute_with_timeout(registry, call, ctx.drive_root / "logs", 30, ctx.task_id)
    assert listed["result_meta"]["tool_result_code"] == "OK", listed["result"]
    messages = []
    execution.process_tool_results([listed], messages, {"reasoning_notes": [], "tool_calls": []}, lambda _text: None, tools=registry)
    assert (len(provider.requests), _ledger(ctx.drive_root)) == frozen
    return _facts(messages[-1]["content"])


@pytest.mark.parametrize("status_in_create", [True, False], ids=["pending", "202-without-status"])
def test_create_outliving_its_tool_timeout_is_listed_then_collected_by_get_without_a_second_charge(
    ctx, monkeypatch, status_in_create,
):
    provider = _serve(monkeypatch, _Provider(hold_create=True, status_in_create=status_in_create))
    registry, result, elapsed, (found, held) = _timed_out_create(
        ctx, monkeypatch, provider, lambda registry: (_discover(registry, ctx, provider), _ledger(ctx.drive_root)))
    # The executor names no attempt and claims no outcome; the listing is how the take is found again.
    assert result["result_meta"]["tool_result_code"] == "TOOL_TIMEOUT" and elapsed < _CLAMP_SEC + 5, result["result"][:240]
    [listed] = found["attempts"]
    request_id = listed["attempt_id"]
    assert "video_attempt_id" not in result["tool_result"].meta and request_id not in result["result"]
    assert not found.get("next_after_request_id")
    assert [(attempt, state) for attempt, _revision, state in held] == [(request_id, "dispatched")]  # still with the provider
    # The abandoned worker finished its one create. The take stays open until a bill is observed.
    [(attempt, _revision, state)] = _ledger(ctx.drive_root)
    assert attempt == request_id and state in {"dispatched", "unresolved"}
    assert provider.requests == [("POST", "/api/v1/videos", "")]

    created = len(provider.requests)
    call = {"id": "collect", "function": {"name": "recover_video", "arguments": json.dumps({
        "request_id": request_id, "wait_sec": 0})}}
    collected = execution._execute_with_timeout(registry, call, ctx.drive_root / "logs", 30, ctx.task_id)["tool_result"]
    assert collected.code == "OK", collected.text
    facts, (mp4, cost) = _facts(collected), provider.jobs["job_1"]
    assert facts["request_id"] == collected.meta["video_attempt_id"] == request_id
    assert collected.meta["artifact_registered"] is True
    assert collected.meta["video_origin_invocation_id"] == result["invocation_id"]
    # Collection is GET alone, the job and then its media: the held create is never sent again.
    assert provider.requests[created:] == [("GET", "/api/v1/videos/job_1", ""), ("GET", "/api/v1/videos/job_1/content", "index=0")]
    clip = facts["video"]
    assert Path(clip["absolute_path"]).read_bytes() == mp4 and clip["sha256"] == hashlib.sha256(mp4).hexdigest()
    assert (facts["actual_cost_usd"], facts["cost_final"]) == (cost, True)
    row = _row(ctx.drive_root, request_id)
    assert (row["state"], row["cost_usd"], row["cost_final"]) == ("settled", cost, True)
    # A collected take is answered from the task's own receipt and file: nothing more reaches the provider.
    assert _facts(registry.execute_result("recover_video", {"request_id": request_id}))["video"] == clip
    assert len(provider.requests) == created + 2 and len(_ledger(ctx.drive_root)) == 1
    assert not ctx.pending_events  # retaining a clip is not sending it to the room


def test_identical_takes_are_separate_attempts_billed_to_the_budget_root_and_kept_in_the_child(monkeypatch, tmp_path):
    from ouroboros.artifacts import collect_task_artifact_records, task_artifact_dir_path
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.headless import copy_child_task_result, prepare_task_drive

    parent, workspace, repo, tid = tmp_path / "canonical", tmp_path / "workspace", tmp_path / "repo", "video-child"
    workspace.mkdir()
    repo.mkdir()
    child = prepare_task_drive(parent, tid, "empty")  # the clips live here; the task's money lives on the parent's drive
    ctx = ToolContext(repo_dir=repo, drive_root=child, budget_drive_root=str(parent), task_id=tid, workspace_root=workspace,
                      workspace_mode="external", task_metadata={"parent_task_id": "parent", "delegation_role": "subagent"},
                      task_constraint=TaskConstraint(mode="acting_subagent", surface="external_workspace",
                                                     write_root=str(workspace), allow_enable=False))
    registry = ToolRegistry(repo_dir=repo, drive_root=child)
    registry.set_context(ctx)
    provider = _serve(monkeypatch, _Provider())
    # The same request twice: a repeat is a new take, neither refused as a duplicate nor merged with the first.
    ids = [_facts(registry.execute_result("generate_video", dict(_ARGS)))["request_id"] for _ in range(2)]
    assert len(set(ids)) == 2 and [method for method, _path, _query in provider.requests] == ["POST", "POST"]  # create never polls
    assert provider.bodies[0] == provider.bodies[1] and {key: provider.bodies[0].get(key) for key in _WIRE} == _WIRE
    assert [row["attempt_id"] for row in _facts(registry.execute_result("recover_video", {}))["attempts"]] == ids[::-1]

    clips = [_facts(registry.execute_result("recover_video", {"request_id": request_id})) for request_id in ids]
    (mp4s, costs) = zip(*(provider.jobs[f"job_{take}"] for take in (1, 2)))
    assert [(clip["request_id"], clip["actual_cost_usd"], clip["cost_final"]) for clip in clips] == [(i, c, True) for i, c in zip(ids, costs)]
    assert [Path(clip["video"]["absolute_path"]).read_bytes() for clip in clips] == list(mp4s)
    assert all(Path(clip["video"]["absolute_path"]).resolve().parent == task_artifact_dir_path(child, tid).resolve() for clip in clips)
    # Each take is billed once, to the canonical drive that owns the task's money.
    billed = [(row["attempt_id"], row["state"], row["cost_usd"], row["cost_final"]) for row in usage_accounting.read_usage_records(parent)]
    assert sorted(billed) == sorted((i, "settled", c, True) for i, c in zip(ids, costs))
    assert provider.requests.count(("POST", "/api/v1/videos", "")) == 2
    # The parent receives both clips with the child's result.
    write_task_result(child, tid, "completed", artifacts=collect_task_artifact_records(child, tid), artifact_status="ready")
    kept = [row for row in copy_child_task_result(parent, {"id": tid, "drive_root": str(child)})["artifacts"] if row["kind"] == "generated_video"]
    assert sorted(Path(row["path"]).read_bytes() for row in kept) == sorted(mp4s) and all(row["immutable"] for row in kept)
    assert all(Path(row["path"]).parent == task_artifact_dir_path(parent, tid) for row in kept)


def test_exhausted_budget_fence_reaches_the_loop_before_any_provider_request(ctx, monkeypatch):
    provider = _serve(monkeypatch, _Provider())
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    write_task_result(ctx.drive_root, "parent-task", STATUS_RUNNING, root_task_id="parent-task")  # the task's real root
    scope = usage_accounting.UsageScope(drive_root=ctx.drive_root, task_id=ctx.task_id, root_task_id="parent-task", root_limit_usd=0)
    call = {"id": "fenced", "function": {"name": "generate_video", "arguments": json.dumps(_ARGS)}}
    # The refusal is the loop's own budget rail, not a tool text: a fenced take is neither sent nor a billed unknown.
    with usage_accounting.usage_scope(scope), pytest.raises(usage_accounting.BudgetExceeded):
        execution.handle_tool_calls([call], registry, ctx.drive_root / "logs", ctx.task_id, object(), [], {"tool_calls": []}, lambda _text: None)
    assert provider.requests == []
