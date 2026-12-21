"""Shared MP4, offline video provider and task fixtures."""
import json
from pathlib import Path

import httpx
import pytest

MP4 = (Path(__file__).parent / "fixtures/media-recovery.mp4").read_bytes()
OR = "https://openrouter.ai/api/v1"
ARGS = {"prompt": "a paper boat crosses a puddle", "model": "openrouter::google/veo-3.1", "duration": 4,
        "resolution": "720p", "aspect_ratio": "16:9", "wait_sec": 0}


def facts(result):
    return json.loads((result.producer_text or result.text).strip().rsplit("\n", 1)[1])


def row(root, attempt):
    from ouroboros import usage_store

    with usage_store.read(root) as txn:
        return txn.attempt(attempt)


class Provider:
    """Answers each physical request from ``script`` and records it; a missing answer fails the test.

    An answer is JSON, MP4 bytes, a whole ``httpx.Response``, or a callable of the request that returns one (what
    happens meanwhile).
    """

    def __init__(self, monkeypatch, script):
        from ouroboros.gateways import video_api

        self.script, self.requests = script, []
        monkeypatch.setattr(video_api, "_client", lambda _timeout: httpx.Client(transport=httpx.MockTransport(self)))

    def __call__(self, request):
        key = (request.method, request.url.path + (f"?{request.url.query.decode()}" if request.url.query else ""))
        self.requests.append(key)
        answers = self.script.get(key)
        assert answers, f"unexpected provider request {key}"
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        answer = answer(request) if callable(answer) else answer
        if isinstance(answer, httpx.Response):
            return answer
        if isinstance(answer, bytes):
            return httpx.Response(200, content=answer, headers={"content-type": "video/mp4"})
        return httpx.Response(202 if request.method == "POST" else 200, json=answer)


def job(job="job_1", status="pending", **extra):
    return {"id": job, "status": status, **extra}


def done(job_id="job_1", cost=0.41, **extra):
    usage = {} if cost is None else {"usage": {"cost": cost, "is_byok": False}}
    return job(job_id, "completed", unsigned_urls=[f"{OR}/videos/{job_id}/content?index=0"], **usage, **extra)


def openrouter(monkeypatch, *polls, create=None):
    """POST /videos answers ``create`` (a pending job with its polling URL); GETs answer ``polls`` in turn."""
    return Provider(monkeypatch, {
        ("POST", "/api/v1/videos"): [create or job(polling_url=f"{OR}/videos/job_1")],
        ("GET", "/api/v1/videos/job_1"): list(polls) or [done()],
        ("GET", "/api/v1/videos/job_1/content?index=0"): [MP4]})


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-secret")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *args, **kwargs: (True, ""))  # no paid Safety model
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda *args: pytest.fail("unexpected real HTTP"))


def context(tmp_path, task_id="video-task"):
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    workspace, repo = tmp_path / "workspace", tmp_path / "repo"
    workspace.mkdir(exist_ok=True)
    repo.mkdir(exist_ok=True)
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "drive", task_id=task_id,
                      workspace_root=workspace, workspace_mode="external")
    write_task_result(ctx.drive_root, task_id, STATUS_RUNNING, chat_id=0)
    registry = ToolRegistry(repo_dir=repo, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    return registry, ctx
