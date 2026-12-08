"""Contracts for the PLE entry, its isolated settings and evaluator cancellation."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from devtools.benchmarks.common.model_slots import runtime_actor_snapshot
from devtools.benchmarks.ple import make_entry, policy
from devtools.benchmarks.ple import serve as adapter
from devtools.benchmarks.ple.runtime import TrialServer, settings_for
from devtools.benchmarks.ple.vendor import taskbridge

ENV = {
    "MODEL_API": "google-cloud/claude-opus-5-5",
    "MODEL_NAME": "claude-opus-5-5",
    "MODEL_BASE_URL": "http://host.docker.internal:4567/v1/",
    "MODEL_API_KEY": "fixture-only",
}


def model(env=None):
    return policy.Model.from_env(ENV if env is None else env, declared_model=policy.DEFAULT_MODEL)


@pytest.mark.parametrize("changes", [
    {"MODEL_API_KEY": "", "OPENAI_API_KEY": "ambient"},
    {"MODEL_NAME": "gemini-4-neon"},
    {"MODEL_API": "openai/claude-opus-5-5"},
    {"MODEL_BASE_URL": "http://user:token@proxy.internal/v1"},
    {"MODEL_BASE_URL": "https://proxy.internal/v2"},
    {"PLE_EFFORT": "wrong"},
])
def test_model_uses_only_the_organizer_inputs(changes):
    with pytest.raises(ValueError, match="MODEL_|PLE_EFFORT"):
        model(ENV | changes)


def test_fixed_actor_roster_and_exact_compatible_base():
    selected = model()
    settings = settings_for(selected, [])
    assert runtime_actor_snapshot(settings, expected_model=selected.route)["mismatches"] == []
    assert {key for key in settings if key.endswith("_API_KEY")} == {"OPENAI_COMPATIBLE_API_KEY"}
    assert settings["OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"] == selected.base_url
    assert settings["OPENAI_COMPATIBLE_BASE_URL"] == "http://host.docker.internal:4567/v1"
    assert settings["OUROBOROS_EFFORT_MIN"] == settings["OUROBOROS_EFFORT_MAX"] == "max"
    assert settings["OUROBOROS_TASK_REVIEW_MODE"] == "required"
    assert settings["OUROBOROS_STARTER_SKILLS"] == "[]"
    assert settings["OUROBOROS_MAX_WORKERS"] == 2
    assert selected.key not in repr(selected)
    assert "schedule_subagent" not in policy.DISABLED_TOOLS
    assert "delegate_start" in policy.DISABLED_TOOLS


@pytest.mark.parametrize(("seconds", "grace"), [(100, 25), (21600, 120)])
def test_short_task_leaves_an_execution_window(seconds, grace):
    settings = settings_for(model(), [], time_left=seconds)
    assert settings["OUROBOROS_FINALIZATION_GRACE_SEC"] == grace


def test_trial_environment_keeps_proxy_and_uses_disposable_roots(tmp_path, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://egress:3128")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "foreign")
    monkeypatch.setenv("MODEL_API_KEY", "fixture-only")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", "/live/projects")
    monkeypatch.setenv("OUROBOROS_WORKER_START_METHOD", "fork")
    root = tmp_path / "trial"
    root.mkdir()
    server = TrialServer(tmp_path / "repo", root, tmp_path / "node", settings_for(model(), []))
    env = server._env()
    assert env["HTTPS_PROXY"] == "http://egress:3128"
    assert env["NO_PROXY"] == env["no_proxy"] == "127.0.0.1,localhost"
    assert env["OUROBOROS_SUBAGENT_PROJECTS_ROOT"] == str(root / "projects")
    assert env["OUROBOROS_SUBAGENT_WORKTREE_ROOT"] == str(root / "worktrees")
    assert env["OUROBOROS_DEPLOYMENT_POLICY"] == str(tmp_path / "deployment.json")
    assert env["OUROBOROS_MODEL_PROXY_REQUIRED"] == "1"
    assert "ANTHROPIC_API_KEY" not in env
    assert "MODEL_API_KEY" not in env
    assert "OUROBOROS_WORKER_START_METHOD" not in env


def test_entry_manifest_binds_install_and_serve(tmp_path):
    sha = "1" * 40
    target = tmp_path / "entry"
    make_entry.main([str(target), "--source-sha", sha, "--model", "gemini-4-neon"])
    manifest = json.loads((target / "submission.yaml").read_bytes())
    assert manifest["model_api"] == "google-cloud/gemini-4-neon"
    assert manifest["serve"].endswith("{src}/serve.py gemini-4-neon")
    assert sha in manifest["install"]
    assert manifest["env"] == {"PLE_EFFORT": "high"}
    assert sorted(p.name for p in target.iterdir()) == ["install.sh", "serve.py", "submission.yaml"]


def test_mcp_configs_use_only_the_session_relay():
    """App URLs remain on the evaluator side, even when the app name needs a slug."""
    task = {"instruction": "verbatim", "workdir": "/app", "mcp_servers": [
        {"name": "My app", "url": "http://task-container:1234/mcp/"},
        {"name": "my_app", "url": "http://task-container:3456/mcp/"},
    ]}
    session = taskbridge.Session(None, task)
    relay = taskbridge.Relay(session)
    relay.url = "http://127.0.0.1:12345/relay"
    servers = policy.mcp_servers(relay)
    assert len({row["id"] for row in servers}) == 3
    assert servers[0]["env"]["TASK_WORKDIR"] == "/app"
    assert servers[1]["url"] == relay.url + "/mcp/My%20app/"
    assert servers[2]["url"] == relay.url + "/mcp/my_app/"
    assert all("task-container:" not in str(row) for row in servers)
    assert policy.description(session, servers).endswith(session.instruction)


def test_cancel_during_start_returns_done_before_process_cleanup(tmp_path, monkeypatch):
    async def exercise():
        starting, release = asyncio.Event(), threading.Event()
        stopped = []
        loop = asyncio.get_running_loop()

        class StartingServer:
            def __init__(self, *_args):
                pass

            def prepare(self, _servers, _stop):
                loop.call_soon_threadsafe(starting.set)
                assert release.wait(8)

            def stop(self):
                stopped.append(True)
                return []

        monkeypatch.setattr(adapter, "TrialServer", StartingServer)
        harness = adapter.Harness(tmp_path, tmp_path / "node", tmp_path, model())

        async def handle(ws):
            await taskbridge._session(ws, harness.solve)

        async with serve(handle, "127.0.0.1", 0) as listener:
            port = listener.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}", proxy=None) as ws:
                await ws.send('{"type":"task","protocol":1,"instruction":"fixture"}')
                await asyncio.wait_for(starting.wait(), 3)
                await ws.send('{"type":"cancel","reason":"timeout"}')
                try:
                    frame = json.loads(await asyncio.wait_for(ws.recv(), 9))
                    assert frame["type"] == "done"
                    assert harness.active and not stopped
                finally:
                    release.set()
                await asyncio.wait_for(harness.cleanup, 5)
                assert stopped == [True]
                assert not harness.active
                assert not list(tmp_path.iterdir())

    asyncio.run(exercise())


def test_terminal_result_waits_for_artifact_finalization():
    results = iter([
        {"status": "completed", "artifact_bundle": {"status": "pending"}},
        {"status": "completed", "artifact_bundle": {"status": "ready"}, "final_answer": "done"},
    ])

    async def run():
        session = SimpleNamespace(time_left=lambda: None, cancelled=asyncio.Event())
        server = SimpleNamespace(result=lambda _task_id: next(results))
        result = await adapter.Harness.wait_result(session, server, "task")
        assert result["final_answer"] == "done"

    asyncio.run(run())


@pytest.mark.parametrize(("status", "expected"), [
    ("failed", "error"), ("rejected_duplicate", "error"),
    ("collection_error", "error"), ("completed", "done"),
])
def test_result_status_controls_terminal_frame(tmp_path, monkeypatch, status, expected):
    class ResultServer:
        def __init__(self, *_args):
            pass

        def prepare(self, *_args):
            pass

        def submit_trial(self, *_args):
            return "fixture-task"

        def result(self, _task_id):
            if status == "collection_error":
                raise RuntimeError("private-provider-diagnostic fixture-only")
            return {"status": status, "artifact_bundle": {"status": "ready"},
                    "result": "completed fixture-only" if status == "completed"
                    else "private-provider-diagnostic fixture-only"}

        def stop(self):
            return []

    async def exercise():
        monkeypatch.setattr(adapter, "TrialServer", ResultServer)
        harness = adapter.Harness(tmp_path, tmp_path / "node", tmp_path, model())

        async def handle(ws):
            await taskbridge._session(ws, harness.solve)

        async with serve(handle, "127.0.0.1", 0) as listener:
            port = listener.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}", proxy=None) as ws:
                await ws.send('{"type":"task","protocol":1,"instruction":"fixture"}')
                frames = []
                while True:
                    frame = json.loads(await asyncio.wait_for(ws.recv(), 5))
                    frames.append(frame)
                    if frame["type"] in {"done", "error"}:
                        break
                assert frame["type"] == expected
                assert "private-provider-diagnostic" not in json.dumps(frames)
                assert "fixture-only" not in json.dumps(frames)
                if status == "completed":
                    assert frame["final_message"] == "completed [credential]"
                await asyncio.wait_for(harness.cleanup, 5)
                assert not harness.active
                assert not list(tmp_path.iterdir())

    asyncio.run(exercise())
