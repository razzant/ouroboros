"""Contracts for the PLE entry: isolated settings, the work's tool surface and the kit WebSocket session."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import http.client
import json
import subprocess
import sys
import threading
import time
import urllib.parse
from types import SimpleNamespace

import httpx
import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from devtools.benchmarks.common import run_profile, server_runner
from devtools.benchmarks.common.model_slots import CLEANROOM_REVIEW_DELIVERY, runtime_actor_snapshot
from devtools.benchmarks.ple import make_entry, policy, runtime
from devtools.benchmarks.ple import serve as adapter
from devtools.benchmarks.ple.runtime import GRACE_KEY, TrialServer, settings_for, task_budget
from devtools.benchmarks.ple.vendor import taskbridge
from ouroboros import platform_layer
from ouroboros.contracts.task_contract import build_task_contract
from ouroboros.gateway.tasks import _fold_contract_policies
from ouroboros.platform_layer import subprocess_new_group_kwargs
from ouroboros.task_status import FINAL_STATUSES
from ouroboros.tools.control_scheduling import _build_child_subagent_contract
from ouroboros.tools.registry import ToolContext, ToolRegistry
from ouroboros.tools.registry_guards import _disabled_tools
from tests._benchmark_servers import state_of

ENV = {
    "MODEL_API": "google-cloud/claude-opus-5-5",
    "MODEL_NAME": "claude-opus-5-5",
    "MODEL_BASE_URL": "http://host.docker.internal:4567/v1/",
    "MODEL_API_KEY": "fixture-only",
}
# Local file, shell, data, memory, delegated-session and review-request tools of the core.
LOCAL_TOOLS = {
    "read_file", "list_files", "search_code", "run_command", "write_file", "query_data",
    "memory_read", "knowledge_read", "delegate_start", "review_change",
}
RUNNING = {"status": "running"}


def model(env=None):
    return policy.Model.from_env(ENV if env is None else env, declared_model=policy.DEFAULT_MODEL)


def done(answer="Wrote /app/out/design.json and /app/out/report.md.", **extra):
    return {"status": "completed", "artifact_bundle": {"status": "ready"},
            "outcome_axes": {"execution": {"status": "ok"}}, "result": answer, **extra}


def tokens(prompt, completion, cached):
    return {"input_tokens": prompt, "output_tokens": completion, "cache_read_tokens": cached}


@pytest.fixture(autouse=True)
def quick_polls(monkeypatch):
    monkeypatch.setattr(adapter, "POLL_SEC", 0.01)
    monkeypatch.setattr(adapter, "USAGE_EVERY_SEC", 0)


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
    # The work's tools cannot read the trial's serving settings; the reviewer must not be able to either.
    assert runtime_actor_snapshot(
        settings, expected_model=selected.route, review_delivery=CLEANROOM_REVIEW_DELIVERY)["mismatches"] == []
    assert {key for key in settings if key.endswith("_API_KEY")} == {"OPENAI_COMPATIBLE_API_KEY"}
    assert settings["OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"] == selected.base_url
    assert settings["OPENAI_COMPATIBLE_BASE_URL"] == "http://host.docker.internal:4567/v1"
    assert settings["OUROBOROS_EFFORT_MIN"] == settings["OUROBOROS_EFFORT_MAX"] == "max"
    assert settings["OUROBOROS_TASK_REVIEW_MODE"] == "required"
    assert settings["OUROBOROS_STARTER_SKILLS"] == "[]"
    assert settings["OUROBOROS_MAX_WORKERS"] == 2
    assert selected.key not in repr(selected)
    assert adapter.TERMINAL == FINAL_STATUSES


@pytest.mark.parametrize(("seconds", "grace"), [(100, 25), (21600, 120)])
def test_short_task_leaves_an_execution_window(seconds, grace):
    settings = settings_for(model(), [], time_left=seconds)
    assert settings[GRACE_KEY] == grace


@pytest.mark.parametrize(("at_start", "at_dispatch", "budget"), [
    (100, 100, 50), (100, 68, None), (100, 40, None), (100, 30, None), (100, 0.5, 0), (21600, 21500, 21350),
])
def test_task_budget_ends_with_its_grace_before_the_evaluator(at_start, at_dispatch, budget):
    settings = settings_for(model(), [], time_left=at_start)
    assert task_budget(settings, at_dispatch) == budget
    reserve = min(runtime.FINAL_RESERVE_SEC, at_dispatch / 4)
    if budget:
        assert settings[GRACE_KEY] < budget <= at_dispatch - reserve - settings[GRACE_KEY]
    assert task_budget(settings_for(model(), []), None) is None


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
    relay = policy.Relay(session)
    relay.url = "http://127.0.0.1:12345/relay"
    servers = policy.mcp_servers(relay)
    assert len({row["id"] for row in servers}) == 3
    assert servers[0]["env"]["TASK_WORKDIR"] == "/app"
    assert servers[1]["url"] == relay.url + "/mcp/My%20app/"
    assert servers[2]["url"] == relay.url + "/mcp/my_app/"
    assert all("task-container:" not in str(row) for row in servers)
    assert policy.description(session, servers).endswith(session.instruction)


def test_task_and_its_helpers_get_only_the_work_tool_surface(tmp_path):
    """The admitted contract withholds every other built-in, and a scheduled helper inherits that policy."""
    withheld = set(policy.withheld_tools())
    assert LOCAL_TOOLS <= withheld and not withheld & policy.WORK_TOOLS
    metadata = {}
    assert _fold_contract_policies({"disabled_tools": sorted(withheld)}, {}, metadata)[-1] == ""
    root = build_task_contract({"id": "root", "type": "task", "description": "fixture", "metadata": metadata})
    child = _build_child_subagent_contract({
        "tid": "child", "objective": "fixture", "parent_contract": root,
        "parent_task_id": "root", "root_task_id": "root",
    })
    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    data.mkdir()
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    for contract in (root, child):
        blocked = _disabled_tools(SimpleNamespace(task_metadata={"task_contract": contract}))
        assert withheld <= blocked and not blocked & policy.WORK_TOOLS
        registry.set_context(ToolContext(repo_dir=repo, drive_root=data, task_metadata={"task_contract": contract}))
        shown = set(registry.available_tools())
        assert shown <= policy.WORK_TOOLS
        assert {"finish_task", "call_tool", "list_available_tools", "schedule_subagent"} <= shown
        assert all(registry.get_schema_by_name(name) is None for name in LOCAL_TOOLS)


@pytest.fixture
def trial_server(tmp_path):
    """A fresh, never started trial server for each call."""
    def make():
        root = tmp_path / f"trial-{len(list(tmp_path.iterdir()))}"
        root.mkdir()
        return TrialServer(tmp_path / "repo", root, tmp_path / "node", settings_for(model(), []))

    return make


def replies(monkeypatch, *answers):
    """Answer the trial server's local requests in order and record them."""
    seen, queue = [], list(answers)

    def call(_base, method, path, payload=None, timeout=60):
        seen.append((method, path, payload))
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(server_runner, "_api_status", call)
    monkeypatch.setattr(runtime.time, "sleep", lambda _seconds: None)
    return seen


@pytest.mark.parametrize("budget", [None, 75])
def test_admission_sends_the_tool_policy_and_only_a_real_budget(trial_server, monkeypatch, budget):
    seen = replies(monkeypatch, {"status": 200, "body": {"ok": True}})
    task_id = trial_server().submit("fixture", "max", budget, threading.Event())
    [(method, path, body)] = seen
    assert (method, path, body["task_id"]) == ("POST", "/api/tasks", task_id)
    assert body["disabled_tools"] == list(policy.withheld_tools())
    assert body["allowed_resources"] == {"web": False}
    assert body["review_answer"] is True  # the required result review gets the answer when the host sees no file
    assert body.get("execution_timeout_sec") == body.get("timeout_sec") == budget


def test_lost_admission_reply_is_looked_up_never_resent(trial_server, monkeypatch):
    seen = replies(monkeypatch, http.client.IncompleteRead(b""), {"status": 404, "body": {}},
                   {"status": 503, "body": {}}, {"status": 200, "body": {"status": "running"}})
    task_id = trial_server().submit("fixture", "max", None, threading.Event())
    assert [method for method, *_ in seen] == ["POST", "GET", "GET", "GET"]
    assert {path for _method, path, _body in seen[1:]} == {TrialServer.task_path(task_id)}

    replies(monkeypatch, {"status": 409, "body": {}})
    with pytest.raises(RuntimeError, match=r"refused the PLE task \(409\)"):
        trial_server().submit("fixture", "max", None, threading.Event())

    monkeypatch.setattr(runtime, "ADMISSION_CHECK_SEC", 0)
    replies(monkeypatch, {"status": 503, "body": {"status": "unconfirmed"}})
    with pytest.raises(RuntimeError, match="admission is unconfirmed"):
        trial_server().submit("fixture", "max", None, threading.Event())


def test_local_reads_keep_unknown_apart_from_zero(trial_server, monkeypatch):
    ledger = {"total_prompt_tokens": 900, "total_completion_tokens": 80, "total_cached_tokens": 600,
              "total_cache_write_tokens": 200, "accounting": {"available": True}}
    replies(monkeypatch, {"status": 503, "body": {}}, OSError(), {"status": 200, "body": ledger},
            {"status": 503, "body": {"accounting": {"available": False}}}, {"status": 404, "body": {}})
    server = trial_server()
    assert server.result("task") is None
    assert server.usage() is None
    assert server.usage() == tokens(900, 80, 600)  # cached input is already inside the prompt total
    assert server.usage() is None
    with pytest.raises(RuntimeError, match="404"):
        server.result("task")


def scripted(results=(RUNNING,), usage=(None,), *, prepare=None, submit=None, stop=None, alive=True):
    """A TrialServer stand-in. Each read takes the next scripted entry and the last one repeats; a callable
    entry receives the trial's ordinal."""
    log = []

    class Server:
        count = 0

        def __init__(self, *_args):
            Server.count += 1
            self.n, self.results, self.usages = Server.count, list(results), list(usage)

        def _next(self, entries):
            entry = entries.pop(0) if len(entries) > 1 else entries[0]
            if isinstance(entry, Exception):
                raise entry
            return entry(self.n) if callable(entry) else entry

        def prepare(self, _servers, _stop):
            log.append(("prepare", self.n))
            if prepare:
                prepare(self.n)

        def submit(self, description, effort, budget, _stop):
            log.append(("submit", self.n, budget))
            assert description.endswith("fixture") and effort == "max"
            if submit:
                submit(self.n)
            return f"task-{self.n}"

        def result(self, _task_id):
            return self._next(self.results)

        def usage(self):
            return self._next(self.usages)

        def alive(self):
            return alive

        def stop(self):
            log.append(("stop", self.n))
            unconfirmed = stop(self.n) if stop else []
            if not unconfirmed and not alive:  # as TrialServer.stop reports a server that had already exited
                unconfirmed = ["the server had already exited before its stop was requested"]
            return unconfirmed

    return Server, log


def task_frame(limit=None):
    return json.dumps({"type": "task", "protocol": 1, "session": "fixture", "instruction": "fixture",
                       "workdir": "/app", "limits": {"agent_timeout_sec": limit}, "mcp_servers": []})


@contextlib.asynccontextmanager
async def evaluator(harness):
    async def handle(ws):
        await taskbridge._session(ws, harness.solve)

    async with serve(handle, "127.0.0.1", 0) as listener:
        yield f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}"


async def until_end(ws, timeout=8):
    frames = []
    while not frames or frames[-1]["type"] not in {"done", "error"}:
        frames.append(json.loads(await asyncio.wait_for(ws.recv(), timeout)))
    return frames


def run_trial(tmp_path, monkeypatch, server, limit=None):
    """One evaluator session against a fresh harness; its frames once the trial is torn down."""
    async def exercise():
        monkeypatch.setattr(adapter, "TrialServer", server)
        harness = adapter.Harness(tmp_path, tmp_path / "node", tmp_path, model())
        async with evaluator(harness) as url, connect(url, proxy=None) as ws:
            await ws.send(task_frame(limit))
            frames = await until_end(ws)
        await asyncio.wait_for(harness.cleanup, 8)
        assert not harness.active and not list(tmp_path.iterdir())
        return frames

    return asyncio.run(exercise())


def test_completed_task_returns_its_whole_answer_and_measured_usage(tmp_path, monkeypatch):
    answer = "Wrote /app/out/design.json.\n" + "x" * 30_000 + "\nkey fixture-only\n"
    server, log = scripted(
        results=[None, None, RUNNING, done(answer) | {"artifact_bundle": {"status": "finalizing"}}, done(answer)],
        usage=[None, tokens(1000, 100, 600), tokens(1000, 100, 600), tokens(1500, 150, 800)],
    )
    frames = run_trial(tmp_path, monkeypatch, server)
    usage = [frame for frame in frames if frame["type"] == "usage"]
    assert [tokens(f["input_tokens"], f["output_tokens"], f["cache_read_tokens"]) for f in usage] == [
        tokens(1000, 100, 600), tokens(500, 50, 200)]
    assert {f["model"] for f in usage} == {"claude-opus-5-5"}
    assert frames[-1] == {"type": "done", "final_message": answer.strip().replace("fixture-only", "[credential]")}
    assert log == [("prepare", 1), ("submit", 1, None), ("stop", 1)]


@pytest.mark.parametrize(("result", "message"), [
    ({"status": "failed", "reason_code": "privateword"}, "did not complete: failed"),
    (done(outcome_axes={"execution": {"status": "cancelled"}}), "did not complete: completed, cancelled"),
    (done(outcome_axes={"execution": {"status": "interrupted"}}), "did not complete: completed, interrupted"),
    (done(" \n"), "completed without an answer"),
    ({"status": "rejected_duplicate"}, "did not complete: rejected_duplicate"),
    ({"status": "cancelled", "reason_code": "Private fixture-only detail"}, "did not complete: cancelled"),
    (done("Stopped early: private fixture-only reason", outcome_axes={"execution": {
        "status": "ok", "task_completion": {"action": "stop", "rationale": "private fixture-only"}}}),
     "stopped the task without finishing it"),
    (RuntimeError("private-provider-diagnostic fixture-only"), "could not collect task result (RuntimeError)"),
])
def test_unsuccessful_task_ends_with_an_error_frame(tmp_path, monkeypatch, result, message):
    server, log = scripted(results=[RUNNING, result], usage=[tokens(10, 2, 0)])
    frames = run_trial(tmp_path, monkeypatch, server)
    assert frames[-1]["type"] == "error" and message in frames[-1]["message"]
    assert "private" not in json.dumps(frames).lower() and "fixture-only" not in json.dumps(frames)
    assert [f["input_tokens"] for f in frames if f["type"] == "usage"] == [10]
    assert log[-1] == ("stop", 1)


@pytest.mark.parametrize("ending", ["acknowledged", "refused", "silent", "cancelled", "cancelled_after_ack"])
def test_done_waits_for_a_gone_writers_last_chunk(tmp_path, monkeypatch, ending):
    """A helper's write is still awaiting its last chunk's acknowledgement when the root finishes. ``done`` waits for
    it; a write offered after the answer is final is refused. What the answer then says is what that chunk did: an
    acknowledgement leaves it whole, a refusal or an acknowledgement that never comes adds its own note, and a cancel
    while it is unacknowledged keeps the note it always carried. A cancel after the acknowledgement adds nothing."""
    monkeypatch.setattr(taskbridge, "WRITE_CHUNK", 8)
    if ending == "silent":
        monkeypatch.setattr(adapter, "SEAL_LIMIT_SEC", 1.0)  # beyond the wait that proves no early done
    answer, relays, gate = "Wrote /app/notes.txt.", [], threading.Event()

    class Captured(policy.Relay):
        def __init__(self, session):
            super().__init__(session)
            relays.append(self)

    monkeypatch.setattr(policy, "Relay", Captured)
    server, log = scripted(results=[lambda _n: done(answer) if gate.is_set() else RUNNING])

    async def exercise():
        monkeypatch.setattr(adapter, "TrialServer", server)
        harness = adapter.Harness(tmp_path, tmp_path / "node", tmp_path, model())
        async with evaluator(harness) as url, connect(url, proxy=None) as ws:
            await ws.send(task_frame())
            while ("submit", 1, None) not in log:
                await asyncio.sleep(0.01)
            relay = relays[0]
            target = urllib.parse.urlsplit(relay.url)
            _, writer = await asyncio.open_connection(target.hostname, target.port)
            body = json.dumps({"path": "/app/notes.txt", "content_b64": base64.b64encode(b"abcdefghEND").decode()})
            writer.write(f"POST {target.path}/write_file HTTP/1.1\r\nHost: localhost\r\n"
                         f"Content-Length: {len(body)}\r\n\r\n{body}".encode())
            await writer.drain()
            first = json.loads(await asyncio.wait_for(ws.recv(), 8))
            assert (first["type"], first["append"]) == ("write_file", False)
            await ws.send(json.dumps({"type": "result", "id": first["id"], "ok": True, "size": 8}))
            last = json.loads(await asyncio.wait_for(ws.recv(), 8))
            assert (last["type"], last["append"]) == ("write_file", True)
            writer.close()  # the helper is gone; its last chunk is accepted but unacknowledged
            gate.set()
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(ws.recv(), 0.5)  # no done while that chunk is unacknowledged
            assert relay._sealed
            async with httpx.AsyncClient(trust_env=False, timeout=8) as client:
                for route, fields in (("write_file", {"content_b64": ""}), ("edit_file", {"old_text": "a", "new_text": "b"})):
                    late = (await client.post(f"{relay.url}/{route}", json={"path": "/app/late.txt", **fields})).json()
                    assert not late["ok"] and "answer is final" in late["error"]
            acknowledged = json.dumps({"type": "result", "id": last["id"], "ok": True, "size": 11})
            if ending == "refused":  # the kit answers a refused write as ok false, never as an exception
                await ws.send(json.dumps({"type": "result", "id": last["id"], "ok": False, "error": "read-only"}))
                expected = f"{adapter.REFUSED}\n\n{answer}"
            elif ending == "silent":  # the socket stays open and that chunk is never answered
                expected = f"{adapter.UNANSWERED}\n\n{answer}"
            elif ending == "cancelled_after_ack":
                await ws.send(acknowledged)
                await ws.send('{"type":"cancel","reason":"timeout"}')
                expected = answer
            elif ending == "acknowledged":
                await ws.send(acknowledged)
                expected = answer
            else:
                await ws.send('{"type":"cancel","reason":"timeout"}')
                expected = f"{adapter.UNSETTLED}\n\n{answer}"
            assert await until_end(ws) == [{"type": "done", "final_message": expected}]
        await asyncio.wait_for(harness.cleanup, 8)
        assert log == [("prepare", 1), ("submit", 1, None), ("stop", 1)] and not harness.active

    asyncio.run(exercise())


def test_unanswered_reads_fail_once_the_server_is_gone(tmp_path, monkeypatch):
    """A dead server fails the trial at once, and nothing then proves its process group is gone: the state stays."""
    server, log = scripted(results=[None], alive=False)

    async def exercise():
        monkeypatch.setattr(adapter, "TrialServer", server)
        harness = adapter.Harness(tmp_path, tmp_path / "node", tmp_path, model())
        async with evaluator(harness) as url, connect(url, proxy=None) as ws:
            await ws.send(task_frame())
            frames = await until_end(ws)
        await asyncio.wait_for(harness.cleanup, 8)
        assert frames == [{"type": "error", "message": "TaskError: could not collect task result (RuntimeError)"}]
        assert log == [("prepare", 1), ("submit", 1, None), ("stop", 1)]
        assert harness.active and [path.name[:4] for path in tmp_path.iterdir()] == ["ple-"]

    asyncio.run(exercise())


def test_silence_deadline_fails_a_live_server_whose_task_reads_never_answer(tmp_path, monkeypatch):
    """Cost reads keep succeeding while the task's own read never answers: the silence deadline still ends the
    trial with an error frame, never a stopped summary, and the teardown is confirmed clean."""
    monkeypatch.setattr(adapter, "SILENCE_LIMIT_SEC", 0.2)
    server, log = scripted(results=[None], usage=[tokens(10, 2, 0), tokens(20, 4, 0)])
    frames = run_trial(tmp_path, monkeypatch, server)
    assert frames[-1] == {"type": "error", "message": "TaskError: could not collect task result (RuntimeError)"}
    assert not [frame for frame in frames if frame["type"] == "done"]  # not reported as a trial the evaluator stopped
    assert [tokens(f["input_tokens"], f["output_tokens"], f["cache_read_tokens"])
            for f in frames if f["type"] == "usage"] == [tokens(10, 2, 0), tokens(10, 2, 0)]
    assert log == [("prepare", 1), ("submit", 1, None), ("stop", 1)]  # run_trial also proves the state was removed


@pytest.mark.parametrize(("limit", "delay", "end"), [(100, 1.0, "done"), (2, 1.7, "error")])
def test_delayed_start_sets_the_budget_at_dispatch(tmp_path, monkeypatch, limit, delay, end):
    seen = {}
    # Adding 100 s crosses 2048 and rounds the deadline up. After exactly 1 s of
    # preparation, taskbridge sees 99.00000000000023 s left.
    now = 2000.0000000000007

    def prepare(_n):
        nonlocal now
        now += delay

    def budget(settings, left):
        seen.update(grace=settings[GRACE_KEY], left=left, budget=task_budget(settings, left))
        return seen["budget"]

    monkeypatch.setattr(adapter.taskbridge, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(adapter, "task_budget", budget)
    server, log = scripted(results=[done()], prepare=prepare)
    frames = run_trial(tmp_path, monkeypatch, server, limit=limit)
    assert frames[-1]["type"] == end
    assert seen["left"] == pytest.approx(limit - delay, abs=1e-12, rel=0)
    if end == "done":
        assert (seen["grace"], seen["budget"]) == (25, 49)  # 99 s less 24.75 s reserve and 25 s grace
        assert 0 < seen["budget"] < task_budget({GRACE_KEY: seen["grace"]}, limit)
        assert log == [("prepare", 1), ("submit", 1, seen["budget"]), ("stop", 1)]
    else:
        assert seen["budget"] == 0
        assert "too little of the evaluator's time" in frames[-1]["message"]
        assert log == [("prepare", 1), ("stop", 1)]


def test_cancel_during_start_returns_done_before_process_cleanup(tmp_path, monkeypatch):
    async def exercise():
        starting, release = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()

        def hold(_n):
            loop.call_soon_threadsafe(starting.set)
            assert release.wait(8)

        server, log = scripted(prepare=hold)
        monkeypatch.setattr(adapter, "TrialServer", server)
        harness = adapter.Harness(tmp_path, tmp_path / "node", tmp_path, model())
        async with evaluator(harness) as url, connect(url, proxy=None) as ws:
            await ws.send(task_frame(600))
            await asyncio.wait_for(starting.wait(), 3)
            await ws.send('{"type":"cancel","reason":"timeout"}')
            try:
                frames = await until_end(ws, timeout=3)
                assert frames == [{"type": "done", "final_message": adapter.NOT_STARTED}]
                assert harness.active and log == [("prepare", 1)]
            finally:
                release.set()
        await asyncio.wait_for(harness.cleanup, 5)
        assert log == [("prepare", 1), ("stop", 1)]
        assert not harness.active and not list(tmp_path.iterdir())

    asyncio.run(exercise())


def test_cancel_reports_partial_usage_and_the_next_trial_waits_for_teardown(tmp_path, monkeypatch):
    """Only the first read and the read after the evaluator's cancel measure usage here."""
    monkeypatch.setattr(adapter, "USAGE_EVERY_SEC", 3600)
    released = threading.Event()
    server, log = scripted(
        results=[lambda n: RUNNING if n == 1 else done("second answer")],
        usage=[lambda n: tokens(100, 10, 40) if n == 1 else None, lambda n: tokens(250, 30, 90) if n == 1 else None],
        stop=lambda n: [] if n > 1 or released.wait(8) else ["unconfirmed"],
    )

    async def exercise():
        monkeypatch.setattr(adapter, "TrialServer", server)
        harness = adapter.Harness(tmp_path, tmp_path / "node", tmp_path, model())
        async with evaluator(harness) as url:
            async with connect(url, proxy=None) as first:
                await first.send(task_frame(600))
                assert json.loads(await asyncio.wait_for(first.recv(), 8))["input_tokens"] == 100
                async with connect(url, proxy=None) as busy:
                    await busy.send(task_frame(600))
                    assert await until_end(busy) == [
                        {"type": "error", "message": "TaskError: one Ouroboros trial per serve container at a time"}]
                started = time.monotonic()
                await first.send('{"type":"cancel","reason":"timeout"}')
                frames = await until_end(first)
                assert time.monotonic() - started < 2
                assert frames == [
                    {"type": "usage", "model": "claude-opus-5-5", **tokens(150, 20, 50)},
                    {"type": "done", "final_message": adapter.STOPPED},
                ]
            async with connect(url, proxy=None) as second:
                await second.send(task_frame(600))
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(second.recv(), 0.3)
                assert log[-1] == ("stop", 1) and harness.active
                released.set()
                assert (await until_end(second))[-1] == {"type": "done", "final_message": "second answer"}
        await asyncio.wait_for(harness.cleanup, 8)
        assert [entry[:2] for entry in log] == [
            ("prepare", 1), ("submit", 1), ("stop", 1), ("prepare", 2), ("submit", 2), ("stop", 2)]
        assert not harness.active and not list(tmp_path.iterdir())

    asyncio.run(exercise())


def test_unconfirmed_teardown_keeps_the_trial_and_the_container_closed(tmp_path, monkeypatch):
    server, log = scripted(results=[done()], stop=lambda _n: ["pid 1"])

    async def exercise():
        monkeypatch.setattr(adapter, "TrialServer", server)
        harness = adapter.Harness(tmp_path, tmp_path / "node", tmp_path, model())
        async with evaluator(harness) as url:
            async with connect(url, proxy=None) as first:
                await first.send(task_frame())
                assert (await until_end(first))[-1]["type"] == "done"
            await asyncio.wait_for(harness.cleanup, 8)
            assert harness.active and [path.name[:4] for path in tmp_path.iterdir()] == ["ple-"]
            async with connect(url, proxy=None) as second:
                await second.send(task_frame())
                assert await until_end(second) == [
                    {"type": "error", "message": "TaskError: the previous Ouroboros trial did not confirm its stop"}]
        assert log == [("prepare", 1), ("submit", 1, None), ("stop", 1)]

    asyncio.run(exercise())


def _no_boot(monkeypatch):
    """The trial server's own start, replaced: these tests drive the adapter's settle loop, not a real boot."""
    monkeypatch.setattr(server_runner.IsolatedServer, "start", lambda self, ready_timeout=180: self)


def _serves(monkeypatch, server, seen, **changes):
    """The settled server's answers to the profile read, logged beside the trial's own requests."""
    settings = {**run_profile.expected_view(server.document), **changes}
    answers = {"/api/health": {"runtime_version": "7.14.8"}, "/api/settings": settings,
               "/api/state": state_of(settings),
               "/api/extensions": {"skills": []}}

    def get(base_url, path, _timeout):
        assert base_url == server.base_url
        seen.append(("GET", path, None))
        return dict(answers[path])

    monkeypatch.setattr(run_profile, "_get", get)
    monkeypatch.setattr("ouroboros.server_process.serves_data_root", lambda _url, root: root == server.data_root)


def test_prepare_waits_until_the_task_tools_are_published(trial_server, monkeypatch):
    """A complete listing whose catalog publication failed is not ready: a fresh worker would load no task tool."""
    _no_boot(monkeypatch)
    listed = {"id": "container", "complete": True}
    seen = replies(
        monkeypatch,
        {"status": 200, "body": {"enabled": False}},  # one host-only skill switched off
        {"status": 404, "body": {}},  # another one is absent
        {"status": 200, "body": {"enabled": False}},  # the third one switched off
        {"status": 200, "body": {"servers": [listed | {"publication_error": "disk full"}]}},
        {"status": 200, "body": {"servers": [listed]}},
    )
    server = trial_server()
    _serves(monkeypatch, server, seen)
    server.prepare([{"id": "container"}], threading.Event())
    assert [(method, path) for method, path, _body in seen] == [
        ("POST", "/api/skills/unix_computer_use/toggle"),
        ("POST", "/api/skills/windows_computer_use/toggle"),
        ("POST", "/api/skills/ui_look/toggle"),
        ("GET", "/api/mcp/status"),
        ("GET", "/api/mcp/status"),  # the unpublished listing did not settle the trial
        ("GET", "/api/health"),  # only the settled server is held to the trial's settings
        ("GET", "/api/state"),
        ("GET", "/api/settings"),
        ("GET", "/api/extensions"),
    ]
    assert server.observation["refuse"] == [] and server.observation["serves_expected_data_root"] is True


def test_prepare_refuses_a_settled_server_that_serves_other_settings(trial_server, monkeypatch):
    _no_boot(monkeypatch)
    seen = replies(monkeypatch, *[{"status": 404, "body": {}}] * 3, {"status": 200, "body": {"servers": []}})
    server = trial_server()
    mode = run_profile.expected_view(server.document)["OUROBOROS_CONTEXT_MODE"]
    _serves(monkeypatch, server, seen, OUROBOROS_CONTEXT_MODE="max" if mode != "max" else "low",
            OUROBOROS_MAIN_WEB_SEARCH="on")
    with pytest.raises(RuntimeError, match="does not serve the trial's settings"):
        server.prepare([], threading.Event())
    assert {"OUROBOROS_CONTEXT_MODE", "web:provider_search"} <= set(server.observation["refuse"])
    assert "/api/tasks" not in {path for _method, path, _body in seen}


def test_prepare_fails_when_the_task_tools_never_publish(trial_server, monkeypatch):
    _no_boot(monkeypatch)
    monkeypatch.setattr(runtime, "SETTLE_SEC", 0)
    replies(monkeypatch, {"status": 404, "body": {}}, {"status": 404, "body": {}}, {"status": 404, "body": {}},
            {"status": 200, "body": {"servers": [{"id": "container", "complete": True, "publication_error": "disk full"}]}})
    with pytest.raises(RuntimeError, match="did not settle"):
        trial_server().prepare([{"id": "container"}], threading.Event())


def test_prepare_refuses_a_skill_toggle_the_server_rejects(trial_server, monkeypatch):
    _no_boot(monkeypatch)
    replies(monkeypatch, {"status": 403, "body": {}})
    with pytest.raises(RuntimeError, match="could not disable a host-only skill"):
        trial_server().prepare([], threading.Event())


def test_prepare_gives_the_readiness_wait_the_trial_cancel(trial_server, monkeypatch):
    seen = {}

    def start(self, ready_timeout):
        seen.update(cancelled=self._cancelled, ready_timeout=ready_timeout)
        raise runtime.StartupCancelled("cancelled")

    monkeypatch.setattr(server_runner.IsolatedServer, "start", start)
    server = trial_server()
    with pytest.raises(runtime.StartupCancelled):
        server.prepare([], threading.Event())
    assert seen["ready_timeout"] == 100 and not seen["cancelled"].is_set()
    assert server._cancelled is None


def test_readiness_probe_stops_when_the_evaluator_cancels(trial_server):
    """A cancelled trial stops waiting for a stalled boot instead of holding the teardown to the timeout."""
    server = trial_server()
    server._cancelled = threading.Event()
    server._cancelled.set()
    with pytest.raises(runtime.StartupCancelled):
        server._state()


def test_a_server_that_exited_before_its_stop_is_not_released(trial_server, monkeypatch):
    """The shared runner skips the original group once the server has exited, so nothing proves it is gone."""
    dead, live = SimpleNamespace(pid=123, poll=lambda: 0), SimpleNamespace(pid=123, poll=lambda: None)
    monkeypatch.setattr(server_runner.IsolatedServer, "stop", lambda self: [])
    monkeypatch.setattr(runtime, "GROUP_SETTLE_SEC", 0)
    monkeypatch.setattr(runtime, "process_group_has_live_members", lambda pgid: False)

    never_started = trial_server()
    assert never_started.proc is None and never_started.stop() == [] and never_started.released

    gone = trial_server()
    gone.proc = dead
    assert gone.stop() == ["the server had already exited before its stop was requested"]
    assert not gone.released

    stopped = trial_server()
    stopped.proc = live
    assert stopped.stop() == [] and stopped.released
    stopped.proc = dead  # the confirmed stop of the live tree stays proved
    assert stopped.stop() == [] and stopped.released

    monkeypatch.setattr(runtime, "process_group_has_live_members", lambda pgid: pgid == live.pid)
    survivor = trial_server()
    survivor.proc = live
    assert survivor.stop() == ["the original server process group is not confirmed empty"]
    assert not survivor.released

    monkeypatch.setattr(server_runner.IsolatedServer, "stop", lambda self: ["pid 1"])
    unconfirmed = trial_server()
    unconfirmed.proc = live
    assert unconfirmed.stop() == ["pid 1"] and not unconfirmed.released


def test_the_original_group_is_reread_until_its_own_children_wind_down(trial_server, monkeypatch):
    """Signal-zero also answers "present" for a zombie-only group and for a member that is still exiting, so
    the one known original group is re-read inside a bounded read-only grace; nothing else is read or signalled."""
    live = SimpleNamespace(pid=123, poll=lambda: None)
    reads, signalled = [], []
    monkeypatch.setattr(server_runner.IsolatedServer, "stop", lambda self: [])
    monkeypatch.setattr(runtime, "GROUP_SETTLE_SEC", 1.0)
    for name in ("deliver_signal", "terminate_process_group_id", "kill_process_group_id",
                 "kill_pid_tree", "terminate_process_tree"):
        monkeypatch.setattr(platform_layer, name, lambda *args, _name=name, **kwargs: signalled.append(_name))

    def census(pgid):
        reads.append(pgid)
        return len(reads) < 3  # the group's own children can still execute for two reads

    monkeypatch.setattr(runtime, "process_group_has_live_members", census)
    wound_down = trial_server()
    wound_down.proc = live
    assert wound_down.stop() == [] and wound_down.released
    assert reads == [123, 123, 123]  # only that one known group, until it holds no live member

    monkeypatch.setattr(runtime, "process_group_has_live_members", lambda pgid: True)
    started = time.monotonic()
    stuck = trial_server()
    stuck.proc = live
    assert stuck.stop() == ["the original server process group is not confirmed empty"]
    assert not stuck.released and time.monotonic() - started < 5  # the grace is bounded; the stop stays unconfirmed
    assert signalled == []  # a group that cannot be proven empty is reported, never signalled again


@pytest.mark.skipif(platform_layer.IS_WINDOWS, reason="the PLE trial server runs in a POSIX container")
def test_the_real_census_confirms_a_group_the_runner_has_stopped(trial_server, tmp_path):
    """Stop a finite fixture after its spawn-context queue has started the real resource tracker."""
    server = trial_server()
    ready = tmp_path / "queue-ready"
    program = ("import multiprocessing as mp, pathlib, sys, time; "
               "q = mp.get_context('spawn').Queue(); pathlib.Path(sys.argv[1]).touch(); time.sleep(30)")
    server.proc = subprocess.Popen([sys.executable, "-I", "-B", "-c", program, str(ready)], **subprocess_new_group_kwargs())
    try:
        deadline = time.monotonic() + 8
        while not ready.exists() and server.alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists() and server.alive()
        assert server.stop() == [] and server.released
    finally:
        if server.alive():
            server.stop()


def test_cancel_during_admission_reports_what_the_ledger_measured(tmp_path, monkeypatch):
    """The POST may already have admitted paid work when the evaluator stops the trial mid-admission."""
    reconciling, release = threading.Event(), threading.Event()

    def submit(_n):
        reconciling.set()
        assert release.wait(8)

    server, log = scripted(usage=[tokens(400, 40, 100)], submit=submit)

    async def exercise():
        monkeypatch.setattr(adapter, "TrialServer", server)
        harness = adapter.Harness(tmp_path, tmp_path / "node", tmp_path, model())
        async with evaluator(harness) as url, connect(url, proxy=None) as ws:
            await ws.send(task_frame())
            assert await asyncio.to_thread(reconciling.wait, 3)
            await ws.send('{"type":"cancel","reason":"timeout"}')
            try:
                frames = await until_end(ws, timeout=3)
                assert frames == [
                    {"type": "usage", "model": "claude-opus-5-5", **tokens(400, 40, 100)},
                    {"type": "done", "final_message": adapter.STOPPED},
                ]
            finally:
                release.set()
        await asyncio.wait_for(harness.cleanup, 5)
        assert log == [("prepare", 1), ("submit", 1, None), ("stop", 1)]
        assert not harness.active

    asyncio.run(exercise())


def test_an_unconfirmed_admission_reports_usage_before_its_error(tmp_path, monkeypatch):
    def submit(_n):
        raise RuntimeError("PLE task admission is unconfirmed")

    server, log = scripted(usage=[tokens(7, 1, 0)], submit=submit)
    frames = run_trial(tmp_path, monkeypatch, server)
    assert frames == [
        {"type": "usage", "model": "claude-opus-5-5", **tokens(7, 1, 0)},
        {"type": "error", "message": "TaskError: could not admit task (RuntimeError)"},
    ]
    assert log == [("prepare", 1), ("submit", 1, None), ("stop", 1)]
