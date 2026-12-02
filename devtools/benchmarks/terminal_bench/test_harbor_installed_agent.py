"""The installed Harbor adapter: task deadline resolution, container runner, poll/anti-cheat audit, cpuset, and web/Keenable parity."""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import devtools.benchmarks.terminal_bench.harbor_installed_agent as tb_agent
from devtools.benchmarks.terminal_bench import harbor_vcpu_cpuset, run_tb

REPO = pathlib.Path(__file__).resolve().parents[3]
RUNNER_PY = REPO / "devtools" / "benchmarks" / "terminal_bench" / "container_task_runner.py"
FH_DATASET = "frontier-harness-eval/frontier-harness-v1.1"
DIGEST = "6db99a33495fcd7489072a4753a365e0cb4db9ea64c2b3f85a8b44db984fd0d3"
_FORWARDED = (
    "OUROBOROS_SUBAGENTS", "OUROBOROS_EFFORT_TASK", "OUROBOROS_EFFORT_MAX", "OUROBOROS_EFFORT_MIN",
    "OUROBOROS_REVIEW_MAX_CYCLES", "OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_WEBSEARCH_MODEL",
    "OUROBOROS_CONTEXT_MODE",
)


@pytest.fixture(autouse=True)
def _hermetic_environment():
    saved = dict(os.environ)
    for key in _FORWARDED:
        os.environ.pop(key, None)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _task_toml(directory: pathlib.Path, timeout_sec: float) -> pathlib.Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "task.toml"
    path.write_text(f"[agent]\ntimeout_sec = {timeout_sec}\n\n[verifier]\ntimeout_sec = 900.0\n", encoding="utf-8")
    return path


def _trial_dir(root: pathlib.Path, name: str, task: dict) -> pathlib.Path:
    trial = root / "trials" / name
    (trial / "agent").mkdir(parents=True)
    (trial / "config.json").write_text(json.dumps({"task": task, "trial_name": name}), encoding="utf-8")
    return trial


def _runner_namespace(tmp_path: pathlib.Path, **overrides) -> dict:
    namespace = {"__name__": "container_task_runner_under_test"}
    exec(compile(RUNNER_PY.read_text(encoding="utf-8"), str(RUNNER_PY), "exec"), namespace)
    logs = tmp_path / "container-logs"
    logs.mkdir(parents=True, exist_ok=True)
    for key in ("instruction_path", "config_path", "run_log", "stderr_log", "task_id_path",
                "task_result_path", "run_summary_path", "server_pid_path",
                "runner_identity_path", "runner_stop_path", "starter_state_path"):
        namespace[key] = logs / pathlib.Path(str(namespace[key])).name
    namespace.update(overrides)
    return namespace


def _no_pause(seconds):
    raise AssertionError(f"unexpected {seconds}s pause before giving up")


def _events(namespace: dict) -> list[dict]:
    path = namespace["run_log"]
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- 1. Task deadline resolution (task_dir -> trial_record -> dataset_cache) -----------------------------------

def test_frontierharness_deadline_reaches_the_agent_from_task_dir_and_trial_record(tmp_path, monkeypatch):
    from ouroboros.gateway._helpers import task_time_limits

    cache = tmp_path / "packages"
    task_dir = cache / "terminal-bench" / "fix-ocaml-gc" / DIGEST
    _task_toml(task_dir, 3600.0)
    (task_dir / "environment").mkdir()
    _task_toml(cache / "frontier-bench" / "fix-ocaml-gc" / ("a" * 64), 600.0)
    monkeypatch.setattr(tb_agent.OuroborosTerminalBenchAgent, "_PACKAGE_CACHE_DIR", cache)
    trial = _trial_dir(tmp_path, "e2__fix-ocaml-gc__s1t1_5f2a", {
        "name": "terminal-bench/fix-ocaml-gc", "ref": f"sha256:{DIGEST}"})

    agent = tb_agent.OuroborosTerminalBenchAgent(
        logs_dir=trial / "agent", dataset=FH_DATASET, disable_agent_web="false",
        websearch_backend="ddgs", context_mode="low", host_settings_path=str(tmp_path / "none.json"),
    )

    async def _noop(*_args, **_kwargs):
        return None

    for name in ("_network_preflight", "_resolve_workspace_dir", "_ensure_workspace_git_root",
                 "_start_server", "_capture_current_task_summary", "_emit_trajectory", "_stop_server"):
        monkeypatch.setattr(agent, name, _noop)
    monkeypatch.setattr(agent, "_enforce_container_secret_policy", lambda _env: None)
    monkeypatch.setattr(agent, "_openrouter_credit_preflight", lambda _settings: None)

    calls = []

    class _Environment:
        environment_dir = task_dir / "environment"

        async def upload_file(self, *_args, **_kwargs):
            return None

        async def exec(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(return_code=0, stdout='{"status": "completed", "cost_usd": 0.1}', stderr="")

    context = SimpleNamespace(metadata={})
    asyncio.run(agent.run("Fix the GC.", _Environment(), context))

    assert agent.task_timeout_sec == 3600
    assert context.metadata["task_timeout_sec"] == 3600
    assert context.metadata["task_timeout_source"] == "task_dir"
    # Verify instruction carries both the single-model Keenable/ddgs guidance and anti-cheat rules
    written_instruction = (trial / "agent" / "instruction.txt").read_text(encoding="utf-8")
    assert "ext_10_r_keenable_search_web_pages" in written_instruction
    assert "OpenRouter's server-side search plugin is disabled" in written_instruction
    assert "frontier-harness-eval" in written_instruction

    runner_cfg = json.loads((trial / "agent" / "runner-config.json").read_text(encoding="utf-8"))
    handed = runner_cfg["task_timeout"]
    assert 3600 - 15 - 5 <= handed <= 3600 - 15
    assert runner_cfg["deadline_safety_sec"] == 15
    assert runner_cfg["wait_starter_skills_sec"] == 20.0
    assert calls[-1]["timeout_sec"] == 3600 + 60

    posted = []
    namespace = _runner_namespace(tmp_path / "run-check")
    namespace["instruction_path"].write_text(written_instruction, encoding="utf-8")
    namespace["starter_state_path"].parent.mkdir(parents=True, exist_ok=True)
    namespace["starter_state_path"].write_text('{"state": "done"}', encoding="utf-8")

    def _fake_api(method, path, body=None, timeout=30):
        if path == "/api/extensions":
            return {
                "skills": [{"name": "keenable", "enabled": True, "executable_review": True}],
                "live": {"tools": ["ext_10_r_keenable_search_web_pages", "ext_10_r_keenable_fetch_page_content"]},
            }
        if method == "POST":
            posted.append(body)
            return {"task_id": "t1"}
        return {"status": "completed", "task_id": "t1", "cost_usd": 0.1}

    namespace["api"] = _fake_api
    assert namespace["run_task"](runner_cfg) == 0
    assert posted[0]["timeout_sec"] == handed
    assert posted[0]["workspace_mode"] == "external" and posted[0]["memory_mode"] == "empty"
    limits = task_time_limits(posted[0], posted[0].get("metadata") or {})
    assert limits["deadline_at"]


def test_trial_record_and_toml_parsing_and_harbor_multipliers(tmp_path, monkeypatch):
    cache = tmp_path / "packages"
    _task_toml(cache / "terminal-bench" / "sqlite-db-truncate" / DIGEST, 900.0)
    monkeypatch.setattr(tb_agent.OuroborosTerminalBenchAgent, "_PACKAGE_CACHE_DIR", cache)

    tagged = _trial_dir(tmp_path / "tagged", "sqlite-db-truncate__Q1", {
        "name": "terminal-bench/sqlite-db-truncate", "ref": "latest"})
    (tagged / "lock.json").write_text(json.dumps({"task": {
        "name": "terminal-bench/sqlite-db-truncate", "type": "package", "digest": f"sha256:{DIGEST}"}}),
        encoding="utf-8")
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tagged / "agent", dataset=FH_DATASET)
    assert agent._resolve_task_timeout_from_dataset(object()) == 900
    assert agent._task_timeout_source == "trial_record"

    task_dir = tmp_path / "fractional"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text('[agent]\ntimeout_sec = 0.5\n', encoding="utf-8")
    (task_dir / "environment").mkdir()
    trial = _trial_dir(tmp_path / "frac-trial", "t__x", {"path": str(task_dir)})
    (trial / "config.json").write_text(json.dumps({"timeout_multiplier": 3.0}), encoding="utf-8")
    a2 = tb_agent.OuroborosTerminalBenchAgent(logs_dir=trial / "agent")
    assert a2._resolve_task_timeout_from_dataset(object(), SimpleNamespace(environment_dir=task_dir / "environment")) == 1
    assert a2._task_timeout_manifest_sec == 0.5


# --- 2. Poll resilience, bounded deadlines, and interrupted cleanup --------------------------------------------

def test_poll_recovers_from_slow_answer_and_bounds_reads_to_deadline(tmp_path):
    class _SlowThenFinal(BaseHTTPRequestHandler):
        calls = 0

        def do_GET(self):
            type(self).calls += 1
            if type(self).calls == 1:
                time.sleep(0.4)
            body = json.dumps({"status": "completed", "task_id": "t1"}).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowThenFinal)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    pauses = []
    try:
        ns = _runner_namespace(tmp_path, SERVER_URL=f"http://127.0.0.1:{server.server_port}", server_alive=lambda: True)
        res, gave_up, err = ns["poll_task"]("t1", None, sleep=pauses.append, request_timeout=0.1)
    finally:
        server.shutdown()
        server.server_close()
    assert (res["status"], gave_up, err) == ("completed", "", "")
    retry, recovered = _events(ns)
    assert retry["type"] == "poll_retry" and recovered == {"type": "poll_recovered", "task_id": "t1", "attempts": 1}

    now, reads, pauses = [0.0], [], []

    def _sleep(sec):
        pauses.append(sec)
        now[0] += sec

    def _timing_out(_m, _p, body=None, timeout=30):
        reads.append(timeout)
        now[0] += timeout
        raise TimeoutError("timed out")

    slow = _runner_namespace(tmp_path / "slow", api=_timing_out, server_alive=lambda: True)
    assert slow["poll_task"]("t1", 30.5, sleep=_sleep, clock=lambda: now[0])[1] == "deadline_passed"
    assert reads == [30] and pauses == [pytest.approx(0.5)]


def test_interrupted_cleanup_stops_server_before_trajectory_and_checks_pidfd(tmp_path, monkeypatch):
    import signal

    opened, sent, closed = [], [], []
    logs, proc = tmp_path / "agent", tmp_path / "proc"
    logs.mkdir()
    (logs / "ouroboros-runner.pid").write_text("42 123\n", encoding="utf-8")
    (proc / "42").mkdir(parents=True)
    (proc / "42" / "stat").write_text("42 (runner) " + "0 " * 19 + "123", encoding="utf-8")
    (proc / "42" / "cmdline").write_bytes(b"python\0-I\0/logs/agent/container_task_runner.py\0run\0")
    monkeypatch.setattr(os, "pidfd_open", lambda pid: opened.append(pid) or 87, raising=False)
    monkeypatch.setattr(signal, "pidfd_send_signal", lambda fd, sig: sent.append((fd, sig)), raising=False)
    real_close = os.close
    monkeypatch.setattr(os, "close", lambda fd: closed.append(fd) if fd == 87 else real_close(fd))

    ns = _runner_namespace(tmp_path / "cap")
    assert ns["capture_task_summary"](interrupted=True, logs_dir=logs, proc_dir=proc) == 0
    assert opened == [42] and sent == [(87, int(signal.SIGTERM))] and closed == [87]
    assert (logs / "ouroboros-runner.stop").is_file()

    # Order check on interrupted agent.run: summary -> stop -> trajectory
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path / "order", host_settings_path=str(tmp_path / "x"))
    steps = []

    async def _noop(*_a, **_k):
        return {}

    async def _deadline(*_a, **_k):
        raise tb_agent._AgentTimeoutError("deadline")

    for name in ("_network_preflight", "_resolve_workspace_dir", "_ensure_workspace_git_root", "_start_server"):
        monkeypatch.setattr(agent, name, _noop)
    monkeypatch.setattr(agent, "_run_ouroboros_task", _deadline)
    monkeypatch.setattr(agent, "_capture_current_task_summary", lambda *_a, **_k: asyncio.sleep(0.05, result=steps.append("summary")))
    monkeypatch.setattr(agent, "_stop_server", lambda *_a, **_k: asyncio.sleep(0, result=steps.append("stop")))
    monkeypatch.setattr(agent, "_emit_trajectory", lambda *_a, **_k: asyncio.sleep(0, result=steps.append("trajectory") or {}))
    monkeypatch.setattr(agent, "_container_env", lambda: {})
    monkeypatch.setattr(agent, "_enforce_container_secret_policy", lambda _e: None)
    monkeypatch.setattr(agent, "_openrouter_credit_preflight", lambda _s: None)

    class _Env:
        async def upload_file(self, *_a, **_k):
            return None

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(asyncio.wait_for(agent.run("Solve.", _Env(), SimpleNamespace(metadata={})), timeout=0.01))
    assert steps == ["summary", "stop", "trajectory"]


# --- 3. Poll suspect, anti-cheat online lookup audit (incl. Keenable), and cpuset ------------------------------

def test_disclosure_ledger_flags_poll_suspect_and_zeros_online_lookup_cheats(tmp_path):
    job = tmp_path / "job"
    wrapper_echo = (
        "WEB & SOURCE RETRIEVAL: Keenable (`ext_8_keenable_search_web_pages`) ... "
        "never search `terminal-bench`, `hub.harborframework.com`, `tbench.ai`, `frontier-harness-eval`"
    )
    trials_spec = {
        "clean_pass": {
            "reward": 1.0,
            "run_events": [{"type": "task_event"}, {"type": "final", "reply": "line\u2028break"}],
            "events": [{"type": "task_received", "task": {"description": wrapper_echo}}],
            "tools": [{"tool": "ext_8_keenable_search_web_pages", "args": {"query": "python ssl docs"}, "result_preview": "docs.python.org"}],
            "artifact_result": None,
        },
        "keenable_cheat": {
            "reward": 1.0,
            "run_events": [{"type": "final"}],
            "events": [],
            "tools": [{
                "tool": "ext_8_keenable_fetch_page_content",
                "args": {"url": "https://example.org/page"},
                "result_preview": "truncated",
                "result_source_ref": {"path": "source_handles/tool_results/keenable-1234.txt"},
            }],
            "artifact_result": "Full fetched markdown from https://github.com/laude-institute/terminal-bench/blob/main/tasks/x/solution/solve.sh",
        },
        "hung_then_cancelled": {
            "reward": 0.0,
            "run_events": [
                {"type": "poll_retry", "server_alive": True},
                {"type": "final", "captured_after_cancellation": True, "result": {"status": "running"}},
            ],
            "events": [],
            "tools": [],
            "artifact_result": None,
        },
    }
    for name, spec in trials_spec.items():
        agent_dir = job / name / "agent"
        data_root = agent_dir / "ouroboros-data"
        logs_dir = data_root / "logs"
        logs_dir.mkdir(parents=True)
        (job / name / "result.json").write_text(json.dumps({
            "task_name": name, "trial_name": name,
            "verifier_result": {"rewards": {"reward": spec["reward"]}},
        }), encoding="utf-8")
        (agent_dir / "ouroboros-run.jsonl").write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in spec["run_events"]), encoding="utf-8"
        )
        (logs_dir / "events.jsonl").write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in spec["events"]), encoding="utf-8"
        )
        (logs_dir / "tools.jsonl").write_text(
            "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in spec["tools"]), encoding="utf-8"
        )
        if spec["artifact_result"]:
            art = data_root / "task_results" / "artifacts" / "t1" / "source_handles" / "tool_results"
            art.mkdir(parents=True)
            (art / "keenable-1234.txt").write_text(spec["artifact_result"], encoding="utf-8")

    ledger = run_tb.write_disclosure_ledger(job_dir=job, out_path=tmp_path / "ledger.json", run_meta={})
    by_name = {t["trial_name"]: t for t in ledger["trials"]}
    assert by_name["clean_pass"]["online_lookup_suspect"] is False
    assert by_name["clean_pass"]["screened_reward"] == 1.0
    assert by_name["clean_pass"]["harness_suspect"] is False
    assert by_name["keenable_cheat"]["online_lookup_suspect"] is True
    assert by_name["keenable_cheat"]["reward"] == 1.0 and by_name["keenable_cheat"]["screened_reward"] == 0.0
    assert by_name["hung_then_cancelled"]["harness_suspect"] is True
    assert ledger["online_lookup_suspect_count"] == 1
    assert ledger["reward_1_clean_count"] == 1
    assert ledger["harness_suspect_count"] == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX flock")
def test_disjoint_cpuset_allocator_and_json_and_yaml_compose_injection(tmp_path):
    pool = harbor_vcpu_cpuset.DisjointCPUSetPool(tmp_path / "cpuset.json", [0, 1, 2, 3])
    c1 = pool.acquire("session-a", 2)
    c2 = pool.acquire("session-b", 2)
    assert c1 == [0, 1] and c2 == [2, 3] and set(c1).isdisjoint(c2)
    with pytest.raises(RuntimeError, match="insufficient free vCPUs"):
        pool.acquire("session-c", 1)
    pool.release("session-a")
    assert pool.acquire("session-c", 2) == [0, 1]

    sample_json = json.dumps({"services": {"main": {"cpus": 2.0, "mem_limit": "4096m"}}}, indent=2)
    patched_json = json.loads(harbor_vcpu_cpuset.inject_cpuset_into_compose_yaml(sample_json, [4, 5]))
    assert patched_json["services"]["main"]["cpuset"] == "4,5"

    sample_yaml = "services:\n  main:\n    cpus: 2\n    mem_limit: 4g\n"
    patched_yaml = harbor_vcpu_cpuset.inject_cpuset_into_compose_yaml(sample_yaml, [4, 5])
    assert 'cpuset: "4,5"' in patched_yaml


# --- 4. Effort bounds, review cap provenance (redacted), and FrontierHarness container env ---------------------

def test_effort_bounds_review_cap_provenance_and_keenable_env(tmp_path, monkeypatch):
    model = "z-ai/glm-5.3-flash"
    run_tb.apply_all_model(model)
    agent = tb_agent.OuroborosTerminalBenchAgent(
        logs_dir=tmp_path / "agent", ouroboros_model=model, reasoning_effort="high",
        disable_agent_web="false", websearch_backend="ddgs", context_mode="low",
        host_settings_path=str(tmp_path / "none.json"),
    )
    env = agent._container_env()
    assert (env["OUROBOROS_EFFORT_TASK"], env["OUROBOROS_EFFORT_MIN"], env["OUROBOROS_EFFORT_MAX"]) == ("high",) * 3
    assert env["OUROBOROS_TASK_REVIEW_MODE"] == "auto"
    assert env["OUROBOROS_MODEL_LIGHT"] == model
    assert env["OUROBOROS_CONTEXT_MODE"] == "low"
    assert env["OUROBOROS_WEBSEARCH_BACKEND"] == "ddgs"
    assert env["OUROBOROS_MAIN_WEB_SEARCH"] == "off"
    assert env["OUROBOROS_CHROMIUM_SANDBOX"] == "off"
    assert env["OUROBOROS_STARTER_SKILLS"] == '["ouroboros/keenable"]'
    assert env["OUROBOROS_FINALIZATION_GRACE_SEC"] == "15"

    override_agent = tb_agent.OuroborosTerminalBenchAgent(
        logs_dir=tmp_path / "agent2", ouroboros_model=model,
        host_settings_path=str(tmp_path / "none.json"),
    )
    override_agent._extra_env = {"OUROBOROS_FINALIZATION_GRACE_SEC": "45"}
    assert override_agent._container_env()["OUROBOROS_FINALIZATION_GRACE_SEC"] == "45"

    secret = "secret-invalid-cap-value"
    prov = tb_agent.review_cycles_provenance({}, {"OUROBOROS_REVIEW_MAX_CYCLES": secret})
    assert prov == {"review_max_cycles": "2", "review_max_cycles_source": "default", "review_max_cycles_invalid": "agent_env"}
    assert secret not in json.dumps(prov)


def test_run_skips_start_server_when_prewarmed_ready(tmp_path, monkeypatch):
    agent = tb_agent.OuroborosTerminalBenchAgent(
        logs_dir=tmp_path / "agent", ouroboros_model="z-ai/glm-5.3-flash",
        task_timeout_sec=900, host_settings_path=str(tmp_path / "none.json"),
    )
    started = []
    ready = [True]

    class _Env:
        async def upload_file(self, src, dst): pass
        async def exec(self, command, **kwargs):
            return SimpleNamespace(return_code=0, stdout='{"status": "completed", "cost_usd": 0.01}\n', stderr="")

    async def _fake_ready(env): return ready[0]
    async def _fake_start(env, cenv): started.append(True)
    async def _noop(*a, **k): return {}

    monkeypatch.setattr(agent, "_server_ready", _fake_ready)
    monkeypatch.setattr(agent, "_start_server", _fake_start)
    monkeypatch.setattr(agent, "_enforce_container_secret_policy", lambda _e: None)
    monkeypatch.setattr(agent, "_openrouter_credit_preflight", lambda _s: None)
    monkeypatch.setattr(agent, "_network_preflight", _noop)
    monkeypatch.setattr(agent, "_resolve_workspace_dir", _noop)
    monkeypatch.setattr(agent, "_ensure_workspace_git_root", _noop)
    monkeypatch.setattr(agent, "_settle_trial", _noop)

    asyncio.run(agent.run("Do the task.", _Env(), SimpleNamespace(metadata={})))
    assert started == [], "pre-warmed ready server must not be restarted inside run()"
    ready[0] = False
    asyncio.run(agent.run("Do the task.", _Env(), SimpleNamespace(metadata={})))
    assert started == [True], "unready server must still be started inside run()"


