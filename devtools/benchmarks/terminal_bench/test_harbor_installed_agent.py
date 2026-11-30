"""The installed Harbor adapter: the task deadline, the runner's task poll, review and effort parity.

Run explicitly (CI runs ``devtools/benchmarks`` as a directory):
    PYTHONPATH=<repo> python -m pytest devtools/benchmarks/terminal_bench/test_harbor_installed_agent.py
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
import urllib.error
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import devtools.benchmarks.terminal_bench.harbor_installed_agent as tb_agent
from devtools.benchmarks.terminal_bench import run_tb

REPO = pathlib.Path(__file__).resolve().parents[3]
FH_DATASET = "frontier-harness-eval/frontier-harness-eval@v1.1.0"
DIGEST = "6db99a33495fcd7489072a4753a365e0cb4db9ea64c2b3f85a8b44db984fd0d3"
_FORWARDED = ("OUROBOROS_SUBAGENTS", "OUROBOROS_EFFORT_TASK", "OUROBOROS_EFFORT_MAX", "OUROBOROS_EFFORT_MIN",
              "OUROBOROS_REVIEW_MAX_CYCLES", "OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_WEBSEARCH_MODEL")


@pytest.fixture(autouse=True)
def _hermetic_environment():
    """``run_tb.apply_all_model`` writes the roster into ``os.environ`` (the launcher's real behaviour); restore
    the environment afterwards and start without an operator's forwarded settings."""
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
    path.write_text(f'[agent]\ntimeout_sec = {timeout_sec}\n\n[verifier]\ntimeout_sec = 900.0\n', encoding="utf-8")
    return path


def _trial_dir(root: pathlib.Path, name: str, task: dict) -> pathlib.Path:
    """A trial directory as Harbor leaves it before ``agent.run``: ``config.json`` with the task block."""
    trial = root / "trials" / name
    (trial / "agent").mkdir(parents=True)
    (trial / "config.json").write_text(json.dumps({"task": task, "trial_name": name}), encoding="utf-8")
    return trial


def _runner_source(command: str) -> str:
    return command.split("cat > /tmp/run_ouroboros_task.py <<'PY'\n", 1)[1].split("\nPY\n", 1)[0]


def _runner_namespace(tmp_path: pathlib.Path, **overrides) -> dict:
    """The in-container runner loaded as a module (its ``main`` guarded), its log paths moved under tmp."""
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path / "trial" / "agent", task_timeout_sec=900,
                                                 host_settings_path=str(tmp_path / "none.json"))
    calls = []

    class _Env:
        async def exec(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(return_code=0, stdout='{"status": "completed"}', stderr="")

    asyncio.run(agent._run_ouroboros_task(_Env(), {}))
    namespace = {"__name__": "run_ouroboros_task_under_test"}
    exec(compile(_runner_source(calls[-1]["command"]), "run_ouroboros_task.py", "exec"), namespace)
    logs = tmp_path / "container-logs"
    logs.mkdir(parents=True)
    for key in ("instruction_path", "run_log", "stderr_log", "task_id_path", "task_result_path",
                "run_summary_path", "server_pid_path", "runner_identity_path", "runner_stop_path"):
        namespace[key] = logs / pathlib.Path(str(namespace[key])).name
    namespace.update(overrides)
    return namespace


def _no_pause(seconds):
    raise AssertionError(f"unexpected {seconds}s pause before giving up")


def _events(namespace: dict) -> list[dict]:
    path = namespace["run_log"]
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


# --- 1. The task deadline reaches the agent ------------------------------------------------------------------

def test_frontierharness_deadline_reaches_the_agent_from_the_tasks_own_directory(tmp_path, monkeypatch):
    """FrontierHarness ships its tasks as ``terminal-bench/<task>`` packages inside the dataset
    ``frontier-harness-eval/...``, so the dataset's org names no cache entry, and a launcher's own trial
    names (``e2__<task>__…``) defeat the ``<task>__<hash>`` reading: in the Max and Low series 215 of 215
    trials ran without a deadline. The task directory Harbor built the trial's environment from holds the
    task's own ``task.toml``, and its cap travels into ``POST /api/tasks`` as the agent's ``deadline_at``."""
    from ouroboros.gateway._helpers import task_time_limits

    cache = tmp_path / "packages"
    task_dir = cache / "terminal-bench" / "fix-ocaml-gc" / DIGEST
    _task_toml(task_dir, 3600.0)
    (task_dir / "environment").mkdir()
    # A same-named task of another benchmark with another cap: the trial's own task wins, never a neighbour.
    _task_toml(cache / "frontier-bench" / "fix-ocaml-gc" / ("a" * 64), 600.0)
    monkeypatch.setattr(tb_agent.OuroborosTerminalBenchAgent, "_PACKAGE_CACHE_DIR", cache)
    trial = _trial_dir(tmp_path, "e2__fix-ocaml-gc__s1t1_5f2a", {
        "name": "terminal-bench/fix-ocaml-gc", "ref": f"sha256:{DIGEST}",
        "source": "frontier-harness-eval/frontier-harness-eval",
    })
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=trial / "agent", dataset=FH_DATASET,
                                                 host_settings_path=str(tmp_path / "none.json"))

    async def _noop(*_args, **_kwargs):
        return {}

    for name in ("_network_preflight", "_resolve_workspace_dir", "_ensure_workspace_git_root", "_start_server",
                 "_capture_current_task_summary", "_emit_trajectory", "_stop_server"):
        monkeypatch.setattr(agent, name, _noop)
    monkeypatch.setattr(agent, "_container_env", lambda: {})
    monkeypatch.setattr(agent, "_enforce_container_secret_policy", lambda _env: None)
    monkeypatch.setattr(agent, "_openrouter_credit_preflight", lambda _settings: None)
    calls = []

    class _Environment:
        environment_dir = task_dir / "environment"

        async def upload_file(self, *_args, **_kwargs):
            return None

        async def exec(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(return_code=0, stdout='{"status": "completed", "task_id": "t1"}', stderr="")

    context = SimpleNamespace(metadata={})
    asyncio.run(agent.run("Fix the GC.", _Environment(), context))

    assert agent.task_timeout_sec == 3600
    assert context.metadata["task_timeout_sec"] == 3600
    assert context.metadata["task_timeout_source"] == "task_dir"
    runner = _runner_source(calls[-1]["command"])
    handed = int(re.search(r"^\s*task_timeout = (\d+)$", runner, re.M).group(1))
    assert 3600 - 105 - 5 <= handed <= 3600 - 105  # the cap minus the run's own elapsed time and the margin
    assert calls[-1]["timeout_sec"] == 3600 + 60

    # The body the runner POSTs, read by the gateway's own rule: the agent's task carries the deadline.
    posted = []
    namespace = {"__name__": "run_ouroboros_task_under_test"}
    exec(compile(runner, "run_ouroboros_task.py", "exec"), namespace)
    logs = tmp_path / "container-logs"
    logs.mkdir()
    for key in ("instruction_path", "run_log", "stderr_log", "task_id_path", "task_result_path", "run_summary_path",
                "runner_identity_path", "runner_stop_path"):
        namespace[key] = logs / pathlib.Path(str(namespace[key])).name
    namespace["instruction_path"].write_text("Fix the GC.", encoding="utf-8")

    def _api(method, path, body=None, timeout=30):
        if method == "POST":
            posted.append(body)
            return {"task_id": "t1"}
        return {"status": "completed", "task_id": "t1"}

    namespace["api"] = _api
    with pytest.raises(SystemExit) as finished:
        namespace["main"]()
    assert finished.value.code == 0
    assert posted[0]["timeout_sec"] == handed
    deadline = task_time_limits(posted[0], posted[0]["metadata"])["deadline_at"]
    remaining = datetime.fromisoformat(deadline.replace("Z", "+00:00")).timestamp() - time.time()
    assert handed - 60 < remaining <= handed + 1


def test_the_manifest_is_parsed_as_toml_with_its_fraction_kept(tmp_path):
    """``timeout_sec = 3_600`` is 3600 to Harbor; the old numeric-prefix reader took 3 and posted a one-second
    deadline. A fraction survives the multiplier: 0.5s times 3 is a 1s cap, not 0."""
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text('[agent]\ntimeout_sec = 3_600\n', encoding="utf-8")
    (task_dir / "environment").mkdir()
    trial = _trial_dir(tmp_path, "t__x", {"path": str(task_dir)})
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=trial / "agent")
    environment = SimpleNamespace(environment_dir=task_dir / "environment")
    assert agent._resolve_task_timeout_from_dataset(object(), environment) == 3600
    (task_dir / "task.toml").write_text('[agent]\ntimeout_sec = 0.5\n', encoding="utf-8")
    (trial / "config.json").write_text(json.dumps({"timeout_multiplier": 3.0}), encoding="utf-8")
    assert agent._resolve_task_timeout_from_dataset(object(), environment) == 1
    assert agent._task_timeout_manifest_sec == 0.5


@pytest.mark.parametrize(("config", "manifest", "expected"), [
    ({"timeout_multiplier": None, "agent": {"override_timeout_sec": 420}}, 900.5, 420),
    ({"timeout_multiplier": "bad"}, 0.5, None),
    ({"timeout_multiplier": "bad"}, 900.5, 900),
])
def test_timeout_config_keeps_integer_manifest_contract(tmp_path, config, manifest, expected):
    trial = _trial_dir(tmp_path, "t__x", {})
    (trial / "config.json").write_text(json.dumps(config), encoding="utf-8")
    cap = tb_agent.OuroborosTerminalBenchAgent(logs_dir=trial / "agent")._harbor_agent_timeout(manifest)
    assert cap is None if expected is None else type(cap) is int and cap == expected


# --- 2. One slow poll answer no longer ends the trial ---------------------------------------------------------

class _SlowThenFinal(BaseHTTPRequestHandler):
    """The first task read answers after the client's read timeout; the next one reports the task done."""

    calls = 0

    def do_GET(self):  # noqa: N802 - http.server API
        type(self).calls += 1
        if type(self).calls == 1:
            time.sleep(1.0)
        body = json.dumps({"status": "completed", "task_id": "t1"})
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *_args):
        pass


def test_a_poll_timeout_is_retried_while_the_server_lives_and_the_deadline_is_ahead(tmp_path):
    """In R3, one 30-second poll timeout killed two trials (fix-ocaml-gc at minute 13 of 60, sam-cell-seg at
    minute 45 of 120) as harness failures. A real socket read timeout is now a pause and a retry."""
    _SlowThenFinal.calls = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowThenFinal)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        pauses = []
        namespace = _runner_namespace(tmp_path, SERVER_URL=f"http://127.0.0.1:{server.server_address[1]}",
                                      server_alive=lambda: True)
        result, gave_up, error = namespace["poll_task"](
            "t1", time.time() + 600, sleep=pauses.append, request_timeout=0.3)
    finally:
        server.shutdown()
        server.server_close()
    assert (result["status"], gave_up, error) == ("completed", "", "")
    assert _SlowThenFinal.calls == 2 and pauses == [2]
    retry, recovered = _events(namespace)
    assert retry["type"] == "poll_retry" and retry["server_alive"] is True and retry["retry_in_sec"] == 2
    assert "timed out" in retry["error"].lower()
    assert recovered == {"type": "poll_recovered", "task_id": "t1", "attempts": 1}


def test_poll_gives_up_only_on_a_gone_server_or_a_passed_deadline(tmp_path):
    def _timing_out(method, path, body=None, timeout=30):
        raise TimeoutError("timed out")

    gone = _runner_namespace(tmp_path / "gone", api=_timing_out, server_alive=lambda: False)
    assert gone["poll_task"]("t1", time.time() + 600, sleep=_no_pause) == ({}, "server_exited", "TimeoutError: timed out")

    late = _runner_namespace(tmp_path / "late", api=_timing_out, server_alive=lambda: True)
    assert late["poll_task"]("t1", 100.0, sleep=_no_pause, clock=lambda: 101.0)[1] == "deadline_passed"

    # Unknown liveness is not "gone": the poll keeps retrying (here until the clock passes the deadline).
    ticks, pauses = iter((10.0, 20.0, 30.0, 40.0, 200.0)), []
    unknown = _runner_namespace(tmp_path / "unknown", api=_timing_out, server_alive=lambda: None)
    assert unknown["poll_task"]("t1", 100.0, sleep=pauses.append, clock=lambda: next(ticks))[1] == "deadline_passed"
    assert pauses == [2, 4]
    assert [event["type"] for event in _events(unknown)] == ["poll_retry", "poll_retry", "poll_gave_up"]

    # A 4xx is an answer, not a hiccup: it still ends the runner at once.
    def _not_found(method, path, body=None, timeout=30):
        raise urllib.error.HTTPError(path, 404, "Not Found", {}, io.BytesIO(b"{}"))

    lost = _runner_namespace(tmp_path / "lost", api=_not_found, server_alive=lambda: True)
    with pytest.raises(urllib.error.HTTPError):
        lost["poll_task"]("t1", None, sleep=_no_pause)


def test_a_trial_whose_last_polls_retried_a_live_server_is_flagged_harness_suspect(tmp_path):
    """A server that stays alive and never answers now runs until Harbor's kill, filed as ``cancelled``, the bucket
    the owner's reports present as honest agent timeouts; the trial row reads the runner's poll log to flag it."""
    job = tmp_path / "job"
    logs = {"hung": [{"type": "task_event"}, {"type": "poll_retry", "server_alive": True}],
            "recovered": [{"type": "poll_retry", "server_alive": True}, {"type": "poll_recovered"}],
            "cleanup_final": [{"type": "poll_retry", "server_alive": True},
                              {"type": "poll_gave_up", "reason": "deadline_passed", "attempts": 1},
                              {"type": "final", "captured_after_cancellation": True},
                              {"type": "poll_recovered"}],
            "killed_but_honest": [{"type": "task_event"}, {"type": "final", "captured_after_cancellation": True},
                                  {"type": "poll_retry", "server_alive": True}, {"type": "poll_gave_up"}],
            "gone": [{"type": "poll_retry", "server_alive": True}, {"type": "poll_gave_up", "reason": "server_exited"}],
            "unicode_final": [{"type": "poll_retry", "server_alive": True}, "{not json}",
                              {"type": "final", "reply": "two\u2028parts"}],
            "old_recovery": [{"type": "poll_retry", "server_alive": True}, {"type": "poll_gave_up", "attempts": 0}]}
    for name, events in logs.items():
        (job / name / "agent").mkdir(parents=True)
        (job / name / "result.json").write_text(json.dumps({
            "task_name": name, "trial_name": name, "exception_info": {"exception_type": "AgentTimeoutError"}}))
        (job / name / "agent" / "ouroboros-run.jsonl").write_text(
            "".join((event if isinstance(event, str) else json.dumps(event, ensure_ascii=False)) + "\n"
                    for event in events), encoding="utf-8")
    ledger = run_tb.write_disclosure_ledger(job_dir=job, out_path=tmp_path / "ledger.json", run_meta={})
    assert {t["trial_name"]: t["harness_suspect"] for t in ledger["trials"]} == {
        "gone": False, "hung": True, "killed_but_honest": False, "recovered": False,
        "cleanup_final": True, "unicode_final": False, "old_recovery": False}
    assert ledger["harness_suspect_count"] == 2


def test_interrupted_capture_stops_runner_before_poll_error_is_written(tmp_path):
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path / "agent")
    calls = []

    class _Environment:
        async def exec(self, **kwargs):
            calls.append(kwargs["command"])

    namespace = _runner_namespace(tmp_path)
    asyncio.run(agent._capture_current_task_summary(_Environment(), interrupted=True))
    script = calls[0].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    script = script.replace('"/logs/agent"', repr(str(namespace["run_log"].parent)))

    def _lost_connection(*_args, **_kwargs):
        with pytest.raises(SystemExit) as captured:
            exec(compile(script, "capture_task.py", "exec"), {})
        assert captured.value.code == 0
        raise ConnectionError("synthetic teardown")

    namespace["api"] = _lost_connection
    with pytest.raises(SystemExit) as stopped:
        namespace["poll_task"]("t1", sleep=_no_pause)
    assert stopped.value.code == 1
    assert namespace["runner_stop_path"].is_file()
    assert _events(namespace) == []


@pytest.mark.parametrize("measured_birth,signals", [("123", [(87, 15)]), ("456", [])])
def test_interrupted_capture_signals_only_the_measured_runner(tmp_path, monkeypatch, measured_birth, signals):
    import os
    import signal

    opened, sent, closed = [], [], []
    logs, proc = tmp_path / "agent", tmp_path / "proc"
    logs.mkdir()
    (logs / "ouroboros-runner.pid").write_text(f"42 {measured_birth}", encoding="utf-8")
    (proc / "42").mkdir(parents=True)
    (proc / "42" / "stat").write_text("42 (runner) " + "0 " * 19 + "123", encoding="utf-8")
    (proc / "42" / "cmdline").write_bytes(b"python\0/tmp/run_ouroboros_task.py\0")
    monkeypatch.setattr(os, "pidfd_open", lambda pid: opened.append(pid) or 87, raising=False)
    monkeypatch.setattr(signal, "pidfd_send_signal", lambda fd, sig: sent.append((fd, sig)), raising=False)
    close = os.close
    monkeypatch.setattr(os, "close", lambda fd: closed.append(fd) if fd == 87 else close(fd))

    class _Environment:
        async def exec(self, *, command, **_kwargs):
            source = command.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
            source = source.replace('"/logs/agent"', repr(str(logs))).replace('"/proc"', repr(str(proc)))
            with pytest.raises(SystemExit) as exited:
                exec(compile(source, "capture_task.py", "exec"), {})
            assert exited.value.code == 0

    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=logs)
    asyncio.run(agent._capture_current_task_summary(_Environment(), interrupted=True))
    assert opened == [42] and sent == signals and closed == [87]
    assert (logs / "ouroboros-runner.stop").exists()


def test_every_read_and_pause_fits_in_what_is_left_of_the_deadline(tmp_path):
    """With 30.5s left a 30s read that times out leaves a 0.5s pause and then nothing: the old poll slept 2s and read
    for another 30s, ending 31.5s past the deadline; an unbroken run of nonterminal answers never stopped at all."""
    now, reads, pauses = [0.0], [], []

    def _sleep(seconds):
        assert len(pauses) < 20, "the poll ignores the deadline"
        pauses.append(seconds)
        now[0] += seconds

    def _timing_out(method, path, body=None, timeout=30):
        reads.append(timeout)
        now[0] += timeout
        raise TimeoutError("timed out")

    slow = _runner_namespace(tmp_path / "slow", api=_timing_out, server_alive=lambda: True)
    assert slow["poll_task"]("t1", 30.5, sleep=_sleep, clock=lambda: now[0])[1] == "deadline_passed"
    assert reads == [30] and pauses == [pytest.approx(0.5)] and now[0] == pytest.approx(30.5)

    now[0], pauses[:] = 0.0, []
    running = _runner_namespace(tmp_path / "running", api=lambda *_a, **_k: {"status": "running"},
                                server_alive=lambda: True)
    assert running["poll_task"]("t1", 5.0, sleep=_sleep, clock=lambda: now[0])[1] == "deadline_passed"
    assert pauses == [2, 2, 1] and now[0] == 5.0

    now[0], reads[:] = 29.0, []
    _runner_namespace(tmp_path / "near", api=_timing_out, server_alive=lambda: False)["poll_task"](
        "t1", 30.5, sleep=_no_pause, clock=lambda: now[0])
    assert reads == [1.5]  # a read never waits past the deadline either


def test_a_deadline_the_runner_reaches_first_is_harbors_agent_timeout(tmp_path):
    """Harbor's single-step trial records an AgentTimeoutError and still runs the verifier; a RuntimeError skips it.
    The runner reaching the deadline first is that timeout, not a harness failure (a gone server still is)."""
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path / "agent", host_settings_path=str(tmp_path / "x"))
    summary = {"return_code": 1, "status": "poll_failed", "reason_code": "deadline_passed", "error": ""}

    class _Env:
        async def exec(self, **_kwargs):
            return SimpleNamespace(return_code=1, stdout=json.dumps(summary), stderr="")

    with pytest.raises(asyncio.TimeoutError) as raised:
        asyncio.run(agent._run_ouroboros_task(_Env(), {}))
    assert not isinstance(raised.value, RuntimeError)


def test_a_known_cap_with_under_a_second_left_still_hands_the_agent_a_deadline(tmp_path):
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path / "agent", task_timeout_sec=106)
    agent._run_started_monotonic = time.monotonic() - 0.5  # 106 - 0.5 - 105 = 0.5s: int() made it 0, no deadline
    assert agent._effective_task_timeout_sec() == 1
    assert tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path / "blind")._effective_task_timeout_sec() == 0


def test_the_poll_deadline_is_what_is_left_of_harbors_phase_not_the_agents_floor(tmp_path):
    """With 60s of the Harbor phase left the agent gets its 1s floor, but polling used to run 1 + 105 = 106s."""
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path / "agent", task_timeout_sec=900,
                                                 host_settings_path=str(tmp_path / "none.json"))
    agent._run_started_monotonic = time.monotonic() - 840
    calls = []

    class _Env:
        async def exec(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(return_code=0, stdout='{"status": "completed"}', stderr="")

    asyncio.run(agent._run_ouroboros_task(_Env(), {}))
    runner = _runner_source(calls[-1]["command"])
    assert int(re.search(r"^\s*task_timeout = (\d+)$", runner, re.M).group(1)) == 1
    assert 59.0 < float(re.search(r"^\s*harbor_left = ([0-9.]+)$", runner, re.M).group(1)) <= 60.0
    assert "poll_deadline = started + harbor_left if task_timeout > 0 else None" in runner


def _cancellable_agent(tmp_path, monkeypatch, capture_sec: float, *, poll_wait=False):
    """An agent whose runner hits its deadline and whose summary capture takes ``capture_sec``; records the cleanup."""
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path / "agent", host_settings_path=str(tmp_path / "x"))
    steps = []

    async def _noop(*_args, **_kwargs):
        return {}

    async def _deadline(*_args, **_kwargs):
        if poll_wait:
            await asyncio.Future()
        raise tb_agent._AgentTimeoutError("Ouroboros task reached the trial deadline")

    async def _capture(*_args, **_kwargs):
        await asyncio.sleep(capture_sec)
        steps.append("summary")

    async def _step(name):
        steps.append(name)
        return {}

    for name in ("_network_preflight", "_resolve_workspace_dir", "_ensure_workspace_git_root", "_start_server"):
        monkeypatch.setattr(agent, name, _noop)
    monkeypatch.setattr(agent, "_run_ouroboros_task", _deadline)
    monkeypatch.setattr(agent, "_capture_current_task_summary", _capture)
    monkeypatch.setattr(agent, "_emit_trajectory", lambda *_a: _step("trajectory"))
    monkeypatch.setattr(agent, "_stop_server", lambda *_a: _step("stop"))
    monkeypatch.setattr(agent, "_container_env", lambda: {})
    monkeypatch.setattr(agent, "_enforce_container_secret_policy", lambda _env: None)
    monkeypatch.setattr(agent, "_openrouter_credit_preflight", lambda _settings: None)

    class _Environment:
        async def upload_file(self, *_args, **_kwargs):
            return None

    async def _harbor():  # Harbor's agent phase: asyncio.wait_for around agent.run
        await asyncio.wait_for(agent.run("Solve it.", _Environment(), SimpleNamespace(metadata={})), timeout=0.05)

    return agent, steps, _harbor


def test_harbors_timeout_during_cleanup_still_finishes_it_before_returning(tmp_path, monkeypatch):
    """The runner signalled its deadline; Harbor's outer timer then cancelled the summary capture, which skipped the
    trajectory and the server stop, so the shared verifier could start with the solver still running."""
    _agent, steps, harbor = _cancellable_agent(tmp_path, monkeypatch, capture_sec=0.3)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(harbor())
    assert steps == ["summary", "stop", "trajectory"]


@pytest.mark.parametrize("poll_wait", [False, True])
def test_a_cleanup_that_outlives_its_bound_is_abandoned_with_the_server_stopped(tmp_path, monkeypatch, poll_wait):
    agent, steps, harbor = _cancellable_agent(tmp_path, monkeypatch, capture_sec=5.0, poll_wait=poll_wait)
    monkeypatch.setattr(agent, "_SETTLE_AFTER_CANCEL_SEC", 0.1)
    started = time.monotonic()
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(harbor())
    assert steps == ["stop"] and time.monotonic() - started < 3


def test_an_interrupted_trial_keeps_its_deadline_and_review_cap_audit(tmp_path, monkeypatch):
    """The audit fields used to be written only on a normal return, so exactly the trials a deadline audit needs
    (Harbor's timeout, a failed runner) carried none."""
    task_dir = tmp_path / "task"
    _task_toml(task_dir, 900.0)
    (task_dir / "environment").mkdir()
    trial = _trial_dir(tmp_path, "t__x", {"path": str(task_dir)})
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=trial / "agent", host_settings_path=str(tmp_path / "x"))

    async def _noop(*_args, **_kwargs):
        return {}

    async def _fails(*_args, **_kwargs):
        raise RuntimeError("Ouroboros task runner failed")

    for name in ("_network_preflight", "_resolve_workspace_dir", "_ensure_workspace_git_root", "_start_server",
                 "_capture_current_task_summary", "_emit_trajectory", "_stop_server"):
        monkeypatch.setattr(agent, name, _noop)
    monkeypatch.setattr(agent, "_run_ouroboros_task", _fails)
    monkeypatch.setattr(agent, "_container_env", lambda: {})
    monkeypatch.setattr(agent, "_enforce_container_secret_policy", lambda _env: None)
    monkeypatch.setattr(agent, "_openrouter_credit_preflight", lambda _settings: None)

    class _Environment:
        environment_dir = task_dir / "environment"

        async def upload_file(self, *_args, **_kwargs):
            return None

    context = SimpleNamespace(metadata=None)
    with pytest.raises(RuntimeError):
        asyncio.run(agent.run("Solve it.", _Environment(), context))
    assert {key: context.metadata[key] for key in ("task_timeout_sec", "task_timeout_source", "task_timeout_manifest_sec",
                                                   "review_max_cycles", "review_max_cycles_source")} == {
        "task_timeout_sec": 900, "task_timeout_source": "task_dir", "task_timeout_manifest_sec": 900,
        "review_max_cycles": "2", "review_max_cycles_source": "default"}
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "unlimited")
    assert tb_agent.review_cycles_provenance({"OUROBOROS_REVIEW_MAX_CYCLES": "3"}) == {
        "review_max_cycles": "unlimited", "review_max_cycles_source": "env"}
    monkeypatch.delenv("OUROBOROS_REVIEW_MAX_CYCLES")
    assert tb_agent.review_cycles_provenance({"OUROBOROS_REVIEW_MAX_CYCLES": "3"})["review_max_cycles_source"] == "settings"


def test_the_recorded_review_cap_is_the_one_the_runtime_enforces(monkeypatch):
    """``review_cycles.review_max_cycles`` runs a refused value (``0``) as the shipped 2; the record said 0."""
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "0")
    assert tb_agent.review_cycles_provenance({}) == {
        "review_max_cycles": "2", "review_max_cycles_source": "default", "review_max_cycles_invalid": "env"}
    assert tb_agent.review_cycles_provenance({}, {"OUROBOROS_REVIEW_MAX_CYCLES": "inf"}) == {
        "review_max_cycles": "unlimited", "review_max_cycles_source": "agent_env"}


@pytest.mark.parametrize("min_from_env", [False, True])
def test_undeclared_effort_preserves_explicit_helper_bounds(tmp_path, monkeypatch, min_from_env):
    keys = ("OUROBOROS_EFFORT_MIN", "OUROBOROS_EFFORT_TASK", "OUROBOROS_EFFORT_MAX")
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(dict(zip(keys, ("medium", "xhigh", "high")))))
    if min_from_env:
        monkeypatch.setenv(keys[0], "high")
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path / "agent", host_settings_path=str(settings))
    env = agent._container_env()
    assert tuple(env.get(key) for key in keys) == ("high" if min_from_env else "medium", "xhigh", "high")


def test_harbors_agent_env_outranks_the_host_cap_in_the_server_and_both_records(tmp_path, monkeypatch):
    """Host settings 2 and ``--agent-env OUROBOROS_REVIEW_MAX_CYCLES=4``: the server ran 4, both records said 2."""
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"OUROBOROS_REVIEW_MAX_CYCLES": "2"}), encoding="utf-8")
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path / "agent", host_settings_path=str(settings))
    agent._extra_env = {"OUROBOROS_REVIEW_MAX_CYCLES": "4"}  # BaseInstalledAgent's store of Harbor's agent env
    assert agent._container_env()["OUROBOROS_REVIEW_MAX_CYCLES"] == "4"
    config = run_tb.HarborCommandConfig(
        dataset=run_tb.DEFAULT_DATASET, model="", k=1, jobs_dir=tmp_path / "jobs", harbor_bin="harbor", n_concurrent=1,
        task_filters=[], settings_path=settings, execute=False, light_model="",
        agent_env=("OUROBOROS_REVIEW_MAX_CYCLES=4",))
    manifest: dict = {}
    run_tb.augment_manifest(manifest, config)
    expected = {"review_max_cycles": "4", "review_max_cycles_source": "agent_env"}
    assert {key: manifest["harness"][key] for key in expected} == expected
    assert tb_agent.review_cycles_provenance(agent._host_settings(), agent._extra_env) == expected
    assert manifest["harness"]["profile_evidence"] == "launch_projection_not_effective_environment"
    secret = "synthetic-private-value-in-invalid-cap"
    run_tb.augment_manifest(manifest, run_tb.HarborCommandConfig(
        **{**config.__dict__, "agent_env": (f"OUROBOROS_REVIEW_MAX_CYCLES={secret}",)}))
    assert manifest["harness"]["review_max_cycles_invalid"] == "agent_env"
    assert manifest["harness"]["review_max_cycles_source"] == "default"
    assert secret not in json.dumps(manifest)


def test_the_manifest_records_the_roster_the_container_runs_and_what_delegation_may_pick(tmp_path, monkeypatch):
    """With --model and --allow-subagents the container kept a host API reviewer on a second model, and delegation
    accepted that row, while the manifest showed a measured-model reviewer in its place."""
    from devtools.benchmarks.common.model_slots import BENCHMARK_SUBAGENT_ID

    model = "z-ai/glm-5.3-flash"
    host = json.dumps({"enabled": True, "items": [
        {"subagent_id": "api-seat", "recommended_use": "Reviewer.", "review_eligible": True,
         "route": {"kind": "api_model", "target_id": "foreign/reviewer"}}]})
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", host)
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path / "agent", ouroboros_model=model,
                                                 host_settings_path=str(tmp_path / "none.json"))
    container = json.loads(agent._container_env()["OUROBOROS_SUBAGENTS"])
    config = run_tb.HarborCommandConfig(
        dataset=run_tb.DEFAULT_DATASET, model=model, k=1, jobs_dir=tmp_path / "jobs", harbor_bin="harbor",
        n_concurrent=1, task_filters=[], settings_path=tmp_path / "none.json", execute=False, light_model="",
        allow_subagents=True)
    manifest: dict = {}
    run_tb.augment_manifest(manifest, config)
    assert manifest["available_subagents"] == container
    assert [row["route"]["target_id"] for row in container["items"]] == [model, "foreign/reviewer"]
    assert manifest["available_subagents_selectable"] == [BENCHMARK_SUBAGENT_ID, "api-seat"]
    run_tb.augment_manifest(manifest, run_tb.HarborCommandConfig(**{**config.__dict__, "allow_subagents": False}))
    assert manifest["available_subagents_selectable"] == []


def test_the_trials_own_task_directory_decides_before_any_cache_lookup(tmp_path, monkeypatch):
    """A 900s git task picked up a same-named package's 300s cap. The task directory Harbor built the environment
    from decides, whatever the cache holds under the dataset's org."""
    cache = tmp_path / "packages"
    _task_toml(cache / "terminal-bench" / "build-it" / DIGEST, 300.0)
    monkeypatch.setattr(tb_agent.OuroborosTerminalBenchAgent, "_PACKAGE_CACHE_DIR", cache)
    checkout = tmp_path / "git-cache" / "build-it"
    _task_toml(checkout, 900.0)
    git = _trial_dir(tmp_path / "git", "build-it__a1", {
        "name": "terminal-bench/build-it", "git_url": "https://example.invalid/tasks.git", "path": "build-it"})
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=git / "agent", dataset="terminal-bench/terminal-bench-2-1")
    assert agent._resolve_task_timeout_from_dataset(object(), SimpleNamespace(environment_dir=checkout / "environment")) == 900
    assert agent._task_timeout_source == "task_dir"


def test_the_cap_handed_on_is_the_one_harbor_enforces(tmp_path):
    """Harbor's ``_compute_agent_timeout_sec``: override or the manifest, capped by max_timeout_sec, times the agent
    (else the global) multiplier. With a 900s manifest and multiplier 2 Harbor allows 1800s, not 900."""
    task_dir = tmp_path / "task"
    _task_toml(task_dir, 900.0)

    def _cap(**config):
        trial = _trial_dir(tmp_path / str(len(list(tmp_path.iterdir()))), "t__x", {"path": str(task_dir)})
        document = json.loads((trial / "config.json").read_text(encoding="utf-8"))
        (trial / "config.json").write_text(json.dumps({**document, **config}), encoding="utf-8")
        agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=trial / "agent")
        environment = SimpleNamespace(environment_dir=task_dir / "environment")
        return agent._resolve_task_timeout_from_dataset(object(), environment), agent._task_timeout_manifest_sec

    assert _cap(agent_timeout_multiplier=2.0) == (1800, 900)
    assert _cap(timeout_multiplier=1.5) == (1350, 900)
    assert _cap(timeout_multiplier=3.0, agent_timeout_multiplier=1.0) == (900, 900)
    assert _cap(agent={"override_timeout_sec": 1000, "max_timeout_sec": 600}, timeout_multiplier=1.5) == (900, 900)
    assert _cap(agent={"max_timeout_sec": 0, "override_timeout_sec": 0}) == (900, 900)  # 0 means unset, as in Harbor


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX PID probe")
def test_server_alive_reads_the_server_pid_file(tmp_path):
    namespace = _runner_namespace(tmp_path)
    pid_file = namespace["server_pid_path"]
    assert namespace["server_alive"]() is None  # no PID to check: unknown, never "gone"
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    assert namespace["server_alive"]() is True
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    pid_file.write_text(str(finished.pid), encoding="utf-8")
    assert namespace["server_alive"]() is False


def test_a_runner_that_gave_up_reports_why_and_stays_a_harness_failure(tmp_path, capsys):
    def _api(method, path, body=None, timeout=30):
        if method == "POST":
            return {"task_id": "t1"}
        raise ConnectionRefusedError("connection refused")

    namespace = _runner_namespace(tmp_path, api=_api, server_alive=lambda: False)
    namespace["instruction_path"].write_text("Solve it.", encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        namespace["main"]()
    assert stopped.value.code == 1
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert (summary["status"], summary["reason_code"]) == ("poll_failed", "server_exited")

    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path / "agent")

    class _Env:
        async def exec(self, **_kwargs):
            return SimpleNamespace(return_code=1, stdout=json.dumps(summary), stderr="")

    with pytest.raises(RuntimeError, match="poll_failed"):
        asyncio.run(agent._run_ouroboros_task(_Env(), {}))


# --- 3. Review cycles and effort follow the product and the task ----------------------------------------------

_CONTAINER_PROBE = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
from ouroboros import config
config.apply_settings_to_env(config.load_settings())
from ouroboros.review_cycles import review_max_cycles
from ouroboros.reviewer_slot_config import review_pool_slots
from ouroboros.settings_scales import choose_effort, effort_range
print(json.dumps({"cycles": review_max_cycles(), "reviewers": [slot.effort for slot in review_pool_slots()],
                  "helper": choose_effort("", binds=True, rng=effort_range())[0],
                  "asked_low": choose_effort("low", binds=True, rng=effort_range())[0]}))
"""


def _container_view(env: dict, root: pathlib.Path) -> dict:
    """What the container's own Ouroboros resolves from this env, with no settings.json (the task container)."""
    root.mkdir(parents=True, exist_ok=True)
    child = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(root), "TMPDIR": str(root),
             **{key: value for key, value in env.items() if key != "OUROBOROS_PID_FILE"},
             "OUROBOROS_DATA_DIR": str(root / "data"), "OUROBOROS_SETTINGS_PATH": str(root / "data" / "settings.json")}
    done = subprocess.run([sys.executable, "-I", "-B", "-c", _CONTAINER_PROBE, str(REPO)], env=child,
                          capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_review_is_capped_at_two_cycles_and_reviewer_and_helpers_run_at_the_task_effort(tmp_path, monkeypatch):
    """Owner's choice 27.11.2026: Required review with at most 2 cycles as shipped (the operator can still
    set the cap), and the reviewer and subagents at effort max like the task. The adapter used to pin
    ``unlimited`` against METHODOLOGY ("runs use the default") and the reviewer row was pinned ``low``."""
    model = "z-ai/glm-5.3-flash"
    run_tb.apply_all_model(model)
    agent = tb_agent.OuroborosTerminalBenchAgent(
        logs_dir=tmp_path / "agent", ouroboros_model=model, ouroboros_light_model=model, reasoning_effort="max",
        host_settings_path=str(tmp_path / "none.json"))
    env = agent._container_env()
    assert "OUROBOROS_REVIEW_MAX_CYCLES" not in env  # the container's shipped default decides
    assert (env["OUROBOROS_EFFORT_TASK"], env["OUROBOROS_EFFORT_MIN"], env["OUROBOROS_EFFORT_MAX"]) == ("max",) * 3
    # A helper or reviewer the task asks for ``low`` used to get it: only the ceiling was bound.
    assert _container_view(env, tmp_path / "container") == {
        "cycles": 2, "reviewers": ["max"], "helper": "max", "asked_low": "max"}
    run_tb.apply_all_model(model, review_effort="low")  # the operator's --review-effort pin still wins
    assert _container_view(agent._container_env(), tmp_path / "pinned")["reviewers"] == ["low"]
    run_tb.apply_all_model(model)

    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "unlimited")
    assert agent._container_env()["OUROBOROS_REVIEW_MAX_CYCLES"] == "unlimited"
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"OUROBOROS_REVIEW_MAX_CYCLES": "3"}), encoding="utf-8")
    monkeypatch.delenv("OUROBOROS_REVIEW_MAX_CYCLES")
    agent.host_settings_path = settings
    assert agent._container_env()["OUROBOROS_REVIEW_MAX_CYCLES"] == "3"


def test_the_declared_effort_is_the_ceiling_and_an_undeclared_run_forwards_the_operators(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_EFFORT_MAX", "ultra")
    declared = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path, reasoning_effort="high",
                                                    host_settings_path=str(tmp_path / "none.json"))
    env = declared._container_env()
    assert (env["OUROBOROS_EFFORT_TASK"], env["OUROBOROS_EFFORT_MIN"], env["OUROBOROS_EFFORT_MAX"]) == ("high",) * 3

    undeclared = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path, host_settings_path=str(tmp_path / "none.json"))
    assert undeclared._container_env()["OUROBOROS_EFFORT_MAX"] == "ultra"
