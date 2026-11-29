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
                "run_summary_path", "server_pid_path"):
        namespace[key] = logs / pathlib.Path(str(namespace[key])).name
    namespace.update(overrides)
    return namespace


def _no_pause(seconds):
    raise AssertionError(f"unexpected {seconds}s pause before giving up")


def _events(namespace: dict) -> list[dict]:
    path = namespace["run_log"]
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


# --- 1. The task deadline reaches the agent ------------------------------------------------------------------

def test_frontierharness_deadline_reaches_the_agent_from_the_trial_record(tmp_path, monkeypatch):
    """FrontierHarness ships its tasks as ``terminal-bench/<task>`` packages inside the dataset
    ``frontier-harness-eval/...``, so the dataset's org names no cache entry, and a launcher's own trial
    names (``e2__<task>__…``) defeat the ``<task>__<hash>`` reading: in the Max and Low series 215 of 215
    trials ran without a deadline. Harbor's record of the trial names the exact package the dataset
    manifest pins, and its cap travels into ``POST /api/tasks`` as the agent's ``deadline_at``."""
    from ouroboros.gateway._helpers import task_time_limits

    cache = tmp_path / "packages"
    _task_toml(cache / "terminal-bench" / "fix-ocaml-gc" / DIGEST, 3600.0)
    # A same-named task of another benchmark with another cap: the record's package wins, never a neighbour.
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
        async def upload_file(self, *_args, **_kwargs):
            return None

        async def exec(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(return_code=0, stdout='{"status": "completed", "task_id": "t1"}', stderr="")

    context = SimpleNamespace(metadata={})
    asyncio.run(agent.run("Fix the GC.", _Environment(), context))

    assert agent.task_timeout_sec == 3600
    assert context.metadata["task_timeout_sec"] == 3600
    assert context.metadata["task_timeout_source"] == "trial_record"
    runner = _runner_source(calls[-1]["command"])
    handed = int(re.search(r"^\s*task_timeout = (\d+)$", runner, re.M).group(1))
    assert 3600 - 105 - 5 <= handed <= 3600 - 105  # the cap minus the run's own elapsed time and the margin
    assert calls[-1]["timeout_sec"] == 3600 + 60
    # The runner's own give-up waits past Harbor's kill (margin + slack), so Harbor's graded timeout lands first.
    assert "poll_deadline = (started + task_timeout + 165" in runner

    # The body the runner POSTs, read by the gateway's own rule: the agent's task carries the deadline.
    posted = []
    namespace = {"__name__": "run_ouroboros_task_under_test"}
    exec(compile(runner, "run_ouroboros_task.py", "exec"), namespace)
    logs = tmp_path / "container-logs"
    logs.mkdir()
    for key in ("instruction_path", "run_log", "stderr_log", "task_id_path", "task_result_path", "run_summary_path"):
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


def test_the_deadline_and_forwarded_settings_are_recorded_before_the_agent_phase(tmp_path, monkeypatch):
    """A trial whose runner fails, or that Harbor cancels at its wall clock, keeps the deadline facts and the
    settings it forwarded: Harbor keeps the context it created before calling ``run``."""
    cache = tmp_path / "packages"
    _task_toml(cache / "terminal-bench" / "fix-ocaml-gc" / DIGEST, 3600.0)
    monkeypatch.setattr(tb_agent.OuroborosTerminalBenchAgent, "_PACKAGE_CACHE_DIR", cache)
    trial = _trial_dir(tmp_path, "e2__fix-ocaml-gc__s1t1_5f2a", {
        "name": "terminal-bench/fix-ocaml-gc", "ref": f"sha256:{DIGEST}"})
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=trial / "agent", dataset=FH_DATASET,
                                                 reasoning_effort="max", host_settings_path=str(tmp_path / "none.json"))

    async def _noop(*_args, **_kwargs):
        return {}

    async def _runner_failed(*_args, **_kwargs):
        raise RuntimeError("Ouroboros task runner failed: poll_failed")

    for name in ("_network_preflight", "_resolve_workspace_dir", "_ensure_workspace_git_root", "_start_server",
                 "_capture_current_task_summary", "_emit_trajectory", "_stop_server"):
        monkeypatch.setattr(agent, name, _noop)
    monkeypatch.setattr(agent, "_run_ouroboros_task", _runner_failed)
    monkeypatch.setattr(agent, "_enforce_container_secret_policy", lambda _env: None)
    monkeypatch.setattr(agent, "_openrouter_credit_preflight", lambda _settings: None)

    class _Environment:
        async def upload_file(self, *_args, **_kwargs):
            return None

    context = SimpleNamespace(metadata=None)
    with pytest.raises(RuntimeError, match="poll_failed"):
        asyncio.run(agent.run("Fix the GC.", _Environment(), context))
    assert context.metadata == {
        "task_timeout_sec": 3600, "task_timeout_source": "trial_record",
        "forwarded_settings": {"OUROBOROS_EFFORT_TASK": "max", "OUROBOROS_EFFORT_MAX": "max",
                               "OUROBOROS_REVIEW_MAX_CYCLES": ""},
    }

    # The deadline is published as soon as it is resolved: a failure at the very first await (the instruction
    # upload) keeps it too; the forwarded settings follow once computed.
    class _UploadFails:
        async def upload_file(self, *_args, **_kwargs):
            raise OSError("upload failed")

    early = SimpleNamespace(metadata=None)
    with pytest.raises(OSError, match="upload failed"):
        asyncio.run(agent.run("Fix the GC.", _UploadFails(), early))
    assert early.metadata == {"task_timeout_sec": 3600, "task_timeout_source": "trial_record"}


def test_trial_record_never_guesses_and_the_dataset_org_rule_still_holds(tmp_path, monkeypatch):
    """The record is exact or nothing: a pinned digest that is not cached gives no cap although another
    version of the package is. Without a record the configured org stays authoritative, so the same
    FrontierHarness trial is deadline-blind rather than borrowing ``terminal-bench``'s cap by name."""
    cache = tmp_path / "packages"
    _task_toml(cache / "terminal-bench" / "fix-ocaml-gc" / ("b" * 64), 3600.0)
    monkeypatch.setattr(tb_agent.OuroborosTerminalBenchAgent, "_PACKAGE_CACHE_DIR", cache)

    pinned = _trial_dir(tmp_path / "pinned", "fix-ocaml-gc__AbCdEfG", {
        "name": "terminal-bench/fix-ocaml-gc", "ref": f"sha256:{DIGEST}"})
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=pinned / "agent", dataset="terminal-bench/terminal-bench-2-1")
    assert agent._trial_task_toml() == (True, None)
    assert agent._resolve_task_timeout_from_dataset(object()) is None  # not the "b…" version's 3600

    unrecorded = tmp_path / "unrecorded" / "fix-ocaml-gc__AbCdEfG" / "agent"
    unrecorded.mkdir(parents=True)
    fh = tb_agent.OuroborosTerminalBenchAgent(logs_dir=unrecorded, dataset=FH_DATASET)
    assert fh._trial_task_toml() == (False, None)
    assert fh._resolve_task_timeout_from_dataset(object()) is None

    # A malformed package name is refused outright (no cap, no fallback); a git task is not identified by the
    # record and keeps the name lookup it always had; a record that cannot be read mid-download is no cap.
    bad = _trial_dir(tmp_path / "bad", "fix-ocaml-gc__AbCdEfG", {"name": "terminal-bench/../fix-ocaml-gc"})
    assert tb_agent.OuroborosTerminalBenchAgent(logs_dir=bad / "agent", dataset=FH_DATASET)._trial_task_toml() == (
        True, None)
    git = _trial_dir(tmp_path / "git", "fix-ocaml-gc__AbCdEfG", {
        "git_url": "https://example.invalid/tasks.git", "path": "fix-ocaml-gc"})
    assert tb_agent.OuroborosTerminalBenchAgent(logs_dir=git / "agent", dataset=FH_DATASET)._trial_task_toml() == (
        False, None)

    def _vanished():
        raise FileNotFoundError("task.toml removed while Harbor re-downloads the package")

    monkeypatch.setattr(agent, "_trial_task_toml", _vanished)
    assert agent._resolve_task_timeout_from_dataset(object()) is None


def test_the_cap_is_read_as_toml(tmp_path):
    """``task.toml`` is read as TOML, as Harbor reads it: a valid number in any TOML spelling is the cap, a
    comment or a ``#`` inside a string never moves a section boundary (which would hand the agent the
    verifier's or an example's cap), and anything else is no cap at all (deadline-blind), never a guess."""
    def cap_of(toml_text: str):
        task = tmp_path / f"task{len(list(tmp_path.iterdir()))}"
        task.mkdir()
        (task / "task.toml").write_text(toml_text, encoding="utf-8")
        trial = _trial_dir(task, "local__t", {"path": str(task)})
        return tb_agent.OuroborosTerminalBenchAgent(logs_dir=trial / "agent")._resolve_task_timeout_from_dataset(object())

    assert cap_of("[agent]\ntimeout_sec = 3600.0 # one hour\n") == 3600
    assert cap_of("[agent] # the agent phase\ntimeout_sec = 1800\n") == 1800
    assert cap_of("[agent]\ntimeout_sec = 3_600\n") == 3600
    assert cap_of("[agent]\ntimeout_sec = 3.6e3\n") == 3600
    assert cap_of("[agent]\n\n[verifier] # grading\ntimeout_sec = 600.0\n") is None
    example = '[metadata]\ndescription = """\nExample:\n[agent] # sample\ntimeout_sec = 60\n"""\n\n[agent]\ntimeout_sec = 3600.0\n'
    assert cap_of(example) == 3600
    assert cap_of('[agent]\n\n[metadata."C#"]\ntimeout_sec = 600\n') is None
    assert cap_of("[agent]\ntimeout_sec = true\n") is None
    assert cap_of("[agent\ntimeout_sec = 10\n") is None  # not TOML


def test_a_known_cap_never_hands_the_agent_the_no_deadline_sentinel(tmp_path):
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path / "agent", task_timeout_sec=106)
    agent._run_started_monotonic = time.monotonic() - 0.5  # 0.5 s left after the 105 s margin
    assert agent._effective_task_timeout_sec() == 1  # 0 would read as "no deadline"
    agent._run_started_monotonic = time.monotonic() - 600
    assert agent._effective_task_timeout_sec() == 1


def test_trial_record_reads_a_local_task_and_a_tag_resolved_in_the_lock(tmp_path, monkeypatch):
    """A launcher that hands Harbor a local task directory (``TaskConfig(path=...)``, as the FrontierHarness
    stand did) reads that directory's cap; a package given by tag uses the digest Harbor wrote into
    ``lock.json`` at trial construction."""
    cache = tmp_path / "packages"
    _task_toml(cache / "terminal-bench" / "sqlite-db-truncate" / DIGEST, 900.0)
    newer = _task_toml(cache / "terminal-bench" / "sqlite-db-truncate" / ("c" * 64), 120.0)
    os.utime(newer, (time.time() + 60, time.time() + 60))  # the newest cached version is unambiguously "c…"
    monkeypatch.setattr(tb_agent.OuroborosTerminalBenchAgent, "_PACKAGE_CACHE_DIR", cache)

    local_task = cache / "terminal-bench" / "sqlite-db-truncate" / DIGEST
    local = _trial_dir(tmp_path / "local", "r3__sqlite-db-truncate__s4t1_9e", {"path": str(local_task)})
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=local / "agent", dataset=FH_DATASET)
    assert agent._resolve_task_timeout_from_dataset(object()) == 900
    assert agent._task_timeout_source == "trial_record"

    tagged = _trial_dir(tmp_path / "tagged", "sqlite-db-truncate__Q1w2E3r", {
        "name": "terminal-bench/sqlite-db-truncate", "ref": "latest"})
    (tagged / "lock.json").write_text(json.dumps({"task": {
        "name": "terminal-bench/sqlite-db-truncate", "type": "package", "digest": f"sha256:{DIGEST}"}}),
        encoding="utf-8")
    agent = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tagged / "agent", dataset=FH_DATASET)
    assert agent._resolve_task_timeout_from_dataset(object()) == 900  # the locked digest, not the newer "c…"


# --- 2. One slow poll answer no longer ends the trial ---------------------------------------------------------

class _SlowThenFinal(BaseHTTPRequestHandler):
    """The first task read answers after the client's read timeout; the next one reports the task done."""

    calls = 0

    def do_GET(self):  # noqa: N802 - http.server API
        type(self).calls += 1
        if type(self).calls == 1:
            time.sleep(1.0)
        body = json.dumps({"status": "completed", "task_id": "t1", "events": [{"type": "llm_round", "ts": "1"}]})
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
    retry, task_event = _events(namespace)
    assert retry["type"] == "poll_retry" and retry["server_alive"] is True and retry["retry_in_sec"] == 2
    assert "timed out" in retry["error"].lower()
    assert task_event["type"] == "task_event"


def test_poll_gives_up_only_on_a_gone_server_or_a_passed_deadline(tmp_path):
    def _timing_out(method, path, body=None, timeout=30):
        raise TimeoutError("timed out")

    gone = _runner_namespace(tmp_path / "gone", api=_timing_out, server_alive=lambda: False)
    assert gone["poll_task"]("t1", time.time() + 600, sleep=_no_pause) == ({}, "server_exited", "TimeoutError: timed out")

    late = _runner_namespace(tmp_path / "late", api=_timing_out, server_alive=lambda: True)
    assert late["poll_task"]("t1", 100.0, sleep=_no_pause, clock=lambda: 101.0)[1] == "deadline_passed"

    # Unknown liveness is not "gone": the poll keeps retrying (here until the clock passes the deadline).
    ticks, pauses = iter((10.0, 20.0, 200.0)), []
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

    # A 5xx is the server's own "retry shortly" (503 while migrating): retried like a timeout.
    answers = iter((urllib.error.HTTPError("/api/tasks/t1", 503, "Service Unavailable", {}, io.BytesIO(b"{}")),
                    {"status": "completed", "task_id": "t1"}))

    def _busy_then_done(method, path, body=None, timeout=30):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    pauses = []
    busy = _runner_namespace(tmp_path / "busy", api=_busy_then_done, server_alive=lambda: True)
    assert busy["poll_task"]("t1", None, sleep=pauses.append)[0]["status"] == "completed"
    assert pauses == [2]


def test_server_alive_reads_the_server_pid_file(tmp_path):
    namespace = _runner_namespace(tmp_path)
    pid_file = namespace["server_pid_path"]
    assert namespace["server_alive"]() is None  # no PID to check: unknown, never "gone"
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    if os.name != "posix":  # no /proc and no signal-0 probe there (signal 0 is a console event): unknown
        assert namespace["server_alive"]() is None
        return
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
                  "helper": choose_effort("", binds=True, rng=effort_range())[0]}))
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
    assert (env["OUROBOROS_EFFORT_TASK"], env["OUROBOROS_EFFORT_MAX"]) == ("max", "max")
    assert _container_view(env, tmp_path / "container") == {"cycles": 2, "reviewers": ["max"], "helper": "max"}
    # The forward's own effect: a settings-less container widens the shipped ceiling ``high`` up to a declared
    # ``max`` by itself, but below ``high`` only the forwarded ceiling keeps the reviewer at the label.
    low = tb_agent.OuroborosTerminalBenchAgent(
        logs_dir=tmp_path / "low", ouroboros_model=model, ouroboros_light_model=model, reasoning_effort="low",
        host_settings_path=str(tmp_path / "none.json"))
    assert _container_view(low._container_env(), tmp_path / "container-low") == {
        "cycles": 2, "reviewers": ["low"], "helper": "low"}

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
    assert (env["OUROBOROS_EFFORT_TASK"], env["OUROBOROS_EFFORT_MAX"]) == ("high", "high")  # nothing above the label

    undeclared = tb_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path, host_settings_path=str(tmp_path / "none.json"))
    assert undeclared._container_env()["OUROBOROS_EFFORT_MAX"] == "ultra"
